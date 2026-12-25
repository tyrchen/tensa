//! Pure-Rust GPU calligraphy generation CLI (`tensa font generate`, `clade:DES-491`).
//!
//! Runs `FontDiffuser` + optional Rank-32 LoRA hot-merge + 12-step `DPM-Solver++` +
//! `UniversalBladeSR512` natively on Apple Metal or NVIDIA CUDA with zero Python runtime.
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
#[cfg(feature = "font")]
use image::{GrayImage, imageops::FilterType};
#[cfg(feature = "font")]
use tensa_fontdiffuser::{FontDiffuserConfig, FontDiffuserPipeline, GenerateConfig};

/// Top-level `tensa font` subcommand arguments.
#[derive(Debug, Args)]
pub struct FontArgs {
    /// Font generation subcommand.
    #[command(subcommand)]
    pub mode: FontMode,
}

/// Supported `tensa font` operations.
#[derive(Debug, Subcommand)]
pub enum FontMode {
    /// Generate calligraphy glyphs (96px diffusion + optional 512px blade super-resolution)
    /// directly on the local GPU with zero Python.
    Generate(FontGenerateArgs),
}

/// CLI options for `tensa font generate`.
#[derive(Debug, Args)]
pub struct FontGenerateArgs {
    /// Path to unified FP32 base checkpoint (`fontdiffuser_base_fp32.safetensors`).
    #[arg(long)]
    pub base: PathBuf,
    /// Optional LoRA adapter `.safetensors` file (e.g. `luomo-mifu_lora.safetensors`).
    #[arg(long)]
    pub lora: Option<PathBuf>,
    /// LoRA blend scale applied during load-time fusion (default `0.65`).
    #[arg(long, default_value_t = 0.65)]
    pub lora_scale: f32,
    /// Directory containing master style reference glyph PNGs (black ink on white canvas).
    #[arg(long)]
    pub style_dir: PathBuf,
    /// Maximum number of reference glyphs averaged into the style bank (default `24`).
    #[arg(long, default_value_t = 24)]
    pub max_refs: usize,
    /// Input content glyph PNG file or directory of PNG files (e.g. Noto Serif CJK Bold).
    #[arg(long)]
    pub content: PathBuf,
    /// Output directory where generated `<stem>_96.png` (and `<stem>_512.png`) files are written.
    #[arg(long)]
    pub out: PathBuf,
    /// Number of `DPM-Solver++` denoising steps (default `12`).
    #[arg(long, default_value_t = 12)]
    pub steps: usize,
    /// Classifier-free guidance scale (default `7.5`).
    #[arg(long, default_value_t = 7.5)]
    pub cfg: f32,
    /// Deterministic Gaussian noise seed (default `77`).
    #[arg(long, default_value_t = 77)]
    pub seed: u64,
    /// Number of glyphs generated per GPU batch (default `8`).
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    /// Skip `UniversalBladeSR512` 96px -> 512px super-resolution and emit only 96px PNGs.
    #[arg(long)]
    pub no_sr512: bool,
}

/// Entry point invoked on a blocking worker thread from `main.rs`.
pub fn run_font(args: FontArgs) -> Result<()> {
    match args.mode {
        FontMode::Generate(gen_args) => run_font_generate(gen_args),
    }
}

#[cfg(not(feature = "font"))]
fn run_font_generate(_args: FontGenerateArgs) -> Result<()> {
    bail!("`tensa` was built without the `font` feature; rebuild with `--features font`");
}

#[cfg(feature = "font")]
#[allow(clippy::disallowed_methods)]
fn run_font_generate(args: FontGenerateArgs) -> Result<()> {
    if args.batch == 0 {
        bail!("--batch must be >= 1");
    }
    if args.steps == 0 {
        bail!("--steps must be >= 1");
    }

    let style_paths =
        collect_image_paths(&args.style_dir, Some(args.max_refs)).with_context(|| {
            format!(
                "failed to list style images in {}",
                args.style_dir.display()
            )
        })?;
    if style_paths.is_empty() {
        bail!(
            "no style PNG/JPG images found in {}",
            args.style_dir.display()
        );
    }
    let content_paths = collect_image_paths(&args.content, None).with_context(|| {
        format!(
            "failed to list content images in {}",
            args.content.display()
        )
    })?;
    if content_paths.is_empty() {
        bail!(
            "no content PNG/JPG images found in {}",
            args.content.display()
        );
    }

    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("failed to create output directory {}", args.out.display()))?;

    let t_total = Instant::now();
    let cfg = FontDiffuserConfig::default();
    let res = cfg.resolution;

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(
        tensa::metal::MetalContext::new().context("failed to initialize Metal GPU context")?,
    );
    #[cfg(feature = "cuda")]
    let dev = Arc::new(
        tensa::cuda::CudaContext::new(0).context("failed to initialize CUDA GPU context")?,
    );
    #[cfg(not(any(target_os = "macos", feature = "cuda")))]
    bail!("no GPU backend compiled; enable Apple Metal (macOS) or `--features cuda`");

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        let t_load = Instant::now();
        let mut pipe =
            FontDiffuserPipeline::load(dev, &args.base, args.lora.as_deref(), args.lora_scale, cfg)
                .with_context(|| {
                    format!("failed to load FontDiffuser from {}", args.base.display())
                })?;
        let load_ms = t_load.elapsed().as_millis();

        let mut refs_u8 = Vec::with_capacity(style_paths.len() * res * res);
        for p in &style_paths {
            refs_u8.extend_from_slice(&load_gray_square_u8(p, res)?);
        }
        let t_bank = Instant::now();
        pipe.set_style_bank_u8(&refs_u8, style_paths.len())
            .context("failed to encode style reference bank")?;
        let bank_ms = t_bank.elapsed().as_millis();

        let gen_cfg = GenerateConfig {
            num_steps: args.steps,
            guidance_scale: args.cfg,
            seed: args.seed,
            shared_noise: true,
        };

        let mut generated = 0_usize;
        let t_gen = Instant::now();
        for chunk in content_paths.chunks(args.batch) {
            let b = chunk.len();
            let mut content_rgb = Vec::with_capacity(b * 3 * res * res);
            for p in chunk {
                let gray = load_gray_square_u8(p, res)?;
                let mut plane = Vec::with_capacity(res * res);
                for &px in &gray {
                    plane.push((f32::from(px) / 255.0) * 2.0 - 1.0);
                }
                for _ in 0..3 {
                    content_rgb.extend_from_slice(&plane);
                }
            }

            let raw96 = pipe
                .generate_raw96(&content_rgb, b, gen_cfg, None)
                .context("FontDiffuser 96px generation failed")?;
            let sr512 = if args.no_sr512 {
                None
            } else {
                Some(
                    pipe.super_resolve_512(&raw96, b)
                        .context("UniversalBladeSR512 super-resolution failed")?,
                )
            };

            for (i, src_path) in chunk.iter().enumerate() {
                let stem = src_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("glyph");
                let g96 = &raw96[i * res * res..(i + 1) * res * res];
                save_gray_png(
                    &args.out.join(format!("{stem}_96.png")),
                    g96,
                    res as u32,
                    res as u32,
                )?;
                if let Some(ref sr) = sr512 {
                    let u8_512: Vec<u8> = sr[i]
                        .iter()
                        .map(|&v| ((v * 12.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
                        .collect();
                    save_gray_png(&args.out.join(format!("{stem}_512.png")), &u8_512, 512, 512)?;
                }
                generated += 1;
            }
        }
        let gen_ms = t_gen.elapsed().as_millis();
        let total_ms = t_total.elapsed().as_millis();

        let mut stdout = io::stdout().lock();
        writeln!(
            stdout,
            "Generated {generated} glyph(s) (refs={}, steps={}, cfg={:.1}, sr512={}) -> {} \
             [load={load_ms}ms bank={bank_ms}ms gen={gen_ms}ms total={total_ms}ms]",
            style_paths.len(),
            args.steps,
            args.cfg,
            !args.no_sr512,
            args.out.display()
        )?;
        Ok(())
    }
}

#[cfg(feature = "font")]
#[allow(clippy::disallowed_methods)]
fn collect_image_paths(path: &Path, max_count: Option<usize>) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file()
            && let Some(ext) = p.extension().and_then(|e| e.to_str())
        {
            let lower = ext.to_ascii_lowercase();
            if matches!(lower.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp") {
                paths.push(p);
            }
        }
    }
    paths.sort();
    if let Some(limit) = max_count {
        paths.truncate(limit);
    }
    Ok(paths)
}

#[cfg(feature = "font")]
fn load_gray_square_u8(path: &Path, size: usize) -> Result<Vec<u8>> {
    let img = image::open(path)
        .with_context(|| format!("failed to decode image {}", path.display()))?
        .to_luma8();
    let resized = if img.width() == size as u32 && img.height() == size as u32 {
        img
    } else {
        image::imageops::resize(&img, size as u32, size as u32, FilterType::CatmullRom)
    };
    Ok(resized.into_raw())
}

#[cfg(feature = "font")]
fn save_gray_png(path: &Path, pixels: &[u8], width: u32, height: u32) -> Result<()> {
    let img: GrayImage = GrayImage::from_raw(width, height, pixels.to_vec())
        .ok_or_else(|| anyhow::anyhow!("invalid grayscale buffer for {}", path.display()))?;
    img.save(path)
        .with_context(|| format!("failed to write PNG {}", path.display()))?;
    Ok(())
}
