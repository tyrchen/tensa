//! Pure-Rust GPU calligraphy generation CLI (`tensa font generate`, `clade:DES-491`).
//!
//! Runs `FontDiffuser` + optional Rank-32 LoRA hot-merge + 12-step `DPM-Solver++` +
//! `UniversalBladeSR512` natively on Apple Metal or NVIDIA CUDA with zero Python runtime.
#![forbid(unsafe_code)]

#[cfg(feature = "font")]
use std::collections::BTreeMap;
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
#[cfg(feature = "font")]
use image::{GrayImage, Rgb, RgbImage, imageops::FilterType};
#[cfg(feature = "font")]
use tensa_fontdiffuser::{
    DEFAULT_CALIBRATION_CHARS, FontDiffuserConfig, FontDiffuserLoraTrainer, FontDiffuserPipeline,
    GenerateConfig, GlyphPair, LoraTrainConfig, LoraTrainDataset, ScanOptions,
    generate_calibration_sheet, load_content_font, render_content_glyph_96, scan_handwriting_page,
};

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
    /// Train a zero-Python Rank-`r` LoRA adapter (`unet` + `style_encoder`) natively on Apple
    /// Metal or NVIDIA CUDA and export a Stage 9 compatible `.safetensors` file.
    Train(FontTrainArgs),
    /// Generate a printable A4 handwriting calibration sheet PNG (4 corner fiducials + light-cyan
    /// drop-out grid) for one-page personal font capture.
    Template(FontTemplateArgs),
    /// Digitize a smartphone photo of handwritten characters (perspective rectification, shadow &
    /// grid removal, glyph segmentation, and optional content pairing).
    Scan(FontScanArgs),
    /// One-command single-page handwriting photo -> personal LoRA -> 512px glyph generation
    /// (zero Python, end-to-end on Apple Metal or NVIDIA CUDA).
    Personalize(FontPersonalizeArgs),
}

/// CLI options for `tensa font template`.
#[derive(Debug, Args)]
pub struct FontTemplateArgs {
    /// Output PNG path for the printable A4 calibration sheet.
    #[arg(long)]
    pub out: PathBuf,
    /// Optional `.ttf`/`.otf` font used to draw light-cyan corner prompt glyphs inside each box.
    #[arg(long)]
    pub content_font: Option<PathBuf>,
    /// Custom character sequence to place in the template grid (defaults to the curated 64-Hanzi
    /// calibration set covering all 32 basic strokes).
    #[arg(long)]
    pub chars: Option<String>,
    /// Number of columns per row (default `8`).
    #[arg(long, default_value_t = 8)]
    pub cols: usize,
}

/// CLI options for `tensa font scan`.
#[derive(Debug, Args)]
pub struct FontScanArgs {
    /// Path to a smartphone photo or scan of a handwritten page (`PNG`/`JPG`/`WEBP`).
    #[arg(long)]
    pub photo: PathBuf,
    /// Output directory (`annotated_preview.png`, `contact_sheet.png`, `target/*.png`, and
    /// `content/*.png` when `--content-font` is supplied).
    #[arg(long)]
    pub out: PathBuf,
    /// Reading-order transcript labeling the scanned glyphs (defaults to the 64-char calibration
    /// set when fiducials are detected).
    #[arg(long)]
    pub text: Option<String>,
    /// Optional `.ttf`/`.otf` font to render paired `96x96` Natural Em-Box content glyphs.
    #[arg(long)]
    pub content_font: Option<PathBuf>,
    /// Force grid-mode column count (omit to auto-detect template fiducials vs freeform page).
    #[arg(long)]
    pub grid_cols: Option<usize>,
    /// Force grid-mode row count.
    #[arg(long)]
    pub grid_rows: Option<usize>,
    /// Disable automatic 4-corner fiducial perspective rectification.
    #[arg(long)]
    pub no_rectify: bool,
}

/// CLI options for `tensa font personalize`.
#[derive(Debug, Args)]
pub struct FontPersonalizeArgs {
    /// Path to a smartphone photo or scan of a handwritten page (`PNG`/`JPG`/`WEBP`).
    #[arg(long)]
    pub photo: PathBuf,
    /// Path to unified FP32 base checkpoint (`fontdiffuser_base_fp32.safetensors`).
    #[arg(long)]
    pub base: PathBuf,
    /// Path to a `.ttf`/`.otf` content font (e.g. Noto Serif CJK SemiBold / Songti) for pairing
    /// training glyphs and rendering unseen characters to generate.
    #[arg(long)]
    pub content_font: PathBuf,
    /// Output directory for scanned pairs, trained `personal_lora.safetensors`, generated 512px
    /// glyphs, and `personal_font_proof.png`.
    #[arg(long)]
    pub out: PathBuf,
    /// Reading-order transcript of the photographed page (defaults to the 64-char calibration set
    /// when a guided sheet is detected).
    #[arg(long)]
    pub text: Option<String>,
    /// Unseen sample text to synthesize in your personal handwriting after training.
    #[arg(long, default_value = "落墨入云烟笔走长安三万里")]
    pub sample_text: String,
    /// Optional anti-forgetting replay fonts root directory.
    #[arg(long)]
    pub replay_dir: Option<PathBuf>,
    /// LoRA adapter rank (default `16` for fast single-page personalization).
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// Number of LoRA fine-tuning optimizer steps (default `80`).
    #[arg(long, default_value_t = 80)]
    pub steps: usize,
    /// Micro-batch size (default `4`).
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Gradient accumulation steps (default `1`, effective batch `4`).
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,
    /// Peak AdamW learning rate (default `1.5e-4`).
    #[arg(long, default_value_t = 1.5e-4)]
    pub lr: f32,
    /// LoRA blend scale for generation (default `0.50` for optimal single-page fidelity without
    /// unseen-character drift).
    #[arg(long, default_value_t = 0.50)]
    pub lora_scale: f32,
    /// Force grid-mode columns (optional).
    #[arg(long)]
    pub grid_cols: Option<usize>,
    /// Force grid-mode rows (optional).
    #[arg(long)]
    pub grid_rows: Option<usize>,
    /// Disable automatic 4-corner fiducial rectification.
    #[arg(long)]
    pub no_rectify: bool,
    /// Deterministic RNG seed (default `77`).
    #[arg(long, default_value_t = 77)]
    pub seed: u64,
}

/// CLI options for `tensa font train`.
#[derive(Debug, Args)]
pub struct FontTrainArgs {
    /// Path to unified FP32 base checkpoint (`fontdiffuser_base_fp32.safetensors`).
    #[arg(long)]
    pub base: PathBuf,
    /// Directory of content glyph images (paired by matching filename with `--target-dir`).
    #[arg(long)]
    pub content_dir: PathBuf,
    /// Directory of target master / handwriting glyph images.
    #[arg(long)]
    pub target_dir: PathBuf,
    /// Optional style reference directory (defaults to `--target-dir` when omitted).
    #[arg(long)]
    pub style_dir: Option<PathBuf>,
    /// Optional root directory of anti-forgetting replay fonts (each subdirectory contains
    /// `content/` and `target/` glyph images).
    #[arg(long)]
    pub replay_dir: Option<PathBuf>,
    /// Output `.safetensors` path for the trained EMA LoRA adapter.
    #[arg(long)]
    pub out: PathBuf,
    /// LoRA adapter rank (default `32`).
    #[arg(long, default_value_t = 32)]
    pub rank: usize,
    /// LoRA alpha (`scale = alpha / rank`; default `32.0`).
    #[arg(long, default_value_t = 32.0)]
    pub alpha: f32,
    /// Total optimizer steps (default `600`).
    #[arg(long, default_value_t = 600)]
    pub steps: usize,
    /// Micro-batch size per GPU forward/backward pass (default `4`).
    #[arg(long, default_value_t = 4)]
    pub batch: usize,
    /// Gradient accumulation micro-batches per optimizer step (default `4`, effective batch `16`).
    #[arg(long, default_value_t = 4)]
    pub grad_accum: usize,
    /// Peak AdamW learning rate (default `1.5e-4`).
    #[arg(long, default_value_t = 1.5e-4)]
    pub lr: f32,
    /// Deterministic RNG seed (default `77`).
    #[arg(long, default_value_t = 77)]
    pub seed: u64,
    /// Log training telemetry every N steps (default `10`).
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Export FP32 LoRA weights instead of compact FP16.
    #[arg(long)]
    pub fp32: bool,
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
        FontMode::Train(train_args) => run_font_train(train_args),
        FontMode::Template(tpl_args) => run_font_template(tpl_args),
        FontMode::Scan(scan_args) => run_font_scan(scan_args),
        FontMode::Personalize(p_args) => run_font_personalize(p_args),
    }
}

#[cfg(not(feature = "font"))]
fn run_font_template(_args: FontTemplateArgs) -> Result<()> {
    bail!("`tensa` was built without the `font` feature; rebuild with `--features font`");
}

#[cfg(not(feature = "font"))]
fn run_font_scan(_args: FontScanArgs) -> Result<()> {
    bail!("`tensa` was built without the `font` feature; rebuild with `--features font`");
}

#[cfg(not(feature = "font"))]
fn run_font_personalize(_args: FontPersonalizeArgs) -> Result<()> {
    bail!("`tensa` was built without the `font` feature; rebuild with `--features font`");
}

#[cfg(feature = "font")]
#[allow(clippy::disallowed_methods)]
fn run_font_template(args: FontTemplateArgs) -> Result<()> {
    let chars: Vec<char> = args
        .chars
        .as_deref()
        .unwrap_or(DEFAULT_CALIBRATION_CHARS)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if chars.is_empty() {
        bail!("template character list is empty");
    }
    let font = match &args.content_font {
        Some(p) => Some(load_content_font(p).context("failed to load --content-font")?),
        None => None,
    };
    let sheet = generate_calibration_sheet(font.as_ref(), &chars, args.cols);
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    sheet
        .save(&args.out)
        .with_context(|| format!("failed to write template PNG {}", args.out.display()))?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Generated printable handwriting calibration sheet ({} chars, {} cols, {}x{}) -> {}",
        chars.len(),
        args.cols,
        sheet.width(),
        sheet.height(),
        args.out.display()
    )?;
    Ok(())
}

#[cfg(feature = "font")]
#[allow(clippy::disallowed_methods)]
fn run_font_scan(args: FontScanArgs) -> Result<()> {
    let photo = image::open(&args.photo)
        .with_context(|| format!("failed to open photo {}", args.photo.display()))?
        .to_rgb8();
    let labels: Vec<char> = args
        .text
        .as_deref()
        .map(|s| s.chars().filter(|c| !c.is_whitespace()).collect())
        .unwrap_or_else(|| DEFAULT_CALIBRATION_CHARS.chars().collect());

    let scanned = scan_handwriting_page(
        &photo,
        &ScanOptions {
            grid_cols: args.grid_cols,
            grid_rows: args.grid_rows,
            labels,
            no_rectify: args.no_rectify,
            glyph_size: 96,
            drop_colored_grid: true,
        },
    )
    .context("handwriting page scan failed")?;

    let target_dir = args.out.join("target");
    let content_dir = args.out.join("content");
    std::fs::create_dir_all(&target_dir)?;
    scanned
        .annotated_preview
        .save(args.out.join("annotated_preview.png"))?;
    scanned
        .contact_sheet
        .save(args.out.join("contact_sheet.png"))?;

    let font = match &args.content_font {
        Some(p) => {
            std::fs::create_dir_all(&content_dir)?;
            Some(load_content_font(p).context("failed to load --content-font")?)
        }
        None => None,
    };

    let mut paired = 0_usize;
    for g in &scanned.glyphs {
        let stem = match g.ch {
            Some(ch) => format!("{:03}_{ch}", g.index),
            None => format!("{:03}", g.index),
        };
        save_gray_png(&target_dir.join(format!("{stem}.png")), &g.img_96, 96, 96)?;
        if let (Some(f), Some(ch)) = (font.as_ref(), g.ch)
            && let Ok(c96) = render_content_glyph_96(f, ch, 96)
        {
            save_gray_png(&content_dir.join(format!("{stem}.png")), &c96, 96, 96)?;
            paired += 1;
        }
    }

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Scanned {} glyph(s) (rectified={}, template_grid={}, paired_content={paired}) -> {}",
        scanned.glyphs.len(),
        scanned.rectified,
        scanned.used_template_grid,
        args.out.display()
    )?;
    Ok(())
}

#[cfg(feature = "font")]
#[allow(clippy::disallowed_methods)]
fn run_font_personalize(args: FontPersonalizeArgs) -> Result<()> {
    let t_all = Instant::now();
    let cfg = FontDiffuserConfig::default();
    let res = cfg.resolution;
    let font = load_content_font(&args.content_font).context("failed to load --content-font")?;

    let photo = image::open(&args.photo)
        .with_context(|| format!("failed to open photo {}", args.photo.display()))?
        .to_rgb8();
    let labels: Vec<char> = args
        .text
        .as_deref()
        .map(|s| s.chars().filter(|c| !c.is_whitespace()).collect())
        .unwrap_or_else(|| DEFAULT_CALIBRATION_CHARS.chars().collect());

    let scanned = scan_handwriting_page(
        &photo,
        &ScanOptions {
            grid_cols: args.grid_cols,
            grid_rows: args.grid_rows,
            labels,
            no_rectify: args.no_rectify,
            glyph_size: res,
            drop_colored_grid: true,
        },
    )
    .context("handwriting page scan failed")?;
    if scanned.glyphs.is_empty() {
        bail!("no handwriting glyphs detected in {}", args.photo.display());
    }

    std::fs::create_dir_all(&args.out)?;
    scanned
        .annotated_preview
        .save(args.out.join("annotated_preview.png"))?;
    scanned
        .contact_sheet
        .save(args.out.join("scanned_contact_sheet.png"))?;

    let mut master_pairs = Vec::new();
    let mut style_refs_u8 = Vec::new();
    for g in &scanned.glyphs {
        style_refs_u8.push(g.img_96.clone());
        if let Some(ch) = g.ch
            && let Ok(c96) = render_content_glyph_96(&font, ch, res)
        {
            master_pairs.push(GlyphPair {
                content_u8: c96,
                target_u8: g.img_96.clone(),
            });
        }
    }
    if master_pairs.is_empty() {
        bail!("failed to pair any scanned glyph with --content-font");
    }

    let mut replay_fonts = Vec::new();
    if let Some(ref replay_root) = args.replay_dir {
        for entry in std::fs::read_dir(replay_root)? {
            let sub = entry?.path();
            if sub.is_dir() && sub.join("content").is_dir() && sub.join("target").is_dir() {
                let pairs = load_glyph_pairs(&sub.join("content"), &sub.join("target"), res)?;
                if pairs.len() >= 2 {
                    replay_fonts.push(pairs);
                }
            }
        }
    }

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
        let lora_path = args.out.join("personal_lora.safetensors");
        let train_cfg = LoraTrainConfig {
            rank: args.rank,
            alpha: args.rank as f32,
            steps: args.steps,
            micro_batch: args.batch,
            grad_accum: args.grad_accum,
            lr: args.lr,
            seed: args.seed,
            export_fp16: true,
            ..LoraTrainConfig::default()
        };

        let mut stdout = io::stdout().lock();
        writeln!(
            stdout,
            "[1/3] Scanned {} handwriting glyph(s) (rectified={}, pairs={}) -> training Rank-{} \
             LoRA ({} steps)...",
            scanned.glyphs.len(),
            scanned.rectified,
            master_pairs.len(),
            args.rank,
            args.steps
        )?;
        let _ = stdout.flush();
        drop(stdout);

        let dataset = LoraTrainDataset {
            master_pairs,
            style_refs_u8: style_refs_u8.clone(),
            replay_fonts,
        };
        let mut trainer =
            FontDiffuserLoraTrainer::load(Arc::clone(&dev), &args.base, cfg.clone(), train_cfg)?;
        let log_every = (args.steps / 5).max(1);
        let t_train = Instant::now();
        trainer.train_and_export(&dataset, &lora_path, |rep| {
            if rep.step == 1 || rep.step % log_every == 0 || rep.step == args.steps {
                let mut out = io::stdout().lock();
                let _ = writeln!(
                    out,
                    "  [train {:3}/{}] loss={:.4} gnorm={:.3} lr={:.2e}",
                    rep.step, args.steps, rep.loss, rep.grad_norm, rep.lr
                );
            }
        })?;
        drop(trainer);
        let train_s = t_train.elapsed().as_secs_f64();

        // Step 3: Generate unseen sample characters at 512px with the newly trained personal LoRA
        let sample_chars: Vec<char> = args
            .sample_text
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let mut pipe =
            FontDiffuserPipeline::load(dev, &args.base, Some(&lora_path), args.lora_scale, cfg)?;
        let n_refs = style_refs_u8.len().min(24);
        let mut flat_refs = Vec::with_capacity(n_refs * res * res);
        for r in style_refs_u8.iter().take(n_refs) {
            flat_refs.extend_from_slice(r);
        }
        pipe.set_style_bank_u8(&flat_refs, n_refs)?;

        let gen_dir = args.out.join("generated_512");
        std::fs::create_dir_all(&gen_dir)?;
        let gen_cfg = GenerateConfig {
            num_steps: 12,
            guidance_scale: 7.5,
            seed: args.seed,
            shared_noise: true,
        };

        let mut gen_512_imgs = Vec::new();
        for chunk in sample_chars.chunks(args.batch.max(1)) {
            let mut valid_chars = Vec::new();
            let mut content_rgb = Vec::new();
            for &ch in chunk {
                if let Ok(c96) = render_content_glyph_96(&font, ch, res) {
                    valid_chars.push(ch);
                    let plane: Vec<f32> = c96
                        .iter()
                        .map(|&px| (f32::from(px) / 255.0) * 2.0 - 1.0)
                        .collect();
                    for _ in 0..3 {
                        content_rgb.extend_from_slice(&plane);
                    }
                }
            }
            if valid_chars.is_empty() {
                continue;
            }
            let raw96 = pipe.generate_raw96(&content_rgb, valid_chars.len(), gen_cfg, None)?;
            let sdfs = pipe.super_resolve_512(&raw96, valid_chars.len())?;
            for (i, ch) in valid_chars.iter().enumerate() {
                let u8_512: Vec<u8> = sdfs[i]
                    .iter()
                    .map(|&v| ((v * 12.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8)
                    .collect();
                save_gray_png(
                    &gen_dir.join(format!("{:02}_{ch}_512.png", gen_512_imgs.len())),
                    &u8_512,
                    512,
                    512,
                )?;
                gen_512_imgs.push(u8_512);
            }
        }

        // Render side-by-side Personalization Proof Sheet: Row 0 = Scanned Handwriting | Row 1 =
        // Generated Unseen 512px Glyphs
        let cols = gen_512_imgs.len().clamp(1, 12);
        let cell = 160_u32;
        let mut proof =
            RgbImage::from_pixel(cols as u32 * cell + 16, cell * 2 + 24, Rgb([245, 243, 238]));
        for i in 0..cols {
            if let Some(g) = scanned.glyphs.get(i) {
                let g_img = GrayImage::from_raw(res as u32, res as u32, g.img_96.clone())
                    .ok_or_else(|| anyhow::anyhow!("invalid scanned glyph"))?;
                let rz =
                    image::imageops::resize(&g_img, cell - 8, cell - 8, FilterType::CatmullRom);
                for y in 0..cell - 8 {
                    for x in 0..cell - 8 {
                        let v = rz.get_pixel(x, y).0[0];
                        proof.put_pixel(8 + (i as u32) * cell + 4 + x, 8 + y, Rgb([v, v, v]));
                    }
                }
            }
            if let Some(g512) = gen_512_imgs.get(i) {
                let g_img = GrayImage::from_raw(512, 512, g512.clone())
                    .ok_or_else(|| anyhow::anyhow!("invalid generated glyph"))?;
                let rz =
                    image::imageops::resize(&g_img, cell - 8, cell - 8, FilterType::CatmullRom);
                for y in 0..cell - 8 {
                    for x in 0..cell - 8 {
                        let v = rz.get_pixel(x, y).0[0];
                        proof.put_pixel(
                            8 + (i as u32) * cell + 4 + x,
                            16 + cell + y,
                            Rgb([v, v, v]),
                        );
                    }
                }
            }
        }
        proof.save(args.out.join("personal_font_proof.png"))?;

        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Personal handwriting font complete! trained={train_s:.1}s total={:.1}s | lora={} | \
             proof={}",
            t_all.elapsed().as_secs_f64(),
            lora_path.display(),
            args.out.join("personal_font_proof.png").display()
        )?;
        Ok(())
    }
}

#[cfg(not(feature = "font"))]
fn run_font_train(_args: FontTrainArgs) -> Result<()> {
    bail!("`tensa` was built without the `font` feature; rebuild with `--features font`");
}

#[cfg(feature = "font")]
#[allow(clippy::disallowed_methods)]
fn run_font_train(args: FontTrainArgs) -> Result<()> {
    if args.batch == 0 || args.grad_accum == 0 || args.steps == 0 || args.rank == 0 {
        bail!("--batch, --grad-accum, --steps, and --rank must all be >= 1");
    }
    let cfg = FontDiffuserConfig::default();
    let res = cfg.resolution;

    let master_pairs = load_glyph_pairs(&args.content_dir, &args.target_dir, res)?;
    if master_pairs.is_empty() {
        bail!(
            "no matching content/target image pairs found between {} and {}",
            args.content_dir.display(),
            args.target_dir.display()
        );
    }

    let style_dir = args.style_dir.as_deref().unwrap_or(&args.target_dir);
    let style_paths = collect_image_paths(style_dir, None)?;
    if style_paths.is_empty() {
        bail!("no style images found in {}", style_dir.display());
    }
    let mut style_refs_u8 = Vec::with_capacity(style_paths.len());
    for p in &style_paths {
        style_refs_u8.push(load_gray_square_u8(p, res)?);
    }

    let mut replay_fonts = Vec::new();
    if let Some(ref replay_root) = args.replay_dir {
        for entry in std::fs::read_dir(replay_root)
            .with_context(|| format!("failed to read replay root {}", replay_root.display()))?
        {
            let entry = entry?;
            let sub = entry.path();
            if sub.is_dir() {
                let rc = sub.join("content");
                let rt = sub.join("target");
                if rc.is_dir() && rt.is_dir() {
                    let pairs = load_glyph_pairs(&rc, &rt, res)?;
                    if pairs.len() >= 2 {
                        replay_fonts.push(pairs);
                    }
                }
            }
        }
    }

    let dataset = LoraTrainDataset {
        master_pairs,
        style_refs_u8,
        replay_fonts,
    };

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
        let train_cfg = LoraTrainConfig {
            rank: args.rank,
            alpha: args.alpha,
            steps: args.steps,
            micro_batch: args.batch,
            grad_accum: args.grad_accum,
            lr: args.lr,
            seed: args.seed,
            export_fp16: !args.fp32,
            ..LoraTrainConfig::default()
        };

        let t_load = Instant::now();
        let mut trainer = FontDiffuserLoraTrainer::load(dev, &args.base, cfg, train_cfg)
            .with_context(|| {
                format!(
                    "failed to initialize LoRA trainer from {}",
                    args.base.display()
                )
            })?;
        let load_ms = t_load.elapsed().as_millis();
        let total_params = trainer.lora_bank().total_params();
        let n_adapters = trainer.lora_bank().params.len();

        let mut stdout = io::stdout().lock();
        writeln!(
            stdout,
            "Loaded FontDiffuser LoRA trainer ({n_adapters} adapters, {:.2}M trainable params, \
             pairs={}, refs={}, replay_fonts={}) in {load_ms}ms",
            total_params as f64 / 1e6,
            dataset.master_pairs.len(),
            dataset.style_refs_u8.len(),
            dataset.replay_fonts.len(),
        )?;
        let _ = stdout.flush();
        drop(stdout);

        let log_every = args.log_every.max(1);
        let t_train = Instant::now();
        let last = trainer
            .train_and_export(&dataset, &args.out, |rep| {
                if rep.step == 1 || rep.step % log_every == 0 || rep.step == args.steps {
                    let sps = (rep.step as f64) / t_train.elapsed().as_secs_f64().max(1e-3);
                    let mut out = io::stdout().lock();
                    let _ = writeln!(
                        out,
                        "[step {:4}/{}] loss={:.4} (mse={:.4} off={:.4}) gnorm={:.3} lr={:.2e} | \
                         {:.2} step/s",
                        rep.step,
                        args.steps,
                        rep.loss,
                        rep.mse_loss,
                        rep.offset_loss,
                        rep.grad_norm,
                        rep.lr,
                        sps
                    );
                }
            })
            .context("FontDiffuser LoRA training failed")?;

        let total_s = t_train.elapsed().as_secs_f64();
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Exported EMA LoRA adapter -> {} (final_loss={:.4}, elapsed={total_s:.1}s)",
            args.out.display(),
            last.loss,
        )?;
        Ok(())
    }
}

#[cfg(feature = "font")]
fn load_glyph_pairs(content_dir: &Path, target_dir: &Path, size: usize) -> Result<Vec<GlyphPair>> {
    let c_paths = collect_image_paths(content_dir, None)?;
    let t_paths = collect_image_paths(target_dir, None)?;
    let mut t_map: BTreeMap<String, PathBuf> = BTreeMap::new();
    for p in t_paths {
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            t_map.insert(stem.to_owned(), p);
        }
    }
    let mut pairs = Vec::new();
    for cp in c_paths {
        if let Some(stem) = cp.file_stem().and_then(|s| s.to_str())
            && let Some(tp) = t_map.get(stem)
        {
            pairs.push(GlyphPair {
                content_u8: load_gray_square_u8(&cp, size)?,
                target_u8: load_gray_square_u8(tp, size)?,
            });
        }
    }
    Ok(pairs)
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
