//! End-to-end Wan 2.2 T2V / I2V generation pipeline (`Wan2.2-I2V-A14B` FP8, `Wan2.2-T2V-A14B`
//! FP8, and `Wan2.2-TI2V-5B`) with VRAM-budgeted stage lifecycle (`UMT5 -> VAE enc -> MoE DiT ->
//! VAE dec -> H.264 MP4`), LightX2V distilled LoRA merging, progress callbacks, and cooperative
//! cancellation (`clade:DES-460`, §2.2–§2.3).
#![forbid(unsafe_code)]

pub mod muxer;

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

pub use muxer::mux_rgb_frames_to_mp4;
use tensa_core::Backend;
use wan_core::{
    ActiveBackend, FlowMatchScheduler, Result, RgbFrame, WanDitConfig, WanError, WanExpertSlot,
    WanGenerationRequest, WanGpu, WanModelPaths, WanUmt5Config, WanVaeConfig, WanVariant,
    select_moe_expert,
};
use wan_dit::WanDualExpertDit;
use wan_umt5::WanUmt5Encoder;
use wan_vae::WanVae;

/// Progress event emitted during [`WanPipeline::generate`].
#[derive(Debug, Clone)]
pub struct WanProgress {
    /// Human-readable pipeline stage label.
    pub stage: String,
    /// Completed step index (0-based for current stage).
    pub step: usize,
    /// Total steps in current stage.
    pub total_steps: usize,
    /// Overall fraction in `[0.0, 1.0]`.
    pub fraction: f32,
}

/// Summary timings and metadata returned by [`WanPipeline::generate`].
#[derive(Debug, Clone)]
pub struct WanGenerationStats {
    /// Model variant executed.
    pub variant: WanVariant,
    /// Output width in pixels.
    pub width: usize,
    /// Output height in pixels.
    pub height: usize,
    /// Output frame count.
    pub num_frames: usize,
    /// Output frame rate (FPS).
    pub frame_rate: f32,
    /// Denoising step count.
    pub steps: usize,
    /// UMT5 text encoding duration in milliseconds.
    pub text_encode_ms: u64,
    /// DiT denoising loop duration in milliseconds.
    pub denoise_ms: u64,
    /// 3D VAE decoding duration in milliseconds.
    pub vae_decode_ms: u64,
    /// MP4 muxing duration in milliseconds.
    pub mux_ms: u64,
    /// Total wall-clock generation time in milliseconds.
    pub total_ms: u64,
}

/// Discovers Wan 2.2 checkpoints (`I2vA14b`, `T2vA14b`, or `Ti2v5b`) inside a local model
/// directory (matching both ComfyUI `split_files/` layout and flat HuggingFace cache layout).
#[derive(Debug, Clone)]
pub struct WanModelRegistry {
    root_dir: PathBuf,
}

impl WanModelRegistry {
    /// Creates a registry rooted at `root_dir`.
    #[must_use]
    pub const fn new(root_dir: PathBuf) -> Self {
        Self { root_dir }
    }

    /// Root directory of this registry.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Resolves on-disk safetensors and tokenizer paths for the Wan 2.2 checkpoint installed under
    /// `root_dir`.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if any required component is missing.
    pub fn discover(&self) -> Result<WanModelPaths> {
        self.discover_variant(None, None)
    }

    /// Resolves on-disk safetensors and tokenizer paths, optionally targeting a specific
    /// [`WanVariant`] (useful when A14B and 5B files coexist in one HF snapshot) and/or supplying
    /// an external `tokenizer.json` fallback path (e.g. cached `google/umt5-xxl`).
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if any required component is missing.
    pub fn discover_variant(
        &self,
        preferred: Option<WanVariant>,
        tokenizer_fallback: Option<&Path>,
    ) -> Result<WanModelPaths> {
        let files = collect_files_recursive(&self.root_dir)?;

        let find_matching = |needles: &[&str], ext: &str| -> Option<PathBuf> {
            files.iter().find_map(|p| {
                let name = p.file_name()?.to_string_lossy().to_ascii_lowercase();
                if !name.ends_with(ext) || (!needles.contains(&"lora") && name.contains("lora")) {
                    return None;
                }
                needles.iter().all(|n| name.contains(n)).then(|| p.clone())
            })
        };

        let i2v_high = find_matching(&["wan2.2", "i2v", "high_noise"], ".safetensors")
            .or_else(|| find_matching(&["i2v", "high_noise", "14b"], ".safetensors"));
        let i2v_low = find_matching(&["wan2.2", "i2v", "low_noise"], ".safetensors")
            .or_else(|| find_matching(&["i2v", "low_noise", "14b"], ".safetensors"));

        let t2v_high = find_matching(&["wan2.2", "t2v", "high_noise"], ".safetensors")
            .or_else(|| find_matching(&["t2v", "high_noise", "14b"], ".safetensors"));
        let t2v_low = find_matching(&["wan2.2", "t2v", "low_noise"], ".safetensors")
            .or_else(|| find_matching(&["t2v", "low_noise", "14b"], ".safetensors"));

        let ti2v_5b = find_matching(&["wan2.2", "ti2v", "5b"], ".safetensors")
            .or_else(|| find_matching(&["ti2v_5b"], ".safetensors"));

        let (variant, dit_high_paths, dit_low_paths) = match preferred {
            Some(WanVariant::I2vA14b) => match (i2v_high, i2v_low) {
                (Some(h), Some(l)) => (WanVariant::I2vA14b, vec![h], vec![l]),
                _ => {
                    return Err(WanError::Weight(format!(
                        "Wan2.2-I2V-A14B high/low-noise checkpoints not found under {}",
                        self.root_dir.display()
                    )));
                }
            },
            Some(WanVariant::T2vA14b) => match (t2v_high, t2v_low) {
                (Some(h), Some(l)) => (WanVariant::T2vA14b, vec![h], vec![l]),
                _ => {
                    return Err(WanError::Weight(format!(
                        "Wan2.2-T2V-A14B high/low-noise checkpoints not found under {}",
                        self.root_dir.display()
                    )));
                }
            },
            Some(WanVariant::Ti2v5b) => match ti2v_5b {
                Some(single) => (WanVariant::Ti2v5b, vec![single], Vec::new()),
                None => {
                    return Err(WanError::Weight(format!(
                        "Wan2.2-TI2V-5B checkpoint not found under {}",
                        self.root_dir.display()
                    )));
                }
            },
            None => {
                if let (Some(h), Some(l)) = (i2v_high, i2v_low) {
                    (WanVariant::I2vA14b, vec![h], vec![l])
                } else if let (Some(h), Some(l)) = (t2v_high, t2v_low) {
                    (WanVariant::T2vA14b, vec![h], vec![l])
                } else if let Some(single) = ti2v_5b {
                    (WanVariant::Ti2v5b, vec![single], Vec::new())
                } else {
                    return Err(WanError::Weight(format!(
                        "no Wan 2.2 DiT checkpoint found under {} (expected \
                         wan2.2_{{i2v,t2v}}_{{high,low}}_noise_14B*.safetensors or \
                         wan2.2_ti2v_5B*.safetensors)",
                        self.root_dir.display()
                    )));
                }
            }
        };

        // Optional LightX2V / CausVid distilled LoRAs.
        let (lora_high_path, lora_low_path) = match variant {
            WanVariant::I2vA14b => (
                find_matching(&["i2v", "lora", "high_noise"], ".safetensors"),
                find_matching(&["i2v", "lora", "low_noise"], ".safetensors"),
            ),
            WanVariant::T2vA14b => (
                find_matching(&["t2v", "lora", "high_noise"], ".safetensors"),
                find_matching(&["t2v", "lora", "low_noise"], ".safetensors"),
            ),
            WanVariant::Ti2v5b => (None, None),
        };

        // UMT5-XXL text encoder.
        let umt5 = find_matching(&["umt5", "xxl"], ".safetensors")
            .or_else(|| find_matching(&["umt5"], ".safetensors"))
            .ok_or_else(|| {
                WanError::Weight(format!(
                    "missing UMT5-XXL safetensors under {}",
                    self.root_dir.display()
                ))
            })?;

        // UMT5 tokenizer.json (inside model dir or companion fallback).
        let tokenizer_path = find_matching(&["tokenizer"], ".json")
            .or_else(|| {
                tokenizer_fallback
                    .filter(|p| p.is_file())
                    .map(Path::to_path_buf)
            })
            .ok_or_else(|| {
                WanError::Weight(format!(
                    "missing UMT5 tokenizer.json under {}",
                    self.root_dir.display()
                ))
            })?;

        // Matching Wan 2.1 (A14B) or Wan 2.2 (TI2V-5B) Causal 3D VAE.
        let vae_path = match variant {
            WanVariant::I2vA14b | WanVariant::T2vA14b => {
                find_matching(&["wan_2.1_vae"], ".safetensors")
                    .or_else(|| find_matching(&["wan2.1", "vae"], ".safetensors"))
                    .or_else(|| find_matching(&["vae"], ".safetensors"))
            }
            WanVariant::Ti2v5b => find_matching(&["wan2.2_vae"], ".safetensors")
                .or_else(|| find_matching(&["wan_2.2_vae"], ".safetensors"))
                .or_else(|| find_matching(&["vae"], ".safetensors")),
        }
        .ok_or_else(|| {
            WanError::Weight(format!(
                "missing Wan 3D VAE safetensors under {}",
                self.root_dir.display()
            ))
        })?;

        Ok(WanModelPaths {
            variant,
            dit_high_paths,
            dit_low_paths,
            lora_high_path,
            lora_low_path,
            umt5_paths: vec![umt5],
            tokenizer_path,
            vae_path,
        })
    }
}

#[allow(clippy::disallowed_methods)]
fn collect_files_recursive(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.exists() {
        return Err(WanError::Weight(format!(
            "Wan model directory does not exist: {}",
            dir.display()
        )));
    }
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        for entry in std::fs::read_dir(&cur)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Cached sub-modules held between requests when GPU VRAM headroom allows (fully cleared by
/// [`WanPipeline::evict_cache`] so idle eviction reclaims GPU memory back to `0 MiB`).
#[derive(Debug, Default)]
struct CachedComponents {
    vae: Option<WanVae>,
    umt5: Option<WanUmt5Encoder>,
    dit: Option<(f32, WanDualExpertDit)>,
}

/// Minimum GPU VRAM (36 GiB) to keep both LoRA-merged 14B DiT experts (~26.8 GiB) resident across
/// requests (A100-40GB, L40S-48GB, H100-80GB, G4-96GB, 64 GB+ Apple Silicon).
const DUAL_EXPERT_RESIDENT_MIN_VRAM: u64 = 36 * 1024 * 1024 * 1024;

/// Minimum GPU VRAM (38 GiB) to also keep UMT5-XXL (~4.3 GiB) resident alongside both DiT experts
/// (~31.4 GiB total weights + ~3.3 GiB shared scratch = ~34.7 GiB < 39.5 GiB on A100-40GB /
/// L40S-48GB / H100-80GB / G4-96GB / 64 GB+ Apple Silicon).
const UMT5_RESIDENT_MIN_VRAM: u64 = 38 * 1024 * 1024 * 1024;

/// Thread-safe Wan 2.2 T2V / I2V generation pipeline sharing a single [`ActiveBackend`] (Metal on
/// macOS, CUDA on NVIDIA L40S / Ada / Hopper).
pub struct WanPipeline {
    gpu: Arc<WanGpu>,
    paths: WanModelPaths,
    dit_cfg: WanDitConfig,
    vae_cfg: WanVaeConfig,
    umt5_cfg: WanUmt5Config,
    cache: Mutex<CachedComponents>,
}

impl std::fmt::Debug for WanPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WanPipeline")
            .field("variant", &self.paths.variant)
            .field("device", &self.gpu.device_name())
            .finish_non_exhaustive()
    }
}

impl WanPipeline {
    /// Opens a Wan 2.2 pipeline on the shared [`ActiveBackend`] from a local model directory.
    ///
    /// # Errors
    /// Returns [`WanError`] if checkpoint discovery or GPU shader binding fails.
    pub fn from_shared(shared: Arc<ActiveBackend>, model_dir: PathBuf) -> Result<Self> {
        let registry = WanModelRegistry::new(model_dir);
        let paths = registry.discover()?;
        Self::from_paths(shared, paths)
    }

    /// Opens a specific Wan 2.2 variant on the shared [`ActiveBackend`], with an optional
    /// companion `tokenizer.json` fallback path.
    ///
    /// # Errors
    /// Returns [`WanError`] if checkpoint discovery or GPU shader binding fails.
    pub fn from_shared_variant(
        shared: Arc<ActiveBackend>,
        model_dir: PathBuf,
        preferred: Option<WanVariant>,
        tokenizer_fallback: Option<&Path>,
    ) -> Result<Self> {
        let registry = WanModelRegistry::new(model_dir);
        let paths = registry.discover_variant(preferred, tokenizer_fallback)?;
        Self::from_paths(shared, paths)
    }

    /// GPU device name backing this pipeline.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.gpu.device_name()
    }

    /// Current GPU allocated bytes reported by the shared backend.
    #[must_use]
    pub fn gpu_allocated_bytes(&self) -> usize {
        self.gpu.runtime().current_allocated_bytes()
    }

    /// Opens a Wan 2.2 pipeline from explicit resolved [`WanModelPaths`].
    ///
    /// # Errors
    /// Returns [`WanError`] if GPU shader binding fails.
    pub fn from_paths(shared: Arc<ActiveBackend>, paths: WanModelPaths) -> Result<Self> {
        let gpu = Arc::new(WanGpu::from_shared(shared)?);
        let dit_cfg = match paths.variant {
            WanVariant::I2vA14b => WanDitConfig::i2v_a14b(),
            WanVariant::T2vA14b => WanDitConfig::t2v_a14b(),
            WanVariant::Ti2v5b => WanDitConfig::ti2v_5b(),
        };
        let vae_cfg = match paths.variant {
            WanVariant::I2vA14b | WanVariant::T2vA14b => WanVaeConfig::wan21(),
            WanVariant::Ti2v5b => WanVaeConfig::wan22(),
        };
        Ok(Self {
            gpu,
            paths,
            dit_cfg,
            vae_cfg,
            umt5_cfg: WanUmt5Config::default(),
            cache: Mutex::new(CachedComponents::default()),
        })
    }

    /// Detected model variant (`I2vA14b`, `T2vA14b`, or `Ti2v5b`).
    #[must_use]
    pub const fn variant(&self) -> WanVariant {
        self.paths.variant
    }

    /// Whether distilled LightX2V / CausVid LoRAs are installed alongside this checkpoint.
    #[must_use]
    pub const fn has_distilled_lora(&self) -> bool {
        self.paths.lora_high_path.is_some()
    }

    /// Releases all cached GPU weight buffers so allocated memory returns to baseline (`0.00 GiB`).
    pub fn evict_cache(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.vae = None;
            guard.umt5 = None;
            guard.dit = None;
        }
        self.gpu.clear_scratch();
    }

    fn take_or_load_vae(&self) -> Result<WanVae> {
        if let Ok(mut guard) = self.cache.lock()
            && let Some(vae) = guard.vae.take()
        {
            return Ok(vae);
        }
        WanVae::load(&self.gpu, self.vae_cfg.clone(), &self.paths.vae_path)
    }

    fn store_vae(&self, vae: WanVae) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.vae = Some(vae);
        }
    }

    /// Runs end-to-end Wan 2.2 T2V or I2V generation and writes a playable H.264 MP4 to
    /// `output_mp4`.
    ///
    /// Stage lifecycle keeps peak VRAM comfortably below 22 GiB on 48 GB NVIDIA L40S:
    /// 1. Stage A: Load UMT5-XXL FP8 -> encode positive (and negative if CFG > 1.0) prompt -> evict
    ///    UMT5 immediately.
    /// 2. Stage B (I2V): Load 3D VAE -> encode first-frame conditioning -> evict VAE before 14B
    ///    DiT.
    /// 3. Stage C: FlowMatch UniPC-BH2 / Euler denoising loop with automatic MoE `high_noise ->
    ///    low_noise` expert handoff at `boundary_ratio` (and load-time LightX2V LoRA merge if
    ///    present) -> evict DiT.
    /// 4. Stage D: Load 3D VAE -> causal chunked decode -> H.264 MP4 mux (`+faststart`).
    ///
    /// # Errors
    /// Returns [`WanError`] on validation, cancellation, GPU execution, or muxer failure.
    pub fn generate<F>(
        &self,
        req: &WanGenerationRequest,
        output_mp4: &Path,
        mut on_progress: F,
        cancel: Option<&AtomicBool>,
    ) -> Result<WanGenerationStats>
    where
        F: FnMut(WanProgress),
    {
        req.validate(&self.dit_cfg, &self.vae_cfg)?;
        check_cancel(cancel)?;

        let t_total = Instant::now();
        let t_lat = 1 + (req.num_frames - 1) / self.vae_cfg.temporal_scale;
        let h_lat = req.height / self.vae_cfg.spatial_scale;
        let w_lat = req.width / self.vae_cfg.spatial_scale;

        let guidance_high = req.guidance_scale;
        let guidance_low = req.guidance_scale_low.unwrap_or(req.guidance_scale);
        let need_cfg = guidance_high > 1.0 + 1e-4 || guidance_low > 1.0 + 1e-4;

        let total_vram = self
            .gpu
            .shared_backend()
            .recommended_max_working_set_bytes();
        let keep_dual_dit = total_vram >= DUAL_EXPERT_RESIDENT_MIN_VRAM;
        let keep_umt5 = total_vram >= UMT5_RESIDENT_MIN_VRAM;

        // ------------------------------------------------------------------
        // Stage A: UMT5-XXL text encoding (cached on >=44 GiB GPUs, evicted otherwise)
        // ------------------------------------------------------------------
        on_progress(WanProgress {
            stage: "Encoding prompt (UMT5-XXL)".to_owned(),
            step: 0,
            total_steps: 1,
            fraction: 0.02,
        });
        let t_text = Instant::now();
        let (pos_embed_buf, neg_embed_buf) = {
            let cached_umt5 = self
                .cache
                .lock()
                .ok()
                .and_then(|mut guard| guard.umt5.take());
            let umt5 = match cached_umt5 {
                Some(u) => u,
                None => WanUmt5Encoder::load(
                    &self.gpu,
                    self.umt5_cfg.clone(),
                    &self.paths.umt5_paths,
                    &self.paths.tokenizer_path,
                )?,
            };
            let pos = umt5.encode(&self.gpu, &req.prompt)?;
            check_cancel(cancel)?;
            let neg = if need_cfg {
                Some(umt5.encode(&self.gpu, &req.negative_prompt)?)
            } else {
                None
            };
            if keep_umt5 && let Ok(mut guard) = self.cache.lock() {
                guard.umt5 = Some(umt5);
            }
            (pos, neg)
        };
        let text_encode_ms = u64::try_from(t_text.elapsed().as_millis()).unwrap_or(u64::MAX);
        check_cancel(cancel)?;

        // ------------------------------------------------------------------
        // Stage B: Optional I2V first-frame conditioning via cached 3D VAE (242 MiB)
        // ------------------------------------------------------------------
        let mut i2v_a14b_cond: Option<(Vec<f32>, Vec<f32>)> = None; // (mask[4,t,h,w], cond[16,t,h,w])
        let mut ti2v_5b_anchor: Option<Vec<f32>> = None; // [48, 1, h, w]

        if let Some(first_frame) = &req.first_frame {
            on_progress(WanProgress {
                stage: "Encoding first frame (I2V)".to_owned(),
                step: 0,
                total_steps: 1,
                fraction: 0.08,
            });
            let resized = resize_center_crop_rgb(first_frame, req.width, req.height)?;
            let vae = self.take_or_load_vae()?;
            let enc_res = (|| -> Result<()> {
                match self.paths.variant {
                    WanVariant::I2vA14b => {
                        // Build `num_frames` clip: frame 0 = conditioning image, frames 1.. =
                        // neutral 128 (~0.0).
                        let neutral = RgbFrame {
                            width: req.width,
                            height: req.height,
                            rgb: vec![128u8; req.width * req.height * 3],
                        };
                        let mut clip = Vec::with_capacity(req.num_frames);
                        clip.push(resized);
                        for _ in 1..req.num_frames {
                            clip.push(neutral.clone());
                        }
                        let (cond_lat, ct, ch, cw) = vae.encode_frames(&self.gpu, &clip)?;
                        if (ct, ch, cw) != (t_lat, h_lat, w_lat) {
                            return Err(WanError::InvalidInput(format!(
                                "I2V encoded latent ({ct},{ch},{cw}) != expected \
                                 ({t_lat},{h_lat},{w_lat})"
                            )));
                        }
                        // Official Wan 2.2 I2V mask: 4 channels, `1.0` at `ti == 0`, `0.0` at
                        // `ti > 0`.
                        let mut mask = vec![0.0_f32; 4 * t_lat * h_lat * w_lat];
                        for mc in 0..4 {
                            let base = (mc * t_lat) * h_lat * w_lat;
                            mask[base..base + h_lat * w_lat].fill(1.0);
                        }
                        i2v_a14b_cond = Some((mask, cond_lat));
                    }
                    WanVariant::Ti2v5b => {
                        let (z0, _, ch, cw) = vae.encode_frames(&self.gpu, &[resized])?;
                        if (ch, cw) != (h_lat, w_lat) {
                            return Err(WanError::InvalidInput(format!(
                                "TI2V-5B anchor latent ({ch},{cw}) != expected ({h_lat},{w_lat})"
                            )));
                        }
                        ti2v_5b_anchor = Some(z0);
                    }
                    WanVariant::T2vA14b => {
                        tracing::warn!(
                            "first_frame provided for T2V-A14B checkpoint; ignoring image \
                             conditioning"
                        );
                    }
                }
                Ok(())
            })();
            self.store_vae(vae);
            enc_res?;
        } else if self.paths.variant == WanVariant::I2vA14b {
            // T2V fallback on I2V checkpoint: zero mask & zero conditioning latent.
            let mask = vec![0.0_f32; 4 * t_lat * h_lat * w_lat];
            let cond = vec![0.0_f32; 16 * t_lat * h_lat * w_lat];
            i2v_a14b_cond = Some((mask, cond));
        }
        check_cancel(cancel)?;

        // ------------------------------------------------------------------
        // Stage C: FlowMatch Denoising Loop (with MoE High/Low Expert Switch)
        // ------------------------------------------------------------------
        let t_denoise = Instant::now();
        let out_c = self.dit_cfg.out_dim;
        let latent_elems = out_c * t_lat * h_lat * w_lat;
        let mut latents = sample_standard_normal(req.seed, latent_elems);

        // For TI2V-5B I2V, anchor latent frame 0 before step 0.
        if let Some(anchor) = &ti2v_5b_anchor {
            apply_ti2v_first_frame_anchor(&mut latents, anchor, out_c, t_lat, h_lat, w_lat);
        }

        let mut scheduler = FlowMatchScheduler::new(req.steps, req.shift, req.use_unipc)?;
        let sigmas = scheduler.sigmas().to_vec();
        let text_len = self.umt5_cfg.max_seq_len;

        {
            let cached_dit = if keep_dual_dit {
                self.cache.lock().ok().and_then(|mut guard| {
                    let matches = guard
                        .dit
                        .as_ref()
                        .is_some_and(|(s, _)| (s - req.lora_strength).abs() < 1e-6);
                    if matches {
                        guard.dit.take().map(|(_, d)| d)
                    } else {
                        guard.dit = None;
                        None
                    }
                })
            } else {
                None
            };
            let mut dit = cached_dit.unwrap_or_else(|| {
                WanDualExpertDit::new(
                    self.dit_cfg.clone(),
                    self.paths.dit_high_paths.clone(),
                    self.paths.dit_low_paths.clone(),
                    self.paths.lora_high_path.clone(),
                    self.paths.lora_low_path.clone(),
                    req.lora_strength,
                )
                .with_keep_both_resident(keep_dual_dit)
            });

            let denoise_res = (|| -> Result<()> {
                for (step_idx, &sigma) in sigmas.iter().enumerate().take(req.steps) {
                    check_cancel(cancel)?;
                    let timestep = sigma * 1000.0;
                    let expert = select_moe_expert(timestep, self.dit_cfg.boundary_ratio);
                    let expert_label = match expert {
                        WanExpertSlot::HighNoise => "high-noise",
                        WanExpertSlot::LowNoise => "low-noise",
                    };
                    on_progress(WanProgress {
                        stage: format!(
                            "Denoising step {}/{} ({expert_label})",
                            step_idx + 1,
                            req.steps
                        ),
                        step: step_idx,
                        total_steps: req.steps,
                        fraction: 0.12 + 0.73 * (step_idx as f32 / req.steps as f32),
                    });

                    // Build DiT input `[in_dim, t_lat, h_lat, w_lat]`.
                    let dit_in = if let Some((mask, cond)) = &i2v_a14b_cond {
                        let mut combined =
                            Vec::with_capacity(self.dit_cfg.in_dim * t_lat * h_lat * w_lat);
                        combined.extend_from_slice(&latents);
                        combined.extend_from_slice(mask);
                        combined.extend_from_slice(cond);
                        combined
                    } else {
                        latents.clone()
                    };

                    let first_frame_zero_t = ti2v_5b_anchor.is_some();
                    let vel_cond = dit.forward_for_timestep_with_options(
                        &self.gpu,
                        &dit_in,
                        t_lat,
                        h_lat,
                        w_lat,
                        timestep,
                        &pos_embed_buf,
                        text_len,
                        first_frame_zero_t,
                    )?;

                    let cfg_scale = match expert {
                        WanExpertSlot::HighNoise => guidance_high,
                        WanExpertSlot::LowNoise => guidance_low,
                    };
                    let velocity =
                        if let (Some(neg_buf), true) = (&neg_embed_buf, cfg_scale > 1.0 + 1e-4) {
                            check_cancel(cancel)?;
                            let vel_uncond = dit.forward_for_timestep_with_options(
                                &self.gpu,
                                &dit_in,
                                t_lat,
                                h_lat,
                                w_lat,
                                timestep,
                                neg_buf,
                                text_len,
                                first_frame_zero_t,
                            )?;
                            vel_uncond
                                .iter()
                                .zip(&vel_cond)
                                .map(|(&vu, &vc)| vu + cfg_scale * (vc - vu))
                                .collect()
                        } else {
                            vel_cond
                        };

                    scheduler.step(step_idx, &velocity, &mut latents)?;

                    // Re-anchor first latent frame for TI2V-5B I2V.
                    if let Some(anchor) = &ti2v_5b_anchor {
                        apply_ti2v_first_frame_anchor(
                            &mut latents,
                            anchor,
                            out_c,
                            t_lat,
                            h_lat,
                            w_lat,
                        );
                    }
                }
                Ok(())
            })();

            if keep_dual_dit && let Ok(mut guard) = self.cache.lock() {
                guard.dit = Some((req.lora_strength, dit));
            }
            denoise_res?;
        }
        let denoise_ms = u64::try_from(t_denoise.elapsed().as_millis()).unwrap_or(u64::MAX);
        check_cancel(cancel)?;

        // ------------------------------------------------------------------
        // Stage D: Causal 3D VAE decode (reusing cached 242 MiB VAE) -> H.264 MP4 mux
        // ------------------------------------------------------------------
        on_progress(WanProgress {
            stage: "Decoding 3D video latents (VAE)".to_owned(),
            step: 0,
            total_steps: 1,
            fraction: 0.87,
        });
        let t_vae = Instant::now();
        let frames = {
            let vae = self.take_or_load_vae()?;
            let dec_res = vae.decode_latents(&self.gpu, &latents, t_lat, h_lat, w_lat);
            self.store_vae(vae);
            dec_res?
        };
        let vae_decode_ms = u64::try_from(t_vae.elapsed().as_millis()).unwrap_or(u64::MAX);
        check_cancel(cancel)?;

        on_progress(WanProgress {
            stage: "Muxing H.264 MP4".to_owned(),
            step: 0,
            total_steps: 1,
            fraction: 0.96,
        });
        let t_mux = Instant::now();
        mux_rgb_frames_to_mp4(output_mp4, &frames, req.frame_rate)?;
        let mux_ms = u64::try_from(t_mux.elapsed().as_millis()).unwrap_or(u64::MAX);

        let total_ms = u64::try_from(t_total.elapsed().as_millis()).unwrap_or(u64::MAX);
        on_progress(WanProgress {
            stage: "Completed".to_owned(),
            step: 1,
            total_steps: 1,
            fraction: 1.0,
        });

        tracing::info!(
            variant = ?self.paths.variant,
            width = req.width,
            height = req.height,
            frames = frames.len(),
            steps = req.steps,
            text_encode_ms,
            denoise_ms,
            vae_decode_ms,
            mux_ms,
            total_ms,
            "Wan 2.2 video generation complete"
        );

        Ok(WanGenerationStats {
            variant: self.paths.variant,
            width: req.width,
            height: req.height,
            num_frames: frames.len(),
            frame_rate: req.frame_rate,
            steps: req.steps,
            text_encode_ms,
            denoise_ms,
            vae_decode_ms,
            mux_ms,
            total_ms,
        })
    }
}

fn check_cancel(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(WanError::Cancelled);
    }
    Ok(())
}

fn apply_ti2v_first_frame_anchor(
    latents: &mut [f32],
    anchor: &[f32],
    channels: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
) {
    let hw = h_lat * w_lat;
    for c in 0..channels {
        let dst_off = (c * t_lat) * hw;
        let src_off = c * hw;
        latents[dst_off..dst_off + hw].copy_from_slice(&anchor[src_off..src_off + hw]);
    }
}

/// Deterministic Box-Muller standard normal sampler (`N(0, 1)`) using SplitMix64.
pub fn sample_standard_normal(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_uniform = || -> f64 {
        // Strictly in `(0, 1)` to avoid `ln(0)`.
        let bits = (next_u64() >> 11) + 1;
        (bits as f64) / ((1u64 << 53) as f64 + 1.0)
    };

    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1 = next_uniform();
        let u2 = next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < count {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Aspect-ratio-preserving center crop + bilinear resize of an RGB24 frame to `(dst_w, dst_h)`.
///
/// # Errors
/// Returns [`WanError::InvalidInput`] if dimensions are zero or input length mismatches.
pub fn resize_center_crop_rgb(src: &RgbFrame, dst_w: usize, dst_h: usize) -> Result<RgbFrame> {
    if dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0 {
        return Err(WanError::InvalidInput(
            "resize_center_crop_rgb requires positive dimensions".to_owned(),
        ));
    }
    if src.width == dst_w && src.height == dst_h {
        return Ok(src.clone());
    }

    // Compute largest centered crop in `src` matching `dst_w / dst_h`.
    let src_w_f = src.width as f64;
    let src_h_f = src.height as f64;
    let dst_aspect = (dst_w as f64) / (dst_h as f64);
    let src_aspect = src_w_f / src_h_f;

    let (crop_w, crop_h, crop_x0, crop_y0) = if src_aspect > dst_aspect {
        let cw = src_h_f * dst_aspect;
        (cw, src_h_f, (src_w_f - cw) * 0.5, 0.0)
    } else {
        let ch = src_w_f / dst_aspect;
        (src_w_f, ch, 0.0, (src_h_f - ch) * 0.5)
    };

    let mut out = vec![0u8; dst_w * dst_h * 3];
    for dy in 0..dst_h {
        let sy = crop_y0 + ((dy as f64) + 0.5) * (crop_h / (dst_h as f64)) - 0.5;
        let y0 = sy.floor().clamp(0.0, (src.height - 1) as f64) as usize;
        let y1 = (y0 + 1).min(src.height - 1);
        let fy = (sy - (y0 as f64)).clamp(0.0, 1.0);

        for dx in 0..dst_w {
            let sx = crop_x0 + ((dx as f64) + 0.5) * (crop_w / (dst_w as f64)) - 0.5;
            let x0 = sx.floor().clamp(0.0, (src.width - 1) as f64) as usize;
            let x1 = (x0 + 1).min(src.width - 1);
            let fx = (sx - (x0 as f64)).clamp(0.0, 1.0);

            let idx00 = (y0 * src.width + x0) * 3;
            let idx01 = (y0 * src.width + x1) * 3;
            let idx10 = (y1 * src.width + x0) * 3;
            let idx11 = (y1 * src.width + x1) * 3;
            let dst_idx = (dy * dst_w + dx) * 3;

            for c in 0..3 {
                let top =
                    f64::from(src.rgb[idx00 + c]) * (1.0 - fx) + f64::from(src.rgb[idx01 + c]) * fx;
                let bot =
                    f64::from(src.rgb[idx10 + c]) * (1.0 - fx) + f64::from(src.rgb[idx11 + c]) * fx;
                let v = top * (1.0 - fy) + bot * fy;
                out[dst_idx + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbFrame::new(dst_w, dst_h, out)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_discover_i2v_a14b_comfyui_split_files_layout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::create_dir_all(root.join("split_files/diffusion_models")).expect("mkdir");
        std::fs::create_dir_all(root.join("split_files/loras")).expect("mkdir");
        std::fs::create_dir_all(root.join("split_files/text_encoders")).expect("mkdir");
        std::fs::create_dir_all(root.join("split_files/vae")).expect("mkdir");

        for rel in [
            "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "split_files/vae/wan_2.1_vae.safetensors",
            "tokenizer.json",
        ] {
            std::fs::write(root.join(rel), b"").expect("touch");
        }

        let reg = WanModelRegistry::new(root.to_path_buf());
        let paths = reg.discover().expect("discover");
        assert_eq!(paths.variant, WanVariant::I2vA14b);
        assert_eq!(paths.dit_high_paths.len(), 1);
        assert_eq!(paths.dit_low_paths.len(), 1);
        assert!(paths.lora_high_path.is_some());
        assert!(paths.lora_low_path.is_some());
    }

    #[test]
    fn test_should_sample_standard_normal_with_zero_mean_and_unit_variance() {
        let samples = sample_standard_normal(42, 40_000);
        let mean: f64 = samples.iter().map(|&v| f64::from(v)).sum::<f64>() / samples.len() as f64;
        let var: f64 = samples
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / samples.len() as f64;
        assert!(mean.abs() < 0.03, "mean={mean}");
        assert!((var - 1.0).abs() < 0.05, "var={var}");
    }

    #[test]
    fn test_should_resize_and_center_crop_rgb_preserving_constant_color() {
        let src = RgbFrame::new(16, 8, vec![200u8; 16 * 8 * 3]).expect("src");
        let dst = resize_center_crop_rgb(&src, 6, 6).expect("dst");
        assert_eq!((dst.width, dst.height), (6, 6));
        assert!(dst.rgb.iter().all(|&b| b == 200));
    }
}
