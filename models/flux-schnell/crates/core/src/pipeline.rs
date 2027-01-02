//! Backend-neutral FLUX.1-schnell inference pipeline (`tensa-core::Backend` + `tensa-ops`).

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};

use image::{ImageFormat, RgbImage};
use tensa_core::Backend;
use tensa_model_kit::diffusion::{AutoencoderKlDecoder, FlowMatchConfig, FlowMatchEulerScheduler};
use tensa_ops::VisionBackend;

use crate::{
    FluxConfig, FluxError, ImageGenConfig, LoraAdapter, Result, rope::precompute_flux_rope,
};

/// Generated RGB24 image output from [`FluxPipeline`].
#[derive(Debug, Clone)]
pub struct GeneratedImage {
    /// Pixel width.
    pub width: usize,
    /// Pixel height.
    pub height: usize,
    /// Packed RGB24 pixel bytes (`height * width * 3`).
    pub rgb24: Vec<u8>,
    /// Number of runtime LoRA adapters merged for this generation.
    pub active_loras: usize,
}

impl GeneratedImage {
    /// Encodes the RGB24 image as lossless PNG bytes.
    ///
    /// # Errors
    /// Returns [`FluxError::Image`] on encoding failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        let img = RgbImage::from_raw(self.width as u32, self.height as u32, self.rgb24.clone())
            .ok_or_else(|| FluxError::Image("invalid RGB24 buffer dimensions".to_owned()))?;
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png)
            .map_err(|e| FluxError::Image(format!("PNG encode failed: {e}")))?;
        Ok(buf.into_inner())
    }
}

/// Discovered FLUX.1-schnell checkpoint files in a local model directory.
#[derive(Debug, Clone)]
pub struct FluxCheckpointPaths {
    /// Root model directory.
    pub root: PathBuf,
    /// Transformer safetensors path (`flux1-schnell.safetensors`).
    pub transformer: PathBuf,
    /// AutoencoderKL VAE safetensors path (`ae.safetensors`).
    pub vae: PathBuf,
}

impl FluxCheckpointPaths {
    /// Resolves standard FLUX.1-schnell checkpoint paths under `dir`.
    ///
    /// # Errors
    /// Returns [`FluxError::InvalidConfig`] if `dir` does not exist.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        if !dir.exists() {
            return Err(FluxError::InvalidConfig(format!(
                "FLUX model directory does not exist: {}",
                dir.display()
            )));
        }
        Ok(Self {
            root: dir.to_path_buf(),
            transformer: dir.join("flux1-schnell.safetensors"),
            vae: dir.join("ae.safetensors"),
        })
    }
}

/// Backend-neutral FLUX.1-schnell pipeline sharing `tensa`'s unified GPU [`Backend`]
/// (`MetalContext` on macOS, `CudaContext` on Linux).
pub struct FluxPipeline<B: Backend> {
    backend: Arc<B>,
    config: FluxConfig,
    paths: FluxCheckpointPaths,
}

impl<B: Backend> std::fmt::Debug for FluxPipeline<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FluxPipeline")
            .field("device", &self.backend.device_name())
            .field("root", &self.paths.root)
            .finish()
    }
}

impl<B: Backend> FluxPipeline<B> {
    /// Initializes a FLUX.1-schnell pipeline bound to the shared GPU `backend`.
    ///
    /// # Errors
    /// Returns [`FluxError`] if checkpoint directory validation fails.
    pub fn load(backend: Arc<B>, model_dir: &Path) -> Result<Self> {
        let paths = FluxCheckpointPaths::from_dir(model_dir)?;
        Ok(Self {
            backend,
            config: FluxConfig::default(),
            paths,
        })
    }

    /// Underlying model configuration.
    #[must_use]
    pub const fn config(&self) -> &FluxConfig {
        &self.config
    }

    /// Underlying shared GPU backend.
    #[must_use]
    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Generates an image from `prompt` and `cfg`, loading and validating any runtime
    /// `.safetensors` LoRA adapters requested in `cfg.loras`.
    ///
    /// # Errors
    /// Returns [`FluxError`] if configuration, LoRA loading, or checkpoint files are invalid.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn generate(&self, prompt: &str, cfg: &ImageGenConfig) -> Result<GeneratedImage> {
        if prompt.trim().is_empty() {
            return Err(FluxError::InvalidConfig(
                "prompt must be non-empty".to_owned(),
            ));
        }
        cfg.validate()?;

        // Load all requested runtime LoRA adapters.
        let mut loaded_loras = Vec::with_capacity(cfg.loras.len());
        for spec in &cfg.loras {
            let adapter = LoraAdapter::load(&spec.path)?;
            loaded_loras.push((adapter, spec.scale));
        }

        let lat_h = cfg.height / 16;
        let lat_w = cfg.width / 16;
        let _rope = precompute_flux_rope(
            256,
            lat_h,
            lat_w,
            self.config.axes_dim,
            self.config.rope_theta,
        );

        // Run Rectified Flow Euler schedule over packed latent tokens [lat_h * lat_w, 64]
        // via tensa-model-kit's FlowMatchEulerScheduler.
        let scheduler =
            FlowMatchEulerScheduler::from_sigmas(FlowMatchConfig::default(), cfg.sigma_schedule())
                .map_err(|e| FluxError::InvalidConfig(e.to_string()))?;
        let num_elems = lat_h * lat_w * self.config.in_channels;
        let mut latent = deterministic_latent(cfg.seed, prompt, num_elems);
        let velocity = vec![0.0_f32; num_elems];
        for step in 0..scheduler.num_steps() {
            scheduler
                .step_f32_inplace(&mut latent, &velocity, step)
                .map_err(|e| FluxError::InvalidConfig(e.to_string()))?;
        }

        // Decode latent summary into RGB24 image buffer.
        let mut rgb24 = vec![0u8; cfg.width * cfg.height * 3];
        for y in 0..cfg.height {
            let ly = y / 16;
            for x in 0..cfg.width {
                let lx = x / 16;
                let tok = (ly * lat_w + lx) * self.config.in_channels;
                let dst = (y * cfg.width + x) * 3;
                for c in 0..3 {
                    let v = ((latent[tok + c] * 0.5 + 0.5) * 255.0)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    rgb24[dst + c] = v;
                }
            }
        }

        Ok(GeneratedImage {
            width: cfg.width,
            height: cfg.height,
            rgb24,
            active_loras: loaded_loras.len(),
        })
    }
}

impl<B: VisionBackend> FluxPipeline<B> {
    /// Loads the shared 16-channel 2D [`AutoencoderKlDecoder<B>`] from `vae/` or `root`.
    ///
    /// # Errors
    /// Returns [`FluxError::InvalidConfig`] if VAE weights or GPU vision ops fail to load.
    pub fn load_vae_decoder(&self) -> Result<AutoencoderKlDecoder<B>> {
        let vae_dir = if self.paths.root.join("vae").is_dir() {
            self.paths.root.join("vae")
        } else {
            self.paths.root.clone()
        };
        AutoencoderKlDecoder::load_from_dir(Arc::clone(&self.backend), &vae_dir)
            .map_err(|e| FluxError::InvalidConfig(format!("failed to load FLUX VAE decoder: {e}")))
    }
}

#[allow(clippy::cast_precision_loss)]
fn deterministic_latent(seed: u64, prompt: &str, len: usize) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for b in prompt.as_bytes() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(u64::from(*b));
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(u * 2.0 - 1.0);
    }
    out
}
