//! End-to-end `Z-Image-Turbo` text-to-image and image-to-image denoising pipeline
//! (`clade:RFC-176`, `clade:DES-604`).
//!
//! Orchestrates:
//! 1. Prompt conditioning via [`InProcessConditioner<B>`] (e.g. [`crate::Qwen3TextConditioner`] or
//!    [`crate::PrecomputedConditioner`]).
//! 2. Deterministic SplitMix64 + Box-Muller Gaussian latent initialization (or Rectified-Flow I2I
//!    `add_noise` when `init_latent` is provided).
//! 3. [`FlowMatchEulerScheduler`] denoising loop with [`FlowMatchConfig::z_image_turbo_default`]
//!    (or dynamic resolution shift) and optional two-pass Classifier-Free Guidance + Phi-rescale.
//! 4. Unpatchified `[16, height / 8, width / 8]` FP32 latent output and optional 16-channel VAE RGB
//!    decoding via [`LatentVaeDecoder<B>`].
#![forbid(unsafe_code)]

use std::{f64::consts::TAU, fmt, path::Path, sync::Arc};

use tensa_core::{Backend, DeviceBuffer};
use tensa_model_kit::diffusion::{
    FlowMatchConfig, FlowMatchEulerScheduler, InProcessConditioner, apply_cfg,
};

use crate::{
    config::{ZImageConfig, ZImageGenOptions},
    dit::{ZImageTransformer, patchify_latent_f32, unpatchify_latent_f32},
    error::{Result, ZImageError},
    vae::{LatentVaeDecoder, ZImageRgb},
    weights::ZImageTransformerWeights,
};

/// Deterministic SplitMix64 PRNG for bit-reproducible initial Gaussian latents across all
/// platforms and backends.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1_u64 << 53) as f64)
    }
}

/// Samples `len` independent standard normal $\mathcal{N}(0, 1)$ floats deterministically from
/// `seed` via SplitMix64 + Box-Muller transform.
#[must_use]
pub fn sample_gaussian_latent(len: usize, seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let u1 = rng.next_open01().max(1e-15);
        let u2 = rng.next_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        out.push((r * theta.cos()) as f32);
        i += 1;
        if i < len {
            out.push((r * theta.sin()) as f32);
            i += 1;
        }
    }
    out
}

/// Output produced by [`ZImagePipeline::generate`] and
/// [`ZImagePipeline::generate_with_init_latent`].
#[derive(Debug, Clone)]
pub struct ZImageOutput {
    /// Denoised channels-first FP32 latent `[latent_channels, latent_height, latent_width]`.
    pub latent: Vec<f32>,
    /// Latent channel count (`16`).
    pub latent_channels: usize,
    /// Latent spatial height (`height / 8`).
    pub latent_height: usize,
    /// Latent spatial width (`width / 8`).
    pub latent_width: usize,
    /// Target pixel width.
    pub width: usize,
    /// Target pixel height.
    pub height: usize,
    /// Actual number of Euler denoising steps executed (`<= options.steps` for I2I `strength <
    /// 1`).
    pub steps_executed: usize,
    /// Optional decoded RGB24 image when a [`LatentVaeDecoder`] is attached to the pipeline.
    pub rgb: Option<ZImageRgb>,
}

/// Backend-generic end-to-end `Z-Image-Turbo` image generation pipeline.
pub struct ZImagePipeline<B: Backend> {
    transformer: ZImageTransformer<B>,
    conditioner: Arc<dyn InProcessConditioner<B>>,
    scheduler_config: FlowMatchConfig,
    vae: Option<Arc<dyn LatentVaeDecoder<B>>>,
}

impl<B: Backend> fmt::Debug for ZImagePipeline<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZImagePipeline")
            .field("transformer", &self.transformer)
            .field("scheduler_config", &self.scheduler_config)
            .field("has_vae", &self.vae.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> ZImagePipeline<B> {
    /// Creates a pipeline from an initialized [`ZImageTransformer<B>`] and prompt conditioner,
    /// defaulting to [`FlowMatchConfig::z_image_turbo_default()`].
    #[must_use]
    pub fn new(
        transformer: ZImageTransformer<B>,
        conditioner: Arc<dyn InProcessConditioner<B>>,
    ) -> Self {
        Self {
            transformer,
            conditioner,
            scheduler_config: FlowMatchConfig::z_image_turbo_default(),
            vae: None,
        }
    }

    /// Loads a [`ZImageTransformer<B>`] checkpoint from `weights_path` (SafeTensors BF16 /
    /// Block-FP8 / MLX-affine or GGUF via [`tensa_model_kit::ModelWeightLoader::open_auto`]) and
    /// assembles a ready-to-run [`ZImagePipeline<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on config/weight loading or kernel initialization failure.
    pub fn load_with_backend(
        dev: Arc<B>,
        lib: &B::Library,
        weights_path: &Path,
        config: ZImageConfig,
        conditioner: Arc<dyn InProcessConditioner<B>>,
    ) -> Result<Self> {
        let weights = ZImageTransformerWeights::load(Arc::clone(&dev), weights_path, config)?;
        let transformer = ZImageTransformer::new(dev, lib, weights)?;
        Ok(Self::new(transformer, conditioner))
    }

    /// Overrides the [`FlowMatchConfig`] (for example enabling resolution-dependent dynamic time
    /// shifting).
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::ModelKit`] if `scheduler_config` fails validation.
    pub fn with_scheduler_config(mut self, scheduler_config: FlowMatchConfig) -> Result<Self> {
        scheduler_config.validate()?;
        self.scheduler_config = scheduler_config;
        Ok(self)
    }

    /// Attaches a 16-channel [`LatentVaeDecoder<B>`] so generated outputs include decoded RGB24
    /// pixels.
    #[must_use]
    pub fn with_vae_decoder(mut self, vae: Arc<dyn LatentVaeDecoder<B>>) -> Self {
        self.vae = Some(vae);
        self
    }

    /// Borrows the underlying S3-DiT transformer.
    #[must_use]
    pub const fn transformer(&self) -> &ZImageTransformer<B> {
        &self.transformer
    }

    /// Borrows the underlying S3-DiT transformer mutably.
    #[must_use]
    pub const fn transformer_mut(&mut self) -> &mut ZImageTransformer<B> {
        &mut self.transformer
    }

    /// Borrows the active [`FlowMatchConfig`].
    #[must_use]
    pub const fn scheduler_config(&self) -> &FlowMatchConfig {
        &self.scheduler_config
    }

    /// Runs text-to-image generation from pure Gaussian noise.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on invalid options, conditioning error, or backend execution error.
    pub fn generate(
        &mut self,
        prompt: &str,
        negative_prompt: Option<&str>,
        options: &ZImageGenOptions,
    ) -> Result<ZImageOutput> {
        self.generate_with_init_latent(prompt, negative_prompt, None, options)
    }

    /// Runs text-to-image (`init_latent = None`) or image-to-image / SDEdit (`init_latent =
    /// Some(clean_latent)`) generation.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on invalid options, mismatched `init_latent` length, conditioning
    /// failure, non-finite numerical output, or backend execution failure.
    pub fn generate_with_init_latent(
        &mut self,
        prompt: &str,
        negative_prompt: Option<&str>,
        init_latent: Option<&[f32]>,
        options: &ZImageGenOptions,
    ) -> Result<ZImageOutput> {
        options.validate()?;
        let cfg = self.transformer.config().clone();
        let patch_size = cfg.patch_size();
        let channels = cfg.in_channels;
        let (lat_h, lat_w) = options.latent_dims();
        let (grid_h, grid_w) = options.patch_grid(patch_size)?;
        let img_len = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| ZImageError::InvalidInput("grid_h * grid_w overflow".to_owned()))?;
        let latent_elems = channels
            .checked_mul(lat_h)
            .and_then(|v| v.checked_mul(lat_w))
            .ok_or_else(|| ZImageError::InvalidInput("latent element count overflow".to_owned()))?;

        let use_cfg = options.uses_cfg();
        let (cond_emb, uncond_emb) = if use_cfg {
            let (c, u) = self
                .conditioner
                .encode_prompt_pair(prompt, negative_prompt)?;
            (c, Some(u))
        } else {
            (self.conditioner.encode_prompt(prompt)?, None)
        };

        if cond_emb.text_dim != cfg.cap_feat_dim {
            return Err(ZImageError::InvalidInput(format!(
                "conditioner text_dim ({}) != config.cap_feat_dim ({})",
                cond_emb.text_dim, cfg.cap_feat_dim
            )));
        }

        let scheduler = FlowMatchEulerScheduler::new(
            self.scheduler_config.clone(),
            options.steps,
            Some(img_len),
        )?;

        let noise = sample_gaussian_latent(latent_elems, options.seed);
        let (mut latent, start_step) = match init_latent {
            Some(clean) => {
                if clean.len() != latent_elems {
                    return Err(ZImageError::InvalidInput(format!(
                        "init_latent len ({}) != expected {latent_elems} ([{channels}, {lat_h}, \
                         {lat_w}])",
                        clean.len()
                    )));
                }
                let start = scheduler.start_step_for_strength(options.strength)?;
                let noised = scheduler.add_noise_at_step(clean, &noise, start)?;
                (noised, start)
            }
            None => (noise, 0),
        };

        let mut steps_executed = 0usize;
        for step in start_step..scheduler.num_steps() {
            let sigma = scheduler.sigmas()[step];
            let patches = patchify_latent_f32(&latent, channels, lat_h, lat_w, patch_size)?;
            let v_cond = self.transformer.forward_patches_f32(
                &patches,
                cond_emb.token_embeddings.view(),
                cond_emb.seq_len,
                grid_h,
                grid_w,
                sigma,
            )?;

            let v_patches = if let Some(uncond) = &uncond_emb {
                let v_uncond = self.transformer.forward_patches_f32(
                    &patches,
                    uncond.token_embeddings.view(),
                    uncond.seq_len,
                    grid_h,
                    grid_w,
                    sigma,
                )?;
                apply_cfg(
                    &v_cond,
                    &v_uncond,
                    options.guidance_scale,
                    options.cfg_rescale,
                )?
            } else {
                v_cond
            };

            let vel_latent = unpatchify_latent_f32(&v_patches, channels, lat_h, lat_w, patch_size)?;
            scheduler.step_f32_inplace(&mut latent, &vel_latent, step)?;
            steps_executed += 1;
        }

        if !latent.iter().all(|v| v.is_finite()) {
            return Err(ZImageError::Numerical(
                "denoised latent contains non-finite values".to_owned(),
            ));
        }

        let rgb = match &self.vae {
            Some(vae) => Some(vae.decode_latent_to_rgb(&latent, lat_h, lat_w)?),
            None => None,
        };

        Ok(ZImageOutput {
            latent,
            latent_channels: channels,
            latent_height: lat_h,
            latent_width: lat_w,
            width: options.width,
            height: options.height,
            steps_executed,
            rgb,
        })
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl ZImagePipeline<tensa_metal::MetalContext> {
    /// Opens the default Apple Metal device, loads shared `tensa-ops` Metal pipelines, and builds
    /// a [`ZImagePipeline`] for the checkpoint at `weights_path`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on Metal initialization, shader loading, or weight loading error.
    pub fn load_metal(
        weights_path: &Path,
        config: ZImageConfig,
        conditioner: Arc<dyn InProcessConditioner<tensa_metal::MetalContext>>,
    ) -> Result<Self> {
        let dev = Arc::new(tensa_metal::MetalContext::new()?);
        Self::load_with_metal_context(dev, weights_path, config, conditioner)
    }

    /// Loads a [`ZImagePipeline`] onto an existing shared Apple Metal context.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on library loading or weight loading error.
    pub fn load_with_metal_context(
        dev: Arc<tensa_metal::MetalContext>,
        weights_path: &Path,
        config: ZImageConfig,
        conditioner: Arc<dyn InProcessConditioner<tensa_metal::MetalContext>>,
    ) -> Result<Self> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&dev))?;
        Self::load_with_backend(dev, lib.library(), weights_path, config, conditioner)
    }
}

#[cfg(feature = "cuda")]
impl ZImagePipeline<tensa_cuda::CudaContext> {
    /// Opens the default NVIDIA CUDA device, compiles shared `tensa-ops` CUDA kernels via NVRTC,
    /// and builds a [`ZImagePipeline`] for the checkpoint at `weights_path`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on CUDA initialization, NVRTC compilation, or weight loading error.
    pub fn load_cuda(
        weights_path: &Path,
        config: ZImageConfig,
        conditioner: Arc<dyn InProcessConditioner<tensa_cuda::CudaContext>>,
    ) -> Result<Self> {
        let dev = Arc::new(<tensa_cuda::CudaContext as tensa_core::Backend>::open()?);
        Self::load_with_cuda_context(dev, weights_path, config, conditioner)
    }

    /// Loads a [`ZImagePipeline`] onto an existing shared NVIDIA CUDA context.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on NVRTC compilation or weight loading error.
    pub fn load_with_cuda_context(
        dev: Arc<tensa_cuda::CudaContext>,
        weights_path: &Path,
        config: ZImageConfig,
        conditioner: Arc<dyn InProcessConditioner<tensa_cuda::CudaContext>>,
    ) -> Result<Self> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&dev))?;
        Self::load_with_backend(dev, lib.library(), weights_path, config, conditioner)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn sample_gaussian_latent_is_deterministic_and_zero_mean_unit_var() {
        let a = sample_gaussian_latent(4096, 12345);
        let b = sample_gaussian_latent(4096, 12345);
        let c = sample_gaussian_latent(4096, 54321);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.iter().all(|v| v.is_finite()));

        let mean = a.iter().map(|&v| f64::from(v)).sum::<f64>() / (a.len() as f64);
        let var = a
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (a.len() as f64);
        assert!(mean.abs() < 0.08, "mean drifted: {mean}");
        assert!((var - 1.0).abs() < 0.12, "var drifted: {var}");
    }
}
