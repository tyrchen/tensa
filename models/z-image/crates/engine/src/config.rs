//! Official `Tongyi-MAI/Z-Image-Turbo` S3-DiT architectural configuration and validated generation
//! options (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};
use tensa_model_kit::diffusion::DiTConfig;

use crate::error::{Result, ZImageError};

/// Maximum supported output image side length (pixels) to prevent accidental host/GPU OOM.
pub const MAX_IMAGE_SIDE_PX: usize = 8192;

/// Maximum supported denoising steps for [`ZImageGenOptions`].
pub const MAX_GEN_STEPS: usize = 100;

/// VAE spatial downsampling factor (`8x` for standard 16-channel FLUX / Z-Image AutoencoderKL).
pub const VAE_SPATIAL_SCALE: usize = 8;

const fn default_dim() -> usize {
    3840
}

const fn default_n_layers() -> usize {
    30
}

const fn default_n_refiner_layers() -> usize {
    2
}

const fn default_n_heads() -> usize {
    30
}

const fn default_n_kv_heads() -> usize {
    30
}

const fn default_axes_dims() -> [usize; 3] {
    [32, 48, 48]
}

const fn default_axes_lens() -> [usize; 3] {
    [1536, 512, 512]
}

const fn default_cap_feat_dim() -> usize {
    2560
}

const fn default_in_channels() -> usize {
    16
}

fn default_all_patch_size() -> Vec<usize> {
    vec![2]
}

fn default_all_f_patch_size() -> Vec<usize> {
    vec![1]
}

const fn default_norm_eps() -> f32 {
    1e-5
}

const fn default_qk_norm() -> bool {
    true
}

const fn default_rope_theta() -> f32 {
    256.0
}

const fn default_t_scale() -> f32 {
    1000.0
}

/// Architectural configuration matching official `Tongyi-MAI/Z-Image-Turbo`
/// `transformer/config.json` (6B Single-Stream Diffusion Transformer / S3-DiT).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ZImageConfig {
    /// Model hidden width (`3840` for Z-Image-Turbo 6B).
    #[serde(default = "default_dim")]
    pub dim: usize,
    /// Number of main unified single-stream S3-DiT layers (`30`).
    #[serde(default = "default_n_layers")]
    pub n_layers: usize,
    /// Number of modality-specific refiner layers (`noise_refiner` and `context_refiner`, `2`).
    #[serde(default = "default_n_refiner_layers")]
    pub n_refiner_layers: usize,
    /// Number of query attention heads (`30`).
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    /// Number of key/value attention heads (`30`, supports GQA when `< n_heads`).
    #[serde(default = "default_n_kv_heads")]
    pub n_kv_heads: usize,
    /// Per-axis 3D rotary channel widths `[d_t, d_h, d_w]` (`[32, 48, 48]`).
    #[serde(default = "default_axes_dims")]
    pub axes_dims: [usize; 3],
    /// Maximum coordinate span per rotary axis `[max_t, max_h, max_w]` (`[1536, 512, 512]`).
    #[serde(default = "default_axes_lens")]
    pub axes_lens: [usize; 3],
    /// Input caption hidden width emitted by the Qwen3 text conditioner (`2560`).
    #[serde(default = "default_cap_feat_dim")]
    pub cap_feat_dim: usize,
    /// Latent channel count (`16` for FLUX / Z-Image AutoencoderKL).
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    /// Supported spatial patch sizes (`[2]`).
    #[serde(default = "default_all_patch_size")]
    pub all_patch_size: Vec<usize>,
    /// Supported temporal frame patch sizes (`[1]`).
    #[serde(default = "default_all_f_patch_size")]
    pub all_f_patch_size: Vec<usize>,
    /// RMSNorm epsilon (`1e-5`).
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f32,
    /// Whether per-head QK-RMSNorm is applied prior to RoPE (`true`).
    #[serde(default = "default_qk_norm")]
    pub qk_norm: bool,
    /// Base frequency for 3D axial RoPE (`256.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Multiplicative timestep scale applied to `[0, 1]` flow sigmas (`1000.0`).
    #[serde(default = "default_t_scale")]
    pub t_scale: f32,
    /// Optional explicit SwiGLU FFN intermediate width; defaults to
    /// `((dim * 8 / 3 + 255) / 256) * 256` (`10240` for `dim = 3840`).
    #[serde(default)]
    pub ffn_hidden_dim: Option<usize>,
}

impl Default for ZImageConfig {
    fn default() -> Self {
        Self::z_image_turbo_6b()
    }
}

impl ZImageConfig {
    /// Returns the official `Tongyi-MAI/Z-Image-Turbo` 6B S3-DiT configuration.
    #[must_use]
    pub fn z_image_turbo_6b() -> Self {
        Self {
            dim: default_dim(),
            n_layers: default_n_layers(),
            n_refiner_layers: default_n_refiner_layers(),
            n_heads: default_n_heads(),
            n_kv_heads: default_n_kv_heads(),
            axes_dims: default_axes_dims(),
            axes_lens: default_axes_lens(),
            cap_feat_dim: default_cap_feat_dim(),
            in_channels: default_in_channels(),
            all_patch_size: default_all_patch_size(),
            all_f_patch_size: default_all_f_patch_size(),
            norm_eps: default_norm_eps(),
            qk_norm: default_qk_norm(),
            rope_theta: default_rope_theta(),
            t_scale: default_t_scale(),
            ffn_hidden_dim: None,
        }
    }

    /// Parses and validates a [`ZImageConfig`] from a JSON string (`transformer/config.json`).
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::Json`] on malformed JSON or [`ZImageError::InvalidConfig`] if any
    /// architectural invariant fails.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`ZImageConfig`] from a JSON file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::Io`], [`ZImageError::Json`], or [`ZImageError::InvalidConfig`].
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Per-head attention width (`dim / n_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.dim.checked_div(self.n_heads) {
            Some(hd) => hd,
            None => 0,
        }
    }

    /// Primary spatial patch size (`all_patch_size[0]`, or `0` if empty).
    #[must_use]
    pub fn patch_size(&self) -> usize {
        self.all_patch_size.first().copied().unwrap_or(0)
    }

    /// Primary temporal frame patch size (`all_f_patch_size[0]`, or `0` if empty).
    #[must_use]
    pub fn f_patch_size(&self) -> usize {
        self.all_f_patch_size.first().copied().unwrap_or(0)
    }

    /// Flattened patch feature width (`in_channels * patch_size^2 * f_patch_size`).
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidConfig`] on arithmetic overflow.
    pub fn patch_dim(&self) -> Result<usize> {
        let p = self.patch_size();
        let fp = self.f_patch_size();
        self.in_channels
            .checked_mul(p)
            .and_then(|v| v.checked_mul(p))
            .and_then(|v| v.checked_mul(fp))
            .ok_or_else(|| ZImageError::InvalidConfig("patch_dim arithmetic overflow".to_owned()))
    }

    /// Effective SwiGLU intermediate dimension.
    ///
    /// Uses `self.ffn_hidden_dim` when specified; otherwise computes
    /// `((dim * 8 / 3 + 255) / 256) * 256` (`10240` for `dim = 3840`).
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidConfig`] on arithmetic overflow.
    pub fn ffn_hidden_dim(&self) -> Result<usize> {
        if let Some(explicit) = self.ffn_hidden_dim {
            return Ok(explicit);
        }
        let scaled = self
            .dim
            .checked_mul(8)
            .map(|v| v / 3)
            .and_then(|v| v.checked_add(255))
            .and_then(|v| (v / 256).checked_mul(256))
            .ok_or_else(|| {
                ZImageError::InvalidConfig("ffn_hidden_dim arithmetic overflow".to_owned())
            })?;
        Ok(scaled)
    }

    /// Sinusoidal timestep frequency embedding width (`min(dim, 256)`).
    #[must_use]
    pub fn timestep_freq_dim(&self) -> usize {
        self.dim.min(256)
    }

    /// Intermediate width inside the two-layer timestep embedder MLP (`min(dim, 1024)`).
    #[must_use]
    pub fn timestep_mid_dim(&self) -> usize {
        self.dim.min(1024)
    }

    /// AdaLN conditioning embedding width (`min(dim, 256)` matching Z-Image-Turbo's
    /// `ADALN_EMBED_DIM = 256`).
    #[must_use]
    pub fn adaln_embed_dim(&self) -> usize {
        self.dim.min(256)
    }

    /// Converts per-axis rotary channel widths `[d_t, d_h, d_w]` into rotary pair counts
    /// `[d_t / 2, d_h / 2, d_w / 2]` for [`tensa_ops::SharedDiffusionOps::rope_nd_bf16`].
    #[must_use]
    pub fn rope_axis_pairs(&self) -> [u32; 3] {
        [
            u32::try_from(self.axes_dims[0] / 2).unwrap_or(u32::MAX),
            u32::try_from(self.axes_dims[1] / 2).unwrap_or(u32::MAX),
            u32::try_from(self.axes_dims[2] / 2).unwrap_or(u32::MAX),
        ]
    }

    /// Validates every architectural invariant required by the S3-DiT backbone and shared
    /// `tensa-ops` compute kernels.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidConfig`] on any invalid dimension, parity, or scalar bound.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0
            || self.n_layers == 0
            || self.n_heads == 0
            || self.n_kv_heads == 0
            || self.cap_feat_dim == 0
            || self.in_channels == 0
        {
            return Err(ZImageError::InvalidConfig(
                "dim, n_layers, n_heads, n_kv_heads, cap_feat_dim, and in_channels must all be > 0"
                    .to_owned(),
            ));
        }
        if !self.dim.is_multiple_of(self.n_heads) {
            return Err(ZImageError::InvalidConfig(format!(
                "dim ({}) must be divisible by n_heads ({})",
                self.dim, self.n_heads
            )));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(ZImageError::InvalidConfig(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(2) || head_dim > 256 {
            return Err(ZImageError::InvalidConfig(format!(
                "head_dim ({head_dim}) must be even and in 2..=256"
            )));
        }
        if self.all_patch_size.is_empty() || self.patch_size() == 0 {
            return Err(ZImageError::InvalidConfig(
                "all_patch_size must contain a non-zero primary patch size".to_owned(),
            ));
        }
        if self.all_f_patch_size.is_empty() || self.f_patch_size() == 0 {
            return Err(ZImageError::InvalidConfig(
                "all_f_patch_size must contain a non-zero primary frame patch size".to_owned(),
            ));
        }
        let mut axes_sum = 0usize;
        for (idx, &d) in self.axes_dims.iter().enumerate() {
            if !d.is_multiple_of(2) {
                return Err(ZImageError::InvalidConfig(format!(
                    "axes_dims[{idx}] ({d}) must be even"
                )));
            }
            if u32::try_from(d / 2).is_err() {
                return Err(ZImageError::InvalidConfig(format!(
                    "axes_dims[{idx}] ({d}) exceeds u32 rotary pair limit"
                )));
            }
            axes_sum = axes_sum.checked_add(d).ok_or_else(|| {
                ZImageError::InvalidConfig("axes_dims sum arithmetic overflow".to_owned())
            })?;
        }
        if axes_sum == 0 || axes_sum > head_dim {
            return Err(ZImageError::InvalidConfig(format!(
                "sum(axes_dims) ({axes_sum}) must be in 1..=head_dim ({head_dim})"
            )));
        }
        if self.axes_lens.contains(&0) {
            return Err(ZImageError::InvalidConfig(format!(
                "axes_lens ({:?}) must all be > 0",
                self.axes_lens
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(ZImageError::InvalidConfig(format!(
                "norm_eps must be finite and > 0, got {}",
                self.norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(ZImageError::InvalidConfig(format!(
                "rope_theta must be finite and > 0, got {}",
                self.rope_theta
            )));
        }
        if !self.t_scale.is_finite() || self.t_scale <= 0.0 {
            return Err(ZImageError::InvalidConfig(format!(
                "t_scale must be finite and > 0, got {}",
                self.t_scale
            )));
        }
        if self.timestep_freq_dim() < 2 {
            return Err(ZImageError::InvalidConfig(format!(
                "dim ({}) must be >= 2 for sinusoidal timestep embeddings",
                self.dim
            )));
        }
        let ffn_dim = self.ffn_hidden_dim()?;
        if ffn_dim == 0 {
            return Err(ZImageError::InvalidConfig(
                "ffn_hidden_dim must be > 0".to_owned(),
            ));
        }
        let _ = self.patch_dim()?;
        Ok(())
    }

    /// Projects this configuration into a validated [`DiTConfig`] for interoperability with
    /// `tensa_model_kit::diffusion`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] if validation fails.
    pub fn to_dit_config(&self) -> Result<DiTConfig> {
        self.validate()?;
        let dit = DiTConfig {
            hidden_size: self.dim,
            num_heads: self.n_heads,
            head_dim: self.head_dim(),
            num_layers: self.n_layers,
            num_single_layers: self.n_refiner_layers,
            patch_size: self.patch_size(),
            in_channels: self.in_channels,
            out_channels: self.in_channels,
            axis_dims: self.rope_axis_pairs(),
            rope_theta: self.rope_theta,
            use_rmsnorm: true,
            guidance_embed: false,
        };
        dit.validate()?;
        Ok(dit)
    }
}

/// Validated image generation options for [`crate::ZImagePipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ZImageGenOptions {
    /// Output image width in pixels (must be non-zero and divisible by `16`).
    pub width: usize,
    /// Output image height in pixels (must be non-zero and divisible by `16`).
    pub height: usize,
    /// Number of Flow-Matching Euler denoising steps (`1..=100`, default `8` for Turbo).
    pub steps: usize,
    /// Classifier-Free Guidance scale (`0.0` or `<= 1.0` for distilled single-pass Turbo;
    /// `> 1.0` enables two-pass CFG).
    pub guidance_scale: f32,
    /// CFG Phi-rescale factor in `[0.0, 1.0]` (`0.0` disables rescale).
    pub cfg_rescale: f32,
    /// Deterministic PRNG seed controlling initial Gaussian latent noise.
    pub seed: u64,
    /// Denoising strength in `(0.0, 1.0]` for Image-to-Image (I2I) / SDEdit (`1.0` = full
    /// trajectory from pure noise).
    pub strength: f32,
}

impl Default for ZImageGenOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 8,
            guidance_scale: 0.0,
            cfg_rescale: 0.0,
            seed: 42,
            strength: 1.0,
        }
    }
}

impl ZImageGenOptions {
    /// Creates generation options with explicit resolution, step count, and seed, keeping Turbo
    /// defaults (`guidance_scale = 0.0`, `cfg_rescale = 0.0`, `strength = 1.0`).
    #[must_use]
    pub const fn new(width: usize, height: usize, steps: usize, seed: u64) -> Self {
        Self {
            width,
            height,
            steps,
            guidance_scale: 0.0,
            cfg_rescale: 0.0,
            seed,
            strength: 1.0,
        }
    }

    /// Sets Classifier-Free Guidance scale and optional Phi-rescale factor.
    #[must_use]
    pub const fn with_guidance(mut self, guidance_scale: f32, cfg_rescale: f32) -> Self {
        self.guidance_scale = guidance_scale;
        self.cfg_rescale = cfg_rescale;
        self
    }

    /// Sets I2I / SDEdit denoising strength in `(0.0, 1.0]`.
    #[must_use]
    pub const fn with_strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    /// Returns `true` when two-pass Classifier-Free Guidance is active (`guidance_scale > 1.0`).
    #[must_use]
    pub fn uses_cfg(&self) -> bool {
        self.guidance_scale > 1.0
    }

    /// Latent spatial dimensions `(lat_h, lat_w) = (height / 8, width / 8)`.
    #[must_use]
    pub const fn latent_dims(&self) -> (usize, usize) {
        (
            self.height / VAE_SPATIAL_SCALE,
            self.width / VAE_SPATIAL_SCALE,
        )
    }

    /// Patch grid dimensions `(grid_h, grid_w) = (lat_h / patch_size, lat_w / patch_size)`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidInput`] if `patch_size == 0` or latent dims are not divisible
    /// by `patch_size`.
    pub fn patch_grid(&self, patch_size: usize) -> Result<(usize, usize)> {
        if patch_size == 0 {
            return Err(ZImageError::InvalidInput(
                "patch_size must be > 0".to_owned(),
            ));
        }
        let (lat_h, lat_w) = self.latent_dims();
        if !lat_h.is_multiple_of(patch_size) || !lat_w.is_multiple_of(patch_size) {
            return Err(ZImageError::InvalidInput(format!(
                "latent dims ({lat_h}x{lat_w}) must be divisible by patch_size ({patch_size})"
            )));
        }
        Ok((lat_h / patch_size, lat_w / patch_size))
    }

    /// Validates all generation options.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError::InvalidInput`] on out-of-range dimensions, step count, guidance, or
    /// strength.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(ZImageError::InvalidInput(
                "width and height must be > 0".to_owned(),
            ));
        }
        if self.width > MAX_IMAGE_SIDE_PX || self.height > MAX_IMAGE_SIDE_PX {
            return Err(ZImageError::InvalidInput(format!(
                "width ({}) and height ({}) must be <= {MAX_IMAGE_SIDE_PX}",
                self.width, self.height
            )));
        }
        if !self.width.is_multiple_of(16) || !self.height.is_multiple_of(16) {
            return Err(ZImageError::InvalidInput(format!(
                "width ({}) and height ({}) must be divisible by 16",
                self.width, self.height
            )));
        }
        if self.steps == 0 || self.steps > MAX_GEN_STEPS {
            return Err(ZImageError::InvalidInput(format!(
                "steps ({}) must be in 1..={MAX_GEN_STEPS}",
                self.steps
            )));
        }
        if !self.guidance_scale.is_finite() || self.guidance_scale < 0.0 {
            return Err(ZImageError::InvalidInput(format!(
                "guidance_scale must be finite and >= 0, got {}",
                self.guidance_scale
            )));
        }
        if !self.cfg_rescale.is_finite() || !(0.0..=1.0).contains(&self.cfg_rescale) {
            return Err(ZImageError::InvalidInput(format!(
                "cfg_rescale must be finite in [0, 1], got {}",
                self.cfg_rescale
            )));
        }
        if !self.strength.is_finite() || self.strength <= 0.0 || self.strength > 1.0 {
            return Err(ZImageError::InvalidInput(format!(
                "strength must be finite in (0, 1], got {}",
                self.strength
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn official_z_image_turbo_6b_defaults_and_dit_config() {
        let cfg = ZImageConfig::z_image_turbo_6b();
        cfg.validate().expect("official 6B config must validate");
        assert_eq!(cfg.dim, 3840);
        assert_eq!(cfg.n_layers, 30);
        assert_eq!(cfg.n_refiner_layers, 2);
        assert_eq!(cfg.n_heads, 30);
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.ffn_hidden_dim().unwrap(), 10240);
        assert_eq!(cfg.patch_dim().unwrap(), 64);
        assert_eq!(cfg.rope_axis_pairs(), [16, 24, 24]);

        let dit = cfg.to_dit_config().expect("to_dit_config");
        assert_eq!(dit.hidden_size, 3840);
        assert_eq!(dit.head_dim, 128);
        assert_eq!(dit.axis_dims, [16, 24, 24]);
        assert!(dit.use_rmsnorm);
        assert!(!dit.guidance_embed);
    }

    #[test]
    fn parses_official_transformer_config_json() {
        let json = r#"{
            "dim": 3840,
            "n_layers": 30,
            "n_refiner_layers": 2,
            "n_heads": 30,
            "n_kv_heads": 30,
            "axes_dims": [32, 48, 48],
            "axes_lens": [1536, 512, 512],
            "cap_feat_dim": 2560,
            "in_channels": 16,
            "all_patch_size": [2],
            "all_f_patch_size": [1],
            "norm_eps": 1e-5,
            "qk_norm": true,
            "rope_theta": 256.0,
            "t_scale": 1000.0
        }"#;
        let cfg = ZImageConfig::from_json_str(json).expect("parse official json");
        assert_eq!(cfg, ZImageConfig::z_image_turbo_6b());
    }

    #[test]
    fn rejects_invalid_config_and_options() {
        let mut bad_axes = ZImageConfig::z_image_turbo_6b();
        bad_axes.axes_dims = [33, 48, 48];
        assert!(bad_axes.validate().is_err());

        let mut overflow_axes = ZImageConfig::z_image_turbo_6b();
        overflow_axes.axes_dims = [64, 48, 48];
        assert!(overflow_axes.validate().is_err());

        let mut bad_heads = ZImageConfig::z_image_turbo_6b();
        bad_heads.n_heads = 29;
        assert!(bad_heads.validate().is_err());

        let bad_dims = ZImageGenOptions::new(100, 128, 8, 1);
        assert!(bad_dims.validate().is_err());

        let bad_steps = ZImageGenOptions::new(128, 128, 0, 1);
        assert!(bad_steps.validate().is_err());

        let bad_strength = ZImageGenOptions::new(128, 128, 8, 1).with_strength(0.0);
        assert!(bad_strength.validate().is_err());
    }
}
