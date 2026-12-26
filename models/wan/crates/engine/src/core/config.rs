//! Architecture configurations and generation request types for Wan 2.2 (`Wan2.2-I2V-A14B`,
//! `Wan2.2-T2V-A14B`, and `Wan2.2-TI2V-5B`, `clade:DES-460`, §2.2).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::core::error::{Result, WanError};

/// Supported Wan 2.2 model family variants (all Apache 2.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WanVariant {
    /// `Wan2.2-I2V-A14B` MoE dual-expert (high/low noise) 14B active I2V DiT + Wan 2.1 16ch VAE.
    I2vA14b,
    /// `Wan2.2-T2V-A14B` MoE dual-expert (high/low noise) 14B active T2V DiT + Wan 2.1 16ch VAE.
    T2vA14b,
    /// `Wan2.2-TI2V-5B` unified dense 5B T2V+I2V DiT + Wan 2.2 48ch 16× spatial VAE.
    Ti2v5b,
}

impl WanVariant {
    /// Whether this variant uses dual high-noise / low-noise MoE experts.
    #[must_use]
    pub const fn is_moe_dual_expert(self) -> bool {
        matches!(self, Self::I2vA14b | Self::T2vA14b)
    }

    /// Default SNR boundary ratio (`t_switch = boundary_ratio * 1000.0`) for high→low noise expert
    /// switching (`None` for single-expert 5B).
    #[must_use]
    pub const fn default_boundary_ratio(self) -> Option<f32> {
        match self {
            Self::I2vA14b => Some(0.900),
            Self::T2vA14b => Some(0.875),
            Self::Ti2v5b => None,
        }
    }

    /// Default FlowMatch timestep shift (`5.0` for 720p / 5B, `3.0–5.0` for 480p/I2V).
    #[must_use]
    pub const fn default_flow_shift(self) -> f32 {
        match self {
            Self::I2vA14b => 5.0,
            Self::T2vA14b => 5.0,
            Self::Ti2v5b => 5.0,
        }
    }
}

/// Wan 2.2 DiT architecture hyperparameters (matches HuggingFace `config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WanDitConfig {
    /// Model variant (`I2vA14b`, `T2vA14b`, `Ti2v5b`).
    pub variant: WanVariant,
    /// Hidden model dimension (`5120` for A14B, `3072` for 5B).
    pub dim: usize,
    /// FFN intermediate dimension (`13824` for A14B, `14336` for 5B).
    pub ffn_dim: usize,
    /// Number of attention heads (`40` for A14B, `24` for 5B).
    pub num_heads: usize,
    /// Per-head dimension (`128` for all Wan 2.2 variants).
    pub head_dim: usize,
    /// Number of Wan transformer blocks (`40` for A14B, `30` for 5B).
    pub num_layers: usize,
    /// Input latent channels before 3D patchify (`36` for I2V-A14B, `16` for T2V-A14B, `48` for
    /// 5B).
    pub in_dim: usize,
    /// Output predicted flow channels (`16` for A14B, `48` for 5B).
    pub out_dim: usize,
    /// Sinusoidal timestep frequency embedding dimension (`256`).
    pub freq_dim: usize,
    /// UMT5 text encoder output dimension (`4096`).
    pub text_dim: usize,
    /// Fixed UMT5 text sequence length (`512`).
    pub text_len: usize,
    /// 3D patch size `(p_t, p_h, p_w)` = `(1, 2, 2)`.
    pub patch_size: [usize; 3],
    /// LayerNorm / RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// RoPE base frequency theta (`10_000.0`).
    pub rope_theta: f32,
    /// Optional high→low noise MoE expert switching ratio (`t_switch = boundary_ratio * 1000`).
    pub boundary_ratio: Option<f32>,
}

impl WanDitConfig {
    /// Official `Wan2.2-I2V-A14B` FP8 dual-expert DiT configuration (`dim=5120, 40L, in_dim=36`).
    #[must_use]
    pub const fn i2v_a14b() -> Self {
        Self {
            variant: WanVariant::I2vA14b,
            dim: 5120,
            ffn_dim: 13_824,
            num_heads: 40,
            head_dim: 128,
            num_layers: 40,
            in_dim: 36,
            out_dim: 16,
            freq_dim: 256,
            text_dim: 4096,
            text_len: 512,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            rope_theta: 10_000.0,
            boundary_ratio: Some(0.900),
        }
    }

    /// Official `Wan2.2-T2V-A14B` FP8 dual-expert DiT configuration (`dim=5120, 40L, in_dim=16`).
    #[must_use]
    pub const fn t2v_a14b() -> Self {
        Self {
            variant: WanVariant::T2vA14b,
            dim: 5120,
            ffn_dim: 13_824,
            num_heads: 40,
            head_dim: 128,
            num_layers: 40,
            in_dim: 16,
            out_dim: 16,
            freq_dim: 256,
            text_dim: 4096,
            text_len: 512,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            rope_theta: 10_000.0,
            boundary_ratio: Some(0.875),
        }
    }

    /// Official `Wan2.2-TI2V-5B` unified T2V+I2V DiT configuration (`dim=3072, 30L, in_dim=48`).
    #[must_use]
    pub const fn ti2v_5b() -> Self {
        Self {
            variant: WanVariant::Ti2v5b,
            dim: 3072,
            ffn_dim: 14_336,
            num_heads: 24,
            head_dim: 128,
            num_layers: 30,
            in_dim: 48,
            out_dim: 48,
            freq_dim: 256,
            text_dim: 4096,
            text_len: 512,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            rope_theta: 10_000.0,
            boundary_ratio: None,
        }
    }

    /// Validates dimension invariants (`dim == num_heads * head_dim`, non-zero patch sizes).
    ///
    /// # Errors
    /// Returns [`WanError::InvalidConfig`] on inconsistent dimensions.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return Err(WanError::InvalidConfig(
                "dim, num_heads, and head_dim must be non-zero".to_owned(),
            ));
        }
        if self.dim != self.num_heads * self.head_dim {
            return Err(WanError::InvalidConfig(format!(
                "dim ({}) != num_heads ({}) * head_dim ({})",
                self.dim, self.num_heads, self.head_dim
            )));
        }
        if self.patch_size.contains(&0) {
            return Err(WanError::InvalidConfig(
                "patch_size elements must be non-zero".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Wan 3D Causal Video VAE version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WanVaeVersion {
    /// Wan 2.1 VAE (`z_dim=16`, spatial `8×`, temporal `4×`, `base_dim=96`, used by A14B).
    Wan21,
    /// Wan 2.2 VAE (`z_dim=48`, spatial `16×`, temporal `4×`, `base_dim=160`,
    /// `decoder_base_dim=256`, `patch_size=2` pixel unshuffle/shuffle, used by TI2V-5B).
    Wan22,
}

/// Wan 3D Causal Video VAE configuration with exact checkpoint channel statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WanVaeConfig {
    /// VAE architecture variant.
    pub version: WanVaeVersion,
    /// Latent channel count (`16` for Wan 2.1, `48` for Wan 2.2).
    pub z_dim: usize,
    /// Encoder base channel width (`96` for Wan 2.1, `160` for Wan 2.2).
    pub base_dim: usize,
    /// Decoder base channel width (`96` for Wan 2.1, `256` for Wan 2.2).
    pub decoder_base_dim: usize,
    /// Channel multipliers across the 4 stages (`[1, 2, 4, 4]`).
    pub dim_mult: [usize; 4],
    /// Residual blocks per encoder stage (`2`; decoder uses `num_res_blocks + 1 = 3`).
    pub num_res_blocks: usize,
    /// Total spatial downsampling factor (`8` for Wan 2.1, `16` for Wan 2.2).
    pub spatial_scale: usize,
    /// Total temporal downsampling factor (`4`).
    pub temporal_scale: usize,
    /// Spatial pixel unshuffle/shuffle patch size (`1` for Wan 2.1, `2` for Wan 2.2).
    pub patch_size: usize,
    /// Per-channel latent mean (`len == z_dim`).
    pub latents_mean: Vec<f32>,
    /// Per-channel latent standard deviation (`len == z_dim`).
    pub latents_std: Vec<f32>,
}

impl WanVaeConfig {
    /// Official Wan 2.1 16-channel Causal 3D VAE (`wan_2.1_vae.safetensors`, used by A14B).
    #[must_use]
    pub fn wan21() -> Self {
        Self {
            version: WanVaeVersion::Wan21,
            z_dim: 16,
            base_dim: 96,
            decoder_base_dim: 96,
            dim_mult: [1, 2, 4, 4],
            num_res_blocks: 2,
            spatial_scale: 8,
            temporal_scale: 4,
            patch_size: 1,
            latents_mean: vec![
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ],
            latents_std: vec![
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
                2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916,
            ],
        }
    }

    /// Official Wan 2.2 48-channel 16× Causal 3D VAE (`wan2.2_vae.safetensors`, used by TI2V-5B).
    #[must_use]
    pub fn wan22() -> Self {
        Self {
            version: WanVaeVersion::Wan22,
            z_dim: 48,
            base_dim: 160,
            decoder_base_dim: 256,
            dim_mult: [1, 2, 4, 4],
            num_res_blocks: 2,
            spatial_scale: 16,
            temporal_scale: 4,
            patch_size: 2,
            latents_mean: vec![
                -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382,
                0.0542, 0.2813, 0.0891, 0.157, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698,
                0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567,
                -0.0729, 0.0899, -0.2799, -0.123, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839,
                -0.2083, -0.052, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681,
                -0.0667,
            ],
            latents_std: vec![
                0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344,
                0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804,
                0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999,
                0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
                0.3971, 1.06, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
            ],
        }
    }
}

/// UMT5-XXL text encoder hyperparameters (`google/umt5-xxl`, 24 layers, `d_model=4096`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WanUmt5Config {
    /// Vocabulary size (`256_384`).
    pub vocab_size: usize,
    /// Hidden model dimension (`4096`).
    pub d_model: usize,
    /// Gated-GELU feed-forward inner dimension (`10_240`).
    pub d_ff: usize,
    /// Number of attention heads (`64`).
    pub num_heads: usize,
    /// Per-head key/value dimension (`64`).
    pub d_kv: usize,
    /// Number of encoder layers (`24`).
    pub num_layers: usize,
    /// Number of bidirectional relative position bias buckets (`32`).
    pub relative_attention_num_buckets: usize,
    /// Maximum relative distance for logarithmic bucketing (`128`).
    pub relative_attention_max_distance: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub layer_norm_epsilon: f32,
    /// Fixed Wan prompt sequence length (`512`).
    pub max_seq_len: usize,
    /// EOS token ID (`1`).
    pub eos_token_id: u32,
    /// PAD token ID (`0`).
    pub pad_token_id: u32,
}

impl Default for WanUmt5Config {
    fn default() -> Self {
        Self {
            vocab_size: 256_384,
            d_model: 4096,
            d_ff: 10_240,
            num_heads: 64,
            d_kv: 64,
            num_layers: 24,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            layer_norm_epsilon: 1e-6,
            max_seq_len: 512,
            eos_token_id: 1,
            pad_token_id: 0,
        }
    }
}

/// Raw RGB24 frame used for I2V first-frame conditioning and decoded video output.
#[derive(Debug, Clone)]
pub struct RgbFrame {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Tightly packed `width * height * 3` RGB8 bytes.
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    /// Validates and constructs an [`RgbFrame`].
    ///
    /// # Errors
    /// Returns [`WanError::InvalidInput`] if dimensions are zero or buffer length mismatches.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| WanError::InvalidInput("RGB frame dimensions overflow".to_owned()))?;
        if width == 0 || height == 0 || rgb.len() != expected {
            return Err(WanError::InvalidInput(format!(
                "invalid RGB frame {width}x{height}: expected {expected} bytes, got {}",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// Resolved on-disk checkpoint paths for a Wan 2.2 model directory.
#[derive(Debug, Clone)]
pub struct WanModelPaths {
    /// Variant detected or requested.
    pub variant: WanVariant,
    /// High-noise DiT safetensors path(s) (or single unified DiT for `Ti2v5b`).
    pub dit_high_paths: Vec<PathBuf>,
    /// Low-noise DiT safetensors path(s) (`empty` for `Ti2v5b`).
    pub dit_low_paths: Vec<PathBuf>,
    /// Optional LightX2V / CausVid distilled LoRA for high-noise expert.
    pub lora_high_path: Option<PathBuf>,
    /// Optional LightX2V / CausVid distilled LoRA for low-noise expert.
    pub lora_low_path: Option<PathBuf>,
    /// UMT5-XXL text encoder safetensors path(s).
    pub umt5_paths: Vec<PathBuf>,
    /// `tokenizer.json` path for UMT5-XXL.
    pub tokenizer_path: PathBuf,
    /// Wan 2.1 or Wan 2.2 3D Causal VAE safetensors path.
    pub vae_path: PathBuf,
}

/// User-facing Wan 2.2 T2V / I2V generation request.
#[derive(Debug, Clone)]
pub struct WanGenerationRequest {
    /// Positive text prompt.
    pub prompt: String,
    /// Negative prompt for classifier-free guidance (ignored when `guidance_scale <= 1.0`).
    pub negative_prompt: String,
    /// Output pixel width (must be divisible by `16` for A14B or `32` for TI2V-5B).
    pub width: usize,
    /// Output pixel height (must be divisible by `16` for A14B or `32` for TI2V-5B).
    pub height: usize,
    /// Total video frames (`4*k + 1`, e.g., `17`, `33`, `49`, `65`, `81`, `97`).
    pub num_frames: usize,
    /// Output frame rate in FPS (`16.0` or `24.0`).
    pub frame_rate: f32,
    /// Number of denoising steps (`4–8` with distilled LightX2V LoRA, `20–40` standard).
    pub steps: usize,
    /// CFG guidance scale for high-noise expert (or unified 5B model). Set `1.0` for distilled
    /// LoRA.
    pub guidance_scale: f32,
    /// Optional CFG guidance scale for low-noise expert (`None` -> reuse `guidance_scale`).
    pub guidance_scale_low: Option<f32>,
    /// FlowMatch timestep shift (`3.0–5.0`).
    pub shift: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional first-frame RGB image for Image-to-Video (I2V).
    pub first_frame: Option<RgbFrame>,
    /// Use UniPC-BH2 multistep solver (`true`, default) vs FlowMatch Euler (`false`).
    pub use_unipc: bool,
    /// LoRA merge strength when distilled LoRAs are present (default `1.0`).
    pub lora_strength: f32,
}

impl Default for WanGenerationRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，\
                              静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，\
                              多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，\
                              形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，\
                              背景人很多，倒着走"
                .to_owned(),
            width: 768,
            height: 512,
            num_frames: 65,
            frame_rate: 16.0,
            steps: 8,
            guidance_scale: 1.0,
            guidance_scale_low: None,
            shift: 5.0,
            seed: 42,
            first_frame: None,
            use_unipc: true,
            lora_strength: 1.0,
        }
    }
}

impl WanGenerationRequest {
    /// Validates geometry and sampling parameters against the selected [`WanDitConfig`] and
    /// [`WanVaeConfig`].
    ///
    /// # Errors
    /// Returns [`WanError::InvalidInput`] on invalid dimensions, frame count, or step count.
    pub fn validate(&self, dit: &WanDitConfig, vae: &WanVaeConfig) -> Result<()> {
        if self.prompt.trim().is_empty() {
            return Err(WanError::InvalidInput(
                "prompt must be non-empty".to_owned(),
            ));
        }
        let align = vae.spatial_scale * dit.patch_size[1];
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(align)
            || !self.height.is_multiple_of(align)
        {
            return Err(WanError::InvalidInput(format!(
                "width ({}) and height ({}) must be positive multiples of {align}",
                self.width, self.height
            )));
        }
        if self.num_frames == 0 || !(self.num_frames - 1).is_multiple_of(vae.temporal_scale) {
            return Err(WanError::InvalidInput(format!(
                "num_frames ({}) must satisfy (num_frames - 1) % {} == 0 (e.g. 17, 33, 49, 65, \
                 81, 97)",
                self.num_frames, vae.temporal_scale
            )));
        }
        if self.steps == 0 || self.steps > 100 {
            return Err(WanError::InvalidInput(format!(
                "steps ({}) must be in 1..=100",
                self.steps
            )));
        }
        if !self.frame_rate.is_finite() || self.frame_rate <= 0.0 {
            return Err(WanError::InvalidInput(
                "frame_rate must be positive and finite".to_owned(),
            ));
        }
        Ok(())
    }
}
