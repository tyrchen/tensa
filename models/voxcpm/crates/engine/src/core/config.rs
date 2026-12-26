//! Strongly-typed model configuration matching `mlx-community/VoxCPM2-*` `config.json`.

use std::path::Path;

use serde::Deserialize;

use crate::core::error::{Result, VoxCpmError};

/// Root configuration loaded from `config.json` in a VoxCPM2 model directory.
#[derive(Debug, Clone, Deserialize)]
pub struct VoxCpmConfig {
    /// Architecture identifier (expected `"voxcpm2"`).
    #[serde(default = "default_architecture")]
    pub architecture: String,

    /// Optional `model_type` field present in HuggingFace configs.
    #[serde(default)]
    pub model_type: Option<String>,

    /// Base text-semantic LM (TSLM) backbone configuration (MiniCPM-4).
    pub lm_config: LmConfig,

    /// Local audio patch encoder (`LocEnc`) configuration.
    pub encoder_config: EncoderConfig,

    /// Local diffusion transformer (`LocDiT` V2) and CFM configuration.
    pub dit_config: DitConfig,

    /// Asymmetric 16 kHz -> 48 kHz `AudioVAE` V2 configuration.
    pub audio_vae_config: AudioVaeConfig,

    /// Number of latent frames grouped into a single autoregressive patch (default 4).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,

    /// Acoustic latent channel dimension per frame (default 64).
    #[serde(default = "default_feat_dim")]
    pub feat_dim: usize,

    /// Finite scalar quantization bottleneck dimension (default 512).
    #[serde(default = "default_fsq_latent_dim")]
    pub scalar_quantization_latent_dim: usize,

    /// Finite scalar quantization discrete level scale (default 9).
    #[serde(default = "default_fsq_scale")]
    pub scalar_quantization_scale: usize,

    /// Number of transformer layers in the residual acoustic LM (`RALM`, default 8).
    #[serde(default = "default_residual_lm_layers")]
    pub residual_lm_num_layers: usize,

    /// Whether the residual acoustic LM omits rotary position embeddings.
    #[serde(default)]
    pub residual_lm_no_rope: bool,

    /// Maximum sequence length in tokens/patches (default 8192).
    #[serde(default = "default_max_length")]
    pub max_length: usize,

    /// Optional quantization metadata from MLX-converted checkpoints.
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
}

impl VoxCpmConfig {
    /// Load and validate a `config.json` file from disk.
    ///
    /// Runs synchronously during model initialization on the dedicated Metal OS thread.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path).map_err(|e| VoxCpmError::io_path(path, e))?;
        let config: Self = serde_json::from_str(&raw)
            .map_err(|e| VoxCpmError::Config(format!("failed to parse {}: {e}", path.display())))?;
        config.validate()?;
        Ok(config)
    }

    /// Validate structural invariants of the configuration.
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0 {
            return Err(VoxCpmError::Config("patch_size must be > 0".into()));
        }
        if self.feat_dim == 0 {
            return Err(VoxCpmError::Config("feat_dim must be > 0".into()));
        }
        if self.lm_config.num_attention_heads == 0 || self.lm_config.num_key_value_heads == 0 {
            return Err(VoxCpmError::Config(
                "attention head counts must be > 0".into(),
            ));
        }
        if !self
            .lm_config
            .num_attention_heads
            .is_multiple_of(self.lm_config.num_key_value_heads)
        {
            return Err(VoxCpmError::Config(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        if self.audio_vae_config.encoder_rates.is_empty()
            || self.audio_vae_config.decoder_rates.is_empty()
        {
            return Err(VoxCpmError::Config(
                "audio_vae_config encoder_rates and decoder_rates must be non-empty".into(),
            ));
        }
        Ok(())
    }

    /// Construct the derived `LmConfig` for `residual_lm` (RALM).
    #[must_use]
    pub fn residual_lm_config(&self) -> LmConfig {
        let mut cfg = self.lm_config.clone();
        cfg.num_hidden_layers = self.residual_lm_num_layers;
        cfg.vocab_size = 0;
        cfg.no_rope = self.residual_lm_no_rope;
        cfg
    }

    /// Construct the derived `LmConfig` for `feat_encoder` (LocEnc).
    #[must_use]
    pub fn loc_enc_lm_config(&self) -> LmConfig {
        let mut cfg = self.lm_config.clone();
        cfg.hidden_size = self.encoder_config.hidden_dim;
        cfg.intermediate_size = self.encoder_config.ffn_dim;
        cfg.num_attention_heads = self.encoder_config.num_heads;
        cfg.num_hidden_layers = self.encoder_config.num_layers;
        cfg.kv_channels = self.encoder_config.kv_channels;
        cfg.vocab_size = 0;
        cfg.no_rope = false;
        cfg
    }

    /// Construct the derived `LmConfig` for `feat_decoder.estimator` (LocDiT V2).
    #[must_use]
    pub fn loc_dit_lm_config(&self) -> LmConfig {
        let mut cfg = self.lm_config.clone();
        cfg.hidden_size = self.dit_config.hidden_dim;
        cfg.intermediate_size = self.dit_config.ffn_dim;
        cfg.num_attention_heads = self.dit_config.num_heads;
        cfg.num_hidden_layers = self.dit_config.num_layers;
        cfg.kv_channels = self.dit_config.kv_channels;
        cfg.vocab_size = 0;
        cfg.no_rope = false;
        cfg
    }
}

/// Quantization parameters stored in MLX-quantized VoxCPM2 checkpoints.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantizationConfig {
    /// Bit width per weight (typically 4 or 8).
    pub bits: i32,
    /// Number of input elements sharing one scale/bias pair (typically 64).
    pub group_size: i32,
    /// Module prefixes targeted for quantization (e.g. `["base_lm", "residual_lm"]`).
    #[serde(default)]
    pub targets: Vec<String>,
}

/// LongRoPE frequency scaling configuration.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct RopeScalingConfig {
    /// Scaling type (expected `"longrope"`).
    #[serde(rename = "type", default = "default_rope_type")]
    pub scaling_type: String,
    /// Frequency scaling factors for sequences exceeding `original_max_position_embeddings`.
    #[serde(default)]
    pub long_factor: Vec<f32>,
    /// Frequency scaling factors for sequences up to `original_max_position_embeddings`.
    #[serde(default)]
    pub short_factor: Vec<f32>,
    /// Base context length used during training.
    #[serde(default = "default_max_pos")]
    pub original_max_position_embeddings: usize,
}

/// Transformer backbone configuration (MiniCPM-4).
#[derive(Debug, Clone, Deserialize)]
pub struct LmConfig {
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA).
    pub num_key_value_heads: usize,
    /// SwiGLU MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Vocabulary size (`0` when embeddings are not used).
    #[serde(default)]
    pub vocab_size: usize,
    /// RMSNorm epsilon.
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// RoPE base theta.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Optional LongRoPE scaling configuration.
    #[serde(default)]
    pub rope_scaling: Option<RopeScalingConfig>,
    /// Beginning-of-sequence token ID.
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    /// End-of-sequence token ID.
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    /// Maximum position embeddings.
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    /// Explicit per-head dimension (`kv_channels`); falls back to `hidden_size /
    /// num_attention_heads`.
    #[serde(default)]
    pub kv_channels: Option<usize>,
    /// Whether to apply muP depth/embedding scaling.
    #[serde(default)]
    pub use_mup: bool,
    /// Embedding scale factor when `use_mup` is enabled.
    #[serde(default = "default_scale_emb")]
    pub scale_emb: f32,
    /// Base hidden width for muP.
    #[serde(default = "default_dim_model_base")]
    pub dim_model_base: usize,
    /// Residual branch scale factor when `use_mup` is enabled.
    #[serde(default = "default_scale_depth")]
    pub scale_depth: f32,
    /// Disable rotary position embeddings (used by VoxCPM2 `residual_lm`).
    #[serde(default)]
    pub no_rope: bool,
}

impl LmConfig {
    /// Effective attention head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.kv_channels
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Original max position embeddings for LongRoPE scaling.
    #[must_use]
    pub fn original_max_position_embeddings(&self) -> usize {
        self.rope_scaling
            .as_ref()
            .map_or(self.max_position_embeddings, |r| {
                r.original_max_position_embeddings
            })
    }
}

/// Local audio patch encoder (`LocEnc`) hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    /// Transformer hidden dimension.
    pub hidden_dim: usize,
    /// SwiGLU intermediate dimension.
    pub ffn_dim: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Optional explicit per-head dimension.
    #[serde(default)]
    pub kv_channels: Option<usize>,
}

/// Conditional Flow Matching (CFM) ODE solver settings.
#[derive(Debug, Clone, Deserialize)]
pub struct CfmConfig {
    /// Minimum noise schedule sigma.
    #[serde(default = "default_sigma_min")]
    pub sigma_min: f32,
    /// ODE solver name (default `"euler"`).
    #[serde(default = "default_solver")]
    pub solver: String,
    /// Time scheduler name.
    #[serde(default = "default_t_scheduler")]
    pub t_scheduler: String,
    /// Default classifier-free guidance scale during inference.
    #[serde(default = "default_cfg_rate")]
    pub inference_cfg_rate: f32,
}

impl Default for CfmConfig {
    fn default() -> Self {
        Self {
            sigma_min: default_sigma_min(),
            solver: default_solver(),
            t_scheduler: default_t_scheduler(),
            inference_cfg_rate: default_cfg_rate(),
        }
    }
}

/// Local diffusion transformer (`LocDiT` V2) hyperparameters.
#[derive(Debug, Clone, Deserialize)]
pub struct DitConfig {
    /// Transformer hidden dimension.
    pub hidden_dim: usize,
    /// SwiGLU intermediate dimension.
    pub ffn_dim: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Optional explicit per-head dimension.
    #[serde(default)]
    pub kv_channels: Option<usize>,
    /// Whether the estimator consumes non-zero step-size `dt` embeddings (mean-flow mode).
    #[serde(default, alias = "dit_mean_mode")]
    pub mean_mode: bool,
    /// CFM solver configuration.
    #[serde(default)]
    pub cfm_config: CfmConfig,
}

/// Asymmetric `AudioVAE` V2 codec configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct AudioVaeConfig {
    /// Initial encoder channel width (default 128).
    #[serde(default = "default_encoder_dim")]
    pub encoder_dim: usize,
    /// Encoder downsampling strides (default `[2, 5, 8, 8]`, product = 640).
    #[serde(default = "default_encoder_rates")]
    pub encoder_rates: Vec<usize>,
    /// Continuous acoustic latent dimension (default 64).
    #[serde(default = "default_feat_dim")]
    pub latent_dim: usize,
    /// Initial decoder channel width (default 2048).
    #[serde(default = "default_decoder_dim")]
    pub decoder_dim: usize,
    /// Decoder upsampling strides (default `[8, 6, 5, 2, 2, 2]`, product = 1920).
    #[serde(default = "default_decoder_rates")]
    pub decoder_rates: Vec<usize>,
    /// Use depthwise separable convolutions (default `true` for VoxCPM2).
    #[serde(default = "default_true")]
    pub depthwise: bool,
    /// Input audio sample rate for the encoder (16 000 Hz for VoxCPM2).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    /// Output audio sample rate for the decoder (48 000 Hz for VoxCPM2).
    #[serde(default = "default_out_sample_rate")]
    pub out_sample_rate: u32,
    /// Whether decoder blocks include stochastic noise injection.
    #[serde(default)]
    pub use_noise_block: bool,
    /// Sample-rate conditioning bucket boundaries (default `[20000, 30000, 40000]`).
    #[serde(default = "default_sr_boundaries")]
    pub sr_bin_boundaries: Option<Vec<i32>>,
    /// Conditioning type (`"scale_bias"`, `"add"`, `"concat"`).
    #[serde(default = "default_cond_type")]
    pub cond_type: String,
    /// Conditioning embedding width for `"concat"` mode.
    #[serde(default = "default_cond_dim")]
    pub cond_dim: usize,
    /// Whether conditioning blocks append an extra output Snake + 1x1 conv.
    #[serde(default)]
    pub cond_out_layer: bool,
}

impl AudioVaeConfig {
    /// Total encoder downsampling hop length in 16 kHz samples (640 for VoxCPM2).
    #[must_use]
    pub fn encode_hop_length(&self) -> usize {
        self.encoder_rates.iter().product()
    }

    /// Total decoder upsampling hop length in 48 kHz samples (1920 for VoxCPM2).
    #[must_use]
    pub fn decode_hop_length(&self) -> usize {
        self.decoder_rates.iter().product()
    }
}

fn default_architecture() -> String {
    "voxcpm2".to_string()
}
fn default_patch_size() -> usize {
    4
}
fn default_feat_dim() -> usize {
    64
}
fn default_fsq_latent_dim() -> usize {
    512
}
fn default_fsq_scale() -> usize {
    9
}
fn default_residual_lm_layers() -> usize {
    8
}
fn default_max_length() -> usize {
    8192
}
fn default_rope_type() -> String {
    "longrope".to_string()
}
fn default_max_pos() -> usize {
    32768
}
fn default_rms_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    10000.0
}
fn default_bos() -> u32 {
    1
}
fn default_eos() -> u32 {
    2
}
fn default_scale_emb() -> f32 {
    12.0
}
fn default_dim_model_base() -> usize {
    256
}
fn default_scale_depth() -> f32 {
    1.4
}
fn default_sigma_min() -> f32 {
    1e-6
}
fn default_solver() -> String {
    "euler".to_string()
}
fn default_t_scheduler() -> String {
    "log-norm".to_string()
}
fn default_cfg_rate() -> f32 {
    2.0
}
fn default_encoder_dim() -> usize {
    128
}
fn default_encoder_rates() -> Vec<usize> {
    vec![2, 5, 8, 8]
}
fn default_decoder_dim() -> usize {
    2048
}
fn default_decoder_rates() -> Vec<usize> {
    vec![8, 6, 5, 2, 2, 2]
}
fn default_true() -> bool {
    true
}
fn default_sample_rate() -> u32 {
    16_000
}
fn default_out_sample_rate() -> u32 {
    48_000
}
fn default_sr_boundaries() -> Option<Vec<i32>> {
    Some(vec![20_000, 30_000, 40_000])
}
fn default_cond_type() -> String {
    "scale_bias".to_string()
}
fn default_cond_dim() -> usize {
    128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_mlx_community_voxcpm2_8bit_config() {
        let json = r#"{
            "architecture": "voxcpm2",
            "lm_config": {
                "bos_token_id": 1,
                "eos_token_id": 2,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "max_position_embeddings": 32768,
                "num_attention_heads": 16,
                "num_hidden_layers": 28,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-05,
                "rope_theta": 10000,
                "kv_channels": 128,
                "rope_scaling": {
                    "type": "longrope",
                    "long_factor": [1.0, 2.0],
                    "short_factor": [1.0, 2.0],
                    "original_max_position_embeddings": 32768
                },
                "vocab_size": 73448,
                "use_mup": false,
                "scale_emb": 12,
                "dim_model_base": 256,
                "scale_depth": 1.4
            },
            "patch_size": 4,
            "feat_dim": 64,
            "scalar_quantization_latent_dim": 512,
            "scalar_quantization_scale": 9,
            "residual_lm_num_layers": 8,
            "residual_lm_no_rope": true,
            "encoder_config": {
                "hidden_dim": 1024,
                "ffn_dim": 4096,
                "num_heads": 16,
                "num_layers": 12,
                "kv_channels": 128
            },
            "dit_config": {
                "hidden_dim": 1024,
                "ffn_dim": 4096,
                "num_heads": 16,
                "num_layers": 12,
                "kv_channels": 128,
                "mean_mode": false,
                "cfm_config": {
                    "sigma_min": 1e-06,
                    "solver": "euler",
                    "t_scheduler": "log-norm",
                    "inference_cfg_rate": 2.0
                }
            },
            "audio_vae_config": {
                "encoder_dim": 128,
                "encoder_rates": [2, 5, 8, 8],
                "latent_dim": 64,
                "decoder_dim": 2048,
                "decoder_rates": [8, 6, 5, 2, 2, 2],
                "sr_bin_boundaries": [20000, 30000, 40000],
                "sample_rate": 16000,
                "out_sample_rate": 48000
            },
            "max_length": 8192,
            "model_type": "voxcpm2",
            "quantization": {
                "bits": 8,
                "group_size": 64,
                "targets": ["base_lm", "residual_lm"]
            }
        }"#;

        let cfg: VoxCpmConfig = serde_json::from_str(json).expect("valid config json");
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.lm_config.head_dim(), 128);
        assert_eq!(cfg.audio_vae_config.encode_hop_length(), 640);
        assert_eq!(cfg.audio_vae_config.decode_hop_length(), 1920);
        assert!(cfg.residual_lm_config().no_rope);
        assert_eq!(cfg.residual_lm_config().num_hidden_layers, 8);
        assert_eq!(cfg.loc_dit_lm_config().hidden_size, 1024);
    }
}
