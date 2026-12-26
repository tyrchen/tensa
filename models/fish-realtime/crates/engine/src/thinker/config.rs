//! Configuration structures matching `fishaudio/realtime1-mini-thinker/config.json` and
//! `pratikgx/realtime1-mini-thinker-mlx-4bit/config.json` (`clade:RFC-134`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    audio_encoder::FishAudioEncoderConfig,
    thinker::error::{FishThinkerError, Result},
};

/// Top-level `config.json` for `fishaudio/realtime1-mini-thinker` (`FishOmniModel`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FishThinkerConfig {
    /// Shared 0.6B causal streaming audio encoder (`output_dim = 2048`).
    pub audio_encoder_config: FishAudioEncoderConfig,
    /// 40-layer hybrid GDN + GQA + 256E/Top-8 MoE text backbone.
    pub text_config: FishThinkerTextConfig,
    /// Placeholder token ID replaced by encoded audio embeddings (`248076`).
    #[serde(default = "default_audio_pad_token_id")]
    pub audio_pad_token_id: u32,
    /// Default EOS token ID (`248046`).
    #[serde(default = "default_eos_token_id")]
    pub eos_token_id: u32,
    /// Pad token ID (`248044`).
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: u32,
}

impl FishThinkerConfig {
    /// Reads and validates `config.json` from a local checkpoint directory (synchronous load path).
    ///
    /// # Errors
    ///
    /// Returns an I/O, JSON, or validation error.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all cross-component dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`FishThinkerError::InvalidArg`] on mismatch.
    pub fn validate(&self) -> Result<()> {
        self.audio_encoder_config.validate()?;
        if self.audio_encoder_config.output_dim != self.text_config.hidden_size {
            return Err(FishThinkerError::InvalidArg {
                field: "audio_encoder_config.output_dim",
                reason: format!(
                    "audio output_dim ({}) != text hidden_size ({})",
                    self.audio_encoder_config.output_dim, self.text_config.hidden_size
                ),
            });
        }
        if self.text_config.layer_types.len() != self.text_config.num_hidden_layers {
            return Err(FishThinkerError::InvalidArg {
                field: "text_config.layer_types",
                reason: format!(
                    "layer_types len ({}) != num_hidden_layers ({})",
                    self.text_config.layer_types.len(),
                    self.text_config.num_hidden_layers
                ),
            });
        }
        if self.text_config.num_experts == 0 || self.text_config.num_experts_per_tok == 0 {
            return Err(FishThinkerError::InvalidArg {
                field: "text_config.num_experts",
                reason: "num_experts and num_experts_per_tok must be > 0".to_owned(),
            });
        }
        Ok(())
    }
}

/// Text backbone configuration (`fish_omni_text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FishThinkerTextConfig {
    /// Hidden size `D` (`2048`).
    pub hidden_size: usize,
    /// Number of decoder layers (`40`).
    pub num_hidden_layers: usize,
    /// Query head count (`16`).
    pub num_attention_heads: usize,
    /// Key/value head count (`2`).
    pub num_key_value_heads: usize,
    /// Attention head dim (`256`).
    pub head_dim: usize,
    /// Vocabulary size (`252_288` or `248_320`).
    pub vocab_size: usize,
    /// Per-layer mixer type (`"linear_attention"` | `"full_attention"`).
    pub layer_types: Vec<String>,
    /// Gated DeltaNet key heads (`16`).
    pub linear_num_key_heads: usize,
    /// Gated DeltaNet value heads (`32`).
    pub linear_num_value_heads: usize,
    /// Gated DeltaNet key head dim (`128`).
    pub linear_key_head_dim: usize,
    /// Gated DeltaNet value head dim (`128`).
    pub linear_value_head_dim: usize,
    /// Gated DeltaNet causal conv1d kernel size (`4`).
    #[serde(default = "default_conv_k")]
    pub linear_conv_kernel_dim: usize,
    /// Total routed MoE experts (`256`).
    pub num_experts: usize,
    /// Active routed experts per token (`8`).
    pub num_experts_per_tok: usize,
    /// Routed expert intermediate size (`512`).
    pub moe_intermediate_size: usize,
    /// Shared expert intermediate size (`512`).
    #[serde(default = "default_shared_inter")]
    pub shared_expert_intermediate_size: usize,
    /// Whether `q_proj` packs a sigmoid output gate (`true`).
    #[serde(default = "default_true")]
    pub attn_output_gate: bool,
    /// Whether RMSNorm uses zero-centered gamma (`1.0 + weight`) (`true`).
    #[serde(default = "default_true")]
    pub layernorm_zero_centered_gamma: bool,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: ThinkerRopeParams,
    /// Whether `lm_head` ties `embed_tokens` (`false`).
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

/// RoPE parameters for `fish_omni_text`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkerRopeParams {
    /// Partial rotary fraction (`0.25` -> `64`).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// RoPE base theta (`10_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl Default for ThinkerRopeParams {
    fn default() -> Self {
        Self {
            partial_rotary_factor: default_partial_rotary(),
            rope_theta: default_rope_theta(),
        }
    }
}

const fn default_audio_pad_token_id() -> u32 {
    248_076
}
const fn default_eos_token_id() -> u32 {
    248_046
}
const fn default_pad_token_id() -> u32 {
    248_044
}
const fn default_conv_k() -> usize {
    4
}
const fn default_shared_inter() -> usize {
    512
}
const fn default_true() -> bool {
    true
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_partial_rotary() -> f32 {
    0.25
}
const fn default_rope_theta() -> f32 {
    10_000_000.0
}
