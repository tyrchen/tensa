//! Configuration structures matching `fishaudio/realtime1-mini-atd/config.json` (`clade:RFC-134`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    atd::error::{FishAtdError, Result},
    audio_encoder::{FishAudioEncoderConfig, MelCalibration},
};

/// Top-level `config.json` for `fishaudio/realtime1-mini-atd`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FishAtdConfig {
    /// Shared 0.6B causal streaming audio encoder configuration.
    pub audio_encoder_config: FishAudioEncoderConfig,
    /// 32-layer hybrid GDN + GQA Dense 4B language backbone configuration.
    pub text_config: FishAtdTextConfig,
    /// Streaming chunking, turn token IDs, mel calibration, and decode-chain defaults.
    pub turn_detection: TurnDetectionConfig,
}

impl FishAtdConfig {
    /// Reads and validates `config.json` from a local checkpoint directory (synchronous load path).
    ///
    /// # Errors
    ///
    /// Returns an I/O, JSON, or validation error.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let text = std::fs::read_to_string(&path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all cross-component invariants.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError::InvalidArg`] if any dimension or turn-detection setting is invalid.
    pub fn validate(&self) -> Result<()> {
        self.audio_encoder_config.validate()?;
        if self.audio_encoder_config.output_dim != self.text_config.hidden_size {
            return Err(FishAtdError::InvalidArg {
                field: "audio_encoder_config.output_dim",
                reason: format!(
                    "audio output_dim ({}) != text hidden_size ({})",
                    self.audio_encoder_config.output_dim, self.text_config.hidden_size
                ),
            });
        }
        if self.text_config.layer_types.len() != self.text_config.num_hidden_layers {
            return Err(FishAtdError::InvalidArg {
                field: "text_config.layer_types",
                reason: format!(
                    "layer_types len ({}) != num_hidden_layers ({})",
                    self.text_config.layer_types.len(),
                    self.text_config.num_hidden_layers
                ),
            });
        }
        let [lo, hi] = self.turn_detection.chunk_encoder_frames;
        if hi <= lo || hi - lo != self.turn_detection.audio_slots_per_chunk {
            return Err(FishAtdError::InvalidArg {
                field: "turn_detection.chunk_encoder_frames",
                reason: format!(
                    "frame slice [{lo}, {hi}) does not match audio_slots_per_chunk ({})",
                    self.turn_detection.audio_slots_per_chunk
                ),
            });
        }
        if self.turn_detection.turn_token_ids.len() != 8 {
            return Err(FishAtdError::InvalidArg {
                field: "turn_detection.turn_token_ids",
                reason: format!(
                    "expected 8 turn token IDs, got {}",
                    self.turn_detection.turn_token_ids.len()
                ),
            });
        }
        self.turn_detection.mel_calibration.validate()?;
        Ok(())
    }
}

/// 32-layer hybrid GDN + GQA Dense text backbone configuration (`fish_atd_text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FishAtdTextConfig {
    /// Hidden size `D` (`2560`).
    pub hidden_size: usize,
    /// Dense SwiGLU MLP intermediate size (`9216`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`32`).
    pub num_hidden_layers: usize,
    /// Query attention head count (`16`).
    pub num_attention_heads: usize,
    /// Key/value attention head count (`4`).
    pub num_key_value_heads: usize,
    /// Attention head dimension (`256`).
    pub head_dim: usize,
    /// Vocabulary size (`252_288`).
    pub vocab_size: usize,
    /// Per-layer mixer type (`"linear_attention"` | `"full_attention"`).
    pub layer_types: Vec<String>,
    /// Gated DeltaNet key head count (`16`).
    pub linear_num_key_heads: usize,
    /// Gated DeltaNet value head count (`32`).
    pub linear_num_value_heads: usize,
    /// Gated DeltaNet key head dim (`128`).
    pub linear_key_head_dim: usize,
    /// Gated DeltaNet value head dim (`128`).
    pub linear_value_head_dim: usize,
    /// Gated DeltaNet causal conv1d kernel size (`4`).
    #[serde(default = "default_conv_k")]
    pub linear_conv_kernel_dim: usize,
    /// Whether `q_proj` includes a packed sigmoid output gate (`true`).
    #[serde(default = "default_true")]
    pub attn_output_gate: bool,
    /// Whether RMSNorm weights are zero-centered (`1.0 + weight`) (`true`).
    #[serde(default = "default_true")]
    pub layernorm_zero_centered_gamma: bool,
    /// Whether Q/K RMSNorm is applied before RoPE (`true`).
    #[serde(default = "default_true")]
    pub use_qk_norm: bool,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// RoPE parameters.
    #[serde(default)]
    pub rope_parameters: AtdRopeParams,
    /// Whether `lm_head` is tied to `embed_tokens` (`true`).
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
}

/// RoPE parameters for `fish_atd_text`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtdRopeParams {
    /// Partial rotary fraction (`0.25` -> `rotary_dim = 64`).
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    /// RoPE base theta (`10_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

impl Default for AtdRopeParams {
    fn default() -> Self {
        Self {
            partial_rotary_factor: default_partial_rotary(),
            rope_theta: default_rope_theta(),
        }
    }
}

/// Assistant playback state token IDs (`playing` / `idle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTokenIds {
    /// Token ID for `<|asst_playing|>` (`252235`).
    pub playing: u32,
    /// Token ID for `<|asst_idle|>` (`252236`).
    pub idle: u32,
}

/// Streaming turn-detection geometry, special token IDs, and decode-chain defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnDetectionConfig {
    /// Chunk duration in seconds (`0.32`).
    #[serde(default = "default_chunk_duration")]
    pub chunk_duration_sec: f32,
    /// Tokens fed into the backbone per 320 ms chunk (`8`).
    #[serde(default = "default_tokens_per_chunk")]
    pub tokens_per_chunk: usize,
    /// Audio embedding slots per chunk (`4`).
    #[serde(default = "default_audio_slots")]
    pub audio_slots_per_chunk: usize,
    /// Sliding mel window frames fed to the audio encoder (`300`).
    #[serde(default = "default_chunk_frames")]
    pub chunk_frames: usize,
    /// Slice `[lo, hi)` of encoded audio frames selected for the 4 chunk audio slots (`[35, 39]`).
    #[serde(default = "default_chunk_encoder_frames")]
    pub chunk_encoder_frames: [usize; 2],
    /// Default digital-silence preroll chunks (`4`).
    #[serde(default = "default_preroll_chunks")]
    pub preroll_chunks: usize,
    /// Maximum context chunks before hard reset (`2000`).
    #[serde(default = "default_max_chunks")]
    pub max_chunks: usize,
    /// Ordered 8 turn token IDs matching `TURN_TOKEN_ORDER`.
    pub turn_token_ids: Vec<u32>,
    /// Assistant playback state token IDs.
    pub state_token_ids: StateTokenIds,
    /// `<|turn_slot|>` token ID (`252237`).
    pub turn_slot_token_id: u32,
    /// `<|audio_start|>` token ID (`248070`).
    pub audio_start_token_id: u32,
    /// `<|audio_end|>` token ID (`248071`).
    pub audio_end_token_id: u32,
    /// `<|audio_pad|>` token ID (`248076`).
    pub audio_pad_token_id: u32,
    /// Mel calibration parameters.
    #[serde(default)]
    pub mel_calibration: MelCalibration,
    /// Decode-chain thresholds and reset policy defaults.
    #[serde(default)]
    pub decode_defaults: DecodeDefaults,
}

/// Post-processing decode-chain defaults from `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeDefaults {
    /// Two-chunk probability sum threshold (`0.6`).
    #[serde(default = "default_theta")]
    pub theta: f32,
    /// Cooldown extension threshold (`0.2`).
    #[serde(default = "default_theta_ev")]
    pub theta_ev: f32,
    /// Cooldown tolerance in chunks (`2`).
    #[serde(default = "default_tol")]
    pub tol: usize,
    /// Eager confirmation window (`2`).
    #[serde(default = "default_k_confirm")]
    pub k_confirm: usize,
    /// Silence timeout in chunks (`6`).
    #[serde(default = "default_max_silent")]
    pub max_silent_chunks: usize,
    /// Extra confirmation chunks after `k_confirm` (`1`).
    #[serde(default = "default_confirm_extra")]
    pub confirm_extra_chunks: usize,
    /// Quiet-boundary soft context reset threshold (`906`).
    #[serde(default = "default_soft_reset")]
    pub soft_reset_chunks: usize,
    /// Hard context reset threshold (`2000`).
    #[serde(default = "default_hard_reset")]
    pub hard_reset_chunks: usize,
    /// Consecutive quiet chunks needed to trigger soft reset (`6`).
    #[serde(default = "default_reset_quiet")]
    pub reset_quiet_chunks: usize,
}

impl Default for DecodeDefaults {
    fn default() -> Self {
        Self {
            theta: default_theta(),
            theta_ev: default_theta_ev(),
            tol: default_tol(),
            k_confirm: default_k_confirm(),
            max_silent_chunks: default_max_silent(),
            confirm_extra_chunks: default_confirm_extra(),
            soft_reset_chunks: default_soft_reset(),
            hard_reset_chunks: default_hard_reset(),
            reset_quiet_chunks: default_reset_quiet(),
        }
    }
}

const fn default_conv_k() -> usize {
    4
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
const fn default_chunk_duration() -> f32 {
    0.32
}
const fn default_tokens_per_chunk() -> usize {
    8
}
const fn default_audio_slots() -> usize {
    4
}
const fn default_chunk_frames() -> usize {
    300
}
const fn default_chunk_encoder_frames() -> [usize; 2] {
    [35, 39]
}
const fn default_preroll_chunks() -> usize {
    4
}
const fn default_max_chunks() -> usize {
    2000
}
const fn default_theta() -> f32 {
    0.6
}
const fn default_theta_ev() -> f32 {
    0.2
}
const fn default_tol() -> usize {
    2
}
const fn default_k_confirm() -> usize {
    2
}
const fn default_max_silent() -> usize {
    6
}
const fn default_confirm_extra() -> usize {
    1
}
const fn default_soft_reset() -> usize {
    906
}
const fn default_hard_reset() -> usize {
    2000
}
const fn default_reset_quiet() -> usize {
    6
}
