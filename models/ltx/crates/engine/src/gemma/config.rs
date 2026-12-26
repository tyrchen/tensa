//! Gemma 4 12B text encoder configuration parsed from safetensors `__metadata__["gemma_config"]`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised by `ltx-gemma`.
#[derive(Debug, Error)]
pub enum GemmaError {
    /// Metal runtime or checkpoint loading error.
    #[error("metal error: {0}")]
    Metal(#[from] crate::metal_runtime::MetalError),

    /// Missing or invalid `gemma_config` metadata.
    #[error("invalid gemma config: {0}")]
    Config(String),

    /// Tokenizer loading or encoding error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

/// Attention mechanism type for each Gemma 4 decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerAttentionType {
    /// Local causal sliding-window attention (`head_dim = 256`, `sliding_window = 1024`).
    SlidingAttention,
    /// Global causal full attention (`global_head_dim = 512`, `attention_k_eq_v = true`).
    FullAttention,
}

/// Rotary position embedding parameters for sliding or full attention layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParams {
    /// Base RoPE frequency theta (`10_000.0` sliding, `1_000_000.0` full).
    #[serde(default = "default_theta")]
    pub rope_theta: f64,
    /// Fraction of `head_dim` rotated (`1.0` for sliding, `0.25` for proportional full).
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    /// RoPE type (`"default"` or `"proportional"`).
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

fn default_theta() -> f64 {
    10_000.0
}

fn default_partial_rotary_factor() -> f64 {
    1.0
}

fn default_rope_type() -> String {
    "default".to_owned()
}

/// Per-attention-type RoPE configuration container.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4RopeParameters {
    /// Sliding attention RoPE parameters.
    pub sliding_attention: RopeParams,
    /// Full (global) attention RoPE parameters.
    pub full_attention: RopeParams,
}

/// Text backbone configuration matching `gemma4-12b-ltx-v1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gemma4TextConfig {
    /// Vocabulary size (262,144).
    pub vocab_size: usize,
    /// Hidden state width (3,840).
    pub hidden_size: usize,
    /// GeGLU intermediate width (15,360).
    pub intermediate_size: usize,
    /// Number of transformer layers (48).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (16).
    pub num_attention_heads: usize,
    /// Number of KV heads for sliding layers (8).
    pub num_key_value_heads: usize,
    /// Head dimension for sliding layers (256).
    pub head_dim: usize,
    /// Head dimension for global/full layers (512).
    #[serde(default = "default_global_head_dim")]
    pub global_head_dim: usize,
    /// Number of KV heads for global/full layers (1).
    #[serde(default = "default_num_global_kv_heads")]
    pub num_global_key_value_heads: usize,
    /// Whether global layers tie V to K (no separate `v_proj`).
    #[serde(default)]
    pub attention_k_eq_v: bool,
    /// Local sliding attention window size (1024).
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    /// BOS token ID (2).
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    /// Padding token ID (0).
    #[serde(default)]
    pub pad_token_id: u32,
    /// Layer-by-layer attention schedule.
    pub layer_types: Vec<LayerAttentionType>,
    /// Sliding & full RoPE parameters.
    pub rope_parameters: Gemma4RopeParameters,
}

fn default_global_head_dim() -> usize {
    512
}
fn default_num_global_kv_heads() -> usize {
    1
}
fn default_sliding_window() -> usize {
    1024
}
fn default_rms_eps() -> f32 {
    1e-6
}
fn default_bos() -> u32 {
    2
}

impl Gemma4TextConfig {
    /// Parses `Gemma4TextConfig` from the safetensors `__metadata__["gemma_config"]` JSON value.
    ///
    /// # Errors
    /// Returns [`GemmaError::Config`] if metadata is missing or malformed.
    pub fn from_safetensors_metadata(
        metadata: &std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<Self, GemmaError> {
        let raw = metadata
            .get("gemma_config")
            .ok_or_else(|| GemmaError::Config("missing '__metadata__.gemma_config'".to_owned()))?;
        let root: serde_json::Value = if let Some(s) = raw.as_str() {
            serde_json::from_str(s)
                .map_err(|e| GemmaError::Config(format!("invalid gemma_config JSON: {e}")))?
        } else {
            raw.clone()
        };
        let text_val = root.get("text_config").unwrap_or(&root);
        let cfg: Self = serde_json::from_value(text_val.clone())
            .map_err(|e| GemmaError::Config(format!("failed to parse Gemma4TextConfig: {e}")))?;
        if cfg.layer_types.len() != cfg.num_hidden_layers {
            return Err(GemmaError::Config(format!(
                "layer_types len ({}) != num_hidden_layers ({})",
                cfg.layer_types.len(),
                cfg.num_hidden_layers
            )));
        }
        Ok(cfg)
    }

    /// Precomputes shared-across-heads `(cos, sin)` tables `[seq_len, head_dim / 2]` for
    /// either standard or Gemma 4 proportional partial RoPE, starting position IDs at `0`
    /// from `first_valid_pos` (matching left-padded HuggingFace `attention_mask.cumsum(-1) - 1`).
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn build_rope_tables(
        seq_len: usize,
        head_dim: usize,
        params: &RopeParams,
        first_valid_pos: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let half_d = head_dim / 2;
        let rotary_dim = ((head_dim as f64) * params.partial_rotary_factor)
            .round()
            .clamp(2.0, head_dim as f64) as usize;
        let rot_half = (rotary_dim / 2).min(half_d);
        let is_proportional = params.rope_type.eq_ignore_ascii_case("proportional");
        let denom = if is_proportional {
            head_dim as f64
        } else {
            (rot_half * 2) as f64
        };

        let mut inv_freq = vec![0.0_f64; half_d];
        for (i, slot) in inv_freq.iter_mut().enumerate().take(rot_half) {
            let exp = (2 * i) as f64 / denom;
            *slot = 1.0 / params.rope_theta.powf(exp);
        }

        let mut cos = vec![1.0_f32; seq_len * half_d];
        let mut sin = vec![0.0_f32; seq_len * half_d];
        for idx in 0..seq_len {
            let p = idx.saturating_sub(first_valid_pos) as f64;
            let row = idx * half_d;
            for i in 0..rot_half {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() as f32;
                sin[row + i] = angle.sin() as f32;
            }
        }
        (cos, sin)
    }
}

impl From<tensa_core::BackendError> for GemmaError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(crate::metal_runtime::MetalError::from(err))
    }
}
