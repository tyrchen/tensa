//! LTX-2.5 Dual-Stream DiT configuration parsed from safetensors `__metadata__["config"]`.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors raised by `ltx-dit`.
#[derive(Debug, Error)]
pub enum DitError {
    /// Metal runtime or safetensors error.
    #[error("metal error: {0}")]
    Metal(#[from] crate::metal_runtime::MetalError),

    /// Core geometry/RoPE error.
    #[error("core error: {0}")]
    Core(#[from] crate::core::LtfxError),

    /// Missing or invalid transformer config metadata.
    #[error("invalid DiT config: {0}")]
    Config(String),
}

/// Configuration for the LTX-2.5 22B `AVTransformer3DModel` and its 1D connectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtxDitConfig {
    /// Video attention head count (32).
    #[serde(default = "d32")]
    pub num_attention_heads: usize,
    /// Video per-head dimension (128 -> video dim = 4096).
    #[serde(default = "d128")]
    pub attention_head_dim: usize,
    /// Video input latent channels (128).
    #[serde(default = "d128")]
    pub in_channels: usize,
    /// Video output latent channels (128).
    #[serde(default = "d128")]
    pub out_channels: usize,
    /// Number of dual-stream transformer blocks (48).
    #[serde(default = "d48")]
    pub num_layers: usize,
    /// Video text cross-attention width (4096).
    #[serde(default = "d4096")]
    pub cross_attention_dim: usize,
    /// RMSNorm epsilon (`1e-6`).
    #[serde(default = "deps")]
    pub norm_eps: f32,
    /// RoPE base theta (`10000.0`).
    #[serde(default = "dtheta")]
    pub positional_embedding_theta: f64,
    /// 3D video RoPE max positions (`[20, 2048, 2048]`).
    #[serde(default = "d_video_max_pos")]
    pub positional_embedding_max_pos: Vec<f64>,
    /// Timestep scaling multiplier (`1000`).
    #[serde(default = "d1000")]
    pub timestep_scale_multiplier: f64,
    /// Cross-attention timestep scaling multiplier (`1000.0`).
    #[serde(default = "d1000")]
    pub av_ca_timestep_scale_multiplier: f64,
    /// Audio attention head count (32).
    #[serde(default = "d32")]
    pub audio_num_attention_heads: usize,
    /// Audio per-head dimension (64 -> audio dim = 2048).
    #[serde(default = "d64")]
    pub audio_attention_head_dim: usize,
    /// Audio output channels (128).
    #[serde(default = "d128")]
    pub audio_out_channels: usize,
    /// Audio text cross-attention width (2048).
    #[serde(default = "d2048")]
    pub audio_cross_attention_dim: usize,
    /// 1D audio RoPE max position (`[20]`).
    #[serde(default = "d_audio_max_pos")]
    pub audio_positional_embedding_max_pos: Vec<f64>,
    /// Enable gated attention (`to_gate_logits`).
    #[serde(default = "dtrue")]
    pub apply_gated_attention: bool,
    /// Enable cross-attention AdaLN modulation (`scale_shift_table` 9 rows +
    /// `prompt_scale_shift_table`).
    #[serde(default = "dtrue")]
    pub cross_attention_adaln: bool,
    /// Number of connector 1D transformer layers (8).
    #[serde(default = "d8")]
    pub connector_num_layers: usize,
    /// Video connector attention heads (32).
    #[serde(default = "d32")]
    pub connector_num_attention_heads: usize,
    /// Video connector head dim (128).
    #[serde(default = "d128")]
    pub connector_attention_head_dim: usize,
    /// Audio connector attention heads (32).
    #[serde(default = "d32")]
    pub audio_connector_num_attention_heads: usize,
    /// Audio connector head dim (64).
    #[serde(default = "d64")]
    pub audio_connector_attention_head_dim: usize,
    /// Number of learnable registers in 1D connectors (128).
    #[serde(default = "d128")]
    pub connector_num_learnable_registers: usize,
    /// Connector RoPE max pos (`[4096]`).
    #[serde(default = "d_conn_max_pos")]
    pub connector_positional_embedding_max_pos: Vec<f64>,
    /// Apply final RMSNorm after connector layers.
    #[serde(default = "dtrue")]
    pub connector_norm_output: bool,
    /// Apply gated attention inside 1D connectors.
    #[serde(default = "dtrue")]
    pub connector_apply_gated_attention: bool,
}

const fn d8() -> usize {
    8
}
const fn d32() -> usize {
    32
}
const fn d48() -> usize {
    48
}
const fn d64() -> usize {
    64
}
const fn d128() -> usize {
    128
}
const fn d2048() -> usize {
    2048
}
const fn d4096() -> usize {
    4096
}
const fn deps() -> f32 {
    1e-6
}
const fn dtheta() -> f64 {
    10_000.0
}
const fn d1000() -> f64 {
    1000.0
}
const fn dtrue() -> bool {
    true
}
fn d_video_max_pos() -> Vec<f64> {
    vec![20.0, 2048.0, 2048.0]
}
fn d_audio_max_pos() -> Vec<f64> {
    vec![20.0]
}
fn d_conn_max_pos() -> Vec<f64> {
    vec![4096.0]
}

impl LtxDitConfig {
    /// Video inner hidden dimension (`num_attention_heads * attention_head_dim`, 4096).
    #[must_use]
    pub const fn video_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Audio inner hidden dimension (`audio_num_attention_heads * audio_attention_head_dim`, 2048).
    #[must_use]
    pub const fn audio_dim(&self) -> usize {
        self.audio_num_attention_heads * self.audio_attention_head_dim
    }

    /// Parses `LtxDitConfig` from safetensors `__metadata__["config"]`.
    ///
    /// # Errors
    /// Returns [`DitError::Config`] if metadata is missing or invalid.
    pub fn from_safetensors_metadata(
        metadata: &std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<Self, DitError> {
        let raw = metadata
            .get("config")
            .ok_or_else(|| DitError::Config("missing '__metadata__.config'".to_owned()))?;
        let root: serde_json::Value = if let Some(s) = raw.as_str() {
            serde_json::from_str(s)
                .map_err(|e| DitError::Config(format!("invalid DiT config JSON: {e}")))?
        } else {
            raw.clone()
        };
        let tr = root.get("transformer").unwrap_or(&root);
        if !tr.is_object() {
            return Err(DitError::Config(
                "DiT config JSON must be an object".to_owned(),
            ));
        }
        serde_json::from_value(tr.clone())
            .map_err(|e| DitError::Config(format!("failed to parse LtxDitConfig: {e}")))
    }
}

impl From<tensa_core::BackendError> for DitError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(crate::metal_runtime::MetalError::from(err))
    }
}
