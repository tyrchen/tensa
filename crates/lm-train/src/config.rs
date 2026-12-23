//! HuggingFace `config.json` parser & validator for dense Causal LMs (`qwen2`, `qwen3`, `llama`,
//! `mistral`, `smollm`).
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{LmTrainError, Result};

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Supported dense Causal LM architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CausalLmFamily {
    /// Qwen2 / Qwen2.5 / DeepSeek-R1-Distill-Qwen (SwiGLU, GQA, optional QKV bias).
    Qwen2,
    /// Qwen3 dense (SwiGLU, GQA, per-head `q_norm` & `k_norm`).
    Qwen3,
    /// Llama 2 / Llama 3 / SmolLM (SwiGLU, GQA, no bias).
    Llama,
    /// Mistral dense (SwiGLU, GQA, no bias).
    Mistral,
}

impl CausalLmFamily {
    /// Parses HuggingFace `model_type` string into a supported dense family.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] for unsupported architectures.
    pub fn from_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            "llama" => Ok(Self::Llama),
            "mistral" => Ok(Self::Mistral),
            other => Err(LmTrainError::Config(format!(
                "unsupported Causal LM model_type `{other}` (supported: qwen2, qwen3, llama, \
                 mistral)"
            ))),
        }
    }
}

/// Architecture hyperparameters loaded from HuggingFace `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalLmConfig {
    /// Raw HuggingFace `model_type` string.
    pub model_type: String,
    /// Parsed model family.
    pub family: CausalLmFamily,
    /// Hidden dimension `D`.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Number of decoder layers `L`.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA when `< num_attention_heads`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (defaults to `hidden_size / num_attention_heads` when omitted in JSON).
    pub head_dim: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// RoPE base frequency (`rope_theta`).
    pub rope_theta: f64,
    /// Maximum context length (`max_position_embeddings`).
    pub max_position_embeddings: usize,
    /// Whether `lm_head.weight` shares storage with `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// Whether Q/K/V projections carry bias vectors (true by default for `qwen2`).
    pub attention_bias: bool,
    /// Whether per-head Q/K RMSNorm is applied before RoPE (true for `qwen3`).
    pub has_qk_norm: bool,
    /// Optional BOS token ID.
    pub bos_token_id: Option<u32>,
    /// EOS token IDs (supports single integer or list in HF `config.json`).
    pub eos_token_ids: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct RawHfConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    bos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    hidden_act: Option<String>,
}

const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f64 {
    10_000.0
}
const fn default_max_pos() -> usize {
    32_768
}

fn parse_first_u32(val: Option<&serde_json::Value>) -> Option<u32> {
    match val? {
        serde_json::Value::Number(n) => n.as_u64().and_then(|u| u32::try_from(u).ok()),
        serde_json::Value::Array(arr) => arr
            .first()
            .and_then(serde_json::Value::as_u64)
            .and_then(|u| u32::try_from(u).ok()),
        _ => None,
    }
}

fn parse_all_u32(val: Option<&serde_json::Value>) -> Vec<u32> {
    match val {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|u| u32::try_from(u).ok())
            .into_iter()
            .collect(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|u| u32::try_from(u).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

impl CausalLmConfig {
    /// Parses and validates a HuggingFace `config.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on I/O, JSON, or architecture validation failure.
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path)?;
        if !meta.is_file() || meta.len() > MAX_CONFIG_BYTES {
            return Err(LmTrainError::Config(format!(
                "`{}` must be a regular file <= {MAX_CONFIG_BYTES} bytes",
                path.display()
            )));
        }
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Parses and validates a HuggingFace `config.json` string.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid fields or unsupported architecture.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawHfConfig = serde_json::from_str(json)?;
        let family = CausalLmFamily::from_model_type(&raw.model_type)?;
        if let Some(ref act) = raw.hidden_act
            && act != "silu"
        {
            return Err(LmTrainError::Config(format!(
                "unsupported hidden_act `{act}` (only SwiGLU/`silu` is supported)"
            )));
        }
        if raw.hidden_size == 0
            || raw.intermediate_size == 0
            || raw.num_hidden_layers == 0
            || raw.num_attention_heads == 0
            || raw.vocab_size == 0
        {
            return Err(LmTrainError::Config(
                "model dimensions and layer counts must all be > 0".to_owned(),
            ));
        }
        let kv_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
        if kv_heads == 0 || !raw.num_attention_heads.is_multiple_of(kv_heads) {
            return Err(LmTrainError::Config(format!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({kv_heads})",
                raw.num_attention_heads
            )));
        }
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(2) {
            return Err(LmTrainError::Config(format!(
                "head_dim must be even and in 2..=256, got {head_dim}"
            )));
        }
        let attention_bias = raw
            .attention_bias
            .unwrap_or(matches!(family, CausalLmFamily::Qwen2));
        let has_qk_norm = matches!(family, CausalLmFamily::Qwen3);

        Ok(Self {
            model_type: raw.model_type,
            family,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: kv_heads,
            head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            max_position_embeddings: raw.max_position_embeddings,
            tie_word_embeddings: raw.tie_word_embeddings,
            attention_bias,
            has_qk_norm,
            bos_token_id: parse_first_u32(raw.bos_token_id.as_ref()),
            eos_token_ids: parse_all_u32(raw.eos_token_id.as_ref()),
        })
    }

    /// Total query projection width `num_attention_heads * head_dim`.
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Total key/value projection width `num_key_value_heads * head_dim`.
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Attention scale `1 / sqrt(head_dim)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn attn_scale(&self) -> f32 {
        (self.head_dim as f32).sqrt().recip()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_qwen2_qwen3_and_llama_configs() {
        let q2 = CausalLmConfig::from_json_str(
            r#"{
                "model_type": "qwen2",
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "vocab_size": 151936,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "eos_token_id": 151643
            }"#,
        )
        .expect("qwen2 config");
        assert_eq!(q2.family, CausalLmFamily::Qwen2);
        assert_eq!(q2.head_dim, 128);
        assert!(q2.attention_bias);
        assert!(!q2.has_qk_norm);
        assert_eq!(q2.eos_token_ids, vec![151_643]);

        let q3 = CausalLmConfig::from_json_str(
            r#"{
                "model_type": "qwen3",
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "eos_token_id": [151645, 151643]
            }"#,
        )
        .expect("qwen3 config");
        assert_eq!(q3.family, CausalLmFamily::Qwen3);
        assert_eq!(q3.q_dim(), 2048);
        assert_eq!(q3.kv_dim(), 1024);
        assert!(!q3.attention_bias);
        assert!(q3.has_qk_norm);
        assert_eq!(q3.eos_token_ids, vec![151_645, 151_643]);
    }
}
