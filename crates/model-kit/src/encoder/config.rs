//! Declarative Hugging Face `config.json` parser & architectural specification for bidirectional
//! transformer encoders (`xlm-roberta`, `roberta`, `bert`, `modernbert`, Jina-v3).
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ModelKitError, Result};

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Supported bidirectional encoder architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EncoderArchitecture {
    /// XLM-RoBERTa (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`): learned absolute positional
    /// embeddings with `pad_token_id + 1` offset, Post-LayerNorm, GELU MLP.
    XlmRoberta,
    /// RoBERTa (`FacebookAI/roberta-*`): same layer structure and `pad_token_id + 1` offset as
    /// XLM-RoBERTa.
    Roberta,
    /// Standard BERT (`BAAI/bge-small-en-v1.5`, E5, MiniLM): 0-indexed learned positional
    /// embeddings, token-type embeddings, Post-LayerNorm, GELU MLP.
    Bert,
    /// ModernBERT / Jina-v3 style: Pre-Norm (LayerNorm or RMSNorm), 1D RoPE with alternating
    /// global & local sliding-window bidirectional attention, GeGLU MLP, and final norm.
    ModernBert,
}

impl EncoderArchitecture {
    /// Maps a Hugging Face `model_type` string into an [`EncoderArchitecture`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] for unsupported encoder `model_type` values.
    pub fn from_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "xlm-roberta" | "xlm_roberta" | "xlm-roberta-xl" => Ok(Self::XlmRoberta),
            "roberta" => Ok(Self::Roberta),
            "bert" => Ok(Self::Bert),
            "modernbert" | "modern_bert" | "jina-bert" | "jina_bert" | "xlm-roberta-flash" => {
                Ok(Self::ModernBert)
            }
            other => Err(ModelKitError::InvalidConfig(format!(
                "unsupported encoder model_type `{other}` (supported: xlm-roberta, roberta, bert, \
                 modernbert)"
            ))),
        }
    }
}

/// Normalization primitive used inside an encoder block (static enum dispatch).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncoderNormSpec {
    /// Standard affine LayerNorm (`weight * (x - mean) / sqrt(var + eps) + bias`).
    LayerNorm {
        /// Numerical stability epsilon.
        eps: f32,
    },
    /// Root-Mean-Square LayerNorm (`weight * x / sqrt(mean(x^2) + eps) (+ optional bias)`).
    RmsNorm {
        /// Numerical stability epsilon.
        eps: f32,
    },
}

impl EncoderNormSpec {
    /// Numerical stability epsilon.
    #[must_use]
    pub const fn eps(self) -> f32 {
        match self {
            Self::LayerNorm { eps } | Self::RmsNorm { eps } => eps,
        }
    }

    /// Returns `true` when this norm uses RMSNorm rather than mean-centered LayerNorm.
    #[must_use]
    pub const fn is_rmsnorm(self) -> bool {
        matches!(self, Self::RmsNorm { .. })
    }
}

/// Normalization placement relative to residual addition in an encoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncoderNormPlacement {
    /// Classic BERT / RoBERTa / XLM-RoBERTa: `norm(x + sublayer(x))`.
    PostNorm,
    /// ModernBERT: `x + sublayer(norm(x))`.
    PreNorm,
}

/// Positional encoding strategy for an encoder backbone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncoderPosEncodingSpec {
    /// Learned absolute positional embedding lookup (`position_embeddings.weight`).
    LearnedAbsolute {
        /// Offset added to `0..seq_len` positions (`0` for BERT; `pad_token_id + 1` for
        /// RoBERTa / XLM-RoBERTa non-pad tokens).
        position_offset: u32,
        /// Padding token ID (`1` for RoBERTa/XLM-RoBERTa, `0` for BERT).
        pad_token_id: u32,
        /// Whether padding tokens pin their position ID to `pad_token_id` (RoBERTa convention).
        roberta_pad_positions: bool,
    },
    /// Rotary Position Embeddings (ModernBERT / Jina-v3).
    Rope {
        /// RoPE base frequency for global bidirectional layers.
        global_theta: f32,
        /// RoPE base frequency for local sliding-window layers.
        local_theta: f32,
    },
}

/// Per-layer bidirectional attention topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncoderAttentionKind {
    /// Full unmasked bidirectional attention across all tokens `0..seq_len`.
    Global,
    /// Symmetric local bidirectional sliding-window attention covering
    /// `|i - j| <= window_size / 2`.
    SlidingWindow {
        /// Total bidirectional window width (`>= 2`, half-radius is `window_size / 2`).
        window_size: usize,
    },
}

/// Feed-forward MLP activation family for an encoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncoderMlpSpec {
    /// Un-gated two-linear GELU MLP (`Wo(gelu(Wi(x)))`, BERT / RoBERTa / XLM-RoBERTa).
    Gelu,
    /// Gated GeGLU MLP (`Wo(gelu(gate(x)) * up(x))`, ModernBERT).
    GeGlu,
    /// Gated SwiGLU MLP (`Wo(silu(gate(x)) * up(x))`).
    SwiGlu,
}

/// Token pooling mode used by [`super::BidirectionalEncoder::encode_embeddings`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingMode {
    /// First token (`index 0`, `[CLS]` / `<s>`, default for BGE-M3 & BGE-v1.5).
    #[default]
    Cls,
    /// Unweighted mean over all token hidden states `0..seq_len` (default for ModernBERT / E5).
    Mean,
    /// Final token (`index seq_len - 1`).
    LastToken,
}

/// Detailed cross-encoder relevance output returning both the unnormalized raw logit and its
/// logistic sigmoid probability in `(0.0, 1.0)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrossEncoderScore {
    /// Raw classification logit before sigmoid (`z`, or `z_pos - z_neg` for 2-label heads).
    pub raw_logit: f32,
    /// Logistic sigmoid relevance score `1 / (1 + exp(-raw_logit))` in `[0.0, 1.0]`.
    pub sigmoid: f32,
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Per-layer declarative specification inside [`EncoderConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderLayerConfig {
    /// Zero-based layer index.
    pub layer_idx: usize,
    /// Global or local sliding-window bidirectional attention topology.
    pub attention_kind: EncoderAttentionKind,
    /// Layer-specific RoPE theta (`None` when using learned absolute positions).
    pub rope_theta: Option<f32>,
}

/// Complete declarative configuration for [`super::BidirectionalEncoder`], parsed directly from a
/// Hugging Face `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderConfig {
    /// Raw Hugging Face `model_type` string.
    pub model_type: String,
    /// Canonical encoder family.
    pub architecture: EncoderArchitecture,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Hidden width `D`.
    pub hidden_size: usize,
    /// Number of encoder layers `L`.
    pub num_hidden_layers: usize,
    /// Number of attention heads `H`.
    pub num_attention_heads: usize,
    /// Per-head dimension (`hidden_size / num_attention_heads`).
    pub head_dim: usize,
    /// MLP intermediate dimension `I`.
    pub intermediate_size: usize,
    /// Maximum supported input sequence length.
    pub max_position_embeddings: usize,
    /// Token type vocabulary size (`0` when token-type embeddings are absent).
    pub type_vocab_size: usize,
    /// Padding token ID.
    pub pad_token_id: u32,
    /// Normalization kind and epsilon.
    pub norm: EncoderNormSpec,
    /// Pre-norm vs. Post-norm placement.
    pub norm_placement: EncoderNormPlacement,
    /// Positional encoding strategy.
    pub pos_encoding: EncoderPosEncodingSpec,
    /// Feed-forward MLP family.
    pub mlp: EncoderMlpSpec,
    /// Whether a final normalization layer is applied after the last transformer block
    /// (`true` for ModernBERT).
    pub has_final_norm: bool,
    /// Default pooling mode recommended for this architecture (`Cls` for BERT/XLM-R, `Mean` for
    /// ModernBERT).
    pub default_pooling: PoolingMode,
    /// Number of classification labels declared in `config.json` (defaults to `1` for
    /// cross-encoder rerankers).
    pub num_labels: usize,
    /// Per-layer attention & RoPE schedule.
    pub layers: Vec<EncoderLayerConfig>,
}

#[derive(Debug, Deserialize)]
struct RawEncoderConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    type_vocab_size: Option<usize>,
    #[serde(default)]
    pad_token_id: Option<u32>,
    #[serde(default)]
    layer_norm_eps: Option<f32>,
    #[serde(default)]
    norm_eps: Option<f32>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    use_rmsnorm: Option<bool>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    mlp_activation: Option<String>,
    #[serde(default)]
    global_attn_every_n_layers: Option<usize>,
    #[serde(default)]
    local_attention: Option<usize>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    global_rope_theta: Option<f32>,
    #[serde(default)]
    local_rope_theta: Option<f32>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    num_labels: Option<usize>,
    #[serde(default)]
    id2label: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    classifier_pooling: Option<String>,
}

const fn default_max_pos() -> usize {
    512
}

impl EncoderConfig {
    /// Reads and parses `<model_dir>/config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `config.json` cannot be read, exceeds size
    /// limits, or contains invalid/unsupported hyperparameters.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let meta = std::fs::metadata(&path).map_err(|e| {
            ModelKitError::InvalidConfig(format!("failed to stat {}: {e}", path.display()))
        })?;
        if meta.len() > MAX_CONFIG_BYTES {
            return Err(ModelKitError::InvalidConfig(format!(
                "{} exceeds {MAX_CONFIG_BYTES} bytes",
                path.display()
            )));
        }
        let raw = std::fs::read_to_string(&path).map_err(|e| {
            ModelKitError::InvalidConfig(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::from_hf_config_json(&raw)
    }

    /// Parses a Hugging Face `config.json` string into a validated [`EncoderConfig`].
    ///
    /// Supports `xlm-roberta` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`), `roberta`, `bert`
    /// (BGE-v1.5 / E5 / MiniLM), and `modernbert` (ModernBERT / Jina-v3).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on malformed JSON, unsupported `model_type`, or
    /// invalid dimensions.
    pub fn from_hf_config_json(json: &str) -> Result<Self> {
        let raw: RawEncoderConfig = serde_json::from_str(json).map_err(|e| {
            ModelKitError::InvalidConfig(format!("invalid encoder config.json: {e}"))
        })?;
        let architecture = EncoderArchitecture::from_model_type(&raw.model_type)?;

        if raw.num_attention_heads == 0 || !raw.hidden_size.is_multiple_of(raw.num_attention_heads)
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "hidden_size ({}) must be a positive multiple of num_attention_heads ({})",
                raw.hidden_size, raw.num_attention_heads
            )));
        }
        let head_dim = raw.hidden_size / raw.num_attention_heads;

        let pad_token_id = raw.pad_token_id.unwrap_or(match architecture {
            EncoderArchitecture::XlmRoberta | EncoderArchitecture::Roberta => 1,
            EncoderArchitecture::Bert | EncoderArchitecture::ModernBert => 0,
        });

        let type_vocab_size = raw.type_vocab_size.unwrap_or(match architecture {
            EncoderArchitecture::ModernBert => 0,
            EncoderArchitecture::XlmRoberta | EncoderArchitecture::Roberta => 1,
            EncoderArchitecture::Bert => 2,
        });

        let eps = raw
            .norm_eps
            .or(raw.rms_norm_eps)
            .or(raw.layer_norm_eps)
            .unwrap_or(match architecture {
                EncoderArchitecture::Bert => 1e-12,
                EncoderArchitecture::XlmRoberta
                | EncoderArchitecture::Roberta
                | EncoderArchitecture::ModernBert => 1e-5,
            });

        let use_rms = raw
            .use_rmsnorm
            .unwrap_or_else(|| raw.rms_norm_eps.is_some() && raw.layer_norm_eps.is_none());
        let norm = if use_rms {
            EncoderNormSpec::RmsNorm { eps }
        } else {
            EncoderNormSpec::LayerNorm { eps }
        };

        let norm_placement = match architecture {
            EncoderArchitecture::ModernBert => EncoderNormPlacement::PreNorm,
            EncoderArchitecture::XlmRoberta
            | EncoderArchitecture::Roberta
            | EncoderArchitecture::Bert => EncoderNormPlacement::PostNorm,
        };

        let act_str = raw
            .mlp_activation
            .as_deref()
            .or(raw.hidden_act.as_deref())
            .map(str::to_ascii_lowercase);
        let mlp = match act_str.as_deref() {
            Some("geglu" | "gelu_glu") => EncoderMlpSpec::GeGlu,
            Some("swiglu" | "silu_glu") => EncoderMlpSpec::SwiGlu,
            Some("gelu" | "gelu_new" | "gelu_fast" | "gelu_pytorch_tanh") => EncoderMlpSpec::Gelu,
            None => match architecture {
                EncoderArchitecture::ModernBert => EncoderMlpSpec::GeGlu,
                EncoderArchitecture::XlmRoberta
                | EncoderArchitecture::Roberta
                | EncoderArchitecture::Bert => EncoderMlpSpec::Gelu,
            },
            Some(other) => {
                return Err(ModelKitError::InvalidConfig(format!(
                    "unsupported encoder hidden_act `{other}`"
                )));
            }
        };

        let (pos_encoding, layers) = match architecture {
            EncoderArchitecture::ModernBert => {
                let global_theta = raw
                    .global_rope_theta
                    .or(raw.rope_theta)
                    .unwrap_or(160_000.0);
                let local_theta = raw.local_rope_theta.unwrap_or(10_000.0);
                let global_every = raw.global_attn_every_n_layers.unwrap_or(3).max(1);
                let local_win = raw.local_attention.or(raw.sliding_window).unwrap_or(128);
                let mut layer_cfgs = Vec::with_capacity(raw.num_hidden_layers);
                for idx in 0..raw.num_hidden_layers {
                    let is_global = idx.is_multiple_of(global_every);
                    let (attention_kind, rope_theta) = if is_global {
                        (EncoderAttentionKind::Global, Some(global_theta))
                    } else {
                        (
                            EncoderAttentionKind::SlidingWindow {
                                window_size: local_win,
                            },
                            Some(local_theta),
                        )
                    };
                    layer_cfgs.push(EncoderLayerConfig {
                        layer_idx: idx,
                        attention_kind,
                        rope_theta,
                    });
                }
                (
                    EncoderPosEncodingSpec::Rope {
                        global_theta,
                        local_theta,
                    },
                    layer_cfgs,
                )
            }
            EncoderArchitecture::XlmRoberta | EncoderArchitecture::Roberta => {
                let pos_offset = pad_token_id.saturating_add(1);
                let layer_cfgs = (0..raw.num_hidden_layers)
                    .map(|idx| EncoderLayerConfig {
                        layer_idx: idx,
                        attention_kind: EncoderAttentionKind::Global,
                        rope_theta: None,
                    })
                    .collect();
                (
                    EncoderPosEncodingSpec::LearnedAbsolute {
                        position_offset: pos_offset,
                        pad_token_id,
                        roberta_pad_positions: true,
                    },
                    layer_cfgs,
                )
            }
            EncoderArchitecture::Bert => {
                let layer_cfgs = (0..raw.num_hidden_layers)
                    .map(|idx| EncoderLayerConfig {
                        layer_idx: idx,
                        attention_kind: EncoderAttentionKind::Global,
                        rope_theta: None,
                    })
                    .collect();
                (
                    EncoderPosEncodingSpec::LearnedAbsolute {
                        position_offset: 0,
                        pad_token_id,
                        roberta_pad_positions: false,
                    },
                    layer_cfgs,
                )
            }
        };

        let default_pooling = match raw.classifier_pooling.as_deref() {
            Some("mean") => PoolingMode::Mean,
            Some("cls") => PoolingMode::Cls,
            _ => match architecture {
                EncoderArchitecture::ModernBert => PoolingMode::Mean,
                EncoderArchitecture::XlmRoberta
                | EncoderArchitecture::Roberta
                | EncoderArchitecture::Bert => PoolingMode::Cls,
            },
        };

        let num_labels = raw
            .num_labels
            .or_else(|| raw.id2label.as_ref().map(serde_json::Map::len))
            .unwrap_or(1)
            .max(1);

        let cfg = Self {
            model_type: raw.model_type,
            architecture,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            head_dim,
            intermediate_size: raw.intermediate_size,
            max_position_embeddings: raw.max_position_embeddings,
            type_vocab_size,
            pad_token_id,
            norm,
            norm_placement,
            pos_encoding,
            mlp,
            has_final_norm: matches!(architecture, EncoderArchitecture::ModernBert),
            default_pooling,
            num_labels,
            layers,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all encoder architectural invariants.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid dimensions, head geometry, or eps/RoPE
    /// parameters.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.max_position_embeddings == 0
        {
            return Err(ModelKitError::InvalidConfig(
                "all encoder dimensions must be > 0".to_owned(),
            ));
        }
        if self.num_attention_heads.saturating_mul(self.head_dim) != self.hidden_size {
            return Err(ModelKitError::InvalidConfig(format!(
                "num_attention_heads ({}) * head_dim ({}) != hidden_size ({})",
                self.num_attention_heads, self.head_dim, self.hidden_size
            )));
        }
        if self.head_dim > 128 || !self.head_dim.is_multiple_of(4) {
            return Err(ModelKitError::InvalidConfig(format!(
                "encoder head_dim ({}) must be a multiple of 4 in 4..=128",
                self.head_dim
            )));
        }
        if !self.norm.eps().is_finite() || self.norm.eps() <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "norm eps must be finite and > 0, got {}",
                self.norm.eps()
            )));
        }
        if self.layers.len() != self.num_hidden_layers {
            return Err(ModelKitError::InvalidConfig(format!(
                "layers.len() ({}) != num_hidden_layers ({})",
                self.layers.len(),
                self.num_hidden_layers
            )));
        }
        if let EncoderPosEncodingSpec::Rope {
            global_theta,
            local_theta,
        } = self.pos_encoding
            && (!global_theta.is_finite()
                || global_theta <= 0.0
                || !local_theta.is_finite()
                || local_theta <= 0.0)
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "RoPE theta must be finite and > 0, got global={global_theta}, local={local_theta}"
            )));
        }
        for layer in &self.layers {
            if let EncoderAttentionKind::SlidingWindow { window_size } = layer.attention_kind
                && window_size == 0
            {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {} sliding window_size must be > 0",
                    layer.layer_idx
                )));
            }
        }
        Ok(())
    }

    /// Computes Hugging Face position IDs for `token_ids` under learned absolute positional
    /// embeddings (handling RoBERTa/XLM-RoBERTa's `pad_token_id + cumsum` convention).
    #[must_use]
    pub fn position_ids_for_tokens(&self, token_ids: &[u32]) -> Vec<u32> {
        let max_pos = u32::try_from(self.max_position_embeddings.saturating_sub(1)).unwrap_or(0);
        match self.pos_encoding {
            EncoderPosEncodingSpec::LearnedAbsolute {
                position_offset,
                pad_token_id,
                roberta_pad_positions,
            } => {
                if roberta_pad_positions {
                    let mut cumsum = 0_u32;
                    token_ids
                        .iter()
                        .map(|&tok| {
                            if tok == pad_token_id {
                                pad_token_id.min(max_pos)
                            } else {
                                cumsum = cumsum.saturating_add(1);
                                pad_token_id.saturating_add(cumsum).min(max_pos)
                            }
                        })
                        .collect()
                } else {
                    (0..token_ids.len())
                        .map(|i| {
                            let idx = u32::try_from(i).unwrap_or(u32::MAX);
                            position_offset.saturating_add(idx).min(max_pos)
                        })
                        .collect()
                }
            }
            EncoderPosEncodingSpec::Rope { .. } => (0..token_ids.len())
                .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
                .collect(),
        }
    }
}
