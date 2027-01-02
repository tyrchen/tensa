//! Data-driven declarative decoder blueprint (`DecoderBlueprint`) compiling Hugging Face
//! `config.json` into static enum per-layer specifications (`NormSpec`, `PosEncodingSpec`,
//! `TokenMixerSpec`, `ChannelMixerSpec`) covering `llama`, `mistral`, `qwen2`, `qwen3`,
//! `qwen3_moe`, `mixtral`, `glm4`/`chatglm`, and `gemma2`/`gemma3`/`gemma4`.
#![forbid(unsafe_code)]

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvCacheConfig, KvLayerLayout, KvQuantMode},
    transformer::NormPlacement,
};

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// Supported CausalLM decoder architecture families compiled by [`DecoderBlueprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DecoderFamily {
    /// Llama 2 / Llama 3 / Llama 4 dense layers (Pre-RMSNorm, GQA, RoPE, SwiGLU).
    Llama,
    /// Mistral / Mistral Small (Pre-RMSNorm, GQA + optional sliding window, RoPE, SwiGLU).
    Mistral,
    /// Qwen2 / Qwen2.5 (Pre-RMSNorm, GQA with QKV bias, RoPE, SwiGLU).
    Qwen2,
    /// Qwen3 dense (Pre-RMSNorm, GQA with per-head QK-RMSNorm, RoPE, SwiGLU).
    Qwen3,
    /// Qwen3-MoE (Pre-RMSNorm, GQA + QK-RMSNorm, Sparse Top-K SwiGLU MoE + optional shared
    /// expert and configurable dense/MoE schedule).
    Qwen3Moe,
    /// Mixtral (Pre-RMSNorm, GQA + optional sliding window, Sparse Top-K SwiGLU MoE).
    Mixtral,
    /// GLM-4 / ChatGLM (Pre-RMSNorm, GQA with QKV bias, partial RoPE, SwiGLU).
    Glm4,
    /// Gemma 2 (`RmsNormPlusOne`, Pre+Post norms, GeGLU, alternating sliding/global attention,
    /// `sqrt(D)` embed scale, attention & final logit softcapping).
    Gemma2,
    /// Gemma 3 text backbone (Gemma 2 + QK-norm + nested `text_config` support).
    Gemma3,
    /// Gemma 4 text backbone (Gemma 3 + heterogeneous sliding/global RoPE and softcap).
    Gemma4,
}

impl DecoderFamily {
    /// Parses a Hugging Face `model_type` string into a [`DecoderFamily`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] for unsupported `model_type` values.
    pub fn from_model_type(model_type: &str) -> Result<Self> {
        match model_type.trim().to_ascii_lowercase().as_str() {
            "llama" | "llama4" | "llama4_text" | "smollm" | "smollm3" => Ok(Self::Llama),
            "mistral" | "mistral3" | "pixtral" => Ok(Self::Mistral),
            "qwen2" | "qwen2_vl" | "qwen2_vl_text" | "qwen2_5_vl" | "qwen2_5_vl_text" => {
                Ok(Self::Qwen2)
            }
            "qwen3" | "qwen3_vl" | "qwen3_vl_text" => Ok(Self::Qwen3),
            "qwen3_moe" | "qwen2_moe" | "qwen3_vl_moe" | "qwen3_vl_moe_text" => Ok(Self::Qwen3Moe),
            "mixtral" => Ok(Self::Mixtral),
            "glm4" | "glm" | "chatglm" => Ok(Self::Glm4),
            "gemma" | "gemma2" | "paligemma" => Ok(Self::Gemma2),
            "gemma3" | "gemma3_text" => Ok(Self::Gemma3),
            "gemma4" | "gemma4_text" => Ok(Self::Gemma4),
            other => Err(ModelKitError::InvalidConfig(format!(
                "unsupported decoder model_type `{other}` (supported: llama, mistral, qwen2, \
                 qwen3, qwen3_moe, mixtral, glm4, chatglm, gemma2, gemma3, gemma4, qwen2_5_vl, \
                 qwen3_vl, pixtral)"
            ))),
        }
    }
}

/// Static-dispatch normalization primitive for decoder blocks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormSpec {
    /// Standard RMSNorm: `weight * x / sqrt(mean(x^2) + eps)`.
    RmsNorm {
        /// Numerical stability epsilon (`> 0`).
        eps: f32,
    },
    /// Unit-offset RMSNorm (Gemma 2 / 3 / 4): `(1.0 + weight) * x / sqrt(mean(x^2) + eps)`.
    RmsNormPlusOne {
        /// Numerical stability epsilon (`> 0`).
        eps: f32,
    },
}

impl NormSpec {
    /// Numerical stability epsilon.
    #[must_use]
    pub const fn eps(self) -> f32 {
        match self {
            Self::RmsNorm { eps } | Self::RmsNormPlusOne { eps } => eps,
        }
    }

    /// Returns `true` when checkpoint weights are zero-centered (`1.0 + weight`).
    #[must_use]
    pub const fn is_plus_one(self) -> bool {
        matches!(self, Self::RmsNormPlusOne { .. })
    }
}

/// Static-dispatch positional encoding specification for a decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PosEncodingSpec {
    /// Rotary Position Embedding (`partial_rotary_factor` in `(0.0, 1.0]`, e.g. `1.0` full RoPE or
    /// `0.5` for GLM-4 partial RoPE).
    Rope {
        /// Base RoPE frequency (`theta > 0`).
        theta: f32,
        /// Fraction of `head_dim` rotated (`1.0` for full RoPE, `0.5` for GLM-4).
        partial_rotary_factor: f32,
        /// `true` for interleaved `(2*i, 2*i+1)` pairs, `false` for NeoX half-split `(i, d/2+i)`.
        interleaved: bool,
    },
}

impl PosEncodingSpec {
    /// Number of rotary channel pairs (`rotary_dim / 2`) for `head_dim`.
    #[must_use]
    pub fn rotary_pairs(self, head_dim: usize) -> usize {
        match self {
            Self::Rope {
                partial_rotary_factor,
                ..
            } => {
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let rot_dim = ((head_dim as f32) * partial_rotary_factor).round() as usize;
                (rot_dim.min(head_dim) / 2).max(1)
            }
        }
    }
}

/// Static-dispatch token-mixing (attention) specification for one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenMixerSpec {
    /// Full causal Grouped-Query Attention (covers MHA when `num_kv_heads == num_heads`).
    Gqa {
        /// Number of query attention heads.
        num_heads: usize,
        /// Number of key/value attention heads.
        num_kv_heads: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Whether Q/K/V projections include bias vectors.
        qkv_bias: bool,
        /// Whether the output projection includes a bias vector.
        o_bias: bool,
        /// Whether per-head QK RMSNorm is applied before RoPE (Qwen3 / Gemma 3-4).
        qk_norm: bool,
        /// Attention dot-product scale (`1 / sqrt(head_dim)` or `1 /
        /// sqrt(query_pre_attn_scalar)`).
        attn_scale: f32,
        /// Optional Gemma 2 attention logit softcap (`softcap * tanh(score / softcap)`).
        attn_logit_softcap: Option<f32>,
    },
    /// Causal sliding-window Grouped-Query Attention backed by a fixed-size ring buffer.
    SlidingWindow {
        /// Number of query attention heads.
        num_heads: usize,
        /// Number of key/value attention heads.
        num_kv_heads: usize,
        /// Per-head dimension.
        head_dim: usize,
        /// Sliding window capacity in tokens (`>= 1`).
        window_size: usize,
        /// Whether Q/K/V projections include bias vectors.
        qkv_bias: bool,
        /// Whether the output projection includes a bias vector.
        o_bias: bool,
        /// Whether per-head QK RMSNorm is applied before RoPE.
        qk_norm: bool,
        /// Attention dot-product scale.
        attn_scale: f32,
        /// Optional Gemma 2 attention logit softcap.
        attn_logit_softcap: Option<f32>,
    },
}

impl TokenMixerSpec {
    /// Number of query heads.
    #[must_use]
    pub const fn num_heads(self) -> usize {
        match self {
            Self::Gqa { num_heads, .. } | Self::SlidingWindow { num_heads, .. } => num_heads,
        }
    }

    /// Number of KV heads.
    #[must_use]
    pub const fn num_kv_heads(self) -> usize {
        match self {
            Self::Gqa { num_kv_heads, .. } | Self::SlidingWindow { num_kv_heads, .. } => {
                num_kv_heads
            }
        }
    }

    /// Per-head dimension.
    #[must_use]
    pub const fn head_dim(self) -> usize {
        match self {
            Self::Gqa { head_dim, .. } | Self::SlidingWindow { head_dim, .. } => head_dim,
        }
    }

    /// Whether per-head QK RMSNorm is enabled.
    #[must_use]
    pub const fn qk_norm(self) -> bool {
        match self {
            Self::Gqa { qk_norm, .. } | Self::SlidingWindow { qk_norm, .. } => qk_norm,
        }
    }

    /// Attention dot-product scale factor.
    #[must_use]
    pub const fn attn_scale(self) -> f32 {
        match self {
            Self::Gqa { attn_scale, .. } | Self::SlidingWindow { attn_scale, .. } => attn_scale,
        }
    }

    /// Optional sliding window width (`None` for full causal attention).
    #[must_use]
    pub const fn window_size(self) -> Option<usize> {
        match self {
            Self::Gqa { .. } => None,
            Self::SlidingWindow { window_size, .. } => Some(window_size),
        }
    }

    /// Matching [`KvLayerLayout`] for [`crate::kv_cache::UnifiedKvCache`].
    #[must_use]
    pub const fn kv_layout(self) -> KvLayerLayout {
        match self {
            Self::Gqa { .. } => KvLayerLayout::Full,
            Self::SlidingWindow { window_size, .. } => KvLayerLayout::SlidingWindow { window_size },
        }
    }
}

/// MoE router probability normalization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeRouterSpec {
    /// Standard Softmax Top-K routing (Qwen3-MoE, Mixtral).
    Softmax {
        /// Whether to renormalize selected Top-K weights to sum to `1.0`.
        norm_topk_prob: bool,
    },
    /// DeepSeek-V3 style Sigmoid + optional correction bias Top-K routing.
    Sigmoid {
        /// Whether `e_score_correction_bias` is added for expert selection.
        has_bias: bool,
        /// Whether to renormalize selected weights.
        norm_topk_prob: bool,
        /// Output multiplier applied to normalized routing weights.
        route_scale: f32,
    },
}

/// Static-dispatch channel-mixing (FFN / MoE) specification for one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelMixerSpec {
    /// Dense gated SwiGLU FFN (`down(silu(gate(x)) * up(x))`).
    DenseSwiGlu {
        /// Intermediate width `I`.
        intermediate_size: usize,
    },
    /// Dense gated GeGLU FFN (`down(gelu_tanh(gate(x)) * up(x))`, Gemma 2/3/4).
    DenseGeGlu {
        /// Intermediate width `I`.
        intermediate_size: usize,
    },
    /// Sparse Top-K SwiGLU Mixture-of-Experts with optional always-active shared expert.
    SparseMoe {
        /// Total routed experts `E`.
        num_experts: usize,
        /// Active experts per token `K` (`1..=E`).
        top_k: usize,
        /// Per-expert intermediate width `I_e`.
        expert_intermediate_size: usize,
        /// Optional always-active shared expert intermediate width.
        shared_expert_intermediate_size: Option<usize>,
        /// Router scoring and normalization mode.
        router: MoeRouterSpec,
    },
}

/// Complete declarative blueprint for one decoder transformer layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerBlueprint {
    /// Zero-based layer index.
    pub layer_idx: usize,
    /// Normalization family (`RmsNorm` or `RmsNormPlusOne`).
    pub norm: NormSpec,
    /// Pre-norm vs. Pre+Post norm placement (Gemma 2/3/4 uses `PreAndPostNorm`).
    pub norm_placement: NormPlacement,
    /// Layer positional encoding (`RoPE` with layer-specific theta / partial factor).
    pub pos_encoding: PosEncodingSpec,
    /// Attention token mixer (`Gqa` or `SlidingWindow`).
    pub token_mixer: TokenMixerSpec,
    /// FFN / MoE channel mixer (`DenseSwiGlu`, `DenseGeGlu`, or `SparseMoe`).
    pub channel_mixer: ChannelMixerSpec,
}

/// Complete declarative CausalLM decoder architecture compiled from Hugging Face `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecoderBlueprint {
    /// Canonical model family.
    pub family: DecoderFamily,
    /// Raw Hugging Face `model_type`.
    pub model_type: String,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Hidden dimension `D`.
    pub hidden_size: usize,
    /// Maximum context length.
    pub max_position_embeddings: usize,
    /// Input token embedding multiplier (`1.0` for Llama/Qwen/Mistral/GLM; `sqrt(D)` for Gemma).
    pub embed_scale: f32,
    /// Final normalization applied before `lm_head`.
    pub final_norm: NormSpec,
    /// Whether `lm_head.weight` shares weights with `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// Optional final logit softcap (`beta * tanh(logits / beta)`, Gemma 2/3/4).
    pub final_logit_softcap: Option<f32>,
    /// Optional BOS token ID.
    pub bos_token_id: Option<u32>,
    /// EOS token IDs.
    pub eos_token_ids: Vec<u32>,
    /// Per-layer declarative specifications (`layers.len() == num_hidden_layers`).
    pub layers: Vec<LayerBlueprint>,
}

#[derive(Debug, Default, Deserialize)]
struct RawRopeSub {
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawRopeParams {
    #[serde(default)]
    sliding_attention: Option<RawRopeSub>,
    #[serde(default)]
    full_attention: Option<RawRopeSub>,
}

#[derive(Debug, Deserialize)]
struct RawDecoderConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    intermediate_size: Option<usize>,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    rope_local_base_freq: Option<f32>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    qkv_bias: Option<bool>,
    #[serde(default)]
    use_qk_norm: Option<bool>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    #[serde(default)]
    query_pre_attn_scalar: Option<f32>,
    #[serde(default)]
    attn_logit_softcapping: Option<f32>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    // MoE fields (Qwen3-MoE, Qwen2-MoE, Mixtral)
    #[serde(default)]
    num_experts: Option<usize>,
    #[serde(default)]
    num_local_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    moe_intermediate_size: Option<usize>,
    #[serde(default)]
    shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    decoder_sparse_step: Option<usize>,
    #[serde(default)]
    moe_layer_freq: Option<usize>,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    #[serde(default)]
    norm_topk_prob: Option<bool>,
    #[serde(default)]
    bos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    hidden_activation: Option<String>,
}

const fn default_rms_eps() -> f32 {
    1e-6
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

impl DecoderBlueprint {
    /// Reads and parses `<model_dir>/config.json`, or falls back to GGUF header metadata when
    /// `model_dir` is a GGUF checkpoint directory (or `.gguf` file) without `config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on I/O, size-limit, JSON, GGUF metadata, or
    /// schema validation errors.
    #[allow(clippy::disallowed_methods)]
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        if !path.is_file() && crate::hub::is_gguf_checkpoint_path(model_dir) {
            let src = crate::weight_loader::WeightSource::open_gguf(model_dir)?;
            let repo = src.as_gguf().ok_or_else(|| {
                ModelKitError::InvalidConfig("expected GGUF weight source".to_owned())
            })?;
            return super::gguf_spec::from_gguf_repo(repo);
        }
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

    /// Compiles a Hugging Face `config.json` string into a validated [`DecoderBlueprint`].
    ///
    /// Transparently unwraps nested `text_config` blocks (e.g. multimodal Gemma 3 / Gemma 4 /
    /// Llama 4 checkpoints).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on unsupported `model_type` or invalid geometry.
    pub fn from_hf_config_json(json: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(json)
            .map_err(|e| ModelKitError::InvalidConfig(format!("invalid config.json: {e}")))?;

        let raw: RawDecoderConfig = if let Some(text_cfg) = root.get("text_config") {
            let mut merged = text_cfg.clone();
            if let (Some(obj), Some(root_obj)) = (merged.as_object_mut(), root.as_object()) {
                for key in [
                    "model_type",
                    "tie_word_embeddings",
                    "bos_token_id",
                    "eos_token_id",
                ] {
                    if !obj.contains_key(key)
                        && let Some(val) = root_obj.get(key)
                    {
                        obj.insert(key.to_owned(), val.clone());
                    }
                }
            }
            serde_json::from_value(merged).map_err(|e| {
                ModelKitError::InvalidConfig(format!("invalid nested text_config: {e}"))
            })?
        } else {
            serde_json::from_value(root).map_err(|e| {
                ModelKitError::InvalidConfig(format!("invalid decoder config.json: {e}"))
            })?
        };

        let family = DecoderFamily::from_model_type(&raw.model_type)?;
        let num_kv_heads = raw.num_key_value_heads.unwrap_or(raw.num_attention_heads);
        let head_dim = raw.head_dim.unwrap_or_else(|| {
            raw.hidden_size
                .checked_div(raw.num_attention_heads)
                .unwrap_or(0)
        });

        let is_gemma = matches!(
            family,
            DecoderFamily::Gemma2 | DecoderFamily::Gemma3 | DecoderFamily::Gemma4
        );
        let norm = if is_gemma {
            NormSpec::RmsNormPlusOne {
                eps: raw.rms_norm_eps,
            }
        } else {
            NormSpec::RmsNorm {
                eps: raw.rms_norm_eps,
            }
        };
        let norm_placement = if is_gemma {
            NormPlacement::PreAndPostNorm
        } else {
            NormPlacement::PreNorm
        };

        #[allow(clippy::cast_precision_loss)]
        let embed_scale = if is_gemma {
            (raw.hidden_size as f32).sqrt()
        } else {
            1.0
        };

        let default_theta = match family {
            DecoderFamily::Qwen2 | DecoderFamily::Qwen3 | DecoderFamily::Qwen3Moe => 1_000_000.0,
            DecoderFamily::Llama => 500_000.0,
            DecoderFamily::Mistral | DecoderFamily::Mixtral | DecoderFamily::Gemma3 => 1_000_000.0,
            DecoderFamily::Glm4 | DecoderFamily::Gemma2 | DecoderFamily::Gemma4 => 10_000.0,
        };
        let base_theta = raw.rope_theta.unwrap_or(default_theta);
        let local_theta = raw.rope_local_base_freq.unwrap_or(10_000.0);
        let base_partial = raw.partial_rotary_factor.unwrap_or(match family {
            DecoderFamily::Glm4 => 0.5,
            _ => 1.0,
        });
        let interleaved_rope = matches!(family, DecoderFamily::Glm4);

        let qkv_bias = raw
            .attention_bias
            .or(raw.qkv_bias)
            .unwrap_or(matches!(family, DecoderFamily::Qwen2 | DecoderFamily::Glm4));
        let qk_norm = raw.use_qk_norm.unwrap_or(matches!(
            family,
            DecoderFamily::Qwen3
                | DecoderFamily::Qwen3Moe
                | DecoderFamily::Gemma3
                | DecoderFamily::Gemma4
        ));
        let tie_word_embeddings = raw.tie_word_embeddings.unwrap_or(is_gemma);

        #[allow(clippy::cast_precision_loss)]
        let attn_scale = if let Some(scalar) = raw.query_pre_attn_scalar {
            if !scalar.is_finite() || scalar <= 0.0 {
                return Err(ModelKitError::InvalidConfig(format!(
                    "query_pre_attn_scalar must be finite and > 0, got {scalar}"
                )));
            }
            1.0 / scalar.sqrt()
        } else if head_dim > 0 {
            1.0 / (head_dim as f32).sqrt()
        } else {
            0.0
        };

        let act_name = raw
            .hidden_activation
            .as_deref()
            .or(raw.hidden_act.as_deref())
            .map(str::to_ascii_lowercase);
        let use_geglu = match act_name.as_deref() {
            Some("gelu_pytorch_tanh" | "gelu" | "geglu" | "gelu_new") => true,
            Some("silu" | "swiglu") => false,
            _ => is_gemma,
        };

        let moe_experts = raw.num_experts.or(raw.num_local_experts);
        let moe_top_k = raw.num_experts_per_tok.unwrap_or(2);
        let moe_freq = raw.decoder_sparse_step.or(raw.moe_layer_freq).unwrap_or(1);
        let dense_inter = raw
            .intermediate_size
            .or(raw.moe_intermediate_size)
            .unwrap_or(0);
        let moe_inter = raw.moe_intermediate_size.unwrap_or(dense_inter);

        let mut layers = Vec::with_capacity(raw.num_hidden_layers);
        for idx in 0..raw.num_hidden_layers {
            // 1. Attention topology (Full vs SlidingWindow)
            let is_sliding = if let Some(kind) = raw.layer_types.get(idx) {
                kind == "sliding_attention"
            } else {
                match family {
                    DecoderFamily::Gemma2 => raw.sliding_window.is_some() && idx.is_multiple_of(2),
                    DecoderFamily::Gemma3 | DecoderFamily::Gemma4 => {
                        raw.sliding_window.is_some() && !(idx + 1).is_multiple_of(6)
                    }
                    DecoderFamily::Mistral | DecoderFamily::Mixtral => raw.sliding_window.is_some(),
                    _ => false,
                }
            };

            let (layer_theta, layer_partial) = if let Some(ref rp) = raw.rope_parameters {
                let sub = if is_sliding {
                    rp.sliding_attention.as_ref()
                } else {
                    rp.full_attention.as_ref()
                };
                (
                    sub.and_then(|s| s.rope_theta).unwrap_or(if is_sliding {
                        local_theta
                    } else {
                        base_theta
                    }),
                    sub.and_then(|s| s.partial_rotary_factor)
                        .unwrap_or(base_partial),
                )
            } else if is_sliding && is_gemma && raw.rope_local_base_freq.is_some() {
                (local_theta, base_partial)
            } else {
                (base_theta, base_partial)
            };

            let token_mixer = if is_sliding
                && let Some(window_size) = raw.sliding_window
                && window_size > 0
            {
                TokenMixerSpec::SlidingWindow {
                    num_heads: raw.num_attention_heads,
                    num_kv_heads,
                    head_dim,
                    window_size,
                    qkv_bias,
                    o_bias: false,
                    qk_norm,
                    attn_scale,
                    attn_logit_softcap: raw.attn_logit_softcapping,
                }
            } else {
                TokenMixerSpec::Gqa {
                    num_heads: raw.num_attention_heads,
                    num_kv_heads,
                    head_dim,
                    qkv_bias,
                    o_bias: false,
                    qk_norm,
                    attn_scale,
                    attn_logit_softcap: raw.attn_logit_softcapping,
                }
            };

            // 2. Channel mixer (DenseSwiGlu, DenseGeGlu, or SparseMoe)
            let is_moe_layer = matches!(family, DecoderFamily::Qwen3Moe | DecoderFamily::Mixtral)
                || moe_experts.is_some_and(|e| e > 1);
            let layer_is_moe = is_moe_layer
                && moe_experts.is_some_and(|e| e > 1)
                && !raw.mlp_only_layers.contains(&idx)
                && moe_freq > 0
                && (idx + 1).is_multiple_of(moe_freq);

            let channel_mixer = if layer_is_moe && let Some(num_experts) = moe_experts {
                ChannelMixerSpec::SparseMoe {
                    num_experts,
                    top_k: moe_top_k,
                    expert_intermediate_size: moe_inter,
                    shared_expert_intermediate_size: raw
                        .shared_expert_intermediate_size
                        .filter(|&v| v > 0),
                    router: MoeRouterSpec::Softmax {
                        norm_topk_prob: raw.norm_topk_prob.unwrap_or(true),
                    },
                }
            } else if use_geglu {
                ChannelMixerSpec::DenseGeGlu {
                    intermediate_size: dense_inter,
                }
            } else {
                ChannelMixerSpec::DenseSwiGlu {
                    intermediate_size: dense_inter,
                }
            };

            layers.push(LayerBlueprint {
                layer_idx: idx,
                norm,
                norm_placement,
                pos_encoding: PosEncodingSpec::Rope {
                    theta: layer_theta,
                    partial_rotary_factor: layer_partial,
                    interleaved: interleaved_rope,
                },
                token_mixer,
                channel_mixer,
            });
        }

        let blueprint = Self {
            family,
            model_type: raw.model_type,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            max_position_embeddings: raw.max_position_embeddings,
            embed_scale,
            final_norm: norm,
            tie_word_embeddings,
            final_logit_softcap: raw.final_logit_softcapping.filter(|&v| v > 0.0),
            bos_token_id: parse_first_u32(raw.bos_token_id.as_ref()),
            eos_token_ids: parse_all_u32(raw.eos_token_id.as_ref()),
            layers,
        };
        blueprint.validate()?;
        Ok(blueprint)
    }

    /// Validates all architectural invariants across every layer.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid dimensions, GQA ratios, RoPE/norm
    /// constants, or MoE routing bounds.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.max_position_embeddings == 0
            || self.layers.is_empty()
        {
            return Err(ModelKitError::InvalidConfig(
                "decoder vocab_size, hidden_size, max_position_embeddings, and layers must be > 0"
                    .to_owned(),
            ));
        }
        if !self.final_norm.eps().is_finite() || self.final_norm.eps() <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "final_norm eps must be finite and > 0, got {}",
                self.final_norm.eps()
            )));
        }
        if let Some(cap) = self.final_logit_softcap
            && (!cap.is_finite() || cap <= 0.0)
        {
            return Err(ModelKitError::InvalidConfig(format!(
                "final_logit_softcap must be finite and > 0, got {cap}"
            )));
        }
        let first_kv_heads = self.layers[0].token_mixer.num_kv_heads();
        let first_head_dim = self.layers[0].token_mixer.head_dim();
        for layer in &self.layers {
            let nh = layer.token_mixer.num_heads();
            let nkv = layer.token_mixer.num_kv_heads();
            let hd = layer.token_mixer.head_dim();
            if nh == 0 || nkv == 0 || hd == 0 || !nh.is_multiple_of(nkv) {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {} invalid GQA geometry: num_heads={nh}, num_kv_heads={nkv}, \
                     head_dim={hd}",
                    layer.layer_idx
                )));
            }
            if hd > 128 || !hd.is_multiple_of(4) {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {} head_dim ({hd}) must be a multiple of 4 in 4..=128",
                    layer.layer_idx
                )));
            }
            if nkv != first_kv_heads || hd != first_head_dim {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {} KV geometry ({nkv}x{hd}) differs from layer 0 \
                     ({first_kv_heads}x{first_head_dim}); UnifiedKvCache requires uniform KV width",
                    layer.layer_idx
                )));
            }
            if let PosEncodingSpec::Rope {
                theta,
                partial_rotary_factor,
                ..
            } = layer.pos_encoding
                && (!theta.is_finite()
                    || theta <= 0.0
                    || !partial_rotary_factor.is_finite()
                    || partial_rotary_factor <= 0.0
                    || partial_rotary_factor > 1.0)
            {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {} invalid RoPE params: theta={theta}, partial={partial_rotary_factor}",
                    layer.layer_idx
                )));
            }
            match layer.channel_mixer {
                ChannelMixerSpec::DenseSwiGlu { intermediate_size }
                | ChannelMixerSpec::DenseGeGlu { intermediate_size } => {
                    if intermediate_size == 0 {
                        return Err(ModelKitError::InvalidConfig(format!(
                            "layer {} intermediate_size must be > 0",
                            layer.layer_idx
                        )));
                    }
                }
                ChannelMixerSpec::SparseMoe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    ..
                } => {
                    if num_experts == 0
                        || num_experts > 256
                        || top_k == 0
                        || top_k > 16
                        || top_k > num_experts
                        || expert_intermediate_size == 0
                    {
                        return Err(ModelKitError::InvalidConfig(format!(
                            "layer {} invalid SparseMoe spec: E={num_experts}, K={top_k}, \
                             I={expert_intermediate_size}",
                            layer.layer_idx
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Builds a matching [`KvCacheConfig`] for [`crate::kv_cache::UnifiedKvCache`] capped at
    /// `max_seq_len` using lossless [`KvDType::Bf16`].
    #[must_use]
    pub fn kv_cache_config(&self, max_seq_len: usize) -> KvCacheConfig {
        self.kv_cache_config_with_mode(max_seq_len, KvQuantMode::Bf16)
    }

    /// Builds a matching [`KvCacheConfig`] for [`crate::kv_cache::UnifiedKvCache`] capped at
    /// `max_seq_len` with the requested runtime [`KvQuantMode`].
    #[must_use]
    pub fn kv_cache_config_with_mode(
        &self,
        max_seq_len: usize,
        kv_mode: KvQuantMode,
    ) -> KvCacheConfig {
        let layer_layouts = self
            .layers
            .iter()
            .map(|l| l.token_mixer.kv_layout())
            .collect();
        let (num_kv_heads, head_dim) = self.layers.first().map_or((1, 64), |l| {
            (l.token_mixer.num_kv_heads(), l.token_mixer.head_dim())
        });
        KvCacheConfig {
            layer_layouts,
            num_kv_heads,
            head_dim,
            max_seq_len: max_seq_len.min(self.max_position_embeddings).max(1),
            max_batch: 1,
            dtype: kv_mode.to_kv_dtype(),
        }
    }

    /// Computes outlier-aware per-layer [`KvDType`] assignments for `kv_mode`.
    ///
    /// Deep real-weight models (`num_layers >= 8`, notably Qwen2 / Qwen2.5-VL / Qwen3 / Llama)
    /// exhibit 10×–100× larger K/V outlier norms in boundary layers (Layer 0, Layer 1, and the
    /// final layer), where 3-bit-mantissa `Fp8E4m3` or 4-bit `RotQ4` quantization introduces
    /// severe softmax logit drift across 28+ layers. Keeping those boundary layers in lossless
    /// `Bf16` preserves >85–90% of quantized layers (still ~1.8×–2.6× KV VRAM compression) while
    /// eliminating real-weight precision collapse.
    #[must_use]
    pub fn recommended_layer_kv_dtypes(
        &self,
        kv_mode: KvQuantMode,
    ) -> Vec<crate::kv_cache::KvDType> {
        use crate::kv_cache::KvDType;

        let n = self.layers.len();
        let target = kv_mode.to_kv_dtype();
        let mut dtypes = vec![target; n];
        if n < 8 {
            return dtypes;
        }
        let has_qk_norm = self.layers.iter().any(|l| l.token_mixer.qk_norm());
        match kv_mode {
            KvQuantMode::Bf16 => {}
            KvQuantMode::Int8 => {
                dtypes[0] = KvDType::Bf16;
                dtypes[n - 1] = KvDType::Bf16;
            }
            KvQuantMode::Fp8E4m3 => {
                dtypes[0] = KvDType::Bf16;
                dtypes[n - 1] = KvDType::Bf16;
                if !has_qk_norm && n >= 16 {
                    dtypes[1] = KvDType::Bf16;
                }
                if !has_qk_norm && n >= 24 {
                    dtypes[2] = KvDType::Bf16;
                }
            }
            KvQuantMode::RotQ4 => {
                dtypes[0] = KvDType::Bf16;
                dtypes[1] = KvDType::Bf16;
                dtypes[n - 1] = KvDType::Bf16;
                if n >= 20 {
                    dtypes[2] = KvDType::Bf16;
                    dtypes[n - 2] = KvDType::Bf16;
                }
            }
        }
        dtypes
    }

    /// Number of decoder layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if any layer uses [`ChannelMixerSpec::SparseMoe`].
    #[must_use]
    pub fn has_moe_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
    }
}
