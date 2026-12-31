//! Multi-format configuration for MLA + DeepSeekMoE language models (`clade:RFC-176`,
//! `clade:DES-604`).
//!
//! Parses both Hugging Face `config.json` (`deepseek_v2`, `deepseek_v3`, `moonlight`) and GGUF
//! `deepseek2.*` header metadata into a single validated [`MlaLmConfig`].
#![forbid(unsafe_code)]

use std::{fs, path::Path};

use serde::{Deserialize, Serialize};
use tensa_core::{DEFAULT_FP8_BLOCK_SIZE, GgufRepo, GgufValue};
use tensa_model_kit::{
    HybridDecoderConfig, HybridLayerKind, MoeLayerMetadata, StateCacheConfig, StateLayerLayout,
    WeightSource,
};
use tensa_ops::{
    MLA_MAX_KV_LORA_RANK, MLA_MAX_ROPE_DIM, MOE_ROUTER_MAX_EXPERTS, MOE_ROUTER_MAX_TOP_K,
};

use crate::error::{MlaLmError, Result};

/// Maximum `config.json` file size accepted at load boundary (16 MiB).
const MAX_CONFIG_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Router affinity activation / scoring function for DeepSeekMoE layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScoringFunc {
    /// Standard softmax over router logits (DeepSeek-V2-Lite, Moonlight-16B-A3B).
    #[default]
    Softmax,
    /// Auxiliary-loss-free sigmoid scoring with optional `e_score_correction_bias`
    /// (DeepSeek-V3 / R1).
    Sigmoid,
}

/// Complete architectural configuration for MLA + DeepSeekMoE decoder models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MlaLmConfig {
    /// Model architecture family tag (`deepseek_v2`, `deepseek_v3`, `moonlight`, `deepseek2`).
    pub model_type: String,
    /// Vocabulary size (`>= 1`).
    pub vocab_size: usize,
    /// Model hidden dimension (`>= 1`).
    pub hidden_size: usize,
    /// Total transformer decoder layers (`>= 1`).
    pub num_hidden_layers: usize,
    /// Number of attention heads (`>= 1`).
    pub num_attention_heads: usize,
    /// Compressed KV latent rank (`512` in DeepSeek-V2/V3/Moonlight, `<= 512`).
    pub kv_lora_rank: usize,
    /// Optional compressed query latent rank (`None` for DeepSeek-V2-Lite / Moonlight-16B-A3B;
    /// `Some(1536)` for DeepSeek-V3/R1).
    pub q_lora_rank: Option<usize>,
    /// Non-rotary per-head Q/K dimension (`128`).
    pub qk_nope_head_dim: usize,
    /// Rotary per-head Q/K dimension (`64`, even, `<= 128`).
    pub qk_rope_head_dim: usize,
    /// Per-head value dimension (`128`).
    pub v_head_dim: usize,
    /// Dense FFN intermediate width (used by layers `< first_k_dense_replace`).
    pub intermediate_size: usize,
    /// Per-expert MoE FFN intermediate width.
    pub moe_intermediate_size: usize,
    /// Number of routed experts per MoE layer (`64` or `256`; `0` for all-dense models).
    pub n_routed_experts: usize,
    /// Number of active routed experts selected per token (`6` or `8`).
    pub num_experts_per_tok: usize,
    /// Number of always-active shared experts (`1` or `2`, or `0` if absent).
    pub n_shared_experts: usize,
    /// Optional explicit shared-expert intermediate width override (defaults to
    /// `n_shared_experts * moe_intermediate_size`).
    pub shared_expert_intermediate_size: Option<usize>,
    /// Leading dense layers before MoE layers begin (`1` for DeepSeek-V2-Lite / Moonlight, `3`
    /// for DeepSeek-V3).
    pub first_k_dense_replace: usize,
    /// Stride between MoE layers for `layer_idx >= first_k_dense_replace` (`1` = every layer).
    pub moe_layer_freq: usize,
    /// Multiplier applied to routed expert weights (`1.0`, `2.446`, `2.5`, etc.).
    pub routed_scaling_factor: f32,
    /// MoE router scoring function (`Softmax` or `Sigmoid`).
    pub scoring_func: ScoringFunc,
    /// Normalize selected Top-K expert weights by their sum before scaling.
    pub norm_topk_prob: bool,
    /// Expert group count for group-limited routing (`1` disables grouping).
    pub n_group: usize,
    /// Number of selected expert groups (`1..=n_group`).
    pub topk_group: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Base RoPE frequency theta (`10_000.0` or `50_000.0`).
    pub rope_theta: f32,
    /// Optional YaRN attention temperature multiplier (`mscale`, default `1.0`).
    pub attention_mscale: f32,
    /// Maximum context length supported by the checkpoint.
    pub max_position_embeddings: usize,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// End-of-sequence stop token IDs.
    pub eos_token_ids: Vec<u32>,
    /// 2D Block-FP8 tile dimensions `[block_n, block_k]` (default `[128, 128]`).
    pub fp8_block_size: [usize; 2],
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosTokenSpec {
    Single(u32),
    Multiple(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct HfRopeScaling {
    #[serde(default)]
    factor: Option<f32>,
    #[serde(default)]
    mscale_all_dim: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct HfQuantConfig {
    #[serde(default)]
    weight_block_size: Option<[usize; 2]>,
}

#[derive(Debug, Deserialize)]
struct RawHfConfig {
    #[serde(default = "default_model_type")]
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    kv_lora_rank: usize,
    #[serde(default)]
    q_lora_rank: Option<usize>,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    intermediate_size: usize,
    #[serde(default)]
    moe_intermediate_size: usize,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    n_shared_experts: Option<usize>,
    #[serde(default)]
    first_k_dense_replace: usize,
    #[serde(default = "default_one")]
    moe_layer_freq: usize,
    #[serde(default = "default_routed_scaling")]
    routed_scaling_factor: f32,
    #[serde(default)]
    scoring_func: ScoringFunc,
    #[serde(default)]
    norm_topk_prob: bool,
    #[serde(default = "default_one")]
    n_group: usize,
    #[serde(default = "default_one")]
    topk_group: usize,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    eos_token_id: Option<EosTokenSpec>,
    #[serde(default)]
    rope_scaling: Option<HfRopeScaling>,
    #[serde(default)]
    quantization_config: Option<HfQuantConfig>,
}

fn default_model_type() -> String {
    "deepseek_v2".to_owned()
}
const fn default_one() -> usize {
    1
}
const fn default_routed_scaling() -> f32 {
    1.0
}
const fn default_rms_norm_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    10_000.0
}
const fn default_max_pos() -> usize {
    4096
}

fn compute_yarn_mscale(rope_scaling: Option<&HfRopeScaling>) -> f32 {
    let Some(rs) = rope_scaling else {
        return 1.0;
    };
    let factor = rs.factor.unwrap_or(1.0);
    let mscale_all_dim = rs.mscale_all_dim.unwrap_or(0.0);
    if factor <= 1.0 || mscale_all_dim <= 0.0 || !factor.is_finite() || !mscale_all_dim.is_finite()
    {
        return 1.0;
    }
    0.1 * mscale_all_dim * factor.ln() + 1.0
}

// Synchronous bounded file read during one-time model startup config loading.
#[allow(clippy::disallowed_methods)]
fn read_bounded_bytes(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = fs::metadata(path)?;
    if meta.len() > max_bytes {
        return Err(MlaLmError::InvalidConfig(format!(
            "config file {} exceeds maximum size ({} > {max_bytes} bytes)",
            path.display(),
            meta.len()
        )));
    }
    Ok(fs::read(path)?)
}

fn gguf_get_bool(repo: &GgufRepo, key: &str) -> Option<bool> {
    match repo.metadata().get(key) {
        Some(GgufValue::Bool(v)) => Some(*v),
        Some(v) => v.as_u64().map(|n| n != 0),
        None => None,
    }
}

fn gguf_require_usize(repo: &GgufRepo, key: &str) -> Result<usize> {
    let val = repo.get_u64(key).ok_or_else(|| {
        MlaLmError::InvalidConfig(format!("missing required GGUF metadata key `{key}`"))
    })?;
    usize::try_from(val).map_err(|_| {
        MlaLmError::InvalidConfig(format!("GGUF metadata `{key}` value {val} overflows usize"))
    })
}

fn gguf_opt_usize(repo: &GgufRepo, key: &str) -> Result<Option<usize>> {
    match repo.get_u64(key) {
        Some(val) => usize::try_from(val).map(Some).map_err(|_| {
            MlaLmError::InvalidConfig(format!("GGUF metadata `{key}` value {val} overflows usize"))
        }),
        None => Ok(None),
    }
}

impl MlaLmConfig {
    /// Loads and validates a Hugging Face `config.json` from `dir` (or directly from a `.json`
    /// file path).
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError`] on I/O, JSON parse, or architectural validation failure.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg_path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("config.json")
        };
        let bytes = read_bounded_bytes(&cfg_path, MAX_CONFIG_JSON_BYTES)?;
        let raw: RawHfConfig = serde_json::from_slice(&bytes)?;
        let q_lora_rank = raw.q_lora_rank.filter(|&r| r > 0);
        let eos_token_ids = match raw.eos_token_id {
            Some(EosTokenSpec::Single(id)) => vec![id],
            Some(EosTokenSpec::Multiple(ids)) => ids,
            None => Vec::new(),
        };
        let fp8_block_size = raw
            .quantization_config
            .as_ref()
            .and_then(|q| q.weight_block_size)
            .unwrap_or([
                DEFAULT_FP8_BLOCK_SIZE as usize,
                DEFAULT_FP8_BLOCK_SIZE as usize,
            ]);
        let attention_mscale = compute_yarn_mscale(raw.rope_scaling.as_ref());

        let cfg = Self {
            model_type: raw.model_type,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            kv_lora_rank: raw.kv_lora_rank,
            q_lora_rank,
            qk_nope_head_dim: raw.qk_nope_head_dim,
            qk_rope_head_dim: raw.qk_rope_head_dim,
            v_head_dim: raw.v_head_dim,
            intermediate_size: raw.intermediate_size,
            moe_intermediate_size: raw.moe_intermediate_size,
            n_routed_experts: raw.n_routed_experts.unwrap_or(0),
            num_experts_per_tok: raw.num_experts_per_tok.unwrap_or(0),
            n_shared_experts: raw.n_shared_experts.unwrap_or(0),
            shared_expert_intermediate_size: None,
            first_k_dense_replace: raw.first_k_dense_replace,
            moe_layer_freq: raw.moe_layer_freq,
            routed_scaling_factor: raw.routed_scaling_factor,
            scoring_func: raw.scoring_func,
            norm_topk_prob: raw.norm_topk_prob,
            n_group: raw.n_group.max(1),
            topk_group: raw.topk_group.max(1),
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            attention_mscale,
            max_position_embeddings: raw.max_position_embeddings,
            tie_word_embeddings: raw.tie_word_embeddings,
            eos_token_ids,
            fp8_block_size,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parses and validates [`MlaLmConfig`] from GGUF `deepseek2.*` header metadata.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError::InvalidConfig`] on missing metadata, unsupported architecture, or
    /// invalid dimensions.
    pub fn from_gguf(repo: &GgufRepo) -> Result<Self> {
        let arch = repo.architecture().unwrap_or("deepseek2");
        if arch != "deepseek2" && arch != "deepseek_v2" && arch != "deepseek_v3" {
            return Err(MlaLmError::InvalidConfig(format!(
                "unsupported GGUF architecture `{arch}` (expected `deepseek2`)"
            )));
        }
        let pfx = arch;

        let hidden_size = gguf_require_usize(repo, &format!("{pfx}.embedding_length"))?;
        let num_hidden_layers = gguf_require_usize(repo, &format!("{pfx}.block_count"))?;
        let num_attention_heads = gguf_require_usize(repo, &format!("{pfx}.attention.head_count"))?;
        let kv_lora_rank = gguf_require_usize(repo, &format!("{pfx}.attention.kv_lora_rank"))?;
        let q_lora_rank =
            gguf_opt_usize(repo, &format!("{pfx}.attention.q_lora_rank"))?.filter(|&r| r > 0);

        let qk_rope_head_dim = gguf_require_usize(repo, &format!("{pfx}.rope.dimension_count"))?;
        let qk_nope_head_dim = if let Some(nope) =
            gguf_opt_usize(repo, &format!("{pfx}.attention.key_length_nope"))?
        {
            nope
        } else {
            let key_len = gguf_require_usize(repo, &format!("{pfx}.attention.key_length"))?;
            key_len.checked_sub(qk_rope_head_dim).ok_or_else(|| {
                MlaLmError::InvalidConfig(format!(
                    "{pfx}.attention.key_length ({key_len}) must exceed \
                     {pfx}.rope.dimension_count ({qk_rope_head_dim})"
                ))
            })?
        };
        let v_head_dim = gguf_require_usize(repo, &format!("{pfx}.attention.value_length"))?;

        let vocab_size = if let Some(v) = gguf_opt_usize(repo, &format!("{pfx}.vocab_size"))? {
            v
        } else if let Some(tokens) = repo
            .metadata()
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
        {
            tokens.len()
        } else if let Some(info) = repo.meta("token_embd.weight") {
            let shape = info.row_major_shape();
            *shape.first().ok_or_else(|| {
                MlaLmError::InvalidConfig("token_embd.weight has empty shape".to_owned())
            })?
        } else {
            return Err(MlaLmError::InvalidConfig(
                "cannot determine vocab_size from GGUF metadata or token_embd.weight".to_owned(),
            ));
        };

        let intermediate_size = gguf_require_usize(repo, &format!("{pfx}.feed_forward_length"))?;
        let n_routed_experts = gguf_opt_usize(repo, &format!("{pfx}.expert_count"))?.unwrap_or(0);
        let num_experts_per_tok =
            gguf_opt_usize(repo, &format!("{pfx}.expert_used_count"))?.unwrap_or(0);
        let moe_intermediate_size =
            gguf_opt_usize(repo, &format!("{pfx}.expert_feed_forward_length"))?
                .unwrap_or(intermediate_size);
        let n_shared_experts =
            gguf_opt_usize(repo, &format!("{pfx}.expert_shared_count"))?.unwrap_or(0);
        let shared_expert_intermediate_size =
            gguf_opt_usize(repo, &format!("{pfx}.expert_shared_feed_forward_length"))?;
        let first_k_dense_replace =
            gguf_opt_usize(repo, &format!("{pfx}.leading_dense_block_count"))?.unwrap_or(0);
        let moe_layer_freq = gguf_opt_usize(repo, &format!("{pfx}.moe_layer_freq"))?.unwrap_or(1);

        let routed_scaling_factor = repo
            .get_f32(&format!("{pfx}.expert_weights_scale"))
            .unwrap_or(1.0);
        let norm_topk_prob =
            gguf_get_bool(repo, &format!("{pfx}.expert_weights_norm")).unwrap_or(false);
        let scoring_func = match repo.get_u32(&format!("{pfx}.expert_gating_func")) {
            Some(2) => ScoringFunc::Sigmoid,
            Some(1) | None => ScoringFunc::Softmax,
            Some(other) => {
                return Err(MlaLmError::InvalidConfig(format!(
                    "unsupported {pfx}.expert_gating_func={other} (expected 1=softmax or \
                     2=sigmoid)"
                )));
            }
        };
        let n_group = gguf_opt_usize(repo, &format!("{pfx}.expert_group_count"))?
            .unwrap_or(1)
            .max(1);
        let topk_group = gguf_opt_usize(repo, &format!("{pfx}.expert_group_used_count"))?
            .unwrap_or(1)
            .max(1);
        let rms_norm_eps = repo
            .get_f32(&format!("{pfx}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let rope_theta = repo
            .get_f32(&format!("{pfx}.rope.freq_base"))
            .unwrap_or(10_000.0);
        let max_position_embeddings =
            gguf_opt_usize(repo, &format!("{pfx}.context_length"))?.unwrap_or(4096);
        let tie_word_embeddings = !repo.contains("output.weight");
        let eos_token_ids = repo
            .get_u32("tokenizer.ggml.eos_token_id")
            .map_or_else(Vec::new, |id| vec![id]);

        let cfg = Self {
            model_type: arch.to_owned(),
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            kv_lora_rank,
            q_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            intermediate_size,
            moe_intermediate_size,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            shared_expert_intermediate_size,
            first_k_dense_replace,
            moe_layer_freq,
            routed_scaling_factor,
            scoring_func,
            norm_topk_prob,
            n_group,
            topk_group,
            rms_norm_eps,
            rope_theta,
            attention_mscale: 1.0,
            max_position_embeddings,
            tie_word_embeddings,
            eos_token_ids,
            fp8_block_size: [
                DEFAULT_FP8_BLOCK_SIZE as usize,
                DEFAULT_FP8_BLOCK_SIZE as usize,
            ],
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Auto-detects GGUF vs Hugging Face SafeTensors checkpoint at `path` and loads its config.
    ///
    /// # Errors
    ///
    /// Propagates format detection, parsing, or validation errors.
    pub fn from_path(path: &Path) -> Result<Self> {
        let source = WeightSource::open_auto(path)?;
        match source {
            WeightSource::Gguf(ref repo) => Self::from_gguf(repo),
            WeightSource::Safetensors(_) => {
                let dir = if path.is_file() {
                    path.parent().unwrap_or(path)
                } else {
                    path
                };
                Self::from_dir(dir)
            }
            _ => Err(MlaLmError::Unsupported(
                "unrecognized WeightSource variant".to_owned(),
            )),
        }
    }

    /// Combined per-head Q/K dimension (`qk_nope_head_dim + qk_rope_head_dim`).
    #[must_use]
    pub const fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim.saturating_add(self.qk_rope_head_dim)
    }

    /// Effective shared-expert FFN intermediate width (`0` when no shared expert is configured).
    #[must_use]
    pub const fn effective_shared_intermediate_size(&self) -> usize {
        match self.shared_expert_intermediate_size {
            Some(v) => v,
            None => self
                .n_shared_experts
                .saturating_mul(self.moe_intermediate_size),
        }
    }

    /// Softmax attention scale (`mscale^2 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`).
    #[must_use]
    pub fn attention_scale(&self) -> f32 {
        let dqk = self.qk_head_dim() as f32;
        dqk.sqrt().recip() * self.attention_mscale * self.attention_mscale
    }

    /// Returns `true` if decoder layer `layer_idx` uses DeepSeekMoE FFN instead of dense SwiGLU.
    #[must_use]
    pub const fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts > 0
            && self.moe_layer_freq > 0
            && layer_idx >= self.first_k_dense_replace
            && layer_idx.is_multiple_of(self.moe_layer_freq)
    }

    /// Validates all architectural dimensions, MoE routing bounds, and checked arithmetic limits.
    ///
    /// # Errors
    ///
    /// Returns [`MlaLmError::InvalidConfig`] on any invalid parameter or arithmetic overflow.
    pub fn validate(&self) -> Result<()> {
        let req_nz = |name: &str, v: usize| -> Result<()> {
            if v == 0 {
                return Err(MlaLmError::InvalidConfig(format!("{name} must be > 0")));
            }
            Ok(())
        };
        req_nz("vocab_size", self.vocab_size)?;
        req_nz("hidden_size", self.hidden_size)?;
        req_nz("num_hidden_layers", self.num_hidden_layers)?;
        req_nz("num_attention_heads", self.num_attention_heads)?;
        req_nz("kv_lora_rank", self.kv_lora_rank)?;
        req_nz("qk_nope_head_dim", self.qk_nope_head_dim)?;
        req_nz("qk_rope_head_dim", self.qk_rope_head_dim)?;
        req_nz("v_head_dim", self.v_head_dim)?;
        req_nz("intermediate_size", self.intermediate_size)?;
        req_nz("moe_layer_freq", self.moe_layer_freq)?;
        req_nz("max_position_embeddings", self.max_position_embeddings)?;
        req_nz("fp8_block_size[0]", self.fp8_block_size[0])?;
        req_nz("fp8_block_size[1]", self.fp8_block_size[1])?;

        if self.kv_lora_rank > MLA_MAX_KV_LORA_RANK {
            return Err(MlaLmError::InvalidConfig(format!(
                "kv_lora_rank ({}) exceeds SharedMlaOps limit {MLA_MAX_KV_LORA_RANK}",
                self.kv_lora_rank
            )));
        }
        if !self.qk_rope_head_dim.is_multiple_of(2) || self.qk_rope_head_dim > MLA_MAX_ROPE_DIM {
            return Err(MlaLmError::InvalidConfig(format!(
                "qk_rope_head_dim ({}) must be even and <= {MLA_MAX_ROPE_DIM}",
                self.qk_rope_head_dim
            )));
        }
        if let Some(qr) = self.q_lora_rank
            && qr == 0
        {
            return Err(MlaLmError::InvalidConfig(
                "q_lora_rank must be > 0 when Some".to_owned(),
            ));
        }

        let qk_dim = self
            .qk_nope_head_dim
            .checked_add(self.qk_rope_head_dim)
            .ok_or_else(|| MlaLmError::InvalidConfig("qk_head_dim overflow".to_owned()))?;
        self.num_attention_heads
            .checked_mul(qk_dim)
            .ok_or_else(|| MlaLmError::InvalidConfig("num_heads * qk_head_dim overflow".into()))?;
        self.num_attention_heads
            .checked_mul(self.v_head_dim)
            .ok_or_else(|| MlaLmError::InvalidConfig("num_heads * v_head_dim overflow".into()))?;
        let kv_b_per_head = self
            .qk_nope_head_dim
            .checked_add(self.v_head_dim)
            .ok_or_else(|| MlaLmError::InvalidConfig("qk_nope + v_head_dim overflow".into()))?;
        self.num_attention_heads
            .checked_mul(kv_b_per_head)
            .and_then(|v| v.checked_mul(self.kv_lora_rank))
            .ok_or_else(|| MlaLmError::InvalidConfig("kv_b_proj element count overflow".into()))?;
        self.kv_lora_rank
            .checked_add(self.qk_rope_head_dim)
            .ok_or_else(|| MlaLmError::InvalidConfig("kv_lora_rank + rope_dim overflow".into()))?;

        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(MlaLmError::InvalidConfig(format!(
                "rms_norm_eps ({}) must be finite and > 0",
                self.rms_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(MlaLmError::InvalidConfig(format!(
                "rope_theta ({}) must be finite and > 0",
                self.rope_theta
            )));
        }
        if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
            return Err(MlaLmError::InvalidConfig(format!(
                "routed_scaling_factor ({}) must be finite and > 0",
                self.routed_scaling_factor
            )));
        }
        if !self.attention_mscale.is_finite() || self.attention_mscale <= 0.0 {
            return Err(MlaLmError::InvalidConfig(format!(
                "attention_mscale ({}) must be finite and > 0",
                self.attention_mscale
            )));
        }

        let has_moe = (0..self.num_hidden_layers).any(|i| self.is_moe_layer(i));
        if has_moe {
            req_nz("moe_intermediate_size", self.moe_intermediate_size)?;
            if self.n_routed_experts == 0 || self.n_routed_experts > MOE_ROUTER_MAX_EXPERTS {
                return Err(MlaLmError::InvalidConfig(format!(
                    "n_routed_experts ({}) must be in 1..={MOE_ROUTER_MAX_EXPERTS}",
                    self.n_routed_experts
                )));
            }
            if self.num_experts_per_tok == 0
                || self.num_experts_per_tok > MOE_ROUTER_MAX_TOP_K
                || self.num_experts_per_tok > self.n_routed_experts
            {
                return Err(MlaLmError::InvalidConfig(format!(
                    "num_experts_per_tok ({}) must be in 1..=min({MOE_ROUTER_MAX_TOP_K}, \
                     n_routed_experts={})",
                    self.num_experts_per_tok, self.n_routed_experts
                )));
            }
            if self.n_group == 0
                || self.n_group > 64
                || !self.n_routed_experts.is_multiple_of(self.n_group)
                || self.topk_group == 0
                || self.topk_group > self.n_group
            {
                return Err(MlaLmError::InvalidConfig(format!(
                    "invalid expert grouping: n_routed_experts={}, n_group={}, topk_group={}",
                    self.n_routed_experts, self.n_group, self.topk_group
                )));
            }
            if self.n_shared_experts > 0 && self.effective_shared_intermediate_size() == 0 {
                return Err(MlaLmError::InvalidConfig(
                    "shared_expert_intermediate_size must be > 0 when n_shared_experts > 0"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Builds a [`StateCacheConfig`] using [`StateLayerLayout::LatentMlaKv`] for every layer.
    #[must_use]
    pub fn to_state_cache_config(&self, max_seq_len: usize) -> StateCacheConfig {
        let layouts = vec![
            StateLayerLayout::LatentMlaKv {
                kv_lora_rank: self.kv_lora_rank,
                rope_dim: self.qk_rope_head_dim,
            };
            self.num_hidden_layers
        ];
        StateCacheConfig::new(layouts, max_seq_len)
    }

    /// Builds a [`HybridDecoderConfig`] with per-layer `LatentMlaKv` and optional
    /// [`MoeLayerMetadata`] plus EOS stop tokens.
    #[must_use]
    pub fn to_hybrid_decoder_config(&self, max_seq_len: usize) -> HybridDecoderConfig {
        let layers = (0..self.num_hidden_layers)
            .map(|layer_idx| {
                let moe = self.is_moe_layer(layer_idx).then_some(MoeLayerMetadata {
                    num_experts: self.n_routed_experts,
                    top_k: self.num_experts_per_tok,
                    num_shared_experts: self.n_shared_experts,
                    expert_intermediate_size: self.moe_intermediate_size,
                });
                HybridLayerKind::LatentMlaKv {
                    kv_lora_rank: self.kv_lora_rank,
                    rope_dim: self.qk_rope_head_dim,
                    moe,
                }
            })
            .collect();
        HybridDecoderConfig::new(layers, self.vocab_size, max_seq_len)
            .with_stop_tokens(self.eos_token_ids.clone())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn parses_deepseek_v2_lite_and_v3_hf_configs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let v2_json = r#"{
            "model_type": "deepseek_v2",
            "vocab_size": 102400,
            "hidden_size": 2048,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "kv_lora_rank": 512,
            "q_lora_rank": null,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "intermediate_size": 10944,
            "moe_intermediate_size": 1408,
            "n_routed_experts": 64,
            "num_experts_per_tok": 6,
            "n_shared_experts": 2,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "routed_scaling_factor": 1.0,
            "scoring_func": "softmax",
            "norm_topk_prob": false,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 163840,
            "tie_word_embeddings": false,
            "eos_token_id": 100001
        }"#;
        fs::write(dir.path().join("config.json"), v2_json).expect("write v2");
        let v2 = MlaLmConfig::from_dir(dir.path()).expect("parse v2");
        assert_eq!(v2.q_lora_rank, None);
        assert_eq!(v2.scoring_func, ScoringFunc::Softmax);
        assert!(!v2.is_moe_layer(0));
        assert!(v2.is_moe_layer(1));
        assert_eq!(v2.effective_shared_intermediate_size(), 2816);
        assert_eq!(v2.eos_token_ids, vec![100_001]);

        let cache_cfg = v2.to_state_cache_config(256);
        assert_eq!(cache_cfg.num_layers(), 27);
        assert_eq!(
            cache_cfg.layer_layouts[0],
            StateLayerLayout::LatentMlaKv {
                kv_lora_rank: 512,
                rope_dim: 64
            }
        );
        let dec_cfg = v2.to_hybrid_decoder_config(256);
        assert!(dec_cfg.validate().is_ok());
        assert!(dec_cfg.layers[0].moe().is_none());
        assert!(dec_cfg.layers[1].moe().is_some());

        let v3_json = r#"{
            "model_type": "deepseek_v3",
            "vocab_size": 129280,
            "hidden_size": 7168,
            "num_hidden_layers": 61,
            "num_attention_heads": 128,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "intermediate_size": 18432,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "n_shared_experts": 1,
            "first_k_dense_replace": 3,
            "moe_layer_freq": 1,
            "routed_scaling_factor": 2.5,
            "scoring_func": "sigmoid",
            "norm_topk_prob": true,
            "n_group": 8,
            "topk_group": 4,
            "eos_token_id": [1, 2],
            "quantization_config": { "weight_block_size": [128, 128] }
        }"#;
        fs::write(dir.path().join("config.json"), v3_json).expect("write v3");
        let v3 = MlaLmConfig::from_dir(dir.path()).expect("parse v3");
        assert_eq!(v3.q_lora_rank, Some(1536));
        assert_eq!(v3.scoring_func, ScoringFunc::Sigmoid);
        assert!(!v3.is_moe_layer(2));
        assert!(v3.is_moe_layer(3));
        assert_eq!(v3.eos_token_ids, vec![1, 2]);
        assert_eq!(v3.fp8_block_size, [128, 128]);

        // Validation guards
        let mut bad = v3.clone();
        bad.kv_lora_rank = MLA_MAX_KV_LORA_RANK + 1;
        assert!(bad.validate().is_err());

        let mut bad_rope = v3.clone();
        bad_rope.qk_rope_head_dim = 63;
        assert!(bad_rope.validate().is_err());

        let mut bad_group = v3;
        bad_group.n_group = 7;
        assert!(bad_group.validate().is_err());
    }
}
