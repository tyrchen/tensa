//! Generic Bidirectional Cross-Encoder / Listwise Candidate Reranker (`tensa-lm-train`).
//!
//! Implements a Qwen3-compatible Transformer encoder stack with **unmasked bidirectional
//! self-attention** (`sdpa_general(..., is_causal = false)`), candidate-slot marker pooling, and a
//! scalar linear scoring head:
//! - Listwise cross-entropy over `K` packed candidates (`gold_idx`)
//! - Optional teacher-score KL divergence (`teacher_scores`, temperature `T`)
//! - Optional residual base-score fusion (`base_scores * base_score_weight`)
//! - Optional Group-STE QAT (`fake_quantize_group_ste`, `4` or `8` bit `MlxAffine`)
//! - Pretrained backbone initialization with optional layer truncation (`num_layers`)
//! - Strict Safetensors export & round-trip reload (`model.safetensors` + `reranker_config.json`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_autograd::{
    FusedGroupQatSteFn, Variable, no_grad, rms_norm, rope_1d, sdpa_general, swiglu,
};
use tensa_core::{
    DType, DeviceKind,
    amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch},
};
use tensa_nn::{Embedding, Parameter};
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tokenizers::Tokenizer;

use crate::{
    asr_train::decode_safetensor_to_f32,
    checkpoint::write_atomic_dir_with,
    config::CausalLmConfig,
    error::{LmTrainError, Result},
};

const MAX_RERANKER_JSONL_BYTES: u64 = 128 * 1024 * 1024;
const CANDIDATE_MARKER_FALLBACK_ID: u32 = 1;

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_t(e: tensa_tensor::TensorError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_nn(e: tensa_nn::NnError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_opt(e: tensa_optim::OptimError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

/// Architecture & QAT configuration for [`BidirectionalRerankerModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerConfig {
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Hidden size `D`.
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate width.
    pub intermediate_size: usize,
    /// Number of bidirectional Transformer encoder layers.
    pub num_layers: usize,
    /// Query attention head count `H_q`.
    pub num_attention_heads: usize,
    /// Key/value attention head count `H_kv` (`H_q % H_kv == 0`).
    pub num_key_value_heads: usize,
    /// Per-head dimension `D_h` (even for 1D RoPE).
    pub head_dim: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// 1D RoPE base frequency.
    pub rope_theta: f64,
    /// Enable per-head Q/K RMSNorm (Qwen3 style).
    pub has_qk_norm: bool,
    /// Maximum packed sequence length in tokens.
    pub max_seq_len: usize,
    /// Optional Group-STE QAT bit width (`Some(4)` or `Some(8)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qat_bits: Option<u32>,
    /// Group-STE QAT group size (`32`, `64`, or `128`).
    #[serde(default = "default_qat_group_size")]
    pub qat_group_size: u32,
    /// Optional explicit token ID inserted before every candidate span as its pooling marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_marker_token_id: Option<u32>,
}

const fn default_qat_group_size() -> u32 {
    64
}

impl RerankerConfig {
    /// Derives a [`RerankerConfig`] from a HuggingFace [`CausalLmConfig`], optionally truncating
    /// to `num_layers` bidirectional layers and enabling Group-STE QAT.
    #[must_use]
    pub fn from_causal_lm_config(
        cfg: &CausalLmConfig,
        num_layers: Option<usize>,
        max_seq_len: usize,
        qat_bits: Option<u32>,
        qat_group_size: u32,
    ) -> Self {
        let layers = num_layers
            .filter(|&n| n > 0)
            .map_or(cfg.num_hidden_layers, |n| n.min(cfg.num_hidden_layers))
            .max(1);
        Self {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_layers: layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            has_qk_norm: cfg.has_qk_norm,
            max_seq_len: max_seq_len.max(16),
            qat_bits,
            qat_group_size,
            candidate_marker_token_id: cfg.bos_token_id,
        }
    }

    /// Validates all architectural and QAT invariants.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid dimensions or QAT settings.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
        {
            return Err(LmTrainError::Config(format!(
                "invalid RerankerConfig: vocab={}, hidden={}, inter={}, layers={}, hq={}, hkv={}, \
                 hd={}",
                self.vocab_size,
                self.hidden_size,
                self.intermediate_size,
                self.num_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim
            )));
        }
        if let Some(bits) = self.qat_bits {
            if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
                return Err(LmTrainError::Config(format!(
                    "unsupported reranker qat_bits={bits} (expected 2, 3, 4, 6, or 8)"
                )));
            }
            if !matches!(self.qat_group_size, 32 | 64 | 128) {
                return Err(LmTrainError::Config(format!(
                    "unsupported reranker qat_group_size={} (expected 32, 64, or 128)",
                    self.qat_group_size
                )));
            }
        }
        Ok(())
    }
}

/// Raw JSONL record for listwise candidate reranker training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerGroupRecord {
    /// Optional surrounding context preceding the query.
    #[serde(default)]
    pub context: String,
    /// Query / input prompt to score candidates against.
    #[serde(default)]
    pub query: String,
    /// Candidate strings to rank (`len >= 2`).
    pub candidates: Vec<String>,
    /// Index of the ground-truth best candidate (`0..candidates.len()`).
    pub gold_idx: usize,
    /// Optional upstream retrieval/model base scores (length == `candidates.len()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_scores: Option<Vec<f32>>,
    /// Optional teacher reranker logits for listwise KL distillation (length ==
    /// `candidates.len()`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub teacher_scores: Option<Vec<f32>>,
}

impl RerankerGroupRecord {
    /// Validates candidate count, `gold_idx` bounds, and optional score vector lengths.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on any schema violation.
    pub fn validate(&self) -> Result<()> {
        if self.candidates.len() < 2 {
            return Err(LmTrainError::InvalidInput(format!(
                "reranker record requires at least 2 candidates, got {}",
                self.candidates.len()
            )));
        }
        if self.gold_idx >= self.candidates.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "reranker gold_idx={} out of bounds for {} candidates",
                self.gold_idx,
                self.candidates.len()
            )));
        }
        if let Some(ref bs) = self.base_scores
            && (bs.len() != self.candidates.len() || bs.iter().any(|v| !v.is_finite()))
        {
            return Err(LmTrainError::InvalidInput(
                "reranker base_scores must match candidates length and be finite".to_owned(),
            ));
        }
        if let Some(ref ts) = self.teacher_scores
            && (ts.len() != self.candidates.len() || ts.iter().any(|v| !v.is_finite()))
        {
            return Err(LmTrainError::InvalidInput(
                "reranker teacher_scores must match candidates length and be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Tokenized packed bidirectional candidate group with exact candidate-slot marker offsets.
#[derive(Debug, Clone)]
pub struct TokenizedRerankerGroup {
    /// Packed sequence token IDs `[S]`.
    pub token_ids: Vec<u32>,
    /// Exact token position (`0..S`) of each candidate's marker slot `[K]`.
    pub slot_positions: Vec<usize>,
    /// Ground-truth candidate index (`0..K`).
    pub gold_idx: usize,
    /// Optional base scores `[K]`.
    pub base_scores: Option<Vec<f32>>,
    /// Optional teacher logits `[K]`.
    pub teacher_scores: Option<Vec<f32>>,
}

/// Loads raw [`RerankerGroupRecord`] rows from a JSONL file.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on oversized, empty, or malformed JSONL.
#[allow(clippy::disallowed_methods)]
pub fn load_reranker_records_jsonl(path: &Path) -> Result<Vec<RerankerGroupRecord>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() > MAX_RERANKER_JSONL_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "reranker JSONL `{}` exceeds {MAX_RERANKER_JSONL_BYTES} bytes",
            path.display()
        )));
    }
    let raw = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: RerankerGroupRecord = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "invalid reranker JSONL at `{}` line {}: {e}",
                path.display(),
                idx + 1
            ))
        })?;
        rec.validate().map_err(|e| {
            LmTrainError::InvalidInput(format!(
                "invalid reranker record at `{}` line {}: {e}",
                path.display(),
                idx + 1
            ))
        })?;
        rows.push(rec);
    }
    if rows.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "reranker JSONL `{}` contains 0 rows",
            path.display()
        )));
    }
    Ok(rows)
}

fn encode_piece(text: &str, tokenizer: Option<&Tokenizer>, vocab_size: usize) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let v = vocab_size.max(2) as u32;
    if let Some(tok) = tokenizer
        && let Ok(enc) = tok.encode(text, false)
    {
        return enc.get_ids().iter().map(|&id| id % v).collect();
    }
    text.bytes().map(|b| (u32::from(b) % (v - 1)) + 1).collect()
}

/// Packs a [`RerankerGroupRecord`] into a single bidirectional sequence with explicit
/// candidate-slot marker positions, respecting `max_seq_len` while guaranteeing every candidate
/// receives an in-bounds marker slot.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if `rec` is invalid or `max_seq_len < candidates.len()`.
pub fn tokenize_reranker_group(
    rec: &RerankerGroupRecord,
    tokenizer: Option<&Tokenizer>,
    vocab_size: usize,
    max_seq_len: usize,
    marker_token_id: Option<u32>,
) -> Result<TokenizedRerankerGroup> {
    rec.validate()?;
    let k = rec.candidates.len();
    if max_seq_len < k {
        return Err(LmTrainError::InvalidInput(format!(
            "max_seq_len ({max_seq_len}) must be >= number of candidates ({k})"
        )));
    }
    let marker = marker_token_id
        .unwrap_or(CANDIDATE_MARKER_FALLBACK_ID)
        .min((vocab_size.max(2) - 1) as u32);

    let mut prefix = Vec::new();
    if !rec.context.is_empty() {
        prefix.extend(encode_piece(&rec.context, tokenizer, vocab_size));
        prefix.push(marker);
    }
    if !rec.query.is_empty() {
        prefix.extend(encode_piece(&rec.query, tokenizer, vocab_size));
    }
    let cand_toks: Vec<Vec<u32>> = rec
        .candidates
        .iter()
        .map(|c| encode_piece(c, tokenizer, vocab_size))
        .collect();

    // Reserve at least 1 marker token per candidate; budget remaining tokens across prefix and
    // candidates cleanly.
    let reserve_for_cands = k.saturating_mul(2).min(max_seq_len);
    let max_prefix = max_seq_len.saturating_sub(reserve_for_cands);
    if prefix.len() > max_prefix {
        prefix.truncate(max_prefix);
    }

    let mut token_ids = prefix;
    let remaining_total = max_seq_len.saturating_sub(token_ids.len());
    let per_cand_budget = (remaining_total / k).max(1);
    let mut slot_positions = Vec::with_capacity(k);

    for (idx, c_ids) in cand_toks.iter().enumerate() {
        let remaining_cands = k - idx;
        let avail = max_seq_len.saturating_sub(token_ids.len());
        if avail < remaining_cands {
            // Should not occur because max_seq_len >= k, but guard defensively.
            slot_positions.push(token_ids.len().saturating_sub(1));
            continue;
        }
        let slot_pos = token_ids.len();
        slot_positions.push(slot_pos);
        token_ids.push(marker);
        let max_body =
            (per_cand_budget.saturating_sub(1)).min(avail.saturating_sub(remaining_cands));
        let take = c_ids.len().min(max_body);
        token_ids.extend_from_slice(&c_ids[..take]);
    }

    Ok(TokenizedRerankerGroup {
        token_ids,
        slot_positions,
        gold_idx: rec.gold_idx,
        base_scores: rec.base_scores.clone(),
        teacher_scores: rec.teacher_scores.clone(),
    })
}

/// Loads and tokenizes a reranker JSONL dataset.
///
/// # Errors
/// Propagates file or validation errors.
pub fn load_reranker_jsonl(
    path: &Path,
    tokenizer: Option<&Tokenizer>,
    cfg: &RerankerConfig,
) -> Result<Vec<TokenizedRerankerGroup>> {
    let recs = load_reranker_records_jsonl(path)?;
    recs.iter()
        .map(|r| {
            tokenize_reranker_group(
                r,
                tokenizer,
                cfg.vocab_size,
                cfg.max_seq_len,
                cfg.candidate_marker_token_id,
            )
        })
        .collect()
}

/// Loads and tokenizes a reranker JSONL dataset using `model_dir/tokenizer.json` when present.
///
/// # Errors
/// Propagates file or validation errors.
#[allow(clippy::disallowed_methods)]
pub fn load_reranker_jsonl_with_model_dir(
    path: &Path,
    model_dir: Option<&Path>,
    cfg: &RerankerConfig,
) -> Result<Vec<TokenizedRerankerGroup>> {
    let tokenizer = model_dir.and_then(|d| {
        let p = d.join("tokenizer.json");
        p.is_file().then(|| Tokenizer::from_file(&p).ok()).flatten()
    });
    load_reranker_jsonl(path, tokenizer.as_ref(), cfg)
}

#[derive(Debug)]
struct BidirectionalEncoderBlock<B: PrimBackend> {
    input_layernorm: Parameter<B>,
    q_proj: Parameter<B>,
    k_proj: Parameter<B>,
    v_proj: Parameter<B>,
    o_proj: Parameter<B>,
    q_norm: Option<Parameter<B>>,
    k_norm: Option<Parameter<B>>,
    post_attention_layernorm: Parameter<B>,
    gate_proj: Parameter<B>,
    up_proj: Parameter<B>,
    down_proj: Parameter<B>,
}

/// Generic Bidirectional Cross-Encoder Listwise Reranker built on Qwen3-compatible Transformer
/// blocks with batched unmasked bidirectional SDPA, BF16 autocast on GPU, cached QAT/RoPE state,
/// single-op candidate-slot marker pooling, and a scalar FP32 linear head.
#[derive(Debug)]
pub struct BidirectionalRerankerModel<B: PrimBackend + TrainBackend> {
    cfg: RerankerConfig,
    embed_tokens: Embedding<B>,
    layers: Vec<BidirectionalEncoderBlock<B>>,
    final_norm: Parameter<B>,
    score_head_w: Parameter<B>,
    score_head_b: Parameter<B>,
    qat_ops: Option<Arc<SharedQatOps<B>>>,
    qat_active: AtomicBool,
    rope_cos_f32: Tensor<B>,
    rope_sin_f32: Tensor<B>,
    rope_cos_bf16: Option<Tensor<B>>,
    rope_sin_bf16: Option<Tensor<B>>,
}

impl<B: PrimBackend + TrainBackend> BidirectionalRerankerModel<B> {
    /// Constructs a freshly initialized [`BidirectionalRerankerModel`].
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid config or allocation errors.
    pub fn new(dev: &Device<B>, cfg: RerankerConfig) -> Result<Self> {
        cfg.validate()?;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let embed_tokens = Embedding::new(dev, cfg.vocab_size, d).map_err(map_nn)?;
        let mk_linear = |out_d: usize, in_d: usize| -> Result<Parameter<B>> {
            let scale = (1.0 / (in_d.max(1) as f32)).sqrt() * 0.5;
            let t = Tensor::randn(dev, [out_d, in_d])
                .map_err(map_t)?
                .mul_scalar(scale)
                .map_err(map_t)?;
            Ok(Parameter::new(t))
        };
        let mk_ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::new(
                Tensor::ones(dev, [n], DType::F32).map_err(map_t)?,
            ))
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(BidirectionalEncoderBlock {
                input_layernorm: mk_ones(d)?,
                q_proj: mk_linear(q_dim, d)?,
                k_proj: mk_linear(kv_dim, d)?,
                v_proj: mk_linear(kv_dim, d)?,
                o_proj: mk_linear(d, q_dim)?,
                q_norm: cfg.has_qk_norm.then(|| mk_ones(cfg.head_dim)).transpose()?,
                k_norm: cfg.has_qk_norm.then(|| mk_ones(cfg.head_dim)).transpose()?,
                post_attention_layernorm: mk_ones(d)?,
                gate_proj: mk_linear(inter, d)?,
                up_proj: mk_linear(inter, d)?,
                down_proj: mk_linear(d, inter)?,
            });
        }

        let final_norm = mk_ones(d)?;
        let score_head_w = mk_linear(1, d)?;
        let score_head_b = Parameter::new(Tensor::zeros(dev, [1], DType::F32).map_err(map_t)?);
        let qat_ops = if cfg.qat_bits.is_some() {
            Some(Arc::new(dev.backend().load_qat_ops()?))
        } else {
            None
        };
        let (rope_cos_f32, rope_sin_f32) =
            build_rope_cos_sin(dev, cfg.max_seq_len.max(16), cfg.head_dim, cfg.rope_theta)?;
        let use_bf16 = dev.backend().caps().kind != DeviceKind::Cpu;
        let (rope_cos_bf16, rope_sin_bf16) = if use_bf16 {
            (
                Some(rope_cos_f32.to_dtype(DType::BF16).map_err(map_t)?),
                Some(rope_sin_f32.to_dtype(DType::BF16).map_err(map_t)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            final_norm,
            score_head_w,
            score_head_b,
            qat_ops,
            qat_active: AtomicBool::new(true),
            rope_cos_f32,
            rope_sin_f32,
            rope_cos_bf16,
            rope_sin_bf16,
        })
    }

    /// Returns the model's [`RerankerConfig`].
    #[must_use]
    pub const fn config(&self) -> &RerankerConfig {
        &self.cfg
    }

    /// Toggles whether Group-STE QAT fake-quantization is active during forward/backward passes.
    pub fn set_qat_active(&self, active: bool) {
        self.qat_active.store(active, Ordering::Relaxed);
    }

    fn apply_linear(&self, x: &Variable<B>, w: &Parameter<B>) -> Result<Variable<B>> {
        let w_var = if self.qat_active.load(Ordering::Relaxed)
            && let (Some(bits), Some(qat_ops)) = (self.cfg.qat_bits, self.qat_ops.as_ref())
        {
            FusedGroupQatSteFn::apply(
                Arc::clone(qat_ops),
                &w.var(),
                bits,
                self.cfg.qat_group_size,
                QatScheme::MlxAffine,
                true,
            )
            .map_err(map_ag)?
        } else {
            w.var()
        };
        x.linear(&w_var, None).map_err(map_ag)
    }

    fn rope_slice(
        &self,
        dev: &Device<B>,
        seq_len: usize,
        use_bf16: bool,
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        let cached_len = self.rope_cos_f32.dims()[2];
        if seq_len <= cached_len {
            if use_bf16 && let (Some(cb), Some(sb)) = (&self.rope_cos_bf16, &self.rope_sin_bf16) {
                return Ok((
                    cb.narrow(2, 0, seq_len).map_err(map_t)?,
                    sb.narrow(2, 0, seq_len).map_err(map_t)?,
                ));
            }
            return Ok((
                self.rope_cos_f32.narrow(2, 0, seq_len).map_err(map_t)?,
                self.rope_sin_f32.narrow(2, 0, seq_len).map_err(map_t)?,
            ));
        }
        let (c, s) = build_rope_cos_sin(dev, seq_len, self.cfg.head_dim, self.cfg.rope_theta)?;
        if use_bf16 {
            Ok((
                c.to_dtype(DType::BF16).map_err(map_t)?,
                s.to_dtype(DType::BF16).map_err(map_t)?,
            ))
        } else {
            Ok((c, s))
        }
    }

    /// Collects all named [`Parameter`]s using canonical HuggingFace/Qwen3 keys plus
    /// `score_head.*`.
    #[must_use]
    pub fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        out.insert(
            "model.embed_tokens.weight".to_owned(),
            self.embed_tokens.weight.clone(),
        );
        for (l, blk) in self.layers.iter().enumerate() {
            let pfx = format!("model.layers.{l}");
            out.insert(
                format!("{pfx}.input_layernorm.weight"),
                blk.input_layernorm.clone(),
            );
            out.insert(format!("{pfx}.self_attn.q_proj.weight"), blk.q_proj.clone());
            out.insert(format!("{pfx}.self_attn.k_proj.weight"), blk.k_proj.clone());
            out.insert(format!("{pfx}.self_attn.v_proj.weight"), blk.v_proj.clone());
            out.insert(format!("{pfx}.self_attn.o_proj.weight"), blk.o_proj.clone());
            if let Some(ref qn) = blk.q_norm {
                out.insert(format!("{pfx}.self_attn.q_norm.weight"), qn.clone());
            }
            if let Some(ref kn) = blk.k_norm {
                out.insert(format!("{pfx}.self_attn.k_norm.weight"), kn.clone());
            }
            out.insert(
                format!("{pfx}.post_attention_layernorm.weight"),
                blk.post_attention_layernorm.clone(),
            );
            out.insert(format!("{pfx}.mlp.gate_proj.weight"), blk.gate_proj.clone());
            out.insert(format!("{pfx}.mlp.up_proj.weight"), blk.up_proj.clone());
            out.insert(format!("{pfx}.mlp.down_proj.weight"), blk.down_proj.clone());
        }
        out.insert("model.norm.weight".to_owned(), self.final_norm.clone());
        out.insert("score_head.weight".to_owned(), self.score_head_w.clone());
        out.insert("score_head.bias".to_owned(), self.score_head_b.clone());
        out
    }

    /// Returns total scalar parameter count.
    #[must_use]
    pub fn total_parameters(&self) -> usize {
        self.named_parameters().values().map(Parameter::numel).sum()
    }

    /// Scores one packed bidirectional candidate group, returning `[K]` scalar FP32 candidate
    /// logits.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty sequence or out-of-bounds slot positions.
    pub fn forward_group(
        &self,
        group: &TokenizedRerankerGroup,
        base_score_weight: f32,
    ) -> Result<Variable<B>> {
        let k = group.slot_positions.len();
        self.forward_batch(&[group], base_score_weight)?
            .reshape([k])
            .map_err(map_ag)
    }

    /// Scores a batch of `B` packed bidirectional candidate groups in a single GPU forward pass,
    /// returning `[B, k_max]` FP32 candidate logits.
    ///
    /// Runs the transformer encoder stack in BF16 autocast on GPU backends (keeping master
    /// weights, RMSNorm, SDPA softmax, and the scalar scoring head in FP32), caches RoPE/QAT
    /// state across batches, and gathers all `[B * k_max]` candidate marker slots in a single
    /// `index_select` op with zero per-sample CPU readbacks.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty batch, empty sequences, or out-of-bounds
    /// candidate slot positions.
    pub fn forward_batch(
        &self,
        groups: &[&TokenizedRerankerGroup],
        base_score_weight: f32,
    ) -> Result<Variable<B>> {
        if groups.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "reranker forward_batch requires at least 1 group".to_owned(),
            ));
        }
        let b = groups.len();
        let mut s_max = 0_usize;
        let mut s_min = usize::MAX;
        let mut k_max = 0_usize;
        for g in groups {
            let s = g.token_ids.len();
            let k = g.slot_positions.len();
            if s == 0 || k < 2 {
                return Err(LmTrainError::InvalidInput(
                    "reranker group requires non-empty token_ids and >= 2 candidate slots"
                        .to_owned(),
                ));
            }
            for &pos in &g.slot_positions {
                if pos >= s {
                    return Err(LmTrainError::InvalidInput(format!(
                        "reranker slot_position {pos} >= seq_len {s}"
                    )));
                }
            }
            s_max = s_max.max(s);
            s_min = s_min.min(s);
            k_max = k_max.max(k);
        }

        let dev = self.embed_tokens.weight.data().device().clone();
        let use_bf16 = dev.backend().caps().kind != DeviceKind::Cpu;
        let max_tok_id = (self.cfg.vocab_size - 1) as u32;
        let mut ids_i32 = vec![0_i32; b * s_max];
        let mut flat_slots = vec![0_i32; b * k_max];
        for (bi, g) in groups.iter().enumerate() {
            let row_off = bi * s_max;
            for (ti, &id) in g.token_ids.iter().enumerate() {
                ids_i32[row_off + ti] = id.min(max_tok_id) as i32;
            }
            let slot_off = bi * k_max;
            for (ci, &pos) in g.slot_positions.iter().enumerate() {
                flat_slots[slot_off + ci] = (row_off + pos) as i32;
            }
            for ci in g.slot_positions.len()..k_max {
                flat_slots[slot_off + ci] = row_off as i32;
            }
        }

        let attn_bias = if s_min < s_max {
            let mut mask = vec![0.0_f32; b * s_max];
            for (bi, g) in groups.iter().enumerate() {
                let row_off = bi * s_max;
                for ti in g.token_ids.len()..s_max {
                    mask[row_off + ti] = -1e9_f32;
                }
            }
            let mask_t = Tensor::from_slice_f32(&dev, &mask, [b, 1, 1, s_max]).map_err(map_t)?;
            Some(Variable::constant(mask_t))
        } else {
            None
        };

        let ids_t = Tensor::from_slice_i32(&dev, &ids_i32, [b, s_max]).map_err(map_t)?;
        let (cos, sin) = self.rope_slice(&dev, s_max, use_bf16)?;
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;

        let final_h_f32 = {
            let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
            let mut h = self.embed_tokens.forward(&ids_t).map_err(map_nn)?; // [B, S_max, D]
            if use_bf16 && h.dtype() != DType::BF16 {
                h = h.to_dtype(DType::BF16).map_err(map_ag)?;
            }

            for blk in &self.layers {
                let norm1 = rms_norm(&h, Some(&blk.input_layernorm.var()), self.cfg.rms_norm_eps)
                    .map_err(map_ag)?;
                let q = self
                    .apply_linear(&norm1, &blk.q_proj)?
                    .reshape([b, s_max, hq, hd])
                    .map_err(map_ag)?;
                let k_raw = self
                    .apply_linear(&norm1, &blk.k_proj)?
                    .reshape([b, s_max, hkv, hd])
                    .map_err(map_ag)?;
                let v_raw = self
                    .apply_linear(&norm1, &blk.v_proj)?
                    .reshape([b, s_max, hkv, hd])
                    .map_err(map_ag)?;

                let q = if let Some(ref qn) = blk.q_norm {
                    rms_norm(&q, Some(&qn.var()), self.cfg.rms_norm_eps).map_err(map_ag)?
                } else {
                    q
                };
                let k_raw = if let Some(ref kn) = blk.k_norm {
                    rms_norm(&k_raw, Some(&kn.var()), self.cfg.rms_norm_eps).map_err(map_ag)?
                } else {
                    k_raw
                };

                let q_bhsd = rope_1d(&q.permute(&[0, 2, 1, 3]).map_err(map_ag)?, &cos, &sin)
                    .map_err(map_ag)?;
                let k_bhsd = rope_1d(&k_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?, &cos, &sin)
                    .map_err(map_ag)?;
                let v_bhsd = v_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?;

                // Batched unmasked bidirectional self-attention (`is_causal = false`, native GQA).
                let ctx = sdpa_general(&q_bhsd, &k_bhsd, &v_bhsd, attn_bias.as_ref(), false, None)
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?
                    .reshape([b, s_max, hq * hd])
                    .map_err(map_ag)?;
                let attn_out = self.apply_linear(&ctx, &blk.o_proj)?;
                h = h.add(&attn_out).map_err(map_ag)?;

                let norm2 = rms_norm(
                    &h,
                    Some(&blk.post_attention_layernorm.var()),
                    self.cfg.rms_norm_eps,
                )
                .map_err(map_ag)?;
                let gate = self.apply_linear(&norm2, &blk.gate_proj)?;
                let up = self.apply_linear(&norm2, &blk.up_proj)?;
                let mlp =
                    self.apply_linear(&swiglu(&gate, &up).map_err(map_ag)?, &blk.down_proj)?;
                h = h.add(&mlp).map_err(map_ag)?;
            }

            let normed = rms_norm(&h, Some(&self.final_norm.var()), self.cfg.rms_norm_eps)
                .map_err(map_ag)?;
            if normed.dtype() != DType::F32 {
                normed.to_dtype(DType::F32).map_err(map_ag)?
            } else {
                normed
            }
        };

        // Single-op batched candidate-slot marker pooling: `[B * S_max, D] -> [B * k_max, D]`.
        let flat_h = final_h_f32
            .reshape([b * s_max, self.cfg.hidden_size])
            .map_err(map_ag)?;
        let slot_idx_t = Tensor::from_slice_i32(&dev, &flat_slots, [b * k_max]).map_err(map_t)?;
        let pooled = flat_h.index_select(0, &slot_idx_t).map_err(map_ag)?;

        let raw_scores = pooled
            .linear(&self.score_head_w.var(), Some(&self.score_head_b.var()))
            .map_err(map_ag)?
            .reshape([b, k_max])
            .map_err(map_ag)?;

        let has_base = base_score_weight != 0.0 && groups.iter().any(|g| g.base_scores.is_some());
        if has_base {
            let mut scaled = vec![0.0_f32; b * k_max];
            for (bi, g) in groups.iter().enumerate() {
                if let Some(ref bs) = g.base_scores {
                    for (ci, &v) in bs.iter().take(k_max).enumerate() {
                        scaled[bi * k_max + ci] = v * base_score_weight;
                    }
                }
            }
            let bs_t = Tensor::from_slice_f32(&dev, &scaled, [b, k_max]).map_err(map_t)?;
            raw_scores.add(&Variable::constant(bs_t)).map_err(map_ag)
        } else {
            Ok(raw_scores)
        }
    }

    /// Initializes matching backbone tensors (`model.embed_tokens.weight`, `model.layers.{0..L}.*`,
    /// `model.norm.weight`) from a pretrained HuggingFace Safetensors directory.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on shape mismatch or corrupt files.
    #[allow(clippy::disallowed_methods)]
    pub fn load_pretrained_backbone(&self, model_dir: &Path) -> Result<usize> {
        self.load_safetensors_dir(model_dir, false)
    }

    /// Loads all reranker tensors strictly from an exported reranker directory
    /// (`model.safetensors`), verifying that every parameter in this model is restored with exact
    /// shape.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] if any parameter is missing or mismatched.
    #[allow(clippy::disallowed_methods)]
    pub fn load_safetensors_strict(&self, dir: &Path) -> Result<usize> {
        self.load_safetensors_dir(dir, true)
    }

    #[allow(clippy::disallowed_methods)]
    fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let mut files = Vec::new();
        let single = dir.join("model.safetensors");
        if single.is_file() {
            files.push(single);
        } else if dir.is_dir() {
            for entry in std::fs::read_dir(dir)?.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                {
                    files.push(p);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: "no .safetensors file found".to_owned(),
            });
        }

        let named = self.named_parameters();
        let mut matched = BTreeMap::<String, bool>::new();
        for file_path in &files {
            let raw = std::fs::read(file_path)?;
            let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
                name: file_path.display().to_string(),
                reason: e.to_string(),
            })?;
            for (name, param) in &named {
                let Ok(tv) = st.tensor(name) else {
                    continue;
                };
                let expected = param.data().dims().to_vec();
                if tv.shape() != expected.as_slice() {
                    return Err(LmTrainError::Weight {
                        name: name.clone(),
                        reason: format!(
                            "shape mismatch: file {:?} vs model {expected:?}",
                            tv.shape()
                        ),
                    });
                }
                let f32_vals = decode_safetensor_to_f32(name, &tv)?;
                let dev = param.data().device().clone();
                let new_t = Tensor::from_slice_f32(&dev, &f32_vals, expected).map_err(map_t)?;
                param.set_data(new_t);
                matched.insert(name.clone(), true);
            }
        }
        if strict && matched.len() != named.len() {
            let missing: Vec<&str> = named
                .keys()
                .filter(|k| !matched.contains_key(*k))
                .map(String::as_str)
                .collect();
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: format!("strict reranker reload missing tensors: {missing:?}"),
            });
        }
        Ok(matched.len())
    }

    /// Exports unwrapped `model.safetensors` + `reranker_config.json` atomically to `out_dir`.
    ///
    /// # Errors
    /// Propagates serialization or filesystem errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<RerankerExportReport> {
        let named = self.named_parameters();
        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(named.len());
        let mut total_params = 0_usize;
        for (name, param) in &named {
            let t = param.data();
            let shape = t.dims().to_vec();
            let vals = t.to_vec_f32().map_err(map_t)?;
            total_params += vals.len();
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            raw_bufs.push((name.clone(), shape, bytes));
        }

        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, shape, bytes) in &raw_bufs {
            let tv = TensorView::new(StDtype::F32, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.push((name.as_str(), tv));
        }
        let st_bytes = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
            name: "model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let tensor_count = raw_bufs.len();
        let cfg_bytes = serde_json::to_vec_pretty(&self.cfg)?;

        write_atomic_dir_with(out_dir, |staging| {
            std::fs::write(staging.join("model.safetensors"), &st_bytes)?;
            std::fs::write(staging.join("reranker_config.json"), &cfg_bytes)?;
            Ok(())
        })?;

        Ok(RerankerExportReport {
            tensor_count,
            total_params,
            blake3_hex,
        })
    }
}

/// Export report returned by [`BidirectionalRerankerModel::export_safetensors`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerExportReport {
    /// Number of exported tensors.
    pub tensor_count: usize,
    /// Total scalar parameters exported.
    pub total_params: usize,
    /// BLAKE3 digest of `model.safetensors`.
    pub blake3_hex: String,
}

/// Hyperparameters for [`RerankerTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerTrainConfig {
    /// Training epochs.
    pub epochs: usize,
    /// Groups per optimizer step.
    pub batch_size: usize,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0` disables).
    pub max_grad_norm: f32,
    /// Weight on listwise hard-label cross-entropy.
    pub ce_weight: f32,
    /// Weight on optional teacher-score KL divergence (`0.0` disables).
    pub teacher_kl_weight: f32,
    /// Softmax temperature `T > 0` for teacher KL divergence.
    pub teacher_temperature: f32,
    /// Residual weight for optional input `base_scores`.
    pub base_score_weight: f32,
    /// Learning-rate multiplier applied to the fresh scalar `score_head.*` parameters (`>= 1.0`).
    #[serde(default = "default_head_lr_mult")]
    pub head_lr_mult: f32,
    /// Fraction of total training steps (`0.0..=1.0`) to train in full BF16 before enabling
    /// Group-STE QAT fake-quantization (`0.0` enables QAT from step 0).
    #[serde(default)]
    pub qat_start_frac: f32,
    /// Fraction of total training steps (`0.0..=0.5`) used for linear LR warmup.
    #[serde(default = "default_warmup_frac")]
    pub warmup_frac: f32,
}

const fn default_head_lr_mult() -> f32 {
    1.0
}

const fn default_warmup_frac() -> f32 {
    0.05
}

impl Default for RerankerTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 3,
            batch_size: 4,
            lr: 1e-4,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            ce_weight: 1.0,
            teacher_kl_weight: 0.0,
            teacher_temperature: 1.0,
            base_score_weight: 0.0,
            head_lr_mult: default_head_lr_mult(),
            qat_start_frac: 0.0,
            warmup_frac: default_warmup_frac(),
        }
    }
}

/// Per-epoch evaluation & training metrics emitted by [`RerankerTrainer`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerEpochMetrics {
    /// 1-based epoch number.
    pub epoch: usize,
    /// Total epochs.
    pub total_epochs: usize,
    /// Mean listwise training loss.
    pub train_loss: f32,
    /// Training Top-1 accuracy (`0.0..=1.0`).
    pub train_top1: f32,
    /// Training Mean Reciprocal Rank (`0.0..=1.0`).
    pub train_mrr: f32,
    /// Optional validation loss.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_loss: Option<f32>,
    /// Optional validation Top-1 accuracy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_top1: Option<f32>,
    /// Optional validation MRR.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val_mrr: Option<f32>,
    /// Learning rate for this epoch.
    pub lr: f32,
}

/// Evaluation summary for a set of candidate groups.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerEvalMetrics {
    /// Mean listwise cross-entropy loss.
    pub mean_loss: f32,
    /// Top-1 accuracy (`0.0..=1.0`).
    pub top1_acc: f32,
    /// Mean Reciprocal Rank (`0.0..=1.0`).
    pub mrr: f32,
}

/// Trainer driving listwise cross-entropy + optional teacher KL + Group-STE QAT on
/// [`BidirectionalRerankerModel`].
#[derive(Debug)]
pub struct RerankerTrainer<B: PrimBackend + TrainBackend> {
    model: BidirectionalRerankerModel<B>,
    config: RerankerTrainConfig,
}

impl<B: PrimBackend + TrainBackend> RerankerTrainer<B> {
    /// Wraps `model` with training hyperparameters `config`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid hyperparameters.
    pub fn new(model: BidirectionalRerankerModel<B>, config: RerankerTrainConfig) -> Result<Self> {
        if config.epochs == 0 || config.batch_size == 0 {
            return Err(LmTrainError::Config(
                "reranker epochs and batch_size must be >= 1".to_owned(),
            ));
        }
        if !config.lr.is_finite() || config.lr <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "reranker lr must be positive finite, got {}",
                config.lr
            )));
        }
        if !config.teacher_temperature.is_finite() || config.teacher_temperature <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "reranker teacher_temperature must be positive finite, got {}",
                config.teacher_temperature
            )));
        }
        Ok(Self { model, config })
    }

    /// Borrows the underlying [`BidirectionalRerankerModel`].
    #[must_use]
    pub const fn model(&self) -> &BidirectionalRerankerModel<B> {
        &self.model
    }

    /// Evaluates Top-1 accuracy, MRR, and mean listwise CE on `groups` without building gradients.
    ///
    /// # Errors
    /// Propagates forward errors.
    #[allow(clippy::cast_precision_loss)]
    pub fn evaluate(&self, groups: &[TokenizedRerankerGroup]) -> Result<RerankerEvalMetrics> {
        if groups.is_empty() {
            return Ok(RerankerEvalMetrics {
                mean_loss: 0.0,
                top1_acc: 0.0,
                mrr: 0.0,
            });
        }
        let mut loss_sum = 0.0_f64;
        let mut top1_hits = 0_usize;
        let mut mrr_sum = 0.0_f64;
        for chunk in groups.chunks(self.config.batch_size.max(1)) {
            let refs: Vec<&TokenizedRerankerGroup> = chunk.iter().collect();
            let (scores_host, k_max) = no_grad(|| -> Result<(Vec<f32>, usize)> {
                let s = self
                    .model
                    .forward_batch(&refs, self.config.base_score_weight)?;
                let km = s.dims()[1];
                Ok((s.data().to_vec_f32().map_err(map_t)?, km))
            })?;
            for (bi, g) in chunk.iter().enumerate() {
                let k = g.slot_positions.len();
                let row = &scores_host[bi * k_max..bi * k_max + k];
                let (ce, top1, rr) = score_group_metrics(row, g.gold_idx);
                loss_sum += ce;
                if top1 {
                    top1_hits += 1;
                }
                mrr_sum += rr;
            }
        }
        let n = groups.len() as f64;
        Ok(RerankerEvalMetrics {
            mean_loss: (loss_sum / n) as f32,
            top1_acc: (top1_hits as f32) / (groups.len() as f32),
            mrr: (mrr_sum / n) as f32,
        })
    }

    /// Trains `model` across `epochs` over `train_groups` with optional per-epoch `eval_groups`
    /// evaluation using batched GPU forward/backward and deferred epoch-end metric readbacks
    /// (zero per-sample CPU readbacks during training steps).
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `train_groups` is empty or propagates tensor
    /// errors.
    #[allow(clippy::cast_precision_loss)]
    pub fn fit<F>(
        &self,
        train_groups: &[TokenizedRerankerGroup],
        eval_groups: Option<&[TokenizedRerankerGroup]>,
        mut on_epoch: F,
    ) -> Result<Vec<RerankerEpochMetrics>>
    where
        F: FnMut(&RerankerEpochMetrics),
    {
        if train_groups.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "RerankerTrainer::fit requires at least 1 training group".to_owned(),
            ));
        }
        let named = self.model.named_parameters();
        let mut decay_params = Vec::new();
        let mut no_decay_params = Vec::new();
        let mut head_params = Vec::new();
        for (name, param) in &named {
            if name.starts_with("score_head.") {
                head_params.push(param.clone());
            } else if param.data().rank() >= 2 && !name.contains("norm") && !name.ends_with(".bias")
            {
                decay_params.push(param.clone());
            } else {
                no_decay_params.push(param.clone());
            }
        }
        let head_scale = if self.config.head_lr_mult.is_finite() && self.config.head_lr_mult > 0.0 {
            self.config.head_lr_mult
        } else {
            1.0
        };
        let mut groups = vec![
            ParamGroup::new(decay_params, self.config.lr, self.config.weight_decay),
            ParamGroup::new(no_decay_params, self.config.lr, 0.0),
        ];
        if !head_params.is_empty() {
            groups
                .push(ParamGroup::new(head_params, self.config.lr, 0.0).with_lr_scale(head_scale));
        }

        let all_params: Vec<Parameter<B>> = named.values().cloned().collect();
        let mut opt = AdamW::new(groups);
        let epochs = self.config.epochs;
        let steps_per_epoch = train_groups.len().div_ceil(self.config.batch_size).max(1);
        let total_steps = (epochs * steps_per_epoch).max(1);
        let warmup_steps =
            ((total_steps as f32) * self.config.warmup_frac.clamp(0.0, 0.5)).round() as usize;
        let qat_start_step =
            ((total_steps as f32) * self.config.qat_start_frac.clamp(0.0, 1.0)).floor() as usize;
        let mut global_step = 0_usize;
        let mut history = Vec::with_capacity(epochs);
        let track_best = eval_groups.is_some_and(|ev| !ev.is_empty()) && epochs > 1;
        let mut best_val_loss = f32::INFINITY;
        type ParamSnapshot = BTreeMap<String, (Vec<usize>, Vec<f32>)>;
        let mut best_snapshot: Option<ParamSnapshot> = None;

        for ep in 0..epochs {
            let mut ep_loss = 0.0_f64;
            let mut ep_hits = 0_usize;
            let mut ep_mrr = 0.0_f64;
            let mut lr_now = self.config.lr;

            struct DetachedRerankerBatch<B: PrimBackend> {
                scores: Tensor<B>,
                loss: Tensor<B>,
                meta: Vec<(usize, usize)>,
            }
            // Collect detached tiny `[B, k_max]` score tensors & `[1]` loss scalars so zero
            // D2H CPU readbacks stall GPU execution during the epoch's forward/backward loop.
            let mut detached_batches: Vec<DetachedRerankerBatch<B>> = Vec::new();

            for chunk in train_groups.chunks(self.config.batch_size) {
                lr_now = step_cosine_lr(global_step, total_steps, warmup_steps, self.config.lr);
                opt.set_lr(lr_now);
                self.model.set_qat_active(global_step >= qat_start_step);
                opt.zero_grad();
                let refs: Vec<&TokenizedRerankerGroup> = chunk.iter().collect();
                let scores = self
                    .model
                    .forward_batch(&refs, self.config.base_score_weight)?;
                let loss = compute_batched_listwise_loss(
                    &scores,
                    &refs,
                    self.config.ce_weight,
                    self.config.teacher_kl_weight,
                    self.config.teacher_temperature,
                )?;
                loss.backward().map_err(map_ag)?;
                if self.config.max_grad_norm > 0.0 {
                    let _ =
                        clip_grad_norm(&all_params, self.config.max_grad_norm).map_err(map_opt)?;
                }
                opt.step().map_err(map_opt)?;
                bump_autocast_epoch();
                global_step += 1;

                let meta: Vec<(usize, usize)> = chunk
                    .iter()
                    .map(|g| (g.slot_positions.len(), g.gold_idx))
                    .collect();
                detached_batches.push(DetachedRerankerBatch {
                    scores: scores.data().clone(),
                    loss: loss.data().clone(),
                    meta,
                });
            }

            for batch in detached_batches {
                let k_max = batch.scores.dims()[1];
                let batch_len = batch.meta.len();
                let loss_val = batch.loss.to_vec_f32().map_err(map_t)?[0];
                let host_scores = batch.scores.to_vec_f32().map_err(map_t)?;
                ep_loss += f64::from(loss_val) * (batch_len as f64);
                for (bi, &(k, gold_idx)) in batch.meta.iter().enumerate() {
                    let row = &host_scores[bi * k_max..bi * k_max + k];
                    let (_, hit, rr) = score_group_metrics(row, gold_idx);
                    if hit {
                        ep_hits += 1;
                    }
                    ep_mrr += rr;
                }
            }

            // Always evaluate with final deployment QAT setting enabled when configured.
            self.model.set_qat_active(true);
            let val = match eval_groups {
                Some(ev) if !ev.is_empty() => Some(self.evaluate(ev)?),
                _ => None,
            };
            if track_best
                && let Some(v) = val
                && v.mean_loss.is_finite()
                && v.mean_loss < best_val_loss
            {
                best_val_loss = v.mean_loss;
                let mut snap = BTreeMap::new();
                for (name, param) in &named {
                    let t = param.data();
                    snap.insert(
                        name.clone(),
                        (t.dims().to_vec(), t.to_vec_f32().map_err(map_t)?),
                    );
                }
                best_snapshot = Some(snap);
            }
            let n = train_groups.len() as f64;
            let metrics = RerankerEpochMetrics {
                epoch: ep + 1,
                total_epochs: epochs,
                train_loss: (ep_loss / n) as f32,
                train_top1: (ep_hits as f32) / (train_groups.len() as f32),
                train_mrr: (ep_mrr / n) as f32,
                val_loss: val.map(|v| v.mean_loss),
                val_top1: val.map(|v| v.top1_acc),
                val_mrr: val.map(|v| v.mrr),
                lr: lr_now,
            };
            on_epoch(&metrics);
            history.push(metrics);
        }

        if let Some(snap) = best_snapshot {
            for (name, param) in &named {
                if let Some((shape, vals)) = snap.get(name) {
                    let dev = param.data().device().clone();
                    let restored =
                        Tensor::from_slice_f32(&dev, vals, shape.clone()).map_err(map_t)?;
                    param.set_data(restored);
                }
            }
        }
        self.model.set_qat_active(true);

        Ok(history)
    }
}

#[allow(clippy::cast_precision_loss)]
fn compute_batched_listwise_loss<B: PrimBackend + TrainBackend>(
    scores: &Variable<B>,
    groups: &[&TokenizedRerankerGroup],
    ce_weight: f32,
    teacher_kl_weight: f32,
    temperature: f32,
) -> Result<Variable<B>> {
    let dev = scores.data().device().clone();
    let b = groups.len();
    let k_max = scores.dims()[1];

    let needs_cand_mask = groups.iter().any(|g| g.slot_positions.len() < k_max);
    let masked_scores = if needs_cand_mask {
        let mut mask = vec![0.0_f32; b * k_max];
        for (bi, g) in groups.iter().enumerate() {
            for ci in g.slot_positions.len()..k_max {
                mask[bi * k_max + ci] = -1e9_f32;
            }
        }
        let mask_t = Tensor::from_slice_f32(&dev, &mask, [b, k_max]).map_err(map_t)?;
        scores.add(&Variable::constant(mask_t)).map_err(map_ag)?
    } else {
        scores.clone()
    };

    let targets: Vec<i32> = groups.iter().map(|g| g.gold_idx as i32).collect();
    let tgt = Tensor::from_slice_i32(&dev, &targets, [b]).map_err(map_t)?;
    let ce = masked_scores.cross_entropy_logits(&tgt).map_err(map_ag)?;
    let mut total = if (ce_weight - 1.0).abs() > 1e-6 {
        ce.mul_scalar(ce_weight).map_err(map_ag)?
    } else {
        ce
    };

    let has_teacher = teacher_kl_weight > 0.0
        && groups.iter().any(|g| {
            g.teacher_scores
                .as_ref()
                .is_some_and(|ts| ts.len() == g.slot_positions.len())
        });
    if has_teacher {
        let inv_t = 1.0_f32 / temperature;
        let mut p_t = vec![0.0_f32; b * k_max];
        let mut log_p_t = vec![0.0_f32; b * k_max];
        for (bi, g) in groups.iter().enumerate() {
            let k = g.slot_positions.len();
            let Some(t_scores) = g.teacher_scores.as_deref() else {
                continue;
            };
            if t_scores.len() != k {
                continue;
            }
            let max_t = t_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = t_scores
                .iter()
                .map(|&v| ((v - max_t) * inv_t).exp())
                .collect();
            let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
            for (ci, &e) in exps.iter().enumerate() {
                let p = e / sum_e;
                p_t[bi * k_max + ci] = p;
                log_p_t[bi * k_max + ci] = p.max(1e-12).ln();
            }
        }
        let p_t_v =
            Variable::constant(Tensor::from_slice_f32(&dev, &p_t, [b, k_max]).map_err(map_t)?);
        let log_p_t_v =
            Variable::constant(Tensor::from_slice_f32(&dev, &log_p_t, [b, k_max]).map_err(map_t)?);
        let log_p_s = masked_scores
            .mul_scalar(inv_t)
            .map_err(map_ag)?
            .log_softmax(-1)
            .map_err(map_ag)?;
        let kl = p_t_v
            .mul(&log_p_t_v.sub(&log_p_s).map_err(map_ag)?)
            .map_err(map_ag)?
            .sum_dim(-1, false)
            .map_err(map_ag)?
            .sum_all()
            .map_err(map_ag)?
            .mul_scalar((temperature * temperature * teacher_kl_weight) / (b as f32))
            .map_err(map_ag)?;
        total = total.add(&kl).map_err(map_ag)?;
    }

    Ok(total)
}

fn score_group_metrics(scores: &[f32], gold_idx: usize) -> (f64, bool, f64) {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_e: f64 = scores
        .iter()
        .map(|&s| f64::from(s - max_s).exp())
        .sum::<f64>()
        .max(1e-12);
    let gold_s = scores.get(gold_idx).copied().unwrap_or(0.0);
    let ce = -(f64::from(gold_s - max_s) - sum_e.ln());

    let mut rank = 1_usize;
    for (idx, &s) in scores.iter().enumerate() {
        if idx != gold_idx && s >= gold_s {
            rank += 1;
        }
    }
    (ce, rank == 1, 1.0 / (rank as f64))
}

#[allow(clippy::cast_precision_loss)]
fn build_rope_cos_sin<B: PrimBackend>(
    dev: &Device<B>,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
) -> Result<(Tensor<B>, Tensor<B>)> {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(seq_len * half);
    let mut sin_v = Vec::with_capacity(seq_len * half);
    for pos in 0..seq_len {
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64));
            let angle = (pos as f64) * freq;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
    }
    let cos = Tensor::from_slice_f32(dev, &cos_v, [1, 1, seq_len, half]).map_err(map_t)?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [1, 1, seq_len, half]).map_err(map_t)?;
    Ok((cos, sin))
}

#[allow(clippy::cast_precision_loss)]
fn step_cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f32) -> f32 {
    if total_steps <= 1 {
        return peak_lr;
    }
    let min_lr = peak_lr * 0.1;
    if warmup_steps > 0 && step < warmup_steps {
        let frac = ((step + 1) as f32) / (warmup_steps as f32);
        return (peak_lr * frac).max(min_lr);
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let decay_pos = step.saturating_sub(warmup_steps).min(decay_steps);
    let progress = (decay_pos as f32) / (decay_steps as f32);
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;

    fn tiny_cfg(qat_bits: Option<u32>) -> RerankerConfig {
        RerankerConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            has_qk_norm: true,
            max_seq_len: 64,
            qat_bits,
            qat_group_size: 32,
            candidate_marker_token_id: Some(1),
        }
    }

    #[test]
    fn test_should_parse_and_validate_reranker_jsonl() {
        let tmp = tempfile::tempdir().expect("tmp");
        let p = tmp.path().join("rerank.jsonl");
        let row = serde_json::json!({
            "context": "ctx",
            "query": "q1",
            "candidates": ["alpha", "beta", "gamma"],
            "gold_idx": 1,
            "base_scores": [0.1, 0.4, 0.2],
            "teacher_scores": [0.2, 2.5, 0.1]
        });
        std::fs::write(&p, format!("{row}\n")).expect("write");
        let cfg = tiny_cfg(None);
        let groups = load_reranker_jsonl(&p, None, &cfg).expect("load");
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].slot_positions.len(), 3);
        assert_eq!(groups[0].gold_idx, 1);

        let bad_p = tmp.path().join("bad.jsonl");
        std::fs::write(
            &bad_p,
            "{\"query\":\"q\",\"candidates\":[\"a\",\"b\"],\"gold_idx\":5}\n",
        )
        .expect("write");
        assert!(load_reranker_jsonl(&bad_p, None, &cfg).is_err());
    }

    #[test]
    fn test_should_train_reranker_forward_backward_export_and_reload_on_cpu() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
        let cfg = tiny_cfg(Some(4));
        let model = BidirectionalRerankerModel::new(&dev, cfg.clone()).expect("model");

        let recs = [
            RerankerGroupRecord {
                context: "math".to_owned(),
                query: "2+2".to_owned(),
                candidates: vec!["4".to_owned(), "5".to_owned(), "9".to_owned()],
                gold_idx: 0,
                base_scores: Some(vec![0.2, 0.1, -0.3]),
                teacher_scores: Some(vec![3.0, 0.2, -1.0]),
            },
            RerankerGroupRecord {
                context: "color".to_owned(),
                query: "sky".to_owned(),
                candidates: vec!["green".to_owned(), "blue".to_owned(), "iron".to_owned()],
                gold_idx: 1,
                base_scores: Some(vec![0.0, 0.3, -0.2]),
                teacher_scores: Some(vec![-0.5, 2.8, -0.8]),
            },
        ];
        let groups: Vec<TokenizedRerankerGroup> = recs
            .iter()
            .map(|r| {
                tokenize_reranker_group(r, None, cfg.vocab_size, cfg.max_seq_len, Some(1))
                    .expect("tok")
            })
            .collect();

        let train_cfg = RerankerTrainConfig {
            epochs: 10,
            batch_size: 2,
            lr: 1.5e-2,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            ce_weight: 1.0,
            teacher_kl_weight: 0.25,
            teacher_temperature: 1.5,
            base_score_weight: 0.1,
            head_lr_mult: 3.0,
            qat_start_frac: 0.5,
            warmup_frac: 0.1,
        };
        let trainer = RerankerTrainer::new(model, train_cfg).expect("trainer");
        let history = trainer.fit(&groups, Some(&groups), |_| {}).expect("fit");
        assert_eq!(history.len(), 10);
        let first = history.first().expect("first");
        let last = history.last().expect("last");
        assert!(
            last.train_loss < first.train_loss,
            "reranker loss must drop: first={first:?} last={last:?}"
        );

        // Export Safetensors and verify strict reload reproduces identical forward scores!
        let tmp = tempfile::tempdir().expect("tmp");
        let exp = trainer
            .model()
            .export_safetensors(tmp.path())
            .expect("export");
        assert!(exp.tensor_count > 0);
        assert!(tmp.path().join("reranker_config.json").is_file());

        let loaded_cfg: RerankerConfig = serde_json::from_str(
            &std::fs::read_to_string(tmp.path().join("reranker_config.json")).expect("cfg"),
        )
        .expect("parse cfg");
        let reloaded = BidirectionalRerankerModel::new(&dev, loaded_cfg).expect("new reloaded");
        let n_loaded = reloaded
            .load_safetensors_strict(tmp.path())
            .expect("reload");
        assert_eq!(n_loaded, exp.tensor_count);

        let orig_scores = no_grad(|| {
            trainer
                .model()
                .forward_group(&groups[0], 0.1)
                .expect("orig")
                .data()
                .to_vec_f32()
                .expect("vec")
        });
        let new_scores = no_grad(|| {
            reloaded
                .forward_group(&groups[0], 0.1)
                .expect("new")
                .data()
                .to_vec_f32()
                .expect("vec")
        });
        assert_eq!(orig_scores.len(), new_scores.len());
        for (a, b) in orig_scores.iter().zip(&new_scores) {
            assert!((a - b).abs() < 1e-5, "reload score mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_should_match_batched_and_unbatched_scores_across_variable_lengths_and_candidate_counts()
    {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
        let cfg = tiny_cfg(None);
        let model = BidirectionalRerankerModel::new(&dev, cfg.clone()).expect("model");

        let recs = [
            RerankerGroupRecord {
                context: "short".to_owned(),
                query: "a".to_owned(),
                candidates: vec!["x".to_owned(), "yy".to_owned()],
                gold_idx: 0,
                base_scores: Some(vec![0.1, -0.2]),
                teacher_scores: Some(vec![1.5, 0.2]),
            },
            RerankerGroupRecord {
                context: "a much longer context sequence to exercise padding mask".to_owned(),
                query: "query text".to_owned(),
                candidates: vec![
                    "first".to_owned(),
                    "second".to_owned(),
                    "third".to_owned(),
                    "fourth".to_owned(),
                ],
                gold_idx: 2,
                base_scores: Some(vec![0.0, 0.2, 0.5, -0.1]),
                teacher_scores: Some(vec![0.1, 0.3, 2.2, -0.4]),
            },
        ];
        let groups: Vec<TokenizedRerankerGroup> = recs
            .iter()
            .map(|r| {
                tokenize_reranker_group(r, None, cfg.vocab_size, cfg.max_seq_len, Some(1))
                    .expect("tok")
            })
            .collect();
        assert_ne!(groups[0].token_ids.len(), groups[1].token_ids.len());
        assert_ne!(
            groups[0].slot_positions.len(),
            groups[1].slot_positions.len()
        );

        let refs: Vec<&TokenizedRerankerGroup> = groups.iter().collect();
        let batched = no_grad(|| {
            model
                .forward_batch(&refs, 0.25)
                .expect("batched")
                .data()
                .to_vec_f32()
                .expect("vec")
        });
        let k_max = 4_usize;
        for (bi, g) in groups.iter().enumerate() {
            let single = no_grad(|| {
                model
                    .forward_group(g, 0.25)
                    .expect("single")
                    .data()
                    .to_vec_f32()
                    .expect("vec")
            });
            for (ci, &s_val) in single.iter().enumerate() {
                let b_val = batched[bi * k_max + ci];
                assert!(
                    (s_val - b_val).abs() < 1e-4,
                    "batched vs single mismatch at group={bi} cand={ci}: {b_val} vs {s_val}"
                );
            }
        }

        // Verify batched backward produces finite gradients across variable-K groups
        let scores = model.forward_batch(&refs, 0.25).expect("fwd");
        let loss =
            compute_batched_listwise_loss(&scores, &refs, 1.0, 0.5, 1.5).expect("batched loss");
        loss.backward().expect("bwd");
        for (name, p) in model.named_parameters() {
            let grad = p
                .grad()
                .unwrap_or_else(|| panic!("missing grad for {name}"));
            let vals = grad.to_vec_f32().expect("grad vec");
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "non-finite grad in {name}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_train_batched_bf16_reranker_with_qat_on_metal_gpu() {
        let Ok(metal) = tensa_metal::MetalContext::new() else {
            return;
        };
        let dev = Device::new(Arc::new(metal)).expect("metal device");
        let cfg = tiny_cfg(Some(4));
        let model = BidirectionalRerankerModel::new(&dev, cfg.clone()).expect("model");
        let recs = [
            RerankerGroupRecord {
                context: "math".to_owned(),
                query: "2+2".to_owned(),
                candidates: vec!["4".to_owned(), "5".to_owned(), "9".to_owned()],
                gold_idx: 0,
                base_scores: Some(vec![0.2, 0.1, -0.3]),
                teacher_scores: Some(vec![3.0, 0.2, -1.0]),
            },
            RerankerGroupRecord {
                context: "color context longer".to_owned(),
                query: "sky".to_owned(),
                candidates: vec!["green".to_owned(), "blue".to_owned()],
                gold_idx: 1,
                base_scores: Some(vec![0.0, 0.3]),
                teacher_scores: Some(vec![-0.5, 2.8]),
            },
        ];
        let groups: Vec<TokenizedRerankerGroup> = recs
            .iter()
            .map(|r| {
                tokenize_reranker_group(r, None, cfg.vocab_size, cfg.max_seq_len, Some(1))
                    .expect("tok")
            })
            .collect();
        let train_cfg = RerankerTrainConfig {
            epochs: 6,
            batch_size: 2,
            lr: 1.5e-2,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            ce_weight: 1.0,
            teacher_kl_weight: 0.25,
            teacher_temperature: 1.5,
            base_score_weight: 0.1,
            head_lr_mult: 5.0,
            qat_start_frac: 0.5,
            warmup_frac: 0.1,
        };
        let trainer = RerankerTrainer::new(model, train_cfg).expect("trainer");
        let history = trainer.fit(&groups, Some(&groups), |_| {}).expect("fit");
        assert_eq!(history.len(), 6);
        let first = history.first().expect("first");
        let last = history.last().expect("last");
        assert!(first.train_loss.is_finite() && last.train_loss.is_finite());
        assert!(
            last.train_loss < first.train_loss,
            "Metal BF16 batched reranker loss must decrease: first={first:?} last={last:?}"
        );
    }
}
