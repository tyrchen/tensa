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

use std::{collections::BTreeMap, path::Path};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_autograd::{
    Variable, fake_quantize_group_ste, no_grad, rms_norm, rope_1d, sdpa_general, swiglu,
};
use tensa_core::DType;
use tensa_nn::{Embedding, Parameter};
use tensa_ops::{QatScheme, TrainBackend};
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
/// blocks with unmasked bidirectional SDPA, candidate-slot marker pooling, optional Group-STE QAT,
/// and a scalar linear head.
#[derive(Debug)]
pub struct BidirectionalRerankerModel<B: PrimBackend + TrainBackend> {
    cfg: RerankerConfig,
    embed_tokens: Embedding<B>,
    layers: Vec<BidirectionalEncoderBlock<B>>,
    final_norm: Parameter<B>,
    score_head_w: Parameter<B>,
    score_head_b: Parameter<B>,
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

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            final_norm,
            score_head_w,
            score_head_b,
        })
    }

    /// Returns the model's [`RerankerConfig`].
    #[must_use]
    pub const fn config(&self) -> &RerankerConfig {
        &self.cfg
    }

    fn apply_linear(&self, x: &Variable<B>, w: &Parameter<B>) -> Result<Variable<B>> {
        let w_var = if let Some(bits) = self.cfg.qat_bits {
            fake_quantize_group_ste(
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

    /// Scores one packed bidirectional candidate group, returning `[K]` scalar candidate logits.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty sequence or out-of-bounds slot positions.
    pub fn forward_group(
        &self,
        group: &TokenizedRerankerGroup,
        base_score_weight: f32,
    ) -> Result<Variable<B>> {
        let s = group.token_ids.len();
        let k = group.slot_positions.len();
        if s == 0 || k < 2 {
            return Err(LmTrainError::InvalidInput(
                "reranker group requires non-empty token_ids and >= 2 candidate slots".to_owned(),
            ));
        }
        for &pos in &group.slot_positions {
            if pos >= s {
                return Err(LmTrainError::InvalidInput(format!(
                    "reranker slot_position {pos} >= seq_len {s}"
                )));
            }
        }

        let dev = self.embed_tokens.weight.data().device().clone();
        let ids_i32: Vec<i32> = group
            .token_ids
            .iter()
            .map(|&id| id.min((self.cfg.vocab_size - 1) as u32) as i32)
            .collect();
        let ids_t = Tensor::from_slice_i32(&dev, &ids_i32, [1, s]).map_err(map_t)?;
        let mut h = self.embed_tokens.forward(&ids_t).map_err(map_nn)?; // [1, S, D]

        let (cos, sin) = build_rope_cos_sin(&dev, s, self.cfg.head_dim, self.cfg.rope_theta)?;
        let hq = self.cfg.num_attention_heads;
        let hkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let gqa_rep = hq / hkv;

        for blk in &self.layers {
            let norm1 = rms_norm(&h, Some(&blk.input_layernorm.var()), self.cfg.rms_norm_eps)
                .map_err(map_ag)?;
            let q = self
                .apply_linear(&norm1, &blk.q_proj)?
                .reshape([1, s, hq, hd])
                .map_err(map_ag)?;
            let k_raw = self
                .apply_linear(&norm1, &blk.k_proj)?
                .reshape([1, s, hkv, hd])
                .map_err(map_ag)?;
            let v_raw = self
                .apply_linear(&norm1, &blk.v_proj)?
                .reshape([1, s, hkv, hd])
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

            let q_bhsd =
                rope_1d(&q.permute(&[0, 2, 1, 3]).map_err(map_ag)?, &cos, &sin).map_err(map_ag)?;
            let k_bhsd = rope_1d(&k_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?, &cos, &sin)
                .map_err(map_ag)?;
            let v_bhsd = v_raw.permute(&[0, 2, 1, 3]).map_err(map_ag)?;

            let (k_attn, v_attn) = if gqa_rep > 1 {
                (
                    repeat_kv_heads(&k_bhsd, hkv, gqa_rep, s, hd)?,
                    repeat_kv_heads(&v_bhsd, hkv, gqa_rep, s, hd)?,
                )
            } else {
                (k_bhsd, v_bhsd)
            };

            // Unmasked bidirectional self-attention (`is_causal = false`)
            let ctx = sdpa_general(&q_bhsd, &k_attn, &v_attn, None, false, None)
                .map_err(map_ag)?
                .permute(&[0, 2, 1, 3])
                .map_err(map_ag)?
                .reshape([1, s, hq * hd])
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
            let mlp = self.apply_linear(&swiglu(&gate, &up).map_err(map_ag)?, &blk.down_proj)?;
            h = h.add(&mlp).map_err(map_ag)?;
        }

        let final_h = rms_norm(&h, Some(&self.final_norm.var()), self.cfg.rms_norm_eps)
            .map_err(map_ag)?
            .reshape([s, self.cfg.hidden_size])
            .map_err(map_ag)?;

        // Candidate-slot marker pooling: gather exact marker rows -> `[K, D]`.
        let mut slot_rows = Vec::with_capacity(k);
        for &pos in &group.slot_positions {
            slot_rows.push(final_h.narrow(0, pos, 1).map_err(map_ag)?);
        }
        let slot_refs: Vec<&Variable<B>> = slot_rows.iter().collect();
        let pooled = Variable::cat(&slot_refs, 0).map_err(map_ag)?; // [K, D]

        let raw_scores = pooled
            .linear(&self.score_head_w.var(), Some(&self.score_head_b.var()))
            .map_err(map_ag)?
            .reshape([k])
            .map_err(map_ag)?;

        if base_score_weight != 0.0
            && let Some(ref bs) = group.base_scores
        {
            let scaled: Vec<f32> = bs.iter().map(|&v| v * base_score_weight).collect();
            let bs_t = Tensor::from_slice_f32(&dev, &scaled, [k]).map_err(map_t)?;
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
        for g in groups {
            let scores = no_grad(|| {
                let s = self.model.forward_group(g, self.config.base_score_weight)?;
                s.data().to_vec_f32().map_err(map_t)
            })?;
            let (ce, top1, rr) = score_group_metrics(&scores, g.gold_idx);
            loss_sum += ce;
            if top1 {
                top1_hits += 1;
            }
            mrr_sum += rr;
        }
        let n = groups.len() as f64;
        Ok(RerankerEvalMetrics {
            mean_loss: (loss_sum / n) as f32,
            top1_acc: (top1_hits as f32) / (groups.len() as f32),
            mrr: (mrr_sum / n) as f32,
        })
    }

    /// Trains `model` across `epochs` over `train_groups` with optional per-epoch `eval_groups`
    /// evaluation.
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
        for (name, param) in &named {
            if param.data().rank() >= 2 && !name.contains("norm") && !name.ends_with(".bias") {
                decay_params.push(param.clone());
            } else {
                no_decay_params.push(param.clone());
            }
        }
        let g_decay = ParamGroup::new(decay_params, self.config.lr, self.config.weight_decay);
        let g_nodecay = ParamGroup::new(no_decay_params, self.config.lr, 0.0);

        let all_params: Vec<Parameter<B>> = named.values().cloned().collect();
        let mut opt = AdamW::new(vec![g_decay, g_nodecay]);
        let epochs = self.config.epochs;
        let mut history = Vec::with_capacity(epochs);

        for ep in 0..epochs {
            let lr_now = cosine_epoch_lr(ep, epochs, self.config.lr);
            opt.set_lr(lr_now);
            let mut ep_loss = 0.0_f64;
            let mut ep_hits = 0_usize;
            let mut ep_mrr = 0.0_f64;

            for chunk in train_groups.chunks(self.config.batch_size) {
                opt.zero_grad();
                let inv_batch = 1.0_f32 / (chunk.len() as f32);
                for g in chunk {
                    let scores = self.model.forward_group(g, self.config.base_score_weight)?;
                    let loss = compute_listwise_loss(
                        &scores,
                        g.gold_idx,
                        g.teacher_scores.as_deref(),
                        self.config.ce_weight,
                        self.config.teacher_kl_weight,
                        self.config.teacher_temperature,
                    )?;
                    let loss_val = loss.data().to_vec_f32().map_err(map_t)?[0];
                    let scaled = loss.mul_scalar(inv_batch).map_err(map_ag)?;
                    scaled.backward().map_err(map_ag)?;

                    let host_scores = scores.data().to_vec_f32().map_err(map_t)?;
                    let (_, hit, rr) = score_group_metrics(&host_scores, g.gold_idx);
                    ep_loss += f64::from(loss_val);
                    if hit {
                        ep_hits += 1;
                    }
                    ep_mrr += rr;
                }
                if self.config.max_grad_norm > 0.0 {
                    let _ =
                        clip_grad_norm(&all_params, self.config.max_grad_norm).map_err(map_opt)?;
                }
                opt.step().map_err(map_opt)?;
            }

            let val = match eval_groups {
                Some(ev) if !ev.is_empty() => Some(self.evaluate(ev)?),
                _ => None,
            };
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

        Ok(history)
    }
}

fn compute_listwise_loss<B: PrimBackend + TrainBackend>(
    scores: &Variable<B>,
    gold_idx: usize,
    teacher_scores: Option<&[f32]>,
    ce_weight: f32,
    teacher_kl_weight: f32,
    temperature: f32,
) -> Result<Variable<B>> {
    let dev = scores.data().device().clone();
    let k = scores.dims()[0];
    let logits_2d = scores.reshape([1, k]).map_err(map_ag)?;
    let tgt = Tensor::from_slice_i32(&dev, &[gold_idx as i32], [1]).map_err(map_t)?;
    let ce = logits_2d.cross_entropy_logits(&tgt).map_err(map_ag)?;
    let mut total = if (ce_weight - 1.0).abs() > 1e-6 {
        ce.mul_scalar(ce_weight).map_err(map_ag)?
    } else {
        ce
    };

    if teacher_kl_weight > 0.0
        && let Some(t_scores) = teacher_scores
        && t_scores.len() == k
    {
        let inv_t = 1.0_f32 / temperature;
        let max_t = t_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = t_scores
            .iter()
            .map(|&v| ((v - max_t) * inv_t).exp())
            .collect();
        let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
        let p_t: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
        let log_p_t: Vec<f32> = p_t.iter().map(|&p| p.max(1e-12).ln()).collect();

        let p_t_v = Variable::constant(Tensor::from_slice_f32(&dev, &p_t, [k]).map_err(map_t)?);
        let log_p_t_v =
            Variable::constant(Tensor::from_slice_f32(&dev, &log_p_t, [k]).map_err(map_t)?);
        let log_p_s = scores
            .mul_scalar(inv_t)
            .map_err(map_ag)?
            .log_softmax(-1)
            .map_err(map_ag)?;
        let kl = p_t_v
            .mul(&log_p_t_v.sub(&log_p_s).map_err(map_ag)?)
            .map_err(map_ag)?
            .sum_dim(-1, false)
            .map_err(map_ag)?
            .mul_scalar(temperature * temperature * teacher_kl_weight)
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

fn repeat_kv_heads<B: PrimBackend>(
    x: &Variable<B>,
    hkv: usize,
    rep: usize,
    seq_len: usize,
    hd: usize,
) -> Result<Variable<B>> {
    let mut parts = Vec::with_capacity(hkv * rep);
    for h in 0..hkv {
        let head = x.narrow(1, h, 1).map_err(map_ag)?;
        for _ in 0..rep {
            parts.push(head.clone());
        }
    }
    let refs: Vec<&Variable<B>> = parts.iter().collect();
    Variable::cat(&refs, 1)
        .map_err(map_ag)?
        .reshape([1, hkv * rep, seq_len, hd])
        .map_err(map_ag)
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
fn cosine_epoch_lr(epoch: usize, total_epochs: usize, peak_lr: f32) -> f32 {
    if total_epochs <= 1 {
        return peak_lr;
    }
    let progress = (epoch as f32) / ((total_epochs - 1) as f32);
    let min_lr = peak_lr * 0.1;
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

        let recs = vec![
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
}
