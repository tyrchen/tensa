//! Composable distillation teachers and loss terms (`TeacherProvider` implementations,
//! [`ChunkedTopkKdLoss`], and [`AnchorSelfKlLoss`]) (`clade:DES-545` §4.1, `clade:PLAN-125`
//! PR-4.1).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

use serde::{Deserialize, Serialize};
use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_ops::{DISTILL_IGNORE_ID, SharedDistillOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    LossContext, LossOutput, LossTerm, SubspaceWeightTable, TeacherProvider, TeacherTopKBatch,
    VocabIndexMap,
};
use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    model::CausalLmModel,
};

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

/// One precomputed sparse Top-K teacher record in an offline JSONL teacher cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OfflineTopkRecord {
    /// Input token sequence key (`inputIds`).
    pub input_ids: Vec<u32>,
    /// Teacher Top-K token IDs flattened row-major `[S * K]`.
    pub topk_ids: Vec<u32>,
    /// Teacher Top-K log-probabilities at `temperature` flattened row-major `[S * K]`.
    pub topk_logprobs: Vec<f32>,
    /// Top-K width `K`.
    pub top_k: usize,
    /// Temperature `T` used when generating this record.
    #[serde(default = "default_temp")]
    pub temperature: f32,
    /// When `true`, `topk_ids` are already mapped into student vocabulary space
    /// (`u32::MAX` for unmapped slots), so a `VocabIndexMap` supplied at train time will not be
    /// applied a second time. Defaults to `false` (raw teacher vocabulary IDs).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub topk_ids_in_student_vocab: bool,
}

const fn default_temp() -> f32 {
    1.0
}

/// Offline precomputed Top-K teacher cache implementing [`TeacherProvider`] with zero teacher GPU
/// memory overhead (`clade:DES-545` §4.1).
#[derive(Debug)]
pub struct OfflineTopkCacheTeacher<B: PrimBackend> {
    device: Device<B>,
    entries: HashMap<Vec<u32>, OfflineTopkRecord>,
}

impl<B: PrimBackend> OfflineTopkCacheTeacher<B> {
    /// Creates an empty offline cache bound to `device`.
    #[must_use]
    pub fn new(device: Device<B>) -> Self {
        Self {
            device,
            entries: HashMap::new(),
        }
    }

    /// Inserts one precomputed teacher record.
    pub fn insert(&mut self, rec: OfflineTopkRecord) {
        self.entries.insert(rec.input_ids.clone(), rec);
    }

    /// Loads an offline JSONL teacher cache file (one [`OfflineTopkRecord`] JSON object per line).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on malformed JSON or I/O failure.
    #[allow(clippy::disallowed_methods)]
    pub fn load_jsonl(device: Device<B>, path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let mut cache = Self::new(device);
        for (line_no, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: OfflineTopkRecord = serde_json::from_str(trimmed).map_err(|e| {
                LmTrainError::Config(format!(
                    "invalid offline teacher cache JSONL line {}: {e}",
                    line_no + 1
                ))
            })?;
            cache.insert(rec);
        }
        Ok(cache)
    }

    /// Number of cached sequences.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl<B: PrimBackend> TeacherProvider<B> for OfflineTopkCacheTeacher<B> {
    fn topk_logprobs(
        &mut self,
        input_ids: &[u32],
        cu_seqlens: &[u32],
        top_k: usize,
        temperature: f32,
        vocab_map: Option<&VocabIndexMap>,
    ) -> Result<TeacherTopKBatch<B>> {
        if top_k == 0 {
            return Err(LmTrainError::InvalidInput(
                "OfflineTopkCacheTeacher top_k must be >= 1".to_owned(),
            ));
        }
        let ranges: Vec<(usize, usize)> = if cu_seqlens.len() >= 2 {
            cu_seqlens
                .windows(2)
                .filter_map(|w| {
                    let st = w[0] as usize;
                    let en = w[1] as usize;
                    (en > st && en <= input_ids.len()).then_some((st, en))
                })
                .collect()
        } else {
            vec![(0, input_ids.len())]
        };
        if ranges.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "OfflineTopkCacheTeacher received empty sequence ranges".to_owned(),
            ));
        }
        let t2s = vocab_map.map(VocabIndexMap::to_teacher_to_student_u32);
        let mut total_s = 0_usize;
        let mut resolved_k: Option<usize> = None;
        let mut resolved_temp = temperature;
        let mut out_ids = Vec::new();
        let mut out_lps = Vec::new();

        for (st, en) in ranges {
            let seq = &input_ids[st..en];
            let rec = self.entries.get(seq).ok_or_else(|| {
                LmTrainError::InvalidInput(format!(
                    "offline teacher cache miss for sequence of length {}",
                    seq.len()
                ))
            })?;
            let s = seq.len();
            let src_k = rec.top_k;
            if src_k == 0 || rec.topk_ids.len() != s * src_k || rec.topk_logprobs.len() != s * src_k
            {
                return Err(LmTrainError::InvalidInput(format!(
                    "offline teacher cache shape mismatch for seq_len={s}, src_k={src_k}"
                )));
            }
            let k = top_k.min(src_k);
            if let Some(prev_k) = resolved_k
                && prev_k != k
            {
                return Err(LmTrainError::InvalidInput(format!(
                    "offline teacher cache inconsistent top_k across packed batch: {prev_k} vs {k}"
                )));
            }
            resolved_k = Some(k);
            if rec.temperature > 0.0 {
                resolved_temp = rec.temperature;
            }
            for r in 0..s {
                for m in 0..k {
                    let raw_id = rec.topk_ids[r * src_k + m];
                    let mapped_id = if raw_id == DISTILL_IGNORE_ID {
                        DISTILL_IGNORE_ID
                    } else if rec.topk_ids_in_student_vocab {
                        raw_id
                    } else {
                        match &t2s {
                            Some(tbl) => tbl
                                .get(raw_id as usize)
                                .copied()
                                .unwrap_or(DISTILL_IGNORE_ID),
                            None => raw_id,
                        }
                    };
                    #[allow(clippy::cast_possible_wrap)]
                    out_ids.push(if mapped_id == DISTILL_IGNORE_ID {
                        -1_i32
                    } else {
                        mapped_id as i32
                    });
                    out_lps.push(if mapped_id == DISTILL_IGNORE_ID {
                        -1e9_f32
                    } else {
                        rec.topk_logprobs[r * src_k + m]
                    });
                }
            }
            total_s += s;
        }
        let k = resolved_k.unwrap_or(top_k);
        let topk_ids = Tensor::from_slice_i32(&self.device, &out_ids, [total_s, k])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let topk_logprobs = Tensor::from_slice_f32(&self.device, &out_lps, [total_s, k])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let mut metrics = BTreeMap::new();
        metrics.insert("cache_hit".to_owned(), 1.0);
        Ok(TeacherTopKBatch {
            topk_ids,
            topk_logprobs,
            temperature: resolved_temp,
            metrics,
        })
    }
}

/// Online 1 MiB chunked teacher provider wrapping a frozen [`CausalLmModel`] (supports BF16/Q8/Q4
/// teachers without ever materializing `[S, V_teacher]` logits) (`clade:DES-545` §4.1).
pub struct OnlineChunkedTeacher<B: PrimBackend + TrainBackend> {
    device: Device<B>,
    teacher: CausalLmModel<B>,
    distill_ops: SharedDistillOps<B>,
    scratch: crate::full::TeacherForwardScratch<B>,
    softcap: f32,
    renormalize_topk: bool,
}

impl<B: PrimBackend + TrainBackend> std::fmt::Debug for OnlineChunkedTeacher<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnlineChunkedTeacher")
            .field("vocab_size", &self.teacher.config.vocab_size)
            .field("layers", &self.teacher.config.num_hidden_layers)
            .field("softcap", &self.softcap)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> OnlineChunkedTeacher<B> {
    /// Creates an online 1 MiB chunked teacher wrapping `teacher`.
    ///
    /// # Errors
    /// Propagates shader library loading errors.
    pub fn new(
        device: Device<B>,
        teacher: CausalLmModel<B>,
        softcap: f32,
        renormalize_topk: bool,
    ) -> Result<Self> {
        let distill_ops = teacher.dev.load_distill_ops()?;
        let scratch = crate::full::TeacherForwardScratch::allocate(
            teacher.dev.as_ref(),
            &teacher.config,
            128,
        )?;
        Ok(Self {
            device,
            teacher,
            distill_ops,
            scratch,
            softcap,
            renormalize_topk,
        })
    }
}

impl<B: PrimBackend + TrainBackend> TeacherProvider<B> for OnlineChunkedTeacher<B> {
    fn topk_logprobs(
        &mut self,
        input_ids: &[u32],
        cu_seqlens: &[u32],
        top_k: usize,
        temperature: f32,
        vocab_map: Option<&VocabIndexMap>,
    ) -> Result<TeacherTopKBatch<B>> {
        let mut owned_examples = Vec::new();
        if cu_seqlens.len() >= 2 {
            for win in cu_seqlens.windows(2) {
                let st = win[0] as usize;
                let en = win[1] as usize;
                if en > st && en <= input_ids.len() {
                    let slice = input_ids[st..en].to_vec();
                    let targets = vec![0_u32; slice.len()];
                    owned_examples.push(CausalExample {
                        input_ids: slice,
                        targets,
                    });
                }
            }
        } else {
            owned_examples.push(CausalExample {
                input_ids: input_ids.to_vec(),
                targets: vec![0_u32; input_ids.len()],
            });
        }
        let ex_refs: Vec<&CausalExample> = owned_examples.iter().collect();
        let extracted = crate::full::extract_teacher_topk_with_scratch_1mib(
            &self.teacher,
            &self.distill_ops,
            &mut self.scratch,
            &ex_refs,
            top_k,
            temperature,
            self.softcap,
            self.renormalize_topk,
            vocab_map,
        )?;

        let s = extracted.seq_len;
        let k = extracted.top_k;
        let mut raw_ids = vec![0_u8; s * k * 4];
        let mut raw_probs = vec![0_u8; s * k * 4];
        self.teacher
            .dev
            .read_device_bytes_at(&extracted.topk_ids, 0, &mut raw_ids)?;
        self.teacher
            .dev
            .read_device_bytes_at(&extracted.topk_probs, 0, &mut raw_probs)?;

        #[allow(clippy::cast_possible_wrap)]
        let ids_i32: Vec<i32> = raw_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| {
                let u = u32::from_le_bytes(c);
                if u == DISTILL_IGNORE_ID { -1 } else { u as i32 }
            })
            .collect();
        let lps: Vec<f32> = ids_i32
            .iter()
            .zip(raw_probs.as_chunks::<4>().0.iter())
            .map(|(&id, &c)| {
                if id < 0 {
                    -1e9_f32
                } else {
                    let p = f32::from_le_bytes(c);
                    p.max(1e-30).ln()
                }
            })
            .collect();

        let topk_ids = Tensor::from_slice_i32(&self.device, &ids_i32, [s, k])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let topk_logprobs = Tensor::from_slice_f32(&self.device, &lps, [s, k])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let mut metrics = BTreeMap::new();
        metrics.insert("teacher_tokens".to_owned(), s as f64);
        Ok(TeacherTopKBatch {
            topk_ids,
            topk_logprobs,
            temperature,
            metrics,
        })
    }
}

/// Composable sparse Top-K KL divergence loss term (`clade:DES-545` §4.1, `clade:RES-316`)
/// operating on `ctx.logits`, `ctx.teacher_topk_ids` (`I32 [N, K]`), and `ctx.teacher_topk_probs`
/// (`F32 [N, K]`) with optional `(K+1)`-bucket residual mass KL, generic [`SubspaceWeightTable`],
/// and Hinton `T^2` scaling.
#[derive(Debug, Clone)]
pub struct ChunkedTopkKdLoss {
    /// Composite loss weight.
    pub weight: f32,
    /// Distillation temperature `T > 0`.
    pub temperature: f32,
    /// Optional logit softcapping (`<= 0.0` disables).
    pub softcap: f32,
    /// Multiply KL loss by `T^2`.
    pub scale_by_t2: bool,
    /// Optional generic token subspace weights.
    pub subspace_weights: Option<SubspaceWeightTable>,
    /// Include the `(K+1)`-th residual probability bucket (`p_rest = 1 - sum_k p_k`) when
    /// computing forward KL over unnormalized Top-K teacher probabilities. When teacher Top-K
    /// probabilities already sum to `1.0`, `p_t_rest = 0.0` and the residual term vanishes
    /// cleanly.
    pub include_rest_bucket: bool,
}

impl Default for ChunkedTopkKdLoss {
    fn default() -> Self {
        Self {
            weight: 1.0,
            temperature: 2.0,
            softcap: 0.0,
            scale_by_t2: true,
            subspace_weights: None,
            include_rest_bucket: true,
        }
    }
}

impl<B: PrimBackend> LossTerm<B> for ChunkedTopkKdLoss {
    fn name(&self) -> &'static str {
        "chunked_topk_kd"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let logits_in = ctx
            .logits
            .ok_or_else(|| LmTrainError::Config("ChunkedTopkKdLoss requires ctx.logits".into()))?;
        let tids = ctx.teacher_topk_ids.ok_or_else(|| {
            LmTrainError::Config("ChunkedTopkKdLoss requires ctx.teacher_topk_ids".into())
        })?;
        let tprobs = ctx.teacher_topk_probs.ok_or_else(|| {
            LmTrainError::Config("ChunkedTopkKdLoss requires ctx.teacher_topk_probs".into())
        })?;
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "ChunkedTopkKdLoss temperature must be > 0, got {}",
                self.temperature
            )));
        }

        let dev = logits_in.device();
        let vocab = *logits_in.dims().last().unwrap_or(&0);
        let logits = if self.softcap > 0.0 {
            logits_in
                .mul_scalar(1.0 / self.softcap)
                .map_err(map_ag)?
                .tanh()
                .map_err(map_ag)?
                .mul_scalar(self.softcap)
                .map_err(map_ag)?
        } else {
            logits_in.clone()
        };
        let scaled = logits.mul_scalar(1.0 / self.temperature).map_err(map_ag)?;
        let student_logp = scaled.log_softmax(-1).map_err(map_ag)?;
        let gathered_student_lp = student_logp.gather(-1, tids).map_err(map_ag)?;

        // Build O(N * K) valid-token / subspace weight masks directly on device without ever
        // materializing a `[..., vocab]` broadcast tensor (`-1`/OOB indices always map to 0.0).
        let pt_var = Variable::constant(tprobs.clone());
        let tids_flat = tids
            .reshape([tids.numel()])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let make_valid_mask = || -> Result<Variable<B>> {
            if vocab < (1_usize << 24) {
                let tids_f32 = tids
                    .to_dtype(DType::F32)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                let zero_t = Tensor::from_slice_f32(dev, &[0.0_f32], [1])
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                let vocab_t = Tensor::from_slice_f32(dev, &[vocab as f32], [1])
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                let in_bounds = tids_f32
                    .ge(&zero_t)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?
                    .mul(
                        &tids_f32
                            .lt(&vocab_t)
                            .map_err(|e| LmTrainError::Config(e.to_string()))?,
                    )
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                Ok(Variable::constant(in_bounds))
            } else {
                let ones_1d = Tensor::ones(dev, [vocab], DType::F32)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                let mask = ones_1d
                    .index_select(0, &tids_flat)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?
                    .reshape(tids.dims())
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                Ok(Variable::constant(mask))
            }
        };
        let gathered_w = match &self.subspace_weights {
            Some(tbl) => {
                let w_vec = tbl.materialize_weights(vocab)?;
                let w_1d = Tensor::from_slice_f32(dev, &w_vec, [vocab])
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                let gathered = w_1d
                    .index_select(0, &tids_flat)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?
                    .reshape(tids.dims())
                    .map_err(|e| LmTrainError::Config(e.to_string()))?;
                Variable::constant(gathered)
            }
            None => make_valid_mask()?,
        };
        let weighted_pt = pt_var.mul(&gathered_w).map_err(map_ag)?;

        let log_pt = Variable::constant(
            tprobs
                .clamp(1e-30, 1.0)
                .map_err(|e| LmTrainError::Config(e.to_string()))?
                .log()
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let diff = log_pt.sub(&gathered_student_lp).map_err(map_ag)?;
        let mut per_token = weighted_pt
            .mul(&diff)
            .map_err(map_ag)?
            .sum_dim(-1, false)
            .map_err(map_ag)?;

        if self.include_rest_bucket {
            // Exact (K+1)-bucket residual mass KL: p_t_rest * (log(p_t_rest) - log(p_s_rest)).
            // Uses a pure validity mask (1 for in-vocab IDs, 0 for `-1`/OOB) so residual mass
            // reflects true probability mass even when `subspace_weights` rescales top-K tokens.
            let valid_mask = if self.subspace_weights.is_some() {
                make_valid_mask()?
            } else {
                gathered_w
            };
            let pt_sum = pt_var
                .mul(&valid_mask)
                .map_err(map_ag)?
                .sum_dim(-1, false)
                .map_err(map_ag)?;
            let pt_rest = pt_sum
                .mul_scalar(-1.0)
                .map_err(map_ag)?
                .add_scalar(1.0)
                .map_err(map_ag)?
                .clamp(0.0, 1.0)
                .map_err(map_ag)?;
            let log_pt_rest = pt_rest
                .clamp(1e-12, 1.0)
                .map_err(map_ag)?
                .log()
                .map_err(map_ag)?;

            let ps_sum = gathered_student_lp
                .exp()
                .map_err(map_ag)?
                .mul(&valid_mask)
                .map_err(map_ag)?
                .sum_dim(-1, false)
                .map_err(map_ag)?;
            let ps_rest = ps_sum
                .mul_scalar(-1.0)
                .map_err(map_ag)?
                .add_scalar(1.0)
                .map_err(map_ag)?
                .clamp(1e-12, 1.0)
                .map_err(map_ag)?;
            let log_ps_rest = ps_rest.log().map_err(map_ag)?;

            let mut rest_kl = pt_rest
                .mul(&log_pt_rest.sub(&log_ps_rest).map_err(map_ag)?)
                .map_err(map_ag)?;
            if let Some(ref tbl) = self.subspace_weights
                && (tbl.default_weight - 1.0).abs() > f32::EPSILON
            {
                rest_kl = rest_kl.mul_scalar(tbl.default_weight).map_err(map_ag)?;
            }
            per_token = per_token.add(&rest_kl).map_err(map_ag)?;
        }
        let mean_kl = if let Some(sw) = ctx.sample_weights {
            let sw_v = Variable::constant(sw.clone());
            let denom = Variable::constant(
                sw.sum_all()
                    .map_err(|e| LmTrainError::Config(e.to_string()))?
                    .clamp(1e-8, f32::MAX)
                    .map_err(|e| LmTrainError::Config(e.to_string()))?,
            );
            per_token
                .mul(&sw_v)
                .map_err(map_ag)?
                .sum_all()
                .map_err(map_ag)?
                .div(&denom)
                .map_err(map_ag)?
        } else {
            per_token.mean_all().map_err(map_ag)?
        };
        let t_mult = if self.scale_by_t2 {
            self.temperature * self.temperature
        } else {
            1.0
        };
        let raw_loss = mean_kl.mul_scalar(t_mult).map_err(map_ag)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Composable Anchor Self-KL loss term (`clade:DES-545` §4.1): constrains active student policy
/// log-probabilities toward a frozen initial-snapshot distribution (`ctx.anchor_topk_ids` /
/// `ctx.anchor_topk_probs` or `ctx.chosen_logps` vs `ctx.ref_chosen_logps`) to prevent
/// catastrophic forgetting during continual fine-tuning or distillation.
#[derive(Debug, Clone)]
pub struct AnchorSelfKlLoss {
    /// Composite loss weight (beta).
    pub weight: f32,
    /// Temperature for anchor KL (default `1.0`).
    pub temperature: f32,
}

impl Default for AnchorSelfKlLoss {
    fn default() -> Self {
        Self {
            weight: 0.1,
            temperature: 1.0,
        }
    }
}

impl<B: PrimBackend> LossTerm<B> for AnchorSelfKlLoss {
    fn name(&self) -> &'static str {
        "anchor_self_kl"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        // Path 1: Sparse Top-K Self-KL when `logits` + `anchor_topk_*` are provided
        if let (Some(logits), Some(aids), Some(aprobs)) =
            (ctx.logits, ctx.anchor_topk_ids, ctx.anchor_topk_probs)
        {
            let inner = ChunkedTopkKdLoss {
                weight: self.weight,
                temperature: self.temperature,
                softcap: 0.0,
                scale_by_t2: false,
                subspace_weights: None,
                include_rest_bucket: true,
            };
            let sub_ctx = LossContext {
                logits: Some(logits),
                teacher_topk_ids: Some(aids),
                teacher_topk_probs: Some(aprobs),
                sample_weights: ctx.sample_weights,
                ..LossContext::default()
            };
            return inner.compute(&sub_ctx);
        }
        // Path 2: Unbiased Schulman k3 sequence-level Self-KL from `chosen_logps` &
        // `ref_chosen_logps`
        let logp = ctx.chosen_logps.ok_or_else(|| {
            LmTrainError::Config(
                "AnchorSelfKlLoss requires either (logits, anchor_topk_ids, anchor_topk_probs) or \
                 (chosen_logps, ref_chosen_logps)"
                    .into(),
            )
        })?;
        let ref_logp = ctx.ref_chosen_logps.ok_or_else(|| {
            LmTrainError::Config("AnchorSelfKlLoss requires ctx.ref_chosen_logps".into())
        })?;
        let log_ratio = ref_logp.sub(logp).map_err(map_ag)?;
        let ratio = log_ratio.exp().map_err(map_ag)?;
        let ones = Variable::constant(
            Tensor::ones(logp.device(), logp.dims(), DType::F32)
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        // k3 estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0
        let raw_loss = ratio
            .sub(&log_ratio)
            .map_err(map_ag)?
            .sub(&ones)
            .map_err(map_ag)?
            .mean_all()
            .map_err(map_ag)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;

    fn make_cpu_dev() -> Result<Device<CpuContext>> {
        let backend = Arc::new(CpuContext::new());
        Device::new(backend).map_err(|e| LmTrainError::Config(e.to_string()))
    }

    #[test]
    fn test_should_compute_exact_k_plus_1_rest_bucket_kl_and_grad() -> Result<()> {
        let dev = make_cpu_dev()?;
        // V = 5, K = 2 unnormalized teacher distribution: [0.4, 0.3, 0.1, 0.1, 0.1]
        // Top-2 are tokens 0 and 1 (sum = 0.7), residual bucket mass = 0.3.
        let t_logits = [
            0.4_f32.ln(),
            0.3_f32.ln(),
            0.1_f32.ln(),
            0.1_f32.ln(),
            0.1_f32.ln(),
        ];
        let tids = Tensor::from_slice_i32(&dev, &[0, 1], [1, 2])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let tprobs = Tensor::from_slice_f32(&dev, &[0.4, 0.3], [1, 2])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;

        // 1. Exact minimum at P_s == P_t: (K+1)-bucket KL must be 0.0 with zero gradient
        let logits_exact = Variable::param(
            Tensor::from_slice_f32(&dev, &t_logits, [1, 5])
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let loss_rest = ChunkedTopkKdLoss {
            weight: 1.0,
            temperature: 1.0,
            softcap: 0.0,
            scale_by_t2: false,
            subspace_weights: None,
            include_rest_bucket: true,
        };
        let ctx_exact = LossContext {
            logits: Some(&logits_exact),
            teacher_topk_ids: Some(&tids),
            teacher_topk_probs: Some(&tprobs),
            ..LossContext::default()
        };
        let out_exact = loss_rest.compute(&ctx_exact)?;
        let val_exact = out_exact
            .raw_loss
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
        assert!(
            val_exact.abs() < 1e-6,
            "exact-match (K+1)-bucket KL should be 0, got {val_exact}"
        );
        out_exact.weighted_loss.backward().map_err(map_ag)?;
        let grad_exact = logits_exact
            .grad()
            .ok_or_else(|| LmTrainError::Config("missing grad".into()))?
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        for (i, &g) in grad_exact.iter().enumerate() {
            assert!(g.abs() < 1e-5, "exact-match grad[{i}] should be 0, got {g}");
        }

        // 2. Non-matching student logits: verify exact value & finite-difference gradient
        let s_raw = [0.2_f32, -0.5, 0.8, -0.1, 0.4];
        let logits_s = Variable::param(
            Tensor::from_slice_f32(&dev, &s_raw, [1, 5])
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let ctx_s = LossContext {
            logits: Some(&logits_s),
            teacher_topk_ids: Some(&tids),
            teacher_topk_probs: Some(&tprobs),
            ..LossContext::default()
        };
        let out_s = loss_rest.compute(&ctx_s)?;
        let got_loss = out_s
            .raw_loss
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?[0];

        // Analytical (K+1)-bucket KL reference
        let max_l = s_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = s_raw.iter().map(|&x| (x - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let ps: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
        let ps_rest = (1.0 - ps[0] - ps[1]).max(1e-12);
        let expected_kl = 0.4 * (0.4_f32.ln() - ps[0].ln())
            + 0.3 * (0.3_f32.ln() - ps[1].ln())
            + 0.3 * (0.3_f32.ln() - ps_rest.ln());
        assert!(
            (got_loss - expected_kl).abs() < 1e-5,
            "got {got_loss}, expected {expected_kl}"
        );

        out_s.weighted_loss.backward().map_err(map_ag)?;
        let grad_s = logits_s
            .grad()
            .ok_or_else(|| LmTrainError::Config("missing grad".into()))?
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?;

        let eps = 1e-3_f32;
        for i in 0..5 {
            let mut plus = s_raw;
            let mut minus = s_raw;
            plus[i] += eps;
            minus[i] -= eps;
            let lp = Variable::constant(
                Tensor::from_slice_f32(&dev, &plus, [1, 5])
                    .map_err(|e| LmTrainError::Config(e.to_string()))?,
            );
            let lm = Variable::constant(
                Tensor::from_slice_f32(&dev, &minus, [1, 5])
                    .map_err(|e| LmTrainError::Config(e.to_string()))?,
            );
            let vp = loss_rest
                .compute(&LossContext {
                    logits: Some(&lp),
                    teacher_topk_ids: Some(&tids),
                    teacher_topk_probs: Some(&tprobs),
                    ..LossContext::default()
                })?
                .raw_loss
                .data()
                .to_vec_f32()
                .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
            let vm = loss_rest
                .compute(&LossContext {
                    logits: Some(&lm),
                    teacher_topk_ids: Some(&tids),
                    teacher_topk_probs: Some(&tprobs),
                    ..LossContext::default()
                })?
                .raw_loss
                .data()
                .to_vec_f32()
                .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
            let fd = (vp - vm) / (2.0 * eps);
            assert!(
                (grad_s[i] - fd).abs() < 2e-3,
                "grad mismatch at [{i}]: autograd={}, fd={fd}",
                grad_s[i]
            );
        }

        // 3. Normalized teacher probabilities (sum == 1.0) => identical to
        //    include_rest_bucket=false
        let tprobs_norm = Tensor::from_slice_f32(&dev, &[0.6, 0.4], [1, 2])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let logits_n = Variable::constant(
            Tensor::from_slice_f32(&dev, &s_raw, [1, 5])
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let loss_no_rest = ChunkedTopkKdLoss {
            include_rest_bucket: false,
            ..loss_rest.clone()
        };
        let v_with = loss_rest
            .compute(&LossContext {
                logits: Some(&logits_n),
                teacher_topk_ids: Some(&tids),
                teacher_topk_probs: Some(&tprobs_norm),
                ..LossContext::default()
            })?
            .raw_loss
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
        let v_without = loss_no_rest
            .compute(&LossContext {
                logits: Some(&logits_n),
                teacher_topk_ids: Some(&tids),
                teacher_topk_probs: Some(&tprobs_norm),
                ..LossContext::default()
            })?
            .raw_loss
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
        assert!(
            (v_with - v_without).abs() < 1e-6,
            "normalized top-K must match: with={v_with}, without={v_without}"
        );

        // 4. `-1` and OOB (`>= vocab`) slots must mask to 0 without allocating `[N, vocab]`, in
        //    BOTH `subspace_weights: None` and `Some(...)` modes.
        let tids_pad = Tensor::from_slice_i32(&dev, &[0, -1, 5, 999], [1, 4])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let tprobs_pad = Tensor::from_slice_f32(&dev, &[0.4, 0.2, 0.2, 0.2], [1, 4])
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let v_pad = loss_rest
            .compute(&LossContext {
                logits: Some(&logits_n),
                teacher_topk_ids: Some(&tids_pad),
                teacher_topk_probs: Some(&tprobs_pad),
                ..LossContext::default()
            })?
            .raw_loss
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
        let ps_rest_pad = (1.0 - ps[0]).max(1e-12);
        let expected_pad =
            0.4 * (0.4_f32.ln() - ps[0].ln()) + 0.6 * (0.6_f32.ln() - ps_rest_pad.ln());
        assert!(
            v_pad.is_finite() && (v_pad - expected_pad).abs() < 1e-5,
            "padded/OOB slot mismatch: got {v_pad}, expected {expected_pad}"
        );

        let loss_subspace = ChunkedTopkKdLoss {
            subspace_weights: Some(SubspaceWeightTable {
                default_weight: 1.0,
                groups: vec![crate::composable::SubspaceWeightGroup {
                    name: "g0".to_owned(),
                    token_ids: vec![0],
                    weight: 2.0,
                }],
            }),
            ..loss_rest
        };
        let v_sub = loss_subspace
            .compute(&LossContext {
                logits: Some(&logits_n),
                teacher_topk_ids: Some(&tids_pad),
                teacher_topk_probs: Some(&tprobs_pad),
                ..LossContext::default()
            })?
            .raw_loss
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(e.to_string()))?[0];
        let expected_sub =
            2.0 * 0.4 * (0.4_f32.ln() - ps[0].ln()) + 0.6 * (0.6_f32.ln() - ps_rest_pad.ln());
        assert!(
            v_sub.is_finite() && (v_sub - expected_sub).abs() < 1e-5,
            "subspace padded/OOB slot mismatch: got {v_sub}, expected {expected_sub}"
        );
        Ok(())
    }
}
