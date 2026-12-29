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

/// Composable sparse Top-K KL divergence loss term (`clade:DES-545` §4.1) operating on
/// `ctx.logits`, `ctx.teacher_topk_ids` (`I32 [N, K]`), and `ctx.teacher_topk_probs` (`F32 [N, K]`)
/// with optional generic [`SubspaceWeightTable`] and Hinton `T^2` scaling.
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
}

impl Default for ChunkedTopkKdLoss {
    fn default() -> Self {
        Self {
            weight: 1.0,
            temperature: 2.0,
            softcap: 0.0,
            scale_by_t2: true,
            subspace_weights: None,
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

        // Gather valid-token / subspace weights for arbitrary rank `[..., K]` (zeros `-1`/OOB
        // unmapped slots cleanly in BOTH `subspace_weights.is_some()` and `None` modes!)
        let pt_var = Variable::constant(tprobs.clone());
        let tids_rank = tids.rank();
        let mut init_shape = vec![1_usize; tids_rank];
        init_shape[tids_rank - 1] = vocab;
        let mut bcast_shape = tids.dims().to_vec();
        bcast_shape[tids_rank - 1] = vocab;
        let w_vec = match &self.subspace_weights {
            Some(tbl) => tbl.materialize_weights(vocab)?,
            None => vec![1.0_f32; vocab],
        };
        let w_t = Tensor::from_slice_f32(dev, &w_vec, init_shape)
            .map_err(|e| LmTrainError::Config(e.to_string()))?
            .broadcast_to(&bcast_shape)
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let gathered_w = Variable::constant(
            w_t.gather(-1, tids)
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let weighted_pt = pt_var.mul(&gathered_w).map_err(map_ag)?;

        let log_pt = Variable::constant(
            tprobs
                .clamp(1e-30, 1.0)
                .map_err(|e| LmTrainError::Config(e.to_string()))?
                .log()
                .map_err(|e| LmTrainError::Config(e.to_string()))?,
        );
        let diff = log_pt.sub(&gathered_student_lp).map_err(map_ag)?;
        let per_token = weighted_pt
            .mul(&diff)
            .map_err(map_ag)?
            .sum_dim(-1, false)
            .map_err(map_ag)?;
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
