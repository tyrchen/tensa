use std::collections::BTreeMap;

use tensa_autograd::{Variable, no_grad};
use tensa_core::amp::bump_autocast_epoch;
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{PrimBackend, Tensor};

use super::{
    config::{RerankerEpochMetrics, RerankerEvalMetrics, RerankerTrainConfig},
    data::TokenizedRerankerGroup,
    map_ag, map_opt, map_t,
    model::BidirectionalRerankerModel,
};
use crate::error::{LmTrainError, Result};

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
pub(super) fn compute_batched_listwise_loss<B: PrimBackend + TrainBackend>(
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
