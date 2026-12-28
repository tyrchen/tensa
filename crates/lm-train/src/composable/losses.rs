//! Composable, domain-agnostic training loss terms (`clade:DES-545` §4.1, `clade:PLAN-125`
//! PR-2.1).
//!
//! All loss terms operate directly on `tensa_autograd::Variable<B>` tensors with zero D2H host
//! synchronizations during forward/backward and can be arbitrarily combined via
//! [`CompositeLoss`].
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fmt};

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    alignment::{kto_loss, orpo_loss, simpo_loss},
    error::{LmTrainError, Result},
};

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

/// Inputs passed to [`LossTerm::compute`] for one forward micro-batch.
#[derive(Debug)]
pub struct LossContext<'a, B: PrimBackend> {
    /// Sequence/token logits `[N, V]` when materialized (optional for chunked/logprob-only terms).
    pub logits: Option<&'a Variable<B>>,
    /// Per-token or per-sequence target indices `I32 [N]` (optional).
    pub targets: Option<&'a Tensor<B>>,
    /// Pre-computed log-sum-exp `logsumexp(logits, dim=-1)` `[N]` (zero-extra-memory reuse from
    /// Apple CCE Pass 1 for [`LogZAnchorLoss`]).
    pub log_z: Option<&'a Variable<B>>,
    /// Chosen sequence log-probabilities `[B]` (for DPO / SimPO / ORPO / pairwise margin).
    pub chosen_logps: Option<&'a Variable<B>>,
    /// Rejected sequence log-probabilities `[B]` (for DPO / SimPO / ORPO / pairwise margin).
    pub rejected_logps: Option<&'a Variable<B>>,
    /// Reference chosen sequence log-probabilities `[B]` (for DPO / KTO).
    pub ref_chosen_logps: Option<&'a Variable<B>>,
    /// Reference rejected sequence log-probabilities `[B]` (for DPO).
    pub ref_rejected_logps: Option<&'a Variable<B>>,
    /// Chosen response NLL scalar or `[B]` vector (for ORPO / NLL-anchored DPO).
    pub chosen_nll: Option<&'a Variable<B>>,
    /// Optional per-example positive weights `[B]` (for [`WeightedDpoLoss`] /
    /// [`PairwiseMarginLoss`]).
    pub sample_weights: Option<&'a Tensor<B>>,
    /// Binary desirability mask `[B]` (`1.0` = desirable, `0.0` = undesirable, for [`KtoLoss`]).
    pub is_desirable: Option<&'a Tensor<B>>,
    /// Optional positive/negative scalar scores `[B]` for general pairwise ranking margin.
    pub pos_scores: Option<&'a Variable<B>>,
    /// Optional negative scalar scores `[B]` for general pairwise ranking margin.
    pub neg_scores: Option<&'a Variable<B>>,
    /// Sparse Top-K teacher token IDs `I32 [N, K]` (for [`super::ChunkedTopkKdLoss`]).
    pub teacher_topk_ids: Option<&'a Tensor<B>>,
    /// Sparse Top-K teacher probabilities `F32 [N, K]` (for [`super::ChunkedTopkKdLoss`]).
    pub teacher_topk_probs: Option<&'a Tensor<B>>,
    /// Sparse Top-K frozen reference token IDs `I32 [N, K]` (for [`super::AnchorSelfKlLoss`]).
    pub anchor_topk_ids: Option<&'a Tensor<B>>,
    /// Sparse Top-K frozen reference probabilities `F32 [N, K]` (for [`super::AnchorSelfKlLoss`]).
    pub anchor_topk_probs: Option<&'a Tensor<B>>,
}

impl<B: PrimBackend> Default for LossContext<'_, B> {
    fn default() -> Self {
        Self {
            logits: None,
            targets: None,
            log_z: None,
            chosen_logps: None,
            rejected_logps: None,
            ref_chosen_logps: None,
            ref_rejected_logps: None,
            chosen_nll: None,
            sample_weights: None,
            is_desirable: None,
            pos_scores: None,
            neg_scores: None,
            teacher_topk_ids: None,
            teacher_topk_probs: None,
            anchor_topk_ids: None,
            anchor_topk_probs: None,
        }
    }
}

/// Output returned by [`LossTerm::compute`].
#[derive(Debug)]
pub struct LossOutput<B: PrimBackend> {
    /// Differentiable scalar loss (already multiplied by [`LossTerm::weight`]).
    pub weighted_loss: Variable<B>,
    /// Unweighted differentiable scalar loss for per-term telemetry logging.
    pub raw_loss: Variable<B>,
    /// Additional scalar telemetry variables (evaluated lazily on logging steps).
    pub extras: BTreeMap<String, Variable<B>>,
}

/// Unified composable loss term interface (`clade:DES-545` §4.1).
pub trait LossTerm<B: PrimBackend>: Send + Sync + fmt::Debug {
    /// Stable telemetry name for this loss term.
    fn name(&self) -> &'static str;

    /// Non-negative linear combination weight.
    fn weight(&self) -> f32;

    /// Computes differentiable loss from `ctx` with zero host synchronization.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if required inputs are missing from `ctx` or on shape
    /// mismatch.
    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>>;
}

/// Standard Cross-Entropy SFT loss with optional `label_smoothing` and `final_logit_softcapping`.
#[derive(Debug, Clone)]
pub struct SftCceLoss {
    /// Loss weight in composite sum.
    pub weight: f32,
    /// Optional label smoothing factor in `[0, 1)`.
    pub label_smoothing: f32,
    /// Optional Gemma-style logit softcap (`<= 0.0` disables).
    pub softcap: f32,
}

impl Default for SftCceLoss {
    fn default() -> Self {
        Self {
            weight: 1.0,
            label_smoothing: 0.0,
            softcap: 0.0,
        }
    }
}

impl<B: PrimBackend> LossTerm<B> for SftCceLoss {
    fn name(&self) -> &'static str {
        "sft_cce"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let logits_in = ctx
            .logits
            .ok_or_else(|| LmTrainError::Config("SftCceLoss requires ctx.logits".to_owned()))?;
        let targets = ctx
            .targets
            .ok_or_else(|| LmTrainError::Config("SftCceLoss requires ctx.targets".to_owned()))?;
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
        if !self.label_smoothing.is_finite() || !(0.0..1.0).contains(&self.label_smoothing) {
            return Err(LmTrainError::Config(format!(
                "SftCceLoss label_smoothing must be in [0, 1), got {}",
                self.label_smoothing
            )));
        }
        let nll = tensa_optim::cross_entropy(&logits, targets)
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        let raw_loss = if self.label_smoothing > 0.0 {
            let log_probs = logits.log_softmax(-1).map_err(map_ag)?;
            let smooth = log_probs
                .mean_dim(-1, false)
                .map_err(map_ag)?
                .neg()
                .map_err(map_ag)?
                .mean_all()
                .map_err(map_ag)?;
            let a = nll.mul_scalar(1.0 - self.label_smoothing).map_err(map_ag)?;
            let b = smooth.mul_scalar(self.label_smoothing).map_err(map_ag)?;
            a.add(&b).map_err(map_ag)?
        } else {
            nll
        };
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Partition-function (`log Z`) anchor loss: `mean((logsumexp(logits, -1) - target_c)^2)`
/// (`clade:DES-545` §4.1).
///
/// Reuses `ctx.log_z` directly when supplied by Apple CCE Pass 1 (zero extra memory), or computes
/// `logsumexp(ctx.logits, -1)` on device when materialized logits are provided.
#[derive(Debug, Clone)]
pub struct LogZAnchorLoss {
    /// Loss weight in composite sum.
    pub weight: f32,
    /// Target constant `c` (standard `0.0` for PaLM / Z-loss stabilization).
    pub target_c: f32,
}

impl LogZAnchorLoss {
    /// Creates a [`LogZAnchorLoss`] with `weight` and `target_c`.
    #[must_use]
    pub const fn new(weight: f32, target_c: f32) -> Self {
        Self { weight, target_c }
    }
}

impl<B: PrimBackend> LossTerm<B> for LogZAnchorLoss {
    fn name(&self) -> &'static str {
        "log_z_anchor"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let log_z = if let Some(lz) = ctx.log_z {
            lz.clone()
        } else if let Some(logits) = ctx.logits {
            // Stable on-device logsumexp(x) = m + log(sum(exp(x - m)))
            let max_v = logits.data().max_dim(-1, true)?;
            let shifted = logits
                .sub(&Variable::constant(max_v.clone()))
                .map_err(map_ag)?;
            let sum_exp = shifted
                .exp()
                .map_err(map_ag)?
                .sum_dim(-1, true)
                .map_err(map_ag)?;
            sum_exp
                .log()
                .map_err(map_ag)?
                .add(&Variable::constant(max_v))
                .map_err(map_ag)?
                .squeeze(Some(-1))
                .map_err(map_ag)?
        } else {
            return Err(LmTrainError::Config(
                "LogZAnchorLoss requires ctx.log_z or ctx.logits".to_owned(),
            ));
        };
        let diff = if self.target_c != 0.0 {
            log_z.add_scalar(-self.target_c).map_err(map_ag)?
        } else {
            log_z
        };
        let raw_loss = diff.square().map_err(map_ag)?.mean_all().map_err(map_ag)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Generic pairwise hinge margin ranking loss: `mean(w_i * relu(margin - (s_pos - s_neg)))`
/// (`clade:DES-545` §4.1).
#[derive(Debug, Clone)]
pub struct PairwiseMarginLoss {
    /// Loss weight in composite sum.
    pub weight: f32,
    /// Ranking margin (`>= 0.0`).
    pub margin: f32,
}

impl PairwiseMarginLoss {
    /// Creates a [`PairwiseMarginLoss`] with `weight` and hinge `margin`.
    #[must_use]
    pub const fn new(weight: f32, margin: f32) -> Self {
        Self { weight, margin }
    }
}

impl<B: PrimBackend> LossTerm<B> for PairwiseMarginLoss {
    fn name(&self) -> &'static str {
        "pairwise_margin"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let pos = ctx.pos_scores.or(ctx.chosen_logps).ok_or_else(|| {
            LmTrainError::Config(
                "PairwiseMarginLoss requires ctx.pos_scores or ctx.chosen_logps".to_owned(),
            )
        })?;
        let neg = ctx.neg_scores.or(ctx.rejected_logps).ok_or_else(|| {
            LmTrainError::Config(
                "PairwiseMarginLoss requires ctx.neg_scores or ctx.rejected_logps".to_owned(),
            )
        })?;
        let diff = pos.sub(neg).map_err(map_ag)?;
        let hinge = diff
            .affine(-1.0, self.margin)
            .map_err(map_ag)?
            .relu()
            .map_err(map_ag)?;
        let raw_loss = apply_optional_sample_weights(&hinge, ctx.sample_weights)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Weighted & NLL-Anchored Direct Preference Optimization (`DPO`) loss (`clade:DES-545` §4.1):
/// `L = mean(w_i * softplus(-beta * ((pi_c - ref_c) - (pi_r - ref_r)))) + nll_anchor_weight *
/// nll_c`.
#[derive(Debug, Clone)]
pub struct WeightedDpoLoss {
    /// Loss weight in composite sum.
    pub weight: f32,
    /// DPO inverse temperature `beta`.
    pub beta: f32,
    /// Optional NLL anchor coefficient on chosen responses (`0.0` = standard DPO).
    pub nll_anchor_weight: f32,
}

impl WeightedDpoLoss {
    /// Creates a [`WeightedDpoLoss`].
    #[must_use]
    pub const fn new(weight: f32, beta: f32, nll_anchor_weight: f32) -> Self {
        Self {
            weight,
            beta,
            nll_anchor_weight,
        }
    }
}

impl<B: PrimBackend> LossTerm<B> for WeightedDpoLoss {
    fn name(&self) -> &'static str {
        "weighted_dpo"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let pi_c = ctx.chosen_logps.ok_or_else(|| {
            LmTrainError::Config("WeightedDpoLoss requires ctx.chosen_logps".to_owned())
        })?;
        let pi_r = ctx.rejected_logps.ok_or_else(|| {
            LmTrainError::Config("WeightedDpoLoss requires ctx.rejected_logps".to_owned())
        })?;
        let ref_c = ctx.ref_chosen_logps.ok_or_else(|| {
            LmTrainError::Config("WeightedDpoLoss requires ctx.ref_chosen_logps".to_owned())
        })?;
        let ref_r = ctx.ref_rejected_logps.ok_or_else(|| {
            LmTrainError::Config("WeightedDpoLoss requires ctx.ref_rejected_logps".to_owned())
        })?;
        let margin = pi_c
            .sub(ref_c)
            .map_err(map_ag)?
            .sub(&pi_r.sub(ref_r).map_err(map_ag)?)
            .map_err(map_ag)?;
        let per_ex = margin
            .mul_scalar(-self.beta)
            .map_err(map_ag)?
            .softplus()
            .map_err(map_ag)?;
        let mut raw_loss = apply_optional_sample_weights(&per_ex, ctx.sample_weights)?;
        if self.nll_anchor_weight > 0.0 {
            let nll_c = ctx.chosen_nll.ok_or_else(|| {
                LmTrainError::Config(
                    "WeightedDpoLoss with nll_anchor_weight > 0 requires ctx.chosen_nll".to_owned(),
                )
            })?;
            let nll_scalar = nll_c.mean_all().map_err(map_ag)?;
            raw_loss = raw_loss
                .add(
                    &nll_scalar
                        .mul_scalar(self.nll_anchor_weight)
                        .map_err(map_ag)?,
                )
                .map_err(map_ag)?;
        }
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Composable wrapper over [`crate::alignment::simpo_loss`].
#[derive(Debug, Clone)]
pub struct SimPoLoss {
    /// Loss weight.
    pub weight: f32,
    /// SimPO `beta`.
    pub beta: f32,
    /// SimPO target margin `gamma`.
    pub gamma: f32,
}

impl<B: PrimBackend> LossTerm<B> for SimPoLoss {
    fn name(&self) -> &'static str {
        "simpo"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let c = ctx.chosen_logps.ok_or_else(|| {
            LmTrainError::Config("SimPoLoss requires ctx.chosen_logps".to_owned())
        })?;
        let r = ctx.rejected_logps.ok_or_else(|| {
            LmTrainError::Config("SimPoLoss requires ctx.rejected_logps".to_owned())
        })?;
        let raw_loss = simpo_loss(c, r, self.beta, self.gamma)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Composable wrapper over [`crate::alignment::orpo_loss`].
#[derive(Debug, Clone)]
pub struct OrpoLoss {
    /// Loss weight.
    pub weight: f32,
    /// Odds-ratio weight `lambda_or`.
    pub lambda_or: f32,
}

impl<B: PrimBackend> LossTerm<B> for OrpoLoss {
    fn name(&self) -> &'static str {
        "orpo"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let nll = ctx
            .chosen_nll
            .ok_or_else(|| LmTrainError::Config("OrpoLoss requires ctx.chosen_nll".to_owned()))?
            .mean_all()
            .map_err(map_ag)?;
        let c = ctx
            .chosen_logps
            .ok_or_else(|| LmTrainError::Config("OrpoLoss requires ctx.chosen_logps".to_owned()))?;
        let r = ctx.rejected_logps.ok_or_else(|| {
            LmTrainError::Config("OrpoLoss requires ctx.rejected_logps".to_owned())
        })?;
        let raw_loss = orpo_loss(&nll, c, r, self.lambda_or)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Composable wrapper over [`crate::alignment::kto_loss`].
#[derive(Debug, Clone)]
pub struct KtoLoss {
    /// Loss weight.
    pub weight: f32,
    /// KTO inverse temperature `beta`.
    pub beta: f32,
    /// Desirable weight `lambda_d`.
    pub lambda_d: f32,
    /// Undesirable weight `lambda_u`.
    pub lambda_u: f32,
}

impl<B: PrimBackend> LossTerm<B> for KtoLoss {
    fn name(&self) -> &'static str {
        "kto"
    }

    fn weight(&self) -> f32 {
        self.weight
    }

    fn compute(&self, ctx: &LossContext<'_, B>) -> Result<LossOutput<B>> {
        let pi = ctx
            .chosen_logps
            .ok_or_else(|| LmTrainError::Config("KtoLoss requires ctx.chosen_logps".to_owned()))?;
        let rf = ctx.ref_chosen_logps.ok_or_else(|| {
            LmTrainError::Config("KtoLoss requires ctx.ref_chosen_logps".to_owned())
        })?;
        let mask = ctx
            .is_desirable
            .ok_or_else(|| LmTrainError::Config("KtoLoss requires ctx.is_desirable".to_owned()))?;
        let raw_loss = kto_loss(pi, rf, mask, self.beta, self.lambda_d, self.lambda_u)?;
        let weighted_loss = raw_loss.mul_scalar(self.weight).map_err(map_ag)?;
        Ok(LossOutput {
            weighted_loss,
            raw_loss,
            extras: BTreeMap::new(),
        })
    }
}

/// Weighted linear combination of arbitrary [`LossTerm`]s evaluated in a single autograd graph
/// with zero host syncs.
#[derive(Debug, Default)]
pub struct CompositeLoss<B: PrimBackend> {
    terms: Vec<Box<dyn LossTerm<B>>>,
}

impl<B: PrimBackend> CompositeLoss<B> {
    /// Creates an empty [`CompositeLoss`].
    #[must_use]
    pub fn new() -> Self {
        Self { terms: Vec::new() }
    }

    /// Appends a loss term.
    pub fn push(&mut self, term: Box<dyn LossTerm<B>>) {
        self.terms.push(term);
    }

    /// Evaluates all terms and returns `(total_loss, per_term_raw_losses)`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if empty or if any term fails.
    #[allow(clippy::type_complexity)]
    pub fn compute(
        &self,
        ctx: &LossContext<'_, B>,
    ) -> Result<(Variable<B>, BTreeMap<String, Variable<B>>)> {
        if self.terms.is_empty() {
            return Err(LmTrainError::Config(
                "CompositeLoss requires at least one LossTerm".to_owned(),
            ));
        }
        let mut total: Option<Variable<B>> = None;
        let mut breakdown = BTreeMap::new();
        for (idx, term) in self.terms.iter().enumerate() {
            let out = term.compute(ctx)?;
            let base_key = term.name().to_owned();
            let key = if breakdown.contains_key(&base_key) {
                format!("{base_key}#{idx}")
            } else {
                base_key
            };
            breakdown.insert(key, out.raw_loss);
            total = Some(match total {
                None => out.weighted_loss,
                Some(acc) => acc.add(&out.weighted_loss).map_err(map_ag)?,
            });
        }
        let total_var = total.ok_or_else(|| {
            LmTrainError::Config("CompositeLoss produced no loss term".to_owned())
        })?;
        Ok((total_var, breakdown))
    }
}

fn apply_optional_sample_weights<B: PrimBackend>(
    per_ex: &Variable<B>,
    sample_weights: Option<&Tensor<B>>,
) -> Result<Variable<B>> {
    if let Some(w) = sample_weights {
        let w_f32 = if w.dtype() == DType::F32 {
            w.clone()
        } else {
            w.to_dtype(DType::F32)?
        };
        let w_sum = w_f32.sum_all()?.clamp(1e-8, f32::MAX)?;
        let w_norm = w_f32.div(&w_sum)?;
        per_ex
            .mul(&Variable::constant(w_norm))
            .map_err(map_ag)?
            .sum_all()
            .map_err(map_ag)
    } else {
        per_ex.mean_all().map_err(map_ag)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_core::{SyncAuditGuard, SyncAuditMode};
    use tensa_cpu::CpuContext;
    use tensa_tensor::Device;

    use super::*;

    #[test]
    fn test_should_compose_sft_logz_and_pairwise_margin_zero_sync() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let logits = Variable::new(
            Tensor::from_slice_f32(&dev, &[1.2, -0.4, 0.3, 0.8, -0.5, 1.5, 0.2, -0.1], [2, 4])?,
            true,
        );
        let targets = Tensor::from_slice_i32(&dev, &[0, 1], [2])?;
        let pos = Variable::new(Tensor::from_slice_f32(&dev, &[0.8, 0.2], [2])?, true);
        let neg = Variable::new(Tensor::from_slice_f32(&dev, &[0.5, 0.6], [2])?, true);
        let weights = Tensor::from_slice_f32(&dev, &[1.0, 3.0], [2])?;

        let mut comp = CompositeLoss::new();
        comp.push(Box::new(SftCceLoss {
            weight: 1.0,
            label_smoothing: 0.1,
            softcap: 30.0,
        }));
        comp.push(Box::new(LogZAnchorLoss::new(1e-3, 0.0)));
        comp.push(Box::new(PairwiseMarginLoss::new(0.5, 0.5)));

        let ctx = LossContext {
            logits: Some(&logits),
            targets: Some(&targets),
            pos_scores: Some(&pos),
            neg_scores: Some(&neg),
            sample_weights: Some(&weights),
            ..Default::default()
        };

        // Verify LogZAnchor + PairwiseMargin execute with strictly zero D2H syncs.
        {
            let mut zs_comp = CompositeLoss::new();
            zs_comp.push(Box::new(LogZAnchorLoss::new(1e-3, 0.0)));
            zs_comp.push(Box::new(PairwiseMarginLoss::new(0.5, 0.5)));
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let (zs_loss, _) = zs_comp.compute(&ctx)?;
            zs_loss.backward().map_err(map_ag)?;
            audit.assert_zero_syncs()?;
        }

        // Verify full SftCce + LogZAnchor + PairwiseMargin composition produces finite loss &
        // grads.
        logits.zero_grad();
        pos.zero_grad();
        neg.zero_grad();
        let (total, breakdown) = comp.compute(&ctx)?;
        assert_eq!(breakdown.len(), 3);
        total.backward().map_err(map_ag)?;
        let v = total.data().item_f32()?;
        assert!(v.is_finite() && v > 0.0);
        assert!(logits.grad().is_some());
        assert!(pos.grad().is_some());
        assert!(neg.grad().is_some());
        Ok(())
    }

    #[test]
    fn test_should_compute_weighted_nll_dpo_simpo_orpo_kto_zero_sync() -> Result<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        let pi_c = Variable::new(Tensor::from_slice_f32(&dev, &[-1.0, -0.8], [2])?, true);
        let pi_r = Variable::new(Tensor::from_slice_f32(&dev, &[-1.5, -1.2], [2])?, true);
        let ref_c = Variable::constant(Tensor::from_slice_f32(&dev, &[-1.1, -0.9], [2])?);
        let ref_r = Variable::constant(Tensor::from_slice_f32(&dev, &[-1.4, -1.1], [2])?);
        let nll_c = Variable::new(Tensor::from_slice_f32(&dev, &[1.0, 0.8], [2])?, true);
        let desirable = Tensor::from_slice_f32(&dev, &[1.0, 0.0], [2])?;

        let ctx = LossContext {
            chosen_logps: Some(&pi_c),
            rejected_logps: Some(&pi_r),
            ref_chosen_logps: Some(&ref_c),
            ref_rejected_logps: Some(&ref_r),
            chosen_nll: Some(&nll_c),
            is_desirable: Some(&desirable),
            ..Default::default()
        };

        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let l1 = WeightedDpoLoss::new(1.0, 0.1, 0.05).compute(&ctx)?;
        let l2 = SimPoLoss {
            weight: 1.0,
            beta: 2.0,
            gamma: 0.5,
        }
        .compute(&ctx)?;
        let l3 = OrpoLoss {
            weight: 1.0,
            lambda_or: 0.1,
        }
        .compute(&ctx)?;
        let l4 = KtoLoss {
            weight: 1.0,
            beta: 0.1,
            lambda_d: 1.0,
            lambda_u: 1.0,
        }
        .compute(&ctx)?;
        let combined = l1
            .weighted_loss
            .add(&l2.weighted_loss)
            .map_err(map_ag)?
            .add(&l3.weighted_loss)
            .map_err(map_ag)?
            .add(&l4.weighted_loss)
            .map_err(map_ag)?;
        combined.backward().map_err(map_ag)?;
        audit.assert_zero_syncs()?;
        drop(audit);
        assert!(combined.data().item_f32()?.is_finite());
        Ok(())
    }
}
