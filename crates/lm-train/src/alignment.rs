//! Complete Post-Training Preference Alignment (`SimPO`, `ORPO`, `KTO`), Bradley-Terry
//! [`RewardModel`], Clipped `PPO` Actor-Critic, and Logit + Feature Knowledge Distillation
//! (`clade:DES-497`, M4-PR1).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::Variable;
use tensa_nn::{Linear, Module, Parameter, join_prefix};
use tensa_optim::kl_div_loss;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::{LmTrainError, Result};

/// Reference-free length-normalized **SimPO** loss (Meng et al., 2024):
/// `-mean(log_sigmoid(beta * (avg_logp_chosen - avg_logp_rejected) - gamma))`.
///
/// # Errors
/// Propagates autograd errors.
pub fn simpo_loss<B: PrimBackend>(
    chosen_avg_logps: &Variable<B>,
    rejected_avg_logps: &Variable<B>,
    beta: f32,
    gamma: f32,
) -> Result<Variable<B>> {
    let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
    let margin = chosen_avg_logps
        .sub(rejected_avg_logps)
        .map_err(map_ag)?
        .affine(beta, -gamma)
        .map_err(map_ag)?;
    // -log(sigmoid(m)) = softplus(-m)
    margin
        .neg()
        .map_err(map_ag)?
        .softplus()
        .map_err(map_ag)?
        .mean_all()
        .map_err(map_ag)
}

/// Monolithic reference-free **ORPO** loss (Hong et al., 2024) combining SFT NLL on chosen
/// responses with log-odds preference ratio:
/// `L_orpo = nll_chosen + lambda_or * mean(softplus(-(log_odds_chosen - log_odds_rejected)))`.
///
/// # Errors
/// Propagates autograd errors.
pub fn orpo_loss<B: PrimBackend>(
    nll_chosen: &Variable<B>,
    chosen_avg_logps: &Variable<B>,
    rejected_avg_logps: &Variable<B>,
    lambda_or: f32,
) -> Result<Variable<B>> {
    let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
    // log_odds(p) = log_p - log(1 - exp(log_p))
    let log_odds = |lp: &Variable<B>| -> Result<Variable<B>> {
        let p = lp
            .clamp(-20.0, -1e-5)
            .map_err(map_ag)?
            .exp()
            .map_err(map_ag)?;
        let one_minus_p = p
            .affine(-1.0, 1.0)
            .map_err(map_ag)?
            .clamp(1e-6, 1.0)
            .map_err(map_ag)?;
        lp.sub(&one_minus_p.log().map_err(map_ag)?).map_err(map_ag)
    };
    let lo_c = log_odds(chosen_avg_logps)?;
    let lo_r = log_odds(rejected_avg_logps)?;
    let pref = lo_c
        .sub(&lo_r)
        .map_err(map_ag)?
        .neg()
        .map_err(map_ag)?
        .softplus()
        .map_err(map_ag)?
        .mean_all()
        .map_err(map_ag)?;
    nll_chosen
        .add(&pref.mul_scalar(lambda_or).map_err(map_ag)?)
        .map_err(map_ag)
}

/// **KTO** (Kahneman-Tversky Optimization, Ethayarajh et al., 2024) on unpaired binary feedback:
/// `is_desirable` is a `[N]` mask (`1.0` = desirable, `0.0` = undesirable).
///
/// # Errors
/// Propagates autograd errors.
pub fn kto_loss<B: PrimBackend>(
    policy_logps: &Variable<B>,
    ref_logps: &Variable<B>,
    is_desirable: &Tensor<B>,
    beta: f32,
    lambda_d: f32,
    lambda_u: f32,
) -> Result<Variable<B>> {
    let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
    let log_ratio = policy_logps.sub(ref_logps).map_err(map_ag)?;
    let z_ref = log_ratio
        .detach()
        .mean_all()
        .map_err(map_ag)?
        .relu()
        .map_err(map_ag)?;
    let r = log_ratio
        .sub(&z_ref)
        .map_err(map_ag)?
        .mul_scalar(beta)
        .map_err(map_ag)?;
    let loss_d = r
        .sigmoid()
        .map_err(map_ag)?
        .affine(-lambda_d, lambda_d)
        .map_err(map_ag)?;
    let loss_u = r
        .neg()
        .map_err(map_ag)?
        .sigmoid()
        .map_err(map_ag)?
        .affine(-lambda_u, lambda_u)
        .map_err(map_ag)?;
    loss_d
        .where_cond(is_desirable, &loss_u)
        .map_err(map_ag)?
        .mean_all()
        .map_err(map_ag)
}

/// Bradley-Terry pairwise Reward Model loss: `-mean(log_sigmoid(r_chosen - r_rejected - margin))`.
///
/// # Errors
/// Propagates autograd errors.
pub fn bradley_terry_reward_loss<B: PrimBackend>(
    r_chosen: &Variable<B>,
    r_rejected: &Variable<B>,
    margin: f32,
) -> Result<Variable<B>> {
    let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
    r_chosen
        .sub(r_rejected)
        .map_err(map_ag)?
        .sub_scalar(margin)
        .map_err(map_ag)?
        .neg()
        .map_err(map_ag)?
        .softplus()
        .map_err(map_ag)?
        .mean_all()
        .map_err(map_ag)
}

/// Scalar Reward / Value-Critic head on top of any LLM hidden representation `[B, S, D]` -> `[B]`.
#[derive(Debug, Clone)]
pub struct RewardModel<B: PrimBackend> {
    /// Linear score head `[1, hidden_size]`.
    pub score_head: Linear<B>,
}

impl<B: PrimBackend> RewardModel<B> {
    /// Creates a [`RewardModel`] score head for hidden width `hidden_size`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, hidden_size: usize) -> Result<Self> {
        let score_head = Linear::new(dev, hidden_size, 1, true)
            .map_err(|e| LmTrainError::Config(e.to_string()))?;
        Ok(Self { score_head })
    }

    /// Scores last-token (or pooled) hidden states `[B, D]` -> `[B]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, pooled_hidden: &Variable<B>) -> Result<Variable<B>> {
        self.score_head
            .forward(pooled_hidden)
            .map_err(|e| LmTrainError::Config(e.to_string()))?
            .squeeze(Some(-1))
            .map_err(|e| LmTrainError::Config(e.to_string()))
    }
}

impl<B: PrimBackend> Module<B> for RewardModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.score_head
            .named_parameters(&join_prefix(prefix, "score_head"), out);
    }
}

/// Output metrics of [`ppo_actor_critic_loss`].
#[derive(Debug)]
pub struct PpoMetrics<B: tensa_core::Backend> {
    /// Combined differentiable PPO objective `policy_loss + vf_coef * value_loss - ent_coef *
    /// entropy`.
    pub total_loss: Variable<B>,
    /// Clipped policy surrogate loss scalar.
    pub policy_loss: f32,
    /// Value critic MSE loss scalar.
    pub value_loss: f32,
}

/// Clipped Proximal Policy Optimization (PPO) Actor-Critic loss (Schulman et al., 2017):
/// `L = -mean(min(r * A, clip(r, 1-eps, 1+eps) * A)) + vf_coef * mse(V, R) - ent_coef * mean(H)`.
///
/// # Errors
/// Propagates autograd errors.
#[allow(clippy::too_many_arguments)]
pub fn ppo_actor_critic_loss<B: PrimBackend>(
    new_logps: &Variable<B>,
    old_logps: &Variable<B>,
    advantages: &Variable<B>,
    values: &Variable<B>,
    returns: &Variable<B>,
    entropies: &Variable<B>,
    clip_eps: f32,
    vf_coef: f32,
    ent_coef: f32,
) -> Result<PpoMetrics<B>> {
    let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
    let map_t = |e: tensa_tensor::TensorError| LmTrainError::Config(e.to_string());
    let ratio = new_logps
        .sub(old_logps)
        .map_err(map_ag)?
        .clamp(-10.0, 10.0)
        .map_err(map_ag)?
        .exp()
        .map_err(map_ag)?;
    let surr1 = ratio.mul(advantages).map_err(map_ag)?;
    let surr2 = ratio
        .clamp(1.0 - clip_eps, 1.0 + clip_eps)
        .map_err(map_ag)?
        .mul(advantages)
        .map_err(map_ag)?;
    let pol_loss = surr1
        .minimum(&surr2)
        .map_err(map_ag)?
        .mean_all()
        .map_err(map_ag)?
        .neg()
        .map_err(map_ag)?;
    let val_loss = values.mse_loss(returns).map_err(map_ag)?;
    let ent_bonus = entropies.mean_all().map_err(map_ag)?;
    let total = pol_loss
        .add(&val_loss.mul_scalar(vf_coef).map_err(map_ag)?)
        .map_err(map_ag)?
        .sub(&ent_bonus.mul_scalar(ent_coef).map_err(map_ag)?)
        .map_err(map_ag)?;
    Ok(PpoMetrics {
        policy_loss: pol_loss.data().item_f32().map_err(map_t)?,
        value_loss: val_loss.data().item_f32().map_err(map_t)?,
        total_loss: total,
    })
}

/// Configuration for Logit + Feature Knowledge Distillation.
#[derive(Debug, Clone, Copy)]
pub struct DistillationConfig {
    /// Softmax temperature `T` (KL loss multiplied by `T^2` per Hinton et al.).
    pub temperature: f32,
    /// Weight on KL logit distillation loss.
    pub alpha_kl: f32,
    /// Weight on hard-label cross-entropy loss.
    pub alpha_ce: f32,
    /// Weight on optional hidden-state feature MSE alignment.
    pub alpha_feat: f32,
}

impl Default for DistillationConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            alpha_kl: 0.7,
            alpha_ce: 0.3,
            alpha_feat: 0.1,
        }
    }
}

/// Combined Knowledge Distillation objective: temperature-scaled KL logit distillation + hard-label
/// cross-entropy + optional hidden-feature MSE alignment.
///
/// # Errors
/// Propagates shape/autograd errors.
pub fn distillation_loss<B: PrimBackend>(
    student_logits: &Variable<B>,
    teacher_logits: &Tensor<B>,
    targets: &Tensor<B>,
    student_hidden: Option<&Variable<B>>,
    teacher_hidden: Option<&Tensor<B>>,
    cfg: DistillationConfig,
) -> Result<Variable<B>> {
    let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
    let map_t = |e: tensa_tensor::TensorError| LmTrainError::Config(e.to_string());
    let map_opt = |e: tensa_optim::OptimError| LmTrainError::Config(e.to_string());

    let t = cfg.temperature.max(1e-4);
    let s_lsm = student_logits
        .div_scalar(t)
        .map_err(map_ag)?
        .log_softmax(-1)
        .map_err(map_ag)?;
    let t_probs = Variable::constant(
        teacher_logits
            .div_scalar(t)
            .map_err(map_t)?
            .softmax(-1)
            .map_err(map_t)?,
    );
    let kl = kl_div_loss(&s_lsm, &t_probs, 1e-7)
        .map_err(map_opt)?
        .mul_scalar(t * t * cfg.alpha_kl)
        .map_err(map_ag)?;
    let ce = student_logits
        .cross_entropy_logits(targets)
        .map_err(map_ag)?
        .mul_scalar(cfg.alpha_ce)
        .map_err(map_ag)?;
    let mut total = kl.add(&ce).map_err(map_ag)?;

    if let (Some(sh), Some(th)) = (student_hidden, teacher_hidden)
        && cfg.alpha_feat > 0.0
    {
        let feat_loss = sh
            .mse_loss(&Variable::constant(th.clone()))
            .map_err(map_ag)?
            .mul_scalar(cfg.alpha_feat)
            .map_err(map_ag)?;
        total = total.add(&feat_loss).map_err(map_ag)?;
    }
    Ok(total)
}
