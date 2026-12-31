//! Single-process zero-copy RL / GRPO / RLOO trainer for Gemma 4 Strands Decider v2
//! (`clade:DES-466`, Phase 3).
//!
//! # Architecture & First-Principles Advantages
//!
//! Traditional post-training RL stacks maintain 2–3 separate copies of the base model (rollout
//! engine, actor, frozen reference policy) and pay repeated weight-sync latency every step.
//! Here, ONE GPU-resident [`LoraTrainer`] serves all three roles with zero copies and zero sync:
//!
//! 1. **Rollout policy $\pi_\theta$**: evaluates `W + s * B @ A` directly on GPU.
//! 2. **Reference policy $\pi_{\text{ref}}$**: calls [`LoraTrainer::forward_base_reference`]
//!    (`apply_lora = false`), reusing the exact frozen base weights on GPU (**0 extra VRAM**).
//! 3. **Shared-prompt single-backward GRPO / RLOO**: because all $G$ sampled actions on prompt $x$
//!    share one readout logit vector $z \in \mathbb{R}^V$ ($V \le 255$), the combined clipped GRPO
//!    surrogate + exact full-distribution analytical KL + entropy bonus gradient $\partial
//!    \mathcal{L} / \partial z$ is evaluated analytically in FP64 in `< 2 us`, and all $G$ rollouts
//!    backpropagate through all 35 layers in **ONE** backward pass!
//! 4. **Zero-variance exact expected-reward mode**: when a verifier/cost matrix can score all $V$
//!    options cheaply, [`RlTrainer::step_batch_exact`] directly differentiates the exact
//!    expectation $\mathbb{E}_{a \sim \pi_\theta}[R(x, a)] - \beta_{\text{KL}}
//!    D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) + \beta_{\text{ent}} H(\pi_\theta)$ with zero
//!    Monte Carlo variance.
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests;
mod trainer;

pub use trainer::RlTrainer;

use crate::{
    error::{Result, StrandsDeciderError},
    lora_train::OptimStepStats,
};

/// advantages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdvantageMode {
    /// Standard GRPO: `(r_g - mean) / (std + eps)`. Zeroes out unanimous groups (`std < 1e-8`).
    /// Note that dividing by `std` equalizes gradient magnitude across prompts with different
    /// reward scales.
    GrpoNormalized,
    /// Leave-One-Out (RLOO): `r_g - mean_{j != g}(r_j) = (G / (G - 1)) * (r_g - mean)`.
    /// Unbiased and preserves asymmetric reward-scale differences across prompts.
    Rloo,
    /// Unnormalized group-mean centering (Dr. GRPO style): `r_g - mean`.
    /// Preserves exact reward-scale ratios across prompts (critical for asymmetric cost matrices).
    RawCentered,
}

/// Configuration for [`RlTrainer`].
#[derive(Debug, Clone)]
pub struct RlConfig {
    /// Number of sampled rollouts `G` per prompt for [`RlTrainer::step_batch`] (must be `>= 2`).
    pub group_size: usize,
    /// PPO / GRPO lower importance-ratio clip epsilon (`1 - clip_eps_low`).
    pub clip_eps_low: f32,
    /// PPO / GRPO upper importance-ratio clip epsilon (`1 + clip_eps_high`).
    pub clip_eps_high: f32,
    /// Weight $\beta_{\text{KL}}$ on exact analytical forward KL $D_{\text{KL}}(\pi_\theta \|
    /// \pi_{\text{ref}})$.
    pub kl_coef: f32,
    /// Weight $\beta_{\text{ent}}$ on entropy bonus $-\beta_{\text{ent}} H(\pi_\theta)$.
    pub entropy_coef: f32,
    /// Number of PPO/GRPO policy-update epochs per collected rollout batch (`>= 1`).
    pub ppo_epochs: usize,
    /// Advantage estimation method.
    pub advantage_mode: AdvantageMode,
    /// Optional policy temperature override. When `None`, uses
    /// `model.config.decision.temperature`.
    pub policy_temperature: Option<f32>,
    /// Deterministic PRNG seed for reproducible rollout sampling.
    pub seed: u64,
}

impl Default for RlConfig {
    fn default() -> Self {
        Self {
            group_size: 8,
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_coef: 0.05,
            entropy_coef: 0.0,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            policy_temperature: None,
            seed: 42,
        }
    }
}

/// A group of `G` sampled rollouts collected from a single prompt under $\pi_{\text{old}}$.
#[derive(Debug, Clone)]
pub struct RolloutGroup {
    /// Sampled option indices in `0..num_options`, length `G`.
    pub actions: Vec<usize>,
    /// Behavior-policy log-probabilities $\log \pi_{\text{old}}(a_g \mid x)$, length `G`.
    pub old_log_probs: Vec<f32>,
    /// Scalar rewards returned by the verifier for each sampled action, length `G`.
    pub rewards: Vec<f32>,
    /// Computed per-rollout advantages, length `G`.
    pub advantages: Vec<f32>,
    /// Full-distribution reference log-probabilities $\log \pi_{\text{ref}}(\cdot \mid x)$, length
    /// `V`.
    pub ref_log_probs: Vec<f32>,
}

/// Output of [`grpo_loss_and_grad`] or [`exact_expected_reward_loss_and_grad`].
#[derive(Debug, Clone)]
pub struct GrpoGradOutput {
    /// Total scalar loss (`pg_loss + kl_coef * kl - entropy_coef * entropy`).
    pub total_loss: f64,
    /// Surrogate policy-gradient loss (or `-expected_reward` in exact mode).
    pub pg_loss: f64,
    /// Exact full-distribution forward KL $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ (`>=
    /// 0`).
    pub kl: f64,
    /// Exact policy entropy $H(\pi_\theta)$ in nats (`>= 0`).
    pub entropy: f64,
    /// Fraction of rollouts clipped by the PPO/GRPO ratio guard (`0.0` in exact mode).
    pub clip_fraction: f64,
    /// Mean importance ratio $\frac{1}{G} \sum_g \rho_g$ (`1.0` in exact mode).
    pub mean_ratio: f64,
    /// Exact gradient w.r.t. raw (pre-softcap, pre-temperature) readout logits, length `V`.
    pub d_logits_raw: Vec<f32>,
}

/// Aggregate diagnostics for one [`RlTrainer::step_batch`] or [`RlTrainer::step_batch_exact`]
/// update.
#[derive(Debug, Clone)]
pub struct RlBatchStats {
    /// Mean reward across all prompts/rollouts in the batch.
    pub mean_reward: f64,
    /// Mean total loss across the final PPO epoch.
    pub mean_loss: f64,
    /// Mean exact analytical KL $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ across the final
    /// PPO epoch.
    pub mean_kl: f64,
    /// Mean policy entropy $H(\pi_\theta)$ across the final PPO epoch.
    pub mean_entropy: f64,
    /// Mean PPO clip fraction across all PPO epochs.
    pub clip_fraction: f64,
    /// Mean importance ratio across all PPO epochs.
    pub mean_ratio: f64,
    /// Optimizer statistics from the final PPO epoch step.
    pub optim: OptimStepStats,
}

/// Computes exact log-probabilities $\log \pi(\cdot \mid x)$ and probabilities $\pi(\cdot \mid x)$
/// from raw readout logits after Gemma 4 softcapping and temperature scaling, in FP64.
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] if `raw_logits` is empty or `temperature <= 0`.
pub fn policy_log_probs_f64(
    raw_logits: &[f32],
    softcap: f32,
    temperature: f32,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    if raw_logits.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "raw_logits must be non-empty".to_owned(),
        ));
    }
    if !(temperature.is_finite() && temperature > 0.0) {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "policy temperature must be finite and > 0, got {temperature}"
        )));
    }
    let tau = f64::from(softcap);
    let inv_t = 1.0 / f64::from(temperature);

    let mut scaled = Vec::with_capacity(raw_logits.len());
    let mut deriv = Vec::with_capacity(raw_logits.len());
    let mut max_s = f64::NEG_INFINITY;
    for &z_f32 in raw_logits {
        let z = f64::from(z_f32);
        let (s, ds_dz) = if tau > 0.0 {
            let th = (z / tau).tanh();
            ((tau * th) * inv_t, (1.0 - th * th) * inv_t)
        } else {
            (z * inv_t, inv_t)
        };
        if s > max_s {
            max_s = s;
        }
        scaled.push(s);
        deriv.push(ds_dz);
    }

    let mut sum_exp = 0.0_f64;
    let mut exps = Vec::with_capacity(scaled.len());
    for &s in &scaled {
        let e = (s - max_s).exp();
        sum_exp += e;
        exps.push(e);
    }
    let log_z = max_s + sum_exp.ln();
    let probs: Vec<f64> = exps.into_iter().map(|e| e / sum_exp).collect();
    let log_probs: Vec<f64> = scaled.into_iter().map(|s| s - log_z).collect();
    Ok((probs, log_probs, deriv))
}

/// Computes group advantages according to [`AdvantageMode`].
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn compute_advantages(rewards: &[f32], mode: AdvantageMode) -> Vec<f32> {
    let g = rewards.len();
    if g == 0 {
        return Vec::new();
    }
    if g == 1 {
        return vec![0.0];
    }
    let mean = rewards.iter().map(|&r| f64::from(r)).sum::<f64>() / (g as f64);
    match mode {
        AdvantageMode::RawCentered => rewards
            .iter()
            .map(|&r| (f64::from(r) - mean) as f32)
            .collect(),
        AdvantageMode::Rloo => {
            let scale = (g as f64) / ((g - 1) as f64);
            rewards
                .iter()
                .map(|&r| ((f64::from(r) - mean) * scale) as f32)
                .collect()
        }
        AdvantageMode::GrpoNormalized => {
            let var = rewards
                .iter()
                .map(|&r| {
                    let d = f64::from(r) - mean;
                    d * d
                })
                .sum::<f64>()
                / (g as f64);
            let std = var.sqrt();
            if std < 1e-8 {
                vec![0.0; g]
            } else {
                rewards
                    .iter()
                    .map(|&r| ((f64::from(r) - mean) / (std + 1e-8)) as f32)
                    .collect()
            }
        }
    }
}

/// Computes the exact analytical loss and raw-logit gradient for shared-prompt clipped GRPO/PPO
/// surrogate + exact full-distribution forward KL + entropy bonus, all in FP64.
///
/// The returned `d_logits_raw` is scaled by `loss_weight` (e.g. `1.0 / batch_size`) so callers can
/// accumulate across a mini-batch before calling [`LoraTrainer::optim_step`].
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] on mismatched lengths or out-of-range actions.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub fn grpo_loss_and_grad(
    raw_logits: &[f32],
    ref_log_probs: &[f32],
    actions: &[usize],
    old_log_probs: &[f32],
    advantages: &[f32],
    softcap: f32,
    temperature: f32,
    clip_eps_low: f32,
    clip_eps_high: f32,
    kl_coef: f32,
    entropy_coef: f32,
    loss_weight: f32,
) -> Result<GrpoGradOutput> {
    let v = raw_logits.len();
    let g = actions.len();
    if ref_log_probs.len() != v {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "ref_log_probs len ({}) != vocab ({v})",
            ref_log_probs.len()
        )));
    }
    if g == 0 || old_log_probs.len() != g || advantages.len() != g {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "rollout arrays must be non-empty and equal length (actions={g}, old_lp={}, adv={})",
            old_log_probs.len(),
            advantages.len()
        )));
    }
    for &a in actions {
        if a >= v {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "rollout action {a} out of range 0..{v}"
            )));
        }
    }

    let (probs, log_probs, ds_dz) = policy_log_probs_f64(raw_logits, softcap, temperature)?;

    let eps_lo = 1.0 - f64::from(clip_eps_low);
    let eps_hi = 1.0 + f64::from(clip_eps_high);
    let inv_g = 1.0 / (g as f64);

    let mut pg_loss = 0.0_f64;
    let mut clipped_count = 0_usize;
    let mut ratio_sum = 0.0_f64;
    let mut action_w = vec![0.0_f64; v];
    let mut sum_w = 0.0_f64;

    for i in 0..g {
        let a = actions[i];
        let adv = f64::from(advantages[i]);
        let log_ratio = (log_probs[a] - f64::from(old_log_probs[i])).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        ratio_sum += ratio;

        let unclipped = ratio * adv;
        let clipped_ratio = ratio.clamp(eps_lo, eps_hi);
        let clipped = clipped_ratio * adv;

        if unclipped <= clipped {
            pg_loss -= inv_g * unclipped;
            // Active branch: derivative w.r.t. log_probs[a] is -inv_g * ratio * adv
            if adv != 0.0 {
                let w = -inv_g * ratio * adv;
                action_w[a] += w;
                sum_w += w;
            }
        } else {
            pg_loss -= inv_g * clipped;
            clipped_count += 1;
        }
    }

    // Exact analytical forward KL: D_KL(p || q) = sum_v p_v (log p_v - log q_v)
    let mut kl = 0.0_f64;
    let mut entropy = 0.0_f64;
    for i in 0..v {
        kl += probs[i] * (log_probs[i] - f64::from(ref_log_probs[i]));
        entropy -= probs[i] * log_probs[i];
    }

    let kl_c = f64::from(kl_coef);
    let ent_c = f64::from(entropy_coef);
    let lw = f64::from(loss_weight);
    let total_loss = pg_loss + kl_c * kl - ent_c * entropy;

    let mut d_logits_raw = Vec::with_capacity(v);
    for i in 0..v {
        let g_pg = action_w[i] - probs[i] * sum_w;
        let g_kl = probs[i] * ((log_probs[i] - f64::from(ref_log_probs[i])) - kl);
        let g_ent = ent_c * probs[i] * (log_probs[i] + entropy);
        let g_s = g_pg + kl_c * g_kl + g_ent;
        d_logits_raw.push((lw * g_s * ds_dz[i]) as f32);
    }

    Ok(GrpoGradOutput {
        total_loss,
        pg_loss,
        kl,
        entropy,
        clip_fraction: (clipped_count as f64) * inv_g,
        mean_ratio: ratio_sum * inv_g,
        d_logits_raw,
    })
}

/// Computes the exact zero-variance expected-reward RL loss and raw-logit gradient when rewards
/// `option_rewards[0..V]` are available for all `V` options:
///
/// $$\mathcal{L}(z) = -\sum_{v=0}^{V-1} p_v R_v + \beta_{\text{KL}} D_{\text{KL}}(p \| q) -
/// \beta_{\text{ent}} H(p)$$
///
/// This is the exact analytical $G \to \infty$ limit of RLOO / REINFORCE with zero Monte Carlo
/// variance.
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] on length mismatches or invalid temperature.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn exact_expected_reward_loss_and_grad(
    raw_logits: &[f32],
    ref_log_probs: &[f32],
    option_rewards: &[f32],
    softcap: f32,
    temperature: f32,
    kl_coef: f32,
    entropy_coef: f32,
    loss_weight: f32,
) -> Result<GrpoGradOutput> {
    let v = raw_logits.len();
    if ref_log_probs.len() != v || option_rewards.len() != v {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "ref_log_probs ({}) and option_rewards ({}) must match vocab ({v})",
            ref_log_probs.len(),
            option_rewards.len()
        )));
    }
    let (probs, log_probs, ds_dz) = policy_log_probs_f64(raw_logits, softcap, temperature)?;

    let mut exp_reward = 0.0_f64;
    let mut kl = 0.0_f64;
    let mut entropy = 0.0_f64;
    for i in 0..v {
        exp_reward += probs[i] * f64::from(option_rewards[i]);
        kl += probs[i] * (log_probs[i] - f64::from(ref_log_probs[i]));
        entropy -= probs[i] * log_probs[i];
    }

    let pg_loss = -exp_reward;
    let kl_c = f64::from(kl_coef);
    let ent_c = f64::from(entropy_coef);
    let lw = f64::from(loss_weight);
    let total_loss = pg_loss + kl_c * kl - ent_c * entropy;

    let mut d_logits_raw = Vec::with_capacity(v);
    for i in 0..v {
        let g_pg = -probs[i] * (f64::from(option_rewards[i]) - exp_reward);
        let g_kl = probs[i] * ((log_probs[i] - f64::from(ref_log_probs[i])) - kl);
        let g_ent = ent_c * probs[i] * (log_probs[i] + entropy);
        let g_s = g_pg + kl_c * g_kl + g_ent;
        d_logits_raw.push((lw * g_s * ds_dz[i]) as f32);
    }

    Ok(GrpoGradOutput {
        total_loss,
        pg_loss,
        kl,
        entropy,
        clip_fraction: 0.0,
        mean_ratio: 1.0,
        d_logits_raw,
    })
}

/// Deterministic SplitMix64 PRNG for reproducible RL rollouts.
#[derive(Debug, Clone)]
pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    pub(super) const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    pub(super) fn sample_categorical(&mut self, probs: &[f64]) -> usize {
        let u = self.next_f64();
        let mut cdf = 0.0_f64;
        for (idx, &p) in probs.iter().enumerate() {
            cdf += p;
            if u < cdf {
                return idx;
            }
        }
        probs.len().saturating_sub(1)
    }
}
