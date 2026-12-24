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

use crate::{
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    lora_train::{LoraExample, LoraTrainer, OptimStepStats},
};

/// How per-prompt group rewards `[r_0, ..., r_{G-1}]` are converted into policy-gradient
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
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn sample_categorical(&mut self, probs: &[f64]) -> usize {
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

/// Single-process zero-copy RL / GRPO / RLOO trainer wrapping a GPU-resident [`LoraTrainer`].
#[derive(Debug)]
pub struct RlTrainer<B: StrandsDeciderBackend> {
    trainer: LoraTrainer<B>,
    config: RlConfig,
    rng: SplitMix64,
}

impl<B: StrandsDeciderBackend> RlTrainer<B> {
    /// Wraps an existing [`LoraTrainer`] for single-process zero-copy RL training.
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError::Config`] if `group_size < 2`, `ppo_epochs == 0`, or clip
    /// / KL parameters are invalid.
    pub fn new(trainer: LoraTrainer<B>, config: RlConfig) -> Result<Self> {
        if config.group_size < 2 {
            return Err(StrandsDeciderError::Config(format!(
                "RlConfig.group_size must be >= 2, got {}",
                config.group_size
            )));
        }
        if config.ppo_epochs == 0 {
            return Err(StrandsDeciderError::Config(
                "RlConfig.ppo_epochs must be >= 1".to_owned(),
            ));
        }
        if config.clip_eps_low < 0.0 || config.clip_eps_high < 0.0 {
            return Err(StrandsDeciderError::Config(
                "clip epsilons must be >= 0".to_owned(),
            ));
        }
        if config.kl_coef < 0.0 {
            return Err(StrandsDeciderError::Config(
                "kl_coef must be >= 0".to_owned(),
            ));
        }
        let rng = SplitMix64::new(config.seed);
        Ok(Self {
            trainer,
            config,
            rng,
        })
    }

    /// Borrows the underlying [`LoraTrainer`].
    #[must_use]
    pub const fn trainer(&self) -> &LoraTrainer<B> {
        &self.trainer
    }

    /// Mutably borrows the underlying [`LoraTrainer`] (e.g. for evaluation or PEFT export).
    pub const fn trainer_mut(&mut self) -> &mut LoraTrainer<B> {
        &mut self.trainer
    }

    /// Consumes the RL wrapper and returns the trained [`LoraTrainer`].
    #[must_use]
    pub fn into_trainer(self) -> LoraTrainer<B> {
        self.trainer
    }

    /// Active RL configuration.
    #[must_use]
    pub const fn config(&self) -> &RlConfig {
        &self.config
    }

    fn policy_params(&self) -> (f32, f32) {
        let dec = &self.trainer.model().config.decision;
        let temp = self.config.policy_temperature.unwrap_or(dec.temperature);
        (dec.final_logit_softcapping, temp)
    }

    /// Computes exact reference log-probabilities $\log \pi_{\text{ref}}(\cdot \mid x)$ for a
    /// dataset once using zero-copy [`LoraTrainer::forward_base_reference_batch`] (base weights
    /// only, zero extra GPU memory, packed micro-batching for high throughput).
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or validation errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn precompute_ref_logprobs(&mut self, examples: &[LoraExample]) -> Result<Vec<Vec<f32>>> {
        let (softcap, temp) = self.policy_params();
        let mut out = Vec::with_capacity(examples.len());
        let mut i = 0_usize;
        while i < examples.len() {
            let v_opts = examples[i].num_options;
            let mut end = (i + 1).min(examples.len());
            while end < examples.len() && end - i < 8 && examples[end].num_options == v_opts {
                end += 1;
            }
            let chunk: Vec<&LoraExample> = examples[i..end].iter().collect();
            let evs = self.trainer.forward_base_reference_batch(&chunk)?;
            for ev in evs {
                let (_, lp, _) = policy_log_probs_f64(&ev.raw_logits, softcap, temp)?;
                out.push(lp.into_iter().map(|v| v as f32).collect());
            }
            i = end;
        }
        Ok(out)
    }

    /// Samples a group of `G` actions from the current policy $\pi_\theta(\cdot \mid x)$ in ONE
    /// GPU forward pass and scores them with `reward_fn(action)`.
    ///
    /// If `cached_ref_log_probs` is `None`, automatically computes $\log \pi_{\text{ref}}(\cdot
    /// \mid x)$ via zero-copy [`LoraTrainer::forward_base_reference`].
    ///
    /// # Errors
    ///
    /// Propagates GPU execution or validation errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn sample_group<F>(
        &mut self,
        ex: &LoraExample,
        cached_ref_log_probs: Option<&[f32]>,
        mut reward_fn: F,
    ) -> Result<RolloutGroup>
    where
        F: FnMut(usize) -> f32,
    {
        let (softcap, temp) = self.policy_params();
        let ref_log_probs = if let Some(cached) = cached_ref_log_probs {
            cached.to_vec()
        } else {
            let ev_ref = self.trainer.forward_base_reference(ex)?;
            let (_, lp_ref, _) = policy_log_probs_f64(&ev_ref.raw_logits, softcap, temp)?;
            lp_ref.into_iter().map(|v| v as f32).collect()
        };

        let ev = self.trainer.forward_example(ex)?;
        let (probs, log_probs, _) = policy_log_probs_f64(&ev.raw_logits, softcap, temp)?;

        let g = self.config.group_size;
        let mut actions = Vec::with_capacity(g);
        let mut old_log_probs = Vec::with_capacity(g);
        let mut rewards = Vec::with_capacity(g);
        for _ in 0..g {
            let a = self.rng.sample_categorical(&probs);
            actions.push(a);
            old_log_probs.push(log_probs[a] as f32);
            rewards.push(reward_fn(a));
        }
        let advantages = compute_advantages(&rewards, self.config.advantage_mode);

        Ok(RolloutGroup {
            actions,
            old_log_probs,
            rewards,
            advantages,
            ref_log_probs,
        })
    }

    /// Runs one complete on-policy GRPO / RLOO mini-batch step:
    ///
    /// 1. Collects `G` rollouts per prompt under $\pi_{\text{old}}$ using packed varlen
    ///    [`LoraTrainer::forward_batch`] (and zero-copy base reference if `cached_ref_log_probs` is
    ///    not provided).
    /// 2. Runs `ppo_epochs` policy-update passes where ALL `G` rollouts of each prompt fold into
    ///    packed [`LoraTrainer::forward_backward_custom_batch`] updates, followed by
    ///    [`LoraTrainer::optim_step`].
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn step_batch<F>(
        &mut self,
        batch: &[&LoraExample],
        cached_ref_log_probs: Option<&[&[f32]]>,
        lr: f32,
        mut reward_fn: F,
    ) -> Result<RlBatchStats>
    where
        F: FnMut(usize, usize) -> f32,
    {
        if batch.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "RL batch must be non-empty".to_owned(),
            ));
        }
        if let Some(refs) = cached_ref_log_probs
            && refs.len() != batch.len()
        {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "cached_ref_log_probs len ({}) != batch len ({})",
                refs.len(),
                batch.len()
            )));
        }

        let (softcap, temp) = self.policy_params();
        let all_same_vocab = batch.iter().all(|e| e.num_options == batch[0].num_options);

        // Stage 1: Packed rollout collection under current policy pi_old (chunked <= 8 for bounded
        // scratch VRAM)
        const RL_MICRO_BATCH: usize = 8;
        let mut groups = Vec::with_capacity(batch.len());
        let mut reward_sum = 0.0_f64;
        let mut reward_count = 0_usize;
        if all_same_vocab && batch.len() > 1 {
            let g = self.config.group_size;
            let mut base_idx = 0_usize;
            for chunk in batch.chunks(RL_MICRO_BATCH) {
                let owned_refs = if cached_ref_log_probs.is_none() {
                    let ref_evs = self.trainer.forward_base_reference_batch(chunk)?;
                    let mut v = Vec::with_capacity(chunk.len());
                    for ev in ref_evs {
                        let (_, lp, _) = policy_log_probs_f64(&ev.raw_logits, softcap, temp)?;
                        v.push(lp.into_iter().map(|x| x as f32).collect::<Vec<f32>>());
                    }
                    v
                } else {
                    Vec::new()
                };
                let evs = self.trainer.forward_batch(chunk)?;
                for (ci, ev) in evs.into_iter().enumerate() {
                    let bi = base_idx + ci;
                    let (probs, log_probs, _) =
                        policy_log_probs_f64(&ev.raw_logits, softcap, temp)?;
                    let mut actions = Vec::with_capacity(g);
                    let mut old_log_probs = Vec::with_capacity(g);
                    let mut rewards = Vec::with_capacity(g);
                    for _ in 0..g {
                        let a = self.rng.sample_categorical(&probs);
                        let r = reward_fn(bi, a);
                        actions.push(a);
                        old_log_probs.push(log_probs[a] as f32);
                        rewards.push(r);
                        reward_sum += f64::from(r);
                        reward_count += 1;
                    }
                    let advantages = compute_advantages(&rewards, self.config.advantage_mode);
                    let ref_log_probs = if let Some(refs) = cached_ref_log_probs {
                        refs[bi].to_vec()
                    } else {
                        owned_refs[ci].clone()
                    };
                    groups.push(RolloutGroup {
                        actions,
                        old_log_probs,
                        rewards,
                        advantages,
                        ref_log_probs,
                    });
                }
                base_idx += chunk.len();
            }
        } else {
            for (bi, &ex) in batch.iter().enumerate() {
                let ref_lp = cached_ref_log_probs.map(|r| r[bi]);
                let grp = self.sample_group(ex, ref_lp, |action| reward_fn(bi, action))?;
                for &r in &grp.rewards {
                    reward_sum += f64::from(r);
                    reward_count += 1;
                }
                groups.push(grp);
            }
        }

        // Stage 2: ppo_epochs of packed single-backward shared-prompt GRPO/RLOO updates
        let inv_batch = 1.0 / (batch.len() as f32);
        let clip_lo = self.config.clip_eps_low;
        let clip_hi = self.config.clip_eps_high;
        let kl_coef = self.config.kl_coef;
        let ent_coef = self.config.entropy_coef;

        let mut clip_sum = 0.0_f64;
        let mut ratio_sum = 0.0_f64;
        let mut total_evals = 0_usize;
        let mut last_loss_sum = 0.0_f64;
        let mut last_kl_sum = 0.0_f64;
        let mut last_ent_sum = 0.0_f64;
        let mut last_optim = OptimStepStats {
            step: self.trainer.step(),
            lr,
            grad_norm: 0.0,
            grad_scale: 1.0,
        };

        for _epoch in 0..self.config.ppo_epochs {
            self.trainer.zero_grad()?;
            last_loss_sum = 0.0;
            last_kl_sum = 0.0;
            last_ent_sum = 0.0;

            if all_same_vocab && batch.len() > 1 {
                let mut base_idx = 0_usize;
                for chunk in batch.chunks(RL_MICRO_BATCH) {
                    let (outs, _) =
                        self.trainer
                            .forward_backward_custom_batch(chunk, |ci, raw_logits| {
                                let grp = &groups[base_idx + ci];
                                let g_out = grpo_loss_and_grad(
                                    raw_logits,
                                    &grp.ref_log_probs,
                                    &grp.actions,
                                    &grp.old_log_probs,
                                    &grp.advantages,
                                    softcap,
                                    temp,
                                    clip_lo,
                                    clip_hi,
                                    kl_coef,
                                    ent_coef,
                                    inv_batch,
                                )?;
                                let d = g_out.d_logits_raw.clone();
                                Ok((g_out, d))
                            })?;
                    for out in outs {
                        last_loss_sum += out.total_loss;
                        last_kl_sum += out.kl;
                        last_ent_sum += out.entropy;
                        clip_sum += out.clip_fraction;
                        ratio_sum += out.mean_ratio;
                        total_evals += 1;
                    }
                    base_idx += chunk.len();
                }
            } else {
                for (&ex, grp) in batch.iter().zip(&groups) {
                    let (out, _) = self.trainer.forward_backward_custom(ex, |raw_logits| {
                        let g_out = grpo_loss_and_grad(
                            raw_logits,
                            &grp.ref_log_probs,
                            &grp.actions,
                            &grp.old_log_probs,
                            &grp.advantages,
                            softcap,
                            temp,
                            clip_lo,
                            clip_hi,
                            kl_coef,
                            ent_coef,
                            inv_batch,
                        )?;
                        let d = g_out.d_logits_raw.clone();
                        Ok((g_out, d))
                    })?;
                    last_loss_sum += out.total_loss;
                    last_kl_sum += out.kl;
                    last_ent_sum += out.entropy;
                    clip_sum += out.clip_fraction;
                    ratio_sum += out.mean_ratio;
                    total_evals += 1;
                }
            }
            last_optim = self.trainer.optim_step(lr)?;
        }

        let b_f64 = batch.len() as f64;
        Ok(RlBatchStats {
            mean_reward: reward_sum / (reward_count.max(1) as f64),
            mean_loss: last_loss_sum / b_f64,
            mean_kl: last_kl_sum / b_f64,
            mean_entropy: last_ent_sum / b_f64,
            clip_fraction: clip_sum / (total_evals.max(1) as f64),
            mean_ratio: ratio_sum / (total_evals.max(1) as f64),
            optim: last_optim,
        })
    }

    /// Runs one zero-variance exact expected-reward RL update over a mini-batch when the reward
    /// for all `V` options can be evaluated directly via `rewards_for_example(batch_idx,
    /// num_options)`.
    ///
    /// Performs **ONLY ONE** packed forward + backward pass for the mini-batch!
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn step_batch_exact<F>(
        &mut self,
        batch: &[&LoraExample],
        cached_ref_log_probs: Option<&[&[f32]]>,
        lr: f32,
        mut rewards_for_example: F,
    ) -> Result<RlBatchStats>
    where
        F: FnMut(usize, usize) -> Vec<f32>,
    {
        if batch.is_empty() {
            return Err(StrandsDeciderError::InvalidRequest(
                "RL batch must be non-empty".to_owned(),
            ));
        }
        if let Some(refs) = cached_ref_log_probs
            && refs.len() != batch.len()
        {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "cached_ref_log_probs len ({}) != batch len ({})",
                refs.len(),
                batch.len()
            )));
        }

        let (softcap, temp) = self.policy_params();
        let inv_batch = 1.0 / (batch.len() as f32);
        let kl_coef = self.config.kl_coef;
        let ent_coef = self.config.entropy_coef;
        let all_same_vocab = batch.iter().all(|e| e.num_options == batch[0].num_options);

        const RL_MICRO_BATCH: usize = 8;
        // Precompute any missing reference log-probs using zero-copy base forward
        let mut owned_refs: Vec<Vec<f32>> = Vec::new();
        if cached_ref_log_probs.is_none() {
            owned_refs.reserve(batch.len());
            if all_same_vocab && batch.len() > 1 {
                for chunk in batch.chunks(RL_MICRO_BATCH) {
                    let ref_evs = self.trainer.forward_base_reference_batch(chunk)?;
                    for ev_ref in ref_evs {
                        let (_, lp_ref, _) =
                            policy_log_probs_f64(&ev_ref.raw_logits, softcap, temp)?;
                        owned_refs.push(lp_ref.into_iter().map(|v| v as f32).collect());
                    }
                }
            } else {
                for &ex in batch {
                    let ev_ref = self.trainer.forward_base_reference(ex)?;
                    let (_, lp_ref, _) = policy_log_probs_f64(&ev_ref.raw_logits, softcap, temp)?;
                    owned_refs.push(lp_ref.into_iter().map(|v| v as f32).collect());
                }
            }
        }

        self.trainer.zero_grad()?;
        let mut reward_sum = 0.0_f64;
        let mut loss_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        let mut ent_sum = 0.0_f64;

        if all_same_vocab && batch.len() > 1 {
            let all_rewards: Vec<Vec<f32>> = batch
                .iter()
                .enumerate()
                .map(|(bi, ex)| rewards_for_example(bi, ex.num_options))
                .collect();
            let mut base_idx = 0_usize;
            for chunk in batch.chunks(RL_MICRO_BATCH) {
                let (outs, _) =
                    self.trainer
                        .forward_backward_custom_batch(chunk, |ci, raw_logits| {
                            let bi = base_idx + ci;
                            let ref_lp: &[f32] = match cached_ref_log_probs {
                                Some(refs) => refs[bi],
                                None => &owned_refs[bi],
                            };
                            let g_out = exact_expected_reward_loss_and_grad(
                                raw_logits,
                                ref_lp,
                                &all_rewards[bi],
                                softcap,
                                temp,
                                kl_coef,
                                ent_coef,
                                inv_batch,
                            )?;
                            let d = g_out.d_logits_raw.clone();
                            Ok((g_out, d))
                        })?;
                for out in outs {
                    reward_sum += -out.pg_loss;
                    loss_sum += out.total_loss;
                    kl_sum += out.kl;
                    ent_sum += out.entropy;
                }
                base_idx += chunk.len();
            }
        } else {
            for (bi, &ex) in batch.iter().enumerate() {
                let ref_lp: &[f32] = match cached_ref_log_probs {
                    Some(refs) => refs[bi],
                    None => &owned_refs[bi],
                };
                let opt_rewards = rewards_for_example(bi, ex.num_options);
                let (out, _) = self.trainer.forward_backward_custom(ex, |raw_logits| {
                    let g_out = exact_expected_reward_loss_and_grad(
                        raw_logits,
                        ref_lp,
                        &opt_rewards,
                        softcap,
                        temp,
                        kl_coef,
                        ent_coef,
                        inv_batch,
                    )?;
                    let d = g_out.d_logits_raw.clone();
                    Ok((g_out, d))
                })?;
                reward_sum += -out.pg_loss;
                loss_sum += out.total_loss;
                kl_sum += out.kl;
                ent_sum += out.entropy;
            }
        }
        let optim = self.trainer.optim_step(lr)?;
        let b_f64 = batch.len() as f64;
        Ok(RlBatchStats {
            mean_reward: reward_sum / b_f64,
            mean_loss: loss_sum / b_f64,
            mean_kl: kl_sum / b_f64,
            mean_entropy: ent_sum / b_f64,
            clip_fraction: 0.0,
            mean_ratio: 1.0,
            optim,
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod unit_tests {
    use super::*;

    #[test]
    fn test_should_match_finite_difference_gradients_for_grpo_and_exact_rl() {
        let raw_logits = [1.4_f32, -0.7, 2.3, 0.2, -1.9, 0.85, -0.15];
        let ref_raw = [0.5_f32, -0.2, 1.1, 0.9, -1.0, 0.1, 0.3];
        let softcap = 30.0_f32;
        let temp = 1.5456_f32;
        let (_, ref_lp_f64, _) =
            policy_log_probs_f64(&ref_raw, softcap, temp).expect("ref log probs");
        let ref_lp: Vec<f32> = ref_lp_f64.iter().map(|&v| v as f32).collect();

        // Test GRPO with BOTH active and clipped ratios (positive & negative advantages)
        let actions = [2, 0, 4, 2, 1, 6, 3, 5];
        // Construct old_log_probs deliberately shifted so some ratios > 1.2 (clipped for A>0)
        // and some ratios < 0.8 (clipped for A<0), while others remain strictly interior.
        let (_, cur_lp, _) =
            policy_log_probs_f64(&raw_logits, softcap, temp).expect("cur log probs");
        let shifts = [0.05_f64, -0.35, 0.35, -0.05, 0.02, -0.03, 0.40, -0.40];
        let old_lp: Vec<f32> = actions
            .iter()
            .zip(&shifts)
            .map(|(&a, &s)| (cur_lp[a] + s) as f32)
            .collect();
        let rewards = [5.0_f32, 5.0, -5.0, 1.0, -1.0, 0.0, 5.0, -5.0];

        for mode in [
            AdvantageMode::GrpoNormalized,
            AdvantageMode::Rloo,
            AdvantageMode::RawCentered,
        ] {
            let adv = compute_advantages(&rewards, mode);
            let out = grpo_loss_and_grad(
                &raw_logits,
                &ref_lp,
                &actions,
                &old_lp,
                &adv,
                softcap,
                temp,
                0.2,
                0.25,
                0.08,
                0.03,
                0.5,
            )
            .expect("grpo grad");
            assert!(out.kl >= 0.0 && out.entropy >= 0.0);
            assert!(
                out.clip_fraction > 0.0 && out.clip_fraction < 1.0,
                "expected partial clipping to test both active and clipped branches, got {}",
                out.clip_fraction
            );

            let eps = 1e-3_f32;
            for i in 0..raw_logits.len() {
                let mut plus = raw_logits;
                let mut minus = raw_logits;
                plus[i] += eps;
                minus[i] -= eps;
                let delta = f64::from(plus[i]) - f64::from(minus[i]);
                let l_plus = grpo_loss_and_grad(
                    &plus, &ref_lp, &actions, &old_lp, &adv, softcap, temp, 0.2, 0.25, 0.08, 0.03,
                    0.5,
                )
                .expect("plus")
                .total_loss;
                let l_minus = grpo_loss_and_grad(
                    &minus, &ref_lp, &actions, &old_lp, &adv, softcap, temp, 0.2, 0.25, 0.08, 0.03,
                    0.5,
                )
                .expect("minus")
                .total_loss;
                let fd = 0.5 * (l_plus - l_minus) / delta;
                let analytical = f64::from(out.d_logits_raw[i]);
                assert!(
                    (fd - analytical).abs() < 1e-6,
                    "GRPO ({mode:?}) fd mismatch at {i}: analytical={analytical:.8}, fd={fd:.8}"
                );
            }
        }

        // Test exact expected-reward RL gradient against finite differences
        let option_rewards = [-1.0_f32, -5.0, 5.0, -1.0, -5.0, 1.0, -1.0];
        let ex_out = exact_expected_reward_loss_and_grad(
            &raw_logits,
            &ref_lp,
            &option_rewards,
            softcap,
            temp,
            0.08,
            0.03,
            0.5,
        )
        .expect("exact rl grad");
        let eps = 1e-3_f32;
        for i in 0..raw_logits.len() {
            let mut plus = raw_logits;
            let mut minus = raw_logits;
            plus[i] += eps;
            minus[i] -= eps;
            let delta = f64::from(plus[i]) - f64::from(minus[i]);
            let l_plus = exact_expected_reward_loss_and_grad(
                &plus,
                &ref_lp,
                &option_rewards,
                softcap,
                temp,
                0.08,
                0.03,
                0.5,
            )
            .expect("plus")
            .total_loss;
            let l_minus = exact_expected_reward_loss_and_grad(
                &minus,
                &ref_lp,
                &option_rewards,
                softcap,
                temp,
                0.08,
                0.03,
                0.5,
            )
            .expect("minus")
            .total_loss;
            let fd = 0.5 * (l_plus - l_minus) / delta;
            let analytical = f64::from(ex_out.d_logits_raw[i]);
            assert!(
                (fd - analytical).abs() < 1e-6,
                "Exact RL fd mismatch at {i}: analytical={analytical:.8}, fd={fd:.8}"
            );
        }
    }

    #[test]
    fn test_should_preserve_reward_scale_in_rloo_and_zero_unanimous_grpo() {
        let low_stakes = [1.0_f32, -1.0, 1.0, -1.0];
        let high_stakes = [5.0_f32, -5.0, 5.0, -5.0];
        let grpo_lo = compute_advantages(&low_stakes, AdvantageMode::GrpoNormalized);
        let grpo_hi = compute_advantages(&high_stakes, AdvantageMode::GrpoNormalized);
        assert!(
            (grpo_lo[0] - grpo_hi[0]).abs() < 1e-5,
            "GRPO std-norm equalizes scales"
        );
        let rloo_lo = compute_advantages(&low_stakes, AdvantageMode::Rloo);
        let rloo_hi = compute_advantages(&high_stakes, AdvantageMode::Rloo);
        assert!(
            (rloo_hi[0] / rloo_lo[0] - 5.0).abs() < 1e-5,
            "RLOO must preserve exact 5x asymmetric stakes"
        );
        let unanimous = [3.0_f32; 8];
        assert!(
            compute_advantages(&unanimous, AdvantageMode::GrpoNormalized)
                .iter()
                .all(|&a| a == 0.0)
        );
    }
}

#[cfg(all(test, any(target_os = "macos", feature = "cuda")))]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod gpu_tests {
    use std::sync::Arc;

    use half::bf16;
    use serde::Deserialize;
    use tensa_ops::ReadoutLossMode;

    use super::*;
    use crate::{
        codes::MAX_CODES,
        config::{
            DecisionConfig, Gemma4DeciderTextConfig, Gemma4RopeParameters, LayerAttentionType,
            RopeParams, StrandsDeciderConfig,
        },
        lora_train::{
            LoraConfig, LoraExample, LoraTrainer,
            test_helpers::{
                bf16_buf, build_synthetic_model, cosine_sim, dummy_tokenizer,
                load_lora_ab_from_map, open_test_backend, read_all_lora_grads, rel_l2,
            },
        },
        model::{
            AttnProj, DeciderLayer, LayerPleWeights, LinearWeight, PleWeights, StrandsDeciderModel,
        },
    };

    #[test]
    fn test_should_optimize_asymmetric_reward_with_zero_copy_reference_on_gpu() {
        let dev = open_test_backend();
        let model = build_synthetic_model(dev);
        let ex = LoraExample {
            state_ids: vec![3, 17, 29, 41, 7],
            question_ids: vec![12, 55, 19, 8],
            num_options: 7,
            target: 5,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };

        let trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init lora trainer");

        let mut rl = RlTrainer::new(
            trainer,
            RlConfig {
                group_size: 16,
                kl_coef: 0.05,
                entropy_coef: 0.01,
                ppo_epochs: 2,
                advantage_mode: AdvantageMode::Rloo,
                seed: 123,
                ..RlConfig::default()
            },
        )
        .expect("init rl trainer");

        // Record step-0 zero-copy base reference logits
        let ref_ev0 = rl.trainer_mut().forward_base_reference(&ex).expect("ref0");
        let cached_refs = rl
            .precompute_ref_logprobs(std::slice::from_ref(&ex))
            .expect("precompute");
        let ref_slices: Vec<&[f32]> = cached_refs.iter().map(Vec::as_slice).collect();

        // Asymmetric reward: option 5 gives +5.0, option 2 gives +1.0, others -2.0
        let reward_of = |a: usize| match a {
            5 => 5.0_f32,
            2 => 1.0_f32,
            _ => -2.0_f32,
        };
        let p0 = rl.trainer_mut().forward_example(&ex).expect("eval0").probs[5];

        let mut last_stats = None;
        for _ in 0..8 {
            let st = rl
                .step_batch(&[&ex], Some(&ref_slices), 3e-3, |_, a| reward_of(a))
                .expect("rl step");
            assert!(st.mean_kl.is_finite() && st.mean_kl >= 0.0);
            assert!(st.mean_entropy.is_finite() && st.mean_entropy >= 0.0);
            last_stats = Some(st);
        }

        let p_after = rl.trainer_mut().forward_example(&ex).expect("eval1").probs[5];
        assert!(
            p_after > p0 + 0.35,
            "RL GRPO/RLOO failed to concentrate mass on +5.0 option: p0={p0:.4} -> \
             p_after={p_after:.4}"
        );

        // Zero-copy reference policy must remain bit-identical after RL updates!
        let ref_ev1 = rl.trainer_mut().forward_base_reference(&ex).expect("ref1");
        assert_eq!(
            ref_ev0.raw_logits, ref_ev1.raw_logits,
            "zero-copy reference policy mutated during LoRA RL training!"
        );
        let st = last_stats.expect("stats");
        assert!(st.mean_kl > 0.01, "expected positive KL after policy shift");
    }

    #[test]
    fn test_should_converge_with_exact_expected_reward_mode_on_gpu() {
        let dev = open_test_backend();
        let model = build_synthetic_model(dev);
        let ex = LoraExample {
            state_ids: vec![5, 11, 23, 37, 2],
            question_ids: vec![9, 14, 28, 31],
            num_options: 7,
            target: 4,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };
        let trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: 8,
                alpha: 16.0,
                ..LoraConfig::default()
            },
        )
        .expect("init lora trainer");
        let mut rl = RlTrainer::new(
            trainer,
            RlConfig {
                kl_coef: 0.05,
                entropy_coef: 0.0,
                ..RlConfig::default()
            },
        )
        .expect("init rl trainer");

        let rewards = vec![-2.0_f32, -2.0, -2.0, -2.0, 5.0, -2.0, 1.0];
        let mut exp_rewards = Vec::new();
        for _ in 0..8 {
            let st = rl
                .step_batch_exact(&[&ex], None, 3e-3, |_, _| rewards.clone())
                .expect("exact step");
            exp_rewards.push(st.mean_reward);
        }
        assert!(
            exp_rewards[7] > exp_rewards[0] + 3.0,
            "exact expected-reward RL should rise strongly: {exp_rewards:?}"
        );
    }

    #[derive(Deserialize)]
    struct RlGoldenMeta {
        vocab: usize,
        hidden_size: usize,
        intermediate_size: usize,
        ple_dim: usize,
        n_heads: usize,
        sl_kv_h: usize,
        fl_kv_h: usize,
        sl_hd: usize,
        fl_hd: usize,
        rank: usize,
        alpha: f32,
        eps: f32,
        softcap: f32,
        temperature: f32,
        num_options: usize,
        state_ids: Vec<u32>,
        question_ids: Vec<u32>,
        clip_eps_low: f32,
        clip_eps_high: f32,
        kl_coef: f32,
        entropy_coef: f32,
        actions: Vec<usize>,
        old_log_probs: Vec<f32>,
        advantages: Vec<f32>,
        option_rewards: Vec<f32>,
    }

    #[derive(Deserialize)]
    struct RlGoldenLayer {
        input_layernorm: Vec<f64>,
        q_norm: Vec<f64>,
        q_proj: Vec<f64>,
        k_proj: Option<Vec<f64>>,
        v_proj: Option<Vec<f64>>,
        k_norm: Option<Vec<f64>>,
        o_proj: Vec<f64>,
        post_attention_layernorm: Vec<f64>,
        pre_feedforward_layernorm: Vec<f64>,
        gate_proj: Vec<f64>,
        up_proj: Vec<f64>,
        down_proj: Vec<f64>,
        post_feedforward_layernorm: Vec<f64>,
        ple_input_gate: Vec<f64>,
        ple_projection: Vec<f64>,
        ple_post_norm: Vec<f64>,
        layer_scalar: f32,
    }

    #[derive(Deserialize)]
    struct RlGoldenWeights {
        embed_tokens: Vec<f64>,
        embed_tokens_per_layer: Vec<f64>,
        per_layer_model_projection: Vec<f64>,
        per_layer_projection_norm: Vec<f64>,
        final_norm: Vec<f64>,
        readout_weight: Vec<f64>,
        layers: Vec<RlGoldenLayer>,
    }

    #[derive(Deserialize)]
    struct RlGoldenAb {
        #[serde(rename = "A")]
        a: Vec<f64>,
        #[serde(rename = "B")]
        b: Vec<f64>,
    }

    #[derive(Deserialize)]
    struct RlGoldenCase {
        total_loss: f64,
        kl: f64,
        entropy: f64,
        grads: std::collections::HashMap<String, Vec<f64>>,
    }

    #[derive(Deserialize)]
    struct RlGoldenFixture {
        meta: RlGoldenMeta,
        weights: RlGoldenWeights,
        lora_init: std::collections::HashMap<String, RlGoldenAb>,
        grpo_fp64: RlGoldenCase,
        grpo_bf16: RlGoldenCase,
        exact_fp64: RlGoldenCase,
        exact_bf16: RlGoldenCase,
    }

    #[test]
    fn test_should_match_pytorch_fp64_autograd_for_4layer_grpo_and_exact_rl() {
        let Ok(path) = std::env::var("TENSA_PYTORCH_RL_GOLDEN_JSON") else {
            return;
        };
        let raw = std::fs::read_to_string(&path).expect("read rl golden json");
        let fx: RlGoldenFixture = serde_json::from_str(&raw).expect("parse rl golden json");
        let m = &fx.meta;

        let dev = open_test_backend();
        let layer_types = vec![
            LayerAttentionType::SlidingAttention,
            LayerAttentionType::FullAttention,
            LayerAttentionType::SlidingAttention,
            LayerAttentionType::FullAttention,
        ];
        let tc = Gemma4DeciderTextConfig {
            hidden_size: m.hidden_size,
            intermediate_size: m.intermediate_size,
            num_hidden_layers: 4,
            num_attention_heads: m.n_heads,
            num_key_value_heads: m.sl_kv_h,
            num_global_key_value_heads: Some(m.fl_kv_h),
            head_dim: m.sl_hd,
            global_head_dim: m.fl_hd,
            sliding_window: Some(512),
            max_position_embeddings: 131_072,
            attention_k_eq_v: false,
            hidden_size_per_layer_input: m.ple_dim,
            num_kv_shared_layers: 2,
            use_double_wide_mlp: true,
            enable_moe_block: false,
            tie_word_embeddings: true,
            vocab_size: m.vocab,
            vocab_size_per_layer_input: m.vocab,
            rms_norm_eps: m.eps,
            final_logit_softcapping: m.softcap,
            bos_token_id: 2,
            pad_token_id: 0,
            eos_token_id: None,
            layer_types,
            rope_parameters: Gemma4RopeParameters {
                sliding_attention: RopeParams {
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 1.0,
                    rope_type: "default".to_owned(),
                },
                full_attention: RopeParams {
                    rope_theta: 1_000_000.0,
                    partial_rotary_factor: 0.25,
                    rope_type: "proportional".to_owned(),
                },
            },
        };
        let config = StrandsDeciderConfig {
            model_type: "gemma4".to_owned(),
            image_token_id: 258_880,
            boi_token_id: 255_999,
            eoi_token_id: 258_882,
            vision_soft_tokens_per_image: 280,
            text: tc.clone(),
            vision: None,
            decision: DecisionConfig {
                interface: "strands-decider".to_owned(),
                format_version: 1,
                prompt: "strands-chat".to_owned(),
                inputs: vec!["text".to_owned()],
                codes: (0..MAX_CODES).map(|i| format!("C{i}")).collect(),
                token_ids: (0..MAX_CODES as u32).collect(),
                temperature: m.temperature,
                final_logit_softcapping: m.softcap,
                attention_mode: "prefix_bidir".to_owned(),
                pooling: "last".to_owned(),
                max_length_validated: 4096,
            },
        };

        let w = &fx.weights;
        let ple = Some(PleWeights {
            embed_tokens_per_layer: bf16_buf(dev.as_ref(), &w.embed_tokens_per_layer),
            per_layer_model_projection: bf16_buf(dev.as_ref(), &w.per_layer_model_projection),
            per_layer_projection_norm: bf16_buf(dev.as_ref(), &w.per_layer_projection_norm),
        });
        let mut layers = Vec::new();
        for (l, gl) in w.layers.iter().enumerate() {
            let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
            let li = tc.layer_intermediate_size(l);
            let attn_proj = if tc.is_kv_shared_layer(l) {
                AttnProj::SharedQOnly {
                    q_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.q_proj)),
                }
            } else {
                let mut qkv = gl.q_proj.clone();
                qkv.extend(gl.k_proj.as_ref().expect("k_proj"));
                qkv.extend(gl.v_proj.as_ref().expect("v_proj"));
                AttnProj::FusedQkv {
                    qkv_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &qkv)),
                    k_norm: bf16_buf(dev.as_ref(), gl.k_norm.as_ref().expect("k_norm")),
                    k_eq_v,
                }
            };
            let mut gu = gl.gate_proj.clone();
            gu.extend(&gl.up_proj);
            layers.push(DeciderLayer {
                attn_type: tc.layer_types[l],
                head_dim: hd,
                kv_heads: kvh,
                inter_dim: li,
                stores_shared_kv: tc.stores_shared_kv(l),
                input_layernorm: bf16_buf(dev.as_ref(), &gl.input_layernorm),
                attn_proj,
                q_norm: bf16_buf(dev.as_ref(), &gl.q_norm),
                o_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.o_proj)),
                post_attention_layernorm: bf16_buf(dev.as_ref(), &gl.post_attention_layernorm),
                pre_feedforward_layernorm: bf16_buf(dev.as_ref(), &gl.pre_feedforward_layernorm),
                gate_up_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gu)),
                down_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.down_proj)),
                post_feedforward_layernorm: bf16_buf(dev.as_ref(), &gl.post_feedforward_layernorm),
                ple: Some(LayerPleWeights {
                    input_gate: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.ple_input_gate)),
                    projection: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &gl.ple_projection)),
                    post_norm: bf16_buf(dev.as_ref(), &gl.ple_post_norm),
                }),
                layer_scalar: gl.layer_scalar,
            });
        }
        let readout_weight: Vec<bf16> = w
            .readout_weight
            .iter()
            .map(|&v| bf16::from_f32(v as f32))
            .collect();
        let model = Arc::new(
            StrandsDeciderModel::from_synthetic_parts(
                Arc::clone(&dev),
                config,
                dummy_tokenizer(),
                bf16_buf(dev.as_ref(), &w.embed_tokens),
                ple,
                layers,
                bf16_buf(dev.as_ref(), &w.final_norm),
                readout_weight,
            )
            .expect("build golden rl model"),
        );

        let mut trainer = LoraTrainer::new(
            Arc::clone(&model),
            LoraConfig {
                rank: m.rank,
                alpha: m.alpha,
                ..LoraConfig::default()
            },
        )
        .expect("init golden rl trainer");

        let ab_map: std::collections::HashMap<String, (Vec<f64>, Vec<f64>)> = fx
            .lora_init
            .iter()
            .map(|(k, v)| (k.clone(), (v.a.clone(), v.b.clone())))
            .collect();
        load_lora_ab_from_map(&mut trainer, &ab_map);

        let ex = LoraExample {
            state_ids: m.state_ids.clone(),
            question_ids: m.question_ids.clone(),
            num_options: m.num_options,
            target: 0,
            loss_mode: ReadoutLossMode::CrossEntropy,
        };

        // Zero-copy base reference log_probs
        let ref_ev = trainer.forward_base_reference(&ex).expect("ref fwd");
        let (_, ref_lp_f64, _) =
            policy_log_probs_f64(&ref_ev.raw_logits, m.softcap, m.temperature).expect("ref lp");
        let ref_lp: Vec<f32> = ref_lp_f64.iter().map(|&v| v as f32).collect();

        // 1. Clipped GRPO + exact analytical KL + entropy
        trainer.zero_grad().expect("zero grad");
        let (grpo_out, _) = trainer
            .forward_backward_custom(&ex, |raw_logits| {
                let g = grpo_loss_and_grad(
                    raw_logits,
                    &ref_lp,
                    &m.actions,
                    &m.old_log_probs,
                    &m.advantages,
                    m.softcap,
                    m.temperature,
                    m.clip_eps_low,
                    m.clip_eps_high,
                    m.kl_coef,
                    m.entropy_coef,
                    1.0,
                )?;
                let d = g.d_logits_raw.clone();
                Ok((g, d))
            })
            .expect("grpo fwd_bwd");
        let grpo_grads = read_all_lora_grads(&trainer);

        // 2. Exact expected-reward RL + exact analytical KL + entropy
        trainer.zero_grad().expect("zero grad");
        let (exact_out, _) = trainer
            .forward_backward_custom(&ex, |raw_logits| {
                let g = exact_expected_reward_loss_and_grad(
                    raw_logits,
                    &ref_lp,
                    &m.option_rewards,
                    m.softcap,
                    m.temperature,
                    m.kl_coef,
                    m.entropy_coef,
                    1.0,
                )?;
                let d = g.d_logits_raw.clone();
                Ok((g, d))
            })
            .expect("exact fwd_bwd");
        let exact_grads = read_all_lora_grads(&trainer);

        for (label, got_out, got_grads, case_fp64, case_bf16) in [
            ("GRPO", &grpo_out, &grpo_grads, &fx.grpo_fp64, &fx.grpo_bf16),
            (
                "ExactRL",
                &exact_out,
                &exact_grads,
                &fx.exact_fp64,
                &fx.exact_bf16,
            ),
        ] {
            let loss_err = (got_out.total_loss - case_bf16.total_loss).abs()
                / case_bf16.total_loss.abs().max(1e-4);
            let kl_err = (got_out.kl - case_bf16.kl).abs() / case_bf16.kl.abs().max(1e-4);
            let ent_err =
                (got_out.entropy - case_bf16.entropy).abs() / case_bf16.entropy.abs().max(1e-4);
            assert!(
                loss_err < 2.5e-2 && kl_err < 5e-2 && ent_err < 2e-2,
                "[{label}] scalar mismatch: loss_err={loss_err:.6}, kl_err={kl_err:.6}, \
                 ent_err={ent_err:.6}"
            );

            let (max_rel_l2, min_cos_bf16) =
                if tensa_core::Backend::caps(dev.as_ref()).has_native_bf16 {
                    (1e-1, 0.995)
                } else {
                    (0.18, 0.985)
                };
            let mut max_bf16_err = 0.0_f64;
            let mut min_fp64_cos = 1.0_f64;
            let mut worst_name = String::new();
            for (gkey, grad) in got_grads {
                let err_bf16 = rel_l2(grad, &case_bf16.grads[gkey]);
                let cos_bf16 = cosine_sim(grad, &case_bf16.grads[gkey]);
                let cos_fp64 = cosine_sim(grad, &case_fp64.grads[gkey]);
                if err_bf16 > max_bf16_err {
                    max_bf16_err = err_bf16;
                    worst_name = gkey.clone();
                }
                if cos_fp64 < min_fp64_cos {
                    min_fp64_cos = cos_fp64;
                }
                assert!(
                    err_bf16 < max_rel_l2 && cos_bf16 > min_cos_bf16,
                    "[{label}] {gkey} vs PyTorch BF16 rel_l2={err_bf16:.6}, cos={cos_bf16:.6}"
                );
                assert!(
                    cos_fp64 > 0.97,
                    "[{label}] {gkey} vs PyTorch FP64 cos={cos_fp64:.6}"
                );
            }
            assert_eq!(got_grads.len(), 48);
            eprintln!(
                "[{label}] PyTorch 4-layer RL golden PASS (48/48): loss_err={loss_err:.6}, \
                 kl_err={kl_err:.6}, ent_err={ent_err:.6}, worst_bf16={worst_name} \
                 ({max_bf16_err:.6}), min_fp64_cos={min_fp64_cos:.6}"
            );
        }
    }
}
