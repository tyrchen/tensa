//! Generative post-training algorithms on [`CausalLoraTrainer`]:
//! - **Generative GRPO / RLOO / Dr. GRPO**: single-process zero-copy KV-cached rollouts + exact
//!   per-token clipped surrogate + Schulman k3 KL + `kl_sample_train` numerical hygiene over
//!   arbitrary 151k/262k vocabularies using `1.00 MiB` Apple CCE!
//! - **DPO (Direct Preference Optimization)**: zero-copy reference policy (`apply_lora = false`)
//!   + exact analytical per-token preference gradients over `1.00 MiB` Apple CCE!
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::Backend;
use tensa_ops::CCE_IGNORE_INDEX;

use crate::{
    data::{CausalExample, DpoExample},
    error::{LmTrainError, Result},
    lora::{CausalLoraTrainer, LoraAdapterSnapshot, OptimStepStats, SplitMix64},
    rl_policy::{
        OverlongShapingConfig, PolicyLossKind, apply_overlong_soft_shaping,
        compute_policy_token_coeffs,
    },
    sampler::{CausalSampler, GeneratedRollout, SamplingParams},
};

/// Group advantage normalization mode for generative GRPO / RLOO / Dr. GRPO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvantageMode {
    /// Standard GRPO: `(r_g - mean) / (std + 1e-8)` (zeroes unanimous groups).
    GrpoNormalized,
    /// Leave-One-Out (RLOO): `(G / (G - 1)) * (r_g - mean)`.
    Rloo,
    /// Dr. GRPO unnormalized group centering: `r_g - mean`.
    DrGrpoCentered,
}

/// Computes group advantages for a prompt's `G` rollout rewards.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn compute_advantages(rewards: &[f32], mode: AdvantageMode) -> Vec<f32> {
    let g = rewards.len();
    if g == 0 {
        return Vec::new();
    }
    let mean = rewards.iter().map(|&r| f64::from(r)).sum::<f64>() / (g as f64);
    match mode {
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
                return vec![0.0; g];
            }
            rewards
                .iter()
                .map(|&r| ((f64::from(r) - mean) / (std + 1e-8)) as f32)
                .collect()
        }
        AdvantageMode::Rloo => {
            if g <= 1 {
                return vec![0.0; g];
            }
            let scale = (g as f64) / ((g - 1) as f64);
            rewards
                .iter()
                .map(|&r| ((f64::from(r) - mean) * scale) as f32)
                .collect()
        }
        AdvantageMode::DrGrpoCentered => rewards
            .iter()
            .map(|&r| (f64::from(r) - mean) as f32)
            .collect(),
    }
}

/// Analytical per-token GRPO surrogate + Schulman k3 KL result for one rollout sequence.
#[derive(Debug, Clone)]
pub struct GrpoSeqGrad {
    /// Per-position coefficients $\partial \mathcal{L} / \partial \log \pi_\theta(y_t)$ (`[S]`,
    /// `0.0` at masked prompt positions), ready to pass to
    /// [`CausalLoraTrainer::forward_backward_linear`].
    pub token_coeffs: Vec<f32>,
    /// Total scalar objective contribution for this sequence.
    pub total_loss: f64,
    /// Policy-gradient surrogate loss contribution.
    pub pg_loss: f64,
    /// Mean Schulman k3 KL `exp(ref - cur) - (ref - cur) - 1` across completion tokens.
    pub mean_kl: f64,
    /// Mean sampling-vs-training drift `|cur_lp - sample_lp|` across completion tokens.
    pub mean_sample_train_diff: f64,
    /// Max sampling-vs-training drift `|cur_lp - sample_lp|` across completion tokens.
    pub max_sample_train_diff: f64,
    /// Fraction of completion tokens where PPO importance-ratio clipping bound.
    pub clip_fraction: f64,
    /// Number of supervised completion tokens.
    pub num_tokens: usize,
}

/// Computes exact per-token GRPO / PPO clipped surrogate + Schulman k3 KL loss & analytical
/// log-prob gradient coefficients in FP64.
///
/// `cur_lps` and `ref_lps` have length `S` (matching `targets`); `sample_lps` has length `C`
/// (the supervised completion tokens in order).
///
/// # Errors
///
/// Returns [`LmTrainError::InvalidInput`] on length mismatch.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub fn compute_grpo_token_coeffs(
    cur_lps: &[f32],
    sample_lps: &[f32],
    ref_lps: &[f32],
    targets: &[u32],
    advantage: f32,
    clip_eps_low: f32,
    clip_eps_high: f32,
    kl_coef: f32,
    inv_total_tokens: f32,
) -> Result<GrpoSeqGrad> {
    compute_policy_token_coeffs(
        PolicyLossKind::Grpo,
        cur_lps,
        sample_lps,
        ref_lps,
        targets,
        advantage,
        clip_eps_low,
        clip_eps_high,
        kl_coef,
        inv_total_tokens,
    )
}

/// Analytical DPO loss and exact per-token gradients for one `(chosen, rejected)` pair.
#[derive(Debug, Clone)]
pub struct DpoPairGrad {
    /// Scalar DPO loss `-log sigmoid(beta * margin)`.
    pub loss: f64,
    /// Implicit chosen reward `beta * (log pi(y_c) - log pi_ref(y_c))`.
    pub chosen_reward: f64,
    /// Implicit rejected reward `beta * (log pi(y_r) - log pi_ref(y_r))`.
    pub rejected_reward: f64,
    /// `true` when `chosen_reward > rejected_reward`.
    pub margin_correct: bool,
    /// Per-token coefficients for `chosen` sequence (`[S_c]`).
    pub coeffs_chosen: Vec<f32>,
    /// Per-token coefficients for `rejected` sequence (`[S_r]`).
    pub coeffs_rejected: Vec<f32>,
}

/// Computes exact DPO loss `-log sigmoid(beta * ((lp_c - ref_c) - (lp_r - ref_r)))` and exact
/// per-token log-prob gradient coefficients in FP64.
///
/// # Errors
///
/// Returns [`LmTrainError::InvalidInput`] on mismatched lengths or non-positive `beta`.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn compute_dpo_token_coeffs(
    cur_c: &[f32],
    ref_c: &[f32],
    targets_c: &[u32],
    cur_r: &[f32],
    ref_r: &[f32],
    targets_r: &[u32],
    beta: f32,
    loss_weight: f32,
) -> Result<DpoPairGrad> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(LmTrainError::InvalidInput(format!(
            "DPO beta must be finite and > 0, got {beta}"
        )));
    }
    if cur_c.len() != targets_c.len()
        || ref_c.len() != targets_c.len()
        || cur_r.len() != targets_r.len()
        || ref_r.len() != targets_r.len()
    {
        return Err(LmTrainError::InvalidInput(
            "DPO logprob arrays must match target lengths".to_owned(),
        ));
    }
    let mut sum_c_diff = 0.0_f64;
    for t in 0..targets_c.len() {
        if targets_c[t] != CCE_IGNORE_INDEX {
            sum_c_diff += f64::from(cur_c[t]) - f64::from(ref_c[t]);
        }
    }
    let mut sum_r_diff = 0.0_f64;
    for t in 0..targets_r.len() {
        if targets_r[t] != CCE_IGNORE_INDEX {
            sum_r_diff += f64::from(cur_r[t]) - f64::from(ref_r[t]);
        }
    }

    let b = f64::from(beta);
    let chosen_reward = b * sum_c_diff;
    let rejected_reward = b * sum_r_diff;
    let margin = chosen_reward - rejected_reward;

    // Numerically stable -log(sigmoid(margin)) = log(1 + exp(-margin))
    let loss = if margin >= 0.0 {
        (-margin).exp().ln_1p()
    } else {
        -margin + margin.exp().ln_1p()
    };
    // d(loss)/d(margin) = -(1 - sigmoid(margin)) = -sigmoid(-margin)
    let neg_sig = if margin >= 0.0 {
        let e = (-margin).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + margin.exp())
    };
    let scale = f64::from(loss_weight) * b * neg_sig;

    let mut coeffs_chosen = vec![0.0_f32; targets_c.len()];
    for t in 0..targets_c.len() {
        if targets_c[t] != CCE_IGNORE_INDEX {
            coeffs_chosen[t] = (-scale) as f32;
        }
    }
    let mut coeffs_rejected = vec![0.0_f32; targets_r.len()];
    for t in 0..targets_r.len() {
        if targets_r[t] != CCE_IGNORE_INDEX {
            coeffs_rejected[t] = scale as f32;
        }
    }

    Ok(DpoPairGrad {
        loss,
        chosen_reward,
        rejected_reward,
        margin_correct: margin > 0.0,
        coeffs_chosen,
        coeffs_rejected,
    })
}

/// Aggregate diagnostics for one DPO mini-batch update.
#[derive(Debug, Clone)]
pub struct DpoBatchStats {
    /// Mean DPO loss across pairs.
    pub mean_loss: f64,
    /// Mean implicit reward margin `chosen_reward - rejected_reward`.
    pub mean_margin: f64,
    /// Fraction of pairs where `chosen_reward > rejected_reward`.
    pub reward_accuracy: f64,
    /// Optimizer step diagnostics.
    pub optim: OptimStepStats,
}

/// Held-out validation metrics for zero-copy DPO evaluation ([`eval_dpo_dataset`]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DpoEvalStats {
    /// Mean DPO loss `-log sigmoid(beta * margin)` across held-out pairs.
    pub mean_loss: f64,
    /// Fraction of held-out pairs where chosen implicit reward > rejected implicit reward.
    pub accuracy: f64,
    /// Mean implicit reward margin `beta * (delta_chosen - delta_rejected)`.
    pub mean_margin: f64,
    /// Number of held-out pairs evaluated.
    pub num_pairs: usize,
}

/// Maximum packed tokens per batched logprob / linear-backward GPU launch in RL/DPO.
const RL_MAX_PACK_TOKENS: usize = 4096;

/// Evaluates per-token target logprobs for `examples` using packed varlen batches (chunked at
/// `RL_MAX_PACK_TOKENS` to cap peak activation VRAM).
fn forward_logprobs_chunked<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    examples: &[&CausalExample],
    apply_lora: bool,
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(examples.len());
    let mut start = 0_usize;
    while start < examples.len() {
        let mut end = start;
        let mut tok_acc = 0_usize;
        while end < examples.len() {
            let next_len = examples[end].seq_len();
            if end > start && tok_acc + next_len > RL_MAX_PACK_TOKENS {
                break;
            }
            tok_acc += next_len;
            end += 1;
        }
        let batch_out = trainer.forward_logprobs_batch(&examples[start..end], apply_lora)?;
        for item in batch_out {
            out.push(item.logprobs);
        }
        start = end;
    }
    Ok(out)
}

/// Runs packed varlen linear backward passes for `(examples, coeffs)` chunked at
/// `RL_MAX_PACK_TOKENS` to maximize GPU utilization while bounding activation VRAM.
fn forward_backward_linear_chunked<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    examples: &[&CausalExample],
    coeffs: &[&[f32]],
) -> Result<()> {
    let mut start = 0_usize;
    while start < examples.len() {
        let mut end = start;
        let mut tok_acc = 0_usize;
        while end < examples.len() {
            let next_len = examples[end].seq_len();
            if end > start && tok_acc + next_len > RL_MAX_PACK_TOKENS {
                break;
            }
            tok_acc += next_len;
            end += 1;
        }
        let _ =
            trainer.forward_backward_linear_batch(&examples[start..end], &coeffs[start..end])?;
        start = end;
    }
    Ok(())
}

/// Evaluates reference-policy logprobs for a slice of examples with zero extra GPU VRAM:
/// - When `ref_snapshot` is `None`, runs `apply_lora = false` (frozen base model).
/// - When `ref_snapshot` is `Some(snap)` (multi-stage `SFT -> DPO/GRPO` via `--init-adapter`),
///   temporarily swaps the lightweight CPU-RAM snapshot onto the existing LoRA buffers, evaluates
///   `apply_lora = true` for the entire batch in one swap pair, and unconditionally restores the
///   active LoRA weights before returning.
fn eval_ref_logprobs_batch<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    examples: &[&CausalExample],
    ref_snapshot: Option<&LoraAdapterSnapshot>,
) -> Result<Vec<Vec<f32>>> {
    let Some(ref_snap) = ref_snapshot else {
        return forward_logprobs_chunked(trainer, examples, false);
    };

    let active_snap = trainer.snapshot()?;
    let eval_res = (|| -> Result<Vec<Vec<f32>>> {
        trainer.restore_snapshot(ref_snap)?;
        forward_logprobs_chunked(trainer, examples, true)
    })();
    let restore_res = trainer.restore_snapshot(&active_snap);
    let logprobs = eval_res?;
    restore_res?;
    Ok(logprobs)
}

/// Evaluates held-out DPO preference pairs with zero extra reference-model VRAM (`apply_lora =
/// false` for reference policy, `apply_lora = true` for active LoRA policy).
///
/// # Errors
///
/// Propagates GPU forward errors.
pub fn eval_dpo_dataset<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    pairs: &[DpoExample],
    beta: f32,
) -> Result<DpoEvalStats> {
    eval_dpo_dataset_with_ref(trainer, pairs, beta, None)
}

/// Evaluates held-out DPO preference pairs anchored to an optional CPU-RAM reference LoRA snapshot
/// (e.g. an `--init-adapter` SFT checkpoint) with zero extra GPU VRAM.
///
/// # Errors
///
/// Propagates GPU forward errors.
#[allow(clippy::cast_precision_loss)]
pub fn eval_dpo_dataset_with_ref<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    pairs: &[DpoExample],
    beta: f32,
    ref_snapshot: Option<&LoraAdapterSnapshot>,
) -> Result<DpoEvalStats> {
    if pairs.is_empty() {
        return Ok(DpoEvalStats {
            mean_loss: 0.0,
            accuracy: 0.0,
            mean_margin: 0.0,
            num_pairs: 0,
        });
    }
    let mut ref_examples: Vec<&CausalExample> = Vec::with_capacity(pairs.len() * 2);
    for pair in pairs {
        ref_examples.push(&pair.chosen);
        ref_examples.push(&pair.rejected);
    }
    let ref_lps = eval_ref_logprobs_batch(trainer, &ref_examples, ref_snapshot)?;
    let cur_lps = forward_logprobs_chunked(trainer, &ref_examples, true)?;

    let mut loss_sum = 0.0_f64;
    let mut margin_sum = 0.0_f64;
    let mut correct = 0_usize;
    for (idx, pair) in pairs.iter().enumerate() {
        let ref_c = &ref_lps[idx * 2];
        let ref_r = &ref_lps[idx * 2 + 1];
        let cur_c = &cur_lps[idx * 2];
        let cur_r = &cur_lps[idx * 2 + 1];
        let g = compute_dpo_token_coeffs(
            cur_c,
            ref_c,
            &pair.chosen.targets,
            cur_r,
            ref_r,
            &pair.rejected.targets,
            beta,
            1.0,
        )?;
        loss_sum += g.loss;
        margin_sum += g.chosen_reward - g.rejected_reward;
        if g.margin_correct {
            correct += 1;
        }
    }
    let n = pairs.len() as f64;
    Ok(DpoEvalStats {
        mean_loss: loss_sum / n,
        accuracy: (correct as f64) / n,
        mean_margin: margin_sum / n,
        num_pairs: pairs.len(),
    })
}

/// Held-out validation metrics for greedy generative GRPO evaluation
/// ([`GenerativeGrpoTrainer::eval_prompts`]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GrpoEvalStats {
    /// Mean verifier reward across greedy rollouts on held-out prompts.
    pub mean_reward: f64,
    /// Fraction of held-out prompts scoring `>= 0.5`.
    pub pass_rate: f64,
    /// Number of held-out prompts evaluated.
    pub num_prompts: usize,
}

/// Runs one complete zero-copy DPO mini-batch update on `trainer` (`pi_ref` evaluated with
/// `apply_lora = false`, zero duplicate model VRAM, `1.00 MiB` Apple CCE).
///
/// # Errors
///
/// Propagates validation or GPU execution errors.
pub fn dpo_step_batch<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    batch: &[&DpoExample],
    beta: f32,
    lr: f32,
) -> Result<DpoBatchStats> {
    dpo_step_batch_with_ref(trainer, batch, beta, lr, None)
}

/// Runs one complete zero-copy DPO mini-batch update anchored to an optional CPU-RAM reference LoRA
/// snapshot (`--init-adapter` SFT checkpoint) so multi-stage `SFT -> DPO` measures implicit reward
/// margins strictly relative to `pi_SFT` with zero extra GPU VRAM.
///
/// # Errors
///
/// Propagates validation or GPU execution errors.
#[allow(clippy::cast_precision_loss)]
pub fn dpo_step_batch_with_ref<B: Backend>(
    trainer: &mut CausalLoraTrainer<B>,
    batch: &[&DpoExample],
    beta: f32,
    lr: f32,
    ref_snapshot: Option<&LoraAdapterSnapshot>,
) -> Result<DpoBatchStats> {
    if batch.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "DPO batch must be non-empty".to_owned(),
        ));
    }
    let mut all_examples: Vec<&CausalExample> = Vec::with_capacity(batch.len() * 2);
    for &pair in batch {
        all_examples.push(&pair.chosen);
        all_examples.push(&pair.rejected);
    }
    let ref_lps = eval_ref_logprobs_batch(trainer, &all_examples, ref_snapshot)?;
    let cur_lps = forward_logprobs_chunked(trainer, &all_examples, true)?;

    trainer.zero_grad()?;
    let inv_b = 1.0_f32 / (batch.len() as f32);
    let mut loss_sum = 0.0_f64;
    let mut margin_sum = 0.0_f64;
    let mut correct = 0_usize;
    let mut all_coeffs: Vec<Vec<f32>> = Vec::with_capacity(batch.len() * 2);

    for (idx, &pair) in batch.iter().enumerate() {
        let ref_c = &ref_lps[idx * 2];
        let ref_r = &ref_lps[idx * 2 + 1];
        let cur_c = &cur_lps[idx * 2];
        let cur_r = &cur_lps[idx * 2 + 1];

        let dpo = compute_dpo_token_coeffs(
            cur_c,
            ref_c,
            &pair.chosen.targets,
            cur_r,
            ref_r,
            &pair.rejected.targets,
            beta,
            inv_b,
        )?;
        loss_sum += dpo.loss;
        margin_sum += dpo.chosen_reward - dpo.rejected_reward;
        if dpo.margin_correct {
            correct += 1;
        }
        all_coeffs.push(dpo.coeffs_chosen);
        all_coeffs.push(dpo.coeffs_rejected);
    }

    // Batched packed linear backward through 1.00 MiB Apple CCE
    let coeff_slices: Vec<&[f32]> = all_coeffs.iter().map(Vec::as_slice).collect();
    forward_backward_linear_chunked(trainer, &all_examples, &coeff_slices)?;

    let optim = trainer.optim_step(lr)?;
    let n = batch.len() as f64;
    Ok(DpoBatchStats {
        mean_loss: loss_sum / n,
        mean_margin: margin_sum / n,
        reward_accuracy: (correct as f64) / n,
        optim,
    })
}

/// Configuration for [`GenerativeGrpoTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerativeGrpoConfig {
    /// Number of sampled completions per prompt (`G >= 2`).
    pub group_size: usize,
    /// PPO/GRPO lower clip epsilon (`1 - clip_eps_low`).
    pub clip_eps_low: f32,
    /// PPO/GRPO upper clip epsilon (`1 + clip_eps_high`).
    pub clip_eps_high: f32,
    /// Schulman k3 KL regularization coefficient `beta_KL`.
    pub kl_coef: f32,
    /// Number of PPO/GRPO gradient epochs per collected rollout batch (`>= 1`).
    pub ppo_epochs: usize,
    /// Advantage estimation strategy (`GrpoNormalized`, `Rloo`, or `DrGrpoCentered`).
    pub advantage_mode: AdvantageMode,
    /// Policy-gradient surrogate family (`Grpo`, `Gspo`, or `Cispo`).
    #[serde(default)]
    pub policy_loss: PolicyLossKind,
    /// DAPO Dynamic Sampling: skip zero-variance unanimous prompt groups without wasting backward
    /// compute (`clade:DES-557` §1).
    #[serde(default)]
    pub dynamic_sampling: bool,
    /// DAPO Overlong Soft Reward Shaping config (`buffer_tokens = 0` disables).
    #[serde(default)]
    pub overlong_shaping: OverlongShapingConfig,
    /// Sampling parameters used for KV-cached rollout generation.
    pub sampling: SamplingParams,
    /// Deterministic PRNG seed for rollout sampling.
    pub seed: u64,
}

impl Default for GenerativeGrpoConfig {
    fn default() -> Self {
        Self {
            group_size: 4,
            clip_eps_low: 0.2,
            clip_eps_high: 0.2,
            kl_coef: 0.04,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::Rloo,
            policy_loss: PolicyLossKind::Grpo,
            dynamic_sampling: false,
            overlong_shaping: OverlongShapingConfig::default(),
            sampling: SamplingParams::default(),
            seed: 42,
        }
    }
}

impl GenerativeGrpoConfig {
    /// Returns recommended 2026 DAPO single-GPU RLVR defaults: asymmetric Clip-Higher
    /// (`0.20` / `0.28`), Dynamic Sampling (skipping zero-variance groups), and Overlong Soft
    /// Reward Shaping.
    #[must_use]
    pub fn dapo_default(max_new_tokens: usize) -> Self {
        Self {
            group_size: 4,
            clip_eps_low: 0.20,
            clip_eps_high: 0.28,
            kl_coef: 0.02,
            ppo_epochs: 1,
            advantage_mode: AdvantageMode::GrpoNormalized,
            policy_loss: PolicyLossKind::Grpo,
            dynamic_sampling: true,
            overlong_shaping: OverlongShapingConfig::dapo(max_new_tokens),
            sampling: SamplingParams {
                max_new_tokens,
                ..SamplingParams::default()
            },
            seed: 42,
        }
    }
}

/// Aggregate diagnostics for one generative GRPO / DAPO / GSPO / CISPO update step.
#[derive(Debug, Clone)]
pub struct GenerativeGrpoStats {
    /// Mean verifier reward across all `B * G` generated completions.
    pub mean_reward: f64,
    /// Mean completion length in tokens.
    pub mean_completion_len: f64,
    /// Mean total GRPO objective over the final PPO epoch.
    pub mean_loss: f64,
    /// Mean Schulman k3 KL `D_KL(pi_theta || pi_ref)`.
    pub mean_kl: f64,
    /// Mean policy Shannon entropy recorded during rollout generation.
    pub mean_entropy: f64,
    /// Fraction of generated tokens clipped by PPO ratio guard.
    pub clip_fraction: f64,
    /// Number of zero-variance prompt groups skipped by DAPO Dynamic Sampling.
    pub skipped_zero_variance_groups: usize,
    /// Mean `|train_logprob - sampling_logprob|` numerical drift (first PPO epoch).
    pub mean_sample_train_diff: f64,
    /// Maximum `|train_logprob - sampling_logprob|` numerical drift (first PPO epoch).
    pub max_sample_train_diff: f64,
    /// Optimizer diagnostics from the final PPO epoch.
    pub optim: OptimStepStats,
}

/// Single-process zero-copy generative GRPO / RLOO / Dr. GRPO trainer combining
/// [`CausalLoraTrainer`] + [`CausalSampler`] on ONE GPU-resident model (zero duplicate weights).
pub struct GenerativeGrpoTrainer<B: Backend> {
    trainer: CausalLoraTrainer<B>,
    sampler: CausalSampler<B>,
    config: GenerativeGrpoConfig,
    rng: SplitMix64,
    ref_snapshot: Option<LoraAdapterSnapshot>,
}

impl<B: Backend> std::fmt::Debug for GenerativeGrpoTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenerativeGrpoTrainer")
            .field("group_size", &self.config.group_size)
            .field("kl_coef", &self.config.kl_coef)
            .field("step", &self.trainer.step())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GenerativeGrpoTrainer<B> {
    /// Creates a single-process generative GRPO trainer wrapping `trainer`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid config or KV-cache allocation failure.
    pub fn new(trainer: CausalLoraTrainer<B>, config: GenerativeGrpoConfig) -> Result<Self> {
        if config.group_size < 2 {
            return Err(LmTrainError::Config(format!(
                "group_size must be >= 2, got {}",
                config.group_size
            )));
        }
        if config.ppo_epochs == 0 {
            return Err(LmTrainError::Config("ppo_epochs must be >= 1".to_owned()));
        }
        if !config.kl_coef.is_finite()
            || config.kl_coef < 0.0
            || !config.clip_eps_low.is_finite()
            || config.clip_eps_low < 0.0
            || config.clip_eps_low > 1.0
            || !config.clip_eps_high.is_finite()
            || config.clip_eps_high < 0.0
            || config.clip_eps_high > 10.0
            || !config.overlong_shaping.max_penalty.is_finite()
            || config.overlong_shaping.max_penalty < 0.0
        {
            return Err(LmTrainError::Config(
                "kl_coef, clip epsilons, and overlong max_penalty must be finite and within valid \
                 bounds"
                    .to_owned(),
            ));
        }
        let sampler = CausalSampler::allocate(
            trainer.model.dev.as_ref(),
            &trainer.model.config,
            256 + config.sampling.max_new_tokens,
        )?;
        let rng = SplitMix64::new(config.seed);
        Ok(Self {
            trainer,
            sampler,
            config,
            rng,
            ref_snapshot: None,
        })
    }

    /// Anchors the KL reference policy `pi_ref` to a lightweight CPU-RAM [`LoraAdapterSnapshot`]
    /// (typically captured right after loading `--init-adapter` in `SFT -> GRPO`) with zero extra
    /// GPU VRAM. Pass `None` to anchor to the frozen base model (`apply_lora = false`).
    pub fn set_ref_snapshot(&mut self, snapshot: Option<LoraAdapterSnapshot>) {
        self.ref_snapshot = snapshot;
    }

    /// Returns whether KL regularization is currently anchored to a LoRA reference snapshot.
    #[must_use]
    pub const fn has_ref_snapshot(&self) -> bool {
        self.ref_snapshot.is_some()
    }

    /// Borrows the underlying [`CausalLoraTrainer`].
    #[must_use]
    pub const fn trainer(&self) -> &CausalLoraTrainer<B> {
        &self.trainer
    }

    /// Mutably borrows the underlying [`CausalLoraTrainer`].
    pub const fn trainer_mut(&mut self) -> &mut CausalLoraTrainer<B> {
        &mut self.trainer
    }

    /// Evaluates held-out `prompts` greedily (`temperature = 0.0`) with active LoRA weights and
    /// scores each completion via `reward_fn(prompt_idx, &completion_ids)`.
    ///
    /// # Errors
    ///
    /// Propagates GPU sampling errors.
    #[allow(clippy::cast_precision_loss)]
    pub fn eval_prompts<F>(&mut self, prompts: &[&[u32]], mut reward_fn: F) -> Result<GrpoEvalStats>
    where
        F: FnMut(usize, &[u32]) -> f32,
    {
        if prompts.is_empty() {
            return Ok(GrpoEvalStats {
                mean_reward: 0.0,
                pass_rate: 0.0,
                num_prompts: 0,
            });
        }
        let greedy = SamplingParams {
            max_new_tokens: self.config.sampling.max_new_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: self.config.sampling.stop_token_ids.clone(),
        };
        let mut eval_rng = SplitMix64::new(self.config.seed ^ 0xA11C_E5EED);
        let mut reward_sum = 0.0_f64;
        let mut passes = 0_usize;
        for (idx, prompt_ids) in prompts.iter().enumerate() {
            let roll = self.sampler.generate_rollout(
                &mut self.trainer,
                prompt_ids,
                &greedy,
                true,
                &mut eval_rng,
            )?;
            let r = f64::from(reward_fn(idx, &roll.completion_ids));
            reward_sum += r;
            if r >= 0.5 {
                passes += 1;
            }
        }
        let n = prompts.len() as f64;
        Ok(GrpoEvalStats {
            mean_reward: reward_sum / n,
            pass_rate: (passes as f64) / n,
            num_prompts: prompts.len(),
        })
    }

    /// Runs one full generative RL step over `prompts`:
    /// 1. Generates `G` KV-cached rollouts per prompt with active LoRA weights (recording exact
    ///    `sampling_logprobs` & `entropies`).
    /// 2. Scores each rollout via `reward_fn(prompt_idx, &completion_ids)`.
    /// 3. Computes zero-copy reference logprobs (`apply_lora = false`).
    /// 4. Runs `ppo_epochs` of per-token GRPO/RLOO clipped surrogate + Schulman k3 KL backward
    ///    through `1.00 MiB` Apple CCE and updates LoRA weights.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn step_batch<F>(
        &mut self,
        prompts: &[&[u32]],
        lr: f32,
        mut reward_fn: F,
    ) -> Result<GenerativeGrpoStats>
    where
        F: FnMut(usize, &[u32]) -> f32,
    {
        if prompts.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "GRPO prompt batch must be non-empty".to_owned(),
            ));
        }

        struct CollectedRollout {
            example: CausalExample,
            rollout: GeneratedRollout,
            ref_logprobs: Vec<f32>,
            advantage: f32,
        }

        let g = self.config.group_size;
        let mut raw_collected: Vec<(CausalExample, GeneratedRollout, f32)> =
            Vec::with_capacity(prompts.len() * g);
        let mut reward_sum = 0.0_f64;
        let mut comp_len_sum = 0_usize;
        let mut entropy_sum = 0.0_f64;
        let mut total_comp_tokens = 0_usize;
        let mut total_sampled_rollouts = 0_usize;
        let mut skipped_zero_variance_groups = 0_usize;

        for (pi, &prompt_ids) in prompts.iter().enumerate() {
            // Prefix-sharing group rollout: prefill prompt KV ONCE for all `G` completions!
            let rollouts = self.sampler.generate_rollout_group(
                &mut self.trainer,
                prompt_ids,
                g,
                &self.config.sampling,
                true,
                &mut self.rng,
            )?;
            let mut rewards = Vec::with_capacity(g);
            for r_out in &rollouts {
                let raw_rew = reward_fn(pi, &r_out.completion_ids);
                let rew = apply_overlong_soft_shaping(
                    raw_rew,
                    r_out.completion_ids.len(),
                    self.config.sampling.max_new_tokens,
                    r_out.finished_eos,
                    self.config.overlong_shaping,
                );
                if !rew.is_finite() {
                    return Err(LmTrainError::InvalidInput(format!(
                        "reward_fn returned non-finite reward ({rew})"
                    )));
                }
                reward_sum += f64::from(rew);
                comp_len_sum += r_out.completion_ids.len();
                entropy_sum += r_out.mean_entropy();
                total_sampled_rollouts += 1;
                rewards.push(rew);
            }
            let advs = compute_advantages(&rewards, self.config.advantage_mode);
            if advs.iter().any(|a| !a.is_finite()) {
                skipped_zero_variance_groups += 1;
                continue;
            }
            if self.config.dynamic_sampling && advs.iter().all(|&a| a.abs() < 1e-8) {
                skipped_zero_variance_groups += 1;
                continue;
            }
            for (rollout, adv) in rollouts.into_iter().zip(advs) {
                let example = rollout.to_causal_example()?;
                total_comp_tokens += example.supervised_tokens();
                raw_collected.push((example, rollout, adv));
            }
        }

        let mut last_optim = OptimStepStats {
            step: self.trainer.step(),
            lr,
            grad_norm: 0.0,
            grad_scale: 1.0,
        };
        if raw_collected.is_empty() {
            let denom = total_sampled_rollouts.max(1) as f64;
            return Ok(GenerativeGrpoStats {
                mean_reward: reward_sum / denom,
                mean_completion_len: (comp_len_sum as f64) / denom,
                mean_loss: 0.0,
                mean_kl: 0.0,
                mean_entropy: entropy_sum / denom,
                clip_fraction: 0.0,
                skipped_zero_variance_groups,
                mean_sample_train_diff: 0.0,
                max_sample_train_diff: 0.0,
                optim: last_optim,
            });
        }

        // Compute all reference logprobs in a single swap pair (zero extra GPU VRAM).
        let ref_ex_refs: Vec<&CausalExample> = raw_collected.iter().map(|(e, _, _)| e).collect();
        let ref_lps =
            eval_ref_logprobs_batch(&mut self.trainer, &ref_ex_refs, self.ref_snapshot.as_ref())?;
        let collected: Vec<CollectedRollout> = raw_collected
            .into_iter()
            .zip(ref_lps)
            .map(
                |((example, rollout, advantage), ref_logprobs)| CollectedRollout {
                    example,
                    rollout,
                    ref_logprobs,
                    advantage,
                },
            )
            .collect();

        let inv_total_tokens = 1.0_f32 / (total_comp_tokens.max(1) as f32);
        let mut last_loss = 0.0_f64;
        let mut last_kl = 0.0_f64;
        let mut last_clip = 0.0_f64;
        let mut first_ep_diff_sum = 0.0_f64;
        let mut first_ep_diff_max = 0.0_f64;

        let active_ex_refs: Vec<&CausalExample> = collected.iter().map(|c| &c.example).collect();
        for ppo_ep in 0..self.config.ppo_epochs {
            self.trainer.zero_grad()?;
            let cur_lps = forward_logprobs_chunked(&mut self.trainer, &active_ex_refs, true)?;
            let mut loss_sum = 0.0_f64;
            let mut kl_sum = 0.0_f64;
            let mut clip_sum = 0.0_f64;
            let mut token_coeffs_owned: Vec<Vec<f32>> = Vec::with_capacity(collected.len());

            for (item, cur_lp) in collected.iter().zip(&cur_lps) {
                let seq_grad = compute_policy_token_coeffs(
                    self.config.policy_loss,
                    cur_lp,
                    &item.rollout.sampling_logprobs,
                    &item.ref_logprobs,
                    &item.example.targets,
                    item.advantage,
                    self.config.clip_eps_low,
                    self.config.clip_eps_high,
                    self.config.kl_coef,
                    inv_total_tokens,
                )?;
                loss_sum += seq_grad.total_loss;
                kl_sum += seq_grad.mean_kl;
                clip_sum += seq_grad.clip_fraction;
                if ppo_ep == 0 {
                    first_ep_diff_sum += seq_grad.mean_sample_train_diff;
                    if seq_grad.max_sample_train_diff > first_ep_diff_max {
                        first_ep_diff_max = seq_grad.max_sample_train_diff;
                    }
                }
                token_coeffs_owned.push(seq_grad.token_coeffs);
            }
            let coeff_slices: Vec<&[f32]> = token_coeffs_owned.iter().map(Vec::as_slice).collect();
            forward_backward_linear_chunked(&mut self.trainer, &active_ex_refs, &coeff_slices)?;
            last_optim = self.trainer.optim_step(lr)?;
            let count_f = collected.len().max(1) as f64;
            last_loss = loss_sum;
            last_kl = kl_sum / count_f;
            last_clip = clip_sum / count_f;
        }

        let sampled_denom = total_sampled_rollouts.max(1) as f64;
        let active_denom = collected.len().max(1) as f64;
        Ok(GenerativeGrpoStats {
            mean_reward: reward_sum / sampled_denom,
            mean_completion_len: (comp_len_sum as f64) / sampled_denom,
            mean_loss: last_loss,
            mean_kl: last_kl,
            mean_entropy: entropy_sum / sampled_denom,
            clip_fraction: last_clip,
            skipped_zero_variance_groups,
            mean_sample_train_diff: first_ep_diff_sum / active_denom,
            max_sample_train_diff: first_ep_diff_max,
            optim: last_optim,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_match_finite_difference_gradients_for_grpo_and_dpo() {
        let targets = vec![CCE_IGNORE_INDEX, 5, 7, 9, CCE_IGNORE_INDEX];
        let cur = vec![0.0_f32, -1.2, -0.8, -2.1, 0.0];
        let sample = vec![-1.15_f32, -0.85, -2.0];
        let ref_lp = vec![0.0_f32, -1.5, -0.6, -1.9, 0.0];

        let g = compute_grpo_token_coeffs(
            &cur,
            &sample,
            &ref_lp,
            &targets,
            0.75,
            0.2,
            0.2,
            0.05,
            1.0 / 3.0,
        )
        .expect("grpo coeffs");
        let eps = 1e-4_f32;
        for t in [1_usize, 2, 3] {
            let mut plus = cur.clone();
            let mut minus = cur.clone();
            plus[t] += eps;
            minus[t] -= eps;
            let lp = compute_grpo_token_coeffs(
                &plus,
                &sample,
                &ref_lp,
                &targets,
                0.75,
                0.2,
                0.2,
                0.05,
                1.0 / 3.0,
            )
            .expect("plus")
            .total_loss;
            let lm = compute_grpo_token_coeffs(
                &minus,
                &sample,
                &ref_lp,
                &targets,
                0.75,
                0.2,
                0.2,
                0.05,
                1.0 / 3.0,
            )
            .expect("minus")
            .total_loss;
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (f64::from(g.token_coeffs[t]) - fd).abs() < 1e-3,
                "GRPO grad mismatch at t={t}: got={}, fd={fd}",
                g.token_coeffs[t]
            );
        }

        // DPO finite-difference check
        let tc = vec![CCE_IGNORE_INDEX, 3, 4, CCE_IGNORE_INDEX];
        let tr = vec![CCE_IGNORE_INDEX, 8, 9, CCE_IGNORE_INDEX];
        let cc = vec![0.0_f32, -1.0, -0.9, 0.0];
        let rc = vec![0.0_f32, -1.4, -1.1, 0.0];
        let cr = vec![0.0_f32, -0.7, -1.3, 0.0];
        let rr = vec![0.0_f32, -0.8, -1.0, 0.0];
        let dpo = compute_dpo_token_coeffs(&cc, &rc, &tc, &cr, &rr, &tr, 0.1, 1.0).expect("dpo");
        for t in [1_usize, 2] {
            let mut p = cc.clone();
            let mut m = cc.clone();
            p[t] += eps;
            m[t] -= eps;
            let lp = compute_dpo_token_coeffs(&p, &rc, &tc, &cr, &rr, &tr, 0.1, 1.0)
                .expect("p")
                .loss;
            let lm = compute_dpo_token_coeffs(&m, &rc, &tc, &cr, &rr, &tr, 0.1, 1.0)
                .expect("m")
                .loss;
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (f64::from(dpo.coeffs_chosen[t]) - fd).abs() < 1e-3,
                "DPO chosen grad mismatch at t={t}: got={}, fd={fd}",
                dpo.coeffs_chosen[t]
            );
        }
    }
}
