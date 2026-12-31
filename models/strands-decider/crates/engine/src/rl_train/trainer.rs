//! Stateful single-process GRPO / RLOO / exact-expected-reward RL trainer.

use super::{
    RlBatchStats, RlConfig, RolloutGroup, SplitMix64, compute_advantages,
    exact_expected_reward_loss_and_grad, grpo_loss_and_grad, policy_log_probs_f64,
};
use crate::{
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    lora_train::{LoraExample, LoraTrainer, OptimStepStats},
};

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
