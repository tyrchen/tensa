//! Real single-process Shared-Weight GRPO/RLVR & On-Policy Knowledge Distillation loops powered
//! by [`SharedBaseModelBridge`] (`TrainPhase` <-> `RolloutPhase`), [`ContinuousBatchEngine`]
//! (Paged KV + Radix Prefix Cache), and zero-copy [`crate::SharedLoraOverlay`].
//!
//! Eliminates dual-VRAM base-weight duplication and weight-serialization drift between rollout
//! engines and training loops:
//! 1. `RolloutPhase`: generates all `B * G` rollouts concurrently on the shared frozen base model
//!    (`Arc::ptr_eq`) + zero-copy `SharedLoraOverlay` + Radix Prefix Cache.
//! 2. `TrainPhase`: scores completions, computes exact per-token GRPO/DAPO/GSPO/CISPO or on-policy
//!    reverse-KL distillation gradients via `1.00 MiB` Apple CCE, updates LoRA weights, and bumps
//!    `adapter_revision`.
//! 3. Next `RolloutPhase`: atomically invalidates stale KV blocks, rotates the prefix-cache root
//!    seed, and immediately exposes the updated LoRA weights with zero weight copy.
#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{CCE_IGNORE_INDEX, CceParams, PagedInferBackend, ReadoutLossMode, TrainBackend};

use crate::{
    continuous_batch::{BatchRequest, ContinuousBatchConfig, FinishReason},
    data::CausalExample,
    decoder::{LayerAttnMode, encode_decoder_layer_forward},
    error::{LmTrainError, Result},
    full::TeacherForwardScratch,
    lora::{
        CausalLoraConfig, CausalLoraTrainer, LoraAdapterSnapshot, OptimStepStats, PackedSeq,
        SplitMix64, read_f32_host, validate_causal_example,
    },
    model::CausalLmModel,
    rl::{GenerativeGrpoConfig, GenerativeGrpoStats, GrpoEvalStats, compute_advantages},
    rl_policy::{apply_overlong_soft_shaping, compute_policy_token_coeffs},
    sampler::SamplingParams,
    shared_bridge::{SharedBaseModelBridge, SharedBridgeMemoryReport, TrainPhase},
};

const SHARED_RL_MAX_PACK_TOKENS: usize = 4096;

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
            if end > start && tok_acc + next_len > SHARED_RL_MAX_PACK_TOKENS {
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
            if end > start && tok_acc + next_len > SHARED_RL_MAX_PACK_TOKENS {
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

fn extract_supervised_logprobs(lps: &[f32], targets: &[u32]) -> Vec<f32> {
    lps.iter()
        .zip(targets)
        .filter_map(|(&lp, &t)| (t != CCE_IGNORE_INDEX).then_some(lp))
        .collect()
}

/// Telemetry returned by one [`SharedGrpoTrainer::step_batch`] cycle.
#[derive(Debug, Clone)]
pub struct SharedGrpoStepStats {
    /// Standard GRPO / DAPO / GSPO / CISPO policy-optimization metrics.
    pub grpo: GenerativeGrpoStats,
    /// Shared-weight VRAM & KV-invalidation lifecycle report.
    pub memory: SharedBridgeMemoryReport,
    /// Total prompt tokens served from `RadixPrefixCache` during this cycle's rollout phase.
    pub cached_prompt_tokens: usize,
    /// Exact frozen base-model VRAM saved in MiB (`Arc::ptr_eq` single allocation).
    pub shared_base_vram_saved_mb: f64,
    /// Cumulative KV-cache revision invalidations across adapter updates.
    pub kv_invalidations: u64,
    /// Completed `RolloutPhase -> TrainPhase` cycles executed so far.
    pub rollout_train_cycles: u64,
    /// Trainer adapter revision after this step.
    pub adapter_revision: u64,
}

/// Real single-process GRPO / RLOO / DAPO / GSPO / CISPO trainer built directly over
/// [`SharedBaseModelBridge`] (`ContinuousBatchEngine` Paged KV + Radix Prefix Cache for
/// `RolloutPhase` + `CausalLoraTrainer` for `TrainPhase`, sharing ONE `Arc<CausalLmModel>`).
pub struct SharedGrpoTrainer<B: Backend> {
    bridge: Option<SharedBaseModelBridge<B, TrainPhase>>,
    config: GenerativeGrpoConfig,
    rng: SplitMix64,
    ref_snapshot: Option<LoraAdapterSnapshot>,
}

impl<B: Backend> std::fmt::Debug for SharedGrpoTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedGrpoTrainer")
            .field("group_size", &self.config.group_size)
            .field("kl_coef", &self.config.kl_coef)
            .field("step", &self.bridge.as_ref().map(|b| b.trainer().step()))
            .finish_non_exhaustive()
    }
}

impl<B: PagedInferBackend + tensa_ops::TrainBackend> SharedGrpoTrainer<B> {
    /// Creates a new [`SharedGrpoTrainer`] attaching both [`CausalLoraTrainer`] and
    /// [`crate::ContinuousBatchEngine`] to the **same** `Arc<CausalLmModel<B>>`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid config or GPU allocation failure.
    pub fn new(
        model: Arc<CausalLmModel<B>>,
        lora_cfg: CausalLoraConfig,
        batch_cfg: ContinuousBatchConfig,
        grpo_cfg: GenerativeGrpoConfig,
    ) -> Result<Self> {
        let bridge = SharedBaseModelBridge::new(model, lora_cfg, batch_cfg)?;
        Self::from_bridge(bridge, grpo_cfg)
    }
}

impl<B: Backend> SharedGrpoTrainer<B> {
    /// Wraps an existing [`SharedBaseModelBridge<B, TrainPhase>`] with GRPO configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid GRPO hyperparameters.
    pub fn from_bridge(
        bridge: SharedBaseModelBridge<B, TrainPhase>,
        config: GenerativeGrpoConfig,
    ) -> Result<Self> {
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
        let rng = SplitMix64::new(config.seed);
        Ok(Self {
            bridge: Some(bridge),
            config,
            rng,
            ref_snapshot: None,
        })
    }

    fn bridge_ref(&self) -> Result<&SharedBaseModelBridge<B, TrainPhase>> {
        self.bridge
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))
    }

    fn bridge_mut(&mut self) -> Result<&mut SharedBaseModelBridge<B, TrainPhase>> {
        self.bridge
            .as_mut()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))
    }

    /// Borrows the underlying [`SharedBaseModelBridge<B, TrainPhase>`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn bridge(&self) -> Result<&SharedBaseModelBridge<B, TrainPhase>> {
        self.bridge_ref()
    }

    /// Borrows the underlying [`CausalLoraTrainer`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn trainer(&self) -> Result<&CausalLoraTrainer<B>> {
        Ok(self.bridge_ref()?.trainer())
    }

    /// Mutably borrows the underlying [`CausalLoraTrainer`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn trainer_mut(&mut self) -> Result<&mut CausalLoraTrainer<B>> {
        Ok(self.bridge_mut()?.trainer_mut())
    }

    /// Anchors the KL reference policy `pi_ref` to a CPU-RAM [`LoraAdapterSnapshot`] (`None`
    /// anchors to the frozen base model with `apply_lora = false`).
    pub fn set_ref_snapshot(&mut self, snapshot: Option<LoraAdapterSnapshot>) {
        self.ref_snapshot = snapshot;
    }

    /// Returns exact shared-vs-standalone VRAM & KV-invalidation accounting telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn memory_report(&self) -> Result<SharedBridgeMemoryReport> {
        Ok(self.bridge_ref()?.memory_report())
    }

    /// Releases ownership back into the underlying [`SharedBaseModelBridge<B, TrainPhase>`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn into_bridge(mut self) -> Result<SharedBaseModelBridge<B, TrainPhase>> {
        self.bridge
            .take()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))
    }
}

impl<B: PagedInferBackend + TrainBackend> SharedGrpoTrainer<B> {
    /// Evaluates held-out `prompts` greedily in [`crate::RolloutPhase`] using the shared base
    /// model and synced zero-copy LoRA overlay, then transitions back to [`TrainPhase`].
    ///
    /// # Errors
    ///
    /// Propagates GPU rollout or invariant errors.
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
        let requests: Vec<BatchRequest> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| BatchRequest {
                prompt_ids: p.to_vec(),
                params: greedy.clone(),
                seed: self.config.seed ^ 0xA11C_E5EED_u64.wrapping_add(i as u64),
            })
            .collect();

        let train_bridge = self
            .bridge
            .take()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))?;
        let (back, completed_res) = train_bridge.run_rollout_cycle(|ro| ro.run_rollouts(requests));
        self.bridge = Some(back);
        let completed = completed_res?;

        let mut reward_sum = 0.0_f64;
        let mut passes = 0_usize;
        for (idx, item) in completed.iter().enumerate() {
            let r = f64::from(reward_fn(idx, &item.completion_ids));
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

    /// Runs one complete single-process shared-weight GRPO cycle:
    /// 1. Transitions `TrainPhase -> RolloutPhase`, syncing zero-copy LoRA buffers and atomically
    ///    invalidating stale KV blocks whenever `adapter_revision` advanced.
    /// 2. Generates `prompts.len() * group_size` completions through
    ///    [`crate::ContinuousBatchEngine`] (Paged KV + Radix Prefix Cache).
    /// 3. Transitions `RolloutPhase -> TrainPhase` (`rollout_train_cycles += 1`).
    /// 4. Scores completions, computes group advantages, evaluates exact on-policy & reference
    ///    logprobs in `1.00 MiB` Apple CCE, and runs `ppo_epochs` LoRA policy updates (bumping
    ///    `adapter_revision`).
    ///
    /// # Errors
    ///
    /// Propagates validation, rollout, or GPU training errors.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn step_batch<F>(
        &mut self,
        prompts: &[&[u32]],
        lr: f32,
        mut reward_fn: F,
    ) -> Result<SharedGrpoStepStats>
    where
        F: FnMut(usize, &[u32]) -> f32,
    {
        if prompts.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "GRPO prompt batch must be non-empty".to_owned(),
            ));
        }

        let g = self.config.group_size;
        let mut requests = Vec::with_capacity(prompts.len() * g);
        for &prompt_ids in prompts {
            for _ in 0..g {
                requests.push(BatchRequest {
                    prompt_ids: prompt_ids.to_vec(),
                    params: self.config.sampling.clone(),
                    seed: self.rng.next_u64(),
                });
            }
        }

        // Phase 1: RolloutPhase (auto-syncs zero-copy LoRA overlay & invalidates stale KV cache).
        let train_bridge = self
            .bridge
            .take()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))?;
        let (back, completed_res) = train_bridge.run_rollout_cycle(|ro| ro.run_rollouts(requests));
        self.bridge = Some(back);
        let completed = completed_res?;

        // Phase 2: TrainPhase — score rollouts, compute group advantages, update LoRA policy.
        let mut cached_prompt_tokens = 0_usize;
        let mut reward_sum = 0.0_f64;
        let mut comp_len_sum = 0_usize;
        let mut total_comp_tokens = 0_usize;
        let mut total_sampled_rollouts = 0_usize;
        let mut skipped_zero_variance_groups = 0_usize;

        struct ActiveRollout {
            example: CausalExample,
            advantage: f32,
            old_sample_lps: Vec<f32>,
            ref_lps: Vec<f32>,
        }

        let mut raw_examples: Vec<(CausalExample, f32)> = Vec::with_capacity(completed.len());
        for (pi, group_slice) in completed.chunks_exact(g).enumerate() {
            let mut rewards = Vec::with_capacity(g);
            for item in group_slice {
                cached_prompt_tokens += item.cached_prompt_tokens;
                let raw_rew = reward_fn(pi, &item.completion_ids);
                let finished_eos = item.finish_reason == FinishReason::Stop;
                let rew = apply_overlong_soft_shaping(
                    raw_rew,
                    item.completion_ids.len(),
                    self.config.sampling.max_new_tokens,
                    finished_eos,
                    self.config.overlong_shaping,
                );
                if !rew.is_finite() {
                    return Err(LmTrainError::InvalidInput(format!(
                        "reward_fn returned non-finite reward ({rew})"
                    )));
                }
                reward_sum += f64::from(rew);
                comp_len_sum += item.completion_ids.len();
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
            for (item, adv) in group_slice.iter().zip(advs) {
                if item.completion_ids.is_empty() {
                    continue;
                }
                let ex = CausalExample::from_prompt_completion(
                    &item.prompt_ids,
                    &item.completion_ids,
                    0,
                )?;
                total_comp_tokens += ex.supervised_tokens();
                raw_examples.push((ex, adv));
            }
        }

        let bridge = self
            .bridge
            .as_mut()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))?;
        let mut last_optim = OptimStepStats {
            step: bridge.trainer().step(),
            lr,
            grad_norm: 0.0,
            grad_scale: 1.0,
        };
        if raw_examples.is_empty() {
            let mem = bridge.memory_report();
            let denom = total_sampled_rollouts.max(1) as f64;
            return Ok(SharedGrpoStepStats {
                grpo: GenerativeGrpoStats {
                    mean_reward: reward_sum / denom,
                    mean_completion_len: (comp_len_sum as f64) / denom,
                    mean_loss: 0.0,
                    mean_kl: 0.0,
                    mean_entropy: 0.0,
                    clip_fraction: 0.0,
                    skipped_zero_variance_groups,
                    mean_sample_train_diff: 0.0,
                    max_sample_train_diff: 0.0,
                    optim: last_optim,
                },
                memory: mem,
                cached_prompt_tokens,
                shared_base_vram_saved_mb: mem.shared_base_vram_saved_mb(),
                kv_invalidations: mem.kv_invalidations,
                rollout_train_cycles: mem.rollout_train_cycles,
                adapter_revision: mem.adapter_revision,
            });
        }

        let ex_refs: Vec<&CausalExample> = raw_examples.iter().map(|(e, _)| e).collect();
        let ref_lps_all =
            eval_ref_logprobs_batch(bridge.trainer_mut(), &ex_refs, self.ref_snapshot.as_ref())?;
        // Exact pre-update active-policy logprobs (`pi_{theta_old}`) evaluated in 1 MiB Apple CCE.
        let old_lps_all = forward_logprobs_chunked(bridge.trainer_mut(), &ex_refs, true)?;

        let mut entropy_sum = 0.0_f64;
        let mut entropy_toks = 0_usize;
        let mut collected = Vec::with_capacity(raw_examples.len());
        for (((example, advantage), ref_lps), old_full) in
            raw_examples.into_iter().zip(ref_lps_all).zip(old_lps_all)
        {
            let old_sample_lps = extract_supervised_logprobs(&old_full, &example.targets);
            for &lp in &old_sample_lps {
                entropy_sum -= f64::from(lp);
                entropy_toks += 1;
            }
            collected.push(ActiveRollout {
                example,
                advantage,
                old_sample_lps,
                ref_lps,
            });
        }

        let inv_total_tokens = 1.0_f32 / (total_comp_tokens.max(1) as f32);
        let mut last_loss = 0.0_f64;
        let mut last_kl = 0.0_f64;
        let mut last_clip = 0.0_f64;
        let mut first_ep_diff_sum = 0.0_f64;
        let mut first_ep_diff_max = 0.0_f64;
        let active_ex_refs: Vec<&CausalExample> = collected.iter().map(|c| &c.example).collect();

        for ppo_ep in 0..self.config.ppo_epochs {
            let tr = bridge.trainer_mut();
            tr.zero_grad()?;
            let cur_lps = forward_logprobs_chunked(tr, &active_ex_refs, true)?;
            let mut loss_sum = 0.0_f64;
            let mut kl_sum = 0.0_f64;
            let mut clip_sum = 0.0_f64;
            let mut token_coeffs_owned: Vec<Vec<f32>> = Vec::with_capacity(collected.len());

            for (item, cur_lp) in collected.iter().zip(&cur_lps) {
                let seq_grad = compute_policy_token_coeffs(
                    self.config.policy_loss,
                    cur_lp,
                    &item.old_sample_lps,
                    &item.ref_lps,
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
            forward_backward_linear_chunked(tr, &active_ex_refs, &coeff_slices)?;
            last_optim = tr.optim_step(lr)?;
            let count_f = collected.len().max(1) as f64;
            last_loss = loss_sum;
            last_kl = kl_sum / count_f;
            last_clip = clip_sum / count_f;
        }

        let mem = bridge.memory_report();
        let sampled_denom = total_sampled_rollouts.max(1) as f64;
        let active_denom = collected.len().max(1) as f64;
        Ok(SharedGrpoStepStats {
            grpo: GenerativeGrpoStats {
                mean_reward: reward_sum / sampled_denom,
                mean_completion_len: (comp_len_sum as f64) / sampled_denom,
                mean_loss: last_loss,
                mean_kl: last_kl,
                mean_entropy: entropy_sum / (entropy_toks.max(1) as f64),
                clip_fraction: last_clip,
                skipped_zero_variance_groups,
                mean_sample_train_diff: first_ep_diff_sum / active_denom,
                max_sample_train_diff: first_ep_diff_max,
                optim: last_optim,
            },
            memory: mem,
            cached_prompt_tokens,
            shared_base_vram_saved_mb: mem.shared_base_vram_saved_mb(),
            kv_invalidations: mem.kv_invalidations,
            rollout_train_cycles: mem.rollout_train_cycles,
            adapter_revision: mem.adapter_revision,
        })
    }
}

/// Evaluates exact per-token target log-probabilities for a frozen teacher [`CausalLmModel`]
/// using [`TeacherForwardScratch`] + `1.00 MiB` Apple CCE (zero `[S, V]` logits materialization).
///
/// # Errors
///
/// Propagates validation, allocation, or GPU execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn eval_teacher_token_logprobs_1mib<B: TrainBackend>(
    teacher: &CausalLmModel<B>,
    scratch: &mut TeacherForwardScratch<B>,
    examples: &[&CausalExample],
) -> Result<Vec<Vec<f32>>> {
    if examples.is_empty() {
        return Ok(Vec::new());
    }
    let mut total_s = 0_usize;
    let mut max_seq_len = 0_usize;
    let mut segs = Vec::with_capacity(examples.len());
    for &ex in examples {
        validate_causal_example(ex)?;
        let len = ex.seq_len();
        segs.push(PackedSeq {
            offset: total_s,
            len,
        });
        total_s += len;
        max_seq_len = max_seq_len.max(len);
    }

    let dev = teacher.dev.as_ref();
    let cfg = &teacher.config;
    let d = cfg.hidden_size;
    scratch.ensure_capacity(dev, cfg, total_s, max_seq_len)?;

    let mut ids_i32 = Vec::with_capacity(total_s);
    let mut pos_ids = Vec::with_capacity(total_s);
    let mut targets = Vec::with_capacity(total_s);
    for &ex in examples {
        ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
        pos_ids.extend(0..ex.seq_len() as u32);
        targets.extend_from_slice(&ex.targets);
    }
    let ones = vec![1.0_f32; total_s];
    let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
    let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
    let tgt_buf = dev.device_buffer_from_slice(&targets)?;
    let wt_buf = dev.device_buffer_from_slice(&ones)?;
    let loss_host = dev.alloc_zeroed_buffer((total_s * 4).max(16), Placement::Host)?;
    let logprob_host = dev.alloc_zeroed_buffer((total_s * 4).max(16), Placement::Host)?;

    let mut batch = dev.begin_batch()?;
    teacher.ops.embed_lookup_bf16(
        &mut batch,
        ids_buf.view(),
        teacher.embed_tokens.view(),
        scratch.ping.view(),
        total_s,
        d,
        cfg.vocab_size,
        cfg.embed_scale(),
    )?;
    batch.barrier()?;

    let bufs = scratch.as_decoder_bufs();
    for l in 0..cfg.num_hidden_layers {
        let (h_in, h_out) = if l.is_multiple_of(2) {
            (scratch.ping.view(), scratch.pong.view())
        } else {
            (scratch.pong.view(), scratch.ping.view())
        };
        encode_decoder_layer_forward(
            teacher,
            &teacher.layers[l],
            &scratch.rope,
            &bufs,
            None,
            LayerAttnMode::Packed { segs: &segs },
            &mut batch,
            h_in,
            Some(h_out),
            pos_buf.view(),
            total_s,
        )?;
    }
    let pre_final = if cfg.num_hidden_layers.is_multiple_of(2) {
        scratch.ping.view()
    } else {
        scratch.pong.view()
    };
    teacher.ops.rmsnorm_bf16(
        &mut batch,
        pre_final,
        teacher.final_norm.view(),
        scratch.final_hidden.view(),
        total_s,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;

    let cce_params = CceParams {
        seq_len: total_s,
        vocab: cfg.vocab_size,
        hidden_dim: d,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
        temperature: 1.0,
    };
    teacher.ops.chunked_logprobs_fwd_bf16(
        &mut batch,
        &scratch.final_hidden,
        teacher.lm_head_weight(),
        &tgt_buf,
        &wt_buf,
        &loss_host,
        &logprob_host,
        &scratch.cce_scratch,
        &cce_params,
    )?;
    batch.commit_and_wait()?;

    let all_lps = read_f32_host::<B>(&logprob_host, total_s)?;
    Ok(segs
        .iter()
        .map(|seg| all_lps[seg.offset..seg.offset + seg.len].to_vec())
        .collect())
}

/// Configuration for [`SharedOnPolicyDistillTrainer`] (on-policy reverse-KL / GKD distillation
/// over [`SharedBaseModelBridge`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OnPolicyDistillConfig {
    /// Student rollout sampling parameters executed during `RolloutPhase`.
    pub sampling: SamplingParams,
    /// Number of student rollouts sampled per prompt (`>= 1`).
    pub rollouts_per_prompt: usize,
    /// Weight on exact Schulman k3 reverse-KL $D_{\text{KL}}(\pi_\theta \| \pi_{\text{teacher}})$
    /// (`>= 0.0`, default `1.0`).
    pub kl_weight: f32,
    /// Optional NLL anchor weight on sampled completions (`>= 0.0`, default `0.0`).
    pub nll_weight: f32,
    /// Log-ratio clamp bound for numerical stability (`> 0.0`, default `10.0`).
    pub log_ratio_clip: f32,
    /// Deterministic PRNG seed for student rollout sampling.
    pub seed: u64,
}

impl Default for OnPolicyDistillConfig {
    fn default() -> Self {
        Self {
            sampling: SamplingParams::default(),
            rollouts_per_prompt: 1,
            kl_weight: 1.0,
            nll_weight: 0.0,
            log_ratio_clip: 10.0,
            seed: 42,
        }
    }
}

/// Telemetry returned by one [`SharedOnPolicyDistillTrainer`] rollout+distill cycle.
#[derive(Debug, Clone)]
pub struct SharedOnPolicyDistillStats {
    /// Mean Schulman k3 reverse-KL $D_{\text{KL}}(\pi_\theta \| \pi_{\text{teacher}})$ over
    /// student-generated completion tokens.
    pub mean_reverse_kl: f64,
    /// Mean total distillation objective across completion tokens.
    pub mean_loss: f64,
    /// Mean student completion length in tokens.
    pub mean_completion_len: f64,
    /// Prompt tokens served directly from `RadixPrefixCache`.
    pub cached_prompt_tokens: usize,
    /// Optimizer step diagnostics.
    pub optim: OptimStepStats,
    /// Shared-weight VRAM & KV-invalidation lifecycle report.
    pub memory: SharedBridgeMemoryReport,
    /// Exact frozen base-model VRAM saved in MiB.
    pub shared_base_vram_saved_mb: f64,
    /// Cumulative KV-cache revision invalidations.
    pub kv_invalidations: u64,
    /// Completed `RolloutPhase -> TrainPhase` cycles.
    pub rollout_train_cycles: u64,
    /// Trainer adapter revision after update.
    pub adapter_revision: u64,
}

/// Single-process On-Policy Knowledge Distillation trainer built over [`SharedBaseModelBridge`]:
/// student generates trajectories in `RolloutPhase` (shared base weights, zero-copy LoRA overlay,
/// Paged KV, and Radix Prefix Cache), then transitions to `TrainPhase` to minimize reverse-KL
/// against a frozen teacher (or base self-distillation) using `1.00 MiB` Apple CCE.
pub struct SharedOnPolicyDistillTrainer<B: Backend> {
    bridge: Option<SharedBaseModelBridge<B, TrainPhase>>,
    config: OnPolicyDistillConfig,
    rng: SplitMix64,
}

impl<B: Backend> std::fmt::Debug for SharedOnPolicyDistillTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedOnPolicyDistillTrainer")
            .field("kl_weight", &self.config.kl_weight)
            .field("rollouts_per_prompt", &self.config.rollouts_per_prompt)
            .finish_non_exhaustive()
    }
}

impl<B: PagedInferBackend + tensa_ops::TrainBackend> SharedOnPolicyDistillTrainer<B> {
    /// Creates a new [`SharedOnPolicyDistillTrainer`] sharing `model` between student training and
    /// student on-policy rollout generation.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid config or GPU allocation failure.
    pub fn new(
        model: Arc<CausalLmModel<B>>,
        lora_cfg: CausalLoraConfig,
        batch_cfg: ContinuousBatchConfig,
        distill_cfg: OnPolicyDistillConfig,
    ) -> Result<Self> {
        let bridge = SharedBaseModelBridge::new(model, lora_cfg, batch_cfg)?;
        Self::from_bridge(bridge, distill_cfg)
    }
}

impl<B: Backend> SharedOnPolicyDistillTrainer<B> {
    /// Wraps an existing [`SharedBaseModelBridge<B, TrainPhase>`] with on-policy distillation
    /// settings.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid hyperparameters.
    pub fn from_bridge(
        bridge: SharedBaseModelBridge<B, TrainPhase>,
        config: OnPolicyDistillConfig,
    ) -> Result<Self> {
        if config.rollouts_per_prompt == 0 {
            return Err(LmTrainError::Config(
                "rollouts_per_prompt must be >= 1".to_owned(),
            ));
        }
        if !config.kl_weight.is_finite()
            || config.kl_weight < 0.0
            || !config.nll_weight.is_finite()
            || config.nll_weight < 0.0
            || !config.log_ratio_clip.is_finite()
            || config.log_ratio_clip <= 0.0
        {
            return Err(LmTrainError::Config(
                "on-policy distill weights and log_ratio_clip must be finite and valid".to_owned(),
            ));
        }
        let rng = SplitMix64::new(config.seed);
        Ok(Self {
            bridge: Some(bridge),
            config,
            rng,
        })
    }

    /// Borrows the underlying [`SharedBaseModelBridge<B, TrainPhase>`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn bridge(&self) -> Result<&SharedBaseModelBridge<B, TrainPhase>> {
        self.bridge
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))
    }

    /// Returns exact shared-weight VRAM & lifecycle telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn memory_report(&self) -> Result<SharedBridgeMemoryReport> {
        Ok(self.bridge()?.memory_report())
    }

    /// Releases ownership back into [`SharedBaseModelBridge<B, TrainPhase>`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] only if internal bridge state is unavailable.
    pub fn into_bridge(mut self) -> Result<SharedBaseModelBridge<B, TrainPhase>> {
        self.bridge
            .take()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))
    }
}

impl<B: PagedInferBackend + TrainBackend> SharedOnPolicyDistillTrainer<B> {
    /// Runs one complete on-policy distillation cycle against an external frozen teacher
    /// [`CausalLmModel`] (using `1.00 MiB` Apple CCE with zero `[S, V]` logits materialization).
    ///
    /// # Errors
    ///
    /// Propagates validation, rollout, or GPU execution errors.
    pub fn step_batch_with_teacher(
        &mut self,
        prompts: &[&[u32]],
        teacher: &CausalLmModel<B>,
        teacher_scratch: &mut TeacherForwardScratch<B>,
        lr: f32,
    ) -> Result<SharedOnPolicyDistillStats> {
        self.step_batch_inner(prompts, Some((teacher, teacher_scratch)), lr)
    }

    /// Runs one on-policy self-distillation cycle anchored to the frozen base model
    /// (`apply_lora = false`, zero extra teacher VRAM).
    ///
    /// # Errors
    ///
    /// Propagates validation, rollout, or GPU execution errors.
    pub fn step_batch_self_distill(
        &mut self,
        prompts: &[&[u32]],
        lr: f32,
    ) -> Result<SharedOnPolicyDistillStats> {
        self.step_batch_inner(prompts, None, lr)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn step_batch_inner(
        &mut self,
        prompts: &[&[u32]],
        teacher_opt: Option<(&CausalLmModel<B>, &mut TeacherForwardScratch<B>)>,
        lr: f32,
    ) -> Result<SharedOnPolicyDistillStats> {
        if prompts.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "on-policy distill prompt batch must be non-empty".to_owned(),
            ));
        }
        let rpp = self.config.rollouts_per_prompt;
        let mut requests = Vec::with_capacity(prompts.len() * rpp);
        for &p in prompts {
            for _ in 0..rpp {
                requests.push(BatchRequest {
                    prompt_ids: p.to_vec(),
                    params: self.config.sampling.clone(),
                    seed: self.rng.next_u64(),
                });
            }
        }

        // Phase 1: Student on-policy RolloutPhase (shared frozen base + zero-copy LoRA overlay).
        let train_bridge = self
            .bridge
            .take()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))?;
        let (back, completed_res) = train_bridge.run_rollout_cycle(|ro| ro.run_rollouts(requests));
        self.bridge = Some(back);
        let completed = completed_res?;

        let mut cached_prompt_tokens = 0_usize;
        let mut comp_len_sum = 0_usize;
        let mut examples = Vec::with_capacity(completed.len());
        let mut total_sup = 0_usize;
        for item in &completed {
            cached_prompt_tokens += item.cached_prompt_tokens;
            comp_len_sum += item.completion_ids.len();
            if item.completion_ids.is_empty() {
                continue;
            }
            let ex =
                CausalExample::from_prompt_completion(&item.prompt_ids, &item.completion_ids, 0)?;
            total_sup += ex.supervised_tokens();
            examples.push(ex);
        }

        let bridge = self
            .bridge
            .as_mut()
            .ok_or_else(|| LmTrainError::Config("SharedBaseModelBridge unavailable".to_owned()))?;
        if examples.is_empty() || total_sup == 0 {
            let mem = bridge.memory_report();
            return Ok(SharedOnPolicyDistillStats {
                mean_reverse_kl: 0.0,
                mean_loss: 0.0,
                mean_completion_len: 0.0,
                cached_prompt_tokens,
                optim: OptimStepStats {
                    step: bridge.trainer().step(),
                    lr,
                    grad_norm: 0.0,
                    grad_scale: 1.0,
                },
                memory: mem,
                shared_base_vram_saved_mb: mem.shared_base_vram_saved_mb(),
                kv_invalidations: mem.kv_invalidations,
                rollout_train_cycles: mem.rollout_train_cycles,
                adapter_revision: mem.adapter_revision,
            });
        }

        // Phase 2: TrainPhase — score on-policy student trajectories with teacher & update LoRA.
        let ex_refs: Vec<&CausalExample> = examples.iter().collect();
        let teacher_lps = match teacher_opt {
            Some((teacher, t_scratch)) => {
                eval_teacher_token_logprobs_1mib(teacher, t_scratch, &ex_refs)?
            }
            None => forward_logprobs_chunked(bridge.trainer_mut(), &ex_refs, false)?,
        };
        let student_lps = forward_logprobs_chunked(bridge.trainer_mut(), &ex_refs, true)?;

        let inv_n = 1.0_f64 / (total_sup as f64);
        let kl_w = f64::from(self.config.kl_weight);
        let nll_w = f64::from(self.config.nll_weight);
        let clip = f64::from(self.config.log_ratio_clip);

        let mut kl_sum = 0.0_f64;
        let mut total_loss = 0.0_f64;
        let mut all_coeffs: Vec<Vec<f32>> = Vec::with_capacity(examples.len());

        for ((ex, s_lp), t_lp) in examples.iter().zip(&student_lps).zip(&teacher_lps) {
            let mut coeffs = vec![0.0_f32; ex.seq_len()];
            for idx in 0..ex.seq_len() {
                if ex.targets[idx] == CCE_IGNORE_INDEX {
                    continue;
                }
                let s = f64::from(s_lp[idx]);
                let t = f64::from(t_lp[idx]);
                let delta = (t - s).clamp(-clip, clip);
                let exp_d = delta.exp();
                let kl_t = exp_d - delta - 1.0;
                let d_kl_ds = 1.0 - exp_d;
                kl_sum += kl_t;
                total_loss += inv_n * (kl_w * kl_t - nll_w * s);
                coeffs[idx] = (inv_n * (kl_w * d_kl_ds - nll_w)) as f32;
            }
            all_coeffs.push(coeffs);
        }

        let tr = bridge.trainer_mut();
        tr.zero_grad()?;
        let coeff_slices: Vec<&[f32]> = all_coeffs.iter().map(Vec::as_slice).collect();
        forward_backward_linear_chunked(tr, &ex_refs, &coeff_slices)?;
        let optim = tr.optim_step(lr)?;
        let mem = bridge.memory_report();

        Ok(SharedOnPolicyDistillStats {
            mean_reverse_kl: kl_sum / (total_sup as f64),
            mean_loss: total_loss,
            mean_completion_len: (comp_len_sum as f64) / (completed.len().max(1) as f64),
            cached_prompt_tokens,
            optim,
            memory: mem,
            shared_base_vram_saved_mb: mem.shared_base_vram_saved_mb(),
            kv_invalidations: mem.kv_invalidations,
            rollout_train_cycles: mem.rollout_train_cycles,
            adapter_revision: mem.adapter_revision,
        })
    }
}
