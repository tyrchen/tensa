//! Single-process zero-copy KV-cached autoregressive rollout generator with exact per-token
//! `sampling_logprob` and Shannon `entropy` tracking (`clade:RES-233`, Stage A).
//!
//! Shares the exact same GPU-resident [`CausalLoraTrainer`] base + active LoRA weights (0 extra
//! model VRAM, 0 weight-sync latency, eliminating the vLLM-vs-PyTorch dual-engine memory tax).
#![forbid(unsafe_code)]

mod decode;
mod logits;
#[cfg(test)]
mod tests;

pub use logits::{GeneratedRollout, SampledToken, SamplingParams, sample_from_logits_f64};
use tensa_core::{Backend, DeviceBuffer, Placement};

use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    lora::{CausalLoraTrainer, SplitMix64},
};

/// Reusable KV-cache & batched decode workspace for zero-copy rollout generation on a
/// [`CausalLoraTrainer`] with on-GPU Top-K/Top-P sampling (zero `[B, V]` logits D2H copy).
pub struct CausalSampler<B: Backend> {
    pub(super) max_total_len: usize,
    pub(super) max_group_size: usize,
    /// Per-layer KV caches: `k_caches[l]` has `[max_group_size, max_total_len, kv_dim]` BF16.
    pub(super) k_caches: Vec<B::Buffer>,
    pub(super) v_caches: Vec<B::Buffer>,
    pub(super) h_a: B::Buffer,
    pub(super) h_b: B::Buffer,
    pub(super) x_norm: B::Buffer,
    pub(super) q_raw: B::Buffer,
    pub(super) q_normed: B::Buffer,
    pub(super) q_rot: B::Buffer,
    pub(super) k_raw: B::Buffer,
    pub(super) k_normed: B::Buffer,
    pub(super) k_rot: B::Buffer,
    pub(super) v_tmp: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) lse_tmp: B::Buffer,
    pub(super) o_out: B::Buffer,
    pub(super) h_mid: B::Buffer,
    pub(super) mlp_norm: B::Buffer,
    pub(super) gate: B::Buffer,
    pub(super) up: B::Buffer,
    pub(super) mlp_act: B::Buffer,
    pub(super) down_out: B::Buffer,
    pub(super) last_hidden: B::Buffer,
    /// Device-only `[max_group_size, V]` BF16 logits (never copied D2H!).
    pub(super) logits_dev: B::Buffer,
    /// Compact `[max_group_size]` host-mapped sampling I/O buffers (`16 * G` bytes total).
    pub(super) u_vals_host: B::Buffer,
    pub(super) sampled_tok_host: B::Buffer,
    pub(super) sampled_lp_host: B::Buffer,
    pub(super) sampled_ent_host: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for CausalSampler<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalSampler")
            .field("max_total_len", &self.max_total_len)
            .field("max_group_size", &self.max_group_size)
            .field("layers", &self.k_caches.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalSampler<B> {
    /// Allocates reusable KV caches and batched decode buffers sized to `max_total_len`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn allocate(dev: &B, cfg: &CausalLmConfig, max_total_len: usize) -> Result<Self> {
        Self::allocate_with_group(dev, cfg, max_total_len, 1)
    }

    fn allocate_with_group(
        dev: &B,
        cfg: &CausalLmConfig,
        max_total_len: usize,
        max_group_size: usize,
    ) -> Result<Self> {
        let cap = max_total_len.max(64);
        let g_cap = max_group_size.max(1);
        let act_cap = cap.max(g_cap);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(dev.alloc_buffer(g_cap * cap * kv_dim * 2, Placement::Device)?);
            v_caches.push(dev.alloc_buffer(g_cap * cap * kv_dim * 2, Placement::Device)?);
        }
        Ok(Self {
            max_total_len: cap,
            max_group_size: g_cap,
            k_caches,
            v_caches,
            h_a: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            h_b: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(act_cap * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(act_cap * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(act_cap * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(act_cap * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(act_cap * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(act_cap * kv_dim * 2, Placement::Device)?,
            v_tmp: dev.alloc_buffer(act_cap * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(act_cap * q_dim * 2, Placement::Device)?,
            lse_tmp: dev.alloc_buffer(act_cap * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(act_cap * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(act_cap * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(act_cap * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(act_cap * d * 2, Placement::Device)?,
            last_hidden: dev.alloc_buffer(g_cap * d * 2, Placement::Device)?,
            logits_dev: dev.alloc_buffer(g_cap * cfg.vocab_size * 2, Placement::Device)?,
            u_vals_host: dev.alloc_buffer(g_cap * 4, Placement::Host)?,
            sampled_tok_host: dev.alloc_buffer(g_cap * 4, Placement::Host)?,
            sampled_lp_host: dev.alloc_buffer(g_cap * 4, Placement::Host)?,
            sampled_ent_host: dev.alloc_buffer(g_cap * 4, Placement::Host)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        needed_len: usize,
        needed_group: usize,
    ) -> Result<()> {
        if needed_len > self.max_total_len || needed_group > self.max_group_size {
            let next_len = if needed_len > self.max_total_len {
                needed_len.next_power_of_two().max(128)
            } else {
                self.max_total_len
            };
            let next_group = needed_group.max(self.max_group_size);
            *self = Self::allocate_with_group(dev, cfg, next_len, next_group)?;
        }
        Ok(())
    }

    /// Generates one complete rollout from `prompt_ids` using `trainer`'s active LoRA weights
    /// (or frozen base weights when `apply_lora == false`), with KV caching and on-GPU Top-K/Top-P
    /// sampling returning exact `(token_id, sampling_logprob, entropy)`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on empty prompt, invalid sampling parameters, or GPU errors.
    pub fn generate_rollout(
        &mut self,
        trainer: &mut CausalLoraTrainer<B>,
        prompt_ids: &[u32],
        params: &SamplingParams,
        apply_lora: bool,
        rng: &mut SplitMix64,
    ) -> Result<GeneratedRollout> {
        let mut group =
            self.generate_rollout_group(trainer, prompt_ids, 1, params, apply_lora, rng)?;
        group
            .pop()
            .ok_or_else(|| LmTrainError::InvalidInput("empty rollout group".to_owned()))
    }

    /// Generates `group_size` rollouts for the SAME `prompt_ids` using:
    /// 1. Single shared prompt prefill (`[P]`) populating prefix KV `[0..P]` once;
    /// 2. Batched `[G]` KV-cached autoregressive decoding (turning `G` GEMVs into 1 batched GEMM
    ///    across all `G` trajectories, reading base weights & LM-head once per step);
    /// 3. On-GPU Top-K/Top-P categorical sampling returning only `12 * G` bytes D2H per step
    ///    instead of copying `[G, V]` BF16 logits to CPU.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] on empty prompt, `group_size == 0`, or invalid
    /// sampling params, or propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn generate_rollout_group(
        &mut self,
        trainer: &mut CausalLoraTrainer<B>,
        prompt_ids: &[u32],
        group_size: usize,
        params: &SamplingParams,
        apply_lora: bool,
        rng: &mut SplitMix64,
    ) -> Result<Vec<GeneratedRollout>> {
        if group_size == 0 {
            return Err(LmTrainError::InvalidInput(
                "group_size must be >= 1".to_owned(),
            ));
        }
        if prompt_ids.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "prompt_ids must not be empty".to_owned(),
            ));
        }
        if params.max_new_tokens == 0 {
            return Err(LmTrainError::InvalidInput(
                "max_new_tokens must be >= 1".to_owned(),
            ));
        }
        if !params.temperature.is_finite() || params.temperature < 0.0 {
            return Err(LmTrainError::InvalidInput(format!(
                "temperature must be finite and >= 0, got {}",
                params.temperature
            )));
        }

        let total_cap = prompt_ids
            .len()
            .checked_add(params.max_new_tokens)
            .ok_or_else(|| {
                LmTrainError::InvalidInput("prompt_ids + max_new_tokens overflows usize".to_owned())
            })?;
        if trainer.rope.ensure_capacity(
            trainer.model.dev.as_ref(),
            &trainer.model.config,
            total_cap,
        )? {
            trainer.invalidate_step_graphs();
        }
        self.ensure_capacity(
            trainer.model.dev.as_ref(),
            &trainer.model.config,
            total_cap,
            group_size,
        )?;
        let needed_lora_s = prompt_ids.len().max(group_size);
        if apply_lora
            && trainer.scratch.ensure_capacity(
                trainer.model.dev.as_ref(),
                &trainer.model.config,
                trainer.config.rank,
                needed_lora_s,
            )?
        {
            trainer.invalidate_step_graphs();
        }

        // Pre-draw uniforms in sequence-major order (`[g][step]`) so `generate_rollout_group(G)`
        // consumes the exact same RNG stream per trajectory as `G` independent `generate_rollout`
        // calls — even when individual trajectories terminate early on EOS.
        let mut u_grid: Vec<Vec<f32>> = Vec::with_capacity(group_size);
        for _ in 0..group_size {
            let mut lane = Vec::with_capacity(params.max_new_tokens);
            for _ in 0..params.max_new_tokens {
                lane.push(rng.next_f64() as f32);
            }
            u_grid.push(lane);
        }

        // 1. Single shared prompt prefill -> populates KV prefix [0..P] across all G lanes and
        //    samples all G first tokens on GPU with zero `[1, V]` D2H copy.
        let first_u: Vec<f32> = (0..group_size).map(|g| u_grid[g][0]).collect();
        let first_samples = self.run_prefill_and_sample_group(
            trainer, prompt_ids, group_size, params, &first_u, apply_lora,
        )?;

        let mut completions: Vec<Vec<u32>> = (0..group_size)
            .map(|_| Vec::with_capacity(params.max_new_tokens))
            .collect();
        let mut lps: Vec<Vec<f32>> = (0..group_size)
            .map(|_| Vec::with_capacity(params.max_new_tokens))
            .collect();
        let mut ents: Vec<Vec<f32>> = (0..group_size)
            .map(|_| Vec::with_capacity(params.max_new_tokens))
            .collect();
        let mut finished = vec![false; group_size];
        let mut cur_tokens = vec![0_u32; group_size];

        for (g, tok) in first_samples.into_iter().enumerate() {
            completions[g].push(tok.token_id);
            lps[g].push(tok.logprob);
            ents[g].push(tok.entropy);
            cur_tokens[g] = tok.token_id;
            if params.stop_token_ids.contains(&tok.token_id) {
                finished[g] = true;
            }
        }

        // 2. Batched `[G]` KV-cached decode loop with on-GPU Top-K/Top-P sampling!
        for (cur_pos, step_idx) in (prompt_ids.len()..).zip(1..params.max_new_tokens) {
            if finished.iter().all(|&done| done) {
                break;
            }
            let step_u: Vec<f32> = (0..group_size).map(|g| u_grid[g][step_idx]).collect();
            let sampled = self.run_batched_decode_and_sample(
                trainer,
                &cur_tokens,
                cur_pos,
                params,
                &step_u,
                apply_lora,
            )?;
            for (g, tok) in sampled.into_iter().enumerate() {
                if finished[g] {
                    continue;
                }
                completions[g].push(tok.token_id);
                lps[g].push(tok.logprob);
                ents[g].push(tok.entropy);
                cur_tokens[g] = tok.token_id;
                if params.stop_token_ids.contains(&tok.token_id) {
                    finished[g] = true;
                }
            }
        }

        let mut results = Vec::with_capacity(group_size);
        for g in 0..group_size {
            results.push(GeneratedRollout {
                prompt_ids: prompt_ids.to_vec(),
                completion_ids: std::mem::take(&mut completions[g]),
                sampling_logprobs: std::mem::take(&mut lps[g]),
                entropies: std::mem::take(&mut ents[g]),
                finished_eos: finished[g],
            });
        }
        Ok(results)
    }

    pub(super) fn read_sampled_tokens(&self, group_size: usize) -> Result<Vec<SampledToken>> {
        let tok_bytes = &self.sampled_tok_host.as_bytes()?[..group_size * 4];
        let lp_bytes = &self.sampled_lp_host.as_bytes()?[..group_size * 4];
        let ent_bytes = &self.sampled_ent_host.as_bytes()?[..group_size * 4];
        let mut out = Vec::with_capacity(group_size);
        for g in 0..group_size {
            let off = g * 4;
            let token_id = u32::from_le_bytes([
                tok_bytes[off],
                tok_bytes[off + 1],
                tok_bytes[off + 2],
                tok_bytes[off + 3],
            ]);
            let logprob = f32::from_le_bytes([
                lp_bytes[off],
                lp_bytes[off + 1],
                lp_bytes[off + 2],
                lp_bytes[off + 3],
            ]);
            let entropy = f32::from_le_bytes([
                ent_bytes[off],
                ent_bytes[off + 1],
                ent_bytes[off + 2],
                ent_bytes[off + 3],
            ]);
            out.push(SampledToken {
                token_id,
                logprob,
                entropy,
            });
        }
        Ok(out)
    }
}
