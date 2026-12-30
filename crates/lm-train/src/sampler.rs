//! Single-process zero-copy KV-cached autoregressive rollout generator with exact per-token
//! `sampling_logprob` and Shannon `entropy` tracking (`clade:RES-233`, Stage A).
//!
//! Shares the exact same GPU-resident [`CausalLoraTrainer`] base + active LoRA weights (0 extra
//! model VRAM, 0 weight-sync latency, eliminating the vLLM-vs-PyTorch dual-engine memory tax).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{SampleTopKTopPParams, SdpaFwdParams};

use crate::{
    config::CausalLmConfig,
    data::CausalExample,
    decoder::{DecoderLayerBuffers, LayerAttnMode, encode_decoder_layer_forward},
    error::{LmTrainError, Result},
    lora::{CausalLoraTrainer, SplitMix64},
    model::CausalDecoderLayer,
};

/// Autoregressive sampling parameters for rollout generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Maximum number of newly generated tokens (`>= 1`).
    pub max_new_tokens: usize,
    /// Softmax sampling temperature (`0.0` = greedy argmax, `1.0` = unwarped policy).
    pub temperature: f32,
    /// Optional top-k truncation (`0` disables top-k).
    pub top_k: usize,
    /// Nucleus top-p cumulative probability cutoff (`1.0` disables top-p).
    pub top_p: f32,
    /// Stop token IDs (generation terminates immediately when any is sampled).
    pub stop_token_ids: Vec<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: Vec::new(),
        }
    }
}

/// One generated rollout trajectory carrying exact token IDs, per-step `sampling_logprobs`, and
/// per-step Shannon `entropies` (eliminating text re-tokenization drift).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedRollout {
    /// Original prompt token IDs (`[P]`).
    pub prompt_ids: Vec<u32>,
    /// Newly sampled completion token IDs (`[C]`, `C >= 1`).
    pub completion_ids: Vec<u32>,
    /// Exact log-probability $\log \pi_{\text{sample}}(y_t \mid x, y_{<t})$ recorded at generation
    /// time (`[C]`).
    pub sampling_logprobs: Vec<f32>,
    /// Exact policy Shannon entropy $H(\pi_{\text{sample}}(\cdot \mid x, y_{<t}))$ in nats
    /// (`[C]`).
    pub entropies: Vec<f32>,
    /// Whether generation terminated on a configured stop/EOS token.
    pub finished_eos: bool,
}

impl GeneratedRollout {
    /// Converts this rollout directly into a prompt-masked [`CausalExample`] using the exact
    /// sampled token IDs (zero re-tokenization drift).
    ///
    /// # Errors
    ///
    /// Propagates [`CausalExample::from_prompt_completion`] validation errors.
    pub fn to_causal_example(&self) -> Result<CausalExample> {
        CausalExample::from_prompt_completion(&self.prompt_ids, &self.completion_ids, 0)
    }

    /// Mean Shannon entropy across generated tokens.
    #[must_use]
    pub fn mean_entropy(&self) -> f64 {
        if self.entropies.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.entropies.iter().map(|&e| f64::from(e)).sum();
        #[allow(clippy::cast_precision_loss)]
        {
            sum / (self.entropies.len() as f64)
        }
    }
}

/// Result of sampling one token from raw logits in FP64.
#[derive(Debug, Clone, Copy)]
pub struct SampledToken {
    /// Selected token ID.
    pub token_id: u32,
    /// Exact log-probability of `token_id` under the unwarped (`T=1`) or temperature-scaled
    /// categorical distribution used for importance sampling.
    pub logprob: f32,
    /// Exact Shannon entropy $H(p)$ of the sampling distribution in nats.
    pub entropy: f32,
}

/// Samples one token from raw BF16/FP32 logits `[V]` in FP64 with exact `temperature`, `top_k`,
/// and `top_p` filtering, returning `(token_id, exact_logprob, exact_entropy)`.
///
/// # Errors
///
/// Returns [`LmTrainError::InvalidInput`] if `logits` is empty or parameters are invalid.
#[allow(clippy::cast_possible_truncation)]
pub fn sample_from_logits_f64(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
) -> Result<SampledToken> {
    if logits.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "logits must be non-empty".to_owned(),
        ));
    }
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(LmTrainError::InvalidInput(format!(
            "temperature must be finite and >= 0, got {}",
            params.temperature
        )));
    }

    // Compute exact unwarped log-softmax (used for greedy argmax & exact policy logprob when T=1)
    let temp = if params.temperature == 0.0 {
        1.0_f64
    } else {
        f64::from(params.temperature)
    };
    let inv_t = 1.0_f64 / temp;

    let mut max_s = f64::NEG_INFINITY;
    let mut argmax_idx = 0_usize;
    for (i, &z) in logits.iter().enumerate() {
        let s = f64::from(z) * inv_t;
        if s > max_s {
            max_s = s;
            argmax_idx = i;
        }
    }

    let mut sum_exp = 0.0_f64;
    for &z in logits {
        sum_exp += (f64::from(z) * inv_t - max_s).exp();
    }
    let lse = max_s + sum_exp.max(1e-300).ln();

    // Exact Shannon entropy over full distribution at active temperature
    let mut entropy = 0.0_f64;
    for &z in logits {
        let lp = f64::from(z) * inv_t - lse;
        let p = lp.exp();
        if p > 0.0 {
            entropy -= p * lp;
        }
    }

    if params.temperature == 0.0 {
        let lp = f64::from(logits[argmax_idx]) * inv_t - lse;
        return Ok(SampledToken {
            token_id: argmax_idx as u32,
            logprob: lp as f32,
            entropy: entropy as f32,
        });
    }

    // Fast path: full-distribution sampling (no top_k / top_p truncation)
    let use_filter = (params.top_k > 0 && params.top_k < logits.len())
        || (params.top_p > 0.0 && params.top_p < 1.0);
    if !use_filter {
        let u = rng.next_f64();
        let mut cdf = 0.0_f64;
        let mut chosen = logits.len() - 1;
        for (i, &z) in logits.iter().enumerate() {
            let p = (f64::from(z) * inv_t - lse).exp();
            cdf += p;
            if u < cdf {
                chosen = i;
                break;
            }
        }
        let lp = f64::from(logits[chosen]) * inv_t - lse;
        return Ok(SampledToken {
            token_id: chosen as u32,
            logprob: lp as f32,
            entropy: entropy as f32,
        });
    }

    // Filtered top-k / top-p sampling: sort candidates by descending logit
    let mut cands: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &z)| (i, (f64::from(z) * inv_t - lse).exp()))
        .collect();
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && params.top_k < cands.len() {
        cands.truncate(params.top_k);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0_usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= f64::from(params.top_p) {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let renorm: f64 = cands.iter().map(|&(_, p)| p).sum::<f64>().max(1e-300);
    let u = rng.next_f64() * renorm;
    let mut cdf = 0.0_f64;
    let mut chosen = cands[0].0;
    let mut chosen_p = cands[0].1;
    for &(idx, p) in &cands {
        cdf += p;
        if u < cdf {
            chosen = idx;
            chosen_p = p;
            break;
        }
    }
    let warped_lp = (chosen_p / renorm).max(1e-300).ln();
    let mut warped_ent = 0.0_f64;
    for &(_, p) in &cands {
        let q = p / renorm;
        if q > 0.0 {
            warped_ent -= q * q.ln();
        }
    }
    Ok(SampledToken {
        token_id: chosen as u32,
        logprob: warped_lp as f32,
        entropy: warped_ent as f32,
    })
}

/// Reusable KV-cache & batched decode workspace for zero-copy rollout generation on a
/// [`CausalLoraTrainer`] with on-GPU Top-K/Top-P sampling (zero `[B, V]` logits D2H copy).
pub struct CausalSampler<B: Backend> {
    max_total_len: usize,
    max_group_size: usize,
    /// Per-layer KV caches: `k_caches[l]` has `[max_group_size, max_total_len, kv_dim]` BF16.
    k_caches: Vec<B::Buffer>,
    v_caches: Vec<B::Buffer>,
    h_a: B::Buffer,
    h_b: B::Buffer,
    x_norm: B::Buffer,
    q_raw: B::Buffer,
    q_normed: B::Buffer,
    q_rot: B::Buffer,
    k_raw: B::Buffer,
    k_normed: B::Buffer,
    k_rot: B::Buffer,
    v_tmp: B::Buffer,
    attn_out: B::Buffer,
    lse_tmp: B::Buffer,
    o_out: B::Buffer,
    h_mid: B::Buffer,
    mlp_norm: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    mlp_act: B::Buffer,
    down_out: B::Buffer,
    last_hidden: B::Buffer,
    /// Device-only `[max_group_size, V]` BF16 logits (never copied D2H!).
    logits_dev: B::Buffer,
    /// Compact `[max_group_size]` host-mapped sampling I/O buffers (`16 * G` bytes total).
    u_vals_host: B::Buffer,
    sampled_tok_host: B::Buffer,
    sampled_lp_host: B::Buffer,
    sampled_ent_host: B::Buffer,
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

    fn read_sampled_tokens(&self, group_size: usize) -> Result<Vec<SampledToken>> {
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

    /// Runs prompt prefill ONCE (`[P]`), broadcasts prefix KV `[0..P]` into lanes `1..G` on GPU,
    /// computes `logits[0]` on GPU, replicates to `logits[0..G]` on GPU, and samples `G` first
    /// tokens on GPU with ZERO `[V]` D2H copy.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
    fn run_prefill_and_sample_group(
        &mut self,
        trainer: &CausalLoraTrainer<B>,
        tokens: &[u32],
        group_size: usize,
        params: &SamplingParams,
        u_vals: &[f32],
        apply_lora: bool,
    ) -> Result<Vec<SampledToken>> {
        let s = tokens.len();
        let dev = trainer.model.dev.as_ref();
        let ops = &trainer.model.ops;
        let cfg = &trainer.model.config;
        let d = cfg.hidden_size;
        let kv_dim = cfg.kv_dim();
        let is_cuda = trainer.model.is_cuda;
        let dummy = trainer.model.dummy_bias.view();
        let scale = trainer.config.scale();

        let ids_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        dev.write_device_slice(&mut self.u_vals_host, u_vals)?;

        let mut batch = dev.begin_batch()?;
        ops.embed_lookup_bf16(
            &mut batch,
            ids_buf.view(),
            trainer.model.embed_tokens.view(),
            self.h_a.view(),
            s,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        let bufs = self.decoder_bufs(trainer);
        let mut use_a_as_in = true;
        for (l, (layer, lora)) in trainer
            .model
            .layers
            .iter()
            .zip(trainer.layers.iter())
            .enumerate()
        {
            let (h_in, h_out) = if use_a_as_in {
                (self.h_a.view(), self.h_b.view())
            } else {
                (self.h_b.view(), self.h_a.view())
            };
            let lora_add = apply_lora.then(|| {
                lora.as_layer_lora_add(scale, &trainer.scratch.lora_u, &trainer.scratch.lora_delta)
            });
            encode_decoder_layer_forward(
                &trainer.model,
                layer,
                &trainer.rope,
                &bufs,
                lora_add.as_ref(),
                LayerAttnMode::KvCache {
                    k_cache: &self.k_caches[l],
                    v_cache: &self.v_caches[l],
                    pos_offset: 0,
                    kv_len: s,
                },
                &mut batch,
                h_in,
                Some(h_out),
                pos_buf.view(),
                s,
            )?;
            // Broadcast prefilled KV prefix [0..s] from lane 0 to lanes 1..G on GPU.
            for g in 1..group_size {
                let dst_row_off = g * self.max_total_len;
                ops.copy_rows_bf16(
                    &mut batch,
                    self.k_caches[l].view(),
                    self.k_caches[l].view(),
                    s,
                    kv_dim,
                    0,
                    dst_row_off,
                )?;
                ops.copy_rows_bf16(
                    &mut batch,
                    self.v_caches[l].view(),
                    self.v_caches[l].view(),
                    s,
                    kv_dim,
                    0,
                    dst_row_off,
                )?;
            }
            if group_size > 1 {
                batch.barrier()?;
            }
            use_a_as_in = !use_a_as_in;
        }

        // Final RMSNorm on last token row (`s - 1`) -> `last_hidden[0]` -> `logits_dev[0]`
        let final_buf = if use_a_as_in { &self.h_a } else { &self.h_b };
        let last_row = final_buf.slice((s - 1) * d * 2, d * 2)?;
        ops.rmsnorm_bf16(
            &mut batch,
            last_row,
            trainer.model.final_norm.view(),
            self.last_hidden.view(),
            1,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.bf16_gemm_nt(
            &mut batch,
            self.last_hidden.view(),
            trainer.model.lm_head_weight().view(),
            None,
            dummy,
            self.logits_dev.view(),
            1,
            cfg.vocab_size,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        for g in 1..group_size {
            ops.copy_rows_bf16(
                &mut batch,
                self.logits_dev.view(),
                self.logits_dev.view(),
                1,
                cfg.vocab_size,
                0,
                g,
            )?;
        }
        if group_size > 1 {
            batch.barrier()?;
        }

        let sp = SampleTopKTopPParams {
            batch: group_size as u32,
            vocab: cfg.vocab_size as u32,
            top_k: params.top_k as u32,
            _pad0: 0,
            temperature: params.temperature,
            top_p: params.top_p,
            _pad1: 0,
            _pad2: 0,
        };
        ops.sample_top_k_top_p_bf16(
            &mut batch,
            self.logits_dev.view(),
            self.u_vals_host.view(),
            self.sampled_tok_host.view(),
            self.sampled_lp_host.view(),
            self.sampled_ent_host.view(),
            &sp,
        )?;
        batch.commit_and_wait()?;
        self.read_sampled_tokens(group_size)
    }

    /// Runs ONE batched `[G]` KV-cached decode step across all `G` trajectories in a single
    /// GPU command batch + on-GPU Top-K/Top-P sampling (zero `[G, V]` logits D2H copy).
    #[allow(
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        clippy::too_many_arguments
    )]
    fn run_batched_decode_and_sample(
        &mut self,
        trainer: &CausalLoraTrainer<B>,
        tokens: &[u32],
        cur_pos: usize,
        params: &SamplingParams,
        u_vals: &[f32],
        apply_lora: bool,
    ) -> Result<Vec<SampledToken>> {
        let g_sz = tokens.len();
        let kv_len = cur_pos + 1;
        let dev = trainer.model.dev.as_ref();
        let ops = &trainer.model.ops;
        let cfg = &trainer.model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let n_heads = cfg.num_attention_heads;
        let is_cuda = trainer.model.is_cuda;
        let dummy = trainer.model.dummy_bias.view();
        let scale = trainer.config.scale();
        let dq_scratch = trainer
            .scratch
            .dequant_w_scratch
            .as_ref()
            .map(DeviceBuffer::view);

        let ids_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let pos_ids = vec![cur_pos as u32; g_sz];
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        dev.write_device_slice(&mut self.u_vals_host, u_vals)?;

        let mut batch = dev.begin_batch()?;
        ops.embed_lookup_bf16(
            &mut batch,
            ids_buf.view(),
            trainer.model.embed_tokens.view(),
            self.h_a.view(),
            g_sz,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        let mut use_a_as_in = true;
        for (l, (layer, lora)) in trainer
            .model
            .layers
            .iter()
            .zip(trainer.layers.iter())
            .enumerate()
        {
            let (h_in, h_out) = if use_a_as_in {
                (self.h_a.view(), self.h_b.view())
            } else {
                (self.h_b.view(), self.h_a.view())
            };
            let lora_add = apply_lora.then(|| {
                lora.as_layer_lora_add(scale, &trainer.scratch.lora_u, &trainer.scratch.lora_delta)
            });

            // 1. Pre-attn RMSNorm + Q/K/V batched `[G, D]` projections + optional LoRA + QK-norm +
            //    RoPE
            self.encode_batched_decode_layer(
                trainer,
                layer,
                l,
                lora_add.as_ref(),
                dq_scratch.map(B::reborrow),
                &mut batch,
                h_in,
                h_out,
                pos_buf.view(),
                g_sz,
                cur_pos,
                kv_len,
                q_dim,
                kv_dim,
                d,
                n_heads,
            )?;
            use_a_as_in = !use_a_as_in;
        }

        // Final RMSNorm `[G, D]` -> LM-head GEMM `[G, V]` -> on-GPU Top-K/Top-P sample `[G]`
        let final_buf = if use_a_as_in { &self.h_a } else { &self.h_b };
        ops.rmsnorm_bf16(
            &mut batch,
            final_buf.view(),
            trainer.model.final_norm.view(),
            self.last_hidden.view(),
            g_sz,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.bf16_gemm_nt(
            &mut batch,
            self.last_hidden.view(),
            trainer.model.lm_head_weight().view(),
            None,
            dummy,
            self.logits_dev.view(),
            g_sz,
            cfg.vocab_size,
            d,
            is_cuda,
        )?;
        batch.barrier()?;

        let sp = SampleTopKTopPParams {
            batch: g_sz as u32,
            vocab: cfg.vocab_size as u32,
            top_k: params.top_k as u32,
            _pad0: 0,
            temperature: params.temperature,
            top_p: params.top_p,
            _pad1: 0,
            _pad2: 0,
        };
        ops.sample_top_k_top_p_bf16(
            &mut batch,
            self.logits_dev.view(),
            self.u_vals_host.view(),
            self.sampled_tok_host.view(),
            self.sampled_lp_host.view(),
            self.sampled_ent_host.view(),
            &sp,
        )?;
        batch.commit_and_wait()?;
        self.read_sampled_tokens(g_sz)
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_batched_decode_layer(
        &self,
        trainer: &CausalLoraTrainer<B>,
        layer: &CausalDecoderLayer<B>,
        layer_idx: usize,
        lora: Option<&crate::decoder::LayerLoraAdd<'_, B>>,
        dq_scratch: Option<B::View<'_>>,
        batch: &mut B::Batch,
        h_in: B::View<'_>,
        h_out: B::View<'_>,
        pos_buf: B::View<'_>,
        g_sz: usize,
        cur_pos: usize,
        kv_len: usize,
        q_dim: usize,
        kv_dim: usize,
        d: usize,
        n_heads: usize,
    ) -> Result<()> {
        let model = &trainer.model;
        let cfg = &model.config;
        let ops = &model.ops;
        let is_cuda = model.is_cuda;
        let dummy = model.dummy_bias.view();
        let bufs = self.decoder_bufs(trainer);

        ops.rmsnorm_bf16(
            batch,
            B::reborrow(h_in),
            layer.input_layernorm.view(),
            bufs.x_norm.view(),
            g_sz,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;

        layer.q_proj.forward_with_scratch(
            ops,
            batch,
            bufs.x_norm.view(),
            layer.q_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            bufs.q_raw.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            q_dim,
            d,
            is_cuda,
        )?;
        layer.k_proj.forward_with_scratch(
            ops,
            batch,
            bufs.x_norm.view(),
            layer.k_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            bufs.k_raw.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            kv_dim,
            d,
            is_cuda,
        )?;
        layer.v_proj.forward_with_scratch(
            ops,
            batch,
            bufs.x_norm.view(),
            layer.v_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            bufs.v.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            kv_dim,
            d,
            is_cuda,
        )?;
        batch.barrier()?;

        if let Some(la) = lora {
            for (proj, dst) in [
                (&la.q, bufs.q_raw.view()),
                (&la.k, bufs.k_raw.view()),
                (&la.v, bufs.v.view()),
            ] {
                if let Some(p) = proj {
                    ops.bf16_gemm_nt(
                        batch,
                        bufs.x_norm.view(),
                        p.a_bf16.view(),
                        None,
                        B::reborrow(dummy),
                        la.lora_u.view(),
                        g_sz,
                        p.rank,
                        p.in_dim,
                        is_cuda,
                    )?;
                    batch.barrier()?;
                    ops.bf16_gemm_nt(
                        batch,
                        la.lora_u.view(),
                        p.b_bf16.view(),
                        None,
                        B::reborrow(dummy),
                        la.lora_delta.view(),
                        g_sz,
                        p.out_dim,
                        p.rank,
                        is_cuda,
                    )?;
                    batch.barrier()?;
                    ops.add_scaled_bf16(
                        batch,
                        B::reborrow(dst),
                        la.lora_delta.view(),
                        dst,
                        la.scale,
                        g_sz * p.out_dim,
                    )?;
                    batch.barrier()?;
                }
            }
        }

        let q_for_rope = if let Some(ref qn) = layer.q_norm {
            ops.rmsnorm_bf16(
                batch,
                bufs.q_raw.view(),
                qn.view(),
                bufs.q_normed.view(),
                g_sz * n_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )?;
            bufs.q_normed.view()
        } else {
            bufs.q_raw.view()
        };
        let k_for_rope = if let Some(ref kn) = layer.k_norm {
            ops.rmsnorm_bf16(
                batch,
                bufs.k_raw.view(),
                kn.view(),
                bufs.k_normed.view(),
                g_sz * cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )?;
            bufs.k_normed.view()
        } else {
            bufs.k_raw.view()
        };
        if layer.q_norm.is_some() || layer.k_norm.is_some() {
            batch.barrier()?;
        }

        ops.rope_fwd_bf16(
            batch,
            q_for_rope,
            B::reborrow(pos_buf),
            trainer.rope.cos.view(),
            trainer.rope.sin.view(),
            bufs.q_rot.view(),
            g_sz,
            n_heads,
            cfg.head_dim,
        )?;
        ops.rope_fwd_bf16(
            batch,
            k_for_rope,
            pos_buf,
            trainer.rope.cos.view(),
            trainer.rope.sin.view(),
            bufs.k_rot.view(),
            g_sz,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )?;
        batch.barrier()?;

        // Update each lane's KV cache at `cur_pos` and run per-lane causal decode SDPA in parallel.
        let lane_kv_bytes = self.max_total_len * kv_dim * 2;
        for g in 0..g_sz {
            let dst_row = g * self.max_total_len + cur_pos;
            ops.copy_rows_bf16(
                batch,
                bufs.k_rot.view(),
                self.k_caches[layer_idx].view(),
                1,
                kv_dim,
                g,
                dst_row,
            )?;
            ops.copy_rows_bf16(
                batch,
                bufs.v.view(),
                self.v_caches[layer_idx].view(),
                1,
                kv_dim,
                g,
                dst_row,
            )?;
        }
        batch.barrier()?;

        let sdpa_p = SdpaFwdParams {
            q_len: 1,
            kv_len: kv_len as u32,
            n_heads: n_heads as u32,
            kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            q_pos_offset: cur_pos as u32,
            scale: cfg.attn_scale(),
            _pad: 0,
        };
        for g in 0..g_sz {
            ops.sdpa_fwd_causal_bf16(
                batch,
                bufs.q_rot.slice(g * q_dim * 2, q_dim * 2)?,
                self.k_caches[layer_idx].slice(g * lane_kv_bytes, lane_kv_bytes)?,
                self.v_caches[layer_idx].slice(g * lane_kv_bytes, lane_kv_bytes)?,
                bufs.attn_out.slice(g * q_dim * 2, q_dim * 2)?,
                bufs.lse.slice(g * n_heads * 4, n_heads * 4)?,
                &sdpa_p,
            )?;
        }
        batch.barrier()?;

        // O-proj + LoRA + optional post-attn norm + residual -> MLP half (reusing decoder helper!)
        layer.o_proj.forward_with_scratch(
            ops,
            batch,
            bufs.attn_out.view(),
            None,
            B::reborrow(dummy),
            bufs.o_out.view(),
            dq_scratch.map(B::reborrow),
            g_sz,
            d,
            q_dim,
            is_cuda,
        )?;
        batch.barrier()?;
        if let Some(la) = lora
            && let Some(ref p) = la.o
        {
            ops.bf16_gemm_nt(
                batch,
                bufs.attn_out.view(),
                p.a_bf16.view(),
                None,
                B::reborrow(dummy),
                la.lora_u.view(),
                g_sz,
                p.rank,
                p.in_dim,
                is_cuda,
            )?;
            batch.barrier()?;
            ops.bf16_gemm_nt(
                batch,
                la.lora_u.view(),
                p.b_bf16.view(),
                None,
                B::reborrow(dummy),
                la.lora_delta.view(),
                g_sz,
                p.out_dim,
                p.rank,
                is_cuda,
            )?;
            batch.barrier()?;
            ops.add_scaled_bf16(
                batch,
                bufs.o_out.view(),
                la.lora_delta.view(),
                bufs.o_out.view(),
                la.scale,
                g_sz * d,
            )?;
            batch.barrier()?;
        }
        let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
            ops.rmsnorm_bf16(
                batch,
                bufs.o_out.view(),
                post_attn.view(),
                bufs.mlp_norm.view(),
                g_sz,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            bufs.mlp_norm.view()
        } else {
            bufs.o_out.view()
        };
        ops.add_scaled_bf16(batch, h_in, o_post, bufs.h_mid.view(), 1.0, g_sz * d)?;
        batch.barrier()?;

        crate::decoder::encode_decoder_mlp_forward(
            model,
            layer,
            &bufs,
            lora,
            batch,
            Some(h_out),
            g_sz,
        )
    }

    fn decoder_bufs<'a>(&'a self, trainer: &'a CausalLoraTrainer<B>) -> DecoderLayerBuffers<'a, B> {
        DecoderLayerBuffers {
            x_norm: &self.x_norm,
            q_raw: &self.q_raw,
            q_normed: &self.q_normed,
            q_rot: &self.q_rot,
            k_raw: &self.k_raw,
            k_normed: &self.k_normed,
            k_rot: &self.k_rot,
            v: &self.v_tmp,
            attn_out: &self.attn_out,
            lse: &self.lse_tmp,
            o_out: &self.o_out,
            h_mid: &self.h_mid,
            mlp_norm: &self.mlp_norm,
            gate: &self.gate,
            up: &self.up,
            mlp_act: &self.mlp_act,
            down_out: &self.down_out,
            post_ffn_tmp: &self.x_norm,
            dequant_w_scratch: trainer.scratch.dequant_w_scratch.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_exact_greedy_and_filtered_sampling_logprobs_and_entropy() {
        let logits = vec![1.0_f32, 3.0, 2.0, -1.0];
        let mut rng = SplitMix64::new(7);

        let greedy = sample_from_logits_f64(
            &logits,
            &SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            &mut rng,
        )
        .expect("greedy");
        assert_eq!(greedy.token_id, 1);
        let sum: f64 = logits.iter().map(|&z| (f64::from(z) - 3.0).exp()).sum();
        let expected_lp = -sum.ln();
        assert!((f64::from(greedy.logprob) - expected_lp).abs() < 1e-5);
        assert!(greedy.entropy > 0.0);

        // Top-k = 1 must always select argmax with logprob = 0.0 and entropy = 0.0
        let tk1 = sample_from_logits_f64(
            &logits,
            &SamplingParams {
                temperature: 1.0,
                top_k: 1,
                ..SamplingParams::default()
            },
            &mut rng,
        )
        .expect("top_k=1");
        assert_eq!(tk1.token_id, 1);
        assert!(tk1.logprob.abs() < 1e-6);
        assert!(tk1.entropy.abs() < 1e-6);
    }

    #[test]
    #[allow(clippy::expect_used, clippy::cast_possible_truncation)]
    fn test_should_grow_lora_scratch_for_long_prompt_rollout() {
        use std::sync::Arc;

        use half::bf16;
        use tensa_cpu::CpuContext;
        use tensa_ops::TrainBackend;
        use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

        use crate::{
            config::CausalLmFamily,
            lora::CausalLoraConfig,
            model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
            template::ChatTemplate,
        };

        let dev = Arc::new(CpuContext::new());
        let ops = dev.load_train_ops().expect("load CPU train ops");
        let cfg = CausalLmConfig {
            model_type: "qwen3".to_owned(),
            family: CausalLmFamily::Qwen3,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 8,
            vocab_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            max_position_embeddings: 512,
            tie_word_embeddings: false,
            attention_bias: false,
            has_qk_norm: false,
            query_pre_attn_scalar: None,
            final_logit_softcapping: None,
            layer_specs: Vec::new(),
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
        };
        let mut rng = SplitMix64::new(101);
        let mk_bf16 = |n: usize, scale: f64, r: &mut SplitMix64| {
            let vals: Vec<bf16> = (0..n)
                .map(|_| bf16::from_f32(((r.next_f64() * 2.0 - 1.0) * scale) as f32))
                .collect();
            dev.device_buffer_from_slice(&vals).expect("bf16 buf")
        };
        let mk_ones = |n: usize| {
            let vals = vec![bf16::from_f32(1.0); n];
            dev.device_buffer_from_slice(&vals).expect("ones buf")
        };
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let layer = CausalDecoderLayer {
            input_layernorm: mk_ones(d),
            q_proj: LinearWeight::Bf16(mk_bf16(q_dim * d, 0.15, &mut rng)),
            q_bias: None,
            q_norm: None,
            k_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.15, &mut rng)),
            k_bias: None,
            k_norm: None,
            v_proj: LinearWeight::Bf16(mk_bf16(kv_dim * d, 0.15, &mut rng)),
            v_bias: None,
            o_proj: LinearWeight::Bf16(mk_bf16(d * q_dim, 0.15, &mut rng)),
            post_attention_subnorm: None,
            post_attention_layernorm: mk_ones(d),
            gate_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.15, &mut rng)),
            up_proj: LinearWeight::Bf16(mk_bf16(inter * d, 0.15, &mut rng)),
            down_proj: LinearWeight::Bf16(mk_bf16(d * inter, 0.15, &mut rng)),
            post_feedforward_layernorm: None,
        };
        let model = Arc::new(CausalLmModel {
            dev: Arc::clone(&dev),
            ops,
            is_cuda: false,
            dummy_bias: dev
                .device_buffer_from_slice(&[bf16::ZERO; 4])
                .expect("dummy"),
            embed_tokens: mk_bf16(cfg.vocab_size * d, 0.2, &mut rng),
            layers: vec![layer],
            final_norm: mk_ones(d),
            lm_head: Some(mk_bf16(cfg.vocab_size * d, 0.2, &mut rng)),
            config: cfg,
            tokenizer: Tokenizer::new(WordLevel::default()),
            chat_template: ChatTemplate::fallback_chatml(),
            source_dir: None,
        });

        // Fresh trainer starts with initial scratch `max_seq == 256` (no prior SFT).
        let mut trainer = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                ..CausalLoraConfig::default()
            },
        )
        .expect("trainer");
        assert_eq!(trainer.scratch.max_seq, 256);

        let mut sampler = CausalSampler::allocate(dev.as_ref(), model.config(), 64).expect("smp");
        // Prompt strictly longer than initial `trainer.scratch.max_seq` (300 > 256).
        let long_prompt: Vec<u32> = (0..300).map(|i| (i % 30) as u32 + 1).collect();
        let params = SamplingParams {
            max_new_tokens: 4,
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: Vec::new(),
        };

        // Base-only rollout (apply_lora == false) succeeds without growing trainer.scratch.
        let base_roll = sampler
            .generate_rollout(&mut trainer, &long_prompt, &params, false, &mut rng)
            .expect("base rollout");
        assert_eq!(base_roll.completion_ids.len(), 4);
        assert_eq!(trainer.scratch.max_seq, 256);

        // LoRA rollout (apply_lora == true) grows trainer.scratch and completes cleanly.
        let lora_roll = sampler
            .generate_rollout(&mut trainer, &long_prompt, &params, true, &mut rng)
            .expect("lora rollout");
        assert_eq!(lora_roll.completion_ids.len(), 4);
        assert!(lora_roll.sampling_logprobs.iter().all(|v| v.is_finite()));
        assert!(
            lora_roll
                .entropies
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
        assert!(trainer.scratch.max_seq >= long_prompt.len());

        // Group rollout with a second fresh trainer also grows scratch cleanly.
        let mut trainer2 = CausalLoraTrainer::new(
            Arc::clone(&model),
            CausalLoraConfig {
                rank: 4,
                alpha: 8.0,
                ..CausalLoraConfig::default()
            },
        )
        .expect("trainer2");
        assert_eq!(trainer2.scratch.max_seq, 256);
        let group = sampler
            .generate_rollout_group(&mut trainer2, &long_prompt, 2, &params, true, &mut rng)
            .expect("lora group rollout");
        assert_eq!(group.len(), 2);
        assert!(group.iter().all(|r| r.completion_ids.len() == 4));
        assert!(trainer2.scratch.max_seq >= long_prompt.len());
    }
}
