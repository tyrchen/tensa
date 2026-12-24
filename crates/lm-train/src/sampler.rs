//! Single-process zero-copy KV-cached autoregressive rollout generator with exact per-token
//! `sampling_logprob` and Shannon `entropy` tracking (`clade:RES-233`, Stage A).
//!
//! Shares the exact same GPU-resident [`CausalLoraTrainer`] base + active LoRA weights (0 extra
//! model VRAM, 0 weight-sync latency, eliminating the vLLM-vs-PyTorch dual-engine memory tax).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::SdpaFwdParams;

use crate::{
    config::CausalLmConfig,
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{CausalLoraTrainer, SplitMix64},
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

/// Reusable KV-cache & single-step decode workspace for zero-copy rollout generation on a
/// [`CausalLoraTrainer`].
pub struct CausalSampler<B: Backend> {
    max_total_len: usize,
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
    logits_host: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for CausalSampler<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalSampler")
            .field("max_total_len", &self.max_total_len)
            .field("layers", &self.k_caches.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalSampler<B> {
    /// Allocates reusable KV caches and decode buffers sized to `max_total_len`.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation errors.
    pub fn allocate(dev: &B, cfg: &CausalLmConfig, max_total_len: usize) -> Result<Self> {
        let cap = max_total_len.max(64);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(dev.alloc_buffer(cap * kv_dim * 2, Placement::Device)?);
            v_caches.push(dev.alloc_buffer(cap * kv_dim * 2, Placement::Device)?);
        }
        Ok(Self {
            max_total_len: cap,
            k_caches,
            v_caches,
            h_a: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            h_b: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(cap * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(cap * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(cap * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(cap * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(cap * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(cap * kv_dim * 2, Placement::Device)?,
            v_tmp: dev.alloc_buffer(cap * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap * q_dim * 2, Placement::Device)?,
            lse_tmp: dev.alloc_buffer(cap * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(cap * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(cap * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(cap * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(cap * d * 2, Placement::Device)?,
            last_hidden: dev.alloc_buffer(d * 2, Placement::Device)?,
            logits_host: dev.alloc_buffer(cfg.vocab_size * 2, Placement::Host)?,
        })
    }

    fn ensure_capacity(&mut self, dev: &B, cfg: &CausalLmConfig, needed: usize) -> Result<()> {
        if needed > self.max_total_len {
            let next = needed.next_power_of_two().max(128);
            *self = Self::allocate(dev, cfg, next)?;
        }
        Ok(())
    }

    /// Generates one complete rollout from `prompt_ids` using `trainer`'s active LoRA weights
    /// (or frozen base weights when `apply_lora == false`), with KV caching and exact per-token
    /// `sampling_logprob` and `entropy`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on empty prompt, invalid sampling parameters, or GPU errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn generate_rollout(
        &mut self,
        trainer: &mut CausalLoraTrainer<B>,
        prompt_ids: &[u32],
        params: &SamplingParams,
        apply_lora: bool,
        rng: &mut SplitMix64,
    ) -> Result<GeneratedRollout> {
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

        let total_cap = prompt_ids.len() + params.max_new_tokens;
        let dev = trainer.model.dev.as_ref();
        let cfg = &trainer.model.config;
        trainer.rope.ensure_capacity(dev, cfg, total_cap)?;
        self.ensure_capacity(dev, cfg, total_cap)?;

        // 1. Prefill prompt -> populate KV cache [0..P] and compute last-token logits
        let mut logits = self.run_step(trainer, prompt_ids, 0, apply_lora)?;

        let mut completion_ids = Vec::with_capacity(params.max_new_tokens);
        let mut sampling_logprobs = Vec::with_capacity(params.max_new_tokens);
        let mut entropies = Vec::with_capacity(params.max_new_tokens);
        let mut finished_eos = false;

        for (cur_pos, step_idx) in (prompt_ids.len()..).zip(0..params.max_new_tokens) {
            let tok = sample_from_logits_f64(&logits, params, rng)?;
            completion_ids.push(tok.token_id);
            sampling_logprobs.push(tok.logprob);
            entropies.push(tok.entropy);

            if params.stop_token_ids.contains(&tok.token_id) {
                finished_eos = true;
                break;
            }
            if step_idx + 1 == params.max_new_tokens {
                break;
            }
            logits = self.run_step(trainer, &[tok.token_id], cur_pos, apply_lora)?;
        }

        Ok(GeneratedRollout {
            prompt_ids: prompt_ids.to_vec(),
            completion_ids,
            sampling_logprobs,
            entropies,
            finished_eos,
        })
    }

    /// Runs either prompt prefill (`pos_offset == 0, tokens.len() == P`) or 1-token KV-cached
    /// decode (`pos_offset == cur_pos, tokens.len() == 1`), returning FP32 logits `[V]` for the
    /// last token in `tokens`.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn run_step(
        &self,
        trainer: &CausalLoraTrainer<B>,
        tokens: &[u32],
        pos_offset: usize,
        apply_lora: bool,
    ) -> Result<Vec<f32>> {
        let s = tokens.len();
        let kv_len = pos_offset + s;
        let dev = trainer.model.dev.as_ref();
        let ops = &trainer.model.ops;
        let cfg = &trainer.model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let is_cuda = trainer.model.is_cuda;
        let dummy = trainer.model.dummy_bias.view();
        let scale = trainer.config.scale();

        let ids_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (pos_offset..(pos_offset + s)).map(|p| p as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;

        let mut batch = dev.begin_batch()?;

        // Token embeddings -> `h_a`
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

            ops.rmsnorm_bf16(
                &mut batch,
                B::reborrow(h_in),
                layer.input_layernorm.view(),
                self.x_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            layer.q_proj.forward(
                ops,
                &mut batch,
                self.x_norm.view(),
                layer.q_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                self.q_raw.view(),
                s,
                q_dim,
                d,
                is_cuda,
            )?;
            layer.k_proj.forward(
                ops,
                &mut batch,
                self.x_norm.view(),
                layer.k_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                self.k_raw.view(),
                s,
                kv_dim,
                d,
                is_cuda,
            )?;
            layer.v_proj.forward(
                ops,
                &mut batch,
                self.x_norm.view(),
                layer.v_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                self.v_tmp.view(),
                s,
                kv_dim,
                d,
                is_cuda,
            )?;
            batch.barrier()?;

            if apply_lora {
                if let Some(ref lp) = lora.q {
                    trainer.encode_lora_add(
                        &mut batch,
                        self.x_norm.view(),
                        lp,
                        self.q_raw.view(),
                        s,
                        scale,
                    )?;
                }
                if let Some(ref lp) = lora.k {
                    trainer.encode_lora_add(
                        &mut batch,
                        self.x_norm.view(),
                        lp,
                        self.k_raw.view(),
                        s,
                        scale,
                    )?;
                }
                if let Some(ref lp) = lora.v {
                    trainer.encode_lora_add(
                        &mut batch,
                        self.x_norm.view(),
                        lp,
                        self.v_tmp.view(),
                        s,
                        scale,
                    )?;
                }
            }

            let q_for_rope = if let Some(ref qn) = layer.q_norm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.q_raw.view(),
                    qn.view(),
                    self.q_normed.view(),
                    s * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                self.q_normed.view()
            } else {
                self.q_raw.view()
            };
            let k_for_rope = if let Some(ref kn) = layer.k_norm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.k_raw.view(),
                    kn.view(),
                    self.k_normed.view(),
                    s * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                self.k_normed.view()
            } else {
                self.k_raw.view()
            };
            if layer.q_norm.is_some() || layer.k_norm.is_some() {
                batch.barrier()?;
            }

            ops.rope_fwd_bf16(
                &mut batch,
                q_for_rope,
                pos_buf.view(),
                trainer.rope.cos.view(),
                trainer.rope.sin.view(),
                self.q_rot.view(),
                s,
                cfg.num_attention_heads,
                cfg.head_dim,
            )?;
            ops.rope_fwd_bf16(
                &mut batch,
                k_for_rope,
                pos_buf.view(),
                trainer.rope.cos.view(),
                trainer.rope.sin.view(),
                self.k_rot.view(),
                s,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )?;
            batch.barrier()?;

            // Append new K/V rows into per-layer KV cache at `pos_offset`
            ops.copy_rows_bf16(
                &mut batch,
                self.k_rot.view(),
                self.k_caches[l].view(),
                s,
                kv_dim,
                0,
                pos_offset,
            )?;
            ops.copy_rows_bf16(
                &mut batch,
                self.v_tmp.view(),
                self.v_caches[l].view(),
                s,
                kv_dim,
                0,
                pos_offset,
            )?;
            batch.barrier()?;

            let sdpa_p = SdpaFwdParams {
                q_len: s as u32,
                kv_len: kv_len as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                q_pos_offset: pos_offset as u32,
                scale: cfg.attn_scale(),
                _pad: 0,
            };
            ops.sdpa_fwd_causal_bf16(
                &mut batch,
                self.q_rot.view(),
                self.k_caches[l].view(),
                self.v_caches[l].view(),
                self.attn_out.view(),
                self.lse_tmp.view(),
                &sdpa_p,
            )?;
            batch.barrier()?;

            layer.o_proj.forward(
                ops,
                &mut batch,
                self.attn_out.view(),
                None,
                B::reborrow(dummy),
                self.o_out.view(),
                s,
                d,
                q_dim,
                is_cuda,
            )?;
            batch.barrier()?;
            if apply_lora && let Some(ref lp) = lora.o {
                trainer.encode_lora_add(
                    &mut batch,
                    self.attn_out.view(),
                    lp,
                    self.o_out.view(),
                    s,
                    scale,
                )?;
            }
            let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.o_out.view(),
                    post_attn.view(),
                    self.mlp_norm.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                self.mlp_norm.view()
            } else {
                self.o_out.view()
            };
            ops.add_scaled_bf16(&mut batch, h_in, o_post, self.h_mid.view(), 1.0, s * d)?;
            batch.barrier()?;

            ops.rmsnorm_bf16(
                &mut batch,
                self.h_mid.view(),
                layer.post_attention_layernorm.view(),
                self.mlp_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            layer.gate_proj.forward(
                ops,
                &mut batch,
                self.mlp_norm.view(),
                None,
                B::reborrow(dummy),
                self.gate.view(),
                s,
                inter,
                d,
                is_cuda,
            )?;
            layer.up_proj.forward(
                ops,
                &mut batch,
                self.mlp_norm.view(),
                None,
                B::reborrow(dummy),
                self.up.view(),
                s,
                inter,
                d,
                is_cuda,
            )?;
            batch.barrier()?;
            if apply_lora {
                if let Some(ref lp) = lora.gate {
                    trainer.encode_lora_add(
                        &mut batch,
                        self.mlp_norm.view(),
                        lp,
                        self.gate.view(),
                        s,
                        scale,
                    )?;
                }
                if let Some(ref lp) = lora.up {
                    trainer.encode_lora_add(
                        &mut batch,
                        self.mlp_norm.view(),
                        lp,
                        self.up.view(),
                        s,
                        scale,
                    )?;
                }
            }
            if cfg.use_geglu() {
                ops.geglu_bf16(
                    &mut batch,
                    self.gate.view(),
                    self.up.view(),
                    self.mlp_act.view(),
                    s * inter,
                )?;
            } else {
                ops.swiglu_bf16(
                    &mut batch,
                    self.gate.view(),
                    self.up.view(),
                    self.mlp_act.view(),
                    s * inter,
                )?;
            }
            batch.barrier()?;

            layer.down_proj.forward(
                ops,
                &mut batch,
                self.mlp_act.view(),
                None,
                B::reborrow(dummy),
                self.down_out.view(),
                s,
                d,
                inter,
                is_cuda,
            )?;
            batch.barrier()?;
            if apply_lora && let Some(ref lp) = lora.down {
                trainer.encode_lora_add(
                    &mut batch,
                    self.mlp_act.view(),
                    lp,
                    self.down_out.view(),
                    s,
                    scale,
                )?;
            }
            let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    self.down_out.view(),
                    post_ffn.view(),
                    self.x_norm.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                self.x_norm.view()
            } else {
                self.down_out.view()
            };
            ops.add_scaled_bf16(&mut batch, self.h_mid.view(), down_post, h_out, 1.0, s * d)?;
            batch.barrier()?;
            use_a_as_in = !use_a_as_in;
        }

        // Final RMSNorm on last token row only (`s - 1`) -> `last_hidden[1, D]` -> `logits_host[1,
        // V]`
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
            self.logits_host.view(),
            1,
            cfg.vocab_size,
            d,
            is_cuda,
        )?;
        batch.commit_and_wait()?;

        let bytes = &self.logits_host.as_bytes()?[..cfg.vocab_size * 2];
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| half::bf16::from_le_bytes(b).to_f32())
            .collect())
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
}
