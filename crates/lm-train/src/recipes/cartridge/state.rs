//! Configuration, distillation target types, and GPU scratchpad for [`super::CartridgeTrainer`].
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, Placement};

use crate::{config::CausalLmConfig, data::CausalExample, error::Result};

/// Hyperparameters for [`super::CartridgeTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CartridgeConfig {
    /// Number of learnable soft-prefix embedding slots `K` (`1..=512`; e.g., `32` or `64`).
    pub num_slots: usize,
    /// Decoupled AdamW weight decay applied to prefix slots.
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub grad_clip_norm: f32,
    /// Standard deviation for initial prefix slot sampling.
    pub init_std: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Apple CCE sequence chunk size (default `128`).
    pub cce_chunk_s: usize,
    /// Apple CCE vocabulary tile width (default `4096`; `1.00 MiB` scratch).
    pub cce_chunk_v: usize,
}

impl Default for CartridgeConfig {
    fn default() -> Self {
        Self {
            num_slots: 32,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            init_std: 0.02,
            seed: 42,
            cce_chunk_s: 128,
            cce_chunk_v: 4096,
        }
    }
}

/// Sparse top-K teacher probability target at one sequence position for exact KL distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TopKTeacherTarget {
    /// Position index `0..ex.seq_len()` inside the student example.
    pub position: usize,
    /// Teacher top-K vocabulary token IDs.
    pub token_ids: Vec<u32>,
    /// Teacher probabilities summing to `1.0` over `token_ids`.
    pub probs: Vec<f32>,
}

/// Training example for [`super::CartridgeTrainer`] (supervised QA pair or top-K KL distillation
/// target).
#[derive(Debug, Clone)]
pub struct CartridgeExample {
    /// Student `(input_ids, targets)` without the long context prepended.
    pub student: CausalExample,
    /// Optional sparse top-K teacher targets extracted from the frozen teacher with long context.
    pub topk_targets: Vec<TopKTeacherTarget>,
}

/// Diagnostics returned by a [`super::CartridgeTrainer`] forward/backward pass.
#[derive(Debug, Clone, Copy)]
pub struct CartridgeStepStats {
    /// Mean supervised NLL or Top-K KL divergence (nats/token).
    pub mean_loss: f64,
    /// Number of supervised positions.
    pub supervised_tokens: usize,
}

pub(super) struct CartridgeScratch<B: Backend> {
    pub(super) max_seq: usize,
    pub(super) layer_inputs: Vec<B::Buffer>,
    pub(super) pre_final_hidden: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) x_norm: B::Buffer,
    pub(super) q_raw: B::Buffer,
    pub(super) q_normed: B::Buffer,
    pub(super) q_rot: B::Buffer,
    pub(super) k_raw: B::Buffer,
    pub(super) k_normed: B::Buffer,
    pub(super) k_rot: B::Buffer,
    pub(super) v: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) lse: B::Buffer,
    pub(super) sdpa_delta: B::Buffer,
    pub(super) o_out: B::Buffer,
    pub(super) h_mid: B::Buffer,
    pub(super) mlp_norm: B::Buffer,
    pub(super) gate: B::Buffer,
    pub(super) up: B::Buffer,
    pub(super) mlp_act: B::Buffer,
    pub(super) down_out: B::Buffer,
    pub(super) dh: B::Buffer,
    pub(super) d_final: B::Buffer,
    pub(super) d_final_acc: B::Buffer,
    pub(super) d_mlp_act: B::Buffer,
    pub(super) d_gate: B::Buffer,
    pub(super) d_up: B::Buffer,
    pub(super) d_mlp_norm: B::Buffer,
    pub(super) d_attn_out: B::Buffer,
    pub(super) d_qr: B::Buffer,
    pub(super) d_kr_f32: B::Buffer,
    pub(super) d_v_f32: B::Buffer,
    pub(super) d_kr_bf16: B::Buffer,
    pub(super) d_v_bf16: B::Buffer,
    pub(super) d_qn: B::Buffer,
    pub(super) d_kn: B::Buffer,
    pub(super) d_q: B::Buffer,
    pub(super) d_k: B::Buffer,
    pub(super) d_x_norm: B::Buffer,
    pub(super) loss_host: B::Buffer,
    pub(super) logprob_host: B::Buffer,
    pub(super) prefix_grad_host: B::Buffer,
}

impl<B: Backend> CartridgeScratch<B> {
    pub(super) fn allocate(
        dev: &B,
        cfg: &CausalLmConfig,
        slots: usize,
        max_seq: usize,
    ) -> Result<Self> {
        let s = max_seq.max(slots + 16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let mut layer_inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layer_inputs.push(dev.alloc_buffer(s * d * 2, Placement::Device)?);
        }
        Ok(Self {
            max_seq: s,
            layer_inputs,
            pre_final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            lse: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            sdpa_delta: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            dh: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final_acc: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_qr: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kr_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_v_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_kr_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_v_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_qn: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kn: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_k: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            loss_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            logprob_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            prefix_grad_host: dev.alloc_buffer(slots * d * 2, Placement::Host)?,
        })
    }

    pub(super) fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        slots: usize,
        needed: usize,
    ) -> Result<()> {
        if needed > self.max_seq {
            let next = needed.next_power_of_two().max(slots + 64);
            *self = Self::allocate(dev, cfg, slots, next)?;
        }
        Ok(())
    }
}
