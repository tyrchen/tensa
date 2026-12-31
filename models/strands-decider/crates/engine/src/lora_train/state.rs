//! GPU LoRA parameter buffers, AdamW states, activation caches, and scratch workspace.

use half::bf16;
use tensa_core::{Backend, DeviceBuffer, Placement};
use tensa_ops::AdamWStepParams;

use super::config::{GRAD_NORM_BLOCKS_PER_TENSOR, LoraTarget};
use crate::{
    codes::MAX_CODES,
    config::Gemma4DeciderTextConfig,
    error::{Result, StrandsDeciderError},
};

pub(super) enum AdamState<B: Backend> {
    Fp32 {
        m: B::Buffer,
        v: B::Buffer,
    },
    Q8 {
        m_q8: B::Buffer,
        m_absmax: B::Buffer,
        v_q8: B::Buffer,
        v_absmax: B::Buffer,
    },
}

impl<B: Backend> AdamState<B> {
    pub(super) fn allocate(dev: &B, elems: usize, use_8bit: bool) -> Result<Self> {
        if use_8bit {
            let blocks = elems.div_ceil(tensa_ops::ADAMW_Q8_BLOCK_SIZE).max(1);
            Ok(Self::Q8 {
                m_q8: dev.alloc_zeroed_buffer(elems, Placement::Device)?,
                m_absmax: dev.alloc_zeroed_buffer(blocks * 4, Placement::Device)?,
                v_q8: dev.alloc_zeroed_buffer(elems, Placement::Device)?,
                v_absmax: dev.alloc_zeroed_buffer(blocks * 4, Placement::Device)?,
            })
        } else {
            Ok(Self::Fp32 {
                m: dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?,
                v: dev.alloc_zeroed_buffer(elems * 4, Placement::Device)?,
            })
        }
    }

    pub(super) fn memory_bytes(&self) -> usize {
        match self {
            Self::Fp32 { m, v } => m.len_bytes() + v.len_bytes(),
            Self::Q8 {
                m_q8,
                m_absmax,
                v_q8,
                v_absmax,
            } => m_q8.len_bytes() + m_absmax.len_bytes() + v_q8.len_bytes() + v_absmax.len_bytes(),
        }
    }

    pub(super) fn encode_step(
        &self,
        train: &tensa_ops::SharedTrainOps<B>,
        batch: &mut B::Batch,
        p_f32: B::View<'_>,
        grad: B::View<'_>,
        p_bf16: B::View<'_>,
        params: &AdamWStepParams,
    ) -> Result<()> {
        match self {
            Self::Fp32 { m, v } => {
                train.adamw_step_f32(batch, p_f32, grad, m.view(), v.view(), p_bf16, params)?;
            }
            Self::Q8 {
                m_q8,
                m_absmax,
                v_q8,
                v_absmax,
            } => {
                train.adamw_step_q8_f32(
                    batch,
                    p_f32,
                    grad,
                    m_q8.view(),
                    m_absmax.view(),
                    v_q8.view(),
                    v_absmax.view(),
                    p_bf16,
                    params,
                )?;
            }
        }
        Ok(())
    }
}

pub(super) struct LoraParam<B: Backend> {
    pub(super) layer: usize,
    pub(super) target: LoraTarget,
    pub(super) in_dim: usize,
    pub(super) out_dim: usize,
    pub(super) rank: usize,
    pub(super) a_f32: B::Buffer,
    pub(super) a_grad: B::Buffer,
    pub(super) a_opt: AdamState<B>,
    pub(super) a_bf16: B::Buffer,
    pub(super) b_f32: B::Buffer,
    pub(super) b_grad: B::Buffer,
    pub(super) b_opt: AdamState<B>,
    pub(super) b_bf16: B::Buffer,
}

impl<B: Backend> LoraParam<B> {
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    pub(super) fn allocate(
        dev: &B,
        layer: usize,
        target: LoraTarget,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        optimizer_8bit: bool,
        rng: &mut SplitMix64,
    ) -> Result<Self> {
        let a_elems = rank * in_dim;
        let b_elems = out_dim * rank;
        let bound = (1.0_f64 / (in_dim as f64)).sqrt();
        let mut a_init = Vec::with_capacity(a_elems);
        let mut a_bf16_init = Vec::with_capacity(a_elems);
        for _ in 0..a_elems {
            let v = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            a_init.push(v);
            a_bf16_init.push(bf16::from_f32(v));
        }

        Ok(Self {
            layer,
            target,
            in_dim,
            out_dim,
            rank,
            a_f32: dev.device_buffer_from_slice(&a_init)?,
            a_grad: dev.alloc_zeroed_buffer(a_elems * 4, Placement::Device)?,
            a_opt: AdamState::allocate(dev, a_elems, optimizer_8bit)?,
            a_bf16: dev.device_buffer_from_slice(&a_bf16_init)?,
            b_f32: dev.alloc_zeroed_buffer(b_elems * 4, Placement::Device)?,
            b_grad: dev.alloc_zeroed_buffer(b_elems * 4, Placement::Device)?,
            b_opt: AdamState::allocate(dev, b_elems, optimizer_8bit)?,
            b_bf16: dev.alloc_zeroed_buffer(b_elems * 2, Placement::Device)?,
        })
    }

    pub(super) const fn param_count(&self) -> usize {
        self.rank * self.in_dim + self.out_dim * self.rank
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.a_f32.len_bytes()
            + self.a_grad.len_bytes()
            + self.a_opt.memory_bytes()
            + self.a_bf16.len_bytes()
            + self.b_f32.len_bytes()
            + self.b_grad.len_bytes()
            + self.b_opt.memory_bytes()
            + self.b_bf16.len_bytes()
    }
}

pub(super) struct LayerLora<B: Backend> {
    pub(super) q: Option<LoraParam<B>>,
    pub(super) k: Option<LoraParam<B>>,
    pub(super) v: Option<LoraParam<B>>,
    pub(super) o: Option<LoraParam<B>>,
    pub(super) gate: Option<LoraParam<B>>,
    pub(super) up: Option<LoraParam<B>>,
    pub(super) down: Option<LoraParam<B>>,
}

impl<B: Backend> LayerLora<B> {
    pub(super) fn iter(&self) -> impl Iterator<Item = &LoraParam<B>> {
        [
            self.q.as_ref(),
            self.k.as_ref(),
            self.v.as_ref(),
            self.o.as_ref(),
            self.gate.as_ref(),
            self.up.as_ref(),
            self.down.as_ref(),
        ]
        .into_iter()
        .flatten()
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = &mut LoraParam<B>> {
        [
            self.q.as_mut(),
            self.k.as_mut(),
            self.v.as_mut(),
            self.o.as_mut(),
            self.gate.as_mut(),
            self.up.as_mut(),
            self.down.as_mut(),
        ]
        .into_iter()
        .flatten()
    }
}

/// Full forward activation cache for one KV-shared layer (`M = 1`, ~121 KB/layer on E2B -> zero
/// recomputation in layers `first_shared..num_layers`).
pub(super) struct SharedLayerCache<B: Backend> {
    pub(super) h_in: B::Buffer,
    pub(super) n1: B::Buffer,
    pub(super) q_raw: B::Buffer,
    pub(super) q: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) o_raw: B::Buffer,
    pub(super) h1: B::Buffer,
    pub(super) n2: B::Buffer,
    pub(super) gate_up: B::Buffer,
    pub(super) ff_mid: B::Buffer,
    pub(super) down_raw: B::Buffer,
    pub(super) h2: B::Buffer,
    pub(super) pg_raw: Option<B::Buffer>,
    pub(super) pg_act: Option<B::Buffer>,
    pub(super) p_proj: Option<B::Buffer>,
}

impl<B: Backend> SharedLayerCache<B> {
    pub(super) fn allocate(
        dev: &B,
        cap_batch: usize,
        d: usize,
        q_dim: usize,
        inter: usize,
        ple_dim: usize,
    ) -> Result<Self> {
        let (pg_raw, pg_act, p_proj) = if ple_dim > 0 {
            (
                Some(dev.alloc_buffer(cap_batch * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_batch * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            h_in: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            n1: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(cap_batch * q_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_batch * q_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_batch * q_dim * 2, Placement::Device)?,
            o_raw: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            h1: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            n2: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(cap_batch * inter * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(cap_batch * inter * 2, Placement::Device)?,
            down_raw: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            h2: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            pg_raw,
            pg_act,
            p_proj,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        let mut total = self.h_in.len_bytes()
            + self.n1.len_bytes()
            + self.q_raw.len_bytes()
            + self.q.len_bytes()
            + self.attn_out.len_bytes()
            + self.o_raw.len_bytes()
            + self.h1.len_bytes()
            + self.n2.len_bytes()
            + self.gate_up.len_bytes()
            + self.ff_mid.len_bytes()
            + self.down_raw.len_bytes()
            + self.h2.len_bytes();
        if let Some(b) = &self.pg_raw {
            total += b.len_bytes();
        }
        if let Some(b) = &self.pg_act {
            total += b.len_bytes();
        }
        if let Some(b) = &self.p_proj {
            total += b.len_bytes();
        }
        total
    }
}

/// Forward activations for one non-shared layer (`l < first_shared`), reused either as a single
/// recomputation scratchpad (`S > checkpoint_threshold_seq` / inference) or per-layer cache
/// (`S <= checkpoint_threshold_seq` -> zero recomputation!).
pub(super) struct NsActs<B: Backend> {
    pub(super) n1: B::Buffer,
    pub(super) qkv: B::Buffer,
    pub(super) q: B::Buffer,
    pub(super) k: B::Buffer,
    pub(super) v: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) o_raw: B::Buffer,
    pub(super) h1: B::Buffer,
    pub(super) n2: B::Buffer,
    pub(super) gate_up: B::Buffer,
    pub(super) ff_mid: B::Buffer,
    pub(super) down_raw: B::Buffer,
    pub(super) h2: B::Buffer,
    pub(super) pg_raw: Option<B::Buffer>,
    pub(super) pg_act: Option<B::Buffer>,
    pub(super) p_proj: Option<B::Buffer>,
}

impl<B: Backend> NsActs<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn allocate(
        dev: &B,
        cap_seq: usize,
        d: usize,
        q_dim: usize,
        kv_dim: usize,
        qkv_dim: usize,
        inter: usize,
        ple_dim: usize,
    ) -> Result<Self> {
        let (pg_raw, pg_act, p_proj) = if ple_dim > 0 {
            (
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            n1: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            qkv: dev.alloc_buffer(cap_seq * qkv_dim * 2, Placement::Device)?,
            q: dev.alloc_buffer(cap_seq * q_dim * 2, Placement::Device)?,
            k: dev.alloc_buffer((cap_seq * kv_dim).max(16) * 2, Placement::Device)?,
            v: dev.alloc_buffer((cap_seq * kv_dim).max(16) * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_seq * q_dim * 2, Placement::Device)?,
            o_raw: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            h1: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            n2: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            gate_up: dev.alloc_buffer(cap_seq * inter * 2 * 2, Placement::Device)?,
            ff_mid: dev.alloc_buffer(cap_seq * inter * 2, Placement::Device)?,
            down_raw: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            h2: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            pg_raw,
            pg_act,
            p_proj,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        let mut total = self.n1.len_bytes()
            + self.qkv.len_bytes()
            + self.q.len_bytes()
            + self.k.len_bytes()
            + self.v.len_bytes()
            + self.attn_out.len_bytes()
            + self.o_raw.len_bytes()
            + self.h1.len_bytes()
            + self.n2.len_bytes()
            + self.gate_up.len_bytes()
            + self.ff_mid.len_bytes()
            + self.down_raw.len_bytes()
            + self.h2.len_bytes();
        for b in [&self.pg_raw, &self.pg_act, &self.p_proj]
            .into_iter()
            .flatten()
        {
            total += b.len_bytes();
        }
        total
    }
}

/// Static, monotonically-grown GPU activation & gradient workspace for [`LoraTrainer`].
pub(super) struct LoraTrainScratch<B: Backend> {
    pub(super) cap_seq: usize,
    pub(super) cap_batch: usize,
    // Checkpointed inputs for non-shared layers `0..first_shared` + output entering slice
    pub(super) layer_inputs: Vec<B::Buffer>,
    pub(super) post_ns_hidden: B::Buffer,
    // Shared KV anchors (produced by anchor layers, read by all shared layers)
    pub(super) shared_sl_k: B::Buffer,
    pub(super) shared_sl_v: B::Buffer,
    pub(super) shared_fl_k: B::Buffer,
    pub(super) shared_fl_v: B::Buffer,
    // PLE constant per-layer tensors
    pub(super) ple_tok: Option<B::Buffer>,
    pub(super) ple_ctx: Option<B::Buffer>,
    pub(super) ple_layer_major: Option<B::Buffer>,
    pub(super) ple_sliced: Option<B::Buffer>,
    // Single-layer non-shared forward / recompute scratchpad + optional per-layer zero-recompute
    // cache (allocated lazily when `need_kv_grads && seq_len <= checkpoint_threshold_seq`)
    pub(super) ns_scratch: NsActs<B>,
    pub(super) ns_caches: Vec<NsActs<B>>,
    pub(super) ns_cache_cap_seq: usize,
    pub(super) tmp_d: B::Buffer,
    // Full activation cache for shared layers `first_shared..num_layers` (`M = batch_size`)
    pub(super) shared_caches: Vec<SharedLayerCache<B>>,
    pub(super) pre_final_hidden: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) logits_raw: B::Buffer,
    // Backward scratchpad
    pub(super) dh_full: B::Buffer,
    pub(super) dh_sliced: B::Buffer,
    pub(super) d_logits_raw: B::Buffer,
    pub(super) d_final_hidden: B::Buffer,
    pub(super) d_tmp_d: B::Buffer,
    pub(super) d_n: B::Buffer,
    pub(super) d_attn_out: B::Buffer,
    pub(super) d_q: B::Buffer,
    pub(super) d_q_normed: B::Buffer,
    pub(super) d_q_raw: B::Buffer,
    pub(super) d_qkv: B::Buffer,
    pub(super) sub_buf: B::Buffer,
    pub(super) lora_u: B::Buffer,
    pub(super) lora_du: B::Buffer,
    pub(super) d_gate_up: B::Buffer,
    pub(super) d_ff_mid: B::Buffer,
    pub(super) d_pg_act: Option<B::Buffer>,
    pub(super) d_pg_raw: Option<B::Buffer>,
    // SDPA FP32 backward buffers
    pub(super) lse_f32: B::Buffer,
    pub(super) delta_f32: B::Buffer,
    pub(super) dk_tmp_f32: B::Buffer,
    pub(super) dv_tmp_f32: B::Buffer,
    pub(super) dk_shared_sl_f32: B::Buffer,
    pub(super) dv_shared_sl_f32: B::Buffer,
    pub(super) dk_shared_fl_f32: B::Buffer,
    pub(super) dv_shared_fl_f32: B::Buffer,
    // Host-visible tiny readout / scalar buffers
    pub(super) loss_host: B::Buffer,
    pub(super) logprob_host: B::Buffer,
    pub(super) entropy_host: B::Buffer,
    pub(super) logits_host: B::Buffer,
    pub(super) grad_norm_host: B::Buffer,
}

impl<B: Backend> LoraTrainScratch<B> {
    pub(super) fn allocate(
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        rank: usize,
        cap_seq: usize,
        cap_batch: usize,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let n_heads = tc.num_attention_heads;
        let fl_kv_h = tc
            .num_global_key_value_heads
            .unwrap_or(tc.num_key_value_heads);
        let max_q_dim = (n_heads * tc.head_dim).max(n_heads * tc.global_head_dim);
        let max_kv_dim = (tc.num_key_value_heads * tc.head_dim).max(fl_kv_h * tc.global_head_dim);
        let max_qkv_dim = (n_heads * tc.head_dim + 2 * tc.num_key_value_heads * tc.head_dim)
            .max(n_heads * tc.global_head_dim + 2 * fl_kv_h * tc.global_head_dim);

        let max_inter_ns = (0..first_shared.max(1))
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let max_inter_sh = (first_shared..num_layers)
            .map(|i| tc.layer_intermediate_size(i))
            .max()
            .unwrap_or(tc.intermediate_size);
        let eff_rows = cap_seq.max(cap_batch);
        let mlp_elems = (cap_seq * max_inter_ns).max(cap_batch * max_inter_sh);
        let sub_elems =
            (cap_seq * max_q_dim.max(max_inter_ns)).max(cap_batch * max_q_dim.max(max_inter_sh));

        let mut layer_inputs = Vec::with_capacity(first_shared);
        for _ in 0..first_shared {
            layer_inputs.push(dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?);
        }

        let mut shared_caches = Vec::with_capacity(num_layers.saturating_sub(first_shared));
        for l in first_shared..num_layers {
            let (hd, _, _) = tc.layer_attn_dims(l);
            let q_dim = n_heads * hd;
            let inter = tc.layer_intermediate_size(l);
            shared_caches.push(SharedLayerCache::allocate(
                dev, cap_batch, d, q_dim, inter, ple_dim,
            )?);
        }

        let (ple_tok, ple_ctx, ple_layer_major, ple_sliced, d_pg_act, d_pg_raw) = if ple_dim > 0 {
            let ple_total = cap_seq * num_layers * ple_dim;
            (
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(ple_total * 2, Placement::Device)?),
                Some(dev.alloc_buffer(num_layers * cap_batch * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(eff_rows * ple_dim * 2, Placement::Device)?),
                Some(dev.alloc_buffer(eff_rows * ple_dim * 2, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let ns_scratch = NsActs::allocate(
            dev,
            cap_seq,
            d,
            max_q_dim,
            max_kv_dim,
            max_qkv_dim,
            max_inter_ns,
            ple_dim,
        )?;
        let sl_kv_elems = (cap_seq * tc.num_key_value_heads * tc.head_dim).max(16);
        let fl_kv_elems = (cap_seq * fl_kv_h * tc.global_head_dim).max(16);

        Ok(Self {
            cap_seq,
            cap_batch,
            layer_inputs,
            post_ns_hidden: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            shared_sl_k: dev.alloc_buffer(sl_kv_elems * 2, Placement::Device)?,
            shared_sl_v: dev.alloc_buffer(sl_kv_elems * 2, Placement::Device)?,
            shared_fl_k: dev.alloc_buffer(fl_kv_elems * 2, Placement::Device)?,
            shared_fl_v: dev.alloc_buffer(fl_kv_elems * 2, Placement::Device)?,
            ple_tok,
            ple_ctx,
            ple_layer_major,
            ple_sliced,
            ns_scratch,
            ns_caches: Vec::new(),
            ns_cache_cap_seq: 0,
            tmp_d: dev.alloc_buffer(eff_rows * d * 2, Placement::Device)?,
            shared_caches,
            pre_final_hidden: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            logits_raw: dev.alloc_buffer(cap_batch * MAX_CODES * 2, Placement::Device)?,
            dh_full: dev.alloc_buffer(cap_seq * d * 2, Placement::Device)?,
            dh_sliced: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            d_logits_raw: dev.alloc_buffer(cap_batch * MAX_CODES * 2, Placement::Device)?,
            d_final_hidden: dev.alloc_buffer(cap_batch * d * 2, Placement::Device)?,
            d_tmp_d: dev.alloc_buffer(eff_rows * d * 2, Placement::Device)?,
            d_n: dev.alloc_buffer(eff_rows * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(eff_rows * max_q_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(eff_rows * max_q_dim * 2, Placement::Device)?,
            d_q_normed: dev.alloc_buffer(cap_batch * max_q_dim * 2, Placement::Device)?,
            d_q_raw: dev.alloc_buffer(cap_batch * max_q_dim * 2, Placement::Device)?,
            d_qkv: dev.alloc_buffer(cap_seq * max_qkv_dim * 2, Placement::Device)?,
            sub_buf: dev.alloc_buffer(sub_elems * 2, Placement::Device)?,
            lora_u: dev.alloc_buffer((eff_rows * rank).max(16) * 2, Placement::Device)?,
            lora_du: dev.alloc_buffer((eff_rows * rank).max(16) * 2, Placement::Device)?,
            d_gate_up: dev.alloc_buffer(mlp_elems * 2 * 2, Placement::Device)?,
            d_ff_mid: dev.alloc_buffer(mlp_elems * 2, Placement::Device)?,
            d_pg_act,
            d_pg_raw,
            lse_f32: dev.alloc_buffer((eff_rows * n_heads).max(16) * 4, Placement::Device)?,
            delta_f32: dev.alloc_buffer((eff_rows * n_heads).max(16) * 4, Placement::Device)?,
            dk_tmp_f32: dev.alloc_buffer((cap_seq * max_kv_dim).max(16) * 4, Placement::Device)?,
            dv_tmp_f32: dev.alloc_buffer((cap_seq * max_kv_dim).max(16) * 4, Placement::Device)?,
            dk_shared_sl_f32: dev.alloc_buffer(sl_kv_elems * 4, Placement::Device)?,
            dv_shared_sl_f32: dev.alloc_buffer(sl_kv_elems * 4, Placement::Device)?,
            dk_shared_fl_f32: dev.alloc_buffer(fl_kv_elems * 4, Placement::Device)?,
            dv_shared_fl_f32: dev.alloc_buffer(fl_kv_elems * 4, Placement::Device)?,
            loss_host: dev.alloc_buffer((cap_batch * 4).max(16), Placement::Host)?,
            logprob_host: dev.alloc_buffer((cap_batch * 4).max(16), Placement::Host)?,
            entropy_host: dev.alloc_buffer((cap_batch * 4).max(16), Placement::Host)?,
            logits_host: dev.alloc_buffer(cap_batch * MAX_CODES * 2, Placement::Host)?,
            grad_norm_host: dev.alloc_buffer(
                (num_layers * 14 * GRAD_NORM_BLOCKS_PER_TENSOR).max(64) * 4,
                Placement::Host,
            )?,
        })
    }

    pub(super) fn ensure_capacity(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        rank: usize,
        need_seq: usize,
        need_batch: usize,
    ) -> Result<()> {
        if need_seq <= self.cap_seq && need_batch <= self.cap_batch {
            return Ok(());
        }
        let next_seq = need_seq.max(self.cap_seq).next_power_of_two().max(512);
        let next_batch = need_batch.max(self.cap_batch).next_power_of_two().max(16);
        *self = Self::allocate(dev, tc, rank, next_seq, next_batch)?;
        Ok(())
    }

    pub(super) fn ensure_ns_cache(
        &mut self,
        dev: &B,
        tc: &Gemma4DeciderTextConfig,
        need_seq: usize,
        max_cache_seq: usize,
    ) -> Result<()> {
        let first_shared = tc.first_kv_shared_layer();
        if first_shared == 0
            || (self.ns_caches.len() == first_shared && need_seq <= self.ns_cache_cap_seq)
        {
            return Ok(());
        }
        let cap = need_seq
            .next_power_of_two()
            .min(max_cache_seq)
            .max(need_seq);
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let mut caches = Vec::with_capacity(first_shared);
        for l in 0..first_shared {
            let (hd, kv_h, k_eq_v) = tc.layer_attn_dims(l);
            let q_dim = n_heads * hd;
            let kv_dim = kv_h * hd;
            let qkv_dim = q_dim + if k_eq_v { kv_dim } else { 2 * kv_dim };
            let inter = tc.layer_intermediate_size(l);
            // Anchor layers already persist K/V in `shared_{sl,fl}_{k,v}`, so skip duplicating
            // them.
            let alloc_kv_dim = if tc.stores_shared_kv(l) { 0 } else { kv_dim };
            caches.push(NsActs::allocate(
                dev,
                cap,
                d,
                q_dim,
                alloc_kv_dim,
                qkv_dim,
                inter,
                ple_dim,
            )?);
        }
        self.ns_caches = caches;
        self.ns_cache_cap_seq = cap;
        Ok(())
    }

    pub(super) fn memory_bytes(&self) -> usize {
        let mut total: usize = self.layer_inputs.iter().map(DeviceBuffer::len_bytes).sum();
        total += self.ns_scratch.memory_bytes();
        total += self
            .ns_caches
            .iter()
            .map(NsActs::memory_bytes)
            .sum::<usize>();
        total += self
            .shared_caches
            .iter()
            .map(SharedLayerCache::memory_bytes)
            .sum::<usize>();
        for buf in [
            &self.post_ns_hidden,
            &self.shared_sl_k,
            &self.shared_sl_v,
            &self.shared_fl_k,
            &self.shared_fl_v,
            &self.tmp_d,
            &self.pre_final_hidden,
            &self.final_hidden,
            &self.logits_raw,
            &self.dh_full,
            &self.dh_sliced,
            &self.d_logits_raw,
            &self.d_final_hidden,
            &self.d_tmp_d,
            &self.d_n,
            &self.d_attn_out,
            &self.d_q,
            &self.d_q_normed,
            &self.d_q_raw,
            &self.d_qkv,
            &self.sub_buf,
            &self.lora_u,
            &self.lora_du,
            &self.d_gate_up,
            &self.d_ff_mid,
            &self.lse_f32,
            &self.delta_f32,
            &self.dk_tmp_f32,
            &self.dv_tmp_f32,
            &self.dk_shared_sl_f32,
            &self.dv_shared_sl_f32,
            &self.dk_shared_fl_f32,
            &self.dv_shared_fl_f32,
            &self.loss_host,
            &self.logprob_host,
            &self.entropy_host,
            &self.logits_host,
            &self.grad_norm_host,
        ] {
            total += buf.len_bytes();
        }
        for b in [
            &self.ple_tok,
            &self.ple_ctx,
            &self.ple_layer_major,
            &self.ple_sliced,
            &self.d_pg_act,
            &self.d_pg_raw,
        ]
        .into_iter()
        .flatten()
        {
            total += b.len_bytes();
        }
        total
    }
}

pub(super) fn read_f32_slice<B: Backend>(buf: &B::Buffer, count: usize) -> Result<Vec<f32>> {
    let bytes = buf.as_bytes()?;
    if bytes.len() < count * 4 {
        return Err(StrandsDeciderError::Config(format!(
            "host scalar buffer smaller than {} bytes",
            count * 4
        )));
    }
    Ok(bytes[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

pub(super) fn expect_bf16_weight<'a, B: Backend>(
    lw: &'a crate::model::LinearWeight<B>,
    name: &str,
) -> Result<&'a B::Buffer> {
    match lw {
        crate::model::LinearWeight::Bf16(buf) => Ok(buf),
        crate::model::LinearWeight::Quant(_)
        | crate::model::LinearWeight::Mixed(_)
        | crate::model::LinearWeight::Marlin(_) => Err(StrandsDeciderError::Config(format!(
            "cannot merge LoRA in-place into quantized base weight '{name}'; load model with \
             BaseQuantMode::Bf16 to merge"
        ))),
    }
}

/// Deterministic SplitMix64 PRNG for reproducible LoRA initialization.
pub(super) struct SplitMix64(u64);

impl SplitMix64 {
    pub(super) const fn new(seed: u64) -> Self {
        Self(seed)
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
}
