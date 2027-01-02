//! Pre-allocated fixed-address GPU scratch arena for [`super::BlueprintSession`].
//!
//! Allocated once per session (and lazily grown only on longer prefills) so single-token decode
//! performs zero GPU buffer allocations and remains compatible with `DecodeStepGraph` replay.
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{Backend, Placement};

use super::spec::{ChannelMixerSpec, DecoderBlueprint};
use crate::error::Result;

/// Compact per-layer compressed host shadow for fast host-assisted quantized KV (`Int8` /
/// non-paged fallback) eliminating $O(\text{layers} \times \text{seq\_len})$ per-row D2H syncs.
#[derive(Default)]
pub(crate) struct LayerHostQuantMirror {
    pub(crate) valid_slots: usize,
    pub(crate) k_payload: Vec<u8>,
    pub(crate) v_payload: Vec<u8>,
    pub(crate) k_scales: Vec<u8>,
    pub(crate) v_scales: Vec<u8>,
}

/// Reusable host-side staging and compressed KV mirror attached to [`BlueprintScratch<B>`].
#[derive(Default)]
pub(crate) struct HostQuantKvMirror {
    pub(crate) synced_revision: u64,
    pub(crate) layers: Vec<LayerHostQuantMirror>,
    pub(crate) k_in_raw: Vec<u8>,
    pub(crate) v_in_raw: Vec<u8>,
    pub(crate) k_in_bf16: Vec<bf16>,
    pub(crate) v_in_bf16: Vec<bf16>,
    pub(crate) deq_k_bytes: Vec<u8>,
    pub(crate) deq_v_bytes: Vec<u8>,
}

impl HostQuantKvMirror {
    pub(crate) fn new(num_layers: usize) -> Self {
        Self {
            synced_revision: u64::MAX,
            layers: (0..num_layers)
                .map(|_| LayerHostQuantMirror::default())
                .collect(),
            ..Self::default()
        }
    }

    pub(crate) fn invalidate(&mut self) {
        self.synced_revision = u64::MAX;
        for l in &mut self.layers {
            l.valid_slots = 0;
        }
    }
}

/// Pre-allocated fixed-address GPU scratch buffers for [`super::BlueprintSession`].
pub(crate) struct BlueprintScratch<B: Backend> {
    pub(crate) cap_m: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) reallocations: usize,
    // Fixed-address host-writable control buffers
    pub(crate) token_ids: B::Buffer,
    pub(crate) pos_u32: B::Buffer,
    pub(crate) rope_pos3: B::Buffer,
    pub(crate) layer_write_slots: Vec<B::Buffer>,
    pub(crate) layer_kv_lens: Vec<B::Buffer>,
    pub(crate) static_full_slots: B::Buffer,
    pub(crate) static_sliding_slots: Vec<Option<B::Buffer>>,
    pub(crate) prefill_slot_table: B::Buffer,
    pub(crate) prefill_lens: B::Buffer,
    // Activation buffers
    pub(crate) h: B::Buffer,
    pub(crate) norm_buf: B::Buffer,
    pub(crate) qkv: B::Buffer,
    pub(crate) q: B::Buffer,
    pub(crate) k: B::Buffer,
    pub(crate) v: B::Buffer,
    pub(crate) attn_out: B::Buffer,
    pub(crate) proj_out: B::Buffer,
    pub(crate) gate: B::Buffer,
    pub(crate) up: B::Buffer,
    pub(crate) last_h: B::Buffer,
    pub(crate) hidden_f32: B::Buffer,
    pub(crate) logits_bf16: B::Buffer,
    pub(crate) logits_f32: B::Buffer,
    pub(crate) ones: B::Buffer,
    // Lazy batch-argmax scratch (allocated only on `AllArgmax` readout)
    pub(crate) argmax_logits_bf16: Option<B::Buffer>,
    pub(crate) argmax_partial_vals: Option<B::Buffer>,
    pub(crate) argmax_partial_idxs: Option<B::Buffer>,
    pub(crate) argmax_out_ids: Option<B::Buffer>,
    pub(crate) argmax_cap_m: usize,
    // MoE scratch buffers (allocated only when blueprint has SparseMoe layers)
    pub(crate) moe_router_bf16: Option<B::Buffer>,
    pub(crate) moe_router_f32: Option<B::Buffer>,
    pub(crate) moe_softmax_f32: Option<B::Buffer>,
    pub(crate) moe_lse_f32: Option<B::Buffer>,
    pub(crate) moe_topk_idx: Option<B::Buffer>,
    pub(crate) moe_topk_w: Option<B::Buffer>,
    pub(crate) moe_counts: Option<B::Buffer>,
    pub(crate) moe_prob_sum: Option<B::Buffer>,
    pub(crate) moe_z_loss: Option<B::Buffer>,
    pub(crate) moe_act_bf16: Option<B::Buffer>,
    pub(crate) moe_shared_gate: Option<B::Buffer>,
    pub(crate) moe_shared_up: Option<B::Buffer>,
    pub(crate) moe_shared_out: Option<B::Buffer>,
    // Opt-in LoRA scratch buffer (allocated ONLY when RuntimeLoraOverlay is mounted)
    pub(crate) lora_scratch: Option<B::Buffer>,
    pub(crate) lora_cap_bytes: usize,
    // Opt-in quantized KV scratch buffers (allocated ONLY when UnifiedKvCache is quantized)
    pub(crate) fp8_query_seq_idx: Option<B::Buffer>,
    pub(crate) rot_q: Option<B::Buffer>,
    pub(crate) rot_out: Option<B::Buffer>,
    pub(crate) kv_deq_k: Option<B::Buffer>,
    pub(crate) kv_deq_v: Option<B::Buffer>,
    pub(crate) quant_kv_cap_m: usize,
    pub(crate) quant_kv_cap_seq: usize,
    pub(crate) host_quant_mirror: Option<HostQuantKvMirror>,
}

impl<B: Backend> fmt::Debug for BlueprintScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintScratch")
            .field("cap_m", &self.cap_m)
            .field("max_seq_len", &self.max_seq_len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintScratch<B> {
    pub(crate) fn allocate(
        dev: &B,
        bp: &DecoderBlueprint,
        max_seq_len: usize,
        initial_cap_m: usize,
    ) -> Result<Self> {
        let cap_m = initial_cap_m.max(1);
        let max_seq = max_seq_len.max(1);
        let d = bp.hidden_size;
        let v = bp.vocab_size;

        let max_q_dim = bp
            .layers
            .iter()
            .map(|l| l.token_mixer.num_heads() * l.token_mixer.head_dim())
            .max()
            .unwrap_or(d);
        let max_kv_dim = bp
            .layers
            .iter()
            .map(|l| l.token_mixer.num_kv_heads() * l.token_mixer.head_dim())
            .max()
            .unwrap_or(d);
        let max_dense_inter = bp
            .layers
            .iter()
            .filter_map(|l| match l.channel_mixer {
                ChannelMixerSpec::DenseSwiGlu { intermediate_size }
                | ChannelMixerSpec::DenseGeGlu { intermediate_size } => Some(intermediate_size),
                ChannelMixerSpec::SparseMoe { .. } => None,
            })
            .max()
            .unwrap_or(d);

        let full_slots_host: Vec<u32> = (0..max_seq)
            .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
            .collect();
        let static_full_slots = dev.device_buffer_from_slice(&full_slots_host)?;

        let mut layer_write_slots = Vec::with_capacity(bp.layers.len());
        let mut layer_kv_lens = Vec::with_capacity(bp.layers.len());
        let mut static_sliding_slots = Vec::with_capacity(bp.layers.len());
        for l in &bp.layers {
            layer_write_slots
                .push(dev.alloc_zeroed_buffer(cap_m.saturating_mul(4).max(64), Placement::Host)?);
            layer_kv_lens
                .push(dev.alloc_zeroed_buffer(cap_m.saturating_mul(4).max(64), Placement::Host)?);
            if let Some(win) = l.token_mixer.window_size() {
                let cap = win.min(max_seq);
                let ring: Vec<u32> = (0..cap)
                    .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
                    .collect();
                static_sliding_slots.push(Some(dev.device_buffer_from_slice(&ring)?));
            } else {
                static_sliding_slots.push(None);
            }
        }

        let max_ones_dim = d.max(max_q_dim).max(max_kv_dim).max(max_dense_inter);
        let ones_bits =
            vec![bf16::from_f32(1.0).to_bits(); cap_m.saturating_mul(max_ones_dim).max(32)];

        let max_e = bp
            .layers
            .iter()
            .filter_map(|l| match l.channel_mixer {
                ChannelMixerSpec::SparseMoe { num_experts, .. } => Some(num_experts),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_k = bp
            .layers
            .iter()
            .filter_map(|l| match l.channel_mixer {
                ChannelMixerSpec::SparseMoe { top_k, .. } => Some(top_k),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_moe_i = bp
            .layers
            .iter()
            .filter_map(|l| match l.channel_mixer {
                ChannelMixerSpec::SparseMoe {
                    expert_intermediate_size,
                    ..
                } => Some(expert_intermediate_size),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let max_sh_i = bp
            .layers
            .iter()
            .filter_map(|l| match l.channel_mixer {
                ChannelMixerSpec::SparseMoe {
                    shared_expert_intermediate_size,
                    ..
                } => shared_expert_intermediate_size,
                _ => None,
            })
            .max()
            .unwrap_or(0);

        let (
            moe_router_bf16,
            moe_router_f32,
            moe_softmax_f32,
            moe_lse_f32,
            moe_topk_idx,
            moe_topk_w,
            moe_counts,
            moe_prob_sum,
            moe_z_loss,
            moe_act_bf16,
        ) = if max_e > 0 {
            (
                Some(dev.alloc_buffer(cap_m * max_e * 2 + 64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * max_e * 4 + 64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * max_e * 4 + 64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * 4 + 64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * max_k * 4 + 64, Placement::Host)?),
                Some(dev.alloc_buffer(cap_m * max_k * 4 + 64, Placement::Host)?),
                Some(dev.alloc_zeroed_buffer(max_e * 4 + 64, Placement::Device)?),
                Some(dev.alloc_zeroed_buffer(max_e * 4 + 64, Placement::Device)?),
                Some(dev.alloc_zeroed_buffer(64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * max_k * max_moe_i * 2 + 64, Placement::Device)?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None)
        };

        let (moe_shared_gate, moe_shared_up, moe_shared_out) = if max_sh_i > 0 {
            (
                Some(dev.alloc_buffer(cap_m * max_sh_i * 2 + 64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * max_sh_i * 2 + 64, Placement::Device)?),
                Some(dev.alloc_buffer(cap_m * d * 2 + 64, Placement::Device)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            cap_m,
            max_seq_len: max_seq,
            reallocations: 0,
            token_ids: dev.alloc_buffer(cap_m.saturating_mul(4).max(64), Placement::Host)?,
            pos_u32: dev.alloc_buffer(cap_m.saturating_mul(4).max(64), Placement::Host)?,
            rope_pos3: dev.alloc_buffer(cap_m.saturating_mul(12).max(64), Placement::Host)?,
            layer_write_slots,
            layer_kv_lens,
            static_full_slots,
            static_sliding_slots,
            prefill_slot_table: dev.alloc_buffer(
                cap_m.saturating_mul(max_seq).saturating_mul(4).max(64),
                Placement::Host,
            )?,
            prefill_lens: dev.alloc_buffer(cap_m.saturating_mul(4).max(64), Placement::Host)?,
            h: dev.alloc_buffer(cap_m * d * 2 + 64, Placement::Device)?,
            norm_buf: dev.alloc_buffer(cap_m * d * 2 + 64, Placement::Device)?,
            qkv: dev.alloc_buffer(
                cap_m * (max_q_dim + 2 * max_kv_dim) * 2 + 64,
                Placement::Device,
            )?,
            q: dev.alloc_buffer(cap_m * max_q_dim * 2 + 64, Placement::Device)?,
            k: dev.alloc_buffer(cap_m * max_kv_dim * 2 + 64, Placement::Device)?,
            v: dev.alloc_buffer(cap_m * max_kv_dim * 2 + 64, Placement::Device)?,
            attn_out: dev.alloc_buffer(cap_m * max_q_dim * 2 + 64, Placement::Device)?,
            proj_out: dev.alloc_buffer(cap_m * d * 2 + 64, Placement::Device)?,
            gate: dev.alloc_buffer(cap_m * max_dense_inter * 2 + 64, Placement::Device)?,
            up: dev.alloc_buffer(cap_m * max_dense_inter * 2 + 64, Placement::Device)?,
            last_h: dev.alloc_buffer(d * 2 + 64, Placement::Device)?,
            hidden_f32: dev.alloc_buffer(cap_m * d * 4 + 64, Placement::Host)?,
            logits_bf16: dev.alloc_buffer(v * 2 + 64, Placement::Device)?,
            logits_f32: dev.alloc_buffer(v * 4 + 64, Placement::Host)?,
            ones: dev.device_buffer_from_slice(&ones_bits)?,
            argmax_logits_bf16: None,
            argmax_partial_vals: None,
            argmax_partial_idxs: None,
            argmax_out_ids: None,
            argmax_cap_m: 0,
            moe_router_bf16,
            moe_router_f32,
            moe_softmax_f32,
            moe_lse_f32,
            moe_topk_idx,
            moe_topk_w,
            moe_counts,
            moe_prob_sum,
            moe_z_loss,
            moe_act_bf16,
            moe_shared_gate,
            moe_shared_up,
            moe_shared_out,
            lora_scratch: None,
            lora_cap_bytes: 0,
            fp8_query_seq_idx: None,
            rot_q: None,
            rot_out: None,
            kv_deq_k: None,
            kv_deq_v: None,
            quant_kv_cap_m: 0,
            quant_kv_cap_seq: 0,
            host_quant_mirror: None,
        })
    }

    pub(crate) fn ensure_batch_cap(
        &mut self,
        dev: &B,
        bp: &DecoderBlueprint,
        m: usize,
    ) -> Result<bool> {
        if m <= self.cap_m {
            return Ok(false);
        }
        let next = m.next_power_of_two().max(self.cap_m * 2);
        let prev_lora_cap = self.lora_cap_bytes;
        let prev_mirror = self.host_quant_mirror.take();
        let prev_reallocs = self.reallocations;
        *self = Self::allocate(dev, bp, self.max_seq_len, next)?;
        self.reallocations = prev_reallocs.saturating_add(1);
        self.host_quant_mirror = prev_mirror;
        if prev_lora_cap > 0 {
            self.ensure_lora_scratch(dev, prev_lora_cap)?;
        }
        Ok(true)
    }

    pub(crate) fn ensure_lora_scratch(&mut self, dev: &B, need_bytes: usize) -> Result<bool> {
        if need_bytes == 0 || need_bytes <= self.lora_cap_bytes {
            return Ok(false);
        }
        let alloc_bytes = need_bytes.next_power_of_two().max(256);
        self.lora_scratch = Some(dev.alloc_buffer(alloc_bytes, Placement::Device)?);
        self.lora_cap_bytes = alloc_bytes;
        Ok(true)
    }

    pub(crate) fn ensure_argmax_scratch(
        &mut self,
        dev: &B,
        vocab_size: usize,
        m: usize,
    ) -> Result<()> {
        if m <= self.argmax_cap_m {
            return Ok(());
        }
        let cap = m.max(1);
        self.argmax_logits_bf16 =
            Some(dev.alloc_buffer(cap * vocab_size * 2 + 64, Placement::Device)?);
        self.argmax_partial_vals = Some(dev.alloc_buffer(cap * 256 * 4 + 64, Placement::Device)?);
        self.argmax_partial_idxs = Some(dev.alloc_buffer(cap * 256 * 4 + 64, Placement::Device)?);
        self.argmax_out_ids = Some(dev.alloc_buffer(cap * 4 + 64, Placement::Host)?);
        self.argmax_cap_m = cap;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_quant_kv_scratch(
        &mut self,
        dev: &B,
        bp: &DecoderBlueprint,
        has_fp8: bool,
        has_rotq4: bool,
        m: usize,
        active_kv_rows: usize,
        max_kv_rows: usize,
        needs_deq_buf: bool,
    ) -> Result<bool> {
        if !has_fp8 && !has_rotq4 && !needs_deq_buf {
            return Ok(false);
        }
        let need_m = m.max(self.cap_m);
        let max_q_dim = bp
            .layers
            .iter()
            .map(|l| l.token_mixer.num_heads() * l.token_mixer.head_dim())
            .max()
            .unwrap_or(bp.hidden_size);
        let max_kv_dim = bp
            .layers
            .iter()
            .map(|l| l.token_mixer.num_kv_heads() * l.token_mixer.head_dim())
            .max()
            .unwrap_or(bp.hidden_size);

        let mut changed = false;
        if (has_fp8 || has_rotq4) && need_m > self.quant_kv_cap_m {
            if has_fp8 {
                self.fp8_query_seq_idx = Some(
                    dev.alloc_zeroed_buffer(need_m.saturating_mul(4).max(64), Placement::Host)?,
                );
            }
            if has_rotq4 {
                let q_bytes = need_m.saturating_mul(max_q_dim).saturating_mul(2) + 64;
                self.rot_q = Some(dev.alloc_buffer(q_bytes, Placement::Device)?);
                self.rot_out = Some(dev.alloc_buffer(q_bytes, Placement::Device)?);
            }
            self.quant_kv_cap_m = need_m;
            changed = true;
        }
        if needs_deq_buf {
            let need_seq = active_kv_rows
                .max(1)
                .next_power_of_two()
                .max(256)
                .min(max_kv_rows.max(1));
            if need_seq > self.quant_kv_cap_seq {
                let kv_bytes = need_seq.saturating_mul(max_kv_dim).saturating_mul(2) + 64;
                self.kv_deq_k = Some(dev.alloc_buffer(kv_bytes, Placement::Device)?);
                self.kv_deq_v = Some(dev.alloc_buffer(kv_bytes, Placement::Device)?);
                self.quant_kv_cap_seq = need_seq;
                changed = true;
            }
            if self.host_quant_mirror.is_none() {
                self.host_quant_mirror = Some(HostQuantKvMirror::new(bp.layers.len()));
            }
        }
        Ok(changed)
    }
}
