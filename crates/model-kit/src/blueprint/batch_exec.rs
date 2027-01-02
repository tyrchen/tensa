//! Batched GPU and CPU decode execution (`m = B`) for
//! [`super::batch::BlueprintContinuousBatchEngine`].
//!
//! Shares all heavy weight-bandwidth projections (`embed`, `input_norm`, `q/k/v_proj`, `o_proj`,
//! `pre_ffn_norm`, Dense SwiGLU/GeGLU & Sparse MoE FFN, `final_norm`, `lm_head`) across `B`
//! concurrent sequences in a single GPU command batch while indexing each sequence's isolated
//! [`UnifiedKvCache<B>`] (`Bf16`, `Fp8E4m3`, `RotQ4`, or `Int8`).
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer, Placement};
use tensa_ops::InferPagedAttnParams;

use super::{
    BlueprintInput, BlueprintOutput, BlueprintReadout,
    cpu_exec::{forward_cpu, host_softmax_topk},
    exec::{encode_channel_and_residual_gpu, encode_moe_experts_and_residual},
    gpu_ops::BlueprintGpuOps,
    kv_exec::{
        dequantize_active_slots_to_bf16_bytes, encode_qkv_and_rope_gpu,
        finish_attn_o_proj_and_pre_ffn_gpu, layer_supports_single_batch_kv,
        quantize_row_into_mirror,
    },
    lora::BlueprintLoraOverlay,
    scratch::{BlueprintScratch, HostQuantKvMirror},
    spec::{ChannelMixerSpec, DecoderBlueprint, LayerBlueprint, MoeRouterSpec},
    weights::{BlueprintWeights, ChannelWeights},
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvDType, UnifiedKvCache},
};

/// Per-slot KV cache plus persistent compressed host mirror for fast `Int8` batching.
pub(crate) struct SlotKvState<B: Backend> {
    pub(crate) kv_cache: UnifiedKvCache<B>,
    pub(crate) host_quant_mirror: Option<HostQuantKvMirror>,
}

impl<B: Backend> fmt::Debug for SlotKvState<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlotKvState")
            .field("seq_len", &self.kv_cache.seq_len())
            .field("max_seq_len", &self.kv_cache.max_seq_len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SlotKvState<B> {
    pub(crate) fn new(kv_cache: UnifiedKvCache<B>) -> Self {
        Self {
            kv_cache,
            host_quant_mirror: None,
        }
    }

    pub(crate) fn invalidate_mirror(&mut self) {
        if let Some(ref mut mirror) = self.host_quant_mirror {
            mirror.invalidate();
        }
    }
}

/// Pre-allocated GPU scratch buffers dedicated to batched decode (`1 <= B <= max_num_seqs`).
pub(crate) struct BatchDecodeScratch<B: Backend> {
    pub(crate) max_num_seqs: usize,
    pub(crate) slot_write_slots: Vec<Vec<B::Buffer>>,
    pub(crate) slot_kv_lens: Vec<Vec<B::Buffer>>,
    pub(crate) final_norm_bf16: B::Buffer,
    pub(crate) logits_bf16: B::Buffer,
    pub(crate) logits_f32: B::Buffer,
    pub(crate) host_k_raw: Vec<u8>,
    pub(crate) host_v_raw: Vec<u8>,
    pub(crate) host_k_bf16: Vec<bf16>,
    pub(crate) host_v_bf16: Vec<bf16>,
    pub(crate) packed_deq_k: Vec<u8>,
    pub(crate) packed_deq_v: Vec<u8>,
}

impl<B: Backend> fmt::Debug for BatchDecodeScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchDecodeScratch")
            .field("max_num_seqs", &self.max_num_seqs)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BatchDecodeScratch<B> {
    pub(crate) fn allocate(dev: &B, bp: &DecoderBlueprint, max_num_seqs: usize) -> Result<Self> {
        let b_cap = max_num_seqs.max(1);
        let num_layers = bp.layers.len();
        let d = bp.hidden_size;
        let v = bp.vocab_size;

        let mut slot_write_slots = Vec::with_capacity(b_cap);
        let mut slot_kv_lens = Vec::with_capacity(b_cap);
        for _ in 0..b_cap {
            let mut ws = Vec::with_capacity(num_layers);
            let mut kl = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                ws.push(dev.alloc_zeroed_buffer(64, Placement::Host)?);
                kl.push(dev.alloc_zeroed_buffer(64, Placement::Host)?);
            }
            slot_write_slots.push(ws);
            slot_kv_lens.push(kl);
        }

        Ok(Self {
            max_num_seqs: b_cap,
            slot_write_slots,
            slot_kv_lens,
            final_norm_bf16: dev.alloc_buffer(
                b_cap.saturating_mul(d).saturating_mul(2) + 64,
                Placement::Device,
            )?,
            logits_bf16: dev.alloc_buffer(
                b_cap.saturating_mul(v).saturating_mul(2) + 64,
                Placement::Device,
            )?,
            logits_f32: dev.alloc_buffer(
                b_cap.saturating_mul(v).saturating_mul(4) + 64,
                Placement::Host,
            )?,
            host_k_raw: Vec::new(),
            host_v_raw: Vec::new(),
            host_k_bf16: Vec::new(),
            host_v_bf16: Vec::new(),
            packed_deq_k: Vec::new(),
            packed_deq_v: Vec::new(),
        })
    }
}

/// Executes one batched decode step across `B = tokens.len()` concurrent sequences on GPU,
/// returning `[B, vocab_size]` row-major FP32 logits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batched_decode_gpu<B: Backend>(
    dev: &B,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    lora: Option<&BlueprintLoraOverlay<B>>,
    scratch: &mut BlueprintScratch<B>,
    bscratch: &mut BatchDecodeScratch<B>,
    slot_kvs: &mut [&mut SlotKvState<B>],
    tokens: &[u32],
    positions: &[usize],
    rope_offsets: &[i32],
) -> Result<Vec<Vec<f32>>> {
    let b = tokens.len();
    if b == 0 {
        return Ok(Vec::new());
    }
    if b > bscratch.max_num_seqs
        || slot_kvs.len() != b
        || positions.len() != b
        || rope_offsets.len() != b
    {
        return Err(ModelKitError::InvalidInput(format!(
            "batched decode shape mismatch: b={b}, max={}, slots={}, pos={}, offsets={}",
            bscratch.max_num_seqs,
            slot_kvs.len(),
            positions.len(),
            rope_offsets.len()
        )));
    }

    let first_kv = &slot_kvs[0].kv_cache;
    let has_fp8 = first_kv.has_dtype(KvDType::Fp8E4m3);
    let has_rotq4 = first_kv.has_dtype(KvDType::RotQ4);
    let total_active_rows: usize = positions
        .iter()
        .zip(slot_kvs.iter())
        .map(|(&p, s)| (p + 1).min(s.kv_cache.max_seq_len()))
        .sum();
    let max_total_rows = first_kv.max_seq_len().saturating_mul(b);
    let needs_deq_buf = first_kv
        .layer_dtypes()
        .iter()
        .enumerate()
        .any(|(l_idx, &dt)| {
            !layer_supports_single_batch_kv(ops, dt, false)
                || (dt == KvDType::RotQ4 && bp.layers[l_idx].token_mixer.window_size().is_some())
        });

    let _ = scratch.ensure_batch_cap(dev, bp, b)?;
    let _ = scratch.ensure_quant_kv_scratch(
        dev,
        bp,
        has_fp8,
        has_rotq4,
        b,
        total_active_rows,
        max_total_rows,
        needs_deq_buf,
    )?;
    if let Some(lo) = lora
        && !lo.is_empty()
    {
        let need = tensa_ops::RuntimeLoraOverlay::<B>::scratch_bytes_fused(b, lo.max_rank());
        let _ = scratch.ensure_lora_scratch(dev, need)?;
    }

    // Upload per-slot tokens, 1D RoPE coordinates, and per-layer slot/len metadata.
    dev.write_device_slice(&mut scratch.token_ids, tokens)?;
    let mut pos3 = Vec::with_capacity(b * 3);
    for s in 0..b {
        let p = (positions[s] as i64 + i64::from(rope_offsets[s])).max(0);
        pos3.push(i32::try_from(p).unwrap_or(i32::MAX));
        pos3.push(0);
        pos3.push(0);
    }
    dev.write_device_slice(&mut scratch.rope_pos3, &pos3)?;

    for l_idx in 0..bp.layers.len() {
        for s in 0..b {
            let cap = slot_kvs[s].kv_cache.layer_capacity(l_idx)?;
            let phys = slot_kvs[s].kv_cache.slot_for_pos(l_idx, positions[s])?;
            let kv_len = (positions[s] + 1).min(cap);
            dev.write_device_slice(
                &mut bscratch.slot_write_slots[s][l_idx],
                &[u32::try_from(phys).unwrap_or(0)],
            )?;
            dev.write_device_slice(
                &mut bscratch.slot_kv_lens[s][l_idx],
                &[u32::try_from(kv_len).unwrap_or(0)],
            )?;
        }
    }

    let d = bp.hidden_size;
    let v = bp.vocab_size;
    let h_bytes = b.saturating_mul(d).saturating_mul(2);

    let mut batch = dev.begin(BatchOptions::default())?;
    ops.encode_embed(&mut batch, bp, weights, scratch, b)?;

    for (l_idx, (layer_bp, lw)) in bp.layers.iter().zip(&weights.layers).enumerate() {
        let layer_lora = lora.and_then(|lo| lo.layer(l_idx));
        let eps = layer_bp.norm.eps();
        ops.dense.rmsnorm_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            lw.input_norm.view(),
            scratch.norm_buf.slice(0, h_bytes)?,
            b,
            d,
            eps,
        )?;
        encode_qkv_and_rope_gpu(
            &mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, b, None,
        )?;
        batch.barrier()?;

        let kv_dtype = slot_kvs[0].kv_cache.layer_dtype(l_idx)?;
        let layer_single_batch = layer_supports_single_batch_kv(ops, kv_dtype, false);
        if layer_single_batch {
            encode_batched_layer_kv_and_attn_gpu(
                &mut batch, ops, layer_bp, scratch, bscratch, slot_kvs, l_idx, positions, kv_dtype,
            )?;
        } else {
            host_assisted_batched_layer_kv_and_attn_gpu(
                dev, &mut batch, ops, layer_bp, scratch, bscratch, slot_kvs, l_idx, positions,
                kv_dtype,
            )?;
        }

        finish_attn_o_proj_and_pre_ffn_gpu(
            &mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, b,
        )?;

        if let (
            ChannelMixerSpec::SparseMoe {
                num_experts,
                top_k,
                expert_intermediate_size,
                shared_expert_intermediate_size,
                router: MoeRouterSpec::Softmax { norm_topk_prob },
            },
            ChannelWeights::SparseMoe(moe_w),
        ) = (&layer_bp.channel_mixer, &lw.channel)
            && ops.moe_router_softmax.is_none()
        {
            let e = *num_experts;
            let k = *top_k;
            let r_bf16 = scratch
                .moe_router_bf16
                .as_ref()
                .ok_or_else(|| ModelKitError::InvalidConfig("MoE router missing".into()))?;
            ops.dense.linear_bf16(
                &mut batch,
                scratch.norm_buf.slice(0, h_bytes)?,
                moe_w.router_gate.view(),
                None,
                r_bf16.slice(0, b * e * 2)?,
                b,
                d,
                e,
                true,
            )?;
            batch.commit_and_wait()?;
            let mut raw = vec![0_u8; b * e * 2];
            dev.read_device_bytes_at(r_bf16, 0, &mut raw)?;
            let logits: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect();
            let (idxs, ws) = host_softmax_topk(&logits, b, e, k, *norm_topk_prob);
            if let (Some(idx_buf), Some(w_buf)) =
                (scratch.moe_topk_idx.as_mut(), scratch.moe_topk_w.as_mut())
            {
                dev.write_device_slice(idx_buf, &idxs)?;
                dev.write_device_slice(w_buf, &ws)?;
            }
            batch = dev.begin(BatchOptions::default())?;
            encode_moe_experts_and_residual(
                &mut batch,
                ops,
                bp,
                layer_bp,
                lw,
                moe_w,
                scratch,
                b,
                e,
                k,
                *expert_intermediate_size,
                *shared_expert_intermediate_size,
            )?;
        } else {
            encode_channel_and_residual_gpu(
                &mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, b,
            )?;
        }
    }

    // Batched final RMSNorm + lm_head GEMM across all `B` active sequences.
    ops.dense.rmsnorm_bf16(
        &mut batch,
        scratch.h.slice(0, h_bytes)?,
        weights.final_norm.view(),
        bscratch.final_norm_bf16.slice(0, h_bytes)?,
        b,
        d,
        bp.final_norm.eps(),
    )?;
    let logits_bytes_bf16 = b.saturating_mul(v).saturating_mul(2);
    let logits_bytes_f32 = b.saturating_mul(v).saturating_mul(4);
    ops.encode_lm_head(
        &mut batch,
        bp,
        weights,
        bscratch.final_norm_bf16.slice(0, h_bytes)?,
        bscratch.logits_bf16.slice(0, logits_bytes_bf16)?,
        b,
    )?;
    ops.dense.bf16_to_f32(
        &mut batch,
        bscratch.logits_bf16.slice(0, logits_bytes_bf16)?,
        bscratch.logits_f32.slice(0, logits_bytes_f32)?,
        b.saturating_mul(v),
    )?;
    batch.commit_and_wait()?;

    let mut raw = vec![0_u8; logits_bytes_f32];
    dev.read_device_bytes_at(&bscratch.logits_f32, 0, &mut raw)?;
    let flat: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    Ok(flat.chunks_exact(v).map(|row| row.to_vec()).collect())
}

#[allow(clippy::too_many_arguments)]
fn encode_batched_layer_kv_and_attn_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    layer_bp: &LayerBlueprint,
    scratch: &BlueprintScratch<B>,
    bscratch: &BatchDecodeScratch<B>,
    slot_kvs: &[&mut SlotKvState<B>],
    l_idx: usize,
    positions: &[usize],
    kv_dtype: KvDType,
) -> Result<()> {
    let b = slot_kvs.len();
    let n_heads = layer_bp.token_mixer.num_heads();
    let n_kv = layer_bp.token_mixer.num_kv_heads();
    let hd = layer_bp.token_mixer.head_dim();
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let q_row_bytes = q_dim.saturating_mul(2);
    let kv_row_bytes = kv_dim.saturating_mul(2);
    let scale = layer_bp.token_mixer.attn_scale();
    let n_heads_u32 = u32::try_from(n_heads).unwrap_or(1);

    match kv_dtype {
        KvDType::Bf16 => {
            let count = u32::try_from(kv_dim).unwrap_or(0);
            for s in 0..b {
                let kv_cache = &slot_kvs[s].kv_cache;
                let phys = kv_cache.slot_for_pos(l_idx, positions[s])?;
                let k_pool = kv_cache.layer_k(l_idx)?;
                let v_pool = kv_cache.layer_v(l_idx)?;
                ops.infer.copy(
                    batch,
                    scratch.k.slice(s * kv_row_bytes, kv_row_bytes)?,
                    k_pool.slice(phys * kv_row_bytes, kv_row_bytes)?,
                    count,
                )?;
                ops.infer.copy(
                    batch,
                    scratch.v.slice(s * kv_row_bytes, kv_row_bytes)?,
                    v_pool.slice(phys * kv_row_bytes, kv_row_bytes)?,
                    count,
                )?;
            }
            batch.barrier()?;
            let static_slots = match &scratch.static_sliding_slots[l_idx] {
                Some(buf) => buf.view(),
                None => scratch.static_full_slots.view(),
            };
            for s in 0..b {
                let kv_cache = &slot_kvs[s].kv_cache;
                let k_pool = kv_cache.layer_k(l_idx)?;
                let v_pool = kv_cache.layer_v(l_idx)?;
                ops.infer.paged_gqa_attn(
                    batch,
                    scratch.q.slice(s * q_row_bytes, q_row_bytes)?,
                    k_pool.view(),
                    v_pool.view(),
                    B::reborrow(static_slots),
                    bscratch.slot_kv_lens[s][l_idx].slice(0, 4)?,
                    scratch.attn_out.slice(s * q_row_bytes, q_row_bytes)?,
                    InferPagedAttnParams {
                        m: 1,
                        n_heads: n_heads_u32,
                        n_kv: u32::try_from(n_kv).unwrap_or(1),
                        head_dim: u32::try_from(hd).unwrap_or(64),
                        max_seq_stride: 0,
                        scale,
                    },
                )?;
            }
            Ok(())
        }
        KvDType::Fp8E4m3 => {
            let paged_ops = ops.paged_infer.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig(
                    "SharedPagedInferOps unavailable for batched Fp8E4m3".into(),
                )
            })?;
            let seq_idx_buf = scratch.fp8_query_seq_idx.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig("fp8_query_seq_idx scratch missing".into())
            })?;
            for s in 0..b {
                slot_kvs[s].kv_cache.encode_append_quant_kv(
                    batch,
                    paged_ops,
                    l_idx,
                    scratch.k.slice(s * kv_row_bytes, kv_row_bytes)?,
                    scratch.v.slice(s * kv_row_bytes, kv_row_bytes)?,
                    bscratch.slot_write_slots[s][l_idx].slice(0, 4)?,
                    1,
                )?;
            }
            batch.barrier()?;
            let (block_table_view, max_blocks) = match &scratch.static_sliding_slots[l_idx] {
                Some(buf) => (buf.view(), slot_kvs[0].kv_cache.layer_capacity(l_idx)?),
                None => (
                    scratch.static_full_slots.view(),
                    slot_kvs[0].kv_cache.max_seq_len(),
                ),
            };
            let max_blocks_u32 = u32::try_from(max_blocks).unwrap_or(1);
            for s in 0..b {
                slot_kvs[s].kv_cache.encode_attend_fp8_paged(
                    batch,
                    paged_ops,
                    l_idx,
                    scratch.q.slice(s * q_row_bytes, q_row_bytes)?,
                    B::reborrow(block_table_view),
                    seq_idx_buf.slice(0, 4)?,
                    bscratch.slot_kv_lens[s][l_idx].slice(0, 4)?,
                    scratch.attn_out.slice(s * q_row_bytes, q_row_bytes)?,
                    1,
                    n_heads_u32,
                    max_blocks_u32,
                    scale,
                )?;
            }
            Ok(())
        }
        KvDType::RotQ4 => {
            let kv_rot = ops.kv_rot.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig("SharedKvRotOps unavailable for batched RotQ4".into())
            })?;
            let nope_attn = ops.nope_attn.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig(
                    "SharedNopeAttnOps unavailable for batched RotQ4".into(),
                )
            })?;
            if layer_bp.token_mixer.window_size().is_none() {
                let rot_q = scratch
                    .rot_q
                    .as_ref()
                    .ok_or_else(|| ModelKitError::InvalidConfig("rot_q scratch missing".into()))?;
                let rot_out = scratch.rot_out.as_ref().ok_or_else(|| {
                    ModelKitError::InvalidConfig("rot_out scratch missing".into())
                })?;
                for s in 0..b {
                    let pos_u32 = u32::try_from(positions[s]).unwrap_or(0);
                    slot_kvs[s].kv_cache.encode_rotq4_append_and_attend(
                        batch,
                        kv_rot,
                        nope_attn,
                        l_idx,
                        scratch.q.slice(s * q_row_bytes, q_row_bytes)?,
                        scratch.k.slice(s * kv_row_bytes, kv_row_bytes)?,
                        scratch.v.slice(s * kv_row_bytes, kv_row_bytes)?,
                        rot_q.slice(s * q_row_bytes, q_row_bytes)?,
                        rot_out.slice(s * q_row_bytes, q_row_bytes)?,
                        scratch.attn_out.slice(s * q_row_bytes, q_row_bytes)?,
                        pos_u32,
                        1,
                        n_heads_u32,
                        scale,
                    )?;
                }
                Ok(())
            } else {
                let deq_k = scratch.kv_deq_k.as_ref().ok_or_else(|| {
                    ModelKitError::InvalidConfig("kv_deq_k scratch missing".into())
                })?;
                let deq_v = scratch.kv_deq_v.as_ref().ok_or_else(|| {
                    ModelKitError::InvalidConfig("kv_deq_v scratch missing".into())
                })?;
                let static_slots = match &scratch.static_sliding_slots[l_idx] {
                    Some(buf) => buf.view(),
                    None => scratch.static_full_slots.view(),
                };
                let mut deq_row_off = 0_usize;
                for s in 0..b {
                    let pos_u32 = u32::try_from(positions[s]).unwrap_or(0);
                    let cap = slot_kvs[s].kv_cache.layer_capacity(l_idx)?;
                    let active_rows = (positions[s] + 1).min(cap);
                    let deq_off_bytes = deq_row_off.saturating_mul(kv_row_bytes);
                    let deq_bytes = active_rows.saturating_mul(kv_row_bytes);
                    slot_kvs[s].kv_cache.encode_rotq4_append(
                        batch,
                        kv_rot,
                        l_idx,
                        scratch.k.slice(s * kv_row_bytes, kv_row_bytes)?,
                        scratch.v.slice(s * kv_row_bytes, kv_row_bytes)?,
                        pos_u32,
                        1,
                    )?;
                    batch.barrier()?;
                    slot_kvs[s].kv_cache.encode_rotq4_dequant_rows(
                        batch,
                        kv_rot,
                        l_idx,
                        u32::try_from(active_rows.saturating_mul(n_kv)).unwrap_or(1),
                        deq_k.slice(deq_off_bytes, deq_bytes)?,
                        deq_v.slice(deq_off_bytes, deq_bytes)?,
                        true,
                    )?;
                    batch.barrier()?;
                    ops.infer.paged_gqa_attn(
                        batch,
                        scratch.q.slice(s * q_row_bytes, q_row_bytes)?,
                        deq_k.slice(deq_off_bytes, deq_bytes)?,
                        deq_v.slice(deq_off_bytes, deq_bytes)?,
                        B::reborrow(static_slots),
                        bscratch.slot_kv_lens[s][l_idx].slice(0, 4)?,
                        scratch.attn_out.slice(s * q_row_bytes, q_row_bytes)?,
                        InferPagedAttnParams {
                            m: 1,
                            n_heads: n_heads_u32,
                            n_kv: u32::try_from(n_kv).unwrap_or(1),
                            head_dim: u32::try_from(hd).unwrap_or(64),
                            max_seq_stride: 0,
                            scale,
                        },
                    )?;
                    deq_row_off = deq_row_off.saturating_add(active_rows);
                }
                Ok(())
            }
        }
        other => Err(ModelKitError::InvalidConfig(format!(
            "batched single-batch KV does not support dtype {other:?}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn host_assisted_batched_layer_kv_and_attn_gpu<B: Backend>(
    dev: &B,
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    layer_bp: &LayerBlueprint,
    scratch: &mut BlueprintScratch<B>,
    bscratch: &mut BatchDecodeScratch<B>,
    slot_kvs: &mut [&mut SlotKvState<B>],
    l_idx: usize,
    positions: &[usize],
    kv_dtype: KvDType,
) -> Result<()> {
    let b = slot_kvs.len();
    let n_heads = layer_bp.token_mixer.num_heads();
    let n_kv = layer_bp.token_mixer.num_kv_heads();
    let hd = layer_bp.token_mixer.head_dim();
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let q_row_bytes = q_dim.saturating_mul(2);
    let kv_row_bytes = kv_dim.saturating_mul(2);
    let total_kv_bytes = b.saturating_mul(kv_row_bytes);

    let prev = std::mem::replace(batch, dev.begin(BatchOptions::default())?);
    prev.commit_and_wait()?;

    bscratch.host_k_raw.resize(total_kv_bytes, 0);
    bscratch.host_v_raw.resize(total_kv_bytes, 0);
    dev.read_device_bytes_at(&scratch.k, 0, &mut bscratch.host_k_raw)?;
    dev.read_device_bytes_at(&scratch.v, 0, &mut bscratch.host_v_raw)?;
    bscratch.host_k_bf16.clear();
    bscratch.host_k_bf16.extend(
        bscratch
            .host_k_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c)),
    );
    bscratch.host_v_bf16.clear();
    bscratch.host_v_bf16.extend(
        bscratch
            .host_v_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c)),
    );

    let mut slot_slices: Vec<(usize, usize)> = Vec::with_capacity(b);
    let mut total_deq_bytes = 0_usize;
    for s in 0..b {
        let cap = slot_kvs[s].kv_cache.layer_capacity(l_idx)?;
        let active_slots = (positions[s] + 1).min(cap);
        let bytes = active_slots.saturating_mul(kv_row_bytes);
        slot_slices.push((total_deq_bytes, bytes));
        total_deq_bytes = total_deq_bytes.saturating_add(bytes);
    }
    bscratch.packed_deq_k.resize(total_deq_bytes, 0);
    bscratch.packed_deq_v.resize(total_deq_bytes, 0);

    for s in 0..b {
        let slot_state = &mut slot_kvs[s];
        let num_layers = slot_state.kv_cache.config().num_layers();
        let row_bytes = slot_state.kv_cache.layer_row_bytes(l_idx)?;
        let scale_row_bytes = slot_state.kv_cache.layer_scale_row_bytes(l_idx)?;
        let cap = slot_state.kv_cache.layer_capacity(l_idx)?;
        let prev_active = positions[s].min(cap);
        let active_slots = (positions[s] + 1).min(cap);
        let cache_rev = slot_state.kv_cache.revision();
        let mirror = slot_state
            .host_quant_mirror
            .get_or_insert_with(|| HostQuantKvMirror::new(num_layers));
        if mirror.layers.len() != num_layers {
            *mirror = HostQuantKvMirror::new(num_layers);
        }
        if mirror.synced_revision != cache_rev {
            mirror.invalidate();
            mirror.synced_revision = cache_rev;
        }
        let lm = mirror.layers.get_mut(l_idx).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("mirror layer {l_idx} out of range"))
        })?;
        if prev_active > 0 && lm.valid_slots < prev_active {
            slot_state.kv_cache.read_layer_bulk_raw(
                dev,
                l_idx,
                prev_active,
                &mut lm.k_payload,
                &mut lm.v_payload,
                &mut lm.k_scales,
                &mut lm.v_scales,
            )?;
            lm.valid_slots = prev_active;
        }
        let need_p = active_slots.saturating_mul(row_bytes);
        let need_s = active_slots.saturating_mul(scale_row_bytes);
        if lm.k_payload.len() < need_p {
            lm.k_payload.resize(need_p, 0);
            lm.v_payload.resize(need_p, 0);
        }
        if lm.k_scales.len() < need_s {
            lm.k_scales.resize(need_s, 0);
            lm.v_scales.resize(need_s, 0);
        }
        let phys = slot_state.kv_cache.slot_for_pos(l_idx, positions[s])?;
        let p_off = phys * row_bytes;
        let s_off = phys * scale_row_bytes;
        let row_base = s * kv_dim;
        quantize_row_into_mirror(
            kv_dtype,
            &bscratch.host_k_bf16[row_base..row_base + kv_dim],
            &bscratch.host_v_bf16[row_base..row_base + kv_dim],
            n_kv,
            hd,
            &mut lm.k_payload[p_off..p_off + row_bytes],
            &mut lm.v_payload[p_off..p_off + row_bytes],
            &mut lm.k_scales[s_off..s_off + scale_row_bytes],
            &mut lm.v_scales[s_off..s_off + scale_row_bytes],
        )?;
        lm.valid_slots = lm.valid_slots.max(active_slots);
        slot_state.kv_cache.write_layer_bulk_raw(
            dev,
            l_idx,
            phys,
            &lm.k_payload[p_off..p_off + row_bytes],
            &lm.v_payload[p_off..p_off + row_bytes],
            &lm.k_scales[s_off..s_off + scale_row_bytes],
            &lm.v_scales[s_off..s_off + scale_row_bytes],
        )?;
        let (deq_off, deq_len) = slot_slices[s];
        dequantize_active_slots_to_bf16_bytes(
            kv_dtype,
            active_slots,
            n_kv,
            hd,
            row_bytes,
            scale_row_bytes,
            &lm.k_payload,
            &lm.v_payload,
            &lm.k_scales,
            &lm.v_scales,
            &mut bscratch.packed_deq_k[deq_off..deq_off + deq_len],
            &mut bscratch.packed_deq_v[deq_off..deq_off + deq_len],
        )?;
    }

    let deq_k_buf = scratch
        .kv_deq_k
        .as_mut()
        .ok_or_else(|| ModelKitError::InvalidConfig("kv_deq_k scratch missing".into()))?;
    let deq_v_buf = scratch
        .kv_deq_v
        .as_mut()
        .ok_or_else(|| ModelKitError::InvalidConfig("kv_deq_v scratch missing".into()))?;
    if total_deq_bytes > 0 {
        dev.write_device_bytes_at(deq_k_buf, 0, &bscratch.packed_deq_k[..total_deq_bytes])?;
        dev.write_device_bytes_at(deq_v_buf, 0, &bscratch.packed_deq_v[..total_deq_bytes])?;
    }

    let static_slots = match &scratch.static_sliding_slots[l_idx] {
        Some(buf) => buf.view(),
        None => scratch.static_full_slots.view(),
    };
    for s in 0..b {
        let (deq_off, deq_len) = slot_slices[s];
        ops.infer.paged_gqa_attn(
            batch,
            scratch.q.slice(s * q_row_bytes, q_row_bytes)?,
            deq_k_buf.slice(deq_off, deq_len)?,
            deq_v_buf.slice(deq_off, deq_len)?,
            B::reborrow(static_slots),
            bscratch.slot_kv_lens[s][l_idx].slice(0, 4)?,
            scratch.attn_out.slice(s * q_row_bytes, q_row_bytes)?,
            InferPagedAttnParams {
                m: 1,
                n_heads: u32::try_from(n_heads).unwrap_or(1),
                n_kv: u32::try_from(n_kv).unwrap_or(1),
                head_dim: u32::try_from(hd).unwrap_or(64),
                max_seq_stride: 0,
                scale: layer_bp.token_mixer.attn_scale(),
            },
        )?;
    }
    Ok(())
}

/// Deterministic CPU reference path for batched decode across `B` active slots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_batched_decode_cpu<B: Backend>(
    dev: &B,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    lora: Option<&BlueprintLoraOverlay<B>>,
    slot_kvs: &mut [&mut SlotKvState<B>],
    tokens: &[u32],
    positions: &[usize],
    rope_offsets: &[i32],
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(tokens.len());
    for s in 0..tokens.len() {
        let BlueprintOutput::Floats(logits) = forward_cpu(
            dev,
            bp,
            weights,
            lora,
            &mut slot_kvs[s].kv_cache,
            BlueprintInput::Tokens(&tokens[s..s + 1]),
            positions[s],
            rope_offsets[s],
            None,
            BlueprintReadout::LastLogits,
            false,
        )?
        else {
            return Err(ModelKitError::InvalidConfig(
                "unexpected CPU batched decode readout".into(),
            ));
        };
        out.push(logits);
    }
    Ok(out)
}
