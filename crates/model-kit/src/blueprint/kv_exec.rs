//! GPU quantized KV-cache append and attention dispatch (`Fp8E4m3`, `RotQ4`, `Int8`) for
//! [`super::BlueprintDecoderModel`], keeping [`super::exec`] concise and zero-overhead on the
//! lossless `Bf16` fast path.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer};
use tensa_ops::{InferPagedAttnParams, MRoPeSectionSpec};

use super::{
    gpu_ops::BlueprintGpuOps,
    lora::LayerLoraOverlay,
    scratch::BlueprintScratch,
    spec::{DecoderBlueprint, LayerBlueprint, PosEncodingSpec},
    weights::BlueprintLayerWeights,
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvDType, UnifiedKvCache},
    transformer::NormPlacement,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qkv_and_rope_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    lw: &BlueprintLayerWeights<B>,
    layer_lora: Option<&LayerLoraOverlay<B>>,
    scratch: &BlueprintScratch<B>,
    m: usize,
    mrope_spec: Option<MRoPeSectionSpec>,
) -> Result<()> {
    let lora_sv = scratch.lora_scratch.as_ref().map(DeviceBuffer::view);
    let q_lora = layer_lora.and_then(|l| l.q_proj.as_ref());
    let k_lora = layer_lora.and_then(|l| l.k_proj.as_ref());
    let v_lora = layer_lora.and_then(|l| l.v_proj.as_ref());
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);
    let eps = layer_bp.norm.eps();
    let n_heads = layer_bp.token_mixer.num_heads();
    let n_kv = layer_bp.token_mixer.num_kv_heads();
    let hd = layer_bp.token_mixer.head_dim();
    let q_bytes = m.saturating_mul(n_heads * hd).saturating_mul(2);
    let kv_bytes = m.saturating_mul(n_kv * hd).saturating_mul(2);

    ops.linear_proj(
        batch,
        &lw.attn.q_proj,
        scratch.norm_buf.slice(0, h_bytes)?,
        scratch.q.slice(0, q_bytes)?,
        scratch.ones.view(),
        m,
        q_lora,
        lora_sv.map(B::reborrow),
    )?;
    ops.linear_proj(
        batch,
        &lw.attn.k_proj,
        scratch.norm_buf.slice(0, h_bytes)?,
        scratch.k.slice(0, kv_bytes)?,
        scratch.ones.view(),
        m,
        k_lora,
        lora_sv.map(B::reborrow),
    )?;
    ops.linear_proj(
        batch,
        &lw.attn.v_proj,
        scratch.norm_buf.slice(0, h_bytes)?,
        scratch.v.slice(0, kv_bytes)?,
        scratch.ones.view(),
        m,
        v_lora,
        lora_sv,
    )?;
    if let (Some(qn), Some(kn)) = (&lw.attn.q_norm, &lw.attn.k_norm) {
        ops.dense.rmsnorm_bf16(
            batch,
            scratch.q.slice(0, q_bytes)?,
            qn.view(),
            scratch.q.slice(0, q_bytes)?,
            m * n_heads,
            hd,
            eps,
        )?;
        ops.dense.rmsnorm_bf16(
            batch,
            scratch.k.slice(0, kv_bytes)?,
            kn.view(),
            scratch.k.slice(0, kv_bytes)?,
            m * n_kv,
            hd,
            eps,
        )?;
    }
    let pos3_v = scratch.rope_pos3.slice(0, m * 12)?;
    if let Some(spec) = mrope_spec {
        let mrope_ops = ops.mrope.as_ref().ok_or_else(|| {
            ModelKitError::InvalidConfig("SharedMRoPeOps unavailable for 3D mRoPE".to_owned())
        })?;
        mrope_ops.encode_mrope_bf16(
            batch,
            scratch.q.slice(0, q_bytes)?,
            pos3_v,
            scratch.q.slice(0, q_bytes)?,
            m,
            n_heads,
            hd,
            spec,
        )?;
        mrope_ops.encode_mrope_bf16(
            batch,
            scratch.k.slice(0, kv_bytes)?,
            pos3_v,
            scratch.k.slice(0, kv_bytes)?,
            m,
            n_kv,
            hd,
            spec,
        )?;
    } else {
        let PosEncodingSpec::Rope {
            theta, interleaved, ..
        } = layer_bp.pos_encoding;
        let rot_pairs = u32::try_from(layer_bp.pos_encoding.rotary_pairs(hd)).unwrap_or(1);
        ops.diffusion.rope_nd_bf16(
            batch,
            scratch.q.slice(0, q_bytes)?,
            pos3_v,
            scratch.q.slice(0, q_bytes)?,
            m,
            n_heads,
            hd,
            [rot_pairs, 0, 0],
            interleaved,
            theta,
        )?;
        ops.diffusion.rope_nd_bf16(
            batch,
            scratch.k.slice(0, kv_bytes)?,
            pos3_v,
            scratch.k.slice(0, kv_bytes)?,
            m,
            n_kv,
            hd,
            [rot_pairs, 0, 0],
            interleaved,
            theta,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_attn_o_proj_and_pre_ffn_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    lw: &BlueprintLayerWeights<B>,
    layer_lora: Option<&LayerLoraOverlay<B>>,
    scratch: &BlueprintScratch<B>,
    m: usize,
) -> Result<()> {
    let lora_sv = scratch.lora_scratch.as_ref().map(DeviceBuffer::view);
    let o_lora = layer_lora.and_then(|l| l.o_proj.as_ref());
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);
    let h_elems = m.saturating_mul(d);
    let eps = layer_bp.norm.eps();
    let q_dim = layer_bp.token_mixer.num_heads() * layer_bp.token_mixer.head_dim();
    let q_bytes = m.saturating_mul(q_dim).saturating_mul(2);

    ops.linear_proj(
        batch,
        &lw.attn.o_proj,
        scratch.attn_out.slice(0, q_bytes)?,
        scratch.proj_out.slice(0, h_bytes)?,
        scratch.ones.view(),
        m,
        o_lora,
        lora_sv,
    )?;
    if layer_bp.norm_placement == NormPlacement::PreAndPostNorm
        && let Some(ref pan) = lw.post_attn_norm
    {
        ops.dense.rmsnorm_bf16(
            batch,
            scratch.proj_out.slice(0, h_bytes)?,
            pan.view(),
            scratch.proj_out.slice(0, h_bytes)?,
            m,
            d,
            eps,
        )?;
    }
    ops.dense.add_scaled_bf16(
        batch,
        scratch.h.slice(0, h_bytes)?,
        scratch.proj_out.slice(0, h_bytes)?,
        scratch.h.slice(0, h_bytes)?,
        1.0,
        h_elems,
    )?;
    ops.dense.rmsnorm_bf16(
        batch,
        scratch.h.slice(0, h_bytes)?,
        lw.pre_ffn_norm.view(),
        scratch.norm_buf.slice(0, h_bytes)?,
        m,
        d,
        eps,
    )?;
    Ok(())
}

/// Returns `true` when `kv_cache` can execute entirely inside a single zero-sync GPU command
/// batch (no host roundtrip per layer).
pub(crate) fn supports_single_batch_quant_kv<B: Backend>(
    ops: &BlueprintGpuOps<B>,
    kv_cache: &UnifiedKvCache<B>,
    bidirectional: bool,
) -> bool {
    match kv_cache.config().dtype {
        KvDType::Bf16 => true,
        KvDType::Fp8E4m3 => !bidirectional && ops.paged_infer.is_some(),
        KvDType::RotQ4 => !bidirectional && ops.kv_rot.is_some() && ops.nope_attn.is_some(),
        KvDType::Int8 | KvDType::F16 | KvDType::F32 => false,
    }
}

/// Encodes quantized KV append + attention inside an active single GPU command batch for
/// `KvDType::Fp8E4m3` and `KvDType::RotQ4`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_quant_kv_and_attn_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    layer_bp: &LayerBlueprint,
    kv_cache: &UnifiedKvCache<B>,
    scratch: &BlueprintScratch<B>,
    l_idx: usize,
    m: usize,
    start_pos: usize,
) -> Result<()> {
    let n_heads = layer_bp.token_mixer.num_heads();
    let n_kv = layer_bp.token_mixer.num_kv_heads();
    let hd = layer_bp.token_mixer.head_dim();
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let q_bytes = m.saturating_mul(q_dim).saturating_mul(2);
    let kv_bytes = m.saturating_mul(kv_dim).saturating_mul(2);
    let scale = layer_bp.token_mixer.attn_scale();
    let m_u32 = u32::try_from(m)
        .map_err(|_| ModelKitError::InvalidInput("batch m exceeds u32::MAX".to_owned()))?;
    let n_heads_u32 = u32::try_from(n_heads)
        .map_err(|_| ModelKitError::InvalidInput("n_heads exceeds u32::MAX".to_owned()))?;

    match kv_cache.config().dtype {
        KvDType::Fp8E4m3 => {
            let paged_ops = ops.paged_infer.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig(
                    "SharedPagedInferOps unavailable for KvDType::Fp8E4m3".to_owned(),
                )
            })?;
            let seq_idx_buf = scratch.fp8_query_seq_idx.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig("fp8_query_seq_idx scratch missing".to_owned())
            })?;
            kv_cache.encode_append_quant_kv(
                batch,
                paged_ops,
                l_idx,
                scratch.k.slice(0, kv_bytes)?,
                scratch.v.slice(0, kv_bytes)?,
                scratch.layer_write_slots[l_idx].slice(0, m * 4)?,
                m_u32,
            )?;
            batch.barrier()?;
            let (block_table_view, max_blocks) = match &scratch.static_sliding_slots[l_idx] {
                Some(buf) => (buf.view(), kv_cache.layer_capacity(l_idx)?),
                None => (scratch.static_full_slots.view(), kv_cache.max_seq_len()),
            };
            let max_blocks_u32 = u32::try_from(max_blocks).map_err(|_| {
                ModelKitError::InvalidInput("max_blocks exceeds u32::MAX".to_owned())
            })?;
            kv_cache.encode_attend_fp8_paged(
                batch,
                paged_ops,
                l_idx,
                scratch.q.slice(0, q_bytes)?,
                block_table_view,
                seq_idx_buf.slice(0, m * 4)?,
                scratch.layer_kv_lens[l_idx].slice(0, m * 4)?,
                scratch.attn_out.slice(0, q_bytes)?,
                m_u32,
                n_heads_u32,
                max_blocks_u32,
                scale,
            )?;
            Ok(())
        }
        KvDType::RotQ4 => {
            let kv_rot = ops.kv_rot.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig(
                    "SharedKvRotOps unavailable for KvDType::RotQ4".to_owned(),
                )
            })?;
            let nope_attn = ops.nope_attn.as_ref().ok_or_else(|| {
                ModelKitError::InvalidConfig(
                    "SharedNopeAttnOps unavailable for KvDType::RotQ4".to_owned(),
                )
            })?;
            let start_u32 = u32::try_from(start_pos).map_err(|_| {
                ModelKitError::InvalidInput("start_pos exceeds u32::MAX".to_owned())
            })?;
            if layer_bp.token_mixer.window_size().is_none() {
                let rot_q = scratch
                    .rot_q
                    .as_ref()
                    .ok_or_else(|| ModelKitError::InvalidConfig("rot_q scratch missing".into()))?;
                let rot_out = scratch.rot_out.as_ref().ok_or_else(|| {
                    ModelKitError::InvalidConfig("rot_out scratch missing".into())
                })?;
                kv_cache.encode_rotq4_append_and_attend(
                    batch,
                    kv_rot,
                    nope_attn,
                    l_idx,
                    scratch.q.slice(0, q_bytes)?,
                    scratch.k.slice(0, kv_bytes)?,
                    scratch.v.slice(0, kv_bytes)?,
                    rot_q.slice(0, q_bytes)?,
                    rot_out.slice(0, q_bytes)?,
                    scratch.attn_out.slice(0, q_bytes)?,
                    start_u32,
                    m_u32,
                    n_heads_u32,
                    scale,
                )
            } else {
                // Sliding-window RotQ4: append rotated 4-bit rows, dequantize ring slots to BF16
                // scratch, and attend with `paged_gqa_attn`.
                let cap = kv_cache.layer_capacity(l_idx)?;
                let active_rows = (start_pos + m).min(cap);
                let deq_k = scratch.kv_deq_k.as_ref().ok_or_else(|| {
                    ModelKitError::InvalidConfig("kv_deq_k scratch missing".into())
                })?;
                let deq_v = scratch.kv_deq_v.as_ref().ok_or_else(|| {
                    ModelKitError::InvalidConfig("kv_deq_v scratch missing".into())
                })?;
                let deq_bytes = active_rows.saturating_mul(kv_dim).saturating_mul(2);
                kv_cache.encode_rotq4_append(
                    batch,
                    kv_rot,
                    l_idx,
                    scratch.k.slice(0, kv_bytes)?,
                    scratch.v.slice(0, kv_bytes)?,
                    start_u32,
                    m_u32,
                )?;
                batch.barrier()?;
                let num_rows_u32 =
                    u32::try_from(active_rows.saturating_mul(n_kv)).map_err(|_| {
                        ModelKitError::InvalidInput("deq num_rows exceeds u32::MAX".to_owned())
                    })?;
                kv_cache.encode_rotq4_dequant_rows(
                    batch,
                    kv_rot,
                    l_idx,
                    num_rows_u32,
                    deq_k.slice(0, deq_bytes)?,
                    deq_v.slice(0, deq_bytes)?,
                    true,
                )?;
                batch.barrier()?;
                let (slot_view, len_view, stride_u32) = if m == 1 {
                    let slots = match &scratch.static_sliding_slots[l_idx] {
                        Some(buf) => buf.view(),
                        None => scratch.static_full_slots.view(),
                    };
                    (slots, scratch.layer_kv_lens[l_idx].slice(0, 4)?, 0_u32)
                } else {
                    let stride = start_pos + m;
                    (
                        scratch.prefill_slot_table.slice(0, m * stride * 4)?,
                        scratch.prefill_lens.slice(0, m * 4)?,
                        u32::try_from(stride).unwrap_or(0),
                    )
                };
                ops.infer.paged_gqa_attn(
                    batch,
                    scratch.q.slice(0, q_bytes)?,
                    deq_k.slice(0, deq_bytes)?,
                    deq_v.slice(0, deq_bytes)?,
                    slot_view,
                    len_view,
                    scratch.attn_out.slice(0, q_bytes)?,
                    InferPagedAttnParams {
                        m: m_u32,
                        n_heads: n_heads_u32,
                        n_kv: u32::try_from(n_kv).unwrap_or(1),
                        head_dim: u32::try_from(hd).unwrap_or(64),
                        max_seq_stride: stride_u32,
                        scale,
                    },
                )?;
                Ok(())
            }
        }
        other => Err(ModelKitError::InvalidConfig(format!(
            "encode_quant_kv_and_attn_gpu called for unsupported single-batch dtype {other:?}"
        ))),
    }
}

/// Host-assisted quantized KV append + BF16 dequantized GPU attention fallback used for
/// `KvDType::Int8` (or `Fp8E4m3` when `SharedPagedInferOps` is unavailable in the ops library).
/// Preserves the exact VRAM reduction inside [`UnifiedKvCache<B>`] with zero custom shaders.
#[allow(clippy::too_many_arguments)]
pub(crate) fn host_assisted_quant_kv_and_attn_gpu<B: Backend>(
    dev: &B,
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    layer_bp: &LayerBlueprint,
    kv_cache: &mut UnifiedKvCache<B>,
    scratch: &mut BlueprintScratch<B>,
    l_idx: usize,
    m: usize,
    start_pos: usize,
    bidirectional: bool,
) -> Result<()> {
    let n_heads = layer_bp.token_mixer.num_heads();
    let n_kv = layer_bp.token_mixer.num_kv_heads();
    let hd = layer_bp.token_mixer.head_dim();
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let q_bytes = m.saturating_mul(q_dim).saturating_mul(2);
    let kv_bytes = m.saturating_mul(kv_dim).saturating_mul(2);

    // Commit pending Q/K/V work, read new K/V rows, quantize into `UnifiedKvCache`, dequantize
    // active rows into `kv_deq_k`/`kv_deq_v`, and resume the GPU batch for `paged_gqa_attn`.
    let prev = std::mem::replace(batch, dev.begin(BatchOptions::default())?);
    prev.commit_and_wait()?;

    let mut k_raw = vec![0_u8; kv_bytes];
    let mut v_raw = vec![0_u8; kv_bytes];
    dev.read_device_bytes_at(&scratch.k, 0, &mut k_raw)?;
    dev.read_device_bytes_at(&scratch.v, 0, &mut v_raw)?;
    let k_bf16: Vec<bf16> = k_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect();
    let v_bf16: Vec<bf16> = v_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect();

    for t in 0..m {
        let base = t * kv_dim;
        kv_cache.write_quantized_row_bf16(
            dev,
            l_idx,
            start_pos + t,
            &k_bf16[base..base + kv_dim],
            &v_bf16[base..base + kv_dim],
        )?;
    }

    let cap = kv_cache.layer_capacity(l_idx)?;
    let end_pos = start_pos + m;
    let lo_pos = end_pos.saturating_sub(cap);
    let mut deq_k_host = vec![bf16::ZERO; cap * kv_dim];
    let mut deq_v_host = vec![bf16::ZERO; cap * kv_dim];
    for pos in lo_pos..end_pos {
        let slot = kv_cache.slot_for_pos(l_idx, pos)?;
        let (kr, vr) = kv_cache.read_dequantized_row_f32(dev, l_idx, pos)?;
        let dst = slot * kv_dim;
        for i in 0..kv_dim {
            deq_k_host[dst + i] = bf16::from_f32(kr[i]);
            deq_v_host[dst + i] = bf16::from_f32(vr[i]);
        }
    }
    let deq_k_buf = scratch
        .kv_deq_k
        .as_mut()
        .ok_or_else(|| ModelKitError::InvalidConfig("kv_deq_k scratch missing".into()))?;
    let deq_v_buf = scratch
        .kv_deq_v
        .as_mut()
        .ok_or_else(|| ModelKitError::InvalidConfig("kv_deq_v scratch missing".into()))?;
    dev.write_device_slice(deq_k_buf, &deq_k_host)?;
    dev.write_device_slice(deq_v_buf, &deq_v_host)?;

    let (slot_view, len_view, stride_u32) = if m == 1 {
        let slots = match &scratch.static_sliding_slots[l_idx] {
            Some(buf) => buf.view(),
            None => scratch.static_full_slots.view(),
        };
        (slots, scratch.layer_kv_lens[l_idx].slice(0, 4)?, 0_u32)
    } else if bidirectional {
        (
            scratch.static_full_slots.view(),
            scratch.prefill_lens.slice(0, m * 4)?,
            0_u32,
        )
    } else {
        let stride = start_pos + m;
        (
            scratch.prefill_slot_table.slice(0, m * stride * 4)?,
            scratch.prefill_lens.slice(0, m * 4)?,
            u32::try_from(stride).unwrap_or(0),
        )
    };
    let deq_bytes = cap.saturating_mul(kv_dim).saturating_mul(2);
    ops.infer.paged_gqa_attn(
        batch,
        scratch.q.slice(0, q_bytes)?,
        deq_k_buf.slice(0, deq_bytes)?,
        deq_v_buf.slice(0, deq_bytes)?,
        slot_view,
        len_view,
        scratch.attn_out.slice(0, q_bytes)?,
        InferPagedAttnParams {
            m: u32::try_from(m).unwrap_or(1),
            n_heads: u32::try_from(n_heads).unwrap_or(1),
            n_kv: u32::try_from(n_kv).unwrap_or(1),
            head_dim: u32::try_from(hd).unwrap_or(64),
            max_seq_stride: stride_u32,
            scale: layer_bp.token_mixer.attn_scale(),
        },
    )?;
    Ok(())
}
