//! GPU quantized KV-cache append and attention dispatch (`Fp8E4m3`, `RotQ4`, `Int8`) for
//! [`super::BlueprintDecoderModel`], keeping [`super::exec`] concise and zero-overhead on the
//! lossless `Bf16` fast path.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer, f8e4m3_to_f32};
use tensa_ops::{InferPagedAttnParams, MRoPeSectionSpec};

use super::{
    gpu_ops::BlueprintGpuOps,
    lora::LayerLoraOverlay,
    scratch::{BlueprintScratch, HostQuantKvMirror},
    spec::{DecoderBlueprint, LayerBlueprint, PosEncodingSpec},
    weights::BlueprintLayerWeights,
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::{
        KvDType, UnifiedKvCache, dequantize_row_rotq4, quantize_row_fp8_e4m3, quantize_row_int8,
        quantize_row_rotq4,
    },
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

/// Returns `true` when `dtype` on a single layer can execute inside a zero-sync GPU command batch.
pub(crate) fn layer_supports_single_batch_kv<B: Backend>(
    ops: &BlueprintGpuOps<B>,
    dtype: KvDType,
    bidirectional: bool,
) -> bool {
    match dtype {
        KvDType::Bf16 => true,
        KvDType::Fp8E4m3 => !bidirectional && ops.paged_infer.is_some(),
        KvDType::RotQ4 => !bidirectional && ops.kv_rot.is_some() && ops.nope_attn.is_some(),
        KvDType::Int8 | KvDType::F16 | KvDType::F32 => false,
    }
}

/// Returns `true` when every layer in `kv_cache` can execute inside a single zero-sync GPU
/// command batch (no host roundtrip per layer).
pub(crate) fn supports_single_batch_quant_kv<B: Backend>(
    ops: &BlueprintGpuOps<B>,
    kv_cache: &UnifiedKvCache<B>,
    bidirectional: bool,
) -> bool {
    kv_cache
        .layer_dtypes()
        .iter()
        .all(|&dt| layer_supports_single_batch_kv(ops, dt, bidirectional))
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

    match kv_cache.layer_dtype(l_idx)? {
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
/// `KvDType::Int8` (or `Fp8E4m3`/`RotQ4` when GPU ops are unavailable).
///
/// Uses a persistent compressed host mirror (`HostQuantKvMirror`) so decode steps perform zero
/// history D2H reads, zero per-step heap allocations, bulk H2D persistence of only the newly
/// appended `m` rows, and active-slice-only (`0..active_slots`) dequantized BF16 upload into
/// `kv_deq_k`/`kv_deq_v`.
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
    let ldtype = kv_cache.layer_dtype(l_idx)?;
    let row_bytes = kv_cache.layer_row_bytes(l_idx)?;
    let scale_row_bytes = kv_cache.layer_scale_row_bytes(l_idx)?;
    let cap = kv_cache.layer_capacity(l_idx)?;
    let end_pos = start_pos + m;
    let prev_active_slots = start_pos.min(cap);
    let active_slots = end_pos.min(cap);

    // Commit pending Q/K/V work, read ONLY the newly produced `m` K/V rows.
    let prev = std::mem::replace(batch, dev.begin(BatchOptions::default())?);
    prev.commit_and_wait()?;

    let num_layers = kv_cache.config().num_layers();
    let cache_rev = kv_cache.revision();
    let mirror = scratch
        .host_quant_mirror
        .get_or_insert_with(|| HostQuantKvMirror::new(num_layers));
    if mirror.layers.len() != num_layers {
        *mirror = HostQuantKvMirror::new(num_layers);
    }
    if mirror.synced_revision != cache_rev {
        mirror.invalidate();
        mirror.synced_revision = cache_rev;
    }

    mirror.k_in_raw.resize(kv_bytes, 0);
    mirror.v_in_raw.resize(kv_bytes, 0);
    dev.read_device_bytes_at(&scratch.k, 0, &mut mirror.k_in_raw)?;
    dev.read_device_bytes_at(&scratch.v, 0, &mut mirror.v_in_raw)?;

    mirror.k_in_bf16.clear();
    mirror.k_in_bf16.extend(
        mirror
            .k_in_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c)),
    );
    mirror.v_in_bf16.clear();
    mirror.v_in_bf16.extend(
        mirror
            .v_in_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c)),
    );

    let lm = mirror.layers.get_mut(l_idx).ok_or_else(|| {
        ModelKitError::InvalidInput(format!("host quant mirror layer {l_idx} out of range"))
    })?;

    // Hydrate from device in a single bulk read ONLY if the cache was restored/mutated externally.
    if prev_active_slots > 0 && lm.valid_slots < prev_active_slots {
        kv_cache.read_layer_bulk_raw(
            dev,
            l_idx,
            prev_active_slots,
            &mut lm.k_payload,
            &mut lm.v_payload,
            &mut lm.k_scales,
            &mut lm.v_scales,
        )?;
        lm.valid_slots = prev_active_slots;
    }

    let need_p_bytes = active_slots.saturating_mul(row_bytes);
    let need_s_bytes = active_slots.saturating_mul(scale_row_bytes);
    if lm.k_payload.len() < need_p_bytes {
        lm.k_payload.resize(need_p_bytes, 0);
        lm.v_payload.resize(need_p_bytes, 0);
    }
    if lm.k_scales.len() < need_s_bytes {
        lm.k_scales.resize(need_s_bytes, 0);
        lm.v_scales.resize(need_s_bytes, 0);
    }

    // Quantize the `m` new rows into the host mirror at their physical ring slots.
    let mut written_slots: Vec<usize> = Vec::with_capacity(m);
    for t in 0..m {
        let base = t * kv_dim;
        let k_row = &mirror.k_in_bf16[base..base + kv_dim];
        let v_row = &mirror.v_in_bf16[base..base + kv_dim];
        let slot = kv_cache.slot_for_pos(l_idx, start_pos + t)?;
        written_slots.push(slot);
        let p_off = slot * row_bytes;
        let s_off = slot * scale_row_bytes;
        quantize_row_into_mirror(
            ldtype,
            k_row,
            v_row,
            n_kv,
            hd,
            &mut lm.k_payload[p_off..p_off + row_bytes],
            &mut lm.v_payload[p_off..p_off + row_bytes],
            &mut lm.k_scales[s_off..s_off + scale_row_bytes],
            &mut lm.v_scales[s_off..s_off + scale_row_bytes],
        )?;
    }
    lm.valid_slots = lm.valid_slots.max(active_slots);

    // Persist ONLY the newly written contiguous slot ranges to `UnifiedKvCache<B>` (typically 1
    // contiguous range = 4 tiny H2D transfers; at most 2 ranges on ring wrap).
    let mut idx = 0;
    while idx < written_slots.len() {
        let run_start = written_slots[idx];
        let mut run_len = 1_usize;
        while idx + run_len < written_slots.len()
            && written_slots[idx + run_len] == run_start + run_len
        {
            run_len += 1;
        }
        let p_lo = run_start * row_bytes;
        let p_hi = (run_start + run_len) * row_bytes;
        let s_lo = run_start * scale_row_bytes;
        let s_hi = (run_start + run_len) * scale_row_bytes;
        kv_cache.write_layer_bulk_raw(
            dev,
            l_idx,
            run_start,
            &lm.k_payload[p_lo..p_hi],
            &lm.v_payload[p_lo..p_hi],
            &lm.k_scales[s_lo..s_hi],
            &lm.v_scales[s_lo..s_hi],
        )?;
        idx += run_len;
    }

    // Dequantize ONLY `0..active_slots` into reusable BF16 staging buffers and upload active bytes.
    let active_bytes = active_slots.saturating_mul(kv_dim).saturating_mul(2);
    mirror.deq_k_bytes.resize(active_bytes, 0);
    mirror.deq_v_bytes.resize(active_bytes, 0);
    dequantize_active_slots_to_bf16_bytes(
        ldtype,
        active_slots,
        n_kv,
        hd,
        row_bytes,
        scale_row_bytes,
        &lm.k_payload,
        &lm.v_payload,
        &lm.k_scales,
        &lm.v_scales,
        &mut mirror.deq_k_bytes,
        &mut mirror.deq_v_bytes,
    )?;

    let deq_k_buf = scratch
        .kv_deq_k
        .as_mut()
        .ok_or_else(|| ModelKitError::InvalidConfig("kv_deq_k scratch missing".into()))?;
    let deq_v_buf = scratch
        .kv_deq_v
        .as_mut()
        .ok_or_else(|| ModelKitError::InvalidConfig("kv_deq_v scratch missing".into()))?;
    if active_bytes > 0 {
        dev.write_device_bytes_at(deq_k_buf, 0, &mirror.deq_k_bytes[..active_bytes])?;
        dev.write_device_bytes_at(deq_v_buf, 0, &mirror.deq_v_bytes[..active_bytes])?;
    }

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
    ops.infer.paged_gqa_attn(
        batch,
        scratch.q.slice(0, q_bytes)?,
        deq_k_buf.slice(0, active_bytes)?,
        deq_v_buf.slice(0, active_bytes)?,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_row_into_mirror(
    dtype: KvDType,
    k_row: &[bf16],
    v_row: &[bf16],
    n_kv: usize,
    hd: usize,
    kp_dst: &mut [u8],
    vp_dst: &mut [u8],
    ks_dst: &mut [u8],
    vs_dst: &mut [u8],
) -> Result<()> {
    match dtype {
        KvDType::Int8 => {
            let (kp, ks) = quantize_row_int8(k_row, n_kv, hd);
            let (vp, vs) = quantize_row_int8(v_row, n_kv, hd);
            kp_dst.copy_from_slice(&kp);
            vp_dst.copy_from_slice(&vp);
            write_f32_le(&ks, ks_dst);
            write_f32_le(&vs, vs_dst);
            Ok(())
        }
        KvDType::Fp8E4m3 => {
            let (kp, ks) = quantize_row_fp8_e4m3(k_row, n_kv, hd);
            let (vp, vs) = quantize_row_fp8_e4m3(v_row, n_kv, hd);
            kp_dst.copy_from_slice(&kp);
            vp_dst.copy_from_slice(&vp);
            write_f32_le(&ks, ks_dst);
            write_f32_le(&vs, vs_dst);
            Ok(())
        }
        KvDType::RotQ4 => {
            let (kp, km) = quantize_row_rotq4(k_row, n_kv, hd);
            let (vp, vm) = quantize_row_rotq4(v_row, n_kv, hd);
            kp_dst.copy_from_slice(&kp);
            vp_dst.copy_from_slice(&vp);
            write_u16_le(&km, ks_dst);
            write_u16_le(&vm, vs_dst);
            Ok(())
        }
        other => Err(ModelKitError::InvalidConfig(format!(
            "host-assisted quant mirror does not support dtype {other:?}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dequantize_active_slots_to_bf16_bytes(
    dtype: KvDType,
    active_slots: usize,
    n_kv: usize,
    hd: usize,
    row_bytes: usize,
    scale_row_bytes: usize,
    k_payload: &[u8],
    v_payload: &[u8],
    k_scales: &[u8],
    v_scales: &[u8],
    out_k_bytes: &mut [u8],
    out_v_bytes: &mut [u8],
) -> Result<()> {
    let kv_dim = n_kv * hd;
    match dtype {
        KvDType::Int8 => {
            for s in 0..active_slots {
                let p_off = s * row_bytes;
                let s_off = s * scale_row_bytes;
                let o_off = s * kv_dim * 2;
                for h in 0..n_kv {
                    let ks = f32::from_le_bytes(
                        k_scales[s_off + h * 4..s_off + h * 4 + 4]
                            .try_into()
                            .unwrap_or([0; 4]),
                    );
                    let vs = f32::from_le_bytes(
                        v_scales[s_off + h * 4..s_off + h * 4 + 4]
                            .try_into()
                            .unwrap_or([0; 4]),
                    );
                    let h_p = p_off + h * hd;
                    let h_o = o_off + h * hd * 2;
                    for d in 0..hd {
                        let kb =
                            bf16::from_f32(f32::from(i8::from_le_bytes([k_payload[h_p + d]])) * ks)
                                .to_le_bytes();
                        let vb =
                            bf16::from_f32(f32::from(i8::from_le_bytes([v_payload[h_p + d]])) * vs)
                                .to_le_bytes();
                        out_k_bytes[h_o + d * 2] = kb[0];
                        out_k_bytes[h_o + d * 2 + 1] = kb[1];
                        out_v_bytes[h_o + d * 2] = vb[0];
                        out_v_bytes[h_o + d * 2 + 1] = vb[1];
                    }
                }
            }
            Ok(())
        }
        KvDType::Fp8E4m3 => {
            for s in 0..active_slots {
                let p_off = s * row_bytes;
                let s_off = s * scale_row_bytes;
                let o_off = s * kv_dim * 2;
                for h in 0..n_kv {
                    let ks = f32::from_le_bytes(
                        k_scales[s_off + h * 4..s_off + h * 4 + 4]
                            .try_into()
                            .unwrap_or([0; 4]),
                    );
                    let vs = f32::from_le_bytes(
                        v_scales[s_off + h * 4..s_off + h * 4 + 4]
                            .try_into()
                            .unwrap_or([0; 4]),
                    );
                    let h_p = p_off + h * hd;
                    let h_o = o_off + h * hd * 2;
                    for d in 0..hd {
                        let kb =
                            bf16::from_f32(f8e4m3_to_f32(k_payload[h_p + d]) * ks).to_le_bytes();
                        let vb =
                            bf16::from_f32(f8e4m3_to_f32(v_payload[h_p + d]) * vs).to_le_bytes();
                        out_k_bytes[h_o + d * 2] = kb[0];
                        out_k_bytes[h_o + d * 2 + 1] = kb[1];
                        out_v_bytes[h_o + d * 2] = vb[0];
                        out_v_bytes[h_o + d * 2 + 1] = vb[1];
                    }
                }
            }
            Ok(())
        }
        KvDType::RotQ4 => {
            let mut km = Vec::with_capacity(scale_row_bytes / 2);
            let mut vm = Vec::with_capacity(scale_row_bytes / 2);
            for s in 0..active_slots {
                let p_off = s * row_bytes;
                let s_off = s * scale_row_bytes;
                let o_off = s * kv_dim * 2;
                km.clear();
                km.extend(
                    k_scales[s_off..s_off + scale_row_bytes]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| u16::from_le_bytes(c)),
                );
                vm.clear();
                vm.extend(
                    v_scales[s_off..s_off + scale_row_bytes]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&c| u16::from_le_bytes(c)),
                );
                let kr =
                    dequantize_row_rotq4(&k_payload[p_off..p_off + row_bytes], &km, n_kv, hd, true);
                let vr =
                    dequantize_row_rotq4(&v_payload[p_off..p_off + row_bytes], &vm, n_kv, hd, true);
                for (i, (&kf, &vf)) in kr.iter().zip(vr.iter()).enumerate() {
                    let kb = bf16::from_f32(kf).to_le_bytes();
                    let vb = bf16::from_f32(vf).to_le_bytes();
                    out_k_bytes[o_off + i * 2] = kb[0];
                    out_k_bytes[o_off + i * 2 + 1] = kb[1];
                    out_v_bytes[o_off + i * 2] = vb[0];
                    out_v_bytes[o_off + i * 2 + 1] = vb[1];
                }
            }
            Ok(())
        }
        other => Err(ModelKitError::InvalidConfig(format!(
            "host-assisted dequant does not support dtype {other:?}"
        ))),
    }
}

fn write_f32_le(vals: &[f32], dst: &mut [u8]) {
    for (i, &v) in vals.iter().enumerate() {
        let b = v.to_le_bytes();
        let off = i * 4;
        if let Some(slot) = dst.get_mut(off..off + 4) {
            slot.copy_from_slice(&b);
        }
    }
}

fn write_u16_le(vals: &[u16], dst: &mut [u8]) {
    for (i, &v) in vals.iter().enumerate() {
        let b = v.to_le_bytes();
        let off = i * 2;
        if let Some(slot) = dst.get_mut(off..off + 2) {
            slot.copy_from_slice(&b);
        }
    }
}
