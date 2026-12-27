//! Auxiliary output types, checked scratch allocation, and MessageGate helper for
//! [`crate::model::Inkling2Model`].

use std::collections::BTreeMap;

use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{
    KvHadamardParams, KvRotQuant4bParams, QkL2ClipLogScaleParams, SharedKvRotOps, SharedNvfpOps,
};

pub use crate::model_scratch::ForwardOutput;
pub(crate) use crate::model_scratch::{ForwardScratch, checked_size};
use crate::{
    cache::{KV_PAGE_SIZE, KvSlot, LoopedStateCache},
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    fa_kernels::{
        InkKvAppendPagedParams, InkRelBiasFaParams, Inkling2FaKernels, choose_decode_splits,
    },
    kernels::{
        InkAttnResParams, InkDynamicSConvParams, InkMoeRouterParams, InkMsgGateParams,
        InkRmsNormParams, InkStaticSConvParams, Inkling2Kernels,
    },
    schedule::{CacheSlotIdx, LayerAttentionKind, PhysLayerIdx},
    weights::{Inkling2WeightBackend, LayerKvSConv, LayerSideWeights, LinearTag},
};

/// Encodes Q and R linear projections followed by `ScaledL2Clip` (+ `LogScale` on Full layers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qr_proj_and_clip<B: Backend>(
    batch: &mut B::Batch,
    weights: &dyn Inkling2WeightBackend<B>,
    kernels: &Inkling2Kernels<B>,
    nvfp_ops: &SharedNvfpOps<B>,
    side_l: &LayerSideWeights<B>,
    phys: PhysLayerIdx,
    attn_kind: LayerAttentionKind,
    hq_bf16: B::View<'_>,
    q_buf: B::View<'_>,
    r_buf: B::View<'_>,
    pos_buf: &B::Buffer,
    tc: &Inkling2TextConfig,
    t_len: usize,
) -> Result<u32> {
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::AttnQ,
        phys,
        B::reborrow(hq_bf16),
        B::reborrow(q_buf),
        t_len,
        false,
        false,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::AttnRel,
        phys,
        hq_bf16,
        B::reborrow(r_buf),
        t_len,
        false,
        false,
    )?;
    let (has_log, log_floor, log_alpha, swa_win) = match attn_kind {
        LayerAttentionKind::Sliding { window_size } => (0u32, 1.0f32, 0.0f32, window_size as u32),
        LayerAttentionKind::Full {
            log_scale_floor,
            log_scale_alpha,
        } => (1u32, log_scale_floor as f32, log_scale_alpha, 0u32),
    };
    let pos_opt = (has_log != 0).then(|| pos_buf.view());
    nvfp_ops.qk_l2_clip_log_scale(
        batch,
        B::reborrow(q_buf),
        Some(side_l.q_clip_scale.view()),
        pos_opt,
        q_buf,
        QkL2ClipLogScaleParams {
            num_tokens: t_len as u32,
            n_heads: tc.num_attention_heads as u32,
            head_dim: tc.head_dim as u32,
            has_scale: 1,
            has_log_scale: has_log,
            threshold: tc.qk_l2_clip_threshold,
            eps: 1e-6,
            log_floor,
            log_alpha,
            pad: 0,
        },
        false,
    )?;
    nvfp_ops.qk_l2_clip_log_scale(
        batch,
        B::reborrow(r_buf),
        Some(side_l.rel_clip_scale.view()),
        pos_opt,
        r_buf,
        QkL2ClipLogScaleParams {
            num_tokens: t_len as u32,
            n_heads: tc.num_attention_heads as u32,
            head_dim: tc.d_rel as u32,
            has_scale: 1,
            has_log_scale: has_log,
            threshold: tc.rel_l2_clip_threshold,
            eps: 1e-6,
            log_floor,
            log_alpha,
            pad: 0,
        },
        false,
    )?;
    Ok(swa_win)
}

/// Applies the cross-pass low-rank `MessageGate`:
/// `RMSNorm([h, msg]) -> down -> forget/gain -> (1 - tanh(fg)) * h + tanh(gain) * msg`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_message_gate<B: Backend>(
    weights: &dyn Inkling2WeightBackend<B>,
    kernels: &Inkling2Kernels<B>,
    batch: &mut B::Batch,
    phys: PhysLayerIdx,
    ctrl: u8,
    h_in: B::View<'_>,
    msg_in: B::View<'_>,
    h_out: B::View<'_>,
    mg_cat_bf16: B::View<'_>,
    mg_z_f32: B::View<'_>,
    mg_fg_f32: B::View<'_>,
    mg_gain_f32: B::View<'_>,
    t_len: usize,
    tc: &Inkling2TextConfig,
) -> Result<()> {
    let d = tc.hidden_size;
    kernels.message_gate_prep_bf16(
        batch,
        h_in,
        msg_in,
        mg_cat_bf16,
        InkMsgGateParams {
            num_tokens: t_len as u32,
            hidden_dim: d as u32,
            eps: tc.rms_norm_eps,
            pad: 0,
        },
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MsgDown(ctrl),
        phys,
        mg_cat_bf16,
        mg_z_f32,
        t_len,
        false,
        true,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MsgForget(ctrl),
        phys,
        mg_z_f32,
        mg_fg_f32,
        t_len,
        true,
        true,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MsgGain(ctrl),
        phys,
        mg_z_f32,
        mg_gain_f32,
        t_len,
        true,
        true,
    )?;
    kernels.message_gate_apply_f32(
        batch,
        h_in,
        msg_in,
        mg_fg_f32,
        mg_gain_f32,
        h_out,
        t_len * d,
    )?;
    Ok(())
}

/// Encodes KV cache append + fused RelBias + 0-Sink FlashAttention for Ring SWA, Paged Full
/// BF16, or Paged Full 4-bit Hadamard rotated KV (`clade:PLAN-121` Phase 3.1 & 3.2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_kv_append_and_fa<B: Backend>(
    batch: &mut B::Batch,
    fa_kernels: &Inkling2FaKernels<B>,
    kv_rot_ops: &SharedKvRotOps<B>,
    kv_slot: &KvSlot<B>,
    q_buf: B::View<'_>,
    q_rot_buf: B::View<'_>,
    k_in: B::View<'_>,
    v_in: B::View<'_>,
    r_buf: B::View<'_>,
    p_rel_t: B::View<'_>,
    sink_f32: B::View<'_>,
    partial_o: B::View<'_>,
    partial_m: B::View<'_>,
    partial_l: B::View<'_>,
    attn_out_bf16: B::View<'_>,
    tc: &Inkling2TextConfig,
    phys: PhysLayerIdx,
    t_len: usize,
    start_pos: usize,
    end_pos: usize,
    swa_win: u32,
) -> Result<()> {
    let eff_attended = if swa_win > 0 {
        end_pos.min(swa_win as usize)
    } else {
        end_pos
    };
    let num_splits = if t_len == 1 {
        choose_decode_splits(eff_attended)
    } else {
        1
    };
    let scale = 1.0_f32 / (tc.head_dim as f32).sqrt();
    let rel_extent = tc.layer_rel_extent(phys.as_usize()) as u32;

    match kv_slot {
        KvSlot::SwaRingBf16 { k, v, ring_cap } => {
            let fa_p = InkRelBiasFaParams {
                q_len: t_len as u32,
                kv_len: end_pos as u32,
                q_offset: start_pos as u32,
                n_heads: tc.num_attention_heads as u32,
                n_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                d_rel: tc.d_rel as u32,
                rel_extent,
                swa_window: swa_win,
                kv_capacity: *ring_cap as u32,
                page_size: 0,
                num_pages: 0,
                num_splits: num_splits as u32,
                group_size: 0,
                scale,
                pad: 0,
            };
            let append_p = InkKvAppendPagedParams {
                num_tokens: t_len as u32,
                n_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                start_pos: start_pos as u32,
                capacity: *ring_cap as u32,
                page_size: 0,
                num_pages: 0,
                pad: 0,
            };
            if t_len == 1 {
                fa_kernels.kv_append_ring_paged_bf16(
                    batch,
                    k_in,
                    v_in,
                    None,
                    k.view(),
                    v.view(),
                    append_p,
                )?;
                fa_kernels.relbias_fa_decode_bf16(
                    batch,
                    q_buf,
                    k.view(),
                    v.view(),
                    None,
                    r_buf,
                    p_rel_t,
                    sink_f32,
                    partial_o,
                    partial_m,
                    partial_l,
                    attn_out_bf16,
                    fa_p,
                )?;
            } else {
                // Attend against read-only ring cache (< start_pos) + KIn/VIn (>= start_pos) first,
                // then commit the newest `min(t_len, ring_cap)` tokens to the ring.
                fa_kernels.relbias_fa_prefill_bf16(
                    batch,
                    q_buf,
                    k.view(),
                    v.view(),
                    B::reborrow(k_in),
                    B::reborrow(v_in),
                    None,
                    r_buf,
                    p_rel_t,
                    sink_f32,
                    attn_out_bf16,
                    fa_p,
                )?;
                fa_kernels.kv_append_ring_paged_bf16(
                    batch,
                    k_in,
                    v_in,
                    None,
                    k.view(),
                    v.view(),
                    append_p,
                )?;
            }
        }
        KvSlot::FullPagedBf16 {
            k_pool,
            v_pool,
            page_table,
            page_table_buf,
            allocated_pages,
            ..
        } => {
            let cap = (*allocated_pages * KV_PAGE_SIZE) as u32;
            let num_pages = page_table.len() as u32;
            fa_kernels.kv_append_ring_paged_bf16(
                batch,
                B::reborrow(k_in),
                B::reborrow(v_in),
                Some(page_table_buf.view()),
                k_pool.view(),
                v_pool.view(),
                InkKvAppendPagedParams {
                    num_tokens: t_len as u32,
                    n_kv_heads: tc.num_key_value_heads as u32,
                    head_dim: tc.head_dim as u32,
                    start_pos: start_pos as u32,
                    capacity: cap,
                    page_size: KV_PAGE_SIZE as u32,
                    num_pages,
                    pad: 0,
                },
            )?;
            let fa_p = InkRelBiasFaParams {
                q_len: t_len as u32,
                kv_len: end_pos as u32,
                q_offset: start_pos as u32,
                n_heads: tc.num_attention_heads as u32,
                n_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                d_rel: tc.d_rel as u32,
                rel_extent,
                swa_window: 0,
                kv_capacity: cap,
                page_size: KV_PAGE_SIZE as u32,
                num_pages,
                num_splits: num_splits as u32,
                group_size: 0,
                scale,
                pad: 0,
            };
            if t_len == 1 {
                fa_kernels.relbias_fa_decode_bf16(
                    batch,
                    q_buf,
                    k_pool.view(),
                    v_pool.view(),
                    Some(page_table_buf.view()),
                    r_buf,
                    p_rel_t,
                    sink_f32,
                    partial_o,
                    partial_m,
                    partial_l,
                    attn_out_bf16,
                    fa_p,
                )?;
            } else {
                fa_kernels.relbias_fa_prefill_bf16(
                    batch,
                    q_buf,
                    k_pool.view(),
                    v_pool.view(),
                    k_in,
                    v_in,
                    Some(page_table_buf.view()),
                    r_buf,
                    p_rel_t,
                    sink_f32,
                    attn_out_bf16,
                    fa_p,
                )?;
            }
        }
        KvSlot::FullPagedRotQ4 {
            k_packed,
            k_meta,
            v_packed,
            v_meta,
            group_size,
            page_table,
            page_table_buf,
            allocated_pages,
            ..
        } => {
            let cap = (*allocated_pages * KV_PAGE_SIZE) as u32;
            let num_pages = page_table.len() as u32;
            let qp = KvRotQuant4bParams {
                num_tokens: t_len as u32,
                n_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                group_size: *group_size as u32,
                start_pos: start_pos as u32,
                capacity: cap,
                page_size: KV_PAGE_SIZE as u32,
                num_pages,
            };
            kv_rot_ops.rot_quant_4b_bf16(
                batch,
                k_in,
                Some(page_table_buf.view()),
                k_packed.view(),
                k_meta.view(),
                qp,
            )?;
            kv_rot_ops.rot_quant_4b_bf16(
                batch,
                v_in,
                Some(page_table_buf.view()),
                v_packed.view(),
                v_meta.view(),
                qp,
            )?;
            let hp = KvHadamardParams {
                num_rows: (t_len * tc.num_attention_heads) as u32,
                head_dim: tc.head_dim as u32,
                pad0: 0,
                pad1: 0,
            };
            kv_rot_ops.hadamard_rot_bf16(batch, q_buf, B::reborrow(q_rot_buf), hp)?;

            let fa_p = InkRelBiasFaParams {
                q_len: t_len as u32,
                kv_len: end_pos as u32,
                q_offset: start_pos as u32,
                n_heads: tc.num_attention_heads as u32,
                n_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                d_rel: tc.d_rel as u32,
                rel_extent,
                swa_window: 0,
                kv_capacity: cap,
                page_size: KV_PAGE_SIZE as u32,
                num_pages,
                num_splits: num_splits as u32,
                group_size: *group_size as u32,
                scale,
                pad: 0,
            };
            if t_len == 1 {
                fa_kernels.relbias_fa_q4_decode(
                    batch,
                    q_rot_buf,
                    k_packed.view(),
                    k_meta.view(),
                    v_packed.view(),
                    v_meta.view(),
                    Some(page_table_buf.view()),
                    r_buf,
                    p_rel_t,
                    sink_f32,
                    partial_o,
                    partial_m,
                    partial_l,
                    B::reborrow(attn_out_bf16),
                    fa_p,
                )?;
            } else {
                fa_kernels.relbias_fa_q4_prefill(
                    batch,
                    q_rot_buf,
                    k_packed.view(),
                    k_meta.view(),
                    v_packed.view(),
                    v_meta.view(),
                    Some(page_table_buf.view()),
                    r_buf,
                    p_rel_t,
                    sink_f32,
                    B::reborrow(attn_out_bf16),
                    fa_p,
                )?;
            }
            kv_rot_ops.hadamard_rot_bf16(batch, B::reborrow(attn_out_bf16), attn_out_bf16, hp)?;
        }
    }
    Ok(())
}

/// Encodes K/V linear projections, Static or Dynamic short causal convolution, K L2-clipping, and
/// V unweighted RMSNorm into `k_conv` / `v_conv`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_kv_sconv_and_clip<B: Backend>(
    batch: &mut B::Batch,
    weights: &dyn Inkling2WeightBackend<B>,
    kernels: &Inkling2Kernels<B>,
    nvfp_ops: &SharedNvfpOps<B>,
    kv_sconv: &LayerKvSConv<B>,
    cache: &LoopedStateCache<B>,
    phys: PhysLayerIdx,
    slot: CacheSlotIdx,
    hk_in: B::View<'_>,
    hv_in: B::View<'_>,
    k_raw: B::View<'_>,
    v_raw: B::View<'_>,
    dyn_w_f32: B::View<'_>,
    k_conv: B::View<'_>,
    v_conv: B::View<'_>,
    tc: &Inkling2TextConfig,
    t_len: usize,
    inv_static: f32,
    inv_dynamic: f32,
) -> Result<()> {
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::AttnK,
        phys,
        B::reborrow(hk_in),
        B::reborrow(k_raw),
        t_len,
        false,
        false,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::AttnV,
        phys,
        B::reborrow(hv_in),
        B::reborrow(v_raw),
        t_len,
        false,
        false,
    )?;
    match kv_sconv {
        LayerKvSConv::Static { k_weight, v_weight } => {
            let sp = InkStaticSConvParams {
                num_tokens: t_len as u32,
                channels: kv_dim as u32,
                kernel_size: tc.sconv_kernel_size as u32,
                inv_scale: inv_static,
            };
            kernels.sconv_static_bf16(
                batch,
                k_raw,
                k_weight.view(),
                cache.conv_staging_view(slot, 0)?,
                B::reborrow(k_conv),
                sp,
            )?;
            kernels.sconv_static_bf16(
                batch,
                v_raw,
                v_weight.view(),
                cache.conv_staging_view(slot, 1)?,
                B::reborrow(v_conv),
                sp,
            )?;
        }
        LayerKvSConv::Dynamic { k_static, v_static } => {
            let dp = InkDynamicSConvParams {
                num_tokens: t_len as u32,
                n_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                kernel_size: tc.sconv_kernel_size as u32,
                inv_scale: inv_dynamic,
                pad: 0,
            };
            weights.linear_proj(
                batch,
                kernels,
                LinearTag::DynKConvProj,
                phys,
                hk_in,
                B::reborrow(dyn_w_f32),
                t_len,
                false,
                true,
            )?;
            kernels.sconv_dynamic_bf16(
                batch,
                k_raw,
                k_static.view(),
                B::reborrow(dyn_w_f32),
                cache.conv_staging_view(slot, 0)?,
                B::reborrow(k_conv),
                dp,
            )?;
            weights.linear_proj(
                batch,
                kernels,
                LinearTag::DynVConvProj,
                phys,
                hv_in,
                B::reborrow(dyn_w_f32),
                t_len,
                false,
                true,
            )?;
            kernels.sconv_dynamic_bf16(
                batch,
                v_raw,
                v_static.view(),
                dyn_w_f32,
                cache.conv_staging_view(slot, 1)?,
                B::reborrow(v_conv),
                dp,
            )?;
        }
    }
    nvfp_ops.qk_l2_clip_log_scale(
        batch,
        B::reborrow(k_conv),
        None,
        None,
        k_conv,
        QkL2ClipLogScaleParams {
            num_tokens: t_len as u32,
            n_heads: tc.num_key_value_heads as u32,
            head_dim: tc.head_dim as u32,
            has_scale: 0,
            has_log_scale: 0,
            threshold: tc.qk_l2_clip_threshold,
            eps: 1e-6,
            log_floor: 1.0,
            log_alpha: 0.0,
            pad: 0,
        },
        false,
    )?;
    kernels.unweighted_rmsnorm_bf16(
        batch,
        B::reborrow(v_conv),
        v_conv,
        InkRmsNormParams {
            num_rows: (t_len * tc.num_key_value_heads) as u32,
            dim: tc.head_dim as u32,
            eps: tc.rms_norm_eps,
            pad: 0,
        },
    )?;
    Ok(())
}

/// Encodes sigmoid output gate, `Wo` projection, and post-attention static SConv.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_attn_output_sconv<B: Backend>(
    batch: &mut B::Batch,
    weights: &dyn Inkling2WeightBackend<B>,
    kernels: &Inkling2Kernels<B>,
    side_l: &LayerSideWeights<B>,
    cache: &LoopedStateCache<B>,
    phys: PhysLayerIdx,
    slot: CacheSlotIdx,
    hq_bf16: B::View<'_>,
    attn_out_bf16: B::View<'_>,
    gate_bf16: B::View<'_>,
    wo_bf16: B::View<'_>,
    delta_f32: B::View<'_>,
    tc: &Inkling2TextConfig,
    t_len: usize,
    inv_static: f32,
) -> Result<()> {
    let d = tc.hidden_size;
    let q_dim = tc.num_attention_heads * tc.head_dim;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::AttnGate,
        phys,
        hq_bf16,
        B::reborrow(gate_bf16),
        t_len,
        false,
        false,
    )?;
    kernels.sigmoid_gate_mul_bf16(
        batch,
        B::reborrow(attn_out_bf16),
        gate_bf16,
        B::reborrow(attn_out_bf16),
        t_len * q_dim,
    )?;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::AttnO,
        phys,
        attn_out_bf16,
        B::reborrow(wo_bf16),
        t_len,
        false,
        false,
    )?;
    kernels.sconv_static_f32(
        batch,
        wo_bf16,
        side_l.attn_post_sconv.view(),
        cache.conv_staging_view(slot, 2)?,
        delta_f32,
        InkStaticSConvParams {
            num_tokens: t_len as u32,
            channels: d as u32,
            kernel_size: tc.sconv_kernel_size as u32,
            inv_scale: inv_static,
        },
    )?;
    Ok(())
}

/// Encodes the per-layer sparse MoE router + experts + post-MLP static SConv sub-block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_layer_moe<B: Backend>(
    batch: &mut B::Batch,
    weights: &dyn Inkling2WeightBackend<B>,
    kernels: &Inkling2Kernels<B>,
    nvfp_ops: &SharedNvfpOps<B>,
    side_l: &LayerSideWeights<B>,
    cache: &LoopedStateCache<B>,
    phys: PhysLayerIdx,
    slot: CacheSlotIdx,
    hq_bf16: B::View<'_>,
    router_logits: B::View<'_>,
    topk_idx: B::View<'_>,
    topk_w: B::View<'_>,
    moe_inter: B::View<'_>,
    delta_f32: B::View<'_>,
    moe_bf16: B::View<'_>,
    tc: &Inkling2TextConfig,
    t_len: usize,
    inv_static: f32,
) -> Result<()> {
    let d = tc.hidden_size;
    weights.linear_proj(
        batch,
        kernels,
        LinearTag::MoeRouter,
        phys,
        B::reborrow(hq_bf16),
        B::reborrow(router_logits),
        t_len,
        false,
        true,
    )?;
    kernels.moe_router_f32(
        batch,
        router_logits,
        side_l.moe_router_bias.as_ref().map(DeviceBuffer::view),
        B::reborrow(topk_idx),
        B::reborrow(topk_w),
        InkMoeRouterParams {
            num_tokens: t_len as u32,
            num_experts: tc.n_routed_experts as u32,
            top_k: tc.num_experts_per_tok as u32,
            has_bias: u32::from(side_l.moe_router_bias.is_some()),
            route_scale: tc.route_scale,
            norm_eps: 1e-20,
        },
    )?;
    weights.moe_forward_f32(
        batch,
        nvfp_ops,
        phys,
        hq_bf16,
        topk_idx,
        topk_w,
        moe_inter,
        B::reborrow(delta_f32),
        t_len,
    )?;
    kernels.f32_to_bf16(
        batch,
        B::reborrow(delta_f32),
        B::reborrow(moe_bf16),
        t_len * d,
    )?;
    kernels.sconv_static_f32(
        batch,
        moe_bf16,
        side_l.mlp_post_sconv.view(),
        cache.conv_staging_view(slot, 3)?,
        delta_f32,
        InkStaticSConvParams {
            num_tokens: t_len as u32,
            channels: d as u32,
            kernel_size: tc.sconv_kernel_size as u32,
            inv_scale: inv_static,
        },
    )?;
    Ok(())
}

/// Selects whether Step 0 of the looped decoder runs `NormedEmbedding` on token IDs or ingests
/// pre-assembled `[T, D]` BF16 input embeddings (bypassing `embed_norm` for scattered image
/// features, per `clade:RES-289#s7`).
pub(crate) enum ForwardInput<'a> {
    Tokens(&'a [u32]),
    EmbedsBf16 {
        embeds: &'a [u16],
        num_tokens: usize,
    },
}

/// Validates and scatters multimodal FP32 image embeddings directly into pre-normed text BF16
/// embeddings (`[num_tokens, hidden_size]`), bypassing `embed_norm` at every image span.
pub(crate) fn scatter_image_embeds_bf16(
    text_embeds_bf16: &mut [u16],
    num_tokens: usize,
    hidden_size: usize,
    image_spans: &[(usize, &[f32])],
) -> Result<()> {
    let expected = checked_size(&[num_tokens, hidden_size])?;
    if text_embeds_bf16.len() != expected {
        return Err(Inkling2Error::InvalidArgs(format!(
            "text_embeds_bf16 len {} != expected {expected}",
            text_embeds_bf16.len()
        )));
    }
    let mut occupied = vec![false; num_tokens];
    for &(start_pos, img_f32) in image_spans {
        if img_f32.is_empty() || !img_f32.len().is_multiple_of(hidden_size) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "image span at {start_pos} has len {}, must be non-empty multiple of {hidden_size}",
                img_f32.len()
            )));
        }
        let img_tokens = img_f32.len() / hidden_size;
        let end_pos = start_pos
            .checked_add(img_tokens)
            .ok_or_else(|| Inkling2Error::InvalidArgs("image span position overflow".to_owned()))?;
        if end_pos > num_tokens {
            return Err(Inkling2Error::InvalidArgs(format!(
                "image span {start_pos}..{end_pos} exceeds sequence len {num_tokens}"
            )));
        }
        for pos in start_pos..end_pos {
            if let Some(flag) = occupied.get_mut(pos) {
                if *flag {
                    return Err(Inkling2Error::InvalidArgs(format!(
                        "overlapping image embedding span at token position {pos}"
                    )));
                }
                *flag = true;
            }
        }
        if !img_f32
            .iter()
            .all(|&v| v.is_finite() && half::bf16::from_f32(v).is_finite())
        {
            return Err(Inkling2Error::InvalidArgs(format!(
                "non-finite or BF16-overflow value in image embedding span at {start_pos}"
            )));
        }
        let dst_start = start_pos * hidden_size;
        let dst_end = end_pos * hidden_size;
        if let Some(dst) = text_embeds_bf16.get_mut(dst_start..dst_end) {
            for (slot, &v) in dst.iter_mut().zip(img_f32.iter()) {
                *slot = half::bf16::from_f32(v).to_bits();
            }
        }
    }
    Ok(())
}

/// Extracts final logits and optional zero-sync MTP tap hidden states after GPU completion.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_final_head<B: Backend>(
    batch: &mut B::Batch,
    kernels: &Inkling2Kernels<B>,
    nvfp_ops: &SharedNvfpOps<B>,
    weights: &dyn Inkling2WeightBackend<B>,
    tc: &Inkling2TextConfig,
    side: &crate::weights::Inkling2SideWeights<B>,
    blocks_buf: &B::Buffer,
    n_blocks: usize,
    block_stride_bytes: usize,
    cur_f32: &B::Buffer,
    hq_f32: &B::Buffer,
    hq_bf16: &B::Buffer,
    logits_buf: &B::Buffer,
    t_len: usize,
    last_logits_only: bool,
) -> Result<()> {
    let d = tc.hidden_size;
    let eff_vocab = tc.effective_vocab_size();
    let logit_rows = if last_logits_only { 1 } else { t_len };
    let final_blocks = (n_blocks > 0)
        .then(|| blocks_buf.slice(0, n_blocks * block_stride_bytes))
        .transpose()?;
    kernels.attn_res_mix_f32(
        batch,
        final_blocks,
        cur_f32.view(),
        side.output_res_query.view(),
        hq_f32.view(),
        InkAttnResParams {
            num_tokens: t_len as u32,
            hidden_dim: d as u32,
            num_blocks: n_blocks as u32,
            num_queries: 1,
            eps: tc.rms_norm_eps,
            pad: 0,
        },
    )?;
    kernels.rmsnorm_f32_to_bf16(
        batch,
        hq_f32.view(),
        side.final_norm.view(),
        hq_bf16.view(),
        InkRmsNormParams {
            num_rows: t_len as u32,
            dim: d as u32,
            eps: tc.rms_norm_eps,
            pad: 0,
        },
    )?;
    let lm_in_view = if last_logits_only {
        hq_bf16.slice((t_len - 1) * d * 2, d * 2)?
    } else {
        hq_bf16.view()
    };
    weights.lm_head_f32(batch, kernels, lm_in_view, logits_buf.view(), logit_rows)?;
    if tc.final_logit_softcapping > 0.0 {
        nvfp_ops.softcap(
            batch,
            logits_buf.view(),
            logits_buf.view(),
            logit_rows * eff_vocab,
            tc.final_logit_softcapping,
            true,
        )?;
    }
    Ok(())
}

/// Extracts final logits and optional zero-sync MTP tap hidden states after GPU completion.
pub(crate) fn collect_forward_output<B: Backend>(
    logits_buf: &B::Buffer,
    tap_buf: Option<&B::Buffer>,
    num_taps: usize,
    hidden_size: usize,
    logit_rows: usize,
    eff_vocab: usize,
    visit_hidden_states: BTreeMap<String, Vec<f32>>,
) -> Result<ForwardOutput> {
    let logits: Vec<f32> = logits_buf.to_vec()?;
    let mtp_taps = if let Some(tb) = tap_buf {
        let flat: Vec<f32> = tb.to_vec()?;
        (0..num_taps)
            .map(|i| {
                flat.get(i * hidden_size..(i + 1) * hidden_size)
                    .unwrap_or(&[])
                    .to_vec()
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(ForwardOutput {
        logits,
        num_tokens: logit_rows,
        vocab_size: eff_vocab,
        visit_hidden_states,
        mtp_taps,
    })
}
