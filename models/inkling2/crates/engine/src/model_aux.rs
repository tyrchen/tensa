//! Auxiliary output types, checked scratch allocation, and MessageGate helper for
//! [`crate::model::Inkling2Model`].

use std::collections::BTreeMap;

use tensa_core::{Backend, DeviceBuffer, Placement};
use tensa_ops::{
    KvHadamardParams, KvRotQuant4bParams, QkL2ClipLogScaleParams, SharedKvRotOps, SharedNvfpOps,
};

use crate::{
    cache::{KV_PAGE_SIZE, KvSlot, LoopedStateCache},
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    fa_kernels::{
        InkKvAppendPagedParams, InkRelBiasFaParams, Inkling2FaKernels, MAX_FA_SPLITS,
        choose_decode_splits,
    },
    kernels::{
        InkDynamicSConvParams, InkMsgGateParams, InkRmsNormParams, InkStaticSConvParams,
        Inkling2Kernels,
    },
    schedule::{CacheSlotIdx, PhysLayerIdx},
    weights::{Inkling2WeightBackend, LayerKvSConv, LinearTag},
};

/// Forward pass output containing final unpadded logits and optional per-visit diagnostics.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ForwardOutput {
    /// Final token logits after softcap & unpadded slice (`[num_tokens, vocab_size]` FP32).
    pub logits: Vec<f32>,
    /// Number of logit rows returned (`T` for `forward_tokens`, `1` for
    /// `forward_tokens_last_logits`).
    pub num_tokens: usize,
    /// Effective active vocabulary size (`unpadded_vocab_size`).
    pub vocab_size: usize,
    /// Optional per-visit last-token hidden states (`visit_{v}_p{phys}_s{slot}` -> `[D]`) for
    /// layerwise conformance testing.
    pub visit_hidden_states: BTreeMap<String, Vec<f32>>,
    /// Optional last-token FP32 hidden states (`[D]` each) captured at MTP `target_layer_ids`
    /// without per-layer GPU synchronization (`clade:PLAN-121` Phase 4.1).
    pub mtp_taps: Vec<Vec<f32>>,
}

impl ForwardOutput {
    /// Returns the `row`-th token's logit slice (`[vocab_size]`) when all-token logits were
    /// computed (`row < num_tokens`).
    #[must_use]
    pub fn row_logits(&self, row: usize) -> &[f32] {
        if row >= self.num_tokens {
            return &[];
        }
        let start = row * self.vocab_size;
        self.logits
            .get(start..start + self.vocab_size)
            .unwrap_or(&[])
    }

    /// Computes greedy argmax token ID over the `row`-th token's finite logits.
    #[must_use]
    pub fn greedy_token_at(&self, row: usize) -> Option<u32> {
        self.row_logits(row)
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
    }
    /// Returns the last token's logit slice (`[vocab_size]`).
    #[must_use]
    pub fn last_logits(&self) -> &[f32] {
        let start = self.num_tokens.saturating_sub(1) * self.vocab_size;
        self.logits
            .get(start..start + self.vocab_size)
            .unwrap_or(&[])
    }

    /// Computes greedy argmax token ID over the last token's finite logits.
    #[must_use]
    pub fn greedy_next_token(&self) -> Option<u32> {
        self.last_logits()
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
    }
}

/// Checked byte-size multiplication helper preventing silent overflow on scratch allocations.
pub(crate) fn checked_size(dims: &[usize]) -> Result<usize> {
    let mut acc = 1usize;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| Inkling2Error::InvalidArgs("scratch buffer size overflow".to_owned()))?;
    }
    Ok(acc)
}

/// Per-call activation scratch buffers for [`crate::model::Inkling2Model`].
pub(crate) struct ForwardScratch<B: Backend> {
    pub cur_bf16: B::Buffer,
    pub cur_f32: B::Buffer,
    pub block_res_f32: B::Buffer,
    pub mid_f32: B::Buffer,
    pub blocks_buf: B::Buffer,
    pub prelude_cur: B::Buffer,
    pub prelude_blocks: B::Buffer,
    pub prev_bank_blocks: B::Buffer,
    pub prev_bank_out: B::Buffer,
    pub attn_mix_f32: B::Buffer,
    pub msgs_f32: B::Buffer,
    pub mg_cat_bf16: B::Buffer,
    pub mg_z_f32: B::Buffer,
    pub mg_fg_f32: B::Buffer,
    pub mg_gain_f32: B::Buffer,
    pub hq_f32: B::Buffer,
    pub hk_f32: B::Buffer,
    pub hv_f32: B::Buffer,
    pub hq_bf16: B::Buffer,
    pub hk_bf16: B::Buffer,
    pub hv_bf16: B::Buffer,
    pub q_buf: B::Buffer,
    pub q_rot_buf: B::Buffer,
    pub k_raw: B::Buffer,
    pub k_conv: B::Buffer,
    pub v_raw: B::Buffer,
    pub v_conv: B::Buffer,
    pub r_buf: B::Buffer,
    pub sink_f32: B::Buffer,
    pub dyn_w_f32: B::Buffer,
    pub attn_out_bf16: B::Buffer,
    pub fa_partial_o: B::Buffer,
    pub fa_partial_m: B::Buffer,
    pub fa_partial_l: B::Buffer,
    pub gate_bf16: B::Buffer,
    pub wo_bf16: B::Buffer,
    pub delta_f32: B::Buffer,
    pub router_logits: B::Buffer,
    pub topk_idx: B::Buffer,
    pub topk_w: B::Buffer,
    pub moe_inter: B::Buffer,
    pub moe_bf16: B::Buffer,
    pub logits_buf: B::Buffer,
    pub block_stride_bytes: usize,
    pub logit_rows: usize,
}

impl<B: Backend> ForwardScratch<B> {
    pub(crate) fn allocate(
        dev: &B,
        tc: &Inkling2TextConfig,
        t_len: usize,
        max_blocks: usize,
        last_logits_only: bool,
    ) -> Result<Self> {
        let d = tc.hidden_size;
        let q_dim = checked_size(&[tc.num_attention_heads, tc.head_dim])?;
        let kv_dim = checked_size(&[tc.num_key_value_heads, tc.head_dim])?;
        let rel_dim = checked_size(&[tc.num_attention_heads, tc.d_rel])?;
        let eff_vocab = tc.effective_vocab_size();
        let logit_rows = if last_logits_only { 1 } else { t_len };

        // Guard softcap element count against u32 overflow
        let logit_elems = checked_size(&[logit_rows, eff_vocab])?;
        if u32::try_from(logit_elems).is_err() {
            return Err(Inkling2Error::InvalidArgs(format!(
                "logit tensor element count {logit_elems} ({logit_rows} x {eff_vocab}) exceeds \
                 u32::MAX; use forward_tokens_last_logits for long prefills"
            )));
        }

        let td_bf16 = checked_size(&[t_len, d, 2])?;
        let td_f32 = checked_size(&[t_len, d, 4])?;
        let stack_bytes = checked_size(&[max_blocks, td_f32])?;
        let tq_bf16 = checked_size(&[t_len, q_dim, 2])?;
        let tkv_bf16 = checked_size(&[t_len, kv_dim, 2])?;

        Ok(Self {
            cur_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Host)?,
            cur_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Host)?,
            block_res_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            mid_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            blocks_buf: dev.alloc_zeroed_buffer(stack_bytes, Placement::Device)?,
            prelude_cur: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            prelude_blocks: dev.alloc_zeroed_buffer(stack_bytes, Placement::Device)?,
            prev_bank_blocks: dev.alloc_zeroed_buffer(stack_bytes, Placement::Device)?,
            prev_bank_out: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            attn_mix_f32: dev
                .alloc_zeroed_buffer(checked_size(&[3, td_f32])?, Placement::Device)?,
            msgs_f32: dev.alloc_zeroed_buffer(checked_size(&[4, td_f32])?, Placement::Device)?,
            mg_cat_bf16: dev
                .alloc_zeroed_buffer(checked_size(&[2, td_bf16])?, Placement::Device)?,
            mg_z_f32: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.loop_config.gate_rank, 4])?,
                Placement::Device,
            )?,
            mg_fg_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            mg_gain_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hq_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hk_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hv_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            hq_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            hk_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            hv_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            q_buf: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            q_rot_buf: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            k_raw: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            k_conv: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            v_raw: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            v_conv: dev.alloc_zeroed_buffer(tkv_bf16, Placement::Device)?,
            r_buf: dev
                .alloc_zeroed_buffer(checked_size(&[t_len, rel_dim, 2])?, Placement::Device)?,
            sink_f32: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_attention_heads, 4])?,
                Placement::Device,
            )?,
            dyn_w_f32: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_key_value_heads, tc.sconv_kernel_size, 4])?,
                Placement::Device,
            )?,
            attn_out_bf16: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            fa_partial_o: dev.alloc_zeroed_buffer(
                checked_size(&[tc.num_attention_heads, MAX_FA_SPLITS, tc.head_dim, 4])?,
                Placement::Device,
            )?,
            fa_partial_m: dev.alloc_zeroed_buffer(
                checked_size(&[tc.num_attention_heads, MAX_FA_SPLITS, 4])?,
                Placement::Device,
            )?,
            fa_partial_l: dev.alloc_zeroed_buffer(
                checked_size(&[tc.num_attention_heads, MAX_FA_SPLITS, 4])?,
                Placement::Device,
            )?,
            gate_bf16: dev.alloc_zeroed_buffer(tq_bf16, Placement::Device)?,
            wo_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            delta_f32: dev.alloc_zeroed_buffer(td_f32, Placement::Device)?,
            router_logits: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.n_routed_experts, 4])?,
                Placement::Device,
            )?,
            topk_idx: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_experts_per_tok, 4])?,
                Placement::Device,
            )?,
            topk_w: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_experts_per_tok, 4])?,
                Placement::Device,
            )?,
            moe_inter: dev.alloc_zeroed_buffer(
                checked_size(&[t_len, tc.num_experts_per_tok, tc.intermediate_size, 2])?,
                Placement::Device,
            )?,
            moe_bf16: dev.alloc_zeroed_buffer(td_bf16, Placement::Device)?,
            logits_buf: dev
                .alloc_zeroed_buffer(checked_size(&[logit_elems, 4])?, Placement::Host)?,
            block_stride_bytes: td_f32,
            logit_rows,
        })
    }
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
