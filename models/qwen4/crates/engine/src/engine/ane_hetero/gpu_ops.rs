//! Metal GPU compute stage encoders paired with Direct ANE zero-copy surfaces:
//! Layer-1 PLE window, GDN/QSA sequence mixer cores, and 4-bit 256-expert Routed MoE + fused
//! Top-8 join & HC residual inject.

use tensa_ane::DirectZeroCopySurface;
use tensa_metal::{CommandBatch, MetalBuffer, MetalContext};
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, GdnParams, MoeParams, PleGateParams, PleHashParams,
    Qwen4Kernels,
};

use super::{
    D, GDN_IN_OC, HC, HD, QSA_IN_OC, S, SUPER_MOE_S, V,
    kernels::{HeteroPipelines, Moe1024Scratch},
};
use crate::engine::{
    EngineError, LayerCache, Result, Scratch, TextConfig,
    model::{
        Layer, Mixer, Moe, MoeRoutedWeights, Ple, PleTableRef, ResidentPleBuffers,
        encode_qsa_core_from_in_proj,
    },
};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ple_window(
    ctx: &MetalContext,
    pipes: &Qwen4Kernels<MetalContext>,
    hp: &HeteroPipelines,
    tc: &TextConfig,
    ple: &Ple<MetalContext>,
    eos_token_id: i32,
    lcache: &mut LayerCache<MetalContext>,
    scratch: &Scratch<MetalContext>,
    id_bufs: &[MetalBuffer],
    h_window: &mut [MetalBuffer],
    ane_s: usize,
    prefetched_disk: Option<(&[u16], &[i32])>,
) -> Result<()> {
    let a = &scratch.arena;
    let h_view = a.view(scratch.h_stream)?;
    let ple_emb_v = a.view(scratch.ple_emb)?;
    let ple_key_v = a.view(scratch.ple_key)?;
    let ple_val_v = a.view(scratch.ple_val)?;
    let ple_gated_v = a.view(scratch.ple_gated)?;
    let ple_cin_v = a.view(scratch.ple_conv_in)?;
    let chunk_elems = S * (ple.num_heads as usize) * (ple.head_dim as usize);
    let sub_per_unit = ane_s / S;

    for (c, id_buf) in id_bufs.iter().enumerate() {
        let u = c / sub_per_unit;
        let sub = c % sub_per_unit;
        let LayerCache::DeltaNet {
            ple_conv_state: Some(ple_cs),
            ple_ngram_tail: Some(ple_nt),
            ple_active,
            ..
        } = lcache
        else {
            return Err(EngineError::InvalidInput(
                "missing PLE cache state on PLE layer".to_owned(),
            ));
        };
        let cur_p = *ple_active;
        let nxt_p = 1 - cur_p;
        let mut b = ctx.begin_concurrent_batch(true)?;
        hp.encode_unpack_slice(&mut b, h_window[u].view(), h_view, S, HD, ane_s, sub * S)?;
        match ple.table.active_ref() {
            PleTableRef::Resident(ResidentPleBuffers {
                mults,
                head_sizes,
                head_row_offs,
                table_w,
                table_s,
                table_b,
                ..
            }) => {
                pipes.ple_hash_lookup(
                    &mut b,
                    ple_nt[cur_p].view(),
                    id_buf.view(),
                    mults.view(),
                    head_sizes.view(),
                    head_row_offs.view(),
                    table_w.view(),
                    table_s.view(),
                    table_b.view(),
                    ple_emb_v,
                    ple_nt[nxt_p].view(),
                    PleHashParams {
                        s: S as u32,
                        ngram_size: u32::try_from(tc.ngram_size).unwrap_or(3),
                        heads_per_ngram: u32::try_from(tc.heads_per_ngram).unwrap_or(8),
                        num_heads: ple.num_heads,
                        head_dim: ple.head_dim,
                        bits: ple.bits,
                        group_size: ple.group_size,
                        _pad0: 0,
                        eos_token_id: i64::from(eos_token_id),
                        weight_scale: 1.0,
                        _pad1: 0,
                    },
                )?;
            }
            PleTableRef::Disk(disk) => {
                if let Some((emb_all, new_tail)) = prefetched_disk {
                    disk.encode_upload_prefetched_chunk(
                        ctx,
                        &mut b,
                        pipes,
                        &emb_all[c * chunk_elems..(c + 1) * chunk_elems],
                        ple_emb_v,
                    )?;
                    if c + 1 == id_bufs.len() {
                        disk.write_tail_host(&mut ple_nt[nxt_p], new_tail)?;
                    }
                } else {
                    b.barrier()?;
                    let [p0, p1] = ple_nt;
                    let (nt_cur, nt_nxt) = if cur_p == 0 { (&*p0, p1) } else { (&*p1, p0) };
                    disk.encode_lookup_solo(
                        ctx,
                        &mut b,
                        pipes,
                        nt_cur,
                        nt_nxt,
                        id_buf.view(),
                        S as u32,
                        i64::from(eos_token_id),
                        ple_emb_v,
                        true,
                    )?;
                }
            }
        }
        b.barrier()?;
        pipes.qmv_or_qmm(
            &mut b,
            ple_emb_v,
            ple.key_proj.as_view(),
            ple_key_v,
            S as u32,
        )?;
        pipes.qmv_or_qmm(
            &mut b,
            ple_emb_v,
            ple.value_proj.as_view(),
            ple_val_v,
            S as u32,
        )?;
        b.barrier()?;
        pipes.ple_gate_and_conv(
            &mut b,
            ple_key_v,
            ple_val_v,
            h_view,
            ple.norm_key.view(),
            ple.norm_query.view(),
            ple.norm_conv.view(),
            ple.conv_w.view(),
            ple_cs[cur_p].view(),
            ple_cs[nxt_p].view(),
            ple_gated_v,
            ple_cin_v,
            PleGateParams {
                s: S as u32,
                hc: HC as u32,
                d: D as u32,
                conv_k: tc.ple_conv_kernel_size,
                dilation: u32::try_from(tc.ngram_size).unwrap_or(3),
                eps: tc.rms_norm_eps,
            },
        )?;
        *ple_active = nxt_p;
        b.barrier()?;
        hp.encode_pack_slice(&mut b, h_view, h_window[u].view(), S, HD, ane_s, sub * S)?;
        b.commit_and_wait()?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mixer_core_unit(
    pipes: &Qwen4Kernels<MetalContext>,
    hp: &HeteroPipelines,
    tc: &TextConfig,
    layer: &Layer<MetalContext>,
    lcache: &mut LayerCache<MetalContext>,
    gdn_state_dtype: crate::engine::GdnStateDtype,
    scratch: &Scratch<MetalContext>,
    h_src: &MetalBuffer,
    attn_out_zc: &DirectZeroCopySurface,
    mlp_in_zc: &DirectZeroCopySurface,
    ane_s: usize,
    batch: &mut CommandBatch,
) -> Result<()> {
    let a = &scratch.arena;
    let in_proj_v = a.view(scratch.in_proj_all)?;
    let attn_gated_v = a.view(scratch.attn_gated)?;
    let h1_bytes = HD * ane_s * 2;
    let inj_bytes = HC * ane_s * 2;
    let h1_inj_bytes = h1_bytes + inj_bytes;
    let sub_count = ane_s / S;

    for sub in 0..sub_count {
        if sub > 0 {
            batch.barrier()?;
        }
        let s_off = sub * S;
        match (&layer.mixer, &mut *lcache) {
            (
                Mixer::Gdn(gdn),
                LayerCache::DeltaNet {
                    conv_state,
                    conv_active,
                    recurrent_state,
                    ..
                },
            ) => {
                let in_proj_zc = attn_out_zc
                    .metal_buffer()
                    .slice(inj_bytes, GDN_IN_OC * ane_s * 2)?;
                hp.encode_unpack_slice(batch, in_proj_zc, in_proj_v, S, GDN_IN_OC, ane_s, s_off)?;
                if sub == 0 {
                    // Overlap copying untouched `h1` from `h_window` + `inj_attn` from `attn_out`
                    // into `mlp_in_zc` while `in_proj` unpacks!
                    hp.encode_copy_bytes(
                        batch,
                        h_src.view(),
                        mlp_in_zc.metal_buffer().slice(0, h1_bytes)?,
                        h1_bytes,
                    )?;
                    hp.encode_copy_bytes(
                        batch,
                        attn_out_zc.metal_buffer().slice(0, inj_bytes)?,
                        mlp_in_zc.metal_buffer().slice(h1_bytes, inj_bytes)?,
                        inj_bytes,
                    )?;
                }
                batch.barrier()?;
                let cur_c = *conv_active;
                let nxt_c = 1 - cur_c;
                let gdn_p = GdnParams {
                    s: S as u32,
                    hk: tc.linear_num_key_heads,
                    hv: tc.linear_num_value_heads,
                    d: tc.linear_key_head_dim,
                    conv_k: tc.linear_conv_kernel_dim,
                    in_stride: gdn.in_proj.out_dim(),
                    z_off: gdn.splits[0],
                    b_off: gdn.splits[1],
                    a_off: gdn.splits[2],
                    use_sigmoid: u32::from(tc.gdn_use_sigmoid()),
                    eps: tc.rms_norm_eps,
                };
                if gdn_state_dtype.is_compact() {
                    pipes.gdn_pre_gbeta(
                        batch,
                        in_proj_v,
                        conv_state[cur_c].view(),
                        conv_state[nxt_c].view(),
                        gdn.conv_w.view(),
                        gdn.a_log.view(),
                        gdn.dt_bias.view(),
                        a.view(scratch.q_buf)?,
                        a.view(scratch.k_buf)?,
                        a.view(scratch.v_buf)?,
                        a.view(scratch.g_buf)?,
                        a.view(scratch.beta_buf)?,
                        gdn_p,
                    )?;
                    batch.barrier()?;
                    pipes.gdn_step_only_typed(
                        batch,
                        a.view(scratch.q_buf)?,
                        a.view(scratch.k_buf)?,
                        a.view(scratch.v_buf)?,
                        a.view(scratch.g_buf)?,
                        a.view(scratch.beta_buf)?,
                        recurrent_state.view(),
                        a.view(scratch.gdn_y)?,
                        recurrent_state.view(),
                        gdn_p,
                        gdn_state_dtype.storage_mode(),
                    )?;
                    batch.barrier()?;
                    pipes.gdn_norm_gated(
                        batch,
                        a.view(scratch.gdn_y)?,
                        in_proj_v,
                        gdn.norm_w.view(),
                        attn_gated_v,
                        gdn_p,
                    )?;
                } else {
                    pipes.gdn_core(
                        batch,
                        in_proj_v,
                        conv_state[cur_c].view(),
                        conv_state[nxt_c].view(),
                        gdn.conv_w.view(),
                        gdn.a_log.view(),
                        gdn.dt_bias.view(),
                        gdn.norm_w.view(),
                        recurrent_state.view(),
                        recurrent_state.view(),
                        a.view(scratch.q_buf)?,
                        a.view(scratch.k_buf)?,
                        a.view(scratch.v_buf)?,
                        a.view(scratch.g_buf)?,
                        a.view(scratch.beta_buf)?,
                        a.view(scratch.gdn_y)?,
                        attn_gated_v,
                        gdn_p,
                    )?;
                }
                *conv_active = nxt_c;
            }
            (Mixer::Qsa(qsa), qcache) => {
                let in_proj_zc = attn_out_zc
                    .metal_buffer()
                    .slice(inj_bytes, QSA_IN_OC * ane_s * 2)?;
                hp.encode_unpack_slice(batch, in_proj_zc, in_proj_v, S, QSA_IN_OC, ane_s, s_off)?;
                if sub == 0 {
                    hp.encode_copy_bytes(
                        batch,
                        h_src.view(),
                        mlp_in_zc.metal_buffer().slice(0, h1_bytes)?,
                        h1_bytes,
                    )?;
                    hp.encode_copy_bytes(
                        batch,
                        attn_out_zc.metal_buffer().slice(0, inj_bytes)?,
                        mlp_in_zc.metal_buffer().slice(h1_bytes, inj_bytes)?,
                        inj_bytes,
                    )?;
                }
                batch.barrier()?;
                encode_qsa_core_from_in_proj(batch, pipes, tc, qsa, qcache, scratch, S as u32)?;
            }
            _ => {
                return Err(EngineError::InvalidInput(
                    "mismatched layer mixer and cache slot in hetero prefill".to_owned(),
                ));
            }
        }
        batch.barrier()?;
        let gated_dst = mlp_in_zc
            .metal_buffer()
            .slice(h1_inj_bytes, V * ane_s * 2)?;
        hp.encode_pack_slice(batch, attn_gated_v, gated_dst, S, V, ane_s, s_off)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_mixer_core_pair(
    pipes: &Qwen4Kernels<MetalContext>,
    hp: &HeteroPipelines,
    tc: &TextConfig,
    layer: &Layer<MetalContext>,
    lcache: &mut LayerCache<MetalContext>,
    gdn_state_dtype: crate::engine::GdnStateDtype,
    scratch: &Scratch<MetalContext>,
    h_src_pair: [&MetalBuffer; 2],
    attn_out_pair: [&DirectZeroCopySurface; 2],
    mlp_in_pair: [&DirectZeroCopySurface; 2],
    batch: &mut CommandBatch,
) -> Result<()> {
    encode_mixer_core_unit(
        pipes,
        hp,
        tc,
        layer,
        lcache,
        gdn_state_dtype,
        scratch,
        h_src_pair[0],
        attn_out_pair[0],
        mlp_in_pair[0],
        S,
        batch,
    )?;
    batch.barrier()?;
    encode_mixer_core_unit(
        pipes,
        hp,
        tc,
        layer,
        lcache,
        gdn_state_dtype,
        scratch,
        h_src_pair[1],
        attn_out_pair[1],
        mlp_in_pair[1],
        S,
        batch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_routed_moe_super1024_join_inject(
    pipes: &Qwen4Kernels<MetalContext>,
    hp: &HeteroPipelines,
    tc: &TextConfig,
    mlp: &Moe<MetalContext>,
    moe1024: &Moe1024Scratch,
    mlp_out_pair: [&DirectZeroCopySurface; 2],
    h_dst_pair: [&MetalBuffer; 2],
    batch: &mut CommandBatch,
) -> Result<()> {
    let MoeRoutedWeights::Raw {
        switch_gate_w,
        switch_gate_s,
        switch_gate_b,
        switch_up_w,
        switch_up_s,
        switch_up_b,
        switch_down_w,
        switch_down_s,
        switch_down_b,
    } = &mlp.routed
    else {
        return Err(EngineError::InvalidInput(
            "hetero prefill requires Raw 4-bit routed MoE weights".to_owned(),
        ));
    };

    let h2_bytes = HD * S * 2;
    let inj_bytes = HC * S * 2;
    let d_bytes = D * S * 2;
    let slot_chunk_bytes = S * (tc.num_experts_per_tok as usize) * D * 2;

    // Unpack both chunks' `mixed_mlp` [D, 512] FP16 -> contiguous [1024, D] BF16 in parallel!
    for (j, mlp_out) in mlp_out_pair.iter().enumerate() {
        let mixed_zc = mlp_out
            .metal_buffer()
            .slice(h2_bytes + inj_bytes, d_bytes)?;
        let mixed_dst = moe1024.mixed.slice(j * d_bytes, d_bytes)?;
        hp.encode_unpack_slice(batch, mixed_zc, mixed_dst, S, D, S, 0)?;
    }
    batch.barrier()?;

    let p = MoeParams {
        s: SUPER_MOE_S as u32,
        d: tc.hidden_size,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };
    let mixed_v = moe1024.mixed.view();
    let logits_v = moe1024.logits.view();
    let ids_v = moe1024.top_idx.view();
    let scores_v = moe1024.top_w.view();
    let slots_v = moe1024.expert_out.view();

    if pipes.can_fuse_moe_router_topk(p) {
        pipes.moe_router_topk(
            batch,
            mixed_v,
            mlp.gate_w.view(),
            logits_v,
            ids_v,
            scores_v,
            p,
        )?;
    } else {
        pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), logits_v, p)?;
        batch.barrier()?;
        pipes.moe_topk8(batch, logits_v, ids_v, scores_v, p)?;
    }
    batch.barrier()?;
    pipes.moe_grouped_routed_4b(
        batch,
        mixed_v,
        ids_v,
        scores_v,
        switch_gate_w.view(),
        switch_gate_s.view(),
        switch_gate_b.view(),
        switch_up_w.view(),
        switch_up_s.view(),
        switch_up_b.view(),
        switch_down_w.view(),
        switch_down_s.view(),
        switch_down_b.view(),
        moe1024.offsets.view(),
        moe1024.sorted_slots.view(),
        moe1024.inter.view(),
        slots_v,
        p,
    )?;
    batch.barrier()?;

    // Fused join+shared+HC-inject for BOTH chunks concurrently (disjoint output `h_window`
    // buffers).
    for j in 0..2 {
        let h2_zc = mlp_out_pair[j].metal_buffer().slice(0, h2_bytes)?;
        let inj_zc = mlp_out_pair[j].metal_buffer().slice(h2_bytes, inj_bytes)?;
        let shared_zc = mlp_out_pair[j]
            .metal_buffer()
            .slice(h2_bytes + inj_bytes + d_bytes, d_bytes)?;
        let chunk_slots = moe1024
            .expert_out
            .slice(j * slot_chunk_bytes, slot_chunk_bytes)?;
        hp.encode_join_hc_inject(
            batch,
            h2_zc,
            inj_zc,
            shared_zc,
            chunk_slots,
            h_dst_pair[j].view(),
            S,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_routed_moe_join_inject(
    pipes: &Qwen4Kernels<MetalContext>,
    hp: &HeteroPipelines,
    tc: &TextConfig,
    mlp: &Moe<MetalContext>,
    scratch: &Scratch<MetalContext>,
    moe1024: &Moe1024Scratch,
    mlp_out_zc: &DirectZeroCopySurface,
    h_dst: &MetalBuffer,
    ane_s: usize,
    batch: &mut CommandBatch,
) -> Result<()> {
    let MoeRoutedWeights::Raw {
        switch_gate_w,
        switch_gate_s,
        switch_gate_b,
        switch_up_w,
        switch_up_s,
        switch_up_b,
        switch_down_w,
        switch_down_s,
        switch_down_b,
    } = &mlp.routed
    else {
        return Err(EngineError::InvalidInput(
            "hetero prefill requires Raw 4-bit routed MoE weights".to_owned(),
        ));
    };
    let a = &scratch.arena;
    let (mixed_v, logits_v, ids_v, scores_v, offsets_v, sorted_v, inter_v, slots_v) =
        if ane_s == SUPER_MOE_S {
            (
                moe1024.mixed.view(),
                moe1024.logits.view(),
                moe1024.top_idx.view(),
                moe1024.top_w.view(),
                moe1024.offsets.view(),
                moe1024.sorted_slots.view(),
                moe1024.inter.view(),
                moe1024.expert_out.view(),
            )
        } else {
            (
                a.view(scratch.mixed_in)?,
                a.view(scratch.moe_logits)?,
                a.view(scratch.moe_top_idx)?,
                a.view(scratch.moe_top_w)?,
                a.view(scratch.moe_expert_offsets)?,
                a.view(scratch.moe_sorted_slots)?,
                a.view(scratch.moe_inter)?,
                a.view(scratch.moe_expert_out)?,
            )
        };

    let h2_bytes = HD * ane_s * 2;
    let inj_bytes = HC * ane_s * 2;
    let d_bytes = D * ane_s * 2;
    let h2_zc = mlp_out_zc.metal_buffer().slice(0, h2_bytes)?;
    let inj_zc = mlp_out_zc.metal_buffer().slice(h2_bytes, inj_bytes)?;
    let mixed_zc = mlp_out_zc
        .metal_buffer()
        .slice(h2_bytes + inj_bytes, d_bytes)?;
    let shared_zc = mlp_out_zc
        .metal_buffer()
        .slice(h2_bytes + inj_bytes + d_bytes, d_bytes)?;

    hp.encode_unpack_slice(batch, mixed_zc, mixed_v, ane_s, D, ane_s, 0)?;
    batch.barrier()?;

    let p = MoeParams {
        s: ane_s as u32,
        d: tc.hidden_size,
        i: tc.moe_intermediate_size,
        e: tc.num_experts,
        top_k: tc.num_experts_per_tok,
        g: 64,
    };
    if pipes.can_fuse_moe_router_topk(p) {
        pipes.moe_router_topk(
            batch,
            mixed_v,
            mlp.gate_w.view(),
            logits_v,
            ids_v,
            scores_v,
            p,
        )?;
    } else {
        pipes.moe_router_mv(batch, mixed_v, mlp.gate_w.view(), logits_v, p)?;
        batch.barrier()?;
        pipes.moe_topk8(batch, logits_v, ids_v, scores_v, p)?;
    }
    batch.barrier()?;
    pipes.moe_grouped_routed_4b(
        batch,
        mixed_v,
        ids_v,
        scores_v,
        switch_gate_w.view(),
        switch_gate_s.view(),
        switch_gate_b.view(),
        switch_up_w.view(),
        switch_up_s.view(),
        switch_up_b.view(),
        switch_down_w.view(),
        switch_down_s.view(),
        switch_down_b.view(),
        offsets_v,
        sorted_v,
        inter_v,
        slots_v,
        p,
    )?;
    batch.barrier()?;
    hp.encode_join_hc_inject(
        batch,
        h2_zc,
        inj_zc,
        shared_zc,
        slots_v,
        h_dst.view(),
        ane_s,
    )
}
