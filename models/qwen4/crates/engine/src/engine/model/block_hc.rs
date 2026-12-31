use super::prelude::*;

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_hc_block<'a, B: Backend>(
    batch: &mut B::Batch,
    pipes: &Qwen4Kernels<B>,
    hc: &GatedResidual<B>,
    h_view: B::View<'a>,
    h_alt_view: B::View<'a>,
    pending: Option<PendingInject<'_, B>>,
    normed_v: B::View<'_>,
    hc_down_v: B::View<'_>,
    hc_w_v: B::View<'_>,
    hc_up_v: B::View<'_>,
    mixed_v: B::View<'_>,
    inject_out_v: B::View<'_>,
    norm_p: HcNormParams,
    lowrank: u32,
) -> Result<B::View<'a>> {
    // Apple Silicon Split-K=4 2-launch fused HC (`clade:DES-476` P2): 36 TGs Launch 1 + 256 TGs
    // Launch 2, reusing unused `hc_up_v` as `hc_parts[S, 4, down_dim]` (f32).
    if let (LinearWeight::Raw(down_q), LinearWeight::Raw(up_q)) = (&hc.down, &hc.up)
        && pipes.can_fuse_hc_splitk4(
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            down_q.bits,
            up_q.bits,
            down_q.group_size,
            up_q.group_size,
        )
        && hc_up_v.len_bytes() >= (norm_p.s * norm_p.hc * down_q.out_dim) as usize * 4
    {
        let next_h = match pending {
            Some(PendingInject::F32(px_f32, pinj)) => {
                pipes.hc_norm_down_splitk4(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px_f32),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    norm_p,
                    lowrank,
                    true,
                    true,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            Some(PendingInject::Bf16(px, pinj)) => {
                pipes.hc_norm_down_splitk4(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    norm_p,
                    lowrank,
                    true,
                    false,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            None => {
                pipes.hc_norm_down_splitk4(
                    batch,
                    h_view,
                    h_view,
                    B::reborrow(mixed_v),
                    B::reborrow(inject_out_v),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    norm_p,
                    lowrank,
                    false,
                    false,
                    hc.emit_inject,
                )?;
                h_view
            }
        };
        batch.barrier()?;
        pipes.hc_up_mix_splitk4(
            batch,
            hc_up_v,
            normed_v,
            up_q.as_view(),
            mixed_v,
            inject_out_v,
            norm_p,
            lowrank,
            down_q.out_dim,
            hc.emit_inject,
        )?;
        batch.barrier()?;
        return Ok(next_h);
    }

    if let (LinearWeight::Raw(down_q), LinearWeight::Raw(up_q)) = (&hc.down, &hc.up)
        && pipes.can_fuse_hc_inject_norm_down(
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            down_q.bits,
            down_q.group_size,
        )
        && matches!(up_q.bits, 8 | 6 | 4)
        && hc_up_v.len_bytes() >= (norm_p.s as usize) * (lowrank as usize) * 4
    {
        // Reuse `hc_up_v` (`S * HC * D * 2` bytes, unused on the fused path) as f32 `w_silu`
        // (`S * lowrank * 4` bytes).
        let next_h = match pending {
            Some(PendingInject::F32(px_f32, pinj)) => {
                pipes.hc_inject_norm_f32_down(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px_f32),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    B::reborrow(inject_out_v),
                    norm_p,
                    lowrank,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            Some(PendingInject::Bf16(px, pinj)) => {
                pipes.hc_inject_norm_down(
                    batch,
                    h_view,
                    h_alt_view,
                    B::reborrow(px),
                    B::reborrow(pinj),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    B::reborrow(inject_out_v),
                    norm_p,
                    lowrank,
                    true,
                    hc.emit_inject,
                )?;
                h_alt_view
            }
            None => {
                pipes.hc_inject_norm_down(
                    batch,
                    h_view,
                    h_view,
                    B::reborrow(mixed_v),
                    B::reborrow(inject_out_v),
                    hc.hc_norm.view(),
                    normed_v,
                    down_q.as_view(),
                    hc_up_v,
                    B::reborrow(inject_out_v),
                    norm_p,
                    lowrank,
                    false,
                    hc.emit_inject,
                )?;
                h_view
            }
        };
        batch.barrier()?;
        pipes.hc_up_post_mix_presilu_m(
            batch,
            hc_up_v,
            normed_v,
            up_q.as_view(),
            mixed_v,
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            down_q.out_dim,
        )?;
        batch.barrier()?;
        return Ok(next_h);
    }
    let next_h = if let LinearWeight::Marlin(down_m) = &hc.down
        && norm_p.s >= 3
        && pipes.can_fuse_hc_inject_norm_down_marlin(norm_p.s, norm_p.hc, norm_p.d, down_m.bits)
    {
        let (inject_mode, px, pinj, out_h) = match pending {
            Some(PendingInject::Bf16(px, pinj)) => {
                (1_u32, B::reborrow(px), B::reborrow(pinj), h_alt_view)
            }
            Some(PendingInject::F32(px_f32, pinj)) => {
                (2_u32, B::reborrow(px_f32), B::reborrow(pinj), h_alt_view)
            }
            None => (
                0_u32,
                B::reborrow(mixed_v),
                B::reborrow(inject_out_v),
                h_view,
            ),
        };
        pipes.hc_inject_norm_down_marlin(
            batch,
            h_view,
            out_h,
            px,
            pinj,
            hc.hc_norm.view(),
            normed_v,
            down_m.as_view(),
            hc_down_v,
            norm_p,
            inject_mode,
        )?;
        batch.barrier()?;
        out_h
    } else {
        match pending {
            Some(PendingInject::Bf16(px, pinj)) => {
                pipes.hc_inject_and_norm(
                    batch,
                    h_view,
                    px,
                    pinj,
                    hc.hc_norm.view(),
                    normed_v,
                    norm_p,
                )?;
            }
            Some(PendingInject::F32(px_f32, pinj)) => {
                pipes.hc_inject_and_norm_f32(
                    batch,
                    h_view,
                    px_f32,
                    pinj,
                    hc.hc_norm.view(),
                    normed_v,
                    norm_p,
                )?;
            }
            None => {
                pipes.hc_norm(batch, h_view, hc.hc_norm.view(), normed_v, norm_p)?;
            }
        }
        batch.barrier()?;
        hc.down
            .encode_matmul(pipes, batch, normed_v, hc_down_v, norm_p.s)?;
        batch.barrier()?;
        h_view
    };
    if let LinearWeight::Marlin(up_m) = &hc.up {
        pipes.hc_up_post_mix_marlin(
            batch,
            hc_down_v,
            normed_v,
            up_m.as_view(),
            mixed_v,
            inject_out_v,
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            hc.down.out_dim(),
            hc.emit_inject,
        )?;
        batch.barrier()?;
        return Ok(next_h);
    }
    if let LinearWeight::Raw(up_q) = &hc.up {
        if pipes.can_fuse_hc_up_post_mix_m(norm_p.s, up_q.bits) {
            pipes.hc_up_post_mix_fused_m(
                batch,
                hc_down_v,
                normed_v,
                up_q.as_view(),
                mixed_v,
                inject_out_v,
                norm_p.s,
                norm_p.hc,
                norm_p.d,
                lowrank,
                hc.down.out_dim(),
                hc.emit_inject,
            )?;
            batch.barrier()?;
            return Ok(next_h);
        }
        if pipes.can_fuse_hc_up_post_mix_tc(
            norm_p.s,
            norm_p.hc,
            norm_p.d,
            lowrank,
            up_q.bits,
            up_q.group_size,
        ) {
            pipes.hc_up_post_mix_tc(
                batch,
                hc_down_v,
                normed_v,
                up_q.as_view(),
                mixed_v,
                inject_out_v,
                norm_p.s,
                norm_p.hc,
                norm_p.d,
                lowrank,
                hc.down.out_dim(),
                hc.emit_inject,
            )?;
            batch.barrier()?;
            return Ok(next_h);
        }
    }
    let mix_p = HcMixParams {
        s: norm_p.s,
        hc: norm_p.hc,
        d: norm_p.d,
        lowrank,
        down_dim: hc.down.out_dim(),
        emit_inject: u32::from(hc.emit_inject),
    };
    pipes.hc_scale_silu(batch, hc_down_v, hc_w_v, mix_p)?;
    batch.barrier()?;
    hc.up
        .encode_matmul(pipes, batch, hc_w_v, hc_up_v, norm_p.s)?;
    batch.barrier()?;
    pipes.hc_post_mix(
        batch,
        hc_up_v,
        normed_v,
        hc_down_v,
        mixed_v,
        inject_out_v,
        mix_p,
    )?;
    batch.barrier()?;
    Ok(next_h)
}
