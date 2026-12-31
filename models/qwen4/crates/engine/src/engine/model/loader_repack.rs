use super::prelude::*;

/// Performs optional on-load dense requantization, SM80+ Marlin weight repacking, MXFP4/MXFP8/W4A8
/// dense conversion, and MXFP4/3-bit routed MoE requantization across all decoder layers and
/// `final_hc`.
#[allow(clippy::too_many_lines)]
pub(super) fn repack_and_requantize_layers<B: Qwen4Backend>(
    ctx: &B,
    pipes: &Qwen4Kernels<B>,
    tc: &TextConfig,
    dense_bits: DenseBits,
    layers: &mut [Layer<B>],
    final_hc: &mut GatedResidual<B>,
) -> Result<(usize, f64)> {
    // Batch ALL ~360 dense-weight requantizations into ONE concurrent B::Batch
    // (`clade:RFC-69`, eliminating 360 synchronous GPU round-trips during cold load!).
    let compressed_count = if let Some(dense_target) = dense_bits.target_bits() {
        let mut to_compress: Vec<&mut QuantWeight<B>> = Vec::with_capacity(layers.len() * 9 + 2);
        for l in layers.iter_mut() {
            for lw in [&mut l.attn_hc.down, &mut l.attn_hc.up] {
                if let Some(raw) = lw.as_raw_mut() {
                    to_compress.push(raw);
                }
            }
            match &mut l.mixer {
                Mixer::Qsa(q) => {
                    if let Some(raw) = q.in_proj.as_raw_mut() {
                        to_compress.push(raw);
                    }
                    if let Some(raw) = q.o_proj.as_raw_mut() {
                        to_compress.push(raw);
                    }
                }
                Mixer::Gdn(g) => {
                    if let Some(raw) = g.in_proj.as_raw_mut() {
                        to_compress.push(raw);
                    }
                    if let Some(raw) = g.out_proj.as_raw_mut() {
                        to_compress.push(raw);
                    }
                }
            }
            for lw in [
                &mut l.mlp_hc.down,
                &mut l.mlp_hc.up,
                &mut l.mlp.shared_gate_up,
                &mut l.mlp.shared_down,
            ] {
                if let Some(raw) = lw.as_raw_mut() {
                    to_compress.push(raw);
                }
            }
            to_compress.push(&mut l.mlp.shared_gate);
        }
        for lw in [&mut final_hc.down, &mut final_hc.up] {
            if let Some(raw) = lw.as_raw_mut() {
                to_compress.push(raw);
            }
        }
        QuantWeight::compress_batch_in_place(ctx, pipes, &mut to_compress, dense_target)?
    } else {
        0
    };

    // SM80+ CUDA GPU-side Marlin weight repacking (layer-by-layer so raw weights drop
    // immediately after each layer's GPU repack finishes -> ~50 ms total, 0 extra VRAM!).
    let marlin_repack_ms = if pipes.has_marlin() {
        let t_repack = Instant::now();
        let can_marlin_linear = |q: &QuantWeight<B>| {
            matches!(q.bits, 4 | 8)
                && matches!(q.group_size, 64 | 128)
                && q.in_dim.is_multiple_of(64)
        };
        let repack_hc_pair = |hc: &mut GatedResidual<B>| -> Result<()> {
            let mut batch = ctx.begin_batch()?;
            let new_down = match &hc.down {
                LinearWeight::Raw(q) if can_marlin_linear(q) => {
                    Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_up = match &hc.up {
                LinearWeight::Raw(q)
                    if can_marlin_linear(q)
                        && tc.hc_count == 4
                        && tc.hidden_size.is_multiple_of(16)
                        && tc.hc_lowrank_dim.is_multiple_of(64) =>
                {
                    Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            batch.commit_and_wait()?;
            if let Some(m) = new_down {
                hc.down = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_up {
                hc.up = LinearWeight::Marlin(m);
            }
            Ok(())
        };
        for l in layers.iter_mut() {
            repack_hc_pair(&mut l.attn_hc)?;
            repack_hc_pair(&mut l.mlp_hc)?;
            let mut batch = ctx.begin_batch()?;
            let (new_in, new_out) = match &l.mixer {
                Mixer::Gdn(g) => (
                    match &g.in_proj {
                        LinearWeight::Raw(q) if can_marlin_linear(q) => {
                            Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                        }
                        _ => None,
                    },
                    match &g.out_proj {
                        LinearWeight::Raw(q) if can_marlin_linear(q) => {
                            Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                        }
                        _ => None,
                    },
                ),
                Mixer::Qsa(qsa) => (
                    match &qsa.in_proj {
                        LinearWeight::Raw(q) if can_marlin_linear(q) => {
                            Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                        }
                        _ => None,
                    },
                    match &qsa.o_proj {
                        LinearWeight::Raw(q) if can_marlin_linear(q) => {
                            Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                        }
                        _ => None,
                    },
                ),
            };
            let new_sh_gu = match &l.mlp.shared_gate_up {
                LinearWeight::Raw(q)
                    if can_marlin_linear(q)
                        && q.out_dim == tc.shared_expert_intermediate_size * 2
                        && tc.shared_expert_intermediate_size.is_multiple_of(8) =>
                {
                    let half_i = tc.shared_expert_intermediate_size;
                    let w_half = (half_i as usize) * (q.in_dim as usize) * (q.bits as usize) / 8;
                    let sb_half = (half_i as usize) * ((q.in_dim / q.group_size) as usize) * 2;
                    Some(pipes.marlin_repack_gate_up(
                        ctx,
                        &mut batch,
                        q.w_q.slice(0, w_half)?,
                        q.scales.slice(0, sb_half)?,
                        q.biases.slice(0, sb_half)?,
                        q.w_q.slice(w_half, w_half)?,
                        q.scales.slice(sb_half, sb_half)?,
                        q.biases.slice(sb_half, sb_half)?,
                        1,
                        half_i,
                        q.in_dim,
                        q.bits,
                        q.group_size,
                    )?)
                }
                _ => None,
            };
            let new_sh_down = match &l.mlp.shared_down {
                LinearWeight::Raw(q) if can_marlin_linear(q) => {
                    Some(pipes.marlin_repack_linear(ctx, &mut batch, q)?)
                }
                _ => None,
            };
            let new_routed = match &l.mlp.routed {
                MoeRoutedWeights::Raw {
                    switch_gate_w,
                    switch_gate_s,
                    switch_gate_b,
                    switch_up_w,
                    switch_up_s,
                    switch_up_b,
                    switch_down_w,
                    switch_down_s,
                    switch_down_b,
                } if tc.hidden_size.is_multiple_of(64)
                    && tc.moe_intermediate_size.is_multiple_of(64) =>
                {
                    let gu = pipes.marlin_repack_gate_up(
                        ctx,
                        &mut batch,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        tc.num_experts,
                        tc.moe_intermediate_size,
                        tc.hidden_size,
                        4,
                        64,
                    )?;
                    let down = pipes.marlin_repack_3d(
                        ctx,
                        &mut batch,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        tc.num_experts,
                        tc.hidden_size,
                        tc.moe_intermediate_size,
                        4,
                        64,
                    )?;
                    Some((gu, down))
                }
                _ => None,
            };
            batch.commit_and_wait()?;
            match &mut l.mixer {
                Mixer::Gdn(g) => {
                    if let Some(m) = new_in {
                        g.in_proj = LinearWeight::Marlin(m);
                    }
                    if let Some(m) = new_out {
                        g.out_proj = LinearWeight::Marlin(m);
                    }
                }
                Mixer::Qsa(qsa) => {
                    if let Some(m) = new_in {
                        qsa.in_proj = LinearWeight::Marlin(m);
                    }
                    if let Some(m) = new_out {
                        qsa.o_proj = LinearWeight::Marlin(m);
                    }
                }
            }
            if let Some(m) = new_sh_gu {
                l.mlp.shared_gate_up = LinearWeight::Marlin(m);
            }
            if let Some(m) = new_sh_down {
                l.mlp.shared_down = LinearWeight::Marlin(m);
            }
            if let Some((gu, down)) = new_routed {
                l.mlp.routed = MoeRoutedWeights::Marlin { gu, down };
            }
        }
        repack_hc_pair(final_hc)?;
        t_repack.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };

    // Optional on-load GPU requantization of eligible shared dense projections to OCP
    // MXFP4 / MXFP8 / Int4Row (W4A8) via `TENSA_DENSE_FORMAT=mxfp4|mxfp8|int4-row`
    // (`clade:RES-236` P0-3). Layer-by-layer so raw source buffers drop immediately with
    // zero peak-memory blowup; defaults to `MxfpFormat::Native` (lossless no-op).
    let mxfp_fmt = MxfpFormat::from_env();
    if mxfp_fmt != MxfpFormat::Native && pipes.has_mxfp() {
        let t_mx = Instant::now();
        let mut converted = 0_usize;
        for (li, l) in layers.iter_mut().enumerate() {
            let mut batch = ctx.begin_batch()?;
            let (new_in, new_out) = match &l.mixer {
                Mixer::Gdn(g) => (
                    match &g.in_proj {
                        LinearWeight::Raw(q)
                            if should_requantize_shared_tensor(
                                &format!("model.layers.{li}.linear_attn.in_proj"),
                                q.out_dim,
                                q.in_dim,
                                mxfp_fmt,
                                false,
                            ) =>
                        {
                            Some(pipes.requantize_to_mxfp(ctx, &mut batch, q, mxfp_fmt)?)
                        }
                        _ => None,
                    },
                    match &g.out_proj {
                        LinearWeight::Raw(q)
                            if should_requantize_shared_tensor(
                                &format!("model.layers.{li}.linear_attn.out_proj"),
                                q.out_dim,
                                q.in_dim,
                                mxfp_fmt,
                                false,
                            ) =>
                        {
                            Some(pipes.requantize_to_mxfp(ctx, &mut batch, q, mxfp_fmt)?)
                        }
                        _ => None,
                    },
                ),
                Mixer::Qsa(qsa) => (
                    match &qsa.in_proj {
                        LinearWeight::Raw(q)
                            if should_requantize_shared_tensor(
                                &format!("model.layers.{li}.self_attn.in_proj"),
                                q.out_dim,
                                q.in_dim,
                                mxfp_fmt,
                                false,
                            ) =>
                        {
                            Some(pipes.requantize_to_mxfp(ctx, &mut batch, q, mxfp_fmt)?)
                        }
                        _ => None,
                    },
                    match &qsa.o_proj {
                        LinearWeight::Raw(q)
                            if should_requantize_shared_tensor(
                                &format!("model.layers.{li}.self_attn.o_proj"),
                                q.out_dim,
                                q.in_dim,
                                mxfp_fmt,
                                false,
                            ) =>
                        {
                            Some(pipes.requantize_to_mxfp(ctx, &mut batch, q, mxfp_fmt)?)
                        }
                        _ => None,
                    },
                ),
            };
            let new_sh_gu = match &l.mlp.shared_gate_up {
                LinearWeight::Raw(q)
                    if should_requantize_shared_tensor(
                        &format!("model.layers.{li}.mlp.shared_expert.gate_up_proj"),
                        q.out_dim,
                        q.in_dim,
                        mxfp_fmt,
                        false,
                    ) =>
                {
                    Some(pipes.requantize_to_mxfp(ctx, &mut batch, q, mxfp_fmt)?)
                }
                _ => None,
            };
            let new_sh_down = match &l.mlp.shared_down {
                LinearWeight::Raw(q)
                    if should_requantize_shared_tensor(
                        &format!("model.layers.{li}.mlp.shared_expert.down_proj"),
                        q.out_dim,
                        q.in_dim,
                        mxfp_fmt,
                        false,
                    ) =>
                {
                    Some(pipes.requantize_to_mxfp(ctx, &mut batch, q, mxfp_fmt)?)
                }
                _ => None,
            };
            batch.commit_and_wait()?;
            match &mut l.mixer {
                Mixer::Gdn(g) => {
                    if let Some(m) = new_in {
                        g.in_proj = LinearWeight::Mxfp(m);
                        converted += 1;
                    }
                    if let Some(m) = new_out {
                        g.out_proj = LinearWeight::Mxfp(m);
                        converted += 1;
                    }
                }
                Mixer::Qsa(qsa) => {
                    if let Some(m) = new_in {
                        qsa.in_proj = LinearWeight::Mxfp(m);
                        converted += 1;
                    }
                    if let Some(m) = new_out {
                        qsa.o_proj = LinearWeight::Mxfp(m);
                        converted += 1;
                    }
                }
            }
            if let Some(m) = new_sh_gu {
                l.mlp.shared_gate_up = LinearWeight::Mxfp(m);
                converted += 1;
            }
            if let Some(m) = new_sh_down {
                l.mlp.shared_down = LinearWeight::Mxfp(m);
                converted += 1;
            }
        }
        tracing::info!(
            format = ?mxfp_fmt,
            metal41_nax = pipes.has_metal41_mxfp_nax(),
            converted_tensors = converted,
            elapsed_ms = t_mx.elapsed().as_secs_f64() * 1e3,
            "selective on-load MXFP/Int4Row shared projection requantization complete"
        );
    }

    // Optional on-load GPU requantization of routed 256-expert MoE stacks to OCP MXFP4
    // via `TENSA_MOE_FORMAT=mxfp4` (`clade:DES-474` Phase 2). Converts layer-by-layer so
    // affine source stacks drop immediately with negligible peak-RAM overhead (~380 MiB).
    let moe_mxfp4 = std::env::var("TENSA_MOE_FORMAT")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("mxfp4"));
    if moe_mxfp4 && pipes.has_mxfp() {
        let t_moe_mx = Instant::now();
        let mut moe_converted = 0_usize;
        let gu_rows = tc.num_experts * tc.moe_intermediate_size;
        let dn_rows = tc.num_experts * tc.hidden_size;
        for l in layers.iter_mut() {
            let new_routed = match &l.mlp.routed {
                MoeRoutedWeights::Raw {
                    switch_gate_w,
                    switch_gate_s,
                    switch_gate_b,
                    switch_up_w,
                    switch_up_s,
                    switch_up_b,
                    switch_down_w,
                    switch_down_s,
                    switch_down_b,
                } => {
                    let mut batch = ctx.begin_batch()?;
                    let (gw, gs) = pipes.requantize_moe_raw_to_mxfp4(
                        ctx,
                        &mut batch,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        gu_rows,
                        tc.hidden_size,
                        4,
                        64,
                    )?;
                    let (uw, us) = pipes.requantize_moe_raw_to_mxfp4(
                        ctx,
                        &mut batch,
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        gu_rows,
                        tc.hidden_size,
                        4,
                        64,
                    )?;
                    let (dw, ds) = pipes.requantize_moe_raw_to_mxfp4(
                        ctx,
                        &mut batch,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        dn_rows,
                        tc.moe_intermediate_size,
                        4,
                        64,
                    )?;
                    batch.commit_and_wait()?;
                    Some(MoeRoutedWeights::Mxfp4 {
                        switch_gate_w: gw,
                        switch_gate_s: gs,
                        switch_up_w: uw,
                        switch_up_s: us,
                        switch_down_w: dw,
                        switch_down_s: ds,
                    })
                }
                MoeRoutedWeights::Marlin { .. }
                | MoeRoutedWeights::Mxfp4 { .. }
                | MoeRoutedWeights::Raw3b { .. }
                | MoeRoutedWeights::Paged { .. }
                | MoeRoutedWeights::Gguf { .. } => None,
            };
            if let Some(m) = new_routed {
                l.mlp.routed = m;
                moe_converted += 1;
            }
        }
        tracing::info!(
            metal41_nax = pipes.has_metal41_mxfp_nax(),
            converted_layers = moe_converted,
            elapsed_ms = t_moe_mx.elapsed().as_secs_f64() * 1e3,
            "on-load OCP MXFP4 routed MoE requantization complete"
        );
    }

    // Optional on-load GPU requantization of routed 256-expert MoE stacks to 3-bit g64 via
    // `TENSA_MOE_BITS=3` (`clade:DES-477` V4-P5). Keeps shared experts, attention, GDN, PLE,
    // and `lm_head` at full precision while cutting wired GPU memory by ~3.6 GiB and active
    // routed MoE weight traffic by ~22%!
    let moe_3b = std::env::var("TENSA_MOE_BITS")
        .ok()
        .is_some_and(|v| v.trim() == "3");
    if moe_3b && !moe_mxfp4 && pipes.has_moe_3b() {
        let t_moe_3b = Instant::now();
        let mut moe_3b_converted = 0_usize;
        let gu_rows = tc.num_experts * tc.moe_intermediate_size;
        let dn_rows = tc.num_experts * tc.hidden_size;
        let gu_w_bytes = (gu_rows as usize) * (tc.hidden_size as usize) * 3 / 8;
        let gu_sb_bytes = (gu_rows as usize) * ((tc.hidden_size / 64) as usize) * 2;
        let dn_w_bytes = (dn_rows as usize) * (tc.moe_intermediate_size as usize) * 3 / 8;
        let dn_sb_bytes = (dn_rows as usize) * ((tc.moe_intermediate_size / 64) as usize) * 2;
        for l in layers.iter_mut() {
            let new_routed = match &l.mlp.routed {
                MoeRoutedWeights::Raw {
                    switch_gate_w,
                    switch_gate_s,
                    switch_gate_b,
                    switch_up_w,
                    switch_up_s,
                    switch_up_b,
                    switch_down_w,
                    switch_down_s,
                    switch_down_b,
                } => {
                    let gw = ctx.alloc_buffer(gu_w_bytes, Placement::Device)?;
                    let gs = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                    let gb = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                    let uw = ctx.alloc_buffer(gu_w_bytes, Placement::Device)?;
                    let us = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                    let ub = ctx.alloc_buffer(gu_sb_bytes, Placement::Device)?;
                    let dw = ctx.alloc_buffer(dn_w_bytes, Placement::Device)?;
                    let ds = ctx.alloc_buffer(dn_sb_bytes, Placement::Device)?;
                    let db = ctx.alloc_buffer(dn_sb_bytes, Placement::Device)?;
                    let gu_p = RequantParams {
                        n: gu_rows,
                        k: tc.hidden_size,
                        src_bits: 4,
                        src_g: 64,
                        dst_bits: 3,
                    };
                    let dn_p = RequantParams {
                        n: dn_rows,
                        k: tc.moe_intermediate_size,
                        src_bits: 4,
                        src_g: 64,
                        dst_bits: 3,
                    };
                    let mut batch = ctx.begin_concurrent_batch(true)?;
                    pipes.requantize_affine_g64(
                        &mut batch,
                        switch_gate_w.view(),
                        switch_gate_s.view(),
                        switch_gate_b.view(),
                        gw.view(),
                        gs.view(),
                        gb.view(),
                        gu_p,
                    )?;
                    pipes.requantize_affine_g64(
                        &mut batch,
                        switch_up_w.view(),
                        switch_up_s.view(),
                        switch_up_b.view(),
                        uw.view(),
                        us.view(),
                        ub.view(),
                        gu_p,
                    )?;
                    pipes.requantize_affine_g64(
                        &mut batch,
                        switch_down_w.view(),
                        switch_down_s.view(),
                        switch_down_b.view(),
                        dw.view(),
                        ds.view(),
                        db.view(),
                        dn_p,
                    )?;
                    batch.commit_and_wait()?;
                    Some(MoeRoutedWeights::Raw3b {
                        switch_gate_w: gw,
                        switch_gate_s: gs,
                        switch_gate_b: gb,
                        switch_up_w: uw,
                        switch_up_s: us,
                        switch_up_b: ub,
                        switch_down_w: dw,
                        switch_down_s: ds,
                        switch_down_b: db,
                    })
                }
                MoeRoutedWeights::Marlin { .. }
                | MoeRoutedWeights::Mxfp4 { .. }
                | MoeRoutedWeights::Raw3b { .. }
                | MoeRoutedWeights::Paged { .. }
                | MoeRoutedWeights::Gguf { .. } => None,
            };
            if let Some(m) = new_routed {
                l.mlp.routed = m;
                moe_3b_converted += 1;
            }
        }
        tracing::info!(
            converted_layers = moe_3b_converted,
            elapsed_ms = t_moe_3b.elapsed().as_secs_f64() * 1e3,
            "on-load 3-bit g64 routed MoE requantization complete (TENSA_MOE_BITS=3)"
        );
    }

    Ok((compressed_count, marlin_repack_ms))
}
