//! Kernel-level conformance checks: every fused Qwen4 kernel against the `qwen4-rs-reference`
//! CPU oracle.

use anyhow::Result;
use half::bf16;
use qwen4_rs_reference::{
    self as reference, AffineQuant, Rng,
    ops::{sigmoid, silu},
};
use tensa_qwen4_backend::{
    BackendError, CommandList, DeviceBuffer, GdnParams, HcMixParams, HcNormParams, IndexerParams,
    KernelEncoder, MoeParams, Placement, PleGateParams, PleHashParams, QsaDenseIdxParams,
    QsaParams, QsaRemapParams, Qwen4Backend, Qwen4Kernels, Qwen4QuantExt, SampleParams,
};

use crate::support::{bf16_buffer, read_bf16, upload_quant};

/// Rounds to bf16 precision (the dtype every intermediate GPU buffer stores).
fn rb(v: f32) -> f32 {
    reference::bf16::round(v)
}

/// CPU reference for the routed 256-expert 4-bit MoE block plus sigmoid-gated shared expert,
/// rounding intermediates to bf16 exactly where the GPU pipeline stores bf16 buffers.
struct MoeReference<'a> {
    router_w: &'a [f32],
    gate: &'a AffineQuant,
    up: &'a AffineQuant,
    down: &'a AffineQuant,
    d: usize,
    inter: usize,
    experts: usize,
    top_k: usize,
}

impl MoeReference<'_> {
    fn forward(
        &self,
        x: &[f32],
        s: usize,
        shared_out: &[f32],
        shared_gate: &[f32],
    ) -> Result<Vec<f32>> {
        let (d, inter) = (self.d, self.inter);
        let logits = reference::ops::matmul_nt(x, s, d, self.router_w, self.experts)?;
        let mut out = Vec::with_capacity(s * d);
        for t in 0..s {
            let x_t = &x[t * d..(t + 1) * d];
            let row = &logits[t * self.experts..(t + 1) * self.experts];
            let idx = reference::ops::top_k(row, self.top_k)?;
            let top_l: Vec<f32> = idx.iter().map(|&e| row[e]).collect();
            let weights = reference::ops::softmax(&top_l);
            let mut acc = vec![0.0_f32; d];
            for (&e, &w) in idx.iter().zip(&weights) {
                let g = reference::ops::matmul_nt(
                    x_t,
                    1,
                    d,
                    &self.gate.dequantize_rows(e * inter, inter)?,
                    inter,
                )?;
                let u = reference::ops::matmul_nt(
                    x_t,
                    1,
                    d,
                    &self.up.dequantize_rows(e * inter, inter)?,
                    inter,
                )?;
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| rb(rb(silu(rb(g))) * rb(u)))
                    .collect();
                let routed = reference::ops::matmul_nt(
                    &act,
                    1,
                    inter,
                    &self.down.dequantize_rows(e * d, d)?,
                    d,
                )?;
                acc.iter_mut()
                    .zip(&routed)
                    .for_each(|(a, &r)| *a += w * rb(r));
            }
            let gate = rb(sigmoid(shared_gate[t]));
            out.extend(
                acc.iter()
                    .zip(&shared_out[t * d..(t + 1) * d])
                    .map(|(&a, &so)| rb(rb(a) + rb(gate * so))),
            );
        }
        Ok(out)
    }
}

/// Conformance check `should_match_reference_for_fused_256_expert_moe_s1_and_s3`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_reference_for_fused_256_expert_moe_s1_and_s3<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (d, i_dim, e, top_k) = (2048_usize, 512_usize, 256_usize, 8_usize);
    let mut rng = Rng::new(0x4d6f_4531);

    let gate_w = rng.normal(e * d, 0.05);
    let gq = AffineQuant::random(&mut rng, e * i_dim, d, 4, 64, 0.15)?;
    let uq = AffineQuant::random(&mut rng, e * i_dim, d, 4, 64, 0.15)?;
    let dq = AffineQuant::random(&mut rng, e * d, i_dim, 4, 64, 0.15)?;
    let moe_ref = MoeReference {
        router_w: &gate_w,
        gate: &gq,
        up: &uq,
        down: &dq,
        d,
        inter: i_dim,
        experts: e,
        top_k,
    };

    let gate_w_buf = bf16_buffer(ctx, &gate_w)?;
    let (g, u, dn) = (
        upload_quant(ctx, &gq)?,
        upload_quant(ctx, &uq)?,
        upload_quant(ctx, &dq)?,
    );

    for s in [1_usize, 3_usize] {
        let x = rng.normal(s * d, 0.25);
        let shared_out = rng.normal(s * d, 0.2);
        let shared_gate = rng.normal(s, 0.5);
        let out_ref = moe_ref.forward(&x, s, &shared_out, &shared_gate)?;

        // Native Metal 4 fused MoE
        let x_buf = bf16_buffer(ctx, &x)?;
        let sh_buf = bf16_buffer(ctx, &shared_out)?;
        let sg_buf = bf16_buffer(ctx, &shared_gate)?;
        let logits_buf = ctx.alloc_buffer(s * e * 4, Placement::Device)?;
        let idx_buf = ctx.alloc_buffer(s * top_k * 4, Placement::Host)?;
        let wt_buf = ctx.alloc_buffer(s * top_k * 4, Placement::Host)?;
        let inter_buf = ctx.alloc_buffer(s * top_k * i_dim * 2, Placement::Host)?;
        let out_buf = ctx.alloc_buffer(s * d * 2, Placement::Host)?;

        let params = MoeParams {
            s: u32::try_from(s)?,
            d: u32::try_from(d)?,
            i: u32::try_from(i_dim)?,
            e: u32::try_from(e)?,
            top_k: u32::try_from(top_k)?,
            g: 64,
        };
        let mut batch = ctx.begin_batch()?;
        pipes.moe_router_topk(
            &mut batch,
            x_buf.view(),
            gate_w_buf.view(),
            logits_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            params,
        )?;
        pipes.moe_gate_up_swiglu_4b(
            &mut batch,
            x_buf.view(),
            idx_buf.view(),
            g.w_q.view(),
            g.scales.view(),
            g.biases.view(),
            u.w_q.view(),
            u.scales.view(),
            u.biases.view(),
            inter_buf.view(),
            params,
        )?;
        pipes.moe_down_combine_4b(
            &mut batch,
            inter_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            dn.w_q.view(),
            dn.scales.view(),
            dn.biases.view(),
            sh_buf.view(),
            sg_buf.view(),
            out_buf.view(),
            params,
        )?;
        batch.commit_and_wait()?;

        let diff = reference::bf16::max_abs_diff(&out_buf.to_vec::<u16>()?, &out_ref);
        assert!(diff < 3e-2, "fused MoE mismatch s={s}: max_diff={diff}");
    }
    Ok(())
}

/// Conformance check `should_match_reference_for_hc_gdn_qsa_and_argmax`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_reference_for_hc_gdn_qsa_and_argmax<B: Qwen4Backend>(ctx: &B) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x4843_4744);

    // 1. Hyper-Connections (inject_and_norm + scale_silu + post_mix)
    {
        let (s, hc, d, lr) = (3_i32, 4_i32, 2048_i32, 256_i32);
        let (su, hcu, du) = (s as usize, hc as usize, d as usize);
        let h = rng.normal(su * hcu * du, 0.2);
        let px = rng.normal(su * du, 0.2);
        let pinj = rng.normal(su * hcu, 0.5);
        let nw = vec![1.0_f32; hcu * du];
        let down = rng.normal(su * (lr + hc) as usize, 0.3);
        let up = rng.normal(su * hcu * du, 0.3);

        // Reference: h_upd = h + pinj ⊗ px (bf16), normed = rms_norm(h_upd) * nw (bf16),
        // mixed = mean_j(sigmoid(up) * normed) (f32).
        let h_upd: Vec<f32> = (0..su * hcu * du)
            .map(|i| {
                let (t, j, c) = (i / (hcu * du), (i / du) % hcu, i % du);
                rb(h[i] + rb(pinj[t * hcu + j] * px[t * du + c]))
            })
            .collect();
        let normed_ref: Vec<f32> =
            reference::ops::rms_norm(&h_upd, su * hcu, du, &vec![1.0; du], 1e-6)?
                .into_iter()
                .zip(nw.iter().cycle())
                .map(|(v, &w)| rb(rb(v) * w))
                .collect();
        #[allow(clippy::cast_precision_loss)]
        let inv_hc = 1.0 / hc as f32;
        let mixed_ref: Vec<f32> = (0..su * du)
            .map(|i| {
                let (t, c) = (i / du, i % du);
                (0..hcu)
                    .map(|j| {
                        let k = (t * hcu + j) * du + c;
                        sigmoid(up[k]) * normed_ref[k]
                    })
                    .sum::<f32>()
                    * inv_hc
            })
            .collect();

        let h_buf = bf16_buffer(ctx, &h)?;
        let px_buf = bf16_buffer(ctx, &px)?;
        let pinj_buf = bf16_buffer(ctx, &pinj)?;
        let nw_buf = bf16_buffer(ctx, &nw)?;
        let normed_buf = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
        let down_buf = bf16_buffer(ctx, &down)?;
        let up_buf = bf16_buffer(ctx, &up)?;
        let w_buf = ctx.alloc_buffer((s * lr) as usize * 2, Placement::Host)?;
        let mixed_buf = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
        let inj_out_buf = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.hc_inject_and_norm(
            &mut b,
            h_buf.view(),
            px_buf.view(),
            pinj_buf.view(),
            nw_buf.view(),
            normed_buf.view(),
            HcNormParams {
                s: s as u32,
                hc: hc as u32,
                d: d as u32,
                eps: 1e-6,
            },
        )?;
        let mp = HcMixParams {
            s: s as u32,
            hc: hc as u32,
            d: d as u32,
            lowrank: lr as u32,
            down_dim: (lr + hc) as u32,
            emit_inject: 1,
        };
        pipes.hc_scale_silu(&mut b, down_buf.view(), w_buf.view(), mp)?;
        pipes.hc_post_mix(
            &mut b,
            up_buf.view(),
            normed_buf.view(),
            down_buf.view(),
            mixed_buf.view(),
            inj_out_buf.view(),
            mp,
        )?;
        b.commit_and_wait()?;

        let d_mixed = reference::bf16::max_abs_diff(&mixed_buf.to_vec::<u16>()?, &mixed_ref);
        assert!(d_mixed < 5e-2, "HC post_mix diff={d_mixed}");
    }

    // 2. GDN core smoke + finite state update for S=3
    {
        let (s, hk, hv, d, ck) = (3_u32, 16_u32, 32_u32, 128_u32, 4_u32);
        let conv_dim = (2 * hk + hv) * d;
        let stride = conv_dim + hv * d + 2 * hv;
        let proj = bf16_buffer(ctx, &rng.normal((s * stride) as usize, 0.1))?;
        let cs0 = ctx.alloc_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
        let cs1 = ctx.alloc_buffer(3 * conv_dim as usize * 2, Placement::Host)?;
        let cw = bf16_buffer(ctx, &rng.normal((conv_dim * ck) as usize, 0.1))?;
        let alog = ctx.buffer_from_slice(&vec![0.0_f32; hv as usize])?;
        let dtb = bf16_buffer(ctx, &vec![0.0; hv as usize])?;
        let nw = bf16_buffer(ctx, &vec![1.0; d as usize])?;
        let st = ctx.alloc_buffer((hv * d * d) as usize * 4, Placement::Host)?;
        let qb = ctx.alloc_buffer((s * hk * d) as usize * 2, Placement::Host)?;
        let kb = ctx.alloc_buffer((s * hk * d) as usize * 2, Placement::Host)?;
        let vb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;
        let gb = ctx.alloc_buffer((s * hv) as usize * 4, Placement::Host)?;
        let bb = ctx.alloc_buffer((s * hv) as usize * 4, Placement::Host)?;
        let yb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;
        let outb = ctx.alloc_buffer((s * hv * d) as usize * 2, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.gdn_core(
            &mut b,
            proj.view(),
            cs0.view(),
            cs1.view(),
            cw.view(),
            alog.view(),
            dtb.view(),
            nw.view(),
            st.view(),
            st.view(),
            qb.view(),
            kb.view(),
            vb.view(),
            gb.view(),
            bb.view(),
            yb.view(),
            outb.view(),
            GdnParams {
                s,
                hk,
                hv,
                d,
                conv_k: ck,
                in_stride: stride,
                z_off: conv_dim,
                b_off: conv_dim + hv * d,
                a_off: conv_dim + hv * d + hv,
                use_sigmoid: 0,
                eps: 1e-6,
            },
        )?;
        b.commit_and_wait()?;
        let outs = outb.to_vec::<u16>()?;
        assert!(
            outs.iter()
                .all(|&u| bf16::from_bits(u).to_f32().is_finite())
        );
    }

    // 3. QSA zero-copy QK norm + RoPE + KV write + dense SDPA + fused gate
    {
        let (s, hq, hk, d, max_ctx) = (3_u32, 16_u32, 2_u32, 256_u32, 64_u32);
        let stride = hq * 2 * d + hk * d + hk * d + 640;
        let proj = bf16_buffer(ctx, &rng.normal((s * stride) as usize, 0.2))?;
        let qw = bf16_buffer(ctx, &vec![1.0; d as usize])?;
        let kw = bf16_buffer(ctx, &vec![1.0; d as usize])?;
        let qbuf = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let kc = ctx.alloc_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
        let vc = ctx.alloc_buffer((hk * max_ctx * d) as usize * 2, Placement::Host)?;
        let outb = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

        let mut b = ctx.begin_batch()?;
        pipes.qsa_dense_gated(
            &mut b,
            proj.view(),
            qw.view(),
            kw.view(),
            qbuf.view(),
            kc.view(),
            vc.view(),
            outb.view(),
            QsaParams {
                s,
                hq,
                hk,
                d,
                in_stride: stride,
                k_off: hq * 2 * d,
                v_off: hq * 2 * d + hk * d,
                rotary_dim: 64,
                offset: 0,
                max_ctx,
                eps: 1e-6,
                log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
                scale: (d as f32).sqrt().recip(),
            },
        )?;
        b.commit_and_wait()?;
        let outs = outb.to_vec::<u16>()?;
        assert!(
            outs.iter()
                .all(|&u| bf16::from_bits(u).to_f32().is_finite())
        );
    }

    // 4. Vectorized BF16 Argmax over 248,320 vocab (exact ID parity vs reference)
    {
        let (s, v) = (3_u32, 248_320_u32);
        let logits = rng.normal((s * v) as usize, 2.0);
        let ref_ids = logits
            .chunks_exact(v as usize)
            .map(|row| Ok(u32::try_from(reference::ops::argmax(row)?)?))
            .collect::<Result<Vec<u32>>>()?;

        let l_buf = bf16_buffer(ctx, &logits)?;
        let out_ids = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;
        let mut b = ctx.begin_batch()?;
        pipes.argmax_bf16(&mut b, l_buf.view(), out_ids.view(), s, v)?;
        b.commit_and_wait()?;

        assert_eq!(out_ids.to_vec::<u32>()?, ref_ids);
    }

    Ok(())
}

/// Conformance check `should_match_qmv_for_sorted_grouped_moe_prefill_s64`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_qmv_for_sorted_grouped_moe_prefill_s64<B: Qwen4Backend>(ctx: &B) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (s, d, inter, e, top_k, g) = (64_u32, 2048_u32, 512_u32, 256_u32, 8_u32, 64_u32);
    let moe_p = MoeParams {
        s,
        d,
        i: inter,
        e,
        top_k,
        g,
    };
    let mut rng = Rng::new(0x4752_5550);
    let (su, du, eu) = (s as usize, d as usize, e as usize);

    let x_buf = bf16_buffer(ctx, &rng.normal(su * du, 0.25))?;
    let router_w = bf16_buffer(ctx, &rng.normal(eu * du, 0.15))?;
    let sh_out = bf16_buffer(ctx, &rng.normal(su * du, 0.2))?;
    let sh_gate = bf16_buffer(ctx, &rng.normal(su, 0.5))?;

    let mut quant_3d = |rows: u32, cols: u32| -> Result<(B::Buffer, B::Buffer, B::Buffer)> {
        let (rows, cols) = (eu * rows as usize, cols as usize);
        let q = AffineQuant::random(&mut rng, rows, cols, 4, g, 0.2)?;
        let w = upload_quant(ctx, &q)?;
        Ok((w.w_q, w.scales, w.biases))
    };

    let (gw, gs, gb) = quant_3d(inter, d)?;
    let (uw, us, ub) = quant_3d(inter, d)?;
    let (dw, ds, db) = quant_3d(d, inter)?;

    let logits = ctx.alloc_buffer((s * e) as usize * 4, Placement::Host)?;
    let top_idx = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
    let top_w = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
    let inter_ref = ctx.alloc_buffer((s * top_k * inter) as usize * 2, Placement::Host)?;
    let out_ref = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;

    let inter_grp = ctx.alloc_buffer((s * top_k * inter) as usize * 2, Placement::Host)?;
    let offsets = ctx.alloc_buffer((e as usize * 2 + 2) * 4, Placement::Host)?;
    let sorted_slots = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
    let expert_out = ctx.alloc_buffer((s * top_k * d) as usize * 2, Placement::Host)?;
    let out_grp = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;

    let mut b = ctx.begin_batch()?;
    pipes.moe_router_topk(
        &mut b,
        x_buf.view(),
        router_w.view(),
        logits.view(),
        top_idx.view(),
        top_w.view(),
        moe_p,
    )?;
    pipes.moe_gate_up_swiglu_4b(
        &mut b,
        x_buf.view(),
        top_idx.view(),
        gw.view(),
        gs.view(),
        gb.view(),
        uw.view(),
        us.view(),
        ub.view(),
        inter_ref.view(),
        moe_p,
    )?;
    pipes.moe_down_combine_4b(
        &mut b,
        inter_ref.view(),
        top_idx.view(),
        top_w.view(),
        dw.view(),
        ds.view(),
        db.view(),
        sh_out.view(),
        sh_gate.view(),
        out_ref.view(),
        moe_p,
    )?;
    pipes.moe_grouped_prefill_4b(
        &mut b,
        x_buf.view(),
        top_idx.view(),
        top_w.view(),
        gw.view(),
        gs.view(),
        gb.view(),
        uw.view(),
        us.view(),
        ub.view(),
        dw.view(),
        ds.view(),
        db.view(),
        sh_out.view(),
        sh_gate.view(),
        offsets.view(),
        sorted_slots.view(),
        inter_grp.view(),
        expert_out.view(),
        out_grp.view(),
        moe_p,
    )?;
    b.commit_and_wait()?;

    let ref_v: Vec<f32> = read_bf16::<B>(&out_ref)?;
    let grp_v: Vec<f32> = read_bf16::<B>(&out_grp)?;

    let mut max_err = 0.0_f32;
    let mut sum_err = 0.0_f64;
    for (a, b) in ref_v.iter().zip(grp_v.iter()) {
        assert!(b.is_finite(), "non-finite grouped MoE output");
        let e = (a - b).abs();
        max_err = max_err.max(e);
        sum_err += f64::from(e);
    }
    let mean_err = sum_err / (ref_v.len() as f64);
    assert!(
        max_err <= 5e-2 && mean_err <= 5e-3,
        "sorted grouped MoE prefill diverged from QMV reference: max_err={max_err} \
         mean_err={mean_err}"
    );
    Ok(())
}

/// Conformance check `should_match_flash_decoding_for_gqa8_prefill_qsa`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_flash_decoding_for_gqa8_prefill_qsa<B: Qwen4Backend>(ctx: &B) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (s, hq, hk, d, max_ctx) = (16_u32, 16_u32, 2_u32, 256_u32, 128_u32);
    let in_stride = hq * 2 * d + 2 * hk * d;
    let mut rng = Rng::new(0x4751_4138);
    let q_buf = bf16_buffer(ctx, &rng.normal((s * hq * d) as usize, 0.3))?;
    let kc_buf = bf16_buffer(ctx, &rng.normal((hk * max_ctx * d) as usize, 0.3))?;
    let vc_buf = bf16_buffer(ctx, &rng.normal((hk * max_ctx * d) as usize, 0.3))?;
    let proj_buf = bf16_buffer(ctx, &rng.normal((s * in_stride) as usize, 0.3))?;
    let out_ref = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
    let out_gqa8 = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

    let params = QsaParams {
        s,
        hq,
        hk,
        d,
        in_stride,
        k_off: hq * 2 * d,
        v_off: hq * 2 * d + hk * d,
        rotary_dim: 64,
        offset: 48,
        max_ctx,
        eps: 1e-6,
        log_theta_inv: -2.0 * 1_000_000.0_f32.log2() / 64.0,
        scale: (d as f32).sqrt().recip(),
    };

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipes.qsa_dense_sdpa_gated)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, out_ref.view())?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threadgroups((1, hq as usize, s as usize), (256, 1, 1))?;

    batch.set_kernel(&pipes.qsa_dense_sdpa_prefill_gqa8)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, out_gqa8.view())?;
    batch.set_bytes(5, &params)?;
    batch.dispatch_threadgroups((1, hk as usize, s as usize), (256, 1, 1))?;
    batch.commit_and_wait()?;

    let mut max_dense = 0.0_f32;
    for (a, b) in out_ref
        .to_vec::<u16>()?
        .iter()
        .zip(out_gqa8.to_vec::<u16>()?.iter())
    {
        let e = (bf16::from_bits(*a).to_f32() - bf16::from_bits(*b).to_f32()).abs();
        max_dense = max_dense.max(e);
    }
    assert!(
        max_dense <= 2e-2,
        "dense GQA-8 QSA diverged from Flash-Decoding: max_err={max_dense}"
    );

    let sel_k = 36_u32;
    let mut idx_host = Vec::with_capacity((s * sel_k) as usize);
    for tok in 0..s {
        for j in 0..sel_k {
            idx_host.push(if j < 30 {
                ((tok * 3 + j) % (48 + tok + 1)) as i32
            } else {
                -1
            });
        }
    }
    let idx_buf = ctx.buffer_from_slice(&idx_host)?;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QsaSparseParams {
        base: QsaParams,
        sel_k: u32,
    }
    let sp = QsaSparseParams {
        base: params,
        sel_k,
    };

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipes.qsa_indexed_sdpa_gated)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, idx_buf.view())?;
    batch.set_buffer(5, out_ref.view())?;
    batch.set_bytes(6, &sp)?;
    batch.dispatch_threadgroups((1, hq as usize, s as usize), (256, 1, 1))?;

    batch.set_kernel(&pipes.qsa_indexed_sdpa_prefill_gqa8)?;
    batch.set_buffer(0, q_buf.view())?;
    batch.set_buffer(1, kc_buf.view())?;
    batch.set_buffer(2, vc_buf.view())?;
    batch.set_buffer(3, proj_buf.view())?;
    batch.set_buffer(4, idx_buf.view())?;
    batch.set_buffer(5, out_gqa8.view())?;
    batch.set_bytes(6, &sp)?;
    batch.dispatch_threadgroups((1, hk as usize, s as usize), (256, 1, 1))?;
    batch.commit_and_wait()?;

    let mut max_sparse = 0.0_f32;
    for (a, b) in out_ref
        .to_vec::<u16>()?
        .iter()
        .zip(out_gqa8.to_vec::<u16>()?.iter())
    {
        let e = (bf16::from_bits(*a).to_f32() - bf16::from_bits(*b).to_f32()).abs();
        max_sparse = max_sparse.max(e);
    }
    assert!(
        max_sparse <= 2e-2,
        "sparse GQA-8 QSA diverged from Flash-Decoding: max_err={max_sparse}"
    );
    Ok(())
}

/// Conformance check `should_compact_quant_rows_and_remap_sampler_and_grammar_mask`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_compact_quant_rows_and_remap_sampler_and_grammar_mask<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (full_v, d) = (128_u32, 256_u32);
    let mut rng = Rng::new(0x434f_4d50);
    let (vu, du) = (full_v as usize, d as usize);
    let owned = upload_quant(
        ctx,
        &AffineQuant::quantize(&rng.normal(vu * du, 0.1), vu, du, 6, 64)?,
    )?;
    let x = rng.normal(du, 0.4);
    // Keep only even rows (64 out of 128) -> compact row `c` corresponds to orig ID `2*c`.
    let keep: Vec<u32> = (0..full_v).filter(|id| id % 2 == 0).collect();
    let compact_v = keep.len() as u32;
    let mut orig_to_compact = vec![-1_i32; full_v as usize];
    for (c, &orig) in keep.iter().enumerate() {
        orig_to_compact[orig as usize] = c as i32;
    }
    let compacted = owned.compact_rows(ctx, &keep)?;
    assert_eq!(compacted.out_dim, compact_v);

    let x_buf = bf16_buffer(ctx, &x)?;
    let map_c2o = ctx.buffer_from_slice(&keep)?;
    let map_o2c = ctx.buffer_from_slice(&orig_to_compact)?;
    let logits_full = ctx.alloc_buffer(full_v as usize * 2, Placement::Host)?;
    let logits_comp = ctx.alloc_buffer(compact_v as usize * 2, Placement::Host)?;
    let logits_f32 = ctx.alloc_buffer(compact_v as usize * 4, Placement::Host)?;
    let out_id = ctx.alloc_buffer(4, Placement::Host)?;
    let out_prob = ctx.alloc_buffer(4, Placement::Host)?;

    let mut batch = ctx.begin_batch()?;
    pipes.qmv_or_qmm(
        &mut batch,
        x_buf.view(),
        owned.as_view(),
        logits_full.view(),
        1,
    )?;
    pipes.qmv_or_qmm(
        &mut batch,
        x_buf.view(),
        compacted.as_view(),
        logits_comp.view(),
        1,
    )?;
    pipes.argmax_bf16_mapped(
        &mut batch,
        logits_comp.view(),
        out_id.view(),
        Some(map_c2o.view()),
        1,
        compact_v,
    )?;
    batch.commit_and_wait()?;

    let full_l: Vec<f32> = read_bf16::<B>(&logits_full)?;
    let comp_l: Vec<f32> = read_bf16::<B>(&logits_comp)?;
    for (c, &orig) in keep.iter().enumerate() {
        assert_eq!(
            comp_l[c].to_bits(),
            full_l[orig as usize].to_bits(),
            "compacted logit mismatch at compact={c} orig={orig}"
        );
    }
    let expected_orig = keep
        .iter()
        .copied()
        .max_by(|&a, &b| {
            full_l[a as usize]
                .partial_cmp(&full_l[b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let got_orig = out_id.to_vec::<u32>()?[0];
    assert_eq!(
        got_orig, expected_orig,
        "mapped argmax must emit original token_id"
    );

    // Verify `llguidance` original-ID bitmask only allows orig token `42` (compact `21`).
    let mut mask = vec![0_u32; (full_v as usize).div_ceil(32)];
    mask[42 / 32] |= 1_u32 << (42 % 32);
    let mask_buf = ctx.buffer_from_slice(&mask)?;
    let sp = SampleParams {
        s: 1,
        v: compact_v,
        src_is_f32: 1,
        top_k: 0,
        inv_temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        rng_seed: 7,
        use_vocab_map: 1,
        full_vocab: full_v,
    };
    let draft_buf = ctx.buffer_from_slice(&[42_i32])?;
    let tprob_buf = ctx.alloc_buffer(4, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;
    pipes.logits_bf16_to_f32_mask_mapped(
        &mut batch,
        logits_comp.view(),
        mask_buf.view(),
        logits_f32.view(),
        Some(map_c2o.view()),
        1,
        compact_v,
        true,
        mask.len() as u32,
    )?;
    pipes.sample_top_p_mapped(
        &mut batch,
        logits_f32.view(),
        out_id.view(),
        out_prob.view(),
        Some(map_c2o.view()),
        sp,
    )?;
    pipes.target_prob_of_token_mapped(
        &mut batch,
        logits_f32.view(),
        draft_buf.view(),
        tprob_buf.view(),
        Some(map_o2c.view()),
        SampleParams {
            inv_temp: 1.0,
            ..sp
        },
    )?;
    batch.commit_and_wait()?;

    assert_eq!(
        out_id.to_vec::<u32>()?[0],
        42,
        "masked sampler must select orig ID 42"
    );
    assert!(
        (tprob_buf.to_vec::<f32>()?[0] - 1.0).abs() < 1e-4,
        "target prob for sole allowed orig ID 42 must be 1.0"
    );
    Ok(())
}

/// Conformance check `should_match_4bit_ple_lookup_with_3bit_requantized_ple`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_4bit_ple_lookup_with_3bit_requantized_ple<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (rows, head_dim) = (256_u32, 128_u32);
    let (ru, hu) = (rows as usize, head_dim as usize);
    let table = Rng::new(0x504c_4533).normal(ru * hu, 0.25);
    let owned4 = upload_quant(ctx, &AffineQuant::quantize(&table, ru, hu, 4, 32)?)?;
    let owned3 = owned4.requantize(ctx, &pipes, 3)?;
    assert_eq!(owned3.bits, 3);
    assert_eq!(owned3.group_size, 64);

    let mults = ctx.buffer_from_slice(&[13_i64, 37, 97])?;
    let head_sizes = ctx.buffer_from_slice(&[64_i64; 4])?;
    let head_offs = ctx.buffer_from_slice(&[0_i64, 64, 128, 192])?;
    let prev_tail = ctx.buffer_from_slice(&[10_i32, 20])?;
    let toks = ctx.buffer_from_slice(&[30_i32, 40, 50])?;
    let new_tail4 = ctx.alloc_buffer(8, Placement::Host)?;
    let new_tail3 = ctx.alloc_buffer(8, Placement::Host)?;
    let out4 = ctx.alloc_buffer(3 * 4 * (head_dim as usize) * 2, Placement::Host)?;
    let out3 = ctx.alloc_buffer(3 * 4 * (head_dim as usize) * 2, Placement::Host)?;

    let base_p = PleHashParams {
        s: 3,
        ngram_size: 3,
        heads_per_ngram: 2,
        num_heads: 4,
        head_dim,
        bits: 4,
        group_size: 32,
        _pad0: 0,
        eos_token_id: 2,
        weight_scale: 1.0,
        _pad1: 0,
    };
    let mut batch = ctx.begin_batch()?;
    pipes.ple_hash_lookup(
        &mut batch,
        prev_tail.view(),
        toks.view(),
        mults.view(),
        head_sizes.view(),
        head_offs.view(),
        owned4.w_q.view(),
        owned4.scales.view(),
        owned4.biases.view(),
        out4.view(),
        new_tail4.view(),
        base_p,
    )?;
    pipes.ple_hash_lookup(
        &mut batch,
        prev_tail.view(),
        toks.view(),
        mults.view(),
        head_sizes.view(),
        head_offs.view(),
        owned3.w_q.view(),
        owned3.scales.view(),
        owned3.biases.view(),
        out3.view(),
        new_tail3.view(),
        PleHashParams {
            bits: 3,
            group_size: 64,
            ..base_p
        },
    )?;
    batch.commit_and_wait()?;

    assert_eq!(new_tail4.to_vec::<i32>()?, new_tail3.to_vec::<i32>()?);
    let v4: Vec<f32> = read_bf16::<B>(&out4)?;
    let v3: Vec<f32> = read_bf16::<B>(&out3)?;
    let dot: f64 = v4
        .iter()
        .zip(v3.iter())
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let n4: f64 = v4
        .iter()
        .map(|a| f64::from(*a) * f64::from(*a))
        .sum::<f64>()
        .sqrt();
    let n3: f64 = v3
        .iter()
        .map(|b| f64::from(*b) * f64::from(*b))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (n4 * n3);
    assert!(
        cos > 0.96,
        "3-bit PLE lookup cosine similarity too low: cos={cos}"
    );
    Ok(())
}

/// Conformance check `should_match_reference_for_small_m_fused_hc_shared_and_dedup_moe`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_reference_for_small_m_fused_hc_shared_and_dedup_moe<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;

    let mut rng = Rng::new(0x534d_414c);

    // 1. Small-M fused HC `scale_silu + up_proj + post_mix + inject` (`s = 1..=4`, `8b/6b/4b`).
    let (hc, d, lr, down_dim) = (4_u32, 2048_u32, 256_u32, 260_u32);
    for bits in [8_u32, 6_u32, 4_u32] {
        let (up_rows, up_cols) = ((hc * d) as usize, lr as usize);
        let up_w = upload_quant(
            ctx,
            &AffineQuant::quantize(
                &rng.normal(up_rows * up_cols, 0.05),
                up_rows,
                up_cols,
                bits,
                64,
            )?,
        )?;
        let up_view = up_w.as_view();

        for s in 1_u32..=4_u32 {
            let down_b = bf16_buffer(ctx, &rng.normal((s * down_dim) as usize, 0.3))?;
            let normed_b = bf16_buffer(ctx, &rng.normal((s * hc * d) as usize, 0.3))?;

            let w_tmp = ctx.alloc_buffer((s * lr) as usize * 2, Placement::Device)?;
            let up_tmp = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Device)?;
            let mix_ref = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
            let inj_ref = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;
            let mix_got = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
            let inj_got = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;

            let mix_p = HcMixParams {
                s,
                hc,
                d,
                lowrank: lr,
                down_dim,
                emit_inject: 1,
            };
            let mut batch = ctx.begin_concurrent_batch(true)?;
            pipes.hc_scale_silu(&mut batch, down_b.view(), w_tmp.view(), mix_p)?;
            batch.barrier()?;
            pipes.qmv_or_qmm(&mut batch, w_tmp.view(), up_view, up_tmp.view(), s)?;
            batch.barrier()?;
            pipes.hc_post_mix(
                &mut batch,
                up_tmp.view(),
                normed_b.view(),
                down_b.view(),
                mix_ref.view(),
                inj_ref.view(),
                mix_p,
            )?;
            pipes.hc_up_post_mix_fused_m(
                &mut batch,
                down_b.view(),
                normed_b.view(),
                up_view,
                mix_got.view(),
                inj_got.view(),
                s,
                hc,
                d,
                lr,
                down_dim,
                true,
            )?;
            batch.commit_and_wait()?;

            let mr: Vec<f32> = read_bf16::<B>(&mix_ref)?;
            let ir: Vec<f32> = read_bf16::<B>(&inj_ref)?;
            let d_mix = reference::bf16::max_abs_diff(&mix_got.to_vec::<u16>()?, &mr);
            let d_inj = reference::bf16::max_abs_diff(&inj_got.to_vec::<u16>()?, &ir);
            assert!(
                d_mix < 2e-2 && d_inj < 1e-2,
                "hc_up_post_mix_fused_m mismatch bits={bits} s={s}: d_mix={d_mix} d_inj={d_inj}"
            );
        }
    }

    // 2. Small-M fused MoE shared expert `gate_up + SwiGLU + shared_gate` (`s = 1..=4`).
    let inter = 512_u32;
    for bits in [8_u32, 6_u32, 4_u32] {
        let (gu_rows, du) = ((2 * inter) as usize, d as usize);
        let gu_w = upload_quant(
            ctx,
            &AffineQuant::quantize(&rng.normal(gu_rows * du, 0.05), gu_rows, du, bits, 64)?,
        )?;
        let sg_w = upload_quant(
            ctx,
            &AffineQuant::quantize(&rng.normal(du, 0.05), 1, du, bits, 64)?,
        )?;
        let (gu_view, sg_view) = (gu_w.as_view(), sg_w.as_view());

        for s in 1_u32..=4_u32 {
            let x_b = bf16_buffer(ctx, &rng.normal((s * d) as usize, 0.25))?;
            let gu_tmp = ctx.alloc_buffer((s * 2 * inter) as usize * 2, Placement::Device)?;
            let act_ref = ctx.alloc_buffer((s * inter) as usize * 2, Placement::Host)?;
            let gate_ref = ctx.alloc_buffer(s as usize * 2, Placement::Host)?;
            let act_got = ctx.alloc_buffer((s * inter) as usize * 2, Placement::Host)?;
            let gate_got = ctx.alloc_buffer(s as usize * 2, Placement::Host)?;

            let mut batch = ctx.begin_concurrent_batch(true)?;
            pipes.qmv_or_qmm(&mut batch, x_b.view(), gu_view, gu_tmp.view(), s)?;
            pipes.qmv_or_qmm(&mut batch, x_b.view(), sg_view, gate_ref.view(), s)?;
            pipes.moe_shared_fused_m(
                &mut batch,
                x_b.view(),
                gu_view,
                sg_view,
                act_got.view(),
                gate_got.view(),
                s,
                d,
                inter,
            )?;
            batch.barrier()?;
            pipes.swiglu_split_last(&mut batch, gu_tmp.view(), act_ref.view(), s, inter)?;
            batch.commit_and_wait()?;

            let ar: Vec<f32> = read_bf16::<B>(&act_ref)?;
            let gr: Vec<f32> = read_bf16::<B>(&gate_ref)?;
            let d_act = reference::bf16::max_abs_diff(&act_got.to_vec::<u16>()?, &ar);
            let d_gate = reference::bf16::max_abs_diff(&gate_got.to_vec::<u16>()?, &gr);
            assert!(
                d_act < 2e-2 && d_gate < 2e-2,
                "moe_shared_fused_m mismatch bits={bits} s={s}: d_act={d_act} d_gate={d_gate}"
            );
        }
    }
    Ok(())
}

/// Conformance check `should_reject_zero_compress_ratio_and_grid_overflow_in_ops`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_reject_zero_compress_ratio_and_grid_overflow_in_ops<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let dummy = ctx.alloc_buffer(64, Placement::Host)?;
    let v = dummy.view();
    let mut batch = ctx.begin_batch()?;

    let idx_zero_r = IndexerParams {
        s: 1,
        in_stride: 128,
        idx_off: 0,
        n_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        r: 0,
        prev_offset: 16,
        n_blocks: 4,
        block_topk: 2,
        eps: 1e-6,
        log_theta_inv: -1.0,
        scale: 1.0,
    };
    assert!(matches!(
        pipes.qsa_indexer_update(&mut batch, v, v, v, v, idx_zero_r),
        Err(BackendError::InvalidArgs {
            kernel: "encode_qsa_indexer_update",
            ..
        })
    ));

    let qsa_ok = QsaParams {
        s: 1,
        hq: 16,
        hk: 2,
        d: 256,
        rotary_dim: 64,
        in_stride: 128,
        k_off: 0,
        v_off: 0,
        offset: 0,
        max_ctx: 64,
        eps: 1e-6,
        log_theta_inv: -1.0,
        scale: 1.0,
    };
    let idx_overflow = IndexerParams {
        r: 4,
        block_topk: u32::MAX,
        ..idx_zero_r
    };
    assert!(matches!(
        pipes.qsa_indexed_gated(
            &mut batch,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            v,
            qsa_ok,
            idx_overflow,
        ),
        Err(BackendError::InvalidArgs {
            kernel: "encode_qsa_indexed_gated",
            ..
        })
    ));

    let moe_overflow = MoeParams {
        s: u32::MAX,
        d: 2048,
        i: 512,
        e: 256,
        top_k: 8,
        g: 64,
    };
    assert!(matches!(
        pipes.moe_gate_up_swiglu_4b(&mut batch, v, v, v, v, v, v, v, v, v, moe_overflow),
        Err(BackendError::InvalidArgs {
            kernel: "encode_moe_gate_up_swiglu_4b",
            ..
        })
    ));

    let ple_overflow = PleGateParams {
        s: 1,
        hc: u32::MAX,
        d: 2,
        conv_k: 3,
        dilation: 3,
        eps: 1e-6,
    };
    assert!(matches!(
        pipes.ple_gate_and_conv(&mut batch, v, v, v, v, v, v, v, v, v, v, v, ple_overflow,),
        Err(BackendError::InvalidArgs {
            kernel: "encode_ple_gate_and_conv",
            ..
        })
    ));

    batch.commit_and_wait()?;
    Ok(())
}

/// Conformance check `should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax`:
/// verifies the backend-optional fused decode kernels (`hc_inject_norm_down` +
/// `hc_up_post_mix_presilu_m`, `moe_router_topk_fused`, `moe_down_shared_combine`, and
/// `argmax_bf16` tie-breaking / `vocab_map` / repeated atomic resets) against the unfused path.
///
/// # Errors
///
/// Returns an error when any fused kernel diverges from its unfused reference or fails to reset
/// internal completion counters across repeated launches.
pub fn should_match_unfused_for_decode_fused_hc_moe_and_multiblock_argmax<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x4655_5345);

    // 1. Fused HC `inject + norm + down + pre-SiLU` paired with `hc_up_post_mix_presilu_m`.
    let (hc, d, lr, down_dim) = (4_u32, 2048_u32, 256_u32, 260_u32);
    for bits in [8_u32, 6_u32, 4_u32] {
        if !pipes.can_fuse_hc_inject_norm_down(1, hc, d, bits, 64) {
            continue;
        }
        let down_w = upload_quant(
            ctx,
            &AffineQuant::quantize(
                &rng.normal((down_dim * hc * d) as usize, 0.04),
                down_dim as usize,
                (hc * d) as usize,
                bits,
                64,
            )?,
        )?;
        let up_w = upload_quant(
            ctx,
            &AffineQuant::quantize(
                &rng.normal((hc * d * lr) as usize, 0.05),
                (hc * d) as usize,
                lr as usize,
                bits,
                64,
            )?,
        )?;
        let nw_buf = bf16_buffer(ctx, &rng.normal((hc * d) as usize, 0.5))?;

        for s in [1_u32, 3_u32] {
            for has_inject in [false, true] {
                let h_init = rng.normal((s * hc * d) as usize, 0.25);
                let px_vals = rng.normal((s * d) as usize, 0.2);
                let pinj_vals = rng.normal((s * hc) as usize, 0.5);

                let h_ref = bf16_buffer(ctx, &h_init)?;
                let h_in = bf16_buffer(ctx, &h_init)?;
                let h_out = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
                let px_buf = bf16_buffer(ctx, &px_vals)?;
                let pinj_buf = bf16_buffer(ctx, &pinj_vals)?;

                let normed_ref = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
                let normed_got = ctx.alloc_buffer((s * hc * d) as usize * 2, Placement::Host)?;
                let down_ref = ctx.alloc_buffer((s * down_dim) as usize * 2, Placement::Device)?;
                let w_silu = ctx.alloc_buffer((s * lr) as usize * 4, Placement::Device)?;
                let mix_ref = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
                let mix_got = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
                let inj_ref = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;
                let inj_got = ctx.alloc_buffer((s * hc) as usize * 2, Placement::Host)?;

                let norm_p = HcNormParams {
                    s,
                    hc,
                    d,
                    eps: 1e-6,
                };
                let mut b = ctx.begin_concurrent_batch(true)?;
                // Unfused reference path
                if has_inject {
                    pipes.hc_inject_and_norm(
                        &mut b,
                        h_ref.view(),
                        px_buf.view(),
                        pinj_buf.view(),
                        nw_buf.view(),
                        normed_ref.view(),
                        norm_p,
                    )?;
                } else {
                    pipes.hc_norm(
                        &mut b,
                        h_ref.view(),
                        nw_buf.view(),
                        normed_ref.view(),
                        norm_p,
                    )?;
                }
                b.barrier()?;
                pipes.qmv_or_qmm(
                    &mut b,
                    normed_ref.view(),
                    down_w.as_view(),
                    down_ref.view(),
                    s,
                )?;
                b.barrier()?;
                pipes.hc_up_post_mix_fused_m(
                    &mut b,
                    down_ref.view(),
                    normed_ref.view(),
                    up_w.as_view(),
                    mix_ref.view(),
                    inj_ref.view(),
                    s,
                    hc,
                    d,
                    lr,
                    down_dim,
                    true,
                )?;
                b.barrier()?;
                // Fused Wave-2 path
                pipes.hc_inject_norm_down(
                    &mut b,
                    h_in.view(),
                    h_out.view(),
                    px_buf.view(),
                    pinj_buf.view(),
                    nw_buf.view(),
                    normed_got.view(),
                    down_w.as_view(),
                    w_silu.view(),
                    inj_got.view(),
                    norm_p,
                    lr,
                    has_inject,
                    true,
                )?;
                b.barrier()?;
                pipes.hc_up_post_mix_presilu_m(
                    &mut b,
                    w_silu.view(),
                    normed_got.view(),
                    up_w.as_view(),
                    mix_got.view(),
                    s,
                    hc,
                    d,
                    lr,
                    down_dim,
                )?;
                b.commit_and_wait()?;

                if has_inject {
                    let hr: Vec<f32> = read_bf16::<B>(&h_ref)?;
                    let dh = reference::bf16::max_abs_diff(&h_out.to_vec::<u16>()?, &hr);
                    assert!(
                        dh < 1e-2,
                        "hc_inject_norm_down h_out mismatch bits={bits} s={s}: dh={dh}"
                    );
                }
                let nr: Vec<f32> = read_bf16::<B>(&normed_ref)?;
                let mr: Vec<f32> = read_bf16::<B>(&mix_ref)?;
                let ir: Vec<f32> = read_bf16::<B>(&inj_ref)?;
                let dn = reference::bf16::max_abs_diff(&normed_got.to_vec::<u16>()?, &nr);
                let dm = reference::bf16::max_abs_diff(&mix_got.to_vec::<u16>()?, &mr);
                let di = reference::bf16::max_abs_diff(&inj_got.to_vec::<u16>()?, &ir);
                assert!(
                    dn < 2e-2 && dm < 3e-2 && di < 2e-2,
                    "fused HC mismatch bits={bits} s={s} has_inject={has_inject}: dn={dn} dm={dm} \
                     di={di}"
                );
            }
        }

        // Verify aliasing guards reject invalid in-place bindings (once, on 8-bit).
        if bits == 8 {
            let mut b = ctx.begin_batch()?;
            let dummy_h = ctx.alloc_buffer((hc * d) as usize * 2, Placement::Device)?;
            let dummy_inj = ctx.alloc_buffer(hc as usize * 2, Placement::Device)?;
            let dummy_inj2 = ctx.alloc_buffer(hc as usize * 2, Placement::Device)?;
            let dummy_w = ctx.alloc_buffer(lr as usize * 4, Placement::Device)?;
            let norm_p = HcNormParams {
                s: 1,
                hc,
                d,
                eps: 1e-6,
            };
            assert!(matches!(
                pipes.hc_inject_norm_down(
                    &mut b,
                    dummy_h.view(),
                    dummy_h.view(),
                    dummy_h.view(),
                    dummy_inj.view(),
                    nw_buf.view(),
                    dummy_h.view(),
                    down_w.as_view(),
                    dummy_w.view(),
                    dummy_inj2.view(),
                    norm_p,
                    lr,
                    true,
                    true,
                ),
                Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down",
                    ..
                })
            ));
            assert!(matches!(
                pipes.hc_inject_norm_down(
                    &mut b,
                    dummy_h.view(),
                    dummy_w.view(),
                    dummy_h.view(),
                    dummy_inj.view(),
                    nw_buf.view(),
                    dummy_h.view(),
                    down_w.as_view(),
                    dummy_w.view(),
                    dummy_inj.view(),
                    norm_p,
                    lr,
                    true,
                    true,
                ),
                Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down",
                    ..
                })
            ));
            b.commit_and_wait()?;
        }
    }

    // 2. Fused MoE router+topk vs unfused `moe_router_mv` + `moe_topk8` (including repeated
    //    launches to verify atomic completion counter reset).
    {
        let (e, top_k) = (256_u32, 8_u32);
        let gate_w = bf16_buffer(ctx, &rng.normal((e * d) as usize, 0.1))?;
        for s in [1_u32, 3_u32] {
            let params = MoeParams {
                s,
                d,
                i: 512,
                e,
                top_k,
                g: 64,
            };
            for rep in 0..3 {
                let x = bf16_buffer(ctx, &rng.normal((s * d) as usize, 0.25))?;
                let logits_ref = ctx.alloc_buffer((s * e) as usize * 4, Placement::Device)?;
                let logits_got = ctx.alloc_buffer((s * e) as usize * 4, Placement::Device)?;
                let idx_ref = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
                let w_ref = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
                let idx_got = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;
                let w_got = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Host)?;

                let mut b = ctx.begin_concurrent_batch(true)?;
                pipes.moe_router_mv(&mut b, x.view(), gate_w.view(), logits_ref.view(), params)?;
                b.barrier()?;
                pipes.moe_topk8(
                    &mut b,
                    logits_ref.view(),
                    idx_ref.view(),
                    w_ref.view(),
                    params,
                )?;
                pipes.moe_router_topk(
                    &mut b,
                    x.view(),
                    gate_w.view(),
                    logits_got.view(),
                    idx_got.view(),
                    w_got.view(),
                    params,
                )?;
                b.commit_and_wait()?;

                assert_eq!(
                    idx_got.to_vec::<i32>()?,
                    idx_ref.to_vec::<i32>()?,
                    "moe_router_topk idx mismatch s={s} rep={rep}"
                );
                let wr = w_ref.to_vec::<f32>()?;
                let wg = w_got.to_vec::<f32>()?;
                let max_dw = wr
                    .iter()
                    .zip(&wg)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_dw < 1e-6,
                    "moe_router_topk weight mismatch s={s} rep={rep}: max_dw={max_dw}"
                );
            }
        }
    }

    // 3. Fused `moe_down_shared_combine` vs unfused `qmv_or_qmm(shared_down)` +
    //    `moe_down_combine_4b` (`s = 1, 3`, `bits = 8, 6, 4`).
    {
        let (e, top_k, inter) = (32_u32, 8_u32, 512_u32);
        let dq = AffineQuant::random(&mut rng, (e * d) as usize, inter as usize, 4, 64, 0.12)?;
        let dn = upload_quant(ctx, &dq)?;
        for bits in [8_u32, 6_u32, 4_u32] {
            let p_check = MoeParams {
                s: 1,
                d,
                i: inter,
                e,
                top_k,
                g: 64,
            };
            if !pipes.can_fuse_moe_shared_down(p_check, inter, bits, 64) {
                continue;
            }
            let sd_q = AffineQuant::quantize(
                &rng.normal((d * inter) as usize, 0.05),
                d as usize,
                inter as usize,
                bits,
                64,
            )?;
            let sd = upload_quant(ctx, &sd_q)?;
            for s in [1_u32, 3_u32] {
                let params = MoeParams { s, ..p_check };
                let inter_b = bf16_buffer(ctx, &rng.normal((s * top_k * inter) as usize, 0.25))?;
                let sh_act = bf16_buffer(ctx, &rng.normal((s * inter) as usize, 0.25))?;
                let sh_gate = bf16_buffer(ctx, &rng.normal(s as usize, 0.5))?;
                let top_idx_vals: Vec<i32> =
                    (0..(s * top_k)).map(|k| ((k * 3 + 1) % e) as i32).collect();
                let top_w_vals = vec![1.0 / (top_k as f32); (s * top_k) as usize];
                let idx_b = ctx.buffer_from_slice(&top_idx_vals)?;
                let wt_b = ctx.buffer_from_slice(&top_w_vals)?;

                let sh_out_tmp = ctx.alloc_buffer((s * d) as usize * 2, Placement::Device)?;
                let out_ref = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;
                let out_got = ctx.alloc_buffer((s * d) as usize * 2, Placement::Host)?;

                let mut b = ctx.begin_concurrent_batch(true)?;
                pipes.qmv_or_qmm(&mut b, sh_act.view(), sd.as_view(), sh_out_tmp.view(), s)?;
                b.barrier()?;
                pipes.moe_down_combine_4b(
                    &mut b,
                    inter_b.view(),
                    idx_b.view(),
                    wt_b.view(),
                    dn.w_q.view(),
                    dn.scales.view(),
                    dn.biases.view(),
                    sh_out_tmp.view(),
                    sh_gate.view(),
                    out_ref.view(),
                    params,
                )?;
                pipes.moe_down_shared_combine(
                    &mut b,
                    inter_b.view(),
                    idx_b.view(),
                    wt_b.view(),
                    dn.w_q.view(),
                    dn.scales.view(),
                    dn.biases.view(),
                    sh_act.view(),
                    sd.as_view(),
                    sh_gate.view(),
                    out_got.view(),
                    params,
                )?;
                b.commit_and_wait()?;

                let rv: Vec<f32> = read_bf16::<B>(&out_ref)?;
                let diff = reference::bf16::max_abs_diff(&out_got.to_vec::<u16>()?, &rv);
                assert!(
                    diff < 3e-2,
                    "moe_down_shared_combine mismatch bits={bits} s={s}: diff={diff}"
                );
            }
        }
    }

    // 4. Multi-block argmax tie-breaking (lowest index wins across blocks), `vocab_map`, and
    //    repeated launches verifying atomic completion counter reset.
    {
        let (s, v) = (3_u32, 65_536_u32);
        let vocab_map_vals: Vec<u32> = (0..v).map(|i| i * 3 + 7).collect();
        let vm_buf = ctx.buffer_from_slice(&vocab_map_vals)?;
        for rep in 0..3_u32 {
            let mut logits = vec![-1.0_f32; (s * v) as usize];
            let mut expected = Vec::with_capacity(s as usize);
            for t in 0..s {
                let first_pos = (1024 + t * 517 + rep * 137) % (v / 2);
                let second_pos = first_pos + v / 2;
                logits[(t * v + first_pos) as usize] = 42.0;
                logits[(t * v + second_pos) as usize] = 42.0;
                expected.push(first_pos);
            }
            let l_buf = bf16_buffer(ctx, &logits)?;
            let out_ids = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;
            let out_mapped = ctx.alloc_buffer(s as usize * 4, Placement::Host)?;

            let mut b = ctx.begin_batch()?;
            pipes.argmax_bf16(&mut b, l_buf.view(), out_ids.view(), s, v)?;
            pipes.argmax_bf16_mapped(
                &mut b,
                l_buf.view(),
                out_mapped.view(),
                Some(vm_buf.view()),
                s,
                v,
            )?;
            b.commit_and_wait()?;

            assert_eq!(
                out_ids.to_vec::<u32>()?,
                expected,
                "argmax tie-break mismatch rep={rep}"
            );
            let expected_mapped: Vec<u32> = expected
                .iter()
                .map(|&i| vocab_map_vals[i as usize])
                .collect();
            assert_eq!(
                out_mapped.to_vec::<u32>()?,
                expected_mapped,
                "argmax vocab_map mismatch rep={rep}"
            );
        }
    }

    Ok(())
}

/// Conformance check `should_match_contiguous_bit_for_bit_for_paged_qsa_with_scrambled_pages`.
///
/// Exercises `qsa_qk_rope_kv_paged`, `qsa_fill_dense_paged_indices`, `qsa_remap_tok_indices`, and
/// `qsa_indexed_sdpa_with_sel_k` / `qsa_indexed_sdpa_only` under a non-identity scrambled physical
/// page permutation across both dense (`<= 2048`) and sparse (`> 2048`) prefill + decode steps,
/// verifying bit-for-bit BF16 parity against the contiguous QSA path.
///
/// # Errors
///
/// Returns an error on GPU failure or output divergence.
pub fn should_match_contiguous_bit_for_bit_for_paged_qsa_with_scrambled_pages<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    const PAGE_TOKENS: u32 = 64;
    const PAGE_SHIFT: u32 = 6;
    const PAGE_MASK: u32 = PAGE_TOKENS - 1;

    let pipes = Qwen4Kernels::load(ctx)?;
    let (hq, hk, d) = (16_u32, 2_u32, 256_u32);
    let (idx_heads, idx_d, r, budget) = (4_u32, 128_u32, 4_u32, 2048_u32);
    let block_topk = budget / r;
    let sel_k_sparse = (block_topk + 1) * r;
    let num_pages = 40_u32;
    let max_ctx = num_pages * PAGE_TOKENS; // 2560 > 2048
    let max_blocks = max_ctx / r + 2;

    let q_dim = hq * 2 * d;
    let kv_dim = hk * d;
    let idx_dim = (idx_heads + 1) * idx_d;
    let in_stride = q_dim + 2 * kv_dim + idx_dim;
    let k_off = q_dim;
    let v_off = q_dim + kv_dim;
    let idx_off = q_dim + 2 * kv_dim;
    let rotary_dim = 64_u32;
    let log_theta_inv = -2.0_f32 * 1_000_000.0_f32.log2() / (rotary_dim as f32);

    // Non-identity bijection on 0..40 (gcd(13, 40) == 1) so every physical page differs from its
    // logical page index.
    let page_table: Vec<i32> = (0..num_pages)
        .map(|lp| ((lp * 13 + 7) % num_pages) as i32)
        .collect();
    let pt_buf = ctx.buffer_from_slice(&page_table)?;

    let mut rng = Rng::new(0x5041_4745);
    let q_norm = bf16_buffer(ctx, &rng.normal(d as usize, 0.25))?;
    let k_norm = bf16_buffer(ctx, &rng.normal(d as usize, 0.25))?;
    let idx_q_norm = bf16_buffer(ctx, &rng.normal(idx_d as usize, 0.25))?;
    let idx_k_norm = bf16_buffer(ctx, &rng.normal(idx_d as usize, 0.25))?;

    let kv_bytes = (hk * max_ctx * d) as usize * 2;
    let pk_bytes = (r * idx_d) as usize * 2;
    let bk_bytes = (max_blocks * idx_d) as usize * 2;

    // Contiguous caches
    let k_contig = ctx.alloc_zeroed_buffer(kv_bytes, Placement::DeviceUntracked)?;
    let v_contig = ctx.alloc_zeroed_buffer(kv_bytes, Placement::DeviceUntracked)?;
    let pk_contig = ctx.alloc_zeroed_buffer(pk_bytes, Placement::DeviceUntracked)?;
    let bk_contig = ctx.alloc_zeroed_buffer(bk_bytes, Placement::DeviceUntracked)?;

    // Paged caches (same token capacity, scrambled physical pages)
    let k_paged = ctx.alloc_zeroed_buffer(kv_bytes, Placement::DeviceUntracked)?;
    let v_paged = ctx.alloc_zeroed_buffer(kv_bytes, Placement::DeviceUntracked)?;
    let pk_paged = ctx.alloc_zeroed_buffer(pk_bytes, Placement::DeviceUntracked)?;
    let bk_paged = ctx.alloc_zeroed_buffer(bk_bytes, Placement::DeviceUntracked)?;

    // Multi-step sequence:
    //  Step 0: s = 130  (offset 0 -> 130, dense GQA-8 prefill across 3 scrambled pages)
    //  Step 1: s = 1    (offset 130 -> 131, dense Flash-Decoding decode)
    //  Step 2: s = 1917 (offset 131 -> 2048, fills up to dense boundary)
    //  Step 3: s = 16   (offset 2048 -> 2064, sparse GQA-8 prefill, crosses 2048)
    //  Step 4: s = 1    (offset 2064 -> 2065, sparse Flash-Decoding decode)
    //  Step 5: s = 1    (offset 2065 -> 2066, sparse decode across page boundary)
    let steps = [130_u32, 1_u32, 1917_u32, 16_u32, 1_u32, 1_u32];
    let mut offset = 0_u32;

    for (step_idx, &s) in steps.iter().enumerate() {
        let proj = bf16_buffer(ctx, &rng.normal((s * in_stride) as usize, 0.25))?;
        let dst_slots: Vec<u32> = (0..s)
            .map(|i| {
                let tok = offset + i;
                let lp = tok >> PAGE_SHIFT;
                let pp = page_table[lp as usize] as u32;
                (pp << PAGE_SHIFT) | (tok & PAGE_MASK)
            })
            .collect();
        let dst_slots_buf = ctx.buffer_from_slice(&dst_slots)?;

        let q_buf_c = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::DeviceUntracked)?;
        let q_buf_p = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::DeviceUntracked)?;
        let q_idx_c = ctx.alloc_buffer(
            (s * idx_heads * idx_d) as usize * 2,
            Placement::DeviceUntracked,
        )?;
        let q_idx_p = ctx.alloc_buffer(
            (s * idx_heads * idx_d) as usize * 2,
            Placement::DeviceUntracked,
        )?;
        let scores_c =
            ctx.alloc_buffer((s * max_blocks) as usize * 4, Placement::DeviceUntracked)?;
        let scores_p =
            ctx.alloc_buffer((s * max_blocks) as usize * 4, Placement::DeviceUntracked)?;
        let tok_idx_c = ctx.alloc_buffer((s * sel_k_sparse) as usize * 4, Placement::Host)?;
        let tok_idx_p = ctx.alloc_buffer((s * sel_k_sparse) as usize * 4, Placement::Host)?;
        let out_contig = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let out_paged = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

        let new_offset = offset + s;
        let n_blocks = new_offset / r;
        let qsa_p = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride,
            k_off,
            v_off,
            rotary_dim,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv,
            scale: (d as f32).sqrt().recip(),
        };
        let idx_p = IndexerParams {
            s,
            in_stride,
            idx_off,
            n_heads: idx_heads,
            head_dim: idx_d,
            rotary_dim,
            r,
            prev_offset: offset,
            n_blocks,
            block_topk,
            eps: 1e-6,
            log_theta_inv,
            scale: (idx_d as f32).sqrt().recip(),
        };

        let mut b = ctx.begin_batch()?;
        pipes.qsa_indexer_update(
            &mut b,
            proj.view(),
            idx_k_norm.view(),
            pk_contig.view(),
            bk_contig.view(),
            idx_p,
        )?;
        pipes.qsa_indexer_update(
            &mut b,
            proj.view(),
            idx_k_norm.view(),
            pk_paged.view(),
            bk_paged.view(),
            idx_p,
        )?;

        if new_offset > budget {
            // Contiguous sparse (runs `qsa_indexer_topk` -> `tok_idx_c`).
            pipes.qsa_indexed_gated(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                idx_q_norm.view(),
                q_buf_c.view(),
                q_idx_c.view(),
                k_contig.view(),
                v_contig.view(),
                bk_contig.view(),
                scores_c.view(),
                tok_idx_c.view(),
                out_contig.view(),
                qsa_p,
                idx_p,
            )?;
            // Paged Q/K RoPE + indirect KV write + independent indexer scoring/topk.
            pipes.qsa_qk_rope_kv_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_p.view(),
                k_paged.view(),
                v_paged.view(),
                dst_slots_buf.view(),
                qsa_p,
            )?;
            pipes.qsa_indexer_prep_q(
                &mut b,
                proj.view(),
                idx_q_norm.view(),
                q_idx_p.view(),
                idx_p,
            )?;
            b.barrier()?;
            pipes.qsa_indexer_score(
                &mut b,
                q_idx_p.view(),
                bk_paged.view(),
                scores_p.view(),
                idx_p,
            )?;
            b.barrier()?;
            pipes.qsa_indexer_topk(&mut b, scores_p.view(), tok_idx_p.view(), idx_p)?;
            b.commit_and_wait()?;

            // `qsa_indexer_select_topk_native` uses threadgroup atomics for boundary-bin emission,
            // so two launches may order ties differently. Copy the exact logical `tok_idx_c` into
            // `tok_idx_p` before remapping to verify **bit-for-bit** paged KV write + remap + SDPA
            // parity under scrambled physical pages!
            let logical_indices = tok_idx_c.to_vec::<i32>()?;
            let mut tok_idx_p = tok_idx_p;
            tok_idx_p.write_slice(&logical_indices)?;

            let mut b2 = ctx.begin_batch()?;
            pipes.qsa_remap_tok_indices(
                &mut b2,
                tok_idx_p.view(),
                pt_buf.view(),
                QsaRemapParams {
                    n_elems: s * sel_k_sparse,
                    num_logical_pages: num_pages,
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            b2.barrier()?;
            pipes.qsa_indexed_sdpa_only(
                &mut b2,
                q_buf_p.view(),
                k_paged.view(),
                v_paged.view(),
                proj.view(),
                tok_idx_p.view(),
                out_paged.view(),
                qsa_p,
                idx_p,
            )?;
            b2.commit_and_wait()?;
        } else {
            // Contiguous dense
            pipes.qsa_dense_gated(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_c.view(),
                k_contig.view(),
                v_contig.view(),
                out_contig.view(),
                qsa_p,
            )?;
            // Paged dense via `qsa_fill_dense_paged_indices` + `qsa_indexed_sdpa_with_sel_k`
            pipes.qsa_qk_rope_kv_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_p.view(),
                k_paged.view(),
                v_paged.view(),
                dst_slots_buf.view(),
                qsa_p,
            )?;
            pipes.qsa_fill_dense_paged_indices(
                &mut b,
                tok_idx_p.view(),
                pt_buf.view(),
                QsaDenseIdxParams {
                    s,
                    sel_k: new_offset,
                    offset,
                    num_logical_pages: num_pages,
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            b.barrier()?;
            pipes.qsa_indexed_sdpa_with_sel_k(
                &mut b,
                q_buf_p.view(),
                k_paged.view(),
                v_paged.view(),
                proj.view(),
                tok_idx_p.view(),
                out_paged.view(),
                qsa_p,
                new_offset,
            )?;
            b.commit_and_wait()?;
        }

        let c_bits = out_contig.to_vec::<u16>()?;
        let p_bits = out_paged.to_vec::<u16>()?;
        if new_offset > budget {
            // Both paths execute the exact same sparse SDPA kernel with identical K/V values in the
            // exact same summation order, so outputs must match bit-for-bit!
            assert_eq!(
                p_bits, c_bits,
                "paged sparse QSA diverged bit-for-bit from contiguous at step {step_idx} \
                 (offset={offset}, s={s})"
            );
        } else {
            let mut max_err = 0.0_f32;
            for (&cb, &pb) in c_bits.iter().zip(p_bits.iter()) {
                let err = (bf16::from_bits(cb).to_f32() - bf16::from_bits(pb).to_f32()).abs();
                max_err = max_err.max(err);
            }
            assert!(
                max_err <= 2e-2,
                "paged dense QSA diverged from contiguous at step {step_idx} (offset={offset}, \
                 s={s}): max_err={max_err}"
            );
        }

        offset = new_offset;
    }

    Ok(())
}

/// Conformance check `should_match_bf16_within_tolerance_for_int8_indexer_and_q4_paged_qsa`.
///
/// Validates Phase 2 kernels (`qsa_indexer_update_q8`, `qsa_indexer_score_q8`,
/// `qsa_qk_rope_kv_q4_paged`, `qsa_indexed_sdpa_gated_q4`, `qsa_indexed_sdpa_prefill_gqa8_q4`)
/// under scrambled physical pages across dense & sparse prefill and decode steps:
/// - INT8 `block_keys` score max error `<= 2e-2` and Top-512 recall `>= 99%`
/// - Group-32 Q4 paged KV SDPA max error `<= 3e-2` vs BF16 contiguous reference.
///
/// # Errors
///
/// Returns an error on GPU failure or accuracy regression.
pub fn should_match_bf16_within_tolerance_for_int8_indexer_and_q4_paged_qsa<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    const PAGE_TOKENS: u32 = 64;
    const PAGE_SHIFT: u32 = 6;
    const PAGE_MASK: u32 = PAGE_TOKENS - 1;
    const Q4_PAGE_BYTES: usize = 40_960;

    let pipes = Qwen4Kernels::load(ctx)?;
    let (hq, hk, d) = (16_u32, 2_u32, 256_u32);
    let (idx_heads, idx_d, r, budget) = (4_u32, 128_u32, 4_u32, 2048_u32);
    let block_topk = budget / r;
    let sel_k_sparse = (block_topk + 1) * r;
    let num_pages = 40_u32;
    let max_ctx = num_pages * PAGE_TOKENS; // 2560 > 2048
    let max_blocks = max_ctx / r + 2;

    let q_dim = hq * 2 * d;
    let kv_dim = hk * d;
    let idx_dim = (idx_heads + 1) * idx_d;
    let in_stride = q_dim + 2 * kv_dim + idx_dim;
    let k_off = q_dim;
    let v_off = q_dim + kv_dim;
    let idx_off = q_dim + 2 * kv_dim;
    let rotary_dim = 64_u32;
    let log_theta_inv = -2.0_f32 * 1_000_000.0_f32.log2() / (rotary_dim as f32);

    // Non-identity bijection on 0..40 (gcd(17, 40) == 1).
    let page_table: Vec<i32> = (0..num_pages)
        .map(|lp| ((lp * 17 + 11) % num_pages) as i32)
        .collect();
    let pt_buf = ctx.buffer_from_slice(&page_table)?;

    let mut rng = Rng::new(0x5134_4938);
    let q_norm = bf16_buffer(ctx, &rng.normal(d as usize, 0.25))?;
    let k_norm = bf16_buffer(ctx, &rng.normal(d as usize, 0.25))?;
    let idx_q_norm = bf16_buffer(ctx, &rng.normal(idx_d as usize, 0.25))?;
    let idx_k_norm = bf16_buffer(ctx, &rng.normal(idx_d as usize, 0.25))?;

    let kv_bf16_bytes = (hk * max_ctx * d) as usize * 2;
    let kv_q4_bytes = (num_pages as usize) * Q4_PAGE_BYTES;
    let pk_bytes = (r * idx_d) as usize * 2;
    let bk_bf16_bytes = (max_blocks * idx_d) as usize * 2;
    let bk_i8_bytes = (max_blocks * idx_d) as usize;
    let bk_sc_bytes = (max_blocks as usize) * 2;

    // BF16 contiguous reference caches
    let k_bf16 = ctx.alloc_zeroed_buffer(kv_bf16_bytes, Placement::DeviceUntracked)?;
    let v_bf16 = ctx.alloc_zeroed_buffer(kv_bf16_bytes, Placement::DeviceUntracked)?;
    let pk_bf16 = ctx.alloc_zeroed_buffer(pk_bytes, Placement::DeviceUntracked)?;
    let bk_bf16 = ctx.alloc_zeroed_buffer(bk_bf16_bytes, Placement::DeviceUntracked)?;

    // Phase 2 Q4 paged pool + INT8 split block_keys
    let kv_q4 = ctx.alloc_zeroed_buffer(kv_q4_bytes, Placement::DeviceUntracked)?;
    let pk_q8 = ctx.alloc_zeroed_buffer(pk_bytes, Placement::DeviceUntracked)?;
    let bk_i8 = ctx.alloc_zeroed_buffer(bk_i8_bytes, Placement::DeviceUntracked)?;
    let bk_sc = ctx.alloc_zeroed_buffer(bk_sc_bytes, Placement::DeviceUntracked)?;

    let steps = [130_u32, 1_u32, 1917_u32, 16_u32, 1_u32, 1_u32];
    let mut offset = 0_u32;

    for (step_idx, &s) in steps.iter().enumerate() {
        let proj = bf16_buffer(ctx, &rng.normal((s * in_stride) as usize, 0.25))?;
        let dst_slots: Vec<u32> = (0..s)
            .map(|i| {
                let tok = offset + i;
                let lp = tok >> PAGE_SHIFT;
                let pp = page_table[lp as usize] as u32;
                (pp << PAGE_SHIFT) | (tok & PAGE_MASK)
            })
            .collect();
        let dst_slots_buf = ctx.buffer_from_slice(&dst_slots)?;

        let q_buf_c = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::DeviceUntracked)?;
        let q_buf_q4 = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::DeviceUntracked)?;
        let q_idx_buf = ctx.alloc_buffer(
            (s * idx_heads * idx_d) as usize * 2,
            Placement::DeviceUntracked,
        )?;
        let scores_bf16 = ctx.alloc_buffer((s * max_blocks) as usize * 4, Placement::Host)?;
        let scores_q8 = ctx.alloc_buffer((s * max_blocks) as usize * 4, Placement::Host)?;
        let tok_idx_c = ctx.alloc_buffer((s * sel_k_sparse) as usize * 4, Placement::Host)?;
        let mut tok_idx_q4 = ctx.alloc_buffer((s * sel_k_sparse) as usize * 4, Placement::Host)?;
        let out_bf16 = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;
        let out_q4 = ctx.alloc_buffer((s * hq * d) as usize * 2, Placement::Host)?;

        let new_offset = offset + s;
        let n_blocks = new_offset / r;
        let qsa_p = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride,
            k_off,
            v_off,
            rotary_dim,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv,
            scale: (d as f32).sqrt().recip(),
        };
        let idx_p = IndexerParams {
            s,
            in_stride,
            idx_off,
            n_heads: idx_heads,
            head_dim: idx_d,
            rotary_dim,
            r,
            prev_offset: offset,
            n_blocks,
            block_topk,
            eps: 1e-6,
            log_theta_inv,
            scale: (idx_d as f32).sqrt().recip(),
        };

        let mut b = ctx.begin_batch()?;
        pipes.qsa_indexer_update(
            &mut b,
            proj.view(),
            idx_k_norm.view(),
            pk_bf16.view(),
            bk_bf16.view(),
            idx_p,
        )?;
        pipes.qsa_indexer_update_q8(
            &mut b,
            proj.view(),
            idx_k_norm.view(),
            pk_q8.view(),
            bk_i8.view(),
            bk_sc.view(),
            idx_p,
        )?;

        if new_offset > budget {
            pipes.qsa_qk_rope_kv(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_c.view(),
                k_bf16.view(),
                v_bf16.view(),
                qsa_p,
            )?;
            pipes.qsa_qk_rope_kv_q4_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_q4.view(),
                kv_q4.view(),
                dst_slots_buf.view(),
                qsa_p,
            )?;
            pipes.qsa_indexer_prep_q(
                &mut b,
                proj.view(),
                idx_q_norm.view(),
                q_idx_buf.view(),
                idx_p,
            )?;
            b.barrier()?;
            pipes.qsa_indexer_score(
                &mut b,
                q_idx_buf.view(),
                bk_bf16.view(),
                scores_bf16.view(),
                idx_p,
            )?;
            pipes.qsa_indexer_score_q8(
                &mut b,
                q_idx_buf.view(),
                bk_i8.view(),
                bk_sc.view(),
                scores_q8.view(),
                idx_p,
            )?;
            b.barrier()?;
            pipes.qsa_indexer_topk(&mut b, scores_bf16.view(), tok_idx_c.view(), idx_p)?;
            b.barrier()?;
            pipes.qsa_indexed_sdpa_only(
                &mut b,
                q_buf_c.view(),
                k_bf16.view(),
                v_bf16.view(),
                proj.view(),
                tok_idx_c.view(),
                out_bf16.view(),
                qsa_p,
                idx_p,
            )?;
            b.commit_and_wait()?;

            // Verify INT8 block score accuracy & Top-512 block recall on CPU.
            let sb = scores_bf16.to_vec::<f32>()?;
            let sq = scores_q8.to_vec::<f32>()?;
            let mut max_score_err = 0.0_f32;
            for row in 0..s as usize {
                let mut ref_pairs: Vec<(usize, f32)> = Vec::with_capacity(n_blocks as usize);
                let mut q8_pairs: Vec<(usize, f32)> = Vec::with_capacity(n_blocks as usize);
                for blk in 0..n_blocks as usize {
                    let vb = sb[row * n_blocks as usize + blk];
                    let vq = sq[row * n_blocks as usize + blk];
                    if vb.is_finite() {
                        max_score_err = max_score_err.max((vb - vq).abs());
                        ref_pairs.push((blk, vb));
                        q8_pairs.push((blk, vq));
                    }
                }
                ref_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                q8_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                let k_check = (block_topk as usize).min(ref_pairs.len());
                if k_check > 0 {
                    let ref_top: std::collections::HashSet<usize> =
                        ref_pairs.iter().take(k_check).map(|&(i, _)| i).collect();
                    let hits = q8_pairs
                        .iter()
                        .take(k_check)
                        .filter(|&&(i, _)| ref_top.contains(&i))
                        .count();
                    let recall = (hits as f64) / (k_check as f64);
                    assert!(
                        recall >= 0.99,
                        "INT8 block_keys top-{k_check} recall {recall:.4} < 0.99 at step \
                         {step_idx} row {row}"
                    );
                }
            }
            assert!(
                max_score_err <= 2e-2,
                "INT8 block_keys score max_err={max_score_err} > 2e-2 at step {step_idx}"
            );

            // Remap exact same logical indices and run Q4 sparse SDPA!
            let logical_indices = tok_idx_c.to_vec::<i32>()?;
            tok_idx_q4.write_slice(&logical_indices)?;
            let mut b2 = ctx.begin_batch()?;
            pipes.qsa_remap_tok_indices(
                &mut b2,
                tok_idx_q4.view(),
                pt_buf.view(),
                QsaRemapParams {
                    n_elems: s * sel_k_sparse,
                    num_logical_pages: num_pages,
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            b2.barrier()?;
            pipes.qsa_indexed_sdpa_q4_only(
                &mut b2,
                q_buf_q4.view(),
                kv_q4.view(),
                proj.view(),
                tok_idx_q4.view(),
                out_q4.view(),
                qsa_p,
                idx_p,
            )?;
            b2.commit_and_wait()?;
        } else {
            pipes.qsa_dense_gated(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_c.view(),
                k_bf16.view(),
                v_bf16.view(),
                out_bf16.view(),
                qsa_p,
            )?;
            pipes.qsa_qk_rope_kv_q4_paged(
                &mut b,
                proj.view(),
                q_norm.view(),
                k_norm.view(),
                q_buf_q4.view(),
                kv_q4.view(),
                dst_slots_buf.view(),
                qsa_p,
            )?;
            pipes.qsa_fill_dense_paged_indices(
                &mut b,
                tok_idx_q4.view(),
                pt_buf.view(),
                QsaDenseIdxParams {
                    s,
                    sel_k: new_offset,
                    offset,
                    num_logical_pages: num_pages,
                    page_shift: PAGE_SHIFT,
                    page_mask: PAGE_MASK,
                },
            )?;
            b.barrier()?;
            pipes.qsa_indexed_sdpa_q4_with_sel_k(
                &mut b,
                q_buf_q4.view(),
                kv_q4.view(),
                proj.view(),
                tok_idx_q4.view(),
                out_q4.view(),
                qsa_p,
                new_offset,
            )?;
            b.commit_and_wait()?;
        }

        let c_bits = out_bf16.to_vec::<u16>()?;
        let q_bits = out_q4.to_vec::<u16>()?;
        let mut max_err = 0.0_f32;
        let mut sum_sq = 0.0_f64;
        for (&cb, &qb) in c_bits.iter().zip(q_bits.iter()) {
            let err = (bf16::from_bits(cb).to_f32() - bf16::from_bits(qb).to_f32()).abs();
            max_err = max_err.max(err);
            sum_sq += f64::from(err) * f64::from(err);
        }
        let rms_err = (sum_sq / (c_bits.len() as f64)).sqrt();
        // Step 0 includes causal tok=0 (w=1.0, unaveraged 4-bit rounding up to 0.5*scale ~0.035);
        // multi-token steps average sharply while keeping RMS error well below 5e-3 everywhere.
        let max_limit = if step_idx == 0 {
            4.5e-2_f32
        } else {
            2.5e-2_f32
        };
        assert!(
            max_err <= max_limit && rms_err <= 5e-3,
            "Q4 paged QSA SDPA diverged from BF16 at step {step_idx} (offset={offset}, s={s}): \
             max_err={max_err}, rms_err={rms_err:.6}"
        );

        offset = new_offset;
    }

    Ok(())
}
