//! MoE routing, grouped prefill, and small-M fused shared/dedup MoE kernel conformance checks.

use anyhow::Result;
use qwen4_rs_reference::{
    self as reference, AffineQuant, Rng,
    ops::{sigmoid, silu},
};
use tensa_qwen4_backend::{
    CommandList, DeviceBuffer, HcMixParams, MoeParams, Placement, Qwen4Backend, Qwen4Kernels,
};

use super::rb;
use crate::support::{bf16_buffer, read_bf16, upload_quant};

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
