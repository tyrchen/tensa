//! Phase M1 (`clade:DES-398`) operator speed profile for Native Metal 4 end-to-end fused
//! 256-expert MoE (`S=1, 3, 4`), prefill MoE (per-token QMV vs sorted grouped), GDN core, and QSA
//! sparse attention on Apple Silicon.
//!
//! Weights are random valid affine-quantized tensors ([`AffineQuant::random`]); kernel
//! correctness is covered by the `qwen4-rs-metal-runtime` parity tests against
//! `qwen4-rs-reference`.

use std::time::Instant;

use anyhow::Result;
use qwen4_rs_reference::{AffineQuant, Rng, bf16};
use tensa_metal::{MetalBuffer, MetalContext};
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, GdnParams, IndexerParams, MoeParams, Placement, QsaParams,
    Qwen4Kernels,
};

fn bf16_buffer(ctx: &MetalContext, values: &[f32]) -> Result<MetalBuffer> {
    Ok(ctx.buffer_from_slice(&bf16::to_bits(values))?)
}

/// Uploads a random 4-bit g64 expert stack `[experts * rows, cols]` as (codes, scales, biases).
fn random_experts(
    ctx: &MetalContext,
    rng: &mut Rng,
    rows: usize,
    cols: usize,
) -> Result<(MetalBuffer, MetalBuffer, MetalBuffer)> {
    let q = AffineQuant::random(rng, rows, cols, 4, 64, 0.15)?;
    Ok((
        ctx.buffer_from_slice(q.packed())?,
        ctx.buffer_from_slice(q.scales_bits())?,
        ctx.buffer_from_slice(q.biases_bits())?,
    ))
}

#[allow(clippy::print_stdout)]
fn main() -> Result<()> {
    let ctx = MetalContext::new()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    let (d, i_dim, e, top_k) = (2048_i32, 512_i32, 256_i32, 8_i32);

    let mut rng = Rng::new(0x4d31_4f50);
    let (eu, iu, du) = (e as usize, i_dim as usize, d as usize);
    let gate_w_buf = bf16_buffer(&ctx, &rng.normal(eu * du, 0.05))?;
    let (gw_buf, gs_buf, gb_buf) = random_experts(&ctx, &mut rng, eu * iu, du)?;
    let (uw_buf, us_buf, ub_buf) = random_experts(&ctx, &mut rng, eu * iu, du)?;
    let (dw_buf, ds_buf, db_buf) = random_experts(&ctx, &mut rng, eu * du, iu)?;

    println!(
        "{:<32} | {:>9} | {:>10}",
        "256-Expert Top-8 MoE (1 layer)", "M4 (us)", "40L (ms)"
    );
    println!("{}", "-".repeat(57));

    for s in [1_i32, 3_i32, 4_i32] {
        const B: usize = 8;
        const ITERS: usize = 10;

        let su = s as usize;
        let x_buf = bf16_buffer(&ctx, &rng.normal(su * du, 0.25))?;
        let sh_buf = bf16_buffer(&ctx, &rng.normal(su * du, 0.2))?;
        let sg_buf = bf16_buffer(&ctx, &rng.normal(su, 0.5))?;
        let logits_buf = ctx.alloc_buffer((s * e) as usize * 4, Placement::Device)?;
        let idx_buf = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Device)?;
        let wt_buf = ctx.alloc_buffer((s * top_k) as usize * 4, Placement::Device)?;
        let inter_buf = ctx.alloc_buffer((s * top_k * i_dim) as usize * 2, Placement::Device)?;
        let out_buf = ctx.alloc_buffer((s * d) as usize * 2, Placement::Device)?;
        let params = MoeParams {
            s: s as u32,
            d: d as u32,
            i: i_dim as u32,
            e: e as u32,
            top_k: top_k as u32,
            g: 64,
        };

        for _ in 0..2 {
            let mut batch = ctx.begin_batch()?;
            for _ in 0..B {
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
                    gw_buf.view(),
                    gs_buf.view(),
                    gb_buf.view(),
                    uw_buf.view(),
                    us_buf.view(),
                    ub_buf.view(),
                    inter_buf.view(),
                    params,
                )?;
                pipes.moe_down_combine_4b(
                    &mut batch,
                    inter_buf.view(),
                    idx_buf.view(),
                    wt_buf.view(),
                    dw_buf.view(),
                    ds_buf.view(),
                    db_buf.view(),
                    sh_buf.view(),
                    sg_buf.view(),
                    out_buf.view(),
                    params,
                )?;
            }
            batch.commit_and_wait()?;
        }
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let mut batch = ctx.begin_batch()?;
            for _ in 0..B {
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
                    gw_buf.view(),
                    gs_buf.view(),
                    gb_buf.view(),
                    uw_buf.view(),
                    us_buf.view(),
                    ub_buf.view(),
                    inter_buf.view(),
                    params,
                )?;
                pipes.moe_down_combine_4b(
                    &mut batch,
                    inter_buf.view(),
                    idx_buf.view(),
                    wt_buf.view(),
                    dw_buf.view(),
                    ds_buf.view(),
                    db_buf.view(),
                    sh_buf.view(),
                    sg_buf.view(),
                    out_buf.view(),
                    params,
                )?;
            }
            batch.commit_and_wait()?;
        }
        let m4_us = t1.elapsed().as_secs_f64() * 1e6 / (ITERS * B) as f64;
        println!(
            "{:<32} | {:>9.1} | {:>10.2}",
            format!("MoE 256e Top-8 S={s}"),
            m4_us,
            m4_us * 40.0 / 1000.0
        );
    }

    // -----------------------------------------------------------------------
    // Prefill S=512 Component Profiler (MoE QMV vs Grouped, GDN, QSA)
    // -----------------------------------------------------------------------
    println!("\n=== Prefill S=512 Component Breakdown (Apple M5 Pro) ===");
    for s in [256_u32, 512_u32] {
        let su = s as usize;
        let x_buf = bf16_buffer(&ctx, &rng.normal(su * du, 0.25))?;
        let sh_buf = bf16_buffer(&ctx, &rng.normal(su * du, 0.2))?;
        let sg_buf = bf16_buffer(&ctx, &rng.normal(su, 0.5))?;
        let logits_buf = ctx.alloc_buffer((s as usize) * (e as usize) * 4, Placement::Device)?;
        let idx_buf = ctx.alloc_buffer((s as usize) * (top_k as usize) * 4, Placement::Device)?;
        let wt_buf = ctx.alloc_buffer((s as usize) * (top_k as usize) * 4, Placement::Device)?;
        let inter_buf = ctx.alloc_buffer(
            (s as usize) * (top_k as usize) * (i_dim as usize) * 2,
            Placement::Device,
        )?;
        let out_buf = ctx.alloc_buffer((s as usize) * (d as usize) * 2, Placement::Device)?;
        let offsets = ctx.alloc_buffer((e as usize * 2 + 2) * 4, Placement::Device)?;
        let sorted_slots =
            ctx.alloc_buffer((s as usize) * (top_k as usize) * 4, Placement::Device)?;
        let expert_out = ctx.alloc_buffer(
            (s as usize) * (top_k as usize) * (d as usize) * 2,
            Placement::Device,
        )?;
        let params = MoeParams {
            s,
            d: d as u32,
            i: i_dim as u32,
            e: e as u32,
            top_k: top_k as u32,
            g: 64,
        };

        // Warmup + time OLD QMV MoE
        let mut b = ctx.begin_batch()?;
        pipes.moe_router_topk(
            &mut b,
            x_buf.view(),
            gate_w_buf.view(),
            logits_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            params,
        )?;
        b.commit_and_wait()?;

        let mut b = ctx.begin_batch()?;
        pipes.moe_gate_up_swiglu_4b(
            &mut b,
            x_buf.view(),
            idx_buf.view(),
            gw_buf.view(),
            gs_buf.view(),
            gb_buf.view(),
            uw_buf.view(),
            us_buf.view(),
            ub_buf.view(),
            inter_buf.view(),
            params,
        )?;
        pipes.moe_down_combine_4b(
            &mut b,
            inter_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            dw_buf.view(),
            ds_buf.view(),
            db_buf.view(),
            sh_buf.view(),
            sg_buf.view(),
            out_buf.view(),
            params,
        )?;
        b.commit_and_wait()?;

        let t0 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            pipes.moe_gate_up_swiglu_4b(
                &mut b,
                x_buf.view(),
                idx_buf.view(),
                gw_buf.view(),
                gs_buf.view(),
                gb_buf.view(),
                uw_buf.view(),
                us_buf.view(),
                ub_buf.view(),
                inter_buf.view(),
                params,
            )?;
            pipes.moe_down_combine_4b(
                &mut b,
                inter_buf.view(),
                idx_buf.view(),
                wt_buf.view(),
                dw_buf.view(),
                ds_buf.view(),
                db_buf.view(),
                sh_buf.view(),
                sg_buf.view(),
                out_buf.view(),
                params,
            )?;
            b.commit_and_wait()?;
        }
        let qmv_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;

        // Warmup + time NEW Grouped MoE
        let mut b = ctx.begin_batch()?;
        pipes.moe_grouped_prefill_4b(
            &mut b,
            x_buf.view(),
            idx_buf.view(),
            wt_buf.view(),
            gw_buf.view(),
            gs_buf.view(),
            gb_buf.view(),
            uw_buf.view(),
            us_buf.view(),
            ub_buf.view(),
            dw_buf.view(),
            ds_buf.view(),
            db_buf.view(),
            sh_buf.view(),
            sg_buf.view(),
            offsets.view(),
            sorted_slots.view(),
            inter_buf.view(),
            expert_out.view(),
            out_buf.view(),
            params,
        )?;
        b.commit_and_wait()?;

        let t1 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            pipes.moe_grouped_prefill_4b(
                &mut b,
                x_buf.view(),
                idx_buf.view(),
                wt_buf.view(),
                gw_buf.view(),
                gs_buf.view(),
                gb_buf.view(),
                uw_buf.view(),
                us_buf.view(),
                ub_buf.view(),
                dw_buf.view(),
                ds_buf.view(),
                db_buf.view(),
                sh_buf.view(),
                sg_buf.view(),
                offsets.view(),
                sorted_slots.view(),
                inter_buf.view(),
                expert_out.view(),
                out_buf.view(),
                params,
            )?;
            b.commit_and_wait()?;
        }
        let grp_ms = t1.elapsed().as_secs_f64() * 1e3 / 4.0;

        println!(
            " S={s:>3} MoE 1L: Old QMV={qmv_ms:.2} ms (40L={:.0} ms) | New Grouped={grp_ms:.2} ms \
             (40L={:.0} ms) | Speedup={:.2}x",
            qmv_ms * 40.0,
            grp_ms * 40.0,
            qmv_ms / grp_ms
        );
    }

    // Time 1L GDN core at S=512 AND 1L QSA sparse indexed at S=512, kv_len=8192
    {
        let s = 512_u32;
        let in_stride = 12_352_u32;
        let proj = ctx.alloc_buffer((s * in_stride) as usize * 2, Placement::Device)?;
        let conv_a = ctx.alloc_buffer(3 * 8192 * 2, Placement::Device)?;
        let conv_b = ctx.alloc_buffer(3 * 8192 * 2, Placement::Device)?;
        let conv_w = ctx.alloc_buffer(4 * 8192 * 2, Placement::Device)?;
        let a_log = ctx.alloc_buffer(32 * 4, Placement::Device)?;
        let dt_b = ctx.alloc_buffer(32 * 4, Placement::Device)?;
        let nw = ctx.alloc_buffer(128 * 2, Placement::Device)?;
        let st = ctx.alloc_buffer(32 * 128 * 128 * 4, Placement::Device)?;
        let qb = ctx.alloc_buffer((s * 16 * 128) as usize * 2, Placement::Device)?;
        let kb = ctx.alloc_buffer((s * 16 * 128) as usize * 2, Placement::Device)?;
        let vb = ctx.alloc_buffer((s * 32 * 128) as usize * 2, Placement::Device)?;
        let gb = ctx.alloc_buffer((s * 32) as usize * 4, Placement::Device)?;
        let bb = ctx.alloc_buffer((s * 32) as usize * 4, Placement::Device)?;
        let yb = ctx.alloc_buffer((s * 32 * 128) as usize * 2, Placement::Device)?;
        let outb = ctx.alloc_buffer((s * 32 * 128) as usize * 2, Placement::Device)?;
        let gp = GdnParams {
            s,
            hk: 16,
            hv: 32,
            d: 128,
            conv_k: 4,
            in_stride,
            z_off: 8192,
            b_off: 12288,
            a_off: 12320,
            use_sigmoid: 1,
            eps: 1e-6,
        };
        let mut b = ctx.begin_batch()?;
        pipes.gdn_core(
            &mut b,
            proj.view(),
            conv_a.view(),
            conv_b.view(),
            conv_w.view(),
            a_log.view(),
            dt_b.view(),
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
            gp,
        )?;
        b.commit_and_wait()?;
        let t0 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            pipes.gdn_core(
                &mut b,
                proj.view(),
                conv_a.view(),
                conv_b.view(),
                conv_w.view(),
                a_log.view(),
                dt_b.view(),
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
                gp,
            )?;
            b.commit_and_wait()?;
        }
        let gdn_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;
        println!(
            " S=512 GDN core 1L: {gdn_ms:.2} ms (30L={:.0} ms)",
            gdn_ms * 30.0
        );
    }

    {
        let s = 512_u32;
        let max_ctx = 8192_u32;
        let offset = 6144_u32;
        let in_stride = 10_880_u32;
        let proj = ctx.alloc_buffer((s * in_stride) as usize * 2, Placement::Device)?;
        let qw = ctx.alloc_buffer(256 * 2, Placement::Device)?;
        let kw = ctx.alloc_buffer(256 * 2, Placement::Device)?;
        let iqw = ctx.alloc_buffer(128 * 2, Placement::Device)?;
        let ikw = ctx.alloc_buffer(128 * 2, Placement::Device)?;
        let qbuf = ctx.alloc_buffer((s * 16 * 256) as usize * 2, Placement::Device)?;
        let qidx = ctx.alloc_buffer((s * 4 * 128) as usize * 2, Placement::Device)?;
        let kc = ctx.alloc_buffer((2 * max_ctx * 256) as usize * 2, Placement::Device)?;
        let vc = ctx.alloc_buffer((2 * max_ctx * 256) as usize * 2, Placement::Device)?;
        let pend = ctx.alloc_buffer(4 * 128 * 2, Placement::Device)?;
        let bkeys = ctx.alloc_buffer((max_ctx / 4) as usize * 128 * 2, Placement::Device)?;
        let scores = ctx.alloc_buffer((s * (max_ctx / 4)) as usize * 4, Placement::Device)?;
        let tids = ctx.alloc_buffer((s * 513 * 4) as usize * 4, Placement::Device)?;
        let outb = ctx.alloc_buffer((s * 16 * 256) as usize * 2, Placement::Device)?;
        let qp = QsaParams {
            s,
            hq: 16,
            hk: 2,
            d: 256,
            in_stride,
            k_off: 8192,
            v_off: 8704,
            rotary_dim: 64,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (256.0_f32).sqrt().recip(),
        };
        let ip = IndexerParams {
            s,
            in_stride,
            idx_off: 9216,
            n_heads: 4,
            head_dim: 128,
            rotary_dim: 64,
            r: 4,
            prev_offset: offset,
            n_blocks: (offset + s) / 4,
            block_topk: 512,
            eps: 1e-6,
            log_theta_inv: -2.0_f32 * (1e7_f32).log2() / 64.0,
            scale: (128.0_f32).sqrt().recip(),
        };
        let mut b = ctx.begin_batch()?;
        pipes.qsa_indexer_update(
            &mut b,
            proj.view(),
            ikw.view(),
            pend.view(),
            bkeys.view(),
            ip,
        )?;
        pipes.qsa_indexed_gated(
            &mut b,
            proj.view(),
            qw.view(),
            kw.view(),
            iqw.view(),
            qbuf.view(),
            qidx.view(),
            kc.view(),
            vc.view(),
            bkeys.view(),
            scores.view(),
            tids.view(),
            outb.view(),
            qp,
            ip,
        )?;
        b.commit_and_wait()?;
        let t0 = Instant::now();
        for _ in 0..4 {
            let mut b = ctx.begin_batch()?;
            pipes.qsa_indexer_update(
                &mut b,
                proj.view(),
                ikw.view(),
                pend.view(),
                bkeys.view(),
                ip,
            )?;
            pipes.qsa_indexed_gated(
                &mut b,
                proj.view(),
                qw.view(),
                kw.view(),
                iqw.view(),
                qbuf.view(),
                qidx.view(),
                kc.view(),
                vc.view(),
                bkeys.view(),
                scores.view(),
                tids.view(),
                outb.view(),
                qp,
                ip,
            )?;
            b.commit_and_wait()?;
        }
        let qsa_ms = t0.elapsed().as_secs_f64() * 1e3 / 4.0;
        println!(
            " S=512 QSA Sparse (kv=6656) 1L: {qsa_ms:.2} ms (10L={:.0} ms)",
            qsa_ms * 10.0
        );
    }

    Ok(())
}
