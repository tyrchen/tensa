//! V4-P5 (`clade:DES-477`) 3-bit g64 mixed-precision routed MoE kernel parity & microbenchmark
//! tests (`moe_gate_up_swiglu_qmv_3b` + `moe_down_combine_qmv_3b`).

#![cfg(target_os = "macos")]

use std::time::Instant;

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, MoeParams, Placement, Qwen4Kernels, RequantParams,
};

fn dequant_3b_row(w: &[u8], s: &[u16], b: &[u16], row: usize, k: usize, g: usize) -> Vec<f32> {
    let row_bytes = (k * 3) / 8;
    let n_groups = k / g;
    let wp = &w[row * row_bytes..(row + 1) * row_bytes];
    let sp = &s[row * n_groups..(row + 1) * n_groups];
    let bp = &b[row * n_groups..(row + 1) * n_groups];
    let mut out = vec![0.0_f32; k];
    for (i, dst) in out.iter_mut().enumerate().take(k) {
        let grp = i >> 3;
        let rem = i & 7;
        let p = grp * 3;
        let bits24 = u32::from(wp[p]) | (u32::from(wp[p + 1]) << 8) | (u32::from(wp[p + 2]) << 16);
        let q = ((bits24 >> (rem * 3)) & 0x7) as f32;
        let gi = i / g;
        *dst = q.mul_add(
            bf16::from_bits(sp[gi]).to_f32(),
            bf16::from_bits(bp[gi]).to_f32(),
        );
    }
    out
}

#[test]
fn test_should_match_cpu_reference_for_3bit_moe_and_measure_3b_vs_4b_decode() {
    let ctx = MetalContext::open().expect("open Metal context");
    let pipes = Qwen4Kernels::load(&ctx).expect("load Qwen4Kernels");
    assert!(
        pipes.has_moe_3b(),
        "3-bit MoE kernels must load on Metal 3/4/4.1"
    );

    let e = 16_usize;
    let d = 2048_usize;
    let inter = 512_usize;
    let top_k = 8_usize;
    let g = 64_usize;
    let s = 2_usize;

    let mut rng = 0x3B00_40E0_2026_0001_u64;
    let next_u64 = |st: &mut u64| -> u64 {
        *st = st
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *st
    };
    let next_f32_s = |st: &mut u64, scale: f32| -> f32 {
        let u = ((next_u64(st) >> 40) as f32) / ((1_u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // Build synthetic 4-bit g64 routed MoE weights and requantize to 3-bit g64 on GPU!
    let gu_rows = e * inter;
    let dn_rows = e * d;
    let make_4b = |rows: usize, k: usize, st: &mut u64| {
        let w: Vec<u8> = (0..rows * k / 2)
            .map(|_| (next_u64(st) >> 56) as u8)
            .collect();
        let ng = k / g;
        let sc: Vec<u16> = (0..rows * ng)
            .map(|_| bf16::from_f32(next_f32_s(st, 0.02).abs() + 0.005).to_bits())
            .collect();
        let bi: Vec<u16> = (0..rows * ng)
            .map(|_| bf16::from_f32(-0.15 + next_f32_s(st, 0.05)).to_bits())
            .collect();
        (w, sc, bi)
    };
    let (gw4_h, gs4_h, gb4_h) = make_4b(gu_rows, d, &mut rng);
    let (uw4_h, us4_h, ub4_h) = make_4b(gu_rows, d, &mut rng);
    let (dw4_h, ds4_h, db4_h) = make_4b(dn_rows, inter, &mut rng);
    let mut next_f32 = |scale: f32| next_f32_s(&mut rng, scale);

    let gw4 = ctx.buffer_from_slice(&gw4_h).expect("gw4");
    let gs4 = ctx.buffer_from_slice(&gs4_h).expect("gs4");
    let gb4 = ctx.buffer_from_slice(&gb4_h).expect("gb4");
    let uw4 = ctx.buffer_from_slice(&uw4_h).expect("uw4");
    let us4 = ctx.buffer_from_slice(&us4_h).expect("us4");
    let ub4 = ctx.buffer_from_slice(&ub4_h).expect("ub4");
    let dw4 = ctx.buffer_from_slice(&dw4_h).expect("dw4");
    let ds4 = ctx.buffer_from_slice(&ds4_h).expect("ds4");
    let db4 = ctx.buffer_from_slice(&db4_h).expect("db4");

    let gw3 = ctx
        .alloc_zeroed_buffer(gu_rows * d * 3 / 8, Placement::Host)
        .expect("gw3");
    let gs3 = ctx
        .alloc_zeroed_buffer(gu_rows * (d / g) * 2, Placement::Host)
        .expect("gs3");
    let gb3 = ctx
        .alloc_zeroed_buffer(gu_rows * (d / g) * 2, Placement::Host)
        .expect("gb3");
    let uw3 = ctx
        .alloc_zeroed_buffer(gu_rows * d * 3 / 8, Placement::Host)
        .expect("uw3");
    let us3 = ctx
        .alloc_zeroed_buffer(gu_rows * (d / g) * 2, Placement::Host)
        .expect("us3");
    let ub3 = ctx
        .alloc_zeroed_buffer(gu_rows * (d / g) * 2, Placement::Host)
        .expect("ub3");
    let dw3 = ctx
        .alloc_zeroed_buffer(dn_rows * inter * 3 / 8, Placement::Host)
        .expect("dw3");
    let ds3 = ctx
        .alloc_zeroed_buffer(dn_rows * (inter / g) * 2, Placement::Host)
        .expect("ds3");
    let db3 = ctx
        .alloc_zeroed_buffer(dn_rows * (inter / g) * 2, Placement::Host)
        .expect("db3");

    let gu_rp = RequantParams {
        n: gu_rows as u32,
        k: d as u32,
        src_bits: 4,
        src_g: g as u32,
        dst_bits: 3,
    };
    let dn_rp = RequantParams {
        n: dn_rows as u32,
        k: inter as u32,
        src_bits: 4,
        src_g: g as u32,
        dst_bits: 3,
    };
    let mut rb = ctx.begin_concurrent_batch(true).expect("requant batch");
    pipes
        .requantize_affine_g64(
            &mut rb,
            gw4.view(),
            gs4.view(),
            gb4.view(),
            gw3.view(),
            gs3.view(),
            gb3.view(),
            gu_rp,
        )
        .expect("req g");
    pipes
        .requantize_affine_g64(
            &mut rb,
            uw4.view(),
            us4.view(),
            ub4.view(),
            uw3.view(),
            us3.view(),
            ub3.view(),
            gu_rp,
        )
        .expect("req u");
    pipes
        .requantize_affine_g64(
            &mut rb,
            dw4.view(),
            ds4.view(),
            db4.view(),
            dw3.view(),
            ds3.view(),
            db3.view(),
            dn_rp,
        )
        .expect("req d");
    rb.commit_and_wait().expect("wait requant");

    let x_h: Vec<u16> = (0..s * d)
        .map(|_| bf16::from_f32(next_f32(0.5)).to_bits())
        .collect();
    let top_idx_h: Vec<i32> = (0..s * top_k).map(|i| ((i * 3 + 1) % e) as i32).collect();
    let top_w_h: Vec<f32> = (0..s * top_k)
        .map(|i| 0.08 + 0.01 * ((i % top_k) as f32))
        .collect();
    let sh_out_h: Vec<u16> = (0..s * d)
        .map(|_| bf16::from_f32(next_f32(0.4)).to_bits())
        .collect();
    let sh_gate_h: Vec<u16> = (0..s)
        .map(|_| bf16::from_f32(next_f32(1.0)).to_bits())
        .collect();

    let x_buf = ctx.buffer_from_slice(&x_h).expect("x");
    let idx_buf = ctx.buffer_from_slice(&top_idx_h).expect("idx");
    let w_buf = ctx.buffer_from_slice(&top_w_h).expect("w");
    let sh_out_buf = ctx.buffer_from_slice(&sh_out_h).expect("sh_out");
    let sh_gate_buf = ctx.buffer_from_slice(&sh_gate_h).expect("sh_gate");
    let inter_buf = ctx
        .alloc_zeroed_buffer(s * top_k * inter * 2, Placement::Host)
        .expect("inter");
    let out_buf = ctx
        .alloc_zeroed_buffer(s * d * 2, Placement::Host)
        .expect("out");

    let moe_p = MoeParams {
        s: s as u32,
        d: d as u32,
        i: inter as u32,
        e: e as u32,
        top_k: top_k as u32,
        g: g as u32,
    };

    let mut b = ctx.begin_concurrent_batch(true).expect("run 3b");
    pipes
        .moe_gate_up_swiglu_3b(
            &mut b,
            x_buf.view(),
            idx_buf.view(),
            gw3.view(),
            gs3.view(),
            gb3.view(),
            uw3.view(),
            us3.view(),
            ub3.view(),
            inter_buf.view(),
            moe_p,
        )
        .expect("gu3");
    b.barrier().expect("bar");
    pipes
        .moe_down_combine_3b(
            &mut b,
            inter_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            dw3.view(),
            ds3.view(),
            db3.view(),
            sh_out_buf.view(),
            sh_gate_buf.view(),
            out_buf.view(),
            moe_p,
        )
        .expect("dn3");
    b.commit_and_wait().expect("wait 3b");

    // Exact CPU reference over the GPU-requantized 3-bit tensors!
    let gw3_h: Vec<u8> = gw3.to_vec().expect("read gw3");
    let gs3_h: Vec<u16> = gs3.to_vec().expect("read gs3");
    let gb3_h: Vec<u16> = gb3.to_vec().expect("read gb3");
    let uw3_h: Vec<u8> = uw3.to_vec().expect("read uw3");
    let us3_h: Vec<u16> = us3.to_vec().expect("read us3");
    let ub3_h: Vec<u16> = ub3.to_vec().expect("read ub3");
    let dw3_h: Vec<u8> = dw3.to_vec().expect("read dw3");
    let ds3_h: Vec<u16> = ds3.to_vec().expect("read ds3");
    let db3_h: Vec<u16> = db3.to_vec().expect("read db3");
    let gpu_out: Vec<u16> = out_buf.to_vec().expect("read out");

    let mut max_diff = 0.0_f32;
    for tok in 0..s {
        let x_f: Vec<f32> = (0..d)
            .map(|i| bf16::from_bits(x_h[tok * d + i]).to_f32())
            .collect();
        let mut inter_slots = vec![vec![0.0_f32; inter]; top_k];
        for slot in 0..top_k {
            let ex = top_idx_h[tok * top_k + slot] as usize;
            for (r, dst) in inter_slots[slot].iter_mut().enumerate().take(inter) {
                let gr = dequant_3b_row(&gw3_h, &gs3_h, &gb3_h, ex * inter + r, d, g);
                let ur = dequant_3b_row(&uw3_h, &us3_h, &ub3_h, ex * inter + r, d, g);
                let gv: f32 = gr.iter().zip(&x_f).map(|(a, b)| a * b).sum();
                let uv: f32 = ur.iter().zip(&x_f).map(|(a, b)| a * b).sum();
                let silu = gv / (1.0 + (-gv).exp());
                *dst = bf16::from_f32(silu * uv).to_f32();
            }
        }
        let sg = 1.0 / (1.0 + (-bf16::from_bits(sh_gate_h[tok]).to_f32()).exp());
        for r in 0..d {
            let mut acc = 0.0_f32;
            for slot in 0..top_k {
                let ex = top_idx_h[tok * top_k + slot] as usize;
                let wt = top_w_h[tok * top_k + slot];
                let dr = dequant_3b_row(&dw3_h, &ds3_h, &db3_h, ex * d + r, inter, g);
                let dot: f32 = dr.iter().zip(&inter_slots[slot]).map(|(a, b)| a * b).sum();
                acc += wt * dot;
            }
            let sh = bf16::from_bits(sh_out_h[tok * d + r]).to_f32();
            let ref_v = sg.mul_add(sh, acc);
            let gpu_v = bf16::from_bits(gpu_out[tok * d + r]).to_f32();
            max_diff = max_diff.max((ref_v - gpu_v).abs());
        }
    }
    println!("[V4-P5 MoE 3-bit g64 S={s}] max_diff={max_diff:.6}");
    assert!(
        max_diff < 0.05,
        "3-bit MoE max_diff={max_diff:.6} exceeded 0.05"
    );

    // Quick S=1 microbenchmark: 3-bit vs 4-bit active MoE layer latency (40 layers equivalent)
    let p1 = MoeParams { s: 1, ..moe_p };
    let iters = 40_usize;
    let t3 = Instant::now();
    let mut b3 = ctx.begin_concurrent_batch(true).expect("b3");
    for _ in 0..iters {
        pipes
            .moe_gate_up_swiglu_3b(
                &mut b3,
                x_buf.view(),
                idx_buf.view(),
                gw3.view(),
                gs3.view(),
                gb3.view(),
                uw3.view(),
                us3.view(),
                ub3.view(),
                inter_buf.view(),
                p1,
            )
            .expect("gu3");
        b3.barrier().expect("b");
        pipes
            .moe_down_combine_3b(
                &mut b3,
                inter_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                dw3.view(),
                ds3.view(),
                db3.view(),
                sh_out_buf.view(),
                sh_gate_buf.view(),
                out_buf.view(),
                p1,
            )
            .expect("dn3");
        b3.barrier().expect("b");
    }
    b3.commit_and_wait().expect("w3");
    let ms3 = t3.elapsed().as_secs_f64() * 1e3;

    let t4 = Instant::now();
    let mut b4 = ctx.begin_concurrent_batch(true).expect("b4");
    for _ in 0..iters {
        pipes
            .moe_gate_up_swiglu_4b(
                &mut b4,
                x_buf.view(),
                idx_buf.view(),
                gw4.view(),
                gs4.view(),
                gb4.view(),
                uw4.view(),
                us4.view(),
                ub4.view(),
                inter_buf.view(),
                p1,
            )
            .expect("gu4");
        b4.barrier().expect("b");
        pipes
            .moe_down_combine_4b(
                &mut b4,
                inter_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                dw4.view(),
                ds4.view(),
                db4.view(),
                sh_out_buf.view(),
                sh_gate_buf.view(),
                out_buf.view(),
                p1,
            )
            .expect("dn4");
        b4.barrier().expect("b");
    }
    b4.commit_and_wait().expect("w4");
    let ms4 = t4.elapsed().as_secs_f64() * 1e3;
    println!(
        "[V4-P5 MoE S=1 40-layer eq] 3b={ms3:.2} ms vs 4b={ms4:.2} ms ({:.2}x)",
        ms4 / ms3
    );
}
