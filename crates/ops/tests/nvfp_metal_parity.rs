//! Apple Metal GPU parity tests for `SharedNvfpOps` (`NVFP4 [1,16]`, `MXFP8 [1,32]`, fused sparse
//! MoE with `SiTU-GLU`, `Softcap`, and per-head `QK L2-Clip + Log-Scale`) (`clade:DES-525`,
//! `clade:RES-290`).

#![cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "infer-bf16"),
    feature = "cuda"
))]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, dequantize_mxfp8_block32_to_f32,
    dequantize_nvfp4_block16_to_f32,
};
#[cfg(feature = "cuda")]
use tensa_cuda::CudaContext as TestBackend;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
use tensa_metal::MetalContext as TestBackend;
#[cfg(feature = "cuda")]
use tensa_ops::cuda::SharedOpsLibrary;
#[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
use tensa_ops::metal::SharedOpsLibrary;
use tensa_ops::{
    Mxfp8View, Nvfp4View, NvfpMoeParams, QkL2ClipLogScaleParams, SharedNvfpOps, SituGluParams,
};

fn open_test_backend() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        TestBackend::with_ordinal(0).ok().map(Arc::new)
    }
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    {
        TestBackend::new().ok().map(Arc::new)
    }
}

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    u * 2.0 - 1.0
}

fn cpu_situ(x: f32, beta: f32) -> f32 {
    beta * (x / beta).tanh() / (1.0 + (-x).exp())
}

fn cpu_softcap(x: f32, beta: f32) -> f32 {
    beta * (x / beta).tanh()
}

#[test]
fn test_should_match_cpu_reference_for_nvfp4_and_mxfp8_simt_and_nax() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    let mut seed = 77u64;
    let (n, k) = (128usize, 128usize);

    // --- NVFP4: test both M=1 (SIMT) and M=16 (NAX on Metal 4+) ---
    let mut w_pk = vec![0u8; n * (k / 2)];
    for b in &mut w_pk {
        let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        *b = lo | (hi << 4);
    }
    let mut w_sc = vec![0u8; n * (k / 16)];
    for s in &mut w_sc {
        *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
    }
    let outer = 1.5_f32 / (448.0 * 6.0);
    let w_deq = dequantize_nvfp4_block16_to_f32(&w_pk, &w_sc, outer, n, k).expect("deq nvfp4");
    let w_buf = dev.buffer_from_slice(&w_pk).expect("w_buf");
    let ws_buf = dev.buffer_from_slice(&w_sc).expect("ws_buf");

    for &m in &[1usize, 16usize] {
        let a: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let mut expected = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0_f32;
                for ki in 0..k {
                    acc += a[mi * k + ki].to_f32() * w_deq[ni * k + ki];
                }
                expected[mi * n + ni] = acc;
            }
        }
        let a_buf = dev.buffer_from_slice(&a).expect("a_buf");
        let out_buf = dev
            .alloc_zeroed_buffer(m * n * 4, Placement::Host)
            .expect("out");
        let mut batch = dev.begin_batch().expect("batch");
        ops.linear_nvfp4(
            &mut batch,
            a_buf.view(),
            Nvfp4View {
                packed: w_buf.view(),
                scales: ws_buf.view(),
                outer_scale: outer,
                out_dim: n,
                in_dim: k,
            },
            out_buf.view(),
            m,
            true,
        )
        .expect("linear_nvfp4");
        batch.commit_and_wait().expect("wait");
        let got: Vec<f32> = out_buf.to_vec().expect("to_vec");
        let max_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(g, e)| (g - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-3, "NVFP4 M={m} max_diff={max_diff}");
    }

    // --- MXFP8: test both M=1 (SIMT) and M=16 (HW-NAX on Metal 4.1+) ---
    let mut w8 = vec![0u8; n * k];
    for b in &mut w8 {
        let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
        *b = sign | (((lcg(&mut seed) + 1.0) * 48.0) as u8).min(0x54);
    }
    let mut s8 = vec![0u8; n * (k / 32)];
    for s in &mut s8 {
        *s = 122 + (((lcg(&mut seed) + 1.0) * 3.0) as u8).min(5);
    }
    let w8_deq = dequantize_mxfp8_block32_to_f32(&w8, &s8, n, k).expect("deq mxfp8");
    let w8_buf = dev.buffer_from_slice(&w8).expect("w8_buf");
    let s8_buf = dev.buffer_from_slice(&s8).expect("s8_buf");

    for &m in &[1usize, 16usize] {
        let a: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let mut expected = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0_f32;
                for ki in 0..k {
                    acc += a[mi * k + ki].to_f32() * w8_deq[ni * k + ki];
                }
                expected[mi * n + ni] = acc;
            }
        }
        let a_buf = dev.buffer_from_slice(&a).expect("a_buf");
        let out_buf = dev
            .alloc_zeroed_buffer(m * n * 4, Placement::Host)
            .expect("out");
        let mut batch = dev.begin_batch().expect("batch");
        ops.linear_mxfp8(
            &mut batch,
            a_buf.view(),
            Mxfp8View {
                weights: w8_buf.view(),
                scales: s8_buf.view(),
                out_dim: n,
                in_dim: k,
            },
            out_buf.view(),
            m,
            true,
        )
        .expect("linear_mxfp8");
        batch.commit_and_wait().expect("wait");
        let got: Vec<f32> = out_buf.to_vec().expect("to_vec");
        let max_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(g, e)| (g - e).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-3, "MXFP8 M={m} max_diff={max_diff}");
    }
}

#[test]
fn test_should_match_cpu_reference_for_situ_softcap_and_qk_l2_clip_log_scale() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    let mut seed = 314u64;
    // 1. SiTU-GLU
    let (rows, inter) = (4usize, 64usize);
    let gu: Vec<f32> = (0..rows * 2 * inter)
        .map(|_| lcg(&mut seed) * 12.0)
        .collect();
    let gu_buf = dev.buffer_from_slice(&gu).expect("gu");
    let out_buf = dev
        .alloc_zeroed_buffer(rows * inter * 4, Placement::Host)
        .expect("out");
    let mut batch = dev.begin_batch().expect("batch");
    ops.situ_glu(
        &mut batch,
        gu_buf.view(),
        out_buf.view(),
        SituGluParams {
            num_rows: rows as u32,
            inter_dim: inter as u32,
            gate_beta: 4.0,
            up_beta: 25.0,
        },
        true,
    )
    .expect("situ_glu");
    batch.commit_and_wait().expect("wait");
    let got: Vec<f32> = out_buf.to_vec().expect("to_vec");
    for r in 0..rows {
        for c in 0..inter {
            let g = gu[r * 2 * inter + c];
            let u = gu[r * 2 * inter + inter + c];
            let exp = cpu_situ(g, 4.0) * cpu_softcap(u, 25.0);
            let tol = 1e-5 * exp.abs().max(1.0);
            assert!(
                (got[r * inter + c] - exp).abs() <= tol,
                "situ_glu r={r} c={c}: got={} exp={exp} tol={tol}",
                got[r * inter + c]
            );
        }
    }

    // 2. Softcap
    let sc_in: Vec<f32> = (0..128).map(|_| lcg(&mut seed) * 60.0).collect();
    let sc_in_buf = dev.buffer_from_slice(&sc_in).expect("sc_in");
    let sc_out_buf = dev
        .alloc_zeroed_buffer(128 * 4, Placement::Host)
        .expect("sc_out");
    let mut batch = dev.begin_batch().expect("batch");
    ops.softcap(
        &mut batch,
        sc_in_buf.view(),
        sc_out_buf.view(),
        128,
        30.0,
        true,
    )
    .expect("softcap");
    batch.commit_and_wait().expect("wait");
    let sc_got: Vec<f32> = sc_out_buf.to_vec().expect("to_vec");
    for (&a, &b) in sc_got.iter().zip(sc_in.iter()) {
        let exp = cpu_softcap(b, 30.0);
        let tol = 1e-5 * exp.abs().max(1.0);
        assert!((a - exp).abs() <= tol, "softcap got={a} exp={exp}");
    }

    // 3. QK L2-Clip + Log-Scale
    let (nt, nh, hd) = (3usize, 4usize, 64usize);
    let x: Vec<f32> = (0..nt * nh * hd).map(|_| lcg(&mut seed) * 5.0).collect();
    let scale: Vec<f32> = (0..nh * hd).map(|_| 1.0 + 0.2 * lcg(&mut seed)).collect();
    let pos_ids = [100u32, 8192u32, 32768u32];
    let x_buf = dev.buffer_from_slice(&x).expect("x");
    let s_buf = dev.buffer_from_slice(&scale).expect("scale");
    let p_buf = dev.buffer_from_slice(&pos_ids).expect("pos");
    let y_buf = dev
        .alloc_zeroed_buffer(nt * nh * hd * 4, Placement::Host)
        .expect("y");
    let params = QkL2ClipLogScaleParams {
        num_tokens: nt as u32,
        n_heads: nh as u32,
        head_dim: hd as u32,
        has_scale: 1,
        has_log_scale: 1,
        threshold: 22.627_417,
        eps: 1e-6,
        log_floor: 8192.0,
        log_alpha: 0.1,
        pad: 0,
    };
    let mut batch = dev.begin_batch().expect("batch");
    ops.qk_l2_clip_log_scale(
        &mut batch,
        x_buf.view(),
        Some(s_buf.view()),
        Some(p_buf.view()),
        y_buf.view(),
        params,
        true,
    )
    .expect("qk_l2_clip_log_scale");
    batch.commit_and_wait().expect("wait");
    let y_got: Vec<f32> = y_buf.to_vec().expect("to_vec");
    for (t, &pos) in pos_ids.iter().enumerate() {
        let ratio = ((pos + 1) as f32 / 8192.0).max(1.0);
        let tau = 1.0 + 0.1 * ratio.ln();
        for h in 0..nh {
            let base = (t * nh + h) * hd;
            let sbase = h * hd;
            let norm = (0..hd)
                .map(|d| (x[base + d] * scale[sbase + d]).powi(2))
                .sum::<f32>()
                .sqrt();
            let mult = (22.627_417_f32 / (norm + 1e-6)).min(1.0) * tau;
            for d in 0..hd {
                let exp = x[base + d] * scale[sbase + d] * mult;
                let tol = 1e-5 * exp.abs().max(1.0);
                assert!(
                    (y_got[base + d] - exp).abs() <= tol,
                    "mismatch t={t} h={h} d={d}: got={} exp={exp}",
                    y_got[base + d]
                );
            }
        }
    }
}

#[test]
fn test_should_match_cpu_reference_for_fused_nvfp4_and_mxfp8_moe() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    let mut seed = 555u64;
    let (nt, top_k, n_exp, d, inter) = (2usize, 2usize, 4usize, 64usize, 32usize);
    let x: Vec<bf16> = (0..nt * d)
        .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
        .collect();
    let topk_idx = [1u32, 3u32, 0u32, 2u32];
    let topk_w = [4.5f32, 3.5f32, 2.0f32, 6.0f32];
    let denom = 448.0f32 * 6.0f32;
    let amax13 = [1.2f32, 0.9, 1.5, 0.8];
    let amax2 = [1.0f32, 1.4, 0.7, 1.1];

    let mut w13_pk = vec![0u8; n_exp * (2 * inter) * (d / 2)];
    for b in &mut w13_pk {
        let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        *b = lo | (hi << 4);
    }
    let mut ws13 = vec![0u8; n_exp * (2 * inter) * (d / 16)];
    for s in &mut ws13 {
        *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
    }
    let mut w2_pk = vec![0u8; n_exp * d * (inter / 2)];
    for b in &mut w2_pk {
        let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        *b = lo | (hi << 4);
    }
    let mut ws2 = vec![0u8; n_exp * d * (inter / 16)];
    for s in &mut ws2 {
        *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
    }

    let mut expected = vec![0.0_f32; nt * d];
    for t in 0..nt {
        for k_i in 0..top_k {
            let e = topk_idx[t * top_k + k_i] as usize;
            let rw = topk_w[t * top_k + k_i];
            let w13_e = dequantize_nvfp4_block16_to_f32(
                &w13_pk[e * 2 * inter * (d / 2)..(e + 1) * 2 * inter * (d / 2)],
                &ws13[e * 2 * inter * (d / 16)..(e + 1) * 2 * inter * (d / 16)],
                amax13[e] / denom,
                2 * inter,
                d,
            )
            .expect("deq w13");
            let w2_e = dequantize_nvfp4_block16_to_f32(
                &w2_pk[e * d * (inter / 2)..(e + 1) * d * (inter / 2)],
                &ws2[e * d * (inter / 16)..(e + 1) * d * (inter / 16)],
                amax2[e] / denom,
                d,
                inter,
            )
            .expect("deq w2");
            let mut mid = vec![bf16::ZERO; inter];
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..d {
                    let xv = x[t * d + j].to_f32();
                    g += xv * w13_e[(2 * i) * d + j];
                    u += xv * w13_e[(2 * i + 1) * d + j];
                }
                mid[i] = bf16::from_f32(cpu_situ(g, 4.0) * cpu_softcap(u, 25.0));
            }
            for o in 0..d {
                let mut acc = 0.0f32;
                for i in 0..inter {
                    acc += mid[i].to_f32() * w2_e[o * inter + i];
                }
                expected[t * d + o] += acc * rw;
            }
        }
    }

    let x_buf = dev.buffer_from_slice(&x).expect("x");
    let w13_buf = dev.buffer_from_slice(&w13_pk).expect("w13");
    let ws13_buf = dev.buffer_from_slice(&ws13).expect("ws13");
    let a13_buf = dev.buffer_from_slice(&amax13).expect("a13");
    let w2_buf = dev.buffer_from_slice(&w2_pk).expect("w2");
    let ws2_buf = dev.buffer_from_slice(&ws2).expect("ws2");
    let a2_buf = dev.buffer_from_slice(&amax2).expect("a2");
    let idx_buf = dev.buffer_from_slice(&topk_idx).expect("idx");
    let rw_buf = dev.buffer_from_slice(&topk_w).expect("rw");
    let inter_buf = dev
        .alloc_zeroed_buffer(nt * top_k * inter * 2, Placement::Host)
        .expect("inter");
    let out_buf = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("out");

    let moe_p = NvfpMoeParams {
        num_tokens: nt as u32,
        top_k: top_k as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        gate_softcap: 4.0,
        up_softcap: 25.0,
        outer_denom: denom,
        num_experts: n_exp as u32,
    };
    let mut batch = dev.begin_batch().expect("batch");
    ops.nvfp4_moe_gate_up_situ_bf16(
        &mut batch,
        x_buf.view(),
        w13_buf.view(),
        ws13_buf.view(),
        a13_buf.view(),
        idx_buf.view(),
        inter_buf.view(),
        moe_p,
    )
    .expect("gate_up");
    batch.barrier().expect("barrier");
    ops.nvfp4_moe_down_combine_f32(
        &mut batch,
        inter_buf.view(),
        w2_buf.view(),
        ws2_buf.view(),
        a2_buf.view(),
        idx_buf.view(),
        rw_buf.view(),
        out_buf.view(),
        moe_p,
    )
    .expect("down_combine");
    batch.commit_and_wait().expect("wait");

    let got: Vec<f32> = out_buf.to_vec().expect("to_vec");
    let max_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-4, "fused NVFP4 MoE max_diff={max_diff}");

    // Fused MXFP8 MoE
    let mut w13_8 = vec![0u8; n_exp * (2 * inter) * d];
    for b in &mut w13_8 {
        let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
        *b = sign | (((lcg(&mut seed) + 1.0) * 40.0) as u8).min(0x48);
    }
    let mut ws13_8 = vec![0u8; n_exp * (2 * inter) * (d / 32)];
    for s in &mut ws13_8 {
        *s = 123 + (((lcg(&mut seed) + 1.0) * 2.0) as u8).min(3);
    }
    let mut w2_8 = vec![0u8; n_exp * d * inter];
    for b in &mut w2_8 {
        let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
        *b = sign | (((lcg(&mut seed) + 1.0) * 40.0) as u8).min(0x48);
    }
    let mut ws2_8 = vec![0u8; n_exp * d * (inter / 32)];
    for s in &mut ws2_8 {
        *s = 123 + (((lcg(&mut seed) + 1.0) * 2.0) as u8).min(3);
    }
    let mut exp8 = vec![0.0_f32; nt * d];
    for t in 0..nt {
        for k_i in 0..top_k {
            let e = topk_idx[t * top_k + k_i] as usize;
            let rw = topk_w[t * top_k + k_i];
            let w13_e = dequantize_mxfp8_block32_to_f32(
                &w13_8[e * 2 * inter * d..(e + 1) * 2 * inter * d],
                &ws13_8[e * 2 * inter * (d / 32)..(e + 1) * 2 * inter * (d / 32)],
                2 * inter,
                d,
            )
            .expect("deq mxfp8 w13");
            let w2_e = dequantize_mxfp8_block32_to_f32(
                &w2_8[e * d * inter..(e + 1) * d * inter],
                &ws2_8[e * d * (inter / 32)..(e + 1) * d * (inter / 32)],
                d,
                inter,
            )
            .expect("deq mxfp8 w2");
            let mut mid = vec![bf16::ZERO; inter];
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..d {
                    let xv = x[t * d + j].to_f32();
                    g += xv * w13_e[(2 * i) * d + j];
                    u += xv * w13_e[(2 * i + 1) * d + j];
                }
                mid[i] = bf16::from_f32(cpu_situ(g, 4.0) * cpu_softcap(u, 25.0));
            }
            for o in 0..d {
                let mut acc = 0.0f32;
                for i in 0..inter {
                    acc += mid[i].to_f32() * w2_e[o * inter + i];
                }
                exp8[t * d + o] += acc * rw;
            }
        }
    }
    let w13_8b = dev.buffer_from_slice(&w13_8).expect("w13_8");
    let ws13_8b = dev.buffer_from_slice(&ws13_8).expect("ws13_8");
    let w2_8b = dev.buffer_from_slice(&w2_8).expect("w2_8");
    let ws2_8b = dev.buffer_from_slice(&ws2_8).expect("ws2_8");
    let out8_buf = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("out8");
    let mut batch = dev.begin_batch().expect("batch");
    ops.mxfp8_moe_gate_up_situ_bf16(
        &mut batch,
        x_buf.view(),
        w13_8b.view(),
        ws13_8b.view(),
        idx_buf.view(),
        inter_buf.view(),
        moe_p,
    )
    .expect("mxfp8 gate_up");
    batch.barrier().expect("barrier");
    ops.mxfp8_moe_down_combine_f32(
        &mut batch,
        inter_buf.view(),
        w2_8b.view(),
        ws2_8b.view(),
        idx_buf.view(),
        rw_buf.view(),
        out8_buf.view(),
        moe_p,
    )
    .expect("mxfp8 down");
    batch.commit_and_wait().expect("wait");
    let got8: Vec<f32> = out8_buf.to_vec().expect("to_vec");
    let max_diff8 = got8
        .iter()
        .zip(exp8.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff8 < 1e-3, "fused MXFP8 MoE max_diff={max_diff8}");

    // Multi-token expert-grouped NVFP4 & MXFP8 MoE parity (shared weight reads across tokens)
    let pairs = nt * top_k;
    let tiles_buf = dev
        .alloc_zeroed_buffer(pairs * tensa_ops::NVFP_MOE_TILE_BYTES, Placement::Device)
        .expect("tiles");
    let tile_cnt_buf = dev
        .alloc_zeroed_buffer(64, Placement::Device)
        .expect("tile_cnt");
    let partial_buf = dev
        .alloc_zeroed_buffer(pairs * d * 4, Placement::Device)
        .expect("partial");
    let out_grp_nv = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("out_grp_nv");
    let out_grp_mx = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("out_grp_mx");
    let mut batch = dev.begin_batch().expect("batch");
    ops.nvfp4_moe_forward_grouped_f32(
        &mut batch,
        x_buf.view(),
        w13_buf.view(),
        ws13_buf.view(),
        a13_buf.view(),
        w2_buf.view(),
        ws2_buf.view(),
        a2_buf.view(),
        idx_buf.view(),
        rw_buf.view(),
        inter_buf.view(),
        out_grp_nv.view(),
        tiles_buf.view(),
        tile_cnt_buf.view(),
        partial_buf.view(),
        moe_p,
        moe_p,
    )
    .expect("nvfp4 grouped");
    batch.barrier().expect("barrier");
    ops.mxfp8_moe_forward_grouped_f32(
        &mut batch,
        x_buf.view(),
        w13_8b.view(),
        ws13_8b.view(),
        w2_8b.view(),
        ws2_8b.view(),
        idx_buf.view(),
        rw_buf.view(),
        inter_buf.view(),
        out_grp_mx.view(),
        tiles_buf.view(),
        tile_cnt_buf.view(),
        partial_buf.view(),
        moe_p,
    )
    .expect("mxfp8 grouped");
    batch.commit_and_wait().expect("wait");
    let got_gnv: Vec<f32> = out_grp_nv.to_vec().expect("to_vec");
    let max_diff_gnv = got_gnv
        .iter()
        .zip(expected.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_gnv < 1e-4,
        "grouped NVFP4 MoE max_diff={max_diff_gnv}"
    );
    let got_gmx: Vec<f32> = out_grp_mx.to_vec().expect("to_vec");
    let max_diff_gmx = got_gmx
        .iter()
        .zip(exp8.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_gmx < 1e-3,
        "grouped MXFP8 MoE max_diff={max_diff_gmx}"
    );

    // Error-path validation checks
    let mut err_batch = dev.begin_batch().expect("err_batch");
    assert!(
        ops.softcap(
            &mut err_batch,
            out8_buf.view(),
            out8_buf.view(),
            0,
            30.0,
            true
        )
        .is_err()
    );
    assert!(
        ops.softcap(
            &mut err_batch,
            out8_buf.view(),
            out8_buf.view(),
            4,
            -1.0,
            true
        )
        .is_err()
    );
    assert!(
        ops.situ_glu(
            &mut err_batch,
            out8_buf.view(),
            out8_buf.view(),
            SituGluParams {
                num_rows: 1,
                inter_dim: 0,
                gate_beta: 4.0,
                up_beta: 25.0,
            },
            true,
        )
        .is_err()
    );
    assert!(
        ops.qk_l2_clip_log_scale(
            &mut err_batch,
            out8_buf.view(),
            None,
            None,
            out8_buf.view(),
            QkL2ClipLogScaleParams {
                num_tokens: 1,
                n_heads: 1,
                head_dim: 4,
                has_scale: 1,
                has_log_scale: 0,
                threshold: 8.0,
                eps: 1e-6,
                log_floor: 8192.0,
                log_alpha: 0.1,
                pad: 0,
            },
            true,
        )
        .is_err()
    );
    // MoE buffer bounds & num_experts == 0 rejection
    let tiny = dev.alloc_zeroed_buffer(16, Placement::Host).expect("tiny");
    assert!(
        ops.nvfp4_moe_gate_up_situ_bf16(
            &mut err_batch,
            x_buf.view(),
            tiny.view(),
            ws13_buf.view(),
            a13_buf.view(),
            idx_buf.view(),
            inter_buf.view(),
            moe_p,
        )
        .is_err()
    );
    assert!(
        ops.nvfp4_moe_down_combine_f32(
            &mut err_batch,
            inter_buf.view(),
            w2_buf.view(),
            ws2_buf.view(),
            tiny.view(),
            idx_buf.view(),
            rw_buf.view(),
            out_buf.view(),
            NvfpMoeParams {
                num_experts: 0,
                ..moe_p
            },
        )
        .is_err()
    );

    // Out-of-range expert index GPU guard must safely zero-skip without crashing or NaN
    let oob_idx = [99u32, 3u32, 0u32, 777u32];
    let oob_idx_buf = dev.buffer_from_slice(&oob_idx).expect("oob_idx");
    let oob_out = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("oob_out");
    let mut b_oob = dev.begin_batch().expect("b_oob");
    ops.nvfp4_moe_gate_up_situ_bf16(
        &mut b_oob,
        x_buf.view(),
        w13_buf.view(),
        ws13_buf.view(),
        a13_buf.view(),
        oob_idx_buf.view(),
        inter_buf.view(),
        moe_p,
    )
    .expect("oob gate_up");
    b_oob.barrier().expect("barrier");
    ops.nvfp4_moe_down_combine_f32(
        &mut b_oob,
        inter_buf.view(),
        w2_buf.view(),
        ws2_buf.view(),
        a2_buf.view(),
        oob_idx_buf.view(),
        rw_buf.view(),
        oob_out.view(),
        moe_p,
    )
    .expect("oob down");
    b_oob.commit_and_wait().expect("wait");
    let oob_got: Vec<f32> = oob_out.to_vec().expect("to_vec");
    assert!(oob_got.iter().all(|v| v.is_finite()));
}

#[test]
fn test_should_cover_bf16_outputs_partial_nax_tiles_small_head_dim_and_extreme_fast_math() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    let mut seed = 888u64;

    // 1. Non-multiple-of-64 NAX boundary tile (M=70, N=70, K=64) with BF16 output
    let (m, n, k) = (70usize, 70usize, 64usize);
    let a: Vec<bf16> = (0..m * k)
        .map(|_| bf16::from_f32(lcg(&mut seed) * 0.4))
        .collect();
    let mut w_pk = vec![0u8; n * (k / 2)];
    for b in &mut w_pk {
        let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        *b = lo | (hi << 4);
    }
    let mut w_sc = vec![0u8; n * (k / 16)];
    for s in &mut w_sc {
        *s = 0x28 + (((lcg(&mut seed) + 1.0) * 16.0) as u8).min(30);
    }
    let outer = 1.2_f32 / (448.0 * 6.0);
    let w_deq = dequantize_nvfp4_block16_to_f32(&w_pk, &w_sc, outer, n, k).expect("deq");
    let a_buf = dev.buffer_from_slice(&a).expect("a");
    let w_buf = dev.buffer_from_slice(&w_pk).expect("w");
    let ws_buf = dev.buffer_from_slice(&w_sc).expect("ws");
    let c_bf16 = dev
        .alloc_zeroed_buffer(m * n * 2, Placement::Host)
        .expect("c_bf16");
    let mut b = dev.begin_batch().expect("b");
    ops.linear_nvfp4(
        &mut b,
        a_buf.view(),
        Nvfp4View {
            packed: w_buf.view(),
            scales: ws_buf.view(),
            outer_scale: outer,
            out_dim: n,
            in_dim: k,
        },
        c_bf16.view(),
        m,
        false,
    )
    .expect("linear_nvfp4 bf16 partial tile");
    b.commit_and_wait().expect("wait");
    let got_bf16: Vec<bf16> = c_bf16.to_vec().expect("to_vec");
    for mi in 0..m {
        for ni in 0..n {
            let exp: f32 = (0..k)
                .map(|ki| a[mi * k + ki].to_f32() * w_deq[ni * k + ki])
                .sum();
            let diff = (got_bf16[mi * n + ni].to_f32() - exp).abs();
            assert!(
                diff <= exp.abs() * 0.02 + 1e-3,
                "mi={mi} ni={ni} diff={diff}"
            );
        }
    }

    // 2. SIMT fallback for NVFP4 when M >= 8 but K % 32 != 0 (K = 48)
    let (m_fb, n_fb, k_fb) = (16usize, 32usize, 48usize);
    let a_fb: Vec<bf16> = (0..m_fb * k_fb)
        .map(|_| bf16::from_f32(lcg(&mut seed) * 0.3))
        .collect();
    let w_fb = vec![0x21u8; n_fb * (k_fb / 2)];
    let ws_fb = vec![0x38u8; n_fb * (k_fb / 16)];
    let a_fb_b = dev.buffer_from_slice(&a_fb).expect("a_fb");
    let w_fb_b = dev.buffer_from_slice(&w_fb).expect("w_fb");
    let ws_fb_b = dev.buffer_from_slice(&ws_fb).expect("ws_fb");
    let c_fb = dev
        .alloc_zeroed_buffer(m_fb * n_fb * 4, Placement::Host)
        .expect("c_fb");
    let mut b = dev.begin_batch().expect("b");
    ops.linear_nvfp4(
        &mut b,
        a_fb_b.view(),
        Nvfp4View {
            packed: w_fb_b.view(),
            scales: ws_fb_b.view(),
            outer_scale: 0.5,
            out_dim: n_fb,
            in_dim: k_fb,
        },
        c_fb.view(),
        m_fb,
        true,
    )
    .expect("nvfp4 simt fallback");
    b.commit_and_wait().expect("wait");
    let fb_got: Vec<f32> = c_fb.to_vec().expect("to_vec");
    assert!(fb_got.iter().all(|v| v.is_finite()));

    // 3. Extreme fast-math inputs for SiTU-GLU and Softcap (must never produce NaN!)
    let extreme_gu = [
        -250.0_f32, -100.0, 0.0, 250.0, // gate
        -250.0_f32, 250.0, 100.0, 250.0, // up
    ];
    let ex_in = dev.buffer_from_slice(&extreme_gu).expect("ex_in");
    let ex_out = dev
        .alloc_zeroed_buffer(4 * 4, Placement::Host)
        .expect("ex_out");
    let mut b = dev.begin_batch().expect("b");
    ops.situ_glu(
        &mut b,
        ex_in.view(),
        ex_out.view(),
        SituGluParams {
            num_rows: 1,
            inter_dim: 4,
            gate_beta: 4.0,
            up_beta: 25.0,
        },
        true,
    )
    .expect("extreme situ_glu");
    b.commit_and_wait().expect("wait");
    let ex_got: Vec<f32> = ex_out.to_vec().expect("to_vec");
    assert!(
        ex_got.iter().all(|v| v.is_finite()),
        "got non-finite: {ex_got:?}"
    );
    assert!(ex_got[0].abs() < 1e-6); // x=-250 -> sigmoid=0
    assert!(ex_got[1].abs() < 1e-6); // x=-100 -> sigmoid=0
    assert!((ex_got[3] - 100.0).abs() < 1e-4); // gate=250 -> 4.0, up=250 -> 25.0, prod=100.0

    // 4. qk_l2_clip_log_scale for d_rel=16 (< 32 warp size) with scale=None & pos=None (BF16)
    let (nt, nh, hd) = (2usize, 4usize, 16usize);
    let x16: Vec<bf16> = (0..nt * nh * hd)
        .map(|_| bf16::from_f32(lcg(&mut seed) * 4.0))
        .collect();
    let x16_b = dev.buffer_from_slice(&x16).expect("x16");
    let y16_b = dev
        .alloc_zeroed_buffer(nt * nh * hd * 2, Placement::Host)
        .expect("y16");
    let mut b = dev.begin_batch().expect("b");
    ops.qk_l2_clip_log_scale(
        &mut b,
        x16_b.view(),
        None,
        None,
        y16_b.view(),
        QkL2ClipLogScaleParams {
            num_tokens: nt as u32,
            n_heads: nh as u32,
            head_dim: hd as u32,
            has_scale: 0,
            has_log_scale: 0,
            threshold: 8.0,
            eps: 1e-6,
            log_floor: 8192.0,
            log_alpha: 0.1,
            pad: 0,
        },
        false,
    )
    .expect("qk_l2_clip d_rel=16 bf16");
    b.commit_and_wait().expect("wait");
    let y16_got: Vec<bf16> = y16_b.to_vec().expect("to_vec");
    for t in 0..nt {
        for h in 0..nh {
            let base = (t * nh + h) * hd;
            let norm = (0..hd)
                .map(|d| x16[base + d].to_f32().powi(2))
                .sum::<f32>()
                .sqrt();
            let mult = (8.0_f32 / (norm + 1e-6)).min(1.0);
            for d in 0..hd {
                let exp = x16[base + d].to_f32() * mult;
                let diff = (y16_got[base + d].to_f32() - exp).abs();
                assert!(diff <= exp.abs() * 0.01 + 1e-2, "d_rel=16 diff={diff}");
            }
        }
    }
}

#[test]
fn test_should_match_cpu_for_nax_8token_grouped_nvfp4_and_mxfp8_moe_all_cnt_paths() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    // Dimensions divisible by 64 so both Metal 4.0 NVFP4 NAX (K%32==0, cnt>=3) and
    // Metal 4.1 MXFP8 multiplane NAX (K%64==0, cnt>=2) plus cnt==1 & cnt==2 SIMT paths execute!
    // Also includes partial tail tile (N not multiple of 64) when D=192, I=96 -> I%32==0, D%64==0.
    // Wait: make I=64, D=128 so K%64==0 on BOTH gate_up (K=128) and down (K=64)!
    let (nt, top_k, n_exp, d, inter) = (8usize, 2usize, 6usize, 128usize, 64usize);
    let mut seed = 1337u64;
    let x: Vec<bf16> = (0..nt * d)
        .map(|_| bf16::from_f32(lcg(&mut seed) * 0.25))
        .collect();

    // Expert hit counts:
    //   exp 0 -> 7 hits (NAX cnt=7)
    //   exp 1 -> 5 hits (NAX cnt=5)
    //   exp 2 -> 2 hits (SIMT cnt=2 for NVFP4, NAX cnt=2 for MXFP8)
    //   exp 3 -> 1 hit  (SIMT cnt=1)
    //   exp 4 -> 1 hit  (SIMT cnt=1)
    //   exp 5 -> 0 hits
    let topk_idx: Vec<u32> = vec![
        0, 1, // t0
        0, 1, // t1
        0, 1, // t2
        0, 1, // t3
        0, 1, // t4
        0, 2, // t5
        0, 2, // t6
        3, 4, // t7
    ];
    let topk_w: Vec<f32> = (0..nt * top_k)
        .map(|i| 0.3 + 0.05 * (i % 5) as f32)
        .collect();
    let denom = 448.0 * 6.0_f32;

    // --- NVFP4 weights ---
    let mut w13_pk = vec![0u8; n_exp * (2 * inter) * (d / 2)];
    for b in &mut w13_pk {
        let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        *b = lo | (hi << 4);
    }
    let mut ws13 = vec![0u8; n_exp * (2 * inter) * (d / 16)];
    for s in &mut ws13 {
        *s = 0x24 + (((lcg(&mut seed) + 1.0) * 14.0) as u8).min(24);
    }
    let amax13: Vec<f32> = (0..n_exp).map(|e| 0.9 + 0.1 * e as f32).collect();

    let mut w2_pk = vec![0u8; n_exp * d * (inter / 2)];
    for b in &mut w2_pk {
        let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
        *b = lo | (hi << 4);
    }
    let mut ws2 = vec![0u8; n_exp * d * (inter / 16)];
    for s in &mut ws2 {
        *s = 0x24 + (((lcg(&mut seed) + 1.0) * 14.0) as u8).min(24);
    }
    let amax2: Vec<f32> = (0..n_exp).map(|e| 1.1 + 0.08 * e as f32).collect();

    let mut exp_nv = vec![0.0_f32; nt * d];
    for t in 0..nt {
        for k_i in 0..top_k {
            let e = topk_idx[t * top_k + k_i] as usize;
            let rw = topk_w[t * top_k + k_i];
            let w13_e = dequantize_nvfp4_block16_to_f32(
                &w13_pk[e * 2 * inter * (d / 2)..(e + 1) * 2 * inter * (d / 2)],
                &ws13[e * 2 * inter * (d / 16)..(e + 1) * 2 * inter * (d / 16)],
                amax13[e] / denom,
                2 * inter,
                d,
            )
            .expect("deq nv w13");
            let w2_e = dequantize_nvfp4_block16_to_f32(
                &w2_pk[e * d * (inter / 2)..(e + 1) * d * (inter / 2)],
                &ws2[e * d * (inter / 16)..(e + 1) * d * (inter / 16)],
                amax2[e] / denom,
                d,
                inter,
            )
            .expect("deq nv w2");
            let mut mid = vec![bf16::ZERO; inter];
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..d {
                    let xv = x[t * d + j].to_f32();
                    g += xv * w13_e[(2 * i) * d + j];
                    u += xv * w13_e[(2 * i + 1) * d + j];
                }
                mid[i] = bf16::from_f32(cpu_situ(g, 4.0) * cpu_softcap(u, 25.0));
            }
            for o in 0..d {
                let mut acc = 0.0f32;
                for i in 0..inter {
                    acc += mid[i].to_f32() * w2_e[o * inter + i];
                }
                exp_nv[t * d + o] += acc * rw;
            }
        }
    }

    // --- MXFP8 weights ---
    let mut w13_8 = vec![0u8; n_exp * (2 * inter) * d];
    for b in &mut w13_8 {
        let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
        *b = sign | (((lcg(&mut seed) + 1.0) * 40.0) as u8).min(0x48);
    }
    let mut ws13_8 = vec![0u8; n_exp * (2 * inter) * (d / 32)];
    for s in &mut ws13_8 {
        *s = 123 + (((lcg(&mut seed) + 1.0) * 2.0) as u8).min(3);
    }
    let mut w2_8 = vec![0u8; n_exp * d * inter];
    for b in &mut w2_8 {
        let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
        *b = sign | (((lcg(&mut seed) + 1.0) * 40.0) as u8).min(0x48);
    }
    let mut ws2_8 = vec![0u8; n_exp * d * (inter / 32)];
    for s in &mut ws2_8 {
        *s = 123 + (((lcg(&mut seed) + 1.0) * 2.0) as u8).min(3);
    }
    let mut exp_mx = vec![0.0_f32; nt * d];
    for t in 0..nt {
        for k_i in 0..top_k {
            let e = topk_idx[t * top_k + k_i] as usize;
            let rw = topk_w[t * top_k + k_i];
            let w13_e = dequantize_mxfp8_block32_to_f32(
                &w13_8[e * 2 * inter * d..(e + 1) * 2 * inter * d],
                &ws13_8[e * 2 * inter * (d / 32)..(e + 1) * 2 * inter * (d / 32)],
                2 * inter,
                d,
            )
            .expect("deq mx w13");
            let w2_e = dequantize_mxfp8_block32_to_f32(
                &w2_8[e * d * inter..(e + 1) * d * inter],
                &ws2_8[e * d * (inter / 32)..(e + 1) * d * (inter / 32)],
                d,
                inter,
            )
            .expect("deq mx w2");
            let mut mid = vec![bf16::ZERO; inter];
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for j in 0..d {
                    let xv = x[t * d + j].to_f32();
                    g += xv * w13_e[(2 * i) * d + j];
                    u += xv * w13_e[(2 * i + 1) * d + j];
                }
                mid[i] = bf16::from_f32(cpu_situ(g, 4.0) * cpu_softcap(u, 25.0));
            }
            for o in 0..d {
                let mut acc = 0.0f32;
                for i in 0..inter {
                    acc += mid[i].to_f32() * w2_e[o * inter + i];
                }
                exp_mx[t * d + o] += acc * rw;
            }
        }
    }

    let pairs = nt * top_k;
    let x_buf = dev.buffer_from_slice(&x).expect("x");
    let w13_buf = dev.buffer_from_slice(&w13_pk).expect("w13");
    let ws13_buf = dev.buffer_from_slice(&ws13).expect("ws13");
    let a13_buf = dev.buffer_from_slice(&amax13).expect("a13");
    let w2_buf = dev.buffer_from_slice(&w2_pk).expect("w2");
    let ws2_buf = dev.buffer_from_slice(&ws2).expect("ws2");
    let a2_buf = dev.buffer_from_slice(&amax2).expect("a2");
    let w13_8b = dev.buffer_from_slice(&w13_8).expect("w13_8");
    let ws13_8b = dev.buffer_from_slice(&ws13_8).expect("ws13_8");
    let w2_8b = dev.buffer_from_slice(&w2_8).expect("w2_8");
    let ws2_8b = dev.buffer_from_slice(&ws2_8).expect("ws2_8");
    let idx_buf = dev.buffer_from_slice(&topk_idx).expect("idx");
    let rw_buf = dev.buffer_from_slice(&topk_w).expect("rw");
    let inter_buf = dev
        .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
        .expect("inter");
    let tiles_buf = dev
        .alloc_zeroed_buffer(pairs * tensa_ops::NVFP_MOE_TILE_BYTES, Placement::Device)
        .expect("tiles");
    let tile_cnt_buf = dev
        .alloc_zeroed_buffer(64, Placement::Device)
        .expect("tile_cnt");
    let partial_buf = dev
        .alloc_zeroed_buffer(pairs * d * 4, Placement::Device)
        .expect("partial");
    let out_nv = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("out_nv");
    let out_mx = dev
        .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
        .expect("out_mx");

    let moe_p = NvfpMoeParams {
        num_tokens: nt as u32,
        top_k: top_k as u32,
        hidden_dim: d as u32,
        inter_dim: inter as u32,
        gate_softcap: 4.0,
        up_softcap: 25.0,
        outer_denom: denom,
        num_experts: n_exp as u32,
    };

    let mut batch = dev.begin_batch().expect("batch");
    ops.nvfp4_moe_forward_grouped_f32(
        &mut batch,
        x_buf.view(),
        w13_buf.view(),
        ws13_buf.view(),
        a13_buf.view(),
        w2_buf.view(),
        ws2_buf.view(),
        a2_buf.view(),
        idx_buf.view(),
        rw_buf.view(),
        inter_buf.view(),
        out_nv.view(),
        tiles_buf.view(),
        tile_cnt_buf.view(),
        partial_buf.view(),
        moe_p,
        moe_p,
    )
    .expect("nvfp4 grouped nax");
    batch.barrier().expect("barrier");
    ops.mxfp8_moe_forward_grouped_f32(
        &mut batch,
        x_buf.view(),
        w13_8b.view(),
        ws13_8b.view(),
        w2_8b.view(),
        ws2_8b.view(),
        idx_buf.view(),
        rw_buf.view(),
        inter_buf.view(),
        out_mx.view(),
        tiles_buf.view(),
        tile_cnt_buf.view(),
        partial_buf.view(),
        moe_p,
    )
    .expect("mxfp8 grouped nax");
    batch.commit_and_wait().expect("wait");

    let got_nv: Vec<f32> = out_nv.to_vec().expect("to_vec");
    let max_diff_nv = got_nv
        .iter()
        .zip(exp_nv.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_nv < 5e-3,
        "NAX 8-token grouped NVFP4 MoE max_diff={max_diff_nv}"
    );

    let got_mx: Vec<f32> = out_mx.to_vec().expect("to_vec");
    let max_diff_mx = got_mx
        .iter()
        .zip(exp_mx.iter())
        .map(|(g, e)| (g - e).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff_mx < 5e-3,
        "NAX 8-token grouped MXFP8 MoE max_diff={max_diff_mx}"
    );
}

#[test]
fn test_should_match_cpu_for_nvfp4_nr2_smallm_and_128x128_nax_and_mxfp8_128x128() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    let mut seed = 9001u64;

    // 1. NVFP4 NR=2 (M=1, N=1536, K=128) in both f32 and bf16 output
    {
        let (m, n, k) = (1usize, 1536usize, 128usize);
        let mut w_pk = vec![0u8; n * (k / 2)];
        for b in &mut w_pk {
            let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            *b = lo | (hi << 4);
        }
        let mut w_sc = vec![0u8; n * (k / 16)];
        for s in &mut w_sc {
            *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
        }
        let outer = 1.25_f32 / (448.0 * 6.0);
        let w_deq = dequantize_nvfp4_block16_to_f32(&w_pk, &w_sc, outer, n, k).expect("deq nvfp4");
        let a: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let mut expected = vec![0.0_f32; m * n];
        for ni in 0..n {
            let mut acc = 0.0_f32;
            for ki in 0..k {
                acc += a[ki].to_f32() * w_deq[ni * k + ki];
            }
            expected[ni] = acc;
        }
        let a_buf = dev.buffer_from_slice(&a).expect("a_buf");
        let w_buf = dev.buffer_from_slice(&w_pk).expect("w_buf");
        let ws_buf = dev.buffer_from_slice(&w_sc).expect("ws_buf");
        for out_f32 in [true, false] {
            let out_buf = dev
                .alloc_zeroed_buffer(m * n * if out_f32 { 4 } else { 2 }, Placement::Host)
                .expect("out");
            let mut batch = dev.begin_batch().expect("batch");
            ops.linear_nvfp4(
                &mut batch,
                a_buf.view(),
                Nvfp4View {
                    packed: w_buf.view(),
                    scales: ws_buf.view(),
                    outer_scale: outer,
                    out_dim: n,
                    in_dim: k,
                },
                out_buf.view(),
                m,
                out_f32,
            )
            .expect("linear_nvfp4 nr2");
            batch.commit_and_wait().expect("wait");
            let got: Vec<f32> = if out_f32 {
                out_buf.to_vec().expect("to_vec f32")
            } else {
                out_buf
                    .to_vec::<bf16>()
                    .expect("to_vec bf16")
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect()
            };
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(&g, &e)| {
                    if out_f32 {
                        (g - e).abs()
                    } else {
                        (g - bf16::from_f32(e).to_f32()).abs() / e.abs().max(1.0)
                    }
                })
                .fold(0.0_f32, f32::max);
            let tol = if out_f32 { 1e-3 } else { 1.5e-2 };
            assert!(
                max_diff < tol,
                "NVFP4 NR2 M=1 N=1536 out_f32={out_f32} max_diff={max_diff}"
            );
        }
    }

    // 2. NVFP4 128x128 NAX + smallm/medm with non-multiple-of-128 tiles (M in [4, 12, 135], N=140,
    //    K=128)
    {
        let (n, k) = (140usize, 128usize);
        let mut w_pk = vec![0u8; n * (k / 2)];
        for b in &mut w_pk {
            let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            *b = lo | (hi << 4);
        }
        let mut w_sc = vec![0u8; n * (k / 16)];
        for s in &mut w_sc {
            *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
        }
        let outer = 1.5_f32 / (448.0 * 6.0);
        let w_deq = dequantize_nvfp4_block16_to_f32(&w_pk, &w_sc, outer, n, k).expect("deq nvfp4");
        let w_buf = dev.buffer_from_slice(&w_pk).expect("w_buf");
        let ws_buf = dev.buffer_from_slice(&w_sc).expect("ws_buf");

        for &m in &[4usize, 12usize, 135usize] {
            let a: Vec<bf16> = (0..m * k)
                .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
                .collect();
            let mut expected = vec![0.0_f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0_f32;
                    for ki in 0..k {
                        acc += a[mi * k + ki].to_f32() * w_deq[ni * k + ki];
                    }
                    expected[mi * n + ni] = acc;
                }
            }
            let a_buf = dev.buffer_from_slice(&a).expect("a_buf");
            for out_f32 in [true, false] {
                let out_buf = dev
                    .alloc_zeroed_buffer(m * n * if out_f32 { 4 } else { 2 }, Placement::Host)
                    .expect("out");
                let mut batch = dev.begin_batch().expect("batch");
                ops.linear_nvfp4(
                    &mut batch,
                    a_buf.view(),
                    Nvfp4View {
                        packed: w_buf.view(),
                        scales: ws_buf.view(),
                        outer_scale: outer,
                        out_dim: n,
                        in_dim: k,
                    },
                    out_buf.view(),
                    m,
                    out_f32,
                )
                .expect("linear_nvfp4");
                batch.commit_and_wait().expect("wait");
                let got: Vec<f32> = if out_f32 {
                    out_buf.to_vec().expect("to_vec f32")
                } else {
                    out_buf
                        .to_vec::<bf16>()
                        .expect("to_vec bf16")
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect()
                };
                let max_diff = got
                    .iter()
                    .zip(expected.iter())
                    .map(|(&g, &e)| {
                        if out_f32 {
                            (g - e).abs()
                        } else {
                            (g - bf16::from_f32(e).to_f32()).abs() / e.abs().max(1.0)
                        }
                    })
                    .fold(0.0_f32, f32::max);
                let tol = if out_f32 { 3e-3 } else { 1.5e-2 };
                assert!(
                    max_diff < tol,
                    "NVFP4 M={m} N={n} out_f32={out_f32} max_diff={max_diff}"
                );
            }
        }
    }

    // 3. MXFP8 128x128 NAX with non-multiple-of-128 tiles (M=135, N=140, K=128)
    {
        let (m, n, k) = (135usize, 140usize, 128usize);
        let mut w8 = vec![0u8; n * k];
        for b in &mut w8 {
            let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
            *b = sign | (((lcg(&mut seed) + 1.0) * 48.0) as u8).min(0x54);
        }
        let mut s8 = vec![0u8; n * (k / 32)];
        for s in &mut s8 {
            *s = 122 + (((lcg(&mut seed) + 1.0) * 3.0) as u8).min(5);
        }
        let w8_deq = dequantize_mxfp8_block32_to_f32(&w8, &s8, n, k).expect("deq mxfp8");
        let a: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let mut expected = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0_f32;
                for ki in 0..k {
                    acc += a[mi * k + ki].to_f32() * w8_deq[ni * k + ki];
                }
                expected[mi * n + ni] = acc;
            }
        }
        let a_buf = dev.buffer_from_slice(&a).expect("a_buf");
        let w8_buf = dev.buffer_from_slice(&w8).expect("w8_buf");
        let s8_buf = dev.buffer_from_slice(&s8).expect("s8_buf");
        for out_f32 in [true, false] {
            let out_buf = dev
                .alloc_zeroed_buffer(m * n * if out_f32 { 4 } else { 2 }, Placement::Host)
                .expect("out");
            let mut batch = dev.begin_batch().expect("batch");
            ops.linear_mxfp8(
                &mut batch,
                a_buf.view(),
                Mxfp8View {
                    weights: w8_buf.view(),
                    scales: s8_buf.view(),
                    out_dim: n,
                    in_dim: k,
                },
                out_buf.view(),
                m,
                out_f32,
            )
            .expect("linear_mxfp8");
            batch.commit_and_wait().expect("wait");
            let got: Vec<f32> = if out_f32 {
                out_buf.to_vec().expect("to_vec f32")
            } else {
                out_buf
                    .to_vec::<bf16>()
                    .expect("to_vec bf16")
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect()
            };
            let max_diff = got
                .iter()
                .zip(expected.iter())
                .map(|(&g, &e)| {
                    if out_f32 {
                        (g - e).abs()
                    } else {
                        (g - bf16::from_f32(e).to_f32()).abs() / e.abs().max(1.0)
                    }
                })
                .fold(0.0_f32, f32::max);
            let tol = if out_f32 { 3e-3 } else { 1.5e-2 };
            assert!(
                max_diff < tol,
                "MXFP8 M={m} N={n} out_f32={out_f32} max_diff={max_diff}"
            );
        }
    }
}

/// Regression test for grouped NVFP4/MXFP8 MoE tile bounds and deterministic tile construction:
/// 1. `rem == 3` across all `E` experts (`pairs = 3 * E`), where Metal's `rem >= 3` NAX threshold
///    emits `E = pairs / 3 > pairs / 4` NAX tiles (previously dropped the tail NAX tiles).
/// 2. `num_tokens == 3` (`pairs = 6`, each expert gets 3 pairs), where `may_have_nax_tiles`
///    previously skipped NAX dispatch entirely (`num_tokens >= 4`).
/// 3. Generic fallback path (`inter_dim = 32` not divisible by 64 for MXFP8 Down) when skewed
///    routing produces `TileCount[2] > num_experts` AND mixed full-8 NAX + remainder SIMT tiles
///    must remain bit-for-bit deterministic across repeated runs.
#[test]
fn test_should_handle_rem3_nax_tile_bounds_num_tokens_3_and_fallback_determinism() {
    let Some(dev) = open_test_backend() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let ops = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("load nvfp ops");

    let run_case = |label: &str,
                    seed_init: u64,
                    nt: usize,
                    top_k: usize,
                    n_exp: usize,
                    d: usize,
                    inter: usize,
                    topk_idx: &[u32],
                    check_determinism_iters: usize| {
        let mut seed = seed_init;
        let pairs = nt * top_k;
        assert_eq!(topk_idx.len(), pairs);

        let x: Vec<bf16> = (0..nt * d)
            .map(|_| bf16::from_f32(lcg(&mut seed) * 0.5))
            .collect();
        let topk_w: Vec<f32> = (0..pairs).map(|i| 0.3 + 0.17 * (i % 5) as f32).collect();
        let denom = 448.0_f32 * 6.0_f32;
        let amax13: Vec<f32> = (0..n_exp).map(|e| 0.8 + 0.15 * e as f32).collect();
        let amax2: Vec<f32> = (0..n_exp).map(|e| 0.9 + 0.12 * e as f32).collect();

        let mut w13_pk = vec![0u8; n_exp * (2 * inter) * (d / 2)];
        for b in &mut w13_pk {
            let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            *b = lo | (hi << 4);
        }
        let mut ws13 = vec![0u8; n_exp * (2 * inter) * (d / 16)];
        for s in &mut ws13 {
            *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
        }
        let mut w2_pk = vec![0u8; n_exp * d * (inter / 2)];
        for b in &mut w2_pk {
            let lo = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            let hi = ((lcg(&mut seed) + 1.0) * 8.0) as u8 & 15;
            *b = lo | (hi << 4);
        }
        let mut ws2 = vec![0u8; n_exp * d * (inter / 16)];
        for s in &mut ws2 {
            *s = 0x24 + (((lcg(&mut seed) + 1.0) * 20.0) as u8).min(38);
        }

        let mut w13_8 = vec![0u8; n_exp * (2 * inter) * d];
        for b in &mut w13_8 {
            let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
            *b = sign | (((lcg(&mut seed) + 1.0) * 40.0) as u8).min(0x48);
        }
        let mut ws13_8 = vec![0u8; n_exp * (2 * inter) * (d / 32)];
        for s in &mut ws13_8 {
            *s = 123 + (((lcg(&mut seed) + 1.0) * 2.0) as u8).min(3);
        }
        let mut w2_8 = vec![0u8; n_exp * d * inter];
        for b in &mut w2_8 {
            let sign = if lcg(&mut seed) < 0.0 { 0x80u8 } else { 0 };
            *b = sign | (((lcg(&mut seed) + 1.0) * 40.0) as u8).min(0x48);
        }
        let mut ws2_8 = vec![0u8; n_exp * d * (inter / 32)];
        for s in &mut ws2_8 {
            *s = 123 + (((lcg(&mut seed) + 1.0) * 2.0) as u8).min(3);
        }

        let mut exp_nv = vec![0.0_f32; nt * d];
        let mut exp_mx = vec![0.0_f32; nt * d];
        for t in 0..nt {
            for k_i in 0..top_k {
                let e = topk_idx[t * top_k + k_i] as usize;
                let rw = topk_w[t * top_k + k_i];

                let w13_e = dequantize_nvfp4_block16_to_f32(
                    &w13_pk[e * 2 * inter * (d / 2)..(e + 1) * 2 * inter * (d / 2)],
                    &ws13[e * 2 * inter * (d / 16)..(e + 1) * 2 * inter * (d / 16)],
                    amax13[e] / denom,
                    2 * inter,
                    d,
                )
                .expect("deq nv w13");
                let w2_e = dequantize_nvfp4_block16_to_f32(
                    &w2_pk[e * d * (inter / 2)..(e + 1) * d * (inter / 2)],
                    &ws2[e * d * (inter / 16)..(e + 1) * d * (inter / 16)],
                    amax2[e] / denom,
                    d,
                    inter,
                )
                .expect("deq nv w2");
                let mut mid = vec![bf16::ZERO; inter];
                for i in 0..inter {
                    let (mut g, mut u) = (0.0_f32, 0.0_f32);
                    for j in 0..d {
                        let xv = x[t * d + j].to_f32();
                        g += xv * w13_e[(2 * i) * d + j];
                        u += xv * w13_e[(2 * i + 1) * d + j];
                    }
                    mid[i] = bf16::from_f32(cpu_situ(g, 4.0) * cpu_softcap(u, 25.0));
                }
                for o in 0..d {
                    let mut acc = 0.0_f32;
                    for i in 0..inter {
                        acc += mid[i].to_f32() * w2_e[o * inter + i];
                    }
                    exp_nv[t * d + o] += acc * rw;
                }

                let m13_e = dequantize_mxfp8_block32_to_f32(
                    &w13_8[e * 2 * inter * d..(e + 1) * 2 * inter * d],
                    &ws13_8[e * 2 * inter * (d / 32)..(e + 1) * 2 * inter * (d / 32)],
                    2 * inter,
                    d,
                )
                .expect("deq mx w13");
                let m2_e = dequantize_mxfp8_block32_to_f32(
                    &w2_8[e * d * inter..(e + 1) * d * inter],
                    &ws2_8[e * d * (inter / 32)..(e + 1) * d * (inter / 32)],
                    d,
                    inter,
                )
                .expect("deq mx w2");
                for i in 0..inter {
                    let (mut g, mut u) = (0.0_f32, 0.0_f32);
                    for j in 0..d {
                        let xv = x[t * d + j].to_f32();
                        g += xv * m13_e[(2 * i) * d + j];
                        u += xv * m13_e[(2 * i + 1) * d + j];
                    }
                    mid[i] = bf16::from_f32(cpu_situ(g, 4.0) * cpu_softcap(u, 25.0));
                }
                for o in 0..d {
                    let mut acc = 0.0_f32;
                    for i in 0..inter {
                        acc += mid[i].to_f32() * m2_e[o * inter + i];
                    }
                    exp_mx[t * d + o] += acc * rw;
                }
            }
        }

        let x_buf = dev.buffer_from_slice(&x).expect("x");
        let w13_buf = dev.buffer_from_slice(&w13_pk).expect("w13");
        let ws13_buf = dev.buffer_from_slice(&ws13).expect("ws13");
        let a13_buf = dev.buffer_from_slice(&amax13).expect("a13");
        let w2_buf = dev.buffer_from_slice(&w2_pk).expect("w2");
        let ws2_buf = dev.buffer_from_slice(&ws2).expect("ws2");
        let a2_buf = dev.buffer_from_slice(&amax2).expect("a2");
        let w13_8b = dev.buffer_from_slice(&w13_8).expect("w13_8");
        let ws13_8b = dev.buffer_from_slice(&ws13_8).expect("ws13_8");
        let w2_8b = dev.buffer_from_slice(&w2_8).expect("w2_8");
        let ws2_8b = dev.buffer_from_slice(&ws2_8).expect("ws2_8");
        let idx_buf = dev.buffer_from_slice(topk_idx).expect("idx");
        let rw_buf = dev.buffer_from_slice(&topk_w).expect("rw");
        // Pre-poison scratch buffers with large sentinels so any dropped tile explodes loudly.
        let poison_inter = vec![bf16::from_f32(999.0); pairs * inter];
        let poison_partial = vec![999.0_f32; pairs * d];
        let poison_cnt = [0xFFFF_FFFF_u32; 16];
        let tiles_buf = dev
            .alloc_zeroed_buffer(pairs * tensa_ops::NVFP_MOE_TILE_BYTES, Placement::Device)
            .expect("tiles");
        let out_nv = dev
            .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
            .expect("out_nv");
        let out_mx = dev
            .alloc_zeroed_buffer(nt * d * 4, Placement::Host)
            .expect("out_mx");

        let moe_p = NvfpMoeParams {
            num_tokens: nt as u32,
            top_k: top_k as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            gate_softcap: 4.0,
            up_softcap: 25.0,
            outer_denom: denom,
            num_experts: n_exp as u32,
        };

        let mut first_nv: Option<Vec<u32>> = None;
        let mut first_mx: Option<Vec<u32>> = None;
        for iter in 0..check_determinism_iters.max(1) {
            let inter_nv = dev.buffer_from_slice(&poison_inter).expect("inter_nv");
            let partial_nv = dev.buffer_from_slice(&poison_partial).expect("partial_nv");
            let tile_cnt_nv = dev.buffer_from_slice(&poison_cnt).expect("tile_cnt_nv");
            let inter_mx = dev.buffer_from_slice(&poison_inter).expect("inter_mx");
            let partial_mx = dev.buffer_from_slice(&poison_partial).expect("partial_mx");
            let tile_cnt_mx = dev.buffer_from_slice(&poison_cnt).expect("tile_cnt_mx");

            let mut batch = dev.begin_batch().expect("batch");
            ops.nvfp4_moe_forward_grouped_f32(
                &mut batch,
                x_buf.view(),
                w13_buf.view(),
                ws13_buf.view(),
                a13_buf.view(),
                w2_buf.view(),
                ws2_buf.view(),
                a2_buf.view(),
                idx_buf.view(),
                rw_buf.view(),
                inter_nv.view(),
                out_nv.view(),
                tiles_buf.view(),
                tile_cnt_nv.view(),
                partial_nv.view(),
                moe_p,
                moe_p,
            )
            .expect("nvfp4 grouped");
            batch.barrier().expect("barrier");
            ops.mxfp8_moe_forward_grouped_f32(
                &mut batch,
                x_buf.view(),
                w13_8b.view(),
                ws13_8b.view(),
                w2_8b.view(),
                ws2_8b.view(),
                idx_buf.view(),
                rw_buf.view(),
                inter_mx.view(),
                out_mx.view(),
                tiles_buf.view(),
                tile_cnt_mx.view(),
                partial_mx.view(),
                moe_p,
            )
            .expect("mxfp8 grouped");
            batch.commit_and_wait().expect("wait");

            let got_nv: Vec<f32> = out_nv.to_vec().expect("to_vec nv");
            let got_mx: Vec<f32> = out_mx.to_vec().expect("to_vec mx");
            if iter == 0 {
                let max_nv = got_nv
                    .iter()
                    .zip(exp_nv.iter())
                    .map(|(g, e)| (g - e).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_nv < 5e-3,
                    "{label}: NVFP4 grouped max_diff={max_nv} >= 5e-3"
                );
                let max_mx = got_mx
                    .iter()
                    .zip(exp_mx.iter())
                    .map(|(g, e)| (g - e).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_mx < 5e-3,
                    "{label}: MXFP8 grouped max_diff={max_mx} >= 5e-3"
                );
                first_nv = Some(got_nv.iter().map(|v| v.to_bits()).collect());
                first_mx = Some(got_mx.iter().map(|v| v.to_bits()).collect());
            } else {
                let bits_nv: Vec<u32> = got_nv.iter().map(|v| v.to_bits()).collect();
                let bits_mx: Vec<u32> = got_mx.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    first_nv.as_ref(),
                    Some(&bits_nv),
                    "{label}: NVFP4 grouped output was non-deterministic on iter {iter}"
                );
                assert_eq!(
                    first_mx.as_ref(),
                    Some(&bits_mx),
                    "{label}: MXFP8 grouped output was non-deterministic on iter {iter}"
                );
            }
        }
    };

    // Case 1: rem == 3 across all 4 experts -> pairs = 12, TileCount[1] = 4 > pairs / 4 = 3.
    let rem3_idx = [0u32, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3];
    run_case("rem3_all_4_experts", 8081, 6, 2, 4, 64, 64, &rem3_idx, 3);

    // Case 2: num_tokens == 3, pairs = 6, both experts get 3 pairs (may_have_nax_tiles regression).
    let nt3_idx = [0u32, 1, 0, 1, 0, 1];
    run_case("num_tokens_3_nax", 8082, 3, 2, 2, 64, 64, &nt3_idx, 3);

    // Case 3: Skewed routing [10, 9, 6, 3] across 4 experts (pairs = 28, TileCount[2] = 6 > 4)
    // with inter = 32 (hits MXFP8 Down generic fallback + mixed NAX/SIMT tiles on Gate+Up).
    let skewed_idx = [
        0u32, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 2, 3, 2, 3, 2, 3, 2, 2,
    ];
    run_case(
        "skewed_fallback_and_determinism",
        8083,
        14,
        2,
        4,
        64,
        32,
        &skewed_idx,
        5,
    );
}
