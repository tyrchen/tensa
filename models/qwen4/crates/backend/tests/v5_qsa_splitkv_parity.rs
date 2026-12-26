//! Dual-tier (Metal 4.1 & Metal 3) parity & M5 Pro latency crossover benchmark for V5-P5
//! Long-Context QSA Decode 2-Pass Split-KV FlashDecoding (`qsa_dense_sdpa_splitkv_s1_native`,
//! `qsa_indexed_sdpa_splitkv_s1_native`, `qsa_sdpa_splitkv_reduce_gated_native`).
#![cfg(target_os = "macos")]
#![allow(clippy::expect_used)]

use std::time::Instant;

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, QsaParams, Qwen4Kernels};

fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            bf16::from_f32(u * scale)
        })
        .collect()
}

#[test]
fn test_should_match_single_pass_qsa_dense_and_indexed_splitkv_exactness() {
    let ctx = MetalContext::new().expect("Metal context");
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
    assert!(pipes.has_qsa_splitkv(), "Split-KV QSA kernels must load");

    let hq = 16_u32;
    let hk = 2_u32;
    let d = 256_u32;
    let in_stride = hq * 2 * d;
    let max_ctx = 4096_u32;

    let k_cache = ctx
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 0xA1, 0.35))
        .expect("k");
    let v_cache = ctx
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 0xB2, 0.35))
        .expect("v");

    // 1. Dense Split-KV parity across S=1 and S=4, num_splits=4 and 8, and non-divisible lengths.
    for &(s, offset, splits) in &[
        (1_u32, 1023_u32, 4_u32),
        (1_u32, 2047_u32, 8_u32),
        (4_u32, 3001_u32, 8_u32),
    ] {
        let q_buf = ctx
            .buffer_from_slice(&det_bf16((s * hq * d) as usize, 0xC3 + u64::from(s), 0.35))
            .expect("q");
        let proj = ctx
            .buffer_from_slice(&det_bf16((s * in_stride) as usize, 0xD4, 0.5))
            .expect("proj");
        let out_ref = ctx
            .buffer_from_slice(&vec![bf16::ZERO; (s * hq * d) as usize])
            .expect("ref");
        let out_sp = ctx
            .buffer_from_slice(&vec![bf16::ZERO; (s * hq * d) as usize])
            .expect("sp");

        let params = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride,
            k_off: 0,
            v_off: 0,
            rotary_dim: 64,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -1.0,
            scale: (d as f32).sqrt().recip(),
        };

        let mut b1 = ctx.begin_batch().expect("b1");
        pipes
            .qsa_dense_sdpa_decode_baseline(
                &mut b1,
                q_buf.view(),
                k_cache.view(),
                v_cache.view(),
                proj.view(),
                out_ref.view(),
                params,
            )
            .expect("baseline");
        b1.commit_and_wait().expect("wait1");

        let mut b2 = ctx.begin_batch().expect("b2");
        pipes
            .qsa_dense_sdpa_splitkv_explicit(
                &mut b2,
                q_buf.view(),
                k_cache.view(),
                v_cache.view(),
                proj.view(),
                out_sp.view(),
                params,
                splits,
            )
            .expect("splitkv");
        b2.commit_and_wait().expect("wait2");

        let r: Vec<bf16> = out_ref.to_vec().expect("r");
        let g: Vec<bf16> = out_sp.to_vec().expect("g");
        let max_diff = r
            .iter()
            .zip(g.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 0.008,
            "dense Split-KV parity failed (s={s}, off={offset}, splits={splits}): \
             max_diff={max_diff}"
        );
    }

    // 2. Sparse Indexed Split-KV parity with negative masked slots (`-1`) and sel_k = 2048.
    let s = 2_u32;
    let sel_k = 2048_u32;
    let mut tok_indices = vec![-1_i32; (s * sel_k) as usize];
    for si in 0..s as usize {
        for j in 0..1900_usize {
            tok_indices[si * sel_k as usize + j] = ((j * 7 + si * 13) % (max_ctx as usize)) as i32;
        }
    }
    let idx_buf = ctx.buffer_from_slice(&tok_indices).expect("idx");
    let q_buf = ctx
        .buffer_from_slice(&det_bf16((s * hq * d) as usize, 0xE5, 0.35))
        .expect("q");
    let proj = ctx
        .buffer_from_slice(&det_bf16((s * in_stride) as usize, 0xF6, 0.5))
        .expect("proj");
    let out_ref = ctx
        .buffer_from_slice(&vec![bf16::ZERO; (s * hq * d) as usize])
        .expect("ref");
    let out_sp = ctx
        .buffer_from_slice(&vec![bf16::ZERO; (s * hq * d) as usize])
        .expect("sp");

    let params = QsaParams {
        s,
        hq,
        hk,
        d,
        in_stride,
        k_off: 0,
        v_off: 0,
        rotary_dim: 64,
        offset: 4000,
        max_ctx,
        eps: 1e-6,
        log_theta_inv: -1.0,
        scale: (d as f32).sqrt().recip(),
    };

    let mut b1 = ctx.begin_batch().expect("b1");
    pipes
        .qsa_indexed_sdpa_decode_baseline(
            &mut b1,
            q_buf.view(),
            k_cache.view(),
            v_cache.view(),
            proj.view(),
            idx_buf.view(),
            out_ref.view(),
            params,
            sel_k,
        )
        .expect("idx base");
    b1.commit_and_wait().expect("w1");

    let mut b2 = ctx.begin_batch().expect("b2");
    pipes
        .qsa_indexed_sdpa_splitkv_explicit(
            &mut b2,
            q_buf.view(),
            k_cache.view(),
            v_cache.view(),
            proj.view(),
            idx_buf.view(),
            out_sp.view(),
            params,
            sel_k,
            8,
        )
        .expect("idx splitkv");
    b2.commit_and_wait().expect("w2");

    let r: Vec<bf16> = out_ref.to_vec().expect("r");
    let g: Vec<bf16> = out_sp.to_vec().expect("g");
    let max_diff = r
        .iter()
        .zip(g.iter())
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 0.008,
        "indexed Split-KV parity failed (sel_k={sel_k}): max_diff={max_diff}"
    );
}

#[test]
fn test_should_benchmark_qsa_splitkv_latency_crossover() {
    let ctx = MetalContext::new().expect("Metal context");
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
    let hq = 16_u32;
    let hk = 2_u32;
    let d = 256_u32;
    let in_stride = hq * 2 * d;
    let max_ctx = 32_768_u32;

    let k_cache = ctx
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 0x101, 0.2))
        .expect("k");
    let v_cache = ctx
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 0x202, 0.2))
        .expect("v");
    let q_buf = ctx
        .buffer_from_slice(&det_bf16((hq * d) as usize, 0x303, 0.2))
        .expect("q");
    let proj = ctx
        .buffer_from_slice(&det_bf16(in_stride as usize, 0x404, 0.2))
        .expect("proj");
    let out = ctx
        .buffer_from_slice(&vec![bf16::ZERO; (hq * d) as usize])
        .expect("out");

    let iters = 30_usize;
    for &kv_len in &[1024_u32, 2048_u32, 4096_u32, 16_384_u32, 32_768_u32] {
        let params = QsaParams {
            s: 1,
            hq,
            hk,
            d,
            in_stride,
            k_off: 0,
            v_off: 0,
            rotary_dim: 64,
            offset: kv_len - 1,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -1.0,
            scale: (d as f32).sqrt().recip(),
        };

        // Warmup + measure baseline (10 layers batched in one CB like real model)
        for _ in 0..3 {
            let mut b = ctx.begin_batch().expect("b");
            pipes
                .qsa_dense_sdpa_decode_baseline(
                    &mut b,
                    q_buf.view(),
                    k_cache.view(),
                    v_cache.view(),
                    proj.view(),
                    out.view(),
                    params,
                )
                .expect("base");
            b.commit_and_wait().expect("w");
        }
        let t0 = Instant::now();
        let mut b = ctx.begin_batch().expect("b");
        for _ in 0..iters {
            pipes
                .qsa_dense_sdpa_decode_baseline(
                    &mut b,
                    q_buf.view(),
                    k_cache.view(),
                    v_cache.view(),
                    proj.view(),
                    out.view(),
                    params,
                )
                .expect("base");
            b.barrier().expect("bar");
        }
        b.commit_and_wait().expect("w");
        let base_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        for &splits in &[4_u32, 8_u32] {
            for _ in 0..3 {
                let mut b = ctx.begin_batch().expect("b");
                pipes
                    .qsa_dense_sdpa_splitkv_explicit(
                        &mut b,
                        q_buf.view(),
                        k_cache.view(),
                        v_cache.view(),
                        proj.view(),
                        out.view(),
                        params,
                        splits,
                    )
                    .expect("sp");
                b.commit_and_wait().expect("w");
            }
            let t1 = Instant::now();
            let mut b = ctx.begin_batch().expect("b");
            for _ in 0..iters {
                pipes
                    .qsa_dense_sdpa_splitkv_explicit(
                        &mut b,
                        q_buf.view(),
                        k_cache.view(),
                        v_cache.view(),
                        proj.view(),
                        out.view(),
                        params,
                        splits,
                    )
                    .expect("sp");
                b.barrier().expect("bar");
            }
            b.commit_and_wait().expect("w");
            let sp_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            eprintln!(
                "[V5-P5 Split-KV bench] dense S=1 L={kv_len:5} splits={splits}: \
                 baseline={base_us:7.1} us  splitkv={sp_us:7.1} us  speedup={:.2}x",
                base_us / sp_us
            );
        }
    }

    // Also benchmark sparse sel_k = 2048 at S = 1 (the real Qwen4 >2K long-context decode path!)
    let sel_k = 2048_u32;
    let tok_indices: Vec<i32> = (0..sel_k as i32).map(|j| j * 15).collect();
    let idx_buf = ctx.buffer_from_slice(&tok_indices).expect("idx");
    let params = QsaParams {
        s: 1,
        hq,
        hk,
        d,
        in_stride,
        k_off: 0,
        v_off: 0,
        rotary_dim: 64,
        offset: 32_000,
        max_ctx,
        eps: 1e-6,
        log_theta_inv: -1.0,
        scale: (d as f32).sqrt().recip(),
    };
    let t0 = Instant::now();
    let mut b = ctx.begin_batch().expect("b");
    for _ in 0..iters {
        pipes
            .qsa_indexed_sdpa_decode_baseline(
                &mut b,
                q_buf.view(),
                k_cache.view(),
                v_cache.view(),
                proj.view(),
                idx_buf.view(),
                out.view(),
                params,
                sel_k,
            )
            .expect("base");
        b.barrier().expect("bar");
    }
    b.commit_and_wait().expect("w");
    let base_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    for &splits in &[4_u32, 8_u32] {
        let t1 = Instant::now();
        let mut b = ctx.begin_batch().expect("b");
        for _ in 0..iters {
            pipes
                .qsa_indexed_sdpa_splitkv_explicit(
                    &mut b,
                    q_buf.view(),
                    k_cache.view(),
                    v_cache.view(),
                    proj.view(),
                    idx_buf.view(),
                    out.view(),
                    params,
                    sel_k,
                    splits,
                )
                .expect("sp");
            b.barrier().expect("bar");
        }
        b.commit_and_wait().expect("w");
        let sp_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        eprintln!(
            "[V5-P5 Split-KV bench] sparse S=1 sel_k=2048 splits={splits}: baseline={base_us:7.1} \
             us  splitkv={sp_us:7.1} us  speedup={:.2}x",
            base_us / sp_us
        );
    }
}
