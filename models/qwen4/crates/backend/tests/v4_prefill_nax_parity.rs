//! Parity and microbenchmark tests for V4-P1 Metal 4.1 NAX FlashAttention Prefill kernels
//! (`clade:DES-477`):
//! 1. Dense QSA NAX FlashAttention prefill (`qsa_dense_sdpa_prefill_nax`) vs `gqa8` baseline.
//! 2. Sparse indexed QSA NAX FlashAttention prefill (`qsa_indexed_sdpa_prefill_nax`) vs `gqa8`.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation
)]

use std::time::Instant;

use half::bf16;
use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement, QsaParams, Qwen4Kernels};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(not(feature = "cuda"))]
type TestBackend = tensa_metal::MetalContext;

fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let f = (((x >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0 * scale;
            bf16::from_f32(f).to_bits()
        })
        .collect()
}

fn max_bf16_diff(a: &[u16], b: &[u16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (bf16::from_bits(x).to_f32() - bf16::from_bits(y).to_f32()).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_should_match_qsa_dense_prefill_nax_and_speedup_over_gqa8() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_qsa_prefill_nax() {
        return;
    }

    let hq = 16_u32;
    let hk = 2_u32;
    let d = 256_u32;
    let in_stride = hq * 2 * d + 2 * hk * d; // 9216

    // Test non-multiple-of-4 (`S = 19, offset = 307`) and Qwen4 chunk (`S = 512, offset = 1536`).
    for &(s, offset) in &[(19_u32, 307_u32), (64_u32, 512_u32)] {
        let max_ctx = offset + s + 16;
        let q_buf = dev
            .buffer_from_slice(&det_bf16((s * hq * d) as usize, 10 + u64::from(s), 0.25))
            .unwrap();
        let k_buf = dev
            .buffer_from_slice(&det_bf16(
                (hk * max_ctx * d) as usize,
                20 + u64::from(s),
                0.25,
            ))
            .unwrap();
        let v_buf = dev
            .buffer_from_slice(&det_bf16(
                (hk * max_ctx * d) as usize,
                30 + u64::from(s),
                0.25,
            ))
            .unwrap();
        let proj_buf = dev
            .buffer_from_slice(&det_bf16((s * in_stride) as usize, 40 + u64::from(s), 0.5))
            .unwrap();
        let out_nax = dev
            .alloc_zeroed_buffer((s * hq * d) as usize * 2, Placement::Host)
            .unwrap();
        let out_base = dev
            .alloc_zeroed_buffer((s * hq * d) as usize * 2, Placement::Host)
            .unwrap();
        let params = QsaParams {
            s,
            hq,
            hk,
            d,
            in_stride,
            k_off: hq * 2 * d,
            v_off: hq * 2 * d + hk * d,
            rotary_dim: 64,
            offset,
            max_ctx,
            eps: 1e-6,
            log_theta_inv: -0.05,
            scale: (d as f32).sqrt().recip(),
        };

        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .qsa_dense_sdpa_gated_only(
                &mut b,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                proj_buf.view(),
                out_nax.view(),
                params,
            )
            .unwrap();
        pipes
            .qsa_dense_sdpa_prefill_baseline(
                &mut b,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                proj_buf.view(),
                out_base.view(),
                params,
            )
            .unwrap();
        b.commit_and_wait().unwrap();

        let mut hn = vec![0_u16; (s * hq * d) as usize];
        let mut hb = vec![0_u16; (s * hq * d) as usize];
        out_nax.read_into(&mut hn).unwrap();
        out_base.read_into(&mut hb).unwrap();
        let diff = max_bf16_diff(&hn, &hb);
        eprintln!("[V4-P1 QSA Dense NAX S={s} off={offset}] max_diff={diff:.6}");
        assert!(diff <= 2e-2, "QSA dense NAX mismatch at S={s}: {diff}");
    }

    // Microbenchmark: S=512 prefill at offset=1536 (ctx=2048).
    let (s, offset) = (512_u32, 1536_u32);
    let max_ctx = 2048_u32;
    let q_bm = dev
        .buffer_from_slice(&det_bf16((s * hq * d) as usize, 1, 0.2))
        .unwrap();
    let k_bm = dev
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 2, 0.2))
        .unwrap();
    let v_bm = dev
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 3, 0.2))
        .unwrap();
    let p_bm = dev
        .buffer_from_slice(&det_bf16((s * in_stride) as usize, 4, 0.5))
        .unwrap();
    let o_bm = dev
        .alloc_zeroed_buffer((s * hq * d) as usize * 2, Placement::Device)
        .unwrap();
    let params = QsaParams {
        s,
        hq,
        hk,
        d,
        in_stride,
        k_off: hq * 2 * d,
        v_off: hq * 2 * d + hk * d,
        rotary_dim: 64,
        offset,
        max_ctx,
        eps: 1e-6,
        log_theta_inv: -0.05,
        scale: (d as f32).sqrt().recip(),
    };
    for _ in 0..2 {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .qsa_dense_sdpa_gated_only(
                &mut b,
                q_bm.view(),
                k_bm.view(),
                v_bm.view(),
                p_bm.view(),
                o_bm.view(),
                params,
            )
            .unwrap();
        b.commit_and_wait().unwrap();
        let mut b2 = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .qsa_dense_sdpa_prefill_baseline(
                &mut b2,
                q_bm.view(),
                k_bm.view(),
                v_bm.view(),
                p_bm.view(),
                o_bm.view(),
                params,
            )
            .unwrap();
        b2.commit_and_wait().unwrap();
    }
    let t0 = Instant::now();
    {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        for _ in 0..10 {
            pipes
                .qsa_dense_sdpa_gated_only(
                    &mut b,
                    q_bm.view(),
                    k_bm.view(),
                    v_bm.view(),
                    p_bm.view(),
                    o_bm.view(),
                    params,
                )
                .unwrap();
            b.barrier().unwrap();
        }
        b.commit_and_wait().unwrap();
    }
    let ms_nax = t0.elapsed().as_secs_f64() * 100.0;
    let t1 = Instant::now();
    {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        for _ in 0..10 {
            pipes
                .qsa_dense_sdpa_prefill_baseline(
                    &mut b,
                    q_bm.view(),
                    k_bm.view(),
                    v_bm.view(),
                    p_bm.view(),
                    o_bm.view(),
                    params,
                )
                .unwrap();
            b.barrier().unwrap();
        }
        b.commit_and_wait().unwrap();
    }
    let ms_base = t1.elapsed().as_secs_f64() * 100.0;
    eprintln!(
        "[V4-P1 QSA Dense S=512 off=1536] nax={ms_nax:.3} ms vs gqa8={ms_base:.3} ms ({:.2}x)",
        ms_base / ms_nax.max(1e-6)
    );
    assert!(
        ms_nax < ms_base,
        "QSA dense NAX should outperform gqa8 baseline"
    );
}

#[test]
fn test_should_match_qsa_indexed_prefill_nax_and_speedup_over_gqa8() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_qsa_prefill_nax() {
        return;
    }

    let hq = 16_u32;
    let hk = 2_u32;
    let d = 256_u32;
    let in_stride = hq * 2 * d + 2 * hk * d;
    let max_ctx = 8192_u32;
    let s = 32_u32;
    let sel_k = 2052_u32; // 512 blocks * 4 + 4 tail

    let mut tok_idx = vec![-1_i32; (s * sel_k) as usize];
    for row in 0..(s as usize) {
        let valid = (sel_k as usize) - (row % 7) * 5;
        for j in 0..valid {
            tok_idx[row * (sel_k as usize) + j] = ((j * 3 + row * 17) % (max_ctx as usize)) as i32;
        }
    }

    let q_buf = dev
        .buffer_from_slice(&det_bf16((s * hq * d) as usize, 101, 0.25))
        .unwrap();
    let k_buf = dev
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 102, 0.25))
        .unwrap();
    let v_buf = dev
        .buffer_from_slice(&det_bf16((hk * max_ctx * d) as usize, 103, 0.25))
        .unwrap();
    let proj_buf = dev
        .buffer_from_slice(&det_bf16((s * in_stride) as usize, 104, 0.5))
        .unwrap();
    let idx_buf = dev.buffer_from_slice(&tok_idx).unwrap();
    let out_nax = dev
        .alloc_zeroed_buffer((s * hq * d) as usize * 2, Placement::Host)
        .unwrap();
    let out_base = dev
        .alloc_zeroed_buffer((s * hq * d) as usize * 2, Placement::Host)
        .unwrap();
    let params = QsaParams {
        s,
        hq,
        hk,
        d,
        in_stride,
        k_off: hq * 2 * d,
        v_off: hq * 2 * d + hk * d,
        rotary_dim: 64,
        offset: 6000,
        max_ctx,
        eps: 1e-6,
        log_theta_inv: -0.05,
        scale: (d as f32).sqrt().recip(),
    };

    let mut b = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .qsa_indexed_sdpa_with_sel_k(
            &mut b,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            proj_buf.view(),
            idx_buf.view(),
            out_nax.view(),
            params,
            sel_k,
        )
        .unwrap();
    pipes
        .qsa_indexed_sdpa_prefill_baseline(
            &mut b,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            proj_buf.view(),
            idx_buf.view(),
            out_base.view(),
            params,
            sel_k,
        )
        .unwrap();
    b.commit_and_wait().unwrap();

    let mut hn = vec![0_u16; (s * hq * d) as usize];
    let mut hb = vec![0_u16; (s * hq * d) as usize];
    out_nax.read_into(&mut hn).unwrap();
    out_base.read_into(&mut hb).unwrap();
    let diff = max_bf16_diff(&hn, &hb);
    eprintln!("[V4-P1 QSA Sparse NAX S={s} sel_k={sel_k}] max_diff={diff:.6}");
    assert!(diff <= 2e-2, "QSA sparse NAX mismatch: {diff}");

    // Benchmark at Qwen4 LongCtx chunk size: S=512, sel_k=2052!
    let s_bm = 512_u32;
    let mut tok_idx_bm = vec![0_i32; (s_bm * sel_k) as usize];
    for row in 0..(s_bm as usize) {
        for j in 0..(sel_k as usize) {
            tok_idx_bm[row * (sel_k as usize) + j] = ((j * 3 + row) % (max_ctx as usize)) as i32;
        }
    }
    let q_bm = dev
        .buffer_from_slice(&det_bf16((s_bm * hq * d) as usize, 201, 0.2))
        .unwrap();
    let p_bm = dev
        .buffer_from_slice(&det_bf16((s_bm * in_stride) as usize, 202, 0.5))
        .unwrap();
    let idx_bm = dev.buffer_from_slice(&tok_idx_bm).unwrap();
    let o_bm = dev
        .alloc_zeroed_buffer((s_bm * hq * d) as usize * 2, Placement::Device)
        .unwrap();
    let params_bm = QsaParams { s: s_bm, ..params };
    for _ in 0..2 {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .qsa_indexed_sdpa_with_sel_k(
                &mut b,
                q_bm.view(),
                k_buf.view(),
                v_buf.view(),
                p_bm.view(),
                idx_bm.view(),
                o_bm.view(),
                params_bm,
                sel_k,
            )
            .unwrap();
        b.commit_and_wait().unwrap();
        let mut b2 = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .qsa_indexed_sdpa_prefill_baseline(
                &mut b2,
                q_bm.view(),
                k_buf.view(),
                v_buf.view(),
                p_bm.view(),
                idx_bm.view(),
                o_bm.view(),
                params_bm,
                sel_k,
            )
            .unwrap();
        b2.commit_and_wait().unwrap();
    }
    let t0 = Instant::now();
    {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        for _ in 0..10 {
            pipes
                .qsa_indexed_sdpa_with_sel_k(
                    &mut b,
                    q_bm.view(),
                    k_buf.view(),
                    v_buf.view(),
                    p_bm.view(),
                    idx_bm.view(),
                    o_bm.view(),
                    params_bm,
                    sel_k,
                )
                .unwrap();
            b.barrier().unwrap();
        }
        b.commit_and_wait().unwrap();
    }
    let ms_nax = t0.elapsed().as_secs_f64() * 100.0;
    let t1 = Instant::now();
    {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        for _ in 0..10 {
            pipes
                .qsa_indexed_sdpa_prefill_baseline(
                    &mut b,
                    q_bm.view(),
                    k_buf.view(),
                    v_buf.view(),
                    p_bm.view(),
                    idx_bm.view(),
                    o_bm.view(),
                    params_bm,
                    sel_k,
                )
                .unwrap();
            b.barrier().unwrap();
        }
        b.commit_and_wait().unwrap();
    }
    let ms_base = t1.elapsed().as_secs_f64() * 100.0;
    eprintln!(
        "[V4-P1 QSA Sparse S=512 sel_k=2052] nax={ms_nax:.3} ms vs gqa8={ms_base:.3} ms ({:.2}x)",
        ms_base / ms_nax.max(1e-6)
    );
    assert!(
        ms_nax < ms_base,
        "QSA sparse NAX should outperform gqa8 baseline"
    );
}
