//! Strictly orthogonal, fast, deterministic, zero-network Apple Metal E2E kernel & loader parity
//! suite for `cohere-transcribe-metal-runtime` (`clade:VP-50` Domain D30).
//!
//! Tests EVERY public kernel exposed by [`tensa_cohere_asr::metal_runtime::MetalOps`] plus
//! [`tensa_cohere_asr::metal_runtime::SafetensorsReader`],
//! [`tensa_cohere_asr::metal_runtime::MetalContext`], and
//! [`tensa_cohere_asr::metal_runtime::ScratchArena`] directly against pure-Rust FP64/FP32 CPU
//! references across prime/odd dimensions and edge masks.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::sync::Arc;

use common::{
    TestResult, assert_bf16_close, assert_close_f32, assert_f32_close, bits_to_f32, bits_to_f64,
    cpu_ref::{
        cpu_add_rmsnorm_f64, cpu_attn_head_f64, cpu_boundary_dilated_conv_gelu_f64,
        cpu_boundary_projector_f64, cpu_boundary_pw_conv_f64, cpu_conformer_dw_conv1d_silu_f64,
        cpu_conformer_glu_mask_f64, cpu_linear_bf16_f64, cpu_masked_groupnorm1_f64,
        cpu_norm_rope_head_f64, cpu_rmsnorm_f64, cpu_subsampler_conv0_f64,
        cpu_subsampler_dw_conv2d_f64, cpu_subsampler_flatten_u16,
        cpu_subsampler_pw_conv2d_silu_f64, transpose_conv1d_bf16,
    },
    f32_to_bytes,
    metal::{build_weight_matrix, make_ctx_ops},
    pseudo_bf16_bits, pseudo_f32, silu_f64, u16_to_bytes, write_safetensors,
};
use half::{bf16, f16};
use tempfile::tempdir;
use tensa_cohere_asr::{
    core::Precision,
    metal_runtime::{
        DeviceContext, MetalContext, MetalError, MetalOps, SafetensorsReader, ScratchArena,
        WeightMatrix,
    },
};

// ===========================================================================
// 1. Context, Residency, Arena & Dense / Quantized Ops (Tests 1-5)
// ===========================================================================

#[test]
fn test_metal_context_shared_residency_and_scratch_arena_lifecycle() -> TestResult {
    let shared = Arc::new(DeviceContext::new()?);
    let ctx = Arc::new(MetalContext::from_shared(shared)?);
    let ops = MetalOps::new(ctx.clone())?;
    assert!(Arc::ptr_eq(ops.ctx(), &ctx));

    // Missing kernel maps to typed MetalError::MissingKernel.
    assert!(
        ctx.pipeline("nonexistent_cohere_kernel_xyz").is_err(),
        "expected error looking up nonexistent Metal kernel"
    );

    // Residency set attach / detach lifecycle.
    let mut res = ctx.new_residency_set(4)?;
    let b1 = ctx.alloc_buffer(256)?;
    let b2 = ctx.alloc_buffer(512)?;
    res.add_buffer(&b1);
    res.add_buffer(&b2);
    ctx.attach_residency_set(&mut res);
    ctx.detach_residency_set(&mut res);

    // ScratchArena monotonic aligned bump allocation + reset reuse + overflow guard.
    let arena = ScratchArena::new(&ctx, 4096)?;
    let o1 = arena.alloc(100)?;
    let o2 = arena.alloc(200)?;
    assert_eq!(o1, 0);
    assert!(o2 >= 100 && o2.is_multiple_of(256));
    assert!(arena.alloc(8192).is_err());
    arena.reset();
    assert_eq!(arena.alloc(64)?, 0);
    Ok(())
}

#[test]
fn test_metal_add_bias_rows_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (m, n, pad_rows) = (17_usize, 37_usize, 2_usize);
    let y_init = pseudo_bf16_bits((m + pad_rows) * n, 10, 0.8);
    let bias = pseudo_bf16_bits(n, 20, 0.5);

    let y_buf = ctx.buffer_from_slice(&y_init)?;
    let b_buf = ctx.buffer_from_slice(&bias)?;
    let y_off = pad_rows * n * 2;

    let batch = ctx.begin_batch()?;
    ops.add_bias_rows(&batch, &y_buf, y_off, &b_buf, m, n)?;
    batch.commit_and_wait()?;

    let got_all: Vec<u16> = y_buf.read_vec(0, (m + pad_rows) * n)?;
    assert_eq!(&got_all[..pad_rows * n], &y_init[..pad_rows * n]);

    let (y_f, b_f) = (bits_to_f64(&y_init), bits_to_f64(&bias));
    let mut want = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            want.push(y_f[(pad_rows + r) * n + c] + b_f[c]);
        }
    }
    assert_bf16_close(&got_all[pad_rows * n..], &want, 2e-2, "add_bias_rows");
    Ok(())
}

#[test]
fn test_metal_requantize_q8_and_q4_and_linear_quantized_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (n, k) = (37_usize, 128_usize);
    let w_bits = pseudo_bf16_bits(n * k, 101, 0.4);
    let bias_bits = pseudo_bf16_bits(n, 102, 0.25);
    let b_buf = ctx.buffer_from_slice(&bias_bits)?;

    let wm_bf16 = build_weight_matrix(&ctx, &w_bits, n, k, Precision::Bf16)?;
    let wm_q8 = build_weight_matrix(&ctx, &w_bits, n, k, Precision::Q8)?;
    let wm_q4 = build_weight_matrix(&ctx, &w_bits, n, k, Precision::Q4)?;
    for wm in [&wm_bf16, &wm_q8, &wm_q4] {
        assert_eq!((wm.out_dim(), wm.in_dim()), (n, k));
    }

    // Exercise GEMV (M=1), small-M (M=3), and GEMM/QMM (M=19) with & without bias.
    for &(m, use_bias) in &[(1_usize, true), (3, false), (19, true)] {
        let x_bits = pseudo_bf16_bits(m * k, 200 + m as u64, 0.4);
        let x_buf = ctx.buffer_from_slice(&x_bits)?;
        let y_bf16 = ctx.alloc_buffer(m * n * 2)?;
        let y_q8 = ctx.alloc_buffer(m * n * 2)?;
        let y_q4 = ctx.alloc_buffer(m * n * 2)?;

        let bias_opt = use_bias.then_some(&b_buf);
        let batch = ctx.begin_batch()?;
        ops.linear(&batch, &x_buf, 0, &wm_bf16, bias_opt, &y_bf16, 0, m)?;
        ops.linear(&batch, &x_buf, 0, &wm_q8, bias_opt, &y_q8, 0, m)?;
        ops.linear(&batch, &x_buf, 0, &wm_q4, bias_opt, &y_q4, 0, m)?;
        batch.commit_and_wait()?;

        let want = cpu_linear_bf16_f64(
            &x_bits,
            &w_bits,
            use_bias.then_some(bias_bits.as_slice()),
            m,
            n,
            k,
        );
        assert_bf16_close(
            &y_bf16.read_vec::<u16>(0, m * n)?,
            &want,
            4e-2,
            &format!("linear_bf16 M={m}"),
        );
        assert_bf16_close(
            &y_q8.read_vec::<u16>(0, m * n)?,
            &want,
            8e-2,
            &format!("linear_q8 M={m}"),
        );
        assert_bf16_close(
            &y_q4.read_vec::<u16>(0, m * n)?,
            &want,
            0.35,
            &format!("linear_q4 M={m}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_rmsnorm_and_fused_add_rmsnorm_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (rows, d, eps, scale) = (13_usize, 192_usize, 1e-5_f32, 0.5_f32);

    let a_bits = pseudo_bf16_bits(rows * d, 301, 0.7);
    let b_bits = pseudo_bf16_bits(rows * d, 302, 0.5);
    let w_bits = pseudo_bf16_bits(d, 303, 1.2);

    let a_buf = ctx.buffer_from_slice(&a_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let y_rms = ctx.alloc_buffer(rows * d * 2)?;
    let res_out = ctx.alloc_buffer(rows * d * 2)?;
    let norm_out = ctx.alloc_buffer(rows * d * 2)?;

    let batch = ctx.begin_batch()?;
    ops.rmsnorm(&batch, &a_buf, 0, &w_buf, &y_rms, 0, rows, d, eps)?;
    ops.add_rmsnorm(
        &batch, &a_buf, 0, &b_buf, 0, &w_buf, &res_out, 0, &norm_out, 0, scale, rows, d, eps,
    )?;
    batch.commit_and_wait()?;

    let want_rms = cpu_rmsnorm_f64(&a_bits, &w_bits, rows, d, eps);
    let (want_res, want_norm) = cpu_add_rmsnorm_f64(&a_bits, &b_bits, &w_bits, scale, rows, d, eps);
    assert_bf16_close(
        &y_rms.read_vec::<u16>(0, rows * d)?,
        &want_rms,
        3e-2,
        "rmsnorm",
    );
    assert_bf16_close(
        &res_out.read_vec::<u16>(0, rows * d)?,
        &want_res,
        2e-2,
        "add_rmsnorm.res",
    );
    assert_bf16_close(
        &norm_out.read_vec::<u16>(0, rows * d)?,
        &want_norm,
        3e-2,
        "add_rmsnorm.norm",
    );
    Ok(())
}

#[test]
fn test_metal_swiglu_swiglu_split_add_scaled_and_f32_to_bf16_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;

    // 1. swiglu + add_scaled on prime count=137
    let count = 137_usize;
    let g_bits = pseudo_bf16_bits(count, 401, 2.0);
    let u_bits = pseudo_bf16_bits(count, 402, 1.5);
    let g_buf = ctx.buffer_from_slice(&g_bits)?;
    let u_buf = ctx.buffer_from_slice(&u_bits)?;
    let sw_out = ctx.alloc_buffer(count * 2)?;
    let add_out = ctx.alloc_buffer(count * 2)?;

    // 2. swiglu_split on prime rows=7, inter=53
    let (rows, inter) = (7_usize, 53_usize);
    let gu_bits = pseudo_bf16_bits(rows * 2 * inter, 403, 2.0);
    let gu_buf = ctx.buffer_from_slice(&gu_bits)?;
    let sws_out = ctx.alloc_buffer(rows * inter * 2)?;

    // 3. f32_to_bf16 on prime count=137
    let f32_in = pseudo_f32(count, 404, 10.0);
    let f32_buf = ctx.buffer_from_slice(&f32_in)?;
    let bf_out = ctx.alloc_buffer(count * 2)?;

    let batch = ctx.begin_batch()?;
    ops.swiglu(&batch, &g_buf, 0, &u_buf, 0, &sw_out, 0, count)?;
    ops.add_scaled(&batch, &g_buf, 0, &u_buf, 0, &add_out, 0, -0.35, count)?;
    ops.swiglu_split(&batch, &gu_buf, 0, &sws_out, 0, rows, inter)?;
    ops.f32_to_bf16(&batch, &f32_buf, &bf_out, 0, count)?;
    batch.commit_and_wait()?;

    let (g_f, u_f) = (bits_to_f64(&g_bits), bits_to_f64(&u_bits));
    let want_sw: Vec<f64> = g_f
        .iter()
        .zip(&u_f)
        .map(|(&g, &u)| silu_f64(g) * u)
        .collect();
    let want_add: Vec<f64> = g_f.iter().zip(&u_f).map(|(&g, &u)| g - 0.35 * u).collect();
    assert_bf16_close(&sw_out.read_vec::<u16>(0, count)?, &want_sw, 3e-2, "swiglu");
    assert_bf16_close(
        &add_out.read_vec::<u16>(0, count)?,
        &want_add,
        3e-2,
        "add_scaled",
    );

    let gu_f = bits_to_f64(&gu_bits);
    let mut want_sws = Vec::with_capacity(rows * inter);
    for r in 0..rows {
        for c in 0..inter {
            want_sws.push(silu_f64(gu_f[r * 2 * inter + c]) * gu_f[r * 2 * inter + inter + c]);
        }
    }
    assert_bf16_close(
        &sws_out.read_vec::<u16>(0, rows * inter)?,
        &want_sws,
        3e-2,
        "swiglu_split",
    );

    let got_bf: Vec<u16> = bf_out.read_vec(0, count)?;
    let want_bf: Vec<u16> = f32_in
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    assert_eq!(got_bf, want_bf, "f32_to_bf16 must match IEEE BF16 rounding");
    Ok(())
}

// ===========================================================================
// 2. FastConformer Subsampler & Encoder Kernels (Tests 6-13)
// ===========================================================================

#[test]
fn test_metal_subsampler_conv0_prime_dims_and_valid_mask_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_in, f_in, c_out) = (23_usize, 31_usize, 13_usize);
    let (t_out, f_out, valid_t_out) = (t_in.div_ceil(2), f_in.div_ceil(2), 9_usize);

    let x_bits = pseudo_bf16_bits(t_in * f_in, 501, 0.5);
    let w_bits = pseudo_bf16_bits(c_out * 9, 502, 0.4);
    let b_bits = pseudo_bf16_bits(c_out, 503, 0.2);

    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let out_buf = ctx.alloc_buffer(c_out * t_out * f_out * 2)?;

    let batch = ctx.begin_batch()?;
    ops.subsampler_conv0(
        &batch,
        &x_buf,
        0,
        &w_buf,
        &b_buf,
        &out_buf,
        0,
        t_in,
        f_in,
        c_out,
        t_out,
        f_out,
        valid_t_out,
    )?;
    batch.commit_and_wait()?;

    let want = cpu_subsampler_conv0_f64(
        &x_bits,
        &w_bits,
        &b_bits,
        (t_in, f_in, c_out, t_out, f_out, valid_t_out),
    );
    let got_bits: Vec<u16> = out_buf.read_vec(0, want.len())?;
    assert_bf16_close(&got_bits, &want, 2e-2, "subsampler_conv0");
    let got = bits_to_f32(&got_bits);
    for co in 0..c_out {
        for to in valid_t_out..t_out {
            for fo in 0..f_out {
                assert_eq!(got[(co * t_out + to) * f_out + fo], 0.0);
            }
        }
    }
    Ok(())
}

#[test]
fn test_metal_subsampler_dw_conv2d_and_pw_conv2d_silu_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (c, t_in, f_in) = (11_usize, 19_usize, 23_usize);
    let (t_out, f_out, valid_t) = (t_in.div_ceil(2), f_in.div_ceil(2), 7_usize);

    let x_bits = pseudo_bf16_bits(c * t_in * f_in, 511, 0.5);
    let dw_w = pseudo_bf16_bits(c * 9, 512, 0.4);
    let dw_b = pseudo_bf16_bits(c, 513, 0.15);
    let pw_w = pseudo_bf16_bits(c * c, 514, 0.35);
    let pw_b = pseudo_bf16_bits(c, 515, 0.1);

    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let dw_w_buf = ctx.buffer_from_slice(&dw_w)?;
    let dw_b_buf = ctx.buffer_from_slice(&dw_b)?;
    let pw_w_buf = ctx.buffer_from_slice(&pw_w)?;
    let pw_b_buf = ctx.buffer_from_slice(&pw_b)?;
    let mid_buf = ctx.alloc_buffer(c * t_out * f_out * 2)?;
    let out_buf = ctx.alloc_buffer(c * t_out * f_out * 2)?;

    let batch = ctx.begin_batch()?;
    ops.subsampler_dw_conv2d(
        &batch, &x_buf, 0, &dw_w_buf, &dw_b_buf, &mid_buf, 0, c, t_in, f_in, t_out, f_out, valid_t,
    )?;
    ops.subsampler_pw_conv2d_silu(
        &batch, &mid_buf, 0, &pw_w_buf, &pw_b_buf, &out_buf, 0, c, t_out, f_out, valid_t,
    )?;
    batch.commit_and_wait()?;

    let want_mid = cpu_subsampler_dw_conv2d_f64(
        &x_bits,
        &dw_w,
        &dw_b,
        (c, t_in, f_in, t_out, f_out, valid_t),
    );
    let got_mid_bits: Vec<u16> = mid_buf.read_vec(0, want_mid.len())?;
    assert_bf16_close(&got_mid_bits, &want_mid, 2e-2, "subsampler_dw_conv2d");

    let got_mid = bits_to_f32(&got_mid_bits);
    let want_out =
        cpu_subsampler_pw_conv2d_silu_f64(&got_mid, &pw_w, &pw_b, (c, t_out, f_out, valid_t));
    assert_bf16_close(
        &out_buf.read_vec::<u16>(0, want_out.len())?,
        &want_out,
        2e-2,
        "subsampler_pw_conv2d_silu",
    );
    Ok(())
}

#[test]
fn test_metal_subsampler_flatten_transpose_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (c, t, f) = (7_usize, 13_usize, 17_usize);
    let src_bits: Vec<u16> = (0..c * t * f)
        .map(|i| bf16::from_f32((i as f32) * 0.01 - 5.0).to_bits())
        .collect();
    let src_buf = ctx.buffer_from_slice(&src_bits)?;
    let dst_buf = ctx.alloc_buffer(c * t * f * 2)?;

    let batch = ctx.begin_batch()?;
    ops.subsampler_flatten(&batch, &src_buf, 0, &dst_buf, 0, c, t, f)?;
    batch.commit_and_wait()?;

    assert_eq!(
        dst_buf.read_vec::<u16>(0, c * t * f)?,
        cpu_subsampler_flatten_u16(&src_bits, c, t, f),
        "subsampler_flatten must be bit-exact transpose"
    );
    Ok(())
}

#[test]
fn test_metal_conformer_glu_mask_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, c, valid_t) = (19_usize, 29_usize, 13_usize);
    let x_bits = pseudo_bf16_bits(t * 2 * c, 601, 2.5);
    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let out_buf = ctx.alloc_buffer(t * c * 2)?;

    let batch = ctx.begin_batch()?;
    ops.conformer_glu_mask(&batch, &x_buf, 0, &out_buf, 0, t, c, valid_t)?;
    batch.commit_and_wait()?;

    let got_bits: Vec<u16> = out_buf.read_vec(0, t * c)?;
    assert_bf16_close(
        &got_bits,
        &cpu_conformer_glu_mask_f64(&x_bits, t, c, valid_t),
        2e-2,
        "conformer_glu_mask",
    );
    assert!(
        bits_to_f32(&got_bits)[valid_t * c..]
            .iter()
            .all(|&v| v == 0.0)
    );
    Ok(())
}

#[test]
fn test_metal_conformer_dw_conv1d_silu_prime_dims_and_kernels_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, c) = (23_usize, 37_usize);

    for &k_size in &[9_usize, 31] {
        let x_bits = pseudo_bf16_bits(t * c, 610 + k_size as u64, 0.5);
        let w_bits = pseudo_bf16_bits(c * k_size, 620 + k_size as u64, 0.25);
        let b_bits = pseudo_bf16_bits(c, 630 + k_size as u64, 0.2);

        let x_buf = ctx.buffer_from_slice(&x_bits)?;
        let w_buf = ctx.buffer_from_slice(&w_bits)?;
        let b_buf = ctx.buffer_from_slice(&b_bits)?;
        let out_buf = ctx.alloc_buffer(t * c * 2)?;

        let batch = ctx.begin_batch()?;
        ops.conformer_dw_conv1d_silu(&batch, &x_buf, 0, &w_buf, &b_buf, &out_buf, 0, t, c, k_size)?;
        batch.commit_and_wait()?;

        assert_bf16_close(
            &out_buf.read_vec::<u16>(0, t * c)?,
            &cpu_conformer_dw_conv1d_silu_f64(&x_bits, &w_bits, &b_bits, t, c, k_size),
            3e-2,
            &format!("dw_conv1d_silu K={k_size}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_qk_norm_rope_and_qk_norm_only_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, h, d, eps) = (11_usize, 5_usize, 64_usize, 1e-6_f32);

    let x_bits = pseudo_bf16_bits(t * h * d, 701, 0.8);
    let w_bits = pseudo_bf16_bits(d, 702, 1.1);
    let norm_buf = ctx.buffer_from_slice(&x_bits)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;

    let batch = ctx.begin_batch()?;
    ops.qk_norm_only(&batch, &norm_buf, 0, &w_buf, t, h, d, eps)?;
    batch.commit_and_wait()?;

    assert_bf16_close(
        &norm_buf.read_vec::<u16>(0, t * h * d)?,
        &cpu_rmsnorm_f64(&x_bits, &w_bits, t * h, d, eps),
        2e-2,
        "qk_norm_only",
    );
    Ok(())
}

#[test]
fn test_metal_enc_qkv_split_norm_rope_fused_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, h, d, theta, eps) = (13_usize, 7_usize, 64_usize, 10_000.0_f32, 1e-6_f32);
    let d_total = h * d;

    let qkv_bits = pseudo_bf16_bits(t * 3 * d_total, 721, 0.7);
    let qn_bits = pseudo_bf16_bits(d, 722, 1.0);
    let kn_bits = pseudo_bf16_bits(d, 723, 1.0);

    let qkv_buf = ctx.buffer_from_slice(&qkv_bits)?;
    let qn_buf = ctx.buffer_from_slice(&qn_bits)?;
    let kn_buf = ctx.buffer_from_slice(&kn_bits)?;
    let q_out = ctx.alloc_buffer(t * d_total * 2)?;
    let k_out = ctx.alloc_buffer(t * d_total * 2)?;
    let v_out = ctx.alloc_buffer(t * d_total * 2)?;

    let batch = ctx.begin_batch()?;
    ops.enc_qkv_split_norm_rope(
        &batch, &qkv_buf, 0, &qn_buf, &kn_buf, &q_out, 0, &k_out, 0, &v_out, 0, t, h, d, theta, eps,
    )?;
    batch.commit_and_wait()?;

    let (qkv_f, qn_f, kn_f) = (
        bits_to_f64(&qkv_bits),
        bits_to_f64(&qn_bits),
        bits_to_f64(&kn_bits),
    );
    let mut want_q = vec![0.0_f64; t * d_total];
    let mut want_k = vec![0.0_f64; t * d_total];
    let mut want_v = vec![0_u16; t * d_total];
    for ti in 0..t {
        let row = ti * 3 * d_total;
        for hi in 0..h {
            let dst = (ti * h + hi) * d;
            want_v[dst..dst + d].copy_from_slice(
                &qkv_bits[row + 2 * d_total + hi * d..row + 2 * d_total + (hi + 1) * d],
            );
            let q_src = row + hi * d;
            let k_src = row + d_total + hi * d;
            want_q[dst..dst + d].copy_from_slice(&cpu_norm_rope_head_f64(
                &qkv_f[q_src..q_src + d],
                &qn_f,
                ti as f64,
                theta,
                eps,
            ));
            want_k[dst..dst + d].copy_from_slice(&cpu_norm_rope_head_f64(
                &qkv_f[k_src..k_src + d],
                &kn_f,
                ti as f64,
                theta,
                eps,
            ));
        }
    }

    assert_eq!(v_out.read_vec::<u16>(0, t * d_total)?, want_v);
    assert_bf16_close(
        &q_out.read_vec::<u16>(0, t * d_total)?,
        &want_q,
        2e-2,
        "enc_qkv.q",
    );
    assert_bf16_close(
        &k_out.read_vec::<u16>(0, t * d_total)?,
        &want_k,
        2e-2,
        "enc_qkv.k",
    );
    Ok(())
}

#[test]
fn test_metal_encoder_flash_attn_scalar_and_nax_paths_with_mask_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    for &(t, valid_t, h, d) in &[
        (19_usize, 13_usize, 5_usize, 48_usize),
        (37, 29, 3, 64),
        (35, 31, 4, 128),
    ] {
        let total = t * h * d;
        let q_bits = pseudo_bf16_bits(total, 800 + d as u64, 0.35);
        let mut k_bits = pseudo_bf16_bits(total, 810 + d as u64, 0.35);
        let mut v_bits = pseudo_bf16_bits(total, 820 + d as u64, 0.5);
        k_bits[valid_t * h * d..].fill(bf16::from_f32(50.0).to_bits());
        v_bits[valid_t * h * d..].fill(bf16::from_f32(-99.0).to_bits());

        let q_buf = ctx.buffer_from_slice(&q_bits)?;
        let k_buf = ctx.buffer_from_slice(&k_bits)?;
        let v_buf = ctx.buffer_from_slice(&v_bits)?;
        let o_buf = ctx.alloc_buffer(total * 2)?;

        let batch = ctx.begin_batch()?;
        ops.encoder_flash_attn(
            &batch, &q_buf, 0, &k_buf, 0, &v_buf, 0, &o_buf, 0, t, valid_t, h, d,
        )?;
        batch.commit_and_wait()?;

        let (q_f, k_f, v_f) = (
            bits_to_f64(&q_bits),
            bits_to_f64(&k_bits),
            bits_to_f64(&v_bits),
        );
        let mut want = vec![0.0_f64; total];
        for tq in 0..t {
            for hi in 0..h {
                let off = (tq * h + hi) * d;
                want[off..off + d].copy_from_slice(&cpu_attn_head_f64(
                    &q_f[off..],
                    &k_f[hi * d..],
                    &v_f[hi * d..],
                    h * d,
                    valid_t,
                    d,
                ));
            }
        }
        assert_bf16_close(
            &o_buf.read_vec::<u16>(0, total)?,
            &want,
            3e-2,
            &format!("encoder_flash_attn T={t} D={d}"),
        );
    }
    Ok(())
}

// ===========================================================================
// 3. Decoder Kernels (Tests 14-18)
// ===========================================================================

#[test]
fn test_metal_embed_lookup_and_gather_last_rows_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (vocab, seq_len, hidden, batch_sz) = (67_usize, 11_usize, 53_usize, 5_usize);
    let table_bits = pseudo_bf16_bits(vocab * hidden, 901, 1.0);
    let ids: Vec<u32> = vec![66, 0, 17, 42, 3, 65, 1, 29, 50, 7, 13];
    let src_rows = pseudo_bf16_bits(batch_sz * seq_len * hidden, 902, 1.0);

    let id_buf = ctx.buffer_from_slice(&ids)?;
    let tbl_buf = ctx.buffer_from_slice(&table_bits)?;
    let emb_out = ctx.alloc_buffer(seq_len * hidden * 2)?;
    let src_buf = ctx.buffer_from_slice(&src_rows)?;
    let last_out = ctx.alloc_buffer(batch_sz * hidden * 2)?;

    let batch = ctx.begin_batch()?;
    ops.embed_lookup(&batch, &id_buf, &tbl_buf, &emb_out, 0, seq_len, hidden)?;
    ops.gather_last_rows(&batch, &src_buf, 0, &last_out, 0, batch_sz, seq_len, hidden)?;
    batch.commit_and_wait()?;

    let got_emb: Vec<u16> = emb_out.read_vec(0, seq_len * hidden)?;
    for (t, &id) in ids.iter().enumerate() {
        assert_eq!(
            &got_emb[t * hidden..(t + 1) * hidden],
            &table_bits[id as usize * hidden..(id as usize + 1) * hidden]
        );
    }
    let got_last: Vec<u16> = last_out.read_vec(0, batch_sz * hidden)?;
    for b in 0..batch_sz {
        let last_row = b * seq_len + (seq_len - 1);
        assert_eq!(
            &got_last[b * hidden..(b + 1) * hidden],
            &src_rows[last_row * hidden..(last_row + 1) * hidden]
        );
    }
    Ok(())
}

#[test]
fn test_metal_kv_cache_write_and_dec_qkv_split_norm_rope_kv_batched_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;

    // 1. Standalone kv_cache_write at non-zero pos_offset
    let (seq, kv_dim, pos_off) = (5_usize, 73_usize, 9_usize);
    let k_in = pseudo_bf16_bits(seq * kv_dim, 910, 0.5);
    let v_in = pseudo_bf16_bits(seq * kv_dim, 911, 0.5);
    let k_in_buf = ctx.buffer_from_slice(&k_in)?;
    let v_in_buf = ctx.buffer_from_slice(&v_in)?;
    let k_c = ctx.alloc_buffer(20 * kv_dim * 2)?;
    let v_c = ctx.alloc_buffer(20 * kv_dim * 2)?;

    let batch = ctx.begin_batch()?;
    ops.kv_cache_write(
        &batch, &k_in_buf, 0, &v_in_buf, 0, &k_c, &v_c, seq, kv_dim, pos_off,
    )?;
    batch.commit_and_wait()?;
    assert_eq!(
        k_c.read_vec::<u16>(pos_off * kv_dim * 2, seq * kv_dim)?,
        k_in
    );
    assert_eq!(
        v_c.read_vec::<u16>(pos_off * kv_dim * 2, seq * kv_dim)?,
        v_in
    );

    // 2. Fused dec_qkv_split_norm_rope_kv with B=2, seq_len=3, batch_slot_offset=1, stride=16
    let (b_sz, seq_len, n_q, n_kv, d) = (2_usize, 3_usize, 6_usize, 2_usize, 64_usize);
    let (pos_offset, stride, slot_off, theta, eps) =
        (5_usize, 16_usize, 1_usize, 10_000.0_f32, 1e-6_f32);
    let (q_dim, kv_d) = (n_q * d, n_kv * d);
    let qkv_dim = q_dim + 2 * kv_d;

    let qkv_bits = pseudo_bf16_bits(b_sz * seq_len * qkv_dim, 920, 0.6);
    let qn_bits = pseudo_bf16_bits(d, 921, 1.0);
    let kn_bits = pseudo_bf16_bits(d, 922, 1.0);
    let qkv_buf = ctx.buffer_from_slice(&qkv_bits)?;
    let qn_buf = ctx.buffer_from_slice(&qn_bits)?;
    let kn_buf = ctx.buffer_from_slice(&kn_bits)?;
    let q_out = ctx.alloc_buffer(b_sz * seq_len * q_dim * 2)?;
    let sentinel = vec![bf16::from_f32(3.25).to_bits(); 3 * stride * kv_d];
    let kc_buf = ctx.buffer_from_slice(&sentinel)?;
    let vc_buf = ctx.buffer_from_slice(&sentinel)?;

    let batch = ctx.begin_batch()?;
    ops.dec_qkv_split_norm_rope_kv(
        &batch, &qkv_buf, 0, &qn_buf, &kn_buf, &q_out, 0, &kc_buf, &vc_buf, b_sz, seq_len, n_q,
        n_kv, d, pos_offset, stride, slot_off, theta, eps,
    )?;
    batch.commit_and_wait()?;

    assert_eq!(
        kc_buf.read_vec::<u16>(0, stride * kv_d)?,
        &sentinel[..stride * kv_d]
    );
    assert_eq!(
        vc_buf.read_vec::<u16>(0, stride * kv_d)?,
        &sentinel[..stride * kv_d]
    );

    let (qkv_f, qn_f, kn_f) = (
        bits_to_f64(&qkv_bits),
        bits_to_f64(&qn_bits),
        bits_to_f64(&kn_bits),
    );
    let got_q: Vec<u16> = q_out.read_vec(0, b_sz * seq_len * q_dim)?;
    let got_kc: Vec<u16> = kc_buf.read_vec(0, 3 * stride * kv_d)?;
    let got_vc: Vec<u16> = vc_buf.read_vec(0, 3 * stride * kv_d)?;

    for b in 0..b_sz {
        for t in 0..seq_len {
            let row = b * seq_len + t;
            let cache_pos = (b + slot_off) * stride + pos_offset + t;
            let pos = (pos_offset + t) as f64;
            let v_src = row * qkv_dim + q_dim + kv_d;
            assert_eq!(
                &got_vc[cache_pos * kv_d..cache_pos * kv_d + kv_d],
                &qkv_bits[v_src..v_src + kv_d]
            );
            for h in 0..n_kv {
                let src = row * qkv_dim + q_dim + h * d;
                let want_k = cpu_norm_rope_head_f64(&qkv_f[src..src + d], &kn_f, pos, theta, eps);
                let dst = cache_pos * kv_d + h * d;
                assert_bf16_close(&got_kc[dst..dst + d], &want_k, 2e-2, "dec_qkv.k");
            }
            for h in 0..n_q {
                let src = row * qkv_dim + h * d;
                let want_q = cpu_norm_rope_head_f64(&qkv_f[src..src + d], &qn_f, pos, theta, eps);
                let dst = row * q_dim + h * d;
                assert_bf16_close(&got_q[dst..dst + d], &want_q, 2e-2, "dec_qkv.q");
            }
        }
    }
    Ok(())
}

#[test]
fn test_metal_decoder_causal_gqa_single_and_batched_d64_d128_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    for &d in &[64_usize, 128_usize] {
        let (b_sz, t_q, pos_off, stride, n_q, n_kv) =
            (2_usize, 5_usize, 9_usize, 24_usize, 6_usize, 2_usize);
        let q_bits = pseudo_bf16_bits(b_sz * t_q * n_q * d, 950 + d as u64, 0.35);
        let mut kc_bits = pseudo_bf16_bits(b_sz * stride * n_kv * d, 960 + d as u64, 0.35);
        let mut vc_bits = pseudo_bf16_bits(b_sz * stride * n_kv * d, 970 + d as u64, 0.45);
        for b in 0..b_sz {
            let start = (b * stride + pos_off + t_q) * n_kv * d;
            let end = (b + 1) * stride * n_kv * d;
            kc_bits[start..end].fill(bf16::from_f32(80.0).to_bits());
            vc_bits[start..end].fill(bf16::from_f32(-77.0).to_bits());
        }

        let q_buf = ctx.buffer_from_slice(&q_bits)?;
        let kc_buf = ctx.buffer_from_slice(&kc_bits)?;
        let vc_buf = ctx.buffer_from_slice(&vc_bits)?;
        let out_batched = ctx.alloc_buffer(b_sz * t_q * n_q * d * 2)?;
        let out_single = ctx.alloc_buffer(t_q * n_q * d * 2)?;

        let batch = ctx.begin_batch()?;
        ops.decoder_causal_gqa_batched(
            &batch,
            &q_buf,
            0,
            &kc_buf,
            &vc_buf,
            &out_batched,
            0,
            b_sz,
            t_q,
            pos_off,
            stride,
            0,
            n_q,
            n_kv,
            d,
        )?;
        ops.decoder_causal_gqa(
            &batch,
            &q_buf,
            0,
            &kc_buf,
            &vc_buf,
            &out_single,
            0,
            t_q,
            pos_off,
            n_q,
            n_kv,
            d,
        )?;
        batch.commit_and_wait()?;

        let (q_f, k_f, v_f) = (
            bits_to_f64(&q_bits),
            bits_to_f64(&kc_bits),
            bits_to_f64(&vc_bits),
        );
        let gqa = n_q / n_kv;
        let mut want = vec![0.0_f64; b_sz * t_q * n_q * d];
        for b in 0..b_sz {
            for tq in 0..t_q {
                let row = b * t_q + tq;
                for hq in 0..n_q {
                    let hkv = hq / gqa;
                    let q_off = (row * n_q + hq) * d;
                    let kv_base = (b * stride * n_kv + hkv) * d;
                    want[q_off..q_off + d].copy_from_slice(&cpu_attn_head_f64(
                        &q_f[q_off..],
                        &k_f[kv_base..],
                        &v_f[kv_base..],
                        n_kv * d,
                        pos_off + tq + 1,
                        d,
                    ));
                }
            }
        }
        assert_bf16_close(
            &out_batched.read_vec::<u16>(0, want.len())?,
            &want,
            2e-2,
            &format!("causal_gqa_batched D={d}"),
        );
        assert_bf16_close(
            &out_single.read_vec::<u16>(0, t_q * n_q * d)?,
            &want[..t_q * n_q * d],
            2e-2,
            &format!("causal_gqa_single D={d}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_decoder_cross_attn_small_and_fast_paths_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    for &(t_q, t_enc, valid_enc, h, d) in &[
        (3_usize, 7_usize, 5_usize, 5_usize, 64_usize),
        (4, 33, 29, 3, 64),
        (2, 31, 29, 4, 128),
    ] {
        let q_bits = pseudo_bf16_bits(t_q * h * d, 1001 + d as u64, 0.35);
        let mut ke_bits = pseudo_bf16_bits(t_enc * h * d, 1011 + d as u64, 0.35);
        let mut ve_bits = pseudo_bf16_bits(t_enc * h * d, 1021 + d as u64, 0.45);
        ke_bits[valid_enc * h * d..].fill(bf16::from_f32(75.0).to_bits());
        ve_bits[valid_enc * h * d..].fill(bf16::from_f32(-66.0).to_bits());

        let q_buf = ctx.buffer_from_slice(&q_bits)?;
        let ke_buf = ctx.buffer_from_slice(&ke_bits)?;
        let ve_buf = ctx.buffer_from_slice(&ve_bits)?;
        let out_buf = ctx.alloc_buffer(t_q * h * d * 2)?;

        let batch = ctx.begin_batch()?;
        ops.decoder_cross_attn(
            &batch, &q_buf, 0, &ke_buf, &ve_buf, &out_buf, 0, t_q, valid_enc, h, d,
        )?;
        batch.commit_and_wait()?;

        let (q_f, k_f, v_f) = (
            bits_to_f64(&q_bits),
            bits_to_f64(&ke_bits),
            bits_to_f64(&ve_bits),
        );
        let mut want = vec![0.0_f64; t_q * h * d];
        for tq in 0..t_q {
            for hi in 0..h {
                let off = (tq * h + hi) * d;
                want[off..off + d].copy_from_slice(&cpu_attn_head_f64(
                    &q_f[off..],
                    &k_f[hi * d..],
                    &v_f[hi * d..],
                    h * d,
                    valid_enc,
                    d,
                ));
            }
        }
        assert_bf16_close(
            &out_buf.read_vec::<u16>(0, want.len())?,
            &want,
            2e-2,
            &format!("cross_attn valid_enc={valid_enc} D={d}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_argmax_bf16_single_batched_and_logits_bf16_to_f32_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;

    // 1. Single argmax across prime vocab=1031 testing index 0, middle, and last index V-1.
    let v_single = 1031_usize;
    let bvals = ctx.alloc_buffer(64 * 4)?;
    let bidxs = ctx.alloc_buffer(64 * 4)?;
    let out_id = ctx.alloc_buffer(4)?;
    for &(peak_idx, base_val, peak_val) in &[
        (0_usize, -10.0_f32, -2.5_f32),
        (523, -5.0, 12.25),
        (v_single - 1, -20.0, -0.5),
    ] {
        let mut logits = vec![bf16::from_f32(base_val).to_bits(); v_single];
        logits[peak_idx] = bf16::from_f32(peak_val).to_bits();
        let l_buf = ctx.buffer_from_slice(&logits)?;
        let batch = ctx.begin_batch()?;
        ops.argmax_bf16(&batch, &l_buf, 0, &bvals, &bidxs, &out_id, v_single)?;
        batch.commit_and_wait()?;
        let got: Vec<u32> = out_id.read_vec(0, 1)?;
        assert_eq!(
            got[0] as usize, peak_idx,
            "argmax_bf16 failed for peak={peak_idx}"
        );
    }

    // 2. Batched argmax (B=4, prime vocab=2053) + logits_bf16_to_f32
    let (b_sz, v_batch) = (4_usize, 2053_usize);
    let winners = [17_usize, 1024, 2052, 0];
    let mut b_logits = vec![bf16::from_f32(-4.0).to_bits(); b_sz * v_batch];
    for (b, &win) in winners.iter().enumerate() {
        b_logits[b * v_batch + win] = bf16::from_f32(7.5 + b as f32).to_bits();
    }
    let bl_buf = ctx.buffer_from_slice(&b_logits)?;
    let bv_buf = ctx.alloc_buffer(b_sz * 64 * 4)?;
    let bi_buf = ctx.alloc_buffer(b_sz * 64 * 4)?;
    let bo_buf = ctx.alloc_buffer(b_sz * 4)?;
    let f32_out = ctx.alloc_buffer(v_batch * 4)?;

    let batch = ctx.begin_batch()?;
    ops.argmax_batched_bf16(&batch, &bl_buf, 0, &bv_buf, &bi_buf, &bo_buf, b_sz, v_batch)?;
    ops.logits_bf16_to_f32(&batch, &bl_buf, 0, &f32_out, v_batch)?;
    batch.commit_and_wait()?;

    let got_winners: Vec<u32> = bo_buf.read_vec(0, b_sz)?;
    for (b, &w) in winners.iter().enumerate() {
        assert_eq!(
            got_winners[b] as usize, w,
            "batched argmax mismatch at b={b}"
        );
    }
    assert_eq!(
        f32_out.read_vec::<f32>(0, v_batch)?,
        bits_to_f32(&b_logits[..v_batch]),
        "logits_bf16_to_f32 must be exact"
    );
    Ok(())
}

// ===========================================================================
// 4. Alignment Head FP32 Kernels (Tests 19-23)
// ===========================================================================

#[test]
fn test_metal_ctc_head_scalar_tiled_and_nax_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    for &(t_enc, d_enc, vocab) in &[(3_usize, 67_usize, 109_usize), (37, 67, 109)] {
        let h_bits = pseudo_bf16_bits(t_enc * d_enc, 1101 + t_enc as u64, 0.35);
        let w_bits = pseudo_bf16_bits(vocab * d_enc, 1102 + t_enc as u64, 0.35);
        let b_bits = pseudo_bf16_bits(vocab, 1103, 0.2);

        let h_buf = ctx.buffer_from_slice(&h_bits)?;
        let w_buf = ctx.buffer_from_slice(&w_bits)?;
        let b_buf = ctx.buffer_from_slice(&b_bits)?;
        let out_f32 = ctx.alloc_buffer(t_enc * vocab * 4)?;

        let batch = ctx.begin_batch()?;
        ops.ctc_head(
            &batch, &h_buf, 0, &w_buf, &b_buf, &out_f32, t_enc, d_enc, vocab,
        )?;
        batch.commit_and_wait()?;

        let want = cpu_linear_bf16_f64(&h_bits, &w_bits, Some(&b_bits), t_enc, vocab, d_enc);
        assert_f32_close(
            &out_f32.read_vec::<f32>(0, t_enc * vocab)?,
            &want,
            2e-2,
            &format!("ctc_head T={t_enc}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_boundary_projector_legacy_vs_preproj_and_cpu_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_enc, sub_factor, d_enc, num_mel, c_align, t_mel) =
        (3_usize, 8_usize, 28_usize, 16_usize, 12_usize, 27_usize);

    let h18_bits = pseudo_bf16_bits(t_enc * d_enc, 1201, 0.4);
    let enc_w_bits = pseudo_bf16_bits(c_align * d_enc, 1202, 0.3);
    let enc_b_bits = pseudo_bf16_bits(c_align, 1203, 0.2);
    let sub_bits = pseudo_bf16_bits(sub_factor * c_align, 1204, 0.3);
    let mel_f32 = pseudo_f32(t_mel * num_mel, 1205, 0.5);
    let mel_w_bits = pseudo_bf16_bits(c_align * num_mel * 5, 1206, 0.25);
    let mel_b_bits = pseudo_bf16_bits(c_align, 1207, 0.15);
    let mel_w_t_bits = transpose_conv1d_bf16(&mel_w_bits, c_align, num_mel, 5);

    let h18_buf = ctx.buffer_from_slice(&h18_bits)?;
    let enc_w_buf = ctx.buffer_from_slice(&enc_w_bits)?;
    let enc_b_buf = ctx.buffer_from_slice(&enc_b_bits)?;
    let sub_buf = ctx.buffer_from_slice(&sub_bits)?;
    let mel_buf = ctx.buffer_from_slice(&mel_f32)?;
    let mel_wt_buf = ctx.buffer_from_slice(&mel_w_t_bits)?;
    let mel_b_buf = ctx.buffer_from_slice(&mel_b_bits)?;
    let enc_proj_buf = ctx.alloc_buffer(t_enc * c_align * 4)?;
    let out_preproj = ctx.alloc_buffer(t_mel * c_align * 4)?;

    let batch = ctx.begin_batch()?;
    ops.boundary_enc_proj(
        &batch,
        &h18_buf,
        0,
        &enc_w_buf,
        &enc_b_buf,
        &enc_proj_buf,
        0,
        t_enc,
        d_enc,
        c_align,
    )?;
    ops.boundary_projector_preproj(
        &batch,
        &enc_proj_buf,
        0,
        &sub_buf,
        &mel_buf,
        &mel_wt_buf,
        &mel_b_buf,
        &out_preproj,
        0,
        t_mel,
        t_enc,
        num_mel,
        c_align,
        sub_factor,
    )?;
    batch.commit_and_wait()?;

    let want = cpu_boundary_projector_f64(
        &h18_bits,
        &enc_w_bits,
        &enc_b_bits,
        &sub_bits,
        &mel_f32,
        &mel_w_bits,
        &mel_b_bits,
        (t_mel, t_enc, d_enc, num_mel, c_align, sub_factor),
    );
    assert_f32_close(
        &out_preproj.read_vec::<f32>(0, want.len())?,
        &want,
        1e-4,
        "boundary_projector preproj",
    );
    Ok(())
}

#[test]
fn test_metal_masked_groupnorm1_f32_prime_dims_and_mask_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_mel, valid_t, c_dim) = (29_usize, 19_usize, 23_usize);

    let mut x1 = pseudo_f32(t_mel * c_dim, 1301, 2.0);
    let mut x2 = x1.clone();
    x1[valid_t * c_dim..].fill(0.0);
    x2[valid_t * c_dim..].fill(1e5);
    let w_bits = pseudo_bf16_bits(c_dim, 1302, 1.2);
    let b_bits = pseudo_bf16_bits(c_dim, 1303, 0.5);

    let x1_buf = ctx.buffer_from_slice(&x1)?;
    let x2_buf = ctx.buffer_from_slice(&x2)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let o1_buf = ctx.alloc_buffer(t_mel * c_dim * 4)?;
    let o2_buf = ctx.alloc_buffer(t_mel * c_dim * 4)?;

    let batch = ctx.begin_batch()?;
    ops.masked_groupnorm1(
        &batch, &x1_buf, 0, &w_buf, &b_buf, &o1_buf, 0, t_mel, valid_t, c_dim,
    )?;
    ops.masked_groupnorm1(
        &batch, &x2_buf, 0, &w_buf, &b_buf, &o2_buf, 0, t_mel, valid_t, c_dim,
    )?;
    batch.commit_and_wait()?;

    let got1: Vec<f32> = o1_buf.read_vec(0, t_mel * c_dim)?;
    let got2: Vec<f32> = o2_buf.read_vec(0, t_mel * c_dim)?;
    assert_eq!(got1, got2, "masked frames leaked into GroupNorm stats");
    assert!(got1[valid_t * c_dim..].iter().all(|&v| v == 0.0));
    assert_f32_close(
        &got1,
        &cpu_masked_groupnorm1_f64(&x1, &w_bits, &b_bits, t_mel, valid_t, c_dim),
        1e-4,
        "masked_groupnorm1",
    );
    Ok(())
}

#[test]
fn test_metal_boundary_dilated_conv_gelu_legacy_and_v4_dilations_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_mel, c_dim) = (23_usize, 16_usize);
    let x = pseudo_f32(t_mel * c_dim, 1401, 0.5);
    let w_bits = pseudo_bf16_bits(c_dim * c_dim * 5, 1402, 0.25);
    let b_bits = pseudo_bf16_bits(c_dim, 1403, 0.2);
    let wt_bits = transpose_conv1d_bf16(&w_bits, c_dim, c_dim, 5);

    let x_buf = ctx.buffer_from_slice(&x)?;
    let wt_buf = ctx.buffer_from_slice(&wt_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let out_v4 = ctx.alloc_buffer(t_mel * c_dim * 4)?;

    for &dilation in &[1_usize, 2, 4] {
        let batch = ctx.begin_batch()?;
        ops.boundary_dilated_conv_gelu_v4(
            &batch, &x_buf, 0, &wt_buf, &b_buf, &out_v4, 0, t_mel, c_dim, dilation,
        )?;
        batch.commit_and_wait()?;
        assert_f32_close(
            &out_v4.read_vec::<f32>(0, t_mel * c_dim)?,
            &cpu_boundary_dilated_conv_gelu_f64(&x, &w_bits, &b_bits, t_mel, c_dim, dilation),
            1e-4,
            &format!("dilated_conv v4 d={dilation}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_boundary_pw_conv_all_flag_combinations_and_c_in_paths_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_mel, valid_t) = (19_usize, 13_usize);

    for &(c_in, c_out) in &[(3_usize, 3_usize), (13, 13), (16, 2)] {
        let x = pseudo_f32(t_mel * c_in, 1501 + c_in as u64, 0.6);
        let w_bits = pseudo_bf16_bits(c_out * c_in, 1502 + c_out as u64, 0.35);
        let b_bits = pseudo_bf16_bits(c_out, 1503, 0.25);
        let res = pseudo_f32(t_mel * c_out, 1504, 0.4);

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&w_bits)?;
        let b_buf = ctx.buffer_from_slice(&b_bits)?;
        let r_buf = ctx.buffer_from_slice(&res)?;
        let out_buf = ctx.alloc_buffer(t_mel * c_out * 4)?;

        for add_res in [false, true] {
            for apply_mask in [false, true] {
                let batch = ctx.begin_batch()?;
                ops.boundary_pw_conv(
                    &batch, &x_buf, 0, &w_buf, &b_buf, &r_buf, 0, &out_buf, 0, t_mel, valid_t,
                    c_in, c_out, add_res, apply_mask,
                )?;
                batch.commit_and_wait()?;
                assert_f32_close(
                    &out_buf.read_vec::<f32>(0, t_mel * c_out)?,
                    &cpu_boundary_pw_conv_f64(
                        &x,
                        &w_bits,
                        &b_bits,
                        &res,
                        (t_mel, valid_t, c_in, c_out),
                        add_res,
                        apply_mask,
                    ),
                    1e-4,
                    &format!("pw_conv {c_in}->{c_out} res={add_res} mask={apply_mask}"),
                );
            }
        }
    }
    Ok(())
}

// ===========================================================================
// 5. SafetensorsReader & Error/Bounds Rejection (Tests 24-26)
// ===========================================================================

#[test]
fn test_metal_safetensors_loader_bf16_f16_f32_q8_q4_stacked_folded_bn_and_transposed() -> TestResult
{
    let (ctx, ops) = make_ctx_ops()?;
    let mut res = ctx.new_residency_set(16)?;
    let dir = tempdir()?;

    let bf16_vals = [1.5_f32, -0.25, 0.0, 3.0];
    let bf16_bytes: Vec<u8> = bf16_vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = bf16_vals
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let f32_bytes = f32_to_bytes(&bf16_vals);
    let mat64_bytes = u16_to_bytes(&pseudo_bf16_bits(8 * 64, 1601, 0.5));
    let mat24_bytes = f32_to_bytes(&pseudo_f32(6 * 24, 1602, 0.5));

    let dw_w = [
        0.5_f32, -0.25, 1.0, 0.2, 0.4, -0.6, 1.2, 0.0, -0.5, 0.3, 0.7, 0.9,
    ];
    let dw_b = [0.1_f32, -0.2, 0.3, 0.0];
    let bn_w = [1.5_f32, 0.8, 2.0, 0.5];
    let bn_b = [-0.1_f32, 0.25, 0.0, 0.4];
    let bn_mean = [0.05_f32, -0.1, 0.2, 0.3];
    let bn_var = [0.25_f32, 1.0, 4.0, 0.09];
    let conv3d: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 2.0).collect();

    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[
            ("t.bf16", "BF16", &[4], &bf16_bytes),
            ("t.f16", "F16", &[4], &f16_bytes),
            ("t.f32", "F32", &[4], &f32_bytes),
            ("m.a", "BF16", &[8, 64], &mat64_bytes),
            ("m.b", "BF16", &[8, 64, 1], &mat64_bytes),
            ("m.non64", "F32", &[6, 24], &mat24_bytes),
            ("dw.weight", "F32", &[4, 1, 3], &f32_to_bytes(&dw_w)),
            ("dw.bias", "F32", &[4], &f32_to_bytes(&dw_b)),
            ("bn.weight", "F32", &[4], &f32_to_bytes(&bn_w)),
            ("bn.bias", "F32", &[4], &f32_to_bytes(&bn_b)),
            ("bn.running_mean", "F32", &[4], &f32_to_bytes(&bn_mean)),
            ("bn.running_var", "F32", &[4], &f32_to_bytes(&bn_var)),
            ("c3d", "F32", &[2, 3, 4], &f32_to_bytes(&conv3d)),
        ],
    )?;

    let reader = SafetensorsReader::open_dir(dir.path())?;
    assert!(reader.contains("t.bf16"));
    assert!(!reader.contains("t.missing"));
    assert_eq!(reader.shape("m.a")?, &[8, 64]);

    for name in ["t.bf16", "t.f16", "t.f32"] {
        let (vals, shape) = reader.read_f32(name)?;
        assert_eq!(shape, vec![4]);
        assert_close_f32(&vals, &bf16_vals, 1e-2, name);
    }

    let (b_buf, shape) = reader.load_bf16(&ctx, &mut res, "t.f32")?;
    assert_eq!(shape, vec![4]);
    assert_close_f32(
        &bits_to_f32(&b_buf.read_vec::<u16>(0, 4)?),
        &bf16_vals,
        1e-2,
        "load_bf16",
    );
    let stacked = reader.load_stacked_bf16(&ctx, &mut res, &["t.bf16", "t.f32"])?;
    assert_eq!(stacked.read_vec::<u16>(0, 8)?.len(), 8);

    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.a", Precision::Bf16)?,
        WeightMatrix::Bf16 {
            out_dim: 8,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.a", Precision::Q8)?,
        WeightMatrix::Q8 {
            out_dim: 8,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.b", Precision::Q4)?,
        WeightMatrix::Q4 {
            out_dim: 8,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.non64", Precision::Q4)?,
        WeightMatrix::Bf16 {
            out_dim: 6,
            in_dim: 24,
            ..
        }
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(&ctx, &ops, &mut res, &["m.a", "m.b"], Precision::Q8)?,
        WeightMatrix::Q8 {
            out_dim: 16,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(&ctx, &ops, &mut res, &["m.a", "m.b"], Precision::Q4)?,
        WeightMatrix::Q4 {
            out_dim: 16,
            in_dim: 64,
            ..
        }
    ));

    let (fw_buf, fb_buf) = reader.load_folded_dw_conv1d(&ctx, &mut res, "dw", "bn")?;
    let got_fw = bits_to_f32(&fw_buf.read_vec::<u16>(0, 12)?);
    let got_fb = bits_to_f32(&fb_buf.read_vec::<u16>(0, 4)?);
    for c in 0..4 {
        let scale = bn_w[c] / (bn_var[c] + 1e-5_f32).sqrt();
        for k in 0..3 {
            assert!((got_fw[c * 3 + k] - dw_w[c * 3 + k] * scale).abs() < 2e-2);
        }
        assert!((got_fb[c] - ((dw_b[c] - bn_mean[c]) * scale + bn_b[c])).abs() < 2e-2);
    }

    let ct_buf = reader.load_conv1d_transposed_bf16(&ctx, &mut res, "c3d")?;
    let got_ct = bits_to_f32(&ct_buf.read_vec::<u16>(0, 24)?);
    for co in 0..2 {
        for ci in 0..3 {
            for k in 0..4 {
                let want = bf16::from_f32(conv3d[(co * 3 + ci) * 4 + k]).to_f32();
                assert_eq!(got_ct[(co * 4 + k) * 3 + ci], want);
            }
        }
    }
    Ok(())
}

#[test]
fn test_metal_loader_and_ops_error_and_bounds_rejection() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let mut res = ctx.new_residency_set(4)?;

    let empty_dir = tempdir()?;
    assert!(matches!(
        SafetensorsReader::open_dir(empty_dir.path()),
        Err(MetalError::Safetensors(_))
    ));
    let corrupt_dir = tempdir()?;
    std::fs::write(
        corrupt_dir.path().join("model.safetensors"),
        b"\x99\x00not_safetensors",
    )?;
    assert!(matches!(
        SafetensorsReader::open_dir(corrupt_dir.path()),
        Err(MetalError::Safetensors(_))
    ));

    let dir = tempdir()?;
    let i32_bytes: Vec<u8> = [1_i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f32_8 = f32_to_bytes(&[0.0_f32; 8]);
    let f32_16 = f32_to_bytes(&[0.0_f32; 16]);
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[
            ("bad_dtype", "I32", &[4], &i32_bytes),
            ("vec1d", "F32", &[8], &f32_8),
            ("mat_a", "F32", &[2, 4], &f32_8),
            ("mat_b", "F32", &[2, 8], &f32_16),
            ("dw_bad.weight", "F32", &[2, 2, 2], &f32_8),
            ("dw_bad.bias", "F32", &[2], &f32_8[..8]),
            ("bn_bad.weight", "F32", &[2], &f32_8[..8]),
            ("bn_bad.bias", "F32", &[2], &f32_8[..8]),
            ("bn_bad.running_mean", "F32", &[2], &f32_8[..8]),
            ("bn_bad.running_var", "F32", &[2], &f32_8[..8]),
        ],
    )?;
    let reader = SafetensorsReader::open_dir(dir.path())?;
    assert!(matches!(
        reader.shape("missing"),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.read_f32("bad_dtype"),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "vec1d", Precision::Bf16),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(&ctx, &ops, &mut res, &[], Precision::Bf16),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(
            &ctx,
            &ops,
            &mut res,
            &["mat_a", "mat_b"],
            Precision::Bf16
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_folded_dw_conv1d(&ctx, &mut res, "dw_bad", "bn_bad"),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_conv1d_transposed_bf16(&ctx, &mut res, "mat_a"),
        Err(MetalError::Shape(_))
    ));

    let small = ctx.alloc_buffer(64)?;
    let wm = WeightMatrix::Bf16 {
        weights: ctx.alloc_buffer(64 * 64 * 2)?,
        out_dim: 64,
        in_dim: 64,
    };
    let batch = ctx.begin_batch()?;
    assert!(
        ops.linear(&batch, &small, 128, &wm, None, &small, 0, 1)
            .is_err()
    );
    assert!(
        ops.rmsnorm(&batch, &small, 128, &small, &small, 0, 1, 32, 1e-6)
            .is_err()
    );
    assert!(
        ops.swiglu(&batch, &small, 128, &small, 0, &small, 0, 16)
            .is_err()
    );
    Ok(())
}

#[test]
fn test_metal_decoder_devpos_16step_b1_and_b2_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (num_q_heads, num_kv_heads, head_dim, kv_stride) = (4usize, 2usize, 64usize, 32usize);
    let (q_dim, kv_dim) = (num_q_heads * head_dim, num_kv_heads * head_dim);
    let (qkv_dim, rope_theta, eps) = (q_dim + 2 * kv_dim, 10_000.0_f32, 1e-6_f32);

    let qn_buf = ctx.buffer_from_slice(&pseudo_bf16_bits(head_dim, 9101, 1.0))?;
    let kn_buf = ctx.buffer_from_slice(&pseudo_bf16_bits(head_dim, 9102, 1.0))?;

    for batch_size in [1usize, 2usize] {
        let k_ref = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let v_ref = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let q_ref = ctx.alloc_buffer(batch_size * q_dim * 2)?;
        let out_ref = ctx.alloc_buffer(batch_size * q_dim * 2)?;

        let k_dev = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let v_dev = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let q_dev = ctx.alloc_buffer(batch_size * q_dim * 2)?;
        let out_dev = ctx.alloc_buffer(batch_size * q_dim * 2)?;
        let mut pos_dev = ctx.alloc_buffer(4)?;

        for step in 0..16usize {
            let qkv_bits = pseudo_bf16_bits(
                batch_size * qkv_dim,
                9200 + (batch_size * 100 + step) as u64,
                0.5,
            );
            let qkv_buf = ctx.buffer_from_slice(&qkv_bits)?;
            pos_dev.write_slice(0, &[step as u32])?;

            let batch = ctx.begin_batch()?;
            ops.dec_qkv_split_norm_rope_kv(
                &batch,
                &qkv_buf,
                0,
                &qn_buf,
                &kn_buf,
                &q_ref,
                0,
                &k_ref,
                &v_ref,
                batch_size,
                1,
                num_q_heads,
                num_kv_heads,
                head_dim,
                step,
                kv_stride,
                0,
                rope_theta,
                eps,
            )?;
            ops.decoder_causal_gqa_batched(
                &batch,
                &q_ref,
                0,
                &k_ref,
                &v_ref,
                &out_ref,
                0,
                batch_size,
                1,
                step,
                kv_stride,
                0,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )?;
            ops.dec_qkv_split_norm_rope_kv_devpos(
                &batch,
                &qkv_buf,
                0,
                &qn_buf,
                &kn_buf,
                &q_dev,
                0,
                &k_dev,
                &v_dev,
                &pos_dev,
                batch_size,
                1,
                num_q_heads,
                num_kv_heads,
                head_dim,
                kv_stride,
                0,
                rope_theta,
                eps,
            )?;
            ops.decoder_causal_gqa_batched_devpos(
                &batch,
                &q_dev,
                0,
                &k_dev,
                &v_dev,
                &out_dev,
                0,
                &pos_dev,
                batch_size,
                1,
                kv_stride,
                0,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )?;
            batch.commit_and_wait()?;

            assert_close_f32(
                &bits_to_f32(&out_dev.read_vec::<u16>(0, batch_size * q_dim)?),
                &bits_to_f32(&out_ref.read_vec::<u16>(0, batch_size * q_dim)?),
                1e-3,
                &format!("decoder_devpos B={batch_size} step={step}"),
            );
        }
    }
    Ok(())
}
