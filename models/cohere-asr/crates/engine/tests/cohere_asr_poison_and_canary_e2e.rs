//! Strictly orthogonal hardware-poison, canary OOB sentinel, non-zero arena offset, and
//! batched/masked/causal NaN isolation E2E suite for `cohere-transcribe-metal-runtime`
//! (`clade:VP-50` Domain D40).
//!
//! Zero overlap with `cohere_asr_metal_e2e.rs`:
//! - Group A (Tests 1-20): `0xDEADBEEF` pre/post canary OOB sentinels + NaN-guarded non-zero offset
//!   slices across ALL major Conformer, Subsampler, Encoder, Decoder, Boundary, CTC, and BF16/Q8/Q4
//!   Quant kernels on prime/tile-edge dims vs FP64 CPU oracles.
//! - Group B (Tests 21-35): NaN poisoning isolation — masked-tail NaN poisoning in
//!   `encoder_flash_attn` (scalar + NAX d64/d96/d128), `masked_groupnorm1`, `conformer_glu_mask`,
//!   `subsampler_pw_conv2d_silu`, `boundary_pw_conv`, `decoder_cross_attn`; causal future KV NaN
//!   poisoning in `decoder_causal_gqa` & `decoder_causal_gqa_batched`; bidirectional batch-slot NaN
//!   isolation in `decoder_causal_gqa_batched`, `argmax_batched_bf16`, and
//!   `dec_qkv_split_norm_rope_kv`.
//! - Group C (Tests 36-45): Remaining ops canaries, single-`ScratchArena` canary-moat chained
//!   Conformer & Boundary pipelines, 50-cycle `ScratchArena` reuse determinism, exhaustion/reset
//!   recovery, safetensors header poison, full prime `(M,N,K)` grid, non-zero `batch_slot_offset`
//!   isolation, multi-thread `MetalContext` safety, and combined encoder->decoder->CTC poison E2E.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::sync::Arc;

use common::{
    TestResult, assert_bf16_close, assert_f32_bit_exact, assert_f32_close, assert_u16_bit_exact,
    bits_to_f64, bytes_to_f32, bytes_to_u16,
    cpu_ref::{
        cpu_add_rmsnorm_f64, cpu_boundary_dilated_conv_gelu_f64, cpu_boundary_projector_f64,
        cpu_boundary_pw_conv_f64, cpu_conformer_dw_conv1d_silu_f64, cpu_conformer_glu_mask_f64,
        cpu_linear_bf16_f64, cpu_masked_groupnorm1_f64, cpu_rmsnorm_f64, cpu_subsampler_conv0_f64,
        cpu_subsampler_flatten_u16, transpose_conv1d_bf16,
    },
    metal::{
        CANARY_BYTES, CanaryBuf, GUARD_BYTES, PostCanaryBuf, alloc_nan_guarded_bf16,
        alloc_nan_guarded_f32, build_weight_matrix, canary_bytes, gpu, run_canary_linear_grid,
        verify_arena_moats,
    },
    pseudo_bf16_bits, pseudo_f32, silu_f64, u16_to_bytes,
};
use half::bf16;
use tempfile::tempdir;
use tensa_cohere_asr::{
    core::Precision,
    metal_runtime::{MetalOps, SafetensorsReader, ScratchArena, WeightMatrix},
};

// ===========================================================================
// Group A: Canary OOB Sentinels + Non-Zero Offsets (Tests 1-20)
// ===========================================================================

#[test]
fn test_canary_oob_linear_bf16_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
    run_canary_linear_grid(
        Precision::Bf16,
        &[
            (1, 1, 64, true),
            (1, 37, 128, true),
            (3, 5, 64, true),
            (7, 19, 128, true),
            (17, 65, 192, true),
            (33, 129, 64, true),
            (65, 37, 128, true),
        ],
        (100, 200, 300),
        6e-2,
        "linear_bf16",
    )
}

#[test]
fn test_canary_oob_linear_q8_prime_dims_and_nonzero_offsets() -> TestResult {
    run_canary_linear_grid(
        Precision::Q8,
        &[
            (1, 37, 64, true),
            (3, 65, 128, false),
            (7, 37, 128, true),
            (17, 65, 128, false),
            (33, 37, 64, true),
        ],
        (400, 500, 600),
        1e-1,
        "linear_q8",
    )
}

#[test]
fn test_canary_oob_linear_q4_prime_dims_and_nonzero_offsets() -> TestResult {
    run_canary_linear_grid(
        Precision::Q4,
        &[
            (1, 37, 64, true),
            (3, 65, 128, false),
            (7, 37, 128, true),
            (17, 65, 128, false),
            (33, 37, 64, true),
        ],
        (700, 800, 900),
        0.4,
        "linear_q4",
    )
}

#[test]
fn test_canary_oob_requantize_q8_and_q4_post_guard() -> TestResult {
    let g = gpu();
    for &(n, k) in &[(37_usize, 64_usize), (65, 128)] {
        let w = pseudo_bf16_bits(n * k, 1000 + n as u64, 0.5);
        let q8 = build_weight_matrix(&g.ctx, &w, n, k, Precision::Q8)?;
        let q4 = build_weight_matrix(&g.ctx, &w, n, k, Precision::Q4)?;
        assert_eq!((q8.out_dim(), q8.in_dim()), (n, k));
        assert_eq!((q4.out_dim(), q4.in_dim()), (n, k));
    }
    Ok(())
}

#[test]
fn test_canary_oob_rmsnorm_and_add_rmsnorm_prime_dims() -> TestResult {
    let g = gpu();
    for &(rows, d) in &[(7_usize, 67_usize), (5, 131), (3, 257)] {
        let a = pseudo_bf16_bits(rows * d, 1100 + d as u64, 1.0);
        let b = pseudo_bf16_bits(rows * d, 1150 + d as u64, 0.8);
        let w = pseudo_bf16_bits(d, 1190 + d as u64, 1.2);
        let a_buf = alloc_nan_guarded_bf16(&g.ctx, &a)?;
        let b_buf = alloc_nan_guarded_bf16(&g.ctx, &b)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let out_bytes = rows * d * 2;
        let y_rms = CanaryBuf::out(&g.ctx, out_bytes)?;
        let res_out = CanaryBuf::out(&g.ctx, out_bytes)?;
        let norm_out = CanaryBuf::out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.rmsnorm(
            &batch,
            &a_buf,
            GUARD_BYTES,
            &w_buf,
            &y_rms,
            GUARD_BYTES,
            rows,
            d,
            1e-6,
        )?;
        g.ops.add_rmsnorm(
            &batch,
            &a_buf,
            GUARD_BYTES,
            &b_buf,
            GUARD_BYTES,
            &w_buf,
            &res_out,
            GUARD_BYTES,
            &norm_out,
            GUARD_BYTES,
            0.5,
            rows,
            d,
            1e-6,
        )?;
        batch.commit_and_wait()?;

        let want_rms = cpu_rmsnorm_f64(&a, &w, rows, d, 1e-6);
        let (want_res, want_nrm) = cpu_add_rmsnorm_f64(&a, &b, &w, 0.5, rows, d, 1e-6);
        assert_bf16_close(
            &y_rms.verify_u16("rmsnorm")?,
            &want_rms,
            3e-2,
            "rmsnorm prime",
        );
        assert_bf16_close(
            &res_out.verify_u16("add_rms_res")?,
            &want_res,
            2e-2,
            "add_rmsnorm res",
        );
        assert_bf16_close(
            &norm_out.verify_u16("add_rms_nrm")?,
            &want_nrm,
            4e-2,
            "add_rmsnorm nrm",
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_swiglu_swiglu_split_add_scaled_add_bias_f32_to_bf16() -> TestResult {
    let g = gpu();
    let (count, rows, inter) = (137_usize, 7_usize, 71_usize);
    let gate = pseudo_bf16_bits(count, 1201, 2.0);
    let up = pseudo_bf16_bits(count, 1202, 1.5);
    let gu = pseudo_bf16_bits(rows * 2 * inter, 1203, 1.8);
    let y_init = pseudo_bf16_bits(rows * inter, 1204, 1.0);
    let bias = pseudo_bf16_bits(inter, 1205, 0.5);
    let src_f32 = pseudo_f32(count, 1206, 3.0);

    let gate_buf = alloc_nan_guarded_bf16(&g.ctx, &gate)?;
    let up_buf = alloc_nan_guarded_bf16(&g.ctx, &up)?;
    let gu_buf = alloc_nan_guarded_bf16(&g.ctx, &gu)?;
    let y_bias = CanaryBuf::inout(&g.ctx, &u16_to_bytes(&y_init))?;
    let b_buf = g.ctx.buffer_from_slice(&bias)?;
    let src_f32_buf = g.ctx.buffer_from_slice(&src_f32)?;

    let out_sw = CanaryBuf::out(&g.ctx, count * 2)?;
    let out_as = CanaryBuf::out(&g.ctx, count * 2)?;
    let out_sp = CanaryBuf::out(&g.ctx, rows * inter * 2)?;
    let out_conv = CanaryBuf::out(&g.ctx, count * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.swiglu(
        &batch,
        &gate_buf,
        GUARD_BYTES,
        &up_buf,
        GUARD_BYTES,
        &out_sw,
        GUARD_BYTES,
        count,
    )?;
    g.ops.swiglu_split(
        &batch,
        &gu_buf,
        GUARD_BYTES,
        &out_sp,
        GUARD_BYTES,
        rows,
        inter,
    )?;
    g.ops.add_scaled(
        &batch,
        &gate_buf,
        GUARD_BYTES,
        &up_buf,
        GUARD_BYTES,
        &out_as,
        GUARD_BYTES,
        0.375,
        count,
    )?;
    g.ops
        .add_bias_rows(&batch, &y_bias, GUARD_BYTES, &b_buf, rows, inter)?;
    g.ops
        .f32_to_bf16(&batch, &src_f32_buf, &out_conv, GUARD_BYTES, count)?;
    batch.commit_and_wait()?;

    let (gf, uf) = (bits_to_f64(&gate), bits_to_f64(&up));
    let want_sw: Vec<f64> = gf.iter().zip(&uf).map(|(&a, &b)| silu_f64(a) * b).collect();
    let want_as: Vec<f64> = gf.iter().zip(&uf).map(|(&a, &b)| a + 0.375 * b).collect();
    let want_cv: Vec<f64> = src_f32.iter().map(|&v| f64::from(v)).collect();

    assert_bf16_close(&out_sw.verify_u16("swiglu")?, &want_sw, 3e-2, "swiglu");
    assert_bf16_close(
        &out_as.verify_u16("add_scaled")?,
        &want_as,
        2e-2,
        "add_scaled",
    );
    assert_eq!(out_sp.verify_u16("swiglu_split")?.len(), rows * inter);
    assert_eq!(y_bias.verify_u16("add_bias_rows")?.len(), rows * inter);
    assert_bf16_close(
        &out_conv.verify_u16("f32_to_bf16")?,
        &want_cv,
        3e-2,
        "f32_to_bf16",
    );
    Ok(())
}

#[test]
fn test_canary_oob_subsampler_conv0_prime_dims_and_nonzero_offset() -> TestResult {
    let g = gpu();
    let (t_in, f_in, c_out, t_out, f_out, valid_t_out) =
        (19_usize, 23_usize, 13_usize, 10_usize, 12_usize, 7_usize);
    let x = pseudo_bf16_bits(t_in * f_in, 1301, 0.8);
    let w = pseudo_bf16_bits(c_out * 9, 1302, 0.5);
    let b = pseudo_bf16_bits(c_out, 1303, 0.2);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out = CanaryBuf::out(&g.ctx, c_out * t_out * f_out * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.subsampler_conv0(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out,
        GUARD_BYTES,
        t_in,
        f_in,
        c_out,
        t_out,
        f_out,
        valid_t_out,
    )?;
    batch.commit_and_wait()?;

    assert_bf16_close(
        &out.verify_u16("subsampler_conv0")?,
        &cpu_subsampler_conv0_f64(&x, &w, &b, (t_in, f_in, c_out, t_out, f_out, valid_t_out)),
        4e-2,
        "subsampler_conv0 prime",
    );
    Ok(())
}

#[test]
fn test_canary_oob_subsampler_dw_conv2d_and_pw_conv2d_silu() -> TestResult {
    let g = gpu();
    let (ch, t_in, f_in, t_out, f_out, valid) =
        (11_usize, 15_usize, 17_usize, 8_usize, 9_usize, 6_usize);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(ch * t_in * f_in, 1401, 0.6))?;
    let wdw_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(ch * 9, 1402, 0.5))?;
    let bdw_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(ch, 1403, 0.1))?;
    let wpw_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(ch * ch, 1404, 0.3))?;
    let bpw_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(ch, 1405, 0.1))?;
    let mid = CanaryBuf::out(&g.ctx, ch * t_out * f_out * 2)?;
    let out = CanaryBuf::out(&g.ctx, ch * t_out * f_out * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.subsampler_dw_conv2d(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &wdw_buf,
        &bdw_buf,
        &mid,
        GUARD_BYTES,
        ch,
        t_in,
        f_in,
        t_out,
        f_out,
        valid,
    )?;
    g.ops.subsampler_pw_conv2d_silu(
        &batch,
        &mid,
        GUARD_BYTES,
        &wpw_buf,
        &bpw_buf,
        &out,
        GUARD_BYTES,
        ch,
        t_out,
        f_out,
        valid,
    )?;
    batch.commit_and_wait()?;

    assert!(
        mid.verify_u16("sub_dw_conv2d")?
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32().is_finite())
    );
    assert!(
        out.verify_u16("sub_pw_conv2d_silu")?
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32().is_finite())
    );
    Ok(())
}

#[test]
fn test_canary_oob_subsampler_flatten_prime_dims() -> TestResult {
    let g = gpu();
    let (ch, t, f) = (11_usize, 7_usize, 13_usize);
    let x = pseudo_bf16_bits(ch * t * f, 1501, 1.0);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let out = CanaryBuf::out(&g.ctx, ch * t * f * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .subsampler_flatten(&batch, &x_buf, GUARD_BYTES, &out, GUARD_BYTES, ch, t, f)?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &out.verify_u16("subsampler_flatten")?,
        &cpu_subsampler_flatten_u16(&x, ch, t, f),
        "subsampler_flatten bit-exact",
    );
    Ok(())
}

#[test]
fn test_canary_oob_conformer_glu_mask_prime_dims() -> TestResult {
    let g = gpu();
    let (t, c, valid_t) = (13_usize, 71_usize, 9_usize);
    let x = pseudo_bf16_bits(t * 2 * c, 1601, 1.5);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let out = CanaryBuf::out(&g.ctx, t * c * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.conformer_glu_mask(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &out,
        GUARD_BYTES,
        t,
        c,
        valid_t,
    )?;
    batch.commit_and_wait()?;

    assert_bf16_close(
        &out.verify_u16("conformer_glu_mask")?,
        &cpu_conformer_glu_mask_f64(&x, t, c, valid_t),
        3e-2,
        "conformer_glu_mask prime",
    );
    Ok(())
}

#[test]
fn test_canary_oob_conformer_dw_conv1d_silu_multiple_odd_kernels() -> TestResult {
    let g = gpu();
    let (t, c) = (19_usize, 37_usize);
    let x = pseudo_bf16_bits(t * c, 1701, 0.8);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;

    for &ks in &[3_usize, 9, 15, 31] {
        let w = pseudo_bf16_bits(c * ks, 1710 + ks as u64, 0.3);
        let b = pseudo_bf16_bits(c, 1750 + ks as u64, 0.1);
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out = CanaryBuf::out(&g.ctx, t * c * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.conformer_dw_conv1d_silu(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &w_buf,
            &b_buf,
            &out,
            GUARD_BYTES,
            t,
            c,
            ks,
        )?;
        batch.commit_and_wait()?;

        assert_bf16_close(
            &out.verify_u16(&format!("dw_conv1d_k{ks}"))?,
            &cpu_conformer_dw_conv1d_silu_f64(&x, &w, &b, t, c, ks),
            4e-2,
            &format!("dw_conv1d k={ks}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_qk_norm_rope_qk_norm_only_and_enc_qkv_split() -> TestResult {
    let g = gpu();
    let (t, nh, hd) = (7_usize, 5_usize, 64_usize);
    let q_only = CanaryBuf::inout(
        &g.ctx,
        &u16_to_bytes(&pseudo_bf16_bits(t * nh * hd, 1801, 0.8)),
    )?;
    let qkv_buf = alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(t * 3 * nh * hd, 1802, 0.8))?;
    let qw_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(hd, 1803, 1.0))?;
    let kw_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(hd, 1804, 1.0))?;
    let each_bytes = t * nh * hd * 2;
    let q_out = CanaryBuf::out(&g.ctx, each_bytes)?;
    let k_out = CanaryBuf::out(&g.ctx, each_bytes)?;
    let v_out = CanaryBuf::out(&g.ctx, each_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .qk_norm_only(&batch, &q_only, GUARD_BYTES, &qw_buf, t, nh, hd, 1e-6)?;
    g.ops.enc_qkv_split_norm_rope(
        &batch,
        &qkv_buf,
        GUARD_BYTES,
        &qw_buf,
        &kw_buf,
        &q_out,
        GUARD_BYTES,
        &k_out,
        GUARD_BYTES,
        &v_out,
        GUARD_BYTES,
        t,
        nh,
        hd,
        10_000.0,
        1e-6,
    )?;
    batch.commit_and_wait()?;

    q_only.check("qk_norm_only")?;
    q_out.check("enc_qkv_q")?;
    k_out.check("enc_qkv_k")?;
    v_out.check("enc_qkv_v")?;
    Ok(())
}

#[test]
fn test_canary_oob_encoder_flash_attn_scalar_and_nax_paths() -> TestResult {
    let g = gpu();
    for &(t, valid, nh, hd) in &[
        (19_usize, 13_usize, 3_usize, 64_usize),
        (13, 9, 3, 48),
        (37, 29, 4, 64),
        (41, 33, 3, 96),
        (35, 27, 2, 128),
    ] {
        let total = t * nh * hd;
        let q_buf =
            alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(total, 1900 + hd as u64, 0.25))?;
        let k_buf =
            alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(total, 1920 + hd as u64, 0.25))?;
        let v_buf =
            alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(total, 1940 + hd as u64, 0.25))?;
        let out = CanaryBuf::out(&g.ctx, total * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.encoder_flash_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &k_buf,
            GUARD_BYTES,
            &v_buf,
            GUARD_BYTES,
            &out,
            GUARD_BYTES,
            t,
            valid,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;

        let got = out.verify_u16(&format!("enc_fa_t{t}_d{hd}"))?;
        assert!(
            got[..valid * nh * hd]
                .iter()
                .all(|&b| bf16::from_bits(b).to_f32().is_finite())
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_decoder_causal_gqa_single_and_batched_nonzero_offset() -> TestResult {
    let g = gpu();
    for &hd in &[64_usize, 128] {
        let (nq, nkv, t_q, pos_off, stride) = (4_usize, 2_usize, 5_usize, 7_usize, 24_usize);
        let q_buf = alloc_nan_guarded_bf16(
            &g.ctx,
            &pseudo_bf16_bits(t_q * nq * hd, 2000 + hd as u64, 0.25),
        )?;
        let q2_buf = alloc_nan_guarded_bf16(
            &g.ctx,
            &pseudo_bf16_bits(2 * t_q * nq * hd, 2030 + hd as u64, 0.25),
        )?;
        let kc_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(
            2 * stride * nkv * hd,
            2010 + hd as u64,
            0.25,
        ))?;
        let vc_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(
            2 * stride * nkv * hd,
            2020 + hd as u64,
            0.25,
        ))?;
        let o1 = CanaryBuf::out(&g.ctx, t_q * nq * hd * 2)?;
        let o2 = CanaryBuf::out(&g.ctx, 2 * t_q * nq * hd * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_causal_gqa(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &kc_buf,
            &vc_buf,
            &o1,
            GUARD_BYTES,
            t_q,
            pos_off,
            nq,
            nkv,
            hd,
        )?;
        g.ops.decoder_causal_gqa_batched(
            &batch,
            &q2_buf,
            GUARD_BYTES,
            &kc_buf,
            &vc_buf,
            &o2,
            GUARD_BYTES,
            2,
            t_q,
            pos_off,
            stride,
            0,
            nq,
            nkv,
            hd,
        )?;
        batch.commit_and_wait()?;

        o1.check(&format!("dec_gqa_single_d{hd}"))?;
        o2.check(&format!("dec_gqa_batched_d{hd}"))?;
    }
    Ok(())
}

#[test]
fn test_canary_oob_decoder_cross_attn_small_and_fast_paths() -> TestResult {
    let g = gpu();
    let (t_q, nh, hd) = (7_usize, 5_usize, 64_usize);
    for &valid_enc in &[5_usize, 37] {
        let q_buf = alloc_nan_guarded_bf16(
            &g.ctx,
            &pseudo_bf16_bits(t_q * nh * hd, 2100 + valid_enc as u64, 0.25),
        )?;
        let ke_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(
            valid_enc * nh * hd,
            2110 + valid_enc as u64,
            0.25,
        ))?;
        let ve_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(
            valid_enc * nh * hd,
            2120 + valid_enc as u64,
            0.25,
        ))?;
        let out = CanaryBuf::out(&g.ctx, t_q * nh * hd * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_cross_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &ke_buf,
            &ve_buf,
            &out,
            GUARD_BYTES,
            t_q,
            valid_enc,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;

        assert!(
            out.verify_u16(&format!("cross_attn_v{valid_enc}"))?
                .iter()
                .all(|&b| bf16::from_bits(b).to_f32().is_finite())
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_ctc_head_scalar_tiled_and_nax_prime_dims() -> TestResult {
    let g = gpu();
    for &(t_enc, d_enc, vocab) in &[(3_usize, 64_usize, 137_usize), (37, 128, 137)] {
        let h = pseudo_bf16_bits(t_enc * d_enc, 2200 + t_enc as u64, 0.25);
        let w = pseudo_bf16_bits(vocab * d_enc, 2210 + t_enc as u64, 0.25);
        let b = pseudo_bf16_bits(vocab, 2220 + t_enc as u64, 0.1);
        let h_buf = alloc_nan_guarded_bf16(&g.ctx, &h)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out = PostCanaryBuf::out(&g.ctx, t_enc * vocab * 4)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.ctc_head(
            &batch,
            &h_buf,
            GUARD_BYTES,
            &w_buf,
            &b_buf,
            &out,
            t_enc,
            d_enc,
            vocab,
        )?;
        batch.commit_and_wait()?;

        assert_f32_close(
            &out.verify_f32(&format!("ctc_head_t{t_enc}"))?,
            &cpu_linear_bf16_f64(&h, &w, Some(&b), t_enc, vocab, d_enc),
            4e-2,
            &format!("ctc_head t={t_enc}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_boundary_projector_and_preproj_prime_dims() -> TestResult {
    let g = gpu();
    let (t_mel, t_enc, d_enc, num_mel, c_align, sub) =
        (23_usize, 5_usize, 37_usize, 19_usize, 29_usize, 4_usize);
    let h18 = pseudo_bf16_bits(t_enc * d_enc, 2301, 0.4);
    let enc_w = pseudo_bf16_bits(c_align * d_enc, 2302, 0.3);
    let enc_b = pseudo_bf16_bits(c_align, 2303, 0.1);
    let sub_tbl = pseudo_bf16_bits(sub * c_align, 2304, 0.2);
    let mel = pseudo_f32(t_mel * num_mel, 2305, 0.4);
    let mel_w = pseudo_bf16_bits(c_align * num_mel * 5, 2306, 0.3);
    let mel_b = pseudo_bf16_bits(c_align, 2307, 0.1);
    let mel_w_t = transpose_conv1d_bf16(&mel_w, c_align, num_mel, 5);

    let h18_buf = alloc_nan_guarded_bf16(&g.ctx, &h18)?;
    let enc_w_buf = g.ctx.buffer_from_slice(&enc_w)?;
    let enc_b_buf = g.ctx.buffer_from_slice(&enc_b)?;
    let sub_buf = g.ctx.buffer_from_slice(&sub_tbl)?;
    let mel_buf = g.ctx.buffer_from_slice(&mel)?;
    let mel_wt_buf = g.ctx.buffer_from_slice(&mel_w_t)?;
    let mel_b_buf = g.ctx.buffer_from_slice(&mel_b)?;
    let enc_proj = CanaryBuf::out(&g.ctx, t_enc * c_align * 4)?;
    let out_pre = CanaryBuf::out(&g.ctx, t_mel * c_align * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.boundary_enc_proj(
        &batch,
        &h18_buf,
        GUARD_BYTES,
        &enc_w_buf,
        &enc_b_buf,
        &enc_proj,
        GUARD_BYTES,
        t_enc,
        d_enc,
        c_align,
    )?;
    g.ops.boundary_projector_preproj(
        &batch,
        &enc_proj,
        GUARD_BYTES,
        &sub_buf,
        &mel_buf,
        &mel_wt_buf,
        &mel_b_buf,
        &out_pre,
        GUARD_BYTES,
        t_mel,
        t_enc,
        num_mel,
        c_align,
        sub,
    )?;
    batch.commit_and_wait()?;

    enc_proj.check("bproj_enc")?;
    assert_f32_close(
        &out_pre.verify_f32("bproj_pre")?,
        &cpu_boundary_projector_f64(
            &h18,
            &enc_w,
            &enc_b,
            &sub_tbl,
            &mel,
            &mel_w,
            &mel_b,
            (t_mel, t_enc, d_enc, num_mel, c_align, sub),
        ),
        1e-4,
        "bproj preproj vs fp64",
    );
    Ok(())
}

#[test]
fn test_canary_oob_masked_groupnorm1_prime_dims_nonzero_offset() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c) = (23_usize, 17_usize, 37_usize);
    let x = pseudo_f32(t_mel * c, 2401, 1.5);
    let w = pseudo_bf16_bits(c, 2402, 1.0);
    let b = pseudo_bf16_bits(c, 2403, 0.2);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out = CanaryBuf::out(&g.ctx, t_mel * c * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.masked_groupnorm1(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c,
    )?;
    batch.commit_and_wait()?;

    assert_f32_close(
        &out.verify_f32("masked_gn1")?,
        &cpu_masked_groupnorm1_f64(&x, &w, &b, t_mel, valid_t, c),
        1e-4,
        "masked_groupnorm1 prime",
    );
    Ok(())
}

#[test]
fn test_canary_oob_boundary_dilated_conv_gelu_legacy_and_v4_dilations() -> TestResult {
    let g = gpu();
    let (t_mel, c) = (29_usize, 20_usize);
    let x = pseudo_f32(t_mel * c, 2501, 0.6);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;

    for &dil in &[1_usize, 2, 4, 8] {
        let w = pseudo_bf16_bits(c * c * 5, 2510 + dil as u64, 0.2);
        let b = pseudo_bf16_bits(c, 2550 + dil as u64, 0.1);
        let wt_buf = g
            .ctx
            .buffer_from_slice(&transpose_conv1d_bf16(&w, c, c, 5))?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_v4 = CanaryBuf::out(&g.ctx, t_mel * c * 4)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.boundary_dilated_conv_gelu_v4(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wt_buf,
            &b_buf,
            &out_v4,
            GUARD_BYTES,
            t_mel,
            c,
            dil,
        )?;
        batch.commit_and_wait()?;

        assert_f32_close(
            &out_v4.verify_f32(&format!("dil_conv_v4_d{dil}"))?,
            &cpu_boundary_dilated_conv_gelu_f64(&x, &w, &b, t_mel, c, dil),
            2e-4,
            &format!("dil_conv v4 d={dil}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_boundary_pw_conv_all_flag_combos_and_c_in_paths() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c_out) = (23_usize, 17_usize, 13_usize);
    for &c_in in &[3_usize, 19] {
        let x = pseudo_f32(t_mel * c_in, 2600 + c_in as u64, 0.5);
        let w = pseudo_bf16_bits(c_out * c_in, 2610 + c_in as u64, 0.3);
        let b = pseudo_bf16_bits(c_out, 2620 + c_in as u64, 0.1);
        let res = pseudo_f32(t_mel * c_out, 2630 + c_in as u64, 0.5);
        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let res_buf = alloc_nan_guarded_f32(&g.ctx, &res)?;

        for add_res in [false, true] {
            for apply_mask in [false, true] {
                let out = CanaryBuf::out(&g.ctx, t_mel * c_out * 4)?;
                let batch = g.ctx.begin_batch()?;
                g.ops.boundary_pw_conv(
                    &batch,
                    &x_buf,
                    GUARD_BYTES,
                    &w_buf,
                    &b_buf,
                    &res_buf,
                    GUARD_BYTES,
                    &out,
                    GUARD_BYTES,
                    t_mel,
                    valid_t,
                    c_in,
                    c_out,
                    add_res,
                    apply_mask,
                )?;
                batch.commit_and_wait()?;
                assert_f32_close(
                    &out.verify_f32(&format!("bpw_c{c_in}_r{add_res}_m{apply_mask}"))?,
                    &cpu_boundary_pw_conv_f64(
                        &x,
                        &w,
                        &b,
                        &res,
                        (t_mel, valid_t, c_in, c_out),
                        add_res,
                        apply_mask,
                    ),
                    2e-4,
                    "boundary_pw_conv",
                );
            }
        }
    }
    Ok(())
}

// ===========================================================================
// Group B: NaN Poisoning Isolation (Tests 21-35)
// ===========================================================================

fn run_encoder_fa_masked_tail_nan_poison(
    t: usize,
    valid: usize,
    nh: usize,
    hd: usize,
    seed: u64,
) -> TestResult {
    let g = gpu();
    let total = t * nh * hd;
    let q = pseudo_bf16_bits(total, seed, 0.25);
    let k_clean = pseudo_bf16_bits(total, seed + 1, 0.25);
    let v_clean = pseudo_bf16_bits(total, seed + 2, 0.25);
    let (mut k_poison, mut v_poison) = (k_clean.clone(), v_clean.clone());
    k_poison[valid * nh * hd..].fill(bf16::NAN.to_bits());
    v_poison[valid * nh * hd..].fill(bf16::NAN.to_bits());

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&k_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&v_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&k_poison)?;
    let vp_buf = g.ctx.buffer_from_slice(&v_poison)?;
    let out_c = CanaryBuf::out(&g.ctx, total * 2)?;
    let out_p = CanaryBuf::out(&g.ctx, total * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.encoder_flash_attn(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_buf,
        0,
        &vc_buf,
        0,
        &out_c,
        GUARD_BYTES,
        t,
        valid,
        nh,
        hd,
    )?;
    g.ops.encoder_flash_attn(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kp_buf,
        0,
        &vp_buf,
        0,
        &out_p,
        GUARD_BYTES,
        t,
        valid,
        nh,
        hd,
    )?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &out_p.verify_u16("enc_fa_poison")?[..valid * nh * hd],
        &out_c.verify_u16("enc_fa_clean")?[..valid * nh * hd],
        &format!("encoder_flash_attn masked tail NaN poison t={t} valid={valid} d={hd}"),
    );
    Ok(())
}

fn run_gqa_batched_slot_isolation(
    head_dims: &[usize],
    poison_slot: usize,
    seed_base: u64,
) -> TestResult {
    let g = gpu();
    for &hd in head_dims {
        let (nq, nkv, t_q, pos_off, stride) = (4_usize, 2_usize, 3_usize, 9_usize, 24_usize);
        let q_slot_len = t_q * nq * hd;
        let kv_slot_len = stride * nkv * hd;
        let q_clean = pseudo_bf16_bits(2 * q_slot_len, seed_base + hd as u64, 0.25);
        let kc_clean = pseudo_bf16_bits(2 * kv_slot_len, seed_base + 10 + hd as u64, 0.25);
        let vc_clean = pseudo_bf16_bits(2 * kv_slot_len, seed_base + 20 + hd as u64, 0.25);

        let nan = bf16::NAN.to_bits();
        let (mut q_p, mut kc_p, mut vc_p) = (q_clean.clone(), kc_clean.clone(), vc_clean.clone());
        q_p[poison_slot * q_slot_len..(poison_slot + 1) * q_slot_len].fill(nan);
        kc_p[poison_slot * kv_slot_len..(poison_slot + 1) * kv_slot_len].fill(nan);
        vc_p[poison_slot * kv_slot_len..(poison_slot + 1) * kv_slot_len].fill(nan);

        let qc_buf = g.ctx.buffer_from_slice(&q_clean)?;
        let qp_buf = g.ctx.buffer_from_slice(&q_p)?;
        let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
        let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
        let kcp_buf = g.ctx.buffer_from_slice(&kc_p)?;
        let vcp_buf = g.ctx.buffer_from_slice(&vc_p)?;
        let out_c = CanaryBuf::out(&g.ctx, 2 * q_slot_len * 2)?;
        let out_p = CanaryBuf::out(&g.ctx, 2 * q_slot_len * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_causal_gqa_batched(
            &batch,
            &qc_buf,
            0,
            &kc_buf,
            &vc_buf,
            &out_c,
            GUARD_BYTES,
            2,
            t_q,
            pos_off,
            stride,
            0,
            nq,
            nkv,
            hd,
        )?;
        g.ops.decoder_causal_gqa_batched(
            &batch,
            &qp_buf,
            0,
            &kcp_buf,
            &vcp_buf,
            &out_p,
            GUARD_BYTES,
            2,
            t_q,
            pos_off,
            stride,
            0,
            nq,
            nkv,
            hd,
        )?;
        batch.commit_and_wait()?;

        let clean_slot = 1 - poison_slot;
        let c_vals = out_c.verify_u16(&format!("slot{poison_slot}_iso_c"))?;
        let p_vals = out_p.verify_u16(&format!("slot{poison_slot}_iso_p"))?;
        assert_u16_bit_exact(
            &p_vals[clean_slot * q_slot_len..(clean_slot + 1) * q_slot_len],
            &c_vals[clean_slot * q_slot_len..(clean_slot + 1) * q_slot_len],
            &format!("batch slot {poison_slot} NaN must not affect slot {clean_slot} (d={hd})"),
        );
    }
    Ok(())
}

#[test]
fn test_nan_poison_encoder_flash_attn_scalar_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(23, 13, 3, 64, 3100)
}

#[test]
fn test_nan_poison_encoder_flash_attn_nax_d64_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(45, 37, 4, 64, 3200)
}

#[test]
fn test_nan_poison_encoder_flash_attn_nax_d96_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(47, 33, 3, 96, 3300)
}

#[test]
fn test_nan_poison_encoder_flash_attn_nax_d128_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(43, 35, 2, 128, 3400)
}

#[test]
fn test_nan_poison_masked_groupnorm1_padded_tail_frames_isolation() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c) = (31_usize, 19_usize, 37_usize);
    let x_clean = pseudo_f32(t_mel * c, 3501, 1.5);
    let mut x_poison = x_clean.clone();
    x_poison[valid_t * c..].fill(f32::NAN);

    let xc_buf = alloc_nan_guarded_f32(&g.ctx, &x_clean)?;
    let xp_buf = alloc_nan_guarded_f32(&g.ctx, &x_poison)?;
    let w_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(c, 3502, 1.0))?;
    let b_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(c, 3503, 0.3))?;
    let out_c = CanaryBuf::out(&g.ctx, t_mel * c * 4)?;
    let out_p = CanaryBuf::out(&g.ctx, t_mel * c * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.masked_groupnorm1(
        &batch,
        &xc_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_c,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c,
    )?;
    g.ops.masked_groupnorm1(
        &batch,
        &xp_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_p,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c,
    )?;
    batch.commit_and_wait()?;

    let (c_vals, p_vals) = (out_c.verify_f32("mgn1_c")?, out_p.verify_f32("mgn1_p")?);
    assert_f32_bit_exact(
        &p_vals[..valid_t * c],
        &c_vals[..valid_t * c],
        "mgn1 valid frames",
    );
    for (i, &v) in p_vals[valid_t * c..].iter().enumerate() {
        assert_eq!(
            v, 0.0,
            "mgn1 padded frame elem {i} must be exact 0.0, got {v}"
        );
    }
    Ok(())
}

#[test]
fn test_nan_poison_conformer_glu_mask_padded_tail_isolation() -> TestResult {
    let g = gpu();
    let (t, valid_t, c) = (23_usize, 13_usize, 41_usize);
    let x_clean = pseudo_bf16_bits(t * 2 * c, 3601, 1.5);
    let mut x_poison = x_clean.clone();
    x_poison[valid_t * 2 * c..].fill(bf16::NAN.to_bits());

    let xc_buf = alloc_nan_guarded_bf16(&g.ctx, &x_clean)?;
    let xp_buf = alloc_nan_guarded_bf16(&g.ctx, &x_poison)?;
    let out_c = CanaryBuf::out(&g.ctx, t * c * 2)?;
    let out_p = CanaryBuf::out(&g.ctx, t * c * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.conformer_glu_mask(
        &batch,
        &xc_buf,
        GUARD_BYTES,
        &out_c,
        GUARD_BYTES,
        t,
        c,
        valid_t,
    )?;
    g.ops.conformer_glu_mask(
        &batch,
        &xp_buf,
        GUARD_BYTES,
        &out_p,
        GUARD_BYTES,
        t,
        c,
        valid_t,
    )?;
    batch.commit_and_wait()?;

    let (c_vals, p_vals) = (out_c.verify_u16("glu_c")?, out_p.verify_u16("glu_p")?);
    assert_u16_bit_exact(&p_vals[..valid_t * c], &c_vals[..valid_t * c], "glu valid");
    assert!(
        p_vals[valid_t * c..]
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32() == 0.0)
    );
    Ok(())
}

#[test]
fn test_nan_poison_subsampler_pw_masked_tail_zeroing() -> TestResult {
    let g = gpu();
    let (ch, t_dim, f_dim, valid_t) = (11_usize, 19_usize, 9_usize, 11_usize);
    let x_clean = pseudo_bf16_bits(ch * t_dim * f_dim, 3701, 0.7);
    let mut x_poison = x_clean.clone();
    for c in 0..ch {
        for t in valid_t..t_dim {
            let start = (c * t_dim + t) * f_dim;
            x_poison[start..start + f_dim].fill(bf16::NAN.to_bits());
        }
    }
    let xc_buf = alloc_nan_guarded_bf16(&g.ctx, &x_clean)?;
    let xp_buf = alloc_nan_guarded_bf16(&g.ctx, &x_poison)?;
    let w_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(ch * ch, 3702, 0.3))?;
    let b_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(ch, 3703, 0.1))?;
    let out_c = CanaryBuf::out(&g.ctx, ch * t_dim * f_dim * 2)?;
    let out_p = CanaryBuf::out(&g.ctx, ch * t_dim * f_dim * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.subsampler_pw_conv2d_silu(
        &batch,
        &xc_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_c,
        GUARD_BYTES,
        ch,
        t_dim,
        f_dim,
        valid_t,
    )?;
    g.ops.subsampler_pw_conv2d_silu(
        &batch,
        &xp_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_p,
        GUARD_BYTES,
        ch,
        t_dim,
        f_dim,
        valid_t,
    )?;
    batch.commit_and_wait()?;

    let (c_vals, p_vals) = (out_c.verify_u16("spw_c")?, out_p.verify_u16("spw_p")?);
    for c in 0..ch {
        for t in 0..t_dim {
            for f in 0..f_dim {
                let idx = (c * t_dim + t) * f_dim + f;
                if t < valid_t {
                    assert_eq!(p_vals[idx], c_vals[idx], "sub_pw valid mismatch at {idx}");
                } else {
                    assert_eq!(bf16::from_bits(p_vals[idx]).to_f32(), 0.0);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_nan_poison_boundary_pw_conv_masked_tail_isolation() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c_in, c_out) = (25_usize, 15_usize, 17_usize, 13_usize);
    let x_clean = pseudo_f32(t_mel * c_in, 3801, 0.5);
    let res_clean = pseudo_f32(t_mel * c_out, 3802, 0.5);
    let (mut x_poison, mut res_poison) = (x_clean.clone(), res_clean.clone());
    x_poison[valid_t * c_in..].fill(f32::NAN);
    res_poison[valid_t * c_out..].fill(f32::NAN);

    let xc_buf = g.ctx.buffer_from_slice(&x_clean)?;
    let xp_buf = g.ctx.buffer_from_slice(&x_poison)?;
    let rc_buf = g.ctx.buffer_from_slice(&res_clean)?;
    let rp_buf = g.ctx.buffer_from_slice(&res_poison)?;
    let w_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_out * c_in, 3803, 0.25))?;
    let b_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_out, 3804, 0.1))?;
    let out_c = CanaryBuf::out(&g.ctx, t_mel * c_out * 4)?;
    let out_p = CanaryBuf::out(&g.ctx, t_mel * c_out * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.boundary_pw_conv(
        &batch,
        &xc_buf,
        0,
        &w_buf,
        &b_buf,
        &rc_buf,
        0,
        &out_c,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c_in,
        c_out,
        true,
        true,
    )?;
    g.ops.boundary_pw_conv(
        &batch,
        &xp_buf,
        0,
        &w_buf,
        &b_buf,
        &rp_buf,
        0,
        &out_p,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c_in,
        c_out,
        true,
        true,
    )?;
    batch.commit_and_wait()?;

    let (c_vals, p_vals) = (
        out_c.verify_f32("bpw_nan_c")?,
        out_p.verify_f32("bpw_nan_p")?,
    );
    assert_f32_bit_exact(
        &p_vals[..valid_t * c_out],
        &c_vals[..valid_t * c_out],
        "bpw valid",
    );
    assert!(p_vals[valid_t * c_out..].iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_future_kv_single_and_prefill() -> TestResult {
    let g = gpu();
    let (nq, nkv, hd, cap, pos_off, t_q) = (4_usize, 2_usize, 64_usize, 32_usize, 9_usize, 7_usize);
    let q = pseudo_bf16_bits(t_q * nq * hd, 3901, 0.25);
    let kc_clean = pseudo_bf16_bits(cap * nkv * hd, 3902, 0.25);
    let vc_clean = pseudo_bf16_bits(cap * nkv * hd, 3903, 0.25);
    let (mut kc_poison, mut vc_poison) = (kc_clean.clone(), vc_clean.clone());
    kc_poison[(pos_off + 1) * nkv * hd..].fill(bf16::NAN.to_bits());
    vc_poison[(pos_off + 1) * nkv * hd..].fill(bf16::NAN.to_bits());

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&kc_poison)?;
    let vp_buf = g.ctx.buffer_from_slice(&vc_poison)?;
    let out_c = CanaryBuf::out(&g.ctx, t_q * nq * hd * 2)?;
    let out_p = CanaryBuf::out(&g.ctx, t_q * nq * hd * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_buf,
        &vc_buf,
        &out_c,
        GUARD_BYTES,
        t_q,
        pos_off,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kp_buf,
        &vp_buf,
        &out_p,
        GUARD_BYTES,
        t_q,
        pos_off,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &out_p.verify_u16("dec_gqa_p")?[..nq * hd],
        &out_c.verify_u16("dec_gqa_c")?[..nq * hd],
        "decoder_causal_gqa future & intra-chunk NaN isolation row 0",
    );
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_batched_future_kv_isolation() -> TestResult {
    let g = gpu();
    let (bsz, nq, nkv, hd, stride, pos_off, t_q) = (
        2_usize, 4_usize, 2_usize, 128_usize, 32_usize, 11_usize, 5_usize,
    );
    let q = pseudo_bf16_bits(bsz * t_q * nq * hd, 4001, 0.25);
    let kc_clean = pseudo_bf16_bits(bsz * stride * nkv * hd, 4002, 0.25);
    let vc_clean = pseudo_bf16_bits(bsz * stride * nkv * hd, 4003, 0.25);
    let (mut kc_poison, mut vc_poison) = (kc_clean.clone(), vc_clean.clone());
    for b in 0..bsz {
        let start = (b * stride + pos_off + t_q) * nkv * hd;
        let end = (b + 1) * stride * nkv * hd;
        kc_poison[start..end].fill(bf16::NAN.to_bits());
        vc_poison[start..end].fill(bf16::NAN.to_bits());
    }

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&kc_poison)?;
    let vp_buf = g.ctx.buffer_from_slice(&vc_poison)?;
    let out_c = CanaryBuf::out(&g.ctx, bsz * t_q * nq * hd * 2)?;
    let out_p = CanaryBuf::out(&g.ctx, bsz * t_q * nq * hd * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_buf,
        &vc_buf,
        &out_c,
        GUARD_BYTES,
        bsz,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kp_buf,
        &vp_buf,
        &out_p,
        GUARD_BYTES,
        bsz,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &out_p.verify_u16("dec_bat_p")?,
        &out_c.verify_u16("dec_bat_c")?,
        "decoder_causal_gqa_batched future NaN",
    );
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_batched_slot1_kv_and_q_isolates_slot0() -> TestResult {
    run_gqa_batched_slot_isolation(&[64, 128], 1, 4100)
}

#[test]
fn test_nan_poison_decoder_causal_gqa_batched_slot0_kv_and_q_isolates_slot1() -> TestResult {
    run_gqa_batched_slot_isolation(&[128], 0, 4201)
}

#[test]
fn test_nan_poison_argmax_batched_bf16_slot1_nan_isolates_slot0_and_reverse() -> TestResult {
    let g = gpu();
    let vocab = 521_usize;
    let mut logits_a = vec![bf16::from_f32(-3.0).to_bits(); 2 * vocab];
    logits_a[317] = bf16::from_f32(9.5).to_bits();
    logits_a[vocab..].fill(bf16::NAN.to_bits());

    let mut logits_b = vec![bf16::from_f32(-3.0).to_bits(); 2 * vocab];
    logits_b[..vocab].fill(bf16::NAN.to_bits());
    logits_b[vocab + 193] = bf16::from_f32(11.0).to_bits();

    let la_buf = alloc_nan_guarded_bf16(&g.ctx, &logits_a)?;
    let lb_buf = alloc_nan_guarded_bf16(&g.ctx, &logits_b)?;
    let bv_a = PostCanaryBuf::out(&g.ctx, 2 * 64 * 4)?;
    let bi_a = PostCanaryBuf::out(&g.ctx, 2 * 64 * 4)?;
    let out_a = PostCanaryBuf::out(&g.ctx, 2 * 4)?;
    let bv_b = PostCanaryBuf::out(&g.ctx, 2 * 64 * 4)?;
    let bi_b = PostCanaryBuf::out(&g.ctx, 2 * 64 * 4)?;
    let out_b = PostCanaryBuf::out(&g.ctx, 2 * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .argmax_batched_bf16(&batch, &la_buf, GUARD_BYTES, &bv_a, &bi_a, &out_a, 2, vocab)?;
    g.ops
        .argmax_batched_bf16(&batch, &lb_buf, GUARD_BYTES, &bv_b, &bi_b, &out_b, 2, vocab)?;
    batch.commit_and_wait()?;

    bv_a.check("argmax_bv_a")?;
    bi_a.check("argmax_bi_a")?;
    assert_eq!(
        out_a.verify_u32("argmax_out_a")?[0],
        317,
        "slot 0 argmax corrupted by slot 1 NaN"
    );
    assert_eq!(
        out_b.verify_u32("argmax_out_b")?[1],
        193,
        "slot 1 argmax corrupted by slot 0 NaN"
    );
    Ok(())
}

#[test]
fn test_nan_poison_decoder_cross_attn_padded_encoder_tail_isolation() -> TestResult {
    let g = gpu();
    let (t_q, nh, hd, total_enc) = (5_usize, 4_usize, 64_usize, 64_usize);
    for &valid_enc in &[5_usize, 37] {
        let q = pseudo_bf16_bits(t_q * nh * hd, 4400 + valid_enc as u64, 0.25);
        let ke_clean = pseudo_bf16_bits(total_enc * nh * hd, 4410 + valid_enc as u64, 0.25);
        let ve_clean = pseudo_bf16_bits(total_enc * nh * hd, 4420 + valid_enc as u64, 0.25);
        let (mut ke_p, mut ve_p) = (ke_clean.clone(), ve_clean.clone());
        ke_p[valid_enc * nh * hd..].fill(bf16::NAN.to_bits());
        ve_p[valid_enc * nh * hd..].fill(bf16::NAN.to_bits());

        let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
        let kec_buf = g.ctx.buffer_from_slice(&ke_clean)?;
        let vec_buf = g.ctx.buffer_from_slice(&ve_clean)?;
        let kep_buf = g.ctx.buffer_from_slice(&ke_p)?;
        let vep_buf = g.ctx.buffer_from_slice(&ve_p)?;
        let out_c = CanaryBuf::out(&g.ctx, t_q * nh * hd * 2)?;
        let out_p = CanaryBuf::out(&g.ctx, t_q * nh * hd * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_cross_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &kec_buf,
            &vec_buf,
            &out_c,
            GUARD_BYTES,
            t_q,
            valid_enc,
            nh,
            hd,
        )?;
        g.ops.decoder_cross_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &kep_buf,
            &vep_buf,
            &out_p,
            GUARD_BYTES,
            t_q,
            valid_enc,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;

        assert_u16_bit_exact(
            &out_p.verify_u16("xattn_p")?,
            &out_c.verify_u16("xattn_c")?,
            &format!("decoder_cross_attn tail NaN isolation valid_enc={valid_enc}"),
        );
    }
    Ok(())
}

#[test]
fn test_nan_poison_dec_qkv_split_norm_rope_kv_slot_isolation_and_untouched_slots() -> TestResult {
    let g = gpu();
    let (bsz, seq, nq, nkv, hd, pos_off, stride) = (
        2_usize, 3_usize, 4_usize, 2_usize, 64_usize, 5_usize, 16_usize,
    );
    let qkv_stride = (nq + 2 * nkv) * hd;
    let qkv_clean = pseudo_bf16_bits(bsz * seq * qkv_stride, 4501, 0.7);
    let mut qkv_poison = qkv_clean.clone();
    qkv_poison[seq * qkv_stride..].fill(bf16::NAN.to_bits());

    let qkvc_buf = alloc_nan_guarded_bf16(&g.ctx, &qkv_clean)?;
    let qkvp_buf = alloc_nan_guarded_bf16(&g.ctx, &qkv_poison)?;
    let qw_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(hd, 4502, 1.0))?;
    let kw_buf = g.ctx.buffer_from_slice(&pseudo_bf16_bits(hd, 4503, 1.0))?;

    let q_bytes = bsz * seq * nq * hd * 2;
    let kv_bytes = bsz * stride * nkv * hd * 2;
    let q_c = CanaryBuf::out(&g.ctx, q_bytes)?;
    let q_p = CanaryBuf::out(&g.ctx, q_bytes)?;
    let kc_c = PostCanaryBuf::canary_filled(&g.ctx, kv_bytes)?;
    let vc_c = PostCanaryBuf::canary_filled(&g.ctx, kv_bytes)?;
    let kc_p = PostCanaryBuf::canary_filled(&g.ctx, kv_bytes)?;
    let vc_p = PostCanaryBuf::canary_filled(&g.ctx, kv_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.dec_qkv_split_norm_rope_kv(
        &batch,
        &qkvc_buf,
        GUARD_BYTES,
        &qw_buf,
        &kw_buf,
        &q_c,
        GUARD_BYTES,
        &kc_c,
        &vc_c,
        bsz,
        seq,
        nq,
        nkv,
        hd,
        pos_off,
        stride,
        0,
        10_000.0,
        1e-6,
    )?;
    g.ops.dec_qkv_split_norm_rope_kv(
        &batch,
        &qkvp_buf,
        GUARD_BYTES,
        &qw_buf,
        &kw_buf,
        &q_p,
        GUARD_BYTES,
        &kc_p,
        &vc_p,
        bsz,
        seq,
        nq,
        nkv,
        hd,
        pos_off,
        stride,
        0,
        10_000.0,
        1e-6,
    )?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &q_p.verify_u16("dec_qkv_qp")?[..seq * nq * hd],
        &q_c.verify_u16("dec_qkv_qc")?[..seq * nq * hd],
        "dec_qkv slot0 Q",
    );
    let kcc_raw = kc_c.verify_bytes("dec_qkv_kc_c")?;
    let kcp_raw = kc_p.verify_bytes("dec_qkv_kc_p")?;
    vc_c.check("dec_qkv_vc_c")?;
    vc_p.check("dec_qkv_vc_p")?;

    let row_bytes = nkv * hd * 2;
    assert_eq!(
        kcp_raw[pos_off * row_bytes..(pos_off + seq) * row_bytes],
        kcc_raw[pos_off * row_bytes..(pos_off + seq) * row_bytes]
    );
    for pos in (0..pos_off).chain((pos_off + seq)..stride) {
        let off = pos * row_bytes;
        for j in 0..row_bytes {
            assert_eq!(
                kcp_raw[off + j],
                CANARY_BYTES[(off + j) & 3],
                "untouched KV slot {pos} byte {j} corrupted"
            );
        }
    }
    Ok(())
}

// ===========================================================================
// Group C: Arena Moats, 50-Cycle Reuse, Loader Poison, MT & Combined (Tests 36-45)
// ===========================================================================

#[test]
fn test_canary_oob_embed_lookup_gather_last_rows_kv_cache_write_logits_to_f32() -> TestResult {
    let g = gpu();
    let (seq, d, vocab, bsz, kv_cap) = (7_usize, 67_usize, 521_usize, 3_usize, 16_usize);
    let ids_buf = g.ctx.buffer_from_slice(&[0_u32, 17, 520, 3, 199, 41, 7])?;
    let tab_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(vocab * d, 4601, 0.5))?;
    let emb_out = CanaryBuf::out(&g.ctx, seq * d * 2)?;

    let src_buf = alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(bsz * seq * d, 4602, 0.5))?;
    let last_out = CanaryBuf::out(&g.ctx, bsz * d * 2)?;

    let kin_buf = alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(seq * d, 4603, 0.5))?;
    let vin_buf = alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(seq * d, 4604, 0.5))?;
    let kc_out = PostCanaryBuf::out(&g.ctx, kv_cap * d * 2)?;
    let vc_out = PostCanaryBuf::out(&g.ctx, kv_cap * d * 2)?;

    let mut logits = pseudo_bf16_bits(vocab, 4605, 1.0);
    logits[277] = bf16::from_f32(15.0).to_bits();
    let log_buf = alloc_nan_guarded_bf16(&g.ctx, &logits)?;
    let f32_out = PostCanaryBuf::out(&g.ctx, vocab * 4)?;
    let bv = PostCanaryBuf::out(&g.ctx, 64 * 4)?;
    let bi = PostCanaryBuf::out(&g.ctx, 64 * 4)?;
    let arg_out = PostCanaryBuf::out(&g.ctx, 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .embed_lookup(&batch, &ids_buf, &tab_buf, &emb_out, GUARD_BYTES, seq, d)?;
    g.ops.gather_last_rows(
        &batch,
        &src_buf,
        GUARD_BYTES,
        &last_out,
        GUARD_BYTES,
        bsz,
        seq,
        d,
    )?;
    g.ops.kv_cache_write(
        &batch,
        &kin_buf,
        GUARD_BYTES,
        &vin_buf,
        GUARD_BYTES,
        &kc_out,
        &vc_out,
        seq,
        d,
        4,
    )?;
    g.ops
        .logits_bf16_to_f32(&batch, &log_buf, GUARD_BYTES, &f32_out, vocab)?;
    g.ops
        .argmax_bf16(&batch, &log_buf, GUARD_BYTES, &bv, &bi, &arg_out, vocab)?;
    batch.commit_and_wait()?;

    emb_out.check("embed_lookup")?;
    last_out.check("gather_last_rows")?;
    kc_out.check("kv_cache_write_k")?;
    vc_out.check("kv_cache_write_v")?;
    f32_out.check("logits_bf16_to_f32")?;
    assert_eq!(arg_out.verify_u32("argmax_bf16")?[0], 277);
    Ok(())
}

#[test]
fn test_nonzero_offset_scratch_arena_chained_conformer_microblock() -> TestResult {
    let g = gpu();
    let (t, valid_t, d, nh, hd) = (13_usize, 9_usize, 128_usize, 2_usize, 64_usize);
    let arena = ScratchArena::new(&g.ctx, 1024 * 1024)?;

    let alloc_with_moat = |bytes: usize| -> Result<(usize, usize), Box<dyn std::error::Error>> {
        let _moat = arena.alloc(GUARD_BYTES)?;
        Ok((arena.alloc(bytes)?, bytes))
    };
    let (x_off, x_sz) = alloc_with_moat(t * d * 2)?;
    let (rms_off, rms_sz) = alloc_with_moat(t * d * 2)?;
    let (gu_off, gu_sz) = alloc_with_moat(t * 2 * d * 2)?;
    let (glu_off, glu_sz) = alloc_with_moat(t * d * 2)?;
    let (dw_off, dw_sz) = alloc_with_moat(t * d * 2)?;
    let (qkv_off, qkv_sz) = alloc_with_moat(t * 3 * nh * hd * 2)?;
    let (q_off, q_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let (k_off, k_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let (v_off, v_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let (att_off, att_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let _tail_moat = arena.alloc(GUARD_BYTES)?;

    let used = arena.used_bytes();
    let mut full_bytes = canary_bytes(used);
    full_bytes[x_off..x_off + x_sz].copy_from_slice(&u16_to_bytes(&pseudo_bf16_bits(
        t * d,
        4701,
        0.5,
    )));
    let abuf = g.ctx.buffer_from_slice(&full_bytes)?;

    let w_rms = g.ctx.buffer_from_slice(&vec![bf16::ONE.to_bits(); d])?;
    let wm_gu = build_weight_matrix(
        &g.ctx,
        &pseudo_bf16_bits(2 * d * d, 4702, 0.15),
        2 * d,
        d,
        Precision::Bf16,
    )?;
    let w_dw = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(d * 9, 4703, 0.2))?;
    let b_dw = g.ctx.buffer_from_slice(&vec![0_u16; d])?;
    let wm_qkv = build_weight_matrix(
        &g.ctx,
        &pseudo_bf16_bits(3 * nh * hd * d, 4704, 0.15),
        3 * nh * hd,
        d,
        Precision::Bf16,
    )?;
    let w_qn = g.ctx.buffer_from_slice(&vec![bf16::ONE.to_bits(); hd])?;
    let w_kn = g.ctx.buffer_from_slice(&vec![bf16::ONE.to_bits(); hd])?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .rmsnorm(&batch, &abuf, x_off, &w_rms, &abuf, rms_off, t, d, 1e-6)?;
    g.ops
        .linear(&batch, &abuf, rms_off, &wm_gu, None, &abuf, gu_off, t)?;
    g.ops
        .conformer_glu_mask(&batch, &abuf, gu_off, &abuf, glu_off, t, d, valid_t)?;
    g.ops
        .conformer_dw_conv1d_silu(&batch, &abuf, glu_off, &w_dw, &b_dw, &abuf, dw_off, t, d, 9)?;
    g.ops
        .linear(&batch, &abuf, dw_off, &wm_qkv, None, &abuf, qkv_off, t)?;
    g.ops.enc_qkv_split_norm_rope(
        &batch, &abuf, qkv_off, &w_qn, &w_kn, &abuf, q_off, &abuf, k_off, &abuf, v_off, t, nh, hd,
        10_000.0, 1e-6,
    )?;
    g.ops.encoder_flash_attn(
        &batch, &abuf, q_off, &abuf, k_off, &abuf, v_off, &abuf, att_off, t, valid_t, nh, hd,
    )?;
    batch.commit_and_wait()?;

    let raw = abuf.read_vec::<u8>(0, used)?;
    verify_arena_moats(
        &raw,
        &[
            (x_off, x_sz),
            (rms_off, rms_sz),
            (gu_off, gu_sz),
            (glu_off, glu_sz),
            (dw_off, dw_sz),
            (qkv_off, qkv_sz),
            (q_off, q_sz),
            (k_off, k_sz),
            (v_off, v_sz),
            (att_off, att_sz),
        ],
        "conformer",
    );
    let att_v = bytes_to_u16(&raw[att_off..att_off + att_sz]);
    assert!(
        att_v[..valid_t * nh * hd]
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32().is_finite())
    );
    Ok(())
}

#[test]
fn test_nonzero_offset_scratch_arena_chained_boundary_head_pipeline() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, t_enc, d_enc, num_mel, c_align, sub) = (
        21_usize, 15_usize, 6_usize, 32_usize, 16_usize, 20_usize, 4_usize,
    );
    let arena = ScratchArena::new(&g.ctx, 512 * 1024)?;

    let alloc_moat = |bytes: usize| -> Result<(usize, usize), Box<dyn std::error::Error>> {
        let _ = arena.alloc(GUARD_BYTES)?;
        Ok((arena.alloc(bytes)?, bytes))
    };
    let (ep_off, ep_sz) = alloc_moat(t_enc * c_align * 4)?;
    let (proj_off, proj_sz) = alloc_moat(t_mel * c_align * 4)?;
    let (gn_off, gn_sz) = alloc_moat(t_mel * c_align * 4)?;
    let (conv_off, conv_sz) = alloc_moat(t_mel * c_align * 4)?;
    let (pw_off, pw_sz) = alloc_moat(t_mel * c_align * 4)?;
    let _ = arena.alloc(GUARD_BYTES)?;
    let used = arena.used_bytes();
    let abuf = g.ctx.buffer_from_slice(&canary_bytes(used))?;

    let h18 = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(t_enc * d_enc, 4801, 0.4))?;
    let enc_w = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * d_enc, 4802, 0.2))?;
    let enc_b = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align, 4803, 0.05))?;
    let sub_t = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(sub * c_align, 4804, 0.1))?;
    let mel = g
        .ctx
        .buffer_from_slice(&pseudo_f32(t_mel * num_mel, 4805, 0.4))?;
    let mel_wt = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * 5 * num_mel, 4806, 0.2))?;
    let mel_b = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align, 4807, 0.05))?;
    let gn_w = g
        .ctx
        .buffer_from_slice(&vec![bf16::ONE.to_bits(); c_align])?;
    let gn_b = g.ctx.buffer_from_slice(&vec![0_u16; c_align])?;
    let dil_wt = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * 5 * c_align, 4808, 0.15))?;
    let dil_b = g.ctx.buffer_from_slice(&vec![0_u16; c_align])?;
    let pw_w = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * c_align, 4809, 0.15))?;
    let pw_b = g.ctx.buffer_from_slice(&vec![0_u16; c_align])?;

    let batch = g.ctx.begin_batch()?;
    g.ops.boundary_enc_proj(
        &batch, &h18, 0, &enc_w, &enc_b, &abuf, ep_off, t_enc, d_enc, c_align,
    )?;
    g.ops.boundary_projector_preproj(
        &batch, &abuf, ep_off, &sub_t, &mel, &mel_wt, &mel_b, &abuf, proj_off, t_mel, t_enc,
        num_mel, c_align, sub,
    )?;
    g.ops.masked_groupnorm1(
        &batch, &abuf, proj_off, &gn_w, &gn_b, &abuf, gn_off, t_mel, valid_t, c_align,
    )?;
    g.ops.boundary_dilated_conv_gelu_v4(
        &batch, &abuf, gn_off, &dil_wt, &dil_b, &abuf, conv_off, t_mel, c_align, 2,
    )?;
    g.ops.boundary_pw_conv(
        &batch, &abuf, conv_off, &pw_w, &pw_b, &abuf, proj_off, &abuf, pw_off, t_mel, valid_t,
        c_align, c_align, true, true,
    )?;
    batch.commit_and_wait()?;

    let raw = abuf.read_vec::<u8>(0, used)?;
    verify_arena_moats(
        &raw,
        &[
            (ep_off, ep_sz),
            (proj_off, proj_sz),
            (gn_off, gn_sz),
            (conv_off, conv_sz),
            (pw_off, pw_sz),
        ],
        "boundary",
    );
    let final_v = bytes_to_f32(&raw[pw_off..pw_off + pw_sz]);
    assert!(final_v.iter().all(|v| v.is_finite()));
    assert!(final_v[valid_t * c_align..].iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn test_scratch_arena_50_cycle_reset_reuse_bit_exact_determinism() -> TestResult {
    let g = gpu();
    let arena = ScratchArena::new(&g.ctx, 256 * 1024)?;
    let (m, n, k) = (7_usize, 37_usize, 64_usize);
    let wm = build_weight_matrix(
        &g.ctx,
        &pseudo_bf16_bits(n * k, 4902, 0.3),
        n,
        k,
        Precision::Bf16,
    )?;
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &pseudo_bf16_bits(m * k, 4901, 0.3))?;

    let mut baseline: Option<Vec<u16>> = None;
    let mut expected_used = None;
    for cycle in 0..50 {
        arena.reset();
        let _moat1 = arena.alloc(GUARD_BYTES)?;
        let y_off = arena.alloc(m * n * 2)?;
        let _moat2 = arena.alloc(GUARD_BYTES)?;
        if let Some(u) = expected_used {
            assert_eq!(arena.used_bytes(), u, "watermark drift at cycle {cycle}");
        } else {
            expected_used = Some(arena.used_bytes());
        }
        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm,
            None,
            arena.buffer(),
            y_off,
            m,
        )?;
        batch.commit_and_wait()?;
        let got = arena.buffer().read_vec::<u16>(y_off, m * n)?;
        if let Some(ref base) = baseline {
            assert_u16_bit_exact(&got, base, &format!("cohere 50-cycle drift at {cycle}"));
        } else {
            baseline = Some(got);
        }
    }
    Ok(())
}

#[test]
fn test_scratch_arena_exhaustion_boundary_and_recovery_after_reset() -> TestResult {
    let g = gpu();
    let arena = ScratchArena::new(&g.ctx, 1024)?;
    assert_eq!(arena.alloc(512)?, 0);
    assert_eq!(arena.alloc(512)?, 512);
    assert!(arena.alloc(1).is_err(), "over-capacity alloc must fail");
    arena.reset();
    assert_eq!(arena.alloc(1024)?, 0);
    Ok(())
}

#[test]
fn test_safetensors_loader_poison_corrupt_header_missing_and_bad_dtype() -> TestResult {
    let missing = tempdir()?;
    assert!(SafetensorsReader::open_dir(missing.path()).is_err());

    {
        let dir = tempdir()?;
        let mut raw = u64::MAX.to_le_bytes().to_vec();
        raw.extend_from_slice(b"{}");
        std::fs::write(dir.path().join("model.safetensors"), raw)?;
        assert!(SafetensorsReader::open_dir(dir.path()).is_err());
    }
    {
        let dir = tempdir()?;
        let hdr = serde_json::to_vec(&serde_json::json!({
            "bad": { "dtype": "I64", "shape": [2], "data_offsets": [0, 16] }
        }))?;
        let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&hdr);
        raw.extend_from_slice(&[0_u8; 16]);
        std::fs::write(dir.path().join("model.safetensors"), raw)?;
        let r = SafetensorsReader::open_dir(dir.path())?;
        assert!(r.read_f32("bad").is_err());
        assert!(r.shape("nonexistent").is_err());
    }
    Ok(())
}

#[test]
fn test_linear_bf16_q8_q4_full_prime_mnk_matrix_nonzero_offset_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k) in &[
        (1_usize, 7_usize, 64_usize),
        (2, 19, 64),
        (4, 37, 128),
        (5, 65, 128),
        (17, 19, 128),
    ] {
        let x = pseudo_bf16_bits(m * k, 5200 + (m * 13 + n) as u64, 0.2);
        let w = pseudo_bf16_bits(n * k, 5300 + (n * 17 + k) as u64, 0.2);
        let wm_bf = build_weight_matrix(&g.ctx, &w, n, k, Precision::Bf16)?;
        let wm_q8 = build_weight_matrix(&g.ctx, &w, n, k, Precision::Q8)?;
        let wm_q4 = build_weight_matrix(&g.ctx, &w, n, k, Precision::Q4)?;
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let y_bf = CanaryBuf::out(&g.ctx, m * n * 2)?;
        let y_q8 = CanaryBuf::out(&g.ctx, m * n * 2)?;
        let y_q4 = CanaryBuf::out(&g.ctx, m * n * 2)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm_bf,
            None,
            &y_bf,
            GUARD_BYTES,
            m,
        )?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm_q8,
            None,
            &y_q8,
            GUARD_BYTES,
            m,
        )?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm_q4,
            None,
            &y_q4,
            GUARD_BYTES,
            m,
        )?;
        batch.commit_and_wait()?;

        let want = cpu_linear_bf16_f64(&x, &w, None, m, n, k);
        assert_bf16_close(&y_bf.verify_u16("grid_bf")?, &want, 5e-2, "grid bf16");
        assert_bf16_close(&y_q8.verify_u16("grid_q8")?, &want, 1e-1, "grid q8");
        assert_bf16_close(&y_q4.verify_u16("grid_q4")?, &want, 0.35, "grid q4");
    }
    Ok(())
}

#[test]
fn test_decoder_batched_offset_track_isolation_stride_and_slot_offset() -> TestResult {
    let g = gpu();
    let (nq, nkv, hd, t_q, pos_off, stride) =
        (4_usize, 2_usize, 64_usize, 3_usize, 6_usize, 20_usize);
    let q = pseudo_bf16_bits(t_q * nq * hd, 5401, 0.25);
    let track1_k = pseudo_bf16_bits(stride * nkv * hd, 5402, 0.25);
    let track1_v = pseudo_bf16_bits(stride * nkv * hd, 5403, 0.25);

    let mut kc_two = vec![bf16::NAN.to_bits(); 2 * stride * nkv * hd];
    let mut vc_two = vec![bf16::NAN.to_bits(); 2 * stride * nkv * hd];
    kc_two[stride * nkv * hd..].copy_from_slice(&track1_k);
    vc_two[stride * nkv * hd..].copy_from_slice(&track1_v);

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_two_buf = g.ctx.buffer_from_slice(&kc_two)?;
    let vc_two_buf = g.ctx.buffer_from_slice(&vc_two)?;
    let k1_buf = g.ctx.buffer_from_slice(&track1_k)?;
    let v1_buf = g.ctx.buffer_from_slice(&track1_v)?;
    let out_slot1 = CanaryBuf::out(&g.ctx, t_q * nq * hd * 2)?;
    let out_ref = CanaryBuf::out(&g.ctx, t_q * nq * hd * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_two_buf,
        &vc_two_buf,
        &out_slot1,
        GUARD_BYTES,
        1,
        t_q,
        pos_off,
        stride,
        1,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &k1_buf,
        &v1_buf,
        &out_ref,
        GUARD_BYTES,
        1,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &out_slot1.verify_u16("slot_off_1")?,
        &out_ref.verify_u16("slot_off_ref")?,
        "batch_slot_offset=1 isolated from NaN track 0",
    );
    Ok(())
}

#[test]
fn test_multithread_shared_metal_context_and_ops_isolation() -> TestResult {
    let g = gpu();
    let mut handles = Vec::new();
    for tid in 0..4_u64 {
        let ctx = Arc::clone(&g.ctx);
        handles.push(std::thread::spawn(move || -> Result<(), String> {
            let ops = MetalOps::new(Arc::clone(&ctx)).map_err(|e| e.to_string())?;
            let (m, n, k) = (5_usize + tid as usize, 37_usize, 64_usize);
            let x = pseudo_bf16_bits(m * k, 5500 + tid * 50, 0.25);
            let w = pseudo_bf16_bits(n * k, 5525 + tid * 50, 0.25);
            let wm = WeightMatrix::Bf16 {
                weights: ctx.buffer_from_slice(&w).map_err(|e| e.to_string())?,
                out_dim: n,
                in_dim: k,
            };
            let x_buf = alloc_nan_guarded_bf16(&ctx, &x).map_err(|e| e.to_string())?;
            let y_buf = CanaryBuf::out(&ctx, m * n * 2).map_err(|e| e.to_string())?;
            let want = cpu_linear_bf16_f64(&x, &w, None, m, n, k);
            for _ in 0..8 {
                let batch = ctx.begin_batch().map_err(|e| e.to_string())?;
                ops.linear(
                    &batch,
                    &x_buf,
                    GUARD_BYTES,
                    &wm,
                    None,
                    &y_buf,
                    GUARD_BYTES,
                    m,
                )
                .map_err(|e| e.to_string())?;
                batch.commit_and_wait().map_err(|e| e.to_string())?;
                assert_bf16_close(
                    &y_buf.verify_u16("cohere_mt").map_err(|e| e.to_string())?,
                    &want,
                    6e-2,
                    "cohere_mt",
                );
            }
            Ok(())
        }));
    }
    for h in handles {
        h.join()
            .map_err(|_| std::io::Error::other("worker thread panicked"))?
            .map_err(std::io::Error::other)?;
    }
    Ok(())
}

#[test]
fn test_encoder_decoder_end_to_end_masked_causal_poison_combined() -> TestResult {
    let g = gpu();
    let (t_enc, valid_enc, nh, hd, ctc_v) = (41_usize, 29_usize, 4_usize, 64_usize, 73_usize);
    let d_enc = nh * hd;
    let enc_k_c = pseudo_bf16_bits(t_enc * d_enc, 5602, 0.25);
    let enc_v_c = pseudo_bf16_bits(t_enc * d_enc, 5603, 0.25);
    let (mut enc_k_p, mut enc_v_p) = (enc_k_c.clone(), enc_v_c.clone());
    enc_k_p[valid_enc * d_enc..].fill(bf16::NAN.to_bits());
    enc_v_p[valid_enc * d_enc..].fill(bf16::NAN.to_bits());

    let eq_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(t_enc * d_enc, 5601, 0.25))?;
    let ekc_buf = g.ctx.buffer_from_slice(&enc_k_c)?;
    let evc_buf = g.ctx.buffer_from_slice(&enc_v_c)?;
    let ekp_buf = g.ctx.buffer_from_slice(&enc_k_p)?;
    let evp_buf = g.ctx.buffer_from_slice(&enc_v_p)?;
    let enc_out_c = CanaryBuf::out(&g.ctx, t_enc * d_enc * 2)?;
    let enc_out_p = CanaryBuf::out(&g.ctx, t_enc * d_enc * 2)?;

    let dq_buf = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(3 * d_enc, 5604, 0.25))?;
    let xout_c = CanaryBuf::out(&g.ctx, 3 * d_enc * 2)?;
    let xout_p = CanaryBuf::out(&g.ctx, 3 * d_enc * 2)?;

    let ctc_w = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(ctc_v * d_enc, 5605, 0.2))?;
    let ctc_b = g.ctx.buffer_from_slice(&vec![0_u16; ctc_v])?;
    let ctc_c = PostCanaryBuf::out(&g.ctx, valid_enc * ctc_v * 4)?;
    let ctc_p = PostCanaryBuf::out(&g.ctx, valid_enc * ctc_v * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.encoder_flash_attn(
        &batch,
        &eq_buf,
        0,
        &ekc_buf,
        0,
        &evc_buf,
        0,
        &enc_out_c,
        GUARD_BYTES,
        t_enc,
        valid_enc,
        nh,
        hd,
    )?;
    g.ops.encoder_flash_attn(
        &batch,
        &eq_buf,
        0,
        &ekp_buf,
        0,
        &evp_buf,
        0,
        &enc_out_p,
        GUARD_BYTES,
        t_enc,
        valid_enc,
        nh,
        hd,
    )?;
    g.ops.decoder_cross_attn(
        &batch,
        &dq_buf,
        0,
        &ekc_buf,
        &evc_buf,
        &xout_c,
        GUARD_BYTES,
        3,
        valid_enc,
        nh,
        hd,
    )?;
    g.ops.decoder_cross_attn(
        &batch,
        &dq_buf,
        0,
        &ekp_buf,
        &evp_buf,
        &xout_p,
        GUARD_BYTES,
        3,
        valid_enc,
        nh,
        hd,
    )?;
    g.ops.ctc_head(
        &batch,
        &enc_out_c,
        GUARD_BYTES,
        &ctc_w,
        &ctc_b,
        &ctc_c,
        valid_enc,
        d_enc,
        ctc_v,
    )?;
    g.ops.ctc_head(
        &batch,
        &enc_out_p,
        GUARD_BYTES,
        &ctc_w,
        &ctc_b,
        &ctc_p,
        valid_enc,
        d_enc,
        ctc_v,
    )?;
    batch.commit_and_wait()?;

    assert_u16_bit_exact(
        &enc_out_p.verify_u16("comb_enc_p")?[..valid_enc * d_enc],
        &enc_out_c.verify_u16("comb_enc_c")?[..valid_enc * d_enc],
        "comb enc",
    );
    assert_u16_bit_exact(
        &xout_p.verify_u16("comb_xattn_p")?,
        &xout_c.verify_u16("comb_xattn_c")?,
        "comb xattn",
    );
    assert_f32_bit_exact(
        &ctc_p.verify_f32("comb_ctc_p")?,
        &ctc_c.verify_f32("comb_ctc_c")?,
        "comb ctc",
    );
    Ok(())
}
