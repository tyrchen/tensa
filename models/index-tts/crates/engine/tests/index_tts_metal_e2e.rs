//! Strictly orthogonal end-to-end macOS Metal kernel & runtime tests for
//! `index-tts-metal-runtime` (Domain D31 of `clade:VP-50`).

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

mod common;

use common::{
    TestResult, assert_f32_close,
    cpu_ref::{
        cpu_argmax_rows, cpu_bmm_nn_f64, cpu_conv_transpose1d_f64, cpu_conv1d_f64,
        cpu_dw_conv1d_f64, cpu_groupnorm1_f64, cpu_im2col_1d_f32, cpu_layernorm_f64,
        cpu_matmul_f64, cpu_rel_pos_attn_f64, cpu_rmsnorm_f64, cpu_rope_traditional_f32,
        cpu_sdpa_causal_kv_f64, cpu_sdpa_full_f64,
    },
    erf_as_f64, f32_to_bytes, from_bf16_bits, from_f16_vec, lcg_f32, max_abs_diff,
    metal::{BufSl, dequant_q8_f64, gpu, read_bf16_f32, read_f16_f32, read_f32},
    mish_f64, sigmoid_f64, to_bf16_bits, to_f16_vec,
};
use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use tensa_index_tts::metal_runtime::{
    LinearWeightF32, MetalContext, MetalError, MetalTier, QuantizedLinearF32, SafetensorsReader,
    ScratchArena,
    asr_ops::ElemF16Op,
    loader::{
        AnyLinearF32, transpose_conv_transpose1d_iok_to_oki, transpose_conv1d_oik_to_oki,
        transpose_conv2d_oihw_to_ohwi,
    },
    ops::{BinaryOp, GatedSplitMode, UnaryAct},
};

#[allow(clippy::too_many_arguments)]
fn assert_asr_split_mask_im2col<T: Copy + PartialEq + std::fmt::Debug>(
    src: &[T],
    sa: &[T],
    sb: &[T],
    sc: &[T],
    s2a: &[T],
    s2b: &[T],
    masked: &[T],
    im2: &[T],
    mask_u8: &[u8],
    rows: usize,
    dim: usize,
    zero: T,
) {
    let (d2, d3) = (2 * dim, 3 * dim);
    for r in 0..rows {
        assert_eq!(&sa[r * dim..(r + 1) * dim], &src[r * d3..r * d3 + dim]);
        assert_eq!(&sb[r * dim..(r + 1) * dim], &src[r * d3 + dim..r * d3 + d2]);
        assert_eq!(&sc[r * dim..(r + 1) * dim], &src[r * d3 + d2..r * d3 + d3]);
        assert_eq!(&s2a[r * dim..(r + 1) * dim], &src[r * d2..r * d2 + dim]);
        assert_eq!(
            &s2b[r * dim..(r + 1) * dim],
            &src[r * d2 + dim..r * d2 + d2]
        );
        for c in 0..dim {
            assert_eq!(
                masked[r * dim + c],
                if mask_u8[r] != 0 {
                    sa[r * dim + c]
                } else {
                    zero
                }
            );
            assert_eq!(
                im2[r * d3 + c],
                if r > 0 { sa[(r - 1) * dim + c] } else { zero }
            );
            assert_eq!(im2[r * d3 + dim + c], sa[r * dim + c]);
            assert_eq!(
                im2[r * d3 + d2 + c],
                if r + 1 < rows {
                    sa[(r + 1) * dim + c]
                } else {
                    zero
                }
            );
        }
    }
}

// ============================================================================
// Group A: `MetalOps` Normalization, Activation & Elementwise Kernels (7 tests)
// ============================================================================

#[test]
fn metal_e2e_groupnorm1_f32_with_and_without_mish_prime_dims() -> TestResult {
    let g = gpu();
    let (b, time, ch, eps) = (3, 19, 23, 1e-5_f32);
    let (x, w, bias) = (
        lcg_f32(b * time * ch, 1001, 2.0),
        lcg_f32(ch, 1002, 1.0),
        lcg_f32(ch, 1003, 0.5),
    );
    let (xb, wb, bb) = (g.buf(&x)?, g.buf(&w)?, g.buf(&bias)?);
    let [y_plain, y_mish] = g.alloc_f32_n(x.len())?;
    g.exec(|batch| {
        for (out, mish) in [(&y_plain, false), (&y_mish, true)] {
            g.ops.groupnorm1_f32(
                batch,
                xb.sl(),
                wb.sl(),
                bb.sl(),
                out.sl(),
                b,
                time,
                ch,
                eps,
                mish,
            );
        }
    })?;
    assert_f32_close(
        &read_f32(&y_plain, x.len())?,
        &cpu_groupnorm1_f64(&x, &w, &bias, (b, time, ch, eps, false)),
        1e-4,
        "gn plain",
    );
    assert_f32_close(
        &read_f32(&y_mish, x.len())?,
        &cpu_groupnorm1_f64(&x, &w, &bias, (b, time, ch, eps, true)),
        1e-4,
        "gn mish",
    );
    Ok(())
}

#[test]
fn metal_e2e_eval_batchnorm_and_l2_norm_prime_dims() -> TestResult {
    let g = gpu();
    let (rows, cols, eps) = (17, 37, 1e-6_f32);
    let mut x = lcg_f32(rows * cols, 1011, 2.0);
    x[(rows - 1) * cols..].fill(0.0);
    let (scale, shift) = (lcg_f32(cols, 1012, 1.5), lcg_f32(cols, 1013, 0.4));
    let (xb, sb, hb) = (g.buf(&x)?, g.buf(&scale)?, g.buf(&shift)?);
    let [y_bn, y_bn_relu, y_l2] = g.alloc_f32_n(x.len())?;
    g.exec(|batch| {
        for (out, relu) in [(&y_bn, false), (&y_bn_relu, true)] {
            g.ops
                .eval_batchnorm_f32(batch, xb.sl(), sb.sl(), hb.sl(), out.sl(), rows, cols, relu);
        }
        g.ops
            .l2_norm_f32(batch, xb.sl(), y_l2.sl(), rows, cols, eps);
    })?;
    let (got_bn, got_bn_relu, got_l2) = (
        read_f32(&y_bn, x.len())?,
        read_f32(&y_bn_relu, x.len())?,
        read_f32(&y_l2, x.len())?,
    );
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let norm = row
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(f64::from(eps));
        for c in 0..cols {
            let idx = r * cols + c;
            let bn = f64::from(x[idx]) * f64::from(scale[c]) + f64::from(shift[c]);
            assert!((got_bn[idx] - bn as f32).abs() < 1e-5);
            assert!((got_bn_relu[idx] - (bn.max(0.0) as f32)).abs() < 1e-5);
            assert!((got_l2[idx] - (f64::from(row[c]) / norm) as f32).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_rmsnorm_and_layernorm_without_affine_prime_dims() -> TestResult {
    let g = gpu();
    let (rows, cols, eps) = (13, 71, 1e-5_f32);
    let (x, w) = (lcg_f32(rows * cols, 1021, 3.0), lcg_f32(cols, 1022, 1.0));
    let (xb, wb) = (g.buf(&x)?, g.buf(&w)?);
    let [y_rms_no_w, y_rms_w, y_ln] = g.alloc_f32_n(x.len())?;
    g.exec(|batch| {
        g.ops
            .rmsnorm_f32(batch, xb.sl(), None, y_rms_no_w.sl(), rows, cols, eps);
        g.ops
            .rmsnorm_f32(batch, xb.sl(), Some(wb.sl()), y_rms_w.sl(), rows, cols, eps);
        g.ops
            .layernorm_f32(batch, xb.sl(), None, None, y_ln.sl(), rows, cols, eps);
    })?;
    assert_f32_close(
        &read_f32(&y_rms_no_w, x.len())?,
        &cpu_rmsnorm_f64(&x, None, (rows, cols, eps)),
        1e-5,
        "rms no_w",
    );
    assert_f32_close(
        &read_f32(&y_rms_w, x.len())?,
        &cpu_rmsnorm_f64(&x, Some(&w), (rows, cols, eps)),
        1e-5,
        "rms w",
    );
    assert_f32_close(
        &read_f32(&y_ln, x.len())?,
        &cpu_layernorm_f64(&x, None, None, (rows, cols, eps)),
        1e-5,
        "ln no_aff",
    );
    Ok(())
}

#[test]
fn metal_e2e_all_eight_unary_activations_and_clip_parity() -> TestResult {
    let g = gpu();
    let mut x = lcg_f32(137, 1031, 6.0);
    x[..5].copy_from_slice(&[-25.0, 25.0, 0.0, 1e-8, -1e-4]);
    let xb = g.buf(&x)?;
    let acts = [
        UnaryAct::GeluExact,
        UnaryAct::GeluApprox,
        UnaryAct::Silu,
        UnaryAct::Mish,
        UnaryAct::Relu,
        UnaryAct::Sigmoid,
        UnaryAct::Tanh,
        UnaryAct::SafeLog,
    ];
    let outs: [_; 8] = g.alloc_f32_n(x.len())?;
    let clip_out = g.alloc_f32(x.len())?;
    g.exec(|batch| {
        for (act, buf) in acts.iter().zip(&outs) {
            g.ops.unary_act_f32(batch, xb.sl(), buf.sl(), x.len(), *act);
        }
        g.ops
            .clip_f32(batch, xb.sl(), clip_out.sl(), x.len(), -1.75, 2.25);
    })?;
    for (act, buf) in acts.iter().zip(&outs) {
        let exp: Vec<f32> = x
            .iter()
            .map(|&v| {
                let vf = f64::from(v);
                match act {
                    UnaryAct::GeluExact => {
                        (0.5 * vf * (1.0 + erf_as_f64(vf * std::f64::consts::FRAC_1_SQRT_2))) as f32
                    }
                    UnaryAct::GeluApprox => {
                        (0.5 * vf
                            * (1.0
                                + (0.797_884_560_802_865_4 * (vf + 0.044_715 * vf.powi(3)))
                                    .clamp(-20.0, 20.0)
                                    .tanh())) as f32
                    }
                    UnaryAct::Silu => (vf * sigmoid_f64(vf)) as f32,
                    UnaryAct::Mish => mish_f64(vf) as f32,
                    UnaryAct::Relu => v.max(0.0),
                    UnaryAct::Sigmoid => sigmoid_f64(vf) as f32,
                    UnaryAct::Tanh => vf.clamp(-20.0, 20.0).tanh() as f32,
                    UnaryAct::SafeLog => v.max(1e-5_f32).ln(),
                }
            })
            .collect();
        let err = max_abs_diff(&read_f32(buf, x.len())?, &exp);
        assert!(err < 1e-4, "act={act:?} max_abs_diff={err}");
    }
    let exp_clip: Vec<f32> = x.iter().map(|&v| v.clamp(-1.75, 2.25)).collect();
    assert_eq!(read_f32(&clip_out, x.len())?, exp_clip);
    Ok(())
}

#[test]
fn metal_e2e_all_four_gated_split_modes_and_split_swiglu_parity() -> TestResult {
    let g = gpu();
    let (rows, dim) = (11, 29);
    let (x, gate, up) = (
        lcg_f32(rows * 2 * dim, 1041, 3.0),
        lcg_f32(rows * dim, 1042, 2.5),
        lcg_f32(rows * dim, 1043, 2.5),
    );
    let (xb, gb, ub) = (g.buf(&x)?, g.buf(&gate)?, g.buf(&up)?);
    let modes = [
        GatedSplitMode::GluSigmoid,
        GatedSplitMode::GeGlu,
        GatedSplitMode::WaveNet,
        GatedSplitMode::SwiGlu,
    ];
    let outs: [_; 4] = g.alloc_f32_n(rows * dim)?;
    let sw_out = g.alloc_f32(rows * dim)?;
    g.exec(|batch| {
        for (mode, buf) in modes.iter().zip(&outs) {
            g.ops
                .gated_split_f32(batch, xb.sl(), buf.sl(), rows, dim, *mode);
        }
        g.ops
            .swiglu_f32(batch, gb.sl(), ub.sl(), sw_out.sl(), rows * dim);
    })?;
    for (mode, buf) in modes.iter().zip(&outs) {
        let mut exp = vec![0.0_f32; rows * dim];
        for r in 0..rows {
            for c in 0..dim {
                let (a, b) = (
                    f64::from(x[r * 2 * dim + c]),
                    f64::from(x[r * 2 * dim + dim + c]),
                );
                exp[r * dim + c] = match mode {
                    GatedSplitMode::GluSigmoid => (a * sigmoid_f64(b)) as f32,
                    GatedSplitMode::GeGlu => {
                        (a * 0.5 * b * (1.0 + erf_as_f64(b * std::f64::consts::FRAC_1_SQRT_2)))
                            as f32
                    }
                    GatedSplitMode::WaveNet => {
                        (a.clamp(-20.0, 20.0).tanh() * sigmoid_f64(b)) as f32
                    }
                    GatedSplitMode::SwiGlu => (a * sigmoid_f64(a) * b) as f32,
                };
            }
        }
        assert!(
            max_abs_diff(&read_f32(buf, rows * dim)?, &exp) < 1e-4,
            "mode={mode:?}"
        );
    }
    let exp_sw: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&gv, &u)| (f64::from(gv) * sigmoid_f64(f64::from(gv)) * f64::from(u)) as f32)
        .collect();
    assert!(max_abs_diff(&read_f32(&sw_out, rows * dim)?, &exp_sw) < 1e-4);
    Ok(())
}

#[test]
fn metal_e2e_binary_affine_scalar_and_broadcast_ops_parity() -> TestResult {
    let g = gpu();
    let (rows, cols) = (19, 43);
    let n = rows * cols;
    let (a, b, col_v, row_m) = (
        lcg_f32(n, 1051, 2.0),
        lcg_f32(n, 1052, 2.0),
        lcg_f32(cols, 1053, 1.5),
        lcg_f32(rows, 1054, 1.5),
    );
    let (ab, bb, cvb, rmb) = (g.buf(&a)?, g.buf(&b)?, g.buf(&col_v)?, g.buf(&row_m)?);
    let [y_add, y_sub, y_mul, y_sc, y_aff, y_bca, y_bcm, y_brm] = g.alloc_f32_n(n)?;
    g.exec(|batch| {
        for (out, op, scale) in [
            (&y_add, BinaryOp::Add, 0.0),
            (&y_sub, BinaryOp::Sub, 0.0),
            (&y_mul, BinaryOp::Mul, 0.0),
            (&y_sc, BinaryOp::AddScaled, -0.35),
        ] {
            g.ops
                .binary_f32(batch, ab.sl(), bb.sl(), out.sl(), n, op, scale);
        }
        g.ops
            .affine_scalar_f32(batch, ab.sl(), y_aff.sl(), n, 2.25, -0.75);
        for (out, is_mul) in [(&y_bca, false), (&y_bcm, true)] {
            g.ops
                .broadcast_col_f32(batch, ab.sl(), cvb.sl(), out.sl(), rows, cols, is_mul);
        }
        g.ops
            .broadcast_row_mul_f32(batch, ab.sl(), rmb.sl(), y_brm.sl(), rows, cols);
    })?;
    let (g_add, g_sub, g_mul, g_sc, g_aff, g_bca, g_bcm, g_brm) = (
        read_f32(&y_add, n)?,
        read_f32(&y_sub, n)?,
        read_f32(&y_mul, n)?,
        read_f32(&y_sc, n)?,
        read_f32(&y_aff, n)?,
        read_f32(&y_bca, n)?,
        read_f32(&y_bcm, n)?,
        read_f32(&y_brm, n)?,
    );
    for (r, &rm) in row_m.iter().enumerate() {
        for (c, &cv) in col_v.iter().enumerate() {
            let i = r * cols + c;
            assert!((g_add[i] - (a[i] + b[i])).abs() < 1e-6);
            assert!((g_sub[i] - (a[i] - b[i])).abs() < 1e-6);
            assert!((g_mul[i] - (a[i] * b[i])).abs() < 1e-6);
            assert!((g_sc[i] - (a[i] - 0.35 * b[i])).abs() < 1e-5);
            assert!((g_aff[i] - (a[i] * 2.25 - 0.75)).abs() < 1e-5);
            assert!((g_bca[i] - (a[i] + cv)).abs() < 1e-6);
            assert!((g_bcm[i] - (a[i] * cv)).abs() < 1e-6);
            assert!((g_brm[i] - (a[i] * rm)).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_adaln_modulate_gated_residual_and_cfm_euler_step_parity() -> TestResult {
    let g = gpu();
    let (b, time, ch, n_euler, dt, cfg_rate) = (2, 13, 37, 211, 0.04_f32, 0.7_f32);
    let (x, res, scale, shift, gate) = (
        lcg_f32(b * time * ch, 1061, 1.5),
        lcg_f32(b * time * ch, 1062, 1.5),
        lcg_f32(b * ch, 1063, 0.5),
        lcg_f32(b * ch, 1064, 0.5),
        lcg_f32(b * ch, 1065, 0.8),
    );
    let (x0, vc, vu) = (
        lcg_f32(n_euler, 1066, 1.0),
        lcg_f32(n_euler, 1067, 1.0),
        lcg_f32(n_euler, 1068, 1.0),
    );
    let (xb, rb, sb, shb, gb, exb, vcb, vub) = (
        g.buf(&x)?,
        g.buf(&res)?,
        g.buf(&scale)?,
        g.buf(&shift)?,
        g.buf(&gate)?,
        g.buf(&x0)?,
        g.buf(&vc)?,
        g.buf(&vu)?,
    );
    let [y_ada, y_gr] = g.alloc_f32_n(x.len())?;
    g.exec(|batch| {
        g.ops
            .adaln_modulate_f32(batch, xb.sl(), sb.sl(), shb.sl(), y_ada.sl(), b, time, ch);
        g.ops
            .gated_residual_f32(batch, rb.sl(), xb.sl(), gb.sl(), y_gr.sl(), b, time, ch);
        g.ops
            .cfm_cfg_euler_step_f32(batch, exb.sl(), vcb.sl(), vub.sl(), n_euler, dt, cfg_rate);
    })?;
    let (g_ada, g_gr, g_euler) = (
        read_f32(&y_ada, x.len())?,
        read_f32(&y_gr, x.len())?,
        read_f32(&exb, n_euler)?,
    );
    for bi in 0..b {
        for ti in 0..time {
            for ci in 0..ch {
                let (idx, bc) = ((bi * time + ti) * ch + ci, bi * ch + ci);
                assert!((g_ada[idx] - (x[idx] * (1.0 + scale[bc]) + shift[bc])).abs() < 1e-5);
                assert!((g_gr[idx] - (res[idx] + gate[bc] * x[idx])).abs() < 1e-5);
            }
        }
    }
    for i in 0..n_euler {
        assert!(
            (g_euler[i] - (x0[i] + dt * ((1.0 + cfg_rate) * vc[i] - cfg_rate * vu[i]))).abs()
                < 1e-5
        );
    }
    Ok(())
}

// ============================================================================
// Group B: `MetalOps` Indexing, Shape, Reduction & Quantized Edge Cases (3 tests)
// ============================================================================

#[test]
fn metal_e2e_embedding_gather_concat_slice_repeat_transpose_copy_parity() -> TestResult {
    let g = gpu();
    let (vocab, dim, rows, ca, cb) = (17, 13, 7, 11, 13);
    let table = lcg_f32(vocab * dim, 1071, 2.0);
    let ids = [0_i32, 5, 16, -3, 99, 2];
    let (a, b) = (lcg_f32(rows * ca, 1072, 1.0), lcg_f32(rows * cb, 1073, 1.0));
    let (tb, ib, ab, bb) = (g.buf(&table)?, g.buf(&ids)?, g.buf(&a)?, g.buf(&b)?);
    let emb_out = g.alloc_f32(ids.len() * dim)?;
    let cat_b = g.alloc_f32(rows * (ca + cb))?;
    let sl_b = g.alloc_f32(rows * 9)?;
    let [rep_i, rep_s] = g.alloc_f32_n(2 * rows * ca)?;
    let [tr_b, cp_b] = g.alloc_f32_n(rows * ca)?;
    g.exec(|batch| {
        g.ops
            .embedding_gather_f32(batch, tb.sl(), ib.sl(), emb_out.sl(), ids.len(), dim, vocab);
        g.ops
            .concat_last_dim_f32(batch, ab.sl(), bb.sl(), cat_b.sl(), rows, ca, cb);
        g.ops
            .slice_last_dim_f32(batch, cat_b.sl(), sl_b.sl(), rows, ca + cb, 5, 9);
        g.ops
            .repeat_2x_f32(batch, ab.sl(), rep_i.sl(), rows, ca, true);
        g.ops
            .repeat_2x_f32(batch, ab.sl(), rep_s.sl(), rows, ca, false);
        g.ops.transpose_2d_f32(batch, ab.sl(), tr_b.sl(), rows, ca);
        g.ops.copy_f32(batch, ab.sl(), cp_b.sl(), rows * ca);
    })?;
    let got_emb = read_f32(&emb_out, ids.len() * dim)?;
    for (i, &raw_id) in ids.iter().enumerate() {
        let uid = if raw_id >= 0 && (raw_id as usize) < vocab {
            raw_id as usize
        } else {
            0
        };
        assert_eq!(
            &got_emb[i * dim..(i + 1) * dim],
            &table[uid * dim..(uid + 1) * dim]
        );
    }
    let got_cat = read_f32(&cat_b, rows * (ca + cb))?;
    let got_sl = read_f32(&sl_b, rows * 9)?;
    let got_ri = read_f32(&rep_i, 2 * rows * ca)?;
    let got_rs = read_f32(&rep_s, 2 * rows * ca)?;
    let got_tr = read_f32(&tr_b, ca * rows)?;
    assert_eq!(read_f32(&cp_b, rows * ca)?, a);
    for r in 0..rows {
        let ar = &a[r * ca..(r + 1) * ca];
        assert_eq!(&got_cat[r * (ca + cb)..r * (ca + cb) + ca], ar);
        assert_eq!(
            &got_cat[r * (ca + cb) + ca..(r + 1) * (ca + cb)],
            &b[r * cb..(r + 1) * cb]
        );
        assert_eq!(
            &got_sl[r * 9..(r + 1) * 9],
            &got_cat[r * (ca + cb) + 5..r * (ca + cb) + 14]
        );
        assert_eq!(&got_ri[(2 * r) * ca..(2 * r + 1) * ca], ar);
        assert_eq!(&got_ri[(2 * r + 1) * ca..(2 * r + 2) * ca], ar);
        assert_eq!(&got_rs[r * ca..(r + 1) * ca], ar);
        assert_eq!(&got_rs[(rows + r) * ca..(rows + r + 1) * ca], ar);
        for c in 0..ca {
            assert_eq!(got_tr[c * rows + r], a[r * ca + c]);
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_argmax_f32_tie_breaking_and_neg_inf_parity() -> TestResult {
    let g = gpu();
    let (rows, cols) = (5, 257);
    let mut x = vec![-100.0_f32; rows * cols];
    x[256] = 42.0;
    x[cols + 7] = 5.5;
    x[cols + 200] = 5.5;
    for c in 0..cols {
        x[2 * cols + c] = -50.0 - c as f32;
    }
    x[2 * cols + 131] = -0.25;
    x[3 * cols] = 1.0;
    x[4 * cols + 31] = 9.0;
    x[4 * cols + 159] = 9.0;

    let (xb, ob) = (g.buf(&x)?, g.alloc_u32(rows)?);
    g.exec(|batch| g.ops.argmax_f32(batch, xb.sl(), ob.sl(), rows, cols))?;
    assert_eq!(ob.read_vec::<u32>(0, rows)?, vec![256, 7, 131, 0, 31]);
    Ok(())
}

#[test]
fn metal_e2e_qmatmul_group_size_32_no_bias_and_linear_wrapper_parity() -> TestResult {
    let g = gpu();
    let (k, n, gs) = (96, 53, 32);
    let num_groups = k / gs;
    let wq: Vec<u8> = (0..(n * k)).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let scales: Vec<f32> = lcg_f32(n * num_groups, 1081, 0.04)
        .into_iter()
        .map(f32::abs)
        .collect();
    let zeros = lcg_f32(n * num_groups, 1082, 0.3);
    let w_dense: Vec<f32> = dequant_q8_f64(&wq, &scales, &zeros, n, k, gs)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let ql = AnyLinearF32::Quantized(QuantizedLinearF32 {
        wq: g.bytes_buf(&wq)?,
        scales: g.buf(&scales)?,
        zeros: g.buf(&zeros)?,
        bias: None,
        in_features: k,
        out_features: n,
        group_size: gs,
    });
    let dl = AnyLinearF32::Dense(LinearWeightF32 {
        weight: g.buf(&w_dense)?,
        bias: None,
        in_features: k,
        out_features: n,
    });
    assert_eq!((ql.in_features(), ql.out_features()), (k, n));
    assert_eq!((dl.in_features(), dl.out_features()), (k, n));
    for &m in &[1, 17] {
        let xb = g.buf(&lcg_f32(m * k, 1083 + m as u64, 1.0))?;
        let [y_q, y_d] = g.alloc_f32_n(m * n)?;
        g.exec(|batch| {
            g.ops.linear_f32(batch, xb.sl(), &ql, y_q.sl(), m);
            g.ops.linear_f32(batch, xb.sl(), &dl, y_d.sl(), m);
        })?;
        assert!(
            max_abs_diff(&read_f32(&y_q, m * n)?, &read_f32(&y_d, m * n)?) < 1e-4,
            "m={m}"
        );
    }
    Ok(())
}

// ============================================================================
// Group C: `MetalOps` GPT KV-Cache, Attention & BF16 CFM/WaveNet Kernels (6 tests)
// ============================================================================

#[test]
fn metal_e2e_kv_cache_write_and_sdpa_causal_kv_gqa_parity() -> TestResult {
    let g = gpu();
    let (max_seq, h_q, h_kv, hd) = (16, 6, 2, 48);
    let kv_stride = h_kv * hd;
    let (k_pre, v_pre, k_st, v_st, q) = (
        lcg_f32(7 * kv_stride, 1101, 0.5),
        lcg_f32(7 * kv_stride, 1102, 0.5),
        lcg_f32(3 * kv_stride, 1103, 0.5),
        lcg_f32(3 * kv_stride, 1104, 0.5),
        lcg_f32(3 * h_q * hd, 1105, 0.5),
    );
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let [k_cache, v_cache] = g.alloc_f32_n(max_seq * kv_stride)?;
    let (kpb, vpb, ksb, vsb, qb, outb) = (
        g.buf(&k_pre)?,
        g.buf(&v_pre)?,
        g.buf(&k_st)?,
        g.buf(&v_st)?,
        g.buf(&q)?,
        g.alloc_f32(q.len())?,
    );
    g.exec(|batch| {
        g.ops.kv_cache_write_f32(
            batch,
            kpb.sl(),
            vpb.sl(),
            k_cache.sl(),
            v_cache.sl(),
            7,
            kv_stride,
            0,
        );
        g.ops.kv_cache_write_f32(
            batch,
            ksb.sl(),
            vsb.sl(),
            k_cache.sl(),
            v_cache.sl(),
            3,
            kv_stride,
            7,
        );
        g.sdpa_causal(
            batch,
            (qb.sl(), k_cache.sl(), v_cache.sl(), outb.sl()),
            (3, 10, 7, h_q, h_kv, hd, scale),
        );
    })?;
    let (k_all, v_all) = ([k_pre, k_st].concat(), [v_pre, v_st].concat());
    assert_f32_close(
        &read_f32(&outb, q.len())?,
        &cpu_sdpa_causal_kv_f64(&q, &k_all, &v_all, (3, 10, 7, h_q, h_kv, hd, scale)),
        1e-5,
        "sdpa_causal_kv",
    );
    Ok(())
}

#[test]
fn metal_e2e_gpt_head_attn_weights_causal_softmax_and_rope_nonzero_offset() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, heads, hd, target_h) = (5, 11, 6, 4, 40, 2);
    let (q, k) = (
        lcg_f32(l_q * heads * hd, 1111, 0.5),
        lcg_f32(total_kv * heads * hd, 1112, 0.5),
    );
    let scale = 1.0_f32 / (hd as f32).sqrt();

    let (rb, rseq, rh, rhd, roff) = (2, 5, 3, 14, 13);
    let rx = lcg_f32(rb * rseq * rh * rhd, 1113, 1.0);
    let (half_d, max_pos) = (rhd / 2, roff + rseq);
    let mut cos_t = Vec::with_capacity(max_pos * half_d);
    let mut sin_t = Vec::with_capacity(max_pos * half_d);
    for pos in 0..max_pos {
        for p in 0..half_d {
            let ang = pos as f64 * 0.17 + p as f64 * 0.09;
            cos_t.push(ang.cos() as f32);
            sin_t.push(ang.sin() as f32);
        }
    }
    let (qb, kb, ab, rxb, cosb, sinb) = (
        g.buf(&q)?,
        g.buf(&k)?,
        g.alloc_f32(l_q * total_kv)?,
        g.buf(&rx)?,
        g.buf(&cos_t)?,
        g.buf(&sin_t)?,
    );
    g.exec(|batch| {
        g.ops.gpt_head_attn_weights_f32(
            batch,
            qb.sl(),
            kb.sl(),
            ab.sl(),
            l_q,
            total_kv,
            q_off,
            heads,
            hd,
            target_h,
            scale,
        );
        g.ops.rope_traditional_f32(
            batch,
            rxb.sl(),
            cosb.sl(),
            sinb.sl(),
            rb,
            rseq,
            rh,
            rhd,
            roff,
        );
    })?;
    let got_attn = read_f32(&ab, l_q * total_kv)?;
    for qi in 0..l_q {
        let max_k = (q_off + qi + 1).min(total_kv);
        let row = &got_attn[qi * total_kv..(qi + 1) * total_kv];
        assert!(row[max_k..].iter().all(|&v| v == 0.0));
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let scores: Vec<f64> = (0..max_k)
            .map(|ki| {
                (0..hd)
                    .map(|d| {
                        f64::from(q[(qi * heads + target_h) * hd + d])
                            * f64::from(k[(ki * heads + target_h) * hd + d])
                    })
                    .sum::<f64>()
                    * f64::from(scale)
            })
            .collect();
        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let esum: f64 = exps.iter().sum();
        for ki in 0..max_k {
            assert!((row[ki] - (exps[ki] / esum) as f32).abs() < 1e-5);
        }
    }
    let exp_rope = cpu_rope_traditional_f32(&rx, &cos_t, &sin_t, (rb, rseq, rh, rhd, roff));
    assert!(max_abs_diff(&read_f32(&rxb, rx.len())?, &exp_rope) < 1e-5);
    Ok(())
}

#[test]
fn metal_e2e_sdpa_full_f32_non64_and_tiled_d64_with_key_bias_gqa() -> TestResult {
    let g = gpu();
    for &(b, l_q, l_k, h_q, h_kv, hd) in &[(2, 5, 11, 4, 2, 40), (2, 13, 19, 6, 3, 64)] {
        let (q, k, v) = (
            lcg_f32(b * l_q * h_q * hd, 1121 + hd as u64, 0.5),
            lcg_f32(b * l_k * h_kv * hd, 1122 + hd as u64, 0.5),
            lcg_f32(b * l_k * h_kv * hd, 1123 + hd as u64, 0.5),
        );
        let mut key_bias = vec![0.0_f32; b * l_k];
        key_bias[2 * l_k - 3..2 * l_k].fill(-1e9);
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let (qb, kb, vb, bb, ob) = (
            g.buf(&q)?,
            g.buf(&k)?,
            g.buf(&v)?,
            g.buf(&key_bias)?,
            g.alloc_f32(q.len())?,
        );
        let dims = (b, l_q, l_k, h_q, h_kv, hd, scale);
        g.exec(|batch| {
            g.sdpa_full(
                batch,
                (qb.sl(), kb.sl(), vb.sl(), ob.sl()),
                Some(bb.sl()),
                dims,
            )
        })?;
        assert_f32_close(
            &read_f32(&ob, q.len())?,
            &cpu_sdpa_full_f64(&q, &k, &v, Some(&key_bias), None, dims),
            1e-5,
            &format!("hd={hd}"),
        );
    }
    Ok(())
}

#[test]
fn metal_e2e_rel_pos_attn_f32_transformer_xl_with_key_bias_parity() -> TestResult {
    let g = gpu();
    let (b, t, h, d) = (2, 11, 3, 48);
    let (q, k, v) = (
        lcg_f32(b * t * h * d, 1131, 0.5),
        lcg_f32(b * t * h * d, 1132, 0.5),
        lcg_f32(b * t * h * d, 1133, 0.5),
    );
    let (p, u, vb_pos) = (
        lcg_f32(t * h * d, 1134, 0.4),
        lcg_f32(h * d, 1135, 0.3),
        lcg_f32(h * d, 1136, 0.3),
    );
    let mut key_bias = vec![0.0_f32; b * t];
    key_bias[t - 1] = -1e9;
    let scale = 1.0_f32 / (d as f32).sqrt();
    let (qb, kb, vb, pb, ub, vbb, kbb, ob) = (
        g.buf(&q)?,
        g.buf(&k)?,
        g.buf(&v)?,
        g.buf(&p)?,
        g.buf(&u)?,
        g.buf(&vb_pos)?,
        g.buf(&key_bias)?,
        g.alloc_f32(q.len())?,
    );
    let dims = (b, t, h, d, scale);
    g.exec(|batch| {
        g.rel_pos(
            batch,
            (
                qb.sl(),
                kb.sl(),
                vb.sl(),
                pb.sl(),
                ub.sl(),
                vbb.sl(),
                ob.sl(),
            ),
            Some(kbb.sl()),
            dims,
        )
    })?;
    assert_f32_close(
        &read_f32(&ob, q.len())?,
        &cpu_rel_pos_attn_f64(&q, &k, &v, &p, &u, &vb_pos, Some(&key_bias), dims),
        1e-5,
        "rel_pos_attn",
    );
    Ok(())
}

#[test]
fn metal_e2e_bf16_conversion_copy_concat_add_scaled_swiglu_and_linear_parity() -> TestResult {
    let g = gpu();
    let (rows, dim_a, dim_b, n) = (13, 32, 32, 48);
    let k = dim_a + dim_b;
    let (a_f, b_f, w_f, bias_f) = (
        lcg_f32(rows * dim_a, 1141, 1.0),
        lcg_f32(rows * dim_b, 1142, 1.0),
        lcg_f32(n * k, 1143, 0.4),
        lcg_f32(n, 1144, 0.2),
    );
    let (af_b, bf_b, w_bf, bias_bf) = (
        g.buf(&a_f)?,
        g.buf(&b_f)?,
        g.buf(&to_bf16_bits(&w_f))?,
        g.buf(&to_bf16_bits(&bias_f))?,
    );
    let [a_bf, b_bf, a_cp, a_add, sw_bf] = g.alloc_u16_n(rows * dim_a)?;
    let (cat_bf, lin_bf, lin_f32) = (
        g.alloc_u16(rows * k)?,
        g.alloc_u16(rows * n)?,
        g.alloc_f32(rows * n)?,
    );
    g.run(|batch| {
        g.ops.f32_to_bf16(batch, af_b.sl(), a_bf.sl(), a_f.len())?;
        g.ops.f32_to_bf16(batch, bf_b.sl(), b_bf.sl(), b_f.len())?;
        g.ops.copy_bf16(batch, a_bf.sl(), a_cp.sl(), a_f.len());
        g.ops
            .add_scaled_bf16(batch, a_bf.sl(), b_bf.sl(), a_add.sl(), 0.5, a_f.len())?;
        g.ops
            .concat_last_dim_bf16(batch, a_bf.sl(), b_bf.sl(), cat_bf.sl(), rows, dim_a, dim_b);
        g.ops
            .swiglu_split_bf16(batch, cat_bf.sl(), sw_bf.sl(), rows, dim_a)?;
        g.ops.linear_bf16(
            batch,
            cat_bf.sl(),
            &w_bf,
            Some(&bias_bf),
            lin_bf.sl(),
            rows,
            k,
            n,
        )?;
        g.ops
            .bf16_to_f32(batch, lin_bf.sl(), lin_f32.sl(), rows * n)?;
        Ok(())
    })?;
    let (got_a, got_cp, got_b, got_add, got_sw) = (
        read_bf16_f32(&a_bf, a_f.len())?,
        read_bf16_f32(&a_cp, a_f.len())?,
        read_bf16_f32(&b_bf, b_f.len())?,
        read_bf16_f32(&a_add, a_f.len())?,
        read_bf16_f32(&sw_bf, rows * dim_a)?,
    );
    assert_eq!(got_a, got_cp);
    for i in 0..a_f.len() {
        assert!((got_add[i] - (got_a[i] + 0.5 * got_b[i])).abs() < 2e-2);
    }
    for r in 0..rows {
        for c in 0..dim_a {
            let (gv, u) = (
                f64::from(got_a[r * dim_a + c]),
                f64::from(got_b[r * dim_b + c]),
            );
            assert!((got_sw[r * dim_a + c] - (gv * sigmoid_f64(gv) * u) as f32).abs() < 2e-2);
        }
    }
    let cat_q: Vec<f32> = (0..rows)
        .flat_map(|r| {
            got_a[r * dim_a..(r + 1) * dim_a]
                .iter()
                .chain(&got_b[r * dim_b..(r + 1) * dim_b])
                .copied()
        })
        .collect();
    assert_f32_close(
        &read_f32(&lin_f32, rows * n)?,
        &cpu_matmul_f64(
            &cat_q,
            &from_bf16_bits(&to_bf16_bits(&w_f)),
            Some(&from_bf16_bits(&to_bf16_bits(&bias_f))),
            (rows, k, n),
        ),
        5e-2,
        "linear_bf16",
    );
    Ok(())
}

#[test]
fn metal_e2e_bf16_rmsnorm_adaln_wavenet_act_rs_add_and_im2col_1d_parity() -> TestResult {
    let g = gpu();
    let (rows, dim, eps) = (11, 37, 1e-5_f32);
    let (x_f, norm_w, wb_f32) = (
        lcg_f32(rows * dim, 1151, 1.5),
        lcg_f32(dim, 1152, 1.0),
        lcg_f32(2 * dim, 1153, 0.5),
    );
    let (acts_f, g_i, rs1_f, rs2_f, h0_f) = (
        lcg_f32(rows * 2 * dim, 1154, 1.5),
        lcg_f32(2 * dim, 1155, 0.4),
        lcg_f32(rows * 2 * dim, 1156, 0.5),
        lcg_f32(rows * 2 * dim, 1157, 0.5),
        lcg_f32(rows * dim, 1158, 0.5),
    );
    let (ib, t_in, t_out, c_in, k_sz, stride, dil, pad) = (2, 13, 6, 7, 3, 2, 2, 1i32);
    let ix_bits = to_bf16_bits(&lcg_f32(ib * t_in * c_in, 1159, 1.0));

    let (xb, nwb, wbb, acts_b, gi_b, rs1_b, rs2_b, h_b, ixb) = (
        g.buf(&to_bf16_bits(&x_f))?,
        g.buf(&norm_w)?,
        g.buf(&wb_f32)?,
        g.buf(&to_bf16_bits(&acts_f))?,
        g.buf(&g_i)?,
        g.buf(&to_bf16_bits(&rs1_f))?,
        g.buf(&to_bf16_bits(&rs2_f))?,
        g.buf(&to_bf16_bits(&h0_f))?,
        g.buf(&ix_bits)?,
    );
    let [adaln_out, wn_out, skip_b] = g.alloc_u16_n(rows * dim)?;
    let icol_b = g.alloc_u16(ib * t_out * k_sz * c_in)?;
    g.exec(|batch| {
        g.ops.rmsnorm_adaln_bf16(
            batch,
            xb.sl(),
            nwb.sl(),
            wbb.sl(),
            adaln_out.sl(),
            rows,
            dim,
            eps,
        );
        g.ops
            .wavenet_act_bf16(batch, acts_b.sl(), gi_b.sl(), wn_out.sl(), rows, dim);
        g.ops
            .wavenet_rs_add_bf16(batch, rs1_b.sl(), h_b.sl(), skip_b.sl(), rows, dim, true);
        g.ops
            .wavenet_rs_add_bf16(batch, rs2_b.sl(), h_b.sl(), skip_b.sl(), rows, dim, false);
        g.ops.im2col_1d_bf16(
            batch,
            ixb.sl(),
            icol_b.sl(),
            ib,
            t_in,
            t_out,
            c_in,
            k_sz,
            stride,
            dil,
            pad,
        );
    })?;

    let got_ada = read_bf16_f32(&adaln_out, rows * dim)?;
    let rms = cpu_rmsnorm_f64(
        &from_bf16_bits(&to_bf16_bits(&x_f)),
        Some(&norm_w),
        (rows, dim, eps),
    );
    let acts_q = from_bf16_bits(&to_bf16_bits(&acts_f));
    let (got_wn, got_h, got_skip) = (
        read_bf16_f32(&wn_out, rows * dim)?,
        read_bf16_f32(&h_b, rows * dim)?,
        read_bf16_f32(&skip_b, rows * dim)?,
    );
    let (h0_q, rs1_q, rs2_q) = (
        from_bf16_bits(&to_bf16_bits(&h0_f)),
        from_bf16_bits(&to_bf16_bits(&rs1_f)),
        from_bf16_bits(&to_bf16_bits(&rs2_f)),
    );
    for r in 0..rows {
        for c in 0..dim {
            let i = r * dim + c;
            assert!(
                (got_ada[i] - (rms[i] * f64::from(wb_f32[c]) + f64::from(wb_f32[dim + c])) as f32)
                    .abs()
                    < 3e-2
            );
            let a = f64::from(acts_q[r * 2 * dim + c]) + f64::from(g_i[c]);
            let b = f64::from(acts_q[r * 2 * dim + dim + c]) + f64::from(g_i[dim + c]);
            assert!(
                (got_wn[i] - (a.clamp(-20.0, 20.0).tanh() * sigmoid_f64(b)) as f32).abs() < 2e-2
            );
            assert!(
                (got_h[i] - (h0_q[i] + rs1_q[r * 2 * dim + c] + rs2_q[r * 2 * dim + c])).abs()
                    < 3e-2
            );
            assert!(
                (got_skip[i] - (rs1_q[r * 2 * dim + dim + c] + rs2_q[r * 2 * dim + dim + c])).abs()
                    < 3e-2
            );
        }
    }
    let got_col: Vec<u16> = icol_b.read_vec(0, ib * t_out * k_sz * c_in)?;
    for bi in 0..ib {
        for to in 0..t_out {
            for k in 0..k_sz {
                let ti = (to * stride + k * dil) as i32 - pad;
                for ci in 0..c_in {
                    let expected = if ti >= 0 && (ti as usize) < t_in {
                        ix_bits[(bi * t_in + ti as usize) * c_in + ci]
                    } else {
                        0
                    };
                    assert_eq!(
                        got_col[(bi * t_out + to) * (k_sz * c_in) + k * c_in + ci],
                        expected
                    );
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Group D: `AudioMetalOps` Convolutions, Pooling & BWE Kernels (5 tests)
// ============================================================================

#[test]
fn metal_e2e_conv1d_general_grouped_dilated_strided_and_im2col_1d_f32() -> TestResult {
    let g = gpu();
    let dims = (2, 23, 11, 15, 12, 5, 2, 2, 3i32, 3);
    let (b, t_in, t_out, c_in, c_out, k_sz, stride, dil, pad, groups) = dims;
    let (x, w, bias) = (
        lcg_f32(b * t_in * c_in, 1201, 0.8),
        lcg_f32(c_out * k_sz * (c_in / groups), 1202, 0.4),
        lcg_f32(c_out, 1203, 0.1),
    );
    let (xb, wb, bb, yb, col_b) = (
        g.buf(&x)?,
        g.buf(&w)?,
        g.buf(&bias)?,
        g.alloc_f32(b * t_out * c_out)?,
        g.alloc_f32(b * t_out * k_sz * c_in)?,
    );
    g.exec(|batch| {
        g.conv1d(batch, (xb.sl(), wb.sl(), yb.sl()), Some(bb.sl()), dims);
        g.audio.im2col_1d_f32(
            batch,
            xb.sl(),
            col_b.sl(),
            b,
            t_in,
            t_out,
            c_in,
            k_sz,
            stride,
            dil,
            pad,
        );
    })?;
    assert_f32_close(
        &read_f32(&yb, b * t_out * c_out)?,
        &cpu_conv1d_f64(&x, &w, Some(&bias), dims),
        1e-4,
        "conv1d grouped",
    );
    assert_eq!(
        read_f32(&col_b, b * t_out * k_sz * c_in)?,
        cpu_im2col_1d_f32(&x, (b, t_in, t_out, c_in, k_sz, stride, dil, pad))
    );
    Ok(())
}

#[test]
fn metal_e2e_conv_transpose1d_general_and_tiled_with_left_skip_parity() -> TestResult {
    let g = gpu();
    for &dims in &[(2, 9, 25, 2, 7, 11, 7, 3), (2, 11, 40, 3, 24, 20, 8, 4)] {
        let (b, t_in, t_out, _, c_in, c_out, k_sz, _) = dims;
        let (x, w, bias) = (
            lcg_f32(b * t_in * c_in, 1211 + c_in as u64, 0.7),
            lcg_f32(c_out * k_sz * c_in, 1212 + c_in as u64, 0.3),
            lcg_f32(c_out, 1213 + c_in as u64, 0.15),
        );
        let (xb, wb, bb, yb) = (
            g.buf(&x)?,
            g.buf(&w)?,
            g.buf(&bias)?,
            g.alloc_f32(b * t_out * c_out)?,
        );
        g.exec(|batch| g.conv_tr1d(batch, (xb.sl(), wb.sl(), yb.sl()), Some(bb.sl()), dims))?;
        assert_f32_close(
            &read_f32(&yb, b * t_out * c_out)?,
            &cpu_conv_transpose1d_f64(&x, &w, Some(&bias), dims),
            1e-4,
            &format!("c_in={c_in} c_out={c_out}"),
        );
    }
    Ok(())
}

#[test]
fn metal_e2e_conv2d_f32_nhwc_strided_padded_and_fcm_flatten_parity() -> TestResult {
    let g = gpu();
    let (b, hi, wi, ho, wo, ci, co, kh, kw, sh, sw, ph, pw) =
        (2, 11, 13, 6, 13, 5, 7, 3, 5, 2, 1, 1i32, 2i32);
    let (fb, fh, ft, fc) = (2, 5, 11, 7);
    let (x, w, bias, fsrc) = (
        lcg_f32(b * hi * wi * ci, 1221, 0.8),
        lcg_f32(co * kh * kw * ci, 1222, 0.4),
        lcg_f32(co, 1223, 0.1),
        lcg_f32(fb * fh * ft * fc, 1224, 1.0),
    );
    let (xb, wb, bb, yb, fsrc_b, fdst_b) = (
        g.buf(&x)?,
        g.buf(&w)?,
        g.buf(&bias)?,
        g.alloc_f32(b * ho * wo * co)?,
        g.buf(&fsrc)?,
        g.alloc_f32(fsrc.len())?,
    );
    g.exec(|batch| {
        g.conv2d(
            batch,
            (xb.sl(), wb.sl(), yb.sl()),
            Some(bb.sl()),
            (b, hi, wi, ho, wo, ci, co, kh, kw, sh, sw, ph, pw),
        );
        g.audio
            .fcm_flatten_f32(batch, fsrc_b.sl(), fdst_b.sl(), fb, fh, ft, fc);
    })?;
    let got_y = read_f32(&yb, b * ho * wo * co)?;
    for bi in 0..b {
        for r in 0..ho {
            for col in 0..wo {
                for oc in 0..co {
                    let mut acc = f64::from(bias[oc]);
                    for ky in 0..kh {
                        let y_in = (r * sh + ky) as i32 - ph;
                        if y_in < 0 || (y_in as usize) >= hi {
                            continue;
                        }
                        for kx in 0..kw {
                            let x_in = (col * sw + kx) as i32 - pw;
                            if x_in < 0 || (x_in as usize) >= wi {
                                continue;
                            }
                            for ic in 0..ci {
                                acc += f64::from(
                                    x[((bi * hi + y_in as usize) * wi + x_in as usize) * ci + ic],
                                ) * f64::from(w[((oc * kh + ky) * kw + kx) * ci + ic]);
                            }
                        }
                    }
                    assert!(
                        (got_y[((bi * ho + r) * wo + col) * co + oc] - acc as f32).abs() < 1e-4
                    );
                }
            }
        }
    }
    let got_fcm = read_f32(&fdst_b, fsrc.len())?;
    for bi in 0..fb {
        for ti in 0..ft {
            for c in 0..fc {
                for h in 0..fh {
                    assert_eq!(
                        got_fcm[(bi * ft + ti) * (fc * fh) + c * fh + h],
                        fsrc[((bi * fh + h) * ft + ti) * fc + c]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_campplus_context_pool_and_stats_pool_ddof1_parity() -> TestResult {
    let g = gpu();
    let (b, time, ch, seg_len) = (2, 23, 19, 7);
    let (x, x1) = (lcg_f32(b * time * ch, 1231, 2.0), lcg_f32(ch, 1232, 2.0));
    let (xb, x1b, ctx_out, stats_out, stats1_out) = (
        g.buf(&x)?,
        g.buf(&x1)?,
        g.alloc_f32(x.len())?,
        g.alloc_f32(b * 2 * ch)?,
        g.alloc_f32(2 * ch)?,
    );
    g.exec(|batch| {
        g.audio
            .campplus_context_pool_f32(batch, xb.sl(), ctx_out.sl(), b, time, ch, seg_len);
        g.audio
            .stats_pool_ddof1_f32(batch, xb.sl(), stats_out.sl(), b, time, ch);
        g.audio
            .stats_pool_ddof1_f32(batch, x1b.sl(), stats1_out.sl(), 1, 1, ch);
    })?;
    let (got_ctx, got_st, got_st1) = (
        read_f32(&ctx_out, x.len())?,
        read_f32(&stats_out, b * 2 * ch)?,
        read_f32(&stats1_out, 2 * ch)?,
    );
    for bi in 0..b {
        for ci in 0..ch {
            let gmean: f64 = (0..time)
                .map(|t| f64::from(x[(bi * time + t) * ch + ci]))
                .sum::<f64>()
                / time as f64;
            let var_ddof1: f64 = (0..time)
                .map(|t| (f64::from(x[(bi * time + t) * ch + ci]) - gmean).powi(2))
                .sum::<f64>()
                / (time - 1) as f64;
            assert!((got_st[bi * 2 * ch + ci] - gmean as f32).abs() < 1e-5);
            assert!((got_st[bi * 2 * ch + ch + ci] - var_ddof1.sqrt() as f32).abs() < 1e-5);
            for seg_start in (0..time).step_by(seg_len) {
                let seg_end = (seg_start + seg_len).min(time);
                let smean: f64 = (seg_start..seg_end)
                    .map(|t| f64::from(x[(bi * time + t) * ch + ci]))
                    .sum::<f64>()
                    / (seg_end - seg_start) as f64;
                for t in seg_start..seg_end {
                    assert!(
                        (got_ctx[(bi * time + t) * ch + ci] - (gmean + smean) as f32).abs() < 1e-5
                    );
                }
            }
        }
    }
    for ci in 0..ch {
        assert!((got_st1[ci] - x1[ci]).abs() < 1e-6);
        assert!(got_st1[ch + ci].abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn metal_e2e_bwe_spec_head_f32_mag_clamping_and_phase_parity() -> TestResult {
    let g = gpu();
    let (frames, bins, mag_ceil) = (13, 37, 50.0_f32);
    let mut inp = lcg_f32(frames * 2 * bins, 1241, 6.0);
    inp[0] = 35.0;
    inp[1] = -10.0;
    let in_b = g.buf(&inp)?;
    let [re_b, im_b] = g.alloc_f32_n(frames * bins)?;
    g.exec(|batch| {
        g.audio.bwe_spec_head_f32(
            batch,
            in_b.sl(),
            re_b.sl(),
            im_b.sl(),
            frames,
            bins,
            mag_ceil,
        )
    })?;
    let (got_re, got_im) = (
        read_f32(&re_b, frames * bins)?,
        read_f32(&im_b, frames * bins)?,
    );
    for t in 0..frames {
        for k in 0..bins {
            let (log_mag, phase) = (inp[t * 2 * bins + k], inp[t * 2 * bins + bins + k]);
            let mag = (log_mag.min(20.0)).exp().min(mag_ceil);
            assert!((got_re[t * bins + k] - mag * phase.cos()).abs() < 1e-4);
            assert!((got_im[t * bins + k] - mag * phase.sin()).abs() < 1e-4);
        }
    }
    Ok(())
}

// ============================================================================
// Group E: `AsrMetalOps` FP16 & FP32 Kernels + Loader/Arena/Bounds (4 tests)
// ============================================================================

#[test]
fn metal_e2e_asr_f16_cast_gemv_layernorm_elem_argmax_split_mask_im2col_bmm() -> TestResult {
    let g = gpu();
    let (k, n, rows, cols) = (53, 29, 7, 37);
    let (x_f, w_h, bias) = (
        lcg_f32(k, 1301, 0.8),
        to_f16_vec(&lcg_f32(n * k, 1302, 0.5)),
        lcg_f32(n, 1303, 0.2),
    );
    let (ln_x, ln_w, ln_b) = (
        to_f16_vec(&lcg_f32(rows * cols, 1304, 1.5)),
        lcg_f32(cols, 1305, 1.0),
        lcg_f32(cols, 1306, 0.2),
    );
    let s3_x = to_f16_vec(&lcg_f32(rows * 3 * 11, 1307, 1.0));
    let mask_u8 = [1_u8, 0, 1, 0, 1, 1, 0];
    let (bmm_a, bmm_b) = (
        to_f16_vec(&lcg_f32(2 * 5 * 7, 1308, 0.7)),
        to_f16_vec(&lcg_f32(2 * 7 * 9, 1309, 0.7)),
    );

    let (xf_b, xh_b, xrt_b, wh_b, bb, yh_b) = (
        g.buf(&x_f)?,
        g.alloc_u16(k)?,
        g.alloc_f32(k)?,
        g.buf(&w_h)?,
        g.buf(&bias)?,
        g.alloc_u16(n)?,
    );
    let (ln_xb, ln_wb, ln_bb, arg_b) = (
        g.buf(&ln_x)?,
        g.buf(&ln_w)?,
        g.buf(&ln_b)?,
        g.alloc_u32(rows)?,
    );
    let [ln_yb, e_add, e_mul, e_sc, e_sig] = g.alloc_u16_n(rows * cols)?;
    let (s3_xb, mask_b, im2_b, bmm_ab, bmm_bb, bmm_cb) = (
        g.buf(&s3_x)?,
        g.bytes_buf(&mask_u8)?,
        g.alloc_u16(rows * 3 * 11)?,
        g.buf(&bmm_a)?,
        g.buf(&bmm_b)?,
        g.alloc_u16(2 * 5 * 9)?,
    );
    let [sa, sb, sc, s2_a, s2_b, masked_b] = g.alloc_u16_n(rows * 11)?;

    g.exec(|batch| {
        g.asr.f32_to_f16(batch, xf_b.sl(), xh_b.sl(), k);
        g.asr.f16_to_f32(batch, xh_b.sl(), xrt_b.sl(), k);
        g.asr.matmul_f16(
            batch,
            xh_b.sl(),
            wh_b.sl(),
            Some(bb.sl()),
            yh_b.sl(),
            1,
            k,
            n,
        );
        g.asr.layernorm_f16(
            batch,
            ln_xb.sl(),
            ln_wb.sl(),
            ln_bb.sl(),
            ln_yb.sl(),
            rows,
            cols,
            1e-5,
        );
        for (rhs, out, op, scale) in [
            (Some(ln_yb.sl()), &e_add, ElemF16Op::Add, 1.0),
            (Some(ln_yb.sl()), &e_mul, ElemF16Op::Mul, 1.0),
            (None, &e_sc, ElemF16Op::Scale, 0.5),
            (None, &e_sig, ElemF16Op::Sigmoid, 1.0),
        ] {
            g.asr
                .elem_f16(batch, ln_xb.sl(), rhs, out.sl(), rows * cols, op, scale);
        }
        g.asr.argmax_f16(batch, ln_xb.sl(), arg_b.sl(), rows, cols);
        g.asr
            .split_3_f16(batch, s3_xb.sl(), sa.sl(), sb.sl(), sc.sl(), rows, 11);
        g.asr
            .split_2_f16(batch, s3_xb.sl(), s2_a.sl(), s2_b.sl(), rows, 11);
        g.asr
            .mask_frames_f16(batch, sa.sl(), mask_b.sl(), masked_b.sl(), rows, 11);
        g.asr.im2col_k3_f16(batch, sa.sl(), im2_b.sl(), 1, rows, 11);
        g.asr
            .batched_bmm_nn_f16(batch, bmm_ab.sl(), bmm_bb.sl(), bmm_cb.sl(), 2, 5, 7, 9);
    })?;

    let exp_rt: Vec<f32> = x_f.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    assert_eq!(read_f32(&xrt_b, k)?, exp_rt);
    assert_f32_close(
        &read_f16_f32(&yh_b, n)?,
        &cpu_matmul_f64(&exp_rt, &from_f16_vec(&w_h), Some(&bias), (1, k, n)),
        2e-2,
        "asr matmul_f16",
    );

    let got_ln = read_f16_f32(&ln_yb, rows * cols)?;
    assert_f32_close(
        &got_ln,
        &cpu_layernorm_f64(
            &from_f16_vec(&ln_x),
            Some(&ln_w),
            Some(&ln_b),
            (rows, cols, 1e-5),
        ),
        1e-2,
        "asr ln_f16",
    );
    let (got_add, got_mul, got_sc, got_sig) = (
        read_f16_f32(&e_add, rows * cols)?,
        read_f16_f32(&e_mul, rows * cols)?,
        read_f16_f32(&e_sc, rows * cols)?,
        read_f16_f32(&e_sig, rows * cols)?,
    );
    assert_eq!(
        arg_b.read_vec::<u32>(0, rows)?,
        cpu_argmax_rows(&from_f16_vec(&ln_x), rows, cols)
    );
    for i in 0..(rows * cols) {
        let (xv, yv) = (ln_x[i].to_f32(), got_ln[i]);
        assert!((got_add[i] - (xv + yv)).abs() < 1e-2);
        assert!((got_mul[i] - (xv * yv)).abs() < 2e-2);
        assert!((got_sc[i] - xv * 0.5).abs() < 1e-2);
        assert!((got_sig[i] - sigmoid_f64(f64::from(xv)) as f32).abs() < 1e-2);
    }
    assert_asr_split_mask_im2col(
        &s3_x,
        &sa.read_vec::<f16>(0, rows * 11)?,
        &sb.read_vec::<f16>(0, rows * 11)?,
        &sc.read_vec::<f16>(0, rows * 11)?,
        &s2_a.read_vec::<f16>(0, rows * 11)?,
        &s2_b.read_vec::<f16>(0, rows * 11)?,
        &masked_b.read_vec::<f16>(0, rows * 11)?,
        &im2_b.read_vec::<f16>(0, rows * 3 * 11)?,
        &mask_u8,
        rows,
        11,
        f16::from_f32(0.0),
    );
    assert_f32_close(
        &read_f16_f32(&bmm_cb, 2 * 5 * 9)?,
        &cpu_bmm_nn_f64(&from_f16_vec(&bmm_a), &from_f16_vec(&bmm_b), (2, 5, 7, 9)),
        2e-2,
        "asr bmm_f16",
    );
    Ok(())
}

#[test]
fn metal_e2e_asr_f16_and_f32_sdpa_fsmn_ctc_and_f32_helpers_parity() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, h, d, scale) = (2, 5, 7, 3, 16, 1.0_f32 / 4.0);
    let (q_f, k_f, v_f) = (
        lcg_f32(b * l_q * h * d, 1311, 0.5),
        lcg_f32(b * l_k * h * d, 1312, 0.5),
        lcg_f32(b * l_k * h * d, 1313, 0.5),
    );
    let km = [1_u8, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0];
    let (ft, fc, fk, fpad) = (13, 17, 11, 5i32);
    let (fx, fw) = (lcg_f32(ft * fc, 1314, 0.6), lcg_f32(fc * fk, 1315, 0.2));
    let (cb, total_t, tag_f, vocab) = (2, 9, 4, 131);
    let text_t = total_t - tag_f;
    let logits_f = lcg_f32(cb * total_t * vocab, 1316, 2.0);
    let cols = [0_u32, 17, 130, 999];
    let (f3_x, fbmm_a, fbmm_b) = (
        lcg_f32(5 * 3 * 7, 1317, 1.0),
        lcg_f32(2 * 3 * 5, 1318, 0.7),
        lcg_f32(2 * 5 * 4, 1319, 0.7),
    );
    let fm_u8 = [1_u8, 0, 1, 0, 1];

    let (qfb, kfb, vfb, qhb, khb, vhb, kmb, of_sdpa, oh_sdpa) = (
        g.buf(&q_f)?,
        g.buf(&k_f)?,
        g.buf(&v_f)?,
        g.buf(&to_f16_vec(&q_f))?,
        g.buf(&to_f16_vec(&k_f))?,
        g.buf(&to_f16_vec(&v_f))?,
        g.bytes_buf(&km)?,
        g.alloc_f32(q_f.len())?,
        g.alloc_u16(q_f.len())?,
    );
    let (fxb, fwb, fxhb, fwhb, fy_f32, fy_f16) = (
        g.buf(&fx)?,
        g.buf(&fw)?,
        g.buf(&to_f16_vec(&fx))?,
        g.buf(&to_f16_vec(&fw))?,
        g.alloc_f32(fx.len())?,
        g.alloc_u16(fx.len())?,
    );
    let (lfb, lhb, colb) = (
        g.buf(&logits_f)?,
        g.buf(&to_f16_vec(&logits_f))?,
        g.buf(&cols)?,
    );
    let [ctc_f32, ctc_f16] = g.alloc_f32_n(cb * text_t * cols.len())?;
    let (f3_xb, fmb, fim_out, fbmm_ab, fbmm_bb, fbmm_cb, farg_out) = (
        g.buf(&f3_x)?,
        g.bytes_buf(&fm_u8)?,
        g.alloc_f32(105)?,
        g.buf(&fbmm_a)?,
        g.buf(&fbmm_b)?,
        g.alloc_f32(24)?,
        g.alloc_u32(5)?,
    );
    let [f3a, f3b, f3c, f2a, f2b, fm_out] = g.alloc_f32_n(35)?;

    g.exec(|batch| {
        let sd = (b, l_q, l_k, h, d, scale);
        g.asr_sdpa(
            batch,
            (qfb.sl(), kfb.sl(), vfb.sl(), of_sdpa.sl()),
            Some(kmb.sl()),
            sd,
            false,
        );
        g.asr_sdpa(
            batch,
            (qhb.sl(), khb.sl(), vhb.sl(), oh_sdpa.sl()),
            Some(kmb.sl()),
            sd,
            true,
        );
        g.asr.dw_conv1d_fsmn_f32(
            batch,
            fxb.sl(),
            fwb.sl(),
            fy_f32.sl(),
            1,
            ft,
            fc,
            fk,
            fpad,
            true,
        );
        g.asr.dw_conv1d_fsmn_f16(
            batch,
            fxhb.sl(),
            fwhb.sl(),
            fy_f16.sl(),
            1,
            ft,
            fc,
            fk,
            fpad,
            true,
        );
        let cd = (cb, total_t, tag_f, vocab, cols.len());
        g.asr_ctc(batch, (lfb.sl(), colb.sl(), ctc_f32.sl()), cd, false);
        g.asr_ctc(batch, (lhb.sl(), colb.sl(), ctc_f16.sl()), cd, true);
        g.asr
            .split_3_f32(batch, f3_xb.sl(), f3a.sl(), f3b.sl(), f3c.sl(), 5, 7);
        g.asr
            .split_2_f32(batch, f3_xb.sl(), f2a.sl(), f2b.sl(), 5, 7);
        g.asr
            .mask_frames_f32(batch, f3a.sl(), fmb.sl(), fm_out.sl(), 5, 7);
        g.asr.im2col_k3_f32(batch, f3a.sl(), fim_out.sl(), 1, 5, 7);
        g.asr
            .batched_bmm_nn_f32(batch, fbmm_ab.sl(), fbmm_bb.sl(), fbmm_cb.sl(), 2, 3, 5, 4);
        g.asr.argmax_f32(batch, f3a.sl(), farg_out.sl(), 5, 7);
    })?;

    let g_sdpa_f32 = read_f32(&of_sdpa, q_f.len())?;
    assert!(max_abs_diff(&g_sdpa_f32, &read_f16_f32(&oh_sdpa, q_f.len())?) < 1e-2);
    assert_f32_close(
        &g_sdpa_f32,
        &cpu_sdpa_full_f64(
            &q_f,
            &k_f,
            &v_f,
            None,
            Some(&km),
            (b, l_q, l_k, h, h, d, scale),
        ),
        1e-5,
        "asr sdpa_f32",
    );

    let fsmn_ref: Vec<f64> = cpu_dw_conv1d_f64(&fx, &fw, None, (1, ft, ft, fc, fk, 1, 1, fpad))
        .into_iter()
        .zip(&fx)
        .map(|(conv, &res)| conv + f64::from(res))
        .collect();
    assert_f32_close(&read_f32(&fy_f32, fx.len())?, &fsmn_ref, 1e-5, "fsmn_f32");
    assert_f32_close(
        &read_f16_f32(&fy_f16, fx.len())?,
        &fsmn_ref,
        1e-2,
        "fsmn_f16",
    );

    let (g_ctc32, g_ctc16) = (
        read_f32(&ctc_f32, cb * text_t * cols.len())?,
        read_f32(&ctc_f16, cb * text_t * cols.len())?,
    );
    for bi in 0..cb {
        for tt in 0..text_t {
            let row = &logits_f
                [(bi * total_t + tag_f + tt) * vocab..(bi * total_t + tag_f + tt + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = f64::from(mx)
                + row
                    .iter()
                    .map(|&v| f64::from(v - mx).exp())
                    .sum::<f64>()
                    .ln();
            for (j, &cid) in cols.iter().enumerate() {
                let idx = (bi * text_t + tt) * cols.len() + j;
                if (cid as usize) < vocab {
                    let exp = (f64::from(row[cid as usize]) - lse) as f32;
                    assert!((g_ctc32[idx] - exp).abs() < 1e-4);
                    assert!((g_ctc16[idx] - exp).abs() < 2e-2);
                } else {
                    assert!(g_ctc32[idx].is_infinite() && g_ctc32[idx].is_sign_negative());
                    assert!(g_ctc16[idx].is_infinite() && g_ctc16[idx].is_sign_negative());
                }
            }
        }
    }

    let g_f3a = read_f32(&f3a, 35)?;
    assert_asr_split_mask_im2col(
        &f3_x,
        &g_f3a,
        &read_f32(&f3b, 35)?,
        &read_f32(&f3c, 35)?,
        &read_f32(&f2a, 35)?,
        &read_f32(&f2b, 35)?,
        &read_f32(&fm_out, 35)?,
        &read_f32(&fim_out, 105)?,
        &fm_u8,
        5,
        7,
        0.0_f32,
    );
    assert_eq!(
        farg_out.read_vec::<u32>(0, 5)?,
        cpu_argmax_rows(&g_f3a, 5, 7)
    );
    assert_f32_close(
        &read_f32(&fbmm_cb, 24)?,
        &cpu_bmm_nn_f64(&fbmm_a, &fbmm_b, (2, 3, 5, 4)),
        1e-5,
        "asr bmm_f32",
    );
    Ok(())
}

#[test]
fn metal_e2e_safetensors_reader_multi_dtype_quantized_and_layout_transposes() -> TestResult {
    let g = gpu();
    let dir = tempfile::tempdir()?;
    let st_path = dir.path().join("weights.safetensors");

    let w_f32_b = f32_to_bytes(&(0..24).map(|i| i as f32 * 0.25).collect::<Vec<_>>());
    let b_bf16: Vec<u8> = (0..4)
        .flat_map(|i| bf16::from_f32(i as f32 * 0.5).to_le_bytes())
        .collect();
    let v_f16: Vec<u8> = (0..6)
        .flat_map(|i| f16::from_f32(i as f32 - 2.0).to_le_bytes())
        .collect();
    let q_u32: Vec<u8> = (0..16_u32).flat_map(u32::to_le_bytes).collect();
    let (q_scales, q_zeros) = (f32_to_bytes(&[0.1_f32; 8]), f32_to_bytes(&[-0.2_f32; 8]));

    std::fs::write(
        &st_path,
        safetensors::serialize(
            vec![
                (
                    "dense.weight",
                    TensorView::new(Dtype::F32, vec![4, 6], &w_f32_b)?,
                ),
                (
                    "dense.bias",
                    TensorView::new(Dtype::BF16, vec![4], &b_bf16)?,
                ),
                ("vec_f16", TensorView::new(Dtype::F16, vec![6], &v_f16)?),
                (
                    "quant.weight",
                    TensorView::new(Dtype::U32, vec![4, 4], &q_u32)?,
                ),
                (
                    "quant.scales",
                    TensorView::new(Dtype::F32, vec![4, 2], &q_scales)?,
                ),
                (
                    "quant.biases",
                    TensorView::new(Dtype::F32, vec![4, 2], &q_zeros)?,
                ),
            ],
            None,
        )?,
    )?;

    let reader = SafetensorsReader::open_file(&st_path)?;
    assert_eq!(
        (
            reader.len(),
            reader.is_empty(),
            reader.contains("dense.weight")
        ),
        (6, false, true)
    );
    assert_eq!(
        reader.tensor_info("vec_f16").map(|i| i.dtype),
        Some("F16".to_owned())
    );

    let mut res = g.ctx.new_residency_set(8)?;
    assert!(matches!(
        reader.load_linear_f32("dense", 4, 6, true, &g.ctx, Some(&mut res))?,
        AnyLinearF32::Dense(_)
    ));
    match reader.load_linear_f32("quant", 4, 16, false, &g.ctx, Some(&mut res))? {
        AnyLinearF32::Quantized(q) => assert_eq!(q.group_size, 8),
        AnyLinearF32::Dense(_) => return Err("expected quantized linear".into()),
    }
    assert!(matches!(
        reader.load_f32_buffer_shaped("dense.weight", &[6, 4], &g.ctx, None),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_f32_vec("nonexistent"),
        Err(MetalError::Safetensors(_))
    ));
    assert_eq!(
        reader.load_f32_vec("vec_f16")?,
        (vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], vec![6])
    );

    let c1d_src: Vec<f32> = (0..30).map(|i| i as f32).collect();
    let c1d_dst = transpose_conv1d_oik_to_oki(&c1d_src, 2, 3, 5);
    for o in 0..2 {
        for i in 0..3 {
            for k in 0..5 {
                assert_eq!(c1d_dst[(o * 5 + k) * 3 + i], c1d_src[(o * 3 + i) * 5 + k]);
            }
        }
    }
    let ct_src: Vec<f32> = (0..30).map(|i| i as f32).collect();
    let ct_dst = transpose_conv_transpose1d_iok_to_oki(&ct_src, 3, 2, 5);
    for i in 0..3 {
        for o in 0..2 {
            for k in 0..5 {
                assert_eq!(ct_dst[(o * 5 + k) * 3 + i], ct_src[(i * 2 + o) * 5 + k]);
            }
        }
    }
    let c2d_src: Vec<f32> = (0..48).map(|i| i as f32).collect();
    let c2d_dst = transpose_conv2d_oihw_to_ohwi(&c2d_src, 2, 3, 2, 4);
    for o in 0..2 {
        for i in 0..3 {
            for h in 0..2 {
                for w in 0..4 {
                    assert_eq!(
                        c2d_dst[((o * 2 + h) * 4 + w) * 3 + i],
                        c2d_src[((o * 3 + i) * 2 + h) * 4 + w]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_zero_sized_dispatches_scratch_arena_residency_and_error_guards() -> TestResult {
    let g = gpu();
    assert!(matches!(
        g.ctx
            .pipeline("definitely_nonexistent_kernel_xyz")
            .map_err(MetalError::from),
        Err(MetalError::MissingKernel(_))
    ));
    assert_eq!(MetalContext::new_metal2()?.tier(), MetalTier::Metal2Compat);
    assert_eq!(MetalContext::new_metal3()?.tier(), MetalTier::Metal3);

    let arena = ScratchArena::new(&g.ctx, 1024)?;
    let s1 = arena.alloc_f32(16)?;
    assert!(arena.alloc_f32(1024).is_err());
    arena.reset();
    let s2 = arena.alloc_f32(16)?;

    let mut res = g.ctx.new_residency_set(4)?;
    let buf = g.alloc(64)?;
    res.add_buffer(&buf);
    g.ctx.attach_residency_set(&mut res);
    g.ctx.detach_residency_set(&mut res);

    g.exec(|batch| {
        g.ops.matmul_f32(batch, s1, s2, None, buf.sl(), 0, 16, 16);
        g.ops.layernorm_f32(batch, s1, None, None, s2, 0, 16, 1e-5);
        g.ops.unary_act_f32(batch, s1, s2, 0, UnaryAct::Silu);
        g.ops
            .binary_f32(batch, s1, s2, buf.sl(), 0, BinaryOp::Add, 1.0);
        g.audio
            .conv1d_f32(batch, s1, s2, None, buf.sl(), 0, 4, 4, 4, 4, 3, 1, 1, 1, 1);
        g.audio
            .kaiser_act1d_f32(batch, s1, s2, s2, s2, s2, s2, buf.sl(), 0, 4, 4);
        g.asr
            .sensevoice_ctc_emissions_f32(batch, s1, s2, buf.sl(), 1, 4, 4, 10, 2);
    })
}
