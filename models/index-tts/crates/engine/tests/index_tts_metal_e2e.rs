//! Strictly orthogonal end-to-end macOS Metal kernel & runtime tests for
//! `index-tts-metal-runtime` (Domain D31 of `clade:VP-50`).
//!
//! Zero overlap with `kernel_parity.rs`: exercises every remaining public kernel in
//! `MetalOps`, `AudioMetalOps`, `AsrMetalOps`, `SafetensorsReader`, `ScratchArena`,
//! and `MetalContext` across prime/odd dimensions against pure-Rust FP64/FP32 CPU
//! references. Whole file is gated for macOS non-CUDA builds.

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use tensa_index_tts::metal_runtime::{
    AsrMetalOps, AudioMetalOps, LinearWeightF32, MetalContext, MetalError, MetalOps, MetalTier,
    QuantizedLinearF32, SafetensorsReader, ScratchArena,
    asr_ops::ElemF16Op,
    loader::{
        AnyLinearF32, transpose_conv_transpose1d_iok_to_oki, transpose_conv1d_oik_to_oki,
        transpose_conv2d_oihw_to_ohwi,
    },
    ops::{BinaryOp, GatedSplitMode, UnaryAct},
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn lcg_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
        out.push(u * scale);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn to_bf16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect()
}

fn from_bf16_bits(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn mish_f64(x: f64) -> f64 {
    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    x * sp.clamp(-20.0, 20.0).tanh()
}

fn erf_as_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

// ============================================================================
// Group A: `MetalOps` Normalization, Activation & Elementwise Kernels (7 tests)
// ============================================================================

#[test]
fn metal_e2e_groupnorm1_f32_with_and_without_mish_prime_dims() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (b, time, ch, eps) = (3usize, 19usize, 23usize, 1e-5_f32);
    let x = lcg_f32(b * time * ch, 1001, 2.0);
    let w = lcg_f32(ch, 1002, 1.0);
    let bias = lcg_f32(ch, 1003, 0.5);

    let xb = ctx.buffer_from_slice(&x)?;
    let wb = ctx.buffer_from_slice(&w)?;
    let bb = ctx.buffer_from_slice(&bias)?;
    let y_plain = ctx.alloc_buffer(x.len() * 4)?;
    let y_mish = ctx.alloc_buffer(x.len() * 4)?;

    let batch = ctx.begin_batch()?;
    ops.groupnorm1_f32(
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        bb.as_slice(),
        y_plain.as_slice(),
        b,
        time,
        ch,
        eps,
        false,
    );
    ops.groupnorm1_f32(
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        bb.as_slice(),
        y_mish.as_slice(),
        b,
        time,
        ch,
        eps,
        true,
    );
    batch.commit_and_wait()?;

    let got_plain: Vec<f32> = y_plain.read_vec(0, x.len())?;
    let got_mish: Vec<f32> = y_mish.read_vec(0, x.len())?;

    let mut exp_plain = vec![0.0_f32; x.len()];
    let mut exp_mish = vec![0.0_f32; x.len()];
    let total = time * ch;
    for bi in 0..b {
        let slice = &x[bi * total..(bi + 1) * total];
        let mean: f64 = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / total as f64;
        let var: f64 = slice
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / total as f64;
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        for i in 0..total {
            let c = i % ch;
            let v = (f64::from(slice[i]) - mean) * inv_std * f64::from(w[c]) + f64::from(bias[c]);
            exp_plain[bi * total + i] = v as f32;
            exp_mish[bi * total + i] = mish_f64(v) as f32;
        }
    }
    assert!(max_abs_diff(&got_plain, &exp_plain) < 1e-4);
    assert!(max_abs_diff(&got_mish, &exp_mish) < 1e-4);
    Ok(())
}

#[test]
fn metal_e2e_eval_batchnorm_and_l2_norm_prime_dims() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (rows, cols) = (17usize, 37usize);
    let mut x = lcg_f32(rows * cols, 1011, 2.0);
    // Make the last row near-zero to exercise the L2 `max(norm, eps)` floor.
    for v in &mut x[(rows - 1) * cols..] {
        *v = 0.0;
    }
    let scale = lcg_f32(cols, 1012, 1.5);
    let shift = lcg_f32(cols, 1013, 0.4);
    let eps = 1e-6_f32;

    let xb = ctx.buffer_from_slice(&x)?;
    let sb = ctx.buffer_from_slice(&scale)?;
    let hb = ctx.buffer_from_slice(&shift)?;
    let y_bn = ctx.alloc_buffer(x.len() * 4)?;
    let y_bn_relu = ctx.alloc_buffer(x.len() * 4)?;
    let y_l2 = ctx.alloc_buffer(x.len() * 4)?;

    let batch = ctx.begin_batch()?;
    ops.eval_batchnorm_f32(
        &batch,
        xb.as_slice(),
        sb.as_slice(),
        hb.as_slice(),
        y_bn.as_slice(),
        rows,
        cols,
        false,
    );
    ops.eval_batchnorm_f32(
        &batch,
        xb.as_slice(),
        sb.as_slice(),
        hb.as_slice(),
        y_bn_relu.as_slice(),
        rows,
        cols,
        true,
    );
    ops.l2_norm_f32(&batch, xb.as_slice(), y_l2.as_slice(), rows, cols, eps);
    batch.commit_and_wait()?;

    let got_bn: Vec<f32> = y_bn.read_vec(0, x.len())?;
    let got_bn_relu: Vec<f32> = y_bn_relu.read_vec(0, x.len())?;
    let got_l2: Vec<f32> = y_l2.read_vec(0, x.len())?;

    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let norm = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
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
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (rows, cols, eps) = (13usize, 71usize, 1e-5_f32);
    let x = lcg_f32(rows * cols, 1021, 3.0);
    let w = lcg_f32(cols, 1022, 1.0);

    let xb = ctx.buffer_from_slice(&x)?;
    let wb = ctx.buffer_from_slice(&w)?;
    let y_rms_no_w = ctx.alloc_buffer(x.len() * 4)?;
    let y_rms_w = ctx.alloc_buffer(x.len() * 4)?;
    let y_ln_no_aff = ctx.alloc_buffer(x.len() * 4)?;

    let batch = ctx.begin_batch()?;
    ops.rmsnorm_f32(
        &batch,
        xb.as_slice(),
        None,
        y_rms_no_w.as_slice(),
        rows,
        cols,
        eps,
    );
    ops.rmsnorm_f32(
        &batch,
        xb.as_slice(),
        Some(wb.as_slice()),
        y_rms_w.as_slice(),
        rows,
        cols,
        eps,
    );
    ops.layernorm_f32(
        &batch,
        xb.as_slice(),
        None,
        None,
        y_ln_no_aff.as_slice(),
        rows,
        cols,
        eps,
    );
    batch.commit_and_wait()?;

    let got_rms_no_w: Vec<f32> = y_rms_no_w.read_vec(0, x.len())?;
    let got_rms_w: Vec<f32> = y_rms_w.read_vec(0, x.len())?;
    let got_ln: Vec<f32> = y_ln_no_aff.read_vec(0, x.len())?;

    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
        let var: f64 = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / cols as f64;
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        let ms: f64 = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / cols as f64;
        let inv_rms = 1.0 / (ms + f64::from(eps)).sqrt();
        for c in 0..cols {
            let idx = r * cols + c;
            let rms0 = f64::from(row[c]) * inv_rms;
            assert!((got_rms_no_w[idx] - rms0 as f32).abs() < 1e-5);
            assert!((got_rms_w[idx] - (rms0 * f64::from(w[c])) as f32).abs() < 1e-5);
            assert!((got_ln[idx] - ((f64::from(row[c]) - mean) * inv_std) as f32).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_all_eight_unary_activations_and_clip_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let mut x = lcg_f32(137, 1031, 6.0);
    // Include boundary values: extreme +/-25, 0, sub-floor 1e-8.
    x[0] = -25.0;
    x[1] = 25.0;
    x[2] = 0.0;
    x[3] = 1e-8;
    x[4] = -1e-4;

    let xb = ctx.buffer_from_slice(&x)?;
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
    let mut outs = Vec::with_capacity(acts.len());
    for _ in &acts {
        outs.push(ctx.alloc_buffer(x.len() * 4)?);
    }
    let clip_out = ctx.alloc_buffer(x.len() * 4)?;

    let batch = ctx.begin_batch()?;
    for (act, buf) in acts.iter().zip(&outs) {
        ops.unary_act_f32(&batch, xb.as_slice(), buf.as_slice(), x.len(), *act);
    }
    ops.clip_f32(
        &batch,
        xb.as_slice(),
        clip_out.as_slice(),
        x.len(),
        -1.75,
        2.25,
    );
    batch.commit_and_wait()?;

    for (act, buf) in acts.iter().zip(&outs) {
        let got: Vec<f32> = buf.read_vec(0, x.len())?;
        let exp: Vec<f32> = x
            .iter()
            .map(|&v| {
                let vf = f64::from(v);
                match act {
                    UnaryAct::GeluExact => {
                        (0.5 * vf * (1.0 + erf_as_f64(vf * std::f64::consts::FRAC_1_SQRT_2))) as f32
                    }
                    UnaryAct::GeluApprox => {
                        let inner = 0.797_884_560_802_865_4 * (vf + 0.044_715 * vf * vf * vf);
                        (0.5 * vf * (1.0 + inner.clamp(-20.0, 20.0).tanh())) as f32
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
        let err = max_abs_diff(&got, &exp);
        assert!(err < 1e-4, "act={act:?} max_abs_diff={err}");
    }

    let got_clip: Vec<f32> = clip_out.read_vec(0, x.len())?;
    let exp_clip: Vec<f32> = x.iter().map(|&v| v.clamp(-1.75, 2.25)).collect();
    assert_eq!(got_clip, exp_clip);
    Ok(())
}

#[test]
fn metal_e2e_all_four_gated_split_modes_and_split_swiglu_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (rows, dim) = (11usize, 29usize);
    let x = lcg_f32(rows * 2 * dim, 1041, 3.0);
    let gate = lcg_f32(rows * dim, 1042, 2.5);
    let up = lcg_f32(rows * dim, 1043, 2.5);

    let xb = ctx.buffer_from_slice(&x)?;
    let gb = ctx.buffer_from_slice(&gate)?;
    let ub = ctx.buffer_from_slice(&up)?;
    let modes = [
        GatedSplitMode::GluSigmoid,
        GatedSplitMode::GeGlu,
        GatedSplitMode::WaveNet,
        GatedSplitMode::SwiGlu,
    ];
    let mut outs = Vec::new();
    for _ in &modes {
        outs.push(ctx.alloc_buffer(rows * dim * 4)?);
    }
    let sw_out = ctx.alloc_buffer(rows * dim * 4)?;

    let batch = ctx.begin_batch()?;
    for (mode, buf) in modes.iter().zip(&outs) {
        ops.gated_split_f32(&batch, xb.as_slice(), buf.as_slice(), rows, dim, *mode);
    }
    ops.swiglu_f32(
        &batch,
        gb.as_slice(),
        ub.as_slice(),
        sw_out.as_slice(),
        rows * dim,
    );
    batch.commit_and_wait()?;

    for (mode, buf) in modes.iter().zip(&outs) {
        let got: Vec<f32> = buf.read_vec(0, rows * dim)?;
        let mut exp = vec![0.0_f32; rows * dim];
        for r in 0..rows {
            for c in 0..dim {
                let a = f64::from(x[r * 2 * dim + c]);
                let b = f64::from(x[r * 2 * dim + dim + c]);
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
        assert!(max_abs_diff(&got, &exp) < 1e-4, "mode={mode:?}");
    }

    let got_sw: Vec<f32> = sw_out.read_vec(0, rows * dim)?;
    let exp_sw: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (f64::from(g) * sigmoid_f64(f64::from(g)) * f64::from(u)) as f32)
        .collect();
    assert!(max_abs_diff(&got_sw, &exp_sw) < 1e-4);
    Ok(())
}

#[test]
fn metal_e2e_binary_affine_scalar_and_broadcast_ops_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (rows, cols) = (19usize, 43usize);
    let n = rows * cols;
    let a = lcg_f32(n, 1051, 2.0);
    let b = lcg_f32(n, 1052, 2.0);
    let col_v = lcg_f32(cols, 1053, 1.5);
    let row_m = lcg_f32(rows, 1054, 1.5);

    let ab = ctx.buffer_from_slice(&a)?;
    let bb = ctx.buffer_from_slice(&b)?;
    let cvb = ctx.buffer_from_slice(&col_v)?;
    let rmb = ctx.buffer_from_slice(&row_m)?;

    let y_add = ctx.alloc_buffer(n * 4)?;
    let y_sub = ctx.alloc_buffer(n * 4)?;
    let y_mul = ctx.alloc_buffer(n * 4)?;
    let y_scaled = ctx.alloc_buffer(n * 4)?;
    let y_aff = ctx.alloc_buffer(n * 4)?;
    let y_bc_add = ctx.alloc_buffer(n * 4)?;
    let y_bc_mul = ctx.alloc_buffer(n * 4)?;
    let y_br_mul = ctx.alloc_buffer(n * 4)?;

    let batch = ctx.begin_batch()?;
    ops.binary_f32(
        &batch,
        ab.as_slice(),
        bb.as_slice(),
        y_add.as_slice(),
        n,
        BinaryOp::Add,
        0.0,
    );
    ops.binary_f32(
        &batch,
        ab.as_slice(),
        bb.as_slice(),
        y_sub.as_slice(),
        n,
        BinaryOp::Sub,
        0.0,
    );
    ops.binary_f32(
        &batch,
        ab.as_slice(),
        bb.as_slice(),
        y_mul.as_slice(),
        n,
        BinaryOp::Mul,
        0.0,
    );
    ops.binary_f32(
        &batch,
        ab.as_slice(),
        bb.as_slice(),
        y_scaled.as_slice(),
        n,
        BinaryOp::AddScaled,
        -0.35,
    );
    ops.affine_scalar_f32(&batch, ab.as_slice(), y_aff.as_slice(), n, 2.25, -0.75);
    ops.broadcast_col_f32(
        &batch,
        ab.as_slice(),
        cvb.as_slice(),
        y_bc_add.as_slice(),
        rows,
        cols,
        false,
    );
    ops.broadcast_col_f32(
        &batch,
        ab.as_slice(),
        cvb.as_slice(),
        y_bc_mul.as_slice(),
        rows,
        cols,
        true,
    );
    ops.broadcast_row_mul_f32(
        &batch,
        ab.as_slice(),
        rmb.as_slice(),
        y_br_mul.as_slice(),
        rows,
        cols,
    );
    batch.commit_and_wait()?;

    let g_add: Vec<f32> = y_add.read_vec(0, n)?;
    let g_sub: Vec<f32> = y_sub.read_vec(0, n)?;
    let g_mul: Vec<f32> = y_mul.read_vec(0, n)?;
    let g_sc: Vec<f32> = y_scaled.read_vec(0, n)?;
    let g_aff: Vec<f32> = y_aff.read_vec(0, n)?;
    let g_bca: Vec<f32> = y_bc_add.read_vec(0, n)?;
    let g_bcm: Vec<f32> = y_bc_mul.read_vec(0, n)?;
    let g_brm: Vec<f32> = y_br_mul.read_vec(0, n)?;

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
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (b, time, ch) = (2usize, 13usize, 37usize);
    let x = lcg_f32(b * time * ch, 1061, 1.5);
    let res = lcg_f32(b * time * ch, 1062, 1.5);
    let scale = lcg_f32(b * ch, 1063, 0.5);
    let shift = lcg_f32(b * ch, 1064, 0.5);
    let gate = lcg_f32(b * ch, 1065, 0.8);

    let xb = ctx.buffer_from_slice(&x)?;
    let rb = ctx.buffer_from_slice(&res)?;
    let sb = ctx.buffer_from_slice(&scale)?;
    let shb = ctx.buffer_from_slice(&shift)?;
    let gb = ctx.buffer_from_slice(&gate)?;
    let y_ada = ctx.alloc_buffer(x.len() * 4)?;
    let y_gr = ctx.alloc_buffer(x.len() * 4)?;

    // Also test in-place `cfm_cfg_euler_step_f32` on prime count=211.
    let n_euler = 211usize;
    let x0 = lcg_f32(n_euler, 1066, 1.0);
    let vc = lcg_f32(n_euler, 1067, 1.0);
    let vu = lcg_f32(n_euler, 1068, 1.0);
    let (dt, cfg_rate) = (0.04_f32, 0.7_f32);
    let exb = ctx.buffer_from_slice(&x0)?;
    let vcb = ctx.buffer_from_slice(&vc)?;
    let vub = ctx.buffer_from_slice(&vu)?;

    let batch = ctx.begin_batch()?;
    ops.adaln_modulate_f32(
        &batch,
        xb.as_slice(),
        sb.as_slice(),
        shb.as_slice(),
        y_ada.as_slice(),
        b,
        time,
        ch,
    );
    ops.gated_residual_f32(
        &batch,
        rb.as_slice(),
        xb.as_slice(),
        gb.as_slice(),
        y_gr.as_slice(),
        b,
        time,
        ch,
    );
    ops.cfm_cfg_euler_step_f32(
        &batch,
        exb.as_slice(),
        vcb.as_slice(),
        vub.as_slice(),
        n_euler,
        dt,
        cfg_rate,
    );
    batch.commit_and_wait()?;

    let g_ada: Vec<f32> = y_ada.read_vec(0, x.len())?;
    let g_gr: Vec<f32> = y_gr.read_vec(0, x.len())?;
    for bi in 0..b {
        for ti in 0..time {
            for ci in 0..ch {
                let idx = (bi * time + ti) * ch + ci;
                let bc = bi * ch + ci;
                assert!((g_ada[idx] - (x[idx] * (1.0 + scale[bc]) + shift[bc])).abs() < 1e-5);
                assert!((g_gr[idx] - (res[idx] + gate[bc] * x[idx])).abs() < 1e-5);
            }
        }
    }

    let g_euler: Vec<f32> = exb.read_vec(0, n_euler)?;
    for i in 0..n_euler {
        let exp = x0[i] + dt * ((1.0 + cfg_rate) * vc[i] - cfg_rate * vu[i]);
        assert!((g_euler[i] - exp).abs() < 1e-5);
    }
    Ok(())
}

// ============================================================================
// Group B: `MetalOps` Indexing, Shape, Reduction & Quantized Edge Cases (3 tests)
// ============================================================================

#[test]
fn metal_e2e_embedding_gather_concat_slice_repeat_transpose_copy_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    // 1. embedding_gather_f32 with negative & out-of-vocab IDs clamping to 0.
    let (vocab, dim) = (17usize, 13usize);
    let table = lcg_f32(vocab * dim, 1071, 2.0);
    let ids = [0_i32, 5, 16, -3, 99, 2];
    let tb = ctx.buffer_from_slice(&table)?;
    let ib = ctx.buffer_from_slice(&ids)?;
    let emb_out = ctx.alloc_buffer(ids.len() * dim * 4)?;

    // 2. concat_last_dim, slice_last_dim, repeat_2x (interleave & stack), transpose_2d, copy.
    let (rows, ca, cb) = (7usize, 11usize, 13usize);
    let a = lcg_f32(rows * ca, 1072, 1.0);
    let b = lcg_f32(rows * cb, 1073, 1.0);
    let ab = ctx.buffer_from_slice(&a)?;
    let bb = ctx.buffer_from_slice(&b)?;
    let cat_b = ctx.alloc_buffer(rows * (ca + cb) * 4)?;
    let sl_b = ctx.alloc_buffer(rows * 9 * 4)?;
    let rep_i = ctx.alloc_buffer(2 * rows * ca * 4)?;
    let rep_s = ctx.alloc_buffer(2 * rows * ca * 4)?;
    let tr_b = ctx.alloc_buffer(ca * rows * 4)?;
    let cp_b = ctx.alloc_buffer(rows * ca * 4)?;

    let batch = ctx.begin_batch()?;
    ops.embedding_gather_f32(
        &batch,
        tb.as_slice(),
        ib.as_slice(),
        emb_out.as_slice(),
        ids.len(),
        dim,
        vocab,
    );
    ops.concat_last_dim_f32(
        &batch,
        ab.as_slice(),
        bb.as_slice(),
        cat_b.as_slice(),
        rows,
        ca,
        cb,
    );
    ops.slice_last_dim_f32(
        &batch,
        cat_b.as_slice(),
        sl_b.as_slice(),
        rows,
        ca + cb,
        5,
        9,
    );
    ops.repeat_2x_f32(&batch, ab.as_slice(), rep_i.as_slice(), rows, ca, true);
    ops.repeat_2x_f32(&batch, ab.as_slice(), rep_s.as_slice(), rows, ca, false);
    ops.transpose_2d_f32(&batch, ab.as_slice(), tr_b.as_slice(), rows, ca);
    ops.copy_f32(&batch, ab.as_slice(), cp_b.as_slice(), rows * ca);
    batch.commit_and_wait()?;

    let got_emb: Vec<f32> = emb_out.read_vec(0, ids.len() * dim)?;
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

    let got_cat: Vec<f32> = cat_b.read_vec(0, rows * (ca + cb))?;
    let got_sl: Vec<f32> = sl_b.read_vec(0, rows * 9)?;
    let got_ri: Vec<f32> = rep_i.read_vec(0, 2 * rows * ca)?;
    let got_rs: Vec<f32> = rep_s.read_vec(0, 2 * rows * ca)?;
    let got_tr: Vec<f32> = tr_b.read_vec(0, ca * rows)?;
    let got_cp: Vec<f32> = cp_b.read_vec(0, rows * ca)?;

    assert_eq!(got_cp, a);
    for r in 0..rows {
        assert_eq!(
            &got_cat[r * (ca + cb)..r * (ca + cb) + ca],
            &a[r * ca..(r + 1) * ca]
        );
        assert_eq!(
            &got_cat[r * (ca + cb) + ca..(r + 1) * (ca + cb)],
            &b[r * cb..(r + 1) * cb]
        );
        assert_eq!(
            &got_sl[r * 9..(r + 1) * 9],
            &got_cat[r * (ca + cb) + 5..r * (ca + cb) + 14]
        );
        assert_eq!(
            &got_ri[(2 * r) * ca..(2 * r + 1) * ca],
            &a[r * ca..(r + 1) * ca]
        );
        assert_eq!(
            &got_ri[(2 * r + 1) * ca..(2 * r + 2) * ca],
            &a[r * ca..(r + 1) * ca]
        );
        assert_eq!(&got_rs[r * ca..(r + 1) * ca], &a[r * ca..(r + 1) * ca]);
        assert_eq!(
            &got_rs[(rows + r) * ca..(rows + r + 1) * ca],
            &a[r * ca..(r + 1) * ca]
        );
        for c in 0..ca {
            assert_eq!(got_tr[c * rows + r], a[r * ca + c]);
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_argmax_f32_tie_breaking_and_neg_inf_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (rows, cols) = (5usize, 257usize);
    let mut x = vec![-100.0_f32; rows * cols];
    // Row 0: unique peak at last column (256).
    x[256] = 42.0;
    // Row 1: exact tie at cols 7 and 200 -> lowest index (7) must win.
    x[cols + 7] = 5.5;
    x[cols + 200] = 5.5;
    // Row 2: all negative values, peak at col 131.
    for c in 0..cols {
        x[2 * cols + c] = -50.0 - (c as f32);
    }
    x[2 * cols + 131] = -0.25;
    // Row 3: peak at col 0.
    x[3 * cols] = 1.0;
    // Row 4: tie across warp boundaries (col 31 and col 159).
    x[4 * cols + 31] = 9.0;
    x[4 * cols + 159] = 9.0;

    let xb = ctx.buffer_from_slice(&x)?;
    let ob = ctx.alloc_buffer(rows * 4)?;
    let batch = ctx.begin_batch()?;
    ops.argmax_f32(&batch, xb.as_slice(), ob.as_slice(), rows, cols);
    batch.commit_and_wait()?;

    let got: Vec<u32> = ob.read_vec(0, rows)?;
    assert_eq!(got, vec![256, 7, 131, 0, 31]);
    Ok(())
}

#[test]
fn metal_e2e_qmatmul_group_size_32_no_bias_and_linear_wrapper_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    // Test group_size=32, bias=None, odd N=53, both M=1 (GEMV) and M=17 (GEMM),
    // and dispatch via `AnyLinearF32::Quantized` and `AnyLinearF32::Dense`.
    let (k, n, gs) = (96usize, 53usize, 32usize);
    let num_groups = k / gs;
    let wq: Vec<u8> = (0..(n * k)).map(|i| ((i * 37 + 11) % 256) as u8).collect();
    let scales: Vec<f32> = lcg_f32(n * num_groups, 1081, 0.04)
        .into_iter()
        .map(f32::abs)
        .collect();
    let zeros = lcg_f32(n * num_groups, 1082, 0.3);

    // Dequantize on CPU to build matching Dense reference linear too.
    let mut w_dense = vec![0.0_f32; n * k];
    for c in 0..n {
        for kk in 0..k {
            let g = kk / gs;
            w_dense[c * k + kk] =
                f32::from(wq[c * k + kk]) * scales[c * num_groups + g] + zeros[c * num_groups + g];
        }
    }

    let ql = AnyLinearF32::Quantized(QuantizedLinearF32 {
        wq: ctx.buffer_from_bytes(&wq)?,
        scales: ctx.buffer_from_slice(&scales)?,
        zeros: ctx.buffer_from_slice(&zeros)?,
        bias: None,
        in_features: k,
        out_features: n,
        group_size: gs,
    });
    let dl = AnyLinearF32::Dense(LinearWeightF32 {
        weight: ctx.buffer_from_slice(&w_dense)?,
        bias: None,
        in_features: k,
        out_features: n,
    });
    assert_eq!(ql.in_features(), k);
    assert_eq!(ql.out_features(), n);
    assert_eq!(dl.in_features(), k);
    assert_eq!(dl.out_features(), n);

    for &m in &[1usize, 17usize] {
        let x = lcg_f32(m * k, 1083 + m as u64, 1.0);
        let xb = ctx.buffer_from_slice(&x)?;
        let y_q = ctx.alloc_buffer(m * n * 4)?;
        let y_d = ctx.alloc_buffer(m * n * 4)?;
        let batch = ctx.begin_batch()?;
        ops.linear_f32(&batch, xb.as_slice(), &ql, y_q.as_slice(), m);
        ops.linear_f32(&batch, xb.as_slice(), &dl, y_d.as_slice(), m);
        batch.commit_and_wait()?;
        let gq: Vec<f32> = y_q.read_vec(0, m * n)?;
        let gd: Vec<f32> = y_d.read_vec(0, m * n)?;
        assert!(max_abs_diff(&gq, &gd) < 1e-4, "m={m}");
    }
    Ok(())
}

// ============================================================================
// Group C: `MetalOps` GPT KV-Cache, Attention & BF16 CFM/WaveNet Kernels (6 tests)
// ============================================================================

#[test]
fn metal_e2e_kv_cache_write_and_sdpa_causal_kv_gqa_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (max_seq, h_q, h_kv, hd) = (16usize, 6usize, 2usize, 48usize);
    let kv_stride = h_kv * hd;
    let k_prefill = lcg_f32(7 * kv_stride, 1101, 0.5);
    let v_prefill = lcg_f32(7 * kv_stride, 1102, 0.5);
    let k_step = lcg_f32(3 * kv_stride, 1103, 0.5);
    let v_step = lcg_f32(3 * kv_stride, 1104, 0.5);
    let q = lcg_f32(3 * h_q * hd, 1105, 0.5);
    let scale = 1.0_f32 / (hd as f32).sqrt();

    let k_cache = ctx.alloc_buffer(max_seq * kv_stride * 4)?;
    let v_cache = ctx.alloc_buffer(max_seq * kv_stride * 4)?;
    let kp_b = ctx.buffer_from_slice(&k_prefill)?;
    let vp_b = ctx.buffer_from_slice(&v_prefill)?;
    let ks_b = ctx.buffer_from_slice(&k_step)?;
    let vs_b = ctx.buffer_from_slice(&v_step)?;
    let q_b = ctx.buffer_from_slice(&q)?;
    let out_b = ctx.alloc_buffer(q.len() * 4)?;

    let batch = ctx.begin_batch()?;
    ops.kv_cache_write_f32(
        &batch,
        kp_b.as_slice(),
        vp_b.as_slice(),
        k_cache.as_slice(),
        v_cache.as_slice(),
        7,
        kv_stride,
        0,
    );
    ops.kv_cache_write_f32(
        &batch,
        ks_b.as_slice(),
        vs_b.as_slice(),
        k_cache.as_slice(),
        v_cache.as_slice(),
        3,
        kv_stride,
        7,
    );
    ops.sdpa_causal_kv_f32(
        &batch,
        q_b.as_slice(),
        k_cache.as_slice(),
        v_cache.as_slice(),
        out_b.as_slice(),
        3,
        10,
        7,
        h_q,
        h_kv,
        hd,
        scale,
    );
    batch.commit_and_wait()?;

    let got: Vec<f32> = out_b.read_vec(0, q.len())?;
    let mut k_all = k_prefill;
    k_all.extend_from_slice(&k_step);
    let mut v_all = v_prefill;
    v_all.extend_from_slice(&v_step);

    let mut exp = vec![0.0_f32; q.len()];
    for qi in 0..3 {
        let max_k = (7 + qi + 1).min(10);
        for h in 0..h_q {
            let kvh = h / (h_q / h_kv);
            let mut scores = vec![0.0_f64; max_k];
            let mut mx = f64::NEG_INFINITY;
            for ki in 0..max_k {
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q[(qi * h_q + h) * hd + d])
                        * f64::from(k_all[(ki * h_kv + kvh) * hd + d]);
                }
                let s = dot * f64::from(scale);
                scores[ki] = s;
                mx = mx.max(s);
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for ki in 0..max_k {
                    acc += (exps[ki] / sum) * f64::from(v_all[(ki * h_kv + kvh) * hd + d]);
                }
                exp[(qi * h_q + h) * hd + d] = acc as f32;
            }
        }
    }
    assert!(max_abs_diff(&got, &exp) < 1e-5);
    Ok(())
}

#[test]
fn metal_e2e_gpt_head_attn_weights_causal_softmax_and_rope_nonzero_offset() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (l_q, total_kv, q_off, heads, hd, target_h) =
        (5usize, 11usize, 6usize, 4usize, 40usize, 2usize);
    let q = lcg_f32(l_q * heads * hd, 1111, 0.5);
    let k = lcg_f32(total_kv * heads * hd, 1112, 0.5);
    let scale = 1.0_f32 / (hd as f32).sqrt();

    let qb = ctx.buffer_from_slice(&q)?;
    let kb = ctx.buffer_from_slice(&k)?;
    let ab = ctx.alloc_buffer(l_q * total_kv * 4)?;

    // Also test `rope_traditional_f32` with non-zero `pos_offset = 13`.
    let (rb, rseq, rh, rhd, roff) = (2usize, 5usize, 3usize, 14usize, 13usize);
    let rx = lcg_f32(rb * rseq * rh * rhd, 1113, 1.0);
    let half_d = rhd / 2;
    let max_pos = roff + rseq;
    let mut cos_t = Vec::with_capacity(max_pos * half_d);
    let mut sin_t = Vec::with_capacity(max_pos * half_d);
    for pos in 0..max_pos {
        for p in 0..half_d {
            let ang = (pos as f64) * 0.17 + (p as f64) * 0.09;
            cos_t.push(ang.cos() as f32);
            sin_t.push(ang.sin() as f32);
        }
    }
    let rxb = ctx.buffer_from_slice(&rx)?;
    let cosb = ctx.buffer_from_slice(&cos_t)?;
    let sinb = ctx.buffer_from_slice(&sin_t)?;

    let batch = ctx.begin_batch()?;
    ops.gpt_head_attn_weights_f32(
        &batch,
        qb.as_slice(),
        kb.as_slice(),
        ab.as_slice(),
        l_q,
        total_kv,
        q_off,
        heads,
        hd,
        target_h,
        scale,
    );
    ops.rope_traditional_f32(
        &batch,
        rxb.as_slice(),
        cosb.as_slice(),
        sinb.as_slice(),
        rb,
        rseq,
        rh,
        rhd,
        roff,
    );
    batch.commit_and_wait()?;

    let got_attn: Vec<f32> = ab.read_vec(0, l_q * total_kv)?;
    for qi in 0..l_q {
        let max_k = (q_off + qi + 1).min(total_kv);
        let row = &got_attn[qi * total_kv..(qi + 1) * total_kv];
        // Future keys are strictly 0.0.
        assert!(row[max_k..].iter().all(|&v| v == 0.0));
        // Softmax sums to 1.0.
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {qi} sum={sum}");

        // Compare against FP64 CPU reference.
        let mut scores = vec![0.0_f64; max_k];
        let mut mx = f64::NEG_INFINITY;
        for ki in 0..max_k {
            let mut dot = 0.0_f64;
            for d in 0..hd {
                dot += f64::from(q[(qi * heads + target_h) * hd + d])
                    * f64::from(k[(ki * heads + target_h) * hd + d]);
            }
            let s = dot * f64::from(scale);
            scores[ki] = s;
            mx = mx.max(s);
        }
        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let esum: f64 = exps.iter().sum();
        for ki in 0..max_k {
            assert!((row[ki] - (exps[ki] / esum) as f32).abs() < 1e-5);
        }
    }

    let got_rope: Vec<f32> = rxb.read_vec(0, rx.len())?;
    for bi in 0..rb {
        for l in 0..rseq {
            let pos = roff + l;
            for h in 0..rh {
                for p in 0..half_d {
                    let base = ((bi * rseq + l) * rh + h) * rhd + 2 * p;
                    let c = cos_t[pos * half_d + p];
                    let s = sin_t[pos * half_d + p];
                    let e0 = rx[base] * c - rx[base + 1] * s;
                    let e1 = rx[base] * s + rx[base + 1] * c;
                    assert!((got_rope[base] - e0).abs() < 1e-5);
                    assert!((got_rope[base + 1] - e1).abs() < 1e-5);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_sdpa_full_f32_non64_and_tiled_d64_with_key_bias_gqa() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    // Test BOTH untiled `sdpa_full_f32` (head_dim=40, l_q=5) AND tiled `sdpa_full_d64_f32`
    // (head_dim=64, l_q=13) with GQA + additive `key_bias`.
    for &(b, l_q, l_k, h_q, h_kv, hd) in &[
        (2usize, 5usize, 11usize, 4usize, 2usize, 40usize),
        (2, 13, 19, 6, 3, 64),
    ] {
        let q = lcg_f32(b * l_q * h_q * hd, 1121 + hd as u64, 0.5);
        let k = lcg_f32(b * l_k * h_kv * hd, 1122 + hd as u64, 0.5);
        let v = lcg_f32(b * l_k * h_kv * hd, 1123 + hd as u64, 0.5);
        let mut key_bias = vec![0.0_f32; b * l_k];
        // Mask tail keys for batch 1.
        for ki in (l_k - 3)..l_k {
            key_bias[l_k + ki] = -1e9;
        }
        let scale = 1.0_f32 / (hd as f32).sqrt();

        let qb = ctx.buffer_from_slice(&q)?;
        let kb = ctx.buffer_from_slice(&k)?;
        let vb = ctx.buffer_from_slice(&v)?;
        let bb = ctx.buffer_from_slice(&key_bias)?;
        let ob = ctx.alloc_buffer(q.len() * 4)?;

        let batch = ctx.begin_batch()?;
        ops.sdpa_full_f32(
            &batch,
            qb.as_slice(),
            kb.as_slice(),
            vb.as_slice(),
            Some(bb.as_slice()),
            ob.as_slice(),
            b,
            l_q,
            l_k,
            h_q,
            h_kv,
            hd,
            scale,
        );
        batch.commit_and_wait()?;
        let got: Vec<f32> = ob.read_vec(0, q.len())?;

        let mut exp = vec![0.0_f32; q.len()];
        for bi in 0..b {
            for qi in 0..l_q {
                for h in 0..h_q {
                    let kvh = h / (h_q / h_kv);
                    let mut scores = vec![0.0_f64; l_k];
                    let mut mx = f64::NEG_INFINITY;
                    for ki in 0..l_k {
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += f64::from(q[((bi * l_q + qi) * h_q + h) * hd + d])
                                * f64::from(k[((bi * l_k + ki) * h_kv + kvh) * hd + d]);
                        }
                        let s = dot * f64::from(scale) + f64::from(key_bias[bi * l_k + ki]);
                        scores[ki] = s;
                        mx = mx.max(s);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for ki in 0..l_k {
                            acc += (exps[ki] / sum)
                                * f64::from(v[((bi * l_k + ki) * h_kv + kvh) * hd + d]);
                        }
                        exp[((bi * l_q + qi) * h_q + h) * hd + d] = acc as f32;
                    }
                }
            }
        }
        assert!(max_abs_diff(&got, &exp) < 1e-5, "hd={hd}");
    }
    Ok(())
}

#[test]
fn metal_e2e_rel_pos_attn_f32_transformer_xl_with_key_bias_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (b, t, h, d) = (2usize, 11usize, 3usize, 48usize);
    let q = lcg_f32(b * t * h * d, 1131, 0.5);
    let k = lcg_f32(b * t * h * d, 1132, 0.5);
    let v = lcg_f32(b * t * h * d, 1133, 0.5);
    let p = lcg_f32(t * h * d, 1134, 0.4);
    let u = lcg_f32(h * d, 1135, 0.3);
    let vb_pos = lcg_f32(h * d, 1136, 0.3);
    let mut key_bias = vec![0.0_f32; b * t];
    key_bias[t - 1] = -1e9;
    let scale = 1.0_f32 / (d as f32).sqrt();

    let qb = ctx.buffer_from_slice(&q)?;
    let kb = ctx.buffer_from_slice(&k)?;
    let vb = ctx.buffer_from_slice(&v)?;
    let pb = ctx.buffer_from_slice(&p)?;
    let ub = ctx.buffer_from_slice(&u)?;
    let vbb = ctx.buffer_from_slice(&vb_pos)?;
    let kbb = ctx.buffer_from_slice(&key_bias)?;
    let ob = ctx.alloc_buffer(q.len() * 4)?;

    let batch = ctx.begin_batch()?;
    ops.rel_pos_attn_f32(
        &batch,
        qb.as_slice(),
        kb.as_slice(),
        vb.as_slice(),
        pb.as_slice(),
        ub.as_slice(),
        vbb.as_slice(),
        Some(kbb.as_slice()),
        ob.as_slice(),
        b,
        t,
        h,
        d,
        scale,
    );
    batch.commit_and_wait()?;
    let got: Vec<f32> = ob.read_vec(0, q.len())?;

    let mut exp = vec![0.0_f32; q.len()];
    for bi in 0..b {
        for qi in 0..t {
            for hi in 0..h {
                let mut scores = vec![0.0_f64; t];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..t {
                    let mut ac = 0.0_f64;
                    let mut bd = 0.0_f64;
                    for di in 0..d {
                        let qv = f64::from(q[((bi * t + qi) * h + hi) * d + di]);
                        let kv = f64::from(k[((bi * t + ki) * h + hi) * d + di]);
                        let pv = f64::from(p[(ki * h + hi) * d + di]);
                        ac += (qv + f64::from(u[hi * d + di])) * kv;
                        bd += (qv + f64::from(vb_pos[hi * d + di])) * pv;
                    }
                    let sc = (ac + bd) * f64::from(scale) + f64::from(key_bias[bi * t + ki]);
                    scores[ki] = sc;
                    mx = mx.max(sc);
                }
                let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..t {
                        acc += (exps[ki] / sum) * f64::from(v[((bi * t + ki) * h + hi) * d + di]);
                    }
                    exp[((bi * t + qi) * h + hi) * d + di] = acc as f32;
                }
            }
        }
    }
    assert!(max_abs_diff(&got, &exp) < 1e-5);
    Ok(())
}

#[test]
fn metal_e2e_bf16_conversion_copy_concat_add_scaled_swiglu_and_linear_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    let (rows, dim_a, dim_b) = (13usize, 32usize, 32usize);
    let k = dim_a + dim_b; // 64
    let n = 48usize;
    let a_f = lcg_f32(rows * dim_a, 1141, 1.0);
    let b_f = lcg_f32(rows * dim_b, 1142, 1.0);
    let w_f = lcg_f32(n * k, 1143, 0.4);
    let bias_f = lcg_f32(n, 1144, 0.2);

    let af_b = ctx.buffer_from_slice(&a_f)?;
    let bf_b = ctx.buffer_from_slice(&b_f)?;
    let a_bf = ctx.alloc_buffer(a_f.len() * 2)?;
    let b_bf = ctx.alloc_buffer(b_f.len() * 2)?;
    let a_cp = ctx.alloc_buffer(a_f.len() * 2)?;
    let a_add = ctx.alloc_buffer(a_f.len() * 2)?;
    let cat_bf = ctx.alloc_buffer(rows * k * 2)?;
    let sw_bf = ctx.alloc_buffer(rows * dim_a * 2)?;
    let lin_bf = ctx.alloc_buffer(rows * n * 2)?;
    let lin_f32 = ctx.alloc_buffer(rows * n * 4)?;
    let w_bf = ctx.buffer_from_slice(&to_bf16_bits(&w_f))?;
    let bias_bf = ctx.buffer_from_slice(&to_bf16_bits(&bias_f))?;

    let batch = ctx.begin_batch()?;
    ops.f32_to_bf16(&batch, af_b.as_slice(), a_bf.as_slice(), a_f.len())?;
    ops.f32_to_bf16(&batch, bf_b.as_slice(), b_bf.as_slice(), b_f.len())?;
    ops.copy_bf16(&batch, a_bf.as_slice(), a_cp.as_slice(), a_f.len());
    ops.add_scaled_bf16(
        &batch,
        a_bf.as_slice(),
        b_bf.as_slice(),
        a_add.as_slice(),
        0.5,
        a_f.len(),
    )?;
    ops.concat_last_dim_bf16(
        &batch,
        a_bf.as_slice(),
        b_bf.as_slice(),
        cat_bf.as_slice(),
        rows,
        dim_a,
        dim_b,
    );
    ops.swiglu_split_bf16(&batch, cat_bf.as_slice(), sw_bf.as_slice(), rows, dim_a)?;
    ops.linear_bf16(
        &batch,
        cat_bf.as_slice(),
        &w_bf,
        Some(&bias_bf),
        lin_bf.as_slice(),
        rows,
        k,
        n,
    )?;
    ops.bf16_to_f32(&batch, lin_bf.as_slice(), lin_f32.as_slice(), rows * n)?;
    batch.commit_and_wait()?;

    let got_a = from_bf16_bits(&a_bf.read_vec::<u16>(0, a_f.len())?);
    let got_cp = from_bf16_bits(&a_cp.read_vec::<u16>(0, a_f.len())?);
    let got_b = from_bf16_bits(&b_bf.read_vec::<u16>(0, b_f.len())?);
    let got_add = from_bf16_bits(&a_add.read_vec::<u16>(0, a_f.len())?);
    let got_sw = from_bf16_bits(&sw_bf.read_vec::<u16>(0, rows * dim_a)?);
    let got_lin: Vec<f32> = lin_f32.read_vec(0, rows * n)?;

    assert_eq!(got_a, got_cp);
    for i in 0..a_f.len() {
        assert!((got_add[i] - (got_a[i] + 0.5 * got_b[i])).abs() < 2e-2);
    }
    for r in 0..rows {
        for c in 0..dim_a {
            let g = f64::from(got_a[r * dim_a + c]);
            let u = f64::from(got_b[r * dim_b + c]);
            let exp = (g * sigmoid_f64(g) * u) as f32;
            assert!((got_sw[r * dim_a + c] - exp).abs() < 2e-2);
        }
    }

    let w_q = from_bf16_bits(&to_bf16_bits(&w_f));
    let bias_q = from_bf16_bits(&to_bf16_bits(&bias_f));
    for r in 0..rows {
        for col in 0..n {
            let mut acc = f64::from(bias_q[col]);
            for kk in 0..k {
                let xv = if kk < dim_a {
                    got_a[r * dim_a + kk]
                } else {
                    got_b[r * dim_b + (kk - dim_a)]
                };
                acc += f64::from(xv) * f64::from(w_q[col * k + kk]);
            }
            assert!((got_lin[r * n + col] - acc as f32).abs() < 5e-2);
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_bf16_rmsnorm_adaln_wavenet_act_rs_add_and_im2col_1d_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;

    // 1. rmsnorm_adaln_bf16
    let (rows, dim, eps) = (11usize, 37usize, 1e-5_f32);
    let x_f = lcg_f32(rows * dim, 1151, 1.5);
    let x_q = from_bf16_bits(&to_bf16_bits(&x_f));
    let norm_w = lcg_f32(dim, 1152, 1.0);
    let wb_f32 = lcg_f32(2 * dim, 1153, 0.5);
    let xb = ctx.buffer_from_slice(&to_bf16_bits(&x_f))?;
    let nwb = ctx.buffer_from_slice(&norm_w)?;
    let wbb = ctx.buffer_from_slice(&wb_f32)?;
    let adaln_out = ctx.alloc_buffer(rows * dim * 2)?;

    // 2. wavenet_act_bf16 & wavenet_rs_add_bf16 (is_first=true then is_first=false)
    let acts_f = lcg_f32(rows * 2 * dim, 1154, 1.5);
    let acts_q = from_bf16_bits(&to_bf16_bits(&acts_f));
    let g_i = lcg_f32(2 * dim, 1155, 0.4);
    let rs1_f = lcg_f32(rows * 2 * dim, 1156, 0.5);
    let rs2_f = lcg_f32(rows * 2 * dim, 1157, 0.5);
    let h0_f = lcg_f32(rows * dim, 1158, 0.5);
    let acts_b = ctx.buffer_from_slice(&to_bf16_bits(&acts_f))?;
    let gi_b = ctx.buffer_from_slice(&g_i)?;
    let wn_out = ctx.alloc_buffer(rows * dim * 2)?;
    let rs1_b = ctx.buffer_from_slice(&to_bf16_bits(&rs1_f))?;
    let rs2_b = ctx.buffer_from_slice(&to_bf16_bits(&rs2_f))?;
    let h_b = ctx.buffer_from_slice(&to_bf16_bits(&h0_f))?;
    let skip_b = ctx.alloc_buffer(rows * dim * 2)?;

    // 3. im2col_1d_bf16 with dilation=2, stride=2, pad_left=1
    let (ib, t_in, t_out, c_in, k_sz, stride, dil, pad) = (
        2usize, 13usize, 6usize, 7usize, 3usize, 2usize, 2usize, 1i32,
    );
    let ix_f = lcg_f32(ib * t_in * c_in, 1159, 1.0);
    let ix_bits = to_bf16_bits(&ix_f);
    let ixb = ctx.buffer_from_slice(&ix_bits)?;
    let icol_b = ctx.alloc_buffer(ib * t_out * k_sz * c_in * 2)?;

    let batch = ctx.begin_batch()?;
    ops.rmsnorm_adaln_bf16(
        &batch,
        xb.as_slice(),
        nwb.as_slice(),
        wbb.as_slice(),
        adaln_out.as_slice(),
        rows,
        dim,
        eps,
    );
    ops.wavenet_act_bf16(
        &batch,
        acts_b.as_slice(),
        gi_b.as_slice(),
        wn_out.as_slice(),
        rows,
        dim,
    );
    ops.wavenet_rs_add_bf16(
        &batch,
        rs1_b.as_slice(),
        h_b.as_slice(),
        skip_b.as_slice(),
        rows,
        dim,
        true,
    );
    ops.wavenet_rs_add_bf16(
        &batch,
        rs2_b.as_slice(),
        h_b.as_slice(),
        skip_b.as_slice(),
        rows,
        dim,
        false,
    );
    ops.im2col_1d_bf16(
        &batch,
        ixb.as_slice(),
        icol_b.as_slice(),
        ib,
        t_in,
        t_out,
        c_in,
        k_sz,
        stride,
        dil,
        pad,
    );
    batch.commit_and_wait()?;

    let got_ada = from_bf16_bits(&adaln_out.read_vec::<u16>(0, rows * dim)?);
    for r in 0..rows {
        let ms: f64 = x_q[r * dim..(r + 1) * dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / dim as f64;
        let inv_rms = 1.0 / (ms + f64::from(eps)).sqrt();
        for c in 0..dim {
            let v = f64::from(x_q[r * dim + c]) * inv_rms * f64::from(norm_w[c]);
            let exp = (v * f64::from(wb_f32[c]) + f64::from(wb_f32[dim + c])) as f32;
            assert!((got_ada[r * dim + c] - exp).abs() < 3e-2);
        }
    }

    let got_wn = from_bf16_bits(&wn_out.read_vec::<u16>(0, rows * dim)?);
    for r in 0..rows {
        for c in 0..dim {
            let a = f64::from(acts_q[r * 2 * dim + c]) + f64::from(g_i[c]);
            let b = f64::from(acts_q[r * 2 * dim + dim + c]) + f64::from(g_i[dim + c]);
            let exp = (a.clamp(-20.0, 20.0).tanh() * sigmoid_f64(b)) as f32;
            assert!((got_wn[r * dim + c] - exp).abs() < 2e-2);
        }
    }

    let got_h = from_bf16_bits(&h_b.read_vec::<u16>(0, rows * dim)?);
    let got_skip = from_bf16_bits(&skip_b.read_vec::<u16>(0, rows * dim)?);
    let h0_q = from_bf16_bits(&to_bf16_bits(&h0_f));
    let rs1_q = from_bf16_bits(&to_bf16_bits(&rs1_f));
    let rs2_q = from_bf16_bits(&to_bf16_bits(&rs2_f));
    for r in 0..rows {
        for c in 0..dim {
            let exp_h = h0_q[r * dim + c] + rs1_q[r * 2 * dim + c] + rs2_q[r * 2 * dim + c];
            let exp_s = rs1_q[r * 2 * dim + dim + c] + rs2_q[r * 2 * dim + dim + c];
            assert!((got_h[r * dim + c] - exp_h).abs() < 3e-2);
            assert!((got_skip[r * dim + c] - exp_s).abs() < 3e-2);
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
                    let idx = (bi * t_out + to) * (k_sz * c_in) + k * c_in + ci;
                    assert_eq!(got_col[idx], expected);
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
    let ctx = MetalContext::new()?;
    let audio = AudioMetalOps::new(&ctx)?;

    // Grouped (groups=3), strided (stride=2), dilated (dilation=2) -> hits `conv1d_general_f32`.
    let (b, t_in, t_out, c_in, c_out, k_sz, stride, dil, pad, groups) = (
        2usize, 23usize, 11usize, 15usize, 12usize, 5usize, 2usize, 2usize, 3i32, 3usize,
    );
    let c_in_g = c_in / groups;
    let c_out_g = c_out / groups;
    let x = lcg_f32(b * t_in * c_in, 1201, 0.8);
    let w = lcg_f32(c_out * k_sz * c_in_g, 1202, 0.4);
    let bias = lcg_f32(c_out, 1203, 0.1);

    let xb = ctx.buffer_from_slice(&x)?;
    let wb = ctx.buffer_from_slice(&w)?;
    let bb = ctx.buffer_from_slice(&bias)?;
    let yb = ctx.alloc_buffer(b * t_out * c_out * 4)?;
    let col_b = ctx.alloc_buffer(b * t_out * k_sz * c_in * 4)?;

    let batch = ctx.begin_batch()?;
    audio.conv1d_f32(
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        Some(bb.as_slice()),
        yb.as_slice(),
        b,
        t_in,
        t_out,
        c_in,
        c_out,
        k_sz,
        stride,
        dil,
        pad,
        groups,
    );
    audio.im2col_1d_f32(
        &batch,
        xb.as_slice(),
        col_b.as_slice(),
        b,
        t_in,
        t_out,
        c_in,
        k_sz,
        stride,
        dil,
        pad,
    );
    batch.commit_and_wait()?;

    let got_y: Vec<f32> = yb.read_vec(0, b * t_out * c_out)?;
    let got_col: Vec<f32> = col_b.read_vec(0, b * t_out * k_sz * c_in)?;

    for bi in 0..b {
        for to in 0..t_out {
            for co in 0..c_out {
                let g = co / c_out_g;
                let mut acc = f64::from(bias[co]);
                for k in 0..k_sz {
                    let ti = (to * stride + k * dil) as i32 - pad;
                    if ti >= 0 && (ti as usize) < t_in {
                        for ci in 0..c_in_g {
                            acc += f64::from(x[(bi * t_in + ti as usize) * c_in + g * c_in_g + ci])
                                * f64::from(w[(co * k_sz + k) * c_in_g + ci]);
                        }
                    }
                }
                assert!((got_y[(bi * t_out + to) * c_out + co] - acc as f32).abs() < 1e-4);
            }
            for k in 0..k_sz {
                let ti = (to * stride + k * dil) as i32 - pad;
                for ci in 0..c_in {
                    let exp = if ti >= 0 && (ti as usize) < t_in {
                        x[(bi * t_in + ti as usize) * c_in + ci]
                    } else {
                        0.0
                    };
                    assert_eq!(
                        got_col[(bi * t_out + to) * (k_sz * c_in) + k * c_in + ci],
                        exp
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_conv_transpose1d_general_and_tiled_with_left_skip_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let audio = AudioMetalOps::new(&ctx)?;

    // Case 1: untiled `conv_transpose1d_f32` (c_in < 16)
    // Case 2: tiled `conv_transpose1d_tiled_f32` (c_in >= 16, c_out >= 16)
    for &(b, t_in, t_out, left_skip, c_in, c_out, k_sz, stride) in &[
        (
            2usize, 9usize, 25usize, 2usize, 7usize, 11usize, 7usize, 3usize,
        ),
        (2, 11, 40, 3, 24, 20, 8, 4),
    ] {
        let x = lcg_f32(b * t_in * c_in, 1211 + c_in as u64, 0.7);
        let w = lcg_f32(c_out * k_sz * c_in, 1212 + c_in as u64, 0.3);
        let bias = lcg_f32(c_out, 1213 + c_in as u64, 0.15);

        let xb = ctx.buffer_from_slice(&x)?;
        let wb = ctx.buffer_from_slice(&w)?;
        let bb = ctx.buffer_from_slice(&bias)?;
        let yb = ctx.alloc_buffer(b * t_out * c_out * 4)?;

        let batch = ctx.begin_batch()?;
        audio.conv_transpose1d_f32(
            &batch,
            xb.as_slice(),
            wb.as_slice(),
            Some(bb.as_slice()),
            yb.as_slice(),
            b,
            t_in,
            t_out,
            left_skip,
            c_in,
            c_out,
            k_sz,
            stride,
        );
        batch.commit_and_wait()?;
        let got: Vec<f32> = yb.read_vec(0, b * t_out * c_out)?;

        let mut exp = vec![0.0_f32; b * t_out * c_out];
        for bi in 0..b {
            for out_idx in 0..t_out {
                let t_raw = left_skip + out_idx;
                for co in 0..c_out {
                    let mut acc = f64::from(bias[co]);
                    let mut k = t_raw % stride;
                    while k < k_sz {
                        if t_raw >= k {
                            let ti = (t_raw - k) / stride;
                            if ti < t_in {
                                for ci in 0..c_in {
                                    acc += f64::from(x[(bi * t_in + ti) * c_in + ci])
                                        * f64::from(w[(co * k_sz + k) * c_in + ci]);
                                }
                            }
                        }
                        k += stride;
                    }
                    exp[(bi * t_out + out_idx) * c_out + co] = acc as f32;
                }
            }
        }
        assert!(max_abs_diff(&got, &exp) < 1e-4, "c_in={c_in} c_out={c_out}");
    }
    Ok(())
}

#[test]
fn metal_e2e_conv2d_f32_nhwc_strided_padded_and_fcm_flatten_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let audio = AudioMetalOps::new(&ctx)?;

    let (b, hi, wi, ho, wo, ci, co, kh, kw, sh, sw, ph, pw) = (
        2usize, 11usize, 13usize, 6usize, 13usize, 5usize, 7usize, 3usize, 5usize, 2usize, 1usize,
        1i32, 2i32,
    );
    let x = lcg_f32(b * hi * wi * ci, 1221, 0.8);
    let w = lcg_f32(co * kh * kw * ci, 1222, 0.4);
    let bias = lcg_f32(co, 1223, 0.1);

    let xb = ctx.buffer_from_slice(&x)?;
    let wb = ctx.buffer_from_slice(&w)?;
    let bb = ctx.buffer_from_slice(&bias)?;
    let yb = ctx.alloc_buffer(b * ho * wo * co * 4)?;

    // Also test `fcm_flatten_f32` ([B, H, T, C] -> [B, T, C * H]).
    let (fb, fh, ft, fc) = (2usize, 5usize, 11usize, 7usize);
    let fsrc = lcg_f32(fb * fh * ft * fc, 1224, 1.0);
    let fsrc_b = ctx.buffer_from_slice(&fsrc)?;
    let fdst_b = ctx.alloc_buffer(fsrc.len() * 4)?;

    let batch = ctx.begin_batch()?;
    audio.conv2d_f32(
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        Some(bb.as_slice()),
        yb.as_slice(),
        b,
        hi,
        wi,
        ho,
        wo,
        ci,
        co,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
    );
    audio.fcm_flatten_f32(&batch, fsrc_b.as_slice(), fdst_b.as_slice(), fb, fh, ft, fc);
    batch.commit_and_wait()?;

    let got_y: Vec<f32> = yb.read_vec(0, b * ho * wo * co)?;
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
                                let xv =
                                    x[((bi * hi + y_in as usize) * wi + x_in as usize) * ci + ic];
                                let wv = w[((oc * kh + ky) * kw + kx) * ci + ic];
                                acc += f64::from(xv) * f64::from(wv);
                            }
                        }
                    }
                    let got = got_y[((bi * ho + r) * wo + col) * co + oc];
                    assert!((got - acc as f32).abs() < 1e-4);
                }
            }
        }
    }

    let got_fcm: Vec<f32> = fdst_b.read_vec(0, fsrc.len())?;
    for bi in 0..fb {
        for ti in 0..ft {
            for c in 0..fc {
                for h in 0..fh {
                    let ch = c * fh + h;
                    let src_idx = ((bi * fh + h) * ft + ti) * fc + c;
                    let dst_idx = (bi * ft + ti) * (fc * fh) + ch;
                    assert_eq!(got_fcm[dst_idx], fsrc[src_idx]);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_campplus_context_pool_and_stats_pool_ddof1_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let audio = AudioMetalOps::new(&ctx)?;

    // Non-divisible T=23, seg_len=7 -> segments [0..7), [7..14), [14..21), [21..23).
    let (b, time, ch, seg_len) = (2usize, 23usize, 19usize, 7usize);
    let x = lcg_f32(b * time * ch, 1231, 2.0);
    let x1 = lcg_f32(ch, 1232, 2.0); // T=1 edge case for stats_pool

    let xb = ctx.buffer_from_slice(&x)?;
    let x1b = ctx.buffer_from_slice(&x1)?;
    let ctx_out = ctx.alloc_buffer(x.len() * 4)?;
    let stats_out = ctx.alloc_buffer(b * 2 * ch * 4)?;
    let stats1_out = ctx.alloc_buffer(2 * ch * 4)?;

    let batch = ctx.begin_batch()?;
    audio.campplus_context_pool_f32(
        &batch,
        xb.as_slice(),
        ctx_out.as_slice(),
        b,
        time,
        ch,
        seg_len,
    );
    audio.stats_pool_ddof1_f32(&batch, xb.as_slice(), stats_out.as_slice(), b, time, ch);
    audio.stats_pool_ddof1_f32(&batch, x1b.as_slice(), stats1_out.as_slice(), 1, 1, ch);
    batch.commit_and_wait()?;

    let got_ctx: Vec<f32> = ctx_out.read_vec(0, x.len())?;
    let got_st: Vec<f32> = stats_out.read_vec(0, b * 2 * ch)?;
    let got_st1: Vec<f32> = stats1_out.read_vec(0, 2 * ch)?;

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
                let expected = (gmean + smean) as f32;
                for t in seg_start..seg_end {
                    assert!((got_ctx[(bi * time + t) * ch + ci] - expected).abs() < 1e-5);
                }
            }
        }
    }
    // T=1 stats_pool: mean == x1, std == 0.
    for ci in 0..ch {
        assert!((got_st1[ci] - x1[ci]).abs() < 1e-6);
        assert!(got_st1[ch + ci].abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn metal_e2e_bwe_spec_head_f32_mag_clamping_and_phase_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let audio = AudioMetalOps::new(&ctx)?;

    let (frames, bins, mag_ceil) = (13usize, 37usize, 50.0_f32);
    let mut inp = lcg_f32(frames * 2 * bins, 1241, 6.0);
    // Force extreme log_mag > 20.0 to verify both exp clamp and mag_ceil.
    inp[0] = 35.0;
    inp[1] = -10.0;

    let in_b = ctx.buffer_from_slice(&inp)?;
    let re_b = ctx.alloc_buffer(frames * bins * 4)?;
    let im_b = ctx.alloc_buffer(frames * bins * 4)?;

    let batch = ctx.begin_batch()?;
    audio.bwe_spec_head_f32(
        &batch,
        in_b.as_slice(),
        re_b.as_slice(),
        im_b.as_slice(),
        frames,
        bins,
        mag_ceil,
    );
    batch.commit_and_wait()?;

    let got_re: Vec<f32> = re_b.read_vec(0, frames * bins)?;
    let got_im: Vec<f32> = im_b.read_vec(0, frames * bins)?;

    for t in 0..frames {
        for k in 0..bins {
            let log_mag = inp[t * 2 * bins + k];
            let phase = inp[t * 2 * bins + bins + k];
            let mag = (log_mag.min(20.0)).exp().min(mag_ceil);
            let exp_re = mag * phase.cos();
            let exp_im = mag * phase.sin();
            assert!((got_re[t * bins + k] - exp_re).abs() < 1e-4);
            assert!((got_im[t * bins + k] - exp_im).abs() < 1e-4);
        }
    }
    Ok(())
}

// ============================================================================
// Group E: `AsrMetalOps` FP16 & FP32 Kernels + Loader/Arena/Bounds (4 tests)
// ============================================================================

#[test]
fn metal_e2e_asr_f16_cast_gemv_layernorm_elem_argmax_split_mask_im2col_bmm() -> TestResult {
    let ctx = MetalContext::new()?;
    let asr = AsrMetalOps::new(&ctx)?;

    // 1. f32_to_f16 -> f16_to_f32 roundtrip + matmul_f16 GEMV (m=1, k=53, n=29)
    let (k, n) = (53usize, 29usize);
    let x_f = lcg_f32(k, 1301, 0.8);
    let w_f = lcg_f32(n * k, 1302, 0.5);
    let bias = lcg_f32(n, 1303, 0.2);
    let w_h: Vec<f16> = w_f.iter().map(|&v| f16::from_f32(v)).collect();

    let xf_b = ctx.buffer_from_slice(&x_f)?;
    let xh_b = ctx.alloc_buffer(k * 2)?;
    let xrt_b = ctx.alloc_buffer(k * 4)?;
    let wh_b = ctx.buffer_from_slice(&w_h)?;
    let bb = ctx.buffer_from_slice(&bias)?;
    let yh_b = ctx.alloc_buffer(n * 2)?;

    // 2. layernorm_f16 + elem_f16 (Add, Mul, Scale, Sigmoid) + argmax_f16
    let (rows, cols) = (7usize, 37usize);
    let ln_x: Vec<f16> = lcg_f32(rows * cols, 1304, 1.5)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let ln_w = lcg_f32(cols, 1305, 1.0);
    let ln_b = lcg_f32(cols, 1306, 0.2);
    let ln_xb = ctx.buffer_from_slice(&ln_x)?;
    let ln_wb = ctx.buffer_from_slice(&ln_w)?;
    let ln_bb = ctx.buffer_from_slice(&ln_b)?;
    let ln_yb = ctx.alloc_buffer(rows * cols * 2)?;
    let e_add = ctx.alloc_buffer(rows * cols * 2)?;
    let e_mul = ctx.alloc_buffer(rows * cols * 2)?;
    let e_sc = ctx.alloc_buffer(rows * cols * 2)?;
    let e_sig = ctx.alloc_buffer(rows * cols * 2)?;
    let arg_b = ctx.alloc_buffer(rows * 4)?;

    // 3. split_2_f16, split_3_f16, mask_frames_f16, im2col_k3_f16, batched_bmm_nn_f16
    let s3_x: Vec<f16> = lcg_f32(rows * 3 * 11, 1307, 1.0)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let s3_xb = ctx.buffer_from_slice(&s3_x)?;
    let (sa, sb, sc) = (
        ctx.alloc_buffer(rows * 11 * 2)?,
        ctx.alloc_buffer(rows * 11 * 2)?,
        ctx.alloc_buffer(rows * 11 * 2)?,
    );
    let s2_a = ctx.alloc_buffer(rows * 11 * 2)?;
    let s2_b = ctx.alloc_buffer(rows * 11 * 2)?;
    let mask_u8 = [1_u8, 0, 1, 0, 1, 1, 0];
    let mask_b = ctx.buffer_from_bytes(&mask_u8)?;
    let masked_b = ctx.alloc_buffer(rows * 11 * 2)?;
    let im2_b = ctx.alloc_buffer(rows * 3 * 11 * 2)?;
    // BMM: [B=2, M=5, K=7] @ [B=2, K=7, N=9]
    let bmm_a: Vec<f16> = lcg_f32(2 * 5 * 7, 1308, 0.7)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let bmm_b: Vec<f16> = lcg_f32(2 * 7 * 9, 1309, 0.7)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let bmm_ab = ctx.buffer_from_slice(&bmm_a)?;
    let bmm_bb = ctx.buffer_from_slice(&bmm_b)?;
    let bmm_cb = ctx.alloc_buffer(2 * 5 * 9 * 2)?;

    let batch = ctx.begin_batch()?;
    asr.f32_to_f16(&batch, xf_b.as_slice(), xh_b.as_slice(), k);
    asr.f16_to_f32(&batch, xh_b.as_slice(), xrt_b.as_slice(), k);
    asr.matmul_f16(
        &batch,
        xh_b.as_slice(),
        wh_b.as_slice(),
        Some(bb.as_slice()),
        yh_b.as_slice(),
        1,
        k,
        n,
    );
    asr.layernorm_f16(
        &batch,
        ln_xb.as_slice(),
        ln_wb.as_slice(),
        ln_bb.as_slice(),
        ln_yb.as_slice(),
        rows,
        cols,
        1e-5,
    );
    asr.elem_f16(
        &batch,
        ln_xb.as_slice(),
        Some(ln_yb.as_slice()),
        e_add.as_slice(),
        rows * cols,
        ElemF16Op::Add,
        1.0,
    );
    asr.elem_f16(
        &batch,
        ln_xb.as_slice(),
        Some(ln_yb.as_slice()),
        e_mul.as_slice(),
        rows * cols,
        ElemF16Op::Mul,
        1.0,
    );
    asr.elem_f16(
        &batch,
        ln_xb.as_slice(),
        None,
        e_sc.as_slice(),
        rows * cols,
        ElemF16Op::Scale,
        0.5,
    );
    asr.elem_f16(
        &batch,
        ln_xb.as_slice(),
        None,
        e_sig.as_slice(),
        rows * cols,
        ElemF16Op::Sigmoid,
        1.0,
    );
    asr.argmax_f16(&batch, ln_xb.as_slice(), arg_b.as_slice(), rows, cols);
    asr.split_3_f16(
        &batch,
        s3_xb.as_slice(),
        sa.as_slice(),
        sb.as_slice(),
        sc.as_slice(),
        rows,
        11,
    );
    asr.split_2_f16(
        &batch,
        s3_xb.as_slice(),
        s2_a.as_slice(),
        s2_b.as_slice(),
        rows,
        11,
    );
    asr.mask_frames_f16(
        &batch,
        sa.as_slice(),
        mask_b.as_slice(),
        masked_b.as_slice(),
        rows,
        11,
    );
    asr.im2col_k3_f16(&batch, sa.as_slice(), im2_b.as_slice(), 1, rows, 11);
    asr.batched_bmm_nn_f16(
        &batch,
        bmm_ab.as_slice(),
        bmm_bb.as_slice(),
        bmm_cb.as_slice(),
        2,
        5,
        7,
        9,
    );
    batch.commit_and_wait()?;

    let got_rt: Vec<f32> = xrt_b.read_vec(0, k)?;
    let exp_rt: Vec<f32> = x_f.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    assert_eq!(got_rt, exp_rt);

    let got_gemv: Vec<f16> = yh_b.read_vec(0, n)?;
    for c in 0..n {
        let mut acc = f64::from(bias[c]);
        for kk in 0..k {
            acc += f64::from(exp_rt[kk]) * f64::from(w_h[c * k + kk].to_f32());
        }
        assert!((got_gemv[c].to_f32() - acc as f32).abs() < 2e-2);
    }

    let got_ln: Vec<f16> = ln_yb.read_vec(0, rows * cols)?;
    let got_add: Vec<f16> = e_add.read_vec(0, rows * cols)?;
    let got_mul: Vec<f16> = e_mul.read_vec(0, rows * cols)?;
    let got_sc: Vec<f16> = e_sc.read_vec(0, rows * cols)?;
    let got_sig: Vec<f16> = e_sig.read_vec(0, rows * cols)?;
    let got_arg: Vec<u32> = arg_b.read_vec(0, rows)?;
    for r in 0..rows {
        let row = &ln_x[r * cols..(r + 1) * cols];
        let best = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &h)| {
                let v = h.to_f32();
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
        assert_eq!(got_arg[r], best);

        let mean: f64 = row.iter().map(|v| f64::from(v.to_f32())).sum::<f64>() / cols as f64;
        let var: f64 = row
            .iter()
            .map(|v| (f64::from(v.to_f32()) - mean).powi(2))
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for c in 0..cols {
            let i = r * cols + c;
            let exp_ln = ((f64::from(row[c].to_f32()) - mean) * inv * f64::from(ln_w[c])
                + f64::from(ln_b[c])) as f32;
            assert!((got_ln[i].to_f32() - exp_ln).abs() < 1e-2);
            let xv = ln_x[i].to_f32();
            let yv = got_ln[i].to_f32();
            assert!((got_add[i].to_f32() - (xv + yv)).abs() < 1e-2);
            assert!((got_mul[i].to_f32() - (xv * yv)).abs() < 2e-2);
            assert!((got_sc[i].to_f32() - xv * 0.5).abs() < 1e-2);
            assert!((got_sig[i].to_f32() - sigmoid_f64(f64::from(xv)) as f32).abs() < 1e-2);
        }
    }

    let got_sa: Vec<f16> = sa.read_vec(0, rows * 11)?;
    let got_sb: Vec<f16> = sb.read_vec(0, rows * 11)?;
    let got_sc: Vec<f16> = sc.read_vec(0, rows * 11)?;
    let got_s2a: Vec<f16> = s2_a.read_vec(0, rows * 11)?;
    let got_s2b: Vec<f16> = s2_b.read_vec(0, rows * 11)?;
    let got_masked: Vec<f16> = masked_b.read_vec(0, rows * 11)?;
    let got_im2: Vec<f16> = im2_b.read_vec(0, rows * 3 * 11)?;
    for r in 0..rows {
        assert_eq!(&got_sa[r * 11..(r + 1) * 11], &s3_x[r * 33..r * 33 + 11]);
        assert_eq!(
            &got_sb[r * 11..(r + 1) * 11],
            &s3_x[r * 33 + 11..r * 33 + 22]
        );
        assert_eq!(
            &got_sc[r * 11..(r + 1) * 11],
            &s3_x[r * 33 + 22..r * 33 + 33]
        );
        assert_eq!(&got_s2a[r * 11..(r + 1) * 11], &s3_x[r * 22..r * 22 + 11]);
        assert_eq!(
            &got_s2b[r * 11..(r + 1) * 11],
            &s3_x[r * 22 + 11..r * 22 + 22]
        );
        for c in 0..11 {
            let expected_m = if mask_u8[r] != 0 {
                got_sa[r * 11 + c]
            } else {
                f16::from_f32(0.0)
            };
            assert_eq!(got_masked[r * 11 + c], expected_m);
            let prev = if r > 0 {
                got_sa[(r - 1) * 11 + c]
            } else {
                f16::from_f32(0.0)
            };
            let next = if r + 1 < rows {
                got_sa[(r + 1) * 11 + c]
            } else {
                f16::from_f32(0.0)
            };
            assert_eq!(got_im2[r * 33 + c], prev);
            assert_eq!(got_im2[r * 33 + 11 + c], got_sa[r * 11 + c]);
            assert_eq!(got_im2[r * 33 + 22 + c], next);
        }
    }

    let got_bmm: Vec<f16> = bmm_cb.read_vec(0, 2 * 5 * 9)?;
    for bi in 0..2 {
        for m in 0..5 {
            for col in 0..9 {
                let mut acc = 0.0_f64;
                for kk in 0..7 {
                    acc += f64::from(bmm_a[(bi * 5 + m) * 7 + kk].to_f32())
                        * f64::from(bmm_b[(bi * 7 + kk) * 9 + col].to_f32());
                }
                assert!((got_bmm[(bi * 5 + m) * 9 + col].to_f32() - acc as f32).abs() < 2e-2);
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_asr_f16_and_f32_sdpa_fsmn_ctc_and_f32_helpers_parity() -> TestResult {
    let ctx = MetalContext::new()?;
    let asr = AsrMetalOps::new(&ctx)?;

    // 1. sdpa_full_f16 & sdpa_full_f32 with u8 key mask
    let (b, l_q, l_k, h, d) = (2usize, 5usize, 7usize, 3usize, 16usize);
    let q_f = lcg_f32(b * l_q * h * d, 1311, 0.5);
    let k_f = lcg_f32(b * l_k * h * d, 1312, 0.5);
    let v_f = lcg_f32(b * l_k * h * d, 1313, 0.5);
    let q_h: Vec<f16> = q_f.iter().map(|&x| f16::from_f32(x)).collect();
    let k_h: Vec<f16> = k_f.iter().map(|&x| f16::from_f32(x)).collect();
    let v_h: Vec<f16> = v_f.iter().map(|&x| f16::from_f32(x)).collect();
    let km = [1_u8, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0];
    let scale = 1.0_f32 / (d as f32).sqrt();

    let qfb = ctx.buffer_from_slice(&q_f)?;
    let kfb = ctx.buffer_from_slice(&k_f)?;
    let vfb = ctx.buffer_from_slice(&v_f)?;
    let qhb = ctx.buffer_from_slice(&q_h)?;
    let khb = ctx.buffer_from_slice(&k_h)?;
    let vhb = ctx.buffer_from_slice(&v_h)?;
    let kmb = ctx.buffer_from_bytes(&km)?;
    let of_sdpa = ctx.alloc_buffer(q_f.len() * 4)?;
    let oh_sdpa = ctx.alloc_buffer(q_h.len() * 2)?;

    // 2. dw_conv1d_fsmn_f16 & dw_conv1d_fsmn_f32 (with residual)
    let (ft, fc, fk, fpad) = (13usize, 17usize, 11usize, 5i32);
    let fx = lcg_f32(ft * fc, 1314, 0.6);
    let fw = lcg_f32(fc * fk, 1315, 0.2);
    let fxh: Vec<f16> = fx.iter().map(|&v| f16::from_f32(v)).collect();
    let fwh: Vec<f16> = fw.iter().map(|&v| f16::from_f32(v)).collect();
    let fxb = ctx.buffer_from_slice(&fx)?;
    let fwb = ctx.buffer_from_slice(&fw)?;
    let fxhb = ctx.buffer_from_slice(&fxh)?;
    let fwhb = ctx.buffer_from_slice(&fwh)?;
    let fy_f32 = ctx.alloc_buffer(fx.len() * 4)?;
    let fy_f16 = ctx.alloc_buffer(fx.len() * 2)?;

    // 3. sensevoice_ctc_emissions_f16 & f32 (including out-of-vocab col -> -inf)
    let (cb, total_t, tag_f, vocab) = (2usize, 9usize, 4usize, 131usize);
    let text_t = total_t - tag_f;
    let logits_f = lcg_f32(cb * total_t * vocab, 1316, 2.0);
    let logits_h: Vec<f16> = logits_f.iter().map(|&v| f16::from_f32(v)).collect();
    let cols = [0_u32, 17, 130, 999]; // 999 >= vocab -> -inf
    let lfb = ctx.buffer_from_slice(&logits_f)?;
    let lhb = ctx.buffer_from_slice(&logits_h)?;
    let colb = ctx.buffer_from_slice(&cols)?;
    let ctc_f32 = ctx.alloc_buffer(cb * text_t * cols.len() * 4)?;
    let ctc_f16 = ctx.alloc_buffer(cb * text_t * cols.len() * 4)?;

    // 4. FP32 ASR helpers: split_2_f32, split_3_f32, mask_frames_f32, im2col_k3_f32,
    //    batched_bmm_nn_f32, argmax_f32
    let f3_x = lcg_f32(5 * 3 * 7, 1317, 1.0);
    let f3_xb = ctx.buffer_from_slice(&f3_x)?;
    let (f3a, f3b, f3c) = (
        ctx.alloc_buffer(5 * 7 * 4)?,
        ctx.alloc_buffer(5 * 7 * 4)?,
        ctx.alloc_buffer(5 * 7 * 4)?,
    );
    let (f2a, f2b) = (ctx.alloc_buffer(5 * 7 * 4)?, ctx.alloc_buffer(5 * 7 * 4)?);
    let fm_u8 = [1_u8, 0, 1, 0, 1];
    let fmb = ctx.buffer_from_bytes(&fm_u8)?;
    let fm_out = ctx.alloc_buffer(5 * 7 * 4)?;
    let fim_out = ctx.alloc_buffer(5 * 21 * 4)?;
    let fbmm_a = lcg_f32(2 * 3 * 5, 1318, 0.7);
    let fbmm_b = lcg_f32(2 * 5 * 4, 1319, 0.7);
    let fbmm_ab = ctx.buffer_from_slice(&fbmm_a)?;
    let fbmm_bb = ctx.buffer_from_slice(&fbmm_b)?;
    let fbmm_cb = ctx.alloc_buffer(2 * 3 * 4 * 4)?;
    let farg_out = ctx.alloc_buffer(5 * 4)?;

    let batch = ctx.begin_batch()?;
    asr.sdpa_full_f32(
        &batch,
        qfb.as_slice(),
        kfb.as_slice(),
        vfb.as_slice(),
        Some(kmb.as_slice()),
        of_sdpa.as_slice(),
        b,
        l_q,
        l_k,
        h,
        d,
        scale,
    );
    asr.sdpa_full_f16(
        &batch,
        qhb.as_slice(),
        khb.as_slice(),
        vhb.as_slice(),
        Some(kmb.as_slice()),
        oh_sdpa.as_slice(),
        b,
        l_q,
        l_k,
        h,
        d,
        scale,
    );
    asr.dw_conv1d_fsmn_f32(
        &batch,
        fxb.as_slice(),
        fwb.as_slice(),
        fy_f32.as_slice(),
        1,
        ft,
        fc,
        fk,
        fpad,
        true,
    );
    asr.dw_conv1d_fsmn_f16(
        &batch,
        fxhb.as_slice(),
        fwhb.as_slice(),
        fy_f16.as_slice(),
        1,
        ft,
        fc,
        fk,
        fpad,
        true,
    );
    asr.sensevoice_ctc_emissions_f32(
        &batch,
        lfb.as_slice(),
        colb.as_slice(),
        ctc_f32.as_slice(),
        cb,
        total_t,
        tag_f,
        vocab,
        cols.len(),
    );
    asr.sensevoice_ctc_emissions_f16(
        &batch,
        lhb.as_slice(),
        colb.as_slice(),
        ctc_f16.as_slice(),
        cb,
        total_t,
        tag_f,
        vocab,
        cols.len(),
    );
    asr.split_3_f32(
        &batch,
        f3_xb.as_slice(),
        f3a.as_slice(),
        f3b.as_slice(),
        f3c.as_slice(),
        5,
        7,
    );
    asr.split_2_f32(
        &batch,
        f3_xb.as_slice(),
        f2a.as_slice(),
        f2b.as_slice(),
        5,
        7,
    );
    asr.mask_frames_f32(
        &batch,
        f3a.as_slice(),
        fmb.as_slice(),
        fm_out.as_slice(),
        5,
        7,
    );
    asr.im2col_k3_f32(&batch, f3a.as_slice(), fim_out.as_slice(), 1, 5, 7);
    asr.batched_bmm_nn_f32(
        &batch,
        fbmm_ab.as_slice(),
        fbmm_bb.as_slice(),
        fbmm_cb.as_slice(),
        2,
        3,
        5,
        4,
    );
    asr.argmax_f32(&batch, f3a.as_slice(), farg_out.as_slice(), 5, 7);
    batch.commit_and_wait()?;

    // Verify SDPA f32 vs f16 parity and CPU reference.
    let g_sdpa_f32: Vec<f32> = of_sdpa.read_vec(0, q_f.len())?;
    let g_sdpa_f16: Vec<f32> = oh_sdpa
        .read_vec::<f16>(0, q_h.len())?
        .into_iter()
        .map(f16::to_f32)
        .collect();
    assert!(max_abs_diff(&g_sdpa_f32, &g_sdpa_f16) < 1e-2);
    for bi in 0..b {
        for qi in 0..l_q {
            for hi in 0..h {
                let mut scores = Vec::new();
                let mut valid_ks = Vec::new();
                for ki in 0..l_k {
                    if km[bi * l_k + ki] == 0 {
                        continue;
                    }
                    let mut dot = 0.0_f64;
                    for di in 0..d {
                        dot += f64::from(q_f[((bi * l_q + qi) * h + hi) * d + di])
                            * f64::from(k_f[((bi * l_k + ki) * h + hi) * d + di]);
                    }
                    scores.push(dot * f64::from(scale));
                    valid_ks.push(ki);
                }
                let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for di in 0..d {
                    let mut acc = 0.0_f64;
                    for (&e, &ki) in exps.iter().zip(&valid_ks) {
                        acc += (e / sum) * f64::from(v_f[((bi * l_k + ki) * h + hi) * d + di]);
                    }
                    assert!(
                        (g_sdpa_f32[((bi * l_q + qi) * h + hi) * d + di] - acc as f32).abs() < 1e-5
                    );
                }
            }
        }
    }

    // Verify FSMN f32 & f16.
    let g_fsmn_f32: Vec<f32> = fy_f32.read_vec(0, fx.len())?;
    let g_fsmn_f16: Vec<f32> = fy_f16
        .read_vec::<f16>(0, fx.len())?
        .into_iter()
        .map(f16::to_f32)
        .collect();
    for t in 0..ft {
        for c in 0..fc {
            let mut acc = f64::from(fx[t * fc + c]);
            for k in 0..fk {
                let ti = t as i32 + k as i32 - fpad;
                if ti >= 0 && (ti as usize) < ft {
                    acc += f64::from(fx[ti as usize * fc + c]) * f64::from(fw[c * fk + k]);
                }
            }
            assert!((g_fsmn_f32[t * fc + c] - acc as f32).abs() < 1e-5);
            assert!((g_fsmn_f16[t * fc + c] - acc as f32).abs() < 1e-2);
        }
    }

    // Verify SenseVoice CTC emissions f32 & f16.
    let g_ctc32: Vec<f32> = ctc_f32.read_vec(0, cb * text_t * cols.len())?;
    let g_ctc16: Vec<f32> = ctc_f16.read_vec(0, cb * text_t * cols.len())?;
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

    // Verify FP32 ASR helpers.
    let g_f3a: Vec<f32> = f3a.read_vec(0, 35)?;
    let g_f3b: Vec<f32> = f3b.read_vec(0, 35)?;
    let g_f3c: Vec<f32> = f3c.read_vec(0, 35)?;
    let g_f2a: Vec<f32> = f2a.read_vec(0, 35)?;
    let g_f2b: Vec<f32> = f2b.read_vec(0, 35)?;
    let g_fm: Vec<f32> = fm_out.read_vec(0, 35)?;
    let g_fim: Vec<f32> = fim_out.read_vec(0, 105)?;
    let g_fbmm: Vec<f32> = fbmm_cb.read_vec(0, 24)?;
    let g_farg: Vec<u32> = farg_out.read_vec(0, 5)?;
    for r in 0..5 {
        assert_eq!(&g_f3a[r * 7..(r + 1) * 7], &f3_x[r * 21..r * 21 + 7]);
        assert_eq!(&g_f3b[r * 7..(r + 1) * 7], &f3_x[r * 21 + 7..r * 21 + 14]);
        assert_eq!(&g_f3c[r * 7..(r + 1) * 7], &f3_x[r * 21 + 14..r * 21 + 21]);
        assert_eq!(&g_f2a[r * 7..(r + 1) * 7], &f3_x[r * 14..r * 14 + 7]);
        assert_eq!(&g_f2b[r * 7..(r + 1) * 7], &f3_x[r * 14 + 7..r * 14 + 14]);
        let best = g_f3a[r * 7..(r + 1) * 7]
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
        assert_eq!(g_farg[r], best);
        for c in 0..7 {
            assert_eq!(
                g_fm[r * 7 + c],
                if fm_u8[r] != 0 { g_f3a[r * 7 + c] } else { 0.0 }
            );
            let prev = if r > 0 { g_f3a[(r - 1) * 7 + c] } else { 0.0 };
            let next = if r + 1 < 5 {
                g_f3a[(r + 1) * 7 + c]
            } else {
                0.0
            };
            assert_eq!(g_fim[r * 21 + c], prev);
            assert_eq!(g_fim[r * 21 + 7 + c], g_f3a[r * 7 + c]);
            assert_eq!(g_fim[r * 21 + 14 + c], next);
        }
    }
    for bi in 0..2 {
        for m in 0..3 {
            for col in 0..4 {
                let mut acc = 0.0_f64;
                for kk in 0..5 {
                    acc += f64::from(fbmm_a[(bi * 3 + m) * 5 + kk])
                        * f64::from(fbmm_b[(bi * 5 + kk) * 4 + col]);
                }
                assert!((g_fbmm[(bi * 3 + m) * 4 + col] - acc as f32).abs() < 1e-5);
            }
        }
    }
    Ok(())
}

#[test]
fn metal_e2e_safetensors_reader_multi_dtype_quantized_and_layout_transposes() -> TestResult {
    let ctx = MetalContext::new()?;
    let dir = tempfile::tempdir()?;
    let st_path = dir.path().join("weights.safetensors");

    let w_f32: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
    let w_f32_b: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bf16: Vec<u8> = (0..4)
        .flat_map(|i| bf16::from_f32(i as f32 * 0.5).to_le_bytes())
        .collect();
    let v_f16: Vec<u8> = (0..6)
        .flat_map(|i| f16::from_f32(i as f32 - 2.0).to_le_bytes())
        .collect();
    // Quantized linear: out=4, in=16 (packed U32 shape [4, 4]), 2 groups (group_size=8)
    let q_u32: Vec<u8> = (0..16_u32).flat_map(u32::to_le_bytes).collect();
    let q_scales: Vec<u8> = [0.1_f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let q_zeros: Vec<u8> = [-0.2_f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();

    let bytes = safetensors::serialize(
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
    )?;
    std::fs::write(&st_path, bytes)?;

    let reader = SafetensorsReader::open_file(&st_path)?;
    assert_eq!(reader.len(), 6);
    assert!(!reader.is_empty());
    assert!(reader.contains("dense.weight"));
    assert_eq!(
        reader.tensor_info("vec_f16").map(|i| i.dtype),
        Some("F16".to_owned())
    );

    // Shape-checked F32 load succeeds on exact shape and rejects wrong shape.
    let mut res = ctx.new_residency_set(8)?;
    let dense_lin = reader.load_linear_f32("dense", 4, 6, true, &ctx, Some(&mut res))?;
    assert!(matches!(dense_lin, AnyLinearF32::Dense(_)));
    let quant_lin = reader.load_linear_f32("quant", 4, 16, false, &ctx, Some(&mut res))?;
    match quant_lin {
        AnyLinearF32::Quantized(q) => assert_eq!(q.group_size, 8),
        AnyLinearF32::Dense(_) => return Err("expected quantized linear".into()),
    }
    assert!(matches!(
        reader.load_f32_buffer_shaped("dense.weight", &[6, 4], &ctx, None),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_f32_vec("nonexistent"),
        Err(MetalError::Safetensors(_))
    ));
    let (f16_vals, f16_shape) = reader.load_f32_vec("vec_f16")?;
    assert_eq!(f16_shape, vec![6]);
    assert_eq!(f16_vals, vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]);

    // Verify pure-Rust PyTorch-to-channel-last weight layout transpositions.
    let c1d_src: Vec<f32> = (0..(2 * 3 * 5)).map(|i| i as f32).collect();
    let c1d_dst = transpose_conv1d_oik_to_oki(&c1d_src, 2, 3, 5);
    for o in 0..2 {
        for i in 0..3 {
            for k in 0..5 {
                assert_eq!(c1d_dst[(o * 5 + k) * 3 + i], c1d_src[(o * 3 + i) * 5 + k]);
            }
        }
    }
    let ct_src: Vec<f32> = (0..(3 * 2 * 5)).map(|i| i as f32).collect();
    let ct_dst = transpose_conv_transpose1d_iok_to_oki(&ct_src, 3, 2, 5);
    for i in 0..3 {
        for o in 0..2 {
            for k in 0..5 {
                assert_eq!(ct_dst[(o * 5 + k) * 3 + i], ct_src[(i * 2 + o) * 5 + k]);
            }
        }
    }
    let c2d_src: Vec<f32> = (0..(2 * 3 * 2 * 4)).map(|i| i as f32).collect();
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
    let ctx = MetalContext::new()?;
    let ops = MetalOps::new(&ctx)?;
    let audio = AudioMetalOps::new(&ctx)?;
    let asr = AsrMetalOps::new(&ctx)?;

    // Missing kernel lookup converts to MetalError::MissingKernel.
    assert!(matches!(
        ctx.pipeline("definitely_nonexistent_kernel_xyz")
            .map_err(MetalError::from),
        Err(MetalError::MissingKernel(_))
    ));

    // Tier constructors succeed and report expected tiers.
    assert_eq!(MetalContext::new_metal2()?.tier(), MetalTier::Metal2Compat);
    assert_eq!(MetalContext::new_metal3()?.tier(), MetalTier::Metal3);

    // ScratchArena allocation, overflow error, and reset reuse.
    let arena = ScratchArena::new(&ctx, 1024)?;
    let s1 = arena.alloc_f32(16)?;
    assert!(arena.alloc_f32(1024).is_err());
    arena.reset();
    let s2 = arena.alloc_f32(16)?;

    // Residency set attach & detach lifecycle.
    let mut res = ctx.new_residency_set(4)?;
    let buf = ctx.alloc_buffer(64)?;
    res.add_buffer(&buf);
    ctx.attach_residency_set(&mut res);
    ctx.detach_residency_set(&mut res);

    // Zero-sized dispatches must be safe no-ops without crashing or corrupting buffers.
    let batch = ctx.begin_batch()?;
    ops.matmul_f32(&batch, s1, s2, None, buf.as_slice(), 0, 16, 16);
    ops.layernorm_f32(&batch, s1, None, None, s2, 0, 16, 1e-5);
    ops.unary_act_f32(&batch, s1, s2, 0, UnaryAct::Silu);
    ops.binary_f32(&batch, s1, s2, buf.as_slice(), 0, BinaryOp::Add, 1.0);
    audio.conv1d_f32(
        &batch,
        s1,
        s2,
        None,
        buf.as_slice(),
        0,
        4,
        4,
        4,
        4,
        3,
        1,
        1,
        1,
        1,
    );
    audio.kaiser_act1d_f32(&batch, s1, s2, s2, s2, s2, s2, buf.as_slice(), 0, 4, 4);
    asr.sensevoice_ctc_emissions_f32(&batch, s1, s2, buf.as_slice(), 1, 4, 4, 10, 2);
    batch.commit_and_wait()?;
    Ok(())
}
