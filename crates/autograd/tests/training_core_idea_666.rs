//! Parity, gradient-check, and zero-sync tests for `clade:IDEA-666` training-core upgrades:
//! - Pure-GPU `Variable::gather` backward (including duplicate indices & zero D2H syncs)
//! - Single-node fused half-split (NeoX) RoPE (`rope_half_split_bshd` & fused `rope_1d`)
//! - Extended `FusedAppleCceFn` (`label_smoothing`, `bias`, `token_weights`)
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::{Context, Result};
use tensa_autograd::{
    FusedAppleCceFn, FusedAppleCceOptions, Variable, grad, rope_1d, rope_half_split_bshd,
};
use tensa_core::{DType, thread_d2h_sync_snapshot};
use tensa_cpu::CpuContext;
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn det_vec(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            lo + u * (hi - lo)
        })
        .collect()
}

fn naive_half_split_rope<B: PrimBackend>(
    x: &Variable<B>,
    cos: &Tensor<B>,
    sin: &Tensor<B>,
) -> Result<Variable<B>> {
    let dims = x.dims();
    let s = dims[1];
    let half = dims[3] / 2;
    let x1 = x.narrow(-1, 0, half)?;
    let x2 = x.narrow(-1, half, half)?;
    let c = Variable::constant(cos.reshape([1, s, 1, half])?);
    let sn = Variable::constant(sin.reshape([1, s, 1, half])?);
    let y1 = x1.mul(&c)?.sub(&x2.mul(&sn)?)?;
    let y2 = x1.mul(&sn)?.add(&x2.mul(&c)?)?;
    Ok(Variable::cat(&[&y1, &y2], -1)?)
}

fn check_gather_backward_parity<B: PrimBackend>(
    dev: &Device<B>,
    assert_zero_d2h: bool,
) -> Result<()> {
    // 3D tensor with heavy duplicate indices along dim=1 and dim=-1.
    let x_vals = det_vec(2 * 5 * 4, 101, -1.5, 1.5);
    let w_vals = det_vec(2 * 7 * 4, 102, -1.0, 1.0);
    // Deliberately repeat index 2 four times per row to stress atomic/scatter accumulation.
    let mut idx_vals = Vec::with_capacity(2 * 7 * 4);
    for b in 0..2 {
        for j in 0..7 {
            let pick = match j {
                0..=3 => 2_i32,
                4 => 0_i32,
                5 => 4_i32,
                _ => b + 1,
            };
            for _ in 0..4 {
                idx_vals.push(pick);
            }
        }
    }

    let idx = Tensor::from_slice_i32(dev, &idx_vals, [2, 7, 4])?;
    let w = Variable::constant(Tensor::from_slice_f32(dev, &w_vals, [2, 7, 4])?);
    let x = Variable::new(Tensor::from_slice_f32(dev, &x_vals, [2, 5, 4])?, true);

    dev.flush()?;
    let d2h_before = thread_d2h_sync_snapshot().d2h_calls;
    let out = x.gather(1, &idx)?;
    let loss = out.mul(&w)?.sum_all()?;
    loss.backward()?;
    dev.flush()?;
    let d2h_after = thread_d2h_sync_snapshot().d2h_calls;
    if assert_zero_d2h {
        assert_eq!(
            d2h_after, d2h_before,
            "Variable::gather forward+backward must perform 0 D2H syncs"
        );
    }

    let grad_got = x.grad().context("x grad")?.to_vec_f32()?;
    // Exact analytic reference gradient by manual accumulation.
    let mut grad_ref = vec![0.0_f32; 2 * 5 * 4];
    for b in 0..2 {
        for j in 0..7 {
            for k in 0..4 {
                let p = (b * 7 + j) * 4 + k;
                let dst_j = idx_vals[p] as usize;
                grad_ref[(b * 5 + dst_j) * 4 + k] += w_vals[p];
            }
        }
    }
    for (i, (&got, &exp)) in grad_got.iter().zip(&grad_ref).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "gather grad mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // Also test negative dim (-1) with all positions colliding on index 1.
    let x2_vals = det_vec(3 * 4, 201, -1.0, 1.0);
    let w2_vals = det_vec(3 * 6, 202, -0.8, 0.8);
    let idx2_vals = vec![1_i32; 3 * 6];
    let idx2 = Tensor::from_slice_i32(dev, &idx2_vals, [3, 6])?;
    let w2 = Variable::constant(Tensor::from_slice_f32(dev, &w2_vals, [3, 6])?);
    let x2 = Variable::new(Tensor::from_slice_f32(dev, &x2_vals, [3, 4])?, true);
    let loss2 = x2.gather(-1, &idx2)?.mul(&w2)?.sum_all()?;
    loss2.backward()?;
    let g2 = x2.grad().context("x2 grad")?.to_vec_f32()?;
    for r in 0..3 {
        let sum_w: f32 = (0..6).map(|c| w2_vals[r * 6 + c]).sum();
        for c in 0..4 {
            let exp = if c == 1 { sum_w } else { 0.0 };
            assert!(
                (g2[r * 4 + c] - exp).abs() < 1e-5,
                "gather(-1) mismatch at ({r},{c}): got={}, exp={exp}",
                g2[r * 4 + c]
            );
        }
    }
    Ok(())
}

fn check_rope_half_split_autograd<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let (b, s, h, d) = (2, 7, 3, 12);
    let half = d / 2;
    let x_vals = det_vec(b * s * h * d, 301, -1.2, 1.2);
    let w_vals = det_vec(b * s * h * d, 302, -1.0, 1.0);
    let mut cos_v = Vec::with_capacity(s * half);
    let mut sin_v = Vec::with_capacity(s * half);
    for p in 0..s {
        for k in 0..half {
            let ang = (p as f32) * (k as f32 + 1.0) * 0.21;
            cos_v.push(ang.cos());
            sin_v.push(ang.sin());
        }
    }

    let cos = Tensor::from_slice_f32(dev, &cos_v, [s, half])?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [s, half])?;
    let w = Variable::constant(Tensor::from_slice_f32(dev, &w_vals, [b, s, h, d])?);

    // 1. Fused rope_half_split_bshd vs naive 9-node composition.
    let x_fused = Variable::new(Tensor::from_slice_f32(dev, &x_vals, [b, s, h, d])?, true);
    let x_naive = Variable::new(Tensor::from_slice_f32(dev, &x_vals, [b, s, h, d])?, true);

    let y_fused = rope_half_split_bshd(&x_fused, &cos, &sin)?;
    // Must be a single fused autograd node rather than a multi-node `cat` composition.
    assert_eq!(y_fused.grad_fn_name(), Some("rope_half_split_bshd"));

    let y_naive = naive_half_split_rope(&x_naive, &cos, &sin)?;

    let yf_v = y_fused.data().to_vec_f32()?;
    let yn_v = y_naive.data().to_vec_f32()?;
    for (i, (&a, &b_v)) in yf_v.iter().zip(&yn_v).enumerate() {
        assert!(
            (a - b_v).abs() < 1e-5,
            "rope fwd mismatch at {i}: {a} vs {b_v}"
        );
    }

    y_fused.mul(&w)?.sum_all()?.backward()?;
    y_naive.mul(&w)?.sum_all()?.backward()?;
    let gf = x_fused.grad().context("fused grad")?.to_vec_f32()?;
    let gn_v = x_naive.grad().context("naive grad")?.to_vec_f32()?;
    for (i, (&a, &b_v)) in gf.iter().zip(&gn_v).enumerate() {
        assert!(
            (a - b_v).abs() < 1e-5,
            "rope bwd mismatch at {i}: {a} vs {b_v}"
        );
    }

    // 2. Higher-order create_graph check: d^2/dx^2 of 0.5 * sum(rope(x)^2) == 1 (orthogonality!).
    let x_ho = Variable::new(Tensor::from_slice_f32(dev, &x_vals, [b, s, h, d])?, true);
    let y_ho = rope_half_split_bshd(&x_ho, &cos, &sin)?;
    let energy = y_ho.mul(&y_ho)?.sum_all()?.mul_scalar(0.5)?;
    let first = grad(&[&energy], &[&x_ho], None, true, true)?[0]
        .clone()
        .context("first grad")?;
    let second = grad(&[&first.sum_all()?], &[&x_ho], None, false, false)?[0]
        .clone()
        .context("second grad")?;
    for (i, &v) in second.data().to_vec_f32()?.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 1e-4,
            "higher-order orthogonality mismatch at {i}: got {v}"
        );
    }

    // 3. Fused rope_1d fast path on [B, S, H, D] with [1, S, 1, D/2] cos/sin builds 1 GradNode.
    let cos4 = cos.reshape([1, s, 1, half])?;
    let sin4 = sin.reshape([1, s, 1, half])?;
    let x_r1 = Variable::new(Tensor::from_slice_f32(dev, &x_vals, [b, s, h, d])?, true);
    let y_r1 = rope_1d(&x_r1, &cos4, &sin4)?;
    assert_eq!(y_r1.grad_fn_name(), Some("rope_1d"));
    y_r1.mul(&w)?.sum_all()?.backward()?;
    let g_r1 = x_r1.grad().context("r1 grad")?.to_vec_f32()?;
    for (i, (&a, &b_v)) in g_r1.iter().zip(&gn_v).enumerate() {
        assert!(
            (a - b_v).abs() < 1e-5,
            "rope_1d bwd mismatch at {i}: {a} vs {b_v}"
        );
    }
    Ok(())
}

/// Exact FP32 reference for cross-entropy with optional bias, softcap, temperature,
/// label smoothing, per-token weights, and `CCE_IGNORE_INDEX`.
#[allow(clippy::too_many_arguments)]
fn naive_cce_ref(
    h_bf16_f32: &[f32],
    w_bf16_f32: &[f32],
    b_bf16_f32: Option<&[f32]>,
    targets: &[u32],
    weights: &[f32],
    s: usize,
    v: usize,
    d: usize,
    softcap: f32,
    temperature: f32,
    label_smoothing: f32,
) -> (f32, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut total_loss = 0.0_f64;
    let mut dh = vec![0.0_f64; s * d];
    let mut dw = vec![0.0_f64; v * d];
    let mut db = vec![0.0_f64; v];
    let inv_t = 1.0_f64 / f64::from(temperature);
    let eps = f64::from(label_smoothing);
    let cap = f64::from(softcap);

    for r in 0..s {
        let tgt = targets[r];
        if tgt == CCE_IGNORE_INDEX {
            continue;
        }
        let rw = f64::from(weights[r]);
        let mut z_raw = vec![0.0_f64; v];
        let mut s_val = vec![0.0_f64; v];
        let mut max_s = f64::NEG_INFINITY;
        for j in 0..v {
            let mut acc = b_bf16_f32.map_or(0.0_f64, |b| f64::from(b[j]));
            for k in 0..d {
                acc += f64::from(h_bf16_f32[r * d + k]) * f64::from(w_bf16_f32[j * d + k]);
            }
            z_raw[j] = acc;
            let sc = if cap > 0.0 {
                cap * (acc / cap).tanh()
            } else {
                acc
            };
            let sv = sc * inv_t;
            s_val[j] = sv;
            if sv > max_s {
                max_s = sv;
            }
        }
        let sum_exp: f64 = s_val.iter().map(|&sv| (sv - max_s).exp()).sum();
        let lse = max_s + sum_exp.ln();
        let mean_s: f64 = s_val.iter().sum::<f64>() / (v as f64);
        let lp_tgt = s_val[tgt as usize] - lse;
        let lp_smooth = (1.0 - eps) * lp_tgt + eps * (mean_s - lse);
        total_loss += rw * (-lp_smooth);

        for j in 0..v {
            let prob = (s_val[j] - lse).exp();
            let q = if j == tgt as usize {
                (1.0 - eps) + eps / (v as f64)
            } else {
                eps / (v as f64)
            };
            let sc_deriv = if cap > 0.0 {
                let th = (z_raw[j] / cap).tanh();
                1.0 - th * th
            } else {
                1.0
            };
            let dz = rw * inv_t * (prob - q) * sc_deriv;
            db[j] += dz;
            for k in 0..d {
                dh[r * d + k] += dz * f64::from(w_bf16_f32[j * d + k]);
                dw[j * d + k] += dz * f64::from(h_bf16_f32[r * d + k]);
            }
        }
    }
    (
        total_loss as f32,
        dh.into_iter().map(|x| x as f32).collect(),
        dw.into_iter().map(|x| x as f32).collect(),
        db.into_iter().map(|x| x as f32).collect(),
    )
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn check_fused_cce_extended<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> Result<()> {
    let train_ops = Arc::new(dev.backend().load_train_ops()?);

    // Case 1: Combined bias + label_smoothing + masked/weighted token_weights + ignore index +
    // softcap + temperature.
    let (s, v, d) = (10, 96, 32);
    let h_vals = det_vec(s * d, 501, -0.7, 0.7);
    let w_vals = det_vec(v * d, 502, -0.5, 0.5);
    let b_vals = det_vec(v, 503, -0.4, 0.4);
    let targets_u32: Vec<u32> = vec![3, 17, CCE_IGNORE_INDEX, 95, 0, 42, 11, 88, 5, 64];
    let token_w_vals: Vec<f32> = vec![0.25, 0.10, 0.50, 0.0, 0.15, 0.20, 0.0, 0.10, 0.05, 0.15];

    // Round inputs through BF16 once so reference compares against the exact BF16 inputs CCE sees.
    let h_t = Tensor::from_slice_f32(dev, &h_vals, [s, d])?.to_dtype(DType::BF16)?;
    let w_t = Tensor::from_slice_f32(dev, &w_vals, [v, d])?.to_dtype(DType::BF16)?;
    let b_t = Tensor::from_slice_f32(dev, &b_vals, [v])?.to_dtype(DType::BF16)?;
    let h_q = h_t.to_dtype(DType::F32)?.to_vec_f32()?;
    let w_q = w_t.to_dtype(DType::F32)?.to_vec_f32()?;
    let b_q = b_t.to_dtype(DType::F32)?.to_vec_f32()?;

    let targets_i32: Vec<i32> = targets_u32.iter().map(|&t| t as i32).collect();
    let tgt_t = Tensor::from_slice_i32(dev, &targets_i32, [s])?;
    let tw_t = Tensor::from_slice_f32(dev, &token_w_vals, [s])?;

    let h_var = Variable::new(h_t.to_dtype(DType::F32)?, true);
    let w_var = Variable::new(w_t.to_dtype(DType::F32)?, true);
    let b_var = Variable::new(b_t.to_dtype(DType::F32)?, true);

    let softcap = 20.0_f32;
    let temperature = 1.25_f32;
    let label_smoothing = 0.15_f32;
    let upstream_scale = 2.5_f32;

    let loss = FusedAppleCceFn::apply_with_options(
        Arc::clone(&train_ops),
        &h_var,
        &w_var,
        &tgt_t,
        FusedAppleCceOptions {
            softcap,
            temperature,
            label_smoothing,
            bias: Some(&b_var),
            token_weights: Some(&tw_t),
        },
    )?;
    let loss_val = loss.data().item_f32()?;
    loss.mul_scalar(upstream_scale)?.backward()?;

    let (ref_loss, ref_dh, ref_dw, ref_db) = naive_cce_ref(
        &h_q,
        &w_q,
        Some(&b_q),
        &targets_u32,
        &token_w_vals,
        s,
        v,
        d,
        softcap,
        temperature,
        label_smoothing,
    );
    assert!(
        (loss_val - ref_loss).abs() < 2e-2,
        "CCE loss mismatch: got={loss_val}, ref={ref_loss}"
    );
    let got_dh = h_var.grad().context("dh")?.to_vec_f32()?;
    let got_dw = w_var.grad().context("dw")?.to_vec_f32()?;
    let got_db = b_var.grad().context("db")?.to_vec_f32()?;
    let scaled_dh: Vec<f32> = ref_dh.iter().map(|&x| x * upstream_scale).collect();
    let scaled_dw: Vec<f32> = ref_dw.iter().map(|&x| x * upstream_scale).collect();
    let scaled_db: Vec<f32> = ref_db.iter().map(|&x| x * upstream_scale).collect();

    let err_dh = max_abs_err(&got_dh, &scaled_dh);
    let err_dw = max_abs_err(&got_dw, &scaled_dw);
    let err_db = max_abs_err(&got_db, &scaled_db);
    assert!(err_dh < 5e-2, "CCE dh max abs err too high: {err_dh}");
    assert!(err_dw < 5e-2, "CCE dw max abs err too high: {err_dw}");
    assert!(err_db < 5e-2, "CCE db max abs err too high: {err_db}");

    // Masked row (token_weights[3] == 0.0) and ignore row (targets[2] == IGNORE) must have 0 dH.
    for row in [2usize, 3] {
        let row_max = got_dh[row * d..(row + 1) * d]
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            row_max < 1e-6,
            "masked/ignored row {row} had non-zero dh {row_max}"
        );
    }

    // Case 2: Multi-tile vocabulary (V = 4224 > default chunk_v = 4096) with label smoothing +
    // bias.
    let (ms, mv, md) = (4, 4224, 16);
    let mh_vals = det_vec(ms * md, 601, -0.5, 0.5);
    let mw_vals = det_vec(mv * md, 602, -0.3, 0.3);
    let mb_vals = det_vec(mv, 603, -0.2, 0.2);
    // Targets span both tile 0 (< 4096) and tile 1 (>= 4096).
    let mtgt_vals: Vec<u32> = vec![12, 4095, 4096, 4223];
    let mtw_vals: Vec<f32> = vec![0.4, 0.1, 0.3, 0.2];

    let mh_t = Tensor::from_slice_f32(dev, &mh_vals, [ms, md])?.to_dtype(DType::BF16)?;
    let mw_t = Tensor::from_slice_f32(dev, &mw_vals, [mv, md])?.to_dtype(DType::BF16)?;
    let mb_t = Tensor::from_slice_f32(dev, &mb_vals, [mv])?.to_dtype(DType::BF16)?;
    let mh_q = mh_t.to_dtype(DType::F32)?.to_vec_f32()?;
    let mw_q = mw_t.to_dtype(DType::F32)?.to_vec_f32()?;
    let mb_q = mb_t.to_dtype(DType::F32)?.to_vec_f32()?;

    let mtgt_i32: Vec<i32> = mtgt_vals.iter().map(|&t| t as i32).collect();
    let mtgt_t = Tensor::from_slice_i32(dev, &mtgt_i32, [ms])?;
    let mtw_t = Tensor::from_slice_f32(dev, &mtw_vals, [ms])?;
    let mh_var = Variable::new(mh_t.to_dtype(DType::F32)?, true);
    let mw_var = Variable::new(mw_t.to_dtype(DType::F32)?, true);
    let mb_var = Variable::new(mb_t.to_dtype(DType::F32)?, true);

    let mloss = FusedAppleCceFn::apply_with_options(
        Arc::clone(&train_ops),
        &mh_var,
        &mw_var,
        &mtgt_t,
        FusedAppleCceOptions {
            softcap: 0.0,
            temperature: 1.0,
            label_smoothing: 0.1,
            bias: Some(&mb_var),
            token_weights: Some(&mtw_t),
        },
    )?;
    let mloss_val = mloss.data().item_f32()?;
    mloss.backward()?;

    let (mref_loss, mref_dh, mref_dw, mref_db) = naive_cce_ref(
        &mh_q,
        &mw_q,
        Some(&mb_q),
        &mtgt_vals,
        &mtw_vals,
        ms,
        mv,
        md,
        0.0,
        1.0,
        0.1,
    );
    assert!(
        (mloss_val - mref_loss).abs() < 5e-2,
        "multi-tile CCE loss mismatch: got={mloss_val}, ref={mref_loss}"
    );
    assert!(max_abs_err(&mh_var.grad().context("mdh")?.to_vec_f32()?, &mref_dh) < 5e-2);
    assert!(max_abs_err(&mw_var.grad().context("mdw")?.to_vec_f32()?, &mref_dw) < 5e-2);
    assert!(max_abs_err(&mb_var.grad().context("mdb")?.to_vec_f32()?, &mref_db) < 5e-2);

    // Case 3: Backwards-compatible FusedAppleCceFn::apply matches uniform weights & 0 smoothing.
    let h_bc = Variable::new(h_t.to_dtype(DType::F32)?, true);
    let w_bc = Variable::new(w_t.to_dtype(DType::F32)?, true);
    let loss_bc = FusedAppleCceFn::apply(Arc::clone(&train_ops), &h_bc, &w_bc, &tgt_t, 0.0, 1.0)?;
    let uniform_w = vec![1.0_f32 / (s as f32); s];
    let (bc_ref_loss, _, _, _) = naive_cce_ref(
        &h_q,
        &w_q,
        None,
        &targets_u32,
        &uniform_w,
        s,
        v,
        d,
        0.0,
        1.0,
        0.0,
    );
    assert!((loss_bc.data().item_f32()? - bc_ref_loss).abs() < 2e-2);

    // Case 4: Validation errors for invalid label_smoothing, bias shape, and token_weights shape.
    assert!(
        FusedAppleCceFn::apply_with_options(
            Arc::clone(&train_ops),
            &h_bc,
            &w_bc,
            &tgt_t,
            FusedAppleCceOptions {
                label_smoothing: 1.0,
                ..FusedAppleCceOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        FusedAppleCceFn::apply_with_options(
            Arc::clone(&train_ops),
            &h_bc,
            &w_bc,
            &tgt_t,
            FusedAppleCceOptions {
                label_smoothing: -0.1,
                ..FusedAppleCceOptions::default()
            }
        )
        .is_err()
    );
    let bad_bias = Variable::new(Tensor::zeros(dev, [v + 1], DType::F32)?, true);
    assert!(
        FusedAppleCceFn::apply_with_options(
            Arc::clone(&train_ops),
            &h_bc,
            &w_bc,
            &tgt_t,
            FusedAppleCceOptions {
                bias: Some(&bad_bias),
                ..FusedAppleCceOptions::default()
            }
        )
        .is_err()
    );
    let bad_tw = Tensor::zeros(dev, [s + 1], DType::F32)?;
    assert!(
        FusedAppleCceFn::apply_with_options(
            train_ops,
            &h_bc,
            &w_bc,
            &tgt_t,
            FusedAppleCceOptions {
                token_weights: Some(&bad_tw),
                ..FusedAppleCceOptions::default()
            }
        )
        .is_err()
    );

    Ok(())
}

#[test]
fn test_should_match_gather_backward_parity_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_gather_backward_parity(&dev, false)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_gather_backward_zero_sync_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_gather_backward_parity(&dev, true)
}

#[test]
fn test_should_match_rope_half_split_autograd_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_rope_half_split_autograd(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_rope_half_split_autograd_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_rope_half_split_autograd(&dev)
}

#[test]
fn test_should_match_extended_fused_apple_cce_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_fused_cce_extended(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_extended_fused_apple_cce_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_fused_cce_extended(&dev)
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal micro-benchmark for clade:IDEA-666 before/after latency deltas"]
fn bench_metal_idea_666_deltas() -> Result<()> {
    use std::time::Instant;

    use tensa_core::Placement;

    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;

    // 1. Variable-length Metal buffer pool churn: tight cap (eviction) vs 4 GiB default cap.
    let sizes = [
        4 * 1024 * 1024,
        6 * 1024 * 1024,
        8 * 1024 * 1024,
        10 * 1024 * 1024,
        12 * 1024 * 1024,
        16 * 1024 * 1024,
    ];
    dev.trim_cache();
    dev.set_max_cached_bytes(16 * 1024 * 1024);
    let m0 = dev.allocator_stats().cache_misses;
    let t_tight = Instant::now();
    for _ in 0..20 {
        let mut live = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
        drop(live);
    }
    let dt_tight_ms = t_tight.elapsed().as_secs_f64() * 1e3;
    let tight_misses = dev.allocator_stats().cache_misses - m0;

    dev.trim_cache();
    dev.set_max_cached_bytes(4 * 1024 * 1024 * 1024);
    // 1 warm pass to populate buckets
    {
        let mut live = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
    }
    let m1 = dev.allocator_stats().cache_misses;
    let h1 = dev.allocator_stats().cache_hits;
    let t_wide = Instant::now();
    for _ in 0..20 {
        let mut live = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
        drop(live);
    }
    let dt_wide_ms = t_wide.elapsed().as_secs_f64() * 1e3;
    let wide_misses = dev.allocator_stats().cache_misses - m1;
    let wide_hits = dev.allocator_stats().cache_hits - h1;
    eprintln!(
        "[IDEA-666 Metal Allocator] tight_cap(16MiB): {dt_tight_ms:.2}ms (misses={tight_misses}) \
         vs 4GiB_cap: {dt_wide_ms:.2}ms (hits={wide_hits}, misses={wide_misses}, speedup={:.2}x)",
        dt_tight_ms / dt_wide_ms.max(1e-6)
    );

    // 2. Half-split RoPE forward+backward: 9-node naive vs 1-node fused `rope_half_split_bshd`.
    let (b, s, h, d) = (8, 256, 8, 64);
    let half = d / 2;
    let x_vals = det_vec(b * s * h * d, 901, -1.0, 1.0);
    let w_vals = det_vec(b * s * h * d, 902, -1.0, 1.0);
    let cos_v = det_vec(s * half, 903, -1.0, 1.0);
    let sin_v = det_vec(s * half, 904, -1.0, 1.0);
    let x_t = Tensor::from_slice_f32(&dev, &x_vals, [b, s, h, d])?;
    let w_var = Variable::constant(Tensor::from_slice_f32(&dev, &w_vals, [b, s, h, d])?);
    let cos = Tensor::from_slice_f32(&dev, &cos_v, [s, half])?;
    let sin = Tensor::from_slice_f32(&dev, &sin_v, [s, half])?;

    // Warmup both
    for _ in 0..3 {
        let xv = Variable::new(x_t.clone(), true);
        naive_half_split_rope(&xv, &cos, &sin)?
            .mul(&w_var)?
            .sum_all()?
            .backward()?;
        let xv2 = Variable::new(x_t.clone(), true);
        rope_half_split_bshd(&xv2, &cos, &sin)?
            .mul(&w_var)?
            .sum_all()?
            .backward()?;
    }
    dev.flush()?;

    let iters = 30;
    let t_naive = Instant::now();
    for _ in 0..iters {
        let xv = Variable::new(x_t.clone(), true);
        naive_half_split_rope(&xv, &cos, &sin)?
            .mul(&w_var)?
            .sum_all()?
            .backward()?;
    }
    dev.flush()?;
    let dt_naive_ms = t_naive.elapsed().as_secs_f64() * 1e3 / f64::from(iters);

    let t_fused = Instant::now();
    for _ in 0..iters {
        let xv = Variable::new(x_t.clone(), true);
        rope_half_split_bshd(&xv, &cos, &sin)?
            .mul(&w_var)?
            .sum_all()?
            .backward()?;
    }
    dev.flush()?;
    let dt_fused_ms = t_fused.elapsed().as_secs_f64() * 1e3 / f64::from(iters);
    eprintln!(
        "[IDEA-666 Metal RoPE [8,256,8,64] fwd+bwd] naive_9node={dt_naive_ms:.3}ms/iter vs \
         fused_1node={dt_fused_ms:.3}ms/iter (speedup={:.2}x)",
        dt_naive_ms / dt_fused_ms.max(1e-6)
    );
    Ok(())
}
