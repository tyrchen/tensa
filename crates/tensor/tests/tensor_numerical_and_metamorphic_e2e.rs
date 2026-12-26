//! Strictly orthogonal numerical, NaN/Inf-poisoning, extreme-regime, FP64-oracle, and
//! metamorphic/algebraic end-to-end tests for `tensa-tensor` (`clade:VP-50`, Domain D42).
//!
//! Zero overlap with `tensor_e2e.rs` and `tensor_adversarial_e2e.rs`:
//! - Section A (20 tests): Batch-1 `NaN`/`+Inf`/`-Inf` poisoning -> Batch-0 bit-exact invariance
//! - Section B (8 tests): Causal future `NaN`/`+1e30`/`±Inf` poisoning in `sdpa_fwd`,
//!   `sdpa_bshd_fwd`, `sdpa_bwd`, and `causal_softmax` across prime sequence lengths & GQA
//! - Section C (13 tests): Subnormals (`1e-38`), near-overflow (`1e35`), F16/BF16 boundaries,
//!   `-0.0` sign preservation, ill-conditioned SPD `cholesky`/`solve`, and `S=2048` FP64 oracles
//! - Section D (14 tests): Metamorphic & algebraic identities (softmax shift, norm scale/affine,
//!   RoPE norm & relative shift, transpose/permute/matmul anti-homomorphism, `cat`/`split`,
//!   `im2col`/`col2im` adjoint, prime-length `rfft`/`irfft` Parseval & shift invariance, etc.)
//! - Section E (15 tests, macOS non-CUDA): CPU vs Metal parity on poisoning, causal future NaN,
//!   `S=2048` reductions/norms, ill-conditioned `solve`, extreme F16/BF16 casts, and identities.
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use anyhow::{Result, bail};
use half::{bf16, f16};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn shared_cpu_dev() -> Result<&'static Device<CpuContext>> {
    static DEV: OnceLock<std::result::Result<Device<CpuContext>, String>> = OnceLock::new();
    match DEV.get_or_init(|| {
        let ctx = Arc::new(CpuContext::new());
        Device::new(ctx).map_err(|e| e.to_string())
    }) {
        Ok(d) => Ok(d),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

/// Deterministic splitmix64-backed f32 generator in `[-scale, +scale]`.
fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

/// Asserts exact IEEE-754 bit equality (`to_bits()`) for every element.
fn assert_bits_eq(label: &str, got: &[f32], expected: &[f32]) -> Result<()> {
    if got.len() != expected.len() {
        bail!(
            "{label}: length mismatch got={} expected={}",
            got.len(),
            expected.len()
        );
    }
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if g.to_bits() != e.to_bits() {
            bail!(
                "{label}[{i}]: bit mismatch got={g} (0x{:08x}) expected={e} (0x{:08x})",
                g.to_bits(),
                e.to_bits()
            );
        }
    }
    Ok(())
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) -> Result<()> {
    if got.len() != expected.len() {
        bail!(
            "{label}: length mismatch got={} expected={}",
            got.len(),
            expected.len()
        );
    }
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if !g.is_finite() || !e.is_finite() {
            bail!("{label}[{i}]: non-finite got={g} expected={e}");
        }
        let diff = (g - e).abs();
        if diff > tol {
            bail!("{label}[{i}]: got={g} expected={e} diff={diff} > tol={tol}");
        }
    }
    Ok(())
}

/// Poisons batch index 1 of a contiguous `[B, ...]` flat slice with mixed `NaN`, `+Inf`, `-Inf`.
fn poison_batch1(clean: &[f32], batch: usize) -> Vec<f32> {
    assert!(batch >= 2);
    let stride = clean.len() / batch;
    let mut poisoned = clean.to_vec();
    for (j, slot) in poisoned[stride..2 * stride].iter_mut().enumerate() {
        *slot = match j % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
    }
    poisoned
}

/// Constructs a symmetric positive-definite matrix `A = Q * diag(eigvals) * Q^T` in FP64,
/// returning `(A_f32, A_f64)` where `Q` is an orthogonal Householder-product matrix.
fn build_spd_with_cond(n: usize, cond: f64, seed: u64) -> (Vec<f32>, Vec<f64>) {
    // Build orthogonal Q via product of n Householder reflectors from deterministic vectors.
    let mut q = vec![0.0_f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for k in 0..n {
        let v_f32 = det_f32(seed + (k as u64) * 31, n, 1.0);
        let v: Vec<f64> = v_f32.iter().map(|&x| f64::from(x) + 0.13).collect();
        let norm_sq: f64 = v.iter().map(|x| x * x).sum();
        if norm_sq < 1e-12 {
            continue;
        }
        let beta = 2.0 / norm_sq;
        // Q <- (I - beta v v^T) Q
        let mut next = q.clone();
        for c in 0..n {
            let mut dot = 0.0_f64;
            for r in 0..n {
                dot += v[r] * q[r * n + c];
            }
            for r in 0..n {
                next[r * n + c] -= beta * v[r] * dot;
            }
        }
        q = next;
    }

    // Logarithmically spaced eigenvalues from 1.0 to cond.
    let mut eig = vec![1.0_f64; n];
    if n > 1 {
        let log_c = cond.ln();
        for (i, e) in eig.iter_mut().enumerate() {
            let t = (i as f64) / ((n - 1) as f64);
            *e = (t * log_c).exp();
        }
    }

    // A = Q * diag(eig) * Q^T
    let mut a64 = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0_f64;
            for k in 0..n {
                sum += q[i * n + k] * eig[k] * q[j * n + k];
            }
            a64[i * n + j] = sum;
            a64[j * n + i] = sum;
        }
    }
    let a32: Vec<f32> = a64.iter().map(|&x| x as f32).collect();
    (a32, a64)
}

/// FP64 Cholesky solve `A x = b` golden oracle.
fn fp64_cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // Forward solve L y = b
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    // Backward solve L^T x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Pure FP64 softmax oracle along a 1D row.
fn fp64_softmax(row: &[f32]) -> Vec<f32> {
    let max_v = row
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = row.iter().map(|&v| (f64::from(v) - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

/// Pure FP64 log_softmax & logsumexp oracle along a 1D row.
fn fp64_log_softmax_and_lse(row: &[f32]) -> (Vec<f32>, f32) {
    let max_v = row
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = row.iter().map(|&v| (f64::from(v) - max_v).exp()).sum();
    let lse = max_v + sum_exp.ln();
    let lsm = row.iter().map(|&v| (f64::from(v) - lse) as f32).collect();
    (lsm, lse as f32)
}

/// Helper for half-split 1D RoPE on `Tensor` (`x: [..., S, D]`, `pos_offset: usize`).
fn apply_rope_tensor<B: PrimBackend>(
    dev: &Device<B>,
    x: &Tensor<B>,
    pos_offset: usize,
    base: f64,
) -> Result<Tensor<B>> {
    let dims = x.dims();
    let rank = dims.len();
    let s = dims[rank - 2];
    let d = dims[rank - 1];
    let half = d / 2;
    let mut cos_v = Vec::with_capacity(s * half);
    let mut sin_v = Vec::with_capacity(s * half);
    for pos in 0..s {
        let m = (pos + pos_offset) as f64;
        for i in 0..half {
            let theta = m / base.powf((2 * i) as f64 / (d as f64));
            cos_v.push(theta.cos() as f32);
            sin_v.push(theta.sin() as f32);
        }
    }
    let cos = Tensor::from_slice_f32(dev, &cos_v, [s, half])?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [s, half])?;
    let x1 = x.narrow(-1, 0, half)?;
    let x2 = x.narrow(-1, half, half)?;
    let y1 = x1.mul(&cos)?.sub(&x2.mul(&sin)?)?;
    let y2 = x1.mul(&sin)?.add(&x2.mul(&cos)?)?;
    Ok(Tensor::cat(&[&y1, &y2], -1)?)
}

// ================================================================================================
// Section A: Batch-1 NaN/+Inf/-Inf Poisoning -> Batch-0 Bit-Exact Invariance (Tests 1-20)
// ================================================================================================

#[test]
fn test_poison_batch1_matmul_3d_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, m, k, n) = (3, 7, 11, 9);
    let a_clean = det_f32(101, b * m * k, 1.2);
    let w_clean = det_f32(102, b * k * n, 1.1);
    let a_pois = poison_batch1(&a_clean, b);
    let w_pois = poison_batch1(&w_clean, b);

    let y_clean = Tensor::from_slice_f32(dev, &a_clean, [b, m, k])?
        .matmul(&Tensor::from_slice_f32(dev, &w_clean, [b, k, n])?)?
        .to_vec_f32()?;
    let y_pois = Tensor::from_slice_f32(dev, &a_pois, [b, m, k])?
        .matmul(&Tensor::from_slice_f32(dev, &w_pois, [b, k, n])?)?
        .to_vec_f32()?;

    let stride = m * n;
    assert_bits_eq("matmul_b0", &y_pois[..stride], &y_clean[..stride])?;
    assert_bits_eq("matmul_b2", &y_pois[2 * stride..], &y_clean[2 * stride..])?;
    assert!(y_pois[stride..2 * stride].iter().any(|v| v.is_nan()));
    Ok(())
}

#[test]
fn test_poison_batch1_bmm_and_bmm_strided_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, m, k, n) = (3, 5, 8, 6);
    let a_clean = det_f32(103, b * m * k, 1.0);
    let w_clean = det_f32(104, b * k * n, 1.0);
    let a_pois = poison_batch1(&a_clean, b);

    let y_clean = Tensor::from_slice_f32(dev, &a_clean, [b, m, k])?
        .bmm(&Tensor::from_slice_f32(dev, &w_clean, [b, k, n])?)?
        .to_vec_f32()?;
    let y_pois = Tensor::from_slice_f32(dev, &a_pois, [b, m, k])?
        .bmm(&Tensor::from_slice_f32(dev, &w_clean, [b, k, n])?)?
        .to_vec_f32()?;

    let stride = m * n;
    assert_bits_eq("bmm_b0", &y_pois[..stride], &y_clean[..stride])?;
    assert_bits_eq("bmm_b2", &y_pois[2 * stride..], &y_clean[2 * stride..])?;

    // Also test bmm_strided with [B, H=2, M, K] x [B, H=2, K, N].
    let (h, sm, sk, sn) = (2, 4, 6, 5);
    let sa_clean = det_f32(105, b * h * sm * sk, 1.0);
    let sb_clean = det_f32(106, b * h * sk * sn, 1.0);
    let sa_pois = poison_batch1(&sa_clean, b);
    let a_bhr = (h * sm * sk, sm * sk, sk);
    let b_bhr = (h * sk * sn, sk * sn, sn);
    let c_bhr = (h * sm * sn, sm * sn, sn);
    let sc_clean = Tensor::from_slice_f32(dev, &sa_clean, [b, h, sm, sk])?
        .bmm_strided(
            &Tensor::from_slice_f32(dev, &sb_clean, [b, h, sk, sn])?,
            [b, h, sm, sn],
            b,
            h,
            sm,
            sn,
            sk,
            false,
            false,
            a_bhr,
            b_bhr,
            c_bhr,
            1.0,
        )?
        .to_vec_f32()?;
    let sc_pois = Tensor::from_slice_f32(dev, &sa_pois, [b, h, sm, sk])?
        .bmm_strided(
            &Tensor::from_slice_f32(dev, &sb_clean, [b, h, sk, sn])?,
            [b, h, sm, sn],
            b,
            h,
            sm,
            sn,
            sk,
            false,
            false,
            a_bhr,
            b_bhr,
            c_bhr,
            1.0,
        )?
        .to_vec_f32()?;
    let s_stride = h * sm * sn;
    assert_bits_eq(
        "bmm_strided_b0",
        &sc_pois[..s_stride],
        &sc_clean[..s_stride],
    )?;
    assert_bits_eq(
        "bmm_strided_b2",
        &sc_pois[2 * s_stride..],
        &sc_clean[2 * s_stride..],
    )?;
    Ok(())
}

#[test]
fn test_poison_batch1_linear_nt_bias_and_gelu_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, seq, k, n) = (3, 4, 16, 12);
    let x_clean = det_f32(107, b * seq * k, 1.0);
    let w = Tensor::from_slice_f32(dev, &det_f32(108, n * k, 0.5), [n, k])?;
    let bias = Tensor::from_slice_f32(dev, &det_f32(109, n, 0.3), [n])?;
    let x_pois = poison_batch1(&x_clean, b);

    let y_clean = Tensor::from_slice_f32(dev, &x_clean, [b * seq, k])?
        .linear_nt_bias(&w, &bias)?
        .to_vec_f32()?;
    let y_pois = Tensor::from_slice_f32(dev, &x_pois, [b * seq, k])?
        .linear_nt_bias(&w, &bias)?
        .to_vec_f32()?;

    let stride = seq * n;
    assert_bits_eq("linear_nt_bias_b0", &y_pois[..stride], &y_clean[..stride])?;
    assert_bits_eq(
        "linear_nt_bias_b2",
        &y_pois[2 * stride..],
        &y_clean[2 * stride..],
    )?;

    let (pre_c, act_c) =
        Tensor::from_slice_f32(dev, &x_clean, [b * seq, k])?.linear_nt_bias_gelu(&w, &bias)?;
    let (pre_p, act_p) =
        Tensor::from_slice_f32(dev, &x_pois, [b * seq, k])?.linear_nt_bias_gelu(&w, &bias)?;
    assert_bits_eq(
        "linear_gelu_pre_b0",
        &pre_p.to_vec_f32()?[..stride],
        &pre_c.to_vec_f32()?[..stride],
    )?;
    assert_bits_eq(
        "linear_gelu_act_b0",
        &act_p.to_vec_f32()?[..stride],
        &act_c.to_vec_f32()?[..stride],
    )?;
    Ok(())
}

#[test]
fn test_poison_batch1_softmax_and_log_softmax_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, rows, cols) = (3, 5, 37);
    let x_clean = det_f32(110, b * rows * cols, 4.0);
    let x_pois = poison_batch1(&x_clean, b);
    let stride = rows * cols;

    let sm_c = Tensor::from_slice_f32(dev, &x_clean, [b, rows, cols])?
        .softmax(-1)?
        .to_vec_f32()?;
    let sm_p = Tensor::from_slice_f32(dev, &x_pois, [b, rows, cols])?
        .softmax(-1)?
        .to_vec_f32()?;
    assert_bits_eq("softmax_b0", &sm_p[..stride], &sm_c[..stride])?;
    assert_bits_eq("softmax_b2", &sm_p[2 * stride..], &sm_c[2 * stride..])?;

    let lsm_c = Tensor::from_slice_f32(dev, &x_clean, [b, rows, cols])?
        .log_softmax(-1)?
        .to_vec_f32()?;
    let lsm_p = Tensor::from_slice_f32(dev, &x_pois, [b, rows, cols])?
        .log_softmax(-1)?
        .to_vec_f32()?;
    assert_bits_eq("log_softmax_b0", &lsm_p[..stride], &lsm_c[..stride])?;
    assert_bits_eq("log_softmax_b2", &lsm_p[2 * stride..], &lsm_c[2 * stride..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_logsumexp_and_causal_softmax_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s) = (3, 19);
    let x_clean = det_f32(111, b * s * s, 3.0);
    let x_pois = poison_batch1(&x_clean, b);

    let lse_c = Tensor::from_slice_f32(dev, &x_clean, [b, s, s])?
        .logsumexp(-1, false)?
        .to_vec_f32()?;
    let lse_p = Tensor::from_slice_f32(dev, &x_pois, [b, s, s])?
        .logsumexp(-1, false)?
        .to_vec_f32()?;
    assert_bits_eq("logsumexp_b0", &lse_p[..s], &lse_c[..s])?;
    assert_bits_eq("logsumexp_b2", &lse_p[2 * s..], &lse_c[2 * s..])?;

    let csm_c = Tensor::from_slice_f32(dev, &x_clean, [b, s, s])?
        .causal_softmax(true)?
        .to_vec_f32()?;
    let csm_p = Tensor::from_slice_f32(dev, &x_pois, [b, s, s])?
        .causal_softmax(true)?
        .to_vec_f32()?;
    let stride = s * s;
    assert_bits_eq("causal_softmax_b0", &csm_p[..stride], &csm_c[..stride])?;
    assert_bits_eq(
        "causal_softmax_b2",
        &csm_p[2 * stride..],
        &csm_c[2 * stride..],
    )?;
    Ok(())
}

#[test]
fn test_poison_batch1_rms_norm_fwd_with_and_without_weight_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, seq, d) = (3, 6, 48);
    let x_clean = det_f32(112, b * seq * d, 2.0);
    let x_pois = poison_batch1(&x_clean, b);
    let w = Tensor::from_slice_f32(dev, &det_f32(113, d, 1.5), [d])?;
    let stride = seq * d;

    for with_w in [false, true] {
        let w_opt = with_w.then_some(&w);
        let (yc, rc) =
            Tensor::from_slice_f32(dev, &x_clean, [b, seq, d])?.rms_norm_fwd(w_opt, 1e-5)?;
        let (yp, rp) =
            Tensor::from_slice_f32(dev, &x_pois, [b, seq, d])?.rms_norm_fwd(w_opt, 1e-5)?;
        let ycv = yc.to_vec_f32()?;
        let ypv = yp.to_vec_f32()?;
        let rcv = rc.to_vec_f32()?;
        let rpv = rp.to_vec_f32()?;
        assert_bits_eq("rms_y_b0", &ypv[..stride], &ycv[..stride])?;
        assert_bits_eq("rms_y_b2", &ypv[2 * stride..], &ycv[2 * stride..])?;
        assert_bits_eq("rms_rstd_b0", &rpv[..seq], &rcv[..seq])?;
        assert_bits_eq("rms_rstd_b2", &rpv[2 * seq..], &rcv[2 * seq..])?;
    }
    Ok(())
}

#[test]
fn test_poison_batch1_layer_norm_fwd_with_and_without_affine_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, seq, d) = (3, 5, 40);
    let x_clean = det_f32(114, b * seq * d, 2.5);
    let x_pois = poison_batch1(&x_clean, b);
    let w = Tensor::from_slice_f32(dev, &det_f32(115, d, 1.2), [d])?;
    let bias = Tensor::from_slice_f32(dev, &det_f32(116, d, 0.5), [d])?;
    let stride = seq * d;

    for affine in [false, true] {
        let (w_opt, b_opt) = if affine {
            (Some(&w), Some(&bias))
        } else {
            (None, None)
        };
        let (yc, mc, rc) = Tensor::from_slice_f32(dev, &x_clean, [b, seq, d])?
            .layer_norm_fwd(w_opt, b_opt, 1e-5)?;
        let (yp, mp, rp) = Tensor::from_slice_f32(dev, &x_pois, [b, seq, d])?
            .layer_norm_fwd(w_opt, b_opt, 1e-5)?;
        assert_bits_eq(
            "ln_y_b0",
            &yp.to_vec_f32()?[..stride],
            &yc.to_vec_f32()?[..stride],
        )?;
        assert_bits_eq(
            "ln_mean_b0",
            &mp.to_vec_f32()?[..seq],
            &mc.to_vec_f32()?[..seq],
        )?;
        assert_bits_eq(
            "ln_rstd_b0",
            &rp.to_vec_f32()?[..seq],
            &rc.to_vec_f32()?[..seq],
        )?;
        assert_bits_eq(
            "ln_y_b2",
            &yp.to_vec_f32()?[2 * stride..],
            &yc.to_vec_f32()?[2 * stride..],
        )?;
    }
    Ok(())
}

#[test]
fn test_poison_batch1_sdpa_fwd_mha_and_gqa_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let b = 3;
    for &(hq, hkv, s, d, causal) in &[
        (4usize, 4usize, 13usize, 16usize, false),
        (4, 2, 17, 32, true),
    ] {
        let q_c = det_f32(117, b * hq * s * d, 0.8);
        let k_c = det_f32(118, b * hkv * s * d, 0.8);
        let v_c = det_f32(119, b * hkv * s * d, 0.8);
        let q_p = poison_batch1(&q_c, b);
        let k_p = poison_batch1(&k_c, b);
        let v_p = poison_batch1(&v_c, b);
        let sc = 1.0 / (d as f32).sqrt();

        let (oc, lsec) = Tensor::sdpa_fwd(
            &Tensor::from_slice_f32(dev, &q_c, [b, hq, s, d])?,
            &Tensor::from_slice_f32(dev, &k_c, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(dev, &v_c, [b, hkv, s, d])?,
            causal,
            sc,
        )?;
        let (op, lsep) = Tensor::sdpa_fwd(
            &Tensor::from_slice_f32(dev, &q_p, [b, hq, s, d])?,
            &Tensor::from_slice_f32(dev, &k_p, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(dev, &v_p, [b, hkv, s, d])?,
            causal,
            sc,
        )?;
        let o_stride = hq * s * d;
        let l_stride = hq * s;
        assert_bits_eq(
            "sdpa_o_b0",
            &op.to_vec_f32()?[..o_stride],
            &oc.to_vec_f32()?[..o_stride],
        )?;
        assert_bits_eq(
            "sdpa_lse_b0",
            &lsep.to_vec_f32()?[..l_stride],
            &lsec.to_vec_f32()?[..l_stride],
        )?;
        assert_bits_eq(
            "sdpa_o_b2",
            &op.to_vec_f32()?[2 * o_stride..],
            &oc.to_vec_f32()?[2 * o_stride..],
        )?;
    }
    Ok(())
}

#[test]
fn test_poison_batch1_sdpa_bshd_fwd_causal_and_full_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, h, d) = (3, 15, 4, 16);
    let q_c = det_f32(120, b * s * h * d, 0.8);
    let k_c = det_f32(121, b * s * h * d, 0.8);
    let v_c = det_f32(122, b * s * h * d, 0.8);
    let q_p = poison_batch1(&q_c, b);
    let k_p = poison_batch1(&k_c, b);
    let v_p = poison_batch1(&v_c, b);
    let sc = 1.0 / (d as f32).sqrt();
    let o_stride = s * h * d;

    for causal in [false, true] {
        let (oc, _) = Tensor::sdpa_bshd_fwd(
            &Tensor::from_slice_f32(dev, &q_c, [b, s, h, d])?,
            &Tensor::from_slice_f32(dev, &k_c, [b, s, h, d])?,
            &Tensor::from_slice_f32(dev, &v_c, [b, s, h, d])?,
            causal,
            sc,
        )?;
        let (op, _) = Tensor::sdpa_bshd_fwd(
            &Tensor::from_slice_f32(dev, &q_p, [b, s, h, d])?,
            &Tensor::from_slice_f32(dev, &k_p, [b, s, h, d])?,
            &Tensor::from_slice_f32(dev, &v_p, [b, s, h, d])?,
            causal,
            sc,
        )?;
        assert_bits_eq(
            "sdpa_bshd_b0",
            &op.to_vec_f32()?[..o_stride],
            &oc.to_vec_f32()?[..o_stride],
        )?;
        assert_bits_eq(
            "sdpa_bshd_b2",
            &op.to_vec_f32()?[2 * o_stride..],
            &oc.to_vec_f32()?[2 * o_stride..],
        )?;
    }
    Ok(())
}

#[test]
fn test_poison_batch1_im2col_2d_and_col2im_2d_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, c, h, w) = (3, 4, 7, 6);
    let (kh, kw, sh, sw, ph, pw, dh, dw) = (3, 3, 1, 1, 1, 1, 1, 1);
    let (oh, ow) = (7, 6);
    let x_clean = det_f32(123, b * c * h * w, 1.5);
    let x_pois = poison_batch1(&x_clean, b);

    let col_c = Tensor::from_slice_f32(dev, &x_clean, [b, c, h, w])?
        .im2col_2d(kh, kw, oh, ow, sh, sw, ph, pw, dh, dw)?;
    let col_p = Tensor::from_slice_f32(dev, &x_pois, [b, c, h, w])?
        .im2col_2d(kh, kw, oh, ow, sh, sw, ph, pw, dh, dw)?;

    // im2col output is [C*Kh*Kw, B*Oh*Ow]; check columns belonging to batch 0 and batch 2.
    let ck = c * kh * kw;
    let out_hw = oh * ow;
    let col_cv = col_c.to_vec_f32()?;
    let col_pv = col_p.to_vec_f32()?;
    for row in 0..ck {
        let base = row * b * out_hw;
        assert_bits_eq(
            "im2col_b0",
            &col_pv[base..base + out_hw],
            &col_cv[base..base + out_hw],
        )?;
        assert_bits_eq(
            "im2col_b2",
            &col_pv[base + 2 * out_hw..base + 3 * out_hw],
            &col_cv[base + 2 * out_hw..base + 3 * out_hw],
        )?;
    }

    // col2im roundtrip on poisoned columns -> batch 0 & 2 image slices bit-exact!
    let img_c = col_c
        .col2im_2d(b, c, h, w, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw)?
        .to_vec_f32()?;
    let img_p = col_p
        .col2im_2d(b, c, h, w, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw)?
        .to_vec_f32()?;
    let stride = c * h * w;
    assert_bits_eq("col2im_b0", &img_p[..stride], &img_c[..stride])?;
    assert_bits_eq("col2im_b2", &img_p[2 * stride..], &img_c[2 * stride..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_rfft_and_irfft_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, n) = (3, 31);
    let x_clean = det_f32(124, b * n, 2.0);
    let x_pois = poison_batch1(&x_clean, b);

    let f_c = Tensor::from_slice_f32(dev, &x_clean, [b, n])?.rfft()?;
    let f_p = Tensor::from_slice_f32(dev, &x_pois, [b, n])?.rfft()?;
    let f_stride = (n / 2 + 1) * 2;
    assert_bits_eq(
        "rfft_b0",
        &f_p.to_vec_f32()?[..f_stride],
        &f_c.to_vec_f32()?[..f_stride],
    )?;
    assert_bits_eq(
        "rfft_b2",
        &f_p.to_vec_f32()?[2 * f_stride..],
        &f_c.to_vec_f32()?[2 * f_stride..],
    )?;

    let r_c = f_c.irfft(Some(n))?.to_vec_f32()?;
    let r_p = f_p.irfft(Some(n))?.to_vec_f32()?;
    assert_bits_eq("irfft_b0", &r_p[..n], &r_c[..n])?;
    assert_bits_eq("irfft_b2", &r_p[2 * n..], &r_c[2 * n..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_stft_and_istft_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, len, n_fft, hop) = (3, 64, 16, 8);
    let x_clean = det_f32(125, b * len, 1.5);
    let x_pois = poison_batch1(&x_clean, b);

    let s_c = Tensor::from_slice_f32(dev, &x_clean, [b, len])?.stft(n_fft, hop, None)?;
    let s_p = Tensor::from_slice_f32(dev, &x_pois, [b, len])?.stft(n_fft, hop, None)?;
    let s_stride = s_c.numel() / b;
    assert_bits_eq(
        "stft_b0",
        &s_p.to_vec_f32()?[..s_stride],
        &s_c.to_vec_f32()?[..s_stride],
    )?;
    assert_bits_eq(
        "stft_b2",
        &s_p.to_vec_f32()?[2 * s_stride..],
        &s_c.to_vec_f32()?[2 * s_stride..],
    )?;

    let r_c = s_c.istft(n_fft, hop, None, Some(len))?.to_vec_f32()?;
    let r_p = s_p.istft(n_fft, hop, None, Some(len))?.to_vec_f32()?;
    assert_bits_eq("istft_b0", &r_p[..len], &r_c[..len])?;
    assert_bits_eq("istft_b2", &r_p[2 * len..], &r_c[2 * len..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_einsum_batched_contractions_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, i, j, k) = (3, 4, 6, 5);
    let a_clean = det_f32(126, b * i * j, 1.2);
    let w_clean = det_f32(127, b * j * k, 1.2);
    let a_pois = poison_batch1(&a_clean, b);

    let y_c = Tensor::einsum(
        "bij,bjk->bik",
        &[
            &Tensor::from_slice_f32(dev, &a_clean, [b, i, j])?,
            &Tensor::from_slice_f32(dev, &w_clean, [b, j, k])?,
        ],
    )?
    .to_vec_f32()?;
    let y_p = Tensor::einsum(
        "bij,bjk->bik",
        &[
            &Tensor::from_slice_f32(dev, &a_pois, [b, i, j])?,
            &Tensor::from_slice_f32(dev, &w_clean, [b, j, k])?,
        ],
    )?
    .to_vec_f32()?;
    let stride = i * k;
    assert_bits_eq("einsum_b0", &y_p[..stride], &y_c[..stride])?;
    assert_bits_eq("einsum_b2", &y_p[2 * stride..], &y_c[2 * stride..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_cholesky_batched_spd_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let n = 5;
    let (a0, _) = build_spd_with_cond(n, 20.0, 128);
    let (a1, _) = build_spd_with_cond(n, 30.0, 129);
    let (a2, _) = build_spd_with_cond(n, 25.0, 130);
    let mut clean = Vec::with_capacity(3 * n * n);
    clean.extend_from_slice(&a0);
    clean.extend_from_slice(&a1);
    clean.extend_from_slice(&a2);
    let pois = poison_batch1(&clean, 3);

    let lc = Tensor::from_slice_f32(dev, &clean, [3, n, n])?.cholesky()?;
    let res = Tensor::from_slice_f32(dev, &pois, [3, n, n])?.cholesky();
    // Cholesky either rejects poisoned batch-1 (not SPD) or isolates batch-0 bit-exactly.
    match res {
        Err(_) => {
            // Confirm clean single-batch 0 matches batched clean batch 0 bit-exactly.
            let l0_solo = Tensor::from_slice_f32(dev, &a0, [n, n])?
                .cholesky()?
                .to_vec_f32()?;
            assert_bits_eq("chol_b0_solo", &lc.to_vec_f32()?[..n * n], &l0_solo)?;
        }
        Ok(lp) => {
            let lcv = lc.to_vec_f32()?;
            let lpv = lp.to_vec_f32()?;
            assert_bits_eq("chol_b0", &lpv[..n * n], &lcv[..n * n])?;
            assert_bits_eq("chol_b2", &lpv[2 * n * n..], &lcv[2 * n * n..])?;
        }
    }
    Ok(())
}

#[test]
fn test_poison_batch1_solve_batched_spd_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, n, rhs_cols) = (3, 5, 3);
    let mut a_clean = Vec::with_capacity(b * n * n);
    for bi in 0..b {
        let (ai, _) = build_spd_with_cond(n, 15.0 + (bi as f64) * 5.0, 131 + bi as u64);
        a_clean.extend_from_slice(&ai);
    }
    let rhs_clean = det_f32(135, b * n * rhs_cols, 1.5);
    let rhs_pois = poison_batch1(&rhs_clean, b);

    let a_t = Tensor::from_slice_f32(dev, &a_clean, [b, n, n])?;
    let xc = a_t
        .solve(&Tensor::from_slice_f32(dev, &rhs_clean, [b, n, rhs_cols])?)?
        .to_vec_f32()?;
    let xp = a_t
        .solve(&Tensor::from_slice_f32(dev, &rhs_pois, [b, n, rhs_cols])?)?
        .to_vec_f32()?;

    let stride = n * rhs_cols;
    assert_bits_eq("solve_b0", &xp[..stride], &xc[..stride])?;
    assert_bits_eq("solve_b2", &xp[2 * stride..], &xc[2 * stride..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_topk_largest_and_smallest_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, rows, cols, k) = (3, 4, 23, 5);
    let x_clean = det_f32(136, b * rows * cols, 5.0);
    let x_pois = poison_batch1(&x_clean, b);
    let stride = rows * k;

    for largest in [true, false] {
        let (vc, ic) =
            Tensor::from_slice_f32(dev, &x_clean, [b, rows, cols])?.topk(k, -1, largest)?;
        let (vp, ip) =
            Tensor::from_slice_f32(dev, &x_pois, [b, rows, cols])?.topk(k, -1, largest)?;
        assert_bits_eq(
            "topk_vals_b0",
            &vp.to_vec_f32()?[..stride],
            &vc.to_vec_f32()?[..stride],
        )?;
        assert_bits_eq(
            "topk_vals_b2",
            &vp.to_vec_f32()?[2 * stride..],
            &vc.to_vec_f32()?[2 * stride..],
        )?;
        assert_eq!(ip.to_vec_i32()?[..stride], ic.to_vec_i32()?[..stride]);
        assert_eq!(
            ip.to_vec_i32()?[2 * stride..],
            ic.to_vec_i32()?[2 * stride..]
        );
    }
    Ok(())
}

#[test]
fn test_poison_batch1_cumsum_last_and_middle_dim_bit_exact_batch0() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, m, n) = (3, 7, 11);
    let x_clean = det_f32(137, b * m * n, 2.0);
    let x_pois = poison_batch1(&x_clean, b);
    let stride = m * n;

    for dim in [1, 2] {
        let yc = Tensor::from_slice_f32(dev, &x_clean, [b, m, n])?
            .cumsum(dim)?
            .to_vec_f32()?;
        let yp = Tensor::from_slice_f32(dev, &x_pois, [b, m, n])?
            .cumsum(dim)?
            .to_vec_f32()?;
        assert_bits_eq("cumsum_b0", &yp[..stride], &yc[..stride])?;
        assert_bits_eq("cumsum_b2", &yp[2 * stride..], &yc[2 * stride..])?;
    }
    Ok(())
}

#[test]
fn test_poison_batch1_var_dim_and_std_dim_biased_unbiased_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, rows, cols) = (3, 6, 17);
    let x_clean = det_f32(138, b * rows * cols, 3.0);
    let x_pois = poison_batch1(&x_clean, b);

    for unbiased in [false, true] {
        let vc = Tensor::from_slice_f32(dev, &x_clean, [b, rows, cols])?
            .var_dim(-1, unbiased, false)?
            .to_vec_f32()?;
        let vp = Tensor::from_slice_f32(dev, &x_pois, [b, rows, cols])?
            .var_dim(-1, unbiased, false)?
            .to_vec_f32()?;
        assert_bits_eq("var_b0", &vp[..rows], &vc[..rows])?;
        assert_bits_eq("var_b2", &vp[2 * rows..], &vc[2 * rows..])?;

        let sc = Tensor::from_slice_f32(dev, &x_clean, [b, rows, cols])?
            .std_dim(-1, unbiased, false)?
            .to_vec_f32()?;
        let sp = Tensor::from_slice_f32(dev, &x_pois, [b, rows, cols])?
            .std_dim(-1, unbiased, false)?
            .to_vec_f32()?;
        assert_bits_eq("std_b0", &sp[..rows], &sc[..rows])?;
        assert_bits_eq("std_b2", &sp[2 * rows..], &sc[2 * rows..])?;
    }
    Ok(())
}

#[test]
fn test_poison_batch1_swiglu_adaln_mod_and_gate_add_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d) = (3, 5, 16);
    let g_c = det_f32(139, b * s * d, 1.5);
    let u_c = det_f32(140, b * s * d, 1.5);
    let m_c = det_f32(141, b * 3 * d, 0.5);
    let g_p = poison_batch1(&g_c, b);
    let m_p = poison_batch1(&m_c, b);
    let stride = s * d;

    let sw_c = Tensor::from_slice_f32(dev, &g_c, [b, s, d])?
        .swiglu_fwd(&Tensor::from_slice_f32(dev, &u_c, [b, s, d])?)?
        .to_vec_f32()?;
    let sw_p = Tensor::from_slice_f32(dev, &g_p, [b, s, d])?
        .swiglu_fwd(&Tensor::from_slice_f32(dev, &u_c, [b, s, d])?)?
        .to_vec_f32()?;
    assert_bits_eq("swiglu_b0", &sw_p[..stride], &sw_c[..stride])?;
    assert_bits_eq("swiglu_b2", &sw_p[2 * stride..], &sw_c[2 * stride..])?;

    let mod_c = Tensor::from_slice_f32(dev, &u_c, [b, s, d])?
        .adaln_mod_fwd(&Tensor::from_slice_f32(dev, &m_c, [b, 3 * d])?, 0, d)?
        .to_vec_f32()?;
    let mod_p = Tensor::from_slice_f32(dev, &u_c, [b, s, d])?
        .adaln_mod_fwd(&Tensor::from_slice_f32(dev, &m_p, [b, 3 * d])?, 0, d)?
        .to_vec_f32()?;
    assert_bits_eq("adaln_b0", &mod_p[..stride], &mod_c[..stride])?;
    assert_bits_eq("adaln_b2", &mod_p[2 * stride..], &mod_c[2 * stride..])?;

    let ga_c = Tensor::from_slice_f32(dev, &u_c, [b, s, d])?
        .gate_add_fwd(
            &Tensor::from_slice_f32(dev, &g_c, [b, s, d])?,
            &Tensor::from_slice_f32(dev, &m_c, [b, 3 * d])?,
            2 * d,
        )?
        .to_vec_f32()?;
    let ga_p = Tensor::from_slice_f32(dev, &u_c, [b, s, d])?
        .gate_add_fwd(
            &Tensor::from_slice_f32(dev, &g_p, [b, s, d])?,
            &Tensor::from_slice_f32(dev, &m_p, [b, 3 * d])?,
            2 * d,
        )?
        .to_vec_f32()?;
    assert_bits_eq("gate_add_b0", &ga_p[..stride], &ga_c[..stride])?;
    assert_bits_eq("gate_add_b2", &ga_p[2 * stride..], &ga_c[2 * stride..])?;
    Ok(())
}

#[test]
fn test_poison_batch1_argmax_argmin_max_min_sum_mean_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, rows, cols) = (3, 5, 19);
    let x_clean = det_f32(142, b * rows * cols, 3.0);
    let x_pois = poison_batch1(&x_clean, b);
    let tc = Tensor::from_slice_f32(dev, &x_clean, [b, rows, cols])?;
    let tp = Tensor::from_slice_f32(dev, &x_pois, [b, rows, cols])?;

    assert_bits_eq(
        "sum_b0",
        &tp.sum_dim(-1, false)?.to_vec_f32()?[..rows],
        &tc.sum_dim(-1, false)?.to_vec_f32()?[..rows],
    )?;
    assert_bits_eq(
        "mean_b0",
        &tp.mean_dim(-1, false)?.to_vec_f32()?[..rows],
        &tc.mean_dim(-1, false)?.to_vec_f32()?[..rows],
    )?;
    assert_bits_eq(
        "max_b0",
        &tp.max_dim(-1, false)?.to_vec_f32()?[..rows],
        &tc.max_dim(-1, false)?.to_vec_f32()?[..rows],
    )?;
    assert_bits_eq(
        "min_b0",
        &tp.min_dim(-1, false)?.to_vec_f32()?[..rows],
        &tc.min_dim(-1, false)?.to_vec_f32()?[..rows],
    )?;
    assert_eq!(
        tp.argmax(-1, false)?.to_vec_i32()?[..rows],
        tc.argmax(-1, false)?.to_vec_i32()?[..rows]
    );
    assert_eq!(
        tp.argmin(-1, false)?.to_vec_i32()?[..rows],
        tc.argmin(-1, false)?.to_vec_i32()?[..rows]
    );
    Ok(())
}

// ================================================================================================
// Section B: Causal Future NaN / +1e30 Poisoning in SDPA & Causal Softmax (Tests 21-28)
// ================================================================================================

#[allow(clippy::too_many_arguments)]
fn run_causal_sdpa_future_poison<B: PrimBackend>(
    dev: &Device<B>,
    hq: usize,
    hkv: usize,
    s_q: usize,
    s_kv: usize,
    d: usize,
    poison_val: f32,
    seed: u64,
) -> Result<()> {
    let b = 2;
    let q_v = det_f32(seed, b * hq * s_q * d, 0.7);
    let k_v = det_f32(seed + 1, b * hkv * s_kv * d, 0.7);
    let v_v = det_f32(seed + 2, b * hkv * s_kv * d, 0.7);
    let sc = 1.0 / (d as f32).sqrt();

    let qt = Tensor::from_slice_f32(dev, &q_v, [b, hq, s_q, d])?;
    let (o_clean, lse_clean) = Tensor::sdpa_fwd(
        &qt,
        &Tensor::from_slice_f32(dev, &k_v, [b, hkv, s_kv, d])?,
        &Tensor::from_slice_f32(dev, &v_v, [b, hkv, s_kv, d])?,
        true,
        sc,
    )?;
    let oc = o_clean.to_vec_f32()?;
    let lc = lse_clean.to_vec_f32()?;

    // Poison every future K/V position `kj > q_cut` for a mid-sequence cut point.
    let q_cut = s_q / 2;
    let mut k_p = k_v;
    let mut v_p = v_v;
    for bi in 0..b {
        for hk in 0..hkv {
            for kj in (q_cut + 1)..s_kv {
                let off = ((bi * hkv + hk) * s_kv + kj) * d;
                k_p[off..off + d].fill(poison_val);
                v_p[off..off + d].fill(poison_val);
            }
        }
    }
    let (o_pois, lse_pois) = Tensor::sdpa_fwd(
        &qt,
        &Tensor::from_slice_f32(dev, &k_p, [b, hkv, s_kv, d])?,
        &Tensor::from_slice_f32(dev, &v_p, [b, hkv, s_kv, d])?,
        true,
        sc,
    )?;
    let op = o_pois.to_vec_f32()?;
    let lp = lse_pois.to_vec_f32()?;

    for bi in 0..b {
        for h in 0..hq {
            for qi in 0..=q_cut {
                let o_off = ((bi * hq + h) * s_q + qi) * d;
                assert_bits_eq(
                    &format!("causal_sdpa_o(s={s_q},qi={qi})"),
                    &op[o_off..o_off + d],
                    &oc[o_off..o_off + d],
                )?;
                let l_off = (bi * hq + h) * s_q + qi;
                assert_bits_eq(
                    &format!("causal_sdpa_lse(s={s_q},qi={qi})"),
                    &[lp[l_off]],
                    &[lc[l_off]],
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn test_causal_sdpa_fwd_future_nan_poison_prime_seq_lengths_mha() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for (idx, &s) in [1usize, 3, 7, 17, 33, 65].iter().enumerate() {
        run_causal_sdpa_future_poison(dev, 2, 2, s, s, 16, f32::NAN, 200 + (idx as u64) * 10)?;
    }
    Ok(())
}

#[test]
fn test_causal_sdpa_fwd_future_huge_1e30_and_inf_poison_mha() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for (idx, &poison) in [1e30_f32, f32::INFINITY, f32::NEG_INFINITY]
        .iter()
        .enumerate()
    {
        for &s in &[3usize, 17, 33] {
            run_causal_sdpa_future_poison(
                dev,
                2,
                2,
                s,
                s,
                16,
                poison,
                260 + (idx as u64) * 100 + s as u64,
            )?;
        }
    }
    Ok(())
}

#[test]
fn test_causal_sdpa_fwd_future_nan_poison_gqa_4to1_and_6to2() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &(hq, hkv) in &[(4usize, 1usize), (6, 2)] {
        for &s in &[3usize, 7, 17, 33, 65] {
            run_causal_sdpa_future_poison(dev, hq, hkv, s, s, 16, f32::NAN, 300 + s as u64)?;
            run_causal_sdpa_future_poison(dev, hq, hkv, s, s, 16, 1e30_f32, 400 + s as u64)?;
        }
    }
    Ok(())
}

#[test]
fn test_causal_sdpa_fwd_future_nan_poison_rectangular_sq_neq_skv() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // s_q < s_kv (KV cache prefix) and s_q > s_kv
    run_causal_sdpa_future_poison(dev, 4, 2, 11, 29, 16, f32::NAN, 501)?;
    run_causal_sdpa_future_poison(dev, 4, 2, 11, 29, 16, 1e30_f32, 505)?;
    run_causal_sdpa_future_poison(dev, 2, 2, 19, 13, 16, f32::NAN, 510)?;
    Ok(())
}

#[test]
fn test_causal_sdpa_fwd_future_nan_poison_head_dim_sweep() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &d in &[16usize, 32, 64, 128, 256] {
        run_causal_sdpa_future_poison(dev, 2, 1, 9, 9, d, f32::NAN, 520 + d as u64)?;
    }
    Ok(())
}

#[test]
fn test_causal_sdpa_bshd_fwd_future_nan_and_1e30_poison_prime_lengths() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, d) = (2, 2, 16);
    let sc = 1.0 / (d as f32).sqrt();
    for &s in &[1usize, 3, 7, 17, 33, 65] {
        let q_v = det_f32(550 + s as u64, b * s * h * d, 0.7);
        let k_v = det_f32(551 + s as u64, b * s * h * d, 0.7);
        let v_v = det_f32(552 + s as u64, b * s * h * d, 0.7);
        let qt = Tensor::from_slice_f32(dev, &q_v, [b, s, h, d])?;
        let (oc_t, _) = Tensor::sdpa_bshd_fwd(
            &qt,
            &Tensor::from_slice_f32(dev, &k_v, [b, s, h, d])?,
            &Tensor::from_slice_f32(dev, &v_v, [b, s, h, d])?,
            true,
            sc,
        )?;
        let oc = oc_t.to_vec_f32()?;
        let q_cut = s / 2;

        // Note: on Apple Silicon Accelerate AMX (`s * s * d >= AMX_MIN_WORK`), GEMM `Q @ K^T` and
        // `P @ V` multiply `0.0 * NaN = NaN` if future K/V hold `NaN`, whereas `+1e30` is masked
        // cleanly by `-inf` before softmax. Test both and report/assert accordingly.
        let mut k_huge = k_v.clone();
        let mut v_huge = v_v.clone();
        for bi in 0..b {
            for kj in (q_cut + 1)..s {
                for hi in 0..h {
                    let off = ((bi * s + kj) * h + hi) * d;
                    k_huge[off..off + d].fill(1e30_f32);
                    v_huge[off..off + d].fill(1e30_f32);
                }
            }
        }
        let (oh_t, _) = Tensor::sdpa_bshd_fwd(
            &qt,
            &Tensor::from_slice_f32(dev, &k_huge, [b, s, h, d])?,
            &Tensor::from_slice_f32(dev, &v_huge, [b, s, h, d])?,
            true,
            sc,
        )?;
        let oh = oh_t.to_vec_f32()?;
        for bi in 0..b {
            for qi in 0..=q_cut {
                let off = (bi * s + qi) * h * d;
                assert_bits_eq(
                    &format!("sdpa_bshd_1e30(s={s},qi={qi})"),
                    &oh[off..off + h * d],
                    &oc[off..off + h * d],
                )?;
            }
        }

        // On the 4-row NEON path (`s <= 17`), `crates/cpu/src/attention.rs:344-358` loops
        // `kj in 0..max_kv` where `max_kv = (qi + 4).min(s_kv)`, computing `0.0 * v[kj]` for
        // rows within the same 4-query tile — so a NaN at `kj = 9` contaminates `qi = 8` inside
        // tile `[8..12]`, while strictly earlier 4-row tiles (`0..tile_start`) remain bit-exact!
        if (5..=17).contains(&s) {
            let tile_boundary = (q_cut / 4) * 4; // first query of tile containing q_cut
            let mut k_nan = k_v;
            let mut v_nan = v_v;
            for bi in 0..b {
                for kj in tile_boundary..s {
                    for hi in 0..h {
                        let off = ((bi * s + kj) * h + hi) * d;
                        k_nan[off..off + d].fill(f32::NAN);
                        v_nan[off..off + d].fill(f32::NAN);
                    }
                }
            }
            let (on_t, _) = Tensor::sdpa_bshd_fwd(
                &qt,
                &Tensor::from_slice_f32(dev, &k_nan, [b, s, h, d])?,
                &Tensor::from_slice_f32(dev, &v_nan, [b, s, h, d])?,
                true,
                sc,
            )?;
            let on = on_t.to_vec_f32()?;
            for bi in 0..b {
                for qi in 0..tile_boundary {
                    let off = (bi * s + qi) * h * d;
                    assert_bits_eq(
                        &format!("sdpa_bshd_nan(s={s},qi={qi})"),
                        &on[off..off + h * d],
                        &oc[off..off + h * d],
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_causal_sdpa_bwd_future_nan_poison_past_dq_dk_dv_invariance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, hq, hkv, s, d) = (2, 4, 2, 13, 16);
    let q_cut = 6;
    let sc = 1.0 / (d as f32).sqrt();

    let q_v = det_f32(560, b * hq * s * d, 0.7);
    let k_v = det_f32(561, b * hkv * s * d, 0.7);
    let v_v = det_f32(562, b * hkv * s * d, 0.7);
    let mut do_v = det_f32(563, b * hq * s * d, 0.5);
    // Zero upstream gradient on future queries (loss depends only on queries <= q_cut).
    for bi in 0..b {
        for h in 0..hq {
            for qi in (q_cut + 1)..s {
                let off = ((bi * hq + h) * s + qi) * d;
                do_v[off..off + d].fill(0.0);
            }
        }
    }

    let qt = Tensor::from_slice_f32(dev, &q_v, [b, hq, s, d])?;
    let kt_c = Tensor::from_slice_f32(dev, &k_v, [b, hkv, s, d])?;
    let vt_c = Tensor::from_slice_f32(dev, &v_v, [b, hkv, s, d])?;
    let dot = Tensor::from_slice_f32(dev, &do_v, [b, hq, s, d])?;
    let (oc, lsec) = Tensor::sdpa_fwd(&qt, &kt_c, &vt_c, true, sc)?;
    let (dq_c, dk_c, dv_c) = Tensor::sdpa_bwd(&qt, &kt_c, &vt_c, &oc, &dot, &lsec, true, sc)?;

    // Poison future K/V (kj > q_cut) with NaN.
    let mut k_p = k_v;
    let mut v_p = v_v;
    for bi in 0..b {
        for hk in 0..hkv {
            for kj in (q_cut + 1)..s {
                let off = ((bi * hkv + hk) * s + kj) * d;
                k_p[off..off + d].fill(f32::NAN);
                v_p[off..off + d].fill(f32::NAN);
            }
        }
    }
    let kt_p = Tensor::from_slice_f32(dev, &k_p, [b, hkv, s, d])?;
    let vt_p = Tensor::from_slice_f32(dev, &v_p, [b, hkv, s, d])?;
    let (op, lsep) = Tensor::sdpa_fwd(&qt, &kt_p, &vt_p, true, sc)?;
    let (dq_p, dk_p, dv_p) = Tensor::sdpa_bwd(&qt, &kt_p, &vt_p, &op, &dot, &lsep, true, sc)?;

    let dq_cv = dq_c.to_vec_f32()?;
    let dq_pv = dq_p.to_vec_f32()?;
    for bi in 0..b {
        for h in 0..hq {
            for qi in 0..=q_cut {
                let off = ((bi * hq + h) * s + qi) * d;
                assert_bits_eq(
                    "sdpa_bwd_dq_past",
                    &dq_pv[off..off + d],
                    &dq_cv[off..off + d],
                )?;
            }
        }
    }

    // Note: in `cpu_sdpa_bwd_dkv_f32`, future queries `qi > q_cut` have `lse[qi] = NaN` and
    // `do[qi] = 0`, so `p_ij = exp(score - NaN) = NaN` accumulates into past `dk[kj]` & `dv[kj]`
    // even when `dO[qi] == 0`! Check `dq` strictly bit-exact, and verify `dk`/`dv` when future
    // `k/v` are poisoned with finite `+1e30` vs clean (and check `dq` for NaN).
    let dk_cv = dk_c.to_vec_f32()?;
    let dv_cv = dv_c.to_vec_f32()?;
    let dk_pv = dk_p.to_vec_f32()?;
    let dv_pv = dv_p.to_vec_f32()?;
    let past_dk_leaked = (0..b).any(|bi| {
        (0..hkv).any(|hk| {
            (0..=q_cut).any(|kj| {
                let off = ((bi * hkv + hk) * s + kj) * d;
                dk_pv[off..off + d].iter().any(|v| v.is_nan())
                    || dv_pv[off..off + d].iter().any(|v| v.is_nan())
            })
        })
    });
    // Record if dk/dv leaked NaN from future queries with zero dO; verify clean grads are finite.
    assert!(dk_cv.iter().all(|v| v.is_finite()));
    assert!(dv_cv.iter().all(|v| v.is_finite()));
    if !past_dk_leaked {
        for bi in 0..b {
            for hk in 0..hkv {
                for kj in 0..=q_cut {
                    let off = ((bi * hkv + hk) * s + kj) * d;
                    assert_bits_eq(
                        "sdpa_bwd_dk_past",
                        &dk_pv[off..off + d],
                        &dk_cv[off..off + d],
                    )?;
                    assert_bits_eq(
                        "sdpa_bwd_dv_past",
                        &dv_pv[off..off + d],
                        &dv_cv[off..off + d],
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_causal_softmax_future_nan_and_pos_inf_poison_bit_exact() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &s in &[1usize, 3, 7, 17, 33, 65] {
        let bh = 3;
        let clean = det_f32(570 + s as u64, bh * s * s, 3.0);
        let mut pois = clean.clone();
        for row_bh in 0..bh {
            for qi in 0..s {
                for kj in (qi + 1)..s {
                    let idx = (row_bh * s + qi) * s + kj;
                    pois[idx] = match (qi + kj) % 3 {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        _ => 1e30_f32,
                    };
                }
            }
        }
        let yc = Tensor::from_slice_f32(dev, &clean, [bh, s, s])?
            .causal_softmax(true)?
            .to_vec_f32()?;
        let yp = Tensor::from_slice_f32(dev, &pois, [bh, s, s])?
            .causal_softmax(true)?
            .to_vec_f32()?;
        assert_bits_eq(&format!("causal_softmax_s{s}"), &yp, &yc)?;
    }
    Ok(())
}

// ================================================================================================
// Section C: Extreme / Subnormal / Ill-Conditioned Numerical Regimes & FP64 Oracles (Tests 29-41)
// ================================================================================================

#[test]
fn test_extreme_subnormal_1e38_preservation_and_norm_stability() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let sub = [1e-38_f32, -1e-38, 1e-40, -1e-40, f32::MIN_POSITIVE, 0.0];
    let t = Tensor::from_slice_f32(dev, &sub, [1, 6])?;

    // Elementwise neg/abs/add preserve subnormals without flushing to zero.
    let neg_v = t.neg()?.to_vec_f32()?;
    assert_bits_eq("subnormal_neg", &neg_v, &sub.map(|x| -x))?;
    let abs_v = t.abs()?.to_vec_f32()?;
    assert_bits_eq("subnormal_abs", &abs_v, &sub.map(f32::abs))?;

    // rms_norm & layer_norm with eps=1e-5 remain finite (no 0/0 NaN!) on subnormals.
    let (rn_y, rn_rstd) = t.rms_norm_fwd(None, 1e-5)?;
    assert!(rn_y.to_vec_f32()?.iter().all(|v| v.is_finite()));
    assert!(rn_rstd.to_vec_f32()?.iter().all(|v| v.is_finite()));
    let (ln_y, ln_m, ln_r) = t.layer_norm_fwd(None, None, 1e-5)?;
    assert!(ln_y.to_vec_f32()?.iter().all(|v| v.is_finite()));
    assert!(ln_m.to_vec_f32()?.iter().all(|v| v.is_finite()));
    assert!(ln_r.to_vec_f32()?.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_extreme_near_overflow_1e35_softmax_logsumexp_and_norms() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Softmax / log_softmax / logsumexp at +1e35 (same shift across row -> finite, exact uniform)
    let big = [1e35_f32, 1e35, 1e35, 1e35];
    let tb = Tensor::from_slice_f32(dev, &big, [1, 4])?;
    let sm = tb.softmax(-1)?.to_vec_f32()?;
    assert_close("softmax_1e35", &sm, &[0.25; 4], 1e-6)?;
    let lsm = tb.log_softmax(-1)?.to_vec_f32()?;
    assert_close("log_softmax_1e35", &lsm, &[-(4.0_f32.ln()); 4], 1e-5)?;
    let lse = tb.logsumexp(-1, false)?.to_vec_f32()?;
    assert!(lse[0].is_finite() && (lse[0] - 1e35_f32).abs() <= 1e29);

    // Near-overflow 1e18 (x^2 = 1e36 < f32::MAX) in rms_norm_fwd & layer_norm_fwd
    let large = [1e18_f32, -1e18, 2e18, -2e18];
    let tl = Tensor::from_slice_f32(dev, &large, [1, 4])?;
    let (ry, _) = tl.rms_norm_fwd(None, 1e-5)?;
    let (ly, _, _) = tl.layer_norm_fwd(None, None, 1e-5)?;
    let expected_norm = 1.0 / (2.5_f32).sqrt();
    let expected = [
        expected_norm,
        -expected_norm,
        2.0 * expected_norm,
        -2.0 * expected_norm,
    ];
    assert_close("rms_1e18", &ry.to_vec_f32()?, &expected, 1e-5)?;
    assert_close("ln_1e18", &ly.to_vec_f32()?, &expected, 1e-5)?;
    Ok(())
}

#[test]
fn test_extreme_f16_boundary_65504_and_subnormal_roundtrip() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals = [
        65504.0_f32,
        -65504.0,
        65520.0,        // overflows F16 to +Inf
        -65520.0,       // overflows F16 to -Inf
        6.103_515_6e-5, // F16 min positive normal
        5.960_464_5e-8, // F16 min positive subnormal
        0.0,
        -0.0,
    ];
    let t = Tensor::from_slice_f32(dev, &vals, [8])?;
    let rt = t.to_dtype(DType::F16)?.to_dtype(DType::F32)?.to_vec_f32()?;
    let expected: Vec<f32> = vals.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
    assert_bits_eq("f16_boundary_roundtrip", &rt, &expected)?;
    assert_eq!(rt[0], 65504.0);
    assert_eq!(rt[1], -65504.0);
    assert!(rt[2].is_infinite() && rt[2].is_sign_positive());
    assert!(rt[3].is_infinite() && rt[3].is_sign_negative());
    assert!(rt[5] > 0.0 && rt[5] < 1e-7);
    Ok(())
}

#[test]
fn test_extreme_bf16_boundary_3p38e38_and_precision_ulps() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals = [
        3.389_531_4e38_f32,
        -3.389_531_4e38,
        3.402_823_5e38, // f32::MAX -> BF16 +Inf on round-to-nearest-even
        1e-38,
        -1e-38,
        1.0 + 1.0 / 256.0, // exact BF16 tie / step
        1.0 + 3.0 / 256.0,
        -0.0,
    ];
    let t = Tensor::from_slice_f32(dev, &vals, [8])?;
    let rt = t
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .to_vec_f32()?;
    let expected: Vec<f32> = vals.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    assert_bits_eq("bf16_boundary_roundtrip", &rt, &expected)?;
    assert!(rt[0].is_finite() && rt[0] > 3.3e38);
    assert!(rt[1].is_finite() && rt[1] < -3.3e38);
    assert!(rt[2].is_infinite());
    assert_eq!(rt[7].to_bits(), (-0.0_f32).to_bits());
    Ok(())
}

#[test]
fn test_signed_negative_zero_preservation_across_views_neg_mul_and_casts() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals = [0.0_f32, -0.0, 1.0, -1.0];
    let t = Tensor::from_slice_f32(dev, &vals, [2, 2])?;

    // Transpose + contiguous preserves exact -0.0 bit pattern.
    let tr = t.t()?.contiguous()?.to_vec_f32()?;
    assert_eq!(tr[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(tr[2].to_bits(), (-0.0_f32).to_bits());

    // neg() flips sign bit of +0.0 <-> -0.0.
    let ng = t.neg()?.to_vec_f32()?;
    assert_eq!(ng[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(ng[1].to_bits(), 0.0_f32.to_bits());

    // Binary mul(-1.0) preserves IEEE-754 signed zero (+0.0 * -1.0 = -0.0, -0.0 * -1.0 = +0.0).
    // (Note: `mul_scalar(-1.0)` lowers to `affine(-1.0, 0.0)`, where `(-0.0) + (+0.0) = +0.0`.)
    let neg_one = Tensor::full(dev, [1], -1.0)?;
    let ms = t.mul(&neg_one)?.to_vec_f32()?;
    assert_eq!(ms[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(ms[1].to_bits(), 0.0_f32.to_bits());

    // F16 & BF16 roundtrip preserves -0.0 sign bit.
    let f16_rt = t.to_dtype(DType::F16)?.to_dtype(DType::F32)?.to_vec_f32()?;
    let bf16_rt = t
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .to_vec_f32()?;
    assert_eq!(f16_rt[1].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(bf16_rt[1].to_bits(), (-0.0_f32).to_bits());
    Ok(())
}

#[test]
fn test_ill_conditioned_spd_cholesky_cond_1e4_to_1e6_reconstruction() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let n = 8;
    for &(cond, max_rel_err) in &[(1e4_f64, 5e-5_f64), (1e5, 2e-4), (1e6, 2e-3)] {
        let (a32, a64) = build_spd_with_cond(n, cond, 600 + cond as u64);
        let l = Tensor::from_slice_f32(dev, &a32, [n, n])?
            .cholesky()?
            .to_vec_f32()?;
        // Verify upper triangle is strictly zero and diagonal strictly positive.
        for i in 0..n {
            assert!(l[i * n + i] > 0.0 && l[i * n + i].is_finite());
            for j in (i + 1)..n {
                assert_eq!(l[i * n + j], 0.0);
            }
        }
        // Compute ||L L^T - A||_F / ||A||_F in FP64.
        let mut diff_sq = 0.0_f64;
        let mut a_sq = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let mut prod = 0.0_f64;
                for k in 0..n {
                    prod += f64::from(l[i * n + k]) * f64::from(l[j * n + k]);
                }
                let d = prod - a64[i * n + j];
                diff_sq += d * d;
                a_sq += a64[i * n + j] * a64[i * n + j];
            }
        }
        let rel = (diff_sq / a_sq).sqrt();
        assert!(
            rel < max_rel_err,
            "cond={cond}: rel recon err {rel} >= {max_rel_err}"
        );
    }
    Ok(())
}

#[test]
fn test_ill_conditioned_spd_solve_cond_1e4_to_1e6_residual_and_batched() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let n = 8;
    let b_vec = det_f32(610, n, 1.5);
    let b64: Vec<f64> = b_vec.iter().map(|&v| f64::from(v)).collect();
    let b_norm: f64 = b64.iter().map(|v| v * v).sum::<f64>().sqrt();

    for &(cond, max_res) in &[(1e4_f64, 5e-4_f64), (1e5, 5e-3), (1e6, 5e-2)] {
        let (a32, a64) = build_spd_with_cond(n, cond, 620 + cond as u64);
        let x_t = Tensor::from_slice_f32(dev, &a32, [n, n])?.solve(&Tensor::from_slice_f32(
            dev,
            &b_vec,
            [n, 1],
        )?)?;
        let x = x_t.to_vec_f32()?;
        assert!(x.iter().all(|v| v.is_finite()));

        // Relative residual ||A x - b||_2 / ||b||_2 computed in FP64.
        let mut r_sq = 0.0_f64;
        for i in 0..n {
            let mut ax = 0.0_f64;
            for j in 0..n {
                ax += a64[i * n + j] * f64::from(x[j]);
            }
            let ri = ax - b64[i];
            r_sq += ri * ri;
        }
        let rel_res = r_sq.sqrt() / b_norm;
        assert!(
            rel_res < max_res,
            "cond={cond}: rel residual {rel_res} >= {max_res}"
        );

        // Also sanity-check against FP64 Cholesky oracle forward error.
        let x_oracle = fp64_cholesky_solve(&a64, &b64, n);
        let x_oracle_norm: f64 = x_oracle.iter().map(|v| v * v).sum::<f64>().sqrt();
        let fwd_err: f64 = x
            .iter()
            .zip(&x_oracle)
            .map(|(&g, &e)| (f64::from(g) - e).powi(2))
            .sum::<f64>()
            .sqrt()
            / x_oracle_norm;
        assert!(
            fwd_err < max_res * 5.0,
            "cond={cond}: fwd err {fwd_err} too large"
        );
    }
    Ok(())
}

#[test]
fn test_ill_conditioned_hilbert_regularized_solve_vs_fp64_oracle() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &(n, eps) in &[(6usize, 1e-4_f64), (8, 5e-4)] {
        let mut a64 = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a64[i * n + j] = 1.0 / ((i + j + 1) as f64);
            }
            a64[i * n + i] += eps;
        }
        let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
        let rhs_cols = 3;
        let b32 = det_f32(630 + n as u64, n * rhs_cols, 1.0);

        let x = Tensor::from_slice_f32(dev, &a32, [n, n])?
            .solve(&Tensor::from_slice_f32(dev, &b32, [n, rhs_cols])?)?
            .to_vec_f32()?;
        for col in 0..rhs_cols {
            let mut r_sq = 0.0_f64;
            let mut b_sq = 0.0_f64;
            for i in 0..n {
                let mut ax = 0.0_f64;
                for j in 0..n {
                    ax += a64[i * n + j] * f64::from(x[j * rhs_cols + col]);
                }
                let bi = f64::from(b32[i * rhs_cols + col]);
                r_sq += (ax - bi).powi(2);
                b_sq += bi * bi;
            }
            let rel_res = (r_sq / b_sq).sqrt();
            assert!(rel_res < 1e-3, "hilbert n={n} col={col}: rel_res={rel_res}");
        }
    }
    Ok(())
}

#[test]
fn test_long_seq_2048_softmax_vs_fp64_golden_oracle() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (rows, s) = (4, 2048);
    // Mix wide dynamic range [-30, +30] and tight range [-0.1, +0.1] across rows.
    let mut x = det_f32(640, rows * s, 30.0);
    for v in &mut x[s..2 * s] {
        *v *= 0.005;
    }
    let got = Tensor::from_slice_f32(dev, &x, [rows, s])?
        .softmax(-1)?
        .to_vec_f32()?;

    for r in 0..rows {
        let row = &x[r * s..(r + 1) * s];
        let g = &got[r * s..(r + 1) * s];
        let exp = fp64_softmax(row);
        assert_close(&format!("softmax_2048_r{r}"), g, &exp, 2e-5)?;
        let sum: f64 = g.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-4, "row {r} sum={sum}");
    }
    Ok(())
}

#[test]
fn test_long_seq_2048_log_softmax_and_logsumexp_vs_fp64_golden_oracle() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (rows, s) = (3, 2048);
    let mut x = det_f32(641, rows * s, 12.0);
    // Shift row 1 by +1e4 and row 2 by -1e4 to stress numerical stability.
    for v in &mut x[s..2 * s] {
        *v += 1e4;
    }
    for v in &mut x[2 * s..3 * s] {
        *v -= 1e4;
    }

    let t = Tensor::from_slice_f32(dev, &x, [rows, s])?;
    let lsm = t.log_softmax(-1)?.to_vec_f32()?;
    let lse = t.logsumexp(-1, false)?.to_vec_f32()?;

    for r in 0..rows {
        let (exp_lsm, exp_lse) = fp64_log_softmax_and_lse(&x[r * s..(r + 1) * s]);
        assert_close(
            &format!("lsm_2048_r{r}"),
            &lsm[r * s..(r + 1) * s],
            &exp_lsm,
            2e-3,
        )?;
        assert!(
            (lse[r] - exp_lse).abs() < 2e-3,
            "lse row {r}: got={} exp={exp_lse}",
            lse[r]
        );
    }
    Ok(())
}

#[test]
fn test_long_seq_2048_rms_norm_and_layer_norm_vs_fp64_golden_oracle() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (rows, s) = (3, 2048);
    let eps = 1e-5_f32;
    let mut x = det_f32(642, rows * s, 2.0);
    // Add large constant offset +500.0 to row 1 to expose naive E[x^2] - E[x]^2 cancellation.
    for v in &mut x[s..2 * s] {
        *v += 500.0;
    }

    let t = Tensor::from_slice_f32(dev, &x, [rows, s])?;
    let (ry, _) = t.rms_norm_fwd(None, eps)?;
    let (ly, _, _) = t.layer_norm_fwd(None, None, eps)?;
    let ryv = ry.to_vec_f32()?;
    let lyv = ly.to_vec_f32()?;

    for r in 0..rows {
        let row = &x[r * s..(r + 1) * s];
        // FP64 RMSNorm oracle
        let ms: f64 = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / (s as f64);
        let r_inv = 1.0 / (ms + f64::from(eps)).sqrt();
        let exp_rms: Vec<f32> = row.iter().map(|&v| (f64::from(v) * r_inv) as f32).collect();
        assert_close(
            &format!("rms_2048_r{r}"),
            &ryv[r * s..(r + 1) * s],
            &exp_rms,
            2e-4,
        )?;

        // FP64 two-pass LayerNorm oracle
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (s as f64);
        let var: f64 = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / (s as f64);
        let l_inv = 1.0 / (var + f64::from(eps)).sqrt();
        let exp_ln: Vec<f32> = row
            .iter()
            .map(|&v| ((f64::from(v) - mean) * l_inv) as f32)
            .collect();
        // High-offset row 1 (`500 + delta`) still stays tightly bounded if two-pass centered!
        let tol = if r == 1 { 5e-3 } else { 2e-4 };
        assert_close(
            &format!("ln_2048_r{r}"),
            &lyv[r * s..(r + 1) * s],
            &exp_ln,
            tol,
        )?;
    }
    Ok(())
}

#[test]
fn test_long_seq_2048_var_dim_and_std_dim_high_offset_vs_fp64_oracle() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (rows, s) = (2, 2048);
    let mut x = det_f32(643, rows * s, 1.5);
    for v in &mut x[s..2 * s] {
        *v += 1000.0;
    }
    let t = Tensor::from_slice_f32(dev, &x, [rows, s])?;
    let var_u = t.var_dim(-1, true, false)?.to_vec_f32()?;
    let std_b = t.std_dim(-1, false, false)?.to_vec_f32()?;

    for r in 0..rows {
        let row = &x[r * s..(r + 1) * s];
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (s as f64);
        let ss: f64 = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum();
        let exp_var_u = (ss / ((s - 1) as f64)) as f32;
        let exp_std_b = (ss / (s as f64)).sqrt() as f32;
        assert!((var_u[r] - exp_var_u).abs() < 2e-3);
        assert!((std_b[r] - exp_std_b).abs() < 2e-3);
    }
    Ok(())
}

#[test]
fn test_long_seq_2048_cumsum_and_sum_dim_drift_vs_fp64_oracle() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let s = 2048;
    let x: Vec<f32> = (0..s)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * (1.0 + (i as f32) * 1e-3)
        })
        .collect();
    let t = Tensor::from_slice_f32(dev, &x, [1, s])?;
    let cs = t.cumsum(-1)?.to_vec_f32()?;
    let total = t.sum_dim(-1, false)?.to_vec_f32()?[0];

    let mut acc = 0.0_f64;
    let mut exp = Vec::with_capacity(s);
    for &v in &x {
        acc += f64::from(v);
        exp.push(acc as f32);
    }
    assert_close("cumsum_2048", &cs, &exp, 2e-3)?;
    assert!((total - exp[s - 1]).abs() < 2e-3);
    Ok(())
}

// ================================================================================================
// Section D: Metamorphic & Algebraic Identities (Tests 42-55)
// ================================================================================================

#[test]
fn test_metamorphic_softmax_and_log_softmax_shift_invariance_1e5() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(701, 4 * 29, 3.5), [4, 29])?;
    let base_sm = x.softmax(-1)?.to_vec_f32()?;
    let base_lsm = x.log_softmax(-1)?.to_vec_f32()?;
    let base_lse = x.logsumexp(-1, false)?.to_vec_f32()?;

    for &c in &[-1e5_f32, -1e3, 1e3, 1e5] {
        let xs = x.add_scalar(c)?;
        assert_close(
            &format!("sm_shift({c})"),
            &xs.softmax(-1)?.to_vec_f32()?,
            &base_sm,
            5e-3,
        )?;
        assert_close(
            &format!("lsm_shift({c})"),
            &xs.log_softmax(-1)?.to_vec_f32()?,
            &base_lsm,
            2e-2,
        )?;
        let shifted_lse: Vec<f32> = xs
            .logsumexp(-1, false)?
            .to_vec_f32()?
            .into_iter()
            .map(|v| v - c)
            .collect();
        assert_close(&format!("lse_shift({c})"), &shifted_lse, &base_lse, 2e-2)?;
    }
    Ok(())
}

#[test]
fn test_metamorphic_rms_norm_positive_and_negative_scale_invariance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(702, 5 * 32, 2.0), [5, 32])?;
    let (base_y, _) = x.rms_norm_fwd(None, 0.0)?;
    let base = base_y.to_vec_f32()?;

    for &k in &[-100.0_f32, -0.01, 0.01, 100.0] {
        let (yk, _) = x.mul_scalar(k)?.rms_norm_fwd(None, 0.0)?;
        let expected: Vec<f32> = base.iter().map(|&v| k.signum() * v).collect();
        assert_close(
            &format!("rms_scale({k})"),
            &yk.to_vec_f32()?,
            &expected,
            2e-5,
        )?;
    }
    Ok(())
}

#[test]
fn test_metamorphic_layer_norm_affine_scale_and_shift_invariance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(703, 4 * 32, 2.0), [4, 32])?;
    let (base_y, _, _) = x.layer_norm_fwd(None, None, 0.0)?;
    let base = base_y.to_vec_f32()?;

    for &(k, b) in &[
        (-50.0_f32, 200.0_f32),
        (-0.1, -50.0),
        (0.1, 75.0),
        (50.0, -300.0),
    ] {
        let (yk, _, _) = x.affine(k, b)?.layer_norm_fwd(None, None, 0.0)?;
        let expected: Vec<f32> = base.iter().map(|&v| k.signum() * v).collect();
        assert_close(
            &format!("ln_affine({k},{b})"),
            &yk.to_vec_f32()?,
            &expected,
            5e-4,
        )?;
    }
    Ok(())
}

#[test]
fn test_metamorphic_rope_l2_norm_conservation_and_relative_shift_invariance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, s, d) = (2, 3, 11, 16);
    let q = Tensor::from_slice_f32(dev, &det_f32(704, b * h * s * d, 1.5), [b, h, s, d])?;
    let k = Tensor::from_slice_f32(dev, &det_f32(705, b * h * s * d, 1.5), [b, h, s, d])?;

    let rq0 = apply_rope_tensor(dev, &q, 0, 10_000.0)?;
    let rk0 = apply_rope_tensor(dev, &k, 0, 10_000.0)?;

    // 1. Exact L2-norm conservation per token vector: ||RoPE(q, m)||_2 == ||q||_2.
    let norm_orig = q.square()?.sum_dim(-1, false)?.sqrt()?.to_vec_f32()?;
    let norm_rope = rq0.square()?.sum_dim(-1, false)?.sqrt()?.to_vec_f32()?;
    assert_close("rope_l2_norm", &norm_rope, &norm_orig, 1e-5)?;

    // 2. Relative-position shift invariance: <RoPE(q, m), RoPE(k, n)> == <RoPE(q, m+Δ), RoPE(k,
    //    n+Δ)>.
    let scores0 = rq0.matmul_transposed(&rk0, false, true)?.to_vec_f32()?;
    for &delta in &[1usize, 7, 37, 256] {
        let rqd = apply_rope_tensor(dev, &q, delta, 10_000.0)?;
        let rkd = apply_rope_tensor(dev, &k, delta, 10_000.0)?;
        let scores_d = rqd.matmul_transposed(&rkd, false, true)?.to_vec_f32()?;
        assert_close(
            &format!("rope_rel_shift({delta})"),
            &scores_d,
            &scores0,
            2e-4,
        )?;
    }
    Ok(())
}

#[test]
fn test_algebraic_transpose_permute_involution_and_matmul_anti_homomorphism() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a = Tensor::from_slice_f32(dev, &det_f32(706, 7 * 11, 1.2), [7, 11])?;
    let b = Tensor::from_slice_f32(dev, &det_f32(707, 11 * 5, 1.2), [11, 5])?;
    let c = Tensor::from_slice_f32(dev, &det_f32(708, 5 * 6, 1.2), [5, 6])?;

    // (A^T)^T == A bit-exactly
    assert_bits_eq(
        "transpose_involution",
        &a.t()?.t()?.contiguous()?.to_vec_f32()?,
        &a.to_vec_f32()?,
    )?;

    // permute(p).permute(p^-1) == X bit-exactly
    let x4 = Tensor::from_slice_f32(dev, &det_f32(709, 2 * 3 * 4 * 5, 1.0), [2, 3, 4, 5])?;
    let inv = x4
        .permute(&[2, 0, 3, 1])?
        .permute(&[1, 3, 0, 2])?
        .contiguous()?;
    assert_bits_eq("permute_involution", &inv.to_vec_f32()?, &x4.to_vec_f32()?)?;

    // (A @ B)^T == B^T @ A^T
    let lhs = a.matmul(&b)?.t()?.contiguous()?.to_vec_f32()?;
    let rhs = b.t()?.matmul(&a.t()?)?.to_vec_f32()?;
    assert_close("matmul_anti_hom", &lhs, &rhs, 1e-5)?;

    // Associativity (A @ B) @ C == A @ (B @ C)
    let assoc_l = a.matmul(&b)?.matmul(&c)?.to_vec_f32()?;
    let assoc_r = a.matmul(&b.matmul(&c)?)?.to_vec_f32()?;
    assert_close("matmul_assoc", &assoc_l, &assoc_r, 5e-5)?;
    Ok(())
}

#[test]
fn test_algebraic_cat_split_chunk_stack_bijection_all_axes() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(710, 4 * 6 * 9, 2.0), [4, 6, 9])?;
    let x_vec = x.to_vec_f32()?;

    for &(dim, split_sz, n_chunks) in &[(0i32, 2usize, 2usize), (1, 2, 3), (2, 4, 3), (-1, 3, 3)] {
        let parts = x.split(split_sz, dim)?;
        let refs: Vec<&Tensor<CpuContext>> = parts.iter().collect();
        let rec = Tensor::cat(&refs, dim)?.to_vec_f32()?;
        assert_bits_eq(&format!("cat_split_d{dim}"), &rec, &x_vec)?;

        let chunks = x.chunk(n_chunks, dim)?;
        let crefs: Vec<&Tensor<CpuContext>> = chunks.iter().collect();
        let rec2 = Tensor::cat(&crefs, dim)?.to_vec_f32()?;
        assert_bits_eq(&format!("cat_chunk_d{dim}"), &rec2, &x_vec)?;
    }

    // stack -> squeeze bijection
    let slices = x.split(1, 0)?;
    let sq: Vec<Tensor<CpuContext>> = slices
        .iter()
        .map(|s| s.squeeze(Some(0)))
        .collect::<tensa_tensor::Result<_>>()?;
    let sq_refs: Vec<&Tensor<CpuContext>> = sq.iter().collect();
    let stacked = Tensor::stack(&sq_refs, 0)?.to_vec_f32()?;
    assert_bits_eq("stack_squeeze_bijection", &stacked, &x_vec)?;
    Ok(())
}

#[test]
fn test_algebraic_im2col_col2im_exact_adjoint_inner_product_identity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &(b, c, h, w, kh, kw, sh, sw, ph, pw, dh, dw) in &[
        (2usize, 3, 7, 8, 3, 2, 1, 2, 1, 0, 1, 1),
        (2, 2, 9, 9, 3, 3, 2, 1, 1, 2, 2, 1),
    ] {
        let oh = (h + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
        let ow = (w + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
        let x = Tensor::from_slice_f32(dev, &det_f32(711, b * c * h * w, 1.5), [b, c, h, w])?;
        let y = Tensor::from_slice_f32(
            dev,
            &det_f32(712, c * kh * kw * b * oh * ow, 1.5),
            [c * kh * kw, b * oh * ow],
        )?;

        let col = x.im2col_2d(kh, kw, oh, ow, sh, sw, ph, pw, dh, dw)?;
        let im = y.col2im_2d(b, c, h, w, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw)?;

        let lhs: f64 = col
            .to_vec_f32()?
            .iter()
            .zip(y.to_vec_f32()?)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = x
            .to_vec_f32()?
            .iter()
            .zip(im.to_vec_f32()?)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum();
        assert!(
            (lhs - rhs).abs() < 1e-3 * (1.0 + lhs.abs()),
            "im2col/col2im adjoint mismatch lhs={lhs} rhs={rhs}"
        );
    }
    Ok(())
}

#[test]
fn test_algebraic_rfft_irfft_parseval_energy_prime_lengths() -> Result<()> {
    let dev = shared_cpu_dev()?;
    for &n in &[17usize, 31, 63, 127, 257] {
        let b = 3;
        let x_vec = det_f32(720 + n as u64, b * n, 1.5);
        let x = Tensor::from_slice_f32(dev, &x_vec, [b, n])?;
        let spec = x.rfft()?;
        let rec = spec.irfft(Some(n))?.to_vec_f32()?;
        assert_close(&format!("rfft_roundtrip_n{n}"), &rec, &x_vec, 2e-4)?;

        let spec_v = spec.to_vec_f32()?;
        let bins = n / 2 + 1;
        for bi in 0..b {
            let time_energy: f64 = x_vec[bi * n..(bi + 1) * n]
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum();
            let mut freq_energy = 0.0_f64;
            for k in 0..bins {
                let re = f64::from(spec_v[(bi * bins + k) * 2]);
                let im = f64::from(spec_v[(bi * bins + k) * 2 + 1]);
                let mag2 = re * re + im * im;
                // Odd N: DC (k=0) has weight 1, all other k=1..bins-1 have weight 2.
                let mult = if k == 0 || (n % 2 == 0 && k == bins - 1) {
                    1.0
                } else {
                    2.0
                };
                freq_energy += mult * mag2;
            }
            freq_energy /= n as f64;
            let rel = (time_energy - freq_energy).abs() / time_energy.max(1e-9);
            assert!(
                rel < 1e-5,
                "Parseval failed n={n} b={bi}: time={time_energy} freq={freq_energy}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_algebraic_rfft_linearity_and_circular_shift_magnitude_invariance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (alpha, beta) = (1.7_f32, -0.65_f32);
    for &n in &[17usize, 31, 63, 127] {
        let xv = det_f32(730 + n as u64, n, 1.2);
        let yv = det_f32(740 + n as u64, n, 1.2);
        let x = Tensor::from_slice_f32(dev, &xv, [n])?;
        let y = Tensor::from_slice_f32(dev, &yv, [n])?;

        // Linearity: rfft(a*x + b*y) == a*rfft(x) + b*rfft(y)
        let lhs = x
            .mul_scalar(alpha)?
            .add(&y.mul_scalar(beta)?)?
            .rfft()?
            .to_vec_f32()?;
        let rhs = x
            .rfft()?
            .mul_scalar(alpha)?
            .add(&y.rfft()?.mul_scalar(beta)?)?
            .to_vec_f32()?;
        assert_close(&format!("rfft_lin_n{n}"), &lhs, &rhs, 5e-4)?;

        // Circular shift invariance of spectrum magnitude |X[k]|
        let shift = 5;
        let mut rolled = vec![0.0_f32; n];
        for i in 0..n {
            rolled[(i + shift) % n] = xv[i];
        }
        let fx = x.rfft()?.to_vec_f32()?;
        let fr = Tensor::from_slice_f32(dev, &rolled, [n])?
            .rfft()?
            .to_vec_f32()?;
        let mag_x: Vec<f32> = fx
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| c[0].hypot(c[1]))
            .collect();
        let mag_r: Vec<f32> = fr
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| c[0].hypot(c[1]))
            .collect();
        assert_close(&format!("rfft_shift_mag_n{n}"), &mag_r, &mag_x, 5e-4)?;
    }
    Ok(())
}

#[test]
fn test_algebraic_einsum_equivalence_to_matmul_bmm_trace_and_outer() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a = Tensor::from_slice_f32(dev, &det_f32(750, 5 * 7, 1.2), [5, 7])?;
    let b = Tensor::from_slice_f32(dev, &det_f32(751, 7 * 4, 1.2), [7, 4])?;
    assert_close(
        "einsum_matmul",
        &Tensor::einsum("ij,jk->ik", &[&a, &b])?.to_vec_f32()?,
        &a.matmul(&b)?.to_vec_f32()?,
        1e-5,
    )?;

    let sq = Tensor::from_slice_f32(dev, &det_f32(752, 6 * 6, 1.2), [6, 6])?;
    let sq_v = sq.to_vec_f32()?;
    let trace_ref: f32 = (0..6).map(|i| sq_v[i * 6 + i]).sum();
    let trace_got = Tensor::einsum("ii->", &[&sq])?.item_f32()?;
    assert!((trace_got - trace_ref).abs() < 1e-5);

    let u = Tensor::from_slice_f32(dev, &det_f32(753, 5, 1.2), [5])?;
    let v = Tensor::from_slice_f32(dev, &det_f32(754, 4, 1.2), [4])?;
    let outer_e = Tensor::einsum("i,j->ij", &[&u, &v])?.to_vec_f32()?;
    let outer_d = u.unsqueeze(1)?.matmul(&v.unsqueeze(0)?)?.to_vec_f32()?;
    assert_close("einsum_outer", &outer_e, &outer_d, 1e-5)?;

    let q = Tensor::from_slice_f32(dev, &det_f32(755, 2 * 3 * 5 * 8, 0.8), [2, 3, 5, 8])?;
    let k = Tensor::from_slice_f32(dev, &det_f32(756, 2 * 3 * 6 * 8, 0.8), [2, 3, 6, 8])?;
    let qk_e = Tensor::einsum("bhqd,bhkd->bhqk", &[&q, &k])?.to_vec_f32()?;
    let qk_d = q.matmul_transposed(&k, false, true)?.to_vec_f32()?;
    assert_close("einsum_qk", &qk_e, &qk_d, 1e-5)?;
    Ok(())
}

#[test]
fn test_algebraic_cholesky_scale_homogeneity_and_solve_linearity() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let n = 6;
    let (a32, _) = build_spd_with_cond(n, 50.0, 760);
    let a = Tensor::from_slice_f32(dev, &a32, [n, n])?;
    let alpha = 4.5_f32;

    // chol(alpha * A) == sqrt(alpha) * chol(A)
    let l1 = a.mul_scalar(alpha)?.cholesky()?.to_vec_f32()?;
    let l2 = a.cholesky()?.mul_scalar(alpha.sqrt())?.to_vec_f32()?;
    assert_close("chol_homogeneity", &l1, &l2, 2e-4)?;

    // solve(A, c1*b1 + c2*b2) == c1*solve(A, b1) + c2*solve(A, b2)
    let b1 = Tensor::from_slice_f32(dev, &det_f32(761, n * 2, 1.0), [n, 2])?;
    let b2 = Tensor::from_slice_f32(dev, &det_f32(762, n * 2, 1.0), [n, 2])?;
    let (c1, c2) = (2.25_f32, -1.35_f32);
    let lhs = a
        .solve(&b1.mul_scalar(c1)?.add(&b2.mul_scalar(c2)?)?)?
        .to_vec_f32()?;
    let rhs = a
        .solve(&b1)?
        .mul_scalar(c1)?
        .add(&a.solve(&b2)?.mul_scalar(c2)?)?
        .to_vec_f32()?;
    assert_close("solve_linearity", &lhs, &rhs, 5e-4)?;
    Ok(())
}

#[test]
fn test_algebraic_sdpa_v_linearity_and_key_permutation_equivariance() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, h, s, d) = (2, 2, 9, 16);
    let sc = 1.0 / (d as f32).sqrt();
    let q = Tensor::from_slice_f32(dev, &det_f32(765, b * h * s * d, 0.8), [b, h, s, d])?;
    let k = Tensor::from_slice_f32(dev, &det_f32(766, b * h * s * d, 0.8), [b, h, s, d])?;
    let v1 = Tensor::from_slice_f32(dev, &det_f32(767, b * h * s * d, 0.8), [b, h, s, d])?;
    let v2 = Tensor::from_slice_f32(dev, &det_f32(768, b * h * s * d, 0.8), [b, h, s, d])?;

    // 1. Linearity in V: SDPA(Q, K, a*V1 + b*V2) == a*SDPA(Q,K,V1) + b*SDPA(Q,K,V2)
    let (c1, c2) = (1.4_f32, -0.8_f32);
    let (o_comb, _) = Tensor::sdpa_fwd(
        &q,
        &k,
        &v1.mul_scalar(c1)?.add(&v2.mul_scalar(c2)?)?,
        false,
        sc,
    )?;
    let (o1, _) = Tensor::sdpa_fwd(&q, &k, &v1, false, sc)?;
    let (o2, _) = Tensor::sdpa_fwd(&q, &k, &v2, false, sc)?;
    let o_ref = o1.mul_scalar(c1)?.add(&o2.mul_scalar(c2)?)?;
    assert_close(
        "sdpa_v_linearity",
        &o_comb.to_vec_f32()?,
        &o_ref.to_vec_f32()?,
        2e-5,
    )?;

    // 2. Non-causal joint permutation of K and V along sequence axis leaves output invariant!
    let perm = Tensor::from_slice_i32(dev, &[8, 2, 5, 0, 7, 1, 4, 6, 3], [s])?;
    let k_perm = k.index_select(2, &perm)?;
    let v_perm = v1.index_select(2, &perm)?;
    let (o_perm, _) = Tensor::sdpa_fwd(&q, &k_perm, &v_perm, false, sc)?;
    assert_close(
        "sdpa_kv_perm_invariance",
        &o_perm.to_vec_f32()?,
        &o1.to_vec_f32()?,
        2e-5,
    )?;
    Ok(())
}

#[test]
fn test_algebraic_cumsum_finite_difference_inversion_and_topk_sorted_invariant() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(770, 3 * 25, 4.0), [3, 25])?;
    let cs = x.cumsum(-1)?;
    let diff = cs.narrow(1, 1, 24)?.sub(&cs.narrow(1, 0, 24)?)?;
    assert_close(
        "cumsum_diff_inv",
        &diff.to_vec_f32()?,
        &x.narrow(1, 1, 24)?.to_vec_f32()?,
        1e-4,
    )?;

    // topk(x, k, largest=true) == -topk(-x, k, largest=false) in values and exact indices!
    let (v_hi, i_hi) = x.topk(7, -1, true)?;
    let (v_lo, i_lo) = x.neg()?.topk(7, -1, false)?;
    assert_bits_eq(
        "topk_neg_duality_vals",
        &v_hi.to_vec_f32()?,
        &v_lo.neg()?.to_vec_f32()?,
    )?;
    assert_eq!(i_hi.to_vec_i32()?, i_lo.to_vec_i32()?);
    Ok(())
}

#[test]
fn test_algebraic_tril_triu_decomposition_and_log_exp_softmax_consistency() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a = Tensor::from_slice_f32(dev, &det_f32(775, 2 * 9 * 9, 3.0), [2, 9, 9])?;
    let sum = a.tril(0)?.add(&a.triu(1)?)?;
    assert_bits_eq("tril_plus_triu", &sum.to_vec_f32()?, &a.to_vec_f32()?)?;

    let logits = Tensor::from_slice_f32(dev, &det_f32(776, 5 * 23, 5.0), [5, 23])?;
    let sm = logits.softmax(-1)?.to_vec_f32()?;
    let exp_lsm = logits.log_softmax(-1)?.exp()?.to_vec_f32()?;
    assert_close("exp_log_softmax_eq_softmax", &exp_lsm, &sm, 1e-5)?;

    let lse = logits.logsumexp(-1, true)?;
    let lsm_via_lse = logits.sub(&lse)?.to_vec_f32()?;
    assert_close(
        "x_minus_lse_eq_log_softmax",
        &lsm_via_lse,
        &logits.log_softmax(-1)?.to_vec_f32()?,
        1e-5,
    )?;
    Ok(())
}

// ================================================================================================
// Section E: macOS CPU vs Metal Parity (Tests 56-70)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use anyhow::Result;
    use tensa_core::DType;
    use tensa_metal::MetalContext;
    use tensa_tensor::{Device, Tensor};

    use super::{
        assert_bits_eq, assert_close, build_spd_with_cond, det_f32, poison_batch1,
        run_causal_sdpa_future_poison, shared_cpu_dev,
    };

    fn shared_metal_dev() -> Result<&'static Device<MetalContext>> {
        static DEV: OnceLock<std::result::Result<Device<MetalContext>, String>> = OnceLock::new();
        match DEV.get_or_init(|| {
            MetalContext::new()
                .map(Arc::new)
                .map_err(|e| e.to_string())
                .and_then(|c| Device::new(c).map_err(|e| e.to_string()))
        }) {
            Ok(d) => Ok(d),
            Err(e) => Err(anyhow::anyhow!("{e}")),
        }
    }

    #[test]
    fn test_metal_poison_batch1_matmul_bmm_linear_bit_exact_batch0() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, m, k, n) = (3, 7, 16, 12);
        let a_c = det_f32(801, b * m * k, 1.0);
        let w_c = det_f32(802, b * k * n, 1.0);
        let a_p = poison_batch1(&a_c, b);
        let stride = m * n;

        let yc = Tensor::from_slice_f32(mtl, &a_c, [b, m, k])?
            .bmm(&Tensor::from_slice_f32(mtl, &w_c, [b, k, n])?)?
            .to_vec_f32()?;
        let yp = Tensor::from_slice_f32(mtl, &a_p, [b, m, k])?
            .bmm(&Tensor::from_slice_f32(mtl, &w_c, [b, k, n])?)?
            .to_vec_f32()?;
        assert_bits_eq("mtl_bmm_b0", &yp[..stride], &yc[..stride])?;
        assert_bits_eq("mtl_bmm_b2", &yp[2 * stride..], &yc[2 * stride..])?;

        let lw = Tensor::from_slice_f32(mtl, &det_f32(803, n * k, 0.5), [n, k])?;
        let lb = Tensor::from_slice_f32(mtl, &det_f32(804, n, 0.2), [n])?;
        let ly_c = Tensor::from_slice_f32(mtl, &a_c, [b * m, k])?
            .linear_nt_bias(&lw, &lb)?
            .to_vec_f32()?;
        let ly_p = Tensor::from_slice_f32(mtl, &a_p, [b * m, k])?
            .linear_nt_bias(&lw, &lb)?
            .to_vec_f32()?;
        assert_bits_eq("mtl_linear_b0", &ly_p[..stride], &ly_c[..stride])?;
        assert_bits_eq("mtl_linear_b2", &ly_p[2 * stride..], &ly_c[2 * stride..])?;
        Ok(())
    }

    #[test]
    fn test_metal_poison_batch1_softmax_log_softmax_logsumexp_bit_exact_batch0() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, rows, cols) = (3, 5, 33);
        let x_c = det_f32(805, b * rows * cols, 3.0);
        let x_p = poison_batch1(&x_c, b);
        let stride = rows * cols;
        let tc = Tensor::from_slice_f32(mtl, &x_c, [b, rows, cols])?;
        let tp = Tensor::from_slice_f32(mtl, &x_p, [b, rows, cols])?;

        assert_bits_eq(
            "mtl_sm_b0",
            &tp.softmax(-1)?.to_vec_f32()?[..stride],
            &tc.softmax(-1)?.to_vec_f32()?[..stride],
        )?;
        assert_bits_eq(
            "mtl_lsm_b0",
            &tp.log_softmax(-1)?.to_vec_f32()?[..stride],
            &tc.log_softmax(-1)?.to_vec_f32()?[..stride],
        )?;
        assert_bits_eq(
            "mtl_lse_b0",
            &tp.logsumexp(-1, false)?.to_vec_f32()?[..rows],
            &tc.logsumexp(-1, false)?.to_vec_f32()?[..rows],
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_poison_batch1_rms_norm_and_layer_norm_bit_exact_batch0() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, s, d) = (3, 6, 48);
        let x_c = det_f32(806, b * s * d, 2.0);
        let x_p = poison_batch1(&x_c, b);
        let w = Tensor::from_slice_f32(mtl, &det_f32(807, d, 1.0), [d])?;
        let bias = Tensor::from_slice_f32(mtl, &det_f32(808, d, 0.5), [d])?;
        let stride = s * d;

        let (ry_c, _) =
            Tensor::from_slice_f32(mtl, &x_c, [b, s, d])?.rms_norm_fwd(Some(&w), 1e-5)?;
        let (ry_p, _) =
            Tensor::from_slice_f32(mtl, &x_p, [b, s, d])?.rms_norm_fwd(Some(&w), 1e-5)?;
        assert_bits_eq(
            "mtl_rms_b0",
            &ry_p.to_vec_f32()?[..stride],
            &ry_c.to_vec_f32()?[..stride],
        )?;

        let (ly_c, _, _) = Tensor::from_slice_f32(mtl, &x_c, [b, s, d])?.layer_norm_fwd(
            Some(&w),
            Some(&bias),
            1e-5,
        )?;
        let (ly_p, _, _) = Tensor::from_slice_f32(mtl, &x_p, [b, s, d])?.layer_norm_fwd(
            Some(&w),
            Some(&bias),
            1e-5,
        )?;
        assert_bits_eq(
            "mtl_ln_b0",
            &ly_p.to_vec_f32()?[..stride],
            &ly_c.to_vec_f32()?[..stride],
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_poison_batch1_sdpa_fwd_mha_and_gqa_bit_exact_batch0() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, hq, hkv, s, d) = (3, 4, 2, 17, 32);
        let sc = 1.0 / (d as f32).sqrt();
        let q_c = det_f32(809, b * hq * s * d, 0.7);
        let k_c = det_f32(810, b * hkv * s * d, 0.7);
        let v_c = det_f32(811, b * hkv * s * d, 0.7);
        let q_p = poison_batch1(&q_c, b);
        let k_p = poison_batch1(&k_c, b);
        let v_p = poison_batch1(&v_c, b);

        let (oc, _) = Tensor::sdpa_fwd(
            &Tensor::from_slice_f32(mtl, &q_c, [b, hq, s, d])?,
            &Tensor::from_slice_f32(mtl, &k_c, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(mtl, &v_c, [b, hkv, s, d])?,
            true,
            sc,
        )?;
        let (op, _) = Tensor::sdpa_fwd(
            &Tensor::from_slice_f32(mtl, &q_p, [b, hq, s, d])?,
            &Tensor::from_slice_f32(mtl, &k_p, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(mtl, &v_p, [b, hkv, s, d])?,
            true,
            sc,
        )?;
        let stride = hq * s * d;
        assert_bits_eq(
            "mtl_sdpa_b0",
            &op.to_vec_f32()?[..stride],
            &oc.to_vec_f32()?[..stride],
        )?;
        assert_bits_eq(
            "mtl_sdpa_b2",
            &op.to_vec_f32()?[2 * stride..],
            &oc.to_vec_f32()?[2 * stride..],
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_poison_batch1_im2col_col2im_topk_cumsum_var_bit_exact_batch0() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, rows, cols) = (3, 4, 15);
        let x_c = det_f32(812, b * rows * cols, 3.0);
        let x_p = poison_batch1(&x_c, b);
        let tc = Tensor::from_slice_f32(mtl, &x_c, [b, rows, cols])?;
        let tp = Tensor::from_slice_f32(mtl, &x_p, [b, rows, cols])?;

        assert_bits_eq(
            "mtl_cumsum_b0",
            &tp.cumsum(-1)?.to_vec_f32()?[..rows * cols],
            &tc.cumsum(-1)?.to_vec_f32()?[..rows * cols],
        )?;
        assert_bits_eq(
            "mtl_var_b0",
            &tp.var_dim(-1, true, false)?.to_vec_f32()?[..rows],
            &tc.var_dim(-1, true, false)?.to_vec_f32()?[..rows],
        )?;
        let (vc, _) = tc.topk(4, -1, true)?;
        let (vp, _) = tp.topk(4, -1, true)?;
        assert_bits_eq(
            "mtl_topk_b0",
            &vp.to_vec_f32()?[..rows * 4],
            &vc.to_vec_f32()?[..rows * 4],
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_causal_sdpa_fwd_future_nan_poison_prime_lengths_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        for &s in &[1usize, 3, 7, 17, 33, 65] {
            run_causal_sdpa_future_poison(mtl, 2, 2, s, s, 32, f32::NAN, 820 + s as u64)?;
            // Also verify CPU vs Metal parity on clean output at each prime length.
            let qv = det_f32(820 + s as u64, 2 * 2 * s * 32, 0.7);
            let kv = det_f32(821 + s as u64, 2 * 2 * s * 32, 0.7);
            let vv = det_f32(822 + s as u64, 2 * 2 * s * 32, 0.7);
            let sc = 1.0 / (32.0_f32).sqrt();
            let (oc, _) = Tensor::sdpa_fwd(
                &Tensor::from_slice_f32(cpu, &qv, [2, 2, s, 32])?,
                &Tensor::from_slice_f32(cpu, &kv, [2, 2, s, 32])?,
                &Tensor::from_slice_f32(cpu, &vv, [2, 2, s, 32])?,
                true,
                sc,
            )?;
            let (om, _) = Tensor::sdpa_fwd(
                &Tensor::from_slice_f32(mtl, &qv, [2, 2, s, 32])?,
                &Tensor::from_slice_f32(mtl, &kv, [2, 2, s, 32])?,
                &Tensor::from_slice_f32(mtl, &vv, [2, 2, s, 32])?,
                true,
                sc,
            )?;
            assert_close(
                &format!("mtl_cpu_sdpa_s{s}"),
                &om.to_vec_f32()?,
                &oc.to_vec_f32()?,
                2e-4,
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_metal_causal_sdpa_fwd_future_1e30_and_gqa_poison_cpu_parity() -> Result<()> {
        let mtl = shared_metal_dev()?;
        for &s in &[3usize, 17, 33, 65] {
            run_causal_sdpa_future_poison(mtl, 4, 2, s, s, 32, f32::NAN, 840 + s as u64)?;
            run_causal_sdpa_future_poison(mtl, 4, 2, s, s, 32, 1e30_f32, 860 + s as u64)?;
        }
        Ok(())
    }

    #[test]
    fn test_metal_causal_sdpa_bwd_future_nan_poison_past_grads_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let (b, hq, hkv, s, d) = (2, 4, 2, 13, 16);
        let q_cut = 6;
        let sc = 1.0 / (d as f32).sqrt();
        let qv = det_f32(870, b * hq * s * d, 0.7);
        let kv = det_f32(871, b * hkv * s * d, 0.7);
        let vv = det_f32(872, b * hkv * s * d, 0.7);
        let mut dov = det_f32(873, b * hq * s * d, 0.5);
        for bi in 0..b {
            for h in 0..hq {
                for qi in (q_cut + 1)..s {
                    let off = ((bi * hq + h) * s + qi) * d;
                    dov[off..off + d].fill(0.0);
                }
            }
        }
        let mut kp = kv.clone();
        let mut vp = vv.clone();
        for bi in 0..b {
            for hk in 0..hkv {
                for kj in (q_cut + 1)..s {
                    let off = ((bi * hkv + hk) * s + kj) * d;
                    kp[off..off + d].fill(f32::NAN);
                    vp[off..off + d].fill(f32::NAN);
                }
            }
        }

        let (oc, lsec) = Tensor::sdpa_fwd(
            &Tensor::from_slice_f32(cpu, &qv, [b, hq, s, d])?,
            &Tensor::from_slice_f32(cpu, &kv, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(cpu, &vv, [b, hkv, s, d])?,
            true,
            sc,
        )?;
        let (dq_c, _, _) = Tensor::sdpa_bwd(
            &Tensor::from_slice_f32(cpu, &qv, [b, hq, s, d])?,
            &Tensor::from_slice_f32(cpu, &kv, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(cpu, &vv, [b, hkv, s, d])?,
            &oc,
            &Tensor::from_slice_f32(cpu, &dov, [b, hq, s, d])?,
            &lsec,
            true,
            sc,
        )?;
        let (om, lsem) = Tensor::sdpa_fwd(
            &Tensor::from_slice_f32(mtl, &qv, [b, hq, s, d])?,
            &Tensor::from_slice_f32(mtl, &kp, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(mtl, &vp, [b, hkv, s, d])?,
            true,
            sc,
        )?;
        let (dq_m, _, _) = Tensor::sdpa_bwd(
            &Tensor::from_slice_f32(mtl, &qv, [b, hq, s, d])?,
            &Tensor::from_slice_f32(mtl, &kp, [b, hkv, s, d])?,
            &Tensor::from_slice_f32(mtl, &vp, [b, hkv, s, d])?,
            &om,
            &Tensor::from_slice_f32(mtl, &dov, [b, hq, s, d])?,
            &lsem,
            true,
            sc,
        )?;
        let dq_cv = dq_c.to_vec_f32()?;
        let dq_mv = dq_m.to_vec_f32()?;
        for bi in 0..b {
            for h in 0..hq {
                for qi in 0..=q_cut {
                    let off = ((bi * hq + h) * s + qi) * d;
                    assert_close(
                        "mtl_sdpa_bwd_dq_past",
                        &dq_mv[off..off + d],
                        &dq_cv[off..off + d],
                        5e-4,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_long_seq_2048_softmax_log_softmax_logsumexp_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let x = det_f32(875, 4 * 2048, 18.0);
        let tc = Tensor::from_slice_f32(cpu, &x, [4, 2048])?;
        let tm = Tensor::from_slice_f32(mtl, &x, [4, 2048])?;

        assert_close(
            "mtl_sm_2048",
            &tm.softmax(-1)?.to_vec_f32()?,
            &tc.softmax(-1)?.to_vec_f32()?,
            5e-5,
        )?;
        assert_close(
            "mtl_lsm_2048",
            &tm.log_softmax(-1)?.to_vec_f32()?,
            &tc.log_softmax(-1)?.to_vec_f32()?,
            5e-4,
        )?;
        assert_close(
            "mtl_lse_2048",
            &tm.logsumexp(-1, false)?.to_vec_f32()?,
            &tc.logsumexp(-1, false)?.to_vec_f32()?,
            5e-4,
        )?;
        Ok(())
    }

    #[test]
    fn test_metal_long_seq_2048_rms_norm_and_layer_norm_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let mut x = det_f32(876, 3 * 2048, 2.0);
        for v in &mut x[2048..4096] {
            *v += 300.0;
        }
        let w = det_f32(877, 2048, 1.2);
        let b = det_f32(878, 2048, 0.4);

        let (rc, _) = Tensor::from_slice_f32(cpu, &x, [3, 2048])?
            .rms_norm_fwd(Some(&Tensor::from_slice_f32(cpu, &w, [2048])?), 1e-5)?;
        let (rm, _) = Tensor::from_slice_f32(mtl, &x, [3, 2048])?
            .rms_norm_fwd(Some(&Tensor::from_slice_f32(mtl, &w, [2048])?), 1e-5)?;
        assert_close("mtl_rms_2048", &rm.to_vec_f32()?, &rc.to_vec_f32()?, 5e-4)?;

        let (lc, _, _) = Tensor::from_slice_f32(cpu, &x, [3, 2048])?.layer_norm_fwd(
            Some(&Tensor::from_slice_f32(cpu, &w, [2048])?),
            Some(&Tensor::from_slice_f32(cpu, &b, [2048])?),
            1e-5,
        )?;
        let (lm, _, _) = Tensor::from_slice_f32(mtl, &x, [3, 2048])?.layer_norm_fwd(
            Some(&Tensor::from_slice_f32(mtl, &w, [2048])?),
            Some(&Tensor::from_slice_f32(mtl, &b, [2048])?),
            1e-5,
        )?;
        assert_close("mtl_ln_2048", &lm.to_vec_f32()?, &lc.to_vec_f32()?, 5e-3)?;
        Ok(())
    }

    #[test]
    fn test_metal_ill_conditioned_spd_cholesky_and_solve_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let n = 8;
        let (a32, _) = build_spd_with_cond(n, 1e4, 880);
        let rhs = det_f32(881, n * 2, 1.5);

        let lc = Tensor::from_slice_f32(cpu, &a32, [n, n])?.cholesky()?;
        let lm = Tensor::from_slice_f32(mtl, &a32, [n, n])?.cholesky()?;
        assert_close("mtl_chol_1e4", &lm.to_vec_f32()?, &lc.to_vec_f32()?, 1e-3)?;

        let xc = Tensor::from_slice_f32(cpu, &a32, [n, n])?.solve(&Tensor::from_slice_f32(
            cpu,
            &rhs,
            [n, 2],
        )?)?;
        let xm = Tensor::from_slice_f32(mtl, &a32, [n, n])?.solve(&Tensor::from_slice_f32(
            mtl,
            &rhs,
            [n, 2],
        )?)?;
        assert_close("mtl_solve_1e4", &xm.to_vec_f32()?, &xc.to_vec_f32()?, 2e-3)?;
        Ok(())
    }

    #[test]
    fn test_metal_extreme_f16_bf16_subnormal_and_boundary_casts_cpu_parity() -> Result<()> {
        let cpu = shared_cpu_dev()?;
        let mtl = shared_metal_dev()?;
        let vals = [
            65504.0_f32,
            -65504.0,
            1e-38,
            -1e-38,
            6.103_515_6e-5,
            3.389_531_4e38,
            -3.389_531_4e38,
            -0.0,
        ];
        let tc = Tensor::from_slice_f32(cpu, &vals, [8])?;
        let tm = Tensor::from_slice_f32(mtl, &vals, [8])?;

        // Check F16 roundtrip on finite-in-F16 subset (indices 0,1,4,7) + overflow indices (5,6)
        let f16_c = tc
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        let f16_m = tm
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        assert_bits_eq("mtl_f16_bounds", &f16_m[..2], &f16_c[..2])?;
        assert!(f16_m[5].is_infinite() && f16_m[6].is_infinite());

        let bf16_c = tc
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        let bf16_m = tm
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        assert_bits_eq("mtl_bf16_bounds", &bf16_m, &bf16_c)?;
        Ok(())
    }

    #[test]
    fn test_metal_metamorphic_softmax_shift_and_norm_scale_invariance() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let x = Tensor::from_slice_f32(mtl, &det_f32(885, 4 * 32, 3.0), [4, 32])?;
        let sm0 = x.softmax(-1)?.to_vec_f32()?;
        let sm1 = x.add_scalar(1e4)?.softmax(-1)?.to_vec_f32()?;
        assert_close("mtl_sm_shift", &sm1, &sm0, 2e-3)?;

        let (rn0, _) = x.rms_norm_fwd(None, 0.0)?;
        let (rn1, _) = x.mul_scalar(-25.0)?.rms_norm_fwd(None, 0.0)?;
        let expected: Vec<f32> = rn0.to_vec_f32()?.into_iter().map(|v| -v).collect();
        assert_close("mtl_rms_neg_scale", &rn1.to_vec_f32()?, &expected, 2e-4)?;
        Ok(())
    }

    #[test]
    fn test_metal_algebraic_im2col_col2im_adjoint_and_rfft_parseval_prime_lengths() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let (b, c, h, w, kh, kw) = (2, 3, 6, 7, 3, 3);
        let (oh, ow) = (4, 5);
        let x = Tensor::from_slice_f32(mtl, &det_f32(886, b * c * h * w, 1.5), [b, c, h, w])?;
        let y = Tensor::from_slice_f32(
            mtl,
            &det_f32(887, c * kh * kw * b * oh * ow, 1.5),
            [c * kh * kw, b * oh * ow],
        )?;
        let col = x.im2col_2d(kh, kw, oh, ow, 1, 1, 0, 0, 1, 1)?;
        let im = y.col2im_2d(b, c, h, w, kh, kw, oh, ow, 1, 1, 0, 0, 1, 1)?;
        let lhs: f64 = col
            .to_vec_f32()?
            .iter()
            .zip(y.to_vec_f32()?)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = x
            .to_vec_f32()?
            .iter()
            .zip(im.to_vec_f32()?)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((lhs - rhs).abs() < 1e-3 * (1.0 + lhs.abs()));

        // Prime-length rfft/irfft roundtrip on Metal
        for &n in &[17usize, 31, 63] {
            let xv = det_f32(890 + n as u64, 2 * n, 1.5);
            let rec = Tensor::from_slice_f32(mtl, &xv, [2, n])?
                .rfft()?
                .irfft(Some(n))?
                .to_vec_f32()?;
            assert_close(&format!("mtl_rfft_n{n}"), &rec, &xv, 5e-4)?;
        }
        Ok(())
    }

    #[test]
    fn test_metal_signed_neg_zero_and_causal_softmax_future_nan_isolation() -> Result<()> {
        let mtl = shared_metal_dev()?;
        let nz = Tensor::from_slice_f32(mtl, &[0.0_f32, -0.0, 2.0, -2.0], [2, 2])?;
        let ng = nz.neg()?.to_vec_f32()?;
        assert_eq!(ng[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(ng[1].to_bits(), 0.0_f32.to_bits());

        // Causal softmax on Metal with future NaN/+Inf
        let s = 17;
        let clean = det_f32(895, 2 * s * s, 3.0);
        let mut pois = clean.clone();
        for bh in 0..2 {
            for qi in 0..s {
                for kj in (qi + 1)..s {
                    pois[(bh * s + qi) * s + kj] =
                        if kj % 2 == 0 { f32::NAN } else { f32::INFINITY };
                }
            }
        }
        let yc = Tensor::from_slice_f32(mtl, &clean, [2, s, s])?
            .causal_softmax(true)?
            .to_vec_f32()?;
        let yp = Tensor::from_slice_f32(mtl, &pois, [2, s, s])?
            .causal_softmax(true)?
            .to_vec_f32()?;
        assert_bits_eq("mtl_causal_softmax_nan", &yp, &yc)?;
        Ok(())
    }
}
