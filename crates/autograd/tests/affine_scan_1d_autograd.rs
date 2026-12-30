//! Autograd finite-difference gradient verification and API coverage for `affine_scan_1d`
//! across CPU and Metal for both `F32` and `BF16`.
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_autograd::{Variable, affine_scan_1d, no_grad};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn make_data(b: usize, t: usize, d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = b * t * d;
    let a: Vec<f32> = (0..n)
        .map(|i| 0.5 * ((i as f32) * 0.19 + 0.2).sin() + 0.25)
        .collect();
    let u: Vec<f32> = (0..n)
        .map(|i| 0.65 * ((i as f32) * 0.13 - 0.4).cos())
        .collect();
    let w: Vec<f32> = (0..n)
        .map(|i| 0.5 * ((i as f32) * 0.29 + 0.7).sin())
        .collect();
    (a, u, w)
}

fn ref_loss_f64(a: &[f32], u: &[f32], w: &[f32], b: usize, t: usize, d: usize) -> f64 {
    let mut loss = 0.0_f64;
    for bi in 0..b {
        for di in 0..d {
            let base = bi * t * d + di;
            let mut state = f64::from(u[base]);
            loss += state * f64::from(w[base]);
            for ti in 1..t {
                let idx = base + ti * d;
                state = f64::from(a[idx]) * state + f64::from(u[idx]);
                loss += state * f64::from(w[idx]);
            }
        }
    }
    loss
}

fn check_gradcheck_case<B: PrimBackend>(
    dev: &Device<B>,
    b: usize,
    t: usize,
    d: usize,
    dtype: DType,
    use_method: bool,
) -> Result<(f32, f32)> {
    let (a_vals, u_vals, w_vals) = make_data(b, t, d);
    let a_t = Tensor::from_slice_f32(dev, &a_vals, [b, t, d])?.to_dtype(dtype)?;
    let u_t = Tensor::from_slice_f32(dev, &u_vals, [b, t, d])?.to_dtype(dtype)?;
    let w_t = Tensor::from_slice_f32(dev, &w_vals, [b, t, d])?.to_dtype(dtype)?;

    // Exact quantized inputs for finite-difference evaluation.
    let a_q = a_t.to_vec_f32()?;
    let u_q = u_t.to_vec_f32()?;
    let w_q = w_t.to_vec_f32()?;

    let a_var = Variable::new(a_t, true);
    let u_var = Variable::new(u_t, true);
    let w_var = Variable::constant(w_t);

    let s = if use_method {
        a_var.affine_scan_1d(&u_var)?
    } else {
        affine_scan_1d(&a_var, &u_var)?
    };
    assert_eq!(s.dtype(), dtype);

    // Compute scalar loss in F32 so BF16 sum reduction doesn't lose precision on large tensors.
    let loss = s
        .to_dtype(DType::F32)?
        .mul(&w_var.to_dtype(DType::F32)?)?
        .sum_all()?;
    loss.backward()?;

    let ga = a_var
        .grad()
        .ok_or_else(|| anyhow::anyhow!("missing grad_a"))?
        .to_vec_f32()?;
    let gu = u_var
        .grad()
        .ok_or_else(|| anyhow::anyhow!("missing grad_u"))?
        .to_vec_f32()?;

    let n = b * t * d;
    let probes: Vec<usize> = [
        0,
        d.saturating_sub(1),
        d.min(n - 1),
        (n / 3).min(n - 1),
        (n / 2).min(n - 1),
        ((2 * n) / 3).min(n - 1),
        n.saturating_sub(d + 1),
        n - 1,
    ]
    .into_iter()
    .collect();

    let eps = 1e-4_f32;
    let (atol, rtol) = if dtype == DType::F32 {
        (5e-4_f32, 5e-4_f32)
    } else {
        (2.5e-2_f32, 2.5e-2_f32)
    };

    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;

    for &idx in &probes {
        let mut ap = a_q.clone();
        let mut am = a_q.clone();
        ap[idx] += eps;
        am[idx] -= eps;
        let fd_a = ((ref_loss_f64(&ap, &u_q, &w_q, b, t, d)
            - ref_loss_f64(&am, &u_q, &w_q, b, t, d))
            / (2.0 * f64::from(eps))) as f32;
        let err_a = (ga[idx] - fd_a).abs();
        let rel_a = err_a / fd_a.abs().max(1e-3);
        max_abs = max_abs.max(err_a);
        max_rel = max_rel.max(rel_a);
        assert!(
            err_a <= atol + rtol * fd_a.abs(),
            "grad_a mismatch [{b},{t},{d}] {dtype:?} idx={idx}: analytic={} fd={fd_a} err={err_a}",
            ga[idx]
        );

        let mut up = u_q.clone();
        let mut um = u_q.clone();
        up[idx] += eps;
        um[idx] -= eps;
        let fd_u = ((ref_loss_f64(&a_q, &up, &w_q, b, t, d)
            - ref_loss_f64(&a_q, &um, &w_q, b, t, d))
            / (2.0 * f64::from(eps))) as f32;
        let err_u = (gu[idx] - fd_u).abs();
        let rel_u = err_u / fd_u.abs().max(1e-3);
        max_abs = max_abs.max(err_u);
        max_rel = max_rel.max(rel_u);
        assert!(
            err_u <= atol + rtol * fd_u.abs(),
            "grad_u mismatch [{b},{t},{d}] {dtype:?} idx={idx}: analytic={} fd={fd_u} err={err_u}",
            gu[idx]
        );
    }

    Ok((max_abs, max_rel))
}

fn check_autograd_backend<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let cases = [
        (1, 1, 5, false),
        (2, 2, 7, true),
        (1, 64, 16, false),
        (2, 129, 11, true),
        (4, 32, 256, false),
    ];
    for &(b, t, d, use_method) in &cases {
        let _ = check_gradcheck_case(dev, b, t, d, DType::F32, use_method)?;
        let _ = check_gradcheck_case(dev, b, t, d, DType::BF16, use_method)?;
    }

    // Non-contiguous transposed variables must backprop cleanly into leaf buffers.
    for dtype in [DType::F32, DType::BF16] {
        let (b, t, d) = (2, 16, 8);
        let (a_v, u_v, w_v) = make_data(b, t, d);
        let a_leaf = Variable::new(
            Tensor::from_slice_f32(dev, &a_v, [b, d, t])?.to_dtype(dtype)?,
            true,
        );
        let u_leaf = Variable::new(
            Tensor::from_slice_f32(dev, &u_v, [b, d, t])?.to_dtype(dtype)?,
            true,
        );
        let w = Variable::constant(Tensor::from_slice_f32(dev, &w_v, [b, t, d])?);
        let s = affine_scan_1d(&a_leaf.transpose(1, 2)?, &u_leaf.transpose(1, 2)?)?;
        let loss = s.to_dtype(DType::F32)?.mul(&w)?.sum_all()?;
        loss.backward()?;
        let ga_leaf = a_leaf
            .grad()
            .ok_or_else(|| anyhow::anyhow!("missing transposed grad_a"))?;
        let gu_leaf = u_leaf
            .grad()
            .ok_or_else(|| anyhow::anyhow!("missing transposed grad_u"))?;
        assert_eq!(ga_leaf.dims(), &[b, d, t]);
        assert_eq!(gu_leaf.dims(), &[b, d, t]);
        assert!(ga_leaf.to_vec_f32()?.iter().all(|v| v.is_finite()));
        assert!(gu_leaf.to_vec_f32()?.iter().all(|v| v.is_finite()));
    }

    // Partial requires_grad combinations & no_grad guard.
    let (a_v, u_v, _) = make_data(2, 8, 6);
    let a_t = Tensor::from_slice_f32(dev, &a_v, [2, 8, 6])?;
    let u_t = Tensor::from_slice_f32(dev, &u_v, [2, 8, 6])?;

    let a_only = Variable::new(a_t.clone(), true);
    let u_const = Variable::constant(u_t.clone());
    affine_scan_1d(&a_only, &u_const)?.sum_all()?.backward()?;
    assert!(a_only.grad().is_some());
    assert!(u_const.grad().is_none());

    let a_const = Variable::constant(a_t.clone());
    let u_only = Variable::new(u_t.clone(), true);
    affine_scan_1d(&a_const, &u_only)?.sum_all()?.backward()?;
    assert!(a_const.grad().is_none());
    assert!(u_only.grad().is_some());

    let ng_out = no_grad(|| affine_scan_1d(&Variable::new(a_t, true), &Variable::new(u_t, true)))?;
    assert!(!ng_out.requires_grad());

    // End-to-end chain rule through upstream sigmoid / affine transforms.
    let (raw_a_v, raw_u_v, w_v) = make_data(2, 12, 8);
    let raw_a = Variable::new(Tensor::from_slice_f32(dev, &raw_a_v, [2, 12, 8])?, true);
    let raw_u = Variable::new(Tensor::from_slice_f32(dev, &raw_u_v, [2, 12, 8])?, true);
    let w = Variable::constant(Tensor::from_slice_f32(dev, &w_v, [2, 12, 8])?);
    let s = raw_a.sigmoid()?.affine_scan_1d(&raw_u.mul_scalar(1.3)?)?;
    s.mul(&w)?.sum_all()?.backward()?;
    assert!(raw_a.grad().is_some());
    assert!(raw_u.grad().is_some());

    // Pure BF16 forward + backward (native BF16 upstream gradient, zero F32 upcast).
    let a_bf16 = Variable::new(
        Tensor::from_slice_f32(dev, &raw_a_v, [2, 12, 8])?.to_dtype(DType::BF16)?,
        true,
    );
    let u_bf16 = Variable::new(
        Tensor::from_slice_f32(dev, &raw_u_v, [2, 12, 8])?.to_dtype(DType::BF16)?,
        true,
    );
    let w_bf16 =
        Variable::constant(Tensor::from_slice_f32(dev, &w_v, [2, 12, 8])?.to_dtype(DType::BF16)?);
    let s_bf16 = a_bf16.affine_scan_1d(&u_bf16)?;
    assert_eq!(s_bf16.dtype(), DType::BF16);
    s_bf16.mul(&w_bf16)?.sum_all()?.backward()?;
    let ga_bf16 = a_bf16
        .grad()
        .ok_or_else(|| anyhow::anyhow!("missing pure-bf16 grad_a"))?;
    let gu_bf16 = u_bf16
        .grad()
        .ok_or_else(|| anyhow::anyhow!("missing pure-bf16 grad_u"))?;
    assert_eq!(ga_bf16.dtype(), DType::BF16);
    assert_eq!(gu_bf16.dtype(), DType::BF16);
    assert!(ga_bf16.to_vec_f32()?.iter().all(|v| v.is_finite()));
    assert!(gu_bf16.to_vec_f32()?.iter().all(|v| v.is_finite()));

    Ok(())
}

#[test]
fn test_should_pass_autograd_gradcheck_affine_scan_1d_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_autograd_backend(&dev)?;
    dev.trim_cache();
    assert_eq!(dev.allocator_stats().live_bytes, 0);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_autograd_gradcheck_affine_scan_1d_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_autograd_backend(&dev)?;
    dev.trim_cache();
    assert_eq!(dev.allocator_stats().live_bytes, 0);
    Ok(())
}
