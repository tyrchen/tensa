//! Integration tests for fused 1-kernel first-order linear recurrence scan (`affine_scan_1d` and
//! `affine_scan_1d_bwd`) across CPU and Metal for both `F32` and `BF16`.
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn ref_affine_scan_1d_fwd(a: &[f32], u: &[f32], b: usize, t: usize, d: usize) -> Vec<f32> {
    let mut s = vec![0.0_f64; b * t * d];
    for bi in 0..b {
        for di in 0..d {
            let base = bi * t * d + di;
            let mut state = f64::from(u[base]);
            s[base] = state;
            for ti in 1..t {
                let idx = base + ti * d;
                state = f64::from(a[idx]) * state + f64::from(u[idx]);
                s[idx] = state;
            }
        }
    }
    s.into_iter().map(|v| v as f32).collect()
}

fn ref_affine_scan_1d_bwd(
    a: &[f32],
    s: &[f32],
    grad_s: &[f32],
    b: usize,
    t: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut grad_a = vec![0.0_f64; b * t * d];
    let mut grad_u = vec![0.0_f64; b * t * d];
    for bi in 0..b {
        for di in 0..d {
            let base = bi * t * d + di;
            let mut delta_next = 0.0_f64;
            for ti in (0..t).rev() {
                let idx = base + ti * d;
                let mut delta = f64::from(grad_s[idx]);
                if ti + 1 < t {
                    delta += f64::from(a[idx + d]) * delta_next;
                }
                grad_u[idx] = delta;
                if ti > 0 {
                    grad_a[idx] = delta * f64::from(s[idx - d]);
                } else {
                    grad_a[idx] = 0.0;
                }
                delta_next = delta;
            }
        }
    }
    (
        grad_a.into_iter().map(|v| v as f32).collect(),
        grad_u.into_iter().map(|v| v as f32).collect(),
    )
}

fn gen_inputs(b: usize, t: usize, d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = b * t * d;
    // Keep |a| <= 0.85 so long recurrences (T=129) stay well-conditioned in F32 & BF16.
    let a: Vec<f32> = (0..n)
        .map(|i| 0.55 * ((i as f32) * 0.17 + 0.3).sin() + 0.25)
        .collect();
    let u: Vec<f32> = (0..n)
        .map(|i| 0.7 * ((i as f32) * 0.11 - 0.5).cos())
        .collect();
    let gs: Vec<f32> = (0..n)
        .map(|i| 0.6 * ((i as f32) * 0.23 + 0.1).sin())
        .collect();
    (a, u, gs)
}

fn assert_close(label: &str, got: &[f32], exp: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f32;
    let mut worst_idx = 0_usize;
    for (i, (&g, &e)) in got.iter().zip(exp).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite value at {i}: {g}");
        let err = (g - e).abs();
        let tol = atol + rtol * e.abs();
        if err > max_abs {
            max_abs = err;
            worst_idx = i;
        }
        assert!(
            err <= tol,
            "{label}: mismatch at {i}: got={g}, exp={e}, abs={err}, tol={tol}"
        );
    }
    let _ = (max_abs, worst_idx);
}

fn check_case<B: PrimBackend>(
    dev: &Device<B>,
    b: usize,
    t: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    let (a_f32, u_f32, gs_f32) = gen_inputs(b, t, d);
    let a_t = Tensor::from_slice_f32(dev, &a_f32, [b, t, d])?;
    let u_t = Tensor::from_slice_f32(dev, &u_f32, [b, t, d])?;
    let gs_t = Tensor::from_slice_f32(dev, &gs_f32, [b, t, d])?;

    let (a_in, u_in, gs_in) = if dtype == DType::BF16 {
        (
            a_t.to_dtype(DType::BF16)?,
            u_t.to_dtype(DType::BF16)?,
            gs_t.to_dtype(DType::BF16)?,
        )
    } else {
        (a_t, u_t, gs_t)
    };

    let s = a_in.affine_scan_1d(&u_in)?;
    assert_eq!(s.dtype(), dtype);
    assert_eq!(s.dims(), &[b, t, d]);

    let (ga, gu) = Tensor::affine_scan_1d_bwd(&a_in, &s, &gs_in)?;
    assert_eq!(ga.dtype(), dtype);
    assert_eq!(gu.dtype(), dtype);
    assert_eq!(ga.dims(), &[b, t, d]);
    assert_eq!(gu.dims(), &[b, t, d]);

    // Compare against f64 reference evaluated on the exact input values (after BF16 rounding if
    // BF16).
    let a_q = a_in.to_vec_f32()?;
    let u_q = u_in.to_vec_f32()?;
    let gs_q = gs_in.to_vec_f32()?;
    let s_got = s.to_vec_f32()?;
    let ga_got = ga.to_vec_f32()?;
    let gu_got = gu.to_vec_f32()?;

    let s_ref = ref_affine_scan_1d_fwd(&a_q, &u_q, b, t, d);
    // Backward reads the stored `s` buffer (`s_got`), so compute reference against `s_got`.
    let (ga_ref, gu_ref) = ref_affine_scan_1d_bwd(&a_q, &s_got, &gs_q, b, t, d);

    let (atol, rtol) = if dtype == DType::F32 {
        (1e-5, 1e-5)
    } else {
        (2e-2, 2e-2)
    };
    let tag = format!("shape=[{b},{t},{d}] dtype={dtype:?}");
    assert_close(&format!("fwd {tag}"), &s_got, &s_ref, atol, rtol);
    assert_close(&format!("bwd_ga {tag}"), &ga_got, &ga_ref, atol, rtol);
    assert_close(&format!("bwd_gu {tag}"), &gu_got, &gu_ref, atol, rtol);

    // grad_a[:, 0, :] must be identically zero for every batch and feature lane.
    for bi in 0..b {
        for di in 0..d {
            let idx = bi * t * d + di;
            assert_eq!(
                ga_got[idx], 0.0,
                "grad_a[{bi}, 0, {di}] must be 0.0 for {tag}, got {}",
                ga_got[idx]
            );
        }
    }
    Ok(())
}

fn check_backend<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    // Cover scalar & vec4 paths, B=1 & B>1, T=1, 2, 64, 128, 129, and non-mul4 dims.
    let cases = [
        (1, 1, 1),
        (1, 1, 17),
        (2, 2, 7),
        (1, 64, 16),
        (4, 64, 384),
        (2, 129, 13),
        (8, 128, 128),
        (16, 1, 384),
        (16, 2, 384),
    ];
    for &(b, t, d) in &cases {
        check_case(dev, b, t, d, DType::F32)?;
        check_case(dev, b, t, d, DType::BF16)?;
    }

    // Verify s_0 = u_0 independence from a[:, 0, :] (even when a[:, 0, :] is NaN or huge).
    for dtype in [DType::F32, DType::BF16] {
        let (b, t, d) = (2, 8, 8);
        let (mut a_f32, u_f32, gs_f32) = gen_inputs(b, t, d);
        for bi in 0..b {
            for di in 0..d {
                a_f32[bi * t * d + di] = f32::NAN;
            }
        }
        let a = Tensor::from_slice_f32(dev, &a_f32, [b, t, d])?.to_dtype(dtype)?;
        let u = Tensor::from_slice_f32(dev, &u_f32, [b, t, d])?.to_dtype(dtype)?;
        let gs = Tensor::from_slice_f32(dev, &gs_f32, [b, t, d])?.to_dtype(dtype)?;
        let s = a.affine_scan_1d(&u)?;
        let (ga, gu) = Tensor::affine_scan_1d_bwd(&a, &s, &gs)?;
        for (name, vals) in [
            ("s", s.to_vec_f32()?),
            ("ga", ga.to_vec_f32()?),
            ("gu", gu.to_vec_f32()?),
        ] {
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "a[:,0,:] NaN leaked into {name} for {dtype:?}"
            );
        }
    }

    // Verify non-contiguous inputs (transposed + narrowed with non-zero offset) for F32 and BF16.
    for dtype in [DType::F32, DType::BF16] {
        let (b, t_full, d) = (2, 24, 12);
        let (a_raw, u_raw, gs_raw) = gen_inputs(b, t_full, d);
        // Build [B, D, T_full], transpose to [B, T_full, D], then narrow to [B, 17, D] at offset 3.
        let a_nc = Tensor::from_slice_f32(dev, &a_raw, [b, d, t_full])?
            .to_dtype(dtype)?
            .transpose(1, 2)?
            .narrow(1, 3, 17)?;
        let u_nc = Tensor::from_slice_f32(dev, &u_raw, [b, d, t_full])?
            .to_dtype(dtype)?
            .transpose(1, 2)?
            .narrow(1, 3, 17)?;
        let gs_nc = Tensor::from_slice_f32(dev, &gs_raw, [b, d, t_full])?
            .to_dtype(dtype)?
            .transpose(1, 2)?
            .narrow(1, 3, 17)?;
        assert!(!a_nc.is_contiguous());
        assert!(!u_nc.is_contiguous());

        let s_nc = a_nc.affine_scan_1d(&u_nc)?;
        let (ga_nc, gu_nc) = Tensor::affine_scan_1d_bwd(&a_nc, &s_nc, &gs_nc)?;

        let a_c = a_nc.contiguous()?;
        let u_c = u_nc.contiguous()?;
        let gs_c = gs_nc.contiguous()?;
        let s_c = a_c.affine_scan_1d(&u_c)?;
        let (ga_c, gu_c) = Tensor::affine_scan_1d_bwd(&a_c, &s_c, &gs_c)?;

        assert_eq!(s_nc.to_vec_f32()?, s_c.to_vec_f32()?);
        assert_eq!(ga_nc.to_vec_f32()?, ga_c.to_vec_f32()?);
        assert_eq!(gu_nc.to_vec_f32()?, gu_c.to_vec_f32()?);
    }

    // Empty dimensions must succeed without dispatching kernels.
    for shape in [[0, 4, 8], [2, 0, 8], [2, 4, 0]] {
        let a = Tensor::zeros(dev, shape, DType::F32)?;
        let u = Tensor::zeros(dev, shape, DType::F32)?;
        let s = a.affine_scan_1d(&u)?;
        assert_eq!(s.dims(), &shape);
        let (ga, gu) = Tensor::affine_scan_1d_bwd(&a, &s, &u)?;
        assert_eq!(ga.dims(), &shape);
        assert_eq!(gu.dims(), &shape);
    }

    // Validation errors: wrong rank, shape mismatch, dtype mismatch, unsupported dtype.
    let bad_2d = Tensor::zeros(dev, [4, 8], DType::F32)?;
    assert!(bad_2d.affine_scan_1d(&bad_2d).is_err());
    let a3 = Tensor::zeros(dev, [2, 4, 8], DType::F32)?;
    let u3_bad = Tensor::zeros(dev, [2, 5, 8], DType::F32)?;
    assert!(a3.affine_scan_1d(&u3_bad).is_err());
    let u3_bf16 = Tensor::zeros(dev, [2, 4, 8], DType::BF16)?;
    assert!(a3.affine_scan_1d(&u3_bf16).is_err());
    let f16_t = Tensor::zeros(dev, [2, 4, 8], DType::F16)?;
    assert!(f16_t.affine_scan_1d(&f16_t).is_err());
    assert!(Tensor::affine_scan_1d_bwd(&a3, &u3_bad, &a3).is_err());
    assert!(Tensor::affine_scan_1d_bwd(&a3, &a3, &u3_bf16).is_err());

    Ok(())
}

#[test]
fn test_should_match_reference_affine_scan_1d_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_backend(&dev)?;
    dev.trim_cache();
    assert_eq!(dev.allocator_stats().live_bytes, 0);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_reference_affine_scan_1d_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_backend(&dev)?;
    dev.trim_cache();
    assert_eq!(dev.allocator_stats().live_bytes, 0);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_cpu_metal_parity_affine_scan_1d() -> Result<()> {
    let cpu = Device::new(Arc::new(CpuContext::new()))?;
    let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;

    for &(b, t, d) in &[(2, 129, 13), (8, 128, 128), (4, 64, 384)] {
        let (a_v, u_v, gs_v) = gen_inputs(b, t, d);
        for dtype in [DType::F32, DType::BF16] {
            let a_cpu = Tensor::from_slice_f32(&cpu, &a_v, [b, t, d])?.to_dtype(dtype)?;
            let u_cpu = Tensor::from_slice_f32(&cpu, &u_v, [b, t, d])?.to_dtype(dtype)?;
            let gs_cpu = Tensor::from_slice_f32(&cpu, &gs_v, [b, t, d])?.to_dtype(dtype)?;
            let s_cpu = a_cpu.affine_scan_1d(&u_cpu)?;
            let (ga_cpu, gu_cpu) = Tensor::affine_scan_1d_bwd(&a_cpu, &s_cpu, &gs_cpu)?;

            let a_gpu = Tensor::from_slice_f32(&metal, &a_v, [b, t, d])?.to_dtype(dtype)?;
            let u_gpu = Tensor::from_slice_f32(&metal, &u_v, [b, t, d])?.to_dtype(dtype)?;
            let gs_gpu = Tensor::from_slice_f32(&metal, &gs_v, [b, t, d])?.to_dtype(dtype)?;
            let s_gpu = a_gpu.affine_scan_1d(&u_gpu)?;
            let (ga_gpu, gu_gpu) = Tensor::affine_scan_1d_bwd(&a_gpu, &s_gpu, &gs_gpu)?;

            let tol = if dtype == DType::F32 { 1e-5 } else { 1e-2 };
            let tag = format!("cpu_vs_metal [{b},{t},{d}] {dtype:?}");
            assert_close(
                &format!("s {tag}"),
                &s_gpu.to_vec_f32()?,
                &s_cpu.to_vec_f32()?,
                tol,
                tol,
            );
            assert_close(
                &format!("ga {tag}"),
                &ga_gpu.to_vec_f32()?,
                &ga_cpu.to_vec_f32()?,
                tol,
                tol,
            );
            assert_close(
                &format!("gu {tag}"),
                &gu_gpu.to_vec_f32()?,
                &gu_cpu.to_vec_f32()?,
                tol,
                tol,
            );
        }
    }

    cpu.trim_cache();
    metal.trim_cache();
    assert_eq!(cpu.allocator_stats().live_bytes, 0);
    assert_eq!(metal.allocator_stats().live_bytes, 0);
    Ok(())
}
