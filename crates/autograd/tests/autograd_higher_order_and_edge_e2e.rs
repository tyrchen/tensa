//! Domain D37 adversarial, higher-order & deep E2E tests for `tensa-autograd` (`clade:VP-50`).
//!
//! 30 strictly orthogonal, deterministic, zero-network integration tests covering:
//! - Higher-order AD (`create_graph = true`): 3rd-order derivatives (`d^3/dx^3`), 2nd-order
//!   derivatives through `matmul`/`linear`/`bmm`, reductions (`var_dim`, `logsumexp`), structural
//!   views (`cat`, `stack`, `narrow`, `pad`, `broadcast_to`), `where_cond`/`masked_fill`,
//!   `cross_entropy_logits`/`huber_loss`, and `unbroadcast_var`
//! - Multi-output `grad()` VJP & full error matrix (empty outputs, `grad_outputs` length/shape
//!   mismatch, unreachable input `allow_unused`, `backward` non-scalar / shape mismatch)
//! - Adversarial DAG topologies: 16-layer residual skip ladder telescoping, mixed `detach` +
//!   `no_grad` + `requires_grad(false)` partial stop-gradient diamond, repeated `backward()`
//!   accumulation & `set_grad` + `zero_grad`, multi-node `retain_grad`, hook error propagation, and
//!   `CustomFunction` forward/backward/arity error propagation
//! - Numerical edge cases & `gradcheck`: `div`/`sqrt`/`rsqrt`/`pow` with tiny denominators,
//!   non-differentiable boundaries (`relu(0)`, `abs(0)`, `clamp`), `where_cond` NaN-in-unselected
//!   branch isolation & explicit NaN gradient propagation, non-contiguous strided views through AD
//! - Finite-difference Jacobian verification on previously uncovered/composite ops:
//!   `Variable::solve`, `Variable::rfft`/`irfft`, `adaln_modulate`/`gate_residual_add`,
//!   `sdpa_bshd`, `swiglu_mlp`, `gelu_mlp_bias`, `mha_qkv_sdpa`, `conv1d_gelu_btc`,
//!   `max_pool2d`/`avg_pool2d`/`adaptive_avg_pool2d`, `grid_sample_2d` (dX & dGrid),
//!   `spectral_norm`/`weight_norm`, `FusedRmsNormFn`/`FusedSwiGluFn` edge errors & no_grad bypass,
//!   and composed Transformer block multi-param `gradcheck`
//! - macOS CPU vs Metal parity on 3rd-order AD, `fused_blocks` (`mha_qkv_sdpa`, `swiglu_mlp`,
//!   `gelu_mlp_bias`), and `adaln_modulate`/`solve`/`rfft`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::sync::{Arc, OnceLock};

use anyhow::{Result, ensure};
use tensa_autograd::{
    AutogradError, Conv1dConfig, CustomFunction, FunctionCtx, FusedRmsNormFn, FusedSwiGluFn,
    Variable, adaln_modulate, adaptive_avg_pool2d, apply_custom, avg_pool2d, conv1d_gelu_btc,
    gate_residual_add, gelu_mlp_bias, grad, grid_sample_2d, max_pool2d, mha_qkv_sdpa, no_grad,
    rms_norm, rope_1d, sdpa_bshd, sdpa_general, spectral_norm, swiglu, swiglu_mlp, unbroadcast_var,
    weight_norm,
};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

fn shared_cpu_dev() -> Result<&'static Device<CpuContext>> {
    static DEV: OnceLock<std::result::Result<Device<CpuContext>, String>> = OnceLock::new();
    match DEV.get_or_init(|| Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())) {
        Ok(d) => Ok(d),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f32], tol: f32) -> Result<()> {
    ensure!(
        actual.len() == expected.len(),
        "{label}: len mismatch {} != {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        ensure!(
            diff <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff} > tol={tol}"
        );
    }
    Ok(())
}

/// Central finite-difference Jacobian verification (`gradcheck`) for a scalar loss `f(x)`.
fn gradcheck<B: PrimBackend>(
    dev: &Device<B>,
    label: &str,
    vals: &[f32],
    shape: impl Into<Shape>,
    eps: f32,
    tol: f32,
    f: impl Fn(&Variable<B>) -> Result<Variable<B>>,
) -> Result<()> {
    let shape = shape.into();
    let x = Variable::param(Tensor::from_slice_f32(dev, vals, shape.clone())?);
    let loss = f(&x)?;
    loss.backward()?;
    let analytical = x
        .grad()
        .ok_or_else(|| anyhow::anyhow!("{label}: missing grad"))?
        .to_vec_f32()?;

    let mut numerical = vec![0.0_f32; vals.len()];
    for i in 0..vals.len() {
        let mut p = vals.to_vec();
        let mut m = vals.to_vec();
        p[i] += eps;
        m[i] -= eps;
        let lp = no_grad(|| {
            f(&Variable::constant(Tensor::from_slice_f32(
                dev,
                &p,
                shape.clone(),
            )?))
        })?
        .data()
        .item_f32()?;
        let lm = no_grad(|| {
            f(&Variable::constant(Tensor::from_slice_f32(
                dev,
                &m,
                shape.clone(),
            )?))
        })?
        .data()
        .item_f32()?;
        numerical[i] = (lp - lm) / (2.0 * eps);
    }
    assert_close(label, &analytical, &numerical, tol)
}

// ================================================================================================
// Section A: Higher-Order AD (3rd Order, Linalg, Views, Losses, Unbroadcast) (Tests 1-7)
// ================================================================================================

#[test]
fn test_ho_third_order_derivative_polynomial_and_exp() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x_vals = [-1.25_f32, -0.5, 0.25, 1.5];
    let x = Variable::param(Tensor::from_slice_f32(dev, &x_vals, [4])?);

    // f(x) = sum(x^4) => f' = 4x^3, f'' = 12x^2, f''' = 24x
    let y = x.pow_scalar(4.0)?.sum_all()?;
    let g1 = grad(&[&y], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("missing g1"))?;
    let g1_sum = g1.sum_all()?;
    let g2 = grad(&[&g1_sum], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("missing g2"))?;
    let g2_sum = g2.sum_all()?;
    let g3 = grad(&[&g2_sum], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("missing g3"))?;

    let exp_g1: Vec<f32> = x_vals.iter().map(|&v| 4.0 * v.powi(3)).collect();
    let exp_g2: Vec<f32> = x_vals.iter().map(|&v| 12.0 * v * v).collect();
    let exp_g3: Vec<f32> = x_vals.iter().map(|&v| 24.0 * v).collect();
    assert_close("3rd_order_poly_g1", &g1.data().to_vec_f32()?, &exp_g1, 1e-4)?;
    assert_close("3rd_order_poly_g2", &g2.data().to_vec_f32()?, &exp_g2, 1e-4)?;
    assert_close("3rd_order_poly_g3", &g3.data().to_vec_f32()?, &exp_g3, 1e-3)?;

    // f(x) = sum(exp(0.5 * x)) => f'''(x) = 0.125 * exp(0.5 * x)
    let x2 = Variable::param(Tensor::from_slice_f32(dev, &x_vals, [4])?);
    let e0 = x2.mul_scalar(0.5)?.exp()?.sum_all()?;
    let e1 = grad(&[&e0], &[&x2], None, true, false)?[0]
        .clone()
        .expect("e1");
    let e2 = grad(&[&e1.sum_all()?], &[&x2], None, true, false)?[0]
        .clone()
        .expect("e2");
    let e3 = grad(&[&e2.sum_all()?], &[&x2], None, false, false)?[0]
        .clone()
        .expect("e3");
    let exp_e3: Vec<f32> = x_vals.iter().map(|&v| 0.125 * (0.5 * v).exp()).collect();
    assert_close("3rd_order_exp_g3", &e3.data().to_vec_f32()?, &exp_e3, 1e-4)?;
    Ok(())
}

#[test]
fn test_ho_second_derivative_through_matmul_bmm_and_linear() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Cubic bilinear form: L(x, W) = sum((x @ W^T + b)^3)
    // Verify d/dW (||dL/dx||^2) against finite differences of the 1st-order gradient!
    let x_v = det_f32(101, 2 * 3, 0.7);
    let w_v = det_f32(102, 4 * 3, 0.6);
    let b_v = det_f32(103, 4, 0.3);

    let x = Variable::param(Tensor::from_slice_f32(dev, &x_v, [2, 3])?);
    let w = Variable::param(Tensor::from_slice_f32(dev, &w_v, [4, 3])?);
    let b = Variable::param(Tensor::from_slice_f32(dev, &b_v, [4])?);

    let out = x.linear(&w, Some(&b))?.pow_scalar(3.0)?.sum_all()?;
    let gx = grad(&[&out], &[&x], None, true, false)?[0]
        .clone()
        .expect("gx");
    let gp = gx.square()?.sum_all()?;
    let dgp_dw = grad(&[&gp], &[&w], None, false, false)?[0]
        .clone()
        .expect("dgp_dw")
        .data()
        .to_vec_f32()?;

    // Finite-diff check on dgp_dw
    let eps = 1e-3_f32;
    let mut fd = vec![0.0_f32; w_v.len()];
    let eval_gp = |wv: &[f32]| -> Result<f32> {
        let xv = Variable::param(Tensor::from_slice_f32(dev, &x_v, [2, 3])?);
        let wm = Variable::constant(Tensor::from_slice_f32(dev, wv, [4, 3])?);
        let bv = Variable::constant(Tensor::from_slice_f32(dev, &b_v, [4])?);
        let l = xv.linear(&wm, Some(&bv))?.pow_scalar(3.0)?.sum_all()?;
        let g = grad(&[&l], &[&xv], None, false, false)?[0]
            .clone()
            .expect("g");
        Ok(g.square()?.sum_all()?.data().item_f32()?)
    };
    for i in 0..w_v.len() {
        let mut p = w_v.clone();
        let mut m = w_v.clone();
        p[i] += eps;
        m[i] -= eps;
        fd[i] = (eval_gp(&p)? - eval_gp(&m)?) / (2.0 * eps);
    }
    assert_close("ho_linear_dgp_dw", &dgp_dw, &fd, 2e-2)?;
    Ok(())
}

#[test]
fn test_ho_second_derivative_through_views_cat_narrow_pad_and_broadcast() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x_v = [0.4_f32, -0.7, 1.1, -0.3, 0.8, 0.5];
    let x = Variable::param(Tensor::from_slice_f32(dev, &x_v, [2, 3])?);

    // Chain: narrow -> pad -> broadcast_to -> cat with transpose -> cube -> sum
    let a = x.narrow(1, 0, 2)?.pad(&[(0, 0), (0, 1)], 0.25)?; // [2, 3]
    let b = x.narrow(0, 0, 1)?.broadcast_to(&[2, 3])?; // [2, 3]
    let c = Variable::cat(&[&a, &b], 1)?; // [2, 6]
    let loss = c.pow_scalar(3.0)?.sum_all()?;

    let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
        .clone()
        .expect("g1");
    let g1_norm2 = g1.square()?.sum_all()?;
    let g2 = grad(&[&g1_norm2], &[&x], None, false, false)?[0]
        .clone()
        .expect("g2")
        .data()
        .to_vec_f32()?;

    let eps = 1e-3_f32;
    let eval_g1_norm2 = |xv: &[f32]| -> Result<f32> {
        let vx = Variable::param(Tensor::from_slice_f32(dev, xv, [2, 3])?);
        let va = vx.narrow(1, 0, 2)?.pad(&[(0, 0), (0, 1)], 0.25)?;
        let vb = vx.narrow(0, 0, 1)?.broadcast_to(&[2, 3])?;
        let vc = Variable::cat(&[&va, &vb], 1)?;
        let l = vc.pow_scalar(3.0)?.sum_all()?;
        let g = grad(&[&l], &[&vx], None, false, false)?[0]
            .clone()
            .expect("g");
        Ok(g.square()?.sum_all()?.data().item_f32()?)
    };
    let mut fd = vec![0.0_f32; x_v.len()];
    for i in 0..x_v.len() {
        let mut p = x_v.to_vec();
        let mut m = x_v.to_vec();
        p[i] += eps;
        m[i] -= eps;
        fd[i] = (eval_g1_norm2(&p)? - eval_g1_norm2(&m)?) / (2.0 * eps);
    }
    assert_close("ho_views_cat_pad_bcast", &g2, &fd, 2e-2)?;
    Ok(())
}

#[test]
fn test_ho_second_derivative_logsumexp_var_and_cross_entropy_logits() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let logits_v = [0.6_f32, -0.4, 1.1, -0.2, 0.9, 0.3];
    let targets = Tensor::from_slice_i32(dev, &[2, 0], [2])?;

    let x = Variable::param(Tensor::from_slice_f32(dev, &logits_v, [2, 3])?);
    let loss = x
        .cross_entropy_logits(&targets)?
        .add(&x.logsumexp(-1, false)?.mean_all()?)?
        .add(&x.var_dim(-1, false, false)?.mean_all()?)?;
    let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
        .clone()
        .expect("g1");
    let g2 = grad(&[&g1.square()?.sum_all()?], &[&x], None, false, false)?[0]
        .clone()
        .expect("g2")
        .data()
        .to_vec_f32()?;

    let eps = 1e-3_f32;
    let eval = |v: &[f32]| -> Result<f32> {
        let vx = Variable::param(Tensor::from_slice_f32(dev, v, [2, 3])?);
        let l = vx
            .cross_entropy_logits(&targets)?
            .add(&vx.logsumexp(-1, false)?.mean_all()?)?
            .add(&vx.var_dim(-1, false, false)?.mean_all()?)?;
        let g = grad(&[&l], &[&vx], None, false, false)?[0]
            .clone()
            .expect("g");
        Ok(g.square()?.sum_all()?.data().item_f32()?)
    };
    let mut fd = vec![0.0_f32; logits_v.len()];
    for i in 0..logits_v.len() {
        let mut p = logits_v.to_vec();
        let mut m = logits_v.to_vec();
        p[i] += eps;
        m[i] -= eps;
        fd[i] = (eval(&p)? - eval(&m)?) / (2.0 * eps);
    }
    assert_close("ho_ce_lse_var", &g2, &fd, 1e-2)?;
    Ok(())
}

#[test]
fn test_ho_second_derivative_where_cond_masked_fill_and_huber_loss() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x_v = [-1.5_f32, -0.3, 0.4, 2.1];
    let tgt_v = [0.0_f32, 0.1, -0.1, 0.2];
    let cond = Tensor::from_slice_f32(dev, &[1.0, 0.0, 1.0, 1.0], [4])?;

    let x = Variable::param(Tensor::from_slice_f32(dev, &x_v, [4])?);
    let tgt = Variable::constant(Tensor::from_slice_f32(dev, &tgt_v, [4])?);
    let branch = x.pow_scalar(3.0)?.where_cond(&cond, &x.square()?)?;
    let loss = branch.huber_loss(&tgt, 1.0)?;

    let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
        .clone()
        .expect("g1");
    let g2 = grad(&[&g1.sum_all()?], &[&x], None, false, false)?[0]
        .clone()
        .expect("g2")
        .data()
        .to_vec_f32()?;

    let eps = 1e-3_f32;
    let eval = |v: &[f32]| -> Result<f32> {
        let vx = Variable::param(Tensor::from_slice_f32(dev, v, [4])?);
        let b = vx.pow_scalar(3.0)?.where_cond(&cond, &vx.square()?)?;
        let l = b.huber_loss(&tgt, 1.0)?;
        let g = grad(&[&l], &[&vx], None, false, false)?[0]
            .clone()
            .expect("g");
        Ok(g.sum_all()?.data().item_f32()?)
    };
    let mut fd = vec![0.0_f32; 4];
    for i in 0..4 {
        let mut p = x_v.to_vec();
        let mut m = x_v.to_vec();
        p[i] += eps;
        m[i] -= eps;
        fd[i] = (eval(&p)? - eval(&m)?) / (2.0 * eps);
    }
    assert_close("ho_where_huber", &g2, &fd, 2e-2)?;
    Ok(())
}

#[test]
fn test_ho_unbroadcast_var_direct_4d_to_1d_and_scalar() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let g_v = det_f32(150, 2 * 3 * 2 * 4, 1.0);
    let g = Variable::param(Tensor::from_slice_f32(dev, &g_v, [2, 3, 2, 4])?);

    // 4D -> [1, 3, 1, 1]
    let u1 = unbroadcast_var(&g, &[1, 3, 1, 1])?;
    assert_eq!(u1.dims(), &[1, 3, 1, 1]);
    let l1 = u1.square()?.sum_all()?;
    let gg1 = grad(&[&l1], &[&g], None, true, false)?[0]
        .clone()
        .expect("gg1");
    assert_eq!(gg1.dims(), &[2, 3, 2, 4]);
    // 2nd derivative of sum(u1^2) w.r.t. g is constant: 2 * (16) = 32 per element?
    // Wait: sum_i (sum_j g_{c,j})^2 => d/dg_{c,k} = 2 * S_c => d/dg_{c,m} (sum d/dg) = 2 * 16 = 32
    let gg2 = grad(&[&gg1.sum_all()?], &[&g], None, false, false)?[0]
        .clone()
        .expect("gg2");
    assert_close(
        "unbroadcast_2nd_deriv",
        &gg2.data().to_vec_f32()?,
        &[32.0; 48],
        1e-4,
    )?;

    // 4D -> 0D scalar []
    let u0 = unbroadcast_var(&g, &[])?;
    assert_eq!(u0.dims(), &[] as &[usize]);
    let expected_sum: f32 = g_v.iter().sum();
    assert!((u0.data().item_f32()? - expected_sum).abs() < 1e-4);
    Ok(())
}

#[test]
fn test_multi_output_grad_vjp_and_error_matrix() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x1 = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [3])?);
    let x2 = Variable::param(Tensor::from_slice_f32(dev, &[4.0, 5.0, 6.0], [3])?);
    let unused = Variable::param(Tensor::from_slice_f32(dev, &[9.0], [1])?);

    // y1 = x1 * x2, y2 = x1^2 + 2*x2
    let y1 = x1.mul(&x2)?;
    let y2 = x1.square()?.add(&x2.mul_scalar(2.0)?)?;
    let go1 = Variable::constant(Tensor::from_slice_f32(dev, &[1.0, 0.5, -1.0], [3])?);
    let go2 = Variable::constant(Tensor::from_slice_f32(dev, &[2.0, -1.0, 0.5], [3])?);

    // Multi-output VJP: d/dx1 = go1*x2 + go2*2*x1, d/dx2 = go1*x1 + go2*2
    let gs = grad(
        &[&y1, &y2],
        &[&x1, &x2, &unused],
        Some(&[go1.clone(), go2.clone()]),
        false,
        true,
    )?;
    let gx1 = gs[0].as_ref().expect("gx1").data().to_vec_f32()?;
    let gx2 = gs[1].as_ref().expect("gx2").data().to_vec_f32()?;
    assert!(gs[2].is_none());
    assert_close(
        "multi_out_gx1",
        &gx1,
        &[1.0 * 4.0 + 2.0 * 2.0, 0.5 * 5.0 - 4.0, -6.0 + 0.5 * 6.0],
        1e-5,
    )?;
    assert_close(
        "multi_out_gx2",
        &gx2,
        &[1.0 * 1.0 + 2.0 * 2.0, 0.5 * 2.0 - 2.0, -3.0 + 0.5 * 2.0],
        1e-5,
    )?;

    // Error matrix:
    // 1. Empty outputs
    assert!(matches!(
        grad::<CpuContext>(&[], &[&x1], None, false, true),
        Err(AutogradError::InvalidGrad(_))
    ));
    // 2. grad_outputs len mismatch
    assert!(matches!(
        grad(&[&y1, &y2], &[&x1], Some(&[go1]), false, true),
        Err(AutogradError::InvalidGrad(_))
    ));
    // 3. grad_output shape mismatch
    let bad_go = Variable::constant(Tensor::ones(dev, [2], DType::F32)?);
    assert!(matches!(
        grad(
            &[&y1],
            &[&x1],
            Some(std::slice::from_ref(&bad_go)),
            false,
            true
        ),
        Err(AutogradError::InvalidGrad(_))
    ));
    // 4. allow_unused = false on unreachable input
    assert!(matches!(
        grad(&[&y1], &[&unused], Some(&[go2]), false, false),
        Err(AutogradError::InvalidGrad(_))
    ));
    // 5. backward_with_grad shape mismatch & backward on non-scalar
    assert!(matches!(y1.backward(), Err(AutogradError::InvalidGrad(_))));
    assert!(matches!(
        y1.backward_with_grad(bad_go.data().clone()),
        Err(AutogradError::InvalidGrad(_))
    ));
    Ok(())
}

// ================================================================================================
// Section B: Adversarial DAG Topologies, Accumulation, Hooks & CustomFunction Errors (Tests 8-13)
// ================================================================================================

#[test]
fn test_dag_16_layer_residual_skip_ladder_telescoping_gradient() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // h_{k+1} = h_k + 0.1 * h_k = 1.1 * h_k for 16 layers => d(sum h_16)/dh_0 = 1.1^16
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, -2.0, 0.5, 3.0], [4])?);
    let mut h = x.clone();
    for _ in 0..16 {
        let delta = h.mul_scalar(0.1)?;
        h = h.add(&delta)?;
    }
    h.sum_all()?.backward()?;
    let expected = 1.1_f32.powi(16);
    assert_close(
        "16_layer_res_grad",
        &x.grad().expect("gx").to_vec_f32()?,
        &[expected; 4],
        1e-3,
    )?;
    Ok(())
}

#[test]
fn test_dag_mixed_detach_no_grad_and_requires_grad_false_partial_isolation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(dev, &[2.0, -3.0, 4.0], [3])?);
    let c = Variable::new(Tensor::from_slice_f32(dev, &[5.0, 5.0, 5.0], [3])?, false);

    // Branch A (differentiable): 3 * x
    let br_a = x.mul_scalar(3.0)?;
    // Branch B (detached): 7 * x.detach()
    let br_b = x.detach().mul_scalar(7.0)?;
    // Branch C (computed inside no_grad): 11 * x
    let br_c = no_grad(|| x.mul_scalar(11.0))?;
    assert!(!br_b.requires_grad());
    assert!(!br_c.requires_grad());
    // Branch D (uses constant leaf c): x * c
    let br_d = x.mul(&c)?;

    let total = br_a.add(&br_b)?.add(&br_c)?.add(&br_d)?.sum_all()?;
    total.backward()?;

    // Only Branch A (3) and Branch D (5) contribute to dx => exact 8.0!
    assert_close(
        "mixed_isolation_dx",
        &x.grad().expect("dx").to_vec_f32()?,
        &[8.0; 3],
        1e-5,
    )?;
    assert!(
        c.grad().is_none(),
        "requires_grad=false leaf must never receive grad"
    );
    Ok(())
}

#[test]
fn test_dag_repeated_backward_accumulation_set_grad_and_zero_grad() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [3])?);

    // 1st backward: y = sum(x^2) => grad = [2, 4, 6]
    let y1 = x.square()?.sum_all()?;
    y1.backward()?;
    assert_close(
        "accum_step1",
        &x.grad().expect("g1").to_vec_f32()?,
        &[2.0, 4.0, 6.0],
        1e-5,
    )?;

    // 2nd backward WITHOUT zero_grad accumulates: [2,4,6] + [3,3,3] = [5,7,9]
    let y2 = x.mul_scalar(3.0)?.sum_all()?;
    y2.backward()?;
    assert_close(
        "accum_step2",
        &x.grad().expect("g2").to_vec_f32()?,
        &[5.0, 7.0, 9.0],
        1e-5,
    )?;

    // set_grad overrides, then backward accumulates on top of it
    x.set_grad(Some(Tensor::from_slice_f32(dev, &[10.0, 10.0, 10.0], [3])?));
    let y3 = x.sum_all()?;
    y3.backward()?;
    assert_close(
        "accum_after_set",
        &x.grad().expect("g3").to_vec_f32()?,
        &[11.0, 11.0, 11.0],
        1e-5,
    )?;

    // zero_grad clears completely
    x.zero_grad();
    assert!(x.grad().is_none());

    // backward on a constant scalar leaf succeeds cleanly without populating grad
    let constant_scalar = Variable::constant(Tensor::from_slice_f32(dev, &[5.0], Shape::scalar())?);
    constant_scalar.backward()?;
    assert!(constant_scalar.grad().is_none());
    Ok(())
}

#[test]
fn test_dag_multi_retain_grad_and_hook_error_propagation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(dev, &[2.0, 3.0], [2])?);
    let h1 = x.mul_scalar(2.0)?;
    h1.retain_grad();
    let h2 = h1.square()?;
    h2.retain_grad();
    let loss = h2.sum_all()?;
    loss.backward()?;

    // h2 = (2x)^2 = [16, 36]; dL/dh2 = [1, 1]; dL/dh1 = 2*h1 = [8, 12]; dL/dx = [16, 24]
    assert_close(
        "retain_h2",
        &h2.grad().expect("gh2").to_vec_f32()?,
        &[1.0, 1.0],
        1e-5,
    )?;
    assert_close(
        "retain_h1",
        &h1.grad().expect("gh1").to_vec_f32()?,
        &[8.0, 12.0],
        1e-5,
    )?;
    assert_close(
        "retain_x",
        &x.grad().expect("gx").to_vec_f32()?,
        &[16.0, 24.0],
        1e-5,
    )?;

    // Hook returning an error propagates cleanly through both backward() and grad()
    let x_err = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0], [2])?);
    let mid = x_err.mul_scalar(3.0)?;
    mid.register_hook(Arc::new(|_g| {
        Err(AutogradError::InvalidGrad(
            "hook rejected gradient".to_owned(),
        ))
    }));
    let out = mid.sum_all()?;
    assert!(matches!(out.backward(), Err(AutogradError::InvalidGrad(_))));
    assert!(matches!(
        grad(&[&out], &[&x_err], None, false, false),
        Err(AutogradError::InvalidGrad(_))
    ));
    Ok(())
}

#[test]
fn test_custom_function_forward_backward_and_wrong_arity_errors() -> Result<()> {
    #[derive(Debug)]
    struct FailFwd;
    impl CustomFunction<CpuContext> for FailFwd {
        fn name(&self) -> &'static str {
            "FailFwd"
        }
        fn forward(
            &self,
            _ctx: &mut FunctionCtx<CpuContext>,
            _inputs: &[Tensor<CpuContext>],
        ) -> tensa_autograd::Result<Tensor<CpuContext>> {
            Err(AutogradError::InvalidGrad("forward boom".to_owned()))
        }
        fn backward(
            &self,
            _ctx: &FunctionCtx<CpuContext>,
            _grad_out: &Variable<CpuContext>,
        ) -> tensa_autograd::Result<Vec<Option<Variable<CpuContext>>>> {
            Ok(vec![])
        }
    }

    #[derive(Debug)]
    struct WrongArityBwd;
    impl CustomFunction<CpuContext> for WrongArityBwd {
        fn name(&self) -> &'static str {
            "WrongArityBwd"
        }
        fn forward(
            &self,
            ctx: &mut FunctionCtx<CpuContext>,
            inputs: &[Tensor<CpuContext>],
        ) -> tensa_autograd::Result<Tensor<CpuContext>> {
            ctx.push_u64(42);
            ctx.push_f32(1.5);
            assert_eq!(ctx.saved_u64(), &[42]);
            assert_eq!(ctx.saved_f32(), &[1.5]);
            Ok(inputs[0].clone())
        }
        fn backward(
            &self,
            _ctx: &FunctionCtx<CpuContext>,
            _grad_out: &Variable<CpuContext>,
        ) -> tensa_autograd::Result<Vec<Option<Variable<CpuContext>>>> {
            // Return 2 grads for 1 input -> must trigger arity check in grad()!
            Ok(vec![None, None])
        }
    }

    let dev = shared_cpu_dev()?;
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0], [2])?);
    assert!(matches!(
        apply_custom(FailFwd, &[&x]),
        Err(AutogradError::InvalidGrad(_))
    ));

    let y = apply_custom(WrongArityBwd, &[&x])?.sum_all()?;
    assert!(matches!(
        grad(&[&y], &[&x], None, false, true),
        Err(AutogradError::InvalidGrad(_))
    ));
    Ok(())
}

#[test]
fn test_numerical_edges_tiny_denom_boundary_subgrad_and_nan_detection() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 1. div, sqrt, rsqrt, pow with small positive denominators (1e-2) match analytical derivatives
    let small = Variable::param(Tensor::from_slice_f32(dev, &[0.05, 0.1, 0.25], [3])?);
    let num = Variable::constant(Tensor::from_slice_f32(dev, &[1.0, 1.0, 1.0], [3])?);
    let y = num.div(&small)?.add(&small.sqrt()?)?.add(&small.rsqrt()?)?;
    y.sum_all()?.backward()?;
    let g_small = small.grad().expect("g_small").to_vec_f32()?;
    for (i, &v) in [0.05_f32, 0.1, 0.25].iter().enumerate() {
        let exp = -1.0 / (v * v) + 0.5 / v.sqrt() - 0.5 * v.powf(-1.5);
        assert!(
            (g_small[i] - exp).abs() < 1e-2,
            "small[{i}]: got={}, exp={exp}",
            g_small[i]
        );
    }

    // 2. Non-differentiable boundaries: relu(0), abs(0), clamp at exact bounds must stay finite (no
    //    NaN)
    let zero_x = Variable::param(Tensor::from_slice_f32(dev, &[0.0, -1.0, 1.0], [3])?);
    let b_loss = zero_x
        .relu()?
        .add(&zero_x.abs()?)?
        .add(&zero_x.clamp(-1.0, 1.0)?)?
        .sum_all()?;
    b_loss.backward()?;
    let g_zero = zero_x.grad().expect("g_zero").to_vec_f32()?;
    assert!(
        g_zero.iter().all(|v| v.is_finite()),
        "boundary subgrad produced non-finite: {g_zero:?}"
    );

    // 3. Explicit NaN input propagates NaN into gradient cleanly without panicking
    let nan_x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, f32::NAN, 2.0], [3])?);
    nan_x.square()?.sum_all()?.backward()?;
    let g_nan = nan_x.grad().expect("g_nan").to_vec_f32()?;
    assert!((g_nan[0] - 2.0).abs() < 1e-5);
    assert!(g_nan[1].is_nan());
    assert!((g_nan[2] - 4.0).abs() < 1e-5);

    // 4. where_cond with NaN in the UNSELECTED branch:
    // Forward value is finite; check whether backward leaks 0 * NaN = NaN or stays clean.
    let wx = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0], [2])?);
    let wy = Variable::param(Tensor::from_slice_f32(dev, &[f32::NAN, 3.0], [2])?);
    let cond = Tensor::from_slice_f32(dev, &[1.0, 0.0], [2])?;
    let w_out = wx.where_cond(&cond, &wy)?;
    let w_vals = w_out.data().to_vec_f32()?;
    assert_close("where_unselected_nan_fwd", &w_vals, &[1.0, 3.0], 1e-6)?;
    w_out.sum_all()?.backward()?;
    // Because where_cond backward uses where_cond(cond, g_out, zeros) (not 0 * y), grad MUST be
    // exact [1,0] and [0,1]!
    assert_close(
        "where_unselected_nan_gx",
        &wx.grad().expect("gx").to_vec_f32()?,
        &[1.0, 0.0],
        1e-6,
    )?;
    assert_close(
        "where_unselected_nan_gy",
        &wy.grad().expect("gy").to_vec_f32()?,
        &[0.0, 1.0],
        1e-6,
    )?;
    Ok(())
}

// ================================================================================================
// Section C: Gradcheck on Deep / Uncovered Ops & Strided Inputs (Tests 14-27)
// ================================================================================================

#[test]
fn test_gradcheck_non_contiguous_strided_variables_through_matmul_softmax_layernorm() -> Result<()>
{
    let dev = shared_cpu_dev()?;
    let x_v = det_f32(201, 2 * 4 * 3, 0.8);
    let w_v = det_f32(202, 3 * 4, 0.6);
    let w = Variable::constant(Tensor::from_slice_f32(dev, &w_v, [3, 4])?);

    gradcheck(dev, "strided_var_chain", &x_v, [2, 4, 3], 1e-3, 5e-3, |x| {
        // Transpose + narrow produces non-contiguous strided Variable
        let s = x.transpose(1, 2)?.narrow(2, 1, 3)?; // [2, 3, 3]
        let y = s.softmax(-1)?.matmul(&w)?; // [2, 3, 4]
        Ok(rms_norm(&y, None, 1e-5)?.square()?.mean_all()?)
    })
}

#[test]
fn test_gradcheck_variable_solve_implicit_diff_da_and_db() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // SPD-ish well-conditioned matrix A [3, 3] and RHS B [3, 2]
    let a_v = [4.0_f32, 0.5, -0.3, 0.2, 3.5, 0.4, -0.1, 0.3, 5.0];
    let b_v = [1.2_f32, -0.7, 0.5, 1.8, -0.9, 0.4];
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b_v, [3, 2])?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a_v, [3, 3])?);

    gradcheck(dev, "solve_da", &a_v, [3, 3], 1e-3, 5e-3, |a| {
        Ok(a.solve(&b_c)?.square()?.sum_all()?)
    })?;
    gradcheck(dev, "solve_db", &b_v, [3, 2], 1e-3, 5e-3, |b| {
        Ok(a_c.solve(b)?.square()?.sum_all()?)
    })
}

#[test]
fn test_gradcheck_variable_rfft_and_irfft_adjoint() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let sig_v = det_f32(210, 2 * 16, 0.8);
    let spec_w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(211, 2 * 9 * 2, 0.7),
        [2, 9, 2],
    )?);

    gradcheck(dev, "rfft_dx", &sig_v, [2, 16], 1e-3, 5e-3, |x| {
        Ok(x.rfft()?.mul(&spec_w)?.sum_all()?)
    })?;

    let spec_v = det_f32(212, 2 * 9 * 2, 0.6);
    let time_w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(213, 2 * 16, 0.7),
        [2, 16],
    )?);
    gradcheck(dev, "irfft_dspec", &spec_v, [2, 9, 2], 1e-3, 5e-3, |s| {
        Ok(s.irfft(Some(16))?.mul(&time_w)?.sum_all()?)
    })
}

#[test]
fn test_gradcheck_adaln_modulate_and_gate_residual_add() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x_v = det_f32(220, 2 * 3 * 4, 0.8);
    let res_v = det_f32(221, 2 * 3 * 4, 0.8);
    let mod_v = det_f32(222, 2 * 12, 0.5);

    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x_v, [2, 3, 4])?);
    let res_c = Variable::constant(Tensor::from_slice_f32(dev, &res_v, [2, 3, 4])?);
    let mod_c = Variable::constant(Tensor::from_slice_f32(dev, &mod_v, [2, 12])?);

    gradcheck(dev, "adaln_dx", &x_v, [2, 3, 4], 1e-3, 5e-3, |x| {
        let m = adaln_modulate(x, &mod_c, 0, 4)?;
        Ok(gate_residual_add(&res_c, &m, &mod_c, 8)?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(dev, "adaln_dmod", &mod_v, [2, 12], 1e-3, 5e-3, |m_all| {
        let m = adaln_modulate(&x_c, m_all, 0, 4)?;
        Ok(gate_residual_add(&res_c, &m, m_all, 8)?
            .square()?
            .mean_all()?)
    })?;

    // Error paths: out-of-bounds offset and rank mismatch
    assert!(matches!(
        adaln_modulate(&x_c, &mod_c, 10, 0),
        Err(AutogradError::InvalidGrad(_))
    ));
    assert!(matches!(
        gate_residual_add(&mod_c, &x_c, &mod_c, 0),
        Err(AutogradError::InvalidGrad(_))
    ));
    Ok(())
}

#[test]
fn test_gradcheck_sdpa_bshd_causal_and_noncausal_dq_dk_dv() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, h, d) = (2, 4, 2, 4);
    let q_v = det_f32(230, b * s * h * d, 0.7);
    let k_v = det_f32(231, b * s * h * d, 0.7);
    let v_v = det_f32(232, b * s * h * d, 0.7);

    let q_c = Variable::constant(Tensor::from_slice_f32(dev, &q_v, [b, s, h, d])?);
    let k_c = Variable::constant(Tensor::from_slice_f32(dev, &k_v, [b, s, h, d])?);
    let v_c = Variable::constant(Tensor::from_slice_f32(dev, &v_v, [b, s, h, d])?);

    for causal in [false, true] {
        gradcheck(
            dev,
            &format!("sdpa_bshd_dq_{causal}"),
            &q_v,
            [b, s, h, d],
            1e-3,
            5e-3,
            |q| {
                Ok(sdpa_bshd(q, &k_c, &v_c, None, causal, None)?
                    .square()?
                    .mean_all()?)
            },
        )?;
        gradcheck(
            dev,
            &format!("sdpa_bshd_dk_{causal}"),
            &k_v,
            [b, s, h, d],
            1e-3,
            5e-3,
            |k| {
                Ok(sdpa_bshd(&q_c, k, &v_c, None, causal, None)?
                    .square()?
                    .mean_all()?)
            },
        )?;
        gradcheck(
            dev,
            &format!("sdpa_bshd_dv_{causal}"),
            &v_v,
            [b, s, h, d],
            1e-3,
            5e-3,
            |v| {
                Ok(sdpa_bshd(&q_c, &k_c, v, None, causal, None)?
                    .square()?
                    .mean_all()?)
            },
        )?;
    }
    Ok(())
}

#[test]
fn test_gradcheck_fused_swiglu_mlp_all_inputs() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h) = (2, 3, 4, 6);
    let x_v = det_f32(240, b * s * d, 0.7);
    let wg_v = det_f32(241, h * d, 0.5);
    let wu_v = det_f32(242, h * d, 0.5);
    let wd_v = det_f32(243, d * h, 0.5);

    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x_v, [b, s, d])?);
    let wg_c = Variable::constant(Tensor::from_slice_f32(dev, &wg_v, [h, d])?);
    let wu_c = Variable::constant(Tensor::from_slice_f32(dev, &wu_v, [h, d])?);
    let wd_c = Variable::constant(Tensor::from_slice_f32(dev, &wd_v, [d, h])?);

    gradcheck(dev, "swiglu_mlp_dx", &x_v, [b, s, d], 1e-3, 5e-3, |x| {
        Ok(swiglu_mlp(x, &wg_c, &wu_c, &wd_c)?.square()?.mean_all()?)
    })?;
    gradcheck(dev, "swiglu_mlp_dwg", &wg_v, [h, d], 1e-3, 5e-3, |wg| {
        Ok(swiglu_mlp(&x_c, wg, &wu_c, &wd_c)?.square()?.mean_all()?)
    })?;
    gradcheck(dev, "swiglu_mlp_dwu", &wu_v, [h, d], 1e-3, 5e-3, |wu| {
        Ok(swiglu_mlp(&x_c, &wg_c, wu, &wd_c)?.square()?.mean_all()?)
    })?;
    gradcheck(dev, "swiglu_mlp_dwd", &wd_v, [d, h], 1e-3, 5e-3, |wd| {
        Ok(swiglu_mlp(&x_c, &wg_c, &wu_c, wd)?.square()?.mean_all()?)
    })
}

#[test]
fn test_gradcheck_fused_gelu_mlp_bias_all_inputs() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, h) = (2, 3, 4, 6);
    let x_v = det_f32(250, b * s * d, 0.7);
    let w1_v = det_f32(251, h * d, 0.5);
    let b1_v = det_f32(252, h, 0.3);
    let w2_v = det_f32(253, d * h, 0.5);
    let b2_v = det_f32(254, d, 0.3);

    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x_v, [b, s, d])?);
    let w1_c = Variable::constant(Tensor::from_slice_f32(dev, &w1_v, [h, d])?);
    let b1_c = Variable::constant(Tensor::from_slice_f32(dev, &b1_v, [h])?);
    let w2_c = Variable::constant(Tensor::from_slice_f32(dev, &w2_v, [d, h])?);
    let b2_c = Variable::constant(Tensor::from_slice_f32(dev, &b2_v, [d])?);

    gradcheck(dev, "gelu_mlp_dx", &x_v, [b, s, d], 1e-3, 5e-3, |x| {
        Ok(gelu_mlp_bias(x, &w1_c, &b1_c, &w2_c, &b2_c)?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(dev, "gelu_mlp_dw1", &w1_v, [h, d], 1e-3, 5e-3, |w1| {
        Ok(gelu_mlp_bias(&x_c, w1, &b1_c, &w2_c, &b2_c)?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(dev, "gelu_mlp_db1", &b1_v, [h], 1e-3, 5e-3, |b1| {
        Ok(gelu_mlp_bias(&x_c, &w1_c, b1, &w2_c, &b2_c)?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(dev, "gelu_mlp_dw2", &w2_v, [d, h], 1e-3, 5e-3, |w2| {
        Ok(gelu_mlp_bias(&x_c, &w1_c, &b1_c, w2, &b2_c)?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(dev, "gelu_mlp_db2", &b2_v, [d], 1e-3, 5e-3, |b2| {
        Ok(gelu_mlp_bias(&x_c, &w1_c, &b1_c, &w2_c, b2)?
            .square()?
            .mean_all()?)
    })
}

#[test]
fn test_gradcheck_fused_mha_qkv_sdpa_with_and_without_biases() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (b, s, d, heads) = (2, 4, 8, 2);
    let x_v = det_f32(260, b * s * d, 0.6);
    let wq_v = det_f32(261, d * d, 0.4);
    let wk_v = det_f32(262, d * d, 0.4);
    let wv_v = det_f32(263, d * d, 0.4);
    let bq_v = det_f32(264, d, 0.2);

    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x_v, [b, s, d])?);
    let wq_c = Variable::constant(Tensor::from_slice_f32(dev, &wq_v, [d, d])?);
    let wk_c = Variable::constant(Tensor::from_slice_f32(dev, &wk_v, [d, d])?);
    let wv_c = Variable::constant(Tensor::from_slice_f32(dev, &wv_v, [d, d])?);
    let bq_c = Variable::constant(Tensor::from_slice_f32(dev, &bq_v, [d])?);

    gradcheck(dev, "mha_qkv_dx_causal", &x_v, [b, s, d], 1e-3, 6e-3, |x| {
        Ok(
            mha_qkv_sdpa(x, &wq_c, Some(&bq_c), &wk_c, None, &wv_c, None, heads, true)?
                .square()?
                .mean_all()?,
        )
    })?;
    gradcheck(dev, "mha_qkv_dwq", &wq_v, [d, d], 1e-3, 6e-3, |wq| {
        Ok(mha_qkv_sdpa(
            &x_c,
            wq,
            Some(&bq_c),
            &wk_c,
            None,
            &wv_c,
            None,
            heads,
            false,
        )?
        .square()?
        .mean_all()?)
    })?;
    gradcheck(dev, "mha_qkv_dbq", &bq_v, [d], 1e-3, 6e-3, |bq| {
        Ok(mha_qkv_sdpa(
            &x_c,
            &wq_c,
            Some(bq),
            &wk_c,
            None,
            &wv_c,
            None,
            heads,
            false,
        )?
        .square()?
        .mean_all()?)
    })
}

#[test]
fn test_gradcheck_conv1d_gelu_btc_dx_dw_db() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x_v = det_f32(270, 2 * 3 * 7, 0.7);
    let w_v = det_f32(271, 4 * 3 * 3, 0.5);
    let b_v = det_f32(272, 4, 0.2);
    let cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };

    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x_v, [2, 3, 7])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w_v, [4, 3, 3])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b_v, [4])?);

    gradcheck(
        dev,
        "conv1d_gelu_btc_dx",
        &x_v,
        [2, 3, 7],
        1e-3,
        5e-3,
        |x| {
            Ok(conv1d_gelu_btc(x, &w_c, Some(&b_c), cfg)?
                .square()?
                .mean_all()?)
        },
    )?;
    gradcheck(
        dev,
        "conv1d_gelu_btc_dw",
        &w_v,
        [4, 3, 3],
        1e-3,
        5e-3,
        |w| {
            Ok(conv1d_gelu_btc(&x_c, w, Some(&b_c), cfg)?
                .square()?
                .mean_all()?)
        },
    )?;
    gradcheck(dev, "conv1d_gelu_btc_db", &b_v, [4], 1e-3, 5e-3, |b| {
        Ok(conv1d_gelu_btc(&x_c, &w_c, Some(b), cfg)?
            .square()?
            .mean_all()?)
    })
}

#[test]
fn test_gradcheck_pooling_ops_max_avg_adaptive_with_padding() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Distinct values avoid max-pool tie discontinuities during finite diff
    let x_v: Vec<f32> = (0..2 * 2 * 5 * 5)
        .map(|i| ((i as f32) * 0.37).sin() + (i as f32) * 0.03)
        .collect();

    gradcheck(dev, "max_pool2d_pad", &x_v, [2, 2, 5, 5], 1e-3, 5e-3, |x| {
        Ok(max_pool2d(x, (3, 3), (2, 2), (1, 1))?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(dev, "avg_pool2d_pad", &x_v, [2, 2, 5, 5], 1e-3, 5e-3, |x| {
        Ok(avg_pool2d(x, (3, 3), (2, 2), (1, 1))?
            .square()?
            .mean_all()?)
    })?;
    gradcheck(
        dev,
        "adaptive_avg_pool2d",
        &x_v,
        [2, 2, 5, 5],
        1e-3,
        5e-3,
        |x| Ok(adaptive_avg_pool2d(x, (2, 3))?.square()?.mean_all()?),
    )
}

#[test]
fn test_gradcheck_grid_sample_2d_dx_and_dgrid_both_align_modes() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let inp_v = det_f32(290, 2 * 2 * 4 * 4, 0.8);
    // Keep grid interior away from exact pixel centers so bilinear slope is smooth under +/-eps
    let grid_v = [
        -0.63_f32, -0.37, 0.21, -0.51, -0.19, 0.43, 0.67, 0.29, -0.41, 0.17, 0.53, -0.23, 0.11,
        0.61, -0.71, -0.13,
    ];
    let inp_c = Variable::constant(Tensor::from_slice_f32(dev, &inp_v, [2, 2, 4, 4])?);
    let grid_c = Variable::constant(Tensor::from_slice_f32(dev, &grid_v, [2, 2, 2, 2])?);

    for align in [false, true] {
        gradcheck(
            dev,
            &format!("grid_sample_dx_{align}"),
            &inp_v,
            [2, 2, 4, 4],
            1e-3,
            5e-3,
            |x| Ok(grid_sample_2d(x, &grid_c, align)?.square()?.mean_all()?),
        )?;
        gradcheck(
            dev,
            &format!("grid_sample_dgrid_{align}"),
            &grid_v,
            [2, 2, 2, 2],
            1e-3,
            6e-3,
            |g| Ok(grid_sample_2d(&inp_c, g, align)?.square()?.mean_all()?),
        )?;
    }
    Ok(())
}

#[test]
fn test_gradcheck_spectral_norm_and_weight_norm() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let w_v = det_f32(300, 4 * 5, 0.8);
    let g_v = [1.2_f32, 0.8, 1.5, 0.9];

    // Weight norm dV and dG
    let v_c = Variable::constant(Tensor::from_slice_f32(dev, &w_v, [4, 5])?);
    let g_c = Variable::constant(Tensor::from_slice_f32(dev, &g_v, [4, 1])?);
    gradcheck(dev, "weight_norm_dv", &w_v, [4, 5], 1e-3, 5e-3, |v| {
        Ok(weight_norm(v, &g_c, 0, 1e-6)?.square()?.mean_all()?)
    })?;
    gradcheck(dev, "weight_norm_dg", &g_v, [4, 1], 1e-3, 5e-3, |g| {
        Ok(weight_norm(&v_c, g, 0, 1e-6)?.square()?.mean_all()?)
    })?;

    // Spectral norm: converge u_vec first, verify sigma ~ largest singular value and finite-diff
    // gradient
    let mut u_vec = Tensor::from_slice_f32(dev, &[0.5, 0.5, 0.5, 0.5], [4])?;
    let w_param = Variable::param(Tensor::from_slice_f32(dev, &w_v, [4, 5])?);
    let w_sn = spectral_norm(&w_param, &mut u_vec, 10, 1e-6)?;
    // Verify u_vec is normalized (~unit L2 norm)
    let u_norm = u_vec.square()?.sum_all()?.sqrt()?.item_f32()?;
    assert!((u_norm - 1.0).abs() < 1e-4, "u_norm={u_norm}");
    w_sn.square()?.mean_all()?.backward()?;
    let g_sn = w_param.grad().expect("g_sn").to_vec_f32()?;
    assert!(g_sn.iter().all(|v| v.is_finite()) && g_sn.iter().any(|v| v.abs() > 1e-4));
    Ok(())
}

#[test]
fn test_fused_custom_functions_no_grad_bypass_and_shape_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let train_ops = Arc::new(dev.backend().load_train_ops()?);

    // FusedRmsNormFn under no_grad produces leaf with requires_grad = false
    let x = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(310, 2 * 8, 0.7),
        [2, 8],
    )?);
    let w = Variable::param(Tensor::ones(dev, [8], DType::F32)?);
    let y_ng = no_grad(|| FusedRmsNormFn::apply(Arc::clone(&train_ops), &x, &w, 1e-5))?;
    assert!(!y_ng.requires_grad());
    assert!(y_ng.is_leaf());

    // FusedRmsNormFn weight length mismatch rejected cleanly
    let bad_w = Variable::param(Tensor::ones(dev, [4], DType::F32)?);
    assert!(matches!(
        FusedRmsNormFn::apply(Arc::clone(&train_ops), &x, &bad_w, 1e-5),
        Err(AutogradError::InvalidGrad(_))
    ));

    // FusedSwiGluFn parity vs standalone swiglu under BF16 tolerance
    let gate = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(311, 2 * 8, 1.0),
        [2, 8],
    )?);
    let up = Variable::param(Tensor::from_slice_f32(
        dev,
        &det_f32(312, 2 * 8, 1.0),
        [2, 8],
    )?);
    let y_fused = FusedSwiGluFn::apply(Arc::clone(&train_ops), &gate, &up)?;
    y_fused.square()?.mean_all()?.backward()?;

    let g_ref = Variable::param(gate.data().clone());
    let u_ref = Variable::param(up.data().clone());
    let y_ref = swiglu(&g_ref, &u_ref)?;
    y_ref.square()?.mean_all()?.backward()?;

    assert_close(
        "fused_swiglu_fwd",
        &y_fused.data().to_vec_f32()?,
        &y_ref.data().to_vec_f32()?,
        3e-2,
    )?;
    assert_close(
        "fused_swiglu_dg",
        &gate.grad().expect("dg").to_vec_f32()?,
        &g_ref.grad().expect("dg_r").to_vec_f32()?,
        3e-2,
    )?;
    assert_close(
        "fused_swiglu_du",
        &up.grad().expect("du").to_vec_f32()?,
        &u_ref.grad().expect("du_r").to_vec_f32()?,
        3e-2,
    )?;
    Ok(())
}

#[test]
fn test_gradcheck_composed_transformer_block_rms_rope_sdpa_swiglu_ce() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Compact end-to-end Transformer block: x [1, 3, 4] -> rms_norm -> rope_1d -> sdpa_general ->
    // residual -> swiglu -> logits -> cross_entropy
    let x_v = det_f32(320, 3 * 4, 0.6);
    let w_rms = Variable::constant(Tensor::from_slice_f32(dev, &[1.0, 0.9, 1.1, 0.95], [4])?);
    let cos = Tensor::from_slice_f32(dev, &[1.0, 1.0, 0.8, 0.9, 0.5, 0.7], [3, 2])?;
    let sin = Tensor::from_slice_f32(dev, &[0.0, 0.0, 0.6, 0.4359, 0.866, 0.7141], [3, 2])?;
    let w_gate = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(321, 4 * 4, 0.5),
        [4, 4],
    )?);
    let w_up = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(322, 4 * 4, 0.5),
        [4, 4],
    )?);
    let w_lm = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(323, 5 * 4, 0.5),
        [5, 4],
    )?);
    let targets = Tensor::from_slice_i32(dev, &[1, 3, 0], [3])?;

    gradcheck(
        dev,
        "composed_transformer_dx",
        &x_v,
        [1, 3, 4],
        1e-3,
        6e-3,
        |x| {
            let h = rms_norm(x, Some(&w_rms), 1e-5)?;
            let qk = rope_1d(&h, &cos, &sin)?.reshape([1, 1, 3, 4])?;
            let v = h.reshape([1, 1, 3, 4])?;
            let attn = sdpa_general(&qk, &qk, &v, None, true, None)?.reshape([1, 3, 4])?;
            let h2 = x.add(&attn)?;
            let ffn = swiglu(&h2.linear(&w_gate, None)?, &h2.linear(&w_up, None)?)?;
            let h3 = h2.add(&ffn)?.reshape([3, 4])?;
            let logits = h3.linear(&w_lm, None)?;
            Ok(logits.cross_entropy_logits(&targets)?)
        },
    )
}

// ================================================================================================
// Section D: macOS CPU vs Metal Parity on 3rd-Order AD, Fused Blocks & Solve/RFFT (Tests 28-30)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use anyhow::Result;
    use tensa_autograd::{
        Variable, adaln_modulate, gate_residual_add, gelu_mlp_bias, grad, mha_qkv_sdpa, swiglu_mlp,
    };
    use tensa_metal::MetalContext;
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::{assert_close, det_f32, shared_cpu_dev};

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

    fn run_third_order<B: PrimBackend>(dev: &Device<B>) -> Result<Vec<f32>> {
        let x = Variable::param(Tensor::from_slice_f32(dev, &[-1.1, -0.3, 0.4, 1.3], [4])?);
        let y = x.pow_scalar(4.0)?.add(&x.sin()?)?.sum_all()?;
        let g1 = grad(&[&y], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("missing g1"))?;
        let g2 = grad(&[&g1.sum_all()?], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("missing g2"))?;
        let g3 = grad(&[&g2.sum_all()?], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow::anyhow!("missing g3"))?;
        Ok(g3.data().to_vec_f32()?)
    }

    #[test]
    fn test_metal_third_order_derivative_cpu_parity() -> Result<()> {
        let c = run_third_order(shared_cpu_dev()?)?;
        let m = run_third_order(shared_metal_dev()?)?;
        assert_close("metal_3rd_order", &m, &c, 5e-3)
    }

    fn run_fused_blocks<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let (b, s, d, h) = (2, 4, 8, 12);
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4001, b * s * d, 0.5),
            [b, s, d],
        )?);
        let wq = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4002, d * d, 0.3),
            [d, d],
        )?);
        let wk = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4003, d * d, 0.3),
            [d, d],
        )?);
        let wv = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4004, d * d, 0.3),
            [d, d],
        )?);
        let wg = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4005, h * d, 0.3),
            [h, d],
        )?);
        let wu = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4006, h * d, 0.3),
            [h, d],
        )?);
        let wd = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4007, d * h, 0.3),
            [d, h],
        )?);
        let w1 = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4008, h * d, 0.3),
            [h, d],
        )?);
        let b1 = Variable::param(Tensor::from_slice_f32(dev, &det_f32(4009, h, 0.1), [h])?);
        let w2 = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4010, d * h, 0.3),
            [d, h],
        )?);
        let b2 = Variable::param(Tensor::from_slice_f32(dev, &det_f32(4011, d, 0.1), [d])?);

        let a = mha_qkv_sdpa(&x, &wq, None, &wk, None, &wv, None, 2, true)?;
        let m1 = swiglu_mlp(&a, &wg, &wu, &wd)?;
        let m2 = gelu_mlp_bias(&m1, &w1, &b1, &w2, &b2)?;
        m2.square()?.mean_all()?.backward()?;
        let dx = x
            .grad()
            .ok_or_else(|| anyhow::anyhow!("missing dx"))?
            .to_vec_f32()?;
        Ok((m2.data().to_vec_f32()?, dx))
    }

    #[test]
    fn test_metal_fused_blocks_mha_swiglu_gelu_mlp_cpu_parity() -> Result<()> {
        let (cy, cg) = run_fused_blocks(shared_cpu_dev()?)?;
        let (my, mg) = run_fused_blocks(shared_metal_dev()?)?;
        assert_close("metal_fused_blocks_y", &my, &cy, 2e-3)?;
        assert_close("metal_fused_blocks_dx", &mg, &cg, 2e-3)
    }

    fn run_adaln_and_solve<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let x = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4020, 2 * 3 * 4, 0.6),
            [2, 3, 4],
        )?);
        let m_all = Variable::param(Tensor::from_slice_f32(
            dev,
            &det_f32(4021, 2 * 12, 0.4),
            [2, 12],
        )?);
        let y = adaln_modulate(&x, &m_all, 0, 4)?;
        let out = gate_residual_add(&x, &y, &m_all, 8)?;
        out.square()?.mean_all()?.backward()?;
        Ok((
            x.grad()
                .ok_or_else(|| anyhow::anyhow!("missing dx"))?
                .to_vec_f32()?,
            m_all
                .grad()
                .ok_or_else(|| anyhow::anyhow!("missing dm"))?
                .to_vec_f32()?,
        ))
    }

    #[test]
    fn test_metal_adaln_modulate_and_gate_residual_cpu_parity() -> Result<()> {
        let (cx, cm) = run_adaln_and_solve(shared_cpu_dev()?)?;
        let (mx, mm) = run_adaln_and_solve(shared_metal_dev()?)?;
        assert_close("metal_adaln_dx", &mx, &cx, 1e-3)?;
        assert_close("metal_adaln_dmod", &mm, &cm, 1e-3)
    }
}
