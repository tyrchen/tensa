//! Domain D13 (`clade:VP-50`): Strictly orthogonal end-to-end autograd verification suite.
//!
//! Covers 70 independent tests across CPU and Apple Metal (`#[cfg(target_os = "macos")]`):
//! - Central finite-difference Jacobian checks for every differentiable unary, binary, ternary,
//!   reduction, linear-algebra, view/structural, indexing, normalization, convolution, attention,
//!   RoPE, and loss operator in `tensa-autograd`, plus direct CPU-vs-Metal gradient parity.
//! - Tape & lifecycle invariants: diamond DAG fan-out accumulation, K-way shared leaf reuse,
//!   `detach`, `no_grad`/`enable_grad` nesting, panic-unwind RAII restore, `zero_grad` isolation,
//!   `retain_grad`, `register_hook`, `grad` error contracts, custom `CustomFunction`, activation
//!   checkpointing exact parity, and Philox dropout replay.
//! - Higher-order differentiation (`create_graph = true`): exact 2nd/3rd derivatives, Hessian-
//!   vector products, gradient penalties, 2D Laplacian, Schwarz mixed-partial symmetry, MAML
//!   meta-gradients, and CPU-vs-Metal double-backward parity.
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use tensa_autograd::{
    AutogradError, Conv1dConfig, Conv2dConfig, CustomFunction, FunctionCtx, GradModeGuard,
    Variable, apply_custom, batch_norm, conv_transpose1d, conv_transpose2d, conv1d, conv2d,
    enable_grad, grad, group_norm, is_grad_enabled, layer_norm, no_grad, rms_norm, rope_1d,
    rope_2d, sdpa_general, swiglu,
};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PhiloxState, PrimBackend, Shape, Tensor};

const FD_EPS: f32 = 1e-3;
const FD_EPS_2ND: f32 = 2e-3;

fn cpu_device() -> &'static Device<CpuContext> {
    static DEV: OnceLock<Device<CpuContext>> = OnceLock::new();
    DEV.get_or_init(|| match Device::new(Arc::new(CpuContext::new())) {
        Ok(d) => d,
        Err(e) => panic!("failed to create CPU device: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn shared_metal_ctx() -> &'static Arc<tensa_metal::MetalContext> {
    static CTX: OnceLock<Arc<tensa_metal::MetalContext>> = OnceLock::new();
    CTX.get_or_init(|| match tensa_metal::MetalContext::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(e) => panic!("failed to initialize MetalContext: {e}"),
    })
}

#[cfg(target_os = "macos")]
fn with_metal_device<T>(
    f: impl FnOnce(&Device<tensa_metal::MetalContext>) -> Result<T>,
) -> Result<T> {
    thread_local! {
        static TL_DEV: Device<tensa_metal::MetalContext> = match Device::new(Arc::clone(shared_metal_ctx())) {
            Ok(d) => d,
            Err(e) => panic!("failed to create thread-local Metal device: {e}"),
        };
    }
    TL_DEV.with(f)
}

fn fd_tol() -> ParityTolerance {
    ParityTolerance {
        max_abs_err: 2.5e-2,
        min_cosine_sim: 0.999,
        max_relative_l2: Some(1.5e-2),
    }
}

fn parity_tol() -> ParityTolerance {
    ParityTolerance {
        max_abs_err: 2e-4,
        min_cosine_sim: 0.999_99,
        max_relative_l2: Some(5e-4),
    }
}

fn det_vec(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            lo + u * (hi - lo)
        })
        .collect()
}

fn central_fd_grad<B: PrimBackend>(
    dev: &Device<B>,
    name: &str,
    init: &[f32],
    shape: impl Into<Shape>,
    f: impl Fn(&Variable<B>) -> Result<Variable<B>>,
    tol: ParityTolerance,
) -> Result<Vec<f32>> {
    let shape = shape.into();
    let x = Variable::param(Tensor::from_slice_f32(dev, init, shape.clone())?);
    let loss = f(&x)?;
    loss.backward()?;
    let analytic = x
        .grad()
        .ok_or_else(|| anyhow!("{name}: missing analytic grad"))?
        .to_vec_f32()?;

    let mut numeric = vec![0.0_f32; init.len()];
    for i in 0..init.len() {
        let mut plus = init.to_vec();
        plus[i] += FD_EPS;
        let mut minus = init.to_vec();
        minus[i] -= FD_EPS;
        let lp = no_grad(|| -> Result<f32> {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &plus, shape.clone())?);
            Ok(f(&v)?.data().item_f32()?)
        })?;
        let lm = no_grad(|| -> Result<f32> {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &minus, shape.clone())?);
            Ok(f(&v)?.data().item_f32()?)
        })?;
        numeric[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(name, &analytic, &numeric, tol)?;
    Ok(analytic)
}

macro_rules! run_both_backends {
    ($name:expr, $tol:expr, $fn_ident:ident) => {{
        let cpu_vals = $fn_ident(cpu_device(), concat!($name, ":cpu"))?;
        #[cfg(target_os = "macos")]
        {
            let metal_vals = with_metal_device(|dev| $fn_ident(dev, concat!($name, ":metal")))?;
            assert_parity(
                concat!($name, ":cpu_vs_metal"),
                &metal_vals,
                &cpu_vals,
                $tol,
            )?;
        }
        let _ = cpu_vals;
        Ok::<(), anyhow::Error>(())
    }};
}

// ================================================================================================
// Section A: Elementwise Unary / Binary / Ternary & Reductions (22 tests)
// ================================================================================================

fn check_add_broadcast<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(12, 101, -1.2, 1.2);
    let b = det_vec(4, 102, -0.8, 0.8);
    let c = det_vec(3, 103, -0.7, 0.7);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 104, -1.0, 1.0),
        [3, 4],
    )?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [1, 4])?);
    let c_c = Variable::constant(Tensor::from_slice_f32(dev, &c, [3, 1])?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [3, 4])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:da"),
        &a,
        [3, 4],
        |x| Ok(x.add(&b_c)?.add(&c_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [1, 4],
        |y| Ok(a_c.add(y)?.add(&c_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dc"),
        &c,
        [3, 1],
        |z| Ok(a_c.add(&b_c)?.add(z)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_add_broadcast_cpu_metal() -> Result<()> {
    run_both_backends!("add_broadcast", parity_tol(), check_add_broadcast)
}

fn check_sub_broadcast<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(24, 201, -1.5, 1.5);
    let b = det_vec(3, 202, -1.0, 1.0);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(24, 203, -1.0, 1.0),
        [2, 3, 4],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [2, 3, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [1, 3, 1])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:da"),
        &a,
        [2, 3, 4],
        |x| Ok(x.sub(&b_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [1, 3, 1],
        |y| Ok(a_c.sub(y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_sub_broadcast_cpu_metal() -> Result<()> {
    run_both_backends!("sub_broadcast", parity_tol(), check_sub_broadcast)
}

fn check_mul_broadcast<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(12, 301, -1.2, 1.2);
    let b = det_vec(8, 302, -1.2, 1.2);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(24, 303, -0.9, 0.9),
        [3, 2, 4],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [3, 1, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [1, 2, 4])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:da"),
        &a,
        [3, 1, 4],
        |x| Ok(x.mul(&b_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [1, 2, 4],
        |y| Ok(a_c.mul(y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_mul_broadcast_cpu_metal() -> Result<()> {
    run_both_backends!("mul_broadcast", parity_tol(), check_mul_broadcast)
}

fn check_div_broadcast<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(12, 401, -1.5, 1.5);
    let b = vec![-1.8_f32, 1.4, -2.3, 1.9];
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 403, -0.8, 0.8),
        [3, 4],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [3, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [1, 4])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:da"),
        &a,
        [3, 4],
        |x| Ok(x.div(&b_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [1, 4],
        |y| Ok(a_c.div(y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_div_broadcast_cpu_metal() -> Result<()> {
    run_both_backends!("div_broadcast", parity_tol(), check_div_broadcast)
}

fn check_neg_and_affine<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(10, 501, -2.0, 2.0);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(10, 502, -1.0, 1.0),
        [2, 5],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 5],
        |v| {
            let y = v
                .neg()?
                .affine(1.75, -0.35)?
                .add_scalar(0.5)?
                .sub_scalar(0.2)?
                .mul_scalar(0.6)?
                .div_scalar(1.3)?;
            Ok(y.mul(&w)?.sum_all()?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_neg_and_affine_cpu_metal() -> Result<()> {
    run_both_backends!("neg_affine", parity_tol(), check_neg_and_affine)
}

fn check_exp_and_log<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(12, 601, 0.25, 1.8);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 602, -0.7, 0.7),
        [3, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [3, 4],
        |v| Ok(v.exp()?.add(&v.log()?)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )
}

#[test]
fn test_fd_exp_and_log_cpu_metal() -> Result<()> {
    run_both_backends!("exp_log", parity_tol(), check_exp_and_log)
}

fn check_sqrt_and_rsqrt<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(12, 701, 0.2, 6.0);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 702, -0.9, 0.9),
        [3, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [3, 4],
        |v| Ok(v.sqrt()?.add(&v.rsqrt()?)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )
}

#[test]
fn test_fd_sqrt_and_rsqrt_cpu_metal() -> Result<()> {
    run_both_backends!("sqrt_rsqrt", parity_tol(), check_sqrt_and_rsqrt)
}

fn check_pow_scalar_and_binary<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(8, 801, 0.4, 2.2);
    let b = det_vec(8, 802, -1.2, 2.3);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 803, -0.5, 0.5),
        [2, 4],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [2, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [2, 4])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:scalar_and_base"),
        &a,
        [2, 4],
        |x| {
            let y = x
                .pow_scalar(2.5)?
                .add(&x.pow_scalar(-1.5)?)?
                .add(&x.pow(&b_c)?)?;
            Ok(y.mul(&w)?.sum_all()?)
        },
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:exp"),
        &b,
        [2, 4],
        |y| Ok(a_c.pow(y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_pow_scalar_and_binary_pow_cpu_metal() -> Result<()> {
    run_both_backends!("pow", parity_tol(), check_pow_scalar_and_binary)
}

fn check_sin_and_cos<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(12, 901, -std::f32::consts::PI, std::f32::consts::PI);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 902, -1.0, 1.0),
        [3, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [3, 4],
        |v| {
            Ok(v.sin()?
                .sub(&v.cos()?.mul_scalar(0.7)?)?
                .mul(&w)?
                .sum_all()?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_sin_and_cos_cpu_metal() -> Result<()> {
    run_both_backends!("sin_cos", parity_tol(), check_sin_and_cos)
}

fn check_tanh_and_sigmoid<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(12, 1001, -3.5, 3.5);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 1002, -1.0, 1.0),
        [3, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [3, 4],
        |v| Ok(v.tanh()?.add(&v.sigmoid()?)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )
}

#[test]
fn test_fd_tanh_and_sigmoid_cpu_metal() -> Result<()> {
    run_both_backends!("tanh_sigmoid", parity_tol(), check_tanh_and_sigmoid)
}

fn check_relu_and_leaky_relu<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = vec![-1.7_f32, -0.45, -0.15, 0.2, 0.65, 1.9, -0.8, 1.2];
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 1102, -1.0, 1.0),
        [2, 4],
    )?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:relu"),
        &x,
        [2, 4],
        |v| Ok(v.relu()?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    // Verify negative inputs produce exact 0 gradient under ReLU.
    let xr = Variable::param(Tensor::from_slice_f32(dev, &[-2.0, -0.5, 0.5, 2.0], [4])?);
    xr.relu()?.sum_all()?.backward()?;
    let gr = xr
        .grad()
        .ok_or_else(|| anyhow!("missing relu grad"))?
        .to_vec_f32()?;
    assert_parity(
        &format!("{tag}:relu_exact_mask"),
        &gr,
        &[0.0, 0.0, 1.0, 1.0],
        ParityTolerance::FP32_STRICT,
    )?;

    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:leaky_relu"),
        &x,
        [2, 4],
        |v| Ok(v.leaky_relu(0.15)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_relu_and_leaky_relu_cpu_metal() -> Result<()> {
    run_both_backends!("relu_leaky_relu", parity_tol(), check_relu_and_leaky_relu)
}

fn check_silu_and_gelu<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(12, 1201, -3.0, 3.0);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 1202, -1.0, 1.0),
        [3, 4],
    )?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:silu"),
        &x,
        [3, 4],
        |v| Ok(v.silu()?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:gelu"),
        &x,
        [3, 4],
        |v| Ok(v.gelu()?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_silu_and_gelu_cpu_metal() -> Result<()> {
    run_both_backends!("silu_gelu", parity_tol(), check_silu_and_gelu)
}

fn check_softplus_recip_square<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = vec![0.45_f32, 0.85, 1.3, 2.1, -0.6, -1.2, -2.0, 1.7];
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 1302, -0.8, 0.8),
        [2, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 4],
        |v| {
            Ok(v.softplus()?
                .add(&v.recip()?)?
                .add(&v.square()?.mul_scalar(0.3)?)?
                .mul(&w)?
                .sum_all()?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_softplus_recip_square_cpu_metal() -> Result<()> {
    run_both_backends!(
        "softplus_recip_square",
        parity_tol(),
        check_softplus_recip_square
    )
}

fn check_abs<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = vec![-2.3_f32, -0.7, -0.25, 0.3, 0.9, 2.5];
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.5, -1.2, 0.8, -0.4, 1.1, -0.9],
        [2, 3],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 3],
        |v| Ok(v.abs()?.mul(&w)?.sum_all()?),
        fd_tol(),
    )
}

#[test]
fn test_fd_abs_cpu_metal() -> Result<()> {
    run_both_backends!("abs", parity_tol(), check_abs)
}

fn check_clamp<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Values strictly outside and strictly inside [-0.6, 0.8] (away from kinks).
    let x = vec![-1.5_f32, -0.8, -0.3, 0.25, 0.6, 1.2, 2.0, -0.1];
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 1502, -1.0, 1.0),
        [2, 4],
    )?);
    let g = central_fd_grad(
        dev,
        tag,
        &x,
        [2, 4],
        |v| Ok(v.clamp(-0.6, 0.8)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    // Saturated elements (indices 0, 1, 5, 6) must have exact zero gradient.
    for &idx in &[0_usize, 1, 5, 6] {
        assert!(
            g[idx].abs() < 1e-6,
            "{tag}: expected 0 grad at saturated index {idx}, got {}",
            g[idx]
        );
    }
    Ok(g)
}

#[test]
fn test_fd_clamp_interior_and_saturated_cpu_metal() -> Result<()> {
    run_both_backends!("clamp", parity_tol(), check_clamp)
}

fn check_where_and_masked_fill<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(8, 1601, -1.5, 1.5);
    let b = det_vec(8, 1602, -1.5, 1.5);
    let cond = Tensor::from_slice_f32(dev, &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], [2, 4])?;
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 1603, -1.0, 1.0),
        [2, 4],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [2, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [2, 4])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:where_a"),
        &a,
        [2, 4],
        |x| Ok(x.where_cond(&cond, &b_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:where_b"),
        &b,
        [2, 4],
        |y| Ok(a_c.where_cond(&cond, y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:masked_fill"),
        &a,
        [2, 4],
        |x| Ok(x.masked_fill(&cond, -3.5)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_where_cond_and_masked_fill_cpu_metal() -> Result<()> {
    run_both_backends!(
        "where_masked_fill",
        parity_tol(),
        check_where_and_masked_fill
    )
}

fn check_maximum_minimum_ties<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Strictly distinct pairs for FD check.
    let a = vec![-1.0_f32, 1.2, -0.2, 0.9, 2.0, -0.7];
    let b = vec![0.5_f32, -0.3, -0.9, 1.6, 0.4, 0.8];
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.8, -0.6, 1.1, -0.5, 0.7, 0.9],
        [2, 3],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [2, 3])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [2, 3])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:max_a"),
        &a,
        [2, 3],
        |x| Ok(x.maximum(&b_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:min_b"),
        &b,
        [2, 3],
        |y| Ok(a_c.minimum(y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);

    // Exact 0.5 / 0.5 tie-splitting when a == b.
    let ta = Variable::param(Tensor::from_slice_f32(dev, &[1.5, -2.0], [2])?);
    let tb = Variable::param(Tensor::from_slice_f32(dev, &[1.5, -2.0], [2])?);
    ta.maximum(&tb)?.sum_all()?.backward()?;
    assert_parity(
        &format!("{tag}:max_tie_a"),
        &ta.grad()
            .ok_or_else(|| anyhow!("missing ta"))?
            .to_vec_f32()?,
        &[0.5, 0.5],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{tag}:max_tie_b"),
        &tb.grad()
            .ok_or_else(|| anyhow!("missing tb"))?
            .to_vec_f32()?,
        &[0.5, 0.5],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(all)
}

#[test]
fn test_fd_maximum_and_minimum_with_ties_cpu_metal() -> Result<()> {
    run_both_backends!("max_min_ties", parity_tol(), check_maximum_minimum_ties)
}

fn check_sum_reductions<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(24, 1801, -1.5, 1.5);
    let w1 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 1802, -1.0, 1.0),
        [2, 4],
    )?);
    let w2 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(6, 1803, -1.0, 1.0),
        [2, 3, 1],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 3, 4],
        |v| {
            let s1 = v.sum_dim(1, false)?.mul(&w1)?.sum_all()?;
            let s2 = v.sum_dim(-1, true)?.mul(&w2)?.sum_all()?;
            let s3 = v.sum_all()?.mul_scalar(0.25)?;
            Ok(s1.add(&s2)?.add(&s3)?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_sum_all_and_sum_dim_cpu_metal() -> Result<()> {
    run_both_backends!("sum_reductions", parity_tol(), check_sum_reductions)
}

fn check_mean_reductions<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(24, 1901, -1.5, 1.5);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(6, 1902, -1.0, 1.0),
        [2, 3],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 3, 4],
        |v| {
            let m1 = v.mean_dim(-1, false)?.mul(&w)?.sum_all()?;
            let m2 = v.mean_dim(0, true)?.sum_all()?;
            let m3 = v.mean_all()?.mul_scalar(1.5)?;
            Ok(m1.add(&m2)?.add(&m3)?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_mean_all_and_mean_dim_cpu_metal() -> Result<()> {
    run_both_backends!("mean_reductions", parity_tol(), check_mean_reductions)
}

fn check_max_min_dim<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Distinct values per row for clean FD check.
    let x = vec![
        -1.2_f32, 0.4, 1.8, 0.1, 2.3, -0.5, 0.7, -1.9, -0.3, 0.9, -1.1, 1.5,
    ];
    let w = Variable::constant(Tensor::from_slice_f32(dev, &[0.7, -1.1, 0.9], [3])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:max_dim"),
        &x,
        [3, 4],
        |v| Ok(v.max_dim(-1, false)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:min_dim"),
        &x,
        [3, 4],
        |v| Ok(v.min_dim(-1, true)?.sum_all()?),
        fd_tol(),
    )?);

    // Verify equal-split tie handling: two tied maxima share 0.5 each.
    let xt = Variable::param(Tensor::from_slice_f32(dev, &[2.0, 0.5, 2.0, -1.0], [1, 4])?);
    xt.max_dim(-1, false)?.sum_all()?.backward()?;
    assert_parity(
        &format!("{tag}:max_dim_tie"),
        &xt.grad()
            .ok_or_else(|| anyhow!("missing xt"))?
            .to_vec_f32()?,
        &[0.5, 0.0, 0.5, 0.0],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(all)
}

#[test]
fn test_fd_max_dim_and_min_dim_with_ties_cpu_metal() -> Result<()> {
    run_both_backends!("max_min_dim", parity_tol(), check_max_min_dim)
}

fn check_var_and_std<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(15, 2101, -1.8, 1.8);
    let w = Variable::constant(Tensor::from_slice_f32(dev, &[0.6, -0.9, 1.2], [3])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:var_biased"),
        &x,
        [3, 5],
        |v| Ok(v.var_dim(-1, false, false)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:var_unbiased"),
        &x,
        [3, 5],
        |v| Ok(v.var_dim(-1, true, true)?.sum_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:std_unbiased"),
        &x,
        [3, 5],
        |v| Ok(v.std_dim(-1, true, false)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_var_dim_and_std_dim_biased_unbiased_cpu_metal() -> Result<()> {
    run_both_backends!("var_std_dim", parity_tol(), check_var_and_std)
}

fn check_softmax_lsm_lse_cumsum<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(12, 2201, -1.5, 1.5);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 2202, -0.9, 0.9),
        [3, 4],
    )?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:softmax_dim0"),
        &x,
        [3, 4],
        |v| Ok(v.softmax(0)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:log_softmax_dim1"),
        &x,
        [3, 4],
        |v| Ok(v.log_softmax(-1)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:logsumexp_and_cumsum"),
        &x,
        [3, 4],
        |v| {
            Ok(v.logsumexp(-1, true)?
                .add(&v.cumsum(0)?.mul(&w)?.mul_scalar(0.25)?)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_softmax_log_softmax_logsumexp_cumsum_cpu_metal() -> Result<()> {
    run_both_backends!(
        "softmax_lsm_lse_cumsum",
        parity_tol(),
        check_softmax_lsm_lse_cumsum
    )
}

// ================================================================================================
// Section B: Linear Algebra, Structural Views, Indexing, Norms, Convs, Attention, RoPE, Losses
// (23 tests)
// ================================================================================================

fn check_matmul_variants<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // 1D dot + matvec + all 4 matmul_transposed flags
    let u = det_vec(5, 2301, -1.0, 1.0);
    let v_c = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(5, 2302, -1.0, 1.0),
        [5],
    )?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dot1d"),
        &u,
        [5],
        |x| Ok(x.matmul(&v_c)?),
        fd_tol(),
    )?;

    let a_data = det_vec(12, 2303, -1.0, 1.0);
    let b_data = det_vec(12, 2304, -1.0, 1.0);
    let w_33 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(9, 2305, -0.8, 0.8),
        [3, 3],
    )?);
    let w_44 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(16, 2306, -0.8, 0.8),
        [4, 4],
    )?);
    let b_43 = Variable::constant(Tensor::from_slice_f32(dev, &b_data, [4, 3])?);
    let b_34 = Variable::constant(Tensor::from_slice_f32(dev, &b_data, [3, 4])?);

    // (false, false): [3,4] @ [4,3] -> [3,3]
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:nn"),
        &a_data,
        [3, 4],
        |a| {
            Ok(a.matmul_transposed(&b_43, false, false)?
                .mul(&w_33)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    // (false, true): [3,4] @ [3,4]^T -> [3,3]
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:nt"),
        &a_data,
        [3, 4],
        |a| {
            Ok(a.matmul_transposed(&b_34, false, true)?
                .mul(&w_33)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    // (true, false): [3,4]^T @ [3,4] -> [4,4]
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:tn"),
        &a_data,
        [3, 4],
        |a| {
            Ok(a.matmul_transposed(&b_34, true, false)?
                .mul(&w_44)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    // (true, true): [3,4]^T @ [4,3]^T -> [4,4]
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:tt"),
        &a_data,
        [3, 4],
        |a| {
            Ok(a.matmul_transposed(&b_43, true, true)?
                .mul(&w_44)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_matmul_1d_2d_matvec_and_transposed_cpu_metal() -> Result<()> {
    run_both_backends!("matmul_variants", parity_tol(), check_matmul_variants)
}

fn check_bmm_3d<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(2 * 3 * 4, 2401, -0.9, 0.9);
    let b = det_vec(2 * 4 * 5, 2402, -0.9, 0.9);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 3 * 5, 2403, -0.8, 0.8),
        [2, 3, 5],
    )?);
    let a_c = Variable::constant(Tensor::from_slice_f32(dev, &a, [2, 3, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [2, 4, 5])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:da"),
        &a,
        [2, 3, 4],
        |x| Ok(x.bmm(&b_c)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [2, 4, 5],
        |y| Ok(a_c.bmm(y)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_bmm_3d_both_operands_cpu_metal() -> Result<()> {
    run_both_backends!("bmm_3d", parity_tol(), check_bmm_3d)
}

fn check_linear_2d_3d<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(2 * 3 * 4, 2501, -1.0, 1.0);
    let w = det_vec(5 * 4, 2502, -0.8, 0.8);
    let b = det_vec(5, 2503, -0.5, 0.5);
    let proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 3 * 5, 2504, -0.9, 0.9),
        [2, 3, 5],
    )?);
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [2, 3, 4])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [5, 4])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [5])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dx"),
        &x,
        [2, 3, 4],
        |xv| Ok(xv.linear(&w_c, Some(&b_c))?.mul(&proj)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dw"),
        &w,
        [5, 4],
        |wv| Ok(x_c.linear(wv, Some(&b_c))?.mul(&proj)?.sum_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [5],
        |bv| Ok(x_c.linear(&w_c, Some(bv))?.mul(&proj)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_linear_2d_and_3d_with_bias_cpu_metal() -> Result<()> {
    run_both_backends!("linear_2d_3d", parity_tol(), check_linear_2d_3d)
}

fn check_views_and_permute<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(24, 2601, -1.2, 1.2);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(24, 2602, -0.8, 0.8),
        [6, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 3, 4],
        |v| {
            let y = v
                .permute(&[2, 0, 1])? // [4, 2, 3]
                .contiguous()?
                .flatten(1, 2)? // [4, 6]
                .t()? // [6, 4]
                .contiguous()?
                .view([3, 2, 4])?
                .transpose(0, 1)? // [2, 3, 4]
                .reshape([6, 4])?;
            Ok(y.mul(&w)?.sum_all()?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_transpose_permute_view_reshape_flatten_cpu_metal() -> Result<()> {
    run_both_backends!("views_permute", parity_tol(), check_views_and_permute)
}

fn check_narrow_split_chunk_pad<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(18, 2701, -1.2, 1.2);
    let w_pad = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(5 * 4, 2702, -0.8, 0.8),
        [5, 4],
    )?);
    central_fd_grad(
        dev,
        tag,
        &x,
        [3, 6],
        |v| {
            let n = v.narrow(1, 1, 3)?.mul_scalar(1.3)?; // [3, 3]
            let sp = v.split(2, 1)?; // 3 chunks of [3, 2]
            let ch = v.chunk(2, 1)?; // 2 chunks of [3, 3]
            let padded = sp[0].pad(&[(1, 1), (1, 1)], 0.5)?; // [5, 4]
            Ok(n.square()?
                .sum_all()?
                .add(&ch[1].mul(&n)?.sum_all()?)?
                .add(&padded.mul(&w_pad)?.sum_all()?)?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_narrow_split_chunk_pad_cpu_metal() -> Result<()> {
    run_both_backends!(
        "narrow_split_chunk_pad",
        parity_tol(),
        check_narrow_split_chunk_pad
    )
}

fn check_cat_stack_broadcast<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let a = det_vec(6, 2801, -1.0, 1.0);
    let b = det_vec(6, 2802, -1.0, 1.0);
    let w_cat = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 2803, -0.9, 0.9),
        [2, 6],
    )?);
    let w_stk = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(12, 2804, -0.9, 0.9),
        [2, 2, 3],
    )?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [2, 3])?);
    central_fd_grad(
        dev,
        tag,
        &a,
        [2, 3],
        |av| {
            let catted = Variable::cat(&[av, &b_c], 1)?; // [2, 6]
            let stacked = Variable::stack(&[av, &b_c], 0)?; // [2, 2, 3]
            let bcast = av
                .unsqueeze(0)?
                .broadcast_to(&[3, 2, 3])?
                .sum_dim(0, false)?
                .squeeze(None)?;
            Ok(catted
                .mul(&w_cat)?
                .sum_all()?
                .add(&stacked.mul(&w_stk)?.sum_all()?)?
                .add(&bcast.square()?.sum_all()?.mul_scalar(0.2)?)?)
        },
        fd_tol(),
    )
}

#[test]
fn test_fd_cat_stack_unsqueeze_squeeze_broadcast_to_cpu_metal() -> Result<()> {
    run_both_backends!("cat_stack_bcast", parity_tol(), check_cat_stack_broadcast)
}

fn check_tril_triu_dtype<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(16, 2901, -1.5, 1.5);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(16, 2902, -1.0, 1.0),
        [4, 4],
    )?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:tril_triu"),
        &x,
        [4, 4],
        |v| {
            Ok(v.tril(0)?
                .add(&v.triu(1)?.mul_scalar(0.5)?)?
                .mul(&w)?
                .sum_all()?)
        },
        fd_tol(),
    )?;
    // Differentiable BF16 cast round-trip preserves gradient flow.
    let xv = Variable::param(Tensor::from_slice_f32(dev, &x, [4, 4])?);
    let y = xv
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .mul(&w)?
        .sum_all()?;
    y.backward()?;
    let g_cast = xv
        .grad()
        .ok_or_else(|| anyhow!("missing cast grad"))?
        .to_vec_f32()?;
    assert_parity(
        &format!("{tag}:to_dtype_grad"),
        &g_cast,
        &w.data().to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    all.extend(g_cast);
    Ok(all)
}

#[test]
fn test_fd_tril_triu_and_to_dtype_roundtrip_cpu_metal() -> Result<()> {
    run_both_backends!(
        "tril_triu_dtype",
        ParityTolerance::BF16_TRAIN,
        check_tril_triu_dtype
    )
}

fn check_index_select_duplicates<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let table = det_vec(5 * 4, 3001, -1.2, 1.2);
    // Repeated index 2 three times and index 0 twice; index 3 unused (grad must be 0).
    let ids = Tensor::from_slice_i32(dev, &[2, 0, 2, 4, 0, 2], [6])?;
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(6 * 4, 3002, -0.9, 0.9),
        [6, 4],
    )?);
    let g = central_fd_grad(
        dev,
        tag,
        &table,
        [5, 4],
        |t| Ok(t.index_select(0, &ids)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;
    // Unused row 3 must have exact zero gradient.
    for col in 0..4 {
        assert!(
            g[3 * 4 + col].abs() < 1e-6,
            "{tag}: unused row 3 col {col} had non-zero grad {}",
            g[3 * 4 + col]
        );
    }
    Ok(g)
}

#[test]
fn test_fd_index_select_duplicate_indices_cpu_metal() -> Result<()> {
    run_both_backends!(
        "index_select_dup",
        parity_tol(),
        check_index_select_duplicates
    )
}

fn check_gather_duplicates<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(3 * 4, 3101, -1.2, 1.2);
    let idx1 = Tensor::from_slice_i32(dev, &[1, 1, 3, 0, 2, 2, 3, 0, 3], [3, 3])?;
    let w1 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(9, 3102, -0.9, 0.9),
        [3, 3],
    )?);
    let idx0 = Tensor::from_slice_i32(dev, &[2, 0, 2, 1, 0, 0, 1, 2], [2, 4])?;
    let w0 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 3103, -0.9, 0.9),
        [2, 4],
    )?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dim1"),
        &x,
        [3, 4],
        |v| Ok(v.gather(1, &idx1)?.mul(&w1)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dim0"),
        &x,
        [3, 4],
        |v| Ok(v.gather(0, &idx0)?.mul(&w0)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_gather_duplicate_indices_cpu_metal() -> Result<()> {
    run_both_backends!("gather_dup", parity_tol(), check_gather_duplicates)
}

fn check_rms_norm_dx_dw<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(3 * 7, 3201, -1.5, 1.5);
    let w = det_vec(7, 3202, 0.5, 1.5);
    let proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(3 * 7, 3203, -0.9, 0.9),
        [3, 7],
    )?);
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [3, 7])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [7])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dx"),
        &x,
        [3, 7],
        |xv| Ok(rms_norm(xv, Some(&w_c), 1e-5)?.mul(&proj)?.sum_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dw"),
        &w,
        [7],
        |wv| Ok(rms_norm(&x_c, Some(wv), 1e-5)?.mul(&proj)?.sum_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:weightless"),
        &x,
        [3, 7],
        |xv| Ok(rms_norm(xv, None, 1e-5)?.mul(&proj)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_rms_norm_dx_and_dw_cpu_metal() -> Result<()> {
    run_both_backends!("rms_norm", parity_tol(), check_rms_norm_dx_dw)
}

fn check_layer_norm_dx_dw_db<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(3 * 7, 3301, -1.5, 1.5);
    let w = det_vec(7, 3302, 0.5, 1.5);
    let b = det_vec(7, 3303, -0.5, 0.5);
    let proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(3 * 7, 3304, -0.9, 0.9),
        [3, 7],
    )?);
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [3, 7])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [7])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [7])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dx"),
        &x,
        [3, 7],
        |xv| {
            Ok(layer_norm(xv, Some(&w_c), Some(&b_c), 1e-5)?
                .mul(&proj)?
                .sum_all()?)
        },
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dw"),
        &w,
        [7],
        |wv| {
            Ok(layer_norm(&x_c, Some(wv), Some(&b_c), 1e-5)?
                .mul(&proj)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [7],
        |bv| {
            Ok(layer_norm(&x_c, Some(&w_c), Some(bv), 1e-5)?
                .mul(&proj)?
                .sum_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_layer_norm_dx_dw_db_cpu_metal() -> Result<()> {
    run_both_backends!("layer_norm", parity_tol(), check_layer_norm_dx_dw_db)
}

fn check_group_norm_dx_dw_db<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(2 * 6 * 3 * 3, 3401, -1.4, 1.4);
    let w = det_vec(6, 3402, 0.6, 1.4);
    let b = det_vec(6, 3403, -0.4, 0.4);
    let proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 6 * 3 * 3, 3404, -0.7, 0.7),
        [2, 6, 3, 3],
    )?);
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [2, 6, 3, 3])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [6])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [6])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:g3_dx"),
        &x,
        [2, 6, 3, 3],
        |xv| {
            Ok(group_norm(xv, 3, Some(&w_c), Some(&b_c), 1e-5)?
                .mul(&proj)?
                .mean_all()?)
        },
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:g3_dw"),
        &w,
        [6],
        |wv| {
            Ok(group_norm(&x_c, 3, Some(wv), Some(&b_c), 1e-5)?
                .mul(&proj)?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:g3_db"),
        &b,
        [6],
        |bv| {
            Ok(group_norm(&x_c, 3, Some(&w_c), Some(bv), 1e-5)?
                .mul(&proj)?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_group_norm_dx_dw_db_cpu_metal() -> Result<()> {
    run_both_backends!("group_norm", parity_tol(), check_group_norm_dx_dw_db)
}

fn check_batch_norm_train_eval<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(2 * 3 * 2 * 2, 3501, -1.5, 1.5);
    let w = det_vec(3, 3502, 0.6, 1.4);
    let b = det_vec(3, 3503, -0.3, 0.3);
    let proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 3 * 2 * 2, 3504, -0.8, 0.8),
        [2, 3, 2, 2],
    )?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [3])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [3])?);

    // Training mode updates running stats & matches FD.
    let mut rm = Tensor::zeros(dev, [3], DType::F32)?;
    let mut rv = Tensor::ones(dev, [3], DType::F32)?;
    let _ = batch_norm(
        &Variable::constant(Tensor::from_slice_f32(dev, &x, [2, 3, 2, 2])?),
        &mut rm,
        &mut rv,
        Some(&w_c),
        Some(&b_c),
        true,
        0.2,
        1e-5,
    )?;
    let rm_after = rm.to_vec_f32()?;
    assert!(
        rm_after.iter().any(|v| v.abs() > 1e-4),
        "{tag}: running_mean did not update in training mode"
    );

    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:train_dx"),
        &x,
        [2, 3, 2, 2],
        |xv| {
            let mut m = Tensor::zeros(dev, [3], DType::F32)?;
            let mut v = Tensor::ones(dev, [3], DType::F32)?;
            Ok(
                batch_norm(xv, &mut m, &mut v, Some(&w_c), Some(&b_c), true, 0.1, 1e-5)?
                    .mul(&proj)?
                    .mean_all()?,
            )
        },
        fd_tol(),
    )?;

    // Eval mode freezes running stats and matches FD.
    let rm_saved = rm.to_vec_f32()?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:eval_dx"),
        &x,
        [2, 3, 2, 2],
        |xv| {
            let mut m = rm.clone();
            let mut v = rv.clone();
            Ok(
                batch_norm(xv, &mut m, &mut v, Some(&w_c), Some(&b_c), false, 0.1, 1e-5)?
                    .mul(&proj)?
                    .mean_all()?,
            )
        },
        fd_tol(),
    )?);
    assert_parity(
        &format!("{tag}:eval_frozen_rm"),
        &rm.to_vec_f32()?,
        &rm_saved,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(all)
}

#[test]
fn test_fd_batch_norm_train_and_eval_cpu_metal() -> Result<()> {
    run_both_backends!("batch_norm", parity_tol(), check_batch_norm_train_eval)
}

fn check_conv1d_std_and_grouped<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Fast path (groups=1)
    let x = det_vec(2 * 4 * 7, 3601, -1.0, 1.0);
    let w1 = det_vec(3 * 4 * 3, 3602, -0.5, 0.5);
    let b1 = det_vec(3, 3603, -0.3, 0.3);
    let cfg1 = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [2, 4, 7])?);
    let w1_c = Variable::constant(Tensor::from_slice_f32(dev, &w1, [3, 4, 3])?);
    let b1_c = Variable::constant(Tensor::from_slice_f32(dev, &b1, [3])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:g1_dx"),
        &x,
        [2, 4, 7],
        |xv| Ok(conv1d(xv, &w1_c, Some(&b1_c), cfg1)?.square()?.mean_all()?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:g1_dw"),
        &w1,
        [3, 4, 3],
        |wv| Ok(conv1d(&x_c, wv, Some(&b1_c), cfg1)?.square()?.mean_all()?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:g1_db"),
        &b1,
        [3],
        |bv| Ok(conv1d(&x_c, &w1_c, Some(bv), cfg1)?.square()?.mean_all()?),
        fd_tol(),
    )?);

    // Grouped + dilated fallback path (groups=2, dilation=2)
    let w2 = det_vec(4 * 2 * 3, 3604, -0.5, 0.5);
    let cfg2 = Conv1dConfig {
        stride: 1,
        padding: 2,
        dilation: 2,
        groups: 2,
    };
    let w2_c = Variable::constant(Tensor::from_slice_f32(dev, &w2, [4, 2, 3])?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:g2_dx"),
        &x,
        [2, 4, 7],
        |xv| Ok(conv1d(xv, &w2_c, None, cfg2)?.square()?.mean_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_conv1d_standard_and_grouped_dx_dw_db_cpu_metal() -> Result<()> {
    run_both_backends!("conv1d", parity_tol(), check_conv1d_std_and_grouped)
}

fn check_conv2d_paths<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // 1. PatchEmbed fast path (stride == kernel, pad == 0, groups == 1)
    let xp = det_vec(2 * 4 * 4, 3701, -1.0, 1.0);
    let wp = det_vec(3 * 2 * 2 * 2, 3702, -0.5, 0.5);
    let bp = det_vec(3, 3703, -0.2, 0.2);
    let cfg_patch = Conv2dConfig {
        stride: (2, 2),
        padding: (0, 0),
        dilation: (1, 1),
        groups: 1,
    };
    let wp_c = Variable::constant(Tensor::from_slice_f32(dev, &wp, [3, 2, 2, 2])?);
    let bp_c = Variable::constant(Tensor::from_slice_f32(dev, &bp, [3])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:patch_dx"),
        &xp,
        [1, 2, 4, 4],
        |xv| {
            Ok(conv2d(xv, &wp_c, Some(&bp_c), cfg_patch)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?;

    // 2. Standard im2col_2d fast path with asymmetric stride/pad/dilation
    let x = det_vec(2 * 5 * 5, 3704, -1.0, 1.0);
    let w = det_vec(3 * 2 * 2 * 3, 3705, -0.5, 0.5);
    let cfg_std = Conv2dConfig {
        stride: (2, 1),
        padding: (1, 1),
        dilation: (2, 1),
        groups: 1,
    };
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [1, 2, 5, 5])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [3, 2, 2, 3])?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:std_dx"),
        &x,
        [1, 2, 5, 5],
        |xv| {
            Ok(conv2d(xv, &w_c, Some(&bp_c), cfg_std)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:std_dw"),
        &w,
        [3, 2, 2, 3],
        |wv| {
            Ok(conv2d(&x_c, wv, Some(&bp_c), cfg_std)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_conv2d_patch_embed_and_dilated_dx_dw_db_cpu_metal() -> Result<()> {
    run_both_backends!("conv2d_paths", parity_tol(), check_conv2d_paths)
}

fn check_conv_transpose1d<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(2 * 3 * 4, 3801, -1.0, 1.0);
    let w = det_vec(3 * 2 * 3, 3802, -0.5, 0.5);
    let b = det_vec(2, 3803, -0.3, 0.3);
    let cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [2, 3, 4])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [3, 2, 3])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [2])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dx"),
        &x,
        [2, 3, 4],
        |xv| {
            Ok(conv_transpose1d(xv, &w_c, Some(&b_c), cfg, 1)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dw"),
        &w,
        [3, 2, 3],
        |wv| {
            Ok(conv_transpose1d(&x_c, wv, Some(&b_c), cfg, 1)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [2],
        |bv| {
            Ok(conv_transpose1d(&x_c, &w_c, Some(bv), cfg, 1)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_conv_transpose1d_dx_dw_db_cpu_metal() -> Result<()> {
    run_both_backends!("conv_transpose1d", parity_tol(), check_conv_transpose1d)
}

fn check_conv_transpose2d<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(2 * 3 * 3, 3901, -1.0, 1.0);
    let w = det_vec(2 * 3 * 3 * 2, 3902, -0.5, 0.5);
    let b = det_vec(3, 3903, -0.3, 0.3);
    let cfg = Conv2dConfig {
        stride: (2, 2),
        padding: (1, 0),
        dilation: (1, 1),
        groups: 1,
    };
    let x_c = Variable::constant(Tensor::from_slice_f32(dev, &x, [1, 2, 3, 3])?);
    let w_c = Variable::constant(Tensor::from_slice_f32(dev, &w, [2, 3, 3, 2])?);
    let b_c = Variable::constant(Tensor::from_slice_f32(dev, &b, [3])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:dx"),
        &x,
        [1, 2, 3, 3],
        |xv| {
            Ok(conv_transpose2d(xv, &w_c, Some(&b_c), cfg, (1, 0))?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:dw"),
        &w,
        [2, 3, 3, 2],
        |wv| {
            Ok(conv_transpose2d(&x_c, wv, Some(&b_c), cfg, (1, 0))?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:db"),
        &b,
        [3],
        |bv| {
            Ok(conv_transpose2d(&x_c, &w_c, Some(bv), cfg, (1, 0))?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_conv_transpose2d_dx_dw_db_cpu_metal() -> Result<()> {
    run_both_backends!("conv_transpose2d", parity_tol(), check_conv_transpose2d)
}

fn check_sdpa_causal_noncausal<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // MHA (h_q == h_kv = 2) causal + non-causal, and GQA (h_q = 4, h_kv = 2) causal.
    let q = det_vec(2 * 5 * 4, 4001, -0.8, 0.8);
    let k = det_vec(2 * 5 * 4, 4002, -0.8, 0.8);
    let v = det_vec(2 * 5 * 4, 4003, -0.8, 0.8);
    let qc = Variable::constant(Tensor::from_slice_f32(dev, &q, [1, 2, 5, 4])?);
    let kc = Variable::constant(Tensor::from_slice_f32(dev, &k, [1, 2, 5, 4])?);
    let vc = Variable::constant(Tensor::from_slice_f32(dev, &v, [1, 2, 5, 4])?);
    let mut all = Vec::new();
    for is_causal in [false, true] {
        all.extend(central_fd_grad(
            dev,
            &format!("{tag}:dq_c{is_causal}"),
            &q,
            [1, 2, 5, 4],
            |qv| {
                Ok(sdpa_general(qv, &kc, &vc, None, is_causal, None)?
                    .square()?
                    .mean_all()?)
            },
            fd_tol(),
        )?);
        all.extend(central_fd_grad(
            dev,
            &format!("{tag}:dk_c{is_causal}"),
            &k,
            [1, 2, 5, 4],
            |kv| {
                Ok(sdpa_general(&qc, kv, &vc, None, is_causal, None)?
                    .square()?
                    .mean_all()?)
            },
            fd_tol(),
        )?);
        all.extend(central_fd_grad(
            dev,
            &format!("{tag}:dv_c{is_causal}"),
            &v,
            [1, 2, 5, 4],
            |vv| {
                Ok(sdpa_general(&qc, &kc, vv, None, is_causal, None)?
                    .square()?
                    .mean_all()?)
            },
            fd_tol(),
        )?);
    }

    // GQA (h_q = 4, h_kv = 2) exercises FA2 fast path
    let qg = det_vec(4 * 5 * 4, 4004, -0.7, 0.7);
    let qg_c = Variable::constant(Tensor::from_slice_f32(dev, &qg, [1, 4, 5, 4])?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:gqa_dk"),
        &k,
        [1, 2, 5, 4],
        |kv| {
            Ok(sdpa_general(&qg_c, kv, &vc, None, true, None)?
                .square()?
                .mean_all()?)
        },
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_sdpa_general_causal_and_noncausal_dq_dk_dv_cpu_metal() -> Result<()> {
    run_both_backends!("sdpa_general", parity_tol(), check_sdpa_causal_noncausal)
}

fn check_rope_1d_2d_orthogonality<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let seq = 5_usize;
    let d = 8_usize;
    let mut cos_v = Vec::with_capacity(seq * (d / 2));
    let mut sin_v = Vec::with_capacity(seq * (d / 2));
    for p in 0..seq {
        for i in 0..(d / 2) {
            let theta = (p as f32) * 10_000.0_f32.powf(-2.0 * (i as f32) / (d as f32));
            cos_v.push(theta.cos());
            sin_v.push(theta.sin());
        }
    }
    let cos1 = Tensor::from_slice_f32(dev, &cos_v, [seq, d / 2])?;
    let sin1 = Tensor::from_slice_f32(dev, &sin_v, [seq, d / 2])?;
    let x = det_vec(2 * seq * d, 4101, -1.2, 1.2);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * seq * d, 4102, -0.9, 0.9),
        [2, seq, d],
    )?);

    // Norm preservation invariant: ||RoPE(x)||^2 == ||x||^2
    let xv = Variable::constant(Tensor::from_slice_f32(dev, &x, [2, seq, d])?);
    let rx = rope_1d(&xv, &cos1, &sin1)?;
    let n_in = xv.data().square()?.sum_all()?.item_f32()?;
    let n_out = rx.data().square()?.sum_all()?.item_f32()?;
    assert!(
        (n_in - n_out).abs() < 1e-4,
        "{tag}: RoPE did not preserve L2 norm: in={n_in} out={n_out}"
    );

    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:rope1d"),
        &x,
        [2, seq, d],
        |v| Ok(rope_1d(v, &cos1, &sin1)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;

    let cos2 = Tensor::from_slice_f32(dev, &cos_v[..seq * 2], [seq, 2])?;
    let sin2 = Tensor::from_slice_f32(dev, &sin_v[..seq * 2], [seq, 2])?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:rope2d"),
        &x,
        [2, seq, d],
        |v| Ok(rope_2d(v, &cos2, &sin2, &cos2, &sin2)?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_rope_1d_and_2d_exact_orthogonality_cpu_metal() -> Result<()> {
    run_both_backends!("rope_1d_2d", parity_tol(), check_rope_1d_2d_orthogonality)
}

fn check_mse_and_l1_losses<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Choose pred != target everywhere so L1 is smooth around every coordinate.
    let pred = vec![-1.2_f32, 0.9, -0.3, 1.5, 0.2, -0.8, 1.1, -1.6];
    let target = vec![-0.4_f32, -0.2, 0.6, 0.7, -0.5, 0.3, 0.1, -0.7];
    let tgt_c = Variable::constant(Tensor::from_slice_f32(dev, &target, [2, 4])?);
    let pred_c = Variable::constant(Tensor::from_slice_f32(dev, &pred, [2, 4])?);
    let mut all = central_fd_grad(
        dev,
        &format!("{tag}:mse_pred"),
        &pred,
        [2, 4],
        |p| Ok(p.mse_loss(&tgt_c)?),
        fd_tol(),
    )?;
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:mse_tgt"),
        &target,
        [2, 4],
        |t| Ok(pred_c.mse_loss(t)?),
        fd_tol(),
    )?);
    all.extend(central_fd_grad(
        dev,
        &format!("{tag}:l1_pred"),
        &pred,
        [2, 4],
        |p| Ok(p.l1_loss(&tgt_c)?),
        fd_tol(),
    )?);
    Ok(all)
}

#[test]
fn test_fd_mse_and_l1_losses_cpu_metal() -> Result<()> {
    run_both_backends!("mse_l1", parity_tol(), check_mse_and_l1_losses)
}

fn check_huber_loss<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Mix quadratic regime (|d| < 1.0) and linear regime (|d| > 1.0), away from |d| == 1.0.
    let pred = vec![0.3_f32, -0.4, 2.5, -2.2, 0.15, 1.8, -1.7, 0.6];
    let target = vec![0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let tgt_c = Variable::constant(Tensor::from_slice_f32(dev, &target, [2, 4])?);
    central_fd_grad(
        dev,
        tag,
        &pred,
        [2, 4],
        |p| Ok(p.huber_loss(&tgt_c, 1.0)?),
        fd_tol(),
    )
}

#[test]
fn test_fd_huber_loss_quad_and_linear_regimes_cpu_metal() -> Result<()> {
    run_both_backends!("huber_loss", parity_tol(), check_huber_loss)
}

fn check_cross_entropy_and_shift<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let logits = det_vec(4 * 5, 4401, -2.0, 2.0);
    let targets = Tensor::from_slice_i32(dev, &[2, 0, 4, 1], [4])?;
    let g_base = central_fd_grad(
        dev,
        &format!("{tag}:fd"),
        &logits,
        [4, 5],
        |l| Ok(l.cross_entropy_logits(&targets)?),
        fd_tol(),
    )?;

    // Shift invariance: CE(logits + 50.0) == CE(logits) and identical gradients.
    let shifted: Vec<f32> = logits.iter().map(|&v| v + 50.0).collect();
    let v_base = Variable::param(Tensor::from_slice_f32(dev, &logits, [4, 5])?);
    let v_shift = Variable::param(Tensor::from_slice_f32(dev, &shifted, [4, 5])?);
    let l_base = v_base.cross_entropy_logits(&targets)?;
    let l_shift = v_shift.cross_entropy_logits(&targets)?;
    l_base.backward()?;
    l_shift.backward()?;
    assert!(
        (l_base.data().item_f32()? - l_shift.data().item_f32()?).abs() < 1e-4,
        "{tag}: CE not shift-invariant"
    );
    assert_parity(
        &format!("{tag}:shift_grad"),
        &v_shift
            .grad()
            .ok_or_else(|| anyhow!("missing shift grad"))?
            .to_vec_f32()?,
        &g_base,
        ParityTolerance {
            max_abs_err: 2e-4,
            min_cosine_sim: 0.999_99,
            max_relative_l2: Some(5e-4),
        },
    )?;
    Ok(g_base)
}

#[test]
fn test_fd_cross_entropy_logits_and_shift_invariance_cpu_metal() -> Result<()> {
    run_both_backends!("cross_entropy", parity_tol(), check_cross_entropy_and_shift)
}

fn check_kl_divergence<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let p_logits = det_vec(3 * 5, 4501, -1.5, 1.5);
    let q_logits = det_vec(3 * 5, 4502, -1.5, 1.5);
    let p_probs = Variable::constant(Tensor::from_slice_f32(dev, &p_logits, [3, 5])?.softmax(-1)?);
    let log_p =
        Variable::constant(Tensor::from_slice_f32(dev, &p_logits, [3, 5])?.log_softmax(-1)?);

    let kl_loss = |q: &Variable<B>| -> Result<Variable<B>> {
        let log_q = q.log_softmax(-1)?;
        Ok(p_probs
            .mul(&log_p.sub(&log_q)?)?
            .sum_dim(-1, false)?
            .mean_all()?)
    };

    let g = central_fd_grad(
        dev,
        &format!("{tag}:fd"),
        &q_logits,
        [3, 5],
        kl_loss,
        fd_tol(),
    )?;

    // Identity invariant: KL(P || P) == 0 and dKL/dq|_{q=p} == 0.
    let qp = Variable::param(Tensor::from_slice_f32(dev, &p_logits, [3, 5])?);
    let zero_kl = kl_loss(&qp)?;
    assert!(
        zero_kl.data().item_f32()?.abs() < 1e-5,
        "{tag}: KL(P || P) != 0"
    );
    zero_kl.backward()?;
    let g_zero = qp
        .grad()
        .ok_or_else(|| anyhow!("missing qp grad"))?
        .to_vec_f32()?;
    let max_zero_grad = g_zero.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    assert!(
        max_zero_grad < 1e-5,
        "{tag}: expected 0 grad at Q == P, got max_abs={max_zero_grad}"
    );
    Ok(g)
}

#[test]
fn test_fd_kl_divergence_loss_cpu_metal() -> Result<()> {
    run_both_backends!("kl_divergence", parity_tol(), check_kl_divergence)
}

// ================================================================================================
// Section C: Tape, Graph Topology, Lifecycle, Hooks, CustomFunction & Activation Checkpointing
// (13 tests)
// ================================================================================================

fn check_diamond_dag<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(6, 4601, 0.3, 1.5);
    central_fd_grad(
        dev,
        tag,
        &x,
        [2, 3],
        |v| {
            let a = v.sin()?.mul_scalar(1.3)?;
            let b = v.square()?.add_scalar(0.2)?;
            let c = v.exp()?.mul_scalar(0.4)?;
            let m1 = a.mul(&b)?;
            let m2 = b.add(&c)?;
            let out = m1.add(&m2)?.sub(&a.mul(&c)?)?;
            Ok(out.sum_all()?)
        },
        fd_tol(),
    )
}

#[test]
fn test_tape_diamond_dag_fanout_accumulation_cpu_metal() -> Result<()> {
    run_both_backends!("diamond_dag", parity_tol(), check_diamond_dag)
}

fn check_shared_leaf_k_times<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // Reuse leaf x K = 7 times: f(x) = sum_{k=1..=7} c_k * x^k
    let x = vec![-0.7_f32, -0.2, 0.4, 0.85];
    let coeffs = [0.5_f32, -0.4, 0.3, -0.2, 0.15, -0.1, 0.08];
    let g = central_fd_grad(
        dev,
        tag,
        &x,
        [4],
        |v| {
            let mut pow = v.clone();
            let mut acc = pow.mul_scalar(coeffs[0])?;
            for &c in &coeffs[1..] {
                pow = pow.mul(v)?;
                acc = acc.add(&pow.mul_scalar(c)?)?;
            }
            Ok(acc.sum_all()?)
        },
        fd_tol(),
    )?;
    // Verify analytical derivative sum_{k=1..=7} k * c_k * x^(k-1)
    let exact: Vec<f32> = x
        .iter()
        .map(|&xi| {
            coeffs
                .iter()
                .enumerate()
                .map(|(idx, &c)| {
                    let k = (idx + 1) as f32;
                    k * c * xi.powi(idx as i32)
                })
                .sum()
        })
        .collect();
    assert_parity(&format!("{tag}:exact"), &g, &exact, parity_tol())?;
    Ok(g)
}

#[test]
fn test_tape_shared_leaf_used_k_times_cpu_metal() -> Result<()> {
    run_both_backends!("shared_leaf_k7", parity_tol(), check_shared_leaf_k_times)
}

fn check_detach_stops_flow<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // y = (x * 3) + (x.detach() * 10) => dy/dx must be 3 (not 13).
    // Also y2 = (x.square()).detach() * x => dy2/dx = x^2 (not 3*x^2).
    let xv = vec![1.5_f32, -2.0, 0.5, 3.0];
    let x = Variable::param(Tensor::from_slice_f32(dev, &xv, [4])?);
    let detached = x.detach();
    assert!(!detached.requires_grad());
    assert!(detached.is_leaf());
    assert_eq!(detached.grad_fn_name(), None);

    let y = x.mul_scalar(3.0)?.add(&detached.mul_scalar(10.0)?)?;
    y.sum_all()?.backward()?;
    let g1 = x
        .grad()
        .ok_or_else(|| anyhow!("missing g1"))?
        .to_vec_f32()?;
    assert_parity(
        &format!("{tag}:linear"),
        &g1,
        &[3.0; 4],
        ParityTolerance::FP32_STRICT,
    )?;

    x.zero_grad();
    let sq_det = x.square()?.detach();
    let y2 = sq_det.mul(&x)?.sum_all()?;
    y2.backward()?;
    let g2 = x
        .grad()
        .ok_or_else(|| anyhow!("missing g2"))?
        .to_vec_f32()?;
    let expected: Vec<f32> = xv.iter().map(|&v| v * v).collect();
    assert_parity(
        &format!("{tag}:diamond_detach"),
        &g2,
        &expected,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(g2)
}

#[test]
fn test_tape_detach_stops_gradient_flow_cpu_metal() -> Result<()> {
    run_both_backends!("detach_stop", parity_tol(), check_detach_stops_flow)
}

#[test]
fn test_tape_no_grad_skips_recording_and_nested_enable_grad() -> Result<()> {
    let dev = cpu_device();
    assert!(is_grad_enabled());
    let x = Variable::param(Tensor::from_slice_f32(dev, &[2.0, -3.0], [2])?);

    let (y_ng, y_re) = no_grad(|| -> Result<(Variable<CpuContext>, Variable<CpuContext>)> {
        assert!(!is_grad_enabled());
        let a = x.square()?;
        assert!(!a.requires_grad());
        assert_eq!(a.grad_fn_name(), None);

        let b = enable_grad(|| -> Result<Variable<CpuContext>> {
            assert!(is_grad_enabled());
            let inner = x.mul_scalar(5.0)?;
            assert!(inner.requires_grad());
            assert_eq!(inner.grad_fn_name(), Some("affine"));
            Ok(inner)
        })?;
        assert!(!is_grad_enabled());
        Ok((a, b))
    })?;

    assert!(is_grad_enabled());
    assert!(!y_ng.requires_grad());
    assert!(y_re.requires_grad());
    y_re.sum_all()?.backward()?;
    assert_parity(
        "nested_enable_grad",
        &x.grad()
            .ok_or_else(|| anyhow!("missing grad"))?
            .to_vec_f32()?,
        &[5.0, 5.0],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_tape_grad_mode_guard_restores_on_panic_unwind() -> Result<()> {
    assert!(is_grad_enabled());
    let res = std::panic::catch_unwind(|| {
        let _g = GradModeGuard::no_grad();
        assert!(!is_grad_enabled());
        panic!("intentional unwind inside no_grad guard");
    });
    assert!(res.is_err());
    assert!(
        is_grad_enabled(),
        "GradModeGuard must restore grad_enabled across panic unwind"
    );
    Ok(())
}

#[test]
fn test_tape_zero_grad_and_multi_backward_no_cross_contamination() -> Result<()> {
    let dev = cpu_device();
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [3])?);

    // Run 1: d(x^2)/dx = 2x = [2, 4, 6]
    x.square()?.sum_all()?.backward()?;
    assert_parity(
        "run1",
        &x.grad()
            .ok_or_else(|| anyhow!("missing r1"))?
            .to_vec_f32()?,
        &[2.0, 4.0, 6.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // Run 2 without zero_grad: accumulates +[3, 3, 3] => [5, 7, 9]
    x.mul_scalar(3.0)?.sum_all()?.backward()?;
    assert_parity(
        "run2_accum",
        &x.grad()
            .ok_or_else(|| anyhow!("missing r2"))?
            .to_vec_f32()?,
        &[5.0, 7.0, 9.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // zero_grad clears completely
    x.zero_grad();
    assert!(x.grad().is_none());

    // Run 3 after zero_grad: independent d(4x)/dx = [4, 4, 4]
    x.mul_scalar(4.0)?.sum_all()?.backward()?;
    assert_parity(
        "run3_clean",
        &x.grad()
            .ok_or_else(|| anyhow!("missing r3"))?
            .to_vec_f32()?,
        &[4.0, 4.0, 4.0],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_tape_retain_grad_intermediate_and_non_retained_none() -> Result<()> {
    let dev = cpu_device();
    let x = Variable::param(Tensor::from_slice_f32(dev, &[2.0, -1.0], [2])?);
    let mid_keep = x.mul_scalar(3.0)?;
    let mid_drop = mid_keep.add_scalar(1.0)?;
    mid_keep.retain_grad();
    let loss = mid_drop.square()?.sum_all()?;
    loss.backward()?;

    assert!(mid_drop.grad().is_none());
    // mid_keep = [6, -3], mid_drop = [7, -2], dL/d(mid_keep) = 2 * [7, -2] = [14, -4]
    assert_parity(
        "retain_grad",
        &mid_keep
            .grad()
            .ok_or_else(|| anyhow!("missing retained"))?
            .to_vec_f32()?,
        &[14.0, -4.0],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "leaf_grad",
        &x.grad()
            .ok_or_else(|| anyhow!("missing leaf"))?
            .to_vec_f32()?,
        &[42.0, -12.0],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_tape_grad_hook_transforms_and_propagates_upstream() -> Result<()> {
    let dev = cpu_device();
    let x = Variable::param(Tensor::from_slice_f32(dev, &[2.0, 5.0], [2])?);
    let h = x.mul_scalar(2.0)?;
    h.retain_grad();
    // Clamp upstream gradient to [-3.0, 3.0]
    h.register_hook(Arc::new(|g| Ok(g.clamp(-3.0, 3.0)?)));
    let y = h.square()?.sum_all()?; // raw d(y)/dh = 2h = [8, 20] -> hooked [3, 3]

    // 1. Check via grad()
    let gx_fn = grad(&[&y], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("missing grad() result"))?;
    assert_parity(
        "hook_via_grad",
        &gx_fn.data().to_vec_f32()?,
        &[6.0, 6.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // 2. Check via backward()
    y.backward()?;
    assert_parity(
        "hook_mid_backward",
        &h.grad()
            .ok_or_else(|| anyhow!("missing h grad"))?
            .to_vec_f32()?,
        &[3.0, 3.0],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "hook_leaf_backward",
        &x.grad()
            .ok_or_else(|| anyhow!("missing x grad"))?
            .to_vec_f32()?,
        &[6.0, 6.0],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_tape_grad_allow_unused_true_vs_false_and_nonscalar_error() -> Result<()> {
    let dev = cpu_device();
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0], [2])?);
    let unused = Variable::param(Tensor::from_slice_f32(dev, &[3.0, 4.0], [2])?);
    let y_vec = x.square()?;
    let y_scalar = y_vec.sum_all()?;

    // Non-scalar without grad_outputs must error.
    assert!(matches!(
        grad(&[&y_vec], &[&x], None, false, false),
        Err(AutogradError::InvalidGrad(_))
    ));
    assert!(matches!(
        y_vec.backward(),
        Err(AutogradError::InvalidGrad(_))
    ));

    // Unused input with allow_unused=false must error.
    assert!(matches!(
        grad(&[&y_scalar], &[&x, &unused], None, false, false),
        Err(AutogradError::InvalidGrad(_))
    ));

    // Unused input with allow_unused=true returns [Some(gx), None].
    let gs = grad(&[&y_scalar], &[&x, &unused], None, false, true)?;
    assert!(gs[0].is_some());
    assert!(gs[1].is_none());
    Ok(())
}

#[test]
fn test_tape_backward_with_explicit_nonscalar_grad_output() -> Result<()> {
    let dev = cpu_device();
    let x = Variable::param(Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [3])?);
    let y = x.pow_scalar(3.0)?; // [1, 8, 27], dy/dx = 3x^2 = [3, 12, 27]
    let v = Tensor::from_slice_f32(dev, &[0.5, -2.0, 1.0], [3])?;
    y.backward_with_grad(v)?;
    assert_parity(
        "vjp_nonscalar",
        &x.grad()
            .ok_or_else(|| anyhow!("missing grad"))?
            .to_vec_f32()?,
        &[1.5, -24.0, 27.0],
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

/// Custom differentiable Mish activation `x * tanh(softplus(x))` implemented via `CustomFunction`.
#[derive(Debug)]
struct CustomMishFn;

impl<B: PrimBackend> CustomFunction<B> for CustomMishFn {
    fn name(&self) -> &'static str {
        "CustomMish"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let x = &inputs[0];
        let sp = x.softplus()?;
        let th = sp.tanh()?;
        let y = x.mul(&th)?;
        ctx.save_for_backward(vec![x.clone(), th]);
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let x = Variable::constant(ctx.saved_tensors()[0].clone());
        let th = Variable::constant(ctx.saved_tensors()[1].clone());
        let sig = x.sigmoid()?;
        let sech2 = th.square()?.affine(-1.0, 1.0)?;
        let deriv = th.add(&x.mul(&sech2)?.mul(&sig)?)?;
        Ok(vec![Some(grad_output.mul(&deriv)?)])
    }
}

fn check_custom_mish<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let x = det_vec(10, 5601, -2.5, 2.5);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(10, 5602, -0.9, 0.9),
        [2, 5],
    )?);
    let g = central_fd_grad(
        dev,
        tag,
        &x,
        [2, 5],
        |v| Ok(apply_custom(CustomMishFn, &[v])?.mul(&w)?.sum_all()?),
        fd_tol(),
    )?;

    // Under no_grad, CustomFunction output must not attach a GradNode.
    let xv = Variable::param(Tensor::from_slice_f32(dev, &x, [2, 5])?);
    let y_ng = no_grad(|| apply_custom(CustomMishFn, &[&xv]))?;
    assert!(!y_ng.requires_grad());
    assert_eq!(y_ng.grad_fn_name(), None);
    Ok(g)
}

#[test]
fn test_custom_function_exact_fd_and_no_grad_bypass() -> Result<()> {
    run_both_backends!("custom_mish", parity_tol(), check_custom_mish)
}

/// Activation-checkpointed 2-layer MLP block via `CustomFunction`: saves only inputs in forward
/// and recomputes intermediate activations during backward!
#[derive(Debug)]
struct CheckpointedMlpFn;

impl<B: PrimBackend> CustomFunction<B> for CheckpointedMlpFn {
    fn name(&self) -> &'static str {
        "CheckpointedMlp"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let (x, w1, w2) = (&inputs[0], &inputs[1], &inputs[2]);
        let h = x.matmul_transposed(w1, false, true)?.silu()?;
        let y = h.matmul_transposed(w2, false, true)?;
        ctx.save_for_backward(vec![x.clone(), w1.clone(), w2.clone()]);
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let x = Variable::param(saved[0].clone());
        let w1 = Variable::param(saved[1].clone());
        let w2 = Variable::param(saved[2].clone());
        // Re-enable grad inside backward to replay the checkpointed subgraph!
        let grads = enable_grad(|| {
            let h = x.linear(&w1, None)?.silu()?;
            let y = h.linear(&w2, None)?;
            grad(
                &[&y],
                &[&x, &w1, &w2],
                Some(&[grad_output.detach()]),
                false,
                false,
            )
        })?;
        Ok(grads)
    }
}

fn check_activation_checkpoint<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let xv = det_vec(4 * 6, 5701, -1.0, 1.0);
    let w1v = det_vec(8 * 6, 5702, -0.5, 0.5);
    let w2v = det_vec(5 * 8, 5703, -0.5, 0.5);
    let dy = Tensor::from_slice_f32(dev, &det_vec(4 * 5, 5704, -0.8, 0.8), [4, 5])?;

    // Uncheckpointed reference
    let xr = Variable::param(Tensor::from_slice_f32(dev, &xv, [4, 6])?);
    let w1r = Variable::param(Tensor::from_slice_f32(dev, &w1v, [8, 6])?);
    let w2r = Variable::param(Tensor::from_slice_f32(dev, &w2v, [5, 8])?);
    let yr = xr.linear(&w1r, None)?.silu()?.linear(&w2r, None)?;
    yr.backward_with_grad(dy.clone())?;

    // Checkpointed via CustomFunction
    let xc = Variable::param(Tensor::from_slice_f32(dev, &xv, [4, 6])?);
    let w1c = Variable::param(Tensor::from_slice_f32(dev, &w1v, [8, 6])?);
    let w2c = Variable::param(Tensor::from_slice_f32(dev, &w2v, [5, 8])?);
    let yc = apply_custom(CheckpointedMlpFn, &[&xc, &w1c, &w2c])?;
    yc.backward_with_grad(dy)?;

    let tol = ParityTolerance::FP32_STRICT;
    assert_parity(
        &format!("{tag}:y"),
        &yc.data().to_vec_f32()?,
        &yr.data().to_vec_f32()?,
        tol,
    )?;
    let dx_c = xc
        .grad()
        .ok_or_else(|| anyhow!("missing dx_c"))?
        .to_vec_f32()?;
    let dw1_c = w1c
        .grad()
        .ok_or_else(|| anyhow!("missing dw1_c"))?
        .to_vec_f32()?;
    let dw2_c = w2c
        .grad()
        .ok_or_else(|| anyhow!("missing dw2_c"))?
        .to_vec_f32()?;
    assert_parity(
        &format!("{tag}:dx"),
        &dx_c,
        &xr.grad()
            .ok_or_else(|| anyhow!("missing dx_r"))?
            .to_vec_f32()?,
        tol,
    )?;
    assert_parity(
        &format!("{tag}:dw1"),
        &dw1_c,
        &w1r.grad()
            .ok_or_else(|| anyhow!("missing dw1_r"))?
            .to_vec_f32()?,
        tol,
    )?;
    assert_parity(
        &format!("{tag}:dw2"),
        &dw2_c,
        &w2r.grad()
            .ok_or_else(|| anyhow!("missing dw2_r"))?
            .to_vec_f32()?,
        tol,
    )?;
    let mut all = dx_c;
    all.extend(dw1_c);
    all.extend(dw2_c);
    Ok(all)
}

#[test]
fn test_activation_checkpoint_custom_fn_exact_parity_cpu_metal() -> Result<()> {
    run_both_backends!(
        "activation_checkpoint",
        parity_tol(),
        check_activation_checkpoint
    )
}

#[test]
fn test_tape_dropout_eval_identity_and_philox_replay_exact() -> Result<()> {
    let dev = cpu_device();
    let xv = det_vec(32, 5801, 0.5, 2.0); // strictly positive so zeroed entries are unambiguous
    let x = Variable::param(Tensor::from_slice_f32(dev, &xv, [4, 8])?);

    // Eval mode is exact identity with gradient 1.0 everywhere.
    let y_eval = x.dropout(0.5, false)?;
    assert_parity(
        "dropout_eval_y",
        &y_eval.data().to_vec_f32()?,
        &xv,
        ParityTolerance::FP32_STRICT,
    )?;
    y_eval.sum_all()?.backward()?;
    assert_parity(
        "dropout_eval_grad",
        &x.grad()
            .ok_or_else(|| anyhow!("missing eval grad"))?
            .to_vec_f32()?,
        &[1.0_f32; 32],
        ParityTolerance::FP32_STRICT,
    )?;

    // Training mode replays exact same mask via 16-byte Philox checkpoint:
    // wherever forward output == 0, grad == 0; wherever forward output != 0, grad == 1 / (1 - p).
    x.zero_grad();
    let y_tr = x.dropout(0.5, true)?;
    let y_vec = y_tr.data().to_vec_f32()?;
    y_tr.sum_all()?.backward()?;
    let g_vec = x
        .grad()
        .ok_or_else(|| anyhow!("missing train grad"))?
        .to_vec_f32()?;
    for (yv, gv) in y_vec.iter().zip(&g_vec) {
        if *yv == 0.0 {
            assert_eq!(*gv, 0.0);
        } else {
            assert!(
                (*gv - 2.0).abs() < 1e-5,
                "expected inverted scale 2.0, got {gv}"
            );
        }
    }

    // Explicit PhiloxState produces identical masks across calls.
    let state = PhiloxState {
        seed: 42,
        offset: 7,
    };
    let a = x.dropout_with_state(0.4, state)?.data().to_vec_f32()?;
    let b = x.dropout_with_state(0.4, state)?.data().to_vec_f32()?;
    assert_eq!(a, b);
    Ok(())
}

// ================================================================================================
// Section D: Higher-Order Differentiation (`create_graph = true`, Double/Triple Backward)
// (12 tests)
// ================================================================================================

fn check_ho_x_cubed<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let vals = vec![-2.5_f32, -0.75, 0.0, 1.25, 3.0];
    let x = Variable::param(Tensor::from_slice_f32(dev, &vals, [5])?);
    let y = x.pow_scalar(3.0)?.sum_all()?;
    let d1 = grad(&[&y], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("missing d1"))?;
    let d1_s = d1.sum_all()?;
    let d2 = grad(&[&d1_s], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("missing d2"))?;
    let d2_s = d2.sum_all()?;
    let d3 = grad(&[&d2_s], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("missing d3"))?;

    let ref_d2: Vec<f32> = vals.iter().map(|&v| 6.0 * v).collect();
    let ref_d3 = vec![6.0_f32; 5];
    let got_d2 = d2.data().to_vec_f32()?;
    let got_d3 = d3.data().to_vec_f32()?;
    assert_parity(
        &format!("{tag}:d2"),
        &got_d2,
        &ref_d2,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{tag}:d3"),
        &got_d3,
        &ref_d3,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(got_d2)
}

#[test]
fn test_ho_second_derivative_x_cubed_6x_cpu_metal() -> Result<()> {
    run_both_backends!("ho_x_cubed", parity_tol(), check_ho_x_cubed)
}

fn check_ho_sin_cos_exp<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let vals = vec![-1.4_f32, -0.5, 0.3, 1.1, 2.0];
    let x = Variable::param(Tensor::from_slice_f32(dev, &vals, [5])?);

    let mut all = Vec::new();
    // d²(sin x)/dx² = -sin(x)
    let ys = x.sin()?.sum_all()?;
    let d1s = grad(&[&ys], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("d1s"))?;
    let d1s_sum = d1s.sum_all()?;
    let d2s = grad(&[&d1s_sum], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("d2s"))?
        .data()
        .to_vec_f32()?;
    let ref_s: Vec<f32> = vals.iter().map(|&v| -v.sin()).collect();
    assert_parity(
        &format!("{tag}:sin"),
        &d2s,
        &ref_s,
        ParityTolerance::FP32_STRICT,
    )?;
    all.extend(d2s);

    // d²(cos x)/dx² = -cos(x)
    let yc = x.cos()?.sum_all()?;
    let d1c = grad(&[&yc], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("d1c"))?;
    let d1c_sum = d1c.sum_all()?;
    let d2c = grad(&[&d1c_sum], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("d2c"))?
        .data()
        .to_vec_f32()?;
    let ref_c: Vec<f32> = vals.iter().map(|&v| -v.cos()).collect();
    assert_parity(
        &format!("{tag}:cos"),
        &d2c,
        &ref_c,
        ParityTolerance::FP32_STRICT,
    )?;
    all.extend(d2c);

    // d²(exp x)/dx² = exp(x)
    let ye = x.exp()?.sum_all()?;
    let d1e = grad(&[&ye], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("d1e"))?;
    let d1e_sum = d1e.sum_all()?;
    let d2e = grad(&[&d1e_sum], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("d2e"))?
        .data()
        .to_vec_f32()?;
    let ref_e: Vec<f32> = vals.iter().map(|&v| v.exp()).collect();
    assert_parity(&format!("{tag}:exp"), &d2e, &ref_e, parity_tol())?;
    all.extend(d2e);
    Ok(all)
}

#[test]
fn test_ho_second_derivative_sin_cos_exp_cpu_metal() -> Result<()> {
    run_both_backends!("ho_sin_cos_exp", parity_tol(), check_ho_sin_cos_exp)
}

fn check_ho_activations_2nd<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let vals = vec![-1.6_f32, -0.7, 0.25, 0.9, 1.8];
    // Use `0.5 * f(x)^2` so upstream `g = f(x)` has `requires_grad = true`, exercising the
    // higher-order backward formulas of tanh, sigmoid, silu, and gelu.
    let check_op = |op_tag: &str,
                    f: fn(&Variable<B>) -> tensa_autograd::Result<Variable<B>>|
     -> Result<Vec<f32>> {
        let x = Variable::param(Tensor::from_slice_f32(dev, &vals, [5])?);
        let y = f(&x)?.square()?.mul_scalar(0.5)?.sum_all()?;
        let d1 = grad(&[&y], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("d1"))?;
        let d1_sum = d1.sum_all()?;
        let d2 = grad(&[&d1_sum], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("d2"))?
            .data()
            .to_vec_f32()?;

        // Central FD of 1st derivative: (h'(x+eps) - h'(x-eps)) / (2*eps)
        let mut fd2 = vec![0.0_f32; vals.len()];
        for i in 0..vals.len() {
            let mut p = vals.clone();
            p[i] += FD_EPS_2ND;
            let mut m = vals.clone();
            m[i] -= FD_EPS_2ND;
            let vp = Variable::param(Tensor::from_slice_f32(dev, &p, [5])?);
            let vm = Variable::param(Tensor::from_slice_f32(dev, &m, [5])?);
            let yp = f(&vp)?.square()?.mul_scalar(0.5)?.sum_all()?;
            let ym = f(&vm)?.square()?.mul_scalar(0.5)?.sum_all()?;
            let gp = grad(&[&yp], &[&vp], None, false, false)?[0]
                .clone()
                .ok_or_else(|| anyhow!("gp"))?
                .data()
                .to_vec_f32()?;
            let gm = grad(&[&ym], &[&vm], None, false, false)?[0]
                .clone()
                .ok_or_else(|| anyhow!("gm"))?
                .data()
                .to_vec_f32()?;
            fd2[i] = ((f64::from(gp[i]) - f64::from(gm[i])) / (2.0 * f64::from(FD_EPS_2ND))) as f32;
        }
        assert_parity(&format!("{tag}:{op_tag}"), &d2, &fd2, fd_tol())?;
        Ok(d2)
    };

    let mut all = check_op("tanh", Variable::tanh)?;
    all.extend(check_op("sigmoid", Variable::sigmoid)?);
    all.extend(check_op("silu", Variable::silu)?);
    all.extend(check_op("gelu", Variable::gelu)?);
    Ok(all)
}

#[test]
fn test_ho_second_derivative_tanh_sigmoid_silu_gelu_cpu_metal() -> Result<()> {
    run_both_backends!("ho_activations", parity_tol(), check_ho_activations_2nd)
}

fn check_ho_log_sqrt_rsqrt_recip<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let vals = vec![0.5_f32, 0.9, 1.5, 2.5];
    let x = Variable::param(Tensor::from_slice_f32(dev, &vals, [4])?);

    let d2_of = |y: Variable<B>| -> Result<Vec<f32>> {
        let d1 = grad(&[&y], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("d1"))?;
        let d1_s = d1.sum_all()?;
        Ok(grad(&[&d1_s], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("d2"))?
            .data()
            .to_vec_f32()?)
    };

    let d2_log = d2_of(x.log()?.sum_all()?)?;
    let ref_log: Vec<f32> = vals.iter().map(|&v| -1.0 / (v * v)).collect();
    assert_parity(&format!("{tag}:log"), &d2_log, &ref_log, parity_tol())?;

    let d2_sqrt = d2_of(x.sqrt()?.sum_all()?)?;
    let ref_sqrt: Vec<f32> = vals.iter().map(|&v| -0.25 * v.powf(-1.5)).collect();
    assert_parity(&format!("{tag}:sqrt"), &d2_sqrt, &ref_sqrt, parity_tol())?;

    let d2_rsqrt = d2_of(x.rsqrt()?.sum_all()?)?;
    let ref_rsqrt: Vec<f32> = vals.iter().map(|&v| 0.75 * v.powf(-2.5)).collect();
    assert_parity(&format!("{tag}:rsqrt"), &d2_rsqrt, &ref_rsqrt, parity_tol())?;

    let d2_recip = d2_of(x.recip()?.sum_all()?)?;
    let ref_recip: Vec<f32> = vals.iter().map(|&v| 2.0 / (v * v * v)).collect();
    assert_parity(&format!("{tag}:recip"), &d2_recip, &ref_recip, parity_tol())?;

    let mut all = d2_log;
    all.extend(d2_sqrt);
    all.extend(d2_rsqrt);
    all.extend(d2_recip);
    Ok(all)
}

#[test]
fn test_ho_second_derivative_log_sqrt_rsqrt_recip_cpu_metal() -> Result<()> {
    run_both_backends!(
        "ho_log_sqrt_rsqrt_recip",
        parity_tol(),
        check_ho_log_sqrt_rsqrt_recip
    )
}

fn check_ho_softmax_log_softmax<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let vals = det_vec(8, 6301, -1.2, 1.2);
    let w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 6302, -0.8, 0.8),
        [2, 4],
    )?);
    let u = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 6303, -0.7, 0.7),
        [2, 4],
    )?);

    let check_case = |sub: &str, use_log: bool| -> Result<Vec<f32>> {
        let eval_d1_dot_u = |arr: &[f32]| -> Result<f32> {
            let x = Variable::param(Tensor::from_slice_f32(dev, arr, [2, 4])?);
            let y = if use_log {
                x.log_softmax(-1)?
            } else {
                x.softmax(-1)?
            };
            let loss = y.mul(&w)?.sum_all()?;
            let g1 = grad(&[&loss], &[&x], None, false, false)?[0]
                .clone()
                .ok_or_else(|| anyhow!("g1"))?;
            Ok(g1.mul(&u)?.sum_all()?.data().item_f32()?)
        };

        let x = Variable::param(Tensor::from_slice_f32(dev, &vals, [2, 4])?);
        let y = if use_log {
            x.log_softmax(-1)?
        } else {
            x.softmax(-1)?
        };
        let loss = y.mul(&w)?.sum_all()?;
        let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("g1"))?;
        let scalar = g1.mul(&u)?.sum_all()?;
        let hvp = grad(&[&scalar], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("hvp"))?
            .data()
            .to_vec_f32()?;

        let mut fd = vec![0.0_f32; vals.len()];
        for i in 0..vals.len() {
            let mut p = vals.clone();
            p[i] += FD_EPS_2ND;
            let mut m = vals.clone();
            m[i] -= FD_EPS_2ND;
            fd[i] = ((f64::from(eval_d1_dot_u(&p)?) - f64::from(eval_d1_dot_u(&m)?))
                / (2.0 * f64::from(FD_EPS_2ND))) as f32;
        }
        assert_parity(&format!("{tag}:{sub}"), &hvp, &fd, fd_tol())?;
        Ok(hvp)
    };

    let mut all = check_case("softmax", false)?;
    all.extend(check_case("log_softmax", true)?);
    Ok(all)
}

#[test]
fn test_ho_second_derivative_softmax_and_log_softmax_cpu_metal() -> Result<()> {
    run_both_backends!("ho_softmax_lsm", parity_tol(), check_ho_softmax_log_softmax)
}

fn check_ho_rms_and_layer_norm<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let vals = det_vec(2 * 4, 6401, -1.4, 1.4);
    let w_norm = Variable::constant(Tensor::from_slice_f32(dev, &[1.1, 0.8, 1.3, 0.9], [4])?);
    let b_norm = Variable::constant(Tensor::from_slice_f32(dev, &[0.1, -0.2, 0.15, -0.05], [4])?);
    let proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 6402, -0.8, 0.8),
        [2, 4],
    )?);
    let u = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(8, 6403, -0.7, 0.7),
        [2, 4],
    )?);

    let check_norm = |sub: &str, is_ln: bool| -> Result<Vec<f32>> {
        let eval_dot = |arr: &[f32]| -> Result<f32> {
            let x = Variable::param(Tensor::from_slice_f32(dev, arr, [2, 4])?);
            let y = if is_ln {
                layer_norm(&x, Some(&w_norm), Some(&b_norm), 1e-4)?
            } else {
                rms_norm(&x, Some(&w_norm), 1e-4)?
            };
            // Nonlinear readout ensures upstream g_out has requires_grad=true to exercise the
            // higher-order norm backward formulas.
            let loss = y.square()?.mul(&proj)?.sum_all()?;
            let g1 = grad(&[&loss], &[&x], None, false, false)?[0]
                .clone()
                .ok_or_else(|| anyhow!("g1"))?;
            Ok(g1.mul(&u)?.sum_all()?.data().item_f32()?)
        };

        let x = Variable::param(Tensor::from_slice_f32(dev, &vals, [2, 4])?);
        let y = if is_ln {
            layer_norm(&x, Some(&w_norm), Some(&b_norm), 1e-4)?
        } else {
            rms_norm(&x, Some(&w_norm), 1e-4)?
        };
        let loss = y.square()?.mul(&proj)?.sum_all()?;
        let g1 = grad(&[&loss], &[&x], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("g1"))?;
        let dot = g1.mul(&u)?.sum_all()?;
        let hvp = grad(&[&dot], &[&x], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("hvp"))?
            .data()
            .to_vec_f32()?;

        let mut fd = vec![0.0_f32; vals.len()];
        for i in 0..vals.len() {
            let mut p = vals.clone();
            p[i] += FD_EPS_2ND;
            let mut m = vals.clone();
            m[i] -= FD_EPS_2ND;
            fd[i] = ((f64::from(eval_dot(&p)?) - f64::from(eval_dot(&m)?))
                / (2.0 * f64::from(FD_EPS_2ND))) as f32;
        }
        assert_parity(&format!("{tag}:{sub}"), &hvp, &fd, fd_tol())?;
        Ok(hvp)
    };

    let mut all = check_norm("rms_norm", false)?;
    all.extend(check_norm("layer_norm", true)?);
    Ok(all)
}

#[test]
fn test_ho_second_derivative_rms_norm_and_layer_norm_cpu_metal() -> Result<()> {
    run_both_backends!("ho_norms", parity_tol(), check_ho_rms_and_layer_norm)
}

fn check_ho_hvp<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // 1. Exact quadratic f(x) = 0.5 * x^T A x where A is symmetric -> H(x) v == A v.
    let a_sym = vec![
        2.0_f32, 0.5, -0.3, 0.2, 0.5, 3.0, 0.4, -0.1, -0.3, 0.4, 1.5, 0.6, 0.2, -0.1, 0.6, 2.5,
    ];
    let x_v = vec![0.7_f32, -1.1, 0.4, 1.3];
    let v_v = vec![1.0_f32, -0.5, 0.8, -0.3];

    let a_mat = Variable::constant(Tensor::from_slice_f32(dev, &a_sym, [4, 4])?);
    let x = Variable::param(Tensor::from_slice_f32(dev, &x_v, [4])?);
    let v = Variable::constant(Tensor::from_slice_f32(dev, &v_v, [4])?);

    let ax = a_mat.matmul(&x)?;
    let quad = x.matmul(&ax)?.mul_scalar(0.5)?;
    let g1 = grad(&[&quad], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("g1"))?;
    let gv = g1.matmul(&v)?;
    let hvp_quad = grad(&[&gv], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("hvp_quad"))?
        .data()
        .to_vec_f32()?;
    let expected_av = a_mat.matmul(&v)?.data().to_vec_f32()?;
    assert_parity(
        &format!("{tag}:quad"),
        &hvp_quad,
        &expected_av,
        parity_tol(),
    )?;

    // 2. Nonlinear f(x) = sum(sin(A x)) -> compare HVP against directional FD of grad.
    let x2 = Variable::param(Tensor::from_slice_f32(dev, &x_v, [4])?);
    let f_nl = a_mat.matmul(&x2)?.sin()?.sum_all()?;
    let g_nl = grad(&[&f_nl], &[&x2], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("g_nl"))?;
    let gv_nl = g_nl.matmul(&v)?;
    let hvp_nl = grad(&[&gv_nl], &[&x2], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("hvp_nl"))?
        .data()
        .to_vec_f32()?;

    let eval_g = |arr: &[f32]| -> Result<Vec<f32>> {
        let xv = Variable::param(Tensor::from_slice_f32(dev, arr, [4])?);
        let y = a_mat.matmul(&xv)?.sin()?.sum_all()?;
        Ok(grad(&[&y], &[&xv], None, false, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("g"))?
            .data()
            .to_vec_f32()?)
    };
    let xp: Vec<f32> = x_v
        .iter()
        .zip(&v_v)
        .map(|(xi, vi)| xi + FD_EPS_2ND * vi)
        .collect();
    let xm: Vec<f32> = x_v
        .iter()
        .zip(&v_v)
        .map(|(xi, vi)| xi - FD_EPS_2ND * vi)
        .collect();
    let gp = eval_g(&xp)?;
    let gm = eval_g(&xm)?;
    let fd_hvp: Vec<f32> = gp
        .iter()
        .zip(&gm)
        .map(|(&p, &m)| ((f64::from(p) - f64::from(m)) / (2.0 * f64::from(FD_EPS_2ND))) as f32)
        .collect();
    assert_parity(&format!("{tag}:nonlinear"), &hvp_nl, &fd_hvp, fd_tol())?;

    let mut all = hvp_quad;
    all.extend(hvp_nl);
    Ok(all)
}

#[test]
fn test_ho_hessian_vector_product_exact_quadratic_and_nonlinear_cpu_metal() -> Result<()> {
    run_both_backends!("ho_hvp", parity_tol(), check_ho_hvp)
}

fn check_ho_grad_penalty<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // L(x, W) = ||grad_x sum(silu(x @ W^T))||^2 differentiated w.r.t. BOTH x and W.
    let x_init = det_vec(2 * 3, 6601, -0.8, 0.8);
    let w_init = det_vec(4 * 3, 6602, -0.6, 0.6);

    let gp_loss = |xv: &Variable<B>, wv: &Variable<B>| -> Result<Variable<B>> {
        let f = xv.linear(wv, None)?.tanh()?.sum_all()?;
        let gx = grad(&[&f], &[xv], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("missing gx"))?;
        Ok(gx.square()?.sum_all()?)
    };

    let x_p = Variable::param(Tensor::from_slice_f32(dev, &x_init, [2, 3])?);
    let w_p = Variable::param(Tensor::from_slice_f32(dev, &w_init, [4, 3])?);
    let loss = gp_loss(&x_p, &w_p)?;
    loss.backward()?;
    let g_x = x_p
        .grad()
        .ok_or_else(|| anyhow!("missing g_x"))?
        .to_vec_f32()?;
    let g_w = w_p
        .grad()
        .ok_or_else(|| anyhow!("missing g_w"))?
        .to_vec_f32()?;

    let eval_gp = |xa: &[f32], wa: &[f32]| -> Result<f32> {
        let xv = Variable::param(Tensor::from_slice_f32(dev, xa, [2, 3])?);
        let wv = Variable::constant(Tensor::from_slice_f32(dev, wa, [4, 3])?);
        Ok(gp_loss(&xv, &wv)?.data().item_f32()?)
    };

    let mut fd_x = vec![0.0_f32; x_init.len()];
    for i in 0..x_init.len() {
        let mut p = x_init.clone();
        p[i] += FD_EPS;
        let mut m = x_init.clone();
        m[i] -= FD_EPS;
        fd_x[i] = ((f64::from(eval_gp(&p, &w_init)?) - f64::from(eval_gp(&m, &w_init)?))
            / (2.0 * f64::from(FD_EPS))) as f32;
    }
    let mut fd_w = vec![0.0_f32; w_init.len()];
    for i in 0..w_init.len() {
        let mut p = w_init.clone();
        p[i] += FD_EPS;
        let mut m = w_init.clone();
        m[i] -= FD_EPS;
        fd_w[i] = ((f64::from(eval_gp(&x_init, &p)?) - f64::from(eval_gp(&x_init, &m)?))
            / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(&format!("{tag}:dx"), &g_x, &fd_x, fd_tol())?;
    assert_parity(&format!("{tag}:dw"), &g_w, &fd_w, fd_tol())?;
    let mut all = g_x;
    all.extend(g_w);
    Ok(all)
}

#[test]
fn test_ho_gradient_penalty_norm_squared_backward_cpu_metal() -> Result<()> {
    run_both_backends!("ho_grad_penalty", parity_tol(), check_ho_grad_penalty)
}

fn check_ho_2d_laplacian<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    let xv = vec![-1.2_f32, -0.3, 0.5, 1.4];
    let yv = vec![0.8_f32, -1.1, 0.6, -0.4];
    let x = Variable::param(Tensor::from_slice_f32(dev, &xv, [4])?);
    let y = Variable::param(Tensor::from_slice_f32(dev, &yv, [4])?);

    // 1. Harmonic function u(x, y) = x^2 - y^2 => Laplacian == 0 everywhere.
    let u_harm = x.square()?.sub(&y.square()?)?.sum_all()?;
    let g1 = grad(&[&u_harm], &[&x, &y], None, true, false)?;
    let ux = g1[0].clone().ok_or_else(|| anyhow!("ux"))?.sum_all()?;
    let uy = g1[1].clone().ok_or_else(|| anyhow!("uy"))?.sum_all()?;
    let uxx = grad(&[&ux], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("uxx"))?;
    let uyy = grad(&[&uy], &[&y], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("uyy"))?;
    let lap_harm = uxx.add(&uyy)?.data().to_vec_f32()?;
    assert_parity(
        &format!("{tag}:harmonic"),
        &lap_harm,
        &[0.0; 4],
        ParityTolerance {
            max_abs_err: 1e-5,
            min_cosine_sim: 0.99,
            max_relative_l2: None,
        },
    )?;

    // 2. Non-harmonic u(x, y) = x^3 * y + sin(x) * cos(y) => Δu = 6*x*y - 2*sin(x)*cos(y).
    let u = x
        .pow_scalar(3.0)?
        .mul(&y)?
        .add(&x.sin()?.mul(&y.cos()?)?)?
        .sum_all()?;
    let g1 = grad(&[&u], &[&x, &y], None, true, false)?;
    let ux = g1[0].clone().ok_or_else(|| anyhow!("ux"))?.sum_all()?;
    let uy = g1[1].clone().ok_or_else(|| anyhow!("uy"))?.sum_all()?;
    let uxx = grad(&[&ux], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("uxx"))?;
    let uyy = grad(&[&uy], &[&y], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("uyy"))?;
    let lap = uxx.add(&uyy)?.data().to_vec_f32()?;
    let expected: Vec<f32> = xv
        .iter()
        .zip(&yv)
        .map(|(&xi, &yi)| 6.0 * xi * yi - 2.0 * xi.sin() * yi.cos())
        .collect();
    assert_parity(&format!("{tag}:poly_trig"), &lap, &expected, parity_tol())?;
    Ok(lap)
}

#[test]
fn test_ho_2d_laplacian_harmonic_and_poly_cpu_metal() -> Result<()> {
    run_both_backends!("ho_2d_laplacian", parity_tol(), check_ho_2d_laplacian)
}

fn check_ho_schwarz_symmetry<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // f(x, y) = exp(x * y) + sin(x^2 + y): d²f/(dx dy) == d²f/(dy dx)
    let xv = vec![-0.7_f32, 0.3, 0.9, -0.4];
    let yv = vec![0.5_f32, -0.8, 0.4, 1.1];
    let x = Variable::param(Tensor::from_slice_f32(dev, &xv, [4])?);
    let y = Variable::param(Tensor::from_slice_f32(dev, &yv, [4])?);

    let f = x
        .mul(&y)?
        .exp()?
        .add(&x.square()?.add(&y)?.sin()?)?
        .sum_all()?;
    let g1 = grad(&[&f], &[&x, &y], None, true, false)?;
    let fx_sum = g1[0].clone().ok_or_else(|| anyhow!("fx"))?.sum_all()?;
    let fy_sum = g1[1].clone().ok_or_else(|| anyhow!("fy"))?.sum_all()?;
    let fxy = grad(&[&fx_sum], &[&y], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("fxy"))?
        .data()
        .to_vec_f32()?;
    let fyx = grad(&[&fy_sum], &[&x], None, false, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("fyx"))?
        .data()
        .to_vec_f32()?;
    assert_parity(
        &format!("{tag}:schwarz"),
        &fxy,
        &fyx,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(fxy)
}

#[test]
fn test_ho_mixed_partial_schwarz_symmetry_cpu_metal() -> Result<()> {
    run_both_backends!("ho_schwarz", parity_tol(), check_ho_schwarz_symmetry)
}

fn check_ho_maml_meta_grad<B: PrimBackend>(dev: &Device<B>, tag: &str) -> Result<Vec<f32>> {
    // 1-step MAML: w' = w - lr * grad_w L_train(w); outer_loss = L_val(w'); compute d(outer)/dw.
    let w_init = det_vec(3 * 4, 6901, -0.5, 0.5);
    let x_tr = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 4, 6902, -1.0, 1.0),
        [2, 4],
    )?);
    let y_tr = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 3, 6903, -1.0, 1.0),
        [2, 3],
    )?);
    let x_va = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 4, 6904, -1.0, 1.0),
        [2, 4],
    )?);
    let y_va = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_vec(2 * 3, 6905, -1.0, 1.0),
        [2, 3],
    )?);
    let lr = 0.25_f32;

    let maml_outer = |w: &Variable<B>| -> Result<Variable<B>> {
        let pred_tr = x_tr.linear(w, None)?.tanh()?;
        let loss_tr = pred_tr.mse_loss(&y_tr)?;
        let gw = grad(&[&loss_tr], &[w], None, true, false)?[0]
            .clone()
            .ok_or_else(|| anyhow!("missing inner gw"))?;
        let w_adapted = w.sub(&gw.mul_scalar(lr)?)?;
        let pred_va = x_va.linear(&w_adapted, None)?.tanh()?;
        Ok(pred_va.mse_loss(&y_va)?)
    };

    let w = Variable::param(Tensor::from_slice_f32(dev, &w_init, [3, 4])?);
    let outer = maml_outer(&w)?;
    outer.backward()?;
    let meta_grad = w
        .grad()
        .ok_or_else(|| anyhow!("missing meta grad"))?
        .to_vec_f32()?;

    let mut fd = vec![0.0_f32; w_init.len()];
    for i in 0..w_init.len() {
        let mut p = w_init.clone();
        p[i] += FD_EPS;
        let mut m = w_init.clone();
        m[i] -= FD_EPS;
        let vp = Variable::param(Tensor::from_slice_f32(dev, &p, [3, 4])?);
        let vm = Variable::param(Tensor::from_slice_f32(dev, &m, [3, 4])?);
        let lp = maml_outer(&vp)?.data().item_f32()?;
        let lm = maml_outer(&vm)?.data().item_f32()?;
        fd[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(tag, &meta_grad, &fd, fd_tol())?;
    Ok(meta_grad)
}

#[test]
fn test_ho_maml_inner_outer_meta_gradient_cpu_metal() -> Result<()> {
    run_both_backends!("ho_maml", parity_tol(), check_ho_maml_meta_grad)
}

fn check_ho_deep_composite<B: PrimBackend>(dev: &Device<B>, _tag: &str) -> Result<Vec<f32>> {
    // Deep composite 2nd-order graph: linear -> rms_norm -> swiglu -> softmax -> HVP + grad
    // penalty.
    let xv = det_vec(2 * 6, 7001, -0.9, 0.9);
    let wgv = det_vec(6 * 6, 7002, -0.4, 0.4);
    let wuv = det_vec(6 * 6, 7003, -0.4, 0.4);
    let rnv = det_vec(6, 7004, 0.8, 1.2);
    let vv = det_vec(2 * 6, 7005, -0.7, 0.7);
    let projv = det_vec(2 * 6, 7006, -0.8, 0.8);

    let x = Variable::param(Tensor::from_slice_f32(dev, &xv, [2, 6])?);
    let wg = Variable::param(Tensor::from_slice_f32(dev, &wgv, [6, 6])?);
    let wu = Variable::constant(Tensor::from_slice_f32(dev, &wuv, [6, 6])?);
    let rnw = Variable::constant(Tensor::from_slice_f32(dev, &rnv, [6])?);
    let v = Variable::constant(Tensor::from_slice_f32(dev, &vv, [2, 6])?);
    let proj = Variable::constant(Tensor::from_slice_f32(dev, &projv, [2, 6])?);

    let h = rms_norm(&x, Some(&rnw), 1e-4)?;
    let gated = swiglu(&h.linear(&wg, None)?, &h.linear(&wu, None)?)?;
    let probs = gated.softmax(-1)?;
    let f = probs.mul(&proj)?.sum_all()?;

    let g1 = grad(&[&f], &[&x], None, true, false)?[0]
        .clone()
        .ok_or_else(|| anyhow!("g1"))?;
    let objective = g1.mul(&v)?.sum_all()?.add(&g1.square()?.mean_all()?)?;
    let g2 = grad(&[&objective], &[&x, &wg], None, false, false)?;
    let mut out = g2[0]
        .clone()
        .ok_or_else(|| anyhow!("g2x"))?
        .data()
        .to_vec_f32()?;
    out.extend(
        g2[1]
            .clone()
            .ok_or_else(|| anyhow!("g2w"))?
            .data()
            .to_vec_f32()?,
    );
    Ok(out)
}

#[test]
fn test_ho_cpu_vs_metal_double_backward_parity() -> Result<()> {
    run_both_backends!(
        "ho_deep_composite",
        ParityTolerance {
            max_abs_err: 2e-4,
            min_cosine_sim: 0.999_99,
            max_relative_l2: Some(5e-4),
        },
        check_ho_deep_composite
    )
}
