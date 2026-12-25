//! End-to-end autograd parity, higher-order derivative (`create_graph = true`), and fused
//! `CustomFunction` super-op tests across CPU and Apple Metal (`clade:DES-497`, M1-PR2).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::sync::Arc;

use anyhow::Result;
use tensa_autograd::{
    FusedAppleCceFn, FusedCausalSdpaFn, FusedRmsNormFn, FusedSwiGluFn, Variable, grad, no_grad,
};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

const FD_EPS: f32 = 1e-3;

fn check_fd<B: PrimBackend>(
    dev: &Device<B>,
    name: &str,
    init: &[f32],
    shape: impl Into<Shape>,
    f: impl Fn(&Variable<B>) -> Result<Variable<B>>,
    tol: ParityTolerance,
) -> Result<()> {
    let shape = shape.into();
    let x = Variable::param(Tensor::from_slice_f32(dev, init, shape.clone())?);
    let loss = f(&x)?;
    loss.backward()?;
    let analytic = x
        .grad()
        .ok_or_else(|| anyhow::anyhow!("{name}: missing grad"))?
        .to_vec_f32()?;

    let mut numeric = vec![0.0_f32; init.len()];
    for i in 0..init.len() {
        let mut p = init.to_vec();
        p[i] += FD_EPS;
        let mut m = init.to_vec();
        m[i] -= FD_EPS;
        let lp = no_grad(|| {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &p, shape.clone())?);
            Ok::<f32, anyhow::Error>(f(&v)?.data().item_f32()?)
        })?;
        let lm = no_grad(|| {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &m, shape.clone())?);
            Ok::<f32, anyhow::Error>(f(&v)?.data().item_f32()?)
        })?;
        numeric[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(name, &analytic, &numeric, tol)?;
    Ok(())
}

fn run_core_autograd_suite<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    label: &str,
) -> Result<()> {
    let fd_tol = ParityTolerance {
        max_abs_err: 2e-2,
        min_cosine_sim: 0.999,
        max_relative_l2: Some(1e-2),
    };

    // 1. Composite unary + broadcast binary + views + reductions + softmax
    let x0: Vec<f32> = (0..12).map(|i| 0.4 + (i as f32) * 0.11).collect();
    let b0: Vec<f32> = vec![0.2, -0.3, 0.5];
    let b_var = Variable::constant(Tensor::from_slice_f32(dev, &b0, [1, 3])?);
    let w_v: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.37).sin()).collect();
    let w_var = Variable::constant(Tensor::from_slice_f32(dev, &w_v, [4, 3])?);

    check_fd(
        dev,
        &format!("{label}:unary_activations_chain"),
        &x0,
        [4, 3],
        |x| {
            let y = x
                .add(&b_var)?
                .silu()?
                .add(&x.gelu()?)?
                .add(&x.tanh()?)?
                .add(&x.softplus()?)?
                .add(&x.log()?)?
                .add(&x.rsqrt()?)?
                .add(&x.sin()?)?
                .add(&x.cos()?)?;
            Ok(y.mul(&w_var)?.sum_all()?)
        },
        fd_tol,
    )?;

    check_fd(
        dev,
        &format!("{label}:softmax_logsumexp_cumsum_tril"),
        &x0,
        [4, 3],
        |x| {
            let sm = x.softmax(-1)?;
            let lse = x.logsumexp(-1, true)?;
            let cs = x.cumsum(-1)?;
            let tr = x.tril(0)?;
            Ok(sm
                .mul(&w_var)?
                .add(&lse)?
                .add(&cs.mul_scalar(0.2)?)?
                .add(&tr)?
                .sum_all()?)
        },
        fd_tol,
    )?;

    // 2. Linear, matmul, transpose, narrow, cat, pad, index_select, gather
    let mat_w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &(0..15)
            .map(|i| ((i as f32) * 0.29).cos())
            .collect::<Vec<_>>(),
        [5, 3],
    )?);
    let mat_b = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.1, -0.2, 0.3, -0.1, 0.2],
        [5],
    )?);
    let idx_sel = Tensor::from_slice_i32(dev, &[2, 0, 2], [3])?;
    let tgt = Tensor::from_slice_i32(dev, &[1, 3, 0], [3])?;
    check_fd(
        dev,
        &format!("{label}:linear_index_select_ce"),
        &x0,
        [4, 3],
        |x| {
            let picked = x.index_select(0, &idx_sel)?;
            let logits = picked.linear(&mat_w, Some(&mat_b))?;
            Ok(logits.cross_entropy_logits(&tgt)?)
        },
        fd_tol,
    )?;

    // 3. Implicit differentiation through linear solve A @ X = B
    let a_init = vec![3.0, 0.2, -0.1, 0.3, 2.5, 0.4, -0.2, 0.1, 2.8];
    let rhs_v = Variable::constant(Tensor::from_slice_f32(dev, &[1.0, -2.0, 0.5], [3])?);
    let proj_v = Variable::constant(Tensor::from_slice_f32(dev, &[0.7, -0.4, 1.2], [3])?);
    check_fd(
        dev,
        &format!("{label}:solve_implicit_diff"),
        &a_init,
        [3, 3],
        |a| Ok(a.solve(&rhs_v)?.mul(&proj_v)?.sum_all()?),
        fd_tol,
    )?;

    // 4. Differentiable rfft / irfft
    let sig_init: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.4).sin()).collect();
    let spec_w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &(0..18)
            .map(|i| ((i as f32) * 0.31).cos())
            .collect::<Vec<_>>(),
        [9, 2],
    )?);
    check_fd(
        dev,
        &format!("{label}:rfft_adjoint"),
        &sig_init,
        [16],
        |s| Ok(s.rfft()?.mul(&spec_w)?.sum_all()?),
        fd_tol,
    )?;

    // 5. Higher-order derivatives (1st, 2nd, 3rd order of x^4 & 2nd order of sin(x))
    let x_vals = vec![-1.5_f32, -0.5, 0.75, 2.0];
    let x_ho = Variable::param(Tensor::from_slice_f32(dev, &x_vals, [4])?);
    let y4 = x_ho.pow_scalar(4.0)?.sum_all()?;
    let d1 = grad(&[&y4], &[&x_ho], None, true, false)?[0]
        .clone()
        .expect("d1");
    let d1_sum = d1.sum_all()?;
    let d2 = grad(&[&d1_sum], &[&x_ho], None, true, false)?[0]
        .clone()
        .expect("d2");
    let d2_sum = d2.sum_all()?;
    let d3 = grad(&[&d2_sum], &[&x_ho], None, false, false)?[0]
        .clone()
        .expect("d3");

    let ref_d1: Vec<f32> = x_vals.iter().map(|&x| 4.0 * x * x * x).collect();
    let ref_d2: Vec<f32> = x_vals.iter().map(|&x| 12.0 * x * x).collect();
    let ref_d3: Vec<f32> = x_vals.iter().map(|&x| 24.0 * x).collect();
    assert_parity(
        &format!("{label}:ho_d1"),
        &d1.data().to_vec_f32()?,
        &ref_d1,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:ho_d2"),
        &d2.data().to_vec_f32()?,
        &ref_d2,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:ho_d3"),
        &d3.data().to_vec_f32()?,
        &ref_d3,
        ParityTolerance::FP32_STRICT,
    )?;

    // 6. WGAN-GP Gradient Penalty differentiated w.r.t. discriminator weights!
    // D(x; W) = sum(tanh(x @ W^T)) ; L_gp(W) = (||grad_x D(x; W)||_2 - 1)^2
    let x_gp_data = Tensor::from_slice_f32(dev, &[0.3, -0.4, 0.5, -0.2, 0.1, 0.6], [2, 3])?;
    let w_gp_init = vec![
        0.4, -0.3, 0.2, -0.5, 0.6, 0.1, 0.2, 0.3, -0.4, -0.1, 0.5, 0.2,
    ];
    let wgan_gp_loss = |w: &Variable<B>| -> Result<Variable<B>> {
        let x_in = Variable::param(x_gp_data.clone());
        let d_out = x_in.linear(w, None)?.tanh()?.sum_all()?;
        let gx = grad(&[&d_out], &[&x_in], None, true, false)?[0]
            .clone()
            .expect("gx");
        let norm = gx.square()?.sum_dim(-1, false)?.add_scalar(1e-6)?.sqrt()?;
        Ok(norm.sub_scalar(1.0)?.square()?.mean_all()?)
    };
    let w_gp = Variable::param(Tensor::from_slice_f32(dev, &w_gp_init, [4, 3])?);
    let gp_l = wgan_gp_loss(&w_gp)?;
    gp_l.backward()?;
    let gp_grad = w_gp.grad().expect("wgan_gp grad").to_vec_f32()?;
    let mut gp_fd = vec![0.0_f32; w_gp_init.len()];
    for i in 0..w_gp_init.len() {
        let mut p = w_gp_init.clone();
        p[i] += FD_EPS;
        let mut m = w_gp_init.clone();
        m[i] -= FD_EPS;
        let vp = Variable::constant(Tensor::from_slice_f32(dev, &p, [4, 3])?);
        let vm = Variable::constant(Tensor::from_slice_f32(dev, &m, [4, 3])?);
        let lp = wgan_gp_loss(&vp)?.data().item_f32()?;
        let lm = wgan_gp_loss(&vm)?.data().item_f32()?;
        gp_fd[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(&format!("{label}:wgan_gp_dW"), &gp_grad, &gp_fd, fd_tol)?;

    // 7. PINN 2nd-order PDE residual: (u_xx + pi^2 * u)^2 differentiated w.r.t. weights!
    let x_pinn_data = Tensor::from_slice_f32(dev, &[0.2, 0.5, 0.8], [3, 1])?;
    let w1_init = vec![0.7, -0.5, 0.9, -0.4];
    let w2_fixed = Variable::constant(Tensor::from_slice_f32(dev, &[0.3, -0.6, 0.4, 0.5], [1, 4])?);
    let pi2 = std::f32::consts::PI * std::f32::consts::PI;
    let pinn_loss = |w1: &Variable<B>| -> Result<Variable<B>> {
        let x_in = Variable::param(x_pinn_data.clone());
        let h = x_in.linear(w1, None)?.sin()?;
        let u = h.linear(&w2_fixed, None)?;
        let u_sum = u.sum_all()?;
        let ux = grad(&[&u_sum], &[&x_in], None, true, false)?[0]
            .clone()
            .expect("ux");
        let ux_sum = ux.sum_all()?;
        let uxx = grad(&[&ux_sum], &[&x_in], None, true, false)?[0]
            .clone()
            .expect("uxx");
        let res = uxx.add(&u.mul_scalar(pi2)?)?;
        Ok(res.square()?.mean_all()?)
    };
    let w1_p = Variable::param(Tensor::from_slice_f32(dev, &w1_init, [4, 1])?);
    pinn_loss(&w1_p)?.backward()?;
    let pinn_g = w1_p.grad().expect("pinn grad").to_vec_f32()?;
    let mut pinn_fd = vec![0.0_f32; w1_init.len()];
    for i in 0..w1_init.len() {
        let mut p = w1_init.clone();
        p[i] += FD_EPS;
        let mut m = w1_init.clone();
        m[i] -= FD_EPS;
        let vp = Variable::constant(Tensor::from_slice_f32(dev, &p, [4, 1])?);
        let vm = Variable::constant(Tensor::from_slice_f32(dev, &m, [4, 1])?);
        let lp = pinn_loss(&vp)?.data().item_f32()?;
        let lm = pinn_loss(&vm)?.data().item_f32()?;
        pinn_fd[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(&format!("{label}:pinn_pde_dW"), &pinn_g, &pinn_fd, fd_tol)?;

    // 8. retain_grad, detach, no_grad, and grad hook
    let leaf = Variable::param(Tensor::from_slice_f32(dev, &[2.0, 3.0], [2])?);
    let mid = leaf.mul_scalar(4.0)?;
    mid.retain_grad();
    mid.register_hook(Arc::new(|g| Ok(g.mul_scalar(0.5)?)));
    let out = mid.square()?.sum_all()?;
    out.backward()?;
    // d(out)/d(mid) = 2*mid = [16, 24], hook halves -> [8, 12], d(out)/d(leaf) = 4*[8, 12] = [32,
    // 48]
    assert_parity(
        &format!("{label}:hook_mid"),
        &mid.grad().expect("mid grad").to_vec_f32()?,
        &[8.0, 12.0],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:hook_leaf"),
        &leaf.grad().expect("leaf grad").to_vec_f32()?,
        &[32.0, 48.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // 9. Fused CustomFunction super-ops vs unfused Variable reference graphs!
    let train_ops = Arc::new(dev.backend().load_train_ops()?);

    // 9a. FusedRmsNorm
    let rn_x_v: Vec<f32> = (0..4 * 32).map(|i| ((i as f32) * 0.13).sin()).collect();
    let rn_w_v: Vec<f32> = (0..32)
        .map(|i| 0.8 + ((i as f32) * 0.21).cos() * 0.2)
        .collect();
    let rn_dy_v: Vec<f32> = (0..4 * 32).map(|i| ((i as f32) * 0.19).cos()).collect();
    let rn_dy = Tensor::from_slice_f32(dev, &rn_dy_v, [4, 32])?;

    let x_f = Variable::param(Tensor::from_slice_f32(dev, &rn_x_v, [4, 32])?);
    let w_f = Variable::param(Tensor::from_slice_f32(dev, &rn_w_v, [32])?);
    let y_f = FusedRmsNormFn::apply(Arc::clone(&train_ops), &x_f, &w_f, 1e-5)?;
    y_f.backward_with_grad(rn_dy.clone())?;

    let x_r = Variable::param(Tensor::from_slice_f32(dev, &rn_x_v, [4, 32])?);
    let w_r = Variable::param(Tensor::from_slice_f32(dev, &rn_w_v, [32])?);
    let inv_rms_r = x_r
        .square()?
        .mean_dim(-1, true)?
        .add_scalar(1e-5)?
        .rsqrt()?;
    let y_r = x_r.mul(&inv_rms_r)?.mul(&w_r)?;
    y_r.backward_with_grad(rn_dy)?;

    assert_parity(
        &format!("{label}:fused_rmsnorm_y"),
        &y_f.data().to_vec_f32()?,
        &y_r.data().to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_rmsnorm_dx"),
        &x_f.grad().expect("dx").to_vec_f32()?,
        &x_r.grad().expect("dx_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_rmsnorm_dw"),
        &w_f.grad().expect("dw").to_vec_f32()?,
        &w_r.grad().expect("dw_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;

    // 9b. FusedSwiGlu
    let g_v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.11).sin()).collect();
    let u_v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).cos()).collect();
    let sg_g_f = Variable::param(Tensor::from_slice_f32(dev, &g_v, [4, 16])?);
    let sg_u_f = Variable::param(Tensor::from_slice_f32(dev, &u_v, [4, 16])?);
    let sg_y_f = FusedSwiGluFn::apply(Arc::clone(&train_ops), &sg_g_f, &sg_u_f)?;
    sg_y_f.sum_all()?.backward()?;

    let sg_g_r = Variable::param(Tensor::from_slice_f32(dev, &g_v, [4, 16])?);
    let sg_u_r = Variable::param(Tensor::from_slice_f32(dev, &u_v, [4, 16])?);
    let sg_y_r = sg_g_r.silu()?.mul(&sg_u_r)?;
    sg_y_r.sum_all()?.backward()?;

    assert_parity(
        &format!("{label}:fused_swiglu_dg"),
        &sg_g_f.grad().expect("dg").to_vec_f32()?,
        &sg_g_r.grad().expect("dg_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_swiglu_du"),
        &sg_u_f.grad().expect("du").to_vec_f32()?,
        &sg_u_r.grad().expect("du_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;

    // 9c. FusedAppleCCE (1.00 MiB Cut Cross-Entropy) vs unfused Linear + CE
    let h_v: Vec<f32> = (0..8 * 32)
        .map(|i| ((i as f32) * 0.09).sin() * 0.5)
        .collect();
    let lm_v: Vec<f32> = (0..64 * 32)
        .map(|i| ((i as f32) * 0.07).cos() * 0.3)
        .collect();
    let cce_tgt = Tensor::from_slice_i32(dev, &[3, 17, 42, 0, 63, 12, 25, 8], [8])?;

    let h_f = Variable::param(Tensor::from_slice_f32(dev, &h_v, [8, 32])?);
    let w_lm_f = Variable::param(Tensor::from_slice_f32(dev, &lm_v, [64, 32])?);
    let loss_f = FusedAppleCceFn::apply(Arc::clone(&train_ops), &h_f, &w_lm_f, &cce_tgt, 0.0, 1.0)?;
    loss_f.backward()?;

    let h_r = Variable::param(Tensor::from_slice_f32(dev, &h_v, [8, 32])?);
    let w_lm_r = Variable::param(Tensor::from_slice_f32(dev, &lm_v, [64, 32])?);
    let loss_r = h_r.linear(&w_lm_r, None)?.cross_entropy_logits(&cce_tgt)?;
    loss_r.backward()?;

    assert_parity(
        &format!("{label}:fused_cce_loss"),
        &[loss_f.data().item_f32()?],
        &[loss_r.data().item_f32()?],
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_cce_dh"),
        &h_f.grad().expect("dh").to_vec_f32()?,
        &h_r.grad().expect("dh_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_cce_dw"),
        &w_lm_f.grad().expect("dw").to_vec_f32()?,
        &w_lm_r.grad().expect("dw_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;

    // 9d. FusedCausalSDPA vs unfused causal attention
    let (seq, h_q, h_kv, hd) = (8, 4, 2, 16);
    let q_v: Vec<f32> = (0..seq * h_q * hd)
        .map(|i| ((i as f32) * 0.05).sin() * 0.5)
        .collect();
    let k_v: Vec<f32> = (0..seq * h_kv * hd)
        .map(|i| ((i as f32) * 0.07).cos() * 0.5)
        .collect();
    let v_v: Vec<f32> = (0..seq * h_kv * hd)
        .map(|i| ((i as f32) * 0.09).sin() * 0.5)
        .collect();

    let q_f = Variable::param(Tensor::from_slice_f32(dev, &q_v, [seq, h_q, hd])?);
    let k_f = Variable::param(Tensor::from_slice_f32(dev, &k_v, [seq, h_kv, hd])?);
    let v_f = Variable::param(Tensor::from_slice_f32(dev, &v_v, [seq, h_kv, hd])?);
    let o_f = FusedCausalSdpaFn::apply(Arc::clone(&train_ops), &q_f, &k_f, &v_f, None)?;
    o_f.square()?.mean_all()?.backward()?;

    // Unfused reference causal GQA SDPA
    let q_r = Variable::param(Tensor::from_slice_f32(dev, &q_v, [seq, h_q, hd])?);
    let k_r = Variable::param(Tensor::from_slice_f32(dev, &k_v, [seq, h_kv, hd])?);
    let v_r = Variable::param(Tensor::from_slice_f32(dev, &v_v, [seq, h_kv, hd])?);
    let q_h = q_r.transpose(0, 1)?; // [H_q, S, D]
    let k_rep = k_r
        .transpose(0, 1)?
        .unsqueeze(1)?
        .broadcast_to(&[h_kv, h_q / h_kv, seq, hd])?
        .reshape([h_q, seq, hd])?;
    let v_rep = v_r
        .transpose(0, 1)?
        .unsqueeze(1)?
        .broadcast_to(&[h_kv, h_q / h_kv, seq, hd])?
        .reshape([h_q, seq, hd])?;
    let scale = 1.0 / (hd as f32).sqrt();
    let scores = q_h
        .matmul_transposed(&k_rep, false, true)?
        .mul_scalar(scale)?;
    let mask = Tensor::ones(dev, [seq, seq], DType::F32)?.triu(1)?;
    let attn = scores.masked_fill(&mask, -1e9)?.softmax(-1)?;
    let o_r = attn.matmul(&v_rep)?.transpose(0, 1)?;
    o_r.square()?.mean_all()?.backward()?;

    assert_parity(
        &format!("{label}:fused_sdpa_o"),
        &o_f.data().to_vec_f32()?,
        &o_r.data().to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_sdpa_dq"),
        &q_f.grad().expect("dq").to_vec_f32()?,
        &q_r.grad().expect("dq_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_sdpa_dk"),
        &k_f.grad().expect("dk").to_vec_f32()?,
        &k_r.grad().expect("dk_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert_parity(
        &format!("{label}:fused_sdpa_dv"),
        &v_f.grad().expect("dv").to_vec_f32()?,
        &v_r.grad().expect("dv_r").to_vec_f32()?,
        ParityTolerance::BF16_TRAIN,
    )?;

    Ok(())
}

#[test]
fn test_should_pass_full_autograd_and_higher_order_parity_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_core_autograd_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_full_autograd_and_higher_order_parity_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_core_autograd_suite(&dev, "metal")
}
