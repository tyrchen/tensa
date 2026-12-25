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

    // 9e. Zero-transpose BSHD FlashAttention (CPU fused & Metal 4 NAX) across D=32/64/128,
    // aligned & unaligned sequence lengths, causal & non-causal.
    for &(b, s, h, d, is_causal) in &[
        (2_usize, 37_usize, 2_usize, 32_usize, true),
        (2, 64, 2, 32, false),
        (2, 64, 2, 64, true),
        (1, 37, 2, 128, false),
    ] {
        let n = b * s * h * d;
        let qv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).sin() * 0.4).collect();
        let kv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.047).cos() * 0.4).collect();
        let vv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.061).sin() * 0.4).collect();
        let dov: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.019).cos() * 0.3).collect();

        let qf = Variable::param(Tensor::from_slice_f32(dev, &qv, [b, s, h, d])?);
        let kf = Variable::param(Tensor::from_slice_f32(dev, &kv, [b, s, h, d])?);
        let vf = Variable::param(Tensor::from_slice_f32(dev, &vv, [b, s, h, d])?);
        let of = tensa_autograd::sdpa_bshd(&qf, &kf, &vf, None, is_causal, None)?;
        of.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, h, d])?)?;

        // Unfused reference in [B, H, S, D]
        let qr = Variable::param(Tensor::from_slice_f32(dev, &qv, [b, s, h, d])?);
        let kr = Variable::param(Tensor::from_slice_f32(dev, &kv, [b, s, h, d])?);
        let vr = Variable::param(Tensor::from_slice_f32(dev, &vv, [b, s, h, d])?);
        let qh = qr.transpose(1, 2)?;
        let kh = kr.transpose(1, 2)?;
        let vh = vr.transpose(1, 2)?;
        let sc = 1.0 / (d as f32).sqrt();
        let mut scores = qh.matmul_transposed(&kh, false, true)?.mul_scalar(sc)?;
        if is_causal {
            let mask = Tensor::ones(dev, [s, s], DType::F32)?.triu(1)?;
            scores = scores.masked_fill(&mask, -1e9)?;
        }
        let or = scores.softmax(-1)?.matmul(&vh)?.transpose(1, 2)?;
        or.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, h, d])?)?;

        let tag = format!("{label}:sdpa_bshd_s{s}_d{d}_c{is_causal}");
        let sdpa_tol = ParityTolerance {
            max_abs_err: 1e-4,
            min_cosine_sim: 0.999_99,
            max_relative_l2: Some(1e-4),
        };
        assert_parity(
            &format!("{tag}_o"),
            &of.data().to_vec_f32()?,
            &or.data().to_vec_f32()?,
            sdpa_tol,
        )?;
        assert_parity(
            &format!("{tag}_dq"),
            &qf.grad().expect("dq").to_vec_f32()?,
            &qr.grad().expect("dq_r").to_vec_f32()?,
            sdpa_tol,
        )?;
        assert_parity(
            &format!("{tag}_dk"),
            &kf.grad().expect("dk").to_vec_f32()?,
            &kr.grad().expect("dk_r").to_vec_f32()?,
            sdpa_tol,
        )?;
        assert_parity(
            &format!("{tag}_dv"),
            &vf.grad().expect("dv").to_vec_f32()?,
            &vr.grad().expect("dv_r").to_vec_f32()?,
            sdpa_tol,
        )?;

        if dev.prim_ops().has_sdpa_bshd_nax(d) {
            let qt = Tensor::from_slice_f32(dev, &qv, [b, s, h, d])?;
            let kt = Tensor::from_slice_f32(dev, &kv, [b, s, h, d])?;
            let vt = Tensor::from_slice_f32(dev, &vv, [b, s, h, d])?;
            let dot = Tensor::from_slice_f32(dev, &dov, [b, s, h, d])?;
            let (onax, lse) = Tensor::sdpa_bshd_nax_fwd(&qt, &kt, &vt, is_causal, sc)?;
            let (dqn, dkn, dvn) =
                Tensor::sdpa_bshd_nax_bwd(&qt, &kt, &vt, &onax, &dot, &lse, is_causal, sc)?;
            assert_parity(
                &format!("{tag}_nax_o"),
                &onax.to_vec_f32()?,
                &or.data().to_vec_f32()?,
                sdpa_tol,
            )?;
            assert_parity(
                &format!("{tag}_nax_dq"),
                &dqn.to_vec_f32()?,
                &qr.grad().expect("dq_r").to_vec_f32()?,
                sdpa_tol,
            )?;
            assert_parity(
                &format!("{tag}_nax_dk"),
                &dkn.to_vec_f32()?,
                &kr.grad().expect("dk_r").to_vec_f32()?,
                sdpa_tol,
            )?;
            assert_parity(
                &format!("{tag}_nax_dv"),
                &dvn.to_vec_f32()?,
                &vr.grad().expect("dv_r").to_vec_f32()?,
                sdpa_tol,
            )?;
        }
    }

    // 9f. Fused P7 super-ops (`mha_qkv_sdpa`, `swiglu_mlp`, `gelu_mlp_bias`) vs unfused
    // references, exercising `matmul_add_inplace` (beta=1.0) and `linear_nt_bias_gelu` on both
    // aligned (64x64) and unaligned shapes.
    {
        let tol = ParityTolerance {
            max_abs_err: 1e-4,
            min_cosine_sim: 0.999_99,
            max_relative_l2: Some(1e-4),
        };
        let (b, s, d, h, mlp) = (2_usize, 32_usize, 64_usize, 2_usize, 96_usize);
        let xv: Vec<f32> = (0..b * s * d)
            .map(|i| ((i as f32) * 0.037).sin() * 0.3)
            .collect();
        let wqv: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.053).cos() * 0.15)
            .collect();
        let wkv: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.067).sin() * 0.15)
            .collect();
        let wvv: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.079).cos() * 0.15)
            .collect();
        let bqv: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.11).sin() * 0.1).collect();
        let bkv: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13).cos() * 0.1).collect();
        let bvv: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).sin() * 0.1).collect();
        let dov: Vec<f32> = (0..b * s * d)
            .map(|i| ((i as f32) * 0.029).cos() * 0.3)
            .collect();

        let xf = Variable::param(Tensor::from_slice_f32(dev, &xv, [b, s, d])?);
        let wqf = Variable::param(Tensor::from_slice_f32(dev, &wqv, [d, d])?);
        let wkf = Variable::param(Tensor::from_slice_f32(dev, &wkv, [d, d])?);
        let wvf = Variable::param(Tensor::from_slice_f32(dev, &wvv, [d, d])?);
        let bqf = Variable::param(Tensor::from_slice_f32(dev, &bqv, [d])?);
        let bkf = Variable::param(Tensor::from_slice_f32(dev, &bkv, [d])?);
        let bvf = Variable::param(Tensor::from_slice_f32(dev, &bvv, [d])?);
        let yf = tensa_autograd::mha_qkv_sdpa(
            &xf,
            &wqf,
            Some(&bqf),
            &wkf,
            Some(&bkf),
            &wvf,
            Some(&bvf),
            h,
            true,
        )?;
        yf.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, d])?)?;

        let xr = Variable::param(Tensor::from_slice_f32(dev, &xv, [b, s, d])?);
        let wqr = Variable::param(Tensor::from_slice_f32(dev, &wqv, [d, d])?);
        let wkr = Variable::param(Tensor::from_slice_f32(dev, &wkv, [d, d])?);
        let wvr = Variable::param(Tensor::from_slice_f32(dev, &wvv, [d, d])?);
        let bqr = Variable::param(Tensor::from_slice_f32(dev, &bqv, [d])?);
        let bkr = Variable::param(Tensor::from_slice_f32(dev, &bkv, [d])?);
        let bvr = Variable::param(Tensor::from_slice_f32(dev, &bvv, [d])?);
        let qr = xr.linear(&wqr, Some(&bqr))?.reshape([b, s, h, d / h])?;
        let kr = xr.linear(&wkr, Some(&bkr))?.reshape([b, s, h, d / h])?;
        let vr = xr.linear(&wvr, Some(&bvr))?.reshape([b, s, h, d / h])?;
        let yr = tensa_autograd::sdpa_bshd(&qr, &kr, &vr, None, true, None)?.reshape([b, s, d])?;
        yr.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, d])?)?;

        assert_parity(
            &format!("{label}:mha_qkv_y"),
            &yf.data().to_vec_f32()?,
            &yr.data().to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:mha_qkv_dx"),
            &xf.grad().expect("dx").to_vec_f32()?,
            &xr.grad().expect("dx_r").to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:mha_qkv_dwq"),
            &wqf.grad().expect("dwq").to_vec_f32()?,
            &wqr.grad().expect("dwq_r").to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:mha_qkv_dbv"),
            &bvf.grad().expect("dbv").to_vec_f32()?,
            &bvr.grad().expect("dbv_r").to_vec_f32()?,
            tol,
        )?;

        // SwiGLU MLP + GeLU Bias MLP
        let w1v: Vec<f32> = (0..mlp * d)
            .map(|i| ((i as f32) * 0.041).sin() * 0.15)
            .collect();
        let w2v: Vec<f32> = (0..mlp * d)
            .map(|i| ((i as f32) * 0.059).cos() * 0.15)
            .collect();
        let wdv: Vec<f32> = (0..d * mlp)
            .map(|i| ((i as f32) * 0.071).sin() * 0.15)
            .collect();
        let b1v: Vec<f32> = (0..mlp).map(|i| ((i as f32) * 0.19).cos() * 0.1).collect();

        let sxf = Variable::param(Tensor::from_slice_f32(dev, &xv, [b, s, d])?);
        let swg = Variable::param(Tensor::from_slice_f32(dev, &w1v, [mlp, d])?);
        let swu = Variable::param(Tensor::from_slice_f32(dev, &w2v, [mlp, d])?);
        let swd = Variable::param(Tensor::from_slice_f32(dev, &wdv, [d, mlp])?);
        let syf = tensa_autograd::swiglu_mlp(&sxf, &swg, &swu, &swd)?;
        syf.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, d])?)?;

        let sxr = Variable::param(Tensor::from_slice_f32(dev, &xv, [b, s, d])?);
        let swgr = Variable::param(Tensor::from_slice_f32(dev, &w1v, [mlp, d])?);
        let swur = Variable::param(Tensor::from_slice_f32(dev, &w2v, [mlp, d])?);
        let swdr = Variable::param(Tensor::from_slice_f32(dev, &wdv, [d, mlp])?);
        let syr = tensa_autograd::swiglu(&sxr.linear(&swgr, None)?, &sxr.linear(&swur, None)?)?
            .linear(&swdr, None)?;
        syr.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, d])?)?;

        assert_parity(
            &format!("{label}:swiglu_mlp_dx"),
            &sxf.grad().expect("dx").to_vec_f32()?,
            &sxr.grad().expect("dx_r").to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:swiglu_mlp_dwg"),
            &swg.grad().expect("dwg").to_vec_f32()?,
            &swgr.grad().expect("dwg_r").to_vec_f32()?,
            tol,
        )?;

        let gxf = Variable::param(Tensor::from_slice_f32(dev, &xv, [b, s, d])?);
        let gw1 = Variable::param(Tensor::from_slice_f32(dev, &w1v, [mlp, d])?);
        let gb1 = Variable::param(Tensor::from_slice_f32(dev, &b1v, [mlp])?);
        let gw2 = Variable::param(Tensor::from_slice_f32(dev, &wdv, [d, mlp])?);
        let gb2 = Variable::param(Tensor::from_slice_f32(dev, &bqv, [d])?);
        let gyf = tensa_autograd::gelu_mlp_bias(&gxf, &gw1, &gb1, &gw2, &gb2)?;
        gyf.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, d])?)?;

        let gxr = Variable::param(Tensor::from_slice_f32(dev, &xv, [b, s, d])?);
        let gw1r = Variable::param(Tensor::from_slice_f32(dev, &w1v, [mlp, d])?);
        let gb1r = Variable::param(Tensor::from_slice_f32(dev, &b1v, [mlp])?);
        let gw2r = Variable::param(Tensor::from_slice_f32(dev, &wdv, [d, mlp])?);
        let gb2r = Variable::param(Tensor::from_slice_f32(dev, &bqv, [d])?);
        let gyr = gxr
            .linear(&gw1r, Some(&gb1r))?
            .gelu()?
            .linear(&gw2r, Some(&gb2r))?;
        gyr.backward_with_grad(Tensor::from_slice_f32(dev, &dov, [b, s, d])?)?;

        assert_parity(
            &format!("{label}:gelu_mlp_y"),
            &gyf.data().to_vec_f32()?,
            &gyr.data().to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:gelu_mlp_dx"),
            &gxf.grad().expect("dx").to_vec_f32()?,
            &gxr.grad().expect("dx_r").to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:gelu_mlp_dw1"),
            &gw1.grad().expect("dw1").to_vec_f32()?,
            &gw1r.grad().expect("dw1_r").to_vec_f32()?,
            tol,
        )?;

        // 9g. Fused `conv1d_gelu_btc` vs unfused `conv1d().gelu().transpose(1, 2)`.
        let (cb, ci, co, cl, ck) = (3_usize, 16_usize, 24_usize, 21_usize, 3_usize);
        let cfg = tensa_autograd::Conv1dConfig {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let cxv: Vec<f32> = (0..cb * ci * cl)
            .map(|i| ((i as f32) * 0.041).sin() * 0.4)
            .collect();
        let cwv: Vec<f32> = (0..co * ci * ck)
            .map(|i| ((i as f32) * 0.059).cos() * 0.2)
            .collect();
        let cbv: Vec<f32> = (0..co).map(|i| ((i as f32) * 0.09).sin() * 0.1).collect();
        let cxf = Variable::param(Tensor::from_slice_f32(dev, &cxv, [cb, ci, cl])?);
        let cwf = Variable::param(Tensor::from_slice_f32(dev, &cwv, [co, ci, ck])?);
        let cbf = Variable::param(Tensor::from_slice_f32(dev, &cbv, [co])?);
        let cyf = tensa_autograd::conv1d_gelu_btc(&cxf, &cwf, Some(&cbf), cfg)?;
        let dout_v: Vec<f32> = (0..cyf.numel())
            .map(|i| ((i as f32) * 0.029).cos() * 0.3)
            .collect();
        let dout_t = Tensor::from_slice_f32(dev, &dout_v, cyf.dims().to_vec())?;
        cyf.backward_with_grad(dout_t.clone())?;

        let cxr = Variable::param(Tensor::from_slice_f32(dev, &cxv, [cb, ci, cl])?);
        let cwr = Variable::param(Tensor::from_slice_f32(dev, &cwv, [co, ci, ck])?);
        let cbr = Variable::param(Tensor::from_slice_f32(dev, &cbv, [co])?);
        let cyr = tensa_autograd::conv1d(&cxr, &cwr, Some(&cbr), cfg)?
            .gelu()?
            .transpose(1, 2)?
            .contiguous()?;
        cyr.backward_with_grad(dout_t)?;

        assert_parity(
            &format!("{label}:conv1d_gelu_btc_y"),
            &cyf.data().to_vec_f32()?,
            &cyr.data().to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:conv1d_gelu_btc_dx"),
            &cxf.grad().expect("dx").to_vec_f32()?,
            &cxr.grad().expect("dx_r").to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:conv1d_gelu_btc_dw"),
            &cwf.grad().expect("dw").to_vec_f32()?,
            &cwr.grad().expect("dw_r").to_vec_f32()?,
            tol,
        )?;
        assert_parity(
            &format!("{label}:conv1d_gelu_btc_db"),
            &cbf.grad().expect("db").to_vec_f32()?,
            &cbr.grad().expect("db_r").to_vec_f32()?,
            tol,
        )?;
    }

    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "paired A/B microbenchmark for Metal 4 NAX FlashAttention vs strided BMM"]
fn test_bench_sdpa_bshd_nax_vs_bmm_strided_on_metal() -> Result<()> {
    use std::time::Instant;
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    assert!(dev.prim_ops().has_sdpa_bshd_nax(32));
    assert!(dev.prim_ops().has_sdpa_bshd_nax(64));
    assert!(dev.prim_ops().has_sdpa_bshd_nax(128));
    for &(b, s, h, d, is_causal) in &[
        (8_usize, 64_usize, 8_usize, 32_usize, false),
        (4, 128, 8, 32, true),
        (4, 256, 8, 64, true),
        (4, 512, 8, 64, true),
        (2, 1024, 8, 128, true),
    ] {
        let q = Tensor::randn(&dev, [b, s, h, d])?;
        let k = Tensor::randn(&dev, [b, s, h, d])?;
        let v = Tensor::randn(&dev, [b, s, h, d])?;
        let dout = Tensor::randn(&dev, [b, s, h, d])?;
        let sc = 1.0 / (d as f32).sqrt();
        let q_bhr = (s * h * d, d, h * d);
        let s_bhr = (h * s * s, s * s, s);
        let iters = if s <= 128 { 40 } else { 15 };

        // Warmup both
        for _ in 0..3 {
            let (o, lse) = Tensor::sdpa_bshd_nax_fwd(&q, &k, &v, is_causal, sc)?;
            let _ = Tensor::sdpa_bshd_nax_bwd(&q, &k, &v, &o, &dout, &lse, is_causal, sc)?;
            let sc_t = q.bmm_strided(
                &k,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                d,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                sc,
            )?;
            let pr = sc_t.causal_softmax(is_causal)?;
            let _ = pr.bmm_strided(
                &v,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                false,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            let _ = pr.bmm_strided(
                &dout,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                true,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            let dp = dout.bmm_strided(
                &v,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                d,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                1.0,
            )?;
            let ds = Tensor::softmax_bwd(&dp, &pr, sc)?;
            let _ = ds.bmm_strided(
                &k,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                false,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            let _ = ds.bmm_strided(
                &q,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                true,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            dev.flush()?;
        }

        let t0 = Instant::now();
        for _ in 0..iters {
            let (o, lse) = Tensor::sdpa_bshd_nax_fwd(&q, &k, &v, is_causal, sc)?;
            let _ = Tensor::sdpa_bshd_nax_bwd(&q, &k, &v, &o, &dout, &lse, is_causal, sc)?;
            dev.flush()?;
        }
        let nax_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            let sc_t = q.bmm_strided(
                &k,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                d,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                sc,
            )?;
            let pr = sc_t.causal_softmax(is_causal)?;
            let _ = pr.bmm_strided(
                &v,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                false,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            let _ = pr.bmm_strided(
                &dout,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                true,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            let dp = dout.bmm_strided(
                &v,
                [b, h, s, s],
                b,
                h,
                s,
                s,
                d,
                false,
                true,
                q_bhr,
                q_bhr,
                s_bhr,
                1.0,
            )?;
            let ds = Tensor::softmax_bwd(&dp, &pr, sc)?;
            let _ = ds.bmm_strided(
                &k,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                false,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            let _ = ds.bmm_strided(
                &q,
                [b, s, h, d],
                b,
                h,
                s,
                d,
                s,
                true,
                false,
                s_bhr,
                q_bhr,
                q_bhr,
                1.0,
            )?;
            dev.flush()?;
        }
        let bmm_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        eprintln!(
            "B={b} S={s:4} H={h} D={d:3} causal={is_causal:5} | NAX_FA2={nax_ms:6.3} ms | \
             BMM_STRIDED={bmm_ms:6.3} ms | speedup={:.2}x",
            bmm_ms / nax_ms
        );
    }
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
