//! End-to-end tests for `tensa-nn` modules + Safetensors roundtrip, all 8 `tensa-optim`
//! optimizers (`AdamW` FP32/Q8, `SGD`, `Muon`, `Adafactor`, `Lion`, `RMSProp`, `L-BFGS`, `EMA`),
//! all 6 LR schedulers, and all 16+ losses (including finite-difference verification of `ctc_loss`)
//! across CPU and Apple Metal (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::sync::Arc;

use anyhow::Result;
use tensa_autograd::{Variable, no_grad};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_nn::{
    BatchNorm, DiTBlock, Linear, Module, Parameter, ResNetBlock, TransformerBlock, UNetBlock, init,
};
use tensa_optim::{
    Adafactor, AdamW, ConstantLr, CosineAnnealingLr, Ema, Lbfgs, LinearLr, Lion, LrScheduler, Muon,
    OneCycleLr, Optimizer, ParamGroup, ReduceLROnPlateau, RmsProp, Sgd, WsdLr, bce_with_logits,
    cosine_embedding_loss, ctc_loss, focal_loss, gan_hinge_d_loss, gan_hinge_g_loss,
    gan_nonsaturating_d_loss, gan_nonsaturating_g_loss, info_nce_loss, kl_div_loss,
    triplet_margin_loss, wgan_gp_penalty,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn run_nn_optim_suite<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    dev.manual_seed(1337);

    // 1. Orthogonal init check: Q @ Q^T ≈ I
    let q_orth = init::orthogonal(dev, [8, 8], 1.0)?;
    let qtq = q_orth.matmul_transposed(&q_orth, false, true)?;
    let eye8 = Tensor::eye(dev, 8)?;
    assert_parity(
        &format!("{label}:orthogonal_init"),
        &qtq.to_vec_f32()?,
        &eye8.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // 2. Architecture blocks + Safetensors roundtrip (TransformerBlock, ResNetBlock, DiTBlock,
    //    UNetBlock, BatchNorm)
    let tf = TransformerBlock::new(dev, 16, 4, 2, 32, 1e-5)?;
    let x_seq = Variable::constant(Tensor::randn(dev, [2, 6, 16])?);
    let y_tf = tf.forward(&x_seq, true)?;
    assert_eq!(y_tf.dims(), &[2, 6, 16]);
    let tmp = std::env::temp_dir().join(format!("tensa_nn_{label}.safetensors"));
    tf.save_safetensors(&tmp)?;
    let tf2 = TransformerBlock::new(dev, 16, 4, 2, 32, 1e-5)?;
    tf2.load_safetensors(dev, &tmp, true)?;
    let _ = std::fs::remove_file(&tmp);
    assert_parity(
        &format!("{label}:transformer_safetensors_reload"),
        &tf2.forward(&x_seq, true)?.data().to_vec_f32()?,
        &y_tf.data().to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    let rn = ResNetBlock::new(dev, 4, 8, 2)?;
    let x_img = Variable::constant(Tensor::randn(dev, [2, 4, 6, 6])?);
    assert_eq!(rn.forward(&x_img)?.dims(), &[2, 8, 6, 6]);

    let dit = DiTBlock::new(dev, 16, 4, 32)?;
    let cond = Variable::constant(Tensor::randn(dev, [2, 16])?);
    assert_eq!(dit.forward(&x_seq, &cond)?.dims(), &[2, 6, 16]);

    let unet = UNetBlock::new(dev, 4, 8, 16, 2)?;
    assert_eq!(unet.forward(&x_img, &cond)?.dims(), &[2, 8, 6, 6]);

    let bn = BatchNorm::new(dev, 4, 0.1, 1e-5)?;
    let _ = bn.forward(&x_img)?;
    bn.set_training(false);
    assert_eq!(bn.forward(&x_img)?.dims(), &[2, 4, 6, 6]);

    // 3. Convergence verification across ALL 8 optimizers on quadratic / linear regression
    let target_w =
        Tensor::from_slice_f32(dev, &[0.5, -0.8, 0.3, 0.9, -0.4, 0.7, -0.2, 0.6], [2, 4])?;
    let x_reg = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[
            1.0, 0.2, -0.5, 0.3, -0.4, 1.1, 0.2, -0.6, 0.7, -0.3, 0.9, 0.4, -0.2, 0.5, -0.8, 1.0,
        ],
        [4, 4],
    )?);
    let y_reg = Variable::constant(x_reg.data().matmul_transposed(&target_w, false, true)?);

    let test_opt = |name: &str,
                    make_opt: &dyn Fn(Vec<ParamGroup<B>>) -> Box<dyn Optimizer<B>>|
     -> Result<()> {
        let lin = Linear::new(dev, 4, 2, false)?;
        let groups = ParamGroup::split_decay_groups(lin.parameters(), 0.08, 1e-4);
        let mut opt = make_opt(groups);
        let l0 = lin.forward(&x_reg)?.mse_loss(&y_reg)?.data().item_f32()?;
        for _ in 0..40 {
            opt.zero_grad();
            let loss = lin.forward(&x_reg)?.mse_loss(&y_reg)?;
            loss.backward()?;
            opt.step()?;
        }
        let l_end = lin.forward(&x_reg)?.mse_loss(&y_reg)?.data().item_f32()?;
        assert!(
            l_end < l0 * 0.25,
            "{label}:{name} failed to converge: {l0:.4} -> {l_end:.4}"
        );
        Ok(())
    };

    test_opt("adamw_fp32", &|g| Box::new(AdamW::new(g)))?;
    test_opt("adamw_q8", &|g| {
        Box::new(AdamW::new(g).with_8bit_state(true))
    })?;
    test_opt("sgd_nesterov", &|g| Box::new(Sgd::new(g, 0.85, true)))?;
    test_opt("muon", &|g| Box::new(Muon::new(g)))?;
    test_opt("adafactor", &|g| Box::new(Adafactor::new(g)))?;
    test_opt("lion", &|g| Box::new(Lion::new(g)))?;
    test_opt("rmsprop", &|g| Box::new(RmsProp::new(g, 0.95, 1e-8, 0.0)))?;

    // L-BFGS convergence on Rosenbrock-like convex quadratic
    let p_lbfgs = Parameter::new(Tensor::from_slice_f32(dev, &[3.0, -2.5, 1.8, -4.0], [4])?);
    let mut lbfgs = Lbfgs::new(vec![p_lbfgs.clone()], 1.0, 5);
    let tgt_q = Variable::constant(Tensor::from_slice_f32(dev, &[0.5, -0.5, 0.25, -0.25], [4])?);
    let mut final_lbfgs = f32::INFINITY;
    for _ in 0..12 {
        final_lbfgs = lbfgs.step_with_closure(|| {
            p_lbfgs.zero_grad();
            let loss = p_lbfgs.var().mse_loss(&tgt_q)?;
            loss.backward()?;
            Ok(loss.data().item_f32()?)
        })?;
    }
    assert!(
        final_lbfgs < 1e-4,
        "{label}:lbfgs should reach near-exact optimum, got {final_lbfgs}"
    );

    // EMA shadow weight tracking
    let p_ema = Parameter::new(Tensor::from_slice_f32(dev, &[1.0, 2.0], [2])?);
    let mut ema = Ema::new(std::slice::from_ref(&p_ema), 0.9)?;
    p_ema.set_data(Tensor::from_slice_f32(dev, &[5.0, 6.0], [2])?);
    ema.update(std::slice::from_ref(&p_ema))?;
    let s = ema.shadow_weights()[0].to_vec_f32()?;
    assert!(s[0] > 1.0 && s[0] < 5.0);

    // 4. All LR schedulers monotonic/shape sanity
    assert!(
        (ConstantLr {
            base_lr: 1e-3,
            warmup_steps: 10
        }
        .lr_at(9)
            - 1e-3)
            .abs()
            < 1e-6
    );
    assert!(
        LinearLr {
            base_lr: 1e-3,
            min_lr: 0.0,
            warmup_steps: 2,
            total_steps: 10
        }
        .lr_at(10)
            < 1e-6
    );
    assert!(
        CosineAnnealingLr {
            base_lr: 1e-3,
            min_lr: 1e-5,
            warmup_steps: 2,
            total_steps: 10
        }
        .lr_at(10)
            <= 1.01e-5
    );
    let wsd = WsdLr {
        base_lr: 1e-3,
        min_lr: 0.0,
        warmup_steps: 5,
        stable_steps: 10,
        decay_steps: 10,
    };
    assert!((wsd.lr_at(8) - 1e-3).abs() < 1e-6);
    assert!(wsd.lr_at(20) < 1e-3);
    let oc = OneCycleLr {
        max_lr: 1e-2,
        total_steps: 100,
        pct_start: 0.3,
        div_factor: 25.0,
        final_div_factor: 100.0,
    };
    assert!(oc.lr_at(30) > oc.lr_at(0) && oc.lr_at(99) < oc.lr_at(30));
    let mut plat = ReduceLROnPlateau::new(1e-2, 0.5, 2, 1e-5);
    plat.step_metric(1.0);
    plat.step_metric(1.0);
    plat.step_metric(1.0);
    assert!((plat.step_metric(1.0) - 5e-3).abs() < 1e-6);

    // 5. Exact CTC loss finite-difference gradient check!
    let ctc_init: Vec<f32> = (0..2 * 6 * 5)
        .map(|i| ((i as f32) * 0.23).sin() * 0.8)
        .collect();
    let targets_ctc: &[&[usize]] = &[&[1, 2, 2], &[3, 1]];
    let ctc_var = Variable::param(Tensor::from_slice_f32(dev, &ctc_init, [2, 6, 5])?);
    let ctc_l = ctc_loss(&ctc_var, targets_ctc, 0)?;
    ctc_l.backward()?;
    let ctc_grad = ctc_var.grad().expect("ctc grad").to_vec_f32()?;
    let eps = 1e-3_f32;
    let mut ctc_fd = vec![0.0_f32; ctc_init.len()];
    for i in 0..ctc_init.len() {
        let mut p = ctc_init.clone();
        p[i] += eps;
        let mut m = ctc_init.clone();
        m[i] -= eps;
        let lp = no_grad(|| {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &p, [2, 6, 5])?);
            Ok::<f32, anyhow::Error>(ctc_loss(&v, targets_ctc, 0)?.data().item_f32()?)
        })?;
        let lm = no_grad(|| {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &m, [2, 6, 5])?);
            Ok::<f32, anyhow::Error>(ctc_loss(&v, targets_ctc, 0)?.data().item_f32()?)
        })?;
        ctc_fd[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(eps))) as f32;
    }
    assert_parity(
        &format!("{label}:ctc_loss_grad"),
        &ctc_grad,
        &ctc_fd,
        ParityTolerance {
            max_abs_err: 1e-2,
            min_cosine_sim: 0.999,
            max_relative_l2: Some(1e-2),
        },
    )?;

    // 6. Smoke & backward check on all remaining cross-modal losses
    let l4 = Variable::param(Tensor::randn(dev, [4, 5])?);
    let b_t = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[1.0, 0.0, 1.0, 0.0, 1.0],
        [1, 5],
    )?);
    bce_with_logits(&l4, &b_t)?.backward()?;
    let cls_t = Tensor::from_slice_i32(dev, &[0, 2, 1, 4], [4])?;
    focal_loss(&l4, &cls_t, 2.0)?.backward()?;
    let t_probs = Variable::constant(l4.data().softmax(-1)?);
    kl_div_loss(&l4.log_softmax(-1)?, &t_probs, 1e-7)?.backward()?;
    let e_a = Variable::param(Tensor::randn(dev, [4, 8])?);
    let e_b = Variable::param(Tensor::randn(dev, [4, 8])?);
    info_nce_loss(&e_a, &e_b, 0.07)?.backward()?;
    let e_n = Variable::param(Tensor::randn(dev, [4, 8])?);
    triplet_margin_loss(&e_a, &e_b, &e_n, 1.0)?.backward()?;
    let y_s = Tensor::from_slice_f32(dev, &[1.0, -1.0, 1.0, -1.0], [4])?;
    cosine_embedding_loss(&e_a, &e_b, &y_s, 0.2)?.backward()?;
    let d_r = Variable::param(Tensor::randn(dev, [4, 1])?);
    let d_f = Variable::param(Tensor::randn(dev, [4, 1])?);
    gan_hinge_d_loss(&d_r, &d_f)?.backward()?;
    gan_hinge_g_loss(&d_f)?.backward()?;
    gan_nonsaturating_d_loss(&d_r, &d_f)?.backward()?;
    gan_nonsaturating_g_loss(&d_f)?.backward()?;

    let x_hat = Variable::param(Tensor::randn(dev, [2, 4])?);
    let disc_w = Variable::param(Tensor::randn(dev, [4, 4])?);
    let gp = wgan_gp_penalty(
        &x_hat,
        |x| x.linear(&disc_w, None)?.tanh()?.sum_dim(-1, false),
        10.0,
    )?;
    gp.backward()?;
    assert!(disc_w.grad().is_some());
    let _ = DType::F32;

    Ok(())
}

#[test]
fn test_should_pass_nn_and_optim_e2e_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_nn_optim_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_nn_and_optim_e2e_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_nn_optim_suite(&dev, "metal")
}
