//! Strictly orthogonal, deterministic, zero-network E2E test suite for:
//! 1. `tensa-optim`: all 9 optimizers (`AdamW` FP32, `AdamW` Q8, `Sgd`, `Muon`, `Adafactor`,
//!    `Lion`, `RmsProp`, `Lbfgs`, `Ema`), `clip_grad_norm`, `zero_grad`, checkpoint continuation,
//!    and all 6 LR schedulers (`ConstantLr`, `LinearLr`, `CosineAnnealingLr`, `WsdLr`,
//!    `OneCycleLr`, `ReduceLROnPlateau`).
//! 2. `tensa-nn`: `Linear`, `Embedding`, `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d`,
//!    `LayerNorm`, `RmsNorm`, `GroupNorm`, `BatchNorm`, `MultiheadAttention` (MHA & GQA),
//!    `TransformerBlock`, `ResNetBlock`, `DiTBlock`, `UNetBlock` forward + backward non-zero finite
//!    gradients + Safetensors `StateDict` 1:1 roundtrip parity.
//! 3. `tensa-import`: PyTorch `torch.export` ATen Core IR graphs (MLP + residual skip, CNN 1D/2D +
//!    pooling, Attention/LayerNorm/RMSNorm, SiLU/GELU/Softmax/Reduction/Reshape/Transpose/Permute/
//!    Narrow/Cat/Elementwise/Matmul/Dropout) forward parity, multi-step training, Safetensors
//!    roundtrip, AND rejection of malformed JSON, unknown ATen ops, dangling inputs, shape
//!    mismatches, and cyclic graphs.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Variable, adaptive_avg_pool2d, avg_pool2d, conv1d, conv2d,
    layer_norm, max_pool2d, rms_norm, sdpa_general,
};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_import::{
    AttrValue, ExportedInput, ExportedNode, ExportedParam, ExportedProgram, ImportError,
    ImportedModule, NodeArg,
};
use tensa_nn::{
    BatchNorm, Conv1d, Conv2d, ConvTranspose1d, ConvTranspose2d, DiTBlock, Embedding, GroupNorm,
    LayerNorm, Linear, Module, MultiheadAttention, Parameter, ResNetBlock, RmsNorm,
    TransformerBlock, UNetBlock, join_prefix,
};
use tensa_optim::{
    Adafactor, AdamW, ConstantLr, CosineAnnealingLr, Ema, Lbfgs, LinearLr, Lion, LrScheduler, Muon,
    OneCycleLr, Optimizer, ParamGroup, ReduceLROnPlateau, RmsProp, Sgd, WsdLr, clip_grad_norm,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn cpu_device() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn metal_device() -> Result<Device<tensa_metal::MetalContext>> {
    Ok(Device::new(Arc::new(tensa_metal::MetalContext::new()?))?)
}

fn assert_allclose(label: &str, got: &[f32], want: &[f32], atol: f32) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        want.len()
    );
    let mut max_diff = 0.0_f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}[{i}]: non-finite value got={g} want={w}"
        );
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    assert!(
        max_diff <= atol,
        "{label}: max_abs_diff={max_diff:.6e} > atol={atol:.6e}"
    );
}

fn assert_nonzero_finite_grad<B: PrimBackend>(label: &str, g: Option<Tensor<B>>) -> Result<()> {
    let t = g.ok_or_else(|| format!("{label}: missing gradient"))?;
    let vals = t.to_vec_f32()?;
    assert!(!vals.is_empty(), "{label}: empty gradient");
    let mut max_abs = 0.0_f32;
    for &v in &vals {
        assert!(v.is_finite(), "{label}: non-finite grad value {v}");
        max_abs = max_abs.max(v.abs());
    }
    assert!(
        max_abs > 1e-8,
        "{label}: gradient is identically zero (max_abs={max_abs})"
    );
    Ok(())
}

fn assert_all_module_grads_nonzero<B: PrimBackend, M: Module<B>>(label: &str, m: &M) -> Result<()> {
    let mut named = BTreeMap::new();
    m.named_parameters("", &mut named);
    assert!(!named.is_empty(), "{label}: module has no parameters");
    for (k, p) in named {
        if !p.requires_grad() {
            continue;
        }
        // In softmax attention without post-bias RoPE, adding a constant key bias `b_k` shifts
        // all logits for query `i` by `q_i · b_k`, which cancels identically in softmax; thus
        // `dL / d(k_proj.bias) == 0` mathematically (up to FP32 rounding).
        if k.ends_with("k_proj.bias") {
            let g = p
                .grad()
                .ok_or_else(|| format!("{label}.{k}: missing gradient"))?;
            let vals = g.to_vec_f32()?;
            assert!(
                vals.iter().all(|v| v.is_finite() && v.abs() < 1e-5),
                "{label}.{k}: softmax shift-invariance requires near-zero finite grad"
            );
            continue;
        }
        assert_nonzero_finite_grad(&format!("{label}.{k}"), p.grad())?;
    }
    Ok(())
}

/// Deterministic 2-layer nonlinear MLP for optimizer convergence tests (`4 -> 8 -> 2`).
#[derive(Debug)]
struct TinyMlp<B: PrimBackend> {
    fc1: Linear<B>,
    fc2: Linear<B>,
}

impl<B: PrimBackend> TinyMlp<B> {
    fn new(dev: &Device<B>) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new(dev, 4, 8, true)?,
            fc2: Linear::new(dev, 8, 2, true)?,
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(self.fc2.forward(&self.fc1.forward(x)?.silu()?)?)
    }
}

impl<B: PrimBackend> Module<B> for TinyMlp<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc1.named_parameters(&join_prefix(prefix, "fc1"), out);
        self.fc2.named_parameters(&join_prefix(prefix, "fc2"), out);
    }
}

fn nonlinear_regression_dataset<B: PrimBackend>(
    dev: &Device<B>,
) -> Result<(Variable<B>, Variable<B>)> {
    let n = 12;
    let mut xv = Vec::with_capacity(n * 4);
    let mut yv = Vec::with_capacity(n * 2);
    for i in 0..n {
        let t = (i as f32) * 0.45 - 2.2;
        let x0 = t.sin();
        let x1 = (t * 0.7).cos();
        let x2 = (t * 1.3).sin() * 0.8;
        let x3 = (t * 0.5).cos() * 0.9;
        xv.extend_from_slice(&[x0, x1, x2, x3]);
        // Smooth nonlinear target
        let y0 = (x0 + 0.6 * x1).sin() + 0.35 * x2 * x2 - 0.2 * x3;
        let y1 = (x2 - 0.5 * x3).cos() - 0.4 * x0 * x1 + 0.15 * x0;
        yv.extend_from_slice(&[y0, y1]);
    }
    let x = Variable::constant(Tensor::from_slice_f32(dev, &xv, [n, 4])?);
    let y = Variable::constant(Tensor::from_slice_f32(dev, &yv, [n, 2])?);
    Ok((x, y))
}

// ================================================================================================
// Pillar A: All 9 Optimizers, Grad Clipping, Checkpoint Continuation & All 6 LR Schedulers
// ================================================================================================

#[test]
fn e2e_optim_adamw_fp32_and_q8_nonlinear_mlp_convergence() -> Result<()> {
    let dev = cpu_device()?;
    let (x, y) = nonlinear_regression_dataset(&dev)?;

    for &(q8, tag) in &[(false, "adamw_fp32"), (true, "adamw_q8")] {
        dev.manual_seed(101);
        let mlp = TinyMlp::new(&dev)?;
        // Also attach a frozen parameter to ensure AdamW never mutates `requires_grad = false`
        let frozen = Parameter::with_requires_grad(
            Tensor::from_slice_f32(&dev, &[3.25, -1.75], [2])?,
            false,
        );
        let frozen_before = frozen.data().to_vec_f32()?;
        let mut groups = ParamGroup::split_decay_groups(mlp.parameters(), 0.05, 1e-3);
        groups.push(ParamGroup::new(vec![frozen.clone()], 0.05, 1e-2));

        let mut opt = AdamW::new(groups)
            .with_betas(0.9, 0.99)
            .with_eps(1e-8)
            .with_8bit_state(q8);
        assert!((opt.lr() - 0.05).abs() < 1e-7);

        let loss_init = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        for step in 0..80 {
            opt.zero_grad();
            if step == 40 {
                opt.set_lr(0.025);
                assert!((opt.lr() - 0.025).abs() < 1e-7);
            }
            let loss = mlp.forward(&x)?.mse_loss(&y)?;
            loss.backward()?;
            opt.step()?;
        }
        let loss_final = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        assert!(
            loss_final < 0.2 * loss_init,
            "{tag}: expected loss_final < 0.2 * loss_init ({loss_init:.5} -> {loss_final:.5})"
        );
        assert_eq!(
            frozen.data().to_vec_f32()?,
            frozen_before,
            "{tag}: frozen parameter must remain bit-exact unchanged"
        );
    }
    Ok(())
}

#[test]
fn e2e_optim_sgd_momentum_nesterov_weight_decay_convergence() -> Result<()> {
    let dev = cpu_device()?;
    let (x, y) = nonlinear_regression_dataset(&dev)?;

    for &(mom, nesterov, lr, tag) in &[
        (0.0_f32, false, 0.15_f32, "sgd_plain"),
        (0.85, false, 0.08, "sgd_momentum"),
        (0.85, true, 0.08, "sgd_nesterov"),
    ] {
        dev.manual_seed(202);
        let mlp = TinyMlp::new(&dev)?;
        let groups = ParamGroup::split_decay_groups(mlp.parameters(), lr, 1e-4);
        let mut opt = Sgd::new(groups, mom, nesterov);
        let loss_init = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        for _ in 0..90 {
            opt.zero_grad();
            let loss = mlp.forward(&x)?.mse_loss(&y)?;
            loss.backward()?;
            opt.step()?;
        }
        let loss_final = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        assert!(
            loss_final < 0.2 * loss_init,
            "{tag}: expected convergence ({loss_init:.5} -> {loss_final:.5})"
        );
    }

    // Verify coupled L2 weight decay actually shrinks weights toward zero
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -4.0], [2])?);
    let mut sgd = Sgd::new(vec![ParamGroup::new(vec![p.clone()], 0.1, 0.5)], 0.0, false);
    p.var()
        .set_grad(Some(Tensor::zeros(&dev, [2], DType::F32)?));
    sgd.step()?;
    assert_allclose("sgd_wd", &p.data().to_vec_f32()?, &[1.9, -3.8], 1e-6);
    Ok(())
}

#[test]
fn e2e_optim_muon_2d_orthogonal_and_1d_bias_convergence() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(303);
    let (x, y) = nonlinear_regression_dataset(&dev)?;
    // TinyMlp has fc1.weight [8, 4] (rows > cols), fc2.weight [2, 8] (rows < cols), and 1D biases
    let mlp = TinyMlp::new(&dev)?;
    let groups = ParamGroup::split_decay_groups(mlp.parameters(), 0.05, 1e-4);
    let mut opt = Muon::new(groups);

    let loss_init = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
    for _ in 0..80 {
        opt.zero_grad();
        let loss = mlp.forward(&x)?.mse_loss(&y)?;
        loss.backward()?;
        opt.step()?;
    }
    let loss_final = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
    assert!(
        loss_final < 0.2 * loss_init,
        "Muon must converge nonlinear MLP ({loss_init:.5} -> {loss_final:.5})"
    );
    Ok(())
}

#[test]
fn e2e_optim_adafactor_factored_2d_and_full_1d_convergence() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(404);
    let (x, y) = nonlinear_regression_dataset(&dev)?;
    let mlp = TinyMlp::new(&dev)?;
    let groups = ParamGroup::split_decay_groups(mlp.parameters(), 0.06, 1e-4);
    let mut opt = Adafactor::new(groups);

    let loss_init = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
    for _ in 0..80 {
        opt.zero_grad();
        let loss = mlp.forward(&x)?.mse_loss(&y)?;
        loss.backward()?;
        opt.step()?;
    }
    let loss_final = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
    assert!(
        loss_final < 0.2 * loss_init,
        "Adafactor must converge nonlinear MLP ({loss_init:.5} -> {loss_final:.5})"
    );
    Ok(())
}

#[test]
fn e2e_optim_lion_and_rmsprop_with_momentum_convergence() -> Result<()> {
    let dev = cpu_device()?;
    let (x, y) = nonlinear_regression_dataset(&dev)?;

    // Lion
    dev.manual_seed(505);
    let mlp_lion = TinyMlp::new(&dev)?;
    let mut lion = Lion::new(ParamGroup::split_decay_groups(
        mlp_lion.parameters(),
        0.025,
        1e-3,
    ));
    let l0 = mlp_lion.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
    for _ in 0..80 {
        lion.zero_grad();
        let loss = mlp_lion.forward(&x)?.mse_loss(&y)?;
        loss.backward()?;
        lion.step()?;
    }
    let l_end = mlp_lion.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
    assert!(
        l_end < 0.2 * l0,
        "Lion must converge nonlinear MLP ({l0:.5} -> {l_end:.5})"
    );

    // RmsProp (both momentum = 0.0 and momentum = 0.7)
    for &(mom, tag) in &[(0.0_f32, "rmsprop_plain"), (0.7, "rmsprop_mom")] {
        dev.manual_seed(506);
        let mlp_r = TinyMlp::new(&dev)?;
        let mut rms = RmsProp::new(
            ParamGroup::split_decay_groups(mlp_r.parameters(), 0.03, 1e-4),
            0.95,
            1e-8,
            mom,
        );
        let r0 = mlp_r.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        for _ in 0..80 {
            rms.zero_grad();
            let loss = mlp_r.forward(&x)?.mse_loss(&y)?;
            loss.backward()?;
            rms.step()?;
        }
        let r_end = mlp_r.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        assert!(
            r_end < 0.2 * r0,
            "{tag} must converge nonlinear MLP ({r0:.5} -> {r_end:.5})"
        );
    }
    Ok(())
}

#[test]
fn e2e_optim_lbfgs_rosenbrock_and_quadratic_convergence() -> Result<()> {
    let dev = cpu_device()?;
    // Nonlinear 2D Rosenbrock valley: f(x, y) = (1 - x)^2 + 10 * (y - x^2)^2, min at (1, 1)
    let px = Parameter::new(Tensor::from_slice_f32(&dev, &[-1.2, 0.2], [2])?);
    let py = Parameter::new(Tensor::from_slice_f32(&dev, &[1.5, -0.8], [2])?);
    let one = Variable::constant(Tensor::ones(&dev, [2], DType::F32)?);

    let eval_loss = || -> Result<f32> {
        let xv = px.var();
        let yv = py.var();
        let t1 = one.sub(&xv)?.square()?;
        let t2 = yv.sub(&xv.square()?)?.square()?.mul_scalar(10.0)?;
        Ok(t1.add(&t2)?.mean_all()?.data().item_f32()?)
    };

    let l0 = eval_loss()?;
    let mut lbfgs = Lbfgs::new(vec![px.clone(), py.clone()], 1.0, 8);
    let mut l_last = l0;
    for _ in 0..25 {
        l_last = lbfgs.step_with_closure(|| {
            px.zero_grad();
            py.zero_grad();
            let xv = px.var();
            let yv = py.var();
            let t1 = one.sub(&xv)?.square()?;
            let t2 = yv.sub(&xv.square()?)?.square()?.mul_scalar(10.0)?;
            let loss = t1.add(&t2)?.mean_all()?;
            loss.backward()?;
            Ok(loss.data().item_f32()?)
        })?;
    }
    assert!(
        l_last < 0.05 * l0,
        "L-BFGS must sharply minimize Rosenbrock ({l0:.5} -> {l_last:.5})"
    );
    Ok(())
}

#[test]
fn e2e_optim_ema_shadow_tracking_copy_to_and_invalid_decay() -> Result<()> {
    let dev = cpu_device()?;
    let p = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &[1.0, -1.0, 2.0, -2.0],
        [2, 2],
    )?);

    // Invalid decay values rejected
    for &bad in &[-0.01, 1.0, 1.5] {
        assert!(Ema::new(std::slice::from_ref(&p), bad).is_err());
    }

    let mut ema = Ema::new(std::slice::from_ref(&p), 0.9)?;
    // Step 1: warmup = 2/11 < 0.9 -> d = 2/11
    p.set_data(Tensor::from_slice_f32(&dev, &[5.0, 3.0, 6.0, 2.0], [2, 2])?);
    ema.update(std::slice::from_ref(&p))?;
    let d1 = 2.0_f32 / 11.0;
    let exp1: Vec<f32> = [1.0, -1.0, 2.0, -2.0]
        .iter()
        .zip([5.0, 3.0, 6.0, 2.0])
        .map(|(&s, x)| s * d1 + x * (1.0 - d1))
        .collect();
    assert_allclose(
        "ema_step1",
        &ema.shadow_weights()[0].to_vec_f32()?,
        &exp1,
        1e-5,
    );

    // Mutate live weights drastically, then copy_to restores EMA shadow weights
    p.set_data(Tensor::from_slice_f32(&dev, &[99.0; 4], [2, 2])?);
    ema.copy_to(std::slice::from_ref(&p));
    assert_allclose("ema_copy_to", &p.data().to_vec_f32()?, &exp1, 1e-6);
    Ok(())
}

#[test]
fn e2e_optim_clip_grad_norm_exact_scaling_and_noop_below_threshold() -> Result<()> {
    let dev = cpu_device()?;
    let p1 = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);
    let p2 = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);

    // Pre-clip grads: [3, 4] and [0, 0] -> exact L2 norm = 5.0
    p1.var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &[3.0, 4.0], [2])?));
    p2.var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [2])?));

    // Above threshold: no-op
    let pre = clip_grad_norm(&[p1.clone(), p2.clone()], 10.0)?;
    assert!((pre - 5.0).abs() < 1e-5);
    assert_allclose(
        "clip_noop",
        &p1.grad().unwrap().to_vec_f32()?,
        &[3.0, 4.0],
        1e-6,
    );

    // Below threshold (max_norm = 2.5): scales by 2.5 / 5.0 = 0.5 -> [1.5, 2.0]
    let pre2 = clip_grad_norm(&[p1.clone(), p2.clone()], 2.5)?;
    assert!((pre2 - 5.0).abs() < 1e-5);
    assert_allclose(
        "clip_scaled",
        &p1.grad().unwrap().to_vec_f32()?,
        &[1.5, 2.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn e2e_optim_checkpoint_save_restore_continuation_equivalence() -> Result<()> {
    let dev = cpu_device()?;
    let dir = tempfile::tempdir()?;
    let ckpt_path = dir.path().join("mlp_step10.safetensors");
    let (x, y) = nonlinear_regression_dataset(&dev)?;

    dev.manual_seed(606);
    let mlp = TinyMlp::new(&dev)?;
    let mut opt = AdamW::new(ParamGroup::split_decay_groups(mlp.parameters(), 0.04, 1e-3));
    for _ in 0..10 {
        opt.zero_grad();
        mlp.forward(&x)?.mse_loss(&y)?.backward()?;
        opt.step()?;
    }
    mlp.save_safetensors(&ckpt_path)?;

    // Two independent restored models & fresh optimizers must follow bit-exact identical trajectory
    let mlp_a = TinyMlp::new(&dev)?;
    let mlp_b = TinyMlp::new(&dev)?;
    mlp_a.load_safetensors(&dev, &ckpt_path, true)?;
    mlp_b.load_safetensors(&dev, &ckpt_path, true)?;

    let mut opt_a = AdamW::new(ParamGroup::split_decay_groups(
        mlp_a.parameters(),
        0.04,
        1e-3,
    ));
    let mut opt_b = AdamW::new(ParamGroup::split_decay_groups(
        mlp_b.parameters(),
        0.04,
        1e-3,
    ));

    for _ in 0..10 {
        opt_a.zero_grad();
        mlp_a.forward(&x)?.mse_loss(&y)?.backward()?;
        opt_a.step()?;

        opt_b.zero_grad();
        mlp_b.forward(&x)?.mse_loss(&y)?.backward()?;
        opt_b.step()?;
    }
    let pa = mlp_a.forward(&x)?.data().to_vec_f32()?;
    let pb = mlp_b.forward(&x)?.data().to_vec_f32()?;
    assert_eq!(
        pa.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        pb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "restored checkpoint continuation must be deterministic & bit-exact"
    );
    Ok(())
}

#[test]
fn e2e_scheduler_constant_linear_cosine_exact_curves() {
    let c = ConstantLr {
        base_lr: 1e-3,
        warmup_steps: 4,
    };
    assert!((c.lr_at(0) - 2.5e-4).abs() < 1e-7);
    assert!((c.lr_at(1) - 5.0e-4).abs() < 1e-7);
    assert!((c.lr_at(3) - 1.0e-3).abs() < 1e-7);
    assert!((c.lr_at(100) - 1.0e-3).abs() < 1e-7);

    let lin = LinearLr {
        base_lr: 1e-2,
        min_lr: 2e-3,
        warmup_steps: 2,
        total_steps: 10,
    };
    assert!((lin.lr_at(0) - 5e-3).abs() < 1e-7);
    assert!((lin.lr_at(2) - 1e-2).abs() < 1e-7);
    assert!((lin.lr_at(6) - 6e-3).abs() < 1e-6); // midpoint of 8 decay steps
    assert!((lin.lr_at(10) - 2e-3).abs() < 1e-7);
    assert!((lin.lr_at(99) - 2e-3).abs() < 1e-7); // clamped

    let cos = CosineAnnealingLr {
        base_lr: 1e-2,
        min_lr: 2e-3,
        warmup_steps: 2,
        total_steps: 10,
    };
    assert!((cos.lr_at(0) - 5e-3).abs() < 1e-7);
    assert!((cos.lr_at(2) - 1e-2).abs() < 1e-7);
    assert!((cos.lr_at(6) - 6e-3).abs() < 1e-6); // cos(pi/2) = 0 -> midpoint
    assert!((cos.lr_at(10) - 2e-3).abs() < 1e-7);
    assert!((cos.lr_at(50) - 2e-3).abs() < 1e-7);
}

#[test]
fn e2e_scheduler_wsd_onecycle_and_plateau_exact_curves() {
    let wsd = WsdLr {
        base_lr: 1e-2,
        min_lr: 1e-3,
        warmup_steps: 4,
        stable_steps: 6,
        decay_steps: 16,
    };
    assert!((wsd.lr_at(0) - 2.5e-3).abs() < 1e-7);
    assert!((wsd.lr_at(4) - 1e-2).abs() < 1e-7);
    assert!((wsd.lr_at(9) - 1e-2).abs() < 1e-7); // end of plateau
    // At step 10+4=14, prog = 4/16 = 0.25, sqrt(0.25) = 0.5 -> 1e-3 + 9e-3 * 0.5 = 5.5e-3
    assert!((wsd.lr_at(14) - 5.5e-3).abs() < 1e-6);
    assert!((wsd.lr_at(26) - 1e-3).abs() < 1e-7);
    assert!((wsd.lr_at(99) - 1e-3).abs() < 1e-7);

    let oc = OneCycleLr {
        max_lr: 1e-2,
        total_steps: 100,
        pct_start: 0.3,
        div_factor: 25.0,
        final_div_factor: 100.0,
    };
    let init_lr = 1e-2 / 25.0;
    let final_lr = init_lr / 100.0;
    assert!((oc.lr_at(0) - init_lr).abs() < 1e-7);
    assert!((oc.lr_at(30) - 1e-2).abs() < 1e-6);
    assert!((oc.lr_at(100) - final_lr).abs() < 1e-7);
    // Monotonic rise during warmup, monotonic fall during anneal
    assert!(oc.lr_at(15) > oc.lr_at(0) && oc.lr_at(15) < oc.lr_at(30));
    assert!(oc.lr_at(65) < oc.lr_at(30) && oc.lr_at(65) > oc.lr_at(100));

    let mut plat = ReduceLROnPlateau::new(1e-2, 0.5, 2, 2.5e-3);
    assert!((plat.step_metric(1.0) - 1e-2).abs() < 1e-7); // new best
    assert!((plat.step_metric(1.0) - 1e-2).abs() < 1e-7); // bad=1
    assert!((plat.step_metric(1.0) - 1e-2).abs() < 1e-7); // bad=2
    assert!((plat.step_metric(0.8) - 1e-2).abs() < 1e-7); // improvement resets bad=0!
    assert!((plat.step_metric(0.9) - 1e-2).abs() < 1e-7); // bad=1
    assert!((plat.step_metric(0.9) - 1e-2).abs() < 1e-7); // bad=2
    assert!((plat.step_metric(0.9) - 5e-3).abs() < 1e-7); // bad=3 > patience -> halves!
    // Trigger two more decays to verify min_lr floor = 2.5e-3
    for _ in 0..3 {
        plat.step_metric(0.9);
    }
    assert!((plat.lr() - 2.5e-3).abs() < 1e-7);
    for _ in 0..3 {
        plat.step_metric(0.9);
    }
    assert!((plat.lr() - 2.5e-3).abs() < 1e-7);
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_optim_adamw_muon_training_metal() -> Result<()> {
    let dev = metal_device()?;
    let (x, y) = nonlinear_regression_dataset(&dev)?;
    for tag in ["adamw_fp32", "adamw_q8", "muon"] {
        dev.manual_seed(707);
        let mlp = TinyMlp::new(&dev)?;
        let groups = ParamGroup::split_decay_groups(mlp.parameters(), 0.05, 1e-4);
        let mut opt: Box<dyn Optimizer<tensa_metal::MetalContext>> = match tag {
            "adamw_fp32" => Box::new(AdamW::new(groups)),
            "adamw_q8" => Box::new(AdamW::new(groups).with_8bit_state(true)),
            _ => Box::new(Muon::new(groups)),
        };
        let l0 = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        for _ in 0..70 {
            opt.zero_grad();
            mlp.forward(&x)?.mse_loss(&y)?.backward()?;
            opt.step()?;
        }
        let l_end = mlp.forward(&x)?.mse_loss(&y)?.data().item_f32()?;
        assert!(
            l_end < 0.2 * l0,
            "metal:{tag} must converge ({l0:.5} -> {l_end:.5})"
        );
    }
    Ok(())
}

// ================================================================================================
// Pillar B: NN Layers & Blocks Forward + Backward Finite Grads + Safetensors StateDict Roundtrip
// ================================================================================================

#[test]
fn e2e_nn_linear_and_embedding_forward_backward_safetensors() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1001);
    let dir = tempfile::tempdir()?;

    let emb = Embedding::new(&dev, 20, 8)?;
    let lin = Linear::new(&dev, 8, 6, true)?;
    let lin_nobias = Linear::new(&dev, 6, 4, false)?;

    let idx = Tensor::from_slice_i32(&dev, &[1, 3, 5, 7, 2, 4, 6, 8], [2, 4])?;
    let h = lin.forward(&emb.forward(&idx)?)?.silu()?;
    let y = lin_nobias.forward(&h)?;
    assert_eq!(y.dims(), &[2, 4, 4]);
    y.square()?.mean_all()?.backward()?;

    assert_all_module_grads_nonzero("emb", &emb)?;
    assert_all_module_grads_nonzero("lin", &lin)?;
    assert_all_module_grads_nonzero("lin_nobias", &lin_nobias)?;

    // Safetensors 1:1 roundtrip parity
    let p_emb = dir.path().join("emb.safetensors");
    let p_lin = dir.path().join("lin.safetensors");
    emb.save_safetensors(&p_emb)?;
    lin.save_safetensors(&p_lin)?;

    let emb2 = Embedding::new(&dev, 20, 8)?;
    let lin2 = Linear::new(&dev, 8, 6, true)?;
    emb2.load_safetensors(&dev, &p_emb, true)?;
    lin2.load_safetensors(&dev, &p_lin, true)?;

    let h2 = lin2.forward(&emb2.forward(&idx)?)?.silu()?;
    assert_allclose(
        "emb_lin_roundtrip",
        &h2.data().to_vec_f32()?,
        &h.data().to_vec_f32()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn e2e_nn_conv1d_and_conv_transpose1d_forward_backward_safetensors() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1002);
    let dir = tempfile::tempdir()?;

    let cfg1 = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 2,
    };
    let c1 = Conv1d::new(&dev, 4, 6, 3, cfg1, true)?;
    let ct1 = ConvTranspose1d::new(&dev, 6, 4, 3, cfg1, 1, true)?;

    let x = Variable::param(Tensor::randn(&dev, [2, 4, 12])?);
    let mid = c1.forward(&x)?;
    assert_eq!(mid.dims(), &[2, 6, 6]);
    let y = ct1.forward(&mid)?;
    assert_eq!(y.dims(), &[2, 4, 12]);
    y.square()?.mean_all()?.backward()?;

    assert_nonzero_finite_grad("conv1d_dx", x.grad())?;
    assert_all_module_grads_nonzero("conv1d", &c1)?;
    assert_all_module_grads_nonzero("conv_t1d", &ct1)?;

    let p1 = dir.path().join("c1.safetensors");
    let pt1 = dir.path().join("ct1.safetensors");
    c1.save_safetensors(&p1)?;
    ct1.save_safetensors(&pt1)?;

    let c1_r = Conv1d::new(&dev, 4, 6, 3, cfg1, true)?;
    let ct1_r = ConvTranspose1d::new(&dev, 6, 4, 3, cfg1, 1, true)?;
    c1_r.load_safetensors(&dev, &p1, true)?;
    ct1_r.load_safetensors(&dev, &pt1, true)?;

    let y_r = ct1_r.forward(&c1_r.forward(&x.detach())?)?;
    assert_allclose(
        "conv1d_roundtrip",
        &y_r.data().to_vec_f32()?,
        &y.data().to_vec_f32()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn e2e_nn_conv2d_and_conv_transpose2d_forward_backward_safetensors() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1003);
    let dir = tempfile::tempdir()?;

    let cfg2 = Conv2dConfig {
        stride: (2, 2),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 2,
    };
    let c2 = Conv2d::new(&dev, 4, 6, (3, 3), cfg2, true)?;
    let ct2 = ConvTranspose2d::new(&dev, 6, 4, (3, 3), cfg2, (1, 1), true)?;

    let x = Variable::param(Tensor::randn(&dev, [2, 4, 8, 8])?);
    let mid = c2.forward(&x)?;
    assert_eq!(mid.dims(), &[2, 6, 4, 4]);
    let y = ct2.forward(&mid)?;
    assert_eq!(y.dims(), &[2, 4, 8, 8]);
    y.square()?.mean_all()?.backward()?;

    assert_nonzero_finite_grad("conv2d_dx", x.grad())?;
    assert_all_module_grads_nonzero("conv2d", &c2)?;
    assert_all_module_grads_nonzero("conv_t2d", &ct2)?;

    let p2 = dir.path().join("c2.safetensors");
    let pt2 = dir.path().join("ct2.safetensors");
    c2.save_safetensors(&p2)?;
    ct2.save_safetensors(&pt2)?;

    let c2_r = Conv2d::new(&dev, 4, 6, (3, 3), cfg2, true)?;
    let ct2_r = ConvTranspose2d::new(&dev, 6, 4, (3, 3), cfg2, (1, 1), true)?;
    c2_r.load_safetensors(&dev, &p2, true)?;
    ct2_r.load_safetensors(&dev, &pt2, true)?;

    let y_r = ct2_r.forward(&c2_r.forward(&x.detach())?)?;
    assert_allclose(
        "conv2d_roundtrip",
        &y_r.data().to_vec_f32()?,
        &y.data().to_vec_f32()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn e2e_nn_all_norms_layernorm_rmsnorm_groupnorm_batchnorm_roundtrip() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1004);
    let dir = tempfile::tempdir()?;

    // LayerNorm & RmsNorm
    let ln = LayerNorm::new(&dev, 8, 1e-5)?;
    let rms = RmsNorm::new(&dev, 8, 1e-5)?;
    let x_seq = Variable::param(Tensor::randn(&dev, [2, 4, 8])?);
    let y_ln = ln.forward(&x_seq)?;
    let y_rms = rms.forward(&x_seq)?;
    y_ln.add(&y_rms)?
        .mul_scalar(0.5)?
        .add_scalar(0.3)?
        .square()?
        .mean_all()?
        .backward()?;
    assert_nonzero_finite_grad("norms_dx", x_seq.grad())?;
    assert_all_module_grads_nonzero("ln", &ln)?;
    assert_all_module_grads_nonzero("rms", &rms)?;

    // GroupNorm & BatchNorm (with running_mean / running_var buffer persistence!)
    let gn = GroupNorm::new(&dev, 2, 4, 1e-5)?;
    let bn = BatchNorm::new(&dev, 4, 0.2, 1e-5)?;
    let x_img = Variable::param(Tensor::randn(&dev, [3, 4, 5, 5])?.add_scalar(2.5)?);
    let y_gn = gn.forward(&x_img)?;
    let y_bn_train = bn.forward(&x_img)?;
    y_gn.add(&y_bn_train)?
        .add_scalar(0.2)?
        .square()?
        .mean_all()?
        .backward()?;
    assert_nonzero_finite_grad("gn_bn_dx", x_img.grad())?;
    assert_all_module_grads_nonzero("gn", &gn)?;
    assert_all_module_grads_nonzero("bn", &bn)?;

    // Verify BatchNorm running stats updated from initial 0/1 and survive Safetensors reload
    let bn_sd = bn.state_dict();
    assert!(bn_sd.contains_key("running_mean") && bn_sd.contains_key("running_var"));
    let rm_vals = bn_sd["running_mean"].to_vec_f32()?;
    assert!(
        rm_vals.iter().any(|&v| v.abs() > 0.1),
        "BatchNorm running_mean must update during training"
    );

    bn.set_training(false);
    let eval_before = bn.forward(&x_img.detach())?.data().to_vec_f32()?;
    let bn_path = dir.path().join("bn.safetensors");
    bn.save_safetensors(&bn_path)?;

    let bn2 = BatchNorm::new(&dev, 4, 0.2, 1e-5)?;
    bn2.load_safetensors(&dev, &bn_path, true)?;
    bn2.set_training(false);
    let eval_after = bn2.forward(&x_img.detach())?.data().to_vec_f32()?;
    assert_allclose("bn_eval_roundtrip", &eval_after, &eval_before, 1e-6);
    Ok(())
}

#[test]
fn e2e_nn_multihead_attention_mha_and_gqa_forward_backward_safetensors() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1005);
    let dir = tempfile::tempdir()?;

    // 1. Standard MHA (causal)
    let mha = MultiheadAttention::new(&dev, 16, 4, 4, true)?;
    let x1 = Variable::param(Tensor::randn(&dev, [2, 5, 16])?);
    let y1 = mha.forward(&x1, None, true)?;
    assert_eq!(y1.dims(), &[2, 5, 16]);
    y1.square()?.mean_all()?.backward()?;
    assert_nonzero_finite_grad("mha_dx", x1.grad())?;
    assert_all_module_grads_nonzero("mha", &mha)?;

    // 2. GQA (num_heads=4, num_kv_heads=2) with explicit additive attention bias
    let gqa = MultiheadAttention::new(&dev, 16, 4, 2, true)?;
    let x2 = Variable::param(Tensor::randn(&dev, [2, 5, 16])?);
    let bias = Variable::constant(Tensor::randn_scaled(&dev, [1, 1, 5, 5], 0.0, 0.2)?);
    let y2 = gqa.forward(&x2, Some(&bias), false)?;
    assert_eq!(y2.dims(), &[2, 5, 16]);
    y2.square()?.mean_all()?.backward()?;
    assert_nonzero_finite_grad("gqa_dx", x2.grad())?;
    assert_all_module_grads_nonzero("gqa", &gqa)?;

    // Safetensors roundtrip on GQA
    let gqa_path = dir.path().join("gqa.safetensors");
    gqa.save_safetensors(&gqa_path)?;
    let gqa2 = MultiheadAttention::new(&dev, 16, 4, 2, true)?;
    gqa2.load_safetensors(&dev, &gqa_path, true)?;
    let y2_r = gqa2.forward(&x2.detach(), Some(&bias), false)?;
    assert_allclose(
        "gqa_roundtrip",
        &y2_r.data().to_vec_f32()?,
        &y2.data().to_vec_f32()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn e2e_nn_transformer_and_resnet_blocks_backward_and_safetensors() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1006);
    let dir = tempfile::tempdir()?;

    // TransformerBlock
    let tf = TransformerBlock::new(&dev, 16, 4, 2, 32, 1e-5)?;
    let x_seq = Variable::param(Tensor::randn(&dev, [2, 5, 16])?);
    let y_tf = tf.forward(&x_seq, true)?;
    y_tf.square()?.mean_all()?.backward()?;
    assert_nonzero_finite_grad("tf_dx", x_seq.grad())?;
    assert_all_module_grads_nonzero("tf", &tf)?;

    let tf_p = dir.path().join("tf.safetensors");
    tf.save_safetensors(&tf_p)?;
    let tf2 = TransformerBlock::new(&dev, 16, 4, 2, 32, 1e-5)?;
    tf2.load_safetensors(&dev, &tf_p, true)?;
    assert_allclose(
        "tf_roundtrip",
        &tf2.forward(&x_seq.detach(), true)?.data().to_vec_f32()?,
        &y_tf.data().to_vec_f32()?,
        1e-5,
    );

    // ResNetBlock: both identity skip (c_in == c_out) and projection skip (c_in != c_out)
    for &(cin, cout, tag) in &[(4, 4, "resnet_id"), (4, 8, "resnet_proj")] {
        let rn = ResNetBlock::new(&dev, cin, cout, 2)?;
        let x_img = Variable::param(Tensor::randn(&dev, [2, cin, 6, 6])?);
        let y_rn = rn.forward(&x_img)?;
        assert_eq!(y_rn.dims(), &[2, cout, 6, 6]);
        y_rn.square()?.mean_all()?.backward()?;
        assert_nonzero_finite_grad(&format!("{tag}_dx"), x_img.grad())?;
        assert_all_module_grads_nonzero(tag, &rn)?;

        let p = dir.path().join(format!("{tag}.safetensors"));
        rn.save_safetensors(&p)?;
        let rn2 = ResNetBlock::new(&dev, cin, cout, 2)?;
        rn2.load_safetensors(&dev, &p, true)?;
        assert_allclose(
            &format!("{tag}_roundtrip"),
            &rn2.forward(&x_img.detach())?.data().to_vec_f32()?,
            &y_rn.data().to_vec_f32()?,
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn e2e_nn_dit_and_unet_blocks_backward_and_safetensors() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(1007);
    let dir = tempfile::tempdir()?;

    // DiTBlock starts as exact identity due to adaLN-Zero initialization!
    let dit = DiTBlock::new(&dev, 16, 4, 32)?;
    let x_seq = Variable::param(Tensor::randn(&dev, [2, 4, 16])?);
    let cond = Variable::param(Tensor::randn(&dev, [2, 16])?);
    let y_init = dit.forward(&x_seq, &cond)?;
    assert_allclose(
        "dit_adaln_zero_identity",
        &y_init.data().to_vec_f32()?,
        &x_seq.data().to_vec_f32()?,
        1e-6,
    );

    // Perturb adaln gates away from 0 so attention & MLP sublayers receive non-zero gradients
    dit.adaln
        .weight
        .set_data(Tensor::randn_scaled(&dev, [96, 16], 0.0, 0.2)?);
    if let Some(ref b) = dit.adaln.bias {
        b.set_data(Tensor::randn_scaled(&dev, [96], 0.0, 0.2)?);
    }
    let y_dit = dit.forward(&x_seq, &cond)?;
    y_dit.square()?.mean_all()?.backward()?;
    assert_nonzero_finite_grad("dit_dx", x_seq.grad())?;
    assert_nonzero_finite_grad("dit_dcond", cond.grad())?;
    assert_all_module_grads_nonzero("dit", &dit)?;

    let dit_p = dir.path().join("dit.safetensors");
    dit.save_safetensors(&dit_p)?;
    let dit2 = DiTBlock::new(&dev, 16, 4, 32)?;
    dit2.load_safetensors(&dev, &dit_p, true)?;
    assert_allclose(
        "dit_roundtrip",
        &dit2
            .forward(&x_seq.detach(), &cond.detach())?
            .data()
            .to_vec_f32()?,
        &y_dit.data().to_vec_f32()?,
        1e-5,
    );

    // UNetBlock
    let unet = UNetBlock::new(&dev, 4, 8, 16, 2)?;
    let x_img = Variable::param(Tensor::randn(&dev, [2, 4, 6, 6])?);
    let t_emb = Variable::param(Tensor::randn(&dev, [2, 16])?);
    let y_unet = unet.forward(&x_img, &t_emb)?;
    assert_eq!(y_unet.dims(), &[2, 8, 6, 6]);
    y_unet.square()?.mean_all()?.backward()?;
    assert_nonzero_finite_grad("unet_dx", x_img.grad())?;
    assert_nonzero_finite_grad("unet_dt", t_emb.grad())?;
    assert_all_module_grads_nonzero("unet", &unet)?;

    let unet_p = dir.path().join("unet.safetensors");
    unet.save_safetensors(&unet_p)?;
    let unet2 = UNetBlock::new(&dev, 4, 8, 16, 2)?;
    unet2.load_safetensors(&dev, &unet_p, true)?;
    assert_allclose(
        "unet_roundtrip",
        &unet2
            .forward(&x_img.detach(), &t_emb.detach())?
            .data()
            .to_vec_f32()?,
        &y_unet.data().to_vec_f32()?,
        1e-5,
    );
    Ok(())
}

#[test]
fn e2e_nn_state_dict_strict_and_non_strict_error_handling() -> Result<()> {
    let dev = cpu_device()?;
    let lin = Linear::new(&dev, 4, 3, true)?;
    let mut partial = lin.state_dict();
    partial.remove("bias");

    assert!(
        lin.load_state_dict(&partial, true).is_err(),
        "strict load must reject missing key"
    );
    lin.load_state_dict(&partial, false)?; // non-strict tolerates missing key

    // Shape mismatch must fail even when strict=false
    let mut bad_shape = BTreeMap::new();
    bad_shape.insert(
        "weight".to_owned(),
        Tensor::zeros(&dev, [2, 4], DType::F32)?,
    );
    assert!(lin.load_state_dict(&bad_shape, false).is_err());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_nn_blocks_forward_backward_safetensors_metal() -> Result<()> {
    let dev = metal_device()?;
    dev.manual_seed(1008);
    let dir = tempfile::tempdir()?;

    let tf = TransformerBlock::new(&dev, 16, 4, 2, 32, 1e-5)?;
    let x_seq = Variable::param(Tensor::randn(&dev, [2, 4, 16])?);
    let y_tf = tf.forward(&x_seq, true)?;
    y_tf.square()?.mean_all()?.backward()?;
    assert_all_module_grads_nonzero("metal_tf", &tf)?;
    let p = dir.path().join("metal_tf.safetensors");
    tf.save_safetensors(&p)?;
    let tf2 = TransformerBlock::new(&dev, 16, 4, 2, 32, 1e-5)?;
    tf2.load_safetensors(&dev, &p, true)?;
    assert_allclose(
        "metal_tf_roundtrip",
        &tf2.forward(&x_seq.detach(), true)?.data().to_vec_f32()?,
        &y_tf.data().to_vec_f32()?,
        1e-5,
    );

    let unet = UNetBlock::new(&dev, 4, 8, 16, 2)?;
    let x_img = Variable::param(Tensor::randn(&dev, [2, 4, 6, 6])?);
    let cond = Variable::param(Tensor::randn(&dev, [2, 16])?);
    let y_u = unet.forward(&x_img, &cond)?;
    y_u.square()?.mean_all()?.backward()?;
    assert_all_module_grads_nonzero("metal_unet", &unet)?;
    Ok(())
}

// ================================================================================================
// Pillar C: PyTorch torch.export ATen Core IR Importer (tensa-import)
// ================================================================================================

fn node(name: &str, op: &str, args: Vec<NodeArg>) -> ExportedNode {
    ExportedNode {
        name: name.to_owned(),
        op: op.to_owned(),
        args,
        attrs: BTreeMap::new(),
    }
}

fn node_attrs(
    name: &str,
    op: &str,
    args: Vec<NodeArg>,
    attrs: BTreeMap<String, AttrValue>,
) -> ExportedNode {
    ExportedNode {
        name: name.to_owned(),
        op: op.to_owned(),
        args,
        attrs,
    }
}

fn nref(s: &str) -> NodeArg {
    NodeArg::Node(s.to_owned())
}

#[test]
fn e2e_import_mlp_residual_skip_forward_parity_and_training() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(2001);
    let dir = tempfile::tempdir()?;

    // Residual MLP with buffer shift: y = x + fc2(gelu(ln(silu(fc1(x + shift)))))
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "res_mlp".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "w1".to_owned(),
                safetensors_key: Some("block.w1".to_owned()),
                shape: vec![16, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "b1".to_owned(),
                safetensors_key: Some("block.b1".to_owned()),
                shape: vec![16],
                requires_grad: true,
            },
            ExportedParam {
                name: "ln_w".to_owned(),
                safetensors_key: None,
                shape: vec![16],
                requires_grad: true,
            },
            ExportedParam {
                name: "ln_b".to_owned(),
                safetensors_key: None,
                shape: vec![16],
                requires_grad: true,
            },
            ExportedParam {
                name: "w2".to_owned(),
                safetensors_key: Some("block.w2".to_owned()),
                shape: vec![8, 16],
                requires_grad: true,
            },
            ExportedParam {
                name: "b2".to_owned(),
                safetensors_key: Some("block.b2".to_owned()),
                shape: vec![8],
                requires_grad: true,
            },
        ],
        buffers: vec![ExportedParam {
            name: "shift".to_owned(),
            safetensors_key: Some("buf.shift".to_owned()),
            shape: vec![1, 8],
            requires_grad: false,
        }],
        nodes: vec![
            node("xs", "aten.add.Tensor", vec![nref("x"), nref("shift")]),
            node(
                "h1",
                "aten.linear.default",
                vec![nref("xs"), nref("w1"), nref("b1")],
            ),
            node("h1s", "aten.silu.default", vec![nref("h1")]),
            node_attrs(
                "h1n",
                "aten.layer_norm.default",
                vec![nref("h1s"), nref("ln_w"), nref("ln_b")],
                BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-5))]),
            ),
            node_attrs(
                "h1g",
                "aten.gelu.default",
                vec![nref("h1n")],
                BTreeMap::from([("approximate".to_owned(), AttrValue::Str("tanh".to_owned()))]),
            ),
            node(
                "h2",
                "aten.linear.default",
                vec![nref("h1g"), nref("w2"), nref("b2")],
            ),
            node("out", "aten.add.Tensor", vec![nref("x"), nref("h2")]),
        ],
        outputs: vec!["out".to_owned()],
    };

    // JSON roundtrip
    let json = prog.to_json_pretty()?;
    let parsed = ExportedProgram::from_json_str(&json)?;

    let mut weights = BTreeMap::new();
    let w1 = Tensor::randn_scaled(&dev, [16, 8], 0.0, 0.2)?;
    let b1 = Tensor::randn_scaled(&dev, [16], 0.0, 0.1)?;
    let ln_w = Tensor::ones(&dev, [16], DType::F32)?;
    let ln_b = Tensor::zeros(&dev, [16], DType::F32)?;
    let w2 = Tensor::randn_scaled(&dev, [8, 16], 0.0, 0.2)?;
    let b2 = Tensor::randn_scaled(&dev, [8], 0.0, 0.1)?;
    let shift = Tensor::from_slice_f32(
        &dev,
        &[0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.05, -0.05],
        [1, 8],
    )?;
    weights.insert("block.w1".to_owned(), w1.clone());
    weights.insert("block.b1".to_owned(), b1.clone());
    weights.insert("ln_w".to_owned(), ln_w.clone());
    weights.insert("ln_b".to_owned(), ln_b.clone());
    weights.insert("block.w2".to_owned(), w2.clone());
    weights.insert("block.b2".to_owned(), b2.clone());
    weights.insert("buf.shift".to_owned(), shift.clone());

    let module = ImportedModule::from_program_and_weights(parsed, &weights)?;
    let x = Variable::constant(Tensor::randn(&dev, [4, 8])?);

    // Exact forward parity vs manual autograd
    let got = module.forward_single(&x)?;
    let xs_e = x.add(&Variable::constant(shift))?;
    let h1s_e = xs_e
        .linear(&Variable::constant(w1), Some(&Variable::constant(b1)))?
        .silu()?;
    let h1g_e = layer_norm(
        &h1s_e,
        Some(&Variable::constant(ln_w)),
        Some(&Variable::constant(ln_b)),
        1e-5,
    )?
    .gelu()?;
    let want = x.add(&h1g_e.linear(&Variable::constant(w2), Some(&Variable::constant(b2)))?)?;
    assert_allclose(
        "import_res_mlp_fwd",
        &got.data().to_vec_f32()?,
        &want.data().to_vec_f32()?,
        1e-5,
    );

    // Multi-step training convergence + Safetensors reload
    let target = Variable::constant(Tensor::randn(&dev, [4, 8])?);
    let mut opt = AdamW::new(vec![ParamGroup::new(module.parameters(), 3e-2, 0.0)]);
    let l0 = module
        .forward_single(&x)?
        .mse_loss(&target)?
        .data()
        .item_f32()?;
    for _ in 0..35 {
        opt.zero_grad();
        module.forward_single(&x)?.mse_loss(&target)?.backward()?;
        opt.step()?;
    }
    let l_end = module
        .forward_single(&x)?
        .mse_loss(&target)?
        .data()
        .item_f32()?;
    assert!(
        l_end < 0.2 * l0,
        "Imported residual MLP must converge ({l0:.5} -> {l_end:.5})"
    );

    let ir_path = dir.path().join("res_mlp.json");
    let st_path = dir.path().join("res_mlp.safetensors");
    std::fs::write(&ir_path, json)?;
    module.save_weights(&st_path)?;
    let reloaded = ImportedModule::load_from_files(&dev, &ir_path, &st_path)?;
    assert_allclose(
        "import_res_mlp_reload",
        &reloaded.forward_single(&x)?.data().to_vec_f32()?,
        &module.forward_single(&x)?.data().to_vec_f32()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn e2e_import_cnn_1d_and_2d_pooling_forward_parity_and_training() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(2002);

    // 2D CNN: conv2d -> leaky_relu -> max_pool2d -> avg_pool2d -> adaptive_avg_pool2d -> reshape ->
    // linear Plus 1D Conv branch tested in parallel!
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "dual_cnn".to_owned(),
        inputs: vec![
            ExportedInput {
                name: "img".to_owned(),
                shape: vec![2, 2, 8, 8],
                dtype: "f32".to_owned(),
            },
            ExportedInput {
                name: "sig".to_owned(),
                shape: vec![2, 2, 6],
                dtype: "f32".to_owned(),
            },
        ],
        params: vec![
            ExportedParam {
                name: "c2_w".to_owned(),
                safetensors_key: None,
                shape: vec![4, 2, 3, 3],
                requires_grad: true,
            },
            ExportedParam {
                name: "c2_b".to_owned(),
                safetensors_key: None,
                shape: vec![4],
                requires_grad: true,
            },
            ExportedParam {
                name: "c1_w".to_owned(),
                safetensors_key: None,
                shape: vec![4, 2, 3],
                requires_grad: true,
            },
            ExportedParam {
                name: "c1_b".to_owned(),
                safetensors_key: None,
                shape: vec![4],
                requires_grad: true,
            },
            ExportedParam {
                name: "fc_w".to_owned(),
                safetensors_key: None,
                shape: vec![3, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "fc_b".to_owned(),
                safetensors_key: None,
                shape: vec![3],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            node_attrs(
                "h2",
                "aten.conv2d.default",
                vec![nref("img"), nref("c2_w"), nref("c2_b")],
                BTreeMap::from([
                    ("stride".to_owned(), AttrValue::IntList(vec![1, 1])),
                    ("padding".to_owned(), AttrValue::IntList(vec![1, 1])),
                ]),
            ),
            node_attrs(
                "h2a",
                "aten.leaky_relu.default",
                vec![nref("h2")],
                BTreeMap::from([("negativeSlope".to_owned(), AttrValue::Float(0.1))]),
            ),
            node_attrs(
                "p_max",
                "aten.max_pool2d.default",
                vec![nref("h2a")],
                BTreeMap::from([
                    ("kernelSize".to_owned(), AttrValue::IntList(vec![2, 2])),
                    ("stride".to_owned(), AttrValue::IntList(vec![2, 2])),
                ]),
            ),
            node_attrs(
                "p_avg",
                "aten.avg_pool2d.default",
                vec![nref("p_max")],
                BTreeMap::from([
                    ("kernelSize".to_owned(), AttrValue::IntList(vec![2, 2])),
                    ("stride".to_owned(), AttrValue::IntList(vec![2, 2])),
                ]),
            ),
            node(
                "p_ad",
                "aten.adaptive_avg_pool2d.default",
                vec![nref("p_avg"), NodeArg::IntList(vec![1, 1])],
            ),
            node(
                "f2",
                "aten.reshape.default",
                vec![nref("p_ad"), NodeArg::IntList(vec![2, -1])],
            ),
            node_attrs(
                "h1",
                "aten.conv1d.default",
                vec![nref("sig"), nref("c1_w"), nref("c1_b")],
                BTreeMap::from([("padding".to_owned(), AttrValue::Int(1))]),
            ),
            node("h1r", "aten.relu.default", vec![nref("h1")]),
            node("f1", "aten.mean.dim", vec![nref("h1r"), NodeArg::Int(2)]),
            node(
                "joined",
                "aten.cat.default",
                vec![
                    NodeArg::NodeList(vec!["f2".to_owned(), "f1".to_owned()]),
                    NodeArg::Int(1),
                ],
            ),
            node(
                "out",
                "aten.linear.default",
                vec![nref("joined"), nref("fc_w"), nref("fc_b")],
            ),
        ],
        outputs: vec!["out".to_owned()],
    };

    let c2_w = Tensor::randn_scaled(&dev, [4, 2, 3, 3], 0.0, 0.25)?;
    let c2_b = Tensor::randn_scaled(&dev, [4], 0.0, 0.1)?;
    let c1_w = Tensor::randn_scaled(&dev, [4, 2, 3], 0.0, 0.25)?;
    let c1_b = Tensor::randn_scaled(&dev, [4], 0.0, 0.1)?;
    let fc_w = Tensor::randn_scaled(&dev, [3, 8], 0.0, 0.25)?;
    let fc_b = Tensor::zeros(&dev, [3], DType::F32)?;
    let weights = BTreeMap::from([
        ("c2_w".to_owned(), c2_w.clone()),
        ("c2_b".to_owned(), c2_b.clone()),
        ("c1_w".to_owned(), c1_w.clone()),
        ("c1_b".to_owned(), c1_b.clone()),
        ("fc_w".to_owned(), fc_w.clone()),
        ("fc_b".to_owned(), fc_b.clone()),
    ]);
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let img = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8])?);
    let sig = Variable::constant(Tensor::randn(&dev, [2, 2, 6])?);
    let inputs = BTreeMap::from([
        ("img".to_owned(), img.clone()),
        ("sig".to_owned(), sig.clone()),
    ]);

    // Forward parity vs manual autograd
    let got = module.forward(&inputs, &BTreeMap::new())?.remove(0);
    let e_h2 = conv2d(
        &img,
        &Variable::constant(c2_w),
        Some(&Variable::constant(c2_b)),
        Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        },
    )?
    .leaky_relu(0.1)?;
    let e_f2 = adaptive_avg_pool2d(
        &avg_pool2d(
            &max_pool2d(&e_h2, (2, 2), (2, 2), (0, 0))?,
            (2, 2),
            (2, 2),
            (0, 0),
        )?,
        (1, 1),
    )?
    .reshape([2, 4])?;
    let e_f1 = conv1d(
        &sig,
        &Variable::constant(c1_w),
        Some(&Variable::constant(c1_b)),
        Conv1dConfig {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
    )?
    .relu()?
    .mean_dim(2, false)?;
    let want = Variable::cat(&[&e_f2, &e_f1], 1)?
        .linear(&Variable::constant(fc_w), Some(&Variable::constant(fc_b)))?;
    assert_allclose(
        "import_dual_cnn_fwd",
        &got.data().to_vec_f32()?,
        &want.data().to_vec_f32()?,
        1e-5,
    );

    // Training convergence
    let target = Variable::constant(Tensor::randn(&dev, [2, 3])?);
    let mut opt = AdamW::new(vec![ParamGroup::new(module.parameters(), 3e-2, 0.0)]);
    let l0 = got.mse_loss(&target)?.data().item_f32()?;
    for _ in 0..30 {
        opt.zero_grad();
        let pred = module.forward(&inputs, &BTreeMap::new())?.remove(0);
        pred.mse_loss(&target)?.backward()?;
        opt.step()?;
    }
    let l_end = module
        .forward(&inputs, &BTreeMap::new())?
        .remove(0)
        .mse_loss(&target)?
        .data()
        .item_f32()?;
    assert!(
        l_end < 0.2 * l0,
        "Imported Dual CNN must converge ({l0:.5} -> {l_end:.5})"
    );
    Ok(())
}

#[test]
fn e2e_import_attention_sdpa_layernorm_rmsnorm_forward_parity_and_training() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(2003);

    let prog = ExportedProgram {
        format_version: 1,
        model_name: "attn_block".to_owned(),
        inputs: vec![
            ExportedInput {
                name: "ids".to_owned(),
                shape: vec![2, 4],
                dtype: "i32".to_owned(),
            },
            ExportedInput {
                name: "bias".to_owned(),
                shape: vec![1, 1, 4, 4],
                dtype: "f32".to_owned(),
            },
        ],
        params: vec![
            ExportedParam {
                name: "emb".to_owned(),
                safetensors_key: None,
                shape: vec![12, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "rn_w".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wq".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wk".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "wv".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "ln_w".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
            ExportedParam {
                name: "ln_b".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "x",
                "aten.embedding.default",
                vec![nref("emb"), nref("ids")],
            ),
            node_attrs(
                "xn",
                "aten.rms_norm.default",
                vec![nref("x"), nref("rn_w")],
                BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-5))]),
            ),
            node("q", "aten.linear.default", vec![nref("xn"), nref("wq")]),
            node("k", "aten.linear.default", vec![nref("xn"), nref("wk")]),
            node("v", "aten.linear.default", vec![nref("xn"), nref("wv")]),
            node(
                "qh",
                "aten.transpose.int",
                vec![nref("q"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            // Re-transpose back then split into [2, 2, 4, 4]
            node(
                "qr",
                "aten.reshape.default",
                vec![nref("q"), NodeArg::IntList(vec![2, 4, 2, 4])],
            ),
            node(
                "qt",
                "aten.transpose.int",
                vec![nref("qr"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node(
                "kr",
                "aten.reshape.default",
                vec![nref("k"), NodeArg::IntList(vec![2, 4, 2, 4])],
            ),
            node(
                "kt",
                "aten.transpose.int",
                vec![nref("kr"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node(
                "vr",
                "aten.reshape.default",
                vec![nref("v"), NodeArg::IntList(vec![2, 4, 2, 4])],
            ),
            node(
                "vt",
                "aten.transpose.int",
                vec![nref("vr"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node_attrs(
                "sdpa",
                "aten.scaled_dot_product_attention.default",
                vec![nref("qt"), nref("kt"), nref("vt"), nref("bias")],
                BTreeMap::from([("isCausal".to_owned(), AttrValue::Bool(false))]),
            ),
            node(
                "st",
                "aten.transpose.int",
                vec![nref("sdpa"), NodeArg::Int(1), NodeArg::Int(2)],
            ),
            node(
                "sf",
                "aten.reshape.default",
                vec![nref("st"), NodeArg::IntList(vec![2, 4, 8])],
            ),
            node("res", "aten.add.Tensor", vec![nref("x"), nref("sf")]),
            node_attrs(
                "normed",
                "aten.layer_norm.default",
                vec![nref("res"), nref("ln_w"), nref("ln_b")],
                BTreeMap::from([("eps".to_owned(), AttrValue::Float(1e-5))]),
            ),
            node(
                "probs",
                "aten.softmax.int",
                vec![nref("normed"), NodeArg::Int(-1)],
            ),
            node(
                "logp",
                "aten.log_softmax.int",
                vec![nref("normed"), NodeArg::Int(-1)],
            ),
        ],
        outputs: vec!["probs".to_owned(), "logp".to_owned()],
    };

    let emb = Tensor::randn_scaled(&dev, [12, 8], 0.0, 0.3)?;
    let rn_w = Tensor::ones(&dev, [8], DType::F32)?;
    let wq = Tensor::randn_scaled(&dev, [8, 8], 0.0, 0.25)?;
    let wk = Tensor::randn_scaled(&dev, [8, 8], 0.0, 0.25)?;
    let wv = Tensor::randn_scaled(&dev, [8, 8], 0.0, 0.25)?;
    let ln_w = Tensor::ones(&dev, [8], DType::F32)?;
    let ln_b = Tensor::zeros(&dev, [8], DType::F32)?;
    let weights = BTreeMap::from([
        ("emb".to_owned(), emb.clone()),
        ("rn_w".to_owned(), rn_w.clone()),
        ("wq".to_owned(), wq.clone()),
        ("wk".to_owned(), wk.clone()),
        ("wv".to_owned(), wv.clone()),
        ("ln_w".to_owned(), ln_w.clone()),
        ("ln_b".to_owned(), ln_b.clone()),
    ]);
    let module = ImportedModule::from_program_and_weights(prog, &weights)?;
    let ids = Tensor::from_slice_i32(&dev, &[0, 2, 4, 6, 1, 3, 5, 7], [2, 4])?;
    let bias = Variable::constant(Tensor::randn_scaled(&dev, [1, 1, 4, 4], 0.0, 0.2)?);
    let f_in = BTreeMap::from([("bias".to_owned(), bias.clone())]);
    let i_in = BTreeMap::from([("ids".to_owned(), ids.clone())]);

    let outs = module.forward(&f_in, &i_in)?;
    assert_eq!(outs.len(), 2);

    // Eager parity check
    let flat_ids = ids.reshape([8])?;
    let x_e = Variable::constant(emb)
        .index_select(0, &flat_ids)?
        .reshape([2, 4, 8])?;
    let xn_e = rms_norm(&x_e, Some(&Variable::constant(rn_w)), 1e-5)?;
    let q_e = xn_e
        .linear(&Variable::constant(wq), None)?
        .reshape([2, 4, 2, 4])?
        .transpose(1, 2)?;
    let k_e = xn_e
        .linear(&Variable::constant(wk), None)?
        .reshape([2, 4, 2, 4])?
        .transpose(1, 2)?;
    let v_e = xn_e
        .linear(&Variable::constant(wv), None)?
        .reshape([2, 4, 2, 4])?
        .transpose(1, 2)?;
    let sf_e = sdpa_general(&q_e, &k_e, &v_e, Some(&bias), false, None)?
        .transpose(1, 2)?
        .reshape([2, 4, 8])?;
    let norm_e = layer_norm(
        &x_e.add(&sf_e)?,
        Some(&Variable::constant(ln_w)),
        Some(&Variable::constant(ln_b)),
        1e-5,
    )?;
    assert_allclose(
        "import_attn_probs",
        &outs[0].data().to_vec_f32()?,
        &norm_e.softmax(-1)?.data().to_vec_f32()?,
        1e-5,
    );
    assert_allclose(
        "import_attn_logp",
        &outs[1].data().to_vec_f32()?,
        &norm_e.log_softmax(-1)?.data().to_vec_f32()?,
        1e-5,
    );

    // Verify training convergence using log_softmax output
    let target = Variable::constant(Tensor::from_slice_f32(&dev, &[0.125; 64], [2, 4, 8])?);
    let mut opt = AdamW::new(vec![ParamGroup::new(module.parameters(), 4e-2, 0.0)]);
    let l0 = outs[0].mse_loss(&target)?.data().item_f32()?;
    for _ in 0..25 {
        opt.zero_grad();
        let o = module.forward(&f_in, &i_in)?;
        o[0].mse_loss(&target)?.backward()?;
        opt.step()?;
    }
    let l_end = module.forward(&f_in, &i_in)?[0]
        .mse_loss(&target)?
        .data()
        .item_f32()?;
    assert!(
        l_end < 0.25 * l0,
        "Imported Attention block must converge ({l0:.5} -> {l_end:.5})"
    );
    Ok(())
}

#[test]
fn e2e_import_structural_ops_permute_unsqueeze_squeeze_narrow_cat_parity() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(2004);

    let prog = ExportedProgram {
        format_version: 1,
        model_name: "structural_ops".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 4, 6],
            dtype: "f32".to_owned(),
        }],
        params: vec![ExportedParam {
            name: "scale".to_owned(),
            safetensors_key: None,
            shape: vec![1, 6, 2],
            requires_grad: true,
        }],
        buffers: vec![],
        nodes: vec![
            node(
                "p",
                "aten.permute.default",
                vec![nref("x"), NodeArg::IntList(vec![0, 2, 1])],
            ), // [2, 6, 4]
            node(
                "u",
                "aten.unsqueeze.default",
                vec![nref("p"), NodeArg::Int(1)],
            ), // [2, 1, 6, 4]
            node("sq", "aten.squeeze.dim", vec![nref("u"), NodeArg::Int(1)]), // [2, 6, 4]
            node(
                "s1",
                "aten.narrow.default",
                vec![
                    nref("sq"),
                    NodeArg::Int(2),
                    NodeArg::Int(0),
                    NodeArg::Int(2),
                ],
            ), // [2, 6, 2]
            node(
                "s2",
                "aten.narrow.default",
                vec![
                    nref("sq"),
                    NodeArg::Int(2),
                    NodeArg::Int(2),
                    NodeArg::Int(2),
                ],
            ), // [2, 6, 2]
            node("s1m", "aten.mul.Tensor", vec![nref("s1"), nref("scale")]),
            node(
                "c",
                "aten.cat.default",
                vec![
                    NodeArg::NodeList(vec!["s1m".to_owned(), "s2".to_owned()]),
                    NodeArg::Int(2),
                ],
            ), // [2, 6, 4]
            node(
                "v",
                "aten.view.default",
                vec![nref("c"), NodeArg::IntList(vec![2, 12, 2])],
            ),
            node(
                "rsum",
                "aten.sum.dim_IntList",
                vec![nref("v"), NodeArg::Int(2), NodeArg::Bool(true)],
            ), // [2, 12, 1]
            node(
                "rmean",
                "aten.mean.dim",
                vec![nref("rsum"), NodeArg::Int(1), NodeArg::Bool(false)],
            ), // [2, 1]
        ],
        outputs: vec!["rmean".to_owned()],
    };

    let scale = Tensor::randn_scaled(&dev, [1, 6, 2], 1.0, 0.2)?;
    let module = ImportedModule::from_program_and_weights(
        prog,
        &BTreeMap::from([("scale".to_owned(), scale.clone())]),
    )?;
    let x = Variable::param(Tensor::randn(&dev, [2, 4, 6])?);
    let got = module.forward_single(&x)?;
    assert_eq!(got.dims(), &[2, 1]);

    // Eager reference
    let p_e = x.permute(&[0, 2, 1])?.unsqueeze(1)?.squeeze(Some(1))?;
    let s1_e = p_e.narrow(2, 0, 2)?.mul(&Variable::constant(scale))?;
    let s2_e = p_e.narrow(2, 2, 2)?;
    let want = Variable::cat(&[&s1_e, &s2_e], 2)?
        .reshape([2, 12, 2])?
        .sum_dim(2, true)?
        .mean_dim(1, false)?;
    assert_allclose(
        "import_structural_fwd",
        &got.data().to_vec_f32()?,
        &want.data().to_vec_f32()?,
        1e-5,
    );

    // Backward flows cleanly to both input `x` and parameter `scale`
    got.square()?.mean_all()?.backward()?;
    assert_nonzero_finite_grad("structural_dx", x.grad())?;
    assert_all_module_grads_nonzero("structural_mod", &module)?;
    Ok(())
}

#[test]
fn e2e_import_elementwise_math_and_matmul_overloads_parity() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(2005);

    let prog = ExportedProgram {
        format_version: 1,
        model_name: "math_ops".to_owned(),
        inputs: vec![
            ExportedInput {
                name: "a".to_owned(),
                shape: vec![3, 4],
                dtype: "f32".to_owned(),
            },
            ExportedInput {
                name: "b".to_owned(),
                shape: vec![4, 4],
                dtype: "f32".to_owned(),
            },
        ],
        params: vec![ExportedParam {
            name: "bias".to_owned(),
            safetensors_key: None,
            shape: vec![1, 4],
            requires_grad: true,
        }],
        buffers: vec![],
        nodes: vec![
            node(
                "m0",
                "aten.addmm.default",
                vec![nref("bias"), nref("a"), nref("b")],
            ),
            node("t1", "aten.abs.default", vec![nref("m0")]),
            node(
                "t2",
                "aten.add.Scalar",
                vec![nref("t1"), NodeArg::Float(0.5)],
            ),
            node("t3", "aten.sqrt.default", vec![nref("t2")]),
            node("t4", "aten.rsqrt.default", vec![nref("t2")]),
            node("t5", "aten.log.default", vec![nref("t2")]),
            node("t6", "aten.exp.default", vec![nref("t5")]), // == t2
            node(
                "t7",
                "aten.pow.Tensor_Scalar",
                vec![nref("t3"), NodeArg::Float(2.0)],
            ),
            node(
                "t8",
                "aten.sub.Scalar",
                vec![nref("t7"), NodeArg::Float(0.2)],
            ),
            node(
                "t9",
                "aten.mul.Scalar",
                vec![nref("t8"), NodeArg::Float(0.5)],
            ),
            node(
                "t10",
                "aten.div.Scalar",
                vec![nref("t9"), NodeArg::Float(2.0)],
            ),
            node("t11", "aten.neg.default", vec![nref("t4")]),
            node("t12", "aten.tanh.default", vec![nref("t10")]),
            node("t13", "aten.sigmoid.default", vec![nref("t11")]),
            node("t14", "aten.softplus.default", vec![nref("t6")]),
            node("t15", "aten.sub.Tensor", vec![nref("t14"), nref("t12")]),
            node("t16", "aten.div.Tensor", vec![nref("t15"), nref("t13")]),
            node("out", "aten.mm.default", vec![nref("t16"), nref("b")]),
        ],
        outputs: vec!["out".to_owned()],
    };

    let bias = Tensor::randn_scaled(&dev, [1, 4], 0.0, 0.2)?;
    let module = ImportedModule::from_program_and_weights(
        prog,
        &BTreeMap::from([("bias".to_owned(), bias.clone())]),
    )?;
    let a = Variable::param(Tensor::randn(&dev, [3, 4])?);
    let b = Variable::param(Tensor::randn(&dev, [4, 4])?);
    let inputs = BTreeMap::from([("a".to_owned(), a.clone()), ("b".to_owned(), b.clone())]);

    let got = module.forward(&inputs, &BTreeMap::new())?.remove(0);

    // Eager reference
    let m0 = a.matmul(&b)?.add(&Variable::constant(bias))?;
    let t2 = m0.abs()?.add_scalar(0.5)?;
    let t3 = t2.sqrt()?;
    let t4 = t2.rsqrt()?;
    let t6 = t2.log()?.exp()?;
    let t10 = t3
        .pow_scalar(2.0)?
        .sub_scalar(0.2)?
        .mul_scalar(0.5)?
        .div_scalar(2.0)?;
    let t15 = t6.softplus()?.sub(&t10.tanh()?)?;
    let want = t15.div(&t4.neg()?.sigmoid()?)?.matmul(&b)?;
    assert_allclose(
        "import_math_fwd",
        &got.data().to_vec_f32()?,
        &want.data().to_vec_f32()?,
        1e-4,
    );

    got.mean_all()?.backward()?;
    assert_nonzero_finite_grad("math_da", a.grad())?;
    assert_nonzero_finite_grad("math_db", b.grad())?;
    assert_all_module_grads_nonzero("math_mod", &module)?;
    Ok(())
}

#[test]
fn e2e_import_dropout_train_vs_eval_and_multi_output_graph() -> Result<()> {
    let dev = cpu_device()?;
    dev.manual_seed(2006);

    let prog = ExportedProgram {
        format_version: 1,
        model_name: "dropout_multi_out".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![ExportedParam {
            name: "w".to_owned(),
            safetensors_key: None,
            shape: vec![8, 8],
            requires_grad: true,
        }],
        buffers: vec![],
        nodes: vec![
            node("h", "aten.linear.default", vec![nref("x"), nref("w")]),
            node_attrs(
                "drop",
                "aten.dropout.default",
                vec![nref("h")],
                BTreeMap::from([("p".to_owned(), AttrValue::Float(0.5))]),
            ),
            node("aux", "aten.silu.default", vec![nref("h")]),
        ],
        outputs: vec!["drop".to_owned(), "aux".to_owned()],
    };

    let module = ImportedModule::from_program_random_init(&dev, prog)?;
    let x = Variable::constant(Tensor::ones(&dev, [4, 8], DType::F32)?);
    let inputs = BTreeMap::from([("x".to_owned(), x)]);

    // Eval mode: dropout is exact identity, so drop == h and deterministic across runs
    module.set_training(false);
    let eval1 = module.forward(&inputs, &BTreeMap::new())?;
    let eval2 = module.forward(&inputs, &BTreeMap::new())?;
    assert_eq!(eval1.len(), 2);
    assert_allclose(
        "dropout_eval_det",
        &eval1[0].data().to_vec_f32()?,
        &eval2[0].data().to_vec_f32()?,
        0.0,
    );

    // Train mode: dropout zeros ~50% of elements (differs from eval output) and supports backward
    module.set_training(true);
    let tr = module.forward(&inputs, &BTreeMap::new())?;
    let tr_vals = tr[0].data().to_vec_f32()?;
    assert!(
        tr_vals.contains(&0.0),
        "training mode dropout(0.5) must zero some elements"
    );
    tr[0].add(&tr[1])?.square()?.mean_all()?.backward()?;
    assert_all_module_grads_nonzero("dropout_multi", &module)?;
    Ok(())
}

#[test]
fn e2e_import_rejects_malformed_json_and_bad_format_version() {
    // 1. Malformed JSON syntax
    let err_json = ExportedProgram::from_json_str("{ not valid json").unwrap_err();
    assert!(matches!(err_json, ImportError::Json(_)));

    // 2. Unsupported format_version
    let bad_ver = r#"{
        "formatVersion": 2,
        "modelName": "bad_ver",
        "inputs": [{"name": "x", "shape": [2, 2]}],
        "nodes": [],
        "outputs": ["x"]
    }"#;
    let err_ver = ExportedProgram::from_json_str(bad_ver).unwrap_err();
    assert!(matches!(err_ver, ImportError::InvalidSchema(_)));

    // 3. Empty outputs list
    let no_out = r#"{
        "formatVersion": 1,
        "modelName": "no_out",
        "inputs": [{"name": "x", "shape": [2, 2]}],
        "nodes": [],
        "outputs": []
    }"#;
    let err_out = ExportedProgram::from_json_str(no_out).unwrap_err();
    assert!(matches!(err_out, ImportError::InvalidSchema(_)));
}

#[test]
fn e2e_import_rejects_unknown_aten_op() {
    for op in [
        "aten.quantum_entangle.default",
        "custom.my_op",
        "aten.bogus",
    ] {
        let prog = ExportedProgram {
            format_version: 1,
            model_name: "bad_op".to_owned(),
            inputs: vec![ExportedInput {
                name: "x".to_owned(),
                shape: vec![2, 2],
                dtype: "f32".to_owned(),
            }],
            params: vec![],
            buffers: vec![],
            nodes: vec![node("y", op, vec![nref("x")])],
            outputs: vec!["y".to_owned()],
        };
        let err = prog.validate().unwrap_err();
        assert!(
            matches!(err, ImportError::UnsupportedOp(ref s) if s == op),
            "expected UnsupportedOp({op}), got {err:?}"
        );
    }
}

#[test]
fn e2e_import_rejects_dangling_node_input_and_undefined_output() {
    // Dangling NodeArg::Node
    let dangling_node = ExportedProgram {
        format_version: 1,
        model_name: "dangling".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![node("y", "aten.add.Tensor", vec![nref("x"), nref("ghost")])],
        outputs: vec!["y".to_owned()],
    };
    assert!(matches!(
        dangling_node.validate().unwrap_err(),
        ImportError::InvalidSchema(_)
    ));

    // Dangling NodeArg::NodeList
    let dangling_list = ExportedProgram {
        format_version: 1,
        model_name: "dangling_cat".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![node(
            "y",
            "aten.cat.default",
            vec![
                NodeArg::NodeList(vec!["x".to_owned(), "missing".to_owned()]),
                NodeArg::Int(0),
            ],
        )],
        outputs: vec!["y".to_owned()],
    };
    assert!(matches!(
        dangling_list.validate().unwrap_err(),
        ImportError::InvalidSchema(_)
    ));

    // Undefined output
    let bad_output = ExportedProgram {
        format_version: 1,
        model_name: "bad_output".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![],
        outputs: vec!["not_defined".to_owned()],
    };
    assert!(matches!(
        bad_output.validate().unwrap_err(),
        ImportError::InvalidSchema(_)
    ));

    // Duplicate SSA node name
    let dup_name = ExportedProgram {
        format_version: 1,
        model_name: "dup_ssa".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("h", "aten.relu.default", vec![nref("x")]),
            node("h", "aten.silu.default", vec![nref("x")]),
        ],
        outputs: vec!["h".to_owned()],
    };
    assert!(matches!(
        dup_name.validate().unwrap_err(),
        ImportError::InvalidSchema(_)
    ));
}

#[test]
fn e2e_import_rejects_cyclic_and_forward_referenced_graph() {
    // 1. Self-cycle: a -> a
    let self_cycle = ExportedProgram {
        format_version: 1,
        model_name: "self_cycle".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![node("a", "aten.add.Tensor", vec![nref("x"), nref("a")])],
        outputs: vec!["a".to_owned()],
    };
    assert!(matches!(
        self_cycle.validate().unwrap_err(),
        ImportError::InvalidSchema(_)
    ));

    // 2. Mutual 2-cycle: a -> b -> a
    let mutual_cycle = ExportedProgram {
        format_version: 1,
        model_name: "mutual_cycle".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
        }],
        params: vec![],
        buffers: vec![],
        nodes: vec![
            node("a", "aten.add.Tensor", vec![nref("x"), nref("b")]),
            node("b", "aten.relu.default", vec![nref("a")]),
        ],
        outputs: vec!["b".to_owned()],
    };
    assert!(matches!(
        mutual_cycle.validate().unwrap_err(),
        ImportError::InvalidSchema(_)
    ));
}

#[test]
fn e2e_import_rejects_weight_shape_mismatch_and_missing_tensor() -> Result<()> {
    let dev = cpu_device()?;
    let prog = ExportedProgram {
        format_version: 1,
        model_name: "shape_check".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![2, 4],
            dtype: "f32".to_owned(),
        }],
        params: vec![ExportedParam {
            name: "w".to_owned(),
            safetensors_key: None,
            shape: vec![3, 4],
            requires_grad: true,
        }],
        buffers: vec![ExportedParam {
            name: "b".to_owned(),
            safetensors_key: None,
            shape: vec![3],
            requires_grad: false,
        }],
        nodes: vec![node(
            "out",
            "aten.linear.default",
            vec![nref("x"), nref("w"), nref("b")],
        )],
        outputs: vec!["out".to_owned()],
    };

    // Missing param tensor
    let err_mp =
        ImportedModule::<CpuContext>::from_program_and_weights(prog.clone(), &BTreeMap::new())
            .unwrap_err();
    assert!(matches!(err_mp, ImportError::MissingTensor(ref k) if k == "w"));

    // Missing buffer tensor
    let only_w = BTreeMap::from([("w".to_owned(), Tensor::zeros(&dev, [3, 4], DType::F32)?)]);
    let err_mb = ImportedModule::from_program_and_weights(prog.clone(), &only_w).unwrap_err();
    assert!(matches!(err_mb, ImportError::MissingTensor(ref k) if k == "b"));

    // Parameter shape mismatch
    let bad_w = BTreeMap::from([
        ("w".to_owned(), Tensor::zeros(&dev, [3, 5], DType::F32)?),
        ("b".to_owned(), Tensor::zeros(&dev, [3], DType::F32)?),
    ]);
    let err_sw = ImportedModule::from_program_and_weights(prog.clone(), &bad_w).unwrap_err();
    assert!(matches!(err_sw, ImportError::InvalidSchema(_)));

    // Buffer shape mismatch
    let bad_b = BTreeMap::from([
        ("w".to_owned(), Tensor::zeros(&dev, [3, 4], DType::F32)?),
        ("b".to_owned(), Tensor::zeros(&dev, [5], DType::F32)?),
    ]);
    let err_sb = ImportedModule::from_program_and_weights(prog.clone(), &bad_b).unwrap_err();
    assert!(matches!(err_sb, ImportError::InvalidSchema(_)));

    // Runtime missing input & runtime incompatible shape mismatch during forward()
    let valid = BTreeMap::from([
        ("w".to_owned(), Tensor::zeros(&dev, [3, 4], DType::F32)?),
        ("b".to_owned(), Tensor::zeros(&dev, [3], DType::F32)?),
    ]);
    let module = ImportedModule::from_program_and_weights(prog, &valid)?;
    assert!(matches!(
        module.forward(&BTreeMap::new(), &BTreeMap::new()).unwrap_err(),
        ImportError::MissingTensor(ref k) if k == "x"
    ));
    let wrong_x = Variable::constant(Tensor::zeros(&dev, [2, 9], DType::F32)?);
    assert!(
        module.forward_single(&wrong_x).is_err(),
        "incompatible runtime input shape must error during forward"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_import_residual_and_structural_graph_metal() -> Result<()> {
    let dev = metal_device()?;
    dev.manual_seed(2007);
    let dir = tempfile::tempdir()?;

    let prog = ExportedProgram {
        format_version: 1,
        model_name: "metal_res_struct".to_owned(),
        inputs: vec![ExportedInput {
            name: "x".to_owned(),
            shape: vec![4, 8],
            dtype: "f32".to_owned(),
        }],
        params: vec![
            ExportedParam {
                name: "w1".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "b1".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
            ExportedParam {
                name: "w2".to_owned(),
                safetensors_key: None,
                shape: vec![8, 8],
                requires_grad: true,
            },
            ExportedParam {
                name: "b2".to_owned(),
                safetensors_key: None,
                shape: vec![8],
                requires_grad: true,
            },
        ],
        buffers: vec![],
        nodes: vec![
            node(
                "h",
                "aten.linear.default",
                vec![nref("x"), nref("w1"), nref("b1")],
            ),
            node(
                "a",
                "aten.narrow.default",
                vec![nref("h"), NodeArg::Int(1), NodeArg::Int(0), NodeArg::Int(4)],
            ),
            node(
                "b",
                "aten.narrow.default",
                vec![nref("h"), NodeArg::Int(1), NodeArg::Int(4), NodeArg::Int(4)],
            ),
            node("a_s", "aten.silu.default", vec![nref("a")]),
            node("b_g", "aten.gelu.default", vec![nref("b")]),
            node(
                "joined",
                "aten.cat.default",
                vec![
                    NodeArg::NodeList(vec!["a_s".to_owned(), "b_g".to_owned()]),
                    NodeArg::Int(1),
                ],
            ),
            node(
                "proj",
                "aten.linear.default",
                vec![nref("joined"), nref("w2"), nref("b2")],
            ),
            node("res", "aten.add.Tensor", vec![nref("x"), nref("proj")]),
        ],
        outputs: vec!["res".to_owned()],
    };

    let module = ImportedModule::from_program_random_init(&dev, prog.clone())?;
    let x = Variable::constant(Tensor::randn(&dev, [4, 8])?);
    let target = Variable::constant(Tensor::randn(&dev, [4, 8])?);
    let mut opt = AdamW::new(vec![ParamGroup::new(module.parameters(), 4e-2, 0.0)]);
    let l0 = module
        .forward_single(&x)?
        .mse_loss(&target)?
        .data()
        .item_f32()?;
    for _ in 0..30 {
        opt.zero_grad();
        module.forward_single(&x)?.mse_loss(&target)?.backward()?;
        opt.step()?;
    }
    let l_end = module
        .forward_single(&x)?
        .mse_loss(&target)?
        .data()
        .item_f32()?;
    assert!(
        l_end < 0.2 * l0,
        "Metal imported residual/structural graph must converge ({l0:.5} -> {l_end:.5})"
    );

    let ir_path = dir.path().join("metal_res.json");
    let st_path = dir.path().join("metal_res.safetensors");
    std::fs::write(&ir_path, prog.to_json_pretty()?)?;
    module.save_weights(&st_path)?;
    let reloaded = ImportedModule::load_from_files(&dev, &ir_path, &st_path)?;
    assert_allclose(
        "metal_import_reload",
        &reloaded.forward_single(&x)?.data().to_vec_f32()?,
        &module.forward_single(&x)?.data().to_vec_f32()?,
        1e-5,
    );
    Ok(())
}
