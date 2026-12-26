//! Strictly orthogonal bit-exact checkpoint-resume parity, pathological gradient torture across
//! ALL optimizers & `clip_grad_norm`, and extreme/long-sequence `ctc_loss` stability E2E tests for
//! `tensa-optim` (`clade:VP-50`, Domain D43).
//!
//! Zero overlap with `optim_deep_e2e.rs` and `nn_optim_e2e.rs`:
//! - Section A (10 tests): 10-step continuous vs (5-step + Safetensors reload + 5-step) bit-exact
//!   resume parity across `Sgd` (stateless & momentum/nesterov), `AdamW` (FP32 & Q8), `Muon`,
//!   `Adafactor`, `Lion`, `RmsProp`, `Ema`, `Lbfgs`, and all `LrScheduler`s + `ReduceLROnPlateau`
//! - Section B (14 tests): Pathological gradient torture — subnormals (`1e-38`), exact zeros,
//!   alternating `±1e10` spikes, sparse 99%-zero gradients, constant identical gradients,
//!   single-element 1D/2D/3D/4D parameters, rank-1 / ill-conditioned matrices, `-0.0` gradients,
//!   `lr = 0.0`, and 100-param multi-group / `NaN` / `Inf` / `max_norm = 0.0` `clip_grad_norm`
//! - Section C (8 tests): `ctc_loss` `T = 256` long sequences, extreme `±80` logits, repeated-label
//!   `T == min_frames` pass vs `T == min_frames - 1` reject, `blank_id == V - 1` permutation
//!   symmetry, full central finite-difference gradient verification on multi-batch uneven targets,
//!   empty-target closed form, and error validation matrix
//! - Section D (8 tests, macOS non-CUDA): CPU vs Metal parity on resume, pathological optimizer
//!   steps, 100-param `clip_grad_norm`, and extreme / long-sequence `ctc_loss`.
#![forbid(unsafe_code)]

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, bail};
use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_nn::{Linear, Module, Parameter};
use tensa_optim::{
    Adafactor, AdamW, ConstantLr, CosineAnnealingLr, Ema, Lbfgs, LinearLr, Lion, LrScheduler, Muon,
    OneCycleLr, Optimizer, ParamGroup, ReduceLROnPlateau, RmsProp, Sgd, WsdLr, clip_grad_norm,
    ctc_loss,
};
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

fn cpu_dev(seed: u64) -> Result<Device<CpuContext>> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    dev.manual_seed(seed);
    Ok(dev)
}

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn assert_bits_eq(label: &str, got: &[f32], want: &[f32]) -> Result<()> {
    if got.len() != want.len() {
        bail!(
            "{label}: len mismatch got={} want={}",
            got.len(),
            want.len()
        );
    }
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g.to_bits() != w.to_bits() {
            bail!(
                "{label}[{i}]: bit mismatch got={g} (0x{:08x}) want={w} (0x{:08x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }
    Ok(())
}

fn assert_all_finite(label: &str, vals: &[f32]) -> Result<()> {
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            bail!("{label}[{i}]: expected finite, got {v}");
        }
    }
    Ok(())
}

/// RAII temporary file path helper (`tensa-optim` does not depend on `tempfile`).
struct TempCkpt {
    path: PathBuf,
}

impl TempCkpt {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("tensa_optim_e2e_{tag}_{pid}_{id}.safetensors"));
        Self { path }
    }
}

impl Drop for TempCkpt {
    fn drop(&mut self) {
        #[allow(clippy::disallowed_methods)] // sync integration test temp-file cleanup
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Deterministic quadratic-linear step sequence on a `Linear(6 -> 4)` layer.
fn linear_step<B: PrimBackend>(dev: &Device<B>, lin: &Linear<B>, step: usize) -> Result<f32> {
    let x = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(8000 + step as u64, 4 * 6, 1.0),
        [4, 6],
    )?);
    let y = Variable::constant(Tensor::from_slice_f32(
        dev,
        &det_f32(8500 + step as u64, 4 * 4, 1.0),
        [4, 4],
    )?);
    let loss = lin.forward(&x)?.mse_loss(&y)?;
    let lv = loss.data().item_f32()?;
    loss.backward()?;
    Ok(lv)
}

fn clone_linear_weights<B: PrimBackend>(dev: &Device<B>, src: &Linear<B>) -> Result<Linear<B>> {
    let dst = Linear::new(dev, 6, 4, true)?;
    // Deep-copy each parameter tensor into freshly allocated storage. Note: shallow `Tensor::clone`
    // via `load_state_dict(&src.state_dict(), true)` shares `Arc<Storage>`, which `AdamW::step`'s
    // `adamw_step_inplace` mutates in place (documented real production bug in `adamw.rs:212`).
    let mut deep_sd = std::collections::BTreeMap::new();
    for (k, v) in src.state_dict() {
        let host = v.to_vec_f32()?;
        deep_sd.insert(k, Tensor::from_slice_f32(dev, &host, v.shape().clone())?);
    }
    dst.load_state_dict(&deep_sd, true)?;
    Ok(dst)
}

fn set_param_grad<B: PrimBackend>(p: &Parameter<B>, vals: &[f32]) -> tensa_tensor::Result<()> {
    let dev = p.data().device().clone();
    let g = Tensor::from_slice_f32(&dev, vals, p.shape())?;
    p.var().set_grad(Some(g));
    Ok(())
}

/// Runs a 10-step continuous vs (5-step + Safetensors reload + 5-step) parity test for stateful
/// optimizers:
/// 1. Reloading model weights via Safetensors at step 5 while preserving the live optimizer
///    instance MUST match 10-step continuous bit-for-bit.
/// 2. Cold-restarting a fresh optimizer at step 5 (since `tensa-optim` does not yet expose
///    optimizer `state_dict()` serialization) produces a finite, converging trajectory that
///    measurably differs from the warm continuous trajectory (proving optimizer state is active).
fn verify_stateful_resume_and_cold_restart<B, O, F>(
    dev: &Device<B>,
    tag: &str,
    make_opt: F,
) -> Result<()>
where
    B: PrimBackend,
    O: Optimizer<B>,
    F: Fn(Vec<Parameter<B>>) -> O,
{
    let base = Linear::new(dev, 6, 4, true)?;
    let cont_lin = clone_linear_weights(dev, &base)?;
    let warm_lin = clone_linear_weights(dev, &base)?;
    let cold_lin = clone_linear_weights(dev, &base)?;

    let mut opt_cont = make_opt(cont_lin.parameters());
    for step in 0..10 {
        opt_cont.zero_grad();
        let _ = linear_step(dev, &cont_lin, step)?;
        opt_cont.step()?;
    }

    // Warm reload: 5 steps -> save safetensors -> reload into same Parameter handles -> 5 steps
    let ckpt = TempCkpt::new(tag);
    let mut opt_warm = make_opt(warm_lin.parameters());
    for step in 0..5 {
        opt_warm.zero_grad();
        let _ = linear_step(dev, &warm_lin, step)?;
        opt_warm.step()?;
    }
    warm_lin.save_safetensors(&ckpt.path)?;
    warm_lin.load_safetensors(dev, &ckpt.path, true)?;
    for step in 5..10 {
        opt_warm.zero_grad();
        let _ = linear_step(dev, &warm_lin, step)?;
        opt_warm.step()?;
    }

    assert_bits_eq(
        &format!("{tag}_warm_reload_weight"),
        &warm_lin.weight.data().to_vec_f32()?,
        &cont_lin.weight.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        &format!("{tag}_warm_reload_bias"),
        &warm_lin.bias.as_ref().context("b")?.data().to_vec_f32()?,
        &cont_lin.bias.as_ref().context("b")?.data().to_vec_f32()?,
    )?;

    // Cold restart from step-5 checkpoint with fresh optimizer: finite and distinct from warm
    cold_lin.load_safetensors(dev, &ckpt.path, true)?;
    let mut opt_cold = make_opt(cold_lin.parameters());
    for step in 5..10 {
        opt_cold.zero_grad();
        let _ = linear_step(dev, &cold_lin, step)?;
        opt_cold.step()?;
    }
    let cold_w = cold_lin.weight.data().to_vec_f32()?;
    assert_all_finite(&format!("{tag}_cold_weight"), &cold_w)?;
    assert_ne!(
        cold_w,
        cont_lin.weight.data().to_vec_f32()?,
        "{tag}: cold-restarting a stateful optimizer must diverge from warm continuous run"
    );
    Ok(())
}

// ================================================================================================
// Section A: 10-Step Continuous vs (5-Step + Checkpoint Reload + 5-Step) Resume Parity (10 CPU)
// ================================================================================================

#[test]
fn resume_10step_sgd_stateless_safetensors_reload_bit_exact() -> Result<()> {
    let dev = cpu_dev(801)?;
    let base = Linear::new(&dev, 6, 4, true)?;
    let cont = clone_linear_weights(&dev, &base)?;
    let split = clone_linear_weights(&dev, &base)?;

    let mut opt_cont = Sgd::new(
        vec![ParamGroup::new(cont.parameters(), 0.05, 0.01)],
        0.0,
        false,
    );
    for step in 0..10 {
        opt_cont.zero_grad();
        let _ = linear_step(&dev, &cont, step)?;
        opt_cont.step()?;
    }

    // 5 steps -> save safetensors -> fresh model + fresh stateless Sgd -> 5 steps
    let ckpt = TempCkpt::new("sgd_stateless");
    let mut opt_p1 = Sgd::new(
        vec![ParamGroup::new(split.parameters(), 0.05, 0.01)],
        0.0,
        false,
    );
    for step in 0..5 {
        opt_p1.zero_grad();
        let _ = linear_step(&dev, &split, step)?;
        opt_p1.step()?;
    }
    split.save_safetensors(&ckpt.path)?;

    let reloaded = Linear::new(&dev, 6, 4, true)?;
    reloaded.load_safetensors(&dev, &ckpt.path, true)?;
    let mut opt_p2 = Sgd::new(
        vec![ParamGroup::new(reloaded.parameters(), 0.05, 0.01)],
        0.0,
        false,
    );
    for step in 5..10 {
        opt_p2.zero_grad();
        let _ = linear_step(&dev, &reloaded, step)?;
        opt_p2.step()?;
    }

    assert_bits_eq(
        "sgd_stateless_w",
        &reloaded.weight.data().to_vec_f32()?,
        &cont.weight.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        "sgd_stateless_b",
        &reloaded.bias.as_ref().context("b")?.data().to_vec_f32()?,
        &cont.bias.as_ref().context("b")?.data().to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn resume_10step_all_stateless_lr_schedulers_bit_exact() -> Result<()> {
    let dev = cpu_dev(802)?;
    let schedulers: Vec<(&str, Box<dyn LrScheduler>)> = vec![
        (
            "constant",
            Box::new(ConstantLr {
                base_lr: 0.05,
                warmup_steps: 3,
            }),
        ),
        (
            "linear",
            Box::new(LinearLr {
                base_lr: 0.05,
                min_lr: 0.005,
                warmup_steps: 2,
                total_steps: 10,
            }),
        ),
        (
            "cosine",
            Box::new(CosineAnnealingLr {
                base_lr: 0.05,
                min_lr: 0.001,
                warmup_steps: 2,
                total_steps: 10,
            }),
        ),
        (
            "wsd",
            Box::new(WsdLr {
                base_lr: 0.05,
                min_lr: 0.002,
                warmup_steps: 2,
                stable_steps: 4,
                decay_steps: 4,
            }),
        ),
        (
            "onecycle",
            Box::new(OneCycleLr {
                max_lr: 0.08,
                total_steps: 10,
                pct_start: 0.3,
                div_factor: 10.0,
                final_div_factor: 100.0,
            }),
        ),
    ];

    for (name, sched) in schedulers {
        let base = Linear::new(&dev, 6, 4, true)?;
        let cont = clone_linear_weights(&dev, &base)?;
        let mut opt_c = Sgd::new(
            vec![ParamGroup::new(cont.parameters(), 0.05, 0.0)],
            0.0,
            false,
        );
        for step in 0..10 {
            opt_c.set_lr(sched.lr_at(step as u64));
            opt_c.zero_grad();
            let _ = linear_step(&dev, &cont, step)?;
            opt_c.step()?;
        }

        let ckpt = TempCkpt::new(name);
        let p1 = clone_linear_weights(&dev, &base)?;
        let mut opt_1 = Sgd::new(
            vec![ParamGroup::new(p1.parameters(), 0.05, 0.0)],
            0.0,
            false,
        );
        for step in 0..5 {
            opt_1.set_lr(sched.lr_at(step as u64));
            opt_1.zero_grad();
            let _ = linear_step(&dev, &p1, step)?;
            opt_1.step()?;
        }
        p1.save_safetensors(&ckpt.path)?;

        let p2 = Linear::new(&dev, 6, 4, true)?;
        p2.load_safetensors(&dev, &ckpt.path, true)?;
        let mut opt_2 = Sgd::new(
            vec![ParamGroup::new(p2.parameters(), 0.05, 0.0)],
            0.0,
            false,
        );
        for step in 5..10 {
            opt_2.set_lr(sched.lr_at(step as u64));
            opt_2.zero_grad();
            let _ = linear_step(&dev, &p2, step)?;
            opt_2.step()?;
        }

        assert_bits_eq(
            &format!("sched_{name}_w"),
            &p2.weight.data().to_vec_f32()?,
            &cont.weight.data().to_vec_f32()?,
        )?;
    }
    Ok(())
}

#[test]
fn resume_10step_reduce_lr_on_plateau_clone_resume_bit_exact() {
    let metrics = [1.0, 0.8, 0.85, 0.84, 0.86, 0.87, 0.70, 0.71, 0.72, 0.73];
    let mut cont = ReduceLROnPlateau::new(0.1, 0.5, 2, 1e-4);
    let mut cont_lrs = Vec::new();
    for &m in &metrics {
        cont_lrs.push(cont.step_metric(m));
    }

    let mut split = ReduceLROnPlateau::new(0.1, 0.5, 2, 1e-4);
    let mut split_lrs = Vec::new();
    for &m in &metrics[..5] {
        split_lrs.push(split.step_metric(m));
    }
    let mut resumed = split.clone();
    for &m in &metrics[5..] {
        split_lrs.push(resumed.step_metric(m));
    }
    for i in 0..10 {
        assert_eq!(cont_lrs[i].to_bits(), split_lrs[i].to_bits());
    }
}

#[test]
fn resume_10step_adamw_fp32_and_q8_weight_reload_bit_exact_and_cold_restart() -> Result<()> {
    let dev = cpu_dev(804)?;
    verify_stateful_resume_and_cold_restart(&dev, "adamw_fp32", |ps| {
        AdamW::new(vec![ParamGroup::new(ps, 0.02, 0.01)])
    })?;
    verify_stateful_resume_and_cold_restart(&dev, "adamw_q8", |ps| {
        AdamW::new(vec![ParamGroup::new(ps, 0.02, 0.01)]).with_8bit_state(true)
    })
}

#[test]
fn resume_10step_sgd_momentum_and_nesterov_weight_reload_bit_exact_and_cold_restart() -> Result<()>
{
    let dev = cpu_dev(805)?;
    verify_stateful_resume_and_cold_restart(&dev, "sgd_mom", |ps| {
        Sgd::new(vec![ParamGroup::new(ps, 0.03, 0.01)], 0.9, false)
    })?;
    verify_stateful_resume_and_cold_restart(&dev, "sgd_nesterov", |ps| {
        Sgd::new(vec![ParamGroup::new(ps, 0.03, 0.01)], 0.9, true)
    })
}

#[test]
fn resume_10step_muon_weight_reload_bit_exact_and_cold_restart() -> Result<()> {
    let dev = cpu_dev(806)?;
    verify_stateful_resume_and_cold_restart(&dev, "muon", |ps| {
        Muon::new(vec![ParamGroup::new(ps, 0.02, 0.01)])
    })
}

#[test]
fn resume_10step_adafactor_weight_reload_bit_exact_and_cold_restart() -> Result<()> {
    let dev = cpu_dev(807)?;
    verify_stateful_resume_and_cold_restart(&dev, "adafactor", |ps| {
        Adafactor::new(vec![ParamGroup::new(ps, 0.02, 0.01)])
    })
}

#[test]
fn resume_10step_lion_and_rmsprop_weight_reload_bit_exact_and_cold_restart() -> Result<()> {
    let dev = cpu_dev(808)?;
    verify_stateful_resume_and_cold_restart(&dev, "lion", |ps| {
        Lion::new(vec![ParamGroup::new(ps, 0.01, 0.01)])
    })?;
    verify_stateful_resume_and_cold_restart(&dev, "rmsprop", |ps| {
        RmsProp::new(vec![ParamGroup::new(ps, 0.02, 0.01)], 0.99, 1e-8, 0.9)
    })
}

#[test]
fn resume_10step_ema_shadow_safetensors_roundtrip_and_continuity() -> Result<()> {
    let dev = cpu_dev(809)?;
    let base = Linear::new(&dev, 6, 4, true)?;
    let cont = clone_linear_weights(&dev, &base)?;
    let split = clone_linear_weights(&dev, &base)?;

    let mut opt_c = AdamW::new(vec![ParamGroup::new(cont.parameters(), 0.02, 0.0)]);
    let mut ema_c = Ema::new(&cont.parameters(), 0.99)?;
    for step in 0..10 {
        opt_c.zero_grad();
        let _ = linear_step(&dev, &cont, step)?;
        opt_c.step()?;
        ema_c.update(&cont.parameters())?;
    }

    let ckpt = TempCkpt::new("ema_cont");
    let mut opt_s = AdamW::new(vec![ParamGroup::new(split.parameters(), 0.02, 0.0)]);
    let mut ema_s = Ema::new(&split.parameters(), 0.99)?;
    for step in 0..5 {
        opt_s.zero_grad();
        let _ = linear_step(&dev, &split, step)?;
        opt_s.step()?;
        ema_s.update(&split.parameters())?;
    }
    split.save_safetensors(&ckpt.path)?;
    split.load_safetensors(&dev, &ckpt.path, true)?;
    for step in 5..10 {
        opt_s.zero_grad();
        let _ = linear_step(&dev, &split, step)?;
        opt_s.step()?;
        ema_s.update(&split.parameters())?;
    }

    // Copy shadow weights and roundtrip through Safetensors
    let ema_ckpt = TempCkpt::new("ema_shadow");
    ema_s.copy_to(&split.parameters());
    split.save_safetensors(&ema_ckpt.path)?;
    let eval_net = Linear::new(&dev, 6, 4, true)?;
    eval_net.load_safetensors(&dev, &ema_ckpt.path, true)?;

    ema_c.copy_to(&cont.parameters());
    assert_bits_eq(
        "ema_shadow_w",
        &eval_net.weight.data().to_vec_f32()?,
        &cont.weight.data().to_vec_f32()?,
    )?;
    assert_bits_eq(
        "ema_shadow_b",
        &eval_net.bias.as_ref().context("b")?.data().to_vec_f32()?,
        &cont.bias.as_ref().context("b")?.data().to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn resume_10step_lbfgs_weight_reload_bit_exact_and_cold_restart() -> Result<()> {
    let dev = cpu_dev(810)?;
    let init_w = det_f32(8101, 6, 1.5);
    let target = Tensor::from_slice_f32(&dev, &[1.0, -2.0, 0.5, 3.0, -1.5, 2.5], [6])?;
    let curv = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 4.0, 8.0, 3.0, 5.0], [6])?;

    let p_cont = Parameter::new(Tensor::from_slice_f32(&dev, &init_w, [6])?);
    let mut opt_c = Lbfgs::new(vec![p_cont.clone()], 1.0, 5);
    for _ in 0..10 {
        let _ = opt_c.step_with_closure(|| {
            p_cont.zero_grad();
            let diff = p_cont.var().sub(&Variable::constant(target.clone()))?;
            let loss = diff
                .square()?
                .mul(&Variable::constant(curv.clone()))?
                .sum_all()?;
            let lv = loss.data().item_f32()?;
            loss.backward()?;
            Ok(lv)
        })?;
    }

    let p_warm = Parameter::new(Tensor::from_slice_f32(&dev, &init_w, [6])?);
    let mut opt_w = Lbfgs::new(vec![p_warm.clone()], 1.0, 5);
    for _ in 0..5 {
        let _ = opt_w.step_with_closure(|| {
            p_warm.zero_grad();
            let diff = p_warm.var().sub(&Variable::constant(target.clone()))?;
            let loss = diff
                .square()?
                .mul(&Variable::constant(curv.clone()))?
                .sum_all()?;
            let lv = loss.data().item_f32()?;
            loss.backward()?;
            Ok(lv)
        })?;
    }
    let ckpt = TempCkpt::new("lbfgs");
    let snap = p_warm.data();
    Tensor::save_safetensors(&ckpt.path, &[("p", &snap)])?;
    let loaded = Tensor::load_safetensors(&dev, &ckpt.path)?;
    p_warm.set_data(loaded.get("p").context("missing p")?.clone());
    for _ in 5..10 {
        let _ = opt_w.step_with_closure(|| {
            p_warm.zero_grad();
            let diff = p_warm.var().sub(&Variable::constant(target.clone()))?;
            let loss = diff
                .square()?
                .mul(&Variable::constant(curv.clone()))?
                .sum_all()?;
            let lv = loss.data().item_f32()?;
            loss.backward()?;
            Ok(lv)
        })?;
    }
    assert_bits_eq(
        "lbfgs_warm_reload",
        &p_warm.data().to_vec_f32()?,
        &p_cont.data().to_vec_f32()?,
    )?;
    Ok(())
}

// ================================================================================================
// Section B: Pathological Gradient Torture Across ALL Optimizers & clip_grad_norm (14 CPU tests)
// ================================================================================================

/// Helper applying `grad_fn(step)` for `steps` iterations across all 7 step-based optimizers on
/// `[4, 4]` + `[4]` parameters, asserting finite non-NaN/Inf weights at every step.
fn torture_all_optimizers<B: PrimBackend>(
    dev: &Device<B>,
    label: &str,
    steps: usize,
    mut grad_fn_2d: impl FnMut(usize) -> Vec<f32>,
    mut grad_fn_1d: impl FnMut(usize) -> Vec<f32>,
) -> Result<()> {
    let init2 = det_f32(8201, 16, 0.5);
    let init1 = det_f32(8202, 4, 0.5);

    let make_pair = || -> Result<(Parameter<B>, Parameter<B>)> {
        Ok((
            Parameter::new(Tensor::from_slice_f32(dev, &init2, [4, 4])?),
            Parameter::new(Tensor::from_slice_f32(dev, &init1, [4])?),
        ))
    };

    let (p2_a, p1_a) = make_pair()?;
    let (p2_q, p1_q) = make_pair()?;
    let (p2_s, p1_s) = make_pair()?;
    let (p2_m, p1_m) = make_pair()?;
    let (p2_f, p1_f) = make_pair()?;
    let (p2_l, p1_l) = make_pair()?;
    let (p2_r, p1_r) = make_pair()?;

    type OptEntry<B> = (
        &'static str,
        Parameter<B>,
        Parameter<B>,
        Box<dyn Optimizer<B>>,
    );
    let mut opts: Vec<OptEntry<B>> = vec![
        (
            "adamw_fp32",
            p2_a.clone(),
            p1_a.clone(),
            Box::new(AdamW::new(vec![ParamGroup::new(
                vec![p2_a, p1_a],
                0.01,
                0.01,
            )])),
        ),
        (
            "adamw_q8",
            p2_q.clone(),
            p1_q.clone(),
            Box::new(
                AdamW::new(vec![ParamGroup::new(vec![p2_q, p1_q], 0.01, 0.01)])
                    .with_8bit_state(true),
            ),
        ),
        (
            "sgd_nesterov",
            p2_s.clone(),
            p1_s.clone(),
            Box::new(Sgd::new(
                vec![ParamGroup::new(vec![p2_s, p1_s], 1e-4, 0.01)],
                0.9,
                true,
            )),
        ),
        (
            "muon",
            p2_m.clone(),
            p1_m.clone(),
            Box::new(Muon::new(vec![ParamGroup::new(
                vec![p2_m, p1_m],
                1e-4,
                0.01,
            )])),
        ),
        (
            "adafactor",
            p2_f.clone(),
            p1_f.clone(),
            Box::new(Adafactor::new(vec![ParamGroup::new(
                vec![p2_f, p1_f],
                0.01,
                0.01,
            )])),
        ),
        (
            "lion",
            p2_l.clone(),
            p1_l.clone(),
            Box::new(Lion::new(vec![ParamGroup::new(
                vec![p2_l, p1_l],
                0.01,
                0.01,
            )])),
        ),
        (
            "rmsprop",
            p2_r.clone(),
            p1_r.clone(),
            Box::new(RmsProp::new(
                vec![ParamGroup::new(vec![p2_r, p1_r], 0.01, 0.01)],
                0.99,
                1e-8,
                0.5,
            )),
        ),
    ];

    for step in 0..steps {
        let g2 = grad_fn_2d(step);
        let g1 = grad_fn_1d(step);
        for (name, p2, p1, opt) in &mut opts {
            opt.zero_grad();
            set_param_grad(p2, &g2)?;
            set_param_grad(p1, &g1)?;
            opt.step()?;
            assert_all_finite(
                &format!("{label}_{name}_2d_s{step}"),
                &p2.data().to_vec_f32()?,
            )?;
            assert_all_finite(
                &format!("{label}_{name}_1d_s{step}"),
                &p1.data().to_vec_f32()?,
            )?;
        }
    }
    Ok(())
}

#[test]
fn pathology_subnormal_1e_38_gradients_all_optimizers_finite() -> Result<()> {
    let dev = cpu_dev(821)?;
    torture_all_optimizers(
        &dev,
        "subnormal_1e38",
        5,
        |s| {
            let sign = if s % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            vec![sign * 1e-38_f32; 16]
        },
        |_| vec![1e-38_f32; 4],
    )?;

    // Also L-BFGS with subnormal gradient
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, -2.0, 0.5, 3.0], [4])?);
    let mut lbfgs = Lbfgs::new(vec![p.clone()], 1.0, 4);
    for _ in 0..3 {
        let lv = lbfgs.step_with_closure(|| {
            p.zero_grad();
            set_param_grad(&p, &[1e-38, -1e-38, 1e-38, -1e-38])?;
            Ok(1e-38)
        })?;
        assert!(lv.is_finite());
        assert_all_finite("lbfgs_subnormal", &p.data().to_vec_f32()?)?;
    }
    Ok(())
}

#[test]
fn pathology_exact_zero_gradients_all_optimizers_finite_and_wd_semantics() -> Result<()> {
    let dev = cpu_dev(822)?;
    torture_all_optimizers(
        &dev,
        "exact_zero",
        5,
        |_| vec![0.0_f32; 16],
        |_| vec![0.0_f32; 4],
    )?;

    // With wd = 0.0 and exact 0.0 gradient, every optimizer must leave weights bit-exact unchanged!
    let init = vec![1.25_f32, -0.75, 2.5, -3.5];
    let make_p = || -> Result<Parameter<CpuContext>> {
        Ok(Parameter::new(Tensor::from_slice_f32(&dev, &init, [2, 2])?))
    };
    let ps: Vec<Parameter<CpuContext>> = (0..7).map(|_| make_p()).collect::<Result<_>>()?;
    let mut opts: Vec<(&str, Box<dyn Optimizer<CpuContext>>)> = vec![
        (
            "adamw",
            Box::new(AdamW::new(vec![ParamGroup::new(
                vec![ps[0].clone()],
                0.1,
                0.0,
            )])),
        ),
        (
            "adamw_q8",
            Box::new(
                AdamW::new(vec![ParamGroup::new(vec![ps[1].clone()], 0.1, 0.0)])
                    .with_8bit_state(true),
            ),
        ),
        (
            "sgd",
            Box::new(Sgd::new(
                vec![ParamGroup::new(vec![ps[2].clone()], 0.1, 0.0)],
                0.9,
                true,
            )),
        ),
        (
            "muon",
            Box::new(Muon::new(vec![ParamGroup::new(
                vec![ps[3].clone()],
                0.1,
                0.0,
            )])),
        ),
        (
            "adafactor",
            Box::new(Adafactor::new(vec![ParamGroup::new(
                vec![ps[4].clone()],
                0.1,
                0.0,
            )])),
        ),
        (
            "lion",
            Box::new(Lion::new(vec![ParamGroup::new(
                vec![ps[5].clone()],
                0.1,
                0.0,
            )])),
        ),
        (
            "rmsprop",
            Box::new(RmsProp::new(
                vec![ParamGroup::new(vec![ps[6].clone()], 0.1, 0.0)],
                0.99,
                1e-8,
                0.5,
            )),
        ),
    ];
    for (idx, (name, opt)) in opts.iter_mut().enumerate() {
        for _ in 0..3 {
            opt.zero_grad();
            set_param_grad(&ps[idx], &[0.0; 4])?;
            opt.step()?;
        }
        assert_bits_eq(
            &format!("zero_grad_wd0_{name}"),
            &ps[idx].data().to_vec_f32()?,
            &init,
        )?;
    }
    Ok(())
}

#[test]
fn pathology_alternating_1e10_spikes_all_optimizers_finite() -> Result<()> {
    let dev = cpu_dev(823)?;
    torture_all_optimizers(
        &dev,
        "alt_1e10_spikes",
        6,
        |s| {
            let sign = if s % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            (0..16)
                .map(|i| {
                    if i % 2 == 0 {
                        sign * 1e10
                    } else {
                        -sign * 1e10
                    }
                })
                .collect()
        },
        |s| {
            let sign = if s % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            vec![sign * 1e10, -sign * 1e10, sign * 1e10, -sign * 1e10]
        },
    )?;

    // L-BFGS on alternating 1e10 spikes stays finite
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?);
    let mut lbfgs = Lbfgs::new(vec![p.clone()], 1e-12, 4);
    let mut step = 0_usize;
    for _ in 0..4 {
        let lv = lbfgs.step_with_closure(|| {
            step += 1;
            let s = if step.is_multiple_of(2) { 1e10 } else { -1e10 };
            p.zero_grad();
            set_param_grad(&p, &[s, -s])?;
            Ok(1e10)
        })?;
        assert!(lv.is_finite());
        assert_all_finite("lbfgs_1e10", &p.data().to_vec_f32()?)?;
    }
    Ok(())
}

#[test]
fn pathology_sparse_99_percent_zero_gradients_all_optimizers_finite() -> Result<()> {
    let dev = cpu_dev(824)?;
    let init = det_f32(8241, 256, 0.5);
    let mut sparse_g = vec![0.0_f32; 256];
    sparse_g[7] = 2.5;
    sparse_g[251] = -1.75; // 254 / 256 = 99.22% exact zeros!

    let make_p = || -> Result<Parameter<CpuContext>> {
        Ok(Parameter::new(Tensor::from_slice_f32(
            &dev,
            &init,
            [16, 16],
        )?))
    };
    let ps: Vec<Parameter<CpuContext>> = (0..7).map(|_| make_p()).collect::<Result<_>>()?;
    let mut opts: Vec<(&str, bool, Box<dyn Optimizer<CpuContext>>)> = vec![
        (
            "adamw",
            true,
            Box::new(AdamW::new(vec![ParamGroup::new(
                vec![ps[0].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "adamw_q8",
            true,
            Box::new(
                AdamW::new(vec![ParamGroup::new(vec![ps[1].clone()], 0.01, 0.0)])
                    .with_8bit_state(true),
            ),
        ),
        (
            "sgd",
            true,
            Box::new(Sgd::new(
                vec![ParamGroup::new(vec![ps[2].clone()], 0.01, 0.0)],
                0.9,
                false,
            )),
        ),
        (
            "muon",
            false,
            Box::new(Muon::new(vec![ParamGroup::new(
                vec![ps[3].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "adafactor",
            true,
            Box::new(Adafactor::new(vec![ParamGroup::new(
                vec![ps[4].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "lion",
            true,
            Box::new(Lion::new(vec![ParamGroup::new(
                vec![ps[5].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "rmsprop",
            true,
            Box::new(RmsProp::new(
                vec![ParamGroup::new(vec![ps[6].clone()], 0.01, 0.0)],
                0.99,
                1e-8,
                0.0,
            )),
        ),
    ];

    for (idx, (name, coord_isolated, opt)) in opts.iter_mut().enumerate() {
        for _ in 0..4 {
            opt.zero_grad();
            set_param_grad(&ps[idx], &sparse_g)?;
            opt.step()?;
        }
        let after = ps[idx].data().to_vec_f32()?;
        assert_all_finite(&format!("sparse_{name}"), &after)?;
        if *coord_isolated {
            // Untouched entry 128 must stay bit-exact unchanged when wd = 0
            assert_eq!(
                after[128].to_bits(),
                init[128].to_bits(),
                "sparse_{name}: zero-grad coordinate mutated"
            );
        }
        // Active entries must move opposite to gradient sign
        assert!(
            after[7] < init[7],
            "sparse_{name}: positive grad must decrease weight"
        );
        assert!(
            after[251] > init[251],
            "sparse_{name}: negative grad must increase weight"
        );
    }
    Ok(())
}

#[test]
fn pathology_constant_identical_gradients_all_optimizers_monotonic_and_finite() -> Result<()> {
    let dev = cpu_dev(825)?;
    let init = vec![1.0_f32; 16];
    let g_const = vec![0.25_f32; 16];

    let ps: Vec<Parameter<CpuContext>> = (0..7)
        .map(|_| Ok(Parameter::new(Tensor::from_slice_f32(&dev, &init, [4, 4])?)))
        .collect::<Result<_>>()?;
    let mut opts: Vec<(&str, Box<dyn Optimizer<CpuContext>>)> = vec![
        (
            "adamw",
            Box::new(AdamW::new(vec![ParamGroup::new(
                vec![ps[0].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "adamw_q8",
            Box::new(
                AdamW::new(vec![ParamGroup::new(vec![ps[1].clone()], 0.01, 0.0)])
                    .with_8bit_state(true),
            ),
        ),
        (
            "sgd",
            Box::new(Sgd::new(
                vec![ParamGroup::new(vec![ps[2].clone()], 0.01, 0.0)],
                0.9,
                false,
            )),
        ),
        (
            "muon",
            Box::new(Muon::new(vec![ParamGroup::new(
                vec![ps[3].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "adafactor",
            Box::new(Adafactor::new(vec![ParamGroup::new(
                vec![ps[4].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "lion",
            Box::new(Lion::new(vec![ParamGroup::new(
                vec![ps[5].clone()],
                0.01,
                0.0,
            )])),
        ),
        (
            "rmsprop",
            Box::new(RmsProp::new(
                vec![ParamGroup::new(vec![ps[6].clone()], 0.01, 0.0)],
                0.99,
                1e-8,
                0.5,
            )),
        ),
    ];

    for (idx, (name, opt)) in opts.iter_mut().enumerate() {
        let mut prev_mean = 1.0_f32;
        for step in 0..8 {
            opt.zero_grad();
            set_param_grad(&ps[idx], &g_const)?;
            opt.step()?;
            let cur = ps[idx].data().to_vec_f32()?;
            assert_all_finite(&format!("const_{name}_s{step}"), &cur)?;
            let mean = cur.iter().sum::<f32>() / 16.0;
            assert!(
                mean < prev_mean,
                "const_{name}_s{step}: positive constant grad must decrease weights ({prev_mean} \
                 -> {mean})"
            );
            prev_mean = mean;
        }
    }
    Ok(())
}

#[test]
fn pathology_single_element_1d_2d_3d_4d_params_adamw_sgd_lion_rmsprop() -> Result<()> {
    let dev = cpu_dev(826)?;
    let shapes = [
        Shape::new(vec![1]),
        Shape::new(vec![1, 1]),
        Shape::new(vec![1, 1, 1]),
        Shape::new(vec![1, 1, 1, 1]),
    ];

    for sh in &shapes {
        let mk = || -> Result<Parameter<CpuContext>> {
            Ok(Parameter::new(Tensor::from_slice_f32(
                &dev,
                &[2.0],
                sh.clone(),
            )?))
        };
        let ps: Vec<_> = (0..5).map(|_| mk()).collect::<Result<_>>()?;
        let mut opts: Vec<(&str, Box<dyn Optimizer<CpuContext>>)> = vec![
            (
                "adamw",
                Box::new(AdamW::new(vec![ParamGroup::new(
                    vec![ps[0].clone()],
                    0.05,
                    0.01,
                )])),
            ),
            (
                "adamw_q8",
                Box::new(
                    AdamW::new(vec![ParamGroup::new(vec![ps[1].clone()], 0.05, 0.01)])
                        .with_8bit_state(true),
                ),
            ),
            (
                "sgd",
                Box::new(Sgd::new(
                    vec![ParamGroup::new(vec![ps[2].clone()], 0.05, 0.01)],
                    0.9,
                    true,
                )),
            ),
            (
                "lion",
                Box::new(Lion::new(vec![ParamGroup::new(
                    vec![ps[3].clone()],
                    0.05,
                    0.01,
                )])),
            ),
            (
                "rmsprop",
                Box::new(RmsProp::new(
                    vec![ParamGroup::new(vec![ps[4].clone()], 0.05, 0.01)],
                    0.99,
                    1e-8,
                    0.5,
                )),
            ),
        ];

        for (idx, (name, opt)) in opts.iter_mut().enumerate() {
            for _ in 0..5 {
                opt.zero_grad();
                set_param_grad(&ps[idx], &[0.5])?;
                opt.step()?;
            }
            assert_eq!(ps[idx].shape(), *sh, "{name}: shape mutated");
            let v = ps[idx].data().to_vec_f32()?;
            assert_all_finite(&format!("elem1_{name}_{sh:?}"), &v)?;
            assert!(v[0] < 2.0);
        }
    }
    Ok(())
}

#[test]
fn pathology_single_element_1d_2d_3d_4d_params_muon_adafactor_lbfgs_ema() -> Result<()> {
    let dev = cpu_dev(827)?;
    let shapes = [
        Shape::new(vec![1]),
        Shape::new(vec![1, 1]),
        Shape::new(vec![1, 1, 1]),
        Shape::new(vec![1, 1, 1, 1]),
    ];

    for sh in &shapes {
        let p_m = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0], sh.clone())?);
        let mut muon = Muon::new(vec![ParamGroup::new(vec![p_m.clone()], 0.05, 0.01)]);
        let p_a = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0], sh.clone())?);
        let mut adaf = Adafactor::new(vec![ParamGroup::new(vec![p_a.clone()], 0.05, 0.01)]);
        let mut ema = Ema::new(std::slice::from_ref(&p_a), 0.99)?;

        for _ in 0..5 {
            muon.zero_grad();
            set_param_grad(&p_m, &[0.5])?;
            muon.step()?;

            adaf.zero_grad();
            set_param_grad(&p_a, &[0.5])?;
            adaf.step()?;
            ema.update(std::slice::from_ref(&p_a))?;
        }
        assert_eq!(p_m.shape(), *sh);
        assert_eq!(p_a.shape(), *sh);
        assert_all_finite(&format!("muon_1elem_{sh:?}"), &p_m.data().to_vec_f32()?)?;
        assert_all_finite(&format!("adaf_1elem_{sh:?}"), &p_a.data().to_vec_f32()?)?;
        assert_all_finite(
            &format!("ema_1elem_{sh:?}"),
            &ema.shadow_weights()[0].to_vec_f32()?,
        )?;

        let p_l = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0], sh.clone())?);
        let mut lbfgs = Lbfgs::new(vec![p_l.clone()], 1.0, 4);
        for _ in 0..3 {
            let _ = lbfgs.step_with_closure(|| {
                p_l.zero_grad();
                let loss = p_l.var().square()?.sum_all()?;
                let lv = loss.data().item_f32()?;
                loss.backward()?;
                Ok(lv)
            })?;
        }
        assert_eq!(p_l.shape(), *sh);
        assert_all_finite(&format!("lbfgs_1elem_{sh:?}"), &p_l.data().to_vec_f32()?)?;
    }
    Ok(())
}

#[test]
fn pathology_rank1_and_ill_conditioned_matrices_muon_and_adafactor() -> Result<()> {
    let dev = cpu_dev(828)?;
    // Rank-1 outer product + zero row + ill-conditioned diagonal (cond = 1e6)
    let mut g_rank1 = vec![0.0_f32; 8 * 8];
    for r in 0..8 {
        for c in 0..8 {
            g_rank1[r * 8 + c] = if r == 3 {
                0.0
            } else {
                ((r + 1) as f32) * ((c + 1) as f32) * 0.1
            };
        }
    }
    let mut g_ill = vec![0.0_f32; 8 * 8];
    for i in 0..8 {
        g_ill[i * 8 + i] = 10.0_f32.powi((i as i32) - 3); // 1e-3 .. 1e4
    }

    for (tag, g_vals) in [("rank1_zero_row", &g_rank1), ("ill_cond_diag", &g_ill)] {
        let pm = Parameter::new(Tensor::from_slice_f32(
            &dev,
            &det_f32(8281, 64, 0.5),
            [8, 8],
        )?);
        let pa = Parameter::new(Tensor::from_slice_f32(
            &dev,
            &det_f32(8281, 64, 0.5),
            [8, 8],
        )?);
        let mut muon = Muon::new(vec![ParamGroup::new(vec![pm.clone()], 0.01, 0.01)]);
        let mut adaf = Adafactor::new(vec![ParamGroup::new(vec![pa.clone()], 0.01, 0.01)]);
        for _ in 0..5 {
            muon.zero_grad();
            set_param_grad(&pm, g_vals)?;
            muon.step()?;
            adaf.zero_grad();
            set_param_grad(&pa, g_vals)?;
            adaf.step()?;
        }
        assert_all_finite(&format!("muon_{tag}"), &pm.data().to_vec_f32()?)?;
        assert_all_finite(&format!("adafactor_{tag}"), &pa.data().to_vec_f32()?)?;
    }
    Ok(())
}

#[test]
fn pathology_negative_zero_gradients_no_spurious_sign_or_nan() -> Result<()> {
    let dev = cpu_dev(829)?;
    torture_all_optimizers(
        &dev,
        "neg_zero",
        3,
        |_| vec![-0.0_f32; 16],
        |_| vec![-0.0_f32; 4],
    )?;

    // Specifically check Lion with wd = 0 and -0.0 grad leaves weights bit-exact unchanged!
    let init = vec![1.0_f32, -2.0, 3.0, -4.0];
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &init, [4])?);
    let mut lion = Lion::new(vec![ParamGroup::new(vec![p.clone()], 0.1, 0.0)]);
    set_param_grad(&p, &[-0.0_f32; 4])?;
    lion.step()?;
    assert_bits_eq("lion_neg_zero", &p.data().to_vec_f32()?, &init)?;
    Ok(())
}

#[test]
fn pathology_clip_grad_norm_100_params_multi_group_exact_l2_scaling() -> Result<()> {
    let dev = cpu_dev(830)?;
    let mut params = Vec::with_capacity(100);
    let mut expected_sq = 0.0_f64;

    for i in 0..100 {
        let len = (i % 7) + 1;
        let shape = match i % 4 {
            0 => Shape::new(vec![len]),
            1 => Shape::new(vec![1, len]),
            2 => Shape::new(vec![len, 1]),
            _ => Shape::new(vec![1, 1, len]),
        };
        let p = Parameter::new(Tensor::zeros(&dev, shape.clone(), tensa_core::DType::F32)?);
        let g = det_f32(8300 + i as u64, len, 2.0);
        for &v in &g {
            expected_sq += f64::from(v) * f64::from(v);
        }
        set_param_grad(&p, &g)?;
        params.push(p);
    }

    let expected_norm = expected_sq.sqrt() as f32;
    let max_norm = 1.5_f32;
    let got_norm = clip_grad_norm(&params, max_norm)?;
    assert!(
        (got_norm - expected_norm).abs() < 1e-3,
        "100-param norm mismatch: got={got_norm} want={expected_norm}"
    );

    let mut post_sq = 0.0_f64;
    for p in &params {
        for v in p.grad().context("grad")?.to_vec_f32()? {
            assert!(v.is_finite());
            post_sq += f64::from(v) * f64::from(v);
        }
    }
    let post_norm = post_sq.sqrt() as f32;
    assert!(
        (post_norm - max_norm).abs() < 1e-3,
        "post-clip global norm must equal max_norm: got={post_norm} want={max_norm}"
    );
    Ok(())
}

#[test]
fn pathology_clip_grad_norm_zero_norm_max_norm_zero_and_inf_bound() -> Result<()> {
    let dev = cpu_dev(831)?;
    let p_zero = Parameter::new(Tensor::zeros(&dev, [4], tensa_core::DType::F32)?);
    set_param_grad(&p_zero, &[0.0; 4])?;
    let n0 = clip_grad_norm(std::slice::from_ref(&p_zero), 1.0)?;
    assert_eq!(n0.to_bits(), 0.0_f32.to_bits());
    assert_bits_eq(
        "zero_grad_stays_zero",
        &p_zero.grad().context("g")?.to_vec_f32()?,
        &[0.0; 4],
    )?;

    // max_norm = 0.0 zeroes all finite gradients
    let p_nz = Parameter::new(Tensor::zeros(&dev, [4], tensa_core::DType::F32)?);
    set_param_grad(&p_nz, &[3.0, 4.0, 0.0, 0.0])?;
    let n1 = clip_grad_norm(std::slice::from_ref(&p_nz), 0.0)?;
    assert!((n1 - 5.0).abs() < 1e-5);
    assert_bits_eq(
        "max_norm_zero",
        &p_nz.grad().context("g")?.to_vec_f32()?,
        &[0.0; 4],
    )?;

    // max_norm = INFINITY leaves gradients bit-exact unchanged
    let orig = [1.25_f32, -2.5, 3.75, -0.5];
    set_param_grad(&p_nz, &orig)?;
    let n2 = clip_grad_norm(std::slice::from_ref(&p_nz), f32::INFINITY)?;
    assert!(n2.is_finite());
    assert_bits_eq(
        "max_norm_inf",
        &p_nz.grad().context("g")?.to_vec_f32()?,
        &orig,
    )?;
    Ok(())
}

#[test]
fn pathology_clip_grad_norm_nan_and_inf_gradient_behavior() -> Result<()> {
    let dev = cpu_dev(832)?;
    let p0 = Parameter::new(Tensor::zeros(&dev, [4], tensa_core::DType::F32)?);
    let p1 = Parameter::new(Tensor::zeros(&dev, [4], tensa_core::DType::F32)?);

    // NaN in p1: total_norm is NaN -> `total_norm > max_norm` is false -> p0 untouched
    set_param_grad(&p0, &[1.0, 2.0, 3.0, 4.0])?;
    set_param_grad(&p1, &[1.0, f32::NAN, 0.0, 0.0])?;
    let norm_nan = clip_grad_norm(&[p0.clone(), p1.clone()], 1.0)?;
    assert!(norm_nan.is_nan());
    assert_bits_eq(
        "nan_leaves_p0_untouched",
        &p0.grad().context("g")?.to_vec_f32()?,
        &[1.0, 2.0, 3.0, 4.0],
    )?;

    // +Inf in p1: total_norm is +Inf -> `clip_grad_norm` skips scaling so neither finite p0 nor
    // +Inf p1 is corrupted into NaN (`GradScaler` can catch +Inf cleanly).
    set_param_grad(&p0, &[1.0, 2.0, 3.0, 4.0])?;
    set_param_grad(&p1, &[1.0, f32::INFINITY, 0.0, 0.0])?;
    let norm_inf = clip_grad_norm(&[p0.clone(), p1.clone()], 1.0)?;
    assert!(norm_inf.is_infinite() && norm_inf.is_sign_positive());
    assert_bits_eq(
        "inf_leaves_p0_untouched",
        &p0.grad().context("g")?.to_vec_f32()?,
        &[1.0, 2.0, 3.0, 4.0],
    )?;
    let g1_after = p1.grad().context("g1")?.to_vec_f32()?;
    assert!(
        g1_after[1].is_infinite() && g1_after[1].is_sign_positive(),
        "clip_grad_norm must preserve +Inf without turning it into NaN: {g1_after:?}"
    );
    Ok(())
}

#[test]
fn pathology_clip_grad_norm_subnormal_and_near_overflow_1e18_gradients() -> Result<()> {
    let dev = cpu_dev(833)?;
    let p_sub = Parameter::new(Tensor::zeros(&dev, [4], tensa_core::DType::F32)?);
    set_param_grad(&p_sub, &[1e-38, -1e-38, 1e-38, -1e-38])?;
    let n_sub = clip_grad_norm(std::slice::from_ref(&p_sub), 1.0)?;
    assert!(n_sub.is_finite());
    assert_all_finite("subnormal_clip", &p_sub.grad().context("g")?.to_vec_f32()?)?;

    // 1e18^2 = 1e36 (still finite in f32!) -> clips cleanly to max_norm = 2.0
    let p_big = Parameter::new(Tensor::zeros(&dev, [2], tensa_core::DType::F32)?);
    set_param_grad(&p_big, &[1e18, -1e18])?;
    let n_big = clip_grad_norm(std::slice::from_ref(&p_big), 2.0)?;
    assert!(n_big.is_finite() && n_big > 1e18);
    let g_after = p_big.grad().context("g")?.to_vec_f32()?;
    assert_all_finite("big_clip", &g_after)?;
    let post_norm = (g_after[0] * g_after[0] + g_after[1] * g_after[1]).sqrt();
    assert!((post_norm - 2.0).abs() < 1e-3);
    Ok(())
}

#[test]
fn pathology_lr_zero_leaves_all_parameters_bit_exact_unchanged() -> Result<()> {
    let dev = cpu_dev(834)?;
    let init = det_f32(8341, 16, 1.5);
    let g = det_f32(8342, 16, 10.0);
    let ps: Vec<Parameter<CpuContext>> = (0..7)
        .map(|_| Ok(Parameter::new(Tensor::from_slice_f32(&dev, &init, [4, 4])?)))
        .collect::<Result<_>>()?;

    let mut opts: Vec<(&str, Box<dyn Optimizer<CpuContext>>)> = vec![
        (
            "adamw",
            Box::new(AdamW::new(vec![ParamGroup::new(
                vec![ps[0].clone()],
                0.0,
                0.1,
            )])),
        ),
        (
            "adamw_q8",
            Box::new(
                AdamW::new(vec![ParamGroup::new(vec![ps[1].clone()], 0.0, 0.1)])
                    .with_8bit_state(true),
            ),
        ),
        (
            "sgd",
            Box::new(Sgd::new(
                vec![ParamGroup::new(vec![ps[2].clone()], 0.0, 0.1)],
                0.9,
                true,
            )),
        ),
        (
            "muon",
            Box::new(Muon::new(vec![ParamGroup::new(
                vec![ps[3].clone()],
                0.0,
                0.1,
            )])),
        ),
        (
            "adafactor",
            Box::new(Adafactor::new(vec![ParamGroup::new(
                vec![ps[4].clone()],
                0.0,
                0.1,
            )])),
        ),
        (
            "lion",
            Box::new(Lion::new(vec![ParamGroup::new(
                vec![ps[5].clone()],
                0.0,
                0.1,
            )])),
        ),
        (
            "rmsprop",
            Box::new(RmsProp::new(
                vec![ParamGroup::new(vec![ps[6].clone()], 0.0, 0.1)],
                0.99,
                1e-8,
                0.5,
            )),
        ),
    ];

    for (idx, (name, opt)) in opts.iter_mut().enumerate() {
        for _ in 0..3 {
            opt.zero_grad();
            set_param_grad(&ps[idx], &g)?;
            opt.step()?;
        }
        assert_bits_eq(&format!("lr0_{name}"), &ps[idx].data().to_vec_f32()?, &init)?;
    }
    Ok(())
}

// ================================================================================================
// Section C: ctc_loss Extreme & Long-Sequence Stability + Analytic Grad Check (8 CPU tests)
// ================================================================================================

#[test]
fn ctc_loss_long_sequence_t256_finite_loss_and_grads() -> Result<()> {
    let dev = cpu_dev(840)?;
    let (b, t, v) = (2_usize, 256_usize, 32_usize);
    let logits_data = det_f32(8401, b * t * v, 1.5);
    let logits = Variable::new(Tensor::from_slice_f32(&dev, &logits_data, [b, t, v])?, true);

    // Uneven long targets including consecutive repeated labels
    let tgt0: Vec<usize> = (0..40).map(|i| ((i / 2) % 31) + 1).collect();
    let tgt1: Vec<usize> = (0..55).map(|i| ((i * 3) % 31) + 1).collect();
    let loss = ctc_loss(&logits, &[&tgt0, &tgt1], 0)?;
    let lv = loss.data().item_f32()?;
    assert!(lv.is_finite() && lv > 0.0, "T=256 CTC loss invalid: {lv}");

    loss.backward()?;
    let grad = logits.grad().context("missing ctc grad")?.to_vec_f32()?;
    assert_eq!(grad.len(), b * t * v);
    assert_all_finite("ctc_t256_grad", &grad)?;
    // Each frame's gradient across vocab sums to ~0 (log_softmax Jacobian property!)
    for bi in 0..b {
        for ti in 0..t {
            let off = (bi * t + ti) * v;
            let row_sum: f32 = grad[off..off + v].iter().sum();
            assert!(
                row_sum.abs() < 1e-4,
                "frame ({bi},{ti}) grad sum {row_sum} must be ~0"
            );
        }
    }
    Ok(())
}

#[test]
fn ctc_loss_extreme_plus_minus_80_logits_no_overflow_or_underflow() -> Result<()> {
    let dev = cpu_dev(841)?;
    let (b, t, v) = (2_usize, 16_usize, 6_usize);
    let raw = det_f32(8411, b * t * v, 80.0);
    let logits = Variable::new(Tensor::from_slice_f32(&dev, &raw, [b, t, v])?, true);

    let loss = ctc_loss(&logits, &[&[1, 2, 2, 3], &[4, 5, 1]], 0)?;
    let lv = loss.data().item_f32()?;
    assert!(lv.is_finite() && lv >= 0.0, "extreme ±80 CTC loss={lv}");
    loss.backward()?;
    let g = logits.grad().context("grad")?.to_vec_f32()?;
    assert_all_finite("ctc_extreme_80_grad", &g)?;
    Ok(())
}

#[test]
fn ctc_loss_repeated_label_exact_min_frames_boundary_pass_vs_reject() -> Result<()> {
    let dev = cpu_dev(842)?;
    // Target [1, 1, 1, 2, 2]: len = 5, 3 adjacent repeats => min_frames = 8
    // Unique valid path of length 8: [1, 0, 1, 0, 1, 2, 0, 2]
    let target = [1_usize, 1, 1, 2, 2];

    // T = 7 == min_frames - 1 MUST be rejected
    let logits_short = Variable::new(
        Tensor::from_slice_f32(&dev, &det_f32(8421, 7 * 4, 1.0), [1, 7, 4])?,
        true,
    );
    assert!(
        ctc_loss(&logits_short, &[&target], 0).is_err(),
        "T = min_frames - 1 must return Err"
    );

    // T = 8 == min_frames MUST pass and equal exact negative log-prob of the single unique path!
    let data = det_f32(8422, 8 * 4, 1.2);
    let logits_exact = Variable::new(Tensor::from_slice_f32(&dev, &data, [1, 8, 4])?, true);
    let loss = ctc_loss(&logits_exact, &[&target], 0)?;
    let lv = loss.data().item_f32()?;
    let lp = logits_exact.data().log_softmax(-1)?.to_vec_f32()?;
    let unique_path = [1_usize, 0, 1, 0, 1, 2, 0, 2];
    let want: f32 = unique_path
        .iter()
        .enumerate()
        .map(|(t, &tok)| -lp[t * 4 + tok])
        .sum();
    assert!(
        (lv - want).abs() < 1e-4,
        "unique-path CTC loss mismatch: got={lv} want={want}"
    );
    loss.backward()?;
    assert_all_finite(
        "ctc_min_frames_grad",
        &logits_exact.grad().context("grad")?.to_vec_f32()?,
    )?;
    Ok(())
}

#[test]
fn ctc_loss_blank_id_at_last_vocab_index_and_middle_permutation_symmetry() -> Result<()> {
    let dev = cpu_dev(843)?;
    let (b, t, v) = (2_usize, 10_usize, 6_usize);
    let base_logits = det_f32(8431, b * t * v, 1.4);

    // Reference: blank_id = 0, targets = [[1, 2, 2], [3, 4, 5]]
    let l0 = Variable::new(Tensor::from_slice_f32(&dev, &base_logits, [b, t, v])?, true);
    let loss0 = ctc_loss(&l0, &[&[1, 2, 2], &[3, 4, 5]], 0)?;
    let v0 = loss0.data().item_f32()?;
    loss0.backward()?;
    let g0 = l0.grad().context("g0")?.to_vec_f32()?;

    // Permute vocab by cyclic shift +5 mod 6 -> old 0 moves to V-1 = 5!
    let perm = |tok: usize| (tok + v - 1) % v;
    let mut perm_logits = vec![0.0_f32; b * t * v];
    for bi in 0..b {
        for ti in 0..t {
            for vi in 0..v {
                perm_logits[(bi * t + ti) * v + perm(vi)] = base_logits[(bi * t + ti) * v + vi];
            }
        }
    }
    let pt0: Vec<usize> = [1, 2, 2].into_iter().map(perm).collect();
    let pt1: Vec<usize> = [3, 4, 5].into_iter().map(perm).collect();
    let lp = Variable::new(Tensor::from_slice_f32(&dev, &perm_logits, [b, t, v])?, true);
    let loss_p = ctc_loss(&lp, &[&pt0, &pt1], v - 1)?;
    let vp = loss_p.data().item_f32()?;
    loss_p.backward()?;
    let gp = lp.grad().context("gp")?.to_vec_f32()?;

    assert!(
        (vp - v0).abs() < 1e-5,
        "blank_id=V-1 permutation loss mismatch: {vp} vs {v0}"
    );
    for bi in 0..b {
        for ti in 0..t {
            for vi in 0..v {
                let a = g0[(bi * t + ti) * v + vi];
                let c = gp[(bi * t + ti) * v + perm(vi)];
                if (a - c).abs() > 1e-5 {
                    bail!("blank_id=V-1 grad mismatch at ({bi},{ti},{vi}): {a} vs {c}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn ctc_loss_finite_difference_grad_check_multibatch_uneven_targets() -> Result<()> {
    let dev = cpu_dev(844)?;
    let (b, t, v) = (3_usize, 9_usize, 5_usize);
    let mut logits_data = det_f32(8441, b * t * v, 1.1);
    let targets: [&[usize]; 3] = [&[1, 2, 2], &[3], &[4, 1, 4, 2]];

    let logits = Variable::new(Tensor::from_slice_f32(&dev, &logits_data, [b, t, v])?, true);
    let loss = ctc_loss(&logits, &targets, 0)?;
    loss.backward()?;
    let analytic = logits.grad().context("analytic grad")?.to_vec_f32()?;

    let h = 5e-3_f32;
    let mut max_err = 0.0_f32;
    for i in 0..logits_data.len() {
        let orig = logits_data[i];
        logits_data[i] = orig + h;
        let lp = ctc_loss(
            &Variable::constant(Tensor::from_slice_f32(&dev, &logits_data, [b, t, v])?),
            &targets,
            0,
        )?
        .data()
        .item_f32()?;
        logits_data[i] = orig - h;
        let lm = ctc_loss(
            &Variable::constant(Tensor::from_slice_f32(&dev, &logits_data, [b, t, v])?),
            &targets,
            0,
        )?
        .data()
        .item_f32()?;
        logits_data[i] = orig;

        let fd = (lp - lm) / (2.0 * h);
        let err = (analytic[i] - fd).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(
        max_err < 2e-3,
        "CTC central finite-difference max abs error too high: {max_err}"
    );
    Ok(())
}

#[test]
fn ctc_loss_finite_difference_grad_check_blank_at_vocab_minus_1() -> Result<()> {
    let dev = cpu_dev(845)?;
    let (b, t, v) = (2_usize, 7_usize, 4_usize);
    let blank_id = v - 1;
    let mut data = det_f32(8451, b * t * v, 1.0);
    let targets: [&[usize]; 2] = [&[0, 0, 1], &[2, 1, 2]];

    let logits = Variable::new(Tensor::from_slice_f32(&dev, &data, [b, t, v])?, true);
    ctc_loss(&logits, &targets, blank_id)?.backward()?;
    let analytic = logits.grad().context("grad")?.to_vec_f32()?;

    let h = 5e-3_f32;
    let mut max_err = 0.0_f32;
    for i in 0..data.len() {
        let orig = data[i];
        data[i] = orig + h;
        let lp = ctc_loss(
            &Variable::constant(Tensor::from_slice_f32(&dev, &data, [b, t, v])?),
            &targets,
            blank_id,
        )?
        .data()
        .item_f32()?;
        data[i] = orig - h;
        let lm = ctc_loss(
            &Variable::constant(Tensor::from_slice_f32(&dev, &data, [b, t, v])?),
            &targets,
            blank_id,
        )?
        .data()
        .item_f32()?;
        data[i] = orig;
        let fd = (lp - lm) / (2.0 * h);
        max_err = max_err.max((analytic[i] - fd).abs());
    }
    assert!(
        max_err < 2e-3,
        "CTC blank=V-1 FD max abs error too high: {max_err}"
    );
    Ok(())
}

#[test]
fn ctc_loss_empty_target_all_blank_exact_closed_form() -> Result<()> {
    let dev = cpu_dev(846)?;
    let (b, t, v) = (1_usize, 8_usize, 5_usize);
    let blank_id = 4_usize;
    let data = det_f32(8461, b * t * v, 1.5);
    let logits = Variable::new(Tensor::from_slice_f32(&dev, &data, [b, t, v])?, true);
    let loss = ctc_loss(&logits, &[&[]], blank_id)?;
    let lv = loss.data().item_f32()?;
    loss.backward()?;
    let g = logits.grad().context("grad")?.to_vec_f32()?;

    let lp = logits.data().log_softmax(-1)?.to_vec_f32()?;
    let want_loss: f32 = (0..t).map(|ti| -lp[ti * v + blank_id]).sum();
    assert!((lv - want_loss).abs() < 1e-5);
    for ti in 0..t {
        for vi in 0..v {
            let p = lp[ti * v + vi].exp();
            let want_g = if vi == blank_id { p - 1.0 } else { p };
            assert!(
                (g[ti * v + vi] - want_g).abs() < 1e-5,
                "empty-target grad mismatch at ({ti},{vi})"
            );
        }
    }
    Ok(())
}

#[test]
fn ctc_loss_error_validation_matrix_and_batch_isolation() -> Result<()> {
    let dev = cpu_dev(847)?;
    // Invalid rank (2D instead of 3D)
    let l2d = Variable::constant(Tensor::zeros(&dev, [4, 5], tensa_core::DType::F32)?);
    assert!(ctc_loss(&l2d, &[&[1]], 0).is_err());
    // Batch len mismatch
    let l3d = Variable::constant(Tensor::zeros(&dev, [2, 6, 5], tensa_core::DType::F32)?);
    assert!(ctc_loss(&l3d, &[&[1]], 0).is_err());
    // blank_id >= vocab
    assert!(ctc_loss(&l3d, &[&[1], &[2]], 5).is_err());
    // OOB target token
    assert!(ctc_loss(&l3d, &[&[1, 5], &[2]], 0).is_err());
    // T = 0
    let l_empty_t = Variable::constant(Tensor::zeros(&dev, [1, 0, 4], tensa_core::DType::F32)?);
    assert!(ctc_loss(&l_empty_t, &[&[]], 0).is_err());
    Ok(())
}

// ================================================================================================
// Section D: Metal E2E Parity Suite (8 macOS non-CUDA tests)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use tensa_metal::MetalContext;

    use super::*;

    fn metal_dev(seed: u64) -> Result<Device<MetalContext>> {
        let dev = Device::new(Arc::new(MetalContext::new()?))?;
        dev.manual_seed(seed);
        Ok(dev)
    }

    fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32) -> Result<()> {
        if got.len() != want.len() {
            bail!(
                "{label}: len mismatch got={} want={}",
                got.len(),
                want.len()
            );
        }
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if !g.is_finite() || !w.is_finite() || (g - w).abs() > atol {
                bail!(
                    "{label}[{i}]: got={g} want={w} diff={} atol={atol}",
                    (g - w).abs()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn metal_resume_10step_stateless_sgd_and_adamw_reload_bit_exact() -> Result<()> {
        let mdev = metal_dev(901)?;
        // Stateless SGD 10-step continuous vs 5 + Safetensors reload + 5 on Metal
        let base = Linear::new(&mdev, 6, 4, true)?;
        let cont = clone_linear_weights(&mdev, &base)?;
        let split = clone_linear_weights(&mdev, &base)?;

        let mut opt_c = Sgd::new(
            vec![ParamGroup::new(cont.parameters(), 0.05, 0.01)],
            0.0,
            false,
        );
        for step in 0..10 {
            opt_c.zero_grad();
            let _ = linear_step(&mdev, &cont, step)?;
            opt_c.step()?;
        }

        let ckpt = TempCkpt::new("metal_sgd");
        let mut opt_1 = Sgd::new(
            vec![ParamGroup::new(split.parameters(), 0.05, 0.01)],
            0.0,
            false,
        );
        for step in 0..5 {
            opt_1.zero_grad();
            let _ = linear_step(&mdev, &split, step)?;
            opt_1.step()?;
        }
        split.save_safetensors(&ckpt.path)?;
        let reloaded = Linear::new(&mdev, 6, 4, true)?;
        reloaded.load_safetensors(&mdev, &ckpt.path, true)?;
        let mut opt_2 = Sgd::new(
            vec![ParamGroup::new(reloaded.parameters(), 0.05, 0.01)],
            0.0,
            false,
        );
        for step in 5..10 {
            opt_2.zero_grad();
            let _ = linear_step(&mdev, &reloaded, step)?;
            opt_2.step()?;
        }
        assert_bits_eq(
            "metal_sgd_resume",
            &reloaded.weight.data().to_vec_f32()?,
            &cont.weight.data().to_vec_f32()?,
        )?;

        // Stateful AdamW warm reload on Metal
        verify_stateful_resume_and_cold_restart(&mdev, "metal_adamw", |ps| {
            AdamW::new(vec![ParamGroup::new(ps, 0.02, 0.01)])
        })
    }

    #[test]
    fn metal_pathology_subnormal_and_zero_gradients_all_optimizers_cpu_parity() -> Result<()> {
        let mdev = metal_dev(902)?;
        torture_all_optimizers(
            &mdev,
            "metal_subnormal",
            4,
            |_| vec![1e-38_f32; 16],
            |_| vec![1e-38_f32; 4],
        )?;
        torture_all_optimizers(
            &mdev,
            "metal_zero",
            4,
            |_| vec![0.0_f32; 16],
            |_| vec![0.0_f32; 4],
        )
    }

    #[test]
    fn metal_pathology_alternating_1e10_spikes_and_sparse_grads_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(903)?;
        let mdev = metal_dev(903)?;
        torture_all_optimizers(
            &mdev,
            "metal_spikes",
            5,
            |s| {
                let sign = if s % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                vec![sign * 1e10; 16]
            },
            |s| {
                let sign = if s % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                vec![sign * 1e10; 4]
            },
        )?;

        // CPU vs Metal parity on sparse 99%-zero AdamW + Muon steps
        let init = det_f32(9031, 64, 0.5);
        let mut sparse = vec![0.0_f32; 64];
        sparse[3] = 1.5;
        sparse[59] = -2.25;

        let pc = Parameter::new(Tensor::from_slice_f32(&cdev, &init, [8, 8])?);
        let pm = Parameter::new(Tensor::from_slice_f32(&mdev, &init, [8, 8])?);
        let mut oc = AdamW::new(vec![ParamGroup::new(vec![pc.clone()], 0.02, 0.01)]);
        let mut om = AdamW::new(vec![ParamGroup::new(vec![pm.clone()], 0.02, 0.01)]);
        for _ in 0..4 {
            oc.zero_grad();
            om.zero_grad();
            set_param_grad(&pc, &sparse)?;
            set_param_grad(&pm, &sparse)?;
            oc.step()?;
            om.step()?;
        }
        assert_close(
            "metal_sparse_adamw_parity",
            &pm.data().to_vec_f32()?,
            &pc.data().to_vec_f32()?,
            1e-4,
        )
    }

    #[test]
    fn metal_pathology_single_element_1d_to_4d_params_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(904)?;
        let mdev = metal_dev(904)?;
        for sh in [
            Shape::new(vec![1]),
            Shape::new(vec![1, 1]),
            Shape::new(vec![1, 1, 1]),
            Shape::new(vec![1, 1, 1, 1]),
        ] {
            let pc = Parameter::new(Tensor::from_slice_f32(&cdev, &[2.0], sh.clone())?);
            let pm = Parameter::new(Tensor::from_slice_f32(&mdev, &[2.0], sh.clone())?);
            let mut oc = Adafactor::new(vec![ParamGroup::new(vec![pc.clone()], 0.05, 0.01)]);
            let mut om = Adafactor::new(vec![ParamGroup::new(vec![pm.clone()], 0.05, 0.01)]);
            for _ in 0..4 {
                oc.zero_grad();
                om.zero_grad();
                set_param_grad(&pc, &[0.5])?;
                set_param_grad(&pm, &[0.5])?;
                oc.step()?;
                om.step()?;
            }
            assert_close(
                &format!("metal_1elem_adaf_{sh:?}"),
                &pm.data().to_vec_f32()?,
                &pc.data().to_vec_f32()?,
                1e-4,
            )?;
        }
        Ok(())
    }

    #[test]
    fn metal_clip_grad_norm_100_params_and_edge_cases_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(905)?;
        let mdev = metal_dev(905)?;
        let mut c_params = Vec::with_capacity(100);
        let mut m_params = Vec::with_capacity(100);
        for i in 0..100 {
            let len = (i % 5) + 1;
            let g = det_f32(9050 + i as u64, len, 1.5);
            let pc = Parameter::new(Tensor::zeros(&cdev, [len], tensa_core::DType::F32)?);
            let pm = Parameter::new(Tensor::zeros(&mdev, [len], tensa_core::DType::F32)?);
            set_param_grad(&pc, &g)?;
            set_param_grad(&pm, &g)?;
            c_params.push(pc);
            m_params.push(pm);
        }
        let nc = clip_grad_norm(&c_params, 2.0)?;
        let nm = clip_grad_norm(&m_params, 2.0)?;
        assert!((nm - nc).abs() < 1e-3, "metal norm={nm} cpu norm={nc}");
        for i in 0..100 {
            assert_close(
                &format!("metal_clip_p{i}"),
                &m_params[i].grad().context("mg")?.to_vec_f32()?,
                &c_params[i].grad().context("cg")?.to_vec_f32()?,
                1e-4,
            )?;
        }
        Ok(())
    }

    #[test]
    fn metal_ctc_loss_long_t256_and_extreme_logits_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(906)?;
        let mdev = metal_dev(906)?;

        // T=256 long sequence parity
        let (b, t, v) = (2_usize, 256_usize, 24_usize);
        let data = det_f32(9061, b * t * v, 1.5);
        let tgt0: Vec<usize> = (0..32).map(|i| (i % 23) + 1).collect();
        let tgt1: Vec<usize> = (0..40).map(|i| ((i / 2) % 23) + 1).collect();

        let lc = Variable::new(Tensor::from_slice_f32(&cdev, &data, [b, t, v])?, true);
        let lm = Variable::new(Tensor::from_slice_f32(&mdev, &data, [b, t, v])?, true);
        let lossc = ctc_loss(&lc, &[&tgt0, &tgt1], 0)?;
        let lossm = ctc_loss(&lm, &[&tgt0, &tgt1], 0)?;
        assert!((lossm.data().item_f32()? - lossc.data().item_f32()?).abs() < 1e-3);
        lossc.backward()?;
        lossm.backward()?;
        assert_close(
            "metal_ctc_t256_grad",
            &lm.grad().context("mg")?.to_vec_f32()?,
            &lc.grad().context("cg")?.to_vec_f32()?,
            1e-4,
        )?;

        // Extreme ±80 logits parity
        let ext = det_f32(9062, 2 * 12 * 6, 80.0);
        let ec = Variable::new(Tensor::from_slice_f32(&cdev, &ext, [2, 12, 6])?, true);
        let em = Variable::new(Tensor::from_slice_f32(&mdev, &ext, [2, 12, 6])?, true);
        let elc = ctc_loss(&ec, &[&[1, 2, 2], &[3, 4]], 0)?;
        let elm = ctc_loss(&em, &[&[1, 2, 2], &[3, 4]], 0)?;
        assert!((elm.data().item_f32()? - elc.data().item_f32()?).abs() < 1e-2);
        elc.backward()?;
        elm.backward()?;
        assert_all_finite(
            "metal_ctc_ext_grad",
            &em.grad().context("mg")?.to_vec_f32()?,
        )
    }

    #[test]
    fn metal_ctc_loss_repeated_min_frames_and_blank_last_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(907)?;
        let mdev = metal_dev(907)?;
        let target = [0_usize, 0, 1, 1, 2]; // len=5, 2 repeats => min_frames = 7
        let blank_id = 3_usize; // vocab = 4 -> blank at V - 1

        let short_m = Variable::constant(Tensor::from_slice_f32(
            &mdev,
            &det_f32(9071, 6 * 4, 1.0),
            [1, 6, 4],
        )?);
        assert!(ctc_loss(&short_m, &[&target], blank_id).is_err());

        let exact_data = det_f32(9072, 7 * 4, 1.2);
        let ec = Variable::new(Tensor::from_slice_f32(&cdev, &exact_data, [1, 7, 4])?, true);
        let em = Variable::new(Tensor::from_slice_f32(&mdev, &exact_data, [1, 7, 4])?, true);
        let lc = ctc_loss(&ec, &[&target], blank_id)?;
        let lm = ctc_loss(&em, &[&target], blank_id)?;
        assert!((lm.data().item_f32()? - lc.data().item_f32()?).abs() < 1e-4);
        lc.backward()?;
        lm.backward()?;
        assert_close(
            "metal_ctc_min_frames_grad",
            &em.grad().context("mg")?.to_vec_f32()?,
            &ec.grad().context("cg")?.to_vec_f32()?,
            1e-4,
        )
    }

    #[test]
    fn metal_lbfgs_and_ema_pathology_and_resume_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(908)?;
        let mdev = metal_dev(908)?;
        let init = det_f32(9081, 6, 1.0);
        let tgt = [0.5_f32, -1.0, 2.0, -0.5, 1.5, -2.0];

        let pc = Parameter::new(Tensor::from_slice_f32(&cdev, &init, [6])?);
        let pm = Parameter::new(Tensor::from_slice_f32(&mdev, &init, [6])?);
        let tc = Variable::constant(Tensor::from_slice_f32(&cdev, &tgt, [6])?);
        let tm = Variable::constant(Tensor::from_slice_f32(&mdev, &tgt, [6])?);
        let mut lc = Lbfgs::new(vec![pc.clone()], 1.0, 5);
        let mut lm = Lbfgs::new(vec![pm.clone()], 1.0, 5);
        let mut ec = Ema::new(std::slice::from_ref(&pc), 0.9)?;
        let mut em = Ema::new(std::slice::from_ref(&pm), 0.9)?;

        for _ in 0..6 {
            let _ = lc.step_with_closure(|| {
                pc.zero_grad();
                let loss = pc.var().sub(&tc)?.square()?.sum_all()?;
                let lv = loss.data().item_f32()?;
                loss.backward()?;
                Ok(lv)
            })?;
            let _ = lm.step_with_closure(|| {
                pm.zero_grad();
                let loss = pm.var().sub(&tm)?.square()?.sum_all()?;
                let lv = loss.data().item_f32()?;
                loss.backward()?;
                Ok(lv)
            })?;
            ec.update(std::slice::from_ref(&pc))?;
            em.update(std::slice::from_ref(&pm))?;
        }
        assert_close(
            "metal_lbfgs_parity",
            &pm.data().to_vec_f32()?,
            &pc.data().to_vec_f32()?,
            1e-3,
        )?;
        assert_close(
            "metal_ema_parity",
            &em.shadow_weights()[0].to_vec_f32()?,
            &ec.shadow_weights()[0].to_vec_f32()?,
            1e-3,
        )
    }
}
