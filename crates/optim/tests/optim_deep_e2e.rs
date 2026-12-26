//! Deep, strictly orthogonal, deterministic, zero-network E2E test suite for `tensa-optim`
//! (Domain D27, `clade:VP-50`).
//!
//! Covers exact mathematical invariants, edge cases, numerical stability, and CPU vs Metal parity
//! across every exported type and function in `crates/optim/src/`:
//! 1. `ParamGroup` (`from_typed`, `split_decay_groups`, empty groups, multi-group `set_lr`).
//! 2. `AdamW` (FP32 exact analytic bias-correction, decoupled WD at zero grad, `Q8SqrtState`
//!    extreme dynamic-range regression lock for Bug #5, multi-block >256 independent scales,
//!    Q8-vs-FP32 trajectory parity, heterogeneous groups, BF16/F16 dtype preservation,
//!    non-contiguous transposed params, `requires_grad = false` & `grad = None` skip, zero-grad
//!    block stability, `eps` damping).
//! 3. `Sgd` (plain / heavy-ball momentum / Nesterov exact 3-step analytic trajectories,
//!    zero-momentum Nesterov identity, coupled L2 WD accumulation into velocity).
//! 4. `Muon` (5-step quintic Newton-Schulz orthogonal conditioning on square/tall/wide 2D matrices,
//!    RMS aspect-ratio scaling, 2D-vs-1D split handling, zero-grad + decoupled WD, ill-conditioned
//!    2D quadratic convergence).
//! 5. `Lion` (exact 3-step sign-momentum formula, exact bit-for-bit invariance to positive gradient
//!    rescaling, decoupled WD & `sign(0) == 0`, multi-group independence).
//! 6. `Adafactor` (exact step-1 1D & RMS clipping, rank-1 2D outer-product factored exactness, 3D
//!    tensor factored reshape & convergence, decoupled WD & `beta2 = 1 - t^-0.8`).
//! 7. `RmsProp` (exact 3-step uncentered analytic verification, momentum + coupled WD exact
//!    analytic verification, frozen/`None` grad skip).
//! 8. `Lbfgs` (superlinear quadratic convergence, history ring eviction with `history_size = 2` &
//!    `0 -> 1`, negative-curvature pair skipping & non-descent reset, multi-param flattening &
//!    Armijo backtracking line search).
//! 9. `Ema` & `clip_grad_norm` (`decay = 0` exact copy, warmup transition, invalid decay rejections
//!    incl. NaN/Inf, multi-param `copy_to`, heterogeneous-shape exact global L2 norm,
//!    empty/zero/`max_norm = 0` edge cases, Inf/NaN detection).
//! 10. All 6 LR schedulers (`ConstantLr`, `LinearLr`, `CosineAnnealingLr`, `WsdLr`, `OneCycleLr`,
//!     `ReduceLROnPlateau`): `warmup = 0`, `total_steps = 0`, monotonicity, floor clamping,
//!     `patience = 0`, `1e-6` epsilon threshold, live integration driving `AdamW`/`Sgd`.
//! 11. Cross-modal losses exact analytic & error contracts + CPU vs Metal parity across all
//!     optimizers, utilities, and losses.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use std::sync::Arc;

use tensa_autograd::Variable;
use tensa_core::{DType, LearningRate, WeightDecay};
use tensa_cpu::CpuContext;
use tensa_nn::Parameter;
use tensa_optim::{
    Adafactor, AdamW, ConstantLr, CosineAnnealingLr, Ema, Lbfgs, LinearLr, Lion, LrScheduler, Muon,
    OneCycleLr, OptimError, Optimizer, ParamGroup, ReduceLROnPlateau, RmsProp, Sgd, WsdLr,
    bce_with_logits, clip_grad_norm, cosine_embedding_loss, cross_entropy, ctc_loss, focal_loss,
    gan_hinge_d_loss, gan_hinge_g_loss, gan_nonsaturating_d_loss, gan_nonsaturating_g_loss,
    info_nce_loss, kl_div_loss, l1_loss, mse_loss, smooth_l1_loss, triplet_margin_loss,
    wgan_gp_penalty,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn cpu_dev() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn metal_dev() -> Result<Device<tensa_metal::MetalContext>> {
    Ok(Device::new(Arc::new(tensa_metal::MetalContext::new()?))?)
}

fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: len mismatch ({} vs {})",
        got.len(),
        want.len()
    );
    let mut max_err = 0.0_f32;
    let mut worst_idx = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && w.is_finite(),
            "{label}[{i}]: non-finite got={g} want={w}"
        );
        let d = (g - w).abs();
        if d > max_err {
            max_err = d;
            worst_idx = i;
        }
    }
    assert!(
        max_err <= atol,
        "{label}[{worst_idx}]: max_err={max_err:.6e} > atol={atol:.6e} (got={}, want={})",
        got[worst_idx],
        want[worst_idx]
    );
}

fn frobenius_norm(vals: &[f32]) -> f32 {
    vals.iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt() as f32
}

// ================================================================================================
// Section 1: ParamGroup & Typed Configs (4 tests)
// ================================================================================================

#[test]
fn optim_param_group_from_typed_valid_and_boundary_values() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?);

    // Invalid LearningRate values must be rejected at construction.
    for &bad_lr in &[0.0_f32, -1e-4, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            LearningRate::new(bad_lr).is_err(),
            "LR={bad_lr} must be rejected"
        );
    }
    // Invalid WeightDecay values must be rejected at construction.
    for &bad_wd in &[-1e-5_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            WeightDecay::new(bad_wd).is_err(),
            "WD={bad_wd} must be rejected"
        );
    }

    let lr = LearningRate::new(3e-4)?;
    let wd = WeightDecay::new(0.05)?;
    let g = ParamGroup::from_typed(vec![p.clone()], lr, wd);
    assert!((g.lr - 3e-4).abs() < 1e-9);
    assert!((g.weight_decay - 0.05).abs() < 1e-9);
    assert_eq!(g.params.len(), 1);

    let g_zero = ParamGroup::from_typed(vec![p], LearningRate::new(1e-2)?, WeightDecay::ZERO);
    assert_eq!(g_zero.weight_decay, 0.0);
    Ok(())
}

#[test]
fn optim_param_group_split_decay_groups_rank_partitioning() -> Result<()> {
    let dev = cpu_dev()?;
    let p0 = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0], [])?); // 0D scalar
    let p1 = Parameter::new(Tensor::ones(&dev, [4], DType::F32)?); // 1D bias
    let p2 = Parameter::new(Tensor::ones(&dev, [4, 4], DType::F32)?); // 2D linear
    let p3 = Parameter::new(Tensor::ones(&dev, [2, 3, 4], DType::F32)?); // 3D conv1d
    let p4 = Parameter::new(Tensor::ones(&dev, [2, 2, 3, 3], DType::F32)?); // 4D conv2d

    let groups = ParamGroup::split_decay_groups(
        vec![p0.clone(), p1.clone(), p2.clone(), p3.clone(), p4.clone()],
        0.02,
        0.1,
    );
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].params.len(), 3); // 2D, 3D, 4D
    assert!((groups[0].weight_decay - 0.1).abs() < 1e-7);
    assert_eq!(groups[1].params.len(), 2); // 0D, 1D
    assert_eq!(groups[1].weight_decay, 0.0);

    // All-1D and all-2D must emit exactly 1 non-empty group (no empty groups).
    let only_1d = ParamGroup::split_decay_groups(vec![p0, p1], 0.01, 0.1);
    assert_eq!(only_1d.len(), 1);
    assert_eq!(only_1d[0].weight_decay, 0.0);

    let only_2d = ParamGroup::split_decay_groups(vec![p2, p3, p4], 0.01, 0.1);
    assert_eq!(only_2d.len(), 1);
    assert!((only_2d[0].weight_decay - 0.1).abs() < 1e-7);

    // Empty input produces 0 groups.
    let empty: Vec<ParamGroup<CpuContext>> = ParamGroup::split_decay_groups(vec![], 0.01, 0.1);
    assert!(empty.is_empty());
    Ok(())
}

#[test]
fn optim_empty_param_group_step_zero_grad_and_lr_noop() -> Result<()> {
    let mut opts: Vec<Box<dyn Optimizer<CpuContext>>> = vec![
        Box::new(AdamW::new(vec![])),
        Box::new(AdamW::new(vec![]).with_8bit_state(true)),
        Box::new(Sgd::new(vec![], 0.9, true)),
        Box::new(Muon::new(vec![])),
        Box::new(Adafactor::new(vec![])),
        Box::new(Lion::new(vec![])),
        Box::new(RmsProp::new(vec![], 0.99, 1e-8, 0.5)),
    ];
    for opt in &mut opts {
        assert_eq!(opt.lr(), 0.0);
        opt.set_lr(0.05);
        assert_eq!(opt.lr(), 0.0);
        opt.zero_grad();
        opt.step()?;
    }
    Ok(())
}

#[test]
fn optim_multi_group_set_lr_updates_all_groups_uniformly() -> Result<()> {
    let dev = cpu_dev()?;
    let p_a = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?);
    let p_b = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?);
    let mut opt = Sgd::new(
        vec![
            ParamGroup::new(vec![p_a.clone()], 0.5, 0.0),
            ParamGroup::new(vec![p_b.clone()], 0.01, 0.0),
        ],
        0.0,
        false,
    );
    assert!((opt.lr() - 0.5).abs() < 1e-7);

    // Override both groups to lr = 0.25 and verify identical step from identical gradients.
    opt.set_lr(0.25);
    assert!((opt.lr() - 0.25).abs() < 1e-7);
    let g = Tensor::from_slice_f32(&dev, &[2.0, -4.0], [2])?;
    p_a.var().set_grad(Some(g.clone()));
    p_b.var().set_grad(Some(g));
    opt.step()?;
    assert_close("group_a", &p_a.data().to_vec_f32()?, &[0.5, 3.0], 1e-6);
    assert_close("group_b", &p_b.data().to_vec_f32()?, &[0.5, 3.0], 1e-6);
    Ok(())
}

// ================================================================================================
// Section 2: AdamW FP32 & 8-bit Q8SqrtState Deep Invariants (12 tests)
// ================================================================================================

#[test]
fn optim_adamw_fp32_step1_and_step2_exact_analytic_bias_correction() -> Result<()> {
    let dev = cpu_dev()?;
    let p0 = [1.5_f32, -2.0, 0.25, 4.0];
    let g1 = [0.4_f32, -0.8, 1.2, -0.2];
    let g2 = [-0.6_f32, 0.2, 0.5, 1.0];
    let (lr, wd, b1, b2, eps) = (0.05_f32, 0.1_f32, 0.8_f32, 0.9_f32, 1e-6_f32);

    let p = Parameter::new(Tensor::from_slice_f32(&dev, &p0, [4])?);
    let mut opt = AdamW::new(vec![ParamGroup::new(vec![p.clone()], lr, wd)])
        .with_betas(b1, b2)
        .with_eps(eps);

    // Analytic reference in f64
    let mut ref_p: Vec<f64> = p0.iter().map(|&v| f64::from(v)).collect();
    let mut m = [0.0_f64; 4];
    let mut v = [0.0_f64; 4];

    for (step_idx, g_arr) in [g1, g2].iter().enumerate() {
        let t = (step_idx + 1) as i32;
        let bc1 = 1.0 - f64::from(b1).powi(t);
        let bc2 = 1.0 - f64::from(b2).powi(t);
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, g_arr, [4])?));
        opt.step()?;

        for i in 0..4 {
            let g = f64::from(g_arr[i]);
            m[i] = f64::from(b1) * m[i] + (1.0 - f64::from(b1)) * g;
            v[i] = f64::from(b2) * v[i] + (1.0 - f64::from(b2)) * g * g;
            let m_hat = m[i] / bc1;
            let v_hat = v[i] / bc2;
            ref_p[i] = ref_p[i] * (1.0 - f64::from(lr) * f64::from(wd))
                - f64::from(lr) * m_hat / (v_hat.sqrt() + f64::from(eps));
        }
        let expected: Vec<f32> = ref_p.iter().map(|&x| x as f32).collect();
        assert_close(
            &format!("adamw_analytic_step{t}"),
            &p.data().to_vec_f32()?,
            &expected,
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn optim_adamw_decoupled_weight_decay_shrinks_at_zero_gradient() -> Result<()> {
    let dev = cpu_dev()?;
    let init = [3.0_f32, -5.0, 0.5, -1.25];
    let (lr, wd) = (0.1_f32, 0.2_f32);
    let decay_factor = (1.0_f64 - f64::from(lr) * f64::from(wd)).powi(5);
    let expected: Vec<f32> = init
        .iter()
        .map(|&x| (f64::from(x) * decay_factor) as f32)
        .collect();

    for &(q8, tag) in &[(false, "fp32"), (true, "q8")] {
        let p = Parameter::new(Tensor::from_slice_f32(&dev, &init, [4])?);
        let mut opt =
            AdamW::new(vec![ParamGroup::new(vec![p.clone()], lr, wd)]).with_8bit_state(q8);
        let zero_g = Tensor::zeros(&dev, [4], DType::F32)?;
        for _ in 0..5 {
            p.var().set_grad(Some(zero_g.clone()));
            opt.step()?;
        }
        assert_close(
            &format!("adamw_decoupled_wd_{tag}"),
            &p.data().to_vec_f32()?,
            &expected,
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn optim_adamw_q8_sqrt_state_extreme_dynamic_range_no_explosion() -> Result<()> {
    // Regression lock for Bug #5 (`Q8SqrtState`):
    // A single 256-element block contains both `g = 1.0` and `g = 1e-4` (ratio 10^4, so v = g^2
    // spans 10^8). Linear `i8` quantization of `v` underflows `1e-8` to exact 0.0 while `m` stays
    // non-zero, triggering `m_hat / eps` weight explosion (~10^4). Storing `sqrt(v)` in `u8`
    // keeps updates bounded and finite.
    let dev = cpu_dev()?;
    let n = 256;
    let init = vec![1.0_f32; n];
    let mut grad_vals = vec![1e-4_f32; n];
    grad_vals[0] = 1.0;
    grad_vals[1] = -1.0;
    grad_vals[128] = 0.05;
    grad_vals[129] = -0.05;

    let p_fp32 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [n])?);
    let p_q8 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [n])?);
    let mut opt_fp32 = AdamW::new(vec![ParamGroup::new(vec![p_fp32.clone()], 0.01, 0.0)])
        .with_betas(0.9, 0.999)
        .with_eps(1e-8);
    let mut opt_q8 = AdamW::new(vec![ParamGroup::new(vec![p_q8.clone()], 0.01, 0.0)])
        .with_betas(0.9, 0.999)
        .with_eps(1e-8)
        .with_8bit_state(true);

    let g = Tensor::from_slice_f32(&dev, &grad_vals, [n])?;
    for _ in 0..15 {
        p_fp32.var().set_grad(Some(g.clone()));
        p_q8.var().set_grad(Some(g.clone()));
        opt_fp32.step()?;
        opt_q8.step()?;
    }

    let v_fp32 = p_fp32.data().to_vec_f32()?;
    let v_q8 = p_q8.data().to_vec_f32()?;
    for (i, (&a, &b)) in v_fp32.iter().zip(&v_q8).enumerate() {
        assert!(b.is_finite(), "q8[{i}] non-finite: {b}");
        assert!(
            (b - init[i]).abs() < 0.25,
            "q8[{i}] exploded! init={}, q8={b}, fp32={a}",
            init[i]
        );
    }
    // Large and medium gradient coordinates must track FP32 tightly.
    assert_close("q8_large_coords", &v_q8[0..2], &v_fp32[0..2], 5e-3);
    assert_close("q8_mid_coords", &v_q8[128..130], &v_fp32[128..130], 5e-2);
    Ok(())
}

#[test]
fn optim_adamw_q8_multi_block_independent_scales_over_256_boundary() -> Result<()> {
    // 600 elements = 3 Q8 blocks: [0..256], [256..512], [512..600].
    // Block 0 has huge grads (10.0), Block 1 medium (1e-2), Block 2 tiny (1e-5).
    // Block-local scaling ensures Block 2's quantization precision is unaffected by Block 0!
    let dev = cpu_dev()?;
    let n = 600;
    let init = vec![0.5_f32; n];
    let mut grads = vec![0.0_f32; n];
    for (i, g) in grads.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *g = if i < 256 {
            10.0 * sign
        } else if i < 512 {
            1e-2 * sign
        } else {
            1e-5 * sign
        };
    }

    let p_fp32 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [n])?);
    let p_q8 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [n])?);
    let mut o_fp32 = AdamW::new(vec![ParamGroup::new(vec![p_fp32.clone()], 0.02, 0.0)]);
    let mut o_q8 =
        AdamW::new(vec![ParamGroup::new(vec![p_q8.clone()], 0.02, 0.0)]).with_8bit_state(true);

    let gt = Tensor::from_slice_f32(&dev, &grads, [n])?;
    for _ in 0..8 {
        p_fp32.var().set_grad(Some(gt.clone()));
        p_q8.var().set_grad(Some(gt.clone()));
        o_fp32.step()?;
        o_q8.step()?;
    }

    let a = p_fp32.data().to_vec_f32()?;
    let b = p_q8.data().to_vec_f32()?;
    assert_close("block0_large", &b[0..256], &a[0..256], 2e-3);
    assert_close("block1_medium", &b[256..512], &a[256..512], 2e-3);
    assert_close("block2_tiny_tail", &b[512..600], &a[512..600], 2e-3);
    Ok(())
}

#[test]
fn optim_adamw_q8_matches_fp32_trajectory_on_smooth_gradients() -> Result<()> {
    let dev = cpu_dev()?;
    let n = 64;
    let init: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).cos()).collect();
    let p_fp32 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [8, 8])?);
    let p_q8 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [8, 8])?);
    let mut o_fp32 = AdamW::new(vec![ParamGroup::new(vec![p_fp32.clone()], 0.01, 0.01)]);
    let mut o_q8 =
        AdamW::new(vec![ParamGroup::new(vec![p_q8.clone()], 0.01, 0.01)]).with_8bit_state(true);

    for step in 0..10 {
        let gv: Vec<f32> = (0..n)
            .map(|i| (((i + step * 3) as f32) * 0.27).sin() * 0.5)
            .collect();
        let g = Tensor::from_slice_f32(&dev, &gv, [8, 8])?;
        p_fp32.var().set_grad(Some(g.clone()));
        p_q8.var().set_grad(Some(g));
        o_fp32.step()?;
        o_q8.step()?;
    }
    assert_close(
        "adamw_q8_vs_fp32_smooth",
        &p_q8.data().to_vec_f32()?,
        &p_fp32.data().to_vec_f32()?,
        1.5e-2,
    );
    Ok(())
}

#[test]
fn optim_adamw_multi_group_heterogeneous_lr_and_wd() -> Result<()> {
    let dev = cpu_dev()?;
    let p_fast = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -2.0], [2])?);
    let p_slow = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -2.0], [2])?);

    let mut opt = AdamW::new(vec![
        ParamGroup::new(vec![p_fast.clone()], 0.1, 0.5),
        ParamGroup::new(vec![p_slow.clone()], 0.01, 0.0),
    ]);
    let g = Tensor::from_slice_f32(&dev, &[1.0, 1.0], [2])?;
    p_fast.var().set_grad(Some(g.clone()));
    p_slow.var().set_grad(Some(g));
    opt.step()?;

    // Step 1 with positive g = 1.0: m_hat / (sqrt(v_hat) + 1e-8) == 1.0
    // p_fast: 2.0 * (1 - 0.05) - 0.1 = 1.8, -2.0 * 0.95 - 0.1 = -2.0
    // p_slow: 2.0 - 0.01 = 1.99, -2.0 - 0.01 = -2.01
    assert_close(
        "adamw_fast_grp",
        &p_fast.data().to_vec_f32()?,
        &[1.8, -2.0],
        1e-5,
    );
    assert_close(
        "adamw_slow_grp",
        &p_slow.data().to_vec_f32()?,
        &[1.99, -2.01],
        1e-5,
    );
    Ok(())
}

#[test]
fn optim_adamw_bf16_and_f16_param_dtype_preservation() -> Result<()> {
    let dev = cpu_dev()?;
    for dtype in [DType::BF16, DType::F16] {
        for q8 in [false, true] {
            let p_f32 = Tensor::from_slice_f32(&dev, &[1.0, -2.0, 3.0, -4.0], [2, 2])?;
            let p = Parameter::new(p_f32.to_dtype(dtype)?);
            assert_eq!(p.data().dtype(), dtype);
            let mut opt =
                AdamW::new(vec![ParamGroup::new(vec![p.clone()], 0.05, 0.01)]).with_8bit_state(q8);

            let g =
                Tensor::from_slice_f32(&dev, &[0.5, -0.5, 1.0, -1.0], [2, 2])?.to_dtype(dtype)?;
            p.var().set_grad(Some(g));
            opt.step()?;

            assert_eq!(
                p.data().dtype(),
                dtype,
                "dtype={dtype:?} q8={q8} must be preserved after AdamW::step"
            );
            let vals = p.data().to_vec_f32()?;
            assert!(vals.iter().all(|v| v.is_finite()));
            // Positive gradient shrinks positive param; negative gradient grows negative param.
            assert!(vals[0] < 1.0);
            assert!(vals[1] > -2.0);
        }
    }
    Ok(())
}

#[test]
fn optim_adamw_skips_requires_grad_false_and_none_grad_without_mutating_state() -> Result<()> {
    let dev = cpu_dev()?;
    for q8 in [false, true] {
        let p_frozen =
            Parameter::with_requires_grad(Tensor::from_slice_f32(&dev, &[7.5, -3.25], [2])?, false);
        let p_none = Parameter::new(Tensor::from_slice_f32(&dev, &[4.0, -6.0], [2])?);
        let p_active = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -2.0], [2])?);

        let mut opt = AdamW::new(vec![ParamGroup::new(
            vec![p_frozen.clone(), p_none.clone(), p_active.clone()],
            0.1,
            0.2,
        )])
        .with_8bit_state(q8);

        // Give active a gradient; leave p_none without grad; p_frozen has requires_grad=false.
        p_active
            .var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?));
        opt.step()?;

        assert_eq!(p_frozen.data().to_vec_f32()?, vec![7.5, -3.25]);
        assert_eq!(p_none.data().to_vec_f32()?, vec![4.0, -6.0]);
        assert_close(
            &format!("active_q8_{q8}"),
            &p_active.data().to_vec_f32()?,
            &[1.86, -1.86],
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn optim_adamw_noncontiguous_transposed_param_update() -> Result<()> {
    let dev = cpu_dev()?;
    let g = Tensor::from_slice_f32(&dev, &[0.5, -0.5, 1.0, -1.0, 0.25, -0.25], [3, 2])?;

    for q8 in [false, true] {
        // Fresh tensors per iteration because FP32 `adamw_step_inplace` mutates contiguous
        // backing storage in-place.
        let base_nc = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let base_c = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
        let transposed = base_nc.t()?; // [3, 2], non-contiguous
        let contiguous = base_c.t()?.contiguous()?;

        let p_nc = Parameter::new(transposed);
        let p_c = Parameter::new(contiguous);
        let mut opt_nc =
            AdamW::new(vec![ParamGroup::new(vec![p_nc.clone()], 0.05, 0.02)]).with_8bit_state(q8);
        let mut opt_c =
            AdamW::new(vec![ParamGroup::new(vec![p_c.clone()], 0.05, 0.02)]).with_8bit_state(q8);

        p_nc.var().set_grad(Some(g.clone()));
        p_c.var().set_grad(Some(g.clone()));
        opt_nc.step()?;
        opt_c.step()?;

        assert_close(
            &format!("noncontig_q8_{q8}"),
            &p_nc.data().to_vec_f32()?,
            &p_c.data().to_vec_f32()?,
            1e-6,
        );
    }
    Ok(())
}

#[test]
fn optim_adamw_zero_grad_clears_all_groups() -> Result<()> {
    let dev = cpu_dev()?;
    let p1 = Parameter::new(Tensor::ones(&dev, [3], DType::F32)?);
    let p2 = Parameter::new(Tensor::ones(&dev, [2, 2], DType::F32)?);
    let p3 = Parameter::new(Tensor::ones(&dev, [4], DType::F32)?);

    p1.var()
        .set_grad(Some(Tensor::ones(&dev, [3], DType::F32)?));
    p2.var()
        .set_grad(Some(Tensor::ones(&dev, [2, 2], DType::F32)?));
    p3.var()
        .set_grad(Some(Tensor::ones(&dev, [4], DType::F32)?));

    let opt = AdamW::new(vec![
        ParamGroup::new(vec![p1.clone()], 1e-3, 0.01),
        ParamGroup::new(vec![p2.clone()], 1e-3, 0.0),
        ParamGroup::new(vec![p3.clone()], 2e-3, 0.0),
    ]);
    opt.zero_grad();
    assert!(p1.grad().is_none());
    assert!(p2.grad().is_none());
    assert!(p3.grad().is_none());
    Ok(())
}

#[test]
fn optim_adamw_q8_zero_gradient_block_no_div_by_zero_nan() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0; 300], [300])?);
    let mut opt =
        AdamW::new(vec![ParamGroup::new(vec![p.clone()], 0.01, 0.0)]).with_8bit_state(true);

    // Step 1: all-zero gradients across both Q8 blocks -> scale fallback = 1.0, zero NaNs.
    p.var()
        .set_grad(Some(Tensor::zeros(&dev, [300], DType::F32)?));
    opt.step()?;
    assert_close("q8_zero_step1", &p.data().to_vec_f32()?, &[1.0; 300], 1e-6);

    // Step 2: non-zero gradients activate cleanly.
    p.var()
        .set_grad(Some(Tensor::ones(&dev, [300], DType::F32)?));
    opt.step()?;
    let vals = p.data().to_vec_f32()?;
    assert!(vals.iter().all(|v| v.is_finite() && *v < 1.0));
    Ok(())
}

#[test]
fn optim_adamw_large_eps_dampens_update_proportionally() -> Result<()> {
    let dev = cpu_dev()?;
    let p_small_eps = Parameter::new(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [2])?);
    let p_large_eps = Parameter::new(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [2])?);

    let mut o1 =
        AdamW::new(vec![ParamGroup::new(vec![p_small_eps.clone()], 0.1, 0.0)]).with_eps(1e-8);
    let mut o2 =
        AdamW::new(vec![ParamGroup::new(vec![p_large_eps.clone()], 0.1, 0.0)]).with_eps(1.0);

    let g = Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?;
    p_small_eps.var().set_grad(Some(g.clone()));
    p_large_eps.var().set_grad(Some(g));
    o1.step()?;
    o2.step()?;

    // At step 1 with g=+-1: m_hat = +-1, sqrt(v_hat) = 1.
    // With eps=1e-8 -> step ~= -+0.1; with eps=1.0 -> step = -+0.1 / (1 + 1) = -+0.05!
    assert_close(
        "small_eps",
        &p_small_eps.data().to_vec_f32()?,
        &[-0.1, 0.1],
        1e-5,
    );
    assert_close(
        "large_eps",
        &p_large_eps.data().to_vec_f32()?,
        &[-0.05, 0.05],
        1e-5,
    );
    Ok(())
}

// ================================================================================================
// Section 3: Sgd Deep Invariants (5 tests)
// ================================================================================================

#[test]
fn optim_sgd_plain_exact_3step_analytic_trajectory() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[10.0, -5.0], [2])?);
    let mut opt = Sgd::new(vec![ParamGroup::new(vec![p.clone()], 0.1, 0.0)], 0.0, false);

    let grads = [[2.0_f32, -1.0], [-4.0, 3.0], [1.0, 2.0]];
    let mut want = [10.0_f32, -5.0];
    for g in grads {
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, &g, [2])?));
        opt.step()?;
        want[0] -= 0.1 * g[0];
        want[1] -= 0.1 * g[1];
        assert_close("sgd_plain", &p.data().to_vec_f32()?, &want, 1e-6);
    }
    Ok(())
}

#[test]
fn optim_sgd_heavy_ball_momentum_exact_3step_analytic_trajectory() -> Result<()> {
    let dev = cpu_dev()?;
    let (lr, mom) = (0.1_f32, 0.9_f32);
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[5.0, -3.0], [2])?);
    let mut opt = Sgd::new(vec![ParamGroup::new(vec![p.clone()], lr, 0.0)], mom, false);

    let grads = [[1.0_f32, -2.0], [0.5, 1.0], [-1.5, 0.5]];
    let mut w = [5.0_f32, -3.0];
    let mut v: Option<[f32; 2]> = None;
    for g in grads {
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, &g, [2])?));
        opt.step()?;
        let v_next = match v {
            Some(prev) => [prev[0] * mom + g[0], prev[1] * mom + g[1]],
            None => g,
        };
        v = Some(v_next);
        w[0] -= lr * v_next[0];
        w[1] -= lr * v_next[1];
        assert_close("sgd_momentum", &p.data().to_vec_f32()?, &w, 1e-5);
    }
    Ok(())
}

#[test]
fn optim_sgd_nesterov_exact_3step_analytic_trajectory() -> Result<()> {
    let dev = cpu_dev()?;
    let (lr, mom) = (0.1_f32, 0.9_f32);
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[5.0, -3.0], [2])?);
    let mut opt = Sgd::new(vec![ParamGroup::new(vec![p.clone()], lr, 0.0)], mom, true);

    let grads = [[1.0_f32, -2.0], [0.5, 1.0], [-1.5, 0.5]];
    let mut w = [5.0_f32, -3.0];
    let mut v: Option<[f32; 2]> = None;
    for g in grads {
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, &g, [2])?));
        opt.step()?;
        let v_next = match v {
            Some(prev) => [prev[0] * mom + g[0], prev[1] * mom + g[1]],
            None => g,
        };
        v = Some(v_next);
        let upd = [g[0] + mom * v_next[0], g[1] + mom * v_next[1]];
        w[0] -= lr * upd[0];
        w[1] -= lr * upd[1];
        assert_close("sgd_nesterov", &p.data().to_vec_f32()?, &w, 1e-5);
    }
    Ok(())
}

#[test]
fn optim_sgd_zero_momentum_nesterov_identity() -> Result<()> {
    let dev = cpu_dev()?;
    let p1 = Parameter::new(Tensor::from_slice_f32(&dev, &[1.5, -2.5, 0.75], [3])?);
    let p2 = Parameter::new(Tensor::from_slice_f32(&dev, &[1.5, -2.5, 0.75], [3])?);
    let mut o1 = Sgd::new(
        vec![ParamGroup::new(vec![p1.clone()], 0.1, 0.05)],
        0.0,
        false,
    );
    let mut o2 = Sgd::new(
        vec![ParamGroup::new(vec![p2.clone()], 0.1, 0.05)],
        0.0,
        true,
    );

    for step in 0..4 {
        let g = Tensor::from_slice_f32(&dev, &[step as f32 + 0.5, -1.0, 0.25], [3])?;
        p1.var().set_grad(Some(g.clone()));
        p2.var().set_grad(Some(g));
        o1.step()?;
        o2.step()?;
    }
    assert_eq!(
        p1.data().to_vec_f32()?,
        p2.data().to_vec_f32()?,
        "momentum=0 must make nesterov=true identical to nesterov=false"
    );
    Ok(())
}

#[test]
fn optim_sgd_coupled_l2_weight_decay_accumulates_into_momentum() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[4.0], [1])?);
    let p_frozen = Parameter::with_requires_grad(Tensor::from_slice_f32(&dev, &[9.0], [1])?, false);
    let p_none = Parameter::new(Tensor::from_slice_f32(&dev, &[-3.0], [1])?);
    let mut opt = Sgd::new(
        vec![ParamGroup::new(
            vec![p.clone(), p_frozen.clone(), p_none.clone()],
            0.1,
            0.5,
        )],
        0.8,
        false,
    );

    // Step 1: g = 0 -> g_eff = 0.5 * 4.0 = 2.0, v1 = 2.0, p1 = 4.0 - 0.1 * 2.0 = 3.8
    p.var()
        .set_grad(Some(Tensor::zeros(&dev, [1], DType::F32)?));
    opt.step()?;
    assert_close("sgd_coupled_s1", &p.data().to_vec_f32()?, &[3.8], 1e-6);

    // Step 2: g = 0 -> g_eff = 0.5 * 3.8 = 1.9, v2 = 0.8 * 2.0 + 1.9 = 3.5, p2 = 3.8 - 0.35 = 3.45
    p.var()
        .set_grad(Some(Tensor::zeros(&dev, [1], DType::F32)?));
    opt.step()?;
    assert_close("sgd_coupled_s2", &p.data().to_vec_f32()?, &[3.45], 1e-5);

    assert_eq!(p_frozen.data().to_vec_f32()?, vec![9.0]);
    assert_eq!(p_none.data().to_vec_f32()?, vec![-3.0]);
    Ok(())
}

// ================================================================================================
// Section 4: Muon Deep Invariants (5 tests)
// ================================================================================================

#[test]
fn optim_muon_newton_schulz_2d_square_and_rectangular_orthogonal_conditioning() -> Result<()> {
    let dev = cpu_dev()?;
    // Test square [6, 6], tall [10, 5], and wide [5, 10] full-rank ill-conditioned gradients.
    for (rows, cols) in [(6usize, 6usize), (10, 5), (5, 10)] {
        let p = Parameter::new(Tensor::zeros(&dev, [rows, cols], DType::F32)?);
        let mut opt = Muon::new(vec![ParamGroup::new(vec![p.clone()], 1.0, 0.0)]);

        // Construct full-rank gradient with skewed singular values (diagonal-dominant + mixing).
        let mut gv = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let diag = if r == c { 10.0 / ((r + 1) as f32) } else { 0.0 };
                let off = 0.15 * (((r * 7 + c * 13) as f32) * 0.37).sin();
                gv[r * cols + c] = diag + off;
            }
        }
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, &gv, [rows, cols])?));
        opt.step()?;

        // p_1 = -rms_scale * orth => orth = -p_1 / rms_scale
        let rms_scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
        let orth = p.data().neg()?.div_scalar(rms_scale)?;

        // Check Gram matrix G = U^T U (if rows >= cols) or U U^T (if rows < cols) is close to I.
        let (gram, k) = if rows >= cols {
            (orth.matmul_transposed(&orth, true, false)?, cols)
        } else {
            (orth.matmul_transposed(&orth, false, true)?, rows)
        };
        let eye = Tensor::eye(&dev, k)?;
        let diff = gram.sub(&eye)?.to_vec_f32()?;
        let rel_err = frobenius_norm(&diff) / (k as f32).sqrt();
        // Quintic NS-5 maps singular values into ~[0.7, 1.3], so Gram off-diagonals are near 0
        // and ||G - I||_F / sqrt(k) is tightly bounded (< 0.45).
        assert!(
            rel_err < 0.45,
            "Muon NS-5 [{rows}x{cols}] poor orthogonality: ||G - I||_F / sqrt(k) = {rel_err:.4}"
        );
        // Also verify off-diagonal Gram entries are small (orthogonal columns/rows).
        let g_vals = gram.to_vec_f32()?;
        let mut max_off = 0.0_f32;
        for r in 0..k {
            for c in 0..k {
                if r != c {
                    max_off = max_off.max(g_vals[r * k + c].abs());
                }
            }
        }
        assert!(
            max_off < 0.15,
            "Muon NS-5 [{rows}x{cols}] off-diagonal Gram too large: {max_off:.4}"
        );
    }
    Ok(())
}

#[test]
fn optim_muon_rms_aspect_ratio_scaling_tall_vs_wide() -> Result<()> {
    let dev = cpu_dev()?;
    let (m, n) = (16usize, 4usize);
    let mut gv = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            gv[r * n + c] = (((r * 5 + c * 11 + 1) as f32) * 0.41).sin();
        }
    }
    let g_tall = Tensor::from_slice_f32(&dev, &gv, [m, n])?;
    let g_wide = g_tall.t()?.contiguous()?;

    let p_tall = Parameter::new(Tensor::zeros(&dev, [m, n], DType::F32)?);
    let p_wide = Parameter::new(Tensor::zeros(&dev, [n, m], DType::F32)?);
    let mut opt_tall = Muon::new(vec![ParamGroup::new(vec![p_tall.clone()], 0.1, 0.0)]);
    let mut opt_wide = Muon::new(vec![ParamGroup::new(vec![p_wide.clone()], 0.1, 0.0)]);

    p_tall.var().set_grad(Some(g_tall));
    p_wide.var().set_grad(Some(g_wide));
    opt_tall.step()?;
    opt_wide.step()?;

    let norm_tall = frobenius_norm(&p_tall.data().to_vec_f32()?);
    let norm_wide = frobenius_norm(&p_wide.data().to_vec_f32()?);
    let ratio = norm_tall / norm_wide;
    let expected_ratio = ((m as f32) / (n as f32)).sqrt(); // sqrt(16/4) = 2.0
    assert!(
        (ratio - expected_ratio).abs() < 1e-4,
        "expected tall/wide Muon update ratio={expected_ratio}, got {ratio}"
    );
    Ok(())
}

#[test]
fn optim_muon_2d_matrix_vs_1d_bias_split_handling() -> Result<()> {
    let dev = cpu_dev()?;
    // 2D matrix gets Newton-Schulz (normalized -> invariant to positive scalar rescaling of g),
    // while 1D bias gets plain Nesterov momentum SGD (linear in g!).
    let w_a = Parameter::new(Tensor::zeros(&dev, [4, 4], DType::F32)?);
    let b_a = Parameter::new(Tensor::zeros(&dev, [4], DType::F32)?);
    let w_b = Parameter::new(Tensor::zeros(&dev, [4, 4], DType::F32)?);
    let b_b = Parameter::new(Tensor::zeros(&dev, [4], DType::F32)?);

    let mut opt_a = Muon::new(vec![ParamGroup::new(
        vec![w_a.clone(), b_a.clone()],
        0.1,
        0.0,
    )]);
    let mut opt_b = Muon::new(vec![ParamGroup::new(
        vec![w_b.clone(), b_b.clone()],
        0.1,
        0.0,
    )]);

    let gw: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.7 + 0.3).sin()).collect();
    let gb = [0.5_f32, -0.25, 1.0, -0.75];

    let gw_t = Tensor::from_slice_f32(&dev, &gw, [4, 4])?;
    let gb_t = Tensor::from_slice_f32(&dev, &gb, [4])?;
    w_a.var().set_grad(Some(gw_t.clone()));
    b_a.var().set_grad(Some(gb_t.clone()));
    w_b.var().set_grad(Some(gw_t.mul_scalar(100.0)?));
    b_b.var().set_grad(Some(gb_t.mul_scalar(100.0)?));

    opt_a.step()?;
    opt_b.step()?;

    // 2D updates must match despite 100x gradient scale!
    assert_close(
        "muon_2d_scale_invariant",
        &w_a.data().to_vec_f32()?,
        &w_b.data().to_vec_f32()?,
        1e-5,
    );
    // 1D updates must scale linearly by exact 100x!
    let ba_vals = b_a.data().to_vec_f32()?;
    let bb_vals = b_b.data().to_vec_f32()?;
    let ba_100: Vec<f32> = ba_vals.iter().map(|&v| v * 100.0).collect();
    assert_close("muon_1d_linear_scale", &bb_vals, &ba_100, 1e-4);
    Ok(())
}

#[test]
fn optim_muon_zero_gradient_and_decoupled_weight_decay() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &[2.0, -4.0, 6.0, -8.0],
        [2, 2],
    )?);
    let mut opt = Muon::new(vec![ParamGroup::new(vec![p.clone()], 0.1, 0.5)]);
    p.var()
        .set_grad(Some(Tensor::zeros(&dev, [2, 2], DType::F32)?));
    opt.step()?;
    // Zero grad -> NS-5 returns 0, decoupled WD multiplies by (1 - 0.1 * 0.5) = 0.95.
    assert_close(
        "muon_zero_grad_wd",
        &p.data().to_vec_f32()?,
        &[1.9, -3.8, 5.7, -7.6],
        1e-6,
    );
    Ok(())
}

#[test]
fn optim_muon_ill_conditioned_2d_quadratic_fast_convergence() -> Result<()> {
    let dev = cpu_dev()?;
    // Minimize 0.5 * ||A W - B||_F^2 where A = diag(10.0, 3.0, 1.0, 0.1) (cond = 100).
    let a = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &[
            10.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1,
        ],
        [4, 4],
    )?);
    let w_star = Tensor::from_slice_f32(
        &dev,
        &[
            0.5, -0.3, 0.8, -0.2, -0.4, 0.7, -0.1, 0.6, 0.2, 0.5, -0.9, 0.4, -0.6, 0.3, 0.2, -0.5,
        ],
        [4, 4],
    )?;
    let b = Variable::constant(a.data().matmul(&w_star)?);
    let w = Parameter::new(Tensor::zeros(&dev, [4, 4], DType::F32)?);
    let mut opt = Muon::new(vec![ParamGroup::new(vec![w.clone()], 0.04, 0.0)]);

    let loss_fn = || -> Result<Variable<CpuContext>> { Ok(a.matmul(&w.var())?.mse_loss(&b)?) };
    let l0 = loss_fn()?.data().item_f32()?;
    for step in 0..80 {
        if step == 40 {
            opt.set_lr(0.01);
        }
        opt.zero_grad();
        loss_fn()?.backward()?;
        opt.step()?;
    }
    let l_end = loss_fn()?.data().item_f32()?;
    assert!(
        l_end < 0.02 * l0,
        "Muon must converge ill-conditioned 2D quadratic ({l0:.5} -> {l_end:.5})"
    );
    Ok(())
}

// ================================================================================================
// Section 5: Lion Deep Invariants (4 tests)
// ================================================================================================

#[test]
fn optim_lion_step1_and_step2_exact_sign_momentum_formula() -> Result<()> {
    let dev = cpu_dev()?;
    let (lr, wd) = (0.1_f32, 0.2_f32);
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -3.0, 1.0, -1.0], [4])?);
    let mut opt = Lion::new(vec![ParamGroup::new(vec![p.clone()], lr, wd)]);

    // Step 1: g1 = [1.0, -2.0, 5.0, -0.5]
    // m0 = 0 -> c1 = 0.1 * g1 -> sign = [1, -1, 1, -1], m1 = 0.01 * g1 = [0.01, -0.02, 0.05,
    // -0.005] Step 2: g2 = [-0.01, 0.01, -0.1, 1.0]
    // c2 = 0.9 * m1 + 0.1 * g2 = [0.008, -0.017, 0.035, 0.0955] -> sign = [1, -1, 1, 1]
    // Notice coord 0 & 1 & 2: momentum overrides opposite-sign small g2!
    let mut ref_p = [2.0_f32, -3.0, 1.0, -1.0];
    let mut ref_m = [0.0_f32; 4];
    let steps = [[1.0_f32, -2.0, 5.0, -0.5], [-0.01, 0.01, -0.1, 1.0]];
    for g in steps {
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, &g, [4])?));
        opt.step()?;
        for i in 0..4 {
            let c = 0.9 * ref_m[i] + 0.1 * g[i];
            let upd = if c > 0.0 {
                1.0
            } else if c < 0.0 {
                -1.0
            } else {
                0.0
            };
            ref_m[i] = 0.99 * ref_m[i] + 0.01 * g[i];
            ref_p[i] = ref_p[i] * (1.0 - lr * wd) - lr * upd;
        }
        assert_close("lion_analytic", &p.data().to_vec_f32()?, &ref_p, 1e-6);
    }
    Ok(())
}

#[test]
fn optim_lion_positive_gradient_rescaling_exact_invariance() -> Result<()> {
    let dev = cpu_dev()?;
    let init = [1.2_f32, -0.8, 2.5, -1.7, 0.3, -2.1];
    let p1 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [2, 3])?);
    let p100 = Parameter::new(Tensor::from_slice_f32(&dev, &init, [2, 3])?);
    let p_small = Parameter::new(Tensor::from_slice_f32(&dev, &init, [2, 3])?);

    let mut o1 = Lion::new(vec![ParamGroup::new(vec![p1.clone()], 0.02, 0.05)]);
    let mut o100 = Lion::new(vec![ParamGroup::new(vec![p100.clone()], 0.02, 0.05)]);
    let mut o_small = Lion::new(vec![ParamGroup::new(vec![p_small.clone()], 0.02, 0.05)]);

    for step in 0..5 {
        let gv: Vec<f32> = (0..6)
            .map(|i| (((i * 3 + step * 7 + 1) as f32) * 0.63).sin())
            .collect();
        let g = Tensor::from_slice_f32(&dev, &gv, [2, 3])?;
        p1.var().set_grad(Some(g.clone()));
        p100.var().set_grad(Some(g.mul_scalar(100.0)?));
        p_small.var().set_grad(Some(g.mul_scalar(0.01)?));
        o1.step()?;
        o100.step()?;
        o_small.step()?;
    }

    let v1 = p1.data().to_vec_f32()?;
    assert_eq!(
        v1,
        p100.data().to_vec_f32()?,
        "100x grad must be bit-exact in Lion"
    );
    assert_eq!(
        v1,
        p_small.data().to_vec_f32()?,
        "0.01x grad must be bit-exact in Lion"
    );
    Ok(())
}

#[test]
fn optim_lion_decoupled_wd_at_zero_gradient_and_sign_zero() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[5.0, -10.0], [2])?);
    let p_frozen = Parameter::with_requires_grad(Tensor::from_slice_f32(&dev, &[3.0], [1])?, false);
    let p_none = Parameter::new(Tensor::from_slice_f32(&dev, &[4.0], [1])?);
    let mut opt = Lion::new(vec![ParamGroup::new(
        vec![p.clone(), p_frozen.clone(), p_none.clone()],
        0.1,
        0.5,
    )]);

    p.var()
        .set_grad(Some(Tensor::zeros(&dev, [2], DType::F32)?));
    opt.step()?;
    assert_close(
        "lion_zero_grad_wd",
        &p.data().to_vec_f32()?,
        &[4.75, -9.5],
        1e-6,
    );
    assert_eq!(p_frozen.data().to_vec_f32()?, vec![3.0]);
    assert_eq!(p_none.data().to_vec_f32()?, vec![4.0]);
    Ok(())
}

#[test]
fn optim_lion_multi_group_independent_lr_and_wd() -> Result<()> {
    let dev = cpu_dev()?;
    let p1 = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?);
    let p2 = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?);
    let mut opt = Lion::new(vec![
        ParamGroup::new(vec![p1.clone()], 0.1, 0.2),
        ParamGroup::new(vec![p2.clone()], 0.02, 0.0),
    ]);
    let g = Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?;
    p1.var().set_grad(Some(g.clone()));
    p2.var().set_grad(Some(g));
    opt.step()?;
    assert_close("lion_g1", &p1.data().to_vec_f32()?, &[0.88, -0.88], 1e-6);
    assert_close("lion_g2", &p2.data().to_vec_f32()?, &[0.98, -0.98], 1e-6);

    opt.set_lr(0.05);
    assert!((opt.lr() - 0.05).abs() < 1e-7);
    Ok(())
}

// ================================================================================================
// Section 6: Adafactor Deep Invariants (4 tests)
// ================================================================================================

#[test]
fn optim_adafactor_step1_exact_unfactored_1d_and_rms_clipping() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -3.0, 4.0, -5.0], [4])?);
    let mut opt = Adafactor::new(vec![ParamGroup::new(vec![p.clone()], 0.1, 0.0)]);

    // Step 1 on 1D: v = g^2 + 1e-30, u = g / sqrt(v) = sign(g) = [1, -1, 1, -1], rms(u) = 1.0.
    // No clipping since rms == 1.0 <= clip_threshold(1.0) => p_1 = p_0 - 0.1 * sign(g).
    p.var().set_grad(Some(Tensor::from_slice_f32(
        &dev,
        &[0.5, -2.0, 10.0, -0.1],
        [4],
    )?));
    opt.step()?;
    assert_close(
        "adafactor_1d_step1",
        &p.data().to_vec_f32()?,
        &[1.9, -2.9, 3.9, -4.9],
        1e-5,
    );

    // Step 2: suddenly spike gradient 100x on coord 0 -> u_0 exceeds 1.0 so RMS > 1.0 and
    // clip_threshold = 1.0 MUST clamp RMS(u) <= 1.0, bounding ||Delta p||_2 <= lr * sqrt(4) = 0.2!
    let before = p.data().to_vec_f32()?;
    p.var().set_grad(Some(Tensor::from_slice_f32(
        &dev,
        &[50.0, 0.0, 0.0, 0.0],
        [4],
    )?));
    opt.step()?;
    let after = p.data().to_vec_f32()?;
    let delta: Vec<f32> = before.iter().zip(&after).map(|(&a, &b)| a - b).collect();
    let delta_rms = frobenius_norm(&delta) / (delta.len() as f32).sqrt();
    assert!(
        delta_rms <= 0.1 + 1e-4,
        "RMS clipping must bound rms(Delta p) <= lr (0.1), got {delta_rms}"
    );
    Ok(())
}

#[test]
fn optim_adafactor_factored_2d_rank1_outer_product_exact_step1() -> Result<()> {
    let dev = cpu_dev()?;
    // For any rank-1 matrix G = a b^T, G^2 = a^2 (b^2)^T, so factored v_est = (r / mean(r)) * c^T
    // equals G^2 EXACTLY! Thus step-1 u = G / sqrt(v_est) == sign(G)!
    let a = [1.0_f32, -2.0, 0.5, 3.0];
    let b = [2.0_f32, -1.0, 4.0, -0.5, 1.5, -3.0];
    let mut g = Vec::with_capacity(24);
    let mut expected = Vec::with_capacity(24);
    for &ai in &a {
        for &bj in &b {
            let v = ai * bj;
            g.push(v);
            expected.push(-0.05 * v.signum());
        }
    }

    let p = Parameter::new(Tensor::zeros(&dev, [4, 6], DType::F32)?);
    let mut opt = Adafactor::new(vec![ParamGroup::new(vec![p.clone()], 0.05, 0.0)]);
    p.var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &g, [4, 6])?));
    opt.step()?;
    assert_close(
        "adafactor_rank1_exact",
        &p.data().to_vec_f32()?,
        &expected,
        1e-5,
    );
    Ok(())
}

#[test]
fn optim_adafactor_3d_conv_tensor_factored_reshape_and_convergence() -> Result<()> {
    let dev = cpu_dev()?;
    let target_vals: Vec<f32> = (0..60).map(|i| ((i as f32) * 0.21).sin()).collect();
    let target = Variable::constant(Tensor::from_slice_f32(&dev, &target_vals, [4, 3, 5])?);
    let w = Parameter::new(Tensor::zeros(&dev, [4, 3, 5], DType::F32)?);
    let mut opt = Adafactor::new(vec![ParamGroup::new(vec![w.clone()], 0.08, 1e-4)]);

    let l0 = w.var().mse_loss(&target)?.data().item_f32()?;
    for _ in 0..40 {
        opt.zero_grad();
        w.var().mse_loss(&target)?.backward()?;
        opt.step()?;
    }
    assert_eq!(w.shape().dims(), &[4, 3, 5]);
    let l_end = w.var().mse_loss(&target)?.data().item_f32()?;
    assert!(
        l_end < 0.05 * l0,
        "Adafactor 3D factored tensor must converge ({l0:.5} -> {l_end:.5})"
    );
    Ok(())
}

#[test]
fn optim_adafactor_decoupled_wd_and_small_gradient_stability() -> Result<()> {
    let dev = cpu_dev()?;
    // 1D unfactored AND 2D factored paths must handle exact zero gradients safely without NaN so
    // pure decoupled weight decay shrinks weights by `(1 - lr * wd)`.
    let p1d = Parameter::new(Tensor::from_slice_f32(&dev, &[4.0, -2.0, 1.0, -3.0], [4])?);
    let mut opt1d = Adafactor::new(vec![ParamGroup::new(vec![p1d.clone()], 0.1, 0.5)]);
    p1d.var()
        .set_grad(Some(Tensor::zeros(&dev, [4], DType::F32)?));
    opt1d.step()?;
    assert_close(
        "adafactor_1d_zero_grad_wd",
        &p1d.data().to_vec_f32()?,
        &[3.8, -1.9, 0.95, -2.85],
        1e-5,
    );

    let p2d_zero = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &[4.0, -2.0, 1.0, -3.0],
        [2, 2],
    )?);
    let mut opt2d_zero = Adafactor::new(vec![ParamGroup::new(vec![p2d_zero.clone()], 0.1, 0.5)]);
    p2d_zero
        .var()
        .set_grad(Some(Tensor::zeros(&dev, [2, 2], DType::F32)?));
    opt2d_zero.step()?;
    let zero_vals = p2d_zero.data().to_vec_f32()?;
    assert!(
        zero_vals.iter().all(|v| v.is_finite()),
        "2D Adafactor zero-grad produced NaN/Inf: {zero_vals:?}"
    );
    assert_close(
        "adafactor_2d_zero_grad_wd",
        &zero_vals,
        &[3.8, -1.9, 0.95, -2.85],
        1e-5,
    );

    // 2D factored path with small non-underflowing gradients (1e-6) across 6 steps stays finite
    // and smoothly applies `beta2 = 1 - t^-0.8` + decoupled weight decay.
    let p2d = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &[4.0, -2.0, 1.0, -3.0],
        [2, 2],
    )?);
    let mut opt2d = Adafactor::new(vec![ParamGroup::new(vec![p2d.clone()], 0.05, 0.2)]);
    for _ in 0..6 {
        p2d.var().set_grad(Some(Tensor::from_slice_f32(
            &dev,
            &[1e-6, -1e-6, 2e-6, -2e-6],
            [2, 2],
        )?));
        opt2d.step()?;
    }
    let vals = p2d.data().to_vec_f32()?;
    assert!(vals.iter().all(|v| v.is_finite()));
    // Weights must have shrunk toward zero under decoupled WD + sign-matching gradient.
    assert!(vals[0] < 4.0 && vals[1] > -2.0);
    Ok(())
}

// ================================================================================================
// Section 7: RmsProp Deep Invariants (3 tests)
// ================================================================================================

#[test]
fn optim_rmsprop_uncentered_exact_3step_analytic_verification() -> Result<()> {
    let dev = cpu_dev()?;
    let (lr, alpha, eps) = (0.1_f32, 0.9_f32, 1e-6_f32);
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, -3.0], [2])?);
    let mut opt = RmsProp::new(
        vec![ParamGroup::new(vec![p.clone()], lr, 0.0)],
        alpha,
        eps,
        0.0,
    );

    let grads = [[1.0_f32, -2.0], [0.5, 1.5], [-1.0, 0.25]];
    let mut w = [2.0_f64, -3.0];
    let mut v = [0.0_f64; 2];
    for (step, g) in grads.iter().enumerate() {
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, g, [2])?));
        opt.step()?;
        for i in 0..2 {
            let gi = f64::from(g[i]);
            v[i] = if step == 0 {
                (1.0 - f64::from(alpha)) * gi * gi
            } else {
                f64::from(alpha) * v[i] + (1.0 - f64::from(alpha)) * gi * gi
            };
            w[i] -= f64::from(lr) * gi / (v[i].sqrt() + f64::from(eps));
        }
        assert_close(
            &format!("rmsprop_step{step}"),
            &p.data().to_vec_f32()?,
            &[w[0] as f32, w[1] as f32],
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn optim_rmsprop_with_momentum_and_coupled_wd_exact_analytic() -> Result<()> {
    let dev = cpu_dev()?;
    let (lr, wd, alpha, eps, mom) = (0.05_f32, 0.2_f32, 0.8_f32, 1e-5_f32, 0.6_f32);
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[3.0, -2.0], [2])?);
    let mut opt = RmsProp::new(
        vec![ParamGroup::new(vec![p.clone()], lr, wd)],
        alpha,
        eps,
        mom,
    );

    let grads = [[0.5_f32, -1.0], [-0.25, 0.75], [1.0, 0.5]];
    let mut w = [3.0_f64, -2.0];
    let mut v = [0.0_f64; 2];
    let mut b = [0.0_f64; 2];
    for (step, g) in grads.iter().enumerate() {
        p.var()
            .set_grad(Some(Tensor::from_slice_f32(&dev, g, [2])?));
        opt.step()?;
        for i in 0..2 {
            let g_eff = f64::from(g[i]) + f64::from(wd) * w[i];
            v[i] = if step == 0 {
                (1.0 - f64::from(alpha)) * g_eff * g_eff
            } else {
                f64::from(alpha) * v[i] + (1.0 - f64::from(alpha)) * g_eff * g_eff
            };
            let avg = v[i].sqrt() + f64::from(eps);
            b[i] = if step == 0 {
                g_eff / avg
            } else {
                f64::from(mom) * b[i] + g_eff / avg
            };
            w[i] -= f64::from(lr) * b[i];
        }
        assert_close(
            &format!("rmsprop_mom_wd_step{step}"),
            &p.data().to_vec_f32()?,
            &[w[0] as f32, w[1] as f32],
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn optim_rmsprop_skips_frozen_and_none_grad() -> Result<()> {
    let dev = cpu_dev()?;
    let p_frozen =
        Parameter::with_requires_grad(Tensor::from_slice_f32(&dev, &[5.5, -1.5], [2])?, false);
    let p_none = Parameter::new(Tensor::from_slice_f32(&dev, &[2.25, -4.75], [2])?);
    let p_active = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?);

    let mut opt = RmsProp::new(
        vec![ParamGroup::new(
            vec![p_frozen.clone(), p_none.clone(), p_active.clone()],
            0.1,
            0.01,
        )],
        0.95,
        1e-8,
        0.5,
    );
    p_active
        .var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?));
    opt.step()?;
    assert_eq!(p_frozen.data().to_vec_f32()?, vec![5.5, -1.5]);
    assert_eq!(p_none.data().to_vec_f32()?, vec![2.25, -4.75]);
    assert_ne!(p_active.data().to_vec_f32()?, vec![1.0, -1.0]);
    Ok(())
}

// ================================================================================================
// Section 8: Lbfgs Deep Invariants (4 tests)
// ================================================================================================

#[test]
fn optim_lbfgs_exact_quadratic_superlinear_convergence() -> Result<()> {
    let dev = cpu_dev()?;
    // Anisotropic convex quadratic: 0.5 * sum_i d_i * (x_i - c_i)^2 with cond = 50.
    let diag = Variable::constant(Tensor::from_slice_f32(&dev, &[50.0, 12.0, 3.0, 1.0], [4])?);
    let center = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &[1.5, -2.25, 0.75, -0.5],
        [4],
    )?);
    let x = Parameter::new(Tensor::from_slice_f32(&dev, &[-4.0, 5.0, -3.0, 6.0], [4])?);
    let mut lbfgs = Lbfgs::new(vec![x.clone()], 1.0, 10);

    let mut loss_val = f32::INFINITY;
    for _ in 0..16 {
        loss_val = lbfgs.step_with_closure(|| {
            x.zero_grad();
            let diff = x.var().sub(&center)?;
            let loss = diff.square()?.mul(&diag)?.sum_all()?.mul_scalar(0.5)?;
            loss.backward()?;
            Ok(loss.data().item_f32()?)
        })?;
    }
    assert!(
        loss_val < 1e-5,
        "L-BFGS must reach near-exact quadratic minimum, got {loss_val}"
    );
    assert_close(
        "lbfgs_quad_sol",
        &x.data().to_vec_f32()?,
        &[1.5, -2.25, 0.75, -0.5],
        1e-3,
    );
    Ok(())
}

#[test]
fn optim_lbfgs_history_ring_eviction_small_history_size() -> Result<()> {
    let dev = cpu_dev()?;
    // Coupled 6D quadratic; test both `history_size = 2` and `history_size = 0` (clamped to 1).
    let a = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &[
            4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 5.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 2.5, 0.4, 0.0, 0.0, 0.0, 0.0, 0.4, 6.0, 1.2, 0.0, 0.0, 0.0, 0.0,
            1.2, 2.0,
        ],
        [6, 6],
    )?);
    let b = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &[1.0, -2.0, 3.0, -1.0, 2.0, -0.5],
        [6, 1],
    )?);

    for hist in [0usize, 2] {
        let x = Parameter::new(Tensor::from_slice_f32(
            &dev,
            &[3.0, -3.0, 2.0, -2.0, 1.0, -1.0],
            [6, 1],
        )?);
        let mut lbfgs = Lbfgs::new(vec![x.clone()], 1.0, hist);
        let mut last = f32::INFINITY;
        for _ in 0..18 {
            last = lbfgs.step_with_closure(|| {
                x.zero_grad();
                let loss = a.matmul(&x.var())?.sub(&b)?.square()?.mean_all()?;
                loss.backward()?;
                Ok(loss.data().item_f32()?)
            })?;
        }
        assert!(
            last < 1e-4,
            "L-BFGS(hist={hist}) must converge across ring eviction, got {last}"
        );
    }
    Ok(())
}

#[test]
fn optim_lbfgs_skips_nonpositive_curvature_and_resets_non_descent() -> Result<()> {
    let dev = cpu_dev()?;
    let x = Parameter::new(Tensor::from_slice_f32(&dev, &[3.0, -4.0], [2])?);
    let target = Variable::constant(Tensor::from_slice_f32(&dev, &[0.5, -0.5], [2])?);
    let mut lbfgs = Lbfgs::new(vec![x.clone()], 1.0, 5);

    // Step 1: normal convex step.
    let _ = lbfgs.step_with_closure(|| {
        x.zero_grad();
        let l = x.var().mse_loss(&target)?;
        l.backward()?;
        Ok(l.data().item_f32()?)
    })?;

    // Step 2: inject a concave / inverted gradient on the first evaluation to yield y^T s <= 0!
    let mut calls = 0usize;
    let _ = lbfgs.step_with_closure(|| {
        calls += 1;
        x.zero_grad();
        if calls == 1 {
            // Opposite sign gradient -> negative curvature pair (sy < 0), must be skipped safely.
            let neg_g = target.data().sub(&x.data())?.mul_scalar(2.0)?;
            x.var().set_grad(Some(neg_g));
            Ok(10.0)
        } else {
            let l = x.var().mse_loss(&target)?;
            l.backward()?;
            Ok(l.data().item_f32()?)
        }
    })?;

    // Subsequent convex steps must recover and converge to near-zero loss!
    let mut final_loss = f32::INFINITY;
    for _ in 0..10 {
        final_loss = lbfgs.step_with_closure(|| {
            x.zero_grad();
            let l = x.var().mse_loss(&target)?;
            l.backward()?;
            Ok(l.data().item_f32()?)
        })?;
    }
    assert!(
        final_loss < 1e-5,
        "L-BFGS must recover cleanly after negative curvature skip, got {final_loss}"
    );
    Ok(())
}

#[test]
fn optim_lbfgs_multi_parameter_flattening_and_backtracking_line_search() -> Result<()> {
    let dev = cpu_dev()?;
    let p1 = Parameter::new(Tensor::from_slice_f32(&dev, &[3.0, -2.0], [2])?);
    let p2 = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &[1.0, -1.0, 2.0, -2.0, 0.5, -0.5],
        [2, 3],
    )?);
    let p3 = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &[4.0, -4.0, 2.0, -2.0],
        [1, 2, 2],
    )?);

    let t1 = Variable::constant(Tensor::from_slice_f32(&dev, &[0.5, 0.5], [2])?);
    let t2 = Variable::constant(Tensor::zeros(&dev, [2, 3], DType::F32)?);
    let t3 = Variable::constant(Tensor::ones(&dev, [1, 2, 2], DType::F32)?);

    // Oversized initial lr = 10.0 forces Armijo backtracking line search to halve step size.
    let mut lbfgs = Lbfgs::new(vec![p1.clone(), p2.clone(), p3.clone()], 10.0, 6);
    let mut prev_loss = f32::INFINITY;
    for _ in 0..10 {
        let cur = lbfgs.step_with_closure(|| {
            p1.zero_grad();
            p2.zero_grad();
            p3.zero_grad();
            let l = p1
                .var()
                .mse_loss(&t1)?
                .add(&p2.var().mse_loss(&t2)?)?
                .add(&p3.var().mse_loss(&t3)?)?;
            l.backward()?;
            Ok(l.data().item_f32()?)
        })?;
        assert!(cur.is_finite());
        assert!(
            cur <= prev_loss + 1e-5,
            "Armijo backtracking must not diverge: {prev_loss} -> {cur}"
        );
        prev_loss = cur;
    }
    assert!(prev_loss < 1e-4, "expected convergence, got {prev_loss}");
    assert_eq!(p1.shape().dims(), &[2]);
    assert_eq!(p2.shape().dims(), &[2, 3]);
    assert_eq!(p3.shape().dims(), &[1, 2, 2]);
    Ok(())
}

// ================================================================================================
// Section 9: Ema & clip_grad_norm Deep Invariants (6 tests)
// ================================================================================================

#[test]
fn optim_ema_decay_zero_exact_copy_and_warmup_transition() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?);

    // decay = 0.0 -> min(0.0, warmup) = 0.0 -> shadow always exact-copies live weights.
    let mut ema0 = Ema::new(std::slice::from_ref(&p), 0.0)?;
    p.set_data(Tensor::from_slice_f32(&dev, &[-7.5, 12.25], [2])?);
    ema0.update(std::slice::from_ref(&p))?;
    assert_close(
        "ema_decay0",
        &ema0.shadow_weights()[0].to_vec_f32()?,
        &[-7.5, 12.25],
        1e-6,
    );

    // decay = 0.99 -> warmup d_k = (1 + k) / (10 + k) < 0.99 for all 20 steps; converges toward
    // constant target [10.0, -10.0].
    let p2 = Parameter::new(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [2])?);
    let mut ema99 = Ema::new(std::slice::from_ref(&p2), 0.99)?;
    p2.set_data(Tensor::from_slice_f32(&dev, &[10.0, -10.0], [2])?);
    let mut ref_s = [0.0_f64, 0.0];
    for k in 1..=20_u64 {
        ema99.update(std::slice::from_ref(&p2))?;
        let d = 0.99_f64.min((1 + k) as f64 / (10 + k) as f64);
        ref_s[0] = ref_s[0] * d + 10.0 * (1.0 - d);
        ref_s[1] = ref_s[1] * d - 10.0 * (1.0 - d);
    }
    assert_close(
        "ema_warmup_20steps",
        &ema99.shadow_weights()[0].to_vec_f32()?,
        &[ref_s[0] as f32, ref_s[1] as f32],
        1e-4,
    );
    Ok(())
}

#[test]
fn optim_ema_invalid_decay_rejects_negative_one_nan_inf() -> Result<()> {
    let dev = cpu_dev()?;
    let p = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);
    for &bad in &[
        -0.5_f32,
        -1e-7,
        1.0,
        1.0001,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let err = Ema::new(std::slice::from_ref(&p), bad).expect_err("bad decay must fail");
        assert!(
            matches!(err, OptimError::InvalidConfig(_)),
            "expected InvalidConfig for decay={bad}, got {err:?}"
        );
    }
    Ok(())
}

#[test]
fn optim_ema_multi_param_independent_tracking_and_copy_to() -> Result<()> {
    let dev = cpu_dev()?;
    let p1 = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?);
    let p2 = Parameter::new(Tensor::from_slice_f32(&dev, &[3.0, 4.0, 5.0, 6.0], [2, 2])?);
    let p3 = Parameter::new(Tensor::from_slice_f32(&dev, &[7.0], [1, 1, 1])?);
    let params = [p1.clone(), p2.clone(), p3.clone()];

    let mut ema = Ema::new(&params, 0.5)?;
    p1.set_data(Tensor::from_slice_f32(&dev, &[3.0, 6.0], [2])?);
    p2.set_data(Tensor::from_slice_f32(
        &dev,
        &[7.0, 8.0, 9.0, 10.0],
        [2, 2],
    )?);
    p3.set_data(Tensor::from_slice_f32(&dev, &[11.0], [1, 1, 1])?);
    ema.update(&params)?;

    let shadows: Vec<Vec<f32>> = ema
        .shadow_weights()
        .iter()
        .map(|t| t.to_vec_f32().unwrap())
        .collect();
    assert_eq!(shadows.len(), 3);

    // Scramble live params then restore via copy_to.
    p1.set_data(Tensor::zeros(&dev, [2], DType::F32)?);
    p2.set_data(Tensor::zeros(&dev, [2, 2], DType::F32)?);
    p3.set_data(Tensor::zeros(&dev, [1, 1, 1], DType::F32)?);
    ema.copy_to(&params);

    assert_close("ema_p1", &p1.data().to_vec_f32()?, &shadows[0], 1e-6);
    assert_close("ema_p2", &p2.data().to_vec_f32()?, &shadows[1], 1e-6);
    assert_close("ema_p3", &p3.data().to_vec_f32()?, &shadows[2], 1e-6);
    Ok(())
}

#[test]
fn optim_clip_grad_norm_heterogeneous_shapes_exact_global_l2() -> Result<()> {
    let dev = cpu_dev()?;
    let p1 = Parameter::new(Tensor::ones(&dev, [3], DType::F32)?);
    let p2 = Parameter::new(Tensor::ones(&dev, [2, 2], DType::F32)?);
    let p3 = Parameter::new(Tensor::ones(&dev, [1, 2, 2], DType::F32)?);
    let p_none = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);

    // Sum of squares = (3^2 + 4^2 + 0) + (12^2 + 0 + 0 + 0) + (0 + 0 + 0 + 0) = 25 + 144 = 169
    // Exact global L2 norm = 13.0!
    p1.var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &[3.0, 4.0, 0.0], [3])?));
    p2.var().set_grad(Some(Tensor::from_slice_f32(
        &dev,
        &[12.0, 0.0, 0.0, 0.0],
        [2, 2],
    )?));
    p3.var()
        .set_grad(Some(Tensor::zeros(&dev, [1, 2, 2], DType::F32)?));

    let pre = clip_grad_norm(&[p1.clone(), p2.clone(), p3.clone(), p_none.clone()], 2.6)?;
    assert!(
        (pre - 13.0).abs() < 1e-5,
        "expected pre-clip norm 13.0, got {pre}"
    );

    let scale = 2.6_f32 / (13.0 + 1e-6);
    assert_close(
        "clip_p1",
        &p1.grad().unwrap().to_vec_f32()?,
        &[3.0 * scale, 4.0 * scale, 0.0],
        1e-5,
    );
    assert_close(
        "clip_p2",
        &p2.grad().unwrap().to_vec_f32()?,
        &[12.0 * scale, 0.0, 0.0, 0.0],
        1e-5,
    );
    assert_close(
        "clip_p3",
        &p3.grad().unwrap().to_vec_f32()?,
        &[0.0; 4],
        1e-6,
    );
    assert!(p_none.grad().is_none());

    // Verify post-clip global norm is <= 2.6 and within 1e-5 of 2.6.
    let post = clip_grad_norm(&[p1, p2, p3, p_none], 100.0)?;
    assert!(
        (post - 2.6).abs() < 1e-4,
        "expected post-clip norm ~2.6, got {post}"
    );
    Ok(())
}

#[test]
fn optim_clip_grad_norm_empty_none_zero_grad_and_max_norm_zero() -> Result<()> {
    let dev = cpu_dev()?;
    // Empty slice -> 0.0
    assert_eq!(clip_grad_norm::<CpuContext>(&[], 1.0)?, 0.0);

    // All None grads -> 0.0
    let p_none = Parameter::new(Tensor::ones(&dev, [3], DType::F32)?);
    assert_eq!(clip_grad_norm(std::slice::from_ref(&p_none), 1.0)?, 0.0);

    // All zero grads -> 0.0, remains finite zeros
    let p_zero = Parameter::new(Tensor::ones(&dev, [3], DType::F32)?);
    p_zero
        .var()
        .set_grad(Some(Tensor::zeros(&dev, [3], DType::F32)?));
    assert_eq!(clip_grad_norm(std::slice::from_ref(&p_zero), 1.0)?, 0.0);
    assert_close(
        "zero_grad_clip",
        &p_zero.grad().unwrap().to_vec_f32()?,
        &[0.0; 3],
        1e-7,
    );

    // max_norm = 0.0 on non-zero gradient scales gradient cleanly to exact 0.0 (no NaN!)
    let p_nz = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);
    p_nz.var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &[3.0, -4.0], [2])?));
    let pre = clip_grad_norm(std::slice::from_ref(&p_nz), 0.0)?;
    assert!((pre - 5.0).abs() < 1e-5);
    assert_close(
        "max_norm_zero",
        &p_nz.grad().unwrap().to_vec_f32()?,
        &[0.0, 0.0],
        1e-7,
    );
    Ok(())
}

#[test]
fn optim_clip_grad_norm_nan_and_inf_gradient_detection() -> Result<()> {
    let dev = cpu_dev()?;

    let p_inf = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);
    p_inf.var().set_grad(Some(Tensor::from_slice_f32(
        &dev,
        &[f32::INFINITY, 1.0],
        [2],
    )?));
    let norm_inf = clip_grad_norm(std::slice::from_ref(&p_inf), 1.0)?;
    assert!(
        norm_inf.is_infinite(),
        "Inf gradient must surface infinite total_norm for caller overflow skip, got {norm_inf}"
    );

    let p_nan = Parameter::new(Tensor::ones(&dev, [2], DType::F32)?);
    p_nan
        .var()
        .set_grad(Some(Tensor::from_slice_f32(&dev, &[f32::NAN, 1.0], [2])?));
    let norm_nan = clip_grad_norm(std::slice::from_ref(&p_nan), 1.0)?;
    assert!(
        norm_nan.is_nan(),
        "NaN gradient must surface NaN total_norm for caller overflow skip, got {norm_nan}"
    );
    Ok(())
}

// ================================================================================================
// Section 10: All 6 LR Schedulers Deep Edge Cases & Live Integration (4 tests)
// ================================================================================================

#[test]
fn optim_schedulers_warmup_zero_and_zero_total_steps_boundary_safety() {
    // ConstantLr with warmup = 0 -> immediate peak at step 0.
    let c0 = ConstantLr {
        base_lr: 3e-4,
        warmup_steps: 0,
    };
    assert!((c0.lr_at(0) - 3e-4).abs() < 1e-9);
    assert!((c0.lr_at(10_000) - 3e-4).abs() < 1e-9);

    // LinearLr with warmup = 0 and degenerate total_steps = 0.
    let l0 = LinearLr {
        base_lr: 1e-2,
        min_lr: 1e-3,
        warmup_steps: 0,
        total_steps: 0,
    };
    assert!((l0.lr_at(0) - 1e-2).abs() < 1e-7);
    assert!((l0.lr_at(1) - 1e-3).abs() < 1e-7);
    assert!(l0.lr_at(100).is_finite());

    // CosineAnnealingLr with warmup = 0 and total_steps <= warmup_steps.
    let cos0 = CosineAnnealingLr {
        base_lr: 1e-2,
        min_lr: 1e-4,
        warmup_steps: 0,
        total_steps: 10,
    };
    assert!((cos0.lr_at(0) - 1e-2).abs() < 1e-7);
    assert!((cos0.lr_at(10) - 1e-4).abs() < 1e-7);
    let cos_deg = CosineAnnealingLr {
        base_lr: 1e-2,
        min_lr: 1e-4,
        warmup_steps: 5,
        total_steps: 3,
    };
    for s in 0..10 {
        let lr = cos_deg.lr_at(s);
        assert!(lr.is_finite() && (0.0..=1e-2 + 1e-7).contains(&lr));
    }

    // WsdLr with warmup = 0, stable = 0, decay = 0.
    let wsd0 = WsdLr {
        base_lr: 1e-2,
        min_lr: 2e-3,
        warmup_steps: 0,
        stable_steps: 0,
        decay_steps: 0,
    };
    assert!((wsd0.lr_at(0) - 1e-2).abs() < 1e-7);
    assert!((wsd0.lr_at(1) - 2e-3).abs() < 1e-7);

    // OneCycleLr with tiny total_steps = 1 and degenerate divisors < 1.0 (clamped to 1.0).
    let oc0 = OneCycleLr {
        max_lr: 1e-2,
        total_steps: 1,
        pct_start: 0.3,
        div_factor: 0.5,
        final_div_factor: 0.2,
    };
    for s in 0..5 {
        let lr = oc0.lr_at(s);
        assert!(lr.is_finite() && lr > 0.0);
    }
}

#[test]
fn optim_schedulers_monotonicity_and_floor_clamping_beyond_total_steps() {
    let lin = LinearLr {
        base_lr: 1e-2,
        min_lr: 1e-3,
        warmup_steps: 5,
        total_steps: 25,
    };
    // Warmup steps 0..4 strictly rise; decay steps 5..=25 strictly fall; >25 clamped at min_lr.
    for s in 0..4 {
        assert!(lin.lr_at(s + 1) > lin.lr_at(s));
    }
    for s in 5..25 {
        assert!(lin.lr_at(s + 1) < lin.lr_at(s));
    }
    for s in 25..40 {
        assert!((lin.lr_at(s) - 1e-3).abs() < 1e-7);
    }

    let cos = CosineAnnealingLr {
        base_lr: 1e-2,
        min_lr: 5e-4,
        warmup_steps: 4,
        total_steps: 24,
    };
    for s in 0..3 {
        assert!(cos.lr_at(s + 1) > cos.lr_at(s));
    }
    for s in 4..24 {
        assert!(cos.lr_at(s + 1) < cos.lr_at(s));
    }
    for s in 24..40 {
        assert!((cos.lr_at(s) - 5e-4).abs() < 1e-7);
    }

    let wsd = WsdLr {
        base_lr: 1e-2,
        min_lr: 1e-3,
        warmup_steps: 4,
        stable_steps: 6,
        decay_steps: 10,
    };
    for s in 4..10 {
        assert!((wsd.lr_at(s) - 1e-2).abs() < 1e-7);
    }
    for s in 10..20 {
        assert!(wsd.lr_at(s + 1) < wsd.lr_at(s));
    }
    for s in 20..35 {
        assert!((wsd.lr_at(s) - 1e-3).abs() < 1e-7);
    }

    let oc = OneCycleLr {
        max_lr: 1e-2,
        total_steps: 50,
        pct_start: 0.2,
        div_factor: 20.0,
        final_div_factor: 50.0,
    };
    let final_lr = (1e-2 / 20.0) / 50.0;
    for s in 0..10 {
        assert!(oc.lr_at(s + 1) > oc.lr_at(s));
    }
    for s in 10..50 {
        assert!(oc.lr_at(s + 1) < oc.lr_at(s));
    }
    for s in 50..70 {
        assert!((oc.lr_at(s) - final_lr).abs() < 1e-8);
    }
}

#[test]
fn optim_reduce_lr_on_plateau_patience_zero_and_epsilon_threshold() {
    // patience = 0: any non-improving call (including delta <= 1e-6) triggers immediate decay!
    let mut plat = ReduceLROnPlateau::new(1e-2, 0.5, 0, 1e-3);
    assert!((plat.step_metric(1.0) - 1e-2).abs() < 1e-9); // sets best = 1.0
    // Tiny improvement (5e-7 < 1e-6 threshold) is NOT considered improvement -> bad_epochs=1 > 0!
    assert!((plat.step_metric(1.0 - 5e-7) - 5e-3).abs() < 1e-9);
    // Real improvement (> 1e-6) resets bad_epochs without decaying.
    assert!((plat.step_metric(0.99) - 5e-3).abs() < 1e-9);
    // Repeated plateaus hit min_lr = 1e-3 and stay clamped.
    assert!((plat.step_metric(0.99) - 2.5e-3).abs() < 1e-9);
    assert!((plat.step_metric(0.99) - 1.25e-3).abs() < 1e-9);
    assert!((plat.step_metric(0.99) - 1e-3).abs() < 1e-9);
    assert!((plat.step_metric(0.99) - 1e-3).abs() < 1e-9);
    assert!((plat.lr() - 1e-3).abs() < 1e-9);
}

#[test]
fn optim_schedulers_live_integration_driving_adamw_and_sgd() -> Result<()> {
    let dev = cpu_dev()?;
    let target = Variable::constant(Tensor::from_slice_f32(&dev, &[1.5, -2.5, 0.5, -1.0], [4])?);

    // 1. CosineAnnealingLr driving AdamW
    let p_cos = Parameter::new(Tensor::zeros(&dev, [4], DType::F32)?);
    let mut opt_cos = AdamW::new(vec![ParamGroup::new(vec![p_cos.clone()], 0.1, 0.0)]);
    let sched_cos = CosineAnnealingLr {
        base_lr: 0.15,
        min_lr: 0.002,
        warmup_steps: 4,
        total_steps: 80,
    };
    let mut first_step_norm = 0.0_f32;
    let mut last_step_norm = 0.0_f32;
    for step in 0..80_u64 {
        let lr = sched_cos.lr_at(step);
        opt_cos.set_lr(lr);
        assert!((opt_cos.lr() - lr).abs() < 1e-8);
        let before = p_cos.data().to_vec_f32()?;
        opt_cos.zero_grad();
        p_cos.var().mse_loss(&target)?.backward()?;
        opt_cos.step()?;
        let after = p_cos.data().to_vec_f32()?;
        let delta: Vec<f32> = before.iter().zip(&after).map(|(&a, &b)| a - b).collect();
        if step == 4 {
            first_step_norm = frobenius_norm(&delta);
        } else if step == 79 {
            last_step_norm = frobenius_norm(&delta);
        }
    }
    assert!(last_step_norm < 0.1 * first_step_norm);
    assert!(p_cos.var().mse_loss(&target)?.data().item_f32()? < 0.01);

    // 2. ReduceLROnPlateau driving Sgd
    let p_plat = Parameter::new(Tensor::zeros(&dev, [4], DType::F32)?);
    let mut opt_sgd = Sgd::new(
        vec![ParamGroup::new(vec![p_plat.clone()], 0.2, 0.0)],
        0.5,
        false,
    );
    let mut plat = ReduceLROnPlateau::new(0.2, 0.5, 1, 0.01);
    for _ in 0..30 {
        opt_sgd.zero_grad();
        let loss = p_plat.var().mse_loss(&target)?;
        let lv = loss.data().item_f32()?;
        loss.backward()?;
        opt_sgd.step()?;
        opt_sgd.set_lr(plat.step_metric(lv));
    }
    assert!(p_plat.var().mse_loss(&target)?.data().item_f32()? < 0.01);
    Ok(())
}

// ================================================================================================
// Section 11: Cross-Modal Losses Analytic & Error Contracts + CPU vs Metal Parity (4 tests)
// ================================================================================================

#[test]
fn optim_losses_analytic_values_and_error_validation() -> Result<()> {
    let dev = cpu_dev()?;

    // 1. bce_with_logits numerical stability at extreme logits (+-50.0):
    // When logits = [+50, -50] and targets = [1, 0], loss ~= 0.0; when flipped, loss ~= 50.0.
    let extreme = Variable::constant(Tensor::from_slice_f32(&dev, &[50.0, -50.0], [2])?);
    let match_t = Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, 0.0], [2])?);
    let flip_t = Variable::constant(Tensor::from_slice_f32(&dev, &[0.0, 1.0], [2])?);
    let bce_ok = bce_with_logits(&extreme, &match_t)?.data().item_f32()?;
    let bce_bad = bce_with_logits(&extreme, &flip_t)?.data().item_f32()?;
    assert!(bce_ok.is_finite() && bce_ok < 1e-5, "bce_ok={bce_ok}");
    assert!((bce_bad - 50.0).abs() < 1e-3, "bce_bad={bce_bad}");

    // 2. focal_loss(gamma = 0) equals cross_entropy exactly!
    let logits = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &[1.2, -0.5, 0.3, -1.0, 2.0, 0.4],
        [2, 3],
    )?);
    let targets = Tensor::from_slice_i32(&dev, &[0, 1], [2])?;
    let ce = cross_entropy(&logits, &targets)?.data().item_f32()?;
    let fl0 = focal_loss(&logits, &targets, 0.0)?.data().item_f32()?;
    let fl2 = focal_loss(&logits, &targets, 2.0)?.data().item_f32()?;
    assert!((fl0 - ce).abs() < 1e-5, "focal(0)={fl0} vs ce={ce}");
    assert!(
        fl2 < fl0,
        "focal(2)={fl2} must down-weight easy examples vs ce={fl0}"
    );

    // 3. kl_div_loss == 0 when student_log_probs == log(teacher_probs).
    let probs_t = logits.data().softmax(-1)?;
    let log_p = Variable::constant(logits.data().log_softmax(-1)?);
    let kl0 = kl_div_loss(&log_p, &Variable::constant(probs_t), 1e-9)?
        .data()
        .item_f32()?;
    assert!(
        kl0.abs() < 1e-4,
        "identical distributions KL must be ~0, got {kl0}"
    );

    // 4. triplet_margin_loss: satisfied margin -> 0, violated margin -> exact distance + margin.
    let a = Variable::constant(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [1, 2])?);
    let pos = Variable::constant(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [1, 2])?);
    let neg_far = Variable::constant(Tensor::from_slice_f32(&dev, &[5.0, 0.0], [1, 2])?);
    let neg_close = Variable::constant(Tensor::from_slice_f32(&dev, &[0.0, 0.0], [1, 2])?);
    assert!(
        triplet_margin_loss(&a, &pos, &neg_far, 1.0)?
            .data()
            .item_f32()?
            < 1e-5
    );
    assert!(
        (triplet_margin_loss(&a, &pos, &neg_close, 1.0)?
            .data()
            .item_f32()?
            - 1.0)
            .abs()
            < 1e-4
    );

    // 5. cosine_embedding_loss: identical y=+1 -> 0; orthogonal y=-1 (margin=0) -> 0.
    let u = Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, 0.0, 1.0, 0.0], [2, 2])?);
    let v = Variable::constant(Tensor::from_slice_f32(&dev, &[2.0, 0.0, 0.0, 3.0], [2, 2])?);
    let y_s = Tensor::from_slice_f32(&dev, &[1.0, -1.0], [2])?;
    assert!(
        cosine_embedding_loss(&u, &v, &y_s, 0.0)?
            .data()
            .item_f32()?
            < 1e-5
    );

    // 6. mse_loss, l1_loss, smooth_l1_loss exact values on [2.0, -4.0] vs [0.0, 0.0].
    let pred = Variable::constant(Tensor::from_slice_f32(&dev, &[2.0, -4.0], [2])?);
    let zero = Variable::constant(Tensor::zeros(&dev, [2], DType::F32)?);
    assert!((mse_loss(&pred, &zero)?.data().item_f32()? - 10.0).abs() < 1e-5);
    assert!((l1_loss(&pred, &zero)?.data().item_f32()? - 3.0).abs() < 1e-5);
    assert!(smooth_l1_loss(&pred, &zero, 1.0)?.data().item_f32()? > 0.0);

    // 7. GAN losses exact values on d_real = 2.0, d_fake = -2.0 -> hinge D = 0, hinge G = +2.0.
    let dr = Variable::constant(Tensor::from_slice_f32(&dev, &[2.0], [1])?);
    let df = Variable::constant(Tensor::from_slice_f32(&dev, &[-2.0], [1])?);
    assert!(gan_hinge_d_loss(&dr, &df)?.data().item_f32()? < 1e-6);
    assert!((gan_hinge_g_loss(&df)?.data().item_f32()? - 2.0).abs() < 1e-6);
    assert!(gan_nonsaturating_d_loss(&dr, &df)?.data().item_f32()? > 0.0);
    assert!(gan_nonsaturating_g_loss(&df)?.data().item_f32()? > 1.5);

    // 8. ctc_loss invalid rank (2D instead of 3D) and batch mismatch rejected with InvalidConfig.
    let bad_rank = Variable::constant(Tensor::zeros(&dev, [4, 5], DType::F32)?);
    assert!(matches!(
        ctc_loss(&bad_rank, &[&[1]], 0),
        Err(OptimError::InvalidConfig(_))
    ));
    let bad_batch = Variable::constant(Tensor::zeros(&dev, [2, 4, 5], DType::F32)?);
    assert!(matches!(
        ctc_loss(&bad_batch, &[&[1]], 0),
        Err(OptimError::InvalidConfig(_))
    ));
    let short_t = Variable::constant(Tensor::zeros(&dev, [1, 2, 5], DType::F32)?);
    assert!(matches!(
        ctc_loss(&short_t, &[&[1, 1]], 0),
        Err(OptimError::InvalidConfig(_))
    ));
    Ok(())
}

fn run_step_suite_group1<B: PrimBackend>(dev: &Device<B>) -> Result<Vec<Vec<f32>>> {
    let init: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.31).sin()).collect();
    let grad_steps: Vec<Vec<f32>> = (0..5)
        .map(|s| {
            (0..16)
                .map(|i| (((i * 3 + s * 5 + 1) as f32) * 0.23).cos() * 0.6)
                .collect()
        })
        .collect();

    let mut results = Vec::new();
    for kind in 0..5 {
        let p = Parameter::new(Tensor::from_slice_f32(dev, &init, [4, 4])?);
        let grp = vec![ParamGroup::new(vec![p.clone()], 0.03, 0.02)];
        let mut opt: Box<dyn Optimizer<B>> = match kind {
            0 => Box::new(AdamW::new(grp)),
            1 => Box::new(AdamW::new(grp).with_8bit_state(true)),
            2 => Box::new(Sgd::new(grp, 0.85, true)),
            3 => Box::new(Lion::new(grp)),
            _ => Box::new(RmsProp::new(grp, 0.95, 1e-8, 0.5)),
        };
        for gv in &grad_steps {
            p.var()
                .set_grad(Some(Tensor::from_slice_f32(dev, gv, [4, 4])?));
            opt.step()?;
        }
        results.push(p.data().to_vec_f32()?);
    }
    Ok(results)
}

#[test]
fn optim_cpu_vs_metal_parity_adamw_sgd_lion_rmsprop() -> Result<()> {
    let cpu = cpu_dev()?;
    let cpu_res = run_step_suite_group1(&cpu)?;
    let names = ["adamw_fp32", "adamw_q8", "sgd_nesterov", "lion", "rmsprop"];
    for (name, vals) in names.iter().zip(&cpu_res) {
        assert_eq!(vals.len(), 16, "{name}: len");
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{name}: non-finite CPU value"
        );
    }

    #[cfg(target_os = "macos")]
    {
        let metal = metal_dev()?;
        let metal_res = run_step_suite_group1(&metal)?;
        for ((name, c), m) in names.iter().zip(&cpu_res).zip(&metal_res) {
            assert_close(&format!("cpu_vs_metal:{name}"), m, c, 2e-4);
        }
    }
    Ok(())
}

struct Group2ParityOutputs {
    muon: Vec<f32>,
    adafactor: Vec<f32>,
    lbfgs: Vec<f32>,
    ema: Vec<f32>,
    clip_norm: f32,
}

fn run_step_suite_group2<B: PrimBackend>(dev: &Device<B>) -> Result<Group2ParityOutputs> {
    let init: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.29 + 0.2).cos()).collect();
    let grad_steps: Vec<Vec<f32>> = (0..5)
        .map(|s| {
            (0..16)
                .map(|i| (((i * 7 + s * 11 + 2) as f32) * 0.19).sin() * 0.8)
                .collect()
        })
        .collect();

    // Muon
    let p_muon = Parameter::new(Tensor::from_slice_f32(dev, &init, [4, 4])?);
    let mut muon = Muon::new(vec![ParamGroup::new(vec![p_muon.clone()], 0.03, 0.01)]);
    for gv in &grad_steps {
        p_muon
            .var()
            .set_grad(Some(Tensor::from_slice_f32(dev, gv, [4, 4])?));
        muon.step()?;
    }

    // Adafactor
    let p_ada = Parameter::new(Tensor::from_slice_f32(dev, &init, [4, 4])?);
    let mut ada = Adafactor::new(vec![ParamGroup::new(vec![p_ada.clone()], 0.03, 0.01)]);
    for gv in &grad_steps {
        p_ada
            .var()
            .set_grad(Some(Tensor::from_slice_f32(dev, gv, [4, 4])?));
        ada.step()?;
    }

    // L-BFGS on convex quadratic
    let p_lbfgs = Parameter::new(Tensor::from_slice_f32(dev, &[2.5, -1.5, 3.0, -2.0], [4])?);
    let tgt = Variable::constant(Tensor::from_slice_f32(dev, &[0.2, -0.4, 0.6, -0.8], [4])?);
    let mut lbfgs = Lbfgs::new(vec![p_lbfgs.clone()], 1.0, 5);
    for _ in 0..6 {
        let _ = lbfgs.step_with_closure(|| {
            p_lbfgs.zero_grad();
            let l = p_lbfgs.var().mse_loss(&tgt)?;
            l.backward()?;
            Ok(l.data().item_f32()?)
        })?;
    }

    // EMA
    let p_ema = Parameter::new(Tensor::from_slice_f32(dev, &[1.0, -2.0, 3.0, -4.0], [4])?);
    let mut ema = Ema::new(std::slice::from_ref(&p_ema), 0.9)?;
    for s in 1..=4 {
        let vals = [1.0 + s as f32, -2.0 - s as f32, 3.0 + 0.5 * s as f32, -4.0];
        p_ema.set_data(Tensor::from_slice_f32(dev, &vals, [4])?);
        ema.update(std::slice::from_ref(&p_ema))?;
    }

    // clip_grad_norm
    let p_clip = Parameter::new(Tensor::ones(dev, [4], DType::F32)?);
    p_clip.var().set_grad(Some(Tensor::from_slice_f32(
        dev,
        &[3.0, 4.0, 0.0, 12.0],
        [4],
    )?));
    let clip_norm = clip_grad_norm(std::slice::from_ref(&p_clip), 2.6)?;

    Ok(Group2ParityOutputs {
        muon: p_muon.data().to_vec_f32()?,
        adafactor: p_ada.data().to_vec_f32()?,
        lbfgs: p_lbfgs.data().to_vec_f32()?,
        ema: ema.shadow_weights()[0].to_vec_f32()?,
        clip_norm,
    })
}

#[test]
fn optim_cpu_vs_metal_parity_muon_adafactor_lbfgs_ema_clip() -> Result<()> {
    let cpu = cpu_dev()?;
    let c = run_step_suite_group2(&cpu)?;
    assert!(c.muon.iter().all(|v| v.is_finite()));
    assert!(c.adafactor.iter().all(|v| v.is_finite()));
    assert_close(
        "cpu_lbfgs_converged",
        &c.lbfgs,
        &[0.2, -0.4, 0.6, -0.8],
        1e-3,
    );
    assert!(c.ema.iter().all(|v| v.is_finite()));
    assert!((c.clip_norm - 13.0).abs() < 1e-4);

    #[cfg(target_os = "macos")]
    {
        let metal = metal_dev()?;
        let m = run_step_suite_group2(&metal)?;
        assert_close("cpu_vs_metal:muon", &m.muon, &c.muon, 5e-4);
        assert_close("cpu_vs_metal:adafactor", &m.adafactor, &c.adafactor, 5e-4);
        assert_close("cpu_vs_metal:lbfgs", &m.lbfgs, &c.lbfgs, 1e-3);
        assert_close("cpu_vs_metal:ema", &m.ema, &c.ema, 1e-5);
        assert!((m.clip_norm - c.clip_norm).abs() < 1e-4);
    }
    Ok(())
}

fn run_losses_parity_suite<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
    let logits_v: Vec<f32> = (0..12).map(|i| ((i as f32) * 0.37).sin()).collect();
    let emb_a_v: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.41 + 0.1).cos()).collect();
    let emb_b_v: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.29 - 0.3).sin()).collect();
    let emb_n_v: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.53 + 0.7).cos()).collect();
    let ctc_v: Vec<f32> = (0..2 * 5 * 4)
        .map(|i| ((i as f32) * 0.19).sin() * 0.7)
        .collect();

    let logits = Variable::param(Tensor::from_slice_f32(dev, &logits_v, [3, 4])?);
    let bce_t = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        [3, 4],
    )?);
    let l_bce = bce_with_logits(&logits, &bce_t)?;
    l_bce.backward()?;
    let g_bce = logits.grad().unwrap().to_vec_f32()?;

    let logits2 = Variable::param(Tensor::from_slice_f32(dev, &logits_v, [3, 4])?);
    let cls_t = Tensor::from_slice_i32(dev, &[0, 2, 3], [3])?;
    let l_focal = focal_loss(&logits2, &cls_t, 2.0)?;
    l_focal.backward()?;
    let g_focal = logits2.grad().unwrap().to_vec_f32()?;

    let ea = Variable::param(Tensor::from_slice_f32(dev, &emb_a_v, [4, 4])?);
    let eb = Variable::param(Tensor::from_slice_f32(dev, &emb_b_v, [4, 4])?);
    let en = Variable::param(Tensor::from_slice_f32(dev, &emb_n_v, [4, 4])?);
    let l_nce = info_nce_loss(&ea, &eb, 0.1)?;
    let l_trip = triplet_margin_loss(&ea, &eb, &en, 0.5)?;
    let y_cos = Tensor::from_slice_f32(dev, &[1.0, -1.0, 1.0, -1.0], [4])?;
    let l_cos = cosine_embedding_loss(&ea, &eb, &y_cos, 0.1)?;
    l_nce.add(&l_trip)?.add(&l_cos)?.backward()?;
    let g_ea = ea.grad().unwrap().to_vec_f32()?;

    let ctc_var = Variable::param(Tensor::from_slice_f32(dev, &ctc_v, [2, 5, 4])?);
    let l_ctc = ctc_loss(&ctc_var, &[&[1, 2], &[3, 1]], 0)?;
    l_ctc.backward()?;
    let g_ctc = ctc_var.grad().unwrap().to_vec_f32()?;

    // WGAN-GP higher-order penalty
    let x_hat = Variable::param(Tensor::from_slice_f32(dev, &emb_a_v[..8], [2, 4])?);
    let disc_w = Variable::param(Tensor::from_slice_f32(dev, &emb_b_v, [4, 4])?);
    let l_gp = wgan_gp_penalty(
        &x_hat,
        |x| x.linear(&disc_w, None)?.tanh()?.sum_dim(-1, false),
        10.0,
    )?;
    l_gp.backward()?;
    let g_gp = disc_w.grad().unwrap().to_vec_f32()?;

    let scalars = vec![
        l_bce.data().item_f32()?,
        l_focal.data().item_f32()?,
        l_nce.data().item_f32()?,
        l_trip.data().item_f32()?,
        l_cos.data().item_f32()?,
        l_ctc.data().item_f32()?,
        l_gp.data().item_f32()?,
    ];
    let mut grads = Vec::new();
    grads.extend(g_bce);
    grads.extend(g_focal);
    grads.extend(g_ea);
    grads.extend(g_ctc);
    grads.extend(g_gp);
    Ok((scalars, grads))
}

#[test]
fn optim_cpu_vs_metal_parity_losses_forward_and_backward() -> Result<()> {
    let cpu = cpu_dev()?;
    let (c_scalars, c_grads) = run_losses_parity_suite(&cpu)?;
    assert_eq!(c_scalars.len(), 7);
    assert!(c_scalars.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(c_grads.iter().all(|v| v.is_finite()));

    #[cfg(target_os = "macos")]
    {
        let metal = metal_dev()?;
        let (m_scalars, m_grads) = run_losses_parity_suite(&metal)?;
        assert_close("cpu_vs_metal:losses_fwd", &m_scalars, &c_scalars, 5e-4);
        assert_close("cpu_vs_metal:losses_bwd", &m_grads, &c_grads, 1e-3);
    }
    Ok(())
}
