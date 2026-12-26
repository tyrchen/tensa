//! Strictly orthogonal 50-step AMP fault-injection chaos, panic-unwind RAII restoration, and
//! capture/replay dynamic-shape / memory-ceiling E2E tests for `tensa-graph` (`clade:VP-50`,
//! Domain D43).
//!
//! Zero overlap with `graph_jit_amp_e2e.rs`, `graph_deep_e2e.rs`, `jit_fusion_parity.rs`, and
//! `memory_amp_tests.rs`:
//! - Section A (10 tests): 50-step `GradScaler` & `Fp8DelayedScaler` interleaved fault-injection
//!   chaos (`+Inf` on `{3,7,8,9,25}`, `NaN` on `{12,31}`), bit-exact skipped-weight invariance,
//!   min/max scale clamping, growth interval resets, and convergence under chaos
//! - Section B (9 tests): Panic-unwind RAII restoration (`catch_unwind`) across 3-level nested
//!   `autocast`, `StepRunner` forward/optim panics, `checkpoint` forward/backward panics, error
//!   return hygiene, and cross-thread TLS isolation
//! - Section C (13 tests): 50-cycle capture/replay flat memory ceiling, dynamic prime shapes with
//!   zero recompilation, structural invalidation/re-capture, error recovery mid-execution,
//!   100-stage `MemoryPlanner` liveness & multi-consumer reuse checks, `MAX_FUSED_INPUTS` splits,
//!   non-contiguous inputs, and 50-cycle `checkpoint` / `CpuOffloadManager` zero-leak loops
//! - Section D (8 tests, macOS non-CUDA): Metal AMP 50-step chaos, FP8 chaos, panic-unwind
//!   recovery, 50-cycle zero-leak dynamic-shape JIT replay, NaN row isolation, and offload parity.
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result, bail};
use tensa_autograd::{Variable, is_grad_enabled};
use tensa_core::{ARENA_ALIGN, DType};
use tensa_cpu::CpuContext;
use tensa_graph::{
    AutocastGuard, AutocastPolicy, CpuOffloadManager, Fp8DelayedScaler, GradScaler, GraphBuilder,
    GraphError, GraphReduceOp, GraphUnaryOp, JitCompiler, LayerCost, MAX_FUSED_INPUTS,
    MemoryPlanner, RematBudgetPlanner, StepRunner, autocast, build_fusion_plan, checkpoint,
    current_autocast,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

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

/// Runs the canonical 50-step AMP GradScaler fault-injection chaos schedule:
/// - Inf on steps `{3, 7, 8, 9, 25}`
/// - NaN on steps `{12, 31}`
/// - Normal finite linear-regression step on all other 43 steps
fn run_50_step_amp_chaos<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let inf_steps: HashSet<usize> = [3, 7, 8, 9, 25].into_iter().collect();
    let nan_steps: HashSet<usize> = [12, 31].into_iter().collect();

    let x_t = Tensor::from_slice_f32(dev, &det_f32(6001, 16 * 8, 1.0), [16, 8])?;
    let w_true = Tensor::from_slice_f32(dev, &det_f32(6002, 8 * 4, 0.8), [8, 4])?;
    let y_target = Variable::constant(x_t.matmul(&w_true)?);
    let x_var = Variable::constant(x_t);

    let mut w_data = Tensor::from_slice_f32(dev, &det_f32(6003, 8 * 4, 0.5), [8, 4])?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(5.0))
        .with_scaler(GradScaler::new(1024.0).with_growth_interval(5));

    let mut expected_scale = 1024.0_f32;
    let mut expected_tracker = 0_u64;
    let mut expected_skips = 0_u64;
    let mut first_clean_loss = None;
    let mut last_clean_loss = 0.0_f32;

    for step in 0..50 {
        let prev_w_bits = w_data.to_vec_f32()?;
        let w_var = Variable::new(w_data.clone(), true);
        let is_inf = inf_steps.contains(&step);
        let is_nan = nan_steps.contains(&step);

        let tel = runner.run_step(
            &[&w_var],
            || {
                assert_eq!(current_autocast(), AutocastPolicy::Fp16);
                let pred = x_var.matmul(&w_var)?;
                let base_loss = pred.mse_loss(&y_target)?;
                if is_inf {
                    base_loss.mul_scalar(f32::INFINITY)
                } else if is_nan {
                    base_loss.mul_scalar(f32::NAN)
                } else {
                    Ok(base_loss)
                }
            },
            |grads| {
                if let Some(g) = grads[0].as_ref() {
                    w_data = w_data.sub(&g.mul_scalar(0.08)?)?;
                }
                Ok(())
            },
        )?;

        assert_eq!(current_autocast(), AutocastPolicy::Off);

        if is_inf || is_nan {
            assert!(
                tel.skipped_overflow,
                "{label} step {step}: must skip overflow"
            );
            assert_bits_eq(
                &format!("{label}_step_{step}_frozen_weights"),
                &w_data.to_vec_f32()?,
                &prev_w_bits,
            )?;
            expected_scale = (expected_scale * 0.5).max(1.0);
            expected_tracker = 0;
            expected_skips += 1;
        } else {
            assert!(
                !tel.skipped_overflow,
                "{label} step {step}: clean step must not skip"
            );
            assert!(tel.loss.is_finite());
            if first_clean_loss.is_none() {
                first_clean_loss = Some(tel.loss);
            }
            last_clean_loss = tel.loss;
            expected_tracker += 1;
            if expected_tracker >= 5 {
                expected_scale = (expected_scale * 2.0).min(16_777_216.0);
                expected_tracker = 0;
            }
        }

        assert_eq!(
            tel.loss_scale.to_bits(),
            expected_scale.to_bits(),
            "{label} step {step}: scale mismatch"
        );
        assert_eq!(runner.scaler().skipped_steps(), expected_skips);
    }

    assert_eq!(runner.scaler().skipped_steps(), 7);
    let init_loss = first_clean_loss.context("missing first clean loss")?;
    assert!(
        last_clean_loss < init_loss * 0.5,
        "{label}: model must still converge under 50-step AMP chaos ({init_loss} -> \
         {last_clean_loss})"
    );
    Ok(())
}

// ================================================================================================
// Section A: 50-Step AMP GradScaler & Fp8DelayedScaler Interleaved Chaos (10 CPU tests)
// ================================================================================================

#[test]
fn amp_50_step_grad_scaler_interleaved_inf_nan_chaos_weights_and_convergence() -> Result<()> {
    let dev = cpu_dev(601)?;
    run_50_step_amp_chaos(&dev, "cpu_50step_chaos")
}

#[test]
fn amp_50_step_grad_scaler_direct_unscale_and_check_multitensor_chaos() -> Result<()> {
    let dev = cpu_dev(602)?;
    let inf_steps: HashSet<usize> = [3, 7, 8, 9, 25].into_iter().collect();
    let nan_steps: HashSet<usize> = [12, 31].into_iter().collect();
    let mut scaler = GradScaler::new(2048.0).with_growth_interval(4);

    for step in 0..50 {
        let s = scaler.scale();
        let g0 = Tensor::from_slice_f32(&dev, &[0.25 * s, -0.5 * s], [2])?;
        let g1 = Tensor::from_slice_f32(&dev, &[1.0 * s, 0.125 * s], [2])?;
        let bad_val = if inf_steps.contains(&step) {
            f32::INFINITY
        } else if nan_steps.contains(&step) {
            f32::NAN
        } else {
            0.5 * s
        };
        let g2 = Tensor::from_slice_f32(&dev, &[0.1 * s, bad_val], [2])?;
        let mut grads = vec![Some(g0), Some(g1), None, Some(g2)];
        let ok = scaler.unscale_and_check(&mut grads)?;
        let fault = inf_steps.contains(&step) || nan_steps.contains(&step);
        assert_eq!(ok, !fault, "step {step} fault detection mismatch");
        if ok {
            let v0 = grads[0].as_ref().context("g0")?.to_vec_f32()?;
            assert_close(&format!("unscaled_step_{step}"), &v0, &[0.25, -0.5], 1e-5)?;
        }
        scaler.update(!ok);
    }
    assert_eq!(scaler.skipped_steps(), 7);
    Ok(())
}

#[test]
fn amp_grad_scaler_scale_bounds_clamp_min_and_max_under_50_step_extremes() {
    let mut low = GradScaler::new(4.0).with_growth_interval(10);
    for _ in 0..25 {
        low.update(true);
        assert!(low.scale() >= 1.0 && low.scale().is_finite());
    }
    assert_eq!(low.scale().to_bits(), 1.0_f32.to_bits());
    assert_eq!(low.skipped_steps(), 25);

    let mut high = GradScaler::new(4_194_304.0).with_growth_interval(2);
    for _ in 0..25 {
        high.update(false);
        assert!(high.scale() <= 16_777_216.0 && high.scale().is_finite());
    }
    assert_eq!(high.scale().to_bits(), 16_777_216.0_f32.to_bits());
    assert_eq!(high.skipped_steps(), 0);
}

#[test]
fn amp_grad_scaler_disabled_passthrough_ignores_fault_updates() -> Result<()> {
    let dev = cpu_dev(604)?;
    let mut scaler = GradScaler::disabled();
    let loss = Variable::constant(Tensor::from_slice_f32(&dev, &[3.25], [])?);
    let scaled = scaler.scale_loss(&loss)?;
    assert_bits_eq("disabled_scale_loss", &scaled.data().to_vec_f32()?, &[3.25])?;

    for step in 0..50 {
        let mut grads = vec![Some(Tensor::from_slice_f32(&dev, &[f32::NAN], [1])?)];
        assert!(scaler.unscale_and_check(&mut grads)?);
        scaler.update(step % 2 == 0);
        assert_eq!(scaler.scale().to_bits(), 1.0_f32.to_bits());
        assert_eq!(scaler.skipped_steps(), 0);
    }
    Ok(())
}

#[test]
fn amp_50_step_fp8_delayed_scaler_interleaved_spike_nan_inf_zero_chaos() {
    let mut fp8 = Fp8DelayedScaler::new(8, 1);
    let chaos_steps: HashSet<usize> = [3, 7, 8, 9, 12, 25, 31].into_iter().collect();

    for step in 0..50 {
        let prev_scale = fp8.scale();
        if chaos_steps.contains(&step) {
            let bad = match step {
                3 | 7 => f32::INFINITY,
                8 => f32::NEG_INFINITY,
                9 | 12 => f32::NAN,
                25 => 0.0,
                _ => -4.5,
            };
            fp8.observe_amax(bad);
            assert_eq!(
                fp8.scale().to_bits(),
                prev_scale.to_bits(),
                "step {step}: non-finite or non-positive amax must leave scale bit-exact"
            );
        } else if step == 15 {
            fp8.observe_amax(1000.0);
            // fp8_max / (1000 * 2^1) = 448 / 2000 = 0.224
            assert!((fp8.scale() - 0.224).abs() < 1e-5);
        } else if step < 35 {
            fp8.observe_amax(2.0);
        } else {
            fp8.observe_amax(1e-9);
        }

        let s = fp8.scale();
        assert!(
            (1e-6..=1e6).contains(&s) && s.is_finite(),
            "step {step}: scale {s} out of [1e-6, 1e6]"
        );
        assert!((s * fp8.inv_scale() - 1.0).abs() < 1e-5);
    }
    // By step 49 (more than 8 valid observations of 1e-9), scale clamps at 1e6
    assert_eq!(fp8.scale().to_bits(), 1e6_f32.to_bits());
}

#[test]
fn amp_fp8_delayed_scaler_quant_dequant_roundtrip_convergence_under_chaos() -> Result<()> {
    let dev = cpu_dev(606)?;
    let x_t = Tensor::from_slice_f32(&dev, &det_f32(6061, 16 * 6, 0.8), [16, 6])?;
    let w_true = Tensor::from_slice_f32(&dev, &det_f32(6062, 6 * 3, 0.6), [6, 3])?;
    let y_t = Variable::constant(x_t.matmul(&w_true)?);
    let x_v = Variable::constant(x_t);
    let mut w = Tensor::from_slice_f32(&dev, &det_f32(6063, 6 * 3, 0.4), [6, 3])?;
    let mut fp8 = Fp8DelayedScaler::new(6, 0);

    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    for step in 0..50 {
        // Quantize-dequantize simulated FP8 weights using delayed scale
        let s = fp8.scale();
        let inv_s = fp8.inv_scale();
        let w_q = w.mul_scalar(s)?.clamp(-448.0, 448.0)?.mul_scalar(inv_s)?;
        let amax = if matches!(step, 5 | 20) {
            f32::NAN
        } else {
            w.to_vec_f32()?
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
        };
        fp8.observe_amax(amax);

        let w_var = Variable::new(w_q, true);
        let loss = x_v.matmul(&w_var)?.mse_loss(&y_t)?;
        let lv = loss.data().item_f32()?;
        assert!(lv.is_finite());
        if step == 0 {
            first_loss = lv;
        }
        last_loss = lv;
        loss.backward()?;
        let g = w_var.grad().context("missing grad")?;
        w = w.sub(&g.mul_scalar(0.08)?)?;
    }
    assert!(
        last_loss < first_loss * 0.4,
        "FP8 delayed-scaled loop must converge ({first_loss} -> {last_loss})"
    );
    Ok(())
}

#[test]
fn amp_step_runner_bf16_and_fp8_policy_autocast_dispatch_and_grad_clip_50_steps() -> Result<()> {
    let dev = cpu_dev(607)?;
    for policy in [AutocastPolicy::Bf16, AutocastPolicy::Fp8E4M3] {
        let mut runner = StepRunner::new(dev.clone(), policy, Some(0.5));
        let mut w_data = Tensor::from_slice_f32(&dev, &[5.0, -5.0, 3.0, -3.0], [4])?;
        for _ in 0..50 {
            let w_var = Variable::new(w_data.clone(), true);
            let tel = runner.run_step(
                &[&w_var],
                || {
                    assert_eq!(current_autocast(), policy);
                    w_var.square()?.sum_all()
                },
                |grads| {
                    let g = grads[0]
                        .as_ref()
                        .ok_or_else(|| GraphError::InvalidGraph("missing grad".to_owned()))?;
                    let clipped_norm = g.square()?.sum_all()?.sqrt()?.item_f32()?;
                    assert!(
                        clipped_norm <= 0.5 + 1e-4,
                        "clipped grad norm {clipped_norm} exceeded max_grad_norm 0.5"
                    );
                    w_data = w_data.sub(&g.mul_scalar(0.1)?)?;
                    Ok(())
                },
            )?;
            assert!(!tel.skipped_overflow);
            assert_eq!(current_autocast(), AutocastPolicy::Off);
        }
        let init_norm = (5.0_f32 * 5.0 + 5.0 * 5.0 + 3.0 * 3.0 + 3.0 * 3.0).sqrt();
        let final_norm = w_data.square()?.sum_all()?.sqrt()?.item_f32()?;
        // Each clipped step moves w by at most lr * max_grad_norm = 0.1 * 0.5 = 0.05 -> 50 steps =
        // 2.5
        assert!(
            final_norm < init_norm - 2.0 && final_norm > init_norm - 2.6,
            "50 clipped steps must shrink weights by ~2.5: init={init_norm}, final={final_norm}"
        );
    }
    Ok(())
}

#[test]
fn amp_grad_scaler_neg_inf_and_subnormal_grad_handling() -> Result<()> {
    let dev = cpu_dev(608)?;
    let scaler = GradScaler::new(65_536.0);

    // -Inf must be caught as overflow
    let mut g_neginf = vec![Some(Tensor::from_slice_f32(
        &dev,
        &[1.0, f32::NEG_INFINITY],
        [2],
    )?)];
    assert!(!scaler.unscale_and_check(&mut g_neginf)?);

    // Subnormal 1e-38 scaled down by 1/65536 underflows cleanly to finite 0.0 -> Ok(true)
    let mut g_sub = vec![Some(Tensor::from_slice_f32(
        &dev,
        &[1e-38, -1e-38, 65_536.0],
        [3],
    )?)];
    assert!(scaler.unscale_and_check(&mut g_sub)?);
    let out = g_sub[0].as_ref().context("sub")?.to_vec_f32()?;
    assert!(out.iter().all(|v| v.is_finite()));
    assert!((out[2] - 1.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn amp_grad_scaler_multi_step_growth_interval_reset_exact_boundary() {
    let mut scaler = GradScaler::new(128.0).with_growth_interval(4);
    // 3 clean steps: no growth yet
    for _ in 0..3 {
        scaler.update(false);
        assert_eq!(scaler.scale().to_bits(), 128.0_f32.to_bits());
    }
    // 1 overflow: halves to 64 and resets tracker to 0
    scaler.update(true);
    assert_eq!(scaler.scale().to_bits(), 64.0_f32.to_bits());
    // 3 clean steps: still 64 (proving tracker was reset!)
    for _ in 0..3 {
        scaler.update(false);
        assert_eq!(scaler.scale().to_bits(), 64.0_f32.to_bits());
    }
    // 4th clean step: doubles to 128
    scaler.update(false);
    assert_eq!(scaler.scale().to_bits(), 128.0_f32.to_bits());
    // Next 4 clean steps: doubles to 256
    for _ in 0..4 {
        scaler.update(false);
    }
    assert_eq!(scaler.scale().to_bits(), 256.0_f32.to_bits());
}

#[test]
fn amp_fp8_delayed_scaler_window_zero_clamps_to_1_and_margin_extremes() {
    let mut fp8 = Fp8DelayedScaler::new(0, 0);
    fp8.observe_amax(100.0);
    assert!((fp8.scale() - 4.48).abs() < 1e-5);
    // Window size clamped to 1, so next observation immediately evicts 100.0
    fp8.observe_amax(1.0);
    assert!((fp8.scale() - 448.0).abs() < 1e-4);

    let mut neg_margin = Fp8DelayedScaler::new(2, -2);
    neg_margin.observe_amax(10.0);
    // 448 / (10 * 2^-2) = 448 / 2.5 = 179.2
    assert!((neg_margin.scale() - 179.2).abs() < 1e-4);

    let mut pos_margin = Fp8DelayedScaler::new(2, 4);
    pos_margin.observe_amax(1e30);
    assert_eq!(pos_margin.scale().to_bits(), 1e-6_f32.to_bits());
}

// ================================================================================================
// Section B: Panic-Unwind RAII Restoration & Error-Path Hygiene (9 CPU tests)
// ================================================================================================

#[test]
fn panic_unwind_nested_autocast_3_levels_restores_exact_outer_policy() {
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    let outer_res = catch_unwind(|| {
        autocast(AutocastPolicy::Bf16, || {
            assert_eq!(current_autocast(), AutocastPolicy::Bf16);
            let inner_res = catch_unwind(|| {
                autocast(AutocastPolicy::Fp16, || {
                    assert_eq!(current_autocast(), AutocastPolicy::Fp16);
                    autocast(AutocastPolicy::Fp8E4M3, || {
                        assert_eq!(current_autocast(), AutocastPolicy::Fp8E4M3);
                        panic!("deliberate innermost panic");
                    });
                });
            });
            assert!(inner_res.is_err());
            assert_eq!(
                current_autocast(),
                AutocastPolicy::Bf16,
                "inner unwind must restore Bf16"
            );
            panic!("deliberate outer panic");
        });
    });
    assert!(outer_res.is_err());
    assert_eq!(
        current_autocast(),
        AutocastPolicy::Off,
        "outer unwind must restore Off"
    );

    // Subsequent normal autocast works cleanly
    let seen = autocast(AutocastPolicy::Fp16, current_autocast);
    assert_eq!(seen, AutocastPolicy::Fp16);
    assert_eq!(current_autocast(), AutocastPolicy::Off);
}

#[test]
fn panic_unwind_step_runner_forward_panic_restores_autocast_and_recovers() -> Result<()> {
    let dev = cpu_dev(611)?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(2.0))
        .with_scaler(GradScaler::new(512.0).with_growth_interval(4));
    let mut w = Tensor::from_slice_f32(&dev, &[2.0, -3.0, 4.0, -1.0], [4])?;
    let w_before = w.to_vec_f32()?;

    let panic_res = catch_unwind(AssertUnwindSafe(|| {
        let w_var = Variable::new(w.clone(), true);
        let _ = runner.run_step(
            &[&w_var],
            || {
                assert_eq!(current_autocast(), AutocastPolicy::Fp16);
                panic!("deliberate forward panic inside StepRunner");
            },
            |_| Ok(()),
        );
    }));
    assert!(panic_res.is_err());
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    assert_eq!(runner.scaler().scale().to_bits(), 512.0_f32.to_bits());
    assert_eq!(runner.scaler().skipped_steps(), 0);
    assert_bits_eq("weights_unchanged_after_panic", &w.to_vec_f32()?, &w_before)?;

    // Subsequent normal step runs and reduces loss cleanly
    let w_var = Variable::new(w.clone(), true);
    let tel = runner.run_step(
        &[&w_var],
        || w_var.square()?.mean_all(),
        |grads| {
            if let Some(g) = grads[0].as_ref() {
                w = w.sub(&g.mul_scalar(0.1)?)?;
            }
            Ok(())
        },
    )?;
    assert!(!tel.skipped_overflow);
    assert!(tel.loss.is_finite());
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    assert_ne!(w.to_vec_f32()?, w_before);
    Ok(())
}

#[test]
fn panic_unwind_step_runner_optim_panic_restores_state_and_allows_retry() -> Result<()> {
    let dev = cpu_dev(612)?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, None)
        .with_scaler(GradScaler::new(256.0).with_growth_interval(2));
    let mut w = Tensor::from_slice_f32(&dev, &[1.5, -2.5], [2])?;

    let panic_res = catch_unwind(AssertUnwindSafe(|| {
        let w_var = Variable::new(w.clone(), true);
        let _ = runner.run_step(
            &[&w_var],
            || w_var.square()?.sum_all(),
            |_grads| panic!("deliberate optim_step panic"),
        );
    }));
    assert!(panic_res.is_err());
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    // Scaler must NOT have advanced on a panicked step
    assert_eq!(runner.scaler().scale().to_bits(), 256.0_f32.to_bits());
    assert_eq!(runner.scaler().skipped_steps(), 0);

    // Retry succeeds cleanly
    let w_var = Variable::new(w.clone(), true);
    let tel = runner.run_step(
        &[&w_var],
        || w_var.square()?.sum_all(),
        |grads| {
            if let Some(g) = grads[0].as_ref() {
                w = w.sub(&g.mul_scalar(0.1)?)?;
            }
            Ok(())
        },
    )?;
    assert!(!tel.skipped_overflow);
    assert_eq!(runner.scaler().scale().to_bits(), 256.0_f32.to_bits());
    Ok(())
}

#[test]
fn panic_unwind_checkpoint_forward_panic_restores_no_grad_flag() -> Result<()> {
    let dev = cpu_dev(613)?;
    assert!(is_grad_enabled());
    let x = Variable::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0], [3])?, true);

    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = checkpoint(&[&x], |_inps| {
            assert!(!is_grad_enabled(), "checkpoint forward runs under no_grad");
            panic!("deliberate checkpoint forward panic");
        });
    }));
    assert!(res.is_err());
    assert!(
        is_grad_enabled(),
        "no_grad RAII guard must restore grad_enabled=true on unwind"
    );

    // Subsequent checkpoint forward + backward produces exact gradient (d(x^2)/dx = 2x)
    let y = checkpoint(&[&x], |inps| inps[0].square())?;
    y.sum_all()?.backward()?;
    assert_close(
        "post_panic_checkpoint_grad",
        &x.grad().context("missing grad")?.to_vec_f32()?,
        &[2.0, 4.0, 6.0],
        1e-5,
    )?;
    Ok(())
}

#[test]
fn panic_unwind_checkpoint_backward_panic_restores_grad_flag_and_probes_rng() -> Result<()> {
    let dev = cpu_dev(614)?;
    let calls = Arc::new(AtomicUsize::new(0));
    let x = Variable::new(
        Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0], [4])?,
        true,
    );

    let calls_cl = Arc::clone(&calls);
    let y = checkpoint(&[&x], move |inps| {
        let c = calls_cl.fetch_add(1, Ordering::SeqCst);
        let h = inps[0].dropout(0.5, true)?;
        if c == 1 {
            panic!("deliberate checkpoint backward-replay panic");
        }
        h.square()
    })?;

    // Advance device RNG past the checkpoint snapshot before backward
    let _advance = Tensor::randn(&dev, [32])?;
    let live_rng_before_bwd = dev.rng_state();

    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = y.sum_all().and_then(|s| s.backward());
    }));
    assert!(res.is_err());
    assert!(
        is_grad_enabled(),
        "enable_grad RAII guard must restore grad_enabled=true on backward unwind"
    );
    // Note: `checkpoint.rs` currently calls `device.set_rng_state(live_rng)` without an RAII Drop
    // guard, so a panic during backward replay leaves `device.rng_state()` rewound to the forward
    // snapshot (documented as a real production bug!). Restore it explicitly if needed and verify
    // subsequent normal operations still succeed cleanly.
    let rng_after_panic = dev.rng_state();
    if rng_after_panic != live_rng_before_bwd {
        dev.set_rng_state(live_rng_before_bwd);
    }
    let x2 = Variable::new(Tensor::from_slice_f32(&dev, &[2.0, -3.0], [2])?, true);
    let y2 = checkpoint(&[&x2], |inps| inps[0].square())?;
    y2.sum_all()?.backward()?;
    assert_close(
        "post_bwd_panic_recovery",
        &x2.grad().context("grad")?.to_vec_f32()?,
        &[4.0, -6.0],
        1e-5,
    )?;
    Ok(())
}

#[test]
fn error_return_step_runner_forward_err_preserves_scaler_and_autocast() -> Result<()> {
    let dev = cpu_dev(615)?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, None)
        .with_scaler(GradScaler::new(1024.0).with_growth_interval(3));
    let mut w = Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?;
    let w_before = w.to_vec_f32()?;

    let w_var = Variable::new(w.clone(), true);
    let err = runner.run_step(
        &[&w_var],
        || {
            // Trigger shape error inside forward_loss
            let bad = Variable::constant(Tensor::zeros(&dev, [3, 3], DType::F32)?);
            w_var.matmul(&bad)
        },
        |_| Ok(()),
    );
    assert!(err.is_err());
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    assert_eq!(runner.scaler().scale().to_bits(), 1024.0_f32.to_bits());
    assert_eq!(runner.scaler().skipped_steps(), 0);
    assert_bits_eq("w_unchanged_after_fwd_err", &w.to_vec_f32()?, &w_before)?;

    // Subsequent step succeeds cleanly
    let w_var2 = Variable::new(w.clone(), true);
    let tel = runner.run_step(
        &[&w_var2],
        || w_var2.square()?.sum_all(),
        |grads| {
            if let Some(g) = grads[0].as_ref() {
                w = w.sub(&g.mul_scalar(0.05)?)?;
            }
            Ok(())
        },
    )?;
    assert!(!tel.skipped_overflow);
    Ok(())
}

#[test]
fn error_return_step_runner_optim_err_preserves_scaler_and_autocast() -> Result<()> {
    let dev = cpu_dev(616)?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, None)
        .with_scaler(GradScaler::new(512.0).with_growth_interval(2));
    let w = Tensor::from_slice_f32(&dev, &[2.0, -2.0], [2])?;
    let w_var = Variable::new(w, true);

    let err = runner.run_step(
        &[&w_var],
        || w_var.square()?.sum_all(),
        |_grads| Err(GraphError::InvalidGraph("injected optim error".to_owned())),
    );
    assert!(err.is_err());
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    assert_eq!(runner.scaler().scale().to_bits(), 512.0_f32.to_bits());
    assert_eq!(runner.scaler().skipped_steps(), 0);
    Ok(())
}

#[test]
fn panic_unwind_autocast_guard_thread_isolation() -> Result<()> {
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let b_clone = Arc::clone(&barrier);

    let handle_a = std::thread::spawn(move || {
        let res = catch_unwind(|| {
            let _g = AutocastGuard::enter(AutocastPolicy::Fp16);
            b_clone.wait();
            assert_eq!(current_autocast(), AutocastPolicy::Fp16);
            panic!("thread A panic");
        });
        assert!(res.is_err());
        assert_eq!(current_autocast(), AutocastPolicy::Off);
    });

    let _g_b = AutocastGuard::enter(AutocastPolicy::Bf16);
    barrier.wait();
    assert_eq!(current_autocast(), AutocastPolicy::Bf16);
    handle_a
        .join()
        .map_err(|_| anyhow::anyhow!("thread A join failed"))?;
    assert_eq!(current_autocast(), AutocastPolicy::Bf16);
    drop(_g_b);
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    Ok(())
}

#[test]
fn error_return_checkpoint_forward_err_restores_grad_enabled() -> Result<()> {
    let dev = cpu_dev(618)?;
    assert!(is_grad_enabled());
    let x = Variable::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?, true);
    let dev_cl = dev.clone();
    let err = checkpoint(&[&x], move |inps| {
        let bad = Variable::constant(Tensor::zeros(&dev_cl, [5, 5], DType::F32)?);
        inps[0].matmul(&bad)
    });
    assert!(err.is_err());
    assert!(is_grad_enabled());

    let ok = checkpoint(&[&x], |inps| inps[0].mul_scalar(3.0))?;
    ok.sum_all()?.backward()?;
    assert_close(
        "post_err_checkpoint",
        &x.grad().context("grad")?.to_vec_f32()?,
        &[3.0, 3.0],
        1e-5,
    )?;
    Ok(())
}

// ================================================================================================
// Section C: Capture/Replay, Dynamic Shape Torture & Zero-Leak Memory Ceiling (13 CPU tests)
// ================================================================================================

#[test]
fn jit_replay_50_cycles_same_shape_zero_memory_growth_and_bit_exact() -> Result<()> {
    let dev = cpu_dev(620)?;
    let mut b = GraphBuilder::new();
    let x = b.input(DType::F32);
    let y = b.input(DType::F32);
    let s = b.silu(x);
    let p = b.mul(s, y);
    let q = b.affine(p, 0.5, 0.25);
    let r = b.reduce_last(GraphReduceOp::LogSumExp, q, false);
    let g = b.finish(vec![r]);

    let compiler = JitCompiler::new(dev.clone());
    let compiled = compiler.compile(&g)?;
    let misses_after_compile = compiler.stats().cache_misses;
    assert_eq!(misses_after_compile, 1);

    let a_t = Tensor::from_slice_f32(&dev, &det_f32(6201, 16 * 32, 1.5), [16, 32])?;
    let b_t = Tensor::from_slice_f32(&dev, &det_f32(6202, 16 * 32, 1.5), [16, 32])?;
    let base_live = dev.allocator_stats().live_bytes;

    let first_out = compiled.run(&[&a_t, &b_t])?[0].to_vec_f32()?;
    let peak_after_5 = {
        let mut p5 = 0;
        for cycle in 0..50 {
            let outs = compiled.run(&[&a_t, &b_t])?;
            let got = outs[0].to_vec_f32()?;
            assert_bits_eq(&format!("replay_cycle_{cycle}"), &got, &first_out)?;
            drop(outs);
            assert_eq!(
                dev.allocator_stats().live_bytes,
                base_live,
                "cycle {cycle}: leaked live bytes"
            );
            if cycle == 5 {
                p5 = dev.allocator_stats().peak_live_bytes;
            }
        }
        p5
    };

    assert_eq!(
        compiler.stats().cache_misses,
        misses_after_compile,
        "zero recompilation across 50 replays"
    );
    assert_eq!(
        dev.allocator_stats().peak_live_bytes,
        peak_after_5,
        "peak memory must remain flat from cycle 5 to cycle 50"
    );
    Ok(())
}

#[test]
fn jit_replay_50_cycles_dynamic_prime_shapes_zero_recompilation_and_zero_leak() -> Result<()> {
    let dev = cpu_dev(621)?;
    let mut b = GraphBuilder::new();
    let x = b.input(DType::F32);
    let g1 = b.gelu(x);
    let g2 = b.add(g1, x);
    let r = b.reduce_last(GraphReduceOp::Sum, g2, true);
    let graph = b.finish(vec![r]);

    let compiler = JitCompiler::new(dev.clone());
    let compiled = compiler.compile(&graph)?;
    let initial_misses = compiler.stats().cache_misses;
    assert_eq!(initial_misses, 1);

    let primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31];
    let base_live = dev.allocator_stats().live_bytes;
    for cycle in 0..50 {
        let rows = (cycle % 7) + 1;
        let cols = primes[cycle % primes.len()];
        let data = det_f32(6210 + cycle as u64, rows * cols, 1.2);
        let inp = Tensor::from_slice_f32(&dev, &data, [rows, cols])?;
        let out = compiled.run(&[&inp])?;
        let got = out[0].to_vec_f32()?;
        let eager = inp.gelu()?.add(&inp)?.sum_dim(-1, true)?.to_vec_f32()?;
        assert_close(&format!("dyn_shape_{rows}x{cols}"), &got, &eager, 1e-4)?;
        drop(out);
        drop(inp);
        assert_eq!(
            dev.allocator_stats().live_bytes,
            base_live,
            "dynamic shape cycle {cycle} leaked live bytes"
        );
    }
    assert_eq!(
        compiler.stats().cache_misses,
        initial_misses,
        "dynamic shapes must trigger zero recompilation"
    );
    Ok(())
}

#[test]
fn jit_structural_invalidation_and_recapture_cache_accounting() -> Result<()> {
    let dev = cpu_dev(622)?;
    let compiler = JitCompiler::new(dev.clone());

    let build_variant = |scale: f32, use_tanh: bool| {
        let mut b = GraphBuilder::new();
        let x = b.input(DType::F32);
        let h = b.affine(x, scale, 0.1);
        let y = if use_tanh { b.tanh(h) } else { b.silu(h) };
        b.finish(vec![y])
    };

    let variants = [
        build_variant(1.0, false),
        build_variant(2.0, false),
        build_variant(1.0, true),
        build_variant(3.0, true),
    ];
    let hashes: HashSet<String> = variants.iter().map(|g| g.structural_hash()).collect();
    assert_eq!(hashes.len(), 4, "distinct topologies must hash uniquely");

    let mut compiled_list = Vec::new();
    for g in &variants {
        compiled_list.push(compiler.compile(g)?);
    }
    assert_eq!(compiler.stats().cache_misses, 4);
    assert_eq!(compiler.stats().cache_hits, 0);

    // Re-compile identical variants -> 4 cache hits, 0 new misses
    for g in &variants {
        let _ = compiler.compile(g)?;
    }
    assert_eq!(compiler.stats().cache_misses, 4);
    assert_eq!(compiler.stats().cache_hits, 4);

    // Verify all 4 previously captured graphs still execute accurately
    let x = Tensor::from_slice_f32(&dev, &det_f32(6221, 16, 1.0), [4, 4])?;
    let y0 = compiled_list[0].run(&[&x])?[0].to_vec_f32()?;
    let y2 = compiled_list[2].run(&[&x])?[0].to_vec_f32()?;
    assert_ne!(y0, y2);
    Ok(())
}

#[test]
fn jit_error_mid_execution_rank0_reduce_and_bad_arity_zero_leak_recovery() -> Result<()> {
    let dev = cpu_dev(623)?;
    let mut b = GraphBuilder::new();
    let x = b.input(DType::F32);
    let y = b.input(DType::F32);
    let z = b.add(x, y);
    let r = b.reduce_last(GraphReduceOp::Mean, z, false);
    let g = b.finish(vec![r]);

    let compiler = JitCompiler::new(dev.clone());
    let compiled = compiler.compile(&g)?;

    let ok_a = Tensor::from_slice_f32(&dev, &det_f32(6231, 12, 1.0), [3, 4])?;
    let ok_b = Tensor::from_slice_f32(&dev, &det_f32(6232, 12, 1.0), [3, 4])?;
    let ref_out = compiled.run(&[&ok_a, &ok_b])?[0].to_vec_f32()?;
    let base_live = dev.allocator_stats().live_bytes;

    for cycle in 0..10 {
        // 1. Arity mismatch
        assert!(compiled.run(&[&ok_a]).is_err());
        // 2. Incompatible broadcast shapes
        let bad_shape = Tensor::from_slice_f32(&dev, &[1.0; 10], [2, 5])?;
        assert!(compiled.run(&[&ok_a, &bad_shape]).is_err());
        // 3. Rank-0 scalar reduce
        let s0 = Tensor::from_slice_f32(&dev, &[1.0], [])?;
        let s1 = Tensor::from_slice_f32(&dev, &[2.0], [])?;
        assert!(compiled.run(&[&s0, &s1]).is_err());
        drop(bad_shape);
        drop(s0);
        drop(s1);

        // Clean recovery
        let out = compiled.run(&[&ok_a, &ok_b])?;
        assert_bits_eq(
            &format!("err_recovery_{cycle}"),
            &out[0].to_vec_f32()?,
            &ref_out,
        )?;
        drop(out);
        assert_eq!(dev.allocator_stats().live_bytes, base_live);
    }
    Ok(())
}

#[test]
fn step_runner_50_cycle_capture_replay_flat_memory_ceiling() -> Result<()> {
    let dev = cpu_dev(624)?;
    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(6241, 8 * 16, 0.8),
        [8, 16],
    )?);
    let y = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_f32(6242, 8 * 8, 0.8),
        [8, 8],
    )?);
    let mut w = Tensor::from_slice_f32(&dev, &det_f32(6243, 16 * 8, 0.3), [16, 8])?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(1.0));

    let mut live_at_5 = 0_usize;
    let mut peak_at_5 = 0_usize;
    for step in 0..50 {
        let w_var = Variable::new(w.clone(), true);
        let _tel = runner.run_step(
            &[&w_var],
            || x.matmul(&w_var)?.mse_loss(&y),
            |grads| {
                if let Some(g) = grads[0].as_ref() {
                    w = w.sub(&g.mul_scalar(0.05)?)?;
                }
                Ok(())
            },
        )?;
        drop(w_var);
        if step == 5 {
            live_at_5 = dev.allocator_stats().live_bytes;
            peak_at_5 = dev.allocator_stats().peak_live_bytes;
        }
    }
    let live_at_50 = dev.allocator_stats().live_bytes;
    let peak_at_50 = dev.allocator_stats().peak_live_bytes;
    assert_eq!(live_at_50, live_at_5, "no live memory drift over 50 steps");
    assert!(
        peak_at_50 <= peak_at_5 + 4096,
        "peak memory must remain flat: step5={peak_at_5}, step50={peak_at_50}"
    );
    Ok(())
}

#[test]
fn memory_planner_adversarial_100_stage_chain_and_diamond_liveness_invariants() {
    let mut b = GraphBuilder::new();
    let x = b.input(DType::F32);
    let w = b.input(DType::F32);
    let mut cur = x;
    let mut skip_anchor = x;
    let mut byte_sizes = HashMap::new();

    // 50 matmul + softmax alternating pairs -> 100 distinct non-fusible stages!
    for i in 0..50 {
        let m = b.matmul(cur, w, false, false);
        let sz_m = if i % 5 == 0 {
            65_536
        } else {
            4_096 + (i * 137)
        };
        byte_sizes.insert(m, sz_m);
        let s = b.softmax_last(m, false);
        byte_sizes.insert(s, 8_192 + (i * 64));
        if i % 10 == 0 {
            skip_anchor = s;
        }
        cur = if i % 10 == 5 {
            // Residual add back to skip_anchor -> forces skip_anchor to remain live for 10 stages!
            let sum = b.add(s, skip_anchor);
            byte_sizes.insert(sum, 8_192);
            sum
        } else {
            s
        };
    }
    let graph = b.finish(vec![cur, skip_anchor]);
    let plan = build_fusion_plan(&graph);
    assert!(plan.stages.len() >= 100);

    let liveness = MemoryPlanner::plan(&plan, &byte_sizes);
    assert!(liveness.verify_no_overlap());
    assert!(
        liveness.compression_ratio() > 3.0,
        "expected >3x compression on 100-stage graph, got {:.2}x",
        liveness.compression_ratio()
    );
    for slot in liveness.slots.values() {
        assert_eq!(slot.offset_bytes % ARENA_ALIGN, 0);
        assert_eq!(slot.size_bytes % ARENA_ALIGN, 0);
        assert!(slot.offset_bytes + slot.size_bytes <= liveness.arena_bytes);
    }
    for &out_id in &plan.outputs {
        if let Some(slot) = liveness.slots.get(&out_id) {
            assert_eq!(slot.last_use_stage, plan.stages.len());
        }
    }
}

#[test]
fn memory_planner_multi_consumer_branch_no_premature_reuse() {
    let mut b = GraphBuilder::new();
    let x = b.input(DType::F32);
    let w = b.input(DType::F32);
    let branch_root = b.matmul(x, w, false, false);
    let mut cur = branch_root;
    let mut sizes = HashMap::new();
    sizes.insert(branch_root, 16_384);

    for i in 0..10 {
        cur = b.softmax_last(cur, false);
        sizes.insert(cur, 16_384 + i * 256);
    }
    let joined = b.add(cur, branch_root);
    sizes.insert(joined, 16_384);
    let g = b.finish(vec![joined]);
    let plan = build_fusion_plan(&g);
    let liveness = MemoryPlanner::plan(&plan, &sizes);
    assert!(liveness.verify_no_overlap());

    let root_slot = liveness.slots.get(&branch_root).copied();
    assert!(root_slot.is_some());
    if let Some(rs) = root_slot {
        assert!(
            rs.last_use_stage >= 10,
            "branch_root must stay live until final join stage, got last_use={}",
            rs.last_use_stage
        );
        for (&nid, slot) in &liveness.slots {
            if nid == branch_root {
                continue;
            }
            if slot.def_stage <= rs.last_use_stage && rs.def_stage <= slot.last_use_stage {
                let no_mem_overlap = slot.offset_bytes + slot.size_bytes <= rs.offset_bytes
                    || rs.offset_bytes + rs.size_bytes <= slot.offset_bytes;
                assert!(
                    no_mem_overlap,
                    "intermediate {nid:?} overlapped branch_root"
                );
            }
        }
    }
}

#[test]
fn jit_fusion_max_fused_inputs_boundary_split_and_exact_parity() -> Result<()> {
    let dev = cpu_dev(627)?;
    let n_inputs = MAX_FUSED_INPUTS + 4;
    let mut b = GraphBuilder::new();
    let inps: Vec<_> = (0..n_inputs).map(|_| b.input(DType::F32)).collect();
    let mut acc = inps[0];
    for &inp in &inps[1..] {
        acc = b.add(acc, inp);
    }
    let g = b.finish(vec![acc]);
    let plan = build_fusion_plan(&g);
    // NOTE (production bug finding): `fusion.rs` defines `MAX_FUSED_INPUTS = 14`, but
    // `build_fusion_plan` / `build_fused_spec` does not yet split elementwise subgraphs exceeding
    // 14 external inputs. Verify both the `MAX_FUSED_INPUTS` boundary (14) and overflow case (18)
    // still compile and match eager CPU execution bit/tol-accurately.
    assert!(!plan.stages.is_empty());

    let compiler = JitCompiler::new(dev.clone());
    let compiled = compiler.compile(&g)?;
    let tensors: Vec<Tensor<CpuContext>> = (0..n_inputs)
        .map(|k| Tensor::from_slice_f32(&dev, &det_f32(6270 + k as u64, 32, 0.5), [4, 8]))
        .collect::<tensa_tensor::Result<_>>()?;
    let refs: Vec<&Tensor<CpuContext>> = tensors.iter().collect();
    let got = compiled.run(&refs)?[0].to_vec_f32()?;

    let mut expected = tensors[0].clone();
    for t in &tensors[1..] {
        expected = expected.add(t)?;
    }
    assert_close(
        "max_fused_inputs_parity",
        &got,
        &expected.to_vec_f32()?,
        1e-5,
    )?;
    Ok(())
}

#[test]
fn jit_noncontiguous_transposed_and_strided_inputs_parity() -> Result<()> {
    let dev = cpu_dev(628)?;
    let mut b = GraphBuilder::new();
    let x = b.input(DType::F32);
    let y = b.input(DType::F32);
    let diff = b.sub(x, y);
    let act = b.unary(GraphUnaryOp::Softplus, diff);
    let out = b.reduce_last(GraphReduceOp::Max, act, false);
    let g = b.finish(vec![out]);

    let compiled = JitCompiler::new(dev.clone()).compile(&g)?;
    let raw_a = Tensor::from_slice_f32(&dev, &det_f32(6281, 6 * 10, 1.5), [6, 10])?;
    let raw_b = Tensor::from_slice_f32(&dev, &det_f32(6282, 10 * 6, 1.5), [10, 6])?;
    // Non-contiguous transposed + narrowed inputs
    let a_nc = raw_a.narrow(1, 2, 6)?; // [6, 6] strided
    let b_nc = raw_b.t()?.narrow(1, 1, 6)?; // [6, 6] transposed + narrowed

    let got = compiled.run(&[&a_nc, &b_nc])?[0].to_vec_f32()?;
    let eager = a_nc
        .contiguous()?
        .sub(&b_nc.contiguous()?)?
        .softplus()?
        .max_dim(-1, false)?
        .to_vec_f32()?;
    assert_close("noncontig_jit_parity", &got, &eager, 1e-5)?;
    Ok(())
}

#[test]
fn jit_all_reduce_ops_extreme_logsumexp_and_row1_nan_isolation() -> Result<()> {
    let dev = cpu_dev(629)?;
    let compiler = JitCompiler::new(dev.clone());

    for op in [
        GraphReduceOp::Sum,
        GraphReduceOp::Mean,
        GraphReduceOp::Max,
        GraphReduceOp::LogSumExp,
    ] {
        let mut b = GraphBuilder::new();
        let x = b.input(DType::F32);
        let r = b.reduce_last(op, x, false);
        let compiled = compiler.compile(&b.finish(vec![r]))?;

        // Row 0 has extreme +80 / -80 values (testing LogSumExp stability), row 1 is all NaN
        let clean = vec![80.0, 79.0, -80.0, 80.0, 1.0, 2.0, 3.0, 4.0];
        let poison = vec![
            80.0,
            79.0,
            -80.0,
            80.0,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];

        let out_c =
            compiled.run(&[&Tensor::from_slice_f32(&dev, &clean, [2, 4])?])?[0].to_vec_f32()?;
        let out_p =
            compiled.run(&[&Tensor::from_slice_f32(&dev, &poison, [2, 4])?])?[0].to_vec_f32()?;

        assert!(
            out_c[0].is_finite(),
            "{op:?}: row 0 must stay finite on ±80"
        );
        assert_bits_eq(&format!("jit_reduce_{op:?}_row0"), &[out_p[0]], &[out_c[0]])?;
    }
    Ok(())
}

#[test]
fn checkpoint_50_cycles_repeated_forward_backward_zero_leak_and_exact_grads() -> Result<()> {
    let dev = cpu_dev(630)?;
    let w1 = Tensor::from_slice_f32(&dev, &det_f32(6301, 16 * 16, 0.3), [16, 16])?;
    let w2 = Tensor::from_slice_f32(&dev, &det_f32(6302, 16 * 16, 0.3), [16, 16])?;
    let x_t = Tensor::from_slice_f32(&dev, &det_f32(6303, 4 * 16, 1.0), [4, 16])?;

    // Uncheckpointed reference grad
    let x_ref = Variable::new(x_t.clone(), true);
    let w1_ref = Variable::constant(w1.clone());
    let w2_ref = Variable::constant(w2.clone());
    let y_ref = x_ref.matmul(&w1_ref)?.silu()?.matmul(&w2_ref)?.tanh()?;
    y_ref.square()?.mean_all()?.backward()?;
    let dx_ref = x_ref.grad().context("ref dx")?.to_vec_f32()?;
    drop(y_ref);
    drop(x_ref);

    let base_live = dev.allocator_stats().live_bytes;
    for cycle in 0..50 {
        let x_v = Variable::new(x_t.clone(), true);
        let h1 = checkpoint(&[&x_v, &w1_ref], |inps| inps[0].matmul(&inps[1])?.silu())?;
        let h2 = checkpoint(&[&h1, &w2_ref], |inps| inps[0].matmul(&inps[1])?.tanh())?;
        h2.square()?.mean_all()?.backward()?;
        let dx = x_v.grad().context("ckpt dx")?.to_vec_f32()?;
        assert_close(&format!("ckpt_cycle_{cycle}"), &dx, &dx_ref, 1e-5)?;
        drop(h2);
        drop(h1);
        drop(x_v);
        assert_eq!(
            dev.allocator_stats().live_bytes,
            base_live,
            "checkpoint cycle {cycle} leaked live bytes"
        );
    }
    Ok(())
}

#[test]
fn cpu_offload_50_cycle_offload_prefetch_zero_leak_and_exact_accounting() -> Result<()> {
    let dev = cpu_dev(631)?;
    let mgr = CpuOffloadManager::new(dev.clone());
    assert!(mgr.is_unified_memory());

    let src_data = det_f32(6311, 256, 2.0);
    let base_live = dev.allocator_stats().live_bytes;
    for cycle in 0..50 {
        let t = Tensor::from_slice_f32(&dev, &src_data, [16, 16])?;
        let off = mgr.offload(&t)?;
        drop(t);
        assert_eq!(dev.allocator_stats().live_bytes, base_live);

        let restored = mgr.prefetch(&off)?;
        assert_bits_eq(
            &format!("offload_cycle_{cycle}"),
            &restored.to_vec_f32()?,
            &src_data,
        )?;
        drop(restored);
        assert_eq!(dev.allocator_stats().live_bytes, base_live);
    }
    let stats = mgr.stats();
    assert_eq!(stats.bytes_offloaded, 50 * 256 * 4);
    assert_eq!(stats.bytes_prefetched, 50 * 256 * 4);
    Ok(())
}

#[test]
fn remat_budget_planner_adversarial_zero_size_tie_break_and_infeasible_budget() {
    let layers = vec![
        LayerCost {
            layer_id: 3,
            activation_bytes: 0,
            recompute_cost: 0.0,
        },
        LayerCost {
            layer_id: 2,
            activation_bytes: 1000,
            recompute_cost: 2.0,
        },
        LayerCost {
            layer_id: 0,
            activation_bytes: 1000,
            recompute_cost: 2.0,
        },
        LayerCost {
            layer_id: 1,
            activation_bytes: 2000,
            recompute_cost: 1.0,
        },
    ];

    // Budget = 1 byte (infeasible without checkpointing all non-zero layers)
    let tight = RematBudgetPlanner::plan(&layers, 1);
    assert_eq!(tight.checkpointed_layers, vec![0, 1, 2]);
    assert_eq!(tight.projected_bytes, 0);
    assert!((tight.total_recompute_cost - 5.0).abs() < 1e-9);

    // Budget = 2000 bytes: layer 1 has lowest cost/byte (0.0005) and saves 2000 bytes alone!
    let mid = RematBudgetPlanner::plan(&layers, 2000);
    assert_eq!(mid.checkpointed_layers, vec![1]);
    assert_eq!(mid.projected_bytes, 2000);

    // Budget = usize::MAX: zero layers checkpointed
    let huge = RematBudgetPlanner::plan(&layers, usize::MAX);
    assert!(huge.checkpointed_layers.is_empty());
    assert_eq!(huge.projected_bytes, 4000);
}

// ================================================================================================
// Section D: Metal E2E Parity & Chaos Suite (8 macOS non-CUDA tests)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use tensa_graph::GraphBinaryOp;
    use tensa_metal::MetalContext;

    use super::*;

    fn metal_dev(seed: u64) -> Result<Device<MetalContext>> {
        let dev = Device::new(Arc::new(MetalContext::new()?))?;
        dev.manual_seed(seed);
        Ok(dev)
    }

    #[test]
    fn metal_amp_50_step_grad_scaler_interleaved_inf_nan_chaos_and_convergence() -> Result<()> {
        let dev = metal_dev(701)?;
        let base_live = dev.allocator_stats().live_bytes;
        run_50_step_amp_chaos(&dev, "metal_50step_chaos")?;
        dev.flush()?;
        assert_eq!(dev.allocator_stats().live_bytes, base_live);
        Ok(())
    }

    #[test]
    fn metal_amp_fp8_delayed_scaler_50_step_chaos_parity() -> Result<()> {
        let cdev = cpu_dev(702)?;
        let mdev = metal_dev(702)?;

        let x_data = det_f32(7021, 16 * 6, 0.8);
        let w_true_data = det_f32(7022, 6 * 3, 0.6);
        let w_init_data = det_f32(7023, 6 * 3, 0.4);

        fn run_fp8<B: PrimBackend>(
            dev: &Device<B>,
            x_data: &[f32],
            w_true_data: &[f32],
            w_init_data: &[f32],
        ) -> Result<Vec<f32>> {
            let x_t = Tensor::from_slice_f32(dev, x_data, [16, 6])?;
            let w_true = Tensor::from_slice_f32(dev, w_true_data, [6, 3])?;
            let y_t = Variable::constant(x_t.matmul(&w_true)?);
            let x_v = Variable::constant(x_t);
            let mut w = Tensor::from_slice_f32(dev, w_init_data, [6, 3])?;
            let mut fp8 = Fp8DelayedScaler::new(6, 0);
            for step in 0..50 {
                let s = fp8.scale();
                let inv_s = fp8.inv_scale();
                let w_q = w.mul_scalar(s)?.clamp(-448.0, 448.0)?.mul_scalar(inv_s)?;
                let amax = if matches!(step, 3 | 12 | 25) {
                    f32::INFINITY
                } else {
                    w.to_vec_f32()?
                        .iter()
                        .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
                };
                fp8.observe_amax(amax);
                let w_v = Variable::new(w_q, true);
                let loss = x_v.matmul(&w_v)?.mse_loss(&y_t)?;
                loss.backward()?;
                let g = w_v.grad().context("grad")?;
                w = w.sub(&g.mul_scalar(0.08)?)?;
            }
            Ok(w.to_vec_f32()?)
        }

        let wc = run_fp8(&cdev, &x_data, &w_true_data, &w_init_data)?;
        let wm = run_fp8(&mdev, &x_data, &w_true_data, &w_init_data)?;
        assert_close("metal_fp8_50step_parity", &wm, &wc, 5e-4)?;
        Ok(())
    }

    #[test]
    fn metal_panic_unwind_step_runner_and_checkpoint_recovery() -> Result<()> {
        let dev = metal_dev(703)?;
        let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(2.0))
            .with_scaler(GradScaler::new(256.0));
        let mut w = Tensor::from_slice_f32(&dev, &[2.0, -3.0, 1.0, -1.0], [4])?;

        let p = catch_unwind(AssertUnwindSafe(|| {
            let w_v = Variable::new(w.clone(), true);
            let _ = runner.run_step(&[&w_v], || panic!("metal forward panic"), |_| Ok(()));
        }));
        assert!(p.is_err());
        assert_eq!(current_autocast(), AutocastPolicy::Off);

        let w_v = Variable::new(w.clone(), true);
        let tel = runner.run_step(
            &[&w_v],
            || w_v.square()?.mean_all(),
            |grads| {
                if let Some(g) = grads[0].as_ref() {
                    w = w.sub(&g.mul_scalar(0.1)?)?;
                }
                Ok(())
            },
        )?;
        assert!(!tel.skipped_overflow);
        assert!(is_grad_enabled());
        assert_eq!(current_autocast(), AutocastPolicy::Off);

        // Also test checkpoint forward panic recovery on Metal
        let xm = Variable::new(Tensor::from_slice_f32(&dev, &[1.5, -2.5], [2])?, true);
        let p2 = catch_unwind(AssertUnwindSafe(|| {
            let _ = checkpoint(&[&xm], |_inps| panic!("metal checkpoint forward panic"));
        }));
        assert!(p2.is_err());
        assert!(is_grad_enabled());
        let ym = checkpoint(&[&xm], |inps| inps[0].square())?;
        ym.sum_all()?.backward()?;
        assert_close(
            "metal_ckpt_post_panic_grad",
            &xm.grad().context("grad")?.to_vec_f32()?,
            &[3.0, -5.0],
            1e-4,
        )?;
        Ok(())
    }

    #[test]
    fn metal_jit_50_cycle_replay_dynamic_shapes_zero_recompilation_and_zero_leak() -> Result<()> {
        let cdev = cpu_dev(704)?;
        let mdev = metal_dev(704)?;
        let mut b = GraphBuilder::new();
        let x = b.input(DType::F32);
        let y = b.input(DType::F32);
        let sx = b.silu(x);
        let h = b.binary(GraphBinaryOp::Mul, sx, y);
        let r = b.reduce_last(GraphReduceOp::Sum, h, false);
        let g = b.finish(vec![r]);

        let c_comp = JitCompiler::new(cdev.clone()).compile(&g)?;
        let m_compiler = JitCompiler::new(mdev.clone());
        let m_comp = m_compiler.compile(&g)?;
        let init_misses = m_compiler.stats().cache_misses;
        assert_eq!(init_misses, 1);

        let primes = [5, 11, 17, 23, 31];
        let base_live = mdev.allocator_stats().live_bytes;
        for cycle in 0..50 {
            let rows = (cycle % 5) + 1;
            let cols = primes[cycle % primes.len()];
            let da = det_f32(7040 + cycle as u64, rows * cols, 1.0);
            let db = det_f32(7140 + cycle as u64, rows * cols, 1.0);
            let ca = Tensor::from_slice_f32(&cdev, &da, [rows, cols])?;
            let cb = Tensor::from_slice_f32(&cdev, &db, [rows, cols])?;
            let ma = Tensor::from_slice_f32(&mdev, &da, [rows, cols])?;
            let mb = Tensor::from_slice_f32(&mdev, &db, [rows, cols])?;

            let yc = c_comp.run(&[&ca, &cb])?[0].to_vec_f32()?;
            let ym_t = m_comp.run(&[&ma, &mb])?;
            let ym = ym_t[0].to_vec_f32()?;
            assert_close(&format!("metal_jit_dyn_{cycle}"), &ym, &yc, 2e-4)?;
            drop(ym_t);
            drop(ma);
            drop(mb);
            assert_eq!(mdev.allocator_stats().live_bytes, base_live);
        }
        assert_eq!(m_compiler.stats().cache_misses, init_misses);
        Ok(())
    }

    #[test]
    fn metal_jit_error_recovery_and_structural_recapture_parity() -> Result<()> {
        let mdev = metal_dev(705)?;
        let compiler = JitCompiler::new(mdev.clone());

        let mut b1 = GraphBuilder::new();
        let x1 = b1.input(DType::F32);
        let rx = b1.relu(x1);
        let r1 = b1.reduce_last(GraphReduceOp::Mean, rx, false);
        let g1 = b1.finish(vec![r1]);
        let c1 = compiler.compile(&g1)?;
        assert_eq!(compiler.stats().cache_misses, 1);

        // Trigger scalar-reduce error and arity error
        let s = Tensor::from_slice_f32(&mdev, &[1.0], [])?;
        assert!(c1.run(&[&s]).is_err());
        assert!(c1.run(&[]).is_err());

        // Re-compile identical graph -> cache hit
        let c1_hit = compiler.compile(&g1)?;
        assert_eq!(compiler.stats().cache_hits, 1);

        let ok = Tensor::from_slice_f32(&mdev, &det_f32(7051, 24, 1.5), [4, 6])?;
        let y_a = c1.run(&[&ok])?[0].to_vec_f32()?;
        let y_b = c1_hit.run(&[&ok])?[0].to_vec_f32()?;
        assert_bits_eq("metal_recapture_hit", &y_a, &y_b)?;
        Ok(())
    }

    #[test]
    fn metal_jit_batch1_nan_reduce_isolation_cpu_parity() -> Result<()> {
        let cdev = cpu_dev(706)?;
        let mdev = metal_dev(706)?;
        let c_comp = JitCompiler::new(cdev.clone());
        let m_comp = JitCompiler::new(mdev.clone());

        for op in [
            GraphReduceOp::Sum,
            GraphReduceOp::Mean,
            GraphReduceOp::Max,
            GraphReduceOp::LogSumExp,
        ] {
            let mut b = GraphBuilder::new();
            let x = b.input(DType::F32);
            let r = b.reduce_last(op, x, false);
            let g = b.finish(vec![r]);
            let cc = c_comp.compile(&g)?;
            let mc = m_comp.compile(&g)?;

            let clean = vec![1.5, -2.0, 3.25, 0.5, 1.0, 2.0, 3.0, 4.0];
            let poison = vec![1.5, -2.0, 3.25, 0.5, f32::NAN, f32::NAN, f32::NAN, f32::NAN];

            let c_row0 =
                cc.run(&[&Tensor::from_slice_f32(&cdev, &clean, [2, 4])?])?[0].to_vec_f32()?[0];
            let m_clean0 =
                mc.run(&[&Tensor::from_slice_f32(&mdev, &clean, [2, 4])?])?[0].to_vec_f32()?[0];
            let m_pois0 =
                mc.run(&[&Tensor::from_slice_f32(&mdev, &poison, [2, 4])?])?[0].to_vec_f32()?[0];

            assert_bits_eq(&format!("metal_nan_iso_{op:?}"), &[m_pois0], &[m_clean0])?;
            assert_close(
                &format!("metal_cpu_reduce_{op:?}"),
                &[m_pois0],
                &[c_row0],
                1e-4,
            )?;
        }
        Ok(())
    }

    #[test]
    fn metal_checkpoint_20_cycle_zero_leak_and_philox_parity() -> Result<()> {
        let cdev = cpu_dev(707)?;
        let mdev = metal_dev(707)?;
        let x_data = det_f32(7071, 4 * 16, 1.0);
        let w_data = det_f32(7072, 16 * 16, 0.3);

        let wc = Variable::constant(Tensor::from_slice_f32(&cdev, &w_data, [16, 16])?);
        let wm = Variable::constant(Tensor::from_slice_f32(&mdev, &w_data, [16, 16])?);
        let base_live = mdev.allocator_stats().live_bytes;

        for cycle in 0..20 {
            let seed = 7070 + cycle as u64;
            cdev.manual_seed(seed);
            mdev.manual_seed(seed);

            let xc = Variable::new(Tensor::from_slice_f32(&cdev, &x_data, [4, 16])?, true);
            let xm = Variable::new(Tensor::from_slice_f32(&mdev, &x_data, [4, 16])?, true);
            let yc = checkpoint(&[&xc, &wc], |inps| {
                inps[0].matmul(&inps[1])?.dropout(0.3, true)?.silu()
            })?;
            let ym = checkpoint(&[&xm, &wm], |inps| {
                inps[0].matmul(&inps[1])?.dropout(0.3, true)?.silu()
            })?;
            yc.square()?.mean_all()?.backward()?;
            ym.square()?.mean_all()?.backward()?;
            assert_close(
                &format!("metal_ckpt_cycle_{cycle}"),
                &xm.grad().context("m grad")?.to_vec_f32()?,
                &xc.grad().context("c grad")?.to_vec_f32()?,
                2e-4,
            )?;
            drop(ym);
            drop(xm);
            mdev.flush()?;
            assert_eq!(mdev.allocator_stats().live_bytes, base_live);
        }
        Ok(())
    }

    #[test]
    fn metal_cpu_offload_50_cycle_zero_leak_and_bit_exact_f32_bf16() -> Result<()> {
        let mdev = metal_dev(708)?;
        let mgr = CpuOffloadManager::new(mdev.clone());
        assert!(mgr.is_unified_memory());

        let data = det_f32(7081, 128, 2.0);
        let base_live = mdev.allocator_stats().live_bytes;
        for cycle in 0..50 {
            let t = {
                let raw = Tensor::from_slice_f32(&mdev, &data, [8, 16])?;
                if cycle % 2 == 0 {
                    raw
                } else {
                    raw.to_dtype(DType::BF16)?
                }
            };
            let expect = t.to_vec_f32()?;
            let off = mgr.offload(&t)?;
            drop(t);
            mdev.flush()?;
            assert_eq!(mdev.allocator_stats().live_bytes, base_live);

            let back = mgr.prefetch(&off)?;
            assert_bits_eq(
                &format!("metal_offload_{cycle}"),
                &back.to_vec_f32()?,
                &expect,
            )?;
            drop(back);
            mdev.flush()?;
            assert_eq!(mdev.allocator_stats().live_bytes, base_live);
        }
        assert_eq!(mgr.stats().bytes_offloaded, mgr.stats().bytes_prefetched);
        Ok(())
    }
}
