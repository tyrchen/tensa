//! Domain D23 (Graph half, `clade:VP-50`): Deep, strictly orthogonal E2E tests for `tensa-graph`.
//!
//! Covers (strictly non-overlapping with `graph_jit_amp_e2e.rs`, `jit_fusion_parity.rs`, and
//! `memory_amp_tests.rs`):
//! - Exact mathematical equivalence of gradient accumulation (`micro_batch=1 x accum=4` vs
//!   `full_batch=4`) on CPU & Metal, including with `StepRunner` clipping and `checkpoint(...)`
//! - AMP / `GradScaler` / `Fp8DelayedScaler` fault injection (deliberate Inf & NaN injection ->
//!   step skipped, weights bit-exact unchanged, scale halved -> growth interval recovery ->
//!   convergence; partial NaN abort; min/max scale clamping; panic-unwind RAII restoration)
//! - Complex JIT graph topologies (multi-output shared-trunk graphs, double-diamond residual skips,
//!   shape-polymorphic cache hits vs structural misses, cross-graph subkernel cache reuse, 4D
//!   broadcast + scalar constant fusion, error recovery)
//! - `MemoryPlanner` peak-memory reduction ratio on 24-layer deep residual chains, UNet skip
//!   topologies, odd-byte alignment packing, and `RematBudgetPlanner` boundary conditions
//! - `CpuOffloadManager` multi-layer tight-budget streaming prefetch/compute/evict zero-leak
//!   lifecycle across CPU & Metal
//! - Checkpointing with chained multi-dropout `PhiloxState` reproducibility & RNG isolation
#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use anyhow::{Result, anyhow};
use tensa_autograd::{Variable, no_grad};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::{ARENA_ALIGN, DType, ResourceLifecycle};
use tensa_cpu::CpuContext;
use tensa_graph::{
    AutocastPolicy, CpuOffloadManager, Fp8DelayedScaler, GradScaler, GraphBinaryOp, GraphBuilder,
    GraphReduceOp, GraphUnaryOp, JitBackend, JitCompiler, LayerCost, MemoryPlanner,
    RematBudgetPlanner, StepRunner, autocast, build_fusion_plan, checkpoint, current_autocast,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn cpu_dev() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn metal_dev() -> Result<Device<tensa_metal::MetalContext>> {
    Ok(Device::new(Arc::new(tensa_metal::MetalContext::new()?))?)
}

fn det_vec(n: usize, freq: f32, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| bias + scale * ((i as f32 + 1.0) * freq).sin())
        .collect()
}

fn assert_bits_equal(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bit mismatch at idx {i} ({x} vs {y})"
        );
    }
}

fn assert_zero_leak<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    dev.reclaim_idle()?;
    let snap = dev.resource_snapshot();
    assert!(
        snap.is_fully_reclaimed(),
        "{label}: leaked device memory (live={}, cached={})",
        snap.live_bytes,
        snap.cached_bytes
    );
    Ok(())
}

// ================================================================================================
// Group A: Exact Mathematical Equivalence of Gradient Accumulation (4 tests)
// ================================================================================================

fn run_grad_accum_equivalence<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let w1_init = det_vec(12 * 8, 0.13, 0.35, 0.0);
    let b1_init = det_vec(12, 0.29, 0.1, 0.0);
    let w2_init = det_vec(4 * 12, 0.19, 0.35, 0.0);
    let x_all = det_vec(4 * 8, 0.23, 1.0, 0.1);
    let y_all = det_vec(4 * 4, 0.31, 0.8, -0.2);

    let lr = 0.05_f32;
    let steps = 5;

    // Path 1: full_batch = 4
    let mut w1_full = Tensor::from_slice_f32(dev, &w1_init, [12, 8])?;
    let mut b1_full = Tensor::from_slice_f32(dev, &b1_init, [12])?;
    let mut w2_full = Tensor::from_slice_f32(dev, &w2_init, [4, 12])?;
    let mut g1_step0_full = Vec::new();

    for step in 0..steps {
        let w1v = Variable::param(w1_full.clone());
        let b1v = Variable::param(b1_full.clone());
        let w2v = Variable::param(w2_full.clone());
        let xv = Variable::constant(Tensor::from_slice_f32(dev, &x_all, [4, 8])?);
        let yv = Variable::constant(Tensor::from_slice_f32(dev, &y_all, [4, 4])?);
        let pred = xv.linear(&w1v, Some(&b1v))?.silu()?.linear(&w2v, None)?;
        let loss = pred.mse_loss(&yv)?;
        loss.backward()?;

        let g1 = w1v.grad().ok_or_else(|| anyhow!("missing g1 full"))?;
        let gb1 = b1v.grad().ok_or_else(|| anyhow!("missing gb1 full"))?;
        let g2 = w2v.grad().ok_or_else(|| anyhow!("missing g2 full"))?;
        if step == 0 {
            g1_step0_full = g1.to_vec_f32()?;
        }
        w1_full = w1_full.sub(&g1.mul_scalar(lr)?)?;
        b1_full = b1_full.sub(&gb1.mul_scalar(lr)?)?;
        w2_full = w2_full.sub(&g2.mul_scalar(lr)?)?;
    }

    // Path 2: micro_batch = 1 x accum = 4 (scale each micro-loss by 1/4 before backward)
    let mut w1_acc = Tensor::from_slice_f32(dev, &w1_init, [12, 8])?;
    let mut b1_acc = Tensor::from_slice_f32(dev, &b1_init, [12])?;
    let mut w2_acc = Tensor::from_slice_f32(dev, &w2_init, [4, 12])?;
    let mut g1_step0_acc = Vec::new();

    for step in 0..steps {
        let w1v = Variable::param(w1_acc.clone());
        let b1v = Variable::param(b1_acc.clone());
        let w2v = Variable::param(w2_acc.clone());
        for mb in 0..4 {
            let xm = Variable::constant(Tensor::from_slice_f32(
                dev,
                &x_all[mb * 8..(mb + 1) * 8],
                [1, 8],
            )?);
            let ym = Variable::constant(Tensor::from_slice_f32(
                dev,
                &y_all[mb * 4..(mb + 1) * 4],
                [1, 4],
            )?);
            let pred = xm.linear(&w1v, Some(&b1v))?.silu()?.linear(&w2v, None)?;
            let micro_loss = pred.mse_loss(&ym)?.mul_scalar(0.25)?;
            micro_loss.backward()?;
        }
        let g1 = w1v.grad().ok_or_else(|| anyhow!("missing g1 acc"))?;
        let gb1 = b1v.grad().ok_or_else(|| anyhow!("missing gb1 acc"))?;
        let g2 = w2v.grad().ok_or_else(|| anyhow!("missing g2 acc"))?;
        if step == 0 {
            g1_step0_acc = g1.to_vec_f32()?;
        }
        w1_acc = w1_acc.sub(&g1.mul_scalar(lr)?)?;
        b1_acc = b1_acc.sub(&gb1.mul_scalar(lr)?)?;
        w2_acc = w2_acc.sub(&g2.mul_scalar(lr)?)?;
    }

    assert_parity(
        &format!("{label}:step0_grad_w1"),
        &g1_step0_acc,
        &g1_step0_full,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:final_w1"),
        &w1_acc.to_vec_f32()?,
        &w1_full.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:final_b1"),
        &b1_acc.to_vec_f32()?,
        &b1_full.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:final_w2"),
        &w2_acc.to_vec_f32()?,
        &w2_full.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_grad_accum_exact_equivalence_micro1x4_vs_full4_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_grad_accum_equivalence(&dev, "grad_accum_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_grad_accum_exact_equivalence_micro1x4_vs_full4_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_grad_accum_equivalence(&dev, "grad_accum_metal")
}

#[test]
fn test_grad_accum_with_step_runner_and_grad_clip_parity_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    let w_init = det_vec(4 * 6, 0.17, 1.5, 0.2);
    let x_all = det_vec(4 * 6, 0.23, 2.0, 0.0);
    let y_all = det_vec(4 * 4, 0.29, 1.5, -0.5);
    let max_norm = 0.4_f32;
    let lr = 0.1_f32;

    // StepRunner full_batch = 4 with clipping
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(max_norm));
    let mut w_sr = Tensor::from_slice_f32(&dev, &w_init, [4, 6])?;
    let w_var_sr = Variable::param(w_sr.clone());
    let tel = runner.run_step(
        &[&w_var_sr],
        || {
            let x = Variable::constant(Tensor::from_slice_f32(&dev, &x_all, [4, 6])?);
            let y = Variable::constant(Tensor::from_slice_f32(&dev, &y_all, [4, 4])?);
            x.linear(&w_var_sr, None)?.mse_loss(&y)
        },
        |grads| {
            if let Some(ref g) = grads[0] {
                w_sr = w_sr.sub(&g.mul_scalar(lr)?)?;
            }
            Ok(())
        },
    )?;
    assert!(
        tel.grad_norm > max_norm,
        "ensure clipping actually activated"
    );

    // Manual micro_batch = 1 x accum = 4 + identical clip formula
    let mut w_acc = Tensor::from_slice_f32(&dev, &w_init, [4, 6])?;
    let w_var_acc = Variable::param(w_acc.clone());
    for mb in 0..4 {
        let xm = Variable::constant(Tensor::from_slice_f32(
            &dev,
            &x_all[mb * 6..(mb + 1) * 6],
            [1, 6],
        )?);
        let ym = Variable::constant(Tensor::from_slice_f32(
            &dev,
            &y_all[mb * 4..(mb + 1) * 4],
            [1, 4],
        )?);
        xm.linear(&w_var_acc, None)?
            .mse_loss(&ym)?
            .mul_scalar(0.25)?
            .backward()?;
    }
    let g_acc = w_var_acc.grad().ok_or_else(|| anyhow!("missing g_acc"))?;
    let acc_norm = f64::from(g_acc.square()?.sum_all()?.item_f32()?).sqrt() as f32;
    assert!((acc_norm - tel.grad_norm).abs() < 1e-4);
    let clipped = g_acc.mul_scalar(max_norm / (acc_norm + 1e-6))?;
    w_acc = w_acc.sub(&clipped.mul_scalar(lr)?)?;

    assert_parity(
        "step_runner_vs_accum_clipped_w",
        &w_acc.to_vec_f32()?,
        &w_sr.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_grad_accum_with_checkpointed_segments_parity_cpu_and_metal() -> Result<()> {
    fn check<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
        let w_h = det_vec(8 * 8, 0.19, 0.3, 0.0);
        let x_h = det_vec(4 * 8, 0.27, 0.9, 0.0);
        let y_h = det_vec(4 * 8, 0.33, 0.7, 0.1);

        // Full batch uncheckpointed
        let wf = Variable::param(Tensor::from_slice_f32(dev, &w_h, [8, 8])?);
        let xf = Variable::constant(Tensor::from_slice_f32(dev, &x_h, [4, 8])?);
        let yf = Variable::constant(Tensor::from_slice_f32(dev, &y_h, [4, 8])?);
        xf.linear(&wf, None)?
            .gelu()?
            .linear(&wf, None)?
            .mse_loss(&yf)?
            .backward()?;
        let gf = wf.grad().ok_or_else(|| anyhow!("gf"))?.to_vec_f32()?;

        // micro_batch=1 x accum=4 inside checkpoint(...)
        let wa = Variable::param(Tensor::from_slice_f32(dev, &w_h, [8, 8])?);
        for mb in 0..4 {
            let xm = Variable::constant(Tensor::from_slice_f32(
                dev,
                &x_h[mb * 8..(mb + 1) * 8],
                [1, 8],
            )?);
            let ym = Variable::constant(Tensor::from_slice_f32(
                dev,
                &y_h[mb * 8..(mb + 1) * 8],
                [1, 8],
            )?);
            let out = checkpoint(&[&xm, &wa], |ins| {
                ins[0].linear(&ins[1], None)?.gelu()?.linear(&ins[1], None)
            })?;
            out.mse_loss(&ym)?.mul_scalar(0.25)?.backward()?;
        }
        let ga = wa.grad().ok_or_else(|| anyhow!("ga"))?.to_vec_f32()?;
        assert_parity(label, &ga, &gf, ParityTolerance::FP32_STRICT)?;
        Ok(())
    }
    check(&cpu_dev()?, "ckpt_accum_cpu")?;
    #[cfg(target_os = "macos")]
    check(&metal_dev()?, "ckpt_accum_metal")?;
    Ok(())
}

// ================================================================================================
// Group B: AMP / GradScaler / Fp8DelayedScaler Fault Injection & Recovery (6 tests)
// ================================================================================================

fn run_step_runner_fault_injection<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(2.0))
        .with_scaler(GradScaler::new(1024.0).with_growth_interval(2));
    let mut w = Tensor::from_slice_f32(dev, &[2.5, -3.0, 1.5, -2.0], [2, 2])?;
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.5, -0.5, 0.25, 0.75],
        [2, 2],
    )?);

    let step_fn = |w_ref: &mut Tensor<B>, grads: &[Option<Tensor<B>>]| -> tensa_graph::Result<()> {
        if let Some(ref g) = grads[0] {
            *w_ref = w_ref.sub(&g.mul_scalar(0.4)?)?;
        }
        Ok(())
    };

    // Step 0: clean step -> weights change, scale stays 1024.0
    let w0_bits = w.to_vec_f32()?;
    let wv0 = Variable::param(w.clone());
    let tel0 = runner.run_step(&[&wv0], || wv0.mse_loss(&target), |g| step_fn(&mut w, g))?;
    assert!(!tel0.skipped_overflow);
    assert_eq!(tel0.loss_scale, 1024.0);
    let w1_bits = w.to_vec_f32()?;
    assert_ne!(w0_bits, w1_bits, "{label}: clean step must update weights");

    // Step 1: deliberate +Inf gradient injection -> skipped, weights BIT-EXACT unchanged, scale
    // halved -> 512
    let wv1 = Variable::param(w.clone());
    let tel1 = runner.run_step(
        &[&wv1],
        || wv1.mse_loss(&target)?.mul_scalar(f32::INFINITY),
        |g| step_fn(&mut w, g),
    )?;
    assert!(tel1.skipped_overflow, "{label}: Inf must trigger skip");
    assert_eq!(tel1.loss_scale, 512.0);
    assert_eq!(runner.scaler().skipped_steps(), 1);
    assert_bits_equal(&format!("{label}:after_inf"), &w.to_vec_f32()?, &w1_bits);

    // Step 2: deliberate NaN gradient injection -> skipped, weights BIT-EXACT unchanged, scale
    // halved -> 256
    let wv2 = Variable::param(w.clone());
    let tel2 = runner.run_step(
        &[&wv2],
        || wv2.mse_loss(&target)?.mul_scalar(f32::NAN),
        |g| step_fn(&mut w, g),
    )?;
    assert!(tel2.skipped_overflow, "{label}: NaN must trigger skip");
    assert_eq!(tel2.loss_scale, 256.0);
    assert_eq!(runner.scaler().skipped_steps(), 2);
    assert_bits_equal(&format!("{label}:after_nan"), &w.to_vec_f32()?, &w1_bits);

    // Steps 3-4: 2 clean steps -> growth_interval(2) doubles scale 256 -> 512
    for i in 0..2 {
        let wv = Variable::param(w.clone());
        let tel = runner.run_step(&[&wv], || wv.mse_loss(&target), |g| step_fn(&mut w, g))?;
        assert!(!tel.skipped_overflow);
        if i == 1 {
            assert_eq!(
                tel.loss_scale, 512.0,
                "{label}: scale must recover to 512 after 2 clean steps"
            );
        }
    }

    // Steps 5-10: 6 more clean steps -> scale grows past 1024 and loss converges sharply
    let mut last_loss = 0.0_f32;
    for _ in 0..6 {
        let wv = Variable::param(w.clone());
        let tel = runner.run_step(&[&wv], || wv.mse_loss(&target), |g| step_fn(&mut w, g))?;
        assert!(!tel.skipped_overflow);
        last_loss = tel.loss;
    }
    assert!(runner.scaler().scale() >= 1024.0);
    assert!(
        last_loss < tel0.loss * 0.25,
        "{label}: training must converge after fault recovery ({} -> {last_loss})",
        tel0.loss
    );
    Ok(())
}

#[test]
fn test_step_runner_fault_inject_inf_and_nan_weights_bit_exact_unchanged_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_step_runner_fault_injection(&dev, "fault_inject_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_step_runner_fault_inject_inf_and_nan_recovery_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_step_runner_fault_injection(&dev, "fault_inject_metal")
}

#[test]
fn test_grad_scaler_repeated_backoff_clamps_at_min_scale_and_growth_clamps_at_max() -> Result<()> {
    let dev = cpu_dev()?;
    let mut s = GradScaler::new(16.0).with_growth_interval(1);
    for _ in 0..30 {
        s.update(true);
    }
    assert_eq!(s.scale(), 1.0, "scale must clamp at min_scale=1.0");
    assert_eq!(s.skipped_steps(), 30);

    for _ in 0..40 {
        s.update(false);
    }
    assert_eq!(
        s.scale(),
        16_777_216.0,
        "scale must clamp at max_scale=16777216.0"
    );

    // Disabled scaler is pure pass-through even if input gradient contains Inf
    let mut off = GradScaler::disabled();
    assert_eq!(off.scale(), 1.0);
    let mut grads = vec![Some(Tensor::from_slice_f32(&dev, &[f32::INFINITY], [1])?)];
    assert!(off.unscale_and_check(&mut grads)?);
    off.update(true);
    assert_eq!(off.skipped_steps(), 0);
    Ok(())
}

#[test]
fn test_grad_scaler_partial_nan_in_later_param_aborts_entire_step() -> Result<()> {
    let dev = cpu_dev()?;
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, None)
        .with_scaler(GradScaler::new(128.0));

    let p0 = Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2])?;
    let p1 = Tensor::from_slice_f32(&dev, &[3.0, 4.0], [2])?;
    let p2 = Tensor::from_slice_f32(&dev, &[5.0, 6.0], [2])?;
    let snap0 = p0.to_vec_f32()?;
    let snap1 = p1.to_vec_f32()?;
    let snap2 = p2.to_vec_f32()?;

    let v0 = Variable::param(p0.clone());
    let v1 = Variable::param(p1.clone());
    let v2 = Variable::param(p2.clone());
    let nan_mask = Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, f32::NAN], [2])?);

    let mut optim_called = false;
    let tel = runner.run_step(
        &[&v0, &v1, &v2],
        || {
            // p0 and p1 have clean grads, ONLY p2 has a NaN grad element
            let l0 = v0.square()?.sum_all()?;
            let l1 = v1.square()?.sum_all()?;
            let l2 = v2.mul(&nan_mask)?.sum_all()?;
            l0.add(&l1)?.add(&l2)
        },
        |_grads| {
            optim_called = true;
            Ok(())
        },
    )?;
    assert!(tel.skipped_overflow);
    assert!(
        !optim_called,
        "optimizer closure must NOT run when any param has NaN grad"
    );
    assert_bits_equal("p0_unchanged", &p0.to_vec_f32()?, &snap0);
    assert_bits_equal("p1_unchanged", &p1.to_vec_f32()?, &snap1);
    assert_bits_equal("p2_unchanged", &p2.to_vec_f32()?, &snap2);
    Ok(())
}

#[test]
fn test_fp8_delayed_scaler_spike_eviction_and_margin_scaling_quant_roundtrip() {
    let mut scaler = Fp8DelayedScaler::new(4, 1); // margin=1 => factor 2
    scaler.observe_amax(2.0);
    // scale = 448 / (2 * 2) = 112
    assert!((scaler.scale() - 112.0).abs() < 1e-4);

    // Inject outlier spike amax = 100.0 => scale immediately drops to 448 / (100 * 2) = 2.24
    scaler.observe_amax(100.0);
    assert!((scaler.scale() - 2.24).abs() < 1e-4);

    // Non-finite and <=0 observations must be ignored without corrupting window
    scaler.observe_amax(f32::NAN);
    scaler.observe_amax(f32::INFINITY);
    scaler.observe_amax(0.0);
    scaler.observe_amax(-5.0);
    assert!((scaler.scale() - 2.24).abs() < 1e-4);

    // Feed 3 normal values: spike still inside window of len 4
    for _ in 0..3 {
        scaler.observe_amax(2.0);
    }
    assert!((scaler.scale() - 2.24).abs() < 1e-4);

    // 4th normal value evicts spike from sliding window -> scale recovers to 112.0!
    scaler.observe_amax(2.0);
    assert!((scaler.scale() - 112.0).abs() < 1e-4);

    // Verify scale * inv_scale == 1 and clamped quantize-dequantize preserves in-range values
    assert!((scaler.scale() * scaler.inv_scale() - 1.0).abs() < 1e-6);
    let vals = [-1.75_f32, -0.5, 0.25, 1.5, 1.99];
    for &x in &vals {
        let q = (x * scaler.scale()).clamp(-448.0, 448.0);
        let deq = q * scaler.inv_scale();
        assert!((deq - x).abs() < 1e-5);
    }
}

#[test]
fn test_autocast_guard_drop_restores_policy_on_panic_unwind() {
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    let res = std::panic::catch_unwind(|| {
        autocast(AutocastPolicy::Fp8E4M3, || {
            assert_eq!(current_autocast(), AutocastPolicy::Fp8E4M3);
            std::panic::panic_any("intentional unwind test");
        });
    });
    assert!(res.is_err());
    assert_eq!(
        current_autocast(),
        AutocastPolicy::Off,
        "RAII AutocastGuard must restore prior policy even across panic unwind"
    );
}

// ================================================================================================
// Group C: Complex JIT Graph Topologies, Cache Behavior, & Polymorphic Execution (8 tests)
// ================================================================================================

fn run_multi_output_shared_trunk<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let w_trunk = gb.input(DType::F32);
    let w_cls = gb.input(DType::F32);

    // Shared trunk: Matmul -> Gelu
    let trunk_mm = gb.matmul(x, w_trunk, false, true);
    let trunk = gb.gelu(trunk_mm);

    // Output 0: classification probabilities via Matmul -> SoftmaxLast
    let logits = gb.matmul(trunk, w_cls, false, true);
    let probs = gb.softmax_last(logits, false);

    // Output 1: regression vector via fused elementwise chain
    let trunk_tanh = gb.tanh(trunk);
    let reg = gb.affine(trunk_tanh, 2.0, -0.5);

    // Output 2: row-wise L2 energy via fused Square + Sum reduction
    let trunk_sq = gb.square(trunk);
    let energy = gb.reduce_last(GraphReduceOp::Sum, trunk_sq, false);

    let compiled = compiler.compile(&gb.finish(vec![probs, reg, energy]))?;

    for &bs in &[3_usize, 11] {
        let xt = Tensor::from_slice_f32(dev, &det_vec(bs * 8, 0.13, 0.9, 0.0), [bs, 8])?;
        let wt = Tensor::from_slice_f32(dev, &det_vec(16 * 8, 0.17, 0.4, 0.0), [16, 8])?;
        let wc = Tensor::from_slice_f32(dev, &det_vec(5 * 16, 0.23, 0.4, 0.0), [5, 16])?;

        let outs = compiled.run(&[&xt, &wt, &wc])?;
        assert_eq!(outs.len(), 3);

        // Eager references
        let e_trunk = xt.matmul_transposed(&wt, false, true)?.gelu()?;
        let e_probs = e_trunk.matmul_transposed(&wc, false, true)?.softmax(-1)?;
        let e_reg = e_trunk.tanh()?.affine(2.0, -0.5)?;
        let e_energy = e_trunk.square()?.sum_dim(-1, false)?;

        assert_parity(
            &format!("{label}:probs_b{bs}"),
            &outs[0].to_vec_f32()?,
            &e_probs.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            &format!("{label}:reg_b{bs}"),
            &outs[1].to_vec_f32()?,
            &e_reg.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            &format!("{label}:energy_b{bs}"),
            &outs[2].to_vec_f32()?,
            &e_energy.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn test_jit_multi_output_shared_trunk_and_diverging_heads_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_multi_output_shared_trunk(&dev, "multi_out_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_jit_multi_output_shared_trunk_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_multi_output_shared_trunk(&dev, "multi_out_metal")
}

fn run_diamond_residual_graph<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let compiler = JitCompiler::new(dev.clone());
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let gate = gb.input(DType::F32);
    let w = gb.input(DType::F32);

    // Diamond 1: split x -> branch_a & branch_b -> merge + residual x
    let xa = gb.affine(x, 1.2, 0.1);
    let ba = gb.silu(xa);
    let xb = gb.affine(x, -0.8, 0.2);
    let bb = gb.tanh(xb);
    let ba_bb = gb.add(ba, bb);
    let m1 = gb.add(ba_bb, x);

    // Diamond 2: gated matmul + residual skip from m1
    let proj = gb.matmul(m1, w, false, true);
    let gated = gb.where_cond(gate, proj, m1);
    let gated_relu = gb.relu(gated);
    let out = gb.add(gated_relu, m1);

    let compiled = compiler.compile(&gb.finish(vec![out]))?;
    let xv = det_vec(6 * 10, 0.19, 1.0, 0.0);
    let gv: Vec<f32> = (0..6 * 10)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    let wv = det_vec(10 * 10, 0.23, 0.3, 0.0);

    let xt = Tensor::from_slice_f32(dev, &xv, [6, 10])?;
    let gt = Tensor::from_slice_f32(dev, &gv, [6, 10])?;
    let wt = Tensor::from_slice_f32(dev, &wv, [10, 10])?;

    let jit_y = compiled.run(&[&xt, &gt, &wt])?.remove(0);

    let e_ba = xt.affine(1.2, 0.1)?.silu()?;
    let e_bb = xt.affine(-0.8, 0.2)?.tanh()?;
    let e_m1 = e_ba.add(&e_bb)?.add(&xt)?;
    let e_proj = e_m1.matmul_transposed(&wt, false, true)?;
    let e_gated = e_proj.where_cond(&gt, &e_m1)?;
    let e_out = e_gated.relu()?.add(&e_m1)?;

    assert_parity(
        label,
        &jit_y.to_vec_f32()?,
        &e_out.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_jit_diamond_residual_skip_with_multi_consumer_materialization_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_diamond_residual_graph(&dev, "diamond_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_jit_diamond_residual_skip_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_diamond_residual_graph(&dev, "diamond_metal")
}

#[test]
fn test_jit_shape_polymorphic_cache_hit_vs_structural_miss_accounting() -> Result<()> {
    let dev = cpu_dev()?;
    let compiler = JitCompiler::new(dev.clone());
    let compiler_clone = compiler.clone();

    let build = |scale: f32| {
        let mut gb = GraphBuilder::new();
        let x = gb.input(DType::F32);
        let xa = gb.affine(x, scale, -0.1);
        let y = gb.silu(xa);
        gb.finish(vec![y])
    };

    // First compile: 1 miss, 0 hits
    let c1 = compiler.compile(&build(1.5))?;
    assert_eq!(compiler.stats().cache_misses, 1);
    assert_eq!(compiler.stats().cache_hits, 0);

    // Run across 5 completely different ranks & shapes: ZERO recompilations!
    for shape in [
        vec![1, 7],
        vec![3, 64],
        vec![8, 129],
        vec![2, 5, 33],
        vec![2, 3, 2, 17],
    ] {
        let n: usize = shape.iter().product();
        let xt = Tensor::from_slice_f32(&dev, &det_vec(n, 0.11, 1.0, 0.0), shape)?;
        let out = c1.run(&[&xt])?.remove(0);
        assert_eq!(out.dims(), xt.dims());
    }
    assert_eq!(compiler.stats().cache_misses, 1);

    // Recompile structurally identical graph via cloned compiler handle -> cache hit!
    let _c1_dup = compiler_clone.compile(&build(1.5))?;
    assert_eq!(compiler.stats().cache_hits, 1);
    assert_eq!(compiler.stats().cache_misses, 1);

    // Compile graph with changed affine constant -> structural cache miss!
    let _c2 = compiler.compile(&build(1.6))?;
    assert_eq!(compiler.stats().cache_misses, 2);
    assert_eq!(compiler.stats().cache_hits, 1);
    Ok(())
}

#[test]
fn test_jit_cross_graph_subkernel_cache_reuse_across_distinct_topologies() -> Result<()> {
    let dev = cpu_dev()?;
    let compiler = JitCompiler::new(dev);

    // Graph 1: [x -> silu -> affine(2, 1)] -> SoftmaxLast
    let mut g1 = GraphBuilder::new();
    let x1 = g1.input(DType::F32);
    let s1 = g1.silu(x1);
    let h1 = g1.affine(s1, 2.0, 1.0);
    let sm1 = g1.softmax_last(h1, false);
    let _c1 = compiler.compile(&g1.finish(vec![sm1]))?;
    assert_eq!(compiler.stats().cache_misses, 1);
    assert_eq!(compiler.stats().cache_hits, 0);

    // Graph 2: DIFFERENT topology ([x -> silu -> affine(2, 1)] -> Matmul(w)),
    // but its prologue fused elementwise stage has the EXACT same canonical cache_key!
    let mut g2 = GraphBuilder::new();
    let x2 = g2.input(DType::F32);
    let w2 = g2.input(DType::F32);
    let s2 = g2.silu(x2);
    let h2 = g2.affine(s2, 2.0, 1.0);
    let mm2 = g2.matmul(h2, w2, false, true);
    let _c2 = compiler.compile(&g2.finish(vec![mm2]))?;
    assert_eq!(
        compiler.stats().cache_misses,
        1,
        "shared prologue must NOT recompile"
    );
    assert_eq!(
        compiler.stats().cache_hits,
        1,
        "shared prologue must hit cache"
    );
    Ok(())
}

#[test]
fn test_jit_broadcast_4d_and_scalar_constant_fusion_parity_cpu_and_metal() -> Result<()> {
    fn check<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
        let compiler = JitCompiler::new(dev.clone());
        let mut gb = GraphBuilder::new();
        let a = gb.input(DType::F32); // [2, 4, 8]
        let b = gb.input(DType::F32); // [1, 4, 1]
        let c = gb.input(DType::F32); // [1, 1, 8]
        let k = gb.constant(0.25);
        let s1 = gb.binary(GraphBinaryOp::Mul, a, b);
        let s2 = gb.binary(GraphBinaryOp::Add, s1, c);
        let s3 = gb.binary(GraphBinaryOp::Max, s2, k);
        let out = gb.unary(
            GraphUnaryOp::Clamp {
                min: -2.0,
                max: 2.0,
            },
            s3,
        );
        let compiled = compiler.compile(&gb.finish(vec![out]))?;
        assert_eq!(compiled.plan().stages.len(), 1);

        let ta = Tensor::from_slice_f32(dev, &det_vec(2 * 4 * 8, 0.13, 1.5, 0.0), [2, 4, 8])?;
        let tb = Tensor::from_slice_f32(dev, &[0.5, -1.2, 2.0, 0.8], [1, 4, 1])?;
        let tc = Tensor::from_slice_f32(dev, &det_vec(8, 0.37, 0.5, 0.1), [1, 1, 8])?;

        let jy = compiled.run(&[&ta, &tb, &tc])?.remove(0);
        let k_t = Tensor::from_slice_f32(dev, &[0.25], [1, 1, 1])?.broadcast_to(&[2, 4, 8])?;
        let ey = ta.mul(&tb)?.add(&tc)?.maximum(&k_t)?.clamp(-2.0, 2.0)?;
        assert_parity(
            label,
            &jy.to_vec_f32()?,
            &ey.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
        Ok(())
    }
    check(&cpu_dev()?, "bcast_const_cpu")?;
    #[cfg(target_os = "macos")]
    check(&metal_dev()?, "bcast_const_metal")?;
    Ok(())
}

#[test]
fn test_jit_error_recovery_preserves_compiler_cache_and_device_health() -> Result<()> {
    let dev = cpu_dev()?;
    let compiler = JitCompiler::new(dev.clone());
    let mut gb = GraphBuilder::new();
    let a = gb.input(DType::F32);
    let b = gb.input(DType::F32);
    let ab = gb.add(a, b);
    let out = gb.reduce_last(GraphReduceOp::Mean, ab, false);
    let compiled = compiler.compile(&gb.finish(vec![out]))?;

    let t1 = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0], [2, 2])?;
    let t_bad = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0], [3])?;
    let t_scalar = Tensor::from_slice_f32(&dev, &[5.0], [])?;

    // Wrong arity, incompatible broadcast, and rank-0 reduce all return Err cleanly
    assert!(compiled.run(&[&t1]).is_err());
    assert!(compiled.run(&[&t1, &t_bad]).is_err());
    assert!(compiled.run(&[&t_scalar, &t_scalar]).is_err());

    // Valid execution immediately afterward succeeds cleanly
    let ok_out = compiled.run(&[&t1, &t1])?.remove(0).to_vec_f32()?;
    assert_parity(
        "jit_recover",
        &ok_out,
        &[3.0, 7.0],
        ParityTolerance::FP32_STRICT,
    )?;
    drop(t1);
    drop(t_bad);
    drop(t_scalar);
    drop(compiled);
    drop(compiler);
    assert_zero_leak(&dev, "jit_error_recovery")
}

// ================================================================================================
// Group D: MemoryPlanner & RematBudgetPlanner (4 tests)
// ================================================================================================

#[test]
fn test_memory_planner_deep_24_layer_residual_chain_peak_reduction_ratio() {
    let mut gb = GraphBuilder::new();
    let mut cur = gb.input(DType::F32);
    let mut sizes = HashMap::new();
    let act_bytes = 128 * 1024;

    for _ in 0..24 {
        let w = gb.input(DType::F32);
        let mm = gb.matmul(cur, w, false, true);
        sizes.insert(mm, act_bytes);
        let mm_act = gb.silu(mm);
        let res = gb.add(mm_act, cur);
        sizes.insert(res, act_bytes);
        cur = res;
    }
    let graph = gb.finish(vec![cur]);
    let fplan = build_fusion_plan(&graph);
    let mplan = MemoryPlanner::plan(&fplan, &sizes);

    assert!(mplan.verify_no_overlap());
    for slot in mplan.slots.values() {
        assert_eq!(slot.offset_bytes % ARENA_ALIGN, 0);
        assert_eq!(slot.size_bytes % ARENA_ALIGN, 0);
    }
    assert!(
        mplan.compression_ratio() >= 8.0,
        "24-layer residual chain should achieve >= 8x arena reuse, got {:.2}x (arena={} vs \
         naive={})",
        mplan.compression_ratio(),
        mplan.arena_bytes,
        mplan.naive_bytes
    );
}

#[test]
fn test_memory_planner_unet_encoder_decoder_skip_connections_non_overlap() {
    let mut gb = GraphBuilder::new();
    let mut cur = gb.input(DType::F32);
    let mut sizes = HashMap::new();
    let level_sizes = [256 * 1024, 128 * 1024, 64 * 1024, 32 * 1024];

    // 4 encoder levels saved as skip tensors
    let mut skips = Vec::new();
    for &sz in &level_sizes {
        let w = gb.input(DType::F32);
        let enc = gb.matmul(cur, w, false, true);
        sizes.insert(enc, sz);
        skips.push(enc);
        cur = enc;
    }
    // Bottleneck
    let wb = gb.input(DType::F32);
    let bot = gb.matmul(cur, wb, false, true);
    sizes.insert(bot, 16 * 1024);
    cur = bot;

    // 4 decoder levels consuming matching encoder skips in reverse order
    for (lvl, &skip) in skips.iter().enumerate().rev() {
        let wd = gb.input(DType::F32);
        let up = gb.matmul(cur, wd, false, true);
        sizes.insert(up, level_sizes[lvl]);
        let merged = gb.add(up, skip);
        sizes.insert(merged, level_sizes[lvl]);
        cur = merged;
    }

    let plan = build_fusion_plan(&gb.finish(vec![cur]));
    let mplan = MemoryPlanner::plan(&plan, &sizes);
    assert!(mplan.verify_no_overlap());
    assert!(
        mplan.arena_bytes < mplan.naive_bytes,
        "UNet arena ({}) must be strictly smaller than naive ({})",
        mplan.arena_bytes,
        mplan.naive_bytes
    );
    // All encoder skip intervals must stay live until their respective decoder merge stage
    for &skip in &skips {
        let slot = mplan.slots[&skip];
        assert!(slot.last_use_stage > slot.def_stage + 1);
    }
}

#[test]
fn test_memory_planner_heterogeneous_sizes_largest_first_packing_alignment() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(DType::F32);
    let mut sizes = HashMap::new();
    let odd_sizes = [17_usize, 257, 4099, 65537, 13, 1025];
    let mut cur = x;
    for &sz in &odd_sizes {
        let w = gb.input(DType::F32);
        let mm = gb.matmul(cur, w, false, true);
        sizes.insert(mm, sz);
        cur = mm;
    }
    let plan = build_fusion_plan(&gb.finish(vec![cur]));
    let mplan = MemoryPlanner::plan(&plan, &sizes);
    assert!(mplan.verify_no_overlap());
    for (&nid, &raw) in &sizes {
        let slot = mplan.slots[&nid];
        assert_eq!(slot.offset_bytes % ARENA_ALIGN, 0);
        assert_eq!(slot.size_bytes % ARENA_ALIGN, 0);
        assert!(slot.size_bytes >= raw);
    }
}

#[test]
fn test_remat_budget_planner_zero_budget_tight_budget_and_exact_fit() {
    let layers = vec![
        LayerCost {
            layer_id: 0,
            activation_bytes: 0,
            recompute_cost: 10.0,
        },
        LayerCost {
            layer_id: 1,
            activation_bytes: 1000,
            recompute_cost: 400.0,
        }, // 0.40/B
        LayerCost {
            layer_id: 2,
            activation_bytes: 1000,
            recompute_cost: 100.0,
        }, // 0.10/B
        LayerCost {
            layer_id: 3,
            activation_bytes: 500,
            recompute_cost: 100.0,
        }, // 0.20/B
    ];

    // Exact fit: no checkpointing needed
    let exact = RematBudgetPlanner::plan(&layers, 2500);
    assert!(exact.checkpointed_layers.is_empty());
    assert_eq!(exact.projected_bytes, 2500);
    assert_eq!(exact.total_recompute_cost, 0.0);

    // Budget = 1000 => picks layer 2 (0.10/B, saves 1000) + layer 3 (0.20/B, saves 500) -> 1000
    // left
    let tight = RematBudgetPlanner::plan(&layers, 1000);
    assert_eq!(tight.checkpointed_layers, vec![2, 3]);
    assert_eq!(tight.projected_bytes, 1000);
    assert!((tight.total_recompute_cost - 200.0).abs() < 1e-6);

    // Budget = 0 => checkpoints all non-zero layers, skipping 0-byte layer 0
    let zero = RematBudgetPlanner::plan(&layers, 0);
    assert_eq!(zero.checkpointed_layers, vec![1, 2, 3]);
    assert_eq!(zero.projected_bytes, 0);
}

// ================================================================================================
// Group E: CpuOffloadManager Multi-Layer Streaming Prefetch/Evict Lifecycle (3 tests)
// ================================================================================================

fn run_multilayer_offload_lifecycle<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let n_layers = 8;
    let dim = 64;
    let x_host = det_vec(4 * dim, 0.13, 0.5, 0.0);
    let layer_weights: Vec<Vec<f32>> = (0..n_layers)
        .map(|l| det_vec(dim * dim, 0.07 + 0.01 * (l as f32), 0.12, 0.0))
        .collect();

    // Reference output computed eagerly
    let ref_out: Vec<f32>;
    {
        let mut h = Tensor::from_slice_f32(dev, &x_host, [4, dim])?;
        for lw in &layer_weights {
            let w = Tensor::from_slice_f32(dev, lw, [dim, dim])?;
            h = h.matmul_transposed(&w, false, true)?.silu()?;
        }
        ref_out = h.to_vec_f32()?;
    }
    assert_zero_leak(dev, &format!("{label}_pre"))?;

    // Offload all 8 layers to host, evict device buffers, then stream 1 layer at a time!
    {
        let mgr = CpuOffloadManager::new(dev.clone());
        let mut offloaded = Vec::with_capacity(n_layers);
        for lw in &layer_weights {
            let w = Tensor::from_slice_f32(dev, lw, [dim, dim])?;
            offloaded.push(mgr.offload(&w)?);
            drop(w);
        }
        dev.reclaim_idle()?;
        assert_eq!(
            dev.resource_snapshot().live_bytes.bytes(),
            0,
            "{label}: all layer weights must be evicted from device before streaming"
        );

        let mut h = Tensor::from_slice_f32(dev, &x_host, [4, dim])?;
        let single_layer_bytes = dim * dim * std::mem::size_of::<f32>();
        let all_8_bytes = single_layer_bytes * n_layers;

        for staged in &offloaded {
            let w = mgr.prefetch(staged)?;
            let next_h = h.matmul_transposed(&w, false, true)?.silu()?;
            drop(w);
            h = next_h;
            // Flush pending lazy GPU queue so the dropped layer weight buffer is released!
            dev.flush()?;
            // Resident live bytes at every layer must stay strictly below holding all 8 layers!
            let live_now = dev.resource_snapshot().live_bytes.bytes();
            assert!(
                live_now < all_8_bytes,
                "{label}: live bytes {live_now} exceeded 8-layer resident budget {all_8_bytes}"
            );
        }

        let streamed_out = h.to_vec_f32()?;
        assert_parity(label, &streamed_out, &ref_out, ParityTolerance::FP32_STRICT)?;
        let st = mgr.stats();
        assert_eq!(st.bytes_offloaded, st.bytes_prefetched);
        assert_eq!(st.bytes_offloaded as usize, all_8_bytes);
    }

    assert_zero_leak(dev, label)
}

#[test]
fn test_cpu_offload_multilayer_stream_prefetch_compute_evict_zero_leak_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_multilayer_offload_lifecycle(&dev, "offload_stream_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_cpu_offload_multilayer_stream_prefetch_evict_zero_leak_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_multilayer_offload_lifecycle(&dev, "offload_stream_metal")
}

#[test]
fn test_cpu_offload_multi_dtype_bf16_f16_f32_stats_monotonicity() -> Result<()> {
    let dev = cpu_dev()?;
    let mgr = CpuOffloadManager::new(dev.clone());
    assert!(mgr.is_unified_memory());

    let cases: &[(Vec<usize>, DType, ParityTolerance)] = &[
        (vec![16], DType::F32, ParityTolerance::FP32_STRICT),
        (vec![4, 8], DType::BF16, ParityTolerance::BF16_TRAIN),
        (vec![2, 3, 4], DType::F16, ParityTolerance::BF16_TRAIN),
        (vec![1, 2, 2, 4], DType::F32, ParityTolerance::FP32_STRICT),
    ];

    let mut prev_off = 0_u64;
    let mut prev_pre = 0_u64;
    for (shape, dt, tol) in cases {
        let n: usize = shape.iter().product();
        let src_h = det_vec(n, 0.17, 1.0, 0.0);
        let t = Tensor::from_slice_f32(&dev, &src_h, shape.clone())?.to_dtype(*dt)?;
        let staged = mgr.offload(&t)?;
        let s1 = mgr.stats();
        assert!(s1.bytes_offloaded > prev_off);
        prev_off = s1.bytes_offloaded;

        let restored = mgr.prefetch(&staged)?;
        let s2 = mgr.stats();
        assert!(s2.bytes_prefetched > prev_pre);
        prev_pre = s2.bytes_prefetched;
        assert_eq!(restored.dims(), shape.as_slice());
        assert_eq!(restored.dtype(), *dt);
        assert_parity("offload_multi_dtype", &restored.to_vec_f32()?, &src_h, *tol)?;
    }
    assert_eq!(prev_off, prev_pre);
    Ok(())
}

// ================================================================================================
// Group F: Checkpointing with Stochastic Ops & PhiloxState Reproducibility (3 tests)
// ================================================================================================

fn run_chained_multi_dropout_philox<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let x_h = det_vec(6 * 12, 0.13, 1.0, 0.0);
    let w1_h = det_vec(12 * 12, 0.07, 0.25, 0.0);
    let w2_h = det_vec(12 * 12, 0.11, 0.25, 0.0);
    let w3_h = det_vec(12 * 12, 0.17, 0.25, 0.0);

    // Uncheckpointed 3-segment chain, each segment with TWO stochastic dropouts (p=0.2 & p=0.4)
    dev.manual_seed(0xA1B2_C3D4);
    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &x_h, [6, 12])?);
    let w1_ref = Variable::param(Tensor::from_slice_f32(dev, &w1_h, [12, 12])?);
    let w2_ref = Variable::param(Tensor::from_slice_f32(dev, &w2_h, [12, 12])?);
    let w3_ref = Variable::param(Tensor::from_slice_f32(dev, &w3_h, [12, 12])?);
    let h1_r = x_ref
        .linear(&w1_ref, None)?
        .dropout(0.2, true)?
        .silu()?
        .dropout(0.4, true)?;
    let h2_r = h1_r
        .linear(&w2_ref, None)?
        .dropout(0.2, true)?
        .silu()?
        .dropout(0.4, true)?;
    let h3_r = h2_r
        .linear(&w3_ref, None)?
        .dropout(0.2, true)?
        .silu()?
        .dropout(0.4, true)?;
    let loss_ref = h3_r.square()?.mean_all()?;
    let downstream_ref = Tensor::randn(dev, [4, 4])?.to_vec_f32()?;
    loss_ref.backward()?;

    // Checkpointed 3-segment chain under identical seed
    dev.manual_seed(0xA1B2_C3D4);
    let x_ck = Variable::param(Tensor::from_slice_f32(dev, &x_h, [6, 12])?);
    let w1_ck = Variable::param(Tensor::from_slice_f32(dev, &w1_h, [12, 12])?);
    let w2_ck = Variable::param(Tensor::from_slice_f32(dev, &w2_h, [12, 12])?);
    let w3_ck = Variable::param(Tensor::from_slice_f32(dev, &w3_h, [12, 12])?);

    let seg = |ins: &[Variable<B>]| {
        ins[0]
            .linear(&ins[1], None)?
            .dropout(0.2, true)?
            .silu()?
            .dropout(0.4, true)
    };
    let h1_c = checkpoint(&[&x_ck, &w1_ck], seg)?;
    let h2_c = checkpoint(&[&h1_c, &w2_ck], seg)?;
    let h3_c = checkpoint(&[&h2_c, &w3_ck], seg)?;
    let loss_ck = h3_c.square()?.mean_all()?;
    loss_ck.backward()?;
    // Draw downstream randn AFTER backward: must equal downstream_ref because checkpoint restores
    // the live PhiloxState after rematerialization!
    let downstream_after_bwd = Tensor::randn(dev, [4, 4])?.to_vec_f32()?;

    assert_parity(
        &format!("{label}:loss"),
        &[loss_ck.data().item_f32()?],
        &[loss_ref.data().item_f32()?],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:dx"),
        &x_ck.grad().ok_or_else(|| anyhow!("dx_ck"))?.to_vec_f32()?,
        &x_ref
            .grad()
            .ok_or_else(|| anyhow!("dx_ref"))?
            .to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:dw1"),
        &w1_ck
            .grad()
            .ok_or_else(|| anyhow!("dw1_ck"))?
            .to_vec_f32()?,
        &w1_ref
            .grad()
            .ok_or_else(|| anyhow!("dw1_ref"))?
            .to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:dw3"),
        &w3_ck
            .grad()
            .ok_or_else(|| anyhow!("dw3_ck"))?
            .to_vec_f32()?,
        &w3_ref
            .grad()
            .ok_or_else(|| anyhow!("dw3_ref"))?
            .to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_bits_equal(
        &format!("{label}:downstream_philox_isolation"),
        &downstream_after_bwd,
        &downstream_ref,
    );
    Ok(())
}

#[test]
fn test_checkpoint_multi_dropout_chain_philox_replay_exact_grad_and_rng_isolation_cpu() -> Result<()>
{
    let dev = cpu_dev()?;
    run_chained_multi_dropout_philox(&dev, "philox_chain_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_checkpoint_multi_dropout_chain_philox_replay_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_chained_multi_dropout_philox(&dev, "philox_chain_metal")
}

#[test]
fn test_checkpoint_inside_no_grad_creates_no_grad_node_and_preserves_forward_parity() -> Result<()>
{
    let dev = cpu_dev()?;
    let x_h = det_vec(4 * 8, 0.21, 1.0, 0.0);
    let w_h = det_vec(8 * 8, 0.13, 0.3, 0.0);

    dev.manual_seed(0x9999);
    let x1 = Variable::param(Tensor::from_slice_f32(&dev, &x_h, [4, 8])?);
    let w1 = Variable::param(Tensor::from_slice_f32(&dev, &w_h, [8, 8])?);
    let out_ng = no_grad(|| {
        checkpoint(&[&x1, &w1], |ins| {
            ins[0].linear(&ins[1], None)?.dropout(0.25, true)?.gelu()
        })
    })?;
    assert!(
        !out_ng.requires_grad(),
        "checkpoint inside no_grad must not attach a GradNode"
    );

    dev.manual_seed(0x9999);
    let x2 = Variable::constant(Tensor::from_slice_f32(&dev, &x_h, [4, 8])?);
    let w2 = Variable::constant(Tensor::from_slice_f32(&dev, &w_h, [8, 8])?);
    let out_ref = x2.linear(&w2, None)?.dropout(0.25, true)?.gelu()?;

    assert_parity(
        "checkpoint_no_grad_fwd",
        &out_ng.data().to_vec_f32()?,
        &out_ref.data().to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}
