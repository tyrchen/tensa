//! Integration tests for M2-PR2 single-GPU memory planning, activation checkpointing with Philox
//! RNG replay, CPU offload, AMP `Autocast`/`GradScaler`/FP8 delayed scaling, and `StepRunner`
//! (`clade:DES-497`, M2-PR2).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::{collections::HashMap, sync::Arc};

use anyhow::Result;
use tensa_autograd::Variable;
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_graph::{
    AmpOpClass, AutocastPolicy, CpuOffloadManager, Fp8DelayedScaler, GradScaler, GraphBuilder,
    LayerCost, MemoryPlanner, RematBudgetPlanner, StepRunner, autocast, build_fusion_plan,
    checkpoint, current_autocast,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn run_memory_amp_suite<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    // 1. Static Liveness Buffer Planner: 8-stage sequential chain compresses to ~2x–4x fewer bytes
    let mut gb = GraphBuilder::new();
    let mut cur = gb.input(DType::F32);
    let mut sizes: HashMap<_, usize> = HashMap::new();
    for _ in 0..8 {
        let w = gb.input(DType::F32);
        let mm = gb.matmul(cur, w, false, true);
        sizes.insert(mm, 64 * 1024);
        let sm = gb.softmax_last(mm, false);
        sizes.insert(sm, 64 * 1024);
        cur = sm;
    }
    let graph = gb.finish(vec![cur]);
    let plan = build_fusion_plan(&graph);
    let mem_plan = MemoryPlanner::plan(&plan, &sizes);
    assert!(
        mem_plan.verify_no_overlap(),
        "{label}: static liveness plan must have zero memory overlaps"
    );
    assert!(
        mem_plan.compression_ratio() >= 4.0,
        "{label}: expected >= 4x arena reuse on 16-stage chain, got {:.2}x (arena={} vs naive={})",
        mem_plan.compression_ratio(),
        mem_plan.arena_bytes,
        mem_plan.naive_bytes
    );

    // 2. Activation Checkpointing with Dropout (bit-exact Philox RNG state replay!)
    let x_v: Vec<f32> = (0..8 * 16).map(|i| ((i as f32) * 0.13).sin()).collect();
    let w1_v: Vec<f32> = (0..16 * 16)
        .map(|i| ((i as f32) * 0.07).cos() * 0.3)
        .collect();
    let w2_v: Vec<f32> = (0..16 * 16)
        .map(|i| ((i as f32) * 0.11).sin() * 0.3)
        .collect();

    // Uncheckpointed reference run
    dev.manual_seed(0xDEAD_BEEF_0042);
    let x_ref = Variable::param(Tensor::from_slice_f32(dev, &x_v, [8, 16])?);
    let w1_ref = Variable::param(Tensor::from_slice_f32(dev, &w1_v, [16, 16])?);
    let w2_ref = Variable::param(Tensor::from_slice_f32(dev, &w2_v, [16, 16])?);
    let h_ref = x_ref
        .linear(&w1_ref, None)?
        .silu()?
        .dropout(0.25, true)?
        .linear(&w2_ref, None)?
        .gelu()?;
    let loss_ref = h_ref.square()?.mean_all()?;
    loss_ref.backward()?;

    // Checkpointed run under identical seed
    dev.manual_seed(0xDEAD_BEEF_0042);
    let x_ck = Variable::param(Tensor::from_slice_f32(dev, &x_v, [8, 16])?);
    let w1_ck = Variable::param(Tensor::from_slice_f32(dev, &w1_v, [16, 16])?);
    let w2_ck = Variable::param(Tensor::from_slice_f32(dev, &w2_v, [16, 16])?);
    let h_ck = checkpoint(&[&x_ck, &w1_ck, &w2_ck], |ins| {
        ins[0]
            .linear(&ins[1], None)?
            .silu()?
            .dropout(0.25, true)?
            .linear(&ins[2], None)?
            .gelu()
    })?;
    let loss_ck = h_ck.square()?.mean_all()?;
    loss_ck.backward()?;

    assert_parity(
        &format!("{label}:checkpoint_loss"),
        &[loss_ck.data().item_f32()?],
        &[loss_ref.data().item_f32()?],
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:checkpoint_dx"),
        &x_ck.grad().expect("x_ck").to_vec_f32()?,
        &x_ref.grad().expect("x_ref").to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:checkpoint_dw1"),
        &w1_ck.grad().expect("w1_ck").to_vec_f32()?,
        &w1_ref.grad().expect("w1_ref").to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        &format!("{label}:checkpoint_dw2"),
        &w2_ck.grad().expect("w2_ck").to_vec_f32()?,
        &w2_ref.grad().expect("w2_ref").to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // 3. RematBudgetPlanner picks cheapest recompute-per-byte layers to satisfy --vram-budget
    let layers = vec![
        LayerCost {
            layer_id: 0,
            activation_bytes: 100,
            recompute_cost: 500.0, // expensive: 5.0/byte
        },
        LayerCost {
            layer_id: 1,
            activation_bytes: 200,
            recompute_cost: 100.0, // cheapest: 0.5/byte
        },
        LayerCost {
            layer_id: 2,
            activation_bytes: 200,
            recompute_cost: 200.0, // second: 1.0/byte
        },
    ];
    let rplan = RematBudgetPlanner::plan(&layers, 150);
    assert_eq!(rplan.checkpointed_layers, vec![1, 2]);
    assert!(rplan.projected_bytes <= 150);

    // 4. Single-GPU CPU Offload roundtrip + unified-memory detection
    let offload = CpuOffloadManager::new(dev.clone());
    assert!(offload.is_unified_memory());
    let bf_t = Tensor::from_slice_f32(dev, &x_v, [8, 16])?.to_dtype(DType::BF16)?;
    let staged = offload.offload(&bf_t)?;
    drop(bf_t);
    let restored = offload.prefetch(&staged)?;
    assert_eq!(restored.dtype(), DType::BF16);
    assert_parity(
        &format!("{label}:offload_roundtrip"),
        &restored.to_vec_f32()?,
        &x_v,
        ParityTolerance::BF16_TRAIN,
    )?;
    assert!(offload.stats().bytes_offloaded > 0 && offload.stats().bytes_prefetched > 0);

    // 5. AMP Autocast + GradScaler overflow recovery + Fp8DelayedScaler
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    autocast(AutocastPolicy::Bf16, || {
        assert_eq!(current_autocast(), AutocastPolicy::Bf16);
        assert_eq!(
            current_autocast().target_dtype(AmpOpClass::MatrixCompute, DType::F32),
            DType::BF16
        );
        assert_eq!(
            current_autocast().target_dtype(AmpOpClass::NumericSensitive, DType::BF16),
            DType::F32
        );
    });
    assert_eq!(current_autocast(), AutocastPolicy::Off);

    let mut scaler = GradScaler::new(1024.0).with_growth_interval(2);
    let inf_t = Tensor::from_slice_f32(dev, &[1.0, f32::INFINITY], [2])?;
    let mut bad_grads = vec![Some(inf_t)];
    assert!(!scaler.unscale_and_check(&mut bad_grads)?);
    scaler.update(true);
    assert_eq!(scaler.scale(), 512.0);
    assert_eq!(scaler.skipped_steps(), 1);
    scaler.update(false);
    scaler.update(false);
    assert_eq!(scaler.scale(), 1024.0);

    let mut fp8 = Fp8DelayedScaler::new(4, 0);
    fp8.observe_amax(2.0);
    assert!((fp8.scale() - 224.0).abs() < 1e-4);
    fp8.observe_amax(4.0);
    assert!((fp8.scale() - 112.0).abs() < 1e-4);

    // 6. StepRunner end-to-end training loop with FP16 GradScaler + L2 grad clipping
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Fp16, Some(1.0))
        .with_scaler(GradScaler::new(256.0).with_growth_interval(2));
    let mut w_data = Tensor::from_slice_f32(dev, &[2.0, -3.0, 1.5, -2.5], [2, 2])?;
    let target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.5, 0.5, -0.5, 0.25],
        [2, 2],
    )?);
    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;
    for step in 0..8 {
        let w_var = Variable::param(w_data.clone());
        let tel = runner.run_step(
            &[&w_var],
            || w_var.mse_loss(&target),
            |grads| {
                if let Some(ref g) = grads[0] {
                    w_data = w_data.sub(&g.mul_scalar(0.5)?)?;
                }
                Ok(())
            },
        )?;
        assert!(!tel.skipped_overflow);
        if step == 0 {
            first_loss = tel.loss;
        }
        last_loss = tel.loss;
    }
    assert!(
        last_loss < first_loss * 0.2,
        "{label}: StepRunner loss should decrease sharply ({first_loss} -> {last_loss})"
    );
    Ok(())
}

#[test]
fn test_should_pass_single_gpu_memory_and_amp_suite_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_memory_amp_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_single_gpu_memory_and_amp_suite_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_memory_amp_suite(&dev, "metal")
}
