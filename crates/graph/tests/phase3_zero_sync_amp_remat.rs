//! Phase 3 (`PR-3.1` + `PR-3.2`) end-to-end exit gate verification:
//! - Zero D2H host syncs (`SyncAuditGuard::Error`) across ResNet, Transformer+MoE, and Audio
//!   forward + backward passes under `autocast(BF16)` on CPU & Metal
//! - Queue-sharing `CustomFunction` (`FusedRmsNormFn`, `FusedSwiGluFn`, `FusedGroupQatSteFn`)
//! - Multi-output `checkpoint_multi` single-recompute parity (`cos >= 0.99999`) &
//!   `RematBudgetPlanner` budget compliance
//! - Zero allocator leaks after exiting `autocast(...)` scopes.
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use anyhow::{Context, Result};
use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, FusedGroupQatSteFn, FusedRmsNormFn, FusedSwiGluFn, QatScheme,
    Variable, adaptive_avg_pool2d, batch_norm, conv_transpose1d, conv1d, conv2d, grid_sample_2d,
    layer_norm, max_pool2d, mha_qkv_sdpa, moe_grouped_ffn, rms_norm, stft_diff,
};
use tensa_core::{
    DType, SyncAuditGuard, SyncAuditMode,
    amp::{AutocastPolicy, autocast, bump_autocast_epoch},
};
use tensa_cpu::CpuContext;
use tensa_graph::{LayerCost, RematBudgetPlanner, checkpoint_multi};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn run_phase3_suite<B: PrimBackend + tensa_autograd::TrainBackend>(dev: &Device<B>) -> Result<()> {
    let base_live = dev.allocator_stats().live_bytes;

    // 1. Autocast(BF16) ResNet + zero-sync audit
    {
        let x = Variable::param(Tensor::randn(dev, [2, 4, 8, 8])?);
        let w_conv = Variable::param(Tensor::randn(dev, [4, 2, 3, 3])?);
        let b_conv = Variable::param(Tensor::zeros(dev, [4], DType::F32)?);
        let mut r_mean = Tensor::zeros(dev, [4], DType::F32)?;
        let mut r_var = Tensor::ones(dev, [4], DType::F32)?;
        let bn_w = Variable::param(Tensor::ones(dev, [4], DType::F32)?);
        let bn_b = Variable::param(Tensor::zeros(dev, [4], DType::F32)?);
        let fc_w = Variable::param(Tensor::randn(dev, [6, 4])?);
        let targets = Tensor::from_slice_i32(dev, &[1, 4], [2])?;

        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let out_dtype: DType = autocast(AutocastPolicy::Bf16, || -> Result<DType> {
            let c = conv2d(
                &x,
                &w_conv,
                Some(&b_conv),
                Conv2dConfig {
                    stride: (1, 1),
                    padding: (1, 1),
                    dilation: (1, 1),
                    groups: 2,
                },
            )?;
            let b = batch_norm(
                &c,
                &mut r_mean,
                &mut r_var,
                Some(&bn_w),
                Some(&bn_b),
                true,
                0.1,
                1e-5,
            )?;
            let p = max_pool2d(&b, (2, 2), (2, 2), (0, 0))?;
            let gap = adaptive_avg_pool2d(&p, (1, 1))?.reshape([2, 4])?;
            let logits = gap.linear(&fc_w, None)?;
            let dt = logits.dtype();
            let loss = logits.cross_entropy_logits(&targets)?;
            loss.backward()?;
            Ok(dt)
        })?;
        audit.assert_zero_syncs()?;
        assert_eq!(out_dtype, DType::BF16);
        assert!(w_conv.grad().is_some());
        assert!(fc_w.grad().is_some());
        bump_autocast_epoch();
    }

    // 2. Autocast(BF16) Transformer + MoE + zero-sync audit + Queue-sharing CustomFunctions
    {
        let x = Variable::param(Tensor::randn(dev, [2, 4, 32])?);
        let wq = Variable::param(Tensor::randn(dev, [32, 32])?);
        let wk = Variable::param(Tensor::randn(dev, [32, 32])?);
        let wv = Variable::param(Tensor::randn(dev, [32, 32])?);
        let norm_w = Variable::param(Tensor::ones(dev, [32], DType::F32)?);
        let norm_b = Variable::param(Tensor::zeros(dev, [32], DType::F32)?);
        let router_w = Variable::param(Tensor::randn(dev, [3, 32])?);
        let mut ew1 = Vec::with_capacity(3);
        let mut ew2 = Vec::with_capacity(3);
        for _ in 0..3 {
            ew1.push(Variable::param(Tensor::randn(dev, [16, 32])?));
            ew2.push(Variable::param(Tensor::randn(dev, [32, 16])?));
        }
        let train_ops = Arc::new(dev.backend().load_train_ops()?);
        let qat_ops = Arc::new(dev.backend().load_qat_ops()?);
        let qat_w = Variable::param(Tensor::randn(dev, [32, 32])?);

        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        autocast(AutocastPolicy::Bf16, || -> Result<()> {
            let n1 = FusedRmsNormFn::apply(Arc::clone(&train_ops), &x, &norm_w, 1e-5)?;
            let attn = mha_qkv_sdpa(&n1, &wq, None, &wk, None, &wv, None, 4, true)?;
            let n2 = layer_norm(&attn, Some(&norm_w), Some(&norm_b), 1e-5)?;
            let n3 = rms_norm(&n2, Some(&norm_w), 1e-5)?;
            let h2d = n3.reshape([8, 32])?;
            let r_logits = h2d.linear(&router_w, None)?;
            let moe = moe_grouped_ffn(&h2d, &r_logits, &ew1, &ew2, 2)?;
            let gate = FusedSwiGluFn::apply(Arc::clone(&train_ops), &moe.output, &h2d)?;
            let q_out = FusedGroupQatSteFn::apply(
                Arc::clone(&qat_ops),
                &qat_w,
                4,
                32,
                QatScheme::MlxAffine,
                true,
            )?;
            let loss = gate.matmul(&q_out)?.mean_all()?.add(&moe.aux_loss)?;
            loss.backward()?;
            Ok(())
        })?;
        audit.assert_zero_syncs()?;
        assert!(wq.grad().is_some());
        assert!(router_w.grad().is_some());
        assert!(qat_w.grad().is_some());
        bump_autocast_epoch();
    }

    // 3. Autocast(BF16) Audio (grouped conv1d + conv_transpose1d + stft_diff + grid_sample_2d)
    {
        let wav = Variable::param(Tensor::randn(dev, [2, 4, 32])?);
        let w1 = Variable::param(Tensor::randn(dev, [4, 2, 3])?);
        let wt = Variable::param(Tensor::randn(dev, [4, 4, 4])?);
        let grid = Variable::param(Tensor::zeros(dev, [2, 4, 4, 2], DType::F32)?);
        let img = Variable::param(Tensor::randn(dev, [2, 2, 4, 4])?);

        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        autocast(AutocastPolicy::Bf16, || -> Result<()> {
            let c1 = conv1d(
                &wav,
                &w1,
                None,
                Conv1dConfig {
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                    groups: 2,
                },
            )?;
            let ct = conv_transpose1d(
                &c1,
                &wt,
                None,
                Conv1dConfig {
                    stride: 2,
                    padding: 1,
                    dilation: 1,
                    groups: 1,
                },
                0,
            )?;
            let sig = ct.mean_dim(1, false)?; // [2, T]
            let spec = stft_diff(&sig, 16, 8, None)?;
            let gs = grid_sample_2d(&img, &grid, false)?;
            let loss = spec.square()?.mean_all()?.add(&gs.mean_all()?)?;
            loss.backward()?;
            Ok(())
        })?;
        audit.assert_zero_syncs()?;
        assert!(w1.grad().is_some());
        assert!(wt.grad().is_some());
        assert!(grid.grad().is_some());
    }

    // 4. Multi-output `checkpoint_multi`: single recompute + exact gradient parity (cos >= 0.99999)
    {
        let x_data = Tensor::randn(dev, [4, 16])?;
        let w1_data = Tensor::randn(dev, [16, 16])?;
        let w2_data = Tensor::randn(dev, [16, 16])?;

        // Reference un-checkpointed
        let x_ref = Variable::param(x_data.clone());
        let w1_ref = Variable::param(w1_data.clone());
        let w2_ref = Variable::param(w2_data.clone());
        let h_ref = x_ref.linear(&w1_ref, None)?.silu()?;
        let aux_ref = h_ref.square()?.mean_all()?;
        let y_ref = h_ref.linear(&w2_ref, None)?;
        let loss_ref = y_ref.mean_all()?.add(&aux_ref.mul_scalar(0.25)?)?;
        loss_ref.backward()?;

        // Checkpointed multi-output
        let x_ck = Variable::param(x_data);
        let w1_ck = Variable::param(w1_data);
        let w2_ck = Variable::param(w2_data);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let outs = checkpoint_multi(&[&x_ck, &w1_ck, &w2_ck], move |inp| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            let h = inp[0].linear(&inp[1], None)?.silu()?;
            let aux = h.square()?.mean_all()?;
            let y = h.linear(&inp[2], None)?;
            Ok(vec![y, aux])
        })?;
        assert_eq!(calls.load(Ordering::Relaxed), 1, "forward runs once");
        let loss_ck = outs[0].mean_all()?.add(&outs[1].mul_scalar(0.25)?)?;
        loss_ck.backward()?;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            2,
            "checkpoint_multi must recompute forward AT MOST ONCE across all outputs"
        );

        for (name, g_ref, g_ck) in [
            (
                "x",
                x_ref.grad().context("missing x_ref grad")?,
                x_ck.grad().context("missing x_ck grad")?,
            ),
            (
                "w1",
                w1_ref.grad().context("missing w1_ref grad")?,
                w1_ck.grad().context("missing w1_ck grad")?,
            ),
            (
                "w2",
                w2_ref.grad().context("missing w2_ref grad")?,
                w2_ck.grad().context("missing w2_ck grad")?,
            ),
        ] {
            let a = g_ref.to_vec_f32()?;
            let b = g_ck.to_vec_f32()?;
            let cos = cosine_sim(&a, &b);
            assert!(
                cos >= 0.99999,
                "checkpoint_multi grad parity failed for {name}: cos={cos:.6}"
            );
        }

        // Verify RematBudgetPlanner honors VRAM budget
        let costs: Vec<LayerCost> = (0..8)
            .map(|i| LayerCost {
                layer_id: i,
                activation_bytes: 100 * 1024 * 1024,
                recompute_cost: 1.0 + (i as f64) * 0.1,
            })
            .collect();
        let plan = RematBudgetPlanner::plan(&costs, 350 * 1024 * 1024);
        assert!(plan.projected_bytes <= 350 * 1024 * 1024);
        assert_eq!(plan.checkpointed_layers.len(), 5);
    }

    // 5. Review regressions: sdpa_general under autocast(BF16), topk NaN/-0.0 total order, and
    //    checkpoint_multi partial-output autocast recomputation with zero leaks.
    {
        let q = Variable::param(Tensor::randn(dev, [1, 2, 4, 8])?);
        let k = Variable::param(Tensor::randn(dev, [1, 2, 4, 8])?);
        let v = Variable::param(Tensor::randn(dev, [1, 2, 4, 8])?);
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let sdpa_dt = autocast(AutocastPolicy::Bf16, || -> Result<DType> {
            let y = tensa_autograd::sdpa_general(&q, &k, &v, None, true, None)?;
            let dt = y.dtype();
            y.mean_all()?.backward()?;
            Ok(dt)
        })?;
        audit.assert_zero_syncs()?;
        drop(audit);
        assert_eq!(sdpa_dt, DType::BF16);
        assert!(q.grad().is_some());

        // topk with NaN and -0.0/+0.0 must never duplicate indices
        let t_nan = Tensor::from_slice_f32(dev, &[2.0, f32::NAN, -0.0, 0.0, 1.0], [5])?;
        let (_, idxs) = t_nan.topk(5, 0, true)?;
        let idx_v = idxs.to_vec_i32()?;
        let mut sorted = idx_v.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            vec![0, 1, 2, 3, 4],
            "topk must return a permutation"
        );
        assert_eq!(idx_v[0], 1, "NaN ranks highest in f32::total_cmp");

        // checkpoint_multi with unused second output under autocast(BF16)
        let x = Variable::param(Tensor::randn(dev, [2, 8])?);
        let w = Variable::param(Tensor::randn(dev, [8, 8])?);
        let outs = autocast(AutocastPolicy::Bf16, || -> Result<Vec<Variable<B>>> {
            Ok(checkpoint_multi(&[&x, &w], |inp| {
                let y = inp[0].linear(&inp[1], None)?;
                let unused = y.square()?.mean_all()?;
                Ok(vec![y, unused])
            })?)
        })?;
        assert_eq!(outs[0].dtype(), DType::BF16);
        outs[0].mean_all()?.backward()?;
        assert!(x.grad().is_some());
        assert!(w.grad().is_some());
    }

    dev.flush()?;
    assert_eq!(
        dev.allocator_stats().live_bytes,
        base_live,
        "allocator leaked bytes after Phase 3 autocast + checkpoint_multi suite"
    );
    Ok(())
}

#[test]
fn test_should_pass_phase3_zero_sync_amp_and_checkpoint_multi_on_cpu() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let dev = Device::new(cpu)?;
    run_phase3_suite(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_phase3_zero_sync_amp_and_checkpoint_multi_on_metal() -> Result<()> {
    let metal = Arc::new(tensa_metal::MetalContext::new()?);
    let dev = Device::new(metal)?;
    run_phase3_suite(&dev)
}
