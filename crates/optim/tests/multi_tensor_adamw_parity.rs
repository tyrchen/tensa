//! Multi-tensor fused AdamW 5-step numerical parity (`max_abs_diff < 1e-6` on weights, `m`, `v`),
//! guarded clip/overflow skip parity, mixed `F32`/`BF16` parameter parity, single-launch dispatch
//! verification, and 90-tensor Metal before/after latency benchmark.
#![forbid(unsafe_code)]

use std::sync::Arc;

#[cfg(target_os = "macos")]
use tensa_core::Backend;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa_core::{CommandList, DeviceBuffer, DeviceView};
use tensa_core::{DType, SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
use tensa_nn::Parameter;
#[cfg(target_os = "macos")]
use tensa_ops::OptimAdamWGuardedParams;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa_ops::{MULTI_TENSOR_ADAMW_BLOCK_ELEMS, MultiTensorAdamWEntry, MultiTensorAdamWParams};
use tensa_optim::{AdamW, Optimizer, ParamGroup, compute_grad_clip_guard};
use tensa_tensor::{Device, PrimBackend, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const NUM_BENCH_TENSORS: usize = 90;

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((s >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (bits * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn shape_for_idx(i: usize) -> Vec<usize> {
    match i % 6 {
        0 => vec![64, 64],
        1 => vec![128, 32],
        2 => vec![37],
        3 => vec![17, 29],
        4 => vec![48, 64],
        _ => vec![1027],
    }
}

/// 5-step exact numerical parity across 90 tensors (3 ParamGroups with distinct lr/wd) comparing
/// single-launch multi-tensor fused `AdamW::step()` against 90 independent single-tensor reference
/// `AdamW` instances (guaranteed per-tensor path), checking `max_abs_diff < 1e-6` on weights, `m`,
/// and `v`.
fn verify_90_tensor_unguarded_5_step_parity<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let mut fused_groups: [Vec<Parameter<B>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut ref_params: Vec<(usize, Parameter<B>, AdamW<B>)> =
        Vec::with_capacity(NUM_BENCH_TENSORS);
    let group_cfg = [
        (1e-3_f32, 1e-2_f32),
        (2e-3_f32, 0.0_f32),
        (5e-4_f32, 5e-3_f32),
    ];

    for i in 0..NUM_BENCH_TENSORS {
        let shape = shape_for_idx(i);
        let numel: usize = shape.iter().product();
        let init = det_vec(numel, 1000 + i as u64, 0.5);
        let gi = i % 3;
        let (lr, wd) = group_cfg[gi];

        let pf = Parameter::new(Tensor::from_slice_f32(dev, &init, shape.clone())?);
        let pr = Parameter::new(Tensor::from_slice_f32(dev, &init, shape)?);
        let opt_single = AdamW::new(vec![ParamGroup::new(vec![pr.clone()], lr, wd)]);
        fused_groups[gi].push(pf);
        ref_params.push((gi, pr, opt_single));
    }

    let mut opt_fused = AdamW::new(vec![
        ParamGroup::new(fused_groups[0].clone(), group_cfg[0].0, group_cfg[0].1),
        ParamGroup::new(fused_groups[1].clone(), group_cfg[1].0, group_cfg[1].1),
        ParamGroup::new(fused_groups[2].clone(), group_cfg[2].0, group_cfg[2].1),
    ]);

    for step in 0..5u64 {
        let mut group_pos = [0usize; 3];
        for (i, (gi, pr, opt_single)) in ref_params.iter_mut().enumerate() {
            let pf = &fused_groups[*gi][group_pos[*gi]];
            group_pos[*gi] += 1;
            let numel = pf.shape().numel();
            let g_vals = det_vec(numel, 50_000 + step * 1000 + i as u64, 0.6);
            let g_t = Tensor::from_slice_f32(dev, &g_vals, pf.shape().clone())?;
            pf.var().set_grad(Some(g_t.clone()));
            pr.var().set_grad(Some(g_t));
            opt_single.step()?;
        }
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            opt_fused.step()?;
            dev.flush()?;
            audit.assert_zero_syncs()?;
        }
    }

    let sd_fused = opt_fused.state_dict()?;
    let mut group_pos = [0usize; 3];
    let mut worst_w = 0.0_f32;
    let mut worst_m = 0.0_f32;
    let mut worst_v = 0.0_f32;
    for (i, (gi, pr, opt_single)) in ref_params.iter().enumerate() {
        let pi = group_pos[*gi];
        group_pos[*gi] += 1;
        let pf = &fused_groups[*gi][pi];
        let sd_ref = opt_single.state_dict()?;

        let dw = max_abs_diff(&pf.data().to_vec_f32()?, &pr.data().to_vec_f32()?);
        let dm = max_abs_diff(
            &sd_fused[&format!("g{gi}.p{pi}.m")].to_vec_f32()?,
            &sd_ref["g0.p0.m"].to_vec_f32()?,
        );
        let dv = max_abs_diff(
            &sd_fused[&format!("g{gi}.p{pi}.v")].to_vec_f32()?,
            &sd_ref["g0.p0.v"].to_vec_f32()?,
        );
        worst_w = worst_w.max(dw);
        worst_m = worst_m.max(dm);
        worst_v = worst_v.max(dv);
        assert!(
            dw < 1e-6 && dm < 1e-6 && dv < 1e-6,
            "tensor {i} (g{gi}.p{pi}) 5-step parity failed: dw={dw:.3e}, dm={dm:.3e}, dv={dv:.3e}"
        );
    }
    assert!(worst_w < 1e-6 && worst_m < 1e-6 && worst_v < 1e-6);
    Ok(())
}

/// 5-step exact numerical parity for guarded `step_with_guard` (with active norm clipping and an
/// injected `Inf` overflow skip step) across 90 tensors vs single-tensor guarded reference.
fn verify_90_tensor_guarded_5_step_parity<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let ops = dev.optim_fused_ops()?;
    let mut fused_params = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut ref_entries: Vec<(Parameter<B>, AdamW<B>)> = Vec::with_capacity(NUM_BENCH_TENSORS);

    for i in 0..NUM_BENCH_TENSORS {
        let shape = shape_for_idx(i);
        let numel: usize = shape.iter().product();
        let init = det_vec(numel, 9000 + i as u64, 0.4);
        let pf = Parameter::new(Tensor::from_slice_f32(dev, &init, shape.clone())?);
        let pr = Parameter::new(Tensor::from_slice_f32(dev, &init, shape)?);
        let opt_r = AdamW::new(vec![ParamGroup::new(vec![pr.clone()], 1.5e-3, 1e-2)]);
        fused_params.push(pf);
        ref_entries.push((pr, opt_r));
    }

    let mut opt_fused = AdamW::new(vec![ParamGroup::new(fused_params.clone(), 1.5e-3, 1e-2)]);

    for step in 0..6u64 {
        let inject_inf = step == 2;
        for (i, (pf, (pr, _))) in fused_params.iter().zip(ref_entries.iter()).enumerate() {
            let numel = pf.shape().numel();
            let mut g_vals = det_vec(numel, 70_000 + step * 1000 + i as u64, 2.5);
            if inject_inf && i == 17 {
                g_vals[0] = f32::INFINITY;
            }
            let g_t = Tensor::from_slice_f32(dev, &g_vals, pf.shape().clone())?;
            pf.var().set_grad(Some(g_t.clone()));
            pr.var().set_grad(Some(g_t));
        }
        let ctrl = {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let c = compute_grad_clip_guard(&ops, &fused_params, 1.0, 1.0)?;
            opt_fused.step_with_guard(&c)?;
            audit.assert_zero_syncs()?;
            c
        };
        // Step each single-tensor reference using the identical global `ctrl` guard!
        for (_, opt_r) in &mut ref_entries {
            opt_r.step_with_guard(&ctrl)?;
        }
    }

    assert_eq!(opt_fused.sync_step_count()?, 5);
    let sd_fused = opt_fused.state_dict()?;
    for (i, (pf, (pr, opt_r))) in fused_params.iter().zip(ref_entries.iter()).enumerate() {
        let sd_ref = opt_r.state_dict()?;
        let dw = max_abs_diff(&pf.data().to_vec_f32()?, &pr.data().to_vec_f32()?);
        let dm = max_abs_diff(
            &sd_fused[&format!("g0.p{i}.m")].to_vec_f32()?,
            &sd_ref["g0.p0.m"].to_vec_f32()?,
        );
        let dv = max_abs_diff(
            &sd_fused[&format!("g0.p{i}.v")].to_vec_f32()?,
            &sd_ref["g0.p0.v"].to_vec_f32()?,
        );
        assert!(
            dw < 1e-6 && dm < 1e-6 && dv < 1e-6,
            "guarded tensor {i} parity failed: dw={dw:.3e}, dm={dm:.3e}, dv={dv:.3e}"
        );
    }
    Ok(())
}

/// 5-step parity with mixed `F32` (biases/norms) + `BF16` (weights with FP32 master weights & BF16
/// grads) updated in a single multi-tensor launch vs single-tensor reference.
fn verify_mixed_f32_bf16_5_step_parity<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let n_pairs = 20usize;
    let mut f32_group = Vec::with_capacity(n_pairs);
    let mut bf16_group = Vec::with_capacity(n_pairs);
    let mut ref_f32 = Vec::with_capacity(n_pairs);
    let mut ref_bf16 = Vec::with_capacity(n_pairs);

    for i in 0..n_pairs {
        let shape = shape_for_idx(i);
        let numel: usize = shape.iter().product();
        let init = det_vec(numel, 3000 + i as u64, 0.5);
        let t_f32 = Tensor::from_slice_f32(dev, &init, shape.clone())?;
        let t_bf16 = t_f32.to_dtype(DType::BF16)?;

        let p_f32_f = Parameter::new(t_f32.deep_copy()?);
        let p_f32_r = Parameter::new(t_f32);
        let opt_f32_r = AdamW::new(vec![ParamGroup::new(vec![p_f32_r.clone()], 1e-3, 0.0)]);
        f32_group.push(p_f32_f);
        ref_f32.push((p_f32_r, opt_f32_r));

        let p_bf_f = Parameter::new(t_bf16.deep_copy()?);
        let p_bf_r = Parameter::new(t_bf16);
        let opt_bf_r = AdamW::new(vec![ParamGroup::new(vec![p_bf_r.clone()], 1e-3, 1e-2)]);
        bf16_group.push(p_bf_f);
        ref_bf16.push((p_bf_r, opt_bf_r));
    }

    let mut opt_fused = AdamW::new(vec![
        ParamGroup::new(f32_group.clone(), 1e-3, 0.0),
        ParamGroup::new(bf16_group.clone(), 1e-3, 1e-2),
    ]);

    for step in 0..5u64 {
        for i in 0..n_pairs {
            let numel = f32_group[i].shape().numel();
            let g_vals = det_vec(numel, 90_000 + step * 100 + i as u64, 0.5);
            let g_f32 = Tensor::from_slice_f32(dev, &g_vals, f32_group[i].shape().clone())?;
            let g_bf16 = g_f32.to_dtype(DType::BF16)?;

            f32_group[i].var().set_grad(Some(g_f32.clone()));
            ref_f32[i].0.var().set_grad(Some(g_f32));
            ref_f32[i].1.step()?;

            bf16_group[i].var().set_grad(Some(g_bf16.clone()));
            ref_bf16[i].0.var().set_grad(Some(g_bf16));
            ref_bf16[i].1.step()?;
        }
        opt_fused.step()?;
        dev.flush()?;
    }

    let sd_fused = opt_fused.state_dict()?;
    for i in 0..n_pairs {
        let sd_r32 = ref_f32[i].1.state_dict()?;
        let dw = max_abs_diff(
            &f32_group[i].data().to_vec_f32()?,
            &ref_f32[i].0.data().to_vec_f32()?,
        );
        let dm = max_abs_diff(
            &sd_fused[&format!("g0.p{i}.m")].to_vec_f32()?,
            &sd_r32["g0.p0.m"].to_vec_f32()?,
        );
        let dv = max_abs_diff(
            &sd_fused[&format!("g0.p{i}.v")].to_vec_f32()?,
            &sd_r32["g0.p0.v"].to_vec_f32()?,
        );
        assert!(
            dw < 1e-6 && dm < 1e-6 && dv < 1e-6,
            "mixed F32 tensor {i} drift: dw={dw:.3e}, dm={dm:.3e}, dv={dv:.3e}"
        );

        let sd_rbf = ref_bf16[i].1.state_dict()?;
        assert_eq!(bf16_group[i].data().dtype(), DType::BF16);
        let d_bf = max_abs_diff(
            &bf16_group[i].data().to_dtype(DType::F32)?.to_vec_f32()?,
            &ref_bf16[i].0.data().to_dtype(DType::F32)?.to_vec_f32()?,
        );
        let d_master = max_abs_diff(
            &sd_fused[&format!("g1.p{i}.master")].to_vec_f32()?,
            &sd_rbf["g0.p0.master"].to_vec_f32()?,
        );
        let d_m = max_abs_diff(
            &sd_fused[&format!("g1.p{i}.m")].to_vec_f32()?,
            &sd_rbf["g0.p0.m"].to_vec_f32()?,
        );
        let d_v = max_abs_diff(
            &sd_fused[&format!("g1.p{i}.v")].to_vec_f32()?,
            &sd_rbf["g0.p0.v"].to_vec_f32()?,
        );
        assert!(
            d_bf < 1e-6 && d_master < 1e-6 && d_m < 1e-6 && d_v < 1e-6,
            "mixed BF16 tensor {i} drift: d_bf={d_bf:.3e}, d_master={d_master:.3e}, \
             d_m={d_m:.3e}, d_v={d_v:.3e}"
        );
    }
    Ok(())
}

/// Verifies `SharedOptimFusedOps::multi_tensor_adamw_step` issues strictly 1 GPU kernel dispatch
/// for 90 tensors (vs 90 dispatches for per-tensor `adamw_fp32_guarded_f32`).
#[cfg(any(target_os = "macos", feature = "cuda"))]
fn verify_single_dispatch_count<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    let ops = dev.optim_fused_ops()?;
    assert!(ops.has_multi_tensor_adamw());

    let mut params = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut grads = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut ms = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut vs = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut entries = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut total_blocks = 0u32;

    for i in 0..NUM_BENCH_TENSORS {
        let shape = shape_for_idx(i);
        let count: usize = shape.iter().product();
        let p = Tensor::from_slice_f32(dev, &det_vec(count, i as u64, 0.3), shape.clone())?;
        let g = Tensor::from_slice_f32(dev, &det_vec(count, 500 + i as u64, 0.3), shape.clone())?;
        let m = Tensor::zeros(dev, shape.clone(), DType::F32)?;
        let v = Tensor::zeros(dev, shape, DType::F32)?;
        let block_count = count.div_ceil(MULTI_TENSOR_ADAMW_BLOCK_ELEMS) as u32;
        entries.push(MultiTensorAdamWEntry {
            param_ptr: p
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing param gpu_address")?,
            grad_ptr: g
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing grad gpu_address")?,
            m_ptr: m
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing m gpu_address")?,
            v_ptr: v
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing v gpu_address")?,
            bf16_param_ptr: 0,
            count: count as u32,
            block_offset: total_blocks,
            block_count,
            flags: 0,
            lr: 1e-3,
            weight_decay: 1e-2,
        });
        total_blocks += block_count;
        params.push(p);
        grads.push(g);
        ms.push(m);
        vs.push(v);
    }
    dev.flush()?;

    let table_bytes = MultiTensorAdamWEntry::pack_le_bytes(&entries);
    let table_pb = dev.allocator().from_slice(&table_bytes, dev.placement())?;
    let ctrl_pb = dev.allocator().alloc_zeroed(16, dev.placement())?;
    let mt_params = MultiTensorAdamWParams {
        num_tensors: NUM_BENCH_TENSORS as u32,
        total_blocks,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 1.0,
        bc1_inv: 1.0 / 0.1,
        bc2_inv: 1.0 / 0.001,
        use_ctrl: 0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let mut batch = dev.backend().begin_batch()?;
    let mut resident = Vec::with_capacity(NUM_BENCH_TENSORS * 4);
    for i in 0..NUM_BENCH_TENSORS {
        resident.push(params[i].storage().buffer().view());
        resident.push(grads[i].storage().buffer().view());
        resident.push(ms[i].storage().buffer().view());
        resident.push(vs[i].storage().buffer().view());
    }
    ops.multi_tensor_adamw_step(
        &mut batch,
        table_pb.buffer().view(),
        ctrl_pb.buffer().view(),
        &resident,
        &mt_params,
    )?;
    assert_eq!(
        batch.dispatch_count(),
        1,
        "multi_tensor_adamw_step must collapse 90 tensors into exactly 1 GPU kernel launch"
    );
    batch.commit_and_wait()?;
    Ok(())
}

#[test]
fn test_should_verify_multi_tensor_adamw_parity_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    verify_90_tensor_unguarded_5_step_parity(&dev)?;
    verify_90_tensor_guarded_5_step_parity(&dev)?;
    verify_mixed_f32_bf16_5_step_parity(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_verify_multi_tensor_adamw_parity_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    verify_90_tensor_unguarded_5_step_parity(&dev)?;
    verify_90_tensor_guarded_5_step_parity(&dev)?;
    verify_mixed_f32_bf16_5_step_parity(&dev)?;
    verify_single_dispatch_count(&dev)
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_verify_multi_tensor_adamw_parity_on_cuda() -> Result<()> {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let dev = Device::new(Arc::new(cuda))?;
    verify_90_tensor_unguarded_5_step_parity(&dev)?;
    verify_90_tensor_guarded_5_step_parity(&dev)?;
    verify_mixed_f32_bf16_5_step_parity(&dev)?;
    verify_single_dispatch_count(&dev)
}

/// Before/after 90-tensor Metal wall-time benchmark comparing 90 per-tensor
/// `adamw_fp32_guarded_f32` launches vs 1 fused `multi_tensor_adamw_step` launch (and end-to-end
/// `AdamW::step`).
#[cfg(target_os = "macos")]
#[test]
#[ignore = "Metal wall-time microbenchmark; run with --ignored --nocapture"]
fn bench_metal_90_tensor_multi_tensor_adamw() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    let ops = dev.optim_fused_ops()?;

    // Realistic 90-tensor transformer/encoder parameter profile (~1.8M params total).
    let mut params = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut grads = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut ms = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut vs = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut entries = Vec::with_capacity(NUM_BENCH_TENSORS);
    let mut total_blocks = 0u32;
    let mut total_elems = 0usize;

    for i in 0..NUM_BENCH_TENSORS {
        let shape = match i % 5 {
            0 => vec![256, 256],
            1 => vec![256, 64],
            2 => vec![256],
            3 => vec![128, 128],
            _ => vec![64, 128],
        };
        let count: usize = shape.iter().product();
        total_elems += count;
        let p = Tensor::from_slice_f32(&dev, &det_vec(count, i as u64, 0.3), shape.clone())?;
        let g = Tensor::from_slice_f32(&dev, &det_vec(count, 500 + i as u64, 0.3), shape.clone())?;
        let m = Tensor::zeros(&dev, shape.clone(), DType::F32)?;
        let v = Tensor::zeros(&dev, shape, DType::F32)?;
        let block_count = count.div_ceil(MULTI_TENSOR_ADAMW_BLOCK_ELEMS) as u32;
        entries.push(MultiTensorAdamWEntry {
            param_ptr: p
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing param gpu_address")?,
            grad_ptr: g
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing grad gpu_address")?,
            m_ptr: m
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing m gpu_address")?,
            v_ptr: v
                .storage()
                .view()?
                .gpu_address()
                .ok_or("missing v gpu_address")?,
            bf16_param_ptr: 0,
            count: count as u32,
            block_offset: total_blocks,
            block_count,
            flags: 0,
            lr: 1e-3,
            weight_decay: 1e-2,
        });
        total_blocks += block_count;
        params.push(p);
        grads.push(g);
        ms.push(m);
        vs.push(v);
    }
    dev.flush()?;

    let table_bytes = MultiTensorAdamWEntry::pack_le_bytes(&entries);
    let table_pb = dev.allocator().from_slice(&table_bytes, dev.placement())?;
    let ctrl_pb = dev.allocator().alloc_zeroed(16, dev.placement())?;
    let mt_params = MultiTensorAdamWParams {
        num_tensors: NUM_BENCH_TENSORS as u32,
        total_blocks,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale: 1.0,
        bc1_inv: 1.0 / 0.1,
        bc2_inv: 1.0 / 0.001,
        use_ctrl: 0,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let warmup = 10usize;
    let iters = 100usize;

    let run_per_tensor = || -> Result<usize> {
        let mut batch = dev.backend().begin_batch()?;
        for i in 0..NUM_BENCH_TENSORS {
            let gp = OptimAdamWGuardedParams {
                count: params[i].numel() as u32,
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 1e-2,
                bc1_inv: 1.0 / 0.1,
                bc2_inv: 1.0 / 0.001,
                use_ctrl: 0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.adamw_fp32_guarded_f32(
                &mut batch,
                params[i].storage().buffer().view(),
                grads[i].storage().buffer().view(),
                ms[i].storage().buffer().view(),
                vs[i].storage().buffer().view(),
                ctrl_pb.buffer().view(),
                &gp,
            )?;
        }
        let n = batch.dispatch_count();
        batch.commit_and_wait()?;
        Ok(n)
    };

    let run_multi_tensor = || -> Result<usize> {
        let mut batch = dev.backend().begin_batch()?;
        let mut resident = Vec::with_capacity(NUM_BENCH_TENSORS * 4);
        for i in 0..NUM_BENCH_TENSORS {
            resident.push(params[i].storage().buffer().view());
            resident.push(grads[i].storage().buffer().view());
            resident.push(ms[i].storage().buffer().view());
            resident.push(vs[i].storage().buffer().view());
        }
        ops.multi_tensor_adamw_step(
            &mut batch,
            table_pb.buffer().view(),
            ctrl_pb.buffer().view(),
            &resident,
            &mt_params,
        )?;
        let n = batch.dispatch_count();
        batch.commit_and_wait()?;
        Ok(n)
    };

    for _ in 0..warmup {
        let _ = run_per_tensor()?;
        let _ = run_multi_tensor()?;
    }

    let t0 = std::time::Instant::now();
    let mut before_dispatches = 0usize;
    for _ in 0..iters {
        before_dispatches = run_per_tensor()?;
    }
    let before_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t1 = std::time::Instant::now();
    let mut after_dispatches = 0usize;
    for _ in 0..iters {
        after_dispatches = run_multi_tensor()?;
    }
    let after_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    println!(
        "Metal 90-tensor AdamW ({total_elems} elems): before={before_us:.1} us \
         ({before_dispatches} dispatches) -> after={after_us:.1} us ({after_dispatches} \
         dispatch), speedup={:.2}x",
        before_us / after_us
    );
    assert_eq!(before_dispatches, NUM_BENCH_TENSORS);
    assert_eq!(after_dispatches, 1);
    Ok(())
}
