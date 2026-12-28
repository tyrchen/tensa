//! Regression & closure tests for `clade:DES-539` universal training optimizations:
//! - Deterministic two-stage multi-SM `inner == 1` reduction across all 7 ReduceOp variants
//! - `Variable::backward()` graph release (`retain_graph = false`) vs `backward_retain_graph()`
//! - Queue-aware zero-copy in-place `AdamW` + COW isolation for EMA / aliased handles
//! - Multi-tensor `Tensor::adamw_foreach_inplace` bit-exact parity with per-tensor
//!   `adamw_step_inplace`
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_nn::{Linear, Module, Parameter};
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn check_two_stage_reduce_all_ops<B: PrimBackend>(dev: &Device<B>, cpu: &Device<CpuContext>) {
    // `reduce_len = 16_384 >= TWO_STAGE_REDUCE_MIN_LEN (8192)` with `outer = 3` exercises the
    // deterministic two-stage multi-SM kernel path across chunk boundaries.
    let outer = 3usize;
    let reduce_len = 16_384usize;
    let mut data = Vec::with_capacity(outer * reduce_len);
    for o in 0..outer {
        for r in 0..reduce_len {
            let phase = ((o * 131 + r * 17) % 997) as f32 / 997.0 - 0.5;
            data.push(phase * 2.0);
        }
    }
    // Inject deterministic ties across distinct chunks to verify smallest-index tie-breaking.
    data[100] = 5.0;
    data[5_000] = 5.0;
    data[reduce_len + 4_095] = -5.0;
    data[reduce_len + 4_096] = -5.0;

    let t_cpu = Tensor::from_slice_f32(cpu, &data, [outer, reduce_len]).expect("cpu tensor");
    let t_dev = Tensor::from_slice_f32(dev, &data, [outer, reduce_len]).expect("dev tensor");

    let sum_c = t_cpu
        .sum_dim(1, false)
        .expect("sum_c")
        .to_vec_f32()
        .unwrap();
    let sum_d = t_dev
        .sum_dim(1, false)
        .expect("sum_d")
        .to_vec_f32()
        .unwrap();
    assert!(max_diff(&sum_c, &sum_d) < 1e-2, "sum mismatch");

    let mean_c = t_cpu
        .mean_dim(1, false)
        .expect("mean_c")
        .to_vec_f32()
        .unwrap();
    let mean_d = t_dev
        .mean_dim(1, false)
        .expect("mean_d")
        .to_vec_f32()
        .unwrap();
    assert!(max_diff(&mean_c, &mean_d) < 1e-4, "mean mismatch");

    let max_c = t_cpu
        .max_dim(1, false)
        .expect("max_c")
        .to_vec_f32()
        .unwrap();
    let max_d = t_dev
        .max_dim(1, false)
        .expect("max_d")
        .to_vec_f32()
        .unwrap();
    assert!(max_diff(&max_c, &max_d) < 1e-6, "max mismatch");

    let min_c = t_cpu
        .min_dim(1, false)
        .expect("min_c")
        .to_vec_f32()
        .unwrap();
    let min_d = t_dev
        .min_dim(1, false)
        .expect("min_d")
        .to_vec_f32()
        .unwrap();
    assert!(max_diff(&min_c, &min_d) < 1e-6, "min mismatch");

    let lse_c = t_cpu
        .logsumexp(1, false)
        .expect("lse_c")
        .to_vec_f32()
        .unwrap();
    let lse_d = t_dev
        .logsumexp(1, false)
        .expect("lse_d")
        .to_vec_f32()
        .unwrap();
    assert!(max_diff(&lse_c, &lse_d) < 1e-4, "logsumexp mismatch");

    let argmax_c = t_cpu
        .argmax(1, false)
        .expect("argmax_c")
        .to_vec_i32()
        .unwrap();
    let argmax_d = t_dev
        .argmax(1, false)
        .expect("argmax_d")
        .to_vec_i32()
        .unwrap();
    assert_eq!(argmax_c, argmax_d, "argmax tie-break mismatch");
    assert_eq!(argmax_d[0], 100);

    let argmin_c = t_cpu
        .argmin(1, false)
        .expect("argmin_c")
        .to_vec_i32()
        .unwrap();
    let argmin_d = t_dev
        .argmin(1, false)
        .expect("argmin_d")
        .to_vec_i32()
        .unwrap();
    assert_eq!(argmin_c, argmin_d, "argmin tie-break mismatch");
    assert_eq!(argmin_d[1], 4_095);
}

fn check_adamw_zero_copy_foreach_and_cow<B: PrimBackend>(dev: &Device<B>) {
    // 1. Verify `Tensor::adamw_foreach_inplace` matches `adamw_step_inplace` across odd/multi-block
    //    lengths (`3, 17, 1025, 4099`).
    let sizes = [3usize, 17, 1025, 4099];
    let mut ref_p = Vec::new();
    let mut fe_p = Vec::new();
    let mut grads = Vec::new();
    let mut ref_m = Vec::new();
    let mut ref_v = Vec::new();
    let mut fe_m = Vec::new();
    let mut fe_v = Vec::new();
    for (idx, &n) in sizes.iter().enumerate() {
        let p_vals: Vec<f32> = (0..n)
            .map(|i| ((i + idx * 7) % 53) as f32 * 0.03 - 0.7)
            .collect();
        let g_vals: Vec<f32> = (0..n)
            .map(|i| ((i * 5 + idx) % 37) as f32 * 0.02 - 0.3)
            .collect();
        ref_p.push(Tensor::from_slice_f32(dev, &p_vals, [n]).unwrap());
        fe_p.push(Tensor::from_slice_f32(dev, &p_vals, [n]).unwrap());
        grads.push(Tensor::from_slice_f32(dev, &g_vals, [n]).unwrap());
        ref_m.push(Tensor::zeros(dev, [n], DType::F32).unwrap());
        ref_v.push(Tensor::zeros(dev, [n], DType::F32).unwrap());
        fe_m.push(Tensor::zeros(dev, [n], DType::F32).unwrap());
        fe_v.push(Tensor::zeros(dev, [n], DType::F32).unwrap());
    }
    for i in 0..sizes.len() {
        ref_p[i]
            .adamw_step_inplace(
                &grads[i], &ref_m[i], &ref_v[i], 1e-2, 0.9, 0.999, 1e-8, 0.01, 0.1, 0.001,
            )
            .expect("single adamw");
    }
    let items: Vec<_> = (0..sizes.len())
        .map(|i| (&fe_p[i], &grads[i], &fe_m[i], &fe_v[i]))
        .collect();
    Tensor::adamw_foreach_inplace(&items, 1e-2, 0.9, 0.999, 1e-8, 0.01, 0.1, 0.001)
        .expect("foreach adamw");
    for i in 0..sizes.len() {
        let d_p = max_diff(
            &ref_p[i].to_vec_f32().unwrap(),
            &fe_p[i].to_vec_f32().unwrap(),
        );
        let d_m = max_diff(
            &ref_m[i].to_vec_f32().unwrap(),
            &fe_m[i].to_vec_f32().unwrap(),
        );
        let d_v = max_diff(
            &ref_v[i].to_vec_f32().unwrap(),
            &fe_v[i].to_vec_f32().unwrap(),
        );
        assert!(
            d_p < 1e-6 && d_m < 1e-6 && d_v < 1e-6,
            "foreach mismatch at {i}: {d_p}/{d_m}/{d_v}"
        );
    }

    // 2. Verify `loss.backward()` releases `grad_fn` so `AdamW::step()` updates unaliased
    //    parameters in-place with zero deep copies, while an aliased EMA copy stays untouched.
    let layer = Linear::new(dev, 16, 8, true).expect("linear");
    let params: Vec<Parameter<B>> = layer.parameters();
    let ema_alias = params[0].data();
    let ema_before = ema_alias.to_vec_f32().unwrap();

    let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 1e-2, 0.01)]);
    let x =
        Variable::constant(Tensor::from_slice_f32(dev, &vec![0.25_f32; 4 * 16], [4, 16]).unwrap());
    let y = layer.forward(&x).expect("fwd");
    let loss = y.mul(&y).expect("sq").mean_all().expect("mean");
    assert!(loss.grad_fn_name().is_some());
    loss.backward().expect("bwd");
    assert!(
        loss.grad_fn_name().is_none(),
        "default backward() must release grad_fn (retain_graph=false)"
    );
    // Unaliased bias parameter (`params[1]`) must have no external aliases beyond `Parameter`
    // (`exclusive_storage_refs`) + local handle even before `dev.flush()`, proving zero-copy
    // in-place AdamW eligibility.
    let bias_ptr_before = params[1].data().storage_ptr_id();
    let weight_ptr_before = params[0].data().storage_ptr_id();
    assert!(
        params[1].data().storage_external_strong_count() <= 1 + params[1].exclusive_storage_refs(),
        "unaliased parameter should not hold extra external refs after backward()"
    );
    opt.step().expect("step");

    // Unaliased `params[1]` MUST reuse the exact same backing storage (true zero-copy in-place!).
    assert_eq!(
        bias_ptr_before,
        params[1].data().storage_ptr_id(),
        "unaliased parameter unexpectedly triggered deep_copy instead of in-place AdamW!"
    );

    // Aliased `params[0]` MUST COW to a new buffer and keep `ema_alias` bit-exact unchanged!
    assert_ne!(
        weight_ptr_before,
        params[0].data().storage_ptr_id(),
        "aliased EMA parameter failed to copy-on-write!"
    );
    assert_eq!(
        ema_before,
        ema_alias.to_vec_f32().unwrap(),
        "aliased EMA tensor was corrupted by in-place AdamW!"
    );

    // 3. Verify `backward_retain_graph()` preserves `grad_fn` AND forces COW on `opt.step()` so the
    //    retained autograd graph is never mutated in place before a second backward pass.
    opt.zero_grad();
    let y2 = layer.forward(&x).expect("fwd2");
    let loss2 = y2.mul(&y2).expect("sq2").mean_all().expect("mean2");
    loss2.backward_retain_graph().expect("bwd_retain_1");
    assert!(loss2.grad_fn_name().is_some());
    let bias_ptr_retained = params[1].data().storage_ptr_id();
    opt.step().expect("step_under_retained_graph");
    assert_ne!(
        bias_ptr_retained,
        params[1].data().storage_ptr_id(),
        "retained autograd graph must force COW rather than mutating parameter storage in place!"
    );
    loss2.backward().expect("bwd_retain_2");
    assert!(loss2.grad_fn_name().is_none());
}

#[test]
fn test_blackwell_opt_closure_cpu() {
    let cpu = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    check_two_stage_reduce_all_ops(&cpu, &cpu);
    check_adamw_zero_copy_foreach_and_cow(&cpu);
}

#[cfg(target_os = "macos")]
#[test]
fn test_blackwell_opt_closure_metal() {
    let cpu = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let metal =
        Device::new(Arc::new(tensa_metal::MetalContext::new().expect("metal"))).expect("dev");
    check_two_stage_reduce_all_ops(&metal, &cpu);
    check_adamw_zero_copy_foreach_and_cow(&metal);
}

#[cfg(feature = "cuda")]
#[test]
fn test_blackwell_opt_closure_cuda() {
    let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0) else {
        // CPU-only CI runners compile with `--features cuda` without a physical GPU.
        return;
    };
    let cpu = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let cuda = Device::new(Arc::new(ctx)).expect("dev");
    check_two_stage_reduce_all_ops(&cuda, &cpu);
    check_adamw_zero_copy_foreach_and_cow(&cuda);
}
