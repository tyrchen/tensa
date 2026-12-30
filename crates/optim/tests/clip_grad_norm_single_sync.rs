//! Single-sync and cached-pipeline tests for `clip_grad_norm` across CPU and Metal
//! (`clade:IDEA-666`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_core::{DType, thread_d2h_sync_snapshot};
use tensa_cpu::CpuContext;
use tensa_nn::Parameter;
use tensa_optim::clip_grad_norm;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn check_clip_grad_norm_50_params<B: PrimBackend>(
    dev: &Device<B>,
    assert_single_sync: bool,
) -> Result<()> {
    // 50 heterogeneous parameters including F32, BF16, and a None-grad parameter.
    let mut params = Vec::with_capacity(50);
    let mut expected_sq = 0.0_f64;
    for i in 0..50usize {
        let len = 16 + (i % 7) * 8;
        let p = Parameter::new(Tensor::zeros(dev, [len], DType::F32)?);
        if i % 10 != 9 {
            let vals: Vec<f32> = (0..len)
                .map(|j| (((i * 31 + j) as f32) * 0.13).sin() * 2.0)
                .collect();
            let g_f32 = Tensor::from_slice_f32(dev, &vals, [len])?;
            let g = if i % 5 == 0 {
                let bf = g_f32.to_dtype(DType::BF16)?;
                for v in bf.to_dtype(DType::F32)?.to_vec_f32()? {
                    expected_sq += f64::from(v) * f64::from(v);
                }
                bf
            } else {
                for &v in &vals {
                    expected_sq += f64::from(v) * f64::from(v);
                }
                g_f32
            };
            p.var().set_grad(Some(g));
        }
        params.push(p);
    }

    // Warm the cached optim_fused_ops once on device.
    let ops_a = dev.optim_fused_ops()?;
    let ops_b = dev.optim_fused_ops()?;
    assert!(Arc::ptr_eq(&ops_a, &ops_b));

    dev.flush()?;
    let syncs_before = thread_d2h_sync_snapshot().d2h_calls;
    let max_norm = 3.5_f32;
    let got_norm = clip_grad_norm(&params, max_norm)?;
    let syncs_after = thread_d2h_sync_snapshot().d2h_calls;

    let expected_norm = expected_sq.sqrt() as f32;
    assert!(
        (got_norm - expected_norm).abs() < 1e-3,
        "pre-clip norm mismatch: got={got_norm}, exp={expected_norm}"
    );
    if assert_single_sync {
        assert_eq!(
            syncs_after - syncs_before,
            1,
            "clip_grad_norm across 50 params must perform exactly 1 D2H sync"
        );
    }

    // Verify post-clip global L2 norm equals max_norm.
    let mut post_sq = 0.0_f64;
    for p in &params {
        if let Some(g) = p.grad() {
            for v in g.to_dtype(DType::F32)?.to_vec_f32()? {
                post_sq += f64::from(v) * f64::from(v);
            }
        }
    }
    let post_norm = post_sq.sqrt() as f32;
    assert!(
        (post_norm - max_norm).abs() < 1e-2,
        "post-clip norm mismatch: got={post_norm}, max_norm={max_norm}"
    );

    // Calling again with large max_norm should leave grads unchanged.
    let unchanged_norm = clip_grad_norm(&params, 100.0)?;
    assert!((unchanged_norm - post_norm).abs() < 1e-3);

    // Empty / None / NaN / Inf edge cases.
    assert_eq!(clip_grad_norm::<B>(&[], 1.0)?, 0.0);
    let p_nan = Parameter::new(Tensor::zeros(dev, [4], DType::F32)?);
    p_nan.var().set_grad(Some(Tensor::from_slice_f32(
        dev,
        &[1.0, f32::NAN, 2.0, 3.0],
        [4],
    )?));
    assert!(clip_grad_norm(&[p_nan], 1.0)?.is_nan());

    let p_inf = Parameter::new(Tensor::zeros(dev, [4], DType::F32)?);
    p_inf.var().set_grad(Some(Tensor::from_slice_f32(
        dev,
        &[1.0, f32::INFINITY, 2.0, 3.0],
        [4],
    )?));
    assert!(clip_grad_norm(&[p_inf], 1.0)?.is_infinite());

    Ok(())
}

#[test]
fn test_should_clip_grad_norm_50_params_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_clip_grad_norm_50_params(&dev, false)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_clip_grad_norm_50_params_single_sync_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_clip_grad_norm_50_params(&dev, true)
}
