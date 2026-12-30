//! Integration tests for configurable [`CachingAllocator`] cache caps and fused Half-Split
//! (NeoX) RoPE across CPU and Metal (`clade:IDEA-666`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_core::{DType, DeviceKind, Placement};
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, MAX_CACHE_MB_ENV, Tensor, default_max_cached_bytes, size_class_bytes};

fn naive_rope_half_split_ref(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    shape: [usize; 4],
    backward: bool,
) -> Vec<f32> {
    let [b, s, h, d] = shape;
    let half = d / 2;
    let sign = if backward { -1.0_f32 } else { 1.0_f32 };
    let mut out = vec![0.0_f32; b * s * h * d];
    for bi in 0..b {
        for si in 0..s {
            for hi in 0..h {
                let base = ((bi * s + si) * h + hi) * d;
                for k in 0..half {
                    let x0 = x[base + k];
                    let x1 = x[base + half + k];
                    let c = cos[si * half + k];
                    let sv = sin[si * half + k] * sign;
                    out[base + k] = x0 * c - x1 * sv;
                    out[base + half + k] = x1 * c + x0 * sv;
                }
            }
        }
    }
    out
}

fn check_rope_half_split_backend<B: tensa_tensor::PrimBackend>(dev: &Device<B>) -> Result<()> {
    let (b, s, h, d) = (2, 13, 5, 16);
    let half = d / 2;
    let x_vals: Vec<f32> = (0..(b * s * h * d))
        .map(|i| ((i as f32) * 0.17 - 0.3).sin())
        .collect();
    let mut cos_v = Vec::with_capacity(s * half);
    let mut sin_v = Vec::with_capacity(s * half);
    for pos in 0..s {
        for k in 0..half {
            let ang = (pos as f32) * (k as f32 + 1.0) * 0.19;
            cos_v.push(ang.cos());
            sin_v.push(ang.sin());
        }
    }

    let x = Tensor::from_slice_f32(dev, &x_vals, [b, s, h, d])?;
    let cos = Tensor::from_slice_f32(dev, &cos_v, [s, half])?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [s, half])?;

    let y_fwd = x.rope_half_split_bshd(&cos, &sin, false)?.to_vec_f32()?;
    let ref_fwd = naive_rope_half_split_ref(&x_vals, &cos_v, &sin_v, [b, s, h, d], false);
    for (i, (&got, &exp)) in y_fwd.iter().zip(&ref_fwd).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "fwd mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // Inverse rotation (backward = true) must exactly invert forward rotation.
    let x_rec = Tensor::from_slice_f32(dev, &y_fwd, [b, s, h, d])?
        .rope_half_split_bshd(&cos, &sin, true)?
        .to_vec_f32()?;
    for (i, (&got, &exp)) in x_rec.iter().zip(&x_vals).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "inverse roundtrip mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // BF16 upcast path must work cleanly and stay close to F32 reference.
    let x_bf16 = x.to_dtype(DType::BF16)?;
    let y_bf16 = x_bf16
        .rope_half_split_bshd(&cos, &sin, false)?
        .to_vec_f32()?;
    for (i, (&got, &exp)) in y_bf16.iter().zip(&ref_fwd).enumerate() {
        assert!(
            (got - exp).abs() < 2e-2,
            "bf16 fwd mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // Reject odd head dim and mismatched cos/sin shapes.
    let x_odd = Tensor::zeros(dev, [1, 2, 1, 7], DType::F32)?;
    assert!(x_odd.rope_half_split_bshd(&cos, &sin, false).is_err());
    let bad_cos = Tensor::zeros(dev, [s + 1, half], DType::F32)?;
    assert!(x.rope_half_split_bshd(&bad_cos, &sin, false).is_err());
    Ok(())
}

#[test]
fn test_should_match_half_split_rope_reference_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_rope_half_split_backend(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_half_split_rope_reference_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_rope_half_split_backend(&dev)
}

fn check_allocator_cap_backend<B: tensa_tensor::PrimBackend>(
    dev: &Device<B>,
    kind: DeviceKind,
) -> Result<()> {
    if std::env::var(MAX_CACHE_MB_ENV).is_err() {
        assert_eq!(dev.max_cached_bytes(), default_max_cached_bytes(kind));
    }
    // Simulate variable-length sequence buffer churn across 6 distinct buckets.
    let sizes = [
        256 * 1024,
        384 * 1024,
        512 * 1024,
        640 * 1024,
        768 * 1024,
        1024 * 1024,
    ];
    let total_buckets: usize = sizes.iter().map(|&sz| size_class_bytes(sz)).sum();

    // Tight cap (1 MiB) forces evictions and misses across variable-length cycles.
    dev.trim_cache();
    dev.set_max_cached_bytes(1024 * 1024);
    let misses_before_tight = dev.allocator_stats().cache_misses;
    for _ in 0..3 {
        let mut live = Vec::new();
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
        drop(live);
    }
    let tight_misses = dev.allocator_stats().cache_misses - misses_before_tight;
    assert!(
        tight_misses > sizes.len() as u64,
        "tight cap should miss across rounds, got {tight_misses}"
    );

    // Spacious cap retains all 6 buckets: warm round misses once, subsequent rounds hit 100%.
    dev.trim_cache();
    dev.set_max_cached_bytes(total_buckets * 2);
    let mut warm = Vec::new();
    for &sz in &sizes {
        warm.push(dev.allocator().alloc(sz, Placement::Host)?);
    }
    drop(warm);
    let hits_before = dev.allocator_stats().cache_hits;
    let misses_before = dev.allocator_stats().cache_misses;
    for _ in 0..3 {
        let mut live = Vec::new();
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
        drop(live);
    }
    let stats_after = dev.allocator_stats();
    assert_eq!(stats_after.cache_misses, misses_before);
    assert_eq!(
        stats_after.cache_hits,
        hits_before + (sizes.len() * 3) as u64
    );

    // Lowering cap evicts immediately and leaves zero live leaks.
    dev.set_max_cached_bytes(0);
    let final_stats = dev.allocator_stats();
    assert_eq!(final_stats.cached_bytes, 0);
    assert_eq!(final_stats.live_bytes, 0);
    Ok(())
}

#[test]
fn test_should_use_default_and_dynamic_cap_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_allocator_cap_backend(&dev, DeviceKind::Cpu)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_use_4gib_default_and_dynamic_cap_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_allocator_cap_backend(&dev, DeviceKind::Metal)
}
