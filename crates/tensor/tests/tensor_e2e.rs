//! Domain D12 E2E tests for `tensa-tensor` (`clade:VP-50`).
//!
//! 65 strictly orthogonal, deterministic, zero-network tests covering:
//! - Creation, Philox-4x32-10 RNG determinism/divergence/replay, CPU vs Metal bit-exact RNG
//! - Non-contiguous views & layout algebra (operations on strided/offset/broadcast views matching
//!   contiguous references across F32/BF16/F16/I32)
//! - Elementwise unary/binary/comparison/where/masked_fill ops & large parallel thresholds
//! - Reductions (`sum`, `mean`, `max`, `min`, `logsumexp`, `argmax`, `argmin`, `var`, `std`,
//!   `softmax`, `log_softmax`, `causal_softmax`, `cumsum`, `topk`) across 1D/2D/3D/4D axes
//! - Indexing (`index_select`, `gather`, `index_add`) + OOB safety + shape/dtype rejections + VJP
//! - DType cast chains (`F32 <-> F16 <-> BF16`), precision/range bounds, Safetensors roundtrip &
//!   corrupt/truncated rejection, MLX affine & FP8 quantization roundtrip
//! - Linear algebra (`matmul`, `bmm`, `matmul_add_inplace`, `linear_nt_bias_gelu`, `einsum`,
//!   `cholesky`, `solve`, `im2col`/`col2im`), fused super-ops (`RMSNorm`, `LayerNorm`, `SwiGLU`,
//!   `adaLN`, `AdamW`, `SDPA`), and spectral transforms (`rfft`/`irfft`/`stft`/`istft`)
//! - `CachingAllocator` size-class/placement isolation/eviction, `ResourceLifecycle` zero-leak,
//!   lazy GPU batch queue (>256 op auto-flush & hazards), and comprehensive CPU vs Metal parity.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs,
    path::PathBuf,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Result, ensure};
use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::{
    ARENA_ALIGN, Backend, DType, Placement, ResourceLifecycle, dequantize_f8e4m3_to_f32,
    dequantize_mlx_affine_f32, quantize_bf16_mlx_affine, quantize_f32_to_f8e4m3_per_tensor,
};
use tensa_cpu::CpuContext;
#[cfg(target_os = "macos")]
use tensa_metal::MetalContext;
use tensa_tensor::{
    CachingAllocator, Device, Layout, PhiloxState, PrimBackend, Shape, Tensor, TensorError,
    philox_normal4, philox_uniform4, philox4x32_10, size_class_bytes, u32_to_uniform_open0_closed1,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const FP32_RELAXED: ParityTolerance = ParityTolerance {
    max_abs_err: 5e-4,
    min_cosine_sim: 0.999_9,
    max_relative_l2: Some(5e-4),
};

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!(
            "tensa_tensor_e2e_{tag}_{}_{}.safetensors",
            std::process::id(),
            id
        )))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn shared_cpu_dev() -> Result<&'static Device<CpuContext>> {
    static DEV: OnceLock<std::result::Result<Device<CpuContext>, String>> = OnceLock::new();
    match DEV.get_or_init(|| Device::new(Arc::new(CpuContext::new())).map_err(|e| e.to_string())) {
        Ok(d) => Ok(d),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

fn fresh_cpu_dev() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn shared_metal_ctx() -> Result<Arc<MetalContext>> {
    static CTX: OnceLock<std::result::Result<Arc<MetalContext>, String>> = OnceLock::new();
    match CTX.get_or_init(|| MetalContext::new().map(Arc::new).map_err(|e| e.to_string())) {
        Ok(c) => Ok(Arc::clone(c)),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

#[cfg(target_os = "macos")]
fn fresh_metal_dev() -> Result<Device<MetalContext>> {
    Ok(Device::new(shared_metal_ctx()?)?)
}

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

// ================================================================================================
// Section A: Creation, Deterministic RNG & Philox State (Tests 1-8)
// ================================================================================================

#[test]
fn test_creation_zeros_ones_full_likes_and_dtypes() -> Result<()> {
    let dev = shared_cpu_dev()?;

    for dt in [DType::F32, DType::BF16, DType::F16] {
        let z = Tensor::zeros(dev, [2, 3], dt)?;
        ensure!(z.dtype() == dt && z.dims() == [2, 3] && z.numel() == 6);
        ensure!(z.to_vec_f32()?.iter().all(|&v| v == 0.0));

        let o = Tensor::ones(dev, [2, 3], dt)?;
        ensure!(o.dtype() == dt);
        ensure!(o.to_vec_f32()?.iter().all(|&v| v == 1.0));

        let zl = o.zeros_like()?;
        ensure!(zl.dtype() == dt && zl.dims() == [2, 3]);
        ensure!(zl.to_vec_f32()?.iter().all(|&v| v == 0.0));

        let ol = z.ones_like()?;
        ensure!(ol.dtype() == dt && ol.dims() == [2, 3]);
        ensure!(ol.to_vec_f32()?.iter().all(|&v| v == 1.0));
    }

    let z_i32 = Tensor::zeros(dev, [4], DType::I32)?;
    ensure!(z_i32.to_vec_i32()? == [0, 0, 0, 0]);

    // 0D scalar & empty zero-numel tensor
    let scalar = Tensor::full(dev, Shape::scalar(), -3.25)?;
    ensure!(scalar.rank() == 0 && scalar.numel() == 1);
    ensure!((scalar.item_f32()? - (-3.25)).abs() < 1e-6);

    let empty = Tensor::zeros(dev, [0, 4], DType::F32)?;
    ensure!(empty.numel() == 0 && empty.to_vec_f32()?.is_empty());

    // item_f32 on non-scalar must fail
    let vec2 = Tensor::full(dev, [2], 1.0)?;
    ensure!(matches!(vec2.item_f32(), Err(TensorError::Shape(_))));
    ensure!(matches!(empty.item_f32(), Err(TensorError::Shape(_))));
    Ok(())
}

#[test]
fn test_creation_arange_positive_negative_step_and_invalid_step_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;

    let pos = Tensor::arange(dev, 1.0, 5.0, 1.5)?;
    assert_parity(
        "arange_pos",
        &pos.to_vec_f32()?,
        &[1.0, 2.5, 4.0],
        ParityTolerance::FP32_STRICT,
    )?;

    let neg = Tensor::arange(dev, 5.0, 1.0, -1.5)?;
    assert_parity(
        "arange_neg",
        &neg.to_vec_f32()?,
        &[5.0, 3.5, 2.0],
        ParityTolerance::FP32_STRICT,
    )?;

    let empty = Tensor::arange(dev, 5.0, 1.0, 1.0)?;
    ensure!(empty.dims() == [0] && empty.numel() == 0);

    for bad_step in [0.0_f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        ensure!(matches!(
            Tensor::arange(dev, 0.0, 10.0, bad_step),
            Err(TensorError::InvalidArg(_))
        ));
    }
    Ok(())
}

#[test]
fn test_creation_linspace_and_eye_edge_cases() -> Result<()> {
    let dev = shared_cpu_dev()?;

    ensure!(Tensor::linspace(dev, 0.0, 10.0, 0)?.dims() == [0]);
    ensure!(Tensor::linspace(dev, 3.5, 9.0, 1)?.to_vec_f32()? == [3.5]);
    assert_parity(
        "linspace_dec",
        &Tensor::linspace(dev, 5.0, -5.0, 5)?.to_vec_f32()?,
        &[5.0, 2.5, 0.0, -2.5, -5.0],
        ParityTolerance::FP32_STRICT,
    )?;

    ensure!(Tensor::eye(dev, 0)?.dims() == [0, 0]);
    ensure!(Tensor::eye(dev, 1)?.to_vec_f32()? == [1.0]);
    let eye4 = Tensor::eye(dev, 4)?.to_vec_f32()?;
    for r in 0..4 {
        for c in 0..4 {
            ensure!(eye4[r * 4 + c] == if r == c { 1.0 } else { 0.0 });
        }
    }
    Ok(())
}

#[test]
fn test_from_slice_shape_mismatch_and_from_storage_undersized_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;

    ensure!(matches!(
        Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [2, 2]),
        Err(TensorError::Shape(_))
    ));
    ensure!(matches!(
        Tensor::from_slice_i32(dev, &[1, 2], [3]),
        Err(TensorError::Shape(_))
    ));
    ensure!(matches!(
        Tensor::from_slice_bf16(dev, &[bf16::ONE], [2]),
        Err(TensorError::Shape(_))
    ));
    ensure!(matches!(
        Tensor::from_slice_f16(dev, &[f16::ONE, f16::ZERO], [3]),
        Err(TensorError::Shape(_))
    ));

    let tiny = Arc::new(dev.allocator().alloc(8, dev.placement())?);
    ensure!(matches!(
        Tensor::from_storage(dev.clone(), tiny, Layout::contiguous([4]), DType::F32),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_manual_seed_determinism_and_seed_divergence() -> Result<()> {
    let dev = fresh_cpu_dev()?;

    dev.manual_seed(0x1234_5678);
    let a1 = Tensor::rand(&dev, [33])?.to_vec_f32()?;
    let n1 = Tensor::randn(&dev, [33])?.to_vec_f32()?;
    let off_after_first = dev.rng_state().offset;
    ensure!(off_after_first == 18); // ceil(33/4) + ceil(33/4) = 9 + 9

    dev.manual_seed(0x1234_5678);
    let a2 = Tensor::rand(&dev, [33])?.to_vec_f32()?;
    let n2 = Tensor::randn(&dev, [33])?.to_vec_f32()?;
    ensure!(a1 == a2, "same seed must reproduce bit-exact rand stream");
    ensure!(n1 == n2, "same seed must reproduce bit-exact randn stream");

    dev.manual_seed(0x1234_5679);
    let b1 = Tensor::rand(&dev, [33])?.to_vec_f32()?;
    let m1 = Tensor::randn(&dev, [33])?.to_vec_f32()?;
    ensure!(a1 != b1, "different seeds must diverge on rand");
    ensure!(n1 != m1, "different seeds must diverge on randn");
    Ok(())
}

#[test]
fn test_rng_state_save_restore_and_explicit_state_replay() -> Result<()> {
    let dev = fresh_cpu_dev()?;
    dev.manual_seed(777);
    let _warmup = Tensor::rand(&dev, [11])?;
    let snap = dev.rng_state();

    let u1 = Tensor::rand_range(&dev, [25], -2.0, 5.0)?.to_vec_f32()?;
    ensure!(u1.iter().all(|&x| (-2.0..=5.0).contains(&x)));
    let (mask1, mask_state) = Tensor::dropout_mask(&dev, [40], 0.25)?;
    let g1 = Tensor::randn_scaled(&dev, [2000], 3.0, 0.5)?.to_vec_f32()?;

    let mean: f64 = g1.iter().map(|&x| f64::from(x)).sum::<f64>() / g1.len() as f64;
    let var: f64 = g1
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / g1.len() as f64;
    ensure!((mean - 3.0).abs() < 0.08, "randn_scaled mean drift: {mean}");
    ensure!(
        (var.sqrt() - 0.5).abs() < 0.06,
        "randn_scaled std drift: {}",
        var.sqrt()
    );

    // Restore snapshot -> exact replay of entire multi-draw sequence
    dev.set_rng_state(snap);
    let u2 = Tensor::rand_range(&dev, [25], -2.0, 5.0)?.to_vec_f32()?;
    let (mask2, mask_state2) = Tensor::dropout_mask(&dev, [40], 0.25)?;
    let g2 = Tensor::randn_scaled(&dev, [2000], 3.0, 0.5)?.to_vec_f32()?;
    ensure!(u1 == u2 && g1 == g2 && mask_state == mask_state2);
    ensure!(mask1.to_vec_f32()? == mask2.to_vec_f32()?);

    // Direct explicit-state replay
    let mask3 = Tensor::dropout_mask_with_state(&dev, [40], 0.25, mask_state)?;
    ensure!(mask1.to_vec_f32()? == mask3.to_vec_f32()?);

    // Invalid drop_prob rejection
    for bad in [-0.01_f32, 1.0, 1.5, f32::NAN] {
        ensure!(matches!(
            Tensor::dropout_mask(&dev, [8], bad),
            Err(TensorError::InvalidArg(_))
        ));
    }
    Ok(())
}

#[test]
fn test_philox_low_level_stream_uniformity_and_box_muller_moments() -> Result<()> {
    // Strictly positive open-0 closed-1 mapping at extreme u32 boundaries
    let lo = u32_to_uniform_open0_closed1(0);
    let hi = u32_to_uniform_open0_closed1(u32::MAX);
    ensure!(lo > 0.0 && lo < 1e-6);
    ensure!(hi > 0.999_999 && hi <= 1.0);

    let w_a = philox4x32_10(42, 0);
    let w_b = philox4x32_10(42, 1);
    ensure!(w_a != w_b);

    let u4 = philox_uniform4(42, 7, -10.0, 10.0);
    ensure!(u4.iter().all(|&x| (-10.0..=10.0).contains(&x)));

    let n4 = philox_normal4(42, 7, 1.0, 2.0);
    ensure!(n4.iter().all(|x| x.is_finite()));

    let mut st = PhiloxState::new(99);
    let s0 = st.reserve(5);
    ensure!(
        s0 == PhiloxState {
            seed: 99,
            offset: 0
        }
    );
    ensure!(st.offset == 2); // ceil(5 / 4) = 2
    let s1 = st.reserve(0);
    ensure!(s1.offset == 2 && st.offset == 2);
    Ok(())
}

#[test]
fn test_rng_cpu_metal_bit_exact_and_statistical_parity() -> Result<()> {
    let cpu = fresh_cpu_dev()?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        for &len in &[1_usize, 3, 5, 17, 1023] {
            let seed = 0xDEAD_BEEF_0000_0000_u64 + len as u64;
            cpu.manual_seed(seed);
            mtl.manual_seed(seed);

            // Unit-range [0, 1] rand and dropout_mask must be bit-exact between CPU and Metal
            let u01_c = Tensor::rand(&cpu, [len])?.to_vec_f32()?;
            let u01_m = Tensor::rand(&mtl, [len])?.to_vec_f32()?;
            ensure!(u01_c == u01_m, "rand len={len} CPU vs Metal mismatch");

            // Non-zero-offset rand_range(-3.5, 7.25) may differ by ~1 ULP of `u * span` due to
            // MSL FMA contraction vs Rust non-FMA `low + u * span` (documented production finding)
            let uc = Tensor::rand_range(&cpu, [len], -3.5, 7.25)?.to_vec_f32()?;
            let um = Tensor::rand_range(&mtl, [len], -3.5, 7.25)?.to_vec_f32()?;
            assert_parity(
                &format!("rand_range_{len}"),
                &um,
                &uc,
                ParityTolerance::FP32_STRICT,
            )?;

            let (dc, sc) = Tensor::dropout_mask(&cpu, [len], 0.35)?;
            let (dm, sm) = Tensor::dropout_mask(&mtl, [len], 0.35)?;
            ensure!(sc == sm);
            ensure!(
                dc.to_vec_f32()? == dm.to_vec_f32()?,
                "dropout_mask len={len} CPU vs Metal mismatch"
            );

            let nc = Tensor::randn_scaled(&cpu, [len], 2.0, 0.5)?.to_vec_f32()?;
            let nm = Tensor::randn_scaled(&mtl, [len], 2.0, 0.5)?.to_vec_f32()?;
            assert_parity(
                &format!("randn_scaled_{len}"),
                &nm,
                &nc,
                ParityTolerance::FP32_STRICT,
            )?;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        cpu.manual_seed(42);
        let u = Tensor::rand_range(&cpu, [17], -3.5, 7.25)?.to_vec_f32()?;
        ensure!(u.iter().all(|&x| (-3.5..=7.25).contains(&x)));
    }
    Ok(())
}

// ================================================================================================
// Section B: Non-Contiguous Views & Layout Algebra (Tests 9-20)
// ================================================================================================

#[test]
fn test_layout_shape_broadcast_and_normalize_dim_boundaries() -> Result<()> {
    ensure!(Shape::broadcast(&[], &[2, 3])?.dims() == [2, 3]);
    ensure!(Shape::broadcast(&[1, 5, 1], &[4, 1, 7])?.dims() == [4, 5, 7]);
    ensure!(
        Shape::broadcast(&[2, 1, 1, 1, 1, 1, 1, 3], &[1, 2, 1, 1, 1, 1, 4, 1])?.dims()
            == [2, 2, 1, 1, 1, 1, 4, 3]
    );
    ensure!(matches!(
        Shape::broadcast(&[2, 3], &[2, 4]),
        Err(TensorError::Shape(_))
    ));

    let s = Shape::new([2, 3, 4]);
    ensure!(s.normalize_dim(0)? == 0);
    ensure!(s.normalize_dim(-1)? == 2);
    ensure!(s.normalize_dim(-3)? == 0);
    ensure!(matches!(
        s.normalize_dim(3),
        Err(TensorError::DimOutOfRange { dim: 3, rank: 3 })
    ));
    ensure!(matches!(
        s.normalize_dim(-4),
        Err(TensorError::DimOutOfRange { dim: -4, rank: 3 })
    ));
    ensure!(matches!(
        Layout::from_parts(s, vec![1, 2], 0),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_view_vs_reshape_on_non_contiguous_and_numel_mismatch() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 12.0, 1.0)?.reshape([3, 4])?;

    let v = x.view([2, 6])?;
    ensure!(v.is_contiguous() && v.dims() == [2, 6]);
    ensure!(Arc::ptr_eq(x.storage(), v.storage()));

    let xt = x.t()?;
    ensure!(!xt.is_contiguous());
    ensure!(matches!(xt.view([12]), Err(TensorError::Shape(_))));

    // reshape materializes transparently on non-contiguous views
    let r = xt.reshape([2, 6])?;
    ensure!(r.is_contiguous() && r.dims() == [2, 6]);
    ensure!(r.to_vec_f32()?[..4] == [0.0, 4.0, 8.0, 1.0]);

    ensure!(matches!(x.view([5, 5]), Err(TensorError::Shape(_))));
    ensure!(matches!(xt.reshape([5, 5]), Err(TensorError::Shape(_))));
    Ok(())
}

#[test]
fn test_transpose_t_permute_and_invalid_permutation_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 24.0, 1.0)?.reshape([2, 3, 4])?;
    ensure!(matches!(x.t(), Err(TensorError::Shape(_))));

    let y4 = x.reshape([2, 1, 3, 4])?;
    let t = y4.transpose(-1, -3)?;
    ensure!(t.dims() == [2, 4, 3, 1]);

    let p = y4.permute(&[2, 0, 3, 1])?;
    ensure!(p.dims() == [3, 2, 4, 1] && !p.is_contiguous());
    // Inverse permutation recovers original order bit-identically
    let inv = p.permute(&[1, 3, 0, 2])?;
    ensure!(inv.dims() == [2, 1, 3, 4]);
    ensure!(inv.to_vec_f32()? == y4.to_vec_f32()?);

    // Invalid permutations rejected
    ensure!(matches!(p.permute(&[0, 1, 2]), Err(TensorError::Shape(_))));
    ensure!(matches!(
        p.permute(&[0, 0, 2, 3]),
        Err(TensorError::Shape(_))
    ));
    ensure!(matches!(
        p.permute(&[0, 1, 2, 4]),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_narrow_offset_chaining_and_oob_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 60.0, 1.0)?.reshape([3, 4, 5])?;

    // Chain narrow on all 3 axes -> non-zero offset_elems
    let sub = x.narrow(0, 1, 2)?.narrow(1, 1, 2)?.narrow(2, 2, 3)?;
    ensure!(sub.dims() == [2, 2, 3]);
    ensure!(sub.layout().offset_elems() == 20 + 5 + 2);
    ensure!(!sub.is_contiguous());

    let mut expected = Vec::new();
    for i in 1..3 {
        for j in 1..3 {
            for k in 2..5 {
                expected.push((i * 20 + j * 5 + k) as f32);
            }
        }
    }
    ensure!(sub.contiguous()?.to_vec_f32()? == expected);

    ensure!(matches!(x.narrow(2, 4, 2), Err(TensorError::Shape(_))));
    ensure!(matches!(
        x.narrow(2, usize::MAX, 1),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_squeeze_unsqueeze_and_flatten_boundaries() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 6.0, 1.0)?.reshape([2, 3])?;

    let u0 = x.unsqueeze(0)?;
    ensure!(u0.dims() == [1, 2, 3]);
    let u_neg = x.unsqueeze(-1)?;
    ensure!(u_neg.dims() == [2, 3, 1]);
    let u_first = x.unsqueeze(-3)?;
    ensure!(u_first.dims() == [1, 2, 3]);
    ensure!(matches!(
        x.unsqueeze(3),
        Err(TensorError::DimOutOfRange { .. })
    ));
    ensure!(matches!(
        x.unsqueeze(-4),
        Err(TensorError::DimOutOfRange { .. })
    ));

    let sq_all = u0.unsqueeze(-1)?.squeeze(None)?;
    ensure!(sq_all.dims() == [2, 3]);
    ensure!(matches!(
        sq_all.squeeze(Some(0)),
        Err(TensorError::Shape(_))
    ));

    // Squeezing [1, 1] produces 0D scalar []
    let one_by_one = Tensor::full(dev, [1, 1], 7.0)?;
    let s0 = one_by_one.squeeze(None)?;
    ensure!(s0.rank() == 0 && s0.item_f32()? == 7.0);

    // flatten
    let t4 = Tensor::zeros(dev, [2, 3, 4, 5], DType::F32)?;
    ensure!(t4.flatten(1, 2)?.dims() == [2, 12, 5]);
    ensure!(t4.flatten(-2, -1)?.dims() == [2, 3, 20]);
    ensure!(matches!(t4.flatten(2, 1), Err(TensorError::Shape(_))));
    Ok(())
}

#[test]
fn test_split_chunk_cat_stack_roundtrip_and_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 35.0, 1.0)?.reshape([5, 7])?;

    // Uneven split along dim 1: 7 -> [3, 3, 1]
    let parts = x.split(3, 1)?;
    ensure!(parts.len() == 3);
    ensure!(parts[0].dims() == [5, 3] && parts[1].dims() == [5, 3] && parts[2].dims() == [5, 1]);
    let refs: Vec<&Tensor<CpuContext>> = parts.iter().collect();
    let recat = Tensor::cat(&refs, -1)?;
    ensure!(recat.to_vec_f32()? == x.to_vec_f32()?);

    // chunk with chunks > dim_size returns dim_size chunks of size 1
    let c = x.chunk(10, 0)?;
    ensure!(c.len() == 5 && c.iter().all(|t| t.dims() == [1, 7]));

    // stack along dim 1
    let a = Tensor::full(dev, [2, 3], 1.0)?;
    let b = Tensor::full(dev, [2, 3], 2.0)?;
    let st = Tensor::stack(&[&a, &b], 1)?;
    ensure!(st.dims() == [2, 2, 3]);
    ensure!(st.to_vec_f32()? == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);

    // Error paths
    ensure!(matches!(x.split(0, 0), Err(TensorError::InvalidArg(_))));
    ensure!(matches!(x.chunk(0, 0), Err(TensorError::InvalidArg(_))));
    ensure!(matches!(
        Tensor::<CpuContext>::cat(&[], 0),
        Err(TensorError::InvalidArg(_))
    ));
    let bf = a.to_dtype(DType::BF16)?;
    ensure!(matches!(
        Tensor::cat(&[&a, &bf], 0),
        Err(TensorError::DType { .. })
    ));
    let wrong_shape = Tensor::full(dev, [2, 4], 1.0)?;
    ensure!(matches!(
        Tensor::cat(&[&a, &wrong_shape], 0),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_expand_broadcast_to_zero_stride_and_rank_mismatch_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let row = Tensor::from_slice_f32(dev, &[10.0, 20.0, 30.0], [1, 3])?;
    let expanded = row.broadcast_to(&[2, 4, 3])?;

    ensure!(expanded.dims() == [2, 4, 3]);
    ensure!(expanded.layout().strides() == [0, 0, 1]);
    ensure!(Arc::ptr_eq(row.storage(), expanded.storage()));
    ensure!(!expanded.is_contiguous());

    let mat = expanded.contiguous()?.to_vec_f32()?;
    ensure!(mat.len() == 24);
    for r in 0..8 {
        ensure!(&mat[r * 3..(r + 1) * 3] == &[10.0, 20.0, 30.0]);
    }

    ensure!(matches!(row.broadcast_to(&[3]), Err(TensorError::Shape(_))));
    ensure!(matches!(
        row.broadcast_to(&[2, 4]),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_non_contiguous_unary_and_scalar_ops_match_contiguous() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::from_slice_f32(dev, &det_f32(101, 48, 1.5), [3, 4, 4])?;

    let views = [
        base.transpose(0, 2)?,
        base.permute(&[2, 0, 1])?,
        base.narrow(0, 1, 2)?.narrow(2, 1, 3)?,
        base.narrow(1, 0, 1)?.broadcast_to(&[3, 5, 4])?,
    ];

    for (i, v) in views.iter().enumerate() {
        ensure!(!v.is_contiguous(), "view {i} should be non-contiguous");
        let c = v.contiguous()?;
        ensure!(v.neg()?.to_vec_f32()? == c.neg()?.to_vec_f32()?);
        ensure!(v.exp()?.to_vec_f32()? == c.exp()?.to_vec_f32()?);
        ensure!(v.silu()?.to_vec_f32()? == c.silu()?.to_vec_f32()?);
        ensure!(v.gelu()?.to_vec_f32()? == c.gelu()?.to_vec_f32()?);
        ensure!(v.tanh()?.to_vec_f32()? == c.tanh()?.to_vec_f32()?);
        ensure!(v.clamp(-0.5, 0.5)?.to_vec_f32()? == c.clamp(-0.5, 0.5)?.to_vec_f32()?);
        ensure!(v.affine(1.5, -0.25)?.to_vec_f32()? == c.affine(1.5, -0.25)?.to_vec_f32()?);
    }
    Ok(())
}

#[test]
fn test_non_contiguous_binary_and_where_ops_match_contiguous() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a_raw = Tensor::from_slice_f32(dev, &det_f32(201, 36, 2.0), [3, 3, 4])?;
    let b_raw = Tensor::from_slice_f32(dev, &det_f32(202, 36, 2.0), [3, 4, 3])?;
    let cond_raw = Tensor::from_slice_f32(dev, &det_f32(203, 12, 1.0), [4, 3])?;

    // Non-contiguous offset + transposed operands
    let a = a_raw.narrow(0, 1, 2)?.transpose(1, 2)?; // [2, 4, 3]
    let b = b_raw.narrow(0, 0, 2)?; // [2, 4, 3]
    let cond = cond_raw
        .gt(&Tensor::zeros(dev, [1], DType::F32)?)?
        .t()?
        .t()?; // [4, 3]
    let cond_nc = cond_raw
        .transpose(0, 1)?
        .gt(&Tensor::zeros(dev, [1], DType::F32)?)?
        .transpose(0, 1)?; // non-contiguous [4, 3]

    let ac = a.contiguous()?;
    let bc = b.contiguous()?;
    let cc = cond_nc.contiguous()?;
    ensure!(!a.is_contiguous() && !cond_nc.is_contiguous());

    ensure!(a.add(&b)?.to_vec_f32()? == ac.add(&bc)?.to_vec_f32()?);
    ensure!(a.sub(&b)?.to_vec_f32()? == ac.sub(&bc)?.to_vec_f32()?);
    ensure!(a.mul(&b)?.to_vec_f32()? == ac.mul(&bc)?.to_vec_f32()?);
    ensure!(a.maximum(&b)?.to_vec_f32()? == ac.maximum(&bc)?.to_vec_f32()?);
    ensure!(a.minimum(&b)?.to_vec_f32()? == ac.minimum(&bc)?.to_vec_f32()?);
    ensure!(a.lt(&b)?.to_vec_f32()? == ac.lt(&bc)?.to_vec_f32()?);
    ensure!(a.ge(&b)?.to_vec_f32()? == ac.ge(&bc)?.to_vec_f32()?);
    ensure!(a.where_cond(&cond_nc, &b)?.to_vec_f32()? == ac.where_cond(&cc, &bc)?.to_vec_f32()?);
    ensure!(
        a.masked_fill(&cond, -9.0)?.to_vec_f32()? == ac.masked_fill(&cond, -9.0)?.to_vec_f32()?
    );
    Ok(())
}

#[test]
fn test_non_contiguous_reductions_softmax_and_matmul_match_contiguous() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let raw = Tensor::from_slice_f32(dev, &det_f32(301, 48, 1.5), [2, 4, 6])?;
    let v = raw.permute(&[0, 2, 1])?.narrow(1, 1, 4)?; // non-contiguous [2, 4, 4]
    let vc = v.contiguous()?;
    ensure!(!v.is_contiguous());

    for dim in [0_i32, 1, 2] {
        ensure!(v.sum_dim(dim, false)?.to_vec_f32()? == vc.sum_dim(dim, false)?.to_vec_f32()?);
        ensure!(v.mean_dim(dim, true)?.to_vec_f32()? == vc.mean_dim(dim, true)?.to_vec_f32()?);
        ensure!(v.max_dim(dim, false)?.to_vec_f32()? == vc.max_dim(dim, false)?.to_vec_f32()?);
        ensure!(v.argmax(dim, false)?.to_vec_i32()? == vc.argmax(dim, false)?.to_vec_i32()?);
        ensure!(v.softmax(dim)?.to_vec_f32()? == vc.softmax(dim)?.to_vec_f32()?);
        ensure!(v.log_softmax(dim)?.to_vec_f32()? == vc.log_softmax(dim)?.to_vec_f32()?);
    }

    let w_nc = raw.narrow(2, 0, 4)?.transpose(1, 2)?; // [2, 4, 4]
    let w_c = w_nc.contiguous()?;
    assert_parity(
        "nc_matmul",
        &v.matmul(&w_nc)?.to_vec_f32()?,
        &vc.matmul(&w_c)?.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_non_contiguous_bf16_f16_i32_contiguous_materialization() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
    let expected_t: Vec<f32> = (0..4)
        .flat_map(|c| (0..3).map(move |r| (r * 4 + c) as f32 * 0.5 - 2.0))
        .collect();

    let bf = Tensor::from_slice_bf16(
        dev,
        &vals.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<_>>(),
        [3, 4],
    )?;
    let bf_tc = bf.t()?.contiguous()?;
    ensure!(bf_tc.dtype() == DType::BF16 && bf_tc.is_contiguous());
    ensure!(bf_tc.to_vec_f32()? == expected_t);

    let f16_t = Tensor::from_slice_f16(
        dev,
        &vals.iter().map(|&v| f16::from_f32(v)).collect::<Vec<_>>(),
        [3, 4],
    )?;
    let f16_tc = f16_t.t()?.contiguous()?;
    ensure!(f16_tc.dtype() == DType::F16 && f16_tc.is_contiguous());
    ensure!(f16_tc.to_vec_f32()? == expected_t);

    let i32_t = Tensor::from_slice_i32(dev, &(0_i32..12).collect::<Vec<_>>(), [3, 4])?;
    let i32_nc = i32_t.t()?.narrow(0, 1, 2)?; // rows 1,2 of [4,3] -> [1,5,9, 2,6,10]
    let i32_c = i32_nc.contiguous()?;
    ensure!(i32_c.dtype() == DType::I32 && i32_c.is_contiguous());
    ensure!(i32_c.to_vec_i32()? == [1, 5, 9, 2, 6, 10]);
    Ok(())
}

#[test]
fn test_pad_tril_triu_3d_batched_diagonals_and_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 1.0, 25.0, 1.0)?.reshape([2, 3, 4])?;

    // Asymmetric 3D pad with constant -7.0
    let p = x.pad(&[(1, 0), (0, 1), (2, 1)], -7.0)?;
    ensure!(p.dims() == [3, 4, 7]);
    let pv = p.to_vec_f32()?;
    // Batch 0 is all padding (-7.0); element [1, 0, 2] should equal x[0, 0, 0] == 1.0
    ensure!(pv[0] == -7.0);
    ensure!(pv[4 * 7 + 2] == 1.0);
    ensure!(matches!(x.pad(&[(1, 1)], 0.0), Err(TensorError::Shape(_))));

    // Batched non-square tril/triu with negative, zero, positive diagonals
    let lo_m1 = x.tril(-1)?.to_vec_f32()?;
    ensure!(lo_m1[0] == 0.0 && lo_m1[4] == 5.0 && lo_m1[5] == 0.0);
    let hi_p2 = x.triu(2)?.to_vec_f32()?;
    ensure!(hi_p2[0] == 0.0 && hi_p2[1] == 0.0 && hi_p2[2] == 3.0 && hi_p2[3] == 4.0);
    // Second batch starts at index 12
    ensure!(hi_p2[12 + 2] == 15.0 && hi_p2[12 + 6] == 0.0 && hi_p2[12 + 7] == 20.0);

    let v1d = Tensor::ones(dev, [4], DType::F32)?;
    ensure!(matches!(v1d.tril(0), Err(TensorError::Shape(_))));
    ensure!(matches!(v1d.triu(0), Err(TensorError::Shape(_))));
    Ok(())
}

// ================================================================================================
// Section C: Elementwise, Comparison & Masking Ops (Tests 21-27)
// ================================================================================================

#[test]
fn test_unary_math_ops_accuracy_vs_fp64_reference() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let pos: Vec<f32> = [0.25, 0.5, 1.0, 2.25, 4.0, 9.0].to_vec();
    let sgn: Vec<f32> = [-50.0, -2.7, -0.5, 0.0, 0.5, 2.3, 50.0].to_vec();
    let t_pos = Tensor::from_slice_f32(dev, &pos, [6])?;
    let t_sgn = Tensor::from_slice_f32(dev, &sgn, [7])?;

    assert_parity(
        "abs",
        &t_sgn.abs()?.to_vec_f32()?,
        &sgn.iter().map(|x| x.abs()).collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "sqrt",
        &t_pos.sqrt()?.to_vec_f32()?,
        &pos.iter()
            .map(|&x| f64::from(x).sqrt() as f32)
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "rsqrt",
        &t_pos.rsqrt()?.to_vec_f32()?,
        &pos.iter()
            .map(|&x| (1.0 / f64::from(x).sqrt()) as f32)
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "sin",
        &t_pos.sin()?.to_vec_f32()?,
        &pos.iter()
            .map(|&x| f64::from(x).sin() as f32)
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "cos",
        &t_pos.cos()?.to_vec_f32()?,
        &pos.iter()
            .map(|&x| f64::from(x).cos() as f32)
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "tanh_extreme",
        &t_sgn.tanh()?.to_vec_f32()?,
        &sgn.iter()
            .map(|&x| f64::from(x).tanh() as f32)
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "sigmoid_extreme",
        &t_sgn.sigmoid()?.to_vec_f32()?,
        &sgn.iter()
            .map(|&x| (1.0 / (1.0 + (-f64::from(x)).exp())) as f32)
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "softplus_extreme",
        &t_sgn.softplus()?.to_vec_f32()?,
        &sgn.iter()
            .map(|&x| {
                let d = f64::from(x);
                (if d > 20.0 { d } else { (1.0 + d.exp()).ln() }) as f32
            })
            .collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "recip",
        &t_pos.recip()?.to_vec_f32()?,
        &pos.iter().map(|&x| 1.0 / x).collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "square",
        &t_sgn.square()?.to_vec_f32()?,
        &sgn.iter().map(|&x| x * x).collect::<Vec<_>>(),
        ParityTolerance::FP32_STRICT,
    )?;
    ensure!(t_sgn.relu()?.to_vec_f32()? == [0.0, 0.0, 0.0, 0.0, 0.5, 2.3, 50.0]);
    ensure!(t_sgn.floor()?.to_vec_f32()? == [-50.0, -3.0, -1.0, 0.0, 0.0, 2.0, 50.0]);
    ensure!(t_sgn.ceil()?.to_vec_f32()? == [-50.0, -2.0, 0.0, 0.0, 1.0, 3.0, 50.0]);
    ensure!(t_sgn.sign()?.to_vec_f32()? == [-1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0]);
    Ok(())
}

#[test]
fn test_binary_arithmetic_and_broadcast_4d_to_1d() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a = Tensor::from_slice_f32(
        dev,
        &det_f32(401, 24, 1.0)
            .into_iter()
            .map(|x| x + 2.0)
            .collect::<Vec<_>>(),
        [2, 1, 3, 4],
    )?;
    let b = Tensor::from_slice_f32(
        dev,
        &[
            0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75,
            0.5, 1.5, 2.5, 3.5,
        ],
        [1, 5, 1, 4],
    )?;

    let out = a.add(&b)?;
    ensure!(out.dims() == [2, 5, 3, 4]);
    let div = a.div(&b)?;
    ensure!(div.dims() == [2, 5, 3, 4]);
    let pw = a.pow(&Tensor::from_slice_f32(dev, &[2.0, 0.5, 1.0, 3.0], [4])?)?;
    ensure!(pw.dims() == [2, 1, 3, 4]);

    let a_v = a.to_vec_f32()?;
    let p_v = pw.to_vec_f32()?;
    let exps = [2.0_f32, 0.5, 1.0, 3.0];
    for i in 0..a_v.len() {
        let exp = a_v[i].powf(exps[i % 4]);
        ensure!((p_v[i] - exp).abs() < 1e-4);
    }

    let bad = Tensor::ones(dev, [2, 5], DType::F32)?;
    ensure!(matches!(a.add(&bad), Err(TensorError::Shape(_))));
    Ok(())
}

#[test]
fn test_comparison_ops_all_six_predicates_and_ties() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a = Tensor::from_slice_f32(dev, &[-1.0, -0.0, 0.0, 2.0, 5.0], [5])?;
    let b = Tensor::from_slice_f32(dev, &[0.0, 0.0, 0.0, 2.0, 3.0], [5])?;

    ensure!(a.eq_tensor(&b)?.to_vec_f32()? == [0.0, 1.0, 1.0, 1.0, 0.0]);
    ensure!(a.ne_tensor(&b)?.to_vec_f32()? == [1.0, 0.0, 0.0, 0.0, 1.0]);
    ensure!(a.lt(&b)?.to_vec_f32()? == [1.0, 0.0, 0.0, 0.0, 0.0]);
    ensure!(a.le(&b)?.to_vec_f32()? == [1.0, 1.0, 1.0, 1.0, 0.0]);
    ensure!(a.gt(&b)?.to_vec_f32()? == [0.0, 0.0, 0.0, 0.0, 1.0]);
    ensure!(a.ge(&b)?.to_vec_f32()? == [0.0, 1.0, 1.0, 1.0, 1.0]);
    Ok(())
}

#[test]
fn test_where_cond_and_masked_fill_three_way_broadcast() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let cond = Tensor::from_slice_f32(dev, &[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], [2, 1, 4])?;
    let a = Tensor::from_slice_f32(dev, &[10.0, 20.0, 30.0], [1, 3, 1])?;
    let b = Tensor::arange(dev, 0.0, 24.0, 1.0)?.reshape([2, 3, 4])?;

    let w = a.where_cond(&cond, &b)?;
    ensure!(w.dims() == [2, 3, 4]);
    let wv = w.to_vec_f32()?;
    let cv = cond.to_vec_f32()?;
    let av = a.to_vec_f32()?;
    let bv = b.to_vec_f32()?;
    for i in 0..2 {
        for (j, &a_val) in av.iter().enumerate().take(3) {
            for k in 0..4 {
                let idx = (i * 3 + j) * 4 + k;
                let exp = if cv[i * 4 + k] != 0.0 { a_val } else { bv[idx] };
                ensure!(wv[idx] == exp);
            }
        }
    }

    // Attention-style masked_fill with -inf on F32 and BF16 inputs
    let filled_f32 = b.masked_fill(&cond, f32::NEG_INFINITY)?;
    ensure!(filled_f32.dtype() == DType::F32);
    let fv = filled_f32.to_vec_f32()?;
    ensure!(fv[0].is_infinite() && fv[0].is_sign_negative());
    ensure!(fv[1] == 1.0);

    let bf = b.to_dtype(DType::BF16)?;
    let filled_bf = bf.masked_fill(&cond, f32::NEG_INFINITY)?;
    let fv_bf = filled_bf.to_vec_f32()?;
    ensure!(fv_bf[0].is_infinite() && fv_bf[0].is_sign_negative());
    ensure!(fv_bf[1] == 1.0);
    Ok(())
}

#[test]
fn test_bf16_and_f16_elementwise_ops_preserve_dtype() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::from_slice_f32(dev, &[-2.0, -0.5, 0.5, 2.0], [2, 2])?;

    for dt in [DType::BF16, DType::F16] {
        let x = base.to_dtype(dt)?;
        let y = Tensor::ones(dev, [2, 2], dt)?;
        ensure!(x.neg()?.dtype() == dt);
        ensure!(x.relu()?.dtype() == dt);
        ensure!(x.add(&y)?.dtype() == dt);
        ensure!(x.mul(&y)?.dtype() == dt);
        // Comparisons always return F32 0.0/1.0 masks
        let cmp = x.gt(&y)?;
        ensure!(cmp.dtype() == DType::F32);
        ensure!(cmp.to_vec_f32()? == [0.0, 0.0, 0.0, 1.0]);
    }
    Ok(())
}

#[test]
fn test_elementwise_large_tensor_parallel_threshold_cpu() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // > CPU_PAR_THRESHOLD (65,536) to exercise parallel rayon chunks
    let n = 70_000_usize;
    let xs = det_f32(501, n, 1.0);
    let ys = det_f32(502, n, 1.0);
    let tx = Tensor::from_slice_f32(dev, &xs, [n])?;
    let ty = Tensor::from_slice_f32(dev, &ys, [n])?;

    let sum = tx.add(&ty)?.to_vec_f32()?;
    let sum_ref: Vec<f32> = xs.iter().zip(&ys).map(|(a, b)| a + b).collect();
    assert_parity("large_add", &sum, &sum_ref, ParityTolerance::FP32_STRICT)?;

    let act = tx.silu()?.to_vec_f32()?;
    let act_ref: Vec<f32> = xs
        .iter()
        .map(|&x| {
            let d = f64::from(x);
            (d / (1.0 + (-d).exp())) as f32
        })
        .collect();
    assert_parity("large_silu", &act, &act_ref, ParityTolerance::FP32_STRICT)?;
    Ok(())
}

#[test]
fn test_elementwise_cpu_vs_metal_parity_across_noncontiguous_and_broadcast() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let a_vals = det_f32(601, 48, 1.5);
    let b_vals = det_f32(602, 16, 1.5);

    let run = |dev: &Device<CpuContext>| -> Result<Vec<Vec<f32>>> {
        let a = Tensor::from_slice_f32(dev, &a_vals, [3, 4, 4])?.transpose(1, 2)?;
        let b = Tensor::from_slice_f32(dev, &b_vals, [1, 4, 4])?;
        let m = a.gt(&b)?;
        Ok(vec![
            a.silu()?.to_vec_f32()?,
            a.gelu()?.to_vec_f32()?,
            a.add(&b)?.to_vec_f32()?,
            a.maximum(&b)?.to_vec_f32()?,
            a.where_cond(&m, &b)?.to_vec_f32()?,
            a.masked_fill(&m, -1.0)?.to_vec_f32()?,
        ])
    };
    let cpu_outs = run(cpu)?;
    ensure!(
        cpu_outs.len() == 6
            && cpu_outs
                .iter()
                .all(|v| v.len() == 48 && v.iter().all(|x| x.is_finite()))
    );

    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let a = Tensor::from_slice_f32(&mtl, &a_vals, [3, 4, 4])?.transpose(1, 2)?;
        let b = Tensor::from_slice_f32(&mtl, &b_vals, [1, 4, 4])?;
        let m = a.gt(&b)?;
        let mtl_outs = [
            a.silu()?.to_vec_f32()?,
            a.gelu()?.to_vec_f32()?,
            a.add(&b)?.to_vec_f32()?,
            a.maximum(&b)?.to_vec_f32()?,
            a.where_cond(&m, &b)?.to_vec_f32()?,
            a.masked_fill(&m, -1.0)?.to_vec_f32()?,
        ];
        for (idx, (m_out, c_out)) in mtl_outs.iter().zip(&cpu_outs).enumerate() {
            assert_parity(
                &format!("elem_parity_{idx}"),
                m_out,
                c_out,
                ParityTolerance::FP32_STRICT,
            )?;
        }
    }
    Ok(())
}

// ================================================================================================
// Section D: Reductions, Softmax, Cumsum & TopK (Tests 28-37)
// ================================================================================================

fn ref_reduce_4d(
    data: &[f32],
    dims: [usize; 4],
    axis: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let outer: usize = dims[..axis].iter().product();
    let rlen = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();
    let out_n = outer * inner;
    let (mut sums, mut means, mut maxs, mut mins) = (
        vec![0.0_f32; out_n],
        vec![0.0_f32; out_n],
        vec![0.0_f32; out_n],
        vec![0.0_f32; out_n],
    );
    for o in 0..outer {
        for i in 0..inner {
            let mut s = 0.0_f64;
            let mut mx = f32::NEG_INFINITY;
            let mut mn = f32::INFINITY;
            for r in 0..rlen {
                let v = data[(o * rlen + r) * inner + i];
                s += f64::from(v);
                mx = mx.max(v);
                mn = mn.min(v);
            }
            let pos = o * inner + i;
            sums[pos] = s as f32;
            means[pos] = (s / rlen as f64) as f32;
            maxs[pos] = mx;
            mins[pos] = mn;
        }
    }
    (sums, means, maxs, mins)
}

#[test]
fn test_reductions_sum_mean_max_min_across_1d_2d_3d_4d_all_axes() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 1D
    let t1 = Tensor::from_slice_f32(dev, &[-3.0, 2.0, 5.0, -1.0], [4])?;
    ensure!((t1.sum_dim(0, false)?.item_f32()? - 3.0).abs() < 1e-6);
    ensure!((t1.mean_dim(0, true)?.dims() == [1]));
    ensure!((t1.max_dim(-1, false)?.item_f32()? - 5.0).abs() < 1e-6);
    ensure!((t1.min_dim(0, false)?.item_f32()? - (-3.0)).abs() < 1e-6);

    // 4D across every single axis with keepdim = false and keepdim = true
    let dims = [2_usize, 3, 4, 5];
    let vals = det_f32(701, 120, 2.0);
    let t4 = Tensor::from_slice_f32(dev, &vals, dims)?;
    for axis in 0..4 {
        let (r_sum, r_mean, r_max, r_min) = ref_reduce_4d(&vals, dims, axis);
        let s_f = t4.sum_dim(axis as i32, false)?;
        let s_t = t4.sum_dim(axis as i32, true)?;
        ensure!(s_f.rank() == 3 && s_t.rank() == 4 && s_t.dims()[axis] == 1);
        assert_parity(
            "4d_sum",
            &s_f.to_vec_f32()?,
            &r_sum,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            "4d_mean",
            &t4.mean_dim(axis as i32, true)?.to_vec_f32()?,
            &r_mean,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            "4d_max",
            &t4.max_dim(axis as i32, false)?.to_vec_f32()?,
            &r_max,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            "4d_min",
            &t4.min_dim(axis as i32, true)?.to_vec_f32()?,
            &r_min,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn test_sum_all_and_mean_all_return_0d_scalar() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals = det_f32(702, 24, 3.0);
    let t = Tensor::from_slice_f32(dev, &vals, [2, 3, 4])?.transpose(0, 2)?;
    let sa = t.sum_all()?;
    let ma = t.mean_all()?;
    ensure!(sa.dims().is_empty() && sa.rank() == 0);
    ensure!(ma.dims().is_empty() && ma.rank() == 0);

    let ref_sum: f64 = vals.iter().map(|&x| f64::from(x)).sum();
    ensure!((f64::from(sa.item_f32()?) - ref_sum).abs() < 1e-4);
    ensure!((f64::from(ma.item_f32()?) - ref_sum / 24.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn test_argmax_argmin_across_axes_and_keepdim() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let t = Tensor::from_slice_f32(
        dev,
        &[
            -5.0, 2.0, 9.0, 1.0, //
            4.0, -8.0, 0.0, 3.0, //
            7.0, 6.0, -1.0, -9.0,
        ],
        [3, 4],
    )?;

    let amax_r = t.argmax(-1, false)?;
    ensure!(amax_r.dtype() == DType::I32 && amax_r.dims() == [3]);
    ensure!(amax_r.to_vec_i32()? == [2, 0, 0]);

    let amin_r = t.argmin(1, true)?;
    ensure!(amin_r.dtype() == DType::I32 && amin_r.dims() == [3, 1]);
    ensure!(amin_r.to_vec_i32()? == [0, 1, 3]);

    let amax_c = t.argmax(0, false)?;
    ensure!(amax_c.dims() == [4] && amax_c.to_vec_i32()? == [2, 2, 0, 1]);

    let amin_c = t.argmin(0, true)?;
    ensure!(amin_c.dims() == [1, 4] && amin_c.to_vec_i32()? == [0, 1, 2, 2]);
    Ok(())
}

#[test]
fn test_var_dim_and_std_dim_biased_vs_unbiased_bessel_correction() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Row 0: [1, 3, 5, 7] -> mean=4, sum_sq=20 -> biased var=5, unbiased var=20/3
    // Row 1: [2, 2, 2, 2] -> constant -> var=0, std=0
    let t = Tensor::from_slice_f32(dev, &[1.0, 3.0, 5.0, 7.0, 2.0, 2.0, 2.0, 2.0], [2, 4])?;

    let v_biased = t.var_dim(-1, false, false)?.to_vec_f32()?;
    assert_parity(
        "var_biased",
        &v_biased,
        &[5.0, 0.0],
        ParityTolerance::FP32_STRICT,
    )?;

    let v_unbiased = t.var_dim(-1, true, true)?;
    ensure!(v_unbiased.dims() == [2, 1]);
    assert_parity(
        "var_unbiased",
        &v_unbiased.to_vec_f32()?,
        &[20.0 / 3.0, 0.0],
        ParityTolerance::FP32_STRICT,
    )?;

    let s_unbiased = t.std_dim(-1, true, false)?.to_vec_f32()?;
    assert_parity(
        "std_unbiased",
        &s_unbiased,
        &[(20.0_f32 / 3.0).sqrt(), 0.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // Size-1 axis edge case must not divide by zero or produce NaN
    let single = Tensor::from_slice_f32(dev, &[42.0, -7.0], [2, 1])?;
    let sv = single.var_dim(1, true, false)?.to_vec_f32()?;
    ensure!(sv == [0.0, 0.0]);
    Ok(())
}

#[test]
fn test_logsumexp_and_softmax_numerical_stability_large_logits() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::from_slice_f32(dev, &det_f32(705, 24, 2.0), [2, 3, 4])?;
    let shifted = base.add_scalar(1000.0)?;
    let neg_shifted = base.add_scalar(-1000.0)?;

    for dim in [0_i32, 1, 2] {
        let sm_base = base.softmax(dim)?;
        let sm_hi = shifted.softmax(dim)?;
        let sm_lo = neg_shifted.softmax(dim)?;
        ensure!(sm_hi.to_vec_f32()?.iter().all(|v| v.is_finite()));
        ensure!(sm_lo.to_vec_f32()?.iter().all(|v| v.is_finite()));

        // Shift invariance
        assert_parity(
            &format!("sm_shift_hi_d{dim}"),
            &sm_hi.to_vec_f32()?,
            &sm_base.to_vec_f32()?,
            FP32_RELAXED,
        )?;
        assert_parity(
            &format!("sm_shift_lo_d{dim}"),
            &sm_lo.to_vec_f32()?,
            &sm_base.to_vec_f32()?,
            FP32_RELAXED,
        )?;

        // Probabilities sum to 1 along dim
        let ones = sm_base.sum_dim(dim, false)?.to_vec_f32()?;
        ensure!(ones.iter().all(|&s| (s - 1.0).abs() < 1e-5));

        // log_softmax == x - logsumexp(x, keepdim=true) and exp(log_softmax) == softmax
        let lsm = base.log_softmax(dim)?;
        let lse = base.logsumexp(dim, true)?;
        assert_parity(
            &format!("lsm_eq_x_minus_lse_d{dim}"),
            &lsm.to_vec_f32()?,
            &base.sub(&lse)?.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            &format!("exp_lsm_eq_sm_d{dim}"),
            &lsm.exp()?.to_vec_f32()?,
            &sm_base.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    Ok(())
}

#[test]
fn test_cumsum_along_all_axes_of_3d_tensor() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let t = Tensor::arange(dev, 1.0, 25.0, 1.0)?.reshape([2, 3, 4])?;

    let c0 = t.cumsum(0)?.to_vec_f32()?;
    // Batch 0 unchanged, Batch 1 = Batch 0 + Batch 1
    for i in 0..12 {
        ensure!(c0[i] == (i + 1) as f32);
        ensure!(c0[12 + i] == (i + 1) as f32 + (12 + i + 1) as f32);
    }

    let c2 = t.cumsum(-1)?.to_vec_f32()?;
    ensure!(&c2[0..4] == &[1.0, 3.0, 6.0, 10.0]);
    ensure!(&c2[4..8] == &[5.0, 11.0, 18.0, 26.0]);

    // BF16 preservation
    let bf_cs = t.to_dtype(DType::BF16)?.cumsum(1)?;
    ensure!(bf_cs.dtype() == DType::BF16);
    Ok(())
}

#[test]
fn test_topk_largest_smallest_ties_multi_axis_and_k_oob_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Row 0 has duplicate 5.0 at indices 1 and 3 -> deterministic tie-break picks lowest index 1
    // first
    let t = Tensor::from_slice_f32(dev, &[2.0, 5.0, 1.0, 5.0, 9.0, -3.0, 0.0, 4.0], [2, 4])?;

    let (vals, idxs) = t.topk(3, -1, true)?;
    ensure!(vals.dims() == [2, 3] && idxs.dims() == [2, 3] && idxs.dtype() == DType::I32);
    ensure!(vals.to_vec_f32()? == [5.0, 5.0, 2.0, 9.0, 4.0, 0.0]);
    ensure!(idxs.to_vec_i32()? == [1, 3, 0, 0, 3, 2]);

    let (svals, sidxs) = t.topk(2, 1, false)?;
    ensure!(svals.to_vec_f32()? == [1.0, 2.0, -3.0, 0.0]);
    ensure!(sidxs.to_vec_i32()? == [2, 0, 1, 2]);

    // k = 0 and k = full_dim
    let (v0, i0) = t.topk(0, 1, true)?;
    ensure!(v0.dims() == [2, 0] && i0.dims() == [2, 0]);
    let (vf, _) = t.topk(4, 1, true)?;
    ensure!(vf.dims() == [2, 4]);

    // k > dim_size rejected
    ensure!(matches!(
        t.topk(5, 1, true),
        Err(TensorError::InvalidArg(_))
    ));
    Ok(())
}

#[test]
fn test_causal_softmax_and_softmax_bwd_finite_diff() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let scores = Tensor::from_slice_f32(dev, &det_f32(708, 32, 1.0), [2, 4, 4])?;
    let probs_c = scores.causal_softmax(true)?;
    let probs_nc = scores.causal_softmax(false)?;

    let pc = probs_c.to_vec_f32()?;
    for b in 0..2 {
        for r in 0..4 {
            let mut row_sum = 0.0_f32;
            for c in 0..4 {
                let v = pc[(b * 4 + r) * 4 + c];
                if c > r {
                    ensure!(v == 0.0, "upper triangle must be 0 in causal_softmax");
                }
                row_sum += v;
            }
            ensure!((row_sum - 1.0).abs() < 1e-5);
        }
    }
    assert_parity(
        "noncausal_vs_softmax",
        &probs_nc.to_vec_f32()?,
        &scores.softmax(-1)?.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Rank < 2 rejected
    ensure!(matches!(
        Tensor::ones(dev, [4], DType::F32)?.causal_softmax(true),
        Err(TensorError::Shape(_))
    ));

    // softmax_bwd finite difference check: probs = softmax(scores * scale)
    let dp = Tensor::from_slice_f32(dev, &det_f32(709, 32, 0.5), [2, 4, 4])?;
    let scale = 0.5_f32;
    let probs_scaled = scores.mul_scalar(scale)?.causal_softmax(false)?;
    let ds = Tensor::softmax_bwd(&dp, &probs_scaled, scale)?.to_vec_f32()?;
    let s_vec = scores.to_vec_f32()?;
    let dp_vec = dp.to_vec_f32()?;
    let eps = 1e-3_f32;
    for &idx in &[0_usize, 5, 17, 31] {
        let mut sp = s_vec.clone();
        let mut sm = s_vec.clone();
        sp[idx] += eps;
        sm[idx] -= eps;
        let lp: f64 = Tensor::from_slice_f32(dev, &sp, [2, 4, 4])?
            .mul_scalar(scale)?
            .softmax(-1)?
            .to_vec_f32()?
            .iter()
            .zip(&dp_vec)
            .map(|(&p, &g)| f64::from(p) * f64::from(g))
            .sum();
        let lm: f64 = Tensor::from_slice_f32(dev, &sm, [2, 4, 4])?
            .mul_scalar(scale)?
            .softmax(-1)?
            .to_vec_f32()?
            .iter()
            .zip(&dp_vec)
            .map(|(&p, &g)| f64::from(p) * f64::from(g))
            .sum();
        let fd = ((lp - lm) / f64::from(2.0 * eps)) as f32;
        ensure!(
            (ds[idx] - fd).abs() < 2e-3,
            "ds[{idx}]={} vs fd={fd}",
            ds[idx]
        );
    }
    Ok(())
}

#[test]
fn test_reductions_preserve_bf16_f16_and_reject_invalid_dim() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::from_slice_f32(dev, &det_f32(710, 12, 1.0), [3, 4])?;
    for dt in [DType::BF16, DType::F16] {
        let t = base.to_dtype(dt)?;
        ensure!(t.sum_dim(1, false)?.dtype() == dt);
        ensure!(t.mean_dim(0, true)?.dtype() == dt);
        ensure!(t.softmax(-1)?.dtype() == dt);
        ensure!(t.argmax(-1, false)?.dtype() == DType::I32);
        ensure!(t.argmin(0, false)?.dtype() == DType::I32);
    }
    ensure!(matches!(
        base.sum_dim(2, false),
        Err(TensorError::DimOutOfRange { dim: 2, rank: 2 })
    ));
    ensure!(matches!(
        base.softmax(-3),
        Err(TensorError::DimOutOfRange { dim: -3, rank: 2 })
    ));
    Ok(())
}

#[test]
fn test_reductions_and_softmax_cpu_vs_metal_parity_4d() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let vals = det_f32(711, 120, 2.0);
    let shape = [2_usize, 3, 4, 5];

    type ReduceParityOut = (Vec<Vec<f32>>, Vec<Vec<i32>>);
    fn eval_all<B: PrimBackend>(
        dev: &Device<B>,
        vals: &[f32],
        shape: [usize; 4],
    ) -> Result<ReduceParityOut> {
        let t = Tensor::from_slice_f32(dev, vals, shape)?;
        let mut f_outs = Vec::new();
        let mut i_outs = Vec::new();
        for dim in [0_i32, 1, 2, 3] {
            f_outs.push(t.sum_dim(dim, false)?.to_vec_f32()?);
            f_outs.push(t.mean_dim(dim, true)?.to_vec_f32()?);
            f_outs.push(t.max_dim(dim, false)?.to_vec_f32()?);
            f_outs.push(t.min_dim(dim, false)?.to_vec_f32()?);
            f_outs.push(t.logsumexp(dim, false)?.to_vec_f32()?);
            f_outs.push(t.var_dim(dim, true, false)?.to_vec_f32()?);
            f_outs.push(t.std_dim(dim, false, true)?.to_vec_f32()?);
            f_outs.push(t.softmax(dim)?.to_vec_f32()?);
            f_outs.push(t.log_softmax(dim)?.to_vec_f32()?);
            i_outs.push(t.argmax(dim, false)?.to_vec_i32()?);
            i_outs.push(t.argmin(dim, false)?.to_vec_i32()?);
        }
        let sq = Tensor::from_slice_f32(dev, &vals[..32], [2, 4, 4])?;
        f_outs.push(sq.causal_softmax(true)?.to_vec_f32()?);
        Ok((f_outs, i_outs))
    }

    let (cf, ci) = eval_all(cpu, &vals, shape)?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let (mf, mi) = eval_all(&mtl, &vals, shape)?;
        for (idx, (m, c)) in mf.iter().zip(&cf).enumerate() {
            assert_parity(&format!("reduce4d_f_{idx}"), m, c, FP32_RELAXED)?;
        }
        for (idx, (m, c)) in mi.iter().zip(&ci).enumerate() {
            ensure!(m == c, "reduce4d_i_{idx} mismatch: {m:?} vs {c:?}");
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(!cf.is_empty() && !ci.is_empty());
    }
    Ok(())
}

// ================================================================================================
// Section E: Indexing, Embedding Lookup & Scatter/Gather (Tests 38-44)
// ================================================================================================

#[test]
fn test_index_select_embedding_lookup_and_multi_axis() -> Result<()> {
    let dev = shared_cpu_dev()?;
    // Embedding table [vocab=5, dim=3]
    let table = Tensor::arange(dev, 0.0, 15.0, 1.0)?.reshape([5, 3])?;
    let tokens = Tensor::from_slice_i32(dev, &[4, 0, 2, 0, 4], [5])?;
    let emb = table.index_select(0, &tokens)?;
    ensure!(emb.dims() == [5, 3]);
    ensure!(
        emb.to_vec_f32()?
            == [
                12.0, 13.0, 14.0, 0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 0.0, 1.0, 2.0, 12.0, 13.0, 14.0
            ]
    );

    // Axis 1 selection on 3D BF16 tensor
    let t3 = Tensor::arange(dev, 0.0, 24.0, 1.0)?
        .reshape([2, 3, 4])?
        .to_dtype(DType::BF16)?;
    let idx = Tensor::from_slice_i32(dev, &[2, 0], [2])?;
    let sel = t3.index_select(1, &idx)?;
    ensure!(sel.dtype() == DType::BF16 && sel.dims() == [2, 2, 4]);
    ensure!(
        sel.to_vec_f32()?
            == [
                8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0, 20.0, 21.0, 22.0, 23.0, 12.0, 13.0, 14.0,
                15.0
            ]
    );
    Ok(())
}

#[test]
fn test_index_select_oob_and_negative_indices_safe_zeroing_and_validation() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let table = Tensor::arange(dev, 1.0, 10.0, 1.0)?.reshape([3, 3])?;
    let oob_idx = Tensor::from_slice_i32(dev, &[-1, 1, 3, i32::MIN, i32::MAX], [5])?;
    let out = table.index_select(0, &oob_idx)?;
    ensure!(out.dims() == [5, 3]);
    ensure!(
        out.to_vec_f32()?
            == [
                0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            ]
    );

    // 2D indices rejected & F32 indices rejected
    let idx_2d = Tensor::from_slice_i32(dev, &[0, 1], [1, 2])?;
    ensure!(matches!(
        table.index_select(0, &idx_2d),
        Err(TensorError::Shape(_))
    ));
    let idx_f32 = Tensor::from_slice_f32(dev, &[0.0, 1.0], [2])?;
    ensure!(matches!(
        table.index_select(0, &idx_f32),
        Err(TensorError::DType { .. })
    ));
    Ok(())
}

#[test]
fn test_gather_across_2d_and_3d_axes_oob_safety_and_shape_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 24.0, 1.0)?.reshape([2, 3, 4])?;

    // Gather along axis 2 with idx_dim=2 != src_dim=4, including an OOB & negative index
    let idx = Tensor::from_slice_i32(dev, &[3, 0, -1, 2, 1, 4, 0, 3, 2, 1, 5, 0], [2, 3, 2])?;
    let g = x.gather(2, &idx)?;
    ensure!(g.dims() == [2, 3, 2]);
    ensure!(
        g.to_vec_f32()?
            == [
                3.0, 0.0, 0.0, 6.0, 9.0, 0.0, 12.0, 15.0, 18.0, 17.0, 0.0, 20.0
            ]
    );

    // Gather along axis 0
    let idx0 = Tensor::from_slice_i32(dev, &[1; 12], [1, 3, 4])?;
    let g0 = x.gather(0, &idx0)?;
    ensure!(g0.dims() == [1, 3, 4]);
    ensure!(g0.to_vec_f32()? == (12..24).map(|i| i as f32).collect::<Vec<_>>());

    // Rejections: rank mismatch, non-gather dim mismatch, non-I32 indices
    let bad_rank = Tensor::from_slice_i32(dev, &[0, 1], [2])?;
    ensure!(matches!(x.gather(0, &bad_rank), Err(TensorError::Shape(_))));
    let bad_dim = Tensor::from_slice_i32(dev, &[0; 8], [2, 2, 2])?;
    ensure!(matches!(x.gather(2, &bad_dim), Err(TensorError::Shape(_))));
    let bad_dt = Tensor::zeros(dev, [1, 3, 4], DType::F32)?;
    ensure!(matches!(
        x.gather(0, &bad_dt),
        Err(TensorError::DType { .. })
    ));
    Ok(())
}

#[test]
fn test_index_add_duplicate_index_accumulation_and_oob_safety() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let base = Tensor::ones(dev, [4, 2], DType::F32)?;
    let idx = Tensor::from_slice_i32(dev, &[1, 3, 1, -1, 4, 1], [6])?;
    let src = Tensor::from_slice_f32(
        dev,
        &[
            1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 99.0, 99.0, 88.0, 88.0, 5.0, 6.0,
        ],
        [6, 2],
    )?;

    let out = base.index_add(0, &idx, &src)?;
    // Base must remain untouched (immutable functional API)
    ensure!(base.to_vec_f32()? == [1.0; 8]);
    // Row 0: 1; Row 1: 1 + (1+3+5, 2+4+6) = (10, 13); Row 2: 1; Row 3: (11, 21)
    ensure!(out.to_vec_f32()? == [1.0, 1.0, 10.0, 13.0, 1.0, 1.0, 11.0, 21.0]);

    // Rejections
    let bad_src = Tensor::ones(dev, [5, 2], DType::F32)?;
    ensure!(matches!(
        base.index_add(0, &idx, &bad_src),
        Err(TensorError::Shape(_))
    ));
    let bad_idx_2d = Tensor::from_slice_i32(dev, &[0, 1], [1, 2])?;
    ensure!(matches!(
        base.index_add(0, &bad_idx_2d, &src),
        Err(TensorError::Shape(_))
    ));
    let bad_idx_f32 = Tensor::ones(dev, [6], DType::F32)?;
    ensure!(matches!(
        base.index_add(0, &bad_idx_f32, &src),
        Err(TensorError::DType { .. })
    ));
    Ok(())
}

#[test]
fn test_index_select_gather_index_add_non_contiguous_inputs() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let raw = Tensor::arange(dev, 0.0, 20.0, 1.0)?.reshape([4, 5])?;
    let x = raw.t()?.narrow(0, 1, 3)?; // non-contiguous [3, 4]
    let xc = x.contiguous()?;

    let idx_raw = Tensor::from_slice_i32(dev, &[9, 2, 0, 2, 9], [5])?;
    let idx = idx_raw.narrow(0, 1, 3)?; // non-zero offset [2, 0, 2]
    let idxc = idx.contiguous()?;

    ensure!(x.index_select(0, &idx)?.to_vec_f32()? == xc.index_select(0, &idxc)?.to_vec_f32()?);

    let g_idx_raw = Tensor::from_slice_i32(dev, &[0, 2, 1, 3, 2, 0, 1, 2, 3, 0, 2, 1], [4, 3])?;
    let g_idx = g_idx_raw.t()?; // non-contiguous [3, 4]
    ensure!(
        x.gather(1, &g_idx)?.to_vec_f32()? == xc.gather(1, &g_idx.contiguous()?)?.to_vec_f32()?
    );

    let add_src = raw.narrow(0, 0, 3)?.narrow(1, 0, 4)?; // [3, 4]
    ensure!(
        x.index_add(0, &idx, &add_src)?.to_vec_f32()?
            == xc
                .index_add(0, &idxc, &add_src.contiguous()?)?
                .to_vec_f32()?
    );
    Ok(())
}

#[test]
fn test_indexing_cpu_vs_metal_parity_including_oob_and_duplicates() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let data = det_f32(801, 48, 2.0);
    let sel_idx = [-2_i32, 0, 3, 3, 4, 1];
    let g_idx = [
        0_i32, 3, -1, 4, 2, 1, 0, 2, 3, 1, -5, 2, 1, 0, 3, 2, 2, 1, 0, 3, 4, -1, 1, 0,
    ];
    let scatter_src = det_f32(802, 72, 1.0);

    fn run<B: PrimBackend>(
        dev: &Device<B>,
        data: &[f32],
        sel_idx: &[i32],
        g_idx: &[i32],
        scatter_src: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let x = Tensor::from_slice_f32(dev, data, [3, 4, 4])?;
        let si = Tensor::from_slice_i32(dev, sel_idx, [6])?;
        let gi = Tensor::from_slice_i32(dev, g_idx, [3, 4, 2])?;
        let ss = Tensor::from_slice_f32(dev, scatter_src, [3, 6, 4])?;
        Ok(vec![
            x.index_select(1, &si)?.to_vec_f32()?,
            x.gather(2, &gi)?.to_vec_f32()?,
            x.index_add(1, &si, &ss)?.to_vec_f32()?,
        ])
    }

    let c_outs = run(cpu, &data, &sel_idx, &g_idx, &scatter_src)?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let m_outs = run(&mtl, &data, &sel_idx, &g_idx, &scatter_src)?;
        for (k, (m, c)) in m_outs.iter().zip(&c_outs).enumerate() {
            assert_parity(
                &format!("index_parity_{k}"),
                m,
                c,
                ParityTolerance::FP32_STRICT,
            )?;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(c_outs.len() == 3);
    }
    Ok(())
}

#[test]
fn test_scatter_add_gradient_adjoint_identity_with_index_select() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::from_slice_f32(dev, &det_f32(805, 35, 1.0), [7, 5])?;
    let idx = Tensor::from_slice_i32(dev, &[6, 0, 3, 6, 2, 0, 6, 1, 4], [9])?;
    let dy = Tensor::from_slice_f32(dev, &det_f32(806, 45, 1.0), [9, 5])?;

    let fwd = x.index_select(0, &idx)?;
    let lhs = fwd.mul(&dy)?.sum_all()?.item_f32()?;

    let dx = Tensor::zeros(dev, [7, 5], DType::F32)?.index_add(0, &idx, &dy)?;
    let rhs = x.mul(&dx)?.sum_all()?.item_f32()?;

    ensure!(
        (lhs - rhs).abs() < 1e-4,
        "adjoint identity failed: <index_select(x), dy>={lhs} vs <x, index_add(0, dy)>={rhs}"
    );
    Ok(())
}

// ================================================================================================
// Section F: DType Casting, Precision Bounds, Safetensors & Quantization (Tests 45-51)
// ================================================================================================

#[test]
fn test_dtype_cast_chains_f32_f16_bf16_roundtrip_and_precision_bounds() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let vals = det_f32(901, 64, 10.0);
    let t32 = Tensor::from_slice_f32(dev, &vals, [8, 8])?;

    // Identity cast is zero-copy clone
    let id = t32.to_dtype(DType::F32)?;
    ensure!(Arc::ptr_eq(t32.storage(), id.storage()));

    // F32 -> F16 -> F32 relative error <= 2^-10 (plus subnormal floor)
    let t16 = t32.to_dtype(DType::F16)?;
    let rt16 = t16.to_dtype(DType::F32)?.to_vec_f32()?;
    for (&orig, &got) in vals.iter().zip(&rt16) {
        ensure!((orig - got).abs() <= orig.abs() * 1e-3 + 1e-3);
    }

    // F32 -> BF16 -> F32 relative error <= 2^-7
    let tbf = t32.to_dtype(DType::BF16)?;
    let rtbf = tbf.to_dtype(DType::F32)?.to_vec_f32()?;
    for (&orig, &got) in vals.iter().zip(&rtbf) {
        ensure!((orig - got).abs() <= orig.abs() * 8e-3 + 1e-3);
    }

    // Cross-half chain BF16 -> F16 -> BF16
    let cross = tbf.to_dtype(DType::F16)?.to_dtype(DType::BF16)?;
    ensure!(cross.dtype() == DType::BF16);
    assert_parity(
        "bf16_f16_bf16",
        &cross.to_dtype(DType::F32)?.to_vec_f32()?,
        &rtbf,
        ParityTolerance::BF16_TRAIN,
    )?;

    // Dynamic range: 1e5 overflows F16 to +inf, but survives BF16 cleanly
    let big = Tensor::from_slice_f32(dev, &[100_000.0_f32, -100_000.0], [2])?;
    let big_f16 = big.to_dtype(DType::F16)?.to_vec_f32()?;
    ensure!(big_f16[0].is_infinite() && big_f16[1].is_infinite());
    let big_bf16 = big.to_dtype(DType::BF16)?.to_vec_f32()?;
    ensure!(big_bf16[0].is_finite() && (big_bf16[0] - 100_000.0).abs() < 1024.0);

    // Unsupported cast targets rejected
    for bad in [DType::I32, DType::Bool, DType::F8E4M3, DType::U8] {
        ensure!(matches!(t32.to_dtype(bad), Err(TensorError::DType { .. })));
    }
    Ok(())
}

#[test]
fn test_dtype_cast_non_contiguous_views_and_zero_numel() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let x = Tensor::arange(dev, 0.0, 12.0, 1.0)?.reshape([3, 4])?;
    let xt = x.t()?;
    let bf_t = xt.to_dtype(DType::BF16)?;
    ensure!(bf_t.dtype() == DType::BF16 && bf_t.dims() == [4, 3]);
    ensure!(bf_t.to_vec_f32()? == xt.contiguous()?.to_vec_f32()?);

    let empty = Tensor::zeros(dev, [0, 4], DType::F32)?;
    let empty_f16 = empty.to_dtype(DType::F16)?;
    ensure!(empty_f16.dtype() == DType::F16 && empty_f16.numel() == 0);
    ensure!(empty_f16.to_vec_f32()?.is_empty());
    Ok(())
}

#[test]
fn test_dtype_cast_cpu_vs_metal_parity() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let vals: Vec<f32> = [
        0.0, -0.0, 1e-4, -1e-4, 0.125, -3.75, 42.125, -123.5, 1024.0, 65000.0,
    ]
    .to_vec();

    let c32 = Tensor::from_slice_f32(cpu, &vals, [10])?;
    let c_bf = c32
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F32)?
        .to_vec_f32()?;
    let c_f16 = c32
        .to_dtype(DType::F16)?
        .to_dtype(DType::F32)?
        .to_vec_f32()?;
    let c_cross = c32
        .to_dtype(DType::BF16)?
        .to_dtype(DType::F16)?
        .to_dtype(DType::F32)?
        .to_vec_f32()?;

    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let m32 = Tensor::from_slice_f32(&mtl, &vals, [10])?;
        let m_bf = m32
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        let m_f16 = m32
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        let m_cross = m32
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?
            .to_vec_f32()?;
        assert_parity(
            "cast_bf16_parity",
            &m_bf,
            &c_bf,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            "cast_f16_parity",
            &m_f16,
            &c_f16,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            "cast_cross_parity",
            &m_cross,
            &c_cross,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(c_bf.len() == 10 && c_f16.len() == 10 && c_cross.len() == 10);
    }
    Ok(())
}

#[test]
fn test_safetensors_roundtrip_all_supported_dtypes_and_strided_views() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let tmp = TempFileGuard::new("all_dtypes");

    let t_f32 = Tensor::from_slice_f32(dev, &det_f32(910, 12, 5.0), [3, 4])?;
    let t_bf16 = t_f32.to_dtype(DType::BF16)?;
    let t_f16 = t_f32.to_dtype(DType::F16)?;
    let t_i32 = Tensor::from_slice_i32(dev, &[-10, 0, 7, 42, -1, 99], [2, 3])?;
    let t_strided = t_f32.t()?; // non-contiguous [4, 3]

    Tensor::save_safetensors(
        tmp.path(),
        &[
            ("a_f32", &t_f32),
            ("b_bf16", &t_bf16),
            ("c_f16", &t_f16),
            ("d_i32", &t_i32),
            ("e_strided", &t_strided),
        ],
    )?;

    let loaded = Tensor::load_safetensors(dev, tmp.path())?;
    ensure!(loaded.len() == 5);
    ensure!(loaded["a_f32"].to_vec_f32()? == t_f32.to_vec_f32()?);
    ensure!(loaded["b_bf16"].dtype() == DType::BF16);
    ensure!(loaded["b_bf16"].to_vec_bf16()? == t_bf16.to_vec_bf16()?);
    ensure!(loaded["c_f16"].dtype() == DType::F16);
    ensure!(loaded["c_f16"].to_vec_f32()? == t_f16.to_vec_f32()?);
    ensure!(loaded["d_i32"].dtype() == DType::I32);
    ensure!(loaded["d_i32"].to_vec_i32()? == t_i32.to_vec_i32()?);
    ensure!(loaded["e_strided"].dims() == [4, 3]);
    ensure!(loaded["e_strided"].to_vec_f32()? == t_strided.contiguous()?.to_vec_f32()?);
    Ok(())
}

#[test]
fn test_safetensors_corrupt_truncated_missing_and_unsupported_dtype_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 1. Missing file
    let missing = TempFileGuard::new("nonexistent");
    ensure!(matches!(
        Tensor::load_safetensors(dev, missing.path()),
        Err(TensorError::InvalidArg(_))
    ));

    // 2. Empty 0-byte file
    let f = TempFileGuard::new("corrupt");
    fs::write(f.path(), b"")?;
    ensure!(Tensor::load_safetensors(dev, f.path()).is_err());

    // 3. Corrupt JSON header
    let mut bad_json = Vec::new();
    let junk = b"{not valid json!!!";
    bad_json.extend_from_slice(&(junk.len() as u64).to_le_bytes());
    bad_json.extend_from_slice(junk);
    fs::write(f.path(), &bad_json)?;
    ensure!(Tensor::load_safetensors(dev, f.path()).is_err());

    // 4. Truncated payload
    let valid_t = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0], [4])?;
    Tensor::save_safetensors(f.path(), &[("x", &valid_t)])?;
    let full_bytes = fs::read(f.path())?;
    fs::write(f.path(), &full_bytes[..full_bytes.len() - 4])?;
    ensure!(Tensor::load_safetensors(dev, f.path()).is_err());

    // 5. Valid safetensors file containing unsupported dtype (F64)
    let f64_bytes: Vec<u8> = [1.0_f64, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let raw_f64 = safetensors::serialize(
        vec![("w64", TensorView::new(StDtype::F64, vec![2], &f64_bytes)?)],
        None,
    )?;
    fs::write(f.path(), &raw_f64)?;
    ensure!(matches!(
        Tensor::load_safetensors(dev, f.path()),
        Err(TensorError::InvalidArg(_))
    ));

    // 6. save_safetensors rejects unsupported Tensor dtype (Complex64)
    let c64_t = Tensor::zeros(dev, [4], DType::Complex64)?;
    ensure!(matches!(
        Tensor::save_safetensors(f.path(), &[("c", &c64_t)]),
        Err(TensorError::DType { .. })
    ));
    Ok(())
}

#[test]
fn test_safetensors_cross_device_save_cpu_load_metal_and_reverse() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let tmp1 = TempFileGuard::new("xdev_1");
    let tmp2 = TempFileGuard::new("xdev_2");

    let w_f32 = Tensor::from_slice_f32(cpu, &det_f32(920, 16, 3.0), [4, 4])?;
    let w_bf16 = w_f32.to_dtype(DType::BF16)?;
    let w_f16 = w_f32.to_dtype(DType::F16)?;
    let w_i32 = Tensor::from_slice_i32(cpu, &[3, -2, 1, 0], [4])?;
    Tensor::save_safetensors(
        tmp1.path(),
        &[
            ("f32", &w_f32),
            ("bf16", &w_bf16),
            ("f16", &w_f16),
            ("i32", &w_i32),
        ],
    )?;

    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let on_mtl = Tensor::load_safetensors(&mtl, tmp1.path())?;
        ensure!(on_mtl["f32"].to_vec_f32()? == w_f32.to_vec_f32()?);
        ensure!(on_mtl["bf16"].to_vec_bf16()? == w_bf16.to_vec_bf16()?);
        ensure!(on_mtl["f16"].to_vec_f32()? == w_f16.to_vec_f32()?);
        ensure!(on_mtl["i32"].to_vec_i32()? == w_i32.to_vec_i32()?);

        // Save back from Metal and reload onto CPU
        Tensor::save_safetensors(
            tmp2.path(),
            &[
                ("f32", &on_mtl["f32"]),
                ("bf16", &on_mtl["bf16"]),
                ("f16", &on_mtl["f16"]),
                ("i32", &on_mtl["i32"]),
            ],
        )?;
        let back_cpu = Tensor::load_safetensors(cpu, tmp2.path())?;
        ensure!(back_cpu["f32"].to_vec_f32()? == w_f32.to_vec_f32()?);
        ensure!(back_cpu["bf16"].to_vec_bf16()? == w_bf16.to_vec_bf16()?);
        ensure!(back_cpu["f16"].to_vec_f32()? == w_f16.to_vec_f32()?);
        ensure!(back_cpu["i32"].to_vec_i32()? == w_i32.to_vec_i32()?);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let cpu2 = fresh_cpu_dev()?;
        let loaded = Tensor::load_safetensors(&cpu2, tmp1.path())?;
        ensure!(loaded["f32"].to_vec_f32()? == w_f32.to_vec_f32()?);
        let _ = tmp2.path();
    }
    Ok(())
}

#[test]
fn test_quantization_mlx_affine_and_fp8_tensor_roundtrip() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let (rows, cols) = (8, 64);
    let mut vals = det_f32(930, rows * cols, 0.5);
    // Inject exact zeros to verify exact-zero preservation
    vals[0] = 0.0;
    vals[31] = 0.0;
    vals[64] = 0.0;

    let t = Tensor::from_slice_f32(dev, &vals, [rows, cols])?;
    let t_bf = t.to_dtype(DType::BF16)?;
    let bf_vec = t_bf.to_vec_bf16()?;
    let bf_bytes: Vec<u8> = bf_vec.iter().flat_map(|v| v.to_le_bytes()).collect();

    // MLX Q4 and Q8 roundtrip into Tensor
    for (bits, max_rel_l2) in [(4_u32, 0.08_f64), (8_u32, 0.01_f64)] {
        let (p, s, b) = quantize_bf16_mlx_affine(&bf_bytes, rows, cols, bits, 32)?;
        let dq = dequantize_mlx_affine_f32(&p, &s, &b, rows, cols, bits, 32)?;
        let dq_t = Tensor::from_slice_f32(dev, &dq, [rows, cols])?;
        let diff_sq = t.sub(&dq_t)?.square()?.sum_all()?.item_f32()?;
        let ref_sq = t.square()?.sum_all()?.item_f32()?;
        let rel = (f64::from(diff_sq) / f64::from(ref_sq)).sqrt();
        ensure!(rel < max_rel_l2, "MLX Q{bits} rel_l2={rel}");
        ensure!(dq[0].abs() < 1e-3 && dq[31].abs() < 1e-3);
    }

    // FP8 E4M3 per-tensor roundtrip into Tensor
    let (q8, sc) = quantize_f32_to_f8e4m3_per_tensor(&vals);
    let dq8 = Tensor::from_slice_f32(dev, &dequantize_f8e4m3_to_f32(&q8, sc), [rows, cols])?;
    let diff_sq = t.sub(&dq8)?.square()?.sum_all()?.item_f32()?;
    let ref_sq = t.square()?.sum_all()?.item_f32()?;
    ensure!((f64::from(diff_sq) / f64::from(ref_sq)).sqrt() < 0.05);
    Ok(())
}

// ================================================================================================
// Section G: Linear Algebra, Fused Super-Ops & Spectral Ops (Tests 52-60)
// ================================================================================================

#[test]
fn test_matmul_1d_dot_matvec_vecmat_2d_and_batched_broadcast_4d() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // 1D @ 1D dot -> 0D scalar
    let u = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0], [3])?;
    let v = Tensor::from_slice_f32(dev, &[4.0, -5.0, 6.0], [3])?;
    let dot = u.matmul(&v)?;
    ensure!(dot.rank() == 0 && (dot.item_f32()? - 12.0).abs() < 1e-5);

    // 1D @ 2D and 2D @ 1D
    let m = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?;
    let mv = m.matmul(&u)?;
    ensure!(mv.dims() == [2]);
    assert_parity(
        "matvec",
        &mv.to_vec_f32()?,
        &[14.0, 32.0],
        ParityTolerance::FP32_STRICT,
    )?;
    let w2 = Tensor::from_slice_f32(dev, &[2.0, 3.0], [2])?;
    let vm = w2.matmul(&m)?;
    ensure!(vm.dims() == [3]);
    assert_parity(
        "vecmat",
        &vm.to_vec_f32()?,
        &[14.0, 19.0, 24.0],
        ParityTolerance::FP32_STRICT,
    )?;

    // 3D @ 2D zero-copy 2D flatten fast path
    let a3 = Tensor::from_slice_f32(dev, &det_f32(1001, 2 * 3 * 4, 0.5), [2, 3, 4])?;
    let b2 = Tensor::from_slice_f32(dev, &det_f32(1002, 4 * 5, 0.5), [4, 5])?;
    let c3 = a3.matmul(&b2)?;
    ensure!(c3.dims() == [2, 3, 5]);
    // Verify batch 0 matches 2D matmul of slice 0
    let c3_b0 = a3.narrow(0, 0, 1)?.squeeze(Some(0))?.matmul(&b2)?;
    assert_parity(
        "3d_2d_b0",
        &c3.narrow(0, 0, 1)?.squeeze(Some(0))?.to_vec_f32()?,
        &c3_b0.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // 4D broadcast matmul [2, 1, 3, 4] @ [1, 3, 4, 5] -> [2, 3, 3, 5]
    let a4 = Tensor::from_slice_f32(dev, &det_f32(1003, 24, 0.5), [2, 1, 3, 4])?;
    let b4 = Tensor::from_slice_f32(dev, &det_f32(1004, 60, 0.5), [1, 3, 4, 5])?;
    let c4 = a4.matmul(&b4)?;
    ensure!(c4.dims() == [2, 3, 3, 5]);

    // Strict 3D bmm + error rejections
    let x3 = Tensor::ones(dev, [2, 3, 4], DType::F32)?;
    let y3 = Tensor::ones(dev, [2, 4, 5], DType::F32)?;
    ensure!(x3.bmm(&y3)?.dims() == [2, 3, 5]);
    ensure!(matches!(m.bmm(&m), Err(TensorError::Shape(_))));
    ensure!(matches!(
        x3.bmm(&Tensor::ones(dev, [3, 4, 5], DType::F32)?),
        Err(TensorError::Shape(_))
    ));
    ensure!(matches!(
        m.matmul(&Tensor::ones(dev, [2, 2], DType::F32)?),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_matmul_transposed_scaled_and_matmul_add_inplace() -> Result<()> {
    let dev = shared_cpu_dev()?;
    let a = Tensor::from_slice_f32(dev, &det_f32(1010, 20, 0.5), [4, 5])?;
    let b = Tensor::from_slice_f32(dev, &det_f32(1011, 30, 0.5), [5, 6])?;
    let at = a.t()?.contiguous()?;
    let bt = b.t()?.contiguous()?;
    let ref_ab = a.matmul(&b)?.mul_scalar(0.75)?.to_vec_f32()?;

    assert_parity(
        "mm_nt",
        &a.matmul_transposed_scaled(&bt, false, true, 0.75)?
            .to_vec_f32()?,
        &ref_ab,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "mm_tn",
        &at.matmul_transposed_scaled(&b, true, false, 0.75)?
            .to_vec_f32()?,
        &ref_ab,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_parity(
        "mm_tt",
        &at.matmul_transposed_scaled(&bt, true, true, 0.75)?
            .to_vec_f32()?,
        &ref_ab,
        ParityTolerance::FP32_STRICT,
    )?;

    // matmul_add_inplace accumulates beta=1.0 into existing out buffer
    let out = Tensor::full(dev, [4, 6], 2.5)?;
    let expected_acc = a.matmul(&b)?.add_scalar(2.5)?.to_vec_f32()?;
    a.matmul_add_inplace(&b, &out, false, false)?;
    assert_parity(
        "mm_add_inplace",
        &out.to_vec_f32()?,
        &expected_acc,
        ParityTolerance::FP32_STRICT,
    )?;

    // Rejects non-contiguous out
    let nc_out = Tensor::zeros(dev, [6, 4], DType::F32)?.t()?;
    ensure!(matches!(
        a.matmul_add_inplace(&b, &nc_out, false, false),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_linear_nt_bias_and_linear_nt_bias_gelu_fusion_accuracy() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let x_v = det_f32(1020, 8 * 16, 0.4);
    let w_v = det_f32(1021, 12 * 16, 0.4);
    let b_v = det_f32(1022, 12, 0.2);

    fn check<B: PrimBackend>(
        dev: &Device<B>,
        x_v: &[f32],
        w_v: &[f32],
        b_v: &[f32],
        tag: &str,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let x = Tensor::from_slice_f32(dev, x_v, [8, 16])?;
        let w = Tensor::from_slice_f32(dev, w_v, [12, 16])?;
        let b = Tensor::from_slice_f32(dev, b_v, [12])?;

        let unfused_pre = x.matmul_transposed(&w, false, true)?.add(&b)?;
        let unfused_act = unfused_pre.gelu()?;

        let lin = x.linear_nt_bias(&w, &b)?;
        assert_parity(
            &format!("{tag}_lin"),
            &lin.to_vec_f32()?,
            &unfused_pre.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;

        let (pre, act) = x.linear_nt_bias_gelu(&w, &b)?;
        assert_parity(
            &format!("{tag}_pre"),
            &pre.to_vec_f32()?,
            &unfused_pre.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            &format!("{tag}_act"),
            &act.to_vec_f32()?,
            &unfused_act.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
        Ok((pre.to_vec_f32()?, act.to_vec_f32()?))
    }

    let (cp, ca) = check(cpu, &x_v, &w_v, &b_v, "cpu")?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let (mp, ma) = check(&mtl, &x_v, &w_v, &b_v, "mtl")?;
        assert_parity(
            "lin_gelu_pre_parity",
            &mp,
            &cp,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity(
            "lin_gelu_act_parity",
            &ma,
            &ca,
            ParityTolerance::FP32_STRICT,
        )?;
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(!cp.is_empty() && !ca.is_empty());
    }
    Ok(())
}

#[test]
fn test_einsum_contractions_trace_outer_attention_and_error_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Attention score contraction bhqd,bhkd->bhqk (binary matmul fast path)
    let q = Tensor::from_slice_f32(dev, &det_f32(1030, 2 * 3 * 4 * 5, 0.5), [2, 3, 4, 5])?;
    let k = Tensor::from_slice_f32(dev, &det_f32(1031, 2 * 3 * 6 * 5, 0.5), [2, 3, 6, 5])?;
    let scores = Tensor::einsum("bhqd,bhkd->bhqk", &[&q, &k])?;
    let ref_scores = q.matmul_transposed(&k, false, true)?;
    assert_parity(
        "einsum_attn",
        &scores.to_vec_f32()?,
        &ref_scores.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // 3-operand chain ij,jk,kl->il (general evaluator)
    let a = Tensor::from_slice_f32(dev, &det_f32(1032, 6, 0.5), [2, 3])?;
    let b = Tensor::from_slice_f32(dev, &det_f32(1033, 12, 0.5), [3, 4])?;
    let c = Tensor::from_slice_f32(dev, &det_f32(1034, 8, 0.5), [4, 2])?;
    let abc = Tensor::einsum("ij,jk,kl->il", &[&a, &b, &c])?;
    let ref_abc = a.matmul(&b)?.matmul(&c)?;
    assert_parity(
        "einsum_3op",
        &abc.to_vec_f32()?,
        &ref_abc.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Trace ii-> and transpose ij->ji and implicit output ij,jk
    let sq = Tensor::from_slice_f32(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], [3, 3])?;
    ensure!((Tensor::einsum("ii->", &[&sq])?.item_f32()? - 15.0).abs() < 1e-5);
    ensure!(Tensor::einsum("ij->ji", &[&sq])?.to_vec_f32()? == sq.t()?.contiguous()?.to_vec_f32()?);
    let imp = Tensor::einsum("ij,jk", &[&a, &b])?;
    assert_parity(
        "einsum_implicit",
        &imp.to_vec_f32()?,
        &a.matmul(&b)?.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Error paths
    ensure!(matches!(
        Tensor::einsum("ij,jk->ik", &[&a]),
        Err(TensorError::InvalidArg(_))
    ));
    ensure!(matches!(
        Tensor::einsum("ij->iz", &[&a]),
        Err(TensorError::InvalidArg(_))
    ));
    ensure!(matches!(
        Tensor::einsum("ij,jk->ik", &[&a, &c]),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

#[test]
fn test_cholesky_and_solve_batched_spd_and_singular_rejection() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Construct batched SPD matrix A = M @ M^T + 2*I -> guaranteed positive definite
    let m = Tensor::from_slice_f32(dev, &det_f32(1040, 2 * 4 * 4, 0.5), [2, 4, 4])?;
    let eye = Tensor::eye(dev, 4)?.mul_scalar(2.0)?;
    let spd = m.matmul_transposed(&m, false, true)?.add(&eye)?;

    let l = spd.cholesky()?;
    let recon = l.matmul_transposed(&l, false, true)?;
    assert_parity(
        "cholesky_recon",
        &recon.to_vec_f32()?,
        &spd.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Batched solve with matrix RHS [2, 4, 3] and vector RHS [2, 4]
    let rhs_mat = Tensor::from_slice_f32(dev, &det_f32(1041, 2 * 4 * 3, 1.0), [2, 4, 3])?;
    let x_mat = spd.solve(&rhs_mat)?;
    assert_parity(
        "solve_mat",
        &spd.matmul(&x_mat)?.to_vec_f32()?,
        &rhs_mat.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    let rhs_vec = Tensor::from_slice_f32(dev, &det_f32(1042, 2 * 4, 1.0), [2, 4])?;
    let x_vec = spd.solve(&rhs_vec)?;
    ensure!(x_vec.dims() == [2, 4]);
    let ax = spd.matmul(&x_vec.unsqueeze(-1)?)?.squeeze(Some(-1))?;
    assert_parity(
        "solve_vec",
        &ax.to_vec_f32()?,
        &rhs_vec.to_vec_f32()?,
        ParityTolerance::FP32_STRICT,
    )?;

    // Non-SPD matrix rejected by cholesky; singular matrix rejected by solve; non-square rejected
    let not_spd = Tensor::from_slice_f32(dev, &[-1.0, 0.0, 0.0, 1.0], [2, 2])?;
    ensure!(matches!(
        not_spd.cholesky(),
        Err(TensorError::InvalidArg(_))
    ));
    let singular = Tensor::from_slice_f32(dev, &[1.0, 2.0, 2.0, 4.0], [2, 2])?;
    let b_s = Tensor::ones(dev, [2, 1], DType::F32)?;
    ensure!(matches!(
        singular.solve(&b_s),
        Err(TensorError::InvalidArg(_))
    ));
    let rect = Tensor::ones(dev, [2, 3], DType::F32)?;
    ensure!(matches!(rect.cholesky(), Err(TensorError::Shape(_))));
    ensure!(matches!(rect.solve(&b_s), Err(TensorError::Shape(_))));
    Ok(())
}

#[test]
fn test_im2col_2d_and_col2im_2d_adjoint_and_stride_padding_dilation() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let (n, c_in, h_in, w_in) = (2, 3, 5, 6);
    let (kh, kw, sh, sw, ph, pw, dh, dw) = (3, 2, 2, 1, 1, 1, 2, 1);
    let h_out = (h_in + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    let w_out = (w_in + 2 * pw - dw * (kw - 1) - 1) / sw + 1;
    let x_v = det_f32(1050, n * c_in * h_in * w_in, 1.0);
    let g_v = det_f32(1051, (c_in * kh * kw) * (n * h_out * w_out), 1.0);

    fn run<B: PrimBackend>(
        dev: &Device<B>,
        x_v: &[f32],
        g_v: &[f32],
        h_out: usize,
        w_out: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let x = Tensor::from_slice_f32(dev, x_v, [2, 3, 5, 6])?;
        let g = Tensor::from_slice_f32(dev, g_v, [3 * 3 * 2, 2 * h_out * w_out])?;
        let col = x.im2col_2d(3, 2, h_out, w_out, 2, 1, 1, 1, 2, 1)?;
        let dx = g.col2im_2d(2, 3, 5, 6, 3, 2, h_out, w_out, 2, 1, 1, 1, 2, 1)?;

        // Linear adjoint check: <im2col(x), g> == <x, col2im(g)>
        let lhs = col.mul(&g)?.sum_all()?.item_f32()?;
        let rhs = x.mul(&dx)?.sum_all()?.item_f32()?;
        ensure!(
            (lhs - rhs).abs() < 1e-3,
            "im2col/col2im adjoint mismatch: {lhs} vs {rhs}"
        );
        Ok((col.to_vec_f32()?, dx.to_vec_f32()?))
    }

    let (c_col, c_dx) = run(cpu, &x_v, &g_v, h_out, w_out)?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let (m_col, m_dx) = run(&mtl, &x_v, &g_v, h_out, w_out)?;
        assert_parity(
            "im2col_parity",
            &m_col,
            &c_col,
            ParityTolerance::FP32_STRICT,
        )?;
        assert_parity("col2im_parity", &m_dx, &c_dx, ParityTolerance::FP32_STRICT)?;
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(!c_col.is_empty() && !c_dx.is_empty());
    }
    Ok(())
}

#[test]
fn test_fused_rmsnorm_layernorm_swiglu_adaln_fwd_bwd_and_adamw() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let x_v = det_f32(1060, 2 * 4 * 8, 0.7);
    let dy_v = det_f32(1061, 2 * 4 * 8, 0.5);
    let w_v = det_f32(1062, 8, 0.8);
    let b_v = det_f32(1063, 8, 0.3);
    let up_v = det_f32(1064, 2 * 4 * 8, 0.7);
    let mod_v = det_f32(1065, 2 * 24, 0.4);

    fn run<B: PrimBackend>(
        dev: &Device<B>,
        x_v: &[f32],
        dy_v: &[f32],
        w_v: &[f32],
        b_v: &[f32],
        up_v: &[f32],
        mod_v: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let x = Tensor::from_slice_f32(dev, x_v, [2, 4, 8])?;
        let dy = Tensor::from_slice_f32(dev, dy_v, [2, 4, 8])?;
        let w = Tensor::from_slice_f32(dev, w_v, [8])?;
        let b = Tensor::from_slice_f32(dev, b_v, [8])?;
        let up = Tensor::from_slice_f32(dev, up_v, [2, 4, 8])?;
        let mod_all = Tensor::from_slice_f32(dev, mod_v, [2, 24])?;

        // RMSNorm fwd/bwd
        let (ry, rstd) = x.rms_norm_fwd(Some(&w), 1e-5)?;
        let (rdx, rdw) = Tensor::rms_norm_bwd(&dy, &x, Some(&w), &rstd, true, true)?;

        // LayerNorm fwd/bwd
        let (ly, lmean, lrstd) = x.layer_norm_fwd(Some(&w), Some(&b), 1e-5)?;
        let (ldx, ldw, ldb) =
            Tensor::layer_norm_bwd(&dy, &x, Some(&w), &lmean, &lrstd, true, true, true)?;

        // SwiGLU fwd/bwd + SiLU/GeLU bwd
        let sy = x.swiglu_fwd(&up)?;
        let (sdg, sdu) = Tensor::swiglu_bwd(&dy, &x, &up)?;
        let silu_dx = dy.silu_bwd(&x)?;
        let gelu_dx = dy.gelu_bwd(&x)?;

        // adaLN modulation fwd/bwd
        let ay = x.adaln_mod_fwd(&mod_all, 0, 8)?;
        let (adx, admod) = Tensor::adaln_mod_bwd(&dy, &x, &mod_all, 0, 8, true, true)?;

        // AdamW in-place step
        let param = Tensor::from_slice_f32(dev, x_v, [64])?;
        let grad = Tensor::from_slice_f32(dev, dy_v, [64])?;
        let m = Tensor::zeros(dev, [64], DType::F32)?;
        let v = Tensor::zeros(dev, [64], DType::F32)?;
        param.adamw_step_inplace(&grad, &m, &v, 1e-2, 0.9, 0.999, 1e-8, 0.01, 0.1, 0.001)?;

        Ok(vec![
            ry.to_vec_f32()?,
            rdx.ok_or_else(|| anyhow::anyhow!("missing rdx"))?
                .to_vec_f32()?,
            rdw.ok_or_else(|| anyhow::anyhow!("missing rdw"))?
                .to_vec_f32()?,
            ly.to_vec_f32()?,
            ldx.ok_or_else(|| anyhow::anyhow!("missing ldx"))?
                .to_vec_f32()?,
            ldw.ok_or_else(|| anyhow::anyhow!("missing ldw"))?
                .to_vec_f32()?,
            ldb.ok_or_else(|| anyhow::anyhow!("missing ldb"))?
                .to_vec_f32()?,
            sy.to_vec_f32()?,
            sdg.to_vec_f32()?,
            sdu.to_vec_f32()?,
            silu_dx.to_vec_f32()?,
            gelu_dx.to_vec_f32()?,
            ay.to_vec_f32()?,
            adx.ok_or_else(|| anyhow::anyhow!("missing adx"))?
                .to_vec_f32()?,
            admod
                .ok_or_else(|| anyhow::anyhow!("missing admod"))?
                .to_vec_f32()?,
            param.to_vec_f32()?,
            m.to_vec_f32()?,
            v.to_vec_f32()?,
        ])
    }

    let c_outs = run(cpu, &x_v, &dy_v, &w_v, &b_v, &up_v, &mod_v)?;
    // Verify SwiGLU forward matches unfused silu(x) * up
    let unfused_sw = Tensor::from_slice_f32(cpu, &x_v, [2, 4, 8])?
        .silu()?
        .mul(&Tensor::from_slice_f32(cpu, &up_v, [2, 4, 8])?)?
        .to_vec_f32()?;
    assert_parity(
        "swiglu_vs_unfused",
        &c_outs[7],
        &unfused_sw,
        ParityTolerance::FP32_STRICT,
    )?;

    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let m_outs = run(&mtl, &x_v, &dy_v, &w_v, &b_v, &up_v, &mod_v)?;
        for (i, (m, c)) in m_outs.iter().zip(&c_outs).enumerate() {
            assert_parity(&format!("fused_op_parity_{i}"), m, c, FP32_RELAXED)?;
        }
    }
    Ok(())
}

#[test]
fn test_fused_sdpa_fwd_bwd_causal_gqa_cpu_vs_metal_parity() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let (b, h_q, s, d) = (1, 2, 8, 16);
    let scale = 1.0 / (d as f32).sqrt();
    let n = b * h_q * s * d;
    let q_v = det_f32(1070, n, 0.35);
    let k_v = det_f32(1071, n, 0.35);
    let v_v = det_f32(1072, n, 0.35);
    let do_v = det_f32(1073, n, 0.35);

    fn run<B: PrimBackend>(
        dev: &Device<B>,
        q_v: &[f32],
        k_v: &[f32],
        v_v: &[f32],
        do_v: &[f32],
        scale: f32,
    ) -> Result<Vec<Vec<f32>>> {
        let mut outs = Vec::new();
        for is_causal in [false, true] {
            // BHSD layout
            let q = Tensor::from_slice_f32(dev, q_v, [1, 2, 8, 16])?;
            let k = Tensor::from_slice_f32(dev, k_v, [1, 2, 8, 16])?;
            let v = Tensor::from_slice_f32(dev, v_v, [1, 2, 8, 16])?;
            let d_o = Tensor::from_slice_f32(dev, do_v, [1, 2, 8, 16])?;
            let (o, lse) = Tensor::sdpa_fwd(&q, &k, &v, is_causal, scale)?;
            let (dq, dk, dv) = Tensor::sdpa_bwd(&q, &k, &v, &o, &d_o, &lse, is_causal, scale)?;

            // Verify forward against naive matmul -> causal_softmax -> matmul
            let ref_o = q
                .matmul_transposed_scaled(&k, false, true, scale)?
                .causal_softmax(is_causal)?
                .matmul(&v)?;
            assert_parity(
                &format!("sdpa_fwd_ref_c{is_causal}"),
                &o.to_vec_f32()?,
                &ref_o.to_vec_f32()?,
                FP32_RELAXED,
            )?;

            outs.push(o.to_vec_f32()?);
            outs.push(dq.to_vec_f32()?);
            outs.push(dk.to_vec_f32()?);
            outs.push(dv.to_vec_f32()?);

            // BSHD zero-transpose layout (when native BSHD fused kernel is available)
            if dev.prim_ops().has_sdpa_bshd_fused() {
                let qb = q.transpose(1, 2)?.contiguous()?;
                let kb = k.transpose(1, 2)?.contiguous()?;
                let vb = v.transpose(1, 2)?.contiguous()?;
                let dob = d_o.transpose(1, 2)?.contiguous()?;
                let (ob, lseb) = Tensor::sdpa_bshd_fwd(&qb, &kb, &vb, is_causal, scale)?;
                let (dqb, dkb, dvb) =
                    Tensor::sdpa_bshd_bwd(&qb, &kb, &vb, &ob, &dob, &lseb, is_causal, scale)?;
                assert_parity(
                    &format!("sdpa_bshd_vs_bhsd_c{is_causal}"),
                    &ob.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                    &o.to_vec_f32()?,
                    FP32_RELAXED,
                )?;
                assert_parity(
                    &format!("sdpa_bshd_dq_c{is_causal}"),
                    &dqb.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                    &dq.to_vec_f32()?,
                    FP32_RELAXED,
                )?;
                assert_parity(
                    &format!("sdpa_bshd_dk_c{is_causal}"),
                    &dkb.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                    &dk.to_vec_f32()?,
                    FP32_RELAXED,
                )?;
                assert_parity(
                    &format!("sdpa_bshd_dv_c{is_causal}"),
                    &dvb.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                    &dv.to_vec_f32()?,
                    FP32_RELAXED,
                )?;
            }
        }

        // GQA forward (h_q = 4, h_kv = 2)
        let q_gqa = Tensor::from_slice_f32(dev, &det_f32(1074, 4 * 8 * 16, 0.3), [1, 4, 8, 16])?;
        let k_gqa = Tensor::from_slice_f32(dev, k_v, [1, 2, 8, 16])?;
        let v_gqa = Tensor::from_slice_f32(dev, v_v, [1, 2, 8, 16])?;
        let (o_gqa, _) = Tensor::sdpa_fwd(&q_gqa, &k_gqa, &v_gqa, true, scale)?;
        outs.push(o_gqa.to_vec_f32()?);
        Ok(outs)
    }

    let c_outs = run(cpu, &q_v, &k_v, &v_v, &do_v, scale)?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let m_outs = run(&mtl, &q_v, &k_v, &v_v, &do_v, scale)?;
        for (i, (m, c)) in m_outs.iter().zip(&c_outs).enumerate() {
            assert_parity(&format!("sdpa_parity_{i}"), m, c, FP32_RELAXED)?;
        }
        // Also verify Metal 4 NAX BSHD FlashAttention-2 (d=32) when available
        if mtl.prim_ops().has_sdpa_bshd_nax(32) {
            let n32 = 8 * 2 * 32;
            let q32 = Tensor::from_slice_f32(&mtl, &det_f32(1075, n32, 0.3), [1, 8, 2, 32])?;
            let k32 = Tensor::from_slice_f32(&mtl, &det_f32(1076, n32, 0.3), [1, 8, 2, 32])?;
            let v32 = Tensor::from_slice_f32(&mtl, &det_f32(1077, n32, 0.3), [1, 8, 2, 32])?;
            let do32 = Tensor::from_slice_f32(&mtl, &det_f32(1078, n32, 0.3), [1, 8, 2, 32])?;
            let sc32 = 1.0 / (32.0_f32).sqrt();
            let (o_nax, lse_nax) = Tensor::sdpa_bshd_nax_fwd(&q32, &k32, &v32, true, sc32)?;
            let (dq_nax, dk_nax, dv_nax) =
                Tensor::sdpa_bshd_nax_bwd(&q32, &k32, &v32, &o_nax, &do32, &lse_nax, true, sc32)?;
            let (o_bhsd, lse_bhsd) = Tensor::sdpa_fwd(
                &q32.transpose(1, 2)?.contiguous()?,
                &k32.transpose(1, 2)?.contiguous()?,
                &v32.transpose(1, 2)?.contiguous()?,
                true,
                sc32,
            )?;
            let (dq_b, dk_b, dv_b) = Tensor::sdpa_bwd(
                &q32.transpose(1, 2)?.contiguous()?,
                &k32.transpose(1, 2)?.contiguous()?,
                &v32.transpose(1, 2)?.contiguous()?,
                &o_bhsd,
                &do32.transpose(1, 2)?.contiguous()?,
                &lse_bhsd,
                true,
                sc32,
            )?;
            assert_parity(
                "sdpa_nax_o",
                &o_nax.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                &o_bhsd.to_vec_f32()?,
                FP32_RELAXED,
            )?;
            assert_parity(
                "sdpa_nax_dq",
                &dq_nax.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                &dq_b.to_vec_f32()?,
                FP32_RELAXED,
            )?;
            assert_parity(
                "sdpa_nax_dk",
                &dk_nax.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                &dk_b.to_vec_f32()?,
                FP32_RELAXED,
            )?;
            assert_parity(
                "sdpa_nax_dv",
                &dv_nax.transpose(1, 2)?.contiguous()?.to_vec_f32()?,
                &dv_b.to_vec_f32()?,
                FP32_RELAXED,
            )?;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(!c_outs.is_empty());
    }
    Ok(())
}

#[test]
fn test_spectral_rfft_irfft_stft_istft_roundtrip_and_errors() -> Result<()> {
    let dev = shared_cpu_dev()?;

    // Even & odd lengths rfft -> irfft roundtrip
    for n in [16_usize, 15] {
        let sig = Tensor::from_slice_f32(dev, &det_f32(1080 + n as u64, 2 * n, 1.0), [2, n])?;
        let spec = sig.rfft()?;
        ensure!(spec.dims() == [2, n / 2 + 1, 2]);
        let recon = spec.irfft(Some(n))?;
        assert_parity(
            &format!("rfft_irfft_{n}"),
            &recon.to_vec_f32()?,
            &sig.to_vec_f32()?,
            ParityTolerance::FP32_STRICT,
        )?;
    }

    // 2D STFT -> iSTFT roundtrip on interior (away from tapered boundaries)
    let sig_len = 256;
    let n_fft = 64;
    let hop = 16;
    let wav = Tensor::from_slice_f32(dev, &det_f32(1090, 2 * sig_len, 1.0), [2, sig_len])?;
    let stft = wav.stft(n_fft, hop, None)?;
    ensure!(stft.dims() == [2, (sig_len - n_fft) / hop + 1, n_fft / 2 + 1, 2]);
    let istft = stft.istft(n_fft, hop, None, Some(sig_len))?;
    let wav_v = wav.to_vec_f32()?;
    let rec_v = istft.to_vec_f32()?;
    for b in 0..2 {
        assert_parity(
            &format!("stft_istft_b{b}"),
            &rec_v[b * sig_len + n_fft..(b + 1) * sig_len - n_fft],
            &wav_v[b * sig_len + n_fft..(b + 1) * sig_len - n_fft],
            ParityTolerance::FP32_STRICT,
        )?;
    }

    // Error paths
    ensure!(matches!(
        wav.stft(0, 16, None),
        Err(TensorError::InvalidArg(_))
    ));
    ensure!(matches!(
        wav.stft(512, 16, None),
        Err(TensorError::Shape(_))
    ));
    ensure!(matches!(
        wav.stft(64, 16, Some(&[1.0; 32])),
        Err(TensorError::InvalidArg(_))
    ));
    ensure!(matches!(
        Tensor::full(dev, Shape::scalar(), 1.0)?.rfft(),
        Err(TensorError::Shape(_))
    ));
    Ok(())
}

// ================================================================================================
// Section H: CachingAllocator, Lazy Batch Queue, ResourceLifecycle & Matmul Parity (Tests 61-65)
// ================================================================================================

#[test]
fn test_size_class_bytes_alignment_monotonicity_and_fragmentation_bound() -> Result<()> {
    let probe = [
        0_usize, 1, 16, 255, 256, 257, 1024, 4095, 4096, 4097, 5000, 8192, 65_537, 1_000_000,
    ];
    let mut prev = 0_usize;
    for &n in &probe {
        let bucket = size_class_bytes(n);
        ensure!(bucket >= ARENA_ALIGN);
        ensure!(bucket.is_multiple_of(ARENA_ALIGN));
        ensure!(bucket >= n);
        ensure!(bucket >= prev, "size_class_bytes not monotonic at {n}");
        if n > 4096 {
            // Current step = pow >> 2 caps internal fragmentation at <= 50% (1.5x) right above
            // 2^k boundaries (e.g., 4097 -> 6144; doc comment claims 25%, documented finding).
            ensure!(
                bucket * 2 <= n * 3,
                "size_class_bytes({n}) = {bucket} exceeds 1.5x cap"
            );
        }
        prev = bucket;
    }
    Ok(())
}

#[test]
fn test_caching_allocator_bucket_isolation_by_placement_and_max_cache_eviction() -> Result<()> {
    let backend = Arc::new(CpuContext::new());
    let alloc = CachingAllocator::with_max_cached_bytes(Arc::clone(&backend), 1024);

    // Allocate & drop a 512B Host buffer -> cached
    let h1 = alloc.alloc(512, Placement::Host)?;
    ensure!(alloc.stats().live_bytes == 512 && alloc.stats().cache_misses == 1);
    drop(h1);
    ensure!(alloc.stats().live_bytes == 0 && alloc.stats().cached_bytes == 512);

    // Allocating a 512B Device buffer MUST NOT reuse the Host bucket!
    let d1 = alloc.alloc(512, Placement::Device)?;
    ensure!(
        alloc.stats().cache_hits == 0 && alloc.stats().cache_misses == 2,
        "Host and Device placements must use separate buckets"
    );
    drop(d1);
    ensure!(alloc.stats().cached_bytes == 1024);

    // Reallocating 512B Host hits cache
    let h2 = alloc.alloc(512, Placement::Host)?;
    ensure!(alloc.stats().cache_hits == 1);
    // Allocating a 2048B buffer (> max_cached_bytes=1024) evicts immediately on drop
    let big = alloc.alloc(2048, Placement::Host)?;
    ensure!(alloc.stats().peak_live_bytes == 2560);
    drop(big);
    drop(h2);
    ensure!(alloc.stats().live_bytes == 0 && alloc.stats().cached_bytes == 1024);

    alloc.trim();
    ensure!(alloc.stats().cached_bytes == 0);
    ensure!(
        backend.current_allocated_bytes() == 0,
        "expected zero backend bytes after trim"
    );
    Ok(())
}

#[test]
fn test_device_resource_lifecycle_flush_reclaim_zero_leak_cpu_and_metal() -> Result<()> {
    fn verify_lifecycle<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
        for _ in 0..20 {
            let a = Tensor::ones(dev, [16, 32], DType::F32)?;
            let b = a.mul_scalar(2.0)?.add(&a)?;
            let s = b.sum_all()?.item_f32()?;
            ensure!((s - 3.0 * 512.0).abs() < 1e-3);
        }
        dev.flush_pending()?;
        let pre = dev.resource_snapshot();
        ensure!(
            pre.live_bytes.bytes() == 0,
            "{label}: live bytes leaked: {:?}",
            pre.live_bytes
        );
        ensure!(
            pre.hit_rate_pct() > 50.0,
            "{label}: expected cache reuse > 50%, got {:.1}%",
            pre.hit_rate_pct()
        );
        ensure!(pre.peak_live_bytes.bytes() > 0);

        dev.reclaim_idle()?;
        let post = dev.resource_snapshot();
        ensure!(
            post.is_fully_reclaimed(),
            "{label}: expected full reclamation, got {post:?}"
        );
        Ok(())
    }

    let cpu = fresh_cpu_dev()?;
    verify_lifecycle(&cpu, "cpu")?;
    ensure!(cpu.backend().current_allocated_bytes() == 0);

    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        verify_lifecycle(&mtl, "metal")?;
    }
    Ok(())
}

#[test]
fn test_lazy_gpu_batch_queue_auto_flush_and_waw_raw_hazards_over_300_ops() -> Result<()> {
    fn run_long_chain<B: PrimBackend>(dev: &Device<B>) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut x = Tensor::from_slice_f32(dev, &[1.0, -2.0, 0.5, 3.0], [2, 2])?;
        let step = Tensor::from_slice_f32(dev, &[0.01, -0.02, 0.03, -0.01], [2, 2])?;
        let acc = Tensor::zeros(dev, [2, 2], DType::F32)?;
        let eye = Tensor::eye(dev, 2)?;
        // > 300 queued ops (> MAX_QUEUED_GPU_OPS = 256) with RAW + WAW hazards on `acc`
        for _ in 0..160 {
            x = x.add(&step)?;
            x.matmul_add_inplace(&eye, &acc, false, false)?;
        }
        Ok((x.to_vec_f32()?, acc.to_vec_f32()?))
    }

    let cpu = fresh_cpu_dev()?;
    let (cx, cacc) = run_long_chain(&cpu)?;
    ensure!((cx[0] - (1.0 + 160.0 * 0.01)).abs() < 1e-4);

    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let (mx, macc) = run_long_chain(&mtl)?;
        assert_parity("long_chain_x", &mx, &cx, FP32_RELAXED)?;
        assert_parity("long_chain_acc", &macc, &cacc, FP32_RELAXED)?;
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(cacc.len() == 4);
    }
    Ok(())
}

#[test]
fn test_matmul_cpu_vs_metal_parity_across_all_layouts_and_dtypes() -> Result<()> {
    let cpu = shared_cpu_dev()?;
    let a_v = det_f32(1100, 2 * 5 * 7, 0.4);
    let b_v = det_f32(1101, 2 * 7 * 6, 0.4);
    let bt_v = det_f32(1102, 2 * 6 * 7, 0.4);
    let at_v = det_f32(1103, 2 * 7 * 5, 0.4);
    let bshd_a = det_f32(1104, 2 * 6 * 2 * 8, 0.4);
    let bshd_b = det_f32(1105, 2 * 6 * 2 * 8, 0.4);

    fn run<B: PrimBackend>(
        dev: &Device<B>,
        a_v: &[f32],
        b_v: &[f32],
        bt_v: &[f32],
        at_v: &[f32],
        bshd_a: &[f32],
        bshd_b: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let a = Tensor::from_slice_f32(dev, a_v, [2, 5, 7])?;
        let b = Tensor::from_slice_f32(dev, b_v, [2, 7, 6])?;
        let bt = Tensor::from_slice_f32(dev, bt_v, [2, 6, 7])?;
        let at = Tensor::from_slice_f32(dev, at_v, [2, 7, 5])?;

        // Strided BSHD head GEMM: Q[2, 6, 2, 8] @ K[2, 6, 2, 8]^T -> [2, 2, 6, 6]
        let qa = Tensor::from_slice_f32(dev, bshd_a, [2, 6, 2, 8])?;
        let kb = Tensor::from_slice_f32(dev, bshd_b, [2, 6, 2, 8])?;
        let strided = qa.bmm_strided(
            &kb,
            [2, 2, 6, 6],
            2,
            2,
            6,
            6,
            8,
            false,
            true,
            (6 * 16, 8, 16),
            (6 * 16, 8, 16),
            (2 * 36, 36, 6),
            0.25,
        )?;

        Ok(vec![
            a.bmm(&b)?.to_vec_f32()?,
            a.matmul_transposed_scaled(&bt, false, true, 0.5)?
                .to_vec_f32()?,
            at.matmul_transposed_scaled(&b, true, false, 1.5)?
                .to_vec_f32()?,
            at.matmul_transposed_scaled(&bt, true, true, -0.75)?
                .to_vec_f32()?,
            strided.to_vec_f32()?,
            a.to_dtype(DType::BF16)?
                .bmm(&b.to_dtype(DType::BF16)?)?
                .to_vec_f32()?,
            a.to_dtype(DType::F16)?
                .bmm(&b.to_dtype(DType::F16)?)?
                .to_vec_f32()?,
        ])
    }

    let c_outs = run(cpu, &a_v, &b_v, &bt_v, &at_v, &bshd_a, &bshd_b)?;
    #[cfg(target_os = "macos")]
    {
        let mtl = fresh_metal_dev()?;
        let m_outs = run(&mtl, &a_v, &b_v, &bt_v, &at_v, &bshd_a, &bshd_b)?;
        for (i, (m, c)) in m_outs.iter().zip(&c_outs).enumerate() {
            let tol = if i >= 5 {
                ParityTolerance::BF16_TRAIN
            } else {
                ParityTolerance::FP32_STRICT
            };
            assert_parity(&format!("matmul_parity_{i}"), m, c, tol)?;
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        ensure!(c_outs.len() == 7);
    }
    Ok(())
}
