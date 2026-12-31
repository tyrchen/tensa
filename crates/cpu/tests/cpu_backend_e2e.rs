//! Domain D11 E2E tests for `tensa-cpu` and `tensa-core` backend contracts (`clade:VP-50`).
//!
//! Covers buffer placements, zero-length and unaligned sub-slice boundaries, neighbor-byte
//! isolation, `zero_buffer` / `fill_u32_buffer` trailing-byte invariants, partial device byte
//! transfers, allocator zero-leak accounting, command batch encoding & uniform limits, core
//! domain types, `QuantWeight` / `Fp8Weight` / `SafetensorsRepo`, SIMD/GEMM/SDPA kernels, and
//! `ModelRuntime` primitives.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Result, ensure};
use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::{
    ARENA_ALIGN, AtomicScratchArena, Axis, Backend, BackendError, BatchOptions, ByteSize,
    CommandList, DType, DeviceBuffer, DeviceKind, DeviceView, DomainValidationError, Epsilon,
    Fp8ScaleGranularity, Fp8Weight, KernelEncoder, KernelLibrary, LearningRate, LifecycleState,
    LiveResourceSnapshot, ModelRuntime, NonZeroDim, PendingWork, Placement, Probability,
    QuantWeight, ResidencySet, SafetensorsRepo, ScratchArena, Seed, StepCount, TrainPhase,
    WeightDecay, dequantize_f8e4m3_to_f32, dequantize_mlx_affine_f32, f8e4m3_to_f32,
    quantize_bf16_mlx_affine, quantize_f32_to_f8e4m3_per_tensor,
};
use tensa_cpu::{
    CpuContext, CpuLibrary, GemmEngine, bf16_gemm_nn, bf16_gemm_nt, bf16_gemm_tn_f32,
    pcore_thread_count, sdpa_bshd_bwd_f32, sdpa_bshd_fwd_f32, sgemm_f32_with_engine,
    sgemm_strided_f32, simd,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self> {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tensa_cpu_e2e_{tag}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn lcg_f32_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn ref_gemm_f64(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c_init: &[f32],
    ldc: usize,
) -> Vec<f32> {
    let mut out = c_init.to_vec();
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                let av = if trans_a {
                    a[p * lda + i]
                } else {
                    a[i * lda + p]
                };
                let bv = if trans_b {
                    b[j * ldb + p]
                } else {
                    b[p * ldb + j]
                };
                acc += f64::from(av) * f64::from(bv);
            }
            let prev = f64::from(c_init[i * ldc + j]);
            out[i * ldc + j] = (f64::from(alpha) * acc + f64::from(beta) * prev) as f32;
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------
// 1-12: Buffer placements, zero-length, alignment, sub-slice isolation, zero/fill/transfer, leaks
// ------------------------------------------------------------------------------------------------

#[test]
fn test_placement_host_device_untracked_access_contracts() -> Result<()> {
    let ctx = CpuContext::new();

    let mut host = ctx.alloc_zeroed_buffer(64, Placement::Host)?;
    ensure!(host.placement() == Placement::Host);
    ensure!(host.view().as_host_bytes().is_some());
    ensure!(host.view().gpu_address().is_some());
    host.write_slice(&[1_u32, 2, 3, 4])?;
    ensure!(host.as_typed_slice::<u32>(4)? == &[1, 2, 3, 4]);
    ensure!(host.read_scalar::<u32>(2)? == 3);
    let mut tmp = [0_u32; 2];
    host.read_into(&mut tmp)?;
    ensure!(tmp == [1, 2]);
    ensure!(host.as_bytes()?.len() == 64);
    ensure!(host.as_mut_bytes()?.len() == 64);

    for placement in [Placement::Device, Placement::DeviceUntracked] {
        let mut dev_buf = ctx.alloc_zeroed_buffer(64, placement)?;
        ensure!(dev_buf.placement() == placement);
        ensure!(dev_buf.view().as_host_bytes().is_none());
        ensure!(dev_buf.view().gpu_address().is_some());
        ensure!(matches!(
            dev_buf.as_bytes(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            dev_buf.as_mut_bytes(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            dev_buf.to_vec::<u32>(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            dev_buf.write_slice(&[1_u32]),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            dev_buf.read_scalar::<u32>(0),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            dev_buf.as_typed_slice::<u32>(1),
            Err(BackendError::InvalidArgs { .. })
        ));
        let mut out = [0_u32; 1];
        ensure!(matches!(
            dev_buf.read_into(&mut out),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
    Ok(())
}

#[test]
fn test_zero_length_buffers_across_all_placements() -> Result<()> {
    let ctx = CpuContext::new();

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut b = ctx.alloc_buffer(0, placement)?;
        ensure!(b.len_bytes() == 0);
        ensure!(b.is_empty());
        ensure!(b.view().is_empty());
        ensure!(b.slice(0, 0)?.is_empty());
        ensure!(b.slice_owned(0, 0)?.is_empty());
        ensure!(matches!(
            b.slice(0, 1),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            b.slice_owned(1, 0),
            Err(BackendError::InvalidArgs { .. })
        ));
        ctx.zero_buffer(&mut b)?;
        ctx.fill_u32_buffer(&mut b, 0xDEAD_BEEF)?;
        ctx.write_device_bytes_at(&mut b, 0, &[])?;
        let mut empty = [];
        ctx.read_device_bytes_at(&b, 0, &mut empty)?;

        let z = ctx.alloc_zeroed_buffer(0, placement)?;
        ensure!(z.is_empty());
    }

    let empty_host = ctx.buffer_from_slice::<u32>(&[])?;
    ensure!(empty_host.is_empty());
    ensure!(empty_host.to_vec::<u32>()?.is_empty());
    ensure!(empty_host.as_bytes()?.is_empty());
    ensure!(empty_host.as_typed_slice::<u64>(0)?.is_empty());
    ensure!(matches!(
        empty_host.read_scalar::<u8>(0),
        Err(BackendError::InvalidArgs { .. })
    ));

    let empty_dev = ctx.device_buffer_from_slice::<f32>(&[])?;
    ensure!(empty_dev.is_empty());
    ensure!(empty_dev.placement() == Placement::Device);
    Ok(())
}

#[test]
fn test_buffer_256_byte_alignment_and_typed_slice_alignment_rejection() -> Result<()> {
    let ctx = CpuContext::new();
    for size in [1_usize, 17, 64, 255, 4096] {
        let buf = ctx.alloc_zeroed_buffer(size, Placement::Host)?;
        let addr = buf
            .view()
            .gpu_address()
            .ok_or_else(|| anyhow::anyhow!("missing CpuView address"))?;
        ensure!(
            (addr as usize).is_multiple_of(ARENA_ALIGN),
            "buffer of size {size} at 0x{addr:x} not {ARENA_ALIGN}-byte aligned"
        );
    }

    let data: Vec<u8> = (0_u8..64).collect();
    let buf = ctx.buffer_from_slice(&data)?;
    ensure!(buf.as_typed_slice::<u64>(8)?.len() == 8);

    // Offset by 1 byte breaks 4-byte u32 alignment for zero-copy as_typed_slice
    let unaligned = buf.slice_owned(1, 16)?;
    ensure!(matches!(
        unaligned.as_typed_slice::<u32>(4),
        Err(BackendError::InvalidArgs { .. })
    ));
    // u8 has 1-byte alignment and succeeds
    ensure!(unaligned.as_typed_slice::<u8>(16)? == &data[1..17]);
    // to_vec safely copies unaligned bytes into aligned Vec<u32>
    let copied = unaligned.to_vec::<u32>()?;
    ensure!(copied.len() == 4);
    ensure!(copied[0] == u32::from_ne_bytes([1, 2, 3, 4]));
    Ok(())
}

#[test]
fn test_slice_owned_chained_offsets_and_neighbor_byte_isolation() -> Result<()> {
    let ctx = CpuContext::new();
    let initial: Vec<u8> = (0_u8..64).map(|i| 0xA0_u8.wrapping_add(i)).collect();
    let parent = ctx.buffer_from_slice(&initial)?;

    let mid = parent.slice_owned(8, 40)?; // parent[8..48]
    let mut leaf = mid.slice_owned(4, 16)?; // parent[12..28]

    // 1. write_slice on leaf
    leaf.write_slice(&[0x1122_3344_u32, 0x5566_7788_u32])?;
    let parent_bytes = parent.as_bytes()?;
    ensure!(&parent_bytes[..12] == &initial[..12]);
    ensure!(&parent_bytes[12..16] == &0x1122_3344_u32.to_ne_bytes());
    ensure!(&parent_bytes[16..20] == &0x5566_7788_u32.to_ne_bytes());
    ensure!(&parent_bytes[20..64] == &initial[20..64]);

    // 2. fill_u32_buffer on leaf
    ctx.fill_u32_buffer(&mut leaf, 0xCAFE_BABE)?;
    let parent_bytes = parent.as_bytes()?;
    ensure!(&parent_bytes[..12] == &initial[..12]);
    for &chunk in parent_bytes[12..28].as_chunks::<4>().0 {
        ensure!(chunk == 0xCAFE_BABE_u32.to_ne_bytes());
    }
    ensure!(&parent_bytes[28..64] == &initial[28..64]);

    // 3. zero_buffer on leaf
    ctx.zero_buffer(&mut leaf)?;
    let parent_bytes = parent.as_bytes()?;
    ensure!(&parent_bytes[..12] == &initial[..12]);
    ensure!(parent_bytes[12..28].iter().all(|&b| b == 0));
    ensure!(&parent_bytes[28..64] == &initial[28..64]);
    Ok(())
}

#[test]
fn test_slice_and_subslice_overflow_and_equality_semantics() -> Result<()> {
    let ctx = CpuContext::new();
    let a = ctx.buffer_from_slice(&[1_u32; 16])?;
    let b = ctx.buffer_from_slice(&[1_u32; 16])?;

    ensure!(matches!(
        a.slice(usize::MAX, 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        a.slice(16, usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        a.slice_owned(usize::MAX, 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        a.view().subslice(usize::MAX, 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        a.view().subslice(48, 20),
        Err(BackendError::InvalidArgs { .. })
    ));

    let v1 = a.slice(16, 32)?;
    let v2 = a.view().subslice(8, 48)?.subslice(8, 32)?;
    let owned = a.slice_owned(16, 32)?;
    let v3 = owned.view();
    ensure!(v1 == v2);
    ensure!(v1 == v3);
    // Distinct allocations with identical bytes must NOT compare equal
    ensure!(a.slice(16, 32)? != b.slice(16, 32)?);
    ensure!(a.slice(16, 16)? != a.slice(16, 32)?);
    Ok(())
}

#[test]
fn test_zero_buffer_on_host_device_and_untracked_subslice_isolation() -> Result<()> {
    let ctx = CpuContext::new();
    let sentinel: Vec<u8> = (0_u8..48).map(|i| 0x5A_u8 ^ i).collect();

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut parent = ctx.alloc_buffer(48, placement)?;
        ctx.write_device_bytes_at(&mut parent, 0, &sentinel)?;

        let mut mid = parent.slice_owned(9, 19)?;
        ctx.zero_buffer(&mut mid)?;

        let mut got = vec![0_u8; 48];
        ctx.read_device_bytes_at(&parent, 0, &mut got)?;
        ensure!(got[..9] == sentinel[..9], "{placement:?}: prefix clobbered");
        ensure!(
            got[9..28].iter().all(|&b| b == 0),
            "{placement:?}: interior not zeroed"
        );
        ensure!(
            got[28..] == sentinel[28..],
            "{placement:?}: suffix clobbered"
        );
    }
    Ok(())
}

#[test]
fn test_fill_u32_buffer_patterns_and_trailing_bytes_untouched_host_and_device() -> Result<()> {
    let ctx = CpuContext::new();
    let patterns: [u32; 4] = [0x0000_0000, 0x0101_0101, 0xFFFF_FFFF, 0xDEAD_BEEF];
    let lengths: [usize; 7] = [1, 2, 3, 4, 5, 7, 15];

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        for &len in &lengths {
            for &pat in &patterns {
                let mut buf = ctx.alloc_buffer(len, placement)?;
                let init = vec![0xA5_u8; len];
                ctx.write_device_bytes_at(&mut buf, 0, &init)?;
                ctx.fill_u32_buffer(&mut buf, pat)?;

                let mut got = vec![0_u8; len];
                ctx.read_device_bytes_at(&buf, 0, &mut got)?;
                let full_bytes = (len / 4) * 4;
                for &chunk in got[..full_bytes].as_chunks::<4>().0 {
                    ensure!(
                        chunk == pat.to_ne_bytes(),
                        "{placement:?} len={len} pat=0x{pat:08x}: word mismatch {chunk:?}"
                    );
                }
                ensure!(
                    got[full_bytes..].iter().all(|&b| b == 0xA5),
                    "{placement:?} len={len} pat=0x{pat:08x}: trailing bytes clobbered: {:?}",
                    &got[full_bytes..]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_alloc_filled_u32_buffer_all_placements_and_zero_count() -> Result<()> {
    let ctx = CpuContext::new();
    let val = 0x1234_5678_u32;

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let zero = ctx.alloc_filled_u32_buffer(0, val, placement)?;
        ensure!(zero.is_empty());
        ensure!(zero.placement() == placement);

        for count in [1_usize, 137] {
            let buf = ctx.alloc_filled_u32_buffer(count, val, placement)?;
            ensure!(buf.len_bytes() == count * 4);
            ensure!(buf.placement() == placement);
            let mut raw = vec![0_u8; count * 4];
            ctx.read_device_bytes_at(&buf, 0, &mut raw)?;
            for &chunk in raw.as_chunks::<4>().0 {
                ensure!(chunk == val.to_ne_bytes());
            }
        }
    }
    Ok(())
}

#[test]
fn test_write_and_read_device_bytes_at_partial_offsets_and_bounds_rejection() -> Result<()> {
    let ctx = CpuContext::new();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut buf = ctx.alloc_zeroed_buffer(96, placement)?;
        let payload_a = [0x11_u8, 0x22, 0x33, 0x44, 0x55];
        let payload_b = [0xFE_u8, 0xDC, 0xBA];

        ctx.write_device_bytes_at(&mut buf, 3, &payload_a)?;
        ctx.write_device_bytes_at(&mut buf, 61, &payload_b)?;

        let mut rd_a = [0_u8; 5];
        ctx.read_device_bytes_at(&buf, 3, &mut rd_a)?;
        ensure!(rd_a == payload_a);

        // Read across a slice_owned boundary
        let sub = buf.slice_owned(58, 10)?;
        let mut rd_b = [0_u8; 3];
        ctx.read_device_bytes_at(&sub, 3, &mut rd_b)?;
        ensure!(rd_b == payload_b);

        // Bounds & overflow rejections must fail cleanly without mutating bytes
        ensure!(matches!(
            ctx.write_device_bytes_at(&mut buf, 94, &[1, 2, 3]),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            ctx.write_device_bytes_at(&mut buf, usize::MAX, &[1]),
            Err(BackendError::InvalidArgs { .. })
        ));
        let mut oob = [0_u8; 4];
        ensure!(matches!(
            ctx.read_device_bytes_at(&buf, 94, &mut oob),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            ctx.read_device_bytes_at(&buf, usize::MAX, &mut oob),
            Err(BackendError::InvalidArgs { .. })
        ));

        // Verify untouched bytes remain zero
        let mut full = vec![0xFF_u8; 96];
        ctx.read_device_bytes_at(&buf, 0, &mut full)?;
        ensure!(full[0..3].iter().all(|&b| b == 0));
        ensure!(&full[3..8] == &payload_a);
        ensure!(full[8..61].iter().all(|&b| b == 0));
        ensure!(&full[61..64] == &payload_b);
        ensure!(full[64..].iter().all(|&b| b == 0));
    }
    Ok(())
}

#[test]
fn test_write_device_slice_oversized_rejection_and_partial_prefix_update() -> Result<()> {
    let ctx = CpuContext::new();
    let mut dev_buf = ctx.device_buffer_from_slice(&[10_u32, 20, 30, 40])?;
    ctx.write_device_slice(&mut dev_buf, &[99_u32, 88])?;

    let mut raw = [0_u8; 16];
    ctx.read_device_bytes_at(&dev_buf, 0, &mut raw)?;
    let words: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect();
    ensure!(words == [99, 88, 30, 40]);

    ensure!(matches!(
        ctx.write_device_slice(&mut dev_buf, &[1_u32; 5]),
        Err(BackendError::InvalidArgs { .. })
    ));
    // Verify failed write left buffer untouched
    ctx.read_device_bytes_at(&dev_buf, 0, &mut raw)?;
    let after: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect();
    ensure!(after == [99, 88, 30, 40]);
    Ok(())
}

#[test]
fn test_to_vec_read_scalar_and_read_into_misaligned_length_and_oob_rejections() -> Result<()> {
    let ctx = CpuContext::new();
    let buf5 = ctx.buffer_from_slice(&[1_u8, 2, 3, 4, 5])?;
    ensure!(matches!(
        buf5.to_vec::<u32>(),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        buf5.read_scalar::<u32>(1),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        buf5.read_scalar::<u64>(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    let mut dst2 = [0_u32; 2];
    ensure!(matches!(
        buf5.read_into(&mut dst2),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        buf5.as_typed_slice::<u64>(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        buf5.as_typed_slice::<u32>(2),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_allocator_byte_accounting_and_zero_leak_with_aliased_slices_and_residency() -> Result<()> {
    let ctx = CpuContext::new();
    ensure!(ctx.current_allocated_bytes() == 0);

    let b1 = ctx.alloc_buffer(4096, Placement::Host)?;
    ensure!(ctx.current_allocated_bytes() == 4096);

    // Owned slice shares backing storage: must NOT double-count
    let s1 = b1.slice_owned(256, 1024)?;
    ensure!(ctx.current_allocated_bytes() == 4096);

    let residency = ctx.wire_buffers(&[&b1])?;
    ensure!(residency.buffer_count() == 1);
    ensure!(residency.allocated_bytes() == 4096);

    // Dropping original buffer while alias + residency live retains storage
    drop(b1);
    ensure!(ctx.current_allocated_bytes() == 4096);
    drop(s1);
    ensure!(ctx.current_allocated_bytes() == 4096);
    drop(residency);
    ensure!(ctx.current_allocated_bytes() == 0);
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 13-18: CpuLibrary, CpuCommandBatch, CpuDispatchArgs, reborrow, ScratchArena
// ------------------------------------------------------------------------------------------------

#[test]
fn test_cpu_library_namespace_isolation_and_missing_kernel_error() -> Result<()> {
    let ctx = CpuContext::new();
    let mut lb_a = CpuLibrary::builder("model_a");
    lb_a.register("scale", |args| {
        let src = args.buffer_slice::<f32>(0, 4)?;
        let dst = args.buffer_mut_slice::<f32>(1, 4)?;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * 2.0;
        }
        Ok(())
    });
    let lib_a = lb_a.build();

    let mut lb_b = CpuLibrary::builder("model_b");
    lb_b.register("scale", |args| {
        let src = args.buffer_slice::<f32>(0, 4)?;
        let dst = args.buffer_mut_slice::<f32>(1, 4)?;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s + 10.0;
        }
        Ok(())
    });
    let lib_b = lb_b.build();

    ensure!(lib_a.name() == "model_a");
    ensure!(lib_a.library_bytes() > 0);
    let err = lib_a.kernel("missing_fn");
    ensure!(matches!(
        err,
        Err(BackendError::Pipeline { ref name, .. }) if name == "model_a::missing_fn"
    ));

    let inp = ctx.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0])?;
    let out_a = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let out_b = ctx.alloc_zeroed_buffer(16, Placement::Host)?;

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&lib_a.kernel("scale")?)?;
    batch.set_buffer(0, inp.view())?;
    batch.set_buffer(1, out_a.view())?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;

    batch.set_kernel(&lib_b.kernel("scale")?)?;
    batch.set_buffer(1, out_b.view())?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.commit_and_wait()?;

    ensure!(out_a.to_vec::<f32>()? == [2.0, 4.0, 6.0, 8.0]);
    ensure!(out_b.to_vec::<f32>()? == [11.0, 12.0, 13.0, 14.0]);
    Ok(())
}

#[test]
fn test_command_batch_multi_dispatch_state_persistence_and_barrier_ordering() -> Result<()> {
    let ctx = CpuContext::new();
    let mut b = CpuLibrary::builder("chain");
    b.register("affine_inplace", |args| {
        let [scale, bias]: [f32; 2] = args.bytes_as(1)?;
        let buf = args.buffer_mut_slice::<f32>(0, 4)?;
        for x in buf {
            *x = (*x) * scale + bias;
        }
        Ok(())
    });
    let lib = b.build();
    let k = lib.kernel("affine_inplace")?;

    let buf = ctx.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0])?;
    let mut batch = ctx.begin(BatchOptions {
        concurrent: true,
        caller_keeps_alive: true,
    })?;
    batch.set_kernel(&k)?;
    batch.set_buffer(0, buf.view())?;

    // Dispatch 1: x -> 2x + 1
    batch.set_bytes(1, &[2.0_f32, 1.0])?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.barrier()?;
    // Dispatch 2: buffer slot 0 stays bound! x -> x + 5
    batch.set_bytes(1, &[1.0_f32, 5.0])?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.parallel_branch_begin()?;
    // Dispatch 3: x -> 3x
    batch.set_bytes(1, &[3.0_f32, 0.0])?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.parallel_branch_next()?;
    // Dispatch 4: x -> x - 2
    batch.set_bytes(1, &[1.0_f32, -2.0])?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.parallel_branch_join()?;

    ensure!(batch.dispatch_count() == 4);
    batch.commit_async().wait()?;

    // Expected: ((2x + 1) + 5) * 3 - 2 = 6x + 16
    ensure!(buf.to_vec::<f32>()? == [22.0, 28.0, 34.0, 40.0]);
    Ok(())
}

#[test]
fn test_command_batch_inline_uniforms_stack_vs_heap_and_limit_rejection() -> Result<()> {
    let ctx = CpuContext::new();
    let mut lb = CpuLibrary::builder("uniforms");
    lb.register("check_uniforms", |args| {
        let (): () = args.bytes_as(0)?;
        let small: [u32; 4] = args.bytes_as(1)?; // 16B stack inline
        let large: [u8; 4096] = args.bytes_as(2)?; // 4096B heap inline exact limit
        let out = args.buffer_mut_slice::<u32>(3, 2)?;
        out[0] = small.iter().sum();
        out[1] = large.iter().map(|&b| u32::from(b)).sum();
        Ok(())
    });
    let lib = lb.build();
    let k = lib.kernel("check_uniforms")?;

    let out = ctx.alloc_zeroed_buffer(8, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;

    // Dispatch before set_kernel must fail
    ensure!(matches!(
        batch.dispatch_threads((1, 1, 1), (1, 1, 1)),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Slot index >= 32 must fail
    ensure!(matches!(
        batch.set_buffer(32, out.view()),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        batch.set_bytes(32, &0_u32),
        Err(BackendError::InvalidArgs { .. })
    ));

    // > 4096 bytes uniform must fail
    let too_big = [0_u8; 4097];
    ensure!(matches!(
        batch.set_bytes(0, &too_big),
        Err(BackendError::InvalidArgs { .. })
    ));

    batch.set_kernel(&k)?;
    batch.set_bytes(0, &())?;
    batch.set_bytes(1, &[10_u32, 20, 30, 40])?;
    batch.set_bytes(2, &[3_u8; 4096])?;
    batch.set_buffer(3, out.view())?;
    batch.dispatch_threads((1, 1, 1), (1, 1, 1))?;
    batch.commit_and_wait()?;

    ensure!(out.to_vec::<u32>()? == [100, 3 * 4096]);
    Ok(())
}

#[test]
fn test_dispatch_args_type_and_bounds_validation_errors() -> Result<()> {
    let ctx = CpuContext::new();
    let mut lb = CpuLibrary::builder("validate");
    lb.register("probe_errors", |args| {
        // Missing slot 5
        if !matches!(
            args.buffer_slice::<f32>(5, 1),
            Err(BackendError::InvalidArgs { .. })
        ) {
            return Err(BackendError::Execution("missing slot did not fail".into()));
        }
        // Slot 1 is inline bytes, reading as buffer must fail
        if !matches!(
            args.buffer_slice::<u32>(1, 1),
            Err(BackendError::InvalidArgs { .. })
        ) {
            return Err(BackendError::Execution(
                "bytes-as-buffer did not fail".into(),
            ));
        }
        // Slot 0 is buffer, reading as bytes must fail
        if !matches!(
            args.bytes_as::<u32>(0),
            Err(BackendError::InvalidArgs { .. })
        ) {
            return Err(BackendError::Execution(
                "buffer-as-bytes did not fail".into(),
            ));
        }
        // Uniform size mismatch (bound u32, read u64)
        if !matches!(
            args.bytes_as::<u64>(1),
            Err(BackendError::InvalidArgs { .. })
        ) {
            return Err(BackendError::Execution(
                "uniform size mismatch did not fail".into(),
            ));
        }
        // Oversized count on slot 0 (16 bytes = 4 f32)
        if !matches!(
            args.buffer_slice::<f32>(0, 5),
            Err(BackendError::InvalidArgs { .. })
        ) {
            return Err(BackendError::Execution(
                "oversized count did not fail".into(),
            ));
        }
        // Unaligned pointer on slot 2 (offset 1) for u64
        if !matches!(
            args.buffer_slice::<u64>(2, 1),
            Err(BackendError::InvalidArgs { .. })
        ) {
            return Err(BackendError::Execution(
                "unaligned slice did not fail".into(),
            ));
        }
        Ok(())
    });
    let lib = lb.build();
    let k = lib.kernel("probe_errors")?;
    let buf = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let unaligned_view = buf.slice(1, 12)?;

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&k)?;
    batch.set_buffer(0, buf.view())?;
    batch.set_bytes(1, &42_u32)?;
    batch.set_buffer(2, unaligned_view)?;
    batch.dispatch_threads((1, 1, 1), (1, 1, 1))?;
    batch.commit_and_wait()?;
    Ok(())
}

#[test]
fn test_command_batch_reborrow_and_dispatch_threadgroups_grid_math() -> Result<()> {
    let ctx = CpuContext::new();
    let mut lb = CpuLibrary::builder("grid_check");
    lb.register("record_grid", |args| {
        let out = args.buffer_mut_slice::<u32>(0, 9)?;
        let g = args.grid();
        let tgs = args.threadgroups();
        let tg = args.threadgroup();
        out[0] = g.0 as u32;
        out[1] = g.1 as u32;
        out[2] = g.2 as u32;
        out[3] = tgs.0 as u32;
        out[4] = tgs.1 as u32;
        out[5] = tgs.2 as u32;
        out[6] = tg.0 as u32;
        out[7] = tg.1 as u32;
        out[8] = tg.2 as u32;
        Ok(())
    });
    let lib = lb.build();
    let k = lib.kernel("record_grid")?;

    let long_buf = ctx.alloc_zeroed_buffer(36, Placement::Host)?;
    {
        let short_buf = ctx.alloc_zeroed_buffer(36, Placement::Host)?;
        let v_long = CpuContext::reborrow(long_buf.view());
        let v_short = short_buf.view();

        let mut batch = ctx.begin_batch()?;
        batch.set_kernel(&k)?;
        batch.set_buffer(0, v_long)?;
        batch.dispatch_threads((10, 5, 3), (4, 2, 2))?;
        batch.set_buffer(0, v_short)?;
        batch.dispatch_threadgroups((3, 2, 1), (8, 4, 2))?;
        batch.commit_and_wait()?;

        ensure!(long_buf.to_vec::<u32>()? == [10, 5, 3, 3, 3, 2, 4, 2, 2]);
        ensure!(short_buf.to_vec::<u32>()? == [24, 8, 2, 3, 2, 1, 8, 4, 2]);
    }
    Ok(())
}

#[test]
fn test_scratch_arena_lifecycle_checkpoint_rewind_reset_and_peak_tracking() -> Result<()> {
    let ctx = CpuContext::new();
    let arena = ScratchArena::new(&ctx, 100, Placement::Host)?;
    ensure!(arena.capacity_bytes() == ARENA_ALIGN);

    let mut arena = ScratchArena::new(&ctx, 1024, Placement::Host)?;
    let s1 = arena.reserve(50)?;
    ensure!(s1.offset == 0 && s1.len_bytes == 50);
    let cp = arena.checkpoint();
    ensure!(cp == ARENA_ALIGN);

    let s2 = arena.reserve(300)?; // takes 512B -> end at 768
    ensure!(s2.offset == ARENA_ALIGN);
    ensure!(arena.used_bytes() == 768);

    // Rewinding preserves peak while allowing slot reuse
    arena.rewind_to(cp);
    let s3 = arena.reserve(100)?;
    ensure!(s3.offset == ARENA_ALIGN);
    ensure!(arena.used_bytes() == 768);

    // Reset zeroes both cursor and peak
    arena.reset();
    ensure!(arena.used_bytes() == 0);
    ensure!(arena.checkpoint() == 0);
    let s4 = arena.reserve(64)?;
    ensure!(s4.offset == 0);
    ensure!(arena.view(s4)?.len_bytes() == 64);

    // Foreign oversized slot must be rejected by arena.view()
    let bad_slot = tensa_core::ArenaSlot {
        offset: 2048,
        len_bytes: 16,
    };
    ensure!(matches!(
        arena.view(bad_slot),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 19-22: Core DType, Domain Primitives, QuantWeight, SafetensorsRepo
// ------------------------------------------------------------------------------------------------

#[test]
fn test_core_dtype_metadata_and_safetensors_bidirectional_mapping() -> Result<()> {
    let cases: [(DType, usize, bool, Option<StDtype>); 13] = [
        (DType::F32, 4, true, Some(StDtype::F32)),
        (DType::F64, 8, true, Some(StDtype::F64)),
        (DType::BF16, 2, true, Some(StDtype::BF16)),
        (DType::F16, 2, true, Some(StDtype::F16)),
        (DType::F8E4M3, 1, true, Some(StDtype::F8_E4M3)),
        (DType::F8E5M2, 1, true, Some(StDtype::F8_E5M2)),
        (DType::I8, 1, false, Some(StDtype::I8)),
        (DType::U8, 1, false, Some(StDtype::U8)),
        (DType::I32, 4, false, Some(StDtype::I32)),
        (DType::U32, 4, false, Some(StDtype::U32)),
        (DType::I64, 8, false, Some(StDtype::I64)),
        (DType::Bool, 1, false, Some(StDtype::BOOL)),
        (DType::Complex64, 8, false, None),
    ];

    for (dt, expected_bytes, expected_float, expected_st) in cases {
        ensure!(dt.byte_size() == expected_bytes);
        ensure!(dt.is_floating() == expected_float);
        ensure!(dt.to_safetensors() == expected_st);
        if let Some(st) = expected_st {
            ensure!(DType::from_safetensors(st) == Some(dt));
        }
    }
    ensure!(DType::from_safetensors(StDtype::U16).is_none());
    Ok(())
}

#[test]
fn test_core_domain_primitives_validation_and_lifecycle_state_machine() -> Result<()> {
    ensure!(LearningRate::try_from(1e-4_f32)?.get() == 1e-4_f32);
    ensure!(matches!(
        LearningRate::new(f32::NEG_INFINITY),
        Err(DomainValidationError::OutOfRange {
            name: "LearningRate",
            ..
        })
    ));
    ensure!(WeightDecay::ZERO.get() == 0.0);
    ensure!(WeightDecay::new(f32::NAN).is_err());
    ensure!(Epsilon::DEFAULT_NORM.get() == 1e-5_f32);
    ensure!(Epsilon::new(0.0).is_err());
    ensure!(Probability::ZERO.get() == 0.0);
    ensure!(Probability::new(1.0).is_err());

    // Axis resolution edge cases including rank 0
    ensure!(Axis(0).resolve(0).is_err());
    ensure!(Axis(-1).resolve(0).is_err());
    ensure!(Axis(-3).resolve(3)? == 0);
    ensure!(Axis(2).resolve(3)? == 2);

    ensure!(NonZeroDim::try_from(8)?.get() == 8);
    ensure!(NonZeroDim::new(0).is_err());

    ensure!(ByteSize::from_gib(1).to_string() == "1.00 GiB");
    ensure!(ByteSize::from_mib(4).to_string() == "4.00 MiB");
    ensure!(ByteSize(512).to_string() == "512 B");
    ensure!(ByteSize(257).align_up(256) == ByteSize(512));
    ensure!(ByteSize(257).align_up(0) == ByteSize(257));

    let mut step = StepCount(u64::MAX - 1);
    ensure!(step.next_step().get() == u64::MAX);
    ensure!(step.next_step().get() == u64::MAX); // saturates without wrap

    ensure!(Seed(42) == Seed(42));
    ensure!(TrainPhase::Train.is_train());
    ensure!(!TrainPhase::Eval.is_train());

    // LiveResourceSnapshot metrics
    let snap = LiveResourceSnapshot {
        live_bytes: ByteSize::ZERO,
        peak_live_bytes: ByteSize(1024),
        cached_bytes: ByteSize::ZERO,
        cache_hits: 3,
        cache_misses: 1,
    };
    ensure!(snap.is_fully_reclaimed());
    ensure!((snap.hit_rate_pct() - 75.0).abs() < 1e-9);
    ensure!(LiveResourceSnapshot::default().hit_rate_pct() == 0.0);

    // LifecycleState transition matrix
    ensure!(LifecycleState::Initialized.can_transition_to(LifecycleState::Running));
    ensure!(!LifecycleState::Initialized.can_transition_to(LifecycleState::Checkpointed));
    ensure!(LifecycleState::Running.can_transition_to(LifecycleState::Checkpointed));
    ensure!(LifecycleState::Checkpointed.can_transition_to(LifecycleState::Running));
    ensure!(LifecycleState::Cancelled.can_transition_to(LifecycleState::Closed));
    ensure!(!LifecycleState::Cancelled.can_transition_to(LifecycleState::Running));
    ensure!(!LifecycleState::Closed.can_transition_to(LifecycleState::Initialized));
    Ok(())
}

#[test]
fn test_core_quant_weight_mlx_affine_concat_slice_compact_and_errors() -> Result<()> {
    let ctx = CpuContext::new();
    let out_dim = 8;
    let in_dim = 64;
    let vals = lcg_f32_vec(0xA11CE, out_dim * in_dim, 0.75);
    let mut bf_bytes = Vec::with_capacity(vals.len() * 2);
    for &v in &vals {
        bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }

    // Build Host-visible QuantWeight for concat_rows & compact_rows
    let (packed, scales, biases) = quantize_bf16_mlx_affine(&bf_bytes, out_dim, in_dim, 4, 32)?;
    let qw_host: QuantWeight<CpuContext> = QuantWeight {
        w_q: ctx.buffer_from_slice(&packed)?,
        scales: ctx.buffer_from_slice(&scales)?,
        biases: ctx.buffer_from_slice(&biases)?,
        out_dim: out_dim as u32,
        in_dim: in_dim as u32,
        bits: 4,
        group_size: 32,
    };
    ensure!(qw_host.memory_bytes() == packed.len() + scales.len() * 2 + biases.len() * 2);

    // Prefix row view
    let prefix = qw_host.slice_rows_view(3)?;
    ensure!(prefix.out_dim == 3 && prefix.w_q.len_bytes() == 3 * (in_dim / 2));
    ensure!(matches!(
        qw_host.slice_rows_view(0),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        qw_host.slice_rows_view(9),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Compact rows [5, 1, 7] and verify exact dequantized match against source rows
    let compact = qw_host.compact_rows(&ctx, &[5, 1, 7])?;
    ensure!(compact.out_dim == 3);
    let orig_dq = dequantize_mlx_affine_f32(&packed, &scales, &biases, out_dim, in_dim, 4, 32)?;
    let comp_dq = dequantize_mlx_affine_f32(
        compact.w_q.as_bytes()?,
        &compact.scales.to_vec::<bf16>()?,
        &compact.biases.to_vec::<bf16>()?,
        3,
        in_dim,
        4,
        32,
    )?;
    for (dst_r, &src_r) in [5_usize, 1, 7].iter().enumerate() {
        ensure!(
            comp_dq[dst_r * in_dim..(dst_r + 1) * in_dim]
                == orig_dq[src_r * in_dim..(src_r + 1) * in_dim]
        );
    }

    // Concat two weights along axis 0
    let fused = QuantWeight::concat_rows(&ctx, &[&qw_host, &compact])?;
    ensure!(fused.out_dim == 11);

    // Device-placed QuantWeight via from_bf16_bytes (8-bit)
    let qw8 = QuantWeight::from_bf16_bytes(&ctx, &bf_bytes, out_dim, in_dim, 8, 64)?;
    ensure!(qw8.out_dim == out_dim as u32 && qw8.bits == 8);

    // Error paths: mismatched specs, empty/OOB compact, invalid bits/group_size
    ensure!(matches!(
        QuantWeight::concat_rows(&ctx, &[]),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        QuantWeight::concat_rows(&ctx, &[&qw_host, &qw8]),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        qw_host.compact_rows(&ctx, &[]),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        qw_host.compact_rows(&ctx, &[8]),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        quantize_bf16_mlx_affine(&bf_bytes, out_dim, in_dim, 3, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        quantize_bf16_mlx_affine(&bf_bytes, out_dim, in_dim, 4, 48),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_core_safetensors_repo_multi_shard_pread_and_corrupt_rejection() -> Result<()> {
    let ctx = CpuContext::new();
    let dir = TempDirGuard::new("safetensors_repo")?;

    // Shard 0: F32 vector + scalar + F8_E4M3
    let w0: Vec<f32> = vec![1.25, -2.5, 3.75, 0.5];
    let w0_bytes: Vec<u8> = w0.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sc_bytes = 0.125_f32.to_le_bytes().to_vec();
    let fp8_bytes = vec![0x38_u8, 0x40, 0x3C, 0x00]; // 1.0, 2.0, 1.5, 0.0

    let mut meta0 = BTreeMap::new();
    meta0.insert("format".to_owned(), "pt".to_owned());
    let s0_raw = safetensors::serialize(
        vec![
            ("w0", TensorView::new(StDtype::F32, vec![4], &w0_bytes)?),
            ("scale", TensorView::new(StDtype::F32, vec![], &sc_bytes)?),
            (
                "q8",
                TensorView::new(StDtype::F8_E4M3, vec![4], &fp8_bytes)?,
            ),
        ],
        Some(meta0.into_iter().collect()),
    )?;
    fs::write(dir.path().join("model-00001-of-00002.safetensors"), &s0_raw)?;

    // Shard 1: BF16 norm weight + F16 tensor
    let norm_bf: Vec<bf16> = [0.5_f32, -0.25, 1.0, 0.0]
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let norm_bytes: Vec<u8> = norm_bf.iter().flat_map(|v| v.to_le_bytes()).collect();
    let half_vals: Vec<f16> = [2.0_f32, -4.0, 0.5, 8.0]
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let half_bytes: Vec<u8> = half_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let s1_raw = safetensors::serialize(
        vec![
            (
                "norm",
                TensorView::new(StDtype::BF16, vec![4], &norm_bytes)?,
            ),
            ("half", TensorView::new(StDtype::F16, vec![4], &half_bytes)?),
        ],
        None,
    )?;
    fs::write(dir.path().join("model-00002-of-00002.safetensors"), &s1_raw)?;

    let index_json = r#"{
        "weight_map": {
            "w0": "model-00001-of-00002.safetensors",
            "scale": "model-00001-of-00002.safetensors",
            "q8": "model-00001-of-00002.safetensors",
            "norm": "model-00002-of-00002.safetensors",
            "half": "model-00002-of-00002.safetensors"
        }
    }"#;
    fs::write(dir.path().join("model.safetensors.index.json"), index_json)?;

    let repo = SafetensorsRepo::open(dir.path())?;
    ensure!(repo.len() == 5 && !repo.is_empty());
    ensure!(repo.contains("w0") && repo.contains("norm"));
    ensure!(repo.metadata().get("format").and_then(|v| v.as_str()) == Some("pt"));
    ensure!(repo.meta("q8").map(|m| m.dtype_str()) == Some("F8_E4M3"));

    // Direct pread into buffer & scalar load & FP8 -> f32
    let (m0, b0) = repo.load_buffer(&ctx, "w0")?;
    ensure!(m0.shape == [4]);
    ensure!(b0.to_vec::<f32>()? == w0);
    ensure!((repo.load_f32_scalar("scale")? - 0.125).abs() < 1e-7);
    ensure!(repo.load_f32_vec("q8")? == [1.0, 2.0, 1.5, 0.0]);
    ensure!(repo.load_f32_scalar("w0").is_err());

    // Parallel concat across shards
    let concat = repo.load_concat_parallel(&ctx, &["w0".to_owned(), "scale".to_owned()])?;
    ensure!(concat.to_vec::<f32>()? == [1.25, -2.5, 3.75, 0.5, 0.125]);

    // Converting load & norm weight add_one=true/false
    let half_as_bf16 = repo.load_bf16_converting(&ctx, "half")?.to_vec::<bf16>()?;
    ensure!(half_as_bf16.iter().map(|v| v.to_f32()).collect::<Vec<_>>() == [2.0, -4.0, 0.5, 8.0]);
    let norm_plus1 = repo
        .load_bf16_norm_weight(&ctx, "norm", true)?
        .to_vec::<bf16>()?;
    ensure!(norm_plus1.iter().map(|v| v.to_f32()).collect::<Vec<_>>() == [1.5, 0.75, 2.0, 1.0]);

    // Wrong dst size & missing tensor & corrupt safetensors file rejections
    let mut wrong_dst = [0_u8; 2];
    ensure!(repo.read_into("w0", &mut wrong_dst).is_err());
    ensure!(repo.read_vec("missing").is_err());

    let corrupt_path = dir.path().join("corrupt.safetensors");
    fs::write(&corrupt_path, [0_u8; 8])?; // header_len == 0
    ensure!(SafetensorsRepo::open_file(&corrupt_path).is_err());
    fs::write(&corrupt_path, &s0_raw[..s0_raw.len() - 4])?; // truncated payload
    ensure!(SafetensorsRepo::open_file(&corrupt_path).is_err());
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 23-26: CPU GEMM (faer vs Accelerate AMX, strided, BF16), SIMD kernels, FlashAttention SDPA
// ------------------------------------------------------------------------------------------------

#[test]
fn test_cpu_gemm_f32_engines_faer_vs_accelerate_and_beta_accumulate() -> Result<()> {
    let cases = [
        (false, false, 13, 19, 29, 1.25_f32, 0.5_f32),
        (false, true, 17, 23, 31, -0.75_f32, 1.0_f32),
        (true, false, 11, 15, 27, 2.0_f32, 0.0_f32),
        (true, true, 9, 13, 21, 0.5_f32, -0.25_f32),
        (false, true, 1, 37, 65, 1.0_f32, 0.0_f32), // M=1 GEMV fast path
    ];

    for (idx, &(ta, tb, m, n, k, alpha, beta)) in cases.iter().enumerate() {
        let a = lcg_f32_vec(100 + idx as u64, m * k, 0.5);
        let b = lcg_f32_vec(200 + idx as u64, n * k, 0.5);
        let c_init = lcg_f32_vec(300 + idx as u64, m * n, 0.5);
        let lda = if ta { m } else { k };
        let ldb = if tb { k } else { n };
        let expected = ref_gemm_f64(ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &c_init, n);

        for engine in [GemmEngine::Faer, GemmEngine::Accelerate, GemmEngine::Auto] {
            let mut c = c_init.clone();
            sgemm_f32_with_engine(engine, ta, tb, m, n, k, alpha, &a, &b, beta, &mut c);
            assert_parity(
                &format!("sgemm_{engine:?}_case{idx}"),
                &c,
                &expected,
                ParityTolerance::FP32_STRICT,
            )?;
        }
    }
    Ok(())
}

#[test]
fn test_cpu_gemm_strided_and_bf16_nt_nn_tn_accuracy() -> Result<()> {
    // 1. Strided SGEMM with padding columns preserved untouched
    let (m, n, k) = (7, 9, 11);
    let (lda, ldb, ldc) = (k + 3, n + 4, n + 5);
    let a = lcg_f32_vec(11, m * lda, 0.5);
    let b = lcg_f32_vec(22, k * ldb, 0.5);
    let mut c = vec![99.5_f32; m * ldc];
    let c_init = c.clone();
    let expected = ref_gemm_f64(
        false, false, m, n, k, 1.0, &a, lda, &b, ldb, 0.0, &c_init, ldc,
    );

    sgemm_strided_f32(
        false, false, m, n, k, 1.0, &a, lda, &b, ldb, 0.0, &mut c, ldc,
    );
    for i in 0..m {
        assert_parity(
            &format!("strided_row{i}"),
            &c[i * ldc..i * ldc + n],
            &expected[i * ldc..i * ldc + n],
            ParityTolerance::FP32_STRICT,
        )?;
        // Padding columns must remain untouched!
        for j in n..ldc {
            ensure!(c[i * ldc + j] == 99.5_f32);
        }
    }

    // 2. BF16 NT (M=1 GEMV + M=5 GEMM with bias), NN (with beta), TN -> F32
    for m_bf in [1_usize, 5] {
        let (n_bf, k_bf) = (17, 29);
        let x: Vec<bf16> = lcg_f32_vec(33, m_bf * k_bf, 0.4)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let w: Vec<bf16> = lcg_f32_vec(44, n_bf * k_bf, 0.4)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let bias: Vec<bf16> = lcg_f32_vec(55, n_bf, 0.2)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let mut out = vec![bf16::ZERO; m_bf * n_bf];
        bf16_gemm_nt(&x, &w, Some(&bias), &mut out, m_bf, n_bf, k_bf);

        let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let wf: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
        let bf_f: Vec<f32> = bias.iter().map(|v| v.to_f32()).collect();
        let mut ref_nt = ref_gemm_f64(
            false,
            true,
            m_bf,
            n_bf,
            k_bf,
            1.0,
            &xf,
            k_bf,
            &wf,
            k_bf,
            0.0,
            &vec![0.0; m_bf * n_bf],
            n_bf,
        );
        for i in 0..m_bf {
            for j in 0..n_bf {
                ref_nt[i * n_bf + j] += bf_f[j];
            }
        }
        let got_f: Vec<f32> = out.iter().map(|v| v.to_f32()).collect();
        assert_parity(
            &format!("bf16_gemm_nt_m{m_bf}"),
            &got_f,
            &ref_nt,
            ParityTolerance::BF16_TRAIN,
        )?;
    }

    let (m2, k2, n2) = (6, 13, 8);
    let a2: Vec<bf16> = lcg_f32_vec(66, m2 * k2, 0.4)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let b2: Vec<bf16> = lcg_f32_vec(77, k2 * n2, 0.4)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let mut y2: Vec<bf16> = lcg_f32_vec(88, m2 * n2, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let y2_init: Vec<f32> = y2.iter().map(|v| v.to_f32()).collect();
    bf16_gemm_nn(&a2, &b2, &mut y2, m2, k2, n2, 1.5, 0.5);
    let a2f: Vec<f32> = a2.iter().map(|v| v.to_f32()).collect();
    let b2f: Vec<f32> = b2.iter().map(|v| v.to_f32()).collect();
    let ref_nn = ref_gemm_f64(
        false, false, m2, n2, k2, 1.5, &a2f, k2, &b2f, n2, 0.5, &y2_init, n2,
    );
    let got_nn: Vec<f32> = y2.iter().map(|v| v.to_f32()).collect();
    assert_parity(
        "bf16_gemm_nn",
        &got_nn,
        &ref_nn,
        ParityTolerance::BF16_TRAIN,
    )?;

    // bf16_gemm_tn_f32: A[k, m]^T @ B[k, n] -> C_f32[m, n]
    let at: Vec<bf16> = lcg_f32_vec(99, k2 * m2, 0.4)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let atf: Vec<f32> = at.iter().map(|v| v.to_f32()).collect();
    let mut c_tn = vec![0.25_f32; m2 * n2];
    let ref_tn = ref_gemm_f64(
        true, false, m2, n2, k2, 0.75, &atf, m2, &b2f, n2, 1.0, &c_tn, n2,
    );
    bf16_gemm_tn_f32(&at, &b2, &mut c_tn, m2, k2, n2, 0.75, 1.0);
    assert_parity(
        "bf16_gemm_tn_f32",
        &c_tn,
        &ref_tn,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn test_cpu_simd_kernels_odd_tail_lengths_and_large_parallel_threshold() -> Result<()> {
    for &len in &[0_usize, 1, 3, 7, 15, 17, 33, 70_000] {
        let a = lcg_f32_vec(1000 + len as u64, len, 0.5);
        let b = lcg_f32_vec(2000 + len as u64, len, 0.5);

        let dot_ref: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let dot_got = simd::dot_f32(&a, &b);
        ensure!(
            (f64::from(dot_got) - dot_ref).abs() <= 1e-4 * dot_ref.abs().max(1.0) + 1e-5,
            "dot_f32 len={len}: got {dot_got} vs ref {dot_ref}"
        );

        let sq_ref: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let sq_got = simd::sum_sq_f32(&a);
        ensure!(
            (f64::from(sq_got) - sq_ref).abs() <= 1e-4 * sq_ref.abs().max(1.0) + 1e-5,
            "sum_sq_f32 len={len}: got {sq_got} vs ref {sq_ref}"
        );

        let mut y = b.clone();
        simd::axpy_f32(-0.75, &a, &mut y);
        let y_ref: Vec<f32> = b
            .iter()
            .zip(&a)
            .map(|(&yv, &av)| (-0.75_f32).mul_add(av, yv))
            .collect();
        assert_parity(
            &format!("axpy_{len}"),
            &y,
            &y_ref,
            ParityTolerance::FP32_STRICT,
        )?;

        let mut bf = vec![bf16::ZERO; len];
        let mut back = vec![0.0_f32; len];
        simd::f32_to_bf16_slice(&a, &mut bf);
        simd::bf16_to_f32_slice(&bf, &mut back);
        for (i, (&orig, &rt)) in a.iter().zip(&back).enumerate() {
            ensure!(
                rt == bf16::from_f32(orig).to_f32(),
                "bf16 roundtrip mismatch at len={len} i={i}"
            );
        }
    }

    // dot4_f32 + fused adamw_step_f32_slice with BF16 shadow sync & zero_grad
    let a0 = lcg_f32_vec(1, 37, 0.5);
    let a1 = lcg_f32_vec(2, 37, 0.5);
    let a2 = lcg_f32_vec(3, 37, 0.5);
    let a3 = lcg_f32_vec(4, 37, 0.5);
    let b = lcg_f32_vec(5, 37, 0.5);
    let d4 = simd::dot4_f32(&a0, &a1, &a2, &a3, &b);
    for (got, row) in d4.iter().zip([&a0, &a1, &a2, &a3]) {
        let single = simd::dot_f32(row, &b);
        ensure!((got - single).abs() < 1e-5);
    }

    let mut p = vec![1.0_f32, -2.0, 0.5, 3.0];
    let mut g = vec![0.1_f32, -0.2, 0.3, -0.4];
    let mut m = vec![0.0_f32; 4];
    let mut v = vec![0.0_f32; 4];
    let mut p_bf = vec![bf16::ZERO; 4];
    simd::adamw_step_f32_slice(
        &mut p,
        &mut g,
        &mut m,
        &mut v,
        Some(&mut p_bf),
        1e-2,
        0.9,
        0.999,
        1e-8,
        0.01,
        1.0,
        0.1,
        0.001,
        true,
    );
    ensure!(g.iter().all(|&x| x == 0.0), "zero_grad must zero gradients");
    for (&pf, &pb) in p.iter().zip(&p_bf) {
        ensure!(pb == bf16::from_f32(pf), "BF16 shadow weight mismatch");
    }
    Ok(())
}

#[test]
fn test_cpu_sdpa_bshd_fwd_bwd_causal_noncausal_and_finite_diff() -> Result<()> {
    let (batch, heads, s_q, s_kv, d) = (2, 2, 7, 7, 8);
    let scale = 1.0 / (d as f32).sqrt();
    let n = batch * s_q * heads * d;
    let q = lcg_f32_vec(41, n, 0.35);
    let k = lcg_f32_vec(42, n, 0.35);
    let v = lcg_f32_vec(43, n, 0.35);
    let d_o = lcg_f32_vec(44, n, 0.35);

    for is_causal in [false, true] {
        let mut o = vec![0.0_f32; n];
        let mut lse = vec![0.0_f32; batch * heads * s_q];
        sdpa_bshd_fwd_f32(
            &q, &k, &v, &mut o, &mut lse, batch, heads, heads, s_q, s_kv, d, is_causal, scale,
        );

        // Naive FP64 attention reference in BSHD layout
        let mut o_ref = vec![0.0_f32; n];
        for b in 0..batch {
            for h in 0..heads {
                for i in 0..s_q {
                    let mut scores = vec![f64::NEG_INFINITY; s_kv];
                    let mut max_s = f64::NEG_INFINITY;
                    let max_j = if is_causal { i + 1 } else { s_kv };
                    for (j, score) in scores.iter_mut().enumerate().take(max_j) {
                        let mut dot = 0.0_f64;
                        for f in 0..d {
                            let qi = ((b * s_q + i) * heads + h) * d + f;
                            let kj = ((b * s_kv + j) * heads + h) * d + f;
                            dot += f64::from(q[qi]) * f64::from(k[kj]);
                        }
                        *score = dot * f64::from(scale);
                        max_s = max_s.max(*score);
                    }
                    let mut denom = 0.0_f64;
                    let mut probs = vec![0.0_f64; s_kv];
                    for (prob, &score) in probs.iter_mut().zip(&scores).take(max_j) {
                        *prob = (score - max_s).exp();
                        denom += *prob;
                    }
                    for f in 0..d {
                        let mut acc = 0.0_f64;
                        for (j, &prob) in probs.iter().enumerate().take(max_j) {
                            let vj = ((b * s_kv + j) * heads + h) * d + f;
                            acc += (prob / denom) * f64::from(v[vj]);
                        }
                        o_ref[((b * s_q + i) * heads + h) * d + f] = acc as f32;
                    }
                }
            }
        }
        assert_parity(
            &format!("sdpa_bshd_fwd_causal_{is_causal}"),
            &o,
            &o_ref,
            ParityTolerance {
                max_abs_err: 5e-4,
                min_cosine_sim: 0.999_9,
                max_relative_l2: Some(5e-4),
            },
        )?;

        let mut dq = vec![0.0_f32; n];
        let mut dk = vec![0.0_f32; n];
        let mut dv = vec![0.0_f32; n];
        sdpa_bshd_bwd_f32(
            &q, &k, &v, &o, &d_o, &lse, &mut dq, &mut dk, &mut dv, batch, heads, s_q, s_kv, d,
            is_causal, scale,
        );

        // Spot-check dQ, dK, dV against central finite differences on loss = sum(o * d_o)
        let eval_loss = |q_in: &[f32], k_in: &[f32], v_in: &[f32]| -> f64 {
            let mut o_tmp = vec![0.0_f32; n];
            let mut lse_tmp = vec![0.0_f32; batch * heads * s_q];
            sdpa_bshd_fwd_f32(
                q_in,
                k_in,
                v_in,
                &mut o_tmp,
                &mut lse_tmp,
                batch,
                heads,
                heads,
                s_q,
                s_kv,
                d,
                is_causal,
                scale,
            );
            o_tmp
                .iter()
                .zip(&d_o)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        };

        let eps = 1e-3_f32;
        for &idx in &[0_usize, 13, n / 2, n - 1] {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd_q =
                ((eval_loss(&qp, &k, &v) - eval_loss(&qm, &k, &v)) / f64::from(2.0 * eps)) as f32;
            ensure!(
                (dq[idx] - fd_q).abs() < 2e-3,
                "causal={is_causal} dQ[{idx}]: analytical={} fd={fd_q}",
                dq[idx]
            );

            let mut kp = k.clone();
            let mut km = k.clone();
            kp[idx] += eps;
            km[idx] -= eps;
            let fd_k =
                ((eval_loss(&q, &kp, &v) - eval_loss(&q, &km, &v)) / f64::from(2.0 * eps)) as f32;
            ensure!(
                (dk[idx] - fd_k).abs() < 2e-3,
                "causal={is_causal} dK[{idx}]: analytical={} fd={fd_k}",
                dk[idx]
            );

            let mut vp = v.clone();
            let mut vm = v.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let fd_v =
                ((eval_loss(&q, &k, &vp) - eval_loss(&q, &k, &vm)) / f64::from(2.0 * eps)) as f32;
            ensure!(
                (dv[idx] - fd_v).abs() < 2e-3,
                "causal={is_causal} dV[{idx}]: analytical={} fd={fd_v}",
                dv[idx]
            );
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 27-30: Device metadata, multithreaded safety, ModelRuntime, FP8 PerChannel edge cases
// ------------------------------------------------------------------------------------------------

#[test]
fn test_cpu_caps_and_device_metadata_invariants() -> Result<()> {
    let ctx = CpuContext::open()?;
    ensure!(CpuContext::NAME == "CPU");
    let caps = ctx.caps();
    ensure!(caps.kind == DeviceKind::Cpu);
    ensure!(caps.metal_tier.is_none());
    ensure!(caps.compute_capability.is_none());
    ensure!(caps.compute_units == ctx.logical_cores());
    ensure!(ctx.logical_cores() >= 1);
    ensure!(!ctx.device_name().is_empty());
    ensure!(ctx.recommended_max_working_set_bytes() > 0);
    ensure!(pcore_thread_count() >= 1);
    Ok(())
}

#[test]
fn test_cpu_buffer_concurrent_multi_thread_reads_and_disjoint_slices() -> Result<()> {
    let ctx = Arc::new(CpuContext::new());
    let n_threads = 8_usize;
    let chunk_u32 = 256_usize;
    let data: Vec<u32> = (0..(n_threads * chunk_u32) as u32).collect();
    let shared = Arc::new(ctx.buffer_from_slice(&data)?);

    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let ctx_c = Arc::clone(&ctx);
            let buf_c = Arc::clone(&shared);
            handles.push(scope.spawn(move || -> Result<()> {
                let off = tid * chunk_u32 * 4;
                let sub = buf_c.slice_owned(off, chunk_u32 * 4)?;
                let got = sub.to_vec::<u32>()?;
                for (i, &v) in got.iter().enumerate() {
                    ensure!(v == (tid * chunk_u32 + i) as u32);
                }
                // Exercise thread-local alloc/zero/fill/drop concurrently
                let mut local = ctx_c.alloc_buffer(1024, Placement::Device)?;
                ctx_c.fill_u32_buffer(&mut local, tid as u32)?;
                ctx_c.zero_buffer(&mut local)?;
                let mut check = [0xFF_u8; 16];
                ctx_c.read_device_bytes_at(&local, 0, &mut check)?;
                ensure!(check.iter().all(|&b| b == 0));
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("worker thread panicked"))??;
        }
        Ok(())
    })?;

    drop(shared);
    ensure!(
        ctx.current_allocated_bytes() == 0,
        "expected zero leaked bytes after threads drop, got {}",
        ctx.current_allocated_bytes()
    );
    Ok(())
}

#[test]
fn test_core_model_runtime_atomic_scratch_arena_and_residency_builder() -> Result<()> {
    let ctx = Arc::new(CpuContext::new());
    let mut lb = CpuLibrary::builder("rt_test");
    lb.register("add_one", |args| {
        let src = args.buffer_slice::<f32>(0, 4)?;
        let dst = args.buffer_mut_slice::<f32>(1, 4)?;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s + 1.0;
        }
        Ok(())
    });
    let rt = ModelRuntime::new(Arc::clone(&ctx), lb.build());
    ensure!(!rt.device_name().is_empty());
    ensure!(rt.library_bytes() > 0);

    let mut sb = rt.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0])?;
    sb.write_slice(8, &[30.0_f32])?; // overwrite element 2
    ensure!(sb.read_vec::<f32>(0, 4)? == [1.0, 2.0, 30.0, 4.0]);

    let mut res = rt.new_residency_set(1);
    res.add_buffer(&sb);
    res.commit_and_request();

    let arena = AtomicScratchArena::new(&rt, 4096)?;
    let mark = arena.mark();
    let out_slice = arena.alloc_f32(4)?;
    ensure!(arena.used_bytes() == 16);
    // Next allocation must start at 256-byte ARENA_ALIGN boundary
    let next_off = arena.alloc(16)?;
    ensure!(next_off == ARENA_ALIGN);

    let k = rt.pipeline("add_one")?;
    let batch = rt.begin_batch()?;
    batch.set_pipeline(&k);
    batch.set_buffer(0, &sb, 0);
    batch.set_slice(1, out_slice);
    batch.dispatch_threads((4, 1, 1), (4, 1, 1));
    batch.memory_barrier();
    batch.commit_and_wait()?;

    ensure!(out_slice.read_vec::<f32>(4)? == [2.0, 3.0, 31.0, 5.0]);
    arena.restore(mark);
    ensure!(arena.used_bytes() == mark);
    arena.reset();
    ensure!(arena.used_bytes() == 0);
    res.end_residency();
    Ok(())
}

#[test]
fn test_core_fp8_per_channel_and_subnormal_edge_values_roundtrip() -> Result<()> {
    let ctx = CpuContext::new();
    // All-zeros -> safe unit scale and all-zero bytes
    let (qz, sz) = quantize_f32_to_f8e4m3_per_tensor(&[0.0; 16]);
    ensure!(sz == 1.0 && qz.iter().all(|&b| b == 0));

    // Mixed NaN + finite spike -> scale ignores NaN and encodes finite values cleanly
    let mixed = [0.0_f32, -10.0, f32::NAN, 20.0, 0.5];
    let (qm, sm) = quantize_f32_to_f8e4m3_per_tensor(&mixed);
    ensure!(sm.is_finite() && sm > 0.0);
    let deq = dequantize_f8e4m3_to_f32(&qm, sm);
    ensure!(deq[2].is_nan());
    ensure!((deq[3] - 20.0).abs() < 1.5);
    ensure!(f8e4m3_to_f32(0x7F).is_nan() && f8e4m3_to_f32(0xFF).is_nan());

    // PerChannel Fp8Weight memory accounting with optional BF16 bias
    let out_features = 8;
    let in_features = 16;
    let w = Fp8Weight::<CpuContext> {
        weight: ctx.alloc_zeroed_buffer(out_features * in_features, Placement::Host)?,
        weight_scale: ctx.buffer_from_slice(&vec![0.1_f32; out_features])?,
        weight_scale_scalar: None,
        input_scale: Some(0.05),
        bias: Some(ctx.alloc_zeroed_buffer(out_features * 2, Placement::Host)?),
        out_features,
        in_features,
        granularity: Fp8ScaleGranularity::PerChannel,
    };
    ensure!(w.memory_bytes() == out_features * in_features + out_features * 4 + out_features * 2);
    Ok(())
}

#[test]
fn test_cpu_live_memory_telemetry_invariants() -> Result<()> {
    let ctx = CpuContext::new();
    let Some(tel) = ctx.memory_telemetry() else {
        // Non-macOS/non-Linux hosts do not report system memory telemetry.
        ensure!(!cfg!(any(target_os = "macos", target_os = "linux")));
        return Ok(());
    };
    ensure!(tel.total_bytes > 0, "total_bytes must be positive");
    ensure!(
        tel.available_bytes <= tel.total_bytes.saturating_sub(tel.wired_bytes),
        "available_bytes ({}) must not exceed total_bytes - wired_bytes",
        tel.available_bytes
    );
    if tel.pressure == tensa_core::MemoryPressure::Normal {
        ensure!(
            tel.available_bytes > 0,
            "normal-pressure host should report non-zero available_bytes"
        );
    }
    ensure!(
        !tel.unified_memory,
        "CPU backend reports unified_memory=false"
    );
    Ok(())
}
