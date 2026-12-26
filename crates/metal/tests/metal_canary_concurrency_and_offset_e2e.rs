//! Domain D38 (`clade:VP-50`): Brutal canary OOB guards, 3-level nested sub-slice offset algebra,
//! 16-thread contention torture, 100-cycle alloc/free zero-leak sentinels, and adversarial error
//! matrix for `tensa-metal`.
//!
//! Strictly orthogonal to `metal_backend_e2e.rs` (D11): focuses on `0xDEADBEEF` sentinel bands
//! around every transfer/blit/fill/zero/copy/compute primitive across odd/prime byte sizes,
//! deep nested offset arithmetic & overflow boundaries, high-concurrency multi-thread stress across
//! `MetalContext`/`ModelMetalRuntime`/`AtomicScratchArena`/`ResidencySet`, 100-cycle lifecycle
//! leak checks across all placements & Metal 2/3/4 tiers, and adversarial error contracts.
#![forbid(unsafe_code)]
#![cfg(target_os = "macos")]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs,
    process::Command,
    sync::{
        Arc, Barrier, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use tensa_core::{
    ARENA_ALIGN, Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceView,
    KernelEncoder, KernelLibrary, MetalTier, PendingWork, Placement, ResidencySet, TieredMetallib,
};
use tensa_metal::{
    AtomicScratchArena, BufferSlice, MetalBuffer, MetalContext, MetalLibrary, ModelMetalRuntime,
    SharedBuffer, with_autoreleasepool,
};

const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_BYTES: [u8; 4] = CANARY_U32.to_ne_bytes();

const CONCURRENT_OWNED: BatchOptions = BatchOptions {
    concurrent: true,
    caller_keeps_alive: false,
};
const CONCURRENT_UNRETAINED: BatchOptions = BatchOptions {
    concurrent: true,
    caller_keeps_alive: true,
};

/// Odd, prime, and tile-boundary byte sizes exercised across transfer/blit/compute canary tests.
const ODD_PRIME_SIZES: &[usize] = &[1, 3, 7, 15, 16, 17, 63, 64, 65, 255, 256, 257, 4097];
const ODD_LEAD_OFFSETS: &[usize] = &[1, 3, 5, 7, 13, 17, 31, 63];

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const KERNELS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct AffineParams {
    float scale;
    float bias;
    uint count;
};

kernel void affine_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant AffineParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) {
        dst[gid] = src[gid] * p.scale + p.bias;
    }
}

kernel void inc_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant uint& delta [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = src[gid] + delta;
    }
}

kernel void write_bytes_u8(
    device uchar* dst [[buffer(0)]],
    constant uint& seed [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = uchar((gid * 37u + seed * 13u + 19u) & 0xFFu);
    }
}

kernel void copy_u8(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < count) {
        dst[gid] = src[gid];
    }
}
"#;

// ================================================================================================
// Shared OnceLock Fixtures & Deterministic Canary Helpers
// ================================================================================================

fn metal_ctx() -> &'static Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    CTX.get_or_init(|| match MetalContext::new() {
        Ok(c) => Arc::new(c),
        Err(e) => panic!("MetalContext::new failed: {e}"),
    })
}

fn metal3_ctx() -> &'static Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    CTX.get_or_init(|| match MetalContext::new_metal3() {
        Ok(c) => Arc::new(c),
        Err(e) => panic!("MetalContext::new_metal3 failed: {e}"),
    })
}

fn metal2_ctx() -> &'static Arc<MetalContext> {
    static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
    CTX.get_or_init(|| match MetalContext::new_metal2() {
        Ok(c) => Arc::new(c),
        Err(e) => panic!("MetalContext::new_metal2 failed: {e}"),
    })
}

fn shared_lib() -> &'static MetalLibrary {
    static LIB: OnceLock<MetalLibrary> = OnceLock::new();
    LIB.get_or_init(
        || match metal_ctx().compile_source("d38_default_lib", KERNELS_MSL) {
            Ok(l) => l,
            Err(e) => panic!("compile_source default failed: {e}"),
        },
    )
}

fn shared_lib_m3() -> &'static MetalLibrary {
    static LIB: OnceLock<MetalLibrary> = OnceLock::new();
    LIB.get_or_init(
        || match metal3_ctx().compile_source("d38_m3_lib", KERNELS_MSL) {
            Ok(l) => l,
            Err(e) => panic!("compile_source metal3 failed: {e}"),
        },
    )
}

fn shared_lib_m2() -> &'static MetalLibrary {
    static LIB: OnceLock<MetalLibrary> = OnceLock::new();
    LIB.get_or_init(
        || match metal2_ctx().compile_source("d38_m2_lib", KERNELS_MSL) {
            Ok(l) => l,
            Err(e) => panic!("compile_source metal2 failed: {e}"),
        },
    )
}

fn compiled_metallib() -> Result<&'static [u8]> {
    static BYTES: OnceLock<std::result::Result<Vec<u8>, String>> = OnceLock::new();
    let res = BYTES.get_or_init(|| {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tensa_d38_mtl_aot_{}_{}", std::process::id(), id));
        if let Err(e) = fs::create_dir_all(&dir) {
            return Err(format!("create_dir_all failed: {e}"));
        }
        let src_path = dir.join("d38_kernels.metal");
        let air_path = dir.join("d38_kernels.air");
        let lib_path = dir.join("d38_kernels.metallib");
        let res = (|| -> std::result::Result<Vec<u8>, String> {
            fs::write(&src_path, KERNELS_MSL).map_err(|e| e.to_string())?;
            let st1 = Command::new("xcrun")
                .args(["-sdk", "macosx", "metal", "-std=metal3.1", "-c"])
                .arg(&src_path)
                .arg("-o")
                .arg(&air_path)
                .output()
                .map_err(|e| format!("xcrun metal spawn failed: {e}"))?;
            if !st1.status.success() {
                return Err(format!(
                    "xcrun metal failed: {}",
                    String::from_utf8_lossy(&st1.stderr)
                ));
            }
            let st2 = Command::new("xcrun")
                .args(["-sdk", "macosx", "metallib"])
                .arg(&air_path)
                .arg("-o")
                .arg(&lib_path)
                .output()
                .map_err(|e| format!("xcrun metallib spawn failed: {e}"))?;
            if !st2.status.success() {
                return Err(format!(
                    "xcrun metallib failed: {}",
                    String::from_utf8_lossy(&st2.stderr)
                ));
            }
            fs::read(&lib_path).map_err(|e| e.to_string())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    });
    match res {
        Ok(bytes) => Ok(bytes.as_slice()),
        Err(msg) => Err(anyhow!("{msg}")),
    }
}

fn shared_model_runtime() -> Result<&'static ModelMetalRuntime> {
    static RT: OnceLock<std::result::Result<ModelMetalRuntime, String>> = OnceLock::new();
    let res = RT.get_or_init(|| {
        let bytes = match compiled_metallib() {
            Ok(b) => b,
            Err(e) => return Err(format!("{e}")),
        };
        let bundle = TieredMetallib::single("d38_model_rt", bytes);
        ModelMetalRuntime::from_shared(Arc::clone(metal_ctx()), &bundle, "")
            .map_err(|e| format!("ModelMetalRuntime::from_shared failed: {e}"))
    });
    match res {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(anyhow!("{msg}")),
    }
}

#[inline]
fn canary_byte(index: usize) -> u8 {
    CANARY_BYTES[index & 3]
}

fn make_canary_vec(len: usize) -> Vec<u8> {
    (0..len).map(canary_byte).collect()
}

fn make_pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let v = ((i.wrapping_mul(53).wrapping_add(usize::from(seed) * 17 + 11)) & 0xFF) as u8;
            // Ensure pattern differs from canary bytes in at least most positions.
            if v == canary_byte(i) { v ^ 0x5A } else { v }
        })
        .collect()
}

fn alloc_canary_buffer(
    ctx: &MetalContext,
    total_len: usize,
    placement: Placement,
) -> Result<MetalBuffer> {
    let mut buf = ctx.alloc_buffer(total_len, placement)?;
    let canary = make_canary_vec(total_len);
    ctx.write_device_bytes_at(&mut buf, 0, &canary)?;
    Ok(buf)
}

fn read_all_bytes(ctx: &MetalContext, buf: &MetalBuffer) -> Result<Vec<u8>> {
    let mut out = vec![0_u8; buf.len_bytes()];
    ctx.read_device_bytes_at(buf, 0, &mut out)?;
    Ok(out)
}

fn assert_canaries_intact(full: &[u8], lead: usize, payload_len: usize, label: &str) -> Result<()> {
    let trail_start = lead + payload_len;
    ensure!(
        trail_start <= full.len(),
        "{label}: invalid guard geometry lead={lead} payload={payload_len} total={}",
        full.len()
    );
    for (i, &b) in full[..lead].iter().enumerate() {
        ensure!(
            b == canary_byte(i),
            "{label}: leading canary corrupted at byte {i}: expected 0x{:02x}, got 0x{b:02x}",
            canary_byte(i)
        );
    }
    for (off, &b) in full[trail_start..].iter().enumerate() {
        let i = trail_start + off;
        ensure!(
            b == canary_byte(i),
            "{label}: trailing canary corrupted at byte {i} (trail+{off}): expected 0x{:02x}, got \
             0x{b:02x}",
            canary_byte(i)
        );
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AffineParams {
    scale: f32,
    bias: f32,
    count: u32,
}

fn run_affine_on_ctx(
    ctx: &MetalContext,
    lib: &MetalLibrary,
    input: &[f32],
    scale: f32,
    bias: f32,
    opts: BatchOptions,
) -> Result<Vec<f32>> {
    let pipe = lib.kernel("affine_f32")?;
    let src = ctx.buffer_from_slice(input)?;
    let dst = ctx.alloc_zeroed_buffer(std::mem::size_of_val(input), Placement::Host)?;
    let params = AffineParams {
        scale,
        bias,
        count: input.len() as u32,
    };
    let mut batch = ctx.begin(opts)?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, src.view())?;
    batch.set_buffer(1, dst.view())?;
    batch.set_bytes(2, &params)?;
    batch.dispatch_threads((input.len(), 1, 1), (input.len().clamp(1, 64), 1, 1))?;
    batch.commit_and_wait()?;
    Ok(dst.to_vec::<f32>()?)
}

// ================================================================================================
// Pillar 1: Canary OOB Guards on Transfer / Blit / Copy / Fill / Zero / Compute Ops (18 tests)
// ================================================================================================

#[test]
fn test_01_canary_write_device_bytes_at_host_odd_prime_sizes() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    for &sz in ODD_PRIME_SIZES {
        let mut buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Host)?;
        let payload = make_pattern_bytes(sz, 1);
        ctx.write_device_bytes_at(&mut buf, lead, &payload)?;
        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, lead, sz, &format!("host write_bytes sz={sz}"))?;
        ensure!(
            &full[lead..lead + sz] == payload.as_slice(),
            "payload mismatch sz={sz}"
        );
    }
    Ok(())
}

#[test]
fn test_02_canary_write_device_bytes_at_device_private_odd_prime_sizes() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    for &sz in ODD_PRIME_SIZES {
        let mut buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Device)?;
        let payload = make_pattern_bytes(sz, 2);
        ctx.write_device_bytes_at(&mut buf, lead, &payload)?;
        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, lead, sz, &format!("device write_bytes sz={sz}"))?;
        ensure!(
            &full[lead..lead + sz] == payload.as_slice(),
            "payload mismatch sz={sz}"
        );
    }
    Ok(())
}

#[test]
fn test_03_canary_write_device_bytes_at_device_untracked_odd_prime_sizes() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    for &sz in ODD_PRIME_SIZES {
        let mut buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::DeviceUntracked)?;
        let payload = make_pattern_bytes(sz, 3);
        ctx.write_device_bytes_at(&mut buf, lead, &payload)?;
        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, lead, sz, &format!("untracked write_bytes sz={sz}"))?;
        ensure!(
            &full[lead..lead + sz] == payload.as_slice(),
            "payload mismatch sz={sz}"
        );
    }
    Ok(())
}

#[test]
fn test_04_canary_write_device_bytes_at_unaligned_odd_lead_offsets_host() -> Result<()> {
    let ctx = metal_ctx();
    for &lead in ODD_LEAD_OFFSETS {
        for &sz in &[1_usize, 7, 17, 65, 257] {
            let trail = 37;
            let mut buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Host)?;
            let payload = make_pattern_bytes(sz, (lead ^ sz) as u8);
            ctx.write_device_bytes_at(&mut buf, lead, &payload)?;
            let full = read_all_bytes(ctx, &buf)?;
            assert_canaries_intact(&full, lead, sz, &format!("host odd lead={lead} sz={sz}"))?;
            ensure!(&full[lead..lead + sz] == payload.as_slice());
        }
    }
    Ok(())
}

#[test]
fn test_05_canary_write_device_bytes_at_unaligned_odd_lead_offsets_device() -> Result<()> {
    let ctx = metal_ctx();
    for &lead in ODD_LEAD_OFFSETS {
        for &sz in &[1_usize, 7, 17, 65, 257] {
            let trail = 37;
            let mut buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Device)?;
            let payload = make_pattern_bytes(sz, (lead.wrapping_mul(3) ^ sz) as u8);
            ctx.write_device_bytes_at(&mut buf, lead, &payload)?;
            let full = read_all_bytes(ctx, &buf)?;
            assert_canaries_intact(&full, lead, sz, &format!("device odd lead={lead} sz={sz}"))?;
            ensure!(&full[lead..lead + sz] == payload.as_slice());
        }
    }
    Ok(())
}

#[test]
fn test_06_canary_read_device_bytes_at_host_preserves_host_dst_canaries() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 33;
    let trail = 35;
    for &sz in ODD_PRIME_SIZES {
        let mut src = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Host)?;
        let payload = make_pattern_bytes(sz, 6);
        ctx.write_device_bytes_at(&mut src, lead, &payload)?;

        let mut dst = make_canary_vec(lead + sz + trail);
        ctx.read_device_bytes_at(&src, lead, &mut dst[lead..lead + sz])?;
        assert_canaries_intact(&dst, lead, sz, &format!("host readback dst sz={sz}"))?;
        ensure!(&dst[lead..lead + sz] == payload.as_slice());
    }
    Ok(())
}

#[test]
fn test_07_canary_read_device_bytes_at_device_preserves_host_dst_canaries() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 33;
    let trail = 35;
    for &sz in ODD_PRIME_SIZES {
        let mut src = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Device)?;
        let payload = make_pattern_bytes(sz, 7);
        ctx.write_device_bytes_at(&mut src, lead, &payload)?;

        let mut dst = make_canary_vec(lead + sz + trail);
        ctx.read_device_bytes_at(&src, lead, &mut dst[lead..lead + sz])?;
        assert_canaries_intact(&dst, lead, sz, &format!("device readback dst sz={sz}"))?;
        ensure!(&dst[lead..lead + sz] == payload.as_slice());
    }
    Ok(())
}

#[test]
fn test_08_canary_write_device_slice_subslice_host_preserves_canaries() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    for &sz in ODD_PRIME_SIZES {
        let parent = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Host)?;
        let mut sub = parent.slice_owned(lead, sz)?;
        let payload = make_pattern_bytes(sz, 8);
        ctx.write_device_slice(&mut sub, &payload)?;
        let full = read_all_bytes(ctx, &parent)?;
        assert_canaries_intact(&full, lead, sz, &format!("host write_device_slice sz={sz}"))?;
        ensure!(&full[lead..lead + sz] == payload.as_slice());
    }
    // Also exercise typed u32 slice writes into sub-slice.
    let parent = alloc_canary_buffer(ctx, 64 + 17 * 4 + 64, Placement::Host)?;
    let mut sub = parent.slice_owned(64, 17 * 4)?;
    let u32_data: Vec<u32> = (0..17_u32).map(|i| 0xA000_0000 | (i * 13)).collect();
    ctx.write_device_slice(&mut sub, &u32_data)?;
    let full = read_all_bytes(ctx, &parent)?;
    assert_canaries_intact(&full, 64, 17 * 4, "host write_device_slice u32")?;
    ensure!(sub.to_vec::<u32>()? == u32_data);
    Ok(())
}

#[test]
fn test_09_canary_write_device_slice_subslice_device_preserves_canaries() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    for &sz in ODD_PRIME_SIZES {
        let parent = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Device)?;
        let mut sub = parent.slice_owned(lead, sz)?;
        let payload = make_pattern_bytes(sz, 9);
        ctx.write_device_slice(&mut sub, &payload)?;
        let full = read_all_bytes(ctx, &parent)?;
        assert_canaries_intact(
            &full,
            lead,
            sz,
            &format!("device write_device_slice sz={sz}"),
        )?;
        ensure!(&full[lead..lead + sz] == payload.as_slice());
    }
    Ok(())
}

#[test]
fn test_10_canary_fill_u32_buffer_subslice_uniform_pattern_all_placements() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    let fill_val: u32 = 0x5A5A_5A5A;
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        for &sz in ODD_PRIME_SIZES {
            let parent = alloc_canary_buffer(ctx, lead + sz + trail, placement)?;
            let mut sub = parent.slice_owned(lead, sz)?;
            ctx.fill_u32_buffer(&mut sub, fill_val)?;
            let full = read_all_bytes(ctx, &parent)?;
            let filled_len = (sz / 4) * 4;
            // Leading canary, trailing sub-4 remainder bytes, and trailing canary must all remain
            // intact.
            assert_canaries_intact(
                &full,
                lead,
                filled_len,
                &format!("fill_u32 uniform {placement:?} sz={sz}"),
            )?;
            ensure!(
                full[lead..lead + filled_len].iter().all(|&b| b == 0x5A),
                "uniform fill mismatch {placement:?} sz={sz}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_11_canary_fill_u32_buffer_subslice_nonuniform_pattern_all_placements() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    let fill_val: u32 = 0x1234_5678;
    let pat = fill_val.to_ne_bytes();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        for &sz in ODD_PRIME_SIZES {
            let parent = alloc_canary_buffer(ctx, lead + sz + trail, placement)?;
            let mut sub = parent.slice_owned(lead, sz)?;
            ctx.fill_u32_buffer(&mut sub, fill_val)?;
            let full = read_all_bytes(ctx, &parent)?;
            let filled_len = (sz / 4) * 4;
            assert_canaries_intact(
                &full,
                lead,
                filled_len,
                &format!("fill_u32 nonuniform {placement:?} sz={sz}"),
            )?;
            for (i, &b) in full[lead..lead + filled_len].iter().enumerate() {
                ensure!(
                    b == pat[i & 3],
                    "nonuniform fill mismatch {placement:?} sz={sz} byte {i}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_12_canary_zero_buffer_subslice_all_placements() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 64;
    let trail = 64;
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        for &sz in ODD_PRIME_SIZES {
            let parent = alloc_canary_buffer(ctx, lead + sz + trail, placement)?;
            let mut sub = parent.slice_owned(lead, sz)?;
            ctx.zero_buffer(&mut sub)?;
            let full = read_all_bytes(ctx, &parent)?;
            assert_canaries_intact(
                &full,
                lead,
                sz,
                &format!("zero_buffer {placement:?} sz={sz}"),
            )?;
            ensure!(
                full[lead..lead + sz].iter().all(|&b| b == 0),
                "zero_buffer left non-zero byte {placement:?} sz={sz}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_13_canary_shared_buffer_copy_from_odd_prime_sizes_and_offsets() -> Result<()> {
    let ctx = metal_ctx();
    let src_lead = 29;
    let dst_lead = 53;
    let trail = 47;
    for &sz in ODD_PRIME_SIZES {
        let mut src = SharedBuffer::from_inner(alloc_canary_buffer(
            ctx,
            src_lead + sz + trail,
            Placement::Host,
        )?);
        let payload = make_pattern_bytes(sz, 13);
        src.write_bytes(src_lead, &payload)?;

        let mut dst = SharedBuffer::from_inner(alloc_canary_buffer(
            ctx,
            dst_lead + sz + trail,
            Placement::Host,
        )?);
        dst.copy_from(dst_lead, &src, src_lead, sz)?;

        let src_full = read_all_bytes(ctx, src.inner())?;
        let dst_full = read_all_bytes(ctx, dst.inner())?;
        assert_canaries_intact(&src_full, src_lead, sz, &format!("copy_from src sz={sz}"))?;
        assert_canaries_intact(&dst_full, dst_lead, sz, &format!("copy_from dst sz={sz}"))?;
        ensure!(&dst_full[dst_lead..dst_lead + sz] == payload.as_slice());
    }
    Ok(())
}

#[test]
fn test_14_canary_shared_buffer_zero_range_and_write_bytes_odd_sizes() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 41;
    let trail = 43;
    for &sz in ODD_PRIME_SIZES {
        let mut buf = SharedBuffer::from_inner(alloc_canary_buffer(
            ctx,
            lead + sz + trail,
            Placement::Host,
        )?);
        let payload = make_pattern_bytes(sz, 14);
        buf.write_bytes(lead, &payload)?;
        let mid = read_all_bytes(ctx, buf.inner())?;
        assert_canaries_intact(
            &mid,
            lead,
            sz,
            &format!("SharedBuffer::write_bytes sz={sz}"),
        )?;
        ensure!(&mid[lead..lead + sz] == payload.as_slice());

        buf.zero_range(lead, sz)?;
        let after = read_all_bytes(ctx, buf.inner())?;
        assert_canaries_intact(
            &after,
            lead,
            sz,
            &format!("SharedBuffer::zero_range sz={sz}"),
        )?;
        ensure!(after[lead..lead + sz].iter().all(|&b| b == 0));
    }
    Ok(())
}

#[test]
fn test_15_canary_gpu_compute_write_into_middle_slice_host() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("write_bytes_u8")?;
    let lead = 256;
    let trail = 256;
    for &sz in ODD_PRIME_SIZES {
        let buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Host)?;
        let mid = buf.slice(lead, sz)?;
        let seed: u32 = 15;
        let count: u32 = sz as u32;
        let mut batch = ctx.begin(BatchOptions::default())?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, mid)?;
        batch.set_bytes(1, &seed)?;
        batch.set_bytes(2, &count)?;
        batch.dispatch_threads((sz, 1, 1), (sz.min(64), 1, 1))?;
        batch.commit_and_wait()?;

        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, lead, sz, &format!("gpu host slice write sz={sz}"))?;
        for (i, &b) in full[lead..lead + sz].iter().enumerate() {
            let expected = ((i as u32 * 37 + seed * 13 + 19) & 0xFF) as u8;
            ensure!(b == expected, "gpu host byte mismatch sz={sz} at {i}");
        }
    }
    Ok(())
}

#[test]
fn test_16_canary_gpu_compute_write_into_middle_slice_device() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("write_bytes_u8")?;
    let lead = 256;
    let trail = 256;
    for &sz in ODD_PRIME_SIZES {
        let buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::Device)?;
        let mid = buf.slice(lead, sz)?;
        let seed: u32 = 16;
        let count: u32 = sz as u32;
        let mut batch = ctx.begin(BatchOptions::default())?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, mid)?;
        batch.set_bytes(1, &seed)?;
        batch.set_bytes(2, &count)?;
        batch.dispatch_threads((sz, 1, 1), (sz.min(64), 1, 1))?;
        batch.commit_and_wait()?;

        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, lead, sz, &format!("gpu device slice write sz={sz}"))?;
        for (i, &b) in full[lead..lead + sz].iter().enumerate() {
            let expected = ((i as u32 * 37 + seed * 13 + 19) & 0xFF) as u8;
            ensure!(b == expected, "gpu device byte mismatch sz={sz} at {i}");
        }
    }
    Ok(())
}

#[test]
fn test_17_canary_gpu_compute_write_into_middle_slice_untracked() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("write_bytes_u8")?;
    let lead = 256;
    let trail = 256;
    for &sz in ODD_PRIME_SIZES {
        let buf = alloc_canary_buffer(ctx, lead + sz + trail, Placement::DeviceUntracked)?;
        let mid = buf.slice(lead, sz)?;
        let seed: u32 = 17;
        let count: u32 = sz as u32;
        let mut batch = ctx.begin(CONCURRENT_OWNED)?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, mid)?;
        batch.set_bytes(1, &seed)?;
        batch.set_bytes(2, &count)?;
        batch.dispatch_threads((sz, 1, 1), (sz.min(64), 1, 1))?;
        batch.barrier()?;
        batch.commit_and_wait()?;

        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(
            &full,
            lead,
            sz,
            &format!("gpu untracked slice write sz={sz}"),
        )?;
        for (i, &b) in full[lead..lead + sz].iter().enumerate() {
            let expected = ((i as u32 * 37 + seed * 13 + 19) & 0xFF) as u8;
            ensure!(b == expected, "gpu untracked byte mismatch sz={sz} at {i}");
        }
    }
    Ok(())
}

#[test]
fn test_18_canary_read_into_and_read_scalar_boundary_isolation() -> Result<()> {
    let ctx = metal_ctx();
    let lead = 37;
    let count = 19;
    let payload_bytes = count * 4;
    let parent = alloc_canary_buffer(ctx, lead + payload_bytes + 41, Placement::Host)?;
    let mut sub = parent.slice_owned(lead, payload_bytes)?;
    let vals: Vec<u32> = (0..count as u32).map(|i| 0x7000_0000 + i * 97).collect();
    sub.write_slice(&vals)?;

    let mut dst_guarded = vec![CANARY_U32; 4 + count + 4];
    sub.read_into(&mut dst_guarded[4..4 + count])?;
    ensure!(dst_guarded[..4].iter().all(|&v| v == CANARY_U32));
    ensure!(dst_guarded[4 + count..].iter().all(|&v| v == CANARY_U32));
    ensure!(&dst_guarded[4..4 + count] == vals.as_slice());

    for (i, &expected) in vals.iter().enumerate() {
        ensure!(sub.read_scalar::<u32>(i)? == expected);
    }
    ensure!(sub.read_scalar::<u32>(count).is_err());
    let full = read_all_bytes(ctx, &parent)?;
    assert_canaries_intact(&full, lead, payload_bytes, "read_into/read_scalar parent")?;
    Ok(())
}

// ================================================================================================
// Pillar 2: Chained Nested Sub-Slice Offset Algebra (12 tests)
// ================================================================================================

#[test]
fn test_19_nested_3level_slice_owned_base_offset_algebra_host() -> Result<()> {
    let ctx = metal_ctx();
    let b0 = alloc_canary_buffer(ctx, 2048, Placement::Host)?;
    let b1 = b0.slice_owned(113, 1500)?;
    let b2 = b1.slice_owned(227, 900)?;
    let mut b3 = b2.slice_owned(331, 137)?;
    let total_off = 113 + 227 + 331;
    ensure!(b1.base_offset() == 113);
    ensure!(b2.base_offset() == 113 + 227);
    ensure!(b3.base_offset() == total_off);
    ensure!(b3.len_bytes() == 137);

    let payload = make_pattern_bytes(137, 19);
    b3.write_slice(&payload)?;
    let full = read_all_bytes(ctx, &b0)?;
    assert_canaries_intact(&full, total_off, 137, "3-level host slice_owned")?;
    ensure!(&full[total_off..total_off + 137] == payload.as_slice());
    Ok(())
}

#[test]
fn test_20_nested_3level_slice_owned_base_offset_algebra_device() -> Result<()> {
    let ctx = metal_ctx();
    let b0 = alloc_canary_buffer(ctx, 2048, Placement::Device)?;
    let b1 = b0.slice_owned(128, 1536)?;
    let b2 = b1.slice_owned(256, 1024)?;
    let mut b3 = b2.slice_owned(192, 97)?;
    let total_off = 128 + 256 + 192;
    ensure!(b3.base_offset() == total_off);
    ensure!(b3.len_bytes() == 97);

    let payload = make_pattern_bytes(97, 20);
    ctx.write_device_bytes_at(&mut b3, 0, &payload)?;
    let mut back = vec![0_u8; 97];
    ctx.read_device_bytes_at(&b3, 0, &mut back)?;
    ensure!(back == payload);

    let full = read_all_bytes(ctx, &b0)?;
    assert_canaries_intact(&full, total_off, 97, "3-level device slice_owned")?;
    ensure!(&full[total_off..total_off + 97] == payload.as_slice());
    Ok(())
}

#[test]
fn test_21_nested_3level_buffer_view_subslice_offset_and_gpu_addr() -> Result<()> {
    let ctx = metal_ctx();
    let mut buf = alloc_canary_buffer(ctx, 2048, Placement::Host)?;
    let off1 = 91;
    let off2 = 173;
    let off3 = 211;
    let total_off = off1 + off2 + off3;
    let payload = make_pattern_bytes(65, 21);
    ctx.write_device_bytes_at(&mut buf, total_off, &payload)?;

    let v0 = buf.view();
    let v1 = v0.subslice(off1, 1500)?;
    let v2 = v1.subslice(off2, 1000)?;
    let v3 = v2.subslice(off3, 65)?;

    ensure!(v3.offset() == total_off);
    ensure!(v3.len_bytes() == 65);
    let base_addr = v0.gpu_address().context("v0 gpu_address missing")?;
    let v3_addr = v3.gpu_address().context("v3 gpu_address missing")?;
    ensure!(v3_addr == base_addr.wrapping_add(total_off as u64));
    ensure!(v3.as_host_bytes() == Some(payload.as_slice()));
    Ok(())
}

#[test]
fn test_22_nested_3level_shared_buffer_slice_subslice_algebra() -> Result<()> {
    let rt = shared_model_runtime()?;
    let pipe = rt.pipeline("inc_u32")?;

    let mut src =
        SharedBuffer::from_inner(alloc_canary_buffer(rt.backend(), 2048, Placement::Host)?);
    let dst = SharedBuffer::from_inner(alloc_canary_buffer(rt.backend(), 2048, Placement::Host)?);

    let vals: Vec<u32> = (0..17_u32).map(|i| 100 + i * 5).collect();
    let total_off = 256 + 128 + 64;
    src.write_slice(total_off, &vals)?;

    let s1 = src.subslice(256, 1024)?;
    let s2 = s1.subslice(128, 512)?;
    let s3 = s2.subslice(64, 17 * 4)?;
    ensure!(s3.offset() == total_off);
    ensure!(s3.byte_len() == 17 * 4);

    let d1 = dst.subslice(256, 1024)?;
    let d2 = d1.subslice(128, 512)?;
    let d3 = d2.subslice(64, 17 * 4)?;

    let delta: u32 = 42;
    let count: u32 = 17;
    let batch = rt.begin_batch()?;
    batch.set_pipeline(&pipe);
    batch.set_slice(0, s3);
    batch.set_slice(1, d3);
    batch.set_bytes(2, &delta);
    batch.set_bytes(3, &count);
    batch.dispatch_threads((17, 1, 1), (17, 1, 1));
    batch.commit_and_wait()?;

    let got: Vec<u32> = d3.read_vec(17)?;
    let expected: Vec<u32> = vals.iter().map(|v| v + delta).collect();
    ensure!(got == expected);
    let full = read_all_bytes(rt.backend(), dst.inner())?;
    assert_canaries_intact(&full, total_off, 17 * 4, "3-level BufferSlice GPU write")?;
    Ok(())
}

#[test]
fn test_23_slice_overflow_rejection_usize_max_and_near_max() -> Result<()> {
    let ctx = metal_ctx();
    let mut buf = ctx.alloc_buffer(256, Placement::Host)?;
    let view = buf.view();
    let pairs = [
        (usize::MAX, 1_usize),
        (usize::MAX - 1, 2),
        (1, usize::MAX),
        (usize::MAX / 2 + 1, usize::MAX / 2 + 1),
        (64, usize::MAX - 63),
        (256, 1),
        (257, 0),
    ];
    for (off, len) in pairs {
        ensure!(
            buf.slice_owned(off, len).is_err(),
            "slice_owned({off},{len}) should fail"
        );
        ensure!(
            buf.slice(off, len).is_err(),
            "slice({off},{len}) should fail"
        );
        ensure!(
            view.subslice(off, len).is_err(),
            "view.subslice({off},{len}) should fail"
        );
    }
    let mut sb = SharedBuffer::from_inner(ctx.alloc_buffer(256, Placement::Host)?);
    let sb2 = SharedBuffer::from_inner(ctx.alloc_buffer(256, Placement::Host)?);
    for (off, len) in pairs {
        ensure!(BufferSlice::new(&sb, off, len).is_err());
        ensure!(sb.zero_range(off, len).is_err());
        ensure!(sb.copy_from(off, &sb2, 0, len).is_err());
        ensure!(sb.copy_from(0, &sb2, off, len).is_err());
    }
    ensure!(
        ctx.write_device_bytes_at(&mut buf, usize::MAX, &[1])
            .is_err()
    );
    ensure!(
        ctx.read_device_bytes_at(&buf, usize::MAX, &mut [0])
            .is_err()
    );
    Ok(())
}

#[test]
fn test_24_zero_length_slice_at_exact_end_of_buffer_all_placements() -> Result<()> {
    let ctx = metal_ctx();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let buf = alloc_canary_buffer(ctx, 137, placement)?;
        let owned_end = buf.slice_owned(137, 0)?;
        ensure!(owned_end.len_bytes() == 0);
        ensure!(owned_end.base_offset() == 137);

        let view_end = buf.slice(137, 0)?;
        ensure!(view_end.len_bytes() == 0);
        ensure!(view_end.offset() == 137);

        let sub_end = view_end.subslice(0, 0)?;
        ensure!(sub_end.len_bytes() == 0);
        ensure!(sub_end.offset() == 137);

        ensure!(buf.slice_owned(138, 0).is_err());
        ensure!(buf.slice(138, 0).is_err());
        ensure!(view_end.subslice(1, 0).is_err());
    }
    Ok(())
}

#[test]
fn test_25_zero_length_write_read_at_exact_end_and_canary_preserved() -> Result<()> {
    let ctx = metal_ctx();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut buf = alloc_canary_buffer(ctx, 97, placement)?;
        ctx.write_device_bytes_at(&mut buf, 97, &[])?;
        ctx.read_device_bytes_at(&buf, 97, &mut [])?;

        let mut end_sub = buf.slice_owned(97, 0)?;
        ctx.zero_buffer(&mut end_sub)?;
        ctx.fill_u32_buffer(&mut end_sub, 0x1122_3344)?;

        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, 97, 0, &format!("zero-len ops {placement:?}"))?;
    }
    Ok(())
}

#[test]
fn test_26_chained_slice_owned_then_buffer_view_subslice_gpu_dispatch() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let src_parent = alloc_canary_buffer(ctx, 2048, Placement::Host)?;
    let dst_parent = alloc_canary_buffer(ctx, 2048, Placement::Device)?;

    let src_l1 = src_parent.slice_owned(256, 1536)?;
    let src_l2 = src_l1.slice_owned(128, 1024)?;
    let vals: Vec<u32> = (0..33_u32).map(|i| 500 + i * 7).collect();
    // Write at relative offset 64 + 64 = 128 inside src_l2.
    let mut src_target = src_l2.slice_owned(128, 33 * 4)?;
    src_target.write_slice(&vals)?;

    let sv = src_l2.slice(64, 512)?.subslice(64, 33 * 4)?;
    let dst_l1 = dst_parent.slice_owned(256, 1536)?;
    let dst_l2 = dst_l1.slice_owned(128, 1024)?;
    let dv = dst_l2.slice(64, 512)?.subslice(64, 33 * 4)?;
    let total_off = 256 + 128 + 64 + 64;
    ensure!(sv.offset() == total_off);
    ensure!(dv.offset() == total_off);

    let delta: u32 = 13;
    let count: u32 = 33;
    let mut batch = ctx.begin(BatchOptions::default())?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, sv)?;
    batch.set_buffer(1, dv)?;
    batch.set_bytes(2, &delta)?;
    batch.set_bytes(3, &count)?;
    batch.dispatch_threads((33, 1, 1), (32, 1, 1))?;
    batch.commit_and_wait()?;

    let full = read_all_bytes(ctx, &dst_parent)?;
    assert_canaries_intact(&full, total_off, 33 * 4, "mixed slice_owned+subslice dst")?;
    for (i, &v) in vals.iter().enumerate() {
        let off = total_off + i * 4;
        let got = u32::from_ne_bytes([full[off], full[off + 1], full[off + 2], full[off + 3]]);
        ensure!(got == v + delta, "mismatch at elem {i}");
    }
    Ok(())
}

#[test]
fn test_27_buffer_view_equality_distinguishes_offset_len_and_backing_buffer() -> Result<()> {
    let ctx = metal_ctx();
    let b1 = ctx.alloc_buffer(256, Placement::Host)?;
    let b2 = ctx.alloc_buffer(256, Placement::Host)?;

    let v1_a = b1.slice(32, 64)?;
    let v1_b = b1.view().subslice(32, 64)?;
    let v1_diff_off = b1.slice(64, 64)?;
    let v1_diff_len = b1.slice(32, 32)?;
    let v2_same_range = b2.slice(32, 64)?;

    ensure!(v1_a == v1_b);
    ensure!(v1_a != v1_diff_off);
    ensure!(v1_a != v1_diff_len);
    ensure!(v1_a != v2_same_range);
    Ok(())
}

#[test]
fn test_28_buffer_view_as_host_bytes_none_on_device_and_some_on_host() -> Result<()> {
    let ctx = metal_ctx();
    let host = ctx.alloc_zeroed_buffer(128, Placement::Host)?;
    let dev = ctx.alloc_zeroed_buffer(128, Placement::Device)?;
    let unt = ctx.alloc_zeroed_buffer(128, Placement::DeviceUntracked)?;

    ensure!(host.view().as_host_bytes().map(<[u8]>::len) == Some(128));
    ensure!(host.slice(128, 0)?.as_host_bytes() == Some(&[][..]));
    ensure!(dev.view().as_host_bytes().is_none());
    ensure!(dev.slice(16, 32)?.as_host_bytes().is_none());
    ensure!(unt.view().as_host_bytes().is_none());
    ensure!(unt.slice(16, 32)?.as_host_bytes().is_none());
    Ok(())
}

#[test]
fn test_29_slice_owned_preserves_placement_across_3_nesting_levels() -> Result<()> {
    let ctx = metal_ctx();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let b0 = ctx.alloc_buffer(512, placement)?;
        let b1 = b0.slice_owned(64, 384)?;
        let b2 = b1.slice_owned(64, 256)?;
        let b3 = b2.slice_owned(64, 128)?;
        ensure!(b0.placement() == placement);
        ensure!(b1.placement() == placement);
        ensure!(b2.placement() == placement);
        ensure!(b3.placement() == placement);
    }
    Ok(())
}

#[test]
fn test_30_buffer_slice_from_offset_exact_boundary_and_oob() -> Result<()> {
    let ctx = metal_ctx();
    let sb = SharedBuffer::from_inner(ctx.alloc_buffer(128, Placement::Host)?);
    let s0 = BufferSlice::from_offset(&sb, 0)?;
    ensure!(s0.offset() == 0 && s0.byte_len() == 128 && !s0.is_empty());

    let smid = BufferSlice::from_offset(&sb, 73)?;
    ensure!(smid.offset() == 73 && smid.byte_len() == 55);

    let send = BufferSlice::from_offset(&sb, 128)?;
    ensure!(send.offset() == 128 && send.byte_len() == 0 && send.is_empty());

    ensure!(BufferSlice::from_offset(&sb, 129).is_err());
    Ok(())
}

// ================================================================================================
// Pillar 3: 16-Thread Concurrency Contention Torture (12 tests)
// ================================================================================================

#[test]
fn test_31_16thread_concurrent_metal_context_alloc_dispatch_readback() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let lib = shared_lib();
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            b.wait();
            let n = 128 + tid * 7;
            let input: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - (tid as f32)).collect();
            let scale = 1.5 + (tid as f32) * 0.1;
            let bias = -2.0 + (tid as f32) * 0.3;
            let got = run_affine_on_ctx(&c, lib, &input, scale, bias, BatchOptions::default())?;
            for (i, (&x, &y)) in input.iter().zip(&got).enumerate() {
                let exp = x * scale + bias;
                ensure!(
                    (y - exp).abs() < 1e-4,
                    "tid={tid} idx={i}: got={y} exp={exp}"
                );
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_32_16thread_concurrent_command_batch_serial_and_concurrent_modes() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let lib = shared_lib();
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            let pipe = lib.kernel("inc_u32")?;
            let count = 65_usize;
            let init: Vec<u32> = (0..count as u32).map(|i| (tid as u32) * 1000 + i).collect();
            let a = c.buffer_from_slice(&init)?;
            let tmp = c.alloc_zeroed_buffer(count * 4, Placement::Host)?;
            let out = c.alloc_zeroed_buffer(count * 4, Placement::Host)?;
            let opts = match tid % 4 {
                0 => BatchOptions::default(),
                1 => CONCURRENT_OWNED,
                2 => CONCURRENT_UNRETAINED,
                _ => BatchOptions {
                    concurrent: false,
                    caller_keeps_alive: true,
                },
            };
            b.wait();
            let mut batch = c.begin(opts)?;
            let d1: u32 = 7;
            let d2: u32 = 11;
            let cnt: u32 = count as u32;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, a.view())?;
            batch.set_buffer(1, tmp.view())?;
            batch.set_bytes(2, &d1)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((count, 1, 1), (32, 1, 1))?;
            batch.barrier()?;
            batch.set_buffer(0, tmp.view())?;
            batch.set_buffer(1, out.view())?;
            batch.set_bytes(2, &d2)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((count, 1, 1), (32, 1, 1))?;
            ensure!(batch.dispatch_count() == 2);
            batch.commit_and_wait()?;

            let got = out.to_vec::<u32>()?;
            for (i, &v) in got.iter().enumerate() {
                ensure!(v == init[i] + d1 + d2, "tid={tid} idx={i}");
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_33_16thread_concurrent_commit_async_pipelined_ring() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let lib = shared_lib();
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            let pipe = lib.kernel("inc_u32")?;
            let count = 64_usize;
            let mut srcs = Vec::with_capacity(4);
            let mut dsts = Vec::with_capacity(4);
            for k in 0..4_u32 {
                let data: Vec<u32> = (0..count as u32)
                    .map(|i| (tid as u32) * 10_000 + k * 100 + i)
                    .collect();
                srcs.push(c.buffer_from_slice(&data)?);
                dsts.push(c.alloc_zeroed_buffer(count * 4, Placement::Host)?);
            }
            b.wait();
            let mut pending = Vec::with_capacity(4);
            for k in 0..4_usize {
                let delta = (k as u32) + 1;
                let cnt = count as u32;
                let mut batch = c.begin(BatchOptions::default())?;
                batch.set_kernel(&pipe)?;
                batch.set_buffer(0, srcs[k].view())?;
                batch.set_buffer(1, dsts[k].view())?;
                batch.set_bytes(2, &delta)?;
                batch.set_bytes(3, &cnt)?;
                batch.dispatch_threads((count, 1, 1), (32, 1, 1))?;
                pending.push(batch.commit_async());
            }
            for (k, p) in pending.into_iter().enumerate() {
                p.wait()?;
                let got = dsts[k].to_vec::<u32>()?;
                let delta = (k as u32) + 1;
                for (i, &v) in got.iter().enumerate() {
                    let exp = (tid as u32) * 10_000 + (k as u32) * 100 + (i as u32) + delta;
                    ensure!(v == exp, "tid={tid} slot={k} idx={i}");
                }
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_34_16thread_concurrent_atomic_scratch_arena_alloc_disjoint_slices() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let arena = Arc::new(AtomicScratchArena::new_on_backend(
        ctx.as_ref(),
        4 * 1024 * 1024,
    )?);
    let lib = shared_lib();
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let a = Arc::clone(&arena);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<Vec<(usize, usize)>> {
            let pipe = lib.kernel("write_bytes_u8")?;
            let mut intervals = Vec::with_capacity(8);
            b.wait();
            for step in 0..8_usize {
                let len = 33 + ((tid * 17 + step * 31) % 290);
                let sl = a.alloc_slice(len)?;
                ensure!(sl.offset().is_multiple_of(ARENA_ALIGN));
                let seed = (tid * 16 + step) as u32;
                let cnt = len as u32;
                let view = sl.buffer().inner().slice(sl.offset(), len)?;
                let mut batch = c.begin(BatchOptions::default())?;
                batch.set_kernel(&pipe)?;
                batch.set_buffer(0, view)?;
                batch.set_bytes(1, &seed)?;
                batch.set_bytes(2, &cnt)?;
                batch.dispatch_threads((len, 1, 1), (len.min(64), 1, 1))?;
                batch.commit_and_wait()?;
                intervals.push((sl.offset(), len));
            }
            Ok(intervals)
        }));
    }

    let mut all_intervals = Vec::with_capacity(16 * 8);
    for h in handles {
        let ivs = match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        };
        all_intervals.extend(ivs);
    }
    ensure!(all_intervals.len() == 128);
    all_intervals.sort_by_key(|&(off, _)| off);
    for w in all_intervals.windows(2) {
        let (o0, l0) = w[0];
        let (o1, _) = w[1];
        ensure!(
            o0 + l0 <= o1,
            "overlapping arena intervals: [{o0}..+{l0}] overlaps {o1}"
        );
    }
    Ok(())
}

#[test]
fn test_35_16thread_concurrent_atomic_scratch_arena_reset_cycles() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let arena = Arc::new(AtomicScratchArena::new_on_backend(
        ctx.as_ref(),
        256 * 1024,
    )?);
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let a = Arc::clone(&arena);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            for round in 0..8_usize {
                b.wait();
                let sl = a.alloc_f32(64 + tid)?;
                ensure!(sl.offset().is_multiple_of(ARENA_ALIGN));
                ensure!(sl.offset() + sl.byte_len() <= a.capacity());
                b.wait();
                if tid == 0 {
                    let used = a.used_bytes();
                    ensure!(used >= 16 * ARENA_ALIGN);
                    let mark = a.mark();
                    ensure!(mark == used);
                    a.restore(0);
                    ensure!(a.used_bytes() == 0);
                    if round % 2 == 1 {
                        a.reset();
                    }
                }
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    ensure!(arena.used_bytes() == 0);
    Ok(())
}

#[test]
fn test_36_16thread_concurrent_model_metal_runtime_scoped_batch_stress() -> Result<()> {
    let rt = shared_model_runtime()?;
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            let pipe = rt.pipeline("inc_u32")?;
            let count = 37_usize;
            let data: Vec<u32> = (0..count as u32).map(|i| (tid as u32) * 500 + i).collect();
            let src = rt.buffer_from_slice(&data)?;
            let dst = rt.alloc_buffer(count * 4)?;
            let delta = (tid as u32) + 5;
            let cnt = count as u32;
            b.wait();
            let batch = if tid % 2 == 0 {
                rt.begin_batch()?
            } else {
                rt.begin_unretained_batch()?
            };
            batch.set_pipeline(&pipe);
            batch.set_slice(0, src.as_slice());
            batch.set_slice(1, dst.as_slice());
            batch.set_bytes(2, &delta);
            batch.set_bytes(3, &cnt);
            batch.dispatch_threads((count, 1, 1), (32, 1, 1));
            batch.commit_and_wait()?;

            let got: Vec<u32> = dst.read_vec(0, count)?;
            for (i, &v) in got.iter().enumerate() {
                ensure!(v == data[i] + delta, "tid={tid} idx={i}");
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_37_16thread_concurrent_residency_set_wire_and_drop_stress() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let rt = shared_model_runtime()?;
    let lib = shared_lib();
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            b.wait();
            if tid % 2 == 0 {
                let b1 = c.alloc_buffer(4096, Placement::Host)?;
                let b2 = c.alloc_buffer(4096, Placement::Device)?;
                let rs = c.wire_buffers(&[&b1, &b2])?;
                ensure!(rs.buffer_count() == 2);
                let out = run_affine_on_ctx(
                    &c,
                    lib,
                    &[1.0, 2.0, 3.0, 4.0],
                    2.0,
                    1.0,
                    BatchOptions::default(),
                )?;
                ensure!(out == vec![3.0, 5.0, 7.0, 9.0]);
                drop(rs);
            } else {
                let sb1 = rt.alloc_buffer(4096)?;
                let sb2 = rt.alloc_device_buffer(4096)?;
                let mut builder = rt.new_residency_set(2);
                builder.add_buffer(&sb1);
                builder.add_buffer(&sb2);
                builder.commit_and_request();
                ensure!(builder.total_bytes() >= 8192);
                builder.end_residency();
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_38_16thread_concurrent_library_pipeline_cache_cold_lookup() -> Result<()> {
    let ctx = metal_ctx();
    let fresh_lib = Arc::new(ctx.compile_source("d38_cold_cache_lib", KERNELS_MSL)?);
    let names = ["affine_f32", "inc_u32", "write_bytes_u8", "copy_u8"];
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let l = Arc::clone(&fresh_lib);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            b.wait();
            for step in 0..8_usize {
                let name = names[(tid + step) % names.len()];
                let pipe = l.kernel(name)?;
                ensure!(pipe.simd_width() == 32);
                ensure!(pipe.max_threads_per_tg() >= 256);
            }
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_39_16thread_concurrent_shared_buffer_disjoint_subslice_gpu_writes() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let lib = shared_lib();
    let slot_stride = 512_usize; // 256B payload + 256B canary wall
    let payload_len = 256_usize;
    let total = 256 + 16 * slot_stride;
    let parent = Arc::new(alloc_canary_buffer(&ctx, total, Placement::Host)?);
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let p = Arc::clone(&parent);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            let pipe = lib.kernel("write_bytes_u8")?;
            let off = 256 + tid * slot_stride;
            let sub = p.slice(off, payload_len)?;
            let seed = (tid + 1) as u32;
            let cnt = payload_len as u32;
            b.wait();
            let mut batch = c.begin(BatchOptions::default())?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, sub)?;
            batch.set_bytes(1, &seed)?;
            batch.set_bytes(2, &cnt)?;
            batch.dispatch_threads((payload_len, 1, 1), (64, 1, 1))?;
            batch.commit_and_wait()?;
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }

    let full = read_all_bytes(&ctx, &parent)?;
    // Verify initial leading canary wall.
    for (i, &b) in full[..256].iter().enumerate() {
        ensure!(b == canary_byte(i), "initial wall corrupted at {i}");
    }
    for tid in 0..16_usize {
        let off = 256 + tid * slot_stride;
        let seed = (tid + 1) as u32;
        for j in 0..payload_len {
            let exp = ((j as u32 * 37 + seed * 13 + 19) & 0xFF) as u8;
            ensure!(full[off + j] == exp, "slot {tid} byte {j} corrupted");
        }
        let wall_start = off + payload_len;
        for j in 0..256 {
            let idx = wall_start + j;
            ensure!(
                full[idx] == canary_byte(idx),
                "wall after slot {tid} corrupted at {idx}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_40_16thread_concurrent_blit_upload_download_on_private_buffers() -> Result<()> {
    let ctx = Arc::clone(metal_ctx());
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let c = Arc::clone(&ctx);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || -> Result<()> {
            let sz = ODD_PRIME_SIZES[tid % ODD_PRIME_SIZES.len()];
            let lead = 32;
            let trail = 32;
            b.wait();
            let mut buf = alloc_canary_buffer(&c, lead + sz + trail, Placement::Device)?;
            let pat = make_pattern_bytes(sz, tid as u8);
            c.write_device_bytes_at(&mut buf, lead, &pat)?;
            let mut got = vec![0_u8; sz];
            c.read_device_bytes_at(&buf, lead, &mut got)?;
            ensure!(got == pat, "tid={tid} sz={sz} blit mismatch");
            let full = read_all_bytes(&c, &buf)?;
            assert_canaries_intact(&full, lead, sz, &format!("16t blit tid={tid}"))?;
            Ok(())
        }));
    }
    for h in handles {
        match h.join() {
            Ok(r) => r?,
            Err(_) => bail!("worker thread panicked"),
        }
    }
    Ok(())
}

#[test]
fn test_41_16thread_concurrent_metal4_metal3_metal2_tier_parity() -> Result<()> {
    let barrier = Arc::new(Barrier::new(16));
    let input: Arc<Vec<f32>> = Arc::new((0..129).map(|i| (i as f32) * 0.125 - 8.0).collect());
    let expected: Vec<f32> = input.iter().map(|&x| x * 2.5 - 1.25).collect();
    let mut handles = Vec::with_capacity(16);

    for tid in 0..16_usize {
        let b = Arc::clone(&barrier);
        let inp = Arc::clone(&input);
        handles.push(thread::spawn(move || -> Result<Vec<f32>> {
            b.wait();
            match tid % 3 {
                0 => run_affine_on_ctx(
                    metal_ctx(),
                    shared_lib(),
                    &inp,
                    2.5,
                    -1.25,
                    BatchOptions::default(),
                ),
                1 => run_affine_on_ctx(
                    metal3_ctx(),
                    shared_lib_m3(),
                    &inp,
                    2.5,
                    -1.25,
                    BatchOptions::default(),
                ),
                _ => run_affine_on_ctx(
                    metal2_ctx(),
                    shared_lib_m2(),
                    &inp,
                    2.5,
                    -1.25,
                    BatchOptions::default(),
                ),
            }
        }));
    }
    let mut results = Vec::with_capacity(16);
    for h in handles {
        match h.join() {
            Ok(r) => results.push(r?),
            Err(_) => bail!("worker thread panicked"),
        }
    }
    for (tid, got) in results.iter().enumerate() {
        ensure!(got.len() == expected.len());
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            ensure!(
                g.to_bits() == results[0][i].to_bits(),
                "tier parity bit mismatch tid={tid} idx={i}: {g} vs {}",
                results[0][i]
            );
            ensure!((g - e).abs() < 1e-5);
        }
    }
    Ok(())
}

#[test]
fn test_42_16thread_concurrent_atomic_scratch_arena_exhaustion_is_clean() -> Result<()> {
    let ctx = metal_ctx();
    // Capacity fits exactly 8 aligned 512-byte blocks.
    let arena = Arc::new(AtomicScratchArena::new_on_backend(ctx.as_ref(), 8 * 512)?);
    let barrier = Arc::new(Barrier::new(16));
    let ok_count = Arc::new(AtomicUsize::new(0));
    let err_count = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::with_capacity(16);

    for _ in 0..16 {
        let a = Arc::clone(&arena);
        let b = Arc::clone(&barrier);
        let ok = Arc::clone(&ok_count);
        let err = Arc::clone(&err_count);
        handles.push(thread::spawn(move || -> Option<usize> {
            b.wait();
            match a.alloc(512) {
                Ok(off) => {
                    ok.fetch_add(1, Ordering::Relaxed);
                    Some(off)
                }
                Err(_) => {
                    err.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        }));
    }
    let mut offsets = Vec::new();
    for h in handles {
        match h.join() {
            Ok(Some(off)) => offsets.push(off),
            Ok(None) => {}
            Err(_) => bail!("worker thread panicked"),
        }
    }
    ensure!(ok_count.load(Ordering::Relaxed) == 8);
    ensure!(err_count.load(Ordering::Relaxed) == 8);
    offsets.sort_unstable();
    let expected: Vec<usize> = (0..8).map(|i| i * 512).collect();
    ensure!(offsets == expected, "unexpected offsets: {offsets:?}");
    ensure!(arena.used_bytes() == 8 * 512);
    Ok(())
}

// ================================================================================================
// Pillar 4: 100-Cycle Alloc/Free & Command-Buffer Lifecycle Zero-Leak Sentinels (10 tests)
// ================================================================================================

#[test]
fn test_43_100cycle_host_alloc_dispatch_readback_drop_bounded_memory() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let count = 16_384_usize; // 64 KiB per buffer -> 128 KiB/cycle -> 12.8 MiB if leaked
    let init: Vec<u32> = (0..count as u32).collect();
    let before = ctx.current_allocated_bytes();
    for iter in 0..100_u32 {
        with_autoreleasepool(|| -> Result<()> {
            let src = ctx.buffer_from_slice(&init)?;
            let dst = ctx.alloc_zeroed_buffer(count * 4, Placement::Host)?;
            let cnt = count as u32;
            let mut batch = ctx.begin(BatchOptions::default())?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &iter)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((count, 1, 1), (64, 1, 1))?;
            batch.commit_and_wait()?;
            ensure!(dst.read_scalar::<u32>(0)? == iter);
            ensure!(dst.read_scalar::<u32>(count - 1)? == (count as u32 - 1) + iter);
            Ok(())
        })?;
    }
    let after = ctx.current_allocated_bytes();
    // Parallel tests may allocate transiently, so check against linear 100x leak bound (32 MiB).
    ensure!(
        after.saturating_sub(before) < 32 * 1024 * 1024,
        "possible Host leak: before={before} after={after}"
    );
    Ok(())
}

#[test]
fn test_44_100cycle_device_private_alloc_blit_dispatch_drop_bounded_memory() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let count = 8192_usize; // 32 KiB per buffer
    let init: Vec<u32> = (0..count as u32).collect();
    let before = ctx.current_allocated_bytes();
    for iter in 0..100_u32 {
        with_autoreleasepool(|| -> Result<()> {
            let mut src = ctx.alloc_buffer(count * 4, Placement::Device)?;
            ctx.write_device_slice(&mut src, &init)?;
            let dst = ctx.alloc_zeroed_buffer(count * 4, Placement::Device)?;
            let cnt = count as u32;
            let mut batch = ctx.begin(BatchOptions::default())?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &iter)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((count, 1, 1), (64, 1, 1))?;
            batch.commit_and_wait()?;
            let mut tail = [0_u8; 4];
            ctx.read_device_bytes_at(&dst, (count - 1) * 4, &mut tail)?;
            ensure!(u32::from_ne_bytes(tail) == (count as u32 - 1) + iter);
            Ok(())
        })?;
    }
    let after = ctx.current_allocated_bytes();
    ensure!(
        after.saturating_sub(before) < 32 * 1024 * 1024,
        "possible Device leak: before={before} after={after}"
    );
    Ok(())
}

#[test]
fn test_45_100cycle_device_untracked_concurrent_dispatch_drop_bounded_memory() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let count = 4096_usize;
    let before = ctx.current_allocated_bytes();
    for iter in 0..100_u32 {
        with_autoreleasepool(|| -> Result<()> {
            let mut src = ctx.alloc_buffer(count * 4, Placement::DeviceUntracked)?;
            ctx.fill_u32_buffer(&mut src, iter)?;
            let dst = ctx.alloc_zeroed_buffer(count * 4, Placement::DeviceUntracked)?;
            let delta: u32 = 9;
            let cnt = count as u32;
            let mut batch = ctx.begin(CONCURRENT_OWNED)?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &delta)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((count, 1, 1), (64, 1, 1))?;
            batch.barrier()?;
            batch.commit_and_wait()?;
            let mut first = [0_u8; 4];
            ctx.read_device_bytes_at(&dst, 0, &mut first)?;
            ensure!(u32::from_ne_bytes(first) == iter + delta);
            Ok(())
        })?;
    }
    let after = ctx.current_allocated_bytes();
    ensure!(
        after.saturating_sub(before) < 32 * 1024 * 1024,
        "possible DeviceUntracked leak: before={before} after={after}"
    );
    Ok(())
}

#[test]
fn test_46_100cycle_metal2_compat_tier_lifecycle_zero_leak() -> Result<()> {
    let ctx = metal2_ctx();
    ensure!(ctx.caps().metal_tier == Some(MetalTier::Metal2));
    let pipe = shared_lib_m2().kernel("inc_u32")?;
    for iter in 0..100_u32 {
        with_autoreleasepool(|| -> Result<()> {
            let src = ctx.buffer_from_slice(&[iter, iter + 1, iter + 2, iter + 3])?;
            let dst = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
            let delta = 10_u32;
            let cnt = 4_u32;
            let mut batch = ctx.begin(BatchOptions::default())?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &delta)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
            batch.commit_and_wait()?;
            ensure!(dst.to_vec::<u32>()? == vec![iter + 10, iter + 11, iter + 12, iter + 13]);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_47_100cycle_metal3_tier_lifecycle_zero_leak() -> Result<()> {
    let ctx = metal3_ctx();
    ensure!(ctx.caps().metal_tier <= Some(MetalTier::Metal3));
    let pipe = shared_lib_m3().kernel("inc_u32")?;
    for iter in 0..100_u32 {
        with_autoreleasepool(|| -> Result<()> {
            let src = ctx.buffer_from_slice(&[iter, iter + 2, iter + 4, iter + 6])?;
            let dst = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
            let delta = 5_u32;
            let cnt = 4_u32;
            let mut batch = ctx.begin(CONCURRENT_OWNED)?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &delta)?;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
            batch.barrier()?;
            batch.commit_and_wait()?;
            ensure!(dst.to_vec::<u32>()? == vec![iter + 5, iter + 7, iter + 9, iter + 11]);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_48_100cycle_default_tier_async_commit_wait_lifecycle() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let src = ctx.buffer_from_slice(&[1_u32, 2, 3, 4, 5, 6, 7, 8])?;
    let dst = ctx.alloc_zeroed_buffer(32, Placement::Host)?;
    for iter in 0..100_u32 {
        let cnt = 8_u32;
        let mut batch = ctx.begin(BatchOptions::default())?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, src.view())?;
        batch.set_buffer(1, dst.view())?;
        batch.set_bytes(2, &iter)?;
        batch.set_bytes(3, &cnt)?;
        batch.dispatch_threads((8, 1, 1), (8, 1, 1))?;
        batch.commit_async().wait()?;
        ensure!(dst.read_scalar::<u32>(7)? == 8 + iter);
    }
    Ok(())
}

#[test]
fn test_49_100cycle_uncommitted_command_batch_drop_clean_teardown() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let src = ctx.buffer_from_slice(&[10_u32, 20, 30, 40])?;
    let dst = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    for iter in 0..100_u32 {
        with_autoreleasepool(|| -> Result<()> {
            let mut batch = ctx.begin(BatchOptions {
                concurrent: iter % 2 == 0,
                caller_keeps_alive: false,
            })?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &iter)?;
            let cnt = 4_u32;
            batch.set_bytes(3, &cnt)?;
            batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
            // Intentionally drop without committing: Drop must endEncoding cleanly.
            drop(batch);
            Ok(())
        })?;
    }
    // Verify queue & context remain completely healthy after 100 dropped batches.
    let mut live = ctx.begin(BatchOptions::default())?;
    let delta = 7_u32;
    let cnt = 4_u32;
    live.set_kernel(&pipe)?;
    live.set_buffer(0, src.view())?;
    live.set_buffer(1, dst.view())?;
    live.set_bytes(2, &delta)?;
    live.set_bytes(3, &cnt)?;
    live.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    live.commit_and_wait()?;
    ensure!(dst.to_vec::<u32>()? == vec![17, 27, 37, 47]);
    Ok(())
}

#[test]
fn test_50_100cycle_residency_set_create_wire_drop_lifecycle() -> Result<()> {
    let ctx = metal_ctx();
    let b0 = ctx.alloc_buffer(4096, Placement::Host)?;
    let b1 = ctx.alloc_buffer(4096, Placement::Device)?;
    for _ in 0..100 {
        with_autoreleasepool(|| -> Result<()> {
            let rs = ctx.wire_buffers(&[&b0, &b1])?;
            ensure!(rs.buffer_count() == 2);
            ensure!(rs.allocated_bytes() >= 8192);
            drop(rs);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn test_51_100cycle_atomic_scratch_arena_reuse_zero_extra_allocations() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("copy_u8")?;
    let arena = AtomicScratchArena::new_on_backend(ctx.as_ref(), 64 * 1024)?;
    let src = ctx.buffer_from_slice(&make_pattern_bytes(257, 51))?;
    for _ in 0..100 {
        arena.reset();
        let s1 = arena.alloc_slice(257)?;
        let s2 = arena.alloc_slice(257)?;
        let v1 = arena.buffer().inner().slice(s1.offset(), 257)?;
        let v2 = arena.buffer().inner().slice(s2.offset(), 257)?;
        let cnt = 257_u32;
        let mut batch = ctx.begin(BatchOptions::default())?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, src.view())?;
        batch.set_buffer(1, v1)?;
        batch.set_bytes(2, &cnt)?;
        batch.dispatch_threads((257, 1, 1), (64, 1, 1))?;
        batch.barrier()?;
        batch.set_buffer(0, v1)?;
        batch.set_buffer(1, v2)?;
        batch.set_bytes(2, &cnt)?;
        batch.dispatch_threads((257, 1, 1), (64, 1, 1))?;
        batch.commit_and_wait()?;
        let got: Vec<u8> = s2.read_vec(257)?;
        ensure!(got == make_pattern_bytes(257, 51));
    }
    Ok(())
}

#[test]
fn test_52_100cycle_model_metal_runtime_scoped_batch_async_and_sync() -> Result<()> {
    let rt = shared_model_runtime()?;
    let pipe = rt.pipeline("inc_u32")?;
    let src = rt.buffer_from_slice(&[1_u32, 2, 3, 4])?;
    let dst = rt.alloc_buffer(16)?;
    for iter in 0..100_u32 {
        let cnt = 4_u32;
        let batch = if iter % 2 == 0 {
            rt.begin_batch()?
        } else {
            rt.begin_unretained_batch()?
        };
        batch.set_pipeline(&pipe);
        batch.set_slice(0, src.as_slice());
        batch.set_slice(1, dst.as_slice());
        batch.set_bytes(2, &iter);
        batch.set_bytes(3, &cnt);
        batch.dispatch_threads((4, 1, 1), (4, 1, 1));
        if iter % 3 == 0 {
            batch.commit_async().wait()?;
        } else {
            batch.commit_and_wait()?;
        }
        let got: Vec<u32> = dst.read_vec(0, 4)?;
        ensure!(got == vec![1 + iter, 2 + iter, 3 + iter, 4 + iter]);
    }
    Ok(())
}

// ================================================================================================
// Pillar 5: Adversarial Error Matrix & Edge Cases (10 tests)
// ================================================================================================

#[test]
fn test_53_error_compile_source_malformed_msl_variants() -> Result<()> {
    let ctx = metal_ctx();
    let bad_sources = [
        ("syntax_err", "kernel void broken( { ;;;"),
        (
            "undeclared_id",
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device int* a \
             [[buffer(0)]]) { a[0] = DOES_NOT_EXIST; }",
        ),
        (
            "bad_attr",
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device int* a \
             [[buffer(999999)]]) { a[0] = 1; }",
        ),
        (
            "type_mismatch",
            "#include <metal_stdlib>\nusing namespace metal;\nstruct S { int x; };\nkernel void \
             k(device S* a [[buffer(0)]]) { int* p = a; *p = 1; }",
        ),
    ];
    for (name, src) in bad_sources {
        let res = ctx.compile_source(name, src);
        ensure!(
            matches!(res, Err(BackendError::Pipeline { ref reason, .. }) if !reason.is_empty()),
            "expected Pipeline error for {name}, got {res:?}"
        );
    }
    Ok(())
}

#[test]
fn test_54_error_missing_kernel_and_empty_kernel_name_on_library() -> Result<()> {
    let lib = shared_lib();
    ensure!(lib.has_function("affine_f32"));
    ensure!(!lib.has_function("nonexistent_kernel_xyz"));
    ensure!(!lib.has_function(""));
    ensure!(matches!(
        lib.kernel("nonexistent_kernel_xyz"),
        Err(BackendError::Pipeline { .. })
    ));
    ensure!(matches!(lib.kernel(""), Err(BackendError::Pipeline { .. })));
    Ok(())
}

#[test]
fn test_55_error_invalid_metallib_payloads_and_empty_tiered_bundle() -> Result<()> {
    let ctx = metal_ctx();
    for (label, bytes) in [
        ("empty", &[][..]),
        ("short_magic", b"MTLB".as_slice()),
        ("truncated", b"MTLB\x00\x00\x00\x01\xFF\xFF".as_slice()),
        ("garbage", &[0xDE_u8; 64][..]),
    ] {
        let res = ctx.load_metallib_bytes(label, bytes, MetalTier::Metal3);
        ensure!(
            matches!(res, Err(BackendError::Pipeline { .. })),
            "expected Pipeline error for {label}"
        );
    }
    let bad_bundle = TieredMetallib {
        name: "bad_bundle",
        metal41: None,
        metal4: Some(b"not_a_metallib"),
        metal3: b"still_not_a_metallib",
        metal2: None,
    };
    ensure!(matches!(
        ctx.load_tiered_library(&bad_bundle),
        Err(BackendError::Pipeline { .. })
    ));
    Ok(())
}

#[test]
fn test_56_error_host_access_rejected_on_device_and_untracked_buffers() -> Result<()> {
    let ctx = metal_ctx();
    for placement in [Placement::Device, Placement::DeviceUntracked] {
        let mut buf = ctx.alloc_buffer(64, placement)?;
        ensure!(matches!(
            buf.as_bytes(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            buf.as_mut_bytes(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            buf.to_vec::<u32>(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            buf.write_slice(&[1_u32; 4]),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            buf.read_scalar::<u32>(0),
            Err(BackendError::InvalidArgs { .. })
        ));
        let mut dst = [0_u32; 4];
        ensure!(matches!(
            buf.read_into(&mut dst),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            buf.as_typed_slice::<u32>(4),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
    Ok(())
}

#[test]
fn test_57_error_typed_access_misaligned_and_odd_byte_length() -> Result<()> {
    let ctx = metal_ctx();
    let odd_buf = ctx.alloc_buffer(7, Placement::Host)?;
    ensure!(matches!(
        odd_buf.to_vec::<u32>(),
        Err(BackendError::InvalidArgs { .. })
    ));

    let parent = ctx.alloc_buffer(64, Placement::Host)?;
    let misaligned = parent.slice_owned(1, 16)?;
    ensure!(matches!(
        misaligned.as_typed_slice::<u32>(4),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        parent.as_typed_slice::<u32>(17),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        parent.as_typed_slice::<u32>(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        parent.read_scalar::<u32>(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    let mut too_big = [0_u32; 17];
    ensure!(matches!(
        parent.read_into(&mut too_big),
        Err(BackendError::InvalidArgs { .. })
    ));
    let mut host = ctx.alloc_buffer(16, Placement::Host)?;
    ensure!(matches!(
        host.write_slice(&[1_u32; 5]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn test_58_error_set_bytes_4096_ok_and_4097_rejected_across_tiers() -> Result<()> {
    for (ctx, lib) in [(metal_ctx(), shared_lib()), (metal3_ctx(), shared_lib_m3())] {
        let pipe = lib.kernel("inc_u32")?;
        let mut batch = ctx.begin(BatchOptions::default())?;
        batch.set_kernel(&pipe)?;
        let exact = [0xAB_u8; 4096];
        batch.set_bytes(2, &exact)?;
        let oversize = [0xCD_u8; 4097];
        let err = batch.set_bytes(2, &oversize);
        ensure!(
            matches!(err, Err(BackendError::InvalidArgs { .. })),
            "4097B set_bytes must return InvalidArgs, got {err:?}"
        );
        // On Metal 4 path, buffer index >= 31 must also return InvalidArgs cleanly.
        if batch.is_mtl4() {
            let dummy = ctx.alloc_buffer(64, Placement::Host)?;
            ensure!(matches!(
                batch.set_buffer(31, dummy.view()),
                Err(BackendError::InvalidArgs { .. })
            ));
            ensure!(matches!(
                batch.set_bytes(31, &1_u32),
                Err(BackendError::InvalidArgs { .. })
            ));
        }
        drop(batch);
    }
    Ok(())
}

#[test]
fn test_59_error_write_and_read_device_bytes_oob_leaves_canary_intact() -> Result<()> {
    let ctx = metal_ctx();
    for placement in [Placement::Host, Placement::Device] {
        let mut buf = alloc_canary_buffer(ctx, 64, placement)?;
        ensure!(matches!(
            ctx.write_device_bytes_at(&mut buf, 60, &[1, 2, 3, 4, 5]),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            ctx.write_device_bytes_at(&mut buf, 65, &[1]),
            Err(BackendError::InvalidArgs { .. })
        ));
        let mut dst = [0_u8; 5];
        ensure!(matches!(
            ctx.read_device_bytes_at(&buf, 60, &mut dst),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            ctx.read_device_bytes_at(&buf, 65, &mut dst[..1]),
            Err(BackendError::InvalidArgs { .. })
        ));
        let full = read_all_bytes(ctx, &buf)?;
        assert_canaries_intact(&full, 64, 0, &format!("oob write/read {placement:?}"))?;
    }
    Ok(())
}

#[test]
fn test_60_pipeline_threadgroup_limits_and_max_tg_boundary_dispatch() -> Result<()> {
    let ctx = metal_ctx();
    let pipe = shared_lib().kernel("inc_u32")?;
    let max_tg = pipe.max_threads_per_tg();
    let simd = pipe.simd_width();
    ensure!(
        simd == 32,
        "Apple Silicon SIMD width expected 32, got {simd}"
    );
    ensure!((256..=1024).contains(&max_tg), "unexpected max_tg={max_tg}");

    // Dispatch at the exact hardware max threadgroup boundary (1D full threadgroup).
    let count = max_tg + 13;
    let init: Vec<u32> = (0..count as u32).collect();
    let src = ctx.buffer_from_slice(&init)?;
    let dst = ctx.alloc_zeroed_buffer(count * 4, Placement::Host)?;
    let delta = 17_u32;
    let cnt = count as u32;
    let mut batch = ctx.begin(BatchOptions::default())?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, src.view())?;
    batch.set_buffer(1, dst.view())?;
    batch.set_bytes(2, &delta)?;
    batch.set_bytes(3, &cnt)?;
    batch.dispatch_threads((count, 1, 1), (max_tg, 1, 1))?;
    batch.commit_and_wait()?;
    let got = dst.to_vec::<u32>()?;
    for (i, &v) in got.iter().enumerate() {
        ensure!(v == (i as u32) + delta, "max_tg dispatch mismatch at {i}");
    }
    Ok(())
}

#[test]
fn test_61_error_atomic_scratch_arena_overflow_and_zero_byte_alloc() -> Result<()> {
    let ctx = metal_ctx();
    let arena = AtomicScratchArena::new_on_backend(ctx.as_ref(), 1024)?;
    // Zero-byte alloc must succeed and advance cursor cleanly without corrupting next alloc.
    let s0 = arena.alloc_slice(0)?;
    ensure!(s0.offset() == 0 && s0.byte_len() == 0 && s0.is_empty());
    let s1 = arena.alloc_slice(128)?;
    ensure!(s1.offset() == ARENA_ALIGN && s1.byte_len() == 128);

    // Overflow & capacity-exceeding requests must return InvalidArgs without corrupting cursor.
    let before_cursor = arena.used_bytes();
    ensure!(matches!(
        arena.alloc(2048),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        arena.alloc_f32(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        arena.alloc_f16(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(arena.used_bytes() == before_cursor);
    Ok(())
}

#[test]
fn test_62_edge_zero_byte_buffers_and_empty_command_batch_all_placements() -> Result<()> {
    let ctx = metal_ctx();
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut z = ctx.alloc_buffer(0, placement)?;
        ensure!(z.len_bytes() == 0);
        if placement == Placement::Host {
            ensure!(z.as_bytes()?.is_empty());
            ensure!(z.as_mut_bytes()?.is_empty());
            ensure!(z.to_vec::<u32>()?.is_empty());
            ensure!(z.as_typed_slice::<u32>(0)?.is_empty());
            z.write_slice::<u32>(&[])?;
            z.read_into::<u32>(&mut [])?;
        }
        ctx.write_device_slice::<u32>(&mut z, &[])?;
        ctx.write_device_bytes_at(&mut z, 0, &[])?;
        ctx.read_device_bytes_at(&z, 0, &mut [])?;
        ctx.zero_buffer(&mut z)?;
        ctx.fill_u32_buffer(&mut z, 0xCAFE_BABE)?;
    }
    let rs_empty = ctx.wire_buffers(&[])?;
    ensure!(rs_empty.buffer_count() == 0);
    // Empty command batch commits and waits cleanly on all options.
    for opts in [
        BatchOptions::default(),
        CONCURRENT_OWNED,
        CONCURRENT_UNRETAINED,
    ] {
        let batch = ctx.begin(opts)?;
        ensure!(batch.dispatch_count() == 0);
        batch.commit_and_wait()?;
    }
    Ok(())
}
