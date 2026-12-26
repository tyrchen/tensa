//! Domain D11 E2E tests for `tensa-metal` (`clade:VP-50`).
//!
//! Covers Apple Silicon `GpuProfile` classification/downgrade, buffer placements (`Host`,
//! `Device`, `DeviceUntracked`), zero-length and unaligned sub-slice boundaries, neighbor-byte
//! isolation on both shared and private buffers, `zero_buffer` & `fill_u32_buffer` (uniform,
//! non-uniform, trailing non-multiple-of-4 bytes), partial `write_device_bytes_at` /
//! `read_device_bytes_at`, `CommandBatch` serial/concurrent & `caller_keeps_alive`, Metal 4 vs
//! Metal 3 vs Metal 2 parity, `use_buffer_rw` indirect GPU addresses, `ResidencySet`,
//! `compile_source` error diagnostics, `TieredMetallib` fallback, `PersistentArchive` cold/warm/
//! corrupt/concurrent lifecycle, `ModelMetalRuntime`, `ScratchArena`, `set_file_nocache`, and
//! memory reclamation.
#![forbid(unsafe_code)]
#![cfg(target_os = "macos")]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, ensure};
use tensa_core::{
    ARENA_ALIGN, Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceKind,
    DeviceView, KernelEncoder, KernelLibrary, MetalTier, PendingWork, Placement, ResidencySet,
    ScratchArena, TieredMetallib,
};
use tensa_metal::{
    AtomicScratchArena, GpuProfile, MetalContext, ModelMetalRuntime, set_file_nocache,
    with_autoreleasepool,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const SCALE_ADD_MSL: &str = r#"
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

kernel void add_const_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant uint& k [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    dst[gid] = src[gid] + k;
}
"#;

/// AOT-compiles [`SCALE_ADD_MSL`] once per test binary using macOS `xcrun metal` + `metallib`.
fn compiled_test_metallib() -> Result<&'static [u8]> {
    static BYTES: OnceLock<std::result::Result<Vec<u8>, String>> = OnceLock::new();
    let res = BYTES.get_or_init(|| {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tensa_mtl_e2e_aot_{}_{}", std::process::id(), id));
        if let Err(e) = fs::create_dir_all(&dir) {
            return Err(format!("create_dir_all failed: {e}"));
        }
        let src_path = dir.join("test_kernels.metal");
        let air_path = dir.join("test_kernels.air");
        let lib_path = dir.join("test_kernels.metallib");

        let compile = (|| -> std::result::Result<Vec<u8>, String> {
            fs::write(&src_path, SCALE_ADD_MSL).map_err(|e| e.to_string())?;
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
        compile
    });
    match res {
        Ok(v) => Ok(v.as_slice()),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

fn metal_archive_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("TENSA_METAL_ARCHIVE_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() && !trimmed.contains('\0') {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("tensa").join("metal-archives"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join("Library")
                    .join("Caches")
                    .join("tensa")
                    .join("metal-archives"),
            );
        }
    }
    None
}

fn find_archives_with_prefix(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(prefix) && n.ends_with(".metallib.archive"))
        })
        .collect()
}

struct ArchiveCleanupGuard {
    dir: PathBuf,
    prefix: String,
}

impl Drop for ArchiveCleanupGuard {
    fn drop(&mut self) {
        for p in find_archives_with_prefix(&self.dir, &self.prefix) {
            let _ = fs::remove_file(p);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AffineParams {
    scale: f32,
    bias: f32,
    count: u32,
}

// ------------------------------------------------------------------------------------------------
// 1-3: GpuProfile classification, downgrade, and MetalContext tier constructors
// ------------------------------------------------------------------------------------------------

#[test]
fn test_gpu_profile_tier_classification_matrix_m1_to_m6() -> Result<()> {
    let cases = [
        (
            "Apple M1",
            false,
            false,
            MetalTier::Metal2,
            false,
            false,
            false,
            false,
            false,
        ),
        (
            "Apple M1 Max",
            false,
            false,
            MetalTier::Metal2,
            false,
            false,
            true,
            false,
            true,
        ),
        (
            "Apple M1 Ultra",
            false,
            false,
            MetalTier::Metal2,
            false,
            false,
            true,
            true,
            false,
        ),
        (
            "Apple M2 Pro",
            true,
            false,
            MetalTier::Metal3,
            false,
            true,
            false,
            false,
            false,
        ),
        (
            "Apple M3 Max",
            true,
            false,
            MetalTier::Metal3,
            false,
            true,
            true,
            false,
            true,
        ),
        (
            "Apple M4 Ultra",
            true,
            false,
            MetalTier::Metal3,
            false,
            true,
            true,
            true,
            false,
        ),
        (
            "Apple M5",
            true,
            true,
            MetalTier::Metal4,
            true,
            true,
            false,
            false,
            false,
        ),
        (
            "apple m5 max",
            true,
            false,
            MetalTier::Metal4,
            true,
            true,
            true,
            false,
            true,
        ),
        (
            "Apple M6 Ultra",
            false,
            false,
            MetalTier::Metal4,
            true,
            true,
            true,
            true,
            false,
        ),
    ];

    for (name, a8, a10, tier, nax, bf16, wide, ultra, max) in cases {
        let p = GpuProfile::from_device_caps(name, a8, a10);
        ensure!(p.tier == tier, "{name}: tier {:?} != {tier:?}", p.tier);
        ensure!(p.has_nax == nax, "{name}: has_nax");
        ensure!(p.has_native_bf16 == bf16, "{name}: has_native_bf16");
        ensure!(p.is_wide_gpu == wide, "{name}: is_wide_gpu");
        ensure!(p.is_ultra == ultra, "{name}: is_ultra");
        ensure!(p.is_max == max, "{name}: is_max");
    }
    Ok(())
}

#[test]
fn test_gpu_profile_downgrade_chains_preserve_die_width_flags() -> Result<()> {
    let m5_ultra = GpuProfile::from_device_caps("Apple M5 Ultra", true, true);
    let m3 = m5_ultra.downgraded_to_metal3();
    ensure!(m3.tier == MetalTier::Metal3);
    ensure!(!m3.has_nax);
    ensure!(m3.has_native_bf16);
    ensure!(m3.is_wide_gpu && m3.is_ultra && !m3.is_max);

    let m2 = m3.downgraded_to_metal2();
    ensure!(m2.tier == MetalTier::Metal2);
    ensure!(!m2.has_nax);
    ensure!(!m2.has_native_bf16);
    ensure!(m2.is_wide_gpu && m2.is_ultra && !m2.is_max);

    let m4_max = GpuProfile::from_device_caps("Apple M4 Max", true, false);
    let m4_as_m2 = m4_max.downgraded_to_metal2();
    ensure!(m4_as_m2.tier == MetalTier::Metal2);
    ensure!(m4_as_m2.is_wide_gpu && m4_as_m2.is_max && !m4_as_m2.is_ultra);
    Ok(())
}

#[test]
fn test_metal_context_tier_constructors_and_caps_invariants() -> Result<()> {
    let ctx_default = MetalContext::open()?;
    ensure!(MetalContext::NAME == "Metal");
    ensure!(!ctx_default.device_name().is_empty());
    ensure!(ctx_default.recommended_max_working_set_bytes() > 0);
    let caps = ctx_default.caps();
    ensure!(caps.kind == DeviceKind::Metal);
    ensure!(caps.metal_tier == Some(ctx_default.gpu_profile().tier));
    ensure!(caps.compute_capability.is_none());

    let ctx4 = MetalContext::new_metal4()?;
    ensure!(ctx4.gpu_profile().tier <= MetalTier::Metal4);

    let ctx3 = MetalContext::new_metal3()?;
    ensure!(ctx3.gpu_profile().tier <= MetalTier::Metal3);
    ensure!(!ctx3.gpu_profile().has_nax);
    ensure!(!ctx3.has_mtl4_runtime());

    let ctx2 = MetalContext::new_metal2()?;
    ensure!(ctx2.gpu_profile().tier == MetalTier::Metal2);
    ensure!(!ctx2.gpu_profile().has_nax);
    ensure!(!ctx2.gpu_profile().has_native_bf16);
    ensure!(!ctx2.has_mtl4_runtime());
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 4-13: Placements, zero-length, sub-slices, isolation, zero/fill/transfer, private GPU interop
// ------------------------------------------------------------------------------------------------

#[test]
fn test_buffer_placements_host_device_untracked_access_contracts() -> Result<()> {
    let ctx = MetalContext::new()?;

    let mut host = ctx.alloc_zeroed_buffer(64, Placement::Host)?;
    ensure!(host.placement() == Placement::Host);
    ensure!(host.view().as_host_bytes().is_some());
    ensure!(host.view().gpu_address().is_some_and(|a| a != 0));
    host.write_slice(&[7_u32, 8, 9, 10])?;
    ensure!(host.as_typed_slice::<u32>(4)? == &[7, 8, 9, 10]);
    ensure!(host.read_scalar::<u32>(3)? == 10);

    for placement in [Placement::Device, Placement::DeviceUntracked] {
        let mut priv_buf = ctx.alloc_zeroed_buffer(64, placement)?;
        ensure!(priv_buf.placement() == placement);
        ensure!(priv_buf.view().as_host_bytes().is_none());
        ensure!(priv_buf.view().gpu_address().is_some_and(|a| a != 0));
        ensure!(matches!(
            priv_buf.as_bytes(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            priv_buf.as_mut_bytes(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            priv_buf.to_vec::<u32>(),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            priv_buf.write_slice(&[1_u32]),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            priv_buf.read_scalar::<u32>(0),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            priv_buf.as_typed_slice::<u32>(1),
            Err(BackendError::InvalidArgs { .. })
        ));
        let mut out = [0_u32; 1];
        ensure!(matches!(
            priv_buf.read_into(&mut out),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
    Ok(())
}

#[test]
fn test_zero_length_buffers_across_all_placements() -> Result<()> {
    let ctx = MetalContext::new()?;

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut b = ctx.alloc_buffer(0, placement)?;
        ensure!(b.len_bytes() == 0 && b.is_empty());
        ensure!(b.view().is_empty());
        ensure!(b.slice(0, 0)?.is_empty());
        ensure!(b.slice_owned(0, 0)?.is_empty());
        ensure!(matches!(
            b.slice(0, 1),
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
    ensure!(empty_host.view().as_host_bytes() == Some(&[][..]));
    Ok(())
}

#[test]
fn test_slice_owned_base_offset_chaining_and_neighbor_byte_isolation_host() -> Result<()> {
    let ctx = MetalContext::new()?;
    let initial: Vec<u8> = (0_u8..64).map(|i| 0xC0_u8.wrapping_add(i)).collect();
    let parent = ctx.buffer_from_slice(&initial)?;

    let mid = parent.slice_owned(8, 40)?;
    ensure!(mid.base_offset() == 8);
    let mut leaf = mid.slice_owned(4, 16)?;
    ensure!(leaf.base_offset() == 12);

    leaf.write_slice(&[0x1234_5678_u32, 0x9ABC_DEF0_u32])?;
    let bytes = parent.as_bytes()?;
    ensure!(&bytes[..12] == &initial[..12]);
    ensure!(&bytes[12..16] == &0x1234_5678_u32.to_ne_bytes());
    ensure!(&bytes[16..20] == &0x9ABC_DEF0_u32.to_ne_bytes());
    ensure!(&bytes[20..64] == &initial[20..64]);

    ctx.fill_u32_buffer(&mut leaf, 0xFACE_B00C)?;
    let bytes = parent.as_bytes()?;
    ensure!(&bytes[..12] == &initial[..12]);
    for &chunk in bytes[12..28].as_chunks::<4>().0 {
        ensure!(chunk == 0xFACE_B00C_u32.to_ne_bytes());
    }
    ensure!(&bytes[28..64] == &initial[28..64]);

    ctx.zero_buffer(&mut leaf)?;
    let bytes = parent.as_bytes()?;
    ensure!(&bytes[..12] == &initial[..12]);
    ensure!(bytes[12..28].iter().all(|&b| b == 0));
    ensure!(&bytes[28..64] == &initial[28..64]);
    Ok(())
}

#[test]
fn test_slice_owned_neighbor_byte_isolation_on_device_private_buffer() -> Result<()> {
    let ctx = MetalContext::new()?;
    let sentinel: Vec<u8> = (0_u8..64).map(|i| 0x77_u8 ^ i).collect();
    let mut parent = ctx.alloc_buffer(64, Placement::Device)?;
    ctx.write_device_bytes_at(&mut parent, 0, &sentinel)?;

    // Interior owned slice at offset 12, len 16 (leaves 0..12 and 28..64 untouched)
    let mut leaf = parent.slice_owned(12, 16)?;
    ensure!(leaf.base_offset() == 12);

    // 1. Uniform pattern (hardware blit fillBuffer fast path)
    ctx.fill_u32_buffer(&mut leaf, 0x5555_5555)?;
    let mut got = vec![0_u8; 64];
    ctx.read_device_bytes_at(&parent, 0, &mut got)?;
    ensure!(got[..12] == sentinel[..12], "uniform fill clobbered prefix");
    ensure!(got[12..28].iter().all(|&b| b == 0x55));
    ensure!(got[28..] == sentinel[28..], "uniform fill clobbered suffix");

    // 2. Non-uniform pattern (staging blit copy path)
    ctx.fill_u32_buffer(&mut leaf, 0xDEAD_BEEF)?;
    ctx.read_device_bytes_at(&parent, 0, &mut got)?;
    ensure!(
        got[..12] == sentinel[..12],
        "non-uniform fill clobbered prefix"
    );
    for &chunk in got[12..28].as_chunks::<4>().0 {
        ensure!(chunk == 0xDEAD_BEEF_u32.to_ne_bytes());
    }
    ensure!(
        got[28..] == sentinel[28..],
        "non-uniform fill clobbered suffix"
    );

    // 3. zero_buffer on private interior slice
    ctx.zero_buffer(&mut leaf)?;
    ctx.read_device_bytes_at(&parent, 0, &mut got)?;
    ensure!(got[..12] == sentinel[..12], "zero_buffer clobbered prefix");
    ensure!(got[12..28].iter().all(|&b| b == 0));
    ensure!(got[28..] == sentinel[28..], "zero_buffer clobbered suffix");
    Ok(())
}

#[test]
fn test_unaligned_slice_typed_access_and_overflow_rejections() -> Result<()> {
    let ctx = MetalContext::new()?;
    let data: Vec<u8> = (0_u8..48).collect();
    let buf = ctx.buffer_from_slice(&data)?;
    let other = ctx.buffer_from_slice(&data)?;

    // Unaligned offset 1 rejects u32 zero-copy typed slice, allows u8 and to_vec::<u32>
    let unaligned = buf.slice_owned(1, 16)?;
    ensure!(matches!(
        unaligned.as_typed_slice::<u32>(4),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(unaligned.as_typed_slice::<u8>(16)? == &data[1..17]);
    ensure!(unaligned.to_vec::<u32>()?[0] == u32::from_ne_bytes([1, 2, 3, 4]));

    // Non-multiple length & index overflow rejections
    let odd = buf.slice_owned(0, 7)?;
    ensure!(matches!(
        odd.to_vec::<u32>(),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        odd.read_scalar::<u64>(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    ensure!(matches!(
        odd.as_typed_slice::<u64>(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));

    // View equality semantics
    let v1 = buf.slice(8, 16)?;
    let v2 = buf.view().subslice(4, 24)?.subslice(4, 16)?;
    ensure!(v1 == v2);
    ensure!(v1 != other.slice(8, 16)?);
    ensure!(v1.offset() == 8);
    Ok(())
}

#[test]
fn test_zero_buffer_on_host_device_and_untracked_buffers() -> Result<()> {
    let ctx = MetalContext::new()?;
    let dirty = vec![0x9B_u8; 131];

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut buf = ctx.alloc_buffer(dirty.len(), placement)?;
        ctx.write_device_bytes_at(&mut buf, 0, &dirty)?;
        ctx.zero_buffer(&mut buf)?;

        let mut got = vec![0xFF_u8; dirty.len()];
        ctx.read_device_bytes_at(&buf, 0, &mut got)?;
        ensure!(
            got.iter().all(|&b| b == 0),
            "{placement:?}: zero_buffer left non-zero bytes"
        );
    }
    Ok(())
}

#[test]
fn test_fill_u32_buffer_uniform_and_nonuniform_patterns_host_and_device() -> Result<()> {
    let ctx = MetalContext::new()?;
    let patterns = [
        0x0000_0000_u32,
        0x0101_0101,
        0xFFFF_FFFF,
        0xDEAD_BEEF,
        0x1234_5678,
    ];

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut buf = ctx.alloc_buffer(64, placement)?;
        for &pat in &patterns {
            ctx.fill_u32_buffer(&mut buf, pat)?;
            let mut got = vec![0_u8; 64];
            ctx.read_device_bytes_at(&buf, 0, &mut got)?;
            for &chunk in got.as_chunks::<4>().0 {
                ensure!(
                    chunk == pat.to_ne_bytes(),
                    "{placement:?} pat=0x{pat:08x}: got {chunk:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_fill_u32_buffer_preserves_non_multiple_of_4_trailing_bytes() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lengths = [1_usize, 2, 3, 5, 7, 11, 15];
    let patterns = [0x3333_3333_u32, 0xCAFE_BABE];

    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        for &len in &lengths {
            for &pat in &patterns {
                let mut buf = ctx.alloc_buffer(len, placement)?;
                let sentinel = vec![0xA5_u8; len];
                ctx.write_device_bytes_at(&mut buf, 0, &sentinel)?;
                ctx.fill_u32_buffer(&mut buf, pat)?;

                let mut got = vec![0_u8; len];
                ctx.read_device_bytes_at(&buf, 0, &mut got)?;
                let full_bytes = (len / 4) * 4;
                for &chunk in got[..full_bytes].as_chunks::<4>().0 {
                    ensure!(chunk == pat.to_ne_bytes());
                }
                ensure!(
                    got[full_bytes..].iter().all(|&b| b == 0xA5),
                    "{placement:?} len={len} pat=0x{pat:08x}: trailing bytes modified: {:?}",
                    &got[full_bytes..]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_write_and_read_device_bytes_at_odd_offsets_and_bounds_rejection() -> Result<()> {
    let ctx = MetalContext::new()?;
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let mut buf = ctx.alloc_zeroed_buffer(300, placement)?;
        let p1 = [0xAA_u8, 0xBB, 0xCC];
        let p2 = [0x10_u8, 0x20, 0x30, 0x40, 0x50];
        ctx.write_device_bytes_at(&mut buf, 1, &p1)?;
        ctx.write_device_bytes_at(&mut buf, 255, &p2)?;

        let mut r1 = [0_u8; 3];
        let mut r2 = [0_u8; 5];
        ctx.read_device_bytes_at(&buf, 1, &mut r1)?;
        ctx.read_device_bytes_at(&buf, 255, &mut r2)?;
        ensure!(r1 == p1 && r2 == p2);

        // Overflow and OOB must fail without altering bytes
        ensure!(matches!(
            ctx.write_device_bytes_at(&mut buf, 298, &[1, 2, 3]),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            ctx.write_device_bytes_at(&mut buf, usize::MAX, &[1]),
            Err(BackendError::InvalidArgs { .. })
        ));
        let mut oob = [0_u8; 4];
        ensure!(matches!(
            ctx.read_device_bytes_at(&buf, 298, &mut oob),
            Err(BackendError::InvalidArgs { .. })
        ));
        ensure!(matches!(
            ctx.read_device_bytes_at(&buf, usize::MAX, &mut oob),
            Err(BackendError::InvalidArgs { .. })
        ));

        let mut full = vec![0xEE_u8; 300];
        ctx.read_device_bytes_at(&buf, 0, &mut full)?;
        ensure!(full[0] == 0);
        ensure!(&full[1..4] == &p1);
        ensure!(full[4..255].iter().all(|&b| b == 0));
        ensure!(&full[255..260] == &p2);
        ensure!(full[260..].iter().all(|&b| b == 0));
    }
    Ok(())
}

#[test]
fn test_device_bytes_gpu_kernel_interop_on_private_buffers() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lib = ctx.compile_source("priv_interop", SCALE_ADD_MSL)?;
    let pipe = lib.kernel("affine_f32")?;

    let input: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let in_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut src_priv = ctx.alloc_buffer(in_bytes.len(), Placement::Device)?;
    let dst_priv = ctx.alloc_zeroed_buffer(in_bytes.len(), Placement::Device)?;
    ctx.write_device_bytes_at(&mut src_priv, 0, &in_bytes)?;

    let params = AffineParams {
        scale: 2.5,
        bias: -1.25,
        count: 64,
    };
    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, src_priv.view())?;
    batch.set_buffer(1, dst_priv.view())?;
    batch.set_bytes(2, &params)?;
    batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
    batch.commit_and_wait()?;

    let mut out_bytes = vec![0_u8; in_bytes.len()];
    ctx.read_device_bytes_at(&dst_priv, 0, &mut out_bytes)?;
    let out: Vec<f32> = out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect();
    for (i, (&x, &y)) in input.iter().zip(&out).enumerate() {
        let exp = x * 2.5 - 1.25;
        ensure!((y - exp).abs() < 1e-5, "idx {i}: got {y} vs {exp}");
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 14-19: CommandBatch options, concurrency, Metal4/3/2 parity, async overlap, limits, indirect ptr
// ------------------------------------------------------------------------------------------------

#[test]
fn test_command_batch_serial_vs_concurrent_and_caller_keeps_alive_options() -> Result<()> {
    let ctx = MetalContext::new_metal3()?;
    let lib = ctx.compile_source("batch_opts", SCALE_ADD_MSL)?;
    let pipe = lib.kernel("affine_f32")?;

    let input: Vec<f32> = (0..128).map(|i| i as f32 * 0.5).collect();
    for concurrent in [false, true] {
        for caller_keeps_alive in [false, true] {
            let src = ctx.buffer_from_slice(&input)?;
            let mid = ctx.alloc_zeroed_buffer(input.len() * 4, Placement::Host)?;
            let dst = ctx.alloc_zeroed_buffer(input.len() * 4, Placement::Host)?;

            let mut batch = ctx.begin(BatchOptions {
                concurrent,
                caller_keeps_alive,
            })?;
            ensure!(batch.is_concurrent() == concurrent);
            ensure!(!batch.is_mtl4());

            // Stage 1: mid = src * 2 + 1
            let p1 = AffineParams {
                scale: 2.0,
                bias: 1.0,
                count: 128,
            };
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, src.view())?;
            batch.set_buffer(1, mid.view())?;
            batch.set_bytes(2, &p1)?;
            batch.dispatch_threads((128, 1, 1), (32, 1, 1))?;
            batch.barrier()?;

            // Stage 2: dst = mid * 3 - 4
            let p2 = AffineParams {
                scale: 3.0,
                bias: -4.0,
                count: 128,
            };
            batch.set_buffer(0, mid.view())?;
            batch.set_buffer(1, dst.view())?;
            batch.set_bytes(2, &p2)?;
            batch.dispatch_threads((128, 1, 1), (32, 1, 1))?;
            ensure!(batch.dispatch_count() == 2);
            batch.commit_and_wait()?;

            let got: Vec<f32> = dst.to_vec()?;
            for (i, (&x, &y)) in input.iter().zip(&got).enumerate() {
                let exp = (x * 2.0 + 1.0) * 3.0 - 4.0;
                ensure!(
                    (y - exp).abs() < 1e-5,
                    "concurrent={concurrent} keep={caller_keeps_alive} idx={i}: {y} vs {exp}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_command_batch_concurrent_disjoint_slices_on_device_untracked() -> Result<()> {
    let ctx = MetalContext::new()?;
    let msl = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void fill_lane(device uint* dst [[buffer(0)]], constant uint& val [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            dst[gid] = val + gid;
        }
        kernel void sum_four(device const uint* base [[buffer(0)]], device uint* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            out[gid] = base[gid] + base[64 + gid] + base[128 + gid] + base[192 + gid];
        }
    "#;
    let lib = ctx.compile_source("untracked_disjoint", msl)?;
    let k_fill = lib.kernel("fill_lane")?;
    let k_sum = lib.kernel("sum_four")?;

    // Single DeviceUntracked buffer holding 4 disjoint 256-byte slices (64 u32 each)
    let arena_buf = ctx.alloc_zeroed_buffer(256 * 4, Placement::DeviceUntracked)?;
    let out = ctx.alloc_zeroed_buffer(64 * 4, Placement::Host)?;

    let mut batch = ctx.begin_concurrent_batch(true)?;
    batch.set_kernel(&k_fill)?;
    for lane in 0_usize..4 {
        let val = (lane as u32 + 1) * 100;
        batch.set_buffer(0, arena_buf.slice(lane * 256, 256)?)?;
        batch.set_bytes(1, &val)?;
        batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
    }
    // One explicit barrier orders all 4 concurrent disjoint writes before reduction
    batch.barrier()?;
    batch.set_kernel(&k_sum)?;
    batch.set_buffer(0, arena_buf.view())?;
    batch.set_buffer(1, out.view())?;
    batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
    ensure!(batch.dispatch_count() == 5);
    batch.commit_and_wait()?;

    let got: Vec<u32> = out.to_vec()?;
    for (i, &v) in got.iter().enumerate() {
        let exp = (100 + i as u32) + (200 + i as u32) + (300 + i as u32) + (400 + i as u32);
        ensure!(v == exp, "lane sum mismatch at {i}: {v} vs {exp}");
    }
    Ok(())
}

#[test]
fn test_command_batch_metal4_vs_metal3_vs_metal2_execution_parity() -> Result<()> {
    let input: Vec<f32> = (0..192).map(|i| (i as f32) * 0.125 - 6.0).collect();
    let mut results: Vec<(&'static str, Vec<f32>)> = Vec::new();

    for (label, ctx) in [
        ("default", MetalContext::new()?),
        ("metal3", MetalContext::new_metal3()?),
        ("metal2", MetalContext::new_metal2()?),
    ] {
        let lib = ctx.compile_source(label, SCALE_ADD_MSL)?;
        let pipe = lib.kernel("affine_f32")?;
        let src = ctx.buffer_from_slice(&input)?;
        let mid = ctx.alloc_zeroed_buffer(input.len() * 4, Placement::Host)?;
        let dst = ctx.alloc_zeroed_buffer(input.len() * 4, Placement::Host)?;

        let p1 = AffineParams {
            scale: -1.5,
            bias: 2.25,
            count: 192,
        };
        let p2 = AffineParams {
            scale: 0.75,
            bias: -0.5,
            count: 192,
        };
        let mut batch = ctx.begin_concurrent_batch(true)?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, src.view())?;
        batch.set_buffer(1, mid.view())?;
        batch.set_bytes(2, &p1)?;
        batch.dispatch_threadgroups((6, 1, 1), (32, 1, 1))?;
        batch.barrier()?;
        batch.set_buffer(0, mid.view())?;
        batch.set_buffer(1, dst.view())?;
        batch.set_bytes(2, &p2)?;
        batch.dispatch_threads((192, 1, 1), (32, 1, 1))?;
        batch.commit_and_wait()?;

        results.push((label, dst.to_vec::<f32>()?));
    }

    let baseline = &results[0].1;
    for &(label, ref got) in &results[1..] {
        ensure!(
            got == baseline,
            "tier parity mismatch between default and {label}"
        );
    }
    Ok(())
}

#[test]
fn test_command_batch_commit_async_and_pending_wait_overlap() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lib = ctx.compile_source("async_overlap", SCALE_ADD_MSL)?;
    let pipe = lib.kernel("add_const_u32")?;

    let src = ctx.buffer_from_slice(&(0_u32..128).collect::<Vec<_>>())?;
    let mut outs = Vec::new();
    let mut pendings = Vec::new();

    for k in [10_u32, 20, 30, 40] {
        let dst = ctx.alloc_zeroed_buffer(128 * 4, Placement::Host)?;
        let mut batch = ctx.begin_batch()?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, src.view())?;
        batch.set_buffer(1, dst.view())?;
        batch.set_bytes(2, &k)?;
        batch.dispatch_threads((128, 1, 1), (32, 1, 1))?;
        pendings.push(batch.commit_async());
        outs.push((k, dst));
    }

    // Await in reverse submission order
    for p in pendings.into_iter().rev() {
        p.wait()?;
    }

    for (k, dst) in outs {
        let got: Vec<u32> = dst.to_vec()?;
        for (i, &v) in got.iter().enumerate() {
            ensure!(v == (i as u32) + k);
        }
    }
    Ok(())
}

#[test]
fn test_command_batch_set_bytes_4096_boundary_and_oversized_rejection() -> Result<()> {
    let ctx = MetalContext::new_metal3()?;
    let msl = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void sum_4k(constant uint* table [[buffer(0)]], device uint* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            if (gid == 0u) {
                uint acc = 0u;
                for (uint i = 0u; i < 1024u; ++i) acc += table[i];
                out[0] = acc;
            }
        }
    "#;
    let lib = ctx.compile_source("set_bytes_4k", msl)?;
    let pipe = lib.kernel("sum_4k")?;
    let out = ctx.alloc_zeroed_buffer(16, Placement::Host)?;

    let mut batch = ctx.begin_batch()?;
    let too_large = [0_u8; 4097];
    ensure!(matches!(
        batch.set_bytes(0, &too_large),
        Err(BackendError::InvalidArgs { .. })
    ));

    let exact_4k = [3_u32; 1024]; // exactly 4096 bytes
    batch.set_kernel(&pipe)?;
    batch.set_bytes(0, &exact_4k)?;
    batch.set_buffer(1, out.view())?;
    batch.dispatch_threads((1, 1, 1), (1, 1, 1))?;
    batch.commit_and_wait()?;

    ensure!(out.read_scalar::<u32>(0)? == 3 * 1024);
    Ok(())
}

#[test]
fn test_command_batch_use_buffer_rw_indirect_gpu_address_table() -> Result<()> {
    let msl = r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void indirect_scale(
            device const ulong* ptrs [[buffer(0)]],
            uint gid [[thread_position_in_grid]]
        ) {
            device const float* src = reinterpret_cast<device const float*>(ptrs[0]);
            device float* dst = reinterpret_cast<device float*>(ptrs[1]);
            dst[gid] = src[gid] * 3.0f + 1.0f;
        }
    "#;
    for ctx in [MetalContext::new()?, MetalContext::new_metal3()?] {
        let lib = ctx.compile_source("indirect_ptrs", msl)?;
        let pipe = lib.kernel("indirect_scale")?;
        let src = ctx.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
        let dst = ctx.alloc_zeroed_buffer(32, Placement::Host)?;
        let src_addr = src
            .view()
            .gpu_address()
            .context("src missing gpu_address")?;
        let dst_addr = dst
            .view()
            .gpu_address()
            .context("dst missing gpu_address")?;
        let ptr_table = ctx.buffer_from_slice(&[src_addr, dst_addr])?;

        let mut batch = ctx.begin_batch()?;
        batch.set_kernel(&pipe)?;
        batch.set_buffer(0, ptr_table.view())?;
        batch.use_buffer_rw(src.view())?;
        batch.use_buffer_rw(dst.view())?;
        batch.dispatch_threads((8, 1, 1), (8, 1, 1))?;
        batch.commit_and_wait()?;

        ensure!(dst.to_vec::<f32>()? == [4.0, 7.0, 10.0, 13.0, 16.0, 19.0, 22.0, 25.0]);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 20-25: ResidencySet, compile_source errors, namespace isolation, tiered fallback,
// PersistentArchive
// ------------------------------------------------------------------------------------------------

#[test]
fn test_residency_set_empty_single_and_multi_buffer_accounting() -> Result<()> {
    let ctx = MetalContext::new()?;

    with_autoreleasepool(|| -> Result<()> {
        let empty_set = ctx.wire_buffers(&[])?;
        ensure!(empty_set.buffer_count() == 0);
        ensure!(empty_set.allocated_bytes() == 0);
        drop(empty_set);

        let b1 = ctx.alloc_buffer(64 * 1024, Placement::Host)?;
        let single = ctx.wire_buffers(&[&b1])?;
        ensure!(single.buffer_count() == 1);
        ensure!(single.allocated_bytes() >= 64 * 1024);
        drop(single);

        let b2 = ctx.alloc_buffer(128 * 1024, Placement::Device)?;
        let b3 = ctx.alloc_buffer(64 * 1024, Placement::DeviceUntracked)?;
        let multi = ctx.wire_buffers(&[&b1, &b2, &b3])?;
        ensure!(multi.buffer_count() == 3);
        ensure!(multi.allocated_bytes() >= 256 * 1024);
        drop(multi);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn test_compile_source_syntax_error_and_missing_kernel_name_errors() -> Result<()> {
    let ctx = MetalContext::new()?;

    let bad = ctx.compile_source("broken_msl", "kernel void bad( { syntax error !!!");
    ensure!(matches!(
        bad,
        Err(BackendError::Pipeline { ref name, ref reason })
            if name == "broken_msl" && !reason.is_empty()
    ));

    let good = ctx.compile_source("valid_msl", SCALE_ADD_MSL)?;
    ensure!(good.name() == "valid_msl");
    ensure!(good.library_bytes() == SCALE_ADD_MSL.len());
    ensure!(good.has_function("affine_f32"));
    ensure!(!good.has_function("does_not_exist"));

    let missing = good.kernel("does_not_exist");
    ensure!(matches!(
        missing,
        Err(BackendError::Pipeline { ref name, .. }) if name == "valid_msl::does_not_exist"
    ));
    Ok(())
}

#[test]
fn test_metal_library_namespace_isolation_and_pipeline_caching() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lib_a = ctx.compile_source(
        "ns_a",
        r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void op(device const uint* x [[buffer(0)]], device uint* y [[buffer(1)]], uint id [[thread_position_in_grid]]) {
            y[id] = x[id] + 10u;
        }
        "#,
    )?;
    let lib_b = ctx.compile_source(
        "ns_b",
        r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void op(device const uint* x [[buffer(0)]], device uint* y [[buffer(1)]], uint id [[thread_position_in_grid]]) {
            y[id] = x[id] * 3u;
        }
        "#,
    )?;

    let p_a1 = lib_a.pipeline("op")?;
    let p_a2 = lib_a.pipeline("op")?; // cache hit
    ensure!(p_a1.max_threads_per_tg() > 0);
    ensure!(p_a1.simd_width().is_power_of_two() && p_a1.simd_width() >= 16);
    ensure!(p_a1.max_threads_per_tg() == p_a2.max_threads_per_tg());

    let p_b = lib_b.pipeline("op")?;
    let inp = ctx.buffer_from_slice(&[1_u32, 2, 3, 4])?;
    let out_a = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let out_b = ctx.alloc_zeroed_buffer(16, Placement::Host)?;

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&p_a2)?;
    batch.set_buffer(0, inp.view())?;
    batch.set_buffer(1, out_a.view())?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.set_kernel(&p_b)?;
    batch.set_buffer(1, out_b.view())?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.commit_and_wait()?;

    ensure!(out_a.to_vec::<u32>()? == [11, 12, 13, 14]);
    ensure!(out_b.to_vec::<u32>()? == [3, 6, 9, 12]);
    Ok(())
}

#[test]
fn test_load_metallib_bytes_invalid_payload_and_tiered_fallback() -> Result<()> {
    let ctx = MetalContext::new()?;

    // Corrupt metallib bytes must return BackendError::Pipeline
    let err = ctx.load_metallib_bytes("corrupt_lib", b"not-a-metallib", MetalTier::Metal3);
    ensure!(matches!(
        err,
        Err(BackendError::Pipeline { ref name, .. }) if name == "corrupt_lib"
    ));

    // TieredMetallib with corrupt Metal41/Metal4 bytes must fall back gracefully to valid Metal3
    let valid_m3 = compiled_test_metallib()?;
    let bundle = TieredMetallib {
        name: "e2e_tiered_fallback",
        metal2: None,
        metal3: valid_m3,
        metal4: Some(b"invalid-m4-bytes"),
        metal41: Some(b"invalid-m41-bytes"),
    };
    let arch_dir = metal_archive_dir();
    let _cleanup = arch_dir.map(|dir| ArchiveCleanupGuard {
        dir,
        prefix: "e2e_tiered_fallback-".to_owned(),
    });

    let lib = ctx.load_tiered_library(&bundle)?;
    ensure!(lib.tier() == MetalTier::Metal3);
    let pipe = lib.kernel("add_const_u32")?;

    let src = ctx.buffer_from_slice(&[5_u32, 6, 7, 8])?;
    let dst = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, src.view())?;
    batch.set_buffer(1, dst.view())?;
    batch.set_bytes(2, &100_u32)?;
    batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    batch.commit_and_wait()?;
    ensure!(dst.to_vec::<u32>()? == [105, 106, 107, 108]);
    Ok(())
}

#[test]
fn test_persistent_archive_cold_compile_flush_warm_reload_and_corrupt_recovery() -> Result<()> {
    if std::env::var("TENSA_METAL_ARCHIVE")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "0" | "false" | "off" | "no"))
    {
        return Ok(());
    }
    let Some(arch_dir) = metal_archive_dir() else {
        return Ok(());
    };

    let ctx = MetalContext::new()?;
    let metallib = compiled_test_metallib()?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let lib_name = format!("e2e_arch_rec_{}_{}", std::process::id(), seq);
    let prefix = format!("{lib_name}-");
    let _cleanup = ArchiveCleanupGuard {
        dir: arch_dir.clone(),
        prefix: prefix.clone(),
    };

    // 1. Cold load -> compile -> flush_archive -> file persisted on disk
    let lib1 = ctx.load_metallib_bytes(&lib_name, metallib, MetalTier::Metal3)?;
    ensure!(
        !lib1.archive_loaded_from_disk(),
        "cold load must not report archive_loaded_from_disk"
    );
    let pipe1 = lib1.kernel("add_const_u32")?;
    lib1.flush_pipeline_cache();
    drop(lib1);

    let files = find_archives_with_prefix(&arch_dir, &prefix);
    ensure!(
        files.len() == 1,
        "expected exactly 1 persisted archive file for {prefix}, found {files:?}"
    );
    let arch_path = &files[0];

    // 2. Warm reload -> attaches persisted archive from disk & executes identically
    let lib2 = ctx.load_metallib_bytes(&lib_name, metallib, MetalTier::Metal3)?;
    ensure!(
        lib2.archive_loaded_from_disk(),
        "warm reload must attach persisted binary archive from disk"
    );
    let pipe2 = lib2.kernel("add_const_u32")?;

    let src = ctx.buffer_from_slice(&[1_u32, 2, 3, 4])?;
    let dst1 = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let dst2 = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let mut b1 = ctx.begin_batch()?;
    b1.set_kernel(&pipe1)?;
    b1.set_buffer(0, src.view())?;
    b1.set_buffer(1, dst1.view())?;
    b1.set_bytes(2, &7_u32)?;
    b1.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    b1.commit_and_wait()?;

    let mut b2 = ctx.begin_batch()?;
    b2.set_kernel(&pipe2)?;
    b2.set_buffer(0, src.view())?;
    b2.set_buffer(1, dst2.view())?;
    b2.set_bytes(2, &7_u32)?;
    b2.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    b2.commit_and_wait()?;
    ensure!(dst1.to_vec::<u32>()? == [8, 9, 10, 11]);
    ensure!(dst2.to_vec::<u32>()? == [8, 9, 10, 11]);
    drop(lib2);

    // 3. Corrupt on-disk archive -> must silently discard, rebuild, and execute cleanly
    fs::write(arch_path, b"corrupted-binary-archive-payload-1234567890")?;
    let lib3 = ctx.load_metallib_bytes(&lib_name, metallib, MetalTier::Metal3)?;
    ensure!(
        !lib3.archive_loaded_from_disk(),
        "corrupt archive must be discarded instead of loaded"
    );
    let pipe3 = lib3.kernel("add_const_u32")?;
    let dst3 = ctx.alloc_zeroed_buffer(16, Placement::Host)?;
    let mut b3 = ctx.begin_batch()?;
    b3.set_kernel(&pipe3)?;
    b3.set_buffer(0, src.view())?;
    b3.set_buffer(1, dst3.view())?;
    b3.set_bytes(2, &7_u32)?;
    b3.dispatch_threads((4, 1, 1), (4, 1, 1))?;
    b3.commit_and_wait()?;
    ensure!(dst3.to_vec::<u32>()? == [8, 9, 10, 11]);
    lib3.flush_archive();
    Ok(())
}

#[test]
fn test_persistent_archive_concurrent_multithreaded_cold_compile_and_flush() -> Result<()> {
    let ctx = Arc::new(MetalContext::new()?);
    let metallib = compiled_test_metallib()?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let base_prefix = format!("e2e_arch_mt_{}_{}", std::process::id(), seq);
    let _cleanup = metal_archive_dir().map(|dir| ArchiveCleanupGuard {
        dir,
        prefix: base_prefix.clone(),
    });

    // 6 threads: 3 contend on the exact same archive name, 3 use distinct archive names
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(6);
        for tid in 0_usize..6 {
            let ctx_c = Arc::clone(&ctx);
            let name = if tid < 3 {
                format!("{base_prefix}_shared")
            } else {
                format!("{base_prefix}_t{tid}")
            };
            handles.push(scope.spawn(move || -> Result<()> {
                let lib = ctx_c.load_metallib_bytes(&name, metallib, MetalTier::Metal3)?;
                let p1 = lib.kernel("add_const_u32")?;
                let _p2 = lib.kernel("affine_f32")?;
                lib.flush_archive();

                let src = ctx_c.buffer_from_slice(&[10_u32, 20, 30, 40])?;
                let dst = ctx_c.alloc_zeroed_buffer(16, Placement::Host)?;
                let mut batch = ctx_c.begin_batch()?;
                batch.set_kernel(&p1)?;
                batch.set_buffer(0, src.view())?;
                batch.set_buffer(1, dst.view())?;
                let k = tid as u32 + 1;
                batch.set_bytes(2, &k)?;
                batch.dispatch_threads((4, 1, 1), (4, 1, 1))?;
                batch.commit_and_wait()?;
                ensure!(dst.to_vec::<u32>()? == [10 + k, 20 + k, 30 + k, 40 + k]);
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("archive worker panicked"))??;
        }
        Ok(())
    })?;
    Ok(())
}

// ------------------------------------------------------------------------------------------------
// 26-30: ModelMetalRuntime, ScratchArena on GPU, F_NOCACHE, memory reclamation, offset binding
// ------------------------------------------------------------------------------------------------

#[test]
fn test_model_metal_runtime_atomic_scratch_arena_and_scoped_batch() -> Result<()> {
    let metallib = compiled_test_metallib()?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let _cleanup = metal_archive_dir().map(|dir| ArchiveCleanupGuard {
        dir,
        prefix: "e2e_model_rt-".to_owned(),
    });
    let bundle = TieredMetallib::single("e2e_model_rt", metallib);
    let ctx = Arc::new(MetalContext::new_metal3()?);
    let rt = ModelMetalRuntime::from_shared(ctx, &bundle, "add_const_u32")?;
    ensure!(rt.tier() == MetalTier::Metal3);
    ensure!(rt.aot_metallib_bytes() == metallib.len());

    let mut inp = rt.buffer_from_slice(&[1_u32, 2, 3, 4])?;
    let mut dst_copy = rt.alloc_buffer(16)?;
    dst_copy.copy_from(0, &inp, 0, 16)?;
    ensure!(dst_copy.read_vec::<u32>(0, 4)? == [1, 2, 3, 4]);
    inp.zero_range(4, 4)?;
    ensure!(inp.read_vec::<u32>(0, 4)? == [1, 0, 3, 4]);

    let mut res = rt.new_residency_set(2);
    res.add_buffer(&inp);
    res.add_buffer(&dst_copy);
    res.commit_and_request();

    let arena = AtomicScratchArena::new(&rt, 4096)?;
    let mark = arena.mark();
    let out_slice = arena.alloc_elems::<u32>(4)?;
    ensure!(arena.used_bytes() == 16);
    let next_off = arena.alloc(16)?;
    ensure!(next_off == ARENA_ALIGN);

    let k = rt.pipeline("add_const_u32")?;
    let batch = rt.begin_unretained_batch()?;
    batch.set_pipeline(&k);
    batch.set_buffer(0, &inp, 0);
    batch.set_slice(1, out_slice);
    batch.set_bytes(2, &(50_u32 + (seq as u32 & 7)));
    batch.dispatch_threads((4, 1, 1), (4, 1, 1));
    batch.memory_barrier();
    batch.commit_and_wait()?;

    let add = 50_u32 + (seq as u32 & 7);
    ensure!(out_slice.read_vec::<u32>(4)? == [1 + add, add, 3 + add, 4 + add]);
    arena.restore(mark);
    ensure!(arena.used_bytes() == mark);
    arena.reset();
    ensure!(arena.used_bytes() == 0);
    res.end_residency();
    Ok(())
}

#[test]
fn test_scratch_arena_host_and_untracked_on_metal_gpu_execution() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lib = ctx.compile_source("arena_gpu", SCALE_ADD_MSL)?;
    let pipe = lib.kernel("add_const_u32")?;

    let mut arena = ScratchArena::new(&ctx, 2048, Placement::Host)?;
    let s_in = arena.reserve(64 * 4)?;
    let cp = arena.checkpoint();
    let s_mid = arena.reserve(64 * 4)?;
    let s_out = arena.reserve(64 * 4)?;

    let init: Vec<u32> = (0_u32..64).collect();
    let init_bytes: Vec<u8> = init.iter().flat_map(|v| v.to_ne_bytes()).collect();
    // Write directly via MetalContext::write_device_bytes_at into arena buffer
    let mut batch = ctx.begin_concurrent_batch(true)?;
    let src_buf = ctx.buffer_from_slice(&init)?;
    // Phase 1: src_buf -> s_mid (+5)
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, src_buf.view())?;
    batch.set_buffer(1, arena.view(s_mid)?)?;
    batch.set_bytes(2, &5_u32)?;
    batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
    batch.barrier()?;
    // Phase 2: s_mid -> s_out (+10)
    batch.set_buffer(0, arena.view(s_mid)?)?;
    batch.set_buffer(1, arena.view(s_out)?)?;
    batch.set_bytes(2, &10_u32)?;
    batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
    batch.commit_and_wait()?;

    let mut out_bytes = vec![0_u8; init_bytes.len()];
    ctx.read_device_bytes_at(arena.buffer(), s_out.offset, &mut out_bytes)?;
    for (i, &chunk) in out_bytes.as_chunks::<4>().0.iter().enumerate() {
        let v = u32::from_ne_bytes(chunk);
        ensure!(v == i as u32 + 15);
    }

    // Rewind and verify slot offset aliasing
    arena.rewind_to(cp);
    let s_alias = arena.reserve(64 * 4)?;
    ensure!(s_alias.offset == s_mid.offset);
    ensure!(s_in.offset == 0);
    Ok(())
}

#[test]
fn test_set_file_nocache_valid_file_succeeds() -> Result<()> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "tensa_mtl_nocache_{}_{}.bin",
        std::process::id(),
        seq
    ));
    let res = (|| -> Result<()> {
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)?;
        set_file_nocache(&file)?;
        fs::write(&path, b"kv-spill-payload")?;
        ensure!(fs::read(&path)? == b"kv-spill-payload");
        Ok(())
    })();
    let _ = fs::remove_file(&path);
    res
}

#[test]
fn test_memory_reclamation_zero_leak_under_repeated_autoreleasepool_cycles() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lib = ctx.compile_source("reclaim_loop", SCALE_ADD_MSL)?;
    let pipe = lib.kernel("add_const_u32")?;

    const CHUNK: usize = 4 * 1024 * 1024;
    let baseline = ctx.current_allocated_bytes();
    let mut peak = baseline;

    for iter in 0_u32..16 {
        with_autoreleasepool(|| -> Result<()> {
            let a = ctx.alloc_zeroed_buffer(CHUNK, Placement::Host)?;
            let b = ctx.alloc_zeroed_buffer(CHUNK, Placement::Device)?;
            peak = peak.max(ctx.current_allocated_bytes());

            let mut batch = ctx.begin_batch()?;
            batch.set_kernel(&pipe)?;
            batch.set_buffer(0, a.view())?;
            batch.set_buffer(1, b.view())?;
            batch.set_bytes(2, &iter)?;
            batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
            batch.commit_and_wait()?;
            Ok(())
        })?;
    }

    let after = ctx.current_allocated_bytes();
    ensure!(
        peak >= baseline + CHUNK,
        "expected peak ({peak}) >= baseline ({baseline}) + {CHUNK}"
    );
    // Allow small Metal runtime overhead (pipeline/queue) but strictly no 16x leak
    ensure!(
        after < baseline + CHUNK * 2,
        "possible Metal memory leak: baseline={baseline}, peak={peak}, after={after}"
    );
    Ok(())
}

#[test]
fn test_buffer_view_subslice_offset_binding_in_compute_kernel() -> Result<()> {
    let ctx = MetalContext::new()?;
    let lib = ctx.compile_source("offset_bind", SCALE_ADD_MSL)?;
    let pipe = lib.kernel("add_const_u32")?;

    // Single 1024-byte buffer divided into four 256-byte (64 u32) regions
    let mut initial = vec![0xABCD_1234_u32; 256];
    for i in 0..64 {
        initial[64 + i] = i as u32; // region 1: input [256..512]
    }
    let buf = ctx.buffer_from_slice(&initial)?;

    let mut batch = ctx.begin_batch()?;
    batch.set_kernel(&pipe)?;
    batch.set_buffer(0, buf.slice(256, 256)?)?; // region 1
    batch.set_buffer(1, buf.slice(512, 256)?)?; // region 2
    batch.set_bytes(2, &77_u32)?;
    batch.dispatch_threads((64, 1, 1), (32, 1, 1))?;
    batch.commit_and_wait()?;

    let got: Vec<u32> = buf.to_vec()?;
    // Region 0 [0..64] untouched sentinel
    ensure!(got[0..64].iter().all(|&v| v == 0xABCD_1234));
    // Region 1 [64..128] untouched input
    for i in 0..64 {
        ensure!(got[64 + i] == i as u32);
    }
    // Region 2 [128..192] written by kernel with offset binding
    for i in 0..64 {
        ensure!(got[128 + i] == i as u32 + 77);
    }
    // Region 3 [192..256] untouched sentinel
    ensure!(got[192..256].iter().all(|&v| v == 0xABCD_1234));
    Ok(())
}
