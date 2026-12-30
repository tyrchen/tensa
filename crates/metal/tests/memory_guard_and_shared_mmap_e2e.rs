//! End-to-end Apple Silicon Metal verification for unified memory protection, wired-memory
//! headroom guarding, and zero-copy cross-process read-only `.arena` sharing (`clade:RFC-169`,
//! `clade:DES-577`).
#![cfg(target_os = "macos")]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use anyhow::{Result, ensure};
use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, MemoryPolicy,
    MemoryPressure, Placement, ResidencySet, SHARED_ARENA_PAGE_BYTES, SharedArenaCache,
    UnifiedArenaBuilder,
};
use tensa_metal::MetalContext;

const SCALE_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void scale_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    dst[tid] = src[tid] * 2.0f + 1.0f;
}
"#;

#[test]
fn test_macos_live_memory_telemetry_and_oversized_alloc_refusal() -> Result<()> {
    let ctx = MetalContext::new()?;
    let tel = ctx
        .memory_telemetry()
        .expect("macOS MetalContext must report live MemoryTelemetry");

    ensure!(tel.unified_memory, "Apple Silicon Metal must be unified");
    ensure!(tel.total_bytes >= 4 * 1024 * 1024 * 1024);
    ensure!(tel.available_bytes <= tel.total_bytes);
    ensure!(tel.wired_limit_bytes > 0);
    ensure!(tel.recommended_working_set_bytes > 0);

    let policy = MemoryPolicy::default();
    let safe = policy.safe_available_bytes(&tel, 0);
    ensure!(safe <= tel.available_bytes);

    // Attempting to allocate the entire physical RAM must fail gracefully BEFORE Metal touches
    // `newBufferWithLength:options:`.
    let huge = usize::try_from(tel.total_bytes).unwrap_or(usize::MAX / 2);
    let err = ctx
        .alloc_buffer(huge, Placement::Host)
        .expect_err("requesting full physical RAM must return InsufficientMemory");
    ensure!(
        matches!(err, BackendError::InsufficientMemory(_)),
        "expected InsufficientMemory, got {err:?}"
    );
    Ok(())
}

#[test]
fn test_shared_readonly_arena_mmap_nocopy_runs_metal_kernel_across_two_contexts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let cache = SharedArenaCache::new(tmp.path().to_path_buf());

    // Build a 16 KiB-aligned shared weight arena with 256 f32 values.
    let values: Vec<f32> = (0..256).map(|i| (i as f32) * 0.25 - 10.0).collect();
    let raw_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let ctx_a = MetalContext::new()?;
    let ctx_b = MetalContext::new()?;

    let mut builder_a = UnifiedArenaBuilder::new();
    let span_a = builder_a.push_owned_bytes(raw_bytes.clone())?;
    let (mut buf_a, logical_a, res_a) =
        builder_a.build_shared(&ctx_a, None, &cache, "metal_e2e_shared_v1")?;

    ensure!(buf_a.is_read_only(), "shared mmap buffer must be read-only");
    ensure!(
        buf_a.as_mut_bytes().is_err(),
        "as_mut_bytes on read-only mmap buffer must return Err"
    );
    ensure!(logical_a == raw_bytes.len());

    // Verify backing file on disk is 16 KiB page aligned.
    let arena_path = cache.arena_path("metal_e2e_shared_v1")?;
    let file_len = std::fs::metadata(&arena_path)?.len();
    ensure!(
        file_len.is_multiple_of(SHARED_ARENA_PAGE_BYTES as u64) && file_len >= logical_a as u64,
        "arena file len {file_len} must be aligned to 16 KiB"
    );

    // Second independent MetalContext maps the exact same file (cache hit, zero copy).
    let mut builder_b = UnifiedArenaBuilder::new();
    let span_b = builder_b.push_owned_bytes(raw_bytes)?;
    let (buf_b, logical_b, res_b) =
        builder_b.build_shared(&ctx_b, None, &cache, "metal_e2e_shared_v1")?;
    ensure!(buf_b.is_read_only());
    ensure!(logical_b == logical_a);
    ensure!(span_a == span_b);
    ensure!(buf_a.as_bytes()? == buf_b.as_bytes()?);

    // Execute a real Metal compute kernel reading from BOTH zero-copy mapped buffers!
    for (ctx, buf, span) in [(&ctx_a, &buf_a, span_a), (&ctx_b, &buf_b, span_b)] {
        let lib = ctx.compile_source("scale_copy_test", SCALE_SHADER)?;
        let kernel = lib.kernel("scale_copy_f32")?;
        let out_buf = ctx.alloc_zeroed_buffer(values.len() * 4, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        batch.set_kernel(&kernel)?;
        batch.set_buffer(0, span.view::<MetalContext>(buf)?)?;
        batch.set_buffer(1, out_buf.view())?;
        batch.dispatch_threads((values.len(), 1, 1), (64, 1, 1))?;
        batch.commit_and_wait()?;

        let got: Vec<f32> = out_buf.to_vec()?;
        ensure!(got.len() == values.len());
        for (i, (&src, &dst)) in values.iter().zip(got.iter()).enumerate() {
            let expected = src * 2.0 + 1.0;
            ensure!(
                (dst - expected).abs() < 1e-5,
                "mismatch at idx {i}: got {dst}, expected {expected}"
            );
        }
    }

    // Drop reservations and buffers cleanly (Metal invokes block2 deallocator to munmap).
    drop(res_b);
    drop(res_a);
    drop(buf_b);
    drop(buf_a);
    Ok(())
}

#[test]
fn test_wire_buffers_succeeds_for_small_allocations() -> Result<()> {
    let ctx = MetalContext::new()?;
    let b1 = ctx.alloc_zeroed_buffer(4096, Placement::Host)?;
    let b2 = ctx.alloc_zeroed_buffer(4096, Placement::Device)?;
    let res = ctx.wire_buffers(&[&b1, &b2])?;
    if ctx.supports_residency_sets() {
        let tel = ctx.memory_telemetry();
        let pressure_ok = tel.is_none_or(|t| t.pressure < MemoryPressure::Warning);
        if pressure_ok {
            ensure!(res.allocated_bytes() > 0 || res.buffer_count() == 2);
        }
    }
    Ok(())
}
