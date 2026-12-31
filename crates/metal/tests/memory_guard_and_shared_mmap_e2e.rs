//! End-to-end Apple Silicon Metal verification for unified memory protection, wired-memory
//! headroom guarding, and zero-copy cross-process read-only `.arena` sharing (`clade:RFC-169`,
//! `clade:DES-577`).
#![cfg(target_os = "macos")]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use anyhow::{Result, ensure};
use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, MemoryPolicy,
    Placement, ResidencySet, SHARED_ARENA_PAGE_BYTES, SharedArenaCache, UnifiedArenaBuilder,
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
    ensure!(tel.available_bytes <= tel.total_bytes.saturating_sub(tel.wired_bytes));
    if tel.pressure == tensa_core::MemoryPressure::Normal {
        ensure!(
            tel.available_bytes > 0,
            "normal-pressure Apple Silicon host should report non-zero available bytes"
        );
    }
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
        let wiring_allowed = tel
            .as_ref()
            .is_none_or(|t| MemoryPolicy::default().check_wiring(t, 8192).is_ok());
        if wiring_allowed {
            ensure!(res.allocated_bytes() > 0 || res.buffer_count() == 2);
        }
    }
    Ok(())
}

const BANDWIDTH_SHADER: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void sum_vec4_bandwidth(
    device const float4* src [[buffer(0)]],
    device float* partial_out [[buffer(1)]],
    constant uint& total_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    float4 acc = float4(0.0f);
    for (uint i = tid; i < total_vec4; i += grid_size) {
        acc += src[i];
    }
    partial_out[tid] = acc.x + acc.y + acc.z + acc.w;
}
"#;

#[test]
fn test_ab_benchmark_pread_vs_shared_mmap_madv_willneed_256mib() -> Result<()> {
    use std::time::Instant;

    const ARENA_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (safe on 14 GiB CI macOS runners)
    const THREADS: usize = 16_384;
    const ITERS: usize = 6;
    let total_vec4 = (ARENA_BYTES / 16) as u32;

    let ctx = MetalContext::new()?;
    let lib = ctx.compile_source("bw_bench", BANDWIDTH_SHADER)?;
    let kernel = lib.kernel("sum_vec4_bandwidth")?;
    let out_buf = ctx.alloc_zeroed_buffer(THREADS * 4, Placement::Host)?;

    let tmp = tempfile::tempdir()?;
    let cache = SharedArenaCache::new(tmp.path().to_path_buf());
    let payload = vec![0x3F_u8; ARENA_BYTES]; // non-zero valid float pattern

    let run_bw = |buf: &tensa_metal::MetalBuffer| -> Result<(f64, f64)> {
        // First dispatch (TTFT proxy)
        let t_first = Instant::now();
        {
            let mut batch = ctx.begin_batch()?;
            batch.set_kernel(&kernel)?;
            batch.set_buffer(0, buf.view())?;
            batch.set_buffer(1, out_buf.view())?;
            batch.set_bytes(2, &total_vec4)?;
            batch.dispatch_threads((THREADS, 1, 1), (256, 1, 1))?;
            batch.commit_and_wait()?;
        }
        let first_ms = t_first.elapsed().as_secs_f64() * 1_000.0;

        // Steady-state GPU read bandwidth across ITERS passes.
        let t_steady = Instant::now();
        for _ in 0..ITERS {
            let mut batch = ctx.begin_batch()?;
            batch.set_kernel(&kernel)?;
            batch.set_buffer(0, buf.view())?;
            batch.set_buffer(1, out_buf.view())?;
            batch.set_bytes(2, &total_vec4)?;
            batch.dispatch_threads((THREADS, 1, 1), (256, 1, 1))?;
            batch.commit_and_wait()?;
        }
        let steady_s = t_steady.elapsed().as_secs_f64();
        let gb_per_s = ((ARENA_BYTES * ITERS) as f64 / 1e9) / steady_s;
        Ok((first_ms, gb_per_s))
    };

    // Path A: Anonymous `Placement::Host` (`UnifiedArenaBuilder::build`).
    let t_a_load = Instant::now();
    let mut b_a = UnifiedArenaBuilder::new();
    let _ = b_a.push_owned_bytes(payload.clone())?;
    let (buf_a, _) = b_a.build(&ctx, None)?;
    let a_load_ms = t_a_load.elapsed().as_secs_f64() * 1_000.0;
    let (a_first_ms, a_bw) = run_bw(&buf_a)?;
    let a_sum: Vec<f32> = out_buf.to_vec()?;
    drop(buf_a);

    // Path B1: Cold `build_shared` (writes 16 KiB-aligned .arena + mmap + MADV_WILLNEED + NoCopy).
    let t_b_cold = Instant::now();
    let mut b_b1 = UnifiedArenaBuilder::new();
    let _ = b_b1.push_owned_bytes(payload.clone())?;
    let (buf_b1, _, res_b1) = b_b1.build_shared(&ctx, None, &cache, "ab_bench_256m")?;
    let b_cold_ms = t_b_cold.elapsed().as_secs_f64() * 1_000.0;
    let (b1_first_ms, b1_bw) = run_bw(&buf_b1)?;
    let b1_sum: Vec<f32> = out_buf.to_vec()?;
    ensure!(
        a_sum == b1_sum,
        "shared mmap GPU output must match anonymous buffer bit-for-bit"
    );
    drop(res_b1);
    drop(buf_b1);

    // Path B2: Warm reload / second process mapping the exact same `.arena` file.
    let t_b_warm = Instant::now();
    let mut b_b2 = UnifiedArenaBuilder::new();
    let _ = b_b2.push_owned_bytes(payload)?;
    let (buf_b2, _, res_b2) = b_b2.build_shared(&ctx, None, &cache, "ab_bench_256m")?;
    let b_warm_ms = t_b_warm.elapsed().as_secs_f64() * 1_000.0;
    let (b2_first_ms, b2_bw) = run_bw(&buf_b2)?;
    let b2_sum: Vec<f32> = out_buf.to_vec()?;
    ensure!(a_sum == b2_sum);
    drop(res_b2);
    drop(buf_b2);

    eprintln!(
        "\n=== Apple Silicon 256 MiB A/B Benchmark (pread anon vs shared \
         mmap+MADV_WILLNEED+NoCopy) ===\n[A] Anonymous build : load={a_load_ms:6.2} ms | \
         first_dispatch={a_first_ms:5.2} ms | steady_bw={a_bw:6.1} GB/s\n[B] Shared cold     : \
         load={b_cold_ms:6.2} ms | first_dispatch={b1_first_ms:5.2} ms | steady_bw={b1_bw:6.1} \
         GB/s\n[B] Shared warm hit : load={b_warm_ms:6.2} ms | first_dispatch={b2_first_ms:5.2} \
         ms | steady_bw={b2_bw:6.1} GB/s\n"
    );

    // Enforce strict bandwidth parity when explicitly benchmarking on a quiet host; avoid
    // wall-clock flakiness on contended dev machines and shared CI macOS runners.
    if std::env::var("TENSA_STRICT_BENCH_ASSERT").ok().as_deref() == Some("1") {
        ensure!(
            b2_bw >= a_bw * 0.85,
            "shared mmap bandwidth ({b2_bw:.1} GB/s) regressed >15% vs anonymous ({a_bw:.1} GB/s)"
        );
    }
    Ok(())
}

#[test]
fn test_safetensors_repo_direct_shard_zero_copy_mmap_on_unpadded_file() -> Result<()> {
    // Build a real unpadded `.safetensors` file (< 16 KiB total) with a 16-byte aligned tensor
    // and verify `SafetensorsRepo::load_buffer` zero-copy maps the shard directly on Metal with
    // zero extra disk files!
    let tmp = tempfile::tempdir()?;
    let st_path = tmp.path().join("model.safetensors");
    let values: Vec<f32> = (0..128).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let raw_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Pad JSON header so `8 + header_len` is a multiple of 16 bytes.
    let mut header = format!(
        r#"{{"w":{{"dtype":"F32","shape":[128],"data_offsets":[0,{}]}}}}"#,
        raw_bytes.len()
    );
    while !(8 + header.len()).is_multiple_of(16) {
        header.push(' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + header.len() + raw_bytes.len());
    file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header.as_bytes());
    file_bytes.extend_from_slice(&raw_bytes);
    // Deliberately NOT a multiple of 16 KiB!
    ensure!(!file_bytes.len().is_multiple_of(SHARED_ARENA_PAGE_BYTES));
    std::fs::write(&st_path, &file_bytes)?;

    let ctx_a = MetalContext::new()?;
    let ctx_b = MetalContext::new()?;
    let repo_a = tensa_core::SafetensorsRepo::open(tmp.path())?;
    let repo_b = tensa_core::SafetensorsRepo::open(tmp.path())?;

    let (_, buf_a) = repo_a.load_buffer(&ctx_a, "w")?;
    let (_, buf_b) = repo_b.load_buffer(&ctx_b, "w")?;
    ensure!(
        buf_a.is_read_only() && buf_b.is_read_only(),
        "aligned safetensors tensor on unified Metal must use zero-copy read-only shard mmap"
    );
    ensure!(buf_a.as_bytes()? == raw_bytes.as_slice());
    ensure!(buf_b.as_bytes()? == raw_bytes.as_slice());

    // Run real Metal shader on both zero-copy safetensors slices!
    for (ctx, buf) in [(&ctx_a, &buf_a), (&ctx_b, &buf_b)] {
        let lib = ctx.compile_source("st_scale", SCALE_SHADER)?;
        let kernel = lib.kernel("scale_copy_f32")?;
        let out_buf = ctx.alloc_zeroed_buffer(values.len() * 4, Placement::Host)?;
        let mut batch = ctx.begin_batch()?;
        batch.set_kernel(&kernel)?;
        batch.set_buffer(0, buf.view())?;
        batch.set_buffer(1, out_buf.view())?;
        batch.dispatch_threads((values.len(), 1, 1), (64, 1, 1))?;
        batch.commit_and_wait()?;
        let got: Vec<f32> = out_buf.to_vec()?;
        for (i, (&src, &dst)) in values.iter().zip(got.iter()).enumerate() {
            ensure!((dst - (src * 2.0 + 1.0)).abs() < 1e-5, "idx {i}: {dst}");
        }
    }

    // Wire deduplication check: passing duplicate slices of the same shard buffer wires 1 buffer.
    let (_, buf_a2) = repo_a.load_buffer(&ctx_a, "w")?;
    let wired = ctx_a.wire_buffers(&[&buf_a, &buf_a2])?;
    if ctx_a.supports_residency_sets() && wired.buffer_count() > 0 {
        ensure!(
            wired.buffer_count() == 1,
            "wire_buffers must deduplicate slices sharing one underlying shard MTLBuffer"
        );
    }
    Ok(())
}
