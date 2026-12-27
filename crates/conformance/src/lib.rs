//! Backend-neutral conformance suite for any [`tensa_core::Backend`] implementation
//! (`clade:RFC-109`).
//!
//! Verifies host/device buffer roundtrips, bounds checking, `ScratchArena` alignment and
//! exhaustion guards, residency set wiring, and GPU memory reclamation after drop.
#![forbid(unsafe_code)]

pub mod parity;

use anyhow::{Result, bail, ensure};
pub use parity::{
    GoldenCase, GoldenSuite, GoldenTensor, ParityMetrics, ParityTolerance, assert_parity,
    central_finite_diff, compute_parity_metrics,
};
pub use tensa_core::Backend as ConformanceBackend;
use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceView, Fp8ScaleGranularity, Fp8Weight, Placement,
    ResidencySet, ScratchArena, dequantize_f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor,
};

/// Verifies host buffer creation, typed slice roundtrips, scalar reads, and zeroed allocations.
///
/// # Errors
///
/// Returns an error if any buffer roundtrip or zero-initialization check fails.
pub fn should_roundtrip_host_buffers_and_zero_init<B: Backend>(dev: &B) -> Result<()> {
    let input: Vec<u32> = (0_u32..1024)
        .map(|i| i.wrapping_mul(31).wrapping_add(7))
        .collect();
    let mut buf = dev.buffer_from_slice(&input)?;
    ensure!(buf.len_bytes() == input.len() * size_of::<u32>());
    ensure!(buf.placement() == Placement::Host);

    let got: Vec<u32> = buf.to_vec()?;
    ensure!(got == input, "to_vec mismatch");

    let scalar: u32 = buf.read_scalar(513)?;
    ensure!(scalar == input[513], "read_scalar mismatch");

    let mut dst = vec![0_u32; 16];
    buf.read_into(&mut dst)?;
    ensure!(dst == input[..16], "read_into mismatch");

    let patch = [0xDEAD_BEEF_u32, 0xCAFE_BABE_u32];
    buf.write_slice(&patch)?;
    ensure!(buf.read_scalar::<u32>(0)? == 0xDEAD_BEEF);
    ensure!(buf.read_scalar::<u32>(1)? == 0xCAFE_BABE);
    ensure!(buf.read_scalar::<u32>(2)? == input[2]);

    let zeroed = dev.alloc_zeroed_buffer(4096, Placement::Host)?;
    let zeros: Vec<u8> = zeroed.to_vec()?;
    ensure!(zeros.len() == 4096 && zeros.iter().all(|&b| b == 0));
    Ok(())
}

/// Verifies that out-of-bounds slices, subslices, owned slices, and device-only host reads fail
/// cleanly with [`BackendError::InvalidArgs`].
///
/// # Errors
///
/// Returns an error if an invalid range or illegal host read unexpectedly succeeds.
pub fn should_reject_out_of_bounds_slices_and_device_host_reads<B: Backend>(dev: &B) -> Result<()> {
    let host = dev.alloc_buffer(64, Placement::Host)?;
    if !matches!(host.slice(32, 48), Err(BackendError::InvalidArgs { .. })) {
        bail!("expected InvalidArgs for out-of-bounds slice");
    }
    if !matches!(
        host.slice_owned(usize::MAX, 1),
        Err(BackendError::InvalidArgs { .. })
    ) {
        bail!("expected InvalidArgs for overflowing slice_owned");
    }
    let view = host.slice(16, 32)?;
    ensure!(view.len_bytes() == 32);
    if !matches!(view.subslice(16, 20), Err(BackendError::InvalidArgs { .. })) {
        bail!("expected InvalidArgs for out-of-bounds subslice");
    }
    let owned = host.slice_owned(16, 32)?;
    ensure!(owned.len_bytes() == 32);

    let private = dev.alloc_buffer(64, Placement::Device)?;
    if !matches!(private.as_bytes(), Err(BackendError::InvalidArgs { .. })) {
        bail!("expected InvalidArgs reading host bytes of Placement::Device buffer");
    }
    Ok(())
}

/// Verifies `ScratchArena` 256-byte alignment, checkpoint/rewind aliasing, and exhaustion errors.
///
/// # Errors
///
/// Returns an error if arena alignment, peak tracking, or overflow guards misbehave.
pub fn should_manage_scratch_arena_alignment_and_exhaustion<B: Backend>(dev: &B) -> Result<()> {
    let mut arena = ScratchArena::new(dev, 1024, Placement::DeviceUntracked)?;
    let s1 = arena.reserve(100)?;
    ensure!(s1.offset == 0 && s1.len_bytes == 100);
    let cp = arena.checkpoint();
    let s2 = arena.reserve(300)?;
    ensure!(s2.offset % tensa_core::ARENA_ALIGN == 0);
    let _v2 = arena.view(s2)?;

    arena.rewind_to(cp);
    let s3 = arena.reserve(256)?;
    ensure!(s3.offset == s2.offset);

    if !matches!(arena.reserve(4096), Err(BackendError::Allocation(_))) {
        bail!("expected Allocation error when ScratchArena is exhausted");
    }
    if !matches!(
        ScratchArena::new(dev, usize::MAX, Placement::Device),
        Err(BackendError::Allocation(_))
    ) {
        bail!("expected Allocation error on ScratchArena capacity overflow");
    }
    Ok(())
}

/// Verifies that wiring buffers into a residency set succeeds and dropping both the residency set
/// and large allocations inside `with_autoreleasepool` reclaims GPU memory.
///
/// # Errors
///
/// Returns an error if residency wiring fails or allocated bytes fail to drop after unload.
pub fn should_wire_residency_and_reclaim_memory_on_drop<B: Backend>(dev: &B) -> Result<()> {
    const ALLOC_BYTES: usize = 32 * 1024 * 1024;
    let baseline = dev.current_allocated_bytes();
    let peak = dev.with_autoreleasepool(|| -> Result<usize> {
        let buf_a = dev.alloc_buffer(ALLOC_BYTES, Placement::Host)?;
        let buf_b = dev.alloc_buffer(ALLOC_BYTES, Placement::Device)?;
        let residency = dev.wire_buffers(&[&buf_a, &buf_b])?;
        ensure!(residency.buffer_count() == 2);
        let peak_now = dev.current_allocated_bytes();
        drop(residency);
        drop(buf_a);
        drop(buf_b);
        Ok(peak_now)
    })?;

    let after = dev.current_allocated_bytes();
    ensure!(
        peak >= baseline + ALLOC_BYTES,
        "expected peak ({peak}) >= baseline ({baseline}) + {ALLOC_BYTES}"
    );
    ensure!(
        after < peak,
        "expected memory to be reclaimed after drop (peak={peak}, after={after}, \
         baseline={baseline})"
    );
    Ok(())
}

/// Verifies `F8E4M3` quantized weight + scale GPU roundtrip and dequantization fidelity on any
/// [`Backend`].
///
/// # Errors
///
/// Returns an error if FP8 weight buffers or scale metadata mismatch after GPU roundtrip.
pub fn should_roundtrip_fp8_e4m3_weights<B: Backend>(dev: &B) -> Result<()> {
    let values: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.05).collect();
    let (quant, scale) = quantize_f32_to_f8e4m3_per_tensor(&values);
    let weight_buf = dev.buffer_from_slice(&quant)?;
    let scale_buf = dev.buffer_from_slice(&[scale])?;
    let fp8: Fp8Weight<B> = Fp8Weight {
        weight: weight_buf,
        weight_scale: scale_buf,
        weight_scale_scalar: Some(scale),
        input_scale: None,
        bias: None,
        granularity: Fp8ScaleGranularity::PerTensor,
        out_features: 16,
        in_features: 16,
    };
    ensure!(fp8.weight.len_bytes() == 256);
    ensure!(fp8.weight_scale.len_bytes() == 4);
    let got_q: Vec<u8> = fp8.weight.to_vec()?;
    let got_s: f32 = fp8.weight_scale.read_scalar(0)?;
    ensure!(
        got_q == quant,
        "FP8 weight bytes corrupted across GPU roundtrip"
    );
    ensure!(
        (got_s - scale).abs() <= 1e-12,
        "FP8 scale corrupted across GPU roundtrip"
    );
    let restored = dequantize_f8e4m3_to_f32(&got_q, got_s);
    let max_err = values
        .iter()
        .zip(&restored)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    ensure!(
        max_err < 0.35,
        "FP8 per-tensor max error too high: {max_err}"
    );
    Ok(())
}

/// Verifies `alloc_filled_u32_buffer`, `fill_u32_buffer`, and `zero_buffer` honor requested
/// [`Placement`] across `Host`, `Device`, and `DeviceUntracked` buffers (including zero-count
/// allocations and recycled private device buffer resets).
///
/// # Errors
///
/// Returns an error if placement is ignored, contents mismatch, or zeroing/refilling private
/// device buffers fails.
pub fn should_respect_placement_for_filled_and_zeroed_buffers<B: Backend>(dev: &B) -> Result<()> {
    for placement in [
        Placement::Host,
        Placement::Device,
        Placement::DeviceUntracked,
    ] {
        let empty = dev.alloc_filled_u32_buffer(0, 0xCAFE_BABE, placement)?;
        ensure!(empty.is_empty(), "{placement:?}: expected empty buffer");
        ensure!(
            empty.placement() == placement,
            "{placement:?}: alloc_filled_u32_buffer(0) returned {:?}",
            empty.placement()
        );

        for pattern in [0xFFFF_FFFF_u32, 0xCAFE_BABE_u32] {
            let count = 64_usize;
            let mut buf = dev.alloc_filled_u32_buffer(count, pattern, placement)?;
            ensure!(
                buf.placement() == placement,
                "{placement:?}: alloc_filled_u32_buffer returned {:?}",
                buf.placement()
            );
            ensure!(buf.len_bytes() == count * size_of::<u32>());

            let mut raw = vec![0_u8; buf.len_bytes()];
            dev.read_device_bytes_at(&buf, 0, &mut raw)?;
            let expected = pattern.to_ne_bytes();
            ensure!(
                raw.as_chunks::<4>().0.iter().all(|w| w == &expected),
                "{placement:?}: alloc_filled_u32_buffer content mismatch for {pattern:#x}"
            );

            dev.zero_buffer(&mut buf)?;
            dev.read_device_bytes_at(&buf, 0, &mut raw)?;
            ensure!(
                raw.iter().all(|&b| b == 0),
                "{placement:?}: zero_buffer left non-zero bytes"
            );

            let refill = 0x1234_5678_u32;
            dev.fill_u32_buffer(&mut buf, refill)?;
            dev.read_device_bytes_at(&buf, 0, &mut raw)?;
            let expected_refill = refill.to_ne_bytes();
            ensure!(
                raw.as_chunks::<4>().0.iter().all(|w| w == &expected_refill),
                "{placement:?}: fill_u32_buffer content mismatch after zero_buffer"
            );
        }
    }
    Ok(())
}

/// Expands to one `#[test]` per backend-neutral conformance check for `$backend`.
#[macro_export]
macro_rules! backend_conformance_suite {
    ($(#[$meta:meta])* $backend:ty) => {
        $crate::backend_conformance_suite!(@checks [$(#[$meta])*] $backend;
            test_should_roundtrip_host_buffers_and_zero_init => should_roundtrip_host_buffers_and_zero_init,
            test_should_reject_out_of_bounds_slices_and_device_host_reads => should_reject_out_of_bounds_slices_and_device_host_reads,
            test_should_manage_scratch_arena_alignment_and_exhaustion => should_manage_scratch_arena_alignment_and_exhaustion,
            test_should_wire_residency_and_reclaim_memory_on_drop => should_wire_residency_and_reclaim_memory_on_drop,
            test_should_roundtrip_fp8_e4m3_weights => should_roundtrip_fp8_e4m3_weights,
            test_should_respect_placement_for_filled_and_zeroed_buffers => should_respect_placement_for_filled_and_zeroed_buffers,
        );
    };
    (@checks $attrs:tt $backend:ty; $($test:ident => $check:ident,)+) => {
        $($crate::backend_conformance_suite!(@check $attrs $backend; $test => $check);)+
    };
    (@check [$($attr:tt)*] $backend:ty; $test:ident => $check:ident) => {
        #[test]
        $($attr)*
        fn $test() -> ::anyhow::Result<()> {
            $crate::$check(&<$backend as $crate::ConformanceBackend>::open()?)
        }
    };
}
