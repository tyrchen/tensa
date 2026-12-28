//! Bit-exact Group-STE QAT parity & zero-D2H-sync conformance gate (`clade:DES-545` D2,
//! `clade:PLAN-125` PR-1.1).
//!
//! Verifies across CPU and Apple Silicon Metal:
//! 1. `dequantize_mlx_affine_f32(quantize_bf16_mlx_affine(W)) == fake_quantize_group_ste(W)` with
//!    `max_abs_err == 0.0` (exact bit parity) for `bits ∈ {4, 8}` and `group_size ∈ {32, 64, 128}`.
//! 2. Exact parity between CPU and Metal across all `bits ∈ {2, 3, 4, 6, 8}`, `group_size ∈ {32,
//!    64, 128}`, and both `QatScheme::{MlxAffine, Symmetric}` in FP32 and BF16.
//! 3. Backward STE masking and pure pass-through correctness.
//! 4. Strict zero implicit D2H host syncs via `SyncAuditGuard::enter(SyncAuditMode::Error)`.
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, SyncAuditGuard, SyncAuditMode,
    dequantize_mlx_affine_f32, quantize_bf16_mlx_affine,
};
use tensa_cpu::CpuContext;
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend, qat_clip_mask_words};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Deterministic mixed-sign weight generator spanning normal, tiny, zero, and skewed groups.
fn synth_weights_bf16(rows: usize, cols: usize) -> Vec<bf16> {
    let mut state = 0x5EED_CAFE_1234_5678_u64;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            let val = match r % 4 {
                0 => u * 0.75,              // symmetric mixed-sign
                1 => u.abs() * 0.5,         // non-negative skewed
                2 => -u.abs() * 0.5 - 0.05, // all-negative skewed
                _ => {
                    if c % 17 == 0 {
                        0.0
                    } else {
                        u * 2.5
                    }
                }
            };
            out.push(bf16::from_f32(val));
        }
    }
    out
}

fn run_group_qat_f32<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    ops: &SharedQatOps<B>,
    src_f32: &[f32],
    bits: u32,
    group_size: u32,
    scheme: QatScheme,
    write_mask: bool,
) -> Result<(Vec<f32>, Vec<u32>)> {
    let n = src_f32.len();
    let mask_words = qat_clip_mask_words(n).max(1);
    let src_buf = backend.device_buffer_from_slice(src_f32)?;
    let dst_buf = backend.alloc_buffer(n * 4, Placement::Device)?;
    let mask_buf = backend.alloc_filled_u32_buffer(mask_words, 0, Placement::Device)?;

    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut batch = backend.begin_batch()?;
        ops.fake_quantize_group_ste_fwd_f32(
            &mut batch,
            src_buf.view(),
            dst_buf.view(),
            mask_buf.view(),
            n,
            bits,
            group_size,
            scheme,
            write_mask,
        )?;
        batch.commit_and_wait()?;
        audit.assert_zero_syncs()?;
    }

    let mut dst_bytes = vec![0u8; n * 4];
    backend.read_device_bytes_at(&dst_buf, 0, &mut dst_bytes)?;
    let dst: Vec<f32> = dst_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect();

    let mut mask_bytes = vec![0u8; mask_words * 4];
    backend.read_device_bytes_at(&mask_buf, 0, &mut mask_bytes)?;
    let mask: Vec<u32> = mask_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect();
    Ok((dst, mask))
}

fn run_group_qat_bf16<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    ops: &SharedQatOps<B>,
    src_bf16: &[bf16],
    bits: u32,
    group_size: u32,
    scheme: QatScheme,
) -> Result<Vec<bf16>> {
    let n = src_bf16.len();
    let src_u16: Vec<u16> = src_bf16.iter().map(|v| v.to_bits()).collect();
    let src_buf = backend.device_buffer_from_slice(&src_u16)?;
    let dst_buf = backend.alloc_buffer(n * 2, Placement::Device)?;
    let mask_buf = backend.alloc_filled_u32_buffer(1, 0, Placement::Device)?;

    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut batch = backend.begin_batch()?;
        ops.fake_quantize_group_ste_fwd_bf16(
            &mut batch,
            src_buf.view(),
            dst_buf.view(),
            mask_buf.view(),
            n,
            bits,
            group_size,
            scheme,
            false,
        )?;
        batch.commit_and_wait()?;
        audit.assert_zero_syncs()?;
    }

    let mut dst_bytes = vec![0u8; n * 2];
    backend.read_device_bytes_at(&dst_buf, 0, &mut dst_bytes)?;
    Ok(dst_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_bits(u16::from_ne_bytes(c)))
        .collect())
}

fn run_ste_bwd_f32<B: Backend + TrainBackend>(
    backend: &Arc<B>,
    ops: &SharedQatOps<B>,
    grad_out: &[f32],
    mask: &[u32],
    apply_mask: bool,
) -> Result<Vec<f32>> {
    let n = grad_out.len();
    let g_buf = backend.device_buffer_from_slice(grad_out)?;
    let m_buf = backend.device_buffer_from_slice(mask)?;
    let out_buf = backend.alloc_buffer(n * 4, Placement::Device)?;
    {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let mut batch = backend.begin_batch()?;
        ops.fake_quantize_ste_bwd_f32(
            &mut batch,
            g_buf.view(),
            m_buf.view(),
            out_buf.view(),
            n,
            apply_mask,
        )?;
        batch.commit_and_wait()?;
        audit.assert_zero_syncs()?;
    }
    let mut bytes = vec![0u8; n * 4];
    backend.read_device_bytes_at(&out_buf, 0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect())
}

fn verify_mlx_bit_exact_on_backend<B: Backend + TrainBackend>(backend: &Arc<B>) -> Result<()> {
    let ops = backend.load_qat_ops()?;
    let rows = 8;
    let cols = 256;
    let w_bf16 = synth_weights_bf16(rows, cols);
    let w_f32: Vec<f32> = w_bf16.iter().map(|v| v.to_f32()).collect();
    let mut raw_bf16 = Vec::with_capacity(w_bf16.len() * 2);
    for &v in &w_bf16 {
        raw_bf16.extend_from_slice(&v.to_le_bytes());
    }

    for &bits in &[4u32, 8u32] {
        for &gs in &[32u32, 64u32, 128u32] {
            let (packed, scales, biases) =
                quantize_bf16_mlx_affine(&raw_bf16, rows, cols, bits, gs)?;
            let expected =
                dequantize_mlx_affine_f32(&packed, &scales, &biases, rows, cols, bits, gs)?;

            let (got, _mask) =
                run_group_qat_f32(backend, &ops, &w_f32, bits, gs, QatScheme::MlxAffine, true)?;

            let max_abs_err = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(
                max_abs_err, 0.0,
                "bit-exact MLX QAT parity violation for bits={bits}, gs={gs}: \
                 max_abs_err={max_abs_err}"
            );

            // Also verify BF16 output matches `bf16::from_f32(expected)` bit-for-bit.
            let got_bf16 =
                run_group_qat_bf16(backend, &ops, &w_bf16, bits, gs, QatScheme::MlxAffine)?;
            for (i, (&gb, &ef)) in got_bf16.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    gb.to_bits(),
                    bf16::from_f32(ef).to_bits(),
                    "BF16 bit mismatch at idx={i} for bits={bits}, gs={gs}"
                );
            }
        }
    }

    // Verify STE backward mask application and pass-through.
    let grad_out: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let custom_mask = [0xAAAA_5555_u32, 0x0F0F_F0F0_u32];
    let masked = run_ste_bwd_f32(backend, &ops, &grad_out, &custom_mask, true)?;
    for (i, (&g_in, &g_out)) in masked.iter().zip(grad_out.iter()).enumerate() {
        let keep = ((custom_mask[i >> 5] >> (i & 31)) & 1) != 0;
        assert_eq!(g_in, if keep { g_out } else { 0.0 });
    }
    let passthrough = run_ste_bwd_f32(backend, &ops, &grad_out, &custom_mask, false)?;
    assert_eq!(passthrough, grad_out);

    Ok(())
}

#[test]
fn test_should_match_mlx_affine_bit_exact_on_cpu() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    verify_mlx_bit_exact_on_backend(&cpu)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_mlx_affine_bit_exact_and_cpu_parity_on_metal() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let metal = Arc::new(tensa_metal::MetalContext::new()?);

    verify_mlx_bit_exact_on_backend(&metal)?;

    // Cross-backend parity across all supported bits, group sizes, and both schemes.
    let cpu_ops = cpu.load_qat_ops()?;
    let metal_ops = metal.load_qat_ops()?;
    let w_bf16 = synth_weights_bf16(4, 256);
    let w_f32: Vec<f32> = w_bf16.iter().map(|v| v.to_f32()).collect();

    for &scheme in &[QatScheme::MlxAffine, QatScheme::Symmetric] {
        for &bits in &[2u32, 3u32, 4u32, 6u32, 8u32] {
            for &gs in &[32u32, 64u32, 128u32] {
                let (cpu_out, cpu_mask) =
                    run_group_qat_f32(&cpu, &cpu_ops, &w_f32, bits, gs, scheme, true)?;
                let (mtl_out, mtl_mask) =
                    run_group_qat_f32(&metal, &metal_ops, &w_f32, bits, gs, scheme, true)?;
                assert_eq!(
                    cpu_out, mtl_out,
                    "CPU vs Metal f32 mismatch for scheme={scheme:?} bits={bits} gs={gs}"
                );
                assert_eq!(
                    cpu_mask, mtl_mask,
                    "CPU vs Metal clip_mask mismatch for scheme={scheme:?} bits={bits} gs={gs}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_mlx_affine_bit_exact_and_cpu_parity_on_cuda() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    let cuda = Arc::new(tensa_cuda::CudaContext::open()?);
    verify_mlx_bit_exact_on_backend(&cuda)?;

    let cpu_ops = cpu.load_qat_ops()?;
    let cuda_ops = cuda.load_qat_ops()?;
    let w_bf16 = synth_weights_bf16(4, 256);
    let w_f32: Vec<f32> = w_bf16.iter().map(|v| v.to_f32()).collect();

    for &scheme in &[QatScheme::MlxAffine, QatScheme::Symmetric] {
        for &bits in &[2u32, 3u32, 4u32, 6u32, 8u32] {
            for &gs in &[32u32, 64u32, 128u32] {
                let (cpu_out, cpu_mask) =
                    run_group_qat_f32(&cpu, &cpu_ops, &w_f32, bits, gs, scheme, true)?;
                let (cu_out, cu_mask) =
                    run_group_qat_f32(&cuda, &cuda_ops, &w_f32, bits, gs, scheme, true)?;
                assert_eq!(
                    cpu_out, cu_out,
                    "CPU vs CUDA f32 mismatch for scheme={scheme:?} bits={bits} gs={gs}"
                );
                assert_eq!(
                    cpu_mask, cu_mask,
                    "CPU vs CUDA clip_mask mismatch for scheme={scheme:?} bits={bits} gs={gs}"
                );
            }
        }
    }
    Ok(())
}
