//! Conformance exit gate for Phase 1 Group-STE QAT bit-exact parity (`clade:DES-545` D2,
//! `clade:PLAN-125` PR-1.1).
//!
//! Ensures `cargo test -p tensa-conformance` enforces:
//! - `dequantize_mlx_affine_f32(quantize_bf16_mlx_affine(W)) == fake_quantize_group_ste(W)` with
//!   `max_abs_err == 0.0` across CPU and Apple Metal (when available);
//! - Zero implicit D2H host syncs via [`SyncAuditGuard`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, SyncAuditGuard, SyncAuditMode,
    dequantize_mlx_affine_f32, quantize_bf16_mlx_affine,
};
use tensa_cpu::CpuContext;
use tensa_ops::{QatScheme, TrainBackend};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn synth_weights(rows: usize, cols: usize) -> Vec<bf16> {
    let mut s = 0xD1B5_4A32_D192_ED03_u64;
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(bf16::from_f32((u - 0.5) * 4.0));
    }
    out
}

fn verify_backend<B: Backend + TrainBackend>(backend: &Arc<B>) -> Result<()> {
    let ops = backend.load_qat_ops()?;
    let rows = 4;
    let cols = 256;
    let w_bf16 = synth_weights(rows, cols);
    let w_f32: Vec<f32> = w_bf16.iter().map(|v| v.to_f32()).collect();

    let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();

    for bits in [4u32, 8u32] {
        for group_size in [32u32, 64u32, 128u32] {
            let (packed, scales, biases) =
                quantize_bf16_mlx_affine(&w_bytes, rows, cols, bits, group_size)?;
            let expected =
                dequantize_mlx_affine_f32(&packed, &scales, &biases, rows, cols, bits, group_size)?;

            let src_buf = backend.device_buffer_from_slice(&w_f32)?;
            let dst_buf = backend.alloc_buffer(w_f32.len() * 4, Placement::Device)?;
            let mask_buf = backend.alloc_filled_u32_buffer(1, 0, Placement::Device)?;

            {
                let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
                let mut batch = backend.begin_batch()?;
                ops.fake_quantize_group_ste_fwd_f32(
                    &mut batch,
                    src_buf.view(),
                    dst_buf.view(),
                    mask_buf.view(),
                    w_f32.len(),
                    bits,
                    group_size,
                    QatScheme::MlxAffine,
                    false,
                )?;
                batch.commit_and_wait()?;
                audit.assert_zero_syncs()?;
            }

            let mut dst_bytes = vec![0u8; w_f32.len() * 4];
            backend.read_device_bytes_at(&dst_buf, 0, &mut dst_bytes)?;
            let got: Vec<f32> = dst_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_ne_bytes(c))
                .collect();

            let mut max_err = 0.0_f32;
            for (&a, &b) in got.iter().zip(&expected) {
                max_err = max_err.max((a - b).abs());
            }
            assert_eq!(
                max_err, 0.0,
                "conformance QAT parity failed (bits={bits}, gs={group_size}): max_err={max_err}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_should_pass_conformance_qat_bit_exact_parity_cpu() -> Result<()> {
    verify_backend(&Arc::new(CpuContext::new()))
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_conformance_qat_bit_exact_parity_metal() -> Result<()> {
    verify_backend(&Arc::new(tensa_metal::MetalContext::new()?))
}
