//! Conformance checks for the backend-neutral weight transforms, loader, and scratch arena.
#![allow(
    clippy::disallowed_methods,
    reason = "synchronous std::fs fixture setup in tests; no async runtime here"
)]

use anyhow::Result;
use qwen4_rs_reference::{AffineQuant, Rng, ops};
use tensa_qwen4_backend::{
    ARENA_ALIGN, BackendError, CommandList, DeviceBuffer, Placement, QuantWeight, Qwen4Backend,
    Qwen4Kernels, Qwen4QuantExt, Qwen4WeightsExt, SafetensorsRepo, ScratchArena,
};

use crate::support;

/// Conformance check `should_reject_zero_group_size_and_overflow_in_slice_rows_view`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_reject_zero_group_size_and_overflow_in_slice_rows_view<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let make_weight = |out_dim, in_dim, bits, group_size| -> Result<QuantWeight<B>> {
        Ok(QuantWeight {
            w_q: ctx.alloc_buffer(64, Placement::Host)?,
            scales: ctx.alloc_buffer(64, Placement::Host)?,
            biases: ctx.alloc_buffer(64, Placement::Host)?,
            out_dim,
            in_dim,
            bits,
            group_size,
        })
    };

    let zero_group = make_weight(16, 64, 4, 0)?;
    assert!(matches!(
        zero_group.slice_rows_view(4),
        Err(BackendError::InvalidArgs {
            kernel: "QuantWeight::slice_rows_view",
            ..
        })
    ));

    let weight_overflow = make_weight(u32::MAX, u32::MAX, 8, 64)?;
    assert!(matches!(
        weight_overflow.slice_rows_view(u32::MAX),
        Err(BackendError::InvalidArgs {
            kernel: "QuantWeight::slice_rows_view",
            ..
        })
    ));

    let scale_bias_overflow = make_weight(u32::MAX, u32::MAX, 1, 1)?;
    assert!(matches!(
        scale_bias_overflow.slice_rows_view(u32::MAX),
        Err(BackendError::InvalidArgs {
            kernel: "QuantWeight::slice_rows_view",
            ..
        })
    ));

    assert!(matches!(
        zero_group.requantize_rows(ctx, &pipes, 4, 4),
        Err(BackendError::InvalidArgs {
            kernel: "requantize_affine_g64",
            ..
        })
    ));
    assert!(matches!(
        zero_group.compact_rows(ctx, &[0]),
        Err(BackendError::InvalidArgs {
            kernel: "QuantWeight::compact_rows",
            ..
        })
    ));

    let dir = std::env::temp_dir().join(format!("qwen4-empty-repo-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let header = br#"{"__metadata__":{}}"#;
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend_from_slice(header);
    std::fs::write(dir.join("model.safetensors"), shard)?;
    let repo = SafetensorsRepo::open(&dir)?;
    std::fs::remove_dir_all(&dir)?;
    assert!(repo.is_empty());
    assert!(matches!(
        repo.load_concat_ple_requantized_3bit(ctx, &pipes, &[], 128, 4, 0),
        Err(BackendError::InvalidArgs {
            kernel: "load_concat_ple_requantized_3bit",
            ..
        })
    ));
    Ok(())
}

/// Conformance check `should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_requantize_8bit_to_6bit_4bit_3bit_on_gpu_accurately<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let (n, k) = (256_u32, 1024_u32);

    let mut rng = Rng::new(0x5245_5155);
    let (nu, ku) = (n as usize, k as usize);
    let q8 = AffineQuant::quantize(&rng.normal(nu * ku, 0.1), nu, ku, 8, 64)?;
    let x = rng.normal(ku, 0.25);
    let y_ref = ops::quantized_matmul_nt(&x, 1, &q8)?;

    let w8 = support::upload_quant(ctx, &q8)?;
    let x_buf = support::bf16_buffer(ctx, &x)?;
    let y_buf = ctx.alloc_buffer(nu * 2, Placement::Host)?;

    for (target_bits, tol) in [(6_u32, 0.15_f32), (4_u32, 0.5_f32), (3_u32, 1.0_f32)] {
        let wt = w8.requantize(ctx, &pipes, target_bits)?;
        let mut batch = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut batch, x_buf.view(), wt.as_view(), y_buf.view(), 1)?;
        batch.commit_and_wait()?;
        let got = support::read_bf16::<B>(&y_buf)?;
        // Cosine similarity should stay very high (> 0.999 for 6b, > 0.99 for 4b, > 0.97 for
        // 3b).
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut max_d = 0.0_f32;
        for (&g, &r) in got.iter().zip(y_ref.iter()) {
            dot += f64::from(g) * f64::from(r);
            na += f64::from(g) * f64::from(g);
            nb += f64::from(r) * f64::from(r);
            max_d = max_d.max((g - r).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let min_cos = match target_bits {
            6 => 0.999,
            4 => 0.99,
            _ => 0.96,
        };
        assert!(
            cos >= min_cos && max_d < tol,
            "requantize {target_bits}b failed: cos={cos:.6}, max_d={max_d:.4}"
        );
    }
    Ok(())
}

/// Conformance check `should_return_allocation_error_on_arena_new_and_reserve_overflow`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_return_allocation_error_on_arena_new_and_reserve_overflow<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    let new_overflow = ScratchArena::new(ctx, usize::MAX, Placement::Host);
    assert!(matches!(new_overflow, Err(BackendError::Allocation(_))));

    let mut arena = ScratchArena::new(ctx, 1024, Placement::Host)?;
    assert!(matches!(
        arena.reserve(usize::MAX),
        Err(BackendError::Allocation(_))
    ));

    arena.rewind_to(usize::MAX);
    assert!(matches!(
        arena.reserve(16),
        Err(BackendError::Allocation(_))
    ));

    arena.rewind_to(usize::MAX - (ARENA_ALIGN - 1));
    assert!(matches!(
        arena.reserve(16),
        Err(BackendError::Allocation(_))
    ));
    Ok(())
}
