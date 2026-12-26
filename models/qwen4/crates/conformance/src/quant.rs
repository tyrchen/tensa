//! Quantized matmul conformance: every bit width, group size, and `M` regime against the CPU
//! oracle.

use anyhow::Result;
use qwen4_rs_reference::{AffineQuant, Rng, bf16, ops};
use tensa_qwen4_backend::{CommandList, DeviceBuffer, Placement, Qwen4Backend, Qwen4Kernels};

use crate::support;

/// Conformance check
/// `should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes`.
///
/// # Errors
///
/// Returns an error when the backend's result diverges from the CPU reference.
pub fn should_match_reference_quantized_matmul_across_all_bits_groups_and_m_regimes<
    B: Qwen4Backend,
>(
    ctx: &B,
) -> Result<()> {
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x5155_414e);

    // Cover every Qwen4 bit-width {8, 6, 4, 3}, group_size {64, 128}, and all 3 kernel
    // regimes: S=1 (qmv_affine), S=3 (qmm_small_m), and S=48 (qmm_tiled).
    let cases = [
        (8_u32, 64_u32, 1_u32, 512_u32, 2048_u32),
        (6, 64, 1, 512, 2048),
        (4, 64, 1, 512, 2048),
        (3, 64, 1, 512, 2048),
        (8, 128, 1, 256, 2048),
        (8, 64, 3, 512, 2048),
        (6, 64, 3, 512, 2048),
        (4, 64, 3, 512, 2048),
        (3, 64, 3, 512, 2048),
        (8, 64, 48, 320, 1024),
        (6, 64, 48, 320, 1024),
        (4, 64, 48, 320, 1024),
        (3, 64, 48, 320, 1024),
        (8, 128, 37, 260, 512), // non-multiple M and N bounds check!
    ];

    for (bits, group_size, m, n, k) in cases {
        let (mu, nu, ku) = (m as usize, n as usize, k as usize);
        let x = rng.normal(mu * ku, 0.25);
        let q = AffineQuant::quantize(&rng.normal(nu * ku, 0.1), nu, ku, bits, group_size)?;
        let y_ref = ops::quantized_matmul_nt(&x, mu, &q)?;

        let w = support::upload_quant(ctx, &q)?;
        let x_buf = support::bf16_buffer(ctx, &x)?;
        let y_buf = ctx.alloc_buffer(mu * nu * 2, Placement::Host)?;

        let mut batch = ctx.begin_batch()?;
        pipes.qmv_or_qmm(&mut batch, x_buf.view(), w.as_view(), y_buf.view(), m)?;
        batch.commit_and_wait()?;

        let max_diff = bf16::max_abs_diff(&y_buf.to_vec::<u16>()?, &y_ref);
        assert!(
            max_diff < 5e-2,
            "parity mismatch bits={bits} g={group_size} M={m} N={n} K={k}: max_abs_diff={max_diff}"
        );
    }
    Ok(())
}

/// Conformance check `should_replay_recurring_batch_with_new_inputs_and_bindings`.
///
/// Submits the same concurrent batch shape (two independent chains of quantized matvecs with a
/// barrier after every layer) several times, changing both the input values and the bound
/// intermediate buffers between submissions, so backends that cache and replay recurring
/// batches (CUDA graphs) must honour new parameters and barrier dependencies on every replay.
///
/// # Errors
///
/// Returns an error when any submission diverges from the CPU reference.
pub fn should_replay_recurring_batch_with_new_inputs_and_bindings<B: Qwen4Backend>(
    ctx: &B,
) -> Result<()> {
    const LAYERS: usize = 6;
    const CHAINS: usize = 2;
    const DIM: usize = 512;
    const SUBMISSIONS: usize = 4;
    let pipes = Qwen4Kernels::load(ctx)?;
    let mut rng = Rng::new(0x4752_4150);
    // Weight scale ~ 1/sqrt(DIM) keeps the activations O(1) through the chain.
    let quants = (0..LAYERS)
        .map(|_| AffineQuant::quantize(&rng.normal(DIM * DIM, 0.045), DIM, DIM, 4, 64))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let weights = quants
        .iter()
        .map(|q| support::upload_quant(ctx, q))
        .collect::<Result<Vec<_>>>()?;
    // Two sets of per-layer activation buffers, alternated between submissions.
    let alloc_set = || -> Result<Vec<Vec<B::Buffer>>> {
        (0..CHAINS)
            .map(|_| {
                (0..=LAYERS)
                    .map(|_| Ok(ctx.alloc_buffer(DIM * 2, Placement::Host)?))
                    .collect()
            })
            .collect()
    };
    let mut sets = [alloc_set()?, alloc_set()?];

    for submission in 0..SUBMISSIONS {
        let set = &mut sets[submission % 2];
        let mut expected = Vec::with_capacity(CHAINS);
        for chain in set.iter_mut() {
            let mut x = rng.normal(DIM, 0.5);
            bf16::round_slice(&mut x);
            chain[0].write_slice(&bf16::to_bits(&x))?;
            for q in &quants {
                x = ops::quantized_matmul_nt(&x, 1, q)?;
                bf16::round_slice(&mut x);
            }
            expected.push(x);
        }

        let mut batch = ctx.begin_concurrent_batch(false)?;
        for layer in 0..LAYERS {
            for chain in set.iter() {
                pipes.qmv_or_qmm(
                    &mut batch,
                    chain[layer].view(),
                    weights[layer].as_view(),
                    chain[layer + 1].view(),
                    1,
                )?;
            }
            batch.barrier()?;
        }
        batch.commit_and_wait()?;

        for (chain, want) in set.iter().zip(&expected) {
            let got = chain[LAYERS].to_vec::<u16>()?;
            let max_diff = bf16::max_abs_diff(&got, want);
            assert!(
                max_diff < 5e-2,
                "recurring batch submission {submission} diverged: max_abs_diff={max_diff}"
            );
        }
    }
    Ok(())
}
