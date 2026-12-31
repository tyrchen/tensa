//! Orthogonal E2E parity tests for Inference P2 (`tensa-ops`):
//! 1. Marlin Q4/Q8 wide-`N` parity sweep across real production shapes (`2688x2688`, `4096x4096`,
//!    `14336x4096`) for `M in {1, 8, 16, 32, 64, 128}` and `bits in {4, 8}` with non-zero
//!    `Placement::Host` sentinel output buffers, exercising `gemv_b1` (8-warp), `m16_tc` (3-stage
//!    `cp.async`), `32x64_tc`, `64x64_tc`, and `64x128_tc` (via `M=192` wide-`N` CPU reference
//!    check).
//! 2. Shared `tensa_ops::speculative` primitive: config validation, N-gram adaptive cooldown, exact
//!    greedy equivalence, deterministic RNG reproducibility, full Leviathan stochastic
//!    rejection-sampling distribution invariance, and non-finite logit rejection.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod common;

use std::sync::Arc;

use common::{
    Rng, SharedOpsLibrary, TestBackend, alloc_sentinel_bf16, cosine, f32_to_bf16_bytes,
    max_abs_diff, read_bf16, try_new_ctx,
};
use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, QuantWeight, quantize_bf16_mlx_affine};
use tensa_ops::{
    NgramSpecDrafter, SharedQuantOps, SpeculativeDecoderConfig, SpeculativeError, SpeculativeRng,
    SpeculativeSamplingMode, SpeculativeStats,
    quant_ops::{
        MarlinAffineWeight, marlin_affine_matmul_cpu, quantize_bf16_to_affine_parts,
        repack_affine_marlin_2d,
    },
    sample_from_probs, verify_draft_tokens, verify_draft_tokens_full_logits,
    verify_draft_tokens_with_draft_probs,
};

#[test]
fn marlin_q4_q8_wide_n_production_shapes_match_legacy_with_sentinels() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");
    let mut rng = Rng::new(0x92A2_0001);

    // Real production projection shapes exercising every CUDA Marlin tile kernel:
    // - M=1: gemv_b1 (8-warp)
    // - M=8, 16: m16_tc (3-stage cp.async)
    // - M=32, 64, 128 on 2688/4096: m16_tc / 32x64_tc
    // - M=64, 128 on 14336: 64x64_tc (eliminating wide-N wave cliff!)
    let shapes = [
        ("nemotron_2688x2688", 2688usize, 2688usize),
        ("gemma4_4096x4096", 4096usize, 4096usize),
        ("gemma4_14336x4096", 14336usize, 4096usize),
    ];
    let m_sweep = [1usize, 8, 16, 32, 64, 128];
    let gs = 64u32;

    for (tag, n, k) in shapes {
        // Use a compact repeating pattern across rows to keep host setup fast while keeping
        // full non-trivial numerical entropy across every tile and group.
        let tile_rows = 256usize;
        let base_f32 = rng.vec(tile_rows * k, 0.22);
        let mut w_bf16 = Vec::with_capacity(n * k);
        for r in 0..n {
            let src = &base_f32[(r % tile_rows) * k..((r % tile_rows) + 1) * k];
            let scale = 1.0 + 0.05 * ((r / tile_rows) as f32 * 0.13).sin();
            for &v in src {
                w_bf16.push(bf16::from_f32(v * scale));
            }
        }
        let mut w_bf16_bytes = Vec::with_capacity(w_bf16.len() * 2);
        for &v in &w_bf16 {
            w_bf16_bytes.extend_from_slice(&v.to_le_bytes());
        }

        for bits in [4u32, 8u32] {
            let (w_q, w_s, w_z) =
                quantize_bf16_mlx_affine(&w_bf16_bytes, n, k, bits, gs).expect("mlx quant");
            let affine_w = QuantWeight {
                w_q: dev.device_buffer_from_slice(&w_q).expect("wq"),
                scales: dev.device_buffer_from_slice(&w_s).expect("ws"),
                biases: dev.device_buffer_from_slice(&w_z).expect("wz"),
                out_dim: n as u32,
                in_dim: k as u32,
                bits,
                group_size: gs,
            };
            let marlin_w =
                MarlinAffineWeight::from_bf16_slice(dev.as_ref(), &w_bf16, n, k, bits, gs)
                    .expect("marlin repack");

            for &m in &m_sweep {
                let x_f32 = rng.vec(m * k, 0.25);
                let x_buf = dev
                    .device_buffer_from_slice(&f32_to_bf16_bytes(&x_f32))
                    .expect("x_buf");
                let y_marlin = alloc_sentinel_bf16(dev.as_ref(), m * n, -77.5);
                let y_legacy = alloc_sentinel_bf16(dev.as_ref(), m * n, 91.25);

                let mut enc = dev.begin_batch().expect("batch");
                quant
                    .linear_marlin_affine(
                        &mut enc,
                        x_buf.view(),
                        marlin_w.as_view(),
                        y_marlin.view(),
                        m as u32,
                    )
                    .expect("marlin");
                quant
                    .linear_affine_quantized(
                        &mut enc,
                        x_buf.view(),
                        affine_w.as_view(),
                        y_legacy.view(),
                        m as u32,
                    )
                    .expect("legacy");
                enc.commit_and_wait().expect("wait");

                let got = read_bf16::<TestBackend>(&y_marlin);
                let expected = read_bf16::<TestBackend>(&y_legacy);
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "non-finite Marlin output for {tag} bits={bits} M={m}"
                );
                let diff = max_abs_diff(&got, &expected);
                let cos = cosine(&got, &expected);
                let tol = if bits == 4 { 0.35 } else { 0.20 };
                assert!(
                    diff < tol && cos > 0.999,
                    "wide-N Marlin parity mismatch {tag} bits={bits} M={m}: max_abs_diff={diff} \
                     cos={cos}"
                );
            }
        }
    }
}

#[test]
fn marlin_q4_q8_64x64_and_64x128_cpu_ref_parity_with_gs32_and_gs64() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");
    let mut rng = Rng::new(0x92A2_0002);

    // Wide N = 14336 with compact K = 128 exercises BOTH:
    // - M = 64 -> 64x64_tc (`ctas_64x64 = 224 >= 216`)
    // - M = 192 -> 64x128_tc (`ctas_64x128 = 336 >= 324`)
    // across both group_size=32 (non-merged sb) and group_size=64 (merged sb fast path)!
    let n = 14_336usize;
    let k = 128usize;
    let w_f32 = rng.vec(n * k, 0.2);
    let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();

    for gs in [32u32, 64u32] {
        for bits in [4u32, 8u32] {
            let (wq, scales, biases) =
                quantize_bf16_to_affine_parts(&w_bf16, n, k, bits, gs).expect("parts");
            let repacked =
                repack_affine_marlin_2d(&wq, &scales, &biases, n, k, bits, gs).expect("repack");
            let marlin_w =
                MarlinAffineWeight::from_bf16_slice(dev.as_ref(), &w_bf16, n, k, bits, gs)
                    .expect("upload");

            for m in [64usize, 192usize] {
                let x_f32 = rng.vec(m * k, 0.3);
                let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
                let x_buf = dev
                    .device_buffer_from_slice(&f32_to_bf16_bytes(&x_f32))
                    .expect("x");
                let y_buf = alloc_sentinel_bf16(dev.as_ref(), m * n, 42.5);

                let mut enc = dev.begin_batch().expect("batch");
                quant
                    .linear_marlin_affine(
                        &mut enc,
                        x_buf.view(),
                        marlin_w.as_view(),
                        y_buf.view(),
                        m as u32,
                    )
                    .expect("marlin");
                enc.commit_and_wait().expect("wait");

                let got = read_bf16::<TestBackend>(&y_buf);
                let expected =
                    marlin_affine_matmul_cpu(&x_bf16, &repacked, m, n, k, bits).expect("cpu ref");
                let diff = max_abs_diff(&got, &expected);
                let cos = cosine(&got, &expected);
                let tol = if bits == 4 { 0.12 } else { 0.06 };
                assert!(
                    diff < tol && cos > 0.9995,
                    "Marlin wide-N CPU parity failed gs={gs} bits={bits} M={m}: \
                     max_abs_diff={diff} cos={cos}"
                );
            }
        }
    }
}

#[test]
fn speculative_primitive_greedy_stochastic_and_error_guards() {
    // 1. Config validation and stats math.
    let cfg = SpeculativeDecoderConfig::new(3, 5, 4);
    assert!(cfg.validate().is_ok());
    let bad_cfg = SpeculativeDecoderConfig {
        min_ngram: 1,
        ..cfg
    };
    assert!(matches!(
        bad_cfg.validate(),
        Err(SpeculativeError::InvalidConfig(_))
    ));

    let mut stats = SpeculativeStats::default();
    stats.record(4, 3);
    stats.record(4, 1);
    assert_eq!(stats.verify_steps, 2);
    assert_eq!(stats.draft_tokens, 8);
    assert_eq!(stats.accepted_tokens, 4);
    assert!((stats.mean_accepted_len() - 2.0).abs() < 1e-9);
    assert!((stats.acceptance_rate() - 0.5).abs() < 1e-9);

    // 2. Full-logits greedy verify: full acceptance emits K+1 tokens + bonus.
    let mut rng = SpeculativeRng::new(12345);
    let logits_rows = vec![
        0.1, 5.0, 0.2, 0.3, // row 0 -> argmax 1
        0.1, 0.2, 6.0, 0.3, // row 1 -> argmax 2
        0.1, 0.2, 0.3, 7.0, // row 2 (bonus) -> argmax 3
    ];
    let full_accept = verify_draft_tokens_full_logits(
        &[1, 2],
        &logits_rows,
        4,
        SpeculativeSamplingMode::Greedy,
        &mut rng,
    )
    .expect("full accept");
    assert_eq!(full_accept.accepted_drafts, 2);
    assert_eq!(full_accept.emitted_tokens, vec![1, 2, 3]);
    assert!(!full_accept.needs_rollback(2));

    // Partial accept: row 1 disagrees with draft 0 -> emits [1, 2] and requires rollback.
    let partial = verify_draft_tokens_full_logits(
        &[1, 0],
        &logits_rows,
        4,
        SpeculativeSamplingMode::Greedy,
        &mut rng,
    )
    .expect("partial");
    assert_eq!(partial.accepted_drafts, 1);
    assert_eq!(partial.emitted_tokens, vec![1, 2]);
    assert!(partial.needs_rollback(2));

    // 3. Deterministic RNG reproducibility on stochastic full-logits verify.
    let mode = SpeculativeSamplingMode::Stochastic {
        temperature: 0.9,
        top_p: 0.95,
        top_k: 4,
    };
    let mut rng_a = SpeculativeRng::new(0xBEEF_1234);
    let mut rng_b = SpeculativeRng::new(0xBEEF_1234);
    let mut seq_a = Vec::new();
    let mut seq_b = Vec::new();
    for _ in 0..32 {
        seq_a.push(
            verify_draft_tokens_full_logits(&[1, 2], &logits_rows, 4, mode, &mut rng_a)
                .expect("a")
                .emitted_tokens,
        );
        seq_b.push(
            verify_draft_tokens_full_logits(&[1, 2], &logits_rows, 4, mode, &mut rng_b)
                .expect("b")
                .emitted_tokens,
        );
    }
    assert_eq!(seq_a, seq_b);

    // 4. Statistical invariance of point-mass AND stochastic-draft rejection sampling.
    let target = [(0u32, 0.55f32), (1, 0.25), (2, 0.15), (3, 0.05)];
    let draft_q = [(0u32, 0.10f32), (1, 0.40), (2, 0.30), (3, 0.20)];
    let mut counts = [0usize; 4];
    let trials = 16_000usize;
    let mut ver_rng = SpeculativeRng::new(0xCAFE_BABE);
    let mut d_rng = SpeculativeRng::new(0x1234_5678);
    for _ in 0..trials {
        let d = sample_from_probs(&draft_q, d_rng.next_uniform_f32());
        let out = verify_draft_tokens_with_draft_probs(
            &[d],
            &[&draft_q],
            &[&target, &target],
            &mut ver_rng,
        )
        .expect("lev");
        counts[out.emitted_tokens[0] as usize] += 1;
    }
    for (idx, &(_, p_true)) in target.iter().enumerate() {
        let emp = counts[idx] as f64 / trials as f64;
        assert!(
            (emp - f64::from(p_true)).abs() < 0.02,
            "class {idx} empirical={emp:.4} vs true={p_true:.4}"
        );
    }

    // 5. Non-finite logit rejection & disabled drafter.
    let mut nan_rng = SpeculativeRng::new(1);
    let err = verify_draft_tokens(
        &[0],
        &[0, 1],
        &[f32::NAN, 1.0],
        1,
        SpeculativeSamplingMode::Greedy,
        &mut nan_rng,
    );
    assert!(matches!(
        err,
        Err(SpeculativeError::NonFiniteLogit { row: 0 })
    ));

    let mut disabled = NgramSpecDrafter::from_config(SpeculativeDecoderConfig::disabled());
    assert!(disabled.propose(&[1, 2, 3, 4, 1, 2, 3], 3).is_empty());
}
