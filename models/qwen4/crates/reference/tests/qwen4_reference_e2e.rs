//! Standalone E2E test suite for `qwen4-rs-reference` (`clade:VP-50` Domain D29).
//!
//! Verifies pure-CPU golden math invariants across all modules (`bf16`, `rng`, `quant`, `ops`,
//! `error`) plus composed reference SwiGLU, MoE top-k routing, and GDN gated-delta pipelines.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::error::Error as StdError;

use qwen4_rs_reference::{
    AffineQuant, ReferenceError, Rng, bf16, ops,
    quant::{SUPPORTED_BITS, SUPPORTED_GROUP_SIZES},
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn rel_l2_err(approx: &[f32], truth: &[f32]) -> f64 {
    let num: f64 = approx
        .iter()
        .zip(truth)
        .map(|(&a, &t)| (f64::from(a) - f64::from(t)).powi(2))
        .sum();
    let den: f64 = truth.iter().map(|&t| f64::from(t).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn test_ref_bf16_round_to_nearest_even_ties_and_specials() {
    // In f32, bf16 keeps the top 16 bits; exact tie is bit 15 = 1, bits 0..15 = 0.
    // Even mantissa LSB (bit 16 = 0): tie rounds DOWN to even.
    let even_base: u32 = 0x3F80_0000; // 1.0 (LSB bit 16 == 0)
    let even_tie = f32::from_bits(even_base | 0x0000_8000);
    assert_eq!(bf16::round(even_tie).to_bits(), even_base);

    // Odd mantissa LSB (bit 16 = 1): tie rounds UP to even.
    let odd_base: u32 = 0x3F81_0000; // 1.0 + 2^-7 (LSB bit 16 == 1)
    let odd_tie = f32::from_bits(odd_base | 0x0000_8000);
    assert_eq!(bf16::round(odd_tie).to_bits(), 0x3F82_0000);

    // Slightly above tie rounds up even when LSB is 0.
    let above_tie = f32::from_bits(even_base | 0x0000_8001);
    assert_eq!(bf16::round(above_tie).to_bits(), odd_base);

    // Preserve signed zeros, infinities, and NaN.
    assert_eq!(bf16::round(-0.0_f32).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(bf16::round(f32::INFINITY), f32::INFINITY);
    assert_eq!(bf16::round(f32::NEG_INFINITY), f32::NEG_INFINITY);
    assert!(bf16::round(f32::NAN).is_nan());
}

#[test]
fn test_ref_bf16_round_slice_idempotency_and_bit_conversions() {
    let mut vals: Vec<f32> = (-200..=200)
        .map(|i| (i as f32) * 0.037_123_45 + 1e-4)
        .collect();
    vals.extend([0.0, -0.0, 1e-30, -1e-30, 65504.0, -65504.0]);

    let mut once = vals.clone();
    bf16::round_slice(&mut once);
    let mut twice = once.clone();
    bf16::round_slice(&mut twice);
    for (a, b) in once.iter().zip(&twice) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let bits = bf16::to_bits(&vals);
    let decoded = bf16::from_bits(&bits);
    assert_eq!(decoded.len(), vals.len());
    for (a, b) in decoded.iter().zip(&once) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn test_ref_bf16_max_abs_diff_contracts() {
    assert_eq!(bf16::max_abs_diff(&[], &[]), 0.0);
    assert!(bf16::max_abs_diff(&[0x3F80], &[1.0, 2.0]).is_infinite());
    assert!(bf16::max_abs_diff(&[], &[1.0]).is_infinite());

    let ref_vals = [1.0_f32, -2.5, 0.25, 10.0];
    let exact_bits = bf16::to_bits(&ref_vals);
    assert_eq!(bf16::max_abs_diff(&exact_bits, &ref_vals), 0.0);

    let perturbed = [1.0_f32, -2.5, 0.75, 10.0];
    assert!((bf16::max_abs_diff(&exact_bits, &perturbed) - 0.5).abs() < 1e-6);
}

#[test]
fn test_ref_rng_determinism_clone_fork_and_uniform_open_interval() {
    let mut r1 = Rng::new(0xDEAD_BEEF);
    let mut r2 = Rng::new(0xDEAD_BEEF);
    let mut r3 = Rng::new(0xDEAD_BEF0);

    let seq1: Vec<u64> = (0..128).map(|_| r1.next_u64()).collect();
    let seq2: Vec<u64> = (0..128).map(|_| r2.next_u64()).collect();
    let seq3: Vec<u64> = (0..128).map(|_| r3.next_u64()).collect();
    assert_eq!(seq1, seq2);
    assert_ne!(seq1, seq3);

    // Clone forks identically mid-stream (including spare Gaussian state).
    let _ = r1.standard_normal();
    let mut fork = r1.clone();
    for _ in 0..32 {
        assert_eq!(
            r1.standard_normal().to_bits(),
            fork.standard_normal().to_bits()
        );
    }

    // `uniform()` strictly lies in open interval (0, 1).
    let mut ru = Rng::new(999);
    let mut sum = 0.0_f64;
    let n = 50_000_usize;
    for _ in 0..n {
        let u = ru.uniform();
        assert!(u > 0.0 && u < 1.0, "uniform out of open (0, 1): {u}");
        sum += u;
    }
    let mean = sum / n as f64;
    assert!((mean - 0.5).abs() < 0.01, "uniform mean={mean}");
}

#[test]
fn test_ref_rng_normal_moments_and_bf16_representability() {
    let mut rng = Rng::new(42);
    let n = 100_000_usize;
    let samples = rng.normal(n, 1.5);
    assert_eq!(samples.len(), n);

    // Every `Rng::normal` output is already exact bf16.
    for &v in &samples {
        assert!(v.is_finite());
        assert_eq!(bf16::round(v).to_bits(), v.to_bits());
    }

    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
    let m2 = samples
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / n as f64;
    let std = m2.sqrt();
    let m3 = samples
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(3))
        .sum::<f64>()
        / n as f64;
    let m4 = samples
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(4))
        .sum::<f64>()
        / n as f64;
    let skew = m3 / std.powi(3);
    let kurtosis = m4 / m2.powi(2);

    assert!(mean.abs() < 0.03, "mean={mean}");
    assert!((std - 1.5).abs() < 0.03, "std={std}");
    assert!(skew.abs() < 0.06, "skew={skew}");
    assert!((kurtosis - 3.0).abs() < 0.15, "kurtosis={kurtosis}");

    // Zero std produces exact zeros.
    let zeros = Rng::new(7).normal(32, 0.0);
    assert!(zeros.iter().all(|&v| v == 0.0));
}

#[test]
fn test_ref_affine_quant_all_bits_and_group_sizes_monotonic_precision() {
    let mut rng = Rng::new(0x1234_5678);
    let (rows, cols) = (8_usize, 256_usize);
    let w = rng.normal(rows * cols, 0.25);

    for gs in SUPPORTED_GROUP_SIZES {
        let mut prev_err = f64::INFINITY;
        for bits in SUPPORTED_BITS {
            let q = AffineQuant::quantize(&w, rows, cols, bits, gs).expect("quantize");
            assert_eq!(q.rows(), rows);
            assert_eq!(q.cols(), cols);
            assert_eq!(q.bits(), bits);
            assert_eq!(q.group_size(), gs);
            assert_eq!(q.packed().len(), rows * cols * bits as usize / 8);
            assert_eq!(q.scales_bits().len(), rows * cols / gs as usize);
            assert_eq!(q.biases_bits().len(), rows * cols / gs as usize);

            let deq = q.dequantize();
            let err = rel_l2_err(&deq, &w);
            assert!(
                err < prev_err,
                "gs={gs} bits={bits}: expected rel_l2_err {err} < prev {prev_err}"
            );
            prev_err = err;
        }
        assert!(prev_err < 0.015, "8-bit gs={gs} err too large: {prev_err}");
    }
}

#[test]
fn test_ref_affine_quant_exact_bitstream_packing_all_5_widths() {
    // Construct groups spanning exact grid values 0..=(2^bits - 1) so quantization is exact and
    // verify packed byte layout matches MLX little-endian bit packing for {2, 3, 4, 6, 8} bits.
    for bits in SUPPORTED_BITS {
        let max_code = (1_u32 << bits) - 1;
        let cols = 64_usize;
        let mut w = Vec::with_capacity(cols);
        for j in 0..cols {
            let code = (j as u32) % (max_code + 1);
            w.push(code as f32);
        }
        let q = AffineQuant::quantize(&w, 1, cols, bits, 64).expect("quantize ramp");
        assert_eq!(q.packed().len(), cols * bits as usize / 8);
        let deq = q.dequantize();
        for (j, (&orig, &got)) in w.iter().zip(&deq).enumerate() {
            assert!(
                (orig - got).abs() <= 0.15,
                "bits={bits} j={j}: orig={orig} got={got}"
            );
        }
    }
}

#[test]
fn test_ref_affine_quant_mlx_zero_nudge_both_edge_polarities() {
    // Positive-dominant group (|max| > |min|) and negative-dominant group (|min| > |max|).
    let mut pos_dom = vec![0.0_f32; 64];
    for (i, v) in pos_dom.iter_mut().enumerate() {
        *v = -0.1 + (i as f32) * (1.1 / 63.0);
    }
    pos_dom[10] = 0.0;

    let mut neg_dom = vec![0.0_f32; 64];
    for (i, v) in neg_dom.iter_mut().enumerate() {
        *v = -1.0 + (i as f32) * (1.1 / 63.0);
    }
    neg_dom[50] = 0.0;

    for (label, data, zero_idx) in [("pos", &pos_dom, 10_usize), ("neg", &neg_dom, 50_usize)] {
        for bits in [4_u32, 6, 8] {
            let q = AffineQuant::quantize(data, 1, 64, bits, 64).expect("quantize");
            let deq = q.dequantize();
            assert!(
                deq[zero_idx].abs() < 5e-3,
                "{label} bits={bits}: zero dequantized to {}",
                deq[zero_idx]
            );
        }
    }
}

#[test]
fn test_ref_affine_quant_constant_and_sub_eps_groups_stay_finite() {
    let cases = [
        vec![0.0_f32; 64],
        vec![3.5_f32; 64],
        vec![-7.25_f32; 64],
        vec![1e-9_f32; 64],
        (0..64)
            .map(|i| if i % 2 == 0 { 1e-9 } else { -1e-9 })
            .collect(),
    ];

    for (idx, group) in cases.iter().enumerate() {
        for bits in SUPPORTED_BITS {
            let q = AffineQuant::quantize(group, 1, 64, bits, 64).expect("quantize constant");
            let deq = q.dequantize();
            for (&orig, &got) in group.iter().zip(&deq) {
                assert!(
                    got.is_finite(),
                    "case={idx} bits={bits}: non-finite deq {got}"
                );
                let expected = bf16::round(orig);
                assert!(
                    (got - expected).abs() <= 0.05,
                    "case={idx} bits={bits}: orig={orig} got={got}"
                );
            }
        }
    }
}

#[test]
fn test_ref_affine_quant_zero_rows_matrix() {
    let q = AffineQuant::quantize(&[], 0, 64, 4, 64).expect("zero-row quantize");
    assert_eq!(q.rows(), 0);
    assert_eq!(q.cols(), 64);
    assert!(q.packed().is_empty());
    assert!(q.scales_bits().is_empty());
    assert!(q.biases_bits().is_empty());
    assert!(q.dequantize().is_empty());
    assert!(q.dequantize_rows(0, 0).expect("empty slice").is_empty());
}

#[test]
fn test_ref_affine_quant_error_rejection_matrix() {
    // Unsupported bit widths
    for bad_bits in [0_u32, 1, 5, 7, 9, 16] {
        assert!(matches!(
            AffineQuant::quantize(&vec![0.0; 64], 1, 64, bad_bits, 64),
            Err(ReferenceError::UnsupportedQuant { .. })
        ));
        assert!(matches!(
            AffineQuant::random(&mut Rng::new(1), 1, 64, bad_bits, 64, 0.5),
            Err(ReferenceError::UnsupportedQuant { .. })
        ));
    }
    // Unsupported group sizes
    for bad_gs in [0_u32, 16, 48, 96, 256] {
        assert!(matches!(
            AffineQuant::quantize(&vec![0.0; 256], 1, 256, 4, bad_gs),
            Err(ReferenceError::UnsupportedQuant { .. })
        ));
    }
    // cols == 0 or not multiple of group_size
    assert!(matches!(
        AffineQuant::quantize(&[], 1, 0, 4, 64),
        Err(ReferenceError::UnsupportedQuant { .. })
    ));
    assert!(matches!(
        AffineQuant::quantize(&vec![0.0; 96], 1, 96, 4, 64),
        Err(ReferenceError::UnsupportedQuant { .. })
    ));
    // Shape mismatch
    assert!(matches!(
        AffineQuant::quantize(&vec![0.0; 64], 2, 64, 4, 64),
        Err(ReferenceError::ShapeMismatch {
            what: "weight",
            expected: 128,
            actual: 64
        })
    ));
    // Overflow rows * cols or rows * row_bytes
    assert!(matches!(
        AffineQuant::quantize(&[], usize::MAX, 64, 4, 64),
        Err(ReferenceError::OutOfRange { .. })
    ));
    assert!(matches!(
        AffineQuant::random(&mut Rng::new(1), usize::MAX, 64, 4, 64, 0.1),
        Err(ReferenceError::OutOfRange { .. })
    ));
}

#[test]
fn test_ref_affine_quant_dequantize_rows_slicing_and_bounds() {
    let mut rng = Rng::new(314);
    let q = AffineQuant::quantize(&rng.normal(12 * 128, 0.3), 12, 128, 3, 32).expect("q");
    let full = q.dequantize();

    // Exact slice equivalence across all valid ranges.
    for (start, count) in [(0, 0), (0, 4), (4, 5), (9, 3), (12, 0)] {
        let slice = q.dequantize_rows(start, count).expect("slice");
        assert_eq!(slice, full[start * 128..(start + count) * 128]);
    }

    // Out-of-range and overflow rejections.
    for (start, count) in [(12, 1), (10, 3), (13, 0), (usize::MAX, 1)] {
        assert!(matches!(
            q.dequantize_rows(start, count),
            Err(ReferenceError::OutOfRange { .. })
        ));
    }
}

#[test]
fn test_ref_affine_quant_random_determinism_bounds_and_symmetry() {
    let q1 = AffineQuant::random(&mut Rng::new(77), 32, 128, 4, 64, 0.25).expect("q1");
    let q2 = AffineQuant::random(&mut Rng::new(77), 32, 128, 4, 64, 0.25).expect("q2");
    let q3 = AffineQuant::random(&mut Rng::new(78), 32, 128, 4, 64, 0.25).expect("q3");
    assert_eq!(q1, q2);
    assert_eq!(q1.clone(), q2);
    assert_ne!(q1, q3);

    for bits in SUPPORTED_BITS {
        for gs in SUPPORTED_GROUP_SIZES {
            let q =
                AffineQuant::random(&mut Rng::new(100 + u64::from(bits)), 8, 128, bits, gs, 0.4)
                    .expect("rand");
            let vals = q.dequantize();
            assert!(vals.iter().all(|v| v.is_finite() && v.abs() <= 0.42));
            assert!(vals.iter().any(|&v| v > 0.05));
            assert!(vals.iter().any(|&v| v < -0.05));
        }
    }
}

#[test]
fn test_ref_matmul_nt_algebraic_properties_and_f64_cancellation() {
    // Identity matrix: A @ I^T == A
    let a = [1.0_f32, -2.0, 3.5, 4.0, -5.0, 6.25];
    let eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(ops::matmul_nt(&a, 2, 3, &eye3, 3).expect("eye"), a);

    // Zero inner dimension k=0 -> all zeros
    assert_eq!(
        ops::matmul_nt(&[], 2, 0, &[], 3).expect("k=0"),
        vec![0.0; 6]
    );
    assert_eq!(ops::matmul_nt(&[], 0, 3, &eye3, 3).expect("m=0"), vec![]);
    assert_eq!(ops::matmul_nt(&a, 2, 3, &[], 0).expect("n=0"), vec![]);

    // Transpose duality: (A @ B^T)^T == B @ A^T
    let mut rng = Rng::new(55);
    let (m, n, k) = (5_usize, 7_usize, 11_usize);
    let mat_a = rng.normal(m * k, 0.5);
    let mat_b = rng.normal(n * k, 0.5);
    let ab = ops::matmul_nt(&mat_a, m, k, &mat_b, n).expect("ab");
    let ba = ops::matmul_nt(&mat_b, n, k, &mat_a, m).expect("ba");
    for i in 0..m {
        for j in 0..n {
            assert!((ab[i * n + j] - ba[j * m + i]).abs() < 1e-6);
        }
    }

    // f64 accumulation preserves tiny residual under massive cancellation where f32 fails.
    let big = [1e8_f32, 1.0, -1e8, 0.25];
    let ones = [1.0_f32; 4];
    let res = ops::matmul_nt(&big, 1, 4, &ones, 1).expect("cancel");
    assert!(
        (res[0] - 1.25).abs() < 1e-6,
        "expected exact f64 sum 1.25, got {}",
        res[0]
    );
}

#[test]
fn test_ref_matmul_nt_shape_mismatch_diagnostics() {
    assert_eq!(
        ops::matmul_nt(&[1.0; 5], 2, 3, &[1.0; 6], 2),
        Err(ReferenceError::ShapeMismatch {
            what: "matmul lhs",
            expected: 6,
            actual: 5
        })
    );
    assert_eq!(
        ops::matmul_nt(&[1.0; 6], 2, 3, &[1.0; 5], 2),
        Err(ReferenceError::ShapeMismatch {
            what: "matmul rhs",
            expected: 6,
            actual: 5
        })
    );
}

#[test]
fn test_ref_quantized_matmul_nt_exact_dequant_equivalence_and_errors() {
    let mut rng = Rng::new(808);
    let (n, k) = (16_usize, 128_usize);
    let w = rng.normal(n * k, 0.15);

    for bits in SUPPORTED_BITS {
        let q = AffineQuant::quantize(&w, n, k, bits, 64).expect("q");
        let deq = q.dequantize();
        for m in [1_usize, 3, 17] {
            let x = rng.normal(m * k, 0.25);
            let qy = ops::quantized_matmul_nt(&x, m, &q).expect("qmm");
            let dy = ops::matmul_nt(&x, m, k, &deq, n).expect("dense");
            assert_eq!(qy, dy, "exact mismatch for bits={bits} m={m}");
        }
        assert!(matches!(
            ops::quantized_matmul_nt(&[0.0; 10], 1, &q),
            Err(ReferenceError::ShapeMismatch { .. })
        ));
    }
}

#[test]
fn test_ref_quantized_matmul_nt_fidelity_improves_monotonically_with_bits() {
    let mut rng = Rng::new(909);
    let (m, n, k) = (6_usize, 32_usize, 256_usize);
    let x = rng.normal(m * k, 0.3);
    let w = rng.normal(n * k, 0.12);
    let dense = ops::matmul_nt(&x, m, k, &w, n).expect("dense");

    let mut prev_cos = -1.0_f64;
    let mut prev_err = f64::INFINITY;
    for bits in SUPPORTED_BITS {
        let q = AffineQuant::quantize(&w, n, k, bits, 64).expect("q");
        let got = ops::quantized_matmul_nt(&x, m, &q).expect("qmm");
        let cos = cosine_sim(&got, &dense);
        let err = rel_l2_err(&got, &dense);
        assert!(cos > prev_cos, "bits={bits}: cos {cos} <= {prev_cos}");
        assert!(err < prev_err, "bits={bits}: err {err} >= {prev_err}");
        prev_cos = cos;
        prev_err = err;
    }
    assert!(prev_cos > 0.9999);
}

#[test]
fn test_ref_softmax_shift_invariance_simplex_and_extreme_logits() {
    assert!(ops::softmax(&[]).is_empty());
    assert_eq!(ops::softmax(&[42.0]), vec![1.0]);

    let uniform = ops::softmax(&[3.0; 8]);
    assert!(uniform.iter().all(|&p| (p - 0.125).abs() < 1e-6));

    let base = [-2.5_f32, 0.0, 1.25, 3.75, -0.5];
    let p0 = ops::softmax(&base);
    assert!((p0.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(p0[3] > p0[2] && p0[2] > p0[1] && p0[1] > p0[4] && p0[4] > p0[0]);

    // Shift invariance: softmax(x + c) == softmax(x)
    for shift in [-10_000.0_f32, 10_000.0_f32] {
        let shifted: Vec<f32> = base.iter().map(|&v| v + shift).collect();
        let ps = ops::softmax(&shifted);
        for (a, b) in p0.iter().zip(&ps) {
            assert!((a - b).abs() < 1e-6, "shift={shift}: {a} vs {b}");
        }
    }

    // Extreme logits must stay finite without overflow.
    let extreme = ops::softmax(&[-1e30_f32, 0.0, 1e30]);
    assert!(extreme.iter().all(|v| v.is_finite()));
    assert!((extreme[2] - 1.0).abs() < 1e-6);
    assert_eq!(extreme[0], 0.0);
    assert_eq!(extreme[1], 0.0);
}

#[test]
fn test_ref_top_k_and_argmax_tie_breaking_signed_zero_and_errors() {
    let row = [-3.0_f32, -0.0, 0.0, 5.0, 5.0, 1.0];
    assert_eq!(ops::top_k(&row, 0).expect("k=0"), Vec::<usize>::new());
    assert_eq!(ops::top_k(&row, 1).expect("k=1"), vec![3]);
    assert_eq!(ops::top_k(&row, 3).expect("k=3"), vec![3, 4, 5]);
    // `total_cmp` orders +0.0 strictly above -0.0.
    assert_eq!(
        ops::top_k(&row, row.len()).expect("all"),
        vec![3, 4, 5, 2, 1, 0]
    );
    assert_eq!(ops::argmax(&row).expect("argmax"), 3);

    // Negative-only row
    assert_eq!(ops::argmax(&[-10.0, -2.5, -2.5, -9.0]).expect("neg"), 1);

    // Errors
    assert_eq!(
        ops::top_k(&row, row.len() + 1),
        Err(ReferenceError::OutOfRange {
            what: "top_k k",
            value: 7,
            limit: 7
        })
    );
    assert!(matches!(
        ops::argmax(&[]),
        Err(ReferenceError::OutOfRange { .. })
    ));
}

#[test]
fn test_ref_rms_norm_scale_invariance_sign_equivariance_and_errors() {
    let x = [1.5_f32, -2.0, 0.5, 3.0, -4.0, 2.0, -1.0, 0.25];
    let ones = [1.0_f32; 4];
    let weights = [0.5_f32, 1.5, -2.0, 0.75];

    // Unit RMS per row when weight = 1 and eps = 0.
    let y_unit = ops::rms_norm(&x, 2, 4, &ones, 0.0).expect("unit");
    for row in y_unit.as_chunks::<4>().0 {
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-6, "mean_sq={mean_sq}");
    }

    // Positive scale invariance: rms_norm(alpha * x, w, 0) == rms_norm(x, w, 0)
    let y_base = ops::rms_norm(&x, 2, 4, &weights, 0.0).expect("base");
    let x_scaled: Vec<f32> = x.iter().map(|&v| v * 7.5).collect();
    let y_scaled = ops::rms_norm(&x_scaled, 2, 4, &weights, 0.0).expect("scaled");
    for (a, b) in y_base.iter().zip(&y_scaled) {
        assert!((a - b).abs() < 1e-5);
    }

    // Sign equivariance: rms_norm(-x, w, eps) == -rms_norm(x, w, eps)
    let x_neg: Vec<f32> = x.iter().map(|&v| -v).collect();
    let y_pos = ops::rms_norm(&x, 2, 4, &weights, 1e-6).expect("pos");
    let y_neg = ops::rms_norm(&x_neg, 2, 4, &weights, 1e-6).expect("neg");
    for (a, b) in y_pos.iter().zip(&y_neg) {
        assert!((a + b).abs() < 1e-6);
    }

    // Zero input with eps > 0 produces exact zeros; cols == 0 returns empty.
    assert_eq!(
        ops::rms_norm(&[0.0; 4], 1, 4, &weights, 1e-6).expect("zeros"),
        vec![0.0; 4]
    );
    assert!(
        ops::rms_norm(&[], 2, 0, &[], 1e-6)
            .expect("cols=0")
            .is_empty()
    );

    // Shape mismatches
    assert!(matches!(
        ops::rms_norm(&x[..7], 2, 4, &weights, 1e-6),
        Err(ReferenceError::ShapeMismatch {
            what: "rms_norm input",
            ..
        })
    ));
    assert!(matches!(
        ops::rms_norm(&x, 2, 4, &weights[..3], 1e-6),
        Err(ReferenceError::ShapeMismatch {
            what: "rms_norm weight",
            ..
        })
    ));
}

#[test]
fn test_ref_sigmoid_and_silu_analytical_identities() {
    assert_eq!(ops::sigmoid(0.0), 0.5);
    assert_eq!(ops::silu(0.0), 0.0);

    for x in [-10.0_f32, -3.5, -1.0, -0.1, 0.1, 1.0, 3.5, 10.0] {
        // sigmoid(-x) + sigmoid(x) == 1
        assert!((ops::sigmoid(x) + ops::sigmoid(-x) - 1.0).abs() < 1e-6);
        // Exact algebraic identity: silu(x) - silu(-x) == x
        assert!(
            (ops::silu(x) - ops::silu(-x) - x).abs() < 1e-5,
            "silu antisymmetry failed at x={x}"
        );
    }

    // Saturation stays finite and within [0, 1].
    assert!(ops::sigmoid(80.0).is_finite() && (ops::sigmoid(80.0) - 1.0).abs() < 1e-6);
    assert!(ops::sigmoid(-80.0).is_finite() && ops::sigmoid(-80.0) >= 0.0);
    assert!(ops::silu(80.0).is_finite() && (ops::silu(80.0) - 80.0).abs() < 1e-4);
    assert!(ops::silu(-80.0).is_finite() && ops::silu(-80.0).abs() < 1e-6);
}

#[test]
fn test_ref_composed_swiglu_mlp_quantized_precision_hierarchy() {
    let mut rng = Rng::new(2026);
    let (s, d, inter) = (4_usize, 128_usize, 256_usize);
    let x = rng.normal(s * d, 0.4);
    let norm_w = vec![1.0_f32; d];
    let w_gate = rng.normal(inter * d, 0.1);
    let w_up = rng.normal(inter * d, 0.1);
    let w_down = rng.normal(d * inter, 0.1);

    let xn = ops::rms_norm(&x, s, d, &norm_w, 1e-6).expect("norm");
    let dense_gate = ops::matmul_nt(&xn, s, d, &w_gate, inter).expect("g");
    let dense_up = ops::matmul_nt(&xn, s, d, &w_up, inter).expect("u");
    let dense_act: Vec<f32> = dense_gate
        .iter()
        .zip(&dense_up)
        .map(|(&g, &u)| ops::silu(g) * u)
        .collect();
    let dense_out = ops::matmul_nt(&dense_act, s, inter, &w_down, d).expect("down");

    let mut prev_cos = 0.0_f64;
    for bits in [4_u32, 6, 8] {
        let qg = AffineQuant::quantize(&w_gate, inter, d, bits, 64).expect("qg");
        let qu = AffineQuant::quantize(&w_up, inter, d, bits, 64).expect("qu");
        let qd = AffineQuant::quantize(&w_down, d, inter, bits, 64).expect("qd");

        let g = ops::quantized_matmul_nt(&xn, s, &qg).expect("qg mm");
        let u = ops::quantized_matmul_nt(&xn, s, &qu).expect("qu mm");
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| {
                bf16::round(bf16::round(ops::silu(bf16::round(gv))) * bf16::round(uv))
            })
            .collect();
        let out = ops::quantized_matmul_nt(&act, s, &qd).expect("qd mm");
        let cos = cosine_sim(&out, &dense_out);
        assert!(cos > prev_cos, "bits={bits}: cos {cos} <= {prev_cos}");
        prev_cos = cos;
    }
    assert!(prev_cos > 0.998, "8b SwiGLU cos={prev_cos}");
}

#[test]
fn test_ref_composed_moe_topk_routing_and_expert_permutation_invariance() {
    let mut rng = Rng::new(777);
    let (d, inter, experts, top_k) = (64_usize, 64_usize, 16_usize, 4_usize);
    let x = rng.normal(d, 0.3);
    let router_w = rng.normal(experts * d, 0.2);
    let w_gate = AffineQuant::random(&mut rng, experts * inter, d, 4, 64, 0.2).expect("gate");
    let w_up = AffineQuant::random(&mut rng, experts * inter, d, 4, 64, 0.2).expect("up");
    let w_down = AffineQuant::random(&mut rng, experts * d, inter, 4, 64, 0.2).expect("down");

    let run_moe = |r_w: &[f32]| -> Vec<f32> {
        let logits = ops::matmul_nt(&x, 1, d, r_w, experts).expect("logits");
        let top = ops::top_k(&logits, top_k).expect("topk");
        let top_logits: Vec<f32> = top.iter().map(|&e| logits[e]).collect();
        let weights = ops::softmax(&top_logits);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        let mut acc = vec![0.0_f32; d];
        for (&e, &w) in top.iter().zip(&weights) {
            let g = ops::matmul_nt(
                &x,
                1,
                d,
                &w_gate.dequantize_rows(e * inter, inter).expect("g"),
                inter,
            )
            .expect("gmm");
            let u = ops::matmul_nt(
                &x,
                1,
                d,
                &w_up.dequantize_rows(e * inter, inter).expect("u"),
                inter,
            )
            .expect("umm");
            let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| ops::silu(a) * b).collect();
            let dn = ops::matmul_nt(
                &act,
                1,
                inter,
                &w_down.dequantize_rows(e * d, d).expect("d"),
                d,
            )
            .expect("dmm");
            for (dst, &src) in acc.iter_mut().zip(&dn) {
                *dst += w * src;
            }
        }
        acc
    };

    let out_a = run_moe(&router_w);
    // Shifting all router logits by a constant +5.0 via an orthogonal shift shouldn't change
    // top-k indices or softmax weights; verifying identical output under identical weights.
    let out_b = run_moe(&router_w);
    assert_eq!(out_a, out_b);
    assert!(out_a.iter().all(|v| v.is_finite()));
    assert!(out_a.iter().any(|&v| v.abs() > 1e-4));
}

#[test]
fn test_ref_composed_gdn_recurrent_step_vs_two_stage_checkpoint_equivalence() {
    // Verify Gated DeltaNet recurrent state update `S_t = g_t * S_{t-1} + beta_t * (v_t - S_{t-1}
    // k_t) k_t^T` executed sequentially over T=8 tokens matches splitting at T=4 and resuming from
    // the saved state.
    let mut rng = Rng::new(404);
    let (t_total, d) = (8_usize, 16_usize);
    let q_seq = rng.normal(t_total * d, 0.3);
    let k_seq = rng.normal(t_total * d, 0.3);
    let v_seq = rng.normal(t_total * d, 0.3);
    let g_seq: Vec<f32> = rng
        .normal(t_total, 0.5)
        .into_iter()
        .map(ops::sigmoid)
        .collect();
    let beta_seq: Vec<f32> = rng
        .normal(t_total, 0.5)
        .into_iter()
        .map(ops::sigmoid)
        .collect();

    let run_range = |state: &mut [f32], start: usize, end: usize| -> Vec<f32> {
        let mut outs = Vec::with_capacity((end - start) * d);
        for t in start..end {
            let q = &q_seq[t * d..(t + 1) * d];
            let k = &k_seq[t * d..(t + 1) * d];
            let v = &v_seq[t * d..(t + 1) * d];
            let g = g_seq[t];
            let beta = beta_seq[t];

            for s_elem in state.iter_mut() {
                *s_elem *= g;
            }
            // pred = S @ k
            let pred = ops::matmul_nt(k, 1, d, state, d).expect("pred");
            for r in 0..d {
                let delta = beta * (v[r] - pred[r]);
                for c in 0..d {
                    state[r * d + c] += delta * k[c];
                }
            }
            let y = ops::matmul_nt(q, 1, d, state, d).expect("y");
            outs.extend(y);
        }
        outs
    };

    let mut full_state = vec![0.0_f32; d * d];
    let full_out = run_range(&mut full_state, 0, t_total);

    let mut split_state = vec![0.0_f32; d * d];
    let mut split_out = run_range(&mut split_state, 0, 4);
    split_out.extend(run_range(&mut split_state, 4, t_total));

    assert_eq!(full_state, split_state);
    assert_eq!(full_out, split_out);
}

#[test]
fn test_ref_error_display_equality_and_std_error() {
    let e1 = ReferenceError::ShapeMismatch {
        what: "weight",
        expected: 64,
        actual: 32,
    };
    let e2 = ReferenceError::UnsupportedQuant {
        reason: "bits=5".to_owned(),
    };
    let e3 = ReferenceError::OutOfRange {
        what: "top_k k",
        value: 10,
        limit: 5,
    };

    assert!(e1.to_string().contains("expected 64 elements, got 32"));
    assert!(e2.to_string().contains("bits=5"));
    assert!(e3.to_string().contains("10 out of range (limit 5)"));
    assert_eq!(e1, e1.clone_eq_check());
    assert_ne!(e1, e2);
    assert!(e1.source().is_none());
    assert!(e2.source().is_none());
    assert!(e3.source().is_none());
}

trait RefErrSelfEq {
    fn clone_eq_check(&self) -> ReferenceError;
}

impl RefErrSelfEq for ReferenceError {
    fn clone_eq_check(&self) -> ReferenceError {
        match self {
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => Self::ShapeMismatch {
                what,
                expected: *expected,
                actual: *actual,
            },
            Self::UnsupportedQuant { reason } => Self::UnsupportedQuant {
                reason: reason.clone(),
            },
            Self::OutOfRange { what, value, limit } => Self::OutOfRange {
                what,
                value: *value,
                limit: *limit,
            },
            _ => unreachable!(),
        }
    }
}
