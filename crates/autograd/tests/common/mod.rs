//! Shared deterministic math & finite-difference test helpers for `tensa-autograd` integration
//! tests (DRY helper module).
#![allow(dead_code)]

/// Deterministic pseudo-random vector in `[-scale, scale]`.
pub fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((s >> 40) as u32) as f32 / (1u32 << 24) as f32;
            (bits * 2.0 - 1.0) * scale
        })
        .collect()
}

/// FP64 cosine similarity between two equal-length FP32 vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na < 1e-18 && nb < 1e-18 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-18)
}

/// Maximum absolute elementwise difference between two slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}
