//! Deterministic seeded Gaussian RNG and clean-history context noise perturbation (`P5`)
//! (`movieroll/models/transformers/modules/context_noise.py`, `clade:DES-578` §2).
//!
//! Critical invariant: when `sigma == 0.0`, [`apply_context_noise`] returns an exact copy
//! **without** advancing the RNG state, matching MovieRoll's base & distilled I2V contract.

use crate::core::error::{MovieRollError, Result};

/// Fast, portable, deterministic PRNG (SplitMix64 + Box-Muller normal) owned per sample.
///
/// Using an explicit per-sample RNG ensures identical outputs across CPU, Metal, and CUDA
/// regardless of concurrent requests.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
    cached_normal: Option<f32>,
    draw_count: u64,
}

impl DeterministicRng {
    /// Seeds a new generator.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            cached_normal: None,
            draw_count: 0,
        }
    }

    /// Number of standard-normal draws consumed so far (useful for verifying zero-draw invariants).
    #[must_use]
    pub const fn draw_count(&self) -> u64 {
        self.draw_count
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `(0.0, 1.0]` suitable for `ln()`.
    fn next_unit_open_zero(&mut self) -> f64 {
        // 53 bits of precision in [1 / 2^53, 1.0]
        let v = (self.next_u64() >> 11) + 1;
        (v as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Draws one standard normal `N(0, 1)` sample as `f32`.
    pub fn next_normal_f32(&mut self) -> f32 {
        self.draw_count = self.draw_count.saturating_add(1);
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        let u1 = self.next_unit_open_zero();
        let u2 = self.next_unit_open_zero();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        let z0 = (r * theta.cos()) as f32;
        let z1 = (r * theta.sin()) as f32;
        self.cached_normal = Some(z1);
        z0
    }

    /// Fills `dst` with independent standard normal `N(0, 1)` samples.
    pub fn fill_normal_f32(&mut self, dst: &mut [f32]) {
        for slot in dst.iter_mut() {
            *slot = self.next_normal_f32();
        }
    }
}

/// Perturbs clean history latents before `t = 0` KV encoding:
/// `out = (1 - sigma) * clean + sigma * eps`, while the caller keeps the timestep label pinned at
/// `0`.
///
/// When `sigma == 0.0`, returns `clean.to_vec()` immediately **without drawing from `rng`**.
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] if `sigma` is not finite or outside `[0.0, 1.0)`.
pub fn apply_context_noise(
    clean: &[f32],
    sigma: f32,
    rng: &mut DeterministicRng,
) -> Result<Vec<f32>> {
    if !sigma.is_finite() || !(0.0..1.0).contains(&sigma) {
        return Err(MovieRollError::InvalidConfig(format!(
            "context_noise sigma must be finite in [0.0, 1.0), got {sigma}"
        )));
    }
    if sigma == 0.0 {
        return Ok(clean.to_vec());
    }
    let keep = 1.0 - sigma;
    let mut out = Vec::with_capacity(clean.len());
    for &x in clean {
        let eps = rng.next_normal_f32();
        out.push(keep * x + sigma * eps);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_context_noise_does_not_advance_rng() {
        let mut rng = DeterministicRng::new(930);
        let clean = vec![0.5_f32, -1.25, 2.0, 0.0];
        let out = apply_context_noise(&clean, 0.0, &mut rng);
        assert!(out.is_ok());
        assert_eq!(out.unwrap_or_default(), clean);
        assert_eq!(rng.draw_count(), 0);
    }

    #[test]
    fn test_nonzero_context_noise_is_deterministic_and_bounded() {
        let clean = vec![1.0_f32; 256];
        let mut rng_a = DeterministicRng::new(42);
        let mut rng_b = DeterministicRng::new(42);
        let a = apply_context_noise(&clean, 0.15, &mut rng_a);
        let b = apply_context_noise(&clean, 0.15, &mut rng_b);
        assert!(a.is_ok() && b.is_ok());
        let a = a.unwrap_or_default();
        assert_eq!(a, b.unwrap_or_default());
        assert_eq!(rng_a.draw_count(), 256);
        let mean: f32 = a.iter().sum::<f32>() / (a.len() as f32);
        assert!((mean - 0.85).abs() < 0.1, "unexpected mean {mean}");
    }
}
