//! Wan 2.2 3D Factorized Rotary Position Embeddings (`WanRotaryPosEmbed`).
//!
//! Splits `head_dim` (default `128`) into `(t_dim, h_dim, w_dim)` where:
//! - `h_dim = w_dim = 2 * (head_dim / 6)` (`= 42` for `head_dim = 128`)
//! - `t_dim = head_dim - h_dim - w_dim` (`= 44` for `head_dim = 128`)
//!
//! Constructs `(cos, sin)` tables of shape `[t * h * w, head_dim / 2]` for adjacent complex
//! pairs `(x[2i], x[2i+1])` with `theta = 10_000.0`.

use crate::core::error::{Result, WanError};

/// Returns the `(t_dim, h_dim, w_dim)` channel split for Wan 3D RoPE.
#[must_use]
pub const fn wan_rope_axis_dims(head_dim: usize) -> (usize, usize, usize) {
    let h_dim = 2 * (head_dim / 6);
    let w_dim = h_dim;
    let t_dim = head_dim - h_dim - w_dim;
    (t_dim, h_dim, w_dim)
}

/// Computes 1D inverse frequencies `theta^(-2i / dim)` for `i in 0..dim/2` in `f64` precision.
fn inv_freqs_1d(dim: usize, theta: f64) -> Vec<f64> {
    let half = dim / 2;
    (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (dim as f64)))
        .collect()
}

/// Builds 3D factorized RoPE `(cos, sin)` tables for a patched latent grid `(grid_t, grid_h,
/// grid_w)`.
///
/// Output layout: flattened `[grid_t * grid_h * grid_w, head_dim / 2]` in `f32`, matching
/// `WanRotaryPosEmbed` with `repeat_interleave_real=True` (each pair `(2k, 2k+1)` shares `(cos[k],
/// sin[k])`).
///
/// # Errors
/// Returns [`WanError::InvalidInput`] if `head_dim` is odd or any grid dimension is zero.
pub fn build_wan_rope_3d_tables(
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    theta: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if grid_t == 0 || grid_h == 0 || grid_w == 0 {
        return Err(WanError::InvalidInput(format!(
            "3D RoPE grid dims must be non-zero, got ({grid_t}, {grid_h}, {grid_w})"
        )));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(WanError::InvalidInput(format!(
            "head_dim must be positive and even, got {head_dim}"
        )));
    }
    let (t_dim, h_dim, w_dim) = wan_rope_axis_dims(head_dim);
    let theta_f64 = f64::from(theta);
    let ft = inv_freqs_1d(t_dim, theta_f64);
    let fh = inv_freqs_1d(h_dim, theta_f64);
    let fw = inv_freqs_1d(w_dim, theta_f64);

    let seq_len = grid_t
        .checked_mul(grid_h)
        .and_then(|v| v.checked_mul(grid_w))
        .ok_or_else(|| WanError::InvalidInput("3D RoPE sequence length overflow".to_owned()))?;
    let half_d = head_dim / 2;
    let total = seq_len
        .checked_mul(half_d)
        .ok_or_else(|| WanError::InvalidInput("3D RoPE table size overflow".to_owned()))?;

    let mut cos_out = Vec::with_capacity(total);
    let mut sin_out = Vec::with_capacity(total);

    for ti in 0..grid_t {
        let tf = ti as f64;
        for hi in 0..grid_h {
            let hf = hi as f64;
            for wi in 0..grid_w {
                let wf = wi as f64;
                for &f in &ft {
                    let ang = tf * f;
                    cos_out.push(ang.cos() as f32);
                    sin_out.push(ang.sin() as f32);
                }
                for &f in &fh {
                    let ang = hf * f;
                    cos_out.push(ang.cos() as f32);
                    sin_out.push(ang.sin() as f32);
                }
                for &f in &fw {
                    let ang = wf * f;
                    cos_out.push(ang.cos() as f32);
                    sin_out.push(ang.sin() as f32);
                }
            }
        }
    }
    Ok((cos_out, sin_out))
}

/// Computes sinusoidal timestep embedding (`flip_sin_to_cos=True, downscale_freq_shift=0`)
/// matching Diffusers `Timesteps(num_channels=freq_dim, flip_sin_to_cos=True)`!
#[must_use]
pub fn sinusoidal_timestep_embedding(timestep: f32, freq_dim: usize) -> Vec<f32> {
    let half = freq_dim / 2;
    let max_period = 10_000.0_f64;
    let t = f64::from(timestep);
    let mut out = vec![0.0_f32; freq_dim];
    for i in 0..half {
        let freq = (-max_period.ln() * (i as f64) / (half as f64)).exp();
        let arg = t * freq;
        // `flip_sin_to_cos = True`: cos first `[0..half]`, sin second `[half..freq_dim]`.
        out[i] = arg.cos() as f32;
        out[half + i] = arg.sin() as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_compute_wan_rope_axis_dims_and_3d_tables() {
        assert_eq!(wan_rope_axis_dims(128), (44, 42, 42));
        let (cos, sin) = build_wan_rope_3d_tables(3, 4, 5, 128, 10_000.0).expect("rope");
        assert_eq!(cos.len(), 3 * 4 * 5 * 64);
        assert_eq!(sin.len(), 3 * 4 * 5 * 64);
        // Position (0, 0, 0): cos == 1.0, sin == 0.0 across all 64 pairs.
        for k in 0..64 {
            assert!((cos[k] - 1.0).abs() < 1e-6);
            assert!(sin[k].abs() < 1e-6);
        }
        // Unit-circle norm cos^2 + sin^2 == 1 everywhere.
        for (&c, &s) in cos.iter().zip(&sin) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_should_compute_sinusoidal_timestep_embedding_cos_first() {
        let emb = sinusoidal_timestep_embedding(0.0, 256);
        assert_eq!(emb.len(), 256);
        for &c in &emb[..128] {
            assert!((c - 1.0).abs() < 1e-6);
        }
        for &s in &emb[128..] {
            assert!(s.abs() < 1e-6);
        }
    }
}
