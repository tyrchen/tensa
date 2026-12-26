//! 3D Video and 1D Audio Split-RoPE frequency grid precomputation matching
//! `Lightricks/LTX-2` (`ltx_core/model/transformer/rope.py`).

use serde::{Deserialize, Serialize};

use crate::core::LtfxError;

/// Rotary position embedding layout used by LTX-2.5 DiT blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RopeType {
    /// Legacy interleaved pair layout (`(x[2k], x[2k+1])`).
    Interleaved,
    /// LTX-2.5 default split-half layout (`(x[k], x[k + D/2])`).
    Split,
}

/// Precomputed `(cos, sin)` tables in FP32 for GPU Split-RoPE dispatch.
///
/// Layout: `[seq_len, dim_half]` row-major (`dim_half = num_heads * (head_dim / 2)` for
/// split per-head tables, or `inner_dim / 2` across the full hidden dimension).
#[derive(Debug, Clone)]
pub struct RopeFreqs {
    /// Cosine table `[seq_len * half_dim]`.
    pub cos: Vec<f32>,
    /// Sine table `[seq_len * half_dim]`.
    pub sin: Vec<f32>,
    /// Sequence length (`L`).
    pub seq_len: usize,
    /// Half of total rotary dimension (`inner_dim / 2`).
    pub half_dim: usize,
}

/// Generates the exact LTX-2.5 geometric frequency grid in `f64` precision:
/// `pow_indices = theta ** linspace(0, 1, inner_dim / (2 * n_axes))`
/// `freqs = pow_indices * (PI / 2)`.
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if `n_axes == 0` or `inner_dim < 2 * n_axes`.
pub fn generate_freq_grid_f64(
    theta: f64,
    n_axes: usize,
    inner_dim: usize,
) -> Result<Vec<f64>, LtfxError> {
    if n_axes == 0 || inner_dim < 2 * n_axes || !theta.is_finite() || theta <= 1.0 {
        return Err(LtfxError::InvalidShape(format!(
            "invalid RoPE params: theta={theta}, n_axes={n_axes}, inner_dim={inner_dim}"
        )));
    }
    let count = inner_dim / (2 * n_axes);
    let mut freqs = Vec::with_capacity(count);
    let half_pi = std::f64::consts::FRAC_PI_2;

    if count == 1 {
        freqs.push(half_pi);
        return Ok(freqs);
    }

    #[allow(clippy::cast_precision_loss)]
    let denom = (count - 1) as f64;
    for i in 0..count {
        #[allow(clippy::cast_precision_loss)]
        let frac = i as f64 / denom;
        let val = theta.powf(frac) * half_pi;
        freqs.push(val);
    }
    Ok(freqs)
}

/// Precomputes 3D video Split-RoPE `(cos, sin)` tables for positions `[seq_len][3]`
/// normalized by `max_pos = [max_t, max_h, max_w]` (default `[20.0, 2048.0, 2048.0]`).
///
/// Matches `Lightricks/LTX-2`: fractional coordinates in `[-1, 1]` via
/// `frac = pos / max_pos`, `scaled = 2.0 * frac - 1.0`, `angle = scaled * freq`.
/// Remaining padding elements (when `inner_dim / 2` is not divisible by 3) receive
/// `cos = 1.0, sin = 0.0` (identity rotation).
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if dimensions or `max_pos` are invalid.
pub fn precompute_3d_split_rope(
    positions: &[[f64; 3]],
    theta: f64,
    max_pos: [f64; 3],
    inner_dim: usize,
) -> Result<RopeFreqs, LtfxError> {
    if !inner_dim.is_multiple_of(2) || max_pos.iter().any(|&m| m <= 0.0 || !m.is_finite()) {
        return Err(LtfxError::InvalidShape(format!(
            "invalid 3D RoPE dims: inner_dim={inner_dim}, max_pos={max_pos:?}"
        )));
    }
    let half_dim = inner_dim / 2;
    let freqs = generate_freq_grid_f64(theta, 3, inner_dim)?;
    let n_freq = freqs.len();
    let pad = half_dim - 3 * n_freq;

    let seq_len = positions.len();
    let mut cos = vec![1.0_f32; seq_len * half_dim];
    let mut sin = vec![0.0_f32; seq_len * half_dim];

    for (t, pos) in positions.iter().enumerate() {
        let row = t * half_dim;
        // Pad leading dimensions with identity (cos=1, sin=0) matching LTX-2 `split_freqs_cis`.
        // Official LTX-2 `generate_freqs` computes:
        //   `(indices * (fractional_positions.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)`
        // which interleaves `[t_k, h_k, w_k]` for each frequency index `k in 0..n_freq`.
        let scaled = [
            2.0_f64.mul_add(pos[0] / max_pos[0], -1.0),
            2.0_f64.mul_add(pos[1] / max_pos[1], -1.0),
            2.0_f64.mul_add(pos[2] / max_pos[2], -1.0),
        ];
        for (k, &f) in freqs.iter().enumerate() {
            let base = row + pad + k * 3;
            for axis in 0..3 {
                let angle = scaled[axis] * f;
                #[allow(clippy::cast_possible_truncation)]
                {
                    cos[base + axis] = angle.cos() as f32;
                    sin[base + axis] = angle.sin() as f32;
                }
            }
        }
    }

    Ok(RopeFreqs {
        cos,
        sin,
        seq_len,
        half_dim,
    })
}

/// Precomputes 1D audio/temporal Split-RoPE `(cos, sin)` tables for scalar positions.
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if dimensions or `max_pos` are invalid.
pub fn precompute_1d_split_rope(
    positions: &[f64],
    theta: f64,
    max_pos: f64,
    inner_dim: usize,
) -> Result<RopeFreqs, LtfxError> {
    if !inner_dim.is_multiple_of(2) || max_pos <= 0.0 || !max_pos.is_finite() {
        return Err(LtfxError::InvalidShape(format!(
            "invalid 1D RoPE dims: inner_dim={inner_dim}, max_pos={max_pos}"
        )));
    }
    let half_dim = inner_dim / 2;
    let freqs = generate_freq_grid_f64(theta, 1, inner_dim)?;
    let seq_len = positions.len();
    let mut cos = vec![1.0_f32; seq_len * half_dim];
    let mut sin = vec![0.0_f32; seq_len * half_dim];

    for (t, &pos) in positions.iter().enumerate() {
        let row = t * half_dim;
        let frac = pos / max_pos;
        let scaled = 2.0_f64.mul_add(frac, -1.0);
        for (k, &f) in freqs.iter().enumerate() {
            let angle = scaled * f;
            #[allow(clippy::cast_possible_truncation)]
            {
                cos[row + k] = angle.cos() as f32;
                sin[row + k] = angle.sin() as f32;
            }
        }
    }

    Ok(RopeFreqs {
        cos,
        sin,
        seq_len,
        half_dim,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn split_rope_3d_unit_norm_and_padding() {
        let positions = vec![[0.0, 0.0, 0.0], [1.5, 64.0, 128.0], [4.0, 512.0, 768.0]];
        // Video inner_dim = 4096 -> half_dim = 2048; 2048 % 3 == 2 -> 2 identity pad dims.
        let freqs =
            precompute_3d_split_rope(&positions, 10_000.0, [20.0, 2048.0, 2048.0], 4096).unwrap();
        assert_eq!(freqs.seq_len, 3);
        assert_eq!(freqs.half_dim, 2048);

        for i in 0..(freqs.seq_len * freqs.half_dim) {
            let norm2 = freqs.cos[i] * freqs.cos[i] + freqs.sin[i] * freqs.sin[i];
            assert!((norm2 - 1.0).abs() < 1e-5, "non-unit RoPE at {i}: {norm2}");
        }
        // Leading 2 padding dims must be identity (cos=1, sin=0).
        for t in 0..3 {
            let row = t * freqs.half_dim;
            assert_eq!(freqs.cos[row], 1.0);
            assert_eq!(freqs.sin[row], 0.0);
            assert_eq!(freqs.cos[row + 1], 1.0);
            assert_eq!(freqs.sin[row + 1], 0.0);
        }
    }

    #[test]
    fn split_rope_1d_unit_norm() {
        let positions = vec![0.0, 0.04, 0.08, 1.0];
        let freqs = precompute_1d_split_rope(&positions, 10_000.0, 20.0, 2048).unwrap();
        assert_eq!(freqs.half_dim, 1024);
        for i in 0..freqs.cos.len() {
            let norm2 = freqs.cos[i] * freqs.cos[i] + freqs.sin[i] * freqs.sin[i];
            assert!((norm2 - 1.0).abs() < 1e-5);
        }
    }
}
