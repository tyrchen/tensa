//! 3-axis Rotary Position Embeddings (`axes_dim = [16, 56, 56]`, `theta = 10_000`) for
//! FLUX.1-schnell packed image + text token sequences, backed by
//! [`tensa_model_kit::diffusion::build_2d_patch_positions`].

use tensa_model_kit::diffusion::build_2d_patch_positions;

/// Precomputed cos/sin frequency tables for FLUX 3-axis RoPE `[seq_len, head_dim / 2]`.
#[derive(Debug, Clone)]
pub struct FluxRopeTable {
    /// Cosine table `[seq_len * (head_dim / 2)]`.
    pub cos: Vec<f32>,
    /// Sine table `[seq_len * (head_dim / 2)]`.
    pub sin: Vec<f32>,
    /// Total tokens (`text_len + (lat_h * lat_w)`).
    pub seq_len: usize,
    /// Half head dimension (`64` for FLUX.1-schnell).
    pub half_dim: usize,
}

/// Generates 3-axis RoPE tables for `text_len` text tokens (position `(0, 0, 0)`) followed by
/// `lat_h * lat_w` packed 2D image tokens (position `(0, y, x)`).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn precompute_flux_rope(
    text_len: usize,
    lat_h: usize,
    lat_w: usize,
    axes_dim: [usize; 3],
    theta: u32,
) -> FluxRopeTable {
    let half_dim = (axes_dim[0] + axes_dim[1] + axes_dim[2]) / 2;
    let positions = build_2d_patch_positions(lat_h, lat_w, text_len);
    let seq_len = positions.len();
    let mut cos = vec![1.0_f32; seq_len * half_dim];
    let mut sin = vec![0.0_f32; seq_len * half_dim];

    let theta_f = f64::from(theta);
    let inv_freqs: [Vec<f64>; 3] = std::array::from_fn(|axis| {
        let dim = axes_dim[axis];
        (0..dim / 2)
            .map(|i| 1.0 / theta_f.powf((2 * i) as f64 / dim as f64))
            .collect()
    });
    let axis_offsets = [0, axes_dim[0] / 2, (axes_dim[0] + axes_dim[1]) / 2];

    for (tok, coords) in positions.iter().enumerate().skip(text_len) {
        let row = tok * half_dim;
        for axis in 0..3 {
            let coord = f64::from(coords[axis]);
            let off = axis_offsets[axis];
            for (i, &freq) in inv_freqs[axis].iter().enumerate() {
                let (s, c) = (coord * freq).sin_cos();
                cos[row + off + i] = c as f32;
                sin[row + off + i] = s as f32;
            }
        }
    }

    FluxRopeTable {
        cos,
        sin,
        seq_len,
        half_dim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux_rope_has_unit_norm_and_identity_for_text_tokens() {
        let rope = precompute_flux_rope(4, 2, 3, [16, 56, 56], 10_000);
        assert_eq!(rope.seq_len, 10);
        assert_eq!(rope.half_dim, 64);
        assert!(rope.cos[..64].iter().all(|&c| (c - 1.0).abs() < 1e-6));
        assert!(rope.sin[..64].iter().all(|&s| s.abs() < 1e-6));
        for (&c, &s) in rope.cos.iter().zip(&rope.sin) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }
}
