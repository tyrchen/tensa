//! Compact 0-based 3D Rotary Position Embedding (`RoPEResampler`) matching
//! `movieroll/models/transformers/modules/rope.py` (`[16, 56, 56]` axial split, `clade:DES-578`
//! §3).

use crate::core::error::{MovieRollError, Result};

/// Borrowed slice of precomputed 3D RoPE cosine and sine tables.
///
/// Layout: `[num_tokens, half_head_dim]` where `half_head_dim = sum(rope_dim_list) / 2`
/// (`64` for `MovieRoll-16164-MMDiT`). Each pair `(cos[t, d], sin[t, d])` rotates adjacent
/// feature pairs `(2d, 2d + 1)` across axes `[T, H, W]`.
#[derive(Debug, Clone, Copy)]
pub struct RopeSlice<'a> {
    /// Cosine table slice (`num_tokens * half_head_dim`).
    pub cos: &'a [f32],
    /// Sine table slice (`num_tokens * half_head_dim`).
    pub sin: &'a [f32],
    /// Number of spatial-temporal tokens covered.
    pub num_tokens: usize,
    /// Number of rotation pairs (`head_dim / 2`).
    pub half_head_dim: usize,
}

/// Precomputed 3D RoPE table bounded by `max_num_latent_frames` (`120`).
///
/// Inference always indexes this table **compactly from frame 0**:
/// - Cached history tokens occupy `[0, cache_frames)`.
/// - Active window tokens occupy `[cache_frames, cache_frames + window_frames)`.
#[derive(Debug, Clone)]
pub struct CompactRopeTable {
    max_frames: usize,
    latent_height: usize,
    latent_width: usize,
    rope_dim_list: [usize; 3],
    half_head_dim: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl CompactRopeTable {
    /// Precomputes 3D axial RoPE `(cos, sin)` tables for `[0..max_frames, 0..H, 0..W]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if any dimension is zero, any `rope_dim_list`
    /// entry is odd, or `theta <= 0.0`.
    pub fn new(
        max_frames: usize,
        latent_height: usize,
        latent_width: usize,
        rope_dim_list: [usize; 3],
        theta: f32,
    ) -> Result<Self> {
        if max_frames == 0 || latent_height == 0 || latent_width == 0 {
            return Err(MovieRollError::InvalidConfig(
                "RoPE grid dimensions must all be positive".to_owned(),
            ));
        }
        if rope_dim_list
            .iter()
            .any(|&d| d == 0 || !d.is_multiple_of(2))
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "rope_dim_list entries must be positive even integers, got {rope_dim_list:?}"
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(MovieRollError::InvalidConfig(format!(
                "rope_theta must be positive and finite, got {theta}"
            )));
        }

        let half_t = rope_dim_list[0] / 2;
        let half_h = rope_dim_list[1] / 2;
        let half_w = rope_dim_list[2] / 2;
        let half_head_dim = half_t + half_h + half_w;

        let inv_freq = |dim: usize| -> Vec<f64> {
            let half = dim / 2;
            (0..half)
                .map(|i| 1.0 / f64::from(theta).powf((2 * i) as f64 / (dim as f64)))
                .collect()
        };
        let freq_t = inv_freq(rope_dim_list[0]);
        let freq_h = inv_freq(rope_dim_list[1]);
        let freq_w = inv_freq(rope_dim_list[2]);

        let tokens_per_frame = latent_height
            .checked_mul(latent_width)
            .ok_or_else(|| MovieRollError::InvalidConfig("tokens_per_frame overflow".to_owned()))?;
        let total_tokens = max_frames.checked_mul(tokens_per_frame).ok_or_else(|| {
            MovieRollError::InvalidConfig("total RoPE tokens overflow".to_owned())
        })?;
        let total_elems = total_tokens
            .checked_mul(half_head_dim)
            .ok_or_else(|| MovieRollError::InvalidConfig("RoPE buffer size overflow".to_owned()))?;

        let mut cos = Vec::with_capacity(total_elems);
        let mut sin = Vec::with_capacity(total_elems);

        for t in 0..max_frames {
            let tf = t as f64;
            for h in 0..latent_height {
                let hf = h as f64;
                for w in 0..latent_width {
                    let wf = w as f64;
                    for &f in &freq_t {
                        let angle = tf * f;
                        cos.push(angle.cos() as f32);
                        sin.push(angle.sin() as f32);
                    }
                    for &f in &freq_h {
                        let angle = hf * f;
                        cos.push(angle.cos() as f32);
                        sin.push(angle.sin() as f32);
                    }
                    for &f in &freq_w {
                        let angle = wf * f;
                        cos.push(angle.cos() as f32);
                        sin.push(angle.sin() as f32);
                    }
                }
            }
        }

        Ok(Self {
            max_frames,
            latent_height,
            latent_width,
            rope_dim_list,
            half_head_dim,
            cos,
            sin,
        })
    }

    /// Maximum compact frame capacity of this table.
    #[must_use]
    pub const fn max_frames(&self) -> usize {
        self.max_frames
    }

    /// Latent spatial tokens per frame (`H * W`).
    #[must_use]
    pub const fn tokens_per_frame(&self) -> usize {
        self.latent_height * self.latent_width
    }

    /// Axial RoPE dimensions `[T, H, W]`.
    #[must_use]
    pub const fn rope_dim_list(&self) -> [usize; 3] {
        self.rope_dim_list
    }

    /// Returns the compact RoPE slice covering frame range `[start_frame, end_frame)`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `start_frame >= end_frame` or
    /// `end_frame > max_frames`.
    pub fn slice_frames(&self, start_frame: usize, end_frame: usize) -> Result<RopeSlice<'_>> {
        if start_frame >= end_frame || end_frame > self.max_frames {
            return Err(MovieRollError::Invariant(format!(
                "compact RoPE frame range [{start_frame}, {end_frame}) outside [0, {})",
                self.max_frames
            )));
        }
        let tpf = self.tokens_per_frame();
        let start_tok = start_frame * tpf;
        let end_tok = end_frame * tpf;
        let start_elem = start_tok * self.half_head_dim;
        let end_elem = end_tok * self.half_head_dim;
        let cos = self
            .cos
            .get(start_elem..end_elem)
            .ok_or_else(|| MovieRollError::Invariant("RoPE cos slice out of bounds".to_owned()))?;
        let sin = self
            .sin
            .get(start_elem..end_elem)
            .ok_or_else(|| MovieRollError::Invariant("RoPE sin slice out of bounds".to_owned()))?;
        Ok(RopeSlice {
            cos,
            sin,
            num_tokens: end_tok - start_tok,
            half_head_dim: self.half_head_dim,
        })
    }

    /// Returns `(q_rope, k_rope)` for a layer holding `cache_frames` cached frames and denoising
    /// `window_frames` active frames:
    /// - `q_rope` covers `[cache_frames, cache_frames + window_frames)`
    /// - `k_rope` covers `[0, cache_frames + window_frames)`
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `window_frames == 0` or total frames exceed
    /// `max_frames`.
    pub fn inference_window_slices(
        &self,
        cache_frames: usize,
        window_frames: usize,
    ) -> Result<(RopeSlice<'_>, RopeSlice<'_>)> {
        let total = cache_frames.checked_add(window_frames).ok_or_else(|| {
            MovieRollError::Invariant("RoPE cache_frames + window_frames overflow".to_owned())
        })?;
        let q = self.slice_frames(cache_frames, total)?;
        let k = self.slice_frames(0, total)?;
        Ok((q, k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compact_rope_shapes_and_origin_identity() {
        let table = CompactRopeTable::new(16, 4, 6, [16, 56, 56], 256.0);
        assert!(table.is_ok());
        let table = table.unwrap_or_else(|_| unreachable!());
        assert_eq!(table.tokens_per_frame(), 24);

        let pair = table.inference_window_slices(9, 5);
        assert!(pair.is_ok());
        if let Ok((q, k)) = pair {
            assert_eq!(q.num_tokens, 5 * 24);
            assert_eq!(k.num_tokens, 14 * 24);
            assert_eq!(q.half_head_dim, 64);
            // At (t=0, h=0, w=0), every angle is 0 -> cos=1, sin=0.
            for d in 0..64 {
                assert!((k.cos[d] - 1.0).abs() < 1e-6);
                assert!(k.sin[d].abs() < 1e-6);
            }
        }
        assert!(table.inference_window_slices(12, 5).is_err());
    }
}
