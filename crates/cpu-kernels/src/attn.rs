//! Single-head Rotary Position Embedding (`RoPE`) and Scaled Dot-Product Attention (`SDPA`)
//! pure-slice microkernels (`clade:DES-605`).

use crate::{
    math::{powf_fast, sin_cos_fast},
    simd::{axpy_f32, dot_f32, softmax_inplace},
};

/// Rotary Position Embedding pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeMode {
    /// NeoX / LLaMA / ModernBERT half-split layout: pairs `(x[i], x[i + rotary_dim/2])`.
    HalfSplit,
    /// Interleaved even/odd layout: pairs `(x[2*i], x[2*i + 1])`.
    Interleaved,
}

/// Applies in-place RoPE to a single head vector `x[..rotary_dim]` at position `pos`.
#[inline]
pub fn rope_inplace_f32(x: &mut [f32], rotary_dim: usize, pos: usize, theta: f32, mode: RopeMode) {
    let dim = rotary_dim.min(x.len()) & !1;
    let half = dim / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f32;
    let inv_dim = 1.0 / (dim as f32);
    match mode {
        RopeMode::HalfSplit => {
            for i in 0..half {
                let freq = 1.0 / powf_fast(theta, (2 * i) as f32 * inv_dim);
                let (sin_v, cos_v) = sin_cos_fast(pos_f * freq);
                let x0 = x[i];
                let x1 = x[i + half];
                x[i] = x0 * cos_v - x1 * sin_v;
                x[i + half] = x0 * sin_v + x1 * cos_v;
            }
        }
        RopeMode::Interleaved => {
            for i in 0..half {
                let freq = 1.0 / powf_fast(theta, (2 * i) as f32 * inv_dim);
                let (sin_v, cos_v) = sin_cos_fast(pos_f * freq);
                let x0 = x[2 * i];
                let x1 = x[2 * i + 1];
                x[2 * i] = x0 * cos_v - x1 * sin_v;
                x[2 * i + 1] = x0 * sin_v + x1 * cos_v;
            }
        }
    }
}

/// Parameters for single-head Scaled Dot-Product Attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdpaParams {
    /// Query sequence length (`T_q`).
    pub q_len: usize,
    /// Key/Value sequence length (`T_kv`).
    pub kv_len: usize,
    /// Per-head dimension (`D`).
    pub head_dim: usize,
    /// Multiplicative attention logit scale (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// When `true`, masks keys `j > query_pos_offset + i`.
    pub causal: bool,
    /// Starting key index aligned with query index `0` (for incremental KV-cache decoding).
    pub query_pos_offset: usize,
}

/// Computes single-head Scaled Dot-Product Attention:
/// `out[q_len, head_dim] = softmax(scale * Q K^T + attn_bias + causal_mask) V`.
///
/// - `q`: `[q_len, head_dim]`
/// - `k`, `v`: `[kv_len, head_dim]`
/// - `attn_bias`: optional `[q_len, kv_len]` additive bias
/// - `out`: `[q_len, head_dim]`
/// - `scores_scratch`: caller-reused workspace (resized to at least `kv_len` when smaller)
pub fn sdpa_head_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_bias: Option<&[f32]>,
    p: SdpaParams,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    if p.q_len == 0 || p.kv_len == 0 || p.head_dim == 0 {
        return;
    }
    if scores_scratch.len() < p.kv_len {
        scores_scratch.resize(p.kv_len, 0.0);
    }
    let scores = &mut scores_scratch[..p.kv_len];

    for i in 0..p.q_len {
        let qi = &q[i * p.head_dim..(i + 1) * p.head_dim];
        let valid_kv = if p.causal {
            (p.query_pos_offset + i + 1).min(p.kv_len)
        } else {
            p.kv_len
        };
        let bias_row = attn_bias.map(|b| &b[i * p.kv_len..(i + 1) * p.kv_len]);
        let row_scores = &mut scores[..valid_kv];

        for (j, slot) in row_scores.iter_mut().enumerate() {
            let kj = &k[j * p.head_dim..(j + 1) * p.head_dim];
            let s = dot_f32(qi, kj) * p.scale + bias_row.map_or(0.0, |br| br[j]);
            *slot = s;
        }
        softmax_inplace(row_scores);

        let oi = &mut out[i * p.head_dim..(i + 1) * p.head_dim];
        oi.fill(0.0);
        for (j, &prob) in row_scores.iter().enumerate() {
            if prob != 0.0 {
                let vj = &v[j * p.head_dim..(j + 1) * p.head_dim];
                axpy_f32(prob, vj, oi);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_preserves_norm_and_rotates_position_zero_identity() {
        let orig = [1.0f32, -2.0, 0.5, 3.0];
        let mut x0 = orig;
        rope_inplace_f32(&mut x0, 4, 0, 10_000.0, RopeMode::HalfSplit);
        for (a, b) in orig.iter().zip(x0.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let mut x5 = orig;
        rope_inplace_f32(&mut x5, 4, 5, 10_000.0, RopeMode::HalfSplit);
        let n_before: f32 = orig.iter().map(|v| v * v).sum();
        let n_after: f32 = x5.iter().map(|v| v * v).sum();
        assert!((n_before - n_after).abs() < 1e-4);

        let mut xi = orig;
        rope_inplace_f32(&mut xi, 4, 5, 10_000.0, RopeMode::Interleaved);
        let n_inter: f32 = xi.iter().map(|v| v * v).sum();
        assert!((n_before - n_inter).abs() < 1e-4);
    }

    #[test]
    fn sdpa_causal_mask_blocks_future_keys() {
        // q_len = 2, kv_len = 2, head_dim = 2
        let q = [1.0f32, 0.0, 0.0, 1.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [10.0f32, 20.0, 30.0, 40.0];
        let mut out = [0.0f32; 4];
        let mut scratch = Vec::new();
        sdpa_head_f32(
            &q,
            &k,
            &v,
            None,
            SdpaParams {
                q_len: 2,
                kv_len: 2,
                head_dim: 2,
                scale: 1.0,
                causal: true,
                query_pos_offset: 0,
            },
            &mut out,
            &mut scratch,
        );
        // Query 0 can only attend to key 0 -> out[0] == v[0]
        assert!((out[0] - 10.0).abs() < 1e-5);
        assert!((out[1] - 20.0).abs() < 1e-5);
        // Query 1 attends to both key 0 (score 0) and key 1 (score 1)
        let w1 = 1.0f32.exp() / (1.0 + 1.0f32.exp());
        let w0 = 1.0 - w1;
        assert!((out[2] - (w0 * 10.0 + w1 * 30.0)).abs() < 1e-4);
        assert!((out[3] - (w0 * 20.0 + w1 * 40.0)).abs() < 1e-4);
    }
}
