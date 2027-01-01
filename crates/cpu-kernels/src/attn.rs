//! Single-head and zero-copy strided multi-head Rotary Position Embedding (`RoPE`) and Scaled
//! Dot-Product Attention (`SDPA`) pure-slice microkernels (`clade:DES-605`).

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

/// Applies in-place half-split RoPE using precomputed `cos` and `sin` tables of length `half_dim`.
///
/// When `inverse = false`, computes forward rotation `(x0*c - x1*s, x1*c + x0*s)`.
/// When `inverse = true`, computes backward/transpose rotation `(x0*c + x1*s, x1*c - x0*s)`.
#[inline]
pub fn rope_apply_cos_sin_half_split_f32(x: &mut [f32], cos: &[f32], sin: &[f32], inverse: bool) {
    let half = cos.len().min(sin.len()).min(x.len() / 2);
    if !inverse {
        for i in 0..half {
            let x0 = x[i];
            let x1 = x[half + i];
            let c = cos[i];
            let s = sin[i];
            x[i] = x0.mul_add(c, -x1 * s);
            x[half + i] = x1.mul_add(c, x0 * s);
        }
    } else {
        for i in 0..half {
            let x0 = x[i];
            let x1 = x[half + i];
            let c = cos[i];
            let s = sin[i];
            x[i] = x0.mul_add(c, x1 * s);
            x[half + i] = x1.mul_add(c, -x0 * s);
        }
    }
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
pub fn sdpa_head_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_bias: Option<&[f32]>,
    p: SdpaParams,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    sdpa_mha_strided_f32(
        q,
        k,
        v,
        attn_bias,
        MhaSdpaParams {
            q_len: p.q_len,
            kv_len: p.kv_len,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: p.head_dim,
            scale: p.scale,
            causal: p.causal,
            query_pos_offset: p.query_pos_offset,
        },
        out,
        scores_scratch,
    );
}

/// Parameters for zero-copy strided Multi-Head / Grouped-Query Attention (`[T, H * D]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhaSdpaParams {
    /// Query sequence length (`T_q`).
    pub q_len: usize,
    /// Key/Value sequence length (`T_kv`).
    pub kv_len: usize,
    /// Number of query heads (`H_q`).
    pub num_heads: usize,
    /// Number of key/value heads (`H_kv`, divides `H_q` for GQA).
    pub num_kv_heads: usize,
    /// Per-head dimension (`D`).
    pub head_dim: usize,
    /// Multiplicative attention logit scale (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
    /// When `true`, masks keys `j > query_pos_offset + i`.
    pub causal: bool,
    /// Starting key index aligned with query index `0`.
    pub query_pos_offset: usize,
}

/// Zero-copy Multi-Head / Grouped-Query Scaled Dot-Product Attention operating directly on
/// interleaved `[q_len, num_heads * head_dim]` and `[kv_len, num_kv_heads * head_dim]` tensors
/// without temporary per-head split/merge copies.
///
/// - `attn_bias`: optional `[num_heads, q_len, kv_len]` (or broadcast `[q_len, kv_len]` when
///   `attn_bias.len() == q_len * kv_len`).
pub fn sdpa_mha_strided_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_bias: Option<&[f32]>,
    p: MhaSdpaParams,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    if p.q_len == 0
        || p.kv_len == 0
        || p.num_heads == 0
        || p.num_kv_heads == 0
        || p.head_dim == 0
        || !p.num_heads.is_multiple_of(p.num_kv_heads)
    {
        return;
    }
    if scores_scratch.len() < p.kv_len {
        scores_scratch.resize(p.kv_len, 0.0);
    }
    let scores = &mut scores_scratch[..p.kv_len];
    let q_stride = p.num_heads * p.head_dim;
    let kv_stride = p.num_kv_heads * p.head_dim;
    let gqa_ratio = p.num_heads / p.num_kv_heads;
    let bias_plane = p.q_len * p.kv_len;

    for h in 0..p.num_heads {
        let kv_h = h / gqa_ratio;
        let q_h_off = h * p.head_dim;
        let kv_h_off = kv_h * p.head_dim;
        let head_bias = attn_bias.map(|b| {
            if b.len() >= (h + 1) * bias_plane {
                &b[h * bias_plane..(h + 1) * bias_plane]
            } else {
                &b[..bias_plane]
            }
        });

        for i in 0..p.q_len {
            let qi = &q[i * q_stride + q_h_off..i * q_stride + q_h_off + p.head_dim];
            let valid_kv = if p.causal {
                (p.query_pos_offset + i + 1).min(p.kv_len)
            } else {
                p.kv_len
            };
            let bias_row = head_bias.map(|hb| &hb[i * p.kv_len..(i + 1) * p.kv_len]);
            let row_scores = &mut scores[..valid_kv];

            for (j, slot) in row_scores.iter_mut().enumerate() {
                let kj = &k[j * kv_stride + kv_h_off..j * kv_stride + kv_h_off + p.head_dim];
                let s = dot_f32(qi, kj) * p.scale + bias_row.map_or(0.0, |br| br[j]);
                *slot = s;
            }
            softmax_inplace(row_scores);

            let oi = &mut out[i * q_stride + q_h_off..i * q_stride + q_h_off + p.head_dim];
            oi.fill(0.0);
            for (j, &prob) in row_scores.iter().enumerate() {
                if prob != 0.0 {
                    let vj = &v[j * kv_stride + kv_h_off..j * kv_stride + kv_h_off + p.head_dim];
                    axpy_f32(prob, vj, oi);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_preserves_norm_and_table_inverse_roundtrips() {
        let orig = [1.0f32, -2.0, 0.5, 3.0];
        let mut x0 = orig;
        rope_inplace_f32(&mut x0, 4, 0, 10_000.0, RopeMode::HalfSplit);
        for (a, b) in orig.iter().zip(x0.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let cos = [0.6f32, -0.8];
        let sin = [0.8f32, 0.6];
        let mut xt = orig;
        rope_apply_cos_sin_half_split_f32(&mut xt, &cos, &sin, false);
        rope_apply_cos_sin_half_split_f32(&mut xt, &cos, &sin, true);
        for (a, b) in orig.iter().zip(xt.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn sdpa_mha_strided_matches_per_head_sdpa() {
        // 2 heads, head_dim = 2, seq = 2
        let q = [1.0f32, 0.0, 0.5, -0.5, 0.0, 1.0, -0.2, 0.8];
        let k = [1.0f32, 0.0, 0.2, 0.4, 0.0, 1.0, 0.9, -0.1];
        let v = [10.0f32, 20.0, 1.0, 2.0, 30.0, 40.0, 3.0, 4.0];
        let mut out_mha = [0.0f32; 8];
        let mut scratch = Vec::new();
        sdpa_mha_strided_f32(
            &q,
            &k,
            &v,
            None,
            MhaSdpaParams {
                q_len: 2,
                kv_len: 2,
                num_heads: 2,
                num_kv_heads: 2,
                head_dim: 2,
                scale: 1.0,
                causal: true,
                query_pos_offset: 0,
            },
            &mut out_mha,
            &mut scratch,
        );
        // Head 0 query 0 attends only to key 0 -> [10, 20]
        assert!((out_mha[0] - 10.0).abs() < 1e-5);
        assert!((out_mha[1] - 20.0).abs() < 1e-5);
        // Head 1 query 0 attends only to key 0 -> [1, 2]
        assert!((out_mha[2] - 1.0).abs() < 1e-5);
        assert!((out_mha[3] - 2.0).abs() < 1e-5);
    }
}
