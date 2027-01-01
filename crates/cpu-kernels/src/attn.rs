//! Single-head and zero-copy strided multi-head Rotary Position Embedding (`RoPE`) and Scaled
//! Dot-Product Attention (`SDPA`) pure-slice microkernels (`clade:DES-605`).

use crate::{
    math::{powf_fast, sin_cos_fast},
    packed_gemm::{EpilogueAct, linear_batch_packed, pack_rhs_f32, packed_rhs_len},
    simd::{axpy_f32, dot_f32, scale_slice_f32, softmax_inplace},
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

    // Long-sequence tiled 4x8 packed GEMM path (3-5x faster for Whisper T=400 & ViT T=257..1370)
    if p.q_len >= 32 && p.kv_len >= 32 {
        sdpa_mha_tiled_gemm_f32(q, k, v, attn_bias, p, out, scores_scratch);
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

/// Long-sequence blocked 4×8 outer-product GEMM Multi-Head / GQA Attention.
///
/// Packs each KV head's `K_h [kv_len, D]` and `V_h^T [D, kv_len]` once and processes queries in
/// L2-resident tiles of 64 via [`linear_batch_packed`], avoiding `O(T^2)` strided cache misses.
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn sdpa_mha_tiled_gemm_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_bias: Option<&[f32]>,
    p: MhaSdpaParams,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    const Q_TILE: usize = 64;
    let d = p.head_dim;
    let kv_len = p.kv_len;
    let q_stride = p.num_heads * d;
    let kv_stride = p.num_kv_heads * d;
    let gqa_ratio = p.num_heads / p.num_kv_heads;
    let bias_plane = p.q_len * kv_len;

    let q_tile_len = Q_TILE * d;
    let o_tile_len = Q_TILE * d;
    let scores_len = Q_TILE * kv_len;
    let kh_len = kv_len * d;
    let kh_pack_len = packed_rhs_len(kv_len, d);
    let vt_len = d * kv_len;
    let vt_pack_len = packed_rhs_len(d, kv_len);
    let needed = q_tile_len + o_tile_len + scores_len + kh_len + kh_pack_len + vt_len + vt_pack_len;
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }

    let (q_tile, rest) = scratch.split_at_mut(q_tile_len);
    let (o_tile, rest) = rest.split_at_mut(o_tile_len);
    let (scores_buf, rest) = rest.split_at_mut(scores_len);
    let (kh_buf, rest) = rest.split_at_mut(kh_len);
    let (kh_pack, rest) = rest.split_at_mut(kh_pack_len);
    let (vt_buf, vt_pack_all) = rest.split_at_mut(vt_len);
    let vt_pack = &mut vt_pack_all[..vt_pack_len];

    let mut loaded_kv_h = usize::MAX;
    for h in 0..p.num_heads {
        let kv_h = h / gqa_ratio;
        let q_h_off = h * d;
        let kv_h_off = kv_h * d;

        if kv_h != loaded_kv_h {
            for j in 0..kv_len {
                let k_src = &k[j * kv_stride + kv_h_off..j * kv_stride + kv_h_off + d];
                kh_buf[j * d..(j + 1) * d].copy_from_slice(k_src);
                let v_src = &v[j * kv_stride + kv_h_off..j * kv_stride + kv_h_off + d];
                for dim in 0..d {
                    vt_buf[dim * kv_len + j] = v_src[dim];
                }
            }
            pack_rhs_f32(kh_buf, kv_len, d, kh_pack);
            pack_rhs_f32(vt_buf, d, kv_len, vt_pack);
            loaded_kv_h = kv_h;
        }

        let head_bias = attn_bias.map(|b| {
            if b.len() >= (h + 1) * bias_plane {
                &b[h * bias_plane..(h + 1) * bias_plane]
            } else {
                &b[..bias_plane]
            }
        });

        let mut q0 = 0usize;
        while q0 < p.q_len {
            let qb = (p.q_len - q0).min(Q_TILE);
            for qi in 0..qb {
                q_tile[qi * d..(qi + 1) * d].copy_from_slice(
                    &q[(q0 + qi) * q_stride + q_h_off..(q0 + qi) * q_stride + q_h_off + d],
                );
            }

            let sc_slice = &mut scores_buf[..qb * kv_len];
            linear_batch_packed(
                &q_tile[..qb * d],
                d,
                qb,
                d,
                kh_pack,
                kv_len,
                None,
                sc_slice,
                false,
                EpilogueAct::None,
            );

            for qi in 0..qb {
                let abs_q = q0 + qi;
                let row = &mut sc_slice[qi * kv_len..(qi + 1) * kv_len];
                scale_slice_f32(row, p.scale);
                if let Some(hb) = head_bias {
                    let br = &hb[abs_q * kv_len..(abs_q + 1) * kv_len];
                    for (s, &b) in row.iter_mut().zip(br.iter()) {
                        *s += b;
                    }
                }
                if p.causal {
                    let valid = (p.query_pos_offset + abs_q + 1).min(kv_len);
                    softmax_inplace(&mut row[..valid]);
                    row[valid..].fill(0.0);
                } else {
                    softmax_inplace(row);
                }
            }

            let o_slice = &mut o_tile[..qb * d];
            linear_batch_packed(
                sc_slice,
                kv_len,
                qb,
                kv_len,
                vt_pack,
                d,
                None,
                o_slice,
                false,
                EpilogueAct::None,
            );

            for qi in 0..qb {
                out[(q0 + qi) * q_stride + q_h_off..(q0 + qi) * q_stride + q_h_off + d]
                    .copy_from_slice(&o_slice[qi * d..(qi + 1) * d]);
            }
            q0 += qb;
        }
    }
}

/// Multi-Head / GQA Scaled Dot-Product Attention with an optional sliding attention window.
///
/// - `window_size == 0`: delegates directly to [`sdpa_mha_strided_f32`] (full attention).
/// - `window_size > 0 && causal`: query at `pos = query_pos_offset + i` attends only to keys in
///   `[pos.saturating_sub(window_size - 1) ..= pos]` (GPT-Neo / TinyStories / Mistral / Gemma).
/// - `window_size > 0 && !causal`: query at `pos` attends to symmetric local keys in
///   `[pos.saturating_sub(half) ..= (pos + half).min(kv_len - 1)]` where `half = window_size / 2`
///   (ModernBERT / Ettin local attention).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_mha_windowed_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attn_bias: Option<&[f32]>,
    p: MhaSdpaParams,
    window_size: usize,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    if window_size == 0 {
        sdpa_mha_strided_f32(q, k, v, attn_bias, p, out, scores_scratch);
        return;
    }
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
    let half_w = window_size / 2;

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
            let pos = p.query_pos_offset + i;
            let (k_start, k_end) = if p.causal {
                let end = (pos + 1).min(p.kv_len);
                let start = pos.saturating_sub(window_size - 1).min(end);
                (start, end)
            } else {
                let start = pos.saturating_sub(half_w).min(p.kv_len);
                let end = (pos + half_w + 1).min(p.kv_len);
                (start, end)
            };
            let oi = &mut out[i * q_stride + q_h_off..i * q_stride + q_h_off + p.head_dim];
            oi.fill(0.0);
            if k_start >= k_end {
                continue;
            }
            let qi = &q[i * q_stride + q_h_off..i * q_stride + q_h_off + p.head_dim];
            let bias_row = head_bias.map(|hb| &hb[i * p.kv_len..(i + 1) * p.kv_len]);
            let win_len = k_end - k_start;
            let row_scores = &mut scores[..win_len];
            for (di, slot) in row_scores.iter_mut().enumerate() {
                let j = k_start + di;
                let kj = &k[j * kv_stride + kv_h_off..j * kv_stride + kv_h_off + p.head_dim];
                *slot = dot_f32(qi, kj) * p.scale + bias_row.map_or(0.0, |br| br[j]);
            }
            softmax_inplace(row_scores);
            for (di, &prob) in row_scores.iter().enumerate() {
                if prob != 0.0 {
                    let j = k_start + di;
                    let vj = &v[j * kv_stride + kv_h_off..j * kv_stride + kv_h_off + p.head_dim];
                    axpy_f32(prob, vj, oi);
                }
            }
        }
    }
}

/// Zero-copy single-token (`q_len = 1`) Multi-Head / GQA KV-cache decode step with optional
/// causal sliding window (`window_size == 0` attends to all `kv_len` cached positions).
#[allow(clippy::too_many_arguments)]
pub fn sdpa_mha_kv_cache_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    kv_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    window_size: usize,
    out: &mut [f32],
    scores_scratch: &mut Vec<f32>,
) {
    sdpa_mha_windowed_f32(
        q,
        k_cache,
        v_cache,
        None,
        MhaSdpaParams {
            q_len: 1,
            kv_len,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            causal: true,
            query_pos_offset: kv_len.saturating_sub(1),
        },
        window_size,
        out,
        scores_scratch,
    );
}

/// Computes the T5 logarithmic relative position bucket index (`[0..num_buckets)`) matching
/// Hugging Face `T5Attention._relative_position_bucket` with zero `libm` dependency.
#[inline]
#[must_use]
pub fn t5_relative_position_bucket(
    relative_position: isize,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let mut bucket = 0usize;
    let mut n_buckets = num_buckets;
    let rel: usize = if bidirectional {
        n_buckets /= 2;
        if relative_position > 0 {
            bucket += n_buckets;
        }
        relative_position.unsigned_abs()
    } else {
        (-relative_position).max(0) as usize
    };

    let max_exact = n_buckets / 2;
    if rel < max_exact {
        bucket + rel
    } else {
        let log_ratio = crate::math::ln_f64((rel as f64) / (max_exact as f64))
            / crate::math::ln_f64((max_distance as f64) / (max_exact as f64));
        let val = max_exact + (log_ratio * ((n_buckets - max_exact) as f64)) as usize;
        bucket + val.min(n_buckets - 1)
    }
}

/// Fills a per-head T5 relative position bias tensor `[num_heads, q_len, kv_len]` from a learned
/// bucket table `rel_bias_table[num_buckets, num_heads]`.
#[allow(clippy::too_many_arguments)]
pub fn fill_t5_rel_pos_bias_f32(
    rel_bias_table: &[f32],
    num_buckets: usize,
    num_heads: usize,
    q_len: usize,
    kv_len: usize,
    bidirectional: bool,
    max_distance: usize,
    out: &mut [f32],
) {
    let plane = q_len * kv_len;
    for qi in 0..q_len {
        for ki in 0..kv_len {
            let b = t5_relative_position_bucket(
                (ki as isize) - (qi as isize),
                bidirectional,
                num_buckets,
                max_distance,
            );
            let row = &rel_bias_table[b * num_heads..(b + 1) * num_heads];
            for (h, &val) in row.iter().enumerate() {
                out[h * plane + qi * kv_len + ki] = val;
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

    #[test]
    fn sdpa_mha_tiled_gemm_matches_reference_causal_and_bidirectional() {
        let q_len = 40;
        let kv_len = 36;
        let num_heads = 3;
        let num_kv_heads = 3;
        let d = 16;
        let q: Vec<f32> = (0..q_len * num_heads * d)
            .map(|i| ((i * 7) as f32 * 0.03).sin() * 0.5)
            .collect();
        let k: Vec<f32> = (0..kv_len * num_kv_heads * d)
            .map(|i| ((i * 11) as f32 * 0.02).cos() * 0.5)
            .collect();
        let v: Vec<f32> = (0..kv_len * num_kv_heads * d)
            .map(|i| ((i * 5) as f32 * 0.04).sin())
            .collect();
        let scale = 1.0 / (d as f32).sqrt();

        for causal in [false, true] {
            let mut got = vec![0.0f32; q_len * num_heads * d];
            let mut scratch = Vec::new();
            sdpa_mha_strided_f32(
                &q,
                &k,
                &v,
                None,
                MhaSdpaParams {
                    q_len,
                    kv_len,
                    num_heads,
                    num_kv_heads,
                    head_dim: d,
                    scale,
                    causal,
                    query_pos_offset: 0,
                },
                &mut got,
                &mut scratch,
            );
            let mut ref_out = vec![0.0f32; q_len * num_heads * d];
            let mut scores = vec![0.0f32; kv_len];
            for h in 0..num_heads {
                for qi in 0..q_len {
                    let q_off = qi * num_heads * d + h * d;
                    let valid = if causal { (qi + 1).min(kv_len) } else { kv_len };
                    for (ki, score) in scores.iter_mut().enumerate().take(valid) {
                        let k_off = ki * num_kv_heads * d + h * d;
                        *score = dot_f32(&q[q_off..q_off + d], &k[k_off..k_off + d]) * scale;
                    }
                    softmax_inplace(&mut scores[..valid]);
                    for j in 0..d {
                        let mut acc = 0.0f32;
                        for (ki, &w) in scores[..valid].iter().enumerate() {
                            acc += w * v[ki * num_kv_heads * d + h * d + j];
                        }
                        ref_out[q_off + j] = acc;
                    }
                }
            }
            for (a, b) in got.iter().zip(ref_out.iter()) {
                assert!((a - b).abs() < 1e-4, "causal={causal}: got={a}, ref={b}");
            }
        }
    }

    #[test]
    fn windowed_kv_cache_and_t5_rel_pos_bias_work() {
        let q = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let k = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let v = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        let mut out = [0.0f32; 6];
        let mut scratch = Vec::new();
        sdpa_mha_windowed_f32(
            &q,
            &k,
            &v,
            None,
            MhaSdpaParams {
                q_len: 3,
                kv_len: 3,
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: 2,
                scale: 1.0,
                causal: true,
                query_pos_offset: 0,
            },
            1,
            &mut out,
            &mut scratch,
        );
        for (a, b) in out.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let mut dec_out = [0.0f32; 2];
        sdpa_mha_kv_cache_f32(
            &q[4..6],
            &k,
            &v,
            3,
            1,
            1,
            2,
            1.0,
            1,
            &mut dec_out,
            &mut scratch,
        );
        assert!((dec_out[0] - 50.0).abs() < 1e-5);
        assert!((dec_out[1] - 60.0).abs() < 1e-5);

        assert_eq!(t5_relative_position_bucket(0, true, 32, 128), 0);
        assert_eq!(t5_relative_position_bucket(-3, true, 32, 128), 3);
        assert_eq!(t5_relative_position_bucket(3, true, 32, 128), 19);
        assert_eq!(t5_relative_position_bucket(10, false, 32, 128), 0);
        assert_eq!(t5_relative_position_bucket(-5, false, 32, 128), 5);

        let table: Vec<f32> = (0..32 * 2).map(|i| i as f32 * 0.1).collect();
        let mut bias = vec![0.0f32; 2 * 4 * 4];
        fill_t5_rel_pos_bias_f32(&table, 32, 2, 4, 4, true, 128, &mut bias);
        assert!((bias[0] - table[0]).abs() < 1e-6);
        assert!((bias[16] - table[1]).abs() < 1e-6);
    }
}
