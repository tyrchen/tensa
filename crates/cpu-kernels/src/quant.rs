//! Quantized weight dequantization and fused quantized linear microkernels (`clade:DES-605`).
//!
//! Covers:
//! - MLX-style group affine 4-bit / 8-bit row dequantization (`bf16` bit-level scales/biases)
//! - Per-channel symmetric INT8 linear projection (`linear_q8_per_channel_*`)
//! - Group-quantized signed 4-bit nibble linear projection (`linear_q4_group_vec`)
//! - 4D Vector Quantization (`linear_vq4d_vec`) and 2-stage Residual VQ (`linear_rvq4d_vec`)

use crate::math::bf16_bits_to_f32;

/// Dequantizes a single row of MLX-packed 4-bit or 8-bit affine quantized weights with `bf16`
/// bit-pattern (`u16`) scales and biases into `dst[..k]`.
///
/// Matches `tensa-ops` MLX affine layout:
/// - `bits == 4`: 8 nibbles packed per `u32` (`words_per_row = k / 8`)
/// - `bits == 8`: 4 bytes packed per `u32` (`words_per_row = k / 4`)
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dequant_row_mlx_affine_bf16_bits(
    w_q: &[u32],
    scales_bf16_bits: &[u16],
    biases_bf16_bits: &[u16],
    row: usize,
    k: usize,
    bits: u32,
    group_size: usize,
    dst: &mut [f32],
) {
    if k == 0 || group_size == 0 || dst.len() < k {
        return;
    }
    let groups_per_row = k / group_size;
    let sb_base = row * groups_per_row;
    if bits == 4 {
        let words_per_row = k / 8;
        let w_row = &w_q[row * words_per_row..(row + 1) * words_per_row];
        let words_per_group = group_size / 8;
        for g in 0..groups_per_row {
            let sc = bf16_bits_to_f32(scales_bf16_bits[sb_base + g]);
            let bi = bf16_bits_to_f32(biases_bf16_bits[sb_base + g]);
            let w_off = g * words_per_group;
            let k_off = g * group_size;
            for wi in 0..words_per_group {
                let word = w_row[w_off + wi];
                let base = k_off + wi * 8;
                for j in 0..8 {
                    let q = ((word >> (j * 4)) & 0xF) as f32;
                    dst[base + j] = q.mul_add(sc, bi);
                }
            }
        }
    } else {
        let words_per_row = k / 4;
        let w_row = &w_q[row * words_per_row..(row + 1) * words_per_row];
        let words_per_group = group_size / 4;
        for g in 0..groups_per_row {
            let sc = bf16_bits_to_f32(scales_bf16_bits[sb_base + g]);
            let bi = bf16_bits_to_f32(biases_bf16_bits[sb_base + g]);
            let w_off = g * words_per_group;
            let k_off = g * group_size;
            for wi in 0..words_per_group {
                let word = w_row[w_off + wi];
                let base = k_off + wi * 4;
                for j in 0..4 {
                    let q = ((word >> (j * 8)) & 0xFF) as f32;
                    dst[base + j] = q.mul_add(sc, bi);
                }
            }
        }
    }
}

/// Computes `dot(x, w_i8)` using 4-way unrolled integer-to-float accumulation.
#[inline]
#[must_use]
pub fn dot_f32_i8(x: &[f32], w: &[i8]) -> f32 {
    let n = x.len().min(w.len());
    let (xc, xr) = x[..n].as_chunks::<4>();
    let (wc, wr) = w[..n].as_chunks::<4>();
    let mut s = [0.0f32; 4];
    for (xv, wv) in xc.iter().zip(wc.iter()) {
        s[0] += xv[0] * f32::from(wv[0]);
        s[1] += xv[1] * f32::from(wv[1]);
        s[2] += xv[2] * f32::from(wv[2]);
        s[3] += xv[3] * f32::from(wv[3]);
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (&xv, &wv) in xr.iter().zip(wr.iter()) {
        sum += xv * f32::from(wv);
    }
    sum
}

/// Single-vector symmetric per-channel INT8 linear layer:
/// `out[r] = scales[r] * dot(x, w_i8[r]) + bias[r]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_per_channel_vec(
    x: &[f32],
    in_dim: usize,
    w_i8: &[i8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    for r in 0..out_dim {
        let row = &w_i8[r * in_dim..(r + 1) * in_dim];
        let b = bias.map_or(0.0, |bs| bs[r]);
        out[r] = dot_f32_i8(x, row).mul_add(scales[r], b);
    }
}

/// Batch symmetric per-channel INT8 linear layer over `t_len` rows.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_per_channel_batch(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w_i8: &[i8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
) {
    for t in 0..t_len {
        let xt = &x[t * x_stride..t * x_stride + in_dim];
        let ot = &mut out[t * out_dim..(t + 1) * out_dim];
        for r in 0..out_dim {
            let row = &w_i8[r * in_dim..(r + 1) * in_dim];
            let b = bias.map_or(0.0, |bs| bs[r]);
            let val = dot_f32_i8(xt, row).mul_add(scales[r], b);
            if accumulate {
                ot[r] += val;
            } else {
                ot[r] = val;
            }
        }
    }
}

/// Single-vector group-quantized signed 4-bit linear layer.
///
/// Each byte in `w_packed` stores two offset-binary nibbles (`val = (nibble as i32) - 8`),
/// low nibble first, across `in_dim` (even) columns grouped by `group_size` (even).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_group_vec(
    x: &[f32],
    in_dim: usize,
    w_packed: &[u8],
    scales: &[f32],
    group_size: usize,
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if in_dim == 0 || group_size == 0 || !in_dim.is_multiple_of(2) || !group_size.is_multiple_of(2)
    {
        return;
    }
    let bytes_per_row = in_dim / 2;
    let groups_per_row = in_dim.div_ceil(group_size);
    for r in 0..out_dim {
        let row = &w_packed[r * bytes_per_row..(r + 1) * bytes_per_row];
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut total = bias.map_or(0.0, |bs| bs[r]);
        for (g, &sc) in s_row.iter().enumerate() {
            let k0 = g * group_size;
            let k1 = (k0 + group_size).min(in_dim);
            let mut g_acc = 0.0f32;
            let mut k = k0;
            while k + 1 < k1 {
                let byte = row[k / 2];
                let q0 = ((byte & 0x0f) as i32 - 8) as f32;
                let q1 = ((byte >> 4) as i32 - 8) as f32;
                g_acc = x[k].mul_add(q0, g_acc);
                g_acc = x[k + 1].mul_add(q1, g_acc);
                k += 2;
            }
            total = g_acc.mul_add(sc, total);
        }
        out[r] = total;
    }
}

/// Single-vector 4D Vector-Quantized linear projection (`codebook`: `[num_codes, 4]`,
/// `indices`: `[out_dim, in_dim / 4]`, per-row `scales`: `[out_dim]`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn linear_vq4d_vec(
    x: &[f32],
    in_dim: usize,
    codebook: &[f32],
    indices: &[u8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let blocks = in_dim / 4;
    let x_blocks = x[..blocks * 4].as_chunks::<4>().0;
    for r in 0..out_dim {
        let idx_row = &indices[r * blocks..(r + 1) * blocks];
        let mut acc = 0.0f32;
        for (xb, &code) in x_blocks.iter().zip(idx_row.iter()) {
            let base = usize::from(code) * 4;
            acc += xb[0] * codebook[base]
                + xb[1] * codebook[base + 1]
                + xb[2] * codebook[base + 2]
                + xb[3] * codebook[base + 3];
        }
        let b = bias.map_or(0.0, |bs| bs[r]);
        out[r] = acc.mul_add(scales[r], b);
    }
}

/// Single-vector 2-stage Residual 4D-VQ linear projection (`w ~= scale * (cb0[i0] + cb1[i1])`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn linear_rvq4d_vec(
    x: &[f32],
    in_dim: usize,
    codebook0: &[f32],
    indices0: &[u8],
    codebook1: &[f32],
    indices1: &[u8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let blocks = in_dim / 4;
    let x_blocks = x[..blocks * 4].as_chunks::<4>().0;
    for r in 0..out_dim {
        let row0 = &indices0[r * blocks..(r + 1) * blocks];
        let row1 = &indices1[r * blocks..(r + 1) * blocks];
        let mut acc = 0.0f32;
        for ((xb, &c0), &c1) in x_blocks.iter().zip(row0.iter()).zip(row1.iter()) {
            let b0 = usize::from(c0) * 4;
            let b1 = usize::from(c1) * 4;
            acc += xb[0] * (codebook0[b0] + codebook1[b1])
                + xb[1] * (codebook0[b0 + 1] + codebook1[b1 + 1])
                + xb[2] * (codebook0[b0 + 2] + codebook1[b1 + 2])
                + xb[3] * (codebook0[b0 + 3] + codebook1[b1 + 3]);
        }
        let b = bias.map_or(0.0, |bs| bs[r]);
        out[r] = acc.mul_add(scales[r], b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::f32_to_bf16_bits;

    #[test]
    fn mlx_affine_dequant_4bit_and_8bit() {
        let k = 8;
        let scales = [f32_to_bf16_bits(0.5)];
        let biases = [f32_to_bf16_bits(-2.0)];
        // 4-bit packed: nibbles 0, 1, 2, 3, 4, 5, 6, 7
        let w4 = [0x7654_3210u32];
        let mut dst4 = [0.0f32; 8];
        dequant_row_mlx_affine_bf16_bits(&w4, &scales, &biases, 0, k, 4, 8, &mut dst4);
        for (i, &v) in dst4.iter().enumerate() {
            assert!((v - ((i as f32) * 0.5 - 2.0)).abs() < 1e-5);
        }

        // 8-bit packed: bytes 0..8 across 2 words
        let w8 = [0x0302_0100u32, 0x0706_0504u32];
        let mut dst8 = [0.0f32; 8];
        dequant_row_mlx_affine_bf16_bits(&w8, &scales, &biases, 0, k, 8, 8, &mut dst8);
        for (i, &v) in dst8.iter().enumerate() {
            assert!((v - ((i as f32) * 0.5 - 2.0)).abs() < 1e-5);
        }
    }

    #[test]
    fn q8_q4_and_rvq4d_match_reference() {
        let x = [1.0f32, -2.0, 0.5, 4.0];
        let w_i8 = [2i8, -1, 4, 3, -2, 0, 2, -1];
        let scales = [0.5f32, 0.25];
        let bias = [0.1f32, -0.2];
        let mut out = [0.0f32; 2];
        linear_q8_per_channel_vec(&x, 4, &w_i8, &scales, 2, Some(&bias), &mut out);
        // row0: (2 + 2 + 2 + 12) * 0.5 + 0.1 = 9.1
        assert!((out[0] - 9.1).abs() < 1e-5);
        // row1: (-2 + 0 + 1 - 4) * 0.25 - 0.2 = -1.45
        assert!((out[1] - (-1.45)).abs() < 1e-5);

        // q4: nibbles [9, 7, 10, 6] => signed [1, -1, 2, -2]
        let w_q4 = [9u8 | (7u8 << 4), 10u8 | (6u8 << 4)];
        let mut out4 = [0.0f32; 1];
        linear_q4_group_vec(&x, 4, &w_q4, &[0.5], 4, 1, None, &mut out4);
        // (1*1 + (-2)*(-1) + 0.5*2 + 4*(-2)) * 0.5 = (1 + 2 + 1 - 8) * 0.5 = -2.0
        assert!((out4[0] - (-2.0)).abs() < 1e-5);

        // rvq4d: cb0[0] + cb1[1]
        let cb0 = [1.0f32, 0.0, 2.0, -1.0];
        let cb1 = [0.0f32, 0.0, 0.0, 0.0, 0.5, 1.0, -0.5, 0.25];
        let mut out_rvq = [0.0f32; 1];
        linear_rvq4d_vec(
            &x,
            4,
            &cb0,
            &[0],
            &cb1,
            &[1],
            &[2.0],
            1,
            Some(&[0.5]),
            &mut out_rvq,
        );
        // w = [1.5, 1.0, 1.5, -0.75] -> dot = 1.5 - 2.0 + 0.75 - 3.0 = -2.75 -> *2 + 0.5 = -5.0
        assert!((out_rvq[0] - (-5.0)).abs() < 1e-5);
    }
}
