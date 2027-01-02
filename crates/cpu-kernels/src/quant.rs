//! Quantized weight dequantization and fused/tiled quantized linear microkernels (`clade:DES-605`).
//!
//! Covers:
//! - MLX-style group affine 4-bit / 8-bit row dequantization (`bf16` bit-level scales/biases)
//! - Single-row Q8 / Q4 dequantization helpers (`dequant_row_q8`, `dequant_row_q4_group`)
//! - Per-channel symmetric INT8 linear projection (`linear_q8_per_channel_*`) with SIMD128
//!   `dot_f32_i8` and 16-row tiled 4×4 SIMD GEMM for batched sequences (`t_len >= 4`)
//! - Group-quantized signed 4-bit nibble linear projection (`linear_q4_group_vec` and 16-row tiled
//!   SIMD GEMM `linear_q4_group_batch`)
//! - 4D Vector Quantization (`linear_vq4d_vec`) and 2-stage Residual VQ (`linear_rvq4d_vec`)

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_splat, i32x4};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::fma_x4;
use crate::{
    math::bf16_bits_to_f32,
    packed_gemm::{EpilogueAct, linear_batch_packed, pack_rhs_f32, packed_rhs_len},
};
pub use crate::{
    quant_i8::{
        dot_i8, linear_q8_i8_batch_prequant, linear_q8_i8_subset, linear_q8_i8_subset_pair,
        linear_q8_i8_vec, linear_q8_i8_vec_prequant, quantize_vec_i8,
    },
    quant_packed::{
        PackedQ4Rhs, dequant_row_q4_packed, linear_q4_group_batch_prequant_row_range,
        linear_q4_group_vec_prequant, linear_q4_packed_batch, linear_q4_packed_batch_prequant,
        linear_q4_packed_batch_prequant_row_range, linear_q4_packed_vec,
        linear_q4_packed_vec_prequant, pack_q4_rhs_4row,
    },
    quant_q4_split16::{
        dequant_row_q4_split16_g64, dot_q4_split16_g64_i8, linear_q4_split16_g64_batch_prequant,
        linear_q4_split16_g64_subset, linear_q4_split16_g64_subset_pair,
        linear_q4_split16_g64_vec_prequant,
    },
    quant_sdot::{QuantizedActivationsI8, quantize_activations_group_i8},
};

/// Number of output rows dequantized per L2-resident tile during batched Q4/Q8 GEMM.
const QUANT_TILE_ROWS: usize = 16;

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

/// Dequantizes one symmetric per-channel INT8 row into `dst`.
#[inline]
pub fn dequant_row_q8(q_row: &[i8], scale: f32, dst: &mut [f32]) {
    for (d, &q) in dst.iter_mut().zip(q_row.iter()) {
        *d = f32::from(q) * scale;
    }
}

/// Dequantizes one offset-binary 4-bit group-quantized row (`val = (nibble as i32 - 8) * scale`)
/// into `dst[..cols]` (16-nibble SIMD128 vectorized on `wasm32`).
#[inline]
pub fn dequant_row_q4_group(
    packed_row: &[u8],
    scales_row: &[f32],
    cols: usize,
    group_size: usize,
    dst: &mut [f32],
) {
    if cols == 0 || group_size == 0 || dst.len() < cols {
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        crate::quant_sdot::dequant_row_q4_group_simd128(
            packed_row, scales_row, cols, group_size, dst,
        );
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (g, &sc) in scales_row.iter().enumerate() {
            let k0 = g * group_size;
            let k1 = (k0 + group_size).min(cols);
            let mut k = k0;
            while k + 1 < k1 {
                let byte = packed_row[k >> 1];
                dst[k] = ((byte & 0x0f) as i32 - 8) as f32 * sc;
                dst[k + 1] = ((byte >> 4) as i32 - 8) as f32 * sc;
                k += 2;
            }
        }
    }
}

/// Computes `dot(x, w_i8)` using 4-wide `wasm32::simd128` FMA on WebAssembly, native `pulp`
/// AVX2/NEON runtime SIMD when enabled, or 4-way unrolled accumulation otherwise.
#[inline]
#[must_use]
pub fn dot_f32_i8(x: &[f32], w: &[i8]) -> f32 {
    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        crate::quant_packed::dot_f32_i8_pulp(x, w)
    }
    #[cfg(not(all(feature = "pulp", not(target_arch = "wasm32"))))]
    {
        let n = x.len().min(w.len());
        let (xc, xr) = x[..n].as_chunks::<4>();
        let (wc, wr) = w[..n].as_chunks::<4>();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let mut acc = f32x4_splat(0.0);
            for (&xv, &wv) in xc.iter().zip(wc.iter()) {
                let vx = f32x4(xv[0], xv[1], xv[2], xv[3]);
                let vi = i32x4(
                    i32::from(wv[0]),
                    i32::from(wv[1]),
                    i32::from(wv[2]),
                    i32::from(wv[3]),
                );
                acc = fma_x4(vx, f32x4_convert_i32x4(vi), acc);
            }
            let mut sum = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            for (&xv, &wv) in xr.iter().zip(wr.iter()) {
                sum += xv * f32::from(wv);
            }
            sum
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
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
    }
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
    if in_dim == 0 || out_dim == 0 {
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if in_dim >= 16 {
        crate::quant_packed::linear_q8_per_channel_vec_sdot(
            x, in_dim, w_i8, scales, out_dim, bias, out,
        );
        return;
    }
    for r in 0..out_dim {
        let row = &w_i8[r * in_dim..(r + 1) * in_dim];
        let b = bias.map_or(0.0, |bs| bs[r]);
        out[r] = dot_f32_i8(x, row).mul_add(scales[r], b);
    }
}

/// Batch symmetric per-channel INT8 linear layer over `t_len` rows with caller-reused scratch.
///
/// For `t_len >= 4`, dequantizes output rows in L2-resident tiles of 16 and executes the 4×4
/// register-tiled SIMD GEMM [`linear_batch`], amortizing weight unpacking across all tokens.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_per_channel_batch_with_scratch(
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
    scratch: &mut Vec<f32>,
) {
    if t_len == 0 || out_dim == 0 || in_dim == 0 {
        return;
    }
    if t_len < 4 {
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
        return;
    }

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if t_len >= 4 && in_dim >= 16 {
        crate::quant_sdot::linear_q8_per_channel_batch_sdot(
            x, x_stride, t_len, in_dim, w_i8, scales, out_dim, bias, out, accumulate,
        );
        return;
    }

    let tile_w_len = QUANT_TILE_ROWS * in_dim;
    let tile_p_len = packed_rhs_len(QUANT_TILE_ROWS, in_dim);
    let tile_o_len = t_len * QUANT_TILE_ROWS;
    if scratch.len() < tile_w_len + tile_p_len + tile_o_len {
        scratch.resize(tile_w_len + tile_p_len + tile_o_len, 0.0);
    }
    let (w_tile, rest) = scratch.split_at_mut(tile_w_len);
    let (w_pack, o_tile) = rest.split_at_mut(tile_p_len);

    let mut r0 = 0usize;
    while r0 < out_dim {
        let nr = (out_dim - r0).min(QUANT_TILE_ROWS);
        for dr in 0..nr {
            let r = r0 + dr;
            dequant_row_q8(
                &w_i8[r * in_dim..(r + 1) * in_dim],
                scales[r],
                &mut w_tile[dr * in_dim..(dr + 1) * in_dim],
            );
        }
        let p_len = packed_rhs_len(nr, in_dim);
        pack_rhs_f32(&w_tile[..nr * in_dim], nr, in_dim, &mut w_pack[..p_len]);
        let b_slice = bias.map(|bs| &bs[r0..r0 + nr]);
        let tile_out = &mut o_tile[..t_len * nr];
        linear_batch_packed(
            x,
            x_stride,
            t_len,
            in_dim,
            &w_pack[..p_len],
            nr,
            b_slice,
            tile_out,
            false,
            EpilogueAct::None,
        );
        for t in 0..t_len {
            let src = &tile_out[t * nr..(t + 1) * nr];
            let dst = &mut out[t * out_dim + r0..t * out_dim + r0 + nr];
            if accumulate {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        r0 += nr;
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
    let mut scratch = Vec::new();
    linear_q8_per_channel_batch_with_scratch(
        x,
        x_stride,
        t_len,
        in_dim,
        w_i8,
        scales,
        out_dim,
        bias,
        out,
        accumulate,
        &mut scratch,
    );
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
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if in_dim.is_multiple_of(group_size) && group_size.is_multiple_of(16) {
        crate::quant_sdot::linear_q4_group_vec_sdot(
            x, in_dim, w_packed, scales, group_size, out_dim, bias, out,
        );
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(target_feature = "relaxed-simd")
    ))]
    if in_dim.is_multiple_of(group_size) && group_size.is_multiple_of(16) {
        crate::quant_packed::linear_q4_group_vec_simd128(
            x, in_dim, w_packed, scales, group_size, out_dim, bias, out,
        );
        return;
    }
    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        crate::quant_packed::linear_q4_group_vec_pulp(
            x, in_dim, w_packed, scales, group_size, out_dim, bias, out,
        );
    }
    #[cfg(not(all(feature = "pulp", not(target_arch = "wasm32"))))]
    {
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
                    let byte = row[k >> 1];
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
}

/// Batch group-quantized signed 4-bit linear layer over `t_len` rows using 16-row tiled
/// dequantization + 4×4 register-tiled SIMD GEMM ([`linear_batch`]).
///
/// Dequantizes each weight row tile once per batch rather than once per token, yielding `10–15×`
/// speedups on batched Transformer / BERT encoders in WebAssembly.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_group_batch(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w_packed: &[u8],
    scales: &[f32],
    group_size: usize,
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
    scratch: &mut Vec<f32>,
) {
    if t_len == 0
        || out_dim == 0
        || in_dim == 0
        || group_size == 0
        || !in_dim.is_multiple_of(2)
        || !group_size.is_multiple_of(2)
    {
        return;
    }
    if t_len < 4 && !accumulate {
        for t in 0..t_len {
            let xt = &x[t * x_stride..t * x_stride + in_dim];
            let ot = &mut out[t * out_dim..(t + 1) * out_dim];
            linear_q4_group_vec(xt, in_dim, w_packed, scales, group_size, out_dim, bias, ot);
        }
        return;
    }

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if t_len >= 4 && in_dim.is_multiple_of(group_size) && group_size.is_multiple_of(16) {
        crate::quant_sdot::linear_q4_group_batch_sdot(
            x, x_stride, t_len, in_dim, w_packed, scales, group_size, out_dim, bias, out,
            accumulate,
        );
        return;
    }

    let bytes_per_row = in_dim / 2;
    let groups_per_row = in_dim.div_ceil(group_size);
    let tile_w_len = QUANT_TILE_ROWS * in_dim;
    let tile_p_len = packed_rhs_len(QUANT_TILE_ROWS, in_dim);
    let tile_o_len = t_len * QUANT_TILE_ROWS;
    if scratch.len() < tile_w_len + tile_p_len + tile_o_len {
        scratch.resize(tile_w_len + tile_p_len + tile_o_len, 0.0);
    }
    let (w_tile, rest) = scratch.split_at_mut(tile_w_len);
    let (w_pack, o_tile) = rest.split_at_mut(tile_p_len);

    let mut r0 = 0usize;
    while r0 < out_dim {
        let nr = (out_dim - r0).min(QUANT_TILE_ROWS);
        for dr in 0..nr {
            let r = r0 + dr;
            dequant_row_q4_group(
                &w_packed[r * bytes_per_row..(r + 1) * bytes_per_row],
                &scales[r * groups_per_row..(r + 1) * groups_per_row],
                in_dim,
                group_size,
                &mut w_tile[dr * in_dim..(dr + 1) * in_dim],
            );
        }
        let p_len = packed_rhs_len(nr, in_dim);
        pack_rhs_f32(&w_tile[..nr * in_dim], nr, in_dim, &mut w_pack[..p_len]);
        let b_slice = bias.map(|bs| &bs[r0..r0 + nr]);
        let tile_out = &mut o_tile[..t_len * nr];
        linear_batch_packed(
            x,
            x_stride,
            t_len,
            in_dim,
            &w_pack[..p_len],
            nr,
            b_slice,
            tile_out,
            false,
            EpilogueAct::None,
        );
        for t in 0..t_len {
            let src = &tile_out[t * nr..(t + 1) * nr];
            let dst = &mut out[t * out_dim + r0..t * out_dim + r0 + nr];
            if accumulate {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        r0 += nr;
    }
}

/// Prepares [`QuantizedActivationsI8`] for shared Q4 projections (e.g. Transformer `Q`, `K`, `V`).
///
/// Under WebAssembly `relaxed-simd`, quantizes `x[t_len, in_dim]` into signed INT8 once so all
/// projections reuse it with zero redundant quantization. On baseline WASM and native targets,
/// records only shape metadata in `O(1)` with zero activation quantization overhead.
#[inline]
pub fn prepare_q4_activations_i8(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    group_size: usize,
    dst: &mut QuantizedActivationsI8,
) {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if t_len >= 1 && in_dim.is_multiple_of(group_size) && group_size.is_multiple_of(16) {
        quantize_activations_group_i8(x, x_stride, t_len, in_dim, group_size, dst);
        return;
    }
    let _ = (x, x_stride);
    dst.t_len = t_len;
    dst.in_dim = in_dim;
    dst.group_size = group_size;
}

/// Batch group-quantized signed 4-bit linear layer reusing pre-quantized activations from
/// [`prepare_q4_activations_i8`] / [`quantize_activations_group_i8`].
///
/// Under WebAssembly `relaxed-simd`, dispatches directly to the 2-row × 4-token `SDOT`/`VNNI`
/// microkernel without re-quantizing `x`; on other targets falls back transparently to
/// [`linear_q4_group_batch`].
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_group_batch_prequant(
    x: &[f32],
    x_stride: usize,
    xq: &QuantizedActivationsI8,
    w_packed: &[u8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
    scratch: &mut Vec<f32>,
) {
    if xq.t_len == 0
        || out_dim == 0
        || xq.in_dim == 0
        || xq.group_size == 0
        || !xq.in_dim.is_multiple_of(2)
        || !xq.group_size.is_multiple_of(2)
    {
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if xq.t_len >= 4
        && xq.in_dim.is_multiple_of(xq.group_size)
        && xq.group_size.is_multiple_of(16)
        && xq.data.len() >= xq.t_len * xq.in_dim
    {
        crate::quant_sdot::linear_q4_group_batch_sdot_prequant(
            xq, w_packed, scales, out_dim, bias, out, accumulate,
        );
        return;
    }
    linear_q4_group_batch(
        x,
        x_stride,
        xq.t_len,
        xq.in_dim,
        w_packed,
        scales,
        xq.group_size,
        out_dim,
        bias,
        out,
        accumulate,
        scratch,
    );
}

/// Finds the nearest vector in `codebook[num_codes, dim]` to `x[dim]` under squared Euclidean
/// distance using SIMD128 `dot_f32` (`||x - c||^2 = ||x||^2 + ||c||^2 - 2 dot(x, c)`).
///
/// Returns `(best_index, best_dist_sq)`. Used by neural audio codecs (`SNAC`, `EnCodec`, `DAC`)
/// and VQ-VAE encoders.
#[inline]
#[must_use]
pub fn vq_encode_nearest_l2_f32(
    x: &[f32],
    codebook: &[f32],
    codebook_norm_sq: Option<&[f32]>,
    dim: usize,
    num_codes: usize,
) -> (usize, f32) {
    if dim == 0 || num_codes == 0 {
        return (0, 0.0);
    }
    let x_norm_sq = crate::simd::sum_sq_f32(&x[..dim]);
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for idx in 0..num_codes {
        let cb = &codebook[idx * dim..(idx + 1) * dim];
        let c_norm = codebook_norm_sq.map_or_else(|| crate::simd::sum_sq_f32(cb), |ns| ns[idx]);
        let dist = (x_norm_sq + c_norm - 2.0 * crate::simd::dot_f32(&x[..dim], cb)).max(0.0);
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    (best_idx, best_dist)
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
        let w4 = [0x7654_3210u32];
        let mut dst4 = [0.0f32; 8];
        dequant_row_mlx_affine_bf16_bits(&w4, &scales, &biases, 0, k, 4, 8, &mut dst4);
        for (i, &v) in dst4.iter().enumerate() {
            assert!((v - ((i as f32) * 0.5 - 2.0)).abs() < 1e-5);
        }

        let w8 = [0x0302_0100u32, 0x0706_0504u32];
        let mut dst8 = [0.0f32; 8];
        dequant_row_mlx_affine_bf16_bits(&w8, &scales, &biases, 0, k, 8, 8, &mut dst8);
        for (i, &v) in dst8.iter().enumerate() {
            assert!((v - ((i as f32) * 0.5 - 2.0)).abs() < 1e-5);
        }
    }

    #[test]
    fn q8_q4_batch_and_rvq4d_match_reference() {
        let x = [1.0f32, -2.0, 0.5, 4.0];
        let w_i8 = [2i8, -1, 4, 3, -2, 0, 2, -1];
        let scales = [0.5f32, 0.25];
        let bias = [0.1f32, -0.2];
        let mut out = [0.0f32; 2];
        linear_q8_per_channel_vec(&x, 4, &w_i8, &scales, 2, Some(&bias), &mut out);
        assert!((out[0] - 9.1).abs() < 1e-5);
        assert!((out[1] - (-1.45)).abs() < 1e-5);

        // Verify batched Q8 (t_len = 5 >= 4 tiled SIMD path) matches vec path
        let x5: Vec<f32> = (0..5 * 4).map(|i| (i as f32) * 0.3 - 1.5).collect();
        let mut out_q8_batch = vec![0.0f32; 5 * 2];
        linear_q8_per_channel_batch(
            &x5,
            4,
            5,
            4,
            &w_i8,
            &scales,
            2,
            Some(&bias),
            &mut out_q8_batch,
            false,
        );
        for t in 0..5 {
            let mut ref_v = [0.0f32; 2];
            linear_q8_per_channel_vec(
                &x5[t * 4..(t + 1) * 4],
                4,
                &w_i8,
                &scales,
                2,
                Some(&bias),
                &mut ref_v,
            );
            assert!((out_q8_batch[t * 2] - ref_v[0]).abs() < 1e-4);
            assert!((out_q8_batch[t * 2 + 1] - ref_v[1]).abs() < 1e-4);
        }

        // Verify batched Q4 (t_len = 6 >= 4 tiled SIMD path) matches vec path
        let w_q4 = [
            9u8 | (7u8 << 4),
            10u8 | (6u8 << 4),
            11u8 | (5u8 << 4),
            8u8 | (9u8 << 4),
        ];
        let s_q4 = [0.5f32, 0.25];
        let x6: Vec<f32> = (0..6 * 4).map(|i| (i as f32) * 0.2 - 1.0).collect();
        let mut out_q4_batch = vec![0.0f32; 6 * 2];
        let mut scratch = Vec::new();
        linear_q4_group_batch(
            &x6,
            4,
            6,
            4,
            &w_q4,
            &s_q4,
            4,
            2,
            Some(&bias),
            &mut out_q4_batch,
            false,
            &mut scratch,
        );
        for t in 0..6 {
            let mut ref_v = [0.0f32; 2];
            linear_q4_group_vec(
                &x6[t * 4..(t + 1) * 4],
                4,
                &w_q4,
                &s_q4,
                4,
                2,
                Some(&bias),
                &mut ref_v,
            );
            assert!((out_q4_batch[t * 2] - ref_v[0]).abs() < 1e-4);
            assert!((out_q4_batch[t * 2 + 1] - ref_v[1]).abs() < 1e-4);
        }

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
        assert!((out_rvq[0] - (-5.0)).abs() < 1e-5);
    }
}
