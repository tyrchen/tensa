//! WASM32 SIMD128 Q4 nibble unpacking and Relaxed-SIMD `i32x4.relaxed_dot_i8x16_i7x16_add`
//! (`SDOT` / `AVX-VNNI`) quantized batch GEMM kernels (`clade:DES-605`).
//!
//! Portable exactness invariant:
//! - In `i32x4_relaxed_dot_i8x16_i7x16_add(a, b, acc)`, operand `a` is signed `i8x16`
//!   (`[-128..127]`) and operand `b` MUST stay in `[0..127]` (`i7x16`) for identical results across
//!   ARM64 `SDOT` and x86 `VPDPBUSD`.
//! - For offset-binary Q4 weights (`val = (u4 - 8) * s_w`), raw nibbles `u4 ∈ [0..15]` satisfy `b ∈
//!   [0..127]` natively, and `sum(x_i8 * (u4 - 8)) = dot(x_i8, u4) - 8 * sum(x_i8)` yields full
//!   8-bit dynamic activation precision with zero weight FP32 conversion.
//! - For symmetric INT8 weights (`w_i8 ∈ [-128..127]`), activations are dynamically quantized to
//!   asymmetric 7-bit `x_u7 ∈ [0..127]` (`x ≈ x_u7 * s_x + min_x`), so `sum(w_i8 * x) = s_x *
//!   dot(w_i8, x_u7) + min_x * sum(w_i8)`.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4_convert_i32x4, f32x4_mul, f32x4_splat, i8x16_splat, i8x16_sub, i16x8_extend_high_i8x16,
    i16x8_extend_low_i8x16, i32x4_extend_high_i16x8, i32x4_extend_low_i16x8, u8x16, u8x16_shr,
    u8x16_shuffle, u8x16_splat, v128, v128_and,
};
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use core::arch::wasm32::{
    i8x16, i32x4_extract_lane, i32x4_relaxed_dot_i8x16_i7x16_add, i32x4_splat,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::store_v4;

/// Unpacks 8 packed bytes (`16` offset-binary nibbles) into `v128` of 16 `u4` lanes `[0..15]`
/// in exact `[k..k+16]` order.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn unpack_q4_u4x16(p: &[u8; 8]) -> v128 {
    let raw = u8x16(
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 0, 0, 0, 0, 0, 0, 0, 0,
    );
    let mask = u8x16_splat(0x0f);
    let lo = v128_and(raw, mask);
    let hi = u8x16_shr(raw, 4);
    u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi)
}

/// Vectorized 16-nibble SIMD128 dequantization of one Q4 group-quantized row into `dst[..cols]`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub(crate) fn dequant_row_q4_group_simd128(
    packed_row: &[u8],
    scales_row: &[f32],
    cols: usize,
    group_size: usize,
    dst: &mut [f32],
) {
    let eight = i8x16_splat(8);
    for (g, &sc) in scales_row.iter().enumerate() {
        let k0 = g * group_size;
        let k1 = (k0 + group_size).min(cols);
        let vsc = f32x4_splat(sc);
        let mut k = k0;
        while k + 16 <= k1 {
            let p_slice = &packed_row[k >> 1..(k >> 1) + 8];
            if let Ok(p8) = <&[u8; 8]>::try_from(p_slice) {
                let q = i8x16_sub(unpack_q4_u4x16(p8), eight);
                let lo16 = i16x8_extend_low_i8x16(q);
                let hi16 = i16x8_extend_high_i8x16(q);
                let f0 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16)), vsc);
                let f1 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16)), vsc);
                let f2 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16)), vsc);
                let f3 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16)), vsc);
                let d16 = &mut dst[k..k + 16];
                if let Ok(a) = <&mut [f32; 4]>::try_from(&mut d16[0..4]) {
                    store_v4(a, f0);
                }
                if let Ok(a) = <&mut [f32; 4]>::try_from(&mut d16[4..8]) {
                    store_v4(a, f1);
                }
                if let Ok(a) = <&mut [f32; 4]>::try_from(&mut d16[8..12]) {
                    store_v4(a, f2);
                }
                if let Ok(a) = <&mut [f32; 4]>::try_from(&mut d16[12..16]) {
                    store_v4(a, f3);
                }
            }
            k += 16;
        }
        while k + 1 < k1 {
            let byte = packed_row[k >> 1];
            dst[k] = ((byte & 0x0f) as i32 - 8) as f32 * sc;
            dst[k + 1] = ((byte >> 4) as i32 - 8) as f32 * sc;
            k += 2;
        }
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[inline(always)]
fn hsum_i32x4(v: v128) -> i32 {
    i32x4_extract_lane::<0>(v)
        .wrapping_add(i32x4_extract_lane::<1>(v))
        .wrapping_add(i32x4_extract_lane::<2>(v))
        .wrapping_add(i32x4_extract_lane::<3>(v))
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[inline(always)]
fn load_i8x16(c: &[i8; 16]) -> v128 {
    i8x16(
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13],
        c[14], c[15],
    )
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[inline(always)]
fn load_u8x16(c: &[u8; 16]) -> v128 {
    u8x16(
        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], c[13],
        c[14], c[15],
    )
}

/// Pre-quantized per-(token, group) signed INT8 activation buffer shared across multiple Q4
/// projections consuming the same input tensor (e.g. Transformer `Q`, `K`, and `V` projections).
#[derive(Debug, Clone, Default)]
pub struct QuantizedActivationsI8 {
    /// Number of token rows (`t_len`).
    pub t_len: usize,
    /// Input feature width (`in_dim`).
    pub in_dim: usize,
    /// Quantization group size (multiple of `16`).
    pub group_size: usize,
    /// Quantized activations `[t_len, in_dim]` in `[-127..127]`.
    pub data: Vec<i8>,
    /// Per-(token, group) dequant scales `[t_len, in_dim / group_size]`.
    pub scales: Vec<f32>,
    /// Pre-scaled group sums `8 * sum(x_i8)` for offset-binary Q4 zero-point compensation.
    pub sums8: Vec<i32>,
}

/// Quantizes `x[t_len, in_dim]` (row stride `x_stride`) per `(token, group)` into signed `i8`
/// (`[-127..127]`) once so `Q`, `K`, and `V` projections can reuse it with zero redundant work.
pub fn quantize_activations_group_i8(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    group_size: usize,
    dst: &mut QuantizedActivationsI8,
) {
    if t_len == 0 || in_dim == 0 || group_size == 0 || !in_dim.is_multiple_of(group_size) {
        dst.t_len = 0;
        return;
    }
    let groups_per_row = in_dim / group_size;
    dst.t_len = t_len;
    dst.in_dim = in_dim;
    dst.group_size = group_size;
    dst.data.resize(t_len * in_dim, 0);
    dst.scales.resize(t_len * groups_per_row, 0.0);
    dst.sums8.resize(t_len * groups_per_row, 0);

    for t in 0..t_len {
        let xt = &x[t * x_stride..t * x_stride + in_dim];
        let xq_t = &mut dst.data[t * in_dim..(t + 1) * in_dim];
        for g in 0..groups_per_row {
            let k0 = g * group_size;
            let xg = &xt[k0..k0 + group_size];
            let mut max_abs = 0.0f32;
            for &v in xg {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs <= 1e-30 {
                xq_t[k0..k0 + group_size].fill(0);
                dst.scales[t * groups_per_row + g] = 0.0;
                dst.sums8[t * groups_per_row + g] = 0;
                continue;
            }
            let sc = max_abs * (1.0 / 127.0);
            let inv = 127.0 / max_abs;
            dst.scales[t * groups_per_row + g] = sc;
            let mut sum_i = 0i32;
            let dst_g = &mut xq_t[k0..k0 + group_size];
            for (d, &v) in dst_g.iter_mut().zip(xg.iter()) {
                let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                *d = q as i8;
                sum_i += q;
            }
            dst.sums8[t * groups_per_row + g] = sum_i * 8;
        }
    }
}

/// Relaxed-SIMD `SDOT`/`VNNI` batched Q4 linear projection over pre-quantized activations,
/// tiled **2 output rows × 4 tokens** (8 `v128` SDOT accumulators) to halve `x_q` L1 loads.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q4_group_batch_sdot_prequant(
    xq: &QuantizedActivationsI8,
    w_packed: &[u8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
) {
    let t_len = xq.t_len;
    let in_dim = xq.in_dim;
    let group_size = xq.group_size;
    let groups_per_row = in_dim / group_size;
    let bytes_per_row = in_dim / 2;
    let chunks_per_group = group_size / 16;
    let x_q = &xq.data;
    let x_scales = &xq.scales;
    let x_sums8 = &xq.sums8;

    let zero_v = i32x4_splat(0);
    let mut r = 0usize;
    while r + 2 <= out_dim {
        let (w_c0, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let (w_c1, _) = w_packed[(r + 1) * bytes_per_row..(r + 2) * bytes_per_row].as_chunks::<8>();
        let ws0 = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let ws1 = &scales[(r + 1) * groups_per_row..(r + 2) * groups_per_row];
        let b0 = bias.map_or(0.0, |bs| bs[r]);
        let b1 = bias.map_or(0.0, |bs| bs[r + 1]);

        let mut t = 0usize;
        while t + 4 <= t_len {
            let (xq0, _) = x_q[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (xq1, _) = x_q[(t + 1) * in_dim..(t + 2) * in_dim].as_chunks::<16>();
            let (xq2, _) = x_q[(t + 2) * in_dim..(t + 3) * in_dim].as_chunks::<16>();
            let (xq3, _) = x_q[(t + 3) * in_dim..(t + 4) * in_dim].as_chunks::<16>();
            let (mut f00, mut f01, mut f02, mut f03) = (b0, b0, b0, b0);
            let (mut f10, mut f11, mut f12, mut f13) = (b1, b1, b1, b1);

            for g in 0..groups_per_row {
                let c0 = g * chunks_per_group;
                let (mut a00, mut a01, mut a02, mut a03) = (zero_v, zero_v, zero_v, zero_v);
                let (mut a10, mut a11, mut a12, mut a13) = (zero_v, zero_v, zero_v, zero_v);
                for dc in 0..chunks_per_group {
                    let ci = c0 + dc;
                    let vx0 = load_i8x16(&xq0[ci]);
                    let vx1 = load_i8x16(&xq1[ci]);
                    let vx2 = load_i8x16(&xq2[ci]);
                    let vx3 = load_i8x16(&xq3[ci]);
                    let wu0 = unpack_q4_u4x16(&w_c0[ci]);
                    let wu1 = unpack_q4_u4x16(&w_c1[ci]);
                    a00 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu0, a00);
                    a01 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu0, a01);
                    a02 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu0, a02);
                    a03 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu0, a03);
                    a10 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu1, a10);
                    a11 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu1, a11);
                    a12 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu1, a12);
                    a13 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu1, a13);
                }
                let g0 = t * groups_per_row + g;
                let g1 = (t + 1) * groups_per_row + g;
                let g2 = (t + 2) * groups_per_row + g;
                let g3 = (t + 3) * groups_per_row + g;
                let (s0, s1) = (ws0[g], ws1[g]);
                f00 = ((hsum_i32x4(a00) - x_sums8[g0]) as f32).mul_add(x_scales[g0] * s0, f00);
                f01 = ((hsum_i32x4(a01) - x_sums8[g1]) as f32).mul_add(x_scales[g1] * s0, f01);
                f02 = ((hsum_i32x4(a02) - x_sums8[g2]) as f32).mul_add(x_scales[g2] * s0, f02);
                f03 = ((hsum_i32x4(a03) - x_sums8[g3]) as f32).mul_add(x_scales[g3] * s0, f03);
                f10 = ((hsum_i32x4(a10) - x_sums8[g0]) as f32).mul_add(x_scales[g0] * s1, f10);
                f11 = ((hsum_i32x4(a11) - x_sums8[g1]) as f32).mul_add(x_scales[g1] * s1, f11);
                f12 = ((hsum_i32x4(a12) - x_sums8[g2]) as f32).mul_add(x_scales[g2] * s1, f12);
                f13 = ((hsum_i32x4(a13) - x_sums8[g3]) as f32).mul_add(x_scales[g3] * s1, f13);
            }
            let pairs = [(f00, f10), (f01, f11), (f02, f12), (f03, f13)];
            for (dt, (v0, v1)) in pairs.into_iter().enumerate() {
                let idx = (t + dt) * out_dim + r;
                if accumulate {
                    out[idx] += v0;
                    out[idx + 1] += v1;
                } else {
                    out[idx] = v0;
                    out[idx + 1] = v1;
                }
            }
            t += 4;
        }

        while t < t_len {
            let (xqt, _) = x_q[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (mut f0, mut f1) = (b0, b1);
            for g in 0..groups_per_row {
                let c0 = g * chunks_per_group;
                let (mut a0, mut a1) = (zero_v, zero_v);
                for dc in 0..chunks_per_group {
                    let ci = c0 + dc;
                    let vx = load_i8x16(&xqt[ci]);
                    a0 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(&w_c0[ci]), a0);
                    a1 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(&w_c1[ci]), a1);
                }
                let gi = t * groups_per_row + g;
                f0 = ((hsum_i32x4(a0) - x_sums8[gi]) as f32).mul_add(x_scales[gi] * ws0[g], f0);
                f1 = ((hsum_i32x4(a1) - x_sums8[gi]) as f32).mul_add(x_scales[gi] * ws1[g], f1);
            }
            let idx = t * out_dim + r;
            if accumulate {
                out[idx] += f0;
                out[idx + 1] += f1;
            } else {
                out[idx] = f0;
                out[idx + 1] = f1;
            }
            t += 1;
        }
        r += 2;
    }

    while r < out_dim {
        let (w_chunks, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let w_s = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let b_val = bias.map_or(0.0, |bs| bs[r]);
        for t in 0..t_len {
            let (xqt, _) = x_q[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let mut ft = b_val;
            for (g, &ws) in w_s.iter().enumerate().take(groups_per_row) {
                let c0 = g * chunks_per_group;
                let mut at = zero_v;
                for dc in 0..chunks_per_group {
                    let ci = c0 + dc;
                    at = i32x4_relaxed_dot_i8x16_i7x16_add(
                        load_i8x16(&xqt[ci]),
                        unpack_q4_u4x16(&w_chunks[ci]),
                        at,
                    );
                }
                let gi = t * groups_per_row + g;
                ft = ((hsum_i32x4(at) - x_sums8[gi]) as f32).mul_add(x_scales[gi] * ws, ft);
            }
            if accumulate {
                out[t * out_dim + r] += ft;
            } else {
                out[t * out_dim + r] = ft;
            }
        }
        r += 1;
    }
}

/// Relaxed-SIMD `SDOT`/`VNNI` batched Q4 linear projection (`group_size` and `in_dim` multiples of
/// `16`). Quantizes `x` dynamically per `(token, group)` and delegates to the 2×4 SDOT microkernel.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q4_group_batch_sdot(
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
) {
    let mut xq = QuantizedActivationsI8::default();
    quantize_activations_group_i8(x, x_stride, t_len, in_dim, group_size, &mut xq);
    linear_q4_group_batch_sdot_prequant(&xq, w_packed, scales, out_dim, bias, out, accumulate);
}

/// Relaxed-SIMD `SDOT`/`VNNI` batched per-channel INT8 linear projection (`in_dim >= 16`).
/// Quantizes each input token into asymmetric 7-bit `u7 ∈ [0..127]` (`i7x16`) for portable exact
/// `i32x4_relaxed_dot_i8x16_i7x16_add(w_i8, x_u7, acc)` across ARM64 & x86.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q8_per_channel_batch_sdot(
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
    let mut x_u7 = vec![0u8; t_len * in_dim];
    let mut x_scales = vec![0.0f32; t_len];
    let mut x_mins = vec![0.0f32; t_len];

    for t in 0..t_len {
        let xt = &x[t * x_stride..t * x_stride + in_dim];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in xt {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let range = mx - mn;
        x_mins[t] = mn;
        if range <= 1e-30 {
            continue;
        }
        let sc = range * (1.0 / 127.0);
        let inv = 127.0 / range;
        x_scales[t] = sc;
        let dst = &mut x_u7[t * in_dim..(t + 1) * in_dim];
        for (d, &v) in dst.iter_mut().zip(xt.iter()) {
            *d = ((v - mn) * inv).round_ties_even().clamp(0.0, 127.0) as u8;
        }
    }

    let zero_v = i32x4_splat(0);
    for r in 0..out_dim {
        let w_row = &w_i8[r * in_dim..(r + 1) * in_dim];
        let ws = scales[r];
        let b_val = bias.map_or(0.0, |bs| bs[r]);
        let mut w_sum = 0i32;
        for &qv in w_row {
            w_sum += i32::from(qv);
        }
        let w_sum_f = (w_sum as f32) * ws;
        let (wc, wr) = w_row.as_chunks::<16>();

        let mut t = 0usize;
        while t + 4 <= t_len {
            let (x0c, x0r) = x_u7[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (x1c, x1r) = x_u7[(t + 1) * in_dim..(t + 2) * in_dim].as_chunks::<16>();
            let (x2c, x2r) = x_u7[(t + 2) * in_dim..(t + 3) * in_dim].as_chunks::<16>();
            let (x3c, x3r) = x_u7[(t + 3) * in_dim..(t + 4) * in_dim].as_chunks::<16>();
            let mut a0 = zero_v;
            let mut a1 = zero_v;
            let mut a2 = zero_v;
            let mut a3 = zero_v;
            for i in 0..wc.len() {
                let wv = load_i8x16(&wc[i]);
                a0 = i32x4_relaxed_dot_i8x16_i7x16_add(wv, load_u8x16(&x0c[i]), a0);
                a1 = i32x4_relaxed_dot_i8x16_i7x16_add(wv, load_u8x16(&x1c[i]), a1);
                a2 = i32x4_relaxed_dot_i8x16_i7x16_add(wv, load_u8x16(&x2c[i]), a2);
                a3 = i32x4_relaxed_dot_i8x16_i7x16_add(wv, load_u8x16(&x3c[i]), a3);
            }
            let mut s0 = hsum_i32x4(a0);
            let mut s1 = hsum_i32x4(a1);
            let mut s2 = hsum_i32x4(a2);
            let mut s3 = hsum_i32x4(a3);
            for i in 0..wr.len() {
                let wi = i32::from(wr[i]);
                s0 += wi * i32::from(x0r[i]);
                s1 += wi * i32::from(x1r[i]);
                s2 += wi * i32::from(x2r[i]);
                s3 += wi * i32::from(x3r[i]);
            }
            let vals = [
                (s0 as f32).mul_add(x_scales[t] * ws, x_mins[t].mul_add(w_sum_f, b_val)),
                (s1 as f32).mul_add(x_scales[t + 1] * ws, x_mins[t + 1].mul_add(w_sum_f, b_val)),
                (s2 as f32).mul_add(x_scales[t + 2] * ws, x_mins[t + 2].mul_add(w_sum_f, b_val)),
                (s3 as f32).mul_add(x_scales[t + 3] * ws, x_mins[t + 3].mul_add(w_sum_f, b_val)),
            ];
            for (dt, v) in vals.into_iter().enumerate() {
                if accumulate {
                    out[(t + dt) * out_dim + r] += v;
                } else {
                    out[(t + dt) * out_dim + r] = v;
                }
            }
            t += 4;
        }

        while t < t_len {
            let (xc, xr) = x_u7[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let mut at = zero_v;
            for i in 0..wc.len() {
                at = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(&wc[i]), load_u8x16(&xc[i]), at);
            }
            let mut st = hsum_i32x4(at);
            for i in 0..wr.len() {
                st += i32::from(wr[i]) * i32::from(xr[i]);
            }
            let v = (st as f32).mul_add(x_scales[t] * ws, x_mins[t].mul_add(w_sum_f, b_val));
            if accumulate {
                out[t * out_dim + r] += v;
            } else {
                out[t * out_dim + r] = v;
            }
            t += 1;
        }
    }
}

/// Relaxed-SIMD `SDOT`/`VNNI` 4-row unrolled single-vector Q4 MatVec (`t_len = 1`) for
/// autoregressive LLM KV-cache token generation (`TinyStories` / `Qwen` / `Llama`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q4_group_vec_sdot(
    x: &[f32],
    in_dim: usize,
    w_packed: &[u8],
    scales: &[f32],
    group_size: usize,
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let groups_per_row = in_dim / group_size;
    let bytes_per_row = in_dim / 2;
    let chunks_per_group = group_size / 16;

    let mut xq = QuantizedActivationsI8::default();
    quantize_activations_group_i8(x, in_dim, 1, in_dim, group_size, &mut xq);
    let (x_chunks, _) = xq.data.as_chunks::<16>();
    let x_scales = &xq.scales;
    let x_sums8 = &xq.sums8;

    let zero_v = i32x4_splat(0);
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let (w0, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let (w1, _) = w_packed[(r + 1) * bytes_per_row..(r + 2) * bytes_per_row].as_chunks::<8>();
        let (w2, _) = w_packed[(r + 2) * bytes_per_row..(r + 3) * bytes_per_row].as_chunks::<8>();
        let (w3, _) = w_packed[(r + 3) * bytes_per_row..(r + 4) * bytes_per_row].as_chunks::<8>();
        let s0 = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let s1 = &scales[(r + 1) * groups_per_row..(r + 2) * groups_per_row];
        let s2 = &scales[(r + 2) * groups_per_row..(r + 3) * groups_per_row];
        let s3 = &scales[(r + 3) * groups_per_row..(r + 4) * groups_per_row];
        let mut f0 = bias.map_or(0.0, |bs| bs[r]);
        let mut f1 = bias.map_or(0.0, |bs| bs[r + 1]);
        let mut f2 = bias.map_or(0.0, |bs| bs[r + 2]);
        let mut f3 = bias.map_or(0.0, |bs| bs[r + 3]);

        for g in 0..groups_per_row {
            let c0 = g * chunks_per_group;
            let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
            for dc in 0..chunks_per_group {
                let ci = c0 + dc;
                let vx = load_i8x16(&x_chunks[ci]);
                a0 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(&w0[ci]), a0);
                a1 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(&w1[ci]), a1);
                a2 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(&w2[ci]), a2);
                a3 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(&w3[ci]), a3);
            }
            let xsc = x_scales[g];
            let xs8 = x_sums8[g];
            f0 = ((hsum_i32x4(a0) - xs8) as f32).mul_add(xsc * s0[g], f0);
            f1 = ((hsum_i32x4(a1) - xs8) as f32).mul_add(xsc * s1[g], f1);
            f2 = ((hsum_i32x4(a2) - xs8) as f32).mul_add(xsc * s2[g], f2);
            f3 = ((hsum_i32x4(a3) - xs8) as f32).mul_add(xsc * s3[g], f3);
        }
        out[r] = f0;
        out[r + 1] = f1;
        out[r + 2] = f2;
        out[r + 3] = f3;
        r += 4;
    }

    while r < out_dim {
        let (w0, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let s0 = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut f0 = bias.map_or(0.0, |bs| bs[r]);
        for g in 0..groups_per_row {
            let c0 = g * chunks_per_group;
            let mut a0 = zero_v;
            for dc in 0..chunks_per_group {
                let ci = c0 + dc;
                a0 = i32x4_relaxed_dot_i8x16_i7x16_add(
                    load_i8x16(&x_chunks[ci]),
                    unpack_q4_u4x16(&w0[ci]),
                    a0,
                );
            }
            f0 = ((hsum_i32x4(a0) - x_sums8[g]) as f32).mul_add(x_scales[g] * s0[g], f0);
        }
        out[r] = f0;
        r += 1;
    }
}

/// Baseline WASM32 SIMD128 16-nibble vectorized single-vector Q4 MatVec (`t_len = 1`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q4_group_vec_simd128(
    x: &[f32],
    in_dim: usize,
    w_packed: &[u8],
    scales: &[f32],
    group_size: usize,
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane};

    let groups_per_row = in_dim / group_size;
    let bytes_per_row = in_dim / 2;
    let chunks_per_group = group_size / 16;
    let eight = i8x16_splat(8);
    let zero = f32x4_splat(0.0);
    let (x4, _) = x[..in_dim].as_chunks::<4>();

    for r in 0..out_dim {
        let (w_c, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut total = bias.map_or(0.0, |bs| bs[r]);
        for (g, &sc) in s_row.iter().enumerate() {
            let c0 = g * chunks_per_group;
            let mut acc0 = zero;
            let mut acc1 = zero;
            for dc in 0..chunks_per_group {
                let ci = c0 + dc;
                let q = i8x16_sub(unpack_q4_u4x16(&w_c[ci]), eight);
                let lo16 = i16x8_extend_low_i8x16(q);
                let hi16 = i16x8_extend_high_i8x16(q);
                let f0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16));
                let f1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16));
                let f2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16));
                let f3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16));
                let xb = ci * 4;
                let xv0 = f32x4(x4[xb][0], x4[xb][1], x4[xb][2], x4[xb][3]);
                let xv1 = f32x4(x4[xb + 1][0], x4[xb + 1][1], x4[xb + 1][2], x4[xb + 1][3]);
                let xv2 = f32x4(x4[xb + 2][0], x4[xb + 2][1], x4[xb + 2][2], x4[xb + 2][3]);
                let xv3 = f32x4(x4[xb + 3][0], x4[xb + 3][1], x4[xb + 3][2], x4[xb + 3][3]);
                acc0 = f32x4_add(acc0, f32x4_mul(xv0, f0));
                acc1 = f32x4_add(acc1, f32x4_mul(xv1, f1));
                acc0 = f32x4_add(acc0, f32x4_mul(xv2, f2));
                acc1 = f32x4_add(acc1, f32x4_mul(xv3, f3));
            }
            let sum_v = f32x4_add(acc0, acc1);
            let g_sum = f32x4_extract_lane::<0>(sum_v)
                + f32x4_extract_lane::<1>(sum_v)
                + f32x4_extract_lane::<2>(sum_v)
                + f32x4_extract_lane::<3>(sum_v);
            total = g_sum.mul_add(sc, total);
        }
        out[r] = total;
    }
}
