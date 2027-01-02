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
    f32x4, f32x4_abs, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_max, f32x4_min, f32x4_mul,
    f32x4_nearest, f32x4_splat, i8x16_splat, i8x16_sub, i16x8_extend_high_i8x16,
    i16x8_extend_low_i8x16, i32x4_add, i32x4_extend_high_i16x8, i32x4_extend_low_i16x8,
    i32x4_extract_lane, i32x4_splat, i32x4_trunc_sat_f32x4, u8x16_shr, u8x16_shuffle, u8x16_splat,
    u64x2, v128, v128_and,
};
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use core::arch::wasm32::{i8x16, i32x4_relaxed_dot_i8x16_i7x16_add, u8x16};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::store_v4;

/// Unpacks 8 packed bytes (`16` offset-binary nibbles) into `v128` of 16 `u4` lanes `[0..15]`
/// in exact `[k..k+16]` order using a single `v128.load64_zero` (`u64x2`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn unpack_q4_u4x16(p: &[u8; 8]) -> v128 {
    let raw = u64x2(u64::from_le_bytes(*p), 0);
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

/// Quantizes one activation row `xt[..in_dim]` per group into `xq_t`, `scales_t`, `sums8_t`
/// using 4-wide SIMD128 `max_abs` + `f32x4_nearest` on `wasm32`.
#[inline]
fn quantize_row_group_i8_into(
    xt: &[f32],
    group_size: usize,
    xq_t: &mut [i8],
    scales_t: &mut [f32],
    sums8_t: &mut [i32],
) {
    let groups_per_row = scales_t.len();
    for g in 0..groups_per_row {
        let k0 = g * group_size;
        let xg = &xt[k0..k0 + group_size];
        let dst_g = &mut xq_t[k0..k0 + group_size];

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let max_abs = {
            let (xc, xr) = xg.as_chunks::<4>();
            let mut vmax = f32x4_splat(0.0);
            for c in xc {
                vmax = f32x4_max(vmax, f32x4_abs(f32x4(c[0], c[1], c[2], c[3])));
            }
            let mut m = f32x4_extract_lane::<0>(vmax)
                .max(f32x4_extract_lane::<1>(vmax))
                .max(f32x4_extract_lane::<2>(vmax))
                .max(f32x4_extract_lane::<3>(vmax));
            for &v in xr {
                let a = v.abs();
                if a > m {
                    m = a;
                }
            }
            m
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let max_abs = {
            let mut m = 0.0f32;
            for &v in xg {
                let a = v.abs();
                if a > m {
                    m = a;
                }
            }
            m
        };

        if max_abs <= 1e-30 {
            dst_g.fill(0);
            scales_t[g] = 0.0;
            sums8_t[g] = 0;
            continue;
        }
        let sc = max_abs * (1.0 / 127.0);
        let inv = 127.0 / max_abs;
        scales_t[g] = sc;

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let sum_i = {
            let vinv = f32x4_splat(inv);
            let vlo = f32x4_splat(-127.0);
            let vhi = f32x4_splat(127.0);
            let mut vsum = i32x4_splat(0);
            let (xc, xr) = xg.as_chunks::<4>();
            let (dc, dr) = dst_g.as_chunks_mut::<4>();
            for (d, c) in dc.iter_mut().zip(xc.iter()) {
                let vx = f32x4(c[0], c[1], c[2], c[3]);
                let qf = f32x4_min(f32x4_max(f32x4_nearest(f32x4_mul(vx, vinv)), vlo), vhi);
                let qi = i32x4_trunc_sat_f32x4(qf);
                vsum = i32x4_add(vsum, qi);
                d[0] = i32x4_extract_lane::<0>(qi) as i8;
                d[1] = i32x4_extract_lane::<1>(qi) as i8;
                d[2] = i32x4_extract_lane::<2>(qi) as i8;
                d[3] = i32x4_extract_lane::<3>(qi) as i8;
            }
            let mut s = i32x4_extract_lane::<0>(vsum)
                .wrapping_add(i32x4_extract_lane::<1>(vsum))
                .wrapping_add(i32x4_extract_lane::<2>(vsum))
                .wrapping_add(i32x4_extract_lane::<3>(vsum));
            for (d, &v) in dr.iter_mut().zip(xr.iter()) {
                let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                *d = q as i8;
                s += q;
            }
            s
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let sum_i = {
            let mut s = 0i32;
            for (d, &v) in dst_g.iter_mut().zip(xg.iter()) {
                let q = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                *d = q as i8;
                s += q;
            }
            s
        };
        sums8_t[g] = sum_i * 8;
    }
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
        let sc_t = &mut dst.scales[t * groups_per_row..(t + 1) * groups_per_row];
        let sm_t = &mut dst.sums8[t * groups_per_row..(t + 1) * groups_per_row];
        quantize_row_group_i8_into(xt, group_size, xq_t, sc_t, sm_t);
    }
}

/// Relaxed-SIMD `SDOT`/`VNNI` batched Q4 linear projection over pre-quantized activations,
/// tiled **4 output rows × 4 tokens** (16 `v128` SDOT accumulators) with bounds-check-free zipped
/// group loops and single-instruction `v128.load64_zero` weight unpacks.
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
    while r + 4 <= out_dim {
        let (w_c0, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let (w_c1, _) = w_packed[(r + 1) * bytes_per_row..(r + 2) * bytes_per_row].as_chunks::<8>();
        let (w_c2, _) = w_packed[(r + 2) * bytes_per_row..(r + 3) * bytes_per_row].as_chunks::<8>();
        let (w_c3, _) = w_packed[(r + 3) * bytes_per_row..(r + 4) * bytes_per_row].as_chunks::<8>();
        let ws0 = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let ws1 = &scales[(r + 1) * groups_per_row..(r + 2) * groups_per_row];
        let ws2 = &scales[(r + 2) * groups_per_row..(r + 3) * groups_per_row];
        let ws3 = &scales[(r + 3) * groups_per_row..(r + 4) * groups_per_row];
        let b0 = bias.map_or(0.0, |bs| bs[r]);
        let b1 = bias.map_or(0.0, |bs| bs[r + 1]);
        let b2 = bias.map_or(0.0, |bs| bs[r + 2]);
        let b3 = bias.map_or(0.0, |bs| bs[r + 3]);

        let mut t = 0usize;
        while t + 4 <= t_len {
            let (xq0, _) = x_q[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (xq1, _) = x_q[(t + 1) * in_dim..(t + 2) * in_dim].as_chunks::<16>();
            let (xq2, _) = x_q[(t + 2) * in_dim..(t + 3) * in_dim].as_chunks::<16>();
            let (xq3, _) = x_q[(t + 3) * in_dim..(t + 4) * in_dim].as_chunks::<16>();
            let (mut f00, mut f01, mut f02, mut f03) = (b0, b0, b0, b0);
            let (mut f10, mut f11, mut f12, mut f13) = (b1, b1, b1, b1);
            let (mut f20, mut f21, mut f22, mut f23) = (b2, b2, b2, b2);
            let (mut f30, mut f31, mut f32, mut f33) = (b3, b3, b3, b3);

            for g in 0..groups_per_row {
                let c0 = g * chunks_per_group;
                let c1 = c0 + chunks_per_group;
                let (mut a00, mut a01, mut a02, mut a03) = (zero_v, zero_v, zero_v, zero_v);
                let (mut a10, mut a11, mut a12, mut a13) = (zero_v, zero_v, zero_v, zero_v);
                let (mut a20, mut a21, mut a22, mut a23) = (zero_v, zero_v, zero_v, zero_v);
                let (mut a30, mut a31, mut a32, mut a33) = (zero_v, zero_v, zero_v, zero_v);

                let xg = xq0[c0..c1]
                    .iter()
                    .zip(&xq1[c0..c1])
                    .zip(&xq2[c0..c1])
                    .zip(&xq3[c0..c1]);
                let wg = w_c0[c0..c1]
                    .iter()
                    .zip(&w_c1[c0..c1])
                    .zip(&w_c2[c0..c1])
                    .zip(&w_c3[c0..c1]);
                for ((((cx0, cx1), cx2), cx3), (((cw0, cw1), cw2), cw3)) in xg.zip(wg) {
                    let vx0 = load_i8x16(cx0);
                    let vx1 = load_i8x16(cx1);
                    let vx2 = load_i8x16(cx2);
                    let vx3 = load_i8x16(cx3);
                    let wu0 = unpack_q4_u4x16(cw0);
                    let wu1 = unpack_q4_u4x16(cw1);
                    let wu2 = unpack_q4_u4x16(cw2);
                    let wu3 = unpack_q4_u4x16(cw3);
                    a00 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu0, a00);
                    a01 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu0, a01);
                    a02 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu0, a02);
                    a03 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu0, a03);
                    a10 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu1, a10);
                    a11 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu1, a11);
                    a12 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu1, a12);
                    a13 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu1, a13);
                    a20 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu2, a20);
                    a21 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu2, a21);
                    a22 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu2, a22);
                    a23 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu2, a23);
                    a30 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu3, a30);
                    a31 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu3, a31);
                    a32 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu3, a32);
                    a33 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu3, a33);
                }
                let g0 = t * groups_per_row + g;
                let g1 = (t + 1) * groups_per_row + g;
                let g2 = (t + 2) * groups_per_row + g;
                let g3 = (t + 3) * groups_per_row + g;
                let (xs0, xs1, xs2, xs3) = (x_scales[g0], x_scales[g1], x_scales[g2], x_scales[g3]);
                let (sm0, sm1, sm2, sm3) = (x_sums8[g0], x_sums8[g1], x_sums8[g2], x_sums8[g3]);
                let (s0, s1, s2, s3) = (ws0[g], ws1[g], ws2[g], ws3[g]);
                f00 = ((hsum_i32x4(a00) - sm0) as f32).mul_add(xs0 * s0, f00);
                f01 = ((hsum_i32x4(a01) - sm1) as f32).mul_add(xs1 * s0, f01);
                f02 = ((hsum_i32x4(a02) - sm2) as f32).mul_add(xs2 * s0, f02);
                f03 = ((hsum_i32x4(a03) - sm3) as f32).mul_add(xs3 * s0, f03);
                f10 = ((hsum_i32x4(a10) - sm0) as f32).mul_add(xs0 * s1, f10);
                f11 = ((hsum_i32x4(a11) - sm1) as f32).mul_add(xs1 * s1, f11);
                f12 = ((hsum_i32x4(a12) - sm2) as f32).mul_add(xs2 * s1, f12);
                f13 = ((hsum_i32x4(a13) - sm3) as f32).mul_add(xs3 * s1, f13);
                f20 = ((hsum_i32x4(a20) - sm0) as f32).mul_add(xs0 * s2, f20);
                f21 = ((hsum_i32x4(a21) - sm1) as f32).mul_add(xs1 * s2, f21);
                f22 = ((hsum_i32x4(a22) - sm2) as f32).mul_add(xs2 * s2, f22);
                f23 = ((hsum_i32x4(a23) - sm3) as f32).mul_add(xs3 * s2, f23);
                f30 = ((hsum_i32x4(a30) - sm0) as f32).mul_add(xs0 * s3, f30);
                f31 = ((hsum_i32x4(a31) - sm1) as f32).mul_add(xs1 * s3, f31);
                f32 = ((hsum_i32x4(a32) - sm2) as f32).mul_add(xs2 * s3, f32);
                f33 = ((hsum_i32x4(a33) - sm3) as f32).mul_add(xs3 * s3, f33);
            }
            let quads = [
                (f00, f10, f20, f30),
                (f01, f11, f21, f31),
                (f02, f12, f22, f32),
                (f03, f13, f23, f33),
            ];
            for (dt, (v0, v1, v2, v3)) in quads.into_iter().enumerate() {
                let idx = (t + dt) * out_dim + r;
                if accumulate {
                    out[idx] += v0;
                    out[idx + 1] += v1;
                    out[idx + 2] += v2;
                    out[idx + 3] += v3;
                } else {
                    out[idx] = v0;
                    out[idx + 1] = v1;
                    out[idx + 2] = v2;
                    out[idx + 3] = v3;
                }
            }
            t += 4;
        }

        while t < t_len {
            let (xqt, _) = x_q[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (mut f0, mut f1, mut f2, mut f3) = (b0, b1, b2, b3);
            for g in 0..groups_per_row {
                let c0 = g * chunks_per_group;
                let c1 = c0 + chunks_per_group;
                let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
                for (cx, (((cw0, cw1), cw2), cw3)) in xqt[c0..c1].iter().zip(
                    w_c0[c0..c1]
                        .iter()
                        .zip(&w_c1[c0..c1])
                        .zip(&w_c2[c0..c1])
                        .zip(&w_c3[c0..c1]),
                ) {
                    let vx = load_i8x16(cx);
                    a0 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw0), a0);
                    a1 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw1), a1);
                    a2 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw2), a2);
                    a3 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw3), a3);
                }
                let gi = t * groups_per_row + g;
                let xsc = x_scales[gi];
                let xs8 = x_sums8[gi];
                f0 = ((hsum_i32x4(a0) - xs8) as f32).mul_add(xsc * ws0[g], f0);
                f1 = ((hsum_i32x4(a1) - xs8) as f32).mul_add(xsc * ws1[g], f1);
                f2 = ((hsum_i32x4(a2) - xs8) as f32).mul_add(xsc * ws2[g], f2);
                f3 = ((hsum_i32x4(a3) - xs8) as f32).mul_add(xsc * ws3[g], f3);
            }
            let idx = t * out_dim + r;
            if accumulate {
                out[idx] += f0;
                out[idx + 1] += f1;
                out[idx + 2] += f2;
                out[idx + 3] += f3;
            } else {
                out[idx] = f0;
                out[idx + 1] = f1;
                out[idx + 2] = f2;
                out[idx + 3] = f3;
            }
            t += 1;
        }
        r += 4;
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
                let c1 = c0 + chunks_per_group;
                let mut at = zero_v;
                for (cx, cw) in xqt[c0..c1].iter().zip(&w_chunks[c0..c1]) {
                    at = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cx), unpack_q4_u4x16(cw), at);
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
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let w0 = &w_i8[r * in_dim..(r + 1) * in_dim];
        let w1 = &w_i8[(r + 1) * in_dim..(r + 2) * in_dim];
        let w2 = &w_i8[(r + 2) * in_dim..(r + 3) * in_dim];
        let w3 = &w_i8[(r + 3) * in_dim..(r + 4) * in_dim];
        let (ws0, ws1, ws2, ws3) = (scales[r], scales[r + 1], scales[r + 2], scales[r + 3]);
        let (b0, b1, b2, b3) = match bias {
            Some(bs) => (bs[r], bs[r + 1], bs[r + 2], bs[r + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let wsum0 = (w0.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws0;
        let wsum1 = (w1.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws1;
        let wsum2 = (w2.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws2;
        let wsum3 = (w3.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws3;
        let (wc0, wr0) = w0.as_chunks::<16>();
        let (wc1, wr1) = w1.as_chunks::<16>();
        let (wc2, wr2) = w2.as_chunks::<16>();
        let (wc3, wr3) = w3.as_chunks::<16>();

        let mut t = 0usize;
        while t + 4 <= t_len {
            let (x0c, x0r) = x_u7[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (x1c, x1r) = x_u7[(t + 1) * in_dim..(t + 2) * in_dim].as_chunks::<16>();
            let (x2c, x2r) = x_u7[(t + 2) * in_dim..(t + 3) * in_dim].as_chunks::<16>();
            let (x3c, x3r) = x_u7[(t + 3) * in_dim..(t + 4) * in_dim].as_chunks::<16>();
            let (mut a00, mut a01, mut a02, mut a03) = (zero_v, zero_v, zero_v, zero_v);
            let (mut a10, mut a11, mut a12, mut a13) = (zero_v, zero_v, zero_v, zero_v);
            let (mut a20, mut a21, mut a22, mut a23) = (zero_v, zero_v, zero_v, zero_v);
            let (mut a30, mut a31, mut a32, mut a33) = (zero_v, zero_v, zero_v, zero_v);

            let xg = x0c.iter().zip(x1c).zip(x2c).zip(x3c);
            let wg = wc0.iter().zip(wc1).zip(wc2).zip(wc3);
            for ((((cx0, cx1), cx2), cx3), (((cw0, cw1), cw2), cw3)) in xg.zip(wg) {
                let vx0 = load_u8x16(cx0);
                let vx1 = load_u8x16(cx1);
                let vx2 = load_u8x16(cx2);
                let vx3 = load_u8x16(cx3);
                let vw0 = load_i8x16(cw0);
                let vw1 = load_i8x16(cw1);
                let vw2 = load_i8x16(cw2);
                let vw3 = load_i8x16(cw3);
                a00 = i32x4_relaxed_dot_i8x16_i7x16_add(vw0, vx0, a00);
                a01 = i32x4_relaxed_dot_i8x16_i7x16_add(vw0, vx1, a01);
                a02 = i32x4_relaxed_dot_i8x16_i7x16_add(vw0, vx2, a02);
                a03 = i32x4_relaxed_dot_i8x16_i7x16_add(vw0, vx3, a03);
                a10 = i32x4_relaxed_dot_i8x16_i7x16_add(vw1, vx0, a10);
                a11 = i32x4_relaxed_dot_i8x16_i7x16_add(vw1, vx1, a11);
                a12 = i32x4_relaxed_dot_i8x16_i7x16_add(vw1, vx2, a12);
                a13 = i32x4_relaxed_dot_i8x16_i7x16_add(vw1, vx3, a13);
                a20 = i32x4_relaxed_dot_i8x16_i7x16_add(vw2, vx0, a20);
                a21 = i32x4_relaxed_dot_i8x16_i7x16_add(vw2, vx1, a21);
                a22 = i32x4_relaxed_dot_i8x16_i7x16_add(vw2, vx2, a22);
                a23 = i32x4_relaxed_dot_i8x16_i7x16_add(vw2, vx3, a23);
                a30 = i32x4_relaxed_dot_i8x16_i7x16_add(vw3, vx0, a30);
                a31 = i32x4_relaxed_dot_i8x16_i7x16_add(vw3, vx1, a31);
                a32 = i32x4_relaxed_dot_i8x16_i7x16_add(vw3, vx2, a32);
                a33 = i32x4_relaxed_dot_i8x16_i7x16_add(vw3, vx3, a33);
            }
            let mut s = [
                [
                    hsum_i32x4(a00),
                    hsum_i32x4(a10),
                    hsum_i32x4(a20),
                    hsum_i32x4(a30),
                ],
                [
                    hsum_i32x4(a01),
                    hsum_i32x4(a11),
                    hsum_i32x4(a21),
                    hsum_i32x4(a31),
                ],
                [
                    hsum_i32x4(a02),
                    hsum_i32x4(a12),
                    hsum_i32x4(a22),
                    hsum_i32x4(a32),
                ],
                [
                    hsum_i32x4(a03),
                    hsum_i32x4(a13),
                    hsum_i32x4(a23),
                    hsum_i32x4(a33),
                ],
            ];
            for i in 0..wr0.len() {
                let (wi0, wi1, wi2, wi3) = (
                    i32::from(wr0[i]),
                    i32::from(wr1[i]),
                    i32::from(wr2[i]),
                    i32::from(wr3[i]),
                );
                let xs = [
                    i32::from(x0r[i]),
                    i32::from(x1r[i]),
                    i32::from(x2r[i]),
                    i32::from(x3r[i]),
                ];
                for dt in 0..4 {
                    s[dt][0] += wi0 * xs[dt];
                    s[dt][1] += wi1 * xs[dt];
                    s[dt][2] += wi2 * xs[dt];
                    s[dt][3] += wi3 * xs[dt];
                }
            }
            let ws_arr = [ws0, ws1, ws2, ws3];
            let wsum_arr = [wsum0, wsum1, wsum2, wsum3];
            let b_arr = [b0, b1, b2, b3];
            for (dt, sr) in s.iter().enumerate() {
                let idx = (t + dt) * out_dim + r;
                let xsc = x_scales[t + dt];
                let xmn = x_mins[t + dt];
                for dr in 0..4 {
                    let v = (sr[dr] as f32)
                        .mul_add(xsc * ws_arr[dr], xmn.mul_add(wsum_arr[dr], b_arr[dr]));
                    if accumulate {
                        out[idx + dr] += v;
                    } else {
                        out[idx + dr] = v;
                    }
                }
            }
            t += 4;
        }

        while t < t_len {
            let (xc, xr) = x_u7[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
            for (cx, (((cw0, cw1), cw2), cw3)) in
                xc.iter().zip(wc0.iter().zip(wc1).zip(wc2).zip(wc3))
            {
                let vx = load_u8x16(cx);
                a0 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw0), vx, a0);
                a1 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw1), vx, a1);
                a2 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw2), vx, a2);
                a3 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw3), vx, a3);
            }
            let mut st = [
                hsum_i32x4(a0),
                hsum_i32x4(a1),
                hsum_i32x4(a2),
                hsum_i32x4(a3),
            ];
            for i in 0..wr0.len() {
                let xi = i32::from(xr[i]);
                st[0] += i32::from(wr0[i]) * xi;
                st[1] += i32::from(wr1[i]) * xi;
                st[2] += i32::from(wr2[i]) * xi;
                st[3] += i32::from(wr3[i]) * xi;
            }
            let ws_arr = [ws0, ws1, ws2, ws3];
            let wsum_arr = [wsum0, wsum1, wsum2, wsum3];
            let b_arr = [b0, b1, b2, b3];
            let idx = t * out_dim + r;
            let xsc = x_scales[t];
            let xmn = x_mins[t];
            for dr in 0..4 {
                let v =
                    (st[dr] as f32).mul_add(xsc * ws_arr[dr], xmn.mul_add(wsum_arr[dr], b_arr[dr]));
                if accumulate {
                    out[idx + dr] += v;
                } else {
                    out[idx + dr] = v;
                }
            }
            t += 1;
        }
        r += 4;
    }

    while r < out_dim {
        let w_row = &w_i8[r * in_dim..(r + 1) * in_dim];
        let ws = scales[r];
        let b_val = bias.map_or(0.0, |bs| bs[r]);
        let w_sum_f = (w_row.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws;
        let (wc, wr) = w_row.as_chunks::<16>();
        for t in 0..t_len {
            let (xc, xr) = x_u7[t * in_dim..(t + 1) * in_dim].as_chunks::<16>();
            let mut at = zero_v;
            for (cw, cx) in wc.iter().zip(xc.iter()) {
                at = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw), load_u8x16(cx), at);
            }
            let mut st = hsum_i32x4(at);
            for (&wi, &xi) in wr.iter().zip(xr.iter()) {
                st += i32::from(wi) * i32::from(xi);
            }
            let v = (st as f32).mul_add(x_scales[t] * ws, x_mins[t].mul_add(w_sum_f, b_val));
            if accumulate {
                out[t * out_dim + r] += v;
            } else {
                out[t * out_dim + r] = v;
            }
        }
        r += 1;
    }
}

/// Relaxed-SIMD `SDOT`/`VNNI` 4-row unrolled single-vector Q4 MatVec (`t_len = 1`) for
/// autoregressive LLM KV-cache token generation (`TinyStories` / `Qwen` / `Llama`).
/// Uses zero heap allocations for `in_dim <= 4096`.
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
    if in_dim <= 4096 && groups_per_row <= 256 {
        let mut x_q_stack = [0i8; 4096];
        let mut x_sc_stack = [0.0f32; 256];
        let mut x_sm_stack = [0i32; 256];
        quantize_row_group_i8_into(
            &x[..in_dim],
            group_size,
            &mut x_q_stack[..in_dim],
            &mut x_sc_stack[..groups_per_row],
            &mut x_sm_stack[..groups_per_row],
        );
        linear_q4_group_vec_sdot_inner(
            &x_q_stack[..in_dim],
            &x_sc_stack[..groups_per_row],
            &x_sm_stack[..groups_per_row],
            in_dim,
            w_packed,
            scales,
            group_size,
            out_dim,
            bias,
            out,
        );
        return;
    }

    let mut xq = QuantizedActivationsI8::default();
    quantize_activations_group_i8(x, in_dim, 1, in_dim, group_size, &mut xq);
    linear_q4_group_vec_sdot_inner(
        &xq.data, &xq.scales, &xq.sums8, in_dim, w_packed, scales, group_size, out_dim, bias, out,
    );
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[allow(clippy::too_many_arguments)]
fn linear_q4_group_vec_sdot_inner(
    x_q: &[i8],
    x_scales: &[f32],
    x_sums8: &[i32],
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
    let (x_chunks, _) = x_q.as_chunks::<16>();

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
            let c1 = c0 + chunks_per_group;
            let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
            for (cx, (((cw0, cw1), cw2), cw3)) in x_chunks[c0..c1].iter().zip(
                w0[c0..c1]
                    .iter()
                    .zip(&w1[c0..c1])
                    .zip(&w2[c0..c1])
                    .zip(&w3[c0..c1]),
            ) {
                let vx = load_i8x16(cx);
                a0 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw0), a0);
                a1 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw1), a1);
                a2 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw2), a2);
                a3 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(cw3), a3);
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
            let c1 = c0 + chunks_per_group;
            let mut a0 = zero_v;
            for (cx, cw) in x_chunks[c0..c1].iter().zip(&w0[c0..c1]) {
                a0 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cx), unpack_q4_u4x16(cw), a0);
            }
            f0 = ((hsum_i32x4(a0) - x_sums8[g]) as f32).mul_add(x_scales[g] * s0[g], f0);
        }
        out[r] = f0;
        r += 1;
    }
}

/// Baseline WASM32 SIMD128 2-row unrolled 16-nibble vectorized single-vector Q4 MatVec (`t_len = 1`)
/// with bounds-check-free zipped slices and single-instruction `v128.load64_zero` unpacks.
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
    use core::arch::wasm32::f32x4_add;

    let groups_per_row = in_dim / group_size;
    let bytes_per_row = in_dim / 2;
    let chunks_per_group = group_size / 16;
    let eight = i8x16_splat(8);
    let zero = f32x4_splat(0.0);
    let (x16, _) = x[..in_dim].as_chunks::<16>();

    let mut r = 0usize;
    while r + 2 <= out_dim {
        let (w0, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let (w1, _) = w_packed[(r + 1) * bytes_per_row..(r + 2) * bytes_per_row].as_chunks::<8>();
        let s0 = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let s1 = &scales[(r + 1) * groups_per_row..(r + 2) * groups_per_row];
        let mut t0 = bias.map_or(0.0, |bs| bs[r]);
        let mut t1 = bias.map_or(0.0, |bs| bs[r + 1]);
        for g in 0..groups_per_row {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let (mut a00, mut a01) = (zero, zero);
            let (mut a10, mut a11) = (zero, zero);
            for (xc, (cw0, cw1)) in x16[c0..c1].iter().zip(w0[c0..c1].iter().zip(&w1[c0..c1])) {
                let xv0 = f32x4(xc[0], xc[1], xc[2], xc[3]);
                let xv1 = f32x4(xc[4], xc[5], xc[6], xc[7]);
                let xv2 = f32x4(xc[8], xc[9], xc[10], xc[11]);
                let xv3 = f32x4(xc[12], xc[13], xc[14], xc[15]);

                let q0 = i8x16_sub(unpack_q4_u4x16(cw0), eight);
                let l0 = i16x8_extend_low_i8x16(q0);
                let h0 = i16x8_extend_high_i8x16(q0);
                a00 = f32x4_add(
                    a00,
                    f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(l0))),
                );
                a01 = f32x4_add(
                    a01,
                    f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(l0))),
                );
                a00 = f32x4_add(
                    a00,
                    f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(h0))),
                );
                a01 = f32x4_add(
                    a01,
                    f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(h0))),
                );

                let q1 = i8x16_sub(unpack_q4_u4x16(cw1), eight);
                let l1 = i16x8_extend_low_i8x16(q1);
                let h1 = i16x8_extend_high_i8x16(q1);
                a10 = f32x4_add(
                    a10,
                    f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(l1))),
                );
                a11 = f32x4_add(
                    a11,
                    f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(l1))),
                );
                a10 = f32x4_add(
                    a10,
                    f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(h1))),
                );
                a11 = f32x4_add(
                    a11,
                    f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(h1))),
                );
            }
            let sv0 = f32x4_add(a00, a01);
            let sv1 = f32x4_add(a10, a11);
            let g0 = f32x4_extract_lane::<0>(sv0)
                + f32x4_extract_lane::<1>(sv0)
                + f32x4_extract_lane::<2>(sv0)
                + f32x4_extract_lane::<3>(sv0);
            let g1 = f32x4_extract_lane::<0>(sv1)
                + f32x4_extract_lane::<1>(sv1)
                + f32x4_extract_lane::<2>(sv1)
                + f32x4_extract_lane::<3>(sv1);
            t0 = g0.mul_add(s0[g], t0);
            t1 = g1.mul_add(s1[g], t1);
        }
        out[r] = t0;
        out[r + 1] = t1;
        r += 2;
    }

    while r < out_dim {
        let (w_c, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut total = bias.map_or(0.0, |bs| bs[r]);
        for (g, &sc) in s_row.iter().enumerate() {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let (mut acc0, mut acc1) = (zero, zero);
            for (xc, cw) in x16[c0..c1].iter().zip(&w_c[c0..c1]) {
                let q = i8x16_sub(unpack_q4_u4x16(cw), eight);
                let lo16 = i16x8_extend_low_i8x16(q);
                let hi16 = i16x8_extend_high_i8x16(q);
                let xv0 = f32x4(xc[0], xc[1], xc[2], xc[3]);
                let xv1 = f32x4(xc[4], xc[5], xc[6], xc[7]);
                let xv2 = f32x4(xc[8], xc[9], xc[10], xc[11]);
                let xv3 = f32x4(xc[12], xc[13], xc[14], xc[15]);
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16))),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16))),
                );
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16))),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16))),
                );
            }
            let sum_v = f32x4_add(acc0, acc1);
            let g_sum = f32x4_extract_lane::<0>(sum_v)
                + f32x4_extract_lane::<1>(sum_v)
                + f32x4_extract_lane::<2>(sum_v)
                + f32x4_extract_lane::<3>(sum_v);
            total = g_sum.mul_add(sc, total);
        }
        out[r] = total;
        r += 1;
    }
}
