//! Symmetric per-row INT8 × dynamic INT8 (`i8 × i8 -> i32`) SIMD128 & native microkernels
//! (`clade:DES-605`).
//!
//! Provides exact overflow-free 16-wide `wasm32::simd128` `i16x8_extmul` dot products (fast on
//! all browsers including WebKit/Safari without requiring `relaxed-simd`), reusable pre-quantized
//! activation GEMV (`4`-row tiled) and batched GEMM (`2×4`-tiled), and indexed row-subset linear
//! projections (single-query and 2-query paired) for sparse output heads and beam search.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4_abs, f32x4_extract_lane, f32x4_mul, f32x4_nearest, f32x4_pmax, f32x4_pmin, f32x4_splat,
    i8x16_narrow_i16x8, i16x8_add, i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16,
    i16x8_narrow_i32x4, i32x4_add, i32x4_extadd_pairwise_i16x8, i32x4_extract_lane, i32x4_splat,
    i32x4_trunc_sat_f32x4, u64x2, u64x2_extract_lane, v128,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn load_i8x16_unaligned(c: &[i8; 16]) -> v128 {
    let v = u128::from_le_bytes([
        c[0] as u8,
        c[1] as u8,
        c[2] as u8,
        c[3] as u8,
        c[4] as u8,
        c[5] as u8,
        c[6] as u8,
        c[7] as u8,
        c[8] as u8,
        c[9] as u8,
        c[10] as u8,
        c[11] as u8,
        c[12] as u8,
        c[13] as u8,
        c[14] as u8,
        c[15] as u8,
    ]);
    u64x2(v as u64, (v >> 64) as u64)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn store_i8x16_unaligned(dst: &mut [i8; 16], v: v128) {
    let lo = u64x2_extract_lane::<0>(v).to_le_bytes();
    let hi = u64x2_extract_lane::<1>(v).to_le_bytes();
    dst[0] = lo[0] as i8;
    dst[1] = lo[1] as i8;
    dst[2] = lo[2] as i8;
    dst[3] = lo[3] as i8;
    dst[4] = lo[4] as i8;
    dst[5] = lo[5] as i8;
    dst[6] = lo[6] as i8;
    dst[7] = lo[7] as i8;
    dst[8] = hi[0] as i8;
    dst[9] = hi[1] as i8;
    dst[10] = hi[2] as i8;
    dst[11] = hi[3] as i8;
    dst[12] = hi[4] as i8;
    dst[13] = hi[5] as i8;
    dst[14] = hi[6] as i8;
    dst[15] = hi[7] as i8;
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_f32x4_bits(c: &[f32; 4]) -> v128 {
    let lo = u64::from(c[0].to_bits()) | (u64::from(c[1].to_bits()) << 32);
    let hi = u64::from(c[2].to_bits()) | (u64::from(c[3].to_bits()) << 32);
    u64x2(lo, hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub(crate) fn hsum_i32x4_simd128(v: v128) -> i32 {
    (i32x4_extract_lane::<0>(v) + i32x4_extract_lane::<1>(v))
        + (i32x4_extract_lane::<2>(v) + i32x4_extract_lane::<3>(v))
}

/// 16-wide signed INT8 dot product accumulate via `i16x8_extmul_{low,high}` + `i16x8_add` +
/// `i32x4_extadd_pairwise_i16x8`. Exact (overflow-free) whenever at least one operand is
/// symmetrically quantized in `[-127, 127]` (`|-128 * 127| * 2 = 32512 <= i16::MAX`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot_i8x16_extmul(acc: v128, a: v128, b: v128) -> v128 {
    let p_lo = i16x8_extmul_low_i8x16(a, b);
    let p_hi = i16x8_extmul_high_i8x16(a, b);
    i32x4_add(acc, i32x4_extadd_pairwise_i16x8(i16x8_add(p_lo, p_hi)))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(crate) fn dot_i8_chunk16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    s0 += i32::from(a[0]) * i32::from(b[0]) + i32::from(a[4]) * i32::from(b[4]);
    s1 += i32::from(a[1]) * i32::from(b[1]) + i32::from(a[5]) * i32::from(b[5]);
    s2 += i32::from(a[2]) * i32::from(b[2]) + i32::from(a[6]) * i32::from(b[6]);
    s3 += i32::from(a[3]) * i32::from(b[3]) + i32::from(a[7]) * i32::from(b[7]);
    s0 += i32::from(a[8]) * i32::from(b[8]) + i32::from(a[12]) * i32::from(b[12]);
    s1 += i32::from(a[9]) * i32::from(b[9]) + i32::from(a[13]) * i32::from(b[13]);
    s2 += i32::from(a[10]) * i32::from(b[10]) + i32::from(a[14]) * i32::from(b[14]);
    s3 += i32::from(a[11]) * i32::from(b[11]) + i32::from(a[15]) * i32::from(b[15]);
    (s0 + s1) + (s2 + s3)
}

/// Symmetrically quantizes `x` into `out_q` (`[-127, 127]`) and returns `scale = max(|x|) / 127.0`.
///
/// Uses 16-wide SIMD128 narrowing (`i16x8_narrow_i32x4` + `i8x16_narrow_i16x8`) on `wasm32`.
/// Returns `1.0` and fills `out_q` with zeros when `max(|x|) <= 1e-12`.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::quant::quantize_vec_i8;
///
/// let x = [0.0f32, 1.0, -0.5, 0.25];
/// let mut q = [0i8; 4];
/// let scale = quantize_vec_i8(&x, &mut q);
/// assert_eq!(q[1], 127);
/// assert!((f32::from(q[2]) * scale - (-0.5)).abs() < 0.01);
/// ```
#[inline]
pub fn quantize_vec_i8(x: &[f32], out_q: &mut [i8]) -> f32 {
    let n = x.len().min(out_q.len());
    let xs = &x[..n];
    let qs = &mut out_q[..n];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (xc, xr) = xs.as_chunks::<4>();
        let mut vmax = f32x4_splat(0.0);
        for c in xc {
            vmax = f32x4_pmax(vmax, f32x4_abs(load_f32x4_bits(c)));
        }
        let mut max_abs = f32x4_extract_lane::<0>(vmax)
            .max(f32x4_extract_lane::<1>(vmax))
            .max(f32x4_extract_lane::<2>(vmax).max(f32x4_extract_lane::<3>(vmax)));
        for &v in xr {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            qs.fill(0);
            return 1.0;
        }
        let scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        let vinv = f32x4_splat(inv);
        let vmin = f32x4_splat(-127.0);
        let vmax_c = f32x4_splat(127.0);

        let (x16, x16_rem) = xs.as_chunks::<16>();
        let (q16, q16_rem) = qs.as_chunks_mut::<16>();
        for (src, dst) in x16.iter().zip(q16.iter_mut()) {
            let (s4, _) = src.as_chunks::<4>();
            let i0 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(
                    f32x4_nearest(f32x4_mul(load_f32x4_bits(&s4[0]), vinv)),
                    vmin,
                ),
                vmax_c,
            ));
            let i1 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(
                    f32x4_nearest(f32x4_mul(load_f32x4_bits(&s4[1]), vinv)),
                    vmin,
                ),
                vmax_c,
            ));
            let i2 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(
                    f32x4_nearest(f32x4_mul(load_f32x4_bits(&s4[2]), vinv)),
                    vmin,
                ),
                vmax_c,
            ));
            let i3 = i32x4_trunc_sat_f32x4(f32x4_pmin(
                f32x4_pmax(
                    f32x4_nearest(f32x4_mul(load_f32x4_bits(&s4[3]), vinv)),
                    vmin,
                ),
                vmax_c,
            ));
            let h0 = i16x8_narrow_i32x4(i0, i1);
            let h1 = i16x8_narrow_i32x4(i2, i3);
            store_i8x16_unaligned(dst, i8x16_narrow_i16x8(h0, h1));
        }
        for (slot, &v) in q16_rem.iter_mut().zip(x16_rem.iter()) {
            *slot = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        scale
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (xc, xr) = xs.as_chunks::<4>();
        let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &c in xc {
            m0 = m0.max(c[0].abs());
            m1 = m1.max(c[1].abs());
            m2 = m2.max(c[2].abs());
            m3 = m3.max(c[3].abs());
        }
        let mut max_abs = m0.max(m1).max(m2.max(m3));
        for &v in xr {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs <= 1e-12 {
            qs.fill(0);
            return 1.0;
        }
        let scale = max_abs / 127.0;
        let inv = 127.0 / max_abs;
        for (slot, &v) in qs.iter_mut().zip(xs.iter()) {
            *slot = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        scale
    }
}

/// Quantized `i8 × i8 -> i32` dot product (16-wide `i16x8_extmul` SIMD on `wasm32+simd128`).
///
/// Exact whenever at least one operand is symmetrically bounded in `[-127, 127]`.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::quant::dot_i8;
///
/// assert_eq!(dot_i8(&[2, -3, 4], &[5, 6, -1]), 2 * 5 + (-3) * 6 + 4 * (-1));
/// ```
#[inline]
#[must_use]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<16>();
    let (bc, br) = b[..n].as_chunks::<16>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = i32x4_splat(0);
        for (av, bv) in ac.iter().zip(bc.iter()) {
            acc = dot_i8x16_extmul(acc, load_i8x16_unaligned(av), load_i8x16_unaligned(bv));
        }
        let mut sum = hsum_i32x4_simd128(acc);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += i32::from(x) * i32::from(y);
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0i32;
        for (av, bv) in ac.iter().zip(bc.iter()) {
            sum += dot_i8_chunk16(av, bv);
        }
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += i32::from(x) * i32::from(y);
        }
        sum
    }
}

/// Computes 4 simultaneous `i8 × i8 -> i32` dot products sharing one `x` vector.
#[inline(always)]
fn dot4_i8(r0: &[i8], r1: &[i8], r2: &[i8], r3: &[i8], x: &[i8]) -> [i32; 4] {
    let n = x.len();
    let (xc, xr) = x.as_chunks::<16>();
    let (c0, t0) = r0[..n].as_chunks::<16>();
    let (c1, t1) = r1[..n].as_chunks::<16>();
    let (c2, t2) = r2[..n].as_chunks::<16>();
    let (c3, t3) = r3[..n].as_chunks::<16>();
    let m = xc
        .len()
        .min(c0.len())
        .min(c1.len())
        .min(c2.len())
        .min(c3.len());
    let xc = &xc[..m];
    let c0 = &c0[..m];
    let c1 = &c1[..m];
    let c2 = &c2[..m];
    let c3 = &c3[..m];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut a0 = i32x4_splat(0);
        let mut a1 = i32x4_splat(0);
        let mut a2 = i32x4_splat(0);
        let mut a3 = i32x4_splat(0);
        for ((((xv, v0), v1), v2), v3) in xc
            .iter()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            let vx = load_i8x16_unaligned(xv);
            a0 = dot_i8x16_extmul(a0, vx, load_i8x16_unaligned(v0));
            a1 = dot_i8x16_extmul(a1, vx, load_i8x16_unaligned(v1));
            a2 = dot_i8x16_extmul(a2, vx, load_i8x16_unaligned(v2));
            a3 = dot_i8x16_extmul(a3, vx, load_i8x16_unaligned(v3));
        }
        let mut s0 = hsum_i32x4_simd128(a0);
        let mut s1 = hsum_i32x4_simd128(a1);
        let mut s2 = hsum_i32x4_simd128(a2);
        let mut s3 = hsum_i32x4_simd128(a3);
        let rem = xr
            .len()
            .min(t0.len())
            .min(t1.len())
            .min(t2.len())
            .min(t3.len());
        for k in 0..rem {
            let xv = i32::from(xr[k]);
            s0 += i32::from(t0[k]) * xv;
            s1 += i32::from(t1[k]) * xv;
            s2 += i32::from(t2[k]) * xv;
            s3 += i32::from(t3[k]) * xv;
        }
        [s0, s1, s2, s3]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        for k in 0..m {
            let xv = &xc[k];
            s0 += dot_i8_chunk16(&c0[k], xv);
            s1 += dot_i8_chunk16(&c1[k], xv);
            s2 += dot_i8_chunk16(&c2[k], xv);
            s3 += dot_i8_chunk16(&c3[k], xv);
        }
        let rem = xr
            .len()
            .min(t0.len())
            .min(t1.len())
            .min(t2.len())
            .min(t3.len());
        for k in 0..rem {
            let xv = i32::from(xr[k]);
            s0 += i32::from(t0[k]) * xv;
            s1 += i32::from(t1[k]) * xv;
            s2 += i32::from(t2[k]) * xv;
            s3 += i32::from(t3[k]) * xv;
        }
        [s0, s1, s2, s3]
    }
}

/// 4-row-tiled INT8 × INT8 matrix-vector product with pre-quantized input `(x_q, x_scale)`.
///
/// `w_data` is row-major `[rows, cols]`, `w_scales` is `[rows]`, and
/// `out[r] = dot_i8(w[r], x_q) * (w_scales[r] * x_scale) + bias[r]`.
/// Sharing `(x_q, x_scale)` across Q/K/V or Gate/Up projections avoids redundant activation
/// quantization.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_i8_vec_prequant(
    w_data: &[i8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scale: f32,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let r_lim = rows
        .min(out.len())
        .min(w_scales.len())
        .min(w_data.len() / cols);
    let x_slice = &x_q[..cols];
    let mut r = 0usize;
    while r + 4 <= r_lim {
        let base = r * cols;
        let dots = dot4_i8(
            &w_data[base..base + cols],
            &w_data[base + cols..base + 2 * cols],
            &w_data[base + 2 * cols..base + 3 * cols],
            &w_data[base + 3 * cols..base + 4 * cols],
            x_slice,
        );
        let mut v0 = (dots[0] as f32) * (w_scales[r] * x_scale);
        let mut v1 = (dots[1] as f32) * (w_scales[r + 1] * x_scale);
        let mut v2 = (dots[2] as f32) * (w_scales[r + 2] * x_scale);
        let mut v3 = (dots[3] as f32) * (w_scales[r + 3] * x_scale);
        if let Some(b) = bias
            && r + 4 <= b.len()
        {
            v0 += b[r];
            v1 += b[r + 1];
            v2 += b[r + 2];
            v3 += b[r + 3];
        }
        out[r] = v0;
        out[r + 1] = v1;
        out[r + 2] = v2;
        out[r + 3] = v3;
        r += 4;
    }
    while r < r_lim {
        let row = &w_data[r * cols..(r + 1) * cols];
        let mut v = (dot_i8(row, x_slice) as f32) * (w_scales[r] * x_scale);
        if let Some(b) = bias
            && let Some(&bv) = b.get(r)
        {
            v += bv;
        }
        out[r] = v;
        r += 1;
    }
}

/// 4-row-tiled INT8 × INT8 matrix-vector product dynamically quantizing `x` into `x_q_buf`.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_i8_vec(
    w_data: &[i8],
    w_scales: &[f32],
    x: &[f32],
    x_q_buf: &mut [i8],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let x_scale = quantize_vec_i8(&x[..cols], &mut x_q_buf[..cols]);
    linear_q8_i8_vec_prequant(
        w_data,
        w_scales,
        &x_q_buf[..cols],
        x_scale,
        bias,
        rows,
        cols,
        out,
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x4_i8_wasm(
    w0: &[i8],
    w1: &[i8],
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
) -> ([i32; 4], [i32; 4]) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let (x1c, x1r) = x1[..n].as_chunks::<16>();
    let (x2c, x2r) = x2[..n].as_chunks::<16>();
    let (x3c, x3r) = x3[..n].as_chunks::<16>();
    let m = w0c
        .len()
        .min(w1c.len())
        .min(x0c.len())
        .min(x1c.len())
        .min(x2c.len())
        .min(x3c.len());

    let (mut a00, mut a01, mut a02, mut a03) = (
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
    );
    let (mut a10, mut a11, mut a12, mut a13) = (
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
        i32x4_splat(0),
    );
    for k in 0..m {
        let vw0 = load_i8x16_unaligned(&w0c[k]);
        let vw1 = load_i8x16_unaligned(&w1c[k]);

        let vx0 = load_i8x16_unaligned(&x0c[k]);
        a00 = dot_i8x16_extmul(a00, vw0, vx0);
        a10 = dot_i8x16_extmul(a10, vw1, vx0);

        let vx1 = load_i8x16_unaligned(&x1c[k]);
        a01 = dot_i8x16_extmul(a01, vw0, vx1);
        a11 = dot_i8x16_extmul(a11, vw1, vx1);

        let vx2 = load_i8x16_unaligned(&x2c[k]);
        a02 = dot_i8x16_extmul(a02, vw0, vx2);
        a12 = dot_i8x16_extmul(a12, vw1, vx2);

        let vx3 = load_i8x16_unaligned(&x3c[k]);
        a03 = dot_i8x16_extmul(a03, vw0, vx3);
        a13 = dot_i8x16_extmul(a13, vw1, vx3);
    }
    let mut d0 = [
        hsum_i32x4_simd128(a00),
        hsum_i32x4_simd128(a01),
        hsum_i32x4_simd128(a02),
        hsum_i32x4_simd128(a03),
    ];
    let mut d1 = [
        hsum_i32x4_simd128(a10),
        hsum_i32x4_simd128(a11),
        hsum_i32x4_simd128(a12),
        hsum_i32x4_simd128(a13),
    ];
    let rem = w0r
        .len()
        .min(w1r.len())
        .min(x0r.len())
        .min(x1r.len())
        .min(x2r.len())
        .min(x3r.len());
    for k in 0..rem {
        let w0v = i32::from(w0r[k]);
        let w1v = i32::from(w1r[k]);
        let xv = [
            i32::from(x0r[k]),
            i32::from(x1r[k]),
            i32::from(x2r[k]),
            i32::from(x3r[k]),
        ];
        for j in 0..4 {
            d0[j] += w0v * xv[j];
            d1[j] += w1v * xv[j];
        }
    }
    (d0, d1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x3_i8_wasm(w0: &[i8], w1: &[i8], x0: &[i8], x1: &[i8], x2: &[i8]) -> ([i32; 3], [i32; 3]) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let (x1c, x1r) = x1[..n].as_chunks::<16>();
    let (x2c, x2r) = x2[..n].as_chunks::<16>();
    let m = w0c
        .len()
        .min(w1c.len())
        .min(x0c.len())
        .min(x1c.len())
        .min(x2c.len());
    let (mut a00, mut a01, mut a02) = (i32x4_splat(0), i32x4_splat(0), i32x4_splat(0));
    let (mut a10, mut a11, mut a12) = (i32x4_splat(0), i32x4_splat(0), i32x4_splat(0));
    for k in 0..m {
        let vw0 = load_i8x16_unaligned(&w0c[k]);
        let vw1 = load_i8x16_unaligned(&w1c[k]);
        let vx0 = load_i8x16_unaligned(&x0c[k]);
        a00 = dot_i8x16_extmul(a00, vw0, vx0);
        a10 = dot_i8x16_extmul(a10, vw1, vx0);
        let vx1 = load_i8x16_unaligned(&x1c[k]);
        a01 = dot_i8x16_extmul(a01, vw0, vx1);
        a11 = dot_i8x16_extmul(a11, vw1, vx1);
        let vx2 = load_i8x16_unaligned(&x2c[k]);
        a02 = dot_i8x16_extmul(a02, vw0, vx2);
        a12 = dot_i8x16_extmul(a12, vw1, vx2);
    }
    let mut d0 = [
        hsum_i32x4_simd128(a00),
        hsum_i32x4_simd128(a01),
        hsum_i32x4_simd128(a02),
    ];
    let mut d1 = [
        hsum_i32x4_simd128(a10),
        hsum_i32x4_simd128(a11),
        hsum_i32x4_simd128(a12),
    ];
    let rem = w0r
        .len()
        .min(w1r.len())
        .min(x0r.len())
        .min(x1r.len())
        .min(x2r.len());
    for k in 0..rem {
        let w0v = i32::from(w0r[k]);
        let w1v = i32::from(w1r[k]);
        let xv = [i32::from(x0r[k]), i32::from(x1r[k]), i32::from(x2r[k])];
        for j in 0..3 {
            d0[j] += w0v * xv[j];
            d1[j] += w1v * xv[j];
        }
    }
    (d0, d1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x2_i8_wasm(w0: &[i8], w1: &[i8], x0: &[i8], x1: &[i8]) -> ([i32; 2], [i32; 2]) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let (x1c, x1r) = x1[..n].as_chunks::<16>();
    let m = w0c.len().min(w1c.len()).min(x0c.len()).min(x1c.len());
    let (mut a00, mut a01) = (i32x4_splat(0), i32x4_splat(0));
    let (mut a10, mut a11) = (i32x4_splat(0), i32x4_splat(0));
    for k in 0..m {
        let vw0 = load_i8x16_unaligned(&w0c[k]);
        let vw1 = load_i8x16_unaligned(&w1c[k]);
        let vx0 = load_i8x16_unaligned(&x0c[k]);
        a00 = dot_i8x16_extmul(a00, vw0, vx0);
        a10 = dot_i8x16_extmul(a10, vw1, vx0);
        let vx1 = load_i8x16_unaligned(&x1c[k]);
        a01 = dot_i8x16_extmul(a01, vw0, vx1);
        a11 = dot_i8x16_extmul(a11, vw1, vx1);
    }
    let mut d0 = [hsum_i32x4_simd128(a00), hsum_i32x4_simd128(a01)];
    let mut d1 = [hsum_i32x4_simd128(a10), hsum_i32x4_simd128(a11)];
    let rem = w0r.len().min(w1r.len()).min(x0r.len()).min(x1r.len());
    for k in 0..rem {
        let w0v = i32::from(w0r[k]);
        let w1v = i32::from(w1r[k]);
        let x0v = i32::from(x0r[k]);
        let x1v = i32::from(x1r[k]);
        d0[0] += w0v * x0v;
        d0[1] += w0v * x1v;
        d1[0] += w1v * x0v;
        d1[1] += w1v * x1v;
    }
    (d0, d1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn dot2x1_i8_wasm(w0: &[i8], w1: &[i8], x0: &[i8]) -> (i32, i32) {
    let n = w0.len();
    let (w0c, w0r) = w0.as_chunks::<16>();
    let (w1c, w1r) = w1[..n].as_chunks::<16>();
    let (x0c, x0r) = x0[..n].as_chunks::<16>();
    let m = w0c.len().min(w1c.len()).min(x0c.len());
    let (mut a0, mut a1) = (i32x4_splat(0), i32x4_splat(0));
    for k in 0..m {
        let vx0 = load_i8x16_unaligned(&x0c[k]);
        a0 = dot_i8x16_extmul(a0, load_i8x16_unaligned(&w0c[k]), vx0);
        a1 = dot_i8x16_extmul(a1, load_i8x16_unaligned(&w1c[k]), vx0);
    }
    let mut d0 = hsum_i32x4_simd128(a0);
    let mut d1 = hsum_i32x4_simd128(a1);
    let rem = w0r.len().min(w1r.len()).min(x0r.len());
    for k in 0..rem {
        let xv = i32::from(x0r[k]);
        d0 += i32::from(w0r[k]) * xv;
        d1 += i32::from(w1r[k]) * xv;
    }
    (d0, d1)
}

/// 4-token-tiled INT8 × INT8 GEMM (`out[t, r] = dot_i8(w[r], x_q[t]) * (w_scales[r] *
/// x_scales[t])`) with pre-quantized `x_q[seq, cols]`.
///
/// Uses row-outer `2×4` `extmul` tiling on `wasm32+simd128` (streams weights once across all
/// tokens without FP32 dequantization) and row-outer `1×4` tiling on native CPUs.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_i8_batch_prequant(
    w_data: &[i8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scales: &[f32],
    seq: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    if seq == 0 || rows == 0 || cols == 0 {
        return;
    }
    if seq == 1 {
        linear_q8_i8_vec_prequant(
            w_data,
            w_scales,
            &x_q[..cols],
            x_scales[0],
            None,
            rows,
            cols,
            &mut out[..rows],
        );
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut r = 0usize;
        while r + 2 <= rows {
            let w0 = &w_data[r * cols..(r + 1) * cols];
            let w1 = &w_data[(r + 1) * cols..(r + 2) * cols];
            let ws0 = w_scales[r];
            let ws1 = w_scales[r + 1];

            let mut t = 0usize;
            while t + 4 <= seq {
                let (d0, d1) = dot2x4_i8_wasm(
                    w0,
                    w1,
                    &x_q[t * cols..(t + 1) * cols],
                    &x_q[(t + 1) * cols..(t + 2) * cols],
                    &x_q[(t + 2) * cols..(t + 3) * cols],
                    &x_q[(t + 3) * cols..(t + 4) * cols],
                );
                for j in 0..4 {
                    let xs = x_scales[t + j];
                    let o = (t + j) * rows + r;
                    out[o] = (d0[j] as f32) * (ws0 * xs);
                    out[o + 1] = (d1[j] as f32) * (ws1 * xs);
                }
                t += 4;
            }
            match seq - t {
                3 => {
                    let (d0, d1) = dot2x3_i8_wasm(
                        w0,
                        w1,
                        &x_q[t * cols..(t + 1) * cols],
                        &x_q[(t + 1) * cols..(t + 2) * cols],
                        &x_q[(t + 2) * cols..(t + 3) * cols],
                    );
                    for j in 0..3 {
                        let xs = x_scales[t + j];
                        let o = (t + j) * rows + r;
                        out[o] = (d0[j] as f32) * (ws0 * xs);
                        out[o + 1] = (d1[j] as f32) * (ws1 * xs);
                    }
                }
                2 => {
                    let (d0, d1) = dot2x2_i8_wasm(
                        w0,
                        w1,
                        &x_q[t * cols..(t + 1) * cols],
                        &x_q[(t + 1) * cols..(t + 2) * cols],
                    );
                    for j in 0..2 {
                        let xs = x_scales[t + j];
                        let o = (t + j) * rows + r;
                        out[o] = (d0[j] as f32) * (ws0 * xs);
                        out[o + 1] = (d1[j] as f32) * (ws1 * xs);
                    }
                }
                1 => {
                    let (d0, d1) = dot2x1_i8_wasm(w0, w1, &x_q[t * cols..(t + 1) * cols]);
                    let xs = x_scales[t];
                    let o = t * rows + r;
                    out[o] = (d0 as f32) * (ws0 * xs);
                    out[o + 1] = (d1 as f32) * (ws1 * xs);
                }
                _ => {}
            }
            r += 2;
        }
        if r < rows {
            let w_row = &w_data[r * cols..(r + 1) * cols];
            let ws = w_scales[r];
            let mut t = 0usize;
            while t + 4 <= seq {
                let dots = dot4_i8(
                    &x_q[t * cols..(t + 1) * cols],
                    &x_q[(t + 1) * cols..(t + 2) * cols],
                    &x_q[(t + 2) * cols..(t + 3) * cols],
                    &x_q[(t + 3) * cols..(t + 4) * cols],
                    w_row,
                );
                for j in 0..4 {
                    out[(t + j) * rows + r] = (dots[j] as f32) * (ws * x_scales[t + j]);
                }
                t += 4;
            }
            while t < seq {
                let x_row = &x_q[t * cols..(t + 1) * cols];
                out[t * rows + r] = (dot_i8(w_row, x_row) as f32) * (ws * x_scales[t]);
                t += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (r, &ws) in w_scales.iter().enumerate().take(rows) {
            let w_row = &w_data[r * cols..(r + 1) * cols];
            let mut t = 0usize;
            while t + 4 <= seq {
                let dots = dot4_i8(
                    &x_q[t * cols..(t + 1) * cols],
                    &x_q[(t + 1) * cols..(t + 2) * cols],
                    &x_q[(t + 2) * cols..(t + 3) * cols],
                    &x_q[(t + 3) * cols..(t + 4) * cols],
                    w_row,
                );
                out[t * rows + r] = (dots[0] as f32) * (ws * x_scales[t]);
                out[(t + 1) * rows + r] = (dots[1] as f32) * (ws * x_scales[t + 1]);
                out[(t + 2) * rows + r] = (dots[2] as f32) * (ws * x_scales[t + 2]);
                out[(t + 3) * rows + r] = (dots[3] as f32) * (ws * x_scales[t + 3]);
                t += 4;
            }
            while t < seq {
                let xt = &x_q[t * cols..(t + 1) * cols];
                out[t * rows + r] = (dot_i8(w_row, xt) as f32) * (ws * x_scales[t]);
                t += 1;
            }
        }
    }
}

/// 4-row-tiled indexed row-subset INT8 × INT8 projection (e.g. lexical shortlist / sparse head):
/// `out[i] = dot_i8(w_data[row_indices[i]], x_q) * (w_scales[row] * x_scale) + bias[row]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_i8_subset(
    w_data: &[i8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    x_q: &[i8],
    x_scale: f32,
    cols: usize,
    row_indices: &[u16],
    out: &mut [f32],
) {
    let n = row_indices.len().min(out.len());
    let x_slice = &x_q[..cols];
    let mut i = 0usize;
    while i + 4 <= n {
        let t0 = usize::from(row_indices[i]);
        let t1 = usize::from(row_indices[i + 1]);
        let t2 = usize::from(row_indices[i + 2]);
        let t3 = usize::from(row_indices[i + 3]);
        let dots = dot4_i8(
            &w_data[t0 * cols..(t0 + 1) * cols],
            &w_data[t1 * cols..(t1 + 1) * cols],
            &w_data[t2 * cols..(t2 + 1) * cols],
            &w_data[t3 * cols..(t3 + 1) * cols],
            x_slice,
        );
        let b0 = bias.map_or(0.0, |b| b[t0]);
        let b1 = bias.map_or(0.0, |b| b[t1]);
        let b2 = bias.map_or(0.0, |b| b[t2]);
        let b3 = bias.map_or(0.0, |b| b[t3]);
        out[i] = (dots[0] as f32) * (w_scales[t0] * x_scale) + b0;
        out[i + 1] = (dots[1] as f32) * (w_scales[t1] * x_scale) + b1;
        out[i + 2] = (dots[2] as f32) * (w_scales[t2] * x_scale) + b2;
        out[i + 3] = (dots[3] as f32) * (w_scales[t3] * x_scale) + b3;
        i += 4;
    }
    while i < n {
        let tid = usize::from(row_indices[i]);
        let row = &w_data[tid * cols..(tid + 1) * cols];
        let b = bias.map_or(0.0, |bs| bs[tid]);
        out[i] = (dot_i8(row, x_slice) as f32) * (w_scales[tid] * x_scale) + b;
        i += 1;
    }
}

/// Paired 2-query indexed row-subset INT8 × INT8 projection sharing one `row_indices` stream:
/// reads each selected weight row once for both `(x_q0, x_scale0)` and `(x_q1, x_scale1)`,
/// halving weight bandwidth for `beam = 2` decoding.
#[allow(clippy::too_many_arguments)]
pub fn linear_q8_i8_subset_pair(
    w_data: &[i8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    x_q0: &[i8],
    x_scale0: f32,
    x_q1: &[i8],
    x_scale1: f32,
    cols: usize,
    row_indices: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let n = row_indices.len().min(out0.len()).min(out1.len());
    let u0 = &x_q0[..cols];
    let u1 = &x_q1[..cols];
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut i = 0usize;
        while i + 2 <= n {
            let t0 = usize::from(row_indices[i]);
            let t1 = usize::from(row_indices[i + 1]);
            let (d0, d1) = dot2x2_i8_wasm(
                &w_data[t0 * cols..(t0 + 1) * cols],
                &w_data[t1 * cols..(t1 + 1) * cols],
                u0,
                u1,
            );
            let s0 = w_scales[t0];
            let s1 = w_scales[t1];
            let b0 = bias.map_or(0.0, |b| b[t0]);
            let b1 = bias.map_or(0.0, |b| b[t1]);
            out0[i] = (d0[0] as f32) * (s0 * x_scale0) + b0;
            out1[i] = (d0[1] as f32) * (s0 * x_scale1) + b0;
            out0[i + 1] = (d1[0] as f32) * (s1 * x_scale0) + b1;
            out1[i + 1] = (d1[1] as f32) * (s1 * x_scale1) + b1;
            i += 2;
        }
        if i < n {
            let tid = usize::from(row_indices[i]);
            let row = &w_data[tid * cols..(tid + 1) * cols];
            let s = w_scales[tid];
            let b = bias.map_or(0.0, |bs| bs[tid]);
            out0[i] = (dot_i8(row, u0) as f32) * (s * x_scale0) + b;
            out1[i] = (dot_i8(row, u1) as f32) * (s * x_scale1) + b;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        linear_q8_i8_subset(
            w_data,
            w_scales,
            bias,
            u0,
            x_scale0,
            cols,
            &row_indices[..n],
            &mut out0[..n],
        );
        linear_q8_i8_subset(
            w_data,
            w_scales,
            bias,
            u1,
            x_scale1,
            cols,
            &row_indices[..n],
            &mut out1[..n],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_match_reference_for_i8_vec_batch_and_subset() {
        let rows = 7;
        let cols = 37;
        let seq = 5;
        let w_i8: Vec<i8> = (0..rows * cols)
            .map(|i| ((i as i32 * 13) % 251 - 125) as i8)
            .collect();
        let w_scales: Vec<f32> = (0..rows).map(|r| 0.01 * (r as f32 + 1.0)).collect();
        let bias: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.25 - 0.5).collect();

        let x_f32: Vec<f32> = (0..seq * cols)
            .map(|i| ((i as f32) * 0.19).sin() * 2.0)
            .collect();
        let mut x_q = vec![0i8; seq * cols];
        let mut x_scales = vec![0.0f32; seq];
        for t in 0..seq {
            x_scales[t] = quantize_vec_i8(
                &x_f32[t * cols..(t + 1) * cols],
                &mut x_q[t * cols..(t + 1) * cols],
            );
        }

        // Single vector with bias
        let mut vec_out = vec![0.0f32; rows];
        linear_q8_i8_vec_prequant(
            &w_i8,
            &w_scales,
            &x_q[..cols],
            x_scales[0],
            Some(&bias),
            rows,
            cols,
            &mut vec_out,
        );
        for r in 0..rows {
            let mut acc = 0i32;
            for k in 0..cols {
                acc += i32::from(w_i8[r * cols + k]) * i32::from(x_q[k]);
            }
            let expected = (acc as f32) * (w_scales[r] * x_scales[0]) + bias[r];
            assert!((vec_out[r] - expected).abs() < 1e-5);
        }

        // Batched GEMM
        let mut batch_out = vec![0.0f32; seq * rows];
        linear_q8_i8_batch_prequant(
            &w_i8,
            &w_scales,
            &x_q,
            &x_scales,
            seq,
            rows,
            cols,
            &mut batch_out,
        );
        for t in 0..seq {
            for r in 0..rows {
                let mut acc = 0i32;
                for k in 0..cols {
                    acc += i32::from(w_i8[r * cols + k]) * i32::from(x_q[t * cols + k]);
                }
                let expected = (acc as f32) * (w_scales[r] * x_scales[t]);
                assert!((batch_out[t * rows + r] - expected).abs() < 1e-5);
            }
        }

        // Subset & paired subset
        let indices = [6u16, 1, 4, 0, 5];
        let mut s0 = vec![0.0f32; indices.len()];
        let mut s1 = vec![0.0f32; indices.len()];
        let mut p0 = vec![0.0f32; indices.len()];
        let mut p1 = vec![0.0f32; indices.len()];
        linear_q8_i8_subset(
            &w_i8,
            &w_scales,
            Some(&bias),
            &x_q[..cols],
            x_scales[0],
            cols,
            &indices,
            &mut s0,
        );
        linear_q8_i8_subset(
            &w_i8,
            &w_scales,
            Some(&bias),
            &x_q[cols..2 * cols],
            x_scales[1],
            cols,
            &indices,
            &mut s1,
        );
        linear_q8_i8_subset_pair(
            &w_i8,
            &w_scales,
            Some(&bias),
            &x_q[..cols],
            x_scales[0],
            &x_q[cols..2 * cols],
            x_scales[1],
            cols,
            &indices,
            &mut p0,
            &mut p1,
        );
        for (i, &row) in indices.iter().enumerate() {
            let r = usize::from(row);
            assert!((s0[i] - vec_out[r]).abs() < 1e-5);
            assert!((p0[i] - s0[i]).abs() < 1e-5);
            assert!((p1[i] - s1[i]).abs() < 1e-5);
        }
    }
}
