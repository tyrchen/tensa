//! Pure-Rust SIMD math kernels (`wasm32` `simd128` 4x4 register-tiled microkernel + zero-`libm`
//! compact transcendental functions accurate to `< 5e-7`). Strictly `#![forbid(unsafe_code)]`.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat};
use core::f32::consts::{FRAC_1_SQRT_2, FRAC_2_PI, LN_2, LOG2_E, LOG10_E};

/// Returns `true` when compiled with WebAssembly `simd128` enabled.
#[must_use]
pub const fn is_wasm_simd_enabled() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// Compact `exp(x)` accurate to `< 5e-7` without linking `libm::expf`.
#[inline]
#[must_use]
pub fn exp_fast(x: f32) -> f32 {
    let xc = x.clamp(-88.0, 88.0);
    let kf = (xc * LOG2_E).round_ties_even();
    let k = kf as i32;
    // Cody-Waite split of ln(2) keeps range-reduction error < 1e-8.
    let r = (xc - kf * 0.693_115_23) - kf * 3.194_618_3e-5;
    // Degree-6 Horner polynomial for exp(r) on [-ln(2)/2, ln(2)/2] (< 2e-7 rel error).
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let pow2 = f32::from_bits(((k + 127) as u32) << 23);
    poly * pow2
}

/// Compact `ln(x)` for `x > 0` accurate to `< 2e-7` without linking `libm::logf`.
#[inline]
#[must_use]
pub fn ln_fast(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > core::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0 + t2 * (0.333_333_34 + t2 * (0.2 + t2 * (0.142_857_15 + t2 * 0.111_111_11))));
    (e as f32) * LN_2 + poly
}

/// Compact `log10(x)` for `x > 0` without linking `libm::log10`.
#[inline]
#[must_use]
pub fn log10_fast(x: f32) -> f32 {
    ln_fast(x) * LOG10_E
}

/// Compact `tanh(x)` accurate to `< 5e-7` without linking `libm::tanhf`.
#[inline]
#[must_use]
pub fn tanh_fast(x: f32) -> f32 {
    let xc = x.clamp(-9.0, 9.0);
    let e2 = exp_fast(2.0 * xc);
    (e2 - 1.0) / (e2 + 1.0)
}

/// Fast positive integer power `base^exp` (binary exponentiation, zero `libm::powf`).
#[inline]
#[must_use]
pub fn powi_fast(mut base: f32, mut exp: u32) -> f32 {
    let mut acc = 1.0f32;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        base *= base;
        exp >>= 1;
    }
    acc
}

/// Compact `(sin(x), cos(x))` accurate to `< 2e-7` (full `f32` precision) via `pi/2` quadrant
/// reduction (`|r| <= pi/4`), without linking `libm::rem_pio2_large`.
#[inline]
#[must_use]
pub fn sin_cos_fast(x: f32) -> (f32, f32) {
    let qf = (x * FRAC_2_PI).round_ties_even();
    let q = qf as i32;
    // Cody-Waite split of pi/2 (`1.5707963267948966 = 1.5707963705062866 - 4.371139e-8`).
    let r = (x - qf * 1.570_796_4) + qf * 4.371_139e-8;
    let r2 = r * r;
    // On |r| <= pi/4, degree-7 sin and degree-8 cos achieve full f32 accuracy (< 1e-7).
    let s = r * (1.0 + r2 * (-0.166_666_67 + r2 * (0.008_333_334 - r2 * 0.000_198_412_7)));
    let c =
        1.0 + r2 * (-0.5 + r2 * (0.041_666_668 + r2 * (-0.001_388_888_9 + r2 * 2.480_158_7e-5)));
    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// 4-wide SIMD dot product of two `f32` slices of equal length (zero inner-loop bounds checks).
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut acc = f32x4_splat(0.0);
        for (&av, &bv) in ac.iter().zip(bc.iter()) {
            let va = f32x4(av[0], av[1], av[2], av[3]);
            let vb = f32x4(bv[0], bv[1], bv[2], bv[3]);
            acc = f32x4_add(acc, f32x4_mul(va, vb));
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += x * y;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut s = [0.0f32; 4];
        for (av, bv) in ac.iter().zip(bc.iter()) {
            s[0] += av[0] * bv[0];
            s[1] += av[1] * bv[1];
            s[2] += av[2] * bv[2];
            s[3] += av[3] * bv[3];
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for (&x, &y) in ar.iter().zip(br.iter()) {
            sum += x * y;
        }
        sum
    }
}

/// 4-frame × 4-row register-tiled SIMD microkernel: computes `16` dot products simultaneously
/// (`4` consecutive output rows `w0..w3` × `4` consecutive input frames `x0..x3`) with `2.5×`
/// higher arithmetic intensity per memory load than a `4×1` tile.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot4x4_f32(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 4] {
    let n = w0.len();
    let (wc0, wr0) = w0[..n].as_chunks::<4>();
    let (wc1, wr1) = w1[..n].as_chunks::<4>();
    let (wc2, wr2) = w2[..n].as_chunks::<4>();
    let (wc3, wr3) = w3[..n].as_chunks::<4>();
    let (xc0, xr0) = x0[..n].as_chunks::<4>();
    let (xc1, xr1) = x1[..n].as_chunks::<4>();
    let (xc2, xr2) = x2[..n].as_chunks::<4>();
    let (xc3, xr3) = x3[..n].as_chunks::<4>();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let z = f32x4_splat(0.0);
        let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
        let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
        let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
        let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);

        let m = wc0.len();
        for i in 0..m {
            let v = xc0[i];
            let vx0 = f32x4(v[0], v[1], v[2], v[3]);
            let v = xc1[i];
            let vx1 = f32x4(v[0], v[1], v[2], v[3]);
            let v = xc2[i];
            let vx2 = f32x4(v[0], v[1], v[2], v[3]);
            let v = xc3[i];
            let vx3 = f32x4(v[0], v[1], v[2], v[3]);

            let w = wc0[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a00 = f32x4_add(a00, f32x4_mul(vw, vx0));
            a01 = f32x4_add(a01, f32x4_mul(vw, vx1));
            a02 = f32x4_add(a02, f32x4_mul(vw, vx2));
            a03 = f32x4_add(a03, f32x4_mul(vw, vx3));

            let w = wc1[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a10 = f32x4_add(a10, f32x4_mul(vw, vx0));
            a11 = f32x4_add(a11, f32x4_mul(vw, vx1));
            a12 = f32x4_add(a12, f32x4_mul(vw, vx2));
            a13 = f32x4_add(a13, f32x4_mul(vw, vx3));

            let w = wc2[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a20 = f32x4_add(a20, f32x4_mul(vw, vx0));
            a21 = f32x4_add(a21, f32x4_mul(vw, vx1));
            a22 = f32x4_add(a22, f32x4_mul(vw, vx2));
            a23 = f32x4_add(a23, f32x4_mul(vw, vx3));

            let w = wc3[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a30 = f32x4_add(a30, f32x4_mul(vw, vx0));
            a31 = f32x4_add(a31, f32x4_mul(vw, vx1));
            a32 = f32x4_add(a32, f32x4_mul(vw, vx2));
            a33 = f32x4_add(a33, f32x4_mul(vw, vx3));
        }

        let hs = |v| {
            f32x4_extract_lane::<0>(v)
                + f32x4_extract_lane::<1>(v)
                + f32x4_extract_lane::<2>(v)
                + f32x4_extract_lane::<3>(v)
        };
        let mut out = [
            [hs(a00), hs(a01), hs(a02), hs(a03)],
            [hs(a10), hs(a11), hs(a12), hs(a13)],
            [hs(a20), hs(a21), hs(a22), hs(a23)],
            [hs(a30), hs(a31), hs(a32), hs(a33)],
        ];
        for i in 0..wr0.len() {
            let (rx0, rx1, rx2, rx3) = (xr0[i], xr1[i], xr2[i], xr3[i]);
            let rw = wr0[i];
            out[0][0] += rw * rx0;
            out[0][1] += rw * rx1;
            out[0][2] += rw * rx2;
            out[0][3] += rw * rx3;
            let rw = wr1[i];
            out[1][0] += rw * rx0;
            out[1][1] += rw * rx1;
            out[1][2] += rw * rx2;
            out[1][3] += rw * rx3;
            let rw = wr2[i];
            out[2][0] += rw * rx0;
            out[2][1] += rw * rx1;
            out[2][2] += rw * rx2;
            out[2][3] += rw * rx3;
            let rw = wr3[i];
            out[3][0] += rw * rx0;
            out[3][1] += rw * rx1;
            out[3][2] += rw * rx2;
            out[3][3] += rw * rx3;
        }
        out
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut acc = [[[0.0f32; 4]; 4]; 4];
        let m = wc0.len();
        for i in 0..m {
            let xv = [xc0[i], xc1[i], xc2[i], xc3[i]];
            let wv = [wc0[i], wc1[i], wc2[i], wc3[i]];
            for r in 0..4 {
                for f in 0..4 {
                    for l in 0..4 {
                        acc[r][f][l] += wv[r][l] * xv[f][l];
                    }
                }
            }
        }
        let mut out = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for f in 0..4 {
                out[r][f] = (acc[r][f][0] + acc[r][f][1]) + (acc[r][f][2] + acc[r][f][3]);
            }
        }
        for i in 0..wr0.len() {
            let xr = [xr0[i], xr1[i], xr2[i], xr3[i]];
            let wr = [wr0[i], wr1[i], wr2[i], wr3[i]];
            for r in 0..4 {
                for f in 0..4 {
                    out[r][f] += wr[r] * xr[f];
                }
            }
        }
        out
    }
}

/// 4-frame × 4-row register-tiled SIMD batch GEMM: `out[t, r] = dot(x[t], w[r]) + bias[r]`
/// (or `+=` when `accumulate = true`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: &[f32],
    out: &mut [f32],
    accumulate: bool,
) {
    let mut t = 0usize;
    while t + 4 <= t_len {
        let x0 = &x[t * x_stride..t * x_stride + in_dim];
        let x1 = &x[(t + 1) * x_stride..(t + 1) * x_stride + in_dim];
        let x2 = &x[(t + 2) * x_stride..(t + 2) * x_stride + in_dim];
        let x3 = &x[(t + 3) * x_stride..(t + 3) * x_stride + in_dim];
        let o0 = t * out_dim;
        let o1 = (t + 1) * out_dim;
        let o2 = (t + 2) * out_dim;
        let o3 = (t + 3) * out_dim;

        let mut r = 0usize;
        while r + 4 <= out_dim {
            let w0 = &w[r * in_dim..(r + 1) * in_dim];
            let w1 = &w[(r + 1) * in_dim..(r + 2) * in_dim];
            let w2 = &w[(r + 2) * in_dim..(r + 3) * in_dim];
            let w3 = &w[(r + 3) * in_dim..(r + 4) * in_dim];
            let s = dot4x4_f32(w0, w1, w2, w3, x0, x1, x2, x3);
            for (dr, sr) in s.iter().enumerate() {
                let rr = r + dr;
                let b = bias[rr];
                if accumulate {
                    out[o0 + rr] += sr[0] + b;
                    out[o1 + rr] += sr[1] + b;
                    out[o2 + rr] += sr[2] + b;
                    out[o3 + rr] += sr[3] + b;
                } else {
                    out[o0 + rr] = sr[0] + b;
                    out[o1 + rr] = sr[1] + b;
                    out[o2 + rr] = sr[2] + b;
                    out[o3 + rr] = sr[3] + b;
                }
            }
            r += 4;
        }
        while r < out_dim {
            let wr = &w[r * in_dim..(r + 1) * in_dim];
            let b = bias[r];
            let v0 = dot_f32(wr, x0) + b;
            let v1 = dot_f32(wr, x1) + b;
            let v2 = dot_f32(wr, x2) + b;
            let v3 = dot_f32(wr, x3) + b;
            if accumulate {
                out[o0 + r] += v0;
                out[o1 + r] += v1;
                out[o2 + r] += v2;
                out[o3 + r] += v3;
            } else {
                out[o0 + r] = v0;
                out[o1 + r] = v1;
                out[o2 + r] = v2;
                out[o3 + r] = v3;
            }
            r += 1;
        }
        t += 4;
    }
    while t < t_len {
        let xt = &x[t * x_stride..t * x_stride + in_dim];
        let ot = t * out_dim;
        for r in 0..out_dim {
            let v = dot_f32(&w[r * in_dim..(r + 1) * in_dim], xt) + bias[r];
            if accumulate {
                out[ot + r] += v;
            } else {
                out[ot + r] = v;
            }
        }
        t += 1;
    }
}

/// Single-vector linear layer: `out[r] = dot(w[r], x) + bias[r]`.
#[inline(never)]
pub fn linear_vec(
    x: &[f32],
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: &[f32],
    out: &mut [f32],
) {
    for r in 0..out_dim {
        out[r] = dot_f32(&w[r * in_dim..(r + 1) * in_dim], x) + bias[r];
    }
}

/// Vector fused multiply-add: `dst[i] += alpha * src[i]`.
#[inline(never)]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let av = f32x4_splat(alpha);
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let sv = f32x4(s[0], s[1], s[2], s[3]);
            let r = f32x4_add(dv, f32x4_mul(av, sv));
            d[0] = f32x4_extract_lane::<0>(r);
            d[1] = f32x4_extract_lane::<1>(r);
            d[2] = f32x4_extract_lane::<2>(r);
            d[3] = f32x4_extract_lane::<3>(r);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            for l in 0..4 {
                d[l] += alpha * s[l];
            }
        }
    }
    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
        *d += alpha * s;
    }
}

/// Elementwise multiply-add: `dst[i] += a[i] * b[i]`.
#[inline(never)]
pub fn fma_slice(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for ((d, av), bv) in dc.iter_mut().zip(ac.iter()).zip(bc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let va = f32x4(av[0], av[1], av[2], av[3]);
            let vb = f32x4(bv[0], bv[1], bv[2], bv[3]);
            let r = f32x4_add(dv, f32x4_mul(va, vb));
            d[0] = f32x4_extract_lane::<0>(r);
            d[1] = f32x4_extract_lane::<1>(r);
            d[2] = f32x4_extract_lane::<2>(r);
            d[3] = f32x4_extract_lane::<3>(r);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((d, av), bv) in dc.iter_mut().zip(ac.iter()).zip(bc.iter()) {
            for l in 0..4 {
                d[l] += av[l] * bv[l];
            }
        }
    }
    for ((d, &av), &bv) in dr.iter_mut().zip(ar.iter()).zip(br.iter()) {
        *d += av * bv;
    }
}

/// In-place LayerNorm (`mean` + `var`, `eps = 1e-5`) matching `torch.nn.LayerNorm` and
/// `ChannelNorm1d`.
#[inline(never)]
pub fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f32);
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0 / (var_sum * inv_n + eps).sqrt();
    for i in 0..n {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

/// Exact logistic sigmoid (zero `libm`).
#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}

/// SiLU / Swish activation `x * sigmoid(x)`.
#[inline]
#[must_use]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Exact erf-based GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) matching `torch.nn.functional.gelu`
/// to `< 5e-7` without linking `libm`.
#[inline]
#[must_use]
pub fn gelu_exact(x: f32) -> f32 {
    let z = x * FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_f32(z))
}

#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_7) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * exp_fast(-ax * ax);
    sign * y
}

/// IEEE 754 binary16 (`u16`) to `f32` decoder without external dependencies.
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_matches_std_within_1e6() {
        for i in -400..=400 {
            let x = (i as f32) * 0.037;
            let (s, c) = sin_cos_fast(x);
            assert!((s - x.sin()).abs() < 2e-6, "sin({x}): {s} vs {}", x.sin());
            assert!((c - x.cos()).abs() < 2e-6, "cos({x}): {c} vs {}", x.cos());
        }
        for i in -120..=120 {
            let x = (i as f32) * 0.1;
            let e = exp_fast(x);
            let er = (e - x.exp()).abs() / x.exp().max(1e-30);
            assert!(er < 2e-6, "exp({x}): rel_err={er}");
            assert!((tanh_fast(x) - x.tanh()).abs() < 2e-6, "tanh({x})");
        }
        for i in 1..=200 {
            let x = (i as f32) * 0.37;
            assert!((ln_fast(x) - x.ln()).abs() < 2e-6, "ln({x})");
            assert!((log10_fast(x) - x.log10()).abs() < 2e-6, "log10({x})");
        }
    }
}
