//! Portable `#![forbid(unsafe_code)]` elementwise activation, softmax, clamp, and L2-normalization
//! microkernels re-exported under [`crate::simd`] (`clade:DES-605`).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_lt, f32x4_max, f32x4_min,
    f32x4_mul, f32x4_nearest, f32x4_neg, f32x4_splat, f32x4_sub, v128, v128_bitselect,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::{exp_fast_x4, fma_x4, softplus_x4, store_v4};
use crate::{
    math::{
        exp_fast, gelu_exact, gelu_tanh, ln_fast, sigmoid, silu, swash, swoosh_l, swoosh_r,
        tanh_fast,
    },
    simd::scale_slice_f32,
};

/// 4-wide SIMD `silu(x) = x / (1 + exp(-x))`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
pub fn silu_x4(x: v128) -> v128 {
    let one = f32x4_splat(1.0);
    f32x4_div(x, f32x4_add(one, exp_fast_x4(f32x4_neg(x))))
}

/// 4-wide SIMD `tanh(x)` accurate to `< 5e-7`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
pub fn tanh_fast_x4(x: v128) -> v128 {
    let xc = f32x4_min(f32x4_max(x, f32x4_splat(-9.0)), f32x4_splat(9.0));
    let e2 = exp_fast_x4(f32x4_add(xc, xc));
    let one = f32x4_splat(1.0);
    f32x4_div(f32x4_sub(e2, one), f32x4_add(e2, one))
}

/// 4-wide SIMD exact erf-based `gelu_exact(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`
/// (Abramowitz & Stegun 7.1.26, max error `< 1.5e-7`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
pub fn gelu_exact_x4(x: v128) -> v128 {
    let one = f32x4_splat(1.0);
    let zero = f32x4_splat(0.0);
    let z = f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_1_SQRT_2));
    let az = f32x4_abs(z);
    let t = f32x4_div(one, fma_x4(az, f32x4_splat(0.327_591_1), one));
    let mut poly = fma_x4(t, f32x4_splat(1.061_405_4), f32x4_splat(-1.453_152));
    poly = fma_x4(t, poly, f32x4_splat(1.421_413_7));
    poly = fma_x4(t, poly, f32x4_splat(-0.284_496_74));
    poly = fma_x4(t, poly, f32x4_splat(0.254_829_6));
    let y = f32x4_sub(
        one,
        f32x4_mul(
            f32x4_mul(poly, t),
            exp_fast_x4(f32x4_neg(f32x4_mul(az, az))),
        ),
    );
    let neg_mask = f32x4_lt(z, zero);
    let erf_v = v128_bitselect(f32x4_neg(y), y, neg_mask);
    f32x4_mul(f32x4_mul(f32x4_splat(0.5), x), f32x4_add(one, erf_v))
}

/// Numerically stable `log(sum_i exp(x[i]))` given a precomputed `max_val = max(x)`.
#[inline]
#[must_use]
pub fn log_sum_exp(x: &[f32], max_val: f32) -> f32 {
    if x.is_empty() {
        return f32::NEG_INFINITY;
    }
    let mut sum = 0.0f32;
    for &v in x {
        sum += exp_fast(v - max_val);
    }
    max_val + ln_fast(sum.max(1e-30))
}

/// Applies numerically stable softmax in place to a slice (4-wide SIMD128 `exp` on `wasm32`).
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > m {
            m = v;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let sum = {
        let vm = f32x4_splat(m);
        let mut vacc = f32x4_splat(0.0);
        let (chunks, rem) = x.as_chunks_mut::<4>();
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let ve = exp_fast_x4(f32x4_sub(vx, vm));
            store_v4(c, ve);
            vacc = f32x4_add(vacc, ve);
        }
        let mut s = f32x4_extract_lane::<0>(vacc)
            + f32x4_extract_lane::<1>(vacc)
            + f32x4_extract_lane::<2>(vacc)
            + f32x4_extract_lane::<3>(vacc);
        for v in rem {
            let e = exp_fast(*v - m);
            *v = e;
            s += e;
        }
        s
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let sum = {
        let mut s = 0.0f32;
        for v in x.iter_mut() {
            let e = exp_fast(*v - m);
            *v = e;
            s += e;
        }
        s
    };
    if sum > 0.0 {
        scale_slice_f32(x, 1.0 / sum);
    }
}

/// Applies `relu(x) = max(x, 0)` in place (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn relu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let zero = f32x4_splat(0.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, f32x4_max(vx, zero));
        }
        for v in rem {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
}

/// Applies `relu6(x) = clamp(x, 0, 6)` in place (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn relu6_inplace(x: &mut [f32]) {
    clamp_inplace(x, 0.0, 6.0);
}

/// Clamps every element in `x` to `[min_val, max_val]` in place (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn clamp_inplace(x: &mut [f32], min_val: f32, max_val: f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let vmin = f32x4_splat(min_val);
        let vmax = f32x4_splat(max_val);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, f32x4_min(f32x4_max(vx, vmin), vmax));
        }
        for v in rem {
            *v = v.clamp(min_val, max_val);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = v.clamp(min_val, max_val);
        }
    }
}

/// L2-normalizes a vector in place (`x[i] /= max(||x||_2, eps)`) using `f64` norm accumulation
/// for high precision. Zeroes `x` when `||x||_2 <= eps`.
#[inline]
pub fn l2_normalize_inplace(x: &mut [f32], eps: f32) {
    let mut norm_sq = 0.0_f64;
    for &v in x.iter() {
        let f = f64::from(v);
        norm_sq += f * f;
    }
    let eps_f64 = f64::from(eps);
    if norm_sq > eps_f64 * eps_f64 {
        let inv = (1.0_f64 / norm_sq.sqrt()) as f32;
        scale_slice_f32(x, inv);
    } else {
        x.fill(0.0);
    }
}

/// Applies `silu` in place to a slice.
#[inline]
pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let one = f32x4_splat(1.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let denom = f32x4_add(one, exp_fast_x4(f32x4_neg(vx)));
            store_v4(c, f32x4_div(vx, denom));
        }
        for v in rem {
            *v = silu(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = silu(*v);
        }
    }
}

/// Applies `sigmoid` in place to a slice.
#[inline]
pub fn sigmoid_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let one = f32x4_splat(1.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let denom = f32x4_add(one, exp_fast_x4(f32x4_neg(vx)));
            store_v4(c, f32x4_div(one, denom));
        }
        for v in rem {
            *v = sigmoid(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = sigmoid(*v);
        }
    }
}

/// Applies exact erf-based `gelu_exact` in place to a slice (4-wide SIMD128 on `wasm32`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn gelu_exact_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, gelu_exact_x4(vx));
        }
        for v in rem {
            *v = gelu_exact(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = gelu_exact(*v);
        }
    }
}

/// Applies `tanh(x)` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn tanh_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, tanh_fast_x4(vx));
        }
        for v in rem {
            *v = tanh_fast(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = tanh_fast(*v);
        }
    }
}

/// Applies Parametric ReLU (`x >= 0 ? x : slope * x`) in place across `x`.
#[inline]
pub fn prelu_inplace(x: &mut [f32], slope: f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let zero = f32x4_splat(0.0);
        let vslope = f32x4_splat(slope);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let mask = f32x4_lt(vx, zero);
            store_v4(c, v128_bitselect(f32x4_mul(vx, vslope), vx, mask));
        }
        for v in rem {
            if *v < 0.0 {
                *v *= slope;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            if *v < 0.0 {
                *v *= slope;
            }
        }
    }
}

/// Applies per-channel LayerScale (`x[r, c] *= gamma[c]`) in place over `[rows, cols]`.
#[inline]
pub fn layer_scale_inplace(x: &mut [f32], gamma: &[f32], rows: usize) {
    let cols = gamma.len();
    if cols == 0 || rows == 0 {
        return;
    }
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let (rc, rr) = row.as_chunks_mut::<4>();
            let (gc, gr) = gamma.as_chunks::<4>();
            for (d, g) in rc.iter_mut().zip(gc.iter()) {
                let vd = f32x4(d[0], d[1], d[2], d[3]);
                let vg = f32x4(g[0], g[1], g[2], g[3]);
                store_v4(d, f32x4_mul(vd, vg));
            }
            for (d, &g) in rr.iter_mut().zip(gr.iter()) {
                *d *= g;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for (d, &g) in row.iter_mut().zip(gamma.iter()) {
                *d *= g;
            }
        }
    }
}

/// Fused LayerScale + residual add: `dst[r, c] += src[r, c] * gamma[c]` over `[rows, cols]`.
/// Eliminates a full memory pass per ViT / ConvNeXt residual block.
#[inline]
pub fn layer_scale_add_residual_f32(dst: &mut [f32], src: &[f32], gamma: &[f32], rows: usize) {
    let cols = gamma.len();
    if cols == 0 || rows == 0 {
        return;
    }
    for r in 0..rows {
        let d_row = &mut dst[r * cols..(r + 1) * cols];
        let s_row = &src[r * cols..(r + 1) * cols];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let (dc, dr) = d_row.as_chunks_mut::<4>();
            let (sc, sr) = s_row.as_chunks::<4>();
            let (gc, gr) = gamma.as_chunks::<4>();
            for ((d, s), g) in dc.iter_mut().zip(sc.iter()).zip(gc.iter()) {
                let vd = f32x4(d[0], d[1], d[2], d[3]);
                let vs = f32x4(s[0], s[1], s[2], s[3]);
                let vg = f32x4(g[0], g[1], g[2], g[3]);
                store_v4(d, fma_x4(vs, vg, vd));
            }
            for ((d, &s), &g) in dr.iter_mut().zip(sr.iter()).zip(gr.iter()) {
                *d = s.mul_add(g, *d);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for ((d, &s), &g) in d_row.iter_mut().zip(s_row.iter()).zip(gamma.iter()) {
                *d = s.mul_add(g, *d);
            }
        }
    }
}

/// Channel shuffle over a CHW tensor `[channels, spatial]` with `groups` groups
/// (e.g. ShuffleNetV2 / GTCRN `groups = 2`).
#[inline]
pub fn channel_shuffle_2d_f32(
    src: &[f32],
    channels: usize,
    spatial: usize,
    groups: usize,
    dst: &mut [f32],
) {
    if groups <= 1 || channels == 0 || spatial == 0 || !channels.is_multiple_of(groups) {
        let n = (channels * spatial).min(src.len()).min(dst.len());
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    let ch_per_group = channels / groups;
    for g in 0..groups {
        for c in 0..ch_per_group {
            let src_c = g * ch_per_group + c;
            let dst_c = c * groups + g;
            dst[dst_c * spatial..(dst_c + 1) * spatial]
                .copy_from_slice(&src[src_c * spatial..(src_c + 1) * spatial]);
        }
    }
}

/// 4-wide branchless SIMD `sin(x)^2` accurate to `< 2e-6` without quadrant branching.
///
/// Reduces `x = q * pi + r` with `|r| <= pi / 2` using Cody-Waite split `PI_HI = 3217/1024`
/// (exact 12-bit binary fraction) + `PI_LO`. Since `sin(q*pi + r) = (-1)^q * sin(r)`, squaring
/// cancels the sign completely.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
fn sin_sq_x4(x: v128) -> v128 {
    let q = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::FRAC_1_PI)));
    // PI = 3.1416015625 - 8.9089102e-6 (3217/1024 is exact for |q| <= 4096)
    let r = fma_x4(
        q,
        f32x4_splat(8.908_91e-6),
        fma_x4(q, f32x4_splat(-3.141_601_6), x),
    );
    let r2 = f32x4_mul(r, r);
    let mut p = fma_x4(
        r2,
        f32x4_splat(-2.505_210_8e-8),
        f32x4_splat(2.755_731_9e-6),
    );
    p = fma_x4(r2, p, f32x4_splat(-1.984_127e-4));
    p = fma_x4(r2, p, f32x4_splat(8.333_334e-3));
    p = fma_x4(r2, p, f32x4_splat(-0.166_666_67));
    p = fma_x4(r2, p, f32x4_splat(1.0));
    let s = f32x4_mul(r, p);
    f32x4_mul(s, s)
}

/// Applies tanh-approximated `gelu_tanh` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn gelu_tanh_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let half = f32x4_splat(0.5);
        let one = f32x4_splat(1.0);
        let c_sqrt = f32x4_splat(0.797_884_6);
        let c_cube = f32x4_splat(0.044_715);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let x3 = f32x4_mul(f32x4_mul(vx, vx), vx);
            let inner = f32x4_mul(c_sqrt, fma_x4(c_cube, x3, vx));
            let y = f32x4_mul(f32x4_mul(half, vx), f32x4_add(one, tanh_fast_x4(inner)));
            store_v4(c, y);
        }
        for v in rem {
            *v = gelu_tanh(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = gelu_tanh(*v);
        }
    }
}

/// Applies `swash` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn swash_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let v4 = f32x4_splat(4.0);
        let v1 = f32x4_splat(1.0);
        let vq = f32x4_splat(0.25);
        let v08 = f32x4_splat(0.08);
        let vc = f32x4_splat(0.078_315_42);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let sp = softplus_x4(f32x4_sub(f32x4_mul(v4, vx), v1));
            let r = f32x4_sub(f32x4_sub(f32x4_mul(vq, sp), f32x4_mul(v08, vx)), vc);
            store_v4(c, r);
        }
        for v in rem {
            *v = swash(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = swash(*v);
        }
    }
}

/// Applies `swoosh_r` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn swoosh_r_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let v1 = f32x4_splat(1.0);
        let v08 = f32x4_splat(0.08);
        let vc = f32x4_splat(0.313_261_7);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let sp = softplus_x4(f32x4_sub(vx, v1));
            let r = f32x4_sub(f32x4_sub(sp, f32x4_mul(v08, vx)), vc);
            store_v4(c, r);
        }
        for v in rem {
            *v = swoosh_r(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = swoosh_r(*v);
        }
    }
}

/// Applies `swoosh_l` in place to a slice (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn swoosh_l_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let v4 = f32x4_splat(4.0);
        let v08 = f32x4_splat(0.08);
        let vc = f32x4_splat(0.035);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let sp = softplus_x4(f32x4_sub(vx, v4));
            let r = f32x4_sub(f32x4_sub(sp, f32x4_mul(v08, vx)), vc);
            store_v4(c, r);
        }
        for v in rem {
            *v = swoosh_l(*v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = swoosh_l(*v);
        }
    }
}

/// Applies `hard_swish(x) = x * clamp(x + 3, 0, 6) / 6` in place (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn hard_swish_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let zero = f32x4_splat(0.0);
        let three = f32x4_splat(3.0);
        let six = f32x4_splat(6.0);
        let inv6 = f32x4_splat(1.0 / 6.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let hs = f32x4_mul(
                f32x4_mul(vx, f32x4_min(f32x4_max(f32x4_add(vx, three), zero), six)),
                inv6,
            );
            store_v4(c, hs);
        }
        for v in rem {
            *v = *v * (*v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = *v * (*v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0);
        }
    }
}

/// Applies `hard_sigmoid(x) = clamp(x + 3, 0, 6) / 6` in place (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn hard_sigmoid_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let zero = f32x4_splat(0.0);
        let three = f32x4_splat(3.0);
        let six = f32x4_splat(6.0);
        let inv6 = f32x4_splat(1.0 / 6.0);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let hs = f32x4_mul(f32x4_min(f32x4_max(f32x4_add(vx, three), zero), six), inv6);
            store_v4(c, hs);
        }
        for v in rem {
            *v = (*v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = (*v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0);
        }
    }
}

/// Applies OpenAI CLIP `quick_gelu(x) = x * sigmoid(1.702 * x)` in place (4-wide SIMD128).
#[inline]
pub fn quick_gelu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let one = f32x4_splat(1.0);
        let k = f32x4_splat(-1.702);
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            let denom = f32x4_add(one, exp_fast_x4(f32x4_mul(k, vx)));
            store_v4(c, f32x4_div(vx, denom));
        }
        for v in rem {
            *v *= sigmoid(1.702 * *v);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v *= sigmoid(1.702 * *v);
        }
    }
}

/// Applies `ReLU^2(x) = max(x, 0)^2` in place (used by RTMPose GAU / Primer).
#[inline]
pub fn squared_relu_inplace(x: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (chunks, rem) = x.as_chunks_mut::<4>();
        let zero = f32x4_splat(0.0);
        for c in chunks {
            let r = f32x4_max(f32x4(c[0], c[1], c[2], c[3]), zero);
            store_v4(c, f32x4_mul(r, r));
        }
        for v in rem {
            let r = v.max(0.0);
            *v = r * r;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            let r = v.max(0.0);
            *v = r * r;
        }
    }
}

/// Applies per-channel PReLU in place over a CHW/CL tensor `[channels, spatial]`:
/// `x[c, s] = x[c, s] >= 0 ? x[c, s] : slopes[c] * x[c, s]` (4-wide SIMD128, Real-ESRGAN / SPAN).
#[inline]
pub fn prelu_per_channel_2d_inplace(
    x: &mut [f32],
    slopes: &[f32],
    channels: usize,
    spatial: usize,
) {
    for (c, &slope) in slopes.iter().enumerate().take(channels) {
        prelu_inplace(&mut x[c * spatial..(c + 1) * spatial], slope);
    }
}

/// Applies periodic `Snake1d` activation in place over `[channels, len]`:
/// `x[c, t] += (1 / alpha[c]) * sin(alpha[c] * x[c, t])^2` (4-wide SIMD128 on `wasm32`,
/// SNAC / DAC / BigVGAN).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn snake_1d_inplace(x: &mut [f32], alpha: &[f32], channels: usize, len: usize) {
    for (c, &a) in alpha.iter().enumerate().take(channels) {
        let inv_a = if a.abs() > 1e-12 { 1.0 / a } else { 0.0 };
        let ch = &mut x[c * len..(c + 1) * len];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let va = f32x4_splat(a);
            let vinv_a = f32x4_splat(inv_a);
            let (chunks, rem) = ch.as_chunks_mut::<4>();
            for chunk in chunks {
                let vx = f32x4(chunk[0], chunk[1], chunk[2], chunk[3]);
                let s2 = sin_sq_x4(f32x4_mul(va, vx));
                store_v4(chunk, fma_x4(s2, vinv_a, vx));
            }
            for v in rem {
                let (s, _) = crate::math::sin_cos_fast(a * *v);
                *v = (s * s).mul_add(inv_a, *v);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for v in ch.iter_mut() {
                let (s, _) = crate::math::sin_cos_fast(a * *v);
                *v = (s * s).mul_add(inv_a, *v);
            }
        }
    }
}

/// Fused GeGLU activation: `out[i] = gelu_exact(gate[i]) * up[i]` (4-wide SIMD128, ModernBERT /
/// Ettin / Gemma / T5-Gated).
#[inline]
pub fn geglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (gc, gr) = gate[..n].as_chunks::<4>();
        let (uc, ur) = up[..n].as_chunks::<4>();
        let (oc, or) = out[..n].as_chunks_mut::<4>();
        for ((g, u), o) in gc.iter().zip(uc.iter()).zip(oc.iter_mut()) {
            let vg = gelu_exact_x4(f32x4(g[0], g[1], g[2], g[3]));
            let vu = f32x4(u[0], u[1], u[2], u[3]);
            store_v4(o, f32x4_mul(vg, vu));
        }
        for ((&g, &u), o) in gr.iter().zip(ur.iter()).zip(or.iter_mut()) {
            *o = gelu_exact(g) * u;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((&g, &u), o) in gate[..n]
            .iter()
            .zip(up[..n].iter())
            .zip(out[..n].iter_mut())
        {
            *o = gelu_exact(g) * u;
        }
    }
}

/// Fused SwiGLU activation: `out[i] = silu(gate[i]) * up[i]` (4-wide SIMD128, Llama / Qwen /
/// Mistral).
#[inline]
pub fn swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len().min(up.len()).min(out.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (gc, gr) = gate[..n].as_chunks::<4>();
        let (uc, ur) = up[..n].as_chunks::<4>();
        let (oc, or) = out[..n].as_chunks_mut::<4>();
        for ((g, u), o) in gc.iter().zip(uc.iter()).zip(oc.iter_mut()) {
            let vg = silu_x4(f32x4(g[0], g[1], g[2], g[3]));
            let vu = f32x4(u[0], u[1], u[2], u[3]);
            store_v4(o, f32x4_mul(vg, vu));
        }
        for ((&g, &u), o) in gr.iter().zip(ur.iter()).zip(or.iter_mut()) {
            *o = silu(g) * u;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((&g, &u), o) in gate[..n]
            .iter()
            .zip(up[..n].iter())
            .zip(out[..n].iter_mut())
        {
            *o = silu(g) * u;
        }
    }
}

/// In-place SwiGLU gated activation: `gate[i] = silu(gate[i]) * up[i]` (4-wide SIMD128 on
/// `wasm32`), avoiding a separate output buffer when `gate` is not needed afterwards.
#[inline]
pub fn swiglu_inplace_f32(gate: &mut [f32], up: &[f32]) {
    let n = gate.len().min(up.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (gc, gr) = gate[..n].as_chunks_mut::<4>();
        let (uc, ur) = up[..n].as_chunks::<4>();
        for (gv, uv) in gc.iter_mut().zip(uc.iter()) {
            let vg = f32x4(gv[0], gv[1], gv[2], gv[3]);
            let vu = f32x4(uv[0], uv[1], uv[2], uv[3]);
            store_v4(gv, f32x4_mul(silu_x4(vg), vu));
        }
        for (g, &u) in gr.iter_mut().zip(ur.iter()) {
            *g = silu(*g) * u;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (g, &u) in gate[..n].iter_mut().zip(up[..n].iter()) {
            *g = silu(*g) * u;
        }
    }
}

/// Temporal statistics pooling over `[channels, len]` -> `[2 * channels]` (`[mean_0..C,
/// std_0..C]`), used by speaker embedding models (`CAM++`, `WeSpeaker`, `ECAPA-TDNN`).
#[inline]
pub fn stats_pool_1d_f32(x: &[f32], channels: usize, len: usize, eps: f32, out: &mut [f32]) {
    if channels == 0 || len == 0 || out.len() < 2 * channels {
        return;
    }
    let inv_t = 1.0 / (len as f32);
    let inv_t_var = if len > 1 {
        1.0 / ((len - 1) as f32)
    } else {
        1.0
    };
    for c in 0..channels {
        let ch = &x[c * len..(c + 1) * len];
        let mut sum = 0.0f32;
        for &v in ch {
            sum += v;
        }
        let mean = sum * inv_t;
        let mut var_sum = 0.0f32;
        for &v in ch {
            let d = v - mean;
            var_sum += d * d;
        }
        out[c] = mean;
        out[channels + c] = (var_sum * inv_t_var + eps).sqrt();
    }
}

/// Greedy CTC decoding over `[t_len, vocab_size]` logits: collapses consecutive duplicate tokens
/// and removes `blank_id`, returning `(decoded_token_ids, average_peak_probability)`.
#[must_use]
pub fn ctc_greedy_decode_f32(
    logits: &[f32],
    t_len: usize,
    vocab_size: usize,
    blank_id: usize,
) -> (Vec<u32>, f32) {
    if t_len == 0 || vocab_size == 0 {
        return (Vec::new(), 0.0);
    }
    let mut ids = Vec::new();
    let mut prev = usize::MAX;
    let mut prob_sum = 0.0f32;
    let mut prob_cnt = 0usize;
    for t in 0..t_len {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_i != blank_id && best_i != prev {
            let mut denom = 0.0f32;
            for &v in row {
                denom += exp_fast(v - best_v);
            }
            prob_sum += 1.0 / denom.max(1.0);
            prob_cnt += 1;
            ids.push(best_i as u32);
        }
        prev = best_i;
    }
    let avg_conf = if prob_cnt > 0 {
        prob_sum / (prob_cnt as f32)
    } else {
        0.0
    };
    (ids, avg_conf)
}

/// Deterministic Top-K + Top-P (nucleus) token sampling from `logits` given a caller-supplied
/// uniform random scalar `u01 ∈ [0.0, 1.0)` (zero RNG dependency, reproducible on WASM & host).
///
/// When `temperature <= 0.0` or `top_k == 1`, returns the exact greedy `argmax`.
#[must_use]
pub fn sample_top_k_top_p(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    u01: f32,
) -> usize {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 1e-6 || top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }

    let inv_t = 1.0 / temperature;
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    let mut pairs: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = pairs[0].1;
    let mut probs: Vec<f32> = pairs
        .iter()
        .map(|&(_, v)| exp_fast((v - max_l) * inv_t))
        .collect();
    let sum: f32 = probs.iter().sum();
    let inv_sum = 1.0 / sum.max(1e-30);
    for p in &mut probs {
        *p *= inv_sum;
    }

    let p_thresh = top_p.clamp(1e-6, 1.0);
    let mut cum = 0.0f32;
    let mut cut = probs.len();
    for (i, &p) in probs.iter().enumerate() {
        cum += p;
        if cum >= p_thresh {
            cut = i + 1;
            break;
        }
    }
    let renorm: f32 = probs[..cut].iter().sum();
    let target = u01.clamp(0.0, 0.999_999) * renorm;
    let mut acc = 0.0f32;
    for i in 0..cut {
        acc += probs[i];
        if acc >= target {
            return pairs[i].0;
        }
    }
    pairs[cut - 1].0
}

/// 4-way fused weighted vector accumulation (cuts `dst` load/store traffic by 4× during
/// multi-head attention value accumulation):
/// `dst[i] += w0 * v0[i] + w1 * v1[i] + w2 * v2[i] + w3 * v3[i]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn axpy4_f32(
    dst: &mut [f32],
    v0: &[f32],
    w0: f32,
    v1: &[f32],
    w1: f32,
    v2: &[f32],
    w2: f32,
    v3: &[f32],
    w3: f32,
) {
    let n = dst
        .len()
        .min(v0.len())
        .min(v1.len())
        .min(v2.len())
        .min(v3.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (c0, r0) = v0[..n].as_chunks::<4>();
    let (c1, r1) = v1[..n].as_chunks::<4>();
    let (c2, r2) = v2[..n].as_chunks::<4>();
    let (c3, r3) = v3[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vw0 = f32x4_splat(w0);
        let vw1 = f32x4_splat(w1);
        let vw2 = f32x4_splat(w2);
        let vw3 = f32x4_splat(w3);
        for ((((dv, s0), s1), s2), s3) in dc
            .iter_mut()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            let mut acc = f32x4(dv[0], dv[1], dv[2], dv[3]);
            acc = fma_x4(f32x4(s0[0], s0[1], s0[2], s0[3]), vw0, acc);
            acc = fma_x4(f32x4(s1[0], s1[1], s1[2], s1[3]), vw1, acc);
            acc = fma_x4(f32x4(s2[0], s2[1], s2[2], s2[3]), vw2, acc);
            acc = fma_x4(f32x4(s3[0], s3[1], s3[2], s3[3]), vw3, acc);
            store_v4(dv, acc);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for ((((dv, s0), s1), s2), s3) in dc
            .iter_mut()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            for k in 0..4 {
                dv[k] += w0 * s0[k] + w1 * s1[k] + w2 * s2[k] + w3 * s3[k];
            }
        }
    }
    for ((((d, &s0), &s1), &s2), &s3) in dr
        .iter_mut()
        .zip(r0.iter())
        .zip(r1.iter())
        .zip(r2.iter())
        .zip(r3.iter())
    {
        *d += w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3;
    }
}

/// 4-row-tiled indexed row-subset FP32 linear projection (e.g. lexical shortlist / sparse output
/// head): `out[i] = dot_f32(w[row_indices[i]], x) + bias[row_indices[i]]`.
#[inline]
pub fn linear_subset_f32(
    w: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    cols: usize,
    row_indices: &[u16],
    out: &mut [f32],
) {
    let n = row_indices.len().min(out.len());
    let x_slice = &x[..cols];
    let mut i = 0usize;
    while i + 4 <= n {
        let t0 = usize::from(row_indices[i]);
        let t1 = usize::from(row_indices[i + 1]);
        let t2 = usize::from(row_indices[i + 2]);
        let t3 = usize::from(row_indices[i + 3]);
        let dots = crate::simd::dot4_f32(
            &w[t0 * cols..(t0 + 1) * cols],
            &w[t1 * cols..(t1 + 1) * cols],
            &w[t2 * cols..(t2 + 1) * cols],
            &w[t3 * cols..(t3 + 1) * cols],
            x_slice,
        );
        let b0 = bias.map_or(0.0, |b| b[t0]);
        let b1 = bias.map_or(0.0, |b| b[t1]);
        let b2 = bias.map_or(0.0, |b| b[t2]);
        let b3 = bias.map_or(0.0, |b| b[t3]);
        out[i] = dots[0] + b0;
        out[i + 1] = dots[1] + b1;
        out[i + 2] = dots[2] + b2;
        out[i + 3] = dots[3] + b3;
        i += 4;
    }
    while i < n {
        let tid = usize::from(row_indices[i]);
        let b = bias.map_or(0.0, |bs| bs[tid]);
        out[i] = crate::simd::dot_f32(&w[tid * cols..(tid + 1) * cols], x_slice) + b;
        i += 1;
    }
}
