//! Portable `#![forbid(unsafe_code)]` elementwise activation, softmax, clamp, and L2-normalization
//! microkernels re-exported under [`crate::simd`] (`clade:DES-605`).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_lt, f32x4_max, f32x4_min,
    f32x4_mul, f32x4_neg, f32x4_splat, f32x4_sub, v128, v128_bitselect,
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
pub(crate) fn silu_x4(x: v128) -> v128 {
    let one = f32x4_splat(1.0);
    f32x4_div(x, f32x4_add(one, exp_fast_x4(f32x4_neg(x))))
}

/// 4-wide SIMD `tanh(x)` accurate to `< 5e-7`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
pub(crate) fn tanh_fast_x4(x: v128) -> v128 {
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
pub(crate) fn gelu_exact_x4(x: v128) -> v128 {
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

/// Applies tanh-approximated `gelu_tanh` in place to a slice.
#[inline]
pub fn gelu_tanh_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_tanh(*v);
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
