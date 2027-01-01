//! Portable `#![forbid(unsafe_code)]` elementwise activation, softmax, clamp, and L2-normalization
//! microkernels re-exported under [`crate::simd`] (`clade:DES-605`).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_max, f32x4_min, f32x4_mul, f32x4_neg,
    f32x4_splat, f32x4_sub,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::{exp_fast_x4, softplus_x4, store_v4};
use crate::{
    math::{exp_fast, gelu_exact, gelu_tanh, ln_fast, sigmoid, silu, swash, swoosh_l, swoosh_r},
    simd::scale_slice_f32,
};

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

/// Applies exact erf-based `gelu_exact` in place to a slice.
#[inline]
pub fn gelu_exact_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_exact(*v);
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
