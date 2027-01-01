//! Portable `#![forbid(unsafe_code)]` vector, activation, softmax, and 4×4 register-tiled GEMM
//! microkernels supporting `wasm32::simd128` / `relaxed-simd` and optional native `pulp` runtime
//! SIMD dispatch (`clade:DES-605`).

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use core::arch::wasm32::f32x4_relaxed_madd;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_abs, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_gt, f32x4_max, f32x4_min,
    f32x4_mul, f32x4_nearest, f32x4_neg, f32x4_splat, f32x4_sub, i32x4_add, i32x4_shl, i32x4_splat,
    i32x4_trunc_sat_f32x4, v128, v128_bitselect,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::f32::consts::{LN_2, LOG2_E, SQRT_2};

#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
use pulp::{Arch, Simd, WithSimd};

use crate::math::{
    bf16_bits_to_f32, exp_fast, f32_to_bf16_bits, gelu_exact, gelu_tanh, ln_fast, sigmoid, silu,
    swash, swoosh_l, swoosh_r,
};

/// Returns `true` when compiled with WebAssembly `simd128` enabled.
#[must_use]
pub const fn is_wasm_simd_enabled() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// Returns `true` when compiled with WebAssembly `relaxed-simd` (hardware FMA) enabled.
#[must_use]
pub const fn is_wasm_relaxed_simd_enabled() -> bool {
    cfg!(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))
}

/// 4-wide fused multiply-add `a * b + acc` using hardware `f32x4.relaxed_madd` when compiled
/// with `+relaxed-simd`, falling back to `f32x4_add(acc, f32x4_mul(a, b))` on baseline `simd128`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[must_use]
pub fn fma_x4(a: v128, b: v128, acc: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        f32x4_relaxed_madd(a, b, acc)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        f32x4_add(acc, f32x4_mul(a, b))
    }
}

/// 4-wide SIMD `exp(x)` accurate to `< 5e-7` without linking `libm`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
pub fn exp_fast_x4(x: v128) -> v128 {
    let xc = f32x4_min(f32x4_max(x, f32x4_splat(-88.0)), f32x4_splat(88.0));
    let kf = f32x4_nearest(f32x4_mul(xc, f32x4_splat(LOG2_E)));
    let k = i32x4_trunc_sat_f32x4(kf);
    let r = f32x4_sub(
        f32x4_sub(xc, f32x4_mul(kf, f32x4_splat(0.693_115_23))),
        f32x4_mul(kf, f32x4_splat(3.194_618_3e-5)),
    );
    let one = f32x4_splat(1.0);
    let mut poly = fma_x4(r, f32x4_splat(0.001_388_888_9), f32x4_splat(0.008_333_334));
    poly = fma_x4(r, poly, f32x4_splat(0.041_666_668));
    poly = fma_x4(r, poly, f32x4_splat(0.166_666_67));
    poly = fma_x4(r, poly, f32x4_splat(0.5));
    poly = fma_x4(r, poly, one);
    poly = fma_x4(r, poly, one);
    let pow2 = i32x4_shl(i32x4_add(k, i32x4_splat(127)), 23);
    f32x4_mul(poly, pow2)
}

/// 4-wide SIMD numerically stable `softplus(x) = ln(1 + exp(x))`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[must_use]
pub fn softplus_x4(x: v128) -> v128 {
    let one = f32x4_splat(1.0);
    let e = exp_fast_x4(f32x4_neg(f32x4_abs(x)));
    let mut m = f32x4_add(one, e);
    let gt = f32x4_gt(m, f32x4_splat(SQRT_2));
    m = v128_bitselect(f32x4_mul(m, f32x4_splat(0.5)), m, gt);
    let e_add = v128_bitselect(f32x4_splat(LN_2), f32x4_splat(0.0), gt);
    let t = f32x4_div(f32x4_sub(m, one), f32x4_add(m, one));
    let t2 = f32x4_mul(t, t);
    let mut poly = fma_x4(t2, f32x4_splat(0.111_111_11), f32x4_splat(0.142_857_15));
    poly = fma_x4(t2, poly, f32x4_splat(0.2));
    poly = fma_x4(t2, poly, f32x4_splat(0.333_333_34));
    poly = fma_x4(t2, poly, one);
    let ln_y = fma_x4(f32x4_mul(f32x4_splat(2.0), t), poly, e_add);
    f32x4_add(f32x4_max(x, f32x4_splat(0.0)), ln_y)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn store_v4(dst: &mut [f32; 4], v: v128) {
    dst[0] = f32x4_extract_lane::<0>(v);
    dst[1] = f32x4_extract_lane::<1>(v);
    dst[2] = f32x4_extract_lane::<2>(v);
    dst[3] = f32x4_extract_lane::<3>(v);
}

/// Computes 4 simultaneous FP32 dot products `[dot(a0, b), dot(a1, b), dot(a2, b), dot(a3, b)]`
/// loading each SIMD vector of `b` only once (4× higher arithmetic intensity).
#[inline]
#[must_use]
pub fn dot4_f32(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], b: &[f32]) -> [f32; 4] {
    let n = a0
        .len()
        .min(a1.len())
        .min(a2.len())
        .min(a3.len())
        .min(b.len());
    let (a0, a1, a2, a3, b) = (&a0[..n], &a1[..n], &a2[..n], &a3[..n], &b[..n]);

    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        struct Dot4<'a>(&'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a [f32]);
        impl WithSimd for Dot4<'_> {
            type Output = [f32; 4];

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> [f32; 4] {
                let (c0, t0) = S::as_simd_f32s(self.0);
                let (c1, t1) = S::as_simd_f32s(self.1);
                let (c2, t2) = S::as_simd_f32s(self.2);
                let (c3, t3) = S::as_simd_f32s(self.3);
                let (cb, tb) = S::as_simd_f32s(self.4);
                let mut acc0 = simd.splat_f32s(0.0);
                let mut acc1 = simd.splat_f32s(0.0);
                let mut acc2 = simd.splat_f32s(0.0);
                let mut acc3 = simd.splat_f32s(0.0);
                for i in 0..cb.len() {
                    let bv = cb[i];
                    acc0 = simd.mul_add_f32s(c0[i], bv, acc0);
                    acc1 = simd.mul_add_f32s(c1[i], bv, acc1);
                    acc2 = simd.mul_add_f32s(c2[i], bv, acc2);
                    acc3 = simd.mul_add_f32s(c3[i], bv, acc3);
                }
                let mut r0 = simd.reduce_sum_f32s(acc0);
                let mut r1 = simd.reduce_sum_f32s(acc1);
                let mut r2 = simd.reduce_sum_f32s(acc2);
                let mut r3 = simd.reduce_sum_f32s(acc3);
                for i in 0..tb.len() {
                    let bv = tb[i];
                    r0 = t0[i].mul_add(bv, r0);
                    r1 = t1[i].mul_add(bv, r1);
                    r2 = t2[i].mul_add(bv, r2);
                    r3 = t3[i].mul_add(bv, r3);
                }
                [r0, r1, r2, r3]
            }
        }
        Arch::new().dispatch(Dot4(a0, a1, a2, a3, b))
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (c0, t0) = a0.as_chunks::<4>();
        let (c1, t1) = a1.as_chunks::<4>();
        let (c2, t2) = a2.as_chunks::<4>();
        let (c3, t3) = a3.as_chunks::<4>();
        let (cb, tb) = b.as_chunks::<4>();
        let z = f32x4_splat(0.0);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (z, z, z, z);
        for i in 0..cb.len() {
            let bv = f32x4(cb[i][0], cb[i][1], cb[i][2], cb[i][3]);
            acc0 = fma_x4(f32x4(c0[i][0], c0[i][1], c0[i][2], c0[i][3]), bv, acc0);
            acc1 = fma_x4(f32x4(c1[i][0], c1[i][1], c1[i][2], c1[i][3]), bv, acc1);
            acc2 = fma_x4(f32x4(c2[i][0], c2[i][1], c2[i][2], c2[i][3]), bv, acc2);
            acc3 = fma_x4(f32x4(c3[i][0], c3[i][1], c3[i][2], c3[i][3]), bv, acc3);
        }
        let hs = |v| {
            f32x4_extract_lane::<0>(v)
                + f32x4_extract_lane::<1>(v)
                + f32x4_extract_lane::<2>(v)
                + f32x4_extract_lane::<3>(v)
        };
        let mut r = [hs(acc0), hs(acc1), hs(acc2), hs(acc3)];
        for i in 0..tb.len() {
            let bv = tb[i];
            r[0] += t0[i] * bv;
            r[1] += t1[i] * bv;
            r[2] += t2[i] * bv;
            r[3] += t3[i] * bv;
        }
        r
    }

    #[cfg(not(any(
        all(feature = "pulp", not(target_arch = "wasm32")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let (c0, t0) = a0.as_chunks::<4>();
        let (c1, t1) = a1.as_chunks::<4>();
        let (c2, t2) = a2.as_chunks::<4>();
        let (c3, t3) = a3.as_chunks::<4>();
        let (cb, tb) = b.as_chunks::<4>();
        let mut s = [[0.0f32; 4]; 4];
        for i in 0..cb.len() {
            let bv = cb[i];
            for l in 0..4 {
                s[0][l] += c0[i][l] * bv[l];
                s[1][l] += c1[i][l] * bv[l];
                s[2][l] += c2[i][l] * bv[l];
                s[3][l] += c3[i][l] * bv[l];
            }
        }
        let mut r = [
            (s[0][0] + s[0][1]) + (s[0][2] + s[0][3]),
            (s[1][0] + s[1][1]) + (s[1][2] + s[1][3]),
            (s[2][0] + s[2][1]) + (s[2][2] + s[2][3]),
            (s[3][0] + s[3][1]) + (s[3][2] + s[3][3]),
        ];
        for i in 0..tb.len() {
            let bv = tb[i];
            r[0] += t0[i] * bv;
            r[1] += t1[i] * bv;
            r[2] += t2[i] * bv;
            r[3] += t3[i] * bv;
        }
        r
    }
}

/// Computes `sum_i a[i] * b[i]` in FP32 with SIMD acceleration (`pulp` on native when enabled,
/// `wasm32::simd128` on WebAssembly, or 4-way unrolled scalar).
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);

    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        struct Dot<'a>(&'a [f32], &'a [f32]);
        impl WithSimd for Dot<'_> {
            type Output = f32;

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let (a_chunks, a_tail) = S::as_simd_f32s(self.0);
                let (b_chunks, b_tail) = S::as_simd_f32s(self.1);
                let mut acc0 = simd.splat_f32s(0.0);
                let mut acc1 = simd.splat_f32s(0.0);
                let mut acc2 = simd.splat_f32s(0.0);
                let mut acc3 = simd.splat_f32s(0.0);

                let len = a_chunks.len();
                let n4 = len & !3;
                let mut i = 0;
                while i < n4 {
                    acc0 = simd.mul_add_f32s(a_chunks[i], b_chunks[i], acc0);
                    acc1 = simd.mul_add_f32s(a_chunks[i + 1], b_chunks[i + 1], acc1);
                    acc2 = simd.mul_add_f32s(a_chunks[i + 2], b_chunks[i + 2], acc2);
                    acc3 = simd.mul_add_f32s(a_chunks[i + 3], b_chunks[i + 3], acc3);
                    i += 4;
                }
                while i < len {
                    acc0 = simd.mul_add_f32s(a_chunks[i], b_chunks[i], acc0);
                    i += 1;
                }
                let sum_v = simd.add_f32s(simd.add_f32s(acc0, acc1), simd.add_f32s(acc2, acc3));
                let mut total = simd.reduce_sum_f32s(sum_v);
                for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
                    total = x.mul_add(y, total);
                }
                total
            }
        }
        Arch::new().dispatch(Dot(a, b))
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();
        let mut acc = f32x4_splat(0.0);
        for (&av, &bv) in ac.iter().zip(bc.iter()) {
            let va = f32x4(av[0], av[1], av[2], av[3]);
            let vb = f32x4(bv[0], bv[1], bv[2], bv[3]);
            acc = fma_x4(va, vb, acc);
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

    #[cfg(not(any(
        all(feature = "pulp", not(target_arch = "wasm32")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let (ac, ar) = a.as_chunks::<4>();
        let (bc, br) = b.as_chunks::<4>();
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

/// Computes `sum_i x[i] * x[i]` in FP32 with SIMD acceleration.
#[inline]
#[must_use]
pub fn sum_sq_f32(x: &[f32]) -> f32 {
    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        struct SumSq<'a>(&'a [f32]);
        impl WithSimd for SumSq<'_> {
            type Output = f32;

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> f32 {
                let (chunks, tail) = S::as_simd_f32s(self.0);
                let mut acc0 = simd.splat_f32s(0.0);
                let mut acc1 = simd.splat_f32s(0.0);
                let mut i = 0;
                let n2 = chunks.len() & !1;
                while i < n2 {
                    acc0 = simd.mul_add_f32s(chunks[i], chunks[i], acc0);
                    acc1 = simd.mul_add_f32s(chunks[i + 1], chunks[i + 1], acc1);
                    i += 2;
                }
                if i < chunks.len() {
                    acc0 = simd.mul_add_f32s(chunks[i], chunks[i], acc0);
                }
                let mut total = simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
                for &v in tail {
                    total = v.mul_add(v, total);
                }
                total
            }
        }
        Arch::new().dispatch(SumSq(x))
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (ac, ar) = x.as_chunks::<4>();
        let mut acc = f32x4_splat(0.0);
        for &av in ac {
            let va = f32x4(av[0], av[1], av[2], av[3]);
            acc = fma_x4(va, va, acc);
        }
        let mut sum = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        for &v in ar {
            sum += v * v;
        }
        sum
    }

    #[cfg(not(any(
        all(feature = "pulp", not(target_arch = "wasm32")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let (ac, ar) = x.as_chunks::<4>();
        let mut s = [0.0f32; 4];
        for av in ac {
            s[0] += av[0] * av[0];
            s[1] += av[1] * av[1];
            s[2] += av[2] * av[2];
            s[3] += av[3] * av[3];
        }
        let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
        for &v in ar {
            sum += v * v;
        }
        sum
    }
}

/// Computes `sum_i (a[i] - b[i])^2` in FP32.
#[inline]
#[must_use]
pub fn sum_sq_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<4>();
    let (bc, br) = b[..n].as_chunks::<4>();
    let mut s = [0.0f32; 4];
    for (av, bv) in ac.iter().zip(bc.iter()) {
        for l in 0..4 {
            let d = av[l] - bv[l];
            s[l] += d * d;
        }
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

/// Vector fused multiply-add: `y[i] += alpha * x[i]`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &mut y[..n]);

    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        struct Axpy<'a>(f32, &'a [f32], &'a mut [f32]);
        impl WithSimd for Axpy<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                let a = simd.splat_f32s(self.0);
                let (x_chunks, x_tail) = S::as_simd_f32s(self.1);
                let (y_chunks, y_tail) = S::as_mut_simd_f32s(self.2);
                for (yc, &xc) in y_chunks.iter_mut().zip(x_chunks.iter()) {
                    *yc = simd.mul_add_f32s(a, xc, *yc);
                }
                for (yt, &xt) in y_tail.iter_mut().zip(x_tail.iter()) {
                    *yt = self.0.mul_add(xt, *yt);
                }
            }
        }
        Arch::new().dispatch(Axpy(alpha, x, y));
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let (yc, yr) = y.as_chunks_mut::<4>();
        let (xc, xr) = x.as_chunks::<4>();
        let av = f32x4_splat(alpha);
        for (d, s) in yc.iter_mut().zip(xc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let sv = f32x4(s[0], s[1], s[2], s[3]);
            store_v4(d, fma_x4(av, sv, dv));
        }
        for (d, &s) in yr.iter_mut().zip(xr.iter()) {
            *d += alpha * s;
        }
    }

    #[cfg(not(any(
        all(feature = "pulp", not(target_arch = "wasm32")),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let (yc, yr) = y.as_chunks_mut::<4>();
        let (xc, xr) = x.as_chunks::<4>();
        for (d, s) in yc.iter_mut().zip(xc.iter()) {
            for l in 0..4 {
                d[l] += alpha * s[l];
            }
        }
        for (d, &s) in yr.iter_mut().zip(xr.iter()) {
            *d += alpha * s;
        }
    }
}

/// Vector addition: `dst[i] += src[i]`.
#[inline]
pub fn add_slice_f32(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let (dc, dr) = dst[..n].as_chunks_mut::<4>();
    let (sc, sr) = src[..n].as_chunks::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            let dv = f32x4(d[0], d[1], d[2], d[3]);
            let sv = f32x4(s[0], s[1], s[2], s[3]);
            store_v4(d, f32x4_add(dv, sv));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (d, s) in dc.iter_mut().zip(sc.iter()) {
            for l in 0..4 {
                d[l] += s[l];
            }
        }
    }
    for (d, &s) in dr.iter_mut().zip(sr.iter()) {
        *d += s;
    }
}

/// Scales a slice in place: `x[i] *= alpha`.
#[inline]
pub fn scale_slice_f32(x: &mut [f32], alpha: f32) {
    let (xc, xr) = x.as_chunks_mut::<4>();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let va = f32x4_splat(alpha);
        for c in xc {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, f32x4_mul(vx, va));
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for c in xc {
            for v in c.iter_mut() {
                *v *= alpha;
            }
        }
    }
    for v in xr {
        *v *= alpha;
    }
}

/// Elementwise multiply-add: `dst[i] += a[i] * b[i]`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn fma_slice_f32(dst: &mut [f32], a: &[f32], b: &[f32]) {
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
            store_v4(d, fma_x4(va, vb, dv));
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

/// Converts a slice of raw `bf16` bit patterns (`u16`) into `f32`.
#[inline]
pub fn bf16_bits_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    for (out, &bits) in dst.iter_mut().zip(src.iter()) {
        *out = bf16_bits_to_f32(bits);
    }
}

/// Converts a slice of `f32` values into raw `bf16` bit patterns (`u16`, round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_bits_slice(src: &[f32], dst: &mut [u16]) {
    for (out, &val) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_bf16_bits(val);
    }
}

/// 4-frame × 4-row register-tiled SIMD microkernel.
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
            a00 = fma_x4(vw, vx0, a00);
            a01 = fma_x4(vw, vx1, a01);
            a02 = fma_x4(vw, vx2, a02);
            a03 = fma_x4(vw, vx3, a03);

            let w = wc1[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a10 = fma_x4(vw, vx0, a10);
            a11 = fma_x4(vw, vx1, a11);
            a12 = fma_x4(vw, vx2, a12);
            a13 = fma_x4(vw, vx3, a13);

            let w = wc2[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a20 = fma_x4(vw, vx0, a20);
            a21 = fma_x4(vw, vx1, a21);
            a22 = fma_x4(vw, vx2, a22);
            a23 = fma_x4(vw, vx3, a23);

            let w = wc3[i];
            let vw = f32x4(w[0], w[1], w[2], w[3]);
            a30 = fma_x4(vw, vx0, a30);
            a31 = fma_x4(vw, vx1, a31);
            a32 = fma_x4(vw, vx2, a32);
            a33 = fma_x4(vw, vx3, a33);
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
/// (or `+=` when `accumulate = true`). Pass `bias = None` for unbiased projections.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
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
                let b = bias.map_or(0.0, |bs| bs[rr]);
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
            let b = bias.map_or(0.0, |bs| bs[r]);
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
            let b = bias.map_or(0.0, |bs| bs[r]);
            let v = dot_f32(&w[r * in_dim..(r + 1) * in_dim], xt) + b;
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
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn linear_vec(
    x: &[f32],
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut r = 0usize;
        while r + 4 <= out_dim {
            let d = dot4_f32(
                &w[r * in_dim..(r + 1) * in_dim],
                &w[(r + 1) * in_dim..(r + 2) * in_dim],
                &w[(r + 2) * in_dim..(r + 3) * in_dim],
                &w[(r + 3) * in_dim..(r + 4) * in_dim],
                x,
            );
            if let Some(bs) = bias {
                out[r] = d[0] + bs[r];
                out[r + 1] = d[1] + bs[r + 1];
                out[r + 2] = d[2] + bs[r + 2];
                out[r + 3] = d[3] + bs[r + 3];
            } else {
                out[r..r + 4].copy_from_slice(&d);
            }
            r += 4;
        }
        while r < out_dim {
            let b = bias.map_or(0.0, |bs| bs[r]);
            out[r] = dot_f32(&w[r * in_dim..(r + 1) * in_dim], x) + b;
            r += 1;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        for r in 0..out_dim {
            let b = bias.map_or(0.0, |bs| bs[r]);
            out[r] = dot_f32(&w[r * in_dim..(r + 1) * in_dim], x) + b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_dot4_match_scalar() {
        let b: Vec<f32> = (0..37).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let a0: Vec<f32> = (0..37).map(|i| ((i * 3) as f32).sin()).collect();
        let a1: Vec<f32> = (0..37).map(|i| ((i * 5) as f32).cos()).collect();
        let a2: Vec<f32> = (0..37).map(|i| (i as f32) * -0.05).collect();
        let a3: Vec<f32> = (0..37).map(|i| ((i + 1) as f32) * 0.02).collect();

        let ref_dot = |u: &[f32]| -> f32 { u.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };
        assert!((dot_f32(&a0, &b) - ref_dot(&a0)).abs() < 1e-4);
        let d4 = dot4_f32(&a0, &a1, &a2, &a3, &b);
        assert!((d4[0] - ref_dot(&a0)).abs() < 1e-4);
        assert!((d4[1] - ref_dot(&a1)).abs() < 1e-4);
        assert!((d4[2] - ref_dot(&a2)).abs() < 1e-4);
        assert!((d4[3] - ref_dot(&a3)).abs() < 1e-4);
    }

    #[test]
    fn linear_batch_and_softmax_match_reference() {
        let t_len = 5;
        let in_dim = 9;
        let out_dim = 6;
        let x: Vec<f32> = (0..t_len * in_dim)
            .map(|i| (i as f32) * 0.07 - 1.0)
            .collect();
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (i as f32) * 0.03 - 0.5)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.1).collect();
        let mut out = vec![0.0f32; t_len * out_dim];
        linear_batch(
            &x,
            in_dim,
            t_len,
            in_dim,
            &w,
            out_dim,
            Some(&bias),
            &mut out,
            false,
        );

        for t in 0..t_len {
            for r in 0..out_dim {
                let mut acc = bias[r];
                for k in 0..in_dim {
                    acc += x[t * in_dim + k] * w[r * in_dim + k];
                }
                assert!((out[t * out_dim + r] - acc).abs() < 1e-4);
            }
        }

        let mut probs = vec![-2.0f32, 0.5, 3.0, 1.0, -0.5];
        softmax_inplace(&mut probs);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs[2] > probs[3] && probs[3] > probs[1]);
    }
}
