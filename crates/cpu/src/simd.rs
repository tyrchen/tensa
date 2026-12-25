//! Safe, runtime-dispatched portable SIMD kernels built on `pulp` and `rayon` (`clade:DES-497`).
//!
//! Dispatches automatically to AVX-512, AVX2+FMA, or ARM NEON at runtime with zero unsafe code
//! and zero heap allocations on hot paths.

use half::bf16;
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use crate::pool::par_install;

/// Element threshold above which elementwise SIMD routines fan out across `rayon` worker threads.
const PAR_ELEM_THRESHOLD: usize = 65_536;

/// Computes 4 simultaneous FP32 dot products `[dot(a0, b), dot(a1, b), dot(a2, b), dot(a3, b)]`
/// loading each SIMD vector of `b` only once (4× higher arithmetic intensity).
#[must_use]
pub fn dot4_f32(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], b: &[f32]) -> [f32; 4] {
    debug_assert_eq!(a0.len(), b.len());
    debug_assert_eq!(a1.len(), b.len());
    debug_assert_eq!(a2.len(), b.len());
    debug_assert_eq!(a3.len(), b.len());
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

/// Computes exact FP32 dot product `sum_i a[i] * b[i]` using hardware SIMD FMA.
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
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

            let n = a_chunks.len();
            let n4 = n & !3;
            let mut i = 0;
            while i < n4 {
                acc0 = simd.mul_add_f32s(a_chunks[i], b_chunks[i], acc0);
                acc1 = simd.mul_add_f32s(a_chunks[i + 1], b_chunks[i + 1], acc1);
                acc2 = simd.mul_add_f32s(a_chunks[i + 2], b_chunks[i + 2], acc2);
                acc3 = simd.mul_add_f32s(a_chunks[i + 3], b_chunks[i + 3], acc3);
                i += 4;
            }
            while i < n {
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

/// Computes `sum_i x[i] * x[i]` in FP32 using hardware SIMD FMA.
#[must_use]
pub fn sum_sq_f32(x: &[f32]) -> f32 {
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
    if x.len() >= PAR_ELEM_THRESHOLD {
        par_install(|| {
            x.par_chunks(16_384)
                .map(|c| f64::from(Arch::new().dispatch(SumSq(c))))
                .sum::<f64>() as f32
        })
    } else {
        Arch::new().dispatch(SumSq(x))
    }
}

/// Computes `y[i] += alpha * x[i]` in-place using SIMD FMA.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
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

/// Converts a slice of `bf16` values into `f32` (bit-exact `u16 << 16`), parallelizing large
/// buffers across CPU cores.
pub fn bf16_to_f32_slice(src: &[bf16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[inline(always)]
    fn convert_chunk(s: &[bf16], d: &mut [f32]) {
        for (out, &inp) in d.iter_mut().zip(s.iter()) {
            *out = f32::from_bits(u32::from(inp.to_bits()) << 16);
        }
    }
    if src.len() >= PAR_ELEM_THRESHOLD {
        par_install(|| {
            src.par_chunks(16_384)
                .zip(dst.par_chunks_mut(16_384))
                .for_each(|(s, d)| convert_chunk(s, d));
        });
    } else {
        convert_chunk(src, dst);
    }
}

/// Converts a slice of `f32` values into `bf16` (round-to-nearest-even), parallelizing large
/// buffers across CPU cores.
pub fn f32_to_bf16_slice(src: &[f32], dst: &mut [bf16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[inline(always)]
    fn convert_chunk(s: &[f32], d: &mut [bf16]) {
        for (out, &inp) in d.iter_mut().zip(s.iter()) {
            *out = bf16::from_f32(inp);
        }
    }
    if src.len() >= PAR_ELEM_THRESHOLD {
        par_install(|| {
            src.par_chunks(16_384)
                .zip(dst.par_chunks_mut(16_384))
                .for_each(|(s, d)| convert_chunk(s, d));
        });
    } else {
        convert_chunk(src, dst);
    }
}

/// Fused SIMD FP32 AdamW update on contiguous slices, optionally zeroing gradients and syncing
/// BF16 shadow weights in a single memory pass.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_f32_slice(
    param_f32: &mut [f32],
    grad_f32: &mut [f32],
    m_f32: &mut [f32],
    v_f32: &mut [f32],
    mut param_bf16: Option<&mut [bf16]>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    grad_scale: f32,
    bc1: f32,
    bc2: f32,
    zero_grad: bool,
) {
    let n = param_f32.len();
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    let inv_bc1 = 1.0 / bc1;
    let inv_bc2 = 1.0 / bc2;
    let wd_scale = if weight_decay > 0.0 {
        1.0 - lr * weight_decay
    } else {
        1.0
    };

    let run_chunk =
        |p: &mut [f32], g: &mut [f32], m: &mut [f32], v: &mut [f32], pb: Option<&mut [bf16]>| {
            for i in 0..p.len() {
                let gi = g[i] * grad_scale;
                let mi = beta1.mul_add(m[i], one_m_b1 * gi);
                let vi = beta2.mul_add(v[i], one_m_b2 * gi * gi);
                m[i] = mi;
                v[i] = vi;
                let m_hat = mi * inv_bc1;
                let v_hat = vi * inv_bc2;
                let w = p[i] * wd_scale - lr * m_hat / (v_hat.sqrt() + eps);
                p[i] = w;
                if zero_grad {
                    g[i] = 0.0;
                }
            }
            if let Some(bf) = pb {
                for (dst, &w) in bf.iter_mut().zip(p.iter()) {
                    *dst = bf16::from_f32(w);
                }
            }
        };

    if n >= PAR_ELEM_THRESHOLD {
        const CHUNK: usize = 16_384;
        par_install(|| {
            if let Some(bf) = param_bf16.as_deref_mut() {
                param_f32
                    .par_chunks_mut(CHUNK)
                    .zip(grad_f32.par_chunks_mut(CHUNK))
                    .zip(m_f32.par_chunks_mut(CHUNK))
                    .zip(v_f32.par_chunks_mut(CHUNK))
                    .zip(bf.par_chunks_mut(CHUNK))
                    .for_each(|((((p, g), m), v), pb)| run_chunk(p, g, m, v, Some(pb)));
            } else {
                param_f32
                    .par_chunks_mut(CHUNK)
                    .zip(grad_f32.par_chunks_mut(CHUNK))
                    .zip(m_f32.par_chunks_mut(CHUNK))
                    .zip(v_f32.par_chunks_mut(CHUNK))
                    .for_each(|(((p, g), m), v)| run_chunk(p, g, m, v, None));
            }
        });
    } else {
        run_chunk(param_f32, grad_f32, m_f32, v_f32, param_bf16);
    }
}
