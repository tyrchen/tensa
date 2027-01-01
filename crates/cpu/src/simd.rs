//! Safe, runtime-dispatched portable SIMD kernels built on `tensa-cpu-kernels` (`pulp`) and
//! `rayon` (`clade:DES-497`, `clade:DES-605`).
//!
//! Dispatches automatically to AVX-512, AVX2+FMA, or ARM NEON at runtime with zero unsafe code
//! and zero heap allocations on hot paths.

use half::bf16;
use rayon::prelude::*;

use crate::pool::par_install;

/// Element threshold above which elementwise SIMD routines fan out across `rayon` worker threads.
const PAR_ELEM_THRESHOLD: usize = 65_536;

/// Computes 4 simultaneous FP32 dot products `[dot(a0, b), dot(a1, b), dot(a2, b), dot(a3, b)]`
/// loading each SIMD vector of `b` only once (4× higher arithmetic intensity).
#[inline]
#[must_use]
pub fn dot4_f32(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], b: &[f32]) -> [f32; 4] {
    debug_assert_eq!(a0.len(), b.len());
    debug_assert_eq!(a1.len(), b.len());
    debug_assert_eq!(a2.len(), b.len());
    debug_assert_eq!(a3.len(), b.len());
    tensa_cpu_kernels::simd::dot4_f32(a0, a1, a2, a3, b)
}

/// Computes exact FP32 dot product `sum_i a[i] * b[i]` using hardware SIMD FMA.
#[inline]
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    tensa_cpu_kernels::simd::dot_f32(a, b)
}

/// Computes `sum_i x[i] * x[i]` in FP32 using hardware SIMD FMA, parallelizing large buffers
/// across CPU cores.
#[must_use]
pub fn sum_sq_f32(x: &[f32]) -> f32 {
    if x.len() >= PAR_ELEM_THRESHOLD {
        par_install(|| {
            x.par_chunks(16_384)
                .map(|c| f64::from(tensa_cpu_kernels::simd::sum_sq_f32(c)))
                .sum::<f64>() as f32
        })
    } else {
        tensa_cpu_kernels::simd::sum_sq_f32(x)
    }
}

/// Computes `y[i] += alpha * x[i]` in-place using SIMD FMA.
#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    tensa_cpu_kernels::simd::axpy_f32(alpha, x, y);
}

/// Converts a slice of `bf16` values into `f32` (bit-exact `u16 << 16`), parallelizing large
/// buffers across CPU cores.
pub fn bf16_to_f32_slice(src: &[bf16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[inline(always)]
    fn convert_chunk(s: &[bf16], d: &mut [f32]) {
        for (out, &inp) in d.iter_mut().zip(s.iter()) {
            *out = tensa_cpu_kernels::math::bf16_bits_to_f32(inp.to_bits());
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
