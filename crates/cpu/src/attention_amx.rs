//! Apple Silicon AMX-accelerated BSHD FlashAttention (`Q@K^T`, `P@V`, `dO@V^T`, `dS@K`,
//! `dS^T@Q`, `P^T@dO` routed through `cblas_sgemm` on Apple Accelerate AMX) (`clade:DES-504`).
//!
//! For L2-resident sequence lengths (`s_q <= 512 && s_kv <= 512`), replaces the NEON inner
//! dot/axpy loops (~0.6 TFLOP/s) with Apple M-series AMX `sgemm` (~1.88 TFLOP/s), eliminating
//! pack/unpack copies on the `[B, S, H, D]` layout via strided leading dimensions (`lda = H * D`)
//! whenever `batch` saturates P-cores, and using single-pass L1-hot SIMD softmax + backward
//! Jacobian fusion.
#![forbid(unsafe_code)]

use std::{cell::RefCell, sync::Mutex};

use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use crate::{
    gemm::sgemm_strided_f32,
    pool::{par_install, pcore_thread_count},
};

/// Process-wide reusable packed head buffers for `batch < pcore_thread_count()` (eliminates
/// multi-MiB per-layer `calloc` page faults during training).
static PACKED_POOL: Mutex<(Vec<f32>, Vec<f32>, Vec<f32>)> =
    Mutex::new((Vec::new(), Vec::new(), Vec::new()));

/// Maximum sequence length for L2-resident AMX `[S_q, S_kv]` attention blocks (`512 * 512 * 4B =
/// 1 MiB` per worker thread, comfortably inside Apple Silicon L2).
pub(crate) const AMX_MAX_SEQ: usize = 512;

/// Minimum `s_q * s_kv * d` per head above which AMX `cblas_sgemm` beats 4-row NEON.
pub(crate) const AMX_MIN_WORK: usize = 16_384;

#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let x = x.clamp(-88.0, 88.0);
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let fx = (x * LOG2E).round();
    let r = (-fx).mul_add(LN2_LO, (-fx).mul_add(LN2_HI, x));
    let p = 0.001_388_888_9_f32.mul_add(r, 0.008_333_334);
    let p = p.mul_add(r, 0.041_666_668);
    let p = p.mul_add(r, 0.166_666_67);
    let p = p.mul_add(r, 0.5);
    let p = p.mul_add(r, 1.0);
    let poly = p.mul_add(r, 1.0);
    let bits = ((fx as i32) + 127) << 23;
    poly * f32::from_bits(bits as u32)
}

#[inline(always)]
fn fast_exp4_f32(xs: [f32; 4]) -> [f32; 4] {
    [
        fast_exp_f32(xs[0]),
        fast_exp_f32(xs[1]),
        fast_exp_f32(xs[2]),
        fast_exp_f32(xs[3]),
    ]
}

/// Reusable thread-local scratch buffers per worker for AMX attention (zero per-call heap allocs).
struct AmxAttnScratch {
    scores: Vec<f32>,
    dp: Vec<f32>,
    delta: Vec<f32>,
}

impl AmxAttnScratch {
    const fn new() -> Self {
        Self {
            scores: Vec::new(),
            dp: Vec::new(),
            delta: Vec::new(),
        }
    }
}

thread_local! {
    static AMX_SCRATCH: RefCell<AmxAttnScratch> = const { RefCell::new(AmxAttnScratch::new()) };
}

#[inline]
fn unpack_head(src: &[f32], dst_b: &mut [f32], h_off: usize, s: usize, stride: usize, d: usize) {
    for t in 0..s {
        let d0 = t * stride + h_off;
        dst_b[d0..d0 + d].copy_from_slice(&src[t * d..(t + 1) * d]);
    }
}

struct RowDotSimd<'a> {
    a: &'a [f32],
    b: &'a [f32],
    out: &'a mut [f32],
    s: usize,
    stride: usize,
    d: usize,
}

impl WithSimd for RowDotSimd<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self {
            a,
            b,
            out,
            s,
            stride,
            d,
        } = self;
        for t in 0..s {
            let ar = &a[t * stride..t * stride + d];
            let br = &b[t * stride..t * stride + d];
            let (ac, at) = S::as_simd_f32s(ar);
            let (bc, bt) = S::as_simd_f32s(br);
            let mut acc0 = simd.splat_f32s(0.0);
            let mut acc1 = simd.splat_f32s(0.0);
            let n2 = ac.len() & !1;
            let mut i = 0;
            while i < n2 {
                acc0 = simd.mul_add_f32s(ac[i], bc[i], acc0);
                acc1 = simd.mul_add_f32s(ac[i + 1], bc[i + 1], acc1);
                i += 2;
            }
            if i < ac.len() {
                acc0 = simd.mul_add_f32s(ac[i], bc[i], acc0);
            }
            let mut total = simd.reduce_sum_f32s(simd.add_f32s(acc0, acc1));
            for (&x, &y) in at.iter().zip(bt.iter()) {
                total = x.mul_add(y, total);
            }
            out[t] = total;
        }
    }
}

#[inline]
fn softmax_inplace_lse(
    scores: &mut [f32],
    lse: &mut [f32],
    s_q: usize,
    s_kv: usize,
    is_causal: bool,
) {
    for qi in 0..s_q {
        let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
        let row = &mut scores[qi * s_kv..(qi + 1) * s_kv];
        let mut m_i = f32::NEG_INFINITY;
        for &sv in &row[..kv_len] {
            m_i = m_i.max(sv);
        }
        let mut l0 = 0.0_f32;
        let mut l1 = 0.0_f32;
        let mut l2 = 0.0_f32;
        let mut l3 = 0.0_f32;
        let n4 = kv_len & !3;
        let mut j = 0;
        while j < n4 {
            let e = fast_exp4_f32([
                row[j] - m_i,
                row[j + 1] - m_i,
                row[j + 2] - m_i,
                row[j + 3] - m_i,
            ]);
            row[j] = e[0];
            row[j + 1] = e[1];
            row[j + 2] = e[2];
            row[j + 3] = e[3];
            l0 += e[0];
            l1 += e[1];
            l2 += e[2];
            l3 += e[3];
            j += 4;
        }
        let mut l_i = (l0 + l1) + (l2 + l3);
        while j < kv_len {
            let e = fast_exp_f32(row[j] - m_i);
            row[j] = e;
            l_i += e;
            j += 1;
        }
        lse[qi] = m_i + l_i.ln();
        let inv_l = 1.0 / l_i;
        for sv in &mut row[..kv_len] {
            *sv *= inv_l;
        }
        if kv_len < s_kv {
            row[kv_len..].fill(0.0);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn bwd_p_and_ds_inplace(
    scores_to_p: &mut [f32],
    dp_to_ds: &mut [f32],
    lse: &[f32],
    delta: &[f32],
    s_q: usize,
    s_kv: usize,
    is_causal: bool,
    scale: f32,
) {
    for qi in 0..s_q {
        let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
        let lse_i = lse[qi];
        let del_i = delta[qi];
        let s_row = &mut scores_to_p[qi * s_kv..(qi + 1) * s_kv];
        let dp_row = &mut dp_to_ds[qi * s_kv..(qi + 1) * s_kv];
        let n4 = kv_len & !3;
        let mut j = 0;
        while j < n4 {
            let p = fast_exp4_f32([
                s_row[j] - lse_i,
                s_row[j + 1] - lse_i,
                s_row[j + 2] - lse_i,
                s_row[j + 3] - lse_i,
            ]);
            s_row[j] = p[0];
            s_row[j + 1] = p[1];
            s_row[j + 2] = p[2];
            s_row[j + 3] = p[3];
            dp_row[j] = p[0] * (dp_row[j] - del_i) * scale;
            dp_row[j + 1] = p[1] * (dp_row[j + 1] - del_i) * scale;
            dp_row[j + 2] = p[2] * (dp_row[j + 2] - del_i) * scale;
            dp_row[j + 3] = p[3] * (dp_row[j + 3] - del_i) * scale;
            j += 4;
        }
        while j < kv_len {
            let p_ij = fast_exp_f32(s_row[j] - lse_i);
            let ds_ij = p_ij * (dp_row[j] - del_i) * scale;
            s_row[j] = p_ij;
            dp_row[j] = ds_ij;
            j += 1;
        }
        if kv_len < s_kv {
            s_row[kv_len..].fill(0.0);
            dp_row[kv_len..].fill(0.0);
        }
    }
}

/// AMX-backed forward BSHD SDPA (zero pack/unpack when `batch >= pcore_thread_count()`,
/// parallelized across `(B, H)` heads otherwise).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_bshd_fwd_amx_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    o: &mut [f32],
    lse: &mut [f32],
    batch: usize,
    h_q: usize,
    h_kv: usize,
    s_q: usize,
    s_kv: usize,
    d: usize,
    is_causal: bool,
    scale: f32,
) {
    let rep = h_q / h_kv;
    let q_row_stride = h_q * d;
    let kv_row_stride = h_kv * d;
    let q_batch_stride = s_q * q_row_stride;
    let kv_batch_stride = s_kv * kv_row_stride;

    if batch >= pcore_thread_count() {
        par_install(|| {
            o.par_chunks_mut(q_batch_stride)
                .zip(lse.par_chunks_mut(h_q * s_q))
                .enumerate()
                .for_each(|(bi, (o_b, lse_b))| {
                    AMX_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        sc.scores.resize(s_q * s_kv, 0.0);
                        let scores = &mut sc.scores;
                        let q_b = &q[bi * q_batch_stride..(bi + 1) * q_batch_stride];
                        let k_b = &k[bi * kv_batch_stride..(bi + 1) * kv_batch_stride];
                        let v_b = &v[bi * kv_batch_stride..(bi + 1) * kv_batch_stride];
                        for hq in 0..h_q {
                            let hkv = hq / rep;
                            let q_h = &q_b[hq * d..];
                            let k_h = &k_b[hkv * d..];
                            let v_h = &v_b[hkv * d..];
                            let o_h = &mut o_b[hq * d..];
                            sgemm_strided_f32(
                                false,
                                true,
                                s_q,
                                s_kv,
                                d,
                                scale,
                                q_h,
                                q_row_stride,
                                k_h,
                                kv_row_stride,
                                0.0,
                                scores,
                                s_kv,
                            );
                            softmax_inplace_lse(
                                scores,
                                &mut lse_b[hq * s_q..(hq + 1) * s_q],
                                s_q,
                                s_kv,
                                is_causal,
                            );
                            sgemm_strided_f32(
                                false,
                                false,
                                s_q,
                                d,
                                s_kv,
                                1.0,
                                scores,
                                s_kv,
                                v_h,
                                kv_row_stride,
                                0.0,
                                o_h,
                                q_row_stride,
                            );
                        }
                    });
                });
        });
        return;
    }

    let total_bh = batch * h_q;
    let mut pool = PACKED_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let o_packed = &mut pool.0;
    o_packed.resize(total_bh * s_q * d, 0.0);
    par_install(|| {
        o_packed
            .par_chunks_mut(s_q * d)
            .zip(lse.par_chunks_mut(s_q))
            .enumerate()
            .for_each(|(bh, (o_h, lse_h))| {
                let bi = bh / h_q;
                let hq = bh % h_q;
                let hkv = hq / rep;
                AMX_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    sc.scores.resize(s_q * s_kv, 0.0);
                    let scores = &mut sc.scores;
                    let q_h = &q[bi * q_batch_stride + hq * d..];
                    let k_h = &k[bi * kv_batch_stride + hkv * d..];
                    let v_h = &v[bi * kv_batch_stride + hkv * d..];
                    sgemm_strided_f32(
                        false,
                        true,
                        s_q,
                        s_kv,
                        d,
                        scale,
                        q_h,
                        q_row_stride,
                        k_h,
                        kv_row_stride,
                        0.0,
                        scores,
                        s_kv,
                    );
                    softmax_inplace_lse(scores, lse_h, s_q, s_kv, is_causal);
                    sgemm_strided_f32(
                        false,
                        false,
                        s_q,
                        d,
                        s_kv,
                        1.0,
                        scores,
                        s_kv,
                        v_h,
                        kv_row_stride,
                        0.0,
                        o_h,
                        d,
                    );
                });
            });
    });

    par_install(|| {
        o.par_chunks_mut(q_batch_stride)
            .enumerate()
            .for_each(|(bi, o_b)| {
                for hq in 0..h_q {
                    let src_h =
                        &o_packed[(bi * h_q + hq) * s_q * d..((bi * h_q + hq) + 1) * s_q * d];
                    unpack_head(src_h, o_b, hq * d, s_q, q_row_stride, d);
                }
            });
    });
}

/// AMX-backed joint backward BSHD SDPA (`dQ`, `dK`, `dV`) routing all 5 backward GEMMs (`Q@K^T`,
/// `dO@V^T`, `dS@K`, `dS^T@Q`, `P^T@dO`) through Apple Accelerate AMX `cblas_sgemm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_bshd_bwd_amx_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    o: &[f32],
    d_o: &[f32],
    lse: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    batch: usize,
    heads: usize,
    s_q: usize,
    s_kv: usize,
    d: usize,
    is_causal: bool,
    scale: f32,
) {
    let row_stride = heads * d;
    let q_batch_stride = s_q * row_stride;
    let kv_batch_stride = s_kv * row_stride;
    let arch = Arch::new();

    if batch >= pcore_thread_count() {
        par_install(|| {
            dq.par_chunks_mut(q_batch_stride)
                .zip(dk.par_chunks_mut(kv_batch_stride))
                .zip(dv.par_chunks_mut(kv_batch_stride))
                .enumerate()
                .for_each(|(bi, ((dq_b, dk_b), dv_b))| {
                    AMX_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        let AmxAttnScratch {
                            scores, dp, delta, ..
                        } = &mut *sc;
                        scores.resize(s_q * s_kv, 0.0);
                        dp.resize(s_q * s_kv, 0.0);
                        delta.resize(s_q, 0.0);
                        let q_b = &q[bi * q_batch_stride..(bi + 1) * q_batch_stride];
                        let k_b = &k[bi * kv_batch_stride..(bi + 1) * kv_batch_stride];
                        let v_b = &v[bi * kv_batch_stride..(bi + 1) * kv_batch_stride];
                        let o_b = &o[bi * q_batch_stride..(bi + 1) * q_batch_stride];
                        let do_b = &d_o[bi * q_batch_stride..(bi + 1) * q_batch_stride];
                        for hi in 0..heads {
                            let bh = bi * heads + hi;
                            let h_off = hi * d;
                            let q_h = &q_b[h_off..];
                            let k_h = &k_b[h_off..];
                            let v_h = &v_b[h_off..];
                            let o_h = &o_b[h_off..];
                            let do_h = &do_b[h_off..];
                            let dq_h = &mut dq_b[h_off..];
                            let dk_h = &mut dk_b[h_off..];
                            let dv_h = &mut dv_b[h_off..];

                            arch.dispatch(RowDotSimd {
                                a: do_h,
                                b: o_h,
                                out: delta,
                                s: s_q,
                                stride: row_stride,
                                d,
                            });
                            sgemm_strided_f32(
                                false, true, s_q, s_kv, d, scale, q_h, row_stride, k_h, row_stride,
                                0.0, scores, s_kv,
                            );
                            sgemm_strided_f32(
                                false, true, s_q, s_kv, d, 1.0, do_h, row_stride, v_h, row_stride,
                                0.0, dp, s_kv,
                            );
                            bwd_p_and_ds_inplace(
                                scores,
                                dp,
                                &lse[bh * s_q..(bh + 1) * s_q],
                                delta,
                                s_q,
                                s_kv,
                                is_causal,
                                scale,
                            );
                            sgemm_strided_f32(
                                false, false, s_q, d, s_kv, 1.0, dp, s_kv, k_h, row_stride, 0.0,
                                dq_h, row_stride,
                            );
                            sgemm_strided_f32(
                                true, false, s_kv, d, s_q, 1.0, dp, s_kv, q_h, row_stride, 0.0,
                                dk_h, row_stride,
                            );
                            sgemm_strided_f32(
                                true, false, s_kv, d, s_q, 1.0, scores, s_kv, do_h, row_stride,
                                0.0, dv_h, row_stride,
                            );
                        }
                    });
                });
        });
        return;
    }

    let total_bh = batch * heads;
    let mut pool = PACKED_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let (dq_packed, dk_packed, dv_packed) = &mut *pool;
    dq_packed.resize(total_bh * s_q * d, 0.0);
    dk_packed.resize(total_bh * s_kv * d, 0.0);
    dv_packed.resize(total_bh * s_kv * d, 0.0);

    par_install(|| {
        dq_packed
            .par_chunks_mut(s_q * d)
            .zip(dk_packed.par_chunks_mut(s_kv * d))
            .zip(dv_packed.par_chunks_mut(s_kv * d))
            .enumerate()
            .for_each(|(bh, ((dq_h, dk_h), dv_h))| {
                let bi = bh / heads;
                let hi = bh % heads;
                let h_off = hi * d;
                AMX_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    let AmxAttnScratch {
                        scores, dp, delta, ..
                    } = &mut *sc;
                    scores.resize(s_q * s_kv, 0.0);
                    dp.resize(s_q * s_kv, 0.0);
                    delta.resize(s_q, 0.0);
                    let q_h = &q[bi * q_batch_stride + h_off..];
                    let k_h = &k[bi * kv_batch_stride + h_off..];
                    let v_h = &v[bi * kv_batch_stride + h_off..];
                    let o_h = &o[bi * q_batch_stride + h_off..];
                    let do_h = &d_o[bi * q_batch_stride + h_off..];
                    arch.dispatch(RowDotSimd {
                        a: do_h,
                        b: o_h,
                        out: delta,
                        s: s_q,
                        stride: row_stride,
                        d,
                    });
                    sgemm_strided_f32(
                        false, true, s_q, s_kv, d, scale, q_h, row_stride, k_h, row_stride, 0.0,
                        scores, s_kv,
                    );
                    sgemm_strided_f32(
                        false, true, s_q, s_kv, d, 1.0, do_h, row_stride, v_h, row_stride, 0.0, dp,
                        s_kv,
                    );
                    bwd_p_and_ds_inplace(
                        scores,
                        dp,
                        &lse[bh * s_q..(bh + 1) * s_q],
                        delta,
                        s_q,
                        s_kv,
                        is_causal,
                        scale,
                    );
                    sgemm_strided_f32(
                        false, false, s_q, d, s_kv, 1.0, dp, s_kv, k_h, row_stride, 0.0, dq_h, d,
                    );
                    sgemm_strided_f32(
                        true, false, s_kv, d, s_q, 1.0, dp, s_kv, q_h, row_stride, 0.0, dk_h, d,
                    );
                    sgemm_strided_f32(
                        true, false, s_kv, d, s_q, 1.0, scores, s_kv, do_h, row_stride, 0.0, dv_h,
                        d,
                    );
                });
            });
    });

    par_install(|| {
        dq.par_chunks_mut(q_batch_stride)
            .zip(dk.par_chunks_mut(kv_batch_stride))
            .zip(dv.par_chunks_mut(kv_batch_stride))
            .enumerate()
            .for_each(|(bi, ((dq_b, dk_b), dv_b))| {
                for hi in 0..heads {
                    let bh = bi * heads + hi;
                    unpack_head(
                        &dq_packed[bh * s_q * d..(bh + 1) * s_q * d],
                        dq_b,
                        hi * d,
                        s_q,
                        row_stride,
                        d,
                    );
                    unpack_head(
                        &dk_packed[bh * s_kv * d..(bh + 1) * s_kv * d],
                        dk_b,
                        hi * d,
                        s_kv,
                        row_stride,
                        d,
                    );
                    unpack_head(
                        &dv_packed[bh * s_kv * d..(bh + 1) * s_kv * d],
                        dv_b,
                        hi * d,
                        s_kv,
                        row_stride,
                        d,
                    );
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::attention::{sdpa_bshd_bwd_neon_f32, sdpa_bshd_fwd_neon_f32};

    #[test]
    fn test_should_match_neon_and_amx_sdpa_fwd_bwd() {
        for &(b, s, h, d, causal) in &[
            (2_usize, 33_usize, 4_usize, 32_usize, true),
            (4, 64, 4, 64, false),
            (6, 48, 4, 64, true),
            (8, 64, 4, 64, false),
        ] {
            let n = b * s * h * d;
            let q: Vec<f32> = (0..n).map(|i| ((i % 73) as f32 - 36.0) * 0.03).collect();
            let k: Vec<f32> = (0..n).map(|i| ((i % 67) as f32 - 33.0) * 0.03).collect();
            let v: Vec<f32> = (0..n).map(|i| ((i % 59) as f32 - 29.0) * 0.03).collect();
            let d_o: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) * 0.03).collect();
            let sc = 1.0 / (d as f32).sqrt();

            let (mut o_ref, mut lse_ref) = (vec![0.0_f32; n], vec![0.0_f32; b * h * s]);
            let (mut o_amx, mut lse_amx) = (vec![0.0_f32; n], vec![0.0_f32; b * h * s]);
            sdpa_bshd_fwd_neon_f32(
                &q,
                &k,
                &v,
                &mut o_ref,
                &mut lse_ref,
                b,
                h,
                h,
                s,
                s,
                d,
                causal,
                sc,
            );
            sdpa_bshd_fwd_amx_f32(
                &q,
                &k,
                &v,
                &mut o_amx,
                &mut lse_amx,
                b,
                h,
                h,
                s,
                s,
                d,
                causal,
                sc,
            );
            let max_o = o_ref
                .iter()
                .zip(o_amx.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_o < 1e-4,
                "fwd mismatch {max_o} for ({b},{s},{h},{d},{causal})"
            );

            let (mut dq_r, mut dk_r, mut dv_r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            let (mut dq_a, mut dk_a, mut dv_a) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            sdpa_bshd_bwd_neon_f32(
                &q, &k, &v, &o_ref, &d_o, &lse_ref, &mut dq_r, &mut dk_r, &mut dv_r, b, h, s, s, d,
                causal, sc,
            );
            sdpa_bshd_bwd_amx_f32(
                &q, &k, &v, &o_amx, &d_o, &lse_amx, &mut dq_a, &mut dk_a, &mut dv_a, b, h, s, s, d,
                causal, sc,
            );
            for (name, r, a) in [
                ("dq", &dq_r, &dq_a),
                ("dk", &dk_r, &dk_a),
                ("dv", &dv_r, &dv_a),
            ] {
                let err = r
                    .iter()
                    .zip(a.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    err < 1e-4,
                    "bwd {name} mismatch {err} for ({b},{s},{h},{d},{causal})"
                );
            }
        }
    }

    #[test]
    #[ignore = "paired A/B microbenchmark of AMX vs NEON CPU BSHD FlashAttention"]
    fn test_bench_amx_vs_neon_sdpa() {
        for &(label, b, s, h, d, causal, iters) in &[
            (
                "Transformer S=256 D=512",
                4_usize,
                256_usize,
                8_usize,
                64_usize,
                true,
                10_usize,
            ),
            ("Transformer S=128 D=256", 4, 128, 8, 32, true, 20),
            ("DiT S=64 D=256", 8, 64, 4, 64, false, 30),
            ("Audio CTC S=64 D=256", 8, 64, 4, 64, false, 30),
        ] {
            let n = b * s * h * d;
            let q: Vec<f32> = (0..n).map(|i| ((i % 73) as f32 - 36.0) * 0.03).collect();
            let k: Vec<f32> = (0..n).map(|i| ((i % 67) as f32 - 33.0) * 0.03).collect();
            let v: Vec<f32> = (0..n).map(|i| ((i % 59) as f32 - 29.0) * 0.03).collect();
            let d_o: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) * 0.03).collect();
            let sc = 1.0 / (d as f32).sqrt();
            let (mut o, mut lse) = (vec![0.0_f32; n], vec![0.0_f32; b * h * s]);
            let (mut dq, mut dk, mut dv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);

            for _ in 0..2 {
                sdpa_bshd_fwd_neon_f32(&q, &k, &v, &mut o, &mut lse, b, h, h, s, s, d, causal, sc);
                sdpa_bshd_bwd_neon_f32(
                    &q, &k, &v, &o, &d_o, &lse, &mut dq, &mut dk, &mut dv, b, h, s, s, d, causal,
                    sc,
                );
                sdpa_bshd_fwd_amx_f32(&q, &k, &v, &mut o, &mut lse, b, h, h, s, s, d, causal, sc);
                sdpa_bshd_bwd_amx_f32(
                    &q, &k, &v, &o, &d_o, &lse, &mut dq, &mut dk, &mut dv, b, h, s, s, d, causal,
                    sc,
                );
            }

            let t0 = Instant::now();
            for _ in 0..iters {
                sdpa_bshd_fwd_neon_f32(&q, &k, &v, &mut o, &mut lse, b, h, h, s, s, d, causal, sc);
                sdpa_bshd_bwd_neon_f32(
                    &q, &k, &v, &o, &d_o, &lse, &mut dq, &mut dk, &mut dv, b, h, s, s, d, causal,
                    sc,
                );
            }
            let neon_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                sdpa_bshd_fwd_amx_f32(&q, &k, &v, &mut o, &mut lse, b, h, h, s, s, d, causal, sc);
                sdpa_bshd_bwd_amx_f32(
                    &q, &k, &v, &o, &d_o, &lse, &mut dq, &mut dk, &mut dv, b, h, s, s, d, causal,
                    sc,
                );
            }
            let amx_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            eprintln!(
                "{label:24}: NEON {neon_ms:6.3} ms | AMX {amx_ms:6.3} ms | speedup {:5.2}x",
                neon_ms / amx_ms
            );
        }
    }
}
