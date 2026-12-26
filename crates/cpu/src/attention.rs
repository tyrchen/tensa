//! L1-cache-resident, 4-row register-tiled BSHD FlashAttention kernels for multi-core P-core CPUs
//! (`clade:DES-504`).
//!
//! Operates directly on `[B, S, H, D]` inputs/outputs without transpose copies, without `[B, H, S,
//! S]` heap allocations, and with a single `pulp::Arch::dispatch` hoisted per head (zero per-row
//! SIMD dispatch overhead) and 4× K/V/dK/dV register reuse across 4 query rows.
#![forbid(unsafe_code)]

use std::cell::RefCell;

use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use crate::pool::{par_install, pcore_thread_count};

/// Fast Cody-Waite polynomial `exp(x)` (~1e-6 relative accuracy across `[-80, 80]`).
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

/// Reusable thread-local L1/L2 scratch buffers per P-core worker (zero per-call heap allocations).
struct AttnScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    d_o: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    scores: Vec<f32>,
    delta: Vec<f32>,
}

impl AttnScratch {
    const fn new() -> Self {
        Self {
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            o: Vec::new(),
            d_o: Vec::new(),
            dq: Vec::new(),
            dk: Vec::new(),
            dv: Vec::new(),
            scores: Vec::new(),
            delta: Vec::new(),
        }
    }
}

thread_local! {
    static ATTN_SCRATCH: RefCell<AttnScratch> = const { RefCell::new(AttnScratch::new()) };
}

#[inline]
fn pack_bshd_head(
    src: &[f32],
    dst: &mut Vec<f32>,
    b_off: usize,
    h_off: usize,
    s: usize,
    stride: usize,
    d: usize,
) {
    dst.resize(s * d, 0.0);
    for t in 0..s {
        let s0 = b_off + t * stride + h_off;
        dst[t * d..(t + 1) * d].copy_from_slice(&src[s0..s0 + d]);
    }
}

#[inline]
fn unpack_bshd_head(
    src: &[f32],
    dst_b: &mut [f32],
    h_off: usize,
    s: usize,
    stride: usize,
    d: usize,
) {
    for t in 0..s {
        let d0 = t * stride + h_off;
        dst_b[d0..d0 + d].copy_from_slice(&src[t * d..(t + 1) * d]);
    }
}

#[inline(always)]
fn simd_dot1<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let (ac, at) = S::as_simd_f32s(a);
    let (bc, bt) = S::as_simd_f32s(b);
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
    total
}

#[inline(always)]
fn simd_dot4<S: Simd>(
    simd: S,
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b: &[f32],
) -> [f32; 4] {
    let (c0, t0) = S::as_simd_f32s(a0);
    let (c1, t1) = S::as_simd_f32s(a1);
    let (c2, t2) = S::as_simd_f32s(a2);
    let (c3, t3) = S::as_simd_f32s(a3);
    let (cb, tb) = S::as_simd_f32s(b);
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

#[inline(always)]
fn simd_axpy1<S: Simd>(simd: S, alpha: f32, x: &[f32], y: &mut [f32]) {
    let a = simd.splat_f32s(alpha);
    let (xc, xt) = S::as_simd_f32s(x);
    let (yc, yt) = S::as_mut_simd_f32s(y);
    for (yv, &xv) in yc.iter_mut().zip(xc.iter()) {
        *yv = simd.mul_add_f32s(a, xv, *yv);
    }
    for (yv, &xv) in yt.iter_mut().zip(xt.iter()) {
        *yv = alpha.mul_add(xv, *yv);
    }
}

/// Fused 4-row `y_r += w_r * x` loading `x` only once in SIMD registers.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn simd_axpy4_broadcast_x<S: Simd>(
    simd: S,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    x: &[f32],
    y0: &mut [f32],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
) {
    let vw0 = simd.splat_f32s(w0);
    let vw1 = simd.splat_f32s(w1);
    let vw2 = simd.splat_f32s(w2);
    let vw3 = simd.splat_f32s(w3);
    let (xc, xt) = S::as_simd_f32s(x);
    let (c0, t0) = S::as_mut_simd_f32s(y0);
    let (c1, t1) = S::as_mut_simd_f32s(y1);
    let (c2, t2) = S::as_mut_simd_f32s(y2);
    let (c3, t3) = S::as_mut_simd_f32s(y3);
    for i in 0..xc.len() {
        let xv = xc[i];
        c0[i] = simd.mul_add_f32s(vw0, xv, c0[i]);
        c1[i] = simd.mul_add_f32s(vw1, xv, c1[i]);
        c2[i] = simd.mul_add_f32s(vw2, xv, c2[i]);
        c3[i] = simd.mul_add_f32s(vw3, xv, c3[i]);
    }
    for i in 0..xt.len() {
        let xv = xt[i];
        t0[i] = w0.mul_add(xv, t0[i]);
        t1[i] = w1.mul_add(xv, t1[i]);
        t2[i] = w2.mul_add(xv, t2[i]);
        t3[i] = w3.mul_add(xv, t3[i]);
    }
}

/// Fused 4-source accumulation `dst += w0*s0 + w1*s1 + w2*s2 + w3*s3` touching `dst` only once
/// (4× fewer loads/stores on `dK[kj]` and `dV[kj]`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn simd_axpy4_reduce_dst<S: Simd>(
    simd: S,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    s0: &[f32],
    s1: &[f32],
    s2: &[f32],
    s3: &[f32],
    dst: &mut [f32],
) {
    let vw0 = simd.splat_f32s(w0);
    let vw1 = simd.splat_f32s(w1);
    let vw2 = simd.splat_f32s(w2);
    let vw3 = simd.splat_f32s(w3);
    let (c0, t0) = S::as_simd_f32s(s0);
    let (c1, t1) = S::as_simd_f32s(s1);
    let (c2, t2) = S::as_simd_f32s(s2);
    let (c3, t3) = S::as_simd_f32s(s3);
    let (dc, dt) = S::as_mut_simd_f32s(dst);
    for i in 0..dc.len() {
        let mut acc = dc[i];
        acc = simd.mul_add_f32s(vw0, c0[i], acc);
        acc = simd.mul_add_f32s(vw1, c1[i], acc);
        acc = simd.mul_add_f32s(vw2, c2[i], acc);
        acc = simd.mul_add_f32s(vw3, c3[i], acc);
        dc[i] = acc;
    }
    for i in 0..dt.len() {
        let mut acc = dt[i];
        acc = w0.mul_add(t0[i], acc);
        acc = w1.mul_add(t1[i], acc);
        acc = w2.mul_add(t2[i], acc);
        acc = w3.mul_add(t3[i], acc);
        dt[i] = acc;
    }
}

struct FwdHead<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    o: &'a mut [f32],
    lse: &'a mut [f32],
    scores: &'a mut [f32],
    s_q: usize,
    s_kv: usize,
    d: usize,
    is_causal: bool,
    scale: f32,
}

impl WithSimd for FwdHead<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self {
            q,
            k,
            v,
            o,
            lse,
            scores,
            s_q,
            s_kv,
            d,
            is_causal,
            scale,
        } = self;

        let mut qi = 0;
        while qi + 4 <= s_q {
            let q0 = &q[qi * d..(qi + 1) * d];
            let q1 = &q[(qi + 1) * d..(qi + 2) * d];
            let q2 = &q[(qi + 2) * d..(qi + 3) * d];
            let q3 = &q[(qi + 3) * d..(qi + 4) * d];

            let max_kv = if is_causal { (qi + 4).min(s_kv) } else { s_kv };
            for kj in 0..max_kv {
                let kr = &k[kj * d..(kj + 1) * d];
                let dots = simd_dot4(simd, q0, q1, q2, q3, kr);
                scores[kj] = dots[0] * scale;
                scores[s_kv + kj] = dots[1] * scale;
                scores[2 * s_kv + kj] = dots[2] * scale;
                scores[3 * s_kv + kj] = dots[3] * scale;
            }

            for r in 0..4 {
                let row_q = qi + r;
                let kv_len = if is_causal {
                    (row_q + 1).min(s_kv)
                } else {
                    s_kv
                };
                let s_row = &mut scores[r * s_kv..r * s_kv + kv_len];
                let mut m_i = f32::NEG_INFINITY;
                for &sv in s_row.iter() {
                    if sv > m_i {
                        m_i = sv;
                    }
                }
                let mut l_i = 0.0_f32;
                for sv in s_row.iter_mut() {
                    let e = fast_exp_f32(*sv - m_i);
                    *sv = e;
                    l_i += e;
                }
                lse[row_q] = m_i + l_i.ln();
                let inv_l = 1.0 / l_i;
                for sv in s_row.iter_mut() {
                    *sv *= inv_l;
                }
                for sv in &mut scores[r * s_kv + kv_len..r * s_kv + max_kv] {
                    *sv = 0.0;
                }
            }

            let (o01, o23) = o[qi * d..(qi + 4) * d].split_at_mut(2 * d);
            let (o0, o1) = o01.split_at_mut(d);
            let (o2, o3) = o23.split_at_mut(d);
            o0.fill(0.0);
            o1.fill(0.0);
            o2.fill(0.0);
            o3.fill(0.0);
            let min_kv = if is_causal {
                (qi + 1).min(s_kv)
            } else {
                max_kv
            };
            for kj in 0..min_kv {
                let vr = &v[kj * d..(kj + 1) * d];
                simd_axpy4_broadcast_x(
                    simd,
                    scores[kj],
                    scores[s_kv + kj],
                    scores[2 * s_kv + kj],
                    scores[3 * s_kv + kj],
                    vr,
                    o0,
                    o1,
                    o2,
                    o3,
                );
            }
            // Diagonal causal tail (`min_kv..max_kv`): accumulate ONLY active rows (`kj <= qi + r`)
            // so `0.0 * NaN = NaN` from future V positions never poisons earlier causal queries.
            for kj in min_kv..max_kv {
                let vr = &v[kj * d..(kj + 1) * d];
                if kj <= qi + 1 {
                    let s1 = scores[s_kv + kj];
                    for (dst, &vv) in o1.iter_mut().zip(vr) {
                        *dst = s1.mul_add(vv, *dst);
                    }
                }
                if kj <= qi + 2 {
                    let s2 = scores[2 * s_kv + kj];
                    for (dst, &vv) in o2.iter_mut().zip(vr) {
                        *dst = s2.mul_add(vv, *dst);
                    }
                }
                if kj <= qi + 3 {
                    let s3 = scores[3 * s_kv + kj];
                    for (dst, &vv) in o3.iter_mut().zip(vr) {
                        *dst = s3.mul_add(vv, *dst);
                    }
                }
            }
            qi += 4;
        }

        while qi < s_q {
            let qr = &q[qi * d..(qi + 1) * d];
            let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
            let s_row = &mut scores[..kv_len];
            let mut m_i = f32::NEG_INFINITY;
            for kj in 0..kv_len {
                let sv = simd_dot1(simd, qr, &k[kj * d..(kj + 1) * d]) * scale;
                s_row[kj] = sv;
                if sv > m_i {
                    m_i = sv;
                }
            }
            let mut l_i = 0.0_f32;
            for sv in s_row.iter_mut() {
                let e = fast_exp_f32(*sv - m_i);
                *sv = e;
                l_i += e;
            }
            lse[qi] = m_i + l_i.ln();
            let inv_l = 1.0 / l_i;
            let o_row = &mut o[qi * d..(qi + 1) * d];
            o_row.fill(0.0);
            for (kj, &p_raw) in s_row.iter().enumerate() {
                simd_axpy1(simd, p_raw * inv_l, &v[kj * d..(kj + 1) * d], o_row);
            }
            qi += 1;
        }
    }
}

struct BwdHead<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    o: &'a [f32],
    d_o: &'a [f32],
    lse: &'a [f32],
    dq: &'a mut [f32],
    dk: &'a mut [f32],
    dv: &'a mut [f32],
    delta: &'a mut [f32],
    s_q: usize,
    s_kv: usize,
    d: usize,
    is_causal: bool,
    scale: f32,
}

impl WithSimd for BwdHead<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self {
            q,
            k,
            v,
            o,
            d_o,
            lse,
            dq,
            dk,
            dv,
            delta,
            s_q,
            s_kv,
            d,
            is_causal,
            scale,
        } = self;

        for qi in 0..s_q {
            delta[qi] = simd_dot1(simd, &d_o[qi * d..(qi + 1) * d], &o[qi * d..(qi + 1) * d]);
        }
        dq.fill(0.0);
        dk.fill(0.0);
        dv.fill(0.0);

        let mut qi = 0;
        while qi + 4 <= s_q {
            let q0 = &q[qi * d..(qi + 1) * d];
            let q1 = &q[(qi + 1) * d..(qi + 2) * d];
            let q2 = &q[(qi + 2) * d..(qi + 3) * d];
            let q3 = &q[(qi + 3) * d..(qi + 4) * d];
            let do0 = &d_o[qi * d..(qi + 1) * d];
            let do1 = &d_o[(qi + 1) * d..(qi + 2) * d];
            let do2 = &d_o[(qi + 2) * d..(qi + 3) * d];
            let do3 = &d_o[(qi + 3) * d..(qi + 4) * d];
            let (dq01, dq23) = dq[qi * d..(qi + 4) * d].split_at_mut(2 * d);
            let (dq0, dq1) = dq01.split_at_mut(d);
            let (dq2, dq3) = dq23.split_at_mut(d);

            let (lse0, lse1, lse2, lse3) = (lse[qi], lse[qi + 1], lse[qi + 2], lse[qi + 3]);
            let (del0, del1, del2, del3) = (delta[qi], delta[qi + 1], delta[qi + 2], delta[qi + 3]);
            let len0 = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
            let len1 = if is_causal { (qi + 2).min(s_kv) } else { s_kv };
            let len2 = if is_causal { (qi + 3).min(s_kv) } else { s_kv };
            let len3 = if is_causal { (qi + 4).min(s_kv) } else { s_kv };

            for kj in 0..len3 {
                let kr = &k[kj * d..(kj + 1) * d];
                let vr = &v[kj * d..(kj + 1) * d];
                let qk = simd_dot4(simd, q0, q1, q2, q3, kr);
                let dp = simd_dot4(simd, do0, do1, do2, do3, vr);

                let p0 = if kj < len0 {
                    fast_exp_f32(qk[0] * scale - lse0)
                } else {
                    0.0
                };
                let p1 = if kj < len1 {
                    fast_exp_f32(qk[1] * scale - lse1)
                } else {
                    0.0
                };
                let p2 = if kj < len2 {
                    fast_exp_f32(qk[2] * scale - lse2)
                } else {
                    0.0
                };
                let p3 = fast_exp_f32(qk[3] * scale - lse3);

                let ds0 = p0 * (dp[0] - del0) * scale;
                let ds1 = p1 * (dp[1] - del1) * scale;
                let ds2 = p2 * (dp[2] - del2) * scale;
                let ds3 = p3 * (dp[3] - del3) * scale;

                simd_axpy4_broadcast_x(simd, ds0, ds1, ds2, ds3, kr, dq0, dq1, dq2, dq3);
                simd_axpy4_reduce_dst(
                    simd,
                    ds0,
                    ds1,
                    ds2,
                    ds3,
                    q0,
                    q1,
                    q2,
                    q3,
                    &mut dk[kj * d..(kj + 1) * d],
                );
                simd_axpy4_reduce_dst(
                    simd,
                    p0,
                    p1,
                    p2,
                    p3,
                    do0,
                    do1,
                    do2,
                    do3,
                    &mut dv[kj * d..(kj + 1) * d],
                );
            }
            qi += 4;
        }

        while qi < s_q {
            let qr = &q[qi * d..(qi + 1) * d];
            let dor = &d_o[qi * d..(qi + 1) * d];
            let dqr = &mut dq[qi * d..(qi + 1) * d];
            let lse_i = lse[qi];
            let del_i = delta[qi];
            let kv_len = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
            for kj in 0..kv_len {
                let kr = &k[kj * d..(kj + 1) * d];
                let vr = &v[kj * d..(kj + 1) * d];
                let p_ij = fast_exp_f32(simd_dot1(simd, qr, kr) * scale - lse_i);
                let dp_ij = simd_dot1(simd, dor, vr);
                let ds_ij = p_ij * (dp_ij - del_i) * scale;
                simd_axpy1(simd, ds_ij, kr, dqr);
                simd_axpy1(simd, ds_ij, qr, &mut dk[kj * d..(kj + 1) * d]);
                simd_axpy1(simd, p_ij, dor, &mut dv[kj * d..(kj + 1) * d]);
            }
            qi += 1;
        }
    }
}

/// Computes forward Scaled Dot-Product Attention directly on `[B, S, H, D]` layout across P-cores,
/// writing `o: [B, S_q, H_q, D]` and `lse: [B, H_q, S_q]` with zero `[B, H, S, S]` heap buffers.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_bshd_fwd_f32(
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
    if batch == 0 || h_q == 0 || s_q == 0 || s_kv == 0 || d == 0 {
        return;
    }
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    if s_q <= crate::attention_amx::AMX_MAX_SEQ
        && s_kv <= crate::attention_amx::AMX_MAX_SEQ
        && s_q.saturating_mul(s_kv).saturating_mul(d) >= crate::attention_amx::AMX_MIN_WORK
    {
        crate::attention_amx::sdpa_bshd_fwd_amx_f32(
            q, k, v, o, lse, batch, h_q, h_kv, s_q, s_kv, d, is_causal, scale,
        );
        return;
    }
    sdpa_bshd_fwd_neon_f32(
        q, k, v, o, lse, batch, h_q, h_kv, s_q, s_kv, d, is_causal, scale,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_bshd_fwd_neon_f32(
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
    let arch = Arch::new();

    if batch >= pcore_thread_count() {
        // Zero temporary output allocation when batch already saturates P-cores!
        par_install(|| {
            o.par_chunks_mut(q_batch_stride)
                .zip(lse.par_chunks_mut(h_q * s_q))
                .enumerate()
                .for_each(|(bi, (o_b, lse_b))| {
                    ATTN_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        let AttnScratch {
                            q: q_buf,
                            k: k_buf,
                            v: v_buf,
                            o: o_buf,
                            scores,
                            ..
                        } = &mut *sc;
                        o_buf.resize(s_q * d, 0.0);
                        scores.resize(4 * s_kv, 0.0);
                        for hq in 0..h_q {
                            let hkv = hq / rep;
                            pack_bshd_head(
                                q,
                                q_buf,
                                bi * q_batch_stride,
                                hq * d,
                                s_q,
                                q_row_stride,
                                d,
                            );
                            pack_bshd_head(
                                k,
                                k_buf,
                                bi * kv_batch_stride,
                                hkv * d,
                                s_kv,
                                kv_row_stride,
                                d,
                            );
                            pack_bshd_head(
                                v,
                                v_buf,
                                bi * kv_batch_stride,
                                hkv * d,
                                s_kv,
                                kv_row_stride,
                                d,
                            );
                            arch.dispatch(FwdHead {
                                q: q_buf,
                                k: k_buf,
                                v: v_buf,
                                o: o_buf,
                                lse: &mut lse_b[hq * s_q..(hq + 1) * s_q],
                                scores,
                                s_q,
                                s_kv,
                                d,
                                is_causal,
                                scale,
                            });
                            unpack_bshd_head(o_buf, o_b, hq * d, s_q, q_row_stride, d);
                        }
                    });
                });
        });
        return;
    }

    let total_bh = batch * h_q;
    let mut o_packed = vec![0.0_f32; total_bh * s_q * d];
    par_install(|| {
        o_packed
            .par_chunks_mut(s_q * d)
            .zip(lse.par_chunks_mut(s_q))
            .enumerate()
            .for_each(|(bh, (o_h, lse_h))| {
                let bi = bh / h_q;
                let hq = bh % h_q;
                let hkv = hq / rep;
                ATTN_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    let AttnScratch {
                        q: q_buf,
                        k: k_buf,
                        v: v_buf,
                        scores,
                        ..
                    } = &mut *sc;
                    pack_bshd_head(q, q_buf, bi * q_batch_stride, hq * d, s_q, q_row_stride, d);
                    pack_bshd_head(
                        k,
                        k_buf,
                        bi * kv_batch_stride,
                        hkv * d,
                        s_kv,
                        kv_row_stride,
                        d,
                    );
                    pack_bshd_head(
                        v,
                        v_buf,
                        bi * kv_batch_stride,
                        hkv * d,
                        s_kv,
                        kv_row_stride,
                        d,
                    );
                    scores.resize(4 * s_kv, 0.0);
                    arch.dispatch(FwdHead {
                        q: q_buf,
                        k: k_buf,
                        v: v_buf,
                        o: o_h,
                        lse: lse_h,
                        scores,
                        s_q,
                        s_kv,
                        d,
                        is_causal,
                        scale,
                    });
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
                    unpack_bshd_head(src_h, o_b, hq * d, s_q, q_row_stride, d);
                }
            });
    });
}

/// Single-pass joint backward Scaled Dot-Product Attention directly on `[B, S, H, D]` layout for
/// MHA (`h_q == h_kv`), computing `dQ`, `dK`, and `dV` together in one L1-cache-resident pass.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_bshd_bwd_f32(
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
    if batch == 0 || heads == 0 || s_q == 0 || s_kv == 0 || d == 0 {
        return;
    }
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    if s_q <= crate::attention_amx::AMX_MAX_SEQ
        && s_kv <= crate::attention_amx::AMX_MAX_SEQ
        && s_q.saturating_mul(s_kv).saturating_mul(d) >= crate::attention_amx::AMX_MIN_WORK
    {
        crate::attention_amx::sdpa_bshd_bwd_amx_f32(
            q, k, v, o, d_o, lse, dq, dk, dv, batch, heads, s_q, s_kv, d, is_causal, scale,
        );
        return;
    }
    sdpa_bshd_bwd_neon_f32(
        q, k, v, o, d_o, lse, dq, dk, dv, batch, heads, s_q, s_kv, d, is_causal, scale,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_bshd_bwd_neon_f32(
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
                    ATTN_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        let AttnScratch {
                            q: q_buf,
                            k: k_buf,
                            v: v_buf,
                            o: o_buf,
                            d_o: do_buf,
                            dq: dq_buf,
                            dk: dk_buf,
                            dv: dv_buf,
                            delta,
                            ..
                        } = &mut *sc;
                        dq_buf.resize(s_q * d, 0.0);
                        dk_buf.resize(s_kv * d, 0.0);
                        dv_buf.resize(s_kv * d, 0.0);
                        delta.resize(s_q, 0.0);
                        for hi in 0..heads {
                            let bh = bi * heads + hi;
                            pack_bshd_head(
                                q,
                                q_buf,
                                bi * q_batch_stride,
                                hi * d,
                                s_q,
                                row_stride,
                                d,
                            );
                            pack_bshd_head(
                                k,
                                k_buf,
                                bi * kv_batch_stride,
                                hi * d,
                                s_kv,
                                row_stride,
                                d,
                            );
                            pack_bshd_head(
                                v,
                                v_buf,
                                bi * kv_batch_stride,
                                hi * d,
                                s_kv,
                                row_stride,
                                d,
                            );
                            pack_bshd_head(
                                o,
                                o_buf,
                                bi * q_batch_stride,
                                hi * d,
                                s_q,
                                row_stride,
                                d,
                            );
                            pack_bshd_head(
                                d_o,
                                do_buf,
                                bi * q_batch_stride,
                                hi * d,
                                s_q,
                                row_stride,
                                d,
                            );
                            arch.dispatch(BwdHead {
                                q: q_buf,
                                k: k_buf,
                                v: v_buf,
                                o: o_buf,
                                d_o: do_buf,
                                lse: &lse[bh * s_q..(bh + 1) * s_q],
                                dq: dq_buf,
                                dk: dk_buf,
                                dv: dv_buf,
                                delta,
                                s_q,
                                s_kv,
                                d,
                                is_causal,
                                scale,
                            });
                            unpack_bshd_head(dq_buf, dq_b, hi * d, s_q, row_stride, d);
                            unpack_bshd_head(dk_buf, dk_b, hi * d, s_kv, row_stride, d);
                            unpack_bshd_head(dv_buf, dv_b, hi * d, s_kv, row_stride, d);
                        }
                    });
                });
        });
        return;
    }

    let total_bh = batch * heads;
    let mut dq_packed = vec![0.0_f32; total_bh * s_q * d];
    let mut dk_packed = vec![0.0_f32; total_bh * s_kv * d];
    let mut dv_packed = vec![0.0_f32; total_bh * s_kv * d];

    par_install(|| {
        dq_packed
            .par_chunks_mut(s_q * d)
            .zip(dk_packed.par_chunks_mut(s_kv * d))
            .zip(dv_packed.par_chunks_mut(s_kv * d))
            .enumerate()
            .for_each(|(bh, ((dq_h, dk_h), dv_h))| {
                let bi = bh / heads;
                let hi = bh % heads;
                ATTN_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    let AttnScratch {
                        q: q_buf,
                        k: k_buf,
                        v: v_buf,
                        o: o_buf,
                        d_o: do_buf,
                        delta,
                        ..
                    } = &mut *sc;
                    pack_bshd_head(q, q_buf, bi * q_batch_stride, hi * d, s_q, row_stride, d);
                    pack_bshd_head(k, k_buf, bi * kv_batch_stride, hi * d, s_kv, row_stride, d);
                    pack_bshd_head(v, v_buf, bi * kv_batch_stride, hi * d, s_kv, row_stride, d);
                    pack_bshd_head(o, o_buf, bi * q_batch_stride, hi * d, s_q, row_stride, d);
                    pack_bshd_head(d_o, do_buf, bi * q_batch_stride, hi * d, s_q, row_stride, d);
                    delta.resize(s_q, 0.0);
                    arch.dispatch(BwdHead {
                        q: q_buf,
                        k: k_buf,
                        v: v_buf,
                        o: o_buf,
                        d_o: do_buf,
                        lse: &lse[bh * s_q..(bh + 1) * s_q],
                        dq: dq_h,
                        dk: dk_h,
                        dv: dv_h,
                        delta,
                        s_q,
                        s_kv,
                        d,
                        is_causal,
                        scale,
                    });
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
                    unpack_bshd_head(
                        &dq_packed[bh * s_q * d..(bh + 1) * s_q * d],
                        dq_b,
                        hi * d,
                        s_q,
                        row_stride,
                        d,
                    );
                    unpack_bshd_head(
                        &dk_packed[bh * s_kv * d..(bh + 1) * s_kv * d],
                        dk_b,
                        hi * d,
                        s_kv,
                        row_stride,
                        d,
                    );
                    unpack_bshd_head(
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
