//! Cache-friendly packed `4×8` outer-product GEMM microkernels with fused epilogue activations
//! (`clade:DES-605`).
//!
//! Packing `W[out_dim, in_dim]` into 8-wide panels `[ceil(out_dim / 8), in_dim, 8]` allows the
//! inner `k` loop to stream two contiguous `v128` vectors per step and broadcast 4 input scalars
//! into 8 `v128` accumulators (`4×8` outer product) — eliminating horizontal lane reductions and
//! cutting weight loads in half compared to `dot4x4`.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_add, f32x4_max, f32x4_min, f32x4_splat};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::{fma_x4, store_v4};
use crate::simd_act::{gelu_exact_inplace, silu_inplace};

/// Fused elementwise activation applied during GEMM / Conv1d / Conv2d tile writeback in L1
/// registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpilogueAct {
    /// Identity (no activation).
    #[default]
    None,
    /// `max(x, 0.0)`.
    Relu,
    /// `clamp(x, 0.0, 6.0)`.
    Relu6,
    /// `x * clamp(x + 3.0, 0.0, 6.0) / 6.0` (PP-OCRv5 / MobileNetV3 / MobileNetV4).
    HardSwish,
    /// `x / (1 + exp(-x))` (YOLOX / SwiGLU / Modern CNNs).
    Silu,
    /// Exact erf-based `0.5 * x * (1 + erf(x / sqrt(2)))` (Whisper / BERT / DINOv2).
    GeluExact,
}

#[inline(always)]
pub(crate) fn apply_linear_epilogue_scalar(v: f32, act: EpilogueAct) -> f32 {
    match act {
        EpilogueAct::Relu => v.max(0.0),
        EpilogueAct::Relu6 => v.clamp(0.0, 6.0),
        EpilogueAct::HardSwish => v * (v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0),
        EpilogueAct::None | EpilogueAct::Silu | EpilogueAct::GeluExact => v,
    }
}

/// Returns the required `f32` buffer length for [`pack_rhs_f32`].
#[inline]
#[must_use]
pub const fn packed_rhs_len(out_dim: usize, in_dim: usize) -> usize {
    out_dim.div_ceil(8) * 8 * in_dim
}

/// Packs row-major weights `w[out_dim, in_dim]` into 8-wide column panels `[ceil(out_dim / 8),
/// in_dim, 8]` for [`linear_batch_packed`].
#[inline]
pub fn pack_rhs_f32(w: &[f32], out_dim: usize, in_dim: usize, dst: &mut [f32]) {
    if out_dim == 0 || in_dim == 0 {
        return;
    }
    let panels = out_dim.div_ceil(8);
    let panel_stride = in_dim * 8;
    for p in 0..panels {
        let r0 = p * 8;
        let nr = (out_dim - r0).min(8);
        let p_dst = &mut dst[p * panel_stride..(p + 1) * panel_stride];
        if nr == 8 {
            let w0 = &w[r0 * in_dim..(r0 + 1) * in_dim];
            let w1 = &w[(r0 + 1) * in_dim..(r0 + 2) * in_dim];
            let w2 = &w[(r0 + 2) * in_dim..(r0 + 3) * in_dim];
            let w3 = &w[(r0 + 3) * in_dim..(r0 + 4) * in_dim];
            let w4 = &w[(r0 + 4) * in_dim..(r0 + 5) * in_dim];
            let w5 = &w[(r0 + 5) * in_dim..(r0 + 6) * in_dim];
            let w6 = &w[(r0 + 6) * in_dim..(r0 + 7) * in_dim];
            let w7 = &w[(r0 + 7) * in_dim..(r0 + 8) * in_dim];
            for k in 0..in_dim {
                let off = k * 8;
                p_dst[off] = w0[k];
                p_dst[off + 1] = w1[k];
                p_dst[off + 2] = w2[k];
                p_dst[off + 3] = w3[k];
                p_dst[off + 4] = w4[k];
                p_dst[off + 5] = w5[k];
                p_dst[off + 6] = w6[k];
                p_dst[off + 7] = w7[k];
            }
        } else {
            p_dst.fill(0.0);
            for lane in 0..nr {
                let row = &w[(r0 + lane) * in_dim..(r0 + lane + 1) * in_dim];
                for k in 0..in_dim {
                    p_dst[k * 8 + lane] = row[k];
                }
            }
        }
    }
}

/// 4×8 outer-product SIMD GEMM with pre-packed RHS panels and fused epilogue activation:
/// `out[t, r] = act((accumulate ? out[t, r] : 0) + dot(x[t], w[r]) + bias[r])`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch_packed(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w_packed: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
    act: EpilogueAct,
) {
    if t_len == 0 || out_dim == 0 || in_dim == 0 {
        return;
    }
    let panels = out_dim.div_ceil(8);
    let panel_stride = in_dim * 8;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let zero = f32x4_splat(0.0);
        let three = f32x4_splat(3.0);
        let six = f32x4_splat(6.0);
        let inv6 = f32x4_splat(1.0 / 6.0);
        let apply_v4 = |v: core::arch::wasm32::v128| -> core::arch::wasm32::v128 {
            match act {
                EpilogueAct::Relu => f32x4_max(v, zero),
                EpilogueAct::Relu6 => f32x4_min(f32x4_max(v, zero), six),
                EpilogueAct::HardSwish => core::arch::wasm32::f32x4_mul(
                    core::arch::wasm32::f32x4_mul(
                        v,
                        f32x4_min(f32x4_max(f32x4_add(v, three), zero), six),
                    ),
                    inv6,
                ),
                EpilogueAct::None | EpilogueAct::Silu | EpilogueAct::GeluExact => v,
            }
        };

        let mut p = 0usize;
        while p < panels {
            let r0 = p * 8;
            let nr = (out_dim - r0).min(8);
            let w_panel = &w_packed[p * panel_stride..(p + 1) * panel_stride];
            let mut b_arr = [0.0f32; 8];
            if let Some(bs) = bias {
                b_arr[..nr].copy_from_slice(&bs[r0..r0 + nr]);
            }
            let b_lo = f32x4(b_arr[0], b_arr[1], b_arr[2], b_arr[3]);
            let b_hi = f32x4(b_arr[4], b_arr[5], b_arr[6], b_arr[7]);

            let mut t = 0usize;
            while t + 4 <= t_len {
                let x0 = &x[t * x_stride..t * x_stride + in_dim];
                let x1 = &x[(t + 1) * x_stride..(t + 1) * x_stride + in_dim];
                let x2 = &x[(t + 2) * x_stride..(t + 2) * x_stride + in_dim];
                let x3 = &x[(t + 3) * x_stride..(t + 3) * x_stride + in_dim];

                let mut c0_lo = b_lo;
                let mut c0_hi = b_hi;
                let mut c1_lo = b_lo;
                let mut c1_hi = b_hi;
                let mut c2_lo = b_lo;
                let mut c2_hi = b_hi;
                let mut c3_lo = b_lo;
                let mut c3_hi = b_hi;

                let (w_chunks, _) = w_panel.as_chunks::<8>();
                for (k, wp) in w_chunks.iter().enumerate() {
                    let wl = f32x4(wp[0], wp[1], wp[2], wp[3]);
                    let wh = f32x4(wp[4], wp[5], wp[6], wp[7]);
                    let vx0 = f32x4_splat(x0[k]);
                    let vx1 = f32x4_splat(x1[k]);
                    let vx2 = f32x4_splat(x2[k]);
                    let vx3 = f32x4_splat(x3[k]);
                    c0_lo = fma_x4(vx0, wl, c0_lo);
                    c0_hi = fma_x4(vx0, wh, c0_hi);
                    c1_lo = fma_x4(vx1, wl, c1_lo);
                    c1_hi = fma_x4(vx1, wh, c1_hi);
                    c2_lo = fma_x4(vx2, wl, c2_lo);
                    c2_hi = fma_x4(vx2, wh, c2_hi);
                    c3_lo = fma_x4(vx3, wl, c3_lo);
                    c3_hi = fma_x4(vx3, wh, c3_hi);
                }

                let rows = [
                    (c0_lo, c0_hi),
                    (c1_lo, c1_hi),
                    (c2_lo, c2_hi),
                    (c3_lo, c3_hi),
                ];
                for (dt, (mut vlo, mut vhi)) in rows.into_iter().enumerate() {
                    let dst = &mut out[(t + dt) * out_dim + r0..(t + dt) * out_dim + r0 + nr];
                    if nr == 8 {
                        if accumulate {
                            vlo = f32x4_add(vlo, f32x4(dst[0], dst[1], dst[2], dst[3]));
                            vhi = f32x4_add(vhi, f32x4(dst[4], dst[5], dst[6], dst[7]));
                        }
                        vlo = apply_v4(vlo);
                        vhi = apply_v4(vhi);
                        let (lo_dst, hi_dst) = dst.split_at_mut(4);
                        if let Ok(a) = <&mut [f32; 4]>::try_from(lo_dst) {
                            store_v4(a, vlo);
                        }
                        if let Ok(b) = <&mut [f32; 4]>::try_from(hi_dst) {
                            store_v4(b, vhi);
                        }
                    } else {
                        let mut tmp = [0.0f32; 8];
                        let (lo_t, hi_t) = tmp.split_at_mut(4);
                        if let Ok(a) = <&mut [f32; 4]>::try_from(lo_t) {
                            store_v4(a, vlo);
                        }
                        if let Ok(b) = <&mut [f32; 4]>::try_from(hi_t) {
                            store_v4(b, vhi);
                        }
                        for lane in 0..nr {
                            let val = if accumulate {
                                dst[lane] + tmp[lane]
                            } else {
                                tmp[lane]
                            };
                            dst[lane] = apply_linear_epilogue_scalar(val, act);
                        }
                    }
                }
                t += 4;
            }

            while t < t_len {
                let xt = &x[t * x_stride..t * x_stride + in_dim];
                let mut c_lo = b_lo;
                let mut c_hi = b_hi;
                let (w_chunks, _) = w_panel.as_chunks::<8>();
                for (k, wp) in w_chunks.iter().enumerate() {
                    let vx = f32x4_splat(xt[k]);
                    c_lo = fma_x4(vx, f32x4(wp[0], wp[1], wp[2], wp[3]), c_lo);
                    c_hi = fma_x4(vx, f32x4(wp[4], wp[5], wp[6], wp[7]), c_hi);
                }
                let dst = &mut out[t * out_dim + r0..t * out_dim + r0 + nr];
                if nr == 8 {
                    if accumulate {
                        c_lo = f32x4_add(c_lo, f32x4(dst[0], dst[1], dst[2], dst[3]));
                        c_hi = f32x4_add(c_hi, f32x4(dst[4], dst[5], dst[6], dst[7]));
                    }
                    c_lo = apply_v4(c_lo);
                    c_hi = apply_v4(c_hi);
                    let (lo_dst, hi_dst) = dst.split_at_mut(4);
                    if let Ok(a) = <&mut [f32; 4]>::try_from(lo_dst) {
                        store_v4(a, c_lo);
                    }
                    if let Ok(b) = <&mut [f32; 4]>::try_from(hi_dst) {
                        store_v4(b, c_hi);
                    }
                } else {
                    let mut tmp = [0.0f32; 8];
                    let (lo_t, hi_t) = tmp.split_at_mut(4);
                    if let Ok(a) = <&mut [f32; 4]>::try_from(lo_t) {
                        store_v4(a, c_lo);
                    }
                    if let Ok(b) = <&mut [f32; 4]>::try_from(hi_t) {
                        store_v4(b, c_hi);
                    }
                    for lane in 0..nr {
                        let val = if accumulate {
                            dst[lane] + tmp[lane]
                        } else {
                            tmp[lane]
                        };
                        dst[lane] = apply_linear_epilogue_scalar(val, act);
                    }
                }
                t += 1;
            }
            p += 1;
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for p in 0..panels {
            let r0 = p * 8;
            let nr = (out_dim - r0).min(8);
            let w_panel = &w_packed[p * panel_stride..(p + 1) * panel_stride];
            let mut b_arr = [0.0f32; 8];
            if let Some(bs) = bias {
                b_arr[..nr].copy_from_slice(&bs[r0..r0 + nr]);
            }

            let mut t = 0usize;
            while t + 4 <= t_len {
                let x0 = &x[t * x_stride..t * x_stride + in_dim];
                let x1 = &x[(t + 1) * x_stride..(t + 1) * x_stride + in_dim];
                let x2 = &x[(t + 2) * x_stride..(t + 2) * x_stride + in_dim];
                let x3 = &x[(t + 3) * x_stride..(t + 3) * x_stride + in_dim];
                let mut acc = [b_arr; 4];

                for k in 0..in_dim {
                    let wp = &w_panel[k * 8..k * 8 + 8];
                    let v0 = x0[k];
                    let v1 = x1[k];
                    let v2 = x2[k];
                    let v3 = x3[k];
                    for lane in 0..8 {
                        let wv = wp[lane];
                        acc[0][lane] = v0.mul_add(wv, acc[0][lane]);
                        acc[1][lane] = v1.mul_add(wv, acc[1][lane]);
                        acc[2][lane] = v2.mul_add(wv, acc[2][lane]);
                        acc[3][lane] = v3.mul_add(wv, acc[3][lane]);
                    }
                }

                for (dt, row_acc) in acc.iter().enumerate() {
                    let dst = &mut out[(t + dt) * out_dim + r0..(t + dt) * out_dim + r0 + nr];
                    for lane in 0..nr {
                        let val = if accumulate {
                            dst[lane] + row_acc[lane]
                        } else {
                            row_acc[lane]
                        };
                        dst[lane] = apply_linear_epilogue_scalar(val, act);
                    }
                }
                t += 4;
            }

            while t < t_len {
                let xt = &x[t * x_stride..t * x_stride + in_dim];
                let mut acc = b_arr;
                for k in 0..in_dim {
                    let wp = &w_panel[k * 8..k * 8 + 8];
                    let xv = xt[k];
                    for lane in 0..8 {
                        acc[lane] = xv.mul_add(wp[lane], acc[lane]);
                    }
                }
                let dst = &mut out[t * out_dim + r0..t * out_dim + r0 + nr];
                for lane in 0..nr {
                    let val = if accumulate {
                        dst[lane] + acc[lane]
                    } else {
                        acc[lane]
                    };
                    dst[lane] = apply_linear_epilogue_scalar(val, act);
                }
                t += 1;
            }
        }
    }

    // Vectorized L1-resident SIMD128 pass for nonlinear epilogues (zero register spills in GEMM)
    match act {
        EpilogueAct::Silu => silu_inplace(&mut out[..t_len * out_dim]),
        EpilogueAct::GeluExact => gelu_exact_inplace(&mut out[..t_len * out_dim]),
        EpilogueAct::None | EpilogueAct::Relu | EpilogueAct::Relu6 | EpilogueAct::HardSwish => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::linear_batch;

    #[test]
    fn packed_4x8_gemm_matches_linear_batch_and_epilogues() {
        let (t_len, in_dim, out_dim) = (11, 29, 19);
        let x: Vec<f32> = (0..t_len * in_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.2)
            .collect();
        let b: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.1 - 0.5).collect();

        let mut packed = vec![0.0f32; packed_rhs_len(out_dim, in_dim)];
        pack_rhs_f32(&w, out_dim, in_dim, &mut packed);

        let mut ref_out = vec![0.0f32; t_len * out_dim];
        linear_batch(
            &x,
            in_dim,
            t_len,
            in_dim,
            &w,
            out_dim,
            Some(&b),
            &mut ref_out,
            false,
        );

        let mut got = vec![0.0f32; t_len * out_dim];
        linear_batch_packed(
            &x,
            in_dim,
            t_len,
            in_dim,
            &packed,
            out_dim,
            Some(&b),
            &mut got,
            false,
            EpilogueAct::None,
        );
        for (&g, &r) in got.iter().zip(&ref_out) {
            assert!((g - r).abs() < 1e-4, "packed mismatch: {g} vs {r}");
        }

        let mut got_relu6 = vec![0.0f32; t_len * out_dim];
        linear_batch_packed(
            &x,
            in_dim,
            t_len,
            in_dim,
            &packed,
            out_dim,
            Some(&b),
            &mut got_relu6,
            false,
            EpilogueAct::Relu6,
        );
        for (&g, &r) in got_relu6.iter().zip(&ref_out) {
            assert!((g - r.clamp(0.0, 6.0)).abs() < 1e-4);
        }
    }
}
