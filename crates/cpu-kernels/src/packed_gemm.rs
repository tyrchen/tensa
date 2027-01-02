//! Cache-friendly packed `4×8` outer-product GEMM microkernels with fused epilogue activations
//! (`clade:DES-605`).
//!
//! Packing `W[out_dim, in_dim]` into 8-wide panels `[ceil(out_dim / 8), in_dim, 8]` allows the
//! inner `k` loop to stream two contiguous `v128` vectors per step and broadcast 4 input scalars
//! into 8 `v128` accumulators (`4×8` outer product) — eliminating horizontal lane reductions and
//! cutting weight loads in half compared to `dot4x4`.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, f32x4_add, f32x4_max, f32x4_min, f32x4_splat};

#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
use pulp::{Arch, Simd, WithSimd};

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

/// Packs column-major / transposed weights `w_in_out[in_dim, out_dim]` directly into 8-wide
/// panels `[ceil(out_dim / 8), in_dim, 8]` in a single pass with zero intermediate transpose
/// buffer (cuts `ConvTranspose1d` / `ConvTranspose2d` scratch memory and packing traffic in half).
#[inline]
pub fn pack_rhs_transposed_f32(w_in_out: &[f32], in_dim: usize, out_dim: usize, dst: &mut [f32]) {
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
            for k in 0..in_dim {
                let src = &w_in_out[k * out_dim + r0..k * out_dim + r0 + 8];
                p_dst[k * 8..k * 8 + 8].copy_from_slice(src);
            }
        } else {
            p_dst.fill(0.0);
            for k in 0..in_dim {
                let src = &w_in_out[k * out_dim + r0..k * out_dim + r0 + nr];
                p_dst[k * 8..k * 8 + nr].copy_from_slice(src);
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
    let panels = out_dim.div_ceil(8);
    linear_batch_packed_panel_range(
        x, x_stride, t_len, in_dim, w_packed, out_dim, 0, panels, bias, out, accumulate, act,
    );
}

/// Sharded 4×8 outer-product SIMD GEMM operating on output panels `[panel_start..panel_end)`
/// (output rows `[panel_start * 8 .. (panel_end * 8).min(out_dim))`), enabling lock-free
/// multithreading across `rayon` or WebAssembly Worker threads without duplicating GEMM kernels.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn linear_batch_packed_panel_range(
    x: &[f32],
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w_packed: &[f32],
    out_dim: usize,
    panel_start: usize,
    panel_end: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
    act: EpilogueAct,
) {
    let panels = out_dim.div_ceil(8);
    let p_end = panel_end.min(panels);
    if t_len == 0 || out_dim == 0 || in_dim == 0 || panel_start >= p_end {
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let panel_stride = in_dim * 8;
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

        const KC: usize = 256;
        for p in panel_start..p_end {
            let r0 = p * 8;
            let nr = (out_dim - r0).min(8);
            let w_panel = &w_packed[p * panel_stride..(p + 1) * panel_stride];
            let mut b_arr = [0.0f32; 8];
            if let Some(bs) = bias {
                b_arr[..nr].copy_from_slice(&bs[r0..r0 + nr]);
            }
            let b_lo = f32x4(b_arr[0], b_arr[1], b_arr[2], b_arr[3]);
            let b_hi = f32x4(b_arr[4], b_arr[5], b_arr[6], b_arr[7]);
            let (w_chunks, _) = w_panel.as_chunks::<8>();

            // Cache-block K in KC=256 chunks (256*8*4B = 8 KiB panel stays L1-resident across all
            // tokens)
            let mut k0 = 0usize;
            while k0 < in_dim {
                let k1 = (k0 + KC).min(in_dim);
                let is_first = k0 == 0;
                let is_last = k1 == in_dim;
                let w_sub = &w_chunks[k0..k1];
                let init_lo = if is_first { b_lo } else { zero };
                let init_hi = if is_first { b_hi } else { zero };
                let acc_this = accumulate || !is_first;

                let mut t = 0usize;
                while t + 4 <= t_len {
                    let x0 = &x[t * x_stride + k0..t * x_stride + k1];
                    let x1 = &x[(t + 1) * x_stride + k0..(t + 1) * x_stride + k1];
                    let x2 = &x[(t + 2) * x_stride + k0..(t + 2) * x_stride + k1];
                    let x3 = &x[(t + 3) * x_stride + k0..(t + 3) * x_stride + k1];

                    let mut c0_lo = init_lo;
                    let mut c0_hi = init_hi;
                    let mut c1_lo = init_lo;
                    let mut c1_hi = init_hi;
                    let mut c2_lo = init_lo;
                    let mut c2_hi = init_hi;
                    let mut c3_lo = init_lo;
                    let mut c3_hi = init_hi;

                    for (wp, (((&s0, &s1), &s2), &s3)) in
                        w_sub.iter().zip(x0.iter().zip(x1).zip(x2).zip(x3))
                    {
                        let wl = f32x4(wp[0], wp[1], wp[2], wp[3]);
                        let wh = f32x4(wp[4], wp[5], wp[6], wp[7]);
                        let vx0 = f32x4_splat(s0);
                        let vx1 = f32x4_splat(s1);
                        let vx2 = f32x4_splat(s2);
                        let vx3 = f32x4_splat(s3);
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
                            if acc_this {
                                vlo = f32x4_add(vlo, f32x4(dst[0], dst[1], dst[2], dst[3]));
                                vhi = f32x4_add(vhi, f32x4(dst[4], dst[5], dst[6], dst[7]));
                            }
                            if is_last {
                                vlo = apply_v4(vlo);
                                vhi = apply_v4(vhi);
                            }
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
                                let val = if acc_this {
                                    dst[lane] + tmp[lane]
                                } else {
                                    tmp[lane]
                                };
                                dst[lane] = if is_last {
                                    apply_linear_epilogue_scalar(val, act)
                                } else {
                                    val
                                };
                            }
                        }
                    }
                    t += 4;
                }

                while t < t_len {
                    let xt = &x[t * x_stride + k0..t * x_stride + k1];
                    let mut c_lo = init_lo;
                    let mut c_hi = init_hi;
                    for (wp, &s) in w_sub.iter().zip(xt.iter()) {
                        let vx = f32x4_splat(s);
                        c_lo = fma_x4(vx, f32x4(wp[0], wp[1], wp[2], wp[3]), c_lo);
                        c_hi = fma_x4(vx, f32x4(wp[4], wp[5], wp[6], wp[7]), c_hi);
                    }
                    let dst = &mut out[t * out_dim + r0..t * out_dim + r0 + nr];
                    if nr == 8 {
                        if acc_this {
                            c_lo = f32x4_add(c_lo, f32x4(dst[0], dst[1], dst[2], dst[3]));
                            c_hi = f32x4_add(c_hi, f32x4(dst[4], dst[5], dst[6], dst[7]));
                        }
                        if is_last {
                            c_lo = apply_v4(c_lo);
                            c_hi = apply_v4(c_hi);
                        }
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
                            let val = if acc_this {
                                dst[lane] + tmp[lane]
                            } else {
                                tmp[lane]
                            };
                            dst[lane] = if is_last {
                                apply_linear_epilogue_scalar(val, act)
                            } else {
                                val
                            };
                        }
                    }
                    t += 1;
                }
                k0 = k1;
            }
        }
    }

    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        struct PackedGemmPulp<'a> {
            x: &'a [f32],
            x_stride: usize,
            t_len: usize,
            in_dim: usize,
            w_packed: &'a [f32],
            out_dim: usize,
            panel_start: usize,
            p_end: usize,
            bias: Option<&'a [f32]>,
            out: &'a mut [f32],
            accumulate: bool,
            act: EpilogueAct,
        }
        impl WithSimd for PackedGemmPulp<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                let panel_stride = self.in_dim * 8;
                for p in self.panel_start..self.p_end {
                    let r0 = p * 8;
                    let nr = (self.out_dim - r0).min(8);
                    let w_panel = &self.w_packed[p * panel_stride..(p + 1) * panel_stride];
                    let mut b_arr = [0.0f32; 8];
                    if let Some(bs) = self.bias {
                        b_arr[..nr].copy_from_slice(&bs[r0..r0 + nr]);
                    }
                    let (w_chunks, _) = w_panel.as_chunks::<8>();

                    let mut t = 0usize;
                    while t + 4 <= self.t_len {
                        let x0 = &self.x[t * self.x_stride..t * self.x_stride + self.in_dim];
                        let x1 =
                            &self.x[(t + 1) * self.x_stride..(t + 1) * self.x_stride + self.in_dim];
                        let x2 =
                            &self.x[(t + 2) * self.x_stride..(t + 2) * self.x_stride + self.in_dim];
                        let x3 =
                            &self.x[(t + 3) * self.x_stride..(t + 3) * self.x_stride + self.in_dim];
                        let (mut acc0, mut acc1, mut acc2, mut acc3) = (b_arr, b_arr, b_arr, b_arr);
                        let (a0s, a0t) = S::as_mut_simd_f32s(&mut acc0);
                        let (a1s, a1t) = S::as_mut_simd_f32s(&mut acc1);
                        let (a2s, a2t) = S::as_mut_simd_f32s(&mut acc2);
                        let (a3s, a3t) = S::as_mut_simd_f32s(&mut acc3);

                        for (wp, (((&s0, &s1), &s2), &s3)) in
                            w_chunks.iter().zip(x0.iter().zip(x1).zip(x2).zip(x3))
                        {
                            let (ws, wt) = S::as_simd_f32s(wp);
                            let v0 = simd.splat_f32s(s0);
                            let v1 = simd.splat_f32s(s1);
                            let v2 = simd.splat_f32s(s2);
                            let v3 = simd.splat_f32s(s3);
                            for i in 0..ws.len() {
                                let wv = ws[i];
                                a0s[i] = simd.mul_add_f32s(v0, wv, a0s[i]);
                                a1s[i] = simd.mul_add_f32s(v1, wv, a1s[i]);
                                a2s[i] = simd.mul_add_f32s(v2, wv, a2s[i]);
                                a3s[i] = simd.mul_add_f32s(v3, wv, a3s[i]);
                            }
                            for i in 0..wt.len() {
                                let wv = wt[i];
                                a0t[i] = s0.mul_add(wv, a0t[i]);
                                a1t[i] = s1.mul_add(wv, a1t[i]);
                                a2t[i] = s2.mul_add(wv, a2t[i]);
                                a3t[i] = s3.mul_add(wv, a3t[i]);
                            }
                        }

                        for (dt, row_acc) in [acc0, acc1, acc2, acc3].iter().enumerate() {
                            let dst = &mut self.out
                                [(t + dt) * self.out_dim + r0..(t + dt) * self.out_dim + r0 + nr];
                            for lane in 0..nr {
                                let val = if self.accumulate {
                                    dst[lane] + row_acc[lane]
                                } else {
                                    row_acc[lane]
                                };
                                dst[lane] = apply_linear_epilogue_scalar(val, self.act);
                            }
                        }
                        t += 4;
                    }

                    while t < self.t_len {
                        let xt = &self.x[t * self.x_stride..t * self.x_stride + self.in_dim];
                        let mut acc = b_arr;
                        let (as_v, at_v) = S::as_mut_simd_f32s(&mut acc);
                        for (wp, &s) in w_chunks.iter().zip(xt.iter()) {
                            let (ws, wt) = S::as_simd_f32s(wp);
                            let vs = simd.splat_f32s(s);
                            for i in 0..ws.len() {
                                as_v[i] = simd.mul_add_f32s(vs, ws[i], as_v[i]);
                            }
                            for i in 0..wt.len() {
                                at_v[i] = s.mul_add(wt[i], at_v[i]);
                            }
                        }
                        let dst = &mut self.out[t * self.out_dim + r0..t * self.out_dim + r0 + nr];
                        for lane in 0..nr {
                            let val = if self.accumulate {
                                dst[lane] + acc[lane]
                            } else {
                                acc[lane]
                            };
                            dst[lane] = apply_linear_epilogue_scalar(val, self.act);
                        }
                        t += 1;
                    }
                }
            }
        }
        Arch::new().dispatch(PackedGemmPulp {
            x,
            x_stride,
            t_len,
            in_dim,
            w_packed,
            out_dim,
            panel_start,
            p_end,
            bias,
            out,
            accumulate,
            act,
        });
    }

    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(feature = "pulp", not(target_arch = "wasm32"))
    )))]
    {
        let panel_stride = in_dim * 8;
        for p in panel_start..p_end {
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
    if matches!(act, EpilogueAct::Silu | EpilogueAct::GeluExact) {
        let r_start = panel_start * 8;
        let r_end = (p_end * 8).min(out_dim);
        if r_start == 0 && r_end == out_dim {
            match act {
                EpilogueAct::Silu => silu_inplace(&mut out[..t_len * out_dim]),
                EpilogueAct::GeluExact => gelu_exact_inplace(&mut out[..t_len * out_dim]),
                _ => {}
            }
        } else {
            for t in 0..t_len {
                let seg = &mut out[t * out_dim + r_start..t * out_dim + r_end];
                match act {
                    EpilogueAct::Silu => silu_inplace(seg),
                    EpilogueAct::GeluExact => gelu_exact_inplace(seg),
                    _ => {}
                }
            }
        }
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
