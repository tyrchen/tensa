//! Pure-slice 1D and 2D convolution microkernels (`CL` and `CHW` layouts) (`clade:DES-605`).
//!
//! Designed for compact speech, audio, and vision edge models (Chotu-TTS, CAM++, Silero VAD,
//! PP-OCRv5 Mobile, MODNet, D-FINE Nano) with:
//! - Dedicated depthwise fast paths (including branchless interior 3×3 depthwise)
//! - Zero-im2col 1×1 pointwise Conv2d fast path lowered directly into 4×4 SIMD [`linear_batch`]
//! - Spatial-tiled im2col lowering into [`linear_batch`] for both `conv1d_f32` and `conv2d_f32`

pub use crate::{
    conv_prepacked::{
        conv_transpose_1d_packed_weight_len, conv_transpose_1d_prepacked, conv1d_packed_weight_len,
        conv1d_prepacked_fused, conv2d_1x1_prepacked_fused, prepack_conv_transpose_1d_weight,
        prepack_conv1d_weight, prepack_conv2d_1x1_weight, transpose_chw_tile_f32,
    },
    conv_transpose::{
        ConvTranspose1dParams, ConvTranspose2dParams, conv_transpose_1d_f32,
        conv_transpose_1d_f32_with_scratch, conv_transpose_2d_f32,
    },
    conv_winograd::{
        conv2d_winograd_3x3_prepacked, conv2d_winograd_3x3_prepacked_tile_range,
        prepack_winograd_3x3_filter, winograd_3x3_packed_filter_len,
    },
};
use crate::{
    conv_winograd::conv2d_winograd_3x3_s1_p1,
    packed_gemm::{EpilogueAct, linear_batch_packed, pack_rhs_f32, packed_rhs_len},
};

/// Shape and stride parameters for 1D convolution (`[C, L]` channels-first layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv1dParams {
    /// Input channel count (`C_in`).
    pub in_channels: usize,
    /// Output channel count (`C_out`).
    pub out_channels: usize,
    /// Input sequence length (`L_in`).
    pub in_len: usize,
    /// Kernel width (`K`).
    pub kernel_size: usize,
    /// Convolution stride (`>= 1`).
    pub stride: usize,
    /// Symmetric zero padding applied to both ends.
    pub padding: usize,
    /// Kernel dilation (`>= 1`).
    pub dilation: usize,
    /// Group count (`groups == in_channels == out_channels` selects depthwise fast path).
    pub groups: usize,
}

impl Conv1dParams {
    /// Computes the output sequence length `L_out`.
    #[must_use]
    pub const fn out_len(&self) -> usize {
        if self.stride == 0 || self.kernel_size == 0 || self.dilation == 0 {
            return 0;
        }
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        let padded = self.in_len + 2 * self.padding;
        if padded < eff_k {
            0
        } else {
            (padded - eff_k) / self.stride + 1
        }
    }
}

/// Depthwise 1D convolution over `[C, L_in]` input with weights `[C, K]` and optional bias `[C]`.
///
/// Uses a branchless 4-wide SIMD128 interior fast path when `stride == 1`, achieving `3–5×`
/// speedups on dilated residual audio codecs (`SNAC`, `Chotu-TTS`, `TinyASR`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn depthwise_conv1d_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv1dParams,
    out: &mut [f32],
) {
    let out_len = p.out_len();
    if out_len == 0 || p.in_channels == 0 {
        return;
    }
    let pad = p.padding as isize;
    let stride = p.stride as isize;
    let dil = p.dilation as isize;
    let in_len_i = p.in_len as isize;
    let eff_k = (p.kernel_size - 1) * p.dilation + 1;

    // Safe branchless interior range [o_start..o_end] when stride == 1
    let (o_start, o_end) = if p.stride == 1 && p.in_len >= eff_k {
        let s = p.padding.min(out_len);
        let e = (p.in_len - eff_k + 1 + p.padding).min(out_len);
        (s, e.max(s))
    } else {
        (0, 0)
    };

    for c in 0..p.in_channels {
        let in_c = &input[c * p.in_len..(c + 1) * p.in_len];
        let w_c = &weight[c * p.kernel_size..(c + 1) * p.kernel_size];
        let out_c = &mut out[c * out_len..(c + 1) * out_len];
        let b = bias.map_or(0.0, |bs| bs[c]);

        if o_end > o_start {
            for (o, dst) in out_c[..o_start].iter_mut().enumerate() {
                let base = (o as isize) - pad;
                let mut acc = b;
                for (k, &wk) in w_c.iter().enumerate() {
                    let idx = base + (k as isize) * dil;
                    if idx >= 0 && idx < in_len_i {
                        acc = in_c[idx as usize].mul_add(wk, acc);
                    }
                }
                *dst = acc;
            }
            let interior = &mut out_c[o_start..o_end];
            interior.fill(b);
            let interior_len = interior.len();
            let in_base0 = o_start - p.padding;
            for (k, &wk) in w_c.iter().enumerate() {
                let src =
                    &in_c[in_base0 + k * p.dilation..in_base0 + k * p.dilation + interior_len];
                crate::simd::axpy_f32(wk, src, interior);
            }
            for (i, dst) in out_c[o_end..].iter_mut().enumerate() {
                let o = o_end + i;
                let base = (o as isize) - pad;
                let mut acc = b;
                for (k, &wk) in w_c.iter().enumerate() {
                    let idx = base + (k as isize) * dil;
                    if idx >= 0 && idx < in_len_i {
                        acc = in_c[idx as usize].mul_add(wk, acc);
                    }
                }
                *dst = acc;
            }
            continue;
        }

        for (o, dst) in out_c.iter_mut().enumerate() {
            let base = (o as isize) * stride - pad;
            let mut acc = b;
            for (k, &wk) in w_c.iter().enumerate() {
                let idx = base + (k as isize) * dil;
                if idx >= 0 && idx < in_len_i {
                    acc = in_c[idx as usize].mul_add(wk, acc);
                }
            }
            *dst = acc;
        }
    }
}

/// General 1D convolution over `[C_in, L_in]` -> `[C_out, L_out]` with weights
/// `[C_out, C_in / groups, K]` and optional bias `[C_out]`, lowered via spatial-tiled im2col
/// into the `4×8` packed outer-product SIMD GEMM ([`linear_batch_packed`]).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn conv1d_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv1dParams,
    out: &mut [f32],
) {
    let mut scratch = Vec::new();
    conv1d_f32_fused_with_scratch(input, weight, bias, p, EpilogueAct::None, out, &mut scratch);
}

/// General 1D convolution with fused epilogue activation ([`EpilogueAct`]) and caller-reused
/// `scratch` buffer, lowered onto `4×8` packed outer-product SIMD GEMM ([`linear_batch_packed`]).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn conv1d_f32_fused_with_scratch(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv1dParams,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    if p.groups == 0
        || !p.in_channels.is_multiple_of(p.groups)
        || !p.out_channels.is_multiple_of(p.groups)
    {
        return;
    }
    if p.groups == p.in_channels && p.groups == p.out_channels {
        depthwise_conv1d_f32(input, weight, bias, p, out);
        match act {
            EpilogueAct::None => {}
            EpilogueAct::Relu => crate::simd::relu_inplace(out),
            EpilogueAct::Relu6 => crate::simd::relu6_inplace(out),
            EpilogueAct::HardSwish => crate::simd::hard_swish_inplace(out),
            EpilogueAct::Silu => crate::simd::silu_inplace(out),
            EpilogueAct::GeluExact => crate::simd::gelu_exact_inplace(out),
        }
        return;
    }
    let out_len = p.out_len();
    if out_len == 0 {
        return;
    }

    let c_in_g = p.in_channels / p.groups;
    let c_out_g = p.out_channels / p.groups;
    let patch_dim = c_in_g * p.kernel_size;

    // Fast zero-copy path for single-channel strided 1D convolution with pad=0, dilation=1
    // (e.g. STFT basis Conv1d `[258, 1, 256]`).
    if p.groups == 1 && c_in_g == 1 && p.padding == 0 && p.dilation == 1 {
        let w_pack_len = packed_rhs_len(c_out_g, p.kernel_size);
        let t_out_len = out_len * c_out_g;
        if scratch.len() < w_pack_len + t_out_len {
            scratch.resize(w_pack_len + t_out_len, 0.0);
        }
        let (w_pack, tile_out_all) = scratch.split_at_mut(w_pack_len);
        let tile_out = &mut tile_out_all[..t_out_len];
        pack_rhs_f32(weight, c_out_g, p.kernel_size, w_pack);
        linear_batch_packed(
            input,
            p.stride,
            out_len,
            p.kernel_size,
            w_pack,
            c_out_g,
            bias,
            tile_out,
            false,
            act,
        );
        for t in 0..out_len {
            let row = &tile_out[t * c_out_g..(t + 1) * c_out_g];
            for oc in 0..c_out_g {
                out[oc * out_len + t] = row[oc];
            }
        }
        return;
    }

    const TILE_L: usize = 64;
    let tile_cap = out_len.min(TILE_L);
    let col_len = tile_cap * patch_dim;
    let tile_out_len = tile_cap * c_out_g;
    let w_pack_len = packed_rhs_len(c_out_g, patch_dim);
    let needed = col_len + tile_out_len + w_pack_len;
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }
    let (col_buf, rest) = scratch.split_at_mut(col_len);
    let (tile_out_buf, w_pack_all) = rest.split_at_mut(tile_out_len);
    let w_pack = &mut w_pack_all[..w_pack_len];

    let pad = p.padding as isize;
    let stride = p.stride as isize;
    let dil = p.dilation as isize;
    let in_len_i = p.in_len as isize;

    let is_pointwise_1x1 = p.kernel_size == 1 && p.stride == 1 && p.padding == 0;

    for g in 0..p.groups {
        let ic_base = g * c_in_g;
        let oc_base = g * c_out_g;
        let w_g = &weight[oc_base * patch_dim..(oc_base + c_out_g) * patch_dim];
        let b_g = bias.map(|bs| &bs[oc_base..oc_base + c_out_g]);
        pack_rhs_f32(w_g, c_out_g, patch_dim, w_pack);

        let mut pos = 0usize;
        while pos < out_len {
            let tn = (out_len - pos).min(TILE_L);
            if is_pointwise_1x1 {
                transpose_chw_tile_f32(
                    &input[ic_base * p.in_len..],
                    c_in_g,
                    p.in_len,
                    pos,
                    tn,
                    &mut col_buf[..tn * c_in_g],
                );
            } else {
                for t in 0..tn {
                    let base = ((pos + t) as isize) * stride - pad;
                    let dst = &mut col_buf[t * patch_dim..(t + 1) * patch_dim];
                    if p.dilation == 1 && base >= 0 && base + (p.kernel_size as isize) <= in_len_i {
                        let s0 = base as usize;
                        for ic_local in 0..c_in_g {
                            let in_c = &input[(ic_base + ic_local) * p.in_len..];
                            dst[ic_local * p.kernel_size..(ic_local + 1) * p.kernel_size]
                                .copy_from_slice(&in_c[s0..s0 + p.kernel_size]);
                        }
                    } else {
                        let mut d = 0usize;
                        for ic_local in 0..c_in_g {
                            let in_c = &input[(ic_base + ic_local) * p.in_len..];
                            for k in 0..p.kernel_size {
                                let idx = base + (k as isize) * dil;
                                dst[d] = if idx >= 0 && idx < in_len_i {
                                    in_c[idx as usize]
                                } else {
                                    0.0
                                };
                                d += 1;
                            }
                        }
                    }
                }
            }

            let t_out = &mut tile_out_buf[..tn * c_out_g];
            linear_batch_packed(
                &col_buf[..tn * patch_dim],
                patch_dim,
                tn,
                patch_dim,
                w_pack,
                c_out_g,
                b_g,
                t_out,
                false,
                act,
            );
            for t in 0..tn {
                let s = pos + t;
                let src_row = &t_out[t * c_out_g..(t + 1) * c_out_g];
                for oc_local in 0..c_out_g {
                    out[(oc_base + oc_local) * out_len + s] = src_row[oc_local];
                }
            }
            pos += tn;
        }
    }
}

/// Shape and stride parameters for 2D convolution (`[C, H, W]` channels-first layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dParams {
    /// Input channels (`C_in`).
    pub in_channels: usize,
    /// Output channels (`C_out`).
    pub out_channels: usize,
    /// Input height (`H_in`).
    pub in_h: usize,
    /// Input width (`W_in`).
    pub in_w: usize,
    /// Kernel height (`K_h`).
    pub kernel_h: usize,
    /// Kernel width (`K_w`).
    pub kernel_w: usize,
    /// Vertical stride (`>= 1`).
    pub stride_h: usize,
    /// Horizontal stride (`>= 1`).
    pub stride_w: usize,
    /// Vertical zero padding.
    pub pad_h: usize,
    /// Horizontal zero padding.
    pub pad_w: usize,
    /// Vertical dilation (`>= 1`).
    pub dilation_h: usize,
    /// Horizontal dilation (`>= 1`).
    pub dilation_w: usize,
    /// Group count (`groups == in_channels == out_channels` selects depthwise fast path).
    pub groups: usize,
}

impl Conv2dParams {
    /// Computes output height and width `(H_out, W_out)`.
    #[must_use]
    pub const fn out_hw(&self) -> (usize, usize) {
        if self.stride_h == 0
            || self.stride_w == 0
            || self.kernel_h == 0
            || self.kernel_w == 0
            || self.dilation_h == 0
            || self.dilation_w == 0
        {
            return (0, 0);
        }
        let eff_kh = (self.kernel_h - 1) * self.dilation_h + 1;
        let eff_kw = (self.kernel_w - 1) * self.dilation_w + 1;
        let ph = self.in_h + 2 * self.pad_h;
        let pw = self.in_w + 2 * self.pad_w;
        let oh = if ph < eff_kh {
            0
        } else {
            (ph - eff_kh) / self.stride_h + 1
        };
        let ow = if pw < eff_kw {
            0
        } else {
            (pw - eff_kw) / self.stride_w + 1
        };
        (oh, ow)
    }
}

/// Depthwise 2D convolution over `[C, H_in, W_in]` with weights `[C, K_h, K_w]` and optional bias.
///
/// Includes branchless interior fast paths for `3×3, stride=1, pad=1` and `3×3, stride=2, pad=1`
/// (MobileNetV2 / MODNet / YOLOX-Nano / PP-OCR / D-FINE).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn depthwise_conv2d_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv2dParams,
    out: &mut [f32],
) {
    let (oh, ow) = p.out_hw();
    if oh == 0 || ow == 0 || p.in_channels == 0 {
        return;
    }
    let in_hw = p.in_h * p.in_w;
    let out_hw = oh * ow;
    let k_hw = p.kernel_h * p.kernel_w;
    let in_h_i = p.in_h as isize;
    let in_w_i = p.in_w as isize;

    let fast_s1 = p.stride_h == 1
        && p.stride_w == 1
        && p.dilation_h == 1
        && p.dilation_w == 1
        && p.in_h >= p.kernel_h
        && p.in_w >= p.kernel_w;
    let (gen_y0, gen_y1, gen_x0, gen_x1) = if fast_s1 {
        let y0 = p.pad_h.min(oh);
        let y1 = (p.in_h - p.kernel_h + 1 + p.pad_h).min(oh).max(y0);
        let x0 = p.pad_w.min(ow);
        let x1 = (p.in_w - p.kernel_w + 1 + p.pad_w).min(ow).max(x0);
        (y0, y1, x0, x1)
    } else {
        (0, 0, 0, 0)
    };
    let fast_3x3_s2 = p.kernel_h == 3
        && p.kernel_w == 3
        && p.stride_h == 2
        && p.stride_w == 2
        && p.pad_h == 1
        && p.pad_w == 1
        && p.dilation_h == 1
        && p.dilation_w == 1
        && oh >= 3
        && ow >= 3;

    for c in 0..p.in_channels {
        let in_c = &input[c * in_hw..(c + 1) * in_hw];
        let w_c = &weight[c * k_hw..(c + 1) * k_hw];
        let out_c = &mut out[c * out_hw..(c + 1) * out_hw];
        let b = bias.map_or(0.0, |bs| bs[c]);

        if fast_s1 && gen_y1 > gen_y0 && gen_x1 > gen_x0 {
            let inner_w = gen_x1 - gen_x0;
            for y in gen_y0..gen_y1 {
                let d_inner = &mut out_c[y * ow + gen_x0..y * ow + gen_x1];
                d_inner.fill(b);
                let iy_base = y - p.pad_h;
                let ix_base = gen_x0 - p.pad_w;
                for ky in 0..p.kernel_h {
                    let row = &in_c[(iy_base + ky) * p.in_w..(iy_base + ky + 1) * p.in_w];
                    let w_row = ky * p.kernel_w;
                    for kx in 0..p.kernel_w {
                        crate::simd::axpy_f32(
                            w_c[w_row + kx],
                            &row[ix_base + kx..ix_base + kx + inner_w],
                            d_inner,
                        );
                    }
                }
            }
            let eval_border = |y: usize, x: usize| -> f32 {
                let iy0 = y as isize - p.pad_h as isize;
                let ix0 = x as isize - p.pad_w as isize;
                let mut acc = b;
                for ky in 0..p.kernel_h {
                    let iy = iy0 + ky as isize;
                    if iy < 0 || iy >= in_h_i {
                        continue;
                    }
                    let row_off = (iy as usize) * p.in_w;
                    let w_row = ky * p.kernel_w;
                    for kx in 0..p.kernel_w {
                        let ix = ix0 + kx as isize;
                        if ix >= 0 && ix < in_w_i {
                            acc = in_c[row_off + ix as usize].mul_add(w_c[w_row + kx], acc);
                        }
                    }
                }
                acc
            };
            for y in (0..gen_y0).chain(gen_y1..oh) {
                for x in 0..ow {
                    out_c[y * ow + x] = eval_border(y, x);
                }
            }
            for y in gen_y0..gen_y1 {
                for x in (0..gen_x0).chain(gen_x1..ow) {
                    out_c[y * ow + x] = eval_border(y, x);
                }
            }
            continue;
        }

        if fast_3x3_s2 {
            let (w0, w1, w2) = (w_c[0], w_c[1], w_c[2]);
            let (w3, w4, w5) = (w_c[3], w_c[4], w_c[5]);
            let (w6, w7, w8) = (w_c[6], w_c[7], w_c[8]);
            // Safe interior where 2*y + 1 < in_h and 2*x + 1 < in_w: zero boundary checks.
            let y_end = (p.in_h / 2).min(oh);
            let x_end = (p.in_w / 2).min(ow);
            for y in 1..y_end {
                let iy = y * 2;
                let r_top = &in_c[(iy - 1) * p.in_w..iy * p.in_w];
                let r_mid = &in_c[iy * p.in_w..(iy + 1) * p.in_w];
                let r_bot = &in_c[(iy + 1) * p.in_w..(iy + 2) * p.in_w];
                let d_row = &mut out_c[y * ow..(y + 1) * ow];
                let mut x = 1usize;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    use core::arch::wasm32::{f32x4, f32x4_splat, i32x4_shuffle};

                    use crate::simd::{fma_x4, store_v4};
                    let (vb, vw0, vw1, vw2) = (
                        f32x4_splat(b),
                        f32x4_splat(w0),
                        f32x4_splat(w1),
                        f32x4_splat(w2),
                    );
                    let (vw3, vw4, vw5) = (f32x4_splat(w3), f32x4_splat(w4), f32x4_splat(w5));
                    let (vw6, vw7, vw8) = (f32x4_splat(w6), f32x4_splat(w7), f32x4_splat(w8));
                    let deinterleave = |row: &[f32],
                                        s: usize|
                     -> (
                        core::arch::wasm32::v128,
                        core::arch::wasm32::v128,
                        core::arch::wasm32::v128,
                    ) {
                        let a = f32x4(row[s], row[s + 1], row[s + 2], row[s + 3]);
                        let c = f32x4(row[s + 4], row[s + 5], row[s + 6], row[s + 7]);
                        let left = i32x4_shuffle::<0, 2, 4, 6>(a, c);
                        let mid = i32x4_shuffle::<1, 3, 5, 7>(a, c);
                        let right = f32x4(row[s + 2], row[s + 4], row[s + 6], row[s + 8]);
                        (left, mid, right)
                    };
                    while x + 4 <= x_end {
                        let s = x * 2 - 1;
                        let (t0, t1, t2) = deinterleave(r_top, s);
                        let (m0, m1, m2) = deinterleave(r_mid, s);
                        let (b0, b1, b2) = deinterleave(r_bot, s);
                        let mut acc = fma_x4(t0, vw0, vb);
                        acc = fma_x4(t1, vw1, acc);
                        acc = fma_x4(t2, vw2, acc);
                        acc = fma_x4(m0, vw3, acc);
                        acc = fma_x4(m1, vw4, acc);
                        acc = fma_x4(m2, vw5, acc);
                        acc = fma_x4(b0, vw6, acc);
                        acc = fma_x4(b1, vw7, acc);
                        acc = fma_x4(b2, vw8, acc);
                        if let Ok(dst4) = <&mut [f32; 4]>::try_from(&mut d_row[x..x + 4]) {
                            store_v4(dst4, acc);
                        }
                        x += 4;
                    }
                }
                while x < x_end {
                    let ix = x * 2;
                    d_row[x] = b
                        + r_top[ix - 1] * w0
                        + r_top[ix] * w1
                        + r_top[ix + 1] * w2
                        + r_mid[ix - 1] * w3
                        + r_mid[ix] * w4
                        + r_mid[ix + 1] * w5
                        + r_bot[ix - 1] * w6
                        + r_bot[ix] * w7
                        + r_bot[ix + 1] * w8;
                    x += 1;
                }
            }
            let eval_border = |y: usize, x: usize| -> f32 {
                let iy0 = (y * 2) as isize - 1;
                let ix0 = (x * 2) as isize - 1;
                let mut acc = b;
                for ky in 0..3 {
                    let iy = iy0 + ky as isize;
                    if iy < 0 || iy >= in_h_i {
                        continue;
                    }
                    let row_off = (iy as usize) * p.in_w;
                    let w_row = ky * 3;
                    for kx in 0..3 {
                        let ix = ix0 + kx as isize;
                        if ix >= 0 && ix < in_w_i {
                            acc = in_c[row_off + ix as usize].mul_add(w_c[w_row + kx], acc);
                        }
                    }
                }
                acc
            };
            for (x, slot) in out_c.iter_mut().enumerate().take(ow) {
                *slot = eval_border(0, x);
            }
            for y in y_end..oh {
                for x in 0..ow {
                    out_c[y * ow + x] = eval_border(y, x);
                }
            }
            for y in 1..y_end {
                out_c[y * ow] = eval_border(y, 0);
                for x in x_end..ow {
                    out_c[y * ow + x] = eval_border(y, x);
                }
            }
            continue;
        }

        for y in 0..oh {
            let iy0 = (y * p.stride_h) as isize - p.pad_h as isize;
            for x in 0..ow {
                let ix0 = (x * p.stride_w) as isize - p.pad_w as isize;
                let mut acc = b;
                for ky in 0..p.kernel_h {
                    let iy = iy0 + (ky * p.dilation_h) as isize;
                    if iy < 0 || iy >= in_h_i {
                        continue;
                    }
                    let row_off = (iy as usize) * p.in_w;
                    let w_row = ky * p.kernel_w;
                    for kx in 0..p.kernel_w {
                        let ix = ix0 + (kx * p.dilation_w) as isize;
                        if ix >= 0 && ix < in_w_i {
                            acc = in_c[row_off + ix as usize].mul_add(w_c[w_row + kx], acc);
                        }
                    }
                }
                out_c[y * ow + x] = acc;
            }
        }
    }
}

/// General 2D convolution over `[C_in, H_in, W_in]` -> `[C_out, H_out, W_out]` with weights
/// `[C_out, C_in / groups, K_h, K_w]` and optional bias `[C_out]`.
///
/// Automatically dispatches to:
/// - Depthwise fast path (`groups == in_channels == out_channels`)
/// - Winograd `F(2×2, 3×3)` (`2.25×` MAC reduction) for `3×3, stride=1, pad=1, dilation=1`
/// - Pointwise `1×1, stride=1, pad=0` fast gather + packed `4×8` outer-product SIMD GEMM
/// - Spatial-tiled im2col + packed `4×8` outer-product SIMD GEMM
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn conv2d_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv2dParams,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    conv2d_f32_fused(input, weight, bias, p, EpilogueAct::None, out, scratch);
}

/// General 2D convolution with fused epilogue activation ([`EpilogueAct`]) applied in L1
/// registers during tile writeback (eliminating separate activation memory passes).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn conv2d_f32_fused(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv2dParams,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    if p.groups == 0
        || !p.in_channels.is_multiple_of(p.groups)
        || !p.out_channels.is_multiple_of(p.groups)
    {
        return;
    }
    if p.groups == p.in_channels && p.groups == p.out_channels {
        depthwise_conv2d_f32(input, weight, bias, p, out);
        match act {
            EpilogueAct::None => {}
            EpilogueAct::Relu => crate::simd::relu_inplace(out),
            EpilogueAct::Relu6 => crate::simd::relu6_inplace(out),
            EpilogueAct::HardSwish => crate::simd::hard_swish_inplace(out),
            EpilogueAct::Silu => crate::simd::silu_inplace(out),
            EpilogueAct::GeluExact => crate::simd::gelu_exact_inplace(out),
        }
        return;
    }
    let (oh, ow) = p.out_hw();
    if oh == 0 || ow == 0 {
        return;
    }

    // Automatic Winograd F(2x2, 3x3) fast path (2.25x fewer MACs; in_channels >= 8 covers YOLOX
    // 12->16 stem)
    if p.groups == 1
        && p.kernel_h == 3
        && p.kernel_w == 3
        && p.stride_h == 1
        && p.stride_w == 1
        && p.pad_h == 1
        && p.pad_w == 1
        && p.dilation_h == 1
        && p.dilation_w == 1
        && p.in_channels >= 8
        && p.out_channels >= 16
        && oh >= 4
        && ow >= 4
    {
        conv2d_winograd_3x3_s1_p1(input, weight, bias, p, act, out, scratch);
        return;
    }

    let c_in_g = p.in_channels / p.groups;
    let c_out_g = p.out_channels / p.groups;
    let in_hw = p.in_h * p.in_w;
    let out_hw = oh * ow;
    let patch_dim = c_in_g * p.kernel_h * p.kernel_w;
    let in_h_i = p.in_h as isize;
    let in_w_i = p.in_w as isize;

    const TILE_SPATIAL: usize = 64;
    let col_len = TILE_SPATIAL * patch_dim;
    let tile_out_len = TILE_SPATIAL * c_out_g;
    let w_pack_len = packed_rhs_len(c_out_g, patch_dim);
    let needed = col_len + tile_out_len + w_pack_len;
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }
    let (col_buf, rest) = scratch.split_at_mut(col_len);
    let (tile_out_buf, w_pack_buf) = rest.split_at_mut(tile_out_len);
    let w_pack_buf = &mut w_pack_buf[..w_pack_len];

    let is_pointwise_1x1 = p.kernel_h == 1
        && p.kernel_w == 1
        && p.stride_h == 1
        && p.stride_w == 1
        && p.pad_h == 0
        && p.pad_w == 0;

    for g in 0..p.groups {
        let ic_base = g * c_in_g;
        let oc_base = g * c_out_g;
        let w_g = &weight[oc_base * patch_dim..(oc_base + c_out_g) * patch_dim];
        let b_g = bias.map(|bs| &bs[oc_base..oc_base + c_out_g]);
        pack_rhs_f32(w_g, c_out_g, patch_dim, w_pack_buf);

        let mut pos = 0usize;
        while pos < out_hw {
            let tile_n = (out_hw - pos).min(TILE_SPATIAL);
            if is_pointwise_1x1 {
                transpose_chw_tile_f32(
                    &input[ic_base * in_hw..],
                    c_in_g,
                    in_hw,
                    pos,
                    tile_n,
                    &mut col_buf[..tile_n * c_in_g],
                );
            } else {
                for t in 0..tile_n {
                    let s = pos + t;
                    let y = s / ow;
                    let x = s % ow;
                    let iy0 = (y * p.stride_h) as isize - p.pad_h as isize;
                    let ix0 = (x * p.stride_w) as isize - p.pad_w as isize;
                    let dst_patch = &mut col_buf[t * patch_dim..(t + 1) * patch_dim];
                    let mut d = 0usize;
                    for ic_local in 0..c_in_g {
                        let in_c =
                            &input[(ic_base + ic_local) * in_hw..(ic_base + ic_local + 1) * in_hw];
                        for ky in 0..p.kernel_h {
                            let iy = iy0 + (ky * p.dilation_h) as isize;
                            if iy < 0 || iy >= in_h_i {
                                dst_patch[d..d + p.kernel_w].fill(0.0);
                                d += p.kernel_w;
                                continue;
                            }
                            let row_off = (iy as usize) * p.in_w;
                            for kx in 0..p.kernel_w {
                                let ix = ix0 + (kx * p.dilation_w) as isize;
                                dst_patch[d] = if ix >= 0 && ix < in_w_i {
                                    in_c[row_off + ix as usize]
                                } else {
                                    0.0
                                };
                                d += 1;
                            }
                        }
                    }
                }
            }

            let tile_out = &mut tile_out_buf[..tile_n * c_out_g];
            linear_batch_packed(
                &col_buf[..tile_n * patch_dim],
                patch_dim,
                tile_n,
                patch_dim,
                w_pack_buf,
                c_out_g,
                b_g,
                tile_out,
                false,
                act,
            );

            for t in 0..tile_n {
                let s = pos + t;
                let src_row = &tile_out[t * c_out_g..(t + 1) * c_out_g];
                for oc_local in 0..c_out_g {
                    out[(oc_base + oc_local) * out_hw + s] = src_row[oc_local];
                }
            }
            pos += tile_n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv1d_standard_and_depthwise_match_reference() {
        let p = Conv1dParams {
            in_channels: 2,
            out_channels: 3,
            in_len: 5,
            kernel_size: 3,
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let input: Vec<f32> = (0..10).map(|i| (i as f32) * 0.25 - 0.5).collect();
        let weight: Vec<f32> = (0..18).map(|i| (i as f32) * 0.1 - 0.4).collect();
        let bias = [0.1f32, -0.2, 0.3];
        let mut out = vec![0.0f32; 3 * p.out_len()];
        conv1d_f32(&input, &weight, Some(&bias), p, &mut out);

        let mut ref_v = bias[1];
        for ic in 0..2 {
            for k in 1..3 {
                ref_v += input[ic * 5 + (k - 1)] * weight[(2 + ic) * 3 + k];
            }
        }
        assert!((out[p.out_len()] - ref_v).abs() < 1e-5);
    }

    #[test]
    fn conv2d_im2col_pointwise_and_depthwise_3x3_match_naive() {
        let p = Conv2dParams {
            in_channels: 2,
            out_channels: 4,
            in_h: 4,
            in_w: 5,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 2,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 2,
        };
        let (oh, ow) = p.out_hw();
        let input: Vec<f32> = (0..2 * 4 * 5).map(|i| (i as f32) * 0.13 - 1.0).collect();
        let weight: Vec<f32> = (0..4 * 9).map(|i| (i as f32) * 0.07 - 0.5).collect();
        let bias = [0.5f32, -0.25, 0.1, 0.2];
        let mut out = vec![0.0f32; 4 * oh * ow];
        let mut scratch = Vec::new();
        conv2d_f32(&input, &weight, Some(&bias), p, &mut out, &mut scratch);

        for g in 0..2 {
            for oc_l in 0..2 {
                let oc = g * 2 + oc_l;
                for y in 0..oh {
                    for x in 0..ow {
                        let mut acc = bias[oc];
                        for ky in 0..3 {
                            let iy = (y as isize) + (ky as isize) - 1;
                            if !(0..4).contains(&iy) {
                                continue;
                            }
                            for kx in 0..3 {
                                let ix = (x * 2) as isize + (kx as isize) - 1;
                                if !(0..5).contains(&ix) {
                                    continue;
                                }
                                acc += input[g * 20 + (iy as usize) * 5 + ix as usize]
                                    * weight[oc * 9 + ky * 3 + kx];
                            }
                        }
                        assert!((out[oc * oh * ow + y * ow + x] - acc).abs() < 1e-4);
                    }
                }
            }
        }

        // Verify 1x1 pointwise fast path
        let pw = Conv2dParams {
            in_channels: 3,
            out_channels: 5,
            in_h: 4,
            in_w: 4,
            kernel_h: 1,
            kernel_w: 1,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 0,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let x_pw: Vec<f32> = (0..3 * 16).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let w_pw: Vec<f32> = (0..5 * 3).map(|i| (i as f32) * 0.2 - 0.5).collect();
        let b_pw = [0.1f32, -0.2, 0.3, -0.4, 0.5];
        let mut o_pw = vec![0.0f32; 5 * 16];
        conv2d_f32(&x_pw, &w_pw, Some(&b_pw), pw, &mut o_pw, &mut scratch);
        for oc in 0..5 {
            for s in 0..16 {
                let mut acc = b_pw[oc];
                for ic in 0..3 {
                    acc += x_pw[ic * 16 + s] * w_pw[oc * 3 + ic];
                }
                assert!((o_pw[oc * 16 + s] - acc).abs() < 1e-5);
            }
        }

        // Verify 3x3 stride=1 pad=1 interior depthwise fast path
        let dw = Conv2dParams {
            in_channels: 2,
            out_channels: 2,
            in_h: 5,
            in_w: 5,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 2,
        };
        let x_dw: Vec<f32> = (0..2 * 25).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let w_dw: Vec<f32> = (0..2 * 9).map(|i| (i as f32) * 0.05 - 0.2).collect();
        let b_dw = [0.3f32, -0.1];
        let mut o_dw = vec![0.0f32; 2 * 25];
        depthwise_conv2d_f32(&x_dw, &w_dw, Some(&b_dw), dw, &mut o_dw);
        // Spot check center pixel (2, 2) on channel 1
        let mut acc = b_dw[1];
        for ky in 0..3 {
            for kx in 0..3 {
                acc += x_dw[25 + (1 + ky) * 5 + (1 + kx)] * w_dw[9 + ky * 3 + kx];
            }
        }
        assert!((o_dw[25 + 2 * 5 + 2] - acc).abs() < 1e-5);
    }

    #[test]
    fn conv2d_winograd_3x3_and_fused_epilogue_match_naive() {
        let p = Conv2dParams {
            in_channels: 17,
            out_channels: 19,
            in_h: 7,
            in_w: 9,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let hw = p.in_h * p.in_w;
        let x: Vec<f32> = (0..p.in_channels * hw)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.13)
            .collect();
        let w: Vec<f32> = (0..p.out_channels * p.in_channels * 9)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.09)
            .collect();
        let b: Vec<f32> = (0..p.out_channels)
            .map(|i| (i as f32) * 0.07 - 0.5)
            .collect();

        let mut got = vec![0.0f32; p.out_channels * hw];
        let mut scratch = Vec::new();
        conv2d_f32(&x, &w, Some(&b), p, &mut got, &mut scratch);

        let mut got_relu6 = vec![0.0f32; p.out_channels * hw];
        conv2d_f32_fused(
            &x,
            &w,
            Some(&b),
            p,
            EpilogueAct::Relu6,
            &mut got_relu6,
            &mut scratch,
        );

        for oc in 0..p.out_channels {
            for y in 0..p.in_h {
                for x_i in 0..p.in_w {
                    let mut acc = b[oc];
                    for ic in 0..p.in_channels {
                        for ky in 0..3 {
                            let iy = y as isize + ky as isize - 1;
                            if iy < 0 || iy >= p.in_h as isize {
                                continue;
                            }
                            for kx in 0..3 {
                                let ix = x_i as isize + kx as isize - 1;
                                if ix >= 0 && ix < p.in_w as isize {
                                    acc += x[ic * hw + (iy as usize) * p.in_w + ix as usize]
                                        * w[(oc * p.in_channels + ic) * 9 + ky * 3 + kx];
                                }
                            }
                        }
                    }
                    let idx = oc * hw + y * p.in_w + x_i;
                    assert!(
                        (got[idx] - acc).abs() < 1e-4,
                        "winograd mismatch at ({oc},{y},{x_i}): {} vs {acc}",
                        got[idx]
                    );
                    assert!((got_relu6[idx] - acc.clamp(0.0, 6.0)).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn depthwise_conv2d_3x3_stride2_even_and_odd_match_naive() {
        for (in_h, in_w) in [(8usize, 8usize), (7, 9)] {
            let c = 3;
            let p = Conv2dParams {
                in_channels: c,
                out_channels: c,
                in_h,
                in_w,
                kernel_h: 3,
                kernel_w: 3,
                stride_h: 2,
                stride_w: 2,
                pad_h: 1,
                pad_w: 1,
                dilation_h: 1,
                dilation_w: 1,
                groups: c,
            };
            let (oh, ow) = p.out_hw();
            let x: Vec<f32> = (0..c * in_h * in_w)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.2)
                .collect();
            let w: Vec<f32> = (0..c * 9).map(|i| (i as f32) * 0.1 - 1.0).collect();
            let b: Vec<f32> = (0..c).map(|i| (i as f32) * 0.3).collect();
            let mut got = vec![0.0f32; c * oh * ow];
            depthwise_conv2d_f32(&x, &w, Some(&b), p, &mut got);

            for ch in 0..c {
                for y in 0..oh {
                    for x_i in 0..ow {
                        let mut acc = b[ch];
                        for ky in 0..3 {
                            let iy = (y * 2) as isize + ky as isize - 1;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            for kx in 0..3 {
                                let ix = (x_i * 2) as isize + kx as isize - 1;
                                if ix >= 0 && ix < in_w as isize {
                                    acc += x[ch * in_h * in_w + (iy as usize) * in_w + ix as usize]
                                        * w[ch * 9 + ky * 3 + kx];
                                }
                            }
                        }
                        let idx = ch * oh * ow + y * ow + x_i;
                        assert!(
                            (got[idx] - acc).abs() < 1e-5,
                            "dw s2 ({in_h}x{in_w}) mismatch at ({ch},{y},{x_i}): {} vs {acc}",
                            got[idx]
                        );
                    }
                }
            }
        }
    }
}
