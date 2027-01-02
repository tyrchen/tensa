//! Pre-packed static-weight `Conv1d` / `Conv2d (1×1)` / `ConvTranspose1d` microkernels and
//! 4×4 SIMD128 `CHW -> [tile, C]` transpose gather helper (`clade:DES-605`).
//!
//! Static-weight CNNs and audio codecs (`MODNet`, `YOLOX`, `RTMPose`, `SNAC`, `CAM++`) can pack
//! their convolution weights once at model load time so every inference skips repeated weight
//! repacking completely.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{f32x4, i32x4_shuffle};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::store_v4;
use crate::{
    conv::{Conv1dParams, ConvTranspose1dParams},
    packed_gemm::{
        EpilogueAct, linear_batch_packed, pack_rhs_f32, pack_rhs_transposed_f32, packed_rhs_len,
    },
};

/// Fast 4×4 SIMD128-accelerated transpose gather from channels-first `[c_in, spatial_stride]`
/// slice window `[pos..pos + tn)` into row-major `[tn, c_in]`.
///
/// Used by `1×1` pointwise `Conv1d`/`Conv2d`, `ConvTranspose1d/2d`, and pre-packed convolutions.
#[inline]
pub fn transpose_chw_tile_f32(
    src_chw: &[f32],
    c_in: usize,
    spatial_stride: usize,
    pos: usize,
    tn: usize,
    dst_tc: &mut [f32],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut c = 0usize;
        while c + 4 <= c_in {
            let r0 = &src_chw[c * spatial_stride + pos..c * spatial_stride + pos + tn];
            let r1 = &src_chw[(c + 1) * spatial_stride + pos..(c + 1) * spatial_stride + pos + tn];
            let r2 = &src_chw[(c + 2) * spatial_stride + pos..(c + 2) * spatial_stride + pos + tn];
            let r3 = &src_chw[(c + 3) * spatial_stride + pos..(c + 3) * spatial_stride + pos + tn];
            let mut t = 0usize;
            while t + 4 <= tn {
                let v0 = f32x4(r0[t], r0[t + 1], r0[t + 2], r0[t + 3]);
                let v1 = f32x4(r1[t], r1[t + 1], r1[t + 2], r1[t + 3]);
                let v2 = f32x4(r2[t], r2[t + 1], r2[t + 2], r2[t + 3]);
                let v3 = f32x4(r3[t], r3[t + 1], r3[t + 2], r3[t + 3]);
                let t0 = i32x4_shuffle::<0, 4, 1, 5>(v0, v1);
                let t1 = i32x4_shuffle::<2, 6, 3, 7>(v0, v1);
                let t2 = i32x4_shuffle::<0, 4, 1, 5>(v2, v3);
                let t3 = i32x4_shuffle::<2, 6, 3, 7>(v2, v3);
                let d0 = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
                let d1 = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
                let d2 = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
                let d3 = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
                if let Ok(a) =
                    <&mut [f32; 4]>::try_from(&mut dst_tc[t * c_in + c..t * c_in + c + 4])
                {
                    store_v4(a, d0);
                }
                if let Ok(a) = <&mut [f32; 4]>::try_from(
                    &mut dst_tc[(t + 1) * c_in + c..(t + 1) * c_in + c + 4],
                ) {
                    store_v4(a, d1);
                }
                if let Ok(a) = <&mut [f32; 4]>::try_from(
                    &mut dst_tc[(t + 2) * c_in + c..(t + 2) * c_in + c + 4],
                ) {
                    store_v4(a, d2);
                }
                if let Ok(a) = <&mut [f32; 4]>::try_from(
                    &mut dst_tc[(t + 3) * c_in + c..(t + 3) * c_in + c + 4],
                ) {
                    store_v4(a, d3);
                }
                t += 4;
            }
            while t < tn {
                let off = t * c_in + c;
                dst_tc[off] = r0[t];
                dst_tc[off + 1] = r1[t];
                dst_tc[off + 2] = r2[t];
                dst_tc[off + 3] = r3[t];
                t += 1;
            }
            c += 4;
        }
        while c < c_in {
            let r = &src_chw[c * spatial_stride + pos..c * spatial_stride + pos + tn];
            for (t, &v) in r.iter().enumerate() {
                dst_tc[t * c_in + c] = v;
            }
            c += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for c in 0..c_in {
            let r = &src_chw[c * spatial_stride + pos..c * spatial_stride + pos + tn];
            for (t, &v) in r.iter().enumerate() {
                dst_tc[t * c_in + c] = v;
            }
        }
    }
}

/// Returns the required `f32` buffer length for [`prepack_conv1d_weight`] (`groups == 1`).
#[inline]
#[must_use]
pub const fn conv1d_packed_weight_len(
    out_channels: usize,
    in_channels: usize,
    kernel_size: usize,
) -> usize {
    packed_rhs_len(out_channels, in_channels * kernel_size)
}

/// Pre-packs a static ungrouped `Conv1d` weight `[C_out, C_in, K]` once at load time for
/// [`conv1d_prepacked_fused`].
#[inline]
pub fn prepack_conv1d_weight(
    weight: &[f32],
    out_channels: usize,
    in_channels: usize,
    kernel_size: usize,
    dst: &mut [f32],
) {
    pack_rhs_f32(weight, out_channels, in_channels * kernel_size, dst);
}

/// Ungrouped `Conv1d` using a pre-packed weight from [`prepack_conv1d_weight`] (skips weight
/// packing on every call).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn conv1d_prepacked_fused(
    input: &[f32],
    packed_weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv1dParams,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let out_len = p.out_len();
    if out_len == 0 || p.groups != 1 {
        return;
    }
    let c_in = p.in_channels;
    let c_out = p.out_channels;
    let patch_dim = c_in * p.kernel_size;
    const TILE_L: usize = 64;
    let tile_cap = out_len.min(TILE_L);
    let col_len = tile_cap * patch_dim;
    let tile_out_len = tile_cap * c_out;
    if scratch.len() < col_len + tile_out_len {
        scratch.resize(col_len + tile_out_len, 0.0);
    }
    let (col_buf, tile_out_all) = scratch.split_at_mut(col_len);

    let is_pointwise_1x1 = p.kernel_size == 1 && p.stride == 1 && p.padding == 0;
    let pad = p.padding as isize;
    let stride = p.stride as isize;
    let dil = p.dilation as isize;
    let in_len_i = p.in_len as isize;

    let mut pos = 0usize;
    while pos < out_len {
        let tn = (out_len - pos).min(TILE_L);
        if is_pointwise_1x1 {
            transpose_chw_tile_f32(input, c_in, p.in_len, pos, tn, &mut col_buf[..tn * c_in]);
        } else {
            for t in 0..tn {
                let base = ((pos + t) as isize) * stride - pad;
                let dst = &mut col_buf[t * patch_dim..(t + 1) * patch_dim];
                if p.dilation == 1 && base >= 0 && base + (p.kernel_size as isize) <= in_len_i {
                    let s0 = base as usize;
                    for ic in 0..c_in {
                        let in_c = &input[ic * p.in_len..];
                        dst[ic * p.kernel_size..(ic + 1) * p.kernel_size]
                            .copy_from_slice(&in_c[s0..s0 + p.kernel_size]);
                    }
                } else {
                    let mut d = 0usize;
                    for ic in 0..c_in {
                        let in_c = &input[ic * p.in_len..];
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
        let t_out = &mut tile_out_all[..tn * c_out];
        linear_batch_packed(
            &col_buf[..tn * patch_dim],
            patch_dim,
            tn,
            patch_dim,
            packed_weight,
            c_out,
            bias,
            t_out,
            false,
            act,
        );
        for t in 0..tn {
            let s = pos + t;
            let src_row = &t_out[t * c_out..(t + 1) * c_out];
            for (oc, &v) in src_row.iter().enumerate() {
                out[oc * out_len + s] = v;
            }
        }
        pos += tn;
    }
}

/// Pre-packs a static `1×1` pointwise `Conv2d` weight `[C_out, C_in]` once at load time for
/// [`conv2d_1x1_prepacked_fused`].
#[inline]
pub fn prepack_conv2d_1x1_weight(
    weight: &[f32],
    out_channels: usize,
    in_channels: usize,
    dst: &mut [f32],
) {
    pack_rhs_f32(weight, out_channels, in_channels, dst);
}

/// Pointwise `1×1` `Conv2d` (`stride = 1, pad = 0, groups = 1`) over `[C_in, spatial]` using a
/// pre-packed weight from [`prepack_conv2d_1x1_weight`] and 4×4 SIMD128 transpose gather.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn conv2d_1x1_prepacked_fused(
    input: &[f32],
    packed_weight: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    spatial: usize,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    if in_channels == 0 || out_channels == 0 || spatial == 0 {
        return;
    }
    const TILE_S: usize = 64;
    let tile_cap = spatial.min(TILE_S);
    let col_len = tile_cap * in_channels;
    let out_tile_len = tile_cap * out_channels;
    if scratch.len() < col_len + out_tile_len {
        scratch.resize(col_len + out_tile_len, 0.0);
    }
    let (col_buf, tile_out_all) = scratch.split_at_mut(col_len);

    let mut pos = 0usize;
    while pos < spatial {
        let tn = (spatial - pos).min(TILE_S);
        transpose_chw_tile_f32(
            input,
            in_channels,
            spatial,
            pos,
            tn,
            &mut col_buf[..tn * in_channels],
        );
        let t_out = &mut tile_out_all[..tn * out_channels];
        linear_batch_packed(
            &col_buf[..tn * in_channels],
            in_channels,
            tn,
            in_channels,
            packed_weight,
            out_channels,
            bias,
            t_out,
            false,
            act,
        );
        for t in 0..tn {
            let s = pos + t;
            let src_row = &t_out[t * out_channels..(t + 1) * out_channels];
            for (oc, &v) in src_row.iter().enumerate() {
                out[oc * spatial + s] = v;
            }
        }
        pos += tn;
    }
}

/// Returns the required `f32` buffer length for [`prepack_conv_transpose_1d_weight`].
#[inline]
#[must_use]
pub const fn conv_transpose_1d_packed_weight_len(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
) -> usize {
    packed_rhs_len(out_channels * kernel_size, in_channels)
}

/// Pre-packs a static ungrouped `ConvTranspose1d` weight `[C_in, C_out, K]` directly into packed
/// `4×8` GEMM panels once at load time for [`conv_transpose_1d_prepacked`].
#[inline]
pub fn prepack_conv_transpose_1d_weight(
    weight: &[f32],
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    dst: &mut [f32],
) {
    pack_rhs_transposed_f32(weight, in_channels, out_channels * kernel_size, dst);
}

/// Ungrouped `ConvTranspose1d` using a pre-packed weight from [`prepack_conv_transpose_1d_weight`]
/// (zero per-inference weight packing; SIMD128 `4×4` input transpose + `add_slice_f32`
/// overlap-add).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn conv_transpose_1d_prepacked(
    input: &[f32],
    packed_weight: &[f32],
    bias: Option<&[f32]>,
    p: ConvTranspose1dParams,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let out_len = p.out_len();
    if out_len == 0 || p.groups != 1 {
        return;
    }
    for oc in 0..p.out_channels {
        let b = bias.map_or(0.0, |bs| bs[oc]);
        out[oc * out_len..(oc + 1) * out_len].fill(b);
    }

    const TILE_L: usize = 64;
    let c_in = p.in_channels;
    let c_out = p.out_channels;
    let k_sz = p.kernel_size;
    let out_m = c_out * k_sz;
    let tile_cap = p.in_len.min(TILE_L);

    let x_t_len = tile_cap * c_in;
    let y_t_len = tile_cap * out_m;
    if scratch.len() < x_t_len + y_t_len {
        scratch.resize(x_t_len + y_t_len, 0.0);
    }
    let (x_t_all, y_t_all) = scratch.split_at_mut(x_t_len);

    let pad = p.padding as isize;
    let out_len_i = out_len as isize;
    let mut t0 = 0usize;
    while t0 < p.in_len {
        let tn = (p.in_len - t0).min(TILE_L);
        let x_t = &mut x_t_all[..tn * c_in];
        let y_t = &mut y_t_all[..tn * out_m];
        transpose_chw_tile_f32(input, c_in, p.in_len, t0, tn, x_t);
        linear_batch_packed(
            x_t,
            c_in,
            tn,
            c_in,
            packed_weight,
            out_m,
            None,
            y_t,
            false,
            EpilogueAct::None,
        );
        for dt in 0..tn {
            let base = ((t0 + dt) * p.stride) as isize - pad;
            let row = &y_t[dt * out_m..(dt + 1) * out_m];
            if p.dilation == 1 && base >= 0 && base + (k_sz as isize) <= out_len_i {
                let o0 = base as usize;
                for oc in 0..c_out {
                    let dst = &mut out[oc * out_len + o0..oc * out_len + o0 + k_sz];
                    let src = &row[oc * k_sz..(oc + 1) * k_sz];
                    crate::simd::add_slice_f32(dst, src);
                }
            } else {
                for oc in 0..c_out {
                    let out_c = &mut out[oc * out_len..(oc + 1) * out_len];
                    let src = &row[oc * k_sz..(oc + 1) * k_sz];
                    for (k, &s) in src.iter().enumerate() {
                        let o = base + (k * p.dilation) as isize;
                        if o >= 0 && o < out_len_i {
                            out_c[o as usize] += s;
                        }
                    }
                }
            }
        }
        t0 += tn;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv::{
        Conv2dParams, conv_transpose_1d_f32_with_scratch, conv1d_f32_fused_with_scratch,
        conv2d_f32_fused,
    };

    #[test]
    fn prepacked_conv1d_1x1_and_conv_transpose_match_reference() {
        let mut scratch = Vec::new();

        // 1. Prepacked Conv1d (pointwise & general k=3)
        let p1 = Conv1dParams {
            in_channels: 12,
            out_channels: 16,
            in_len: 17,
            kernel_size: 3,
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let x1: Vec<f32> = (0..12 * 17).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect();
        let w1: Vec<f32> = (0..16 * 12 * 3)
            .map(|i| (i % 13) as f32 * 0.05 - 0.3)
            .collect();
        let b1: Vec<f32> = (0..16).map(|i| i as f32 * 0.02 - 0.1).collect();
        let mut ref1 = vec![0.0f32; 16 * p1.out_len()];
        let mut got1 = vec![0.0f32; 16 * p1.out_len()];
        conv1d_f32_fused_with_scratch(
            &x1,
            &w1,
            Some(&b1),
            p1,
            EpilogueAct::Relu,
            &mut ref1,
            &mut scratch,
        );
        let mut pw1 = vec![0.0f32; conv1d_packed_weight_len(16, 12, 3)];
        prepack_conv1d_weight(&w1, 16, 12, 3, &mut pw1);
        conv1d_prepacked_fused(
            &x1,
            &pw1,
            Some(&b1),
            p1,
            EpilogueAct::Relu,
            &mut got1,
            &mut scratch,
        );
        for (&g, &r) in got1.iter().zip(&ref1) {
            assert!((g - r).abs() < 1e-4, "conv1d prepacked: {g} vs {r}");
        }

        // 2. Prepacked Conv2d 1x1
        let p2 = Conv2dParams {
            in_channels: 10,
            out_channels: 12,
            in_h: 5,
            in_w: 7,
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
        let x2: Vec<f32> = (0..10 * 35).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
        let w2: Vec<f32> = (0..12 * 10).map(|i| (i % 9) as f32 * 0.08 - 0.3).collect();
        let b2: Vec<f32> = (0..12).map(|i| i as f32 * 0.03).collect();
        let mut ref2 = vec![0.0f32; 12 * 35];
        let mut got2 = vec![0.0f32; 12 * 35];
        conv2d_f32_fused(
            &x2,
            &w2,
            Some(&b2),
            p2,
            EpilogueAct::Relu6,
            &mut ref2,
            &mut scratch,
        );
        let mut pw2 = vec![0.0f32; packed_rhs_len(12, 10)];
        prepack_conv2d_1x1_weight(&w2, 12, 10, &mut pw2);
        conv2d_1x1_prepacked_fused(
            &x2,
            &pw2,
            Some(&b2),
            10,
            12,
            35,
            EpilogueAct::Relu6,
            &mut got2,
            &mut scratch,
        );
        for (&g, &r) in got2.iter().zip(&ref2) {
            assert!((g - r).abs() < 1e-4, "conv2d 1x1 prepacked: {g} vs {r}");
        }

        // 3. Prepacked ConvTranspose1d
        let pt = ConvTranspose1dParams {
            in_channels: 16,
            out_channels: 10,
            in_len: 12,
            kernel_size: 8,
            stride: 4,
            padding: 2,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let xt: Vec<f32> = (0..16 * 12).map(|i| (i % 15) as f32 * 0.1 - 0.6).collect();
        let wt: Vec<f32> = (0..16 * 10 * 8)
            .map(|i| (i % 11) as f32 * 0.05 - 0.25)
            .collect();
        let bt: Vec<f32> = (0..10).map(|i| i as f32 * 0.05 - 0.2).collect();
        let mut reft = vec![0.0f32; 10 * pt.out_len()];
        let mut gott = vec![0.0f32; 10 * pt.out_len()];
        conv_transpose_1d_f32_with_scratch(&xt, &wt, Some(&bt), pt, &mut reft, &mut scratch);
        let mut pwt = vec![0.0f32; conv_transpose_1d_packed_weight_len(16, 10, 8)];
        prepack_conv_transpose_1d_weight(&wt, 16, 10, 8, &mut pwt);
        conv_transpose_1d_prepacked(&xt, &pwt, Some(&bt), pt, &mut gott, &mut scratch);
        for (&g, &r) in gott.iter().zip(&reft) {
            assert!((g - r).abs() < 1e-4, "conv_t1d prepacked: {g} vs {r}");
        }
    }
}
