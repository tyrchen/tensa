//! Pure-slice 2D vision primitives (`bilinear_resize_2d_f32`, `global_avg_pool_2d_f32`,
//! `avg_pool_2d_f32`, `max_pool_2d_f32`) in CHW layout with 4-wide `wasm32::simd128`
//! vectorization (`clade:DES-605`).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_extract_lane, f32x4_max, f32x4_mul, f32x4_splat, f32x4_sub,
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::{fma_x4, store_v4};

/// Coordinate transformation mode for 2D bilinear resizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeMode {
    /// PyTorch `F.interpolate(..., mode="bilinear", align_corners=False)` / ONNX
    /// `pytorch_half_pixel`.
    PytorchHalfPixel,
    /// ONNX `half_pixel`: `(out + 0.5) * (in / out) - 0.5` unconditionally.
    HalfPixel,
    /// PyTorch `align_corners=True` / ONNX `align_corners`.
    AlignCorners,
}

/// Bilinear 2D resize over a single CHW tensor `[channels, in_h, in_w]` -> `[channels, out_h,
/// out_w]`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn bilinear_resize_2d_f32(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    mode: ResizeMode,
    dst: &mut [f32],
) {
    if channels == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return;
    }
    let y_idx = build_resize_coords(in_h, out_h, mode);
    let x_idx = build_resize_coords(in_w, out_w, mode);

    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
        for (oy, &(y0, y1, wy)) in y_idx.iter().enumerate() {
            let r0 = &s_ch[y0 * in_w..(y0 + 1) * in_w];
            let r1 = &s_ch[y1 * in_w..(y1 + 1) * in_w];
            let d_row = &mut d_ch[oy * out_w..(oy + 1) * out_w];
            let wy0 = 1.0 - wy;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let vwy0 = f32x4_splat(wy0);
                let vwy = f32x4_splat(wy);
                let (xc, xr) = x_idx.as_chunks::<4>();
                let (dc, dr) = d_row.as_chunks_mut::<4>();
                for (d, c4) in dc.iter_mut().zip(xc.iter()) {
                    let (a0, a1, wx0) = c4[0];
                    let (b0, b1, wx1) = c4[1];
                    let (c0, c1, wx2) = c4[2];
                    let (e0, e1, wx3) = c4[3];
                    let vwx = f32x4(wx0, wx1, wx2, wx3);
                    let t0 = f32x4(r0[a0], r0[b0], r0[c0], r0[e0]);
                    let t1 = f32x4(r0[a1], r0[b1], r0[c1], r0[e1]);
                    let b_0 = f32x4(r1[a0], r1[b0], r1[c0], r1[e0]);
                    let b_1 = f32x4(r1[a1], r1[b1], r1[c1], r1[e1]);
                    let top = fma_x4(f32x4_sub(t1, t0), vwx, t0);
                    let bot = fma_x4(f32x4_sub(b_1, b_0), vwx, b_0);
                    store_v4(d, fma_x4(bot, vwy, f32x4_mul(top, vwy0)));
                }
                for (d, &(x0, x1, wx)) in dr.iter_mut().zip(xr.iter()) {
                    let top = r0[x0] + (r0[x1] - r0[x0]) * wx;
                    let bot = r1[x0] + (r1[x1] - r1[x0]) * wx;
                    *d = top.mul_add(wy0, bot * wy);
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for (ox, &(x0, x1, wx)) in x_idx.iter().enumerate() {
                let top = r0[x0] + (r0[x1] - r0[x0]) * wx;
                let bot = r1[x0] + (r1[x1] - r1[x0]) * wx;
                d_row[ox] = top * wy0 + bot * wy;
            }
        }
    }
}

fn build_resize_coords(
    in_len: usize,
    out_len: usize,
    mode: ResizeMode,
) -> Vec<(usize, usize, f32)> {
    let max_i = (in_len - 1) as f32;
    let mut coords = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let s = match mode {
            ResizeMode::PytorchHalfPixel => {
                if out_len > 1 {
                    (((o as f32) + 0.5) * (in_len as f32) / (out_len as f32) - 0.5)
                        .clamp(0.0, max_i)
                } else {
                    0.0
                }
            }
            ResizeMode::HalfPixel => {
                (((o as f32) + 0.5) * (in_len as f32) / (out_len as f32) - 0.5).clamp(0.0, max_i)
            }
            ResizeMode::AlignCorners => {
                if out_len > 1 {
                    ((o as f32) * max_i / ((out_len - 1) as f32)).clamp(0.0, max_i)
                } else {
                    0.0
                }
            }
        };
        let i0 = s.floor() as usize;
        let i1 = (i0 + 1).min(in_len - 1);
        coords.push((i0, i1, s - (i0 as f32)));
    }
    coords
}

/// Global average pooling over a single CHW tensor `[channels, spatial]` -> `[channels]`
/// (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn global_avg_pool_2d_f32(src: &[f32], channels: usize, spatial: usize, dst: &mut [f32]) {
    if channels == 0 || spatial == 0 {
        return;
    }
    let inv = 1.0 / (spatial as f32);
    for (c, out) in dst.iter_mut().take(channels).enumerate() {
        let ch = &src[c * spatial..(c + 1) * spatial];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let s = {
            let (chunks, rem) = ch.as_chunks::<4>();
            let mut acc = f32x4_splat(0.0);
            for v in chunks {
                acc = f32x4_add(acc, f32x4(v[0], v[1], v[2], v[3]));
            }
            let mut sum = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            for &v in rem {
                sum += v;
            }
            sum
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let s = {
            let mut sum = 0.0f32;
            for &v in ch {
                sum += v;
            }
            sum
        };
        *out = s * inv;
    }
}

/// 2D average pooling over a single CHW tensor `[channels, in_h, in_w]`.
#[allow(clippy::too_many_arguments)]
pub fn avg_pool_2d_f32(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    count_include_pad: bool,
    dst: &mut [f32],
) {
    if stride_h == 0 || stride_w == 0 || kernel_h == 0 || kernel_w == 0 {
        return;
    }
    let oh = (in_h + 2 * pad_h).saturating_sub(kernel_h) / stride_h + 1;
    let ow = (in_w + 2 * pad_w).saturating_sub(kernel_w) / stride_w + 1;
    let in_hw = in_h * in_w;
    let out_hw = oh * ow;
    let in_h_i = in_h as isize;
    let in_w_i = in_w as isize;
    let full_div = (kernel_h * kernel_w) as f32;

    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
        for y in 0..oh {
            let iy0 = (y * stride_h) as isize - pad_h as isize;
            for x in 0..ow {
                let ix0 = (x * stride_w) as isize - pad_w as isize;
                let mut acc = 0.0f32;
                let mut count = 0usize;
                for ky in 0..kernel_h {
                    let iy = iy0 + ky as isize;
                    if iy < 0 || iy >= in_h_i {
                        continue;
                    }
                    let row = (iy as usize) * in_w;
                    for kx in 0..kernel_w {
                        let ix = ix0 + kx as isize;
                        if ix >= 0 && ix < in_w_i {
                            acc += s_ch[row + ix as usize];
                            count += 1;
                        }
                    }
                }
                let denom = if count_include_pad {
                    full_div
                } else {
                    count.max(1) as f32
                };
                d_ch[y * ow + x] = acc / denom;
            }
        }
    }
}

/// 2D max pooling over a single CHW tensor `[channels, in_h, in_w]` using a separable 1D-W +
/// 1D-H algorithm (`O(K_w + K_h)` per pixel — up to `6.5×` fewer comparisons on `13×13` SPP).
#[allow(clippy::too_many_arguments)]
pub fn max_pool_2d_f32(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dst: &mut [f32],
) {
    if stride_h == 0 || stride_w == 0 || kernel_h == 0 || kernel_w == 0 || in_h == 0 || in_w == 0 {
        return;
    }
    let oh = (in_h + 2 * pad_h).saturating_sub(kernel_h) / stride_h + 1;
    let ow = (in_w + 2 * pad_w).saturating_sub(kernel_w) / stride_w + 1;
    let in_hw = in_h * in_w;
    let out_hw = oh * ow;
    let in_h_i = in_h as isize;
    let in_w_i = in_w as isize;

    // Precompute horizontal [x0..x1) bounds and run separable horizontal then vertical max pass
    let mut x_bounds = Vec::with_capacity(ow);
    for x in 0..ow {
        let ix0 = (x * stride_w) as isize - pad_w as isize;
        let x_start = ix0.max(0) as usize;
        let x_end = (ix0 + kernel_w as isize).min(in_w_i).max(0) as usize;
        x_bounds.push((x_start, x_end));
    }
    let mut tmp = vec![f32::NEG_INFINITY; in_h * ow];

    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
        // Pass 1: horizontal 1D max -> tmp[in_h, ow]
        for y in 0..in_h {
            let s_row = &s_ch[y * in_w..(y + 1) * in_w];
            let t_row = &mut tmp[y * ow..(y + 1) * ow];
            for (x, &(xs, xe)) in x_bounds.iter().enumerate() {
                let mut best = f32::NEG_INFINITY;
                for &v in &s_row[xs..xe] {
                    if v > best {
                        best = v;
                    }
                }
                t_row[x] = best;
            }
        }
        // Pass 2: vertical 1D max -> d_ch[oh, ow]
        for y in 0..oh {
            let iy0 = (y * stride_h) as isize - pad_h as isize;
            let ys = iy0.max(0) as usize;
            let ye = (iy0 + kernel_h as isize).min(in_h_i).max(0) as usize;
            let d_row = &mut d_ch[y * ow..(y + 1) * ow];
            if ys >= ye {
                d_row.fill(f32::NEG_INFINITY);
                continue;
            }
            d_row.copy_from_slice(&tmp[ys * ow..(ys + 1) * ow]);
            for iy in (ys + 1)..ye {
                let t_row = &tmp[iy * ow..(iy + 1) * ow];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    let (dc, dr) = d_row.as_chunks_mut::<4>();
                    let (tc, tr) = t_row.as_chunks::<4>();
                    for (d, t) in dc.iter_mut().zip(tc.iter()) {
                        let vd = f32x4(d[0], d[1], d[2], d[3]);
                        let vt = f32x4(t[0], t[1], t[2], t[3]);
                        store_v4(d, f32x4_max(vd, vt));
                    }
                    for (d, &v) in dr.iter_mut().zip(tr.iter()) {
                        if v > *d {
                            *d = v;
                        }
                    }
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                for (d, &v) in d_row.iter_mut().zip(t_row.iter()) {
                    if v > *d {
                        *d = v;
                    }
                }
            }
        }
    }
}

/// Nearest-neighbor 2D resize over CHW `[channels, in_h, in_w]` -> `[channels, out_h, out_w]`
/// matching ONNX `Resize(mode="nearest", nearest_mode="floor",
/// coordinate_transformation_mode="asymmetric")`. Includes a fast `2×` upsampling path for FPN /
/// PAFPN / UNet decoders.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn nearest_resize_2d_f32(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
) {
    if channels == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return;
    }
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;

    if out_h == in_h * 2 && out_w == in_w * 2 {
        for c in 0..channels {
            let s_ch = &src[c * in_hw..(c + 1) * in_hw];
            let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
            for y in 0..in_h {
                let s_row = &s_ch[y * in_w..(y + 1) * in_w];
                let d0 = (y * 2) * out_w;
                let d1 = (y * 2 + 1) * out_w;
                for (x, &v) in s_row.iter().enumerate() {
                    let ox = x * 2;
                    d_ch[d0 + ox] = v;
                    d_ch[d0 + ox + 1] = v;
                    d_ch[d1 + ox] = v;
                    d_ch[d1 + ox + 1] = v;
                }
            }
        }
        return;
    }

    let y_map: Vec<usize> = (0..out_h)
        .map(|oy| ((oy * in_h) / out_h).min(in_h - 1))
        .collect();
    let x_map: Vec<usize> = (0..out_w)
        .map(|ox| ((ox * in_w) / out_w).min(in_w - 1))
        .collect();
    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
        for (oy, &iy) in y_map.iter().enumerate() {
            let s_row = &s_ch[iy * in_w..(iy + 1) * in_w];
            let d_row = &mut d_ch[oy * out_w..(oy + 1) * out_w];
            for (ox, &ix) in x_map.iter().enumerate() {
                d_row[ox] = s_row[ix];
            }
        }
    }
}

/// Separable 4-tap Catmull-Rom (`a = -0.75`) bicubic 2D resize matching PyTorch
/// `F.interpolate(..., mode="bicubic", align_corners=False)` (DINOv2 / ViT position embeddings).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn bicubic_resize_2d_f32(
    src: &[f32],
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
) {
    if channels == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return;
    }
    let build_taps = |in_len: usize, out_len: usize| -> Vec<([usize; 4], [f32; 4])> {
        let max_i = (in_len - 1) as isize;
        let scale = (in_len as f32) / (out_len as f32);
        let mut taps = Vec::with_capacity(out_len);
        for o in 0..out_len {
            let center = if out_len > 1 {
                ((o as f32) + 0.5) * scale - 0.5
            } else {
                0.0
            };
            let c_floor = center.floor() as isize;
            let t = center - (c_floor as f32);
            let mut idxs = [0usize; 4];
            let mut wts = [0.0f32; 4];
            let mut w_sum = 0.0f32;
            for (k, off) in [-1isize, 0, 1, 2].into_iter().enumerate() {
                idxs[k] = (c_floor + off).clamp(0, max_i) as usize;
                let d = (t - (off as f32)).abs();
                let w = if d <= 1.0 {
                    // (a + 2) d^3 - (a + 3) d^2 + 1  with a = -0.75
                    (1.25 * d - 2.25) * d * d + 1.0
                } else if d < 2.0 {
                    // a d^3 - 5a d^2 + 8a d - 4a  with a = -0.75
                    ((-0.75 * d + 3.75) * d - 6.0) * d + 3.0
                } else {
                    0.0
                };
                wts[k] = w;
                w_sum += w;
            }
            if w_sum.abs() > 1e-12 {
                let inv = 1.0 / w_sum;
                for w in &mut wts {
                    *w *= inv;
                }
            }
            taps.push((idxs, wts));
        }
        taps
    };

    let x_taps = build_taps(in_w, out_w);
    let y_taps = build_taps(in_h, out_h);
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    let mut tmp = vec![0.0f32; in_h * out_w];

    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
        for y in 0..in_h {
            let s_row = &s_ch[y * in_w..(y + 1) * in_w];
            let t_row = &mut tmp[y * out_w..(y + 1) * out_w];
            for (ox, &(ix, wx)) in x_taps.iter().enumerate() {
                t_row[ox] = s_row[ix[0]] * wx[0]
                    + s_row[ix[1]] * wx[1]
                    + s_row[ix[2]] * wx[2]
                    + s_row[ix[3]] * wx[3];
            }
        }
        for (oy, &(iy, wy)) in y_taps.iter().enumerate() {
            let r0 = &tmp[iy[0] * out_w..(iy[0] + 1) * out_w];
            let r1 = &tmp[iy[1] * out_w..(iy[1] + 1) * out_w];
            let r2 = &tmp[iy[2] * out_w..(iy[2] + 1) * out_w];
            let r3 = &tmp[iy[3] * out_w..(iy[3] + 1) * out_w];
            let d_row = &mut d_ch[oy * out_w..(oy + 1) * out_w];
            for ox in 0..out_w {
                d_row[ox] = r0[ox] * wy[0] + r1[ox] * wy[1] + r2[ox] * wy[2] + r3[ox] * wy[3];
            }
        }
    }
}

/// YOLOX 2×2 Focus space-to-depth slice: `[C, H, W]` -> `[4*C, H/2, W/2]` in exact YOLOX
/// `[top-left, bottom-left, top-right, bottom-right]` quadrant order.
#[inline]
pub fn focus_2x2_f32(src: &[f32], channels: usize, h: usize, w: usize, dst: &mut [f32]) {
    let oh = h / 2;
    let ow = w / 2;
    let in_hw = h * w;
    let out_hw = oh * ow;
    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_tl = c * out_hw;
        let d_bl = (channels + c) * out_hw;
        let d_tr = (2 * channels + c) * out_hw;
        let d_br = (3 * channels + c) * out_hw;
        for y in 0..oh {
            let r0 = &s_ch[(y * 2) * w..(y * 2 + 1) * w];
            let r1 = &s_ch[(y * 2 + 1) * w..(y * 2 + 2) * w];
            let row_o = y * ow;
            for x in 0..ow {
                dst[d_tl + row_o + x] = r0[x * 2];
                dst[d_bl + row_o + x] = r1[x * 2];
                dst[d_tr + row_o + x] = r0[x * 2 + 1];
                dst[d_br + row_o + x] = r1[x * 2 + 1];
            }
        }
    }
}

/// Concatenates multiple CHW tensors along the channel axis into a contiguous `Vec<f32>`.
#[inline]
#[must_use]
pub fn concat_channels_f32(parts: &[&[f32]]) -> Vec<f32> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

/// Axis-aligned 2D detection bounding box in pixel coordinates `[x1, y1, x2, y2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Box2d {
    /// Left coordinate (`x1`).
    pub x1: f32,
    /// Top coordinate (`y1`).
    pub y1: f32,
    /// Right coordinate (`x2`).
    pub x2: f32,
    /// Bottom coordinate (`y2`).
    pub y2: f32,
    /// Confidence score.
    pub score: f32,
    /// Integer class ID.
    pub class_id: u32,
}

/// Computes Intersection-over-Union (`IoU`) between two axis-aligned [`Box2d`] rectangles.
#[inline]
#[must_use]
pub fn box_iou(a: &Box2d, b: &Box2d) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Greedy Non-Maximum Suppression over `boxes` (class-wise when `class_wise = true`,
/// class-agnostic when `false`), returning surviving boxes sorted by descending score.
#[must_use]
pub fn nms_boxes(boxes: &[Box2d], iou_threshold: f32, class_wise: bool) -> Vec<Box2d> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        boxes[b]
            .score
            .partial_cmp(&boxes[a].score)
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    let mut suppressed = vec![false; boxes.len()];
    let mut kept = Vec::new();
    for pos in 0..order.len() {
        let i = order[pos];
        if suppressed[i] {
            continue;
        }
        let bi = &boxes[i];
        kept.push(*bi);
        for &j in &order[pos + 1..] {
            if suppressed[j] {
                continue;
            }
            let bj = &boxes[j];
            if class_wise && bi.class_id != bj.class_id {
                continue;
            }
            if box_iou(bi, bj) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    kept
}

/// Squeeze-and-Excitation per-channel spatial scaling in place over `[channels, spatial]`:
/// `x[c, s] *= scales[c]` (4-wide SIMD128 on `wasm32`).
#[inline]
pub fn se_channel_scale_2d_f32(x: &mut [f32], scales: &[f32], channels: usize, spatial: usize) {
    for (c, &sc) in scales.iter().enumerate().take(channels) {
        crate::simd::scale_slice_f32(&mut x[c * spatial..(c + 1) * spatial], sc);
    }
}

/// PyTorch `nn.PixelShuffle(upscale)` (`DepthToSpace`): rearranges `[out_c * r^2, in_h, in_w]`
/// into `[out_c, in_h * r, in_w * r]` (used by Real-ESRGAN, SPAN, Swin2SR, EDSR).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn pixel_shuffle_2d_f32(
    src: &[f32],
    out_channels: usize,
    in_h: usize,
    in_w: usize,
    upscale: usize,
    dst: &mut [f32],
) {
    if out_channels == 0 || in_h == 0 || in_w == 0 || upscale == 0 {
        return;
    }
    let r = upscale;
    let r2 = r * r;
    let out_h = in_h * r;
    let out_w = in_w * r;
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;

    for oc in 0..out_channels {
        let dst_c = &mut dst[oc * out_hw..(oc + 1) * out_hw];
        for ry in 0..r {
            for rx in 0..r {
                let ic = oc * r2 + ry * r + rx;
                let src_c = &src[ic * in_hw..(ic + 1) * in_hw];
                for iy in 0..in_h {
                    let s_row = &src_c[iy * in_w..(iy + 1) * in_w];
                    let d_row = &mut dst_c[(iy * r + ry) * out_w..(iy * r + ry + 1) * out_w];
                    for (ix, &v) in s_row.iter().enumerate() {
                        d_row[ix * r + rx] = v;
                    }
                }
            }
        }
    }
}

/// Partitions a channels-last feature map `[h, w, dim]` into non-overlapping square windows
/// `[num_windows, win * win, dim]` with zero-padding when `h` or `w` is not divisible by `win`
/// (Swin / TinyViT / MobileSAM / SAM2).
///
/// Returns `(padded_h, padded_w, num_windows)`.
pub fn window_partition_2d_f32(
    src: &[f32],
    h: usize,
    w: usize,
    dim: usize,
    win: usize,
    dst: &mut Vec<f32>,
) -> (usize, usize, usize) {
    if h == 0 || w == 0 || dim == 0 || win == 0 {
        dst.clear();
        return (0, 0, 0);
    }
    let nwh = h.div_ceil(win);
    let nww = w.div_ceil(win);
    let pad_h = nwh * win;
    let pad_w = nww * win;
    let num_win = nwh * nww;
    let win_area = win * win;
    dst.resize(num_win * win_area * dim, 0.0);
    dst.fill(0.0);

    for wh in 0..nwh {
        for ww in 0..nww {
            let w_idx = wh * nww + ww;
            let w_base = w_idx * win_area * dim;
            for wy in 0..win {
                let sy = wh * win + wy;
                if sy >= h {
                    break;
                }
                for wx in 0..win {
                    let sx = ww * win + wx;
                    if sx >= w {
                        break;
                    }
                    let s_off = (sy * w + sx) * dim;
                    let d_off = w_base + (wy * win + wx) * dim;
                    dst[d_off..d_off + dim].copy_from_slice(&src[s_off..s_off + dim]);
                }
            }
        }
    }
    (pad_h, pad_w, num_win)
}

/// Inverse of [`window_partition_2d_f32`]: merges windows `[num_windows, win * win, dim]` back
/// into `[h, w, dim]`, cropping any right/bottom padding.
#[allow(clippy::too_many_arguments)]
pub fn window_unpartition_2d_f32(
    windows: &[f32],
    pad_h: usize,
    pad_w: usize,
    h: usize,
    w: usize,
    dim: usize,
    win: usize,
    dst: &mut [f32],
) {
    if h == 0 || w == 0 || dim == 0 || win == 0 {
        return;
    }
    let nwh = pad_h / win;
    let nww = pad_w / win;
    let win_area = win * win;

    for wh in 0..nwh {
        for ww in 0..nww {
            let w_idx = wh * nww + ww;
            let w_base = w_idx * win_area * dim;
            for wy in 0..win {
                let dy = wh * win + wy;
                if dy >= h {
                    break;
                }
                for wx in 0..win {
                    let dx = ww * win + wx;
                    if dx >= w {
                        break;
                    }
                    let s_off = w_base + (wy * win + wx) * dim;
                    let d_off = (dy * w + dx) * dim;
                    dst[d_off..d_off + dim].copy_from_slice(&windows[s_off..s_off + dim]);
                }
            }
        }
    }
}

/// SimCC 1D coordinate decoding (`RTMPose` / `MMPose`): returns `(argmax_index, max_score)` for
/// each of `num_keypoints` 1D logit rows in `logits[num_keypoints, bins]`.
pub fn simcc_argmax_1d_f32(
    logits: &[f32],
    num_keypoints: usize,
    bins: usize,
    out_indices: &mut [usize],
    out_scores: &mut [f32],
) {
    if bins == 0 {
        return;
    }
    for k in 0..num_keypoints {
        let row = &logits[k * bins..(k + 1) * bins];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        out_indices[k] = best_i;
        out_scores[k] = best_v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_resize_and_pooling_match_reference() {
        let src = [0.0f32, 1.0, 2.0, 3.0];
        let mut up = [0.0f32; 16];
        bilinear_resize_2d_f32(&src, 1, 2, 2, 4, 4, ResizeMode::PytorchHalfPixel, &mut up);
        assert!((up[0] - 0.0).abs() < 1e-6);
        assert!((up[15] - 3.0).abs() < 1e-6);

        let mut gap = [0.0f32; 2];
        global_avg_pool_2d_f32(&[1.0, 3.0, 5.0, 7.0, 2.0, 2.0, 4.0, 4.0], 2, 4, &mut gap);
        assert!((gap[0] - 4.0).abs() < 1e-6);
        assert!((gap[1] - 3.0).abs() < 1e-6);

        let mut avg = [0.0f32; 1];
        let mut max = [0.0f32; 1];
        avg_pool_2d_f32(&src, 1, 2, 2, 2, 2, 2, 2, 0, 0, true, &mut avg);
        max_pool_2d_f32(&src, 1, 2, 2, 2, 2, 2, 2, 0, 0, &mut max);
        assert!((avg[0] - 1.5).abs() < 1e-6);
        assert!((max[0] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn nearest_bicubic_focus_and_nms_work() {
        let src = [1.0f32, 2.0, 3.0, 4.0];
        let mut up = [0.0f32; 16];
        nearest_resize_2d_f32(&src, 1, 2, 2, 4, 4, &mut up);
        assert_eq!(up[0], 1.0);
        assert_eq!(up[1], 1.0);
        assert_eq!(up[5], 1.0);
        assert_eq!(up[15], 4.0);

        let mut bc_const = [0.0f32; 16];
        bicubic_resize_2d_f32(&[5.0f32; 4], 1, 2, 2, 4, 4, &mut bc_const);
        for &v in &bc_const {
            assert!((v - 5.0).abs() < 1e-5, "const bicubic={v}");
        }
        let mut bc = [0.0f32; 16];
        bicubic_resize_2d_f32(&src, 1, 2, 2, 4, 4, &mut bc);
        assert!((bc[0] - 0.6836).abs() < 1e-3, "bc[0]={}", bc[0]);
        assert!((bc[15] - 4.3164).abs() < 1e-3, "bc[15]={}", bc[15]);
        assert!(bc[15] > bc[0]);

        let img = [
            1.0f32, 2.0, 3.0, 4.0, // row 0
            5.0, 6.0, 7.0, 8.0, // row 1
            9.0, 10.0, 11.0, 12.0, // row 2
            13.0, 14.0, 15.0, 16.0, // row 3
        ];
        let mut foc = [0.0f32; 16];
        focus_2x2_f32(&img, 1, 4, 4, &mut foc);
        assert_eq!(&foc[0..4], &[1.0, 3.0, 9.0, 11.0]);
        assert_eq!(&foc[4..8], &[5.0, 7.0, 13.0, 15.0]);
        assert_eq!(&foc[8..12], &[2.0, 4.0, 10.0, 12.0]);
        assert_eq!(&foc[12..16], &[6.0, 8.0, 14.0, 16.0]);

        let boxes = [
            Box2d {
                x1: 0.0,
                y1: 0.0,
                x2: 10.0,
                y2: 10.0,
                score: 0.9,
                class_id: 1,
            },
            Box2d {
                x1: 1.0,
                y1: 1.0,
                x2: 11.0,
                y2: 11.0,
                score: 0.8,
                class_id: 1,
            },
            Box2d {
                x1: 1.0,
                y1: 1.0,
                x2: 11.0,
                y2: 11.0,
                score: 0.7,
                class_id: 2,
            },
        ];
        let kept_cw = nms_boxes(&boxes, 0.5, true);
        assert_eq!(kept_cw.len(), 2);
        let kept_agn = nms_boxes(&boxes, 0.5, false);
        assert_eq!(kept_agn.len(), 1);

        // PixelShuffle 2x: [4, 1, 1] -> [1, 2, 2]
        let mut ps = [0.0f32; 4];
        pixel_shuffle_2d_f32(&[1.0, 2.0, 3.0, 4.0], 1, 1, 1, 2, &mut ps);
        assert_eq!(ps, [1.0, 2.0, 3.0, 4.0]);

        // Window partition / unpartition roundtrip with non-divisible (3x5, win=2, dim=2)
        let feat: Vec<f32> = (0..3 * 5 * 2).map(|i| i as f32).collect();
        let mut wins = Vec::new();
        let (ph, pw, nw) = window_partition_2d_f32(&feat, 3, 5, 2, 2, &mut wins);
        assert_eq!((ph, pw, nw), (4, 6, 6));
        let mut recon = vec![0.0f32; feat.len()];
        window_unpartition_2d_f32(&wins, ph, pw, 3, 5, 2, 2, &mut recon);
        assert_eq!(recon, feat);

        // SE channel scale & SimCC argmax
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        se_channel_scale_2d_f32(&mut x, &[2.0, 0.5], 2, 2);
        assert_eq!(x, [2.0, 4.0, 1.5, 2.0]);
        let mut idx = [0usize; 2];
        let mut sc = [0.0f32; 2];
        simcc_argmax_1d_f32(&[0.1, 0.9, 0.2, -1.0, 0.0, 5.0], 2, 3, &mut idx, &mut sc);
        assert_eq!(idx, [1, 2]);
        assert!((sc[1] - 5.0).abs() < 1e-6);
    }
}
