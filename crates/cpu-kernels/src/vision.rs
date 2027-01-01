//! Pure-slice 2D vision primitives (`bilinear_resize_2d_f32`, `global_avg_pool_2d_f32`,
//! `avg_pool_2d_f32`, `max_pool_2d_f32`) in CHW layout (`clade:DES-605`).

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

/// Global average pooling over a single CHW tensor `[channels, spatial]` -> `[channels]`.
#[inline]
pub fn global_avg_pool_2d_f32(src: &[f32], channels: usize, spatial: usize, dst: &mut [f32]) {
    if channels == 0 || spatial == 0 {
        return;
    }
    let inv = 1.0 / (spatial as f32);
    for (c, out) in dst.iter_mut().take(channels).enumerate() {
        let mut s = 0.0f32;
        for &v in &src[c * spatial..(c + 1) * spatial] {
            s += v;
        }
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

/// 2D max pooling over a single CHW tensor `[channels, in_h, in_w]`.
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
    if stride_h == 0 || stride_w == 0 || kernel_h == 0 || kernel_w == 0 {
        return;
    }
    let oh = (in_h + 2 * pad_h).saturating_sub(kernel_h) / stride_h + 1;
    let ow = (in_w + 2 * pad_w).saturating_sub(kernel_w) / stride_w + 1;
    let in_hw = in_h * in_w;
    let out_hw = oh * ow;
    let in_h_i = in_h as isize;
    let in_w_i = in_w as isize;

    for c in 0..channels {
        let s_ch = &src[c * in_hw..(c + 1) * in_hw];
        let d_ch = &mut dst[c * out_hw..(c + 1) * out_hw];
        for y in 0..oh {
            let iy0 = (y * stride_h) as isize - pad_h as isize;
            for x in 0..ow {
                let ix0 = (x * stride_w) as isize - pad_w as isize;
                let mut best = f32::NEG_INFINITY;
                for ky in 0..kernel_h {
                    let iy = iy0 + ky as isize;
                    if iy < 0 || iy >= in_h_i {
                        continue;
                    }
                    let row = (iy as usize) * in_w;
                    for kx in 0..kernel_w {
                        let ix = ix0 + kx as isize;
                        if ix >= 0 && ix < in_w_i {
                            let v = s_ch[row + ix as usize];
                            if v > best {
                                best = v;
                            }
                        }
                    }
                }
                d_ch[y * ow + x] = best;
            }
        }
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
}
