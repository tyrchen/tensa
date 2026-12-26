//! Pure-Rust exact replicas of PyTorch `F.interpolate(..., mode='bicubic', antialias=True)` and
//! `F.interpolate(..., mode='linear', align_corners=False)` used once at load time to precompute
//! fixed 2048x2048 positional embeddings for SAM-ViT-B and CLIP-L-14 (`clade:DES-401`).

/// Evaluates Keys' cubic convolution kernel (`a = -0.75`, matching PyTorch `bicubic`).
#[inline]
fn cubic_weight(x: f64) -> f64 {
    const A: f64 = -0.75;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        (((A * ax - 5.0 * A) * ax) + 8.0 * A) * ax - 4.0 * A
    } else {
        0.0
    }
}

/// Computes normalized 1D bicubic resampling weights matching PyTorch
/// `F.interpolate(..., mode='bicubic', align_corners=False, antialias=True)`.
fn build_bicubic_1d_weights(src_len: usize, dst_len: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = src_len as f64 / dst_len as f64;
    let inv_scale = if scale > 1.0 { 1.0 / scale } else { 1.0 };
    let support = 2.0 * scale.max(1.0);
    let mut table = Vec::with_capacity(dst_len);

    for out_i in 0..dst_len {
        let center = (out_i as f64 + 0.5) * scale - 0.5;
        let xmin = ((center - support).floor() as isize).max(0);
        let xmax = ((center + support).ceil() as isize).min(src_len as isize - 1);

        let mut weights = Vec::with_capacity((xmax - xmin + 1).max(1) as usize);
        let mut sum = 0.0f64;
        for src_i in xmin..=xmax {
            let w = cubic_weight((src_i as f64 - center) * inv_scale);
            weights.push(w);
            sum += w;
        }
        if sum.abs() > 1e-12 {
            for w in &mut weights {
                *w /= sum;
            }
        }
        table.push((xmin as usize, weights));
    }
    table
}

/// 2D bicubic interpolation over an `[src_h, src_w, C]` row-major `f32` grid -> `[dst_h, dst_w,
/// C]`.
#[must_use]
pub fn interpolate_2d_bicubic_hwc(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    channels: usize,
) -> Vec<f32> {
    if src_h == dst_h && src_w == dst_w {
        return src.to_vec();
    }

    let w_x = build_bicubic_1d_weights(src_w, dst_w);
    let w_y = build_bicubic_1d_weights(src_h, dst_h);

    // Pass 1: horizontal `[src_h, dst_w, C]`
    let mut tmp = vec![0.0f32; src_h * dst_w * channels];
    for y in 0..src_h {
        let src_row_base = y * src_w * channels;
        let tmp_row_base = y * dst_w * channels;
        for (x_out, (x_start, weights)) in w_x.iter().enumerate() {
            let dst_base = tmp_row_base + x_out * channels;
            for (k, &w) in weights.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let wf = w as f32;
                let s_base = src_row_base + (x_start + k) * channels;
                for c in 0..channels {
                    tmp[dst_base + c] += src[s_base + c] * wf;
                }
            }
        }
    }

    // Pass 2: vertical `[dst_h, dst_w, C]`
    let mut out = vec![0.0f32; dst_h * dst_w * channels];
    for (y_out, (y_start, weights)) in w_y.iter().enumerate() {
        let dst_row_base = y_out * dst_w * channels;
        for (k, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let wf = w as f32;
            let t_row_base = (y_start + k) * dst_w * channels;
            for i in 0..(dst_w * channels) {
                out[dst_row_base + i] += tmp[t_row_base + i] * wf;
            }
        }
    }
    out
}

/// 1D linear interpolation matching PyTorch `F.interpolate(..., mode='linear',
/// align_corners=False)` over `[src_len, C]` -> `[dst_len, C]`.
#[must_use]
pub fn interpolate_1d_linear(
    src: &[f32],
    src_len: usize,
    dst_len: usize,
    channels: usize,
) -> Vec<f32> {
    if src_len == dst_len {
        return src.to_vec();
    }
    let scale = src_len as f64 / dst_len as f64;
    let mut out = vec![0.0f32; dst_len * channels];
    for i in 0..dst_len {
        let pos = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (src_len - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(src_len - 1);
        let t = (pos - lo as f64) as f32;
        let one_minus_t = 1.0 - t;
        let dst_off = i * channels;
        let lo_off = lo * channels;
        let hi_off = hi * channels;
        for c in 0..channels {
            out[dst_off + c] = src[lo_off + c] * one_minus_t + src[hi_off + c] * t;
        }
    }
    out
}

/// Converts an `f32` slice into `half::bf16` for direct GPU upload.
#[must_use]
pub fn f32_to_bf16_vec(src: &[f32]) -> Vec<half::bf16> {
    src.iter().map(|&v| half::bf16::from_f32(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_1d_preserves_constant_field() {
        let src = vec![3.5f32; 127 * 4];
        let dst = interpolate_1d_linear(&src, 127, 255, 4);
        assert_eq!(dst.len(), 255 * 4);
        assert!(dst.iter().all(|&v| (v - 3.5).abs() < 1e-5));
    }

    #[test]
    fn bicubic_2d_preserves_constant_field() {
        let src = vec![-1.25f32; 16 * 16 * 8];
        let dst = interpolate_2d_bicubic_hwc(&src, 16, 16, 32, 32, 8);
        assert_eq!(dst.len(), 32 * 32 * 8);
        assert!(dst.iter().all(|&v| (v - (-1.25)).abs() < 1e-4));
    }
}
