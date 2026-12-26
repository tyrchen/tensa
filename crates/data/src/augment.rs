//! Deterministic Vision & Audio data augmentations (`horizontal_flip_chw`, `crop_chw`,
//! `normalize_chw`, `spec_augment_mask`) (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

/// Flips a CHW `[C, H, W]` image horizontally in-place.
pub fn horizontal_flip_chw(pixels: &mut [f32], channels: usize, height: usize, width: usize) {
    for c in 0..channels {
        for y in 0..height {
            let row_base = (c * height + y) * width;
            pixels[row_base..row_base + width].reverse();
        }
    }
}

/// Crops `[C, H, W]` starting at `(top, left)` to `[C, crop_h, crop_w]`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn crop_chw(
    pixels: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    top: usize,
    left: usize,
    crop_h: usize,
    crop_w: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; channels * crop_h * crop_w];
    for c in 0..channels {
        for y in 0..crop_h {
            let src_off = (c * height + top + y) * width + left;
            let dst_off = (c * crop_h + y) * crop_w;
            out[dst_off..dst_off + crop_w].copy_from_slice(&pixels[src_off..src_off + crop_w]);
        }
    }
    out
}

/// Per-channel standardization `(x - mean[c]) / std[c]` in-place on `[C, H, W]`.
pub fn normalize_chw(pixels: &mut [f32], mean: &[f32], std: &[f32], height: usize, width: usize) {
    let hw = height * width;
    for (c, (&m, &s)) in mean.iter().zip(std).enumerate() {
        let inv_s = 1.0 / s.max(1e-8);
        for v in &mut pixels[c * hw..(c + 1) * hw] {
            *v = (*v - m) * inv_s;
        }
    }
}

/// SpecAugment time + frequency masking in-place on a spectrogram `[frames, freq_bins]`.
pub fn spec_augment_mask(
    spec: &mut [f32],
    frames: usize,
    freq_bins: usize,
    time_mask: (usize, usize),
    freq_mask: (usize, usize),
) {
    let (t0, t_len) = time_mask;
    let t0 = t0.min(frames);
    for t in t0..t0.saturating_add(t_len).min(frames) {
        spec[t * freq_bins..(t + 1) * freq_bins].fill(0.0);
    }
    let (f0, f_len) = freq_mask;
    let f0 = f0.min(freq_bins);
    let f1 = f0.saturating_add(f_len).min(freq_bins);
    for t in 0..frames {
        spec[t * freq_bins + f0..t * freq_bins + f1].fill(0.0);
    }
}
