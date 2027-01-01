//! Pure-slice normalization microkernels (`LayerNorm`, `RMSNorm`, `GroupNorm`, `BatchNorm2d`
//! inference) (`clade:DES-605`).

use crate::simd::sum_sq_f32;

/// In-place LayerNorm (`mean` + `var`, `eps`) with optional affine `weight` and `bias`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn layer_norm_inplace(x: &mut [f32], weight: Option<&[f32]>, bias: Option<&[f32]>, eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f32);
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var_sum += d * d;
    }
    let inv_std = 1.0 / (var_sum * inv_n + eps).sqrt();
    for i in 0..n {
        let w = weight.map_or(1.0, |ws| ws[i]);
        let b = bias.map_or(0.0, |bs| bs[i]);
        x[i] = (x[i] - mean) * inv_std * w + b;
    }
}

/// In-place RMSNorm (`x[i] = x[i] * inv_rms * weight[i]`).
#[inline]
pub fn rms_norm_inplace(x: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_rms = 1.0 / (sum_sq_f32(x) / (n as f32) + eps).sqrt();
    if let Some(w) = weight {
        for (v, &wi) in x.iter_mut().zip(w.iter()) {
            *v = *v * inv_rms * wi;
        }
    } else {
        for v in x.iter_mut() {
            *v *= inv_rms;
        }
    }
}

/// Out-of-place RMSNorm (`dst[i] = src[i] * inv_rms * weight[i]`).
#[inline]
pub fn rms_norm_into(src: &[f32], dst: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let inv_rms = 1.0 / (sum_sq_f32(&src[..n]) / (n as f32) + eps).sqrt();
    if let Some(w) = weight {
        for i in 0..n {
            dst[i] = src[i] * inv_rms * w[i];
        }
    } else {
        for i in 0..n {
            dst[i] = src[i] * inv_rms;
        }
    }
}

/// In-place `GroupNorm` over a single CHW sample `[channels, spatial]`.
#[inline]
pub fn group_norm_inplace(
    x: &mut [f32],
    channels: usize,
    spatial: usize,
    num_groups: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    if channels == 0 || spatial == 0 || num_groups == 0 || !channels.is_multiple_of(num_groups) {
        return;
    }
    let c_per_g = channels / num_groups;
    let group_elems = c_per_g * spatial;
    let inv_n = 1.0 / (group_elems as f32);

    for g in 0..num_groups {
        let c0 = g * c_per_g;
        let g_slice = &mut x[c0 * spatial..(c0 + c_per_g) * spatial];
        let mut sum = 0.0f32;
        for &v in g_slice.iter() {
            sum += v;
        }
        let mean = sum * inv_n;
        let mut var_sum = 0.0f32;
        for &v in g_slice.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * inv_n + eps).sqrt();
        for dc in 0..c_per_g {
            let c = c0 + dc;
            let scale = weight.map_or(inv_std, |w| inv_std * w[c]);
            let shift = bias.map_or(0.0, |b| b[c]);
            let ch = &mut g_slice[dc * spatial..(dc + 1) * spatial];
            for v in ch.iter_mut() {
                *v = (*v - mean) * scale + shift;
            }
        }
    }
}

/// In-place `InstanceNorm` over a single CHW sample `[channels, spatial]` (equivalent to
/// `GroupNorm` with `num_groups == channels`).
#[inline]
pub fn instance_norm_inplace(
    x: &mut [f32],
    channels: usize,
    spatial: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    group_norm_inplace(x, channels, spatial, channels, weight, bias, eps);
}

/// In-place inference `BatchNorm` over a single CHW/CL sample `[channels, spatial]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_infer_inplace(
    x: &mut [f32],
    channels: usize,
    spatial: usize,
    running_mean: &[f32],
    running_var: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    if channels == 0 || spatial == 0 {
        return;
    }
    for c in 0..channels {
        let mean = running_mean[c];
        let inv_std = 1.0 / (running_var[c] + eps).sqrt();
        let scale = weight.map_or(inv_std, |w| inv_std * w[c]);
        let shift = bias.map_or(0.0, |b| b[c]);
        let ch = &mut x[c * spatial..(c + 1) * spatial];
        for v in ch.iter_mut() {
            *v = (*v - mean) * scale + shift;
        }
    }
}

/// In-place 2D CHW per-pixel channel LayerNorm (`[channels, spatial]`, normalizing across
/// `channels` at each spatial position `s`) matching SAM / MobileSAM / ConvNeXt `LayerNorm2d`.
#[inline]
pub fn layer_norm_2d_chw_inplace(
    x: &mut [f32],
    channels: usize,
    spatial: usize,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) {
    if channels == 0 || spatial == 0 {
        return;
    }
    let inv_c = 1.0 / (channels as f32);
    for s in 0..spatial {
        let mut sum = 0.0f32;
        for c in 0..channels {
            sum += x[c * spatial + s];
        }
        let mean = sum * inv_c;
        let mut var_sum = 0.0f32;
        for c in 0..channels {
            let d = x[c * spatial + s] - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * inv_c + eps).sqrt();
        for c in 0..channels {
            let idx = c * spatial + s;
            let norm = (x[idx] - mean) * inv_std;
            let w = weight.map_or(1.0, |ws| ws[c]);
            let b = bias.map_or(0.0, |bs| bs[c]);
            x[idx] = norm.mul_add(w, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_rms_group_and_batch_norm_verify() {
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let b = [0.0f32; 4];
        layer_norm_inplace(&mut x, Some(&w), Some(&b), 1e-5);
        let mean: f32 = x.iter().sum::<f32>() / 4.0;
        let var: f32 = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-4);

        let src = [3.0f32, 4.0];
        let mut dst = [0.0f32; 2];
        rms_norm_into(&src, &mut dst, None, 0.0);
        let rms = (12.5f32).sqrt();
        assert!((dst[0] - 3.0 / rms).abs() < 1e-5);
        assert!((dst[1] - 4.0 / rms).abs() < 1e-5);

        let mut g = [1.0f32, 3.0, 5.0, 7.0, 2.0, 2.0, 4.0, 4.0];
        group_norm_inplace(&mut g, 4, 2, 2, None, None, 1e-5);
        assert!((g[0..4].iter().sum::<f32>()).abs() < 1e-5);
        assert!((g[4..8].iter().sum::<f32>()).abs() < 1e-5);

        let mut bn = [2.0f32, 4.0, 6.0, 8.0];
        batch_norm_infer_inplace(&mut bn, 2, 2, &[3.0, 7.0], &[1.0, 4.0], None, None, 0.0);
        assert!((bn[0] + 1.0).abs() < 1e-5);
        assert!((bn[1] - 1.0).abs() < 1e-5);
        assert!((bn[2] + 0.5).abs() < 1e-5);
        assert!((bn[3] - 0.5).abs() < 1e-5);

        let mut ln2d = [1.0f32, 10.0, 3.0, 20.0]; // [C=2, S=2]
        layer_norm_2d_chw_inplace(&mut ln2d, 2, 2, None, None, 1e-6);
        assert!((ln2d[0] + 1.0).abs() < 1e-4);
        assert!((ln2d[2] - 1.0).abs() < 1e-4);
        assert!((ln2d[1] + 1.0).abs() < 1e-4);
        assert!((ln2d[3] - 1.0).abs() < 1e-4);
    }
}
