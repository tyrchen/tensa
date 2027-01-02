//! Pure-slice normalization microkernels (`LayerNorm`, `RMSNorm`, `GroupNorm`, `InstanceNorm`,
//! `BatchNorm2d`, `LayerNorm2d` CHW) with 4-wide `wasm32::simd128` vectorization (`clade:DES-605`).

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_div, f32x4_extract_lane, f32x4_mul, f32x4_splat, f32x4_sqrt, f32x4_sub,
};

use crate::simd::sum_sq_f32;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::simd::{fma_x4, store_v4};

/// Vectorized sum and centered sum-of-squares `(mean, inv_std)` helper.
#[inline]
fn mean_and_inv_std(x: &[f32], eps: f32) -> (f32, f32) {
    let n = x.len();
    let inv_n = 1.0 / (n as f32);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (mean, var_sum) = {
        let (chunks, rem) = x.as_chunks::<4>();
        let mut vsum = f32x4_splat(0.0);
        for c in chunks {
            vsum = f32x4_add(vsum, f32x4(c[0], c[1], c[2], c[3]));
        }
        let mut s = f32x4_extract_lane::<0>(vsum)
            + f32x4_extract_lane::<1>(vsum)
            + f32x4_extract_lane::<2>(vsum)
            + f32x4_extract_lane::<3>(vsum);
        for &v in rem {
            s += v;
        }
        let m = s * inv_n;
        let vm = f32x4_splat(m);
        let mut vvar = f32x4_splat(0.0);
        for c in chunks {
            let d = f32x4_sub(f32x4(c[0], c[1], c[2], c[3]), vm);
            vvar = fma_x4(d, d, vvar);
        }
        let mut vs = f32x4_extract_lane::<0>(vvar)
            + f32x4_extract_lane::<1>(vvar)
            + f32x4_extract_lane::<2>(vvar)
            + f32x4_extract_lane::<3>(vvar);
        for &v in rem {
            let d = v - m;
            vs = d.mul_add(d, vs);
        }
        (m, vs)
    };
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let (mean, var_sum) = {
        let mut s = 0.0f32;
        for &v in x {
            s += v;
        }
        let m = s * inv_n;
        let mut vs = 0.0f32;
        for &v in x {
            let d = v - m;
            vs = d.mul_add(d, vs);
        }
        (m, vs)
    };
    (mean, 1.0 / (var_sum * inv_n + eps).sqrt())
}

/// Applies `x[i] = (x[i] - mean) * scale + shift` in place using 4-wide SIMD128 FMA on `wasm32`.
#[inline]
fn affine_shift_scale_inplace(x: &mut [f32], mean: f32, scale: f32, shift: f32) {
    let bias = (-mean).mul_add(scale, shift);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vs = f32x4_splat(scale);
        let vb = f32x4_splat(bias);
        let (chunks, rem) = x.as_chunks_mut::<4>();
        for c in chunks {
            let vx = f32x4(c[0], c[1], c[2], c[3]);
            store_v4(c, fma_x4(vx, vs, vb));
        }
        for v in rem {
            *v = v.mul_add(scale, bias);
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in x.iter_mut() {
            *v = v.mul_add(scale, bias);
        }
    }
}

/// In-place LayerNorm (`mean` + `var`, `eps`) with optional affine `weight` and `bias`
/// (4-wide SIMD128 on `wasm32`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
pub fn layer_norm_inplace(x: &mut [f32], weight: Option<&[f32]>, bias: Option<&[f32]>, eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let (mean, inv_std) = mean_and_inv_std(x, eps);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vm = f32x4_splat(mean);
        let vi = f32x4_splat(inv_std);
        match (weight, bias) {
            (Some(w), Some(b)) => {
                let (xc, xr) = x.as_chunks_mut::<4>();
                let (wc, wr) = w[..n].as_chunks::<4>();
                let (bc, br) = b[..n].as_chunks::<4>();
                for ((c, cw), cb) in xc.iter_mut().zip(wc.iter()).zip(bc.iter()) {
                    let norm = f32x4_mul(f32x4_sub(f32x4(c[0], c[1], c[2], c[3]), vm), vi);
                    let vw = f32x4(cw[0], cw[1], cw[2], cw[3]);
                    let vb = f32x4(cb[0], cb[1], cb[2], cb[3]);
                    store_v4(c, fma_x4(norm, vw, vb));
                }
                for ((v, &wi), &bi) in xr.iter_mut().zip(wr.iter()).zip(br.iter()) {
                    *v = ((*v - mean) * inv_std).mul_add(wi, bi);
                }
            }
            (Some(w), None) => {
                let (xc, xr) = x.as_chunks_mut::<4>();
                let (wc, wr) = w[..n].as_chunks::<4>();
                for (c, cw) in xc.iter_mut().zip(wc.iter()) {
                    let norm = f32x4_mul(f32x4_sub(f32x4(c[0], c[1], c[2], c[3]), vm), vi);
                    let vw = f32x4(cw[0], cw[1], cw[2], cw[3]);
                    store_v4(c, f32x4_mul(norm, vw));
                }
                for (v, &wi) in xr.iter_mut().zip(wr.iter()) {
                    *v = (*v - mean) * inv_std * wi;
                }
            }
            (None, Some(b)) => {
                let (xc, xr) = x.as_chunks_mut::<4>();
                let (bc, br) = b[..n].as_chunks::<4>();
                for (c, cb) in xc.iter_mut().zip(bc.iter()) {
                    let norm = f32x4_mul(f32x4_sub(f32x4(c[0], c[1], c[2], c[3]), vm), vi);
                    let vb = f32x4(cb[0], cb[1], cb[2], cb[3]);
                    store_v4(c, f32x4_add(norm, vb));
                }
                for (v, &bi) in xr.iter_mut().zip(br.iter()) {
                    *v = (*v - mean) * inv_std + bi;
                }
            }
            (None, None) => affine_shift_scale_inplace(x, mean, inv_std, 0.0),
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..n {
            let w = weight.map_or(1.0, |ws| ws[i]);
            let b = bias.map_or(0.0, |bs| bs[i]);
            x[i] = ((x[i] - mean) * inv_std).mul_add(w, b);
        }
    }
}

/// In-place RMSNorm (`x[i] = x[i] * inv_rms * weight[i]`, 4-wide SIMD128 on `wasm32`).
#[inline]
pub fn rms_norm_inplace(x: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_rms = 1.0 / (sum_sq_f32(x) / (n as f32) + eps).sqrt();
    if let Some(w) = weight {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let vi = f32x4_splat(inv_rms);
            let (xc, xr) = x.as_chunks_mut::<4>();
            let (wc, wr) = w[..n].as_chunks::<4>();
            for (c, cw) in xc.iter_mut().zip(wc.iter()) {
                let vx = f32x4_mul(f32x4(c[0], c[1], c[2], c[3]), vi);
                let vw = f32x4(cw[0], cw[1], cw[2], cw[3]);
                store_v4(c, f32x4_mul(vx, vw));
            }
            for (v, &wi) in xr.iter_mut().zip(wr.iter()) {
                *v = *v * inv_rms * wi;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for (v, &wi) in x.iter_mut().zip(w.iter()) {
            *v = *v * inv_rms * wi;
        }
    } else {
        crate::simd::scale_slice_f32(x, inv_rms);
    }
}

/// Out-of-place RMSNorm (`dst[i] = src[i] * inv_rms * weight[i]`, 4-wide SIMD128 on `wasm32`).
#[inline]
pub fn rms_norm_into(src: &[f32], dst: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let inv_rms = 1.0 / (sum_sq_f32(&src[..n]) / (n as f32) + eps).sqrt();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vi = f32x4_splat(inv_rms);
        let (sc, sr) = src[..n].as_chunks::<4>();
        let (dc, dr) = dst[..n].as_chunks_mut::<4>();
        if let Some(w) = weight {
            let (wc, wr) = w[..n].as_chunks::<4>();
            for ((d, s), cw) in dc.iter_mut().zip(sc.iter()).zip(wc.iter()) {
                let vs = f32x4_mul(f32x4(s[0], s[1], s[2], s[3]), vi);
                let vw = f32x4(cw[0], cw[1], cw[2], cw[3]);
                store_v4(d, f32x4_mul(vs, vw));
            }
            for ((d, &s), &wi) in dr.iter_mut().zip(sr.iter()).zip(wr.iter()) {
                *d = s * inv_rms * wi;
            }
        } else {
            for (d, s) in dc.iter_mut().zip(sc.iter()) {
                store_v4(d, f32x4_mul(f32x4(s[0], s[1], s[2], s[3]), vi));
            }
            for (d, &s) in dr.iter_mut().zip(sr.iter()) {
                *d = s * inv_rms;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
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

/// In-place `GroupNorm` over a single CHW sample `[channels, spatial]` (4-wide SIMD128 on
/// `wasm32`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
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

    for g in 0..num_groups {
        let c0 = g * c_per_g;
        let g_slice = &mut x[c0 * spatial..(c0 + c_per_g) * spatial];
        let (mean, inv_std) = mean_and_inv_std(g_slice, eps);
        for dc in 0..c_per_g {
            let c = c0 + dc;
            let scale = weight.map_or(inv_std, |w| inv_std * w[c]);
            let shift = bias.map_or(0.0, |b| b[c]);
            affine_shift_scale_inplace(
                &mut g_slice[dc * spatial..(dc + 1) * spatial],
                mean,
                scale,
                shift,
            );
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

/// In-place inference `BatchNorm` over a single CHW/CL sample `[channels, spatial]` (4-wide
/// SIMD128 on `wasm32`).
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
        affine_shift_scale_inplace(&mut x[c * spatial..(c + 1) * spatial], mean, scale, shift);
    }
}

/// In-place 2D CHW per-pixel channel LayerNorm (`[channels, spatial]`, normalizing across
/// `channels` at each spatial position `s`) matching SAM / MobileSAM / ConvNeXt `LayerNorm2d`.
/// Processes 4 spatial pixels simultaneously via contiguous 16-byte SIMD128 loads on `wasm32`.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[cfg_attr(not(target_arch = "wasm32"), inline)]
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

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut s = 0usize;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let vinv_c = f32x4_splat(inv_c);
        let veps = f32x4_splat(eps);
        let vone = f32x4_splat(1.0);
        while s + 4 <= spatial {
            let mut vsum = f32x4_splat(0.0);
            for c in 0..channels {
                let p = &x[c * spatial + s..c * spatial + s + 4];
                vsum = f32x4_add(vsum, f32x4(p[0], p[1], p[2], p[3]));
            }
            let vmean = f32x4_mul(vsum, vinv_c);
            let mut vvar = f32x4_splat(0.0);
            for c in 0..channels {
                let p = &x[c * spatial + s..c * spatial + s + 4];
                let d = f32x4_sub(f32x4(p[0], p[1], p[2], p[3]), vmean);
                vvar = fma_x4(d, d, vvar);
            }
            let vinv_std = f32x4_div(vone, f32x4_sqrt(fma_x4(vvar, vinv_c, veps)));
            for c in 0..channels {
                let p = &mut x[c * spatial + s..c * spatial + s + 4];
                let vx = f32x4(p[0], p[1], p[2], p[3]);
                let vnorm = f32x4_mul(f32x4_sub(vx, vmean), vinv_std);
                let vw = f32x4_splat(weight.map_or(1.0, |ws| ws[c]));
                let vb = f32x4_splat(bias.map_or(0.0, |bs| bs[c]));
                if let Ok(a) = <&mut [f32; 4]>::try_from(p) {
                    store_v4(a, fma_x4(vnorm, vw, vb));
                }
            }
            s += 4;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let s = 0usize;

    for pos in s..spatial {
        let mut sum = 0.0f32;
        for c in 0..channels {
            sum += x[c * spatial + pos];
        }
        let mean = sum * inv_c;
        let mut var_sum = 0.0f32;
        for c in 0..channels {
            let d = x[c * spatial + pos] - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * inv_c + eps).sqrt();
        for c in 0..channels {
            let idx = c * spatial + pos;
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
