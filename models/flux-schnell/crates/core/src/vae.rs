//! FLUX AutoencoderKL 2D VAE helpers and bridge onto
//! [`tensa_model_kit::diffusion::AutoencoderKlDecoder`].

use std::path::Path;

use half::{bf16, f16};
use safetensors::Dtype;
pub use tensa_model_kit::diffusion::{
    AutoencoderKlConfig, AutoencoderKlDecoder,
    DEFAULT_VAE_SCALING_FACTOR as FLUX_VAE_SCALING_FACTOR,
    DEFAULT_VAE_SHIFT_FACTOR as FLUX_VAE_SHIFT_FACTOR, VaeTileConfig,
};
use tensa_model_kit::weight_loader::WeightSource;

use crate::{FluxError, Result};

/// Unpatchifies FLUX 2×2 packed latent tokens `[lat_h * lat_w, 64]` into channels-first
/// `[16, lat_h * 2, lat_w * 2]` and applies official FLUX latent unscaling (`z / 0.3611 + 0.1159`).
///
/// # Errors
/// Returns [`FluxError::InvalidConfig`] if `tokens.len() != lat_h * lat_w * 64`.
pub fn unpatchify_and_unscale_latent(
    tokens: &[f32],
    lat_h: usize,
    lat_w: usize,
) -> Result<Vec<f32>> {
    let expected = lat_h * lat_w * 64;
    if tokens.len() != expected {
        return Err(FluxError::InvalidConfig(format!(
            "expected {expected} packed latent floats for {lat_h}x{lat_w}x64, got {}",
            tokens.len()
        )));
    }
    let (h, w) = (lat_h * 2, lat_w * 2);
    let mut out = vec![0.0_f32; 16 * h * w];
    for ly in 0..lat_h {
        for lx in 0..lat_w {
            let tok = (ly * lat_w + lx) * 64;
            for c in 0..16 {
                for py in 0..2 {
                    for px in 0..2 {
                        let val = tokens[tok + (c * 2 + py) * 2 + px] / FLUX_VAE_SCALING_FACTOR
                            + FLUX_VAE_SHIFT_FACTOR;
                        out[(c * h + ly * 2 + py) * w + lx * 2 + px] = val;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Applies GroupNorm (`eps = 1e-6`) + optional SiLU activation to `[C, H, W]`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn group_norm_silu_chw(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    groups: usize,
    weight: &[f32],
    bias: &[f32],
    silu: bool,
) -> Vec<f32> {
    let hw = h * w;
    let g_size = (c / groups.max(1)).max(1);
    let mut out = vec![0.0_f32; x.len()];
    for g in 0..groups {
        let (c0, c1) = (g * g_size, ((g + 1) * g_size).min(c));
        let slice = &x[c0 * hw..c1 * hw];
        let n = slice.len() as f64;
        let mean = (slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n) as f32;
        let var = slice
            .iter()
            .map(|&v| f64::from(v - mean).powi(2))
            .sum::<f64>()
            / n;
        let inv_std = ((var as f32) + 1e-6).sqrt().recip();
        for ch in c0..c1 {
            let (gamma, beta) = (
                weight.get(ch).copied().unwrap_or(1.0),
                bias.get(ch).copied().unwrap_or(0.0),
            );
            for i in 0..hw {
                let idx = ch * hw + i;
                let mut v = (x[idx] - mean) * inv_std * gamma + beta;
                if silu {
                    v /= 1.0 + (-v).exp();
                }
                out[idx] = v;
            }
        }
    }
    out
}

/// Nearest-neighbor 2× spatial upsample `[C, H, W] -> [C, 2*H, 2*W]`.
#[must_use]
pub fn upsample_nearest_2x_chw(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let (h2, w2) = (h * 2, w * 2);
    let mut out = vec![0.0_f32; c * h2 * w2];
    for ch in 0..c {
        let (src_c, dst_c) = (ch * h * w, ch * h2 * w2);
        for y in 0..h2 {
            for x_pos in 0..w2 {
                out[dst_c + y * w2 + x_pos] = x[src_c + (y / 2) * w + (x_pos / 2)];
            }
        }
    }
    out
}

/// Validated metadata summary of a loaded FLUX `ae.safetensors` AutoencoderKL checkpoint.
#[derive(Debug, Clone)]
pub struct FluxVaeSummary {
    /// Number of decoder tensors discovered in `ae.safetensors`.
    pub decoder_tensors: usize,
    /// Latent channel count inferred from `decoder.conv_in.weight` (16 for FLUX.1).
    pub latent_channels: usize,
}

/// Validates a FLUX `ae.safetensors` checkpoint on disk via [`WeightSource`] header inspection
/// (zero full-file allocation) and returns its [`FluxVaeSummary`].
///
/// # Errors
/// Returns [`FluxError::Io`] or [`FluxError::Safetensors`] if the file is missing or malformed.
pub fn inspect_flux_vae(path: &Path) -> Result<FluxVaeSummary> {
    if !path.is_file() {
        return Err(FluxError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("VAE checkpoint is not a readable file: {}", path.display()),
        )));
    }
    let src = WeightSource::open_safetensors(path)
        .map_err(|e| FluxError::Safetensors(format!("invalid ae.safetensors: {e}")))?;
    let repo = src
        .as_safetensors()
        .ok_or_else(|| FluxError::Safetensors("expected safetensors VAE source".to_owned()))?;
    let decoder_tensors = repo
        .tensor_names()
        .filter(|n| n.starts_with("decoder."))
        .count();
    let latent_channels = src
        .tensor_shape("decoder.conv_in.weight")
        .and_then(|s| s.get(1).copied())
        .unwrap_or(16);
    Ok(FluxVaeSummary {
        decoder_tensors,
        latent_channels,
    })
}

fn decode_chunks<const N: usize>(
    bytes: &[u8],
    label: &str,
    map: impl Fn([u8; N]) -> f32,
) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(N) {
        return Err(FluxError::Safetensors(format!("unaligned {label} tensor")));
    }
    Ok(bytes.as_chunks::<N>().0.iter().copied().map(map).collect())
}

/// Decodes a tensor slice (`F32`/`BF16`/`F16`) to `Vec<f32>`.
///
/// # Errors
/// Returns [`FluxError::Safetensors`] on unsupported dtype or misaligned byte length.
pub fn decode_vae_tensor_f32(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => decode_chunks(bytes, "F32", f32::from_le_bytes),
        Dtype::BF16 => decode_chunks(bytes, "BF16", |c| bf16::from_le_bytes(c).to_f32()),
        Dtype::F16 => decode_chunks(bytes, "F16", |c| f16::from_le_bytes(c).to_f32()),
        other => Err(FluxError::Safetensors(format!(
            "unsupported tensor dtype {other:?}"
        ))),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn unpatchify_and_upsample_produce_expected_shapes() {
        let tokens = vec![0.0_f32; 2 * 3 * 64];
        let z = unpatchify_and_unscale_latent(&tokens, 2, 3).unwrap();
        assert_eq!(z.len(), 16 * 4 * 6);
        assert!((z[0] - FLUX_VAE_SHIFT_FACTOR).abs() < 1e-6);
        assert_eq!(upsample_nearest_2x_chw(&z, 16, 4, 6).len(), 16 * 8 * 12);
        assert_eq!(
            group_norm_silu_chw(&z, 16, 4, 6, 4, &[1.0; 16], &[0.0; 16], true).len(),
            z.len()
        );
    }
}
