//! 16-channel latent VAE decoding trait and lightweight built-in RGB decoder bridge
//! (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use tensa_core::Backend;

use crate::{
    config::VAE_SPATIAL_SCALE,
    error::{Result, ZImageError},
};

/// Official FLUX / Z-Image AutoencoderKL latent scaling factor.
pub const Z_IMAGE_VAE_SCALING_FACTOR: f32 = 0.3611;

/// Official FLUX / Z-Image AutoencoderKL latent shift factor.
pub const Z_IMAGE_VAE_SHIFT_FACTOR: f32 = 0.1159;

/// Decoded 8-bit sRGB image buffer (`[height, width, 3]`, row-major RGB24).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZImageRgb {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Packed RGB24 pixel bytes (`width * height * 3`).
    pub pixels_rgb: Vec<u8>,
}

/// Pluggable 16-channel latent-to-RGB VAE decoder interface for [`crate::ZImagePipeline`].
///
/// Downstream callers can attach a full FLUX / Z-Image AutoencoderKL decoder or use the
/// zero-weight [`LinearPreviewVaeDecoder`] for fast latent visualization and smoke testing.
pub trait LatentVaeDecoder<B: Backend>: Send + Sync {
    /// Decodes a channels-first `[16, lat_h, lat_w]` FP32 latent tensor into an RGB24 image of
    /// size `(lat_w * 8, lat_h * 8)`.
    ///
    /// # Errors
    ///
    /// Returns [`ZImageError`] on latent shape mismatch or non-finite inputs.
    fn decode_latent_to_rgb(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<ZImageRgb>;
}

/// Unscales a 16-channel FLUX / Z-Image latent in-place (`z = z / 0.3611 + 0.1159`).
pub fn unscale_latent_inplace(latent: &mut [f32]) {
    let inv_scale = 1.0_f32 / Z_IMAGE_VAE_SCALING_FACTOR;
    for v in latent {
        *v = (*v).mul_add(inv_scale, Z_IMAGE_VAE_SHIFT_FACTOR);
    }
}

/// Zero-weight 16-channel linear latent-to-RGB preview decoder implementing [`LatentVaeDecoder`].
///
/// Applies official FLUX/Z-Image latent unscaling (`z / 0.3611 + 0.1159`), projects the 16 latent
/// channels into approximate linear RGB via a calibrated 16x3 matrix, and nearest-upsamples by
/// `8x` to full output resolution.
#[derive(Debug, Clone, Copy, Default)]
pub struct LinearPreviewVaeDecoder;

/// Calibrated 16-channel FLUX latent-to-RGB preview projection weights `[16][3]`.
const FLUX_16CH_TO_RGB: [[f32; 3]; 16] = [
    [-0.0404, 0.0159, 0.0609],
    [0.0043, 0.0298, 0.0850],
    [-0.0328, -0.0749, -0.0503],
    [-0.0245, 0.0085, 0.0549],
    [0.0966, 0.0894, 0.0530],
    [0.0035, 0.0399, 0.0123],
    [0.0583, 0.1184, 0.1262],
    [-0.0191, -0.0206, -0.0306],
    [-0.0324, 0.0055, 0.1001],
    [0.0822, 0.0321, 0.0187],
    [-0.0041, -0.0038, 0.0374],
    [0.0814, 0.0260, 0.0138],
    [-0.0364, -0.0114, -0.0436],
    [-0.0896, -0.0581, -0.0814],
    [-0.0524, -0.0041, 0.0138],
    [-0.0157, -0.0135, -0.0035],
];

const FLUX_16CH_RGB_BIAS: [f32; 3] = [-0.0329, -0.0718, -0.0851];

impl<B: Backend> LatentVaeDecoder<B> for LinearPreviewVaeDecoder {
    fn decode_latent_to_rgb(
        &self,
        latent_chw: &[f32],
        lat_h: usize,
        lat_w: usize,
    ) -> Result<ZImageRgb> {
        let hw = lat_h
            .checked_mul(lat_w)
            .ok_or_else(|| ZImageError::InvalidInput("lat_h * lat_w overflow".to_owned()))?;
        let expected = hw
            .checked_mul(16)
            .ok_or_else(|| ZImageError::InvalidInput("latent element count overflow".to_owned()))?;
        if lat_h == 0 || lat_w == 0 || latent_chw.len() != expected {
            return Err(ZImageError::InvalidInput(format!(
                "expected {expected} floats for [16, {lat_h}, {lat_w}] latent, got {}",
                latent_chw.len()
            )));
        }
        let width = lat_w
            .checked_mul(VAE_SPATIAL_SCALE)
            .ok_or_else(|| ZImageError::InvalidInput("output width overflow".to_owned()))?;
        let height = lat_h
            .checked_mul(VAE_SPATIAL_SCALE)
            .ok_or_else(|| ZImageError::InvalidInput("output height overflow".to_owned()))?;
        let rgb_bytes = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| ZImageError::InvalidInput("RGB buffer size overflow".to_owned()))?;

        let inv_scale = 1.0_f32 / Z_IMAGE_VAE_SCALING_FACTOR;
        let mut coarse_rgb = vec![[0_u8; 3]; hw];
        for (idx, dst_px) in coarse_rgb.iter_mut().enumerate() {
            let mut rgb = FLUX_16CH_RGB_BIAS;
            for (ch, w) in FLUX_16CH_TO_RGB.iter().enumerate() {
                let raw = latent_chw[ch * hw + idx];
                if !raw.is_finite() {
                    return Err(ZImageError::Numerical(format!(
                        "non-finite latent value at channel {ch}, spatial index {idx}"
                    )));
                }
                let z = raw.mul_add(inv_scale, Z_IMAGE_VAE_SHIFT_FACTOR);
                rgb[0] = z.mul_add(w[0], rgb[0]);
                rgb[1] = z.mul_add(w[1], rgb[1]);
                rgb[2] = z.mul_add(w[2], rgb[2]);
            }
            for c in 0..3 {
                let s = ((rgb[c] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round();
                dst_px[c] = s as u8;
            }
        }

        let mut pixels_rgb = vec![0_u8; rgb_bytes];
        for y in 0..height {
            let sy = y / VAE_SPATIAL_SCALE;
            let row_off = y * width * 3;
            for x in 0..width {
                let sx = x / VAE_SPATIAL_SCALE;
                let px = coarse_rgb[sy * lat_w + sx];
                let dst = row_off + x * 3;
                pixels_rgb[dst] = px[0];
                pixels_rgb[dst + 1] = px[1];
                pixels_rgb[dst + 2] = px[2];
            }
        }

        Ok(ZImageRgb {
            width,
            height,
            pixels_rgb,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn preview_decoder_outputs_expected_resolution_and_rejects_bad_input() {
        let dec = LinearPreviewVaeDecoder;
        let latent = vec![0.25_f32; 16 * 4 * 6];
        let rgb = <LinearPreviewVaeDecoder as LatentVaeDecoder<tensa_cpu::CpuContext>>::decode_latent_to_rgb(
            &dec, &latent, 4, 6,
        )
        .expect("decode");
        assert_eq!(rgb.width, 48);
        assert_eq!(rgb.height, 32);
        assert_eq!(rgb.pixels_rgb.len(), 48 * 32 * 3);

        let mut bad = latent;
        bad[5] = f32::NAN;
        assert!(
            <LinearPreviewVaeDecoder as LatentVaeDecoder<tensa_cpu::CpuContext>>::decode_latent_to_rgb(
                &dec, &bad, 4, 6,
            )
            .is_err()
        );
    }
}
