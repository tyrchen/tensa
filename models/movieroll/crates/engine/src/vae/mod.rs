//! HunyuanVideo-1.5 `AutoencoderKLConv3D` streaming 3D Causal VAE (`16x16x4`, `32ch`,
//! `scaling_factor = 1.03682`) (`clade:DES-578` §5).

pub mod tcache;

use std::path::Path;

use serde::{Deserialize, Serialize};
pub use tcache::{
    AttentionTCache, ConvTCache, DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES, DecoderStreamState,
};

use crate::core::error::{MovieRollError, Result};

/// One decoded RGB24 video frame (`[height, width, 3]`, row-major).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    /// Frame width in pixels.
    pub width: usize,
    /// Frame height in pixels.
    pub height: usize,
    /// Interleaved RGB24 pixel bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

impl RgbFrame {
    /// Constructs a validated RGB24 frame.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] on byte-length mismatch.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(3))
            .ok_or_else(|| {
                MovieRollError::InvalidConfig("RGB frame dimensions overflow".to_owned())
            })?;
        if rgb.len() != expected {
            return Err(MovieRollError::InvalidConfig(format!(
                "RGB frame length ({}) != {width} * {height} * 3 ({expected})",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// Configuration matching `tencent/HunyuanVideo-1.5/vae/config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct VaeConfig {
    /// Channel widths per resolution stage (`[128, 256, 512, 1024, 1024]`).
    #[serde(default = "default_block_out_channels")]
    pub block_out_channels: Vec<usize>,
    /// Spatial compression factor (`16`).
    #[serde(default = "default_ffactor_spatial")]
    pub ffactor_spatial: usize,
    /// Temporal compression factor (`4`).
    #[serde(default = "default_ffactor_temporal")]
    pub ffactor_temporal: usize,
    /// Input RGB channels (`3`).
    #[serde(default = "default_rgb_channels")]
    pub in_channels: usize,
    /// Output RGB channels (`3`).
    #[serde(default = "default_rgb_channels")]
    pub out_channels: usize,
    /// Latent channels (`32`).
    #[serde(default = "default_latent_channels")]
    pub latent_channels: usize,
    /// Residual layers per block (`2`).
    #[serde(default = "default_layers_per_block")]
    pub layers_per_block: usize,
    /// Latent scaling factor (`1.03682`).
    #[serde(default = "default_scaling_factor")]
    pub scaling_factor: f32,
    /// Optional latent shift factor (`None` for HunyuanVideo-1.5).
    #[serde(default)]
    pub shift_factor: Option<f32>,
    /// Whether spatial/temporal downsampling uses channel-averaged residual shortcuts.
    #[serde(default = "default_true")]
    pub downsample_match_channel: bool,
    /// Whether spatial/temporal upsampling uses channel-replicated residual shortcuts.
    #[serde(default = "default_true")]
    pub upsample_match_channel: bool,
}

fn default_block_out_channels() -> Vec<usize> {
    vec![128, 256, 512, 1024, 1024]
}
const fn default_ffactor_spatial() -> usize {
    16
}
const fn default_ffactor_temporal() -> usize {
    4
}
const fn default_rgb_channels() -> usize {
    3
}
const fn default_latent_channels() -> usize {
    32
}
const fn default_layers_per_block() -> usize {
    2
}
const fn default_scaling_factor() -> f32 {
    1.036_82
}
const fn default_true() -> bool {
    true
}

impl Default for VaeConfig {
    fn default() -> Self {
        Self {
            block_out_channels: default_block_out_channels(),
            ffactor_spatial: default_ffactor_spatial(),
            ffactor_temporal: default_ffactor_temporal(),
            in_channels: default_rgb_channels(),
            out_channels: default_rgb_channels(),
            latent_channels: default_latent_channels(),
            layers_per_block: default_layers_per_block(),
            scaling_factor: default_scaling_factor(),
            shift_factor: None,
            downsample_match_channel: true,
            upsample_match_channel: true,
        }
    }
}

impl VaeConfig {
    /// Loads a VAE `config.json` from disk (sync loader, invoked from `spawn_blocking`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Io`] or [`MovieRollError::Json`].
    #[allow(clippy::disallowed_methods)]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| MovieRollError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Computes how many pixel frames a streaming decode chunk of `latent_frames` produces.
    ///
    /// - Very first chunk (`is_first_chunk == true`): `1 + (latent_frames - 1) * ffactor_temporal`
    ///   (so 5 latent frames in T2V -> 17 pixel frames; 1 anchor latent frame in I2V -> 1 pixel
    ///   frame).
    /// - Subsequent chunks (`is_first_chunk == false`): `latent_frames * ffactor_temporal` (so 4
    ///   latent frames -> 16 pixel frames).
    #[must_use]
    pub const fn decoded_pixel_frames(&self, latent_frames: usize, is_first_chunk: bool) -> usize {
        if latent_frames == 0 {
            return 0;
        }
        if is_first_chunk {
            1 + (latent_frames - 1) * self.ffactor_temporal
        } else {
            latent_frames * self.ffactor_temporal
        }
    }
}

/// Pluggable streaming 3D Causal VAE trait supporting both full HunyuanVideo-1.5 weights and
/// deterministic lightweight synthetic VAEs for CI E2E tests.
pub trait StreamingVae: std::fmt::Debug + Send + Sync {
    /// Returns this VAE's configuration.
    fn config(&self) -> &VaeConfig;

    /// Creates a fresh [`DecoderStreamState`] for a new rolling rollout.
    fn new_stream_state(&self) -> DecoderStreamState;

    /// Encodes a single I2V anchor [`RgbFrame`] using posterior **mode** (deterministic, no
    /// random draw), shifted and scaled by `scaling_factor`, into 1 latent frame
    /// `[1 * latent_h * latent_w, latent_channels]`.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on invalid image dimensions.
    fn encode_anchor_image_mode(
        &self,
        image: &RgbFrame,
        target_width: usize,
        target_height: usize,
    ) -> Result<Vec<f32>>;

    /// Decodes one sequential clean latent chunk `[chunk_frames * lh * lw, latent_channels]` into
    /// RGB24 frames while advancing `state`'s causal T-caches.
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on shape mismatch.
    fn decode_chunk_streaming(
        &self,
        latents: &[f32],
        chunk_frames: usize,
        latent_height: usize,
        latent_width: usize,
        state: &mut DecoderStreamState,
    ) -> Result<Vec<RgbFrame>>;
}

/// Lightweight deterministic causal 3D VAE preserving exact `ffactor_spatial` × `ffactor_temporal`
/// geometry, `ConvTCache` causal temporal blending, `scaling_factor`, and I2V posterior-mode
/// round-tripping for fast CPU E2E testing.
#[derive(Debug, Clone)]
pub struct SyntheticStreamingVae {
    config: VaeConfig,
}

impl SyntheticStreamingVae {
    /// Constructs a synthetic streaming VAE with `config`.
    #[must_use]
    pub const fn new(config: VaeConfig) -> Self {
        Self { config }
    }
}

impl StreamingVae for SyntheticStreamingVae {
    fn config(&self) -> &VaeConfig {
        &self.config
    }

    fn new_stream_state(&self) -> DecoderStreamState {
        DecoderStreamState::new(1, DEFAULT_STREAMING_EXACT_ATTENTION_FRAMES)
    }

    fn encode_anchor_image_mode(
        &self,
        image: &RgbFrame,
        target_width: usize,
        target_height: usize,
    ) -> Result<Vec<f32>> {
        let s = self.config.ffactor_spatial;
        if target_width == 0
            || target_height == 0
            || image.width == 0
            || image.height == 0
            || !target_width.is_multiple_of(s)
            || !target_height.is_multiple_of(s)
        {
            return Err(MovieRollError::InvalidConfig(format!(
                "invalid image ({}x{}) or target resolution ({target_width}x{target_height}) for \
                 spatial factor {s}",
                image.width, image.height
            )));
        }
        let lh = target_height / s;
        let lw = target_width / s;
        let c = self.config.latent_channels;
        let mut latents = vec![0.0_f32; lh * lw * c];
        let shift = self.config.shift_factor.unwrap_or(0.0);
        let scale = self.config.scaling_factor;

        for y in 0..lh {
            for x in 0..lw {
                // Sample centre pixel of the mapped spatial patch (nearest-cover).
                let src_y = ((y * s + s / 2).min(target_height - 1) * image.height) / target_height;
                let src_x = ((x * s + s / 2).min(target_width - 1) * image.width) / target_width;
                let p_off =
                    (src_y.min(image.height - 1) * image.width + src_x.min(image.width - 1)) * 3;
                let rgb = [
                    f32::from(image.rgb.get(p_off).copied().unwrap_or(0)) / 127.5 - 1.0,
                    f32::from(image.rgb.get(p_off + 1).copied().unwrap_or(0)) / 127.5 - 1.0,
                    f32::from(image.rgb.get(p_off + 2).copied().unwrap_or(0)) / 127.5 - 1.0,
                ];
                let dst_base = (y * lw + x) * c;
                for ch in 0..c {
                    let v = (rgb[ch % 3] - shift) * scale;
                    if let Some(slot) = latents.get_mut(dst_base + ch) {
                        *slot = v;
                    }
                }
            }
        }
        Ok(latents)
    }

    fn decode_chunk_streaming(
        &self,
        latents: &[f32],
        chunk_frames: usize,
        latent_height: usize,
        latent_width: usize,
        state: &mut DecoderStreamState,
    ) -> Result<Vec<RgbFrame>> {
        let c = self.config.latent_channels;
        let elems_per_frame = latent_height * latent_width * c;
        if chunk_frames == 0 || latents.len() != chunk_frames * elems_per_frame {
            return Err(MovieRollError::Invariant(format!(
                "VAE decode shape mismatch: len={}, expected={}",
                latents.len(),
                chunk_frames * elems_per_frame
            )));
        }

        let is_first = !state.first_chunk_decoded;
        let out_frames_count = self.config.decoded_pixel_frames(chunk_frames, is_first);
        let s = self.config.ffactor_spatial;
        let out_w = latent_width * s;
        let out_h = latent_height * s;
        let inv_scale = 1.0 / self.config.scaling_factor.max(1e-6);
        let shift = self.config.shift_factor.unwrap_or(0.0);

        // Blend first frame smoothly with ConvTCache tail if present.
        let prev_frame = state
            .conv_caches
            .first()
            .and_then(|cache| {
                (cache.num_frames > 0)
                    .then(|| cache.frames.get((cache.num_frames - 1) * elems_per_frame..))
                    .flatten()
            })
            .map(<[f32]>::to_vec);

        if let Some(cache) = state.conv_caches.first_mut() {
            cache.update(latents, chunk_frames, elems_per_frame, 2);
        }
        state.first_chunk_decoded = true;

        let mut frames = Vec::with_capacity(out_frames_count);
        let t_factor = self.config.ffactor_temporal;
        for f_out in 0..out_frames_count {
            let lat_idx = if is_first {
                if f_out == 0 {
                    0
                } else {
                    ((f_out - 1) / t_factor + 1).min(chunk_frames - 1)
                }
            } else {
                (f_out / t_factor).min(chunk_frames - 1)
            };
            let cur_slice = latents
                .get(lat_idx * elems_per_frame..(lat_idx + 1) * elems_per_frame)
                .ok_or_else(|| {
                    MovieRollError::Invariant("VAE latent frame slice OOB".to_owned())
                })?;
            let blend_prev = !is_first && f_out == 0;

            let mut rgb = vec![0u8; out_w * out_h * 3];
            for ly in 0..latent_height {
                for lx in 0..latent_width {
                    let base = (ly * latent_width + lx) * c;
                    let mut chan = [0.0_f32; 3];
                    for (ci, slot) in chan.iter_mut().enumerate() {
                        let cur = cur_slice.get(base + ci.min(c - 1)).copied().unwrap_or(0.0);
                        let raw = if blend_prev {
                            let prev = prev_frame
                                .as_ref()
                                .and_then(|p| p.get(base + ci.min(c - 1)).copied())
                                .unwrap_or(cur);
                            0.25 * prev + 0.75 * cur
                        } else {
                            cur
                        };
                        *slot = (raw * inv_scale + shift).clamp(-1.0, 1.0);
                    }
                    let r = ((chan[0] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    let g = ((chan[1] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    let b = ((chan[2] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    for dy in 0..s {
                        let py = ly * s + dy;
                        for dx in 0..s {
                            let px = lx * s + dx;
                            let off = (py * out_w + px) * 3;
                            if let Some(dst) = rgb.get_mut(off..off + 3) {
                                dst[0] = r;
                                dst[1] = g;
                                dst[2] = b;
                            }
                        }
                    }
                }
            }
            frames.push(RgbFrame::new(out_w, out_h, rgb)?);
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_vae_frame_counts_for_t2v_and_i2v() {
        let cfg = VaeConfig::default();
        // T2V: chunk 0 has 5 latent frames -> 17 px; chunk 1 has 4 -> 16 px; total = 33 px
        // (16*2+1).
        assert_eq!(cfg.decoded_pixel_frames(5, true), 17);
        assert_eq!(cfg.decoded_pixel_frames(4, false), 16);
        // I2V: anchor chunk 0 has 1 latent frame -> 1 px; chunk 1 has 4 -> 16 px; total = 17 px.
        assert_eq!(cfg.decoded_pixel_frames(1, true), 1);
        assert_eq!(cfg.decoded_pixel_frames(4, false), 16);
    }
}
