//! Video and Audio latent patchifiers and spatio-temporal coordinate grid builders.

use crate::core::{AudioLatentShape, SpatioTemporalScaleFactors, VideoLatentShape};

/// Coordinate grid generator for LTX-2.5 3D video latents (`patch_size = 1`).
#[derive(Debug, Clone, Copy)]
pub struct VideoPatchifier {
    /// VAE spatio-temporal scale factors.
    pub scale_factors: SpatioTemporalScaleFactors,
    /// Video frame rate in Hz (used to convert latent frame indices to seconds).
    pub frame_rate: f64,
    /// Whether to take midpoints of each latent cell (LTX-2.5 default: `true`).
    pub use_middle_indices: bool,
}

impl VideoPatchifier {
    /// Creates a video patchifier with LTX-2.5 defaults.
    #[must_use]
    pub fn new(frame_rate: f64) -> Self {
        Self {
            scale_factors: SpatioTemporalScaleFactors::default(),
            frame_rate,
            use_middle_indices: true,
        }
    }

    /// Generates `[F * H * W]` 3D positions `(time_sec, pixel_y, pixel_x)` matching
    /// `Lightricks/LTX-2` causal temporal bounds (`frame 0` covers `[0, 1)`, frame `f > 0`
    /// covers `[1 + (f-1)*8, 1 + f*8)`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn build_positions(&self, shape: VideoLatentShape) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(shape.num_tokens());
        let st = self.scale_factors.time as f64;
        let sh = self.scale_factors.height as f64;
        let sw = self.scale_factors.width as f64;

        for f in 0..shape.frames {
            let t_start = if f == 0 {
                0.0
            } else {
                1.0 + ((f - 1) as f64) * st
            };
            let t_end = if f == 0 { 1.0 } else { 1.0 + (f as f64) * st };
            let t_frame = if self.use_middle_indices {
                0.5 * (t_start + t_end)
            } else {
                t_start
            };
            let t_sec = t_frame / self.frame_rate;

            for h in 0..shape.height {
                let y = if self.use_middle_indices {
                    (h as f64 + 0.5) * sh
                } else {
                    (h as f64) * sh
                };
                for w in 0..shape.width {
                    let x = if self.use_middle_indices {
                        (w as f64 + 0.5) * sw
                    } else {
                        (w as f64) * sw
                    };
                    out.push([t_sec, y, x]);
                }
            }
        }
        out
    }
}

/// Coordinate grid generator for LTX-2.5 1D audio latents.
#[derive(Debug, Clone, Copy)]
pub struct AudioPatchifier {
    /// Audio sample rate of the Audio VAE mel front-end (default 16,000 Hz).
    pub sample_rate: f64,
    /// Mel STFT hop length (default 160).
    pub hop_length: f64,
    /// Audio VAE temporal downsample factor (default 4).
    pub downsample_factor: f64,
    /// Whether to take temporal bin midpoints (default `true`).
    pub use_middle_indices: bool,
}

impl Default for AudioPatchifier {
    fn default() -> Self {
        Self {
            sample_rate: 16_000.0,
            hop_length: 160.0,
            downsample_factor: 4.0,
            use_middle_indices: true,
        }
    }
}

impl AudioPatchifier {
    /// Generates `[T_audio]` temporal positions in seconds matching `Lightricks/LTX-2`
    /// `AudioPatchifier._get_audio_latent_time_in_sec` (`is_causal = true`, midpoint bounds).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn build_positions(&self, shape: AudioLatentShape) -> Vec<f64> {
        let mel_time = |idx: usize| -> f64 {
            let mel_frame =
                ((idx as f64) * self.downsample_factor + 1.0 - self.downsample_factor).max(0.0);
            mel_frame * self.hop_length / self.sample_rate
        };
        (0..shape.frames)
            .map(|i| {
                let start = mel_time(i);
                if self.use_middle_indices {
                    0.5 * (start + mel_time(i + 1))
                } else {
                    start
                }
            })
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn video_and_audio_timelines_align() {
        let v_shape = VideoLatentShape::from_pixel_shape(
            1,
            121,
            512,
            768,
            SpatioTemporalScaleFactors::default(),
        )
        .unwrap();
        let v_pos = VideoPatchifier::new(24.0).build_positions(v_shape);
        assert_eq!(v_pos.len(), 6144);
        // Last frame midpoint is around 117/24 ≈ 4.875 s.
        let last_t = v_pos.last().unwrap()[0];
        assert!((last_t - 117.0 / 24.0).abs() < 1e-6);

        let a_shape = AudioLatentShape::from_duration(1, 5.04).unwrap();
        let a_pos = AudioPatchifier::default().build_positions(a_shape);
        assert_eq!(a_pos.len(), a_shape.frames);
        let a_last = *a_pos.last().unwrap();
        assert!((a_last - 4.99).abs() < 1e-6);
    }
}
