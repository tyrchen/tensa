//! Fundamental LTX-2.5 shapes, data types, quantization descriptors, and generation presets.

use serde::{Deserialize, Serialize};

use crate::core::LtfxError;

/// Tensor element data type supported across LTX-2.5 checkpoints and runtime buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// IEEE-754 32-bit float.
    F32,
    /// IEEE-754 16-bit float.
    F16,
    /// Brain floating-point 16-bit (`bfloat16`).
    Bf16,
    /// Signed 8-bit integer (`int8`).
    I8,
    /// Unsigned 8-bit integer (`uint8`).
    U8,
    /// 8-bit floating point E4M3FN (`float8_e4m3fn`).
    F8E4M3,
}

impl DType {
    /// Byte size per element.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::I8 | Self::U8 | Self::F8E4M3 => 1,
        }
    }
}

/// Linear layer quantization format parsed from `.safetensors` / `.comfy_quant` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantFormat {
    /// Unquantized BF16 weights.
    Bf16,
    /// Per-row or per-tensor INT8 without rotation.
    Int8Rowwise,
    /// ComfyUI `int8_tensorwise` with orthogonal block-Hadamard rotation (`convrot`).
    Int8ConvRot {
        /// Hadamard block group size (power of 2, typically 64, 256, or 1024).
        group_size: usize,
    },
    /// FP8 E4M3FN weights with scale factor.
    Fp8E4M3,
}

/// VAE spatio-temporal compression factors for LTX-2.5 video latents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatioTemporalScaleFactors {
    /// Temporal compression factor (default 8; frame count is `1 + (frames - 1) / time`).
    pub time: usize,
    /// Vertical spatial compression factor (default 32).
    pub height: usize,
    /// Horizontal spatial compression factor (default 32).
    pub width: usize,
}

impl Default for SpatioTemporalScaleFactors {
    fn default() -> Self {
        Self {
            time: 8,
            height: 32,
            width: 32,
        }
    }
}

/// Video latent tensor shape `[batch, channels, frames, height, width]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoLatentShape {
    /// Batch size (typically 1 for distilled inference).
    pub batch: usize,
    /// Latent channels (128 for LTX-2.5).
    pub channels: usize,
    /// Latent temporal steps.
    pub frames: usize,
    /// Latent height.
    pub height: usize,
    /// Latent width.
    pub width: usize,
}

impl VideoLatentShape {
    /// Computes video latent dimensions from pixel-space video geometry.
    ///
    /// LTX-2.5 requires `(pixel_frames - 1) % scale.time == 0`,
    /// `pixel_height % scale.height == 0`, and `pixel_width % scale.width == 0`.
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidShape`] if pixel dimensions do not satisfy VAE alignment.
    pub fn from_pixel_shape(
        batch: usize,
        pixel_frames: usize,
        pixel_height: usize,
        pixel_width: usize,
        scale: SpatioTemporalScaleFactors,
    ) -> Result<Self, LtfxError> {
        if batch == 0 || pixel_frames == 0 || pixel_height == 0 || pixel_width == 0 {
            return Err(LtfxError::InvalidShape(
                "video batch, frames, height, and width must be non-zero".to_owned(),
            ));
        }
        if scale.time == 0 || scale.height == 0 || scale.width == 0 {
            return Err(LtfxError::InvalidShape(
                "spatio-temporal scale factors must be non-zero".to_owned(),
            ));
        }
        if !(pixel_frames - 1).is_multiple_of(scale.time) {
            return Err(LtfxError::InvalidShape(format!(
                "pixel_frames ({pixel_frames}) must satisfy (frames - 1) % {} == 0 (e.g. 97, 121)",
                scale.time
            )));
        }
        if !pixel_height.is_multiple_of(scale.height) || !pixel_width.is_multiple_of(scale.width) {
            return Err(LtfxError::InvalidShape(format!(
                "pixel resolution ({pixel_height}x{pixel_width}) must be divisible by ({}x{})",
                scale.height, scale.width
            )));
        }
        Ok(Self {
            batch,
            channels: 128,
            frames: 1 + (pixel_frames - 1) / scale.time,
            height: pixel_height / scale.height,
            width: pixel_width / scale.width,
        })
    }

    /// Total number of spatial-temporal tokens (`frames * height * width`).
    #[must_use]
    pub const fn num_tokens(&self) -> usize {
        self.frames * self.height * self.width
    }

    /// Total scalar element count (`batch * channels * frames * height * width`).
    #[must_use]
    pub const fn numel(&self) -> usize {
        self.batch * self.channels * self.frames * self.height * self.width
    }
}

/// Audio latent tensor shape `[batch, channels, frames, mel_bins]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioLatentShape {
    /// Batch size.
    pub batch: usize,
    /// Latent channels (8 stereo channels, flattened with 16 mel bins to 128 DiT channels).
    pub channels: usize,
    /// Latent temporal steps (~25 Hz for LTX-2.5).
    pub frames: usize,
    /// Latent mel frequency bins (16 for LTX-2.5).
    pub mel_bins: usize,
}

impl AudioLatentShape {
    /// Computes audio latent shape from duration in seconds using LTX-2.5 defaults
    /// (`sample_rate = 16000`, `hop_length = 160`, `downsample_factor = 4` -> 25 latent fps).
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidShape`] if `batch == 0` or `duration_secs <= 0.0`.
    pub fn from_duration(batch: usize, duration_secs: f32) -> Result<Self, LtfxError> {
        if batch == 0 || !duration_secs.is_finite() || duration_secs <= 0.0 {
            return Err(LtfxError::InvalidShape(format!(
                "invalid audio batch ({batch}) or duration ({duration_secs})"
            )));
        }
        let latent_fps = 16_000.0_f32 / (160.0_f32 * 4.0_f32);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let frames = (duration_secs * latent_fps).round().max(1.0) as usize;
        Ok(Self {
            batch,
            channels: 8,
            frames,
            mel_bins: 16,
        })
    }

    /// Flattened DiT channel dimension (`channels * mel_bins`, 128 for LTX-2.5).
    #[must_use]
    pub const fn dit_channels(&self) -> usize {
        self.channels * self.mel_bins
    }

    /// Number of audio sequence tokens (`frames`).
    #[must_use]
    pub const fn num_tokens(&self) -> usize {
        self.frames
    }
}

/// Preconfigured speed/quality presets (`clade:DES-421` P2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityPreset {
    /// Ultra-fast 1-stage preview (`384x256`, 256 text tokens, 8 steps).
    Draft,
    /// Daily HD balance (`768x512` via Stage-1 `384x256` -> x2 upscaler -> 2-step Stage 2, 256 text
    /// tokens).
    Balanced,
    /// Full cinema quality (`1536x1024` via Stage-1 `768x512` -> x2 upscaler -> 3-step Stage 2,
    /// 1024 text tokens).
    Cinema,
}

impl QualityPreset {
    /// Builds a [`GenerationConfig`] from this preset.
    #[must_use]
    pub const fn to_config(
        self,
        seed: u64,
        num_frames: usize,
        frame_rate: f32,
        enable_audio: bool,
    ) -> GenerationConfig {
        match self {
            Self::Draft => GenerationConfig {
                seed,
                stage1_height: 256,
                stage1_width: 384,
                num_frames,
                frame_rate,
                two_stage: false,
                enable_audio,
                text_context_len: 256,
                fast_stage2: true,
                conditioning: None,
            },
            Self::Balanced => GenerationConfig {
                seed,
                stage1_height: 256,
                stage1_width: 384,
                num_frames,
                frame_rate,
                two_stage: true,
                enable_audio,
                text_context_len: 256,
                fast_stage2: true,
                conditioning: None,
            },
            Self::Cinema => GenerationConfig {
                seed,
                stage1_height: 512,
                stage1_width: 768,
                num_frames,
                frame_rate,
                two_stage: true,
                enable_audio,
                text_context_len: 1024,
                fast_stage2: false,
                conditioning: None,
            },
        }
    }
}

const fn default_text_context_len() -> usize {
    1024
}

/// Validated RGB24 keyframe image used for Image-to-Video (I2V) and first/last frame conditioning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameImage {
    /// Pixel width (non-zero).
    pub width: usize,
    /// Pixel height (non-zero).
    pub height: usize,
    /// Packed RGB24 bytes (`height * width * 3`).
    pub rgb24: Vec<u8>,
}

impl FrameImage {
    /// Constructs a validated [`FrameImage`].
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidShape`] if dimensions are zero or `rgb24.len() != width * height
    /// * 3`.
    pub fn new(width: usize, height: usize, rgb24: Vec<u8>) -> Result<Self, LtfxError> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| LtfxError::InvalidShape("frame image dimensions overflow".to_owned()))?;
        if width == 0 || height == 0 || rgb24.len() != expected {
            return Err(LtfxError::InvalidShape(format!(
                "frame image expected {expected} RGB24 bytes for {width}x{height}, got {}",
                rgb24.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgb24,
        })
    }

    /// Resizes this RGB24 frame to `(target_width, target_height)` using bilinear interpolation.
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidShape`] if target dimensions are zero.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn resize_rgb24(
        &self,
        target_width: usize,
        target_height: usize,
    ) -> Result<Self, LtfxError> {
        if target_width == 0 || target_height == 0 {
            return Err(LtfxError::InvalidShape(
                "target resize dimensions must be non-zero".to_owned(),
            ));
        }
        if self.width == target_width && self.height == target_height {
            return Ok(self.clone());
        }
        let mut out = vec![0u8; target_width * target_height * 3];
        let x_scale = self.width as f32 / target_width as f32;
        let y_scale = self.height as f32 / target_height as f32;
        let max_x = self.width - 1;
        let max_y = self.height - 1;

        for ty in 0..target_height {
            let sy = ((ty as f32 + 0.5) * y_scale - 0.5).clamp(0.0, max_y as f32);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(max_y);
            let fy = sy - y0 as f32;
            let wy0 = 1.0 - fy;

            for tx in 0..target_width {
                let sx = ((tx as f32 + 0.5) * x_scale - 0.5).clamp(0.0, max_x as f32);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(max_x);
                let fx = sx - x0 as f32;
                let wx0 = 1.0 - fx;

                let i00 = (y0 * self.width + x0) * 3;
                let i10 = (y0 * self.width + x1) * 3;
                let i01 = (y1 * self.width + x0) * 3;
                let i11 = (y1 * self.width + x1) * 3;
                let dst = (ty * target_width + tx) * 3;

                for c in 0..3 {
                    let top =
                        f32::from(self.rgb24[i00 + c]) * wx0 + f32::from(self.rgb24[i10 + c]) * fx;
                    let bot =
                        f32::from(self.rgb24[i01 + c]) * wx0 + f32::from(self.rgb24[i11 + c]) * fx;
                    let v = (top * wy0 + bot * fy).round().clamp(0.0, 255.0);
                    out[dst + c] = v as u8;
                }
            }
        }
        Ok(Self {
            width: target_width,
            height: target_height,
            rgb24: out,
        })
    }
}

const fn default_conditioning_strength() -> f32 {
    0.95
}

/// Optional Image-to-Video (I2V) and first/last frame conditioning configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageConditioning {
    /// Optional keyframe anchored at temporal index `0` (standard I2V).
    #[serde(default)]
    pub first_frame: Option<FrameImage>,
    /// Optional keyframe anchored at temporal index `frames - 1`.
    /// Setting `last_frame == first_frame` produces a seamless looping animation clip.
    #[serde(default)]
    pub last_frame: Option<FrameImage>,
    /// Conditioning strength in `(0.0, 1.0]` (default `0.95`; `1.0` locks conditioned latent
    /// frames).
    #[serde(default = "default_conditioning_strength")]
    pub strength: f32,
}

impl ImageConditioning {
    /// Creates standard first-frame Image-to-Video conditioning.
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidConfig`] if `strength` is not finite or outside `(0.0, 1.0]`.
    pub fn from_first_frame(frame: FrameImage, strength: f32) -> Result<Self, LtfxError> {
        validate_strength(strength)?;
        Ok(Self {
            first_frame: Some(frame),
            last_frame: None,
            strength,
        })
    }

    /// Creates seamless loop conditioning by anchoring both first and last frames to `frame`.
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidConfig`] if `strength` is not finite or outside `(0.0, 1.0]`.
    pub fn from_loop_frame(frame: FrameImage, strength: f32) -> Result<Self, LtfxError> {
        validate_strength(strength)?;
        Ok(Self {
            first_frame: Some(frame.clone()),
            last_frame: Some(frame),
            strength,
        })
    }

    /// Creates first-and-last keyframe interpolation conditioning.
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidConfig`] if `strength` is not finite or outside `(0.0, 1.0]`.
    pub fn from_first_and_last(
        first_frame: FrameImage,
        last_frame: FrameImage,
        strength: f32,
    ) -> Result<Self, LtfxError> {
        validate_strength(strength)?;
        Ok(Self {
            first_frame: Some(first_frame),
            last_frame: Some(last_frame),
            strength,
        })
    }

    /// Returns `true` when at least one conditioning frame is present and `strength > 0`.
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.first_frame.is_some() || self.last_frame.is_some())
            && self.strength.is_finite()
            && self.strength > 0.0
    }

    /// Validates strength bounds.
    ///
    /// # Errors
    /// Returns [`LtfxError::InvalidConfig`] if `strength` is not in `(0.0, 1.0]`.
    pub fn validate(&self) -> Result<(), LtfxError> {
        validate_strength(self.strength)
    }
}

fn validate_strength(strength: f32) -> Result<(), LtfxError> {
    if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
        return Err(LtfxError::InvalidConfig(format!(
            "conditioning strength must be in (0.0, 1.0], got {strength}"
        )));
    }
    Ok(())
}

/// Top-level generation configuration matching LTX-2.5 Two-Stage Distilled defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    /// Random seed for initial Gaussian latent noise.
    pub seed: u64,
    /// Stage-1 height in pixels (default 512; Stage-2 upscales x2 to 1024).
    pub stage1_height: usize,
    /// Stage-1 width in pixels (default 768; Stage-2 upscales x2 to 1536).
    pub stage1_width: usize,
    /// Number of pixel video frames (default 121 -> 5s at 24 fps).
    pub num_frames: usize,
    /// Video frame rate in Hz (default 24.0).
    pub frame_rate: f32,
    /// Whether to run Stage-2 spatial x2 upscaler + refinement pass.
    pub two_stage: bool,
    /// Whether to generate synchronized stereo audio.
    pub enable_audio: bool,
    /// Text context sequence length passed from Gemma 4 connector to DiT cross-attention
    /// (multiple of 128; default `1024`, `256` cuts cross-attention cost by ~4x).
    #[serde(default = "default_text_context_len")]
    pub text_context_len: usize,
    /// When `true`, Stage-2 refinement uses the official 2-step `TDP_DISTILLED_SIGMA_VALUES`
    /// schedule (`[0.625, 0.4, 0.0]`) instead of the 3-step schedule (~33% faster Stage 2).
    #[serde(default)]
    pub fast_stage2: bool,
    /// Optional Image-to-Video (I2V) / first-last frame conditioning.
    #[serde(default)]
    pub conditioning: Option<ImageConditioning>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            seed: 10,
            stage1_height: 512,
            stage1_width: 768,
            num_frames: 121,
            frame_rate: 24.0,
            two_stage: true,
            enable_audio: true,
            text_context_len: 1024,
            fast_stage2: false,
            conditioning: None,
        }
    }
}

impl GenerationConfig {
    /// Video duration in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn duration_secs(&self) -> f32 {
        self.num_frames as f32 / self.frame_rate
    }

    /// Stage-2 output pixel height (`stage1_height * 2` when `two_stage` is true).
    #[must_use]
    pub const fn output_height(&self) -> usize {
        if self.two_stage {
            self.stage1_height * 2
        } else {
            self.stage1_height
        }
    }

    /// Stage-2 output pixel width (`stage1_width * 2` when `two_stage` is true).
    #[must_use]
    pub const fn output_width(&self) -> usize {
        if self.two_stage {
            self.stage1_width * 2
        } else {
            self.stage1_width
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn video_latent_shape_stage1_and_stage2() {
        let scale = SpatioTemporalScaleFactors::default();
        let s1 = VideoLatentShape::from_pixel_shape(1, 121, 512, 768, scale).unwrap();
        assert_eq!(s1.frames, 16);
        assert_eq!(s1.height, 16);
        assert_eq!(s1.width, 24);
        assert_eq!(s1.num_tokens(), 6144);

        let s2 = VideoLatentShape::from_pixel_shape(1, 121, 1024, 1536, scale).unwrap();
        assert_eq!(s2.num_tokens(), 24576);
    }

    #[test]
    fn video_latent_shape_rejects_misaligned_frames() {
        let scale = SpatioTemporalScaleFactors::default();
        assert!(VideoLatentShape::from_pixel_shape(1, 120, 512, 768, scale).is_err());
        assert!(VideoLatentShape::from_pixel_shape(1, 121, 500, 768, scale).is_err());
    }

    #[test]
    fn audio_latent_shape_for_five_seconds() {
        let a = AudioLatentShape::from_duration(1, 5.04).unwrap();
        assert_eq!(a.frames, 126);
        assert_eq!(a.dit_channels(), 128);
    }

    #[test]
    fn quality_presets_configure_expected_outputs() {
        let draft = QualityPreset::Draft.to_config(7, 17, 24.0, true);
        assert_eq!((draft.output_width(), draft.output_height()), (384, 256));
        assert!(!draft.two_stage);
        assert_eq!(draft.text_context_len, 256);

        let balanced = QualityPreset::Balanced.to_config(7, 49, 24.0, true);
        assert_eq!(
            (balanced.output_width(), balanced.output_height()),
            (768, 512)
        );
        assert!(balanced.two_stage);
        assert!(balanced.fast_stage2);
        assert_eq!(balanced.text_context_len, 256);

        let cinema = QualityPreset::Cinema.to_config(7, 49, 24.0, true);
        assert_eq!(
            (cinema.output_width(), cinema.output_height()),
            (1536, 1024)
        );
        assert!(cinema.two_stage);
        assert!(!cinema.fast_stage2);
        assert_eq!(cinema.text_context_len, 1024);
    }

    #[test]
    fn frame_image_validates_and_resizes() {
        assert!(FrameImage::new(2, 2, vec![0; 11]).is_err());
        let mut rgb = vec![0u8; 2 * 2 * 3];
        rgb.fill(120);
        let img = FrameImage::new(2, 2, rgb).unwrap();
        let resized = img.resize_rgb24(4, 4).unwrap();
        assert_eq!((resized.width, resized.height), (4, 4));
        assert_eq!(resized.rgb24.len(), 4 * 4 * 3);
        assert!(resized.rgb24.iter().all(|&p| p == 120));

        let cond = ImageConditioning::from_loop_frame(img, 0.95).unwrap();
        assert!(cond.is_active());
        assert_eq!(cond.first_frame, cond.last_frame);
        assert!(ImageConditioning::from_first_frame(resized, 0.0).is_err());
    }
}
