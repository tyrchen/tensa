//! Pure-Metal FP32 Video VAE Decoder (`ConvVideoDecoder`), Spatial Latent Upscaler x2
//! (`SpatialLatentUpsampler`), and 2D Causal Audio VAE + BigVGAN v2 48 kHz Stereo Vocoder
//! (`clade:DES-419`, Phases 4 & 5 of `clade:PLAN-93`).

pub mod audio_decoder;
pub mod upsampler;
pub mod video_decoder;
pub mod video_encoder;

pub use audio_decoder::{AudioOutput, AudioVaeVocoder};
use thiserror::Error;
pub use upsampler::SpatialLatentUpsampler;
pub use video_decoder::{ConvVideoDecoder, DecodedVideoFrames};
pub use video_encoder::ConvVideoEncoder;

/// Errors raised by `ltx-vae`.
#[derive(Debug, Error)]
pub enum VaeError {
    /// Metal runtime or checkpoint loading error.
    #[error("metal error: {0}")]
    Metal(#[from] crate::metal_runtime::MetalError),

    /// Invalid checkpoint structure or shape mismatch.
    #[error("vae config/shape error: {0}")]
    Config(String),
}

impl From<tensa_core::BackendError> for VaeError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(crate::metal_runtime::MetalError::from(err))
    }
}
