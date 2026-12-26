//! End-to-end Three-Stage Apple Silicon LTX-2.5 8-bit generation pipeline, model registry,
//! and VideoToolbox/FFmpeg MP4 muxer (`clade:DES-419`, Phase 6 of `clade:PLAN-93`).

pub mod models;
pub mod muxer;
#[allow(clippy::module_inception)]
pub mod pipeline;

pub use models::{
    ModelComponentStatus, ModelPaths, ModelRegistry, default_models_dir, default_outputs_dir,
};
pub use muxer::{StreamingMp4Muxer, mux_mp4, write_wav_stereo_16bit};
pub use pipeline::{CacheStatus, GenerationMetadata, LtxPipeline, ProgressEvent, ResidencyPolicy};
use thiserror::Error;

/// Errors raised by `ltx-pipeline`.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Core validation error.
    #[error("core error: {0}")]
    Core(#[from] crate::core::LtfxError),

    /// Metal runtime error.
    #[error("metal error: {0}")]
    Metal(#[from] crate::metal_runtime::MetalError),

    /// Gemma 4 text encoder error.
    #[error("gemma error: {0}")]
    Gemma(#[from] crate::gemma::GemmaError),

    /// Dual-stream DiT error.
    #[error("dit error: {0}")]
    Dit(#[from] crate::dit::DitError),

    /// Video/Audio VAE or upscaler error.
    #[error("vae error: {0}")]
    Vae(#[from] crate::vae::VaeError),

    /// Missing model weight file.
    #[error("missing model file: {0}")]
    MissingModel(String),

    /// HTTP / download error.
    #[error("download error: {0}")]
    Download(String),

    /// VideoToolbox / FFmpeg muxing error.
    #[error("muxer error: {0}")]
    Muxer(String),

    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for PipelineError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(crate::metal_runtime::MetalError::from(err))
    }
}
