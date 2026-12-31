//! Error types for the `tensa-z-image` S3-DiT image generation engine (`clade:RFC-176`,
//! `clade:DES-604`).
#![forbid(unsafe_code)]

use thiserror::Error;

/// Unified error type returned by `tensa-z-image` configuration, weight loading, conditioning,
/// S3-DiT execution, and pipeline APIs.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ZImageError {
    /// Invalid architectural configuration or option combination.
    #[error("invalid Z-Image configuration: {0}")]
    InvalidConfig(String),

    /// Invalid runtime input (latent shape, prompt conditioning, or generation options).
    #[error("invalid Z-Image input: {0}")]
    InvalidInput(String),

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON configuration parsing error.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying compute backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Model-kit weight loading or scheduler error.
    #[error("model-kit error: {0}")]
    ModelKit(#[from] tensa_model_kit::ModelKitError),

    /// Qwen3 text conditioner error.
    #[error("qwen3 conditioner error: {0}")]
    Qwen3(#[from] tensa_qwen3::Qwen3Error),

    /// Tokenizer loading or encoding error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Non-finite numerical value encountered during denoising or decoding.
    #[error("numerical error: {0}")]
    Numerical(String),
}

/// Convenience result alias for `tensa-z-image`.
pub type Result<T> = std::result::Result<T, ZImageError>;
