//! Error types for `tensa-fontdiffuser` (`clade:DES-491`).

use std::path::PathBuf;

use thiserror::Error;

/// Fallible result type for `tensa-fontdiffuser`.
pub type Result<T> = std::result::Result<T, FontDiffuserError>;

/// Errors produced during model loading, LoRA merging, GPU execution, or image I/O.
#[derive(Debug, Error)]
pub enum FontDiffuserError {
    /// Underlying GPU backend error.
    #[error("gpu backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Filesystem I/O error.
    #[error("io error at {path}: {source}")]
    Io {
        /// File path associated with the error.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// Safetensors parsing error.
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),

    /// Required tensor key missing from checkpoint.
    #[error("missing tensor `{key}` in checkpoint")]
    MissingTensor {
        /// Missing tensor name.
        key: String,
    },

    /// Unexpected tensor shape or dtype.
    #[error("invalid tensor `{key}`: {reason}")]
    InvalidTensor {
        /// Tensor name.
        key: String,
        /// Human-readable mismatch description.
        reason: String,
    },

    /// Invalid inference or sampling argument.
    #[error("invalid argument: {0}")]
    InvalidArg(String),

    /// Image encoding or decoding error.
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
}
