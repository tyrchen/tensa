//! Domain error types for `voxcpm-rs-core`.

use std::path::PathBuf;

/// Result alias for `voxcpm-rs-core` operations.
pub type Result<T> = std::result::Result<T, VoxCpmError>;

/// Errors returned by the VoxCPM2 native Metal engine.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum VoxCpmError {
    /// Native Apple Metal runtime or safetensors loader error.
    #[error("Metal runtime error: {0}")]
    Metal(#[from] crate::metal_runtime::MetalError),

    /// Standard filesystem or stream I/O failure.
    #[error("I/O error at {path:?}: {source}")]
    Io {
        /// Optional path associated with the I/O failure.
        path: Option<PathBuf>,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// Model configuration JSON failed to parse or is invalid.
    #[error("invalid model configuration: {0}")]
    Config(String),

    /// A required weight tensor is missing or has an incompatible shape/dtype.
    #[error("weight loading error for '{key}': {message}")]
    Weight {
        /// Weight tensor key name.
        key: String,
        /// Human-readable description of the mismatch.
        message: String,
    },

    /// Tokenizer loading or encoding failed.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Audio decoding, encoding, resampling, or validation failed.
    #[error("audio processing error: {0}")]
    Audio(String),

    /// Invalid synthesis parameters or user input.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Model download or HuggingFace Hub resolution failed.
    #[error("model hub error: {0}")]
    Hub(String),

    /// Inference worker thread exited or channel closed unexpectedly.
    #[error("inference worker unavailable: {0}")]
    WorkerClosed(String),
}

impl VoxCpmError {
    /// Construct an I/O error associated with a filesystem path.
    pub(crate) fn io_path(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }

    /// Construct a missing or invalid weight tensor error.
    pub(crate) fn weight(key: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Weight {
            key: key.into(),
            message: message.into(),
        }
    }
}

impl From<tensa_core::BackendError> for VoxCpmError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(crate::metal_runtime::MetalError::from(err))
    }
}
