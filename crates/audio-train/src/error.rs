//! Error types for `tensa-audio-train`.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Unified error type for `tensa-audio-train`.
#[derive(Debug, Error)]
pub enum AudioTrainError {
    /// Underlying GPU backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Safetensors serialization or deserialization error.
    #[error("safetensors error: {0}")]
    SafeTensors(String),

    /// WAV encoding/decoding error.
    #[error("wav error: {0}")]
    Wav(String),

    /// Invalid configuration or tensor shape mismatch.
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, AudioTrainError>;
