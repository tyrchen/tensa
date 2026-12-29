//! Error types for `tensa-audio-train`.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Unified error type for `tensa-audio-train`.
#[derive(Debug, Error)]
pub enum AudioTrainError {
    /// Underlying GPU backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Tensor execution or shape error.
    #[error("tensor error: {0}")]
    Tensor(#[from] tensa_tensor::TensorError),

    /// Autograd tape or backward error.
    #[error("autograd error: {0}")]
    Autograd(#[from] tensa_autograd::AutogradError),

    /// Neural-network module or checkpoint error.
    #[error("nn error: {0}")]
    Nn(#[from] tensa_nn::NnError),

    /// Filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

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

impl From<safetensors::SafeTensorError> for AudioTrainError {
    fn from(err: safetensors::SafeTensorError) -> Self {
        Self::SafeTensors(err.to_string())
    }
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, AudioTrainError>;
