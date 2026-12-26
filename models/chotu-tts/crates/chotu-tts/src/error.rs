//! Error types for `tensa-chotu-tts`.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Unified error type for Chotu-TTS model, dataset, and training operations.
#[derive(Debug, Error)]
pub enum ChotuError {
    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// WAV reading/writing error.
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    /// Core backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
    /// Tensor error.
    #[error("tensor error: {0}")]
    Tensor(#[from] tensa_tensor::TensorError),
    /// Autograd error.
    #[error("autograd error: {0}")]
    Autograd(#[from] tensa_autograd::AutogradError),
    /// Neural network module error.
    #[error("nn error: {0}")]
    Nn(#[from] tensa_nn::NnError),
    /// Optimizer error.
    #[error("optim error: {0}")]
    Optim(#[from] tensa_optim::OptimError),
    /// Audio-train primitive error.
    #[error("audio-train error: {0}")]
    AudioTrain(#[from] tensa_audio_train::AudioTrainError),
    /// Dataset / Lance error.
    #[error("data error: {0}")]
    Data(#[from] tensa_data::DataError),
    /// Safetensors serialization error.
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    /// Invalid configuration, dataset format, or invariant violation.
    #[error("invalid argument: {0}")]
    Invalid(String),
}

/// Convenience result alias for `tensa-chotu-tts`.
pub type Result<T> = std::result::Result<T, ChotuError>;
