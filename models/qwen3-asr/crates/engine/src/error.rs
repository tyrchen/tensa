//! Error and result types for `tensa-qwen3-asr`.

use tensa_core::BackendError;
use tensa_model_kit::ModelKitError;
use tensa_qwen3::Qwen3Error;
use thiserror::Error;

/// Unified error type returned by `tensa-qwen3-asr`.
#[derive(Debug, Error)]
pub enum AsrError {
    /// Underlying GPU backend allocation, compilation, or execution error.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
    /// Shared `tensa-model-kit` blueprint decoder error.
    #[error("model-kit error: {0}")]
    ModelKit(#[from] ModelKitError),
    /// Shared Qwen3 weight/LoRA loader error.
    #[error("{0}")]
    Qwen3(#[from] Qwen3Error),
    /// Missing, malformed, or unsupported ASR config or tensor.
    #[error("ASR weight/config error: {0}")]
    Weights(String),
    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience alias for fallible `tensa-qwen3-asr` operations.
pub type Result<T> = std::result::Result<T, AsrError>;
