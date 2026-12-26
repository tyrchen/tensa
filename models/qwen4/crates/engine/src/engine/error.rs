//! Error types for the backend-generic Qwen4 inference engine (`clade:DES-398`, `clade:DES-439`).

use tensa_qwen4_backend::BackendError;
use thiserror::Error;

/// Result alias for `qwen4-rs-engine`.
pub type Result<T> = std::result::Result<T, EngineError>;

/// Errors returned while loading or executing [`crate::engine::Qwen4Model`].
#[derive(Debug, Error)]
pub enum EngineError {
    /// Underlying GPU backend error.
    #[error("GPU backend error: {0}")]
    Runtime(#[from] BackendError),

    /// Missing or invalid checkpoint configuration / weight tensor.
    #[error("model config/weight error: {0}")]
    InvalidConfig(String),

    /// Invalid inference input (empty prompt, out-of-range context length, etc.).
    #[error("invalid inference input: {0}")]
    InvalidInput(String),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
