//! Error and result types for [`crate`] (`tensa-qwen3`).

use tensa_core::BackendError;
use tensa_model_kit::ModelKitError;
use thiserror::Error;

/// Unified error type returned by `tensa-qwen3` loaders and engines.
#[derive(Debug, Error)]
pub enum Qwen3Error {
    /// Underlying GPU backend allocation, compilation, or execution failure.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
    /// Shared `tensa-model-kit` blueprint, weight loader, or runtime error.
    #[error("model-kit error: {0}")]
    ModelKit(#[from] ModelKitError),
    /// Missing, malformed, or incompatible model/LoRA weights or `config.json`.
    #[error("model weight/config error: {0}")]
    Weights(String),
    /// Filesystem I/O failure while reading config or safetensors shards.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience alias for fallible `tensa-qwen3` operations.
pub type Result<T> = std::result::Result<T, Qwen3Error>;
