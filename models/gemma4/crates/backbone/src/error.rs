//! Error types for `gemma4-backbone` (`clade:DES-479`).

use thiserror::Error;

/// Result alias for `gemma4-backbone`.
pub type Result<T> = std::result::Result<T, Gemma4Error>;

/// Errors produced while loading Gemma 4 checkpoints, preparing vision inputs, or executing
/// backbone forward/decode passes.
#[derive(Debug, Error)]
pub enum Gemma4Error {
    /// Underlying `tensa-core` GPU backend failure.
    #[error("gpu backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing or serialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Tokenizer loading or encoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid checkpoint configuration.
    #[error("config error: {0}")]
    Config(String),
    /// Unsupported Gemma 4 architecture variant (e.g. MoE `26B-A4B` in Phase 1).
    #[error("unsupported Gemma 4 architecture: {0}")]
    UnsupportedArchitecture(String),
    /// Missing or mismatched tensor weight.
    #[error("weight error for `{name}`: {reason}")]
    Weight {
        /// Tensor key name.
        name: String,
        /// Failure details.
        reason: String,
    },
    /// Invalid inference request or input bounds violation.
    #[error("invalid Gemma 4 request: {0}")]
    InvalidRequest(String),
    /// Inference request cancelled between prefill chunks.
    #[error("Gemma 4 request cancelled")]
    Cancelled,
}
