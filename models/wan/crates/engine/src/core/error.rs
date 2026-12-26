//! Error types for the Wan 2.2 video generation crates.

use thiserror::Error;

/// Unified error type across `wan-core`, `wan-umt5`, `wan-dit`, `wan-vae`, and `wan-pipeline`.
#[derive(Debug, Error)]
pub enum WanError {
    /// Invalid model configuration or request parameter.
    #[error("invalid wan configuration: {0}")]
    InvalidConfig(String),
    /// Invalid runtime input shape, frame count, or tensor layout.
    #[error("invalid wan input: {0}")]
    InvalidInput(String),
    /// Checkpoint / weight file missing or malformed.
    #[error("wan weight error: {0}")]
    Weight(String),
    /// Tokenizer error.
    #[error("wan tokenizer error: {0}")]
    Tokenizer(String),
    /// GPU backend / kernel error.
    #[error("wan gpu backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
    /// I/O failure.
    #[error("wan io error: {0}")]
    Io(#[from] std::io::Error),
    /// Generation cancelled by caller.
    #[error("wan generation cancelled")]
    Cancelled,
    /// Video muxing error.
    #[error("wan muxer error: {0}")]
    Muxer(String),
}

/// Convenience result alias for Wan 2.2 crates.
pub type Result<T> = std::result::Result<T, WanError>;
