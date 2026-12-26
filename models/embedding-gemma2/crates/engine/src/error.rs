//! Typed error hierarchy for `embedding-gemma2` (`clade:DES-512`).

use thiserror::Error;

/// Result alias for `embedding-gemma2` operations.
pub type Result<T> = std::result::Result<T, EmbeddingGemma2Error>;

/// Structured error enum returned by [`crate::EmbeddingGemma2Model`].
#[derive(Debug, Error)]
pub enum EmbeddingGemma2Error {
    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON configuration parsing error.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    /// Safetensors archive error.
    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),

    /// Tokenizer loading or encoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Underlying GPU/CPU backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Shared Gemma 4 backbone / vision tower error.
    #[error("gemma4 backbone error: {0}")]
    Backbone(#[from] tensa_gemma4_backbone::Gemma4Error),

    /// Invalid or unsupported checkpoint configuration.
    #[error("invalid model config: {0}")]
    InvalidConfig(String),

    /// Invalid user request (dimensions out of range, empty batch, sequence too long, etc.).
    #[error("invalid embedding input: {0}")]
    InvalidInput(String),

    /// Image input supplied when the vision tower was not loaded.
    #[error("multimodal image input requires vision tower (loaded without vision support)")]
    VisionDisabled,
}
