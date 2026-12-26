//! Error types for `fish-thinker` (`clade:RFC-134`).

use tensa_core::BackendError;
use thiserror::Error;

use crate::audio_encoder::FishAudioError;

/// Result alias for `fish-thinker`.
pub type Result<T> = std::result::Result<T, FishThinkerError>;

/// Errors returned by the Fish Thinker loader, multimodal prefill, or token decoder.
#[derive(Debug, Error)]
pub enum FishThinkerError {
    /// Invalid configuration or runtime argument.
    #[error("invalid argument `{field}`: {reason}")]
    InvalidArg {
        /// Field or argument name.
        field: &'static str,
        /// Validation reason.
        reason: String,
    },

    /// Missing or malformed checkpoint tensor.
    #[error("missing or malformed weight `{name}`: {reason}")]
    Weight {
        /// Tensor key.
        name: String,
        /// Failure detail.
        reason: String,
    },

    /// Tokenizer load/encode/decode error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// KV/GDN cache capacity or sequence state error.
    #[error("invalid decode state: {0}")]
    DecodeState(String),

    /// Audio encoder or log-mel frontend error.
    #[error("audio encoder error: {0}")]
    Audio(#[from] FishAudioError),

    /// GPU backend error.
    #[error("GPU backend error: {0}")]
    Backend(#[from] BackendError),

    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parse error.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}
