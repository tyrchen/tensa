//! Error types for `fish-atd` (`clade:RFC-134`).

use tensa_core::BackendError;
use thiserror::Error;

use crate::audio_encoder::FishAudioError;

/// Result alias for `fish-atd`.
pub type Result<T> = std::result::Result<T, FishAtdError>;

/// Errors returned by the ATD configuration loader, model engine, or streaming session.
#[derive(Debug, Error)]
pub enum FishAtdError {
    /// Validation or contract violation.
    #[error("invalid argument `{field}`: {reason}")]
    InvalidArg {
        /// Argument or field name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },

    /// Streaming session state violation (e.g., hard reset reached or preroll incomplete).
    #[error("invalid session state: {0}")]
    SessionState(String),

    /// Non-finite logits detected during forward execution.
    #[error("non-finite logits detected at engine chunk {chunk}")]
    NonFiniteLogits {
        /// Engine chunk index where NaN/Inf appeared.
        chunk: usize,
    },

    /// Missing or malformed checkpoint tensor.
    #[error("missing or malformed weight `{name}`: {reason}")]
    Weight {
        /// Safetensors key.
        name: String,
        /// Failure detail.
        reason: String,
    },

    /// Shared audio encoder or log-mel error.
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
