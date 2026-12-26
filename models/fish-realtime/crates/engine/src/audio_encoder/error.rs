//! Error types for `fish-audio-encoder` (`clade:RFC-134`).

use tensa_core::BackendError;
use thiserror::Error;

/// Result alias for `fish-audio-encoder`.
pub type Result<T> = std::result::Result<T, FishAudioError>;

/// Errors returned by the streaming log-mel extractor, audio encoder loader, or GPU forward pass.
#[derive(Debug, Error)]
pub enum FishAudioError {
    /// Invalid configuration or runtime argument.
    #[error("invalid argument `{field}`: {reason}")]
    InvalidArg {
        /// Argument or config field name.
        field: &'static str,
        /// Human-readable validation reason.
        reason: String,
    },

    /// Missing or malformed checkpoint tensor.
    #[error("missing or malformed weight `{name}`: {reason}")]
    Weight {
        /// Safetensors tensor key.
        name: String,
        /// Human-readable failure reason.
        reason: String,
    },

    /// GPU backend or kernel dispatch error.
    #[error("GPU backend error: {0}")]
    Backend(#[from] BackendError),

    /// I/O error while reading configuration or weights.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parse error while reading `config.json` or `mel_calibration.json`.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}
