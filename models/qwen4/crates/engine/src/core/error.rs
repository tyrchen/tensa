//! Domain error types for `qwen4-rs-core`.

use thiserror::Error;

/// Errors returned by domain validation and configuration loading.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CoreError {
    /// Invalid external input at a trust boundary.
    #[error("invalid input for `{field}`: {reason}")]
    Validation {
        /// Name of the rejected field.
        field: &'static str,
        /// Human-readable validation reason.
        reason: String,
    },

    /// Configuration file or environment error.
    #[error("configuration error: {0}")]
    Config(#[from] config::ConfigError),
}

/// Convenience result alias for `qwen4-rs-core`.
pub type Result<T> = std::result::Result<T, CoreError>;
