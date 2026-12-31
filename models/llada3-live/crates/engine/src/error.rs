//! Domain-specific error types for `tensa-llada3-live` (`clade:RFC-175`, `clade:DES-598`).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use thiserror::Error;

/// Fallible result type for `tensa-llada3-live`.
pub type Result<T> = std::result::Result<T, Llada3Error>;

/// Structured error enumeration for LLaDA3.0-Live configuration, weight loading,
/// full-duplex protocol enforcement, and GPU execution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Llada3Error {
    /// I/O error reading configuration, router, or checkpoint files.
    #[error("I/O error at `{path}`: {source}")]
    Io {
        /// Path that triggered the I/O failure.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },

    /// JSON deserialization failure for config or router metadata.
    #[error("JSON parse error in `{context}`: {source}")]
    Json {
        /// Logical file or component name.
        context: &'static str,
        /// Underlying serde JSON error.
        #[source]
        source: serde_json::Error,
    },

    /// Safetensors archive parsing or tensor lookup failure.
    #[error("safetensors error for `{name}`: {reason}")]
    Safetensors {
        /// Tensor or archive name.
        name: String,
        /// Failure detail.
        reason: String,
    },

    /// Invalid configuration, path traversal, or out-of-range input at the trust boundary.
    #[error("invalid argument `{field}`: {reason}")]
    InvalidArg {
        /// Offending field or parameter name.
        field: &'static str,
        /// Validation failure explanation.
        reason: String,
    },

    /// Duplex protocol invariant violation (unexpected state token, missing `<im_end>`, etc.).
    #[error("duplex protocol error: {0}")]
    Protocol(String),

    /// Context KV/KDA cache capacity exceeded.
    #[error("context capacity exhausted: required {required} > capacity {capacity}")]
    ContextExhausted {
        /// Required token slots.
        required: usize,
        /// Allocated capacity.
        capacity: usize,
    },

    /// Session or cache entered a poisoned state after an unrecoverable error or NaN detection.
    #[error("session poisoned: {0}")]
    Poisoned(String),

    /// GPU backend or kernel dispatch error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
}

impl Llada3Error {
    /// Constructs an [`Llada3Error::InvalidArg`] value.
    #[must_use]
    pub fn invalid_arg(field: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidArg {
            field,
            reason: reason.into(),
        }
    }
}
