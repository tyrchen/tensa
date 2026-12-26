//! Domain error definitions for `ace-music-rs-core` (`clade:DES-438`).

use std::path::PathBuf;

use thiserror::Error;

/// Unified error type returned by domain validation, config loading, and model manifest parsing.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CoreError {
    /// Input failed domain validation (range, length, charset, or invariant violation).
    #[error("validation failed: {0}")]
    Validation(String),

    /// Structured validation failure emitted by the `validator` crate.
    #[error("schema validation failed: {0}")]
    SchemaValidation(#[from] validator::ValidationErrors),

    /// Untrusted path attempted to escape the configured root directory or contained NUL/traversal.
    #[error("invalid path '{path}': {reason}")]
    InvalidPath {
        /// Offending path value.
        path: PathBuf,
        /// Human-readable reason for rejection.
        reason: String,
    },

    /// Configuration file parsing or loading failed.
    #[error("configuration error: {0}")]
    Config(#[from] config::ConfigError),

    /// Filesystem I/O failure.
    #[error("I/O error at '{path}': {source}")]
    Io {
        /// Path associated with the I/O failure.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON deserialization failure while parsing model metadata or configs.
    #[error("JSON parse error in '{path}': {source}")]
    Json {
        /// Path of the JSON file being parsed.
        path: PathBuf,
        /// Underlying `serde_json` error.
        #[source]
        source: serde_json::Error,
    },

    /// Model directory manifest is missing required components or has incompatible parameters.
    #[error("invalid model manifest: {0}")]
    Manifest(String),
}

/// Convenience `Result` alias for `ace-music-rs-core`.
pub type CoreResult<T> = Result<T, CoreError>;
