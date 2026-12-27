//! Domain error types for `tensa-inkling2` (`clade:DES-525`).

use std::path::PathBuf;

use thiserror::Error;

/// Fallible result type returned by `tensa-inkling2` operations.
pub type Result<T> = std::result::Result<T, Inkling2Error>;

/// Errors produced while loading, validating, or executing an `inkling2_loop` model.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Inkling2Error {
    /// Configuration failed structural or numeric invariant validation.
    #[error("invalid inkling2 configuration: {0}")]
    InvalidConfig(String),

    /// Runtime argument or tensor dimension violated a contract.
    #[error("invalid inkling2 argument: {0}")]
    InvalidArgs(String),

    /// Required checkpoint tensor or metadata file was missing or malformed.
    #[error("missing or malformed weight `{name}`: {reason}")]
    WeightFormat {
        /// Tensor or file name.
        name: String,
        /// Human-readable reason.
        reason: String,
    },

    /// Filesystem I/O failure while reading checkpoint metadata.
    #[error("failed to read `{path}`: {source}")]
    Io {
        /// Path being accessed.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON deserialization failure for `config.json` or `hf_quant_config.json`.
    #[error("failed to parse JSON `{path}`: {source}")]
    Json {
        /// JSON file path.
        path: PathBuf,
        /// Underlying parser error.
        #[source]
        source: serde_json::Error,
    },

    /// Tokenizer loading, encoding, or decoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Generation was cancelled cooperatively (e.g. client disconnect or shutdown).
    #[error("request cancelled")]
    Cancelled,

    /// GPU backend allocation, compilation, or dispatch error.
    #[error("GPU backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
}
