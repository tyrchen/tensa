//! Domain error types for `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use std::io;

use tensa_core::{BackendError, PathNameError};
use thiserror::Error;

/// Convenience result alias for `tensa-nemotron`.
pub type Result<T> = std::result::Result<T, NemotronError>;

/// Structured error enum for Nemotron-H configuration, weight loading, execution, and protocol
/// handling.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NemotronError {
    /// Invalid or inconsistent `config.json` parameters.
    #[error("invalid nemotron_h config: {0}")]
    InvalidConfig(String),
    /// Valid `nemotron_h` feature flag that is not yet enabled (e.g., Latent MoE or MTP).
    #[error("unsupported nemotron_h feature: {0}")]
    UnsupportedFeature(String),
    /// Invalid input argument, sequence length, or runtime invariant violation.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// Weight tensor missing, shape/dtype mismatch, or unsupported quantization encoding.
    #[error("weight loading error: {0}")]
    Weights(String),
    /// External filename or checkpoint path failed security validation (`clade:RFC-159`).
    #[error("unsafe checkpoint path: {0}")]
    PathValidation(#[from] PathNameError),
    /// Underlying GPU backend or `tensa-ops` kernel failure.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
    /// Tokenizer error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Chat template compilation or rendering failure.
    #[error("chat template error: {0}")]
    Template(String),
    /// Sequence exceeded the allocated cache `max_context`.
    #[error("context length exceeded: requested {requested} > max_context {max_context}")]
    ContextExceeded {
        /// Requested total sequence length.
        requested: usize,
        /// Allocated cache capacity.
        max_context: usize,
    },
    /// Non-finite activation, logit, or out-of-range GPU argmax output.
    #[error("numerical fault: {0}")]
    Numerical(String),
    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    /// JSON parsing or serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Session or cache slot entered poisoned state after a GPU/numerical fault.
    #[error("session state poisoned: {0}")]
    Poisoned(String),
    /// Generation cancelled cooperatively by client disconnect or abort signal.
    #[error("generation cancelled")]
    Cancelled,
}
