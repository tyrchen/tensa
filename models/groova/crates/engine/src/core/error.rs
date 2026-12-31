//! Structured error types for `tensa-groova` (`clade:DES-597` §1).

use thiserror::Error;

/// Unified result alias for `tensa-groova`.
pub type Result<T> = std::result::Result<T, GroovaError>;

/// Domain errors raised across checkpoint loading, validation, GPU execution, and audio export.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GroovaError {
    /// Filesystem or streaming I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON configuration parsing or semantic validation failure.
    #[error("invalid GroovaMusic configuration: {0}")]
    Config(String),

    /// Caller-supplied generation input violated safety or range bounds.
    #[error("invalid generation request: {0}")]
    InvalidInput(String),

    /// Combined prompt + ABC score + audio patch budget exceeds `max_length`.
    #[error("context budget exceeded: requested {requested} tokens > max_length {max_length}")]
    BudgetExceeded {
        /// Total tokens required by style, lyrics, ABC score, and `max_len`.
        requested: usize,
        /// Checkpoint maximum sequence length.
        max_length: usize,
    },

    /// BPE tokenizer loading or encoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Safetensors header, dtype, shape, or weight-key mismatch.
    #[error("weight error for '{key}': {message}")]
    Weight {
        /// Checkpoint tensor key or group prefix.
        key: String,
        /// Failure detail.
        message: String,
    },

    /// GPU backend initialization, compilation, or kernel execution error.
    #[error("GPU backend error: {0}")]
    Gpu(#[from] tensa_core::BackendError),

    /// Tensor shape or buffer capacity mismatch inside the GPU runtime.
    #[error("shape/buffer mismatch: {0}")]
    Shape(String),

    /// Non-finite (`NaN`/`Inf`) activations or waveforms detected at runtime.
    #[error("numerical instability detected in {stage}: {detail}")]
    NumericalInstability {
        /// Stage where non-finite values appeared.
        stage: &'static str,
        /// Diagnostic detail.
        detail: String,
    },

    /// Audio encoding or WAV formatting error.
    #[error("audio encoding error: {0}")]
    Audio(String),

    /// Caller cancelled an in-flight generation job.
    #[error("generation cancelled by caller")]
    Cancelled,
}

impl GroovaError {
    /// Convenience constructor for [`GroovaError::Weight`].
    #[must_use]
    pub fn weight(key: impl Into<String>, message: impl Into<String>) -> Self {
        Self::Weight {
            key: key.into(),
            message: message.into(),
        }
    }
}
