//! Domain-specific error types for [`crate`] (`clade:DES-526`).
#![forbid(unsafe_code)]

use std::path::PathBuf;

use thiserror::Error;

/// Fallible result alias for Fun-CosyVoice 3.0 operations.
pub type Result<T> = std::result::Result<T, CosyVoice3Error>;

/// Errors produced by Fun-CosyVoice 3.0 configuration, weight loading, frontend normalization,
/// audio encoding, streaming state machine, or GPU backend execution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CosyVoice3Error {
    /// Invalid or inconsistent model configuration.
    #[error("cosyvoice3 config error: {0}")]
    Config(String),

    /// External input failed boundary validation (length, duration, injection, silence, range).
    #[error("cosyvoice3 invalid input ({field}): {reason}")]
    Validation {
        /// Offending field or boundary name.
        field: &'static str,
        /// Human-readable reason for rejection.
        reason: String,
    },

    /// Missing, corrupted, or shape-mismatched Safetensors weight.
    #[error("cosyvoice3 weight error ({key}): {reason}")]
    Weight {
        /// Tensor key or checkpoint filename.
        key: String,
        /// Detailed mismatch or load failure reason.
        reason: String,
    },

    /// Audio decoding, resampling, or spectrogram extraction failed.
    #[error("cosyvoice3 audio error: {0}")]
    Audio(String),

    /// Tokenizer loading or text encoding failed.
    #[error("cosyvoice3 tokenizer error: {0}")]
    Tokenizer(String),

    /// Streaming session state machine transition error (e.g. out-of-order event or closed state).
    #[error("cosyvoice3 session state error: {0}")]
    SessionState(String),

    /// Voice profile cache error.
    #[error("cosyvoice3 voice cache error: {0}")]
    VoiceCache(String),

    /// Synthesis cancelled by caller, barge-in, or shutdown.
    #[error("cosyvoice3 synthesis cancelled")]
    Cancelled,

    /// Underlying `tensa-core` / GPU backend error.
    #[error("cosyvoice3 backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Shared `tensa-model-kit` sampling, weight, or KV cache error.
    #[error("cosyvoice3 model-kit error: {0}")]
    ModelKit(#[from] tensa_model_kit::ModelKitError),

    /// Filesystem I/O error with offending path.
    #[error("cosyvoice3 io error at {}: {source}", path.display())]
    Io {
        /// Path that caused the I/O failure.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}

impl CosyVoice3Error {
    /// Constructs a [`Self::Validation`] error.
    #[must_use]
    pub fn validation(field: &'static str, reason: impl Into<String>) -> Self {
        Self::Validation {
            field,
            reason: reason.into(),
        }
    }

    /// Constructs a [`Self::Weight`] error.
    #[must_use]
    pub fn weight(key: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::Weight {
            key: key.into(),
            reason: reason.into(),
        }
    }

    /// Constructs an [`Self::Io`] error bound to `path`.
    #[must_use]
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}
