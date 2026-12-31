//! Error types for `strands-decider` (`clade:RFC-135`).

use thiserror::Error;

/// Result alias for `strands-decider`.
pub type Result<T> = std::result::Result<T, StrandsDeciderError>;

/// Errors produced while loading checkpoints, rendering prompts, or executing Gemma 4 decisions.
#[derive(Debug, Error)]
pub enum StrandsDeciderError {
    /// Underlying `tensa-core` GPU backend failure.
    #[error("gpu backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),
    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing or serialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// Tokenizer loading or encoding failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid or unsupported checkpoint configuration.
    #[error("config error: {0}")]
    Config(String),
    /// Missing or mismatched tensor weight.
    #[error("weight error for `{name}`: {reason}")]
    Weight {
        /// Tensor key name.
        name: String,
        /// Failure details.
        reason: String,
    },
    /// Invalid user decision request (schema, option bounds, context limit).
    #[error("invalid decision request: {0}")]
    InvalidRequest(String),
}

impl From<tensa_gemma4_backbone::Gemma4Error> for StrandsDeciderError {
    fn from(err: tensa_gemma4_backbone::Gemma4Error) -> Self {
        match err {
            tensa_gemma4_backbone::Gemma4Error::Backend(e) => Self::Backend(e),
            tensa_gemma4_backbone::Gemma4Error::Io(e) => Self::Io(e),
            tensa_gemma4_backbone::Gemma4Error::Json(e) => Self::Json(e),
            tensa_gemma4_backbone::Gemma4Error::Tokenizer(s) => Self::Tokenizer(s),
            tensa_gemma4_backbone::Gemma4Error::Config(s)
            | tensa_gemma4_backbone::Gemma4Error::UnsupportedArchitecture(s) => Self::Config(s),
            tensa_gemma4_backbone::Gemma4Error::Weight { name, reason } => {
                Self::Weight { name, reason }
            }
            tensa_gemma4_backbone::Gemma4Error::InvalidRequest(s) => Self::InvalidRequest(s),
            tensa_gemma4_backbone::Gemma4Error::Cancelled => {
                Self::InvalidRequest("request cancelled".to_owned())
            }
        }
    }
}

impl From<tensa_model_kit::ModelKitError> for StrandsDeciderError {
    fn from(err: tensa_model_kit::ModelKitError) -> Self {
        Self::from(tensa_gemma4_backbone::Gemma4Error::from(err))
    }
}
