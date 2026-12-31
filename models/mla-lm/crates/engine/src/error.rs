//! Error types for `tensa-mla-lm` (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use tensa_core::BackendError;
use tensa_model_kit::ModelKitError;
use thiserror::Error;

/// Crate-wide error type for MLA + DeepSeekMoE configuration, weight loading, and inference.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MlaLmError {
    /// Invalid model configuration or violated architectural invariant.
    #[error("invalid MLA-LM config: {0}")]
    InvalidConfig(String),
    /// Invalid runtime argument or out-of-range input.
    #[error("invalid MLA-LM input: {0}")]
    InvalidInput(String),
    /// Required tensor key was not found in the checkpoint.
    #[error("missing tensor `{name}`")]
    MissingTensor {
        /// Tensor key or candidate list.
        name: String,
    },
    /// Tensor shape did not match the model configuration.
    #[error("shape mismatch for `{name}`: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        /// Tensor key.
        name: String,
        /// Expected row-major shape.
        expected: Vec<usize>,
        /// Actual row-major shape.
        actual: Vec<usize>,
    },
    /// Feature or weight format is unsupported on the active backend.
    #[error("unsupported MLA-LM operation: {0}")]
    Unsupported(String),
    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing failure.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    /// Underlying `tensa-model-kit` error.
    #[error("model-kit error: {0}")]
    ModelKit(#[from] ModelKitError),
    /// Underlying compute backend error.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
}

/// Convenient crate result alias.
pub type Result<T> = std::result::Result<T, MlaLmError>;

impl MlaLmError {
    /// Converts this error into a [`ModelKitError`] for [`tensa_model_kit::HybridModelRunner`].
    #[must_use]
    pub fn into_model_kit_error(self) -> ModelKitError {
        match self {
            Self::ModelKit(err) => err,
            Self::Backend(err) => ModelKitError::Backend(err),
            Self::InvalidConfig(msg) => ModelKitError::InvalidConfig(msg),
            Self::InvalidInput(msg) | Self::Unsupported(msg) => ModelKitError::InvalidInput(msg),
            Self::MissingTensor { name } => ModelKitError::MissingTensor { name },
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => ModelKitError::ShapeMismatch {
                name,
                expected,
                actual,
            },
            Self::Io(err) => ModelKitError::InvalidInput(format!("I/O error: {err}")),
            Self::Json(err) => ModelKitError::InvalidInput(format!("JSON error: {err}")),
        }
    }
}
