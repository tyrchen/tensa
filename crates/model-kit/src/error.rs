//! Domain error types for `tensa-model-kit`.
#![forbid(unsafe_code)]

use tensa_core::BackendError;
use tensa_hub::HubError;
use tensa_ops::SpeculativeError;
use thiserror::Error;

/// Unified error type returned by `tensa-model-kit` primitives.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ModelKitError {
    /// Underlying compute backend error (allocation, kernel launch, I/O, etc.).
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Speculative decoding configuration or verification error.
    #[error("speculative decoding error: {0}")]
    Speculative(#[from] SpeculativeError),

    /// Hugging Face Hub download or cache validation error.
    #[error("hub error: {0}")]
    Hub(#[from] HubError),

    /// Invalid configuration parameter.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Invalid runtime argument or slice length.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Numerical instability (e.g. NaN or all-non-finite logits).
    #[error("numerical error: {0}")]
    Numerical(String),

    /// Required tensor was not found in the safetensors repository.
    #[error("missing tensor '{name}'")]
    MissingTensor {
        /// Tensor key requested from the checkpoint.
        name: String,
    },

    /// Loaded tensor shape did not match the model's expected shape.
    #[error("shape mismatch for tensor '{name}': expected {expected:?}, actual {actual:?}")]
    ShapeMismatch {
        /// Tensor key.
        name: String,
        /// Expected dimensions.
        expected: Vec<usize>,
        /// Actual dimensions recorded in safetensors header.
        actual: Vec<usize>,
    },

    /// Loaded tensor byte size did not match `elements * dtype_size`.
    #[error(
        "byte size mismatch for tensor '{name}': expected {expected} bytes, actual {actual} bytes"
    )]
    ByteSizeMismatch {
        /// Tensor key.
        name: String,
        /// Expected byte count.
        expected: usize,
        /// Actual byte count recorded in safetensors header.
        actual: usize,
    },

    /// Tensor dtype is not supported by the requested typed loader.
    #[error("unsupported dtype '{dtype}' for tensor '{name}'")]
    UnsupportedDtype {
        /// Tensor key.
        name: String,
        /// Safetensors dtype tag.
        dtype: String,
    },

    /// KV cache sequence length exceeded its configured capacity.
    #[error("KV cache capacity exceeded: requested {requested}, capacity {capacity}")]
    CacheCapacityExceeded {
        /// Requested sequence length.
        requested: usize,
        /// Configured maximum sequence capacity.
        capacity: usize,
    },

    /// KV cache snapshot or truncation geometry/state mismatch.
    #[error("KV cache snapshot/state mismatch: {0}")]
    SnapshotMismatch(String),
}

/// Convenience result alias using [`ModelKitError`].
pub type Result<T> = std::result::Result<T, ModelKitError>;
