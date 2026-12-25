//! Domain error types for `tensa-tensor` (`clade:DES-497`).
#![forbid(unsafe_code)]

use tensa_core::{BackendError, DType};
use thiserror::Error;

/// Fallible result type for tensor operations.
pub type Result<T> = std::result::Result<T, TensorError>;

/// Errors returned by `tensa-tensor` operations.
#[derive(Debug, Error)]
pub enum TensorError {
    /// Underlying compute backend failure.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Shape, rank, stride, or broadcast incompatibility.
    #[error("shape error: {0}")]
    Shape(String),

    /// Axis/dimension out of bounds.
    #[error("dimension {dim} out of range for rank {rank}")]
    DimOutOfRange {
        /// Requested signed dimension index.
        dim: i32,
        /// Tensor rank.
        rank: usize,
    },

    /// Element dtype mismatch or unsupported dtype for an operation.
    #[error("dtype error: expected {expected}, got {got:?}")]
    DType {
        /// Human-readable expected dtype description.
        expected: &'static str,
        /// Actual dtype encountered.
        got: DType,
    },

    /// Invalid argument or numerical precondition failure.
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}
