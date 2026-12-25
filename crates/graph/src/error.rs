//! Domain error types for `tensa-graph` (`clade:DES-497`, M2-PR1).
#![forbid(unsafe_code)]

use tensa_core::BackendError;
use tensa_tensor::TensorError;
use thiserror::Error;

/// Fallible result type for graph compilation and execution.
pub type Result<T> = std::result::Result<T, GraphError>;

/// Errors returned by `tensa-graph`.
#[derive(Debug, Error)]
pub enum GraphError {
    /// Underlying tensor execution error.
    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),

    /// Underlying backend / shader compilation error.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Malformed IR graph, invalid node reference, or unsupported fusion shape.
    #[error("graph error: {0}")]
    InvalidGraph(String),
}
