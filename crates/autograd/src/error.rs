//! Domain error types for `tensa-autograd` (`clade:DES-497`, M1-PR2).
#![forbid(unsafe_code)]

use tensa_core::BackendError;
use tensa_tensor::TensorError;
use thiserror::Error;

/// Fallible result type for autograd operations.
pub type Result<T> = std::result::Result<T, AutogradError>;

/// Errors returned by `tensa-autograd`.
#[derive(Debug, Error)]
pub enum AutogradError {
    /// Underlying tensor operation error.
    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),

    /// Underlying backend error (from fused `CustomFunction` super-ops).
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Invalid differentiation request (e.g., non-scalar `backward()` without `grad_output`,
    /// or input not reachable from output when `allow_unused == false`).
    #[error("autograd error: {0}")]
    InvalidGrad(String),
}
