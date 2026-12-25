//! Domain error types for `tensa-nn` (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use tensa_autograd::AutogradError;
use tensa_tensor::TensorError;
use thiserror::Error;

/// Fallible result type for neural network module operations.
pub type Result<T> = std::result::Result<T, NnError>;

/// Errors returned by `tensa-nn`.
#[derive(Debug, Error)]
pub enum NnError {
    /// Underlying tensor error.
    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),

    /// Underlying autograd error.
    #[error("autograd error: {0}")]
    Autograd(#[from] AutogradError),

    /// State-dict key/shape mismatch or invalid module configuration.
    #[error("nn error: {0}")]
    InvalidModule(String),
}
