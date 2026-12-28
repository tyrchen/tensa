//! Domain error types for `tensa-optim` (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use tensa_autograd::AutogradError;
use tensa_core::BackendError;
use tensa_nn::NnError;
use tensa_tensor::TensorError;
use thiserror::Error;

/// Fallible result type for optimizer, scheduler, and loss operations.
pub type Result<T> = std::result::Result<T, OptimError>;

/// Errors returned by `tensa-optim`.
#[derive(Debug, Error)]
pub enum OptimError {
    /// Underlying backend / kernel error.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Underlying tensor error.
    #[error("tensor error: {0}")]
    Tensor(#[from] TensorError),

    /// Underlying autograd error.
    #[error("autograd error: {0}")]
    Autograd(#[from] AutogradError),

    /// Underlying neural network module error.
    #[error("nn error: {0}")]
    Nn(#[from] NnError),

    /// Invalid optimizer hyperparameter, loss input, or scheduler state.
    #[error("optim error: {0}")]
    InvalidConfig(String),
}
