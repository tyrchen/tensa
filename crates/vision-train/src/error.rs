//! Error types for `tensa-vision-train`.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Result alias for `tensa-vision-train`.
pub type Result<T> = std::result::Result<T, VisionTrainError>;

/// Errors produced by cross-modal vision, diffusion, VLM, audio, and higher-order training recipes.
#[derive(Debug, Error)]
pub enum VisionTrainError {
    /// Invalid configuration or mismatched tensor dimensions.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Tensor primitive error.
    #[error("tensor error: {0}")]
    Tensor(#[from] tensa_tensor::TensorError),

    /// Autograd execution or differentiation error.
    #[error("autograd error: {0}")]
    Autograd(#[from] tensa_autograd::AutogradError),

    /// Neural network module error.
    #[error("nn error: {0}")]
    Nn(#[from] tensa_nn::NnError),

    /// Optimizer or loss error.
    #[error("optim error: {0}")]
    Optim(#[from] tensa_optim::OptimError),
}
