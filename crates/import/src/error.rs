//! Error types for `tensa-import`.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Result alias for `tensa-import`.
pub type Result<T> = std::result::Result<T, ImportError>;

/// Errors returned while validating, loading, or executing an imported PyTorch ATen Core IR
/// program.
#[derive(Debug, Error)]
pub enum ImportError {
    /// Malformed or invalid exported IR schema.
    #[error("invalid exported program: {0}")]
    InvalidSchema(String),

    /// Unsupported ATen operator in the exported graph.
    #[error("unsupported ATen op '{0}'")]
    UnsupportedOp(String),

    /// Missing required weight, buffer, or runtime input tensor.
    #[error("missing tensor '{0}'")]
    MissingTensor(String),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parse/serialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Tensor primitive error.
    #[error("tensor error: {0}")]
    Tensor(#[from] tensa_tensor::TensorError),

    /// Autograd execution error.
    #[error("autograd error: {0}")]
    Autograd(#[from] tensa_autograd::AutogradError),

    /// Module state-dict / Safetensors error.
    #[error("nn error: {0}")]
    Nn(#[from] tensa_nn::NnError),

    /// Graph IR / JIT compilation error.
    #[error("graph error: {0}")]
    Graph(#[from] tensa_graph::GraphError),
}
