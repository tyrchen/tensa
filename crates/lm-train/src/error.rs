//! Error types for the `tensa-lm-train` Causal LM training engine.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Result alias for `tensa-lm-train` operations.
pub type Result<T> = std::result::Result<T, LmTrainError>;

/// Errors produced by [`crate::CausalLmModel`], [`crate::CausalLoraTrainer`],
/// [`crate::CausalSampler`], and [`crate::checkpoint`].
#[derive(Debug, Error)]
pub enum LmTrainError {
    /// Invalid configuration, hyperparameters, or unsupported model architecture.
    #[error("configuration error: {0}")]
    Config(String),

    /// Missing, corrupted, or shape-mismatched safetensors weights or checkpoint files.
    #[error("weight error ({name}): {reason}")]
    Weight {
        /// Tensor or file name.
        name: String,
        /// Failure detail.
        reason: String,
    },

    /// Invalid dataset, prompt, or API request input.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// Tokenizer loading or encoding/decoding error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// GPU allocation or command-buffer execution failed due to insufficient GPU memory.
    ///
    /// Recognized by [`crate::checkpoint::run_with_oom_backoff`] to halve `micro_batch` and retry.
    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),

    /// Underlying GPU backend error.
    #[error("GPU backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Underlying tensor runtime error.
    #[error("tensor error: {0}")]
    Tensor(#[from] tensa_tensor::TensorError),

    /// Underlying autograd engine error.
    #[error("autograd error: {0}")]
    Autograd(#[from] tensa_autograd::AutogradError),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parsing or serialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl LmTrainError {
    /// Returns `true` when this error represents a GPU out-of-memory condition suitable for
    /// automatic `micro_batch` halving.
    #[must_use]
    pub fn is_oom(&self) -> bool {
        match self {
            Self::OutOfMemory(_) => true,
            Self::Backend(err) => {
                let lower = err.to_string().to_ascii_lowercase();
                lower.contains("out of memory")
                    || lower.contains("oom")
                    || lower.contains("allocation failed")
                    || lower.contains("cuda_error_out_of_memory")
            }
            _ => false,
        }
    }
}
