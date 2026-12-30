//! Error types for `unlimited-svg-metal-runtime`.

use thiserror::Error;

/// Error returned by native Apple Metal runtime operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MetalError {
    /// No Metal-capable Apple Silicon GPU was found.
    #[error("no Metal GPU device available on this host")]
    NoDevice,

    /// Metal failed to create a queue, command buffer, encoder, or residency set.
    #[error("Metal object creation failed: {0}")]
    CreationFailed(String),

    /// Metal refused a buffer or scratchpad arena allocation.
    #[error("Metal allocation failed: {0}")]
    Allocation(String),

    /// Failed to load the embedded AOT metallib or build a compute pipeline state.
    #[error("Metal pipeline error for '{name}': {reason}")]
    Pipeline {
        /// Function or library name.
        name: String,
        /// Error description from Metal.
        reason: String,
    },

    /// Invalid argument passed to a compute kernel wrapper.
    #[error("invalid arguments for kernel '{kernel}': {reason}")]
    InvalidArgs {
        /// Kernel or helper name.
        kernel: &'static str,
        /// Reason for rejection.
        reason: String,
    },

    /// GPU command buffer execution failed or encoder state was invalid.
    #[error("Metal execution error: {0}")]
    Execution(String),

    /// Safetensors header parsing or weight I/O error.
    #[error("weight loading error: {0}")]
    WeightLoad(String),

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for MetalError {
    fn from(err: tensa_core::BackendError) -> Self {
        match err {
            tensa_core::BackendError::NoDevice => Self::NoDevice,
            tensa_core::BackendError::CreationFailed(msg) => Self::CreationFailed(msg),
            tensa_core::BackendError::Allocation(msg) => Self::Allocation(msg),
            tensa_core::BackendError::InsufficientMemory(info) => {
                Self::Allocation(info.to_string())
            }
            tensa_core::BackendError::Pipeline { name, reason } => Self::Pipeline { name, reason },
            tensa_core::BackendError::InvalidArgs { kernel, reason } => {
                Self::InvalidArgs { kernel, reason }
            }
            tensa_core::BackendError::Execution(msg) => Self::Execution(msg),
            other @ tensa_core::BackendError::UnexpectedHostSync { .. } => {
                Self::Execution(other.to_string())
            }
            tensa_core::BackendError::Io(io) => Self::Io(io),
            other => Self::Execution(other.to_string()),
        }
    }
}

/// Convenience result alias for `unlimited-svg-metal-runtime`.
pub type Result<T> = std::result::Result<T, MetalError>;
