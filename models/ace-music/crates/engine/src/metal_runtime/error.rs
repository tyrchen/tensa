//! Error types for `ace-music-metal-runtime` (`clade:DES-438`).

use std::path::PathBuf;

use thiserror::Error;

/// Unified error type for native Apple Metal device initialization, shader dispatch, buffer
/// operations, and direct-`pread` safetensors weight loading.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MetalError {
    /// No Apple Silicon Metal GPU device was found on the host.
    #[error("no Metal GPU device available on this host")]
    NoDevice,

    /// Metal device, command queue, metallib, or pipeline initialization failure.
    #[error("Metal initialization error: {0}")]
    Init(String),

    /// Requested compute kernel function was not found in the loaded `.metallib`.
    #[error("missing Metal compute kernel '{0}'")]
    MissingKernel(String),

    /// Tensor shape, alignment, dtype, or buffer bounds mismatch.
    #[error("tensor/buffer shape error: {0}")]
    Shape(String),

    /// GPU command buffer reported an execution error.
    #[error("Metal GPU execution error: {0}")]
    Execution(String),

    /// Safetensors header, dtype, layout, or quantization metadata error.
    #[error("safetensors error: {0}")]
    Safetensors(String),

    /// Filesystem I/O failure while reading weight files.
    #[error("I/O error at '{path}': {source}")]
    Io {
        /// File path where I/O failed.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },
}

impl From<tensa_core::BackendError> for MetalError {
    fn from(err: tensa_core::BackendError) -> Self {
        match err {
            tensa_core::BackendError::NoDevice => Self::NoDevice,
            tensa_core::BackendError::CreationFailed(msg)
            | tensa_core::BackendError::Allocation(msg) => Self::Init(msg),
            tensa_core::BackendError::InsufficientMemory(info) => Self::Init(info.to_string()),
            tensa_core::BackendError::Pipeline { name, reason } => {
                Self::MissingKernel(format!("{name}: {reason}"))
            }
            tensa_core::BackendError::InvalidArgs { kernel, reason } => {
                Self::Shape(format!("{kernel}: {reason}"))
            }
            tensa_core::BackendError::Execution(msg) => Self::Execution(msg),
            other @ tensa_core::BackendError::UnexpectedHostSync { .. } => {
                Self::Execution(other.to_string())
            }
            tensa_core::BackendError::Io(source) => Self::Io {
                path: PathBuf::new(),
                source,
            },
            other => Self::Execution(other.to_string()),
        }
    }
}

/// Convenience `Result` alias for `ace-music-metal-runtime`.
pub type MetalResult<T> = Result<T, MetalError>;
