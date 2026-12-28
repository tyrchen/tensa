//! Error types for `tensa-dist`.
#![forbid(unsafe_code)]

use thiserror::Error;

/// Result alias for `tensa-dist`.
pub type Result<T> = std::result::Result<T, DistError>;

/// Errors returned by distributed process groups, NCCL dynamic loader, DDP, and ZeRO sharding.
#[derive(Debug, Error)]
pub enum DistError {
    /// Invalid distributed topology, rank, or shard configuration.
    #[error("invalid distributed config: {0}")]
    InvalidConfig(String),

    /// NCCL shared library (`libnccl.so.2`) is unavailable on this host or build.
    #[error("NCCL unavailable: {0}")]
    NcclUnavailable(String),

    /// NCCL collective or communicator call returned a non-success status code.
    #[error("NCCL error ({code}): {message}")]
    NcclError {
        /// Raw `ncclResult_t` error code.
        code: i32,
        /// Human-readable diagnostic from `ncclGetErrorString`.
        message: String,
    },

    /// Collective size, dtype, or rank count mismatch across peers.
    #[error("collective mismatch: {0}")]
    CollectiveMismatch(String),

    /// Tensor / backend error.
    #[error("tensor error: {0}")]
    Tensor(#[from] tensa_tensor::TensorError),

    /// Core backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Optimizer error.
    #[error("optimizer error: {0}")]
    Optim(#[from] tensa_optim::OptimError),
}
