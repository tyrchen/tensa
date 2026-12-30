//! Error types for `tensa-runtime`.

use thiserror::Error;

/// Result alias for runtime operations.
pub type Result<T> = std::result::Result<T, RuntimeError>;

/// Errors produced by model scheduling, memory budgeting, job tracking, or artifact storage.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// Requested model ID is not registered in the runtime catalog.
    #[error("model '{0}' is not registered")]
    ModelNotFound(String),

    /// Cannot fit the requested model inside the configured GPU memory budget even after evicting
    /// all idle unpinned models.
    #[error(
        "GPU memory budget exceeded: need {needed_bytes}B (used {used_bytes}B / budget \
         {budget_bytes}B); retry after {retry_after_s}s"
    )]
    MemoryBudgetExceeded {
        /// Estimated bytes needed for the requested model.
        needed_bytes: u64,
        /// Bytes currently held by active/pinned models.
        used_bytes: u64,
        /// Configured runtime memory budget in bytes.
        budget_bytes: u64,
        /// Suggested retry backoff in seconds.
        retry_after_s: u64,
    },

    /// Requested model is currently serving active requests and cannot be unloaded immediately.
    #[error("model '{id}' has {active_leases} active lease(s) and cannot be unloaded right now")]
    ModelBusy {
        /// Model identifier.
        id: String,
        /// Number of active leases.
        active_leases: usize,
    },

    /// Model loader returned an error while loading weights or compiling pipelines.
    #[error("failed to load model '{id}': {reason}")]
    LoadFailed {
        /// Model identifier.
        id: String,
        /// Human-readable error message.
        reason: String,
    },

    /// Requested async job ID does not exist.
    #[error("job '{0}' not found")]
    JobNotFound(String),

    /// Requested artifact ID does not exist or failed path validation.
    #[error("artifact '{0}' not found")]
    ArtifactNotFound(String),

    /// Invalid user-supplied identifier or configuration parameter.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Underlying GPU backend error.
    #[error("GPU backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Underlying SQLite metadata error.
    #[error("storage database error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
