//! Domain error types for `tensa-movieroll` (`AGENTS.md` § Error Handling).

use std::path::PathBuf;

use thiserror::Error;

/// Convenience result alias for `tensa-movieroll` operations.
pub type Result<T> = std::result::Result<T, MovieRollError>;

/// Structured error enumeration covering configuration, invariants, weights,
/// quantization, scheduling, and backend execution.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MovieRollError {
    /// Invalid configuration or request parameter rejected at the boundary.
    #[error("invalid MovieRoll configuration: {0}")]
    InvalidConfig(String),

    /// Violation of a streaming geometry, rolling queue, or KV-cache invariant.
    #[error("MovieRoll streaming invariant violated: {0}")]
    Invariant(String),

    /// Invalid or unsafe relative path / filename (`clade:RFC-159`).
    #[error("unsafe path `{path}`: {reason}")]
    UnsafePath {
        /// The offending path string.
        path: String,
        /// Human-readable rejection reason.
        reason: String,
    },

    /// Required checkpoint file or shared artifact is missing on disk.
    #[error("missing required MovieRoll artifact `{artifact}` under `{root}`: {hint}")]
    MissingArtifact {
        /// Logical component name (`dit`, `config`, `vae`, `text_encoder`).
        artifact: &'static str,
        /// Root directory searched.
        root: PathBuf,
        /// Actionable recovery hint for the user.
        hint: String,
    },

    /// Weight file or safetensors metadata parsing failure.
    #[error("weight loading error: {0}")]
    Weight(String),

    /// Insufficient VRAM or incompatible VRAM preset (e.g. `stream_playback` on 8 GB).
    #[error("VRAM budget error: {0}")]
    VramBudget(String),

    /// Filesystem I/O failure.
    #[error("I/O error at `{path}`: {source}")]
    Io {
        /// Path associated with the I/O operation.
        path: PathBuf,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// JSON serialization or deserialization failure.
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying `tensa-core` backend error.
    #[error("backend error: {0}")]
    Backend(#[from] tensa_core::BackendError),

    /// Operation was cancelled cooperatively by the caller.
    #[error("MovieRoll generation cancelled")]
    Cancelled,
}
