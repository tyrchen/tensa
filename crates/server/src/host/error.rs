//! Failures at the host boundary.

use std::{io, path::PathBuf};

use thiserror::Error;

/// A host configuration, registration, serving or shutdown error.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HostError {
    /// A runtime slot already owns this ID.
    #[error("duplicate model ID '{0}'")]
    DuplicateModelId(String),
    /// A declared alias conflicts with another name.
    #[error("conflicting model alias '{0}'")]
    AliasConflict(String),
    /// A required model reference could not be resolved.
    #[error("unknown model '{0}'")]
    UnknownModel(String),
    /// The local checkpoint is missing or invalid.
    #[error("invalid checkpoint for '{model}' at {}: {reason}", path.display())]
    InvalidCheckpoint {
        /// Canonical model ID.
        model: String,
        /// Supplied local path.
        path: PathBuf,
        /// Diagnostic from the adapter.
        reason: String,
    },
    /// A family option or combination of options is invalid.
    #[error("{0}")]
    InvalidConfiguration(String),
    /// A capability plugin failed to initialize.
    #[error("plugin '{name}' failed: {reason}")]
    Plugin {
        /// Plugin name.
        name: String,
        /// Initialization diagnostic.
        reason: String,
    },
    /// The platform backend could not be initialized.
    #[error("backend initialization failed: {0}")]
    Backend(String),
    /// Opening the local artifact store failed.
    #[error("failed to open artifact store at {}: {source}", path.display())]
    ArtifactStore {
        /// Data directory passed to the artifact store.
        path: PathBuf,
        /// Underlying store initialization error.
        #[source]
        source: tensa_runtime::RuntimeError,
    },
    /// A runtime or artifact store operation failed.
    #[error(transparent)]
    Runtime(#[from] tensa_runtime::RuntimeError),
    /// A request was made after shutdown began.
    #[error("host is shutting down")]
    ShuttingDown,
    /// A shutdown phase exceeded its deadline.
    #[error("timed out waiting for {0}")]
    ShutdownTimeout(&'static str),
    /// A host task failed during shutdown.
    #[error("host task failed: {0}")]
    Task(#[from] tokio::task::JoinError),
    /// A file or transport operation failed.
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl HostError {
    /// Returns `true` when this error reflects a broken, incomplete, or incompatible local
    /// checkpoint that should be logged and skipped during cache auto-discovery rather than
    /// aborting host startup.
    #[must_use]
    pub const fn is_skippable_autodiscovery(&self) -> bool {
        matches!(self, Self::InvalidCheckpoint { .. } | Self::Io(_))
    }
}
