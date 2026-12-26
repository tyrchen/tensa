//! Error types for the `unlimited-svg` inference engine facade.

use thiserror::Error;

/// Top-level error returned by [`crate::engine::SvgEngine`] and model loading routines.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    /// Core preprocessing, option validation, or SVG XML validation error.
    #[error(transparent)]
    Core(#[from] crate::core::CoreError),

    /// Native Metal 4 runtime or weight loading error.
    #[error(transparent)]
    Metal(#[from] crate::metal_runtime::MetalError),

    /// Tokenizer loading or encoding/decoding error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Hugging Face Hub download or cache resolution error.
    #[error("model hub error: {0}")]
    Hub(String),

    /// Requested sequence length exceeds preallocated KV cache capacity.
    #[error("sequence length {needed} exceeds KV cache capacity {capacity}")]
    ContextOverflow {
        /// Required sequence length.
        needed: usize,
        /// Allocated KV cache capacity.
        capacity: usize,
    },

    /// Filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<tensa_core::BackendError> for EngineError {
    fn from(err: tensa_core::BackendError) -> Self {
        Self::Metal(err.into())
    }
}

/// Convenience result alias for `unlimited-svg`.
pub type Result<T> = std::result::Result<T, EngineError>;
