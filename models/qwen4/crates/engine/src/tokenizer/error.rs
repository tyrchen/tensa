//! Error types for `qwen4-rs-tokenizer`.

use std::path::PathBuf;

use thiserror::Error;

/// Errors produced by tokenization, Jinja rendering, output parsing, or `llguidance` constraints.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TokenizerError {
    /// Failed to read a tokenizer or chat template file from disk.
    #[error("failed to read `{path}`: {source}")]
    Io {
        /// File path that failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// HuggingFace `tokenizers` crate failure.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// `minijinja` template compilation or rendering failure.
    #[error("chat template error: {0}")]
    Template(#[from] minijinja::Error),

    /// `llguidance` grammar compilation or constraint execution failure.
    #[error("structured output grammar error: {0}")]
    Guidance(String),
}

/// Convenience result alias for `qwen4-rs-tokenizer`.
pub type Result<T> = std::result::Result<T, TokenizerError>;
