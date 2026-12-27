//! Error types for `gemma4-rs` (`clade:DES-479`).

use thiserror::Error;

/// Result alias for `gemma4-rs`.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors produced by Gemma 4 chat/multimodal loading, prompt rendering, and generation.
#[derive(Debug, Error)]
pub enum Error {
    /// Failure to compile, execute or validate a response constraint.
    #[error(transparent)]
    Guidance(#[from] tensa_guidance::GuidanceError),
    /// The token budget ended before a valid response could be delivered.
    #[error("structured output truncated after {generated_tokens} tokens")]
    Length {
        /// Number of sampled content tokens.
        generated_tokens: usize,
    },
    /// Underlying Gemma 4 GPU backbone failure.
    #[error("Gemma 4 backbone error: {0}")]
    Backbone(#[from] tensa_gemma4_backbone::Gemma4Error),
    /// Generation was cancelled by the caller or client disconnect.
    #[error("generation cancelled")]
    Cancelled,
    /// Tokenizer encoding or decoding failure.
    #[error("Gemma 4 tokenizer error: {0}")]
    Tokenizer(String),
    /// Invalid generation input, sampling options, image payload, or tool schema.
    #[error("Gemma 4 input error: {0}")]
    InvalidInput(String),
}
