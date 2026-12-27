//! Token-level response constraints shared by language model engines.
//!
//! Compile once per tokenizer and schema, then start a fresh constraint per sequence.
//! A legal prefix is not necessarily complete. Validate the decoded value before delivery.
//!
//! The default build provides contracts only. Enable `llguidance` for a custom
//! tokenizer bridge or `hf` to bind Hugging Face tokenizer JSON. The resulting
//! mask indexes original IDs even when the model uses a compact readout head.
//!
//! ```
//! use tensa_guidance::{Mask, ResponseFormat};
//! assert_eq!(ResponseFormat::default(), ResponseFormat::Text);
//! assert!(Mask::Allow(&[2]).allows(1));
//! ```
//!
//! ```no_run
//! # #[cfg(feature = "hf")]
//! # fn example(bytes: &[u8]) -> Result<(), tensa_guidance::GuidanceError> {
//! use tensa_guidance::{GuidanceFactory, HfTokenizer, LlgFactory, ResponseFormat};
//! let tokenizer = HfTokenizer::new(bytes, &[1, 106], Some(262_144))?;
//! let factory = LlgFactory::new(&tokenizer)?;
//! let grammar = factory.compile(&ResponseFormat::JsonObject)?;
//! let mut sequence = grammar.start()?;
//! let first_mask = sequence.next_mask()?;
//! assert!(!first_mask.allows(106));
//! # Ok(())
//! # }
//! ```
#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

#[cfg(feature = "llguidance")]
mod driver;
#[cfg(feature = "llguidance")]
pub use driver::OwnedGrammarDriver;
#[cfg(feature = "llguidance")]
mod parser;
#[cfg(feature = "hf")]
pub use parser::HfTokenizer;
#[cfg(feature = "llguidance")]
pub use parser::{GuidanceMatcher, LlgFactory, TokenizerBridge};

/// Requested output language. Metadata never relaxes final schema validation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "json_schema", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Ordinary unconstrained generation.
    #[default]
    Text,
    /// A single JSON object.
    JsonObject,
    /// A single JSON value satisfying the supplied schema.
    JsonSchema {
        /// Application-defined identifier.
        name: String,
        /// Optional documentation.
        #[serde(default)]
        description: Option<String>,
        /// JSON Schema document.
        schema: Value,
        /// Request strict enforcement. Both modes validate the completed response.
        #[serde(default)]
        strict: bool,
    },
}

/// Constraint at the next sample position, in original tokenizer ID order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mask<'a> {
    /// No restriction.
    Free,
    /// One bit per ID, least significant bit first. Missing bits are denied.
    Allow(&'a [u32]),
    /// Grammar completed without requiring an EOS token.
    Stop,
}

impl Mask<'_> {
    /// Checks a candidate against this mask.
    #[must_use]
    pub fn allows(self, id: u32) -> bool {
        match self {
            Self::Free => true,
            Self::Stop => false,
            Self::Allow(words) => words
                .get(id as usize / 32)
                .is_some_and(|w| w & (1 << (id % 32)) != 0),
        }
    }
}

/// Errors at compilation, sampling and final validation boundaries.
#[derive(Debug, Clone, Error)]
#[non_exhaustive]
pub enum GuidanceError {
    /// Schema is malformed or contains an unresolved reference.
    #[error("invalid schema: {0}")]
    InvalidSchema(String),
    /// The grammar compiler cannot implement this request.
    #[error("unsupported grammar: {0}")]
    Unsupported(String),
    /// Tokenizer and model must agree on IDs and termination policy.
    #[error("incompatible tokenizer: {0}")]
    Tokenizer(String),
    /// No legal continuation remains.
    #[error("empty token mask")]
    EmptyMask,
    /// Attempted to advance with a denied token.
    #[error("illegal token {0}")]
    IllegalCommit(u32),
    /// The request exceeds a bounded resource.
    #[error("guidance resource limit: {0}")]
    Limit(String),
    /// A matcher failed while executing the grammar.
    #[error("grammar execution failed: {0}")]
    Execution(String),
    /// Generation ended before reaching an accepting state.
    #[error("incomplete structured output")]
    Incomplete,
    /// Decoded output is invalid JSON or violates its schema.
    #[error("invalid structured output: {0}")]
    Validation(String),
}

/// Mutable state for exactly one generated sequence.
pub trait TokenConstraint: Send {
    /// Computes a mask valid until the next mutation.
    /// # Errors
    /// Fails on parser errors or an empty mask.
    fn next_mask(&mut self) -> Result<Mask<'_>, GuidanceError>;
    /// Advances one selected non-EOS token.
    /// # Errors
    /// Rejects illegal tokens.
    fn commit(&mut self, token: u32) -> Result<(), GuidanceError>;
    /// Whether termination is legal now.
    /// # Errors
    /// Propagates matcher errors.
    fn accepting(&self) -> Result<bool, GuidanceError>;
}

/// Immutable grammar template and corresponding final validator.
pub trait CompiledGrammar: Send + Sync {
    /// Starts independent state even when reusing a prompt cache.
    /// # Errors
    /// Fails if the parser cannot initialize.
    fn start(&self) -> Result<Box<dyn TokenConstraint>, GuidanceError>;
    /// Checks the complete decoded response.
    /// # Errors
    /// Rejects malformed or schema-invalid output.
    fn validate(&self, content: &str) -> Result<(), GuidanceError>;
}

/// Compiles and caches formats within a resident tokenizer's lifetime.
pub trait GuidanceFactory: Send + Sync {
    /// Obtains an immutable template.
    /// # Errors
    /// Rejects invalid, unsupported or oversized schemas.
    fn compile(&self, format: &ResponseFormat) -> Result<Arc<dyn CompiledGrammar>, GuidanceError>;
}

/// Result returned by [`GrammarDriver::next_mask`] on each decode step.
#[derive(Debug)]
pub enum MaskAction {
    /// Allow all vocabulary tokens unconstrained (e.g. inside `<think>...</think>`).
    Unconstrained,
    /// Restrict logits to tokens whose bit is set in the compact `u32` bitmask.
    Bitmask(Vec<u32>),
    /// Grammar reached a mandatory stop state; terminate generation cleanly.
    Stop,
}

/// Stateful grammar controller driving constrained decoding (`llguidance`).
pub trait GrammarDriver {
    /// Returns the allowed-token mask for the next decode position.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if mask computation fails.
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String>;

    /// Commits one accepted token into the grammar state.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if `tok` violates the active grammar.
    fn commit_token(&mut self, tok: u32) -> std::result::Result<(), String>;

    /// Returns `true` when this driver supports [`Self::rollback`] for speculative multi-token
    /// verification (`clade:DES-478` V5-P1).
    fn supports_speculative(&self) -> bool {
        false
    }

    /// Rolls back the last `num_tokens` speculatively committed tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if the underlying grammar state cannot roll back `num_tokens`.
    fn rollback(&mut self, num_tokens: usize) -> std::result::Result<(), String> {
        if num_tokens == 0 {
            Ok(())
        } else {
            Err("grammar driver does not support speculative rollback".to_owned())
        }
    }

    /// Returns deterministically forced fast-forward tokens at the current grammar state
    /// (Jump-Forward decoding; empty when unconstrained or multiple branches exist).
    fn compute_ff_tokens(&mut self) -> Vec<u32> {
        Vec::new()
    }
}

impl GrammarDriver for () {
    fn next_mask(&mut self) -> std::result::Result<MaskAction, String> {
        Ok(MaskAction::Unconstrained)
    }

    fn commit_token(&mut self, _tok: u32) -> std::result::Result<(), String> {
        Ok(())
    }
}
