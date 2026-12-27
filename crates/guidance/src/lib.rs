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

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Maximum serialized JSON Schema size accepted by guidance compilation (64 KiB).
pub const MAX_SCHEMA_BYTES: usize = 64 * 1024;
/// Maximum JSON Schema nesting depth accepted by guidance compilation.
pub const MAX_SCHEMA_DEPTH: usize = 64;
/// Maximum UTF-8 byte length for [`ResponseFormat::JsonSchema`] `name` metadata.
pub const MAX_SCHEMA_NAME_BYTES: usize = 128;
/// Maximum UTF-8 byte length for [`ResponseFormat::JsonSchema`] `description` metadata.
pub const MAX_SCHEMA_DESCRIPTION_BYTES: usize = 4 * 1024;
/// Maximum UTF-8 byte length for raw regex or Lark grammar strings (64 KiB).
pub const MAX_GRAMMAR_TEXT_BYTES: usize = 64 * 1024;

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

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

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
        #[serde(default, deserialize_with = "deserialize_null_default")]
        strict: bool,
    },
}

impl ResponseFormat {
    /// Validates metadata and schema resource bounds without compiling a grammar.
    ///
    /// Call at HTTP / RPC ingress before queueing requests or loading models on demand.
    ///
    /// # Errors
    ///
    /// Returns [`GuidanceError::Limit`] when `name`, `description`, or `schema` exceeds
    /// configured byte/depth bounds, or [`GuidanceError::InvalidSchema`] when metadata
    /// contains illegal control characters.
    pub fn validate_bounds(&self) -> Result<(), GuidanceError> {
        let Self::JsonSchema {
            name,
            description,
            schema,
            ..
        } = self
        else {
            return Ok(());
        };
        if name.len() > MAX_SCHEMA_NAME_BYTES {
            return Err(GuidanceError::Limit(format!(
                "schema name exceeds {MAX_SCHEMA_NAME_BYTES} bytes"
            )));
        }
        if name.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err(GuidanceError::InvalidSchema(
                "schema name must not contain control characters".into(),
            ));
        }
        if let Some(desc) = description {
            if desc.len() > MAX_SCHEMA_DESCRIPTION_BYTES {
                return Err(GuidanceError::Limit(format!(
                    "schema description exceeds {MAX_SCHEMA_DESCRIPTION_BYTES} bytes"
                )));
            }
            if desc.as_bytes().contains(&0) {
                return Err(GuidanceError::InvalidSchema(
                    "schema description must not contain NUL bytes".into(),
                ));
            }
        }
        let mut remaining = MAX_SCHEMA_BYTES;
        check_schema_budget(schema, 0, &mut remaining)
    }
}

/// Enforces nesting depth and a strict serialized-size lower bound in a single pass
/// so oversized schemas fail before cloning or stringification.
fn check_schema_budget(
    value: &Value,
    depth: usize,
    remaining: &mut usize,
) -> Result<(), GuidanceError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(GuidanceError::Limit(format!(
            "schema nesting exceeds {MAX_SCHEMA_DEPTH}"
        )));
    }
    let charge = |rem: &mut usize, bytes: usize| -> Result<(), GuidanceError> {
        *rem = rem
            .checked_sub(bytes)
            .ok_or_else(|| GuidanceError::Limit("schema exceeds 64 KiB".into()))?;
        Ok(())
    };
    match value {
        Value::Null => charge(remaining, 4),
        Value::Bool(b) => charge(remaining, if *b { 4 } else { 5 }),
        Value::Number(_) => charge(remaining, 1),
        Value::String(s) => charge(remaining, s.len().saturating_add(2)),
        Value::Array(items) => {
            charge(
                remaining,
                2usize.saturating_add(items.len().saturating_sub(1)),
            )?;
            for item in items {
                check_schema_budget(item, depth + 1, remaining)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            charge(
                remaining,
                2usize.saturating_add(map.len().saturating_sub(1)),
            )?;
            for (k, v) in map {
                charge(remaining, k.len().saturating_add(3))?;
                check_schema_budget(v, depth + 1, remaining)?;
            }
            Ok(())
        }
    }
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
