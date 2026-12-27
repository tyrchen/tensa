//! Compatibility adapters for the shared tokenizer-bound guidance runtime.

use std::path::Path;

pub use tensa_guidance::OwnedGrammarDriver;
use tensa_guidance::{
    GuidanceError, HfTokenizer, LlgFactory, Mask, ResponseFormat, TokenConstraint,
};

use crate::{
    core::ResponseConstraint,
    tokenizer::error::{Result, TokenizerError},
};

fn guidance(error: GuidanceError) -> TokenizerError {
    TokenizerError::Guidance(error.to_string())
}

/// Qwen tokenizer binding, shared by all request matchers.
#[derive(Clone, Debug)]
pub struct GuidanceFactory(LlgFactory);

impl GuidanceFactory {
    /// Loads the checkpoint tokenizer.
    /// # Errors
    /// Returns a guidance error on tokenizer or parser initialization failure.
    #[allow(
        clippy::disallowed_methods,
        reason = "synchronous checkpoint initialization before serving requests"
    )]
    pub fn from_tokenizer_file(path: &Path, eos: Option<u32>) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| TokenizerError::Guidance(e.to_string()))?;
        let tokenizer = HfTokenizer::new(&bytes, eos.as_slice(), None).map_err(guidance)?;
        Ok(Self(LlgFactory::new(&tokenizer).map_err(guidance)?))
    }

    /// Returns the shared compiler for typed response formats and final validation.
    #[must_use]
    pub const fn compiler(&self) -> &LlgFactory {
        &self.0
    }

    /// Starts an independent request, preserving the Qwen regex and Lark extensions.
    /// # Errors
    /// Rejects invalid constraints.
    pub fn create_matcher(&self, constraint: &ResponseConstraint) -> Result<GuidanceMatcher> {
        let matcher = match constraint {
            ResponseConstraint::JsonObject => self.0.start_matcher(&ResponseFormat::JsonObject),
            ResponseConstraint::JsonSchema { name, schema } => {
                self.0.start_matcher(&ResponseFormat::JsonSchema {
                    name: name.clone(),
                    schema: schema.clone(),
                    description: None,
                    strict: true,
                })
            }
            ResponseConstraint::Regex { pattern } => self.0.regex(pattern),
            ResponseConstraint::Lark { grammar } => self.0.lark(grammar),
        };
        matcher.map(GuidanceMatcher).map_err(guidance)
    }
}

/// Per-sequence matcher with Qwen's owned-mask API.
#[derive(Debug)]
pub struct GuidanceMatcher(tensa_guidance::GuidanceMatcher);

impl GuidanceMatcher {
    /// Transfers this sequence to the shared speculative driver.
    #[must_use]
    pub fn into_driver(self, activate_after: Option<u32>) -> OwnedGrammarDriver {
        OwnedGrammarDriver::new(self.0, activate_after)
    }

    /// Whether the parser has stopped.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.0.is_stopped()
    }
    /// Materializes the mask for mapped GPU readout.
    /// # Errors
    /// Propagates parser errors.
    pub fn compute_mask_words(&mut self) -> Result<Option<Vec<u32>>> {
        match self.0.next_mask().map_err(guidance)? {
            Mask::Allow(words) => Ok(Some(words.to_vec())),
            Mask::Stop => Ok(None),
            Mask::Free => Err(TokenizerError::Guidance(
                "expected constrained matcher".into(),
            )),
        }
    }
    /// Commits a token. Post-stop commits remain idempotent.
    /// # Errors
    /// Rejects illegal tokens.
    pub fn commit_token(&mut self, id: u32) -> Result<()> {
        if self.is_stopped() {
            return Ok(());
        }
        self.0.commit(id).map_err(guidance)
    }
    /// Returns forced tokens without committing.
    #[must_use]
    pub fn compute_ff_tokens(&mut self) -> Vec<u32> {
        self.0.compute_ff_tokens()
    }
    /// Rewinds speculative tokens.
    /// # Errors
    /// Rejects unsupported rollback distances.
    pub fn rollback(&mut self, n: usize) -> Result<()> {
        self.0.rollback(n).map_err(guidance)
    }
}
