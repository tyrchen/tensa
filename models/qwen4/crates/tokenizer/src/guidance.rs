//! In-process zero-overhead `llguidance` structured output grammar engine.
//!
//! Compiles `TokTrie` from `tokenizer.json` ONCE at server startup via `toktrie_hf_tokenizers`,
//! then spawns lightweight per-request [`GuidanceMatcher`] instances emitting compact `u32`
//! token bitmasks (~31 KB for Qwen4's 248K vocab) directly for Metal GPU logit masking.

use std::{fmt, path::Path, sync::Arc};

use llguidance::{
    Matcher, ParserFactory,
    api::{GrammarWithLexer, TopLevelGrammar},
    toktrie::TokEnv,
};
use qwen4_rs_core::ResponseConstraint;
use toktrie_hf_tokenizers::ByteTokenizer;

use crate::error::{Result, TokenizerError};

/// Shared compiled `llguidance` factory initialized once at server startup.
#[derive(Clone)]
pub struct GuidanceFactory {
    factory: Arc<ParserFactory>,
    vocab_size: usize,
}

impl fmt::Debug for GuidanceFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuidanceFactory")
            .field("vocab_size", &self.vocab_size)
            .finish_non_exhaustive()
    }
}

impl GuidanceFactory {
    /// Builds a [`GuidanceFactory`] from a HuggingFace `tokenizer.json` file.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Guidance`] if `toktrie` or `ParserFactory` initialization fails.
    pub fn from_tokenizer_file(tokenizer_path: &Path, eos_token_id: Option<u32>) -> Result<Self> {
        let mut bt = ByteTokenizer::from_file(tokenizer_path)
            .map_err(|e| TokenizerError::Guidance(format!("ByteTokenizer load failed: {e}")))?;
        if let Some(eos) = eos_token_id {
            bt.set_eos_token(eos);
        }
        let tok_env: TokEnv = bt
            .into_tok_env(None)
            .map_err(|e| TokenizerError::Guidance(format!("TokEnv build failed: {e}")))?;
        let vocab_size = tok_env.tok_trie().vocab_size();
        let factory = ParserFactory::new_simple(&tok_env)
            .map_err(|e| TokenizerError::Guidance(format!("ParserFactory init failed: {e}")))?;
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size,
        })
    }

    /// Compiles a per-request [`GuidanceMatcher`] for the given [`ResponseConstraint`].
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Guidance`] if the JSON Schema, Regex, or Lark grammar is invalid.
    pub fn create_matcher(&self, constraint: &ResponseConstraint) -> Result<GuidanceMatcher> {
        let grammar = match constraint {
            ResponseConstraint::JsonObject => {
                TopLevelGrammar::from_json_schema(serde_json::json!({ "type": "object" }))
            }
            ResponseConstraint::JsonSchema { schema, .. } => {
                TopLevelGrammar::from_json_schema(schema.clone())
            }
            ResponseConstraint::Regex { pattern } => TopLevelGrammar {
                grammars: vec![GrammarWithLexer::from_regex(pattern)],
                max_tokens: None,
            },
            ResponseConstraint::Lark { grammar } => TopLevelGrammar::from_lark(grammar.clone()),
            other => {
                return Err(TokenizerError::Guidance(format!(
                    "unsupported response constraint: {other:?}"
                )));
            }
        };

        let parser = self
            .factory
            .create_parser(grammar)
            .map_err(|e| TokenizerError::Guidance(format!("grammar compile error: {e}")))?;
        Ok(GuidanceMatcher {
            matcher: Matcher::new(Ok(parser)),
            vocab_size: self.vocab_size,
        })
    }
}

/// Per-request constrained decoding state machine emitting compact `u32` bitmasks.
pub struct GuidanceMatcher {
    matcher: Matcher,
    vocab_size: usize,
}

impl fmt::Debug for GuidanceMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuidanceMatcher")
            .field("vocab_size", &self.vocab_size)
            .field("is_stopped", &self.matcher.is_stopped())
            .finish_non_exhaustive()
    }
}

impl GuidanceMatcher {
    /// Returns `true` when the grammar has reached an accepting stop state or unrecoverable error.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }

    /// Computes the next allowed-token bitmask as compact `u32` words (`len == ceil(vocab / 32)`),
    /// where bit `id & 31` of word `id >> 5` is `1` iff token `id` is permitted by the grammar.
    ///
    /// Returns `Ok(None)` when the grammar has already stopped.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Guidance`] if grammar mask computation fails.
    pub fn compute_mask_words(&mut self) -> Result<Option<Vec<u32>>> {
        if self.matcher.is_stopped() {
            return Ok(None);
        }
        let vob = self
            .matcher
            .compute_mask()
            .map_err(|e| TokenizerError::Guidance(format!("compute_mask failed: {e}")))?;
        Ok(Some(vob.as_slice().to_vec()))
    }

    /// Advances the grammar state after sampling `token_id`.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Guidance`] if `token_id` violates the active grammar.
    pub fn commit_token(&mut self, token_id: u32) -> Result<()> {
        if self.matcher.is_stopped() {
            return Ok(());
        }
        self.matcher.consume_token(token_id).map_err(|e| {
            TokenizerError::Guidance(format!("consume_token({token_id}) failed: {e}"))
        })?;
        Ok(())
    }

    /// Returns zero-cost forced fast-forward token IDs when the active grammar deterministically
    /// prescribes the next token(s) (e.g. JSON keys, quotes, colons, delimiters; `clade:DES-478`
    /// V5-P1).
    #[must_use]
    pub fn compute_ff_tokens(&mut self) -> Vec<u32> {
        if self.matcher.is_stopped() {
            return Vec::new();
        }
        self.matcher.compute_ff_tokens()
    }

    /// Rolls back the last `num_tokens` speculatively committed tokens (`clade:REV-57` P4:
    /// enables grammar-aware Lightning MTP verification).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::Guidance`] if the underlying parser cannot roll back `num_tokens`.
    pub fn rollback(&mut self, num_tokens: usize) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        self.matcher
            .rollback(num_tokens)
            .map_err(|e| TokenizerError::Guidance(format!("rollback({num_tokens}) failed: {e}")))?;
        Ok(())
    }
}
