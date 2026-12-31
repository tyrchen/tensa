//! Hugging Face BPE tokenizer wrapper and GroovaMusic prompt assembly (`clade:DES-597` §4).

use std::path::Path;

use tokenizers::Tokenizer;

use crate::core::{
    config::GroovaSpecialTokens,
    error::{GroovaError, Result},
};

/// Upper exclusive bound of ordinary Qwen2.5 BPE tokens permitted during ABC score sampling.
pub const QWEN25_BASE_VOCAB_LIMIT: u32 = 151_643;

/// GroovaMusic tokenizer pairing a Hugging Face `tokenizer.json` with validated special token IDs.
pub struct GroovaTokenizer {
    inner: Tokenizer,
    special: GroovaSpecialTokens,
}

impl std::fmt::Debug for GroovaTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroovaTokenizer")
            .field("special", &self.special)
            .finish_non_exhaustive()
    }
}

impl GroovaTokenizer {
    /// Loads `tokenizer.json` and attaches `special` token IDs.
    ///
    /// # Errors
    /// Returns [`GroovaError::Tokenizer`] if the file cannot be loaded or parsed.
    pub fn from_file(path: impl AsRef<Path>, special: GroovaSpecialTokens) -> Result<Self> {
        let inner = Tokenizer::from_file(path.as_ref()).map_err(|err| {
            GroovaError::Tokenizer(format!(
                "failed to load tokenizer '{}': {err}",
                path.as_ref().display()
            ))
        })?;
        Ok(Self { inner, special })
    }

    /// Wraps an already-constructed [`Tokenizer`] (useful for unit tests).
    #[must_use]
    pub const fn from_tokenizer(inner: Tokenizer, special: GroovaSpecialTokens) -> Self {
        Self { inner, special }
    }

    /// Special boundary token IDs.
    #[must_use]
    pub const fn special_tokens(&self) -> GroovaSpecialTokens {
        self.special
    }

    /// Encodes `style_prompt` wrapped in `[style_start_token, ..., style_end_token]`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Tokenizer`] on encoding failure.
    pub fn encode_style_prompt(&self, style_prompt: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        ids.push(self.special.style_start_token);
        if !style_prompt.is_empty() {
            let enc = self
                .inner
                .encode(style_prompt, false)
                .map_err(|err| GroovaError::Tokenizer(format!("style encode failed: {err}")))?;
            ids.extend_from_slice(enc.get_ids());
        }
        ids.push(self.special.style_end_token);
        Ok(ids)
    }

    /// Encodes `lyrics` wrapped in `[lyrics_start_token, ..., lyrics_end_token]` without
    /// duplicating existing boundary markers.
    ///
    /// # Errors
    /// Returns [`GroovaError::Tokenizer`] on encoding failure.
    pub fn encode_lyrics(&self, lyrics: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(lyrics, false)
            .map_err(|err| GroovaError::Tokenizer(format!("lyrics encode failed: {err}")))?;
        let raw = enc.get_ids();
        let mut ids = Vec::with_capacity(raw.len() + 2);
        if raw.first().copied() != Some(self.special.lyrics_start_token) {
            ids.push(self.special.lyrics_start_token);
        }
        ids.extend_from_slice(raw);
        if ids.last().copied() != Some(self.special.lyrics_end_token) {
            ids.push(self.special.lyrics_end_token);
        }
        Ok(ids)
    }

    /// Builds the full token prefix for ABC score CoT generation:
    /// `[style_tokens..., lyrics_tokens..., abc_start_token]`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] if `abc_start_token` is not configured.
    pub fn build_abc_prefix(&self, style_ids: &[u32], lyrics_ids: &[u32]) -> Result<Vec<u32>> {
        let abc_start = self.special.abc_start_token.ok_or_else(|| {
            GroovaError::Config("checkpoint missing abc_start_token for --cot".to_owned())
        })?;
        let mut out = Vec::with_capacity(style_ids.len() + lyrics_ids.len() + 1);
        out.extend_from_slice(style_ids);
        out.extend_from_slice(lyrics_ids);
        out.push(abc_start);
        Ok(out)
    }

    /// Builds the full combined prefix for audio synthesis:
    /// `[style_tokens..., lyrics_tokens..., (abc_start, abc_tokens..., abc_end)?, audio_start]`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Config`] if `abc_tokens` is `Some` but ABC boundary tokens are
    /// missing.
    pub fn build_audio_prefix(
        &self,
        style_ids: &[u32],
        lyrics_ids: &[u32],
        abc_tokens: Option<&[u32]>,
    ) -> Result<Vec<u32>> {
        let extra = abc_tokens.map_or(1, |t| t.len() + 3);
        let mut out = Vec::with_capacity(style_ids.len() + lyrics_ids.len() + extra);
        out.extend_from_slice(style_ids);
        out.extend_from_slice(lyrics_ids);
        if let Some(abc) = abc_tokens {
            let start = self.special.abc_start_token.ok_or_else(|| {
                GroovaError::Config("checkpoint missing abc_start_token".to_owned())
            })?;
            let end = self.special.abc_end_token.ok_or_else(|| {
                GroovaError::Config("checkpoint missing abc_end_token".to_owned())
            })?;
            out.push(start);
            out.extend_from_slice(abc);
            out.push(end);
        }
        out.push(self.special.audio_start_token);
        Ok(out)
    }

    /// Decodes token IDs back into UTF-8 text (e.g. for inspecting generated ABC scores).
    ///
    /// # Errors
    /// Returns [`GroovaError::Tokenizer`] on decode failure.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, true)
            .map_err(|err| GroovaError::Tokenizer(format!("decode failed: {err}")))
    }
}
