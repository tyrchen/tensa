//! Dual text conditioning (`Qwen2.5-VL-7B` language model + lazy `ByT5-small` glyph encoder),
//! upstream prompt templates, and bounded Blake3 `PromptEmbedLruCache` (`clade:DES-578` §5).

use std::collections::VecDeque;

use crate::{
    core::{
        chunking::extract_glyph_texts,
        error::{MovieRollError, Result},
    },
    dit::TextCondition,
};

/// Upstream `PROMPT_TEMPLATE_ENCODE_VIDEO_JSON` system instruction for `Qwen2.5-VL-7B`.
pub const VIDEO_SYSTEM_PROMPT: &str =
    "You are a helpful assistant. Describe the video by detailing the following aspects: 1. The \
     main content and theme of the video. 2. The color, shape, size, texture, quantity, text, and \
     spatial relationships of the objects. 3. Actions, events, behaviors temporal relationships, \
     physical movement changes of the objects. 4. background environment, light, style and \
     atmosphere. 5. camera angles, movements, and transitions used in the video.";

/// Upstream `PROMPT_TEMPLATE_ENCODE_IMAGE_JSON` system instruction for `Qwen2.5-VL-7B`.
pub const IMAGE_SYSTEM_PROMPT: &str = "You are a helpful assistant. Describe the image by \
                                       detailing the following aspects: 1. The main content and \
                                       theme of the image. 2. The color, shape, size, texture, \
                                       quantity, text, and spatial relationships of the objects. \
                                       3. The background environment, light, style and atmosphere.";

/// Default capacity of [`PromptEmbedLruCache`] (evicts oldest entries to bound host RAM).
pub const DEFAULT_PROMPT_CACHE_CAPACITY: usize = 32;

/// Renders the Qwen2.5-VL chat template for video prompt encoding, returning
/// `(full_rendered_prompt, prefix_before_user_prompt)` so callers can compute exact `crop_start`.
#[must_use]
pub fn render_video_prompt_template(user_prompt: &str) -> (String, String) {
    let prefix = format!("<|im_start|>system\n{VIDEO_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n");
    let full = format!("{prefix}{user_prompt}<|im_end|>\n<|im_start|>assistant\n");
    (full, prefix)
}

/// CPU-resident encoded dual text condition ready for [`crate::dit::MovieRollDit::denoise_window`].
#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    /// Primary LLM hidden states (`[llm_valid_len, text_states_dim]`).
    pub llm_states: Vec<f32>,
    /// Number of valid LLM tokens after prefix cropping (`>= 1`).
    pub llm_valid_len: usize,
    /// Hidden size of the LLM states (`3584` in released checkpoints).
    pub llm_hidden_dim: usize,
    /// Optional ByT5 glyph hidden states (`[byt5_valid_len, byt5_hidden_dim]`), empty when no
    /// quotes.
    pub byt5_states: Vec<f32>,
    /// Number of valid ByT5 glyph tokens (`0` when no quotes).
    pub byt5_valid_len: usize,
    /// Extracted quoted glyph substrings (empty when ByT5 was skipped).
    pub glyph_quotes: Vec<String>,
}

impl EncodedPrompt {
    /// Borrows a [`TextCondition`] view for DiT forward calls.
    #[must_use]
    pub fn as_text_condition(&self) -> TextCondition<'_> {
        TextCondition {
            llm_states: &self.llm_states,
            llm_valid_len: self.llm_valid_len,
            byt5_states: (!self.byt5_states.is_empty()).then_some(self.byt5_states.as_slice()),
            byt5_valid_len: self.byt5_valid_len,
        }
    }
}

/// Bounded LRU cache of encoded prompts keyed by Blake3 digest of `(prompt, text_len,
/// byt5_enabled)`.
#[derive(Debug, Clone)]
pub struct PromptEmbedLruCache {
    capacity: usize,
    entries: VecDeque<([u8; 32], EncodedPrompt)>,
}

impl PromptEmbedLruCache {
    /// Creates an LRU cache holding at most `capacity` entries (`0` disables caching).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::with_capacity(capacity.min(64)),
        }
    }

    /// Computes a collision-resistant Blake3 cache key.
    #[must_use]
    pub fn cache_key(prompt: &str, text_len: usize, byt5_enabled: bool) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(VIDEO_SYSTEM_PROMPT.as_bytes());
        hasher.update(&(text_len as u64).to_le_bytes());
        hasher.update(&[u8::from(byt5_enabled)]);
        hasher.update(prompt.as_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Looks up `key`, promoting it to most-recently-used on hit.
    pub fn get(&mut self, key: &[u8; 32]) -> Option<EncodedPrompt> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(pos)?;
        let value = entry.1.clone();
        self.entries.push_back(entry);
        Some(value)
    }

    /// Inserts or refreshes `key`, evicting the least-recently-used entry when full.
    pub fn insert(&mut self, key: [u8; 32], value: EncodedPrompt) {
        if self.capacity == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == &key) {
            let _ = self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            let _ = self.entries.pop_front();
        }
        self.entries.push_back((key, value));
    }

    /// Current number of cached prompts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all cached embeddings.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Pluggable text conditioning interface implemented by both the production `Qwen2.5-VL + lazy
/// ByT5` encoder and deterministic test encoders.
pub trait TextConditioner: std::fmt::Debug + Send + Sync {
    /// Encodes a single event prompt into [`EncodedPrompt`].
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on tokenization or encoder failure.
    fn encode_prompt(&self, prompt: &str, max_len: usize) -> Result<EncodedPrompt>;
}

/// Deterministic lightweight text encoder for synthetic E2E tests and offline pipeline
/// verification.
///
/// Produces repeatable Blake3-seeded hidden states of shape `[tokens, text_states_dim]` and
/// honors MovieRoll's lazy ByT5 rule (only emits `byt5_states` when quoted glyphs exist).
#[derive(Debug, Clone)]
pub struct DeterministicTextConditioner {
    /// Target LLM embedding dimension (`3584` or synthetic small dim).
    pub llm_hidden_dim: usize,
    /// Optional ByT5 embedding dimension (`1472` or synthetic small dim).
    pub byt5_hidden_dim: Option<usize>,
}

impl DeterministicTextConditioner {
    /// Creates a deterministic conditioner targeting `llm_hidden_dim`.
    #[must_use]
    pub const fn new(llm_hidden_dim: usize, byt5_hidden_dim: Option<usize>) -> Self {
        Self {
            llm_hidden_dim,
            byt5_hidden_dim,
        }
    }
}

impl TextConditioner for DeterministicTextConditioner {
    fn encode_prompt(&self, prompt: &str, max_len: usize) -> Result<EncodedPrompt> {
        let trimmed = prompt.trim();
        if trimmed.is_empty() {
            return Err(MovieRollError::InvalidConfig(
                "cannot encode empty prompt".to_owned(),
            ));
        }
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        let llm_valid_len = words.len().clamp(1, max_len.max(1));
        let mut llm_states = Vec::with_capacity(llm_valid_len * self.llm_hidden_dim);
        for (tok_idx, word) in words.iter().take(llm_valid_len).enumerate() {
            let digest = blake3::hash(format!("{tok_idx}:{word}").as_bytes());
            let bytes = digest.as_bytes();
            for d in 0..self.llm_hidden_dim {
                let b = bytes.get(d % 32).copied().unwrap_or(0);
                llm_states.push((f32::from(b) - 127.5) / 128.0);
            }
        }

        let glyph_quotes = extract_glyph_texts(trimmed);
        let (byt5_states, byt5_valid_len) =
            if let (Some(b_dim), false) = (self.byt5_hidden_dim, glyph_quotes.is_empty()) {
                let joined = glyph_quotes.join(" ");
                let b_len = joined.len().clamp(1, 32);
                let mut states = Vec::with_capacity(b_len * b_dim);
                for (i, &byte) in joined.as_bytes().iter().take(b_len).enumerate() {
                    let digest = blake3::hash(&[i as u8, byte]);
                    let bytes = digest.as_bytes();
                    for d in 0..b_dim {
                        let b = bytes.get(d % 32).copied().unwrap_or(0);
                        states.push((f32::from(b) - 127.5) / 128.0);
                    }
                }
                (states, b_len)
            } else {
                (Vec::new(), 0)
            };

        Ok(EncodedPrompt {
            llm_states,
            llm_valid_len,
            llm_hidden_dim: self.llm_hidden_dim,
            byt5_states,
            byt5_valid_len,
            glyph_quotes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prompt_template_and_lru_cache_eviction() {
        let (full, prefix) = render_video_prompt_template("A red fox runs.");
        assert!(full.starts_with(&prefix));
        assert!(full.contains("A red fox runs."));

        let cond = DeterministicTextConditioner::new(32, Some(16));
        let mut cache = PromptEmbedLruCache::new(2);

        let k1 = PromptEmbedLruCache::cache_key("prompt one", 1000, true);
        let k2 = PromptEmbedLruCache::cache_key("prompt two \"SIGN\"", 1000, true);
        let k3 = PromptEmbedLruCache::cache_key("prompt three", 1000, true);

        let e1 = cond
            .encode_prompt("prompt one", 1000)
            .unwrap_or_else(|_| unreachable!());
        let e2 = cond
            .encode_prompt("prompt two \"SIGN\"", 1000)
            .unwrap_or_else(|_| unreachable!());
        let e3 = cond
            .encode_prompt("prompt three", 1000)
            .unwrap_or_else(|_| unreachable!());
        assert!(e1.glyph_quotes.is_empty());
        assert_eq!(e1.byt5_valid_len, 0);
        assert_eq!(e2.glyph_quotes, vec!["SIGN"]);
        assert!(e2.byt5_valid_len > 0);

        cache.insert(k1, e1);
        cache.insert(k2, e2);
        assert!(cache.get(&k1).is_some()); // promotes k1, k2 becomes LRU
        cache.insert(k3, e3);
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k1).is_some());
    }
}
