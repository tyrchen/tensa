//! Dual text conditioning (`Qwen2.5-VL-7B` language model + lazy `ByT5-small` glyph encoder),
//! upstream prompt templates, and bounded Blake3 `PromptEmbedLruCache` (`clade:DES-578` §5).

#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod byt5;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod qwen_vl;

use std::collections::VecDeque;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use std::sync::Mutex;

#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use byt5::{
    BYT5_EOS_TOKEN_ID, BYT5_MAX_LEN, ByT5Config, LazyByT5GlyphEncoder, encode_byt5_bytes,
};
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use qwen_vl::{DEFAULT_QWEN_HIDDEN_STATE_SKIP, Qwen25VlConfig, Qwen25VlTextEncoder};

#[cfg(any(target_os = "macos", feature = "cuda"))]
use crate::core::error::MovieRollError;
use crate::{
    core::{chunking::extract_glyph_texts, error::Result},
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
    /// Returns [`crate::MovieRollError`] on tokenization or encoder failure.
    fn encode_prompt(&self, prompt: &str, max_len: usize) -> Result<EncodedPrompt>;

    /// Releases resident encoder weights from VRAM when staged text-encoder release is active
    /// (`vram_plan.stage_text_encoder_release`). Default is a no-op.
    fn evict_weights(&self) {}

    /// Clears any internal prompt-embedding cache owned by this conditioner.
    fn clear_cache(&self) {}
}

/// Production dual text encoder combining [`Qwen25VlTextEncoder`], optional lazy
/// [`LazyByT5GlyphEncoder`], and bounded Blake3 [`PromptEmbedLruCache`].
#[cfg(any(target_os = "macos", feature = "cuda"))]
#[derive(Debug)]
pub struct DualTextEncoder {
    qwen: Qwen25VlTextEncoder,
    byt5: Option<LazyByT5GlyphEncoder>,
    cache: Mutex<PromptEmbedLruCache>,
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
impl DualTextEncoder {
    /// Wraps a `Qwen2.5-VL` encoder and optional lazy `ByT5` glyph encoder with an LRU cache.
    #[must_use]
    pub fn new(
        qwen: Qwen25VlTextEncoder,
        byt5: Option<LazyByT5GlyphEncoder>,
        cache_capacity: usize,
    ) -> Self {
        Self {
            qwen,
            byt5,
            cache: Mutex::new(PromptEmbedLruCache::new(cache_capacity)),
        }
    }

    /// Borrows the underlying `Qwen2.5-VL` encoder.
    #[must_use]
    pub const fn qwen(&self) -> &Qwen25VlTextEncoder {
        &self.qwen
    }

    /// Borrows the optional lazy `ByT5` glyph encoder.
    #[must_use]
    pub const fn byt5(&self) -> Option<&LazyByT5GlyphEncoder> {
        self.byt5.as_ref()
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
impl TextConditioner for DualTextEncoder {
    fn encode_prompt(&self, prompt: &str, max_len: usize) -> Result<EncodedPrompt> {
        let key = PromptEmbedLruCache::cache_key(prompt, max_len, self.byt5.is_some());
        if let Ok(mut guard) = self.cache.lock()
            && let Some(hit) = guard.get(&key)
        {
            return Ok(hit);
        }

        let (llm_states, llm_valid_len) = self.qwen.encode(prompt, max_len)?;
        let (byt5_states, byt5_valid_len, glyph_quotes) = if let Some(ref byt5) = self.byt5 {
            byt5.encode_prompt_glyphs(prompt)?
        } else {
            (Vec::new(), 0, Vec::new())
        };
        let encoded = EncodedPrompt {
            llm_states,
            llm_valid_len,
            llm_hidden_dim: self.qwen.hidden_size(),
            byt5_states,
            byt5_valid_len,
            glyph_quotes,
        };
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| MovieRollError::Invariant("PromptEmbedLruCache poisoned".to_owned()))?;
        guard.insert(key, encoded.clone());
        Ok(encoded)
    }

    fn evict_weights(&self) {
        self.qwen.evict();
        if let Some(ref byt5) = self.byt5 {
            byt5.evict();
        }
    }

    fn clear_cache(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.clear();
        }
    }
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
        let words: Vec<&str> = if trimmed.is_empty() {
            vec![""]
        } else {
            trimmed.split_whitespace().collect()
        };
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

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_gpu_qwen25_vl_and_lazy_byt5_encoders_with_eviction() {
        use std::sync::Arc;

        use half::bf16;
        use safetensors::{Dtype, tensor::TensorView};

        use crate::gpu::{ActiveBackend, MovieRollGpu};

        let Ok(ctx) = ActiveBackend::new() else {
            return;
        };
        let gpu =
            Arc::new(MovieRollGpu::from_shared(Arc::new(ctx)).unwrap_or_else(|_| unreachable!()));
        let dir = tempfile::tempdir().unwrap_or_else(|_| unreachable!());

        // Helper to serialize BF16 tensors to safetensors file.
        let write_st = |path: &std::path::Path, specs: Vec<(&str, Vec<usize>, f32)>| {
            let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(specs.len());
            for (name, shape, seed) in specs {
                let n: usize = shape.iter().product();
                let mut bytes = Vec::with_capacity(n * 2);
                for i in 0..n {
                    let v = seed * (((i % 11) as f32 - 5.0) * 0.04 + 0.02);
                    bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
                owned.push((name.to_owned(), shape, bytes));
            }
            let views: Vec<(&str, TensorView<'_>)> = owned
                .iter()
                .map(|(n, s, b)| {
                    (
                        n.as_str(),
                        TensorView::new(Dtype::BF16, s.clone(), b)
                            .unwrap_or_else(|_| unreachable!()),
                    )
                })
                .collect();
            let blob = safetensors::serialize(views, None).unwrap_or_else(|_| unreachable!());
            std::fs::write(path, blob).unwrap_or_else(|_| unreachable!());
        };

        // 1. Build miniature 2-layer Qwen2.5-VL checkpoint (`hidden=32, inter=64, qh=2, kvh=1`).
        let qwen_dir = dir.path().join("qwen");
        std::fs::create_dir_all(&qwen_dir).unwrap_or_else(|_| unreachable!());
        std::fs::write(
            qwen_dir.join("config.json"),
            r#"{"text_config":{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":64,"rms_norm_eps":1e-6,"rope_theta":1000000.0}}"#,
        )
        .unwrap_or_else(|_| unreachable!());

        std::fs::write(
            qwen_dir.join("tokenizer.json"),
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"You":1,"are":2,"a":3,"helpful":4,"fox":5,"runs":6,"SIGN":7,"cat":8},"unk_token":"<unk>"}}"#,
        )
        .unwrap_or_else(|_| unreachable!());

        let mut q_specs = vec![
            (
                "model.language_model.embed_tokens.weight",
                vec![64, 32],
                1.0,
            ),
            ("model.language_model.norm.weight", vec![32], 1.0),
        ];
        for i in 0..2 {
            let s = (i + 1) as f32 * 0.5;
            q_specs.extend([
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.input_layernorm.weight")
                            .into_boxed_str(),
                    ) as &str,
                    vec![32],
                    1.0,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.q_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![32, 32],
                    s,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.q_proj.bias")
                            .into_boxed_str(),
                    ),
                    vec![32],
                    0.1,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.k_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![16, 32],
                    s,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.k_proj.bias")
                            .into_boxed_str(),
                    ),
                    vec![16],
                    0.1,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.v_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![16, 32],
                    s,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.v_proj.bias")
                            .into_boxed_str(),
                    ),
                    vec![16],
                    0.1,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.self_attn.o_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![32, 32],
                    s,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.post_attention_layernorm.weight")
                            .into_boxed_str(),
                    ),
                    vec![32],
                    1.0,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.mlp.gate_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![64, 32],
                    s,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.mlp.up_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![64, 32],
                    s,
                ),
                (
                    Box::leak(
                        format!("model.language_model.layers.{i}.mlp.down_proj.weight")
                            .into_boxed_str(),
                    ),
                    vec![32, 64],
                    s,
                ),
            ]);
        }
        write_st(&qwen_dir.join("model.safetensors"), q_specs);

        // 2. Build miniature 1-layer ByT5 checkpoint (`d_model=32, d_ff=64, heads=2, d_kv=16`).
        let byt5_dir = dir.path().join("byt5");
        std::fs::create_dir_all(&byt5_dir).unwrap_or_else(|_| unreachable!());
        std::fs::write(
            byt5_dir.join("config.json"),
            r#"{"d_model":32,"d_ff":64,"d_kv":16,"num_heads":2,"num_layers":1,"relative_attention_num_buckets":32,"relative_attention_max_distance":128,"layer_norm_epsilon":1e-6,"vocab_size":384}"#,
        )
        .unwrap_or_else(|_| unreachable!());
        write_st(
            &byt5_dir.join("model.safetensors"),
            vec![
                ("shared.weight", vec![384, 32], 1.0),
                ("encoder.block.0.layer.0.layer_norm.weight", vec![32], 1.0),
                (
                    "encoder.block.0.layer.0.SelfAttention.q.weight",
                    vec![32, 32],
                    0.5,
                ),
                (
                    "encoder.block.0.layer.0.SelfAttention.k.weight",
                    vec![32, 32],
                    0.5,
                ),
                (
                    "encoder.block.0.layer.0.SelfAttention.v.weight",
                    vec![32, 32],
                    0.5,
                ),
                (
                    "encoder.block.0.layer.0.SelfAttention.o.weight",
                    vec![32, 32],
                    0.5,
                ),
                (
                    "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
                    vec![32, 2],
                    0.2,
                ),
                ("encoder.block.0.layer.1.layer_norm.weight", vec![32], 1.0),
                (
                    "encoder.block.0.layer.1.DenseReluDense.wi_0.weight",
                    vec![64, 32],
                    0.5,
                ),
                (
                    "encoder.block.0.layer.1.DenseReluDense.wi_1.weight",
                    vec![64, 32],
                    0.5,
                ),
                (
                    "encoder.block.0.layer.1.DenseReluDense.wo.weight",
                    vec![32, 64],
                    0.5,
                ),
                ("encoder.final_layer_norm.weight", vec![32], 1.0),
            ],
        );

        let qwen = Qwen25VlTextEncoder::open(Arc::clone(&gpu), &qwen_dir, 0, true)
            .unwrap_or_else(|_| unreachable!());
        let byt5 = LazyByT5GlyphEncoder::new(Arc::clone(&gpu), &byt5_dir, BYT5_MAX_LEN)
            .unwrap_or_else(|_| unreachable!());
        let dual = DualTextEncoder::new(qwen, Some(byt5), 4);

        // Prompt without quotes MUST NOT load ByT5!
        let enc1 = dual
            .encode_prompt("a fox runs", 64)
            .unwrap_or_else(|_| unreachable!());
        assert!(enc1.llm_valid_len >= 1);
        assert_eq!(enc1.llm_states.len(), enc1.llm_valid_len * 32);
        assert!(enc1.llm_states.iter().all(|v| v.is_finite()));
        assert_eq!(enc1.byt5_valid_len, 0);
        assert!(!dual.byt5().is_some_and(LazyByT5GlyphEncoder::is_loaded));

        // Prompt with quotes lazily loads ByT5 and emits finite glyph states.
        let enc2 = dual
            .encode_prompt("a fox runs \"SIGN\"", 64)
            .unwrap_or_else(|_| unreachable!());
        assert!(dual.byt5().is_some_and(LazyByT5GlyphEncoder::is_loaded));
        assert_eq!(enc2.glyph_quotes, vec!["SIGN"]);
        assert_eq!(enc2.byt5_valid_len, 5); // "SIGN" + EOS
        assert!(enc2.byt5_states.iter().all(|v| v.is_finite()));

        // Eviction releases GPU weights; cached prompt still hits without reload, new prompt
        // reloads.
        dual.evict_weights();
        assert!(!dual.qwen().is_loaded());
        assert!(!dual.byt5().is_some_and(LazyByT5GlyphEncoder::is_loaded));
        let hit = dual
            .encode_prompt("a fox runs", 64)
            .unwrap_or_else(|_| unreachable!());
        assert_eq!(hit.llm_states, enc1.llm_states);
        assert!(!dual.qwen().is_loaded());

        let miss = dual
            .encode_prompt("cat runs", 64)
            .unwrap_or_else(|_| unreachable!());
        assert!(dual.qwen().is_loaded());
        assert!(miss.llm_states.iter().all(|v| v.is_finite()));
    }
}
