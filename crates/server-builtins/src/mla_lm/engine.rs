//! Backend-generic monomorphized absorbed-MLA + DeepSeekMoE decoding engine for
//! `tensa-mla-lm` (`clade:RFC-176`, `clade:DES-604`).
//!
//! All hot-path decoding (`MlaLmModel::<B>::forward_logits`, `UnifiedStateCache::<B>`,
//! `sample_next_token`, `OwnedIncrementalDecoder`, `StopSequenceTracker`) runs statically
//! monomorphized with zero extra locks or dynamic dispatch per token.
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use tensa_mla_lm::{MlaLmBackend, MlaLmConfig, MlaLmModel};
use tensa_model_kit::{SamplerConfig, SamplingRng, UnifiedStateCache, sample_next_token};
use tokenizers::Tokenizer;

use crate::chat_runtime::{
    ChatApiError, ChatFinishReason, OwnedIncrementalDecoder, StopSequenceTracker,
};

/// Default prefill scratch token capacity allocated at model load time.
const INITIAL_SCRATCH_TOKENS: usize = 256;

/// Chat message role accepted by [`MlaLmEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlaLmRole {
    /// System / developer instruction message.
    System,
    /// End-user turn.
    User,
    /// Assistant turn.
    Assistant,
    /// Tool response message.
    Tool,
}

/// Single conversation message formatted by [`MlaLmPromptEncoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlaLmMessage {
    /// Conversation role.
    pub role: MlaLmRole,
    /// Visible message content.
    pub content: String,
}

impl MlaLmMessage {
    /// Constructs a plain-text chat message.
    #[must_use]
    pub fn text(role: MlaLmRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

/// Per-request decoding options for [`MlaLmEngine`].
#[derive(Debug, Clone)]
pub struct MlaLmGenerationOptions {
    /// Maximum number of generated completion tokens (`>= 1`).
    pub max_tokens: usize,
    /// Sampling parameters passed directly to [`sample_next_token`].
    pub sampler: SamplerConfig,
    /// Optional UTF-8 stop sequences terminating generation early.
    pub stop_sequences: Vec<String>,
    /// Whether to prime `<think>` reasoning format when supported by the checkpoint.
    pub enable_thinking: bool,
}

impl Default for MlaLmGenerationOptions {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            sampler: SamplerConfig::default(),
            stop_sequences: Vec::new(),
            enable_thinking: false,
        }
    }
}

/// Incremental UTF-8 text delta emitted during streaming decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlaLmDelta {
    /// Visible assistant text fragment.
    Text(String),
}

/// Completed generation outcome returned by [`MlaLmEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlaLmGenerationResult {
    /// Complete visible generated text.
    pub text: String,
    /// Terminal stop reason.
    pub finish_reason: ChatFinishReason,
    /// Exact stop sequence matched when `finish_reason == ChatFinishReason::StopSequence`.
    pub matched_stop: Option<String>,
    /// Total prompt tokens (including any reused prefix tokens).
    pub prompt_tokens: usize,
    /// Prompt tokens served directly from $O(1)$ MLA latent KV prefix reuse.
    pub cached_prompt_tokens: usize,
    /// Number of completion tokens sampled.
    pub completion_tokens: usize,
    /// Time to first generated token in milliseconds.
    pub ttft_ms: u64,
    /// Total elapsed wall time in milliseconds.
    pub elapsed_ms: u64,
}

/// Detected chat template dialect for DeepSeek-V2 / DeepSeek-V3 / Moonlight checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptDialect {
    /// DeepSeek-V2 / DeepSeek-V3 / R1 (`<｜User｜>` / `<｜Assistant｜>`).
    DeepSeek,
    /// Moonlight / ChatML (`<|im_start|>` / `<|im_end|>`).
    ChatMl,
    /// Generic role-prefixed fallback (used by minimal/synthetic tokenizers).
    Plain,
}

/// Immutable, lock-free tokenizer and prompt encoder shared across `/v1/messages/count_tokens`
/// and generation workers.
#[derive(Clone)]
pub struct MlaLmPromptEncoder {
    tokenizer: Arc<Tokenizer>,
    dialect: PromptDialect,
    bos_token: Option<String>,
    stop_tokens: Vec<u32>,
}

impl fmt::Debug for MlaLmPromptEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlaLmPromptEncoder")
            .field("dialect", &self.dialect)
            .field("stop_tokens", &self.stop_tokens)
            .finish_non_exhaustive()
    }
}

impl MlaLmPromptEncoder {
    /// Loads `tokenizer.json` from `model_dir` and collects EOS stop token IDs from both `cfg`
    /// and well-known DeepSeek / Moonlight special tokens.
    ///
    /// # Errors
    ///
    /// Returns an error string if `tokenizer.json` cannot be read or parsed.
    pub fn from_dir(model_dir: &Path, cfg: &MlaLmConfig) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;
        Ok(Self::from_tokenizer(Arc::new(tokenizer), cfg))
    }

    /// Wraps an already-loaded [`Tokenizer`] with DeepSeek/Moonlight dialect detection.
    #[must_use]
    pub fn from_tokenizer(tokenizer: Arc<Tokenizer>, cfg: &MlaLmConfig) -> Self {
        let dialect = if tokenizer.token_to_id("<｜User｜>").is_some()
            && tokenizer.token_to_id("<｜Assistant｜>").is_some()
        {
            PromptDialect::DeepSeek
        } else if tokenizer.token_to_id("<|im_start|>").is_some()
            && tokenizer.token_to_id("<|im_end|>").is_some()
        {
            PromptDialect::ChatMl
        } else {
            PromptDialect::Plain
        };

        let bos_token = [
            "<｜begin▁of▁sentence｜>",
            "<|begin_of_sentence|>",
            "<|bos|>",
            "<s>",
        ]
        .into_iter()
        .find(|t| tokenizer.token_to_id(t).is_some())
        .map(str::to_owned);

        let mut stop_tokens = cfg.eos_token_ids.clone();
        for tok in [
            "<｜end▁of▁sentence｜>",
            "<|end_of_sentence|>",
            "<|im_end|>",
            "<|EOT|>",
            "<|eos|>",
            "</s>",
        ] {
            if let Some(id) = tokenizer.token_to_id(tok)
                && !stop_tokens.contains(&id)
            {
                stop_tokens.push(id);
            }
        }

        Self {
            tokenizer,
            dialect,
            bos_token,
            stop_tokens,
        }
    }

    /// Underlying Hugging Face [`Tokenizer`].
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// Collected EOS / stop token IDs.
    #[must_use]
    pub fn stop_tokens(&self) -> &[u32] {
        &self.stop_tokens
    }

    /// Formats a chat conversation into a single model prompt string.
    #[must_use]
    pub fn format_chat(&self, messages: &[MlaLmMessage], enable_thinking: bool) -> String {
        let mut prompt = String::new();
        match self.dialect {
            PromptDialect::DeepSeek => {
                if let Some(ref bos) = self.bos_token {
                    prompt.push_str(bos);
                }
                for msg in messages {
                    match msg.role {
                        MlaLmRole::System => {
                            prompt.push_str(&msg.content);
                            if !msg.content.ends_with('\n') {
                                prompt.push('\n');
                            }
                        }
                        MlaLmRole::User => {
                            prompt.push_str("<｜User｜>");
                            prompt.push_str(&msg.content);
                        }
                        MlaLmRole::Assistant => {
                            prompt.push_str("<｜Assistant｜>");
                            prompt.push_str(&msg.content);
                            prompt.push_str("<｜end▁of▁sentence｜>");
                        }
                        MlaLmRole::Tool => {
                            prompt.push_str("<｜User｜>[tool]\n");
                            prompt.push_str(&msg.content);
                        }
                    }
                }
                prompt.push_str("<｜Assistant｜>");
                if enable_thinking {
                    prompt.push_str("<think>\n");
                }
            }
            PromptDialect::ChatMl => {
                for msg in messages {
                    let role = match msg.role {
                        MlaLmRole::System => "system",
                        MlaLmRole::User => "user",
                        MlaLmRole::Assistant => "assistant",
                        MlaLmRole::Tool => "tool",
                    };
                    prompt.push_str("<|im_start|>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|im_end|>\n");
                }
                prompt.push_str("<|im_start|>assistant\n");
                if enable_thinking {
                    prompt.push_str("<think>\n");
                }
            }
            PromptDialect::Plain => {
                for msg in messages {
                    let role = match msg.role {
                        MlaLmRole::System => "System",
                        MlaLmRole::User => "User",
                        MlaLmRole::Assistant => "Assistant",
                        MlaLmRole::Tool => "Tool",
                    };
                    prompt.push_str(role);
                    prompt.push_str(": ");
                    prompt.push_str(&msg.content);
                    prompt.push('\n');
                }
                prompt.push_str("Assistant:");
            }
        }
        prompt
    }

    /// Encodes a prompt string into token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError::bad_request`] on tokenization failure or empty output.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ChatApiError> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| ChatApiError::bad_request(format!("tokenization failed: {e}")))?;
        let ids = encoding.get_ids().to_vec();
        if ids.is_empty() {
            return Err(ChatApiError::bad_request(
                "tokenized prompt must not be empty",
            ));
        }
        Ok(ids)
    }

    /// Encodes a chat conversation and returns its token IDs.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::encode`] errors.
    pub fn encode_chat(
        &self,
        messages: &[MlaLmMessage],
        enable_thinking: bool,
    ) -> Result<Vec<u32>, ChatApiError> {
        let formatted = self.format_chat(messages, enable_thinking);
        self.encode(&formatted)
    }
}

/// Statically monomorphized absorbed-MLA + DeepSeekMoE inference engine over backend `B`.
pub struct MlaLmEngine<B: MlaLmBackend> {
    model: MlaLmModel<B>,
    cache: UnifiedStateCache<B>,
    encoder: MlaLmPromptEncoder,
    last_tokens: Vec<u32>,
    max_context: usize,
    memory_bytes: u64,
}

impl<B: MlaLmBackend> fmt::Debug for MlaLmEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlaLmEngine")
            .field("model", &self.model)
            .field("max_context", &self.max_context)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: MlaLmBackend> MlaLmEngine<B> {
    /// Loads a DeepSeek-V2 / DeepSeek-V3 / Moonlight checkpoint from `model_dir` onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or cache allocation
    /// failure.
    pub fn load(dev: Arc<B>, model_dir: &Path, max_context: usize) -> Result<Self, String> {
        let model = MlaLmModel::load_auto(Arc::clone(&dev), model_dir, INITIAL_SCRATCH_TOKENS)
            .map_err(|e| format!("failed to load mla-lm weights: {e}"))?;
        let encoder = MlaLmPromptEncoder::from_dir(model_dir, model.config())?;
        Self::from_model(model, encoder, max_context)
    }

    /// Wraps an already-loaded [`MlaLmModel<B>`] and [`MlaLmPromptEncoder`] into a serving engine.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the MLA latent KV cache cannot be allocated.
    pub fn from_model(
        model: MlaLmModel<B>,
        encoder: MlaLmPromptEncoder,
        max_context: usize,
    ) -> Result<Self, String> {
        let effective_ctx = max_context
            .min(model.config().max_position_embeddings)
            .max(1);
        let cache_cfg = model.config().to_state_cache_config(effective_ctx);
        let cache = UnifiedStateCache::new(model.dev().as_ref(), cache_cfg)
            .map_err(|e| format!("failed to allocate MLA latent KV cache: {e}"))?;
        let weight_bytes = u64::try_from(model.weights().memory_bytes()).unwrap_or(u64::MAX);
        let kv_per_tok = (model.config().num_hidden_layers as u64)
            .saturating_mul((model.config().kv_lora_rank + model.config().qk_rope_head_dim) as u64)
            .saturating_mul(2);
        let kv_bytes = kv_per_tok.saturating_mul(effective_ctx as u64);
        let memory_bytes = weight_bytes.saturating_add(kv_bytes);
        Ok(Self {
            model,
            cache,
            encoder,
            last_tokens: Vec::new(),
            max_context: effective_ctx,
            memory_bytes,
        })
    }

    /// Total estimated device bytes held by weights and compressed MLA KV cache.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Effective context window capacity in tokens.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Shared prompt encoder for lock-free tokenization and token counting.
    #[must_use]
    pub fn prompt_encoder(&self) -> MlaLmPromptEncoder {
        self.encoder.clone()
    }

    /// Underlying validated [`MlaLmConfig`].
    #[must_use]
    pub const fn config(&self) -> &MlaLmConfig {
        self.model.config()
    }

    /// Executes absorbed-MLA prefill (with $O(1)$ prefix reuse when possible) followed by
    /// autoregressive decode, invoking `on_delta` for every completed UTF-8 text fragment.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError`] on validation, context overflow, sampling, or GPU execution error.
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        opts: &MlaLmGenerationOptions,
        cancel: &AtomicBool,
        mut on_delta: impl FnMut(MlaLmDelta),
    ) -> Result<MlaLmGenerationResult, ChatApiError> {
        if prompt_tokens.is_empty() {
            return Err(ChatApiError::bad_request("prompt must not be empty"));
        }
        if opts.max_tokens == 0 {
            return Err(ChatApiError::bad_request("max_tokens must be >= 1"));
        }
        opts.sampler
            .validate()
            .map_err(|e| ChatApiError::bad_request(format!("invalid sampling params: {e}")))?;
        if prompt_tokens.len() > self.max_context {
            return Err(ChatApiError::bad_request(format!(
                "prompt exceeds context window ({} > {})",
                prompt_tokens.len(),
                self.max_context
            )));
        }

        let started = Instant::now();
        let common_prefix = self
            .last_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        // Always evaluate at least the final prompt token so we obtain fresh logits.
        let reuse_len = common_prefix.min(prompt_tokens.len().saturating_sub(1));
        let cached_prompt_tokens = if reuse_len > 0 && self.cache.can_truncate_o1(reuse_len) {
            self.cache
                .truncate(reuse_len)
                .map_err(|e| ChatApiError::internal(format!("MLA KV truncate failed: {e}")))?;
            reuse_len
        } else {
            self.cache
                .reset(self.model.dev().as_ref())
                .map_err(|e| ChatApiError::internal(format!("MLA KV reset failed: {e}")))?;
            0
        };

        let prefill_slice = &prompt_tokens[cached_prompt_tokens..];
        let mut logits = self
            .model
            .forward_logits(prefill_slice, &mut self.cache)
            .map_err(|e| ChatApiError::internal(format!("MLA prefill forward failed: {e}")))?;
        self.cache
            .advance(prefill_slice.len())
            .map_err(|e| ChatApiError::internal(format!("MLA KV advance failed: {e}")))?;

        let mut history = prompt_tokens.to_vec();
        let mut rng = SamplingRng::new(opts.sampler.seed);
        let mut decoder = OwnedIncrementalDecoder::new();
        let mut stop_tracker = StopSequenceTracker::new(opts.stop_sequences.clone());
        let mut full_text = String::new();
        let mut completion_tokens = 0_usize;
        let mut finish_reason = ChatFinishReason::Length;
        let mut ttft_ms = 0_u64;

        let decode_fn = |ids: &[u32]| {
            self.encoder
                .tokenizer()
                .decode(ids, true)
                .map_err(|e| ChatApiError::internal(format!("token decode failed: {e}")))
        };

        for step in 0..opts.max_tokens {
            if cancel.load(Ordering::Acquire) {
                finish_reason = ChatFinishReason::Cancelled;
                break;
            }
            let next_tok = sample_next_token(&mut logits, &history, &opts.sampler, &mut rng)
                .map_err(|e| ChatApiError::internal(format!("token sampling failed: {e}")))?;
            if step == 0 {
                ttft_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            }
            if self.encoder.stop_tokens().contains(&next_tok) {
                finish_reason = ChatFinishReason::Stop;
                break;
            }
            completion_tokens = completion_tokens.saturating_add(1);
            history.push(next_tok);

            let piece = decoder.push(next_tok, decode_fn)?;
            if !piece.is_empty() {
                let (visible, hit_stop) = stop_tracker.push(&piece);
                if !visible.is_empty() {
                    full_text.push_str(&visible);
                    on_delta(MlaLmDelta::Text(visible));
                }
                if hit_stop {
                    finish_reason = ChatFinishReason::StopSequence;
                    break;
                }
            }

            if step + 1 >= opts.max_tokens || self.cache.seq_len() >= self.max_context {
                finish_reason = ChatFinishReason::Length;
                break;
            }

            if cancel.load(Ordering::Acquire) {
                finish_reason = ChatFinishReason::Cancelled;
                break;
            }

            logits = self
                .model
                .forward_logits(&[next_tok], &mut self.cache)
                .map_err(|e| ChatApiError::internal(format!("MLA decode forward failed: {e}")))?;
            self.cache
                .advance(1)
                .map_err(|e| ChatApiError::internal(format!("MLA KV advance failed: {e}")))?;
        }

        if finish_reason != ChatFinishReason::StopSequence {
            let tail = decoder.flush(decode_fn)?;
            if !tail.is_empty() {
                let (visible, hit_stop) = stop_tracker.push(&tail);
                if !visible.is_empty() {
                    full_text.push_str(&visible);
                    on_delta(MlaLmDelta::Text(visible));
                }
                if hit_stop {
                    finish_reason = ChatFinishReason::StopSequence;
                }
            }
            let remaining = stop_tracker.finish();
            if !remaining.is_empty() {
                full_text.push_str(&remaining);
                on_delta(MlaLmDelta::Text(remaining));
            }
        }

        // Persist exact prefix covered by the live KV cache for subsequent turns.
        let committed = self.cache.seq_len().min(history.len());
        self.last_tokens = history[..committed].to_vec();

        Ok(MlaLmGenerationResult {
            text: full_text,
            finish_reason,
            matched_stop: stop_tracker.matched_stop().map(str::to_owned),
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens,
            completion_tokens,
            ttft_ms,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }
}
