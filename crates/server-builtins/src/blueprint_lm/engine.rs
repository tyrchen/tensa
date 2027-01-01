//! Backend-generic monomorphized declarative CausalLM decoding engine for
//! [`tensa_model_kit::BlueprintDecoderModel<B>`] (`llama`, `mistral`, `qwen2`, `qwen3`,
//! `qwen3_moe`, `mixtral`, `glm4`, `chatglm`, `gemma2`, `gemma3`).
//!
//! All hot-path decoding (`BlueprintSession<B>`, `UnifiedKvCache<B>`, `DecodeStepGraph<B>`,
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

use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintDecoderModel, BlueprintOpsBackend, BlueprintSession, DecoderBlueprint, DecoderFamily,
    SamplerConfig, SamplingRng, sample_next_token,
};
use tokenizers::Tokenizer;

use crate::chat_runtime::{
    ChatApiError, ChatFinishReason, OwnedIncrementalDecoder, StopSequenceTracker,
};

/// Chat message role accepted by [`BlueprintLmEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlueprintLmRole {
    /// System / developer instruction message.
    System,
    /// End-user turn.
    User,
    /// Assistant turn.
    Assistant,
    /// Tool response message.
    Tool,
}

/// Single conversation message formatted by [`BlueprintPromptEncoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueprintLmMessage {
    /// Conversation role.
    pub role: BlueprintLmRole,
    /// Visible message content.
    pub content: String,
}

impl BlueprintLmMessage {
    /// Constructs a plain-text chat message.
    #[must_use]
    pub fn text(role: BlueprintLmRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

/// Per-request decoding options for [`BlueprintLmEngine`].
#[derive(Debug, Clone)]
pub struct BlueprintLmGenerationOptions {
    /// Maximum number of generated completion tokens (`>= 1`).
    pub max_tokens: usize,
    /// Sampling parameters passed directly to [`sample_next_token`].
    pub sampler: SamplerConfig,
    /// Optional UTF-8 stop sequences terminating generation early.
    pub stop_sequences: Vec<String>,
    /// Whether to prime `<think>` reasoning format when supported by the checkpoint.
    pub enable_thinking: bool,
}

impl Default for BlueprintLmGenerationOptions {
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
pub enum BlueprintLmDelta {
    /// Visible assistant text fragment.
    Text(String),
}

/// Completed generation outcome returned by [`BlueprintLmEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueprintLmGenerationResult {
    /// Complete visible generated text.
    pub text: String,
    /// Terminal stop reason.
    pub finish_reason: ChatFinishReason,
    /// Exact stop sequence matched when `finish_reason == ChatFinishReason::StopSequence`.
    pub matched_stop: Option<String>,
    /// Total prompt tokens (including any reused prefix tokens).
    pub prompt_tokens: usize,
    /// Prompt tokens served directly from $O(1)$ KV prefix reuse.
    pub cached_prompt_tokens: usize,
    /// Number of completion tokens sampled.
    pub completion_tokens: usize,
    /// Time to first generated token in milliseconds.
    pub ttft_ms: u64,
    /// Total elapsed wall time in milliseconds.
    pub elapsed_ms: u64,
}

/// Detected chat template dialect for declarative blueprint checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptDialect {
    /// ChatML (`<|im_start|>` / `<|im_end|>`, Qwen2 / Qwen3 / Qwen3-MoE / SmolLM).
    ChatMl,
    /// Llama 3 instruct (`<|start_header_id|>` / `<|eot_id|>`).
    Llama3,
    /// GLM-4 (`<|user|>` / `<|assistant|>`).
    Glm4,
    /// Gemma 2/3 (`<start_of_turn>` / `<end_of_turn>`).
    Gemma,
    /// Mistral / Llama 2 (`[INST]` / `[/INST]`).
    MistralInst,
    /// Generic role-prefixed fallback (used by minimal/synthetic tokenizers).
    Plain,
}

/// Immutable, lock-free tokenizer and prompt encoder shared across `/v1/messages/count_tokens`
/// and generation workers.
#[derive(Clone)]
pub struct BlueprintPromptEncoder {
    tokenizer: Arc<Tokenizer>,
    dialect: PromptDialect,
    bos_token: Option<String>,
    stop_tokens: Vec<u32>,
}

impl fmt::Debug for BlueprintPromptEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintPromptEncoder")
            .field("dialect", &self.dialect)
            .field("stop_tokens", &self.stop_tokens)
            .finish_non_exhaustive()
    }
}

impl BlueprintPromptEncoder {
    /// Loads `tokenizer.json` from `model_dir` and collects EOS stop token IDs from both
    /// `blueprint` and well-known family special tokens.
    ///
    /// # Errors
    ///
    /// Returns an error string if `tokenizer.json` cannot be read or parsed.
    pub fn from_dir(model_dir: &Path, bp: &DecoderBlueprint) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;
        Ok(Self::from_tokenizer(Arc::new(tokenizer), bp))
    }

    /// Wraps an already-loaded [`Tokenizer`] with family-aware chat dialect detection.
    #[must_use]
    pub fn from_tokenizer(tokenizer: Arc<Tokenizer>, bp: &DecoderBlueprint) -> Self {
        let dialect = if tokenizer.token_to_id("<|im_start|>").is_some()
            && tokenizer.token_to_id("<|im_end|>").is_some()
        {
            PromptDialect::ChatMl
        } else if tokenizer.token_to_id("<|start_header_id|>").is_some()
            && tokenizer.token_to_id("<|eot_id|>").is_some()
        {
            PromptDialect::Llama3
        } else if tokenizer.token_to_id("<|user|>").is_some()
            && tokenizer.token_to_id("<|assistant|>").is_some()
        {
            PromptDialect::Glm4
        } else if tokenizer.token_to_id("<start_of_turn>").is_some()
            && tokenizer.token_to_id("<end_of_turn>").is_some()
        {
            PromptDialect::Gemma
        } else if matches!(bp.family, DecoderFamily::Mistral | DecoderFamily::Mixtral)
            && tokenizer.token_to_id("[INST]").is_some()
        {
            PromptDialect::MistralInst
        } else {
            PromptDialect::Plain
        };

        let bos_token = [
            "<|begin_of_text|>",
            "<bos>",
            "<|bos|>",
            "<s>",
            "[gMASK]<sop>",
        ]
        .into_iter()
        .find(|t| tokenizer.token_to_id(t).is_some())
        .map(str::to_owned);

        let mut stop_tokens = bp.eos_token_ids.clone();
        for tok in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<eos>",
            "<|eos|>",
            "<|user|>",
            "<|observation|>",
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
    pub fn format_chat(&self, messages: &[BlueprintLmMessage], enable_thinking: bool) -> String {
        let mut prompt = String::new();
        match self.dialect {
            PromptDialect::ChatMl => {
                for msg in messages {
                    let role = match msg.role {
                        BlueprintLmRole::System => "system",
                        BlueprintLmRole::User => "user",
                        BlueprintLmRole::Assistant => "assistant",
                        BlueprintLmRole::Tool => "tool",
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
            PromptDialect::Llama3 => {
                if let Some(ref bos) = self.bos_token {
                    prompt.push_str(bos);
                }
                for msg in messages {
                    let role = match msg.role {
                        BlueprintLmRole::System => "system",
                        BlueprintLmRole::User => "user",
                        BlueprintLmRole::Assistant => "assistant",
                        BlueprintLmRole::Tool => "ipython",
                    };
                    prompt.push_str("<|start_header_id|>");
                    prompt.push_str(role);
                    prompt.push_str("<|end_header_id|>\n\n");
                    prompt.push_str(&msg.content);
                    prompt.push_str("<|eot_id|>");
                }
                prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            PromptDialect::Glm4 => {
                for msg in messages {
                    let tag = match msg.role {
                        BlueprintLmRole::System => "<|system|>",
                        BlueprintLmRole::User => "<|user|>",
                        BlueprintLmRole::Assistant => "<|assistant|>",
                        BlueprintLmRole::Tool => "<|observation|>",
                    };
                    prompt.push_str(tag);
                    prompt.push('\n');
                    prompt.push_str(&msg.content);
                }
                prompt.push_str("<|assistant|>\n");
            }
            PromptDialect::Gemma => {
                if let Some(ref bos) = self.bos_token {
                    prompt.push_str(bos);
                }
                for msg in messages {
                    let role = match msg.role {
                        BlueprintLmRole::Assistant => "model",
                        BlueprintLmRole::System | BlueprintLmRole::User | BlueprintLmRole::Tool => {
                            "user"
                        }
                    };
                    prompt.push_str("<start_of_turn>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    prompt.push_str(&msg.content);
                    prompt.push_str("<end_of_turn>\n");
                }
                prompt.push_str("<start_of_turn>model\n");
            }
            PromptDialect::MistralInst => {
                if let Some(ref bos) = self.bos_token {
                    prompt.push_str(bos);
                }
                for msg in messages {
                    match msg.role {
                        BlueprintLmRole::System | BlueprintLmRole::User | BlueprintLmRole::Tool => {
                            prompt.push_str("[INST] ");
                            prompt.push_str(&msg.content);
                            prompt.push_str(" [/INST]");
                        }
                        BlueprintLmRole::Assistant => {
                            prompt.push_str(&msg.content);
                            prompt.push_str("</s>");
                        }
                    }
                }
            }
            PromptDialect::Plain => {
                for msg in messages {
                    let role = match msg.role {
                        BlueprintLmRole::System => "System",
                        BlueprintLmRole::User => "User",
                        BlueprintLmRole::Assistant => "Assistant",
                        BlueprintLmRole::Tool => "Tool",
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
        messages: &[BlueprintLmMessage],
        enable_thinking: bool,
    ) -> Result<Vec<u32>, ChatApiError> {
        let formatted = self.format_chat(messages, enable_thinking);
        self.encode(&formatted)
    }
}

/// Statically monomorphized declarative CausalLM serving engine over backend `B`.
pub struct BlueprintLmEngine<B: Backend> {
    model: Arc<BlueprintDecoderModel<B>>,
    session: BlueprintSession<B>,
    encoder: BlueprintPromptEncoder,
    max_context: usize,
    memory_bytes: u64,
}

impl<B: Backend> fmt::Debug for BlueprintLmEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintLmEngine")
            .field("model", &self.model)
            .field("max_context", &self.max_context)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintLmEngine<B> {
    /// Loads a blueprint decoder checkpoint onto any GPU backend implementing
    /// [`BlueprintOpsBackend`] (`MetalContext` or `CudaContext`).
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_gpu(
        dev: Arc<B>,
        model_dir: &Path,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
    ) -> Result<Self, String>
    where
        B: BlueprintOpsBackend,
    {
        let model = Arc::new(
            BlueprintDecoderModel::load_from_dir(dev, model_dir, default_quant)
                .map_err(|e| format!("failed to load blueprint decoder weights: {e}"))?,
        );
        let encoder = BlueprintPromptEncoder::from_dir(model_dir, model.blueprint())?;
        Self::from_model(model, encoder, max_context)
    }

    /// Loads a blueprint decoder checkpoint onto a CPU backend (`DeviceKind::Cpu`) for
    /// deterministic verification and testing.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_cpu(dev: Arc<B>, model_dir: &Path, max_context: usize) -> Result<Self, String> {
        let model = Arc::new(
            BlueprintDecoderModel::load_from_dir_with_library(
                dev,
                None,
                model_dir,
                LoadTimeQuantBits::None,
            )
            .map_err(|e| format!("failed to load CPU blueprint decoder weights: {e}"))?,
        );
        let encoder = BlueprintPromptEncoder::from_dir(model_dir, model.blueprint())?;
        Self::from_model(model, encoder, max_context)
    }

    /// Wraps an already-loaded [`BlueprintDecoderModel<B>`] and [`BlueprintPromptEncoder`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the session KV cache cannot be allocated.
    pub fn from_model(
        model: Arc<BlueprintDecoderModel<B>>,
        encoder: BlueprintPromptEncoder,
        max_context: usize,
    ) -> Result<Self, String> {
        let effective_ctx = max_context
            .min(model.blueprint().max_position_embeddings)
            .max(1);
        let session = model
            .new_session(effective_ctx, SamplerConfig::default())
            .map_err(|e| format!("failed to allocate blueprint KV cache: {e}"))?;
        let weight_bytes = u64::try_from(model.memory_bytes()).unwrap_or(u64::MAX);
        let kv_per_tok: u64 = model
            .blueprint()
            .layers
            .iter()
            .map(|l| {
                (l.token_mixer.num_kv_heads() as u64)
                    .saturating_mul(l.token_mixer.head_dim() as u64)
                    .saturating_mul(4)
            })
            .sum();
        let kv_bytes = kv_per_tok.saturating_mul(effective_ctx as u64);
        let memory_bytes = weight_bytes.saturating_add(kv_bytes);
        Ok(Self {
            model,
            session,
            encoder,
            max_context: effective_ctx,
            memory_bytes,
        })
    }

    /// Total estimated device bytes held by weights and KV cache.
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
    pub fn prompt_encoder(&self) -> BlueprintPromptEncoder {
        self.encoder.clone()
    }

    /// Underlying validated [`DecoderBlueprint`].
    #[must_use]
    pub fn blueprint(&self) -> &DecoderBlueprint {
        self.model.blueprint()
    }

    /// Executes prefill (with $O(1)$ KV prefix reuse when possible) followed by autoregressive
    /// decode, invoking `on_delta` for every completed UTF-8 text fragment.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError`] on validation, context overflow, sampling, or GPU execution error.
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        opts: &BlueprintLmGenerationOptions,
        cancel: &AtomicBool,
        mut on_delta: impl FnMut(BlueprintLmDelta),
    ) -> Result<BlueprintLmGenerationResult, ChatApiError> {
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
        let (mut logits, cached_prompt_tokens) = self
            .session
            .prefill_with_prefix_reuse_logits(prompt_tokens)
            .map_err(|e| {
                ChatApiError::internal(format!("blueprint prefill forward failed: {e}"))
            })?;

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
                    on_delta(BlueprintLmDelta::Text(visible));
                }
                if hit_stop {
                    finish_reason = ChatFinishReason::StopSequence;
                    break;
                }
            }

            if step + 1 >= opts.max_tokens || self.session.seq_len() >= self.max_context {
                finish_reason = ChatFinishReason::Length;
                break;
            }

            if cancel.load(Ordering::Acquire) {
                finish_reason = ChatFinishReason::Cancelled;
                break;
            }

            logits = self.session.decode_step_logits(next_tok).map_err(|e| {
                ChatApiError::internal(format!("blueprint decode forward failed: {e}"))
            })?;
        }

        if finish_reason != ChatFinishReason::StopSequence {
            let tail = decoder.flush(decode_fn)?;
            if !tail.is_empty() {
                let (visible, hit_stop) = stop_tracker.push(&tail);
                if !visible.is_empty() {
                    full_text.push_str(&visible);
                    on_delta(BlueprintLmDelta::Text(visible));
                }
                if hit_stop {
                    finish_reason = ChatFinishReason::StopSequence;
                }
            }
            let remaining = stop_tracker.finish();
            if !remaining.is_empty() {
                full_text.push_str(&remaining);
                on_delta(BlueprintLmDelta::Text(remaining));
            }
        }

        Ok(BlueprintLmGenerationResult {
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
