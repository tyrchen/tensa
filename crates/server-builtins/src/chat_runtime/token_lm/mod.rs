//! Shared token-level CausalLM serving runtime (`blueprint_lm` and `mla_lm`).
#![forbid(unsafe_code)]

mod service;

use std::{
    fmt,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use tensa_model_kit::{SamplerConfig, SamplingRng, sample_next_token};
use tokenizers::Tokenizer;

pub use self::service::{
    DirectTokenLmExecutor, LoadedTokenLmModel, TokenLmAppState, TokenLmExecutor, TokenLmFamily,
    record_token_lm_generation,
};
use super::{ChatApiError, ChatFinishReason, OwnedIncrementalDecoder, StopSequenceTracker};

/// Chat message role accepted by token-LM serving engines (`blueprint_lm`, `mla_lm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenLmRole {
    /// System / developer instruction message.
    System,
    /// End-user turn.
    User,
    /// Assistant turn.
    Assistant,
    /// Tool response message.
    Tool,
}

/// Single conversation message formatted by [`TokenLmPromptEncoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenLmMessage {
    /// Conversation role.
    pub role: TokenLmRole,
    /// Visible message content.
    pub content: String,
}

impl TokenLmMessage {
    /// Constructs a plain-text chat message.
    #[must_use]
    pub fn text(role: TokenLmRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

/// Per-request decoding options for token-LM serving engines.
#[derive(Debug, Clone)]
pub struct TokenLmGenerationOptions {
    /// Maximum number of generated completion tokens (`>= 1`).
    pub max_tokens: usize,
    /// Sampling parameters passed directly to [`sample_next_token`].
    pub sampler: SamplerConfig,
    /// Optional UTF-8 stop sequences terminating generation early.
    pub stop_sequences: Vec<String>,
    /// Whether to prime `<think>` reasoning format when supported by the checkpoint.
    pub enable_thinking: bool,
}

impl Default for TokenLmGenerationOptions {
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
pub enum TokenLmDelta {
    /// Visible assistant text fragment.
    Text(String),
}

/// Completed generation outcome returned by token-LM serving engines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenLmGenerationResult {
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

/// Chat generation request payload passed to [`TokenLmExecutor`].
#[derive(Debug, Clone)]
pub struct TokenLmChatInput {
    /// Conversation messages.
    pub messages: Vec<TokenLmMessage>,
    /// Decoding options.
    pub options: TokenLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Raw text completion request payload passed to [`TokenLmExecutor`].
#[derive(Debug, Clone)]
pub struct TokenLmCompletionInput {
    /// Raw text prompt.
    pub prompt: String,
    /// Decoding options.
    pub options: TokenLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Streaming event sent from the inference worker to the HTTP SSE responder.
#[derive(Debug)]
pub enum TokenLmStreamEvent {
    /// Incremental output delta.
    Delta(TokenLmDelta),
    /// Final completion summary.
    Done(TokenLmGenerationResult),
    /// Terminal error.
    Error(ChatApiError),
}

/// Supported chat template dialects across declarative Blueprint LM and MLA-LM checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptDialect {
    /// DeepSeek-V2 / DeepSeek-V3 / R1 (`<｜User｜>` / `<｜Assistant｜>`).
    DeepSeek,
    /// ChatML / Moonlight (`<|im_start|>` / `<|im_end|>`).
    ChatMl,
    /// Llama 3 instruct (`<|start_header_id|>` / `<|eot_id|>`).
    Llama3,
    /// GLM-4 (`<|user|>` / `<|assistant|>`).
    Glm4,
    /// Gemma 2/3 (`<start_of_turn>` / `<end_of_turn>`).
    Gemma,
    /// Mistral / Llama 2 (`[INST]` / `[/INST]`).
    MistralInst,
    /// Generic role-prefixed fallback.
    Plain,
}

/// Immutable, lock-free tokenizer and prompt encoder shared across `/v1/messages/count_tokens`
/// and generation workers.
#[derive(Clone)]
pub struct TokenLmPromptEncoder {
    tokenizer: Arc<Tokenizer>,
    dialect: PromptDialect,
    bos_token: Option<String>,
    stop_tokens: Vec<u32>,
}

impl fmt::Debug for TokenLmPromptEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TokenLmPromptEncoder")
            .field("dialect", &self.dialect)
            .field("stop_tokens", &self.stop_tokens)
            .finish_non_exhaustive()
    }
}

impl TokenLmPromptEncoder {
    /// Loads `tokenizer.json` from `model_dir` and initializes an encoder via `init`.
    ///
    /// # Errors
    ///
    /// Returns an error string if `tokenizer.json` cannot be read or parsed.
    pub fn load_from_dir(
        model_dir: &Path,
        init: impl FnOnce(Arc<Tokenizer>) -> Self,
    ) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("failed to load {}: {e}", tok_path.display()))?;
        Ok(init(Arc::new(tokenizer)))
    }

    /// Constructs a prompt encoder from a tokenizer, dialect, BOS/EOS candidates.
    #[must_use]
    pub fn build(
        tokenizer: Arc<Tokenizer>,
        dialect: PromptDialect,
        bos_candidates: &[&str],
        base_eos: &[u32],
        stop_candidates: &[&str],
    ) -> Self {
        let bos_token = bos_candidates
            .iter()
            .copied()
            .find(|t| tokenizer.token_to_id(t).is_some())
            .map(str::to_owned);
        let mut stop_tokens = base_eos.to_vec();
        for tok in stop_candidates {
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
    pub fn format_chat(&self, messages: &[TokenLmMessage], enable_thinking: bool) -> String {
        use PromptDialect::*;
        use TokenLmRole::*;
        let mut out = String::new();
        if matches!(self.dialect, DeepSeek | Llama3 | Gemma | MistralInst)
            && let Some(ref bos) = self.bos_token
        {
            out.push_str(bos);
        }
        for msg in messages {
            let (r, c) = (msg.role, msg.content.as_str());
            let (pre, suf) = match self.dialect {
                DeepSeek => match r {
                    System => ("", if c.ends_with('\n') { "" } else { "\n" }),
                    User => ("<｜User｜>", ""),
                    Assistant => ("<｜Assistant｜>", "<｜end▁of▁sentence｜>"),
                    Tool => ("<｜User｜>[tool]\n", ""),
                },
                ChatMl => (
                    match r {
                        System => "<|im_start|>system\n",
                        User => "<|im_start|>user\n",
                        Assistant => "<|im_start|>assistant\n",
                        Tool => "<|im_start|>tool\n",
                    },
                    "<|im_end|>\n",
                ),
                Llama3 => (
                    match r {
                        System => "<|start_header_id|>system<|end_header_id|>\n\n",
                        User => "<|start_header_id|>user<|end_header_id|>\n\n",
                        Assistant => "<|start_header_id|>assistant<|end_header_id|>\n\n",
                        Tool => "<|start_header_id|>ipython<|end_header_id|>\n\n",
                    },
                    "<|eot_id|>",
                ),
                Glm4 => (
                    match r {
                        System => "<|system|>\n",
                        User => "<|user|>\n",
                        Assistant => "<|assistant|>\n",
                        Tool => "<|observation|>\n",
                    },
                    "",
                ),
                Gemma => (
                    if r == Assistant {
                        "<start_of_turn>model\n"
                    } else {
                        "<start_of_turn>user\n"
                    },
                    "<end_of_turn>\n",
                ),
                MistralInst => match r {
                    Assistant => ("", "</s>"),
                    _ => ("[INST] ", " [/INST]"),
                },
                Plain => (
                    match r {
                        System => "System: ",
                        User => "User: ",
                        Assistant => "Assistant: ",
                        Tool => "Tool: ",
                    },
                    "\n",
                ),
            };
            out.push_str(pre);
            out.push_str(c);
            out.push_str(suf);
        }
        out.push_str(match self.dialect {
            DeepSeek if enable_thinking => "<｜Assistant｜><think>\n",
            DeepSeek => "<｜Assistant｜>",
            ChatMl if enable_thinking => "<|im_start|>assistant\n<think>\n",
            ChatMl => "<|im_start|>assistant\n",
            Llama3 => "<|start_header_id|>assistant<|end_header_id|>\n\n",
            Glm4 => "<|assistant|>\n",
            Gemma => "<start_of_turn>model\n",
            MistralInst => "",
            Plain => "Assistant:",
        });
        out
    }

    /// Encodes a prompt string into token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError::bad_request`] on tokenization failure or empty output.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ChatApiError> {
        let ids = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| ChatApiError::bad_request(format!("tokenization failed: {e}")))?
            .get_ids()
            .to_vec();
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
        messages: &[TokenLmMessage],
        enable_thinking: bool,
    ) -> Result<Vec<u32>, ChatApiError> {
        self.encode(&self.format_chat(messages, enable_thinking))
    }
}

/// Zero-overhead monomorphized decode-loop stepper implemented by `MlaLmEngine<B>` and
/// `BlueprintLmEngine<B>`.
pub trait TokenLmStepper: fmt::Debug + Send + 'static {
    /// Prompt encoder shared with `/v1/messages/count_tokens`.
    fn encoder(&self) -> &TokenLmPromptEncoder;
    /// Effective context window capacity in tokens.
    fn max_context(&self) -> usize;
    /// Current cached sequence length.
    fn seq_len(&self) -> usize;
    /// Prefills `prompt_tokens` and returns `(last_token_logits, cached_prompt_tokens)`.
    fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<(Vec<f32>, usize), ChatApiError>;
    /// Runs one autoregressive decode step for `token` and returns next-token logits.
    fn decode_step(&mut self, token: u32) -> Result<Vec<f32>, ChatApiError>;
    /// Optional hook invoked after decode finishes.
    fn on_finish(&mut self, _history: &[u32]) {}
}

/// Statically monomorphized prefill + autoregressive decode loop with incremental UTF-8 flush,
/// stop-sequence trimming, cooperative cancellation, and usage/TTFT accounting.
///
/// # Errors
///
/// Returns [`ChatApiError`] on validation, context overflow, sampling, or backend execution error.
pub fn run_token_lm_decode<S: TokenLmStepper>(
    stepper: &mut S,
    prompt_tokens: &[u32],
    opts: &TokenLmGenerationOptions,
    cancel: &AtomicBool,
    mut on_delta: impl FnMut(TokenLmDelta),
) -> Result<TokenLmGenerationResult, ChatApiError> {
    if prompt_tokens.is_empty() {
        return Err(ChatApiError::bad_request("prompt must not be empty"));
    }
    if opts.max_tokens == 0 {
        return Err(ChatApiError::bad_request("max_tokens must be >= 1"));
    }
    opts.sampler
        .validate()
        .map_err(|e| ChatApiError::bad_request(format!("invalid sampling params: {e}")))?;
    let max_context = stepper.max_context();
    if prompt_tokens.len() > max_context {
        return Err(ChatApiError::bad_request(format!(
            "prompt exceeds context window ({} > {max_context})",
            prompt_tokens.len(),
        )));
    }

    let started = Instant::now();
    let (mut logits, cached_prompt_tokens) = stepper.prefill(prompt_tokens)?;
    let mut history = prompt_tokens.to_vec();
    let mut rng = SamplingRng::new(opts.sampler.seed);
    let mut decoder = OwnedIncrementalDecoder::new();
    let mut stop_tracker = StopSequenceTracker::new(opts.stop_sequences.clone());
    let mut full_text = String::new();
    let mut completion_tokens = 0_usize;
    let mut finish_reason = ChatFinishReason::Length;
    let mut ttft_ms = 0_u64;

    let tokenizer = Arc::clone(stepper.encoder().tokenizer());
    let stop_tokens = stepper.encoder().stop_tokens().to_vec();
    let decode_fn = |ids: &[u32]| {
        tokenizer
            .decode(ids, true)
            .map_err(|e| ChatApiError::internal(format!("token decode failed: {e}")))
    };
    let mut push_piece = |piece: &str, tracker: &mut StopSequenceTracker| -> bool {
        if piece.is_empty() {
            return false;
        }
        let (visible, hit_stop) = tracker.push(piece);
        if !visible.is_empty() {
            full_text.push_str(&visible);
            on_delta(TokenLmDelta::Text(visible));
        }
        hit_stop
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
        if stop_tokens.contains(&next_tok) {
            finish_reason = ChatFinishReason::Stop;
            break;
        }
        completion_tokens = completion_tokens.saturating_add(1);
        history.push(next_tok);

        let piece = decoder.push(next_tok, decode_fn)?;
        if push_piece(&piece, &mut stop_tracker) {
            finish_reason = ChatFinishReason::StopSequence;
            break;
        }
        if step + 1 >= opts.max_tokens || stepper.seq_len() >= max_context {
            finish_reason = ChatFinishReason::Length;
            break;
        }
        if cancel.load(Ordering::Acquire) {
            finish_reason = ChatFinishReason::Cancelled;
            break;
        }
        logits = stepper.decode_step(next_tok)?;
    }

    if finish_reason != ChatFinishReason::StopSequence {
        let tail = decoder.flush(decode_fn)?;
        if push_piece(&tail, &mut stop_tracker) {
            finish_reason = ChatFinishReason::StopSequence;
        }
        let remaining = stop_tracker.finish();
        if !remaining.is_empty() {
            full_text.push_str(&remaining);
            on_delta(TokenLmDelta::Text(remaining));
        }
    }

    stepper.on_finish(&history);
    Ok(TokenLmGenerationResult {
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
