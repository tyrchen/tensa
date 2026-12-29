//! High-level conversational generation API (`NemotronChatModel<B>`) with official Jinja2 chat
//! templating, streaming `<think>` / `<tool_call>` channel parsing, incremental UTF-8 decoding,
//! stop-sequence filtering, n-gram loop breaking, bounded LRU [`NemotronPrefixCache`], explicit
//! [`NemotronSessionId`] isolation, and 8-dimensional lifecycle closure (`clade:RFC-160`).
#![forbid(unsafe_code)]

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use tensa_core::{Backend, CheckpointRoot, FileName};
use tokenizers::Tokenizer;

use crate::{
    cache::{NemotronCache, NemotronKvPrecision},
    channel::{
        FinishReason, NemotronChannelParser, NgramLoopBreaker, StopSequenceFilter, StreamDelta,
    },
    config::NemotronConfig,
    error::{NemotronError, Result},
    model::NemotronEngine,
    ops::NemotronBackend,
    prefix_cache::{DEFAULT_PREFIX_CACHE_SLOTS, NemotronPrefixCache, PrefixCacheStats},
    sampler::{SamplingParams, TokenSampler},
    session::{NemotronSessionId, SessionState},
    speculative::{NgramSpecDrafter, SpeculativeMambaStage},
    template::{
        ChatMessage, NemotronChatTemplate, TemplateRenderOptions, ToolCallRecord, ToolDefinition,
    },
};

/// Options controlling one chat/completion generation call.
#[derive(Debug, Clone)]
pub struct GenerationOptions {
    /// Maximum newly generated tokens.
    pub max_tokens: usize,
    /// Token sampling hyperparameters.
    pub sampling: SamplingParams,
    /// Enable `<think>` reasoning mode (`true` by default for Cascade-3).
    pub enable_thinking: bool,
    /// Strip historical `reasoning_content` before the latest user message.
    pub truncate_history_thinking: bool,
    /// Caller-supplied stop sequences.
    pub stop_sequences: Vec<String>,
    /// Enable consecutive 8-gram repetition loop guard.
    pub enable_loop_breaker: bool,
    /// Enable zero-extra-weight N-gram speculative decoding with O(1) Mamba-2 rollback.
    pub enable_speculative: bool,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            sampling: SamplingParams::default(),
            enable_thinking: true,
            truncate_history_thinking: true,
            stop_sequences: Vec::new(),
            enable_loop_breaker: true,
            enable_speculative: true,
        }
    }
}

/// Completed generation output with channel separation and throughput telemetry.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    /// Accumulated `<think>...</think>` reasoning text.
    pub reasoning: String,
    /// Accumulated visible assistant text.
    pub text: String,
    /// Parsed structured tool calls.
    pub tool_calls: Vec<ToolCallRecord>,
    /// Terminal stop reason.
    pub finish_reason: FinishReason,
    /// Total prompt token count (including any reused prefix tokens).
    pub prompt_tokens: usize,
    /// Prompt tokens reused from cache without recomputation.
    pub cached_prompt_tokens: usize,
    /// Newly generated token count.
    pub completion_tokens: usize,
    /// Time to first generated token in milliseconds.
    pub ttft_ms: f64,
    /// Decode throughput in tokens per second (after the first token).
    pub decode_tok_s: f64,
}

/// O(1)-amortized incremental UTF-8 token decoder preventing replacement-character (`U+FFFD`)
/// corruption across multi-byte CJK/Emoji BPE token boundaries while preserving leading-space
/// context via a single clean anchor token.
#[derive(Debug)]
pub struct IncrementalDecoder {
    tokenizer: Arc<Tokenizer>,
    anchor: Option<u32>,
    anchor_text: String,
    pending: Vec<u32>,
}

impl IncrementalDecoder {
    /// Creates a new incremental decoder backed by `tokenizer`.
    #[must_use]
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            tokenizer,
            anchor: None,
            anchor_text: String::new(),
            pending: Vec::new(),
        }
    }

    fn decode_window(&self) -> Result<String> {
        let mut window = Vec::with_capacity(self.pending.len() + 1);
        if let Some(a) = self.anchor {
            window.push(a);
        }
        window.extend_from_slice(&self.pending);
        self.tokenizer
            .decode(&window, false)
            .map_err(|e| NemotronError::Tokenizer(e.to_string()))
    }

    /// Appends one token ID and returns any newly completed valid UTF-8 string slice.
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn push(&mut self, token: u32) -> Result<String> {
        self.pending.push(token);
        let full = self.decode_window()?;
        if full.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let delta = if let Some(d) = full.strip_prefix(self.anchor_text.as_str()) {
            d.to_owned()
        } else {
            self.tokenizer
                .decode(&self.pending, false)
                .map_err(|e| NemotronError::Tokenizer(e.to_string()))?
        };
        let last_tok = self.pending.last().copied();
        self.pending.clear();
        if let Some(t) = last_tok {
            let single = self
                .tokenizer
                .decode(&[t], false)
                .map_err(|e| NemotronError::Tokenizer(e.to_string()))?;
            if !single.contains('\u{FFFD}') {
                self.anchor = Some(t);
                self.anchor_text = single;
            } else {
                self.anchor = None;
                self.anchor_text.clear();
            }
        }
        Ok(delta)
    }

    /// Flushes any trailing buffered tokens at end of generation.
    ///
    /// # Errors
    ///
    /// Propagates tokenizer decode errors.
    pub fn flush(&mut self) -> Result<String> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let full = self.decode_window()?;
        let delta = if let Some(d) = full.strip_prefix(self.anchor_text.as_str()) {
            d.to_owned()
        } else {
            self.tokenizer
                .decode(&self.pending, false)
                .map_err(|e| NemotronError::Tokenizer(e.to_string()))?
        };
        self.pending.clear();
        Ok(delta)
    }
}

/// Pure-CPU shareable prompt encoder (`Tokenizer` + Jinja2 `NemotronChatTemplate`) that can run
/// concurrently across HTTP workers without acquiring the GPU inference actor.
#[derive(Debug, Clone)]
pub struct NemotronPromptEncoder {
    tokenizer: Arc<Tokenizer>,
    template: NemotronChatTemplate,
}

impl NemotronPromptEncoder {
    /// Renders `messages` + `tools` via the checkpoint's Jinja2 template and tokenizes the prompt.
    ///
    /// # Errors
    ///
    /// Propagates template rendering or tokenization errors.
    pub fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &GenerationOptions,
    ) -> Result<Vec<u32>> {
        let rendered = self.template.render(
            messages,
            tools,
            TemplateRenderOptions {
                enable_thinking: opts.enable_thinking,
                truncate_history_thinking: opts.truncate_history_thinking,
                add_generation_prompt: true,
            },
        )?;
        let enc = self
            .tokenizer
            .encode(rendered, true)
            .map_err(|e| NemotronError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Tokenizes a raw completion text prompt.
    ///
    /// # Errors
    ///
    /// Propagates tokenization errors.
    pub fn encode_text(&self, prompt: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| NemotronError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Counts prompt tokens for a chat conversation.
    ///
    /// # Errors
    ///
    /// Propagates template rendering or tokenization errors.
    pub fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        enable_thinking: bool,
    ) -> Result<usize> {
        let opts = GenerationOptions {
            enable_thinking,
            ..GenerationOptions::default()
        };
        Ok(self.encode_chat_prompt(messages, tools, &opts)?.len())
    }
}

/// High-level `NemotronH` chat model bundling GPU engine, tokenizer, Jinja2 chat template,
/// hybrid Mamba-2 + NoPE KV cache, bounded LRU prefix snapshot pool, and lifecycle state machine.
#[derive(Debug)]
pub struct NemotronChatModel<B: Backend> {
    engine: NemotronEngine<B>,
    tokenizer: Arc<Tokenizer>,
    template: NemotronChatTemplate,
    cache: NemotronCache<B>,
    spec_stage: Option<SpeculativeMambaStage<B>>,
    prefix_cache: NemotronPrefixCache<B>,
    active_session: Option<NemotronSessionId>,
    session_state: SessionState,
    eos_token_ids: Vec<u32>,
}

impl<B: NemotronBackend> NemotronChatModel<B> {
    /// Loads checkpoint weights, `tokenizer.json`, and `chat_template.jinja` from `dir` and
    /// allocates a hybrid cache sized to `max_context` with default LRU prefix slots.
    ///
    /// # Errors
    ///
    /// Propagates engine, tokenizer, template, or GPU cache errors.
    pub fn load_from_dir(
        dev: Arc<B>,
        dir: &Path,
        max_context: usize,
        precision: NemotronKvPrecision,
    ) -> Result<Self> {
        Self::load_with_prefix_slots(dev, dir, max_context, precision, DEFAULT_PREFIX_CACHE_SLOTS)
    }

    /// Loads checkpoint weights and allocates a hybrid cache with explicit `prefix_cache_slots`
    /// (`0` disables prefix snapshot caching).
    ///
    /// # Errors
    ///
    /// Propagates engine, tokenizer, template, or GPU cache errors.
    pub fn load_with_prefix_slots(
        dev: Arc<B>,
        dir: &Path,
        max_context: usize,
        precision: NemotronKvPrecision,
        prefix_cache_slots: usize,
    ) -> Result<Self> {
        let engine = NemotronEngine::load_from_dir(dev, dir)?;
        let root = CheckpointRoot::open(dir)?;
        let tok_file = FileName::parse("tokenizer.json")?;
        let tok_path = root.resolve_file(&tok_file)?;
        let tokenizer = Arc::new(
            Tokenizer::from_file(&tok_path)
                .map_err(|e| NemotronError::Tokenizer(format!("load tokenizer.json: {e}")))?,
        );
        let template = NemotronChatTemplate::load_from_dir(dir)?;
        let cache = engine.new_cache(max_context, precision)?;
        let mut eos_token_ids = engine.config().eos_token_ids.clone();
        for special in ["<|im_end|>", "</s>"] {
            if let Some(id) = tokenizer.token_to_id(special)
                && !eos_token_ids.contains(&id)
            {
                eos_token_ids.push(id);
            }
        }
        Ok(Self {
            engine,
            tokenizer,
            template,
            cache,
            spec_stage: None,
            prefix_cache: NemotronPrefixCache::new(prefix_cache_slots),
            active_session: None,
            session_state: SessionState::Idle,
            eos_token_ids,
        })
    }
}

impl<B: Backend> NemotronChatModel<B> {
    /// Constructs a chat model directly from pre-built components (useful for synthetic tests).
    #[must_use]
    pub fn from_parts(
        engine: NemotronEngine<B>,
        tokenizer: Arc<Tokenizer>,
        template: NemotronChatTemplate,
        cache: NemotronCache<B>,
        prefix_cache_slots: usize,
        eos_token_ids: Vec<u32>,
    ) -> Self {
        Self {
            engine,
            tokenizer,
            template,
            cache,
            spec_stage: None,
            prefix_cache: NemotronPrefixCache::new(prefix_cache_slots),
            active_session: None,
            session_state: SessionState::Idle,
            eos_token_ids,
        }
    }

    /// Current lifecycle state of this model slot.
    #[must_use]
    pub fn session_state(&self) -> &SessionState {
        &self.session_state
    }

    /// Active conversation session ID owning the live GPU cache, if any.
    #[must_use]
    pub fn active_session(&self) -> Option<&NemotronSessionId> {
        self.active_session.as_ref()
    }

    /// Prefix snapshot cache statistics.
    #[must_use]
    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.prefix_cache.stats()
    }

    /// Clears all stored prefix snapshots.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
    }

    /// Access the underlying GPU engine.
    #[must_use]
    pub fn engine(&self) -> &NemotronEngine<B> {
        &self.engine
    }

    /// Mutable access to the underlying GPU engine.
    #[must_use]
    pub fn engine_mut(&mut self) -> &mut NemotronEngine<B> {
        &mut self.engine
    }

    /// Access the loaded model configuration.
    #[must_use]
    pub fn config(&self) -> &NemotronConfig {
        self.engine.config()
    }

    /// Access the loaded tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// Access the loaded Jinja2 chat template.
    #[must_use]
    pub fn template(&self) -> &NemotronChatTemplate {
        &self.template
    }

    /// Access the active hybrid cache.
    #[must_use]
    pub fn cache(&self) -> &NemotronCache<B> {
        &self.cache
    }

    /// Mutable access to the active hybrid cache.
    #[must_use]
    pub fn cache_mut(&mut self) -> &mut NemotronCache<B> {
        &mut self.cache
    }

    /// Simultaneous mutable access to both the GPU engine and the active hybrid cache.
    #[must_use]
    pub fn engine_and_cache_mut(&mut self) -> (&mut NemotronEngine<B>, &mut NemotronCache<B>) {
        (&mut self.engine, &mut self.cache)
    }

    /// Simultaneous mutable access to the GPU engine and bounded LRU prefix snapshot cache
    /// (used by continuous-batching GPU actors managing multiple active [`NemotronCache`] slots).
    #[must_use]
    pub fn engine_and_prefix_cache_mut(
        &mut self,
    ) -> (&mut NemotronEngine<B>, &mut NemotronPrefixCache<B>) {
        (&mut self.engine, &mut self.prefix_cache)
    }

    /// Allocates an additional independent hybrid cache matching this model's configured
    /// `max_context` and KV precision for concurrent continuous-batching slots.
    ///
    /// # Errors
    ///
    /// Propagates GPU cache allocation failures.
    pub fn alloc_slot_cache(&self) -> Result<NemotronCache<B>> {
        self.engine
            .new_cache(self.cache.max_context(), self.cache.precision())
    }

    /// Returns a shareable pure-CPU prompt encoder (`Tokenizer` + `NemotronChatTemplate`).
    #[must_use]
    pub fn prompt_encoder(&self) -> NemotronPromptEncoder {
        NemotronPromptEncoder {
            tokenizer: Arc::clone(&self.tokenizer),
            template: self.template.clone(),
        }
    }

    /// Recognized EOS / end-of-turn token IDs.
    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Total GPU-resident bytes (weights + scratch + active cache).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.engine.resident_bytes() + self.cache.memory_bytes()
    }

    /// Resets the active Mamba-2 + Attention KV cache cleanly to empty and restores `Idle` state.
    ///
    /// # Errors
    ///
    /// Propagates GPU zero-fill errors.
    pub fn reset_cache(&mut self) -> Result<()> {
        let dev = Arc::clone(self.engine.device());
        self.cache.reset(dev.as_ref())?;
        self.active_session = None;
        self.session_state = SessionState::Idle;
        Ok(())
    }

    /// Renders `messages` + `tools` via the checkpoint's Jinja2 template and tokenizes the prompt.
    ///
    /// # Errors
    ///
    /// Propagates template rendering or tokenization errors.
    pub fn encode_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &GenerationOptions,
    ) -> Result<Vec<u32>> {
        let rendered = self.template.render(
            messages,
            tools,
            TemplateRenderOptions {
                enable_thinking: opts.enable_thinking,
                truncate_history_thinking: opts.truncate_history_thinking,
                add_generation_prompt: true,
            },
        )?;
        let enc = self
            .tokenizer
            .encode(rendered, true)
            .map_err(|e| NemotronError::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Counts prompt tokens for `messages` + `tools` using the loaded chat template and tokenizer.
    ///
    /// # Errors
    ///
    /// Propagates template rendering or tokenization errors.
    pub fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        enable_thinking: bool,
    ) -> Result<usize> {
        let opts = GenerationOptions {
            enable_thinking,
            ..GenerationOptions::default()
        };
        Ok(self.encode_chat_prompt(messages, tools, &opts)?.len())
    }

    /// Runs a full chat turn bound to `session_id`, invoking `on_delta` for every incremental
    /// `Reasoning`, `Text`, or `ToolCall` delta, with cooperative cancellation via `cancel`.
    ///
    /// # Errors
    ///
    /// Propagates template, tokenizer, validation, context-overflow, numerical, or GPU errors.
    pub fn generate_chat_stream_for_session<F>(
        &mut self,
        session_id: &NemotronSessionId,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&StreamDelta),
    {
        let prompt_tokens = self.encode_chat_prompt(messages, tools, opts)?;
        self.generate_tokens_stream_for_session(session_id, &prompt_tokens, opts, cancel, on_delta)
    }

    /// Runs a full chat turn using the default session ID.
    ///
    /// # Errors
    ///
    /// Propagates template, tokenizer, validation, context-overflow, numerical, or GPU errors.
    pub fn generate_chat_stream<F>(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&StreamDelta),
    {
        let sid = NemotronSessionId::default();
        self.generate_chat_stream_for_session(&sid, messages, tools, opts, cancel, on_delta)
    }

    /// Runs generation directly from pre-tokenized `prompt_tokens` under the default session ID.
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, numerical, or GPU errors.
    pub fn generate_tokens_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        opts: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&StreamDelta),
    {
        let sid = NemotronSessionId::default();
        self.generate_tokens_stream_for_session(&sid, prompt_tokens, opts, cancel, on_delta)
    }

    /// Runs generation from `prompt_tokens` with explicit [`NemotronSessionId`] isolation,
    /// automatic [`NemotronPrefixCache`] lookup/atomic publish, and 8-dimensional lifecycle
    /// closure (`SessionState`).
    ///
    /// # Errors
    ///
    /// Propagates validation, context-overflow, numerical, or GPU errors.
    pub fn generate_tokens_stream_for_session<F>(
        &mut self,
        session_id: &NemotronSessionId,
        prompt_tokens: &[u32],
        opts: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        mut on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(&StreamDelta),
    {
        if prompt_tokens.is_empty() {
            return Err(NemotronError::InvalidArgument(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        let mut sampler = TokenSampler::new(opts.sampling)?;
        let started = Instant::now();

        // Full Lifecycle Closure: recover cleanly if previous turn cancelled or poisoned.
        if self.session_state.needs_reset() {
            self.reset_cache()?;
        }

        // 1. Live same-session strict-prefix continuation?
        let same_session = self.active_session.as_ref() == Some(session_id);
        let live_cached_len = if same_session && self.session_state.is_live_reusable() {
            let committed = self.cache.committed_tokens();
            if !committed.is_empty()
                && committed.len() < prompt_tokens.len()
                && prompt_tokens.starts_with(committed)
            {
                committed.len()
            } else {
                0
            }
        } else {
            0
        };

        // 2. Otherwise consult the immutable LRU prefix snapshot pool (cross-session safe!).
        let cached_len = if live_cached_len > 0 {
            live_cached_len
        } else {
            let dev = Arc::clone(self.engine.device());
            let restored = self.prefix_cache.restore_longest_prefix_gpu(
                dev.as_ref(),
                &self.engine.ops().mamba2,
                prompt_tokens,
                &mut self.cache,
            )?;
            if restored == 0 && self.cache.seq_len() > 0 {
                self.cache.reset(dev.as_ref())?;
            }
            restored
        };
        self.active_session = Some(session_id.clone());
        self.session_state = SessionState::Prefilling;

        let to_prefill = &prompt_tokens[cached_len..];
        // Collect invariant prefix snapshot boundaries strictly before the end of the prompt:
        // 1. First `<|im_end|>` (shared system prompt end)
        // 2. Last `<|im_end|>` (multi-turn conversation history end)
        // 3. Last 256-token-aligned boundary strictly before `len - 32` (enables single-turn
        //    shared-prefix RAG / long-document caching for recurrent Mamba-2 states).
        let im_end_id = self.tokenizer.token_to_id("<|im_end|>").unwrap_or(11);
        let mut turn_boundaries: Vec<usize> = Vec::with_capacity(3);
        if let Some(first) = prompt_tokens
            .iter()
            .position(|&tok| tok == im_end_id)
            .map(|idx| idx + 1)
            .filter(|&b| b >= 16 && b > cached_len && b < prompt_tokens.len())
        {
            turn_boundaries.push(first);
        }
        if let Some(last) = prompt_tokens
            .iter()
            .rposition(|&tok| tok == im_end_id)
            .map(|idx| idx + 1)
            .filter(|&b| b >= 16 && b > cached_len && b < prompt_tokens.len())
            && !turn_boundaries.contains(&last)
        {
            turn_boundaries.push(last);
        }
        if prompt_tokens.len() >= 288 {
            let aligned = ((prompt_tokens.len() - 33) / 256) * 256;
            if aligned >= 256
                && aligned > cached_len
                && aligned < prompt_tokens.len()
                && !turn_boundaries.contains(&aligned)
            {
                turn_boundaries.push(aligned);
            }
        }
        turn_boundaries.sort_unstable();
        let mut next_boundary_idx = 0usize;

        let mut first_logits: Option<Vec<f32>> = None;
        let mut offset = 0usize;
        while offset < to_prefill.len() {
            if is_cancelled(cancel) {
                // Cancel during prefill: invalidate cache immediately; never publish snapshot.
                let dev = Arc::clone(self.engine.device());
                let _ = self.cache.reset(dev.as_ref());
                self.active_session = None;
                self.session_state = SessionState::Cancelled;
                return Ok(GenerationResult {
                    reasoning: String::new(),
                    text: String::new(),
                    tool_calls: Vec::new(),
                    finish_reason: FinishReason::Cancelled,
                    prompt_tokens: prompt_tokens.len(),
                    cached_prompt_tokens: cached_len,
                    completion_tokens: 0,
                    ttft_ms: started.elapsed().as_secs_f64() * 1000.0,
                    decode_tok_s: 0.0,
                });
            }
            let chunk_sz = self.engine.max_chunk();
            let mut end = (offset + chunk_sz).min(to_prefill.len());
            let mut hit_turn_boundary = false;
            if let Some(&b_abs) = turn_boundaries.get(next_boundary_idx) {
                let b_rel = b_abs - cached_len;
                if offset < b_rel && end >= b_rel {
                    end = b_rel;
                    hit_turn_boundary = true;
                }
            }
            let slice = &to_prefill[offset..end];
            let step_res = if end == to_prefill.len() {
                self.engine
                    .forward_last_logits_f32(slice, &mut self.cache)
                    .map(|l| {
                        first_logits = Some(l);
                    })
            } else {
                self.engine.prefill_chunk_no_logits(slice, &mut self.cache)
            };
            if let Err(err) = step_res {
                let dev = Arc::clone(self.engine.device());
                let _ = self.cache.reset(dev.as_ref());
                self.active_session = None;
                self.session_state = SessionState::Poisoned(err.to_string());
                return Err(err);
            }
            if hit_turn_boundary {
                let dev = Arc::clone(self.engine.device());
                let _ = self.prefix_cache.capture_gpu(
                    dev.as_ref(),
                    &self.engine.ops().mamba2,
                    &self.cache,
                );
                next_boundary_idx += 1;
            }
            offset = end;
        }

        // Atomically publish complete prompt prefix snapshot into LRU pool (zero ghost state).
        if prompt_tokens.len() >= 16 && turn_boundaries.is_empty() {
            let dev = Arc::clone(self.engine.device());
            let _ =
                self.prefix_cache
                    .capture_gpu(dev.as_ref(), &self.engine.ops().mamba2, &self.cache);
        }

        self.session_state = SessionState::Decoding;
        let mut parser = NemotronChannelParser::new(opts.enable_thinking);
        let mut stop_filter = StopSequenceFilter::new(opts.stop_sequences.clone());
        let mut loop_breaker = opts
            .enable_loop_breaker
            .then(|| NgramLoopBreaker::new(8, 4));
        let mut decoder = IncrementalDecoder::new(Arc::clone(&self.tokenizer));

        let mut reasoning = String::new();
        let mut text = String::new();
        let mut tool_calls = Vec::new();
        let mut generated_tokens: Vec<u32> = Vec::new();
        let mut finish_reason = FinishReason::Length;

        if opts.max_tokens == 0 {
            self.session_state = SessionState::Idle;
            return Ok(GenerationResult {
                reasoning,
                text,
                tool_calls,
                finish_reason: FinishReason::Length,
                prompt_tokens: prompt_tokens.len(),
                cached_prompt_tokens: cached_len,
                completion_tokens: 0,
                ttft_ms: started.elapsed().as_secs_f64() * 1000.0,
                decode_tok_s: 0.0,
            });
        }

        let next_tok = {
            let mut logits = first_logits.ok_or_else(|| {
                NemotronError::InvalidArgument("missing prefill logits".to_owned())
            })?;
            match sampler.sample(&mut logits, &generated_tokens) {
                Ok(t) => t,
                Err(err) => {
                    let dev = Arc::clone(self.engine.device());
                    let _ = self.cache.reset(dev.as_ref());
                    self.active_session = None;
                    self.session_state = SessionState::Poisoned(err.to_string());
                    return Err(err);
                }
            }
        };
        let ttft_ms = started.elapsed().as_secs_f64() * 1000.0;
        let decode_start = Instant::now();
        let pure_greedy = opts.sampling.is_pure_greedy();
        let gpu_topk_k = opts.sampling.gpu_topk_k();
        let spec_eligible = opts.enable_speculative && (pure_greedy || gpu_topk_k.is_some());
        let mut drafter = NgramSpecDrafter::default();
        let mut full_history: Vec<u32> = if spec_eligible {
            let mut h = Vec::with_capacity(prompt_tokens.len() + opts.max_tokens.min(4096));
            h.extend_from_slice(prompt_tokens);
            h
        } else {
            Vec::new()
        };
        let mut pending_batch: std::collections::VecDeque<u32> =
            std::collections::VecDeque::with_capacity(4);
        pending_batch.push_back(next_tok);
        let mut early_draft_stop = false;

        while let Some(cur_tok) = pending_batch.pop_front() {
            if is_cancelled(cancel) {
                finish_reason = FinishReason::Cancelled;
                if !pending_batch.is_empty() {
                    early_draft_stop = true;
                }
                break;
            }
            if self.eos_token_ids.contains(&cur_tok) {
                finish_reason = if tool_calls.is_empty() {
                    FinishReason::Stop
                } else {
                    FinishReason::ToolCalls
                };
                if !pending_batch.is_empty() {
                    early_draft_stop = true;
                }
                break;
            }

            generated_tokens.push(cur_tok);
            if spec_eligible {
                full_history.push(cur_tok);
            }
            let piece = decoder.push(cur_tok)?;
            if !piece.is_empty() {
                let (safe, hit_stop) = stop_filter.push(&piece);
                if !safe.is_empty() {
                    emit_deltas(
                        &mut parser,
                        &safe,
                        &mut reasoning,
                        &mut text,
                        &mut tool_calls,
                        &mut on_delta,
                    );
                }
                if hit_stop {
                    finish_reason = FinishReason::StopSequence;
                    if !pending_batch.is_empty() {
                        early_draft_stop = true;
                    }
                    break;
                }
            }

            if let Some(ref mut lb) = loop_breaker
                && lb.push(cur_tok)
            {
                finish_reason = FinishReason::RepetitionLoop;
                if !pending_batch.is_empty() {
                    early_draft_stop = true;
                }
                break;
            }

            if generated_tokens.len() >= opts.max_tokens {
                finish_reason = FinishReason::Length;
                if !pending_batch.is_empty() {
                    early_draft_stop = true;
                }
                break;
            }

            // Still draining already-verified tokens from the previous speculative pass?
            if !pending_batch.is_empty() {
                continue;
            }

            if self.cache.seq_len() >= self.cache.max_context() {
                finish_reason = FinishReason::Length;
                break;
            }

            // Try zero-extra-weight N-gram speculative verification when eligible and a draft
            // matches recent history (`1..=3` drafts verified in one `M = 2..=4` pass).
            let rem_tokens = opts.max_tokens.saturating_sub(generated_tokens.len());
            let rem_ctx = self
                .cache
                .max_context()
                .saturating_sub(self.cache.seq_len() + 1);
            let draft_limit = rem_tokens.saturating_sub(1).min(rem_ctx);
            let drafts = if spec_eligible && draft_limit > 0 {
                drafter.propose(&full_history, draft_limit)
            } else {
                Vec::new()
            };

            if !drafts.is_empty() {
                if self.spec_stage.is_none() {
                    match self.engine.new_speculative_stage() {
                        Ok(st) => self.spec_stage = Some(st),
                        Err(err) => {
                            let dev = Arc::clone(self.engine.device());
                            let _ = self.cache.reset(dev.as_ref());
                            self.active_session = None;
                            self.session_state = SessionState::Poisoned(err.to_string());
                            return Err(err);
                        }
                    }
                }
                let Some(stage) = self.spec_stage.as_ref() else {
                    continue;
                };
                let top_k_req = gpu_topk_k.unwrap_or(1);
                match self.engine.verify_speculative_step(
                    cur_tok,
                    &drafts,
                    &mut self.cache,
                    stage,
                    top_k_req,
                    pure_greedy,
                    &mut sampler,
                ) {
                    Ok(outcome) => {
                        drafter.record_outcome(drafts.len(), outcome.accepted_drafts);
                        for tok in outcome.emitted_tokens {
                            pending_batch.push_back(tok);
                        }
                        continue;
                    }
                    Err(err) => {
                        let dev = Arc::clone(self.engine.device());
                        let _ = self.cache.reset(dev.as_ref());
                        self.active_session = None;
                        self.session_state = SessionState::Poisoned(err.to_string());
                        return Err(err);
                    }
                }
            }

            let step_tok = if pure_greedy {
                self.engine.decode_greedy_step(cur_tok, &mut self.cache)
            } else if let Some(k) = gpu_topk_k {
                self.engine
                    .decode_topk_step(cur_tok, &mut self.cache, k)
                    .and_then(|(ids, vals)| sampler.sample_gpu_topk(&ids, &vals))
            } else {
                self.engine
                    .forward_last_logits_f32(&[cur_tok], &mut self.cache)
                    .and_then(|mut logits| sampler.sample(&mut logits, &generated_tokens))
            };
            match step_tok {
                Ok(tok) => pending_batch.push_back(tok),
                Err(err) => {
                    let dev = Arc::clone(self.engine.device());
                    let _ = self.cache.reset(dev.as_ref());
                    self.active_session = None;
                    self.session_state = SessionState::Poisoned(err.to_string());
                    return Err(err);
                }
            }
        }

        // If an intermediate accepted draft token triggered EOS/stop/limit, detach live session so
        // the next turn restores the exact immutable PrefixCache snapshot (zero ghost tokens).
        if early_draft_stop {
            self.active_session = None;
        }

        // Flush remaining UTF-8, stop-filter, and channel parser buffers.
        let tail_utf8 = decoder.flush()?;
        if !tail_utf8.is_empty() {
            let (safe, _) = stop_filter.push(&tail_utf8);
            if !safe.is_empty() {
                emit_deltas(
                    &mut parser,
                    &safe,
                    &mut reasoning,
                    &mut text,
                    &mut tool_calls,
                    &mut on_delta,
                );
            }
        }
        let tail_stop = stop_filter.finish();
        if !tail_stop.is_empty() {
            emit_deltas(
                &mut parser,
                &tail_stop,
                &mut reasoning,
                &mut text,
                &mut tool_calls,
                &mut on_delta,
            );
        }
        for d in parser.finish() {
            record_delta(&d, &mut reasoning, &mut text, &mut tool_calls);
            on_delta(&d);
        }

        if finish_reason == FinishReason::Stop && !tool_calls.is_empty() {
            finish_reason = FinishReason::ToolCalls;
        }

        // Finalize lifecycle state: cancel resets live cache; clean completion returns to Idle.
        if finish_reason == FinishReason::Cancelled {
            let dev = Arc::clone(self.engine.device());
            let _ = self.cache.reset(dev.as_ref());
            self.active_session = None;
            self.session_state = SessionState::Cancelled;
        } else {
            self.session_state = SessionState::Idle;
        }

        let decode_secs = decode_start.elapsed().as_secs_f64();
        let decode_toks = generated_tokens.len().saturating_sub(1);
        let decode_tok_s = if decode_toks > 0 && decode_secs > 0.0 {
            decode_toks as f64 / decode_secs
        } else {
            0.0
        };

        Ok(GenerationResult {
            reasoning,
            text,
            tool_calls,
            finish_reason,
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: cached_len,
            completion_tokens: generated_tokens.len(),
            ttft_ms,
            decode_tok_s,
        })
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

fn emit_deltas<F: FnMut(&StreamDelta)>(
    parser: &mut NemotronChannelParser,
    chunk: &str,
    reasoning: &mut String,
    text: &mut String,
    tool_calls: &mut Vec<ToolCallRecord>,
    on_delta: &mut F,
) {
    for d in parser.push(chunk) {
        record_delta(&d, reasoning, text, tool_calls);
        on_delta(&d);
    }
}

fn record_delta(
    delta: &StreamDelta,
    reasoning: &mut String,
    text: &mut String,
    tool_calls: &mut Vec<ToolCallRecord>,
) {
    match delta {
        StreamDelta::Reasoning(s) => reasoning.push_str(s),
        StreamDelta::Text(s) => text.push_str(s),
        StreamDelta::ToolCall(tc) => tool_calls.push(tc.clone()),
    }
}
