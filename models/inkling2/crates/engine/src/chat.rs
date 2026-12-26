//! High-level conversational inference engine (`Inkling2ChatModel`) with `SessionId` isolation,
//! SConv-bound prefix caching, chunked prefill, `thinking_budget` enforcement, n-gram loop
//! breaking, and cooperative cancellation (`clade:PLAN-121` Phase 3.3, `clade:DES-525` §4.4).

use std::{
    collections::HashSet,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_core::Backend;
use tokenizers::Tokenizer;
use uuid::Uuid;

use crate::{
    cache::{KvPrecision, LoopedStateCache},
    error::{Inkling2Error, Result},
    kernels::Inkling2Backend,
    model::Inkling2Model,
    mtp::{Inkling2MtpHead, MAX_SAFE_DRAFT_TOKENS, verify_and_commit_speculative_step},
    protocol::{
        CTRL_IM_END, CTRL_TEXT, ChannelParser, ChatMessage, FinishReason, GenerationOptions,
        GenerationResult, NgramLoopBreaker, ParserChannel, ReasoningEffort, StopSequenceFilter,
        StreamDelta, ToolCallRecord, ToolDefinition, render_chat_prompt,
    },
    requant::RequantConfig,
};

/// Chunk size for long prefills so cancellation and SWA ring bounds stay responsive.
pub const PREFILL_CHUNK_SIZE: usize = 512;

/// Unique conversation session identifier binding prefix-cache reuse strictly to one session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionId(pub Uuid);

impl SessionId {
    /// Generates a fresh random session ID.
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for SessionId {
    fn default() -> Self {
        Self::new()
    }
}

/// Prefix cache metadata bound strictly to the active [`LoopedStateCache`] snapshot
/// (`clade:DES-525` §4.4 item 6: prefix reuse is ONLY permitted when both token prefix + request
/// metadata hash AND the exact SConv rolling snapshot match).
#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixCacheState {
    session_id: SessionId,
    key_hash: [u8; 32],
    prefix_tokens: Vec<u32>,
    has_sconv_snapshot: bool,
}

fn compute_prefix_hash(tokens: &[u32], effort: ReasoningEffort, canonical_tools: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(effort.as_str().as_bytes());
    h.update(b"\0");
    h.update(canonical_tools.as_bytes());
    h.update(b"\0");
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Complete Inkling-2 chat & completion engine combining weights, tokenizer, paged/ring KV +
/// SConv cache, prefix snapshot cache, and channel decoding.
#[derive(Debug)]
pub struct Inkling2ChatModel<B: Backend> {
    model: Inkling2Model<B>,
    tokenizer: Arc<Tokenizer>,
    cache: LoopedStateCache<B>,
    mtp: Option<Inkling2MtpHead<B>>,
    prefix_cache: Option<PrefixCacheState>,
    eos_token_ids: Vec<u32>,
    ctrl_text_token_ids: Vec<u32>,
}

impl<B: Inkling2Backend> Inkling2ChatModel<B> {
    /// Loads an official `Inkling-2` checkpoint + `tokenizer.json` and allocates its KV/SConv
    /// cache with the requested `max_context` and `precision`.
    ///
    /// # Errors
    ///
    /// Propagates model loading, tokenizer loading, or GPU cache allocation errors.
    pub fn load_from_dir(
        dev: Arc<B>,
        dir: &Path,
        max_context: usize,
        precision: KvPrecision,
    ) -> Result<Self> {
        Self::load_with_options(dev, dir, max_context, precision, None, true)
    }

    /// Loads an `Inkling-2` checkpoint with explicit optional on-the-fly [`RequantConfig`] and
    /// native 3-layer MTP speculative decoding (`mtp.safetensors`) toggle.
    ///
    /// # Errors
    ///
    /// Propagates model loading, requantization, MTP loading, tokenizer loading, or GPU allocation
    /// errors.
    pub fn load_with_options(
        dev: Arc<B>,
        dir: &Path,
        max_context: usize,
        precision: KvPrecision,
        requant: Option<RequantConfig>,
        enable_mtp: bool,
    ) -> Result<Self> {
        let model = match requant {
            Some(rcfg) => Inkling2Model::load_requantized(Arc::clone(&dev), dir, rcfg)?,
            None => Inkling2Model::load_official(Arc::clone(&dev), dir)?,
        };
        let mtp = if enable_mtp
            && dir.join("mtp.safetensors").is_file()
            && let Some(ref mtp_cfg) = model.config().mtp_config
        {
            Some(Inkling2MtpHead::load_from_dir(
                dev.as_ref(),
                dir,
                &model.config().text_config,
                mtp_cfg,
            )?)
        } else {
            None
        };
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            Inkling2Error::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;
        let mut chat = Self::from_parts(model, tokenizer, max_context, precision)?;
        chat.mtp = mtp;
        Ok(chat)
    }
}

impl<B: Backend> Inkling2ChatModel<B> {
    /// Constructs a chat engine from pre-loaded [`Inkling2Model`] and [`Tokenizer`].
    ///
    /// # Errors
    ///
    /// Propagates GPU cache allocation errors.
    pub fn from_parts(
        model: Inkling2Model<B>,
        tokenizer: Tokenizer,
        max_context: usize,
        precision: KvPrecision,
    ) -> Result<Self> {
        let capped = max_context.min(model.config().text_config.model_max_length);
        let cache = model.alloc_cache_with_precision(capped, precision)?;

        let mut eos_token_ids = vec![model.config().eos_token_id];
        if let Some(im_end) = tokenizer.token_to_id(CTRL_IM_END)
            && !eos_token_ids.contains(&im_end)
        {
            eos_token_ids.push(im_end);
        }
        let ctrl_text_token_ids = if let Some(id) = tokenizer.token_to_id(CTRL_TEXT) {
            vec![id]
        } else {
            tokenizer
                .encode(CTRL_TEXT, false)
                .map(|enc| enc.get_ids().to_vec())
                .unwrap_or_default()
        };

        Ok(Self {
            model,
            tokenizer: Arc::new(tokenizer),
            cache,
            mtp: None,
            prefix_cache: None,
            eos_token_ids,
            ctrl_text_token_ids,
        })
    }

    /// Attaches a pre-loaded native 3-layer [`Inkling2MtpHead`] for greedy speculative decoding.
    #[must_use]
    pub fn with_mtp(mut self, mtp: Inkling2MtpHead<B>) -> Self {
        self.mtp = Some(mtp);
        self
    }

    /// Returns `true` when native 3-layer MTP speculative decoding is attached.
    #[inline]
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Reference to the underlying GPU model.
    #[inline]
    #[must_use]
    pub const fn model(&self) -> &Inkling2Model<B> {
        &self.model
    }

    /// Returns a lock-free shared handle to the immutable [`Tokenizer`] (used for concurrent
    /// `/v1/messages/count_tokens` without blocking on GPU inference).
    #[must_use]
    pub fn tokenizer(&self) -> Arc<Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// Total GPU-resident bytes (weights + optional MTP head + active KV/SConv pools).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.model
            .resident_weight_bytes()
            .saturating_add(self.mtp.as_ref().map_or(0, Inkling2MtpHead::resident_bytes))
            .saturating_add(self.cache.memory_bytes())
    }

    /// Counts tokens for a rendered chat conversation without running GPU inference.
    ///
    /// # Errors
    ///
    /// Propagates template validation or tokenizer errors.
    pub fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        effort: ReasoningEffort,
    ) -> Result<usize> {
        count_chat_tokens_with_tokenizer(&self.tokenizer, messages, tools, effort)
    }

    /// Generates a chat reply with streaming [`StreamDelta`] callbacks, `thinking_budget`,
    /// n-gram loop breaking, `SessionId` prefix caching, and cooperative cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::Cancelled`] on cancellation, [`Inkling2Error::InvalidArgs`] on
    /// invalid options/length, or propagates tokenizer/GPU errors.
    pub fn generate_chat<F>(
        &mut self,
        session_id: SessionId,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        opts: &GenerationOptions,
        cancel: &AtomicBool,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta),
    {
        opts.validate()?;
        let effective_effort = if opts.effective_thinking_budget() == Some(0) {
            ReasoningEffort::None
        } else {
            opts.reasoning_effort
        };
        let (prompt, canonical_tools) = render_chat_prompt(messages, tools, effective_effort)?;
        let initial_channel = if effective_effort == ReasoningEffort::None {
            ParserChannel::Text
        } else {
            ParserChannel::Thinking
        };
        self.generate_prompt_inner(
            session_id,
            &prompt,
            &canonical_tools,
            effective_effort,
            initial_channel,
            opts,
            cancel,
            on_delta,
        )
    }

    /// Generates a raw text completion (no chat template wrapping).
    ///
    /// # Errors
    ///
    /// Same error contract as [`Self::generate_chat`].
    pub fn generate_completion<F>(
        &mut self,
        session_id: SessionId,
        prompt: &str,
        opts: &GenerationOptions,
        cancel: &AtomicBool,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta),
    {
        opts.validate()?;
        if prompt.is_empty() {
            return Err(Inkling2Error::InvalidArgs(
                "completion prompt must be non-empty".to_owned(),
            ));
        }
        self.generate_prompt_inner(
            session_id,
            prompt,
            "",
            ReasoningEffort::None,
            ParserChannel::Text,
            opts,
            cancel,
            on_delta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_prompt_inner<F>(
        &mut self,
        session_id: SessionId,
        prompt: &str,
        canonical_tools: &str,
        effective_effort: ReasoningEffort,
        initial_channel: ParserChannel,
        opts: &GenerationOptions,
        cancel: &AtomicBool,
        mut on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta),
    {
        if cancel.load(Ordering::Acquire) {
            return Err(Inkling2Error::Cancelled);
        }
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
        if prompt_ids.is_empty() {
            return Err(Inkling2Error::InvalidArgs(
                "encoded prompt produced zero tokens".to_owned(),
            ));
        }
        let prompt_len = prompt_ids.len();
        if prompt_len >= self.cache.max_seq_len() {
            return Err(Inkling2Error::InvalidArgs(format!(
                "prompt length {prompt_len} exceeds cache max_seq_len {}",
                self.cache.max_seq_len()
            )));
        }

        // Prefix cache check: ONLY reuse when same SessionId, exact prefix token + metadata hash,
        // AND the SConv + SWA-ring-safe snapshot rollback succeeds! Otherwise reset cleanly.
        let mut prefix_cache_hit = false;
        let mut prefill_start = 0usize;
        if let Some(ref entry) = self.prefix_cache {
            let cached_len = entry.prefix_tokens.len();
            if entry.session_id == session_id
                && entry.has_sconv_snapshot
                && cached_len > 0
                && cached_len < prompt_len
                && prompt_ids.get(..cached_len) == Some(entry.prefix_tokens.as_slice())
            {
                let req_hash =
                    compute_prefix_hash(&entry.prefix_tokens, effective_effort, canonical_tools);
                if req_hash == entry.key_hash
                    && self
                        .cache
                        .rollback_to_snapshot(self.model.device().as_ref(), self.model.kernels())
                        .is_ok()
                    && self.cache.committed_len() == cached_len
                {
                    prefix_cache_hit = true;
                    prefill_start = cached_len;
                }
            }
        }
        if !prefix_cache_hit {
            self.prefix_cache = None;
            self.cache.reset(self.model.device().as_ref())?;
        }

        // Chunked Prefill with cooperative cancellation checks (capture MTP taps on final chunk)
        let use_mtp = self.mtp.is_some()
            && opts.temperature <= 1e-5
            && (opts.repetition_penalty - 1.0).abs() <= 1e-6
            && opts.effective_thinking_budget().is_none();
        let tap_ids: Vec<usize> = if use_mtp {
            self.mtp
                .as_ref()
                .map(|m| m.config().target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let mut last_logits = Vec::new();
        let mut last_taps = Vec::new();
        let mut pos = prefill_start;
        while pos < prompt_len {
            if cancel.load(Ordering::Acquire) {
                self.prefix_cache = None;
                let _ = self.cache.reset(self.model.device().as_ref());
                return Err(Inkling2Error::Cancelled);
            }
            let chunk_end = (pos + PREFILL_CHUNK_SIZE).min(prompt_len);
            let Some(chunk) = prompt_ids.get(pos..chunk_end) else {
                break;
            };
            let chunk_taps = if chunk_end == prompt_len {
                tap_ids.as_slice()
            } else {
                &[]
            };
            let out = match self.model.forward_tokens_with_taps(
                chunk,
                &mut self.cache,
                false,
                true,
                chunk_taps,
            ) {
                Ok(out) => out,
                Err(err) => {
                    self.prefix_cache = None;
                    return Err(err);
                }
            };
            last_logits = out.logits;
            last_taps = out.mtp_taps;
            pos = chunk_end;
        }

        // Snapshot exact KV length + 48x4 SConv rolling state at end of prompt for future turns.
        // Note: MTP speculative decoding reuses the cache's single checkpoint slot per verify step,
        // so prefix caching is cleared whenever MTP speculative decode executes.
        if !use_mtp
            && self
                .cache
                .snapshot(self.model.device().as_ref(), self.model.kernels())
                .is_ok()
        {
            self.prefix_cache = Some(PrefixCacheState {
                session_id,
                key_hash: compute_prefix_hash(&prompt_ids, effective_effort, canonical_tools),
                prefix_tokens: prompt_ids.clone(),
                has_sconv_snapshot: true,
            });
        } else {
            self.prefix_cache = None;
        }

        // Autoregressive decode loop
        let mut parser = ChannelParser::new(initial_channel);
        let mut stop_filter = StopSequenceFilter::new(opts.stop_sequences.clone());
        let mut decoder = IncrementalDecoder::new();
        let mut loop_breaker = opts.loop_breaker.map(|(n, r)| NgramLoopBreaker::new(n, r));
        let thinking_budget = opts.effective_thinking_budget();
        let mut thinking_tokens = 0usize;
        let mut thinking_forced_closed = false;

        let mut generated_ids: Vec<u32> = Vec::with_capacity(opts.max_tokens.min(4096));
        let mut full_text = String::new();
        let mut full_thinking = String::new();
        let mut tool_calls: Vec<ToolCallRecord> = Vec::new();
        let mut finish_reason = FinishReason::Length;
        let mut rng_state = Uuid::new_v4().as_u128() as u64 | 1;

        let max_gen = opts
            .max_tokens
            .min(self.cache.max_seq_len().saturating_sub(prompt_len));

        if use_mtp
            && let Some(ref mtp) = self.mtp
            && !last_taps.is_empty()
            && max_gen > 0
        {
            let mut next_id =
                sample_next_token(&mut last_logits, &generated_ids, opts, &mut rng_state);
            let mut cur_taps = last_taps;
            while generated_ids.len() < max_gen {
                if cancel.load(Ordering::Acquire) {
                    self.prefix_cache = None;
                    return Err(Inkling2Error::Cancelled);
                }
                if self.eos_token_ids.contains(&next_id) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                let rem_gen = max_gen.saturating_sub(generated_ids.len() + 1);
                let rem_ctx = self
                    .cache
                    .max_seq_len()
                    .saturating_sub(self.cache.committed_len() + 1);
                let num_draft = mtp
                    .config()
                    .block_size
                    .min(MAX_SAFE_DRAFT_TOKENS)
                    .min(rem_gen)
                    .min(rem_ctx);
                let drafts = mtp.draft_tokens(
                    &self.model,
                    &cur_taps,
                    next_id,
                    num_draft,
                    self.cache.committed_len(),
                )?;
                let step = verify_and_commit_speculative_step(
                    &self.model,
                    &mut self.cache,
                    next_id,
                    &drafts,
                    &tap_ids,
                )?;
                let mut stopped = false;
                for &tok in &step.committed_tokens {
                    if self.eos_token_ids.contains(&tok) {
                        finish_reason = FinishReason::Stop;
                        stopped = true;
                        break;
                    }
                    generated_ids.push(tok);
                    if let Some(ref mut lb) = loop_breaker
                        && lb.push(tok)
                    {
                        finish_reason = FinishReason::LoopDetected;
                        stopped = true;
                        break;
                    }
                    let piece = decoder.push(&self.tokenizer, tok)?;
                    if !piece.is_empty()
                        && emit_filtered_deltas(
                            parser.push(&piece),
                            &mut stop_filter,
                            &mut full_text,
                            &mut full_thinking,
                            &mut tool_calls,
                            &mut on_delta,
                        )
                    {
                        finish_reason = FinishReason::Stop;
                        stopped = true;
                        break;
                    }
                    if parser.turn_ended() {
                        finish_reason = FinishReason::Stop;
                        stopped = true;
                        break;
                    }
                    if generated_ids.len() >= max_gen {
                        finish_reason = FinishReason::Length;
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                next_id = step.next_token;
                cur_taps = step.next_taps;
            }
        } else {
            for _step in 0..max_gen {
                if cancel.load(Ordering::Acquire) {
                    self.prefix_cache = None;
                    return Err(Inkling2Error::Cancelled);
                }

                let next_id =
                    sample_next_token(&mut last_logits, &generated_ids, opts, &mut rng_state);

                if self.eos_token_ids.contains(&next_id) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                generated_ids.push(next_id);

                if let Some(ref mut lb) = loop_breaker
                    && lb.push(next_id)
                {
                    finish_reason = FinishReason::LoopDetected;
                    break;
                }

                let piece = decoder.push(&self.tokenizer, next_id)?;
                if parser.channel() == ParserChannel::Thinking {
                    thinking_tokens += 1;
                }
                if !piece.is_empty() {
                    let deltas = parser.push(&piece);
                    if emit_filtered_deltas(
                        deltas,
                        &mut stop_filter,
                        &mut full_text,
                        &mut full_thinking,
                        &mut tool_calls,
                        &mut on_delta,
                    ) {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                }

                if parser.turn_ended() {
                    finish_reason = FinishReason::Stop;
                    break;
                }

                // Thinking budget enforcement: smoothly inject `<|content_text|>` to transition
                // out of thinking into visible text when budget is exhausted.
                if !thinking_forced_closed
                    && parser.channel() == ParserChannel::Thinking
                    && let Some(budget) = thinking_budget
                    && thinking_tokens >= budget
                    && !self.ctrl_text_token_ids.is_empty()
                    && self.cache.committed_len() + 1 + self.ctrl_text_token_ids.len()
                        <= self.cache.max_seq_len()
                {
                    thinking_forced_closed = true;
                    let mut feed = Vec::with_capacity(1 + self.ctrl_text_token_ids.len());
                    feed.push(next_id);
                    feed.extend_from_slice(&self.ctrl_text_token_ids);
                    let out =
                        match self
                            .model
                            .forward_tokens_last_logits(&feed, &mut self.cache, false)
                        {
                            Ok(out) => out,
                            Err(err) => {
                                self.prefix_cache = None;
                                return Err(err);
                            }
                        };
                    last_logits = out.logits;
                    let tail = decoder.flush_pending(&self.tokenizer)?;
                    if !tail.is_empty() {
                        let deltas = parser.push(&tail);
                        if emit_filtered_deltas(
                            deltas,
                            &mut stop_filter,
                            &mut full_text,
                            &mut full_thinking,
                            &mut tool_calls,
                            &mut on_delta,
                        ) {
                            finish_reason = FinishReason::Stop;
                            break;
                        }
                    }
                    if emit_filtered_deltas(
                        parser.push(CTRL_TEXT),
                        &mut stop_filter,
                        &mut full_text,
                        &mut full_thinking,
                        &mut tool_calls,
                        &mut on_delta,
                    ) {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    continue;
                }

                if self.cache.committed_len() >= self.cache.max_seq_len() {
                    finish_reason = FinishReason::Length;
                    break;
                }
                let out =
                    match self
                        .model
                        .forward_tokens_last_logits(&[next_id], &mut self.cache, false)
                    {
                        Ok(out) => out,
                        Err(err) => {
                            self.prefix_cache = None;
                            return Err(err);
                        }
                    };
                last_logits = out.logits;
            }
        }

        if !stop_filter.is_matched() {
            let tail = decoder.flush_pending(&self.tokenizer)?;
            if !tail.is_empty() {
                let _ = emit_filtered_deltas(
                    parser.push(&tail),
                    &mut stop_filter,
                    &mut full_text,
                    &mut full_thinking,
                    &mut tool_calls,
                    &mut on_delta,
                );
            }
            if !stop_filter.is_matched() {
                let _ = emit_filtered_deltas(
                    parser.finish(),
                    &mut stop_filter,
                    &mut full_text,
                    &mut full_thinking,
                    &mut tool_calls,
                    &mut on_delta,
                );
            }
            let remaining = stop_filter.finish();
            if !remaining.is_empty() {
                let d = StreamDelta::Text(remaining);
                record_delta(&d, &mut full_text, &mut full_thinking, &mut tool_calls);
                on_delta(d);
            }
        }
        if !tool_calls.is_empty() && finish_reason == FinishReason::Stop {
            finish_reason = FinishReason::ToolCalls;
        }

        Ok(GenerationResult {
            text: full_text,
            thinking: full_thinking,
            tool_calls,
            prompt_tokens: prompt_len,
            completion_tokens: generated_ids.len(),
            prefix_cache_hit,
            finish_reason,
        })
    }
}

/// Counts tokens for a rendered chat conversation using an immutable shared [`Tokenizer`] without
/// locking GPU model state.
///
/// # Errors
///
/// Propagates template validation or tokenizer errors.
pub fn count_chat_tokens_with_tokenizer(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> Result<usize> {
    let (prompt, _) = render_chat_prompt(messages, tools, effort)?;
    let enc = tokenizer
        .encode(prompt, false)
        .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
    Ok(enc.get_ids().len())
}

/// Incremental UTF-8-safe BPE stream decoder that reassembles multi-byte CJK/emoji characters
/// split across adjacent token IDs without emitting `\u{FFFD}` corruption.
#[derive(Debug, Default)]
struct IncrementalDecoder {
    token_ids: Vec<u32>,
    anchor_tok: usize,
    emitted_from_anchor: usize,
}

impl IncrementalDecoder {
    fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, tokenizer: &Tokenizer, token_id: u32) -> Result<String> {
        self.token_ids.push(token_id);
        let slice = self.token_ids.get(self.anchor_tok..).unwrap_or(&[]);
        let decoded = tokenizer
            .decode(slice, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        let trimmed = decoded.trim_end_matches('\u{FFFD}');
        if trimmed.len() <= self.emitted_from_anchor {
            return Ok(String::new());
        }
        let delta = trimmed
            .get(self.emitted_from_anchor..)
            .unwrap_or("")
            .to_owned();
        self.emitted_from_anchor = trimmed.len();

        // Compact the rolling decode window periodically once completely clean (no trailing FFFD)
        // while keeping the last 2 tokens as BPE context anchor so space/merge prefixes match.
        if trimmed.len() == decoded.len() && slice.len() >= 64 {
            let new_anchor = self.token_ids.len().saturating_sub(2);
            let ctx_slice = self.token_ids.get(new_anchor..).unwrap_or(&[]);
            if let Ok(ctx_text) = tokenizer.decode(ctx_slice, false)
                && !ctx_text.ends_with('\u{FFFD}')
            {
                self.anchor_tok = new_anchor;
                self.emitted_from_anchor = ctx_text.len();
            }
        }
        Ok(delta)
    }

    fn flush_pending(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let slice = self.token_ids.get(self.anchor_tok..).unwrap_or(&[]);
        if slice.is_empty() {
            return Ok(String::new());
        }
        let decoded = tokenizer
            .decode(slice, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        if decoded.len() <= self.emitted_from_anchor {
            return Ok(String::new());
        }
        let delta = decoded
            .get(self.emitted_from_anchor..)
            .unwrap_or("")
            .to_owned();
        self.emitted_from_anchor = decoded.len();
        Ok(delta)
    }
}

fn emit_filtered_deltas<F>(
    deltas: Vec<StreamDelta>,
    stop_filter: &mut StopSequenceFilter,
    text: &mut String,
    thinking: &mut String,
    tool_calls: &mut Vec<ToolCallRecord>,
    on_delta: &mut F,
) -> bool
where
    F: FnMut(StreamDelta),
{
    for d in deltas {
        match d {
            StreamDelta::Text(chunk) => {
                let (safe, matched) = stop_filter.push(&chunk);
                if !safe.is_empty() {
                    let out = StreamDelta::Text(safe);
                    record_delta(&out, text, thinking, tool_calls);
                    on_delta(out);
                }
                if matched {
                    return true;
                }
            }
            other => {
                record_delta(&other, text, thinking, tool_calls);
                on_delta(other);
            }
        }
    }
    false
}

fn record_delta(
    delta: &StreamDelta,
    text: &mut String,
    thinking: &mut String,
    tool_calls: &mut Vec<ToolCallRecord>,
) {
    match delta {
        StreamDelta::Thinking(s) => thinking.push_str(s),
        StreamDelta::Text(s) => text.push_str(s),
        StreamDelta::ToolCall(tc) => tool_calls.push(tc.clone()),
    }
}

fn sample_next_token(
    logits: &mut [f32],
    recent_tokens: &[u32],
    opts: &GenerationOptions,
    rng_state: &mut u64,
) -> u32 {
    if (opts.repetition_penalty - 1.0).abs() > 1e-6 {
        let window_start = recent_tokens.len().saturating_sub(64);
        if let Some(recent) = recent_tokens.get(window_start..) {
            let mut seen: HashSet<u32> = HashSet::with_capacity(recent.len());
            for &tok in recent {
                if seen.insert(tok)
                    && let Some(v) = logits.get_mut(tok as usize)
                {
                    if *v > 0.0 {
                        *v /= opts.repetition_penalty;
                    } else {
                        *v *= opts.repetition_penalty;
                    }
                }
            }
        }
    }

    if opts.temperature <= 1e-5 {
        return logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as u32);
    }

    let inv_t = 1.0_f32 / opts.temperature;
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }

    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if opts.top_k > 0 && pairs.len() > opts.top_k {
        pairs.truncate(opts.top_k);
    }

    let max_l = pairs.first().map_or(0.0, |p| p.1);
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f32;
    for (id, l) in pairs {
        let p = (l - max_l).exp();
        sum += p;
        probs.push((id, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return probs.first().map_or(0, |p| p.0);
    }
    let inv_sum = 1.0_f32 / sum;
    let mut cum = 0.0_f32;
    let mut keep = 0usize;
    for (_, p) in &mut probs {
        *p *= inv_sum;
        cum += *p;
        keep += 1;
        if cum >= opts.top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));

    // Advance xorshift64*
    let mut x = *rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)) * cum;

    let mut acc = 0.0_f32;
    for (id, p) in &probs {
        acc += *p;
        if acc >= u {
            return *id;
        }
    }
    probs.last().map_or(0, |p| p.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reassemble_split_multibyte_utf8_cjk_and_emoji_in_incremental_decoder() {
        // Construct a minimal byte-level BPE tokenizer whose vocab has raw UTF-8 byte pieces for
        // "中" (E4 B8 AD) and "🎉" (F0 9F 8E 89) using GPT-2 byte-level alphabet.
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "ä": 0,
                    "¸": 1,
                    "Ń": 2,
                    "ð": 3,
                    "Ł": 4,
                    "İ": 5,
                    "ī": 6
                },
                "merges": []
            }
        }"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes()).expect("byte-level tokenizer");
        let enc = tok.encode("中🎉", false).expect("encode");
        assert!(
            enc.get_ids().len() >= 7,
            "expected multi-token UTF-8 byte split, got {:?}",
            enc.get_ids()
        );

        let mut dec = IncrementalDecoder::new();
        let mut assembled = String::new();
        for &id in enc.get_ids() {
            let chunk = dec.push(&tok, id).expect("push");
            assert!(
                !chunk.contains('\u{FFFD}'),
                "incremental decoder must never emit U+FFFD for partial UTF-8 bytes"
            );
            assembled.push_str(&chunk);
        }
        assembled.push_str(&dec.flush_pending(&tok).expect("flush"));
        assert_eq!(assembled, "中🎉");
    }

    #[test]
    fn test_should_dedup_repetition_penalty_and_ignore_nan_in_greedy_sampling() {
        let opts = GenerationOptions {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        };

        let mut logits = [10.0_f32, 6.0_f32, f32::NAN, f32::INFINITY];
        let mut rng = 1_u64;
        // Token 0 appears 5 times; deduped penalty divides 10.0 once -> 5.0 < 6.0, so token 1 wins
        // (while NaN and +Inf are ignored).
        let picked = sample_next_token(&mut logits, &[0, 0, 0, 0, 0], &opts, &mut rng);
        assert_eq!(picked, 1);
        assert!((logits[0] - 5.0).abs() < 1e-6);
    }
}
