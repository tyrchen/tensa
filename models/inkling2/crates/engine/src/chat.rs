//! High-level conversational inference engine (`Inkling2ChatModel`) with `SessionId` isolation,
//! SConv-bound prefix caching, chunked prefill, `thinking_budget` enforcement, n-gram loop
//! breaking, and cooperative cancellation (`clade:PLAN-121` Phase 3.3, `clade:DES-525` §4.4).

use std::{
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
    protocol::{
        CTRL_IM_END, CTRL_TEXT, ChannelParser, ChatMessage, FinishReason, GenerationOptions,
        GenerationResult, NgramLoopBreaker, ParserChannel, ReasoningEffort, StreamDelta,
        ToolCallRecord, ToolDefinition, render_chat_prompt,
    },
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
    tokenizer: Tokenizer,
    cache: LoopedStateCache<B>,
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
        let model = Inkling2Model::load_official(dev, dir)?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            Inkling2Error::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;
        Self::from_parts(model, tokenizer, max_context, precision)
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
            tokenizer,
            cache,
            prefix_cache: None,
            eos_token_ids,
            ctrl_text_token_ids,
        })
    }

    /// Reference to the underlying GPU model.
    #[inline]
    #[must_use]
    pub const fn model(&self) -> &Inkling2Model<B> {
        &self.model
    }

    /// Total GPU-resident bytes (weights + active KV/SConv pools).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.model
            .resident_weight_bytes()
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
        let (prompt, _) = render_chat_prompt(messages, tools, effort)?;
        let enc = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().len())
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
        let (prompt, canonical_tools) = render_chat_prompt(messages, tools, opts.reasoning_effort)?;
        let initial_channel = if opts.reasoning_effort == ReasoningEffort::None {
            ParserChannel::Text
        } else {
            ParserChannel::Thinking
        };
        self.generate_prompt_inner(
            session_id,
            &prompt,
            &canonical_tools,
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
        // AND the SConv snapshot is valid! Otherwise reset cleanly.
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
                let req_hash = compute_prefix_hash(
                    &entry.prefix_tokens,
                    opts.reasoning_effort,
                    canonical_tools,
                );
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

        // Chunked Prefill with cooperative cancellation checks
        let mut last_logits = Vec::new();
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
            let out = self
                .model
                .forward_tokens_last_logits(chunk, &mut self.cache, false)?;
            last_logits = out.logits;
            pos = chunk_end;
        }

        // Snapshot exact KV length + 48x4 SConv rolling state at end of prompt for future turns
        if self
            .cache
            .snapshot(self.model.device().as_ref(), self.model.kernels())
            .is_ok()
        {
            self.prefix_cache = Some(PrefixCacheState {
                session_id,
                key_hash: compute_prefix_hash(&prompt_ids, opts.reasoning_effort, canonical_tools),
                prefix_tokens: prompt_ids.clone(),
                has_sconv_snapshot: true,
            });
        }

        // Autoregressive decode loop
        let mut parser = ChannelParser::new(initial_channel);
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

        for _step in 0..max_gen {
            if cancel.load(Ordering::Acquire) {
                return Err(Inkling2Error::Cancelled);
            }

            let next_id = sample_next_token(&mut last_logits, &generated_ids, opts, &mut rng_state);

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

            let piece = self
                .tokenizer
                .decode(&[next_id], false)
                .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;

            let deltas = parser.push(&piece);
            if parser.channel() == ParserChannel::Thinking {
                thinking_tokens += 1;
            }
            for d in deltas {
                record_delta(&d, &mut full_text, &mut full_thinking, &mut tool_calls);
                on_delta(d);
            }

            if parser.turn_ended() {
                finish_reason = FinishReason::Stop;
                break;
            }

            if !opts.stop_sequences.is_empty()
                && opts
                    .stop_sequences
                    .iter()
                    .any(|s| full_text.ends_with(s.as_str()))
            {
                finish_reason = FinishReason::Stop;
                break;
            }

            // Thinking budget enforcement: smoothly inject `<|content_text|>` to transition out
            // of thinking into visible text when budget is exhausted.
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
                let out = self
                    .model
                    .forward_tokens_last_logits(&feed, &mut self.cache, false)?;
                last_logits = out.logits;
                for d in parser.push(CTRL_TEXT) {
                    record_delta(&d, &mut full_text, &mut full_thinking, &mut tool_calls);
                    on_delta(d);
                }
                continue;
            }

            if self.cache.committed_len() >= self.cache.max_seq_len() {
                finish_reason = FinishReason::Length;
                break;
            }
            let out = self
                .model
                .forward_tokens_last_logits(&[next_id], &mut self.cache, false)?;
            last_logits = out.logits;
        }

        for d in parser.finish() {
            record_delta(&d, &mut full_text, &mut full_thinking, &mut tool_calls);
            on_delta(d);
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
            for &tok in recent {
                if let Some(v) = logits.get_mut(tok as usize) {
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
