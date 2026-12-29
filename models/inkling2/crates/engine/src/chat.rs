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
    chat_helpers::{IncrementalDecoder, emit_filtered_deltas, record_delta, sample_next_token},
    chat_multimodal::{assemble_multimodal_prompt, slice_chunk_image_spans},
    config::Inkling2VisionConfig,
    error::{Inkling2Error, Result},
    kernels::Inkling2Backend,
    model::Inkling2Model,
    mtp::{Inkling2MtpHead, MAX_SAFE_DRAFT_TOKENS, verify_and_commit_speculative_step_sampled},
    protocol::{
        CTRL_END_MESSAGE, CTRL_END_SAMPLING, CTRL_IMAGE, CTRL_MSG_MODEL, CTRL_TEXT, ChannelParser,
        ChatMessage, FinishReason, GenerationOptions, GenerationResult, NgramLoopBreaker,
        ParserChannel, ReasoningEffort, StopSequenceFilter, StreamDelta, ToolCallRecord,
        ToolDefinition, render_chat_prompt,
    },
    requant::RequantConfig,
    vision::{Inkling2VisionTower, repo_has_vision_weights},
    vision_decode::inspect_inline_image_vision_tokens,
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

/// Complete Inkling-2 chat & completion engine combining weights, optional multimodal vision
/// tower, optional native MTP head, tokenizer, paged/ring KV + SConv cache, prefix snapshot
/// cache, and channel decoding.
#[derive(Debug)]
pub struct Inkling2ChatModel<B: Backend> {
    model: Inkling2Model<B>,
    tokenizer: Arc<Tokenizer>,
    cache: LoopedStateCache<B>,
    mtp: Option<Inkling2MtpHead<B>>,
    vision: Option<Inkling2VisionTower<B>>,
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
        Self::load_with_full_options(dev, dir, max_context, precision, None, true, true)
    }

    /// Loads an `Inkling-2` checkpoint with explicit optional on-the-fly [`RequantConfig`] and
    /// native 3-layer MTP speculative decoding (`mtp.safetensors`) toggle (vision enabled by
    /// default when `vision_config` and `model.visual.*` weights exist).
    ///
    /// # Errors
    ///
    /// Propagates model loading, requantization, MTP/vision loading, tokenizer loading, or GPU
    /// allocation errors.
    pub fn load_with_options(
        dev: Arc<B>,
        dir: &Path,
        max_context: usize,
        precision: KvPrecision,
        requant: Option<RequantConfig>,
        enable_mtp: bool,
    ) -> Result<Self> {
        Self::load_with_full_options(dev, dir, max_context, precision, requant, enable_mtp, true)
    }

    /// Loads an `Inkling-2` checkpoint with explicit toggles for MoE requantization, native MTP
    /// speculative decoding, and the multimodal `model.visual.*` ViT vision tower.
    ///
    /// # Errors
    ///
    /// Propagates model loading, requantization, MTP/vision loading, tokenizer loading, or GPU
    /// allocation errors.
    pub fn load_with_full_options(
        dev: Arc<B>,
        dir: &Path,
        max_context: usize,
        precision: KvPrecision,
        requant: Option<RequantConfig>,
        enable_mtp: bool,
        enable_vision: bool,
    ) -> Result<Self> {
        let model = match requant {
            Some(rcfg) => Inkling2Model::load_requantized(Arc::clone(&dev), dir, rcfg)?,
            None => Inkling2Model::load_official(Arc::clone(&dev), dir)?,
        };
        let mtp = if enable_mtp
            && dir.join("mtp.safetensors").is_file()
            && model.config().mtp_config.is_some()
        {
            match Inkling2MtpHead::load_for_model(dev.as_ref(), &model, dir, max_context) {
                Ok(head) => {
                    tracing::info!(
                        official_dflare = head.is_official_dflare(),
                        resident_mib = head.resident_bytes() / (1024 * 1024),
                        "loaded native Inkling-2 MTP speculative draft head"
                    );
                    Some(head)
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "skipping optional mtp.safetensors (unsupported schema variant); \
                         continuing with standard autoregressive decoding"
                    );
                    None
                }
            }
        } else {
            None
        };
        let vision = if enable_vision && let Some(ref vcfg) = model.config().vision_config {
            let sidecar = dir.join("vision.safetensors");
            if sidecar.is_file() {
                Some(Inkling2VisionTower::load_from_file(
                    Arc::clone(&dev),
                    &sidecar,
                    &model.config().text_config,
                    vcfg,
                )?)
            } else {
                let repo = tensa_core::SafetensorsRepo::open(dir)?;
                if repo_has_vision_weights(&repo) {
                    Some(Inkling2VisionTower::load_from_repo(
                        Arc::clone(&dev),
                        &repo,
                        &model.config().text_config,
                        vcfg,
                    )?)
                } else {
                    None
                }
            }
        } else {
            None
        };
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            Inkling2Error::Tokenizer(format!("failed to load {}: {e}", tok_path.display()))
        })?;
        let mut chat = Self::from_parts(model, tokenizer, max_context, precision)?;
        chat.mtp = mtp;
        chat.vision = vision;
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
        if let Some(end_sampling) = tokenizer.token_to_id(CTRL_END_SAMPLING)
            && !eos_token_ids.contains(&end_sampling)
        {
            eos_token_ids.push(end_sampling);
        }
        let ctrl_text_token_ids = match (
            tokenizer.token_to_id(CTRL_END_MESSAGE),
            tokenizer.token_to_id(CTRL_MSG_MODEL),
            tokenizer.token_to_id(CTRL_TEXT),
        ) {
            (Some(end_id), Some(model_id), Some(text_id)) => vec![end_id, model_id, text_id],
            (_, _, Some(text_id)) => vec![text_id],
            _ => tokenizer
                .encode(CTRL_TEXT, false)
                .map(|enc| enc.get_ids().to_vec())
                .unwrap_or_default(),
        };

        Ok(Self {
            model,
            tokenizer: Arc::new(tokenizer),
            cache,
            mtp: None,
            vision: None,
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

    /// Attaches a pre-loaded multimodal [`Inkling2VisionTower`] for inline image chat turns.
    #[must_use]
    pub fn with_vision(mut self, vision: Inkling2VisionTower<B>) -> Self {
        self.vision = Some(vision);
        self
    }

    /// Returns `true` when native 3-layer MTP speculative decoding is attached.
    #[inline]
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Returns `true` when the multimodal ViT vision tower is attached.
    #[inline]
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Returns the loaded vision tower configuration when multimodal vision is active.
    #[inline]
    #[must_use]
    pub fn vision_config(&self) -> Option<&Inkling2VisionConfig> {
        self.vision.as_ref().map(Inkling2VisionTower::config)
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

    /// Total GPU-resident bytes (weights + optional MTP + optional vision tower + KV/SConv pools).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.model
            .resident_weight_bytes()
            .saturating_add(self.mtp.as_ref().map_or(0, Inkling2MtpHead::resident_bytes))
            .saturating_add(
                self.vision
                    .as_ref()
                    .map_or(0, Inkling2VisionTower::resident_bytes),
            )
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
        count_chat_tokens_with_vision(
            &self.tokenizer,
            self.vision_config(),
            messages,
            tools,
            effort,
        )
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
        let raw_images: Vec<&str> = messages
            .iter()
            .flat_map(|m| m.images.iter().map(String::as_str))
            .collect();
        let initial_channel = if effective_effort == ReasoningEffort::None {
            ParserChannel::Text
        } else {
            ParserChannel::Thinking
        };
        self.generate_prompt_inner(
            session_id,
            &prompt,
            &raw_images,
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
            &[],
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
        raw_images: &[&str],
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
        let has_images = !raw_images.is_empty();
        let (prompt_ids, image_spans) = if has_images {
            let Some(ref vision) = self.vision else {
                return Err(Inkling2Error::InvalidArgs(
                    "multimodal image inputs require a loaded Inkling-2 vision tower".to_owned(),
                ));
            };
            assemble_multimodal_prompt(
                prompt,
                raw_images,
                vision,
                &self.tokenizer,
                self.model.config().image_token_id,
                self.model.config().text_config.vocab_size,
                cancel,
            )?
        } else {
            let encoding = self
                .tokenizer
                .encode(prompt, false)
                .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
            (encoding.get_ids().to_vec(), Vec::new())
        };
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

        // Prefix cache check: ONLY reuse for text-only turns when same SessionId, exact prefix
        // token + metadata hash, AND the SConv + SWA-ring-safe snapshot rollback succeeds.
        let mut prefix_cache_hit = false;
        let mut prefill_start = 0usize;
        if !has_images && let Some(ref entry) = self.prefix_cache {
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

        // Chunked Prefill with cooperative cancellation checks.
        // Official DFlare MTP activates for BOTH greedy and stochastic sampling (lossless
        // Leviathan rejection sampling) and observes target taps on EVERY prefill chunk so its
        // 3-layer bidirectional context KV cache covers the full prompt.
        let use_mtp = self.mtp.is_some()
            && (self
                .mtp
                .as_ref()
                .is_some_and(Inkling2MtpHead::is_official_dflare)
                || (opts.temperature <= 1e-5 && (opts.repetition_penalty - 1.0).abs() <= 1e-6));
        let is_official_mtp = use_mtp
            && self
                .mtp
                .as_ref()
                .is_some_and(Inkling2MtpHead::is_official_dflare);
        if use_mtp && let Some(ref mut mtp) = self.mtp {
            mtp.reset_context();
        }
        let tap_ids: Vec<usize> = if use_mtp {
            self.mtp
                .as_ref()
                .map(|m| m.config().target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let hidden_size = self.model.config().text_config.hidden_size;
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
            let chunk_taps = if is_official_mtp || chunk_end == prompt_len {
                tap_ids.as_slice()
            } else {
                &[]
            };
            let chunk_spans = slice_chunk_image_spans(&image_spans, hidden_size, pos, chunk_end);
            let out = match if chunk_spans.is_empty() {
                self.model
                    .forward_tokens_with_taps(chunk, &mut self.cache, false, true, chunk_taps)
            } else {
                self.model.forward_multimodal_with_taps(
                    chunk,
                    &chunk_spans,
                    &mut self.cache,
                    true,
                    chunk_taps,
                )
            } {
                Ok(out) => out,
                Err(err) => {
                    self.prefix_cache = None;
                    let _ = self.cache.reset(self.model.device().as_ref());
                    return Err(err);
                }
            };
            if is_official_mtp && let Some(ref mut mtp) = self.mtp {
                mtp.observe_cache_taps(&self.model, &self.cache, chunk.len())?;
            }
            last_logits = out.logits;
            last_taps = out.mtp_taps;
            pos = chunk_end;
        }

        // Snapshot exact KV length + 48x4 SConv rolling state at end of prompt for future turns.
        // Multimodal prompts and MTP verify passes clear the text-only prefix cache.
        if !has_images
            && !use_mtp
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
        let mut speculative_steps = 0usize;
        let mut speculative_accepted_tokens = 0usize;
        let mut rng_state = Uuid::new_v4().as_u128() as u64 | 1;

        let max_gen = opts
            .max_tokens
            .min(self.cache.max_seq_len().saturating_sub(prompt_len));

        if use_mtp
            && let Some(ref mut mtp) = self.mtp
            && !last_taps.is_empty()
            && max_gen > 0
        {
            let mut next_id =
                sample_next_token(&mut last_logits, &generated_ids, opts, &mut rng_state);
            let mut cur_taps = last_taps;
            while generated_ids.len() < max_gen {
                if cancel.load(Ordering::Acquire) {
                    self.prefix_cache = None;
                    let _ = self.cache.reset(self.model.device().as_ref());
                    return Err(Inkling2Error::Cancelled);
                }
                if self.eos_token_ids.contains(&next_id) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                let rem_gen = max_gen.saturating_sub(generated_ids.len() + 1);
                let cache_rem = self
                    .cache
                    .max_seq_len()
                    .saturating_sub(self.cache.committed_len());
                // Final token of max_gen or context capacity (e.g. after thinking-budget forced
                // close injected control tokens): emit directly without forwarding into a full
                // cache.
                if rem_gen == 0 || cache_rem == 0 {
                    generated_ids.push(next_id);
                    if let Some(ref mut lb) = loop_breaker
                        && lb.push(next_id)
                    {
                        finish_reason = FinishReason::LoopDetected;
                        break;
                    }
                    let piece = decoder.push(&self.tokenizer, next_id)?;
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
                        break;
                    }
                    if parser.turn_ended() {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    finish_reason = FinishReason::Length;
                    break;
                }

                let rem_ctx = cache_rem.saturating_sub(1);
                let max_head_draft = if mtp.is_official_dflare() {
                    mtp.config().block_size.saturating_sub(1)
                } else {
                    mtp.config().block_size
                };
                let mut num_draft = max_head_draft
                    .min(MAX_SAFE_DRAFT_TOKENS)
                    .min(rem_gen)
                    .min(rem_ctx);
                // Respect bounded thinking budget without overshooting inside a speculative batch
                if !thinking_forced_closed
                    && parser.channel() == ParserChannel::Thinking
                    && let Some(budget) = thinking_budget
                {
                    let rem_think = budget.saturating_sub(thinking_tokens);
                    num_draft = num_draft.min(rem_think.saturating_sub(1));
                }

                let mut drafts = mtp.draft_tokens(
                    &self.model,
                    &cur_taps,
                    next_id,
                    num_draft,
                    self.cache.committed_len(),
                )?;
                if let Some(eos_pos) = drafts.iter().position(|id| self.eos_token_ids.contains(id))
                {
                    drafts.truncate(eos_pos + 1);
                }

                let step = verify_and_commit_speculative_step_sampled(
                    &self.model,
                    &mut self.cache,
                    next_id,
                    &drafts,
                    &tap_ids,
                    &generated_ids,
                    opts,
                    &mut rng_state,
                )?;
                mtp.observe_cache_taps(&self.model, &self.cache, step.committed_tokens.len())?;
                speculative_steps += 1;
                speculative_accepted_tokens += step.accepted_drafts;

                let mut stopped = false;
                let mut consumed = 0usize;
                for &tok in &step.committed_tokens {
                    if self.eos_token_ids.contains(&tok) {
                        finish_reason = FinishReason::Stop;
                        stopped = true;
                        break;
                    }
                    consumed += 1;
                    generated_ids.push(tok);
                    if let Some(ref mut lb) = loop_breaker
                        && lb.push(tok)
                    {
                        finish_reason = FinishReason::LoopDetected;
                        stopped = true;
                        break;
                    }
                    let piece = decoder.push(&self.tokenizer, tok)?;
                    if parser.channel() == ParserChannel::Thinking {
                        thinking_tokens += 1;
                    }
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
                    // Never leave un-emitted speculative tokens committed in GPU cache
                    if consumed < step.committed_tokens.len() {
                        self.prefix_cache = None;
                        let _ = self.cache.reset(self.model.device().as_ref());
                    }
                    break;
                }

                // Thinking budget forced-close transition inside MTP loop
                if !thinking_forced_closed
                    && parser.channel() == ParserChannel::Thinking
                    && let Some(budget) = thinking_budget
                    && thinking_tokens >= budget
                    && !self.ctrl_text_token_ids.is_empty()
                    && self.cache.committed_len() + self.ctrl_text_token_ids.len()
                        <= self.cache.max_seq_len()
                {
                    thinking_forced_closed = true;
                    let mut out = match self.model.forward_tokens_with_taps(
                        &self.ctrl_text_token_ids,
                        &mut self.cache,
                        false,
                        true,
                        &tap_ids,
                    ) {
                        Ok(out) => out,
                        Err(err) => {
                            self.prefix_cache = None;
                            return Err(err);
                        }
                    };
                    mtp.observe_cache_taps(
                        &self.model,
                        &self.cache,
                        self.ctrl_text_token_ids.len(),
                    )?;
                    let tail = decoder.flush_pending(&self.tokenizer)?;
                    if !tail.is_empty()
                        && emit_filtered_deltas(
                            parser.push(&tail),
                            &mut stop_filter,
                            &mut full_text,
                            &mut full_thinking,
                            &mut tool_calls,
                            &mut on_delta,
                        )
                    {
                        finish_reason = FinishReason::Stop;
                        break;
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
                    next_id =
                        sample_next_token(&mut out.logits, &generated_ids, opts, &mut rng_state);
                    cur_taps = out.mtp_taps;
                    continue;
                }

                next_id = step.next_token;
                cur_taps = step.next_taps;
            }
        } else {
            let use_gpu_greedy = opts.temperature <= 1e-5
                && (opts.repetition_penalty - 1.0).abs() <= 1e-6
                && self.model.supports_greedy_gpu_argmax();
            let mut prefetched_next_id: Option<u32> = None;
            for _step in 0..max_gen {
                if cancel.load(Ordering::Acquire) {
                    self.prefix_cache = None;
                    let _ = self.cache.reset(self.model.device().as_ref());
                    return Err(Inkling2Error::Cancelled);
                }

                let next_id = if let Some(tok) = prefetched_next_id.take() {
                    tok
                } else {
                    sample_next_token(&mut last_logits, &generated_ids, opts, &mut rng_state)
                };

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
                if use_gpu_greedy {
                    let tok = match self
                        .model
                        .forward_token_greedy_argmax(next_id, &mut self.cache)
                    {
                        Ok(tok) => tok,
                        Err(err) => {
                            self.prefix_cache = None;
                            return Err(err);
                        }
                    };
                    prefetched_next_id = Some(tok);
                } else {
                    let out = match self.model.forward_tokens_last_logits(
                        &[next_id],
                        &mut self.cache,
                        false,
                    ) {
                        Ok(out) => out,
                        Err(err) => {
                            self.prefix_cache = None;
                            return Err(err);
                        }
                    };
                    last_logits = out.logits;
                }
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
            cached_prefix_tokens: prefill_start,
            completion_tokens: generated_ids.len(),
            prefix_cache_hit,
            finish_reason,
            speculative_steps,
            speculative_accepted_tokens,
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
    count_chat_tokens_with_vision(tokenizer, None, messages, tools, effort)
}

/// Counts tokens for a rendered chat conversation, expanding any attached inline images using
/// header-only dimension inspection when `vision_cfg` is provided (no GPU or full pixel decode).
///
/// # Errors
///
/// Propagates template validation, image header inspection, or tokenizer errors.
pub fn count_chat_tokens_with_vision(
    tokenizer: &Tokenizer,
    vision_cfg: Option<&Inkling2VisionConfig>,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    effort: ReasoningEffort,
) -> Result<usize> {
    let (prompt, _) = render_chat_prompt(messages, tools, effort)?;
    let raw_images: Vec<&str> = messages
        .iter()
        .flat_map(|m| m.images.iter().map(String::as_str))
        .collect();
    if raw_images.is_empty() {
        let enc = tokenizer
            .encode(prompt, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        return Ok(enc.get_ids().len());
    }
    let Some(vcfg) = vision_cfg else {
        return Err(Inkling2Error::InvalidArgs(
            "multimodal image inputs require a loaded Inkling-2 vision tower".to_owned(),
        ));
    };
    let mut total = 0usize;
    for seg in prompt.split(CTRL_IMAGE) {
        if !seg.is_empty() {
            let enc = tokenizer
                .encode(seg, false)
                .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
            total = total
                .checked_add(enc.get_ids().len())
                .ok_or_else(|| Inkling2Error::InvalidArgs("token count overflow".to_owned()))?;
        }
    }
    for img in raw_images {
        let img_toks = inspect_inline_image_vision_tokens(img, vcfg)?;
        total = total
            .checked_add(img_toks)
            .ok_or_else(|| Inkling2Error::InvalidArgs("token count overflow".to_owned()))?;
    }
    Ok(total)
}
