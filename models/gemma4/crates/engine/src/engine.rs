//! High-level Gemma 4 chat and multimodal generation engine (`clade:DES-479`).

use std::{
    collections::hash_map::RandomState,
    hash::{BuildHasher, Hasher},
    path::Path,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, PendingWork};
use tensa_gemma4_backbone::{
    CacheToken, Gemma4Backbone, Gemma4Backend, Gemma4ModelConfig, KvCache, LoadOptions,
    SamplingParams, TruncateOutcome,
};
use tensa_guidance::{
    CompiledGrammar, GuidanceError, GuidanceFactory, HfTokenizer, LlgFactory, Mask, ResponseFormat,
};
use tensa_model_kit::SamplingRng;
use tokenizers::Tokenizer;

use crate::{
    channel::{ChannelDecoder, StopMatcher, StreamDelta},
    error::{Error, Result},
    prompt::{
        ChatMessage, MAX_CONTEXT_TOKENS, PreparedPrompt, ToolDefinition, prepare_chat_prompt,
        prepare_completion_prompt,
    },
};

/// Sampling and stop-sequence options for one Gemma 4 generation request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationOptions {
    /// Maximum number of newly generated tokens (`1..=MAX_CONTEXT_TOKENS`).
    pub max_tokens: usize,
    /// Sampling temperature in `0.0..=2.0`. `0.0` selects fused GPU greedy argmax.
    pub temperature: f32,
    /// Nucleus top-p cumulative probability in `0.0..=1.0`.
    pub top_p: f32,
    /// Top-k cutoff (`0` disables top-k truncation).
    pub top_k: usize,
    /// Optional stop strings (at most 64 non-empty strings of up to 4096 bytes each).
    #[serde(default)]
    pub stop_sequences: Vec<String>,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            stop_sequences: Vec::new(),
        }
    }
}

/// Sampling options plus a typed output language. Existing text literals remain valid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormattedGenerationOptions {
    /// Original sampling parameters.
    #[serde(flatten)]
    pub sampling: GenerationOptions,
    /// Defaults to ordinary pipelined text.
    #[serde(default)]
    pub response_format: ResponseFormat,
}

impl GenerationOptions {
    /// Selects a response format for [`Gemma4ChatModel::generate_formatted`].
    #[must_use]
    pub fn with_response_format(
        self,
        response_format: ResponseFormat,
    ) -> FormattedGenerationOptions {
        FormattedGenerationOptions {
            sampling: self,
            response_format,
        }
    }

    /// Validates all numeric ranges and collection bounds per `AGENTS.md` § Input Validation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if any parameter is out of range.
    pub fn validate(&self, prompt_tokens: usize) -> Result<()> {
        if self.max_tokens == 0
            || prompt_tokens.saturating_add(self.max_tokens) > MAX_CONTEXT_TOKENS
        {
            return Err(Error::InvalidInput(format!(
                "max_tokens ({}) with prompt ({prompt_tokens}) exceeds {MAX_CONTEXT_TOKENS} token \
                 context",
                self.max_tokens
            )));
        }
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err(Error::InvalidInput(format!(
                "temperature must be finite in 0.0..=2.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) {
            return Err(Error::InvalidInput(format!(
                "top_p must be finite in 0.0..=1.0, got {}",
                self.top_p
            )));
        }
        if self.stop_sequences.len() > 64
            || self
                .stop_sequences
                .iter()
                .any(|s| s.is_empty() || s.len() > 4096)
        {
            return Err(Error::InvalidInput(
                "at most 64 non-empty stop sequences of up to 4096 bytes are accepted".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Live per-token generation telemetry emitted while streaming.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct GenerationProgress {
    /// Tokens generated so far.
    pub generated_tokens: usize,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Effective prefill throughput in tokens/sec (uncached suffix tokens / ttft).
    pub prefill_tps: f64,
    /// Rolling recent decode throughput in tokens/sec.
    pub live_decode_tps: f64,
}

/// Completed parsed tool call recorded in [`GenerationResult`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    /// Function name.
    pub name: String,
    /// Parsed JSON object arguments.
    pub arguments: serde_json::Value,
}

/// Final telemetry and decoded content of one generation request.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationResult {
    /// Visible assistant text (excluding thinking and tool-call markup).
    pub text: String,
    /// Concatenated reasoning/thought channel content (empty if none emitted).
    pub thinking: String,
    /// Parsed native Gemma 4 tool calls.
    pub tool_calls: Vec<ToolCallRecord>,
    /// Total prompt token count.
    pub prompt_tokens: usize,
    /// Prompt tokens satisfied from the resident session KV prefix cache.
    pub cached_prefix_tokens: usize,
    /// Number of newly generated tokens.
    pub generated_tokens: usize,
    /// Time to first token in seconds.
    pub ttft_secs: f64,
    /// Autoregressive decode duration in seconds (excluding TTFT).
    pub decode_secs: f64,
    /// OpenAI-style finish reason (`"stop"`, `"length"`, or `"tool_calls"`).
    pub finish_reason: String,
    /// Exact user stop sequence that ended generation, if any.
    pub matched_stop: Option<String>,
}

/// High-level Gemma 4 chat and multimodal engine with persistent session KV prefix reuse.
pub struct Gemma4ChatModel<B: Backend> {
    backbone: Arc<Gemma4Backbone<B>>,
    session_kv: Arc<Mutex<KvCache<B>>>,
    guidance: Arc<OnceLock<std::result::Result<LlgFactory, GuidanceError>>>,
}

impl<B: Backend> Clone for Gemma4ChatModel<B> {
    fn clone(&self) -> Self {
        Self {
            backbone: Arc::clone(&self.backbone),
            guidance: self.guidance.clone(),
            session_kv: Arc::clone(&self.session_kv),
        }
    }
}

impl<B: Backend> std::fmt::Debug for Gemma4ChatModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4ChatModel")
            .field("backbone", &self.backbone)
            .finish_non_exhaustive()
    }
}

impl<B: Gemma4Backend> Gemma4ChatModel<B> {
    /// Loads a Gemma 4 Dense checkpoint directory onto `backend` with configurable [`LoadOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on checkpoint, tokenizer, or GPU initialization failures.
    pub fn load(backend: Arc<B>, model_dir: &Path, options: LoadOptions) -> Result<Self> {
        let backbone = Arc::new(Gemma4Backbone::load(backend, model_dir, options)?);
        let max_ctx = backbone
            .config()
            .text
            .max_position_embeddings
            .min(MAX_CONTEXT_TOKENS);
        let kv = backbone.allocate_kv_cache(4096, max_ctx)?;
        Ok(Self {
            backbone,
            guidance: Arc::default(),
            session_kv: Arc::new(Mutex::new(kv)),
        })
    }

    /// Wraps an already-loaded [`Gemma4Backbone`] into a chat engine with its own session KV cache.
    ///
    /// # Errors
    ///
    /// Propagates KV allocation errors.
    pub fn from_backbone(backbone: Arc<Gemma4Backbone<B>>) -> Result<Self> {
        let max_ctx = backbone
            .config()
            .text
            .max_position_embeddings
            .min(MAX_CONTEXT_TOKENS);
        let kv = backbone.allocate_kv_cache(4096, max_ctx)?;
        Ok(Self {
            backbone,
            guidance: Arc::default(),
            session_kv: Arc::new(Mutex::new(kv)),
        })
    }

    /// Returns the shared underlying [`Gemma4Backbone`].
    #[must_use]
    pub const fn backbone(&self) -> &Arc<Gemma4Backbone<B>> {
        &self.backbone
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub fn config(&self) -> &Gemma4ModelConfig {
        self.backbone.config()
    }

    /// Returns the loaded HuggingFace tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        self.backbone.tokenizer()
    }

    /// Returns `true` if the vision tower is resident and ready for images.
    #[must_use]
    pub fn supports_images(&self) -> bool {
        self.backbone.supports_images()
    }

    /// Resident GPU memory footprint (weights + active session KV cache) in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let kv_bytes = self.session_kv.lock().map_or(0, |kv| kv.memory_bytes());
        self.backbone.memory_bytes().saturating_add(kv_bytes)
    }

    /// Clears the cached session KV state (useful for benchmarks or explicit reset).
    pub fn clear_kv_cache(&self) {
        if let Ok(mut kv) = self.session_kv.lock() {
            kv.clear();
        }
    }

    /// Prepares a validated chat prompt (including images, tool declarations, and thinking flag).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid messages, tool schemas, images, or tokenizer failures.
    pub fn prepare_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDefinition],
        enable_thinking: bool,
    ) -> Result<PreparedPrompt> {
        prepare_chat_prompt(
            self.tokenizer(),
            self.config(),
            self.supports_images(),
            messages,
            tools,
            enable_thinking,
        )
    }

    /// Prepares a validated raw completion prompt (`<bos>` + literal text).
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if tokenization fails.
    pub fn prepare_completion(&self, text: &str) -> Result<PreparedPrompt> {
        prepare_completion_prompt(self.tokenizer(), text)
    }

    /// Generates from a [`PreparedPrompt`], streaming parsed [`StreamDelta`] events (visible text,
    /// thinking chunks, and native tool calls) and live [`GenerationProgress`].
    ///
    /// Automatically reuses the longest valid KV prefix from prior turns via [`KvCache::truncate`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on validation, cancellation, GPU execution, or callback failures.
    pub fn generate_stream<F, P>(
        &self,
        prompt: PreparedPrompt,
        options: &GenerationOptions,
        on_delta: F,
        on_progress: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta) -> Result<()>,
        P: FnMut(GenerationProgress),
    {
        self.generate_inner(prompt, options, None, on_delta, on_progress)
    }

    /// Compiles and caches a requested format before streaming headers are sent.
    /// # Errors
    /// Rejects incompatible channels, stops, tokenizers and schemas.
    pub fn prepare_format(
        &self,
        prompt: &PreparedPrompt,
        options: &FormattedGenerationOptions,
    ) -> Result<Option<Arc<dyn CompiledGrammar>>> {
        options.sampling.validate(prompt.token_count())?;
        check_cancelled(&prompt.cancel)?;
        if options.response_format == ResponseFormat::Text {
            return Ok(None);
        }
        if prompt.has_channels || !options.sampling.stop_sequences.is_empty() {
            return Err(Error::InvalidInput(
                "JSON output excludes reasoning, tools and stop strings".into(),
            ));
        }
        let factory = self
            .guidance
            .get_or_init(|| {
                let mut eos = self.config().eos_token_ids.clone();
                for id in [1, 50, 106] {
                    if !eos.contains(&id) {
                        eos.push(id);
                    }
                }
                let json = self
                    .tokenizer()
                    .to_string(false)
                    .map_err(|e| GuidanceError::Tokenizer(e.to_string()))?;
                LlgFactory::new(&HfTokenizer::new(
                    json.as_bytes(),
                    &eos,
                    Some(self.config().text.vocab_size),
                )?)
            })
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(Some(factory.compile(&options.response_format)?))
    }

    /// Generates text normally or delivers one atomic JSON delta after validation.
    /// Progress callbacks still run after each committed token.
    /// # Errors
    /// Returns [`Error::Length`] without a partial delta on truncation, or a
    /// cancellation, guidance, callback or backend error.
    pub fn generate_formatted<F, P>(
        &self,
        prompt: PreparedPrompt,
        options: &FormattedGenerationOptions,
        on_delta: F,
        on_progress: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta) -> Result<()>,
        P: FnMut(GenerationProgress),
    {
        let grammar = self.prepare_format(&prompt, options)?;
        self.generate_with_grammar(prompt, &options.sampling, grammar, on_delta, on_progress)
    }

    /// Generates using a grammar precompiled by [`Self::prepare_format`].
    ///
    /// Prefer this in streaming servers so compilation happens once before sending headers
    /// without re-querying or racing the template cache.
    ///
    /// # Errors
    /// Returns [`Error::Length`] without a partial delta on incomplete truncation, or a
    /// validation, cancellation, guidance, callback or backend error.
    pub fn generate_with_grammar<F, P>(
        &self,
        prompt: PreparedPrompt,
        options: &GenerationOptions,
        grammar: Option<Arc<dyn CompiledGrammar>>,
        on_delta: F,
        on_progress: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta) -> Result<()>,
        P: FnMut(GenerationProgress),
    {
        if grammar.is_some() && (prompt.has_channels || !options.stop_sequences.is_empty()) {
            return Err(Error::InvalidInput(
                "JSON output excludes reasoning, tools and stop strings".into(),
            ));
        }
        self.generate_inner(prompt, options, grammar, on_delta, on_progress)
    }

    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn generate_inner<F, P>(
        &self,
        prompt: PreparedPrompt,
        options: &GenerationOptions,
        grammar: Option<Arc<dyn CompiledGrammar>>,
        mut on_delta: F,
        mut on_progress: P,
    ) -> Result<GenerationResult>
    where
        F: FnMut(StreamDelta) -> Result<()>,
        P: FnMut(GenerationProgress),
    {
        options.validate(prompt.token_count())?;
        check_cancelled(&prompt.cancel)?;

        let PreparedPrompt {
            token_ids,
            cache_tokens,
            images,
            cancel,
            seed,
            ..
        } = prompt;
        let mut constraint = grammar.as_ref().map(|g| g.start()).transpose()?;
        let prompt_tokens = token_ids.len();
        let effective_seed = seed.unwrap_or_else(|| RandomState::new().build_hasher().finish());
        let mut rng = SamplingRng::new(effective_seed);
        let started = Instant::now();

        let mut kv = self
            .session_kv
            .lock()
            .map_err(|_| Error::InvalidInput("session KV lock poisoned".to_owned()))?;
        check_cancelled(&cancel)?;

        // Match longest common prefix with resident KV; back off by 1 token when exact match so
        // prefill refreshes `last_hidden_norm` for the final prompt token.
        let mut prefix_len = kv.common_prefix_len(&cache_tokens);
        if prefix_len == prompt_tokens && prefix_len > 0 {
            prefix_len -= 1;
        }
        // Never slice inside an image soft-token span; pull prefix back before any partially
        // overlapping image so its full vision embeddings scatter cleanly into the suffix.
        for img in &images {
            let span_end = img.span_start.saturating_add(img.num_soft_tokens);
            if prefix_len > img.span_start && prefix_len < span_end {
                prefix_len = img.span_start;
            }
        }
        if matches!(
            kv.truncate(prefix_len),
            TruncateOutcome::NeedsRecompute { .. }
        ) {
            prefix_len = 0;
        }
        let cached_prefix_tokens = prefix_len;

        let suffix_ids = &token_ids[prefix_len..];
        let suffix_cache_tokens = &cache_tokens[prefix_len..];
        let suffix_images: Vec<_> = images
            .into_iter()
            .filter(|im| im.span_start >= prefix_len)
            .map(|mut im| {
                im.span_start -= prefix_len;
                im
            })
            .collect();

        // O(N) chunked GEMM prefill of the uncached suffix directly into persistent `KvCache`,
        // polling cancellation between chunks.
        self.backbone
            .prefill_tokens_cancellable(
                &mut kv,
                suffix_ids,
                &suffix_images,
                suffix_cache_tokens,
                Some(&cancel),
            )
            .map_err(|err| match err {
                tensa_gemma4_backbone::Gemma4Error::Cancelled => Error::Cancelled,
                other => Error::Backbone(other),
            })?;

        let eos_ids = &self.config().eos_token_ids;
        let top_k = u32::try_from(options.top_k).unwrap_or(u32::MAX);
        let next_sampling = |rng: &mut SamplingRng| -> SamplingParams {
            if options.temperature <= 0.0 {
                SamplingParams::greedy()
            } else {
                SamplingParams {
                    temperature: options.temperature,
                    top_p: options.top_p,
                    top_k,
                    draw: rng.next_f32(),
                }
            }
        };

        // Every prompt path (including cached and image suffixes) converges here.
        // Each synchronous readout depends on the preceding committed token. Never
        // enqueue a speculative step or parse channel delimiters inside JSON strings.
        if let (Some(grammar), Some(driver)) = (grammar, constraint.as_mut()) {
            let mut ids = Vec::new();
            let mut first = None;
            let mut finish_reason = "stop";
            loop {
                check_cancelled(&cancel)?;
                if ids.len() == options.max_tokens {
                    let next_extensible = match driver.next_mask()? {
                        Mask::Stop => break,
                        Mask::Free => true,
                        Mask::Allow(words) => words.iter().enumerate().any(|(wi, &w)| {
                            let mut bits = w;
                            while bits != 0 {
                                let tok = (wi as u32) * 32 + bits.trailing_zeros();
                                if !is_eos(tok, eos_ids) {
                                    return true;
                                }
                                bits &= bits - 1;
                            }
                            false
                        }),
                    };
                    if driver.accepting()? {
                        if next_extensible {
                            finish_reason = "length";
                        }
                        break;
                    }
                    return Err(Error::Length {
                        generated_tokens: ids.len(),
                    });
                }
                let mask = match driver.next_mask()? {
                    Mask::Stop => break,
                    Mask::Free => None,
                    Mask::Allow(words) => Some(words),
                };
                let sampling = next_sampling(&mut rng);
                let id = if let Some(&last) = ids.last() {
                    self.backbone
                        .decode_step_masked(&mut kv, last, sampling, mask)?
                } else {
                    self.backbone
                        .sample_from_last_hidden_into_slot_masked(0, sampling, mask)?
                };
                check_cancelled(&cancel)?;
                let now = Instant::now();
                let first_at = *first.get_or_insert(now);
                if is_eos(id, eos_ids) {
                    if !driver.accepting()? {
                        return Err(GuidanceError::IllegalCommit(id).into());
                    }
                    break;
                }
                driver.commit(id)?;
                ids.push(id);
                let ttft_secs = first_at.duration_since(started).as_secs_f64();
                let decode_elapsed = now.duration_since(first_at).as_secs_f64();
                on_progress(GenerationProgress {
                    generated_tokens: ids.len(),
                    ttft_secs,
                    prefill_tps: if ttft_secs > 0.0 {
                        suffix_ids.len() as f64 / ttft_secs
                    } else {
                        0.0
                    },
                    live_decode_tps: if ids.len() > 1 && decode_elapsed > 0.0 {
                        ids.len().saturating_sub(1) as f64 / decode_elapsed
                    } else {
                        0.0
                    },
                });
            }
            if !driver.accepting()? {
                return Err(GuidanceError::Incomplete.into());
            }
            let text = self
                .tokenizer()
                .decode(&ids, false)
                .map_err(|e| Error::Tokenizer(e.to_string()))?;
            grammar.validate(&text)?;
            check_cancelled(&cancel)?;
            on_delta(StreamDelta::Text(text.clone()))?;
            let first_at = first.unwrap_or_else(Instant::now);
            return Ok(GenerationResult {
                text,
                thinking: String::new(),
                tool_calls: Vec::new(),
                prompt_tokens,
                cached_prefix_tokens,
                generated_tokens: ids.len(),
                ttft_secs: first_at.duration_since(started).as_secs_f64(),
                decode_secs: first_at.elapsed().as_secs_f64(),
                finish_reason: finish_reason.into(),
                matched_stop: None,
            });
        }

        let mut decoder_stream = self.tokenizer().decode_stream(false);
        let mut stop_matcher = StopMatcher::new(options.stop_sequences.clone());
        let mut channel = ChannelDecoder::new();

        let mut text_out = String::new();
        let mut thinking_out = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = "length".to_owned();
        let mut generated_tokens = 0_usize;
        let mut first_token_at: Option<Instant> = None;
        let mut recent_times = [started; 16];

        let mut emit_deltas = |deltas: Vec<StreamDelta>| -> Result<()> {
            for delta in deltas {
                match &delta {
                    StreamDelta::Text(s) => text_out.push_str(s),
                    StreamDelta::Thinking(s) => thinking_out.push_str(s),
                    StreamDelta::ToolCall { name, arguments } => tool_calls.push(ToolCallRecord {
                        name: name.clone(),
                        arguments: arguments.clone(),
                    }),
                }
                on_delta(delta)?;
            }
            Ok(())
        };

        // Sample token 0 directly from prefill's post-final_norm hidden state into slot 0, then
        // run GPU-chained 1-step async pipelined decode so Metal 4 / CUDA executes back-to-back
        // with zero CPU encoding, tokenizer, or SSE gaps between tokens.
        let mut cur_slot = 0_usize;
        let mut next_tok = self
            .backbone
            .sample_from_last_hidden_into_slot(cur_slot, next_sampling(&mut rng))?;

        // Two-deep FIFO pipeline of submitted GPU decode steps:
        // - `inflight_cur`: `(pending, pos_written, out_slot)` currently executing on GPU
        // - `inflight_next`: `(pending, pos_written, out_slot)` chained right behind it reading
        //   `token_id_slots[cur_out_slot]` directly on GPU without waiting for CPU!
        type PendingStep<Bk> = (
            <<Bk as Backend>::Batch as CommandList>::Pending,
            usize,
            usize,
        );
        let mut inflight_cur: Option<PendingStep<B>> = None;
        let mut inflight_next: Option<PendingStep<B>> = None;

        let drain_pipeline = |cur: &mut Option<PendingStep<B>>,
                              nxt: &mut Option<PendingStep<B>>| {
            if let Some((p, _, _)) = cur.take() {
                let _ = p.wait();
            }
            if let Some((p, _, _)) = nxt.take() {
                let _ = p.wait();
            }
        };

        for step in 0..options.max_tokens {
            if let Err(err) = check_cancelled(&cancel) {
                drain_pipeline(&mut inflight_cur, &mut inflight_next);
                return Err(err);
            }

            let now = Instant::now();
            let first_at = *first_token_at.get_or_insert(now);
            let ttft_secs = first_at.duration_since(started).as_secs_f64();
            let prefill_tps = if ttft_secs > 0.0 {
                (suffix_ids.len() as f64) / ttft_secs
            } else {
                0.0
            };

            if is_eos(next_tok, eos_ids) {
                drain_pipeline(&mut inflight_cur, &mut inflight_next);
                finish_reason = "stop".to_owned();
                break;
            }

            // Immediately keep the GPU fed with step `step + 1` BEFORE CPU decoding / SSE work.
            if step + 1 < options.max_tokens && inflight_cur.is_none() {
                let pos_w = kv.seq_len();
                if let Err(err) = self.backbone.ensure_decode_capacity(&mut kv, pos_w + 1) {
                    drain_pipeline(&mut inflight_cur, &mut inflight_next);
                    return Err(err.into());
                }
                let out_slot = 1 - cur_slot;
                match self.backbone.decode_step_async_from_slot(
                    &kv,
                    pos_w,
                    cur_slot,
                    out_slot,
                    next_sampling(&mut rng),
                ) {
                    Ok(pending) => inflight_cur = Some((pending, pos_w, out_slot)),
                    Err(err) => {
                        drain_pipeline(&mut inflight_cur, &mut inflight_next);
                        return Err(err.into());
                    }
                }
            }

            generated_tokens += 1;
            let slot = (generated_tokens - 1) % recent_times.len();
            let prev_window = if generated_tokens > recent_times.len() {
                recent_times[slot]
            } else {
                first_at
            };
            recent_times[slot] = now;
            let window_count = generated_tokens.min(recent_times.len());
            let window_secs = now.duration_since(prev_window).as_secs_f64();
            let live_decode_tps = if generated_tokens > 1 && window_secs > 0.0 {
                ((window_count - 1) as f64) / window_secs
            } else {
                0.0
            };

            on_progress(GenerationProgress {
                generated_tokens,
                ttft_secs,
                prefill_tps,
                live_decode_tps,
            });

            let piece_res = decoder_stream
                .step(next_tok)
                .map_err(|e| Error::Tokenizer(e.to_string()));
            let piece_opt = match piece_res {
                Ok(v) => v,
                Err(err) => {
                    drain_pipeline(&mut inflight_cur, &mut inflight_next);
                    return Err(err);
                }
            };
            if let Some(piece) = piece_opt {
                let (visible, hit_stop) = stop_matcher.push(&piece);
                if !visible.is_empty() {
                    let deltas = channel.push(&visible);
                    if let Err(err) = emit_deltas(deltas) {
                        drain_pipeline(&mut inflight_cur, &mut inflight_next);
                        return Err(err);
                    }
                }
                if hit_stop {
                    drain_pipeline(&mut inflight_cur, &mut inflight_next);
                    finish_reason = "stop".to_owned();
                    break;
                }
            }

            // Chain `step + 2` directly onto the GPU command queue BEFORE waiting on `step + 1`
            // so the GPU never sits idle while CPU wakes up and encodes the next command buffer.
            if step + 2 < options.max_tokens
                && inflight_next.is_none()
                && let Some((_, cur_pos, cur_out_slot)) = inflight_cur.as_ref()
            {
                let next_pos = *cur_pos + 1;
                let can_chain = self
                    .backbone
                    .has_decode_capacity(&kv, next_pos + 1)
                    .unwrap_or(false);
                if can_chain {
                    let next_in = *cur_out_slot;
                    let next_out = 1 - next_in;
                    match self.backbone.decode_step_async_from_slot(
                        &kv,
                        next_pos,
                        next_in,
                        next_out,
                        next_sampling(&mut rng),
                    ) {
                        Ok(pending) => inflight_next = Some((pending, next_pos, next_out)),
                        Err(err) => {
                            drain_pipeline(&mut inflight_cur, &mut inflight_next);
                            return Err(err.into());
                        }
                    }
                }
            }

            // Advance autoregressive KV state for the next token unless we already hit max_tokens.
            if step + 1 < options.max_tokens
                && let Some((pending, _pos_w, out_slot)) = inflight_cur.take()
            {
                if let Err(err) = pending.wait() {
                    drain_pipeline(&mut inflight_cur, &mut inflight_next);
                    return Err(tensa_gemma4_backbone::Gemma4Error::Backend(err).into());
                }
                kv.commit_single_token(CacheToken::Text(next_tok));
                cur_slot = out_slot;
                next_tok = match self.backbone.read_sampled_slot(cur_slot) {
                    Ok(t) => t,
                    Err(err) => {
                        drain_pipeline(&mut inflight_cur, &mut inflight_next);
                        return Err(err.into());
                    }
                };
                inflight_cur = inflight_next.take();
            }
        }
        drain_pipeline(&mut inflight_cur, &mut inflight_next);

        // Flush remaining buffered bytes and semantic channel state.
        let tail = stop_matcher.finish();
        if !tail.is_empty() {
            let deltas = channel.push(&tail);
            emit_deltas(deltas)?;
        }
        let final_deltas = channel.finish();
        emit_deltas(final_deltas)?;

        if !tool_calls.is_empty() && finish_reason == "stop" {
            finish_reason = "tool_calls".to_owned();
        }

        let finished_at = Instant::now();
        let ttft_secs = first_token_at
            .unwrap_or(finished_at)
            .duration_since(started)
            .as_secs_f64();
        let decode_secs =
            first_token_at.map_or(0.0, |t| finished_at.duration_since(t).as_secs_f64());

        Ok(GenerationResult {
            text: text_out,
            thinking: thinking_out,
            tool_calls,
            prompt_tokens,
            cached_prefix_tokens,
            generated_tokens,
            ttft_secs,
            decode_secs,
            finish_reason,
            matched_stop: stop_matcher.matched_stop().map(str::to_owned),
        })
    }
}

fn is_eos(token: u32, eos_ids: &[u32]) -> bool {
    eos_ids.contains(&token) || matches!(token, 1 | 50 | 106)
}

fn check_cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_validate_generation_options_bounds() {
        let ok = GenerationOptions::default();
        assert!(ok.validate(128).is_ok());

        let bad_temp = GenerationOptions {
            temperature: 2.5,
            ..GenerationOptions::default()
        };
        assert!(matches!(
            bad_temp.validate(128),
            Err(Error::InvalidInput(_))
        ));

        let bad_top_p = GenerationOptions {
            top_p: -0.1,
            ..GenerationOptions::default()
        };
        assert!(matches!(
            bad_top_p.validate(128),
            Err(Error::InvalidInput(_))
        ));

        let bad_ctx = GenerationOptions {
            max_tokens: MAX_CONTEXT_TOKENS,
            ..GenerationOptions::default()
        };
        assert!(matches!(bad_ctx.validate(1), Err(Error::InvalidInput(_))));

        let bad_stops = GenerationOptions {
            stop_sequences: vec![String::new()],
            ..GenerationOptions::default()
        };
        assert!(matches!(
            bad_stops.validate(16),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn test_should_respect_cancellation_signal() {
        let cancel = AtomicBool::new(false);
        assert!(check_cancelled(&cancel).is_ok());
        cancel.store(true, Ordering::Release);
        assert!(matches!(check_cancelled(&cancel), Err(Error::Cancelled)));
    }
}
