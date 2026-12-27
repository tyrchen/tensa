//! Strongly-typed bidirectional streaming session state machine (`Ready -> Streaming -> Draining
//! -> Closed`) implementing `mix_ratio = [5, 15]` text-in / 24 kHz PCM-out interleaving and full
//! 8-dimension lifecycle closure (`clade:DES-526` §2.2, §6.1, §6.2).
#![forbid(unsafe_code)]

use std::{
    ops::ControlFlow,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use rand::{SeedableRng as _, rngs::StdRng};
use uuid::Uuid;

use crate::{
    config::SamplingConfig,
    engine::{CosyVoice3Engine, SynthesisStats},
    error::{CosyVoice3Error, Result},
    frontend::{
        ENDOFPROMPT_MARKER, PromptTemplate, ValidatedInstruct, ValidatedText,
        normalize_streaming_chunk, split_stable_streaming_prefix,
    },
    gpu_flow_cache::FlowStreamCache,
    hift::HiFtStreamState,
    lm::{
        HARD_MAX_SPEECH_TOKENS, LmKvCache, MAX_CONSECUTIVE_SILENT_TOKENS,
        compute_speech_token_bounds, is_silent_speech_token, ras_sampling,
    },
    voice_cache::VoiceProfile,
};

/// Unique per-session identifier preventing cross-session state bleed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionId(Uuid);

impl SessionId {
    /// Generates a fresh random [`SessionId`].
    #[must_use]
    pub fn generate() -> Self {
        Self(Uuid::new_v4())
    }
}

/// Terminal reason explaining why a streaming session entered [`SessionPhase::Closed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CloseReason {
    /// Session drained cleanly through `finish()`.
    Completed,
    /// Aborted by caller cancellation or barge-in.
    Cancelled,
    /// Aborted because downstream consumer stopped or timed out.
    SlowConsumer,
    /// Aborted on protocol/input error.
    Error,
}

/// High-level observable phase of [`BiStreamSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionPhase {
    /// Prefilled system + voice prompt, awaiting first text delta.
    Ready,
    /// Actively interleaving incoming text deltas with 24 kHz PCM output chunks.
    Streaming,
    /// End-of-text received; draining residual tokens, lookahead, and HiFT tail.
    Draining,
    /// Terminal state: all KV, token-ring, and HiFT buffers are cleared.
    Closed(CloseReason),
}

/// Native 24 kHz mono PCM audio chunk emitted during streaming synthesis.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    /// Zero-based monotonically increasing chunk index within the session.
    pub chunk_index: usize,
    /// Output sample rate (`24_000` Hz).
    pub sample_rate: u32,
    /// Mono `f32` PCM samples clamped to `[-audio_limit, audio_limit]`.
    pub samples: Vec<f32>,
    /// `true` on the final drained chunk of the utterance.
    pub is_final: bool,
}

/// Streaming events delivered to async HTTP/WS/Realtime consumers.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StreamEvent {
    /// Incremental 24 kHz PCM chunk.
    Chunk(AudioChunk),
    /// Utterance completed with telemetry.
    Done(SynthesisStats),
    /// Terminal synthesis error.
    Error(String),
}

/// Active mutable buffers owned exclusively by a non-closed session.
#[derive(Debug)]
struct ActiveState {
    profile: VoiceProfile,
    sampling: SamplingConfig,
    kv: LmKvCache,
    flow_cache: FlowStreamCache,
    hift_state: HiFtStreamState,
    rng: StdRng,
    /// Pending prompt embedding prefix before first LM step (`[sos, prompt[..=eop]]`).
    lm_input: Vec<f32>,
    /// Buffered trailing text not yet at a normalization-safe boundary (prevents chunk-boundary
    /// splits inside numbers, units, or protected tags).
    pending_text: String,
    /// Whether the most recently emitted normalized streaming text ended with whitespace.
    last_text_ended_space: bool,
    /// Remaining unconsumed text token embeddings queued for `mix_ratio[0]` chunks.
    text_cache: Vec<f32>,
    /// Remaining prompt speech token embeddings interleaved during ZeroShot warmup.
    prompt_speech_rem: Vec<u32>,
    /// All speech tokens emitted so far (including `fill_token` markers for `next_fill_index`).
    raw_out_tokens: Vec<u32>,
    /// Clean speech tokens (`< speech_token_size`) fed into DiT.
    speech_tokens: Vec<u32>,
    /// Number of speech tokens already synthesized and emitted as audio chunks.
    emitted_tokens: usize,
    /// Next step index that forces a `fill_token` when text streaming is active.
    next_fill_index: usize,
    /// Whether the streaming LM is currently waiting for the next `mix_ratio[0]` text block.
    awaiting_text: bool,
    /// Total UTF-8 bytes pushed across all deltas (bounded by `MAX_TEXT_BYTES`).
    total_text_bytes: usize,
    /// Total text tokens received from caller deltas (for min/max ratio bounds).
    total_text_tokens: usize,
    /// Output chunk counter.
    chunk_index: usize,
    /// Total PCM samples emitted across all chunks.
    total_samples: usize,
    /// Whether the LM hit the circuit breaker limit.
    truncated: bool,
    /// Trailing consecutive FSQ silent/breath tokens (suppressed past
    /// [`MAX_CONSECUTIVE_SILENT_TOKENS`]).
    consecutive_silent: usize,
    /// Wall-clock start timestamp for TTFA & RTF telemetry.
    started_at: Instant,
}

impl ActiveState {
    fn clear_buffers(&mut self) {
        self.kv.reset();
        self.flow_cache.reset();
        self.hift_state.reset();
        self.lm_input.clear();
        self.pending_text.clear();
        self.last_text_ended_space = false;
        self.text_cache.clear();
        self.prompt_speech_rem.clear();
        self.raw_out_tokens.clear();
        self.speech_tokens.clear();
    }
}

#[derive(Debug)]
enum InnerState {
    Ready(Box<ActiveState>),
    Streaming(Box<ActiveState>),
    Draining(Box<ActiveState>),
    Closed(CloseReason),
}

/// Strongly-typed bi-streaming session (`Ready -> Streaming -> Draining -> Closed`).
///
/// Dropping a live session automatically clears all KV, token, and HiFT caches so no per-request
/// state or memory survives cancellation or client disconnect.
#[derive(Debug)]
pub struct BiStreamSession {
    id: SessionId,
    state: InnerState,
}

impl BiStreamSession {
    /// Opens a new bi-streaming session bound to `profile` and optional `instruct` / `prompt_text`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error`] on invalid prompt/instruct text or missing `<|endofprompt|>`.
    pub fn open(
        engine: &CosyVoice3Engine,
        profile: VoiceProfile,
        prompt_text: Option<&str>,
        instruct: Option<&str>,
        sampling: Option<SamplingConfig>,
        seed: u64,
    ) -> Result<Self> {
        profile.validate()?;
        let template = if let Some(inst) = instruct {
            PromptTemplate::Instruct {
                instruction: ValidatedInstruct::new(inst)?,
            }
        } else if !profile.prompt_speech_tokens.is_empty()
            && let Some(pt) = prompt_text.or(profile.prompt_text.as_deref())
        {
            PromptTemplate::ZeroShot {
                prompt_text: ValidatedText::new(pt)?,
            }
        } else {
            // Without `speech_tokenizer_v3` prompt speech tokens, never inject `prompt_text` into
            // `text_cache` or the streaming LM will speak the reference transcript before the
            // caller's text; fall back to CrossLingual + CAMPPlus speaker conditioning.
            PromptTemplate::CrossLingual
        };

        let prompt_prefix = template.render_prompt_prefix();
        let prompt_ids = engine.encode_text_ids(&prompt_prefix)?;
        let lm = engine.lm();
        let cfg = lm.config();
        let eop = cfg.endofprompt_token_id;
        let eop_idx = prompt_ids.iter().position(|&id| id == eop).ok_or_else(|| {
            CosyVoice3Error::validation(
                "prompt_text",
                format!("<|endofprompt|> ({eop}) missing from tokenized prompt"),
            )
        })?;

        let d = cfg.qwen2.hidden_size;
        let mut lm_input = Vec::with_capacity((eop_idx + 2) * d);
        lm_input.extend_from_slice(lm.speech_embed(cfg.sos_token_id)?);
        for &tid in &prompt_ids[..=eop_idx] {
            lm_input.extend_from_slice(lm.text_embed(tid)?);
        }

        let mut text_cache = Vec::new();
        for &tid in &prompt_ids[eop_idx + 1..] {
            text_cache.extend_from_slice(lm.text_embed(tid)?);
        }

        let prompt_speech_rem = if matches!(template, PromptTemplate::ZeroShot { .. }) {
            profile.prompt_speech_tokens.clone()
        } else {
            Vec::new()
        };
        let mix_s = cfg.mix_ratio[1];
        let next_fill_index =
            (prompt_speech_rem.len() / mix_s + 1) * mix_s - prompt_speech_rem.len();

        let n_harm = engine.config().hifigan.nb_harmonics + 1;
        let active = ActiveState {
            profile,
            sampling: sampling.unwrap_or_else(|| cfg.sampling.clone()),
            kv: LmKvCache::new(&cfg.qwen2),
            flow_cache: FlowStreamCache::new(),
            hift_state: HiFtStreamState::new(n_harm),
            rng: StdRng::seed_from_u64(seed),
            lm_input,
            pending_text: String::new(),
            last_text_ended_space: false,
            text_cache,
            prompt_speech_rem,
            raw_out_tokens: Vec::new(),
            speech_tokens: Vec::new(),
            emitted_tokens: 0,
            next_fill_index,
            awaiting_text: true,
            total_text_bytes: 0,
            total_text_tokens: 0,
            chunk_index: 0,
            total_samples: 0,
            truncated: false,
            consecutive_silent: 0,
            started_at: Instant::now(),
        };
        Ok(Self {
            id: SessionId::generate(),
            state: InnerState::Ready(Box::new(active)),
        })
    }

    /// Returns the unique session identifier.
    #[must_use]
    pub const fn id(&self) -> SessionId {
        self.id
    }

    /// Returns the current lifecycle phase.
    #[must_use]
    pub fn phase(&self) -> SessionPhase {
        match &self.state {
            InnerState::Ready(_) => SessionPhase::Ready,
            InnerState::Streaming(_) => SessionPhase::Streaming,
            InnerState::Draining(_) => SessionPhase::Draining,
            InnerState::Closed(reason) => SessionPhase::Closed(*reason),
        }
    }

    /// Feeds an incremental text delta into the bi-streaming session and invokes `on_chunk`
    /// immediately as each 24 kHz [`AudioChunk`] is synthesized (respecting `mix_ratio = [5, 15]`
    /// and `pre_lookahead_len = 3`).
    ///
    /// Returning [`ControlFlow::Break(reason)`] from `on_chunk` aborts synthesis immediately,
    /// releases all KV/HiFT buffers, and transitions the session to
    /// [`SessionPhase::Closed(reason)`].
    ///
    /// Rejects `<|endofprompt|>` injection without corrupting an active session.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::SessionState`] if the session is draining or closed,
    /// [`CosyVoice3Error::Validation`] on forbidden control injection, or
    /// [`CosyVoice3Error::Cancelled`] if `cancel` fires.
    pub fn push_text_with<F>(
        &mut self,
        engine: &CosyVoice3Engine,
        delta: &str,
        cancel: &AtomicBool,
        mut on_chunk: F,
    ) -> Result<()>
    where
        F: FnMut(AudioChunk) -> ControlFlow<CloseReason>,
    {
        if delta.contains(ENDOFPROMPT_MARKER) || delta.contains('\0') {
            return Err(CosyVoice3Error::validation(
                "text_delta",
                "text delta must not contain <|endofprompt|> or NUL",
            ));
        }
        if cancel.load(Ordering::Acquire) {
            self.abort(CloseReason::Cancelled);
            return Err(CosyVoice3Error::Cancelled);
        }

        // Transition Ready -> Streaming while borrowing ActiveState exclusively.
        let taken = std::mem::replace(&mut self.state, InnerState::Closed(CloseReason::Error));
        let mut active = match taken {
            InnerState::Ready(st) | InnerState::Streaming(st) => st,
            other @ (InnerState::Draining(_) | InnerState::Closed(_)) => {
                self.state = other;
                return Err(CosyVoice3Error::SessionState(format!(
                    "push_text rejected in phase {:?}",
                    self.phase()
                )));
            }
        };

        let result = self.step_text_delta(engine, &mut active, delta, cancel, &mut on_chunk);
        match result {
            Ok(ControlFlow::Continue(())) => {
                self.state = InnerState::Streaming(active);
                Ok(())
            }
            Ok(ControlFlow::Break(reason)) => {
                active.clear_buffers();
                self.state = InnerState::Closed(reason);
                Ok(())
            }
            Err(CosyVoice3Error::Cancelled) => {
                active.clear_buffers();
                self.state = InnerState::Closed(CloseReason::Cancelled);
                Err(CosyVoice3Error::Cancelled)
            }
            Err(err) => {
                active.clear_buffers();
                self.state = InnerState::Closed(CloseReason::Error);
                Err(err)
            }
        }
    }

    /// Feeds an incremental text delta into the bi-streaming session and collects any ready
    /// 24 kHz [`AudioChunk`]s.
    ///
    /// For real-time low-latency forwarding while synthesis is still running, prefer
    /// [`Self::push_text_with`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::SessionState`] if the session is draining or closed,
    /// [`CosyVoice3Error::Validation`] on forbidden control injection, or
    /// [`CosyVoice3Error::Cancelled`] if `cancel` fires.
    pub fn push_text(
        &mut self,
        engine: &CosyVoice3Engine,
        delta: &str,
        cancel: &AtomicBool,
    ) -> Result<Vec<AudioChunk>> {
        let mut chunks = Vec::new();
        self.push_text_with(engine, delta, cancel, |chunk| {
            chunks.push(chunk);
            ControlFlow::Continue(())
        })?;
        Ok(chunks)
    }

    fn step_text_delta<F>(
        &self,
        engine: &CosyVoice3Engine,
        st: &mut ActiveState,
        delta: &str,
        cancel: &AtomicBool,
        on_chunk: &mut F,
    ) -> Result<ControlFlow<CloseReason>>
    where
        F: FnMut(AudioChunk) -> ControlFlow<CloseReason>,
    {
        if delta.is_empty() {
            return Ok(ControlFlow::Continue(()));
        }
        let new_bytes = st.total_text_bytes.saturating_add(delta.len());
        if new_bytes > crate::frontend::MAX_TEXT_BYTES {
            return Err(CosyVoice3Error::validation(
                "text_delta",
                format!(
                    "cumulative streaming text exceeds {} bytes",
                    crate::frontend::MAX_TEXT_BYTES
                ),
            ));
        }
        st.total_text_bytes = new_bytes;
        st.pending_text.push_str(delta);
        if st.pending_text.contains(ENDOFPROMPT_MARKER) {
            return Err(CosyVoice3Error::validation(
                "text_delta",
                "raw <|endofprompt|> control token injection is forbidden",
            ));
        }
        let stable_len = split_stable_streaming_prefix(&st.pending_text).0.len();
        if stable_len == 0 {
            return Ok(ControlFlow::Continue(()));
        }
        let stable_chunk: String = st.pending_text.drain(..stable_len).collect();
        let trim_leading = st.total_text_tokens == 0 || st.last_text_ended_space;
        let norm = normalize_streaming_chunk(&stable_chunk, trim_leading, false);
        if norm.is_empty() {
            return Ok(ControlFlow::Continue(()));
        }
        st.last_text_ended_space = norm.ends_with(' ');
        let ids = engine.encode_text_ids(&norm)?;
        st.total_text_tokens = st.total_text_tokens.saturating_add(ids.len());

        let lm = engine.lm();
        let cfg = lm.config();
        let d = cfg.qwen2.hidden_size;
        let mix_t = cfg.mix_ratio[0];
        let mix_s = cfg.mix_ratio[1];
        for &tid in &ids {
            st.text_cache.extend_from_slice(lm.text_embed(tid)?);
        }

        // Interleave remaining prompt speech tokens with text_cache in [mix_t, mix_s] blocks.
        while !st.prompt_speech_rem.is_empty() {
            if st.text_cache.len() >= mix_t * d {
                st.lm_input.extend(st.text_cache.drain(..mix_t * d));
                let take_s = mix_s.min(st.prompt_speech_rem.len());
                for sid in st.prompt_speech_rem.drain(..take_s) {
                    st.lm_input.extend_from_slice(lm.speech_embed(sid)?);
                }
            } else {
                break;
            }
        }

        while st.prompt_speech_rem.is_empty() && st.speech_tokens.len() < HARD_MAX_SPEECH_TOKENS {
            if st.awaiting_text {
                if st.text_cache.len() < mix_t * d {
                    break;
                }
                st.lm_input.extend(st.text_cache.drain(..mix_t * d));
                st.awaiting_text = false;
            }

            // Decode speech tokens until `fill_token` or circuit breaker.
            let mut hit_terminal = false;
            while st.speech_tokens.len() < HARD_MAX_SPEECH_TOKENS {
                if cancel.load(Ordering::Acquire) {
                    return Err(CosyVoice3Error::Cancelled);
                }
                let mut logits = engine.lm_step_logits(&mut st.kv, &st.lm_input)?;
                let top_id = if st.raw_out_tokens.len() == st.next_fill_index {
                    st.next_fill_index += mix_s + 1;
                    cfg.fill_token_id
                } else {
                    ras_sampling(
                        &mut logits,
                        &st.speech_tokens,
                        &st.sampling,
                        cfg.speech_token_size as u32,
                        true,
                        &mut st.rng,
                    )
                };
                if top_id == cfg.fill_token_id {
                    st.next_fill_index = st.raw_out_tokens.len() + mix_s + 1;
                    st.raw_out_tokens.push(top_id);
                    // Clear `lm_input` so the last speech token is never re-fed into KV on the
                    // next text block or on `finish()`.
                    st.lm_input.clear();
                    st.awaiting_text = true;
                    break;
                }
                st.raw_out_tokens.push(top_id);
                if top_id < cfg.speech_token_size as u32 {
                    st.lm_input = lm.speech_embed(top_id)?.to_vec();
                    if is_silent_speech_token(top_id) {
                        st.consecutive_silent += 1;
                        if st.consecutive_silent > MAX_CONSECUTIVE_SILENT_TOKENS {
                            continue;
                        }
                    } else {
                        st.consecutive_silent = 0;
                    }
                    st.speech_tokens.push(top_id);
                } else {
                    st.lm_input.clear();
                    hit_terminal = true;
                    break;
                }
                if let Some(chunk) = Self::maybe_emit_chunk(engine, st, false)?
                    && let ControlFlow::Break(reason) = on_chunk(chunk)
                {
                    return Ok(ControlFlow::Break(reason));
                }
            }
            if hit_terminal {
                break;
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    /// Explicitly transitions the session into [`SessionPhase::Draining`] upon end-of-text,
    /// rejecting any further [`Self::push_text`] deltas while allowing [`Self::finish`] to flush.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::SessionState`] if already draining or closed.
    pub fn begin_drain(&mut self) -> Result<()> {
        let taken = std::mem::replace(&mut self.state, InnerState::Closed(CloseReason::Error));
        match taken {
            InnerState::Ready(st) | InnerState::Streaming(st) => {
                self.state = InnerState::Draining(st);
                Ok(())
            }
            other @ (InnerState::Draining(_) | InnerState::Closed(_)) => {
                self.state = other;
                Err(CosyVoice3Error::SessionState(format!(
                    "begin_drain rejected in phase {:?}",
                    self.phase()
                )))
            }
        }
    }

    /// Signals end-of-text, flushes residual tokens + `task_id`, decodes until EOS, invokes
    /// `on_chunk` immediately for each drained audio chunk, and closes the session releasing all
    /// buffers.
    ///
    /// Returning [`ControlFlow::Break(reason)`] from `on_chunk` aborts drain immediately and
    /// closes the session with `reason`.
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::SessionState`] if already closed or
    /// [`CosyVoice3Error::Cancelled`].
    pub fn finish_with<F>(
        &mut self,
        engine: &CosyVoice3Engine,
        cancel: &AtomicBool,
        mut on_chunk: F,
    ) -> Result<SynthesisStats>
    where
        F: FnMut(AudioChunk) -> ControlFlow<CloseReason>,
    {
        let taken = std::mem::replace(&mut self.state, InnerState::Closed(CloseReason::Error));
        let mut st = match taken {
            InnerState::Ready(st) | InnerState::Streaming(st) | InnerState::Draining(st) => st,
            other @ InnerState::Closed(_) => {
                self.state = other;
                return Err(CosyVoice3Error::SessionState(format!(
                    "finish rejected in phase {:?}",
                    self.phase()
                )));
            }
        };

        let lm = engine.lm();
        let cfg = lm.config();
        // Flush any buffered incomplete text tail through the normalizer + tokenizer before
        // appending `task_id` so cross-chunk numbers/words normalize identically to offline mode.
        if !st.pending_text.is_empty() {
            let tail = std::mem::take(&mut st.pending_text);
            let trim_leading = st.total_text_tokens == 0 || st.last_text_ended_space;
            let norm = normalize_streaming_chunk(&tail, trim_leading, true);
            if !norm.is_empty() {
                st.last_text_ended_space = norm.ends_with(' ');
                let ids = engine.encode_text_ids(&norm)?;
                st.total_text_tokens = st.total_text_tokens.saturating_add(ids.len());
                for &tid in &ids {
                    st.text_cache.extend_from_slice(lm.text_embed(tid)?);
                }
            }
        }
        // Flush any remaining queued text, then append task_id, then remaining prompt speech
        // (matching upstream `[text_cache, task_id, prompt_speech_rem]` ordering).
        st.lm_input.append(&mut st.text_cache);
        st.lm_input
            .extend_from_slice(lm.speech_embed(cfg.task_id_token_id)?);
        for sid in st.prompt_speech_rem.drain(..) {
            st.lm_input.extend_from_slice(lm.speech_embed(sid)?);
        }

        let (min_total, max_total) =
            compute_speech_token_bounds(st.total_text_tokens, &st.sampling);

        let mut hit_eos = false;
        let mut abort_reason: Option<CloseReason> = None;
        while st.speech_tokens.len() < max_total {
            if cancel.load(Ordering::Acquire) {
                st.clear_buffers();
                self.state = InnerState::Closed(CloseReason::Cancelled);
                return Err(CosyVoice3Error::Cancelled);
            }
            let mut logits = engine.lm_step_logits(&mut st.kv, &st.lm_input)?;
            let ignore_eos = st.speech_tokens.len() < min_total;
            let top_id = ras_sampling(
                &mut logits,
                &st.speech_tokens,
                &st.sampling,
                cfg.speech_token_size as u32,
                ignore_eos,
                &mut st.rng,
            );
            st.raw_out_tokens.push(top_id);
            if top_id >= cfg.speech_token_size as u32 {
                hit_eos = true;
                break;
            }
            st.lm_input = lm.speech_embed(top_id)?.to_vec();
            if is_silent_speech_token(top_id) {
                st.consecutive_silent += 1;
                if st.consecutive_silent > MAX_CONSECUTIVE_SILENT_TOKENS {
                    continue;
                }
            } else {
                st.consecutive_silent = 0;
            }
            st.speech_tokens.push(top_id);
            if let Some(chunk) = Self::maybe_emit_chunk(engine, &mut st, false)?
                && let ControlFlow::Break(reason) = on_chunk(chunk)
            {
                abort_reason = Some(reason);
                break;
            }
        }
        st.truncated = !hit_eos;

        if abort_reason.is_none()
            && !st.speech_tokens.is_empty()
            && let Some(final_chunk) = Self::maybe_emit_chunk(engine, &mut st, true)?
            && let ControlFlow::Break(reason) = on_chunk(final_chunk)
        {
            abort_reason = Some(reason);
        }

        let elapsed_ms = st.started_at.elapsed().as_secs_f64() * 1_000.0;
        let sr = engine.sample_rate();
        let audio_secs = (st.total_samples as f64) / f64::from(sr);
        let rtf = if audio_secs > 1e-6 {
            (elapsed_ms / 1_000.0) / audio_secs
        } else {
            0.0
        };
        let stats = SynthesisStats {
            sample_rate: sr,
            speech_tokens: st.speech_tokens.len(),
            mel_frames: st.speech_tokens.len() * engine.config().token_mel_ratio,
            audio_samples: st.total_samples,
            truncated: st.truncated,
            elapsed_ms,
            rtf,
        };

        st.clear_buffers();
        self.state = InnerState::Closed(abort_reason.unwrap_or(CloseReason::Completed));
        Ok(stats)
    }

    /// Signals end-of-text, flushes residual tokens + `task_id`, decodes until EOS, collects
    /// drained audio chunks, and closes the session releasing all buffers.
    ///
    /// For real-time low-latency forwarding during drain, prefer [`Self::finish_with`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::SessionState`] if already closed or
    /// [`CosyVoice3Error::Cancelled`].
    pub fn finish(
        &mut self,
        engine: &CosyVoice3Engine,
        cancel: &AtomicBool,
    ) -> Result<(Vec<AudioChunk>, SynthesisStats)> {
        let mut chunks = Vec::new();
        let stats = self.finish_with(engine, cancel, |chunk| {
            chunks.push(chunk);
            ControlFlow::Continue(())
        })?;
        Ok((chunks, stats))
    }

    /// Immediately aborts the session and releases all KV, token-ring, and HiFT buffers.
    pub fn abort(&mut self, reason: CloseReason) {
        let taken = std::mem::replace(&mut self.state, InnerState::Closed(reason));
        match taken {
            InnerState::Ready(mut st)
            | InnerState::Streaming(mut st)
            | InnerState::Draining(mut st) => {
                st.clear_buffers();
            }
            InnerState::Closed(_) => {}
        }
    }

    fn maybe_emit_chunk(
        engine: &CosyVoice3Engine,
        st: &mut ActiveState,
        finalize: bool,
    ) -> Result<Option<AudioChunk>> {
        let chunk_toks = engine.config().chunk_size;
        let look = engine.config().flow.pre_lookahead_len;
        let ratio = engine.config().token_mel_ratio;
        // Align the first streaming chunk to DiT's `static_chunk_size` boundary (matching
        // upstream `CosyVoice3Model.tts`: `prompt_token_pad = ceil(prompt_len / chunk_size) *
        // chunk_size - prompt_len`) so every nonfinal chunk ends on an exact DiT chunk boundary
        // with zero split-chunk attention recomputation discontinuity.
        let aligned_prompt_toks = st
            .profile
            .prompt_speech_tokens
            .len()
            .min(st.profile.prompt_mel_frames / ratio);
        let prompt_token_pad = if st.emitted_tokens == 0 && aligned_prompt_toks > 0 {
            aligned_prompt_toks
                .div_ceil(chunk_toks)
                .saturating_mul(chunk_toks)
                .saturating_sub(aligned_prompt_toks)
        } else {
            0
        };
        let this_chunk_toks = chunk_toks + prompt_token_pad;
        let available = st.speech_tokens.len().saturating_sub(st.emitted_tokens);
        if !finalize && available < this_chunk_toks + look {
            return Ok(None);
        }
        if finalize
            && available == 0
            && st.hift_state.overlap_mel.is_empty()
            && st.hift_state.overlap_tail.is_empty()
        {
            return Ok(None);
        }
        let target_end = if finalize {
            st.speech_tokens.len()
        } else {
            st.emitted_tokens + this_chunk_toks + look
        };
        let (mel, mel_frames) = engine.flow_infer_mel_cached(
            &st.speech_tokens[..target_end],
            &st.profile.prompt_speech_tokens,
            &st.profile.prompt_mel,
            st.profile.prompt_mel_frames,
            &st.profile.speaker_embedding,
            true,
            finalize,
            Some(&mut st.flow_cache),
        )?;
        let mel_dim = engine.config().flow.output_size;
        let skip_frames = (st.emitted_tokens * ratio).min(mel_frames);
        let new_frames = mel_frames.saturating_sub(skip_frames);
        let pcm = if new_frames > 0 || (finalize && !st.hift_state.overlap_mel.is_empty()) {
            engine.hift_synthesize(
                &mel[skip_frames * mel_dim..],
                new_frames,
                finalize,
                Some(&mut st.hift_state),
            )?
        } else {
            st.hift_state.overlap_mel.clear();
            std::mem::take(&mut st.hift_state.overlap_tail)
        };

        st.emitted_tokens = if finalize {
            st.speech_tokens.len()
        } else {
            st.emitted_tokens + this_chunk_toks
        };
        st.total_samples = st.total_samples.saturating_add(pcm.len());
        let idx = st.chunk_index;
        st.chunk_index += 1;
        Ok(Some(AudioChunk {
            chunk_index: idx,
            sample_rate: engine.sample_rate(),
            samples: pcm,
            is_final: finalize,
        }))
    }
}

impl Drop for BiStreamSession {
    fn drop(&mut self) {
        if !matches!(self.state, InnerState::Closed(_)) {
            self.abort(CloseReason::Cancelled);
        }
    }
}
