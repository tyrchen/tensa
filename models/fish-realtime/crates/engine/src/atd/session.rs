//! Single-session streaming turn-detection driver (`AtdStreamingSession`, `clade:RFC-134`).
//!
//! Mirrors `fishaudio/realtime1-mini-atd/streaming_engine.py`:
//! - Continuous 16 kHz STFT + 300-frame causal encoder window
//! - Optional 4-chunk digital silence preroll (`1.28 s`)
//! - 8 tokens per 320 ms chunk with persistent hybrid KV/GDN cache
//! - Two-chunk aggregator + turn state machine + automatic soft/hard context reset

use std::{sync::Arc, time::Instant};

use serde::{Deserialize, Serialize};
use tensa_core::Backend;

use crate::{
    atd::{
        decode_chain::{
            AggregatorParams, SessionReset, SessionResetPolicy, TurnStateMachine, TurnToken,
            TwoChunkAggregator,
        },
        error::{FishAtdError, Result},
        model::{AtdCache, CHUNK_TOKENS, FishAtdModel},
    },
    audio_encoder::{
        CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioBackend, StreamingLogMel,
        chunk_available_at_samples,
    },
};

/// Output of one 320 ms ATD session chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkResult {
    /// 0-based session chunk index (excludes preroll chunks).
    pub chunk: usize,
    /// 0-based engine chunk index (includes preroll chunks).
    pub engine_chunk: usize,
    /// Chunks elapsed since the last context reset.
    pub ctx_chunk: usize,
    /// End timestamp of this chunk in seconds on the caller's audio clock.
    pub t_end_s: f64,
    /// Raw argmax token over the 8 turn classes.
    pub raw_token: TurnToken,
    /// Output token after [`TwoChunkAggregator`].
    pub aggregated_token: TurnToken,
    /// Final grammar-enforced token after [`TurnStateMachine`].
    pub decoded_token: TurnToken,
    /// Optional rule fired by the aggregator.
    pub aggregator_rule: Option<&'static str>,
    /// Optional rule fired by the turn state machine.
    pub state_machine_rule: Option<&'static str>,
    /// Raw 8-class turn logits.
    pub logits: [f32; 8],
    /// Softmax 8-class turn probabilities.
    pub probs: [f32; 8],
    /// Wall-clock forward pass latency in milliseconds.
    pub step_ms: f64,
    /// Non-`None` if this chunk triggered a soft or hard context reset.
    pub reset_due: Option<SessionReset>,
}

/// Options customizing one [`AtdStreamingSession`].
#[derive(Debug, Clone)]
pub struct AtdSessionOptions {
    /// Number of digital-silence preroll chunks (`4` by default).
    pub preroll_chunks: usize,
    /// Initial background state token (`TurnToken::BgSilent` by default).
    pub initial_state: TurnToken,
    /// Automatically execute context reset when [`SessionResetPolicy`] fires (`true` by default).
    pub auto_reset: bool,
    /// Optional override for `soft_reset_chunks`.
    pub soft_reset_chunks: Option<usize>,
    /// Optional override for `hard_reset_chunks`.
    pub hard_reset_chunks: Option<usize>,
    /// Optional override for `reset_quiet_chunks`.
    pub reset_quiet_chunks: Option<usize>,
}

impl Default for AtdSessionOptions {
    fn default() -> Self {
        Self {
            preroll_chunks: 4,
            initial_state: TurnToken::BgSilent,
            auto_reset: true,
            soft_reset_chunks: None,
            hard_reset_chunks: None,
            reset_quiet_chunks: None,
        }
    }
}

/// Stateful per-call streaming ATD session sharing one GPU-resident [`FishAtdModel`].
#[derive(Debug)]
pub struct AtdStreamingSession<B: Backend> {
    model: Arc<FishAtdModel<B>>,
    cache: AtdCache<B>,
    mel: StreamingLogMel,
    options: AtdSessionOptions,
    soft_reset: usize,
    hard_reset: usize,
    next_token_id: u32,
    engine_chunk: usize,
    ctx_chunk: usize,
    ctx_start_chunk: usize,
    session_chunk: usize,
    n_no_onset_idle: usize,
    preroll_fed: usize,
    preroll_head_done: bool,
    preroll_tail_done: bool,
    aggregator: TwoChunkAggregator,
    state_machine: TurnStateMachine,
    reset_policy: SessionResetPolicy,
}

impl<B: FishAudioBackend> AtdStreamingSession<B> {
    /// Creates a new streaming ATD session bound to `model`.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError`] if options fail validation or GPU cache allocation fails.
    pub fn new(model: Arc<FishAtdModel<B>>, options: AtdSessionOptions) -> Result<Self> {
        if !options.initial_state.is_background() {
            return Err(FishAtdError::InvalidArg {
                field: "initial_state",
                reason: format!("expected background token, got {}", options.initial_state),
            });
        }
        let td = &model.config().turn_detection;
        let dd = &td.decode_defaults;
        let max_hard = dd.hard_reset_chunks.min(td.max_chunks).min(2000);
        let hard_reset = options.hard_reset_chunks.unwrap_or(max_hard);
        if hard_reset > max_hard {
            return Err(FishAtdError::InvalidArg {
                field: "hard_reset_chunks",
                reason: format!("hard_reset_chunks ({hard_reset}) exceeds max ({max_hard})"),
            });
        }
        let soft_reset = options.soft_reset_chunks.unwrap_or(dd.soft_reset_chunks);
        let quiet_reset = options.reset_quiet_chunks.unwrap_or(dd.reset_quiet_chunks);

        let cache = model.new_cache(hard_reset)?;
        let mel = StreamingLogMel::new(td.mel_calibration.clone())?;
        let agg_params = AggregatorParams::from_defaults(dd)?;
        let aggregator = TwoChunkAggregator::new(agg_params)?;
        let state_machine =
            TurnStateMachine::new(dd.k_confirm, dd.max_silent_chunks, dd.confirm_extra_chunks);
        let reset_policy =
            SessionResetPolicy::new(hard_reset, soft_reset, quiet_reset, options.initial_state)?;
        let next_token_id = td.turn_token_ids[options.initial_state.index()];
        let preroll_tail_done = options.preroll_chunks == 0;

        Ok(Self {
            model,
            cache,
            mel,
            options,
            soft_reset,
            hard_reset,
            next_token_id,
            engine_chunk: 0,
            ctx_chunk: 0,
            ctx_start_chunk: 0,
            session_chunk: 0,
            n_no_onset_idle: 0,
            preroll_fed: 0,
            preroll_head_done: false,
            preroll_tail_done,
            aggregator,
            state_machine,
            reset_policy,
        })
    }

    /// Resets the entire session (audio clock, GPU cache, and decode chain).
    ///
    /// # Errors
    ///
    /// Propagates GPU cache reset errors.
    pub fn reset(&mut self) -> Result<()> {
        let td = &self.model.config().turn_detection;
        self.mel = StreamingLogMel::new(td.mel_calibration.clone())?;
        self.cache.reset(self.model.device().as_ref())?;
        self.next_token_id = td.turn_token_ids[self.options.initial_state.index()];
        self.engine_chunk = 0;
        self.ctx_chunk = 0;
        self.ctx_start_chunk = 0;
        self.session_chunk = 0;
        self.n_no_onset_idle = 0;
        self.preroll_fed = 0;
        self.preroll_head_done = false;
        self.preroll_tail_done = self.options.preroll_chunks == 0;
        self.aggregator.reset();
        self.state_machine.reset();
        self.reset_policy.reset(Some(self.options.initial_state));
        Ok(())
    }

    /// Resets only the KV/GDN model context while keeping the continuous audio clock intact.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError::InvalidArg`] if `prefix` is not a background token, or
    /// [`FishAtdError::SessionState`] if preroll has not completed.
    pub fn reset_context(&mut self, prefix: TurnToken) -> Result<()> {
        if !prefix.is_background() {
            return Err(FishAtdError::InvalidArg {
                field: "prefix",
                reason: format!("expected background token, got {prefix}"),
            });
        }
        if !self.preroll_tail_done {
            return Err(FishAtdError::SessionState(
                "cannot call reset_context before preroll completes".to_owned(),
            ));
        }
        self.cache.reset(self.model.device().as_ref())?;
        self.next_token_id = self.model.config().turn_detection.turn_token_ids[prefix.index()];
        self.ctx_start_chunk = self.engine_chunk;
        self.ctx_chunk = 0;
        self.mel.trim_before(self.ctx_start_chunk * CHUNK_FRAMES);
        self.reset_policy.reset(Some(prefix));
        if !self.state_machine.in_turn() {
            self.aggregator.reset();
            self.state_machine.reset();
        }
        Ok(())
    }

    /// Returns the soft and hard reset limits `(soft, hard)`.
    #[must_use]
    pub const fn reset_limits(&self) -> (usize, usize) {
        (self.soft_reset, self.hard_reset)
    }

    /// Runs engine chunks `0 .. preroll_chunks - 1` of digital zeros.
    ///
    /// # Errors
    ///
    /// Propagates forward-pass or state errors.
    pub fn run_preroll_head(&mut self) -> Result<()> {
        if self.preroll_head_done || self.options.preroll_chunks == 0 {
            return Ok(());
        }
        let mut fed = 0_usize;
        for j in 0..self.options.preroll_chunks.saturating_sub(1) {
            let need = chunk_available_at_samples(j);
            let zeros = vec![0.0_f32; need - fed];
            let _ = self.forward_one_chunk(&zeros, false)?;
            fed = need;
        }
        self.preroll_fed = fed;
        self.preroll_head_done = true;
        Ok(())
    }

    /// Runs engine chunk `preroll_chunks - 1` combining remaining zeros + caller's first 240
    /// overhang samples.
    ///
    /// # Errors
    ///
    /// Propagates validation or forward-pass errors.
    pub fn run_preroll_tail(&mut self, caller_head_240: &[f32]) -> Result<()> {
        if self.preroll_tail_done {
            return Ok(());
        }
        if caller_head_240.len() != CHUNK_OVERHANG_SAMPLES {
            return Err(FishAtdError::InvalidArg {
                field: "caller_head_240",
                reason: format!(
                    "expected {CHUNK_OVERHANG_SAMPLES} samples, got {}",
                    caller_head_240.len()
                ),
            });
        }
        if !self.preroll_head_done {
            self.run_preroll_head()?;
        }
        let n_zeros = self.options.preroll_chunks * CHUNK_SAMPLES - self.preroll_fed;
        let mut samples = vec![0.0_f32; n_zeros + CHUNK_OVERHANG_SAMPLES];
        samples[n_zeros..].copy_from_slice(caller_head_240);
        let _ = self.forward_one_chunk(&samples, false)?;
        self.reset_policy.set_ctx_chunks(self.ctx_chunk);
        self.preroll_tail_done = true;
        Ok(())
    }

    fn forward_one_chunk(
        &mut self,
        pcm_new: &[f32],
        playing: bool,
    ) -> Result<(TurnToken, [f32; 8], [f32; 8], f64)> {
        if self.ctx_chunk >= self.hard_reset {
            return Err(FishAtdError::SessionState(format!(
                "context chunk {} reached hard_reset_chunks ({})",
                self.ctx_chunk, self.hard_reset
            )));
        }
        if !pcm_new.is_empty() {
            self.mel.append(pcm_new)?;
        }
        let td = &self.model.config().turn_detection;
        let window = self
            .mel
            .history_window(
                self.engine_chunk,
                td.chunk_frames,
                self.ctx_start_chunk * CHUNK_FRAMES,
            )?
            .ok_or_else(|| {
                FishAtdError::SessionState(format!(
                    "engine chunk {}: only {} mel frames final (need {})",
                    self.engine_chunk,
                    self.mel.frames_final(),
                    (self.engine_chunk + 1) * CHUNK_FRAMES
                ))
            })?;

        let state_id = if playing {
            td.state_token_ids.playing
        } else {
            td.state_token_ids.idle
        };
        let ids: [u32; CHUNK_TOKENS] = [
            self.next_token_id,
            td.audio_start_token_id,
            td.audio_pad_token_id,
            td.audio_pad_token_id,
            td.audio_pad_token_id,
            td.audio_pad_token_id,
            td.audio_end_token_id,
            state_id,
        ];

        let t0 = Instant::now();
        let logits = self.model.forward_chunk(&mut self.cache, ids, &window)?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let probs = softmax_8(logits);
        let mut best_idx = 0_usize;
        for i in 1..8 {
            if logits[i] > logits[best_idx] {
                best_idx = i;
            }
        }
        let raw_token = TurnToken::from_index(best_idx).unwrap_or(TurnToken::BgSilent);
        self.next_token_id = td.turn_slot_token_id;
        self.engine_chunk += 1;
        self.ctx_chunk += 1;

        Ok((raw_token, logits, probs, step_ms))
    }

    /// Advances the session by one 320 ms chunk.
    ///
    /// On chunk 0 (when `preroll_chunks > 0`), pass the caller's first `5360` samples
    /// (`5120 + 240`): preroll automatically consumes `pcm_new[..240]` and chunk 0 consumes
    /// `pcm_new[240..]`. Subsequent chunks take `5120` samples each.
    ///
    /// # Errors
    ///
    /// Returns [`FishAtdError`] on sample count mismatch, non-finite audio, or GPU failure.
    pub fn step(&mut self, pcm_new: &[f32], playing: bool) -> Result<ChunkResult> {
        let needs_preroll = self.options.preroll_chunks > 0 && !self.preroll_tail_done;
        let expected = if needs_preroll {
            CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
        } else {
            chunk_available_at_samples(self.engine_chunk).saturating_sub(self.mel.samples_seen())
        };
        if pcm_new.len() != expected {
            return Err(FishAtdError::InvalidArg {
                field: "pcm_new",
                reason: format!(
                    "expected {expected} samples for session chunk {}, got {}",
                    self.session_chunk,
                    pcm_new.len()
                ),
            });
        }

        let payload = if needs_preroll {
            self.run_preroll_tail(&pcm_new[..CHUNK_OVERHANG_SAMPLES])?;
            &pcm_new[CHUNK_OVERHANG_SAMPLES..]
        } else {
            pcm_new
        };

        let (raw_token, logits, probs, step_ms) = self.forward_one_chunk(payload, playing)?;
        let (aggregated_token, aggregator_rule) = self.aggregator.step(raw_token, probs);
        let (decoded_token, state_machine_rule) = self.state_machine.step(aggregated_token);

        if decoded_token.is_voice() || self.state_machine.in_turn() {
            self.n_no_onset_idle = 0;
        } else {
            self.n_no_onset_idle += 1;
        }
        let n_no_onset = if self.state_machine.in_turn() {
            self.state_machine.n_no_onset()
        } else {
            self.n_no_onset_idle
        };

        let reset_due = self.reset_policy.check_after_chunk(
            raw_token,
            !self.state_machine.in_turn(),
            n_no_onset,
        );
        if let Some(due) = reset_due
            && self.options.auto_reset
        {
            self.reset_context(due.prefix)?;
        }

        let chunk = self.session_chunk;
        self.session_chunk += 1;
        let t_end_s =
            ((chunk + 1) as f64) * f64::from(self.model.config().turn_detection.chunk_duration_sec);

        Ok(ChunkResult {
            chunk,
            engine_chunk: self.engine_chunk - 1,
            ctx_chunk: self.ctx_chunk,
            t_end_s,
            raw_token,
            aggregated_token,
            decoded_token,
            aggregator_rule,
            state_machine_rule,
            logits,
            probs,
            step_ms,
            reset_due,
        })
    }
}

fn softmax_8(logits: [f32; 8]) -> [f32; 8] {
    let mut max_v = f32::NEG_INFINITY;
    for &v in &logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut exps = [0.0_f32; 8];
    let mut sum = 0.0_f32;
    for i in 0..8 {
        let e = (logits[i] - max_v).exp();
        exps[i] = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for e in &mut exps {
        *e *= inv;
    }
    exps
}
