//! Per-request slot state machine (`SlotPhase`, `ActiveSlot`) owned by `NemotronBatchActor`.
#![forbid(unsafe_code)]

use std::{collections::VecDeque, sync::atomic::Ordering, time::Instant};

use tensa_nemotron::{
    FinishReason, GenerationResult, IncrementalDecoder, NemotronCache, NemotronChannelParser,
    NemotronError, NgramLoopBreaker, NgramSpecDrafter, StreamDelta, TokenSampler, ToolCallRecord,
};

use super::{NemotronMetrics, NemotronStreamEvent, actor::ActorRequest, map_nemotron_err};
use crate::chat_runtime::StopSequenceTracker;

pub(super) enum SlotPhase {
    Prefilling {
        offset: usize,
        turn_boundaries: Vec<usize>,
        next_boundary_idx: usize,
    },
    Decoding {
        pending_tokens: VecDeque<u32>,
        first_tok_emitted: bool,
        decode_start: Instant,
        ttft_ms: f64,
        drafter: NgramSpecDrafter,
        full_history: Vec<u32>,
        spec_eligible: bool,
        pure_greedy: bool,
        gpu_topk_k: Option<usize>,
    },
}

pub(super) struct ActiveSlot {
    pub id: u64,
    pub req: ActorRequest,
    pub cache: NemotronCache<tensa::DefaultBackend>,
    pub cached_prompt_tokens: usize,
    pub sampler: TokenSampler,
    pub parser: NemotronChannelParser,
    pub stop_filter: StopSequenceTracker,
    pub loop_breaker: Option<NgramLoopBreaker>,
    pub decoder: IncrementalDecoder,
    pub reasoning: String,
    pub text: String,
    pub tool_calls: Vec<ToolCallRecord>,
    pub generated_tokens: Vec<u32>,
    pub phase: SlotPhase,
}

impl ActiveSlot {
    pub(super) fn is_cancelled(&self) -> bool {
        self.req.cancel.load(Ordering::Relaxed)
    }

    pub(super) fn transition_to_decoding(&mut self, first_tok: u32) {
        let ttft_ms = self.req.started.elapsed().as_secs_f64() * 1000.0;
        let pure_greedy = self.req.options.sampling.is_pure_greedy();
        let gpu_topk_k = self.req.options.sampling.gpu_topk_k();
        let spec_eligible =
            self.req.options.enable_speculative && (pure_greedy || gpu_topk_k.is_some());
        let full_history = if spec_eligible {
            let mut h = Vec::with_capacity(
                self.req.prompt_tokens.len() + self.req.options.max_tokens.min(4096),
            );
            h.extend_from_slice(&self.req.prompt_tokens);
            h
        } else {
            Vec::new()
        };
        let mut pending_tokens = VecDeque::with_capacity(4);
        pending_tokens.push_back(first_tok);
        self.phase = SlotPhase::Decoding {
            pending_tokens,
            first_tok_emitted: false,
            decode_start: Instant::now(),
            ttft_ms,
            drafter: NgramSpecDrafter::default(),
            full_history,
            spec_eligible,
            pure_greedy,
            gpu_topk_k,
        };
    }

    /// Transitions into decoding and immediately flushes `first_tok` to the SSE channel so
    /// streaming clients receive TTFT without waiting for sibling prefill waves. Returns
    /// `Ok(Some(reason))` if `first_tok` itself terminates generation (EOS / `max_tokens == 1`).
    pub(super) fn transition_to_decoding_and_flush(
        &mut self,
        first_tok: u32,
        eos_ids: &[u32],
    ) -> Result<Option<FinishReason>, NemotronError> {
        self.transition_to_decoding(first_tok);
        let outcome = self.consume_token(first_tok, eos_ids)?;
        if outcome.is_none()
            && let SlotPhase::Decoding {
                ref mut first_tok_emitted,
                ..
            } = self.phase
        {
            *first_tok_emitted = true;
        }
        Ok(outcome)
    }

    fn emit_chunk(&mut self, chunk: &str) {
        for delta in self.parser.push(chunk) {
            self.record_and_send(delta);
        }
    }

    fn record_and_send(&mut self, delta: StreamDelta) {
        match &delta {
            StreamDelta::Reasoning(s) => self.reasoning.push_str(s),
            StreamDelta::Text(s) => self.text.push_str(s),
            StreamDelta::ToolCall(tc) => self.tool_calls.push(tc.clone()),
            _ => {}
        }
        match self.req.tx.try_send(NemotronStreamEvent::Delta(delta)) {
            Ok(()) => {}
            Err(tokio::sync::mpsc::error::TrySendError::Full(ev)) => {
                if self.req.tx.blocking_send(ev).is_err() {
                    self.req.cancel.store(true, Ordering::Relaxed);
                }
            }
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                self.req.cancel.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Consumes one newly generated token from `pending_tokens`, emits UTF-8/channel deltas,
    /// and returns `Some(FinishReason)` if this slot has reached a terminal stop condition.
    pub(super) fn consume_token(
        &mut self,
        cur_tok: u32,
        eos_ids: &[u32],
    ) -> Result<Option<FinishReason>, NemotronError> {
        if self.is_cancelled() {
            return Ok(Some(FinishReason::Cancelled));
        }
        if eos_ids.contains(&cur_tok) {
            return Ok(Some(if self.tool_calls.is_empty() {
                FinishReason::Stop
            } else {
                FinishReason::ToolCalls
            }));
        }

        self.generated_tokens.push(cur_tok);
        if let SlotPhase::Decoding {
            spec_eligible: true,
            ref mut full_history,
            ..
        } = self.phase
        {
            full_history.push(cur_tok);
        }

        let piece = self.decoder.push(cur_tok)?;
        if !piece.is_empty() {
            let (safe, hit_stop) = self.stop_filter.push(&piece);
            if !safe.is_empty() {
                self.emit_chunk(&safe);
            }
            if hit_stop {
                return Ok(Some(FinishReason::StopSequence));
            }
        }
        if let Some(ref mut lb) = self.loop_breaker
            && lb.push(cur_tok)
        {
            return Ok(Some(FinishReason::RepetitionLoop));
        }
        if self.generated_tokens.len() >= self.req.options.max_tokens {
            return Ok(Some(FinishReason::Length));
        }
        if self.cache.seq_len() >= self.cache.max_context() {
            return Ok(Some(FinishReason::Length));
        }
        Ok(None)
    }

    pub(super) fn finish_and_send(
        mut self,
        mut finish_reason: FinishReason,
        metrics: &NemotronMetrics,
    ) -> NemotronCache<tensa::DefaultBackend> {
        if finish_reason != FinishReason::Cancelled {
            if let Ok(tail_utf8) = self.decoder.flush()
                && !tail_utf8.is_empty()
            {
                let (safe, _) = self.stop_filter.push(&tail_utf8);
                if !safe.is_empty() {
                    self.emit_chunk(&safe);
                }
            }
            let tail_stop = self.stop_filter.finish();
            if !tail_stop.is_empty() {
                self.emit_chunk(&tail_stop);
            }
            for delta in self.parser.finish() {
                self.record_and_send(delta);
            }
            if finish_reason == FinishReason::Stop && !self.tool_calls.is_empty() {
                finish_reason = FinishReason::ToolCalls;
            }
        }

        let (ttft_ms, decode_tok_s) = match &self.phase {
            SlotPhase::Decoding {
                decode_start,
                ttft_ms,
                ..
            } => {
                let secs = decode_start.elapsed().as_secs_f64();
                let toks = self.generated_tokens.len().saturating_sub(1);
                let rate = if toks > 0 && secs > 0.0 {
                    toks as f64 / secs
                } else {
                    0.0
                };
                (*ttft_ms, rate)
            }
            SlotPhase::Prefilling { .. } => {
                (self.req.started.elapsed().as_secs_f64() * 1000.0, 0.0)
            }
        };

        let res = GenerationResult {
            reasoning: self.reasoning,
            text: self.text,
            tool_calls: self.tool_calls,
            finish_reason,
            prompt_tokens: self.req.prompt_tokens.len(),
            cached_prompt_tokens: self.cached_prompt_tokens,
            completion_tokens: self.generated_tokens.len(),
            ttft_ms,
            decode_tok_s,
        };
        if finish_reason == FinishReason::Cancelled {
            metrics.record_cancelled();
        } else {
            metrics.record_generation(&res, self.req.started.elapsed());
        }
        let _ = self.req.tx.blocking_send(NemotronStreamEvent::Done(res));
        self.cache
    }

    pub(super) fn fail_and_send(
        self,
        err: NemotronError,
        metrics: &NemotronMetrics,
    ) -> NemotronCache<tensa::DefaultBackend> {
        metrics.record_failure();
        let _ = self
            .req
            .tx
            .blocking_send(NemotronStreamEvent::Error(map_nemotron_err(err)));
        self.cache
    }
}
