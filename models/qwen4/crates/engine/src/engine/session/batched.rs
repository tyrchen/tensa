use std::sync::atomic::{AtomicBool, Ordering};

use tensa_qwen4_backend::{Backend, Placement};

use super::{
    BatchedDFlash2Slot, BatchedSlotPrep, SingleDecodeState, StreamPhase, StreamSession,
    StreamStepOutcome,
};
use crate::{
    core::FinishReason,
    engine::{
        cache::ModelCache,
        error::{EngineError, Result},
        model::{BatchedMtpSlotOutcome, Qwen4Model},
        mtp::{GrammarDriver, MaskAction},
    },
};

impl<B: Backend> StreamSession<B> {
    /// Transitions a session cleanly into continuous-batching decode (flushing any deferred MTP
    /// partial rollback and dropping unaligned MTP KV state so prefix-cache reuse stays drift-free)
    /// and prepares its input token + optional penalty/grammar GPU buffers for the next batched
    /// iteration.
    ///
    /// # Errors
    ///
    /// Propagates GPU or grammar errors.
    pub fn prepare_batched_slot(
        &mut self,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
        grammar: Option<&mut dyn GrammarDriver>,
    ) -> Result<BatchedSlotPrep<B>> {
        // Zero-allocation transition `DecodeMtpPending -> DecodeSingle`: preserves aligned
        // `cache.mtp_layer` and `cache.last_h` directly for zero-copy Batched MTP (`B >= 2`)!
        if let StreamPhase::DecodeMtpPending {
            last_tok,
            decode_start,
        } = self.phase
        {
            let in_buf = model.ctx.alloc_buffer(4, Placement::Host)?;
            self.phase = StreamPhase::DecodeSingle(Box::new(SingleDecodeState {
                decode_scratch: None,
                in_buf,
                last_tok,
                decode_start,
                prior_mtp_used: false,
                prior_drafted: 0,
                prior_accepted: 0,
                prior_verify_cycles: 0,
                dflash2: None,
            }));
        }

        // Transition `DecodeMtp -> DecodeSingle` cleanly on first batched step: flush any
        // deferred rollback and sync remaining accepted drafts via `finalize_mtp_state` so
        // `cache.mtp_layer` and `cache.last_h` remain 100% aligned for zero-copy Batched MTP
        // (`B >= 2`) even when a request ran solo MTP steps before concurrent peers arrived!
        if matches!(self.phase, StreamPhase::DecodeMtp(_)) {
            let prev = std::mem::replace(&mut self.phase, StreamPhase::Finished);
            if let StreamPhase::DecodeMtp(mut mtp_st) = prev {
                self.finalize_mtp_state(model, cache, &mut mtp_st)?;
                let in_buf = model.ctx.alloc_buffer(4, Placement::Host)?;
                self.phase = StreamPhase::DecodeSingle(Box::new(SingleDecodeState {
                    decode_scratch: None,
                    in_buf,
                    last_tok: mtp_st.last_committed_tok,
                    decode_start: mtp_st.decode_start,
                    prior_mtp_used: mtp_st.verify_cycles > 0,
                    prior_drafted: mtp_st.total_drafted,
                    prior_accepted: mtp_st.total_accepted,
                    prior_verify_cycles: mtp_st.verify_cycles,
                    dflash2: None,
                }));
            }
        }

        // Transition `DecodeDFlash2 -> DecodeSingle` cleanly when concurrent peers arrive for
        // continuous batching (`B >= 2`): flush deferred rollback, preserve the isolated RING8
        // `DFlash2Session` so Batched Continuous-Batching DFlash2 (`B = 2..=8`) runs with zero
        // warm-up penalty (`clade:DES-477` V4-P4)!
        if matches!(self.phase, StreamPhase::DecodeDFlash2(_)) {
            let prev = std::mem::replace(&mut self.phase, StreamPhase::Finished);
            if let StreamPhase::DecodeDFlash2(mut df_st) = prev {
                self.finalize_dflash2_state(model, cache, &mut df_st)?;
                cache.mtp_layer = None;
                cache.last_h = None;
                let in_buf = model.ctx.alloc_buffer(4, Placement::Host)?;
                self.phase = StreamPhase::DecodeSingle(Box::new(SingleDecodeState {
                    decode_scratch: None,
                    in_buf,
                    last_tok: df_st.last_committed_tok,
                    decode_start: df_st.decode_start,
                    prior_mtp_used: df_st.verify_cycles > 0,
                    prior_drafted: df_st.total_drafted,
                    prior_accepted: df_st.total_accepted,
                    prior_verify_cycles: df_st.verify_cycles,
                    dflash2: Some(Box::new(BatchedDFlash2Slot {
                        df_sess: df_st.df_sess,
                        tail_ctx: df_st.tail_ctx,
                        keep_ctx: df_st.keep_ctx,
                    })),
                }));
            }
        }

        let (last_tok, decode_start, prior_mtp, prior_drafted, prior_accepted, prior_cycles) =
            match &self.phase {
                StreamPhase::DecodeSingle(st) => (
                    st.last_tok,
                    st.decode_start,
                    st.prior_mtp_used,
                    st.prior_drafted,
                    st.prior_accepted,
                    st.prior_verify_cycles,
                ),
                _ => {
                    return Ok(BatchedSlotPrep::Finished(self.make_stats(
                        0.0,
                        FinishReason::Stop,
                        false,
                        0,
                        0,
                        0,
                    )));
                }
            };

        if cancel.load(Ordering::Relaxed) {
            let stats = self.make_stats(
                decode_start.elapsed().as_secs_f64(),
                FinishReason::Cancelled,
                prior_mtp,
                prior_drafted,
                prior_accepted,
                prior_cycles,
            );
            self.phase = StreamPhase::Finished;
            return Ok(BatchedSlotPrep::Finished(stats));
        }
        if self.generated_ids.len() >= self.max_new_tokens {
            let stats = self.make_stats(
                decode_start.elapsed().as_secs_f64(),
                FinishReason::Length,
                prior_mtp,
                prior_drafted,
                prior_accepted,
                prior_cycles,
            );
            self.phase = StreamPhase::Finished;
            return Ok(BatchedSlotPrep::Finished(stats));
        }

        let grammar_mask = if let Some(drv) = grammar {
            match drv.next_mask().map_err(EngineError::InvalidInput)? {
                MaskAction::Unconstrained => None,
                MaskAction::Bitmask(words) => {
                    let mw = u32::try_from(words.len()).unwrap_or(0);
                    Some((model.ctx.buffer_from_slice(&words)?, mw))
                }
                MaskAction::Stop => {
                    let stats = self.make_stats(
                        decode_start.elapsed().as_secs_f64(),
                        FinishReason::Stop,
                        prior_mtp,
                        prior_drafted,
                        prior_accepted,
                        prior_cycles,
                    );
                    self.phase = StreamPhase::Finished;
                    return Ok(BatchedSlotPrep::Finished(stats));
                }
            }
        } else {
            None
        };

        let penalty_bufs = if self.sampling.has_penalties() {
            model.build_penalty_bufs(&self.freq_map)?
        } else {
            None
        };
        let input_token = i32::try_from(last_tok).unwrap_or(0);
        let step_seed = self.next_seed();
        Ok(BatchedSlotPrep::Ready {
            input_token,
            sampling: self.sampling,
            step_seed,
            penalty_bufs,
            grammar_mask,
        })
    }

    /// Commits one `K = 1` Batched MTP speculative decode outcome (`1` or `2` tokens) produced by
    /// [`Qwen4Model::step_batched_mtp_decode`], updating MTP telemetry and exact prefix-cache
    /// alignment.
    ///
    /// # Errors
    ///
    /// Currently infallible; returns `Result` for symmetry with [`Self::commit_batched_token`].
    pub fn commit_batched_mtp_outcome(
        &mut self,
        outcome: BatchedMtpSlotOutcome,
        cancel: &AtomicBool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<StreamStepOutcome> {
        let prev = std::mem::replace(&mut self.phase, StreamPhase::Finished);
        let StreamPhase::DecodeSingle(mut st) = prev else {
            return Ok(StreamStepOutcome::Finished(self.make_stats(
                0.0,
                FinishReason::Stop,
                false,
                0,
                0,
                0,
            )));
        };

        st.prior_mtp_used = true;
        st.prior_drafted += usize::from(outcome.drafted);
        st.prior_verify_cycles += 1;
        st.prior_accepted += usize::from(outcome.accepted_drafts);

        // Exact cache alignment: `st.last_tok` was fed into `cache`, and every accepted draft
        // token (`emitted[..accepted_drafts]`) was ALSO fed into `cache`!
        self.cached_generated_ids.push(st.last_tok);
        for &tok in &outcome.emitted[..usize::from(outcome.accepted_drafts).min(3)] {
            self.cached_generated_ids.push(tok);
        }

        let mut finish_reason: Option<FinishReason> = None;
        for &tok in outcome.tokens() {
            if self.eos_ids.contains(&tok) {
                finish_reason = Some(FinishReason::Stop);
                break;
            }
            self.generated_ids.push(tok);
            st.last_tok = tok;
            if let Some(df) = st.dflash2.as_mut() {
                df.df_sess.observe_tokens(&[tok]);
                df.tail_ctx.push_tokens(&[tok], df.keep_ctx);
            }
            if !on_token(tok) {
                finish_reason = Some(if cancel.load(Ordering::Relaxed) {
                    FinishReason::Cancelled
                } else {
                    FinishReason::Stop
                });
                break;
            }
            if let Some(period) = self.loop_detector.push(tok) {
                tracing::warn!(
                    period,
                    generated_tokens = self.generated_ids.len(),
                    "degenerate repetition loop detected in batched MTP decode; halting early"
                );
                finish_reason = Some(FinishReason::Stop);
                break;
            }
            if self.generated_ids.len() >= self.max_new_tokens {
                finish_reason = Some(FinishReason::Length);
                break;
            }
        }

        if let Some(reason) = finish_reason {
            let decode_secs = st.decode_start.elapsed().as_secs_f64();
            Ok(StreamStepOutcome::Finished(self.make_stats(
                decode_secs,
                reason,
                st.prior_mtp_used,
                st.prior_drafted,
                st.prior_accepted,
                st.prior_verify_cycles,
            )))
        } else {
            self.phase = StreamPhase::DecodeSingle(st);
            Ok(StreamStepOutcome::Continue)
        }
    }

    /// Commits one newly sampled token produced by [`Qwen4Model::step_batched_decode`], emitting
    /// it via `on_token` and checking EOS, `max_tokens`, grammar commit, cancellation, and
    /// degenerate repetition loops.
    ///
    /// # Errors
    ///
    /// Propagates grammar commit errors.
    pub fn commit_batched_token(
        &mut self,
        tok: u32,
        cancel: &AtomicBool,
        grammar: Option<&mut dyn GrammarDriver>,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<StreamStepOutcome> {
        let prev = std::mem::replace(&mut self.phase, StreamPhase::Finished);
        let StreamPhase::DecodeSingle(mut st) = prev else {
            return Ok(StreamStepOutcome::Finished(self.make_stats(
                0.0,
                FinishReason::Stop,
                false,
                0,
                0,
                0,
            )));
        };

        // The input token (`st.last_tok`) was just consumed into `cache` by the GPU forward pass.
        self.cached_generated_ids.push(st.last_tok);

        let mut finish_reason: Option<FinishReason> = None;
        if self.eos_ids.contains(&tok) {
            finish_reason = Some(FinishReason::Stop);
        } else {
            if let Some(drv) = grammar {
                drv.commit_token(tok).map_err(EngineError::InvalidInput)?;
            }
            if self.sampling.has_penalties() {
                *self.freq_map.entry(tok).or_insert(0) += 1;
            }
            self.generated_ids.push(tok);
            st.last_tok = tok;
            if let Some(df) = st.dflash2.as_mut() {
                df.df_sess.observe_tokens(&[tok]);
                df.tail_ctx.push_tokens(&[tok], df.keep_ctx);
            }
            if !on_token(tok) {
                finish_reason = Some(if cancel.load(Ordering::Relaxed) {
                    FinishReason::Cancelled
                } else {
                    FinishReason::Stop
                });
            } else if let Some(period) = self.loop_detector.push(tok) {
                tracing::warn!(
                    period,
                    generated_tokens = self.generated_ids.len(),
                    "degenerate repetition loop detected in batched decode; halting early"
                );
                finish_reason = Some(FinishReason::Stop);
            } else if self.generated_ids.len() >= self.max_new_tokens {
                finish_reason = Some(FinishReason::Length);
            }
        }

        if let Some(reason) = finish_reason {
            let decode_secs = st.decode_start.elapsed().as_secs_f64();
            Ok(StreamStepOutcome::Finished(self.make_stats(
                decode_secs,
                reason,
                st.prior_mtp_used,
                st.prior_drafted,
                st.prior_accepted,
                st.prior_verify_cycles,
            )))
        } else {
            self.phase = StreamPhase::DecodeSingle(st);
            Ok(StreamStepOutcome::Continue)
        }
    }
}
