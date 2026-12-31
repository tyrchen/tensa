//! Stepwise cooperative streaming generation session (`StreamSession`) enabling
//! multi-agent round-robin scheduling without head-of-line blocking, exact MTP prefix-cache
//! alignment on exit, and zero-overhead degenerate repetition loop breaking.

mod batched;
mod decode_dflash2;
mod decode_mtp;
mod decode_single;
mod grammar;
mod prefill;
mod start;

use std::{collections::HashMap, sync::atomic::AtomicBool, time::Instant};

use tensa_qwen4_backend::{Backend, DeviceBuffer, Placement};

use crate::{
    core::FinishReason,
    engine::{
        cache::{DFlash2TailContext, ModelCache, Scratch, VerifyTrace},
        dflash2::DFlash2Session,
        error::Result,
        model::{BatchedSlotSampling, PendingDFlashCommit, Qwen4Model},
        mtp::{
            AdaptiveDraftVocab, DegenerateLoopDetector, DinkelbachDepthModel, GrammarDriver,
            PromptLookupDrafter, SamplingConfig, StreamGenerationStats,
        },
    },
};

/// Prepared per-sequence input & sampling resources for one slot in a continuous-batching decode
/// iteration.
pub enum BatchedSlotPrep<B: Backend> {
    /// Sequence is ready to enter the batched GPU forward pass.
    Ready {
        /// Token ID fed as this slot's input for the current iteration.
        input_token: i32,
        /// Sampling configuration for this slot.
        sampling: SamplingConfig,
        /// Deterministic Philox RNG seed for this step.
        step_seed: u32,
        /// Optional `(ids, counts, unique_count)` penalty buffers owned until batch completion.
        penalty_bufs: Option<(B::Buffer, B::Buffer, u32)>,
        /// Optional `(bitmask, mask_words)` grammar mask buffer owned until batch completion.
        grammar_mask: Option<(B::Buffer, u32)>,
    },
    /// Sequence finished before the GPU step (cancelled, length cap, or grammar stop).
    Finished(StreamGenerationStats),
}

impl<B: Backend> std::fmt::Debug for BatchedSlotPrep<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready {
                input_token,
                sampling,
                step_seed,
                ..
            } => f
                .debug_struct("BatchedSlotPrep::Ready")
                .field("input_token", input_token)
                .field("sampling", sampling)
                .field("step_seed", step_seed)
                .finish_non_exhaustive(),
            Self::Finished(stats) => f
                .debug_tuple("BatchedSlotPrep::Finished")
                .field(stats)
                .finish(),
        }
    }
}

/// Borrows the GPU views inside a slice of [`BatchedSlotPrep::Ready`] entries into
/// [`BatchedSlotSampling`] descriptors suitable for [`Qwen4Model::step_batched_decode`].
#[must_use]
pub fn slot_sampling_views<'a, B: Backend>(
    preps: &'a [BatchedSlotPrep<B>],
) -> Vec<BatchedSlotSampling<'a, B>> {
    preps
        .iter()
        .filter_map(|p| match p {
            BatchedSlotPrep::Ready {
                sampling,
                step_seed,
                penalty_bufs,
                grammar_mask,
                ..
            } => Some(BatchedSlotSampling {
                sampling: *sampling,
                step_seed: *step_seed,
                penalty_bufs: penalty_bufs
                    .as_ref()
                    .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                grammar_mask: grammar_mask.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
            }),
            BatchedSlotPrep::Finished(_) => None,
        })
        .collect()
}

/// Result of advancing a [`StreamSession`] by one cooperative quantum (one prefill chunk or
/// up to `max_decode_cycles` decode steps).
#[derive(Debug)]
pub enum StreamStepOutcome {
    /// Session still has remaining prefill chunks or decode tokens to produce.
    Continue,
    /// Session terminated cleanly (EOS, `max_tokens`, stop/cancel, grammar stop, or loop breaker).
    Finished(StreamGenerationStats),
}

pub(super) struct PrefillState<B: Backend> {
    pub(super) prompt_i32: Vec<i32>,
    pub(super) chunk_bounds: Vec<(usize, usize, bool)>,
    pub(super) next_chunk_idx: usize,
    pub(super) prefill_scratch: Scratch<B>,
    pub(super) ids_buf: B::Buffer,
    pub(super) prefill_h_buf: Option<B::Buffer>,
    pub(super) prev_chunk_last_h: Option<B::Buffer>,
    pub(super) had_prev_chunk_h: bool,
    /// Optional DFlash2 parallel draft session & capture buffer populated during prefill.
    pub(super) dflash2_sess: Option<DFlash2Session<B>>,
    pub(super) dflash2_cap_buf: Option<B::Buffer>,
    pub(super) dflash2_tail: Option<DFlash2TailContext>,
    pub(super) dflash2_cap_start: usize,
    pub(super) dflash2_keep_ctx: usize,
    pub(super) grammar_stopped_at_zero: bool,
    pub(super) prefill_start: Instant,
}

pub(super) struct DFlash2DecodeState<B: Backend> {
    pub(super) verify_scratch: Scratch<B>,
    pub(super) verify_trace: VerifyTrace<B>,
    pub(super) ids_buf: B::Buffer,
    pub(super) rollback_ids_buf: B::Buffer,
    pub(super) cap_buf: B::Buffer,
    pub(super) out_tok_buf: B::Buffer,
    pub(super) slot_descs_buf: B::Buffer,
    pub(super) accepted_buf: B::Buffer,
    pub(super) df_sess: DFlash2Session<B>,
    pub(super) tail_ctx: DFlash2TailContext,
    pub(super) keep_ctx: usize,
    pub(super) last_committed_tok: u32,
    pub(super) pending_rollback: Option<PendingDFlashCommit>,
    /// Pre-allocated per-cycle host scratch eliminating heap allocations (`clade:DES-477` V4-P2).
    pub(super) anchor_emb: Vec<f32>,
    pub(super) prev_qsa_offsets: Vec<u32>,
    pub(super) cap_host_scratch: Vec<u16>,
    pub(super) cap_gathered_scratch: Vec<u16>,
    /// Lazily allocated flattened `[8, mask_words]` host-visible GPU buffer for V5-P1 per-node
    /// `llguidance` grammar masks during speculative tree verification.
    pub(super) tree_masks_buf: Option<(B::Buffer, u32)>,
    pub(super) total_drafted: usize,
    pub(super) total_accepted: usize,
    pub(super) verify_cycles: usize,
    pub(super) decode_start: Instant,
}

pub(super) struct BatchedDFlash2Slot<B: Backend> {
    pub(super) df_sess: DFlash2Session<B>,
    pub(super) tail_ctx: DFlash2TailContext,
    pub(super) keep_ctx: usize,
}

pub(super) struct SingleDecodeState<B: Backend> {
    pub(super) decode_scratch: Option<Scratch<B>>,
    pub(super) in_buf: B::Buffer,
    pub(super) last_tok: u32,
    pub(super) decode_start: Instant,
    pub(super) prior_mtp_used: bool,
    pub(super) prior_drafted: usize,
    pub(super) prior_accepted: usize,
    pub(super) prior_verify_cycles: usize,
    /// Preserved isolated DFlash2 RING8 state enabling Batched Continuous-Batching DFlash2
    /// (`B = 2..=8`, `clade:DES-477` V4-P4).
    pub(super) dflash2: Option<Box<BatchedDFlash2Slot<B>>>,
}

pub(super) struct MtpDecodeState<B: Backend> {
    pub(super) verify_scratch: Scratch<B>,
    pub(super) verify_trace: VerifyTrace<B>,
    pub(super) verify_ids_buf: B::Buffer,
    pub(super) pending_toks_buf: B::Buffer,
    pub(super) rollback_ids_buf: B::Buffer,
    pub(super) draft_tok_bufs: Vec<B::Buffer>,
    pub(super) mtp_chain_h: [B::Buffer; 2],
    pub(super) saved_verify_h: B::Buffer,
    pub(super) pending_sync_toks: Vec<i32>,
    pub(super) last_committed_tok: u32,
    pub(super) lookup: PromptLookupDrafter,
    pub(super) depth_model: DinkelbachDepthModel,
    pub(super) draft_vocab: AdaptiveDraftVocab,
    pub(super) total_drafted: usize,
    pub(super) total_accepted: usize,
    pub(super) verify_cycles: usize,
    pub(super) mtp_synced_offset: u32,
    pub(super) last_saved_h_row: u32,
    /// Number of accepted draft tokens committed to the main KV cache in the most recent verify
    /// cycle that have not yet been fed into `cache.mtp_layer`. Synced cleanly on session exit so
    /// prefix-cache reuse never sees a shifted MTP KV offset.
    pub(super) last_cycle_unsynced_drafts: u32,
    pub(super) prev_qsa_offsets: Vec<u32>,
    pub(super) pending_rollback: Option<u32>,
    pub(super) verify_ids_arr: [i32; 8],
    pub(super) target_ids_arr: [u32; 8],
    pub(super) decode_start: Instant,
}

pub(super) enum StreamPhase<B: Backend> {
    Prefill(Box<PrefillState<B>>),
    DecodeSingle(Box<SingleDecodeState<B>>),
    /// Lightweight post-prefill state for MTP-enabled sessions (`cache.last_h` & `cache.mtp_layer`
    /// already aligned!). Defers allocating solo `VerifyTrace` + `verify_scratch` until an actual
    /// solo `B = 1` MTP step executes, eliminating ~45 ms/session of wasted
    /// `cuMemAlloc`/`cuMemFree` churn when entering continuous batching (`B >= 2`)!
    DecodeMtpPending {
        last_tok: u32,
        decode_start: Instant,
    },
    DecodeMtp(Box<MtpDecodeState<B>>),
    /// Solo DFlash2 parallel block speculative decoding (`clade:DES-474` Phase 5), supporting
    /// both greedy and stochastic sample-and-match (`temperature > 0`) plus `PrefixCache` tail
    /// resumption.
    DecodeDFlash2(Box<DFlash2DecodeState<B>>),
    Finished,
}

/// Resumable, cooperatively preemptible streaming generation session over a caller-owned
/// [`ModelCache`].
///
/// Advancing one quantum at a time (`step`) lets the single-thread engine actor interleave
/// prefill chunks and short decode quanta across multiple concurrent agents so a long or runaway
/// request can never starve other agents.
pub struct StreamSession<B: Backend> {
    pub(super) eos_ids: Vec<u32>,
    pub(super) new_prompt_ids: Vec<u32>,
    pub(super) cached_prefix_tokens: usize,
    pub(super) total_prompt: usize,
    pub(super) max_new_tokens: usize,
    pub(super) sampling: SamplingConfig,
    pub(super) use_mtp: bool,
    pub(super) k_depth: usize,
    pub(super) m_verify: u32,
    pub(super) tok_out_buf: Option<B::Buffer>,
    pub(super) prob_out_buf: Option<B::Buffer>,
    pub(super) freq_map: HashMap<u32, u32>,
    pub(super) rng_counter: u64,
    pub(super) generated_ids: Vec<u32>,
    pub(super) cached_generated_ids: Vec<u32>,
    pub(super) ttft_secs: f64,
    pub(super) prefill_window_budget: usize,
    pub(super) loop_detector: DegenerateLoopDetector,
    pub(super) phase: StreamPhase<B>,
}

impl<B: Backend> std::fmt::Debug for StreamSession<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let phase_name = match &self.phase {
            StreamPhase::Prefill(_) => "Prefill",
            StreamPhase::DecodeSingle(_) => "DecodeSingle",
            StreamPhase::DecodeMtpPending { .. } => "DecodeMtpPending",
            StreamPhase::DecodeMtp(_) => "DecodeMtp",
            StreamPhase::DecodeDFlash2(_) => "DecodeDFlash2",
            StreamPhase::Finished => "Finished",
        };
        f.debug_struct("StreamSession")
            .field("phase", &phase_name)
            .field("total_prompt", &self.total_prompt)
            .field("generated", &self.generated_ids.len())
            .field("use_mtp", &self.use_mtp)
            .finish()
    }
}

impl<B: Backend> StreamSession<B> {
    /// Sets the cooperative chunk budget (in 512-token chunks) that an attached external
    /// prefill accelerator may consume in a single [`Self::step`] call before yielding back to
    /// the continuous-batching scheduler (`clade:DES-566`).
    pub fn set_prefill_window_budget(&mut self, max_chunks: usize) {
        self.prefill_window_budget = max_chunks.max(1);
    }

    pub(super) fn next_seed(&mut self) -> u32 {
        self.rng_counter = self
            .rng_counter
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng_counter >> 32) as u32
    }

    pub(super) fn make_stats(
        &mut self,
        decode_secs: f64,
        finish_reason: FinishReason,
        mtp_used: bool,
        mtp_total_drafts: usize,
        mtp_accepted_drafts: usize,
        mtp_verify_steps: usize,
    ) -> StreamGenerationStats {
        let generated_ids = std::mem::take(&mut self.generated_ids);
        let cached_generated_ids = std::mem::take(&mut self.cached_generated_ids);
        StreamGenerationStats {
            prompt_tokens: self.total_prompt,
            cached_prefix_tokens: self.cached_prefix_tokens,
            generated_tokens: generated_ids.len(),
            generated_ids,
            cached_generated_ids,
            ttft_secs: self.ttft_secs,
            decode_secs,
            finish_reason,
            mtp_used,
            mtp_total_drafts,
            mtp_accepted_drafts,
            mtp_verify_steps,
        }
    }

    /// Advances the session by one cooperative unit of work (`1` prefill chunk, or up to
    /// `max_decode_cycles` decode / speculative verify cycles) before yielding.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend, invalid-input, or grammar driver errors.
    #[allow(clippy::too_many_arguments)]
    pub fn step<G, F, C>(
        &mut self,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
        max_decode_cycles: usize,
        grammar: Option<&mut G>,
        on_checkpoint: C,
        on_token: F,
    ) -> Result<StreamStepOutcome>
    where
        G: GrammarDriver,
        F: FnMut(u32) -> bool,
        C: FnMut(&ModelCache<B>, usize),
    {
        let budget = max_decode_cycles.max(1);
        if self.tok_out_buf.is_none() {
            let out_bytes = 4_usize.saturating_mul((self.m_verify as usize).max(2));
            self.tok_out_buf = Some(model.ctx.alloc_buffer(out_bytes, Placement::Host)?);
        }
        if self.prob_out_buf.is_none() {
            let out_bytes = 4_usize.saturating_mul((self.m_verify as usize).max(2));
            self.prob_out_buf = Some(model.ctx.alloc_buffer(out_bytes, Placement::Host)?);
        }
        let phase = std::mem::replace(&mut self.phase, StreamPhase::Finished);
        match phase {
            StreamPhase::Prefill(st) => {
                self.step_prefill(st, model, cache, cancel, grammar, on_checkpoint, on_token)
            }
            StreamPhase::DecodeSingle(st) => {
                self.step_decode_single(st, model, cache, cancel, budget, grammar, on_token)
            }
            StreamPhase::DecodeMtpPending {
                last_tok,
                decode_start,
            } => self.step_decode_mtp_pending(
                last_tok,
                decode_start,
                model,
                cache,
                cancel,
                max_decode_cycles,
                grammar,
                on_checkpoint,
                on_token,
            ),
            StreamPhase::DecodeMtp(st) => {
                self.step_decode_mtp(st, model, cache, cancel, budget, on_token)
            }
            StreamPhase::DecodeDFlash2(st) => {
                self.step_decode_dflash2(st, model, cache, cancel, budget, grammar, on_token)
            }
            StreamPhase::Finished => Ok(StreamStepOutcome::Finished(self.make_stats(
                0.0,
                FinishReason::Stop,
                false,
                0,
                0,
                0,
            ))),
        }
    }
    /// Returns `true` while this session still has prompt prefill chunks remaining.
    #[must_use]
    pub const fn is_prefill(&self) -> bool {
        matches!(self.phase, StreamPhase::Prefill(_))
    }

    /// Returns `true` if this session is in `Prefill` with at most `512` prompt tokens remaining,
    /// so burst-arrival coalescing can admit peers into the same decode wave without head-of-line
    /// stalls behind multi-thousand-token prompts (even when mid-prefill prefix checkpoints split
    /// a short prompt into two chunks).
    #[must_use]
    pub fn is_short_prefill(&self) -> bool {
        match &self.phase {
            StreamPhase::Prefill(st) => st
                .chunk_bounds
                .get(st.next_chunk_idx)
                .is_some_and(|&(start, _, _)| st.prompt_i32.len().saturating_sub(start) <= 512),
            _ => false,
        }
    }

    /// Returns the number of tokens emitted by this session so far (1 right after prefill
    /// finishes).
    #[must_use]
    pub fn generated_len(&self) -> usize {
        self.generated_ids.len()
    }

    /// Returns `true` once prefill is complete and this session is ready to decode tokens.
    #[must_use]
    pub const fn is_decode_ready(&self) -> bool {
        matches!(
            self.phase,
            StreamPhase::DecodeSingle(_)
                | StreamPhase::DecodeMtpPending { .. }
                | StreamPhase::DecodeMtp(_)
                | StreamPhase::DecodeDFlash2(_)
        )
    }

    /// Remaining output token budget (`max_new_tokens - generated_ids.len()`).
    #[must_use]
    pub fn remaining_tokens(&self) -> usize {
        self.max_new_tokens.saturating_sub(self.generated_ids.len())
    }

    /// Returns `true` when this session carries an isolated RING8 [`DFlash2Session`] eligible for
    /// Batched Continuous-Batching DFlash2 (`B = 2..=8`, `clade:DES-477` V4-P4).
    #[must_use]
    pub fn has_batched_dflash2(&self) -> bool {
        matches!(&self.phase, StreamPhase::DecodeSingle(st) if st.dflash2.is_some())
    }

    /// Returns a mutable handle to this session's isolated [`DFlash2Session`] if present.
    pub fn batched_dflash2_session_mut(&mut self) -> Option<&mut DFlash2Session<B>> {
        match &mut self.phase {
            StreamPhase::DecodeSingle(st) => st.dflash2.as_mut().map(|d| &mut d.df_sess),
            _ => None,
        }
    }

    /// Advances the per-step RNG seed and returns a penalty/grammar-free [`BatchedSlotSampling`]
    /// descriptor for launching an overlapped 1-step-ahead GPU decode (`clade:RFC-129` M3).
    #[must_use]
    pub fn next_overlap_slot_sampling(&mut self) -> BatchedSlotSampling<'static, B> {
        let step_seed = self.next_seed();
        BatchedSlotSampling {
            sampling: self.sampling,
            step_seed,
            penalty_bufs: None,
            grammar_mask: None,
        }
    }
}
