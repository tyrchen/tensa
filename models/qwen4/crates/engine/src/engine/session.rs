//! Stepwise cooperative streaming generation session (`StreamSession`) enabling
//! multi-agent round-robin scheduling without head-of-line blocking, exact MTP prefix-cache
//! alignment on exit, and zero-overhead degenerate repetition loop breaking.

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tensa_qwen4_backend::{
    Backend, BackendError, BatchedSampleSlotDesc, CommandList, DeviceBuffer, Placement,
    TreeDeltaPenaltyParams,
};

use crate::{
    core::{FinishReason, SamplingParams},
    engine::{
        cache::{DFlash2TailContext, LayerCache, ModelCache, Scratch, VerifyTrace},
        dflash2::{
            DFLASH2_MAX_BLOCK, DFLASH2_SPARSE_M, DFlash2Session, DraftProposal, DraftTreeW8,
        },
        error::{EngineError, Result},
        model::{
            BatchedMtpSlotOutcome, BatchedSlotSampling, DFlashLeviathanViews,
            DFlashTreeSampleViews, PendingDFlashCommit, Qwen4Model,
        },
        mtp::{
            AdaptiveDraftVocab, DegenerateLoopDetector, DinkelbachDepthModel, GrammarDriver,
            MaskAction, PromptLookupDrafter, SamplingConfig, StreamGenerationStats,
            matched_draft_len,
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

struct PrefillState<B: Backend> {
    prompt_i32: Vec<i32>,
    chunk_bounds: Vec<(usize, usize, bool)>,
    next_chunk_idx: usize,
    prefill_scratch: Scratch<B>,
    ids_buf: B::Buffer,
    prefill_h_buf: Option<B::Buffer>,
    prev_chunk_last_h: Option<B::Buffer>,
    had_prev_chunk_h: bool,
    /// Optional DFlash2 parallel draft session & capture buffer populated during prefill.
    dflash2_sess: Option<DFlash2Session<B>>,
    dflash2_cap_buf: Option<B::Buffer>,
    dflash2_tail: Option<DFlash2TailContext>,
    dflash2_cap_start: usize,
    dflash2_keep_ctx: usize,
    grammar_stopped_at_zero: bool,
    prefill_start: Instant,
}

struct DFlash2DecodeState<B: Backend> {
    verify_scratch: Scratch<B>,
    verify_trace: VerifyTrace<B>,
    ids_buf: B::Buffer,
    rollback_ids_buf: B::Buffer,
    cap_buf: B::Buffer,
    out_tok_buf: B::Buffer,
    slot_descs_buf: B::Buffer,
    accepted_buf: B::Buffer,
    df_sess: DFlash2Session<B>,
    tail_ctx: DFlash2TailContext,
    keep_ctx: usize,
    last_committed_tok: u32,
    pending_rollback: Option<PendingDFlashCommit>,
    /// Pre-allocated per-cycle host scratch eliminating heap allocations (`clade:DES-477` V4-P2).
    anchor_emb: Vec<f32>,
    prev_qsa_offsets: Vec<u32>,
    cap_host_scratch: Vec<u16>,
    cap_gathered_scratch: Vec<u16>,
    /// Lazily allocated flattened `[8, mask_words]` host-visible GPU buffer for V5-P1 per-node
    /// `llguidance` grammar masks during speculative tree verification.
    tree_masks_buf: Option<(B::Buffer, u32)>,
    total_drafted: usize,
    total_accepted: usize,
    verify_cycles: usize,
    decode_start: Instant,
}

struct BatchedDFlash2Slot<B: Backend> {
    df_sess: DFlash2Session<B>,
    tail_ctx: DFlash2TailContext,
    keep_ctx: usize,
}

struct SingleDecodeState<B: Backend> {
    decode_scratch: Option<Scratch<B>>,
    in_buf: B::Buffer,
    last_tok: u32,
    decode_start: Instant,
    prior_mtp_used: bool,
    prior_drafted: usize,
    prior_accepted: usize,
    prior_verify_cycles: usize,
    /// Preserved isolated DFlash2 RING8 state enabling Batched Continuous-Batching DFlash2
    /// (`B = 2..=8`, `clade:DES-477` V4-P4).
    dflash2: Option<Box<BatchedDFlash2Slot<B>>>,
}

struct MtpDecodeState<B: Backend> {
    verify_scratch: Scratch<B>,
    verify_trace: VerifyTrace<B>,
    verify_ids_buf: B::Buffer,
    pending_toks_buf: B::Buffer,
    rollback_ids_buf: B::Buffer,
    draft_tok_bufs: Vec<B::Buffer>,
    mtp_chain_h: [B::Buffer; 2],
    saved_verify_h: B::Buffer,
    pending_sync_toks: Vec<i32>,
    last_committed_tok: u32,
    lookup: PromptLookupDrafter,
    depth_model: DinkelbachDepthModel,
    draft_vocab: AdaptiveDraftVocab,
    total_drafted: usize,
    total_accepted: usize,
    verify_cycles: usize,
    mtp_synced_offset: u32,
    last_saved_h_row: u32,
    /// Number of accepted draft tokens committed to the main KV cache in the most recent verify
    /// cycle that have not yet been fed into `cache.mtp_layer`. Synced cleanly on session exit so
    /// prefix-cache reuse never sees a shifted MTP KV offset.
    last_cycle_unsynced_drafts: u32,
    prev_qsa_offsets: Vec<u32>,
    pending_rollback: Option<u32>,
    verify_ids_arr: [i32; 8],
    target_ids_arr: [u32; 8],
    decode_start: Instant,
}

enum StreamPhase<B: Backend> {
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
    eos_ids: Vec<u32>,
    new_prompt_ids: Vec<u32>,
    cached_prefix_tokens: usize,
    total_prompt: usize,
    max_new_tokens: usize,
    sampling: SamplingConfig,
    use_mtp: bool,
    k_depth: usize,
    m_verify: u32,
    tok_out_buf: Option<B::Buffer>,
    prob_out_buf: Option<B::Buffer>,
    freq_map: HashMap<u32, u32>,
    rng_counter: u64,
    generated_ids: Vec<u32>,
    cached_generated_ids: Vec<u32>,
    ttft_secs: f64,
    loop_detector: DegenerateLoopDetector,
    phase: StreamPhase<B>,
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
    /// Initializes a new stepwise streaming session over `cache`, allocating only prefill scratch
    /// up front (released immediately upon transitioning to decode).
    ///
    /// # Errors
    ///
    /// Propagates invalid-input or GPU allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        model: &Qwen4Model<B>,
        new_prompt_ids: &[u32],
        cached_prefix_tokens: usize,
        cache: &mut ModelCache<B>,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        has_grammar: bool,
        checkpoints: &[usize],
    ) -> Result<Self> {
        if new_prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "new_prompt_ids must be non-empty".to_owned(),
            ));
        }

        let tc = &model.config.text_config;
        let hc_d = tc.hc_count.checked_mul(tc.hidden_size).ok_or_else(|| {
            EngineError::InvalidConfig("hc_count * hidden_size overflow".to_owned())
        })?;
        let total_prompt = cached_prefix_tokens.saturating_add(new_prompt_ids.len());
        let max_new_tokens = params.max_tokens;
        let sampling = SamplingConfig::from_sampling_params(params);

        let needed_ctx = u32::try_from(
            total_prompt
                .saturating_add(max_new_tokens.min(512))
                .saturating_add(64),
        )
        .unwrap_or(131_072);
        cache.ensure_capacity(&model.ctx, &model.pipes, tc, needed_ctx)?;

        let mtp_offset_aligned = cache
            .mtp_layer
            .as_ref()
            .and_then(LayerCache::qsa_offset)
            .is_some_and(|offset| offset == cache.processed_tokens.saturating_sub(1));
        let mtp_cache_ready =
            cache.processed_tokens == 0 || (mtp_offset_aligned && cache.last_h.is_some());
        let dflash2_cache_ready = cache.processed_tokens == 0
            || cache
                .dflash2_tail
                .as_ref()
                .is_some_and(|t| t.aligned_processed == cache.processed_tokens);
        let use_dflash2 = mtp_enabled
            && model.dflash2.is_some()
            && mtp_draft_depth > 0
            && dflash2_cache_ready
            && ((!has_grammar && !sampling.has_penalties())
                || model.pipes.has_tree_verify_sample());
        let use_mtp = !use_dflash2
            && mtp_enabled
            && model.mtp.is_some()
            && mtp_draft_depth > 0
            && !has_grammar
            && !sampling.has_penalties()
            && mtp_cache_ready;
        let k_depth = mtp_draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);
        let keep_mtp_synced =
            model.mtp.is_some() && (use_mtp || (!checkpoints.is_empty() && mtp_cache_ready));

        if keep_mtp_synced && cache.mtp_layer.is_none() {
            cache.mtp_layer = Some(cache.new_mtp_layer(model.ctx(), tc)?);
        } else if !keep_mtp_synced && !mtp_cache_ready {
            // Drop any stale unaligned MTP layer rather than propagating drift.
            cache.mtp_layer = None;
            cache.last_h = None;
        }

        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in new_prompt_ids {
                let entry = freq_map.entry(id).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        let rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);

        let prefill_chunk = cache.max_prefill_chunk(512);
        let mut chunk_bounds: Vec<(usize, usize, bool)> = Vec::new();
        let mut sorted_cps: Vec<usize> = checkpoints
            .iter()
            .copied()
            .filter(|&cp| cp > cached_prefix_tokens && cp < total_prompt)
            .collect();
        sorted_cps.sort_unstable();
        sorted_cps.dedup();
        let mut rel_pos = 0_usize;
        for abs_cp in sorted_cps {
            let rel_cp = abs_cp.saturating_sub(cached_prefix_tokens);
            while rel_pos < rel_cp {
                let end = rel_pos.saturating_add(prefill_chunk).min(rel_cp);
                chunk_bounds.push((rel_pos, end, end == rel_cp));
                rel_pos = end;
            }
        }
        while rel_pos < new_prompt_ids.len() {
            let end = rel_pos
                .saturating_add(prefill_chunk)
                .min(new_prompt_ids.len());
            chunk_bounds.push((rel_pos, end, false));
            rel_pos = end;
        }

        let prompt_i32: Vec<i32> = new_prompt_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        let prefill_max_s = u32::try_from(
            chunk_bounds
                .iter()
                .map(|(a, b, _)| b.saturating_sub(*a))
                .max()
                .unwrap_or(1),
        )
        .unwrap_or(1);
        let prefill_scratch = model.new_scratch_for_ctx(prefill_max_s, cache.max_ctx)?;
        let ids_buf = model
            .ctx
            .alloc_buffer((prefill_max_s as usize).saturating_mul(4), Placement::Host)?;
        let tok_out_buf = model.ctx.alloc_buffer(
            4_usize.saturating_mul((m_verify as usize).max(2)),
            Placement::Host,
        )?;
        let prob_out_buf = model.ctx.alloc_buffer(
            4_usize.saturating_mul((m_verify as usize).max(2)),
            Placement::Host,
        )?;

        let prefill_h_buf = if keep_mtp_synced {
            let h_bytes = (prefill_max_s as usize)
                .checked_mul(hc_d as usize)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    EngineError::InvalidConfig("prefill_h_buf size overflow".to_owned())
                })?;
            Some(
                model
                    .ctx
                    .alloc_buffer(h_bytes, Placement::DeviceUntracked)?,
            )
        } else {
            None
        };
        let prev_chunk_last_h = if keep_mtp_synced {
            let last_h_bytes = (hc_d as usize).checked_mul(2).ok_or_else(|| {
                EngineError::InvalidConfig("prev_chunk_last_h size overflow".to_owned())
            })?;
            Some(
                cache.last_h.take().unwrap_or(
                    model
                        .ctx
                        .alloc_buffer(last_h_bytes, Placement::DeviceUntracked)?,
                ),
            )
        } else {
            None
        };
        let had_prev_chunk_h = cache.processed_tokens > 0;
        let (dflash2_sess, dflash2_cap_buf, dflash2_tail, dflash2_cap_start, dflash2_keep_ctx) =
            if use_dflash2 && let Some(df) = model.dflash2.as_deref() {
                let keep_ctx = (df.config().sliding_window as usize).saturating_sub(1);
                let concat_dim = df.config().concat_dim() as usize;
                let mut df_sess = df.new_session(model.ctx(), model.active_vocab())?;
                let mut tail = if let Some(prev_tail) = cache.dflash2_tail.as_ref()
                    && prev_tail.aligned_processed == cache.processed_tokens
                    && prev_tail.concat_dim == concat_dim
                {
                    if !prev_tail.recent_tokens.is_empty() {
                        df_sess.observe_prompt_tokens(&prev_tail.recent_tokens);
                    }
                    if !prev_tail.bf16_features.is_empty() {
                        df_sess.push_captured_bf16(&prev_tail.bf16_features)?;
                    }
                    prev_tail.clone()
                } else {
                    DFlash2TailContext::new(concat_dim)
                };
                df_sess.observe_prompt_tokens(new_prompt_ids);
                tail.push_tokens(new_prompt_ids, keep_ctx);
                let cap_start = new_prompt_ids.len().saturating_sub(keep_ctx);
                let cap_bytes = (prefill_max_s as usize)
                    .checked_mul(concat_dim)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| {
                        EngineError::InvalidConfig("dflash2_cap_buf size overflow".to_owned())
                    })?;
                let cap_buf = model.ctx.alloc_zeroed_buffer(cap_bytes, Placement::Host)?;
                (
                    Some(df_sess),
                    Some(cap_buf),
                    Some(tail),
                    cap_start,
                    keep_ctx,
                )
            } else {
                (None, None, None, 0, 0)
            };

        Ok(Self {
            eos_ids: eos_ids.to_vec(),
            new_prompt_ids: new_prompt_ids.to_vec(),
            cached_prefix_tokens,
            total_prompt,
            max_new_tokens,
            sampling,
            use_mtp,
            k_depth,
            m_verify,
            tok_out_buf: Some(tok_out_buf),
            prob_out_buf: Some(prob_out_buf),
            freq_map,
            rng_counter,
            generated_ids: Vec::with_capacity(max_new_tokens.min(4096)),
            cached_generated_ids: Vec::with_capacity(max_new_tokens.min(4096)),
            ttft_secs: 0.0,
            loop_detector: DegenerateLoopDetector::new(),
            phase: StreamPhase::Prefill(Box::new(PrefillState {
                prompt_i32,
                chunk_bounds,
                next_chunk_idx: 0,
                prefill_scratch,
                ids_buf,
                prefill_h_buf,
                prev_chunk_last_h,
                had_prev_chunk_h,
                dflash2_sess,
                dflash2_cap_buf,
                dflash2_tail,
                dflash2_cap_start,
                dflash2_keep_ctx,
                grammar_stopped_at_zero: false,
                prefill_start: Instant::now(),
            })),
        })
    }

    /// Constructs a [`StreamSession`] directly in the post-prefill decode phase after
    /// [`Qwen4Model::prefill_batched_greedy`] has already populated `cache` (including `last_h` and
    /// `mtp_layer`) and produced `first_tok`.
    ///
    /// Emits `first_tok` through `on_token` (unless it is EOS or `max_tokens == 0`) and returns
    /// `(session, StreamStepOutcome)` so callers can immediately push continuing sessions into
    /// continuous-batching decode (`K = 1` or `K = 2` Batched MTP) on step 1!
    ///
    /// # Errors
    ///
    /// Propagates tiny host-buffer allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_batched_prefill(
        model: &Qwen4Model<B>,
        prompt_ids: &[u32],
        first_tok: u32,
        ttft_secs: f64,
        params: &SamplingParams,
        eos_ids: &[u32],
        mtp_enabled: bool,
        mtp_draft_depth: usize,
        cancel: &AtomicBool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Self, StreamStepOutcome)> {
        let total_prompt = prompt_ids.len();
        let max_new_tokens = params.max_tokens;
        let sampling = SamplingConfig::from_sampling_params(params);
        let use_mtp =
            mtp_enabled && model.mtp.is_some() && mtp_draft_depth > 0 && !sampling.has_penalties();
        let k_depth = mtp_draft_depth.clamp(1, 4);
        let m_verify = u32::try_from(k_depth + 1).unwrap_or(3);
        let mut freq_map: HashMap<u32, u32> = HashMap::new();
        if sampling.has_penalties() {
            for &id in prompt_ids {
                let entry = freq_map.entry(id).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        // Advance the LCG once to match the first-token sampling step already performed by
        // `Qwen4Model::prefill_batched_sampled` (`clade:RFC-131` M0).
        let rng_counter: u64 = sampling
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mut session = Self {
            eos_ids: eos_ids.to_vec(),
            new_prompt_ids: prompt_ids.to_vec(),
            cached_prefix_tokens: 0,
            total_prompt,
            max_new_tokens,
            sampling,
            use_mtp,
            k_depth,
            m_verify,
            tok_out_buf: None,
            prob_out_buf: None,
            freq_map,
            rng_counter,
            generated_ids: Vec::with_capacity(max_new_tokens.min(4096)),
            cached_generated_ids: Vec::with_capacity(max_new_tokens.min(4096)),
            ttft_secs,
            loop_detector: DegenerateLoopDetector::new(),
            phase: StreamPhase::Finished,
        };

        if max_new_tokens == 0 {
            let stats = session.make_stats(0.0, FinishReason::Length, false, 0, 0, 0);
            return Ok((session, StreamStepOutcome::Finished(stats)));
        }
        if session.eos_ids.contains(&first_tok) {
            let stats = session.make_stats(0.0, FinishReason::Stop, false, 0, 0, 0);
            return Ok((session, StreamStepOutcome::Finished(stats)));
        }
        session.generated_ids.push(first_tok);
        if session.sampling.has_penalties() {
            let entry = session.freq_map.entry(first_tok).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        let _ = session.loop_detector.push(first_tok);
        if !on_token(first_tok) {
            let reason = if cancel.load(Ordering::Relaxed) {
                FinishReason::Cancelled
            } else {
                FinishReason::Stop
            };
            let stats = session.make_stats(0.0, reason, false, 0, 0, 0);
            return Ok((session, StreamStepOutcome::Finished(stats)));
        }
        if session.generated_ids.len() >= max_new_tokens {
            let stats = session.make_stats(0.0, FinishReason::Length, false, 0, 0, 0);
            return Ok((session, StreamStepOutcome::Finished(stats)));
        }
        let decode_start = Instant::now();
        session.phase = if use_mtp {
            StreamPhase::DecodeMtpPending {
                last_tok: first_tok,
                decode_start,
            }
        } else {
            let in_buf = model.ctx.alloc_buffer(4, Placement::Host)?;
            StreamPhase::DecodeSingle(Box::new(SingleDecodeState {
                decode_scratch: None,
                in_buf,
                last_tok: first_tok,
                decode_start,
                prior_mtp_used: false,
                prior_drafted: 0,
                prior_accepted: 0,
                prior_verify_cycles: 0,
                dflash2: None,
            }))
        };
        Ok((session, StreamStepOutcome::Continue))
    }

    fn next_seed(&mut self) -> u32 {
        self.rng_counter = self
            .rng_counter
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.rng_counter >> 32) as u32
    }

    fn make_stats(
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

    /// Advances the session by one cooperative quantum:
    /// - During `Prefill`: runs **one** chunk (`<= 512` tokens) and yields so other active agents
    ///   never stall behind a long prefill.
    /// - During `Decode`: runs up to `max_decode_cycles` steps (tokens in single-token mode, or
    ///   verify cycles in Lightning MTP mode) before yielding.
    ///
    /// # Errors
    ///
    /// Propagates GPU backend, invalid-input, or grammar driver errors.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn step<G, F, C>(
        &mut self,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
        max_decode_cycles: usize,
        mut grammar: Option<&mut G>,
        mut on_checkpoint: C,
        mut on_token: F,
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
            StreamPhase::Prefill(mut st) => {
                let tc = &model.config.text_config;
                let hc_d = tc.hc_count * tc.hidden_size;
                if cancel.load(Ordering::Relaxed) {
                    cache.last_h = st.prev_chunk_last_h.take();
                    self.ttft_secs = st.prefill_start.elapsed().as_secs_f64();
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Cancelled,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                let ci = st.next_chunk_idx;
                let n_chunks = st.chunk_bounds.len();

                // Accelerate contiguous full 512-token prefix chunks (strictly before the final
                // logits/sampling chunk) via the 40-layer Direct `IOSurface` zero-copy ANE+Metal
                // pipeline when active, preserving cooperative yielding and checkpoint boundaries.
                #[cfg(all(target_os = "macos", not(feature = "cuda")))]
                if st.dflash2_sess.is_none()
                    && ci + 2 < n_chunks
                    && let Some(hetero) = &model.hetero_ane
                {
                    let prefix_rem = n_chunks - 1 - ci;
                    let max_win = hetero.max_window_chunks().min(prefix_rem);
                    let mut full_avail = 0usize;
                    for &(s0, e0, chunk_is_cp) in &st.chunk_bounds[ci..ci + max_win] {
                        if e0.saturating_sub(s0) != 512 {
                            break;
                        }
                        full_avail += 1;
                        if chunk_is_cp {
                            break;
                        }
                    }
                    if let Some(win_chunks) = hetero.align_window_chunks(full_avail)
                        && let (Some(model_m), Some(cache_m), Some(scratch_m)) = (
                            (model as &dyn std::any::Any)
                                .downcast_ref::<Qwen4Model<tensa_metal::MetalContext>>(),
                            (cache as &mut dyn std::any::Any)
                                .downcast_mut::<ModelCache<tensa_metal::MetalContext>>(),
                            (&st.prefill_scratch as &dyn std::any::Any)
                                .downcast_ref::<Scratch<tensa_metal::MetalContext>>(),
                        )
                        && hetero.can_run(model_m, cache_m, win_chunks)
                    {
                        let ph_m = st.prefill_h_buf.as_ref().and_then(|b| {
                            (b as &dyn std::any::Any).downcast_ref::<tensa_metal::MetalBuffer>()
                        });
                        let prev_m = st.prev_chunk_last_h.as_ref().and_then(|b| {
                            (b as &dyn std::any::Any).downcast_ref::<tensa_metal::MetalBuffer>()
                        });
                        let win_slices: Vec<&[i32]> = st.chunk_bounds[ci..ci + win_chunks]
                            .iter()
                            .map(|&(a, b, _)| &st.prompt_i32[a..b])
                            .collect();
                        hetero.prefill_window(
                            model_m,
                            &win_slices,
                            cache_m,
                            scratch_m,
                            ph_m,
                            prev_m,
                            &mut st.had_prev_chunk_h,
                        )?;
                        let (_, last_end, last_is_cp) = st.chunk_bounds[ci + win_chunks - 1];
                        if last_is_cp {
                            cache.last_h = st.prev_chunk_last_h.take();
                            cache.dflash2_tail = st.dflash2_tail.clone();
                            on_checkpoint(cache, self.cached_prefix_tokens + last_end);
                            st.prev_chunk_last_h = cache.last_h.take();
                        }
                        st.next_chunk_idx += win_chunks;
                        self.phase = StreamPhase::Prefill(st);
                        return Ok(StreamStepOutcome::Continue);
                    }
                }

                let (start, end, is_cp) = st.chunk_bounds[ci];
                let is_last_chunk = ci + 1 == n_chunks;
                let chunk = &st.prompt_i32[start..end];
                let cs = u32::try_from(chunk.len()).unwrap_or(1);
                st.ids_buf.write_slice(chunk)?;

                let gmask_buf = if is_last_chunk {
                    if let Some(drv) = grammar.as_deref_mut() {
                        match drv.next_mask().map_err(EngineError::InvalidInput)? {
                            MaskAction::Unconstrained => None,
                            MaskAction::Bitmask(words) => {
                                let mw = u32::try_from(words.len()).unwrap_or(0);
                                Some((model.ctx.buffer_from_slice(&words)?, mw))
                            }
                            MaskAction::Stop => {
                                st.grammar_stopped_at_zero = true;
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let pen_bufs = if is_last_chunk && self.sampling.has_penalties() {
                    model.build_penalty_bufs(&self.freq_map)?
                } else {
                    None
                };

                let step_seed = self.next_seed();
                let need_df_cap =
                    st.dflash2_sess.is_some() && (end > st.dflash2_cap_start || is_cp);
                let df_capture_arg = if need_df_cap
                    && let (Some(df), Some(cap_buf)) =
                        (model.dflash2.as_deref(), st.dflash2_cap_buf.as_ref())
                {
                    Some((df.target_layer_ids(), cap_buf.view()))
                } else {
                    None
                };
                let mut batch = model.ctx.begin_concurrent_batch(true)?;
                model.encode_forward_impl(
                    &mut batch,
                    st.ids_buf.view(),
                    cs,
                    cache,
                    &st.prefill_scratch,
                    None,
                    st.prefill_h_buf.as_ref().map(B::Buffer::view),
                    self.tok_out_buf
                        .as_ref()
                        .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
                        .view(),
                    Some(
                        self.prob_out_buf
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput("missing prob_out_buf".to_owned())
                            })?
                            .view(),
                    ),
                    if is_last_chunk {
                        self.sampling
                    } else {
                        SamplingConfig::default()
                    },
                    step_seed,
                    pen_bufs
                        .as_ref()
                        .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                    gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                    true,
                    is_last_chunk,
                    df_capture_arg,
                )?;

                if let (Some(mtp), Some(mtp_c), Some(ph), Some(prev_h)) = (
                    model.mtp.as_ref(),
                    cache.mtp_layer.as_mut(),
                    st.prefill_h_buf.as_ref(),
                    st.prev_chunk_last_h.as_ref(),
                ) {
                    if st.had_prev_chunk_h {
                        let first_id_v = st.ids_buf.slice(0, 4)?;
                        mtp.encode_step_nvme(
                            model.ctx(),
                            &mut batch,
                            &model.pipes,
                            tc,
                            &model.embed,
                            prev_h.view(),
                            first_id_v,
                            1,
                            mtp_c,
                            &st.prefill_scratch,
                            &mut cache.host_tok_idx_buf,
                            &mut cache.q4_accum_buf,
                            None,
                            None,
                        )?;
                    }
                    if cs > 1 {
                        let h_prefix = ph.slice(0, ((cs - 1) as usize) * (hc_d as usize) * 2)?;
                        let ids_shift = st.ids_buf.slice(4, ((cs - 1) as usize) * 4)?;
                        mtp.encode_step_nvme(
                            model.ctx(),
                            &mut batch,
                            &model.pipes,
                            tc,
                            &model.embed,
                            h_prefix,
                            ids_shift,
                            cs - 1,
                            mtp_c,
                            &st.prefill_scratch,
                            &mut cache.host_tok_idx_buf,
                            &mut cache.q4_accum_buf,
                            None,
                            None,
                        )?;
                    }
                    model.pipes.copy_bf16_slice(
                        &mut batch,
                        ph.view(),
                        prev_h.view(),
                        (cs - 1) * hc_d,
                        0,
                        hc_d,
                    )?;
                    st.had_prev_chunk_h = true;
                }
                batch.commit_and_wait()?;

                if let (Some(df), Some(df_sess), Some(cap_buf), Some(tail)) = (
                    model.dflash2.as_deref(),
                    st.dflash2_sess.as_mut(),
                    st.dflash2_cap_buf.as_ref(),
                    st.dflash2_tail.as_mut(),
                ) {
                    let concat_dim = df.config().concat_dim() as usize;
                    if need_df_cap {
                        let mut cap_host = vec![0_u16; (cs as usize) * concat_dim];
                        cap_buf.read_into(&mut cap_host)?;
                        let drop_prefix = st.dflash2_cap_start.saturating_sub(start);
                        if drop_prefix > 0 {
                            df_sess.skip_context(drop_prefix);
                        }
                        let kept_rows = &cap_host[drop_prefix * concat_dim..];
                        df_sess.push_captured_bf16(kept_rows)?;
                        tail.push_features(&cap_host, st.dflash2_keep_ctx);
                        tail.aligned_processed = cache.processed_tokens;
                    } else {
                        df_sess.skip_context(cs as usize);
                    }
                }

                if is_cp {
                    cache.last_h = st.prev_chunk_last_h.take();
                    cache.dflash2_tail = st.dflash2_tail.clone();
                    on_checkpoint(cache, self.cached_prefix_tokens + end);
                    st.prev_chunk_last_h = cache.last_h.take();
                }

                st.next_chunk_idx += 1;
                if !is_last_chunk {
                    self.phase = StreamPhase::Prefill(st);
                    return Ok(StreamStepOutcome::Continue);
                }

                // Prefill completed: sample token 0 and either finish or transition to decode.
                self.ttft_secs = st.prefill_start.elapsed().as_secs_f64();
                let prev_chunk_last_h = st.prev_chunk_last_h.take();
                let mut df_sess_opt = st.dflash2_sess.take();
                let mut df_tail_opt = st.dflash2_tail.take();
                let df_keep_ctx = st.dflash2_keep_ctx;
                let grammar_stopped_at_zero = st.grammar_stopped_at_zero;
                // Explicitly release the ~47 MiB prefill scratch arena before allocating decode
                // state.
                drop(st);

                if self.max_new_tokens == 0 || grammar_stopped_at_zero {
                    cache.last_h = prev_chunk_last_h;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Stop,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                let first_tok = self
                    .tok_out_buf
                    .as_ref()
                    .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
                    .read_scalar::<u32>(0)?;
                if self.eos_ids.contains(&first_tok) {
                    cache.last_h = prev_chunk_last_h;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Stop,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                if let Some(drv) = grammar {
                    drv.commit_token(first_tok)
                        .map_err(EngineError::InvalidInput)?;
                }
                if self.sampling.has_penalties() {
                    *self.freq_map.entry(first_tok).or_insert(0) += 1;
                }
                self.generated_ids.push(first_tok);
                let _ = self.loop_detector.push(first_tok);

                if !on_token(first_tok) {
                    cache.last_h = prev_chunk_last_h;
                    let reason = if cancel.load(Ordering::Relaxed) {
                        FinishReason::Cancelled
                    } else {
                        FinishReason::Stop
                    };
                    return Ok(StreamStepOutcome::Finished(
                        self.make_stats(0.0, reason, false, 0, 0, 0),
                    ));
                }
                if self.max_new_tokens == 1 {
                    cache.last_h = prev_chunk_last_h;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        0.0,
                        FinishReason::Length,
                        false,
                        0,
                        0,
                        0,
                    )));
                }

                if let (Some(df), Some(mut df_sess), Some(mut tail_ctx)) = (
                    model.dflash2.as_deref(),
                    df_sess_opt.take(),
                    df_tail_opt.take(),
                ) {
                    df_sess.observe_tokens(&[first_tok]);
                    tail_ctx.push_tokens(&[first_tok], df_keep_ctx);
                    df.flush_prefill_context(model.ctx(), &model.pipes, &mut df_sess)?;
                    let max_block = df.config().block_size as usize;
                    let concat_dim = df.config().concat_dim() as usize;
                    let verify_scratch =
                        model.new_scratch_for_ctx(max_block as u32, cache.max_ctx)?;
                    let verify_trace = model.new_verify_trace(max_block as u32)?;
                    let ids_buf = model
                        .ctx
                        .alloc_zeroed_buffer(max_block * 4, Placement::Host)?;
                    let rollback_ids_buf = model
                        .ctx
                        .alloc_zeroed_buffer(max_block * 4, Placement::Host)?;
                    let cap_buf = model
                        .ctx
                        .alloc_zeroed_buffer(max_block * concat_dim * 2, Placement::Host)?;
                    let out_tok_buf = model
                        .ctx
                        .alloc_zeroed_buffer(DFLASH2_MAX_BLOCK * 4, Placement::Host)?;
                    let slot_descs_buf = model.ctx.alloc_zeroed_buffer(
                        DFLASH2_MAX_BLOCK * std::mem::size_of::<BatchedSampleSlotDesc>(),
                        Placement::Host,
                    )?;
                    let accepted_buf = model
                        .ctx
                        .alloc_zeroed_buffer(DFLASH2_MAX_BLOCK * 4, Placement::Host)?;
                    cache.dflash2_tail = Some(tail_ctx.clone());
                    self.phase = StreamPhase::DecodeDFlash2(Box::new(DFlash2DecodeState {
                        verify_scratch,
                        verify_trace,
                        ids_buf,
                        rollback_ids_buf,
                        cap_buf,
                        out_tok_buf,
                        slot_descs_buf,
                        accepted_buf,
                        df_sess,
                        tail_ctx,
                        keep_ctx: df_keep_ctx,
                        last_committed_tok: first_tok,
                        pending_rollback: None,
                        anchor_emb: vec![0.0_f32; tc.hidden_size as usize],
                        prev_qsa_offsets: vec![0_u32; cache.layers.len()],
                        cap_host_scratch: vec![0_u16; max_block * concat_dim],
                        cap_gathered_scratch: Vec::with_capacity(max_block * concat_dim),
                        tree_masks_buf: None,
                        total_drafted: 0,
                        total_accepted: 0,
                        verify_cycles: 0,
                        decode_start: Instant::now(),
                    }));
                    return Ok(StreamStepOutcome::Continue);
                }

                if !self.use_mtp {
                    let in_buf = model.ctx.alloc_buffer(4, Placement::Host)?;
                    cache.mtp_layer = None;
                    cache.last_h = None;
                    self.phase = StreamPhase::DecodeSingle(Box::new(SingleDecodeState {
                        decode_scratch: None,
                        in_buf,
                        last_tok: first_tok,
                        decode_start: Instant::now(),
                        prior_mtp_used: false,
                        prior_drafted: 0,
                        prior_accepted: 0,
                        prior_verify_cycles: 0,
                        dflash2: None,
                    }));
                    return Ok(StreamStepOutcome::Continue);
                }

                // Store `last_h` directly on `cache` and defer allocating solo `VerifyTrace` /
                // `verify_scratch` until a solo `B = 1` MTP step actually runs! Continuous-batching
                // sessions (`B >= 2`) go straight into zero-copy Batched MTP with zero wasted
                // `cuMemAlloc`/`cuMemFree` latency.
                cache.last_h = prev_chunk_last_h;
                self.phase = StreamPhase::DecodeMtpPending {
                    last_tok: first_tok,
                    decode_start: Instant::now(),
                };
                Ok(StreamStepOutcome::Continue)
            }

            StreamPhase::DecodeSingle(mut st) => {
                let tc = &model.config.text_config;
                let idx_r = tc.indexer_compress_ratio.max(1);
                let mut finish_reason: Option<FinishReason> = None;
                let mut cycles = 0_usize;

                while self.generated_ids.len() < self.max_new_tokens && cycles < budget {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = Some(FinishReason::Cancelled);
                        break;
                    }
                    if cache.processed_tokens + 4 > cache.max_ctx {
                        cache.ensure_capacity(
                            &model.ctx,
                            &model.pipes,
                            tc,
                            cache.processed_tokens + 64,
                        )?;
                    }
                    let need_scratch = st
                        .decode_scratch
                        .as_ref()
                        .is_none_or(|sc| cache.max_ctx / idx_r + 16 > sc.max_idx_blocks);
                    if need_scratch {
                        st.decode_scratch = Some(model.new_scratch_for_ctx(1, cache.max_ctx)?);
                    }
                    let decode_scratch = st.decode_scratch.as_ref().ok_or_else(|| {
                        EngineError::InvalidInput("missing solo decode scratch".to_owned())
                    })?;
                    let gmask_buf = if let Some(drv) = grammar.as_deref_mut() {
                        match drv.next_mask().map_err(EngineError::InvalidInput)? {
                            MaskAction::Unconstrained => None,
                            MaskAction::Bitmask(words) => {
                                let mw = u32::try_from(words.len()).unwrap_or(0);
                                Some((model.ctx.buffer_from_slice(&words)?, mw))
                            }
                            MaskAction::Stop => {
                                finish_reason = Some(FinishReason::Stop);
                                break;
                            }
                        }
                    } else {
                        None
                    };
                    let pen_bufs = if self.sampling.has_penalties() {
                        model.build_penalty_bufs(&self.freq_map)?
                    } else {
                        None
                    };
                    let step_seed = self.next_seed();
                    st.in_buf
                        .write_slice(&[i32::try_from(st.last_tok).unwrap_or(0)])?;
                    let mut b = model.begin_decode_batch()?;
                    model.encode_forward_core(
                        &mut b,
                        st.in_buf.view(),
                        1,
                        cache,
                        decode_scratch,
                        None,
                        None,
                        self.tok_out_buf
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput("missing tok_out_buf".to_owned())
                            })?
                            .view(),
                        None,
                        self.sampling,
                        step_seed,
                        pen_bufs
                            .as_ref()
                            .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                        gmask_buf.as_ref().map(|(mb, mw)| (mb.view(), *mw)),
                        true,
                    )?;
                    b.commit_and_wait()?;
                    self.cached_generated_ids.push(st.last_tok);
                    cycles += 1;

                    let tok = self
                        .tok_out_buf
                        .as_ref()
                        .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
                        .read_scalar::<u32>(0)?;
                    if self.eos_ids.contains(&tok) {
                        finish_reason = Some(FinishReason::Stop);
                        break;
                    }
                    if let Some(drv) = grammar.as_deref_mut() {
                        drv.commit_token(tok).map_err(EngineError::InvalidInput)?;
                    }
                    if self.sampling.has_penalties() {
                        *self.freq_map.entry(tok).or_insert(0) += 1;
                    }
                    self.generated_ids.push(tok);
                    st.last_tok = tok;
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
                            "degenerate repetition loop detected; halting generation early"
                        );
                        finish_reason = Some(FinishReason::Stop);
                        break;
                    }
                }

                if finish_reason.is_none() && self.generated_ids.len() >= self.max_new_tokens {
                    finish_reason = Some(FinishReason::Length);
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

            StreamPhase::DecodeMtpPending {
                last_tok,
                decode_start,
            } => {
                // First solo `B = 1` MTP step: promote lazily into `DecodeMtp`.
                let tc = &model.config.text_config;
                let hc_d = tc.hc_count * tc.hidden_size;
                let verify_scratch = model.new_scratch_for_ctx(self.m_verify, cache.max_ctx)?;
                let verify_trace = model.new_verify_trace(self.m_verify)?;
                let verify_ids_buf = model
                    .ctx
                    .alloc_buffer((self.m_verify as usize) * 4, Placement::Host)?;
                let pending_toks_buf = model
                    .ctx
                    .alloc_buffer((self.m_verify as usize) * 4, Placement::Host)?;
                let rollback_ids_buf = model
                    .ctx
                    .alloc_buffer((self.m_verify as usize) * 4, Placement::Host)?;
                let draft_tok_bufs: Vec<B::Buffer> = (0..self.k_depth)
                    .map(|_| model.ctx.alloc_buffer(4, Placement::Host))
                    .collect::<std::result::Result<Vec<_>, BackendError>>()?;
                let mtp_chain_h = [
                    model
                        .ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
                    model
                        .ctx
                        .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?,
                ];
                let saved_verify_h = model.ctx.alloc_buffer(
                    (self.m_verify as usize) * (hc_d as usize) * 2,
                    Placement::DeviceUntracked,
                )?;
                if let Some(ref lh) = cache.last_h.take() {
                    let mut b0 = model.ctx.begin_concurrent_batch(true)?;
                    model.pipes.copy_bf16_slice(
                        &mut b0,
                        lh.view(),
                        saved_verify_h.view(),
                        0,
                        0,
                        hc_d,
                    )?;
                    b0.commit_and_wait()?;
                }
                let mut pending_sync_toks = Vec::with_capacity(self.m_verify as usize);
                pending_sync_toks.push(i32::try_from(last_tok).unwrap_or(0));
                let mut lookup = PromptLookupDrafter::new(&self.new_prompt_ids);
                lookup.extend(&[last_tok]);
                let shortlist_v = model
                    .mtp
                    .as_ref()
                    .map_or(crate::engine::mtp::DRAFT_SHORTLIST_VOCAB, |m| {
                        m.shortlist_vocab
                    });
                let mut draft_vocab = AdaptiveDraftVocab::new();
                draft_vocab.observe_tokens(&self.new_prompt_ids, shortlist_v);
                draft_vocab.observe_tokens(&[last_tok], shortlist_v);
                let depth_model = DinkelbachDepthModel::new(self.k_depth);
                let mtp_synced_offset: u32 = cache
                    .mtp_layer
                    .as_ref()
                    .and_then(LayerCache::qsa_offset)
                    .unwrap_or(0);
                self.phase = StreamPhase::DecodeMtp(Box::new(MtpDecodeState {
                    verify_scratch,
                    verify_trace,
                    verify_ids_buf,
                    pending_toks_buf,
                    rollback_ids_buf,
                    draft_tok_bufs,
                    mtp_chain_h,
                    saved_verify_h,
                    pending_sync_toks,
                    last_committed_tok: last_tok,
                    lookup,
                    depth_model,
                    draft_vocab,
                    total_drafted: 0,
                    total_accepted: 0,
                    verify_cycles: 0,
                    mtp_synced_offset,
                    last_saved_h_row: 0,
                    last_cycle_unsynced_drafts: 0,
                    prev_qsa_offsets: vec![0_u32; cache.layers.len()],
                    pending_rollback: None,
                    verify_ids_arr: [0_i32; 8],
                    target_ids_arr: [0_u32; 8],
                    decode_start,
                }));
                self.step(
                    model,
                    cache,
                    cancel,
                    max_decode_cycles,
                    grammar,
                    on_checkpoint,
                    on_token,
                )
            }

            StreamPhase::DecodeMtp(mut st) => {
                let tc = &model.config.text_config;
                let hc_d = tc.hc_count * tc.hidden_size;
                let idx_r = tc.indexer_compress_ratio.max(1);
                let mtp = model.mtp.as_ref().ok_or_else(|| {
                    EngineError::InvalidInput("MTP requested without loaded MTP head".to_owned())
                })?;

                let mut finish_reason: Option<FinishReason> = None;
                let mut cycles = 0_usize;

                while self.generated_ids.len() < self.max_new_tokens && cycles < budget {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = Some(FinishReason::Cancelled);
                        break;
                    }
                    if cache.processed_tokens + self.m_verify + 8 > cache.max_ctx {
                        cache.ensure_capacity(
                            &model.ctx,
                            &model.pipes,
                            tc,
                            cache.processed_tokens + self.m_verify + 64,
                        )?;
                        if cache.max_ctx / idx_r + 16 > st.verify_scratch.max_idx_blocks {
                            st.verify_scratch =
                                model.new_scratch_for_ctx(self.m_verify, cache.max_ctx)?;
                        }
                    }
                    let rem = self.max_new_tokens - self.generated_ids.len();
                    let cap_k = self.k_depth.min(rem.saturating_sub(1));
                    let cur_k = if cap_k == 0 {
                        0
                    } else {
                        st.depth_model.choose_k(cap_k)
                    };
                    if cur_k == 0 {
                        let t_cycle = Instant::now();
                        let step_seed = self.next_seed();
                        let sync_len = u32::try_from(st.pending_sync_toks.len()).unwrap_or(1);
                        st.pending_toks_buf.write_slice(&st.pending_sync_toks)?;
                        st.verify_ids_buf
                            .write_slice(&[i32::try_from(st.last_committed_tok).unwrap_or(0)])?;
                        let mut b = model.begin_decode_batch()?;
                        if let Some(rb_len) = st.pending_rollback.take() {
                            model.encode_rollback_partial_verify(
                                &mut b,
                                cache,
                                &st.verify_trace,
                                st.rollback_ids_buf.view(),
                                rb_len,
                            )?;
                            b.barrier()?;
                        }
                        if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                            let h_slice = st
                                .saved_verify_h
                                .slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                            mtp.encode_step_nvme_with_mrope(
                                model.ctx(),
                                &mut b,
                                &model.pipes,
                                tc,
                                &model.embed,
                                h_slice,
                                st.pending_toks_buf.view(),
                                sync_len,
                                mtp_c,
                                &st.verify_scratch,
                                &mut cache.host_tok_idx_buf,
                                &mut cache.q4_accum_buf,
                                None,
                                None,
                                None,
                                cache.rope_delta,
                                (cache.mtp_pending_pos_0_block, cache.mtp_pending_pos_0),
                                None,
                            )?;
                            st.mtp_synced_offset += sync_len;
                        }
                        if let Some(offset) = cache
                            .mtp_layer
                            .as_mut()
                            .and_then(LayerCache::qsa_offset_mut)
                        {
                            *offset = st.mtp_synced_offset;
                        }
                        b.barrier()?;
                        model.encode_forward_core(
                            &mut b,
                            st.verify_ids_buf.view(),
                            1,
                            cache,
                            &st.verify_scratch,
                            None,
                            Some(st.saved_verify_h.view()),
                            self.tok_out_buf
                                .as_ref()
                                .ok_or_else(|| {
                                    EngineError::InvalidInput("missing tok_out_buf".to_owned())
                                })?
                                .view(),
                            None,
                            self.sampling,
                            step_seed,
                            None,
                            None,
                            true,
                        )?;
                        b.commit_and_wait()?;
                        cycles += 1;
                        if cap_k > 0 {
                            st.depth_model
                                .observe(0, 0, t_cycle.elapsed().as_secs_f32() * 1000.0);
                        }
                        self.cached_generated_ids.push(st.last_committed_tok);
                        st.last_cycle_unsynced_drafts = 0;
                        st.last_saved_h_row = 0;

                        let tok = self
                            .tok_out_buf
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput("missing tok_out_buf".to_owned())
                            })?
                            .read_scalar::<u32>(0)?;
                        if self.eos_ids.contains(&tok) {
                            finish_reason = Some(FinishReason::Stop);
                            break;
                        }
                        self.generated_ids.push(tok);
                        st.draft_vocab.observe_tokens(&[tok], mtp.shortlist_vocab);
                        st.pending_sync_toks.clear();
                        st.pending_sync_toks.push(i32::try_from(tok).unwrap_or(0));
                        st.last_committed_tok = tok;
                        st.lookup.extend(&[tok]);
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
                                "degenerate repetition loop detected in MTP decode; halting early"
                            );
                            finish_reason = Some(FinishReason::Stop);
                            break;
                        }
                        if self.generated_ids.len() >= self.max_new_tokens {
                            finish_reason = Some(FinishReason::Length);
                            break;
                        }
                        continue;
                    }

                    let cur_m = u32::try_from(cur_k + 1).unwrap_or(3);
                    let cur_m_usize = cur_m as usize;
                    for (dst, l) in st.prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                        *dst = l.qsa_offset().unwrap_or(0);
                    }
                    let prev_processed = cache.processed_tokens;

                    let lookup_draft = st.lookup.try_draft(cur_k);
                    let sync_len = u32::try_from(st.pending_sync_toks.len()).unwrap_or(1);
                    st.pending_toks_buf.write_slice(&st.pending_sync_toks)?;
                    if let Some(ref pl_toks) = lookup_draft {
                        st.verify_ids_arr[0] = i32::try_from(st.last_committed_tok).unwrap_or(0);
                        for (j, &d_tok) in pl_toks.iter().enumerate() {
                            st.verify_ids_arr[j + 1] = i32::try_from(d_tok).unwrap_or(0);
                        }
                        st.verify_ids_buf
                            .write_slice(&st.verify_ids_arr[..cur_m_usize])?;
                    } else {
                        st.verify_ids_buf
                            .write_slice(&[i32::try_from(st.last_committed_tok).unwrap_or(0)])?;
                    }

                    let t_cycle = Instant::now();
                    let active_draft_vocab = st.draft_vocab.active_vocab(mtp.shortlist_vocab);
                    let mut batch = model.begin_decode_batch()?;
                    if let Some(rb_len) = st.pending_rollback.take() {
                        model.encode_rollback_partial_verify(
                            &mut batch,
                            cache,
                            &st.verify_trace,
                            st.rollback_ids_buf.view(),
                            rb_len,
                        )?;
                    }

                    if lookup_draft.is_some() {
                        if let Some(mtp_c) = cache.mtp_layer.as_mut() {
                            let h_slice = st
                                .saved_verify_h
                                .slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                            mtp.encode_step_nvme_with_mrope(
                                model.ctx(),
                                &mut batch,
                                &model.pipes,
                                tc,
                                &model.embed,
                                h_slice,
                                st.pending_toks_buf.view(),
                                sync_len,
                                mtp_c,
                                &st.verify_scratch,
                                &mut cache.host_tok_idx_buf,
                                &mut cache.q4_accum_buf,
                                None,
                                None,
                                None,
                                cache.rope_delta,
                                (cache.mtp_pending_pos_0_block, cache.mtp_pending_pos_0),
                                None,
                            )?;
                            st.mtp_synced_offset += sync_len;
                        }
                    } else {
                        let mtp_c = cache.mtp_layer.as_mut().ok_or_else(|| {
                            EngineError::InvalidInput("missing MTP layer cache".to_owned())
                        })?;
                        let h_slice = st
                            .saved_verify_h
                            .slice(0, (sync_len as usize) * (hc_d as usize) * 2)?;
                        mtp.encode_step_nvme_with_mrope(
                            model.ctx(),
                            &mut batch,
                            &model.pipes,
                            tc,
                            &model.embed,
                            h_slice,
                            st.pending_toks_buf.view(),
                            sync_len,
                            mtp_c,
                            &st.verify_scratch,
                            &mut cache.host_tok_idx_buf,
                            &mut cache.q4_accum_buf,
                            Some(st.mtp_chain_h[0].view()),
                            Some(st.draft_tok_bufs[0].view()),
                            Some(active_draft_vocab),
                            cache.rope_delta,
                            (cache.mtp_pending_pos_0_block, cache.mtp_pending_pos_0),
                            None,
                        )?;
                        st.mtp_synced_offset += sync_len;
                        model.pipes.mtp_pack_token(
                            &mut batch,
                            st.draft_tok_bufs[0].view(),
                            st.verify_ids_buf.view(),
                            0,
                            1,
                        )?;
                        for j in 1..cur_k {
                            let prev_h_slot = (j - 1) & 1;
                            let next_h_slot = j & 1;
                            mtp.encode_step_nvme_with_mrope(
                                model.ctx(),
                                &mut batch,
                                &model.pipes,
                                tc,
                                &model.embed,
                                st.mtp_chain_h[prev_h_slot].view(),
                                st.draft_tok_bufs[j - 1].view(),
                                1,
                                mtp_c,
                                &st.verify_scratch,
                                &mut cache.host_tok_idx_buf,
                                &mut cache.q4_accum_buf,
                                Some(st.mtp_chain_h[next_h_slot].view()),
                                Some(st.draft_tok_bufs[j].view()),
                                Some(active_draft_vocab),
                                cache.rope_delta,
                                (cache.mtp_pending_pos_0_block, cache.mtp_pending_pos_0),
                                None,
                            )?;
                            model.pipes.mtp_pack_token(
                                &mut batch,
                                st.draft_tok_bufs[j].view(),
                                st.verify_ids_buf.view(),
                                0,
                                u32::try_from(j + 1).unwrap_or(1),
                            )?;
                        }
                    }

                    if let Some(offset) = cache
                        .mtp_layer
                        .as_mut()
                        .and_then(LayerCache::qsa_offset_mut)
                    {
                        *offset = st.mtp_synced_offset;
                    }
                    batch.barrier()?;

                    let verify_seed = self.next_seed();
                    model.encode_forward_core(
                        &mut batch,
                        st.verify_ids_buf.view(),
                        cur_m,
                        cache,
                        &st.verify_scratch,
                        Some(&st.verify_trace),
                        Some(st.saved_verify_h.view()),
                        self.tok_out_buf
                            .as_ref()
                            .ok_or_else(|| {
                                EngineError::InvalidInput("missing tok_out_buf".to_owned())
                            })?
                            .view(),
                        Some(
                            self.prob_out_buf
                                .as_ref()
                                .ok_or_else(|| {
                                    EngineError::InvalidInput("missing prob_out_buf".to_owned())
                                })?
                                .view(),
                        ),
                        self.sampling,
                        verify_seed,
                        None,
                        None,
                        false,
                    )?;

                    batch.commit_and_wait()?;
                    let cycle_ms = t_cycle.elapsed().as_secs_f32() * 1000.0;
                    cycles += 1;

                    st.verify_ids_buf
                        .read_into(&mut st.verify_ids_arr[..cur_m_usize])?;
                    self.tok_out_buf
                        .as_ref()
                        .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
                        .read_into(&mut st.target_ids_arr[..cur_m_usize])?;
                    let accepted = matched_draft_len(
                        &st.verify_ids_arr[..cur_m_usize],
                        &st.target_ids_arr[..cur_m_usize],
                    );

                    if lookup_draft.is_none() {
                        st.depth_model.observe(cur_k, accepted, cycle_ms);
                    }
                    st.total_drafted += cur_k;
                    st.total_accepted += accepted;
                    st.verify_cycles += 1;

                    let mut effective_accepted = accepted;
                    let mut hit_eos = false;
                    for j in 0..accepted {
                        let tok = u32::try_from(st.verify_ids_arr[j + 1]).unwrap_or(0);
                        if self.eos_ids.contains(&tok) {
                            effective_accepted = j;
                            hit_eos = true;
                            break;
                        }
                    }
                    let bonus_tok = st.target_ids_arr[effective_accepted];
                    if !hit_eos && self.eos_ids.contains(&bonus_tok) {
                        hit_eos = true;
                    }

                    let committed_len = u32::try_from(effective_accepted + 1).unwrap_or(1);
                    st.last_saved_h_row = committed_len.saturating_sub(1);
                    st.last_cycle_unsynced_drafts = u32::try_from(effective_accepted).unwrap_or(0);
                    if effective_accepted == cur_k {
                        Qwen4Model::swap_commit_verify_state(cache, &mut st.verify_trace);
                    } else {
                        Qwen4Model::apply_partial_qsa_rollback(
                            cache,
                            &st.prev_qsa_offsets,
                            prev_processed,
                            committed_len,
                        );
                        st.rollback_ids_buf
                            .write_slice(&st.verify_ids_arr[..cur_m_usize])?;
                        st.pending_rollback = Some(committed_len);
                    }

                    self.cached_generated_ids.push(st.last_committed_tok);
                    let mut newly_emitted = Vec::with_capacity(effective_accepted + 1);
                    for j in 0..effective_accepted {
                        let d_tok = u32::try_from(st.verify_ids_arr[j + 1]).unwrap_or(0);
                        self.cached_generated_ids.push(d_tok);
                        newly_emitted.push(d_tok);
                    }
                    if !hit_eos {
                        newly_emitted.push(bonus_tok);
                    }

                    st.pending_sync_toks.clear();
                    for &t in &newly_emitted {
                        st.pending_sync_toks.push(i32::try_from(t).unwrap_or(0));
                    }
                    if !newly_emitted.is_empty() {
                        st.last_committed_tok = *newly_emitted.last().unwrap_or(&bonus_tok);
                    }
                    st.lookup.extend(&newly_emitted);
                    st.draft_vocab
                        .observe_tokens(&newly_emitted, mtp.shortlist_vocab);

                    let mut stop_now = hit_eos;
                    for tok in newly_emitted {
                        self.generated_ids.push(tok);
                        if !on_token(tok) {
                            finish_reason = Some(if cancel.load(Ordering::Relaxed) {
                                FinishReason::Cancelled
                            } else {
                                FinishReason::Stop
                            });
                            stop_now = true;
                            break;
                        }
                        if let Some(period) = self.loop_detector.push(tok) {
                            tracing::warn!(
                                period,
                                generated_tokens = self.generated_ids.len(),
                                "degenerate repetition loop detected in MTP decode; halting early"
                            );
                            finish_reason = Some(FinishReason::Stop);
                            stop_now = true;
                            break;
                        }
                        if self.generated_ids.len() >= self.max_new_tokens {
                            finish_reason = Some(FinishReason::Length);
                            stop_now = true;
                            break;
                        }
                    }
                    if hit_eos && finish_reason.is_none() {
                        finish_reason = Some(FinishReason::Stop);
                    }
                    if stop_now {
                        break;
                    }
                }

                if finish_reason.is_none() && self.generated_ids.len() >= self.max_new_tokens {
                    finish_reason = Some(FinishReason::Length);
                }

                if let Some(reason) = finish_reason {
                    self.finalize_mtp_state(model, cache, &mut st)?;
                    let decode_secs = st.decode_start.elapsed().as_secs_f64();
                    Ok(StreamStepOutcome::Finished(self.make_stats(
                        decode_secs,
                        reason,
                        true,
                        st.total_drafted,
                        st.total_accepted,
                        st.verify_cycles,
                    )))
                } else {
                    self.phase = StreamPhase::DecodeMtp(st);
                    Ok(StreamStepOutcome::Continue)
                }
            }

            StreamPhase::DecodeDFlash2(mut st) => {
                let Some(df) = model.dflash2.as_deref() else {
                    return Err(EngineError::InvalidConfig(
                        "DecodeDFlash2 phase active without attached DFlash2 model".to_owned(),
                    ));
                };
                let tc = &model.config.text_config;
                let idx_r = tc.indexer_compress_ratio.max(1);
                let max_block = df.config().block_size as usize;
                let concat_dim = df.config().concat_dim() as usize;
                let cap_ids = df.target_layer_ids();
                let mut finish_reason: Option<FinishReason> = None;
                let mut cycles_this_step = 0_usize;

                let mut verify_ids_arr = [0_i32; DFLASH2_MAX_BLOCK];
                let mut slot_descs_arr = [BatchedSampleSlotDesc::default(); DFLASH2_MAX_BLOCK];
                let mut target_preds_arr = [0_u32; DFLASH2_MAX_BLOCK];
                let mut acc_flags_arr = [0_u32; DFLASH2_MAX_BLOCK];

                while self.generated_ids.len() < self.max_new_tokens && cycles_this_step < budget {
                    if cancel.load(Ordering::Relaxed) {
                        finish_reason = Some(FinishReason::Cancelled);
                        break;
                    }
                    if cache.processed_tokens + (max_block as u32) + 4 > cache.max_ctx {
                        cache.ensure_capacity(
                            &model.ctx,
                            &model.pipes,
                            tc,
                            cache.processed_tokens + 128,
                        )?;
                    }
                    if cache.max_ctx / idx_r + 16 > st.verify_scratch.max_idx_blocks {
                        st.verify_scratch =
                            model.new_scratch_for_ctx(max_block as u32, cache.max_ctx)?;
                    }
                    let rem = self.max_new_tokens - self.generated_ids.len();
                    let has_pen = self.sampling.has_penalties();
                    let has_gram = grammar.is_some();

                    // V5-P1: Check root grammar state before drafting; if `Stop`, terminate
                    // cleanly. If `compute_ff_tokens()` yields deterministic Jump-Forward tokens,
                    // skip the 5-layer DFlash2 draft pass completely and verify them as a
                    // 100%-certain chain!
                    let mut root_mask_opt: Option<MaskAction> = None;
                    let mut jump_forward_toks: Vec<u32> = Vec::new();
                    let mut gram_spec_ok = true;
                    if let Some(drv) = grammar.as_deref_mut() {
                        match drv.next_mask().map_err(EngineError::InvalidInput)? {
                            MaskAction::Stop => {
                                finish_reason = Some(FinishReason::Stop);
                                break;
                            }
                            other => {
                                gram_spec_ok = drv.supports_speculative();
                                if gram_spec_ok && rem > 1 {
                                    let ff = drv.compute_ff_tokens();
                                    if !ff.is_empty() {
                                        let take = ff
                                            .len()
                                            .min(rem.saturating_sub(1))
                                            .min(df.max_drafts());
                                        jump_forward_toks.extend_from_slice(&ff[..take]);
                                    }
                                }
                                root_mask_opt = Some(other);
                            }
                        }
                    }

                    let max_d = if has_gram && !gram_spec_ok {
                        0
                    } else {
                        rem.saturating_sub(1).min(df.max_drafts())
                    };
                    let need_tree_f32_path = has_pen || has_gram;
                    let use_stoch_tree = max_d > 1
                        && !self.sampling.is_greedy()
                        && !need_tree_f32_path
                        && df.use_stoch_tree()
                        && model.pipes.has_tree_verify_sample()
                        && model.can_use_spec_tree(cache, max_d);
                    let use_leviathan = max_d > 0
                        && !use_stoch_tree
                        && !need_tree_f32_path
                        && df.has_gpu_selector()
                        && !self.sampling.is_greedy();
                    let allow_tree = (self.sampling.is_greedy()
                        && model.can_use_spec_tree(cache, max_d))
                        || use_stoch_tree
                        || (need_tree_f32_path
                            && max_d > 1
                            && model.pipes.has_tree_verify_sample()
                            && model.can_use_spec_tree(cache, max_d));

                    let selector_seed = self.next_seed();
                    let commit_for_draft = st.pending_rollback.take();
                    let mut proposal = if !jump_forward_toks.is_empty() {
                        // Deterministic Jump-Forward: keep any pending commit for the verify batch
                        // and skip the 5-layer DFlash2 draft forward completely!
                        st.pending_rollback = commit_for_draft;
                        DraftProposal::Tree(DraftTreeW8::from_chain(
                            st.last_committed_tok,
                            &jump_forward_toks,
                        ))
                    } else if max_d > 0 {
                        model.embed_row_f32_into(st.last_committed_tok, &mut st.anchor_emb)?;
                        df.propose_tree_or_chain(
                            model.ctx(),
                            &model.pipes,
                            &mut st.df_sess,
                            st.last_committed_tok,
                            &st.anchor_emb,
                            &model.lm_head,
                            model.vocab_map.as_deref(),
                            max_d,
                            if use_leviathan || use_stoch_tree || need_tree_f32_path {
                                self.sampling
                            } else {
                                SamplingConfig::default()
                            },
                            selector_seed,
                            allow_tree,
                            |batch| {
                                if let Some(pending) = commit_for_draft {
                                    model.encode_pending_dflash_commit(
                                        batch,
                                        cache,
                                        &st.verify_trace,
                                        st.rollback_ids_buf.view(),
                                        pending,
                                    )?;
                                }
                                Ok(())
                            },
                        )?
                    } else {
                        st.pending_rollback = commit_for_draft;
                        DraftProposal::Chain(Vec::new())
                    };

                    // Unify to `DraftProposal::Tree` whenever per-node grammar masks or
                    // ancestor-incremental penalties are active so chains, Jump-Forward, and
                    // branching trees share one mathematically exact GPU verification path!
                    let mut tree_mask_meta: Option<(u32, u8)> = None;
                    if need_tree_f32_path {
                        let raw_tree = match proposal {
                            DraftProposal::Tree(t) => t,
                            DraftProposal::Chain(c) => {
                                DraftTreeW8::from_chain(st.last_committed_tok, &c)
                            }
                        };
                        if let Some(drv) = grammar.as_deref_mut() {
                            let root_m = root_mask_opt.take().unwrap_or(MaskAction::Unconstrained);
                            let PrunedTreeMasks {
                                tree: pruned,
                                masks: masks_per_node,
                                mask_words,
                                row_bits,
                            } = collect_tree_grammar_masks(&raw_tree, drv, root_m)
                                .map_err(EngineError::InvalidInput)?;
                            if row_bits != 0 && mask_words > 0 {
                                let needed_words = DFLASH2_MAX_BLOCK * (mask_words as usize);
                                let reallocate = st
                                    .tree_masks_buf
                                    .as_ref()
                                    .is_none_or(|(_, mw)| *mw < mask_words);
                                if reallocate {
                                    let buf = model
                                        .ctx
                                        .alloc_zeroed_buffer(needed_words * 4, Placement::Host)?;
                                    st.tree_masks_buf = Some((buf, mask_words));
                                }
                                if let Some((ref mut buf, _)) = st.tree_masks_buf {
                                    let mut flat =
                                        vec![0u32; pruned.width() * (mask_words as usize)];
                                    for (u, m_opt) in masks_per_node.iter().enumerate() {
                                        if let Some(words) = m_opt {
                                            let dst = &mut flat[u * (mask_words as usize)
                                                ..(u + 1) * (mask_words as usize)];
                                            let copy_n = dst.len().min(words.len());
                                            dst[..copy_n].copy_from_slice(&words[..copy_n]);
                                        }
                                    }
                                    buf.write_slice(&flat)?;
                                }
                                tree_mask_meta = Some((mask_words, row_bits));
                            }
                            proposal = DraftProposal::Tree(pruned);
                        } else {
                            proposal = DraftProposal::Tree(raw_tree);
                        }
                    }

                    let (k, verify_len, spec_tree_opt, tree_sample_params) = match &proposal {
                        DraftProposal::Chain(proposed) => {
                            verify_ids_arr[0] = i32::try_from(st.last_committed_tok).unwrap_or(0);
                            for (j, &t) in proposed.iter().enumerate() {
                                verify_ids_arr[j + 1] = i32::try_from(t).unwrap_or(0);
                            }
                            (proposed.len(), 1 + proposed.len(), None, None)
                        }
                        DraftProposal::Tree(tree) => {
                            let w = tree.width();
                            for (j, &t) in tree.tokens.iter().enumerate() {
                                verify_ids_arr[j] = i32::try_from(t).unwrap_or(0);
                            }
                            let meta_opt = (!tree.is_chain()).then(|| tree.to_meta());
                            let samp_opt =
                                (!self.sampling.is_greedy() || need_tree_f32_path).then(|| {
                                    tree.to_sample_w8(
                                        model.active_vocab(),
                                        model.vocab_map.is_some(),
                                        0x42,
                                    )
                                });
                            (tree.n_nodes(), w, meta_opt, samp_opt)
                        }
                    };
                    let verify_ids = &verify_ids_arr[..verify_len];
                    st.ids_buf.write_slice(verify_ids)?;
                    if (use_leviathan && k > 0 && spec_tree_opt.is_none())
                        || tree_sample_params.is_some()
                    {
                        let inv_temp = if self.sampling.is_greedy() {
                            0.0
                        } else {
                            1.0 / self.sampling.temperature
                        };
                        for desc in &mut slot_descs_arr[..verify_len] {
                            *desc = BatchedSampleSlotDesc {
                                inv_temp,
                                top_p: self.sampling.top_p,
                                min_p: self.sampling.min_p,
                                top_k: self.sampling.top_k,
                                rng_seed: self.next_seed(),
                                ..BatchedSampleSlotDesc::default()
                            };
                        }
                        st.slot_descs_buf
                            .write_slice(&slot_descs_arr[..verify_len])?;
                    }

                    let pen_bufs = if has_pen {
                        model.build_penalty_bufs(&self.freq_map)?
                    } else {
                        None
                    };
                    let tree_delta_penalties = if has_pen && verify_len > 1 {
                        if let DraftProposal::Tree(ref tree) = proposal {
                            let mut dp = TreeDeltaPenaltyParams {
                                width: verify_len as u32,
                                v: model.active_vocab(),
                                rep_penalty: self.sampling.repetition_penalty,
                                presence_penalty: self.sampling.presence_penalty,
                                frequency_penalty: self.sampling.frequency_penalty,
                                parent: [-1; 8],
                                verify_toks: [u32::MAX; 8],
                                prior_counts: [0; 8],
                                ..TreeDeltaPenaltyParams::default()
                            };
                            for u in 0..verify_len.min(8) {
                                dp.parent[u] = tree.parent[u];
                                let orig = tree.tokens[u];
                                dp.verify_toks[u] =
                                    model.orig_to_compact_id(orig).unwrap_or(u32::MAX);
                                dp.prior_counts[u] = self.freq_map.get(&orig).copied().unwrap_or(0);
                            }
                            Some(dp)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let prev_processed = cache.processed_tokens;
                    for (dst, lc) in st.prev_qsa_offsets.iter_mut().zip(cache.layers.iter()) {
                        *dst = lc.qsa_offset().unwrap_or(0);
                    }

                    let verify_seed = self.next_seed();
                    let t_v = Instant::now();
                    let mut batch = model.begin_decode_batch()?;
                    if let Some(pending) = st.pending_rollback.take() {
                        model.encode_pending_dflash_commit(
                            &mut batch,
                            cache,
                            &st.verify_trace,
                            st.rollback_ids_buf.view(),
                            pending,
                        )?;
                        batch.barrier()?;
                    }
                    let tree_masks_view = tree_mask_meta.and_then(|(mw, bits)| {
                        st.tree_masks_buf
                            .as_ref()
                            .map(|(buf, _)| (buf.view(), mw, bits))
                    });
                    let tree_sample = tree_sample_params.map(|params| DFlashTreeSampleViews {
                        slot_descs: st.slot_descs_buf.view(),
                        params,
                        tree_masks: tree_masks_view,
                        tree_delta_penalties,
                    });
                    let leviathan = (use_leviathan && k > 0 && tree_sample.is_none()).then(|| {
                        DFlashLeviathanViews {
                            slot_descs: st.slot_descs_buf.view(),
                            draft_ids: st.df_sess.s_draft_ids.view(),
                            draft_dist: st.df_sess.s_draft_dist.view(),
                            out_accepted: st.accepted_buf.view(),
                            sparse_m: DFLASH2_SPARSE_M as u32,
                        }
                    });
                    model.encode_forward_with_verify_tree(
                        &mut batch,
                        st.ids_buf.view(),
                        verify_len as u32,
                        cache,
                        &st.verify_scratch,
                        (k > 0).then_some(&st.verify_trace),
                        None,
                        st.out_tok_buf.view(),
                        None,
                        self.sampling,
                        verify_seed,
                        pen_bufs
                            .as_ref()
                            .map(|(ib, cb, n)| (ib.view(), cb.view(), *n)),
                        None,
                        false,
                        true,
                        Some((cap_ids, st.cap_buf.view())),
                        leviathan,
                        tree_sample,
                        spec_tree_opt,
                    )?;
                    batch.commit_and_wait()?;
                    let verify_ms = (t_v.elapsed().as_secs_f64() * 1e3) as f32;

                    let target_preds = &mut target_preds_arr[..verify_len];
                    st.out_tok_buf.read_into(target_preds)?;
                    let accepted_rows: Vec<u32> = match &proposal {
                        DraftProposal::Chain(proposed) => {
                            let mut accepted = 0_usize;
                            if use_leviathan && k > 0 {
                                let acc_flags = &mut acc_flags_arr[..k];
                                st.accepted_buf.read_into(acc_flags)?;
                                while accepted < k && acc_flags[accepted] != 0 {
                                    accepted += 1;
                                }
                            } else {
                                while accepted < k && target_preds[accepted] == proposed[accepted] {
                                    accepted += 1;
                                }
                            }
                            (0..=(accepted as u32)).collect()
                        }
                        DraftProposal::Tree(tree) => {
                            let (rows, _bonus) = tree.walk(target_preds);
                            rows
                        }
                    };
                    let committed_len = accepted_rows.len();
                    let accepted = committed_len - 1;

                    if k > 0 {
                        match &proposal {
                            DraftProposal::Chain(_) => {
                                if accepted == k {
                                    Qwen4Model::swap_commit_verify_state(
                                        cache,
                                        &mut st.verify_trace,
                                    );
                                } else {
                                    Qwen4Model::apply_partial_qsa_rollback(
                                        cache,
                                        &st.prev_qsa_offsets,
                                        prev_processed,
                                        committed_len as u32,
                                    );
                                    st.rollback_ids_buf.write_slice(verify_ids)?;
                                    st.pending_rollback =
                                        Some(PendingDFlashCommit::Chain(committed_len as u32));
                                }
                            }
                            DraftProposal::Tree(tree) => {
                                if tree.is_chain() {
                                    if accepted == k {
                                        Qwen4Model::swap_commit_verify_state(
                                            cache,
                                            &mut st.verify_trace,
                                        );
                                    } else {
                                        Qwen4Model::apply_partial_qsa_rollback(
                                            cache,
                                            &st.prev_qsa_offsets,
                                            prev_processed,
                                            committed_len as u32,
                                        );
                                        st.rollback_ids_buf.write_slice(verify_ids)?;
                                        st.pending_rollback =
                                            Some(PendingDFlashCommit::Chain(committed_len as u32));
                                    }
                                } else {
                                    let (commit_meta, needs_kv_compact) =
                                        tree.commit_meta(&accepted_rows);
                                    Qwen4Model::apply_partial_qsa_rollback(
                                        cache,
                                        &st.prev_qsa_offsets,
                                        prev_processed,
                                        committed_len as u32,
                                    );
                                    st.rollback_ids_buf.write_slice(verify_ids)?;
                                    st.pending_rollback = Some(PendingDFlashCommit::Tree {
                                        meta: commit_meta,
                                        prev_qsa_offsets: st.prev_qsa_offsets.clone(),
                                        needs_kv_compact,
                                    });
                                }
                            }
                        }
                        st.df_sess.observe_verify(k, accepted, verify_ms);
                    }

                    // Record committed token inputs into `cached_generated_ids` and DFlash2
                    // captured features along `accepted_rows`!
                    for &r in &accepted_rows {
                        self.cached_generated_ids
                            .push(verify_ids[r as usize].cast_unsigned());
                    }
                    let is_contiguous_prefix = accepted_rows
                        .iter()
                        .enumerate()
                        .all(|(i, &r)| r == (i as u32));
                    if is_contiguous_prefix {
                        let n = committed_len * concat_dim;
                        st.cap_buf.read_into(&mut st.cap_host_scratch[..n])?;
                        st.df_sess.push_captured_bf16(&st.cap_host_scratch[..n])?;
                        st.tail_ctx
                            .push_features(&st.cap_host_scratch[..n], st.keep_ctx);
                    } else {
                        let n_all = verify_len * concat_dim;
                        st.cap_buf.read_into(&mut st.cap_host_scratch[..n_all])?;
                        st.cap_gathered_scratch.clear();
                        for &r in &accepted_rows {
                            let off = (r as usize) * concat_dim;
                            st.cap_gathered_scratch
                                .extend_from_slice(&st.cap_host_scratch[off..off + concat_dim]);
                        }
                        st.df_sess.push_captured_bf16(&st.cap_gathered_scratch)?;
                        st.tail_ctx
                            .push_features(&st.cap_gathered_scratch, st.keep_ctx);
                    }
                    st.tail_ctx.aligned_processed = cache.processed_tokens;

                    st.verify_cycles += 1;
                    st.total_drafted += k;
                    st.total_accepted += accepted;
                    cycles_this_step += 1;

                    let mut stopped = false;
                    for &r in &accepted_rows {
                        let tok = target_preds[r as usize];
                        if self.eos_ids.contains(&tok) {
                            finish_reason = Some(FinishReason::Stop);
                            stopped = true;
                            break;
                        }
                        self.generated_ids.push(tok);
                        if has_pen {
                            *self.freq_map.entry(tok).or_insert(0) += 1;
                        }
                        if let Some(drv) = grammar.as_deref_mut() {
                            drv.commit_token(tok).map_err(EngineError::InvalidInput)?;
                        }
                        st.df_sess.observe_tokens(&[tok]);
                        st.tail_ctx.push_tokens(&[tok], st.keep_ctx);
                        st.last_committed_tok = tok;
                        if !on_token(tok) {
                            finish_reason = Some(if cancel.load(Ordering::Relaxed) {
                                FinishReason::Cancelled
                            } else {
                                FinishReason::Stop
                            });
                            stopped = true;
                            break;
                        }
                        if self.loop_detector.push(tok).is_some() {
                            tracing::warn!(
                                generated = self.generated_ids.len(),
                                "breaking degenerate repetition loop during DFlash2 streaming"
                            );
                            finish_reason = Some(FinishReason::Stop);
                            stopped = true;
                            break;
                        }
                        if self.generated_ids.len() >= self.max_new_tokens {
                            finish_reason = Some(FinishReason::Length);
                            stopped = true;
                            break;
                        }
                    }
                    if stopped {
                        break;
                    }
                }

                if let Some(reason) = finish_reason {
                    self.finalize_dflash2_state(model, cache, &mut st)?;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        st.decode_start.elapsed().as_secs_f64(),
                        reason,
                        st.verify_cycles > 0,
                        st.total_drafted,
                        st.total_accepted,
                        st.verify_cycles,
                    )));
                }
                if self.generated_ids.len() >= self.max_new_tokens {
                    self.finalize_dflash2_state(model, cache, &mut st)?;
                    return Ok(StreamStepOutcome::Finished(self.make_stats(
                        st.decode_start.elapsed().as_secs_f64(),
                        FinishReason::Length,
                        st.verify_cycles > 0,
                        st.total_drafted,
                        st.total_accepted,
                        st.verify_cycles,
                    )));
                }
                self.phase = StreamPhase::DecodeDFlash2(st);
                Ok(StreamStepOutcome::Continue)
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

    /// Flushes any deferred DeltaNet/PLE partial rollback from DFlash2 verify and persists the
    /// aligned rolling tail context onto `cache.dflash2_tail` for `PrefixCache` reuse.
    fn finalize_dflash2_state(
        &self,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        st: &mut DFlash2DecodeState<B>,
    ) -> Result<()> {
        if let Some(pending) = st.pending_rollback.take() {
            let mut b_end = model.begin_decode_batch()?;
            model.encode_pending_dflash_commit(
                &mut b_end,
                cache,
                &st.verify_trace,
                st.rollback_ids_buf.view(),
                pending,
            )?;
            b_end.commit_and_wait()?;
        }
        st.tail_ctx.aligned_processed = cache.processed_tokens;
        cache.dflash2_tail = Some(st.tail_ctx.clone());
        Ok(())
    }

    /// Flushes any deferred DeltaNet/PLE rollback, synchronizes remaining accepted draft tokens
    /// into `cache.mtp_layer` so `mtp_layer.offset == cache.processed_tokens - 1`, and saves the
    /// final `last_h` row so subsequent prefix-cache hits reuse MTP with zero KV drift.
    fn finalize_mtp_state(
        &self,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        st: &mut MtpDecodeState<B>,
    ) -> Result<()> {
        let tc = &model.config.text_config;
        let hc_d = tc.hc_count * tc.hidden_size;
        let final_h = model
            .ctx
            .alloc_buffer((hc_d as usize) * 2, Placement::DeviceUntracked)?;
        let mut b_end = model.begin_decode_batch()?;
        if let Some(rb_len) = st.pending_rollback.take() {
            model.encode_rollback_partial_verify(
                &mut b_end,
                cache,
                &st.verify_trace,
                st.rollback_ids_buf.view(),
                rb_len,
            )?;
        }
        if st.last_cycle_unsynced_drafts > 0
            && let (Some(mtp), Some(mtp_c)) = (model.mtp.as_ref(), cache.mtp_layer.as_mut())
        {
            let unsynced = st.last_cycle_unsynced_drafts;
            let h_slice = st
                .saved_verify_h
                .slice(0, (unsynced as usize) * (hc_d as usize) * 2)?;
            let ids_slice = st.verify_ids_buf.slice(4, (unsynced as usize) * 4)?;
            mtp.encode_step_nvme_with_mrope(
                model.ctx(),
                &mut b_end,
                &model.pipes,
                tc,
                &model.embed,
                h_slice,
                ids_slice,
                unsynced,
                mtp_c,
                &st.verify_scratch,
                &mut cache.host_tok_idx_buf,
                &mut cache.q4_accum_buf,
                None,
                None,
                None,
                cache.rope_delta,
                (cache.mtp_pending_pos_0_block, cache.mtp_pending_pos_0),
                None,
            )?;
            st.mtp_synced_offset += unsynced;
            st.last_cycle_unsynced_drafts = 0;
        }
        model.pipes.copy_bf16_slice(
            &mut b_end,
            st.saved_verify_h.view(),
            final_h.view(),
            st.last_saved_h_row * hc_d,
            0,
            hc_d,
        )?;
        b_end.commit_and_wait()?;
        cache.last_h = Some(final_h);

        // Hard safety invariant: never leave a misaligned `mtp_layer` in a cache that may be
        // inserted into `PrefixCache` or `StatePool`.
        let expected_mtp_off = cache.processed_tokens.saturating_sub(1);
        if let Some(offset) = cache.mtp_layer.as_ref().and_then(LayerCache::qsa_offset)
            && offset != expected_mtp_off
        {
            tracing::debug!(
                mtp_offset = offset,
                expected = expected_mtp_off,
                "dropping misaligned MTP layer cache on session exit"
            );
            cache.mtp_layer = None;
        }
        Ok(())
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

/// Checks whether `token_id` is permitted by a [`MaskAction`].
fn mask_allows_token(mask: &MaskAction, token_id: u32) -> bool {
    match mask {
        MaskAction::Unconstrained => true,
        MaskAction::Stop => false,
        MaskAction::Bitmask(words) => {
            let w = (token_id >> 5) as usize;
            let b = token_id & 31;
            words.get(w).is_some_and(|&word| ((word >> b) & 1) != 0)
        }
    }
}

/// Output of [`collect_tree_grammar_masks`].
struct PrunedTreeMasks {
    tree: DraftTreeW8,
    masks: Vec<Option<Vec<u32>>>,
    mask_words: u32,
    row_bits: u8,
}

/// DFS-walks `raw_tree` with a speculative-capable [`GrammarDriver`] (`clade:DES-478` V5-P1):
/// - Prunes any drafted child disallowed by its parent node's grammar bitmask.
/// - Collects per-node `u32` bitmasks for all surviving nodes via `commit_token` + `next_mask` +
///   exact `rollback(1)` on unwind so `drv` returns unchanged to the root state.
fn collect_tree_grammar_masks<G: GrammarDriver + ?Sized>(
    raw_tree: &DraftTreeW8,
    drv: &mut G,
    root_mask: MaskAction,
) -> std::result::Result<PrunedTreeMasks, String> {
    let n = raw_tree.width();
    let mut keep = vec![false; n];
    let mut raw_masks: Vec<Option<Vec<u32>>> = vec![None; n];
    if n == 0 {
        return Ok(PrunedTreeMasks {
            tree: raw_tree.clone(),
            masks: Vec::new(),
            mask_words: 0,
            row_bits: 0,
        });
    }

    keep[0] = true;
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (r, &parent_r) in raw_tree.parent.iter().enumerate().take(n).skip(1) {
        if let Ok(p) = usize::try_from(parent_r)
            && p < n
        {
            children_of[p].push(r);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs<G: GrammarDriver + ?Sized>(
        u: usize,
        u_mask: MaskAction,
        raw_tree: &DraftTreeW8,
        children_of: &[Vec<usize>],
        drv: &mut G,
        keep: &mut [bool],
        raw_masks: &mut [Option<Vec<u32>>],
    ) -> std::result::Result<(), String> {
        let children = &children_of[u];
        if drv.supports_speculative() {
            for &c in children {
                let tok = raw_tree.tokens[c];
                if !mask_allows_token(&u_mask, tok) {
                    continue;
                }
                if drv.commit_token(tok).is_err() {
                    continue;
                }
                let child_mask_res = drv.next_mask();
                let visit_res = match child_mask_res {
                    Ok(MaskAction::Stop) => {
                        // Accepting stop after `tok`: keep `c` as a leaf so verifying `u -> c`
                        // can still accept `tok`, but do not expand children beyond `c`.
                        keep[c] = true;
                        Ok(())
                    }
                    Ok(child_mask) => {
                        keep[c] = true;
                        dfs(c, child_mask, raw_tree, children_of, drv, keep, raw_masks)
                    }
                    Err(e) => Err(e),
                };
                drv.rollback(1)?;
                visit_res?;
            }
        }
        if let MaskAction::Bitmask(words) = u_mask {
            raw_masks[u] = Some(words);
        }
        Ok(())
    }

    dfs(
        0,
        root_mask,
        raw_tree,
        &children_of,
        drv,
        &mut keep,
        &mut raw_masks,
    )?;

    let (pruned, old_to_new) = raw_tree.prune_with_keep(&keep);
    let mut compact_masks: Vec<Option<Vec<u32>>> = vec![None; pruned.width()];
    let mut max_words = 0_u32;
    let mut row_bits = 0_u8;
    for (old_idx, new_opt) in old_to_new.into_iter().enumerate() {
        if let Some(new_idx) = new_opt
            && let Some(words) = raw_masks[old_idx].take()
        {
            max_words = max_words.max(u32::try_from(words.len()).unwrap_or(0));
            if new_idx < 8 {
                row_bits |= 1u8 << new_idx;
            }
            compact_masks[new_idx] = Some(words);
        }
    }
    Ok(PrunedTreeMasks {
        tree: pruned,
        masks: compact_masks,
        mask_words: max_words,
        row_bits,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        DraftTreeW8, GrammarDriver, MaskAction, PrunedTreeMasks, collect_tree_grammar_masks,
    };

    /// Deterministic toy grammar: position 0 allows {1, 2}, after `1` allows {3}, after `2` allows
    /// {4, 5}, after depth 2 stops. Verifies pruning + exact rollback invariance.
    struct ToyTreeGrammar {
        history: Vec<u32>,
    }

    impl GrammarDriver for ToyTreeGrammar {
        fn next_mask(&mut self) -> Result<MaskAction, String> {
            let w = match self.history.as_slice() {
                [] => (1 << 1) | (1 << 2),
                [1] => 1 << 3,
                [2] => (1 << 4) | (1 << 5),
                _ => return Ok(MaskAction::Stop),
            };
            Ok(MaskAction::Bitmask(vec![w]))
        }

        fn commit_token(&mut self, tok: u32) -> Result<(), String> {
            self.history.push(tok);
            Ok(())
        }

        fn supports_speculative(&self) -> bool {
            true
        }

        fn rollback(&mut self, num_tokens: usize) -> Result<(), String> {
            let new_len = self.history.len().saturating_sub(num_tokens);
            self.history.truncate(new_len);
            Ok(())
        }
    }

    #[test]
    fn test_should_prune_illegal_draft_branches_and_restore_grammar_state_on_rollback() {
        // Tree:
        //   0 (root=99)
        //   ├── 1 (tok=1, legal) -> 3 (tok=7, ILLEGAL! pruned)
        //   │                    -> 4 (tok=3, legal)
        //   ├── 2 (tok=8, ILLEGAL! pruned along with its child 5)
        //   │   └── 5 (tok=4)
        //   └── 6 (tok=2, legal) -> 7 (tok=5, legal)
        let raw = DraftTreeW8 {
            tokens: vec![99, 1, 8, 7, 3, 4, 2, 5],
            parent: vec![-1, 0, 0, 1, 1, 2, 0, 6],
            depth: vec![0, 1, 1, 2, 2, 2, 1, 2],
            anc_mask: vec![1, 3, 5, 11, 19, 37, 65, 193],
            path_logprobs: vec![0.0; 8],
        };
        let mut drv = ToyTreeGrammar {
            history: Vec::new(),
        };
        let root_m = drv.next_mask().expect("root mask");
        let PrunedTreeMasks {
            tree: pruned,
            masks,
            mask_words: mw,
            row_bits,
        } = collect_tree_grammar_masks(&raw, &mut drv, root_m).expect("dfs masks");

        // Grammar state MUST be rolled back cleanly to empty root!
        assert!(drv.history.is_empty(), "grammar leaked speculative state");
        // Kept nodes: 0(99), 1(1), 4(3), 6(2), 7(5) -> compacted width 5!
        assert_eq!(pruned.tokens, vec![99, 1, 3, 2, 5]);
        assert_eq!(pruned.parent, vec![-1, 0, 1, 0, 3]);
        assert_eq!(mw, 1);
        // Nodes 0, 1, 3 have active bitmasks; leaves 2 and 4 reached Stop -> no extra bitmask.
        assert_eq!(row_bits, (1 << 0) | (1 << 1) | (1 << 3));
        assert_eq!(masks[0].as_deref(), Some(&[(1 << 1) | (1 << 2)][..]));
        assert_eq!(masks[1].as_deref(), Some(&[1 << 3][..]));
        assert_eq!(masks[3].as_deref(), Some(&[(1 << 4) | (1 << 5)][..]));
    }
}
