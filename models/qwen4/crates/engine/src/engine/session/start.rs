use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer, Placement};

use super::{
    DFlash2DecodeState, MtpDecodeState, PrefillState, SingleDecodeState, StreamPhase,
    StreamSession, StreamStepOutcome,
};
use crate::{
    core::{FinishReason, SamplingParams},
    engine::{
        cache::{DFlash2TailContext, LayerCache, ModelCache},
        error::{EngineError, Result},
        model::Qwen4Model,
        mtp::{DegenerateLoopDetector, SamplingConfig},
    },
};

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
            prefill_window_budget: model.prefill_accelerator_solo_window_chunks(),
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
            prefill_window_budget: model.prefill_accelerator_solo_window_chunks(),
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

    /// Flushes any deferred DeltaNet/PLE partial rollback from DFlash2 verify and persists the
    /// aligned rolling tail context onto `cache.dflash2_tail` for `PrefixCache` reuse.
    pub(super) fn finalize_dflash2_state(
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
    pub(super) fn finalize_mtp_state(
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
}
