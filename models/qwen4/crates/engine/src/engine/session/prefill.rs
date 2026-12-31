use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tensa_qwen4_backend::{Backend, BatchedSampleSlotDesc, CommandList, DeviceBuffer, Placement};

use super::{
    DFlash2DecodeState, PrefillState, SingleDecodeState, StreamPhase, StreamSession,
    StreamStepOutcome,
};
use crate::{
    core::FinishReason,
    engine::{
        cache::ModelCache,
        dflash2::DFLASH2_MAX_BLOCK,
        error::{EngineError, Result},
        model::Qwen4Model,
        mtp::{GrammarDriver, MaskAction, SamplingConfig},
    },
};

impl<B: Backend> StreamSession<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_prefill<G, F, C>(
        &mut self,
        mut st: Box<PrefillState<B>>,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
        mut grammar: Option<&mut G>,
        mut on_checkpoint: C,
        mut on_token: F,
    ) -> Result<StreamStepOutcome>
    where
        G: GrammarDriver,
        F: FnMut(u32) -> bool,
        C: FnMut(&ModelCache<B>, usize),
    {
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

        // Cooperative external prefill accelerator window (`clade:DES-566`): run at most
        // `self.prefill_window_budget` consecutive full 512-token non-final,
        // non-checkpoint, non-DFlash2-capture chunks and yield back to the scheduler so
        // concurrent decode streams never stall.
        let mut accel_chunks = 0usize;
        let accel_start = st.chunk_bounds[ci].0;
        while ci + accel_chunks + 1 < n_chunks && accel_chunks < self.prefill_window_budget {
            let (b_start, b_end, b_cp) = st.chunk_bounds[ci + accel_chunks];
            let expected_start = accel_start + accel_chunks * 512;
            let needs_df_cap = st.dflash2_sess.is_some() && b_end > st.dflash2_cap_start;
            if b_start != expected_start || b_end - b_start != 512 || b_cp || needs_df_cap {
                break;
            }
            accel_chunks += 1;
        }
        if accel_chunks > 0 {
            let accel_end = accel_start + accel_chunks * 512;
            let consumed = model.try_run_prefill_accelerator_window(
                &st.prompt_i32[accel_start..accel_end],
                accel_chunks,
                512,
                cache,
                &st.prefill_scratch,
                &mut st.ids_buf,
                st.prefill_h_buf.as_ref(),
                st.prev_chunk_last_h.as_ref(),
                &mut st.had_prev_chunk_h,
                cancel,
            )?;
            if consumed > 0 {
                st.next_chunk_idx += consumed / 512;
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
        let need_df_cap = st.dflash2_sess.is_some() && (end > st.dflash2_cap_start || is_cp);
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
                    .ok_or_else(|| EngineError::InvalidInput("missing prob_out_buf".to_owned()))?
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
            let verify_scratch = model.new_scratch_for_ctx(max_block as u32, cache.max_ctx)?;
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
}
