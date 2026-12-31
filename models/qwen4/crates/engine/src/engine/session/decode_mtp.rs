use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tensa_qwen4_backend::{Backend, CommandList, DeviceBuffer};

use super::{MtpDecodeState, StreamPhase, StreamSession, StreamStepOutcome};
use crate::{
    core::FinishReason,
    engine::{
        cache::{LayerCache, ModelCache},
        error::{EngineError, Result},
        model::Qwen4Model,
        mtp::matched_draft_len,
    },
};

impl<B: Backend> StreamSession<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_decode_mtp<F>(
        &mut self,
        mut st: Box<MtpDecodeState<B>>,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
        budget: usize,
        mut on_token: F,
    ) -> Result<StreamStepOutcome>
    where
        F: FnMut(u32) -> bool,
    {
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
                    st.verify_scratch = model.new_scratch_for_ctx(self.m_verify, cache.max_ctx)?;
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
                        .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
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
                    .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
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
}
