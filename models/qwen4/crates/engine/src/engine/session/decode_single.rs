use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tensa_qwen4_backend::{Backend, BackendError, CommandList, DeviceBuffer, Placement};

use super::{MtpDecodeState, SingleDecodeState, StreamPhase, StreamSession, StreamStepOutcome};
use crate::{
    core::FinishReason,
    engine::{
        cache::{LayerCache, ModelCache},
        error::{EngineError, Result},
        model::Qwen4Model,
        mtp::{
            AdaptiveDraftVocab, DinkelbachDepthModel, GrammarDriver, MaskAction,
            PromptLookupDrafter,
        },
    },
};

impl<B: Backend> StreamSession<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_decode_single<G, F>(
        &mut self,
        mut st: Box<SingleDecodeState<B>>,
        model: &Qwen4Model<B>,
        cache: &mut ModelCache<B>,
        cancel: &AtomicBool,
        budget: usize,
        mut grammar: Option<&mut G>,
        mut on_token: F,
    ) -> Result<StreamStepOutcome>
    where
        G: GrammarDriver,
        F: FnMut(u32) -> bool,
    {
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
                cache.ensure_capacity(&model.ctx, &model.pipes, tc, cache.processed_tokens + 64)?;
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
                    .ok_or_else(|| EngineError::InvalidInput("missing tok_out_buf".to_owned()))?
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_decode_mtp_pending<G, F, C>(
        &mut self,
        last_tok: u32,
        decode_start: Instant,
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
            model
                .pipes
                .copy_bf16_slice(&mut b0, lh.view(), saved_verify_h.view(), 0, 0, hc_d)?;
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
}
