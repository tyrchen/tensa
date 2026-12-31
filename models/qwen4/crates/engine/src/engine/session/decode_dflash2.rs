use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tensa_qwen4_backend::{
    Backend, BatchedSampleSlotDesc, CommandList, DeviceBuffer, Placement, TreeDeltaPenaltyParams,
};

use super::{
    DFlash2DecodeState, StreamPhase, StreamSession, StreamStepOutcome,
    grammar::{PrunedTreeMasks, collect_tree_grammar_masks},
};
use crate::{
    core::FinishReason,
    engine::{
        cache::ModelCache,
        dflash2::{DFLASH2_MAX_BLOCK, DFLASH2_SPARSE_M, DraftProposal, DraftTreeW8},
        error::{EngineError, Result},
        model::{DFlashLeviathanViews, DFlashTreeSampleViews, PendingDFlashCommit, Qwen4Model},
        mtp::{GrammarDriver, MaskAction, SamplingConfig},
    },
};

impl<B: Backend> StreamSession<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_decode_dflash2<G, F>(
        &mut self,
        mut st: Box<DFlash2DecodeState<B>>,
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
                st.verify_scratch = model.new_scratch_for_ctx(max_block as u32, cache.max_ctx)?;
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
                                let take = ff.len().min(rem.saturating_sub(1)).min(df.max_drafts());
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
            let allow_tree = (self.sampling.is_greedy() && model.can_use_spec_tree(cache, max_d))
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
                    DraftProposal::Chain(c) => DraftTreeW8::from_chain(st.last_committed_tok, &c),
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
                            let mut flat = vec![0u32; pruned.width() * (mask_words as usize)];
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
                    let samp_opt = (!self.sampling.is_greedy() || need_tree_f32_path).then(|| {
                        tree.to_sample_w8(model.active_vocab(), model.vocab_map.is_some(), 0x42)
                    });
                    (tree.n_nodes(), w, meta_opt, samp_opt)
                }
            };
            let verify_ids = &verify_ids_arr[..verify_len];
            st.ids_buf.write_slice(verify_ids)?;
            if (use_leviathan && k > 0 && spec_tree_opt.is_none()) || tree_sample_params.is_some() {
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
                        dp.verify_toks[u] = model.orig_to_compact_id(orig).unwrap_or(u32::MAX);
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
            let leviathan =
                (use_leviathan && k > 0 && tree_sample.is_none()).then(|| DFlashLeviathanViews {
                    slot_descs: st.slot_descs_buf.view(),
                    draft_ids: st.df_sess.s_draft_ids.view(),
                    draft_dist: st.df_sess.s_draft_dist.view(),
                    out_accepted: st.accepted_buf.view(),
                    sparse_m: DFLASH2_SPARSE_M as u32,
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
                            Qwen4Model::swap_commit_verify_state(cache, &mut st.verify_trace);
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
                                Qwen4Model::swap_commit_verify_state(cache, &mut st.verify_trace);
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
                            let (commit_meta, needs_kv_compact) = tree.commit_meta(&accepted_rows);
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
}
