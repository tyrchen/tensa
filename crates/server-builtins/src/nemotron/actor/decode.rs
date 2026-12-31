//! Solo (1-step async overlap + speculative N-gram) and multi-sequence continuous-batching
//! GPU decode execution for [`NemotronBatchActor`].
#![forbid(unsafe_code)]

use tensa_nemotron::{FinishReason, NemotronCache, NemotronError};

use super::NemotronBatchActor;
use crate::nemotron::actor_slot::SlotPhase;

impl NemotronBatchActor {
    /// Executes one decoding step across all active `Decoding` slots.
    /// Returns `true` if any decoding work was performed.
    pub(super) fn step_decode_round(&mut self) -> bool {
        // CPU/GPU overlapped continuous-batching fast path: when >= 2 decoding slots are all
        // guaranteed to need a batched GPU forward pass next (1 pending non-EOS token each,
        // budget & context remaining, GPU top-k/greedy), launch the next GPU pass FIRST via
        // `submit_decode_batch_topk_async`, then overlap all B slots' CPU detokenization,
        // stop-filtering, channel parsing, loop detection, and `try_send` while the GPU runs!
        if self.try_step_pipelined_batched_decode() {
            return true;
        }
        // Solo B=1 1-step async overlap: launch step t+1 GPU decode BEFORE step t host
        // detokenization/stop-filtering/SSE streaming, always draining the in-flight GPU handle
        // cleanly before returning the cache on EOS/stop/cancel/error.
        if self.try_step_pipelined_solo_decode() {
            return true;
        }

        // First consume one pending token per decoding slot and retire any completed/cancelled
        // slots BEFORE launching the next GPU forward pass.
        let mut ready_for_gpu: Vec<(usize, u32)> = Vec::with_capacity(self.active.len());
        let mut finished: Vec<(usize, Result<FinishReason, NemotronError>)> = Vec::new();
        let mut any_consumed = false;

        for (idx, slot) in self.active.iter_mut().enumerate() {
            let (cur_tok, already_emitted) = match &mut slot.phase {
                SlotPhase::Decoding {
                    pending_tokens,
                    first_tok_emitted,
                    ..
                } => (
                    pending_tokens.pop_front(),
                    std::mem::take(first_tok_emitted),
                ),
                SlotPhase::Prefilling { .. } => (None, false),
            };
            let Some(tok) = cur_tok else {
                continue;
            };
            any_consumed = true;
            if already_emitted {
                let empty_after = matches!(
                    &slot.phase,
                    SlotPhase::Decoding { pending_tokens, .. } if pending_tokens.is_empty()
                );
                if empty_after {
                    ready_for_gpu.push((idx, tok));
                }
                continue;
            }
            match slot.consume_token(tok, &self.eos_ids) {
                Ok(Some(reason)) => finished.push((idx, Ok(reason))),
                Err(err) => finished.push((idx, Err(err))),
                Ok(None) => {
                    // Only queue GPU decode if no more already-verified tokens remain in queue.
                    let empty_after = matches!(
                        &slot.phase,
                        SlotPhase::Decoding { pending_tokens, .. } if pending_tokens.is_empty()
                    );
                    if empty_after {
                        ready_for_gpu.push((idx, tok));
                    }
                }
            }
        }

        // Remove finished slots in reverse index order so earlier indices stay valid.
        if !finished.is_empty() {
            let mut is_finished = vec![false; self.active.len()];
            for &(idx, _) in &finished {
                is_finished[idx] = true;
            }
            let mut old_to_new = vec![usize::MAX; self.active.len()];
            let mut kept_cursor = 0usize;
            for (old_i, &done) in is_finished.iter().enumerate() {
                if !done {
                    old_to_new[old_i] = kept_cursor;
                    kept_cursor += 1;
                }
            }
            for (idx, outcome) in finished.into_iter().rev() {
                let slot = self.active.remove(idx);
                let cache = match outcome {
                    Ok(reason) => slot.finish_and_send(reason, &self.metrics),
                    Err(err) => slot.fail_and_send(err, &self.metrics),
                };
                self.return_cache(cache);
            }
            for (slot_idx, _) in &mut ready_for_gpu {
                *slot_idx = old_to_new[*slot_idx];
            }
        }

        if ready_for_gpu.is_empty() {
            return any_consumed;
        }

        // Solo fast path: preserves fused `lm_head_argmax` + zero-replay N-gram speculative decode!
        if ready_for_gpu.len() == 1 {
            let (slot_idx, cur_tok) = ready_for_gpu[0];
            self.step_solo_gpu(slot_idx, cur_tok);
            return true;
        }

        // Multi-sequence Continuous Batching (`2 <= B <= 16`): split into GPU Top-K/greedy batch
        // and rare full-vocab CPU sampling fallback (e.g. `repetition_penalty != 1.0`). Track
        // CPU fallback slots by stable `slot.id` so any removal during batched decode cannot
        // shift indices.
        let mut batched: Vec<(usize, u32, bool, usize)> = Vec::with_capacity(ready_for_gpu.len());
        let mut cpu_fallback: Vec<(u64, u32)> = Vec::new();
        for (slot_idx, cur_tok) in ready_for_gpu {
            let slot_id = self.active[slot_idx].id;
            if let SlotPhase::Decoding {
                pure_greedy,
                gpu_topk_k,
                ..
            } = self.active[slot_idx].phase
            {
                if pure_greedy {
                    batched.push((slot_idx, cur_tok, true, 1));
                } else if let Some(k) = gpu_topk_k {
                    batched.push((slot_idx, cur_tok, false, k));
                } else {
                    cpu_fallback.push((slot_id, cur_tok));
                }
            }
        }

        if batched.len() == 1 {
            let (slot_idx, cur_tok, _, _) = batched[0];
            self.step_solo_gpu(slot_idx, cur_tok);
        } else if batched.len() >= 2 {
            self.step_batched_gpu(&batched);
        }

        for (slot_id, cur_tok) in cpu_fallback {
            let Some(slot_idx) = self.active.iter().position(|s| s.id == slot_id) else {
                continue;
            };
            let Some(model) = self.model.as_mut() else {
                break;
            };
            let slot = &mut self.active[slot_idx];
            match model
                .engine_mut()
                .forward_last_logits_f32(&[cur_tok], &mut slot.cache)
                .and_then(|mut logits| slot.sampler.sample(&mut logits, &slot.generated_tokens))
            {
                Ok(next_tok) => {
                    if let SlotPhase::Decoding { pending_tokens, .. } = &mut slot.phase {
                        pending_tokens.push_back(next_tok);
                    }
                }
                Err(err) => {
                    let slot = self.active.remove(slot_idx);
                    let cache = slot.fail_and_send(err, &self.metrics);
                    self.return_cache(cache);
                }
            }
        }

        true
    }

    fn try_step_pipelined_batched_decode(&mut self) -> bool {
        let mut batched: Vec<(usize, u32, bool, usize)> = Vec::with_capacity(self.active.len());
        for (idx, slot) in self.active.iter().enumerate() {
            let SlotPhase::Decoding {
                pending_tokens,
                first_tok_emitted,
                pure_greedy,
                gpu_topk_k,
                ..
            } = &slot.phase
            else {
                continue;
            };
            if pending_tokens.len() != 1 || slot.is_cancelled() {
                return false;
            }
            let Some(&tok) = pending_tokens.front() else {
                return false;
            };
            if !*first_tok_emitted
                && (self.eos_ids.contains(&tok)
                    || slot.generated_tokens.len() + 1 >= slot.req.options.max_tokens)
                || slot.cache.seq_len() + 1 >= slot.cache.max_context()
            {
                return false;
            }
            if *pure_greedy {
                batched.push((idx, tok, true, 1));
            } else if let Some(k) = *gpu_topk_k {
                batched.push((idx, tok, false, k));
            } else {
                return false;
            }
        }
        if batched.len() < 2 {
            return false;
        }

        let max_k = batched.iter().map(|&(_, _, _, k)| k).max().unwrap_or(1);
        let mut tokens: Vec<u32> = batched.iter().map(|&(_, tok, _, _)| tok).collect();
        let active_count = tokens.len();
        let mut wanted = vec![false; self.active.len()];
        for &(slot_idx, _, _, _) in &batched {
            wanted[slot_idx] = true;
        }

        let submit_res = {
            let Some(model) = self.model.as_mut() else {
                return false;
            };
            #[cfg(feature = "cuda")]
            let pad_cnt = {
                let target = crate::cuda_graph_bucket(active_count).min(self.max_batch);
                if target > active_count && self.cache_pool.len() >= target - active_count {
                    target - active_count
                } else {
                    0
                }
            };
            #[cfg(not(feature = "cuda"))]
            let pad_cnt = 0usize;
            tokens.resize(active_count + pad_cnt, 0u32);
            let mut caches: Vec<&mut NemotronCache<tensa::DefaultBackend>> =
                Vec::with_capacity(active_count + pad_cnt);
            for (i, slot) in self.active.iter_mut().enumerate() {
                if wanted[i] {
                    caches.push(&mut slot.cache);
                }
            }
            if pad_cnt > 0 {
                let pad_start = self.cache_pool.len() - pad_cnt;
                for (cache, dirty) in self.cache_pool[pad_start..].iter_mut().rev() {
                    *dirty = true;
                    caches.push(cache);
                }
            }
            model.engine_mut().submit_decode_batch_topk_padded_async(
                &tokens,
                &caches,
                active_count,
                max_k,
            )
        };

        let pending = match submit_res {
            Ok(p) => p,
            Err(err) => {
                let msg = err.to_string();
                for &(slot_idx, _, _, _) in batched.iter().rev() {
                    let slot = self.active.remove(slot_idx);
                    let cache = slot.fail_and_send(
                        NemotronError::Backend(tensa_core::BackendError::Execution(msg.clone())),
                        &self.metrics,
                    );
                    self.return_cache(cache);
                }
                return true;
            }
        };

        // GPU is now running the 52-layer forward pass concurrently! Execute all B slots' CPU
        // detokenization, stop-sequence filtering, channel parsing, loop breaking, and SSE send.
        let mut post_finished: Vec<(usize, Result<FinishReason, NemotronError>)> = Vec::new();
        let mut finished_flags = vec![false; self.active.len()];
        for &(slot_idx, tok, _, _) in &batched {
            let slot = &mut self.active[slot_idx];
            let already_emitted = if let SlotPhase::Decoding {
                pending_tokens,
                first_tok_emitted,
                ..
            } = &mut slot.phase
            {
                let _ = pending_tokens.pop_front();
                std::mem::take(first_tok_emitted)
            } else {
                false
            };
            if already_emitted {
                continue;
            }
            match slot.consume_token(tok, &self.eos_ids) {
                Ok(Some(reason)) => {
                    finished_flags[slot_idx] = true;
                    post_finished.push((slot_idx, Ok(reason)));
                }
                Err(err) => {
                    finished_flags[slot_idx] = true;
                    post_finished.push((slot_idx, Err(err)));
                }
                Ok(None) => {}
            }
        }

        // Wait for GPU completion, commit all participating caches, and read top-k outputs.
        let finish_res = {
            let Some(model) = self.model.as_mut() else {
                return true;
            };
            let mut caches: Vec<&mut NemotronCache<tensa::DefaultBackend>> =
                Vec::with_capacity(batched.len());
            for (i, slot) in self.active.iter_mut().enumerate() {
                if wanted[i] {
                    caches.push(&mut slot.cache);
                }
            }
            model.engine_mut().finish_decode_batch_topk(
                pending,
                &tokens[..active_count],
                &mut caches,
            )
        };

        match finish_res {
            Ok((ids, vals)) => {
                for (row, &(slot_idx, _, pure_greedy, slot_k)) in batched.iter().enumerate() {
                    if finished_flags[slot_idx] {
                        continue;
                    }
                    let row_start = row * max_k;
                    let row_ids = &ids[row_start..row_start + slot_k];
                    let row_vals = &vals[row_start..row_start + slot_k];
                    let slot = &mut self.active[slot_idx];
                    let next_res = if pure_greedy {
                        Ok(row_ids[0])
                    } else {
                        slot.sampler.sample_gpu_topk(row_ids, row_vals)
                    };
                    match next_res {
                        Ok(next_tok) => {
                            if let SlotPhase::Decoding { pending_tokens, .. } = &mut slot.phase {
                                pending_tokens.push_back(next_tok);
                            }
                        }
                        Err(err) => {
                            finished_flags[slot_idx] = true;
                            post_finished.push((slot_idx, Err(err)));
                        }
                    }
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for &(slot_idx, _, _, _) in &batched {
                    if !finished_flags[slot_idx] {
                        finished_flags[slot_idx] = true;
                        post_finished.push((
                            slot_idx,
                            Err(NemotronError::Backend(tensa_core::BackendError::Execution(
                                msg.clone(),
                            ))),
                        ));
                    }
                }
            }
        }

        if !post_finished.is_empty() {
            post_finished.sort_unstable_by_key(|&(idx, _)| idx);
            for (idx, outcome) in post_finished.into_iter().rev() {
                let slot = self.active.remove(idx);
                let cache = match outcome {
                    Ok(reason) => slot.finish_and_send(reason, &self.metrics),
                    Err(err) => slot.fail_and_send(err, &self.metrics),
                };
                self.return_cache(cache);
            }
        }
        true
    }

    /// 1-step CPU/GPU async overlap for solo (`B == 1`) decoding.
    ///
    /// Submits step `t+1` GPU decode (`submit_decode_greedy_async` or `submit_decode_topk_async`)
    /// BEFORE running step `t` host detokenization, stop-sequence filtering, channel parsing, and
    /// SSE dispatch, and ALWAYS awaits GPU completion before returning the cache to `cache_pool`
    /// even when step `t` ends on stop-sequence, cancel, or error.
    fn try_step_pipelined_solo_decode(&mut self) -> bool {
        let mut solo_idx: Option<usize> = None;
        for (idx, slot) in self.active.iter().enumerate() {
            if matches!(slot.phase, SlotPhase::Decoding { .. }) {
                if solo_idx.is_some() {
                    return false;
                }
                solo_idx = Some(idx);
            }
        }
        let Some(slot_idx) = solo_idx else {
            return false;
        };

        let (tok, pure_greedy, gpu_topk_k) = {
            let slot = &self.active[slot_idx];
            if slot.is_cancelled() {
                return false;
            }
            let SlotPhase::Decoding {
                pending_tokens,
                first_tok_emitted,
                spec_eligible,
                pure_greedy,
                gpu_topk_k,
                ..
            } = &slot.phase
            else {
                return false;
            };
            if pending_tokens.len() != 1 {
                return false;
            }
            // Defer to `step_solo_gpu` when speculative N-gram drafting is eligible so speculative
            // multi-token verification stays active without wasting a solo submission.
            if *spec_eligible {
                return false;
            }
            let Some(&tok) = pending_tokens.front() else {
                return false;
            };
            if !*first_tok_emitted
                && (self.eos_ids.contains(&tok)
                    || slot.generated_tokens.len() + 1 >= slot.req.options.max_tokens)
                || slot.cache.seq_len() + 1 >= slot.cache.max_context()
            {
                return false;
            }
            if !*pure_greedy && gpu_topk_k.is_none() {
                return false;
            }
            (tok, *pure_greedy, *gpu_topk_k)
        };

        let outcome = {
            let Some(model) = self.model.as_mut() else {
                return false;
            };
            let slot = &mut self.active[slot_idx];
            let eos_ids = &self.eos_ids;
            let mut ctx = (model, slot);
            crate::decode_overlap::run_solo_overlap_step(
                &mut ctx,
                |(model, slot)| {
                    if pure_greedy {
                        model
                            .engine_mut()
                            .submit_decode_greedy_async(tok, &slot.cache)
                    } else {
                        let k = gpu_topk_k.unwrap_or(1);
                        model
                            .engine_mut()
                            .submit_decode_topk_async(tok, &slot.cache, k)
                    }
                },
                |(_, slot)| {
                    let already_emitted = if let SlotPhase::Decoding {
                        pending_tokens,
                        first_tok_emitted,
                        ..
                    } = &mut slot.phase
                    {
                        let _ = pending_tokens.pop_front();
                        std::mem::take(first_tok_emitted)
                    } else {
                        false
                    };
                    if already_emitted {
                        crate::decode_overlap::OverlapHostDecision::Continue
                    } else {
                        match slot.consume_token(tok, eos_ids) {
                            Ok(Some(reason)) => {
                                crate::decode_overlap::OverlapHostDecision::Finish(reason)
                            }
                            Err(err) => crate::decode_overlap::OverlapHostDecision::Fail(err),
                            Ok(None) => crate::decode_overlap::OverlapHostDecision::Continue,
                        }
                    }
                },
                |(model, slot), pending| {
                    if pure_greedy {
                        model
                            .engine_mut()
                            .finish_decode_greedy(pending, &mut slot.cache)
                    } else {
                        model
                            .engine_mut()
                            .finish_decode_topk(pending, &mut slot.cache)
                            .and_then(|(ids, vals)| slot.sampler.sample_gpu_topk(&ids, &vals))
                    }
                },
            )
        };

        match outcome {
            crate::decode_overlap::OverlapStepOutcome::NextToken(next_tok) => {
                if let SlotPhase::Decoding { pending_tokens, .. } = &mut self.active[slot_idx].phase
                {
                    pending_tokens.push_back(next_tok);
                }
            }
            crate::decode_overlap::OverlapStepOutcome::Finished(reason) => {
                let slot = self.active.remove(slot_idx);
                let cache = slot.finish_and_send(reason, &self.metrics);
                self.return_cache(cache);
            }
            crate::decode_overlap::OverlapStepOutcome::Failed(err) => {
                let slot = self.active.remove(slot_idx);
                let cache = slot.fail_and_send(err, &self.metrics);
                self.return_cache(cache);
            }
        }
        true
    }

    fn step_solo_gpu(&mut self, slot_idx: usize, cur_tok: u32) {
        let Some(model) = self.model.as_mut() else {
            return;
        };
        let slot = &mut self.active[slot_idx];
        let (spec_eligible, pure_greedy, gpu_topk_k) = match slot.phase {
            SlotPhase::Decoding {
                spec_eligible,
                pure_greedy,
                gpu_topk_k,
                ..
            } => (spec_eligible, pure_greedy, gpu_topk_k),
            SlotPhase::Prefilling { .. } => return,
        };

        let rem_tokens = slot
            .req
            .options
            .max_tokens
            .saturating_sub(slot.generated_tokens.len());
        let rem_ctx = slot
            .cache
            .max_context()
            .saturating_sub(slot.cache.seq_len() + 1);
        let draft_limit = rem_tokens.saturating_sub(1).min(rem_ctx);
        let drafts = if spec_eligible && draft_limit > 0 {
            if let SlotPhase::Decoding {
                ref mut drafter,
                ref full_history,
                ..
            } = slot.phase
            {
                drafter.propose(full_history, draft_limit)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        if !drafts.is_empty() {
            if self.spec_stage.is_none() {
                match model.engine().new_speculative_stage() {
                    Ok(st) => self.spec_stage = Some(st),
                    Err(err) => {
                        let slot = self.active.remove(slot_idx);
                        let cache = slot.fail_and_send(err, &self.metrics);
                        self.return_cache(cache);
                        return;
                    }
                }
            }
            if let Some(stage) = self.spec_stage.as_ref() {
                let top_k_req = gpu_topk_k.unwrap_or(1);
                match model.engine_mut().verify_speculative_step(
                    cur_tok,
                    &drafts,
                    &mut slot.cache,
                    stage,
                    top_k_req,
                    pure_greedy,
                    &mut slot.sampler,
                ) {
                    Ok(outcome) => {
                        if let SlotPhase::Decoding {
                            ref mut drafter,
                            ref mut pending_tokens,
                            ..
                        } = slot.phase
                        {
                            drafter.record_outcome(drafts.len(), outcome.accepted_drafts);
                            self.metrics
                                .record_speculative(drafts.len(), outcome.accepted_drafts);
                            for tok in outcome.emitted_tokens {
                                pending_tokens.push_back(tok);
                            }
                        }
                        return;
                    }
                    Err(err) => {
                        let slot = self.active.remove(slot_idx);
                        let cache = slot.fail_and_send(err, &self.metrics);
                        self.return_cache(cache);
                        return;
                    }
                }
            }
        }

        let step_res = if pure_greedy {
            model
                .engine_mut()
                .decode_greedy_step(cur_tok, &mut slot.cache)
        } else if let Some(k) = gpu_topk_k {
            model
                .engine_mut()
                .decode_topk_step(cur_tok, &mut slot.cache, k)
                .and_then(|(ids, vals)| slot.sampler.sample_gpu_topk(&ids, &vals))
        } else {
            model
                .engine_mut()
                .forward_last_logits_f32(&[cur_tok], &mut slot.cache)
                .and_then(|mut logits| slot.sampler.sample(&mut logits, &slot.generated_tokens))
        };

        match step_res {
            Ok(tok) => {
                if let SlotPhase::Decoding { pending_tokens, .. } = &mut slot.phase {
                    pending_tokens.push_back(tok);
                }
            }
            Err(err) => {
                let slot = self.active.remove(slot_idx);
                let cache = slot.fail_and_send(err, &self.metrics);
                self.return_cache(cache);
            }
        }
    }

    fn step_batched_gpu(&mut self, batched: &[(usize, u32, bool, usize)]) {
        let Some(model) = self.model.as_mut() else {
            return;
        };
        let max_k = batched.iter().map(|&(_, _, _, k)| k).max().unwrap_or(1);
        let mut tokens: Vec<u32> = batched.iter().map(|&(_, tok, _, _)| tok).collect();
        let active_count = tokens.len();

        // Collect disjoint mutable references to each participating slot's cache safely without
        // `unsafe` by indexing via `iter_mut()` in ascending order (since `batched` is already
        // strictly ascending in `slot_idx`), padded up to the nearest pre-captured CUDA Graph
        // bucket using idle caches from `cache_pool`.
        let mut wanted = vec![false; self.active.len()];
        for &(slot_idx, _, _, _) in batched {
            wanted[slot_idx] = true;
        }
        #[cfg(feature = "cuda")]
        let pad_cnt = {
            let target = crate::cuda_graph_bucket(active_count).min(self.max_batch);
            if target > active_count && self.cache_pool.len() >= target - active_count {
                target - active_count
            } else {
                0
            }
        };
        #[cfg(not(feature = "cuda"))]
        let pad_cnt = 0usize;
        tokens.resize(active_count + pad_cnt, 0u32);
        let mut caches: Vec<&mut NemotronCache<tensa::DefaultBackend>> =
            Vec::with_capacity(active_count + pad_cnt);
        for (i, slot) in self.active.iter_mut().enumerate() {
            if wanted[i] {
                caches.push(&mut slot.cache);
            }
        }
        if pad_cnt > 0 {
            let pad_start = self.cache_pool.len() - pad_cnt;
            for (cache, dirty) in self.cache_pool[pad_start..].iter_mut().rev() {
                *dirty = true;
                caches.push(cache);
            }
        }

        let batch_res = model
            .engine_mut()
            .submit_decode_batch_topk_padded_async(&tokens, &caches, active_count, max_k)
            .and_then(|p| {
                model
                    .engine_mut()
                    .finish_decode_batch_topk(p, &tokens[..active_count], &mut caches)
            });
        drop(caches);

        match batch_res {
            Ok((ids, vals)) => {
                let mut failed: Vec<(usize, NemotronError)> = Vec::new();
                for (row, &(slot_idx, _, pure_greedy, slot_k)) in batched.iter().enumerate() {
                    let row_start = row * max_k;
                    let row_ids = &ids[row_start..row_start + slot_k];
                    let row_vals = &vals[row_start..row_start + slot_k];
                    let slot = &mut self.active[slot_idx];
                    let next_res = if pure_greedy {
                        Ok(row_ids[0])
                    } else {
                        slot.sampler.sample_gpu_topk(row_ids, row_vals)
                    };
                    match next_res {
                        Ok(next_tok) => {
                            if let SlotPhase::Decoding { pending_tokens, .. } = &mut slot.phase {
                                pending_tokens.push_back(next_tok);
                            }
                        }
                        Err(err) => failed.push((slot_idx, err)),
                    }
                }
                for (idx, err) in failed.into_iter().rev() {
                    let slot = self.active.remove(idx);
                    let cache = slot.fail_and_send(err, &self.metrics);
                    self.return_cache(cache);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for &(slot_idx, _, _, _) in batched.iter().rev() {
                    let slot = self.active.remove(slot_idx);
                    let cache = slot.fail_and_send(
                        NemotronError::Backend(tensa_core::BackendError::Execution(msg.clone())),
                        &self.metrics,
                    );
                    self.return_cache(cache);
                }
            }
        }
    }
}
