//! Chunked & batched short-prompt prefill scheduling and prefix snapshot capture for
//! [`NemotronBatchActor`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_nemotron::{FinishReason, MAX_BATCH_DECODE, NemotronCache, NemotronError};

use super::{MIN_PREFIX_BOUNDARY_TOKENS, NemotronBatchActor};
use crate::nemotron::actor_slot::SlotPhase;

impl NemotronBatchActor {
    pub(super) fn max_prefill_chunk(&self) -> usize {
        self.model
            .as_ref()
            .map_or(512, |m| m.engine().max_chunk().max(1))
    }

    pub(super) fn step_batched_short_prefill(&mut self) -> usize {
        let chunk_sz = self.max_prefill_chunk();
        let mut eligible: Vec<(usize, usize, bool, usize)> = Vec::with_capacity(self.active.len());
        let mut total_tokens = 0usize;

        for (idx, slot) in self.active.iter().enumerate() {
            if slot.is_cancelled() || slot.req.options.max_tokens == 0 {
                continue;
            }
            let SlotPhase::Prefilling {
                offset,
                turn_boundaries,
                next_boundary_idx,
            } = &slot.phase
            else {
                continue;
            };
            if turn_boundaries.get(*next_boundary_idx).is_some() {
                continue;
            }
            let start = slot.cached_prompt_tokens + *offset;
            let rem = slot.req.prompt_tokens.len().saturating_sub(start);
            if rem == 0 || rem > chunk_sz || total_tokens + rem > chunk_sz {
                continue;
            }
            let pure_greedy = slot.req.options.sampling.is_pure_greedy();
            let slot_k = if pure_greedy {
                1
            } else if let Some(k) = slot.req.options.sampling.gpu_topk_k() {
                k
            } else {
                continue;
            };
            total_tokens += rem;
            eligible.push((idx, start, pure_greedy, slot_k));
            if eligible.len() >= MAX_BATCH_DECODE {
                break;
            }
        }
        if eligible.len() < 2 {
            return 0;
        }

        let Some(model) = self.model.as_mut() else {
            return 0;
        };
        let max_k = eligible.iter().map(|&(_, _, _, k)| k).max().unwrap_or(1);
        let mut wanted = vec![false; self.active.len()];
        for &(slot_idx, _, _, _) in &eligible {
            wanted[slot_idx] = true;
        }

        let mut token_slices: Vec<&[u32]> = Vec::with_capacity(eligible.len());
        let mut caches: Vec<&mut NemotronCache<tensa::DefaultBackend>> =
            Vec::with_capacity(eligible.len());
        let mut start_by_slot = vec![0usize; self.active.len()];
        for &(slot_idx, start, _, _) in &eligible {
            start_by_slot[slot_idx] = start;
        }
        for (i, slot) in self.active.iter_mut().enumerate() {
            if wanted[i] {
                token_slices.push(&slot.req.prompt_tokens[start_by_slot[i]..]);
                caches.push(&mut slot.cache);
            }
        }

        let dev = Arc::clone(&self.backend);
        let (engine, prefix_cache) = model.engine_and_prefix_cache_mut();
        let batch_res = engine.prefill_batch_short_topk(&token_slices, &mut caches, max_k);
        drop(caches);
        drop(token_slices);

        let count = eligible.len();
        match batch_res {
            Ok((ids, vals)) => {
                let mut completed: Vec<(usize, Result<FinishReason, NemotronError>)> = Vec::new();
                for (row, &(slot_idx, _, pure_greedy, slot_k)) in eligible.iter().enumerate() {
                    let row_start = row * max_k;
                    let row_ids = &ids[row_start..row_start + slot_k];
                    let row_vals = &vals[row_start..row_start + slot_k];
                    let slot = &mut self.active[slot_idx];
                    if slot.req.prompt_tokens.len() >= MIN_PREFIX_BOUNDARY_TOKENS {
                        let _ = prefix_cache.capture_gpu(
                            dev.as_ref(),
                            &engine.ops().mamba2,
                            &slot.cache,
                        );
                    }
                    let next_res = if pure_greedy {
                        Ok(row_ids[0])
                    } else {
                        slot.sampler.sample_gpu_topk(row_ids, row_vals)
                    };
                    match next_res {
                        Ok(tok) => {
                            match slot.transition_to_decoding_and_flush(tok, &self.eos_ids) {
                                Ok(Some(reason)) => completed.push((slot_idx, Ok(reason))),
                                Ok(None) => {}
                                Err(err) => completed.push((slot_idx, Err(err))),
                            }
                        }
                        Err(err) => completed.push((slot_idx, Err(err))),
                    }
                }
                for (idx, outcome) in completed.into_iter().rev() {
                    let slot = self.active.remove(idx);
                    let cache = match outcome {
                        Ok(reason) => slot.finish_and_send(reason, &self.metrics),
                        Err(err) => slot.fail_and_send(err, &self.metrics),
                    };
                    self.return_cache(cache);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for &(slot_idx, _, _, _) in eligible.iter().rev() {
                    let slot = self.active.remove(slot_idx);
                    let cache = slot.fail_and_send(
                        NemotronError::Backend(tensa_core::BackendError::Execution(msg.clone())),
                        &self.metrics,
                    );
                    self.return_cache(cache);
                }
            }
        }
        count
    }

    pub(super) fn next_short_prefill_idx(&self) -> Option<usize> {
        let chunk_sz = self.max_prefill_chunk();
        self.active.iter().position(|s| match &s.phase {
            SlotPhase::Prefilling { offset, .. } => {
                let rem = s
                    .req
                    .prompt_tokens
                    .len()
                    .saturating_sub(s.cached_prompt_tokens + *offset);
                rem <= chunk_sz
            }
            SlotPhase::Decoding { .. } => false,
        })
    }

    pub(super) fn step_one_prefill_at(&mut self, forced_idx: Option<usize>) -> bool {
        let Some(idx) = forced_idx.or_else(|| {
            self.active
                .iter()
                .position(|s| matches!(s.phase, SlotPhase::Prefilling { .. }))
        }) else {
            return false;
        };

        if self.active[idx].is_cancelled() {
            let slot = self.active.swap_remove(idx);
            let cache = slot.finish_and_send(FinishReason::Cancelled, &self.metrics);
            self.return_cache(cache);
            return true;
        }

        let (offset, next_b_abs, remaining_boundaries, has_boundaries) =
            match &self.active[idx].phase {
                SlotPhase::Prefilling {
                    offset,
                    turn_boundaries,
                    next_boundary_idx,
                } => (
                    *offset,
                    turn_boundaries.get(*next_boundary_idx).copied(),
                    turn_boundaries.len().saturating_sub(*next_boundary_idx),
                    !turn_boundaries.is_empty(),
                ),
                SlotPhase::Decoding { .. } => return false,
            };

        let cached_len = self.active[idx].cached_prompt_tokens;
        let to_prefill_len = self.active[idx].req.prompt_tokens.len() - cached_len;
        let chunk_sz = self.max_prefill_chunk();
        let Some(model) = self.model.as_mut() else {
            return false;
        };
        let dev = Arc::clone(&self.backend);
        let (engine, prefix_cache) = model.engine_and_prefix_cache_mut();
        let slot = &mut self.active[idx];

        // Single-pass mid-snapshot fast path: when the entire remaining prompt fits in ONE chunk
        // with a single remaining chunk-aligned boundary (e.g. 2304 inside a 2401-token prompt),
        // capture the Mamba-2 + Attention KV prefix snapshot mid-pass inside the single forward
        // pass instead of splitting into 2 separate weight-read passes!
        let mid_snap_rel = if remaining_boundaries == 1
            && offset == 0
            && to_prefill_len <= chunk_sz
            && let Some(b_abs) = next_b_abs
        {
            let b_rel = b_abs.saturating_sub(cached_len);
            let chunk_q = engine.config().chunk_size.clamp(1, 128);
            let keep = engine.config().conv_kernel.saturating_sub(1);
            (b_rel > 0 && b_rel < to_prefill_len && b_rel >= keep && b_rel.is_multiple_of(chunk_q))
                .then_some(b_rel)
        } else {
            None
        };

        let mut end = (offset + chunk_sz).min(to_prefill_len);
        let mut hit_turn_boundary = false;
        if mid_snap_rel.is_none()
            && let Some(b_abs) = next_b_abs
        {
            let b_rel = b_abs - cached_len;
            if offset < b_rel && end >= b_rel {
                end = b_rel;
                hit_turn_boundary = true;
            }
        }
        let is_last = end == to_prefill_len;
        let slice = &slot.req.prompt_tokens[cached_len + offset..cached_len + end];

        let pure_greedy = slot.req.options.sampling.is_pure_greedy();
        let gpu_topk_k = slot.req.options.sampling.gpu_topk_k();
        let use_gpu_sample = is_last && (pure_greedy || gpu_topk_k.is_some());

        enum PrefillStepOut {
            NoLogits,
            Logits(Vec<f32>),
            GpuTopk(Vec<u32>, Vec<f32>),
        }

        let step_res = if use_gpu_sample {
            let slot_k = if pure_greedy {
                1
            } else {
                gpu_topk_k.unwrap_or(1)
            };
            engine
                .forward_last_topk(
                    slice,
                    &mut slot.cache,
                    slot_k,
                    pure_greedy,
                    mid_snap_rel.map(|r| (r, &mut *prefix_cache)),
                )
                .map(|(ids, vals)| PrefillStepOut::GpuTopk(ids, vals))
        } else if let Some(snap_rel) = mid_snap_rel {
            engine
                .forward_last_logits_with_mid_snapshot(
                    slice,
                    &mut slot.cache,
                    snap_rel,
                    prefix_cache,
                )
                .map(PrefillStepOut::Logits)
        } else if is_last {
            engine
                .forward_last_logits_f32(slice, &mut slot.cache)
                .map(PrefillStepOut::Logits)
        } else {
            engine
                .prefill_chunk_no_logits(slice, &mut slot.cache)
                .map(|()| PrefillStepOut::NoLogits)
        };

        match step_res {
            Err(err) => {
                let slot = self.active.swap_remove(idx);
                let cache = slot.fail_and_send(err, &self.metrics);
                self.return_cache(cache);
                return true;
            }
            Ok(out) => {
                if hit_turn_boundary {
                    let _ =
                        prefix_cache.capture_gpu(dev.as_ref(), &engine.ops().mamba2, &slot.cache);
                }
                if !is_last {
                    if let SlotPhase::Prefilling {
                        offset: ref mut slot_off,
                        next_boundary_idx: ref mut b_idx,
                        ..
                    } = slot.phase
                    {
                        *slot_off = end;
                        if hit_turn_boundary {
                            *b_idx += 1;
                        }
                    }
                    return true;
                }
                if slot.req.prompt_tokens.len() >= 16 && !has_boundaries {
                    let _ =
                        prefix_cache.capture_gpu(dev.as_ref(), &engine.ops().mamba2, &slot.cache);
                }
                if slot.req.options.max_tokens == 0 {
                    let slot = self.active.swap_remove(idx);
                    let cache = slot.finish_and_send(FinishReason::Length, &self.metrics);
                    self.return_cache(cache);
                    return true;
                }
                let next_tok = match out {
                    PrefillStepOut::GpuTopk(ids, vals) => {
                        if pure_greedy {
                            Ok(ids[0])
                        } else {
                            slot.sampler.sample_gpu_topk(&ids, &vals)
                        }
                    }
                    PrefillStepOut::Logits(mut logits) => {
                        slot.sampler.sample(&mut logits, &slot.generated_tokens)
                    }
                    PrefillStepOut::NoLogits => Err(NemotronError::InvalidArgument(
                        "missing prefill logits".to_owned(),
                    )),
                };
                match next_tok {
                    Ok(t) => match slot.transition_to_decoding_and_flush(t, &self.eos_ids) {
                        Ok(Some(reason)) => {
                            let slot = self.active.swap_remove(idx);
                            let cache = slot.finish_and_send(reason, &self.metrics);
                            self.return_cache(cache);
                        }
                        Ok(None) => {}
                        Err(err) => {
                            let slot = self.active.swap_remove(idx);
                            let cache = slot.fail_and_send(err, &self.metrics);
                            self.return_cache(cache);
                        }
                    },
                    Err(err) => {
                        let slot = self.active.swap_remove(idx);
                        let cache = slot.fail_and_send(err, &self.metrics);
                        self.return_cache(cache);
                        return true;
                    }
                }
            }
        }
        true
    }
}
