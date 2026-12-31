//! Continuous-batching multi-sequence decode loop (`2 <= B <= 64`) with adaptive Batched MTP
//! (`K=1..=3`), Batched DFlash-2, fixed-bucket ramp-down pad caches, and 1-step-ahead
//! GPU-resident async overlap (`clade:RFC-129`, `clade:RFC-131`, `clade:RFC-132`).
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

use tensa_qwen4::engine::{
    BatchedDecodeWorkspace, BatchedSlotPrep, GrammarDriver, StreamStepOutcome, slot_sampling_views,
};

use super::{
    ActorError, BATCH_DECODE_QUANTUM, EngineBackend, EngineCache, TokenEvent,
    batch_loop::ActorLoopState,
    session::{ActiveSession, finalize_generation, handle_session_outcome},
    update_gpu_metrics,
};

impl ActorLoopState {
    #[allow(clippy::too_many_lines)]
    pub(super) fn run_batched_decode_round(&mut self, decode_count: usize) {
        let mut decode_sessions: Vec<ActiveSession> = Vec::with_capacity(decode_count);
        let mut remaining_prefill: Vec<ActiveSession> =
            Vec::with_capacity(self.active_sessions.len().saturating_sub(decode_count));
        for s in self.active_sessions.drain(..) {
            if s.session.is_decode_ready() {
                decode_sessions.push(s);
            } else {
                remaining_prefill.push(s);
            }
        }
        self.active_sessions = remaining_prefill;

        let mut ready_sessions: Vec<ActiveSession> = Vec::with_capacity(decode_sessions.len());
        let mut preps: Vec<BatchedSlotPrep<EngineBackend>> =
            Vec::with_capacity(decode_sessions.len());
        let mut input_tokens: Vec<i32> = Vec::with_capacity(decode_sessions.len());

        for mut active in decode_sessions {
            let cancel = Arc::clone(&active.req.cancel);
            let g_opt = active.grammar.as_mut().map(|g| g as &mut dyn GrammarDriver);
            match active.session.prepare_batched_slot(
                &self.model,
                &mut active.cache,
                &cancel,
                g_opt,
            ) {
                Ok(prep @ BatchedSlotPrep::Ready { input_token, .. }) => {
                    input_tokens.push(input_token);
                    preps.push(prep);
                    ready_sessions.push(active);
                }
                Ok(BatchedSlotPrep::Finished(stats)) => {
                    finalize_generation(
                        &self.model,
                        &self.message_end_tokens,
                        &self.metrics,
                        &mut self.peak_gpu_bytes,
                        &mut self.state_pool,
                        &mut self.prefix_cache,
                        active.req,
                        active.cache,
                        active.pregen_checkpoint_len,
                        stats,
                    );
                }
                Err(e) => {
                    self.metrics.record_failure();
                    let _ = active
                        .req
                        .tx
                        .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                }
            }
        }

        if ready_sessions.len() == 1 {
            if let Some(s) = ready_sessions.pop() {
                self.active_sessions.push(s);
            }
            return;
        }
        if ready_sessions.len() < 2 {
            return;
        }

        let ws_res: std::result::Result<&mut BatchedDecodeWorkspace<EngineBackend>, _> =
            match self.batched_ws.as_mut() {
                Some(ws) => Ok(ws),
                None => {
                    let max_ctx = ready_sessions
                        .iter()
                        .map(|s| s.cache.max_ctx)
                        .max()
                        .unwrap_or(4096);
                    let init_b = u32::try_from(self.max_active_sessions.max(ready_sessions.len()))
                        .unwrap_or(16);
                    match self.model.new_batched_decode_workspace(init_b, max_ctx) {
                        Ok(ws) => Ok(self.batched_ws.insert(ws)),
                        Err(e) => Err(e),
                    }
                }
            };

        let ws = match ws_res {
            Ok(ws) => ws,
            Err(e) => {
                let msg = e.to_string();
                for active in ready_sessions {
                    self.metrics.record_failure();
                    let _ = active
                        .req
                        .tx
                        .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                }
                return;
            }
        };

        ws.set_async_prime(true);
        let mut cur_sessions = ready_sessions;
        let mut cur_preps = preps;
        let mut cur_inputs = input_tokens;
        let mut scratch_max_accept: Vec<usize> = Vec::with_capacity(cur_sessions.len());
        let mut scratch_sampled_toks: Vec<u32> = Vec::with_capacity(cur_sessions.len());
        let mut quantum_step = 0_usize;

        if cur_sessions.len() >= 4 && cur_sessions.len() >= self.pad_bucket {
            self.pad_bucket = cur_sessions.len();
            for c in self.pad_caches.drain(..) {
                self.prefix_cache.recycle_cache(c);
            }
        }

        loop {
            let real_b = cur_sessions.len();
            let mut keep_pads = Vec::with_capacity(self.pad_caches.len());
            for c in self.pad_caches.drain(..) {
                if c.processed_tokens.saturating_add(32) < c.max_ctx {
                    keep_pads.push(c);
                } else {
                    self.prefix_cache.recycle_cache(c);
                }
            }
            self.pad_caches = keep_pads;

            let target_bucket = if self.pad_bucket >= 4 {
                let step_down = if real_b <= 1 {
                    0
                } else if real_b <= 4 {
                    4
                } else if real_b <= 8 {
                    8
                } else if real_b <= 16 {
                    16
                } else if real_b <= 24 {
                    24
                } else {
                    self.pad_bucket
                };
                step_down.min(self.pad_bucket)
            } else {
                0
            };
            if target_bucket < self.pad_bucket {
                self.pad_bucket = target_bucket;
                let want = self.pad_bucket.saturating_sub(real_b);
                while self.pad_caches.len() > want {
                    if let Some(extra) = self.pad_caches.pop() {
                        self.prefix_cache.recycle_cache(extra);
                    }
                }
            }
            let pad_count = if self.pad_bucket >= 4 && real_b < self.pad_bucket {
                (self.pad_bucket - real_b).min(self.pad_caches.len())
            } else {
                0
            };

            let all_mtp_eligible = self.cfg.mtp_enabled
                && cur_preps.iter().all(|p| match p {
                    BatchedSlotPrep::Ready {
                        penalty_bufs,
                        grammar_mask,
                        ..
                    } => penalty_bufs.is_none() && grammar_mask.is_none(),
                    BatchedSlotPrep::Finished(_) => false,
                });
            let all_dflash2_eligible = all_mtp_eligible
                && pad_count == 0
                && (2..=8).contains(&real_b)
                && self.model.has_dflash2()
                && cur_sessions.iter().all(|s| s.session.has_batched_dflash2());
            let can_batched_df_hw = if all_dflash2_eligible {
                let mut cache_refs: Vec<&mut EngineCache> = Vec::with_capacity(real_b);
                for s in &mut cur_sessions {
                    cache_refs.push(&mut s.cache);
                }
                self.model.can_batched_dflash2(&cache_refs)
            } else {
                false
            };
            let df_chosen_k = if can_batched_df_hw {
                self.adaptive_dflash2.choose_k(real_b, 2)
            } else {
                0
            };
            let can_batched_df = df_chosen_k >= 2;

            let (can_k1, can_k2, can_k3) = if !can_batched_df && all_mtp_eligible {
                let mut cache_refs: Vec<&mut EngineCache> = Vec::with_capacity(real_b + pad_count);
                for s in &mut cur_sessions {
                    cache_refs.push(&mut s.cache);
                }
                for c in self.pad_caches.iter_mut().take(pad_count) {
                    cache_refs.push(c);
                }
                let k1 = self.model.can_batched_mtp(&cache_refs);
                let k2 = k1 && self.model.can_batched_mtp_k2(&cache_refs);
                let k3 = k2 && self.model.can_batched_mtp_k3(&cache_refs);
                if !k1 {
                    tracing::debug!(
                        batch = cache_refs.len(),
                        "falling back to non-MTP batched decode because a slot lacks aligned MTP \
                         cache"
                    );
                }
                (k1, k2, k3)
            } else {
                (false, false, false)
            };
            let max_k = if can_batched_df {
                2
            } else if can_k3 {
                3
            } else if can_k2 {
                2
            } else if can_k1 {
                1
            } else {
                0
            };
            let chosen_k = if can_batched_df {
                2
            } else if max_k >= 1 {
                self.adaptive_mtp.choose_k_max(real_b + pad_count, max_k)
            } else {
                0
            };

            let mut next_sessions: Vec<ActiveSession> = Vec::with_capacity(real_b);
            let mut any_finished = false;

            if chosen_k >= 1 {
                let all_unbounded = cur_sessions
                    .iter()
                    .all(|s| s.session.remaining_tokens() > chosen_k);
                scratch_max_accept.clear();
                scratch_max_accept
                    .extend(cur_sessions.iter().map(|s| s.session.remaining_tokens()));
                scratch_max_accept.extend(std::iter::repeat_n(4, pad_count));
                let mtp_t0 = Instant::now();
                let mtp_res = if can_batched_df {
                    let slot_views = slot_sampling_views(&cur_preps);
                    let mut cache_refs: Vec<&mut EngineCache> = Vec::with_capacity(real_b);
                    let mut df_refs: Vec<&mut tensa_qwen4::engine::DFlash2Session<EngineBackend>> =
                        Vec::with_capacity(real_b);
                    for s in &mut cur_sessions {
                        cache_refs.push(&mut s.cache);
                        if let Some(df_s) = s.session.batched_dflash2_session_mut() {
                            df_refs.push(df_s);
                        }
                    }
                    self.model.step_batched_dflash2_k2_decode(
                        &cur_inputs,
                        &self.eos_ids,
                        &scratch_max_accept,
                        Some(&slot_views),
                        &mut cache_refs,
                        &mut df_refs,
                        ws,
                    )
                } else {
                    let mut cache_refs: Vec<&mut EngineCache> =
                        Vec::with_capacity(real_b + pad_count);
                    for s in &mut cur_sessions {
                        cache_refs.push(&mut s.cache);
                    }
                    for c in self.pad_caches.iter_mut().take(pad_count) {
                        cache_refs.push(c);
                    }
                    let mut slot_views = slot_sampling_views(&cur_preps);
                    let mut step_inputs: Vec<i32> = if pad_count > 0 {
                        let mut v = Vec::with_capacity(real_b + pad_count);
                        v.extend_from_slice(&cur_inputs);
                        for _ in 0..pad_count {
                            v.push(cur_inputs.first().copied().unwrap_or(0));
                            slot_views.push(tensa_qwen4::engine::BatchedSlotSampling {
                                sampling: tensa_qwen4::engine::SamplingConfig::default(),
                                step_seed: 1,
                                penalty_bufs: None,
                                grammar_mask: None,
                            });
                        }
                        v
                    } else {
                        Vec::new()
                    };
                    let inputs_slice: &[i32] = if pad_count > 0 {
                        &step_inputs
                    } else {
                        &cur_inputs
                    };
                    let res = if chosen_k == 3 && can_k3 {
                        self.model.step_batched_mtp_k3_decode_sampled(
                            inputs_slice,
                            &self.eos_ids,
                            &scratch_max_accept,
                            Some(&slot_views),
                            &mut cache_refs,
                            ws,
                        )
                    } else if chosen_k == 2 && can_k2 {
                        self.model.step_batched_mtp_k2_decode_sampled(
                            inputs_slice,
                            &self.eos_ids,
                            &scratch_max_accept,
                            Some(&slot_views),
                            &mut cache_refs,
                            ws,
                        )
                    } else {
                        self.model.step_batched_mtp_decode_sampled(
                            inputs_slice,
                            &self.eos_ids,
                            &scratch_max_accept,
                            Some(&slot_views),
                            &mut cache_refs,
                            ws,
                        )
                    };
                    step_inputs.clear();
                    res
                };
                match mtp_res {
                    Ok(outcomes) => {
                        let mut step_acc = 0_usize;
                        let mut step_drafted = 0_usize;
                        let mut pending_finished = Vec::new();
                        for (mut active, outcome) in cur_sessions
                            .into_iter()
                            .zip(outcomes.into_iter().take(real_b))
                        {
                            step_acc += usize::from(outcome.accepted_drafts);
                            step_drafted += usize::from(outcome.drafted);
                            let tx = active.req.tx.clone();
                            let cancel = Arc::clone(&active.req.cancel);
                            let commit_res =
                                active
                                    .session
                                    .commit_batched_mtp_outcome(outcome, &cancel, |t| {
                                        tx.send(TokenEvent::Token(t)).is_ok()
                                    });
                            match commit_res {
                                Ok(StreamStepOutcome::Continue) => {
                                    next_sessions.push(active);
                                }
                                other => {
                                    any_finished = true;
                                    pending_finished.push((active, other));
                                }
                            }
                        }
                        if !pending_finished.is_empty() {
                            let _ = ws.drain_pending();
                            for (active, outcome) in pending_finished {
                                let keep_as_pad = self.pad_bucket >= 4
                                    && next_sessions.len() >= 2
                                    && next_sessions
                                        .iter()
                                        .any(|s| s.session.remaining_tokens() >= 2)
                                    && !active.req.save_state
                                    && active.cache.processed_tokens.saturating_add(64)
                                        < active.cache.max_ctx
                                    && self.pad_caches.len()
                                        < self.pad_bucket.saturating_sub(next_sessions.len());
                                if keep_as_pad
                                    && active.req.prompt_ids.len() < 128
                                    && let Ok(StreamStepOutcome::Finished(stats)) = outcome
                                {
                                    self.metrics.record_generation(&stats);
                                    update_gpu_metrics(
                                        &self.model,
                                        &self.metrics,
                                        &mut self.peak_gpu_bytes,
                                    );
                                    let _ = active.req.tx.send(TokenEvent::Done {
                                        stats,
                                        saved_state_id: None,
                                    });
                                    self.pad_caches.push(active.cache);
                                    continue;
                                }
                                if keep_as_pad
                                    && let Ok(cloned_pad) = self.model.clone_cache(&active.cache)
                                {
                                    self.pad_caches.push(cloned_pad);
                                }
                                handle_session_outcome(
                                    &self.model,
                                    &self.message_end_tokens,
                                    &self.metrics,
                                    &mut self.peak_gpu_bytes,
                                    &mut self.state_pool,
                                    &mut self.prefix_cache,
                                    &mut self.active_sessions,
                                    active,
                                    outcome,
                                );
                            }
                        }
                        let cycle_ms = mtp_t0.elapsed().as_secs_f32() * 1e3;
                        if !any_finished && pad_count == 0 && all_unbounded && cycle_ms < 60.0 {
                            if can_batched_df {
                                self.adaptive_dflash2.observe(
                                    step_acc,
                                    step_drafted,
                                    real_b,
                                    cycle_ms,
                                );
                            } else {
                                self.adaptive_mtp.observe_with_cycle_ms(
                                    step_acc,
                                    step_drafted,
                                    real_b,
                                    chosen_k,
                                    cycle_ms,
                                );
                            }
                        }
                    }
                    Err(e) => {
                        let _ = ws.drain_pending();
                        let msg = e.to_string();
                        for active in cur_sessions {
                            self.metrics.record_failure();
                            let _ = active
                                .req
                                .tx
                                .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                        }
                        break;
                    }
                }
            } else {
                let _ = ws.drain_pending();
                for s in &mut cur_sessions {
                    s.cache.mtp_layer = None;
                    s.cache.last_h = None;
                }
                let can_overlap_slots = cur_sessions.len() >= 2
                    && cur_preps.iter().all(|p| match p {
                        BatchedSlotPrep::Ready {
                            penalty_bufs,
                            grammar_mask,
                            ..
                        } => penalty_bufs.is_none() && grammar_mask.is_none(),
                        BatchedSlotPrep::Finished(_) => false,
                    })
                    && cur_sessions.iter().all(|s| !s.req.save_state);

                let first_pending = {
                    let mut cache_refs: Vec<&mut EngineCache> =
                        cur_sessions.iter_mut().map(|s| &mut s.cache).collect();
                    let slot_views = slot_sampling_views(&cur_preps);
                    self.model.submit_batched_decode_async(
                        tensa_qwen4::engine::BatchedTokenInput::Host(&cur_inputs),
                        &mut cache_refs,
                        &slot_views,
                        ws,
                    )
                };

                match first_pending {
                    Ok(mut pending_cur) => {
                        let mut pipe_sessions = cur_sessions;
                        loop {
                            let can_launch_ahead = can_overlap_slots
                                && quantum_step + 1 < BATCH_DECODE_QUANTUM
                                && self.active_sessions.is_empty()
                                && self.pending_gens.is_empty()
                                && self.rx.is_empty()
                                && !self.shutdown.load(Ordering::Acquire)
                                && pipe_sessions.iter().all(|s| {
                                    s.session.remaining_tokens() >= 2
                                        && s.cache.processed_tokens.saturating_add(4)
                                            <= s.cache.max_ctx
                                        && s.cache.max_ctx <= ws.max_ctx
                                        && !s.req.cancel.load(Ordering::Relaxed)
                                });

                            let next_pending_opt = if can_launch_ahead {
                                let next_slots: Vec<
                                    tensa_qwen4::engine::BatchedSlotSampling<
                                        'static,
                                        EngineBackend,
                                    >,
                                > = pipe_sessions
                                    .iter_mut()
                                    .map(|s| s.session.next_overlap_slot_sampling())
                                    .collect();
                                let mut cache_refs: Vec<&mut EngineCache> =
                                    pipe_sessions.iter_mut().map(|s| &mut s.cache).collect();
                                match self.model.submit_batched_decode_async(
                                    tensa_qwen4::engine::BatchedTokenInput::DeviceRing(
                                        pending_cur.ring_idx(),
                                    ),
                                    &mut cache_refs,
                                    &next_slots,
                                    ws,
                                ) {
                                    Ok(p_next) => Some(p_next),
                                    Err(err) => {
                                        tracing::debug!(
                                            %err,
                                            "skipping 1-step overlap submission"
                                        );
                                        None
                                    }
                                }
                            } else {
                                None
                            };

                            if let Err(e) = pending_cur.wait_and_read(ws, &mut scratch_sampled_toks)
                            {
                                if let Some(p_next) = next_pending_opt {
                                    let _ = p_next.wait_and_read(ws, &mut scratch_sampled_toks);
                                }
                                let msg = e.to_string();
                                for active in pipe_sessions {
                                    self.metrics.record_failure();
                                    let _ = active
                                        .req
                                        .tx
                                        .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                                }
                                any_finished = true;
                                break;
                            }

                            let mut survived: Vec<(usize, ActiveSession)> =
                                Vec::with_capacity(pipe_sessions.len());
                            let mut retired_now = Vec::new();
                            for (slot_idx, (mut active, &tok)) in pipe_sessions
                                .into_iter()
                                .zip(scratch_sampled_toks.iter())
                                .enumerate()
                            {
                                let tx = active.req.tx.clone();
                                let cancel = Arc::clone(&active.req.cancel);
                                let g_opt =
                                    active.grammar.as_mut().map(|g| g as &mut dyn GrammarDriver);
                                let commit_res =
                                    active
                                        .session
                                        .commit_batched_token(tok, &cancel, g_opt, |t| {
                                            tx.send(TokenEvent::Token(t)).is_ok()
                                        });
                                match commit_res {
                                    Ok(StreamStepOutcome::Continue) => {
                                        survived.push((slot_idx, active));
                                    }
                                    other => {
                                        any_finished = true;
                                        retired_now.push((active, other));
                                    }
                                }
                            }

                            match next_pending_opt {
                                Some(p_next) if !any_finished => {
                                    quantum_step += 1;
                                    pipe_sessions = survived.into_iter().map(|(_, s)| s).collect();
                                    pending_cur = p_next;
                                }
                                Some(p_next) => {
                                    let next_ok =
                                        p_next.wait_and_read(ws, &mut scratch_sampled_toks);
                                    for (active, outcome) in retired_now {
                                        handle_session_outcome(
                                            &self.model,
                                            &self.message_end_tokens,
                                            &self.metrics,
                                            &mut self.peak_gpu_bytes,
                                            &mut self.state_pool,
                                            &mut self.prefix_cache,
                                            &mut self.active_sessions,
                                            active,
                                            outcome,
                                        );
                                    }
                                    match next_ok {
                                        Ok(()) => {
                                            quantum_step += 1;
                                            for (slot_idx, mut active) in survived {
                                                let tok = scratch_sampled_toks[slot_idx];
                                                let tx = active.req.tx.clone();
                                                let cancel = Arc::clone(&active.req.cancel);
                                                let g_opt = active
                                                    .grammar
                                                    .as_mut()
                                                    .map(|g| g as &mut dyn GrammarDriver);
                                                let commit_res =
                                                    active.session.commit_batched_token(
                                                        tok,
                                                        &cancel,
                                                        g_opt,
                                                        |t| tx.send(TokenEvent::Token(t)).is_ok(),
                                                    );
                                                match commit_res {
                                                    Ok(StreamStepOutcome::Continue) => {
                                                        next_sessions.push(active);
                                                    }
                                                    other => {
                                                        handle_session_outcome(
                                                            &self.model,
                                                            &self.message_end_tokens,
                                                            &self.metrics,
                                                            &mut self.peak_gpu_bytes,
                                                            &mut self.state_pool,
                                                            &mut self.prefix_cache,
                                                            &mut self.active_sessions,
                                                            active,
                                                            other,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            let msg = e.to_string();
                                            for (_, active) in survived {
                                                self.metrics.record_failure();
                                                let _ = active.req.tx.send(TokenEvent::Error(
                                                    ActorError::internal(msg.clone()),
                                                ));
                                            }
                                        }
                                    }
                                    break;
                                }
                                None => {
                                    for (active, outcome) in retired_now {
                                        handle_session_outcome(
                                            &self.model,
                                            &self.message_end_tokens,
                                            &self.metrics,
                                            &mut self.peak_gpu_bytes,
                                            &mut self.state_pool,
                                            &mut self.prefix_cache,
                                            &mut self.active_sessions,
                                            active,
                                            outcome,
                                        );
                                    }
                                    next_sessions.extend(survived.into_iter().map(|(_, s)| s));
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for active in cur_sessions {
                            self.metrics.record_failure();
                            let _ = active
                                .req
                                .tx
                                .send(TokenEvent::Error(ActorError::internal(msg.clone())));
                        }
                        break;
                    }
                }
            }

            quantum_step += 1;
            let can_continue_tight = quantum_step < BATCH_DECODE_QUANTUM
                && !any_finished
                && next_sessions.len() >= 2
                && self.active_sessions.is_empty()
                && self.pending_gens.is_empty()
                && self.rx.is_empty()
                && !self.shutdown.load(Ordering::Acquire);
            if !can_continue_tight {
                let _ = ws.drain_pending();
                self.active_sessions.extend(next_sessions);
                break;
            }

            cur_sessions = Vec::with_capacity(next_sessions.len());
            cur_preps = Vec::with_capacity(next_sessions.len());
            cur_inputs.clear();
            for mut active in next_sessions {
                let cancel = Arc::clone(&active.req.cancel);
                let g_opt = active.grammar.as_mut().map(|g| g as &mut dyn GrammarDriver);
                match active.session.prepare_batched_slot(
                    &self.model,
                    &mut active.cache,
                    &cancel,
                    g_opt,
                ) {
                    Ok(prep @ BatchedSlotPrep::Ready { input_token, .. }) => {
                        cur_inputs.push(input_token);
                        cur_preps.push(prep);
                        cur_sessions.push(active);
                    }
                    Ok(BatchedSlotPrep::Finished(stats)) => {
                        let _ = ws.drain_pending();
                        finalize_generation(
                            &self.model,
                            &self.message_end_tokens,
                            &self.metrics,
                            &mut self.peak_gpu_bytes,
                            &mut self.state_pool,
                            &mut self.prefix_cache,
                            active.req,
                            active.cache,
                            active.pregen_checkpoint_len,
                            stats,
                        );
                    }
                    Err(e) => {
                        self.metrics.record_failure();
                        let _ = active
                            .req
                            .tx
                            .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                    }
                }
            }
            if cur_sessions.len() < 2 {
                let _ = ws.drain_pending();
                self.active_sessions.extend(cur_sessions);
                break;
            }
        }
    }
}
