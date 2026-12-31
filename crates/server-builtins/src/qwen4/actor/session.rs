//! Per-session lifecycle helpers (`ActiveSession`, initial cache resolution, solo stepping,
//! multimodal cooperative yielding, session start, and generation finalization) for
//! [`super::EngineActor`].
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{Arc, atomic::Ordering},
};

use tensa_qwen4::{
    core::{FinishReason, ServerConfig, StateId},
    engine::{
        MultimodalPrefillOutcome, SamplingConfig, StreamGenerationStats, StreamSession,
        StreamStepOutcome, VisionEmbedCache,
    },
    tokenizer::guidance::OwnedGrammarDriver,
};

use super::{
    ActorError, EngineCache, EngineModel, EngineSession, GenerateCommand, MIN_AUTO_PREFIX_HIT,
    TokenEvent, WAIT_FOR_LEADER_MIN_PREFIX,
    prefix::{PrefixCache, PrefixKind},
    scheduler::common_prefix_len,
    state_pool::StatePool,
    update_gpu_metrics,
};
use crate::qwen4::metrics::ServerMetrics;

pub(super) struct ActiveSession {
    pub(super) req: GenerateCommand,
    pub(super) cache: EngineCache,
    pub(super) grammar: Option<OwnedGrammarDriver>,
    pub(super) session: EngineSession,
    pub(super) header_checkpoint_len: Option<usize>,
    pub(super) pregen_checkpoint_len: Option<usize>,
}

/// Classifies the prompt's `checkpoint_offsets` into `(system_header_len, pregen_len)`.
pub(super) fn classify_checkpoints(
    prompt_len: usize,
    checkpoints: &[usize],
) -> (Option<usize>, Option<usize>) {
    match checkpoints {
        [] => (None, None),
        [only] => {
            if prompt_len.saturating_sub(*only) <= 16 {
                (None, Some(*only))
            } else {
                (Some(*only), None)
            }
        }
        [first, .., last] => (Some(*first), Some(*last)),
    }
}

pub(super) fn step_solo_session(
    model: &EngineModel,
    active: &mut ActiveSession,
    decode_quantum: usize,
    prefix_cache: &mut PrefixCache,
) -> tensa_qwen4::engine::Result<StreamStepOutcome> {
    let prompt_for_cp = active.req.prompt_ids.clone();
    let header_cp = active.header_checkpoint_len;
    let cache_drop = active.req.cache_drop;
    let tx = active.req.tx.clone();
    let cancel = Arc::clone(&active.req.cancel);
    active.session.step(
        model,
        &mut active.cache,
        &cancel,
        decode_quantum,
        active.grammar.as_mut(),
        |cp_cache, cp_len| {
            if !cache_drop
                && cp_len >= MIN_AUTO_PREFIX_HIT
                && usize::try_from(cp_cache.processed_tokens).unwrap_or(0) == cp_len
                && let Some(prefix_slice) = prompt_for_cp.get(..cp_len)
                && let Ok(cloned) = model.clone_cache(cp_cache)
            {
                let kind = if header_cp == Some(cp_len) {
                    PrefixKind::SystemHeader
                } else {
                    PrefixKind::PreGen
                };
                prefix_cache.insert_compressed(model, prefix_slice.to_vec(), cloned, kind, None);
            }
        },
        |tok| tx.send(TokenEvent::Token(tok)).is_ok(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_session_outcome(
    model: &EngineModel,
    message_end_tokens: &[u32],
    metrics: &Arc<ServerMetrics>,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    active_sessions: &mut Vec<ActiveSession>,
    active: ActiveSession,
    outcome: tensa_qwen4::engine::Result<StreamStepOutcome>,
) {
    match outcome {
        Ok(StreamStepOutcome::Continue) => {
            active_sessions.push(active);
        }
        Ok(StreamStepOutcome::Finished(stats)) => {
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                peak_gpu_bytes,
                state_pool,
                prefix_cache,
                active.req,
                active.cache,
                active.pregen_checkpoint_len,
                stats,
            );
        }
        Err(e) => {
            metrics.record_failure();
            let _ = active
                .req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
        }
    }
}

pub(super) fn resolve_initial_cache(
    model: &EngineModel,
    cfg: &ServerConfig,
    metrics: &ServerMetrics,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: &GenerateCommand,
) -> Option<(EngineCache, usize, usize)> {
    let is_multimodal = !req.image_spans.is_empty();
    if let Some(ref base_id) = req.base_state_id {
        match state_pool.fork_one(model, base_id) {
            Ok(Some((forked, base_tokens))) => {
                if is_multimodal && forked.is_paged() {
                    metrics.record_failure();
                    let _ = req.tx.send(TokenEvent::Error(ActorError::bad_request(
                        "cannot append multimodal images onto a paged KV state".to_owned(),
                    )));
                    return None;
                }
                let projected = base_tokens
                    .saturating_add(req.prompt_ids.len())
                    .saturating_add(req.params.max_tokens);
                if projected > cfg.max_context_tokens {
                    metrics.record_failure();
                    let _ = req
                        .tx
                        .send(TokenEvent::Error(ActorError::bad_request(format!(
                            "total context ({projected} tokens) exceeds max_context_tokens ({})",
                            cfg.max_context_tokens
                        ))));
                    return None;
                }
                Some((forked, base_tokens, 0))
            }
            Ok(None) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::not_found(format!(
                    "state `{base_id}` not found"
                ))));
                None
            }
            Err(e) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(e)));
                None
            }
        }
    } else {
        let expected_ctx =
            u32::try_from(req.prompt_ids.len() + req.params.max_tokens.min(512) + 64)
                .unwrap_or(4096)
                .next_power_of_two()
                .clamp(512, 1_048_576);
        let want_paged = !is_multimodal && model.should_use_paged_kv(expected_ctx);
        match prefix_cache.match_longest_mm(model, &req.prompt_ids, &req.image_spans) {
            Ok(Some((forked, hit_len)))
                if (!is_multimodal && (forked.is_paged() || !want_paged))
                    || (is_multimodal && !forked.is_paged()) =>
            {
                Some((forked, hit_len, hit_len))
            }
            Ok(Some(_) | None) => {
                prefix_cache.make_room_for(req.prompt_ids.len());
                let init_ctx = expected_ctx;
                let cache_res = if is_multimodal {
                    match prefix_cache.pop_recycled_live() {
                        Some(mut c) => model.reset_contiguous_cache(&mut c, init_ctx).map(|()| c),
                        None => model.new_contiguous_cache(init_ctx),
                    }
                } else {
                    match prefix_cache.pop_recycled_live() {
                        Some(mut c) => model.reset_cache(&mut c, init_ctx).map(|()| c),
                        None => model.new_cache(init_ctx),
                    }
                };
                match cache_res {
                    Ok(c) => Some((c, 0, 0)),
                    Err(e) => {
                        metrics.record_failure();
                        let _ = req
                            .tx
                            .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                        None
                    }
                }
            }
            Err(e) => {
                metrics.record_failure();
                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(e)));
                None
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_generation(
    model: &EngineModel,
    message_end_tokens: &[u32],
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    req: GenerateCommand,
    mut cache: EngineCache,
    pregen_checkpoint_len: Option<usize>,
    stats: StreamGenerationStats,
) {
    metrics.record_generation(&stats);
    update_gpu_metrics(model, metrics, peak_gpu_bytes);

    let cached_len = usize::try_from(cache.processed_tokens).unwrap_or(0);
    let exact_prefix_len = req
        .prompt_ids
        .len()
        .saturating_add(stats.cached_generated_ids.len());
    let prefix_ids_to_cache: Option<Vec<u32>> =
        if !req.cache_drop && req.base_state_id.is_none() && cached_len >= MIN_AUTO_PREFIX_HIT {
            if exact_prefix_len == cached_len {
                let mut full_ids = Vec::with_capacity(exact_prefix_len);
                full_ids.extend_from_slice(&req.prompt_ids);
                full_ids.extend_from_slice(&stats.cached_generated_ids);
                Some(full_ids)
            } else if stats.finish_reason == FinishReason::Cancelled
                && stats.cached_generated_ids.is_empty()
                && cached_len <= req.prompt_ids.len()
            {
                Some(req.prompt_ids[..cached_len].to_vec())
            } else {
                None
            }
        } else {
            None
        };

    if let Some(full_ids) = prefix_ids_to_cache {
        let can_save_state = req.save_state && stats.finish_reason != FinishReason::Cancelled;
        if can_save_state {
            if let Ok(cloned) = model.clone_cache(&cache) {
                prefix_cache.insert_compressed_mm(
                    model,
                    full_ids,
                    req.image_spans.clone(),
                    cloned,
                    PrefixKind::Conversation,
                    pregen_checkpoint_len,
                );
            }
        } else {
            prefix_cache.insert_compressed_mm(
                model,
                full_ids,
                req.image_spans,
                cache,
                PrefixKind::Conversation,
                pregen_checkpoint_len,
            );
            let _ = req.tx.send(TokenEvent::Done {
                stats,
                saved_state_id: None,
            });
            return;
        }
    }

    let saved_state_id = if req.save_state && stats.finish_reason != FinishReason::Cancelled {
        let mut tail_to_feed = Vec::new();
        let last_cached_is_im_end = message_end_tokens
            .first()
            .is_some_and(|im_end| stats.cached_generated_ids.last() == Some(im_end));
        if last_cached_is_im_end {
            if let Some(rest) = message_end_tokens.get(1..) {
                tail_to_feed.extend_from_slice(rest);
            }
        } else {
            if let Some(unfed) = stats.generated_ids.get(stats.cached_generated_ids.len()..) {
                tail_to_feed.extend_from_slice(unfed);
            }
            tail_to_feed.extend_from_slice(message_end_tokens);
        }

        let finalized_ok = if tail_to_feed.is_empty() {
            true
        } else {
            match model.prefill_only(&tail_to_feed, &mut cache, &req.cancel) {
                Ok(completed) => completed,
                Err(e) => {
                    tracing::warn!(error = %e, "failed to finalize saved state tail");
                    false
                }
            }
        };

        if finalized_ok {
            let final_tokens = usize::try_from(cache.processed_tokens).unwrap_or(0);
            let id = req.requested_state_id.unwrap_or_else(StateId::generate);
            state_pool.insert(id.clone(), cache, final_tokens);
            metrics.set_active_states(state_pool.len());
            Some(id)
        } else {
            None
        }
    } else {
        prefix_cache.recycle_cache(cache);
        None
    };

    let _ = req.tx.send(TokenEvent::Done {
        stats,
        saved_state_id,
    });
}

/// Steps each currently-active decoding session by one quantum between ViT layer quanta or
/// multimodal prefill chunks so concurrent text streamers are not starved (`clade:DES-508`).
#[allow(clippy::too_many_arguments)]
fn yield_to_active_decoders(
    model: &EngineModel,
    message_end_tokens: &[u32],
    metrics: &Arc<ServerMetrics>,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    active_sessions: &mut Vec<ActiveSession>,
) {
    let mut idx = 0;
    while idx < active_sessions.len() {
        let mut active = active_sessions.remove(idx);
        let step_res = step_solo_session(model, &mut active, 1, prefix_cache);
        match step_res {
            Ok(StreamStepOutcome::Continue) => {
                active_sessions.insert(idx, active);
                idx += 1;
            }
            other => {
                handle_session_outcome(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    active_sessions,
                    active,
                    other,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn start_active_session(
    model: &EngineModel,
    cfg: &ServerConfig,
    eos_ids: &[u32],
    message_end_tokens: &[u32],
    metrics: &Arc<ServerMetrics>,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    vision_embed_cache: &mut VisionEmbedCache,
    active_sessions: &mut Vec<ActiveSession>,
    pending_gens: &VecDeque<GenerateCommand>,
    mut req: GenerateCommand,
) -> Option<ActiveSession> {
    if req.cancel.load(Ordering::Relaxed) {
        let _ = req.tx.send(TokenEvent::Done {
            stats: StreamGenerationStats::cancelled(req.prompt_ids.len()),
            saved_state_id: None,
        });
        return None;
    }

    let (mut cache, cached_prefix_tokens, slice_start) =
        resolve_initial_cache(model, cfg, metrics, state_pool, prefix_cache, &req)?;
    let mut grammar = req
        .matcher
        .take()
        .map(|m| m.into_driver(req.matcher_activate_after));

    let raw_checkpoints: &[usize] = if req.base_state_id.is_none() {
        &req.checkpoint_offsets
    } else {
        &[]
    };
    let (header_checkpoint_len, pregen_checkpoint_len) =
        classify_checkpoints(req.prompt_ids.len(), raw_checkpoints);

    if !req.image_spans.is_empty() {
        let cancel_ref = Arc::clone(&req.cancel);
        let vis_embeds_opt = match vision_embed_cache.resolve_or_encode_with_yield(
            model,
            &req.images,
            9,
            Some(&cancel_ref),
            || {
                yield_to_active_decoders(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    active_sessions,
                );
            },
        ) {
            Ok(v) => v,
            Err(e) => {
                prefix_cache.recycle_cache(cache);
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                return None;
            }
        };
        let Some(vis_embeds) = vis_embeds_opt else {
            prefix_cache.recycle_cache(cache);
            let _ = req.tx.send(TokenEvent::Done {
                stats: StreamGenerationStats::cancelled(req.prompt_ids.len()),
                saved_state_id: None,
            });
            return None;
        };
        let (prefill_outcome, ttft_secs) = match model.prefill_with_visual_embeds_controlled(
            &mut cache,
            &req.prompt_ids,
            &req.image_spans,
            &vis_embeds,
            &req.params,
            256,
            grammar.as_mut(),
            Some(&cancel_ref),
            || {
                yield_to_active_decoders(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    active_sessions,
                );
            },
        ) {
            Ok(res) => res,
            Err(e) => {
                prefix_cache.recycle_cache(cache);
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                return None;
            }
        };
        let first_tok = match prefill_outcome {
            MultimodalPrefillOutcome::FirstToken(tok) => tok,
            MultimodalPrefillOutcome::GrammarStopped => {
                let mut stats = StreamGenerationStats::default();
                stats.prompt_tokens = req.prompt_ids.len();
                stats.cached_prefix_tokens = cached_prefix_tokens;
                stats.ttft_secs = ttft_secs;
                stats.finish_reason = FinishReason::Stop;
                finalize_generation(
                    model,
                    message_end_tokens,
                    metrics,
                    peak_gpu_bytes,
                    state_pool,
                    prefix_cache,
                    req,
                    cache,
                    pregen_checkpoint_len,
                    stats,
                );
                return None;
            }
            MultimodalPrefillOutcome::Cancelled => {
                prefix_cache.recycle_cache(cache);
                let _ = req.tx.send(TokenEvent::Done {
                    stats: StreamGenerationStats::cancelled(req.prompt_ids.len()),
                    saved_state_id: None,
                });
                return None;
            }
        };
        let tx_clone = req.tx.clone();
        let cancel = Arc::clone(&req.cancel);
        let has_penalties = SamplingConfig::from_sampling_params(&req.params).has_penalties();
        let use_mtp = cfg.mtp_enabled
            && cfg.mtp_draft_depth > 0
            && model.has_mtp()
            && grammar.is_none()
            && !has_penalties
            && cache.mtp_layer.is_some()
            && cache.last_h.is_some();
        let (session, outcome) = match StreamSession::from_batched_prefill(
            model,
            &req.prompt_ids,
            first_tok,
            ttft_secs,
            &req.params,
            eos_ids,
            use_mtp,
            if use_mtp { cfg.mtp_draft_depth } else { 0 },
            &cancel,
            move |tok| tx_clone.send(TokenEvent::Token(tok)).is_ok(),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                metrics.record_failure();
                let _ = req
                    .tx
                    .send(TokenEvent::Error(ActorError::internal(e.to_string())));
                return None;
            }
        };
        if let StreamStepOutcome::Finished(stats) = outcome {
            finalize_generation(
                model,
                message_end_tokens,
                metrics,
                peak_gpu_bytes,
                state_pool,
                prefix_cache,
                req,
                cache,
                pregen_checkpoint_len,
                stats,
            );
            return None;
        }
        return Some(ActiveSession {
            req,
            cache,
            grammar,
            session,
            header_checkpoint_len,
            pregen_checkpoint_len,
        });
    }

    let mut filtered_checkpoints: Vec<usize> = Vec::with_capacity(raw_checkpoints.len());
    if !req.cache_drop {
        for &cp in raw_checkpoints {
            let is_header = header_checkpoint_len == Some(cp);
            let min_cp = if is_header { 64 } else { 128 };
            let sibling_shares = cp >= MIN_AUTO_PREFIX_HIT
                && req.prompt_ids.get(..cp).is_some_and(|prefix| {
                    pending_gens
                        .iter()
                        .any(|p| p.prompt_ids.get(..cp) == Some(prefix))
                });
            if cp >= min_cp || sibling_shares {
                filtered_checkpoints.push(cp);
            }
        }
        if req.base_state_id.is_none() && req.prompt_ids.len() > WAIT_FOR_LEADER_MIN_PREFIX {
            let max_shared = pending_gens
                .iter()
                .filter(|p| p.base_state_id.is_none())
                .map(|p| common_prefix_len(&req.prompt_ids, &p.prompt_ids))
                .filter(|&n| n >= WAIT_FOR_LEADER_MIN_PREFIX && n < req.prompt_ids.len())
                .max();
            if let Some(shared_cp) = max_shared
                && !filtered_checkpoints.contains(&shared_cp)
            {
                filtered_checkpoints.push(shared_cp);
                filtered_checkpoints.sort_unstable();
            }
        }
    }
    let new_prompt_slice = req.prompt_ids.get(slice_start..).unwrap_or_default();

    let session = match model.start_stream_session(
        new_prompt_slice,
        cached_prefix_tokens,
        &mut cache,
        &req.params,
        eos_ids,
        cfg.mtp_enabled,
        cfg.mtp_draft_depth,
        grammar.is_some(),
        &filtered_checkpoints,
    ) {
        Ok(s) => s,
        Err(e) => {
            metrics.record_failure();
            let _ = req
                .tx
                .send(TokenEvent::Error(ActorError::internal(e.to_string())));
            return None;
        }
    };

    Some(ActiveSession {
        req,
        cache,
        grammar,
        session,
        header_checkpoint_len,
        pregen_checkpoint_len,
    })
}
