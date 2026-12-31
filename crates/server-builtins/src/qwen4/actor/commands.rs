//! Synchronous `/v1/state/*` and `/v1/contexts/*` command dispatch on the `qwen4-gpu` actor
//! thread (`Snapshot`, `SaveSnapshot`, `LoadSnapshot`, `Fork`, `PinContext`, `OffloadContext`,
//! etc.).
#![forbid(unsafe_code)]

use std::{collections::VecDeque, time::Instant};

use tensa_qwen4::core::StateId;

use super::{
    ActorCommand, ContextOpError, EngineModel, ForkResult, GenerateCommand, OffloadContextResult,
    SnapshotResult,
    prefix::{PrefixCache, PrefixKind},
    state_pool::StatePool,
    update_gpu_metrics,
};
use crate::qwen4::metrics::ServerMetrics;

pub(super) fn dispatch_or_enqueue(
    cmd: ActorCommand,
    model: &EngineModel,
    metrics: &ServerMetrics,
    peak_gpu_bytes: &mut usize,
    state_pool: &mut StatePool,
    prefix_cache: &mut PrefixCache,
    pending_gens: &mut VecDeque<GenerateCommand>,
) {
    match cmd {
        ActorCommand::Generate(req) => {
            pending_gens.push_back(*req);
        }
        ActorCommand::Snapshot {
            requested_id,
            token_ids,
            share_to_prefix_cache,
            save_as,
            overwrite,
            cancel,
            reply,
        } => {
            let start = Instant::now();
            let res = (|| {
                let init_ctx = u32::try_from(token_ids.len() + 64)
                    .unwrap_or(4096)
                    .next_power_of_two()
                    .clamp(2048, 1_048_576);
                let mut cache = model.new_cache(init_ctx).map_err(|e| e.to_string())?;
                let completed = model
                    .prefill_only(&token_ids, &mut cache, &cancel)
                    .map_err(|e| e.to_string())?;
                if !completed {
                    return Err("snapshot cancelled".to_owned());
                }
                let saved = if let Some(ref snap_name) = save_as {
                    Some(
                        model
                            .save_cache_snapshot(&mut cache, &token_ids, snap_name, overwrite)
                            .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                let id = requested_id.unwrap_or_else(StateId::generate);
                let tokens = usize::try_from(cache.processed_tokens).unwrap_or(token_ids.len());
                if share_to_prefix_cache {
                    prefix_cache.make_room_for(token_ids.len());
                    match model.clone_cache(&cache) {
                        Ok(cloned) => {
                            prefix_cache.insert_compressed(
                                model,
                                token_ids.clone(),
                                cloned,
                                PrefixKind::SystemHeader,
                                None,
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                state_id = %id,
                                error = %e,
                                "failed to clone snapshot cache into automatic prefix cache"
                            );
                        }
                    }
                }
                state_pool.insert_with_tokens(id.clone(), cache, tokens, token_ids);
                metrics.set_active_states(state_pool.len());
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                Ok(SnapshotResult {
                    state_id: id,
                    tokens,
                    prefill_ms: start.elapsed().as_secs_f64() * 1e3,
                    saved,
                })
            })();
            let _ = reply.send(res);
        }
        ActorCommand::SaveSnapshot {
            state_id,
            name,
            overwrite,
            reply,
        } => {
            let res = match state_pool.get_mut(&state_id) {
                Some(entry) => model
                    .save_cache_snapshot(&mut entry.cache, &entry.token_ids, &name, overwrite)
                    .map_err(|e| e.to_string()),
                None => Err(format!("state `{state_id}` not found")),
            };
            let _ = reply.send(res);
        }
        ActorCommand::LoadSnapshot {
            name,
            requested_id,
            share_to_prefix_cache,
            reply,
        } => {
            let start = Instant::now();
            let res = (|| {
                let loaded = model
                    .load_cache_snapshot(&name)
                    .map_err(|e| e.to_string())?;
                let id = requested_id.unwrap_or_else(StateId::generate);
                let tokens = usize::try_from(loaded.cache.processed_tokens)
                    .unwrap_or(loaded.token_ids.len());
                if share_to_prefix_cache && !loaded.token_ids.is_empty() {
                    prefix_cache.make_room_for(loaded.token_ids.len());
                    match model.clone_cache(&loaded.cache) {
                        Ok(cloned) => {
                            prefix_cache.insert_compressed(
                                model,
                                loaded.token_ids.clone(),
                                cloned,
                                PrefixKind::SystemHeader,
                                None,
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                state_id = %id,
                                snapshot = %name,
                                error = %e,
                                "failed to clone loaded snapshot into automatic prefix cache"
                            );
                        }
                    }
                }
                state_pool.insert_with_tokens(id.clone(), loaded.cache, tokens, loaded.token_ids);
                metrics.set_active_states(state_pool.len());
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                Ok(SnapshotResult {
                    state_id: id,
                    tokens,
                    prefill_ms: start.elapsed().as_secs_f64() * 1e3,
                    saved: None,
                })
            })();
            let _ = reply.send(res);
        }
        ActorCommand::ListSavedSnapshots { reply } => {
            let res = model.list_cache_snapshots().map_err(|e| e.to_string());
            let _ = reply.send(res);
        }
        ActorCommand::Fork {
            source_id,
            count,
            reply,
        } => {
            let start = Instant::now();
            let res = match state_pool.fork_one(model, &source_id) {
                Ok(Some((base_cache, tokens))) => {
                    let mut forked_ids = Vec::with_capacity(count);
                    let mut err_msg: Option<String> = None;
                    let mut base_opt = Some(base_cache);
                    for i in 0..count {
                        let c = if i + 1 == count {
                            let Some(c) = base_opt.take() else {
                                break;
                            };
                            c
                        } else if let Some(ref b) = base_opt {
                            match model.clone_cache(b) {
                                Ok(cl) => cl,
                                Err(e) => {
                                    err_msg = Some(e.to_string());
                                    break;
                                }
                            }
                        } else {
                            break;
                        };
                        let new_id = StateId::generate();
                        state_pool.insert(new_id.clone(), c, tokens);
                        forked_ids.push(new_id);
                    }
                    if let Some(msg) = err_msg {
                        Err(msg)
                    } else {
                        metrics.record_state_fork(count);
                        metrics.set_active_states(state_pool.len());
                        update_gpu_metrics(model, metrics, peak_gpu_bytes);
                        Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked_ids,
                            tokens,
                            fork_ms: start.elapsed().as_secs_f64() * 1e3,
                        })
                    }
                }
                Ok(None) => Err(format!("state `{source_id}` not found")),
                Err(e) => Err(e),
            };
            let _ = reply.send(res);
        }
        ActorCommand::ListStates { reply } => {
            let _ = reply.send(state_pool.list());
        }
        ActorCommand::DeleteState { state_id, reply } => {
            let removed = state_pool.remove(&state_id);
            metrics.set_active_states(state_pool.len());
            if removed {
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
            }
            let _ = reply.send(removed);
        }
        ActorCommand::ListContexts { reply } => {
            let resp = prefix_cache.list_contexts(Instant::now());
            metrics.set_contexts_pinned_tokens(resp.pinned_tokens);
            let _ = reply.send(resp);
        }
        ActorCommand::PinContext {
            context_id,
            ttl,
            reply,
        } => {
            let res = prefix_cache.pin_context(&context_id, ttl, Instant::now());
            metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
            let _ = reply.send(res);
        }
        ActorCommand::UnpinContext { context_id, reply } => {
            let res = prefix_cache.unpin_context(&context_id, Instant::now());
            metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
            let _ = reply.send(res);
        }
        ActorCommand::OffloadContext {
            context_id,
            name,
            overwrite,
            reply,
        } => {
            let res = if let Some(mut entry) = prefix_cache.remove_context(&context_id) {
                let save_res = if entry.cache.is_qsa_frozen_q8() {
                    model.clone_cache(&entry.cache).and_then(|mut live| {
                        model.save_cache_snapshot(&mut live, &entry.token_ids, &name, overwrite)
                    })
                } else {
                    model.save_cache_snapshot(&mut entry.cache, &entry.token_ids, &name, overwrite)
                };
                match save_res {
                    Ok(saved) => {
                        prefix_cache.recycle_cache(entry.cache);
                        metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
                        update_gpu_metrics(model, metrics, peak_gpu_bytes);
                        Ok(OffloadContextResult {
                            offloaded: true,
                            context_id,
                            saved,
                        })
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        prefix_cache.total_tokens = prefix_cache
                            .total_tokens
                            .saturating_add(entry.token_ids.len());
                        prefix_cache.entries.push_back(entry);
                        metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
                        if msg.contains("already exists") {
                            Err(ContextOpError::BadRequest(msg))
                        } else {
                            Err(ContextOpError::Internal(msg))
                        }
                    }
                }
            } else {
                Err(ContextOpError::NotFound(format!(
                    "context `{context_id}` not found"
                )))
            };
            let _ = reply.send(res);
        }
        ActorCommand::DeleteContext { context_id, reply } => {
            let removed = if let Some(entry) = prefix_cache.remove_context(&context_id) {
                prefix_cache.recycle_cache(entry.cache);
                metrics.set_contexts_pinned_tokens(prefix_cache.pinned_tokens());
                update_gpu_metrics(model, metrics, peak_gpu_bytes);
                true
            } else {
                false
            };
            let _ = reply.send(removed);
        }
        ActorCommand::Shutdown => {}
    }
}
