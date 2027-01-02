//! Dynamic continuous-batching runner for base-model Causal LM serving requests (`clade:RFC-172`).
//!
//! Runs strictly on raw token IDs (`RawStreamEvent` / `RawCompletionOutput`) so the GPU actor
//! thread performs zero prompt tokenization and zero UTF-8 detokenization while coalescing
//! concurrent arrivals into batched Varlen FA2 prefills and 1-step overlapped GPU decode steps.

use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::{AtomicBool, Ordering},
};

use tensa_lm_train::{BatchRequest, CausalLmInferenceEngine, ContinuousBatchEngine, FinishReason};
use tokio::sync::{mpsc, oneshot};

use super::{
    ActorCmd, GenerateRequest, RawCompletionOutput, RawStreamEvent, emit_raw_stream_token,
    finalize_raw_generation, validate_or_reject,
};
use crate::chat_runtime::ChatFinishReason;

struct ActiveServeRequest {
    prompt_tokens: usize,
    stream_tx: Option<mpsc::UnboundedSender<RawStreamEvent>>,
    reply: Option<oneshot::Sender<Result<RawCompletionOutput, String>>>,
}

fn enqueue_serve_request(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    req: GenerateRequest,
) {
    let prompt_tokens = req.prompt_ids.len();
    match cb.submit(BatchRequest {
        prompt_ids: req.prompt_ids,
        params: req.params,
        seed: req.seed,
    }) {
        Ok(req_id) => {
            inflight.insert(
                req_id,
                ActiveServeRequest {
                    prompt_tokens,
                    stream_tx: req.stream_tx,
                    reply: req.reply,
                },
            );
        }
        Err(err) => {
            if let Some(reply_tx) = req.reply {
                let _ = reply_tx.send(Err(err.to_string()));
            }
        }
    }
}

fn abort_inflight(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    msg: &str,
) {
    cb.cancel_all();
    for (_req_id, state) in inflight.drain() {
        if let Some(reply_tx) = state.reply {
            let _ = reply_tx.send(Err(msg.to_owned()));
        }
    }
}

pub(super) fn run_serve_continuous_batch(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    rx: &mut mpsc::Receiver<ActorCmd>,
    deferred_cmds: &mut VecDeque<ActorCmd>,
    stopped: &AtomicBool,
    first_req: GenerateRequest,
) {
    let max_model_len = cb.config().max_model_len;
    let max_num_seqs = cb.config().max_num_seqs;
    let mut inflight: HashMap<u64, ActiveServeRequest> =
        HashMap::with_capacity(max_num_seqs.min(64));
    enqueue_serve_request(cb, &mut inflight, first_req);

    while cb.has_pending() {
        // Coalesce all queued compatible base-model requests into the current prefill/decode
        // cycle without blocking the GPU thread.
        while inflight.len() < max_num_seqs {
            let Ok(next_cmd) = rx.try_recv() else {
                break;
            };
            match next_cmd {
                ActorCmd::Generate(req) if req.adapter.is_none() && req.cartridge.is_none() => {
                    let Some(mut req) = validate_or_reject(engine, req) else {
                        continue;
                    };
                    if req.prompt_ids.len() < max_model_len {
                        if let Some(rtx) = req.ready_tx.take() {
                            let _ = rtx.send(Ok(()));
                        }
                        enqueue_serve_request(cb, &mut inflight, req);
                    } else {
                        deferred_cmds.push_back(ActorCmd::Generate(req));
                    }
                }
                other => {
                    let is_shutdown = matches!(other, ActorCmd::Shutdown);
                    deferred_cmds.push_back(other);
                    if is_shutdown {
                        break;
                    }
                }
            }
        }

        if stopped.load(Ordering::Acquire) {
            abort_inflight(cb, &mut inflight, "Causal LM service shutting down");
            break;
        }

        let step_res = cb.step_with_callback(|req_id, tok_id| {
            if stopped.load(Ordering::Acquire) {
                return false;
            }
            let Some(state) = inflight.get(&req_id) else {
                return false;
            };
            emit_raw_stream_token(state.stream_tx.as_ref(), tok_id)
        });

        match step_res {
            Ok(completed) => {
                for item in completed {
                    let Some(state) = inflight.remove(&item.request_id) else {
                        continue;
                    };
                    let reason = match item.finish_reason {
                        FinishReason::Length => ChatFinishReason::Length,
                        FinishReason::Stop | FinishReason::Cancelled => ChatFinishReason::Stop,
                    };
                    finalize_raw_generation(
                        item.completion_ids,
                        state.prompt_tokens,
                        reason,
                        state.stream_tx.as_ref(),
                        state.reply,
                    );
                }
            }
            Err(err) => {
                abort_inflight(cb, &mut inflight, &err.to_string());
                break;
            }
        }
    }
}
