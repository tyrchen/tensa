//! Dynamic continuous-batching runner for base-model Causal LM serving requests (`clade:RFC-172`).

use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::{AtomicBool, Ordering},
};

use tensa_lm_train::{BatchRequest, CausalLmInferenceEngine, ContinuousBatchEngine, FinishReason};
use tokio::sync::{mpsc, oneshot};

use super::{ActorCmd, GenerateRequest, emit_stream_delta, finalize_generation, prepare_or_reject};
use crate::chat_runtime::{
    ChatCompletionOutput, ChatFinishReason, ChatStreamEvent, OwnedIncrementalDecoder,
};

struct ActiveServeRequest {
    prompt_tokens: usize,
    decoder: OwnedIncrementalDecoder,
    stream_tx: Option<mpsc::UnboundedSender<ChatStreamEvent>>,
    reply: oneshot::Sender<Result<ChatCompletionOutput, String>>,
}

fn enqueue_serve_request(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    prompt_ids: Vec<u32>,
    req: GenerateRequest,
) {
    let prompt_tokens = prompt_ids.len();
    match cb.submit(BatchRequest {
        prompt_ids,
        params: req.params,
        seed: req.seed,
    }) {
        Ok(req_id) => {
            inflight.insert(
                req_id,
                ActiveServeRequest {
                    prompt_tokens,
                    decoder: OwnedIncrementalDecoder::new(),
                    stream_tx: req.stream_tx,
                    reply: req.reply,
                },
            );
        }
        Err(err) => {
            let _ = req.reply.send(Err(err.to_string()));
        }
    }
}

fn abort_inflight(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    msg: &str,
) {
    for (req_id, state) in inflight.drain() {
        let _ = cb.cancel(req_id);
        let _ = state.reply.send(Err(msg.to_owned()));
    }
}

pub(super) fn run_serve_continuous_batch(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    rx: &mut mpsc::Receiver<ActorCmd>,
    deferred_cmds: &mut VecDeque<ActorCmd>,
    stopped: &AtomicBool,
    first_prompt_ids: Vec<u32>,
    first_req: GenerateRequest,
) {
    let mut inflight: HashMap<u64, ActiveServeRequest> = HashMap::new();
    let max_model_len = cb.config().max_model_len;
    let max_num_seqs = cb.config().max_num_seqs;
    enqueue_serve_request(cb, &mut inflight, first_prompt_ids, first_req);

    while cb.has_pending() {
        while inflight.len() < max_num_seqs {
            let Ok(next_cmd) = rx.try_recv() else {
                break;
            };
            match next_cmd {
                ActorCmd::Generate(req) if req.adapter.is_none() && req.cartridge.is_none() => {
                    let Some((ids, mut req)) = prepare_or_reject(engine, req) else {
                        continue;
                    };
                    if ids.len() < max_model_len {
                        if let Some(rtx) = req.ready_tx.take() {
                            let _ = rtx.send(Ok(()));
                        }
                        enqueue_serve_request(cb, &mut inflight, ids, req);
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

        let tokenizer = engine.model().tokenizer();
        let step_res = cb.step_with_callback(|req_id, tok_id| {
            if stopped.load(Ordering::Acquire) {
                return false;
            }
            let Some(state) = inflight.get_mut(&req_id) else {
                return false;
            };
            if state.stream_tx.is_none() {
                return true;
            }
            let delta = state
                .decoder
                .push(tok_id, |ids| tokenizer.decode(ids, true))
                .unwrap_or_default();
            emit_stream_delta(state.stream_tx.as_ref(), delta)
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
                    let res = finalize_generation(
                        engine,
                        &item.completion_ids,
                        state.prompt_tokens,
                        reason,
                        state.stream_tx.as_ref(),
                    );
                    let _ = state.reply.send(res);
                }
            }
            Err(err) => {
                abort_inflight(cb, &mut inflight, &err.to_string());
                break;
            }
        }
    }
}
