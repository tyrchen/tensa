//! Dynamic continuous-batching runner for base-model Causal LM serving requests (`clade:RFC-172`).

use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::{AtomicBool, Ordering},
};

use tensa_lm_train::{
    BatchRequest, CausalLmInferenceEngine, ContinuousBatchEngine, FinishReason, SamplingParams,
};
use tokio::sync::{mpsc, oneshot};

use super::{ActorCmd, GenerateResult, StreamTokenEvent};

struct ActiveServeRequest {
    prompt_tokens: usize,
    completion_ids: Vec<u32>,
    decode_anchor_idx: usize,
    decode_anchor_text: String,
    stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
    reply: oneshot::Sender<Result<GenerateResult, String>>,
}

fn enqueue_serve_request(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    prompt_ids: Vec<u32>,
    params: SamplingParams,
    seed: u64,
    stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
    reply: oneshot::Sender<Result<GenerateResult, String>>,
) {
    let prompt_tokens = prompt_ids.len();
    match cb.submit(BatchRequest {
        prompt_ids,
        params,
        seed,
    }) {
        Ok(req_id) => {
            inflight.insert(
                req_id,
                ActiveServeRequest {
                    prompt_tokens,
                    completion_ids: Vec::new(),
                    decode_anchor_idx: 0,
                    decode_anchor_text: String::new(),
                    stream_tx,
                    reply,
                },
            );
        }
        Err(err) => {
            let _ = reply.send(Err(err.to_string()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_serve_continuous_batch(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    rx: &mut mpsc::Receiver<ActorCmd>,
    deferred_cmds: &mut VecDeque<ActorCmd>,
    stopped: &AtomicBool,
    first_prompt_ids: Vec<u32>,
    first_params: SamplingParams,
    first_seed: u64,
    first_stream_tx: Option<mpsc::UnboundedSender<StreamTokenEvent>>,
    first_reply: oneshot::Sender<Result<GenerateResult, String>>,
) {
    let mut inflight: HashMap<u64, ActiveServeRequest> = HashMap::new();
    let max_model_len = cb.config().max_model_len;
    let max_num_seqs = cb.config().max_num_seqs;

    enqueue_serve_request(
        cb,
        &mut inflight,
        first_prompt_ids,
        first_params,
        first_seed,
        first_stream_tx,
        first_reply,
    );

    while cb.has_pending() {
        // Dynamically absorb additional concurrent base-model requests arriving on `rx`.
        while inflight.len() < max_num_seqs {
            let Ok(next_cmd) = rx.try_recv() else {
                break;
            };
            match next_cmd {
                ActorCmd::Generate {
                    messages,
                    mut params,
                    adapter,
                    cartridge,
                    seed,
                    ready_tx,
                    stream_tx,
                    reply,
                } if adapter.is_none() && cartridge.is_none() => {
                    if params.stop_token_ids.is_empty() {
                        params
                            .stop_token_ids
                            .extend_from_slice(&engine.model().config().eos_token_ids);
                    }
                    match engine.encode_chat_prompt(&messages) {
                        Ok(ids) if ids.len() < max_model_len => {
                            if let Some(rtx) = ready_tx {
                                let _ = rtx.send(Ok(()));
                            }
                            enqueue_serve_request(
                                cb,
                                &mut inflight,
                                ids,
                                params,
                                seed,
                                stream_tx,
                                reply,
                            );
                        }
                        Ok(_) => {
                            deferred_cmds.push_back(ActorCmd::Generate {
                                messages,
                                params,
                                adapter,
                                cartridge,
                                seed,
                                ready_tx,
                                stream_tx,
                                reply,
                            });
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            if let Some(rtx) = ready_tx {
                                let _ = rtx.send(Err(msg.clone()));
                            }
                            let _ = reply.send(Err(msg));
                        }
                    }
                }
                other => {
                    deferred_cmds.push_back(other);
                    if matches!(deferred_cmds.back(), Some(ActorCmd::Shutdown)) {
                        break;
                    }
                }
            }
        }

        if stopped.load(Ordering::Acquire) {
            for (req_id, state) in inflight.drain() {
                let _ = cb.cancel(req_id);
                let _ = state
                    .reply
                    .send(Err("Causal LM service shutting down".to_owned()));
            }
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
            state.completion_ids.push(tok_id);
            if let Some(ref tx) = state.stream_tx {
                let window = &state.completion_ids[state.decode_anchor_idx..];
                let decoded_now = tokenizer.decode(window, true).unwrap_or_default();
                if decoded_now.ends_with('\u{FFFD}') {
                    return !tx.is_closed();
                }
                let delta = decoded_now
                    .strip_prefix(&state.decode_anchor_text)
                    .unwrap_or(&decoded_now);
                let keep = if delta.is_empty() {
                    !tx.is_closed()
                } else {
                    tx.send(StreamTokenEvent {
                        delta: delta.to_owned(),
                        finished: false,
                        finish_reason: None,
                        prompt_tokens: state.prompt_tokens,
                        completion_tokens: 0,
                    })
                    .is_ok()
                };
                // Slide anchor forward in O(1) so streaming detokenization never becomes O(L^2).
                let single = tokenizer.decode(&[tok_id], true).unwrap_or_default();
                if !single.is_empty() && !single.contains('\u{FFFD}') {
                    state.decode_anchor_idx = state.completion_ids.len() - 1;
                    state.decode_anchor_text = single;
                } else {
                    state.decode_anchor_text = decoded_now;
                }
                return keep;
            }
            true
        });

        match step_res {
            Ok(completed) => {
                for item in completed {
                    let Some(state) = inflight.remove(&item.request_id) else {
                        continue;
                    };
                    let completion_tokens = item.completion_ids.len();
                    let text_res = tokenizer
                        .decode(&item.completion_ids, true)
                        .map_err(|e| e.to_string());
                    let finish_reason = match item.finish_reason {
                        FinishReason::Stop => "stop".to_owned(),
                        FinishReason::Length => "length".to_owned(),
                        FinishReason::Cancelled => "stop".to_owned(),
                    };
                    if let Some(ref tx) = state.stream_tx {
                        let _ = tx.send(StreamTokenEvent {
                            delta: String::new(),
                            finished: true,
                            finish_reason: Some(finish_reason.clone()),
                            prompt_tokens: state.prompt_tokens,
                            completion_tokens,
                        });
                    }
                    let res = text_res.map(|text| GenerateResult {
                        text,
                        prompt_tokens: state.prompt_tokens,
                        completion_tokens,
                        finish_reason,
                    });
                    let _ = state.reply.send(res);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                for (req_id, state) in inflight.drain() {
                    let _ = cb.cancel(req_id);
                    let _ = state.reply.send(Err(msg.clone()));
                }
                break;
            }
        }
    }
}
