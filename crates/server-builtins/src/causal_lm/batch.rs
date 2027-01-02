//! Dynamic continuous-batching runner for base-model Causal LM serving requests (`clade:RFC-172`).
//!
//! Runs strictly on raw token IDs (`RawStreamEvent` / `RawCompletionOutput`) so the GPU actor
//! thread performs zero prompt tokenization and zero UTF-8 detokenization while coalescing
//! concurrent arrivals into batched Varlen FA2 prefills and 1-step overlapped GPU decode steps.

use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

use tensa_lm_train::{BatchRequest, CausalLmInferenceEngine, ContinuousBatchEngine, FinishReason};
use tokio::sync::{mpsc, oneshot};

use super::{
    ActorCmd, GenerateRequest, RawCompletionOutput, RawStreamEvent, emit_raw_stream_token,
    finalize_raw_generation, validate_or_reject,
};
use crate::chat_runtime::ChatFinishReason;

/// Adaptive idle-wake micro-coalescing window parameters.
///
/// When waking from idle on a single request (`inflight.len() == 1`), waits at most
/// `initial_wait` (`300 µs` default — `< 0.5 ms` impact on solo `B=1` TTFT) for a second
/// concurrent request finishing parallel Tokio prompt tokenization. Once a burst (`>= 2`
/// requests) is detected, extends up to `max_burst_wait` (`2000 µs` total) stopping early after
/// `quiet_gap` (`350 µs`) with no new arrivals so `B=4/8/16/32` concurrent bursts coalesce into a
/// single Varlen FA2 prefill and a single CUDA Graph decode bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoalesceWindow {
    initial_wait: Duration,
    quiet_gap: Duration,
    max_burst_wait: Duration,
    poll_step: Duration,
}

impl CoalesceWindow {
    fn from_env() -> Self {
        let raw = std::env::var("TENSA_SERVE_COALESCE_US").ok();
        Self::parse_override(raw.as_deref())
    }

    fn parse_override(raw: Option<&str>) -> Self {
        if let Some(s) = raw
            && let Ok(us) = s.trim().parse::<u64>()
        {
            if us == 0 {
                return Self {
                    initial_wait: Duration::ZERO,
                    quiet_gap: Duration::ZERO,
                    max_burst_wait: Duration::ZERO,
                    poll_step: Duration::ZERO,
                };
            }
            let clamped = us.min(10_000);
            return Self {
                initial_wait: Duration::from_micros(clamped.min(500)),
                quiet_gap: Duration::from_micros(clamped.clamp(150, 500)),
                max_burst_wait: Duration::from_micros(clamped.max(500)),
                poll_step: Duration::from_micros(50),
            };
        }
        Self {
            initial_wait: Duration::from_micros(300),
            quiet_gap: Duration::from_micros(350),
            max_burst_wait: Duration::from_micros(2_000),
            poll_step: Duration::from_micros(50),
        }
    }
}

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

/// Drains all immediately available compatible requests from `rx`, returning `(added, hit_barrier)`
/// where `hit_barrier` is `true` if a `Shutdown` command was encountered.
fn drain_ready_requests(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    rx: &mut mpsc::Receiver<ActorCmd>,
    deferred_cmds: &mut VecDeque<ActorCmd>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    max_num_seqs: usize,
    max_model_len: usize,
) -> (usize, bool) {
    let mut added = 0_usize;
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
                    enqueue_serve_request(cb, inflight, req);
                    added += 1;
                } else {
                    deferred_cmds.push_back(ActorCmd::Generate(req));
                }
            }
            other => {
                let is_shutdown = matches!(other, ActorCmd::Shutdown);
                deferred_cmds.push_back(other);
                if is_shutdown {
                    return (added, true);
                }
            }
        }
    }
    (added, false)
}

#[allow(clippy::too_many_arguments)]
fn micro_coalesce_on_idle_wake(
    cb: &mut ContinuousBatchEngine<tensa::DefaultBackend>,
    engine: &CausalLmInferenceEngine<tensa::DefaultBackend>,
    rx: &mut mpsc::Receiver<ActorCmd>,
    deferred_cmds: &mut VecDeque<ActorCmd>,
    inflight: &mut HashMap<u64, ActiveServeRequest>,
    stopped: &AtomicBool,
    max_num_seqs: usize,
    max_model_len: usize,
    window: CoalesceWindow,
) {
    if window.initial_wait.is_zero() || inflight.len() >= max_num_seqs {
        return;
    }
    let start = Instant::now();
    let mut last_arrival = start;
    loop {
        let (added, hit_shutdown) = drain_ready_requests(
            cb,
            engine,
            rx,
            deferred_cmds,
            inflight,
            max_num_seqs,
            max_model_len,
        );
        if hit_shutdown || stopped.load(Ordering::Acquire) || inflight.len() >= max_num_seqs {
            break;
        }
        let now = Instant::now();
        if added > 0 {
            last_arrival = now;
        }
        let elapsed = now.saturating_duration_since(start);
        if inflight.len() == 1 {
            if elapsed >= window.initial_wait {
                break;
            }
        } else if elapsed >= window.max_burst_wait
            || now.saturating_duration_since(last_arrival) >= window.quiet_gap
        {
            break;
        }
        thread::sleep(window.poll_step);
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
    let coalesce = CoalesceWindow::from_env();
    let mut inflight: HashMap<u64, ActiveServeRequest> =
        HashMap::with_capacity(max_num_seqs.min(64));
    enqueue_serve_request(cb, &mut inflight, first_req);

    // On wake from idle, briefly micro-coalesce concurrent requests finishing parallel Tokio
    // prompt tokenization so simultaneous B=4/8/16/32 bursts enter ONE Varlen FA2 prefill!
    micro_coalesce_on_idle_wake(
        cb,
        engine,
        rx,
        deferred_cmds,
        &mut inflight,
        stopped,
        max_num_seqs,
        max_model_len,
        coalesce,
    );

    while cb.has_pending() {
        // Coalesce any newly queued compatible base-model requests without blocking the GPU.
        let _ = drain_ready_requests(
            cb,
            engine,
            rx,
            deferred_cmds,
            &mut inflight,
            max_num_seqs,
            max_model_len,
        );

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_adaptive_coalesce_window_defaults_and_overrides() {
        let def = CoalesceWindow::parse_override(None);
        assert_eq!(def.initial_wait, Duration::from_micros(300));
        assert_eq!(def.quiet_gap, Duration::from_micros(350));
        assert_eq!(def.max_burst_wait, Duration::from_micros(2_000));

        let off = CoalesceWindow::parse_override(Some("0"));
        assert!(off.initial_wait.is_zero());
        assert!(off.max_burst_wait.is_zero());

        let custom = CoalesceWindow::parse_override(Some("1200"));
        assert_eq!(custom.initial_wait, Duration::from_micros(500));
        assert_eq!(custom.max_burst_wait, Duration::from_micros(1_200));
    }
}
