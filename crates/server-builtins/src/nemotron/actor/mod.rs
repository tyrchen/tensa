//! Dedicated single-thread GPU continuous-batching actor (`nemotron-gpu`) owning
//! [`NemotronChatModel`] and a bounded pool of reusable [`NemotronCache`] slots (`1 <= B <= 32`).
//!
//! - **Solo `B == 1` fast path**: retains fused `lm_head_argmax` (`4 B` D2H), 1-step CPU/GPU async
//!   overlap (`submit_decode_{greedy,topk}_async`), and zero-replay N-gram speculative decoding.
//! - **Multi-sequence `2 <= B <= 32` continuous batching**: batches all linear projections, Grouped
//!   CSR Tensor Core ReLU² MoE, and `lm_head + top-k` across concurrent sequences so model weights
//!   are read **once per decode step** instead of `B` times, while interleaving 512-token prefill
//!   chunks cleanly between decode steps and sharing immutable LRU prefix snapshots across
//!   requests.
#![forbid(unsafe_code)]

mod decode;
mod prefill;
#[cfg(all(test, any(target_os = "macos", target_os = "ios", feature = "cuda")))]
mod tests;

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use tensa_core::Backend;
use tensa_nemotron::{
    FinishReason, GenerationOptions, IncrementalDecoder, MAX_BATCH_DECODE, NemotronCache,
    NemotronChannelParser, NemotronChatModel, NemotronError, NgramLoopBreaker,
    SpeculativeMambaStage, TokenSampler,
};
use tokio::sync::mpsc;

use super::{
    NemotronApiError, NemotronMetrics, NemotronStreamEvent,
    actor_slot::{ActiveSlot, SlotPhase},
    map_nemotron_err,
};
use crate::chat_runtime::{
    QueueGuard, StopSequenceTracker, prefix::select_turn_snapshot_boundaries,
};

const ACTOR_CMD_CAP: usize = 128;
const SOLO_DECODE_QUANTUM: usize = 4;
const BATCH_DECODE_QUANTUM: usize = 8;
/// Minimum `<|im_end|>` prefix length worth splitting out into a separate prefill pass for prefix
/// snapshot caching. Short prompts (`< 128` tokens) execute faster in a single packed pass than
/// splitting into 2-3 separate weight-read passes.
pub(super) const MIN_PREFIX_BOUNDARY_TOKENS: usize = 128;

fn max_batch_from_env() -> usize {
    std::env::var("TENSA_NEMOTRON_MAX_BATCH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(MAX_BATCH_DECODE, |v| v.clamp(1, MAX_BATCH_DECODE))
}

/// Incoming generation request submitted to [`NemotronBatchActor`].
pub(in crate::nemotron) struct ActorRequest {
    pub prompt_tokens: Vec<u32>,
    pub options: GenerationOptions,
    pub cancel: Arc<AtomicBool>,
    pub tx: mpsc::Sender<NemotronStreamEvent>,
    pub started: Instant,
    pub _lease: tensa_runtime::ModelLease,
    pub _q_guard: QueueGuard,
}

enum ActorCmd {
    Submit(ActorRequest),
    Shutdown,
}

/// Thread-safe handle to a running [`NemotronBatchActor`].
#[derive(Debug)]
pub(in crate::nemotron) struct NemotronBatchHandle {
    tx: flume::Sender<ActorCmd>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl NemotronBatchHandle {
    pub(in crate::nemotron) fn spawn(
        model: NemotronChatModel<tensa::DefaultBackend>,
        backend: Arc<tensa::DefaultBackend>,
        metrics: Arc<NemotronMetrics>,
    ) -> Result<Self, NemotronApiError> {
        let (tx, rx) = flume::bounded(ACTOR_CMD_CAP);
        let max_batch = max_batch_from_env();
        let handle = thread::Builder::new()
            .name("nemotron-gpu".to_owned())
            .spawn(move || {
                let mut actor = NemotronBatchActor::new(model, backend, metrics, max_batch, rx);
                actor.run();
            })
            .map_err(|e| {
                NemotronApiError::internal(format!("failed to spawn nemotron-gpu: {e}"))
            })?;
        Ok(Self {
            tx,
            join: Mutex::new(Some(handle)),
        })
    }

    pub(in crate::nemotron) fn submit(&self, req: ActorRequest) -> Result<(), NemotronApiError> {
        self.tx.send(ActorCmd::Submit(req)).map_err(|_| {
            NemotronApiError::service_unavailable("Nemotron GPU actor shutting down", 1)
        })
    }

    pub(in crate::nemotron) fn shutdown_and_join(&self) {
        let _ = self.tx.send(ActorCmd::Shutdown);
        if let Ok(mut guard) = self.join.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

pub(super) struct NemotronBatchActor {
    pub(super) model: Option<NemotronChatModel<tensa::DefaultBackend>>,
    pub(super) backend: Arc<tensa::DefaultBackend>,
    pub(super) metrics: Arc<NemotronMetrics>,
    pub(super) max_batch: usize,
    next_slot_id: u64,
    rx: flume::Receiver<ActorCmd>,
    pending: VecDeque<ActorRequest>,
    pub(super) active: Vec<ActiveSlot>,
    /// Reusable cache pool storing `(cache, dirty_from_graph_pad)`.
    pub(super) cache_pool: Vec<(NemotronCache<tensa::DefaultBackend>, bool)>,
    pub(super) spec_stage: Option<SpeculativeMambaStage<tensa::DefaultBackend>>,
    pub(super) eos_ids: Vec<u32>,
    im_end_id: u32,
}

impl NemotronBatchActor {
    fn new(
        #[allow(unused_mut)] mut model: NemotronChatModel<tensa::DefaultBackend>,
        backend: Arc<tensa::DefaultBackend>,
        metrics: Arc<NemotronMetrics>,
        max_batch: usize,
        rx: flume::Receiver<ActorCmd>,
    ) -> Self {
        let eos_ids = model.eos_token_ids().to_vec();
        let im_end_id = model.tokenizer().token_to_id("<|im_end|>").unwrap_or(11);
        let max_batch = max_batch.clamp(1, MAX_BATCH_DECODE);
        #[allow(unused_mut)]
        let mut cache_pool: Vec<(NemotronCache<tensa::DefaultBackend>, bool)> =
            Vec::with_capacity(max_batch);
        #[cfg(feature = "cuda")]
        {
            // Pre-warm cache pool + pre-capture CUDA Graph buckets `[1, 2, 4, 8, 16]` at startup
            // (matching vLLM/SGLang zero-alloc, zero-capture serving) so concurrent batch bursts
            // incur ZERO mid-TTFT `cuMemAlloc` or `cuGraphInstantiate` stalls.
            let target_slots = if backend.caps().is_wide_gpu {
                max_batch
            } else {
                max_batch.min(4)
            };
            for _ in 0..target_slots {
                if let Ok(cache) = model.alloc_slot_cache() {
                    cache_pool.push((cache, false));
                } else {
                    break;
                }
            }
            if !cache_pool.is_empty() {
                // Capture B=1 greedy CUDA Graph using `last_mut()` (matching `cache_pool.pop()`
                // order in `admit_pending()` so live bursts hit the pre-captured graph on step 1!).
                if let Some((first_cache, _)) = cache_pool.last_mut() {
                    for _ in 0..2 {
                        let _ = model.engine_mut().decode_greedy_step(0, first_cache);
                        let _ = first_cache.reset(backend.as_ref());
                    }
                }
                // Capture batched decode CUDA Graph buckets `{2, 4, 8, 16, 32}` in reverse pool
                // order (`pop()` order) so both full bursts and bucket-padded transient batches
                // match pre-captured cache pointer sequences with zero mid-serving graph
                // re-captures.
                let pool_len = cache_pool.len();
                let mut max_touched = 0usize;
                for &b_pad in &[2usize, 4, 8, 16, 32] {
                    if b_pad > pool_len {
                        break;
                    }
                    let dummy_toks = [0u32; MAX_BATCH_DECODE];
                    for _ in 0..2 {
                        let mut c_refs: Vec<&mut NemotronCache<tensa::DefaultBackend>> = cache_pool
                            [pool_len - b_pad..]
                            .iter_mut()
                            .rev()
                            .map(|(c, _)| c)
                            .collect();
                        if let Ok(p) = model.engine_mut().submit_decode_batch_topk_padded_async(
                            &dummy_toks[..b_pad],
                            &c_refs,
                            0,
                            1,
                        ) {
                            let _ = model.engine_mut().finish_decode_batch_topk(
                                p,
                                &dummy_toks[..0],
                                &mut c_refs,
                            );
                        }
                    }
                    max_touched = b_pad;
                }
                for (cache, dirty) in &mut cache_pool[pool_len - max_touched..] {
                    let _ = cache.reset(backend.as_ref());
                    *dirty = false;
                }
            }
        }
        Self {
            model: Some(model),
            backend,
            metrics,
            max_batch,
            next_slot_id: 1,
            rx,
            pending: VecDeque::new(),
            active: Vec::new(),
            cache_pool,
            spec_stage: None,
            eos_ids,
            im_end_id,
        }
    }

    fn run(&mut self) {
        let mut shutdown = false;
        while !shutdown {
            // 1. Block when idle; otherwise drain all newly queued commands non-blockingly.
            if self.active.is_empty() && self.pending.is_empty() {
                match self.rx.recv() {
                    Ok(ActorCmd::Submit(req)) => self.pending.push_back(req),
                    Ok(ActorCmd::Shutdown) | Err(_) => break,
                }
            }
            while let Ok(cmd) = self.rx.try_recv() {
                match cmd {
                    ActorCmd::Submit(req) => self.pending.push_back(req),
                    ActorCmd::Shutdown => {
                        shutdown = true;
                        break;
                    }
                }
            }
            if shutdown {
                break;
            }

            // 2. Admit pending requests up to `max_batch`.
            self.admit_pending();

            // 3. Drain ready single-chunk short prefills before entering decode: when >= 2 short
            //    prompts are ready simultaneously, pack them into ONE forward pass
            //    (`prefill_batch_short_topk`) so weights are read ONCE instead of B times!
            let mut did_prefill = false;
            let mut short_drained = 0usize;
            while short_drained < self.max_batch {
                let packed = self.step_batched_short_prefill();
                if packed > 0 {
                    did_prefill = true;
                    short_drained += packed;
                } else {
                    let Some(short_idx) = self.next_short_prefill_idx() else {
                        break;
                    };
                    if !self.step_one_prefill_at(Some(short_idx)) {
                        break;
                    }
                    did_prefill = true;
                    short_drained += 1;
                }
                while let Ok(cmd) = self.rx.try_recv() {
                    match cmd {
                        ActorCmd::Submit(req) => self.pending.push_back(req),
                        ActorCmd::Shutdown => {
                            shutdown = true;
                            break;
                        }
                    }
                }
                if shutdown {
                    break;
                }
                self.admit_pending();
            }
            if shutdown {
                break;
            }
            if !did_prefill {
                did_prefill = self.step_one_prefill_at(None);
            }

            // 4. Advance all active decoding slots (solo fast path vs lock-step batched decode).
            let has_prefilling = self
                .active
                .iter()
                .any(|s| matches!(s.phase, SlotPhase::Prefilling { .. }));
            if !self.active.is_empty() {
                let quantum = if has_prefilling || !self.pending.is_empty() {
                    1
                } else if self.active.len() == 1 {
                    SOLO_DECODE_QUANTUM
                } else {
                    BATCH_DECODE_QUANTUM
                };
                for _ in 0..quantum {
                    if !self.rx.is_empty() {
                        break;
                    }
                    if !self.step_decode_round() {
                        break;
                    }
                    if self.active.is_empty() {
                        break;
                    }
                }
            } else if !did_prefill && self.pending.is_empty() {
                continue;
            }
        }

        // Full Lifecycle Closure: cancel remaining requests and release all GPU allocations
        // inside an autoreleasepool before thread exit.
        for req in self.pending.drain(..) {
            let _ = req.tx.blocking_send(NemotronStreamEvent::Error(
                NemotronApiError::service_unavailable("server shutting down", 1),
            ));
        }
        let dev = Arc::clone(&self.backend);
        dev.with_autoreleasepool(|| {
            for slot in self.active.drain(..) {
                let _cache = slot.finish_and_send(FinishReason::Cancelled, &self.metrics);
            }
            self.cache_pool.clear();
            let _ = self.spec_stage.take();
            let _ = self.model.take();
        });
    }

    pub(super) fn return_cache(&mut self, mut cache: NemotronCache<tensa::DefaultBackend>) {
        if self.cache_pool.len() < self.max_batch {
            let _ = cache.reset(self.backend.as_ref());
            self.cache_pool.push((cache, false));
        }
    }

    fn admit_pending(&mut self) {
        while self.active.len() < self.max_batch {
            let Some(req) = self.pending.pop_front() else {
                break;
            };
            if req.cancel.load(Ordering::Relaxed) {
                self.metrics.record_cancelled();
                let _ = req.tx.blocking_send(NemotronStreamEvent::Error(
                    NemotronApiError::service_unavailable("request cancelled", 1),
                ));
                continue;
            }
            if req.prompt_tokens.is_empty() {
                self.metrics.record_failure();
                let _ = req.tx.blocking_send(NemotronStreamEvent::Error(
                    NemotronApiError::bad_request("prompt must not be empty"),
                ));
                continue;
            }
            let sampler = match TokenSampler::new(req.options.sampling) {
                Ok(s) => s,
                Err(err) => {
                    self.metrics.record_failure();
                    let _ = req
                        .tx
                        .blocking_send(NemotronStreamEvent::Error(map_nemotron_err(err)));
                    continue;
                }
            };

            let mut cache = match self.cache_pool.pop() {
                Some((mut c, dirty)) => {
                    if dirty {
                        let _ = c.reset(self.backend.as_ref());
                    }
                    c
                }
                None => {
                    let Some(model) = self.model.as_ref() else {
                        break;
                    };
                    match model.alloc_slot_cache() {
                        Ok(c) => c,
                        Err(err) => {
                            self.metrics.record_failure();
                            let _ = req
                                .tx
                                .blocking_send(NemotronStreamEvent::Error(map_nemotron_err(err)));
                            continue;
                        }
                    }
                }
            };

            if req.prompt_tokens.len() > cache.max_context() {
                let max_ctx = cache.max_context();
                self.return_cache(cache);
                self.metrics.record_failure();
                let _ = req
                    .tx
                    .blocking_send(NemotronStreamEvent::Error(map_nemotron_err(
                        NemotronError::ContextExceeded {
                            requested: req.prompt_tokens.len(),
                            max_context: max_ctx,
                        },
                    )));
                continue;
            }

            let Some(model) = self.model.as_mut() else {
                self.return_cache(cache);
                break;
            };
            let tokenizer = Arc::clone(model.tokenizer());
            let dev = Arc::clone(&self.backend);
            let (engine, prefix_cache) = model.engine_and_prefix_cache_mut();
            let cached_len = match prefix_cache.restore_longest_prefix_gpu(
                dev.as_ref(),
                &engine.ops().mamba2,
                &req.prompt_tokens,
                &mut cache,
            ) {
                Ok(n) => {
                    if n > 0 {
                        self.metrics.record_prefix_cache_hit(n);
                    } else if cache.seq_len() > 0 {
                        let _ = cache.reset(dev.as_ref());
                    }
                    n
                }
                Err(err) => {
                    self.return_cache(cache);
                    self.metrics.record_failure();
                    let _ = req
                        .tx
                        .blocking_send(NemotronStreamEvent::Error(map_nemotron_err(err)));
                    continue;
                }
            };

            let turn_boundaries = select_turn_snapshot_boundaries(
                &req.prompt_tokens,
                cached_len,
                self.im_end_id,
                MIN_PREFIX_BOUNDARY_TOKENS,
                16,
                256,
            );

            let parser = NemotronChannelParser::new(req.options.enable_thinking);
            let stop_filter = StopSequenceTracker::new(req.options.stop_sequences.clone());
            let loop_breaker = req
                .options
                .enable_loop_breaker
                .then(|| NgramLoopBreaker::new(8, 4));
            let decoder = IncrementalDecoder::new(tokenizer);

            let id = self.next_slot_id;
            self.next_slot_id = self.next_slot_id.wrapping_add(1);
            self.active.push(ActiveSlot {
                id,
                req,
                cache,
                cached_prompt_tokens: cached_len,
                sampler,
                parser,
                stop_filter,
                loop_breaker,
                decoder,
                reasoning: String::new(),
                text: String::new(),
                tool_calls: Vec::new(),
                generated_tokens: Vec::new(),
                phase: SlotPhase::Prefilling {
                    offset: 0,
                    turn_boundaries,
                    next_boundary_idx: 0,
                },
            });
        }
    }
}
