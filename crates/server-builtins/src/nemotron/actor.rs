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
    SpeculativeMambaStage, StopSequenceFilter, TokenSampler,
};
use tokio::sync::mpsc;

use super::{
    NemotronApiError, NemotronMetrics, NemotronStreamEvent, QueueGuard,
    actor_slot::{ActiveSlot, SlotPhase},
    map_nemotron_err,
};

const ACTOR_CMD_CAP: usize = 128;
const SOLO_DECODE_QUANTUM: usize = 4;
const BATCH_DECODE_QUANTUM: usize = 8;
/// Minimum `<|im_end|>` prefix length worth splitting out into a separate prefill pass for prefix
/// snapshot caching. Short prompts (`< 128` tokens) execute faster in a single packed pass than
/// splitting into 2-3 separate weight-read passes.
const MIN_PREFIX_BOUNDARY_TOKENS: usize = 128;

fn max_batch_from_env() -> usize {
    std::env::var("TENSA_NEMOTRON_MAX_BATCH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(MAX_BATCH_DECODE, |v| v.clamp(1, MAX_BATCH_DECODE))
}

/// Incoming generation request submitted to [`NemotronBatchActor`].
pub(super) struct ActorRequest {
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
pub(super) struct NemotronBatchHandle {
    tx: flume::Sender<ActorCmd>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl NemotronBatchHandle {
    pub(super) fn spawn(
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

    pub(super) fn submit(&self, req: ActorRequest) -> Result<(), NemotronApiError> {
        self.tx.send(ActorCmd::Submit(req)).map_err(|_| {
            NemotronApiError::service_unavailable("Nemotron GPU actor shutting down", 1)
        })
    }

    pub(super) fn shutdown_and_join(&self) {
        let _ = self.tx.send(ActorCmd::Shutdown);
        if let Ok(mut guard) = self.join.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

struct NemotronBatchActor {
    model: Option<NemotronChatModel<tensa::DefaultBackend>>,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<NemotronMetrics>,
    max_batch: usize,
    next_slot_id: u64,
    rx: flume::Receiver<ActorCmd>,
    pending: VecDeque<ActorRequest>,
    active: Vec<ActiveSlot>,
    /// Reusable cache pool storing `(cache, dirty_from_graph_pad)`.
    cache_pool: Vec<(NemotronCache<tensa::DefaultBackend>, bool)>,
    spec_stage: Option<SpeculativeMambaStage<tensa::DefaultBackend>>,
    eos_ids: Vec<u32>,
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

    fn return_cache(&mut self, mut cache: NemotronCache<tensa::DefaultBackend>) {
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

            let mut turn_boundaries = Vec::with_capacity(3);
            if let Some(first) = req
                .prompt_tokens
                .iter()
                .position(|&tok| tok == self.im_end_id)
                .map(|idx| idx + 1)
                .filter(|&b| {
                    b >= MIN_PREFIX_BOUNDARY_TOKENS
                        && b > cached_len
                        && b + 16 <= req.prompt_tokens.len()
                })
            {
                turn_boundaries.push(first);
            }
            if let Some(last) = req
                .prompt_tokens
                .iter()
                .rposition(|&tok| tok == self.im_end_id)
                .map(|idx| idx + 1)
                .filter(|&b| {
                    b >= MIN_PREFIX_BOUNDARY_TOKENS
                        && b > cached_len
                        && b + 16 <= req.prompt_tokens.len()
                })
                && !turn_boundaries.contains(&last)
            {
                turn_boundaries.push(last);
            }
            if req.prompt_tokens.len() >= 288 {
                let aligned = ((req.prompt_tokens.len() - 33) / 256) * 256;
                if aligned >= 256
                    && aligned > cached_len
                    && aligned < req.prompt_tokens.len()
                    && !turn_boundaries.contains(&aligned)
                {
                    turn_boundaries.push(aligned);
                }
            }
            turn_boundaries.sort_unstable();

            let parser = NemotronChannelParser::new(req.options.enable_thinking);
            let stop_filter = StopSequenceFilter::new(req.options.stop_sequences.clone());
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

    fn max_prefill_chunk(&self) -> usize {
        self.model
            .as_ref()
            .map_or(512, |m| m.engine().max_chunk().max(1))
    }

    fn step_batched_short_prefill(&mut self) -> usize {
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

    fn next_short_prefill_idx(&self) -> Option<usize> {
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

    fn step_one_prefill_at(&mut self, forced_idx: Option<usize>) -> bool {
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

    /// Executes one decoding step across all active `Decoding` slots.
    /// Returns `true` if any decoding work was performed.
    fn step_decode_round(&mut self) -> bool {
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
            // Adjust ready_for_gpu indices if we remove any finished slots by mapping via flag.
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
                // Fall back cleanly if async submit fails (e.g. unexpected transient error).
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
                        Ok(tok) => {
                            if let SlotPhase::Decoding { pending_tokens, .. } = &mut slot.phase {
                                pending_tokens.push_back(tok);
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

#[cfg(all(test, any(target_os = "macos", target_os = "ios", feature = "cuda")))]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use std::{
        collections::BTreeMap,
        fs,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tensa_core::Backend as _;
    use tensa_nemotron::{
        FinishReason, GenerationOptions, NemotronChatModel, NemotronConfig, NemotronKvPrecision,
        SamplingParams,
    };
    use tensa_runtime::{
        AcquireOptions, LoadedModel, MemoryDriver, ModelCapability, ModelDescriptor, ModelLoader,
        ModelManager, Result as RuntimeResult, RuntimeConfig,
    };
    use tokio::sync::mpsc;

    use super::{
        ActorRequest, NemotronBatchHandle, NemotronMetrics, NemotronStreamEvent, QueueGuard,
    };

    #[derive(Debug)]
    struct TestDriver;

    impl MemoryDriver for TestDriver {
        fn device_name(&self) -> String {
            "test-gpu".to_owned()
        }
        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Metal
        }
        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            32 * 1024 * 1024 * 1024
        }
        fn current_allocated_bytes(&self) -> u64 {
            0
        }
        fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
            drop_handle();
        }
    }

    #[derive(Debug)]
    struct DummyLoaded;
    impl LoadedModel for DummyLoaded {
        fn capabilities(&self) -> &[ModelCapability] {
            &[ModelCapability::Chat]
        }
        fn memory_bytes(&self) -> u64 {
            1024
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[derive(Debug)]
    struct DummyLoader;
    impl ModelLoader for DummyLoader {
        fn load(&self, _desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
            Ok(Box::new(DummyLoaded))
        }
    }

    fn det_vals(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect()
    }

    fn put_bf16(
        tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: &[f32],
    ) {
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        tensors.insert(name, (Dtype::BF16, shape, bytes));
    }

    fn put_f32(
        tensors: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
        name: String,
        shape: Vec<usize>,
        vals: &[f32],
    ) {
        let bytes: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
        tensors.insert(name, (Dtype::F32, shape, bytes));
    }

    fn write_tiny_nemotron_checkpoint(dir: &Path) {
        let cfg_json = r#"{
  "model_type": "nemotron_h",
  "architectures": ["NemotronHForCausalLM"],
  "vocab_size": 128,
  "hidden_size": 128,
  "num_hidden_layers": 5,
  "hybrid_override_pattern": "MEM*E",
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "n_routed_experts": 8,
  "n_shared_experts": 1,
  "num_experts_per_tok": 2,
  "n_group": 1,
  "topk_group": 1,
  "norm_topk_prob": true,
  "routed_scaling_factor": 2.5,
  "mamba_num_heads": 4,
  "mamba_head_dim": 16,
  "ssm_state_size": 16,
  "conv_kernel": 4,
  "n_groups": 2,
  "chunk_size": 4,
  "use_conv_bias": true,
  "layer_norm_epsilon": 1e-5,
  "max_position_embeddings": 1024,
  "tie_word_embeddings": false,
  "bos_token_id": 1,
  "eos_token_id": [2, 11],
  "pad_token_id": 0
}"#;
        let cfg = NemotronConfig::from_json_bytes(cfg_json.as_bytes()).expect("cfg");
        let d = cfg.hidden_size;
        let mut tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();

        put_bf16(
            &mut tensors,
            "backbone.embeddings.weight".to_owned(),
            vec![cfg.vocab_size, d],
            &det_vals(cfg.vocab_size * d, 1, 0.2),
        );
        put_bf16(
            &mut tensors,
            "backbone.norm_f.weight".to_owned(),
            vec![d],
            &vec![1.0; d],
        );
        // Zero EOS rows so synthetic greedy decode runs all requested steps deterministically.
        let mut lm_head = det_vals(cfg.vocab_size * d, 2, 0.2);
        for &eos in &[2usize, 11usize] {
            for c in 0..d {
                lm_head[eos * d + c] = 0.0;
            }
        }
        put_bf16(
            &mut tensors,
            "lm_head.weight".to_owned(),
            vec![cfg.vocab_size, d],
            &lm_head,
        );

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        for (l, ch) in "MEM*E".chars().enumerate() {
            let pfx = format!("backbone.layers.{l}.mixer");
            put_bf16(
                &mut tensors,
                format!("backbone.layers.{l}.norm.weight"),
                vec![d],
                &vec![1.0; d],
            );
            let s = (l as u64 + 1) * 100;
            match ch {
                'M' => {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.in_proj.weight"),
                        vec![cfg.mamba_in_proj_dim(), d],
                        &det_vals(cfg.mamba_in_proj_dim() * d, s + 1, 0.1),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.out_proj.weight"),
                        vec![d, cfg.mamba_d_inner()],
                        &det_vals(d * cfg.mamba_d_inner(), s + 2, 0.1),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.conv1d.weight"),
                        vec![cfg.mamba_conv_dim(), 1, cfg.conv_kernel],
                        &det_vals(cfg.mamba_conv_dim() * cfg.conv_kernel, s + 3, 0.1),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.conv1d.bias"),
                        vec![cfg.mamba_conv_dim()],
                        &det_vals(cfg.mamba_conv_dim(), s + 4, 0.05),
                    );
                    put_f32(
                        &mut tensors,
                        format!("{pfx}.A_log"),
                        vec![cfg.mamba_num_heads],
                        &vec![-0.5; cfg.mamba_num_heads],
                    );
                    put_f32(
                        &mut tensors,
                        format!("{pfx}.dt_bias"),
                        vec![cfg.mamba_num_heads],
                        &vec![0.1; cfg.mamba_num_heads],
                    );
                    put_f32(
                        &mut tensors,
                        format!("{pfx}.D"),
                        vec![cfg.mamba_num_heads],
                        &vec![1.0; cfg.mamba_num_heads],
                    );
                    put_f32(
                        &mut tensors,
                        format!("{pfx}.norm.weight"),
                        vec![cfg.mamba_d_inner()],
                        &vec![1.0; cfg.mamba_d_inner()],
                    );
                }
                'E' => {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.gate.weight"),
                        vec![cfg.n_routed_experts, d],
                        &det_vals(cfg.n_routed_experts * d, s + 10, 0.1),
                    );
                    put_f32(
                        &mut tensors,
                        format!("{pfx}.gate.e_score_correction_bias"),
                        vec![cfg.n_routed_experts],
                        &vec![0.0; cfg.n_routed_experts],
                    );
                    for ei in 0..cfg.n_routed_experts {
                        put_bf16(
                            &mut tensors,
                            format!("{pfx}.experts.{ei}.up_proj.weight"),
                            vec![cfg.moe_intermediate_size, d],
                            &det_vals(cfg.moe_intermediate_size * d, s + 20 + ei as u64, 0.08),
                        );
                        put_bf16(
                            &mut tensors,
                            format!("{pfx}.experts.{ei}.down_proj.weight"),
                            vec![d, cfg.moe_intermediate_size],
                            &det_vals(d * cfg.moe_intermediate_size, s + 40 + ei as u64, 0.08),
                        );
                    }
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.shared_experts.up_proj.weight"),
                        vec![cfg.moe_shared_expert_intermediate_size, d],
                        &det_vals(cfg.moe_shared_expert_intermediate_size * d, s + 60, 0.08),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.shared_experts.down_proj.weight"),
                        vec![d, cfg.moe_shared_expert_intermediate_size],
                        &det_vals(d * cfg.moe_shared_expert_intermediate_size, s + 61, 0.08),
                    );
                }
                '*' => {
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.q_proj.weight"),
                        vec![q_dim, d],
                        &det_vals(q_dim * d, s + 70, 0.1),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.k_proj.weight"),
                        vec![kv_dim, d],
                        &det_vals(kv_dim * d, s + 71, 0.1),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.v_proj.weight"),
                        vec![kv_dim, d],
                        &det_vals(kv_dim * d, s + 72, 0.1),
                    );
                    put_bf16(
                        &mut tensors,
                        format!("{pfx}.o_proj.weight"),
                        vec![d, q_dim],
                        &det_vals(d * q_dim, s + 73, 0.1),
                    );
                }
                _ => unreachable!(),
            }
        }

        fs::write(dir.join("config.json"), cfg_json).expect("config.json");
        let mut vocab = serde_json::Map::new();
        for i in 0..128u32 {
            let tok = match i {
                0 => "<pad>".to_owned(),
                1 => "<s>".to_owned(),
                2 => "</s>".to_owned(),
                11 => "<|im_end|>".to_owned(),
                _ => format!("w{i} "),
            };
            vocab.insert(tok, serde_json::Value::Number(i.into()));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<pad>" }
        })
        .to_string();
        fs::write(dir.join("tokenizer.json"), tok_json).expect("tokenizer.json");

        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|(k, (dt, sh, bytes))| {
                (
                    k.as_str(),
                    TensorView::new(*dt, sh.clone(), bytes.as_slice()).expect("view"),
                )
            })
            .collect();
        let bytes = safetensors::serialize(views, None).expect("serialize");
        fs::write(dir.join("model.safetensors"), bytes).expect("safetensors");
    }

    #[tokio::test]
    async fn e2e_actor_solo_1step_async_overlap_parity_and_midstream_cancel() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_tiny_nemotron_checkpoint(dir.path());

        let backend = match tensa::DefaultBackend::open() {
            Ok(dev) => Arc::new(dev),
            Err(tensa_core::BackendError::NoDevice) if !cfg!(target_os = "macos") => return,
            Err(err) => panic!("unexpected gpu device error: {err}"),
        };
        let mut ref_chat = NemotronChatModel::load_with_prefix_slots(
            Arc::clone(&backend),
            dir.path(),
            256,
            NemotronKvPrecision::Bf16,
            2,
        )
        .expect("ref chat");
        let prompt_tokens = vec![1u32, 5, 13, 21, 34, 55];
        let opts = GenerationOptions {
            max_tokens: 10,
            sampling: SamplingParams::greedy(),
            enable_thinking: false,
            enable_loop_breaker: false,
            ..GenerationOptions::default()
        };
        let sid = tensa_nemotron::NemotronSessionId::new("sync-ref");
        let sync_res = ref_chat
            .generate_tokens_stream_for_session(&sid, &prompt_tokens, &opts, None, |_| {})
            .expect("sync generate");
        assert!(sync_res.completion_tokens > 0);
        drop(ref_chat);

        let chat_model = NemotronChatModel::load_with_prefix_slots(
            Arc::clone(&backend),
            dir.path(),
            256,
            NemotronKvPrecision::Bf16,
            2,
        )
        .expect("actor chat");
        let metrics = Arc::new(NemotronMetrics::new());
        let handle =
            NemotronBatchHandle::spawn(chat_model, Arc::clone(&backend), Arc::clone(&metrics))
                .expect("spawn actor");

        let manager = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
        manager.register_model(
            ModelDescriptor {
                id: "nemotron-test".to_owned(),
                family: "nemotron".to_owned(),
                capabilities: vec![ModelCapability::Chat],
                estimated_bytes: 1024,
                source_path: None,
                default_keep_alive_s: None,
            },
            Arc::new(DummyLoader),
        );
        let queued = Arc::new(AtomicUsize::new(0));

        // 1) Exact token/text parity vs synchronous reference.
        let lease1 = manager
            .acquire("nemotron-test", AcquireOptions::default())
            .await
            .expect("lease1");
        let (tx1, mut rx1) = mpsc::channel(64);
        queued.fetch_add(1, Ordering::AcqRel);
        handle
            .submit(ActorRequest {
                prompt_tokens: prompt_tokens.clone(),
                options: opts.clone(),
                cancel: Arc::new(AtomicBool::new(false)),
                tx: tx1,
                started: Instant::now(),
                _lease: lease1,
                _q_guard: QueueGuard {
                    queued: Arc::clone(&queued),
                },
            })
            .expect("submit 1");

        let mut done1 = None;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx1.recv())
            .await
            .expect("timeout 1")
        {
            match ev {
                NemotronStreamEvent::Delta(_) => {}
                NemotronStreamEvent::Done(r) => {
                    done1 = Some(r);
                    break;
                }
                NemotronStreamEvent::Error(e) => panic!("unexpected error: {e:?}"),
            }
        }
        let done1 = done1.expect("missing Done 1");
        assert_eq!(done1.text, sync_res.text);
        assert_eq!(done1.completion_tokens, sync_res.completion_tokens);
        assert_eq!(done1.finish_reason, sync_res.finish_reason);

        // 2) Mid-stream cancellation during 1-step async overlap drains cleanly without hang.
        let lease2 = manager
            .acquire("nemotron-test", AcquireOptions::default())
            .await
            .expect("lease2");
        let cancel2 = Arc::new(AtomicBool::new(false));
        let (tx2, mut rx2) = mpsc::channel(64);
        let long_opts = GenerationOptions {
            max_tokens: 32,
            ..opts.clone()
        };
        queued.fetch_add(1, Ordering::AcqRel);
        handle
            .submit(ActorRequest {
                prompt_tokens: prompt_tokens.clone(),
                options: long_opts,
                cancel: Arc::clone(&cancel2),
                tx: tx2,
                started: Instant::now(),
                _lease: lease2,
                _q_guard: QueueGuard {
                    queued: Arc::clone(&queued),
                },
            })
            .expect("submit 2");

        let mut deltas_seen = 0usize;
        let mut done2 = None;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx2.recv())
            .await
            .expect("timeout 2")
        {
            match ev {
                NemotronStreamEvent::Delta(_) => {
                    deltas_seen += 1;
                    if deltas_seen == 2 {
                        cancel2.store(true, Ordering::SeqCst);
                    }
                }
                NemotronStreamEvent::Done(r) => {
                    done2 = Some(r);
                    break;
                }
                NemotronStreamEvent::Error(e) => panic!("unexpected error on cancel: {e:?}"),
            }
        }
        let done2 = done2.expect("missing Done 2");
        assert_eq!(done2.finish_reason, FinishReason::Cancelled);
        assert!(done2.completion_tokens < 32);

        // 3) Post-cancellation follow-up request proves zero ghost state / cache corruption.
        let lease3 = manager
            .acquire("nemotron-test", AcquireOptions::default())
            .await
            .expect("lease3");
        let (tx3, mut rx3) = mpsc::channel(64);
        queued.fetch_add(1, Ordering::AcqRel);
        handle
            .submit(ActorRequest {
                prompt_tokens: prompt_tokens.clone(),
                options: opts,
                cancel: Arc::new(AtomicBool::new(false)),
                tx: tx3,
                started: Instant::now(),
                _lease: lease3,
                _q_guard: QueueGuard {
                    queued: Arc::clone(&queued),
                },
            })
            .expect("submit 3");

        let mut done3 = None;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(10), rx3.recv())
            .await
            .expect("timeout 3")
        {
            if let NemotronStreamEvent::Done(r) = ev {
                done3 = Some(r);
                break;
            }
        }
        let done3 = done3.expect("missing Done 3");
        assert_eq!(done3.text, sync_res.text);
        assert_eq!(done3.completion_tokens, sync_res.completion_tokens);

        handle.shutdown_and_join();
        assert_eq!(queued.load(Ordering::Acquire), 0);
    }
}
