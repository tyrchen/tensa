//! Dedicated single-thread GPU continuous-batching actor (`gemma4-gpu`) owning a bounded pool
//! of reusable [`KvCache`] slots (`1 <= B <= 16`) for [`Gemma4ChatModel`].
//!
//! - **Solo `B == 1`, multimodal (vision), or Guided Grammar requests**: routed directly to
//!   [`Gemma4ChatModel::generate_with_grammar`], preserving 2-deep GPU-chained async decode, fused
//!   `lm_head_argmax`, vision embeddings, and bitmask-constrained JSON Schema decoding with zero
//!   regression.
//! - **Concurrent text-only requests (`2 <= B <= 16`)**: run lock-step continuous batching via
//!   [`Gemma4Backbone::decode_batch_step`], reading Dense 31B/12B/E4B/E2B weights **once per decode
//!   step** across all active sequences while streaming SSE deltas immediately.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, atomic::Ordering},
    thread::{self, JoinHandle},
    time::Instant,
};

use tensa_core::Backend;
use tensa_gemma4::{
    CacheToken, ChannelDecoder, CompiledGrammar, Error as Gemma4Error, Gemma4ChatModel,
    Gemma4KvSnapshot, GenerationOptions, GenerationProgress, GenerationResult, KvCache,
    MAX_BATCH_DECODE, MAX_CONTEXT_TOKENS, NgramSpecDrafter, PreparedPrompt, SamplingParams,
    SpeculativeRng, SpeculativeSamplingMode, StopMatcher, StreamDelta, ToolCallRecord,
    TruncateOutcome,
};
use tokio::sync::mpsc;

use super::{
    Gemma4ApiError, Gemma4Metrics, Gemma4StreamEvent, QueueSlotGuard,
    actor_helpers::{
        OwnedIncrementalDecoder, SlotRng, gemma4_prefix_root_seed, pick_gemma4_snapshot_prefix_len,
    },
    map_gemma_err,
};
use crate::prefix_cache::{PrefixCacheConfig, SharedPrefixCache};

const ACTOR_CMD_CAP: usize = 128;
const BATCH_DECODE_QUANTUM: usize = 8;

fn max_batch_from_env() -> usize {
    std::env::var("TENSA_GEMMA4_MAX_BATCH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(MAX_BATCH_DECODE, |v| v.clamp(1, MAX_BATCH_DECODE))
}

fn is_eos(tok: u32, eos_ids: &[u32]) -> bool {
    eos_ids.contains(&tok)
}

/// Incoming generation request submitted to [`Gemma4BatchActor`].
pub(super) struct Gemma4ActorRequest {
    pub prepared: PreparedPrompt,
    pub options: GenerationOptions,
    pub grammar: Option<Arc<dyn CompiledGrammar>>,
    pub tx: mpsc::Sender<Gemma4StreamEvent>,
    pub _lease: tensa_runtime::ModelLease,
    pub _queue_slot: QueueSlotGuard,
}

impl Gemma4ActorRequest {
    fn is_batch_eligible(&self) -> bool {
        self.grammar.is_none() && self.prepared.image_count() == 0
    }
}

enum ActorCmd {
    Submit(Box<Gemma4ActorRequest>),
    Shutdown,
}

/// Thread-safe handle to a running [`Gemma4BatchActor`].
#[derive(Debug)]
pub(super) struct Gemma4BatchHandle {
    tx: flume::Sender<ActorCmd>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl Gemma4BatchHandle {
    pub(super) fn spawn(
        model: Arc<Gemma4ChatModel<tensa::DefaultBackend>>,
        backend: Arc<tensa::DefaultBackend>,
        metrics: Arc<Gemma4Metrics>,
    ) -> Result<Self, Gemma4ApiError> {
        let (tx, rx) = flume::bounded(ACTOR_CMD_CAP);
        let max_batch = max_batch_from_env();
        let handle = thread::Builder::new()
            .name("gemma4-gpu".to_owned())
            .spawn(move || {
                let mut actor = Gemma4BatchActor::new(model, backend, metrics, max_batch, rx);
                actor.run();
            })
            .map_err(|e| Gemma4ApiError::internal(format!("failed to spawn gemma4-gpu: {e}")))?;
        Ok(Self {
            tx,
            join: Mutex::new(Some(handle)),
        })
    }

    pub(super) fn submit(&self, req: Gemma4ActorRequest) -> Result<(), Gemma4ApiError> {
        self.tx
            .send(ActorCmd::Submit(Box::new(req)))
            .map_err(|_| Gemma4ApiError::service_unavailable("Gemma 4 GPU actor shutting down", 1))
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

struct ActiveBatchSlot {
    req: Gemma4ActorRequest,
    kv: KvCache<tensa::DefaultBackend>,
    cached_prefix_tokens: usize,
    prompt_tokens: usize,
    rng: SlotRng,
    spec_rng: SpeculativeRng,
    drafter: NgramSpecDrafter,
    full_history: Vec<u32>,
    decoder: OwnedIncrementalDecoder,
    stop_matcher: StopMatcher,
    channel: ChannelDecoder,
    text_out: String,
    thinking_out: String,
    tool_calls: Vec<ToolCallRecord>,
    generated_tokens: usize,
    started: Instant,
    first_token_at: Option<Instant>,
    pending_tok: u32,
    first_tok_emitted: bool,
}

impl ActiveBatchSlot {
    fn is_cancelled(&self) -> bool {
        self.req.prepared.cancel_flag().load(Ordering::Relaxed)
    }

    fn consume_token(
        &mut self,
        model: &Gemma4ChatModel<tensa::DefaultBackend>,
        tok: u32,
        eos_ids: &[u32],
        max_ctx: usize,
    ) -> Result<Option<(String, Option<String>)>, Gemma4Error> {
        if self.is_cancelled() {
            return Ok(Some(("cancelled".to_owned(), None)));
        }
        let now = Instant::now();
        let first_at = *self.first_token_at.get_or_insert(now);
        if is_eos(tok, eos_ids) {
            return Ok(Some(("stop".to_owned(), None)));
        }
        self.generated_tokens += 1;
        let ttft_secs = first_at.duration_since(self.started).as_secs_f64();
        let decode_secs = now.duration_since(first_at).as_secs_f64();
        let _ = self
            .req
            .tx
            .try_send(Gemma4StreamEvent::Progress(GenerationProgress {
                generated_tokens: self.generated_tokens,
                ttft_secs,
                prefill_tps: if ttft_secs > 0.0 {
                    (self.prompt_tokens - self.cached_prefix_tokens) as f64 / ttft_secs
                } else {
                    0.0
                },
                live_decode_tps: if self.generated_tokens > 1 && decode_secs > 0.0 {
                    (self.generated_tokens - 1) as f64 / decode_secs
                } else {
                    0.0
                },
            }));

        let piece = self.decoder.push(model, tok)?;
        if !piece.is_empty() {
            let (visible, hit_stop) = self.stop_matcher.push(&piece);
            if !visible.is_empty() {
                let deltas = self.channel.push(&visible);
                if !self.emit_deltas(deltas) {
                    return Ok(Some(("cancelled".to_owned(), None)));
                }
            }
            if hit_stop {
                let matched = self.stop_matcher.matched_stop().map(str::to_owned);
                return Ok(Some(("stop".to_owned(), matched)));
            }
        }
        if self.generated_tokens >= self.req.options.max_tokens || self.kv.seq_len() + 1 >= max_ctx
        {
            return Ok(Some(("length".to_owned(), None)));
        }
        Ok(None)
    }

    fn next_sampling(&mut self) -> SamplingParams {
        if self.req.options.temperature <= 0.0 {
            SamplingParams::greedy()
        } else {
            SamplingParams {
                temperature: self.req.options.temperature,
                top_p: self.req.options.top_p,
                top_k: u32::try_from(self.req.options.top_k).unwrap_or(u32::MAX),
                draw: self.rng.next_f32(),
            }
        }
    }

    fn emit_deltas(&mut self, deltas: Vec<StreamDelta>) -> bool {
        for delta in deltas {
            match &delta {
                StreamDelta::Text(s) => self.text_out.push_str(s),
                StreamDelta::Thinking(s) => self.thinking_out.push_str(s),
                StreamDelta::ToolCall { name, arguments } => self.tool_calls.push(ToolCallRecord {
                    name: name.clone(),
                    arguments: arguments.clone(),
                }),
            }
            if self
                .req
                .tx
                .blocking_send(Gemma4StreamEvent::Delta(delta))
                .is_err()
            {
                self.req
                    .prepared
                    .cancel_flag()
                    .store(true, Ordering::Relaxed);
                return false;
            }
        }
        true
    }

    fn finish_and_send(
        mut self,
        model: &Gemma4ChatModel<tensa::DefaultBackend>,
        mut finish_reason: String,
        matched_stop: Option<String>,
        metrics: &Gemma4Metrics,
    ) -> KvCache<tensa::DefaultBackend> {
        if finish_reason != "cancelled" {
            if let Ok(tail) = self.decoder.flush(model)
                && !tail.is_empty()
            {
                let (vis, _) = self.stop_matcher.push(&tail);
                if !vis.is_empty() {
                    let deltas = self.channel.push(&vis);
                    let _ = self.emit_deltas(deltas);
                }
            }
            let tail_stop = self.stop_matcher.finish();
            if !tail_stop.is_empty() {
                let deltas = self.channel.push(&tail_stop);
                let _ = self.emit_deltas(deltas);
            }
            let tail_ch = self.channel.finish();
            let _ = self.emit_deltas(tail_ch);
            if finish_reason == "stop" && !self.tool_calls.is_empty() {
                finish_reason = "tool_calls".to_owned();
            }
            let first_at = self.first_token_at.unwrap_or_else(Instant::now);
            let done = GenerationResult {
                text: self.text_out,
                thinking: self.thinking_out,
                tool_calls: self.tool_calls,
                prompt_tokens: self.prompt_tokens,
                cached_prefix_tokens: self.cached_prefix_tokens,
                generated_tokens: self.generated_tokens,
                ttft_secs: first_at.duration_since(self.started).as_secs_f64(),
                decode_secs: first_at.elapsed().as_secs_f64(),
                finish_reason,
                matched_stop,
            };
            metrics.record_generation(&done);
            let _ = self.req.tx.blocking_send(Gemma4StreamEvent::Finished(done));
        } else {
            metrics.record_cancelled();
            let _ = self.req.tx.try_send(Gemma4StreamEvent::Error(map_gemma_err(
                Gemma4Error::Cancelled,
            )));
        }
        self.kv
    }

    fn fail_and_send(
        self,
        err: Gemma4Error,
        metrics: &Gemma4Metrics,
    ) -> KvCache<tensa::DefaultBackend> {
        metrics.record_failure();
        let _ = self
            .req
            .tx
            .blocking_send(Gemma4StreamEvent::Error(map_gemma_err(err)));
        self.kv
    }
}

struct Gemma4BatchActor {
    model: Option<Arc<Gemma4ChatModel<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<Gemma4Metrics>,
    max_batch: usize,
    max_ctx: usize,
    eos_ids: Vec<u32>,
    turn_end_id: Option<u32>,
    next_slot_id: u64,
    rx: flume::Receiver<ActorCmd>,
    pending: VecDeque<Gemma4ActorRequest>,
    active: Vec<ActiveBatchSlot>,
    /// Reusable KV cache pool storing `(kv, dirty_from_graph_pad)`.
    kv_pool: Vec<(KvCache<tensa::DefaultBackend>, bool)>,
    /// Shared SHA-256 keyed bounded LRU prefix KV snapshot cache for concurrent & multi-turn
    /// reuse.
    prefix_cache: SharedPrefixCache<Gemma4KvSnapshot<tensa::DefaultBackend>>,
}

impl Gemma4BatchActor {
    fn new(
        model: Arc<Gemma4ChatModel<tensa::DefaultBackend>>,
        backend: Arc<tensa::DefaultBackend>,
        metrics: Arc<Gemma4Metrics>,
        max_batch: usize,
        rx: flume::Receiver<ActorCmd>,
    ) -> Self {
        let max_ctx = model
            .config()
            .text
            .max_position_embeddings
            .min(MAX_CONTEXT_TOKENS);
        let eos_ids = model.config().eos_token_ids.clone();
        let turn_end_id = model
            .tokenizer()
            .token_to_id("<turn|>")
            .or_else(|| model.tokenizer().token_to_id("<end_of_turn>"));
        let prefix_cache = SharedPrefixCache::new(
            gemma4_prefix_root_seed(model.config()),
            PrefixCacheConfig::default(),
        );
        let max_batch = max_batch.clamp(1, MAX_BATCH_DECODE);
        #[allow(unused_mut)]
        let mut kv_pool: Vec<(KvCache<tensa::DefaultBackend>, bool)> =
            Vec::with_capacity(max_batch);
        #[cfg(feature = "cuda")]
        {
            // Pre-warm KV cache pool + pre-capture CUDA Graph buckets `{1, 2, 4, 8, 16}` at
            // startup in `pop()` reverse order (matching `NemotronBatchActor`) so concurrent batch
            // bursts incur ZERO mid-TTFT `cuMemAlloc` or `cuGraphInstantiate` stalls.
            let target_slots = if backend.caps().is_wide_gpu {
                max_batch
            } else {
                max_batch.min(4)
            };
            for _ in 0..target_slots {
                if let Ok(kv) = model.backbone().allocate_kv_cache(4096, max_ctx) {
                    kv_pool.push((kv, false));
                } else {
                    break;
                }
            }
            if !kv_pool.is_empty() {
                if let Some((last_kv, _)) = kv_pool.last_mut() {
                    for _ in 0..2 {
                        let _ = model
                            .backbone()
                            .decode_step(last_kv, 0, SamplingParams::greedy());
                        let _ = last_kv.truncate(0);
                    }
                }
                let pool_len = kv_pool.len();
                let mut max_touched = 0usize;
                for &b_pad in &[2usize, 4, 8, 16] {
                    if b_pad > pool_len {
                        break;
                    }
                    let dummy_toks = [0u32; MAX_BATCH_DECODE];
                    let dummy_samp = [SamplingParams::greedy(); MAX_BATCH_DECODE];
                    for _ in 0..2 {
                        let mut kv_refs: Vec<&mut KvCache<tensa::DefaultBackend>> = kv_pool
                            [pool_len - b_pad..]
                            .iter_mut()
                            .rev()
                            .map(|(kv, _)| kv)
                            .collect();
                        let _ = model.backbone().decode_batch_step_padded(
                            &mut kv_refs,
                            &dummy_toks[..b_pad],
                            &dummy_samp[..b_pad],
                            0,
                        );
                    }
                    max_touched = b_pad;
                }
                for (kv, dirty) in &mut kv_pool[pool_len - max_touched..] {
                    let _ = kv.truncate(0);
                    *dirty = false;
                }
            }
        }
        Self {
            model: Some(model),
            backend,
            metrics,
            max_batch,
            max_ctx,
            eos_ids,
            turn_end_id,
            next_slot_id: 1,
            rx,
            pending: VecDeque::new(),
            active: Vec::new(),
            kv_pool,
            prefix_cache,
        }
    }

    fn run(&mut self) {
        let mut shutdown = false;
        while !shutdown {
            if self.active.is_empty() && self.pending.is_empty() {
                match self.rx.recv() {
                    Ok(ActorCmd::Submit(req)) => self.pending.push_back(*req),
                    Ok(ActorCmd::Shutdown) | Err(_) => break,
                }
            }
            while let Ok(cmd) = self.rx.try_recv() {
                match cmd {
                    ActorCmd::Submit(req) => self.pending.push_back(*req),
                    ActorCmd::Shutdown => {
                        shutdown = true;
                        break;
                    }
                }
            }
            if shutdown {
                break;
            }

            // Grammar/Multimodal requests: when no batch is active and the head request requires
            // grammar or vision, delegate directly to `model.generate_with_grammar`. Batch-eligible
            // requests always enter the continuous-batching loop so concurrent B=4/8/16 bursts
            // never suffer 1.9s Head-of-Line blocking behind a solo request that arrived 0.1ms
            // first.
            if self.active.is_empty()
                && let Some(front) = self.pending.front()
                && !front.is_batch_eligible()
                && let Some(req) = self.pending.pop_front()
            {
                self.run_solo_direct(req);
                continue;
            }

            // Drain ready short batch-eligible prefills (<= 2048 tokens) up to `max_batch` so
            // concurrent B=4/8/16 bursts lock immediately into full-occupancy CUDA-Graph batched
            // decode instead of ramping through staggered B=1..15 steps.
            let mut admitted_short = 0usize;
            while self.active.len() < self.max_batch && admitted_short < self.max_batch {
                let next_is_short = self
                    .pending
                    .iter()
                    .find(|r| r.is_batch_eligible())
                    .is_some_and(|r| r.prepared.token_count() <= 2048);
                if !next_is_short {
                    if admitted_short == 0 {
                        self.admit_one_batch_slot();
                    }
                    break;
                }
                let before = self.active.len();
                self.admit_one_batch_slot();
                admitted_short += 1;
                while let Ok(cmd) = self.rx.try_recv() {
                    match cmd {
                        ActorCmd::Submit(req) => self.pending.push_back(*req),
                        ActorCmd::Shutdown => {
                            shutdown = true;
                            break;
                        }
                    }
                }
                if shutdown || self.active.len() == before {
                    break;
                }
            }
            if shutdown {
                break;
            }

            if self.active.is_empty() {
                continue;
            }

            let quantum = if !self.pending.is_empty() && self.active.len() < self.max_batch {
                1
            } else {
                BATCH_DECODE_QUANTUM
            };
            for _ in 0..quantum {
                if !self.rx.is_empty() {
                    break;
                }
                self.step_decode_round();
                if self.active.is_empty() {
                    break;
                }
            }
        }

        // Full Lifecycle Closure: cancel queued/active work and release all GPU KV caches inside
        // an autoreleasepool before thread exit.
        for req in self.pending.drain(..) {
            let _ = req.tx.blocking_send(Gemma4StreamEvent::Error(
                Gemma4ApiError::service_unavailable("server shutting down", 1),
            ));
        }
        let dev = Arc::clone(&self.backend);
        dev.with_autoreleasepool(|| {
            if let Some(model) = self.model.as_ref() {
                for slot in self.active.drain(..) {
                    let _kv =
                        slot.finish_and_send(model, "cancelled".to_owned(), None, &self.metrics);
                }
            }
            self.prefix_cache.invalidate_all(None);
            self.kv_pool.clear();
            let _ = self.model.take();
        });
    }

    fn run_solo_direct(&self, req: Gemma4ActorRequest) {
        let Some(model) = self.model.as_ref() else {
            return;
        };
        let tx_delta = req.tx.clone();
        let tx_progress = req.tx.clone();
        let res = model.generate_with_grammar(
            req.prepared,
            &req.options,
            req.grammar,
            move |delta| {
                tx_delta
                    .blocking_send(Gemma4StreamEvent::Delta(delta))
                    .map_err(|_| Gemma4Error::Cancelled)
            },
            move |progress| {
                let _ = tx_progress.try_send(Gemma4StreamEvent::Progress(progress));
            },
        );
        self.metrics
            .set_active_gpu_bytes(model.memory_bytes() as u64);
        match res {
            Ok(done) => {
                self.metrics.record_generation(&done);
                let _ = req.tx.blocking_send(Gemma4StreamEvent::Finished(done));
            }
            Err(Gemma4Error::Cancelled) => {
                self.metrics.record_cancelled();
                let _ = req.tx.try_send(Gemma4StreamEvent::Error(map_gemma_err(
                    Gemma4Error::Cancelled,
                )));
            }
            Err(err) => {
                self.metrics.record_failure();
                let _ = req
                    .tx
                    .blocking_send(Gemma4StreamEvent::Error(map_gemma_err(err)));
            }
        }
    }

    fn return_kv(&mut self, kv: KvCache<tensa::DefaultBackend>) {
        self.return_kv_with_dirty(kv, false);
    }

    fn return_kv_with_dirty(&mut self, kv: KvCache<tensa::DefaultBackend>, dirty: bool) {
        if self.kv_pool.len() < self.max_batch {
            self.kv_pool.push((kv, dirty));
        }
    }

    fn admit_one_batch_slot(&mut self) {
        let Some(pos) = self
            .pending
            .iter()
            .position(Gemma4ActorRequest::is_batch_eligible)
        else {
            return;
        };
        let Some(req) = self.pending.remove(pos) else {
            return;
        };
        if req.prepared.cancel_flag().load(Ordering::Relaxed) {
            self.metrics.record_cancelled();
            let _ = req.tx.try_send(Gemma4StreamEvent::Error(map_gemma_err(
                Gemma4Error::Cancelled,
            )));
            return;
        }
        if let Err(err) = req.options.validate(req.prepared.token_count()) {
            self.metrics.record_failure();
            let _ = req
                .tx
                .blocking_send(Gemma4StreamEvent::Error(map_gemma_err(err)));
            return;
        }

        let Some(model) = self.model.as_ref().map(Arc::clone) else {
            return;
        };
        let started = Instant::now();
        let prompt_tokens = req.prepared.token_count();

        let prompt_ids = req.prepared.token_ids();
        // Pick the pooled KV cache with the longest clean matching prefix for maximum prefix
        // reuse; fall back to `pop()` order when all pooled entries match zero prefix so live
        // bursts align with startup-pre-captured CUDA Graph cache pointers!
        let best_pool_match = self
            .kv_pool
            .iter()
            .enumerate()
            .filter_map(|(i, (kv, dirty))| {
                if *dirty {
                    None
                } else {
                    let m = kv.common_prefix_len(req.prepared.cache_tokens());
                    (m > 0).then_some((i, m))
                }
            })
            .max_by_key(|&(_, m)| m);
        let pool_match_len = best_pool_match.map_or(0, |(_, m)| m);

        let mut kv = match best_pool_match {
            Some((i, _)) => self.kv_pool.swap_remove(i).0,
            None => match self.kv_pool.pop() {
                Some((mut c, dirty)) => {
                    if dirty {
                        let _ = c.truncate(0);
                    }
                    c
                }
                None => match model.backbone().allocate_kv_cache(4096, self.max_ctx) {
                    Ok(c) => c,
                    Err(err) => {
                        self.metrics.record_failure();
                        let _ = req.tx.blocking_send(Gemma4StreamEvent::Error(map_gemma_err(
                            Gemma4Error::Backbone(err),
                        )));
                        return;
                    }
                },
            },
        };

        let mut prefix_len = kv.common_prefix_len(req.prepared.cache_tokens());
        if prefix_len == prompt_tokens && prefix_len > 0 {
            prefix_len -= 1;
        }
        // Check shared immutable SHA-256 prefix snapshot cache: wins whenever concurrent requests
        // share a system prompt or when a prior solo overlap step dirtied the pooled slot.
        if let Some((snap_len, snap)) = self.prefix_cache.lookup_longest_prefix(prompt_ids)
            && snap_len > pool_match_len
            && model.backbone().restore_kv_snapshot(&mut kv, snap).is_ok()
        {
            prefix_len = snap_len;
        }
        if prefix_len > 0 {
            self.metrics.record_prefix_cache_hit(prefix_len);
        }
        if matches!(
            kv.truncate(prefix_len),
            TruncateOutcome::NeedsRecompute { .. }
        ) {
            prefix_len = 0;
        }

        let suffix_ids = &req.prepared.token_ids()[prefix_len..];
        let suffix_cache = &req.prepared.cache_tokens()[prefix_len..];
        if let Err(err) = model.backbone().prefill_tokens_cancellable(
            &mut kv,
            suffix_ids,
            &[],
            suffix_cache,
            Some(req.prepared.cancel_flag()),
        ) {
            self.return_kv(kv);
            let g_err = if req.prepared.cancel_flag().load(Ordering::Relaxed)
                || err.to_string().contains("cancelled")
            {
                self.metrics.record_cancelled();
                Gemma4Error::Cancelled
            } else {
                self.metrics.record_failure();
                Gemma4Error::Backbone(err)
            };
            let _ = req
                .tx
                .blocking_send(Gemma4StreamEvent::Error(map_gemma_err(g_err)));
            return;
        }

        // Capture a reusable immutable KV prefix snapshot when a qualifying prefix boundary is not
        // yet cached so subsequent concurrent/multi-turn requests skip redundant prefill tokens.
        if let Some(cap_len) = pick_gemma4_snapshot_prefix_len(prompt_ids, self.turn_end_id)
            && !self.prefix_cache.contains_exact(&prompt_ids[..cap_len])
            && let Ok(snap) = model.backbone().snapshot_kv_prefix(&kv, cap_len)
        {
            let snap_bytes = snap.memory_bytes() as u64;
            let _ = self
                .prefix_cache
                .insert(prompt_ids[..cap_len].to_vec(), snap, snap_bytes);
        }

        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.wrapping_add(1);
        let mut rng = SlotRng::new(req.prepared.seed(), slot_id);
        let spec_rng = SpeculativeRng::new(rng.seed_u64());
        let first_sampling = if req.options.temperature <= 0.0 {
            SamplingParams::greedy()
        } else {
            SamplingParams {
                temperature: req.options.temperature,
                top_p: req.options.top_p,
                top_k: u32::try_from(req.options.top_k).unwrap_or(u32::MAX),
                draw: rng.next_f32(),
            }
        };
        let first_tok = match model
            .backbone()
            .sample_from_last_hidden_into_slot(0, first_sampling)
        {
            Ok(tok) => tok,
            Err(err) => {
                self.return_kv(kv);
                self.metrics.record_failure();
                let _ = req.tx.blocking_send(Gemma4StreamEvent::Error(map_gemma_err(
                    Gemma4Error::Backbone(err),
                )));
                return;
            }
        };

        let mut full_history = Vec::with_capacity(prompt_tokens + 64);
        full_history.extend_from_slice(prompt_ids);
        full_history.push(first_tok);
        let stop_matcher = StopMatcher::new(req.options.stop_sequences.clone());
        let mut slot = ActiveBatchSlot {
            req,
            kv,
            cached_prefix_tokens: prefix_len,
            prompt_tokens,
            rng,
            spec_rng,
            drafter: NgramSpecDrafter::default(),
            full_history,
            decoder: OwnedIncrementalDecoder::new(),
            stop_matcher,
            channel: ChannelDecoder::new(),
            text_out: String::new(),
            thinking_out: String::new(),
            tool_calls: Vec::new(),
            generated_tokens: 0,
            started,
            first_token_at: None,
            pending_tok: first_tok,
            first_tok_emitted: false,
        };
        // Immediately flush token 0 over SSE right after prefill (before waiting for remaining
        // concurrent prefills in a burst) for optimal TTFT.
        match slot.consume_token(&model, first_tok, &self.eos_ids, self.max_ctx) {
            Ok(Some((reason, matched))) => {
                let kv = slot.finish_and_send(&model, reason, matched, &self.metrics);
                self.return_kv(kv);
            }
            Err(err) => {
                let kv = slot.fail_and_send(err, &self.metrics);
                self.return_kv(kv);
            }
            Ok(None) => {
                slot.first_tok_emitted = true;
                self.active.push(slot);
            }
        }
    }

    /// Attempts a solo (`B == 1`) zero-extra-weight N-gram speculative multi-token verify step
    /// via [`tensa_gemma4::Gemma4Backbone::verify_speculative_step`] when history matches an
    /// N-gram, rolling KV back cleanly in O(1) on rejection and draining accepted tokens over SSE.
    fn try_step_solo_speculative(&mut self) -> bool {
        if self.active.len() != 1 {
            return false;
        }
        let Some(model) = self.model.as_ref().map(Arc::clone) else {
            return false;
        };

        let (cur_tok, drafts, mode) = {
            let slot = &mut self.active[0];
            if slot.is_cancelled() || !slot.first_tok_emitted {
                return false;
            }
            let rem_tokens = slot
                .req
                .options
                .max_tokens
                .saturating_sub(slot.generated_tokens);
            let rem_ctx = self.max_ctx.saturating_sub(slot.kv.seq_len() + 2);
            let draft_limit = rem_tokens.saturating_sub(1).min(rem_ctx);
            if draft_limit == 0 {
                return false;
            }
            let drafts = slot.drafter.propose(&slot.full_history, draft_limit);
            if drafts.is_empty() {
                return false;
            }
            let mode = SpeculativeSamplingMode::from_sampling(
                slot.req.options.temperature,
                slot.req.options.top_p,
                slot.req.options.top_k,
            );
            (slot.pending_tok, drafts, mode)
        };

        let verify_res = {
            let slot = &mut self.active[0];
            model.backbone().verify_speculative_step(
                &mut slot.kv,
                cur_tok,
                &drafts,
                mode,
                &mut slot.spec_rng,
            )
        };
        match verify_res {
            Ok(outcome) => {
                self.active[0]
                    .drafter
                    .record_outcome(drafts.len(), outcome.accepted_drafts);
                self.metrics
                    .record_speculative(drafts.len(), outcome.accepted_drafts);
                let total_emitted = outcome.emitted_tokens.len();
                for (idx, &tok) in outcome.emitted_tokens.iter().enumerate() {
                    self.active[0].full_history.push(tok);
                    match self.active[0].consume_token(&model, tok, &self.eos_ids, self.max_ctx) {
                        Ok(Some((reason, matched))) => {
                            let stopped_early = idx + 1 < total_emitted;
                            let slot = self.active.remove(0);
                            let kv = slot.finish_and_send(&model, reason, matched, &self.metrics);
                            self.return_kv_with_dirty(kv, stopped_early);
                            return true;
                        }
                        Err(err) => {
                            let slot = self.active.remove(0);
                            let kv = slot.fail_and_send(err, &self.metrics);
                            self.return_kv_with_dirty(kv, true);
                            return true;
                        }
                        Ok(None) => {
                            self.active[0].pending_tok = tok;
                            self.active[0].first_tok_emitted = true;
                        }
                    }
                }
                true
            }
            Err(err) => {
                let slot = self.active.remove(0);
                let kv = slot.fail_and_send(Gemma4Error::Backbone(err), &self.metrics);
                self.return_kv_with_dirty(kv, true);
                true
            }
        }
    }

    /// Executes a 1-step CPU/GPU overlapped solo (`B == 1`) decode round using the shared
    /// [`crate::decode_overlap::run_solo_overlap_step`] state machine: submits GPU step `t + 1`
    /// asynchronously while host detokenization, stop matching, and SSE streaming run for step
    /// `t`, then unconditionally drains the GPU handle before committing or recycling the KV slot.
    fn try_step_solo_overlap(&mut self) -> bool {
        if self.active.len() != 1 {
            return false;
        }
        let (tok, pos) = {
            let slot = &self.active[0];
            if slot.is_cancelled() {
                return false;
            }
            let tok = slot.pending_tok;
            if !slot.first_tok_emitted
                && (is_eos(tok, &self.eos_ids)
                    || slot.generated_tokens + 1 >= slot.req.options.max_tokens)
            {
                return false;
            }
            let pos = slot.kv.seq_len();
            if pos + 1 >= self.max_ctx {
                return false;
            }
            (tok, pos)
        };

        let Some(model) = self.model.as_ref().map(Arc::clone) else {
            return false;
        };
        if let Err(err) = model
            .backbone()
            .ensure_decode_capacity(&mut self.active[0].kv, pos + 1)
        {
            let slot = self.active.remove(0);
            let kv = slot.fail_and_send(Gemma4Error::Backbone(err), &self.metrics);
            self.return_kv_with_dirty(kv, true);
            return true;
        }

        let sampling = self.active[0].next_sampling();
        let eos_ids = &self.eos_ids;
        let max_ctx = self.max_ctx;
        let outcome = {
            let slot = &mut self.active[0];
            crate::decode_overlap::run_solo_overlap_step(
                slot,
                |s| {
                    model
                        .backbone()
                        .decode_step_async_from_id(&s.kv, pos, tok, 0, sampling)
                        .map_err(Gemma4Error::Backbone)
                },
                |s| {
                    if std::mem::take(&mut s.first_tok_emitted) {
                        if s.is_cancelled() {
                            crate::decode_overlap::OverlapHostDecision::Finish((
                                "cancelled".to_owned(),
                                None,
                            ))
                        } else {
                            crate::decode_overlap::OverlapHostDecision::Continue
                        }
                    } else {
                        match s.consume_token(&model, tok, eos_ids, max_ctx) {
                            Ok(Some(done)) => {
                                crate::decode_overlap::OverlapHostDecision::Finish(done)
                            }
                            Err(err) => crate::decode_overlap::OverlapHostDecision::Fail(err),
                            Ok(None) => crate::decode_overlap::OverlapHostDecision::Continue,
                        }
                    }
                },
                |_s, pending| {
                    model
                        .backbone()
                        .finish_decode_async_slot(pending, 0)
                        .map_err(Gemma4Error::Backbone)
                },
            )
        };

        match outcome {
            crate::decode_overlap::OverlapStepOutcome::NextToken(next_tok) => {
                let slot = &mut self.active[0];
                slot.kv.commit_single_token(CacheToken::Text(tok));
                slot.pending_tok = next_tok;
                slot.full_history.push(next_tok);
            }
            crate::decode_overlap::OverlapStepOutcome::Finished((reason, matched)) => {
                let slot = self.active.remove(0);
                let kv = slot.finish_and_send(&model, reason, matched, &self.metrics);
                // Speculative GPU write at `pos` may have overwritten a sliding-window ring row;
                // mark dirty so the next request clears the cache cleanly (zero ghost state).
                self.return_kv_with_dirty(kv, true);
            }
            crate::decode_overlap::OverlapStepOutcome::Failed(err) => {
                let slot = self.active.remove(0);
                let kv = slot.fail_and_send(err, &self.metrics);
                self.return_kv_with_dirty(kv, true);
            }
        }
        true
    }

    fn step_decode_round(&mut self) {
        if self.active.len() == 1
            && (self.try_step_solo_speculative() || self.try_step_solo_overlap())
        {
            return;
        }
        let Some(model) = self.model.as_ref().map(Arc::clone) else {
            return;
        };

        // 1. Consume each slot's pending token (skipping token 0 if already flushed at prefill
        //    admission) and retire finished/cancelled slots first.
        type SlotFinishOutcome = Result<(String, Option<String>), Gemma4Error>;
        let mut finished: Vec<(usize, SlotFinishOutcome)> = Vec::new();
        for (idx, slot) in self.active.iter_mut().enumerate() {
            if std::mem::take(&mut slot.first_tok_emitted) {
                if slot.is_cancelled() {
                    finished.push((idx, Ok(("cancelled".to_owned(), None))));
                }
                continue;
            }
            let tok = slot.pending_tok;
            match slot.consume_token(&model, tok, &self.eos_ids, self.max_ctx) {
                Ok(Some(done)) => finished.push((idx, Ok(done))),
                Err(err) => finished.push((idx, Err(err))),
                Ok(None) => {}
            }
        }

        for (idx, outcome) in finished.into_iter().rev() {
            let slot = self.active.remove(idx);
            let kv = match outcome {
                Ok((reason, matched)) => {
                    slot.finish_and_send(&model, reason, matched, &self.metrics)
                }
                Err(err) => slot.fail_and_send(err, &self.metrics),
            };
            self.return_kv(kv);
        }

        if self.active.is_empty() {
            return;
        }

        // 2. Lock-step batched decode across all remaining active slots (`1..=16`) with CUDA Graph
        //    bucket padding (`{2, 4, 8, 16}`) when idle KV slots are available in `kv_pool`.
        let active_count = self.active.len();
        #[cfg(feature = "cuda")]
        let pad_cnt = if active_count >= 2 {
            let target = crate::cuda_graph_bucket(active_count).min(self.max_batch);
            if target > active_count && self.kv_pool.len() >= target - active_count {
                target - active_count
            } else {
                0
            }
        } else {
            0
        };
        #[cfg(not(feature = "cuda"))]
        let pad_cnt = 0usize;

        let mut tokens: Vec<u32> = Vec::with_capacity(active_count + pad_cnt);
        let mut samplings: Vec<SamplingParams> = Vec::with_capacity(active_count + pad_cnt);
        let mut kvs: Vec<&mut KvCache<tensa::DefaultBackend>> =
            Vec::with_capacity(active_count + pad_cnt);
        for slot in &mut self.active {
            tokens.push(slot.pending_tok);
            samplings.push(slot.next_sampling());
            kvs.push(&mut slot.kv);
        }
        if pad_cnt > 0 {
            tokens.resize(active_count + pad_cnt, 0u32);
            samplings.resize(active_count + pad_cnt, SamplingParams::greedy());
            let pad_start = self.kv_pool.len() - pad_cnt;
            for (kv, dirty) in self.kv_pool[pad_start..].iter_mut().rev() {
                if !*dirty && kv.seq_len() > 0 {
                    let _ = kv.truncate(0);
                }
                *dirty = true;
                kvs.push(kv);
            }
        }

        let step_res =
            model
                .backbone()
                .decode_batch_step_padded(&mut kvs, &tokens, &samplings, active_count);
        drop(kvs);

        match step_res {
            Ok(next_tokens) => {
                for (slot, next_tok) in self.active.iter_mut().zip(next_tokens) {
                    slot.pending_tok = next_tok;
                    slot.full_history.push(next_tok);
                }
            }
            Err(err) => {
                let msg = err.to_string();
                tracing::error!(
                    batch = self.active.len(),
                    error = %msg,
                    "Gemma4BatchActor decode_batch_step failed"
                );
                let drained = std::mem::take(&mut self.active);
                for slot in drained {
                    let kv =
                        slot.fail_and_send(Gemma4Error::InvalidInput(msg.clone()), &self.metrics);
                    self.return_kv(kv);
                }
            }
        }
    }
}
