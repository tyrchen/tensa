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
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use tensa_core::Backend;
use tensa_gemma4::{
    ChannelDecoder, CompiledGrammar, Error as Gemma4Error, Gemma4ChatModel, GenerationOptions,
    GenerationProgress, GenerationResult, KvCache, MAX_BATCH_DECODE, MAX_CONTEXT_TOKENS,
    PreparedPrompt, SamplingParams, StopMatcher, StreamDelta, ToolCallRecord, TruncateOutcome,
};
use tokio::sync::mpsc;

use super::{Gemma4ApiError, Gemma4Metrics, Gemma4StreamEvent, QueueSlotGuard, map_gemma_err};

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

/// Lightweight SplitMix64 PRNG for per-slot stochastic sampling `draw in [0, 1)`.
struct SlotRng(u64);

impl SlotRng {
    fn new(seed: Option<u64>, slot_id: u64) -> Self {
        let base = seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos() as u64);
            nanos ^ slot_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        });
        Self(base.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }
}

/// Owned O(1)-amortized incremental UTF-8 token decoder avoiding `U+FFFD` split corruption.
struct OwnedIncrementalDecoder {
    anchor: Option<u32>,
    anchor_text: String,
    pending: Vec<u32>,
}

impl OwnedIncrementalDecoder {
    fn new() -> Self {
        Self {
            anchor: None,
            anchor_text: String::new(),
            pending: Vec::new(),
        }
    }

    fn push(
        &mut self,
        model: &Gemma4ChatModel<tensa::DefaultBackend>,
        tok: u32,
    ) -> Result<String, Gemma4Error> {
        self.pending.push(tok);
        let mut win = Vec::with_capacity(self.pending.len() + 1);
        if let Some(a) = self.anchor {
            win.push(a);
        }
        win.extend_from_slice(&self.pending);
        let full = model
            .tokenizer()
            .decode(&win, false)
            .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
        if full.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let delta = if let Some(d) = full.strip_prefix(self.anchor_text.as_str()) {
            d.to_owned()
        } else {
            model
                .tokenizer()
                .decode(&self.pending, false)
                .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?
        };
        let last = self.pending.last().copied();
        self.pending.clear();
        if let Some(t) = last {
            let single = model
                .tokenizer()
                .decode(&[t], false)
                .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
            if !single.contains('\u{FFFD}') {
                self.anchor = Some(t);
                self.anchor_text = single;
            } else {
                self.anchor = None;
                self.anchor_text.clear();
            }
        }
        Ok(delta)
    }

    fn flush(
        &mut self,
        model: &Gemma4ChatModel<tensa::DefaultBackend>,
    ) -> Result<String, Gemma4Error> {
        if self.pending.is_empty() {
            return Ok(String::new());
        }
        let mut win = Vec::with_capacity(self.pending.len() + 1);
        if let Some(a) = self.anchor {
            win.push(a);
        }
        win.extend_from_slice(&self.pending);
        let full = model
            .tokenizer()
            .decode(&win, false)
            .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?;
        let delta = if let Some(d) = full.strip_prefix(self.anchor_text.as_str()) {
            d.to_owned()
        } else {
            model
                .tokenizer()
                .decode(&self.pending, false)
                .map_err(|e| Gemma4Error::Tokenizer(e.to_string()))?
        };
        self.pending.clear();
        Ok(delta)
    }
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
}

impl ActiveBatchSlot {
    fn is_cancelled(&self) -> bool {
        self.req.prepared.cancel_flag().load(Ordering::Relaxed)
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
    next_slot_id: u64,
    rx: flume::Receiver<ActorCmd>,
    pending: VecDeque<Gemma4ActorRequest>,
    active: Vec<ActiveBatchSlot>,
    kv_pool: Vec<KvCache<tensa::DefaultBackend>>,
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
        Self {
            model: Some(model),
            backend,
            metrics,
            max_batch: max_batch.clamp(1, MAX_BATCH_DECODE),
            max_ctx,
            eos_ids,
            next_slot_id: 1,
            rx,
            pending: VecDeque::new(),
            active: Vec::new(),
            kv_pool: Vec::new(),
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
        if self.kv_pool.len() < self.max_batch {
            self.kv_pool.push(kv);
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

        // Pick the pooled KV cache with the longest matching prefix for maximum prefix reuse!
        let best_kv_idx = self
            .kv_pool
            .iter()
            .enumerate()
            .max_by_key(|(_, kv)| kv.common_prefix_len(req.prepared.cache_tokens()))
            .map(|(i, _)| i);
        let mut kv = match best_kv_idx {
            Some(i) => self.kv_pool.swap_remove(i),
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
        };

        let mut prefix_len = kv.common_prefix_len(req.prepared.cache_tokens());
        if prefix_len == prompt_tokens && prefix_len > 0 {
            prefix_len -= 1;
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

        let slot_id = self.next_slot_id;
        self.next_slot_id = self.next_slot_id.wrapping_add(1);
        let mut rng = SlotRng::new(req.prepared.seed(), slot_id);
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

        let stop_matcher = StopMatcher::new(req.options.stop_sequences.clone());
        self.active.push(ActiveBatchSlot {
            req,
            kv,
            cached_prefix_tokens: prefix_len,
            prompt_tokens,
            rng,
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
        });
    }

    fn step_decode_round(&mut self) {
        let Some(model) = self.model.as_ref().map(Arc::clone) else {
            return;
        };

        // 1. Consume each slot's pending token and retire finished/cancelled slots first.
        type SlotFinishOutcome = Result<(String, Option<String>), Gemma4Error>;
        let mut finished: Vec<(usize, SlotFinishOutcome)> = Vec::new();
        for (idx, slot) in self.active.iter_mut().enumerate() {
            if slot.is_cancelled() {
                finished.push((idx, Ok(("cancelled".to_owned(), None))));
                continue;
            }
            let tok = slot.pending_tok;
            let now = Instant::now();
            let first_at = *slot.first_token_at.get_or_insert(now);
            if is_eos(tok, &self.eos_ids) {
                finished.push((idx, Ok(("stop".to_owned(), None))));
                continue;
            }
            slot.generated_tokens += 1;
            let ttft_secs = first_at.duration_since(slot.started).as_secs_f64();
            let decode_secs = now.duration_since(first_at).as_secs_f64();
            let _ = slot
                .req
                .tx
                .try_send(Gemma4StreamEvent::Progress(GenerationProgress {
                    generated_tokens: slot.generated_tokens,
                    ttft_secs,
                    prefill_tps: if ttft_secs > 0.0 {
                        (slot.prompt_tokens - slot.cached_prefix_tokens) as f64 / ttft_secs
                    } else {
                        0.0
                    },
                    live_decode_tps: if slot.generated_tokens > 1 && decode_secs > 0.0 {
                        (slot.generated_tokens - 1) as f64 / decode_secs
                    } else {
                        0.0
                    },
                }));

            match slot.decoder.push(&model, tok) {
                Ok(piece) => {
                    if !piece.is_empty() {
                        let (visible, hit_stop) = slot.stop_matcher.push(&piece);
                        if !visible.is_empty() {
                            let deltas = slot.channel.push(&visible);
                            if !slot.emit_deltas(deltas) {
                                finished.push((idx, Ok(("cancelled".to_owned(), None))));
                                continue;
                            }
                        }
                        if hit_stop {
                            let matched = slot.stop_matcher.matched_stop().map(str::to_owned);
                            finished.push((idx, Ok(("stop".to_owned(), matched))));
                            continue;
                        }
                    }
                }
                Err(err) => {
                    finished.push((idx, Err(err)));
                    continue;
                }
            }

            if slot.generated_tokens >= slot.req.options.max_tokens
                || slot.kv.seq_len() + 1 >= self.max_ctx
            {
                finished.push((idx, Ok(("length".to_owned(), None))));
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

        // 2. Lock-step batched decode across all remaining active slots (`1..=16`)!
        let tokens: Vec<u32> = self.active.iter().map(|s| s.pending_tok).collect();
        let samplings: Vec<SamplingParams> = self
            .active
            .iter_mut()
            .map(ActiveBatchSlot::next_sampling)
            .collect();
        let mut kvs: Vec<&mut KvCache<tensa::DefaultBackend>> =
            self.active.iter_mut().map(|s| &mut s.kv).collect();

        let step_res = model
            .backbone()
            .decode_batch_step(&mut kvs, &tokens, &samplings);
        drop(kvs);

        match step_res {
            Ok(next_tokens) => {
                for (slot, next_tok) in self.active.iter_mut().zip(next_tokens) {
                    slot.pending_tok = next_tok;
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
