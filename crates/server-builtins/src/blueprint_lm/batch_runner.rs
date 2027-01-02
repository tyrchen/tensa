//! Continuous-batching actor worker and async HTTP/SSE executors for [`super::BlueprintLmEngine`]
//! and [`super::BlueprintVlmEngine`] backed by
//! [`tensa_model_kit::BlueprintContinuousBatchEngine`].
//!
//! Coalesces concurrent incoming chat, completion, and multimodal VLM requests (`B = 1..=32`)
//! into a single resident model, streams incremental UTF-8 deltas as tokens arrive, reuses
//! longest-common-prefix KV snapshots across requests, and immediately reclaims KV slots on
//! completion or early client disconnect.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintBatchConfig, BlueprintBatchFinishReason, BlueprintBatchPrompt, BlueprintBatchRequest,
    BlueprintBatchStats, BlueprintContinuousBatchEngine, BlueprintDecoderModel, BlueprintVlmModel,
    KvQuantMode, RawImage,
};
use tokio::sync::{mpsc, oneshot};

use super::{
    BlueprintLmDelta, BlueprintLmGenerationOptions, BlueprintLmGenerationResult,
    BlueprintLmStreamEvent, BlueprintPromptEncoder,
    vlm_engine::{
        BlueprintVlmEngine, BlueprintVlmMessage, OwnedRgbImage, encode_vlm_chat_with_model,
    },
};
use crate::chat_runtime::{
    ChatApiError, ChatFinishReason, OwnedIncrementalDecoder, StopSequenceTracker,
};

/// Default maximum concurrent sequences in continuous-batching Blueprint LM / VLM executors.
pub const DEFAULT_BLUEPRINT_MAX_BATCH_SEQS: usize = 8;
pub(crate) const STREAM_CHANNEL_CAP: usize = 64;

pub(crate) type MetricsHook = Arc<dyn Fn(&BlueprintLmGenerationResult, Duration) + Send + Sync>;

struct BatchJob<B: Backend> {
    prompt: BlueprintBatchPrompt<B>,
    options: BlueprintLmGenerationOptions,
    cancel: Arc<AtomicBool>,
    stream_tx: Option<mpsc::Sender<BlueprintLmStreamEvent>>,
    result_tx: Option<oneshot::Sender<Result<BlueprintLmGenerationResult, ChatApiError>>>,
    submitted_at: Instant,
    _hold: Option<Box<dyn Send>>,
}

enum WorkerCommand<B: Backend> {
    Submit(Box<BatchJob<B>>),
    Shutdown,
}

struct LiveJobState {
    started: Instant,
    first_token_at: Option<Instant>,
    decoder: OwnedIncrementalDecoder,
    stop_tracker: StopSequenceTracker,
    emitted_text: String,
    completion_tokens: usize,
    matched_stop: Option<String>,
    cancelled: bool,
    cancel: Arc<AtomicBool>,
    stream_tx: Option<mpsc::Sender<BlueprintLmStreamEvent>>,
    result_tx: Option<oneshot::Sender<Result<BlueprintLmGenerationResult, ChatApiError>>>,
    _hold: Option<Box<dyn Send>>,
}

impl LiveJobState {
    fn is_cancelled(&self) -> bool {
        self.cancelled
            || self.cancel.load(Ordering::Acquire)
            || self.stream_tx.as_ref().is_some_and(mpsc::Sender::is_closed)
    }

    fn send_delta(&mut self, text: String) -> bool {
        if text.is_empty() {
            return true;
        }
        self.emitted_text.push_str(&text);
        if let Some(ref tx) = self.stream_tx
            && tx
                .blocking_send(BlueprintLmStreamEvent::Delta(BlueprintLmDelta::Text(text)))
                .is_err()
        {
            self.cancelled = true;
            return false;
        }
        true
    }

    fn fail(self, err: ChatApiError) {
        if let Some(tx) = self.stream_tx {
            let _ = tx.blocking_send(BlueprintLmStreamEvent::Error(err));
        } else if let Some(tx) = self.result_tx {
            let _ = tx.send(Err(err));
        }
    }

    fn finish(self, res: BlueprintLmGenerationResult) {
        if let Some(tx) = self.stream_tx {
            let _ = tx.blocking_send(BlueprintLmStreamEvent::Done(res));
        } else if let Some(tx) = self.result_tx {
            let _ = tx.send(Ok(res));
        }
    }
}

/// Dedicated actor-thread continuous-batching runner shared by both `BlueprintLm` and
/// `BlueprintVlm` serving paths.
pub struct BlueprintBatchRunner<B: Backend + 'static> {
    dev: Arc<B>,
    tx: Mutex<Option<std_mpsc::Sender<WorkerCommand<B>>>>,
    shutdown: Arc<AtomicBool>,
    stats: Arc<Mutex<BlueprintBatchStats>>,
    max_context: usize,
    kv_mode: KvQuantMode,
    resident_kv_bytes: u64,
    kv_compression_ratio: f64,
    worker: Mutex<Option<thread::JoinHandle<()>>>,
}

impl<B: Backend + 'static> fmt::Debug for BlueprintBatchRunner<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintBatchRunner")
            .field("max_context", &self.max_context)
            .field("kv_mode", &self.kv_mode)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl<B: Backend + 'static> BlueprintBatchRunner<B> {
    /// Spawns a continuous-batching worker thread over `model` and `encoder`.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if KV cache allocation or thread creation fails.
    pub fn spawn(
        model: Arc<BlueprintDecoderModel<B>>,
        encoder: BlueprintPromptEncoder,
        config: BlueprintBatchConfig,
        on_metrics: MetricsHook,
    ) -> Result<Self, String> {
        let dev = Arc::clone(model.dev());
        let engine = BlueprintContinuousBatchEngine::new(model, config)
            .map_err(|e| format!("failed to initialize BlueprintContinuousBatchEngine: {e}"))?;
        let max_context = engine.config().max_seq_len;
        let kv_mode = engine.config().kv_mode;
        let resident_kv_bytes = u64::try_from(engine.resident_kv_bytes()).unwrap_or(u64::MAX);
        let kv_compression_ratio = engine.kv_compression_ratio();
        let initial_stats = engine.stats();

        let (tx, rx) = std_mpsc::channel::<WorkerCommand<B>>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Mutex::new(initial_stats));

        let w_dev = Arc::clone(&dev);
        let w_shutdown = Arc::clone(&shutdown);
        let w_stats = Arc::clone(&stats);
        let handle = thread::Builder::new()
            .name("tensa-blueprint-batch".to_owned())
            .spawn(move || {
                w_dev.with_autoreleasepool(|| {
                    run_batch_worker_loop(engine, encoder, rx, w_shutdown, w_stats, on_metrics);
                });
            })
            .map_err(|e| format!("failed to spawn blueprint batch worker: {e}"))?;

        Ok(Self {
            dev,
            tx: Mutex::new(Some(tx)),
            shutdown,
            stats,
            max_context,
            kv_mode,
            resident_kv_bytes,
            kv_compression_ratio,
            worker: Mutex::new(Some(handle)),
        })
    }

    /// Snapshot of current continuous-batching scheduler statistics.
    #[must_use]
    pub fn stats(&self) -> BlueprintBatchStats {
        *self.stats.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Number of currently active KV slots (`0` when idle or after all requests finish/cancel).
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.stats().active_slots
    }

    /// Effective per-slot context length.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Active KV quantization mode.
    #[must_use]
    pub const fn kv_mode(&self) -> KvQuantMode {
        self.kv_mode
    }

    /// Total resident KV cache bytes across all pre-allocated slots.
    #[must_use]
    pub const fn resident_kv_bytes(&self) -> u64 {
        self.resident_kv_bytes
    }

    /// Realized KV cache compression ratio vs lossless BF16.
    #[must_use]
    pub const fn kv_compression_ratio(&self) -> f64 {
        self.kv_compression_ratio
    }

    fn enqueue(&self, job: BatchJob<B>) -> Result<(), ChatApiError> {
        let guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(ref tx) = *guard else {
            return Err(ChatApiError::internal(
                "blueprint batch worker is shutting down",
            ));
        };
        tx.send(WorkerCommand::Submit(Box::new(job)))
            .map_err(|_| ChatApiError::internal("blueprint batch worker exited unexpectedly"))
    }

    /// Submits a non-streaming generation job and awaits its final result.
    pub async fn submit_oneshot(
        &self,
        prompt: BlueprintBatchPrompt<B>,
        options: BlueprintLmGenerationOptions,
        cancel: Arc<AtomicBool>,
        hold: Option<Box<dyn Send>>,
    ) -> Result<BlueprintLmGenerationResult, ChatApiError> {
        validate_job_inputs(&prompt, &options, self.max_context)?;
        let (rtx, rrx) = oneshot::channel();
        self.enqueue(BatchJob {
            prompt,
            options,
            cancel,
            stream_tx: None,
            result_tx: Some(rtx),
            submitted_at: Instant::now(),
            _hold: hold,
        })?;
        rrx.await
            .map_err(|_| ChatApiError::internal("blueprint batch worker dropped response"))?
    }

    /// Submits a streaming generation job and returns its incremental SSE event receiver.
    pub fn submit_stream(
        &self,
        prompt: BlueprintBatchPrompt<B>,
        options: BlueprintLmGenerationOptions,
        cancel: Arc<AtomicBool>,
        hold: Option<Box<dyn Send>>,
    ) -> Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError> {
        validate_job_inputs(&prompt, &options, self.max_context)?;
        let (stx, srx) = mpsc::channel(STREAM_CHANNEL_CAP);
        self.enqueue(BatchJob {
            prompt,
            options,
            cancel,
            stream_tx: Some(stx),
            result_tx: None,
            submitted_at: Instant::now(),
            _hold: hold,
        })?;
        Ok(srx)
    }
}

impl<B: Backend + 'static> Drop for BlueprintBatchRunner<B> {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(tx) = self
            .tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = tx.send(WorkerCommand::Shutdown);
        }
        if let Some(handle) = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            self.dev.with_autoreleasepool(|| {
                let _ = handle.join();
            });
        }
    }
}

fn validate_job_inputs<B: Backend>(
    prompt: &BlueprintBatchPrompt<B>,
    options: &BlueprintLmGenerationOptions,
    max_context: usize,
) -> Result<(), ChatApiError> {
    let plen = prompt.prompt_tokens().len();
    if plen == 0 {
        return Err(ChatApiError::bad_request("prompt must not be empty"));
    }
    if options.max_tokens == 0 {
        return Err(ChatApiError::bad_request("max_tokens must be >= 1"));
    }
    options
        .sampler
        .validate()
        .map_err(|e| ChatApiError::bad_request(format!("invalid sampling params: {e}")))?;
    if plen > max_context {
        return Err(ChatApiError::bad_request(format!(
            "prompt exceeds context window ({plen} > {max_context})"
        )));
    }
    Ok(())
}

fn run_batch_worker_loop<B: Backend + 'static>(
    mut engine: BlueprintContinuousBatchEngine<B>,
    encoder: BlueprintPromptEncoder,
    rx: std_mpsc::Receiver<WorkerCommand<B>>,
    shutdown: Arc<AtomicBool>,
    stats_out: Arc<Mutex<BlueprintBatchStats>>,
    on_metrics: MetricsHook,
) {
    let tokenizer = Arc::clone(encoder.tokenizer());
    let stop_tokens = encoder.stop_tokens().to_vec();
    let mut live_jobs: HashMap<u64, LiveJobState> = HashMap::new();

    let decode_fn = |ids: &[u32]| {
        tokenizer
            .decode(ids, true)
            .map_err(|e| ChatApiError::internal(format!("token decode failed: {e}")))
    };

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        // Block when idle to avoid spinning; drain all queued commands to coalesce concurrent
        // incoming requests into the same scheduler tick.
        if !engine.has_pending() {
            match rx.recv() {
                Ok(WorkerCommand::Submit(job)) => {
                    admit_job(&mut engine, &mut live_jobs, *job, &stop_tokens);
                }
                Ok(WorkerCommand::Shutdown) | Err(_) => break,
            }
        }
        let mut saw_shutdown = false;
        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                WorkerCommand::Submit(job) => {
                    admit_job(&mut engine, &mut live_jobs, *job, &stop_tokens);
                }
                WorkerCommand::Shutdown => {
                    saw_shutdown = true;
                    break;
                }
            }
        }
        if saw_shutdown || shutdown.load(Ordering::Acquire) {
            break;
        }

        // Proactively cancel any active/queued jobs whose clients disconnected.
        let cancelled_ids: Vec<u64> = live_jobs
            .iter()
            .filter_map(|(&id, j)| j.is_cancelled().then_some(id))
            .collect();
        for id in cancelled_ids {
            let _ = engine.cancel(id);
            if let Some(live) = live_jobs.remove(&id) {
                let elapsed = live.started.elapsed();
                let ttft_ms = live.first_token_at.map_or(0, |t| {
                    u64::try_from(t.duration_since(live.started).as_millis()).unwrap_or(u64::MAX)
                });
                let res = BlueprintLmGenerationResult {
                    text: live.emitted_text.clone(),
                    finish_reason: ChatFinishReason::Cancelled,
                    matched_stop: None,
                    prompt_tokens: 0,
                    cached_prompt_tokens: 0,
                    completion_tokens: live.completion_tokens,
                    ttft_ms,
                    elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                };
                live.finish(res);
            }
        }

        if !engine.has_pending() {
            *stats_out.lock().unwrap_or_else(PoisonError::into_inner) = engine.stats();
            continue;
        }

        let step_res = engine.step_with_callback(|req_id, tok_id| {
            let Some(live) = live_jobs.get_mut(&req_id) else {
                return false;
            };
            if live.is_cancelled() {
                live.cancelled = true;
                return false;
            }
            live.first_token_at.get_or_insert_with(Instant::now);
            if stop_tokens.contains(&tok_id) {
                return true;
            }
            live.completion_tokens = live.completion_tokens.saturating_add(1);
            let piece = match live.decoder.push(tok_id, decode_fn) {
                Ok(p) => p,
                Err(_) => {
                    live.cancelled = true;
                    return false;
                }
            };
            if !piece.is_empty() {
                let (visible, hit_stop) = live.stop_tracker.push(&piece);
                if !live.send_delta(visible) {
                    return false;
                }
                if hit_stop {
                    live.matched_stop = live.stop_tracker.matched_stop().map(str::to_owned);
                    return false;
                }
            }
            true
        });

        match step_res {
            Ok(finished_batch) => {
                for done in finished_batch {
                    let Some(mut live) = live_jobs.remove(&done.request_id) else {
                        continue;
                    };
                    if live.matched_stop.is_none() && !live.cancelled {
                        if let Ok(tail) = live.decoder.flush(decode_fn)
                            && !tail.is_empty()
                        {
                            let (visible, hit_stop) = live.stop_tracker.push(&tail);
                            let _ = live.send_delta(visible);
                            if hit_stop {
                                live.matched_stop =
                                    live.stop_tracker.matched_stop().map(str::to_owned);
                            }
                        }
                        if live.matched_stop.is_none() {
                            let rem = live.stop_tracker.finish();
                            let _ = live.send_delta(rem);
                        }
                    }
                    let elapsed = live.started.elapsed();
                    let ttft_ms = live.first_token_at.map_or(0, |t| {
                        u64::try_from(t.duration_since(live.started).as_millis())
                            .unwrap_or(u64::MAX)
                    });
                    let finish_reason = if live.matched_stop.is_some() {
                        ChatFinishReason::StopSequence
                    } else if live.cancelled
                        || done.finish_reason == BlueprintBatchFinishReason::Cancelled
                    {
                        ChatFinishReason::Cancelled
                    } else if done.finish_reason == BlueprintBatchFinishReason::Stop {
                        ChatFinishReason::Stop
                    } else {
                        ChatFinishReason::Length
                    };
                    let res = BlueprintLmGenerationResult {
                        text: live.emitted_text.clone(),
                        finish_reason,
                        matched_stop: live.matched_stop.clone(),
                        prompt_tokens: done.prompt_tokens,
                        cached_prompt_tokens: done.cached_prompt_tokens,
                        completion_tokens: live.completion_tokens,
                        ttft_ms,
                        elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                    };
                    on_metrics(&res, elapsed);
                    live.finish(res);
                }
            }
            Err(err) => {
                let msg = format!("blueprint continuous batch step failed: {err}");
                let ids: Vec<u64> = live_jobs.keys().copied().collect();
                for id in ids {
                    let _ = engine.cancel(id);
                    if let Some(live) = live_jobs.remove(&id) {
                        live.fail(ChatApiError::internal(msg.clone()));
                    }
                }
            }
        }

        *stats_out.lock().unwrap_or_else(PoisonError::into_inner) = engine.stats();
    }

    // Drain any remaining requests on shutdown.
    for (id, live) in live_jobs.drain() {
        let _ = engine.cancel(id);
        live.fail(ChatApiError::internal("blueprint batch worker shut down"));
    }
    *stats_out.lock().unwrap_or_else(PoisonError::into_inner) = engine.stats();
}

fn admit_job<B: Backend>(
    engine: &mut BlueprintContinuousBatchEngine<B>,
    live_jobs: &mut HashMap<u64, LiveJobState>,
    job: BatchJob<B>,
    stop_tokens: &[u32],
) {
    let BatchJob {
        prompt,
        options,
        cancel,
        stream_tx,
        result_tx,
        submitted_at,
        _hold,
    } = job;
    let live = LiveJobState {
        started: submitted_at,
        first_token_at: None,
        decoder: OwnedIncrementalDecoder::new(),
        stop_tracker: StopSequenceTracker::new(options.stop_sequences),
        emitted_text: String::new(),
        completion_tokens: 0,
        matched_stop: None,
        cancelled: false,
        cancel,
        stream_tx,
        result_tx,
        _hold,
    };
    if live.is_cancelled() {
        let elapsed = live.started.elapsed();
        live.finish(BlueprintLmGenerationResult {
            text: String::new(),
            finish_reason: ChatFinishReason::Cancelled,
            matched_stop: None,
            prompt_tokens: prompt.prompt_tokens().len(),
            cached_prompt_tokens: 0,
            completion_tokens: 0,
            ttft_ms: 0,
            elapsed_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
        });
        return;
    }
    let req = BlueprintBatchRequest {
        prompt,
        max_new_tokens: options.max_tokens,
        sampler: options.sampler,
        stop_token_ids: stop_tokens.to_vec(),
    };
    match engine.submit(req) {
        Ok(id) => {
            live_jobs.insert(id, live);
        }
        Err(err) => {
            live.fail(ChatApiError::bad_request(format!(
                "failed to enqueue request: {err}"
            )));
        }
    }
}

/// Shared continuous-batching runner for multimodal Vision-Language Models (`BlueprintVlm`),
/// encoding images via [`BlueprintVlmModel::prepare_batch_prompt`] (zero-host-bounce GPU-direct
/// visual splices) and scheduling mixed multimodal + text-only requests in one shared batch.
pub struct BlueprintVlmBatchRunner<B: Backend + 'static> {
    model: Arc<BlueprintVlmModel<B>>,
    encoder: BlueprintPromptEncoder,
    vision_start_token: Option<u32>,
    vision_end_token: Option<u32>,
    runner: Arc<BlueprintBatchRunner<B>>,
}

impl<B: Backend + 'static> fmt::Debug for BlueprintVlmBatchRunner<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintVlmBatchRunner")
            .field("model", &self.model)
            .field("runner", &self.runner)
            .finish_non_exhaustive()
    }
}

impl<B: Backend + 'static> BlueprintVlmBatchRunner<B> {
    /// Builds a continuous-batching VLM runner from an initialized [`BlueprintVlmEngine<B>`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on KV slot allocation or worker spawn failure.
    pub fn from_engine(
        engine: BlueprintVlmEngine<B>,
        config: BlueprintBatchConfig,
        on_metrics: MetricsHook,
    ) -> Result<Self, String> {
        let model = Arc::clone(engine.model());
        let encoder = engine.prompt_encoder();
        let (vision_start_token, vision_end_token) = engine.vision_boundary_tokens();
        let decoder = Arc::clone(model.decoder());
        drop(engine);
        let runner = Arc::new(BlueprintBatchRunner::spawn(
            decoder,
            encoder.clone(),
            config,
            on_metrics,
        )?);
        Ok(Self {
            model,
            encoder,
            vision_start_token,
            vision_end_token,
            runner,
        })
    }

    /// Borrows the underlying continuous-batching runner.
    #[must_use]
    pub const fn runner(&self) -> &Arc<BlueprintBatchRunner<B>> {
        &self.runner
    }

    /// Total resident device bytes (vision + projector + decoder weights + all batch KV slots).
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        let w = u64::try_from(self.model.memory_bytes()).unwrap_or(u64::MAX);
        w.saturating_add(self.runner.resident_kv_bytes())
    }

    /// Encodes multimodal chat messages into `(prompt_tokens, decoded_images)`.
    ///
    /// # Errors
    ///
    /// Propagates image validation, decoding, or tokenization errors.
    pub fn encode_chat(
        &self,
        messages: &[BlueprintVlmMessage],
        enable_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<OwnedRgbImage>), ChatApiError> {
        encode_vlm_chat_with_model(
            &self.model,
            &self.encoder,
            self.vision_start_token,
            self.vision_end_token,
            messages,
            enable_thinking,
        )
    }

    /// Prepares a zero-host-bounce [`BlueprintBatchPrompt<B>`] for multimodal chat messages.
    ///
    /// # Errors
    ///
    /// Propagates image decoding, vision encoding, or tokenization errors.
    pub fn prepare_chat_prompt(
        &self,
        messages: &[BlueprintVlmMessage],
        enable_thinking: bool,
    ) -> Result<BlueprintBatchPrompt<B>, ChatApiError> {
        let (tokens, images) = self.encode_chat(messages, enable_thinking)?;
        let raw_refs: Vec<RawImage<'_>> = images.iter().map(OwnedRgbImage::as_raw).collect();
        self.model
            .prepare_batch_prompt(&tokens, &raw_refs)
            .map_err(|e| ChatApiError::internal(format!("blueprint VLM vision encode failed: {e}")))
    }

    /// Encodes a plain text completion prompt into [`BlueprintBatchPrompt::Tokens`].
    ///
    /// # Errors
    ///
    /// Propagates tokenization errors.
    pub fn prepare_text_prompt(
        &self,
        prompt: &str,
    ) -> Result<BlueprintBatchPrompt<B>, ChatApiError> {
        let tokens = self.encoder.encode(prompt)?;
        Ok(BlueprintBatchPrompt::Tokens(tokens))
    }
}
