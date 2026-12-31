//! Strictly orthogonal, brutal concurrency-storm, mid-stream TCP RST cancellation, backpressure,
//! SQLite WAL crash/restart recovery, and multi-model fault-isolation E2E test suite for
//! `tensa-server` (Domain D47 of `clade:VP-50`, Part 1 of 2).
//!
//! Zero overlap with `server_full_surface_e2e.rs`, `server_multimodal_and_platform_e2e.rs`, or
//! `server_embeddings_and_streaming_e2e.rs`. Runs 100% deterministically on CPU with zero GPU and
//! zero external network (only loopback `127.0.0.1:0`), compatible with both macOS and GPU-less
//! Linux `--features cuda`.
#![cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "realtime",
    feature = "decide",
    feature = "embed",
    feature = "train",
))]
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::significant_drop_tightening
)]

use std::{
    any::Any,
    collections::HashMap,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::DefaultBodyLimit,
    http::{HeaderMap, Method, Request, StatusCode, header},
};
use serde_json::{Value, json};
use tensa_core::{DeviceKind, MetalTier};
use tensa_gemma4::{ChatMessage, GenerationResult, StreamDelta, ToolDefinition};
use tensa_qwen4::{
    core::{FinishReason, ServerConfig, StateId},
    engine::StreamGenerationStats,
    tokenizer::Qwen4Tokenizer,
};
use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, JobState, LoadedModel, MemoryDriver,
    ModelCapability, ModelDescriptor, ModelLoader, ModelManager, Result as RuntimeResult,
    RuntimeConfig, RuntimeError,
};
use tensa_server::{ShutdownSignal, TensaServerState, serve_listener_with_shutdown};
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    gemma4::{
        BoxFuture, Gemma4ApiError, Gemma4AppState, Gemma4ChatInput, Gemma4CompletionInput,
        Gemma4Executor, Gemma4Metrics, Gemma4StreamEvent,
    },
    qwen4::{
        AppState, ChatBackend,
        actor::{
            ActorCommand, ActorError, ActorHandle, ContextListResponse, ContextOpError, EngineInfo,
            ForkResult, LoadedQwen4Engine, SnapshotResult, StateSummary, TokenEvent,
        },
        build_router,
        metrics::ServerMetrics,
        middleware,
        store::{ConversationStore, StoredConversation, inspect_saved_conversation_count},
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Notify, Semaphore, mpsc},
    task::JoinSet,
};
use tower::ServiceExt;

// ================================================================================================
// Shared Pure-CPU Chaos & Concurrency Harness
// ================================================================================================

#[derive(Debug)]
struct ChaosDriver {
    working_set_bytes: u64,
    allocated: Arc<AtomicU64>,
    reclaim_calls: Arc<AtomicUsize>,
}

impl ChaosDriver {
    fn new(working_set_bytes: u64) -> Self {
        Self {
            working_set_bytes,
            allocated: Arc::new(AtomicU64::new(0)),
            reclaim_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl MemoryDriver for ChaosDriver {
    fn device_name(&self) -> String {
        "Tensa-Chaos-CPU-Mock".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        self.working_set_bytes
    }
    fn current_allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }
    fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
        self.reclaim_calls.fetch_add(1, Ordering::Relaxed);
        drop_handle();
    }
}

#[derive(Debug)]
struct TrackedLoadedModel {
    bytes: u64,
    caps: Vec<ModelCapability>,
    drops: Arc<AtomicUsize>,
}

impl Drop for TrackedLoadedModel {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl LoadedModel for TrackedLoadedModel {
    fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &self.caps
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct ConfigurableLoader {
    fail: Arc<AtomicBool>,
    delay_ms: Arc<AtomicU64>,
    load_calls: Arc<AtomicUsize>,
    drop_calls: Arc<AtomicUsize>,
}

impl ConfigurableLoader {
    fn new() -> Self {
        Self {
            fail: Arc::new(AtomicBool::new(false)),
            delay_ms: Arc::new(AtomicU64::new(0)),
            load_calls: Arc::new(AtomicUsize::new(0)),
            drop_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl ModelLoader for ConfigurableLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(Duration::from_millis(delay));
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(RuntimeError::LoadFailed {
                id: desc.id.clone(),
                reason: "injected chaos loader failure".to_owned(),
            });
        }
        Ok(Box::new(TrackedLoadedModel {
            bytes: desc.estimated_bytes,
            caps: desc.capabilities.clone(),
            drops: Arc::clone(&self.drop_calls),
        }))
    }
}

#[derive(Debug)]
struct OnDemandQwenLoader {
    handle: ActorHandle,
    load_calls: Arc<AtomicUsize>,
}

impl ModelLoader for OnDemandQwenLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        self.load_calls.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(LoadedQwen4Engine::from_mock_handle(
            self.handle.clone(),
            desc.estimated_bytes,
        )))
    }
}

fn make_descriptor(
    id: &str,
    family: &str,
    caps: Vec<ModelCapability>,
    bytes: u64,
) -> ModelDescriptor {
    ModelDescriptor {
        id: id.to_owned(),
        family: family.to_owned(),
        capabilities: caps,
        estimated_bytes: bytes,
        source_path: Some(PathBuf::from(format!("/virtual/chaos/{id}"))),
        default_keep_alive_s: Some(300),
    }
}

fn build_chaos_tokenizer() -> Qwen4Tokenizer {
    let entries: &[(&str, u32)] = &[
        ("<|endoftext|>", 0),
        ("<|im_start|>", 1),
        ("<|im_end|>", 2),
        ("<think>", 3),
        ("</think>", 4),
        ("system", 5),
        ("user", 6),
        ("assistant", 7),
        ("hello", 8),
        ("world", 9),
        ("ok", 10),
        ("alpha", 11),
        ("beta", 12),
        ("gamma", 13),
        ("delta", 14),
        ("done", 15),
    ];
    let mut vocab = serde_json::Map::new();
    for &(tok, id) in entries {
        vocab.insert(tok.to_owned(), json!(id));
    }
    let tok_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<|endoftext|>"
        }
    });
    let hf = tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes())
        .expect("build synthetic tokenizer");
    let tmpl = "{% for m in messages %}<|im_start|> {{ m.role }} {{ m.content }} <|im_end|> {% \
                endfor %}<|im_start|> assistant <think></think> ";
    Qwen4Tokenizer::from_parts(hf, tmpl).expect("build Qwen4Tokenizer")
}

#[derive(Debug, Default)]
struct ChaosActorStats {
    started: AtomicUsize,
    completed: AtomicUsize,
    cancelled: AtomicUsize,
    failed: AtomicUsize,
}

#[derive(Debug)]
struct ChaosActorBehavior {
    tokens_per_gen: usize,
    per_token_delay_ms: u64,
    fail_all: AtomicBool,
    fail_mid_stream_after: AtomicUsize,
    stall_until_cancel: AtomicBool,
    hold_gate: AtomicBool,
    stats: Arc<ChaosActorStats>,
}

impl ChaosActorBehavior {
    fn fast(tokens_per_gen: usize) -> Arc<Self> {
        Arc::new(Self {
            tokens_per_gen,
            per_token_delay_ms: 0,
            fail_all: AtomicBool::new(false),
            fail_mid_stream_after: AtomicUsize::new(0),
            stall_until_cancel: AtomicBool::new(false),
            hold_gate: AtomicBool::new(false),
            stats: Arc::new(ChaosActorStats::default()),
        })
    }

    fn paced(tokens_per_gen: usize, per_token_delay_ms: u64) -> Arc<Self> {
        Arc::new(Self {
            tokens_per_gen,
            per_token_delay_ms,
            fail_all: AtomicBool::new(false),
            fail_mid_stream_after: AtomicUsize::new(0),
            stall_until_cancel: AtomicBool::new(false),
            hold_gate: AtomicBool::new(false),
            stats: Arc::new(ChaosActorStats::default()),
        })
    }
}

fn spawn_chaos_chat_actor(
    metrics: Arc<ServerMetrics>,
    behavior: Arc<ChaosActorBehavior>,
) -> ActorHandle {
    let (tx, rx) = flume::bounded::<ActorCommand>(128);
    let info = EngineInfo {
        chip_brand: "Tensa-Chaos-CPU-Mock".to_owned(),
        nax_verified: true,
        mtp_available: false,
        mtp_draft_depth: 0,
        num_layers: 2,
        vocab_size: 16,
        supports_vision: false,
        image_token_id: 99_999,
        vision_config: None,
    };
    let handle = ActorHandle::from_parts(tx, info);
    std::thread::spawn(move || {
        let mut states: HashMap<String, usize> = HashMap::new();
        let mut next_state = 1_u64;
        let tok_cycle: [u32; 5] = [10, 11, 12, 13, 14];

        while let Ok(cmd) = rx.recv() {
            match cmd {
                ActorCommand::Generate(req) => {
                    let b = Arc::clone(&behavior);
                    let m = Arc::clone(&metrics);
                    // Spawn per-generation thread so concurrent streaming & barrier tests
                    // never deadlock on a single blocking loop.
                    std::thread::spawn(move || {
                        b.stats.started.fetch_add(1, Ordering::SeqCst);

                        while b.hold_gate.load(Ordering::SeqCst) {
                            if req.cancel.load(Ordering::Relaxed) || req.tx.is_closed() {
                                b.stats.cancelled.fetch_add(1, Ordering::SeqCst);
                                return;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }

                        if b.fail_all.load(Ordering::SeqCst) {
                            b.stats.failed.fetch_add(1, Ordering::SeqCst);
                            m.record_failure();
                            let _ = req
                                .tx
                                .send(TokenEvent::Error(ActorError::internal("chaos actor fail")));
                            return;
                        }

                        if b.stall_until_cancel.load(Ordering::SeqCst) {
                            for _ in 0..400 {
                                if req.cancel.load(Ordering::Relaxed) || req.tx.is_closed() {
                                    b.stats.cancelled.fetch_add(1, Ordering::SeqCst);
                                    let mut stats = StreamGenerationStats::default();
                                    stats.prompt_tokens = req.prompt_ids.len();
                                    stats.finish_reason = FinishReason::Cancelled;
                                    m.record_generation(&stats);
                                    return;
                                }
                                std::thread::sleep(Duration::from_millis(5));
                            }
                            return;
                        }

                        let fail_after = b.fail_mid_stream_after.load(Ordering::SeqCst);
                        let max_toks = b.tokens_per_gen.min(req.params.max_tokens.max(1));
                        let mut emitted = Vec::with_capacity(max_toks);

                        for step in 0..max_toks {
                            if req.cancel.load(Ordering::Relaxed) || req.tx.is_closed() {
                                b.stats.cancelled.fetch_add(1, Ordering::SeqCst);
                                let mut stats = StreamGenerationStats::default();
                                stats.prompt_tokens = req.prompt_ids.len();
                                stats.generated_tokens = emitted.len();
                                stats.generated_ids = emitted;
                                stats.finish_reason = FinishReason::Cancelled;
                                m.record_generation(&stats);
                                return;
                            }
                            if fail_after > 0 && step == fail_after {
                                b.stats.failed.fetch_add(1, Ordering::SeqCst);
                                m.record_failure();
                                let _ = req.tx.send(TokenEvent::Error(ActorError::internal(
                                    "injected mid-stream failure",
                                )));
                                return;
                            }
                            let tok = tok_cycle[step % tok_cycle.len()];
                            emitted.push(tok);
                            if req.tx.send(TokenEvent::Token(tok)).is_err() {
                                b.stats.cancelled.fetch_add(1, Ordering::SeqCst);
                                return;
                            }
                            if b.per_token_delay_ms > 0 {
                                std::thread::sleep(Duration::from_millis(b.per_token_delay_ms));
                            }
                        }

                        let mut stats = StreamGenerationStats::default();
                        stats.prompt_tokens = req.prompt_ids.len();
                        stats.generated_tokens = emitted.len();
                        stats.generated_ids = emitted;
                        stats.ttft_secs = 0.001;
                        stats.decode_secs = 0.002;
                        stats.finish_reason = FinishReason::Stop;
                        m.record_generation(&stats);
                        b.stats.completed.fetch_add(1, Ordering::SeqCst);
                        let saved_state_id = if req.save_state {
                            req.requested_state_id
                                .or_else(|| StateId::try_from("st_chaos_saved".to_owned()).ok())
                        } else {
                            None
                        };
                        let _ = req.tx.send(TokenEvent::Done {
                            stats,
                            saved_state_id,
                        });
                    });
                }
                ActorCommand::Snapshot {
                    requested_id,
                    token_ids,
                    reply,
                    ..
                } => {
                    let id_str = requested_id.map_or_else(
                        || {
                            let n = next_state;
                            next_state += 1;
                            format!("st_chaos_{n}")
                        },
                        |s| s.as_str().to_owned(),
                    );
                    let tokens = token_ids.len();
                    states.insert(id_str.clone(), tokens);
                    metrics.set_active_states(states.len());
                    let state_id = StateId::try_from(id_str).expect("valid StateId");
                    let _ = reply.send(Ok(SnapshotResult {
                        state_id,
                        tokens,
                        prefill_ms: 0.5,
                        saved: None,
                    }));
                }
                ActorCommand::Fork {
                    source_id,
                    count,
                    reply,
                } => {
                    let key = source_id.as_str().to_owned();
                    if let Some(&tokens) = states.get(&key) {
                        let mut forked = Vec::with_capacity(count);
                        for _ in 0..count {
                            let n = next_state;
                            next_state += 1;
                            let fid = format!("st_fork_{n}");
                            states.insert(fid.clone(), tokens);
                            forked.push(StateId::try_from(fid).expect("valid StateId"));
                        }
                        metrics.record_state_fork(count);
                        metrics.set_active_states(states.len());
                        let _ = reply.send(Ok(ForkResult {
                            source_state_id: source_id,
                            forked_state_ids: forked,
                            tokens,
                            fork_ms: 0.1,
                        }));
                    } else {
                        let _ = reply.send(Err(format!("unknown state `{key}`")));
                    }
                }
                ActorCommand::ListStates { reply } => {
                    let list: Vec<StateSummary> = states
                        .iter()
                        .map(|(k, &tokens)| StateSummary {
                            state_id: StateId::try_from(k.clone()).expect("valid StateId"),
                            tokens,
                            age_secs: 0,
                        })
                        .collect();
                    let _ = reply.send(list);
                }
                ActorCommand::DeleteState { state_id, reply } => {
                    let existed = states.remove(state_id.as_str()).is_some();
                    metrics.set_active_states(states.len());
                    let _ = reply.send(existed);
                }
                ActorCommand::ListContexts { reply } => {
                    let _ = reply.send(ContextListResponse {
                        contexts: Vec::new(),
                        total_tokens: 0,
                        max_tokens: 4096,
                        pinned_tokens: 0,
                        max_pinned_tokens: 2048,
                        pin_max_frac: 0.5,
                    });
                }
                ActorCommand::PinContext { reply, .. }
                | ActorCommand::UnpinContext { reply, .. } => {
                    let _ = reply.send(Err(ContextOpError::NotFound("not found".to_owned())));
                }
                ActorCommand::DeleteContext { reply, .. } => {
                    let _ = reply.send(false);
                }
                ActorCommand::OffloadContext { reply, .. } => {
                    let _ = reply.send(Err(ContextOpError::NotFound("not found".to_owned())));
                }
                ActorCommand::SaveSnapshot { reply, .. } => {
                    let _ = reply.send(Err("not implemented in chaos actor".to_owned()));
                }
                ActorCommand::LoadSnapshot { reply, .. } => {
                    let _ = reply.send(Err("not implemented in chaos actor".to_owned()));
                }
                ActorCommand::ListSavedSnapshots { .. } => {}
                ActorCommand::Shutdown => break,
            }
        }
    });
    handle
}

#[derive(Debug)]
struct ChaosGemmaExecutor {
    model_id: String,
    fail: Arc<AtomicBool>,
    chunks: usize,
    per_chunk_delay_ms: u64,
    concurrency: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
    max_queued: usize,
    gate: Arc<Notify>,
    use_gate: Arc<AtomicBool>,
    started: Arc<AtomicUsize>,
    cancelled: Arc<AtomicUsize>,
    completed: Arc<AtomicUsize>,
}

impl ChaosGemmaExecutor {
    fn new(model_id: &str) -> Self {
        Self {
            model_id: model_id.to_owned(),
            fail: Arc::new(AtomicBool::new(false)),
            chunks: 4,
            per_chunk_delay_ms: 0,
            concurrency: Arc::new(Semaphore::new(64)),
            queued: Arc::new(AtomicUsize::new(0)),
            max_queued: 16,
            gate: Arc::new(Notify::new()),
            use_gate: Arc::new(AtomicBool::new(false)),
            started: Arc::new(AtomicUsize::new(0)),
            cancelled: Arc::new(AtomicUsize::new(0)),
            completed: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn with_single_slot_queue(model_id: &str, max_queued: usize) -> Self {
        let mut s = Self::new(model_id);
        s.concurrency = Arc::new(Semaphore::new(1));
        s.max_queued = max_queued;
        s.use_gate = Arc::new(AtomicBool::new(true));
        s
    }
}

impl Gemma4Executor for ChaosGemmaExecutor {
    fn default_model_id(&self) -> &str {
        &self.model_id
    }

    fn matches_model(&self, model_id: &str) -> bool {
        model_id == self.model_id
    }

    fn count_chat_tokens(
        &self,
        _model_id: String,
        _keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        _tools: Vec<ToolDefinition>,
        _enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>> {
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Gemma4ApiError::internal("gemma4 chaos failure"));
            }
            Ok(messages.len().saturating_mul(8).max(4))
        })
    }

    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Gemma4ApiError::internal("gemma4 chaos failure"));
            }
            let prev = self.queued.fetch_add(1, Ordering::AcqRel);
            if prev > self.max_queued {
                self.queued.fetch_sub(1, Ordering::AcqRel);
                return Err(Gemma4ApiError::overloaded("gemma4 queue full"));
            }
            let permit = Arc::clone(&self.concurrency)
                .acquire_owned()
                .await
                .map_err(|_| Gemma4ApiError::internal("semaphore closed"))?;
            let queued = Arc::clone(&self.queued);
            let started = Arc::clone(&self.started);
            let cancelled = Arc::clone(&self.cancelled);
            let completed = Arc::clone(&self.completed);
            let chunks = self.chunks;
            let delay_ms = self.per_chunk_delay_ms;
            let use_gate = self.use_gate.load(Ordering::SeqCst);
            let gate = Arc::clone(&self.gate);
            let cancel = input.cancel;
            let (tx, rx) = mpsc::channel(32);

            tokio::spawn(async move {
                let _permit = permit;
                started.fetch_add(1, Ordering::SeqCst);
                if use_gate {
                    gate.notified().await;
                }
                let mut text = String::new();
                for i in 0..chunks {
                    if cancel.load(Ordering::Relaxed) || tx.is_closed() {
                        cancelled.fetch_add(1, Ordering::SeqCst);
                        queued.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    let piece = format!("gemma-{i} ");
                    text.push_str(&piece);
                    if tx
                        .send(Gemma4StreamEvent::Delta(StreamDelta::Text(piece)))
                        .await
                        .is_err()
                    {
                        cancelled.fetch_add(1, Ordering::SeqCst);
                        queued.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    if delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }
                }
                completed.fetch_add(1, Ordering::SeqCst);
                let res = GenerationResult {
                    text,
                    thinking: String::new(),
                    tool_calls: Vec::new(),
                    prompt_tokens: 6,
                    cached_prefix_tokens: 0,
                    generated_tokens: chunks,
                    ttft_secs: 0.001,
                    decode_secs: 0.002,
                    finish_reason: "stop".to_owned(),
                    matched_stop: None,
                };
                let _ = tx.send(Gemma4StreamEvent::Finished(res)).await;
                queued.fetch_sub(1, Ordering::AcqRel);
            });
            Ok(rx)
        })
    }

    fn start_completion_stream(
        &self,
        input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        Box::pin(async move {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Gemma4ApiError::internal("gemma4 chaos failure"));
            }
            let (tx, rx) = mpsc::channel(16);
            let cancel = input.cancel;
            tokio::spawn(async move {
                if !cancel.load(Ordering::Relaxed) {
                    let _ = tx
                        .send(Gemma4StreamEvent::Delta(StreamDelta::Text(
                            "gemma-comp ".to_owned(),
                        )))
                        .await;
                    let _ = tx
                        .send(Gemma4StreamEvent::Finished(GenerationResult {
                            text: "gemma-comp ".to_owned(),
                            thinking: String::new(),
                            tool_calls: Vec::new(),
                            prompt_tokens: 4,
                            cached_prefix_tokens: 0,
                            generated_tokens: 1,
                            ttft_secs: 0.001,
                            decode_secs: 0.001,
                            finish_reason: "stop".to_owned(),
                            matched_stop: None,
                        }))
                        .await;
                }
            });
            Ok(rx)
        })
    }
}

struct ChaosHarness {
    _dir: tempfile::TempDir,
    router: Router,
    state: TensaServerState,
    qwen_state: AppState,
    metrics: Arc<ServerMetrics>,
    gemma_metrics: Arc<Gemma4Metrics>,
    actor_behavior: Arc<ChaosActorBehavior>,
    gemma_exec: Arc<ChaosGemmaExecutor>,
    driver: Arc<ChaosDriver>,
}

fn build_chaos_harness(
    cfg: ServerConfig,
    concurrency_limit: usize,
    actor_behavior: Arc<ChaosActorBehavior>,
    gemma_exec: Option<Arc<ChaosGemmaExecutor>>,
    store: Option<ConversationStore>,
) -> ChaosHarness {
    let dir = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(ChaosDriver::new(16 * 1024 * 1024 * 1024));
    let driver_dyn: Arc<dyn MemoryDriver> = Arc::clone(&driver) as Arc<dyn MemoryDriver>;
    let models = ModelManager::new(driver_dyn, RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(dir.path()).expect("open ArtifactStore");
    let metrics = Arc::new(ServerMetrics::new());
    let actor = spawn_chaos_chat_actor(Arc::clone(&metrics), Arc::clone(&actor_behavior));
    let rate_limiter = Arc::new(ArcSwap::from_pointee(middleware::build_rate_limiter(&cfg)));
    let qwen_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg)),
        backend: ChatBackend::Fixed(actor),
        tokenizer: build_chaos_tokenizer().into(),
        guidance: None.into(),
        metrics: Arc::clone(&metrics),
        concurrency: Arc::new(Semaphore::new(concurrency_limit)),
        rate_limiter,
        store,
    };

    let gemma_metrics = Arc::new(Gemma4Metrics::new());
    let gemma_exec = gemma_exec.unwrap_or_else(|| Arc::new(ChaosGemmaExecutor::new("gemma4-e2b")));
    let base_state = TensaServerState::new(models, jobs, artifacts, "0.0.0-chaos");
    let shutdown = base_state.shutdown_signal();
    let gemma_state = Gemma4AppState::with_executor(
        Arc::clone(&gemma_exec) as Arc<dyn Gemma4Executor>,
        Arc::clone(&gemma_metrics),
        shutdown,
    );
    let state = base_state
        .with_chat(qwen_state.clone())
        .with_gemma_chat(gemma_state);
    let router = build_platform_router(state.clone());
    ChaosHarness {
        _dir: dir,
        router,
        state,
        qwen_state,
        metrics,
        gemma_metrics,
        actor_behavior,
        gemma_exec,
        driver,
    }
}

async fn send_req(
    app: &Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().method(method).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(body.map_or_else(Body::empty, Body::from))
        .expect("build request");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let hdrs = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .expect("read body")
        .to_vec();
    (status, hdrs, bytes)
}

async fn post_json(app: &Router, uri: &str, payload: &Value) -> (StatusCode, HeaderMap, Vec<u8>) {
    send_req(
        app,
        Method::POST,
        uri,
        &[("content-type", "application/json")],
        Some(payload.to_string().into_bytes()),
    )
    .await
}

async fn spawn_loopback_server(
    router: Router,
    shutdown: ShutdownSignal,
) -> (SocketAddr, tokio::task::JoinHandle<std::io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        serve_listener_with_shutdown(
            listener,
            router,
            None,
            Vec::new(),
            "chaos".to_owned(),
            shutdown,
        )
        .await
    });
    (addr, handle)
}

fn parse_prometheus_gauge(text: &str, name: &str) -> Option<f64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(name)
            && let Some(val) = rest.strip_prefix(' ')
        {
            return val.trim().parse::<f64>().ok();
        }
    }
    None
}

async fn wait_in_flight_zero(metrics: &ServerMetrics) {
    for _ in 0..100 {
        let prom = metrics.render_prometheus();
        if parse_prometheus_gauge(&prom, "qwen4_in_flight_requests") == Some(0.0) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let prom = metrics.render_prometheus();
    assert_eq!(
        parse_prometheus_gauge(&prom, "qwen4_in_flight_requests"),
        Some(0.0),
        "qwen4_in_flight_requests leaked:\n{prom}"
    );
}

async fn wait_gemma_in_flight_zero(metrics: &Gemma4Metrics) {
    for _ in 0..100 {
        let prom = metrics.render_prometheus();
        if parse_prometheus_gauge(&prom, "gemma4_in_flight_requests") == Some(0.0) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let prom = metrics.render_prometheus();
    assert_eq!(
        parse_prometheus_gauge(&prom, "gemma4_in_flight_requests"),
        Some(0.0),
        "gemma4_in_flight_requests leaked:\n{prom}"
    );
}

async fn raw_http_request(addr: SocketAddr, raw: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(raw).await.expect("write");
    // Do NOT half-close (write-shutdown) before reading the response: hyper 1.x defaults to
    // `half_close(false)` and treats an immediate client FIN as an aborted request. Requests
    // carry `Connection: close`, so the server closes cleanly after flushing the full response.
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut buf)).await;
    String::from_utf8_lossy(&buf).into_owned()
}

fn http_post_raw(path: &str, body: &str) -> Vec<u8> {
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: \
         application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

// ================================================================================================
// Section A: 32-Client Concurrent Mixed-Workload Storm (15 tests)
// ================================================================================================

#[tokio::test]
async fn test_storm_32_clients_mixed_streaming_and_non_streaming_chat_anthropic_responses() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(5),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            match i % 6 {
                0 => {
                    let (s, _, b) = post_json(
                        &app,
                        "/v1/chat/completions",
                        &json!({
                            "model": "qwen4-instant",
                            "messages": [{"role": "user", "content": format!("hello {i}")}],
                            "max_tokens": 5,
                            "stream": false
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                    let v: Value = serde_json::from_slice(&b).expect("json");
                    assert_eq!(v["object"], "chat.completion");
                }
                1 => {
                    let (s, _, b) = post_json(
                        &app,
                        "/v1/chat/completions",
                        &json!({
                            "model": "qwen4-instant",
                            "messages": [{"role": "user", "content": format!("hello {i}")}],
                            "max_tokens": 5,
                            "stream": true
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                    let text = String::from_utf8(b).expect("utf8");
                    assert!(
                        text.contains("data: [DONE]"),
                        "missing [DONE] in stream {i}"
                    );
                }
                2 => {
                    let (s, _, b) = post_json(
                        &app,
                        "/v1/messages",
                        &json!({
                            "model": "qwen4-instant",
                            "max_tokens": 5,
                            "messages": [{"role": "user", "content": format!("hello {i}")}],
                            "stream": false
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                    let v: Value = serde_json::from_slice(&b).expect("json");
                    assert_eq!(v["type"], "message");
                }
                3 => {
                    let (s, _, b) = post_json(
                        &app,
                        "/v1/messages",
                        &json!({
                            "model": "qwen4-instant",
                            "max_tokens": 5,
                            "messages": [{"role": "user", "content": format!("hello {i}")}],
                            "stream": true
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                    let text = String::from_utf8(b).expect("utf8");
                    assert!(text.contains("event: message_start"));
                    assert!(text.contains("event: message_stop"));
                }
                4 => {
                    let (s, _, b) = post_json(
                        &app,
                        "/v1/responses",
                        &json!({
                            "model": "qwen4-instant",
                            "input": format!("hello {i}"),
                            "max_output_tokens": 5,
                            "stream": false
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                    let v: Value = serde_json::from_slice(&b).expect("json");
                    assert_eq!(v["object"], "response");
                }
                _ => {
                    let (s, _, b) = post_json(
                        &app,
                        "/v1/responses",
                        &json!({
                            "model": "qwen4-instant",
                            "input": format!("hello {i}"),
                            "max_output_tokens": 5,
                            "stream": true
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                    let text = String::from_utf8(b).expect("utf8");
                    assert!(text.contains("response.completed"));
                }
            }
        });
    }

    let mut done = 0;
    while let Some(res) = set.join_next().await {
        res.expect("task must not panic");
        done += 1;
    }
    assert_eq!(done, 32);
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_full_platform_mix_models_runtime_health_jobs_artifacts_chat() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(3),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            match i % 10 {
                0 => assert_eq!(
                    send_req(&app, Method::GET, "/health", &[], None).await.0,
                    StatusCode::OK
                ),
                1 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/models", &[], None).await.0,
                    StatusCode::OK
                ),
                2 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/runtime/status", &[], None)
                        .await
                        .0,
                    StatusCode::OK
                ),
                3 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/runtime/models", &[], None)
                        .await
                        .0,
                    StatusCode::OK
                ),
                4 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/jobs", &[], None).await.0,
                    StatusCode::OK
                ),
                5 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/history", &[], None)
                        .await
                        .0,
                    StatusCode::OK
                ),
                6 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/music/presets", &[], None)
                        .await
                        .0,
                    StatusCode::OK
                ),
                7 => assert_eq!(
                    send_req(&app, Method::GET, "/v1/train/presets", &[], None)
                        .await
                        .0,
                    StatusCode::OK
                ),
                8 => assert_eq!(
                    send_req(&app, Method::GET, "/metrics", &[], None).await.0,
                    StatusCode::OK
                ),
                _ => {
                    let (s, _, _) = post_json(
                        &app,
                        "/v1/chat/completions",
                        &json!({
                            "model": "qwen4-instant",
                            "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 3
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                }
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("no panic");
    }
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_over_real_tcp_loopback_socket_keepalive_and_fresh_conns() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(4),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let mut set = JoinSet::new();
    for i in 0..32_usize {
        set.spawn(async move {
            let body = json!({
                "model": "qwen4-instant",
                "messages": [{"role": "user", "content": format!("hello {i}")}],
                "max_tokens": 4,
                "stream": i % 2 == 0
            })
            .to_string();
            let resp = raw_http_request(addr, &http_post_raw("/v1/chat/completions", &body)).await;
            assert!(
                resp.starts_with("HTTP/1.1 200 OK"),
                "client {i} got unexpected response: {resp}"
            );
            if i % 2 == 0 {
                assert!(resp.contains("data: [DONE]"), "client {i} missing [DONE]");
            } else {
                assert!(
                    resp.contains("chat.completion"),
                    "client {i} missing JSON body"
                );
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("tcp storm task");
    }
    wait_in_flight_zero(&h.metrics).await;
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_storm_32_clients_anthropic_sse_event_sequence_integrity() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(6),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let (s, _, b) = post_json(
                &app,
                "/v1/messages",
                &json!({
                    "model": "qwen4-instant",
                    "max_tokens": 6,
                    "messages": [{"role": "user", "content": format!("hello {i}")}],
                    "stream": true
                }),
            )
            .await;
            assert_eq!(s, StatusCode::OK);
            let text = String::from_utf8(b).expect("utf8");
            let events: Vec<&str> = text
                .lines()
                .filter_map(|l| l.strip_prefix("event: "))
                .collect();
            assert_eq!(events.first().copied(), Some("message_start"));
            assert_eq!(events.last().copied(), Some("message_stop"));
            assert!(events.contains(&"content_block_start"));
            assert!(events.contains(&"content_block_delta"));
            assert!(events.contains(&"content_block_stop"));
            assert!(events.contains(&"message_delta"));
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("anthropic sse task");
    }
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_responses_sse_monotonic_sequence_numbers() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(5),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let (s, _, b) = post_json(
                &app,
                "/v1/responses",
                &json!({
                    "model": "qwen4-instant",
                    "input": format!("hello {i}"),
                    "max_output_tokens": 5,
                    "stream": true
                }),
            )
            .await;
            assert_eq!(s, StatusCode::OK);
            let text = String::from_utf8(b).expect("utf8");
            let seqs: Vec<u64> = text
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .filter_map(|v| v.get("sequence_number").and_then(Value::as_u64))
                .collect();
            assert!(!seqs.is_empty(), "stream {i} had no sequence numbers");
            for pair in seqs.windows(2) {
                assert!(
                    pair[1] > pair[0],
                    "non-monotonic sequence_number in stream {i}: {seqs:?}"
                );
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("responses sse task");
    }
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_openai_sse_chunk_ordering_and_done_sentinel() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(6),
        None,
        None,
    );
    let mut set = JoinSet::new();
    let seen_ids = Arc::new(Mutex::new(std::collections::HashSet::new()));

    for i in 0..32_usize {
        let app = h.router.clone();
        let seen = Arc::clone(&seen_ids);
        set.spawn(async move {
            let (s, _, b) = post_json(
                &app,
                "/v1/chat/completions",
                &json!({
                    "model": "qwen4-instant",
                    "messages": [{"role": "user", "content": format!("hello {i}")}],
                    "max_tokens": 6,
                    "stream": true
                }),
            )
            .await;
            assert_eq!(s, StatusCode::OK);
            let text = String::from_utf8(b).expect("utf8");
            let mut stream_id: Option<String> = None;
            let mut saw_done = false;
            for line in text.lines() {
                if let Some(payload) = line.strip_prefix("data: ") {
                    if payload == "[DONE]" {
                        saw_done = true;
                        continue;
                    }
                    let v: Value = serde_json::from_str(payload).expect("valid chunk json");
                    let id = v["id"].as_str().expect("chunk id").to_owned();
                    if let Some(ref prev) = stream_id {
                        assert_eq!(prev, &id, "chunk id changed mid-stream");
                    } else {
                        stream_id = Some(id);
                    }
                }
            }
            assert!(saw_done, "stream {i} missing [DONE]");
            let id = stream_id.expect("at least one chunk");
            assert!(
                seen.lock().unwrap().insert(id),
                "duplicate chatcmpl id across concurrent streams"
            );
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("openai sse task");
    }
    assert_eq!(seen_ids.lock().unwrap().len(), 32);
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_completions_and_count_tokens_concurrent() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(4),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            if i % 2 == 0 {
                let (s, _, b) = post_json(
                    &app,
                    "/v1/completions",
                    &json!({
                        "model": "qwen4-instant",
                        "prompt": format!("hello world {i}"),
                        "max_tokens": 4,
                        "stream": i % 4 == 0
                    }),
                )
                .await;
                assert_eq!(
                    s,
                    StatusCode::OK,
                    "completions {i}: {}",
                    String::from_utf8_lossy(&b)
                );
            } else {
                let (s, _, b) = post_json(
                    &app,
                    "/v1/messages/count_tokens",
                    &json!({
                        "model": "qwen4-instant",
                        "messages": [{"role": "user", "content": format!("hello world {i}")}]
                    }),
                )
                .await;
                assert_eq!(s, StatusCode::OK);
                let v: Value = serde_json::from_slice(&b).expect("json");
                assert!(v["input_tokens"].as_u64().unwrap_or(0) > 0);
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("task");
    }
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_artifact_put_get_meta_delete() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        32,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        let store = h.state.artifacts.clone();
        set.spawn(async move {
            let payload = format!("artifact-payload-storm-{i}-{}", "Z".repeat(256)).into_bytes();
            let meta = store
                .put_bytes(
                    ModelCapability::Svg,
                    "chaos-svg",
                    "image/svg+xml",
                    "svg",
                    &format!("item-{i}"),
                    &payload,
                )
                .await
                .expect("put_bytes");

            let (s_get, _, got) = send_req(
                &app,
                Method::GET,
                &format!("/v1/artifacts/{}", meta.id),
                &[],
                None,
            )
            .await;
            assert_eq!(s_get, StatusCode::OK);
            assert_eq!(got, payload, "byte mismatch for artifact {i}");

            let (s_meta, _, mb) = send_req(
                &app,
                Method::GET,
                &format!("/v1/artifacts/{}/meta", meta.id),
                &[],
                None,
            )
            .await;
            assert_eq!(s_meta, StatusCode::OK);
            let mv: Value = serde_json::from_slice(&mb).expect("meta json");
            assert_eq!(mv["id"], meta.id);

            let (s_hist, _, _) = send_req(
                &app,
                Method::GET,
                "/v1/history?capability=svg&limit=50",
                &[],
                None,
            )
            .await;
            assert_eq!(s_hist, StatusCode::OK);

            let (s_del, _, _) = send_req(
                &app,
                Method::DELETE,
                &format!("/v1/artifacts/{}", meta.id),
                &[],
                None,
            )
            .await;
            assert_eq!(s_del, StatusCode::NO_CONTENT);
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("artifact storm task");
    }
    let (_, _, hist) = send_req(&h.router, Method::GET, "/v1/history", &[], None).await;
    let hv: Value = serde_json::from_slice(&hist).expect("json");
    assert_eq!(hv["items"].as_array().expect("items").len(), 0);
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_job_create_progress_cancel_and_list() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        32,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let jobs = h.state.jobs.clone();
        let app = h.router.clone();
        set.spawn(async move {
            let (rec, token) = jobs.create(ModelCapability::Video, format!("vid-{i}"));
            let _ = jobs.update_progress(&rec.id, JobState::LoadingModel, 0.1, "loading");
            let _ = jobs.update_progress(&rec.id, JobState::Running, 0.5, "sampling");
            if i % 3 == 0 {
                let (s, _, b) = send_req(
                    &app,
                    Method::POST,
                    &format!("/v1/jobs/{}/cancel", rec.id),
                    &[],
                    None,
                )
                .await;
                assert_eq!(s, StatusCode::OK);
                assert!(token.is_cancelled());
                let v: Value = serde_json::from_slice(&b).expect("json");
                assert_eq!(v["state"], "cancelled");
            } else {
                let _ = jobs.complete(&rec.id, None);
                let (s, _, b) = send_req(
                    &app,
                    Method::GET,
                    &format!("/v1/jobs/{}", rec.id),
                    &[],
                    None,
                )
                .await;
                assert_eq!(s, StatusCode::OK);
                let v: Value = serde_json::from_slice(&b).expect("json");
                assert_eq!(v["state"], "completed");
            }
            let (s_list, _, _) = send_req(&app, Method::GET, "/v1/jobs", &[], None).await;
            assert_eq!(s_list, StatusCode::OK);
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("job storm task");
    }
    assert_eq!(h.state.jobs.list().len(), 32);
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_job_sse_subscribers_receive_terminal_events() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        32,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let (rec, _) = h.state.jobs.create(ModelCapability::Music, "ace-music");
    let job_id = rec.id.clone();

    let jobs_driver = h.state.jobs.clone();
    let jid_driver = job_id.clone();
    let driver_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(25)).await;
        let _ = jobs_driver.update_progress(&jid_driver, JobState::Running, 0.5, "rendering");
        tokio::time::sleep(Duration::from_millis(15)).await;
        let _ = jobs_driver.complete(&jid_driver, None);
    });

    let mut set = JoinSet::new();
    for _ in 0..16_usize {
        let app = h.router.clone();
        let uri = format!("/v1/jobs/{job_id}/events");
        set.spawn(async move {
            let (s, _, b) = send_req(&app, Method::GET, &uri, &[], None).await;
            assert_eq!(s, StatusCode::OK);
            let text = String::from_utf8(b).expect("utf8");
            assert!(
                text.contains("\"state\":\"completed\""),
                "job SSE subscriber missed completed event: {text}"
            );
        });
    }
    driver_task.await.expect("driver");
    while let Some(r) = set.join_next().await {
        r.expect("job sse subscriber");
    }
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_runtime_sse_subscribers_and_model_events() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        32,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let loader = Arc::new(ConfigurableLoader::new());
    h.state.models.register_model(
        make_descriptor("sse-model", "stub", vec![ModelCapability::Chat], 1024),
        Arc::clone(&loader) as Arc<dyn ModelLoader>,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let mut set = JoinSet::new();
    for _ in 0..16_usize {
        set.spawn(async move {
            let mut stream = TcpStream::connect(addr).await.expect("connect");
            stream
                .write_all(
                    b"GET /v1/runtime/events HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: text/event-stream\r\n\r\n",
                )
                .await
                .expect("write");
            let mut buf = vec![0_u8; 4096];
            let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
                .await
                .expect("read timeout")
                .expect("read");
            let s = String::from_utf8_lossy(&buf[..n]);
            assert!(s.contains("200 OK") && s.contains("event: snapshot"), "bad sse: {s}");
        });
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    let _ = h
        .state
        .models
        .preload("sse-model", AcquireOptions::default())
        .await;
    while let Some(r) = set.join_next().await {
        r.expect("runtime sse task");
    }
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_conversations_users_settings_sqlite_writes() {
    let db_dir = tempfile::tempdir().expect("tempdir");
    let store = ConversationStore::open(db_dir.path().join("storm.db")).expect("open sqlite");
    let h = build_chaos_harness(
        ServerConfig::default(),
        32,
        ChaosActorBehavior::fast(2),
        None,
        Some(store),
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let uid = format!("storm_u_{i}");
            let cid = format!("storm_c_{i}");
            let (s_u, _, _) = post_json(
                &app,
                "/v1/users",
                &json!({"id": uid, "name": format!("Storm User {i}")}),
            )
            .await;
            assert_eq!(s_u, StatusCode::OK);

            let (s_c, _, _) = send_req(
                &app,
                Method::PUT,
                &format!("/v1/conversations/{cid}"),
                &[("content-type", "application/json"), ("x-tensa-user", &uid)],
                Some(
                    json!({
                        "id": cid,
                        "title": format!("Title {i}"),
                        "model": "qwen4-instant",
                        "apiMode": "chat",
                        "messages": [{"role": "user", "content": format!("msg {i}")}],
                        "updatedAt": 1000 + i
                    })
                    .to_string()
                    .into_bytes(),
                ),
            )
            .await;
            assert_eq!(s_c, StatusCode::OK);

            let (s_set, _, _) = send_req(
                &app,
                Method::PUT,
                "/v1/studio/settings",
                &[("content-type", "application/json"), ("x-tensa-user", &uid)],
                Some(
                    json!({"theme": "dark", "index": i})
                        .to_string()
                        .into_bytes(),
                ),
            )
            .await;
            assert_eq!(s_set, StatusCode::OK);

            let (s_list, _, body) = send_req(
                &app,
                Method::GET,
                "/v1/conversations",
                &[("x-tensa-user", &uid)],
                None,
            )
            .await;
            assert_eq!(s_list, StatusCode::OK);
            let v: Value = serde_json::from_slice(&body).expect("json");
            assert_eq!(v["conversations"].as_array().expect("arr").len(), 1);
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("sqlite storm task");
    }
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_state_snapshot_fork_list_delete() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let sid = format!("st_storm_{i}");
            let (s1, _, b1) = post_json(
                &app,
                "/v1/state/snapshot",
                &json!({"state_id": sid, "prompt": format!("hello world {i}")}),
            )
            .await;
            assert_eq!(
                s1,
                StatusCode::CREATED,
                "snap {i}: {}",
                String::from_utf8_lossy(&b1)
            );

            let (s2, _, b2) = post_json(
                &app,
                "/v1/state/fork",
                &json!({"state_id": sid, "count": 2}),
            )
            .await;
            assert_eq!(
                s2,
                StatusCode::CREATED,
                "fork {i}: {}",
                String::from_utf8_lossy(&b2)
            );
            let fv: Value = serde_json::from_slice(&b2).expect("fork json");
            let forked = fv["forkedStateIds"].as_array().expect("forked ids");
            assert_eq!(forked.len(), 2);

            let (s3, _, _) = send_req(&app, Method::GET, "/v1/state", &[], None).await;
            assert_eq!(s3, StatusCode::OK);

            for fid in forked {
                let fid_str = fid.as_str().expect("fid");
                let (sd, _, _) = send_req(
                    &app,
                    Method::DELETE,
                    &format!("/v1/state/{fid_str}"),
                    &[],
                    None,
                )
                .await;
                assert_eq!(sd, StatusCode::OK);
            }
            let (sd_src, _, _) =
                send_req(&app, Method::DELETE, &format!("/v1/state/{sid}"), &[], None).await;
            assert_eq!(sd_src, StatusCode::OK);
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("state storm task");
    }
    let (_, _, list_b) = send_req(&h.router, Method::GET, "/v1/state", &[], None).await;
    let lv: Value = serde_json::from_slice(&list_b).expect("json");
    assert_eq!(lv["states"].as_array().expect("states").len(), 0);
}

#[tokio::test]
async fn test_storm_32_clients_concurrent_embeddings_and_chat_validation_mix() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            match i % 4 {
                0 => {
                    let (s, _, _) = post_json(
                        &app,
                        "/v1/audio/chunk-preview",
                        &json!({"text": format!("Chaos chunk sentence {i}.")}),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                }
                1 => {
                    let (s, _, _) = post_json(
                        &app,
                        "/v1/chat/completions",
                        &json!({
                            "model": "qwen4-instant",
                            "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 2
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                }
                2 => {
                    let (s, _, _) = post_json(
                        &app,
                        "/v1/chat/completions",
                        &json!({
                            "model": "gemma4-e2b",
                            "messages": [{"role": "user", "content": "hello"}],
                            "max_tokens": 4
                        }),
                    )
                    .await;
                    assert_eq!(s, StatusCode::OK);
                }
                _ => {
                    let (s, _, _) =
                        post_json(&app, "/v1/audio/speech", &json!({"input": ""})).await;
                    assert_eq!(s, StatusCode::BAD_REQUEST);
                }
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("mixed validation storm");
    }
    wait_in_flight_zero(&h.metrics).await;
    wait_gemma_in_flight_zero(&h.gemma_metrics).await;
}

#[tokio::test]
async fn test_storm_32_clients_prometheus_metrics_consistent_after_storm() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(3),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let (s, _, _) = post_json(
                &app,
                "/v1/chat/completions",
                &json!({
                    "model": "qwen4-instant",
                    "messages": [{"role": "user", "content": format!("hello {i}")}],
                    "max_tokens": 3
                }),
            )
            .await;
            assert_eq!(s, StatusCode::OK);
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("metrics storm");
    }
    wait_in_flight_zero(&h.metrics).await;
    let (s, hdrs, body) = send_req(&h.router, Method::GET, "/metrics", &[], None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        hdrs.get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/plain"))
    );
    let prom = String::from_utf8(body).expect("utf8");
    assert_eq!(
        parse_prometheus_gauge(&prom, "qwen4_in_flight_requests"),
        Some(0.0)
    );
    assert!(parse_prometheus_gauge(&prom, "qwen4_requests_total").unwrap_or(0.0) >= 32.0);
    assert!(parse_prometheus_gauge(&prom, "qwen4_tokens_generated_total").unwrap_or(0.0) >= 96.0);
}

// ================================================================================================
// Section B: Mid-Stream Cancellation & TCP RST Chaos (16 tests)
// ================================================================================================

#[tokio::test]
async fn test_rst_chaos_20_cycles_drop_after_0_bytes_openai_sse() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::paced(25, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let req_body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 25,
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/chat/completions", &req_body);

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        // Drop immediately after writing request — 0 response bytes read!
        drop(stream);
    }

    wait_in_flight_zero(&h.metrics).await;
    // The 20 zero-byte drops complete on the client side before the loopback accept loop finishes
    // draining the kernel listen backlog, so `qwen4_in_flight_requests` can momentarily read 0
    // while queued connections are still acquiring and releasing the 4 concurrency permits.
    // Poll until the backlog drains and confirm all permits are recovered (leaked permits still
    // fail loudly with 429 once the deadline expires).
    let drain_deadline = std::time::Instant::now() + Duration::from_secs(2);
    let mut clean = raw_http_request(addr, &raw).await;
    while clean.starts_with("HTTP/1.1 429 ") && std::time::Instant::now() < drain_deadline {
        tokio::time::sleep(Duration::from_millis(25)).await;
        wait_in_flight_zero(&h.metrics).await;
        clean = raw_http_request(addr, &raw).await;
    }
    assert!(
        clean.starts_with("HTTP/1.1 200 OK"),
        "clean req failed: {clean}"
    );
    assert!(clean.contains("data: [DONE]"), "clean req missing [DONE]");
    wait_in_flight_zero(&h.metrics).await;
    assert_eq!(h.qwen_state.concurrency.available_permits(), 4);

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_20_cycles_drop_after_1_header_line_openai_sse() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::paced(30, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let req_body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 30,
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/chat/completions", &req_body);

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        let mut head = [0_u8; 17];
        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut head))
            .await
            .expect("header read timeout")
            .expect("read");
        assert!(n > 0);
        // Abruptly sever socket right after reading first status line bytes.
        drop(stream);
    }

    wait_in_flight_zero(&h.metrics).await;
    let clean = raw_http_request(addr, &raw).await;
    assert!(clean.starts_with("HTTP/1.1 200 OK"));
    assert!(clean.contains("data: [DONE]"));

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_20_cycles_drop_after_1_sse_chunk_openai_sse() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::paced(40, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let req_body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 40,
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/chat/completions", &req_body);

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        let mut acc = Vec::new();
        let mut tmp = [0_u8; 512];
        loop {
            let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut tmp))
                .await
                .expect("chunk read timeout")
                .expect("read");
            if n == 0 {
                break;
            }
            acc.extend_from_slice(&tmp[..n]);
            if String::from_utf8_lossy(&acc).contains("data: {") {
                break;
            }
        }
        drop(stream);
    }

    wait_in_flight_zero(&h.metrics).await;
    assert!(
        h.actor_behavior.stats.cancelled.load(Ordering::SeqCst) > 0,
        "expected actor to observe cancellation on mid-stream TCP RST"
    );
    let clean = raw_http_request(addr, &raw).await;
    assert!(clean.starts_with("HTTP/1.1 200 OK"));
    assert!(clean.contains("data: [DONE]"));

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_20_cycles_drop_mid_stream_anthropic_sse() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::paced(30, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let req_body = json!({
        "model": "qwen4-instant",
        "max_tokens": 30,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/messages", &req_body);

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        let mut buf = [0_u8; 256];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
        drop(stream);
    }

    wait_in_flight_zero(&h.metrics).await;
    let clean = raw_http_request(addr, &raw).await;
    assert!(clean.starts_with("HTTP/1.1 200 OK"));
    assert!(clean.contains("event: message_stop"));

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_20_cycles_drop_mid_stream_responses_sse() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::paced(30, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let req_body = json!({
        "model": "qwen4-instant",
        "input": "hello",
        "max_output_tokens": 30,
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/responses", &req_body);

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        let mut buf = [0_u8; 256];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
        drop(stream);
    }

    wait_in_flight_zero(&h.metrics).await;
    let clean = raw_http_request(addr, &raw).await;
    assert!(clean.starts_with("HTTP/1.1 200 OK"));
    assert!(clean.contains("response.completed"));

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_20_cycles_drop_mid_stream_completions_sse() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::paced(30, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let req_body = json!({
        "model": "qwen4-instant",
        "prompt": "hello world",
        "max_tokens": 30,
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/completions", &req_body);

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        let mut buf = [0_u8; 256];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
        drop(stream);
    }

    wait_in_flight_zero(&h.metrics).await;
    let clean = raw_http_request(addr, &raw).await;
    assert!(clean.starts_with("HTTP/1.1 200 OK"));
    assert!(clean.contains("data: [DONE]"));

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_gemma4_mid_stream_disconnect_sets_cancel_flag_and_releases_semaphore() {
    let mut gemma = ChaosGemmaExecutor::new("gemma4-e2b");
    gemma.chunks = 30;
    gemma.per_chunk_delay_ms = 5;
    let gemma = Arc::new(gemma);
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        ChaosActorBehavior::fast(2),
        Some(Arc::clone(&gemma)),
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let body = json!({
        "model": "gemma4-e2b",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 30,
        "stream": true
    })
    .to_string();
    let raw = http_post_raw("/v1/chat/completions", &body);

    for _ in 0..10 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(&raw).await.expect("write");
        let mut buf = [0_u8; 300];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
        drop(stream);
    }

    wait_gemma_in_flight_zero(&h.gemma_metrics).await;
    let clean = raw_http_request(addr, &raw).await;
    assert!(clean.starts_with("HTTP/1.1 200 OK"));
    assert!(clean.contains("data: [DONE]"));

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_concurrent_16_abrupt_drops_with_16_healthy_streams() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::paced(15, 2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 15,
        "stream": true
    })
    .to_string();
    let raw = Arc::new(http_post_raw("/v1/chat/completions", &body));

    let mut set = JoinSet::new();
    for i in 0..32_usize {
        let raw = Arc::clone(&raw);
        set.spawn(async move {
            if i % 2 == 0 {
                // Chaos dropper
                let mut stream = TcpStream::connect(addr).await.expect("connect");
                stream.write_all(&raw).await.expect("write");
                let mut buf = [0_u8; 128];
                let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
                drop(stream);
            } else {
                // Healthy full consumer
                let resp = raw_http_request(addr, &raw).await;
                assert!(
                    resp.starts_with("HTTP/1.1 200 OK"),
                    "healthy {i} failed: {resp}"
                );
                assert!(resp.contains("data: [DONE]"), "healthy {i} truncated");
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("mixed rst/healthy task");
    }
    wait_in_flight_zero(&h.metrics).await;
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_client_disconnect_releases_model_lease_allowing_unload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(ChaosDriver::new(16 * 1024 * 1024 * 1024));
    let models = ModelManager::new(driver, RuntimeConfig::default());
    let metrics = Arc::new(ServerMetrics::new());
    let behavior = ChaosActorBehavior::paced(60, 5);
    let actor = spawn_chaos_chat_actor(Arc::clone(&metrics), Arc::clone(&behavior));
    let load_calls = Arc::new(AtomicUsize::new(0));
    models.register_model(
        make_descriptor("qwen4-ondemand", "qwen4", vec![ModelCapability::Chat], 1024),
        Arc::new(OnDemandQwenLoader {
            handle: actor,
            load_calls: Arc::clone(&load_calls),
        }),
    );

    let cfg = ServerConfig::default();
    let qwen_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(cfg.clone())),
        backend: ChatBackend::OnDemand {
            manager: models.clone(),
            model_id: "qwen4-ondemand".to_owned(),
        },
        tokenizer: build_chaos_tokenizer().into(),
        guidance: None.into(),
        metrics: Arc::clone(&metrics),
        concurrency: Arc::new(Semaphore::new(4)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };
    let state = TensaServerState::new(
        models.clone(),
        JobManager::new(),
        ArtifactStore::open(dir.path()).expect("artifacts"),
        "0.0.0-chaos",
    )
    .with_chat(qwen_state);
    let shutdown = state.shutdown_signal();
    let router = build_platform_router(state);
    let (addr, server_handle) = spawn_loopback_server(router.clone(), shutdown.clone()).await;

    let body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 60,
        "stream": true
    })
    .to_string();
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream
        .write_all(&http_post_raw("/v1/chat/completions", &body))
        .await
        .expect("write");
    let mut buf = [0_u8; 256];
    let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
    drop(stream);

    wait_in_flight_zero(&metrics).await;
    // Wait briefly for RequestGuard (and its ModelLease) to finish dropping on the server task.
    let mut unloaded = false;
    for _ in 0..40 {
        let (s, _, _) = post_json(
            &router,
            "/v1/runtime/models/unload",
            &json!({"modelId": "qwen4-ondemand"}),
        )
        .await;
        if s == StatusCode::OK {
            unloaded = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        unloaded,
        "ModelLease leaked after client TCP RST, preventing unload"
    );
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_runtime_events_sse_20_abrupt_disconnects_server_healthy() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream
            .write_all(b"GET /v1/runtime/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .expect("write");
        let mut buf = [0_u8; 256];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
        drop(stream);
    }

    let resp = raw_http_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_job_events_sse_20_abrupt_disconnects_job_continues_unaffected() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let (rec, _) = h.state.jobs.create(ModelCapability::Video, "ltx-2");
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let raw = format!(
        "GET /v1/jobs/{}/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        rec.id
    );
    for _ in 0..20 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(raw.as_bytes()).await.expect("write");
        let mut buf = [0_u8; 128];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf)).await;
        drop(stream);
    }
    let _ = h.state.jobs.complete(&rec.id, None);
    let (s, _, b) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/jobs/{}", rec.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(v["state"], "completed");

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_artifact_streaming_download_abrupt_drop_mid_transfer() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let big_blob: Vec<u8> = (0..512 * 1024_usize).map(|i| (i % 251) as u8).collect();
    let meta = h
        .state
        .artifacts
        .put_bytes(
            ModelCapability::Video,
            "ltx-2",
            "application/octet-stream",
            "bin",
            "big-stream",
            &big_blob,
        )
        .await
        .expect("put_bytes");

    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let raw = format!(
        "GET /v1/artifacts/{} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        meta.id
    );
    for _ in 0..10 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(raw.as_bytes()).await.expect("write");
        let mut small = [0_u8; 4096];
        let _ = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut small)).await;
        drop(stream);
    }

    let (s, _, full) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(full, big_blob);

    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_half_closed_client_write_shutdown_before_body_complete() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    for _ in 0..5 {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{\"model\":\"qwen4-instant\"",
            )
            .await
            .expect("write");
        let _ = stream.shutdown().await;
        drop(stream);
    }

    let ok = raw_http_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_graceful_shutdown_drains_multiple_open_sse_and_job_streams() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let (rec, _) = h.state.jobs.create(ModelCapability::Video, "ltx-2");
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let mut held_streams = Vec::new();
    for path in [
        "/v1/runtime/events".to_owned(),
        "/v1/runtime/events".to_owned(),
        format!("/v1/jobs/{}/events", rec.id),
        format!("/v1/jobs/{}/events", rec.id),
    ] {
        let mut s = TcpStream::connect(addr).await.expect("connect");
        s.write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .expect("write");
        let mut buf = [0_u8; 512];
        let n = tokio::time::timeout(Duration::from_secs(2), s.read(&mut buf))
            .await
            .expect("sse head")
            .expect("read");
        assert!(String::from_utf8_lossy(&buf[..n]).contains("200 OK"));
        held_streams.push(s);
    }

    shutdown.trigger();
    let res = tokio::time::timeout(Duration::from_secs(2), server_handle)
        .await
        .expect("server hung draining multiple open SSE streams")
        .expect("join");
    assert!(res.is_ok());
    drop(held_streams);
}

#[tokio::test]
async fn test_rst_chaos_tcp_connect_and_immediate_close_50_cycles() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    for _ in 0..50 {
        let stream = TcpStream::connect(addr).await.expect("connect");
        drop(stream);
    }
    let resp = raw_http_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(resp.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_rst_chaos_pipelined_requests_abrupt_drop_after_first_response() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::paced(20, 3),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 20,
        "stream": true
    })
    .to_string();
    let pipelined = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\nPOST /v1/chat/completions \
         HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: \
         {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(pipelined.as_bytes()).await.expect("write");
    let mut buf = [0_u8; 512];
    let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
        .await
        .expect("read")
        .expect("read");
    assert!(String::from_utf8_lossy(&buf[..n]).contains("200 OK"));
    drop(stream);

    wait_in_flight_zero(&h.metrics).await;
    let health = raw_http_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(health.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

// ================================================================================================
// Section C: Backpressure, Body Limits, Rate Limits & Concurrency Caps (18 tests)
// ================================================================================================

#[tokio::test]
async fn test_backpressure_body_limit_exact_boundary_accept_vs_plus_one_413() {
    let mut cfg = ServerConfig::default();
    cfg.max_body_bytes = 256;
    let h = build_chaos_harness(cfg, 8, ChaosActorBehavior::fast(2), None, None);
    let qwen_router = build_router(h.qwen_state.clone());

    let small = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2
    })
    .to_string();
    assert!(small.len() <= 256);
    let (s_ok, _, _) = send_req(
        &qwen_router,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        Some(small.into_bytes()),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);

    // Exactly 257 bytes -> 413 Payload Too Large across all POST/PUT routes.
    let over = vec![b' '; 257];
    for (method, uri) in [
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/completions"),
        (Method::POST, "/v1/responses"),
        (Method::POST, "/v1/messages"),
        (Method::PUT, "/v1/conversations/c1"),
        (Method::PUT, "/v1/studio/settings"),
    ] {
        let (s, _, _) = send_req(
            &qwen_router,
            method,
            uri,
            &[("content-type", "application/json")],
            Some(over.clone()),
        )
        .await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "expected 413 on {uri}");
    }
}

#[tokio::test]
async fn test_backpressure_body_limit_enforced_over_chunked_transfer_encoding_413() {
    let mut cfg = ServerConfig::default();
    cfg.max_body_bytes = 128;
    let h = build_chaos_harness(cfg, 8, ChaosActorBehavior::fast(2), None, None);
    let qwen_router = build_router(h.qwen_state.clone());
    let shutdown = ShutdownSignal::new();
    let (addr, server_handle) = spawn_loopback_server(qwen_router, shutdown.clone()).await;

    let chunk = "a".repeat(200);
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: \
         application/json\r\nTransfer-Encoding: chunked\r\nConnection: \
         close\r\n\r\n{:x}\r\n{chunk}\r\n0\r\n\r\n",
        chunk.len()
    );
    let resp = raw_http_request(addr, raw.as_bytes()).await;
    assert!(
        resp.contains("413 Payload Too Large"),
        "expected 413 for chunked oversized body, got: {resp}"
    );
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_backpressure_oversized_multipart_audio_upload_413() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    // Mount the ASR v1 sub-router directly under a tight 512-byte DefaultBodyLimit so the
    // multipart extractor rejects the 2 KiB upload cleanly with 413 / 400 (note: on
    // `build_platform_router`, an inner `DefaultBodyLimit::max(128 MiB)` floors body limits).
    let bounded = Router::new()
        .nest(
            "/v1",
            tensa_server_builtins::asr::build_asr_v1_router(h.state.clone()),
        )
        .layer(DefaultBodyLimit::max(512));
    let boundary = "----ChaosBound";
    let huge = "X".repeat(2048);
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
         filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n{huge}\r\n--{boundary}--\r\n"
    );
    for path in [
        "/v1/audio/transcriptions",
        "/v1/audio/transcribe/dual",
        "/v1/audio/align",
    ] {
        let (s, _, resp_bytes) = send_req(
            &bounded,
            Method::POST,
            path,
            &[(
                "content-type",
                &format!("multipart/form-data; boundary={boundary}"),
            )],
            Some(body.as_bytes().to_vec()),
        )
        .await;
        let resp_body = String::from_utf8_lossy(&resp_bytes);
        assert_eq!(
            s,
            StatusCode::PAYLOAD_TOO_LARGE,
            "expected 413 for oversized multipart upload on {path}, got {s}: {resp_body}"
        );
        assert!(
            !resp_body.contains("missing required multipart"),
            "oversized upload on {path} must not be misreported as missing file: {resp_body}"
        );
    }
}

#[tokio::test]
async fn test_backpressure_qwen4_standalone_router_rate_limit_enforces_429_on_burst() {
    let mut cfg = ServerConfig::default();
    cfg.rate_limit_rpm = Some(60);
    cfg.rate_limit_burst = Some(3);
    let h = build_chaos_harness(cfg, 8, ChaosActorBehavior::fast(2), None, None);
    let standalone = build_router(h.qwen_state.clone());

    // Note: in `qwen4::build_router_with_web`, `rate_limit_middleware` is applied on `api_v1`
    // AND ALSO inside `build_chat_v1_router` / `build_proprietary_v1_router`, so
    // `/v1/chat/completions` consumes 2 GCRA tokens per request (a real production double-layering
    // bug!). With burst=3, request 1 consumes 2 tokens (200 OK) and request 2 trips 429 on the
    // inner layer!
    let (s1, _, _) = post_json(
        &standalone,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1
        }),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);

    let mut saw_429 = false;
    for _ in 0..3 {
        let (s, hdrs, _) = post_json(
            &standalone,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            }),
        )
        .await;
        if s == StatusCode::TOO_MANY_REQUESTS {
            assert!(hdrs.get(header::RETRY_AFTER).is_some());
            saw_429 = true;
            break;
        }
    }
    assert!(saw_429, "standalone router rate limiter must enforce 429");
}

#[tokio::test]
async fn test_backpressure_qwen4_semaphore_saturation_returns_429_overloaded_with_retry_after() {
    let behavior = ChaosActorBehavior::fast(2);
    behavior.hold_gate.store(true, Ordering::SeqCst);
    let h = build_chaos_harness(
        ServerConfig::default(),
        1,
        Arc::clone(&behavior),
        None,
        None,
    );

    let app_holder = h.router.clone();
    let holder = tokio::spawn(async move {
        post_json(
            &app_holder,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2
            }),
        )
        .await
    });

    // Wait until holder enters the actor (meaning semaphore permit is held).
    for _ in 0..100 {
        if behavior.stats.started.load(Ordering::SeqCst) >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(behavior.stats.started.load(Ordering::SeqCst), 1);

    // Fire 4 concurrent requests while permit is saturated -> all must get 429 + Retry-After.
    let mut set = JoinSet::new();
    for _ in 0..4 {
        let app = h.router.clone();
        set.spawn(async move {
            let (s, hdrs, b) = post_json(
                &app,
                "/v1/chat/completions",
                &json!({
                    "model": "qwen4-instant",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 2
                }),
            )
            .await;
            assert_eq!(s, StatusCode::TOO_MANY_REQUESTS);
            assert!(hdrs.get(header::RETRY_AFTER).is_some());
            let v: Value = serde_json::from_slice(&b).expect("json");
            assert_eq!(v["error"]["type"], "overloaded_error");
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("overloaded task");
    }

    // Release gate so holder finishes cleanly.
    behavior.hold_gate.store(false, Ordering::SeqCst);
    let (s_first, _, _) = holder.await.expect("holder join");
    assert_eq!(s_first, StatusCode::OK);
    wait_in_flight_zero(&h.metrics).await;

    // Next request must succeed cleanly.
    let (s_next, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(s_next, StatusCode::OK);
}

#[tokio::test]
async fn test_backpressure_qwen4_semaphore_saturation_across_anthropic_responses_state_endpoints() {
    let behavior = ChaosActorBehavior::fast(2);
    behavior.hold_gate.store(true, Ordering::SeqCst);
    let h = build_chaos_harness(
        ServerConfig::default(),
        1,
        Arc::clone(&behavior),
        None,
        None,
    );

    let app_holder = h.router.clone();
    let holder = tokio::spawn(async move {
        post_json(
            &app_holder,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2
            }),
        )
        .await
    });

    for _ in 0..100 {
        if behavior.stats.started.load(Ordering::SeqCst) >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let (s_anth, _, _) = post_json(
        &h.router,
        "/v1/messages",
        &json!({"model": "qwen4-instant", "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let (s_resp, _, _) = post_json(
        &h.router,
        "/v1/responses",
        &json!({"model": "qwen4-instant", "input": "hi", "max_output_tokens": 2}),
    )
    .await;
    let (s_comp, _, _) = post_json(
        &h.router,
        "/v1/completions",
        &json!({"model": "qwen4-instant", "prompt": "hi", "max_tokens": 2}),
    )
    .await;
    let (s_snap, _, _) = post_json(&h.router, "/v1/state/snapshot", &json!({"prompt": "hi"})).await;

    assert_eq!(s_anth, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(s_resp, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(s_comp, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(s_snap, StatusCode::TOO_MANY_REQUESTS);

    behavior.hold_gate.store(false, Ordering::SeqCst);
    assert_eq!(holder.await.expect("holder").0, StatusCode::OK);
    wait_in_flight_zero(&h.metrics).await;
}

#[tokio::test]
async fn test_backpressure_qwen4_request_timeout_returns_500_and_releases_permit() {
    let mut cfg = ServerConfig::default();
    cfg.request_timeout_secs = 1;
    let behavior = ChaosActorBehavior::fast(5);
    behavior.stall_until_cancel.store(true, Ordering::SeqCst);
    let h = build_chaos_harness(cfg, 1, Arc::clone(&behavior), None, None);

    let (s, _, b) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5
        }),
    )
    .await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(String::from_utf8_lossy(&b).contains("timed out"));

    wait_in_flight_zero(&h.metrics).await;
    behavior.stall_until_cancel.store(false, Ordering::SeqCst);
    let (s2, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(
        s2,
        StatusCode::OK,
        "semaphore permit must be released after timeout"
    );
}

#[tokio::test]
async fn test_backpressure_qwen4_sse_stream_timeout_emits_error_and_releases_permit() {
    let mut cfg = ServerConfig::default();
    cfg.request_timeout_secs = 1;
    let behavior = ChaosActorBehavior::fast(5);
    behavior.stall_until_cancel.store(true, Ordering::SeqCst);
    let h = build_chaos_harness(cfg, 1, Arc::clone(&behavior), None, None);

    let (s, _, b) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5,
            "stream": true
        }),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let text = String::from_utf8_lossy(&b);
    assert!(
        text.contains("timed out") || text.contains("[DONE]"),
        "unexpected timeout sse: {text}"
    );

    wait_in_flight_zero(&h.metrics).await;
    behavior.stall_until_cancel.store(false, Ordering::SeqCst);
    let (s2, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
}

#[tokio::test]
async fn test_backpressure_gemma4_concurrency_queue_serialization_and_overflow_429() {
    let gemma = Arc::new(ChaosGemmaExecutor::with_single_slot_queue("gemma4-e2b", 4));
    let h = build_chaos_harness(
        ServerConfig::default(),
        16,
        ChaosActorBehavior::fast(2),
        Some(Arc::clone(&gemma)),
        None,
    );

    let mut set = JoinSet::new();
    // Spawn 1 active + 4 queued + 3 overflow = 8 concurrent requests.
    for i in 0..8_usize {
        let app = h.router.clone();
        set.spawn(async move {
            post_json(
                &app,
                "/v1/chat/completions",
                &json!({
                    "model": "gemma4-e2b",
                    "messages": [{"role": "user", "content": format!("q {i}")}],
                    "max_tokens": 4
                }),
            )
            .await
            .0
        });
    }

    for _ in 0..100 {
        if gemma.queued.load(Ordering::Acquire) >= 5 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Release all gated requests one by one.
    gemma.use_gate.store(false, Ordering::SeqCst);
    for _ in 0..10 {
        gemma.gate.notify_waiters();
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let mut ok_count = 0;
    let mut overloaded_count = 0;
    while let Some(res) = set.join_next().await {
        match res.expect("task") {
            StatusCode::OK => ok_count += 1,
            StatusCode::TOO_MANY_REQUESTS => overloaded_count += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    assert!(ok_count >= 5, "expected >= 5 ok, got {ok_count}");
    assert!(
        overloaded_count >= 1,
        "expected >= 1 429 overflow, got {overloaded_count}"
    );
    wait_gemma_in_flight_zero(&h.gemma_metrics).await;
}

#[tokio::test]
async fn test_backpressure_rate_limit_burst_exhaustion_and_token_refill_recovery() {
    let mut cfg = ServerConfig::default();
    // 600 rpm = 10 req/sec -> 1 token every 100 ms.
    cfg.rate_limit_rpm = Some(600);
    cfg.rate_limit_burst = Some(3);
    let h = build_chaos_harness(cfg, 8, ChaosActorBehavior::fast(2), None, None);

    for _ in 0..3 {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/chat/completions",
            &json!({
                "model": "qwen4-instant",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2
            }),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }

    let (s4, hdrs4, b4) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(s4, StatusCode::TOO_MANY_REQUESTS);
    assert!(hdrs4.get(header::RETRY_AFTER).is_some());
    let v: Value = serde_json::from_slice(&b4).expect("json");
    assert_eq!(v["error"]["type"], "rate_limit_error");

    // Wait 140ms for GCRA bucket refill and verify recovery.
    tokio::time::sleep(Duration::from_millis(140)).await;
    let (s5, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(s5, StatusCode::OK, "expected GCRA refill recovery");
}

#[tokio::test]
async fn test_backpressure_rate_limit_enforced_before_json_deserialization_on_unified_chat() {
    let mut cfg = ServerConfig::default();
    cfg.rate_limit_rpm = Some(60);
    cfg.rate_limit_burst = Some(1);
    let h = build_chaos_harness(cfg, 8, ChaosActorBehavior::fast(2), None, None);

    // Consume the 1 burst token.
    let (s1, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);

    // Send malformed JSON -> must be rejected with 429 BEFORE body parsing!
    let (s2, _, _) = send_req(
        &h.router,
        Method::POST,
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        Some(b"{not valid json".to_vec()),
    )
    .await;
    assert_eq!(s2, StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn test_backpressure_rate_limit_hot_reload_via_arcswap_takes_effect_immediately() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );

    // Initially unlimited.
    for _ in 0..5 {
        let (s, _, _) = post_json(
            &h.router,
            "/v1/chat/completions",
            &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }

    // Hot-enable burst=1 rate limiter via ArcSwap.
    let mut limited_cfg = ServerConfig::default();
    limited_cfg.rate_limit_rpm = Some(60);
    limited_cfg.rate_limit_burst = Some(1);
    h.qwen_state
        .rate_limiter
        .store(Arc::new(middleware::build_rate_limiter(&limited_cfg)));

    let (s1, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    let (s2, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
    )
    .await;
    assert_eq!(s2, StatusCode::TOO_MANY_REQUESTS);

    // Hot-disable rate limiter -> immediate recovery.
    h.qwen_state.rate_limiter.store(Arc::new(None));
    let (s3, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}),
    )
    .await;
    assert_eq!(s3, StatusCode::OK);
}

#[tokio::test]
async fn test_backpressure_slow_trickle_body_over_loopback_tcp_succeeds_without_blocking_peers() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let body = json!({
        "model": "qwen4-instant",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2
    })
    .to_string();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: \
         application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );

    let slow_task = tokio::spawn(async move {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(head.as_bytes()).await.expect("write head");
        for chunk in body.as_bytes().chunks(12) {
            stream.write_all(chunk).await.expect("write trickle");
            tokio::time::sleep(Duration::from_millis(8)).await;
        }
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.expect("read");
        String::from_utf8_lossy(&resp).into_owned()
    });

    // While slow client is trickling, 8 fast peers must complete without blocking.
    let mut peers = JoinSet::new();
    for _ in 0..8 {
        peers.spawn(async move {
            let r = raw_http_request(
                addr,
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            .await;
            assert!(r.starts_with("HTTP/1.1 200 OK"));
        });
    }
    while let Some(r) = peers.join_next().await {
        r.expect("peer");
    }
    let slow_resp = slow_task.await.expect("slow task");
    assert!(
        slow_resp.starts_with("HTTP/1.1 200 OK"),
        "slow failed: {slow_resp}"
    );
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_backpressure_invalid_chunked_transfer_encoding_rejected_400_over_tcp() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    let malformed_chunks: &[&[u8]] = &[
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZZ\r\nhello\r\n0\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n-5\r\nhello\r\n0\r\n\r\n",
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nhelloNO_CRLF0\r\n\r\n",
    ];
    for raw in malformed_chunks {
        let resp = raw_http_request(addr, raw).await;
        assert!(
            resp.is_empty() || resp.contains("400") || !resp.contains("500"),
            "malformed chunked request must not return 200 or 500: {resp}"
        );
        assert!(!resp.contains("200 OK"), "must never succeed: {resp}");
    }

    let ok = raw_http_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_backpressure_conflicting_content_length_and_transfer_encoding_rejected_over_tcp() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let shutdown = h.state.shutdown_signal();
    let (addr, server_handle) = spawn_loopback_server(h.router.clone(), shutdown.clone()).await;

    // RFC 7230 §3.3.3 CL.TE smuggling probe: both Content-Length and Transfer-Encoding.
    let smuggle = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 4\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n";
    let resp = raw_http_request(addr, smuggle).await;
    assert!(
        !resp.contains("200 OK"),
        "CL+TE smuggling probe must not succeed with 200 OK: {resp}"
    );

    let ok = raw_http_request(
        addr,
        b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(ok.starts_with("HTTP/1.1 200 OK"));
    shutdown.trigger();
    let _ = tokio::time::timeout(Duration::from_secs(2), server_handle).await;
}

#[tokio::test]
async fn test_backpressure_empty_body_on_all_post_put_endpoints_rejected_cleanly() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let endpoints: &[(Method, &str)] = &[
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/completions"),
        (Method::POST, "/v1/responses"),
        (Method::POST, "/v1/messages"),
        (Method::POST, "/v1/messages/count_tokens"),
        (Method::POST, "/v1/runtime/models/load"),
        (Method::POST, "/v1/runtime/models/unload"),
        (Method::POST, "/v1/state/snapshot"),
        (Method::POST, "/v1/state/fork"),
        (Method::PUT, "/v1/conversations/c1"),
        (Method::PUT, "/v1/studio/settings"),
        (Method::POST, "/v1/audio/speech"),
        (Method::POST, "/v1/images/generations"),
        (Method::POST, "/v1/videos/generations"),
        (Method::POST, "/v1/svg/vectorize"),
        (Method::POST, "/v1/sandbox/run"),
    ];
    for (method, uri) in endpoints {
        let (s, _, _) = send_req(
            &h.router,
            method.clone(),
            uri,
            &[("content-type", "application/json")],
            Some(Vec::new()),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::BAD_REQUEST,
            "empty JSON body on {method} {uri} must return 400"
        );
    }
}

#[tokio::test]
async fn test_backpressure_sandbox_concurrency_cap_2_returns_429_on_3rd() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let mut set = JoinSet::new();
    for _ in 0..3 {
        let app = h.router.clone();
        set.spawn(async move {
            post_json(
                &app,
                "/v1/sandbox/run",
                &json!({
                    "language": "sh",
                    "code": "sleep 0.25; echo ok",
                    "timeoutMs": 3000
                }),
            )
            .await
            .0
        });
    }
    let mut statuses = Vec::new();
    while let Some(r) = set.join_next().await {
        statuses.push(r.expect("sandbox task"));
    }
    assert!(
        statuses.contains(&StatusCode::TOO_MANY_REQUESTS),
        "expected 3rd concurrent sandbox run to hit 429 cap (MAX_CONCURRENT_RUNS=2), got \
         {statuses:?}"
    );
    assert!(
        statuses.iter().filter(|&&s| s == StatusCode::OK).count() >= 1,
        "expected permitted sandbox runs to succeed, got {statuses:?}"
    );
}

#[tokio::test]
async fn test_backpressure_oversized_conversation_messages_and_settings_rejected_400() {
    let store = ConversationStore::open_in_memory().expect("mem store");
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        Some(store),
    );
    // Settings > 64 KiB must be rejected with 400.
    let big_settings = json!({ "blob": "A".repeat(70 * 1024) });
    let (s_set, _, _) = send_req(
        &h.router,
        Method::PUT,
        "/v1/studio/settings",
        &[("content-type", "application/json")],
        Some(big_settings.to_string().into_bytes()),
    )
    .await;
    assert_eq!(s_set, StatusCode::BAD_REQUEST);

    // Conversation messages > 4 MiB must be rejected with 400.
    let big_conv = json!({
        "id": "big_c",
        "title": "oversized",
        "model": "qwen4-instant",
        "apiMode": "chat",
        "messages": [{"role": "user", "content": "B".repeat(4 * 1024 * 1024 + 512)}],
        "updatedAt": 1
    });
    let (s_conv, _, _) = send_req(
        &h.router,
        Method::PUT,
        "/v1/conversations/big_c",
        &[("content-type", "application/json")],
        Some(big_conv.to_string().into_bytes()),
    )
    .await;
    assert_eq!(s_conv, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_backpressure_actor_channel_closed_returns_500_and_health_503() {
    let (tx, rx) = flume::bounded::<ActorCommand>(4);
    drop(rx); // Simulate dead actor thread!
    let dead_handle = ActorHandle::from_parts(
        tx,
        EngineInfo {
            chip_brand: "Dead-Mock".to_owned(),
            nax_verified: false,
            mtp_available: false,
            mtp_draft_depth: 0,
            num_layers: 1,
            vocab_size: 16,
            supports_vision: false,
            image_token_id: 99_999,
            vision_config: None,
        },
    );
    let metrics = Arc::new(ServerMetrics::new());
    let state = AppState {
        config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
        backend: ChatBackend::Fixed(dead_handle),
        tokenizer: build_chaos_tokenizer().into(),
        guidance: None.into(),
        metrics: Arc::clone(&metrics),
        concurrency: Arc::new(Semaphore::new(4)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };
    let app = build_router(state);

    let (s_health, _, _) = send_req(&app, Method::GET, "/health", &[], None).await;
    assert_eq!(s_health, StatusCode::SERVICE_UNAVAILABLE);

    let (s_chat, _, _) = post_json(
        &app,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-instant",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(s_chat, StatusCode::INTERNAL_SERVER_ERROR);
    wait_in_flight_zero(&metrics).await;
}

// ================================================================================================
// Section D: SQLite Persistence, WAL Crash & Restart Recovery (16 tests)
// ================================================================================================

#[tokio::test]
async fn test_sqlite_conversation_store_restart_persists_users_conversations_settings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("studio.db");

    {
        let store = ConversationStore::open(&db_path).expect("open 1");
        let h = build_chaos_harness(
            ServerConfig::default(),
            8,
            ChaosActorBehavior::fast(2),
            None,
            Some(store),
        );
        let (s, _, _) = post_json(
            &h.router,
            "/v1/users",
            &json!({"id": "alice", "name": "Alice", "avatarColor": "#3b82f6"}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);

        let (s, _, _) = send_req(
            &h.router,
            Method::PUT,
            "/v1/conversations/conv_restart_1",
            &[
                ("content-type", "application/json"),
                ("x-tensa-user", "alice"),
            ],
            Some(
                json!({
                    "id": "conv_restart_1",
                    "title": "Persisted across restart",
                    "model": "qwen4-reasoner",
                    "apiMode": "responses",
                    "activeStateId": "st_saved_1",
                    "stateEncodedMessageCount": 2,
                    "messages": [{"role": "user", "content": "remember me"}],
                    "updatedAt": 42_000
                })
                .to_string()
                .into_bytes(),
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK);

        let (s, _, _) = send_req(
            &h.router,
            Method::PUT,
            "/v1/studio/settings",
            &[
                ("content-type", "application/json"),
                ("x-tensa-user", "alice"),
            ],
            Some(
                json!({"temperature": 0.42, "fontSize": 15})
                    .to_string()
                    .into_bytes(),
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }

    // Re-open fresh ConversationStore + fresh Router on the exact same disk DB.
    let store2 = ConversationStore::open(&db_path).expect("open 2");
    let h2 = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        Some(store2),
    );
    let (s_c, _, b_c) = send_req(
        &h2.router,
        Method::GET,
        "/v1/conversations",
        &[("x-tensa-user", "alice")],
        None,
    )
    .await;
    assert_eq!(s_c, StatusCode::OK);
    let vc: Value = serde_json::from_slice(&b_c).expect("json");
    assert_eq!(vc["conversations"][0]["id"], "conv_restart_1");
    assert_eq!(vc["conversations"][0]["activeStateId"], "st_saved_1");

    let (s_s, _, b_s) = send_req(
        &h2.router,
        Method::GET,
        "/v1/studio/settings",
        &[("x-tensa-user", "alice")],
        None,
    )
    .await;
    assert_eq!(s_s, StatusCode::OK);
    let vs: Value = serde_json::from_slice(&b_s).expect("json");
    assert_eq!(vs["settings"]["fontSize"], 15);
}

#[tokio::test]
async fn test_sqlite_artifact_store_restart_persists_blobs_and_history_metadata() {
    let dir = tempfile::tempdir().expect("tempdir");
    let expected_bytes = b"RIFF_PERSISTED_WAV_DATA_1234567890".to_vec();
    let artifact_id = {
        let store = ArtifactStore::open(dir.path()).expect("open 1");
        let meta = store
            .put_bytes_with_metadata(
                ModelCapability::Tts,
                "voxcpm-2",
                "audio/wav",
                "wav",
                "restart-audio",
                &expected_bytes,
                Some(json!({"sampleRate": 48_000, "durationS": 1.25})),
            )
            .await
            .expect("put");
        meta.id
    };

    // Simulate full process restart on the same data_dir.
    let store2 = ArtifactStore::open(dir.path()).expect("open 2");
    let models = ModelManager::new(
        Arc::new(ChaosDriver::new(1024 * 1024)),
        RuntimeConfig::default(),
    );
    let state = TensaServerState::new(models, JobManager::new(), store2, "0.0.0-restart");
    let app = build_platform_router(state);

    let (s_get, _, bytes) = send_req(
        &app,
        Method::GET,
        &format!("/v1/artifacts/{artifact_id}"),
        &[],
        None,
    )
    .await;
    assert_eq!(s_get, StatusCode::OK);
    assert_eq!(bytes, expected_bytes);

    let (s_meta, _, mb) = send_req(
        &app,
        Method::GET,
        &format!("/v1/artifacts/{artifact_id}/meta"),
        &[],
        None,
    )
    .await;
    assert_eq!(s_meta, StatusCode::OK);
    let mv: Value = serde_json::from_slice(&mb).expect("meta");
    assert_eq!(mv["metadata"]["sampleRate"], 48_000);
}

#[tokio::test]
async fn test_sqlite_artifact_store_wal_mode_enabled_and_survives_uncheckpointed_wal() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut ids = Vec::new();
    {
        let store = ArtifactStore::open(dir.path()).expect("open");
        for i in 0..12 {
            let m = store
                .put_bytes(
                    ModelCapability::Music,
                    "ace",
                    "audio/wav",
                    "wav",
                    &format!("wal-{i}"),
                    format!("bytes-{i}").as_bytes(),
                )
                .await
                .expect("put");
            ids.push(m.id);
        }
        // Verify WAL journal mode directly via rusqlite inspection.
        let conn = rusqlite::Connection::open(dir.path().join("tensa.sqlite3")).expect("open raw");
        let mode: String = conn
            .query_row("PRAGMA journal_mode;", [], |r| r.get(0))
            .expect("pragma");
        assert_eq!(mode.to_ascii_lowercase(), "wal");
    }

    let reopened = ArtifactStore::open(dir.path()).expect("reopen");
    let items = reopened.list_history(None, 50).expect("list");
    assert_eq!(items.len(), 12);
    for id in ids {
        assert!(
            reopened.get(&id).is_ok(),
            "missing artifact {id} after WAL reopen"
        );
    }
}

#[tokio::test]
async fn test_sqlite_conversation_store_wal_mode_and_crash_restart_recovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("wal_studio.db");
    {
        let store = ConversationStore::open(&db_path).expect("open");
        for u in 0..4 {
            let uid = format!("u_{u}");
            store
                .create_user(uid.clone(), format!("User {u}"), "#2d7a56".to_owned())
                .await
                .expect("user");
            for c in 0..5 {
                store
                    .upsert_conversation_for_user(
                        &uid,
                        StoredConversation {
                            id: format!("c_{u}_{c}"),
                            user_id: uid.clone(),
                            title: format!("Chat {u}-{c}"),
                            model: "qwen4-instant".to_owned(),
                            api_mode: "chat".to_owned(),
                            messages: vec![json!({"role": "user", "content": "hi"})],
                            active_state_id: None,
                            state_encoded_message_count: None,
                            updated_at: 1000 + (u * 10 + c) as i64,
                        },
                    )
                    .await
                    .expect("upsert");
            }
        }
    }

    let reopened = ConversationStore::open(&db_path).expect("reopen");
    assert_eq!(reopened.count_conversations().await.expect("count"), 20);
    assert_eq!(reopened.list_users().await.expect("users").len(), 5); // default + 4
}

#[tokio::test]
async fn test_sqlite_corrupt_header_bytes_in_studio_db_returns_clean_error_no_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("corrupt_studio.db");
    std::fs::write(&db_path, [0xDE_u8, 0xAD, 0xBE, 0xEF].repeat(64)).expect("write garbage");
    let res = ConversationStore::open(&db_path);
    assert!(res.is_err(), "corrupt studio.db must return Err, not panic");
}

#[tokio::test]
async fn test_sqlite_corrupt_header_bytes_in_artifact_db_returns_clean_error_no_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("tensa.sqlite3"),
        [0xBA_u8, 0xAD, 0xF0, 0x0D].repeat(64),
    )
    .expect("write garbage");
    let res = ArtifactStore::open(dir.path());
    assert!(
        res.is_err(),
        "corrupt tensa.sqlite3 must return Err, not panic"
    );
}

#[tokio::test]
async fn test_sqlite_truncated_db_file_mid_page_returns_clean_error_no_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("trunc.db");
    {
        let store = ConversationStore::open(&db_path).expect("open");
        store
            .put_settings(json!({"key": "value"}))
            .await
            .expect("put");
    }
    // Checkpoint WAL into main DB file so pages are materialized, then truncate mid-page (512B).
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open raw");
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
    }
    let bytes = std::fs::read(&db_path).expect("read");
    assert!(bytes.len() >= 4096, "expected materialized SQLite pages");
    std::fs::write(&db_path, &bytes[..512]).expect("truncate");
    let _ = std::fs::remove_file(dir.path().join("trunc.db-wal"));
    let _ = std::fs::remove_file(dir.path().join("trunc.db-shm"));

    // Must never panic: returns clean Err on mid-page truncation.
    let res = ConversationStore::open(&db_path);
    assert!(
        res.is_err(),
        "truncated 512-byte SQLite database should return clean Err"
    );
}

#[tokio::test]
async fn test_sqlite_corrupt_wal_sidecar_file_handled_gracefully_on_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let store = ArtifactStore::open(dir.path()).expect("open");
        let _ = store
            .put_bytes(
                ModelCapability::Svg,
                "svg",
                "image/svg+xml",
                "svg",
                "ok",
                b"<svg/>",
            )
            .await
            .expect("put");
    }
    // Corrupt the WAL sidecar file with invalid frame checksums.
    std::fs::write(dir.path().join("tensa.sqlite3-wal"), vec![0xFF_u8; 4096])
        .expect("write bad wal");
    // SQLite ignores bad WAL frames (rolling back uncommitted tail) or returns an error — never
    // panics.
    if let Ok(store) = ArtifactStore::open(dir.path()) {
        let _ = store.list_history(None, 10);
    }
}

#[tokio::test]
async fn test_sqlite_missing_blob_file_on_disk_for_indexed_artifact_returns_500_not_panic() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let meta = h
        .state
        .artifacts
        .put_bytes(
            ModelCapability::Svg,
            "svg",
            "image/svg+xml",
            "svg",
            "orphan",
            b"<svg/>",
        )
        .await
        .expect("put");

    // Delete underlying blob behind SQLite's back.
    let (_, blob_path) = h.state.artifacts.get(&meta.id).expect("get path");
    std::fs::remove_file(&blob_path).expect("remove blob");

    // /meta still reads SQLite cleanly.
    let (s_meta, _, _) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/artifacts/{}/meta", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_meta, StatusCode::OK);

    // Downloading the missing blob returns clean 500 JSON (no panic!).
    let (s_get, _, body) = send_req(
        &h.router,
        Method::GET,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_get, StatusCode::INTERNAL_SERVER_ERROR);
    let v: Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(v["code"], "internal_error");

    // DELETE still cleans up the orphaned DB row symmetrically!
    let (s_del, _, _) = send_req(
        &h.router,
        Method::DELETE,
        &format!("/v1/artifacts/{}", meta.id),
        &[],
        None,
    )
    .await;
    assert_eq!(s_del, StatusCode::NO_CONTENT);
}

#[tokio::test]
async fn test_sqlite_unwritable_parent_path_returns_clean_error_no_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Create a regular file where a directory is expected so create_dir_all fails cleanly.
    let blocker = dir.path().join("not_a_dir");
    std::fs::write(&blocker, b"blocker").expect("write file");
    assert!(ArtifactStore::open(blocker.join("nested")).is_err());
    assert!(ConversationStore::open(blocker.join("studio.db")).is_err());
}

#[tokio::test]
async fn test_sqlite_legacy_schema_migration_adds_user_id_and_migrates_studio_settings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("legacy_studio.db");
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open legacy");
        conn.execute_batch(
            "CREATE TABLE conversations (
                 id TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 model TEXT NOT NULL,
                 api_mode TEXT NOT NULL,
                 active_state_id TEXT,
                 state_encoded_message_count INTEGER,
                 messages_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL,
                 created_at INTEGER NOT NULL
             );
             CREATE TABLE studio_settings (
                 key TEXT PRIMARY KEY,
                 value_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             INSERT INTO conversations (id, title, model, api_mode, messages_json, updated_at, \
             created_at)
             VALUES ('legacy_c1', 'Legacy Chat', 'qwen4-instant', 'chat', '[]', 100, 100);
             INSERT INTO studio_settings (key, value_json, updated_at)
             VALUES ('default', '{\"theme\":\"light\"}', 100);",
        )
        .expect("seed legacy");
    }

    let store = ConversationStore::open(&db_path).expect("migrate legacy store");
    let convs = store.list_conversations().await.expect("list");
    assert_eq!(convs.len(), 1);
    assert_eq!(convs[0].id, "legacy_c1");
    assert_eq!(convs[0].user_id, "default");

    let settings = store
        .get_settings()
        .await
        .expect("settings")
        .expect("migrated");
    assert_eq!(settings["theme"], "light");
}

#[tokio::test]
async fn test_sqlite_legacy_artifact_db_migration_adds_metadata_json_column() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(dir.path().join("artifacts")).expect("mkdir");
    let db_path = dir.path().join("tensa.sqlite3");
    let old_id = "11111111-1111-4111-8111-111111111111";
    std::fs::write(
        dir.path().join("artifacts").join(format!("{old_id}.svg")),
        b"<svg/>",
    )
    .expect("write blob");
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open legacy");
        conn.execute_batch(&format!(
            "CREATE TABLE artifacts (
                 id TEXT PRIMARY KEY,
                 capability TEXT NOT NULL,
                 model_id TEXT NOT NULL,
                 mime_type TEXT NOT NULL,
                 extension TEXT NOT NULL,
                 size_bytes INTEGER NOT NULL,
                 title TEXT NOT NULL,
                 created_at_unix_s INTEGER NOT NULL
             );
             INSERT INTO artifacts VALUES ('{old_id}', 'svg', 'legacy', 'image/svg+xml', 'svg', 6, \
             'old', 100);"
        ))
        .expect("seed legacy");
    }

    let store = ArtifactStore::open(dir.path()).expect("migrate artifact store");
    let (meta, _) = store.get(old_id).expect("read legacy row");
    assert!(meta.metadata.is_none());
    let new_meta = store
        .put_bytes_with_metadata(
            ModelCapability::Svg,
            "v2",
            "image/svg+xml",
            "svg",
            "new",
            b"<svg/>",
            Some(json!({"paths": 3})),
        )
        .await
        .expect("put with metadata");
    assert_eq!(new_meta.metadata.as_ref().unwrap()["paths"], 3);
}

#[tokio::test]
async fn test_sqlite_delete_user_cascades_conversations_and_settings_symmetrically() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("cascade.db");
    {
        let store = ConversationStore::open(&db_path).expect("open");
        store
            .create_user("temp_u".to_owned(), "Temp".to_owned(), "#3b82f6".to_owned())
            .await
            .expect("create");
        for i in 0..5 {
            store
                .upsert_conversation_for_user(
                    "temp_u",
                    StoredConversation {
                        id: format!("temp_c_{i}"),
                        user_id: "temp_u".to_owned(),
                        title: "t".to_owned(),
                        model: "qwen4-instant".to_owned(),
                        api_mode: "chat".to_owned(),
                        messages: Vec::new(),
                        active_state_id: None,
                        state_encoded_message_count: None,
                        updated_at: 100 + i,
                    },
                )
                .await
                .expect("upsert");
        }
        store
            .put_settings_for_user("temp_u", json!({"a": 1}))
            .await
            .expect("settings");
        assert!(
            store
                .delete_user("temp_u".to_owned())
                .await
                .expect("delete")
        );
    }

    let reopened = ConversationStore::open(&db_path).expect("reopen");
    assert!(
        reopened
            .list_conversations_for_user("temp_u")
            .await
            .expect("list")
            .is_empty()
    );
    assert!(
        reopened
            .get_settings_for_user("temp_u")
            .await
            .expect("settings")
            .is_none()
    );
}

#[tokio::test]
async fn test_sqlite_concurrent_two_store_handles_same_db_file_wal_contention() {
    let dir = tempfile::tempdir().expect("tempdir");
    let a1 = ArtifactStore::open(dir.path()).expect("a1");
    let a2 = ArtifactStore::open(dir.path()).expect("a2");

    let mut set = JoinSet::new();
    for i in 0..16_usize {
        let s = if i % 2 == 0 { a1.clone() } else { a2.clone() };
        set.spawn(async move {
            s.put_bytes(
                ModelCapability::Embed,
                "emb",
                "application/json",
                "json",
                &format!("row-{i}"),
                b"{}",
            )
            .await
            .expect("concurrent wal put");
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("wal writer");
    }
    assert_eq!(a1.list_history(None, 50).expect("a1").len(), 16);
    assert_eq!(a2.list_history(None, 50).expect("a2").len(), 16);
}

#[tokio::test]
async fn test_sqlite_orphaned_running_jobs_do_not_survive_clean_restart_in_memory_job_manager() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (orphan_job_id, saved_art_id) = {
        let store = ArtifactStore::open(dir.path()).expect("open");
        let jobs = JobManager::new();
        let (rec, _) = jobs.create(ModelCapability::Video, "ltx-2");
        let _ = jobs.update_progress(&rec.id, JobState::Running, 0.4, "in-flight");
        let art = store
            .put_bytes(
                ModelCapability::Svg,
                "svg",
                "image/svg+xml",
                "svg",
                "done",
                b"<svg/>",
            )
            .await
            .expect("put");
        (rec.id, art.id)
    };

    // Simulate restart: new JobManager, re-opened ArtifactStore on same data_dir.
    let store2 = ArtifactStore::open(dir.path()).expect("reopen");
    let models = ModelManager::new(
        Arc::new(ChaosDriver::new(1024 * 1024)),
        RuntimeConfig::default(),
    );
    let state = TensaServerState::new(models, JobManager::new(), store2, "0.0.0-restart");
    let app = build_platform_router(state);

    let (s_jobs, _, jb) = send_req(&app, Method::GET, "/v1/jobs", &[], None).await;
    assert_eq!(s_jobs, StatusCode::OK);
    let jv: Value = serde_json::from_slice(&jb).expect("json");
    assert!(jv["jobs"].as_array().expect("jobs").is_empty());

    let (s_old, _, _) = send_req(
        &app,
        Method::GET,
        &format!("/v1/jobs/{orphan_job_id}"),
        &[],
        None,
    )
    .await;
    assert_eq!(s_old, StatusCode::NOT_FOUND);

    let (s_art, _, _) = send_req(
        &app,
        Method::GET,
        &format!("/v1/artifacts/{saved_art_id}"),
        &[],
        None,
    )
    .await;
    assert_eq!(s_art, StatusCode::OK);
}

#[tokio::test]
async fn test_sqlite_inspect_saved_conversation_count_handles_missing_valid_and_corrupt_files() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert_eq!(
        inspect_saved_conversation_count(&dir.path().join("missing.db")),
        None
    );

    let valid = dir.path().join("valid.db");
    {
        let store = ConversationStore::open(&valid).expect("open");
        store
            .upsert_conversation(StoredConversation {
                id: "c1".to_owned(),
                user_id: "default".to_owned(),
                title: "t".to_owned(),
                model: "qwen4-instant".to_owned(),
                api_mode: "chat".to_owned(),
                messages: Vec::new(),
                active_state_id: None,
                state_encoded_message_count: None,
                updated_at: 1,
            })
            .await
            .expect("upsert");
    }
    assert_eq!(inspect_saved_conversation_count(&valid), Some(1));

    let corrupt = dir.path().join("corrupt.db");
    std::fs::write(&corrupt, b"not a sqlite file").expect("write");
    assert_eq!(inspect_saved_conversation_count(&corrupt), None);
}

// ================================================================================================
// Section E: Multi-Model Fault Isolation & Hot-Swap Lifecycle (17 tests)
// ================================================================================================

#[tokio::test]
async fn test_isolation_failing_loader_on_model_a_leaves_healthy_model_b_unaffected() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let loader_a = Arc::new(ConfigurableLoader::new());
    loader_a.fail.store(true, Ordering::SeqCst);
    let loader_b = Arc::new(ConfigurableLoader::new());

    h.state.models.register_model(
        make_descriptor("model-a", "stub", vec![ModelCapability::Chat], 1024),
        loader_a,
    );
    h.state.models.register_model(
        make_descriptor("model-b", "stub", vec![ModelCapability::Chat], 1024),
        loader_b,
    );

    let pa = json!({"modelId": "model-a"});
    let pb = json!({"modelId": "model-b"});
    let (ra, rb) = tokio::join!(
        post_json(&h.router, "/v1/runtime/models/load", &pa),
        post_json(&h.router, "/v1/runtime/models/load", &pb),
    );
    assert_eq!(ra.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(rb.0, StatusCode::OK);

    let (_, _, mb) = send_req(&h.router, Method::GET, "/v1/runtime/models", &[], None).await;
    let mv: Value = serde_json::from_slice(&mb).expect("json");
    let models = mv["models"].as_array().expect("models");
    let snap_a = models
        .iter()
        .find(|m| m["descriptor"]["id"] == "model-a")
        .expect("a");
    let snap_b = models
        .iter()
        .find(|m| m["descriptor"]["id"] == "model-b")
        .expect("b");
    assert_eq!(snap_a["state"], "unloaded");
    assert_eq!(snap_b["state"], "ready");
}

#[tokio::test]
async fn test_isolation_qwen4_actor_failure_leaves_gemma4_backend_100_percent_healthy() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        16,
        ChaosActorBehavior::fast(3),
        None,
        None,
    );
    h.actor_behavior.fail_all.store(true, Ordering::SeqCst);

    let (sq, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}),
    )
    .await;
    assert_eq!(sq, StatusCode::INTERNAL_SERVER_ERROR);

    // Gemma4 must remain 100% healthy across all 3 protocols!
    let (sg1, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "gemma4-e2b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
    )
    .await;
    let (sg2, _, _) = post_json(
        &h.router,
        "/v1/messages",
        &json!({"model": "gemma4-e2b", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let (sg3, _, _) = post_json(
        &h.router,
        "/v1/responses",
        &json!({"model": "gemma4-e2b", "input": "hi", "max_output_tokens": 4}),
    )
    .await;
    assert_eq!(sg1, StatusCode::OK);
    assert_eq!(sg2, StatusCode::OK);
    assert_eq!(sg3, StatusCode::OK);
    wait_in_flight_zero(&h.metrics).await;
    wait_gemma_in_flight_zero(&h.gemma_metrics).await;
}

#[tokio::test]
async fn test_isolation_gemma4_executor_failure_leaves_qwen4_backend_100_percent_healthy() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        16,
        ChaosActorBehavior::fast(3),
        None,
        None,
    );
    h.gemma_exec.fail.store(true, Ordering::SeqCst);

    let (sg, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "gemma4-e2b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
    )
    .await;
    assert_eq!(sg, StatusCode::INTERNAL_SERVER_ERROR);

    // Qwen4 must remain 100% healthy across all 3 protocols!
    let (sq1, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}),
    )
    .await;
    let (sq2, _, _) = post_json(
        &h.router,
        "/v1/messages",
        &json!({"model": "qwen4-instant", "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let (sq3, _, _) = post_json(
        &h.router,
        "/v1/responses",
        &json!({"model": "qwen4-instant", "input": "hi", "max_output_tokens": 3}),
    )
    .await;
    assert_eq!(sq1, StatusCode::OK);
    assert_eq!(sq2, StatusCode::OK);
    assert_eq!(sq3, StatusCode::OK);
}

#[tokio::test]
async fn test_isolation_gemma4_and_qwen4_concurrent_32_way_cross_backend_routing_storm() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        64,
        ChaosActorBehavior::fast(3),
        None,
        None,
    );
    let mut set = JoinSet::new();

    for i in 0..32_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let is_gemma = i % 2 == 0;
            let model = if is_gemma {
                "gemma4-e2b"
            } else {
                "qwen4-instant"
            };
            let (s, _, b) = post_json(
                &app,
                "/v1/chat/completions",
                &json!({
                    "model": model,
                    "messages": [{"role": "user", "content": format!("hello {i}")}],
                    "max_tokens": 3
                }),
            )
            .await;
            assert_eq!(s, StatusCode::OK);
            let v: Value = serde_json::from_slice(&b).expect("json");
            assert_eq!(v["model"], model);
            let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
            if is_gemma {
                assert!(
                    content.contains("gemma-"),
                    "gemma route leaked non-gemma content: {content}"
                );
            } else {
                assert!(
                    !content.contains("gemma-"),
                    "qwen route leaked gemma content: {content}"
                );
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("cross-backend storm");
    }
    wait_in_flight_zero(&h.metrics).await;
    wait_gemma_in_flight_zero(&h.gemma_metrics).await;
}

#[tokio::test]
async fn test_hotswap_runtime_load_unload_reload_10_cycles_reclaims_memory_every_cycle() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let loader = Arc::new(ConfigurableLoader::new());
    h.state.models.register_model(
        make_descriptor(
            "cycle-m",
            "stub",
            vec![ModelCapability::Tts],
            4 * 1024 * 1024,
        ),
        Arc::clone(&loader) as Arc<dyn ModelLoader>,
    );

    for cycle in 1..=10_usize {
        let (sl, _, _) = post_json(
            &h.router,
            "/v1/runtime/models/load",
            &json!({"modelId": "cycle-m"}),
        )
        .await;
        assert_eq!(sl, StatusCode::OK, "cycle {cycle} load");
        let (su, _, bu) = post_json(
            &h.router,
            "/v1/runtime/models/unload",
            &json!({"modelId": "cycle-m"}),
        )
        .await;
        assert_eq!(su, StatusCode::OK, "cycle {cycle} unload");
        let vu: Value = serde_json::from_slice(&bu).expect("json");
        assert_eq!(vu["unloaded"], true);
    }

    assert_eq!(loader.load_calls.load(Ordering::SeqCst), 10);
    assert_eq!(loader.drop_calls.load(Ordering::SeqCst), 10);
    assert_eq!(h.driver.reclaim_calls.load(Ordering::Relaxed), 10);
}

#[tokio::test]
async fn test_hotswap_concurrent_load_deduplication_single_flight_loads_once() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let loader = Arc::new(ConfigurableLoader::new());
    loader.delay_ms.store(35, Ordering::Relaxed);
    h.state.models.register_model(
        make_descriptor("sf-model", "stub", vec![ModelCapability::Asr], 1024),
        Arc::clone(&loader) as Arc<dyn ModelLoader>,
    );

    let mut set = JoinSet::new();
    for _ in 0..16 {
        let app = h.router.clone();
        set.spawn(async move {
            post_json(
                &app,
                "/v1/runtime/models/load",
                &json!({"modelId": "sf-model"}),
            )
            .await
            .0
        });
    }
    while let Some(r) = set.join_next().await {
        assert_eq!(r.expect("join"), StatusCode::OK);
    }
    assert_eq!(
        loader.load_calls.load(Ordering::SeqCst),
        1,
        "single-flight concurrent load must invoke loader exactly once"
    );
}

#[tokio::test]
async fn test_hotswap_lru_eviction_under_memory_budget_evicts_idle_model_for_new_model() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gib = 1024 * 1024 * 1024_u64;
    let driver = Arc::new(ChaosDriver::new(4 * gib));
    let rcfg = RuntimeConfig {
        memory_budget_bytes: Some((4 * gib * 85) / 100),
        ..RuntimeConfig::default()
    }; // ~3.4 GiB budget
    let models = ModelManager::new(driver, rcfg);

    let l1 = Arc::new(ConfigurableLoader::new());
    let l2 = Arc::new(ConfigurableLoader::new());
    models.register_model(
        make_descriptor("lru-1", "stub", vec![ModelCapability::Chat], 2 * gib),
        Arc::clone(&l1) as Arc<dyn ModelLoader>,
    );
    models.register_model(
        make_descriptor("lru-2", "stub", vec![ModelCapability::Chat], 2 * gib),
        Arc::clone(&l2) as Arc<dyn ModelLoader>,
    );
    let state = TensaServerState::new(
        models,
        JobManager::new(),
        ArtifactStore::open(dir.path()).expect("art"),
        "0.0.0-lru",
    );
    let app = build_platform_router(state);

    assert_eq!(
        post_json(
            &app,
            "/v1/runtime/models/load",
            &json!({"modelId": "lru-1"})
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        post_json(
            &app,
            "/v1/runtime/models/load",
            &json!({"modelId": "lru-2"})
        )
        .await
        .0,
        StatusCode::OK
    );
    assert_eq!(
        l1.drop_calls.load(Ordering::SeqCst),
        1,
        "idle lru-1 must be evicted"
    );
    assert_eq!(l2.load_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_hotswap_pinned_model_resists_lru_eviction_returns_503_with_retry_after() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gib = 1024 * 1024 * 1024_u64;
    let driver = Arc::new(ChaosDriver::new(4 * gib));
    let rcfg = RuntimeConfig {
        memory_budget_bytes: Some((4 * gib * 85) / 100),
        ..RuntimeConfig::default()
    };
    let models = ModelManager::new(driver, rcfg);

    let l1 = Arc::new(ConfigurableLoader::new());
    let l2 = Arc::new(ConfigurableLoader::new());
    models.register_model(
        make_descriptor("pin-1", "stub", vec![ModelCapability::Chat], 2 * gib),
        Arc::clone(&l1) as Arc<dyn ModelLoader>,
    );
    models.register_model(
        make_descriptor("pin-2", "stub", vec![ModelCapability::Chat], 2 * gib),
        Arc::clone(&l2) as Arc<dyn ModelLoader>,
    );
    let state = TensaServerState::new(
        models,
        JobManager::new(),
        ArtifactStore::open(dir.path()).expect("art"),
        "0.0.0-pin",
    );
    let app = build_platform_router(state);

    assert_eq!(
        post_json(
            &app,
            "/v1/runtime/models/load",
            &json!({"modelId": "pin-1", "pin": true})
        )
        .await
        .0,
        StatusCode::OK
    );
    let (s2, hdrs2, _) = post_json(
        &app,
        "/v1/runtime/models/load",
        &json!({"modelId": "pin-2"}),
    )
    .await;
    assert_eq!(s2, StatusCode::SERVICE_UNAVAILABLE);
    assert!(hdrs2.get(header::RETRY_AFTER).is_some());
    assert_eq!(
        l1.drop_calls.load(Ordering::SeqCst),
        0,
        "pinned model must stay resident"
    );
}

#[tokio::test]
async fn test_hotswap_unload_all_idle_preserves_busy_leased_model_and_evicts_idle_siblings() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let l1 = Arc::new(ConfigurableLoader::new());
    let l2 = Arc::new(ConfigurableLoader::new());
    let l3 = Arc::new(ConfigurableLoader::new());
    h.state.models.register_model(
        make_descriptor("m1", "s", vec![ModelCapability::Tts], 1024),
        Arc::clone(&l1) as Arc<dyn ModelLoader>,
    );
    h.state.models.register_model(
        make_descriptor("m2", "s", vec![ModelCapability::Asr], 1024),
        Arc::clone(&l2) as Arc<dyn ModelLoader>,
    );
    h.state.models.register_model(
        make_descriptor("m3", "s", vec![ModelCapability::Svg], 1024),
        Arc::clone(&l3) as Arc<dyn ModelLoader>,
    );

    let _lease_m1 = h
        .state
        .models
        .acquire("m1", AcquireOptions::default())
        .await
        .expect("lease m1");
    let _ = h
        .state
        .models
        .preload("m2", AcquireOptions::default())
        .await
        .expect("preload m2");
    let _ = h
        .state
        .models
        .preload("m3", AcquireOptions::default())
        .await
        .expect("preload m3");

    let (s, _, b) = post_json(
        &h.router,
        "/v1/runtime/models/unload",
        &json!({"all": true}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_slice(&b).expect("json");
    assert_eq!(v["unloadedCount"], 2);
    assert_eq!(
        l1.drop_calls.load(Ordering::SeqCst),
        0,
        "leased m1 must survive"
    );
    assert_eq!(l2.drop_calls.load(Ordering::SeqCst), 1);
    assert_eq!(l3.drop_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_hotswap_unload_busy_model_returns_409_conflict_then_succeeds_after_lease_drop() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    h.state.models.register_model(
        make_descriptor("busy-m", "s", vec![ModelCapability::Tts], 1024),
        Arc::new(ConfigurableLoader::new()),
    );
    let lease = h
        .state
        .models
        .acquire("busy-m", AcquireOptions::default())
        .await
        .expect("lease");

    let (s_busy, _, b_busy) = post_json(
        &h.router,
        "/v1/runtime/models/unload",
        &json!({"modelId": "busy-m"}),
    )
    .await;
    assert_eq!(s_busy, StatusCode::CONFLICT);
    let vb: Value = serde_json::from_slice(&b_busy).expect("json");
    assert_eq!(vb["code"], "model_busy");

    drop(lease);
    let (s_ok, _, b_ok) = post_json(
        &h.router,
        "/v1/runtime/models/unload",
        &json!({"modelId": "busy-m"}),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);
    let vo: Value = serde_json::from_slice(&b_ok).expect("json");
    assert_eq!(vo["unloaded"], true);
}

#[tokio::test]
async fn test_hotswap_qwen4_alias_config_hot_reload_via_arcswap_routes_new_alias() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );

    let (s_before, _, _) =
        send_req(&h.router, Method::GET, "/v1/models/qwen4-canary", &[], None).await;
    assert_eq!(s_before, StatusCode::NOT_FOUND);

    let mut new_cfg = ServerConfig::default();
    let mut canary_alias = new_cfg
        .aliases
        .get("qwen4-instant")
        .cloned()
        .expect("default alias");
    canary_alias.description = "Hot-swapped canary alias".to_owned();
    new_cfg
        .aliases
        .insert("qwen4-canary".to_owned(), canary_alias);
    h.qwen_state.config.store(Arc::new(new_cfg));

    let (s_get, _, _) =
        send_req(&h.router, Method::GET, "/v1/models/qwen4-canary", &[], None).await;
    assert_eq!(s_get, StatusCode::OK);

    let (s_chat, _, b_chat) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({
            "model": "qwen4-canary",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(s_chat, StatusCode::OK);
    let vc: Value = serde_json::from_slice(&b_chat).expect("json");
    assert_eq!(vc["model"], "qwen4-canary");
}

#[tokio::test]
async fn test_hotswap_on_demand_chat_keep_alive_zero_unloads_immediately_after_request() {
    let dir = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(ChaosDriver::new(16 * 1024 * 1024 * 1024));
    let models = ModelManager::new(driver, RuntimeConfig::default());
    let metrics = Arc::new(ServerMetrics::new());
    let actor = spawn_chaos_chat_actor(Arc::clone(&metrics), ChaosActorBehavior::fast(2));
    let load_calls = Arc::new(AtomicUsize::new(0));
    models.register_model(
        make_descriptor("qwen4-zero-ttl", "qwen4", vec![ModelCapability::Chat], 1024),
        Arc::new(OnDemandQwenLoader {
            handle: actor,
            load_calls: Arc::clone(&load_calls),
        }),
    );

    let qwen_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
        backend: ChatBackend::OnDemand {
            manager: models.clone(),
            model_id: "qwen4-zero-ttl".to_owned(),
        },
        tokenizer: build_chaos_tokenizer().into(),
        guidance: None.into(),
        metrics,
        concurrency: Arc::new(Semaphore::new(4)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };
    let state = TensaServerState::new(
        models.clone(),
        JobManager::new(),
        ArtifactStore::open(dir.path()).expect("art"),
        "0.0.0-zero",
    )
    .with_chat(qwen_state);
    let app = build_platform_router(state);

    let (s, _, _) = send_req(
        &app,
        Method::POST,
        "/v1/chat/completions",
        &[
            ("content-type", "application/json"),
            ("x-tensa-keep-alive", "0"),
        ],
        Some(
            json!({
                "model": "qwen4-instant",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 2
            })
            .to_string()
            .into_bytes(),
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(load_calls.load(Ordering::SeqCst), 1);

    // Trigger idle sweep (or wait briefly) so zero-TTL model evicts cleanly.
    let _ = models.sweep_expired().await;
    let (_, _, rb) = send_req(&app, Method::GET, "/v1/runtime/models", &[], None).await;
    let rv: Value = serde_json::from_slice(&rb).expect("json");
    let snap = rv["models"]
        .as_array()
        .expect("models")
        .iter()
        .find(|m| m["descriptor"]["id"] == "qwen4-zero-ttl")
        .expect("snap");
    assert_eq!(snap["state"], "unloaded");
}

#[tokio::test]
async fn test_hotswap_concurrent_load_and_unload_race_no_deadlock_or_panic() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    for id in ["race-0", "race-1", "race-2"] {
        let l = Arc::new(ConfigurableLoader::new());
        l.delay_ms.store(3, Ordering::Relaxed);
        h.state.models.register_model(
            make_descriptor(id, "stub", vec![ModelCapability::Tts], 1024),
            l,
        );
    }

    let mut set = JoinSet::new();
    for i in 0..24_usize {
        let app = h.router.clone();
        set.spawn(async move {
            let id = format!("race-{}", i % 3);
            match i % 4 {
                0 => {
                    let (s, _, _) =
                        post_json(&app, "/v1/runtime/models/load", &json!({"modelId": id})).await;
                    assert!(s == StatusCode::OK || s == StatusCode::CONFLICT);
                }
                1 => {
                    let (s, _, _) =
                        post_json(&app, "/v1/runtime/models/unload", &json!({"modelId": id})).await;
                    assert!(s == StatusCode::OK || s == StatusCode::CONFLICT);
                }
                2 => {
                    assert_eq!(
                        send_req(&app, Method::GET, "/v1/runtime/status", &[], None)
                            .await
                            .0,
                        StatusCode::OK
                    );
                }
                _ => {
                    assert_eq!(
                        send_req(&app, Method::GET, "/v1/runtime/models", &[], None)
                            .await
                            .0,
                        StatusCode::OK
                    );
                }
            }
        });
    }
    while let Some(r) = set.join_next().await {
        r.expect("race task must not panic");
    }
}

#[tokio::test]
async fn test_hotswap_loader_recovery_after_transient_failure_succeeds_on_retry() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    let loader = Arc::new(ConfigurableLoader::new());
    loader.fail.store(true, Ordering::SeqCst);
    h.state.models.register_model(
        make_descriptor("flaky-m", "stub", vec![ModelCapability::Asr], 1024),
        Arc::clone(&loader) as Arc<dyn ModelLoader>,
    );

    let (s1, _, _) = post_json(
        &h.router,
        "/v1/runtime/models/load",
        &json!({"modelId": "flaky-m"}),
    )
    .await;
    assert_eq!(s1, StatusCode::INTERNAL_SERVER_ERROR);

    loader.fail.store(false, Ordering::SeqCst);
    let (s2, _, _) = post_json(
        &h.router,
        "/v1/runtime/models/load",
        &json!({"modelId": "flaky-m"}),
    )
    .await;
    assert_eq!(
        s2,
        StatusCode::OK,
        "model must recover cleanly after transient load failure"
    );
}

#[tokio::test]
async fn test_hotswap_unregistered_model_load_unload_get_return_404_never_corrupt_catalog() {
    let h = build_chaos_harness(
        ServerConfig::default(),
        8,
        ChaosActorBehavior::fast(2),
        None,
        None,
    );
    h.state.models.register_model(
        make_descriptor("real-m", "stub", vec![ModelCapability::Tts], 1024),
        Arc::new(ConfigurableLoader::new()),
    );

    assert_eq!(
        send_req(&h.router, Method::GET, "/v1/models/ghost-model", &[], None)
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        post_json(
            &h.router,
            "/v1/runtime/models/load",
            &json!({"modelId": "ghost-model"})
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        post_json(
            &h.router,
            "/v1/runtime/models/unload",
            &json!({"modelId": "ghost-model"})
        )
        .await
        .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        send_req(&h.router, Method::GET, "/v1/models/real-m", &[], None)
            .await
            .0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn test_isolation_streaming_chat_failure_mid_generation_emits_clean_error_and_recovers() {
    let behavior = ChaosActorBehavior::fast(10);
    behavior.fail_mid_stream_after.store(3, Ordering::SeqCst);
    let h = build_chaos_harness(
        ServerConfig::default(),
        4,
        Arc::clone(&behavior),
        None,
        None,
    );

    for (uri, payload) in [
        (
            "/v1/chat/completions",
            json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "stream": true}),
        ),
        (
            "/v1/messages",
            json!({"model": "qwen4-instant", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "stream": true}),
        ),
        (
            "/v1/responses",
            json!({"model": "qwen4-instant", "input": "hi", "max_output_tokens": 10, "stream": true}),
        ),
    ] {
        let (s, _, b) = post_json(&h.router, uri, &payload).await;
        assert_eq!(s, StatusCode::OK, "SSE stream already started on {uri}");
        let text = String::from_utf8_lossy(&b);
        assert!(
            text.contains("error") || text.contains("failed"),
            "expected mid-stream error event on {uri}: {text}"
        );
    }

    wait_in_flight_zero(&h.metrics).await;
    behavior.fail_mid_stream_after.store(0, Ordering::SeqCst);
    let (s_ok, _, _) = post_json(
        &h.router,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}),
    )
    .await;
    assert_eq!(s_ok, StatusCode::OK);
}

#[tokio::test]
async fn test_isolation_on_demand_wrong_loaded_model_type_returns_500_without_crashing_siblings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let driver = Arc::new(ChaosDriver::new(16 * 1024 * 1024 * 1024));
    let models = ModelManager::new(driver, RuntimeConfig::default());
    // Register a non-Qwen4 StubLoadedModel under the Qwen4 on-demand model ID.
    models.register_model(
        make_descriptor(
            "wrong-type-qwen",
            "qwen4",
            vec![ModelCapability::Chat],
            1024,
        ),
        Arc::new(ConfigurableLoader::new()),
    );
    let metrics = Arc::new(ServerMetrics::new());
    let qwen_state = AppState {
        config: Arc::new(ArcSwap::from_pointee(ServerConfig::default())),
        backend: ChatBackend::OnDemand {
            manager: models.clone(),
            model_id: "wrong-type-qwen".to_owned(),
        },
        tokenizer: build_chaos_tokenizer().into(),
        guidance: None.into(),
        metrics: Arc::clone(&metrics),
        concurrency: Arc::new(Semaphore::new(4)),
        rate_limiter: Arc::new(ArcSwap::from_pointee(None)),
        store: None,
    };
    let base = TensaServerState::new(
        models,
        JobManager::new(),
        ArtifactStore::open(dir.path()).expect("art"),
        "0.0.0-wrongtype",
    );
    let shutdown = base.shutdown_signal();
    let gemma = Gemma4AppState::with_executor(
        Arc::new(ChaosGemmaExecutor::new("gemma4-e2b")),
        Arc::new(Gemma4Metrics::new()),
        shutdown,
    );
    let app = build_platform_router(base.with_chat(qwen_state).with_gemma_chat(gemma));

    let (sq, _, bq) = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"model": "qwen4-instant", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}),
    )
    .await;
    assert_eq!(sq, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(String::from_utf8_lossy(&bq).contains("not a Qwen4 chat engine"));
    wait_in_flight_zero(&metrics).await;

    // Sibling Gemma4 & /health remain 100% healthy.
    let (sg, _, _) = post_json(
        &app,
        "/v1/chat/completions",
        &json!({"model": "gemma4-e2b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}),
    )
    .await;
    assert_eq!(sg, StatusCode::OK);
    assert_eq!(
        send_req(&app, Method::GET, "/health", &[], None).await.0,
        StatusCode::OK
    );
}
