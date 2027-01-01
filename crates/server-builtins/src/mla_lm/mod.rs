//! Native MLA-LM (`deepseek_v2`, `deepseek_v3`, `moonlight`) absorbed Multi-Head Latent
//! Attention + DeepSeekMoE chat server backend integrated with [`tensa_runtime::ModelManager`]
//! and [`crate::chat_runtime`] (`clade:RFC-176`, `clade:DES-604`).
//!
//! Exposes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) endpoints backed by on-demand loading, RAII
//! [`tensa_runtime::ModelLease`] protection, bounded concurrency (`429 Overloaded`), cooperative
//! cancellation, $O(1)$ latent KV prefix reuse, and Prometheus telemetry.
#![forbid(unsafe_code)]

pub mod engine;
pub mod protocol;

use std::{
    any::Any,
    collections::BTreeMap,
    fmt,
    ops::Deref,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::{Duration, Instant},
};

use tensa_core::Backend;
use tensa_mla_lm::MlaLmBackend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::ShutdownSignal;
use tokio::sync::{Semaphore, mpsc};

pub use self::engine::{
    MlaLmDelta, MlaLmEngine, MlaLmGenerationOptions, MlaLmGenerationResult, MlaLmMessage,
    MlaLmPromptEncoder, MlaLmRole,
};
use crate::chat_runtime::{
    ChatApiError, ChatBoxFuture, ChatEngineBackend, ChatMetricsCounters, QueueGuard,
};

/// Default maximum HTTP request body size for MLA-LM chat requests (16 MiB).
pub const DEFAULT_MLA_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum logical context window when not explicitly configured.
pub const DEFAULT_MLA_MAX_CONTEXT: usize = 32_768;

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 32;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`MlaLmExecutor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;

/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type MlaLmApiError = ChatApiError;

/// Lock-free Prometheus telemetry registry for MLA-LM inference.
#[derive(Debug, Default)]
pub struct MlaLmMetrics {
    inner: ChatMetricsCounters,
}

impl Deref for MlaLmMetrics {
    type Target = ChatMetricsCounters;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl MlaLmMetrics {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &MlaLmGenerationResult, elapsed: Duration) {
        self.inner.record_generation(
            res.prompt_tokens,
            res.cached_prompt_tokens,
            res.completion_tokens,
            (res.ttft_ms as f64) / 1000.0,
            elapsed.as_secs_f64(),
            res.finish_reason == crate::chat_runtime::ChatFinishReason::Cancelled,
        );
    }

    /// Renders metrics in Prometheus exposition text format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        self.inner.render_prometheus("mla_lm")
    }
}

/// GPU-resident MLA-LM chat model managed by [`ModelManager`].
pub struct LoadedMlaLmModel {
    /// Serialized exclusively inside `spawn_blocking` (never held across `.await`).
    engine: Option<Arc<Mutex<MlaLmEngine<tensa::DefaultBackend>>>>,
    prompt_encoder: MlaLmPromptEncoder,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<MlaLmMetrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedMlaLmModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedMlaLmModel")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.engine.is_some())
            .finish()
    }
}

impl LoadedMlaLmModel {
    fn engine(&self) -> Option<Arc<Mutex<MlaLmEngine<tensa::DefaultBackend>>>> {
        self.engine.as_ref().map(Arc::clone)
    }

    fn prompt_encoder(&self) -> MlaLmPromptEncoder {
        self.prompt_encoder.clone()
    }
}

impl Drop for LoadedMlaLmModel {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.engine.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl LoadedModel for LoadedMlaLmModel {
    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] loading an absorbed MLA-LM checkpoint onto [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct MlaLmModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    metrics: Arc<MlaLmMetrics>,
}

impl MlaLmModelLoader {
    /// Creates an on-demand loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        metrics: Arc<MlaLmMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            metrics,
        }
    }
}

impl ModelLoader for MlaLmModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let engine = self
            .backend
            .with_autoreleasepool(|| {
                MlaLmEngine::load(Arc::clone(&self.backend), &model_dir, self.max_context)
            })
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;
        let memory_bytes = engine.resident_bytes();
        let prompt_encoder = engine.prompt_encoder();
        let cfg = engine.config();
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert("model_type".to_owned(), cfg.model_type.clone());
        runtime_metadata.insert("kv_lora_rank".to_owned(), cfg.kv_lora_rank.to_string());
        runtime_metadata.insert("max_ctx".to_owned(), engine.max_context().to_string());
        runtime_metadata.insert(
            "n_routed_experts".to_owned(),
            cfg.n_routed_experts.to_string(),
        );
        self.metrics.set_active_gpu_bytes(memory_bytes);
        Ok(Box::new(LoadedMlaLmModel {
            engine: Some(Arc::new(Mutex::new(engine))),
            prompt_encoder,
            backend: Arc::clone(&self.backend),
            metrics: Arc::clone(&self.metrics),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
        }))
    }
}

/// Chat generation request payload passed to [`MlaLmExecutor`].
#[derive(Debug, Clone)]
pub struct MlaLmChatInput {
    /// Conversation messages.
    pub messages: Vec<MlaLmMessage>,
    /// Decoding options.
    pub options: MlaLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Raw text completion request payload passed to [`MlaLmExecutor`].
#[derive(Debug, Clone)]
pub struct MlaLmCompletionInput {
    /// Raw text prompt.
    pub prompt: String,
    /// Decoding options.
    pub options: MlaLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Streaming event sent from the inference worker to the HTTP SSE responder.
#[derive(Debug)]
pub enum MlaLmStreamEvent {
    /// Incremental output delta.
    Delta(MlaLmDelta),
    /// Final completion summary.
    Done(MlaLmGenerationResult),
    /// Terminal error.
    Error(MlaLmApiError),
}

/// Object-safe async execution interface implemented by [`OnDemandMlaLmExecutor`] (production
/// GPU `ModelManager`) and [`DirectMlaLmExecutor<B>`] (direct CPU/Metal/CUDA engines in tests).
pub trait MlaLmExecutor: fmt::Debug + Send + Sync + 'static {
    /// Non-streaming chat completion.
    fn generate_chat(
        &self,
        input: MlaLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<MlaLmGenerationResult, MlaLmApiError>>;

    /// Streaming chat completion.
    fn generate_chat_stream(
        &self,
        input: MlaLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError>>;

    /// Non-streaming raw text completion.
    fn generate_completion(
        &self,
        input: MlaLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<MlaLmGenerationResult, MlaLmApiError>>;

    /// Streaming raw text completion.
    fn generate_completion_stream(
        &self,
        input: MlaLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError>>;

    /// Counts prompt tokens for a chat conversation.
    fn count_chat_tokens(
        &self,
        messages: Vec<MlaLmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, MlaLmApiError>>;
}

fn run_engine_blocking<B: MlaLmBackend>(
    engine: &Arc<Mutex<MlaLmEngine<B>>>,
    prompt_tokens: &[u32],
    opts: &MlaLmGenerationOptions,
    cancel: &AtomicBool,
    metrics: &MlaLmMetrics,
    on_delta: impl FnMut(MlaLmDelta),
) -> Result<MlaLmGenerationResult, MlaLmApiError> {
    let started = Instant::now();
    let mut guard = engine
        .lock()
        .map_err(|_| MlaLmApiError::internal("MLA-LM engine mutex poisoned"))?;
    let res = guard.generate_tokens(prompt_tokens, opts, cancel, on_delta)?;
    metrics.record_generation(&res, started.elapsed());
    Ok(res)
}

#[derive(Debug)]
struct OnDemandMlaLmExecutor {
    models: ModelManager,
    model_id: String,
    metrics: Arc<MlaLmMetrics>,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
}

impl OnDemandMlaLmExecutor {
    fn acquire_queue_slot(&self) -> Result<QueueGuard, MlaLmApiError> {
        QueueGuard::try_acquire(
            &self.queued,
            MAX_QUEUED_REQUESTS,
            "MLA-LM request queue full; retry shortly",
        )
    }

    async fn acquire_engine(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<Mutex<MlaLmEngine<tensa::DefaultBackend>>>,
            MlaLmPromptEncoder,
        ),
        MlaLmApiError,
    > {
        let lease = self
            .models
            .acquire(
                &self.model_id,
                AcquireOptions {
                    keep_alive,
                    pin: false,
                },
            )
            .await
            .map_err(ChatApiError::from_runtime_error)?;
        let loaded = lease
            .downcast_ref::<LoadedMlaLmModel>()
            .ok_or_else(|| MlaLmApiError::internal("unexpected loaded model type"))?;
        let engine = loaded
            .engine()
            .ok_or_else(|| MlaLmApiError::internal("MLA-LM model already unloaded"))?;
        let encoder = loaded.prompt_encoder();
        Ok((lease, engine, encoder))
    }

    async fn run_non_streaming(
        &self,
        prompt_tokens_fn: impl FnOnce(&MlaLmPromptEncoder) -> Result<Vec<u32>, MlaLmApiError>,
        opts: MlaLmGenerationOptions,
        keep_alive: Option<Duration>,
        cancel: Arc<AtomicBool>,
    ) -> Result<MlaLmGenerationResult, MlaLmApiError> {
        let _queue_guard = self.acquire_queue_slot()?;
        let (lease, engine, encoder) = self.acquire_engine(keep_alive).await?;
        let prompt_tokens = prompt_tokens_fn(&encoder)?;
        let metrics = Arc::clone(&self.metrics);
        tokio::task::spawn_blocking(move || {
            let _lease_guard = lease;
            run_engine_blocking(&engine, &prompt_tokens, &opts, &cancel, &metrics, |_| {})
        })
        .await
        .map_err(|e| MlaLmApiError::internal(format!("MLA-LM worker panicked: {e}")))?
    }

    async fn run_streaming(
        &self,
        prompt_tokens_fn: impl FnOnce(&MlaLmPromptEncoder) -> Result<Vec<u32>, MlaLmApiError>,
        opts: MlaLmGenerationOptions,
        keep_alive: Option<Duration>,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError> {
        let queue_guard = self.acquire_queue_slot()?;
        let (lease, engine, encoder) = self.acquire_engine(keep_alive).await?;
        let prompt_tokens = prompt_tokens_fn(&encoder)?;
        let metrics = Arc::clone(&self.metrics);
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
        tokio::task::spawn_blocking(move || {
            let _queue_guard = queue_guard;
            let _lease_guard = lease;
            let res = run_engine_blocking(&engine, &prompt_tokens, &opts, &cancel, &metrics, |d| {
                let _ = tx.blocking_send(MlaLmStreamEvent::Delta(d));
            });
            match res {
                Ok(done) => {
                    let _ = tx.blocking_send(MlaLmStreamEvent::Done(done));
                }
                Err(err) => {
                    let _ = tx.blocking_send(MlaLmStreamEvent::Error(err));
                }
            }
        });
        Ok(rx)
    }
}

impl MlaLmExecutor for OnDemandMlaLmExecutor {
    fn generate_chat(
        &self,
        input: MlaLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<MlaLmGenerationResult, MlaLmApiError>> {
        Box::pin(async move {
            let enable_thinking = input.options.enable_thinking;
            let messages = input.messages;
            self.run_non_streaming(
                move |enc| enc.encode_chat(&messages, enable_thinking),
                input.options,
                input.keep_alive,
                cancel,
            )
            .await
        })
    }

    fn generate_chat_stream(
        &self,
        input: MlaLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError>> {
        Box::pin(async move {
            let enable_thinking = input.options.enable_thinking;
            let messages = input.messages;
            self.run_streaming(
                move |enc| enc.encode_chat(&messages, enable_thinking),
                input.options,
                input.keep_alive,
                cancel,
            )
            .await
        })
    }

    fn generate_completion(
        &self,
        input: MlaLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<MlaLmGenerationResult, MlaLmApiError>> {
        Box::pin(async move {
            let prompt = input.prompt;
            self.run_non_streaming(
                move |enc| enc.encode(&prompt),
                input.options,
                input.keep_alive,
                cancel,
            )
            .await
        })
    }

    fn generate_completion_stream(
        &self,
        input: MlaLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError>> {
        Box::pin(async move {
            let prompt = input.prompt;
            self.run_streaming(
                move |enc| enc.encode(&prompt),
                input.options,
                input.keep_alive,
                cancel,
            )
            .await
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<MlaLmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, MlaLmApiError>> {
        Box::pin(async move {
            let _permit = self
                .count_sem
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| MlaLmApiError::internal("token counter closed"))?;
            let (_lease, _engine, encoder) = self.acquire_engine(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                encoder
                    .encode_chat(&messages, enable_thinking)
                    .map(|ids| ids.len())
            })
            .await
            .map_err(|e| MlaLmApiError::internal(format!("token count task panicked: {e}")))?
        })
    }
}

/// Direct backend-generic [`MlaLmExecutor`] wrapping a resident [`MlaLmEngine<B>`] (works on
/// `CpuContext`, `MetalContext`, and `CudaContext` without requiring `ModelManager`).
pub struct DirectMlaLmExecutor<B: MlaLmBackend> {
    engine: Arc<Mutex<MlaLmEngine<B>>>,
    encoder: MlaLmPromptEncoder,
    metrics: Arc<MlaLmMetrics>,
}

impl<B: MlaLmBackend> fmt::Debug for DirectMlaLmExecutor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectMlaLmExecutor")
            .field("encoder", &self.encoder)
            .finish_non_exhaustive()
    }
}

impl<B: MlaLmBackend> DirectMlaLmExecutor<B> {
    /// Wraps an initialized [`MlaLmEngine<B>`] for direct HTTP/SSE execution.
    #[must_use]
    pub fn new(engine: MlaLmEngine<B>, metrics: Arc<MlaLmMetrics>) -> Self {
        let encoder = engine.prompt_encoder();
        Self {
            engine: Arc::new(Mutex::new(engine)),
            encoder,
            metrics,
        }
    }
}

impl<B: MlaLmBackend + 'static> MlaLmExecutor for DirectMlaLmExecutor<B> {
    fn generate_chat(
        &self,
        input: MlaLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<MlaLmGenerationResult, MlaLmApiError>> {
        Box::pin(async move {
            let prompt_tokens = self
                .encoder
                .encode_chat(&input.messages, input.options.enable_thinking)?;
            let engine = Arc::clone(&self.engine);
            let metrics = Arc::clone(&self.metrics);
            tokio::task::spawn_blocking(move || {
                run_engine_blocking(
                    &engine,
                    &prompt_tokens,
                    &input.options,
                    &cancel,
                    &metrics,
                    |_| {},
                )
            })
            .await
            .map_err(|e| MlaLmApiError::internal(format!("MLA-LM worker panicked: {e}")))?
        })
    }

    fn generate_chat_stream(
        &self,
        input: MlaLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError>> {
        Box::pin(async move {
            let prompt_tokens = self
                .encoder
                .encode_chat(&input.messages, input.options.enable_thinking)?;
            let engine = Arc::clone(&self.engine);
            let metrics = Arc::clone(&self.metrics);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            tokio::task::spawn_blocking(move || {
                let res = run_engine_blocking(
                    &engine,
                    &prompt_tokens,
                    &input.options,
                    &cancel,
                    &metrics,
                    |d| {
                        let _ = tx.blocking_send(MlaLmStreamEvent::Delta(d));
                    },
                );
                match res {
                    Ok(done) => {
                        let _ = tx.blocking_send(MlaLmStreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(MlaLmStreamEvent::Error(err));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn generate_completion(
        &self,
        input: MlaLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<MlaLmGenerationResult, MlaLmApiError>> {
        Box::pin(async move {
            let prompt_tokens = self.encoder.encode(&input.prompt)?;
            let engine = Arc::clone(&self.engine);
            let metrics = Arc::clone(&self.metrics);
            tokio::task::spawn_blocking(move || {
                run_engine_blocking(
                    &engine,
                    &prompt_tokens,
                    &input.options,
                    &cancel,
                    &metrics,
                    |_| {},
                )
            })
            .await
            .map_err(|e| MlaLmApiError::internal(format!("MLA-LM worker panicked: {e}")))?
        })
    }

    fn generate_completion_stream(
        &self,
        input: MlaLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<MlaLmStreamEvent>, MlaLmApiError>> {
        Box::pin(async move {
            let prompt_tokens = self.encoder.encode(&input.prompt)?;
            let engine = Arc::clone(&self.engine);
            let metrics = Arc::clone(&self.metrics);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            tokio::task::spawn_blocking(move || {
                let res = run_engine_blocking(
                    &engine,
                    &prompt_tokens,
                    &input.options,
                    &cancel,
                    &metrics,
                    |d| {
                        let _ = tx.blocking_send(MlaLmStreamEvent::Delta(d));
                    },
                );
                match res {
                    Ok(done) => {
                        let _ = tx.blocking_send(MlaLmStreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(MlaLmStreamEvent::Error(err));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<MlaLmMessage>,
        enable_thinking: bool,
        _keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, MlaLmApiError>> {
        Box::pin(async move {
            self.encoder
                .encode_chat(&messages, enable_thinking)
                .map(|ids| ids.len())
        })
    }
}

/// Shared application state attached to `tensa-server` for MLA-LM chat endpoints.
#[derive(Debug, Clone)]
pub struct MlaLmAppState {
    /// Registered canonical model identifier.
    pub model_id: String,
    /// Execution backend (on-demand `ModelManager` or direct engine).
    pub executor: Arc<dyn MlaLmExecutor>,
    /// Lock-free Prometheus telemetry registry.
    pub metrics: Arc<MlaLmMetrics>,
    /// Maximum accepted HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Host shutdown broadcast signal.
    pub shutdown: ShutdownSignal,
}

impl MlaLmAppState {
    /// Constructs an on-demand MLA-LM application state backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        models: ModelManager,
        model_id: String,
        metrics: Arc<MlaLmMetrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandMlaLmExecutor {
            models,
            model_id: model_id.clone(),
            metrics: Arc::clone(&metrics),
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
        });
        Self::with_executor(model_id, executor, metrics, max_body_bytes, shutdown)
    }

    /// Constructs an MLA-LM application state backed by a custom [`MlaLmExecutor`].
    #[must_use]
    pub fn with_executor(
        model_id: String,
        executor: Arc<dyn MlaLmExecutor>,
        metrics: Arc<MlaLmMetrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        Self {
            model_id,
            executor,
            metrics,
            max_body_bytes,
            shutdown,
        }
    }

    /// Returns `true` when `requested` targets this MLA-LM checkpoint or a DeepSeek/Moonlight
    /// alias.
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        let trimmed = requested.trim();
        if trimmed == self.model_id {
            return true;
        }
        let lower = trimmed.to_ascii_lowercase();
        lower == "mla-lm"
            || lower.starts_with("deepseek-v2")
            || lower.starts_with("deepseek-v3")
            || lower.starts_with("deepseek-r1")
            || lower.starts_with("moonlight")
    }
}

impl ChatEngineBackend for MlaLmAppState {
    fn family(&self) -> &'static str {
        "mla-lm"
    }

    fn default_model_id(&self) -> &str {
        &self.model_id
    }

    fn matches_model(&self, requested: &str) -> bool {
        Self::matches_model(self, requested)
    }

    fn metrics(&self) -> &ChatMetricsCounters {
        &self.metrics
    }

    fn shutdown_signal(&self) -> &ShutdownSignal {
        &self.shutdown
    }
}
