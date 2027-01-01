//! Native declarative CausalLM (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `mixtral`,
//! `glm4`, `chatglm`, `gemma2`, `gemma3`) chat server backend powered by
//! [`tensa_model_kit::BlueprintDecoderModel`] and [`crate::chat_runtime`].
//!
//! Exposes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) endpoints backed by on-demand loading, RAII
//! [`tensa_runtime::ModelLease`] protection, bounded concurrency (`429 Overloaded`), cooperative
//! cancellation, $O(1)$ KV prefix reuse, and Prometheus telemetry.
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

use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::ShutdownSignal;
use tokio::sync::{Semaphore, mpsc};

pub use self::engine::{
    BlueprintLmDelta, BlueprintLmEngine, BlueprintLmGenerationOptions, BlueprintLmGenerationResult,
    BlueprintLmMessage, BlueprintLmRole, BlueprintPromptEncoder,
};
use crate::chat_runtime::{
    ChatApiError, ChatBoxFuture, ChatEngineBackend, ChatMetricsCounters, QueueGuard,
};

/// Default maximum HTTP request body size for Blueprint LM chat requests (16 MiB).
pub const DEFAULT_BLUEPRINT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum logical context window when not explicitly configured.
pub const DEFAULT_BLUEPRINT_MAX_CONTEXT: usize = 32_768;

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 32;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`BlueprintLmExecutor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;

/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type BlueprintLmApiError = ChatApiError;

/// Lock-free Prometheus telemetry registry for Blueprint LM inference.
#[derive(Debug, Default)]
pub struct BlueprintLmMetrics {
    inner: ChatMetricsCounters,
}

impl Deref for BlueprintLmMetrics {
    type Target = ChatMetricsCounters;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl BlueprintLmMetrics {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &BlueprintLmGenerationResult, elapsed: Duration) {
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
        self.inner.render_prometheus("blueprint_lm")
    }
}

/// GPU-resident Blueprint LM chat model managed by [`ModelManager`].
pub struct LoadedBlueprintLmModel {
    /// Serialized exclusively inside `spawn_blocking` (never held across `.await`).
    engine: Option<Arc<Mutex<BlueprintLmEngine<tensa::DefaultBackend>>>>,
    prompt_encoder: BlueprintPromptEncoder,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<BlueprintLmMetrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedBlueprintLmModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedBlueprintLmModel")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.engine.is_some())
            .finish()
    }
}

impl LoadedBlueprintLmModel {
    fn engine(&self) -> Option<Arc<Mutex<BlueprintLmEngine<tensa::DefaultBackend>>>> {
        self.engine.as_ref().map(Arc::clone)
    }

    fn prompt_encoder(&self) -> BlueprintPromptEncoder {
        self.prompt_encoder.clone()
    }
}

impl Drop for LoadedBlueprintLmModel {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.engine.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl LoadedModel for LoadedBlueprintLmModel {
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

/// On-demand [`ModelLoader`] loading a declarative Blueprint LM checkpoint onto
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct BlueprintLmModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    default_quant: LoadTimeQuantBits,
    metrics: Arc<BlueprintLmMetrics>,
}

impl BlueprintLmModelLoader {
    /// Creates an on-demand loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
        metrics: Arc<BlueprintLmMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            default_quant,
            metrics,
        }
    }
}

impl ModelLoader for BlueprintLmModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let engine = self
            .backend
            .with_autoreleasepool(|| {
                BlueprintLmEngine::load_gpu(
                    Arc::clone(&self.backend),
                    &model_dir,
                    self.max_context,
                    self.default_quant,
                )
            })
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;
        let memory_bytes = engine.resident_bytes();
        let prompt_encoder = engine.prompt_encoder();
        let bp = engine.blueprint();
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert("engine".to_owned(), "tensa-model-kit-blueprint".to_owned());
        runtime_metadata.insert("model_type".to_owned(), bp.model_type.clone());
        runtime_metadata.insert("family".to_owned(), format!("{:?}", bp.family));
        runtime_metadata.insert("layers".to_owned(), bp.num_layers().to_string());
        runtime_metadata.insert("max_ctx".to_owned(), engine.max_context().to_string());
        self.metrics.set_active_gpu_bytes(memory_bytes);
        Ok(Box::new(LoadedBlueprintLmModel {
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

/// Chat generation request payload passed to [`BlueprintLmExecutor`].
#[derive(Debug, Clone)]
pub struct BlueprintLmChatInput {
    /// Conversation messages.
    pub messages: Vec<BlueprintLmMessage>,
    /// Decoding options.
    pub options: BlueprintLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Raw text completion request payload passed to [`BlueprintLmExecutor`].
#[derive(Debug, Clone)]
pub struct BlueprintLmCompletionInput {
    /// Raw text prompt.
    pub prompt: String,
    /// Decoding options.
    pub options: BlueprintLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Streaming event sent from the inference worker to the HTTP SSE responder.
#[derive(Debug)]
pub enum BlueprintLmStreamEvent {
    /// Incremental output delta.
    Delta(BlueprintLmDelta),
    /// Final completion summary.
    Done(BlueprintLmGenerationResult),
    /// Terminal error.
    Error(BlueprintLmApiError),
}

/// Object-safe async execution interface implemented by [`OnDemandBlueprintLmExecutor`]
/// (production GPU `ModelManager`) and [`DirectBlueprintLmExecutor<B>`] (direct CPU/Metal/CUDA
/// engines in tests).
pub trait BlueprintLmExecutor: fmt::Debug + Send + Sync + 'static {
    /// Non-streaming chat completion.
    fn generate_chat(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<BlueprintLmGenerationResult, BlueprintLmApiError>>;

    /// Streaming chat completion.
    fn generate_chat_stream(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError>>;

    /// Non-streaming raw text completion.
    fn generate_completion(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<BlueprintLmGenerationResult, BlueprintLmApiError>>;

    /// Streaming raw text completion.
    fn generate_completion_stream(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError>>;

    /// Counts prompt tokens for a chat conversation.
    fn count_chat_tokens(
        &self,
        messages: Vec<BlueprintLmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, BlueprintLmApiError>>;
}

fn run_engine_blocking<B: Backend>(
    engine: &Arc<Mutex<BlueprintLmEngine<B>>>,
    prompt_tokens: &[u32],
    opts: &BlueprintLmGenerationOptions,
    cancel: &AtomicBool,
    metrics: &BlueprintLmMetrics,
    on_delta: impl FnMut(BlueprintLmDelta),
) -> Result<BlueprintLmGenerationResult, BlueprintLmApiError> {
    let started = Instant::now();
    let mut guard = engine
        .lock()
        .map_err(|_| BlueprintLmApiError::internal("Blueprint LM engine mutex poisoned"))?;
    let res = guard.generate_tokens(prompt_tokens, opts, cancel, on_delta)?;
    metrics.record_generation(&res, started.elapsed());
    Ok(res)
}

#[derive(Debug)]
struct OnDemandBlueprintLmExecutor {
    models: ModelManager,
    model_id: String,
    metrics: Arc<BlueprintLmMetrics>,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
}

impl OnDemandBlueprintLmExecutor {
    fn acquire_queue_slot(&self) -> Result<QueueGuard, BlueprintLmApiError> {
        QueueGuard::try_acquire(
            &self.queued,
            MAX_QUEUED_REQUESTS,
            "Blueprint LM request queue full; retry shortly",
        )
    }

    async fn acquire_engine(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<Mutex<BlueprintLmEngine<tensa::DefaultBackend>>>,
            BlueprintPromptEncoder,
        ),
        BlueprintLmApiError,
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
            .downcast_ref::<LoadedBlueprintLmModel>()
            .ok_or_else(|| BlueprintLmApiError::internal("unexpected loaded model type"))?;
        let engine = loaded
            .engine()
            .ok_or_else(|| BlueprintLmApiError::internal("Blueprint LM model already unloaded"))?;
        let encoder = loaded.prompt_encoder();
        Ok((lease, engine, encoder))
    }

    async fn run_non_streaming(
        &self,
        prompt_tokens_fn: impl FnOnce(&BlueprintPromptEncoder) -> Result<Vec<u32>, BlueprintLmApiError>,
        opts: BlueprintLmGenerationOptions,
        keep_alive: Option<Duration>,
        cancel: Arc<AtomicBool>,
    ) -> Result<BlueprintLmGenerationResult, BlueprintLmApiError> {
        let _queue_guard = self.acquire_queue_slot()?;
        let (lease, engine, encoder) = self.acquire_engine(keep_alive).await?;
        let prompt_tokens = prompt_tokens_fn(&encoder)?;
        let metrics = Arc::clone(&self.metrics);
        tokio::task::spawn_blocking(move || {
            let _lease_guard = lease;
            run_engine_blocking(&engine, &prompt_tokens, &opts, &cancel, &metrics, |_| {})
        })
        .await
        .map_err(|e| BlueprintLmApiError::internal(format!("Blueprint LM worker panicked: {e}")))?
    }

    async fn run_streaming(
        &self,
        prompt_tokens_fn: impl FnOnce(&BlueprintPromptEncoder) -> Result<Vec<u32>, BlueprintLmApiError>,
        opts: BlueprintLmGenerationOptions,
        keep_alive: Option<Duration>,
        cancel: Arc<AtomicBool>,
    ) -> Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError> {
        let queue_guard = self.acquire_queue_slot()?;
        let (lease, engine, encoder) = self.acquire_engine(keep_alive).await?;
        let prompt_tokens = prompt_tokens_fn(&encoder)?;
        let metrics = Arc::clone(&self.metrics);
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
        tokio::task::spawn_blocking(move || {
            let _queue_guard = queue_guard;
            let _lease_guard = lease;
            let res = run_engine_blocking(&engine, &prompt_tokens, &opts, &cancel, &metrics, |d| {
                let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
            });
            match res {
                Ok(done) => {
                    let _ = tx.blocking_send(BlueprintLmStreamEvent::Done(done));
                }
                Err(err) => {
                    let _ = tx.blocking_send(BlueprintLmStreamEvent::Error(err));
                }
            }
        });
        Ok(rx)
    }
}

impl BlueprintLmExecutor for OnDemandBlueprintLmExecutor {
    fn generate_chat(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<BlueprintLmGenerationResult, BlueprintLmApiError>> {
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
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError>> {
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
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<BlueprintLmGenerationResult, BlueprintLmApiError>> {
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
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError>> {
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
        messages: Vec<BlueprintLmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, BlueprintLmApiError>> {
        Box::pin(async move {
            let _permit = self
                .count_sem
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| BlueprintLmApiError::internal("token counter closed"))?;
            let (_lease, _engine, encoder) = self.acquire_engine(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                encoder
                    .encode_chat(&messages, enable_thinking)
                    .map(|ids| ids.len())
            })
            .await
            .map_err(|e| BlueprintLmApiError::internal(format!("token count task panicked: {e}")))?
        })
    }
}

/// Direct backend-generic [`BlueprintLmExecutor`] wrapping a resident [`BlueprintLmEngine<B>`]
/// (works on `CpuContext`, `MetalContext`, and `CudaContext` without requiring `ModelManager`).
pub struct DirectBlueprintLmExecutor<B: Backend> {
    engine: Arc<Mutex<BlueprintLmEngine<B>>>,
    encoder: BlueprintPromptEncoder,
    metrics: Arc<BlueprintLmMetrics>,
}

impl<B: Backend> fmt::Debug for DirectBlueprintLmExecutor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectBlueprintLmExecutor")
            .field("encoder", &self.encoder)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DirectBlueprintLmExecutor<B> {
    /// Wraps an initialized [`BlueprintLmEngine<B>`] for direct HTTP/SSE execution.
    #[must_use]
    pub fn new(engine: BlueprintLmEngine<B>, metrics: Arc<BlueprintLmMetrics>) -> Self {
        let encoder = engine.prompt_encoder();
        Self {
            engine: Arc::new(Mutex::new(engine)),
            encoder,
            metrics,
        }
    }
}

impl<B: Backend + 'static> BlueprintLmExecutor for DirectBlueprintLmExecutor<B> {
    fn generate_chat(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<BlueprintLmGenerationResult, BlueprintLmApiError>> {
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
            .map_err(|e| {
                BlueprintLmApiError::internal(format!("Blueprint LM worker panicked: {e}"))
            })?
        })
    }

    fn generate_chat_stream(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError>> {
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
                        let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
                    },
                );
                match res {
                    Ok(done) => {
                        let _ = tx.blocking_send(BlueprintLmStreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(BlueprintLmStreamEvent::Error(err));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn generate_completion(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<BlueprintLmGenerationResult, BlueprintLmApiError>> {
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
            .map_err(|e| {
                BlueprintLmApiError::internal(format!("Blueprint LM worker panicked: {e}"))
            })?
        })
    }

    fn generate_completion_stream(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, BlueprintLmApiError>> {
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
                        let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
                    },
                );
                match res {
                    Ok(done) => {
                        let _ = tx.blocking_send(BlueprintLmStreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(BlueprintLmStreamEvent::Error(err));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<BlueprintLmMessage>,
        enable_thinking: bool,
        _keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, BlueprintLmApiError>> {
        Box::pin(async move {
            self.encoder
                .encode_chat(&messages, enable_thinking)
                .map(|ids| ids.len())
        })
    }
}

/// Shared application state attached to `tensa-server` for Blueprint LM chat endpoints.
#[derive(Debug, Clone)]
pub struct BlueprintLmAppState {
    /// Registered canonical model identifier.
    pub model_id: String,
    /// Execution backend (on-demand `ModelManager` or direct engine).
    pub executor: Arc<dyn BlueprintLmExecutor>,
    /// Lock-free Prometheus telemetry registry.
    pub metrics: Arc<BlueprintLmMetrics>,
    /// Maximum accepted HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Host shutdown broadcast signal.
    pub shutdown: ShutdownSignal,
}

impl BlueprintLmAppState {
    /// Constructs an on-demand Blueprint LM application state backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        models: ModelManager,
        model_id: String,
        metrics: Arc<BlueprintLmMetrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandBlueprintLmExecutor {
            models,
            model_id: model_id.clone(),
            metrics: Arc::clone(&metrics),
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
        });
        Self::with_executor(model_id, executor, metrics, max_body_bytes, shutdown)
    }

    /// Constructs a Blueprint LM application state backed by a custom [`BlueprintLmExecutor`].
    #[must_use]
    pub fn with_executor(
        model_id: String,
        executor: Arc<dyn BlueprintLmExecutor>,
        metrics: Arc<BlueprintLmMetrics>,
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

    /// Returns `true` when `requested` targets this Blueprint LM checkpoint.
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        let trimmed = requested.trim();
        trimmed == self.model_id || trimmed.eq_ignore_ascii_case("blueprint-lm")
    }
}

impl ChatEngineBackend for BlueprintLmAppState {
    fn family(&self) -> &'static str {
        "blueprint-lm"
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
