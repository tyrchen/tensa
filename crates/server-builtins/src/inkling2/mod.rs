//! Native Inkling-2 (`inkling2_loop`) looped MoE chat server backend integrated with
//! [`tensa_runtime::ModelManager`] (`clade:DES-525`, `clade:PLAN-121` Phase 3.4).
//!
//! Exposes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) protocol adapters backed by on-demand loading,
//! RAII [`tensa_runtime::ModelLease`] protection, bounded concurrency (`429 Overloaded`),
//! client-disconnect cooperative cancellation, and Prometheus telemetry.
#![forbid(unsafe_code)]

pub mod protocol;
pub mod protocol_anthropic;
pub mod protocol_responses;

use std::{
    any::Any,
    fmt,
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    Json,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::json;
use tensa_core::Backend;
use tensa_inkling2::{
    ChatMessage, GenerationOptions, GenerationResult, Inkling2ChatModel, Inkling2Error,
    Inkling2Tokenizer, Inkling2VisionConfig, KvPrecision, ReasoningEffort, RequantConfig,
    SessionId, StreamDelta, ToolDefinition, count_chat_tokens_with_vision,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{ShutdownSignal, chat_metrics::ChatCounters};
use tokio::sync::{Semaphore, mpsc};

/// Default maximum HTTP request body size for Inkling-2 multimodal chat requests (64 MiB).
pub const DEFAULT_INKLING2_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Default maximum context length when not explicitly configured.
pub const DEFAULT_INKLING2_MAX_CONTEXT: usize = 32_768;

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 16;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`Inkling2Executor`] methods.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
#[derive(Debug)]
pub struct Inkling2ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Machine-readable error category.
    pub kind: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional `Retry-After` delay in seconds.
    pub retry_after_secs: Option<u64>,
}

impl Inkling2ApiError {
    /// `400 Bad Request`.
    #[must_use]
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }

    /// `404 Not Found`.
    #[must_use]
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }

    /// `429 Too Many Requests`.
    #[must_use]
    pub fn overloaded(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "overloaded_error",
            message: msg.into(),
            retry_after_secs: Some(1),
        }
    }

    /// `503 Service Unavailable`.
    #[must_use]
    pub fn service_unavailable(msg: impl Into<String>, retry_after_secs: u64) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "service_unavailable_error",
            message: msg.into(),
            retry_after_secs: Some(retry_after_secs.max(1)),
        }
    }

    /// `500 Internal Server Error`.
    #[must_use]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "internal_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }
}

impl IntoResponse for Inkling2ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "type": "error",
            "error": {
                "type": self.kind,
                "message": self.message,
                "code": self.kind,
            }
        });
        let mut resp = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after_secs
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        resp
    }
}

fn map_runtime_err(err: RuntimeError) -> Inkling2ApiError {
    match err {
        RuntimeError::ModelNotFound(_) => Inkling2ApiError::not_found(err.to_string()),
        RuntimeError::MemoryBudgetExceeded { retry_after_s, .. } => {
            Inkling2ApiError::service_unavailable(err.to_string(), retry_after_s)
        }
        RuntimeError::ModelBusy { .. } => Inkling2ApiError::overloaded(err.to_string()),
        RuntimeError::InvalidArgument(_) => Inkling2ApiError::bad_request(err.to_string()),
        RuntimeError::LoadFailed { .. }
        | RuntimeError::JobNotFound(_)
        | RuntimeError::ArtifactNotFound(_)
        | RuntimeError::Backend(_)
        | RuntimeError::Sqlite(_)
        | RuntimeError::Io(_) => Inkling2ApiError::internal(err.to_string()),
    }
}

fn map_inkling2_err(err: Inkling2Error) -> Inkling2ApiError {
    match err {
        Inkling2Error::InvalidArgs(msg) | Inkling2Error::InvalidConfig(msg) => {
            Inkling2ApiError::bad_request(msg)
        }
        Inkling2Error::Cancelled => Inkling2ApiError::service_unavailable("request cancelled", 1),
        Inkling2Error::WeightFormat { .. }
        | Inkling2Error::Io { .. }
        | Inkling2Error::Json { .. }
        | Inkling2Error::Tokenizer(_)
        | Inkling2Error::Backend(_)
        | _ => Inkling2ApiError::internal(err.to_string()),
    }
}

/// Lock-free Prometheus telemetry registry for Inkling-2 inference.
#[derive(Debug, Default)]
pub struct Inkling2Metrics {
    pub(crate) counters: Arc<ChatCounters>,
    last_active_gpu_bytes: AtomicU64,
}

impl Inkling2Metrics {
    /// Creates a zeroed metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Increments active in-flight HTTP requests.
    pub fn inc_in_flight(&self) {
        self.counters.inc_in_flight();
    }

    /// Decrements active in-flight HTTP requests.
    pub fn dec_in_flight(&self) {
        self.counters.dec_in_flight();
    }

    /// Records a failed inference request.
    pub fn record_failure(&self) {
        self.counters.record_failure();
    }

    /// Records a cancelled inference request.
    pub fn record_cancelled(&self) {
        self.counters.record_cancelled();
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &GenerationResult, elapsed: Duration) {
        let secs = elapsed.as_secs_f64();
        let cached_prefix = res.cached_prefix_tokens.min(res.prompt_tokens);
        self.counters.record_generation(
            res.prompt_tokens,
            cached_prefix,
            res.completion_tokens,
            0.0,
            secs,
            false,
        );
    }

    /// Updates the latest resident GPU memory gauge.
    pub fn set_active_gpu_bytes(&self, bytes: u64) {
        self.last_active_gpu_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Renders metrics in Prometheus exposition text format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        tensa_server::chat_metrics::single("inkling2", self.samples())
    }

    pub(crate) fn samples(&self) -> tensa_server::chat_metrics::Samples {
        use tensa_server::chat_metrics::Sample::*;
        let mut samples = self.counters.samples();
        samples.push((
            "active_gpu_bytes",
            Observation(
                self.last_active_gpu_bytes
                    .load(Ordering::Relaxed)
                    .to_string(),
            ),
        ));
        samples
    }
}

/// Resident GPU Inkling-2 chat model managed by [`ModelManager`].
pub struct LoadedInkling2Model {
    /// Serialized access strictly inside `spawn_blocking` (never locked across `.await`).
    model: Option<Arc<Mutex<Inkling2ChatModel<tensa::DefaultBackend>>>>,
    /// Immutable shared tokenizer enabling lock-free `/v1/messages/count_tokens`.
    tokenizer: Arc<Inkling2Tokenizer>,
    /// Loaded vision config (if any) for header-only multimodal token counting.
    vision_config: Option<Inkling2VisionConfig>,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<Inkling2Metrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl fmt::Debug for LoadedInkling2Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedInkling2Model")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl LoadedInkling2Model {
    #[must_use]
    fn model(&self) -> Option<Arc<Mutex<Inkling2ChatModel<tensa::DefaultBackend>>>> {
        self.model.as_ref().map(Arc::clone)
    }

    #[must_use]
    fn tokenizer(&self) -> Arc<Inkling2Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    #[must_use]
    fn vision_config(&self) -> Option<Inkling2VisionConfig> {
        self.vision_config.clone()
    }
}

impl Drop for LoadedInkling2Model {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl LoadedModel for LoadedInkling2Model {
    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn runtime_metadata(&self) -> std::collections::BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] loading an `Inkling-2` checkpoint onto GPU.
#[derive(Debug)]
pub struct Inkling2ModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    kv_precision: KvPrecision,
    requant: Option<RequantConfig>,
    enable_mtp: bool,
    enable_vision: bool,
    metrics: Arc<Inkling2Metrics>,
}

impl Inkling2ModelLoader {
    /// Creates a new on-demand Inkling-2 loader (official weights, native MTP & vision enabled if
    /// present).
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        kv_precision: KvPrecision,
        metrics: Arc<Inkling2Metrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            kv_precision,
            requant: None,
            enable_mtp: true,
            enable_vision: true,
            metrics,
        }
    }

    /// Configures optional on-the-fly MoE requantization and native 3-layer MTP toggle.
    #[must_use]
    pub const fn with_options(mut self, requant: Option<RequantConfig>, enable_mtp: bool) -> Self {
        self.requant = requant;
        self.enable_mtp = enable_mtp;
        self
    }

    /// Enables or disables loading the multimodal `model.visual.*` ViT tower.
    #[must_use]
    pub const fn with_vision(mut self, enable_vision: bool) -> Self {
        self.enable_vision = enable_vision;
        self
    }
}

impl ModelLoader for Inkling2ModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let chat_model = self
            .backend
            .with_autoreleasepool(|| {
                Inkling2ChatModel::load_with_full_options(
                    Arc::clone(&self.backend),
                    &model_dir,
                    self.max_context,
                    self.kv_precision,
                    self.requant,
                    self.enable_mtp,
                    self.enable_vision,
                )
            })
            .map_err(|e| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: e.to_string(),
            })?;
        let memory_bytes = chat_model.resident_bytes();
        let tokenizer = chat_model.tokenizer();
        let vision_config = chat_model.vision_config().cloned();
        self.metrics.set_active_gpu_bytes(memory_bytes);
        let mut runtime_metadata = std::collections::BTreeMap::new();
        runtime_metadata.insert(
            "kv".to_owned(),
            format!("{:?}", self.kv_precision).to_ascii_lowercase(),
        );
        runtime_metadata.insert("max_ctx".to_owned(), self.max_context.to_string());
        if self.enable_mtp {
            runtime_metadata.insert("mtp".to_owned(), "enabled".to_owned());
        }
        if vision_config.is_some() {
            runtime_metadata.insert("vision".to_owned(), "enabled".to_owned());
        }
        Ok(Box::new(LoadedInkling2Model {
            model: Some(Arc::new(Mutex::new(chat_model))),
            tokenizer,
            vision_config,
            backend: Arc::clone(&self.backend),
            metrics: Arc::clone(&self.metrics),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
        }))
    }
}

/// Chat generation request payload passed to [`Inkling2Executor`].
#[derive(Debug, Clone)]
pub struct Inkling2ChatInput {
    /// Session identifier for prefix-cache isolation.
    pub session_id: SessionId,
    /// Conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Tool declarations.
    pub tools: Vec<ToolDefinition>,
    /// Decoding options.
    pub options: GenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Raw completion request payload passed to [`Inkling2Executor`].
#[derive(Debug, Clone)]
pub struct Inkling2CompletionInput {
    /// Session identifier.
    pub session_id: SessionId,
    /// Raw text prompt.
    pub prompt: String,
    /// Decoding options.
    pub options: GenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Streaming event sent from the GPU worker to the HTTP SSE responder.
#[derive(Debug)]
pub enum Inkling2StreamEvent {
    /// Incremental channel output delta.
    Delta(StreamDelta),
    /// Final completion summary.
    Done(GenerationResult),
    /// Terminal error.
    Error(Inkling2ApiError),
}

/// Object-safe async execution interface implemented by both the on-demand GPU manager and mock
/// test executors.
pub trait Inkling2Executor: fmt::Debug + Send + Sync + 'static {
    /// Non-streaming chat completion.
    fn generate_chat(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>>;

    /// Streaming chat completion.
    fn generate_chat_stream(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>>;

    /// Non-streaming raw text completion.
    fn generate_completion(
        &self,
        input: Inkling2CompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>>;

    /// Streaming raw text completion.
    fn generate_completion_stream(
        &self,
        input: Inkling2CompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>>;

    /// Counts tokens for a chat conversation.
    fn count_chat_tokens(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        effort: ReasoningEffort,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, Inkling2ApiError>>;
}

#[derive(Debug)]
struct OnDemandInkling2Executor {
    models: ModelManager,
    model_id: String,
    gpu_sem: Arc<Semaphore>,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
    metrics: Arc<Inkling2Metrics>,
}

impl OnDemandInkling2Executor {
    fn acquire_queue_slot(&self) -> Result<QueueGuard, Inkling2ApiError> {
        let prev = self.queued.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_QUEUED_REQUESTS {
            self.queued.fetch_sub(1, Ordering::AcqRel);
            return Err(Inkling2ApiError::overloaded(
                "Inkling-2 request queue full; retry shortly",
            ));
        }
        Ok(QueueGuard {
            queued: Arc::clone(&self.queued),
        })
    }

    async fn acquire_model(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<Mutex<Inkling2ChatModel<tensa::DefaultBackend>>>,
        ),
        Inkling2ApiError,
    > {
        let opts = AcquireOptions {
            keep_alive,
            pin: false,
        };
        let lease = self
            .models
            .acquire(&self.model_id, opts)
            .await
            .map_err(map_runtime_err)?;
        let loaded = lease
            .downcast_ref::<LoadedInkling2Model>()
            .ok_or_else(|| Inkling2ApiError::internal("unexpected loaded model type"))?;
        let model = loaded
            .model()
            .ok_or_else(|| Inkling2ApiError::internal("Inkling-2 model already unloaded"))?;
        Ok((lease, model))
    }

    async fn acquire_tokenizer(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<Inkling2Tokenizer>,
            Option<Inkling2VisionConfig>,
        ),
        Inkling2ApiError,
    > {
        let opts = AcquireOptions {
            keep_alive,
            pin: false,
        };
        let lease = self
            .models
            .acquire(&self.model_id, opts)
            .await
            .map_err(map_runtime_err)?;
        let loaded = lease
            .downcast_ref::<LoadedInkling2Model>()
            .ok_or_else(|| Inkling2ApiError::internal("unexpected loaded model type"))?;
        let tok = loaded.tokenizer();
        let vcfg = loaded.vision_config();
        Ok((lease, tok, vcfg))
    }
}

struct QueueGuard {
    queued: Arc<AtomicUsize>,
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Inkling2Executor for OnDemandInkling2Executor {
    fn generate_chat(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| Inkling2ApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let started = Instant::now();
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let mut guard = model
                    .lock()
                    .map_err(|_| Inkling2ApiError::internal("Inkling-2 mutex poisoned"))?;
                let res = guard
                    .generate_chat(
                        input.session_id,
                        &input.messages,
                        &input.tools,
                        &input.options,
                        &cancel,
                        |_| {},
                    )
                    .map_err(map_inkling2_err)?;
                metrics.record_generation(&res, started.elapsed());
                Ok(res)
            })
            .await
            .map_err(|e| Inkling2ApiError::internal(format!("worker join error: {e}")))?
        })
    }

    fn generate_chat_stream(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| Inkling2ApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let started = Instant::now();
                let res = match model.lock() {
                    Ok(mut guard) => guard
                        .generate_chat(
                            input.session_id,
                            &input.messages,
                            &input.tools,
                            &input.options,
                            &cancel,
                            |delta| {
                                if tx.blocking_send(Inkling2StreamEvent::Delta(delta)).is_err() {
                                    cancel.store(true, Ordering::Release);
                                }
                            },
                        )
                        .map_err(map_inkling2_err),
                    Err(_) => Err(Inkling2ApiError::internal("Inkling-2 mutex poisoned")),
                };
                match res {
                    Ok(done) => {
                        metrics.record_generation(&done, started.elapsed());
                        let _ = tx.blocking_send(Inkling2StreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(Inkling2StreamEvent::Error(err));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn generate_completion(
        &self,
        input: Inkling2CompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| Inkling2ApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let started = Instant::now();
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let mut guard = model
                    .lock()
                    .map_err(|_| Inkling2ApiError::internal("Inkling-2 mutex poisoned"))?;
                let res = guard
                    .generate_completion(
                        input.session_id,
                        &input.prompt,
                        &input.options,
                        &cancel,
                        |_| {},
                    )
                    .map_err(map_inkling2_err)?;
                metrics.record_generation(&res, started.elapsed());
                Ok(res)
            })
            .await
            .map_err(|e| Inkling2ApiError::internal(format!("worker join error: {e}")))?
        })
    }

    fn generate_completion_stream(
        &self,
        input: Inkling2CompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| Inkling2ApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let started = Instant::now();
                let res = match model.lock() {
                    Ok(mut guard) => guard
                        .generate_completion(
                            input.session_id,
                            &input.prompt,
                            &input.options,
                            &cancel,
                            |delta| {
                                if tx.blocking_send(Inkling2StreamEvent::Delta(delta)).is_err() {
                                    cancel.store(true, Ordering::Release);
                                }
                            },
                        )
                        .map_err(map_inkling2_err),
                    Err(_) => Err(Inkling2ApiError::internal("Inkling-2 mutex poisoned")),
                };
                match res {
                    Ok(done) => {
                        metrics.record_generation(&done, started.elapsed());
                        let _ = tx.blocking_send(Inkling2StreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(Inkling2StreamEvent::Error(err));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        effort: ReasoningEffort,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, Inkling2ApiError>> {
        Box::pin(async move {
            let permit = Arc::clone(&self.count_sem)
                .try_acquire_owned()
                .map_err(|_| Inkling2ApiError::overloaded("token counter busy; retry shortly"))?;
            let (lease, tokenizer, vision_config) = self.acquire_tokenizer(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                let _hold = (permit, lease);
                count_chat_tokens_with_vision(
                    &tokenizer,
                    vision_config.as_ref(),
                    &messages,
                    &tools,
                    effort,
                )
                .map_err(map_inkling2_err)
            })
            .await
            .map_err(|e| Inkling2ApiError::internal(format!("worker join error: {e}")))?
        })
    }
}

/// Shared application state backing OpenAI & Anthropic Inkling-2 HTTP routes.
#[derive(Debug, Clone)]
pub struct Inkling2AppState {
    /// Canonical model ID advertised in `/v1/models`.
    pub model_id: String,
    /// Shared telemetry registry.
    pub metrics: Arc<Inkling2Metrics>,
    /// Maximum HTTP request body bytes.
    pub max_body_bytes: usize,
    /// Execution backend (on-demand GPU or test double).
    pub executor: Arc<dyn Inkling2Executor>,
    /// Host shutdown signal.
    pub shutdown: ShutdownSignal,
}

impl Inkling2AppState {
    /// Creates an on-demand Inkling-2 app state backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        models: ModelManager,
        model_id: String,
        metrics: Arc<Inkling2Metrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandInkling2Executor {
            models,
            model_id: model_id.clone(),
            gpu_sem: Arc::new(Semaphore::new(1)),
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
            metrics: Arc::clone(&metrics),
        });
        Self {
            model_id,
            metrics,
            max_body_bytes,
            executor,
            shutdown,
        }
    }

    /// Creates an app state backed by a custom [`Inkling2Executor`] (e.g. integration tests).
    #[must_use]
    pub fn with_executor(
        model_id: impl Into<String>,
        executor: Arc<dyn Inkling2Executor>,
        shutdown: ShutdownSignal,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            metrics: Arc::new(Inkling2Metrics::new()),
            max_body_bytes: DEFAULT_INKLING2_MAX_BODY_BYTES,
            executor,
            shutdown,
        }
    }

    /// Returns `true` when `requested` matches this Inkling-2 model ID.
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        requested == self.model_id
    }

    /// Validates an optional client-requested model ID against this Inkling-2 instance.
    pub fn resolve_model_id(&self, requested: Option<&str>) -> Result<String, Inkling2ApiError> {
        match requested.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(self.model_id.clone()),
            Some(id) if self.matches_model(id) => Ok(id.to_owned()),
            Some(id) => Err(Inkling2ApiError::not_found(format!(
                "unknown Inkling-2 model `{id}` (available: `{}`)",
                self.model_id
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuardOutcome {
    Active,
    Completed,
    Failed,
}

/// RAII request lifecycle guard updating in-flight gauges and firing cooperative cancellation on
/// HTTP stream drop (client disconnect).
pub(crate) struct Inkling2RequestGuard {
    metrics: Arc<Inkling2Metrics>,
    cancel: Arc<AtomicBool>,
    outcome: GuardOutcome,
}

impl Inkling2RequestGuard {
    pub(crate) fn new(metrics: Arc<Inkling2Metrics>, cancel: Arc<AtomicBool>) -> Self {
        metrics.inc_in_flight();
        Self {
            metrics,
            cancel,
            outcome: GuardOutcome::Active,
        }
    }

    pub(crate) fn mark_completed(&mut self) {
        self.outcome = GuardOutcome::Completed;
    }

    pub(crate) fn mark_failed(&mut self) {
        if self.outcome == GuardOutcome::Active {
            self.outcome = GuardOutcome::Failed;
            self.metrics.record_failure();
        }
    }
}

impl Drop for Inkling2RequestGuard {
    fn drop(&mut self) {
        if self.outcome == GuardOutcome::Active {
            self.cancel.store(true, Ordering::Release);
            self.metrics.record_cancelled();
        }
        self.metrics.dec_in_flight();
    }
}
