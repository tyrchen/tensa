//! Native Nemotron-H (`nemotron_h`, e.g. `Cascade-3-30B-A3B`) hybrid Mamba-2 + ReLU² MoE chat
//! server backend integrated with [`tensa_runtime::ModelManager`] (`clade:RFC-160`,
//! `clade:PLAN-122` Phase 3).
//!
//! Exposes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) endpoints backed by on-demand loading, RAII
//! [`tensa_runtime::ModelLease`] protection, bounded concurrency (`429 Overloaded`), cooperative
//! client-disconnect cancellation, bounded LRU prefix caching, and Prometheus telemetry.
#![forbid(unsafe_code)]

pub mod anthropic;
pub mod protocol;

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
use tensa_nemotron::{
    ChatMessage, DEFAULT_PREFIX_CACHE_SLOTS, GenerationOptions, GenerationResult,
    NemotronChatModel, NemotronError, NemotronKvPrecision, NemotronSessionId, StreamDelta,
    ToolDefinition,
};
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::{ShutdownSignal, chat_metrics::ChatCounters};
use tokio::sync::{Semaphore, mpsc};

/// Default maximum HTTP request body size for Nemotron-H chat requests (16 MiB).
pub const DEFAULT_NEMOTRON_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum logical context window when not explicitly configured.
pub const DEFAULT_NEMOTRON_MAX_CONTEXT: usize = 32_768;

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 16;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`NemotronExecutor`] methods.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
#[derive(Debug)]
pub struct NemotronApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Machine-readable error category.
    pub kind: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional `Retry-After` delay in seconds.
    pub retry_after_secs: Option<u64>,
}

impl NemotronApiError {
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

impl IntoResponse for NemotronApiError {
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

fn map_runtime_err(err: RuntimeError) -> NemotronApiError {
    match err {
        RuntimeError::ModelNotFound(_) => NemotronApiError::not_found(err.to_string()),
        RuntimeError::MemoryBudgetExceeded { retry_after_s, .. } => {
            NemotronApiError::service_unavailable(err.to_string(), retry_after_s)
        }
        RuntimeError::ModelBusy { .. } => NemotronApiError::overloaded(err.to_string()),
        RuntimeError::InvalidArgument(_) => NemotronApiError::bad_request(err.to_string()),
        RuntimeError::LoadFailed { .. }
        | RuntimeError::JobNotFound(_)
        | RuntimeError::ArtifactNotFound(_)
        | RuntimeError::Backend(_)
        | RuntimeError::Sqlite(_)
        | RuntimeError::Io(_) => NemotronApiError::internal(err.to_string()),
    }
}

fn map_nemotron_err(err: NemotronError) -> NemotronApiError {
    match err {
        NemotronError::InvalidArgument(msg)
        | NemotronError::InvalidConfig(msg)
        | NemotronError::UnsupportedFeature(msg) => NemotronApiError::bad_request(msg),
        NemotronError::ContextExceeded {
            requested,
            max_context,
        } => NemotronApiError::bad_request(format!(
            "prompt exceeds context window ({requested} > {max_context})"
        )),
        NemotronError::Cancelled => NemotronApiError::service_unavailable("request cancelled", 1),
        NemotronError::Weights(_)
        | NemotronError::PathValidation(_)
        | NemotronError::Backend(_)
        | NemotronError::Tokenizer(_)
        | NemotronError::Template(_)
        | NemotronError::Numerical(_)
        | NemotronError::Poisoned(_)
        | NemotronError::Io(_)
        | NemotronError::Json(_)
        | _ => NemotronApiError::internal(err.to_string()),
    }
}

/// Lock-free Prometheus telemetry registry for Nemotron-H inference.
#[derive(Debug, Default)]
pub struct NemotronMetrics {
    pub(crate) counters: Arc<ChatCounters>,
    last_active_gpu_bytes: AtomicU64,
}

impl NemotronMetrics {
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

    /// Records a failed request.
    pub fn record_failure(&self) {
        self.counters.record_failure();
    }

    /// Records a cancelled request.
    pub fn record_cancelled(&self) {
        self.counters.record_cancelled();
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &GenerationResult, elapsed: Duration) {
        let secs = elapsed.as_secs_f64();
        let cached = res.cached_prompt_tokens.min(res.prompt_tokens);
        self.counters.record_generation(
            res.prompt_tokens,
            cached,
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
        tensa_server::chat_metrics::single("nemotron", self.samples())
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

/// GPU-resident Nemotron-H chat model managed by [`ModelManager`].
pub struct LoadedNemotronModel {
    model: Option<Arc<Mutex<NemotronChatModel<tensa::DefaultBackend>>>>,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<NemotronMetrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: std::collections::BTreeMap<String, String>,
}

impl fmt::Debug for LoadedNemotronModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedNemotronModel")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.model.is_some())
            .finish()
    }
}

impl LoadedNemotronModel {
    fn model(&self) -> Option<Arc<Mutex<NemotronChatModel<tensa::DefaultBackend>>>> {
        self.model.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedNemotronModel {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl LoadedModel for LoadedNemotronModel {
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

/// On-demand [`ModelLoader`] loading `NemotronChatModel` onto `tensa::DefaultBackend`.
#[derive(Debug)]
pub struct NemotronModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    kv_precision: NemotronKvPrecision,
    prefix_slots: usize,
    metrics: Arc<NemotronMetrics>,
}

impl NemotronModelLoader {
    /// Creates an on-demand loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        kv_precision: NemotronKvPrecision,
        metrics: Arc<NemotronMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            kv_precision,
            prefix_slots: DEFAULT_PREFIX_CACHE_SLOTS,
            metrics,
        }
    }

    /// Configures bounded LRU prefix snapshot slot count (`0` disables prefix caching).
    #[must_use]
    pub const fn with_prefix_slots(mut self, prefix_slots: usize) -> Self {
        self.prefix_slots = prefix_slots;
        self
    }
}

impl ModelLoader for NemotronModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let chat_model = self
            .backend
            .with_autoreleasepool(|| {
                NemotronChatModel::load_with_prefix_slots(
                    Arc::clone(&self.backend),
                    &model_dir,
                    self.max_context,
                    self.kv_precision,
                    self.prefix_slots,
                )
            })
            .map_err(|e| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason: e.to_string(),
            })?;
        let memory_bytes = chat_model.resident_bytes();
        self.metrics.set_active_gpu_bytes(memory_bytes);
        let mut runtime_metadata = std::collections::BTreeMap::new();
        runtime_metadata.insert(
            "kv".to_owned(),
            format!("{:?}", self.kv_precision).to_ascii_lowercase(),
        );
        runtime_metadata.insert("max_ctx".to_owned(), self.max_context.to_string());
        runtime_metadata.insert("prefix_slots".to_owned(), self.prefix_slots.to_string());
        Ok(Box::new(LoadedNemotronModel {
            model: Some(Arc::new(Mutex::new(chat_model))),
            backend: Arc::clone(&self.backend),
            metrics: Arc::clone(&self.metrics),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
        }))
    }
}

/// Chat generation request payload passed to [`NemotronExecutor`].
#[derive(Debug, Clone)]
pub struct NemotronChatInput {
    /// Explicit session identifier for live/prefix cache isolation.
    pub session_id: NemotronSessionId,
    /// Conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Tool declarations.
    pub tools: Vec<ToolDefinition>,
    /// Decoding options.
    pub options: GenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Raw text completion request payload passed to [`NemotronExecutor`].
#[derive(Debug, Clone)]
pub struct NemotronCompletionInput {
    /// Explicit session identifier.
    pub session_id: NemotronSessionId,
    /// Raw text prompt.
    pub prompt: String,
    /// Decoding options.
    pub options: GenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Streaming event sent from the GPU worker to the HTTP SSE responder.
#[derive(Debug)]
pub enum NemotronStreamEvent {
    /// Incremental channel output delta.
    Delta(StreamDelta),
    /// Final completion summary.
    Done(GenerationResult),
    /// Terminal error.
    Error(NemotronApiError),
}

/// Object-safe async execution interface implemented by both the on-demand GPU manager and mock
/// test executors.
pub trait NemotronExecutor: fmt::Debug + Send + Sync + 'static {
    /// Non-streaming chat completion.
    fn generate_chat(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>>;

    /// Streaming chat completion.
    fn generate_chat_stream(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>>;

    /// Non-streaming raw text completion.
    fn generate_completion(
        &self,
        input: NemotronCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>>;

    /// Streaming raw text completion.
    fn generate_completion_stream(
        &self,
        input: NemotronCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>>;

    /// Counts prompt tokens for a chat conversation.
    fn count_chat_tokens(
        &self,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, NemotronApiError>>;
}

#[derive(Debug)]
struct OnDemandNemotronExecutor {
    models: ModelManager,
    model_id: String,
    gpu_sem: Arc<Semaphore>,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
    metrics: Arc<NemotronMetrics>,
}

struct QueueGuard {
    queued: Arc<AtomicUsize>,
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.queued.fetch_sub(1, Ordering::AcqRel);
    }
}

impl OnDemandNemotronExecutor {
    fn acquire_queue_slot(&self) -> Result<QueueGuard, NemotronApiError> {
        let prev = self.queued.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_QUEUED_REQUESTS {
            self.queued.fetch_sub(1, Ordering::AcqRel);
            return Err(NemotronApiError::overloaded(
                "Nemotron request queue full; retry shortly",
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
            Arc<Mutex<NemotronChatModel<tensa::DefaultBackend>>>,
        ),
        NemotronApiError,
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
            .downcast_ref::<LoadedNemotronModel>()
            .ok_or_else(|| NemotronApiError::internal("unexpected loaded model type"))?;
        let model = loaded
            .model()
            .ok_or_else(|| NemotronApiError::internal("Nemotron model already unloaded"))?;
        Ok((lease, model))
    }
}

impl NemotronExecutor for OnDemandNemotronExecutor {
    fn generate_chat(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| NemotronApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let started = Instant::now();
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let mut guard = model
                    .lock()
                    .map_err(|_| NemotronApiError::internal("Nemotron mutex poisoned"))?;
                let res = guard
                    .generate_chat_stream_for_session(
                        &input.session_id,
                        &input.messages,
                        &input.tools,
                        &input.options,
                        Some(&cancel),
                        |_| {},
                    )
                    .map_err(map_nemotron_err)?;
                metrics.record_generation(&res, started.elapsed());
                Ok(res)
            })
            .await
            .map_err(|e| NemotronApiError::internal(format!("worker join error: {e}")))?
        })
    }

    fn generate_chat_stream(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| NemotronApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            let started = Instant::now();
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let mut guard = match model.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        let _ = tx.blocking_send(NemotronStreamEvent::Error(
                            NemotronApiError::internal("Nemotron mutex poisoned"),
                        ));
                        return;
                    }
                };
                let res = guard.generate_chat_stream_for_session(
                    &input.session_id,
                    &input.messages,
                    &input.tools,
                    &input.options,
                    Some(&cancel),
                    |delta| {
                        if tx
                            .blocking_send(NemotronStreamEvent::Delta(delta.clone()))
                            .is_err()
                        {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    },
                );
                match res {
                    Ok(done) => {
                        metrics.record_generation(&done, started.elapsed());
                        let _ = tx.blocking_send(NemotronStreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(NemotronStreamEvent::Error(map_nemotron_err(err)));
                    }
                }
            });
            Ok(rx)
        })
    }

    fn generate_completion(
        &self,
        input: NemotronCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| NemotronApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let started = Instant::now();
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let mut guard = model
                    .lock()
                    .map_err(|_| NemotronApiError::internal("Nemotron mutex poisoned"))?;
                let enc = guard
                    .tokenizer()
                    .encode(input.prompt, true)
                    .map_err(|e| NemotronApiError::bad_request(format!("tokenize failed: {e}")))?;
                let tokens = enc.get_ids().to_vec();
                let mut opts = input.options;
                opts.enable_thinking = false;
                let res = guard
                    .generate_tokens_stream_for_session(
                        &input.session_id,
                        &tokens,
                        &opts,
                        Some(&cancel),
                        |_| {},
                    )
                    .map_err(map_nemotron_err)?;
                metrics.record_generation(&res, started.elapsed());
                Ok(res)
            })
            .await
            .map_err(|e| NemotronApiError::internal(format!("worker join error: {e}")))?
        })
    }

    fn generate_completion_stream(
        &self,
        input: NemotronCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>> {
        Box::pin(async move {
            let q_guard = self.acquire_queue_slot()?;
            let permit = Arc::clone(&self.gpu_sem)
                .acquire_owned()
                .await
                .map_err(|_| NemotronApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(input.keep_alive).await?;
            let metrics = Arc::clone(&self.metrics);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            let started = Instant::now();
            tokio::task::spawn_blocking(move || {
                let _hold = (q_guard, permit, lease);
                let mut guard = match model.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        let _ = tx.blocking_send(NemotronStreamEvent::Error(
                            NemotronApiError::internal("Nemotron mutex poisoned"),
                        ));
                        return;
                    }
                };
                let tokens = match guard.tokenizer().encode(input.prompt, true) {
                    Ok(enc) => enc.get_ids().to_vec(),
                    Err(e) => {
                        let _ = tx.blocking_send(NemotronStreamEvent::Error(
                            NemotronApiError::bad_request(format!("tokenize failed: {e}")),
                        ));
                        return;
                    }
                };
                let mut opts = input.options;
                opts.enable_thinking = false;
                let res = guard.generate_tokens_stream_for_session(
                    &input.session_id,
                    &tokens,
                    &opts,
                    Some(&cancel),
                    |delta| {
                        if tx
                            .blocking_send(NemotronStreamEvent::Delta(delta.clone()))
                            .is_err()
                        {
                            cancel.store(true, Ordering::Relaxed);
                        }
                    },
                );
                match res {
                    Ok(done) => {
                        metrics.record_generation(&done, started.elapsed());
                        let _ = tx.blocking_send(NemotronStreamEvent::Done(done));
                    }
                    Err(err) => {
                        let _ = tx.blocking_send(NemotronStreamEvent::Error(map_nemotron_err(err)));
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
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> BoxFuture<'_, Result<usize, NemotronApiError>> {
        Box::pin(async move {
            let _permit = Arc::clone(&self.count_sem)
                .acquire_owned()
                .await
                .map_err(|_| NemotronApiError::service_unavailable("executor closed", 1))?;
            let (lease, model) = self.acquire_model(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                let _hold = lease;
                let guard = model
                    .lock()
                    .map_err(|_| NemotronApiError::internal("Nemotron mutex poisoned"))?;
                guard
                    .count_chat_tokens(&messages, &tools, enable_thinking)
                    .map_err(map_nemotron_err)
            })
            .await
            .map_err(|e| NemotronApiError::internal(format!("worker join error: {e}")))?
        })
    }
}

/// Shared HTTP router state for one registered Nemotron-H model.
#[derive(Clone, Debug)]
pub struct NemotronAppState {
    /// Canonical model ID registered in `ModelManager`.
    pub model_id: String,
    /// Object-safe async GPU executor.
    pub executor: Arc<dyn NemotronExecutor>,
    /// Lock-free Prometheus telemetry counters.
    pub metrics: Arc<NemotronMetrics>,
    /// Maximum accepted HTTP request body size.
    pub max_body_bytes: usize,
    /// Cooperative server shutdown signal.
    pub shutdown: ShutdownSignal,
}

impl NemotronAppState {
    /// Builds an on-demand server state backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        models: ModelManager,
        model_id: String,
        metrics: Arc<NemotronMetrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandNemotronExecutor {
            models,
            model_id: model_id.clone(),
            gpu_sem: Arc::new(Semaphore::new(1)),
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
            metrics: Arc::clone(&metrics),
        });
        Self {
            model_id,
            executor,
            metrics,
            max_body_bytes,
            shutdown,
        }
    }

    /// Builds a server state with a custom [`NemotronExecutor`] (used by unit & HTTP tests).
    #[must_use]
    pub fn with_executor(
        model_id: String,
        executor: Arc<dyn NemotronExecutor>,
        metrics: Arc<NemotronMetrics>,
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

    /// Checks whether `requested` matches this Nemotron-H model ID or standard aliases.
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        let r = requested.trim();
        r == self.model_id
            || r.eq_ignore_ascii_case("nemotron")
            || r.eq_ignore_ascii_case("cascade3")
            || r.eq_ignore_ascii_case("cascade-3")
    }
}
