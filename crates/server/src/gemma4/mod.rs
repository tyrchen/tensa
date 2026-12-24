//! Native Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) chat & multimodal server backend
//! integrated with [`tensa_runtime::ModelManager`] (`clade:DES-479`).
//!
//! Exposes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic
//! (`/v1/messages`, `/v1/messages/count_tokens`) protocol adapters backed by on-demand loading,
//! RAII [`tensa_runtime::ModelLease`] protection, bounded concurrency, client-disconnect
//! cancellation, and Prometheus telemetry.
#![forbid(unsafe_code)]

pub mod protocol;

use std::{
    any::Any,
    fmt::{self, Write as _},
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use gemma4_rs::{
    BaseQuantMode, ChatMessage, Error as Gemma4Error, Gemma4ChatModel, GenerationOptions,
    GenerationProgress, GenerationResult, LoadOptions, StreamDelta, ToolDefinition,
};
use serde_json::json;
use tensa_core::Backend;
use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tokio::sync::{Semaphore, mpsc};

use crate::ShutdownSignal;

/// Default maximum HTTP request body size for Gemma 4 multimodal requests (64 MiB).
pub const DEFAULT_GEMMA4_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Bounded event channel capacity between GPU generation worker and SSE responder.
const STREAM_CHANNEL_CAP: usize = 64;

/// Maximum number of requests allowed to wait behind the single-GPU semaphore before returning
/// `429 Overloaded`.
const MAX_QUEUED_REQUESTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`Gemma4Executor`] methods.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
#[derive(Debug)]
pub struct Gemma4ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Machine-readable error category.
    pub kind: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional `Retry-After` delay in seconds.
    pub retry_after_secs: Option<u64>,
}

impl Gemma4ApiError {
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

impl IntoResponse for Gemma4ApiError {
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

fn map_runtime_err(err: RuntimeError) -> Gemma4ApiError {
    match err {
        RuntimeError::ModelNotFound(_) => Gemma4ApiError::not_found(err.to_string()),
        RuntimeError::MemoryBudgetExceeded { retry_after_s, .. } => {
            Gemma4ApiError::service_unavailable(err.to_string(), retry_after_s)
        }
        RuntimeError::ModelBusy { .. } => Gemma4ApiError::overloaded(err.to_string()),
        RuntimeError::InvalidArgument(_) => Gemma4ApiError::bad_request(err.to_string()),
        RuntimeError::LoadFailed { .. }
        | RuntimeError::JobNotFound(_)
        | RuntimeError::ArtifactNotFound(_)
        | RuntimeError::Backend(_)
        | RuntimeError::Sqlite(_)
        | RuntimeError::Io(_) => Gemma4ApiError::internal(err.to_string()),
    }
}

fn map_gemma_err(err: Gemma4Error) -> Gemma4ApiError {
    match err {
        Gemma4Error::InvalidInput(msg) => Gemma4ApiError::bad_request(msg),
        Gemma4Error::Cancelled => Gemma4ApiError::service_unavailable("request cancelled", 1),
        Gemma4Error::Backbone(e) => Gemma4ApiError::internal(e.to_string()),
        Gemma4Error::Tokenizer(msg) => Gemma4ApiError::internal(msg),
    }
}

/// Startup configuration for registering a Gemma 4 checkpoint in `tensa-server`.
#[derive(Debug, Clone)]
pub struct Gemma4Config {
    /// Model ID advertised in `/v1/models` and matched against request `model`.
    pub model_id: String,
    /// Local HuggingFace or MLX Gemma 4 checkpoint directory.
    pub model_dir: PathBuf,
    /// Weight quantization mode (`Bf16`, `Q8`, or `Q4`).
    pub quant_mode: BaseQuantMode,
    /// Load vision tower when present in the checkpoint (`false` disables multimodal vision).
    pub load_vision: bool,
    /// Maximum HTTP request body size in bytes.
    pub max_body_bytes: usize,
}

impl Gemma4Config {
    /// Creates a new configuration with default vision enabled and 64 MiB max body size.
    #[must_use]
    pub fn new(model_id: impl Into<String>, model_dir: PathBuf, quant_mode: BaseQuantMode) -> Self {
        Self {
            model_id: model_id.into(),
            model_dir,
            quant_mode,
            load_vision: true,
            max_body_bytes: DEFAULT_GEMMA4_MAX_BODY_BYTES,
        }
    }
}

/// Lock-free Prometheus telemetry registry for Gemma 4 chat and multimodal inference.
#[derive(Debug, Default)]
pub struct Gemma4Metrics {
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    in_flight_requests: AtomicUsize,
    prompt_tokens_total: AtomicU64,
    cached_prefix_tokens_total: AtomicU64,
    prefix_cache_hits_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    ttft_micros_total: AtomicU64,
    decode_micros_total: AtomicU64,
    last_active_gpu_bytes: AtomicU64,
}

impl Gemma4Metrics {
    /// Creates a zeroed Gemma 4 metrics registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Increments active in-flight HTTP requests.
    pub fn inc_in_flight(&self) {
        self.in_flight_requests.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrements active in-flight HTTP requests.
    pub fn dec_in_flight(&self) {
        self.in_flight_requests.fetch_sub(1, Ordering::Relaxed);
    }

    /// Records a failed inference request.
    pub fn record_failure(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a cancelled inference request.
    pub fn record_cancelled(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }

    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &GenerationResult) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens_total
            .fetch_add(res.prompt_tokens as u64, Ordering::Relaxed);
        self.cached_prefix_tokens_total
            .fetch_add(res.cached_prefix_tokens as u64, Ordering::Relaxed);
        if res.cached_prefix_tokens > 0 {
            self.prefix_cache_hits_total.fetch_add(1, Ordering::Relaxed);
        }
        self.generated_tokens_total
            .fetch_add(res.generated_tokens as u64, Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ttft_us = (res.ttft_secs * 1e6).max(0.0) as u64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let decode_us = (res.decode_secs * 1e6).max(0.0) as u64;
        self.ttft_micros_total.fetch_add(ttft_us, Ordering::Relaxed);
        self.decode_micros_total
            .fetch_add(decode_us, Ordering::Relaxed);
    }

    /// Updates the latest resident GPU memory footprint gauge.
    pub fn set_active_gpu_bytes(&self, bytes: u64) {
        self.last_active_gpu_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Renders all Gemma 4 metrics in Prometheus exposition text format (`0.0.4`).
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let failed = self.requests_failed.load(Ordering::Relaxed);
        let cancelled = self.requests_cancelled.load(Ordering::Relaxed);
        let in_flight = self.in_flight_requests.load(Ordering::Relaxed);
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let cached_toks = self.cached_prefix_tokens_total.load(Ordering::Relaxed);
        let prefix_hits = self.prefix_cache_hits_total.load(Ordering::Relaxed);
        let gen_toks = self.generated_tokens_total.load(Ordering::Relaxed);
        let ttft_secs = self.ttft_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let decode_secs = self.decode_micros_total.load(Ordering::Relaxed) as f64 / 1e6;
        let avg_decode_tps = if decode_secs > 0.0 {
            gen_toks as f64 / decode_secs
        } else {
            0.0
        };
        let gpu_bytes = self.last_active_gpu_bytes.load(Ordering::Relaxed);

        let mut out = String::with_capacity(768);
        let _ = writeln!(out, "# TYPE gemma4_requests_total counter");
        let _ = writeln!(out, "gemma4_requests_total {reqs}");
        let _ = writeln!(out, "# TYPE gemma4_requests_failed_total counter");
        let _ = writeln!(out, "gemma4_requests_failed_total {failed}");
        let _ = writeln!(out, "# TYPE gemma4_requests_cancelled_total counter");
        let _ = writeln!(out, "gemma4_requests_cancelled_total {cancelled}");
        let _ = writeln!(out, "# TYPE gemma4_in_flight_requests gauge");
        let _ = writeln!(out, "gemma4_in_flight_requests {in_flight}");
        let _ = writeln!(out, "# TYPE gemma4_prompt_tokens_total counter");
        let _ = writeln!(out, "gemma4_prompt_tokens_total {prompt_toks}");
        let _ = writeln!(out, "# TYPE gemma4_cached_prefix_tokens_total counter");
        let _ = writeln!(out, "gemma4_cached_prefix_tokens_total {cached_toks}");
        let _ = writeln!(out, "# TYPE gemma4_prefix_cache_hits_total counter");
        let _ = writeln!(out, "gemma4_prefix_cache_hits_total {prefix_hits}");
        let _ = writeln!(out, "# TYPE gemma4_tokens_generated_total counter");
        let _ = writeln!(out, "gemma4_tokens_generated_total {gen_toks}");
        let _ = writeln!(out, "# TYPE gemma4_ttft_seconds_total counter");
        let _ = writeln!(out, "gemma4_ttft_seconds_total {ttft_secs:.6}");
        let _ = writeln!(out, "# TYPE gemma4_decode_seconds_total counter");
        let _ = writeln!(out, "gemma4_decode_seconds_total {decode_secs:.6}");
        let _ = writeln!(out, "# TYPE gemma4_decode_tok_per_sec gauge");
        let _ = writeln!(out, "gemma4_decode_tok_per_sec {avg_decode_tps:.2}");
        let _ = writeln!(out, "# TYPE gemma4_active_gpu_bytes gauge");
        let _ = writeln!(out, "gemma4_active_gpu_bytes {gpu_bytes}");
        out
    }
}

/// Resident GPU Gemma 4 chat model managed by [`ModelManager`].
pub struct LoadedGemma4Model {
    model: Option<Arc<Gemma4ChatModel<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
}

impl fmt::Debug for LoadedGemma4Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedGemma4Model")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl LoadedGemma4Model {
    /// Clones the resident [`Gemma4ChatModel`] handle while held under a
    /// [`tensa_runtime::ModelLease`].
    #[must_use]
    pub fn model(&self) -> Option<Arc<Gemma4ChatModel<tensa::DefaultBackend>>> {
        self.model.as_ref().map(Arc::clone)
    }
}

impl Drop for LoadedGemma4Model {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
    }
}

impl LoadedModel for LoadedGemma4Model {
    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// On-demand [`ModelLoader`] loading a Gemma 4 Dense checkpoint into GPU memory.
#[derive(Debug)]
pub struct Gemma4ModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    quant_mode: BaseQuantMode,
    load_vision: bool,
    metrics: Arc<Gemma4Metrics>,
}

impl Gemma4ModelLoader {
    /// Creates a new on-demand Gemma 4 loader.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        quant_mode: BaseQuantMode,
        load_vision: bool,
        metrics: Arc<Gemma4Metrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            quant_mode,
            load_vision,
            metrics,
        }
    }
}

impl ModelLoader for Gemma4ModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let mut opts = LoadOptions::default();
        opts.quant_mode = self.quant_mode;
        opts.load_vision = self.load_vision;
        let model =
            Gemma4ChatModel::load(Arc::clone(&self.backend), &model_dir, opts).map_err(|err| {
                RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason: err.to_string(),
                }
            })?;
        let memory_bytes = model.memory_bytes() as u64;
        self.metrics.set_active_gpu_bytes(memory_bytes);
        tracing::info!(
            model_id = %model_id,
            memory_mib = memory_bytes / (1024 * 1024),
            vision = model.supports_images(),
            dir = %model_dir.display(),
            "loaded Gemma 4 chat model"
        );
        Ok(Box::new(LoadedGemma4Model {
            model: Some(Arc::new(model)),
            backend: Arc::clone(&self.backend),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
        }))
    }
}

/// Events streamed from a Gemma 4 generation worker to HTTP/SSE protocol adapters.
#[derive(Debug)]
pub enum Gemma4StreamEvent {
    /// Semantic assistant delta (text, thinking, or native tool call).
    Delta(StreamDelta),
    /// Live per-token throughput progress update.
    Progress(GenerationProgress),
    /// Normal completion with final token counts and stop metadata.
    Finished(GenerationResult),
    /// Generation error or cancellation.
    Error(Gemma4ApiError),
}

/// Input payload for chat-formatted Gemma 4 generation.
#[derive(Debug)]
pub struct Gemma4ChatInput {
    /// Target registered model ID.
    pub model_id: String,
    /// Optional keep-alive TTL override from `X-Tensa-Keep-Alive`.
    pub keep_alive: Option<Duration>,
    /// Ordered conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Optional function tool declarations.
    pub tools: Vec<ToolDefinition>,
    /// Whether to emit `<|think|>` reasoning channel header.
    pub enable_thinking: bool,
    /// Sampling and stop-sequence options.
    pub options: GenerationOptions,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Per-request cancellation signal tripped on client drop or server shutdown.
    pub cancel: Arc<AtomicBool>,
}

/// Input payload for raw completion Gemma 4 generation.
#[derive(Debug)]
pub struct Gemma4CompletionInput {
    /// Target registered model ID.
    pub model_id: String,
    /// Optional keep-alive TTL override from `X-Tensa-Keep-Alive`.
    pub keep_alive: Option<Duration>,
    /// Raw completion prompt text.
    pub prompt: String,
    /// Sampling and stop-sequence options.
    pub options: GenerationOptions,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Per-request cancellation signal tripped on client drop or server shutdown.
    pub cancel: Arc<AtomicBool>,
}

/// Object-safe execution backend for Gemma 4 chat and completion endpoints.
///
/// Production deployments use [`OnDemandGemma4Executor`] backed by [`ModelManager`]; integration
/// tests can supply deterministic lightweight executors without loading multi-GB weights.
pub trait Gemma4Executor: fmt::Debug + Send + Sync {
    /// Returns the default registered Gemma 4 model ID.
    fn default_model_id(&self) -> &str;

    /// Returns `true` if `model_id` is handled by this Gemma 4 backend.
    fn matches_model(&self, model_id: &str) -> bool;

    /// Counts exact Gemma 4 chat-template + BPE + image soft tokens for a request.
    fn count_chat_tokens(
        &self,
        model_id: String,
        keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>>;

    /// Starts streaming chat generation and returns a bounded event channel receiver.
    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>>;

    /// Starts streaming raw completion generation and returns a bounded event channel receiver.
    fn start_completion_stream(
        &self,
        input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>>;
}

/// RAII guard decrementing queued-request counter on drop (including early cancellation).
struct QueueSlotGuard(Arc<AtomicUsize>);

impl Drop for QueueSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Production [`Gemma4Executor`] backed by [`ModelManager`] on-demand loading and bounded GPU
/// concurrency.
#[derive(Debug, Clone)]
pub struct OnDemandGemma4Executor {
    manager: ModelManager,
    default_model_id: String,
    concurrency: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
    metrics: Arc<Gemma4Metrics>,
}

impl OnDemandGemma4Executor {
    /// Creates an on-demand Gemma 4 executor sharing `manager` and `metrics`.
    #[must_use]
    pub fn new(
        manager: ModelManager,
        default_model_id: impl Into<String>,
        metrics: Arc<Gemma4Metrics>,
    ) -> Self {
        Self {
            manager,
            default_model_id: default_model_id.into(),
            concurrency: Arc::new(Semaphore::new(1)),
            queued: Arc::new(AtomicUsize::new(0)),
            metrics,
        }
    }

    fn try_enter_queue(&self) -> Result<QueueSlotGuard, Gemma4ApiError> {
        let prev = self.queued.fetch_add(1, Ordering::AcqRel);
        let guard = QueueSlotGuard(Arc::clone(&self.queued));
        if prev >= MAX_QUEUED_REQUESTS {
            return Err(Gemma4ApiError::overloaded(
                "Gemma 4 inference queue is full; retry shortly",
            ));
        }
        Ok(guard)
    }

    async fn acquire_model(
        &self,
        model_id: &str,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            Arc<Gemma4ChatModel<tensa::DefaultBackend>>,
            tensa_runtime::ModelLease,
        ),
        Gemma4ApiError,
    > {
        let lease = self
            .manager
            .acquire(
                model_id,
                AcquireOptions {
                    keep_alive,
                    pin: false,
                },
            )
            .await
            .map_err(map_runtime_err)?;
        let model = lease
            .downcast_ref::<LoadedGemma4Model>()
            .and_then(LoadedGemma4Model::model)
            .ok_or_else(|| {
                Gemma4ApiError::internal(format!(
                    "loaded model `{model_id}` is not a Gemma 4 chat engine"
                ))
            })?;
        self.metrics
            .set_active_gpu_bytes(model.memory_bytes() as u64);
        Ok((model, lease))
    }
}

impl Gemma4Executor for OnDemandGemma4Executor {
    fn default_model_id(&self) -> &str {
        &self.default_model_id
    }

    fn matches_model(&self, model_id: &str) -> bool {
        if model_id == self.default_model_id {
            return true;
        }
        self.manager
            .list_models()
            .iter()
            .any(|snap| snap.descriptor.family == "gemma4" && snap.descriptor.id == model_id)
    }

    fn count_chat_tokens(
        &self,
        model_id: String,
        keep_alive: Option<Duration>,
        messages: Vec<ChatMessage>,
        tools: Vec<ToolDefinition>,
        enable_thinking: bool,
    ) -> BoxFuture<'_, Result<usize, Gemma4ApiError>> {
        Box::pin(async move {
            let (model, lease) = self.acquire_model(&model_id, keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                let _lease = lease;
                let prepared = model
                    .prepare_chat(&messages, &tools, enable_thinking)
                    .map_err(map_gemma_err)?;
                Ok(prepared.token_count())
            })
            .await
            .map_err(|err| Gemma4ApiError::internal(format!("token count task panicked: {err}")))?
        })
    }

    fn start_chat_stream(
        &self,
        input: Gemma4ChatInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        Box::pin(async move {
            let _queue_slot = self.try_enter_queue()?;
            let permit = Arc::clone(&self.concurrency)
                .acquire_owned()
                .await
                .map_err(|_| Gemma4ApiError::service_unavailable("gemma4 worker closed", 1))?;
            let (model, lease) = self
                .acquire_model(&input.model_id, input.keep_alive)
                .await?;
            let (lease, prepared) = tokio::task::spawn_blocking({
                let model = Arc::clone(&model);
                let messages = input.messages;
                let tools = input.tools;
                let enable_thinking = input.enable_thinking;
                move || {
                    let res = model.prepare_chat(&messages, &tools, enable_thinking);
                    (lease, res)
                }
            })
            .await
            .map_err(|err| Gemma4ApiError::internal(format!("prompt prep task panicked: {err}")))?;
            let prepared = prepared.map_err(map_gemma_err)?;

            input
                .options
                .validate(prepared.token_count())
                .map_err(map_gemma_err)?;

            let prepared = prepared.with_controls(Arc::clone(&input.cancel), input.seed);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            let metrics = Arc::clone(&self.metrics);

            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let _lease = lease;
                let tx_delta = tx.clone();
                let tx_progress = tx.clone();
                let res = model.generate_stream(
                    prepared,
                    &input.options,
                    move |delta| {
                        tx_delta
                            .blocking_send(Gemma4StreamEvent::Delta(delta))
                            .map_err(|_| Gemma4Error::Cancelled)
                    },
                    move |progress| {
                        let _ = tx_progress.try_send(Gemma4StreamEvent::Progress(progress));
                    },
                );
                metrics.set_active_gpu_bytes(model.memory_bytes() as u64);
                match res {
                    Ok(done) => {
                        metrics.record_generation(&done);
                        let _ = tx.blocking_send(Gemma4StreamEvent::Finished(done));
                    }
                    Err(Gemma4Error::Cancelled) => {
                        metrics.record_cancelled();
                        let _ = tx.try_send(Gemma4StreamEvent::Error(map_gemma_err(
                            Gemma4Error::Cancelled,
                        )));
                    }
                    Err(err) => {
                        metrics.record_failure();
                        let _ = tx.blocking_send(Gemma4StreamEvent::Error(map_gemma_err(err)));
                    }
                }
            });

            Ok(rx)
        })
    }

    fn start_completion_stream(
        &self,
        input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        Box::pin(async move {
            let _queue_slot = self.try_enter_queue()?;
            let permit = Arc::clone(&self.concurrency)
                .acquire_owned()
                .await
                .map_err(|_| Gemma4ApiError::service_unavailable("gemma4 worker closed", 1))?;
            let (model, lease) = self
                .acquire_model(&input.model_id, input.keep_alive)
                .await?;
            let (lease, prepared) = tokio::task::spawn_blocking({
                let model = Arc::clone(&model);
                let prompt = input.prompt;
                move || {
                    let res = model.prepare_completion(&prompt);
                    (lease, res)
                }
            })
            .await
            .map_err(|err| Gemma4ApiError::internal(format!("prompt prep task panicked: {err}")))?;
            let prepared = prepared.map_err(map_gemma_err)?;

            input
                .options
                .validate(prepared.token_count())
                .map_err(map_gemma_err)?;

            let prepared = prepared.with_controls(Arc::clone(&input.cancel), input.seed);
            let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
            let metrics = Arc::clone(&self.metrics);

            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let _lease = lease;
                let tx_delta = tx.clone();
                let tx_progress = tx.clone();
                let res = model.generate_stream(
                    prepared,
                    &input.options,
                    move |delta| {
                        tx_delta
                            .blocking_send(Gemma4StreamEvent::Delta(delta))
                            .map_err(|_| Gemma4Error::Cancelled)
                    },
                    move |progress| {
                        let _ = tx_progress.try_send(Gemma4StreamEvent::Progress(progress));
                    },
                );
                metrics.set_active_gpu_bytes(model.memory_bytes() as u64);
                match res {
                    Ok(done) => {
                        metrics.record_generation(&done);
                        let _ = tx.blocking_send(Gemma4StreamEvent::Finished(done));
                    }
                    Err(Gemma4Error::Cancelled) => {
                        metrics.record_cancelled();
                        let _ = tx.try_send(Gemma4StreamEvent::Error(map_gemma_err(
                            Gemma4Error::Cancelled,
                        )));
                    }
                    Err(err) => {
                        metrics.record_failure();
                        let _ = tx.blocking_send(Gemma4StreamEvent::Error(map_gemma_err(err)));
                    }
                }
            });

            Ok(rx)
        })
    }
}

/// Shared state attached to [`crate::TensaServerState::gemma_chat`] when Gemma 4 serving is
/// enabled.
#[derive(Debug, Clone)]
pub struct Gemma4AppState {
    /// Execution backend (on-demand [`ModelManager`] or custom test executor).
    pub executor: Arc<dyn Gemma4Executor>,
    /// Atomic Prometheus metrics registry.
    pub metrics: Arc<Gemma4Metrics>,
    /// Maximum HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Server shutdown signal so active SSE streams terminate promptly on `SIGINT`/`SIGTERM`.
    pub shutdown: ShutdownSignal,
}

impl Gemma4AppState {
    /// Constructs a production [`Gemma4AppState`] backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        manager: ModelManager,
        default_model_id: impl Into<String>,
        metrics: Arc<Gemma4Metrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandGemma4Executor::new(
            manager,
            default_model_id,
            Arc::clone(&metrics),
        ));
        Self {
            executor,
            metrics,
            max_body_bytes,
            shutdown,
        }
    }

    /// Constructs a [`Gemma4AppState`] from a custom [`Gemma4Executor`] (useful for tests or
    /// custom embeddings).
    #[must_use]
    pub fn with_executor(
        executor: Arc<dyn Gemma4Executor>,
        metrics: Arc<Gemma4Metrics>,
        shutdown: ShutdownSignal,
    ) -> Self {
        Self {
            executor,
            metrics,
            max_body_bytes: DEFAULT_GEMMA4_MAX_BODY_BYTES,
            shutdown,
        }
    }

    /// Returns `true` if `model_id` is handled by this Gemma 4 backend.
    #[must_use]
    pub fn matches_model(&self, model_id: &str) -> bool {
        self.executor.matches_model(model_id)
    }

    /// Resolves an optional requested model name into a registered Gemma 4 model ID.
    ///
    /// # Errors
    ///
    /// Returns `404 Not Found` when an explicit `requested` model ID does not match any registered
    /// Gemma 4 model.
    pub fn resolve_model_id(&self, requested: Option<&str>) -> Result<String, Gemma4ApiError> {
        match requested.map(str::trim).filter(|s| !s.is_empty()) {
            None => Ok(self.executor.default_model_id().to_owned()),
            Some(id) if self.executor.matches_model(id) => Ok(id.to_owned()),
            Some(id) => Err(Gemma4ApiError::not_found(format!(
                "unknown Gemma 4 model `{id}`"
            ))),
        }
    }
}

/// RAII request guard cancelling generation and decrementing in-flight metrics on drop.
pub(crate) struct Gemma4RequestGuard {
    cancel: Arc<AtomicBool>,
    metrics: Arc<Gemma4Metrics>,
}

impl Gemma4RequestGuard {
    pub(crate) fn new(cancel: Arc<AtomicBool>, metrics: Arc<Gemma4Metrics>) -> Self {
        metrics.inc_in_flight();
        Self { cancel, metrics }
    }
}

impl Drop for Gemma4RequestGuard {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.metrics.dec_in_flight();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_render_gemma4_prometheus_metrics() {
        let m = Gemma4Metrics::new();
        m.inc_in_flight();
        m.set_active_gpu_bytes(4 * 1024 * 1024 * 1024);
        m.record_generation(&GenerationResult {
            text: "hi".to_owned(),
            thinking: String::new(),
            tool_calls: Vec::new(),
            prompt_tokens: 120,
            cached_prefix_tokens: 80,
            generated_tokens: 40,
            ttft_secs: 0.05,
            decode_secs: 0.5,
            finish_reason: "stop".to_owned(),
            matched_stop: None,
        });
        m.record_cancelled();
        m.record_failure();
        m.dec_in_flight();

        let text = m.render_prometheus();
        assert!(text.contains("gemma4_requests_total 3\n"));
        assert!(text.contains("gemma4_requests_failed_total 1\n"));
        assert!(text.contains("gemma4_requests_cancelled_total 1\n"));
        assert!(text.contains("gemma4_in_flight_requests 0\n"));
        assert!(text.contains("gemma4_prompt_tokens_total 120\n"));
        assert!(text.contains("gemma4_cached_prefix_tokens_total 80\n"));
        assert!(text.contains("gemma4_prefix_cache_hits_total 1\n"));
        assert!(text.contains("gemma4_tokens_generated_total 40\n"));
        assert!(text.contains("gemma4_decode_tok_per_sec 80.00\n"));
        assert!(text.contains("gemma4_active_gpu_bytes 4294967296\n"));
    }
}
