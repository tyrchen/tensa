//! Native Inkling-2 (`inkling2_loop`) looped MoE chat server backend integrated with
//! [`tensa_runtime::ModelManager`] (`clade:DES-525`, `clade:PLAN-121` Phase 3.4).
#![forbid(unsafe_code)]

pub mod protocol;

use std::{
    collections::BTreeMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use tensa_core::Backend;
use tensa_inkling2::{
    ChatMessage, GenerationOptions, GenerationResult, Inkling2ChatModel, Inkling2Error,
    Inkling2Tokenizer, Inkling2VisionConfig, KvPrecision, ReasoningEffort, RequantConfig,
    SessionId, StreamDelta, ToolDefinition, count_chat_tokens_with_vision,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::ShutdownSignal;
use tokio::sync::{Semaphore, mpsc};

use crate::chat_runtime::{ChatApiError, ChatBoxFuture, QueueGuard, service::acquire_loaded_with};

/// Default maximum HTTP request body size for Inkling-2 multimodal chat requests (64 MiB).
pub const DEFAULT_INKLING2_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Default maximum context length when not explicitly configured.
pub const DEFAULT_INKLING2_MAX_CONTEXT: usize = 32_768;

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 16;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`Inkling2Executor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;
/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type Inkling2ApiError = ChatApiError;

fn map_inkling2_err(err: Inkling2Error) -> Inkling2ApiError {
    match err {
        Inkling2Error::InvalidArgs(msg) | Inkling2Error::InvalidConfig(msg) => {
            Inkling2ApiError::bad_request(msg)
        }
        Inkling2Error::Cancelled => Inkling2ApiError::service_unavailable("request cancelled", 1),
        _ => Inkling2ApiError::internal(err.to_string()),
    }
}

crate::define_family_metrics!(Inkling2Family, Inkling2Metrics, "inkling2");

impl Inkling2Metrics {
    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &GenerationResult, elapsed: Duration) {
        self.counters().record_generation(
            res.prompt_tokens,
            res.cached_prefix_tokens.min(res.prompt_tokens),
            res.completion_tokens,
            0.0,
            elapsed.as_secs_f64(),
            false,
        );
    }
}

/// Resident GPU Inkling-2 chat model managed by [`ModelManager`].
pub struct LoadedInkling2Model {
    /// Serialized access strictly inside `spawn_blocking` (never locked across `.await`).
    model: Option<Arc<Mutex<Inkling2ChatModel<tensa::DefaultBackend>>>>,
    tokenizer: Arc<Inkling2Tokenizer>,
    vision_config: Option<Inkling2VisionConfig>,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<Inkling2Metrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedInkling2Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedInkling2Model")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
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

crate::impl_loaded_chat_model!(LoadedInkling2Model);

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
        let mut runtime_metadata = BTreeMap::new();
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
    async fn acquire_gpu_slot(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            QueueGuard,
            tokio::sync::OwnedSemaphorePermit,
            tensa_runtime::ModelLease,
            Arc<Mutex<Inkling2ChatModel<tensa::DefaultBackend>>>,
        ),
        Inkling2ApiError,
    > {
        let q_guard = QueueGuard::try_acquire(
            &self.queued,
            MAX_QUEUED_REQUESTS,
            "Inkling-2 request queue full; retry shortly",
        )?;
        let permit = Arc::clone(&self.gpu_sem)
            .acquire_owned()
            .await
            .map_err(|_| Inkling2ApiError::service_unavailable("executor closed", 1))?;
        let (lease, model) =
            acquire_loaded_with::<LoadedInkling2Model, _>(
                &self.models,
                &self.model_id,
                keep_alive,
                || "unexpected loaded model type".to_owned(),
                |loaded| {
                    loaded.model.as_ref().map(Arc::clone).ok_or_else(|| {
                        Inkling2ApiError::internal("Inkling-2 model already unloaded")
                    })
                },
            )
            .await?;
        Ok((q_guard, permit, lease, model))
    }

    async fn run_blocking(
        &self,
        keep_alive: Option<Duration>,
        work: impl FnOnce(
            &mut Inkling2ChatModel<tensa::DefaultBackend>,
        ) -> Result<GenerationResult, Inkling2Error>
        + Send
        + 'static,
    ) -> Result<GenerationResult, Inkling2ApiError> {
        let (q_guard, permit, lease, model) = self.acquire_gpu_slot(keep_alive).await?;
        let metrics = Arc::clone(&self.metrics);
        let started = Instant::now();
        tokio::task::spawn_blocking(move || {
            let _hold = (q_guard, permit, lease);
            let mut guard = model
                .lock()
                .map_err(|_| Inkling2ApiError::internal("Inkling-2 mutex poisoned"))?;
            let res = work(&mut guard).map_err(map_inkling2_err)?;
            metrics.record_generation(&res, started.elapsed());
            Ok(res)
        })
        .await
        .map_err(|e| Inkling2ApiError::internal(format!("worker join error: {e}")))?
    }

    async fn run_streaming(
        &self,
        keep_alive: Option<Duration>,
        cancel: Arc<AtomicBool>,
        work: impl FnOnce(
            &mut Inkling2ChatModel<tensa::DefaultBackend>,
            &AtomicBool,
            &mut dyn FnMut(StreamDelta),
        ) -> Result<GenerationResult, Inkling2Error>
        + Send
        + 'static,
    ) -> Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError> {
        let (q_guard, permit, lease, model) = self.acquire_gpu_slot(keep_alive).await?;
        let metrics = Arc::clone(&self.metrics);
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
        tokio::task::spawn_blocking(move || {
            let _hold = (q_guard, permit, lease);
            let started = Instant::now();
            let res = match model.lock() {
                Ok(mut guard) => {
                    let mut emit = |delta: StreamDelta| {
                        if tx.blocking_send(Inkling2StreamEvent::Delta(delta)).is_err() {
                            cancel.store(true, Ordering::Release);
                        }
                    };
                    work(&mut guard, &cancel, &mut emit).map_err(map_inkling2_err)
                }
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
    }
}

impl Inkling2Executor for OnDemandInkling2Executor {
    fn generate_chat(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>> {
        Box::pin(async move {
            self.run_blocking(input.keep_alive, move |m| {
                m.generate_chat(
                    input.session_id,
                    &input.messages,
                    &input.tools,
                    &input.options,
                    &cancel,
                    |_| {},
                )
            })
            .await
        })
    }

    fn generate_chat_stream(
        &self,
        input: Inkling2ChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>> {
        Box::pin(async move {
            self.run_streaming(input.keep_alive, cancel, move |m, c, emit| {
                m.generate_chat(
                    input.session_id,
                    &input.messages,
                    &input.tools,
                    &input.options,
                    c,
                    emit,
                )
            })
            .await
        })
    }

    fn generate_completion(
        &self,
        input: Inkling2CompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, Inkling2ApiError>> {
        Box::pin(async move {
            self.run_blocking(input.keep_alive, move |m| {
                m.generate_completion(
                    input.session_id,
                    &input.prompt,
                    &input.options,
                    &cancel,
                    |_| {},
                )
            })
            .await
        })
    }

    fn generate_completion_stream(
        &self,
        input: Inkling2CompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Inkling2StreamEvent>, Inkling2ApiError>> {
        Box::pin(async move {
            self.run_streaming(input.keep_alive, cancel, move |m, c, emit| {
                m.generate_completion(input.session_id, &input.prompt, &input.options, c, emit)
            })
            .await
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
            let (lease, (tokenizer, vision_config)) =
                acquire_loaded_with::<LoadedInkling2Model, _>(
                    &self.models,
                    &self.model_id,
                    keep_alive,
                    || "unexpected loaded model type".to_owned(),
                    |loaded| Ok((Arc::clone(&loaded.tokenizer), loaded.vision_config.clone())),
                )
                .await?;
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
}

crate::impl_chat_engine_backend!(Inkling2AppState, "inkling2", |s| &s.model_id);
