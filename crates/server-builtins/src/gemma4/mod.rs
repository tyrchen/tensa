//! Native Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) chat & multimodal server backend
//! integrated with [`tensa_runtime::ModelManager`] (`clade:DES-479`).
#![forbid(unsafe_code)]

mod actor;
pub mod protocol;

use std::{
    collections::BTreeMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::Duration,
};

use tensa_core::Backend;
use tensa_gemma4::{
    BaseQuantMode, ChatMessage, Error as Gemma4Error, Gemma4ChatModel, GenerationOptions,
    GenerationProgress, GenerationResult, GuidanceError, LoadOptions, ResponseFormat, StreamDelta,
    ToolDefinition,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::ShutdownSignal;
use tokio::sync::mpsc;

use crate::chat_runtime::{ChatApiError, ChatBoxFuture, QueueGuard, service::acquire_loaded_with};

/// Default maximum HTTP request body size for Gemma 4 multimodal requests (64 MiB).
pub const DEFAULT_GEMMA4_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 64;

/// Boxed `Send` future returned by object-safe [`Gemma4Executor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;
/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type Gemma4ApiError = ChatApiError;

fn map_gemma_err(err: Gemma4Error) -> Gemma4ApiError {
    match err {
        Gemma4Error::Guidance(
            GuidanceError::InvalidSchema(_)
            | GuidanceError::Unsupported(_)
            | GuidanceError::Limit(_),
        ) => Gemma4ApiError::bad_request(err.to_string()),
        Gemma4Error::Length { .. } => Gemma4ApiError::unprocessable_entity(err.to_string()),
        Gemma4Error::Guidance(_) => Gemma4ApiError::internal(err.to_string()),
        Gemma4Error::InvalidInput(msg) => Gemma4ApiError::bad_request(msg),
        Gemma4Error::Cancelled => Gemma4ApiError::service_unavailable("request cancelled", 1),
        Gemma4Error::Backbone(e) => Gemma4ApiError::internal(e.to_string()),
        Gemma4Error::Tokenizer(msg) => Gemma4ApiError::internal(msg),
    }
}

crate::define_family_metrics!(Gemma4Family, Gemma4Metrics, "gemma4");

impl Gemma4Metrics {
    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &GenerationResult) {
        self.counters().record_generation(
            res.prompt_tokens,
            res.cached_prefix_tokens.min(res.prompt_tokens),
            res.generated_tokens,
            res.ttft_secs,
            res.decode_secs,
            false,
        );
    }
}

/// Resident GPU Gemma 4 chat model managed by [`ModelManager`] and driven by a dedicated
/// continuous-batching GPU actor (`1 <= B <= 16`).
pub struct LoadedGemma4Model {
    model: Option<Arc<Gemma4ChatModel<tensa::DefaultBackend>>>,
    actor: Option<Arc<actor::Gemma4BatchHandle>>,
    backend: Arc<tensa::DefaultBackend>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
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
        if let Some(actor) = self.actor.take() {
            actor.shutdown_and_join();
        }
        self.backend.with_autoreleasepool(|| {
            let _ = self.model.take();
        });
    }
}

crate::impl_loaded_chat_model!(LoadedGemma4Model);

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
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert(
            "quant".to_owned(),
            format!("{:?}", self.quant_mode).to_ascii_lowercase(),
        );
        if model.supports_images() {
            runtime_metadata.insert("vision".to_owned(), "enabled".to_owned());
        }
        let model = Arc::new(model);
        let actor = actor::Gemma4BatchHandle::spawn(
            Arc::clone(&model),
            Arc::clone(&self.backend),
            Arc::clone(&self.metrics),
        )
        .map_err(|e| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason: e.message,
        })?;
        Ok(Box::new(LoadedGemma4Model {
            model: Some(model),
            actor: Some(Arc::new(actor)),
            backend: Arc::clone(&self.backend),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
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
    /// Requested output language, compiled before starting the response stream.
    pub response_format: ResponseFormat,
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

/// Production [`Gemma4Executor`] backed by [`ModelManager`] on-demand loading and a continuous-
/// batching GPU actor (`1 <= B <= 16`).
#[derive(Debug, Clone)]
pub struct OnDemandGemma4Executor {
    manager: ModelManager,
    default_model_id: String,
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
            queued: Arc::new(AtomicUsize::new(0)),
            metrics,
        }
    }

    async fn acquire_model(
        &self,
        model_id: &str,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            Arc<Gemma4ChatModel<tensa::DefaultBackend>>,
            Arc<actor::Gemma4BatchHandle>,
            tensa_runtime::ModelLease,
        ),
        Gemma4ApiError,
    > {
        let (lease, (model, actor)) = acquire_loaded_with::<LoadedGemma4Model, _>(
            &self.manager,
            model_id,
            keep_alive,
            || format!("loaded model `{model_id}` is not a Gemma 4 chat engine"),
            |loaded| {
                let model = loaded
                    .model()
                    .ok_or_else(|| Gemma4ApiError::internal("Gemma 4 model already unloaded"))?;
                let actor =
                    loaded.actor.as_ref().map(Arc::clone).ok_or_else(|| {
                        Gemma4ApiError::internal("Gemma 4 actor already shut down")
                    })?;
                Ok((model, actor))
            },
        )
        .await?;
        self.metrics
            .set_active_gpu_bytes(model.memory_bytes() as u64);
        Ok((model, actor, lease))
    }

    async fn submit_prepared(
        &self,
        model_id: &str,
        keep_alive: Option<Duration>,
        prep: impl FnOnce(
            &Gemma4ChatModel<tensa::DefaultBackend>,
        ) -> Result<
            (
                tensa_gemma4::PreparedPrompt,
                GenerationOptions,
                Option<Arc<dyn tensa_gemma4::CompiledGrammar>>,
            ),
            Gemma4Error,
        > + Send
        + 'static,
    ) -> Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError> {
        let queue_slot = QueueGuard::try_acquire(
            &self.queued,
            MAX_QUEUED_REQUESTS,
            "Gemma 4 inference queue is full; retry shortly",
        )?;
        let (model, actor, lease) = self.acquire_model(model_id, keep_alive).await?;
        let (lease, res) = tokio::task::spawn_blocking(move || (lease, prep(&model)))
            .await
            .map_err(|err| Gemma4ApiError::internal(format!("prompt prep task panicked: {err}")))?;
        let (prepared, options, grammar) = res.map_err(map_gemma_err)?;
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
        actor.submit(actor::Gemma4ActorRequest {
            prepared,
            options,
            grammar,
            tx,
            _lease: lease,
            _queue_slot: queue_slot,
        })?;
        Ok(rx)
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
            let (model, _actor, lease) = self.acquire_model(&model_id, keep_alive).await?;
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
            let options = input.options.with_response_format(input.response_format);
            self.submit_prepared(&input.model_id, input.keep_alive, move |model| {
                let prompt = model
                    .prepare_chat(&input.messages, &input.tools, input.enable_thinking)?
                    .with_controls(input.cancel, input.seed);
                let grammar = model.prepare_format(&prompt, &options)?;
                Ok((prompt, options.sampling, grammar))
            })
            .await
        })
    }

    fn start_completion_stream(
        &self,
        input: Gemma4CompletionInput,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<Gemma4StreamEvent>, Gemma4ApiError>> {
        Box::pin(async move {
            self.submit_prepared(&input.model_id, input.keep_alive, move |model| {
                let prepared = model.prepare_completion(&input.prompt)?;
                input.options.validate(prepared.token_count())?;
                Ok((
                    prepared.with_controls(input.cancel, input.seed),
                    input.options,
                    None,
                ))
            })
            .await
        })
    }
}

/// Shared state attached to [`tensa_server::TensaServerState`] when Gemma 4 serving is enabled.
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

crate::impl_chat_engine_backend!(Gemma4AppState, "gemma4", |s| s.executor.default_model_id());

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

    /// Constructs a [`Gemma4AppState`] from a custom [`Gemma4Executor`].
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
        m.record_prefix_cache_hit(80);
        m.record_speculative(9, 6);
        m.record_cancelled();
        m.record_failure();
        m.dec_in_flight();

        assert_eq!(m.prefix_cache_hits(), 1);
        assert_eq!(m.prefix_cache_hit_tokens(), 80);
        assert_eq!(m.speculative_draft_tokens(), 9);
        assert_eq!(m.speculative_accepted_tokens(), 6);
        let snapshot = m.counters().snapshot();
        assert_eq!(snapshot.ttft_micros_total, 50_000);
        assert_eq!(snapshot.decode_micros_total, 500_000);
        assert_eq!(snapshot.decode_tokens_per_second, 80.0);
        assert_eq!(snapshot.requests_total, 3);
        let text = m.render_prometheus();
        assert!(text.contains("gemma4_requests_total 3\n"));
        assert!(text.contains("gemma4_requests_failed_total 1\n"));
        assert!(text.contains("gemma4_requests_cancelled_total 1\n"));
        assert!(text.contains("gemma4_in_flight_requests 0\n"));
        assert!(text.contains("gemma4_prompt_tokens_total 120\n"));
        assert!(text.contains("gemma4_cached_prefix_tokens_total 80\n"));
        assert!(text.contains("gemma4_prefix_cache_hits_total 1\n"));
        assert!(text.contains("gemma4_prefix_cache_hit_tokens_total 80\n"));
        assert!(text.contains("gemma4_speculative_draft_tokens_total 9\n"));
        assert!(text.contains("gemma4_speculative_accepted_tokens_total 6\n"));
        assert!(text.contains("gemma4_tokens_generated_total 40\n"));
        assert!(text.contains("gemma4_decode_tok_per_sec 80.00\n"));
        assert!(text.contains("gemma4_active_gpu_bytes 4294967296\n"));
    }
}
