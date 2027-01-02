//! Native Nemotron-H (`nemotron_h`, e.g. `Cascade-3-30B-A3B`) hybrid Mamba-2 + ReLU² MoE chat
//! server backend integrated with [`tensa_runtime::ModelManager`] (`clade:RFC-160`,
//! `clade:PLAN-122` Phase 3).
#![forbid(unsafe_code)]

mod actor;
mod actor_slot;
pub mod protocol;

use std::{
    collections::BTreeMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::{Duration, Instant},
};

use tensa_core::Backend;
use tensa_nemotron::{
    ChatMessage, DEFAULT_PREFIX_CACHE_SLOTS, GenerationOptions, GenerationResult,
    NemotronChatModel, NemotronError, NemotronKvPrecision, NemotronPromptEncoder,
    NemotronSessionId, StreamDelta, ToolDefinition,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::ShutdownSignal;
use tokio::sync::{Semaphore, mpsc};

use crate::chat_runtime::{ChatApiError, ChatBoxFuture, QueueGuard, service::acquire_loaded_with};

/// Default maximum HTTP request body size for Nemotron-H chat requests (16 MiB).
pub const DEFAULT_NEMOTRON_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum logical context window when not explicitly configured.
pub const DEFAULT_NEMOTRON_MAX_CONTEXT: usize = 32_768;

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 64;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Boxed `Send` future returned by object-safe [`NemotronExecutor`] methods.
pub type BoxFuture<'a, T> = ChatBoxFuture<'a, T>;
/// Structured API error matching OpenAI and Anthropic JSON error envelopes.
pub type NemotronApiError = ChatApiError;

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
        _ => NemotronApiError::internal(err.to_string()),
    }
}

crate::define_family_metrics!(NemotronFamily, NemotronMetrics, "nemotron");

impl NemotronMetrics {
    /// Records telemetry from a completed generation run.
    pub fn record_generation(&self, res: &GenerationResult, elapsed: Duration) {
        self.counters().record_generation(
            res.prompt_tokens,
            res.cached_prompt_tokens.min(res.prompt_tokens),
            res.completion_tokens,
            0.0,
            elapsed.as_secs_f64(),
            false,
        );
    }
}

/// GPU-resident Nemotron-H chat model managed by [`ModelManager`] and driven by a dedicated
/// continuous-batching GPU actor (`1 <= B <= 32`).
pub struct LoadedNemotronModel {
    actor: Option<Arc<actor::NemotronBatchHandle>>,
    prompt_encoder: NemotronPromptEncoder,
    metrics: Arc<NemotronMetrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedNemotronModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedNemotronModel")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.actor.is_some())
            .finish()
    }
}

impl Drop for LoadedNemotronModel {
    fn drop(&mut self) {
        if let Some(actor) = self.actor.take() {
            actor.shutdown_and_join();
        }
        self.metrics.set_active_gpu_bytes(0);
    }
}

crate::impl_loaded_chat_model!(LoadedNemotronModel);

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
        let prompt_encoder = chat_model.prompt_encoder();
        let actor = actor::NemotronBatchHandle::spawn(
            chat_model,
            Arc::clone(&self.backend),
            Arc::clone(&self.metrics),
        )
        .map_err(|e| RuntimeError::LoadFailed {
            id: model_id.clone(),
            reason: e.message,
        })?;
        self.metrics.set_active_gpu_bytes(memory_bytes);
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert(
            "kv".to_owned(),
            format!("{:?}", self.kv_precision).to_ascii_lowercase(),
        );
        runtime_metadata.insert("max_ctx".to_owned(), self.max_context.to_string());
        runtime_metadata.insert("prefix_slots".to_owned(), self.prefix_slots.to_string());
        Ok(Box::new(LoadedNemotronModel {
            actor: Some(Arc::new(actor)),
            prompt_encoder,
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
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
}

impl OnDemandNemotronExecutor {
    async fn acquire_actor(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<actor::NemotronBatchHandle>,
            NemotronPromptEncoder,
        ),
        NemotronApiError,
    > {
        let (lease, (actor, encoder)) = acquire_loaded_with::<LoadedNemotronModel, _>(
            &self.models,
            &self.model_id,
            keep_alive,
            || "unexpected loaded model type".to_owned(),
            |loaded| {
                let actor =
                    loaded.actor.as_ref().map(Arc::clone).ok_or_else(|| {
                        NemotronApiError::internal("Nemotron model already unloaded")
                    })?;
                Ok((actor, loaded.prompt_encoder.clone()))
            },
        )
        .await?;
        Ok((lease, actor, encoder))
    }

    async fn submit_stream(
        &self,
        keep_alive: Option<Duration>,
        options: GenerationOptions,
        cancel: Arc<AtomicBool>,
        encode: impl FnOnce(NemotronPromptEncoder) -> Result<Vec<u32>, NemotronApiError>
        + Send
        + 'static,
    ) -> Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError> {
        let started = Instant::now();
        let q_guard = QueueGuard::try_acquire(
            &self.queued,
            MAX_QUEUED_REQUESTS,
            "Nemotron request queue full; retry shortly",
        )?;
        let (lease, actor, encoder) = self.acquire_actor(keep_alive).await?;
        let prompt_tokens = tokio::task::spawn_blocking(move || encode(encoder))
            .await
            .map_err(|e| NemotronApiError::internal(format!("tokenize join error: {e}")))??;
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
        actor.submit(actor::ActorRequest {
            prompt_tokens,
            options,
            cancel,
            tx,
            started,
            _lease: lease,
            _q_guard: q_guard,
        })?;
        Ok(rx)
    }

    async fn collect_stream(
        mut rx: mpsc::Receiver<NemotronStreamEvent>,
    ) -> Result<GenerationResult, NemotronApiError> {
        while let Some(ev) = rx.recv().await {
            match ev {
                NemotronStreamEvent::Delta(_) => {}
                NemotronStreamEvent::Done(res) => return Ok(res),
                NemotronStreamEvent::Error(err) => return Err(err),
            }
        }
        Err(NemotronApiError::service_unavailable(
            "Nemotron GPU stream closed unexpectedly",
            1,
        ))
    }
}

impl NemotronExecutor for OnDemandNemotronExecutor {
    fn generate_chat(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move {
            let rx = self.generate_chat_stream(input, cancel).await?;
            Self::collect_stream(rx).await
        })
    }

    fn generate_chat_stream(
        &self,
        input: NemotronChatInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>> {
        Box::pin(async move {
            let opts_for_enc = input.options.clone();
            self.submit_stream(input.keep_alive, input.options, cancel, move |enc| {
                enc.encode_chat_prompt(&input.messages, &input.tools, &opts_for_enc)
                    .map_err(map_nemotron_err)
            })
            .await
        })
    }

    fn generate_completion(
        &self,
        input: NemotronCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<GenerationResult, NemotronApiError>> {
        Box::pin(async move {
            let rx = self.generate_completion_stream(input, cancel).await?;
            Self::collect_stream(rx).await
        })
    }

    fn generate_completion_stream(
        &self,
        input: NemotronCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> BoxFuture<'_, Result<mpsc::Receiver<NemotronStreamEvent>, NemotronApiError>> {
        Box::pin(async move {
            let mut options = input.options;
            options.enable_thinking = false;
            self.submit_stream(input.keep_alive, options, cancel, move |enc| {
                enc.encode_text(&input.prompt).map_err(map_nemotron_err)
            })
            .await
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
            let (lease, _actor, encoder) = self.acquire_actor(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                let _hold = lease;
                encoder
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

crate::impl_chat_engine_backend!(NemotronAppState, "nemotron", |s| &s.model_id);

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
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
        });
        Self::with_executor(model_id, executor, metrics, max_body_bytes, shutdown)
    }

    /// Builds a server state with a custom [`NemotronExecutor`].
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_render_nemotron_prefix_and_speculative_prometheus_metrics() {
        let m = NemotronMetrics::new();
        m.record_prefix_cache_hit(256);
        m.record_speculative(12, 8);
        assert_eq!(m.prefix_cache_hits(), 1);
        assert_eq!(m.prefix_cache_hit_tokens(), 256);
        assert_eq!(m.speculative_draft_tokens(), 12);
        assert_eq!(m.speculative_accepted_tokens(), 8);
        let text = m.render_prometheus();
        assert!(text.contains("nemotron_prefix_cache_hit_tokens_total 256\n"));
        assert!(text.contains("nemotron_speculative_draft_tokens_total 12\n"));
        assert!(text.contains("nemotron_speculative_accepted_tokens_total 8\n"));
    }
}
