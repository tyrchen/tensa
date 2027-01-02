//! On-demand + direct executors, [`BlueprintVlmAppState`], [`ChatProtocolService`] wiring,
//! [`BlueprintVlmChatBackend`], and [`BlueprintVlm`] [`ModelAdapter`] reusing
//! [`crate::chat_runtime`] with zero duplicated HTTP/SSE boilerplate.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::{Duration, Instant},
};

use axum::http::HeaderMap;
use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_model_kit::{BlueprintBatchConfig, BlueprintBatchStats, KvQuantMode, SamplerConfig};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tensa_server::ShutdownSignal;
use tokio::sync::{Semaphore, mpsc};

use super::{
    BlueprintLmCompletionInput, BlueprintLmDelta, BlueprintLmGenerationOptions,
    BlueprintLmGenerationResult, BlueprintLmRole, BlueprintLmStreamEvent,
    batch_runner::{BlueprintVlmBatchRunner, DEFAULT_BLUEPRINT_MAX_BATCH_SEQS},
    vlm_engine::{
        BlueprintVlmEngine, BlueprintVlmMessage, BlueprintVlmPart, validate_vlm_inline_image,
    },
};
use crate::chat_runtime::{
    ChatApiError, ChatBoxFuture, ChatCompletionOutput, ChatEngineBackend, ChatMetricsCounters,
    ChatStreamDelta, ChatStreamEvent, ChatUsage, QueueGuard,
    anthropic::resolve_anthropic_thinking_value,
    dispatch::{
        ChatProtocolService, NormalizedChatRequest, NormalizedCompletionRequest, ProtocolPolicy,
    },
    messages::{MessageParsePolicy, NormalizedContentPart, NormalizedMessage, NormalizedRole},
    openai::{DEFAULT_MAX_TOKENS_CAP, resolve_enable_thinking},
    service::acquire_loaded_with,
    token_lm::record_token_lm_generation,
};

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 32;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

crate::define_family_metrics!(BlueprintVlmFamily, BlueprintVlmMetrics, "blueprint_vlm");

impl BlueprintVlmMetrics {
    /// Records telemetry from a completed multimodal generation run.
    pub fn record_generation(&self, res: &BlueprintLmGenerationResult, elapsed: Duration) {
        record_token_lm_generation(self, res, elapsed);
    }
}

/// Multimodal chat generation request payload passed to [`BlueprintVlmExecutor`].
#[derive(Debug, Clone)]
pub struct BlueprintVlmChatInput {
    /// Multimodal conversation messages (text + inline base64 image URIs).
    pub messages: Vec<BlueprintVlmMessage>,
    /// Decoding options.
    pub options: BlueprintLmGenerationOptions,
    /// Optional per-request idle keep-alive override.
    pub keep_alive: Option<Duration>,
}

/// Object-safe async execution interface for Blueprint VLM serving.
pub trait BlueprintVlmExecutor: fmt::Debug + Send + Sync + 'static {
    /// Non-streaming multimodal chat completion.
    fn generate_chat(
        &self,
        input: BlueprintVlmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>>;
    /// Streaming multimodal chat completion.
    fn generate_chat_stream(
        &self,
        input: BlueprintVlmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>>;
    /// Non-streaming text completion.
    fn generate_completion(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>>;
    /// Streaming text completion.
    fn generate_completion_stream(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>>;
    /// Counts multimodal prompt tokens (including expanded visual token counts).
    fn count_chat_tokens(
        &self,
        messages: Vec<BlueprintVlmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>>;
}

/// GPU-resident Blueprint VLM model managed by [`ModelManager`].
pub struct LoadedBlueprintVlmModel {
    runner: Option<Arc<BlueprintVlmBatchRunner<tensa::DefaultBackend>>>,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<BlueprintVlmMetrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedBlueprintVlmModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedBlueprintVlmModel")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.runner.is_some())
            .finish()
    }
}

impl LoadedBlueprintVlmModel {
    /// Wraps a loaded GPU VLM engine in a continuous-batching runner for registration in
    /// [`ModelManager`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if continuous-batch KV slot allocation fails.
    pub fn try_new(
        engine: BlueprintVlmEngine<tensa::DefaultBackend>,
        backend: Arc<tensa::DefaultBackend>,
        metrics: Arc<BlueprintVlmMetrics>,
        model_id: String,
        mut runtime_metadata: BTreeMap<String, String>,
    ) -> Result<Self, String> {
        let cfg = BlueprintBatchConfig::default()
            .with_max_num_seqs(DEFAULT_BLUEPRINT_MAX_BATCH_SEQS)
            .with_max_seq_len(engine.max_context())
            .with_kv_mode(engine.kv_mode());
        let m = Arc::clone(&metrics);
        let runner = Arc::new(BlueprintVlmBatchRunner::from_engine(
            engine,
            cfg,
            Arc::new(move |res, elapsed| m.record_generation(res, elapsed)),
        )?);
        let memory_bytes = runner.resident_bytes();
        runtime_metadata.insert(
            "max_batch_seqs".to_owned(),
            DEFAULT_BLUEPRINT_MAX_BATCH_SEQS.to_string(),
        );
        metrics.set_active_gpu_bytes(memory_bytes);
        Ok(Self {
            runner: Some(runner),
            backend,
            metrics,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
        })
    }
}

impl Drop for LoadedBlueprintVlmModel {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.runner.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl LoadedModel for LoadedBlueprintVlmModel {
    fn capabilities(&self) -> &[ModelCapability] {
        &self.capabilities
    }
    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        self.runtime_metadata.clone()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// On-demand [`ModelLoader`] loading a declarative Blueprint VLM checkpoint onto
/// [`tensa::DefaultBackend`].
#[derive(Debug)]
pub struct BlueprintVlmModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    default_quant: LoadTimeQuantBits,
    kv_mode: KvQuantMode,
    metrics: Arc<BlueprintVlmMetrics>,
}

impl BlueprintVlmModelLoader {
    /// Creates an on-demand VLM loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
        metrics: Arc<BlueprintVlmMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            default_quant,
            kv_mode,
            metrics,
        }
    }
}

impl ModelLoader for BlueprintVlmModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let engine = self
            .backend
            .with_autoreleasepool(|| {
                BlueprintVlmEngine::load_gpu(
                    Arc::clone(&self.backend),
                    &model_dir,
                    self.max_context,
                    self.default_quant,
                    self.kv_mode,
                )
            })
            .map_err(|reason| RuntimeError::LoadFailed {
                id: model_id.clone(),
                reason,
            })?;
        let bp = engine.blueprint();
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert(
            "engine".to_owned(),
            "tensa-model-kit-blueprint-vlm".to_owned(),
        );
        runtime_metadata.insert("model_type".to_owned(), bp.model_type.clone());
        runtime_metadata.insert("family".to_owned(), format!("{:?}", bp.family));
        runtime_metadata.insert(
            "vision_arch".to_owned(),
            format!("{:?}", engine.vision_architecture()),
        );
        runtime_metadata.insert("vision".to_owned(), "enabled".to_owned());
        runtime_metadata.insert("layers".to_owned(), bp.num_layers().to_string());
        runtime_metadata.insert("max_ctx".to_owned(), engine.max_context().to_string());
        runtime_metadata.insert(
            "kvCacheMode".to_owned(),
            engine.kv_mode().as_str().to_owned(),
        );
        runtime_metadata.insert(
            "kvCompressionRatio".to_owned(),
            format!("{:.2}x", engine.kv_compression_ratio()),
        );
        let loaded = LoadedBlueprintVlmModel::try_new(
            engine,
            Arc::clone(&self.backend),
            Arc::clone(&self.metrics),
            model_id.clone(),
            runtime_metadata,
        )
        .map_err(|reason| RuntimeError::LoadFailed {
            id: model_id,
            reason,
        })?;
        Ok(Box::new(loaded))
    }
}

fn run_vlm_chat_blocking<B: Backend + 'static>(
    engine: &Arc<Mutex<BlueprintVlmEngine<B>>>,
    messages: &[BlueprintVlmMessage],
    opts: &BlueprintLmGenerationOptions,
    cancel: &AtomicBool,
    metrics: &BlueprintVlmMetrics,
    on_delta: impl FnMut(BlueprintLmDelta),
) -> Result<BlueprintLmGenerationResult, ChatApiError> {
    let started = Instant::now();
    let mut guard = engine
        .lock()
        .map_err(|_| ChatApiError::internal("Blueprint VLM engine mutex poisoned"))?;
    let res = guard.generate_multimodal(messages, opts, cancel, on_delta)?;
    metrics.record_generation(&res, started.elapsed());
    Ok(res)
}

fn run_vlm_completion_blocking<B: Backend + 'static>(
    engine: &Arc<Mutex<BlueprintVlmEngine<B>>>,
    prompt: &str,
    opts: &BlueprintLmGenerationOptions,
    cancel: &AtomicBool,
    metrics: &BlueprintVlmMetrics,
    on_delta: impl FnMut(BlueprintLmDelta),
) -> Result<BlueprintLmGenerationResult, ChatApiError> {
    let started = Instant::now();
    let mut guard = engine
        .lock()
        .map_err(|_| ChatApiError::internal("Blueprint VLM engine mutex poisoned"))?;
    let toks = guard.prompt_encoder().encode(prompt)?;
    let res = guard.generate_text_tokens(&toks, opts, cancel, on_delta)?;
    metrics.record_generation(&res, started.elapsed());
    Ok(res)
}

async fn run_vlm_batch_chat<B: Backend + 'static>(
    vlm_runner: Arc<BlueprintVlmBatchRunner<B>>,
    input: BlueprintVlmChatInput,
    cancel: Arc<AtomicBool>,
    hold: Option<Box<dyn Send>>,
) -> Result<BlueprintLmGenerationResult, ChatApiError> {
    let vr = Arc::clone(&vlm_runner);
    let enable_thinking = input.options.enable_thinking;
    let prompt = tokio::task::spawn_blocking(move || {
        vr.prepare_chat_prompt(&input.messages, enable_thinking)
    })
    .await
    .map_err(|e| ChatApiError::internal(format!("Blueprint VLM vision encode panicked: {e}")))??;
    vlm_runner
        .runner()
        .submit_oneshot(prompt, input.options, cancel, hold)
        .await
}

async fn run_vlm_batch_chat_stream<B: Backend + 'static>(
    vlm_runner: Arc<BlueprintVlmBatchRunner<B>>,
    input: BlueprintVlmChatInput,
    cancel: Arc<AtomicBool>,
    hold: Option<Box<dyn Send>>,
) -> Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError> {
    let vr = Arc::clone(&vlm_runner);
    let enable_thinking = input.options.enable_thinking;
    let prompt = tokio::task::spawn_blocking(move || {
        vr.prepare_chat_prompt(&input.messages, enable_thinking)
    })
    .await
    .map_err(|e| ChatApiError::internal(format!("Blueprint VLM vision encode panicked: {e}")))??;
    vlm_runner
        .runner()
        .submit_stream(prompt, input.options, cancel, hold)
}

#[derive(Debug)]
struct OnDemandBlueprintVlmExecutor {
    models: ModelManager,
    model_id: String,
    metrics: Arc<BlueprintVlmMetrics>,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
}

impl OnDemandBlueprintVlmExecutor {
    async fn acquire(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<BlueprintVlmBatchRunner<tensa::DefaultBackend>>,
        ),
        ChatApiError,
    > {
        acquire_loaded_with::<LoadedBlueprintVlmModel, _>(
            &self.models,
            &self.model_id,
            keep_alive,
            || "unexpected loaded VLM model type".to_owned(),
            |loaded| {
                loaded
                    .runner
                    .as_ref()
                    .map(Arc::clone)
                    .ok_or_else(|| ChatApiError::internal("Blueprint VLM model already unloaded"))
            },
        )
        .await
    }
}

impl BlueprintVlmExecutor for OnDemandBlueprintVlmExecutor {
    fn generate_chat(
        &self,
        input: BlueprintVlmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>> {
        Box::pin(async move {
            let _ = &self.metrics;
            let q = QueueGuard::try_acquire(
                &self.queued,
                MAX_QUEUED_REQUESTS,
                "Blueprint VLM request queue full; retry shortly",
            )?;
            let (lease, runner) = self.acquire(input.keep_alive).await?;
            run_vlm_batch_chat(runner, input, cancel, Some(Box::new((q, lease)))).await
        })
    }

    fn generate_chat_stream(
        &self,
        input: BlueprintVlmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>> {
        Box::pin(async move {
            let q = QueueGuard::try_acquire(
                &self.queued,
                MAX_QUEUED_REQUESTS,
                "Blueprint VLM request queue full; retry shortly",
            )?;
            let (lease, runner) = self.acquire(input.keep_alive).await?;
            run_vlm_batch_chat_stream(runner, input, cancel, Some(Box::new((q, lease)))).await
        })
    }

    fn generate_completion(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>> {
        Box::pin(async move {
            let q = QueueGuard::try_acquire(
                &self.queued,
                MAX_QUEUED_REQUESTS,
                "Blueprint VLM request queue full; retry shortly",
            )?;
            let (lease, runner) = self.acquire(input.keep_alive).await?;
            let prompt = runner.prepare_text_prompt(&input.prompt)?;
            runner
                .runner()
                .submit_oneshot(prompt, input.options, cancel, Some(Box::new((q, lease))))
                .await
        })
    }

    fn generate_completion_stream(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>> {
        Box::pin(async move {
            let q = QueueGuard::try_acquire(
                &self.queued,
                MAX_QUEUED_REQUESTS,
                "Blueprint VLM request queue full; retry shortly",
            )?;
            let (lease, runner) = self.acquire(input.keep_alive).await?;
            let prompt = runner.prepare_text_prompt(&input.prompt)?;
            runner
                .runner()
                .submit_stream(prompt, input.options, cancel, Some(Box::new((q, lease))))
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<BlueprintVlmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>> {
        Box::pin(async move {
            let _permit = self
                .count_sem
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| ChatApiError::internal("token counter closed"))?;
            let (_lease, runner) = self.acquire(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                runner
                    .encode_chat(&messages, enable_thinking)
                    .map(|(ids, _)| ids.len())
            })
            .await
            .map_err(|e| ChatApiError::internal(format!("token count task panicked: {e}")))?
        })
    }
}

enum DirectVlmBackend<B: Backend + 'static> {
    Batch(Arc<BlueprintVlmBatchRunner<B>>),
    Serial {
        engine: Arc<Mutex<BlueprintVlmEngine<B>>>,
        metrics: Arc<BlueprintVlmMetrics>,
    },
}

/// Direct backend-generic continuous-batching [`BlueprintVlmExecutor`] wrapping a resident
/// [`BlueprintVlmEngine<B>`].
pub struct DirectBlueprintVlmExecutor<B: Backend + 'static> {
    backend: DirectVlmBackend<B>,
}

impl<B: Backend + 'static> fmt::Debug for DirectBlueprintVlmExecutor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectBlueprintVlmExecutor")
            .field("active_slots", &self.active_slots())
            .finish_non_exhaustive()
    }
}

impl<B: Backend + 'static> DirectBlueprintVlmExecutor<B> {
    /// Wraps an initialized VLM engine in continuous-batching mode (`max_num_seqs = 8`,
    /// `prefix_cache_capacity = 16`), falling back to serial mode if extra slots cannot allocate.
    #[must_use]
    pub fn new(engine: BlueprintVlmEngine<B>, metrics: Arc<BlueprintVlmMetrics>) -> Self {
        let cfg = BlueprintBatchConfig::default()
            .with_max_num_seqs(DEFAULT_BLUEPRINT_MAX_BATCH_SEQS)
            .with_max_seq_len(engine.max_context())
            .with_kv_mode(engine.kv_mode());
        let model = Arc::clone(engine.model());
        let encoder = engine.prompt_encoder();
        let (vs, ve) = engine.vision_boundary_tokens();
        let m = Arc::clone(&metrics);
        let dummy =
            BlueprintVlmEngine::from_model(model, encoder, engine.max_context(), engine.kv_mode());
        let _ = (vs, ve);
        match dummy.and_then(|eng| {
            BlueprintVlmBatchRunner::from_engine(
                eng,
                cfg,
                Arc::new(move |res, elapsed| m.record_generation(res, elapsed)),
            )
        }) {
            Ok(runner) => {
                drop(engine);
                Self {
                    backend: DirectVlmBackend::Batch(Arc::new(runner)),
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "BlueprintVlm continuous batch allocation fell back to serial engine"
                );
                Self {
                    backend: DirectVlmBackend::Serial {
                        engine: Arc::new(Mutex::new(engine)),
                        metrics,
                    },
                }
            }
        }
    }

    /// Wraps an initialized VLM engine with an explicit [`BlueprintBatchConfig`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if KV slot allocation or worker spawn fails.
    pub fn try_new_with_batch_config(
        engine: BlueprintVlmEngine<B>,
        metrics: Arc<BlueprintVlmMetrics>,
        config: BlueprintBatchConfig,
    ) -> Result<Self, String> {
        let runner = Arc::new(BlueprintVlmBatchRunner::from_engine(
            engine,
            config,
            Arc::new(move |res, elapsed| metrics.record_generation(res, elapsed)),
        )?);
        Ok(Self {
            backend: DirectVlmBackend::Batch(runner),
        })
    }

    /// Snapshot of current continuous-batching scheduler statistics.
    #[must_use]
    pub fn batch_stats(&self) -> BlueprintBatchStats {
        match &self.backend {
            DirectVlmBackend::Batch(r) => r.runner().stats(),
            DirectVlmBackend::Serial { .. } => BlueprintBatchStats::default(),
        }
    }

    /// Number of currently occupied active KV slots (`0` when idle).
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.batch_stats().active_slots
    }
}

impl<B: Backend + 'static> BlueprintVlmExecutor for DirectBlueprintVlmExecutor<B> {
    fn generate_chat(
        &self,
        input: BlueprintVlmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>> {
        Box::pin(async move {
            match &self.backend {
                DirectVlmBackend::Batch(runner) => {
                    run_vlm_batch_chat(Arc::clone(runner), input, cancel, None).await
                }
                DirectVlmBackend::Serial { engine, metrics } => {
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        run_vlm_chat_blocking(
                            &eng,
                            &input.messages,
                            &input.options,
                            &cancel,
                            &m,
                            |_| {},
                        )
                    })
                    .await
                    .map_err(|e| {
                        ChatApiError::internal(format!("Blueprint VLM worker panicked: {e}"))
                    })?
                }
            }
        })
    }

    fn generate_chat_stream(
        &self,
        input: BlueprintVlmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>> {
        Box::pin(async move {
            match &self.backend {
                DirectVlmBackend::Batch(runner) => {
                    run_vlm_batch_chat_stream(Arc::clone(runner), input, cancel, None).await
                }
                DirectVlmBackend::Serial { engine, metrics } => {
                    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        let res = run_vlm_chat_blocking(
                            &eng,
                            &input.messages,
                            &input.options,
                            &cancel,
                            &m,
                            |d| {
                                let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
                            },
                        );
                        let _ = tx.blocking_send(match res {
                            Ok(done) => BlueprintLmStreamEvent::Done(done),
                            Err(err) => BlueprintLmStreamEvent::Error(err),
                        });
                    });
                    Ok(rx)
                }
            }
        })
    }

    fn generate_completion(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>> {
        Box::pin(async move {
            match &self.backend {
                DirectVlmBackend::Batch(runner) => {
                    let prompt = runner.prepare_text_prompt(&input.prompt)?;
                    runner
                        .runner()
                        .submit_oneshot(prompt, input.options, cancel, None)
                        .await
                }
                DirectVlmBackend::Serial { engine, metrics } => {
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        run_vlm_completion_blocking(
                            &eng,
                            &input.prompt,
                            &input.options,
                            &cancel,
                            &m,
                            |_| {},
                        )
                    })
                    .await
                    .map_err(|e| {
                        ChatApiError::internal(format!("Blueprint VLM worker panicked: {e}"))
                    })?
                }
            }
        })
    }

    fn generate_completion_stream(
        &self,
        input: BlueprintLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>> {
        Box::pin(async move {
            match &self.backend {
                DirectVlmBackend::Batch(runner) => {
                    let prompt = runner.prepare_text_prompt(&input.prompt)?;
                    runner
                        .runner()
                        .submit_stream(prompt, input.options, cancel, None)
                }
                DirectVlmBackend::Serial { engine, metrics } => {
                    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        let res = run_vlm_completion_blocking(
                            &eng,
                            &input.prompt,
                            &input.options,
                            &cancel,
                            &m,
                            |d| {
                                let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
                            },
                        );
                        let _ = tx.blocking_send(match res {
                            Ok(done) => BlueprintLmStreamEvent::Done(done),
                            Err(err) => BlueprintLmStreamEvent::Error(err),
                        });
                    });
                    Ok(rx)
                }
            }
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<BlueprintVlmMessage>,
        enable_thinking: bool,
        _keep_alive: Option<Duration>,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>> {
        Box::pin(async move {
            match &self.backend {
                DirectVlmBackend::Batch(runner) => {
                    let r = Arc::clone(runner);
                    tokio::task::spawn_blocking(move || {
                        r.encode_chat(&messages, enable_thinking)
                            .map(|(ids, _)| ids.len())
                    })
                    .await
                    .map_err(|e| {
                        ChatApiError::internal(format!("token count task panicked: {e}"))
                    })?
                }
                DirectVlmBackend::Serial { engine, .. } => {
                    let eng = Arc::clone(engine);
                    tokio::task::spawn_blocking(move || {
                        let guard = eng.lock().map_err(|_| {
                            ChatApiError::internal("Blueprint VLM engine mutex poisoned")
                        })?;
                        guard
                            .encode_multimodal_chat(&messages, enable_thinking)
                            .map(|(ids, _)| ids.len())
                    })
                    .await
                    .map_err(|e| {
                        ChatApiError::internal(format!("token count task panicked: {e}"))
                    })?
                }
            }
        })
    }
}

/// Shared application state attached to `tensa-server` for Blueprint VLM chat endpoints.
#[derive(Debug, Clone)]
pub struct BlueprintVlmAppState {
    /// Registered canonical model identifier.
    pub model_id: String,
    /// Execution backend (on-demand `ModelManager` or direct engine).
    pub executor: Arc<dyn BlueprintVlmExecutor>,
    /// Lock-free Prometheus telemetry registry.
    pub metrics: Arc<BlueprintVlmMetrics>,
    /// Maximum accepted HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Host shutdown broadcast signal.
    pub shutdown: ShutdownSignal,
}

impl BlueprintVlmAppState {
    /// Constructs an on-demand application state backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        models: ModelManager,
        model_id: String,
        metrics: Arc<BlueprintVlmMetrics>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandBlueprintVlmExecutor {
            models,
            model_id: model_id.clone(),
            metrics: Arc::clone(&metrics),
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
        });
        Self::with_executor(model_id, executor, metrics, max_body_bytes, shutdown)
    }

    /// Constructs an application state backed by a custom [`BlueprintVlmExecutor`].
    #[must_use]
    pub fn with_executor(
        model_id: String,
        executor: Arc<dyn BlueprintVlmExecutor>,
        metrics: Arc<BlueprintVlmMetrics>,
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

    /// Returns `true` when `requested` targets this checkpoint or its family alias.
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        let trimmed = requested.trim();
        trimmed == self.model_id || trimmed.eq_ignore_ascii_case("blueprint-vlm")
    }
}

impl ChatEngineBackend for BlueprintVlmAppState {
    fn family(&self) -> &'static str {
        "blueprint-vlm"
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

fn map_vlm_output(res: &BlueprintLmGenerationResult) -> ChatCompletionOutput {
    ChatCompletionOutput {
        text: res.text.clone(),
        reasoning: String::new(),
        tool_calls: Vec::new(),
        finish_reason: res.finish_reason,
        matched_stop: res.matched_stop.clone(),
        usage: ChatUsage {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.completion_tokens,
            cached_tokens: res.cached_prompt_tokens,
        },
    }
}

fn build_sampler(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
) -> Result<SamplerConfig, ChatApiError> {
    let mut cfg = SamplerConfig::default();
    if let Some(t) = temperature {
        cfg.temperature = t;
    }
    if let Some(p) = top_p {
        cfg.top_p = p;
    }
    if let Some(k) = top_k {
        cfg.top_k = k;
    }
    if let Some(rp) = repetition_penalty {
        cfg.repetition_penalty = rp;
    }
    if let Some(s) = seed {
        cfg.seed = s;
    }
    cfg.validate()
        .map_err(|e| ChatApiError::bad_request(e.to_string()))?;
    Ok(cfg)
}

fn to_vlm_messages(msgs: Vec<NormalizedMessage>) -> Vec<BlueprintVlmMessage> {
    msgs.into_iter()
        .map(|m| {
            let role = match m.role {
                NormalizedRole::System => BlueprintLmRole::System,
                NormalizedRole::User => BlueprintLmRole::User,
                NormalizedRole::Assistant => BlueprintLmRole::Assistant,
                NormalizedRole::Tool => BlueprintLmRole::Tool,
            };
            let parts = m
                .parts
                .into_iter()
                .map(|p| match p {
                    NormalizedContentPart::Text(t) => BlueprintVlmPart::Text(t),
                    NormalizedContentPart::Image(u)
                    | NormalizedContentPart::DetailedImage { url: u, .. } => {
                        BlueprintVlmPart::ImageUri(u)
                    }
                    NormalizedContentPart::Placeholder(ph) => BlueprintVlmPart::Text(ph.to_owned()),
                })
                .collect();
            BlueprintVlmMessage { role, parts }
        })
        .collect()
}

impl ChatProtocolService for BlueprintVlmAppState {
    type ChatReq = BlueprintVlmChatInput;
    type CompletionReq = BlueprintLmCompletionInput;
    type StreamItem = BlueprintLmStreamEvent;

    const POLICY: ProtocolPolicy = {
        let mut p = ProtocolPolicy::lenient_base("blueprint-vlm", "blueprint_vlm", "Blueprint VLM");
        p.msg_policy = MessageParsePolicy {
            accept_images: true,
            reject_non_user_images: true,
            allow_image_part_top_url: true,
            validate_image: Some(validate_vlm_inline_image),
            fold_anthropic_thinking_into_text: true,
            ..MessageParsePolicy::LENIENT_TEXT
        };
        p.reject_chat_n_gt_1 = true;
        p.chat_sse_separate_usage_when_requested = true;
        p
    };

    fn map_stream_event(item: Self::StreamItem) -> Option<ChatStreamEvent> {
        match item {
            BlueprintLmStreamEvent::Delta(BlueprintLmDelta::Text(t)) => {
                Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t)))
            }
            BlueprintLmStreamEvent::Done(done) => {
                Some(ChatStreamEvent::Done(map_vlm_output(&done)))
            }
            BlueprintLmStreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
        }
    }

    fn lower_chat(
        &self,
        _headers: &HeaderMap,
        req: NormalizedChatRequest,
    ) -> Result<Self::ChatReq, ChatApiError> {
        let max_tokens = req.max_tokens.unwrap_or(2048).min(DEFAULT_MAX_TOKENS_CAP);
        if max_tokens == 0 && !req.is_responses && !req.is_anthropic {
            return Err(ChatApiError::bad_request("max_tokens must be >= 1"));
        }
        let enable_thinking = if req.is_anthropic {
            resolve_anthropic_thinking_value(req.anthropic_thinking.as_ref(), false)?
        } else if req.is_responses {
            false
        } else {
            resolve_enable_thinking(
                req.enable_thinking,
                req.reasoning_effort.as_deref(),
                req.chat_template_kwargs.as_ref(),
                false,
            )?
        };
        Ok(BlueprintVlmChatInput {
            messages: to_vlm_messages(req.messages),
            options: BlueprintLmGenerationOptions {
                max_tokens,
                sampler: build_sampler(
                    req.temperature,
                    req.top_p,
                    req.top_k,
                    req.repetition_penalty,
                    req.seed,
                )?,
                stop_sequences: req.stop_sequences,
                enable_thinking,
            },
            keep_alive: req.keep_alive,
        })
    }

    fn lower_completion(
        &self,
        _headers: &HeaderMap,
        req: NormalizedCompletionRequest,
    ) -> Result<Self::CompletionReq, ChatApiError> {
        let max_tokens = req.max_tokens.unwrap_or(1024).min(DEFAULT_MAX_TOKENS_CAP);
        if max_tokens == 0 {
            return Err(ChatApiError::bad_request("max_tokens must be >= 1"));
        }
        Ok(BlueprintLmCompletionInput {
            prompt: req.prompt,
            options: BlueprintLmGenerationOptions {
                max_tokens,
                sampler: build_sampler(req.temperature, req.top_p, req.top_k, None, req.seed)?,
                stop_sequences: req.stop_sequences,
                enable_thinking: false,
            },
            keep_alive: req.keep_alive,
        })
    }

    fn count_tokens(
        &self,
        req: NormalizedChatRequest,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>> {
        Box::pin(async move {
            let enable_thinking =
                resolve_anthropic_thinking_value(req.anthropic_thinking.as_ref(), false)?;
            self.executor
                .count_chat_tokens(
                    to_vlm_messages(req.messages),
                    enable_thinking,
                    req.keep_alive,
                )
                .await
        })
    }

    crate::impl_chat_protocol_executor_forward!(map_vlm_output);
}
