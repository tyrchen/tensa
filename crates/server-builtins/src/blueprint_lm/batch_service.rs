//! Continuous-batching direct & on-demand [`super::BlueprintLmExecutor`] implementations
//! backed by [`super::batch_runner::BlueprintBatchRunner`].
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

use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintBatchConfig, BlueprintBatchPrompt, BlueprintBatchStats, KvQuantMode,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
    Result as RuntimeResult, RuntimeError,
};
use tokio::sync::{Semaphore, mpsc};

use super::{
    BlueprintLmChatInput, BlueprintLmCompletionInput, BlueprintLmEngine, BlueprintLmExecutor,
    BlueprintLmGenerationResult, BlueprintLmMessage, BlueprintLmMetrics, BlueprintLmStreamEvent,
    BlueprintPromptEncoder,
    batch_runner::{
        BlueprintBatchRunner, DEFAULT_BLUEPRINT_MAX_BATCH_SEQS, MetricsHook, STREAM_CHANNEL_CAP,
    },
};
use crate::chat_runtime::{ChatApiError, ChatBoxFuture, QueueGuard, service::acquire_loaded_with};

const MAX_QUEUED_REQUESTS: usize = 64;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

enum DirectLmBackend<B: Backend + 'static> {
    Batch(Arc<BlueprintBatchRunner<B>>),
    Serial {
        engine: Arc<Mutex<BlueprintLmEngine<B>>>,
        metrics: Arc<BlueprintLmMetrics>,
    },
}

/// Direct backend-generic continuous-batching [`BlueprintLmExecutor`] wrapping a resident
/// [`BlueprintLmEngine<B>`] (coalesces up to `max_num_seqs` concurrent requests with prefix KV
/// caching and immediate slot reclamation on completion/disconnect).
pub struct DirectBlueprintLmExecutor<B: Backend + 'static> {
    backend: DirectLmBackend<B>,
    encoder: BlueprintPromptEncoder,
}

impl<B: Backend + 'static> fmt::Debug for DirectBlueprintLmExecutor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectBlueprintLmExecutor")
            .field("active_slots", &self.active_slots())
            .finish_non_exhaustive()
    }
}

impl<B: Backend + 'static> DirectBlueprintLmExecutor<B> {
    /// Wraps an initialized [`BlueprintLmEngine<B>`] with default continuous-batching settings
    /// (`max_num_seqs = 8`, `prefix_cache_capacity = 16`), gracefully falling back to serial
    /// execution if additional KV slots cannot be allocated on a constrained device.
    #[must_use]
    pub fn new(engine: BlueprintLmEngine<B>, metrics: Arc<BlueprintLmMetrics>) -> Self {
        let model = Arc::clone(engine.model());
        let encoder = engine.prompt_encoder();
        let cfg = BlueprintBatchConfig::default()
            .with_max_num_seqs(DEFAULT_BLUEPRINT_MAX_BATCH_SEQS)
            .with_max_seq_len(engine.max_context())
            .with_kv_mode(engine.kv_mode());
        let m = Arc::clone(&metrics);
        let hook: MetricsHook = Arc::new(move |res, elapsed| {
            m.record_generation(res, elapsed);
        });
        match BlueprintBatchRunner::spawn(model, encoder.clone(), cfg, hook) {
            Ok(runner) => {
                drop(engine);
                Self {
                    backend: DirectLmBackend::Batch(Arc::new(runner)),
                    encoder,
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "BlueprintLm continuous batch allocation fell back to serial engine"
                );
                Self {
                    backend: DirectLmBackend::Serial {
                        engine: Arc::new(Mutex::new(engine)),
                        metrics,
                    },
                    encoder,
                }
            }
        }
    }

    /// Wraps an initialized [`BlueprintLmEngine<B>`] with an explicit [`BlueprintBatchConfig`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if KV slot allocation or worker spawning fails.
    pub fn try_new_with_batch_config(
        engine: BlueprintLmEngine<B>,
        metrics: Arc<BlueprintLmMetrics>,
        config: BlueprintBatchConfig,
    ) -> Result<Self, String> {
        let model = Arc::clone(engine.model());
        let encoder = engine.prompt_encoder();
        drop(engine);
        let hook: MetricsHook = Arc::new(move |res, elapsed| {
            metrics.record_generation(res, elapsed);
        });
        let runner = Arc::new(BlueprintBatchRunner::spawn(
            model,
            encoder.clone(),
            config,
            hook,
        )?);
        Ok(Self {
            backend: DirectLmBackend::Batch(runner),
            encoder,
        })
    }

    /// Current continuous-batching telemetry snapshot.
    #[must_use]
    pub fn batch_stats(&self) -> BlueprintBatchStats {
        match &self.backend {
            DirectLmBackend::Batch(r) => r.stats(),
            DirectLmBackend::Serial { .. } => BlueprintBatchStats::default(),
        }
    }

    /// Number of currently occupied KV slots (`0` when idle).
    #[must_use]
    pub fn active_slots(&self) -> usize {
        self.batch_stats().active_slots
    }
}

impl<B: Backend + 'static> BlueprintLmExecutor for DirectBlueprintLmExecutor<B> {
    fn generate_chat(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>> {
        Box::pin(async move {
            let tokens = self
                .encoder
                .encode_chat(&input.messages, input.options.enable_thinking)?;
            match &self.backend {
                DirectLmBackend::Batch(runner) => {
                    runner
                        .submit_oneshot(
                            BlueprintBatchPrompt::Tokens(tokens),
                            input.options,
                            cancel,
                            None,
                        )
                        .await
                }
                DirectLmBackend::Serial { engine, metrics } => {
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        let started = Instant::now();
                        let mut guard = eng.lock().map_err(|_| {
                            ChatApiError::internal("Blueprint LM engine mutex poisoned")
                        })?;
                        let res =
                            guard.generate_tokens(&tokens, &input.options, &cancel, |_| {})?;
                        m.record_generation(&res, started.elapsed());
                        Ok(res)
                    })
                    .await
                    .map_err(|e| {
                        ChatApiError::internal(format!("Blueprint LM task panicked: {e}"))
                    })?
                }
            }
        })
    }

    fn generate_chat_stream(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>> {
        Box::pin(async move {
            let tokens = self
                .encoder
                .encode_chat(&input.messages, input.options.enable_thinking)?;
            match &self.backend {
                DirectLmBackend::Batch(runner) => runner.submit_stream(
                    BlueprintBatchPrompt::Tokens(tokens),
                    input.options,
                    cancel,
                    None,
                ),
                DirectLmBackend::Serial { engine, metrics } => {
                    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        let started = Instant::now();
                        let res = (|| {
                            let mut guard = eng.lock().map_err(|_| {
                                ChatApiError::internal("Blueprint LM engine mutex poisoned")
                            })?;
                            let r =
                                guard.generate_tokens(&tokens, &input.options, &cancel, |d| {
                                    let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
                                })?;
                            m.record_generation(&r, started.elapsed());
                            Ok(r)
                        })();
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
            let tokens = self.encoder.encode(&input.prompt)?;
            match &self.backend {
                DirectLmBackend::Batch(runner) => {
                    runner
                        .submit_oneshot(
                            BlueprintBatchPrompt::Tokens(tokens),
                            input.options,
                            cancel,
                            None,
                        )
                        .await
                }
                DirectLmBackend::Serial { engine, metrics } => {
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        let started = Instant::now();
                        let mut guard = eng.lock().map_err(|_| {
                            ChatApiError::internal("Blueprint LM engine mutex poisoned")
                        })?;
                        let res =
                            guard.generate_tokens(&tokens, &input.options, &cancel, |_| {})?;
                        m.record_generation(&res, started.elapsed());
                        Ok(res)
                    })
                    .await
                    .map_err(|e| {
                        ChatApiError::internal(format!("Blueprint LM task panicked: {e}"))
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
            let tokens = self.encoder.encode(&input.prompt)?;
            match &self.backend {
                DirectLmBackend::Batch(runner) => runner.submit_stream(
                    BlueprintBatchPrompt::Tokens(tokens),
                    input.options,
                    cancel,
                    None,
                ),
                DirectLmBackend::Serial { engine, metrics } => {
                    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
                    let eng = Arc::clone(engine);
                    let m = Arc::clone(metrics);
                    tokio::task::spawn_blocking(move || {
                        let started = Instant::now();
                        let res = (|| {
                            let mut guard = eng.lock().map_err(|_| {
                                ChatApiError::internal("Blueprint LM engine mutex poisoned")
                            })?;
                            let r =
                                guard.generate_tokens(&tokens, &input.options, &cancel, |d| {
                                    let _ = tx.blocking_send(BlueprintLmStreamEvent::Delta(d));
                                })?;
                            m.record_generation(&r, started.elapsed());
                            Ok(r)
                        })();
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
        messages: Vec<BlueprintLmMessage>,
        enable_thinking: bool,
        _keep_alive: Option<Duration>,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>> {
        Box::pin(async move {
            self.encoder
                .encode_chat(&messages, enable_thinking)
                .map(|ids| ids.len())
        })
    }
}

/// GPU-resident continuous-batching Blueprint LM model managed by [`ModelManager`].
pub struct LoadedContinuousBlueprintLmModel {
    runner: Option<Arc<BlueprintBatchRunner<tensa::DefaultBackend>>>,
    encoder: BlueprintPromptEncoder,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<BlueprintLmMetrics>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl fmt::Debug for LoadedContinuousBlueprintLmModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedContinuousBlueprintLmModel")
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.runner.is_some())
            .finish()
    }
}

impl Drop for LoadedContinuousBlueprintLmModel {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.runner.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl LoadedModel for LoadedContinuousBlueprintLmModel {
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

/// On-demand [`ModelLoader`] loading a declarative Blueprint LM checkpoint into a
/// continuous-batching [`BlueprintBatchRunner`] managed by [`ModelManager`].
#[derive(Debug)]
pub struct ContinuousBlueprintLmModelLoader {
    backend: Arc<tensa::DefaultBackend>,
    model_dir: PathBuf,
    max_context: usize,
    max_num_seqs: usize,
    default_quant: LoadTimeQuantBits,
    kv_mode: KvQuantMode,
    metrics: Arc<BlueprintLmMetrics>,
}

impl ContinuousBlueprintLmModelLoader {
    /// Creates an on-demand continuous-batching loader for `model_dir`.
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        model_dir: PathBuf,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
        metrics: Arc<BlueprintLmMetrics>,
    ) -> Self {
        Self {
            backend,
            model_dir,
            max_context,
            max_num_seqs: DEFAULT_BLUEPRINT_MAX_BATCH_SEQS,
            default_quant,
            kv_mode,
            metrics,
        }
    }
}

impl ModelLoader for ContinuousBlueprintLmModelLoader {
    fn load(&self, desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        let model_id = desc.id.clone();
        let model_dir = desc
            .source_path
            .clone()
            .unwrap_or_else(|| self.model_dir.clone());
        let engine = self
            .backend
            .with_autoreleasepool(|| {
                BlueprintLmEngine::load_gpu_with_kv_mode(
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
        let model = Arc::clone(engine.model());
        let encoder = engine.prompt_encoder();
        let max_ctx = engine.max_context();
        let kv_mode = engine.kv_mode();
        drop(engine);

        let batch_cfg = BlueprintBatchConfig::default()
            .with_max_num_seqs(self.max_num_seqs)
            .with_max_seq_len(max_ctx)
            .with_kv_mode(kv_mode);
        let m = Arc::clone(&self.metrics);
        let hook: MetricsHook = Arc::new(move |res, elapsed| {
            m.record_generation(res, elapsed);
        });
        let runner = Arc::new(
            BlueprintBatchRunner::spawn(Arc::clone(&model), encoder.clone(), batch_cfg, hook)
                .map_err(|reason| RuntimeError::LoadFailed {
                    id: model_id.clone(),
                    reason,
                })?,
        );
        let weight_bytes = u64::try_from(model.memory_bytes()).unwrap_or(u64::MAX);
        let memory_bytes = weight_bytes.saturating_add(runner.resident_kv_bytes());
        self.metrics.set_active_gpu_bytes(memory_bytes);

        let bp = model.blueprint();
        let mut runtime_metadata = BTreeMap::new();
        runtime_metadata.insert(
            "engine".to_owned(),
            "tensa-model-kit-blueprint-batch".to_owned(),
        );
        runtime_metadata.insert("model_type".to_owned(), bp.model_type.clone());
        runtime_metadata.insert("family".to_owned(), format!("{:?}", bp.family));
        runtime_metadata.insert("layers".to_owned(), bp.num_layers().to_string());
        runtime_metadata.insert("max_ctx".to_owned(), max_ctx.to_string());
        runtime_metadata.insert("max_batch_seqs".to_owned(), self.max_num_seqs.to_string());
        runtime_metadata.insert("kvCacheMode".to_owned(), kv_mode.as_str().to_owned());
        runtime_metadata.insert(
            "kvCompressionRatio".to_owned(),
            format!("{:.2}x", runner.kv_compression_ratio()),
        );
        Ok(Box::new(LoadedContinuousBlueprintLmModel {
            runner: Some(runner),
            encoder,
            backend: Arc::clone(&self.backend),
            metrics: Arc::clone(&self.metrics),
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
        }))
    }
}

/// On-demand continuous-batching [`BlueprintLmExecutor`] backed by [`ModelManager`].
#[derive(Debug)]
pub struct OnDemandContinuousBlueprintLmExecutor {
    models: ModelManager,
    model_id: String,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
}

impl OnDemandContinuousBlueprintLmExecutor {
    /// Creates an on-demand continuous-batching executor targeting `model_id`.
    #[must_use]
    pub fn new(models: ModelManager, model_id: String) -> Self {
        Self {
            models,
            model_id,
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
        }
    }

    async fn acquire(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<BlueprintBatchRunner<tensa::DefaultBackend>>,
            BlueprintPromptEncoder,
        ),
        ChatApiError,
    > {
        let (lease, (runner, enc)) = acquire_loaded_with::<LoadedContinuousBlueprintLmModel, _>(
            &self.models,
            &self.model_id,
            keep_alive,
            || "unexpected loaded Blueprint LM model type".to_owned(),
            |loaded| {
                let r =
                    loaded.runner.as_ref().map(Arc::clone).ok_or_else(|| {
                        ChatApiError::internal("Blueprint LM model already unloaded")
                    })?;
                Ok((r, loaded.encoder.clone()))
            },
        )
        .await?;
        Ok((lease, runner, enc))
    }
}

impl BlueprintLmExecutor for OnDemandContinuousBlueprintLmExecutor {
    fn generate_chat(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<BlueprintLmGenerationResult, ChatApiError>> {
        Box::pin(async move {
            let q = QueueGuard::try_acquire(
                &self.queued,
                MAX_QUEUED_REQUESTS,
                "Blueprint LM request queue full; retry shortly",
            )?;
            let (lease, runner, enc) = self.acquire(input.keep_alive).await?;
            let tokens = enc.encode_chat(&input.messages, input.options.enable_thinking)?;
            runner
                .submit_oneshot(
                    BlueprintBatchPrompt::Tokens(tokens),
                    input.options,
                    cancel,
                    Some(Box::new((q, lease))),
                )
                .await
        })
    }

    fn generate_chat_stream(
        &self,
        input: BlueprintLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<BlueprintLmStreamEvent>, ChatApiError>> {
        Box::pin(async move {
            let q = QueueGuard::try_acquire(
                &self.queued,
                MAX_QUEUED_REQUESTS,
                "Blueprint LM request queue full; retry shortly",
            )?;
            let (lease, runner, enc) = self.acquire(input.keep_alive).await?;
            let tokens = enc.encode_chat(&input.messages, input.options.enable_thinking)?;
            runner.submit_stream(
                BlueprintBatchPrompt::Tokens(tokens),
                input.options,
                cancel,
                Some(Box::new((q, lease))),
            )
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
                "Blueprint LM request queue full; retry shortly",
            )?;
            let (lease, runner, enc) = self.acquire(input.keep_alive).await?;
            let tokens = enc.encode(&input.prompt)?;
            runner
                .submit_oneshot(
                    BlueprintBatchPrompt::Tokens(tokens),
                    input.options,
                    cancel,
                    Some(Box::new((q, lease))),
                )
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
                "Blueprint LM request queue full; retry shortly",
            )?;
            let (lease, runner, enc) = self.acquire(input.keep_alive).await?;
            let tokens = enc.encode(&input.prompt)?;
            runner.submit_stream(
                BlueprintBatchPrompt::Tokens(tokens),
                input.options,
                cancel,
                Some(Box::new((q, lease))),
            )
        })
    }

    fn count_chat_tokens(
        &self,
        messages: Vec<BlueprintLmMessage>,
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
            let (_lease, _runner, enc) = self.acquire(keep_alive).await?;
            enc.encode_chat(&messages, enable_thinking)
                .map(|ids| ids.len())
        })
    }
}
