//! On-demand + direct executors, `LoadedTokenLmModel`, `TokenLmAppState`, and
//! [`ChatProtocolService`] implementation shared by `mla_lm` and `blueprint_lm`.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    marker::PhantomData,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize},
    },
    time::{Duration, Instant},
};

use axum::http::HeaderMap;
use tensa_core::Backend;
use tensa_model_kit::SamplerConfig;
use tensa_runtime::{ModelCapability, ModelManager};
use tensa_server::ShutdownSignal;
use tokio::sync::{Semaphore, mpsc};

use super::{
    TokenLmChatInput, TokenLmCompletionInput, TokenLmDelta, TokenLmGenerationOptions,
    TokenLmGenerationResult, TokenLmMessage, TokenLmPromptEncoder, TokenLmRole, TokenLmStepper,
    TokenLmStreamEvent, run_token_lm_decode,
};
use crate::chat_runtime::{
    ChatApiError, ChatBoxFuture, ChatCompletionOutput, ChatEngineBackend, ChatFinishReason,
    ChatMetricsCounters, ChatStreamDelta, ChatStreamEvent, ChatUsage, QueueGuard,
    anthropic::resolve_anthropic_thinking_value,
    dispatch::{
        ChatProtocolService, NormalizedChatRequest, NormalizedCompletionRequest, ProtocolPolicy,
    },
    messages::{MessageParsePolicy, NormalizedMessage, NormalizedRole},
    openai::{DEFAULT_MAX_TOKENS_CAP, resolve_enable_thinking},
    service::{FamilyMetrics, MetricsFamily, acquire_loaded_with},
};

const STREAM_CHANNEL_CAP: usize = 64;
const MAX_QUEUED_REQUESTS: usize = 32;
const MAX_CONCURRENT_TOKEN_COUNTS: usize = 16;

/// Object-safe async execution interface shared by `mla_lm` and `blueprint_lm`.
pub trait TokenLmExecutor: fmt::Debug + Send + Sync + 'static {
    /// Non-streaming chat completion.
    fn generate_chat(
        &self,
        input: TokenLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<TokenLmGenerationResult, ChatApiError>>;
    /// Streaming chat completion.
    fn generate_chat_stream(
        &self,
        input: TokenLmChatInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<TokenLmStreamEvent>, ChatApiError>>;
    /// Non-streaming raw text completion.
    fn generate_completion(
        &self,
        input: TokenLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<TokenLmGenerationResult, ChatApiError>>;
    /// Streaming raw text completion.
    fn generate_completion_stream(
        &self,
        input: TokenLmCompletionInput,
        cancel: Arc<AtomicBool>,
    ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<TokenLmStreamEvent>, ChatApiError>>;
    /// Counts prompt tokens for a chat conversation.
    fn count_chat_tokens(
        &self,
        messages: Vec<TokenLmMessage>,
        enable_thinking: bool,
        keep_alive: Option<Duration>,
    ) -> ChatBoxFuture<'_, Result<usize, ChatApiError>>;
}

/// Family descriptor binding a token-LM engine family (`mla_lm` or `blueprint_lm`) to its
/// metrics prefix, routing slug, display label, and alias matcher.
pub trait TokenLmFamily: MetricsFamily {
    /// Host routing family slug (`"mla-lm"` or `"blueprint-lm"`).
    const FAMILY_SLUG: &'static str;
    /// Human-readable display label (`"MLA-LM"` or `"Blueprint LM"`).
    const LABEL: &'static str;
    /// GPU engine type loaded on [`tensa::DefaultBackend`].
    type GpuEngine: TokenLmStepper;
    /// Returns `true` when `requested` matches `model_id` or a family alias.
    fn matches_model(model_id: &str, requested: &str) -> bool;
}

/// Records telemetry from a completed [`TokenLmGenerationResult`] onto `metrics`.
pub fn record_token_lm_generation<F: MetricsFamily>(
    metrics: &FamilyMetrics<F>,
    res: &TokenLmGenerationResult,
    elapsed: Duration,
) {
    metrics.record_generation(
        res.prompt_tokens,
        res.cached_prompt_tokens,
        res.completion_tokens,
        (res.ttft_ms as f64) / 1000.0,
        elapsed.as_secs_f64(),
        res.finish_reason == ChatFinishReason::Cancelled,
    );
}

/// GPU-resident token-LM chat model managed by [`ModelManager`].
pub struct LoadedTokenLmModel<F: TokenLmFamily> {
    engine: Option<Arc<Mutex<F::GpuEngine>>>,
    prompt_encoder: TokenLmPromptEncoder,
    backend: Arc<tensa::DefaultBackend>,
    metrics: Arc<FamilyMetrics<F>>,
    model_id: String,
    memory_bytes: u64,
    capabilities: Vec<ModelCapability>,
    runtime_metadata: BTreeMap<String, String>,
}

impl<F: TokenLmFamily> fmt::Debug for LoadedTokenLmModel<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedTokenLmModel")
            .field("family", &F::FAMILY_SLUG)
            .field("model_id", &self.model_id)
            .field("memory_bytes", &self.memory_bytes)
            .field("loaded", &self.engine.is_some())
            .finish()
    }
}

impl<F: TokenLmFamily> LoadedTokenLmModel<F> {
    /// Wraps a freshly loaded GPU engine for registration in [`ModelManager`].
    #[must_use]
    pub fn new(
        engine: F::GpuEngine,
        backend: Arc<tensa::DefaultBackend>,
        metrics: Arc<FamilyMetrics<F>>,
        model_id: String,
        memory_bytes: u64,
        runtime_metadata: BTreeMap<String, String>,
    ) -> Self {
        let prompt_encoder = engine.encoder().clone();
        metrics.set_active_gpu_bytes(memory_bytes);
        Self {
            engine: Some(Arc::new(Mutex::new(engine))),
            prompt_encoder,
            backend,
            metrics,
            model_id,
            memory_bytes,
            capabilities: vec![ModelCapability::Chat],
            runtime_metadata,
        }
    }
}

impl<F: TokenLmFamily> Drop for LoadedTokenLmModel<F> {
    fn drop(&mut self) {
        self.backend.with_autoreleasepool(|| {
            let _ = self.engine.take();
        });
        self.metrics.set_active_gpu_bytes(0);
    }
}

impl<F: TokenLmFamily> tensa_runtime::LoadedModel for LoadedTokenLmModel<F> {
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

fn run_engine_blocking<S: TokenLmStepper, F: TokenLmFamily>(
    engine: &Arc<Mutex<S>>,
    prompt_tokens: &[u32],
    opts: &TokenLmGenerationOptions,
    cancel: &AtomicBool,
    metrics: &FamilyMetrics<F>,
    on_delta: impl FnMut(TokenLmDelta),
) -> Result<TokenLmGenerationResult, ChatApiError> {
    let started = Instant::now();
    let mut guard = engine
        .lock()
        .map_err(|_| ChatApiError::internal(format!("{} engine mutex poisoned", F::LABEL)))?;
    let res = run_token_lm_decode(&mut *guard, prompt_tokens, opts, cancel, on_delta)?;
    record_token_lm_generation(metrics, &res, started.elapsed());
    Ok(res)
}

async fn spawn_blocking_run<S: TokenLmStepper, F: TokenLmFamily>(
    engine: Arc<Mutex<S>>,
    prompt_tokens: Vec<u32>,
    opts: TokenLmGenerationOptions,
    cancel: Arc<AtomicBool>,
    metrics: Arc<FamilyMetrics<F>>,
    hold: impl Send + 'static,
) -> Result<TokenLmGenerationResult, ChatApiError> {
    tokio::task::spawn_blocking(move || {
        let _hold = hold;
        run_engine_blocking(&engine, &prompt_tokens, &opts, &cancel, &metrics, |_| {})
    })
    .await
    .map_err(|e| ChatApiError::internal(format!("{} worker panicked: {e}", F::LABEL)))?
}

fn spawn_stream_worker<S: TokenLmStepper, F: TokenLmFamily>(
    engine: Arc<Mutex<S>>,
    prompt_tokens: Vec<u32>,
    opts: TokenLmGenerationOptions,
    cancel: Arc<AtomicBool>,
    metrics: Arc<FamilyMetrics<F>>,
    hold: impl Send + 'static,
) -> mpsc::Receiver<TokenLmStreamEvent> {
    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
    tokio::task::spawn_blocking(move || {
        let _hold = hold;
        let res = run_engine_blocking(&engine, &prompt_tokens, &opts, &cancel, &metrics, |d| {
            let _ = tx.blocking_send(TokenLmStreamEvent::Delta(d));
        });
        let _ = tx.blocking_send(match res {
            Ok(done) => TokenLmStreamEvent::Done(done),
            Err(err) => TokenLmStreamEvent::Error(err),
        });
    });
    rx
}

macro_rules! impl_token_lm_executor_methods {
    (|$self:ident, $keep:ident, $enc:ident| $prep:expr) => {
        fn generate_chat(
            &self,
            input: TokenLmChatInput,
            cancel: Arc<AtomicBool>,
        ) -> ChatBoxFuture<'_, Result<TokenLmGenerationResult, ChatApiError>> {
            Box::pin(async move {
                let ($self, $keep) = (self, input.keep_alive);
                let $enc = |e: &TokenLmPromptEncoder| {
                    e.encode_chat(&input.messages, input.options.enable_thinking)
                };
                let (engine, toks, hold) = $prep.await?;
                spawn_blocking_run(
                    engine,
                    toks,
                    input.options,
                    cancel,
                    Arc::clone(&self.metrics),
                    hold,
                )
                .await
            })
        }
        fn generate_chat_stream(
            &self,
            input: TokenLmChatInput,
            cancel: Arc<AtomicBool>,
        ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<TokenLmStreamEvent>, ChatApiError>> {
            Box::pin(async move {
                let ($self, $keep) = (self, input.keep_alive);
                let $enc = |e: &TokenLmPromptEncoder| {
                    e.encode_chat(&input.messages, input.options.enable_thinking)
                };
                let (engine, toks, hold) = $prep.await?;
                Ok(spawn_stream_worker(
                    engine,
                    toks,
                    input.options,
                    cancel,
                    Arc::clone(&self.metrics),
                    hold,
                ))
            })
        }
        fn generate_completion(
            &self,
            input: TokenLmCompletionInput,
            cancel: Arc<AtomicBool>,
        ) -> ChatBoxFuture<'_, Result<TokenLmGenerationResult, ChatApiError>> {
            Box::pin(async move {
                let ($self, $keep) = (self, input.keep_alive);
                let $enc = |e: &TokenLmPromptEncoder| e.encode(&input.prompt);
                let (engine, toks, hold) = $prep.await?;
                spawn_blocking_run(
                    engine,
                    toks,
                    input.options,
                    cancel,
                    Arc::clone(&self.metrics),
                    hold,
                )
                .await
            })
        }
        fn generate_completion_stream(
            &self,
            input: TokenLmCompletionInput,
            cancel: Arc<AtomicBool>,
        ) -> ChatBoxFuture<'_, Result<mpsc::Receiver<TokenLmStreamEvent>, ChatApiError>> {
            Box::pin(async move {
                let ($self, $keep) = (self, input.keep_alive);
                let $enc = |e: &TokenLmPromptEncoder| e.encode(&input.prompt);
                let (engine, toks, hold) = $prep.await?;
                Ok(spawn_stream_worker(
                    engine,
                    toks,
                    input.options,
                    cancel,
                    Arc::clone(&self.metrics),
                    hold,
                ))
            })
        }
    };
}

#[derive(Debug)]
struct OnDemandTokenLmExecutor<F: TokenLmFamily> {
    models: ModelManager,
    model_id: String,
    metrics: Arc<FamilyMetrics<F>>,
    count_sem: Arc<Semaphore>,
    queued: Arc<AtomicUsize>,
}

impl<F: TokenLmFamily> OnDemandTokenLmExecutor<F> {
    async fn acquire(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<
        (
            tensa_runtime::ModelLease,
            Arc<Mutex<F::GpuEngine>>,
            TokenLmPromptEncoder,
        ),
        ChatApiError,
    > {
        let (lease, (engine, enc)) = acquire_loaded_with::<LoadedTokenLmModel<F>, _>(
            &self.models,
            &self.model_id,
            keep_alive,
            || "unexpected loaded model type".to_owned(),
            |loaded| {
                let engine = loaded.engine.as_ref().map(Arc::clone).ok_or_else(|| {
                    ChatApiError::internal(format!("{} model already unloaded", F::LABEL))
                })?;
                Ok((engine, loaded.prompt_encoder.clone()))
            },
        )
        .await?;
        Ok((lease, engine, enc))
    }

    async fn prepare(
        &self,
        keep_alive: Option<Duration>,
        encode: impl FnOnce(&TokenLmPromptEncoder) -> Result<Vec<u32>, ChatApiError>,
    ) -> Result<
        (
            Arc<Mutex<F::GpuEngine>>,
            Vec<u32>,
            (QueueGuard, tensa_runtime::ModelLease),
        ),
        ChatApiError,
    > {
        let q = QueueGuard::try_acquire(
            &self.queued,
            MAX_QUEUED_REQUESTS,
            format!("{} request queue full; retry shortly", F::LABEL),
        )?;
        let (lease, engine, enc) = self.acquire(keep_alive).await?;
        Ok((engine, encode(&enc)?, (q, lease)))
    }
}

impl<F: TokenLmFamily> TokenLmExecutor for OnDemandTokenLmExecutor<F> {
    impl_token_lm_executor_methods!(|s, keep, enc| s.prepare(keep, enc));

    fn count_chat_tokens(
        &self,
        messages: Vec<TokenLmMessage>,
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
            let (_lease, _engine, enc) = self.acquire(keep_alive).await?;
            tokio::task::spawn_blocking(move || {
                enc.encode_chat(&messages, enable_thinking)
                    .map(|ids| ids.len())
            })
            .await
            .map_err(|e| ChatApiError::internal(format!("token count task panicked: {e}")))?
        })
    }
}

/// Direct backend-generic [`TokenLmExecutor`] wrapping a resident [`TokenLmStepper`] engine.
pub struct DirectTokenLmExecutor<S: TokenLmStepper, F: TokenLmFamily> {
    engine: Arc<Mutex<S>>,
    encoder: TokenLmPromptEncoder,
    metrics: Arc<FamilyMetrics<F>>,
}

impl<S: TokenLmStepper, F: TokenLmFamily> fmt::Debug for DirectTokenLmExecutor<S, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectTokenLmExecutor")
            .field("family", &F::FAMILY_SLUG)
            .field("encoder", &self.encoder)
            .finish_non_exhaustive()
    }
}

impl<S: TokenLmStepper, F: TokenLmFamily> DirectTokenLmExecutor<S, F> {
    /// Wraps an initialized engine for direct HTTP/SSE execution.
    #[must_use]
    pub fn new(engine: S, metrics: Arc<FamilyMetrics<F>>) -> Self {
        let encoder = engine.encoder().clone();
        Self {
            engine: Arc::new(Mutex::new(engine)),
            encoder,
            metrics,
        }
    }

    async fn prepare(
        &self,
        encode: impl FnOnce(&TokenLmPromptEncoder) -> Result<Vec<u32>, ChatApiError>,
    ) -> Result<(Arc<Mutex<S>>, Vec<u32>, ()), ChatApiError> {
        Ok((Arc::clone(&self.engine), encode(&self.encoder)?, ()))
    }
}

impl<S: TokenLmStepper, F: TokenLmFamily> TokenLmExecutor for DirectTokenLmExecutor<S, F> {
    impl_token_lm_executor_methods!(|s, _keep, enc| s.prepare(enc));

    fn count_chat_tokens(
        &self,
        messages: Vec<TokenLmMessage>,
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

/// Shared application state attached to `tensa-server` for a [`TokenLmFamily`].
#[derive(Debug)]
pub struct TokenLmAppState<F: TokenLmFamily> {
    /// Registered canonical model identifier.
    pub model_id: String,
    /// Execution backend (on-demand `ModelManager` or direct engine).
    pub executor: Arc<dyn TokenLmExecutor>,
    /// Lock-free Prometheus telemetry registry.
    pub metrics: Arc<FamilyMetrics<F>>,
    /// Maximum accepted HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Host shutdown broadcast signal.
    pub shutdown: ShutdownSignal,
    _marker: PhantomData<fn() -> F>,
}

impl<F: TokenLmFamily> Clone for TokenLmAppState<F> {
    fn clone(&self) -> Self {
        Self {
            model_id: self.model_id.clone(),
            executor: Arc::clone(&self.executor),
            metrics: Arc::clone(&self.metrics),
            max_body_bytes: self.max_body_bytes,
            shutdown: self.shutdown.clone(),
            _marker: PhantomData,
        }
    }
}

impl<F: TokenLmFamily> TokenLmAppState<F> {
    /// Constructs an on-demand application state backed by [`ModelManager`].
    #[must_use]
    pub fn on_demand(
        models: ModelManager,
        model_id: String,
        metrics: Arc<FamilyMetrics<F>>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        let executor = Arc::new(OnDemandTokenLmExecutor {
            models,
            model_id: model_id.clone(),
            metrics: Arc::clone(&metrics),
            count_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_TOKEN_COUNTS)),
            queued: Arc::new(AtomicUsize::new(0)),
        });
        Self::with_executor(model_id, executor, metrics, max_body_bytes, shutdown)
    }

    /// Constructs an application state backed by a custom [`TokenLmExecutor`].
    #[must_use]
    pub fn with_executor(
        model_id: String,
        executor: Arc<dyn TokenLmExecutor>,
        metrics: Arc<FamilyMetrics<F>>,
        max_body_bytes: usize,
        shutdown: ShutdownSignal,
    ) -> Self {
        Self {
            model_id,
            executor,
            metrics,
            max_body_bytes,
            shutdown,
            _marker: PhantomData,
        }
    }

    /// Returns `true` when `requested` targets this checkpoint or one of its family aliases.
    #[must_use]
    pub fn matches_model(&self, requested: &str) -> bool {
        F::matches_model(&self.model_id, requested)
    }
}

impl<F: TokenLmFamily> ChatEngineBackend for TokenLmAppState<F> {
    fn family(&self) -> &'static str {
        F::FAMILY_SLUG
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

fn map_token_lm_output(res: &TokenLmGenerationResult) -> ChatCompletionOutput {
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

fn to_token_messages(msgs: Vec<NormalizedMessage>) -> Vec<TokenLmMessage> {
    msgs.into_iter()
        .map(|m| {
            let role = match m.role {
                NormalizedRole::System => TokenLmRole::System,
                NormalizedRole::User => TokenLmRole::User,
                NormalizedRole::Assistant => TokenLmRole::Assistant,
                NormalizedRole::Tool => TokenLmRole::Tool,
            };
            TokenLmMessage::text(role, m.text())
        })
        .collect()
}

impl<F: TokenLmFamily> ChatProtocolService for TokenLmAppState<F> {
    type ChatReq = TokenLmChatInput;
    type CompletionReq = TokenLmCompletionInput;
    type StreamItem = TokenLmStreamEvent;

    const POLICY: ProtocolPolicy = {
        let mut p = ProtocolPolicy::lenient_base(F::FAMILY_SLUG, F::PROMETHEUS_PREFIX, F::LABEL);
        p.msg_policy = MessageParsePolicy {
            fold_anthropic_thinking_into_text: true,
            ..MessageParsePolicy::LENIENT_TEXT
        };
        p.reject_chat_n_gt_1 = true;
        p.chat_sse_separate_usage_when_requested = true;
        p
    };

    fn map_stream_event(item: Self::StreamItem) -> Option<ChatStreamEvent> {
        match item {
            TokenLmStreamEvent::Delta(TokenLmDelta::Text(t)) => {
                Some(ChatStreamEvent::Delta(ChatStreamDelta::Text(t)))
            }
            TokenLmStreamEvent::Done(done) => {
                Some(ChatStreamEvent::Done(map_token_lm_output(&done)))
            }
            TokenLmStreamEvent::Error(err) => Some(ChatStreamEvent::Error(err)),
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
        Ok(TokenLmChatInput {
            messages: to_token_messages(req.messages),
            options: TokenLmGenerationOptions {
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
        Ok(TokenLmCompletionInput {
            prompt: req.prompt,
            options: TokenLmGenerationOptions {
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
                    to_token_messages(req.messages),
                    enable_thinking,
                    req.keep_alive,
                )
                .await
        })
    }

    crate::impl_chat_protocol_executor_forward!(map_token_lm_output);
}
