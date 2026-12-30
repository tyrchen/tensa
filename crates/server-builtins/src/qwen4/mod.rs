//! Qwen4 LLM inference routes (OpenAI `/v1/chat/completions`, `/v1/completions`,
//! `/v1/responses`; Anthropic `/v1/messages`; private `/v1/state/*`, `/v1/sandbox/run`,
//! `/v1/conversations*`, `/v1/studio/settings`, `/metrics`) integrated with
//! [`tensa_runtime::ModelManager`] for automatic on-demand loading and idle unloading
//! (`clade:RFC-109`).

pub mod actor;
pub mod metrics;
pub mod middleware;
pub mod prefix_disk;
pub(crate) mod routes;
pub mod store;
pub mod telemetry;

use std::{
    fmt,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    Router,
    extract::DefaultBodyLimit,
    http::{HeaderMap, HeaderName, HeaderValue, Method, header},
    middleware as axum_mw,
    routing::{delete, get, patch, post, put},
};
use tensa_qwen4::{
    core::ServerConfig,
    tokenizer::{GuidanceFactory, Qwen4Tokenizer},
};
use tensa_runtime::{AcquireOptions, ModelLease, ModelManager, RuntimeError};
use tokio::sync::Semaphore;
use tower_http::{
    cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer},
    services::{ServeDir, ServeFile},
    trace::TraceLayer,
};

use self::{
    actor::{ActorHandle, LoadedQwen4Engine},
    metrics::ServerMetrics,
    middleware::{ApiError, ApiRateLimiter},
    store::ConversationStore,
};

/// Optional HTTP header allowing callers to override the model's idle TTL (in seconds) for a
/// request (`0` unloads immediately once the response/stream finishes).
pub const KEEP_ALIVE_HEADER: &str = "x-tensa-keep-alive";

/// Parses an optional `X-Tensa-Keep-Alive` header value (in seconds).
#[must_use]
pub fn parse_keep_alive_header(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(KEEP_ALIVE_HEADER)?.to_str().ok()?.trim();
    if raw == "-1" {
        return Some(Duration::MAX);
    }
    raw.parse::<u64>().ok().map(Duration::from_secs)
}

/// How [`AppState`] obtains a running Qwen4 GPU inference actor.
#[derive(Debug, Clone)]
pub enum ChatBackend {
    /// Fixed pre-spawned actor handle (used by unit/integration tests or fixed deployments).
    Fixed(ActorHandle),
    /// On-demand lifecycle managed by [`ModelManager`]: automatically loads weights on first
    /// request, holds an RAII [`ModelLease`] across streaming SSE responses, and unloads cleanly
    /// on idle TTL, LRU memory pressure, or `tensa unload`.
    OnDemand {
        /// Shared tensa model lifecycle manager.
        manager: ModelManager,
        /// Registered model ID in `manager` (e.g. `"qwen4-35b-a3b"`).
        model_id: String,
    },
}

/// Lock-free-once-initialized lazy holder for [`Qwen4Tokenizer`] so on-demand `Qwen4`
/// registration incurs zero startup parsing cost and zero idle tokenizer RAM until the first
/// Qwen4 request or model load arrives.
#[derive(Clone)]
pub struct LazyQwen4Tokenizer {
    inner: Arc<LazyQwen4TokenizerInner>,
}

enum LazyQwen4TokenizerInner {
    Ready(Qwen4Tokenizer),
    Deferred {
        tokenizer_path: PathBuf,
        chat_template_path: Option<PathBuf>,
        ready: OnceLock<Qwen4Tokenizer>,
        init_lock: Mutex<()>,
    },
}

impl fmt::Debug for LazyQwen4Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner.as_ref() {
            LazyQwen4TokenizerInner::Ready(tok) => f
                .debug_struct("LazyQwen4Tokenizer")
                .field("loaded", &true)
                .field("vocab_size", &tok.vocab_size())
                .finish(),
            LazyQwen4TokenizerInner::Deferred {
                tokenizer_path,
                ready,
                ..
            } => f
                .debug_struct("LazyQwen4Tokenizer")
                .field("loaded", &ready.get().is_some())
                .field("tokenizer_path", tokenizer_path)
                .finish_non_exhaustive(),
        }
    }
}

impl LazyQwen4Tokenizer {
    /// Wraps an already-loaded [`Qwen4Tokenizer`].
    #[must_use]
    pub fn ready(tokenizer: Qwen4Tokenizer) -> Self {
        Self {
            inner: Arc::new(LazyQwen4TokenizerInner::Ready(tokenizer)),
        }
    }

    /// Defers loading `tokenizer.json` and optional `chat_template.jinja` until first use.
    #[must_use]
    pub fn from_files(tokenizer_path: PathBuf, chat_template_path: Option<PathBuf>) -> Self {
        Self {
            inner: Arc::new(LazyQwen4TokenizerInner::Deferred {
                tokenizer_path,
                chat_template_path,
                ready: OnceLock::new(),
                init_lock: Mutex::new(()),
            }),
        }
    }

    /// Returns `true` when the underlying [`Qwen4Tokenizer`] has already been initialized.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        match self.inner.as_ref() {
            LazyQwen4TokenizerInner::Ready(_) => true,
            LazyQwen4TokenizerInner::Deferred { ready, .. } => ready.get().is_some(),
        }
    }

    /// Lock-free fast-path borrow returning the tokenizer only if already initialized.
    #[must_use]
    pub fn try_get(&self) -> Option<Qwen4Tokenizer> {
        match self.inner.as_ref() {
            LazyQwen4TokenizerInner::Ready(tok) => Some(tok.clone()),
            LazyQwen4TokenizerInner::Deferred { ready, .. } => ready.get().cloned(),
        }
    }

    /// Returns the initialized [`Qwen4Tokenizer`], loading it synchronously at most once across
    /// concurrent callers. Transient load errors are not cached so subsequent calls can recover.
    ///
    /// # Errors
    ///
    /// Returns a formatted error message if `tokenizer.json` or `chat_template.jinja` fails to
    /// load.
    pub fn get_or_init(&self) -> Result<Qwen4Tokenizer, String> {
        match self.inner.as_ref() {
            LazyQwen4TokenizerInner::Ready(tok) => Ok(tok.clone()),
            LazyQwen4TokenizerInner::Deferred {
                tokenizer_path,
                chat_template_path,
                ready,
                init_lock,
            } => {
                if let Some(tok) = ready.get() {
                    return Ok(tok.clone());
                }
                let _guard = init_lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(tok) = ready.get() {
                    return Ok(tok.clone());
                }
                let tok = Qwen4Tokenizer::from_files(tokenizer_path, chat_template_path.as_deref())
                    .map_err(|err| {
                        format!(
                            "failed to load tokenizer {}: {err}",
                            tokenizer_path.display()
                        )
                    })?;
                let _ = ready.set(tok.clone());
                Ok(tok)
            }
        }
    }

    /// Async wrapper that returns immediately on the lock-free fast path or offloads cold
    /// initialization to [`tokio::task::spawn_blocking`] so Tokio workers never stall.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if tokenizer loading fails.
    pub async fn get_or_init_async(&self) -> Result<Qwen4Tokenizer, ApiError> {
        if let Some(tok) = self.try_get() {
            return Ok(tok);
        }
        let this = self.clone();
        tokio::task::spawn_blocking(move || this.get_or_init())
            .await
            .map_err(|err| {
                ApiError::internal(format!("tokenizer initialization task failed: {err}"))
            })?
            .map_err(ApiError::internal)
    }
}

impl From<Qwen4Tokenizer> for LazyQwen4Tokenizer {
    fn from(tokenizer: Qwen4Tokenizer) -> Self {
        Self::ready(tokenizer)
    }
}

/// Lock-free-once-initialized lazy holder for [`GuidanceFactory`] so building the 248k-token
/// `llguidance` `TokTrie` is skipped at `tensa serve` startup and on all unconstrained requests,
/// running only on the first request that actually requires structured output constraints.
#[derive(Clone)]
pub struct LazyGuidanceFactory {
    inner: Arc<LazyGuidanceFactoryInner>,
}

enum LazyGuidanceFactoryInner {
    Disabled,
    Ready(GuidanceFactory),
    Deferred {
        tokenizer_path: PathBuf,
        ready: OnceLock<Option<GuidanceFactory>>,
    },
}

impl fmt::Debug for LazyGuidanceFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner.as_ref() {
            LazyGuidanceFactoryInner::Disabled => f
                .debug_struct("LazyGuidanceFactory")
                .field("enabled", &false)
                .finish(),
            LazyGuidanceFactoryInner::Ready(_) => f
                .debug_struct("LazyGuidanceFactory")
                .field("loaded", &true)
                .finish(),
            LazyGuidanceFactoryInner::Deferred {
                tokenizer_path,
                ready,
            } => f
                .debug_struct("LazyGuidanceFactory")
                .field("loaded", &ready.get().is_some())
                .field("tokenizer_path", tokenizer_path)
                .finish(),
        }
    }
}

impl LazyGuidanceFactory {
    /// Creates a permanently disabled guidance slot (used by tests without structured output).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            inner: Arc::new(LazyGuidanceFactoryInner::Disabled),
        }
    }

    /// Wraps an already-built [`GuidanceFactory`].
    #[must_use]
    pub fn ready(factory: GuidanceFactory) -> Self {
        Self {
            inner: Arc::new(LazyGuidanceFactoryInner::Ready(factory)),
        }
    }

    /// Defers reading `tokenizer_path` and building `TokTrie` until the first structured-output
    /// request arrives.
    #[must_use]
    pub fn from_tokenizer_path(tokenizer_path: PathBuf) -> Self {
        Self {
            inner: Arc::new(LazyGuidanceFactoryInner::Deferred {
                tokenizer_path,
                ready: OnceLock::new(),
            }),
        }
    }

    /// Returns `true` when guidance initialization has already been attempted/completed.
    #[must_use]
    pub fn is_loaded(&self) -> bool {
        match self.inner.as_ref() {
            LazyGuidanceFactoryInner::Disabled => false,
            LazyGuidanceFactoryInner::Ready(_) => true,
            LazyGuidanceFactoryInner::Deferred { ready, .. } => ready.get().is_some(),
        }
    }

    /// Returns the initialized [`GuidanceFactory`], constructing it at most once across
    /// concurrent callers. Call only from a blocking thread (`spawn_blocking`).
    #[must_use]
    pub fn get_or_init(&self) -> Option<GuidanceFactory> {
        match self.inner.as_ref() {
            LazyGuidanceFactoryInner::Disabled => None,
            LazyGuidanceFactoryInner::Ready(factory) => Some(factory.clone()),
            LazyGuidanceFactoryInner::Deferred {
                tokenizer_path,
                ready,
            } => ready
                .get_or_init(|| {
                    GuidanceFactory::from_tokenizer_file(tokenizer_path, None)
                        .inspect_err(|err| {
                            tracing::warn!(
                                path = %tokenizer_path.display(),
                                error = %err,
                                "structured output guidance factory unavailable"
                            );
                        })
                        .ok()
                })
                .clone(),
        }
    }
}

impl From<Option<GuidanceFactory>> for LazyGuidanceFactory {
    fn from(opt: Option<GuidanceFactory>) -> Self {
        match opt {
            Some(factory) => Self::ready(factory),
            None => Self::disabled(),
        }
    }
}

impl From<GuidanceFactory> for LazyGuidanceFactory {
    fn from(factory: GuidanceFactory) -> Self {
        Self::ready(factory)
    }
}

/// Shared lock-free state cloned into every Qwen4 chat/state/conversation route handler.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Lock-free hot-readable server configuration.
    pub config: Arc<ArcSwap<ServerConfig>>,
    /// Backing inference actor source (fixed handle or on-demand `ModelManager`).
    pub backend: ChatBackend,
    /// Pure Rust Qwen4 BPE tokenizer + Jinja chat template renderer (lazily initialized on first
    /// Qwen4 request or model load).
    pub tokenizer: LazyQwen4Tokenizer,
    /// Optional in-process `llguidance` structured output factory (lazily initialized on first
    /// structured-output request).
    pub guidance: LazyGuidanceFactory,
    /// Atomic Prometheus telemetry counters and latency sums.
    pub metrics: Arc<ServerMetrics>,
    /// Bounded in-flight concurrency gate protecting the single GPU queue.
    pub concurrency: Arc<Semaphore>,
    /// Optional hot-reloadable GCRA request rate limiter (`rate_limit_rpm`).
    pub rate_limiter: Arc<ArcSwap<Option<Arc<ApiRateLimiter>>>>,
    /// Optional actor-isolated SQLite persistence store for Studio conversations & settings.
    pub store: Option<ConversationStore>,
}

impl AppState {
    /// Resolves the shared [`Qwen4Tokenizer`], initializing it once off the Tokio worker pool on
    /// first use.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] if lazy tokenizer initialization fails.
    pub async fn tokenizer(&self) -> Result<Qwen4Tokenizer, ApiError> {
        self.tokenizer.get_or_init_async().await
    }
    /// Acquires a live [`ActorHandle`] and an optional RAII [`ModelLease`] (which must be attached
    /// to [`routes::RequestGuard`] so the model stays resident for the entire request/stream).
    ///
    /// # Errors
    ///
    /// Maps `ModelManager` failures to accurate HTTP status codes (`503` + `Retry-After` when
    /// GPU memory budget is exhausted, `404` when unregistered, `500` on load failure).
    pub async fn acquire_actor(
        &self,
        keep_alive: Option<Duration>,
    ) -> Result<(ActorHandle, Option<ModelLease>), ApiError> {
        match &self.backend {
            ChatBackend::Fixed(handle) => Ok((handle.clone(), None)),
            ChatBackend::OnDemand { manager, model_id } => {
                let lease = manager
                    .acquire(
                        model_id,
                        AcquireOptions {
                            keep_alive,
                            pin: false,
                        },
                    )
                    .await
                    .map_err(map_runtime_err)?;
                let loaded = lease.downcast_ref::<LoadedQwen4Engine>().ok_or_else(|| {
                    ApiError::internal(format!(
                        "loaded model `{model_id}` is not a Qwen4 chat engine"
                    ))
                })?;
                Ok((loaded.handle(), Some(lease)))
            }
        }
    }

    /// Borrows the live [`ActorHandle`] ONLY if the model is already resident in GPU memory,
    /// without triggering a cold load.
    #[must_use]
    pub fn try_actor_if_loaded(&self) -> Option<(ActorHandle, Option<ModelLease>)> {
        match &self.backend {
            ChatBackend::Fixed(handle) => Some((handle.clone(), None)),
            ChatBackend::OnDemand { manager, model_id } => {
                let lease = manager.try_acquire_if_ready(model_id)?;
                let handle = lease.downcast_ref::<LoadedQwen4Engine>()?.handle();
                Some((handle, Some(lease)))
            }
        }
    }

    /// Returns `true` if the backing model is currently loaded and its actor thread is alive
    /// (for `OnDemand` mode, an unloaded model is healthy and ready to load on demand).
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        match &self.backend {
            ChatBackend::Fixed(handle) => handle.is_alive(),
            ChatBackend::OnDemand { manager, model_id } => {
                if let Some(lease) = manager.try_acquire_if_ready(model_id) {
                    lease
                        .downcast_ref::<LoadedQwen4Engine>()
                        .is_some_and(|e| e.handle().is_alive())
                } else {
                    manager
                        .list_models()
                        .iter()
                        .any(|m| m.descriptor.id == *model_id)
                }
            }
        }
    }
}

fn map_runtime_err(err: RuntimeError) -> ApiError {
    match err {
        RuntimeError::ModelNotFound(_) => ApiError::not_found(err.to_string()),
        RuntimeError::MemoryBudgetExceeded { retry_after_s, .. } => {
            ApiError::service_unavailable(err.to_string(), retry_after_s)
        }
        RuntimeError::ModelBusy { .. } => ApiError::overloaded(err.to_string()),
        RuntimeError::InvalidArgument(_) => ApiError::bad_request(err.to_string()),
        _ => ApiError::internal(err.to_string()),
    }
}

/// Builds the Qwen4-only `/v1/*` proprietary routes (`/v1/state/*`, `/v1/contexts/*`,
/// `/v1/sandbox/run`, `/v1/users*`, `/v1/conversations*`, `/v1/studio/settings`) wrapped with
/// Qwen4 authentication and rate-limit middleware.
///
/// Unified OpenAI/Anthropic chat endpoints (`/v1/chat/completions`, `/v1/completions`,
/// `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`) are mounted by
/// [`crate::chat_dispatch`] in `tensa-server`.
pub fn build_proprietary_v1_router(state: AppState) -> Router {
    Router::new()
        .route("/state/snapshot", post(routes::state::snapshot_state))
        .route("/state/fork", post(routes::state::fork_state))
        .route("/state/load", post(routes::state::load_state_snapshot))
        .route("/state/saved", get(routes::state::list_saved_snapshots))
        .route(
            "/state/saved/{name}",
            delete(routes::state::delete_saved_snapshot),
        )
        .route("/state/{id}/save", post(routes::state::save_state_snapshot))
        .route("/state", get(routes::state::list_states))
        .route("/state/{id}", delete(routes::state::delete_state))
        .route("/contexts", get(routes::contexts::list_contexts))
        .route("/contexts/{id}", delete(routes::contexts::delete_context))
        .route("/contexts/{id}/pin", post(routes::contexts::pin_context))
        .route(
            "/contexts/{id}/unpin",
            post(routes::contexts::unpin_context),
        )
        .route(
            "/contexts/{id}/offload",
            post(routes::contexts::offload_context),
        )
        .route("/sandbox/run", post(routes::sandbox::run_sandbox))
        .route(
            "/users",
            get(routes::conversations::list_users).post(routes::conversations::create_user),
        )
        .route(
            "/users/{id}",
            patch(routes::conversations::update_user).delete(routes::conversations::delete_user),
        )
        .route(
            "/conversations",
            get(routes::conversations::list_conversations),
        )
        .route(
            "/conversations/{id}",
            put(routes::conversations::upsert_conversation)
                .delete(routes::conversations::delete_conversation),
        )
        .route(
            "/studio/settings",
            get(routes::conversations::get_studio_settings)
                .put(routes::conversations::put_studio_settings),
        )
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::rate_limit_middleware,
        ))
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::auth_middleware,
        ))
        .with_state(state)
}

/// Builds the Qwen4 `/v1/*` capability routes (OpenAI Chat/Completions/Responses, Anthropic
/// Messages, `/v1/state/*`, `/v1/sandbox/run`, `/v1/conversations*`, `/v1/studio/settings`)
/// without `/v1/models` (used by standalone [`build_router`]).
pub fn build_chat_v1_router(state: AppState) -> Router {
    Router::new()
        .route("/chat/completions", post(routes::openai::chat_completions))
        .route("/completions", post(routes::openai::completions))
        .route("/responses", post(routes::responses::create_response))
        .route("/messages", post(routes::anthropic::create_message))
        .route(
            "/messages/count_tokens",
            post(routes::anthropic::count_tokens),
        )
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::rate_limit_middleware,
        ))
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::auth_middleware,
        ))
        .with_state(state.clone())
        .merge(build_proprietary_v1_router(state))
}

/// Builds a standalone Qwen4 Axum router (compatible with existing Qwen4 HTTP integration tests).
pub fn build_router(state: AppState) -> Router {
    build_router_with_web(state, None)
}

/// Builds a standalone Qwen4 Axum router with an optional embedded web UI fallback router.
pub fn build_router_with_web(state: AppState, embedded_web_fallback: Option<Router>) -> Router {
    let cfg = state.config.load();
    let max_body_bytes = cfg.max_body_bytes;
    let cors_origins: Vec<HeaderValue> = cfg
        .cors_allowed_origins
        .iter()
        .filter_map(|origin| HeaderValue::from_str(origin).ok())
        .collect();

    // Apply auth & rate-limit once per route group (`build_chat_v1_router` and
    // `build_proprietary_v1_router` already attach them to their own routes, so avoid double/triple
    // GCRA token consumption on `/v1/chat/completions` and `/v1/conversations`).
    let models_v1 = Router::new()
        .route("/models", get(routes::openai::list_models))
        .route("/models/{id}", get(routes::openai::get_model))
        .fallback(|| async { ApiError::not_found("unknown API endpoint") })
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::rate_limit_middleware,
        ))
        .layer(axum_mw::from_fn_with_state(
            state.clone(),
            middleware::auth_middleware,
        ))
        .with_state(state.clone());

    let api_v1 = models_v1.merge(build_chat_v1_router(state.clone()));

    let mut router = Router::new()
        .route("/health", get(routes::health))
        .route("/metrics", get(routes::metrics))
        .with_state(state.clone())
        .nest("/v1", api_v1);

    if let Some(ref web_dir) = cfg.web_dir {
        let index = web_dir.join("index.html");
        router = router.fallback_service(ServeDir::new(web_dir).fallback(ServeFile::new(index)));
    } else if let Some(web_router) = embedded_web_fallback {
        router = router.merge(web_router);
    }

    let router = router
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(axum_mw::from_fn_with_state(
            state,
            middleware::host_validation_middleware,
        ))
        .layer(TraceLayer::new_for_http());

    if !cors_origins.is_empty() {
        let cors = CorsLayer::new()
            .allow_origin(AllowOrigin::list(cors_origins))
            .allow_methods(AllowMethods::list([
                Method::GET,
                Method::POST,
                Method::PUT,
                Method::PATCH,
                Method::DELETE,
                Method::OPTIONS,
            ]))
            .allow_headers(AllowHeaders::list([
                header::AUTHORIZATION,
                header::CONTENT_TYPE,
                HeaderName::from_static("x-api-key"),
                HeaderName::from_static("anthropic-version"),
                HeaderName::from_static(KEEP_ALIVE_HEADER),
                HeaderName::from_static(routes::conversations::USER_ID_HEADER),
            ]));
        router.layer(cors)
    } else {
        router
    }
}
