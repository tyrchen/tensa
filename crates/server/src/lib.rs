//! Unified HTTP/SSE/UDS platform server for `tensa` (`clade:RFC-109`).
//!
//! Exposes the three-tier API architecture in one server:
//! 1. Ecosystem-compatible endpoints (`/v1/models`, OpenAI `/v1/chat/completions`,
//!    `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages`, plus future TTS/ASR routes).
//! 2. Unified multimodal async jobs, media artifacts, and private hybrid-state endpoints
//!    (`/v1/jobs/*`, `/v1/artifacts/*`, `/v1/history`, `/v1/state/*`, `/v1/conversations*`).
//! 3. Live runtime & GPU memory control plane (`/v1/runtime/status`, `/v1/runtime/events`,
//!    `/v1/runtime/models`, `/v1/runtime/models/{load,unload}`).
#![forbid(unsafe_code)]

#[cfg(feature = "asr")]
pub mod asr;
#[cfg(feature = "train")]
pub mod causal_lm;
mod chat_catalog;
pub mod chat_dispatch;
pub mod chat_metrics;
#[cfg(feature = "decide")]
pub mod decide;
#[cfg(feature = "embed")]
pub mod embed;
#[cfg(feature = "gemma4")]
pub mod gemma4;
#[cfg(feature = "hf_io")]
pub mod hf_hub;
pub mod host;
#[cfg(feature = "image")]
pub mod image;
#[cfg(feature = "indextts")]
pub mod indextts;
#[cfg(feature = "music")]
pub mod music;
pub mod plugin;
#[cfg(feature = "qwen4")]
pub mod qwen4;
#[cfg(feature = "realtime")]
pub mod realtime;
pub mod registry;
pub mod routes;
#[cfg(feature = "svg")]
pub mod svg;
#[cfg(feature = "train")]
pub mod train;
#[cfg(feature = "tts")]
pub mod tts;
#[cfg(feature = "train")]
pub mod universal_train;
#[cfg(feature = "video")]
pub mod video;

use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{get, post},
};
pub use plugin::{
    AppliedPlugins, CapabilityPlugin, PluginContext, PluginRegistration, PluginRegistry,
    RouterExtensions,
};
pub use registry::{EndpointRecord, EndpointRegistryGuard};
use tensa_runtime::{ArtifactStore, JobManager, ModelManager};
use tokio::{
    net::{TcpListener, UnixListener},
    sync::watch,
};
use tower_http::trace::TraceLayer;

/// Default HTTP body limit (128 MiB to accommodate audio/image uploads while bounding DoS).
const DEFAULT_MAX_BODY_BYTES: usize = 128 * 1024 * 1024;

/// Maximum time to wait for in-flight HTTP connections to drain after a shutdown signal.
const GRACEFUL_DRAIN_TIMEOUT: Duration = Duration::from_secs(3);

/// Broadcast shutdown signal shared between `serve*` and long-lived SSE endpoints.
///
/// Triggering this signal notifies every active SSE stream (`/v1/runtime/events`,
/// `/v1/jobs/{id}/events`, etc.) to terminate cleanly so Axum's graceful drain completes
/// immediately instead of hanging while browser tabs keep EventSource connections open.
#[derive(Debug, Clone)]
pub struct ShutdownSignal {
    tx: watch::Sender<bool>,
}

impl Default for ShutdownSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl ShutdownSignal {
    /// Creates a new untriggered shutdown signal.
    #[must_use]
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self { tx }
    }

    /// Signals all subscribers that the server is shutting down.
    pub fn trigger(&self) {
        self.tx.send_replace(true);
    }

    /// Returns `true` once shutdown has been triggered.
    #[must_use]
    pub fn is_triggered(&self) -> bool {
        *self.tx.borrow()
    }

    /// Subscribes a receiver that observes shutdown transitions.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }

    /// Resolves once shutdown has been triggered (or immediately if already triggered).
    pub async fn wait(&self) {
        let mut rx = self.subscribe();
        wait_shutdown_rx(&mut rx).await;
    }
}

/// Awaits until `rx` observes `true` (or its sender is dropped).
pub(crate) async fn wait_shutdown_rx(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

/// Shared state injected into all `tensa-server` control-plane, job, and artifact handlers.
#[derive(Debug, Clone)]
pub struct TensaServerState {
    /// On-demand model lifecycle manager.
    pub models: ModelManager,
    /// Unified async job state machine and SSE progress channels.
    pub jobs: JobManager,
    /// Unified SQLite + disk artifact & history store.
    pub artifacts: ArtifactStore,
    /// Package version reported in `/health`.
    pub version: &'static str,
    /// Broadcast shutdown signal used to cleanly close SSE streams during server drain.
    pub shutdown: ShutdownSignal,
    /// Tracks active background inference jobs so host shutdown drains them before unloading.
    pub(crate) active_work: watch::Sender<()>,
    /// Open-ended chat backends registered via [`host::ModelAdapter`].
    pub chat_backends: Vec<Arc<dyn host::ChatBackend>>,
    /// Open-ended speech synthesis backends registered for `POST /v1/audio/speech`.
    pub speech_backends: Vec<Arc<dyn host::SpeechBackend>>,
    /// Pre-body HTTP request guards (auth / rate limiting) applied to unified chat routes.
    pub request_guards: Vec<Arc<dyn host::RequestGuard>>,
    /// Extra `/health` JSON contributors registered by adapters.
    pub health_contributors: Vec<Arc<dyn host::HealthContributor>>,
    /// Lightweight telemetry sources registered by adapters.
    pub metrics_sources: Vec<Arc<dyn host::MetricsSource>>,
    /// Optional Qwen4 chat/state/conversation capability state backed by `models`.
    #[cfg(feature = "qwen4")]
    pub chat: Option<qwen4::AppState>,
    /// Optional Gemma 4 Dense chat/multimodal capability state backed by `models`.
    #[cfg(feature = "gemma4")]
    pub gemma_chat: Option<gemma4::Gemma4AppState>,
    /// Interactive 7-primitive Causal LM training session manager (`/v1/train/sessions/*`).
    #[cfg(feature = "train")]
    pub train: train::TrainSessionManager,
    /// Optional dense Causal LM inference, hot LoRA/Cartridge, and Model Router service.
    #[cfg(feature = "train")]
    pub causal_lm: Option<causal_lm::CausalLmService>,
}

impl TensaServerState {
    /// Creates a new platform server state bundle (without chat routes attached).
    #[must_use]
    pub fn new(
        models: ModelManager,
        jobs: JobManager,
        artifacts: ArtifactStore,
        version: &'static str,
    ) -> Self {
        Self {
            models,
            jobs,
            artifacts,
            version,
            shutdown: ShutdownSignal::new(),
            active_work: watch::channel(()).0,
            chat_backends: Vec::new(),
            speech_backends: Vec::new(),
            request_guards: Vec::new(),
            health_contributors: Vec::new(),
            metrics_sources: Vec::new(),
            #[cfg(feature = "qwen4")]
            chat: None,
            #[cfg(feature = "gemma4")]
            gemma_chat: None,
            #[cfg(feature = "train")]
            train: train::TrainSessionManager::default(),
            #[cfg(feature = "train")]
            causal_lm: None,
        }
    }

    /// Overrides the interactive training session manager configuration (e.g., output root
    /// sandboxing and concurrency caps).
    #[cfg(feature = "train")]
    #[must_use]
    pub fn with_train(mut self, train: train::TrainSessionManager) -> Self {
        self.train = train;
        self
    }

    /// Attaches a dense Causal LM inference, hot LoRA/Cartridge, and Model Router service.
    #[cfg(feature = "train")]
    #[must_use]
    pub fn with_causal_lm(mut self, causal_lm: causal_lm::CausalLmService) -> Self {
        self.causal_lm = Some(causal_lm);
        self
    }

    /// Attaches Qwen4 chat / responses / Anthropic / state / conversation capability state.
    #[cfg(feature = "qwen4")]
    #[must_use]
    pub fn with_chat(mut self, chat: qwen4::AppState) -> Self {
        self.chat = Some(chat);
        self
    }

    /// Attaches native Gemma 4 chat and multimodal capability state.
    #[cfg(feature = "gemma4")]
    #[must_use]
    pub fn with_gemma_chat(mut self, gemma_chat: gemma4::Gemma4AppState) -> Self {
        self.gemma_chat = Some(gemma_chat);
        self
    }

    /// Returns a cloned handle to the server's broadcast shutdown signal.
    #[must_use]
    pub fn shutdown_signal(&self) -> ShutdownSignal {
        self.shutdown.clone()
    }

    /// Returns a [`host::BackgroundWorkTracker`] that external adapters can use to hold a drain
    /// guard for detached background tasks.
    #[must_use]
    pub fn work_tracker(&self) -> host::BackgroundWorkTracker {
        host::BackgroundWorkTracker::new(self.active_work.clone())
    }

    /// Acquires a lifetime guard for a detached background inference task so host shutdown waits
    /// for its model lease to drop before stopping the watchdog and unloading models.
    #[cfg(any(
        feature = "image",
        feature = "video",
        feature = "music",
        feature = "svg"
    ))]
    #[must_use]
    pub(crate) fn track_background_work(&self) -> watch::Receiver<()> {
        self.active_work.subscribe()
    }
}

/// Builds the platform router exposing `/health`, `/v1/models`, `/v1/runtime/*`, `/v1/jobs/*`,
/// `/v1/artifacts/*`, and `/v1/history` (plus Qwen4 chat/state routes when `state.chat` is set).
pub fn build_platform_router(state: TensaServerState) -> Router {
    build_unified_router(state, None)
}

/// Builds the unified `tensa` Axum router combining all platform control-plane APIs, attached
/// model capability routes (such as Qwen4 OpenAI/Anthropic/State APIs), and the optional Studio
/// SPA fallback router.
pub fn build_unified_router(state: TensaServerState, studio_fallback: Option<Router>) -> Router {
    build_unified_router_with_extensions(state, RouterExtensions::default(), studio_fallback)
}

/// Builds the unified `tensa` Axum router with additional [`RouterExtensions`] contributed by
/// [`CapabilityPlugin`]s (Open-Closed extension point for new model families).
pub fn build_unified_router_with_extensions(
    state: TensaServerState,
    extensions: RouterExtensions,
    studio_fallback: Option<Router>,
) -> Router {
    let mut v1 = Router::new()
        .route("/models", get(routes::catalog_models))
        .route("/models/{id}", get(routes::catalog_model))
        .route("/runtime/status", get(routes::runtime_status))
        .route("/runtime/events", get(routes::runtime_events))
        .route("/runtime/models", get(routes::runtime_models))
        .route("/runtime/models/load", post(routes::runtime_load_model))
        .route("/runtime/models/unload", post(routes::runtime_unload_model))
        .route("/jobs", get(routes::list_jobs))
        .route("/jobs/{id}", get(routes::get_job))
        .route("/jobs/{id}/events", get(routes::job_events))
        .route("/jobs/{id}/cancel", post(routes::cancel_job))
        .route(
            "/artifacts/{id}",
            get(routes::get_artifact).delete(routes::delete_artifact),
        )
        .route("/artifacts/{id}/meta", get(routes::get_artifact_meta))
        .route("/history", get(routes::list_history))
        .with_state(state.clone());

    #[cfg_attr(not(any(feature = "qwen4", feature = "gemma4")), allow(unused_mut))]
    let mut max_body_bytes = extensions
        .max_body_bytes
        .map_or(DEFAULT_MAX_BODY_BYTES, |limit| {
            DEFAULT_MAX_BODY_BYTES.max(limit)
        });

    #[cfg(feature = "qwen4")]
    if let Some(ref chat_state) = state.chat {
        max_body_bytes = max_body_bytes.max(chat_state.config.load().max_body_bytes);
        v1 = v1.merge(qwen4::build_proprietary_v1_router(chat_state.clone()));
    }

    #[cfg(feature = "gemma4")]
    if let Some(ref gemma_state) = state.gemma_chat {
        max_body_bytes = max_body_bytes.max(gemma_state.max_body_bytes);
    }

    if chat_dispatch::has_any_chat_backend(&state) {
        v1 = v1.merge(chat_dispatch::build_unified_chat_v1_router(state.clone()));
    }

    #[cfg(not(feature = "tts"))]
    if !state.speech_backends.is_empty() {
        v1 = v1.merge(
            Router::new()
                .route("/audio/speech", post(dispatch_speech_backends))
                .with_state(state.clone()),
        );
    }

    #[cfg(feature = "asr")]
    {
        v1 = v1.merge(asr::build_asr_v1_router(state.clone()));
    }

    #[cfg(feature = "tts")]
    {
        v1 = v1.merge(tts::build_tts_v1_router(state.clone()));
    }

    #[cfg(feature = "music")]
    {
        v1 = v1.merge(music::build_music_v1_router(state.clone()));
    }

    #[cfg(feature = "video")]
    {
        v1 = v1.merge(video::build_video_v1_router(state.clone()));
    }

    #[cfg(feature = "image")]
    {
        v1 = v1.merge(image::build_image_v1_router(state.clone()));
    }

    #[cfg(feature = "svg")]
    {
        v1 = v1.merge(svg::build_svg_v1_router(state.clone()));
    }

    #[cfg(feature = "train")]
    {
        v1 = v1.merge(train::build_train_v1_router(state.clone()));
        if state.causal_lm.is_some() {
            v1 = v1.merge(causal_lm::build_causal_lm_v1_router(state.clone(), false));
        }
    }

    for extra_v1 in extensions.v1_routers {
        v1 = v1.merge(extra_v1);
    }

    let mount_metrics = chat_dispatch::has_any_metrics_backend(&state);
    let metrics_state = state.clone();

    let mut router = Router::new()
        .route("/health", get(routes::catalog_health))
        .with_state(state)
        .nest("/v1", v1);

    if mount_metrics {
        let metrics_router = Router::new()
            .route("/metrics", get(chat_dispatch::catalog_metrics))
            .with_state(metrics_state);
        router = router.merge(metrics_router);
    }

    for extra_root in extensions.root_routers {
        router = router.merge(extra_root);
    }

    if let Some(studio) = studio_fallback {
        router = router.merge(studio);
    }

    router
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(TraceLayer::new_for_http())
}

#[cfg(not(feature = "tts"))]
async fn dispatch_speech_backends(
    axum::extract::State(state): axum::extract::State<TensaServerState>,
    headers: axum::http::HeaderMap,
    axum::Json(body): axum::Json<serde_json::Value>,
) -> axum::response::Response {
    let model = body.get("model").and_then(serde_json::Value::as_str);
    let voice = body.get("voice").and_then(serde_json::Value::as_str);
    let mut best: Option<&Arc<dyn host::SpeechBackend>> = None;
    for backend in &state.speech_backends {
        if backend.matches(model, voice)
            && best.is_none_or(|cur| backend.priority() > cur.priority())
        {
            best = Some(backend);
        }
    }
    if let Some(backend) = best {
        backend.synthesize(headers, body).await
    } else {
        routes::api_error(
            axum::http::StatusCode::NOT_FOUND,
            "not_found_error",
            "no speech synthesis backend matched this request",
        )
    }
}

/// Waits for an OS termination signal (`SIGINT` / Ctrl+C, or `SIGTERM` on Unix).
async fn wait_os_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Serves `router` over TCP (and optionally a Unix Domain Socket for zero-port local CLI access),
/// atomically registering the bound endpoint in `local-ai/endpoints` until graceful shutdown.
///
/// # Errors
///
/// Returns an I/O error if binding TCP or Unix listeners fails.
pub async fn serve(
    router: Router,
    addr: SocketAddr,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
) -> std::io::Result<()> {
    serve_with_shutdown(
        router,
        addr,
        uds_path,
        capabilities,
        model_summary,
        ShutdownSignal::new(),
    )
    .await
}

/// Serves `router` over TCP (and optionally a UDS listener) using a shared [`ShutdownSignal`].
///
/// On the first `SIGINT`/`SIGTERM`, `shutdown.trigger()` immediately closes all active SSE streams
/// so graceful connection draining finishes promptly. If active connections do not drain within
/// [`GRACEFUL_DRAIN_TIMEOUT`] or a second signal arrives, draining is aborted so the process
/// never hangs on Ctrl+C.
///
/// # Errors
///
/// Returns an I/O error if binding TCP or Unix listeners fails.
pub async fn serve_with_shutdown(
    router: Router,
    addr: SocketAddr,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
    shutdown: ShutdownSignal,
) -> std::io::Result<()> {
    let tcp_listener = TcpListener::bind(addr).await?;
    serve_listener_with_shutdown(
        tcp_listener,
        router,
        uds_path,
        capabilities,
        model_summary,
        shutdown,
    )
    .await
}

/// Serves `router` on a pre-bound [`TcpListener`] with graceful shutdown support.
///
/// # Errors
///
/// Returns an I/O error if querying the bound address, binding the UDS socket, or serving fails.
pub async fn serve_listener_with_shutdown(
    tcp_listener: TcpListener,
    router: Router,
    uds_path: Option<PathBuf>,
    capabilities: Vec<String>,
    model_summary: String,
    shutdown: ShutdownSignal,
) -> std::io::Result<()> {
    let local_addr = tcp_listener.local_addr()?;
    tracing::info!(addr = %local_addr, "tensa HTTP server listening");

    let _registry = EndpointRegistryGuard::register(
        "tensa",
        local_addr,
        &model_summary,
        "native",
        capabilities,
    )
    .await;

    let uds_task = if let Some(path) = uds_path {
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let _ = tokio::fs::remove_file(&path).await;
        let uds_listener = UnixListener::bind(&path)?;
        tracing::info!(socket = %path.display(), "tensa UDS listener ready");
        let uds_router = router.clone();
        let uds_shutdown = shutdown.clone();
        let path_cleanup = path.clone();
        Some((
            tokio::spawn(async move {
                let _ = axum::serve(uds_listener, uds_router)
                    .with_graceful_shutdown(async move {
                        uds_shutdown.wait().await;
                    })
                    .await;
            }),
            path_cleanup,
        ))
    } else {
        None
    };

    let signal_shutdown = shutdown.clone();
    let signal_task = tokio::spawn(async move {
        wait_os_signal().await;
        tracing::info!(
            "received shutdown signal, draining tensa server (press Ctrl+C again to force exit)"
        );
        signal_shutdown.trigger();
    });

    let tcp_shutdown = shutdown.clone();
    let mut tcp_handle = tokio::spawn(async move {
        axum::serve(tcp_listener, router)
            .with_graceful_shutdown(async move {
                tcp_shutdown.wait().await;
            })
            .await
    });

    let mut forced_exit = false;
    let res = tokio::select! {
        joined = &mut tcp_handle => match joined {
            Ok(res) => res,
            Err(err) => Err(std::io::Error::other(format!("server task panicked: {err}"))),
        },
        () = shutdown.wait() => {
            // Shutdown was triggered (via OS signal or programmatically): wait briefly for
            // graceful drain, but abort immediately on a second Ctrl+C or timeout.
            tokio::select! {
                joined = &mut tcp_handle => match joined {
                    Ok(res) => res,
                    Err(err) => Err(std::io::Error::other(format!("server task panicked: {err}"))),
                },
                () = wait_os_signal() => {
                    tracing::warn!("received second shutdown signal, forcing immediate server stop");
                    tcp_handle.abort();
                    forced_exit = true;
                    Ok(())
                }
                () = tokio::time::sleep(GRACEFUL_DRAIN_TIMEOUT) => {
                    tracing::warn!(
                        timeout_s = GRACEFUL_DRAIN_TIMEOUT.as_secs(),
                        "graceful drain timed out with active connections, forcing server stop"
                    );
                    tcp_handle.abort();
                    Ok(())
                }
            }
        }
    };

    signal_task.abort();

    if let Some((handle, path)) = uds_task {
        let mut handle = handle;
        if tokio::time::timeout(Duration::from_secs(1), &mut handle)
            .await
            .is_err()
        {
            handle.abort();
        }
        let _ = tokio::fs::remove_file(&path).await;
    }

    drop(_registry);
    if forced_exit {
        std::process::exit(130);
    }

    res
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[derive(Debug)]
    struct DummyDriver;

    impl MemoryDriver for DummyDriver {
        fn device_name(&self) -> String {
            "test-gpu".to_owned()
        }

        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Metal
        }

        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }

        fn recommended_max_working_set_bytes(&self) -> u64 {
            16 * 1024 * 1024 * 1024
        }

        fn current_allocated_bytes(&self) -> u64 {
            0
        }

        fn reclaim(&self, drop_handle: Box<dyn FnOnce() + Send + 'static>) {
            drop_handle();
        }
    }

    #[tokio::test]
    async fn test_should_drain_gracefully_with_open_runtime_events_sse_connection() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let jobs = JobManager::new();
        let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
        let state = TensaServerState::new(models, jobs, artifacts, "0.0.0-test");
        let shutdown = state.shutdown_signal();
        let router = build_platform_router(state);

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");

        let server_shutdown = shutdown.clone();
        let server_task = tokio::spawn(async move {
            serve_listener_with_shutdown(
                listener,
                router,
                None,
                Vec::new(),
                "test".to_owned(),
                server_shutdown,
            )
            .await
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        stream
            .write_all(
                b"GET /v1/runtime/events HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n",
            )
            .await
            .expect("write request");

        let mut buf = vec![0_u8; 4096];
        let n = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
            .await
            .expect("snapshot read timed out")
            .expect("read");
        let head = String::from_utf8_lossy(&buf[..n]);
        assert!(
            head.contains("200 OK"),
            "expected 200 OK SSE header, got: {head}"
        );

        // Trigger shutdown while the SSE client connection is still open.
        shutdown.trigger();

        let res = tokio::time::timeout(Duration::from_secs(2), server_task)
            .await
            .expect("server hung while draining open SSE connection")
            .expect("server task panicked");
        assert!(res.is_ok(), "server returned error: {res:?}");
    }
}
