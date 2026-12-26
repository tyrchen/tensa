//! Runtime control, listener draining and watchdog ownership.

use std::{sync::Arc, time::Duration};

use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use futures_util::{StreamExt, stream};
use tensa_runtime::{JobManager, ModelManager, WatchdogHandle};
use tokio::{
    net::TcpListener,
    sync::{broadcast, watch},
    time::timeout,
};

use super::{
    AcquireOptions, HostBuilder, HostError, MetricsSnapshot, ModelSnapshot, RuntimeEvent,
    RuntimeStatus, ShutdownHook, ShutdownSignal, metrics::Registry,
};
use crate::GRACEFUL_DRAIN_TIMEOUT;

/// A cloneable handle to one host's runtime. Snapshots remain readable after shutdown.
#[derive(Debug, Clone)]
pub struct HostControl {
    models: ModelManager,
    metrics: Arc<Registry>,
    signal: ShutdownSignal,
    // Receiver lifetimes track listeners and operations independently of handle clones.
    active: watch::Sender<()>,
}

impl HostControl {
    /// Returns current device, memory and model usage.
    #[must_use]
    pub fn status(&self) -> RuntimeStatus {
        self.models.status()
    }

    /// Returns a point-in-time snapshot of all managed checkpoints.
    #[must_use]
    pub fn models(&self) -> Vec<ModelSnapshot> {
        self.models.list_models()
    }

    /// Reads each checkpoint's runtime and inference counters without issuing HTTP requests.
    /// Concurrent updates can occur between individual counter reads.
    #[must_use]
    pub fn metrics(&self) -> MetricsSnapshot {
        self.metrics.snapshot(self.models())
    }

    /// Subscribes to future runtime events.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<RuntimeEvent> {
        self.models.subscribe_events()
    }

    fn begin(&self) -> Result<watch::Receiver<()>, HostError> {
        let guard = self.active.subscribe();
        if self.signal.is_triggered() {
            return Err(HostError::ShuttingDown);
        }
        Ok(guard)
    }

    /// Loads a managed checkpoint and releases its lease.
    ///
    /// # Errors
    /// Returns shutdown, lookup, memory admission or loader errors.
    pub async fn preload(
        &self,
        id: &str,
        options: AcquireOptions,
    ) -> Result<ModelSnapshot, HostError> {
        let _guard = self.begin()?;
        Ok(self.models.preload(id, options).await?)
    }

    /// Unloads an idle checkpoint, returning false if already unloaded.
    ///
    /// # Errors
    /// Returns shutdown, unknown-model or busy errors.
    pub async fn unload(&self, id: &str) -> Result<bool, HostError> {
        let _guard = self.begin()?;
        Ok(self.models.unload(id).await?)
    }

    /// Initiates listener and stream shutdown. Finish cleanup with [`TensaHost::shutdown`].
    pub fn request_shutdown(&self) {
        self.signal.trigger();
    }
}

/// Lifecycle guard injected into upgraded HTTP / WebSocket request extensions so
/// [`TensaHost::shutdown`] waits for long-lived upgraded sessions to terminate cleanly.
#[derive(Debug, Clone)]
pub struct UpgradeGuard {
    /// Broadcast shutdown signal notified when the host starts shutting down.
    pub signal: ShutdownSignal,
    _active: watch::Receiver<()>,
}

impl UpgradeGuard {
    /// Returns the shared shutdown signal for this upgraded session.
    #[must_use]
    pub fn shutdown_signal(&self) -> &ShutdownSignal {
        &self.signal
    }
}

async fn guard_request(State(control): State<HostControl>, req: Request, next: Next) -> Response {
    let Ok(guard) = control.begin() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let req = {
        let mut req = req;
        if req.headers().contains_key(header::UPGRADE)
            || req.method() == axum::http::Method::CONNECT
        {
            req.extensions_mut().insert(UpgradeGuard {
                signal: control.signal.clone(),
                _active: guard.clone(),
            });
        }
        req
    };
    let response = next.run(req).await;
    // Some protocols (including third-party SSE routes) don't consume
    // the platform shutdown signal themselves. Keep `guard` alive inside the
    // streaming body so host shutdown waits for externally mounted SSE bodies
    // to finish or drop before stopping the watchdog and unloading models.
    if response
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|value| value.as_bytes().starts_with(b"text/event-stream"))
    {
        return response.map(|body| {
            let signal = control.signal.clone();
            let inner = Box::pin(body.into_data_stream().take_until(async move {
                signal.wait().await;
            }));
            Body::from_stream(stream::unfold(
                (inner, guard),
                |(mut inner, guard)| async move {
                    inner.next().await.map(|item| (item, (inner, guard)))
                },
            ))
        });
    }
    response
}

pub(super) struct HostParts {
    pub router: Router,
    pub models: ModelManager,
    pub jobs: JobManager,
    pub active_work: watch::Sender<()>,
    pub signal: ShutdownSignal,
    pub capabilities: Vec<String>,
    pub metrics: Registry,
    pub shutdown_hooks: Vec<Box<dyn ShutdownHook>>,
    #[cfg(feature = "train")]
    pub train: crate::train::TrainSessionManager,
    #[cfg(feature = "train")]
    pub causal_lms: Vec<crate::causal_lm::CausalLmService>,
}

/// Owns the shared runtime, router and idle watchdog. Drop requests cancellation
/// without blocking. Use [`Self::shutdown`] to wait for cleanup.
#[derive(Debug)]
pub struct TensaHost {
    router: Router,
    control: HostControl,
    jobs: JobManager,
    capabilities: Vec<String>,
    watchdog: Option<WatchdogHandle>,
    shutdown_hooks: Vec<Box<dyn ShutdownHook>>,
    #[cfg(feature = "train")]
    train: crate::train::TrainSessionManager,
    #[cfg(feature = "train")]
    causal_lms: Vec<crate::causal_lm::CausalLmService>,
}

impl TensaHost {
    /// Starts configuring a local host.
    pub fn builder() -> HostBuilder {
        HostBuilder::default()
    }

    pub(super) fn new(parts: HostParts) -> Self {
        let control = HostControl {
            models: parts.models,
            metrics: Arc::new(parts.metrics),
            signal: parts.signal,
            active: parts.active_work,
        };
        let router = parts.router.layer(middleware::from_fn_with_state(
            control.clone(),
            guard_request,
        ));
        let watchdog = Some(control.models.spawn_watchdog());
        Self {
            router,
            control,
            jobs: parts.jobs,
            capabilities: parts.capabilities,
            watchdog,
            shutdown_hooks: parts.shutdown_hooks,
            #[cfg(feature = "train")]
            train: parts.train,
            #[cfg(feature = "train")]
            causal_lms: parts.causal_lms,
        }
    }

    /// Returns a mountable router. Applications drain their own external listeners.
    pub fn router(&self) -> Router {
        self.router.clone()
    }

    /// Returns a handle sharing this host's model manager.
    #[must_use]
    pub fn control(&self) -> HostControl {
        self.control.clone()
    }

    /// Capability slugs in registration order, without duplicates.
    #[must_use]
    pub fn capabilities(&self) -> &[String] {
        &self.capabilities
    }

    /// Returns the shared cancellation signal used by listeners and streams.
    #[must_use]
    pub fn shutdown_signal(&self) -> ShutdownSignal {
        self.control.signal.clone()
    }

    /// Serves a bound TCP socket until shutdown. The returned future can be spawned directly.
    ///
    /// # Errors
    /// Returns listener errors to the caller.
    pub fn serve_tcp(
        &self,
        listener: TcpListener,
    ) -> impl Future<Output = Result<(), HostError>> + Send + 'static {
        self.serve(listener)
    }

    /// Serves a bound Unix socket until shutdown. Its path remains caller-owned.
    ///
    /// # Errors
    /// Returns listener errors to the caller.
    #[cfg(unix)]
    pub fn serve_uds(
        &self,
        listener: tokio::net::UnixListener,
    ) -> impl Future<Output = Result<(), HostError>> + Send + 'static {
        self.serve(listener)
    }

    fn serve<L: axum::serve::Listener>(
        &self,
        listener: L,
    ) -> impl Future<Output = Result<(), HostError>> + Send + 'static
    where
        L::Addr: std::fmt::Debug,
    {
        let control = self.control();
        let router = self.router();
        async move {
            let Ok(_guard) = control.begin() else {
                return Ok(());
            };
            axum::serve(listener, router)
                .with_graceful_shutdown(async move { control.signal.wait().await })
                .await?;
            Ok(())
        }
    }

    /// Signals shutdown, cancels background jobs, drains embedded listeners, SSE streams
    /// and tracked background workers (three seconds), stops standalone services (three
    /// seconds), stops the watchdog (two seconds) and unloads idle models (three seconds).
    /// External listener owners must drain their own connections and response bodies.
    ///
    /// # Errors
    /// Returns the first timeout or task failure after attempting every cleanup phase.
    pub async fn shutdown(mut self) -> Result<(), HostError> {
        self.control.request_shutdown();
        let _ = self.jobs.cancel_all_active();
        let drain = timeout(GRACEFUL_DRAIN_TIMEOUT, self.control.active.closed())
            .await
            .map_err(|_| HostError::ShutdownTimeout("active connections and requests"));
        let hooks = std::mem::take(&mut self.shutdown_hooks);
        let standalone = {
            #[cfg(feature = "train")]
            let train = self.train.clone();
            #[cfg(feature = "train")]
            let causal_lms = std::mem::take(&mut self.causal_lms);
            timeout(Duration::from_secs(3), async move {
                // Run adapter shutdown hooks in LIFO (reverse registration) order.
                for hook in hooks.into_iter().rev() {
                    tracing::debug!(hook = hook.name(), "running adapter shutdown hook");
                    hook.shutdown().await;
                }
                #[cfg(feature = "train")]
                {
                    train.shutdown_all().await;
                    for lm in causal_lms {
                        lm.shutdown().await;
                    }
                }
            })
            .await
            .map_err(|_| HostError::ShutdownTimeout("standalone services"))
        };
        let stop = if let Some(watchdog) = self.watchdog.take() {
            timeout(Duration::from_secs(2), watchdog.try_stop())
                .await
                .map_err(|_| HostError::ShutdownTimeout("watchdog"))
                .and_then(|result| result.map_err(HostError::from))
        } else {
            Ok(())
        };
        // Let reclamation finish even on timeout. Cancelling an unload mid-drop
        // would leave the slot marked Unloading.
        let models = self.control.models.clone();
        let unload = timeout(
            Duration::from_secs(3),
            tokio::spawn(async move {
                models.unload_all_idle().await;
            }),
        )
        .await
        .map_err(|_| HostError::ShutdownTimeout("idle models"))
        .and_then(|result| result.map_err(HostError::from));
        drain.and(standalone).and(stop).and(unload)
    }
}

impl Drop for TensaHost {
    fn drop(&mut self) {
        self.control.request_shutdown();
        let _ = self.jobs.cancel_all_active();
    }
}

#[cfg(all(test, feature = "realtime", target_os = "macos"))]
mod tests {
    use std::sync::Arc;

    use axum::{Extension, extract::WebSocketUpgrade, routing::get};
    use tensa::{Backend as _, BackendError, DefaultBackend};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpStream,
        sync::Notify,
    };

    use super::*;

    #[tokio::test]
    async fn shutdown_waits_for_upgraded_session() -> anyhow::Result<()> {
        let device = match DefaultBackend::open() {
            Err(BackendError::NoDevice) => return Ok(()),
            result => result?,
        };
        let dir = tempfile::tempdir()?;
        let upgraded = Arc::new(Notify::new());
        let ready = upgraded.clone();
        let ws = get(
            move |ws: WebSocketUpgrade, Extension(guard): Extension<UpgradeGuard>| async move {
                ws.on_upgrade(move |socket| async move {
                    ready.notify_one();
                    guard.signal.wait().await;
                    drop(socket);
                    drop(guard);
                })
            },
        );
        let host = TensaHost::builder()
            .backend(Arc::new(device).into())
            .data_dir(dir.path())
            .fallback(Router::new().route("/ws", ws))
            .build()
            .await?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let task = tokio::spawn(host.serve_tcp(listener));
        let mut client = TcpStream::connect(addr).await?;
        client
            .write_all(
                concat!(
                    "GET /ws HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\n",
                    "Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n",
                    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
                )
                .as_bytes(),
            )
            .await?;
        timeout(GRACEFUL_DRAIN_TIMEOUT, upgraded.notified()).await?;
        host.shutdown().await?;
        timeout(GRACEFUL_DRAIN_TIMEOUT, task).await???;
        let mut response = String::new();
        timeout(GRACEFUL_DRAIN_TIMEOUT, client.read_to_string(&mut response)).await??;
        assert!(response.starts_with("HTTP/1.1 101"));
        Ok(())
    }

    #[tokio::test]
    async fn shutdown_cancels_and_drains_tracked_background_job_before_unload() -> anyhow::Result<()>
    {
        use std::sync::atomic::{AtomicBool, Ordering};

        use tensa_runtime::{
            LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, RuntimeError,
        };

        #[derive(Debug)]
        struct DummyLoaded(Arc<AtomicBool>);
        impl Drop for DummyLoaded {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        impl LoadedModel for DummyLoaded {
            fn memory_bytes(&self) -> u64 {
                0
            }
            fn capabilities(&self) -> &[ModelCapability] {
                &[ModelCapability::Music]
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        #[derive(Debug)]
        struct DummyLoader(Arc<AtomicBool>);
        impl ModelLoader for DummyLoader {
            fn load(&self, _: &ModelDescriptor) -> Result<Box<dyn LoadedModel>, RuntimeError> {
                Ok(Box::new(DummyLoaded(Arc::clone(&self.0))))
            }
        }

        #[derive(Debug)]
        struct BgJobPlugin {
            unloaded: Arc<AtomicBool>,
            lease_acquired: Arc<Notify>,
            job_finished: Arc<AtomicBool>,
        }
        impl crate::CapabilityPlugin for BgJobPlugin {
            fn name(&self) -> &'static str {
                "bg-job-fixture"
            }
            fn register(
                &self,
                ctx: &mut crate::PluginContext<'_>,
            ) -> Result<Option<crate::PluginRegistration>, String> {
                let desc = ModelDescriptor {
                    id: "bg-model".into(),
                    family: "fixture".into(),
                    capabilities: vec![ModelCapability::Music],
                    estimated_bytes: 0,
                    source_path: None,
                    default_keep_alive_s: Some(300),
                };
                ctx.models
                    .try_register_model(desc, Arc::new(DummyLoader(Arc::clone(&self.unloaded))))
                    .map_err(|e| e.to_string())?;
                let models = ctx.models.clone();
                let jobs = ctx.server_state.jobs.clone();
                let work_guard = ctx.server_state.active_work.subscribe();
                let lease_acquired = Arc::clone(&self.lease_acquired);
                let job_finished = Arc::clone(&self.job_finished);
                let (_rec, cancel_token) = jobs.create(ModelCapability::Music, "bg-model");
                tokio::spawn(async move {
                    let _guard = work_guard;
                    let Ok(lease) = models.acquire("bg-model", AcquireOptions::default()).await
                    else {
                        return;
                    };
                    lease_acquired.notify_one();
                    while !cancel_token.is_cancelled() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    drop(lease);
                    job_finished.store(true, Ordering::SeqCst);
                });
                Ok(Some(crate::PluginRegistration {
                    registered_models: vec!["bg-model".into()],
                    ..Default::default()
                }))
            }
        }

        let device = match DefaultBackend::open() {
            Err(BackendError::NoDevice) => return Ok(()),
            result => result?,
        };
        let dir = tempfile::tempdir()?;
        let unloaded = Arc::new(AtomicBool::new(false));
        let lease_acquired = Arc::new(Notify::new());
        let job_finished = Arc::new(AtomicBool::new(false));
        let host = TensaHost::builder()
            .backend(Arc::new(device).into())
            .data_dir(dir.path())
            .plugin(Box::new(BgJobPlugin {
                unloaded: Arc::clone(&unloaded),
                lease_acquired: Arc::clone(&lease_acquired),
                job_finished: Arc::clone(&job_finished),
            }))
            .build()
            .await?;

        timeout(GRACEFUL_DRAIN_TIMEOUT, lease_acquired.notified()).await?;
        let control = host.control();
        let _retained_router = host.router();
        host.shutdown().await?;
        assert!(
            job_finished.load(Ordering::SeqCst),
            "background job did not finish before shutdown returned"
        );
        assert!(
            unloaded.load(Ordering::SeqCst),
            "model remained resident after background job cancelled during shutdown"
        );
        assert_eq!(control.status().loaded_models, 0);
        Ok(())
    }
}
