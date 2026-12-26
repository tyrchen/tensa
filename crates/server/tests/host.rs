//! End-to-end host tests using the platform backend and tiny local loaders.
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]

mod common;

use std::{
    any::Any,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::Result;
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
    routing::get,
};
use common::open_backend_or_skip;
use serde_json::Value;
use tensa_server::host::{
    AcquireOptions, ArtifactStore, HostError, JobManager, ModelState, Preload, RuntimeConfig,
    RuntimeEvent, ShutdownSignal, TensaHost,
    extension::{
        CapabilityPlugin, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader,
        PluginContext, PluginRegistration, RuntimeError,
    },
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    time::timeout,
};
use tower::ServiceExt;

#[derive(Debug, Default, Clone)]
struct Fixture(Arc<AtomicUsize>);

#[derive(Debug)]
struct Resident(Fixture);

impl Drop for Resident {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl LoadedModel for Resident {
    fn memory_bytes(&self) -> u64 {
        10
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &[ModelCapability::Asr]
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl ModelLoader for Fixture {
    fn load(&self, _: &ModelDescriptor) -> Result<Box<dyn LoadedModel>, RuntimeError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Resident(self.clone())))
    }
}

impl CapabilityPlugin for Fixture {
    fn name(&self) -> &'static str {
        "fixture"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        for id in ["a", "b"] {
            ctx.models
                .try_register_model(
                    ModelDescriptor {
                        id: id.into(),
                        family: "test".into(),
                        capabilities: vec![ModelCapability::Asr],
                        estimated_bytes: 10,
                        source_path: None,
                        default_keep_alive_s: Some(ctx.default_keep_alive_s),
                    },
                    Arc::new(self.clone()),
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(Some(PluginRegistration {
            registered_models: vec!["a".into(), "b".into()],
            advertised_capabilities: vec!["asr".into(), "asr".into()],
            preload_models: vec!["a".into()],
            v1_router: Some(Router::new().route("/fixture", get(|| async { "fixture" }))),
            ..Default::default()
        }))
    }
}

async fn request(host: &TensaHost, uri: &str) -> Result<String> {
    let response = host
        .router()
        .oneshot(Request::get(uri).body(Body::empty())?)
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    Ok(String::from_utf8(
        to_bytes(response.into_body(), 1 << 20).await?.to_vec(),
    )?)
}

#[tokio::test]
async fn router_control_and_preload_share_one_runtime() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let fixture = Fixture::default();
    let signal = ShutdownSignal::new();
    let jobs = JobManager::new();
    let (job, _) = jobs.create(ModelCapability::Asr, "a");
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .jobs(jobs)
        .artifacts(ArtifactStore::open(dir.path())?)
        .shutdown_signal(signal.clone())
        .memory_budget_bytes(128)
        .keep_alive(Duration::from_secs(23))
        .plugin(Box::new(fixture.clone()))
        .preload(Preload::Recommended)
        .fallback(Router::new().fallback(|| async { "studio" }))
        .build()
        .await?;
    assert_eq!(host.capabilities(), ["asr"]);
    let control = host.control();
    assert_eq!(control.status().memory_budget_bytes, 128);
    assert_eq!(control.status().loaded_models, 1);
    assert_eq!(control.models()[0].keep_alive_s, Some(23));
    assert_eq!(control.models()[1].state, ModelState::Unloaded);
    let metrics = control.metrics();
    let row = &metrics.checkpoints["a"];
    assert_eq!(metrics.checkpoints.len(), 2);
    assert_eq!(row.family, "test");
    assert!(row.chat.is_none());
    let runtime = row
        .runtime
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing slot"))?;
    assert_eq!(runtime.load_count, 1);
    assert_eq!(runtime.allocated_bytes, 10);
    assert_eq!(runtime.active_leases, 0);
    assert_eq!(request(&host, "/v1/fixture").await?, "fixture");
    assert_eq!(request(&host, "/app").await?, "studio");
    assert!(request(&host, "/v1/jobs").await?.contains(&job.id));
    let health: Value = serde_json::from_str(&request(&host, "/health").await?)?;
    assert_eq!(health["loadedModels"], 1);
    let mut events = control.subscribe();
    assert!(control.clone().unload("a").await?);
    assert!(
        matches!(events.try_recv()?, RuntimeEvent::ModelUnloaded { model_id, .. } if model_id == "a")
    );
    assert!(!control.unload("a").await?);
    assert_eq!(
        control.metrics().checkpoints["a"]
            .runtime
            .as_ref()
            .map(|m| m.allocated_bytes),
        Some(0)
    );
    assert_eq!(runtime.allocated_bytes, 10);
    let loaded = control
        .preload(
            "b",
            AcquireOptions {
                pin: true,
                ..Default::default()
            },
        )
        .await?;
    assert!(loaded.pinned);
    let router = host.router();
    control.request_shutdown();
    assert!(signal.is_triggered());
    timeout(Duration::from_secs(1), signal.wait()).await?;
    host.shutdown().await?;
    assert_eq!(fixture.0.load(Ordering::SeqCst), 0);
    assert_eq!(control.status().loaded_models, 0);
    assert!(matches!(
        control.preload("a", AcquireOptions::default()).await,
        Err(HostError::ShuttingDown)
    ));
    assert_eq!(
        router
            .oneshot(Request::get("/health").body(Body::empty())?)
            .await?
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    Ok(())
}

#[tokio::test]
async fn test_should_report_missing_device_before_opening_stores() -> Result<()> {
    if open_backend_or_skip()?.is_some() {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let data = dir.path().join("unused");
    let result = TensaHost::builder().data_dir(&data).build().await;
    assert!(matches!(result, Err(HostError::Backend(_))));
    assert!(!data.exists());
    Ok(())
}

#[tokio::test]
async fn failed_preload_reclaims_earlier_models() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let fixture = Fixture::default();
    let result = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .plugin(Box::new(fixture.clone()))
        .preload(Preload::Models(vec!["a".into(), "missing".into()]))
        .build()
        .await;
    assert!(matches!(
        result,
        Err(HostError::Runtime(RuntimeError::ModelNotFound(_)))
    ));
    assert_eq!(fixture.0.load(Ordering::SeqCst), 0);
    assert_eq!(Arc::strong_count(&fixture.0), 1);
    Ok(())
}

#[tokio::test]
async fn watchdog_expires_models_and_drop_releases_loaders() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let fixture = Fixture::default();
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .plugin(Box::new(fixture.clone()))
        .runtime(RuntimeConfig {
            watchdog_interval: Duration::from_millis(10),
            ..Default::default()
        })
        .preload(Preload::All)
        .build()
        .await?;
    let signal = host.shutdown_signal();
    assert_eq!(host.control().status().loaded_models, 2);
    host.control()
        .preload(
            "a",
            AcquireOptions {
                keep_alive: Some(Duration::from_millis(5)),
                pin: false,
            },
        )
        .await?;
    timeout(Duration::from_secs(2), async {
        while host.control().status().loaded_models != 1 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    drop(host);
    assert!(signal.is_triggered());
    timeout(Duration::from_secs(2), async {
        while Arc::strong_count(&fixture.0) != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    Ok(())
}

#[tokio::test]
async fn tcp_shutdown_drains_live_events_and_releases_listener() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .build()
        .await?;
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let task = tokio::spawn(host.serve_tcp(listener));
    let mut stream = TcpStream::connect(addr).await?;
    stream
        .write_all(b"GET /v1/runtime/events HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await?;
    let mut buf = [0; 4096];
    let n = timeout(Duration::from_secs(3), stream.read(&mut buf)).await??;
    assert!(String::from_utf8_lossy(&buf[..n]).contains("200 OK"));
    host.shutdown().await?;
    timeout(Duration::from_secs(2), task).await???;
    timeout(Duration::from_secs(2), stream.read_to_end(&mut Vec::new())).await??;
    assert!(TcpStream::connect(addr).await.is_err());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn uds_shutdown_preserves_the_callers_socket() -> Result<()> {
    use tokio::net::{UnixListener, UnixStream};
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("host.sock");
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .build()
        .await?;
    let task = tokio::spawn(host.serve_uds(UnixListener::bind(&path)?));
    let mut stream = UnixStream::connect(&path).await?;
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await?;
    let mut response = String::new();
    timeout(Duration::from_secs(3), stream.read_to_string(&mut response)).await??;
    assert!(response.contains("200 OK"));
    host.control().request_shutdown();
    timeout(Duration::from_secs(2), task).await???;
    host.shutdown().await?;
    assert!(path.exists());
    Ok(())
}

#[cfg(feature = "gemma4")]
#[tokio::test]
async fn reject_duplicate_ids_before_checkpoint_io() {
    use tensa_server::host::Gemma4;
    for builder in [
        TensaHost::builder(),
        TensaHost::builder().serve_compatibility(),
    ] {
        let result = builder
            .register(Gemma4::new("same", "missing"))
            .register_all([Gemma4::new("same", "also-missing").into()])
            .build()
            .await;
        assert!(matches!(result, Err(HostError::DuplicateModelId(id)) if id == "same"));
    }
    let result = TensaHost::builder()
        .register(Gemma4::new("first", "missing"))
        .register(Gemma4::new("second", "missing"))
        .build()
        .await;
    assert!(matches!(result, Err(HostError::InvalidConfiguration(_))));
}

#[cfg(feature = "qwen4")]
#[tokio::test]
async fn qwen_local_checkpoint_uses_the_selected_conversation_store() -> Result<()> {
    use tensa_server::host::{Conversations, Qwen4};
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    tokio::fs::write(root.join("config.json"), "{}").await?;
    tokio::fs::write(root.join("model.safetensors"), "").await?;
    tokio::fs::write(
        root.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#,
    )
    .await?;
    let db = root.join("custom.sqlite3");
    for (store, enabled) in [
        (Conversations::Disabled, false),
        (Conversations::InMemory, true),
        (Conversations::Sqlite(db.clone()), true),
    ] {
        let host = TensaHost::builder()
            .backend(backend.clone())
            .data_dir(root)
            .register(Qwen4::new("custom", root))
            .conversations(store)
            .default_chat_model("custom")
            .build()
            .await?;
        let users: Value = serde_json::from_str(&request(&host, "/v1/users").await?)?;
        assert_eq!(users["persistent"], enabled);
        // This endpoint tokenizes locally without loading the synthetic weights.
        let count = host
            .router()
            .oneshot(
                Request::post("/v1/messages/count_tokens")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"messages":[{"role":"user","content":"hello"}]}"#,
                    ))?,
            )
            .await?;
        let status = count.status();
        let body: Value = serde_json::from_slice(&to_bytes(count.into_body(), 1 << 20).await?)?;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body["input_tokens"].as_u64().is_some_and(|n| n > 0));
        assert_eq!(host.control().status().loaded_models, 0);
        assert_eq!(host.capabilities(), ["chat"]);
        assert!(!root.join("conversations.sqlite3").exists());
        host.shutdown().await?;
    }
    assert!(db.exists());
    Ok(())
}

#[tokio::test]
async fn shutdown_terminates_application_sse_without_a_platform_subscription() -> Result<()> {
    use axum::response::sse::{Event, Sse};
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .fallback(Router::new().route(
            "/events",
            get(|| async {
                Sse::new(futures_util::stream::pending::<
                    Result<Event, std::convert::Infallible>,
                >())
            }),
        ))
        .build()
        .await?;
    let response = host
        .router()
        .oneshot(Request::get("/events").body(Body::empty())?)
        .await?;
    assert_eq!(response.status(), StatusCode::OK);
    host.control().request_shutdown();
    assert!(
        timeout(Duration::from_secs(1), to_bytes(response.into_body(), 1024))
            .await??
            .is_empty()
    );
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn invalid_configuration_fails_before_opening_stores() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let data = dir.path().join("unused");
    let result = TensaHost::builder()
        .data_dir(&data)
        .default_chat_model("absent")
        .build()
        .await;
    assert!(matches!(result, Err(HostError::UnknownModel(id)) if id == "absent"));
    let result = TensaHost::builder()
        .data_dir(&data)
        .runtime(RuntimeConfig {
            watchdog_interval: Duration::ZERO,
            ..Default::default()
        })
        .build()
        .await;
    assert!(matches!(result, Err(HostError::InvalidConfiguration(_))));
    assert!(!data.exists());
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
async fn build_offloads_blocking_registration_off_async_executor() -> Result<()> {
    #[derive(Debug)]
    struct SlowPlugin;
    impl CapabilityPlugin for SlowPlugin {
        fn name(&self) -> &'static str {
            "slow-init"
        }
        fn register(
            &self,
            _: &mut PluginContext<'_>,
        ) -> Result<Option<PluginRegistration>, String> {
            std::thread::sleep(Duration::from_millis(120));
            Ok(None)
        }
    }

    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let ticks = Arc::new(AtomicUsize::new(0));
    let ticks_bg = Arc::clone(&ticks);
    let ticker = tokio::spawn(async move {
        for _ in 0..4 {
            tokio::time::sleep(Duration::from_millis(15)).await;
            ticks_bg.fetch_add(1, Ordering::SeqCst);
        }
    });

    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .plugin(Box::new(SlowPlugin))
        .build()
        .await?;
    // On a current-thread runtime, the concurrent timer task could only advance while
    // `build()` executed `SlowPlugin::register` off the async executor thread.
    assert!(
        ticks.load(Ordering::SeqCst) > 0,
        "blocking plugin registration stalled the current-thread Tokio runtime"
    );
    ticker.await?;
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn shutdown_waits_for_externally_mounted_sse_body_to_drain() -> Result<()> {
    use axum::response::sse::{Event, Sse};
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let fixture = Fixture::default();
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .plugin(Box::new(fixture.clone()))
        .preload(Preload::All)
        .fallback(Router::new().route(
            "/events",
            get(|| async {
                Sse::new(futures_util::stream::pending::<
                    Result<Event, std::convert::Infallible>,
                >())
            }),
        ))
        .build()
        .await?;
    assert_eq!(fixture.0.load(Ordering::SeqCst), 2);

    let router = host.router();
    let response = router
        .oneshot(Request::get("/events").body(Body::empty())?)
        .await?;
    assert_eq!(response.status(), StatusCode::OK);

    // Spawn shutdown while the SSE body has not yet been drained/dropped.
    let shutdown_task = tokio::spawn(host.shutdown());
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        !shutdown_task.is_finished(),
        "shutdown completed while externally mounted SSE body was still alive"
    );

    // Draining the body observes the shutdown signal, releases the request guard,
    // and lets host shutdown finish and unload the preloaded model.
    assert!(
        timeout(Duration::from_secs(1), to_bytes(response.into_body(), 1024))
            .await??
            .is_empty()
    );
    timeout(Duration::from_secs(3), shutdown_task).await???;
    assert_eq!(fixture.0.load(Ordering::SeqCst), 0);
    Ok(())
}
