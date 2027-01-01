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

#[tokio::test]
async fn runtime_status_and_capabilities_advertise_panels_and_model_metadata() -> Result<()> {
    use std::collections::BTreeMap;

    use tensa_server::host::StudioPanelDescriptor;

    #[derive(Debug)]
    struct MetaModel;

    impl LoadedModel for MetaModel {
        fn memory_bytes(&self) -> u64 {
            128
        }
        fn capabilities(&self) -> &[ModelCapability] {
            &[ModelCapability::Chat]
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn runtime_metadata(&self) -> BTreeMap<String, String> {
            BTreeMap::from([("accelerator".to_owned(), "custom-fast-fp16".to_owned())])
        }
    }

    #[derive(Debug)]
    struct PanelPlugin {
        panel_id: &'static str,
        order: i32,
        register_model: bool,
    }

    impl ModelLoader for PanelPlugin {
        fn load(&self, _desc: &ModelDescriptor) -> tensa_runtime::Result<Box<dyn LoadedModel>> {
            Ok(Box::new(MetaModel))
        }
    }

    impl CapabilityPlugin for PanelPlugin {
        fn name(&self) -> &'static str {
            self.panel_id
        }

        fn register(
            &self,
            ctx: &mut PluginContext<'_>,
        ) -> Result<Option<PluginRegistration>, String> {
            let mut registered_models = Vec::new();
            if self.register_model {
                ctx.models
                    .try_register_model(
                        ModelDescriptor {
                            id: "meta-chat".into(),
                            family: "custom".into(),
                            capabilities: vec![ModelCapability::Chat],
                            estimated_bytes: 128,
                            source_path: None,
                            default_keep_alive_s: None,
                        },
                        Arc::new(Self {
                            panel_id: self.panel_id,
                            order: self.order,
                            register_model: false,
                        }),
                    )
                    .map_err(|e| e.to_string())?;
                registered_models.push("meta-chat".into());
            }
            let panel = StudioPanelDescriptor::new(
                self.panel_id,
                self.panel_id,
                "cpu",
                format!("/ext/{}", self.panel_id),
            )
            .map_err(|e| e.to_string())?
            .with_order(self.order);
            Ok(Some(PluginRegistration {
                registered_models,
                advertised_capabilities: vec!["chat".into()],
                studio_panels: vec![panel],
                root_router: Some(Router::new().route(
                    &format!("/ext/{}", self.panel_id),
                    get(|| async { "panel-ok" }),
                )),
                ..Default::default()
            }))
        }
    }

    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;

    // Duplicate studio panel IDs must be rejected at build time.
    let dup = TensaHost::builder()
        .backend(backend.clone())
        .data_dir(dir.path())
        .plugin(Box::new(PanelPlugin {
            panel_id: "dup-panel",
            order: 1,
            register_model: false,
        }))
        .plugin(Box::new(PanelPlugin {
            panel_id: "dup-panel",
            order: 2,
            register_model: false,
        }))
        .build()
        .await;
    assert!(matches!(dup, Err(HostError::InvalidConfiguration(_))));

    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .plugin(Box::new(PanelPlugin {
            panel_id: "panel-b",
            order: 20,
            register_model: true,
        }))
        .plugin(Box::new(PanelPlugin {
            panel_id: "panel-a",
            order: 10,
            register_model: false,
        }))
        .preload(Preload::All)
        .build()
        .await?;

    let status_body = request(&host, "/v1/runtime/status").await?;
    let status_json: serde_json::Value = serde_json::from_str(&status_body)?;
    assert_eq!(status_json["capabilities"], serde_json::json!(["chat"]));
    assert_eq!(status_json["studioPanels"][0]["id"], "panel-a");
    assert_eq!(status_json["studioPanels"][1]["id"], "panel-b");

    let caps_body = request(&host, "/v1/runtime/capabilities").await?;
    let caps_json: serde_json::Value = serde_json::from_str(&caps_body)?;
    assert_eq!(caps_json["capabilities"], serde_json::json!(["chat"]));
    assert_eq!(caps_json["studioPanels"].as_array().map(Vec::len), Some(2));

    let models_body = request(&host, "/v1/runtime/models").await?;
    let models_json: serde_json::Value = serde_json::from_str(&models_body)?;
    assert_eq!(
        models_json["models"][0]["runtimeMetadata"]["accelerator"],
        "custom-fast-fp16"
    );

    assert_eq!(request(&host, "/ext/panel-a").await?, "panel-ok");
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn host_builder_propagates_custom_version_to_health() -> Result<(), Box<dyn std::error::Error>>
{
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path())
        .version("2026.12.0")
        .build()
        .await?;

    let health_body = request(&host, "/health").await?;
    let health_json: serde_json::Value = serde_json::from_str(&health_body)?;
    assert_eq!(health_json["version"], "2026.12.0");

    host.shutdown().await?;
    Ok(())
}
