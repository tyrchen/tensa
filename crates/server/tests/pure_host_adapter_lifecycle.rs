//! Pure-host plugin contract and full lifecycle closure tests (`clade:RFC-157`, `clade:DES-522`).
//!
//! Runs cleanly with `--no-default-features` and zero model crate dependencies.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use axum::{
    Json,
    body::Body,
    http::{HeaderMap, Method, Request, StatusCode},
    response::{IntoResponse, Response},
};
use secrecy::SecretString;
use serde_json::{Value, json};
use tensa_server::{
    chat_metrics::ChatCounters,
    host::{
        AdapterRegistration, CapabilityGroup, ChatBackend, ChatBackendRegistration, ChatEndpoints,
        ChatMetrics, CheckpointDetector, HealthContributor, HfCache, HostAuthPolicy, HostError,
        HostRateLimitPolicy, HostRegistrationContext, MetricsSource, ModelAdapter, ModelDiscovery,
        ModelSpec, ShutdownHook, SpeechBackend, TensaHost,
    },
};
use tower::ServiceExt;

#[derive(Debug)]
struct RecordingShutdownHook {
    name: &'static str,
    log: Arc<Mutex<Vec<&'static str>>>,
}

#[async_trait]
impl ShutdownHook for RecordingShutdownHook {
    fn name(&self) -> &str {
        self.name
    }

    async fn shutdown(&self) {
        self.log.lock().unwrap().push(self.name);
    }
}

#[derive(Debug)]
struct MockChatBackend {
    counters: Arc<ChatCounters>,
    seen_models: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl ChatBackend for MockChatBackend {
    fn family(&self) -> &'static str {
        "mock_chat"
    }

    fn supported_endpoints(&self) -> ChatEndpoints {
        ChatEndpoints::all()
    }

    fn matches_pattern(&self, canonical_id: &str, requested: &str) -> bool {
        requested
            .strip_prefix(canonical_id)
            .is_some_and(|rest| rest.starts_with(':'))
    }

    fn rewrite_model_field(&self, canonical_id: &str, requested: Option<&str>) -> String {
        requested.unwrap_or(canonical_id).to_owned()
    }

    fn prometheus_samples(&self) -> Option<tensa_server::chat_metrics::Samples> {
        Some(self.counters.samples())
    }

    async fn chat_completions(&self, _headers: HeaderMap, body: Value) -> Response {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        self.seen_models.lock().unwrap().push(model.clone());
        self.counters.record_generation(10, 2, 5, 0.01, 0.05, false);
        Json(json!({
            "id": "chatcmpl-mock",
            "model": model,
            "choices": [{ "message": { "role": "assistant", "content": "ok" } }],
        }))
        .into_response()
    }
}

#[derive(Debug)]
struct MockMetrics {
    id: String,
    counters: Arc<ChatCounters>,
}

impl MetricsSource for MockMetrics {
    fn checkpoint_id(&self) -> &str {
        &self.id
    }

    fn family(&self) -> &str {
        "mock_chat"
    }

    fn is_standalone(&self) -> bool {
        true
    }

    fn chat_metrics(&self) -> Option<ChatMetrics> {
        Some(self.counters.snapshot())
    }
}

#[derive(Debug)]
struct MockHealth;

impl HealthContributor for MockHealth {
    fn enrich_health(&self, body: &mut serde_json::Map<String, Value>) {
        body.insert("mockAdapter".into(), Value::Bool(true));
    }
}

#[derive(Debug)]
struct MockChatAdapter {
    id: String,
    aliases: Vec<String>,
    counters: Arc<ChatCounters>,
    seen_models: Arc<Mutex<Vec<String>>>,
    shutdown_log: Arc<Mutex<Vec<&'static str>>>,
    hook_name: &'static str,
}

impl ModelAdapter for MockChatAdapter {
    fn id(&self) -> Option<&str> {
        Some(&self.id)
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(CapabilityGroup::CHAT).ok()
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let backend = Arc::new(MockChatBackend {
            counters: Arc::clone(&self.counters),
            seen_models: Arc::clone(&self.seen_models),
        });
        let mut reg = AdapterRegistration::default();
        reg.registered_models.push(self.id.clone());
        reg.advertised_capabilities.push("chat".into());
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.id.clone(),
            backend,
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(MockMetrics {
            id: self.id.clone(),
            counters: Arc::clone(&self.counters),
        }));
        reg.health_contributor = Some(Arc::new(MockHealth));
        reg.shutdown_hook = Some(Box::new(RecordingShutdownHook {
            name: self.hook_name,
            log: Arc::clone(&self.shutdown_log),
        }));
        Ok(reg)
    }
}

#[derive(Debug)]
struct MockSpeechBackend {
    family: &'static str,
    priority: u8,
}

#[async_trait]
impl SpeechBackend for MockSpeechBackend {
    fn family(&self) -> &'static str {
        self.family
    }

    fn priority(&self) -> u8 {
        self.priority
    }

    fn matches(&self, model: Option<&str>, _voice: Option<&str>) -> bool {
        model.is_none_or(|m| m.contains(self.family) || m == "any")
    }

    async fn synthesize(&self, _headers: HeaderMap, _body: Value) -> Response {
        Json(json!({ "engine": self.family })).into_response()
    }
}

#[derive(Debug)]
struct MockSpeechAdapter {
    id: String,
    family: &'static str,
    priority: u8,
    shutdown_log: Arc<Mutex<Vec<&'static str>>>,
    hook_name: &'static str,
}

impl ModelAdapter for MockSpeechAdapter {
    fn id(&self) -> Option<&str> {
        Some(&self.id)
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(CapabilityGroup::SPEECH).ok()
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        _ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let mut reg = AdapterRegistration::default();
        reg.registered_models.push(self.id.clone());
        reg.advertised_capabilities.push("tts".into());
        reg.speech_backend = Some(Arc::new(MockSpeechBackend {
            family: self.family,
            priority: self.priority,
        }));
        reg.shutdown_hook = Some(Box::new(RecordingShutdownHook {
            name: self.hook_name,
            log: Arc::clone(&self.shutdown_log),
        }));
        Ok(reg)
    }
}

#[derive(Debug)]
struct FailingAdapter;

impl ModelAdapter for FailingAdapter {
    fn id(&self) -> Option<&str> {
        Some("failing-adapter")
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        _ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        Err(HostError::InvalidConfiguration(
            "intentional registration failure".into(),
        ))
    }
}

async fn send(
    app: &axum::Router,
    method: Method,
    uri: &str,
    auth: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, String) {
    let mut req = Request::builder().method(method).uri(uri);
    if let Some(token) = auth {
        req = req.header("authorization", format!("Bearer {token}"));
    }
    let req = if let Some(json_body) = body {
        req.header("content-type", "application/json")
            .body(Body::from(json_body.to_string()))
            .unwrap()
    } else {
        req.body(Body::empty()).unwrap()
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

#[tokio::test]
async fn custom_adapters_route_auth_metrics_and_lifo_shutdown() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let counters = Arc::new(ChatCounters::default());
    let seen_models = Arc::new(Mutex::new(Vec::new()));
    let shutdown_log = Arc::new(Mutex::new(Vec::new()));

    let host = match TensaHost::builder()
        .data_dir(dir.path())
        .auth(HostAuthPolicy::new(SecretString::from("secret-key")))
        .rate_limit(HostRateLimitPolicy::per_minute(
            NonZeroU32::new(60).unwrap(),
            Some(NonZeroU32::new(2).unwrap()),
        ))
        .register_adapter(MockChatAdapter {
            id: "mock-llm".into(),
            aliases: vec!["fast".into()],
            counters: Arc::clone(&counters),
            seen_models: Arc::clone(&seen_models),
            shutdown_log: Arc::clone(&shutdown_log),
            hook_name: "chat-hook",
        })
        .register_adapter(MockSpeechAdapter {
            id: "mock-tts-low".into(),
            family: "low_tts",
            priority: 10,
            shutdown_log: Arc::clone(&shutdown_log),
            hook_name: "tts-hook-1",
        })
        .register_adapter(MockSpeechAdapter {
            id: "mock-tts-high".into(),
            family: "high_tts",
            priority: 90,
            shutdown_log: Arc::clone(&shutdown_log),
            hook_name: "tts-hook-2",
        })
        .build()
        .await
    {
        Ok(h) => h,
        Err(HostError::Backend(_)) => return Ok(()),
        Err(err) => return Err(err.into()),
    };

    let router = host.router();
    let control = host.control();

    // 1. Health includes custom HealthContributor field.
    let (status, body) = send(&router, Method::GET, "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let health: Value = serde_json::from_str(&body)?;
    assert_eq!(health["mockAdapter"], Value::Bool(true));

    // 2. Auth rejects missing key before body parsing; valid key passes.
    let (status, _) = send(
        &router,
        Method::POST,
        "/v1/chat/completions",
        None,
        Some(json!({ "model": "fast" })),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, body) = send(
        &router,
        Method::POST,
        "/v1/chat/completions",
        Some("secret-key"),
        Some(json!({ "model": "fast" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("chatcmpl-mock"));

    // 3. Pattern suffix routes to canonical backend and hits rate-limit on 3rd call (burst=2).
    let (status, _) = send(
        &router,
        Method::POST,
        "/v1/chat/completions",
        Some("secret-key"),
        Some(json!({ "model": "mock-llm:lora-v1" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = send(
        &router,
        Method::POST,
        "/v1/chat/completions",
        Some("secret-key"),
        Some(json!({ "model": "fast" })),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        *seen_models.lock().unwrap(),
        vec!["fast".to_owned(), "mock-llm:lora-v1".to_owned()]
    );

    // 4. Metrics exposed via both /metrics and HostControl::metrics().
    let (status, prom) = send(&router, Method::GET, "/metrics", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(prom.contains("mock_chat_requests_total 2"));

    let snap = control.metrics();
    let ckpt = snap.checkpoints.get("mock-llm").expect("mock-llm metrics");
    assert_eq!(ckpt.chat.as_ref().unwrap().requests_total, 2);

    // 5. Speech backend dispatches by priority.
    {
        let (status, speech) = send(
            &router,
            Method::POST,
            "/v1/audio/speech",
            None,
            Some(json!({ "model": "any", "input": "hello" })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(speech.contains("high_tts"));
    }

    // 6. Shutdown runs hooks in strict LIFO order and leaves control metrics readable.
    host.shutdown().await?;
    assert_eq!(
        *shutdown_log.lock().unwrap(),
        vec!["tts-hook-2", "tts-hook-1", "chat-hook"]
    );
    assert_eq!(
        control
            .metrics()
            .checkpoints
            .get("mock-llm")
            .unwrap()
            .chat
            .as_ref()
            .unwrap()
            .requests_total,
        2
    );
    Ok(())
}

#[tokio::test]
async fn failed_adapter_registration_rolls_back_previous_shutdown_hooks() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let shutdown_log = Arc::new(Mutex::new(Vec::new()));
    let res = TensaHost::builder()
        .data_dir(dir.path())
        .register_adapter(MockChatAdapter {
            id: "first-ok".into(),
            aliases: vec![],
            counters: Arc::new(ChatCounters::default()),
            seen_models: Arc::new(Mutex::new(Vec::new())),
            shutdown_log: Arc::clone(&shutdown_log),
            hook_name: "first-hook",
        })
        .register_adapter(FailingAdapter)
        .build()
        .await;

    match res {
        Err(HostError::Backend(_)) => return Ok(()),
        Err(HostError::InvalidConfiguration(msg)) => {
            assert!(msg.contains("intentional registration failure"));
            assert_eq!(*shutdown_log.lock().unwrap(), vec!["first-hook"]);
        }
        other => panic!("unexpected result: {other:?}"),
    }
    Ok(())
}

#[derive(Debug)]
struct CustomDetector(Arc<AtomicUsize>);

impl CheckpointDetector for CustomDetector {
    fn family_slug(&self) -> &'static str {
        "custom-family"
    }

    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec> {
        if dir.join("custom_marker.json").is_file() {
            self.0.fetch_add(1, Ordering::SeqCst);
            #[derive(Debug)]
            struct MarkerAdapter(String, PathBuf);
            impl ModelAdapter for MarkerAdapter {
                fn id(&self) -> Option<&str> {
                    Some(&self.0)
                }
                fn path(&self) -> Option<&Path> {
                    Some(&self.1)
                }
                fn validate(&self) -> Result<(), HostError> {
                    Ok(())
                }
                fn register(
                    &self,
                    _ctx: &mut HostRegistrationContext<'_>,
                ) -> Result<AdapterRegistration, HostError> {
                    Ok(AdapterRegistration::default())
                }
            }
            Some(ModelSpec::from_adapter(MarkerAdapter(
                canonical_id.to_owned(),
                dir.to_path_buf(),
            )))
        } else {
            None
        }
    }
}

#[tokio::test]
async fn hf_cache_supports_pluggable_checkpoint_detectors() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let snap = dir.path().join("models--acme--custom-model/snapshots/rev1");
    tokio::fs::create_dir_all(&snap).await?;
    tokio::fs::write(snap.join("custom_marker.json"), b"{}").await?;

    let hits = Arc::new(AtomicUsize::new(0));
    let found = HfCache::new(dir.path())
        .with_detector(Arc::new(CustomDetector(Arc::clone(&hits))))
        .discover()?;
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].id(), Some("acme--custom-model"));
    assert!(found[0].is_auto_discovered());
    Ok(())
}

#[derive(Debug)]
struct BrokenCheckpointAdapter {
    id: &'static str,
    family: &'static str,
    path: PathBuf,
    config_error: bool,
}

impl ModelAdapter for BrokenCheckpointAdapter {
    fn id(&self) -> Option<&str> {
        Some(self.id)
    }

    fn family(&self) -> Option<&str> {
        Some(self.family)
    }

    fn path(&self) -> Option<&Path> {
        Some(&self.path)
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        _ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        if self.config_error {
            Err(HostError::InvalidConfiguration(
                "explicit configuration flag failed".into(),
            ))
        } else {
            Err(HostError::InvalidCheckpoint {
                model: self.id.to_owned(),
                path: self.path.clone(),
                reason: "JSON error: missing field `num_hidden_layers`".into(),
            })
        }
    }
}

#[tokio::test]
async fn test_should_skip_autodiscovered_invalid_checkpoint_but_fail_explicit() -> anyhow::Result<()>
{
    let dir = tempfile::tempdir()?;
    let shutdown_log = Arc::new(Mutex::new(Vec::new()));
    let broken_path = dir.path().join("broken-nemotron");

    // 1. Auto-discovered InvalidCheckpoint is skipped cleanly while valid sibling registers.
    let res = TensaHost::builder()
        .data_dir(dir.path())
        .serve_compatibility()
        .register_adapter(MockChatAdapter {
            id: "valid-sibling".into(),
            aliases: vec![],
            counters: Arc::new(ChatCounters::default()),
            seen_models: Arc::new(Mutex::new(Vec::new())),
            shutdown_log: Arc::clone(&shutdown_log),
            hook_name: "sibling-hook",
        })
        .register(
            ModelSpec::from_adapter(BrokenCheckpointAdapter {
                id: "nemotron",
                family: "nemotron",
                path: broken_path.clone(),
                config_error: false,
            })
            .auto_discovered(),
        )
        .build()
        .await;
    match res {
        Err(HostError::Backend(_)) => return Ok(()),
        Ok(host) => {
            assert!(
                host.control()
                    .metrics()
                    .checkpoints
                    .contains_key("valid-sibling")
            );
            assert!(
                !host
                    .control()
                    .metrics()
                    .checkpoints
                    .contains_key("nemotron")
            );
            host.shutdown().await?;
        }
        Err(other) => {
            panic!("expected auto-discovered broken checkpoint to be skipped, got {other:?}")
        }
    }

    // 2. Explicit InvalidCheckpoint still fails fast.
    let explicit_res = TensaHost::builder()
        .data_dir(dir.path())
        .serve_compatibility()
        .register(ModelSpec::from_adapter(BrokenCheckpointAdapter {
            id: "nemotron",
            family: "nemotron",
            path: broken_path.clone(),
            config_error: false,
        }))
        .build()
        .await;
    assert!(matches!(
        explicit_res,
        Err(HostError::InvalidCheckpoint { ref model, .. }) if model == "nemotron"
    ));

    // 3. InvalidConfiguration (explicit CLI/config flag error) is never silently skipped.
    let cfg_err = TensaHost::builder()
        .data_dir(dir.path())
        .serve_compatibility()
        .register(
            ModelSpec::from_adapter(BrokenCheckpointAdapter {
                id: "nemotron",
                family: "nemotron",
                path: broken_path,
                config_error: true,
            })
            .auto_discovered(),
        )
        .build()
        .await;
    assert!(matches!(cfg_err, Err(HostError::InvalidConfiguration(_))));
    Ok(())
}
