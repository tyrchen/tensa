//! Embedded host routing through real Axum handlers and lazy runtime slots.
#![forbid(unsafe_code)]
#![cfg(all(
    feature = "qwen4",
    feature = "gemma4",
    any(target_os = "macos", feature = "cuda")
))]

mod common;

use std::{collections::BTreeSet, path::Path};

use anyhow::{Context, Result};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::open_backend_or_skip;
use serde_json::{Value, json};
use tensa_server::host::{Backend, Conversations, HostError, RuntimeEvent, TensaHost};
use tensa_server_builtins::{Gemma4, Qwen4};
use tower::ServiceExt;

const ENDPOINTS: [&str; 5] = [
    "chat/completions",
    "completions",
    "responses",
    "messages",
    "messages/count_tokens",
];
const CONFIG: &str = r#"{"model_type":"gemma4","text_config":{"hidden_size":2560,
    "intermediate_size":10240,"num_hidden_layers":2,"num_attention_heads":8,
    "num_key_value_heads":2,"layer_types":["sliding_attention","full_attention"]}}"#;

async fn fixtures(root: &Path) -> Result<()> {
    tokio::fs::write(root.join("config.json"), CONFIG).await?;
    tokio::fs::write(root.join("tokenizer.json"), r#"{"version":"1.0","pre_tokenizer":{"type":"Whitespace"},"model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#).await?;
    // The loader deliberately stops after admission. Its ModelLoading event
    // identifies the actual slot selected by each protocol, without real weights.
    tokio::fs::write(root.join("model.safetensors"), []).await?;
    tokio::fs::write(root.join("long.jinja"), "one two three four five six seven").await?;
    tokio::fs::write(root.join("short.jinja"), "one two").await?;
    Ok(())
}

async fn mixed(root: &Path, backend: Backend) -> Result<TensaHost> {
    fixtures(root).await?;
    Ok(TensaHost::builder()
        .backend(backend)
        .data_dir(root)
        .conversations(Conversations::InMemory)
        .register(
            Qwen4::new("qa", root)
                .alias("claude-special")
                .alias("qwen4-reasoner")
                .chat_template(root.join("short.jinja")),
        )
        .register(Gemma4::new("ga", root).alias("fast"))
        .register(
            Qwen4::new("qb", root)
                .alias("balanced")
                .chat_template(root.join("long.jinja")),
        )
        .register(Gemma4::new("gb", root).alias("vision"))
        .default_chat_model("qa")
        .primary_qwen("qb")
        .memory_budget_bytes(128 << 30)
        .build()
        .await?)
}

async fn get(host: &TensaHost, path: &str) -> Result<String> {
    let res = host
        .router()
        .oneshot(Request::get(path).body(Body::empty())?)
        .await?;
    assert_eq!(res.status(), StatusCode::OK, "{path}");
    Ok(String::from_utf8(
        to_bytes(res.into_body(), 1 << 20).await?.to_vec(),
    )?)
}

async fn post(host: &TensaHost, route: &str, body: Value) -> Result<(StatusCode, Value)> {
    let res = host
        .router()
        .oneshot(
            Request::post(format!("/v1/{route}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))?,
        )
        .await?;
    let status = res.status();
    let bytes = to_bytes(res.into_body(), 1 << 20).await?;
    Ok((
        status,
        serde_json::from_slice(&bytes)
            .with_context(|| String::from_utf8_lossy(&bytes).into_owned())?,
    ))
}

fn payload(route: &str, model: &str) -> Value {
    match route {
        "completions" => json!({"model":model,"prompt":"hello"}),
        "responses" => json!({"model":model,"input":"hello"}),
        _ => json!({"model":model,"max_tokens":4,"messages":[{"role":"user","content":"hello"}]}),
    }
}

#[tokio::test]
async fn mixed_catalog_selects_the_concrete_checkpoint_on_every_protocol() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let host = mixed(dir.path(), backend).await?;
    assert_eq!(host.capabilities(), ["chat"]);
    assert_eq!(host.control().models().len(), 4);
    for route in ENDPOINTS {
        for (model, target) in [
            ("qa", "qa"),
            ("qb", "qb"),
            ("ga", "ga"),
            ("gb", "gb"),
            ("fast", "ga"),
            ("vision", "gb"),
            ("balanced", "qb"),
            ("claude-special", "qa"),
            ("qwen4-reasoner[1m]", "qa"),
            ("claude-haiku-4-5", "qb"),
        ] {
            let mut rx = host.control().subscribe();
            let (status, body) = post(&host, route, payload(route, model)).await?;
            if route == "messages/count_tokens" && target.starts_with('q') {
                assert_eq!(status, StatusCode::OK, "{model} {body}");
                assert_eq!(body["input_tokens"], if target == "qa" { 2 } else { 7 });
            } else {
                assert_eq!(
                    status,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "{route} {model} {body}"
                );
                let event = rx.try_recv()?;
                assert!(
                    matches!(&event, RuntimeEvent::ModelLoading {model_id,..} if model_id == target),
                    "{route} {model} {event:?}"
                );
            }
        }
        assert_eq!(
            post(&host, route, payload(route, "absent")).await?.0,
            StatusCode::NOT_FOUND
        );
    }
    let route = "messages/count_tokens";
    let mut request = payload(route, "  ");
    assert_eq!(
        post(&host, route, request.clone()).await?.1["input_tokens"],
        2
    );
    request.as_object_mut().context("payload")?.remove("model");
    let (a, b) = tokio::try_join!(
        post(&host, route, request),
        post(&host, route, payload(route, "qb"))
    )?;
    assert_eq!(
        (a.1["input_tokens"].as_u64(), b.1["input_tokens"].as_u64()),
        (Some(2), Some(7))
    );
    assert!(get(&host, "/v1/users").await?.contains("persistent"));
    let mut rx = host.control().subscribe();
    let (status, _) = post(
        &host,
        "state/snapshot",
        json!({"prompt":"hello","model":"qa"}),
    )
    .await?;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(matches!(rx.try_recv()?, RuntimeEvent::ModelLoading {model_id,..} if model_id == "qb"));
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn discovery_and_metrics_refer_to_canonical_slots_once() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let host = mixed(dir.path(), backend).await?;
    let cards: Value = serde_json::from_str(&get(&host, "/v1/models").await?)?;
    let data = cards["data"].as_array().context("models")?;
    let mut names = BTreeSet::new();
    for card in data {
        let id = card["id"].as_str().context("id")?;
        assert!(names.insert(id));
        let detail: Value = serde_json::from_str(&get(&host, &format!("/v1/models/{id}")).await?)?;
        assert_eq!(card, &detail);
        let expected = match id {
            "fast" => "ga",
            "vision" => "gb",
            "claude-special" | "qwen4-reasoner" => "qa",
            "balanced" | "qwen4-instant" | "qwen4-35b-a3b" => "qb",
            _ => id,
        };
        assert_eq!(card["tensa"]["descriptor"]["id"], expected);
        if id == "qwen4-reasoner" {
            assert_eq!(card["reasoning_effort"], "high");
        }
        if id == "qwen4-instant" {
            assert_eq!(card["reasoning_effort"], "off");
        }
    }
    assert_eq!(names.len(), 11);
    let implicit: Value = serde_json::from_str(&get(&host, "/v1/models/claude-haiku-4-5").await?)?;
    assert_eq!(implicit["tensa"]["descriptor"]["id"], "qb");
    assert_eq!(implicit["reasoning_effort"], "off");
    let missing = host
        .router()
        .oneshot(Request::get("/v1/models/absent").body(Body::empty())?)
        .await?;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    let health: Value = serde_json::from_str(&get(&host, "/health").await?)?;
    assert_eq!(health["models"], json!(names));
    let snapshot = host.control().metrics();
    assert_eq!(snapshot.checkpoints.len(), 4);
    let metrics = get(&host, "/metrics").await?;
    let mut types = BTreeSet::new();
    let mut series = BTreeSet::new();
    for line in metrics.lines() {
        if let Some(meta) = line.strip_prefix("# TYPE ") {
            let (key, kind) = meta.split_once(' ').context("metadata")?;
            assert!(types.insert(key) && matches!(kind, "counter" | "gauge"));
        } else {
            let (key, value) = line.rsplit_once(' ').context("series")?;
            assert!(series.insert(key) && value.parse::<f64>()?.is_finite());
            assert!(types.contains(key.split('{').next().context("name")?));
        }
    }
    for (family, id) in [
        ("qwen4", "qa"),
        ("qwen4", "qb"),
        ("gemma4", "ga"),
        ("gemma4", "gb"),
    ] {
        let row = &snapshot.checkpoints[id];
        assert_eq!(row.family, family);
        assert_eq!(row.runtime.as_ref().context("runtime")?.descriptor.id, id);
        let chat = row.chat.as_ref().context("chat")?;
        assert_eq!(chat.requests_total, 0);
        assert_eq!(chat.in_flight_requests, 0);
        assert_eq!(chat.decode_tokens_per_second, 0.0);
        for key in ["requests_total", "decode_tok_per_sec", "active_gpu_bytes"] {
            assert!(series.contains(
                format!("{family}_{key}{{model=\"{id}\",family=\"{family}\"}}").as_str()
            ));
        }
        assert!(series.contains(format!("tensa_{family}_requests_total").as_str()));
        assert!(!series.contains(format!("tensa_{family}_active_gpu_bytes").as_str()));
        assert!(!series.contains(format!("tensa_{family}_decode_tok_per_sec").as_str()));
    }
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn guard_rejects_conflicts_and_runs_before_the_body_is_polled() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixtures(root).await?;
    let config = root.join("guard.yaml");
    tokio::fs::write(
        &config,
        "apiKey: private\nrateLimitRpm: 1\nrateLimitBurst: 1\n",
    )
    .await?;
    let builder = || {
        TensaHost::builder()
            .backend(backend.clone())
            .data_dir(root)
            .register(Qwen4::new("qa", root).config(&config))
            .register(Gemma4::new("ga", root))
            .default_chat_model("ga")
    };
    for other in [
        "apiKey: different\nrateLimitRpm: 1\nrateLimitBurst: 1\n",
        "apiKey: private\n",
    ] {
        let path = root.join("other.yaml");
        tokio::fs::write(&path, other).await?;
        assert!(matches!(
            builder()
                .register(Qwen4::new("qb", root).config(path))
                .build()
                .await,
            Err(HostError::InvalidConfiguration(_))
        ));
    }
    let host = builder()
        .register(Qwen4::new("qb", root).config(config.clone()))
        .build()
        .await?;
    for auth in [false, true] {
        if auth {
            let req = Request::post("/v1/messages/count_tokens")
                .header("x-api-key", "private")
                .header("content-type", "application/json")
                .body(Body::from(
                    payload("messages/count_tokens", "qb").to_string(),
                ))?;
            assert_eq!(host.router().oneshot(req).await?.status(), StatusCode::OK);
        }
        for route in ENDPOINTS {
            let mut req =
                Request::post(format!("/v1/{route}")).header("content-type", "application/json");
            if auth {
                req = req.header("x-api-key", "private");
            }
            let pending = futures_util::stream::pending::<Result<String, std::io::Error>>();
            let res = tokio::time::timeout(
                std::time::Duration::from_secs(1),
                host.router().oneshot(req.body(Body::from_stream(pending))?),
            )
            .await??;
            assert_eq!(
                res.status(),
                if auth {
                    StatusCode::TOO_MANY_REQUESTS
                } else {
                    StatusCode::UNAUTHORIZED
                }
            );
        }
    }
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn reject_collisions_and_invalid_primaries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixtures(root).await?;
    for conflict in ["ga", "fast"] {
        let result = TensaHost::builder()
            .data_dir(root)
            .register(Gemma4::new("ga", root).alias("fast"))
            .register(Qwen4::new("qa", root).alias(conflict))
            .default_chat_model("qa")
            .build()
            .await;
        assert!(matches!(result, Err(HostError::AliasConflict(name)) if name == conflict));
    }
    let result = TensaHost::builder()
        .register(Gemma4::new("ga", root))
        .primary_qwen("ga")
        .build()
        .await;
    assert!(matches!(result, Err(HostError::UnknownModel(id)) if id == "ga"));
    Ok(())
}

#[tokio::test]
async fn test_should_reject_aliases_shared_by_qwen_configs() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixtures(root).await?;
    let yaml = root.join("aliases.yaml");
    tokio::fs::write(
        &yaml,
        r#"aliases:
  deep:
    description: Deep
    reasoningEffort: high
    defaultTemperature: 0.6
    defaultTopP: 0.9
    defaultMaxTokens: 128
    allowEffortOverride: true
"#,
    )
    .await?;
    let result = TensaHost::builder()
        .backend(backend)
        .data_dir(root)
        .register(Qwen4::new("qa", root).config(&yaml))
        .register(Qwen4::new("qb", root).config(&yaml))
        .default_chat_model("qa")
        .build()
        .await;
    assert!(matches!(result, Err(HostError::AliasConflict(name)) if name == "deep"));
    Ok(())
}

#[tokio::test]
async fn prometheus_escapes_checkpoint_ids() -> Result<()> {
    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixtures(root).await?;
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(root)
        .register(Gemma4::new("ga", root))
        .register(Gemma4::new("b\"\\c", root))
        .default_chat_model("ga")
        .build()
        .await?;
    let snapshot = host.control().metrics();
    assert_eq!(snapshot.checkpoints.len(), 2);
    assert!(snapshot.checkpoints.contains_key(r#"b"\c"#));
    let metrics = get(&host, "/metrics").await?;
    assert!(metrics.contains(r#"gemma4_requests_total{model="b\"\\c",family="gemma4"} 0"#));
    host.shutdown().await?;
    Ok(())
}

#[cfg(all(
    feature = "embed",
    feature = "decide",
    feature = "realtime",
    feature = "asr"
))]
#[tokio::test]
async fn repeated_capabilities_share_routes_and_use_selected_slots() -> Result<()> {
    use tensa_server_builtins::{
        CohereAsr, EmbeddingGemma2, FishAtd, FishThinker, Realtime, StrandsDecider, VoxCpm,
    };

    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fixtures(root).await?;
    tokio::fs::write(root.join("decision_config.json"), "{}").await?;
    tokio::fs::write(root.join("readout.safetensors"), []).await?;
    let mut builder = TensaHost::builder()
        .backend(backend)
        .data_dir(root)
        .memory_budget_bytes(128 << 30);
    for suffix in ["a", "b"] {
        builder = builder
            .register(
                EmbeddingGemma2::new(format!("embed-{suffix}"), root).alias(format!("e-{suffix}")),
            )
            .register(
                StrandsDecider::new(format!("decider-{suffix}"), root).alias(format!("d-{suffix}")),
            )
            .register(FishAtd::new(format!("atd-{suffix}"), root))
            .register(FishThinker::new(format!("thinker-{suffix}"), root))
            .register(VoxCpm::new(format!("tts-{suffix}"), root))
            .register(CohereAsr::new(format!("asr-{suffix}"), root));
    }
    let host = builder
        .register(Realtime::new("atd-a", "thinker-b", "tts-a"))
        .build()
        .await?;
    assert_eq!(host.control().models().len(), 12);
    for (route, body, id) in [
        ("embeddings", json!({"input":"hi"}), "embed-a"),
        ("embeddings", json!({"input":"hi","model":"e-b"}), "embed-b"),
        ("decide", json!({"questions":{}}), "decider-a"),
        ("decide", json!({"questions":{},"model":"d-b"}), "decider-b"),
        ("realtime/chat", json!({"messages":[]}), "thinker-b"),
    ] {
        let mut rx = host.control().subscribe();
        let (status, body) = post(&host, route, body).await?;
        assert!(status.is_server_error(), "{route} {status} {body}");
        assert!(
            matches!(rx.try_recv()?,RuntimeEvent::ModelLoading {model_id,..} if model_id == id)
        );
    }
    host.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn test_should_read_live_counters_only_for_the_selected_checkpoint() -> Result<()> {
    use tensa_server::host::extension::{CapabilityPlugin, PluginContext, PluginRegistration};

    #[derive(Debug)]
    struct Probe;

    impl CapabilityPlugin for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }

        fn register(
            &self,
            ctx: &mut PluginContext<'_>,
        ) -> Result<Option<PluginRegistration>, String> {
            // Built-ins register before plugins. Only the last Gemma's state is attached here.
            let gemma = ctx
                .server_state
                .extension::<tensa_server_builtins::gemma4::Gemma4AppState>()
                .ok_or("missing gemma")?;
            let metrics = gemma.metrics.clone();
            let route = axum::routing::get(move || async move {
                metrics.record_failure();
                "ok"
            });
            Ok(Some(PluginRegistration {
                root_router: Some(axum::Router::new().route("/probe", route)),
                ..Default::default()
            }))
        }
    }

    let Some(backend) = open_backend_or_skip()? else {
        return Ok(());
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    fixtures(root).await?;
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(root)
        .register(Gemma4::new("first", root))
        .register(Gemma4::new("second", root))
        .default_chat_model("first")
        .plugin(Box::new(Probe))
        .build()
        .await?;
    let control = host.control();
    let before = control.metrics();
    get(&host, "/probe").await?;
    let after = control.metrics();
    assert_eq!(
        before.checkpoints["second"]
            .chat
            .as_ref()
            .context("before")?
            .requests_total,
        0
    );
    assert_eq!(
        after.checkpoints["first"]
            .chat
            .as_ref()
            .context("first")?
            .requests_total,
        0
    );
    assert_eq!(
        after.checkpoints["second"]
            .chat
            .as_ref()
            .context("second")?
            .requests_failed_total,
        1
    );
    assert!(
        get(&host, "/metrics")
            .await?
            .contains(r#"gemma4_requests_failed_total{model="second",family="gemma4"} 1"#)
    );
    host.shutdown().await?;
    Ok(())
}
