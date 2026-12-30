//! Built-in Qwen4 / Gemma4 host integration tests migrated from `crates/server/tests/host.rs`.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use anyhow::Result;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::Value;
use tensa_server::host::{Conversations, HostError, ModelSpec, TensaHost};
use tensa_server_builtins::{CohereAsr, Gemma4, Inkling2, Nemotron, Qwen4};
use tower::ServiceExt;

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

#[cfg(feature = "gemma4")]
#[tokio::test]
async fn reject_duplicate_ids_before_checkpoint_io() {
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
    let Some(backend) = common::open_backend_or_skip()? else {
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

#[cfg(all(
    feature = "qwen4",
    feature = "nemotron",
    feature = "gemma4",
    feature = "inkling2"
))]
async fn write_synthetic_checkpoint(
    dir: &std::path::Path,
    config_json: &str,
    write_weights: bool,
) -> Result<()> {
    tokio::fs::create_dir_all(dir).await?;
    tokio::fs::write(dir.join("config.json"), config_json).await?;
    tokio::fs::write(
        dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#,
    )
    .await?;
    if write_weights {
        tokio::fs::write(dir.join("model.safetensors"), b"synthetic").await?;
    }
    Ok(())
}

#[cfg(all(
    feature = "qwen4",
    feature = "nemotron",
    feature = "gemma4",
    feature = "inkling2",
    feature = "asr"
))]
#[tokio::test]
async fn test_should_skip_corrupt_autodiscovered_nemotron_and_sibling_checkpoints() -> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();

    let valid_qwen = root.join("qwen4-valid");
    write_synthetic_checkpoint(&valid_qwen, "{}", true).await?;

    // Exact Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-ModelOpt failure mode: missing
    // `num_hidden_layers`.
    let bad_nemotron = root.join("nemotron-missing-layers");
    write_synthetic_checkpoint(
        &bad_nemotron,
        r#"{"model_type":"nemotron_h","vocab_size":1024,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2}"#,
        true,
    )
    .await?;

    // Sibling family 1: Gemma4 with malformed JSON config.
    let bad_gemma = root.join("gemma4-corrupt");
    write_synthetic_checkpoint(&bad_gemma, "{not-valid-json", true).await?;

    // Sibling family 2: Inkling2 with missing required config fields.
    let bad_inkling = root.join("inkling2-incompatible");
    write_synthetic_checkpoint(&bad_inkling, r#"{"model_type":"inkling2_loop"}"#, true).await?;

    // Sibling family 3: incomplete CohereAsr snapshot missing model weights (caught by validate).
    let incomplete_asr = root.join("asr-incomplete");
    write_synthetic_checkpoint(&incomplete_asr, "{}", false).await?;

    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(root.join("data"))
        .serve_compatibility()
        .register(Qwen4::new("qwen4-35b-a3b", &valid_qwen))
        .register(ModelSpec::from(Nemotron::new("nemotron", &bad_nemotron)).auto_discovered())
        .register(ModelSpec::from(Gemma4::new("gemma4", &bad_gemma)).auto_discovered())
        .register(ModelSpec::from(Inkling2::new("inkling2", &bad_inkling)).auto_discovered())
        .register(ModelSpec::from(CohereAsr::new("asr", &incomplete_asr)).auto_discovered())
        .build()
        .await?;

    let registered: Vec<String> = host
        .control()
        .models()
        .into_iter()
        .map(|m| m.descriptor.id)
        .collect();
    assert_eq!(registered, vec!["qwen4-35b-a3b"]);
    host.shutdown().await?;
    Ok(())
}

#[cfg(all(
    feature = "qwen4",
    feature = "nemotron",
    feature = "gemma4",
    feature = "inkling2"
))]
#[tokio::test]
async fn test_should_fail_fast_on_explicit_invalid_nemotron_gemma4_and_inkling2() -> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let root = dir.path();

    let bad_nemotron = root.join("nemotron-missing-layers");
    write_synthetic_checkpoint(
        &bad_nemotron,
        r#"{"model_type":"nemotron_h","vocab_size":1024,"hidden_size":256,"num_attention_heads":4,"num_key_value_heads":2}"#,
        true,
    )
    .await?;
    let res = TensaHost::builder()
        .backend(backend.clone())
        .data_dir(root.join("data-nemotron"))
        .serve_compatibility()
        .register(Nemotron::new("nemotron", &bad_nemotron))
        .build()
        .await;
    assert!(
        matches!(
            res,
            Err(HostError::InvalidCheckpoint { ref model, ref reason, .. })
                if model == "nemotron" && reason.contains("num_hidden_layers")
        ),
        "expected explicit nemotron checkpoint error, got {res:?}"
    );

    let bad_gemma = root.join("gemma4-corrupt");
    write_synthetic_checkpoint(&bad_gemma, "{not-valid-json", true).await?;
    let res = TensaHost::builder()
        .backend(backend.clone())
        .data_dir(root.join("data-gemma"))
        .serve_compatibility()
        .register(Gemma4::new("gemma4", &bad_gemma))
        .build()
        .await;
    assert!(
        matches!(res, Err(HostError::InvalidCheckpoint { ref model, .. }) if model == "gemma4"),
        "expected explicit gemma4 checkpoint error, got {res:?}"
    );

    let bad_inkling = root.join("inkling2-incompatible");
    write_synthetic_checkpoint(&bad_inkling, r#"{"model_type":"inkling2_loop"}"#, true).await?;
    let res = TensaHost::builder()
        .backend(backend)
        .data_dir(root.join("data-inkling"))
        .serve_compatibility()
        .register(Inkling2::new("inkling2", &bad_inkling))
        .build()
        .await;
    assert!(
        matches!(res, Err(HostError::InvalidCheckpoint { ref model, .. }) if model == "inkling2"),
        "expected explicit inkling2 checkpoint error, got {res:?}"
    );
    Ok(())
}

#[cfg(feature = "train")]
#[tokio::test]
async fn test_should_advertise_train_capability_in_serve_compatibility_mode() -> Result<()> {
    let Some(backend) = common::open_backend_or_skip()? else {
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path().join("data"))
        .serve_compatibility()
        .register(tensa_server_builtins::Training::new())
        .build()
        .await?;

    assert!(
        host.capabilities().iter().any(|c| c == "train"),
        "serve_compatibility() must advertise `train` capability for Studio Train tab, got {:?}",
        host.capabilities()
    );

    let status_body: Value = serde_json::from_str(&request(&host, "/v1/runtime/status").await?)?;
    let caps = status_body["capabilities"]
        .as_array()
        .expect("capabilities array");
    assert!(
        caps.iter().any(|v| v.as_str() == Some("train")),
        "/v1/runtime/status must include `train` capability, got {status_body}"
    );

    // Unmounted LoRA overlay backend must not emit phantom cards in /v1/models.
    let models_body: Value = serde_json::from_str(&request(&host, "/v1/models").await?)?;
    let data = models_body["data"].as_array().expect("models data");
    assert!(
        !data
            .iter()
            .any(|m| m["owned_by"].as_str() == Some("tensa-lora")),
        "unmounted LoRA overlay should not emit cards: {models_body}"
    );

    host.shutdown().await?;
    Ok(())
}
