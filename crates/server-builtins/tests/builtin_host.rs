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
use tensa_server::host::{Conversations, HostError, TensaHost};
use tensa_server_builtins::{Gemma4, Qwen4};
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
