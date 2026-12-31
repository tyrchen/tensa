//! Shared test fixtures for `tensa-studio` Phase 4 E2E tests (strict DRY).
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;

use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
};
use serde_json::Value;
use tensa_studio::api_router_with_db;
use tower::ServiceExt;

/// Builds a fresh `tensa-studio` Phase 4 API router backed by an isolated SQLite DB path.
pub fn build_studio_app(db_path: PathBuf) -> Router {
    api_router_with_db(db_path)
}

/// Sends a JSON HTTP request through an Axum router and decodes `(status, json)`.
pub async fn send_json(
    app: &Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let req = if let Some(b) = body {
        builder = builder.header("content-type", "application/json");
        builder
            .body(Body::from(serde_json::to_vec(&b).expect("serialize")))
            .expect("req")
    } else {
        builder.body(Body::empty()).expect("req")
    };
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("read body");
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}
