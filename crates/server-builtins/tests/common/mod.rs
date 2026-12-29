//! Shared integration test fixtures for `tensa-server-builtins`
//! (`UMEM-01MAXGKZGYNA6VBAJ1MS0VGEPH`).
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "train")]
use std::path::Path;
use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
};
use serde_json::Value;
use tensa::{Backend as _, BackendError, DefaultBackend};
use tensa_core::{DeviceKind, MetalTier};
use tensa_runtime::MemoryDriver;
#[cfg(feature = "train")]
use tensa_runtime::{ArtifactStore, JobManager, ModelManager, RuntimeConfig};
#[cfg(feature = "train")]
use tensa_server::TensaServerState;
use tensa_server::host::Backend;
#[cfg(feature = "train")]
use tensa_server_builtins::{
    TensaServerStateExt as _, build_platform_router,
    train::{TrainManagerConfig, TrainSessionManager},
};
use tower::ServiceExt;

/// CUDA builds also run on CPU-only CI. Skip only when no device is available,
/// preserving initialization errors before the host converts them to strings.
pub fn open_backend_or_skip() -> Result<Option<Backend>, BackendError> {
    match DefaultBackend::open() {
        Ok(device) => Ok(Some(Arc::new(device).into())),
        Err(BackendError::NoDevice) => Ok(None),
        Err(err) => Err(err),
    }
}

#[derive(Debug)]
pub struct TestDriver;

impl MemoryDriver for TestDriver {
    fn device_name(&self) -> String {
        "Test GPU".to_owned()
    }
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::Metal
    }
    fn metal_tier(&self) -> Option<MetalTier> {
        Some(MetalTier::Metal4)
    }
    fn current_allocated_bytes(&self) -> u64 {
        0
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        48 * 1024 * 1024 * 1024
    }
    fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
        f();
    }
}

#[cfg(feature = "train")]
pub fn build_test_train_app(runtime_dir: &Path, cfg: TrainManagerConfig) -> Router {
    let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
    let jobs = JobManager::new();
    let artifacts = ArtifactStore::open(runtime_dir).expect("artifact store");
    let train_mgr = TrainSessionManager::new(cfg);
    let state = TensaServerState::new(models, jobs, artifacts, "0.17.1-test").with_train(train_mgr);
    build_platform_router(state)
}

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
            .body(Body::from(serde_json::to_vec(&b).expect("ser")))
            .expect("req")
    } else {
        builder.body(Body::empty()).expect("req")
    };
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("body");
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}
