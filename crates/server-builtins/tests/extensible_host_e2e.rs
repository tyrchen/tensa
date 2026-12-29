//! End-to-end verification of the full-stack pluggable architecture (`clade:DES-566`):
//! - `Qwen4::prefill_accelerator(...)` builder wiring with an external `PrefillAcceleratorFactory`
//! - Custom `ModelAdapter` advertising `StudioPanelDescriptor` + `runtime_metadata`
//! - `/v1/runtime/status`, `/v1/runtime/capabilities`, `/v1/runtime/models`, and custom panel route
//! - Clean `TensaHost::shutdown()` lifecycle closure.

mod common;

use std::{
    any::Any,
    collections::BTreeMap,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
    routing::get,
};
use serde_json::Value;
use tensa_qwen4::engine::{
    DefaultBackend, ModelCache, ModelLoadOptions, PendingPrefillAccelerator, PrefillAccelerator,
    PrefillAcceleratorFactory, Qwen4Config, Qwen4PrefillContext, Result as Qwen4Result, Scratch,
};
use tensa_runtime::{
    LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, Result as RuntimeResult,
};
use tensa_server::host::{
    AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
    StudioPanelDescriptor, TensaHost,
};
use tensa_server_builtins::Qwen4;
use tower::ServiceExt;

#[derive(Debug)]
struct DummyAccelFactory;

#[derive(Debug)]
struct DummyAccel;

impl PrefillAcceleratorFactory<DefaultBackend> for DummyAccelFactory {
    fn name(&self) -> &'static str {
        "dummy-ane-fp16"
    }

    fn spawn_load(
        &self,
        _model_dir: &Path,
        _config: &Qwen4Config,
        _opts: &ModelLoadOptions,
    ) -> PendingPrefillAccelerator<DefaultBackend> {
        std::thread::spawn(|| {
            Ok(Box::new(DummyAccel) as Box<dyn PrefillAccelerator<DefaultBackend>>)
        })
    }
}

impl PrefillAccelerator<DefaultBackend> for DummyAccel {
    fn name(&self) -> &'static str {
        "dummy-ane-fp16"
    }

    fn prefill_window(
        &self,
        _ctx: &Qwen4PrefillContext<'_, DefaultBackend>,
        _token_ids: &[i32],
        _cache: &mut ModelCache<DefaultBackend>,
        _scratch: &Scratch<DefaultBackend>,
        _ids_buf: &mut <DefaultBackend as tensa_core::Backend>::Buffer,
        _prefill_h_buf: Option<&<DefaultBackend as tensa_core::Backend>::Buffer>,
        _prev_chunk_last_h: Option<&<DefaultBackend as tensa_core::Backend>::Buffer>,
        _had_prev_chunk_h: &mut bool,
        _cancel: &AtomicBool,
    ) -> Qwen4Result<usize> {
        Ok(0)
    }
}

#[derive(Debug)]
struct AcceleratedMockModel;

impl LoadedModel for AcceleratedMockModel {
    fn memory_bytes(&self) -> u64 {
        4096
    }

    fn capabilities(&self) -> &[ModelCapability] {
        &[ModelCapability::Chat]
    }

    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("accelerator".to_owned(), "dummy-ane-fp16".to_owned())])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct AcceleratedMockLoader;

impl ModelLoader for AcceleratedMockLoader {
    fn load(&self, _desc: &ModelDescriptor) -> RuntimeResult<Box<dyn LoadedModel>> {
        Ok(Box::new(AcceleratedMockModel))
    }
}

#[derive(Debug)]
struct ExternalAcceleratedAdapter;

impl ModelAdapter for ExternalAcceleratedAdapter {
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new("external-accel").ok()
    }

    fn supports_multiple_checkpoints(&self) -> bool {
        false
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        ctx.models
            .try_register_model(
                ModelDescriptor {
                    id: "qwen4-accel-mock".into(),
                    family: "qwen4".into(),
                    capabilities: vec![ModelCapability::Chat],
                    estimated_bytes: 4096,
                    source_path: None,
                    default_keep_alive_s: None,
                },
                Arc::new(AcceleratedMockLoader),
            )
            .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?;

        let mut reg = AdapterRegistration::default();
        reg.registered_models.push("qwen4-accel-mock".into());
        reg.advertised_capabilities.push("chat".into());
        reg.advertised_capabilities.push("external-accel".into());
        reg.root_router =
            Some(Router::new().route("/studio/ext/ane", get(|| async { "ane-panel-ok" })));
        reg.studio_panels.push(
            StudioPanelDescriptor::new("ane-monitor", "ANE", "cpu", "/studio/ext/ane")
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?
                .with_order(50),
        );
        Ok(reg)
    }
}

#[tokio::test]
async fn test_should_wire_qwen4_accelerator_builder_and_serve_pluggable_studio_metadata() {
    // 1. Verify Qwen4 builder accepts out-of-tree PrefillAcceleratorFactory cleanly.
    let qwen_adapter = Qwen4::new("qwen4-test", "/tmp/nonexistent-qwen4")
        .prefill_accelerator(Arc::new(DummyAccelFactory));
    assert!(qwen_adapter.validate().is_err());

    // 2. Build TensaHost with an external adapter registering a Studio panel and runtime metadata.
    //    On headless CPU-only CI hosts (e.g. Linux without a CUDA GPU), skip the GPU-backed host
    //    portion cleanly just like `builtin_host.rs` and `crates/server/tests/host.rs`.
    let Some(backend) = common::open_backend_or_skip().expect("probe backend") else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let host = TensaHost::builder()
        .backend(backend)
        .data_dir(dir.path().to_path_buf())
        .register(ExternalAcceleratedAdapter)
        .build()
        .await
        .expect("build host");

    let app = host.router();

    // Load the mock model through the real HTTP control plane so `runtimeMetadata` is populated.
    let load_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/runtime/models/load")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"modelId":"qwen4-accel-mock","pin":true}"#))
                .expect("load req"),
        )
        .await
        .expect("load resp");
    assert_eq!(load_resp.status(), StatusCode::OK);

    // 3. Check `/v1/runtime/status` advertises capabilities and studioPanels.
    let status_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/runtime/status")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(status_resp.status(), StatusCode::OK);
    let status_bytes = axum::body::to_bytes(status_resp.into_body(), 1024 * 1024)
        .await
        .expect("bytes");
    let status_json: Value = serde_json::from_slice(&status_bytes).expect("json");
    assert_eq!(status_json["studioPanels"][0]["id"], "ane-monitor");
    assert_eq!(
        status_json["studioPanels"][0]["routePath"],
        "/studio/ext/ane"
    );
    let caps = status_json["capabilities"]
        .as_array()
        .expect("capabilities array");
    assert!(caps.iter().any(|v| v == "external-accel"));

    // 4. Check `/v1/runtime/models` includes `runtimeMetadata.accelerator`.
    let models_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/runtime/models")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_bytes = axum::body::to_bytes(models_resp.into_body(), 1024 * 1024)
        .await
        .expect("bytes");
    let models_json: Value = serde_json::from_slice(&models_bytes).expect("json");
    assert_eq!(
        models_json["models"][0]["runtimeMetadata"]["accelerator"],
        "dummy-ane-fp16"
    );

    // 5. Check the extension Studio panel route serves cleanly on the same origin.
    let panel_resp = app
        .oneshot(
            Request::builder()
                .uri("/studio/ext/ane")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(panel_resp.status(), StatusCode::OK);
    let panel_body = axum::body::to_bytes(panel_resp.into_body(), 1024 * 1024)
        .await
        .expect("bytes");
    assert_eq!(&panel_body[..], b"ane-panel-ok");

    host.shutdown().await.expect("clean shutdown");
}
