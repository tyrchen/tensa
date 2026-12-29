//! Example: external repository assembling `TensaHost` with a custom Qwen4
//! [`PrefillAcceleratorFactory`], a custom Studio extension panel, and embedded `tensa-studio`
//! without forking `tensa` (`clade:DES-566`, `clade:PLAN-135` Stage 5).
//!
//! Run with:
//! `cargo run -p tensa-server-builtins --features qwen4 --example host_qwen4_custom_accelerator --
//! /path/to/qwen4-checkpoint`

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

use axum::{Router, response::Html, routing::get};
use tensa_qwen4::engine::{
    DefaultBackend, ModelCache, ModelLoadOptions, PendingPrefillAccelerator, PrefillAccelerator,
    PrefillAcceleratorFactory, Qwen4Config, Qwen4PrefillContext, Result as Qwen4Result, Scratch,
};
use tensa_server::host::{
    AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
    StudioPanelDescriptor, TensaHost,
};
use tensa_server_builtins::Qwen4;

#[derive(Debug)]
struct CustomPrefillFactory;

#[derive(Debug)]
struct CustomPrefillAccelerator;

impl PrefillAcceleratorFactory<DefaultBackend> for CustomPrefillFactory {
    fn name(&self) -> &'static str {
        "example-custom-prefill"
    }

    fn spawn_load(
        &self,
        _model_dir: &Path,
        _config: &Qwen4Config,
        _opts: &ModelLoadOptions,
    ) -> PendingPrefillAccelerator<DefaultBackend> {
        std::thread::spawn(|| {
            Ok(Box::new(CustomPrefillAccelerator) as Box<dyn PrefillAccelerator<DefaultBackend>>)
        })
    }
}

impl PrefillAccelerator<DefaultBackend> for CustomPrefillAccelerator {
    fn name(&self) -> &'static str {
        "example-custom-prefill"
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
        // Return `Ok(0)` to defer to standard GPU prefill in this minimal skeleton.
        Ok(0)
    }
}

#[derive(Debug)]
struct TelemetryPanelAdapter;

impl ModelAdapter for TelemetryPanelAdapter {
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new("custom-telemetry").ok()
    }

    fn supports_multiple_checkpoints(&self) -> bool {
        false
    }

    fn validate(&self) -> Result<(), HostError> {
        Ok(())
    }

    fn register(
        &self,
        _ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let mut reg = AdapterRegistration::default();
        reg.advertised_capabilities.push("custom-telemetry".into());
        reg.root_router = Some(Router::new().route(
            "/studio/ext/telemetry",
            get(|| async {
                Html(
                    "<!doctype html><html><body \
                     style='font-family:sans-serif;padding:24px'><h2>Custom Accelerator Telemetry \
                     Panel</h2><p>Served same-origin from an external TensaHost \
                     adapter.</p></body></html>",
                )
            }),
        ));
        reg.studio_panels.push(
            StudioPanelDescriptor::new("telemetry", "Telemetry", "gauge", "/studio/ext/telemetry")
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?
                .with_order(200),
        );
        Ok(reg)
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: host_qwen4_custom_accelerator <qwen4_model_dir>"))?;

    let studio = tensa_studio::router(None).await;
    let host = TensaHost::builder()
        .register(
            Qwen4::new("qwen4-accel", model_dir)
                .prefill_accelerator(Arc::new(CustomPrefillFactory)),
        )
        .register(TelemetryPanelAdapter)
        .optional_fallback(studio)
        .build()
        .await?;

    let bind: SocketAddr = "127.0.0.1:8080".parse()?;
    let result = tensa_server::serve_with_shutdown(
        host.router(),
        bind,
        None,
        host.capabilities().to_vec(),
        "qwen4-accel".to_owned(),
        host.shutdown_signal(),
    )
    .await;
    host.shutdown().await?;
    result?;
    Ok(())
}
