//! A tiny topic classifier with its own loader and /v1 route. No model files required.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    error::Error,
    io::{self, Write},
    sync::Arc,
};

use axum::{
    Router,
    body::{Body, to_bytes},
    extract::State,
    http::{Request, StatusCode},
    routing::post,
};
use tensa_server::host::{
    TensaHost,
    extension::{
        CapabilityPlugin, LoadedModel, ModelCapability, ModelDescriptor, ModelLoader, ModelManager,
        PluginContext, PluginRegistration, RuntimeError,
    },
};
use tower::ServiceExt;

#[derive(Debug)]
struct Classifier(&'static str);

impl LoadedModel for Classifier {
    fn memory_bytes(&self) -> u64 {
        0
    }
    fn capabilities(&self) -> &[ModelCapability] {
        &[ModelCapability::Decide]
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Debug)]
struct Topics;

impl ModelLoader for Topics {
    fn load(&self, _: &ModelDescriptor) -> Result<Box<dyn LoadedModel>, RuntimeError> {
        Ok(Box::new(Classifier("invoice")))
    }
}

impl CapabilityPlugin for Topics {
    fn name(&self) -> &'static str {
        "topics"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let descriptor = ModelDescriptor {
            id: self.name().into(),
            family: "keyword".into(),
            capabilities: vec![ModelCapability::Decide],
            estimated_bytes: 0,
            source_path: None,
            default_keep_alive_s: Some(ctx.default_keep_alive_s),
        };
        ctx.models
            .try_register_model(descriptor, Arc::new(Topics))
            .map_err(|e| e.to_string())?;
        let router = Router::new()
            .route("/topic", post(classify))
            .with_state(ctx.models.clone());
        Ok(Some(PluginRegistration {
            registered_models: vec![self.name().into()],
            advertised_capabilities: vec![self.name().into()],
            v1_router: Some(router),
            ..Default::default()
        }))
    }
}

async fn classify(
    State(models): State<ModelManager>,
    text: String,
) -> Result<&'static str, StatusCode> {
    let lease = models
        .acquire("topics", Default::default())
        .await
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    let classifier = lease
        .downcast_ref::<Classifier>()
        .ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(if text.contains(classifier.0) {
        "billing"
    } else {
        "general"
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let data = tempfile::tempdir()?;
    let host = TensaHost::builder()
        .data_dir(data.path())
        .plugin(Box::new(Topics))
        .build()
        .await?;
    let request = Request::post("/v1/topic").body(Body::from("Please send my invoice"))?;
    let response = host.router().oneshot(request).await?;
    let body = to_bytes(response.into_body(), 1024).await?;
    host.shutdown().await?;
    writeln!(io::stdout(), "{}", String::from_utf8_lossy(&body))?;
    Ok(())
}
