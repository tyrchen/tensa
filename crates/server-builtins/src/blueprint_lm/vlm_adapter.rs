//! [`BlueprintVlmChatBackend`] (`ChatBackend` bridge) and [`BlueprintVlm`] (`ModelAdapter`)
//! for declarative Vision-Language Models (`Qwen2.5-VL`, `Qwen3-VL`, `Pixtral`, `Gemma3` vision,
//! `SigLIP2` + `DecoderBlueprint`).
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
use axum::{
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde_json::Value;
use tensa::ops::LoadTimeQuantBits;
use tensa_model_kit::{DecoderBlueprint, KvQuantMode, VisionTowerConfig};
use tensa_runtime::ModelCapability;
use tensa_server::{
    chat_metrics::Samples,
    host::{
        AdapterRegistration, CapabilityGroup, ChatBackend, ChatBackendRegistration, ChatEndpoints,
        HostError, HostRegistrationContext, KeepAlive, ModelAdapter,
    },
    kit::{Checkpoint, CountersMetricsSource, json_bad_request},
};

use super::{
    kv_mode::{BlueprintKvHealthContributor, default_kv_quant_mode, estimate_decoder_bytes},
    vlm_engine::DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES,
    vlm_service::{BlueprintVlmAppState, BlueprintVlmMetrics, BlueprintVlmModelLoader},
};
use crate::chat_runtime::dispatch::{
    ChatProtocolService as _, handle_anthropic_count_tokens, handle_anthropic_messages,
    handle_chat_completions, handle_completions, handle_responses,
};

/// Capability group slug for declarative Blueprint VLM checkpoints.
pub const BLUEPRINT_VLM_CAPABILITY_GROUP: &str = "chat.blueprint_vlm";

/// [`ChatBackend`] bridge forwarding OpenAI & Anthropic multimodal endpoints for
/// [`BlueprintVlmAppState`].
#[derive(Debug)]
pub struct BlueprintVlmChatBackend {
    app: Arc<BlueprintVlmAppState>,
}

impl BlueprintVlmChatBackend {
    /// Wraps a [`BlueprintVlmAppState`].
    #[must_use]
    pub fn new(app: Arc<BlueprintVlmAppState>) -> Self {
        Self { app }
    }
}

#[async_trait]
impl ChatBackend for BlueprintVlmChatBackend {
    fn family(&self) -> &'static str {
        BlueprintVlmAppState::POLICY.family
    }
    fn supported_endpoints(&self) -> ChatEndpoints {
        ChatEndpoints::all()
    }
    fn matches_legacy_model(&self, requested: &str) -> bool {
        self.app.matches_model(requested)
    }
    fn prometheus_samples(&self) -> Option<Samples> {
        Some(self.app.metrics.samples())
    }
    fn render_prometheus(&self) -> Option<String> {
        Some(self.app.metrics.render_prometheus())
    }
    async fn chat_completions(&self, headers: HeaderMap, body: Value) -> Response {
        match serde_json::from_value(body) {
            Ok(req) => handle_chat_completions(self.app.as_ref(), headers, req)
                .await
                .unwrap_or_else(IntoResponse::into_response),
            Err(err) => json_bad_request(format!("invalid Blueprint VLM chat request: {err}")),
        }
    }
    async fn completions(&self, headers: HeaderMap, body: Value) -> Response {
        match serde_json::from_value(body) {
            Ok(req) => handle_completions(self.app.as_ref(), headers, req)
                .await
                .unwrap_or_else(IntoResponse::into_response),
            Err(err) => {
                json_bad_request(format!("invalid Blueprint VLM completions request: {err}"))
            }
        }
    }
    async fn responses(&self, headers: HeaderMap, body: Value) -> Response {
        match serde_json::from_value(body) {
            Ok(req) => handle_responses(self.app.as_ref(), headers, req)
                .await
                .unwrap_or_else(IntoResponse::into_response),
            Err(err) => json_bad_request(format!("invalid Blueprint VLM responses request: {err}")),
        }
    }
    async fn anthropic_messages(&self, headers: HeaderMap, body: Value) -> Response {
        match serde_json::from_value(body) {
            Ok(req) => handle_anthropic_messages(self.app.as_ref(), headers, req)
                .await
                .unwrap_or_else(IntoResponse::into_response),
            Err(err) => json_bad_request(format!(
                "invalid Blueprint VLM Anthropic messages request: {err}"
            )),
        }
    }
    async fn anthropic_count_tokens(&self, headers: HeaderMap, body: Value) -> Response {
        match serde_json::from_value(body) {
            Ok(req) => handle_anthropic_count_tokens(self.app.as_ref(), headers, req)
                .await
                .unwrap_or_else(IntoResponse::into_response),
            Err(err) => json_bad_request(format!(
                "invalid Blueprint VLM Anthropic count_tokens request: {err}"
            )),
        }
    }
}

/// Declarative zero-boilerplate Vision-Language Model adapter backed by
/// [`tensa_model_kit::BlueprintVlmModel`].
#[derive(Debug, Clone)]
#[must_use]
pub struct BlueprintVlm {
    source: Checkpoint,
    max_context: usize,
    default_quant: LoadTimeQuantBits,
    kv_mode: KvQuantMode,
}

impl BlueprintVlm {
    /// Configures a local Blueprint VLM checkpoint directory with default serving options.
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            source: Checkpoint::new(id, dir),
            max_context: super::DEFAULT_BLUEPRINT_MAX_CONTEXT,
            default_quant: LoadTimeQuantBits::None,
            kv_mode: default_kv_quant_mode(),
        }
    }

    /// Declares an additional routing alias for this checkpoint in the host catalog.
    pub fn alias(mut self, name: impl Into<String>) -> Self {
        self.source.aliases.push(name.into());
        self
    }

    /// Overrides the runtime slot's idle eviction policy.
    pub fn keep_alive(mut self, policy: KeepAlive) -> Self {
        self.source.keep_alive = policy;
        self
    }

    /// Sets the maximum logical context window allocated in [`tensa_model_kit::UnifiedKvCache`].
    pub fn max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    /// Configures optional load-time weight quantization.
    pub fn quant(mut self, quant: LoadTimeQuantBits) -> Self {
        self.default_quant = quant;
        self
    }

    /// Configures the runtime [`KvQuantMode`] (`bf16`, `fp8`, `int8`, `rotq4`).
    pub fn kv_mode(mut self, kv_mode: KvQuantMode) -> Self {
        self.kv_mode = kv_mode;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        if self.max_context == 0 {
            return Err(HostError::InvalidConfiguration(
                "blueprint-vlm max_context must be >= 1".into(),
            ));
        }
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let bp =
            DecoderBlueprint::from_dir(&self.source.dir).map_err(|err| self.source.invalid(err))?;
        let vcfg = VisionTowerConfig::from_dir(&self.source.dir)
            .map_err(|err| self.source.invalid(err))?;
        let effective_ctx = self.max_context.min(bp.max_position_embeddings).max(1);
        let metrics = Arc::new(BlueprintVlmMetrics::new());
        let loader = BlueprintVlmModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            self.default_quant,
            self.kv_mode,
            Arc::clone(&metrics),
        );
        let est_bytes = estimate_vlm_bytes(&bp, &vcfg, effective_ctx, self.kv_mode);
        let mut reg = self.source.register(
            ctx,
            "blueprint-vlm",
            ModelCapability::Chat,
            est_bytes,
            loader,
        )?;
        let app = Arc::new(BlueprintVlmAppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            Arc::clone(&metrics),
            DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES,
            ctx.shutdown.clone(),
        ));
        ctx.server_state.insert_extension_arc(Arc::clone(&app));
        reg.max_body_bytes = Some(DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(BlueprintVlmChatBackend::new(app)),
            is_primary: ctx.is_primary,
        });
        reg.health_contributor = Some(Arc::new(BlueprintKvHealthContributor::new(self.kv_mode)));
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "blueprint-vlm",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

impl ModelAdapter for BlueprintVlm {
    fn id(&self) -> Option<&str> {
        Some(&self.source.id)
    }
    fn family(&self) -> Option<&str> {
        Some("blueprint-vlm")
    }
    fn aliases(&self) -> &[String] {
        &self.source.aliases
    }
    fn path(&self) -> Option<&Path> {
        Some(&self.source.dir)
    }
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(BLUEPRINT_VLM_CAPABILITY_GROUP).ok()
    }
    fn is_chat(&self) -> bool {
        true
    }
    fn validate(&self) -> Result<(), HostError> {
        self.check()
    }
    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        self.install(ctx)
    }
}

fn estimate_vlm_bytes(
    bp: &DecoderBlueprint,
    vcfg: &VisionTowerConfig,
    max_context: usize,
    kv_mode: KvQuantMode,
) -> u64 {
    let vh = vcfg.hidden_size as u64;
    let vi = vcfg.intermediate_size as u64;
    let vl = vcfg.num_hidden_layers as u64;
    let vision_params = vl.saturating_mul(
        vh.saturating_mul(vh)
            .saturating_mul(4)
            .saturating_add(vh.saturating_mul(vi).saturating_mul(3)),
    );
    let vision_bytes = vision_params.saturating_mul(2);
    estimate_decoder_bytes(bp, max_context, kv_mode).saturating_add(vision_bytes)
}
