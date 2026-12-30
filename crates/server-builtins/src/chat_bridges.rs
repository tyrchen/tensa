//! Built-in chat, telemetry, health, request-guard, and shutdown bridges implementing
//! `tensa-server`'s pure-host traits (`clade:RFC-157`, `clade:DES-522`, `clade:DES-566`).

use std::sync::Arc;

use async_trait::async_trait;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron"
))]
use axum::response::IntoResponse;
use axum::{http::HeaderMap, response::Response};
use serde_json::Value;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron"
))]
use tensa_server::chat_metrics::Samples;
pub use tensa_server::kit::CountersMetricsSource;
use tensa_server::{
    host::{ChatBackend, ChatEndpoints},
    kit::json_bad_request,
};

#[cfg(feature = "qwen4")]
mod qwen4_bridge {
    use axum::{Json, extract::State};
    use serde_json::json;
    use tensa_runtime::ModelSnapshot;
    use tensa_server::host::{HealthContributor, OpenAiModelCard, RequestGuard};

    use super::*;
    use crate::qwen4::{AppState, ChatBackend as QwenInnerBackend};

    /// [`ChatBackend`] bridge for Qwen4 checkpoints.
    #[derive(Debug)]
    pub struct Qwen4ChatBackend {
        app: Arc<AppState>,
    }

    impl Qwen4ChatBackend {
        /// Wraps a Qwen4 [`AppState`].
        #[must_use]
        pub fn new(app: Arc<AppState>) -> Self {
            Self { app }
        }
    }

    #[async_trait]
    impl ChatBackend for Qwen4ChatBackend {
        fn family(&self) -> &'static str {
            "qwen4"
        }

        fn supported_endpoints(&self) -> ChatEndpoints {
            ChatEndpoints::all()
        }

        fn matches_pattern(&self, canonical_id: &str, requested: &str) -> bool {
            if requested.ends_with(']')
                && let Some((base, _)) = requested.split_once('[')
            {
                return base == canonical_id || self.app.config.load().aliases.contains_key(base);
            }
            false
        }

        fn matches_legacy_model(&self, requested: &str) -> bool {
            self.app.config.load().resolve_alias(requested).is_some()
        }

        fn rewrite_model_field(&self, canonical_id: &str, requested: Option<&str>) -> String {
            requested.unwrap_or(canonical_id).to_owned()
        }

        fn extra_aliases(&self, canonical_id: &str, is_primary: bool) -> Vec<(String, bool)> {
            let defaults = tensa_qwen4::core::ServerConfig::default().aliases;
            let cfg = self.app.config.load();
            let mut names: Vec<_> = cfg.aliases.keys().cloned().collect();
            names.sort_unstable();
            let mut out = Vec::new();
            for name in names {
                if name == canonical_id {
                    continue;
                }
                let is_custom = defaults.get(&name) != cfg.aliases.get(&name);
                if is_custom {
                    out.push((name, true));
                } else if is_primary {
                    out.push((name, false));
                }
            }
            out
        }

        fn model_card(
            &self,
            name: &str,
            _canonical_id: &str,
            snapshot: Option<&ModelSnapshot>,
        ) -> Option<OpenAiModelCard> {
            let cfg = self.app.config.load();
            let alias = cfg.resolve_alias(name)?;
            let mut card = OpenAiModelCard::new(name, "qwen4");
            card.description = Some(alias.description.clone());
            card.reasoning_effort = serde_json::to_value(alias.reasoning_effort).ok();
            card.tensa = snapshot.cloned();
            Some(card)
        }

        fn legacy_model_cards(&self, runtime_models: &[ModelSnapshot]) -> Vec<OpenAiModelCard> {
            let cfg = self.app.config.load();
            let backing_snap = match &self.app.backend {
                QwenInnerBackend::OnDemand { model_id, .. } => runtime_models
                    .iter()
                    .find(|m| m.descriptor.id == *model_id)
                    .cloned(),
                QwenInnerBackend::Fixed(_) => None,
            };
            let mut names: Vec<&String> = cfg.aliases.keys().collect();
            names.sort();
            names
                .into_iter()
                .filter_map(|name| {
                    let alias = cfg.aliases.get(name)?;
                    let mut card = OpenAiModelCard::new(name.clone(), "qwen4");
                    card.description = Some(alias.description.clone());
                    card.reasoning_effort = serde_json::to_value(alias.reasoning_effort).ok();
                    card.tensa = backing_snap.clone();
                    Some(card)
                })
                .collect()
        }

        fn prometheus_samples(&self) -> Option<Samples> {
            Some(self.app.metrics.samples())
        }

        fn render_prometheus(&self) -> Option<String> {
            Some(self.app.metrics.render_prometheus())
        }

        async fn chat_completions(&self, headers: HeaderMap, body: Value) -> Response {
            let qwen = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!("invalid chat completions request: {err}"));
                }
            };
            match crate::qwen4::routes::openai::chat_completions(State(qwen), headers, Json(req))
                .await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn completions(&self, headers: HeaderMap, body: Value) -> Response {
            let qwen = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => return json_bad_request(format!("invalid completions request: {err}")),
            };
            match crate::qwen4::routes::openai::completions(State(qwen), headers, Json(req)).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn responses(&self, headers: HeaderMap, body: Value) -> Response {
            let qwen = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => return json_bad_request(format!("invalid responses request: {err}")),
            };
            match crate::qwen4::routes::responses::create_response(State(qwen), headers, Json(req))
                .await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_messages(&self, headers: HeaderMap, body: Value) -> Response {
            let qwen = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!("invalid Anthropic messages request: {err}"));
                }
            };
            match crate::qwen4::routes::anthropic::create_message(State(qwen), headers, Json(req))
                .await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_count_tokens(&self, _headers: HeaderMap, body: Value) -> Response {
            let qwen = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Anthropic count_tokens request: {err}"
                    ));
                }
            };
            match crate::qwen4::routes::anthropic::count_tokens(State(qwen), Json(req)).await {
                Ok(resp) => resp.into_response(),
                Err(err) => err.into_response(),
            }
        }
    }

    /// Enriches `GET /health` with Qwen4 engine metadata and configured aliases.
    #[derive(Debug)]
    pub struct Qwen4HealthContributor {
        app: Arc<AppState>,
    }

    impl Qwen4HealthContributor {
        /// Wraps a primary Qwen4 [`AppState`].
        #[must_use]
        pub fn new(app: Arc<AppState>) -> Self {
            Self { app }
        }
    }

    impl HealthContributor for Qwen4HealthContributor {
        fn enrich_health(&self, body: &mut serde_json::Map<String, Value>) {
            let cfg = self.app.config.load();
            let mut aliases: Vec<&str> = cfg.aliases.keys().map(String::as_str).collect();
            aliases.sort_unstable();
            let engine_info = self
                .app
                .try_actor_if_loaded()
                .map(|(handle, _lease)| handle.info().clone());
            body.insert("loaded".into(), Value::Bool(engine_info.is_some()));
            body.insert("engine".into(), json!(engine_info));
            body.insert("models".into(), json!(aliases));
        }
    }

    /// Pre-body authentication and GCRA rate-limiting guard backed by Qwen4's YAML config.
    #[derive(Debug)]
    pub struct Qwen4RequestGuard {
        app: Arc<AppState>,
    }

    impl Qwen4RequestGuard {
        /// Wraps a primary Qwen4 [`AppState`].
        #[must_use]
        pub fn new(app: Arc<AppState>) -> Self {
            Self { app }
        }
    }

    impl RequestGuard for Qwen4RequestGuard {
        fn check(&self, headers: &HeaderMap) -> Result<(), Response> {
            if let Err(err) = crate::qwen4::middleware::check_auth(&self.app, headers) {
                return Err(err.into_response());
            }
            if let Err(err) = crate::qwen4::middleware::check_rate_limit(&self.app) {
                return Err(err.into_response());
            }
            Ok(())
        }
    }
}

#[cfg(feature = "qwen4")]
pub use qwen4_bridge::{Qwen4ChatBackend, Qwen4HealthContributor, Qwen4RequestGuard};

#[cfg(feature = "gemma4")]
mod gemma4_bridge {
    use super::*;
    use crate::gemma4::Gemma4AppState;

    /// [`ChatBackend`] bridge for Gemma 4 checkpoints.
    #[derive(Debug)]
    pub struct Gemma4ChatBackend {
        app: Arc<Gemma4AppState>,
    }

    impl Gemma4ChatBackend {
        /// Wraps a [`Gemma4AppState`].
        #[must_use]
        pub fn new(app: Arc<Gemma4AppState>) -> Self {
            Self { app }
        }
    }

    #[async_trait]
    impl ChatBackend for Gemma4ChatBackend {
        fn family(&self) -> &'static str {
            "gemma4"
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
            let gemma = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Gemma 4 chat completions request: {err}"
                    ));
                }
            };
            match crate::gemma4::protocol::handle_chat_completions(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn completions(&self, headers: HeaderMap, body: Value) -> Response {
            let gemma = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!("invalid Gemma 4 completions request: {err}"));
                }
            };
            match crate::gemma4::protocol::handle_completions(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn responses(&self, headers: HeaderMap, body: Value) -> Response {
            let gemma = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!("invalid Gemma 4 responses request: {err}"));
                }
            };
            match crate::gemma4::protocol::handle_responses(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_messages(&self, headers: HeaderMap, body: Value) -> Response {
            let gemma = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Gemma 4 Anthropic messages request: {err}"
                    ));
                }
            };
            match crate::gemma4::protocol::handle_anthropic_messages(gemma, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_count_tokens(&self, headers: HeaderMap, body: Value) -> Response {
            let gemma = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Gemma 4 Anthropic count_tokens request: {err}"
                    ));
                }
            };
            match crate::gemma4::protocol::handle_anthropic_count_tokens(gemma, headers, req).await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
    }
}

#[cfg(feature = "gemma4")]
pub use gemma4_bridge::Gemma4ChatBackend;

#[cfg(feature = "inkling2")]
mod inkling2_bridge {
    use super::*;
    use crate::inkling2::Inkling2AppState;

    /// [`ChatBackend`] bridge for Inkling-2 (`inkling2_loop`) checkpoints.
    #[derive(Debug)]
    pub struct Inkling2ChatBackend {
        app: Arc<Inkling2AppState>,
    }

    impl Inkling2ChatBackend {
        /// Wraps an [`Inkling2AppState`].
        #[must_use]
        pub fn new(app: Arc<Inkling2AppState>) -> Self {
            Self { app }
        }
    }

    #[async_trait]
    impl ChatBackend for Inkling2ChatBackend {
        fn family(&self) -> &'static str {
            "inkling2"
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
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Inkling-2 chat completions request: {err}"
                    ));
                }
            };
            match crate::inkling2::protocol::handle_chat_completions(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn completions(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Inkling-2 completions request: {err}"
                    ));
                }
            };
            match crate::inkling2::protocol::handle_completions(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn responses(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!("invalid Inkling-2 responses request: {err}"));
                }
            };
            match crate::inkling2::protocol::handle_responses(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_messages(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Inkling-2 Anthropic messages request: {err}"
                    ));
                }
            };
            match crate::inkling2::protocol::handle_anthropic_messages(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_count_tokens(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Inkling-2 Anthropic count_tokens request: {err}"
                    ));
                }
            };
            match crate::inkling2::protocol::handle_anthropic_count_tokens(app, headers, req).await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
    }
}

#[cfg(feature = "inkling2")]
pub use inkling2_bridge::Inkling2ChatBackend;

#[cfg(feature = "nemotron")]
mod nemotron_bridge {
    use super::*;
    use crate::nemotron::NemotronAppState;

    /// [`ChatBackend`] bridge for Nemotron-H (`nemotron_h`) checkpoints.
    #[derive(Debug)]
    pub struct NemotronChatBackend {
        app: Arc<NemotronAppState>,
    }

    impl NemotronChatBackend {
        /// Wraps a [`NemotronAppState`].
        #[must_use]
        pub fn new(app: Arc<NemotronAppState>) -> Self {
            Self { app }
        }
    }

    #[async_trait]
    impl ChatBackend for NemotronChatBackend {
        fn family(&self) -> &'static str {
            "nemotron"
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
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Nemotron-H chat completions request: {err}"
                    ));
                }
            };
            match crate::nemotron::protocol::handle_chat_completions(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn completions(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Nemotron-H completions request: {err}"
                    ));
                }
            };
            match crate::nemotron::protocol::handle_completions(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn responses(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Nemotron-H responses request: {err}"
                    ));
                }
            };
            match crate::nemotron::protocol::handle_responses(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_messages(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Nemotron-H Anthropic messages request: {err}"
                    ));
                }
            };
            match crate::nemotron::protocol::handle_anthropic_messages(app, headers, req).await {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }

        async fn anthropic_count_tokens(&self, headers: HeaderMap, body: Value) -> Response {
            let app = self.app.as_ref().clone();
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Nemotron-H Anthropic count_tokens request: {err}"
                    ));
                }
            };
            match crate::nemotron::protocol::handle_anthropic_count_tokens(app, headers, req).await
            {
                Ok(resp) => resp,
                Err(err) => err.into_response(),
            }
        }
    }
}

#[cfg(feature = "nemotron")]
pub use nemotron_bridge::NemotronChatBackend;

#[cfg(feature = "train")]
mod train_bridge {
    use tensa_server::host::ShutdownHook;

    use super::*;
    use crate::{causal_lm::CausalLmService, train::TrainSessionManager};

    /// [`ChatBackend`] bridge for standalone Causal LM inference services.
    #[derive(Debug)]
    pub struct CausalLmChatBackend {
        service: Arc<CausalLmService>,
    }

    impl CausalLmChatBackend {
        /// Wraps a [`CausalLmService`].
        #[must_use]
        pub fn new(service: Arc<CausalLmService>) -> Self {
            Self { service }
        }
    }

    #[async_trait]
    impl ChatBackend for CausalLmChatBackend {
        fn family(&self) -> &'static str {
            "causal_lm"
        }

        fn supported_endpoints(&self) -> ChatEndpoints {
            ChatEndpoints::chat_completions_only()
        }

        fn matches_pattern(&self, canonical_id: &str, requested: &str) -> bool {
            requested
                .rsplit_once(':')
                .is_some_and(|(base, _)| base == canonical_id)
        }

        fn matches_legacy_model(&self, requested: &str) -> bool {
            self.service.matches_model(requested)
        }

        fn rewrite_model_field(&self, canonical_id: &str, requested: Option<&str>) -> String {
            requested
                .filter(|name| *name != canonical_id)
                .and_then(|name| name.rsplit_once(':'))
                .map_or_else(
                    || canonical_id.to_owned(),
                    |(_, adapter)| format!("{canonical_id}:{adapter}"),
                )
        }

        fn unsupported_endpoint_message(&self, endpoint: &str) -> String {
            match endpoint {
                "/v1/completions" => {
                    "Causal LM backend only supports `/v1/chat/completions` and `/v1/lm/*`".into()
                }
                _ => format!("Causal LM backend does not support `{endpoint}`"),
            }
        }

        async fn chat_completions(&self, _headers: HeaderMap, body: Value) -> Response {
            let req = match serde_json::from_value(body) {
                Ok(r) => r,
                Err(err) => {
                    return json_bad_request(format!(
                        "invalid Causal LM chat completions request: {err}"
                    ));
                }
            };
            crate::causal_lm::chat_for_service(&self.service, req).await
        }
    }

    /// [`ShutdownHook`] stopping a [`CausalLmService`] worker cleanly on host shutdown.
    #[derive(Debug)]
    pub struct CausalLmShutdownHook {
        service: Arc<CausalLmService>,
    }

    impl CausalLmShutdownHook {
        /// Wraps a [`CausalLmService`].
        #[must_use]
        pub fn new(service: Arc<CausalLmService>) -> Self {
            Self { service }
        }
    }

    #[async_trait]
    impl ShutdownHook for CausalLmShutdownHook {
        fn name(&self) -> &str {
            "causal_lm"
        }

        async fn shutdown(&self) {
            self.service.shutdown().await;
        }
    }

    /// Dynamic overlay [`ChatBackend`] exposing hot-mounted fine-tuned LoRA adapters from
    /// [`TrainSessionManager`] in `/v1/models` and `/v1/chat/completions` so Studio's main Chat
    /// tab and OpenAI SDK clients can talk to freshly trained adapters with zero restart.
    #[derive(Debug)]
    pub struct MountedTrainChatBackend {
        manager: Arc<TrainSessionManager>,
    }

    impl MountedTrainChatBackend {
        /// Wraps a [`TrainSessionManager`].
        #[must_use]
        pub fn new(manager: Arc<TrainSessionManager>) -> Self {
            Self { manager }
        }

        fn adapter_model_id(name: &str) -> String {
            format!("lora:{name}")
        }

        fn base_model_id(name: &str) -> String {
            format!("lora:{name}:base")
        }
    }

    #[async_trait]
    impl ChatBackend for MountedTrainChatBackend {
        fn family(&self) -> &'static str {
            "tensa-lora"
        }

        fn supported_endpoints(&self) -> ChatEndpoints {
            ChatEndpoints::chat_completions_only()
        }

        fn is_fallback_eligible(&self) -> bool {
            false
        }

        fn matches_legacy_model(&self, requested: &str) -> bool {
            let Some(slot) = self.manager.mounted_slot() else {
                return false;
            };
            requested == Self::adapter_model_id(&slot.name)
                || requested == Self::base_model_id(&slot.name)
        }

        fn legacy_model_cards(
            &self,
            _runtime_models: &[tensa_runtime::ModelSnapshot],
        ) -> Vec<tensa_server::host::OpenAiModelCard> {
            let Some(slot) = self.manager.mounted_slot() else {
                return Vec::new();
            };
            let mut adapter_card = tensa_server::host::OpenAiModelCard::new(
                Self::adapter_model_id(&slot.name),
                "tensa-lora",
            );
            adapter_card.description = Some(format!(
                "Hot-mounted LoRA adapter (tensa.artifact/1) · {} · {}",
                slot.quant.to_uppercase(),
                slot.adapter_dir
            ));
            let mut base_card = tensa_server::host::OpenAiModelCard::new(
                Self::base_model_id(&slot.name),
                "tensa-lora",
            );
            base_card.description = Some(format!(
                "Frozen base model for `{}` A/B comparison · {}",
                slot.name,
                slot.quant.to_uppercase()
            ));
            vec![adapter_card, base_card]
        }

        fn unsupported_endpoint_message(&self, endpoint: &str) -> String {
            format!(
                "Hot-mounted LoRA adapter backend only supports `/v1/chat/completions` (got \
                 `{endpoint}`)"
            )
        }

        async fn chat_completions(&self, _headers: HeaderMap, body: Value) -> Response {
            let Some(slot) = self.manager.mounted_slot() else {
                return json_bad_request(
                    "no fine-tuned LoRA adapter is currently mounted — click Mount Live first",
                );
            };
            let requested = body
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let use_base = requested == Self::base_model_id(&slot.name);
            let resp_model = if use_base {
                Self::base_model_id(&slot.name)
            } else {
                Self::adapter_model_id(&slot.name)
            };
            let forced_adapter = (!use_base).then(|| slot.name.clone());
            let default_sys =
                tensa_lm_train::read_peft_adapter_metadata(std::path::Path::new(&slot.adapter_dir))
                    .1;
            crate::causal_lm::chat_for_mounted_adapter(
                &slot.service,
                body,
                resp_model,
                forced_adapter,
                default_sys,
            )
            .await
        }
    }

    /// [`ShutdownHook`] stopping all active training sessions on host shutdown.
    #[derive(Debug)]
    pub struct TrainShutdownHook {
        manager: Arc<TrainSessionManager>,
    }

    impl TrainShutdownHook {
        /// Wraps a [`TrainSessionManager`].
        #[must_use]
        pub fn new(manager: Arc<TrainSessionManager>) -> Self {
            Self { manager }
        }
    }

    #[async_trait]
    impl ShutdownHook for TrainShutdownHook {
        fn name(&self) -> &str {
            "train_sessions"
        }

        async fn shutdown(&self) {
            self.manager.shutdown_all().await;
        }
    }
}

#[cfg(feature = "train")]
pub use train_bridge::{
    CausalLmChatBackend, CausalLmShutdownHook, MountedTrainChatBackend, TrainShutdownHook,
};
