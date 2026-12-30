//! Pure-host plugin and model adapter contracts (`clade:RFC-157`, `clade:DES-522`).
//!
//! These traits invert the dependency direction between `tensa-server` and model families:
//! built-in adapters (`tensa-server-builtins`), optional standalone adapter crates, and external
//! third-party plugins all register through the same first-class contracts.
//!
//! Object-safe asynchronous traits (`ChatBackend`, `SpeechBackend`, `ShutdownHook`) use
//! `async-trait` because they are stored behind `Arc<dyn Trait>` / `Box<dyn Trait>` in
//! heterogeneous host registries.

use std::{any::Any, collections::HashMap, fmt, path::Path, sync::Arc, time::Duration};

use async_trait::async_trait;
use axum::{Router, http::HeaderMap, response::Response};
use serde::{Deserialize, Serialize};
use tensa_runtime::{ArtifactStore, JobManager, ModelManager, ModelSnapshot};
use tokio::sync::watch;

use super::{Backend, ChatMetrics, Conversations, HostError, ModelSpec};
use crate::{
    ShutdownSignal, TensaServerState,
    chat_metrics::{Samples, single as render_single_prometheus},
    routes::api_error,
};

/// Validated slug identifying a shared protocol or route group (`^[a-z0-9._-]{1,64}$`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CapabilityGroup(String);

impl CapabilityGroup {
    /// Unified chat group (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
    /// `/v1/messages`).
    pub const CHAT: &'static str = "chat";
    /// Qwen4 chat family group (supports primary alias and conversation store coordination).
    pub const QWEN4: &'static str = "chat.qwen4";
    /// Gemma4 chat family group.
    pub const GEMMA4: &'static str = "chat.gemma4";
    /// Inkling2 looped MoE chat family group.
    pub const INKLING2: &'static str = "chat.inkling2";
    /// Nemotron-H hybrid Mamba-2 + MoE chat family group.
    pub const NEMOTRON: &'static str = "chat.nemotron";
    /// Standalone Causal LM service group.
    pub const CAUSAL_LM: &'static str = "chat.causal_lm";
    /// Unified speech synthesis group (`/v1/audio/speech`).
    pub const SPEECH: &'static str = "audio.speech";
    /// Speech transcription group (`/v1/audio/transcriptions`).
    pub const ASR: &'static str = "audio.asr";
    /// Embedding endpoint group (`/v1/embeddings`).
    pub const EMBED: &'static str = "embed";
    /// Strands decider endpoint group (`/v1/decide`).
    pub const DECIDE: &'static str = "decide";
    /// Full-duplex realtime WebSocket group (`/v1/realtime`).
    pub const REALTIME: &'static str = "realtime";
    /// Training control-plane group (`/v1/train/sessions/*`).
    pub const TRAIN: &'static str = "train";
    /// Music generation group (`/v1/music/*`).
    pub const MUSIC: &'static str = "media.music";
    /// Video generation group (`/v1/video/*`).
    pub const VIDEO: &'static str = "media.video";
    /// Image generation group (`/v1/images/*`).
    pub const IMAGE: &'static str = "media.image";
    /// SVG vectorization group (`/v1/svg/*`).
    pub const SVG: &'static str = "media.svg";

    /// Validates and constructs a [`CapabilityGroup`].
    ///
    /// # Errors
    /// Returns [`HostError::InvalidConfiguration`] when the slug is empty, exceeds 64 bytes, or
    /// contains characters outside `[a-z0-9._-]`.
    pub fn new(slug: impl Into<String>) -> Result<Self, HostError> {
        let slug = slug.into();
        if slug.is_empty()
            || slug.len() > 64
            || !slug
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
        {
            return Err(HostError::InvalidConfiguration(format!(
                "invalid capability group slug {slug:?}"
            )));
        }
        Ok(Self(slug))
    }

    /// Returns the validated slug string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Lifecycle guard held by a detached background task so [`super::TensaHost::shutdown`] waits for
/// its model lease and resources to drain before unloading models.
#[derive(Debug, Clone)]
pub struct BackgroundWorkGuard {
    _rx: watch::Receiver<()>,
}

/// Factory for [`BackgroundWorkGuard`]s tied to one host's shutdown drain barrier.
#[derive(Debug, Clone)]
pub struct BackgroundWorkTracker {
    tx: watch::Sender<()>,
}

impl BackgroundWorkTracker {
    pub(crate) fn new(tx: watch::Sender<()>) -> Self {
        Self { tx }
    }

    /// Acquires a lifetime guard that keeps host shutdown waiting until dropped.
    #[must_use]
    pub fn track(&self) -> BackgroundWorkGuard {
        BackgroundWorkGuard {
            _rx: self.tx.subscribe(),
        }
    }
}

/// Registration mode indicating whether an adapter is mounting a shared route group for the first
/// time, adding an additional checkpoint to an already-mounted group, or running in legacy daemon
/// compatibility mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegistrationMode {
    /// First explicit registration in a [`super::HostBuilder`] pipeline.
    Explicit,
    /// Additional checkpoint sharing an already-mounted capability router.
    Additional,
    /// Daemon compatibility mode (`tensa serve`).
    Serve,
}

/// Host resources and context provided to a [`ModelAdapter`] during [`super::HostBuilder::build`].
pub struct HostRegistrationContext<'a> {
    /// Shared platform GPU backend handle.
    pub backend: &'a Backend,
    /// Shared server state handle (models, jobs, artifacts, shutdown, work tracker, extensions).
    pub server_state: &'a TensaServerState,
    /// Shared on-demand model lifecycle manager.
    pub models: &'a ModelManager,
    /// Shared async job manager.
    pub jobs: &'a JobManager,
    /// Shared persistent artifact store.
    pub artifacts: &'a ArtifactStore,
    /// Persistent local data directory (SQLite stores, caches, artifacts).
    pub data_dir: &'a Path,
    /// Default model idle TTL.
    pub default_keep_alive: Duration,
    /// Broadcast shutdown signal for long-lived streams and workers.
    pub shutdown: &'a ShutdownSignal,
    /// Guard factory for detached background tasks.
    pub work_tracker: &'a BackgroundWorkTracker,
    /// Active registration mode.
    pub mode: RegistrationMode,
    /// Conversation persistence preference.
    pub conversations: &'a Conversations,
    /// Whether this adapter was selected as the primary checkpoint for its capability group.
    pub is_primary: bool,
    /// Shared typed bag allowing sibling checkpoints in the same family to coordinate shared
    /// resources (e.g. a shared SQLite conversation store or rate limiter) during build.
    pub family_state: &'a mut HashMap<String, Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for HostRegistrationContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostRegistrationContext")
            .field("data_dir", &self.data_dir)
            .field("default_keep_alive", &self.default_keep_alive)
            .field("mode", &self.mode)
            .field("is_primary", &self.is_primary)
            .finish_non_exhaustive()
    }
}

/// Protocol endpoints supported by a [`ChatBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChatEndpoints {
    /// OpenAI `POST /v1/chat/completions`.
    pub chat_completions: bool,
    /// OpenAI `POST /v1/completions`.
    pub completions: bool,
    /// OpenAI `POST /v1/responses`.
    pub responses: bool,
    /// Anthropic `POST /v1/messages`.
    pub anthropic_messages: bool,
    /// Anthropic `POST /v1/messages/count_tokens`.
    pub anthropic_count_tokens: bool,
}

impl ChatEndpoints {
    /// Enables all OpenAI and Anthropic chat endpoints.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            chat_completions: true,
            completions: true,
            responses: true,
            anthropic_messages: true,
            anthropic_count_tokens: true,
        }
    }

    /// Enables only `POST /v1/chat/completions`.
    #[must_use]
    pub const fn chat_completions_only() -> Self {
        Self {
            chat_completions: true,
            completions: false,
            responses: false,
            anthropic_messages: false,
            anthropic_count_tokens: false,
        }
    }

    /// Returns `true` if any non-chat-completions endpoint is supported.
    #[must_use]
    pub const fn supports_extended(&self) -> bool {
        self.completions || self.responses || self.anthropic_messages || self.anthropic_count_tokens
    }
}

/// OpenAI-compatible model card metadata returned by `/v1/models` and `/v1/models/{id}`.
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct OpenAiModelCard {
    /// Model identifier or virtual alias.
    pub id: String,
    /// OpenAI object discriminator (`"model"`).
    pub object: &'static str,
    /// Owning model family slug.
    pub owned_by: String,
    /// Optional human-readable description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional reasoning effort metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<serde_json::Value>,
    /// Optional live runtime snapshot from [`ModelManager`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensa: Option<ModelSnapshot>,
}

impl OpenAiModelCard {
    /// Constructs a minimal model card for a checkpoint or alias.
    #[must_use]
    pub fn new(id: impl Into<String>, owned_by: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            object: "model",
            owned_by: owned_by.into(),
            description: None,
            reasoning_effort: None,
            tensa: None,
        }
    }
}

/// Object-safe chat protocol backend registered into the unified `/v1` chat dispatcher.
///
/// Uses `async-trait` so heterogeneous backends can be stored in `Arc<dyn ChatBackend>` inside
/// [`crate::TensaServerState`] and the frozen chat catalog.
#[async_trait]
pub trait ChatBackend: fmt::Debug + Send + Sync {
    /// Model family slug used for metrics prefixes and `/v1/models` `owned_by`.
    fn family(&self) -> &'static str;

    /// Declares which OpenAI / Anthropic endpoints this backend serves.
    fn supported_endpoints(&self) -> ChatEndpoints;

    /// Optional pattern matcher for family-specific model suffixes (for example `model:adapter`
    /// or `alias[effort]`). Exact canonical IDs and explicit aliases always match first.
    fn matches_pattern(&self, _canonical_id: &str, _requested: &str) -> bool {
        false
    }

    /// Returns whether this backend claims `requested` in legacy single-backend compatibility mode.
    fn matches_legacy_model(&self, _requested: &str) -> bool {
        false
    }

    /// Returns whether this backend may serve as the implicit fallback when no explicit `model`
    /// matches in legacy compatibility mode (default `true`). Dynamic overlay backends such as
    /// hot-mounted training adapters return `false` so they only handle explicit matches and
    /// never disturb default single-backend routing when unmounted.
    fn is_fallback_eligible(&self) -> bool {
        true
    }

    /// Determines the `"model"` string written into the JSON payload before dispatch.
    ///
    /// Defaults to `canonical_id`. Backends with virtual aliases or adapter suffixes may override
    /// this to preserve the caller's alias or suffix.
    fn rewrite_model_field(&self, canonical_id: &str, _requested: Option<&str>) -> String {
        canonical_id.to_owned()
    }

    /// Extra family-defined aliases contributed when building the multi-checkpoint catalog.
    ///
    /// Returned tuples are `(alias_name, strict)` where `strict = true` triggers an alias conflict
    /// error on collision and `strict = false` registers only if unclaimed.
    fn extra_aliases(&self, _canonical_id: &str, _is_primary: bool) -> Vec<(String, bool)> {
        Vec::new()
    }

    /// Optional custom `/v1/models/{name}` card override for `name`.
    fn model_card(
        &self,
        _name: &str,
        _canonical_id: &str,
        _snapshot: Option<&ModelSnapshot>,
    ) -> Option<OpenAiModelCard> {
        None
    }

    /// Optional extra cards returned by legacy `GET /v1/models` when no catalog extension is
    /// active.
    fn legacy_model_cards(&self, _runtime_models: &[ModelSnapshot]) -> Vec<OpenAiModelCard> {
        Vec::new()
    }

    /// Structured Prometheus samples for multi-checkpoint aggregation under `GET /metrics`.
    fn prometheus_samples(&self) -> Option<Samples> {
        None
    }

    /// Single-checkpoint Prometheus text for `GET /metrics`.
    fn render_prometheus(&self) -> Option<String> {
        self.prometheus_samples()
            .map(|samples| render_single_prometheus(self.family(), samples))
    }

    /// Optional custom error message when an unsupported endpoint is called on this backend.
    fn unsupported_endpoint_message(&self, endpoint: &str) -> String {
        format!("`{}` backend does not support `{endpoint}`", self.family())
    }

    /// Handles `POST /v1/chat/completions`.
    async fn chat_completions(&self, headers: HeaderMap, body: serde_json::Value) -> Response;

    /// Handles `POST /v1/completions`.
    async fn completions(&self, _headers: HeaderMap, _body: serde_json::Value) -> Response {
        api_error(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            self.unsupported_endpoint_message("/v1/completions"),
        )
    }

    /// Handles `POST /v1/responses`.
    async fn responses(&self, _headers: HeaderMap, _body: serde_json::Value) -> Response {
        api_error(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            self.unsupported_endpoint_message("/v1/responses"),
        )
    }

    /// Handles `POST /v1/messages`.
    async fn anthropic_messages(&self, _headers: HeaderMap, _body: serde_json::Value) -> Response {
        api_error(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            self.unsupported_endpoint_message("/v1/messages"),
        )
    }

    /// Handles `POST /v1/messages/count_tokens`.
    async fn anthropic_count_tokens(
        &self,
        _headers: HeaderMap,
        _body: serde_json::Value,
    ) -> Response {
        api_error(
            axum::http::StatusCode::BAD_REQUEST,
            "invalid_request_error",
            self.unsupported_endpoint_message("/v1/messages/count_tokens"),
        )
    }
}

/// Registration entry attaching a [`ChatBackend`] to a canonical checkpoint ID.
#[derive(Debug, Clone)]
pub struct ChatBackendRegistration {
    /// Canonical checkpoint ID handled by this backend.
    pub canonical_id: String,
    /// Shared chat backend implementation.
    pub backend: Arc<dyn ChatBackend>,
    /// Whether this entry is the primary checkpoint for its family (for implicit fallback
    /// aliases).
    pub is_primary: bool,
}

/// Object-safe speech synthesis backend for the shared `POST /v1/audio/speech` route.
///
/// Uses `async-trait` so multiple speech families (such as VoxCPM and IndexTTS) can coexist
/// without compile-time cross-dependencies.
#[async_trait]
pub trait SpeechBackend: fmt::Debug + Send + Sync {
    /// Speech engine family slug.
    fn family(&self) -> &'static str;

    /// Dispatch priority (higher wins when multiple backends match).
    fn priority(&self) -> u8 {
        50
    }

    /// Returns `true` if this backend handles a `/v1/audio/speech` payload with the given optional
    /// `model` and `voice` fields.
    fn matches(&self, model: Option<&str>, voice: Option<&str>) -> bool;

    /// Handles `POST /v1/audio/speech`.
    async fn synthesize(&self, headers: HeaderMap, body: serde_json::Value) -> Response;
}

/// Pre-body HTTP request guard (e.g. authentication and rate limiting) executed before JSON body
/// buffering on protected routes.
pub trait RequestGuard: fmt::Debug + Send + Sync {
    /// Checks incoming request headers; returns `Err(Response)` to reject immediately.
    #[allow(clippy::result_large_err)]
    fn check(&self, headers: &HeaderMap) -> Result<(), Response>;
}

/// Lightweight telemetry source read by [`super::HostControl::metrics`].
///
/// Implementations must retain only cheap atomic counters and must never hold a `ModelLease`,
/// SQLite connection, or full engine handle, so resources release deterministically on shutdown.
pub trait MetricsSource: fmt::Debug + Send + Sync {
    /// Canonical checkpoint ID.
    fn checkpoint_id(&self) -> &str;

    /// Model family slug.
    fn family(&self) -> &str;

    /// Returns `true` for standalone services without a [`ModelManager`] slot.
    fn is_standalone(&self) -> bool {
        false
    }

    /// Optional chat inference counters snapshot.
    fn chat_metrics(&self) -> Option<ChatMetrics> {
        None
    }

    /// Optional Prometheus text contribution when no chat catalog overrides `/metrics`.
    fn render_prometheus(&self) -> Option<String> {
        None
    }
}

/// Contributes extra fields into `GET /health` responses (e.g. `loaded`, `engine`, `models`).
pub trait HealthContributor: fmt::Debug + Send + Sync {
    /// Enriches the `/health` JSON object in place.
    fn enrich_health(&self, body: &mut serde_json::Map<String, serde_json::Value>);
}

/// Deterministic cleanup hook invoked by [`super::TensaHost::shutdown`] (and on partial
/// [`super::HostBuilder::build`] rollback) in reverse registration (LIFO) order.
///
/// Uses `async-trait` for dynamic storage in `Vec<Box<dyn ShutdownHook>>`.
#[async_trait]
pub trait ShutdownHook: fmt::Debug + Send + Sync {
    /// Human-readable hook name for diagnostics.
    fn name(&self) -> &str;

    /// Idempotently stops background workers, flushes stores, and releases resources.
    async fn shutdown(&self);
}

/// Offline checkpoint detector pluggable into [`super::HfCache`].
pub trait CheckpointDetector: fmt::Debug + Send + Sync {
    /// Unique family slug (e.g. `"gemma4"`, `"qwen4"`, `"cohere-asr"`).
    fn family_slug(&self) -> &'static str;

    /// Inspects `dir` synchronously without loading weights; returns `Some(ModelSpec)` if `dir`
    /// is a valid, complete checkpoint for this family.
    fn detect(&self, canonical_id: &str, dir: &Path) -> Option<ModelSpec>;
}

/// Validated descriptor for an extension UI panel mounted in Tensa Studio (`clade:DES-566`).
///
/// Panels are served same-origin from the host's own router (for example via
/// [`AdapterRegistration::root_router`] or [`AdapterRegistration::v1_router`]) so Studio can
/// dynamically render third-party and model-specific workbenches without hardcoding them into
/// `apps/studio`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct StudioPanelDescriptor {
    /// Stable panel identifier (`^[a-z0-9._-]{1,64}$`).
    pub id: String,
    /// Human-readable sidebar tab label (`1..=64` non-control bytes).
    pub label: String,
    /// Icon slug recognized by Studio (e.g. `"cpu"`, `"sparkles"`, `"gauge"`, `"layers"`).
    pub icon: String,
    /// Same-origin relative URL path served by this host (e.g. `"/studio/ext/ane"`).
    pub route_path: String,
    /// Sort order in the Studio sidebar (lower values appear earlier; ties break by `id`).
    #[serde(default)]
    pub order: i32,
}

impl StudioPanelDescriptor {
    /// Validates and constructs a [`StudioPanelDescriptor`].
    ///
    /// Enforces strict allowlists on `id`, `label`, `icon`, and same-origin `route_path` (blocks
    /// external URLs, protocol-relative `//`, path traversal `..`, backslashes, and control
    /// characters).
    ///
    /// # Errors
    /// Returns [`HostError::InvalidConfiguration`] when any field fails validation.
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        icon: impl Into<String>,
        route_path: impl Into<String>,
    ) -> Result<Self, HostError> {
        let id = id.into();
        if id.is_empty()
            || id.len() > 64
            || !id
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
        {
            return Err(HostError::InvalidConfiguration(format!(
                "invalid studio panel id {id:?}"
            )));
        }

        let label = label.into();
        if label.is_empty()
            || label.len() > 64
            || label.trim() != label
            || label.chars().any(char::is_control)
        {
            return Err(HostError::InvalidConfiguration(format!(
                "invalid studio panel label {label:?}"
            )));
        }

        let icon = icon.into();
        if icon.is_empty()
            || icon.len() > 32
            || !icon
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_-".contains(&b))
        {
            return Err(HostError::InvalidConfiguration(format!(
                "invalid studio panel icon {icon:?}"
            )));
        }

        let route_path = route_path.into();
        if route_path.len() < 2
            || route_path.len() > 256
            || !route_path.starts_with('/')
            || route_path.starts_with("//")
            || route_path.contains("..")
            || route_path.contains('\\')
            || route_path.contains(':')
            || route_path
                .chars()
                .any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(HostError::InvalidConfiguration(format!(
                "invalid same-origin studio panel route_path {route_path:?}"
            )));
        }

        Ok(Self {
            id,
            label,
            icon,
            route_path,
            order: 0,
        })
    }

    /// Sets the sidebar sort order (lower appears first).
    #[must_use]
    pub const fn with_order(mut self, order: i32) -> Self {
        self.order = order;
        self
    }
}

/// Complete registration output returned by [`ModelAdapter::register`].
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct AdapterRegistration {
    /// Model IDs registered into [`ModelManager`].
    pub registered_models: Vec<String>,
    /// Capability slugs advertised via [`super::TensaHost::capabilities`].
    pub advertised_capabilities: Vec<String>,
    /// Model IDs opted into [`super::Preload::Recommended`].
    pub preload_models: Vec<String>,
    /// Optional chat protocol backend attached to the unified `/v1` chat router.
    pub chat_backend: Option<ChatBackendRegistration>,
    /// Optional speech synthesis backend attached to `POST /v1/audio/speech`.
    pub speech_backend: Option<Arc<dyn SpeechBackend>>,
    /// Optional extra `/v1` sub-router contributed by this adapter.
    pub v1_router: Option<Router>,
    /// Optional extra root sub-router contributed by this adapter.
    pub root_router: Option<Router>,
    /// Optional HTTP request body size limit override (host takes the maximum).
    pub max_body_bytes: Option<usize>,
    /// Optional pre-body request guard (auth / rate-limit) for unified chat endpoints.
    pub request_guard: Option<Arc<dyn RequestGuard>>,
    /// Optional lightweight checkpoint telemetry source.
    pub metrics_source: Option<Arc<dyn MetricsSource>>,
    /// Optional `/health` JSON contributor.
    pub health_contributor: Option<Arc<dyn HealthContributor>>,
    /// Optional deterministic cleanup hook executed in LIFO order on shutdown or build rollback.
    pub shutdown_hook: Option<Box<dyn ShutdownHook>>,
    /// Optional extension UI panels surfaced in Studio via `/v1/runtime/status` (`clade:DES-566`).
    pub studio_panels: Vec<StudioPanelDescriptor>,
}

/// First-class model or service adapter contract implemented by both built-in families and
/// external third-party integrations.
pub trait ModelAdapter: fmt::Debug + Send + Sync + 'static {
    /// Canonical checkpoint ID, or `None` for model-less services.
    fn id(&self) -> Option<&str> {
        None
    }

    /// Optional model family slug used in diagnostics (for example `"nemotron"`, `"gemma4"`).
    fn family(&self) -> Option<&str> {
        None
    }

    /// Additional routing aliases validated globally for uniqueness.
    fn aliases(&self) -> &[String] {
        &[]
    }

    /// Optional local checkpoint directory path.
    fn path(&self) -> Option<&Path> {
        None
    }

    /// Optional shared capability group used for multi-checkpoint validation and coordination.
    fn capability_group(&self) -> Option<CapabilityGroup> {
        None
    }

    /// Returns `true` if this adapter registers a chat checkpoint participating in
    /// `default_chat_model` resolution.
    fn is_chat(&self) -> bool {
        self.capability_group().is_some_and(|g| {
            matches!(
                g.as_str(),
                CapabilityGroup::CHAT
                    | CapabilityGroup::QWEN4
                    | CapabilityGroup::GEMMA4
                    | CapabilityGroup::INKLING2
                    | CapabilityGroup::NEMOTRON
                    | CapabilityGroup::CAUSAL_LM
            )
        })
    }

    /// Returns `true` if multiple checkpoints in the same [`Self::capability_group`] may coexist.
    fn supports_multiple_checkpoints(&self) -> bool {
        true
    }

    /// Returns `true` if additional checkpoints in the same group receive
    /// [`RegistrationMode::Additional`] instead of mounting duplicate routers.
    fn mounts_shared_extension_router(&self) -> bool {
        false
    }

    /// Synchronously validates local configuration and checkpoint files before opening the GPU.
    ///
    /// # Errors
    /// Returns [`HostError`] on invalid paths, names, or settings.
    fn validate(&self) -> Result<(), HostError>;

    /// Registers loaders and returns routes, protocol backends, metrics, and shutdown hooks.
    ///
    /// # Errors
    /// Returns [`HostError`] if registration fails; the host will roll back previously registered
    /// adapters in LIFO order.
    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError>;
}

#[cfg(test)]
mod tests {
    use super::StudioPanelDescriptor;

    #[test]
    fn test_should_validate_studio_panel_descriptor_allowlists() {
        let ok = StudioPanelDescriptor::new("ane-monitor", "ANE Monitor", "cpu", "/studio/ext/ane")
            .expect("valid panel")
            .with_order(10);
        assert_eq!(ok.id, "ane-monitor");
        assert_eq!(ok.order, 10);

        for bad_id in ["", "Upper", "bad id", "../escape", "a/b"] {
            assert!(
                StudioPanelDescriptor::new(bad_id, "Label", "cpu", "/ext/ok").is_err(),
                "id {bad_id:?} must be rejected"
            );
        }
        for bad_label in ["", " leading", "trailing ", "line\nbreak"] {
            assert!(
                StudioPanelDescriptor::new("ok", bad_label, "cpu", "/ext/ok").is_err(),
                "label {bad_label:?} must be rejected"
            );
        }
        for bad_icon in ["", "CPU", "bad icon", "a/b"] {
            assert!(
                StudioPanelDescriptor::new("ok", "Label", bad_icon, "/ext/ok").is_err(),
                "icon {bad_icon:?} must be rejected"
            );
        }
        for bad_path in [
            "",
            "/",
            "relative/path",
            "//evil.example/panel",
            "https://evil.example/panel",
            "javascript:alert(1)",
            "/ext/../secret",
            "/ext\\win",
            "/ext/has space",
            "/ext/ctrl\x07",
        ] {
            assert!(
                StudioPanelDescriptor::new("ok", "Label", "cpu", bad_path).is_err(),
                "route_path {bad_path:?} must be rejected"
            );
        }
    }
}
