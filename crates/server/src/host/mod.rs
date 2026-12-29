//! Embeddable pure-host inference runtime and pluggable adapter contracts
//! (`clade:RFC-157`, `clade:DES-522`).
//!
//! Build a [`TensaHost`] to share one runtime across a mountable router and
//! [`HostControl`]. No listener, discovery, signal handler or global subscriber is
//! installed by default. Call [`TensaHost::shutdown`] for deterministic cleanup.
//!
//! # Pluggable adapters and control
//!
//! `tensa-server` is a zero-model-dependency host kernel. Register any [`ModelAdapter`]
//! via [`HostBuilder::register`] (or [`HostBuilder::register_all`] from a [`ModelDiscovery`]
//! source such as [`HfCache`]), attach optional [`HostAuthPolicy`] / [`HostRateLimitPolicy`]
//! guards, and subscribe to lifecycle events via [`HostControl::subscribe`].

pub mod adapter;
mod builder;
mod config;
mod discovery;
mod error;
pub mod extension;
mod lifecycle;
mod metrics;
pub mod security;

pub use adapter::{
    AdapterRegistration, BackgroundWorkGuard, BackgroundWorkTracker, CapabilityGroup, ChatBackend,
    ChatBackendRegistration, ChatEndpoints, CheckpointDetector, HealthContributor,
    HostRegistrationContext, MetricsSource, ModelAdapter, OpenAiModelCard, RegistrationMode,
    RequestGuard, ShutdownHook, SpeechBackend, StudioPanelDescriptor,
};
pub use builder::{Conversations, HostBuilder, Preload};
pub use config::{Backend, KeepAlive, ModelSpec};
pub use discovery::{
    Family, HfCache, ModelDiscovery, has_complete_safetensors, is_populated_file, read_small_file,
    valid_tree_depth,
};
pub use error::HostError;
pub use lifecycle::{HostControl, TensaHost, UpgradeGuard};
pub use metrics::{ChatMetrics, CheckpointMetrics, MetricsSnapshot};
pub use security::{HostAuthPolicy, HostRateLimitPolicy};
pub use tensa_runtime::{
    AcquireOptions, ArtifactStore, JobManager, LoadedModel, ModelCapability, ModelDescriptor,
    ModelLoader, ModelSnapshot, ModelState, RuntimeConfig, RuntimeError, RuntimeEvent,
    RuntimeStatus,
};

pub use crate::{
    CapabilityPlugin, PluginContext, PluginRegistration, RouterExtensions, ShutdownSignal,
};
