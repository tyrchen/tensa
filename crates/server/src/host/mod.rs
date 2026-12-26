//! Embeddable inference runtime and local checkpoint registration.
//!
//! Build a [`TensaHost`] to share one runtime across a mountable router and
//! [`HostControl`]. No listener, discovery, signal handler or global subscriber is
//! installed by default. Call [`TensaHost::shutdown`] for deterministic cleanup.
//!
//! # Registration and control
//!
//! Use [`HostBuilder::register`] for explicit local checkpoints. To opt into offline
//! discovery, pass [`HfCache`] results to [`HostBuilder::register_all`]. Set
//! [`HostBuilder::default_chat_model`] when registering multiple chat checkpoints.
//! Read [`HostControl::metrics`] for per-checkpoint telemetry and use
//! [`HostControl::subscribe`] for lifecycle events. [`extension`] is the supported
//! interface for third-party loaders and routes.
//!
//! The low-level [`ModelSpec::register`] interface remains available for applications
//! that already own the runtime. Use the builder for multiple checkpoints per family.
//! The first embedding and decider registrations provide defaults for their shared routes.
//!
//! ```
//! # #[cfg(feature = "gemma4")]
//! # {
//! use tensa_server::host::{Gemma4, GemmaQuant, ModelSpec};
//! let spec: ModelSpec = Gemma4::new("small", "./weights")
//!     .vision(false).quant(GemmaQuant::Q4 { group_size: 64 }).into();
//! assert_eq!(spec.id(), Some("small"));
//! # }
//! ```
//!
//! # Features and runnable examples
//!
//! Default features include all built-in adapters. With defaults disabled the host,
//! router, discovery and plugin API remain available. Select adapters with `gemma4`,
//! `qwen4`, `asr`, `tts`, `indextts`, `music`, `video`, `image`, `svg`, `realtime`,
//! `decide`, `embed` or `train`. Both `realtime` and `indextts` enable `tts`. Training
//! includes Causal LM and `hf_io`. Offline discovery does not require `hf_io`.
//! Host construction opens the platform backend (Metal or the `cuda` feature).
//!
//! Run these from the workspace root. The last example reads a bearer token from
//! `TENSA_TOKEN`. The application owns authentication, signal handling and draining.
//!
//! ```sh
//! cargo run -p tensa-server --no-default-features --example host_headless
//! cargo run -p tensa-server --no-default-features --example host_custom_plugin
//! cargo run -p tensa-server --no-default-features --features gemma4 --example host_minimal_gemma4 -- ./gemma
//! cargo run -p tensa-server --no-default-features --features gemma4,qwen4 --example host_multi_model_auth -- ./gemma ./qwen
//! ```

pub mod adapter;
mod builder;
mod config;
mod discovery;
mod error;
pub mod extension;
mod lifecycle;
mod metrics;
pub mod security;
#[doc(hidden)]
pub mod serve;

pub use adapter::{
    AdapterRegistration, BackgroundWorkGuard, BackgroundWorkTracker, CapabilityGroup, ChatBackend,
    ChatBackendRegistration, ChatEndpoints, CheckpointDetector, HealthContributor,
    HostRegistrationContext, MetricsSource, ModelAdapter, OpenAiModelCard, RegistrationMode,
    RequestGuard, ShutdownHook, SpeechBackend,
};
pub use builder::{Conversations, HostBuilder, Preload};
pub(crate) use config::RouteGroup;
pub use config::{Backend, KeepAlive, ModelSpec};
pub use discovery::{Family, HfCache, ModelDiscovery, has_complete_safetensors, is_populated_file};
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

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "decide",
    feature = "embed",
    feature = "train"
))]
mod builtin;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "decide",
    feature = "embed",
    feature = "train"
))]
pub use builtin::*;
