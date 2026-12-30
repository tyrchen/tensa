//! Model metadata, capability taxonomy, and plugin traits implemented by each model family.

use std::{any::Any, collections::BTreeMap, fmt, path::PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::Result;

/// High-level user-facing capability served by a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "camelCase")]
pub enum ModelCapability {
    /// Text generation / chat completions / responses.
    Chat,
    /// Text-to-speech synthesis & voice cloning.
    Tts,
    /// Automatic speech recognition & alignment.
    Asr,
    /// Music generation / composition.
    Music,
    /// Video generation.
    Video,
    /// Text-to-image generation (with optional runtime LoRA adapters).
    Image,
    /// Raster-to-SVG vectorization.
    Svg,
    /// Streaming automatic turn detection (e.g. Fish Audio Realtime1-Mini-ATD).
    TurnDetection,
    /// Full-duplex real-time speech-to-speech voice agent (`WS /v1/realtime`).
    Realtime,
    /// Structured System-1 decision / routing / guardrail scoring (`POST /v1/decide`).
    Decide,
    /// Dense vector embeddings (`POST /v1/embeddings`, `clade:DES-512`).
    Embed,
}

impl ModelCapability {
    /// Canonical lowercase slug for URL query filters and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Tts => "tts",
            Self::Asr => "asr",
            Self::Music => "music",
            Self::Video => "video",
            Self::Image => "image",
            Self::Svg => "svg",
            Self::TurnDetection => "turn-detection",
            Self::Realtime => "realtime",
            Self::Decide => "decide",
            Self::Embed => "embed",
        }
    }
}

/// Lifecycle state of a registered model inside [`crate::ModelManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ModelState {
    /// Registered in the catalog, weights not resident in GPU memory.
    Unloaded,
    /// Currently loading weights / pipelines on a blocking worker.
    Loading,
    /// Resident in GPU memory and ready to serve requests.
    Ready,
    /// Currently dropping GPU allocations and reclaiming memory.
    Unloading,
}

/// Static catalog entry describing a loadable model.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDescriptor {
    /// Stable model identifier exposed in `/v1/models` and CLI (e.g. `"qwen4-35b-a3b"`).
    pub id: String,
    /// Model family slug (e.g. `"qwen4"`, `"voxcpm"`, `"cohere-transcribe"`).
    pub family: String,
    /// Capabilities served by this model.
    pub capabilities: Vec<ModelCapability>,
    /// Conservative estimate of GPU working-set bytes required when loaded.
    pub estimated_bytes: u64,
    /// Optional local checkpoint directory or file path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_path: Option<PathBuf>,
    /// Optional default idle TTL in seconds (`None` inherits runtime default; `Some(0)` unloads
    /// immediately after each request; `Some(u64::MAX)` disables TTL expiry).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_keep_alive_s: Option<u64>,
}

/// Point-in-time runtime snapshot of a registered model for `tensa ps`, `/v1/runtime/models`,
/// and Studio UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSnapshot {
    /// Catalog descriptor.
    pub descriptor: ModelDescriptor,
    /// Current lifecycle state.
    pub state: ModelState,
    /// Resident GPU memory reported by the loaded model (0 when unloaded).
    pub allocated_bytes: u64,
    /// Number of in-flight requests currently pinning this model via [`crate::ModelLease`].
    pub active_leases: usize,
    /// Whether the operator explicitly pinned this model against LRU eviction and TTL expiry.
    pub pinned: bool,
    /// Active idle TTL in seconds (`None` = pinned / never auto-expire).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_alive_s: Option<u64>,
    /// Seconds elapsed since the last lease was released (`None` when unloaded or busy).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idle_seconds: Option<u64>,
    /// Unix timestamp (seconds) when the model finished loading.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loaded_at_unix_s: Option<u64>,
    /// Number of completed loads for this model in the current daemon lifetime (`0` indicates the
    /// next/current load is a first-time cold startup).
    #[serde(default)]
    pub load_count: u32,
    /// Unix timestamp (milliseconds) when the current `Loading` phase started.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loading_started_at_unix_ms: Option<u64>,
    /// Optional runtime key-value metadata reported by the loaded engine (e.g.
    /// `accelerator = "ane-hetero-fp16"`, `clade:DES-566`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub runtime_metadata: BTreeMap<String, String>,
}

/// Type-erased handle to a resident GPU model owned by [`crate::ModelManager`].
pub trait LoadedModel: fmt::Debug + Send + Sync + 'static {
    /// Approximate GPU memory footprint in bytes held by this model instance.
    fn memory_bytes(&self) -> u64;

    /// Capabilities served by this loaded instance.
    fn capabilities(&self) -> &[ModelCapability];

    /// Downcast escape hatch so capability handlers retrieve their concrete model engine.
    fn as_any(&self) -> &dyn Any;

    /// Optional runtime key-value metadata surfaced in [`ModelSnapshot::runtime_metadata`]
    /// (`clade:DES-566`).
    fn runtime_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }
}

/// Synchronous factory invoked on a blocking worker pool to load a model onto the shared GPU
/// backend.
pub trait ModelLoader: fmt::Debug + Send + Sync + 'static {
    /// Loads the model described by `desc` into GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`crate::RuntimeError`] if checkpoint files are missing or GPU allocation fails.
    fn load(&self, desc: &ModelDescriptor) -> Result<Box<dyn LoadedModel>>;
}
