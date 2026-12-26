//! Engine startup progress events and lock-free runtime telemetry.
//!
//! The MLX worker thread owns every model, so callers cannot inspect it directly while a
//! synthesis is running. Instead the worker publishes a small set of atomics after each command,
//! and [`IndexTtsEngine::telemetry`](crate::core::engine::IndexTtsEngine::telemetry) reads them
//! without queueing behind in-flight GPU work.

use std::{
    path::PathBuf,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::core::models::CoreMetal;

/// Progress reported while [`IndexTtsEngine`](crate::core::engine::IndexTtsEngine) loads its
/// models.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "camelCase")]
#[non_exhaustive]
pub enum StartupEvent {
    /// The local model snapshot directory was resolved and verified.
    #[serde(rename_all = "camelCase")]
    ModelResolved {
        /// Resolved snapshot directory.
        model_dir: PathBuf,
    },
    /// One synthesis component finished loading onto the Metal GPU.
    #[serde(rename_all = "camelCase")]
    ComponentLoaded {
        /// Stable component name (`frontend`, `gpt`, `semantic_codec`, ...).
        component: &'static str,
        /// Load time for this component in milliseconds.
        elapsed_ms: f64,
    },
    /// All Stage 1..3 synthesis components are resident and the actor accepts commands.
    #[serde(rename_all = "camelCase")]
    EngineReady {
        /// Total model initialization time in milliseconds.
        elapsed_ms: f64,
    },
}

/// Callback receiving [`StartupEvent`]s from the worker thread during engine startup.
pub type StartupObserver = Box<dyn Fn(&StartupEvent) + Send>;

/// Point-in-time engine runtime state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct TelemetrySnapshot {
    /// Whether the Stage 0 voice extraction encoders are currently resident.
    pub voice_extractor_loaded: bool,
    /// Metal GPU allocator bytes in active use after the last completed command.
    pub active_memory_bytes: u64,
    /// Metal GPU allocator peak bytes observed since engine start.
    pub peak_memory_bytes: u64,
}

/// Worker-published runtime counters shared with every engine handle.
#[derive(Debug, Default)]
pub(crate) struct EngineTelemetry {
    voice_extractor_loaded: AtomicBool,
    active_memory_bytes: AtomicU64,
    peak_memory_bytes: AtomicU64,
}

impl EngineTelemetry {
    pub(crate) fn set_voice_extractor_loaded(&self, loaded: bool) {
        self.voice_extractor_loaded.store(loaded, Ordering::Relaxed);
    }

    /// Samples the Apple Metal GPU allocator. Must be called from the worker thread between
    /// commands.
    pub(crate) fn publish_memory(&self) {
        if let Ok(rt) = CoreMetal::shared() {
            let active = u64::try_from(rt.current_allocated_bytes()).unwrap_or(u64::MAX);
            self.active_memory_bytes.store(active, Ordering::Relaxed);
            self.peak_memory_bytes.fetch_max(active, Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            voice_extractor_loaded: self.voice_extractor_loaded.load(Ordering::Relaxed),
            active_memory_bytes: self.active_memory_bytes.load(Ordering::Relaxed),
            peak_memory_bytes: self.peak_memory_bytes.load(Ordering::Relaxed),
        }
    }
}
