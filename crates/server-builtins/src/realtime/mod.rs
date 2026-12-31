//! Fish Audio Realtime1-Mini full-duplex voice agent server plugin (`WS /v1/realtime`,
//! `WS /v1/atd/session`, and `POST /v1/realtime/chat`) reusing `VoxCPM2` for low-latency streaming
//! speech output (`clade:RFC-134`).
#![forbid(unsafe_code)]

mod audio_chat;
mod loaders;
mod ws;

use std::{path::PathBuf, sync::Arc};

use axum::{
    Router,
    routing::{get, post},
};
use tensa_runtime::{ModelCapability, ModelDescriptor, ModelManager};
use tensa_server::plugin::{CapabilityPlugin, PluginContext, PluginRegistration};

#[cfg(feature = "cosyvoice3")]
pub use self::loaders::CosyVoice3Talker;
pub use self::loaders::{
    FishAtdLoader, FishThinkerLoader, LoadedFishAtd, LoadedFishThinker, VoxCpmTalker,
};
use self::{
    audio_chat::post_realtime_audio_chat,
    ws::{ws_atd_upgrade, ws_realtime_upgrade},
};

/// Default catalog ID for `fishaudio/realtime1-mini-atd`.
pub const DEFAULT_ATD_MODEL_ID: &str = "fish-realtime1-mini-atd";
/// Default catalog ID for `fishaudio/realtime1-mini-thinker`.
pub const DEFAULT_THINKER_MODEL_ID: &str = "fish-realtime1-mini-thinker";
/// Default catalog ID for VoxCPM2 Talker.
pub const DEFAULT_TALKER_MODEL_ID: &str = "voxcpm2";

/// Shared state mounted on `/v1/realtime`, `/v1/atd/session`, and `/v1/realtime/chat`.
#[derive(Debug, Clone)]
pub struct RealtimeRouterState {
    pub(crate) models: ModelManager,
    pub(crate) atd_model_id: String,
    pub(crate) thinker_model_id: String,
    pub(crate) tts_model_id: String,
}

/// Builds the `/v1` sub-router exposing `WS /v1/realtime`, `WS /v1/atd/session`, and
/// `POST /v1/realtime/chat`.
pub fn realtime_v1_router(state: RealtimeRouterState) -> Router {
    Router::new()
        .route("/realtime", get(ws_realtime_upgrade))
        .route("/atd/session", get(ws_atd_upgrade))
        .route("/realtime/chat", post(post_realtime_audio_chat))
        .with_state(state)
}

/// Resolves the latest cached HuggingFace snapshot directory under `~/.cache/huggingface/hub`
/// for any of the candidate `org/repo` IDs (synchronous startup plugin discovery).
#[allow(clippy::disallowed_methods)]
fn find_hf_cached_snapshot(candidates: &[&str]) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    for repo_id in candidates {
        let folder = format!("models--{}", repo_id.replace('/', "--"));
        let snapshots = hub.join(&folder).join("snapshots");
        let Ok(entries) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.join("config.json").is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// Open-Closed [`CapabilityPlugin`] registering Fish Audio Realtime1-Mini (`ATD` + `Thinker`)
/// and mounting `WS /v1/realtime`, `WS /v1/atd/session`, and `POST /v1/realtime/chat`.
#[derive(Debug)]
pub struct FishRealtimePlugin {
    backend: Arc<tensa::DefaultBackend>,
    atd_model_dir: Option<PathBuf>,
    thinker_model_dir: Option<PathBuf>,
    atd_model_id: String,
    thinker_model_id: String,
    tts_model_id: String,
}

impl FishRealtimePlugin {
    /// Creates a new [`FishRealtimePlugin`].
    #[must_use]
    pub fn new(
        backend: Arc<tensa::DefaultBackend>,
        atd_model_dir: Option<PathBuf>,
        thinker_model_dir: Option<PathBuf>,
        tts_model_id: String,
    ) -> Self {
        Self {
            backend,
            atd_model_dir,
            thinker_model_dir,
            atd_model_id: DEFAULT_ATD_MODEL_ID.to_owned(),
            thinker_model_id: DEFAULT_THINKER_MODEL_ID.to_owned(),
            tts_model_id,
        }
    }
}

impl CapabilityPlugin for FishRealtimePlugin {
    fn name(&self) -> &'static str {
        "fish-realtime"
    }

    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
        let atd_dir = self
            .atd_model_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_FISH_ATD_DIR").map(PathBuf::from))
            .or_else(|| find_hf_cached_snapshot(&["fishaudio/realtime1-mini-atd"]));
        let thinker_dir = self
            .thinker_model_dir
            .clone()
            .or_else(|| std::env::var_os("TENSA_FISH_THINKER_DIR").map(PathBuf::from))
            .or_else(|| {
                find_hf_cached_snapshot(&[
                    "pratikgx/realtime1-mini-thinker-mlx-4bit",
                    "fishaudio/realtime1-mini-thinker",
                ])
            });

        let mut reg = PluginRegistration::default();
        if let Some(dir) = atd_dir.filter(|dir| dir.join("config.json").is_file()) {
            let desc = ModelDescriptor {
                id: self.atd_model_id.clone(),
                family: "fish-atd".into(),
                capabilities: vec![ModelCapability::TurnDetection],
                estimated_bytes: 10 << 30,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            };
            let loader = FishAtdLoader::new(self.backend.clone(), dir);
            ctx.models
                .try_register_model(desc, Arc::new(loader))
                .map_err(|err| err.to_string())?;
            reg.registered_models.push(self.atd_model_id.clone());
            reg.advertised_capabilities
                .push(ModelCapability::TurnDetection.as_str().to_owned());
        }
        if let Some(dir) = thinker_dir.filter(|dir| dir.join("config.json").is_file()) {
            let desc = ModelDescriptor {
                id: self.thinker_model_id.clone(),
                family: "fish-thinker".into(),
                capabilities: vec![ModelCapability::Chat, ModelCapability::Realtime],
                estimated_bytes: 21 << 30,
                source_path: Some(dir.clone()),
                default_keep_alive_s: Some(ctx.default_keep_alive_s),
            };
            let loader = FishThinkerLoader::new(self.backend.clone(), dir);
            ctx.models
                .try_register_model(desc, Arc::new(loader))
                .map_err(|err| err.to_string())?;
            reg.registered_models.push(self.thinker_model_id.clone());
            reg.advertised_capabilities
                .push(ModelCapability::Realtime.as_str().to_owned());
        }
        if reg.registered_models.is_empty() {
            return Ok(None);
        }

        let router_state = RealtimeRouterState {
            models: ctx.models.clone(),
            atd_model_id: self.atd_model_id.clone(),
            thinker_model_id: self.thinker_model_id.clone(),
            tts_model_id: self.tts_model_id.clone(),
        };
        reg.v1_router = Some(realtime_v1_router(router_state));
        Ok(Some(reg))
    }
}
