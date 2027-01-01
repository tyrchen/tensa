//! Opt-in built-in model family adapters and offline checkpoint detectors for
//! `tensa-server` (`clade:RFC-157`, `clade:DES-522`, `clade:DES-566`).
//!
//! Enable only the model family features you register (for example `features = ["qwen4"]` or
//! `features = ["gemma4", "asr"]`) while keeping `tensa-server` itself a zero-model-dependency
//! host kernel.
#![forbid(unsafe_code)]

// Internal implementation modules exposed with `#[doc(hidden)]` only where workspace integration
// tests or `tensa-cli` still reach inside; not part of the SemVer-stable public API.
#[cfg(feature = "asr")]
#[doc(hidden)]
pub mod asr;
#[cfg(feature = "blueprint")]
#[doc(hidden)]
pub mod blueprint_lm;
#[cfg(feature = "train")]
#[doc(hidden)]
pub mod causal_lm;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "blueprint",
    feature = "mla",
    feature = "train"
))]
pub(crate) mod chat_bridges;
#[cfg(any(
    feature = "nemotron",
    feature = "blueprint",
    feature = "mla",
    feature = "gemma4",
    feature = "train",
    feature = "inkling2",
    feature = "qwen4",
    test
))]
#[doc(hidden)]
pub mod chat_runtime;
#[cfg(feature = "cosyvoice3")]
#[doc(hidden)]
pub mod cosyvoice3;
#[cfg(feature = "decide")]
#[doc(hidden)]
pub mod decide;
#[cfg(any(feature = "nemotron", feature = "gemma4", test))]
pub(crate) mod decode_overlap;
pub mod detectors;
#[cfg(feature = "embed")]
#[doc(hidden)]
pub mod embed;
#[cfg(feature = "f5tts")]
pub(crate) mod f5tts;
#[cfg(feature = "gemma4")]
#[doc(hidden)]
pub mod gemma4;
#[cfg(feature = "hf_io")]
#[doc(hidden)]
pub mod hf_hub;
#[cfg(feature = "image")]
#[doc(hidden)]
pub mod image;
#[cfg(feature = "indextts")]
pub(crate) mod indextts;
#[cfg(feature = "inkling2")]
#[doc(hidden)]
pub mod inkling2;
#[cfg(feature = "llada3-live")]
#[doc(hidden)]
pub mod llada3_live;
#[cfg(feature = "mla")]
#[doc(hidden)]
pub mod mla_lm;
#[cfg(feature = "music")]
pub(crate) mod music;
#[cfg(feature = "music")]
pub(crate) mod music_groova;
#[cfg(feature = "nemotron")]
#[doc(hidden)]
pub mod nemotron;
pub mod plugin;
#[cfg(any(
    feature = "nemotron",
    feature = "blueprint",
    feature = "mla",
    feature = "gemma4",
    feature = "train",
    feature = "inkling2",
    feature = "qwen4",
    test
))]
pub mod prefix_cache;
#[cfg(feature = "qwen4")]
#[doc(hidden)]
pub mod qwen4;
#[cfg(feature = "realtime")]
#[doc(hidden)]
pub mod realtime;
#[cfg(any(feature = "rerank", test))]
#[doc(hidden)]
pub mod rerank;
#[doc(hidden)]
pub mod serve;
#[cfg(feature = "svg")]
pub(crate) mod svg;
#[cfg(feature = "train")]
#[doc(hidden)]
pub mod train;
#[cfg(feature = "train")]
pub(crate) mod train_dx;
#[cfg(feature = "train")]
pub(crate) mod train_extras;
#[cfg(feature = "train")]
pub(crate) mod train_feedback;
#[cfg(feature = "train")]
pub(crate) mod train_flywheel;
#[cfg(feature = "train")]
pub(crate) mod train_local_tracks;
#[cfg(feature = "train")]
pub(crate) mod train_worker;
#[cfg(feature = "tts")]
pub(crate) mod tts;
#[cfg(feature = "train")]
#[doc(hidden)]
pub mod universal_train;
#[cfg(feature = "video")]
pub(crate) mod video;
#[cfg(feature = "video")]
pub(crate) mod video_movieroll;

pub mod adapters;

/// Fixed CUDA Graph batch buckets (`{2, 4, 8, 16, 32}`) shared across continuous-batching serving
/// actors (Nemotron, Gemma 4, etc.): padding transient staggered batch sizes (`3, 5..7, 9..15,
/// 17..31`) up to the nearest startup-pre-captured bucket (clamped to `self.max_batch`) eliminates
/// mid-burst `cuGraphInstantiate` stalls.
#[cfg(all(feature = "cuda", any(feature = "nemotron", feature = "gemma4")))]
pub(crate) const fn cuda_graph_bucket(b: usize) -> usize {
    if b <= 2 {
        2
    } else if b <= 4 {
        4
    } else if b <= 8 {
        8
    } else if b <= 16 {
        16
    } else {
        32
    }
}

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "blueprint",
    feature = "mla",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "train"
))]
use std::sync::Arc;

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "blueprint",
    feature = "mla",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "realtime",
    feature = "llada3-live",
    feature = "decide",
    feature = "embed",
    feature = "rerank",
    feature = "train"
))]
pub use adapters::*;
use axum::Router;
pub use detectors::{
    ACE_MUSIC_REQUIRED_FILES, EncoderCheckpointKind, GROOVA_MUSIC_REQUIRED_FILES, all_detectors,
    detect_encoder_checkpoint, detect_encoder_checkpoint_with_hint, hf_cache,
    is_blueprint_lm_checkpoint, is_blueprint_lm_checkpoint_with_hint, is_mla_lm_checkpoint,
};
pub use plugin::{
    BiEncoderEmbedPlugin, BlueprintLmPlugin, CrossEncoderRerankPlugin, MlaLmPlugin,
    ModelFamilyPlugin, PluginRegisterCtx, PluginRegistry, ZImagePlugin, builtin_registry,
};
use tensa_server::{RouterExtensions, TensaServerState, build_unified_router_with_extensions};

/// Extension helpers attaching built-in model states onto a pure [`TensaServerState`].
#[doc(hidden)]
pub trait TensaServerStateExt: Sized {
    /// Attaches Qwen4 chat, health, metrics, and request-guard state.
    #[cfg(feature = "qwen4")]
    #[must_use]
    fn with_chat(self, chat: qwen4::AppState) -> Self;

    /// Attaches native Gemma 4 chat and metrics state.
    #[cfg(feature = "gemma4")]
    #[must_use]
    fn with_gemma_chat(self, gemma_chat: gemma4::Gemma4AppState) -> Self;

    /// Attaches native Inkling-2 chat and metrics state.
    #[cfg(feature = "inkling2")]
    #[must_use]
    fn with_inkling2_chat(self, inkling2_chat: inkling2::Inkling2AppState) -> Self;

    /// Attaches native Nemotron-H chat and metrics state.
    #[cfg(feature = "nemotron")]
    #[must_use]
    fn with_nemotron_chat(self, nemotron_chat: nemotron::NemotronAppState) -> Self;

    /// Attaches native declarative Blueprint LM chat and metrics state.
    #[cfg(feature = "blueprint")]
    #[must_use]
    fn with_blueprint_chat(self, blueprint_chat: blueprint_lm::BlueprintLmAppState) -> Self;

    /// Attaches native MLA-LM (`deepseek_v2` / `deepseek_v3` / `moonlight`) chat and metrics state.
    #[cfg(feature = "mla")]
    #[must_use]
    fn with_mla_chat(self, mla_chat: mla_lm::MlaLmAppState) -> Self;

    /// Attaches a custom interactive training session manager configuration.
    #[cfg(feature = "train")]
    #[must_use]
    fn with_train(self, train: train::TrainSessionManager) -> Self;

    /// Attaches a standalone dense Causal LM service.
    #[cfg(feature = "train")]
    #[must_use]
    fn with_causal_lm(self, causal_lm: causal_lm::CausalLmService) -> Self;
}

impl TensaServerStateExt for TensaServerState {
    #[cfg(feature = "qwen4")]
    fn with_chat(mut self, chat: qwen4::AppState) -> Self {
        let app = Arc::new(chat);
        self.insert_extension_arc(Arc::clone(&app));
        let backend = Arc::new(chat_bridges::Qwen4ChatBackend::new(Arc::clone(&app)));
        self.chat_backends.push(backend);
        self.health_contributors
            .push(Arc::new(chat_bridges::Qwen4HealthContributor::new(
                Arc::clone(&app),
            )));
        self.request_guards
            .push(Arc::new(chat_bridges::Qwen4RequestGuard::new(app)));
        self
    }

    #[cfg(feature = "gemma4")]
    fn with_gemma_chat(mut self, gemma_chat: gemma4::Gemma4AppState) -> Self {
        let app = Arc::new(gemma_chat);
        self.insert_extension_arc(Arc::clone(&app));
        self.chat_backends
            .push(Arc::new(chat_bridges::Gemma4ChatBackend::new(app)));
        self
    }

    #[cfg(feature = "inkling2")]
    fn with_inkling2_chat(mut self, inkling2_chat: inkling2::Inkling2AppState) -> Self {
        let app = Arc::new(inkling2_chat);
        self.insert_extension_arc(Arc::clone(&app));
        self.chat_backends
            .push(Arc::new(chat_bridges::Inkling2ChatBackend::new(app)));
        self
    }

    #[cfg(feature = "nemotron")]
    fn with_nemotron_chat(mut self, nemotron_chat: nemotron::NemotronAppState) -> Self {
        let app = Arc::new(nemotron_chat);
        self.insert_extension_arc(Arc::clone(&app));
        self.chat_backends
            .push(Arc::new(chat_bridges::NemotronChatBackend::new(app)));
        self
    }

    #[cfg(feature = "blueprint")]
    fn with_blueprint_chat(mut self, blueprint_chat: blueprint_lm::BlueprintLmAppState) -> Self {
        let app = Arc::new(blueprint_chat);
        self.insert_extension_arc(Arc::clone(&app));
        self.chat_backends
            .push(Arc::new(chat_bridges::BlueprintLmChatBackend::new(app)));
        self
    }

    #[cfg(feature = "mla")]
    fn with_mla_chat(mut self, mla_chat: mla_lm::MlaLmAppState) -> Self {
        let app = Arc::new(mla_chat);
        self.insert_extension_arc(Arc::clone(&app));
        self.chat_backends
            .push(Arc::new(chat_bridges::MlaLmChatBackend::new(app)));
        self
    }

    #[cfg(feature = "train")]
    fn with_train(mut self, train: train::TrainSessionManager) -> Self {
        let mgr = Arc::new(train);
        self.insert_extension_arc(Arc::clone(&mgr));
        self.chat_backends
            .push(Arc::new(chat_bridges::MountedTrainChatBackend::new(mgr)));
        self
    }

    #[cfg(feature = "train")]
    fn with_causal_lm(mut self, causal_lm: causal_lm::CausalLmService) -> Self {
        let svc = Arc::new(causal_lm);
        self.insert_extension_arc(Arc::clone(&svc));
        self.chat_backends
            .push(Arc::new(chat_bridges::CausalLmChatBackend::new(svc)));
        self
    }
}

/// Returns the [`train::TrainSessionManager`] attached to `state`, lazily inserting a default
/// instance on first use so standalone router tests behave identically to before.
#[cfg(feature = "train")]
#[doc(hidden)]
#[must_use]
pub fn train_manager(state: &TensaServerState) -> Arc<train::TrainSessionManager> {
    if let Some(mgr) = state.extension::<train::TrainSessionManager>() {
        return mgr;
    }
    let mgr = Arc::new(train::TrainSessionManager::default());
    state.insert_extension_arc(Arc::clone(&mgr));
    mgr
}

/// Returns the attached [`causal_lm::CausalLmService`] if present on `state`.
#[cfg(feature = "train")]
#[doc(hidden)]
#[must_use]
pub fn causal_lm_service(state: &TensaServerState) -> Option<Arc<causal_lm::CausalLmService>> {
    state.extension::<causal_lm::CausalLmService>()
}

/// Builds a full platform router with all compiled built-in capability sub-routers mounted.
///
/// Mirrors the pre-split `tensa_server::build_unified_router_with_extensions` convenience for
/// direct router construction in tests and daemon compatibility mode.
#[doc(hidden)]
pub fn build_full_platform_router(
    state: TensaServerState,
    extensions: RouterExtensions,
    studio_fallback: Option<Router>,
) -> Router {
    let extensions = apply_builtin_extensions(&state, extensions);
    build_unified_router_with_extensions(state, extensions, studio_fallback)
}

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "blueprint",
    feature = "mla",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "train"
))]
fn apply_builtin_extensions(
    state: &TensaServerState,
    mut extensions: RouterExtensions,
) -> RouterExtensions {
    #[cfg(feature = "qwen4")]
    if let Some(chat_state) = state.extension::<qwen4::AppState>() {
        let limit = chat_state.config.load().max_body_bytes;
        extensions.max_body_bytes = Some(
            extensions
                .max_body_bytes
                .map_or(limit, |cur| cur.max(limit)),
        );
        extensions
            .v1_routers
            .push(qwen4::build_proprietary_v1_router(
                chat_state.as_ref().clone(),
            ));
    }

    #[cfg(feature = "gemma4")]
    if let Some(gemma_state) = state.extension::<gemma4::Gemma4AppState>() {
        let limit = gemma_state.max_body_bytes;
        extensions.max_body_bytes = Some(
            extensions
                .max_body_bytes
                .map_or(limit, |cur| cur.max(limit)),
        );
    }

    #[cfg(feature = "inkling2")]
    if let Some(ink_state) = state.extension::<inkling2::Inkling2AppState>() {
        let limit = ink_state.max_body_bytes;
        extensions.max_body_bytes = Some(
            extensions
                .max_body_bytes
                .map_or(limit, |cur| cur.max(limit)),
        );
    }

    #[cfg(feature = "blueprint")]
    if let Some(bp_state) = state.extension::<blueprint_lm::BlueprintLmAppState>() {
        let limit = bp_state.max_body_bytes;
        extensions.max_body_bytes = Some(
            extensions
                .max_body_bytes
                .map_or(limit, |cur| cur.max(limit)),
        );
    }

    #[cfg(feature = "mla")]
    if let Some(mla_state) = state.extension::<mla_lm::MlaLmAppState>() {
        let limit = mla_state.max_body_bytes;
        extensions.max_body_bytes = Some(
            extensions
                .max_body_bytes
                .map_or(limit, |cur| cur.max(limit)),
        );
    }

    #[cfg(feature = "asr")]
    extensions
        .v1_routers
        .push(asr::build_asr_v1_router(state.clone()));

    #[cfg(feature = "tts")]
    extensions
        .v1_routers
        .push(tts::build_tts_v1_router(state.clone()));

    #[cfg(feature = "music")]
    extensions
        .v1_routers
        .push(music::build_music_v1_router(state.clone()));

    #[cfg(feature = "video")]
    extensions
        .v1_routers
        .push(video::build_video_v1_router(state.clone()));

    #[cfg(feature = "image")]
    extensions
        .v1_routers
        .push(image::build_image_v1_router(state.clone()));

    #[cfg(feature = "svg")]
    extensions
        .v1_routers
        .push(svg::build_svg_v1_router(state.clone()));

    #[cfg(feature = "train")]
    {
        extensions
            .v1_routers
            .push(train::build_train_v1_router(state.clone()));
        if causal_lm_service(state).is_some() {
            extensions
                .v1_routers
                .push(causal_lm::build_causal_lm_v1_router(state.clone(), false));
        } else {
            extensions
                .v1_routers
                .push(train::workbench::build_standalone_lm_router(state.clone()));
        }
    }

    extensions
}

#[cfg(not(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "blueprint",
    feature = "mla",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "video",
    feature = "image",
    feature = "svg",
    feature = "train"
)))]
fn apply_builtin_extensions(
    _state: &TensaServerState,
    extensions: RouterExtensions,
) -> RouterExtensions {
    extensions
}

/// Convenience alias mirroring the pre-split `build_platform_router` for direct router tests.
#[doc(hidden)]
pub fn build_platform_router(state: TensaServerState) -> Router {
    build_full_platform_router(state, RouterExtensions::default(), None)
}

/// Convenience alias mirroring the pre-split `build_unified_router` for direct router tests.
#[doc(hidden)]
pub fn build_unified_router(state: TensaServerState, studio_fallback: Option<Router>) -> Router {
    build_full_platform_router(state, RouterExtensions::default(), studio_fallback)
}
