//! Internal bridge for the CLI's existing discovery conventions. No discovery is
//! performed by the explicit host profile.

#[cfg(feature = "music")]
pub use tensa_ace_music::core::{
    DEFAULT_MODEL_REPO as MUSIC_REPO, default_models_dir as music_dir,
};
#[cfg(feature = "asr")]
pub use tensa_cohere_asr::engine::{FULL_MODEL, NANO_MODEL};
#[cfg(feature = "image")]
pub use tensa_flux_schnell::DEFAULT_MODEL_REPO as FLUX_REPO;
#[cfg(feature = "video")]
pub use tensa_ltx::pipeline::{
    default_models_dir as ltx_dir,
    models::{DIT_DISTILLED_REL, GEMMA_REL, HF_REPO_ID as LTX_REPO, VIDEO_VAE_CONV_REL},
};
#[cfg(feature = "svg")]
pub use tensa_unlimited_svg::core::DEFAULT_MODEL_REPO as SVG_REPO;
#[cfg(feature = "tts")]
pub use tensa_voxcpm::core::expand_model_shorthand;

/// Find the default IndexTTS model using the original daemon resolver.
#[cfg(feature = "indextts")]
#[must_use]
pub fn index_tts_dir() -> Option<std::path::PathBuf> {
    tensa_index_tts::core::models::resolve_model_dir(
        None,
        tensa_index_tts::core::config::DEFAULT_MODEL_REPO,
    )
    .ok()
}

/// Find the default F5-TTS v1 Base model directory from local Tensa or HF caches.
#[cfg(feature = "f5tts")]
#[must_use]
pub fn f5_tts_dir() -> Option<std::path::PathBuf> {
    crate::f5tts::default_f5_model_dir()
}

/// Find the companion Vocos24k vocoder checkpoint for F5-TTS.
#[cfg(feature = "f5tts")]
#[must_use]
pub fn f5_tts_vocos_file(explicit: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    crate::f5tts::resolve_vocos_file(explicit)
}

#[cfg(any(
    feature = "realtime",
    feature = "decide",
    feature = "embed",
    feature = "rerank"
))]
pub use legacy::DaemonPlugin;

#[cfg(any(
    feature = "realtime",
    feature = "decide",
    feature = "embed",
    feature = "rerank"
))]
mod legacy {
    use std::path::PathBuf;

    #[cfg(feature = "realtime")]
    use tensa_server::CapabilityPlugin;
    use tensa_server::{
        PluginContext, PluginRegistration,
        host::{
            AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
            RegistrationMode,
        },
    };

    /// Daemon-only adapters with optional cache lookup and routes even on cache misses.
    #[derive(Debug)]
    pub enum DaemonPlugin {
        #[cfg(feature = "realtime")]
        Realtime(Option<PathBuf>, Option<PathBuf>, String),
        #[cfg(feature = "decide")]
        Decide(
            Option<PathBuf>,
            String,
            Vec<crate::decide::DeciderAdapterSpec>,
        ),
        #[cfg(feature = "embed")]
        Embed(Option<PathBuf>, String, bool),
        #[cfg(feature = "rerank")]
        Rerank(Option<PathBuf>, String),
    }

    fn plugin_to_adapter(reg: PluginRegistration) -> AdapterRegistration {
        let mut out = AdapterRegistration::default();
        out.registered_models = reg.registered_models;
        out.advertised_capabilities = reg.advertised_capabilities;
        out.preload_models = reg.preload_models;
        out.v1_router = reg.v1_router;
        out.root_router = reg.root_router;
        out.studio_panels = reg.studio_panels;
        out.max_body_bytes = reg.max_body_bytes;
        out
    }

    impl ModelAdapter for DaemonPlugin {
        fn capability_group(&self) -> Option<CapabilityGroup> {
            let slug = match self {
                #[cfg(feature = "realtime")]
                Self::Realtime(..) => CapabilityGroup::REALTIME,
                #[cfg(feature = "decide")]
                Self::Decide(..) => CapabilityGroup::DECIDE,
                #[cfg(feature = "embed")]
                Self::Embed(..) => CapabilityGroup::EMBED,
                #[cfg(feature = "rerank")]
                Self::Rerank(..) => "rerank",
            };
            CapabilityGroup::new(slug).ok()
        }

        fn supports_multiple_checkpoints(&self) -> bool {
            false
        }

        fn validate(&self) -> Result<(), HostError> {
            Err(HostError::InvalidConfiguration(
                "daemon discovery requires serve_compatibility".into(),
            ))
        }

        fn register(
            &self,
            ctx: &mut HostRegistrationContext<'_>,
        ) -> Result<AdapterRegistration, HostError> {
            if ctx.mode != RegistrationMode::Serve {
                self.validate()?;
            }
            let mut state_clone = ctx.server_state.clone();
            let ttl_s = ctx
                .default_keep_alive
                .as_secs()
                .saturating_add(u64::from(ctx.default_keep_alive.subsec_nanos() != 0));
            let mut pctx = PluginContext {
                models: ctx.models,
                server_state: &mut state_clone,
                data_dir: ctx.data_dir,
                default_keep_alive_s: ttl_s,
            };
            let reg = match self {
                #[cfg(feature = "realtime")]
                Self::Realtime(atd, thinker, tts) => {
                    let plugin = crate::realtime::FishRealtimePlugin::new(
                        ctx.backend.device(),
                        atd.clone(),
                        thinker.clone(),
                        tts.clone(),
                    );
                    plugin
                        .register(&mut pctx)
                        .map(Option::unwrap_or_default)
                        .map_err(|reason| HostError::Plugin {
                            name: plugin.name().into(),
                            reason,
                        })?
                }
                #[cfg(feature = "decide")]
                Self::Decide(dir, id, adapters) => crate::decide::StrandsDeciderPlugin::new(
                    ctx.backend.device(),
                    dir.clone(),
                    id.clone(),
                )
                .with_adapters(adapters.clone())
                .register_with(&mut pctx, ctx.mode)?,
                #[cfg(feature = "embed")]
                Self::Embed(dir, id, vision) => crate::embed::EmbeddingGemma2Plugin::new(
                    ctx.backend.device(),
                    dir.clone(),
                    id.clone(),
                    *vision,
                )
                .register_with(&mut pctx, ctx.mode)?,
                #[cfg(feature = "rerank")]
                Self::Rerank(dir, id) => {
                    crate::rerank::RerankPlugin::new(ctx.backend.device(), dir.clone(), id.clone())
                        .register_with(&mut pctx, ctx.mode)?
                }
            };
            Ok(plugin_to_adapter(reg))
        }
    }
}
