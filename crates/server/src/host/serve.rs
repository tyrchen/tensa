//! Internal bridge for the CLI's existing discovery conventions. No discovery is
//! performed by the explicit host profile.

#[cfg(feature = "music")]
pub use ace_music_rs_core::{DEFAULT_MODEL_REPO as MUSIC_REPO, default_models_dir as music_dir};
#[cfg(feature = "asr")]
pub use cohere_transcribe::{FULL_MODEL, NANO_MODEL};
#[cfg(feature = "image")]
pub use flux_schnell_core::DEFAULT_MODEL_REPO as FLUX_REPO;
#[cfg(feature = "video")]
pub use ltx_pipeline::{
    default_models_dir as ltx_dir,
    models::{DIT_DISTILLED_REL, GEMMA_REL, HF_REPO_ID as LTX_REPO, VIDEO_VAE_CONV_REL},
};
#[cfg(feature = "svg")]
pub use unlimited_svg_core::DEFAULT_MODEL_REPO as SVG_REPO;
#[cfg(feature = "tts")]
pub use voxcpm_rs_core::expand_model_shorthand;

/// Find the default IndexTTS model using the original daemon resolver.
#[cfg(feature = "indextts")]
#[must_use]
pub fn index_tts_dir() -> Option<std::path::PathBuf> {
    index_tts_rs_core::models::resolve_model_dir(
        None,
        index_tts_rs_core::config::DEFAULT_MODEL_REPO,
    )
    .ok()
}

#[cfg(any(feature = "realtime", feature = "decide", feature = "embed"))]
pub use legacy::DaemonPlugin;

#[cfg(any(feature = "realtime", feature = "decide", feature = "embed"))]
mod legacy {
    use std::{path::PathBuf, sync::Arc};

    use crate::host::{
        Backend, Conversations, HostError, ModelSpec, PluginContext, PluginRegistration,
        RegistrationMode, config::Adapter,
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
    }

    impl From<DaemonPlugin> for ModelSpec {
        fn from(value: DaemonPlugin) -> Self {
            Self::from_legacy(Arc::new(value))
        }
    }

    impl Adapter for DaemonPlugin {
        fn route_group(&self) -> Option<crate::host::RouteGroup> {
            Some(match self {
                #[cfg(feature = "realtime")]
                Self::Realtime(..) => crate::host::RouteGroup::Realtime,
                #[cfg(feature = "decide")]
                Self::Decide(..) => crate::host::RouteGroup::StrandsDecider,
                #[cfg(feature = "embed")]
                Self::Embed(..) => crate::host::RouteGroup::EmbeddingGemma2,
            })
        }

        fn validate(&self) -> Result<(), HostError> {
            Err(HostError::InvalidConfiguration(
                "daemon discovery requires serve_compatibility".into(),
            ))
        }

        fn apply(
            &self,
            backend: &Backend,
            ctx: &mut PluginContext<'_>,
            mode: RegistrationMode,
            _: &Conversations,
        ) -> Result<PluginRegistration, HostError> {
            if mode != RegistrationMode::Serve {
                self.validate()?;
            }
            match self {
                #[cfg(feature = "realtime")]
                Self::Realtime(atd, thinker, tts) => {
                    use crate::CapabilityPlugin;
                    let plugin = crate::realtime::FishRealtimePlugin::new(
                        backend.inner.clone(),
                        atd.clone(),
                        thinker.clone(),
                        tts.clone(),
                    );
                    plugin
                        .register(ctx)
                        .map(Option::unwrap_or_default)
                        .map_err(|reason| HostError::Plugin {
                            name: plugin.name().into(),
                            reason,
                        })
                }
                #[cfg(feature = "decide")]
                Self::Decide(dir, id, adapters) => crate::decide::StrandsDeciderPlugin::new(
                    backend.inner.clone(),
                    dir.clone(),
                    id.clone(),
                )
                .with_adapters(adapters.clone())
                .register_with(ctx, mode),
                #[cfg(feature = "embed")]
                Self::Embed(dir, id, vision) => crate::embed::EmbeddingGemma2Plugin::new(
                    backend.inner.clone(),
                    dir.clone(),
                    id.clone(),
                    *vision,
                )
                .register_with(ctx, mode),
            }
        }
    }
}
