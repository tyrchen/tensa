//! Registration helpers shared by the on-demand built-in model loaders.

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "tts",
    feature = "asr",
    feature = "image",
    feature = "music",
    feature = "svg",
    feature = "video"
))]
use tensa_runtime::ModelCapability;
use tensa_runtime::{ModelDescriptor, ModelLoader, ModelManager};

use super::*;

pub(super) fn mount_once(
    ctx: &mut HostRegistrationContext<'_>,
    key: &str,
    build: impl FnOnce(TensaServerState) -> axum::Router,
) -> Option<axum::Router> {
    let tag = format!("router:{key}");
    if ctx.family_state.contains_key(&tag) {
        return None;
    }
    ctx.family_state.insert(tag, Arc::new(()));
    Some(build(ctx.server_state.clone()))
}

impl Checkpoint {
    pub(super) fn ttl(&self, inherited: u64) -> u64 {
        match self.keep_alive {
            KeepAlive::Inherit => inherited,
            KeepAlive::Immediate => 0,
            KeepAlive::Idle(d) => d.as_secs().saturating_add(u64::from(d.subsec_nanos() != 0)),
            KeepAlive::Never => u64::MAX,
            _ => inherited,
        }
    }

    pub(super) fn inherited_ttl_secs(ctx: &HostRegistrationContext<'_>) -> u64 {
        ctx.default_keep_alive
            .as_secs()
            .saturating_add(u64::from(ctx.default_keep_alive.subsec_nanos() != 0))
    }

    #[cfg(any(
        feature = "qwen4",
        feature = "gemma4",
        feature = "inkling2",
        feature = "nemotron",
        feature = "tts",
        feature = "asr",
        feature = "image",
        feature = "music",
        feature = "svg",
        feature = "video"
    ))]
    pub(super) fn register(
        &self,
        ctx: &HostRegistrationContext<'_>,
        family: &str,
        capability: ModelCapability,
        estimated_bytes: u64,
        loader: impl ModelLoader,
    ) -> Result<AdapterRegistration, HostError> {
        let mut capabilities = vec![capability];
        if capability == ModelCapability::Realtime {
            capabilities.insert(0, ModelCapability::Chat);
        }
        let descriptor = ModelDescriptor {
            id: self.id.clone(),
            family: family.to_owned(),
            capabilities,
            estimated_bytes,
            source_path: (!self.dir.as_os_str().is_empty()).then(|| self.dir.clone()),
            default_keep_alive_s: Some(self.ttl(Self::inherited_ttl_secs(ctx))),
        };
        insert_model(ctx.models, descriptor, Arc::new(loader))?;
        tracing::info!(
            model = %self.id,
            family,
            dir = %self.dir.display(),
            estimated_bytes,
            "registered on-demand model"
        );
        let mut reg = AdapterRegistration::default();
        reg.registered_models.push(self.id.clone());
        reg.advertised_capabilities
            .push(capability.as_str().to_owned());
        if capability == ModelCapability::Chat {
            reg.preload_models.push(self.id.clone());
        }
        Ok(reg)
    }
}

pub(crate) fn insert_model(
    models: &ModelManager,
    descriptor: ModelDescriptor,
    loader: Arc<dyn ModelLoader>,
) -> Result<(), HostError> {
    let id = descriptor.id.clone();
    models
        .try_register_model(descriptor, loader)
        .map_err(|_| HostError::DuplicateModelId(id))
}

// Generate identical public checkpoint builders and ModelAdapter wiring once.
macro_rules! checkpoint {
    (
        $(#[$meta:meta])*
        $name:ident { $($field:ident : $ty:ty = $default:expr),* $(,)? }
        $(group $group:ident)?
        $(shared_ext $shared:literal)?
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        #[must_use]
        pub struct $name {
            source: Checkpoint,
            $($field: $ty,)*
        }

        impl $name {
            /// Configures a local checkpoint with the family's default options.
            pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
                Self {
                    source: Checkpoint {
                        id: id.into(),
                        dir: dir.into(),
                        aliases: Vec::new(),
                        keep_alive: KeepAlive::Inherit,
                    },
                    $($field: $default,)*
                }
            }

            /// Declares another name for this checkpoint in the host catalog.
            pub fn alias(mut self, name: impl Into<String>) -> Self {
                self.source.aliases.push(name.into());
                self
            }

            /// Overrides the runtime slot's idle policy.
            pub fn keep_alive(mut self, policy: KeepAlive) -> Self {
                self.source.keep_alive = policy;
                self
            }
        }

        impl ModelAdapter for $name {
            $(
                fn capability_group(&self) -> Option<CapabilityGroup> {
                    CapabilityGroup::new(CapabilityGroup::$group).ok()
                }
            )?
            $(
                fn mounts_shared_extension_router(&self) -> bool {
                    $shared
                }
            )?
            fn id(&self) -> Option<&str> {
                Some(&self.source.id)
            }
            fn aliases(&self) -> &[String] {
                &self.source.aliases
            }
            fn path(&self) -> Option<&Path> {
                Some(&self.source.dir)
            }
            fn validate(&self) -> Result<(), HostError> {
                self.check()
            }
            fn register(
                &self,
                ctx: &mut HostRegistrationContext<'_>,
            ) -> Result<AdapterRegistration, HostError> {
                self.install(ctx)
            }
        }
    };
}
