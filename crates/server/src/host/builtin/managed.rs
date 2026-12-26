//! Registration shared by the on-demand loaders.

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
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

impl Checkpoint {
    pub(super) fn ttl(&self, inherited: u64) -> u64 {
        match self.keep_alive {
            KeepAlive::Inherit => inherited,
            KeepAlive::Immediate => 0,
            KeepAlive::Idle(d) => d.as_secs().saturating_add(u64::from(d.subsec_nanos() != 0)),
            KeepAlive::Never => u64::MAX,
        }
    }

    #[cfg(any(
        feature = "qwen4",
        feature = "gemma4",
        feature = "tts",
        feature = "asr",
        feature = "image",
        feature = "music",
        feature = "svg",
        feature = "video"
    ))]
    pub(super) fn register(
        &self,
        ctx: &PluginContext<'_>,
        mode: RegistrationMode,
        family: &str,
        capability: ModelCapability,
        estimated_bytes: u64,
        loader: impl ModelLoader,
    ) -> Result<PluginRegistration, HostError> {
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
            default_keep_alive_s: Some(self.ttl(ctx.default_keep_alive_s)),
        };
        mode.insert(ctx.models, descriptor, Arc::new(loader))?;
        tracing::info!(model = %self.id, family, dir = %self.dir.display(), estimated_bytes, "registered on-demand model");
        Ok(PluginRegistration {
            registered_models: vec![self.id.clone()],
            advertised_capabilities: vec![capability.as_str().to_owned()],
            preload_models: if capability == ModelCapability::Chat {
                vec![self.id.clone()]
            } else {
                Vec::new()
            },
            ..PluginRegistration::default()
        })
    }
}

impl RegistrationMode {
    pub(crate) fn insert(
        self,
        models: &ModelManager,
        descriptor: ModelDescriptor,
        loader: Arc<dyn ModelLoader>,
    ) -> Result<(), HostError> {
        let id = descriptor.id.clone();
        models
            .try_register_model(descriptor, loader)
            .map_err(|_| HostError::DuplicateModelId(id))
    }
}

// Generate the identical public checkpoint builders and type erasure once.
// Family-specific validation and loader construction stay in ordinary Rust methods.
macro_rules! checkpoint {
    ($(#[$meta:meta])* $name:ident { $($field:ident : $ty:ty = $default:expr),* $(,)? } $(with $store:ident)? $(route_group $kind:ident)?) => {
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
                        id: id.into(), dir: dir.into(), aliases: Vec::new(),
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

        impl From<$name> for ModelSpec {
            fn from(spec: $name) -> Self { Self::from_legacy(Arc::new(spec)) }
        }
        impl Adapter for $name {
            $(fn route_group(&self) -> Option<crate::host::RouteGroup> { Some(crate::host::RouteGroup::$kind) })?
            fn id(&self) -> Option<&str> { Some(&self.source.id) }
            fn aliases(&self) -> &[String] { &self.source.aliases }
            fn path(&self) -> Option<&Path> { Some(&self.source.dir) }
            fn validate(&self) -> Result<(), HostError> { self.check() }
            fn apply(&self, backend: &Backend, ctx: &mut PluginContext<'_>, mode: RegistrationMode, conversations: &Conversations)
                -> Result<PluginRegistration, HostError> {
                let _ = conversations;
                $(let $store = conversations;)?
                self.install(backend, ctx, mode $(, $store)?)
            }
        }
    };
}

#[cfg(all(test, feature = "music"))]
mod tests {
    use std::time::Duration;

    use tensa::cpu::CpuContext;
    use tensa_runtime::{
        ArtifactStore, BackendMemoryDriver, JobManager, LoadedModel, RuntimeConfig, RuntimeError,
    };

    use super::*;
    use crate::TensaServerState;

    #[derive(Debug)]
    struct UnavailableLoader;

    impl ModelLoader for UnavailableLoader {
        fn load(&self, _: &ModelDescriptor) -> Result<Box<dyn LoadedModel>, RuntimeError> {
            Err(RuntimeError::InvalidArgument(
                "unexpected eager load".into(),
            ))
        }
    }

    #[test]
    fn test_should_register_lazily_and_keep_the_first_policy_on_duplicate()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let driver = BackendMemoryDriver::new(Arc::new(CpuContext::new()));
        let models = ModelManager::new(Arc::new(driver), RuntimeConfig::default());
        let mut state = TensaServerState::new(
            models.clone(),
            JobManager::new(),
            ArtifactStore::open(dir.path())?,
            "test",
        );
        let ctx = PluginContext {
            models: &models,
            server_state: &mut state,
            data_dir: dir.path(),
            default_keep_alive_s: 17,
        };
        let register = |policy| {
            let source = Checkpoint {
                id: "music".into(),
                dir: dir.path().into(),
                aliases: vec![],
                keep_alive: policy,
            };
            source.register(
                &ctx,
                RegistrationMode::Explicit,
                "ace-music",
                ModelCapability::Music,
                7_200 << 20,
                UnavailableLoader,
            )
        };
        let result = register(KeepAlive::Idle(Duration::from_millis(1500)))?;
        assert!(result.preload_models.is_empty());
        assert_eq!(result.advertised_capabilities, ["music"]);
        assert!(
            matches!(register(KeepAlive::Immediate), Err(HostError::DuplicateModelId(id)) if id == "music")
        );
        let snapshots = models.list_models();
        let [model] = snapshots.as_slice() else {
            return Err("expected one model".into());
        };
        assert_eq!(model.descriptor.default_keep_alive_s, Some(2));
        assert_eq!(model.load_count, 0);
        Ok(())
    }
}
