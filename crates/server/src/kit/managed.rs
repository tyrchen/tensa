//! Reusable checkpoint validation, on-demand [`ModelManager`] registration, and router-once
//! helpers shared by built-in and external [`crate::host::ModelAdapter`] implementations
//! (`clade:DES-566`).

use std::{collections::HashSet, path::PathBuf, sync::Arc};

use tensa_runtime::{ModelCapability, ModelDescriptor, ModelLoader, ModelManager};

use crate::{
    TensaServerState,
    host::{AdapterRegistration, HostError, HostRegistrationContext, KeepAlive},
};

/// Validated local checkpoint metadata shared by on-demand [`crate::host::ModelAdapter`] builders.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// Canonical model identifier.
    pub id: String,
    /// Local checkpoint directory path.
    pub dir: PathBuf,
    /// Additional routing aliases.
    pub aliases: Vec<String>,
    /// Idle eviction policy for this model slot.
    pub keep_alive: KeepAlive,
}

impl Checkpoint {
    /// Creates a new checkpoint descriptor with default empty aliases and [`KeepAlive::Inherit`].
    #[must_use]
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            dir: dir.into(),
            aliases: Vec::new(),
            keep_alive: KeepAlive::Inherit,
        }
    }

    /// Constructs a [`HostError::InvalidCheckpoint`] scoped to this checkpoint's ID and directory.
    #[must_use]
    pub fn invalid(&self, reason: impl ToString) -> HostError {
        HostError::InvalidCheckpoint {
            model: self.id.clone(),
            path: self.dir.clone(),
            reason: reason.to_string(),
        }
    }

    /// Validates names, directory existence, `required` files, and safetensors weight presence
    /// (`model.safetensors` or `model.safetensors.index.json`).
    ///
    /// # Errors
    /// Returns [`HostError`] if validation fails.
    pub fn validate_weights(&self, required: &[&str]) -> Result<(), HostError> {
        self.validate(required)?;
        if !self.dir.join("model.safetensors").is_file()
            && !self.dir.join("model.safetensors.index.json").is_file()
        {
            return Err(self.invalid("missing model weights or shard index"));
        }
        Ok(())
    }

    /// Validates keep-alive bounds, model/alias names, directory existence, and `required` files.
    ///
    /// # Errors
    /// Returns [`HostError`] if validation fails.
    pub fn validate(&self, required: &[&str]) -> Result<(), HostError> {
        if let KeepAlive::Idle(duration) = self.keep_alive
            && duration
                .as_secs()
                .saturating_add(u64::from(duration.subsec_nanos() != 0))
                == u64::MAX
        {
            return Err(HostError::InvalidConfiguration(
                "idle TTL collides with the never-expire sentinel".into(),
            ));
        }
        let mut names = HashSet::new();
        for name in std::iter::once(&self.id).chain(&self.aliases) {
            if name.is_empty()
                || name.len() > 256
                || name.trim() != name
                || name.contains(char::is_control)
            {
                return Err(HostError::InvalidConfiguration(format!(
                    "invalid model name {name:?}"
                )));
            }
            if !names.insert(name) {
                return Err(HostError::AliasConflict(name.clone()));
            }
        }
        if !self.dir.is_dir() {
            return Err(self.invalid("expected a local directory"));
        }
        for file in required {
            if !self.dir.join(file).is_file() {
                return Err(self.invalid(format!("missing {file}")));
            }
        }
        Ok(())
    }

    /// Resolves this checkpoint's idle TTL in seconds against an `inherited` default.
    #[must_use]
    pub fn ttl(&self, inherited: u64) -> u64 {
        match self.keep_alive {
            KeepAlive::Inherit => inherited,
            KeepAlive::Immediate => 0,
            KeepAlive::Idle(d) => d.as_secs().saturating_add(u64::from(d.subsec_nanos() != 0)),
            KeepAlive::Never => u64::MAX,
        }
    }

    /// Reads the inherited default keep-alive TTL (in seconds) from `ctx`.
    #[must_use]
    pub fn inherited_ttl_secs(ctx: &HostRegistrationContext<'_>) -> u64 {
        ctx.default_keep_alive
            .as_secs()
            .saturating_add(u64::from(ctx.default_keep_alive.subsec_nanos() != 0))
    }

    /// Registers an on-demand [`ModelLoader`] into `ctx.models` and returns a populated
    /// [`AdapterRegistration`].
    ///
    /// # Errors
    /// Returns [`HostError::DuplicateModelId`] if the checkpoint ID is already registered.
    pub fn register(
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

/// Ensures a family sub-router identified by `key` is mounted at most once across multiple
/// checkpoints in the same [`crate::host::TensaHost`].
pub fn mount_once(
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

/// Registers a [`ModelDescriptor`] + [`ModelLoader`] into `models`, converting duplicate IDs into
/// [`HostError::DuplicateModelId`].
///
/// # Errors
/// Returns [`HostError::DuplicateModelId`] when `descriptor.id` already exists.
pub fn insert_model(
    models: &ModelManager,
    descriptor: ModelDescriptor,
    loader: Arc<dyn ModelLoader>,
) -> Result<(), HostError> {
    let id = descriptor.id.clone();
    models
        .try_register_model(descriptor, loader)
        .map_err(|_| HostError::DuplicateModelId(id))
}

/// Generates a public checkpoint adapter builder struct and [`crate::host::ModelAdapter`] wiring
/// delegating validation and registration to `self.check()` and `self.install(ctx)`.
#[macro_export]
macro_rules! checkpoint {
    (
        $(#[$meta:meta])*
        $name:ident { $($field:ident : $ty:ty = $default:expr),* $(,)? }
        $(family $family:literal)?
        $(group $group:ident)?
        $(shared_ext $shared:literal)?
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        #[must_use]
        pub struct $name {
            source: $crate::kit::Checkpoint,
            $($field: $ty,)*
        }

        impl $name {
            /// Configures a local checkpoint with the family's default options.
            pub fn new(id: impl Into<String>, dir: impl Into<::std::path::PathBuf>) -> Self {
                Self {
                    source: $crate::kit::Checkpoint::new(id, dir),
                    $($field: $default,)*
                }
            }

            /// Declares another name for this checkpoint in the host catalog.
            pub fn alias(mut self, name: impl Into<String>) -> Self {
                self.source.aliases.push(name.into());
                self
            }

            /// Overrides the runtime slot's idle policy.
            pub fn keep_alive(mut self, policy: $crate::host::KeepAlive) -> Self {
                self.source.keep_alive = policy;
                self
            }
        }

        impl $crate::host::ModelAdapter for $name {
            $(
                fn family(&self) -> Option<&str> {
                    Some($family)
                }
            )?
            $(
                fn capability_group(&self) -> Option<$crate::host::CapabilityGroup> {
                    $crate::host::CapabilityGroup::new($crate::host::CapabilityGroup::$group).ok()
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
            fn path(&self) -> Option<&::std::path::Path> {
                Some(&self.source.dir)
            }
            fn validate(&self) -> Result<(), $crate::host::HostError> {
                self.check()
            }
            fn register(
                &self,
                ctx: &mut $crate::host::HostRegistrationContext<'_>,
            ) -> Result<$crate::host::AdapterRegistration, $crate::host::HostError> {
                self.install(ctx)
            }
        }
    };
}
