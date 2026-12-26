//! Common host configuration and registration interface.

use std::{fmt::Debug, path::Path, sync::Arc, time::Duration};

#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa::Backend as _;

use super::{
    AdapterRegistration, CapabilityGroup, Conversations, HostError, HostRegistrationContext,
    ModelAdapter, RegistrationMode,
};
use crate::{PluginContext, PluginRegistration};

/// A shared handle to the platform's default GPU backend.
#[derive(Debug, Clone)]
pub struct Backend {
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    pub(super) inner: Arc<tensa::DefaultBackend>,
}

impl Backend {
    pub(super) fn driver(&self) -> Result<Arc<dyn tensa_runtime::MemoryDriver>, HostError> {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        return Ok(Arc::new(tensa_runtime::BackendMemoryDriver::new(
            self.inner.clone(),
        )));
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        Err(HostError::Backend("requires Metal or CUDA".into()))
    }

    /// Opens the default platform device.
    ///
    /// # Errors
    /// Returns [`HostError::Backend`] if the device is unavailable.
    pub fn open() -> Result<Self, HostError> {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        {
            tensa::DefaultBackend::open()
                .map(|device| Self::from(Arc::new(device)))
                .map_err(|err| HostError::Backend(err.to_string()))
        }
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        Err(HostError::Backend("requires Metal or CUDA".into()))
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
impl From<Arc<tensa::DefaultBackend>> for Backend {
    fn from(inner: Arc<tensa::DefaultBackend>) -> Self {
        Self { inner }
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
impl From<Backend> for Arc<tensa::DefaultBackend> {
    fn from(backend: Backend) -> Self {
        backend.inner
    }
}

/// Idle eviction policy. Disabling expiry does not pin the model against LRU eviction.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeepAlive {
    /// Use the registration context's default.
    #[default]
    Inherit,
    /// Unload when the last lease ends.
    Immediate,
    /// Unload after this idle period, rounded up to whole seconds.
    Idle(Duration),
    /// Disable idle expiry.
    Never,
}

/// Shared routes contributed by built-ins. Other media handlers are mounted
/// independently of checkpoint registration by the platform router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RouteGroup {
    Qwen4,
    Gemma4,
    CausalLm,
    EmbeddingGemma2,
    StrandsDecider,
    #[cfg(feature = "realtime")]
    Realtime,
    #[cfg(feature = "train")]
    Training,
}

impl RouteGroup {
    pub(super) const CHAT: [Self; 3] = [Self::Qwen4, Self::Gemma4, Self::CausalLm];
    pub(super) const EXTENSIONS: [Self; 2] = [Self::EmbeddingGemma2, Self::StrandsDecider];
}

pub(super) trait Adapter: Debug + Send + Sync {
    fn route_group(&self) -> Option<crate::host::RouteGroup> {
        None
    }
    fn id(&self) -> Option<&str> {
        None
    }
    fn aliases(&self) -> &[String] {
        &[]
    }
    fn path(&self) -> Option<&Path> {
        None
    }
    fn validate(&self) -> Result<(), HostError>;
    fn apply(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
        conversations: &Conversations,
    ) -> Result<PluginRegistration, HostError>;
}

/// Opaque configuration of one checkpoint or service adapter.
#[derive(Debug, Clone)]
pub struct ModelSpec(pub(super) ModelSpecInner);

#[derive(Debug, Clone)]
pub(super) enum ModelSpecInner {
    #[allow(dead_code)]
    Legacy(Arc<dyn Adapter>),
    Ext(Arc<dyn ModelAdapter>),
}

impl ModelSpec {
    /// Wraps any [`ModelAdapter`] implementation into a [`ModelSpec`].
    #[must_use]
    pub fn from_adapter(adapter: impl ModelAdapter) -> Self {
        Self(ModelSpecInner::Ext(Arc::new(adapter)))
    }

    #[allow(dead_code)]
    pub(super) fn from_legacy(adapter: Arc<dyn Adapter>) -> Self {
        Self(ModelSpecInner::Legacy(adapter))
    }

    /// Canonical ID, absent for services such as training and realtime composition.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner.id(),
            ModelSpecInner::Ext(inner) => inner.id(),
        }
    }

    /// Alternative names declared by the application.
    #[must_use]
    pub fn aliases(&self) -> &[String] {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner.aliases(),
            ModelSpecInner::Ext(inner) => inner.aliases(),
        }
    }

    /// Explicit local directory, absent for services without their own checkpoint.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner.path(),
            ModelSpecInner::Ext(inner) => inner.path(),
        }
    }

    /// Optional shared capability group for external [`ModelAdapter`] specs.
    #[must_use]
    pub fn capability_group(&self) -> Option<CapabilityGroup> {
        match &self.0 {
            ModelSpecInner::Legacy(_) => None,
            ModelSpecInner::Ext(inner) => inner.capability_group(),
        }
    }

    pub(super) fn is_chat(&self) -> bool {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner
                .route_group()
                .is_some_and(|group| RouteGroup::CHAT.contains(&group)),
            ModelSpecInner::Ext(inner) => inner.is_chat(),
        }
    }

    pub(super) fn legacy_route_group(&self) -> Option<RouteGroup> {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner.route_group(),
            ModelSpecInner::Ext(_) => None,
        }
    }

    pub(super) fn register_ext(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<Option<AdapterRegistration>, HostError> {
        match &self.0 {
            ModelSpecInner::Ext(inner) => inner.register(ctx).map(Some),
            ModelSpecInner::Legacy(_) => Ok(None),
        }
    }

    /// Checks options and local checkpoint layout without opening a device or loading weights.
    ///
    /// # Errors
    /// Returns a configuration or checkpoint error for invalid input.
    pub fn validate(&self) -> Result<(), HostError> {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner.validate(),
            ModelSpecInner::Ext(inner) => inner.validate(),
        }
    }

    /// Registers an explicit local model. Register component models before compositions.
    ///
    /// # Errors
    /// Fails on invalid options, missing checkpoints, duplicate IDs or initialization errors.
    pub fn register(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
    ) -> Result<PluginRegistration, HostError> {
        self.validate()?;
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner.apply(
                backend,
                ctx,
                RegistrationMode::Explicit,
                &Conversations::Default,
            ),
            ModelSpecInner::Ext(_) => Err(HostError::InvalidConfiguration(
                "custom ModelAdapter specs must be registered through TensaHost::builder()".into(),
            )),
        }
    }

    /// Compatibility bridge for the daemon's existing discovery and lazy validation policy.
    #[doc(hidden)]
    pub fn register_for_serve(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
    ) -> Result<Option<PluginRegistration>, String> {
        match &self.0 {
            ModelSpecInner::Legacy(inner) => inner
                .apply(
                    backend,
                    ctx,
                    RegistrationMode::Serve,
                    &Conversations::Default,
                )
                .map(Some)
                .map_err(|err| err.to_string()),
            ModelSpecInner::Ext(_) => Err("custom ModelAdapter specs must be registered through \
                                           TensaHost::builder()"
                .into()),
        }
    }
}
