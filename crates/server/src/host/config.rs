//! Common host configuration and registration interface.

use std::{fmt::Debug, path::Path, sync::Arc, time::Duration};

#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa::Backend as _;

use super::{Conversations, HostError};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegistrationMode {
    Explicit,
    // An additional checkpoint sharing an already mounted capability router.
    Additional,
    Serve,
}

/// Opaque configuration of one built-in checkpoint or service.
#[derive(Debug, Clone)]
pub struct ModelSpec(pub(super) Arc<dyn Adapter>);

impl ModelSpec {
    /// Canonical ID, absent for services such as training and realtime composition.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.0.id()
    }

    /// Alternative names declared by the application.
    #[must_use]
    pub fn aliases(&self) -> &[String] {
        self.0.aliases()
    }

    /// Explicit local directory, absent for services without their own checkpoint.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.0.path()
    }

    /// Checks options and local checkpoint layout without opening a device or loading weights.
    ///
    /// # Errors
    /// Returns a configuration or checkpoint error for invalid input.
    pub fn validate(&self) -> Result<(), HostError> {
        self.0.validate()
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
        self.0.apply(
            backend,
            ctx,
            RegistrationMode::Explicit,
            &Conversations::Default,
        )
    }

    /// Compatibility bridge for the daemon's existing discovery and lazy validation policy.
    #[doc(hidden)]
    pub fn register_for_serve(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
    ) -> Result<Option<PluginRegistration>, String> {
        self.0
            .apply(
                backend,
                ctx,
                RegistrationMode::Serve,
                &Conversations::Default,
            )
            .map(Some)
            .map_err(|err| err.to_string())
    }
}
