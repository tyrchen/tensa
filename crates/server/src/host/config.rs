//! Common host configuration and model specification wrapper.

use std::{path::Path, sync::Arc, time::Duration};

#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa::Backend as _;

use super::{
    AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, ModelAdapter,
};

/// A shared handle to the platform's default GPU backend.
#[derive(Debug, Clone)]
pub struct Backend {
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    inner: Arc<tensa::DefaultBackend>,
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

    /// Returns a cloned handle to the underlying platform backend.
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    #[must_use]
    pub fn device(&self) -> Arc<tensa::DefaultBackend> {
        Arc::clone(&self.inner)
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

/// Type-erased wrapper around any [`ModelAdapter`] implementation.
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub(super) adapter: Arc<dyn ModelAdapter>,
    auto_discovered: bool,
}

impl<T: ModelAdapter> From<T> for ModelSpec {
    fn from(adapter: T) -> Self {
        Self::from_adapter(adapter)
    }
}

impl ModelSpec {
    /// Wraps any [`ModelAdapter`] implementation into a [`ModelSpec`].
    #[must_use]
    pub fn from_adapter(adapter: impl ModelAdapter) -> Self {
        Self {
            adapter: Arc::new(adapter),
            auto_discovered: false,
        }
    }

    /// Marks this specification as auto-discovered from a local cache rather than explicitly
    /// configured by the caller.
    ///
    /// During [`super::HostBuilder::build`], auto-discovered specifications that fail checkpoint
    /// validation or registration are logged at `warn` level and skipped instead of aborting
    /// startup.
    #[must_use]
    pub fn auto_discovered(mut self) -> Self {
        self.auto_discovered = true;
        self
    }

    /// Returns `true` when this specification was auto-discovered from a local cache.
    #[must_use]
    pub const fn is_auto_discovered(&self) -> bool {
        self.auto_discovered
    }

    /// Canonical ID, absent for services such as training and realtime composition.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.adapter.id()
    }

    /// Optional model family slug used in diagnostics.
    #[must_use]
    pub fn family(&self) -> Option<&str> {
        self.adapter.family()
    }

    /// Alternative names declared by the application.
    #[must_use]
    pub fn aliases(&self) -> &[String] {
        self.adapter.aliases()
    }

    /// Explicit local directory, absent for services without their own checkpoint.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.adapter.path()
    }

    /// Optional shared capability group declared by the adapter.
    #[must_use]
    pub fn capability_group(&self) -> Option<CapabilityGroup> {
        self.adapter.capability_group()
    }

    pub(super) fn is_chat(&self) -> bool {
        self.adapter.is_chat()
    }

    pub(super) fn supports_multiple_checkpoints(&self) -> bool {
        self.adapter.supports_multiple_checkpoints()
    }

    pub(super) fn mounts_shared_extension_router(&self) -> bool {
        self.adapter.mounts_shared_extension_router()
    }

    /// Checks options and local checkpoint layout without opening a device or loading weights.
    ///
    /// # Errors
    /// Returns a configuration or checkpoint error for invalid input.
    pub fn validate(&self) -> Result<(), HostError> {
        self.adapter.validate()
    }

    /// Invokes [`ModelAdapter::register`] with the given host registration context.
    ///
    /// # Errors
    /// Returns [`HostError`] if adapter registration fails.
    pub fn register_with(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        self.adapter.register(ctx)
    }
}
