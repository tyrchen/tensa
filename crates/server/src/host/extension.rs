//! Supported plugin interfaces for third-party engines and routes.
//!
//! Implement [`CapabilityPlugin`] and pass it to [`super::HostBuilder::plugin`].
//! To add a managed model, call [`ModelManager::try_register_model`] on
//! `ctx.models` with a [`ModelDescriptor`] and [`ModelLoader`]. List its ID in
//! `registered_models` and keep the [`ModelLease`] alive during inference.
//! Routers are optional and must use paths distinct from existing handlers.
//!
//! ```
//! use tensa_server::host::{TensaHost, extension::{
//!     CapabilityPlugin, PluginContext, PluginRegistration,
//! }};
//!
//! #[derive(Debug)]
//! struct BuildInfo;
//!
//! impl CapabilityPlugin for BuildInfo {
//!     fn name(&self) -> &'static str { "build-info" }
//!
//!     fn register(&self, _: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String> {
//!         Ok(Some(PluginRegistration {
//!             advertised_capabilities: vec![self.name().into()],
//!             root_router: Some(axum::Router::new().route(
//!                 "/build", axum::routing::get(|| async { env!("CARGO_PKG_VERSION") }),
//!             )),
//!             ..Default::default()
//!         }))
//!     }
//! }
//!
//! let builder = TensaHost::builder().plugin(Box::new(BuildInfo));
//! ```

pub use tensa_runtime::{
    AcquireOptions, LoadedModel, ModelCapability, ModelDescriptor, ModelLease, ModelLoader,
    ModelManager, ModelSnapshot, ModelState, RuntimeError,
};

pub use crate::{CapabilityPlugin, PluginContext, PluginRegistration, RouterExtensions};
