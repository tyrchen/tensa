//! Open-Closed Principle (OCP) model capability plugin architecture for `tensa-server`
//! (`clade:RFC-109`).
//!
//! Each model family implements [`CapabilityPlugin`] to encapsulate:
//! 1. Local checkpoint discovery & on-demand [`tensa_runtime::ModelLoader`] registration.
//! 2. Capability advertisement & optional startup preload list.
//! 3. Optional extra `/v1/*` and root HTTP sub-routers.
//!
//! Adding a new model family requires zero modifications to
//! [`crate::build_unified_router_with_extensions`] or the daemon bootstrap loop — simply register a
//! new [`CapabilityPlugin`] into [`PluginRegistry`].
#![forbid(unsafe_code)]

use std::{fmt, path::Path};

use axum::Router;
use tensa_runtime::ModelManager;

use crate::{TensaServerState, host::StudioPanelDescriptor};

/// Extra Axum sub-routers and body-size overrides contributed by [`CapabilityPlugin`]s.
#[derive(Debug, Default)]
pub struct RouterExtensions {
    /// Additional sub-routers merged under `/v1`.
    pub v1_routers: Vec<Router>,
    /// Additional sub-routers merged at the HTTP root (e.g. `/metrics`).
    pub root_routers: Vec<Router>,
    /// Optional larger HTTP body limit requested by a plugin.
    pub max_body_bytes: Option<usize>,
}

/// Output returned by [`CapabilityPlugin::register`] when the plugin found and registered a model.
#[derive(Debug, Default)]
pub struct PluginRegistration {
    /// Model IDs registered into [`ModelManager`].
    pub registered_models: Vec<String>,
    /// Capability slugs advertised via endpoint discovery (e.g. `"chat"`, `"tts"`, `"svg"`).
    pub advertised_capabilities: Vec<String>,
    /// Model IDs that should be pre-loaded immediately when `--preload` is active.
    pub preload_models: Vec<String>,
    /// Optional extra `/v1` sub-router contributed by this plugin (for third-party / custom
    /// capability plugins beyond the built-in `/v1` routes).
    pub v1_router: Option<Router>,
    /// Optional extra root sub-router contributed by this plugin.
    pub root_router: Option<Router>,
    /// Optional HTTP request body limit override.
    pub max_body_bytes: Option<usize>,
    /// Optional extension UI panels surfaced in Studio (`clade:DES-566`).
    pub studio_panels: Vec<StudioPanelDescriptor>,
}

/// Mutable registration context passed to each [`CapabilityPlugin`] during daemon startup.
#[derive(Debug)]
pub struct PluginContext<'a> {
    /// Shared on-demand model manager.
    pub models: &'a ModelManager,
    /// Shared server state (plugins such as Qwen4 may attach specialized sub-state).
    pub server_state: &'a mut TensaServerState,
    /// Persistent local data directory (SQLite stores, artifacts, caches).
    pub data_dir: &'a Path,
    /// Default idle TTL in seconds for newly registered models.
    pub default_keep_alive_s: u64,
}

/// Open-Closed capability plugin interface implemented by every model family integrated into
/// `tensa`.
pub trait CapabilityPlugin: fmt::Debug + Send + Sync {
    /// Unique human-readable plugin name (e.g. `"qwen4"`, `"cohere-asr"`, `"unlimited-svg"`).
    fn name(&self) -> &'static str;

    /// Discovers local weights (if present), registers on-demand loaders on `ctx.models`, and
    /// optionally returns extra routers / capability declarations.
    ///
    /// Returning `Ok(None)` indicates no local weights were found for this plugin (not an error).
    ///
    /// # Errors
    /// Returns a human-readable error message if a configured checkpoint failed validation or
    /// initialization.
    fn register(&self, ctx: &mut PluginContext<'_>) -> Result<Option<PluginRegistration>, String>;
}

/// Aggregated result produced by [`PluginRegistry::register_all`].
#[derive(Debug, Default)]
pub struct AppliedPlugins {
    /// Deduplicated capability slugs advertised by all active plugins.
    pub advertised_capabilities: Vec<String>,
    /// All model IDs registered by active plugins.
    pub registered_models: Vec<String>,
    /// Model IDs opted into startup `--preload`.
    pub preload_models: Vec<String>,
    /// Router extensions contributed by plugins.
    pub extensions: RouterExtensions,
    /// Extension UI panels contributed by adapters and plugins (`clade:DES-566`).
    pub studio_panels: Vec<StudioPanelDescriptor>,
}

/// Ordered registry of [`CapabilityPlugin`] implementations.
#[derive(Debug, Default)]
pub struct PluginRegistry {
    plugins: Vec<Box<dyn CapabilityPlugin>>,
}

impl PluginRegistry {
    /// Creates an empty [`PluginRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a concrete [`CapabilityPlugin`] to the registry (builder style).
    #[must_use]
    pub fn with_plugin(mut self, plugin: impl CapabilityPlugin + 'static) -> Self {
        self.plugins.push(Box::new(plugin));
        self
    }

    /// Appends a boxed [`CapabilityPlugin`] to the registry.
    pub fn push(&mut self, plugin: Box<dyn CapabilityPlugin>) {
        self.plugins.push(plugin);
    }

    /// Number of registered plugins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    /// Returns `true` if no plugins are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// Runs every plugin's [`CapabilityPlugin::register`] hook in registration order and collects
    /// advertised capabilities, preload targets, and router extensions.
    ///
    /// # Errors
    /// Propagates the first fatal plugin initialization error with the plugin name attached.
    pub fn register_all(&self, ctx: &mut PluginContext<'_>) -> Result<AppliedPlugins, String> {
        let mut applied = AppliedPlugins::default();

        for plugin in &self.plugins {
            let Some(reg) = plugin
                .register(ctx)
                .map_err(|err| format!("plugin `{}` failed: {err}", plugin.name()))?
            else {
                continue;
            };
            applied.include(reg);
        }

        Ok(applied)
    }
}

impl AppliedPlugins {
    pub(crate) fn include(&mut self, reg: PluginRegistration) {
        for cap in reg.advertised_capabilities {
            if !self.advertised_capabilities.contains(&cap) {
                self.advertised_capabilities.push(cap);
            }
        }
        self.registered_models.extend(reg.registered_models);
        self.preload_models.extend(reg.preload_models);
        if let Some(v1) = reg.v1_router {
            self.extensions.v1_routers.push(v1);
        }
        if let Some(root) = reg.root_router {
            self.extensions.root_routers.push(root);
        }
        if let Some(limit) = reg.max_body_bytes {
            self.extensions.max_body_bytes = Some(
                self.extensions
                    .max_body_bytes
                    .map_or(limit, |cur| cur.max(limit)),
            );
        }
        self.studio_panels.extend(reg.studio_panels);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::routing::get;
    use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};

    use super::*;

    #[derive(Debug)]
    struct DummyDriver;

    impl MemoryDriver for DummyDriver {
        fn device_name(&self) -> String {
            "TestGPU".to_owned()
        }
        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Metal
        }
        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            16 * 1024 * 1024 * 1024
        }
        fn current_allocated_bytes(&self) -> u64 {
            0
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            f();
        }
    }

    #[derive(Debug)]
    struct CustomPlugin;

    impl CapabilityPlugin for CustomPlugin {
        fn name(&self) -> &'static str {
            "custom-embed"
        }

        fn register(
            &self,
            _ctx: &mut PluginContext<'_>,
        ) -> Result<Option<PluginRegistration>, String> {
            Ok(Some(PluginRegistration {
                registered_models: vec!["embed-v1".to_owned()],
                advertised_capabilities: vec!["embeddings".to_owned()],
                v1_router: Some(Router::new().route("/embeddings", get(|| async { "ok" }))),
                max_body_bytes: Some(256 * 1024 * 1024),
                ..PluginRegistration::default()
            }))
        }
    }

    #[test]
    fn test_should_register_custom_plugin_and_collect_extensions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let models = ModelManager::new(Arc::new(DummyDriver), RuntimeConfig::default());
        let jobs = JobManager::new();
        let artifacts = ArtifactStore::open(dir.path()).expect("artifact store");
        let mut state = TensaServerState::new(models.clone(), jobs, artifacts, "0.1.0");
        let registry = PluginRegistry::new().with_plugin(CustomPlugin);
        let mut ctx = PluginContext {
            models: &models,
            server_state: &mut state,
            data_dir: dir.path(),
            default_keep_alive_s: 300,
        };
        let applied = registry.register_all(&mut ctx).expect("register_all");
        assert_eq!(applied.registered_models, vec!["embed-v1"]);
        assert_eq!(applied.advertised_capabilities, vec!["embeddings"]);
        assert_eq!(applied.extensions.v1_routers.len(), 1);
        assert_eq!(applied.extensions.max_body_bytes, Some(256 * 1024 * 1024));
    }
}
