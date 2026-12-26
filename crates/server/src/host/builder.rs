//! Explicit initialization and validation of a host.

use std::{collections::HashSet, path::PathBuf, sync::Arc, time::Duration};

use axum::{Extension, Router};
use tensa_runtime::ModelManager;

use super::{
    AcquireOptions, ArtifactStore, Backend, CapabilityPlugin, HostError, JobManager, ModelSpec,
    PluginContext, RouteGroup, RuntimeConfig, ShutdownSignal, TensaHost, config::RegistrationMode,
    lifecycle::HostParts, metrics::Registry,
};
use crate::{
    AppliedPlugins, TensaServerState, build_unified_router_with_extensions,
    chat_catalog::ChatCatalog, chat_dispatch::DefaultChatModel,
};

/// Managed checkpoints to load before the host becomes available.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum Preload {
    /// Load only on first use.
    #[default]
    None,
    /// Load checkpoints recommended by their registration plugins.
    Recommended,
    /// Load these canonical IDs in order.
    Models(Vec<String>),
    /// Load all runtime slots, subject to ordinary admission and eviction.
    All,
}

/// Qwen conversation and Studio settings storage, opened only when Qwen is registered.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum Conversations {
    /// Use conversations.sqlite3 under the data directory.
    #[default]
    Default,
    /// Open an explicit SQLite database.
    Sqlite(PathBuf),
    /// Use a private in-memory SQLite database.
    InMemory,
    /// Disable persistence and conversation storage.
    Disabled,
}

/// Configuration for a single shared inference runtime. Setters apply in call order.
#[derive(Debug, Default)]
#[must_use]
pub struct HostBuilder {
    data_dir: Option<PathBuf>,
    backend: Option<Backend>,
    runtime: RuntimeConfig,
    jobs: Option<JobManager>,
    artifacts: Option<ArtifactStore>,
    conversations: Conversations,
    signal: ShutdownSignal,
    specs: Vec<ModelSpec>,
    plugins: Vec<Box<dyn CapabilityPlugin>>,
    default_chat_model: Option<String>,
    primary_qwen: Option<String>,
    primary_causal_lm: Option<String>,
    preload: Preload,
    fallback: Option<Router>,
    compatibility: bool,
}

impl HostBuilder {
    /// Sets the local store directory (default ./tensa-data).
    pub fn data_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.data_dir = Some(dir.into());
        self
    }

    /// Reuses an existing platform backend instead of opening one.
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Replaces all runtime settings.
    pub fn runtime(mut self, config: RuntimeConfig) -> Self {
        self.runtime = config;
        self
    }

    /// Overrides the shared device memory budget.
    pub fn memory_budget_bytes(mut self, bytes: u64) -> Self {
        self.runtime.memory_budget_bytes = Some(bytes);
        self
    }

    /// Sets the default model idle TTL.
    pub fn keep_alive(mut self, duration: Duration) -> Self {
        self.runtime.default_keep_alive = duration;
        self
    }

    /// Shares an existing job manager.
    pub fn jobs(mut self, jobs: JobManager) -> Self {
        self.jobs = Some(jobs);
        self
    }

    /// Shares an existing artifact store.
    pub fn artifacts(mut self, store: ArtifactStore) -> Self {
        self.artifacts = Some(store);
        self
    }

    /// Configures conversation persistence.
    pub fn conversations(mut self, store: Conversations) -> Self {
        self.conversations = store;
        self
    }

    /// Coordinates shutdown with the embedding application.
    pub fn shutdown_signal(mut self, signal: ShutdownSignal) -> Self {
        self.signal = signal;
        self
    }

    /// Appends a local model or service. Register components before compositions.
    pub fn register(mut self, model: impl Into<ModelSpec>) -> Self {
        self.specs.push(model.into());
        self
    }

    /// Appends registrations in iteration order.
    pub fn register_all(mut self, models: impl IntoIterator<Item = ModelSpec>) -> Self {
        self.specs.extend(models);
        self
    }

    /// Applies a custom capability after built-in registrations.
    pub fn plugin(mut self, plugin: Box<dyn CapabilityPlugin>) -> Self {
        self.plugins.push(plugin);
        self
    }

    /// Sets the canonical chat checkpoint for requests without a model. Required
    /// for multiple chat checkpoints outside daemon compatibility mode. A Causal LM
    /// default only applies to chat completions. Other endpoints require an explicit
    /// model when more than one eligible checkpoint remains.
    pub fn default_chat_model(mut self, id: impl Into<String>) -> Self {
        self.default_chat_model = Some(id.into());
        self
    }

    /// Selects the Qwen checkpoint for proprietary routes and implicit virtual aliases.
    /// Defaults to the first registered Qwen checkpoint.
    pub fn primary_qwen(mut self, id: impl Into<String>) -> Self {
        self.primary_qwen = Some(id.into());
        self
    }

    /// Selects the service for /v1/lm administration. Defaults to the first Causal LM.
    pub fn primary_causal_lm(mut self, id: impl Into<String>) -> Self {
        self.primary_causal_lm = Some(id.into());
        self
    }

    /// Selects startup model loading.
    pub fn preload(mut self, policy: Preload) -> Self {
        self.preload = policy;
        self
    }

    /// Merges an application fallback, such as a static Studio router.
    pub fn fallback(self, router: Router) -> Self {
        self.optional_fallback(Some(router))
    }

    /// Sets or clears the application fallback.
    pub fn optional_fallback(mut self, router: Option<Router>) -> Self {
        self.fallback = router;
        self
    }

    /// Uses daemon validation, stores, alias defaults and preload conventions.
    /// Does not install process signal handlers or advertise any endpoint.
    pub fn serve_compatibility(mut self) -> Self {
        self.compatibility = true;
        self
    }

    fn validate(&self) -> Result<(), HostError> {
        if self.signal.is_triggered() {
            return Err(HostError::ShuttingDown);
        }
        if self.runtime.watchdog_interval.is_zero() {
            return Err(HostError::InvalidConfiguration(
                "watchdog interval must be positive".into(),
            ));
        }
        let mut names = HashSet::new();
        for id in self.specs.iter().filter_map(ModelSpec::id) {
            if !names.insert(id) {
                return Err(HostError::DuplicateModelId(id.into()));
            }
        }
        let mut route_groups = std::collections::HashMap::new();
        for spec in &self.specs {
            if let Some(kind) = spec.0.route_group()
                && let Some(previous) = route_groups.insert(kind, spec.id())
                && (self.compatibility || previous.is_none() || spec.id().is_none())
            {
                return Err(HostError::InvalidConfiguration(format!(
                    "only one {kind:?} registration is supported"
                )));
            }
            for alias in spec.aliases() {
                if !names.insert(alias) {
                    return Err(HostError::AliasConflict(alias.clone()));
                }
            }
        }
        let chat = |spec: &&ModelSpec| {
            spec.0
                .route_group()
                .is_some_and(|group| RouteGroup::CHAT.contains(&group))
        };
        for (id, group) in [
            (&self.default_chat_model, None),
            (&self.primary_qwen, Some(RouteGroup::Qwen4)),
            (&self.primary_causal_lm, Some(RouteGroup::CausalLm)),
        ] {
            if let Some(id) = id
                && !self.specs.iter().filter(chat).any(|spec| {
                    spec.id() == Some(id.as_str())
                        && (group.is_none() || spec.0.route_group() == group)
                })
            {
                return Err(HostError::UnknownModel(id.clone()));
            }
        }
        if !self.compatibility {
            if self.default_chat_model.is_none() && self.specs.iter().filter(chat).count() > 1 {
                return Err(HostError::InvalidConfiguration(
                    "multiple chat checkpoints require default_chat_model".into(),
                ));
            }
            for spec in &self.specs {
                spec.validate()?;
            }
        }
        Ok(())
    }

    /// Validates local specifications, assembles the router, preloads models and
    /// starts one watchdog. Does not bind a listener.
    ///
    /// # Errors
    /// Returns the first configuration, backend, store, registration or loading failure.
    pub async fn build(self) -> Result<TensaHost, HostError> {
        if self.signal.is_triggered() {
            return Err(HostError::ShuttingDown);
        }
        let built = tokio::task::spawn_blocking(move || self.build_sync()).await??;
        let BuiltHost {
            mut parts,
            targets,
            options,
        } = built;

        let cleanup_standalone = async |parts: &mut HostParts| {
            #[cfg(feature = "train")]
            {
                parts.train.shutdown_all().await;
                for lm in &parts.causal_lms {
                    lm.shutdown().await;
                }
            }
            let _ = parts;
        };

        for id in targets {
            if parts.signal.is_triggered() {
                break;
            }
            tracing::info!(model = %id, "pre-loading model on startup");
            if let Err(err) = parts.models.preload(&id, options.clone()).await {
                parts.models.unload_all_idle().await;
                cleanup_standalone(&mut parts).await;
                return Err(err.into());
            }
        }
        if parts.signal.is_triggered() {
            parts.models.unload_all_idle().await;
            cleanup_standalone(&mut parts).await;
            return Err(HostError::ShuttingDown);
        }
        Ok(TensaHost::new(parts))
    }

    fn build_sync(self) -> Result<BuiltHost, HostError> {
        self.validate()?;
        let backend = match self.backend {
            Some(backend) => backend,
            None => Backend::open()?,
        };
        let ttl = self.runtime.default_keep_alive;
        let models = ModelManager::new(backend.driver()?, self.runtime);
        let dir = self
            .data_dir
            .unwrap_or_else(|| PathBuf::from("./tensa-data"));
        let artifacts = match self.artifacts {
            Some(store) => store,
            None => ArtifactStore::open(&dir).map_err(|source| HostError::ArtifactStore {
                path: dir.clone(),
                source,
            })?,
        };
        let jobs = self.jobs.unwrap_or_default();
        let mut state = TensaServerState::new(
            models.clone(),
            jobs.clone(),
            artifacts,
            env!("CARGO_PKG_VERSION"),
        );
        state.shutdown = self.signal.clone();
        let active_work = state.active_work.clone();
        let mut ctx = PluginContext {
            models: &models,
            server_state: &mut state,
            data_dir: &dir,
            default_keep_alive_s: ttl
                .as_secs()
                .saturating_add(u64::from(ttl.subsec_nanos() != 0)),
        };
        let mode = if self.compatibility {
            RegistrationMode::Serve
        } else {
            RegistrationMode::Explicit
        };
        let mut applied = AppliedPlugins::default();
        let use_catalog = !self.compatibility && !self.specs.is_empty();
        let mut catalog = ChatCatalog::default();
        let mut metrics = Registry::default();
        let mut mounted = HashSet::new();
        for spec in self.specs {
            let group = spec.0.route_group();
            let registration = if let Some(group) = group
                && RouteGroup::EXTENSIONS.contains(&group)
                && !mounted.insert(group)
            {
                RegistrationMode::Additional
            } else {
                mode
            };
            let reg = spec
                .0
                .apply(&backend, &mut ctx, registration, &self.conversations)?;
            if let Some(id) = spec.id() {
                metrics.record(id, group, ctx.server_state);
                if !self.compatibility {
                    catalog.record(
                        id,
                        group,
                        spec.aliases(),
                        ctx.server_state,
                        self.primary_qwen.as_deref(),
                        self.primary_causal_lm.as_deref(),
                    )?;
                }
            }
            applied.include(reg);
        }
        for plugin in self.plugins {
            if let Some(reg) = plugin
                .register(&mut ctx)
                .map_err(|reason| HostError::Plugin {
                    name: plugin.name().into(),
                    reason,
                })?
            {
                applied.include(reg);
            }
        }
        let mut ids = HashSet::new();
        for id in &applied.registered_models {
            if !ids.insert(id.as_str()) {
                return Err(HostError::DuplicateModelId(id.clone()));
            }
        }
        #[cfg(feature = "train")]
        if let Some(lm) = &state.causal_lm
            && ids.contains(lm.model_id())
        {
            return Err(HostError::DuplicateModelId(lm.model_id().into()));
        }
        if use_catalog {
            catalog.finish(&mut state)?;
        }
        #[cfg(feature = "train")]
        let train = state.train.clone();
        #[cfg(feature = "train")]
        let mut causal_lms = catalog.causal_lm_services();
        #[cfg(feature = "train")]
        if let Some(lm) = &state.causal_lm
            && !causal_lms
                .iter()
                .any(|existing| existing.model_id() == lm.model_id())
        {
            causal_lms.push(lm.clone());
        }
        let mut router =
            build_unified_router_with_extensions(state, applied.extensions, self.fallback);
        if use_catalog {
            catalog.default = self.default_chat_model;
            router = router.layer(Extension(Arc::new(catalog)));
        } else if let Some(id) = self.default_chat_model {
            router = router.layer(Extension(DefaultChatModel(id)));
        }
        let targets = match self.preload {
            Preload::None => Vec::new(),
            Preload::Recommended => applied.preload_models,
            Preload::Models(ids) => ids,
            Preload::All => models
                .list_models()
                .into_iter()
                .map(|m| m.descriptor.id)
                .collect(),
        };
        let options = AcquireOptions {
            keep_alive: self.compatibility.then_some(ttl),
            pin: false,
        };
        Ok(BuiltHost {
            parts: HostParts {
                router,
                models,
                jobs,
                active_work,
                signal: self.signal,
                capabilities: applied.advertised_capabilities,
                metrics,
                #[cfg(feature = "train")]
                train,
                #[cfg(feature = "train")]
                causal_lms,
            },
            targets,
            options,
        })
    }
}

struct BuiltHost {
    parts: HostParts,
    targets: Vec<String>,
    options: AcquireOptions,
}
