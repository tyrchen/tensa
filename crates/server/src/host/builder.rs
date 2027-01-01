//! Explicit initialization and validation of a pure [`TensaHost`].

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use axum::{Extension, Router};
use tensa_runtime::ModelManager;

use super::{
    AcquireOptions, ArtifactStore, Backend, CapabilityGroup, CapabilityPlugin, HostAuthPolicy,
    HostError, HostRateLimitPolicy, HostRegistrationContext, JobManager, ModelAdapter, ModelSpec,
    PluginContext, RegistrationMode, RequestGuard, RuntimeConfig, ShutdownHook, ShutdownSignal,
    TensaHost, lifecycle::HostParts, metrics::Registry,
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
    /// Load checkpoints recommended by their registration adapters.
    Recommended,
    /// Load these canonical IDs in order.
    Models(Vec<String>),
    /// Load all runtime slots, subject to ordinary admission and eviction.
    All,
}

/// Conversation and settings storage preference passed to adapters during registration.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum Conversations {
    /// Use `conversations.sqlite3` under the data directory.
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
    request_guards: Vec<Arc<dyn RequestGuard>>,
    shutdown_hooks: Vec<Box<dyn ShutdownHook>>,
    default_chat_model: Option<String>,
    primaries: HashMap<String, String>,
    preload: Preload,
    fallback: Option<Router>,
    compatibility: bool,
    version: Option<&'static str>,
}

impl HostBuilder {
    /// Sets the local store directory (default `./tensa-data`).
    pub fn data_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.data_dir = Some(dir.into());
        self
    }

    /// Overrides the server/product version reported by `/health` and mounted plugins
    /// (defaults to `tensa-server`'s crate version).
    pub fn version(mut self, version: &'static str) -> Self {
        self.version = Some(version);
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

    /// Appends a local model or service adapter. Register components before compositions.
    pub fn register(mut self, model: impl Into<ModelSpec>) -> Self {
        self.specs.push(model.into());
        self
    }

    /// Appends any [`ModelAdapter`] implementation directly.
    pub fn register_adapter(mut self, adapter: impl ModelAdapter) -> Self {
        self.specs.push(ModelSpec::from_adapter(adapter));
        self
    }

    /// Appends registrations in iteration order.
    pub fn register_all(mut self, models: impl IntoIterator<Item = ModelSpec>) -> Self {
        self.specs.extend(models);
        self
    }

    /// Applies a custom [`CapabilityPlugin`] after adapter registrations.
    pub fn plugin(mut self, plugin: Box<dyn CapabilityPlugin>) -> Self {
        self.plugins.push(plugin);
        self
    }

    /// Attaches a host-level constant-time API key authentication guard on unified chat routes.
    pub fn auth(mut self, policy: HostAuthPolicy) -> Self {
        self.request_guards.push(Arc::new(policy));
        self
    }

    /// Attaches a host-level GCRA rate limiter on unified chat routes.
    pub fn rate_limit(mut self, policy: HostRateLimitPolicy) -> Self {
        self.request_guards.push(Arc::new(policy));
        self
    }

    /// Attaches a custom pre-body [`RequestGuard`] on unified chat routes.
    pub fn request_guard(mut self, guard: Arc<dyn RequestGuard>) -> Self {
        self.request_guards.push(guard);
        self
    }

    /// Registers a deterministic [`ShutdownHook`] executed in LIFO order on host shutdown or build
    /// rollback.
    pub fn shutdown_hook(mut self, hook: Box<dyn ShutdownHook>) -> Self {
        self.shutdown_hooks.push(hook);
        self
    }

    /// Sets the canonical chat checkpoint for requests without a model. Required for multiple chat
    /// checkpoints outside daemon compatibility mode.
    pub fn default_chat_model(mut self, id: impl Into<String>) -> Self {
        self.default_chat_model = Some(id.into());
        self
    }

    /// Designates the primary checkpoint for a specific [`CapabilityGroup`] (e.g.
    /// [`CapabilityGroup::QWEN4`] or [`CapabilityGroup::CAUSAL_LM`]).
    pub fn primary_for(mut self, group: CapabilityGroup, id: impl Into<String>) -> Self {
        self.primaries.insert(group.as_str().to_owned(), id.into());
        self
    }

    /// Selects the primary Qwen checkpoint for proprietary routes and implicit virtual aliases.
    pub fn primary_qwen(mut self, id: impl Into<String>) -> Self {
        self.primaries
            .insert(CapabilityGroup::QWEN4.to_owned(), id.into());
        self
    }

    /// Selects the primary Causal LM service for `/v1/lm/*` administration.
    pub fn primary_causal_lm(mut self, id: impl Into<String>) -> Self {
        self.primaries
            .insert(CapabilityGroup::CAUSAL_LM.to_owned(), id.into());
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
        let mut groups = HashMap::new();
        for spec in &self.specs {
            if let Some(group) = spec.capability_group()
                && let Some(previous) = groups.insert(group.clone(), spec.id())
                && (!spec.supports_multiple_checkpoints()
                    || self.compatibility
                    || previous.is_none()
                    || spec.id().is_none())
            {
                return Err(HostError::InvalidConfiguration(format!(
                    "only one `{}` registration is supported",
                    group.as_str()
                )));
            }
            for alias in spec.aliases() {
                if !names.insert(alias) {
                    return Err(HostError::AliasConflict(alias.clone()));
                }
            }
        }
        let chat = |spec: &&ModelSpec| spec.is_chat();
        if let Some(id) = &self.default_chat_model
            && !self
                .specs
                .iter()
                .filter(chat)
                .any(|spec| spec.id() == Some(id.as_str()))
        {
            return Err(HostError::UnknownModel(id.clone()));
        }
        for (group_slug, id) in &self.primaries {
            if !self.specs.iter().any(|spec| {
                spec.id() == Some(id.as_str())
                    && spec
                        .capability_group()
                        .is_some_and(|g| g.as_str() == group_slug)
            }) {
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
                if !spec.is_auto_discovered() {
                    spec.validate()?;
                }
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
        let built = match tokio::task::spawn_blocking(move || self.build_sync()).await? {
            Ok(built) => built,
            Err(BuildSyncFailure { err, hooks }) => {
                for hook in hooks.into_iter().rev() {
                    hook.shutdown().await;
                }
                return Err(err);
            }
        };
        let BuiltHost {
            mut parts,
            targets,
            options,
        } = built;

        let cleanup_hooks = async |parts: &mut HostParts| {
            for hook in std::mem::take(&mut parts.shutdown_hooks).into_iter().rev() {
                hook.shutdown().await;
            }
        };

        for id in targets {
            if parts.signal.is_triggered() {
                break;
            }
            tracing::info!(model = %id, "pre-loading model on startup");
            if let Err(err) = parts.models.preload(&id, options.clone()).await {
                parts.models.unload_all_idle().await;
                cleanup_hooks(&mut parts).await;
                return Err(err.into());
            }
        }
        if parts.signal.is_triggered() {
            parts.models.unload_all_idle().await;
            cleanup_hooks(&mut parts).await;
            return Err(HostError::ShuttingDown);
        }
        Ok(TensaHost::new(parts))
    }

    fn build_sync(mut self) -> Result<BuiltHost, BuildSyncFailure> {
        let mut shutdown_hooks = std::mem::take(&mut self.shutdown_hooks);
        let fail =
            |err: HostError, hooks: Vec<Box<dyn ShutdownHook>>| BuildSyncFailure { err, hooks };
        if let Err(err) = self.validate() {
            return Err(fail(err, shutdown_hooks));
        }
        let backend = match self.backend {
            Some(backend) => backend,
            None => match Backend::open() {
                Ok(b) => b,
                Err(err) => return Err(fail(err, shutdown_hooks)),
            },
        };
        let ttl = self.runtime.default_keep_alive;
        let driver = match backend.driver() {
            Ok(d) => d,
            Err(err) => return Err(fail(err, shutdown_hooks)),
        };
        let models = ModelManager::new(driver, self.runtime);
        let dir = self
            .data_dir
            .unwrap_or_else(|| PathBuf::from("./tensa-data"));
        let artifacts = match self.artifacts {
            Some(store) => store,
            None => match ArtifactStore::open(&dir) {
                Ok(store) => store,
                Err(source) => {
                    return Err(fail(
                        HostError::ArtifactStore {
                            path: dir.clone(),
                            source,
                        },
                        shutdown_hooks,
                    ));
                }
            },
        };
        let jobs = self.jobs.unwrap_or_default();
        let mut state = TensaServerState::new(
            models.clone(),
            jobs.clone(),
            artifacts.clone(),
            self.version.unwrap_or(env!("CARGO_PKG_VERSION")),
        );
        state.shutdown = self.signal.clone();
        state.request_guards.extend(self.request_guards);
        let active_work = state.active_work.clone();
        let work_tracker = state.work_tracker();
        let mode = if self.compatibility {
            RegistrationMode::Serve
        } else {
            RegistrationMode::Explicit
        };
        let mut applied = AppliedPlugins::default();
        let use_catalog = !self.compatibility && !self.specs.is_empty();
        let mut catalog = ChatCatalog::default();
        let mut metrics = Registry::default();
        let mut mounted_groups = HashSet::new();
        let mut family_state: HashMap<String, Arc<dyn Any + Send + Sync>> = HashMap::new();

        for spec in self.specs {
            let group = spec.capability_group();
            let is_first = group.as_ref().is_none_or(|g| !mounted_groups.contains(g));
            let registration_mode = if !is_first && spec.mounts_shared_extension_router() {
                RegistrationMode::Additional
            } else {
                mode
            };
            let explicit_primary = group
                .as_ref()
                .and_then(|g| self.primaries.get(g.as_str()))
                .map(String::as_str);
            let is_primary = match explicit_primary {
                Some(primary_id) => spec.id() == Some(primary_id),
                None => is_first,
            };
            if spec.is_auto_discovered()
                && let Err(err) = spec.validate()
            {
                if err.is_skippable_autodiscovery() {
                    log_skipped_autodiscovered(&spec, &err);
                    continue;
                }
                return Err(fail(err, shutdown_hooks));
            }
            let mut reg_ctx = HostRegistrationContext {
                backend: &backend,
                server_state: &state,
                models: &models,
                jobs: &jobs,
                artifacts: &artifacts,
                data_dir: &dir,
                default_keep_alive: ttl,
                shutdown: &self.signal,
                work_tracker: &work_tracker,
                mode: registration_mode,
                conversations: &self.conversations,
                is_primary,
                family_state: &mut family_state,
            };
            let reg = match spec.register_with(&mut reg_ctx) {
                Ok(r) => r,
                Err(err) if spec.is_auto_discovered() && err.is_skippable_autodiscovery() => {
                    log_skipped_autodiscovered(&spec, &err);
                    continue;
                }
                Err(err) => return Err(fail(err, shutdown_hooks)),
            };
            if let Some(g) = group {
                mounted_groups.insert(g);
            }
            if let Some(hook) = reg.shutdown_hook {
                shutdown_hooks.push(hook);
            }
            if let Some(source) = reg.metrics_source {
                state.metrics_sources.push(source.clone());
                metrics.record_source(source);
            }
            if let Some(contributor) = reg.health_contributor {
                state.health_contributors.push(contributor);
            }
            if let Some(guard) = reg.request_guard {
                state.request_guards.push(guard);
            }
            if let Some(speech) = reg.speech_backend {
                state.speech_backends.push(speech);
            }
            if let Some(chat_reg) = reg.chat_backend {
                state.chat_backends.push(chat_reg.backend.clone());
                if !self.compatibility && chat_reg.backend.is_fallback_eligible() {
                    catalog.record_backend(chat_reg, spec.aliases());
                }
            } else if let Some(id) = spec.id()
                && !self.compatibility
            {
                catalog.record_aliases(id, spec.aliases());
            }
            applied.include(crate::PluginRegistration {
                registered_models: reg.registered_models,
                advertised_capabilities: reg.advertised_capabilities,
                preload_models: reg.preload_models,
                v1_router: reg.v1_router,
                root_router: reg.root_router,
                max_body_bytes: reg.max_body_bytes,
                studio_panels: reg.studio_panels,
            });
        }

        {
            let mut ctx = PluginContext {
                models: &models,
                server_state: &mut state,
                data_dir: &dir,
                default_keep_alive_s: ttl
                    .as_secs()
                    .saturating_add(u64::from(ttl.subsec_nanos() != 0)),
            };
            for plugin in self.plugins {
                let reg = match plugin.register(&mut ctx) {
                    Ok(reg) => reg,
                    Err(reason) => {
                        return Err(fail(
                            HostError::Plugin {
                                name: plugin.name().into(),
                                reason,
                            },
                            shutdown_hooks,
                        ));
                    }
                };
                if let Some(reg) = reg {
                    applied.include(reg);
                }
            }
        }

        let mut ids = HashSet::new();
        for id in &applied.registered_models {
            if !ids.insert(id.as_str()) {
                return Err(fail(
                    HostError::DuplicateModelId(id.clone()),
                    shutdown_hooks,
                ));
            }
        }
        let mut panel_ids = HashSet::new();
        for panel in &applied.studio_panels {
            if !panel_ids.insert(panel.id.as_str()) {
                return Err(fail(
                    HostError::InvalidConfiguration(format!(
                        "duplicate studio panel ID '{}'",
                        panel.id
                    )),
                    shutdown_hooks,
                ));
            }
        }
        applied
            .studio_panels
            .sort_by(|a, b| a.order.cmp(&b.order).then_with(|| a.id.cmp(&b.id)));
        state.advertised_capabilities = applied.advertised_capabilities.clone();
        state.studio_panels = applied.studio_panels;

        if use_catalog && let Err(err) = catalog.finish(&state) {
            return Err(fail(err, shutdown_hooks));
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
                shutdown_hooks,
            },
            targets,
            options,
        })
    }
}

struct BuildSyncFailure {
    err: HostError,
    hooks: Vec<Box<dyn ShutdownHook>>,
}

struct BuiltHost {
    parts: HostParts,
    targets: Vec<String>,
    options: AcquireOptions,
}

fn log_skipped_autodiscovered(spec: &ModelSpec, err: &HostError) {
    let group_slug = spec.capability_group().map(|g| g.as_str().to_owned());
    let family = spec
        .family()
        .or(group_slug.as_deref())
        .or_else(|| spec.id())
        .unwrap_or("unknown");
    let model = spec.id().unwrap_or("<unnamed>");
    let path = spec
        .path()
        .map_or_else(|| "<none>".to_owned(), |p| p.display().to_string());
    tracing::warn!(
        family = %family,
        model = %model,
        path = %path,
        error = %err,
        "skipping invalid auto-discovered checkpoint"
    );
}
