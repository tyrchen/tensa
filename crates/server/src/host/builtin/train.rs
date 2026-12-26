//! Dedicated Causal LM and training services, outside runtime memory admission.

use tensa_lm_train::BaseQuantMode;
use tokio::sync::Semaphore;

use super::*;
use crate::{
    causal_lm::{CausalLmService, CausalLmServiceConfig},
    train::{TrainManagerConfig, TrainSessionManager},
};

/// Causal LM inference service. This eagerly loads its own model and owns its worker.
#[derive(Debug, Clone)]
#[must_use]
pub struct CausalLm {
    source: Checkpoint,
    quant: LmQuant,
    adapters: Vec<(String, PathBuf)>,
    cartridges: Vec<(String, PathBuf)>,
    routers: Vec<(String, PathBuf)>,
    allowed_artifact_root: Option<PathBuf>,
}

impl CausalLm {
    /// Configures a local Causal LM checkpoint.
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            source: Checkpoint {
                id: id.into(),
                dir: dir.into(),
                aliases: Vec::new(),
                keep_alive: KeepAlive::Inherit,
            },
            quant: LmQuant::Bf16,
            adapters: Vec::new(),
            cartridges: Vec::new(),
            routers: Vec::new(),
            allowed_artifact_root: None,
        }
    }
    /// Adds a catalog alias.
    pub fn alias(mut self, name: impl Into<String>) -> Self {
        self.source.aliases.push(name.into());
        self
    }
    /// Chooses frozen base quantization.
    pub fn quant(mut self, value: LmQuant) -> Self {
        self.quant = value;
        self
    }
    /// Registers a PEFT adapter at startup.
    pub fn adapter(mut self, name: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        self.adapters.push((name.into(), dir.into()));
        self
    }
    /// Registers a context cartridge at startup.
    pub fn cartridge(mut self, name: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        self.cartridges.push((name.into(), dir.into()));
        self
    }
    /// Registers a trained model router at startup.
    pub fn router(mut self, name: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        self.routers.push((name.into(), dir.into()));
        self
    }
    /// Restricts paths accepted by runtime adapter and cartridge requests.
    pub fn allowed_artifact_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.allowed_artifact_root = Some(root.into());
        self
    }
}

impl From<CausalLm> for ModelSpec {
    fn from(spec: CausalLm) -> Self {
        Self::from_legacy(Arc::new(spec))
    }
}
impl Adapter for CausalLm {
    fn route_group(&self) -> Option<crate::host::RouteGroup> {
        Some(crate::host::RouteGroup::CausalLm)
    }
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
        self.quant.validate()?;
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn apply(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
        _: &Conversations,
    ) -> Result<PluginRegistration, HostError> {
        if ctx.server_state.causal_lm.is_some() {
            return Err(HostError::InvalidConfiguration(
                "a Causal LM service is already attached".into(),
            ));
        }
        let config = CausalLmServiceConfig {
            model_id: self.source.id.clone(),
            model_dir: self.source.dir.clone(),
            quant: match self.quant {
                LmQuant::Bf16 => BaseQuantMode::Bf16,
                LmQuant::Q4 { group_size } => BaseQuantMode::Q4 { group_size },
                LmQuant::Q8 { group_size } => BaseQuantMode::Q8 { group_size },
            },
            adapters: self.adapters.clone(),
            cartridges: self.cartridges.clone(),
            routers: self.routers.clone(),
            allowed_artifact_root: self.allowed_artifact_root.clone(),
        };
        ctx.server_state.causal_lm = Some(
            CausalLmService::spawn(backend.inner.clone(), config)
                .map_err(|err| self.source.invalid(err))?,
        );
        Ok(PluginRegistration {
            // The daemon historically advertises only managed chat checkpoints.
            advertised_capabilities: if mode == RegistrationMode::Serve {
                Vec::new()
            } else {
                vec!["chat".into()]
            },
            ..PluginRegistration::default()
        })
    }
}

/// Session limits for the independent training worker pool.
#[derive(Debug, Default, Clone)]
#[must_use]
pub struct Training {
    config: TrainManagerConfig,
}

impl Training {
    /// Uses the server's default session limits.
    pub fn new() -> Self {
        Self::default()
    }
    /// Limits concurrently resident sessions (default two).
    pub fn max_sessions(mut self, count: usize) -> Self {
        self.config.max_sessions = count;
        self
    }
    /// Restricts session output paths.
    pub fn allowed_output_root(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.allowed_output_root = Some(path.into());
        self
    }
    /// Adds an allowed base checkpoint root.
    pub fn allowed_model_root(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.allowed_model_roots.push(path.into());
        self
    }
}

impl From<Training> for ModelSpec {
    fn from(spec: Training) -> Self {
        Self::from_legacy(Arc::new(spec))
    }
}
impl Adapter for Training {
    fn route_group(&self) -> Option<crate::host::RouteGroup> {
        Some(crate::host::RouteGroup::Training)
    }
    fn validate(&self) -> Result<(), HostError> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&self.config.max_sessions) {
            return Err(HostError::InvalidConfiguration(
                "invalid training session limit".into(),
            ));
        }
        Ok(())
    }
    fn apply(
        &self,
        _: &Backend,
        ctx: &mut PluginContext<'_>,
        _: RegistrationMode,
        _: &Conversations,
    ) -> Result<PluginRegistration, HostError> {
        self.validate()?;
        ctx.server_state.train = TrainSessionManager::new(self.config.clone());
        Ok(PluginRegistration {
            advertised_capabilities: vec!["train".into()],
            ..PluginRegistration::default()
        })
    }
}
