//! Dedicated Causal LM and training services, outside runtime memory admission.

use std::path::Path;

use tensa_lm_train::BaseQuantMode;
use tensa_server::host::{ChatBackendRegistration, KeepAlive};
use tokio::sync::Semaphore;

use super::*;
use crate::{
    causal_lm::{CausalLmService, CausalLmServiceConfig},
    chat_bridges::{
        CausalLmChatBackend, CausalLmShutdownHook, CountersMetricsSource, MountedTrainChatBackend,
        TrainShutdownHook,
    },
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

impl ModelAdapter for CausalLm {
    fn family(&self) -> Option<&str> {
        Some("causal-lm")
    }
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(CapabilityGroup::CAUSAL_LM).ok()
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

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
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
        let service = Arc::new(
            CausalLmService::spawn(ctx.backend.device(), config)
                .map_err(|err| self.source.invalid(err))?,
        );
        let mut reg = AdapterRegistration::default();
        reg.advertised_capabilities.push("chat".into());
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(CausalLmChatBackend::new(Arc::clone(&service))),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::standalone(
            self.source.id.clone(),
            "causal_lm",
        )));
        reg.shutdown_hook = Some(Box::new(CausalLmShutdownHook::new(Arc::clone(&service))));
        if ctx.is_primary {
            ctx.server_state.insert_extension_arc(service);
            reg.v1_router = managed::mount_once(ctx, "causal_lm", |s| {
                crate::causal_lm::build_causal_lm_v1_router(s, false)
            });
        }
        Ok(reg)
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

impl ModelAdapter for Training {
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(CapabilityGroup::TRAIN).ok()
    }
    fn supports_multiple_checkpoints(&self) -> bool {
        false
    }
    fn validate(&self) -> Result<(), HostError> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&self.config.max_sessions) {
            return Err(HostError::InvalidConfiguration(
                "invalid training session limit".into(),
            ));
        }
        Ok(())
    }
    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        self.validate()?;
        let mgr = Arc::new(TrainSessionManager::new(self.config.clone()));
        ctx.server_state.insert_extension_arc(Arc::clone(&mgr));
        let mut reg = AdapterRegistration::default();
        reg.advertised_capabilities.push("train".into());
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: "tensa-lora".into(),
            backend: Arc::new(MountedTrainChatBackend::new(Arc::clone(&mgr))),
            is_primary: false,
        });
        reg.v1_router = managed::mount_once(ctx, "train", crate::train::build_train_v1_router);
        reg.shutdown_hook = Some(Box::new(TrainShutdownHook::new(mgr)));
        Ok(reg)
    }
}
