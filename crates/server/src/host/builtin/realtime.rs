//! Independent Fish components and explicit realtime route composition.

use tensa_runtime::ModelCapability;

use super::*;
use crate::realtime::{FishAtdLoader, FishThinkerLoader, RealtimeRouterState, realtime_v1_router};

checkpoint! {
    /// Fish realtime turn detector.
    FishAtd {}
}

impl FishAtd {
    fn check(&self) -> Result<(), HostError> {
        self.source.validate_weights(&["config.json"])
    }
    fn install(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let loader = FishAtdLoader::new(backend.inner.clone(), self.source.dir.clone());
        self.source.register(
            ctx,
            mode,
            "fish-atd",
            ModelCapability::TurnDetection,
            10 << 30,
            loader,
        )
    }
}

checkpoint! {
    /// Fish realtime thinker.
    FishThinker {}
}

impl FishThinker {
    fn check(&self) -> Result<(), HostError> {
        self.source.validate_weights(&["config.json"])
    }
    fn install(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let loader = FishThinkerLoader::new(backend.inner.clone(), self.source.dir.clone());
        self.source.register(
            ctx,
            mode,
            "fish-thinker",
            ModelCapability::Realtime,
            21 << 30,
            loader,
        )
    }
}

/// Realtime routes bound to three previously registered components.
#[derive(Debug, Clone)]
pub struct Realtime {
    atd: String,
    thinker: String,
    tts: String,
}

impl Realtime {
    /// References a Fish ATD, Fish thinker and VoxCPM by canonical ID.
    pub fn new(atd: impl Into<String>, thinker: impl Into<String>, tts: impl Into<String>) -> Self {
        Self {
            atd: atd.into(),
            thinker: thinker.into(),
            tts: tts.into(),
        }
    }
}

impl From<Realtime> for ModelSpec {
    fn from(value: Realtime) -> Self {
        Self::from_legacy(Arc::new(value))
    }
}

impl Adapter for Realtime {
    fn route_group(&self) -> Option<crate::host::RouteGroup> {
        Some(crate::host::RouteGroup::Realtime)
    }
    fn validate(&self) -> Result<(), HostError> {
        if [&self.atd, &self.thinker, &self.tts]
            .iter()
            .any(|id| id.trim().is_empty())
        {
            return Err(HostError::InvalidConfiguration(
                "missing realtime component ID".into(),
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
        let models = ctx.models.list_models();
        for (id, family) in [
            (&self.atd, "fish-atd"),
            (&self.thinker, "fish-thinker"),
            (&self.tts, "voxcpm"),
        ] {
            let model = models
                .iter()
                .find(|m| &m.descriptor.id == id)
                .ok_or_else(|| HostError::UnknownModel(id.clone()))?;
            if model.descriptor.family != family {
                return Err(HostError::InvalidConfiguration(format!(
                    "expected {family} for realtime component {id}"
                )));
            }
        }
        Ok(PluginRegistration {
            v1_router: Some(realtime_v1_router(RealtimeRouterState {
                models: ctx.models.clone(),
                atd_model_id: self.atd.clone(),
                thinker_model_id: self.thinker.clone(),
                tts_model_id: self.tts.clone(),
            })),
            ..PluginRegistration::default()
        })
    }
}
