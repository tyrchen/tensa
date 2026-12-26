//! Explicit sources for plugins which also support daemon discovery.

use super::*;
#[cfg(feature = "decide")]
use crate::decide::{
    DeciderAdapterSpec, StrandsDeciderPlugin, validate_adapter_dir, validate_adapter_id,
};
#[cfg(feature = "embed")]
use crate::embed::{EmbeddingGemma2Plugin, is_complete_embed_dir};

impl Checkpoint {
    fn context<'a>(&self, ctx: &'a mut PluginContext<'_>) -> PluginContext<'a> {
        PluginContext {
            models: ctx.models,
            server_state: ctx.server_state,
            data_dir: ctx.data_dir,
            default_keep_alive_s: self.ttl(ctx.default_keep_alive_s),
        }
    }
}

#[cfg(feature = "embed")]
checkpoint! {
    /// EmbeddingGemma 2 text and optional image embeddings.
    EmbeddingGemma2 { vision: bool = true } route_group EmbeddingGemma2
}

#[cfg(feature = "embed")]
impl EmbeddingGemma2 {
    /// Controls image encoder loading.
    pub fn vision(mut self, enabled: bool) -> Self {
        self.vision = enabled;
        self
    }
    fn check(&self) -> Result<(), HostError> {
        self.source.validate(&[])?;
        if !is_complete_embed_dir(&self.source.dir) {
            return Err(self
                .source
                .invalid("incomplete EmbeddingGemma 2 checkpoint"));
        }
        Ok(())
    }
    fn install(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        EmbeddingGemma2Plugin::new(
            backend.inner.clone(),
            Some(self.source.dir.clone()),
            self.source.id.clone(),
            self.vision,
        )
        .register_with(&mut self.source.context(ctx), mode)
    }
}

#[cfg(feature = "decide")]
checkpoint! {
    /// Strands Decider base checkpoint with optional named PEFT adapters.
    StrandsDecider { adapters: Vec<DeciderAdapterSpec> = Vec::new() } route_group StrandsDecider
}

#[cfg(feature = "decide")]
impl StrandsDecider {
    /// Registers a named adapter against this specific base model.
    pub fn adapter(mut self, id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        self.adapters.push(DeciderAdapterSpec {
            id: id.into(),
            adapter_dir: dir.into(),
            base_model_id: Some(self.source.id.clone()),
        });
        self
    }

    fn check(&self) -> Result<(), HostError> {
        self.source
            .validate(&["config.json", "decision_config.json", "readout.safetensors"])?;
        let mut names = HashSet::from([self.source.id.clone()]);
        for adapter in &self.adapters {
            let id = validate_adapter_id(&adapter.id).map_err(HostError::InvalidConfiguration)?;
            if !names.insert(id.clone()) {
                return Err(HostError::DuplicateModelId(id));
            }
            validate_adapter_dir(&adapter.adapter_dir).map_err(HostError::InvalidConfiguration)?;
        }
        Ok(())
    }

    fn install(
        &self,
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let existing = ctx.models.list_models();
        for adapter in &self.adapters {
            if existing
                .iter()
                .any(|model| model.descriptor.id == adapter.id.trim())
            {
                return Err(HostError::DuplicateModelId(adapter.id.clone()));
            }
        }
        StrandsDeciderPlugin::new(
            backend.inner.clone(),
            Some(self.source.dir.clone()),
            self.source.id.clone(),
        )
        .with_adapters(self.adapters.clone())
        .register_with(&mut self.source.context(ctx), mode)
    }
}
