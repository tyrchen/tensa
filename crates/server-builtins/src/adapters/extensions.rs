//! Explicit sources for plugins which also support daemon discovery.

#[cfg(feature = "decide")]
use std::collections::HashSet;

use tensa_server::{PluginContext, PluginRegistration};

use super::*;
#[cfg(feature = "decide")]
use crate::decide::{
    DeciderAdapterSpec, StrandsDeciderPlugin, validate_adapter_dir, validate_adapter_id,
};
#[cfg(feature = "embed")]
use crate::embed::{EmbeddingGemma2Plugin, is_complete_embed_dir};

fn plugin_to_adapter_reg(reg: PluginRegistration) -> AdapterRegistration {
    let mut out = AdapterRegistration::default();
    out.registered_models = reg.registered_models;
    out.advertised_capabilities = reg.advertised_capabilities;
    out.preload_models = reg.preload_models;
    out.v1_router = reg.v1_router;
    out.root_router = reg.root_router;
    out.studio_panels = reg.studio_panels;
    out.max_body_bytes = reg.max_body_bytes;
    out
}

#[cfg(feature = "embed")]
checkpoint! {
    /// EmbeddingGemma 2 text and optional image embeddings.
    EmbeddingGemma2 { vision: bool = true } family "embedding-gemma2" group EMBED shared_ext true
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
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let mut state_clone = ctx.server_state.clone();
        let mut pctx = PluginContext {
            models: ctx.models,
            server_state: &mut state_clone,
            data_dir: ctx.data_dir,
            default_keep_alive_s: self.source.ttl(Checkpoint::inherited_ttl_secs(ctx)),
        };
        let reg = EmbeddingGemma2Plugin::new(
            ctx.backend.device(),
            Some(self.source.dir.clone()),
            self.source.id.clone(),
            self.vision,
        )
        .register_with(&mut pctx, ctx.mode)?;
        Ok(plugin_to_adapter_reg(reg))
    }
}

#[cfg(feature = "decide")]
checkpoint! {
    /// Strands Decider base checkpoint with optional named PEFT adapters.
    StrandsDecider { adapters: Vec<DeciderAdapterSpec> = Vec::new() } family "strands-decider" group DECIDE shared_ext true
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
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let existing = ctx.models.list_models();
        for adapter in &self.adapters {
            if existing
                .iter()
                .any(|model| model.descriptor.id == adapter.id.trim())
            {
                return Err(HostError::DuplicateModelId(adapter.id.clone()));
            }
        }
        let mut state_clone = ctx.server_state.clone();
        let mut pctx = PluginContext {
            models: ctx.models,
            server_state: &mut state_clone,
            data_dir: ctx.data_dir,
            default_keep_alive_s: self.source.ttl(Checkpoint::inherited_ttl_secs(ctx)),
        };
        let reg = StrandsDeciderPlugin::new(
            ctx.backend.device(),
            Some(self.source.dir.clone()),
            self.source.id.clone(),
        )
        .with_adapters(self.adapters.clone())
        .register_with(&mut pctx, ctx.mode)?;
        Ok(plugin_to_adapter_reg(reg))
    }
}
