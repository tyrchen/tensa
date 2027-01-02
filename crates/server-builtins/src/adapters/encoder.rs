//! Declarative bidirectional encoder adapters:
//! - [`BiEncoderEmbed`] (`BAAI/bge-m3`, `xlm-roberta`, `roberta`, `bert`, `modernbert` -> `POST
//!   /v1/embeddings`)
//! - [`CrossEncoderRerank`] (`BAAI/bge-reranker-v2-m3`, `*ForSequenceClassification` -> `POST
//!   /v1/rerank`)
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
#[cfg(all(feature = "rerank", any(target_os = "macos", feature = "cuda")))]
use std::sync::Arc;

#[cfg(feature = "embed")]
use tensa_model_kit::PoolingMode;
#[cfg(feature = "rerank")]
use tensa_runtime::ModelCapability;
#[cfg(feature = "rerank")]
use tensa_server::host::RegistrationMode;
#[cfg(feature = "embed")]
use tensa_server::{PluginContext, PluginRegistration};
use tensa_server::{
    host::{
        AdapterRegistration, CapabilityGroup, HostError, HostRegistrationContext, KeepAlive,
        ModelAdapter,
    },
    kit::Checkpoint,
};

#[cfg(feature = "embed")]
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

/// Declarative bidirectional encoder embeddings adapter (`BAAI/bge-m3`, `xlm-roberta`, `roberta`,
/// `bert`, `modernbert`) wired to [`crate::embed::BiEncoderEmbedLoader`] and
/// `POST /v1/embeddings`.
#[cfg(feature = "embed")]
#[derive(Debug, Clone)]
#[must_use]
pub struct BiEncoderEmbed {
    source: Checkpoint,
    pooling: Option<PoolingMode>,
}

#[cfg(feature = "embed")]
impl BiEncoderEmbed {
    /// Configures a local bidirectional encoder checkpoint directory.
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            source: Checkpoint::new(id, dir),
            pooling: None,
        }
    }

    /// Adds a catalog alias for this checkpoint.
    pub fn alias(mut self, name: impl Into<String>) -> Self {
        self.source.aliases.push(name.into());
        self
    }

    /// Overrides the idle eviction policy.
    pub fn keep_alive(mut self, policy: KeepAlive) -> Self {
        self.source.keep_alive = policy;
        self
    }

    /// Overrides the default pooling mode (`Cls`, `Mean`, or `LastToken`).
    pub fn pooling(mut self, pooling: PoolingMode) -> Self {
        self.pooling = Some(pooling);
        self
    }
}

#[cfg(feature = "embed")]
impl ModelAdapter for BiEncoderEmbed {
    fn id(&self) -> Option<&str> {
        Some(&self.source.id)
    }

    fn family(&self) -> Option<&str> {
        Some("bi-encoder")
    }

    fn aliases(&self) -> &[String] {
        &self.source.aliases
    }

    fn path(&self) -> Option<&Path> {
        Some(&self.source.dir)
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(CapabilityGroup::EMBED).ok()
    }

    fn mounts_shared_extension_router(&self) -> bool {
        true
    }

    fn validate(&self) -> Result<(), HostError> {
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn register(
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
        let reg = crate::embed::BiEncoderEmbedPlugin::new(
            ctx.backend.device(),
            Some(self.source.dir.clone()),
            self.source.id.clone(),
            self.pooling,
        )
        .register_with(&mut pctx, ctx.mode)?;
        Ok(plugin_to_adapter_reg(reg))
    }
}

/// Declarative cross-encoder document reranker adapter (`BAAI/bge-reranker-v2-m3`, `xlm-roberta`,
/// `roberta`, `bert`, `modernbert` `*ForSequenceClassification`) wired to
/// [`crate::rerank::CrossEncoderRerankLoader`] and `POST /v1/rerank`.
#[cfg(feature = "rerank")]
#[derive(Debug, Clone)]
#[must_use]
pub struct CrossEncoderRerank {
    source: Checkpoint,
}

#[cfg(feature = "rerank")]
impl CrossEncoderRerank {
    /// Configures a local cross-encoder reranker checkpoint directory.
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            source: Checkpoint::new(id, dir),
        }
    }

    /// Adds a catalog alias for this checkpoint.
    pub fn alias(mut self, name: impl Into<String>) -> Self {
        self.source.aliases.push(name.into());
        self
    }

    /// Overrides the idle eviction policy.
    pub fn keep_alive(mut self, policy: KeepAlive) -> Self {
        self.source.keep_alive = policy;
        self
    }
}

#[cfg(feature = "rerank")]
impl ModelAdapter for CrossEncoderRerank {
    fn id(&self) -> Option<&str> {
        Some(&self.source.id)
    }

    fn family(&self) -> Option<&str> {
        Some("cross-encoder-rerank")
    }

    fn aliases(&self) -> &[String] {
        &self.source.aliases
    }

    fn path(&self) -> Option<&Path> {
        Some(&self.source.dir)
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new("rerank").ok()
    }

    fn mounts_shared_extension_router(&self) -> bool {
        true
    }

    fn validate(&self) -> Result<(), HostError> {
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        {
            const MIB: u64 = 1024 * 1024;
            let ttl_s = self.source.ttl(Checkpoint::inherited_ttl_secs(ctx));
            let loader = Arc::new(crate::rerank::CrossEncoderRerankLoader::new(
                ctx.backend.device(),
                self.source.dir.clone(),
            ));
            tensa_server::kit::insert_model(
                ctx.models,
                tensa_runtime::ModelDescriptor {
                    id: self.source.id.clone(),
                    family: "cross-encoder-rerank".to_owned(),
                    capabilities: vec![ModelCapability::Embed],
                    estimated_bytes: 1200 * MIB,
                    source_path: Some(self.source.dir.clone()),
                    default_keep_alive_s: Some(ttl_s),
                },
                loader,
            )?;
            let mut out = AdapterRegistration::default();
            out.registered_models = vec![self.source.id.clone()];
            out.advertised_capabilities = vec!["rerank".to_owned()];
            if ctx.mode != RegistrationMode::Additional {
                out.v1_router = Some(crate::rerank::build_rerank_v1_router(
                    ctx.models.clone(),
                    Some(self.source.id.clone()),
                    ttl_s,
                ));
            }
            Ok(out)
        }
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        {
            let _ = (ctx, ModelCapability::Embed, RegistrationMode::Additional);
            Err(HostError::InvalidConfiguration(
                "cross-encoder reranker requires a GPU backend (Metal or CUDA)".to_owned(),
            ))
        }
    }
}
