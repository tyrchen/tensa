//! MLA-LM (`deepseek_v2`, `deepseek_v3`, `moonlight`) absorbed Multi-Head Latent Attention +
//! DeepSeekMoE checkpoint admission (`clade:RFC-176`, `clade:DES-604`).
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use tensa_mla_lm::MlaLmConfig;
use tensa_runtime::ModelCapability;
use tensa_server::{
    host::{
        AdapterRegistration, CapabilityGroup, ChatBackendRegistration, HostError,
        HostRegistrationContext, KeepAlive, ModelAdapter,
    },
    kit::Checkpoint,
};

use crate::{
    chat_bridges::{CountersMetricsSource, MlaLmChatBackend},
    detectors::gguf::is_mla_lm_gguf_dir,
    mla_lm::{
        DEFAULT_MLA_MAX_BODY_BYTES, DEFAULT_MLA_MAX_CONTEXT, MlaLmAppState, MlaLmMetrics,
        MlaLmModelLoader,
    },
};

/// Capability group slug for MLA-LM (`deepseek_v2` / `deepseek_v3` / `moonlight`) checkpoints.
pub const MLA_LM_CAPABILITY_GROUP: &str = "chat.mla_lm";

/// DeepSeek-V2 / DeepSeek-V3 / Moonlight absorbed MLA + DeepSeekMoE chat model adapter.
#[derive(Debug, Clone)]
#[must_use]
pub struct MlaLm {
    source: Checkpoint,
    max_context: usize,
}

impl MlaLm {
    /// Configures a local MLA-LM checkpoint directory with default serving options.
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            source: Checkpoint::new(id, dir),
            max_context: DEFAULT_MLA_MAX_CONTEXT,
        }
    }

    /// Declares an additional routing alias for this checkpoint in the host catalog.
    pub fn alias(mut self, name: impl Into<String>) -> Self {
        self.source.aliases.push(name.into());
        self
    }

    /// Overrides the runtime slot's idle eviction policy.
    pub fn keep_alive(mut self, policy: KeepAlive) -> Self {
        self.source.keep_alive = policy;
        self
    }

    /// Sets the maximum logical context window allocated in the compressed MLA latent KV cache.
    pub fn max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        if self.max_context == 0 {
            return Err(HostError::InvalidConfiguration(
                "mla-lm max_context must be >= 1".into(),
            ));
        }
        if is_mla_lm_gguf_dir(&self.source.dir, true) {
            return self.source.validate(&["tokenizer.json"]);
        }
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let cfg =
            MlaLmConfig::from_path(&self.source.dir).map_err(|err| self.source.invalid(err))?;
        let effective_ctx = self.max_context.min(cfg.max_position_embeddings).max(1);
        let metrics = Arc::new(MlaLmMetrics::new());
        let loader = MlaLmModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            Arc::clone(&metrics),
        );
        let mut reg = self.source.register(
            ctx,
            "mla-lm",
            ModelCapability::Chat,
            estimate_mla_lm_bytes(&cfg, effective_ctx),
            loader,
        )?;
        let app = Arc::new(MlaLmAppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            Arc::clone(&metrics),
            DEFAULT_MLA_MAX_BODY_BYTES,
            ctx.shutdown.clone(),
        ));
        ctx.server_state.insert_extension_arc(Arc::clone(&app));
        reg.max_body_bytes = Some(DEFAULT_MLA_MAX_BODY_BYTES);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(MlaLmChatBackend::new(app)),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "mla-lm",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

impl ModelAdapter for MlaLm {
    fn id(&self) -> Option<&str> {
        Some(&self.source.id)
    }

    fn family(&self) -> Option<&str> {
        Some("mla-lm")
    }

    fn aliases(&self) -> &[String] {
        &self.source.aliases
    }

    fn path(&self) -> Option<&Path> {
        Some(&self.source.dir)
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(MLA_LM_CAPABILITY_GROUP).ok()
    }

    fn is_chat(&self) -> bool {
        true
    }

    fn validate(&self) -> Result<(), HostError> {
        self.check()
    }

    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        self.install(ctx)
    }
}

fn estimate_mla_lm_bytes(cfg: &MlaLmConfig, max_context: usize) -> u64 {
    let d = cfg.hidden_size as u64;
    let h = cfg.num_attention_heads as u64;
    let dk = cfg.kv_lora_rank as u64;
    let dn = cfg.qk_nope_head_dim as u64;
    let dr = cfg.qk_rope_head_dim as u64;
    let dv = cfg.v_head_dim as u64;

    let embed_params =
        (cfg.vocab_size as u64).saturating_mul(d) * if cfg.tie_word_embeddings { 1 } else { 2 };

    let q_params = match cfg.q_lora_rank {
        Some(qr) => (qr as u64).saturating_mul(d.saturating_add(h.saturating_mul(dn + dr))),
        None => d.saturating_mul(h.saturating_mul(dn + dr)),
    };
    let attn_per_layer = q_params
        .saturating_add(d.saturating_mul(dk + dr))
        .saturating_add(h.saturating_mul(dn + dv).saturating_mul(dk))
        .saturating_add(d.saturating_mul(h.saturating_mul(dv)));

    let mut ffn_params = 0_u64;
    for layer_idx in 0..cfg.num_hidden_layers {
        if cfg.is_moe_layer(layer_idx) {
            let routed = (cfg.n_routed_experts as u64)
                .saturating_mul(cfg.moe_intermediate_size as u64)
                .saturating_mul(d)
                .saturating_mul(3);
            let shared = (cfg.effective_shared_intermediate_size() as u64)
                .saturating_mul(d)
                .saturating_mul(3);
            ffn_params = ffn_params.saturating_add(routed).saturating_add(shared);
        } else {
            ffn_params = ffn_params.saturating_add(
                (cfg.intermediate_size as u64)
                    .saturating_mul(d)
                    .saturating_mul(3),
            );
        }
    }

    let total_params = embed_params
        .saturating_add(attn_per_layer.saturating_mul(cfg.num_hidden_layers as u64))
        .saturating_add(ffn_params);
    // Conservative BF16 estimate (2 bytes/param) + compressed MLA latent KV cache + 256 MiB
    // scratch.
    let weight_bytes = total_params.saturating_mul(2);
    let kv_bytes = (cfg.num_hidden_layers as u64)
        .saturating_mul(dk.saturating_add(dr))
        .saturating_mul(2)
        .saturating_mul(max_context as u64);
    weight_bytes
        .saturating_add(kv_bytes)
        .saturating_add(256 * 1024 * 1024)
}
