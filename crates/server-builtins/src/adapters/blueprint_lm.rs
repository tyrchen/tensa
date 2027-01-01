//! Declarative Blueprint LM (`llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `mixtral`,
//! `glm4`, `chatglm`, `gemma2`, `gemma3`) checkpoint admission adapter.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use tensa::ops::LoadTimeQuantBits;
use tensa_model_kit::{ChannelMixerSpec, DecoderBlueprint};
use tensa_runtime::ModelCapability;
use tensa_server::{
    host::{
        AdapterRegistration, CapabilityGroup, ChatBackendRegistration, HostError,
        HostRegistrationContext, KeepAlive, ModelAdapter,
    },
    kit::Checkpoint,
};

use crate::{
    blueprint_lm::{
        BlueprintLmAppState, BlueprintLmMetrics, BlueprintLmModelLoader,
        DEFAULT_BLUEPRINT_MAX_BODY_BYTES, DEFAULT_BLUEPRINT_MAX_CONTEXT,
    },
    chat_bridges::{BlueprintLmChatBackend, CountersMetricsSource},
    detectors::gguf::is_blueprint_gguf_dir,
};

/// Capability group slug for declarative Blueprint LM checkpoints.
pub const BLUEPRINT_LM_CAPABILITY_GROUP: &str = "chat.blueprint_lm";

/// Declarative zero-boilerplate CausalLM chat model adapter backed by
/// [`tensa_model_kit::BlueprintDecoderModel`].
#[derive(Debug, Clone)]
#[must_use]
pub struct BlueprintLm {
    source: Checkpoint,
    max_context: usize,
    default_quant: LoadTimeQuantBits,
}

impl BlueprintLm {
    /// Configures a local Blueprint LM checkpoint directory with default serving options.
    pub fn new(id: impl Into<String>, dir: impl Into<PathBuf>) -> Self {
        Self {
            source: Checkpoint::new(id, dir),
            max_context: DEFAULT_BLUEPRINT_MAX_CONTEXT,
            default_quant: LoadTimeQuantBits::None,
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

    /// Sets the maximum logical context window allocated in [`tensa_model_kit::UnifiedKvCache`].
    pub fn max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    /// Configures optional load-time quantization for dense BF16 linear projections.
    pub fn quant(mut self, quant: LoadTimeQuantBits) -> Self {
        self.default_quant = quant;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        if self.max_context == 0 {
            return Err(HostError::InvalidConfiguration(
                "blueprint-lm max_context must be >= 1".into(),
            ));
        }
        if is_blueprint_gguf_dir(&self.source.dir, true) {
            return self.source.validate(&["tokenizer.json"]);
        }
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let bp =
            DecoderBlueprint::from_dir(&self.source.dir).map_err(|err| self.source.invalid(err))?;
        let effective_ctx = self.max_context.min(bp.max_position_embeddings).max(1);
        let metrics = Arc::new(BlueprintLmMetrics::new());
        let loader = BlueprintLmModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            self.default_quant,
            Arc::clone(&metrics),
        );
        let mut reg = self.source.register(
            ctx,
            "blueprint-lm",
            ModelCapability::Chat,
            estimate_blueprint_bytes(&bp, effective_ctx),
            loader,
        )?;
        let app = Arc::new(BlueprintLmAppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            Arc::clone(&metrics),
            DEFAULT_BLUEPRINT_MAX_BODY_BYTES,
            ctx.shutdown.clone(),
        ));
        ctx.server_state.insert_extension_arc(Arc::clone(&app));
        reg.max_body_bytes = Some(DEFAULT_BLUEPRINT_MAX_BODY_BYTES);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(BlueprintLmChatBackend::new(app)),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "blueprint-lm",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

impl ModelAdapter for BlueprintLm {
    fn id(&self) -> Option<&str> {
        Some(&self.source.id)
    }

    fn family(&self) -> Option<&str> {
        Some("blueprint-lm")
    }

    fn aliases(&self) -> &[String] {
        &self.source.aliases
    }

    fn path(&self) -> Option<&Path> {
        Some(&self.source.dir)
    }

    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(BLUEPRINT_LM_CAPABILITY_GROUP).ok()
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

fn estimate_blueprint_bytes(bp: &DecoderBlueprint, max_context: usize) -> u64 {
    let d = bp.hidden_size as u64;
    let embed_params =
        (bp.vocab_size as u64).saturating_mul(d) * if bp.tie_word_embeddings { 1 } else { 2 };

    let mut layer_params = 0_u64;
    let mut kv_bytes = 0_u64;
    for l in &bp.layers {
        let q_dim =
            (l.token_mixer.num_heads() as u64).saturating_mul(l.token_mixer.head_dim() as u64);
        let kv_dim =
            (l.token_mixer.num_kv_heads() as u64).saturating_mul(l.token_mixer.head_dim() as u64);
        let attn_p = d
            .saturating_mul(q_dim.saturating_add(kv_dim.saturating_mul(2)))
            .saturating_add(d.saturating_mul(q_dim));
        let ffn_p = match l.channel_mixer {
            ChannelMixerSpec::DenseSwiGlu { intermediate_size }
            | ChannelMixerSpec::DenseGeGlu { intermediate_size } => {
                d.saturating_mul(intermediate_size as u64).saturating_mul(3)
            }
            ChannelMixerSpec::SparseMoe {
                num_experts,
                expert_intermediate_size,
                shared_expert_intermediate_size,
                ..
            } => {
                let routed = (num_experts as u64)
                    .saturating_mul(expert_intermediate_size as u64)
                    .saturating_mul(d)
                    .saturating_mul(3);
                let shared = (shared_expert_intermediate_size.unwrap_or(0) as u64)
                    .saturating_mul(d)
                    .saturating_mul(3);
                routed.saturating_add(shared)
            }
        };
        layer_params = layer_params.saturating_add(attn_p).saturating_add(ffn_p);

        let layer_ctx = l
            .token_mixer
            .window_size()
            .map_or(max_context, |w| w.min(max_context));
        kv_bytes =
            kv_bytes.saturating_add(kv_dim.saturating_mul(4).saturating_mul(layer_ctx as u64));
    }

    embed_params
        .saturating_add(layer_params)
        .saturating_mul(2)
        .saturating_add(kv_bytes)
        .saturating_add(128 * 1024 * 1024)
}
