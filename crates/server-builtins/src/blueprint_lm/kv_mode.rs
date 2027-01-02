//! Shared runtime KV-cache quantization configuration, `/health` contributor, and KV-aware
//! Blueprint LM adapter helper.
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

use serde_json::Value;
use tensa::ops::LoadTimeQuantBits;
use tensa_model_kit::{ChannelMixerSpec, DecoderBlueprint, KvQuantMode};
use tensa_runtime::ModelCapability;
use tensa_server::{
    host::{
        AdapterRegistration, CapabilityGroup, ChatBackendRegistration, HealthContributor,
        HostError, HostRegistrationContext, KeepAlive, ModelAdapter,
    },
    kit::Checkpoint,
};

use super::{
    BlueprintLmAppState, BlueprintLmMetrics, ContinuousBlueprintLmModelLoader,
    DEFAULT_BLUEPRINT_MAX_BODY_BYTES, DEFAULT_BLUEPRINT_MAX_CONTEXT,
    OnDemandContinuousBlueprintLmExecutor,
};
use crate::{
    BLUEPRINT_LM_CAPABILITY_GROUP,
    chat_bridges::{BlueprintLmChatBackend, CountersMetricsSource},
    detectors::gguf::is_blueprint_gguf_dir,
    plugin::KvCacheMode,
};

const KV_UNSET: u8 = 0;
const KV_BF16: u8 = 1;
const KV_FP8: u8 = 2;
const KV_INT8: u8 = 3;
const KV_ROTQ4: u8 = 4;

static DEFAULT_KV_MODE: AtomicU8 = AtomicU8::new(KV_UNSET);

/// Converts feature-independent [`KvCacheMode`] to [`KvQuantMode`].
#[must_use]
pub const fn to_kv_quant_mode(mode: KvCacheMode) -> KvQuantMode {
    match mode {
        KvCacheMode::Bf16 => KvQuantMode::Bf16,
        KvCacheMode::Fp8E4m3 => KvQuantMode::Fp8E4m3,
        KvCacheMode::Int8 => KvQuantMode::Int8,
        KvCacheMode::RotQ4 => KvQuantMode::RotQ4,
    }
}

/// Converts [`KvQuantMode`] to feature-independent [`KvCacheMode`].
#[must_use]
pub const fn from_kv_quant_mode(mode: KvQuantMode) -> KvCacheMode {
    match mode {
        KvQuantMode::Bf16 => KvCacheMode::Bf16,
        KvQuantMode::Fp8E4m3 => KvCacheMode::Fp8E4m3,
        KvQuantMode::Int8 => KvCacheMode::Int8,
        KvQuantMode::RotQ4 => KvCacheMode::RotQ4,
    }
}

/// Sets the process-wide default [`KvQuantMode`] for Blueprint LM and Blueprint VLM loaders
/// (wired by `tensa serve --kv-cache <bf16|fp8|int8|rotq4>`).
pub fn set_default_kv_quant_mode(mode: KvQuantMode) {
    let code = match mode {
        KvQuantMode::Bf16 => KV_BF16,
        KvQuantMode::Fp8E4m3 => KV_FP8,
        KvQuantMode::Int8 => KV_INT8,
        KvQuantMode::RotQ4 => KV_ROTQ4,
    };
    DEFAULT_KV_MODE.store(code, Ordering::Release);
}

/// Resolves the active default [`KvQuantMode`]: explicit process override first, then
/// `TENSA_KV_CACHE` env var, else [`KvQuantMode::Bf16`].
#[must_use]
pub fn default_kv_quant_mode() -> KvQuantMode {
    match DEFAULT_KV_MODE.load(Ordering::Acquire) {
        KV_BF16 => KvQuantMode::Bf16,
        KV_FP8 => KvQuantMode::Fp8E4m3,
        KV_INT8 => KvQuantMode::Int8,
        KV_ROTQ4 => KvQuantMode::RotQ4,
        _ => std::env::var("TENSA_KV_CACHE")
            .ok()
            .and_then(|raw| raw.parse::<KvQuantMode>().ok())
            .unwrap_or(KvQuantMode::Bf16),
    }
}

/// Enriches `GET /health` with `"kvCacheMode"` for active Blueprint LM/VLM servers.
#[derive(Debug, Clone, Copy)]
pub struct BlueprintKvHealthContributor {
    kv_mode: KvQuantMode,
}

impl BlueprintKvHealthContributor {
    /// Creates a health contributor reporting `kv_mode`.
    #[must_use]
    pub const fn new(kv_mode: KvQuantMode) -> Self {
        Self { kv_mode }
    }
}

impl HealthContributor for BlueprintKvHealthContributor {
    fn enrich_health(&self, body: &mut serde_json::Map<String, Value>) {
        body.insert(
            "kvCacheMode".to_owned(),
            Value::String(self.kv_mode.as_str().to_owned()),
        );
    }
}

/// Estimates KV-cache bytes for `bp` under `kv_mode` and `max_context`.
#[must_use]
pub fn estimate_decoder_kv_bytes(
    bp: &DecoderBlueprint,
    max_context: usize,
    kv_mode: KvQuantMode,
) -> u64 {
    let dtype = kv_mode.to_kv_dtype();
    bp.layers
        .iter()
        .map(|l| {
            let nkv = l.token_mixer.num_kv_heads();
            let hd = l.token_mixer.head_dim();
            let per_row = dtype
                .packed_row_bytes(nkv, hd)
                .unwrap_or(nkv * hd * 2)
                .saturating_add(dtype.scale_row_bytes(nkv, hd).unwrap_or(0))
                .saturating_mul(2) as u64;
            let layer_ctx = l
                .token_mixer
                .window_size()
                .map_or(max_context, |w| w.min(max_context)) as u64;
            per_row.saturating_mul(layer_ctx)
        })
        .sum()
}

/// Estimates total resident memory for a [`DecoderBlueprint`] under `kv_mode`.
#[must_use]
pub fn estimate_decoder_bytes(
    bp: &DecoderBlueprint,
    max_context: usize,
    kv_mode: KvQuantMode,
) -> u64 {
    let d = bp.hidden_size as u64;
    let embed_params =
        (bp.vocab_size as u64).saturating_mul(d) * if bp.tie_word_embeddings { 1 } else { 2 };
    let mut layer_params = 0_u64;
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
    }
    embed_params
        .saturating_add(layer_params)
        .saturating_mul(2)
        .saturating_add(estimate_decoder_kv_bytes(bp, max_context, kv_mode))
        .saturating_add(128 * 1024 * 1024)
}

/// KV-mode-aware declarative Blueprint LM adapter constructed by
/// [`crate::plugin::BlueprintLmPlugin`].
#[derive(Debug, Clone)]
pub(crate) struct BlueprintLmWithKv {
    source: Checkpoint,
    max_context: usize,
    default_quant: LoadTimeQuantBits,
    kv_mode: KvQuantMode,
}

impl BlueprintLmWithKv {
    #[must_use]
    pub(crate) fn new(
        id: impl Into<String>,
        dir: impl Into<PathBuf>,
        kv_mode: KvQuantMode,
    ) -> Self {
        Self {
            source: Checkpoint::new(id, dir),
            max_context: DEFAULT_BLUEPRINT_MAX_CONTEXT,
            default_quant: LoadTimeQuantBits::None,
            kv_mode,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn keep_alive(mut self, policy: KeepAlive) -> Self {
        self.source.keep_alive = policy;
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
        let loader = ContinuousBlueprintLmModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            self.default_quant,
            self.kv_mode,
            Arc::clone(&metrics),
        );
        let mut reg = self.source.register(
            ctx,
            "blueprint-lm",
            ModelCapability::Chat,
            estimate_decoder_bytes(&bp, effective_ctx, self.kv_mode),
            loader,
        )?;
        let executor = Arc::new(OnDemandContinuousBlueprintLmExecutor::new(
            ctx.models.clone(),
            self.source.id.clone(),
        ));
        let app = Arc::new(BlueprintLmAppState::with_executor(
            self.source.id.clone(),
            executor,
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
        reg.health_contributor = Some(Arc::new(BlueprintKvHealthContributor::new(self.kv_mode)));
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "blueprint-lm",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

impl ModelAdapter for BlueprintLmWithKv {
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
