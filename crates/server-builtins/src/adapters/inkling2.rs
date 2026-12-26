//! Inkling-2 (`inkling2_loop`) looped MoE checkpoint admission (`clade:DES-525`, `clade:PLAN-121`).

use tensa_inkling2::{
    Inkling2Config, KvPrecision, LoopedSchedule, RequantConfig, estimate_cache_memory_bytes,
    estimate_requantized_weight_bytes,
};
use tensa_runtime::ModelCapability;
use tensa_server::host::ChatBackendRegistration;

use super::*;
use crate::{
    chat_bridges::{CountersMetricsSource, Inkling2ChatBackend},
    inkling2::{
        DEFAULT_INKLING2_MAX_BODY_BYTES, DEFAULT_INKLING2_MAX_CONTEXT, Inkling2AppState,
        Inkling2Metrics, Inkling2ModelLoader,
    },
};

const GIB: u64 = 1024 * 1024 * 1024;

/// KV cache precision choice for Inkling-2 full-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Inkling2KvBits {
    /// Lossless BF16 KV cache (default).
    #[default]
    Bf16,
    /// 4-bit Walsh-Hadamard rotated KV cache (~3x smaller at 131K+ context).
    RotQ4,
}

impl Inkling2KvBits {
    #[must_use]
    const fn to_engine(self) -> KvPrecision {
        match self {
            Self::Bf16 => KvPrecision::Bf16,
            Self::RotQ4 => KvPrecision::RotQ4,
        }
    }
}

impl std::str::FromStr for Inkling2KvBits {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "16" | "bf16" | "fp16" | "native" => Ok(Self::Bf16),
            "4" | "q4" | "rot4" | "rotq4" | "4bit" => Ok(Self::RotQ4),
            other => Err(format!(
                "invalid --inkling2-kv-bits `{other}`: expected `16` (`bf16`) or `4` (`rotq4`)"
            )),
        }
    }
}

/// Optional open-source Apache-2.0 Block-Hadamard + 2-bit/ternary + EoRA MoE requantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Inkling2RequantMode {
    /// Use the checkpoint's native weights (or auto-detected pre-converted `requant_config.json`).
    #[default]
    Off,
    /// Ultra-compact 2-bit asymmetric + Block-Hadamard (`group_size=128`, `eora_rank=0`, `<= 6.5
    /// GiB` experts).
    Q2Compact,
    /// 2-bit asymmetric + Block-Hadamard + EoRA rank-32 residual adapters.
    Q2Eora32,
    /// Symmetric ternary + Block-Hadamard + EoRA rank-32 residual adapters.
    TernaryEora32,
}

impl Inkling2RequantMode {
    #[must_use]
    const fn to_engine(self) -> Option<RequantConfig> {
        match self {
            Self::Off => None,
            Self::Q2Compact => Some(RequantConfig::q2_compact()),
            Self::Q2Eora32 => Some(RequantConfig::q2_eora32()),
            Self::TernaryEora32 => Some(RequantConfig::ternary_eora32()),
        }
    }
}

impl std::str::FromStr for Inkling2RequantMode {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "native" | "official" => Ok(Self::Off),
            "q2" | "q2-compact" | "q2_compact" | "compact" => Ok(Self::Q2Compact),
            "q2-eora32" | "q2_eora32" | "q2-eora" => Ok(Self::Q2Eora32),
            "ternary" | "ternary-eora32" | "ternary_eora32" => Ok(Self::TernaryEora32),
            other => Err(format!(
                "invalid --inkling2-requant `{other}`: expected `off`, `q2-compact`, `q2-eora32`, \
                 or `ternary-eora32`"
            )),
        }
    }
}

checkpoint! {
    /// Inkling-2 (`inkling2_loop`) looped MoE chat model.
    Inkling2 {
        kv_bits: Inkling2KvBits = Inkling2KvBits::Bf16,
        max_context: usize = DEFAULT_INKLING2_MAX_CONTEXT,
        requant: Inkling2RequantMode = Inkling2RequantMode::Off,
        enable_mtp: bool = true,
    } group INKLING2
}

impl Inkling2 {
    /// Selects full-attention KV cache precision (`Bf16` or `RotQ4`).
    pub fn kv_bits(mut self, kv_bits: Inkling2KvBits) -> Self {
        self.kv_bits = kv_bits;
        self
    }

    /// Sets the maximum logical context window allocated in the KV cache.
    pub fn max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    /// Selects optional on-the-fly Block-Hadamard 2-bit/ternary + EoRA MoE requantization.
    pub fn requant(mut self, requant: Inkling2RequantMode) -> Self {
        self.requant = requant;
        self
    }

    /// Enables or disables native 3-layer MTP speculative decoding when `mtp.safetensors` exists.
    pub fn mtp(mut self, enable_mtp: bool) -> Self {
        self.enable_mtp = enable_mtp;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        if self.max_context == 0 {
            return Err(HostError::InvalidConfiguration(
                "inkling2 max_context must be >= 1".into(),
            ));
        }
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let cfg = Inkling2Config::load_from_dir(&self.source.dir)
            .map_err(|err| self.source.invalid(err))?;
        let kv_precision = self.kv_bits.to_engine();
        let requant_cfg = self.requant.to_engine();
        if let Some(rcfg) = requant_cfg {
            rcfg.validate(&cfg.text_config)
                .map_err(|err| self.source.invalid(err))?;
        }
        let effective_ctx = self.max_context.min(cfg.text_config.model_max_length);
        let metrics = Arc::new(Inkling2Metrics::new());
        let loader = Inkling2ModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            kv_precision,
            Arc::clone(&metrics),
        )
        .with_options(requant_cfg, self.enable_mtp);
        let mut reg = self.source.register(
            ctx,
            "inkling2",
            ModelCapability::Chat,
            estimate_inkling2_bytes(&cfg, effective_ctx, kv_precision, requant_cfg),
            loader,
        )?;
        let app = Arc::new(Inkling2AppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            Arc::clone(&metrics),
            DEFAULT_INKLING2_MAX_BODY_BYTES,
            ctx.shutdown.clone(),
        ));
        ctx.server_state.insert_extension_arc(Arc::clone(&app));
        reg.max_body_bytes = Some(DEFAULT_INKLING2_MAX_BODY_BYTES);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(Inkling2ChatBackend::new(app)),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "inkling2",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

fn estimate_inkling2_bytes(
    cfg: &Inkling2Config,
    max_context: usize,
    kv_precision: KvPrecision,
    requant: Option<RequantConfig>,
) -> u64 {
    let kv_bytes = LoopedSchedule::from_config(&cfg.text_config)
        .map(|sched| {
            estimate_cache_memory_bytes(&cfg.text_config, &sched, max_context, kv_precision)
        })
        .unwrap_or(2 * GIB);
    let weight_bytes = if let Some(rcfg) = requant {
        estimate_requantized_weight_bytes(&cfg.text_config, &rcfg).total_bytes
    } else if cfg.text_config.num_hidden_layers >= 20 && cfg.text_config.hidden_size >= 2048 {
        // Inkling-2-Mini (24 physical layers, 2304 hidden, 128 NVFP4 experts + MXFP8 attention)
        26 * GIB
    } else {
        GIB
    };
    weight_bytes.saturating_add(kv_bytes).max(GIB)
}
