//! Inkling-2 (`inkling2_loop`) looped MoE checkpoint admission (`clade:DES-525`, `clade:PLAN-121`).

use tensa_inkling2::{
    Inkling2Config, KvPrecision, LoopedSchedule, RequantConfig, estimate_cache_memory_bytes,
    estimate_requantized_weight_bytes, load_requant_manifest_config,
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
    /// Inkling-2 (`inkling2_loop`) looped MoE chat model with optional multimodal vision & MTP.
    Inkling2 {
        kv_bits: Inkling2KvBits = Inkling2KvBits::Bf16,
        max_context: usize = DEFAULT_INKLING2_MAX_CONTEXT,
        requant: Inkling2RequantMode = Inkling2RequantMode::Off,
        enable_mtp: bool = true,
        vision: bool = true,
    } family "inkling2" group INKLING2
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

    /// Enables or disables multimodal `model.visual.*` ViT loading when present (enabled by
    /// default).
    pub fn vision(mut self, enabled: bool) -> Self {
        self.vision = enabled;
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
        let disk_requant = load_requant_manifest_config(&self.source.dir, &cfg.text_config)
            .map_err(|err| self.source.invalid(err))?;
        let requant_cfg = self.requant.to_engine();
        if disk_requant.is_some() && requant_cfg.is_some() {
            return Err(HostError::InvalidConfiguration(format!(
                "inkling2 checkpoint at {} is already pre-requantized (requant_config.json \
                 present); pass --inkling2-requant off",
                self.source.dir.display()
            )));
        }
        if let Some(rcfg) = requant_cfg {
            rcfg.validate(&cfg.text_config)
                .map_err(|err| self.source.invalid(err))?;
        }
        let mtp_bytes = if self.enable_mtp
            && let Some(ref mtp_cfg) = cfg.mtp_config
            && self.source.dir.join("mtp.safetensors").is_file()
        {
            estimate_mtp_weight_bytes(&cfg.text_config, mtp_cfg)
        } else {
            0
        };
        let vision_bytes = if self.vision
            && let Some(ref vcfg) = cfg.vision_config
            && tensa_inkling2::vision::checkpoint_has_vision_weights(&self.source.dir)
                .map_err(|err| self.source.invalid(err))?
        {
            estimate_vision_weight_bytes(vcfg)
        } else {
            0
        };
        let effective_ctx = self.max_context.min(cfg.text_config.model_max_length);
        let metrics = Arc::new(Inkling2Metrics::new());
        let loader = Inkling2ModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            kv_precision,
            Arc::clone(&metrics),
        )
        .with_options(requant_cfg, self.enable_mtp)
        .with_vision(self.vision);
        let mut reg = self.source.register(
            ctx,
            "inkling2",
            ModelCapability::Chat,
            estimate_inkling2_bytes(
                &cfg,
                effective_ctx,
                kv_precision,
                disk_requant.or(requant_cfg),
                mtp_bytes.saturating_add(vision_bytes),
            ),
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

fn estimate_mtp_weight_bytes(
    tc: &tensa_inkling2::Inkling2TextConfig,
    mtp: &tensa_inkling2::Inkling2MtpConfig,
) -> u64 {
    let d = mtp.hidden_size as u64;
    let q_dim = (mtp.effective_num_heads(tc) * mtp.effective_head_dim(tc)) as u64;
    let kv_dim = (mtp.effective_num_kv_heads(tc) * mtp.effective_head_dim(tc)) as u64;
    let inter = mtp.effective_intermediate_size(tc) as u64;
    let rank = mtp.markov_rank as u64;
    let per_layer = q_dim
        .saturating_mul(d)
        .saturating_mul(2)
        .saturating_add(kv_dim.saturating_mul(d).saturating_mul(4))
        .saturating_add(inter.saturating_mul(d).saturating_mul(3))
        .saturating_mul(2);
    let markov = d
        .saturating_mul(rank)
        .saturating_mul(2)
        .saturating_add(rank.saturating_mul(rank))
        .saturating_mul(2);
    (mtp.num_hidden_layers as u64)
        .saturating_mul(per_layer)
        .saturating_add(markov)
}

fn estimate_vision_weight_bytes(vcfg: &tensa_inkling2::Inkling2VisionConfig) -> u64 {
    let dv = vcfg.hidden_size as u64;
    let mlp = vcfg.mlp_intermediate_size() as u64;
    let per_layer = dv
        .saturating_mul(dv)
        .saturating_mul(4)
        .saturating_add(dv.saturating_mul(mlp).saturating_mul(2))
        .saturating_mul(2);
    let proj = (vcfg.merged_dim() as u64)
        .saturating_mul(vcfg.projection_hidden_dim as u64)
        .saturating_add(
            (vcfg.projection_hidden_dim as u64).saturating_mul(vcfg.text_hidden_size as u64),
        )
        .saturating_mul(2);
    (vcfg.num_hidden_layers as u64)
        .saturating_mul(per_layer)
        .saturating_add(proj)
}

fn estimate_inkling2_bytes(
    cfg: &Inkling2Config,
    max_context: usize,
    kv_precision: KvPrecision,
    requant: Option<RequantConfig>,
    mtp_bytes: u64,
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
    weight_bytes
        .saturating_add(mtp_bytes)
        .saturating_add(kv_bytes)
        .max(GIB)
}
