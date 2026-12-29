//! Nemotron-H (`nemotron_h`, e.g. `Cascade-3-30B-A3B`) checkpoint admission (`clade:RFC-160`,
//! `clade:PLAN-122` Phase 3).
#![forbid(unsafe_code)]

use tensa_nemotron::{
    DEFAULT_PREFIX_CACHE_SLOTS, NemotronConfig, NemotronKvPrecision, NemotronWeightFormat,
    detect_weight_format,
};
use tensa_runtime::ModelCapability;
use tensa_server::host::ChatBackendRegistration;

use super::*;
use crate::{
    chat_bridges::{CountersMetricsSource, NemotronChatBackend},
    nemotron::{
        DEFAULT_NEMOTRON_MAX_BODY_BYTES, DEFAULT_NEMOTRON_MAX_CONTEXT, NemotronAppState,
        NemotronMetrics, NemotronModelLoader,
    },
};

/// KV cache precision choice for the 6 NoPE attention layers in `Nemotron-H`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NemotronKvBits {
    /// Lossless BF16 KV cache (default; `6 KiB/token` across all 6 attention layers).
    #[default]
    Bf16,
    /// 4-bit Walsh-Hadamard rotated KV cache (`~1.6 KiB/token`; fits 1M context in ~1.6 GiB).
    RotQ4,
}

impl NemotronKvBits {
    #[must_use]
    const fn to_engine(self) -> NemotronKvPrecision {
        match self {
            Self::Bf16 => NemotronKvPrecision::Bf16,
            Self::RotQ4 => NemotronKvPrecision::RotQ4,
        }
    }
}

impl std::str::FromStr for NemotronKvBits {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "16" | "bf16" | "fp16" | "native" => Ok(Self::Bf16),
            "4" | "q4" | "rot4" | "rotq4" | "4bit" => Ok(Self::RotQ4),
            other => Err(format!(
                "invalid --nemotron-kv-bits `{other}`: expected `16` (`bf16`) or `4` (`rotq4`)"
            )),
        }
    }
}

checkpoint! {
    /// Nemotron-H (`nemotron_h`) hybrid Mamba-2 + ReLU² MoE + NoPE Attention chat model.
    Nemotron {
        kv_bits: NemotronKvBits = NemotronKvBits::Bf16,
        max_context: usize = DEFAULT_NEMOTRON_MAX_CONTEXT,
        prefix_slots: usize = DEFAULT_PREFIX_CACHE_SLOTS,
    } family "nemotron" group NEMOTRON
}

impl Nemotron {
    /// Selects attention KV cache precision (`Bf16` or `RotQ4`).
    pub fn kv_bits(mut self, kv_bits: NemotronKvBits) -> Self {
        self.kv_bits = kv_bits;
        self
    }

    /// Sets the maximum logical context window allocated in the hybrid cache.
    pub fn max_context(mut self, max_context: usize) -> Self {
        self.max_context = max_context;
        self
    }

    /// Sets bounded LRU prefix snapshot cache slot count (`0` disables prefix caching).
    pub fn prefix_slots(mut self, prefix_slots: usize) -> Self {
        self.prefix_slots = prefix_slots;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        if self.max_context == 0 {
            return Err(HostError::InvalidConfiguration(
                "nemotron max_context must be >= 1".into(),
            ));
        }
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let cfg = NemotronConfig::from_checkpoint_dir(&self.source.dir)
            .map_err(|err| self.source.invalid(err))?;
        let kv_precision = self.kv_bits.to_engine();
        let effective_ctx = self.max_context.min(cfg.max_position_embeddings);
        let metrics = Arc::new(NemotronMetrics::new());
        let loader = NemotronModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            effective_ctx,
            kv_precision,
            Arc::clone(&metrics),
        )
        .with_prefix_slots(self.prefix_slots);

        let mut reg = self.source.register(
            ctx,
            "nemotron",
            ModelCapability::Chat,
            estimate_nemotron_bytes(&self.source.dir, &cfg, effective_ctx, kv_precision),
            loader,
        )?;
        let app = Arc::new(NemotronAppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            Arc::clone(&metrics),
            DEFAULT_NEMOTRON_MAX_BODY_BYTES,
            ctx.shutdown.clone(),
        ));
        ctx.server_state.insert_extension_arc(Arc::clone(&app));
        reg.max_body_bytes = Some(DEFAULT_NEMOTRON_MAX_BODY_BYTES);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(NemotronChatBackend::new(app)),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "nemotron",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

fn estimate_nemotron_bytes(
    dir: &std::path::Path,
    cfg: &NemotronConfig,
    max_context: usize,
    precision: NemotronKvPrecision,
) -> u64 {
    let sched = cfg.schedule();
    let d = cfg.hidden_size as u64;
    // Detect actual checkpoint weight format (`MLX-Affine` / `ModelOpt NVFP4` / `BF16`) via
    // `SafetensorsRepo` so ModelOpt NVFP4 checkpoints (~18 GiB) are not over-estimated as BF16.
    let detected = tensa_core::SafetensorsRepo::open(dir)
        .ok()
        .and_then(|repo| detect_weight_format(&repo, cfg, &sched).ok());
    let (bytes_per_param_num, bytes_per_param_den): (u64, u64) = match detected {
        Some(NemotronWeightFormat::Nvfp4ModelOpt) => (11, 20),
        Some(NemotronWeightFormat::MlxAffine { bits, .. }) if bits <= 4 => (11, 20),
        Some(NemotronWeightFormat::MlxAffine { .. }) => (21, 20),
        Some(NemotronWeightFormat::Bf16 | _) => (2, 1),
        None => match cfg.mlx_quant {
            Some(q) if q.bits <= 4 => (11, 20),
            Some(_) => (21, 20),
            None => (2, 1),
        },
    };

    let embed_params =
        (cfg.vocab_size as u64).saturating_mul(d) * if cfg.tie_word_embeddings { 1 } else { 2 };
    let mamba_params = (sched.num_mamba as u64)
        .saturating_mul(d)
        .saturating_mul((cfg.mamba_in_proj_dim() + cfg.mamba_d_inner()) as u64);
    let moe_params = (sched.num_moe as u64)
        .saturating_mul(d)
        .saturating_mul(2)
        .saturating_mul(
            (cfg.n_routed_experts * cfg.moe_intermediate_size
                + cfg.n_shared_experts * cfg.moe_shared_expert_intermediate_size)
                as u64,
        );
    let attn_params = (sched.num_attention as u64)
        .saturating_mul(d)
        .saturating_mul(
            2 * (cfg.num_attention_heads * cfg.head_dim + cfg.num_key_value_heads * cfg.head_dim)
                as u64,
        );
    let total_params = embed_params
        .saturating_add(mamba_params)
        .saturating_add(moe_params)
        .saturating_add(attn_params);
    let weights_bytes = total_params.saturating_mul(bytes_per_param_num) / bytes_per_param_den;

    // Fixed Mamba-2 state (~47 MiB for Cascade-3) + 6-layer NoPE KV cache.
    let mamba_state = (sched.num_mamba as u64).saturating_mul(
        ((cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size) as u64) * 4
            + ((cfg.mamba_conv_dim() * cfg.conv_kernel.saturating_sub(1)) as u64) * 4,
    );
    let kv_per_tok = (sched.num_attention as u64)
        .saturating_mul((cfg.num_key_value_heads * cfg.head_dim) as u64)
        .saturating_mul(match precision {
            NemotronKvPrecision::Bf16 => 4,
            NemotronKvPrecision::RotQ4 | _ => 1,
        });
    let kv_bytes = kv_per_tok.saturating_mul(max_context as u64);
    // Add 512 MiB scratch headroom.
    weights_bytes
        .saturating_add(mamba_state)
        .saturating_add(kv_bytes)
        .saturating_add(512 * 1024 * 1024)
}
