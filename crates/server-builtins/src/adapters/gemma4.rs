//! Gemma 4 dense and packed checkpoint admission.

use tensa_gemma4::{BaseQuantMode, Gemma4ModelConfig};
use tensa_runtime::ModelCapability;
use tensa_server::host::ChatBackendRegistration;

use super::*;
use crate::{
    chat_bridges::{CountersMetricsSource, Gemma4ChatBackend},
    gemma4::{DEFAULT_GEMMA4_MAX_BODY_BYTES, Gemma4AppState, Gemma4Metrics, Gemma4ModelLoader},
};

const GIB: u64 = 1024 * 1024 * 1024;

checkpoint! {
    /// Gemma 4 chat with optional vision.
    Gemma4 { quant: GemmaQuant = GemmaQuant::Bf16, vision: bool = true } family "gemma4" group GEMMA4
}

impl Gemma4 {
    /// Selects load-time quantization for dense weights.
    pub fn quant(mut self, quant: GemmaQuant) -> Self {
        self.quant = quant;
        self
    }
    /// Enables or disables vision loading (enabled by default).
    pub fn vision(mut self, enabled: bool) -> Self {
        self.vision = enabled;
        self
    }

    fn check(&self) -> Result<(), HostError> {
        self.quant.validate()?;
        self.source
            .validate_weights(&["config.json", "tokenizer.json"])
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let quant = match self.quant {
            GemmaQuant::Bf16 => BaseQuantMode::Bf16,
            GemmaQuant::Q4 { group_size } => BaseQuantMode::Q4 { group_size },
            GemmaQuant::Q8 { group_size } => BaseQuantMode::Q8 { group_size },
        };
        let cfg = Gemma4ModelConfig::load_from_dir(&self.source.dir)
            .map_err(|err| self.source.invalid(err))?;
        let metrics = Arc::new(Gemma4Metrics::new());
        let loader = Gemma4ModelLoader::new(
            ctx.backend.device(),
            self.source.dir.clone(),
            quant,
            self.vision,
            Arc::clone(&metrics),
        );
        let mut reg = self.source.register(
            ctx,
            "gemma4",
            ModelCapability::Chat,
            estimate_gemma4_bytes(&cfg, quant),
            loader,
        )?;
        let app = Arc::new(Gemma4AppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            Arc::clone(&metrics),
            DEFAULT_GEMMA4_MAX_BODY_BYTES,
            ctx.shutdown.clone(),
        ));
        ctx.server_state.insert_extension_arc(Arc::clone(&app));
        reg.max_body_bytes = Some(DEFAULT_GEMMA4_MAX_BODY_BYTES);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(Gemma4ChatBackend::new(app)),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "gemma4",
            Arc::clone(&metrics.counters),
        )));
        Ok(reg)
    }
}

impl std::str::FromStr for GemmaQuant {
    type Err = String;
    fn from_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "native" => Ok(Self::Bf16),
            "q8" | "int8" | "8" | "8bit" => Ok(Self::Q8 { group_size: 64 }),
            "q4" | "int4" | "4" | "4bit" => Ok(Self::Q4 { group_size: 64 }),
            other => Err(format!(
                "invalid --gemma4-quant `{other}`: expected `bf16`, `q8`, or `q4`"
            )),
        }
    }
}

fn estimate_gemma4_bytes(
    cfg: &tensa_gemma4::Gemma4ModelConfig,
    quant: tensa_gemma4::BaseQuantMode,
) -> u64 {
    let layers = cfg.text.num_hidden_layers as u64;
    let hidden = cfg.text.hidden_size as u64;
    let base_gib = match (layers, hidden) {
        (0..=36, 0..=2048) => 9 * GIB,     // E2B BF16 (~8-9 GiB)
        (0..=44, 2049..=3072) => 15 * GIB, // E4B BF16 (~14-15 GiB)
        (0..=52, 3073..=4096) => 24 * GIB, // 12B BF16 (~23-24 GiB)
        _ => 62 * GIB,                     // 31B BF16 (~60-62 GiB)
    };
    let effective = if let Some(ref preq) = cfg.quantization {
        match preq.bits {
            4 => base_gib / 3,
            5 => (base_gib * 39) / 100,
            6 => (base_gib * 44) / 100,
            8 => (base_gib * 55) / 100,
            _ => base_gib,
        }
    } else {
        match quant {
            tensa_gemma4::BaseQuantMode::Bf16 => base_gib,
            tensa_gemma4::BaseQuantMode::Q8 { .. } => (base_gib * 55) / 100,
            tensa_gemma4::BaseQuantMode::Q4 { .. } => base_gib / 3,
        }
    };
    effective.max(2 * GIB)
}
