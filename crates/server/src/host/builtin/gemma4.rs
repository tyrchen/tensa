//! Gemma 4 dense and packed checkpoint admission.

use gemma4_rs::{BaseQuantMode, Gemma4ModelConfig};
use tensa_runtime::ModelCapability;

use super::*;
use crate::gemma4::{
    DEFAULT_GEMMA4_MAX_BODY_BYTES, Gemma4AppState, Gemma4Metrics, Gemma4ModelLoader,
};

const GIB: u64 = 1024 * 1024 * 1024;

checkpoint! {
    /// Gemma 4 chat with optional vision.
    Gemma4 { quant: GemmaQuant = GemmaQuant::Bf16, vision: bool = true } route_group Gemma4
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
        backend: &Backend,
        ctx: &mut PluginContext<'_>,
        mode: RegistrationMode,
    ) -> Result<PluginRegistration, HostError> {
        let quant = match self.quant {
            GemmaQuant::Bf16 => BaseQuantMode::Bf16,
            GemmaQuant::Q4 { group_size } => BaseQuantMode::Q4 { group_size },
            GemmaQuant::Q8 { group_size } => BaseQuantMode::Q8 { group_size },
        };
        let cfg = Gemma4ModelConfig::load_from_dir(&self.source.dir)
            .map_err(|err| self.source.invalid(err))?;
        let metrics = Arc::new(Gemma4Metrics::new());
        let loader = Gemma4ModelLoader::new(
            backend.inner.clone(),
            self.source.dir.clone(),
            quant,
            self.vision,
            metrics.clone(),
        );
        let reg = self.source.register(
            ctx,
            mode,
            "gemma4",
            ModelCapability::Chat,
            estimate_gemma4_bytes(&cfg, quant),
            loader,
        )?;
        ctx.server_state.gemma_chat = Some(Gemma4AppState::on_demand(
            ctx.models.clone(),
            self.source.id.clone(),
            metrics,
            DEFAULT_GEMMA4_MAX_BODY_BYTES,
            ctx.server_state.shutdown_signal(),
        ));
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
    cfg: &gemma4_rs::Gemma4ModelConfig,
    quant: gemma4_rs::BaseQuantMode,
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
            // Interpolate the existing Q4 and Q8 admission estimates. As with
            // those widths, the global bit count approximates mixed checkpoints.
            5 => (base_gib * 39) / 100,
            6 => (base_gib * 44) / 100,
            8 => (base_gib * 55) / 100,
            _ => base_gib,
        }
    } else {
        match quant {
            gemma4_rs::BaseQuantMode::Bf16 => base_gib,
            gemma4_rs::BaseQuantMode::Q8 { .. } => (base_gib * 55) / 100,
            gemma4_rs::BaseQuantMode::Q4 { .. } => base_gib / 3,
        }
    };
    effective.max(2 * GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{
                "model_type": "gemma4",
                "quantization": {"bits": 4, "group_size": 64},
                "text_config": {
                    "hidden_size": 2560, "intermediate_size": 10240, "num_hidden_layers": 2,
                    "num_attention_heads": 8, "num_key_value_heads": 2,
                    "layer_types": ["sliding_attention", "full_attention"]
                }
            }"#;

    #[test]
    fn test_should_reject_invalid_options_before_loading() {
        let spec = ModelSpec::from(
            Gemma4::new("gemma", "missing").quant(GemmaQuant::Q8 { group_size: 0 }),
        );
        assert!(matches!(
            spec.validate(),
            Err(HostError::InvalidConfiguration(_))
        ));
        for spec in [
            Gemma4::new("gemma", "missing").alias("gemma"),
            Gemma4::new("gemma", "missing").alias("fast").alias("fast"),
        ] {
            assert!(matches!(
                ModelSpec::from(spec).validate(),
                Err(HostError::AliasConflict(_))
            ));
        }
    }

    #[tokio::test]
    async fn test_should_register_local_chat_once_without_loading_weights()
    -> Result<(), Box<dyn std::error::Error>> {
        use tensa_runtime::{
            ArtifactStore, BackendMemoryDriver, JobManager, ModelManager, ModelState, RuntimeConfig,
        };

        let temp = tempfile::tempdir()?;
        let dir = temp.path();
        let spec = ModelSpec::from(
            Gemma4::new("gemma", dir)
                .alias("fast")
                .keep_alive(KeepAlive::Never)
                .vision(false),
        );
        assert!(
            matches!(spec.validate(), Err(HostError::InvalidCheckpoint {model,path,..}) if model == "gemma" && path == dir)
        );
        tokio::fs::write(dir.join("config.json"), CONFIG).await?;
        tokio::fs::write(dir.join("tokenizer.json"), "{}").await?;
        tokio::fs::write(dir.join("model.safetensors"), []).await?;
        spec.validate()?;
        assert_eq!(spec.aliases(), ["fast"]);
        // CI also runs on machines with no GPU. Keep the layout checks above device-independent.
        let Ok(backend) = Backend::open() else {
            return Ok(());
        };
        let models = ModelManager::new(
            Arc::new(BackendMemoryDriver::new(backend.inner.clone())),
            RuntimeConfig::default(),
        );
        let mut state = crate::TensaServerState::new(
            models.clone(),
            JobManager::new(),
            ArtifactStore::open(dir)?,
            "test",
        );
        let mut ctx = PluginContext {
            models: &models,
            server_state: &mut state,
            data_dir: dir,
            default_keep_alive_s: 42,
        };
        let reg = spec.register(&backend, &mut ctx)?;
        assert_eq!(reg.advertised_capabilities, ["chat"]);
        assert_eq!(reg.preload_models, ["gemma"]);
        assert!(ctx.server_state.gemma_chat.is_some());
        let other = ModelSpec::from(Gemma4::new("gemma", dir).keep_alive(KeepAlive::Immediate));
        assert!(
            matches!(other.register(&backend, &mut ctx), Err(HostError::DuplicateModelId(id)) if id == "gemma")
        );
        let snapshots = models.list_models();
        let [only] = snapshots.as_slice() else {
            return Err("expected one registered model".into());
        };
        assert_eq!(only.descriptor.default_keep_alive_s, Some(u64::MAX));
        assert_eq!(only.descriptor.estimated_bytes, 5 * GIB);
        assert_eq!(only.descriptor.source_path.as_deref(), Some(dir));
        assert_eq!(only.state, ModelState::Unloaded);
        assert!(!only.pinned);
        Ok(())
    }

    #[test]
    fn test_should_estimate_packed_checkpoint_width() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg = gemma4_rs::Gemma4ModelConfig::from_json_str(CONFIG)?;
        let mut previous = 0;
        for bits in [4, 5, 6, 8] {
            cfg.quantization
                .as_mut()
                .ok_or("missing quantization")?
                .bits = bits;
            let estimate = super::estimate_gemma4_bytes(&cfg, gemma4_rs::BaseQuantMode::Bf16);
            assert!(estimate > previous && estimate < 15 * super::GIB);
            previous = estimate;
        }
        Ok(())
    }
}
