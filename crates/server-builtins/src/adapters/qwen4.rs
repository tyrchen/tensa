//! Qwen configuration, tokenizer and on-demand engine assembly.

use std::{net::SocketAddr, str::FromStr};

use arc_swap::ArcSwap;
use secrecy::ExposeSecret;
use tensa_qwen4::{
    core::{AnePrefillPolicy, DenseBits as CoreBits, PagedKvPolicy, ServerConfig},
    tokenizer::{GuidanceFactory, Qwen4Tokenizer},
};
use tensa_runtime::ModelCapability;
use tensa_server::host::ChatBackendRegistration;
use tokio::sync::Semaphore;

use super::*;
use crate::{
    chat_bridges::{
        CountersMetricsSource, Qwen4ChatBackend, Qwen4HealthContributor, Qwen4RequestGuard,
    },
    qwen4::{
        AppState, ChatBackend as QwenInnerBackend, actor::Qwen4EngineLoader,
        metrics::ServerMetrics, middleware::build_rate_limiter, store::ConversationStore,
    },
};

/// Load-time precision for Qwen dense projections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DenseBits {
    /// Retain the checkpoint's precision.
    #[default]
    Native,
    /// Requantize to six bits.
    Bits6,
    /// Requantize to four bits.
    Bits4,
}

/// Paged key/value cache policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PagedKv {
    /// Switch at the configured token threshold.
    #[default]
    Auto,
    /// Always page.
    On,
    /// Use contiguous cache storage.
    Off,
}

impl FromStr for DenseBits {
    type Err = String;
    fn from_str(raw: &str) -> Result<Self, String> {
        Ok(
            match raw
                .parse::<CoreBits>()
                .map_err(|err| format!("invalid --dense-bits `{raw}`: {err}"))?
            {
                CoreBits::Native => Self::Native,
                CoreBits::Bits6 => Self::Bits6,
                CoreBits::Bits4 => Self::Bits4,
            },
        )
    }
}

impl FromStr for PagedKv {
    type Err = String;
    fn from_str(raw: &str) -> Result<Self, String> {
        Ok(
            match raw
                .parse::<PagedKvPolicy>()
                .map_err(|err| format!("invalid --qwen4-paged-kv `{raw}`: {err}"))?
            {
                PagedKvPolicy::Auto => Self::Auto,
                PagedKvPolicy::On => Self::On,
                PagedKvPolicy::Off => Self::Off,
            },
        )
    }
}

/// Apple Neural Engine heterogeneous prefill policy for Qwen4.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnePrefill {
    /// Automatically enable on compatible Apple Silicon Macs without GPU NAX matrix units.
    #[default]
    Auto,
    /// Lossless FP16 ANE weights (`~3.56 GB`).
    Fp16,
    /// Per-channel Int8 ANE weights (`~1.78 GB`; shared expert stays FP16).
    Int8,
    /// Disable ANE prefill (100% native GPU).
    Off,
}

impl FromStr for AnePrefill {
    type Err = String;
    fn from_str(raw: &str) -> Result<Self, String> {
        Ok(
            match raw
                .parse::<AnePrefillPolicy>()
                .map_err(|err| format!("invalid --ane-prefill `{raw}`: {err}"))?
            {
                AnePrefillPolicy::Auto => Self::Auto,
                AnePrefillPolicy::Fp16 => Self::Fp16,
                AnePrefillPolicy::Int8 => Self::Int8,
                AnePrefillPolicy::Off => Self::Off,
            },
        )
    }
}

checkpoint! {
    /// Qwen4 chat. Explicit options override the optional YAML configuration.
    Qwen4 {
        tokenizer: Option<PathBuf> = None,
        chat_template: Option<PathBuf> = None,
        config: Option<PathBuf> = None,
        bind: Option<SocketAddr> = None,
        dense_bits: Option<DenseBits> = None,
        paged_kv: Option<PagedKv> = None,
        paged_kv_threshold: Option<u32> = None,
        kv_hot_tokens: Option<u32> = None,
        kv_spill_dir: Option<PathBuf> = None,
        kv_snapshot_dir: Option<PathBuf> = None,
        dflash2_dir: Option<PathBuf> = None,
        dflash2_format: Option<String> = None,
        ple_disk: Option<bool> = None,
        ane_prefill: Option<AnePrefill> = None,
        max_concurrency: Option<usize> = None,
    } group QWEN4
}

impl Qwen4 {
    /// Overrides tokenizer.json.
    pub fn tokenizer(mut self, value: impl Into<PathBuf>) -> Self {
        self.tokenizer = Some(value.into());
        self
    }
    /// Overrides the chat template.
    pub fn chat_template(mut self, value: impl Into<PathBuf>) -> Self {
        self.chat_template = Some(value.into());
        self
    }
    /// Loads a YAML server configuration including virtual aliases.
    pub fn config(mut self, value: impl Into<PathBuf>) -> Self {
        self.config = Some(value.into());
        self
    }
    /// Overrides the server address recorded in the configuration.
    pub fn bind(mut self, value: SocketAddr) -> Self {
        self.bind = Some(value);
        self
    }
    /// Selects dense projection precision.
    pub fn dense_bits(mut self, value: DenseBits) -> Self {
        self.dense_bits = Some(value);
        self
    }
    /// Selects key/value cache paging.
    pub fn paged_kv(mut self, value: PagedKv) -> Self {
        self.paged_kv = Some(value);
        self
    }
    /// Sets the automatic paging threshold in tokens.
    pub fn paged_kv_threshold(mut self, value: u32) -> Self {
        self.paged_kv_threshold = Some(value);
        self
    }
    /// Sets the hot token count.
    pub fn kv_hot_tokens(mut self, value: u32) -> Self {
        self.kv_hot_tokens = Some(value);
        self
    }
    /// Specifies local cache spill storage.
    pub fn kv_spill_dir(mut self, value: impl Into<PathBuf>) -> Self {
        self.kv_spill_dir = Some(value.into());
        self
    }
    /// Specifies local cache snapshot storage.
    pub fn kv_snapshot_dir(mut self, value: impl Into<PathBuf>) -> Self {
        self.kv_snapshot_dir = Some(value.into());
        self
    }
    /// Sets the DFlash2 draft checkpoint.
    pub fn dflash2_dir(mut self, value: impl Into<PathBuf>) -> Self {
        self.dflash2_dir = Some(value.into());
        self
    }
    /// Selects DFlash2 weight format (mxfp4, bf16, q4 or q8).
    pub fn dflash2_format(mut self, value: impl Into<String>) -> Self {
        self.dflash2_format = Some(value.into());
        self
    }
    /// Enables disk-backed PLE.
    pub fn ple_disk(mut self, value: bool) -> Self {
        self.ple_disk = Some(value);
        self
    }
    /// Selects Apple Neural Engine heterogeneous prefill policy (`auto`, `fp16`, `int8`, `off`).
    pub fn ane_prefill(mut self, value: AnePrefill) -> Self {
        self.ane_prefill = Some(value);
        self
    }
    /// Limits concurrent requests to 1–128.
    pub fn max_concurrency(mut self, value: usize) -> Self {
        self.max_concurrency = Some(value);
        self
    }
    fn check(&self) -> Result<(), HostError> {
        if let Some(limit) = self.max_concurrency
            && !(1..=128).contains(&limit)
        {
            return Err(HostError::InvalidConfiguration(
                "max_concurrency must be within 1..=128".into(),
            ));
        }
        self.source.validate_weights(&["config.json"])?;
        let base_cfg = self.load_base_config()?;
        let tok_path = self.resolve_tokenizer_path(base_cfg.tokenizer_path.as_deref());
        if !tok_path.is_file() {
            return Err(self.source.invalid("missing tokenizer file"));
        }
        Ok(())
    }

    fn load_base_config(&self) -> Result<ServerConfig, HostError> {
        if let Some(path) = &self.config {
            ServerConfig::load(Some(path)).map_err(|err| {
                HostError::InvalidConfiguration(format!(
                    "failed to load config {}: {err}",
                    path.display()
                ))
            })
        } else {
            Ok(ServerConfig::default())
        }
    }

    fn resolve_tokenizer_path(&self, yaml_tokenizer: Option<&Path>) -> PathBuf {
        self.tokenizer
            .clone()
            .or_else(|| yaml_tokenizer.map(Path::to_path_buf))
            .unwrap_or_else(|| self.source.dir.join("tokenizer.json"))
    }

    fn settings(&self, mode: RegistrationMode) -> Result<ServerConfig, HostError> {
        let mut cfg = self.load_base_config()?;
        cfg.model_dir = self.source.dir.clone();
        cfg.tokenizer_path = Some(self.resolve_tokenizer_path(cfg.tokenizer_path.as_deref()));
        cfg.chat_template_path = self.chat_template.clone().or(cfg.chat_template_path);
        if let Some(addr) = self.bind {
            cfg.listen_addr = addr;
        }
        if let Some(bits) = self.dense_bits {
            cfg.dense_bits = match bits {
                DenseBits::Native => CoreBits::Native,
                DenseBits::Bits6 => CoreBits::Bits6,
                DenseBits::Bits4 => CoreBits::Bits4,
            };
        }
        if let Some(policy) = self.paged_kv {
            cfg.qwen4_paged_kv = match policy {
                PagedKv::Auto => PagedKvPolicy::Auto,
                PagedKv::Off => PagedKvPolicy::Off,
                PagedKv::On => PagedKvPolicy::On,
            };
        }
        if let Some(n) = self.paged_kv_threshold {
            cfg.qwen4_paged_kv_threshold = n;
        }
        if let Some(n) = self.kv_hot_tokens {
            cfg.qwen4_kv_hot_tokens = n;
        }
        if let Some(n) = self.max_concurrency {
            cfg.max_concurrency = n;
        }
        if let Some(enabled) = self.ple_disk {
            cfg.ple_disk = enabled;
        }
        if let Some(policy) = self.ane_prefill {
            cfg.ane_prefill = match policy {
                AnePrefill::Auto => AnePrefillPolicy::Auto,
                AnePrefill::Fp16 => AnePrefillPolicy::Fp16,
                AnePrefill::Int8 => AnePrefillPolicy::Int8,
                AnePrefill::Off => AnePrefillPolicy::Off,
            };
        }
        cfg.qwen4_kv_spill_dir = self.kv_spill_dir.clone().or(cfg.qwen4_kv_spill_dir);
        cfg.qwen4_kv_snapshot_dir = self.kv_snapshot_dir.clone().or(cfg.qwen4_kv_snapshot_dir);
        cfg.dflash2_dir = self.dflash2_dir.clone().or(cfg.dflash2_dir);
        if let Some(fmt) = &self.dflash2_format {
            if !matches!(
                fmt.trim().to_ascii_lowercase().as_str(),
                "mxfp4"
                    | "fp4"
                    | "bf16"
                    | "native"
                    | "q4"
                    | "int4"
                    | "4"
                    | "q4-affine"
                    | "q8"
                    | "int8"
                    | "8"
                    | "q8-affine"
            ) {
                return Err(HostError::InvalidConfiguration(format!(
                    "invalid --dflash2-format `{fmt}`: expected `mxfp4`, `bf16`, `q4`, or `q8`"
                )));
            }
            cfg.dflash2_format = Some(fmt.clone());
        }
        if mode == RegistrationMode::Explicit {
            if cfg.chat_template_path.is_none() {
                let template = self.source.dir.join("chat_template.jinja");
                cfg.chat_template_path = template.is_file().then_some(template);
            }
            let default = cfg
                .aliases
                .get(&self.source.id)
                .or_else(|| cfg.aliases.get("qwen4-35b-a3b"))
                .or_else(|| {
                    cfg.aliases
                        .iter()
                        .min_by_key(|(name, _)| *name)
                        .map(|(_, alias)| alias)
                })
                .cloned()
                .ok_or_else(|| HostError::InvalidConfiguration("empty Qwen alias table".into()))?;
            cfg.aliases
                .entry(self.source.id.clone())
                .or_insert_with(|| default.clone());
            for name in &self.source.aliases {
                // Explicitly moving a compatibility name to another checkpoint
                // must retain its reasoning policy (including Claude Haiku).
                let policy = cfg.resolve_alias(name).unwrap_or(&default).clone();
                cfg.aliases.insert(name.clone(), policy);
            }
            cfg.validate()
                .map_err(|err| HostError::InvalidConfiguration(err.to_string()))?;
        }
        Ok(cfg)
    }

    fn install(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let mode = ctx.mode;
        let cfg = self.settings(mode)?;
        let tok_path = cfg.resolved_tokenizer_path();
        let tokenizer = Qwen4Tokenizer::from_files(&tok_path, cfg.chat_template_path.as_deref())
            .map_err(|err| {
                self.source.invalid(format!(
                    "failed to load tokenizer {}: {err}",
                    tok_path.display()
                ))
            })?;
        let guidance = GuidanceFactory::from_tokenizer_file(&tok_path, None)
            .inspect_err(|err| tracing::warn!(error = %err, "structured output guidance factory unavailable"))
            .ok();
        let message_end_tokens = tokenizer
            .encode("<|im_end|>\n")
            .unwrap_or_else(|_| vec![248_046]);
        let metrics = Arc::new(ServerMetrics::new());
        let loader = Qwen4EngineLoader::new(
            ctx.backend.device(),
            cfg.clone(),
            Arc::clone(&metrics),
            message_end_tokens,
        );
        let mut reg =
            self.source
                .register(ctx, "qwen4", ModelCapability::Chat, 20 << 30, loader)?;

        let existing = ctx
            .family_state
            .get("qwen4:first")
            .and_then(|v| v.downcast_ref::<AppState>())
            .cloned();

        let (store, rate_limiter) = if let Some(first) = existing {
            let a = first.config.load();
            if a.api_key.is_some() != cfg.api_key.is_some()
                || !a.verify_api_key(cfg.api_key.as_ref().map(|key| key.expose_secret()))
                || a.rate_limit_rpm != cfg.rate_limit_rpm
                || a.rate_limit_burst != cfg.rate_limit_burst
            {
                return Err(HostError::InvalidConfiguration(
                    "all Qwen checkpoints must share API key and rate limit settings".into(),
                ));
            }
            (first.store, first.rate_limiter)
        } else {
            let store = match ctx.conversations {
                Conversations::Disabled => None,
                Conversations::Default => {
                    let result =
                        ConversationStore::open(ctx.data_dir.join("conversations.sqlite3"));
                    if mode == RegistrationMode::Serve {
                        result
                            .inspect_err(|err| {
                                tracing::warn!(error = %err, "failed to open conversations store")
                            })
                            .ok()
                    } else {
                        Some(result.map_err(store_error)?)
                    }
                }
                Conversations::InMemory => {
                    Some(ConversationStore::open_in_memory().map_err(store_error)?)
                }
                Conversations::Sqlite(path) => {
                    Some(ConversationStore::open(path).map_err(store_error)?)
                }
                _ => None,
            };
            let rate_limiter = Arc::new(ArcSwap::from_pointee(build_rate_limiter(&cfg)));
            (store, rate_limiter)
        };

        let max_body_bytes = cfg.max_body_bytes;
        let app = Arc::new(AppState {
            concurrency: Arc::new(Semaphore::new(cfg.max_concurrency.max(1))),
            rate_limiter,
            config: Arc::new(ArcSwap::from_pointee(cfg)),
            backend: QwenInnerBackend::OnDemand {
                manager: ctx.models.clone(),
                model_id: self.source.id.clone(),
            },
            tokenizer,
            guidance,
            metrics: Arc::clone(&metrics),
            store,
        });
        ctx.family_state
            .entry("qwen4:first".into())
            .or_insert_with(|| Arc::clone(&app) as Arc<dyn std::any::Any + Send + Sync>);

        reg.max_body_bytes = Some(max_body_bytes);
        reg.chat_backend = Some(ChatBackendRegistration {
            canonical_id: self.source.id.clone(),
            backend: Arc::new(Qwen4ChatBackend::new(Arc::clone(&app))),
            is_primary: ctx.is_primary,
        });
        reg.metrics_source = Some(Arc::new(CountersMetricsSource::managed(
            self.source.id.clone(),
            "qwen4",
            Arc::clone(&metrics.counters),
        )));
        if ctx.is_primary {
            ctx.server_state.insert_extension_arc(Arc::clone(&app));
            reg.v1_router = Some(crate::qwen4::build_proprietary_v1_router(
                app.as_ref().clone(),
            ));
            reg.health_contributor = Some(Arc::new(Qwen4HealthContributor::new(Arc::clone(&app))));
            reg.request_guard = Some(Arc::new(Qwen4RequestGuard::new(app)));
        }
        Ok(reg)
    }
}

fn store_error(err: impl std::fmt::Display) -> HostError {
    HostError::InvalidConfiguration(format!("failed to open conversations store: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_preserve_daemon_aliases_and_resolve_explicit_names() -> Result<(), HostError> {
        let model = Qwen4::new("local", "weights")
            .alias("fast")
            .max_concurrency(5)
            .dense_bits(DenseBits::Bits6)
            .paged_kv(PagedKv::Off)
            .ane_prefill(AnePrefill::Int8)
            .kv_hot_tokens(100);
        let cfg = model.settings(RegistrationMode::Explicit)?;
        assert_eq!(cfg.max_concurrency, 5);
        assert_eq!(cfg.dense_bits, CoreBits::Bits6);
        assert_eq!(cfg.qwen4_paged_kv, PagedKvPolicy::Off);
        assert_eq!(cfg.ane_prefill, AnePrefillPolicy::Int8);
        assert_eq!(cfg.qwen4_kv_hot_tokens, 100);
        assert!(cfg.resolve_alias("local").is_some());
        assert_eq!(cfg.resolve_alias("fast"), cfg.resolve_alias("local"));
        let daemon = model.settings(RegistrationMode::Serve)?;
        assert_eq!(daemon.aliases, ServerConfig::default().aliases);
        assert!(matches!(
            model.max_concurrency(0).check(),
            Err(HostError::InvalidConfiguration(_))
        ));
        Ok(())
    }

    #[tokio::test]
    async fn test_should_honor_yaml_tokenizer_path_unless_builder_overrides()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let weights = dir.path().join("weights");
        let external = dir.path().join("external");
        tokio::fs::create_dir_all(&weights).await?;
        tokio::fs::create_dir_all(&external).await?;
        tokio::fs::write(weights.join("config.json"), "{}").await?;
        tokio::fs::write(weights.join("model.safetensors"), []).await?;
        let yaml_tok = external.join("yaml-tokenizer.json");
        let cli_tok = external.join("override-tokenizer.json");
        tokio::fs::write(&yaml_tok, "{}").await?;
        tokio::fs::write(&cli_tok, "{}").await?;
        let config_path = dir.path().join("server.yaml");
        tokio::fs::write(
            &config_path,
            format!("tokenizerPath: {}\n", yaml_tok.display()),
        )
        .await?;

        // YAML tokenizerPath succeeds even without weights/tokenizer.json.
        let from_yaml = Qwen4::new("local", &weights).config(&config_path);
        from_yaml.check()?;
        let cfg = from_yaml.settings(RegistrationMode::Explicit)?;
        assert_eq!(cfg.tokenizer_path.as_deref(), Some(yaml_tok.as_path()));

        // Explicit builder override takes precedence over YAML tokenizerPath.
        let overridden = Qwen4::new("local", &weights)
            .config(&config_path)
            .tokenizer(&cli_tok);
        overridden.check()?;
        let cfg = overridden.settings(RegistrationMode::Explicit)?;
        assert_eq!(cfg.tokenizer_path.as_deref(), Some(cli_tok.as_path()));

        // Without YAML or override, falls back to weights/tokenizer.json and fails when absent.
        let fallback = Qwen4::new("local", &weights);
        assert!(matches!(
            fallback.check(),
            Err(HostError::InvalidCheckpoint { .. })
        ));
        Ok(())
    }
}
