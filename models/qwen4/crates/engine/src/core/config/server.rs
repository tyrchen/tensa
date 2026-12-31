use std::{
    collections::HashMap,
    fmt,
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
};

use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use subtle::ConstantTimeEq;

use super::{
    DEFAULT_PAGED_KV_THRESHOLD, DenseBits, LmHeadBits, PagedKvPolicy, PleBits, RuntimeProfile,
    VirtualModelAlias, VocabFilter, default_true,
};
use crate::core::{
    error::{CoreError, Result},
    types::ReasoningEffort,
};

/// Complete runtime configuration for `qwen4-rs-server`, loaded from YAML + env + CLI overrides.
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ServerConfig {
    /// Socket address to bind (defaults to `127.0.0.1:8080`).
    #[serde(default = "default_listen_addr")]
    pub listen_addr: SocketAddr,
    /// Local path to the Qwen4 MLX-format quantized safetensors directory (e.g.
    /// `Qwen4-35B-A3B-oQ4e-mtp`).
    #[serde(default)]
    pub model_dir: PathBuf,
    /// Optional explicit path to `tokenizer.json` (defaults to `<model_dir>/tokenizer.json`).
    #[serde(default)]
    pub tokenizer_path: Option<PathBuf>,
    /// Optional explicit path to `chat_template.jinja` (defaults to sibling of `tokenizer.json`).
    #[serde(default)]
    pub chat_template_path: Option<PathBuf>,
    /// Wired GPU memory limit in GiB (recommended: `48` on 64 GB M5 Pro).
    #[serde(default = "default_wired_limit_gib")]
    pub wired_limit_gib: usize,
    /// Enable embedded Lightning MTP speculative decoding when present in checkpoint.
    #[serde(default = "default_true")]
    pub mtp_enabled: bool,
    /// Speculative draft depth `K` per verify pass (M5 Pro Pareto optimum: `2`).
    #[serde(default = "default_mtp_depth")]
    pub mtp_draft_depth: usize,
    /// Optional high-level runtime profile preset (`native` | `balanced` | `fast` | `compact`).
    /// Individual fields (`dense_bits`, `vocab_filter`, `lm_head_bits`, `ple_bits`,
    /// `ple_resident`) override specific settings from the profile.
    #[serde(default)]
    pub profile: Option<RuntimeProfile>,
    /// Optional load-time bit-width compression for 8-bit dense projections (`native` | `6` |
    /// `4`).
    #[serde(default)]
    pub dense_bits: DenseBits,
    /// Optional output-head vocabulary filter (`all` | `zh-en`, `clade:DES-399`).
    #[serde(default)]
    pub vocab_filter: VocabFilter,
    /// Optional load-time GPU compression for `lm_head` (`native` | `4`, `clade:DES-399`).
    #[serde(default)]
    pub lm_head_bits: LmHeadBits,
    /// Optional load-time GPU compression for the Layer-1 PLE n-gram table (`native` | `3`,
    /// `clade:DES-399`).
    #[serde(default)]
    pub ple_bits: PleBits,
    /// Whether to pin the 12.23 GiB Layer-1 PLE table in the `MTLResidencySet` wired lock
    /// (default: `true`; set `false` to release ~12.2 GiB wired RAM with near-zero speed impact).
    #[serde(default = "default_true")]
    pub ple_resident: bool,
    /// Read Layer-1 PLE n-gram rows on demand via direct `pread` instead of allocating the
    /// 12.23 GiB GPU table (default: `false`; also honors `TENSA_PLE_DISK=1`).
    #[serde(default)]
    pub ple_disk: bool,
    /// Optional local directory containing a DFlash2 parallel speculative draft checkpoint
    /// (default: `None` — disabled unless explicitly configured).
    #[serde(default)]
    pub dflash2_dir: Option<PathBuf>,
    /// Optional DFlash2 draft weight format (`mxfp4` | `bf16` | `q4` | `q8`; defaults to `mxfp4`).
    #[serde(default)]
    pub dflash2_format: Option<String>,
    /// Allow startup when NAX GEMM kernels are absent on M5+ hosts (testing only).
    #[serde(default)]
    pub allow_missing_nax: bool,
    /// Maximum HTTP request body size in bytes (default: 8 MiB).
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    /// Maximum concurrent in-flight HTTP requests queued ahead of the Metal actor.
    #[serde(default = "default_max_concurrency")]
    pub max_concurrency: usize,
    /// Per-request deadline in seconds.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
    /// Maximum number of resident `/v1/state/*` hybrid cache handles held in the LRU pool.
    #[serde(default = "default_max_states")]
    pub max_states: usize,
    /// Maximum number of automatic prefix-cache entries kept for multi-turn reuse.
    #[serde(default = "default_max_prefix_cache")]
    pub max_prefix_cache: usize,
    /// Optional explicit ceiling on total cached tokens held across all automatic prefix-cache
    /// entries. When `None`, automatically scales with the host GPU's recommended working-set size
    /// (`128K` on 36–48 GB Macs, `256K` on 64 GB Macs, `512K–1M` on 96–192 GB+ Ultra Macs).
    #[serde(default)]
    pub max_prefix_cache_tokens: Option<usize>,
    /// Maximum total context tokens (`prompt + max_tokens`) accepted per request (`clade:REV-57`
    /// P7).
    #[serde(default = "default_max_context_tokens")]
    pub max_context_tokens: usize,
    /// Policy for 1M-context paged Group-32 Q4 + INT8 indexer + NVMe cold-page KV caching
    /// (`auto` | `on` | `off`, default: `auto` — enables automatically above `32,768` tokens).
    #[serde(default)]
    pub qwen4_paged_kv: PagedKvPolicy,
    /// Context length threshold (in tokens) above which [`PagedKvPolicy::Auto`] activates
    /// `PagedQ4Nvme` (default: `32,768`).
    #[serde(default = "default_qwen4_paged_kv_threshold")]
    pub qwen4_paged_kv_threshold: u32,
    /// Physical hot-pool token capacity per QSA layer when `qwen4_paged_kv` is enabled
    /// (default: `16384` tokens = `256` pages = `102.4 MiB` across 10 QSA layers).
    #[serde(default = "default_qwen4_kv_hot_tokens")]
    pub qwen4_kv_hot_tokens: u32,
    /// Optional directory for temporary NVMe cold KV page spill files (default: OS temp dir).
    #[serde(default)]
    pub qwen4_kv_spill_dir: Option<PathBuf>,
    /// Optional persistent directory for named NVMe KV snapshots
    /// (`~/.cache/tensa/qwen4-kv-snapshots`).
    #[serde(default)]
    pub qwen4_kv_snapshot_dir: Option<PathBuf>,
    /// Optional sustained API rate limit in requests per minute (`None` disables rate limiting).
    #[serde(default)]
    pub rate_limit_rpm: Option<u32>,
    /// Optional burst allowance when `rate_limit_rpm` is enabled (defaults to `max(1, rpm / 6)`).
    #[serde(default)]
    pub rate_limit_burst: Option<u32>,
    /// Explicit CORS allowlist of origins (empty by default: no cross-origin browser access,
    /// fixing `clade:REV-57` H5).
    #[serde(default)]
    pub cors_allowed_origins: Vec<String>,
    /// Optional directory containing the built React chat UI static bundle (`index.html` + assets)
    /// served at `/` on the same port.
    #[serde(default)]
    pub web_dir: Option<PathBuf>,
    /// Optional Bearer / `x-api-key` secret. Required if `listen_addr` is non-loopback unless
    /// `allow_unauthenticated_remote` is explicitly `true`.
    #[serde(default)]
    pub api_key: Option<SecretString>,
    /// Explicit escape hatch to permit binding non-loopback without `api_key`.
    #[serde(default)]
    pub allow_unauthenticated_remote: bool,
    /// Virtual model aliases mapped onto the single resident `Qwen4-35B-A3B` weights.
    #[serde(default = "default_aliases")]
    pub aliases: HashMap<String, VirtualModelAlias>,
}

impl fmt::Debug for ServerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerConfig")
            .field("listen_addr", &self.listen_addr)
            .field("model_dir", &self.model_dir)
            .field("tokenizer_path", &self.tokenizer_path)
            .field("chat_template_path", &self.chat_template_path)
            .field("wired_limit_gib", &self.wired_limit_gib)
            .field("mtp_enabled", &self.mtp_enabled)
            .field("mtp_draft_depth", &self.mtp_draft_depth)
            .field("profile", &self.profile)
            .field("dense_bits", &self.dense_bits)
            .field("vocab_filter", &self.vocab_filter)
            .field("lm_head_bits", &self.lm_head_bits)
            .field("ple_bits", &self.ple_bits)
            .field("ple_resident", &self.ple_resident)
            .field("ple_disk", &self.ple_disk)
            .field("allow_missing_nax", &self.allow_missing_nax)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("max_concurrency", &self.max_concurrency)
            .field("request_timeout_secs", &self.request_timeout_secs)
            .field("max_states", &self.max_states)
            .field("max_prefix_cache", &self.max_prefix_cache)
            .field("max_prefix_cache_tokens", &self.max_prefix_cache_tokens)
            .field("max_context_tokens", &self.max_context_tokens)
            .field("qwen4_paged_kv", &self.qwen4_paged_kv)
            .field("qwen4_paged_kv_threshold", &self.qwen4_paged_kv_threshold)
            .field("qwen4_kv_hot_tokens", &self.qwen4_kv_hot_tokens)
            .field("qwen4_kv_spill_dir", &self.qwen4_kv_spill_dir)
            .field("qwen4_kv_snapshot_dir", &self.qwen4_kv_snapshot_dir)
            .field("rate_limit_rpm", &self.rate_limit_rpm)
            .field("rate_limit_burst", &self.rate_limit_burst)
            .field("cors_allowed_origins", &self.cors_allowed_origins)
            .field("web_dir", &self.web_dir)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field(
                "allow_unauthenticated_remote",
                &self.allow_unauthenticated_remote,
            )
            .field("aliases", &self.aliases)
            .finish()
    }
}

fn default_listen_addr() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 8080))
}

const fn default_wired_limit_gib() -> usize {
    48
}

const fn default_qwen4_paged_kv_threshold() -> u32 {
    DEFAULT_PAGED_KV_THRESHOLD
}

const fn default_qwen4_kv_hot_tokens() -> u32 {
    16_384
}

/// Default MTP draft depth (`K=3` verifies `K+1=4` tokens per step, aligned with Metal 4-row
/// verify tiles and Pareto-optimal for the 2026-12-07 updated Qwen4 MTP weights).
const fn default_mtp_depth() -> usize {
    3
}

const fn default_max_body_bytes() -> usize {
    8 * 1024 * 1024
}

const fn default_max_concurrency() -> usize {
    64
}

const fn default_request_timeout_secs() -> u64 {
    1800
}

const fn default_max_states() -> usize {
    32
}

const fn default_max_prefix_cache() -> usize {
    16
}

const fn default_max_context_tokens() -> usize {
    1_048_576
}

/// Builds the default virtual model alias table from `clade:RFC-62`.
#[must_use]
pub fn default_aliases() -> HashMap<String, VirtualModelAlias> {
    let mut map = HashMap::new();
    map.insert(
        "qwen4-instant".to_owned(),
        VirtualModelAlias {
            description: "Low-latency non-thinking alias (enable_thinking=false)".to_owned(),
            reasoning_effort: ReasoningEffort::Off,
            default_temperature: 0.2,
            default_top_p: 0.9,
            default_max_tokens: 16_384,
            allow_effort_override: false,
        },
    );
    map.insert(
        "qwen4-reasoner".to_owned(),
        VirtualModelAlias {
            description: "High-effort reasoning alias (reasoning_effort=high)".to_owned(),
            reasoning_effort: ReasoningEffort::High,
            default_temperature: 0.6,
            default_top_p: 0.95,
            default_max_tokens: 32_768,
            allow_effort_override: true,
        },
    );
    map.insert(
        "qwen4-35b-a3b".to_owned(),
        VirtualModelAlias {
            description: "Default Qwen4-35B-A3B balanced alias (reasoning_effort=low)".to_owned(),
            reasoning_effort: ReasoningEffort::Low,
            default_temperature: 0.6,
            default_top_p: 0.95,
            default_max_tokens: 32_768,
            allow_effort_override: true,
        },
    );
    map
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen_addr: default_listen_addr(),
            model_dir: PathBuf::new(),
            tokenizer_path: None,
            chat_template_path: None,
            wired_limit_gib: default_wired_limit_gib(),
            mtp_enabled: true,
            mtp_draft_depth: default_mtp_depth(),
            profile: None,
            dense_bits: DenseBits::Native,
            vocab_filter: VocabFilter::All,
            lm_head_bits: LmHeadBits::Native,
            ple_bits: PleBits::Native,
            ple_resident: true,
            ple_disk: false,
            dflash2_dir: None,
            dflash2_format: None,
            allow_missing_nax: false,
            max_body_bytes: default_max_body_bytes(),
            max_concurrency: default_max_concurrency(),
            request_timeout_secs: default_request_timeout_secs(),
            max_states: default_max_states(),
            max_prefix_cache: default_max_prefix_cache(),
            max_prefix_cache_tokens: None,
            max_context_tokens: default_max_context_tokens(),
            qwen4_paged_kv: PagedKvPolicy::Auto,
            qwen4_paged_kv_threshold: default_qwen4_paged_kv_threshold(),
            qwen4_kv_hot_tokens: default_qwen4_kv_hot_tokens(),
            qwen4_kv_spill_dir: None,
            qwen4_kv_snapshot_dir: None,
            rate_limit_rpm: None,
            rate_limit_burst: None,
            cors_allowed_origins: Vec::new(),
            web_dir: None,
            api_key: None,
            allow_unauthenticated_remote: false,
            aliases: default_aliases(),
        }
    }
}

impl ServerConfig {
    /// Loads configuration from an optional YAML file merged with `QWEN4_*` environment variables.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Config`] if the YAML file cannot be parsed.
    pub fn load(config_path: Option<&Path>) -> Result<Self> {
        let mut builder = config::Config::builder();
        if let Some(path) = config_path {
            builder = builder.add_source(config::File::from(path).format(config::FileFormat::Yaml));
        }
        builder = builder.add_source(config::Environment::with_prefix("QWEN4").separator("__"));
        let built = builder.build()?;
        let has_dense =
            built.get::<String>("denseBits").is_ok() || built.get::<String>("dense_bits").is_ok();
        let has_vocab = built.get::<String>("vocabFilter").is_ok()
            || built.get::<String>("vocab_filter").is_ok();
        let has_lm_head = built.get::<String>("lmHeadBits").is_ok()
            || built.get::<String>("lm_head_bits").is_ok();
        let has_ple =
            built.get::<String>("pleBits").is_ok() || built.get::<String>("ple_bits").is_ok();
        let has_ple_res =
            built.get::<bool>("pleResident").is_ok() || built.get::<bool>("ple_resident").is_ok();
        let mut cfg: Self = built.try_deserialize()?;
        if let Some(profile) = cfg.profile {
            let (dense, vocab, lm_head, ple, ple_res) = profile.resolved_settings();
            if !has_dense {
                cfg.dense_bits = dense;
            }
            if !has_vocab {
                cfg.vocab_filter = vocab;
            }
            if !has_lm_head {
                cfg.lm_head_bits = lm_head;
            }
            if !has_ple {
                cfg.ple_bits = ple;
            }
            if !has_ple_res {
                cfg.ple_resident = ple_res;
            }
        }
        if cfg.aliases.is_empty() {
            cfg.aliases = default_aliases();
        }
        Ok(cfg)
    }

    /// Applies all settings from `profile` onto `self` (storing `self.profile = Some(profile)`).
    pub fn apply_profile(&mut self, profile: RuntimeProfile) {
        let (dense, vocab, lm_head, ple, ple_res) = profile.resolved_settings();
        self.profile = Some(profile);
        self.dense_bits = dense;
        self.vocab_filter = vocab;
        self.lm_head_bits = lm_head;
        self.ple_bits = ple;
        self.ple_resident = ple_res;
    }

    /// Resolves the `tokenizer.json` path (explicit override or `<model_dir>/tokenizer.json`).
    #[must_use]
    pub fn resolved_tokenizer_path(&self) -> PathBuf {
        self.tokenizer_path
            .clone()
            .unwrap_or_else(|| self.model_dir.join("tokenizer.json"))
    }

    /// Resolves the `chat_template.jinja` path (explicit override or sibling of `tokenizer.json`).
    #[must_use]
    pub fn resolved_chat_template_path(&self) -> PathBuf {
        if let Some(ref explicit) = self.chat_template_path {
            return explicit.clone();
        }
        let tok = self.resolved_tokenizer_path();
        tok.parent().map_or_else(
            || self.model_dir.join("chat_template.jinja"),
            |p| p.join("chat_template.jinja"),
        )
    }

    /// Looks up a virtual model alias by name, automatically stripping Claude Code context
    /// suffixes (e.g. `qwen4-35b-a3b[1m]`) and routing standard `claude-*` aliases (`haiku` ->
    /// `qwen4-instant`, others -> `qwen4-35b-a3b`) so Claude Code works out of the box.
    #[must_use]
    pub fn resolve_alias(&self, model_name: &str) -> Option<&VirtualModelAlias> {
        if let Some(a) = self.aliases.get(model_name) {
            return Some(a);
        }
        // Strip bracketed context-window suffixes appended by Claude Code SDK (e.g. `[1m]`).
        let base = model_name
            .find('[')
            .filter(|_| model_name.ends_with(']'))
            .map_or(model_name, |i| &model_name[..i]);
        if base != model_name
            && let Some(a) = self.aliases.get(base)
        {
            return Some(a);
        }
        // Map stock Claude Code model IDs (`claude-opus-*`, `claude-sonnet-*`, `claude-haiku-*`)
        // to the closest local Qwen4 virtual alias when callers point `ANTHROPIC_BASE_URL` at
        // `qwen4-rs` without overriding every model tier.
        let lower = base.to_ascii_lowercase();
        if lower.starts_with("claude-") {
            if lower.contains("haiku")
                && let Some(a) = self.aliases.get("qwen4-instant")
            {
                return Some(a);
            }
            if let Some(a) = self.aliases.get("qwen4-35b-a3b") {
                return Some(a);
            }
            return self.aliases.values().next();
        }
        None
    }

    /// Constant-time API key verification (`subtle::ConstantTimeEq`).
    ///
    /// Returns `true` when no `api_key` is configured, or when `provided` matches byte-for-byte
    /// in constant time.
    #[must_use]
    pub fn verify_api_key(&self, provided: Option<&str>) -> bool {
        let Some(ref expected) = self.api_key else {
            return true;
        };
        let Some(candidate) = provided else {
            return false;
        };
        let a = expected.expose_secret().as_bytes();
        let b = candidate.as_bytes();
        a.len() == b.len() && bool::from(a.ct_eq(b))
    }

    /// Validates security and operational invariants before binding the HTTP socket.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] on invalid bounds or unauthenticated non-loopback bind.
    pub fn validate(&self) -> Result<()> {
        if self.model_dir.as_os_str().is_empty() {
            return Err(CoreError::Validation {
                field: "model_dir",
                reason: "model directory path is required".to_owned(),
            });
        }
        if self.mtp_draft_depth == 0 || self.mtp_draft_depth > 8 {
            return Err(CoreError::Validation {
                field: "mtp_draft_depth",
                reason: "must be within 1..=8".to_owned(),
            });
        }
        if self.max_concurrency == 0 || self.max_concurrency > 128 {
            return Err(CoreError::Validation {
                field: "max_concurrency",
                reason: "must be within 1..=128".to_owned(),
            });
        }
        if self.max_body_bytes == 0 || self.max_body_bytes > 64 * 1024 * 1024 {
            return Err(CoreError::Validation {
                field: "max_body_bytes",
                reason: "must be within 1..=67108864 bytes".to_owned(),
            });
        }
        if self.max_context_tokens == 0 || self.max_context_tokens > 1_048_576 {
            return Err(CoreError::Validation {
                field: "max_context_tokens",
                reason: "must be within 1..=1048576".to_owned(),
            });
        }
        if matches!(self.max_prefix_cache_tokens, Some(0)) {
            return Err(CoreError::Validation {
                field: "max_prefix_cache_tokens",
                reason: "must be >= 1 when specified".to_owned(),
            });
        }
        if matches!(self.rate_limit_rpm, Some(0)) {
            return Err(CoreError::Validation {
                field: "rate_limit_rpm",
                reason: "must be >= 1 when specified".to_owned(),
            });
        }
        if matches!(self.rate_limit_burst, Some(0)) {
            return Err(CoreError::Validation {
                field: "rate_limit_burst",
                reason: "must be >= 1 when specified".to_owned(),
            });
        }
        for (name, alias) in &self.aliases {
            if !alias.default_temperature.is_finite()
                || !(0.0..=2.0).contains(&alias.default_temperature)
            {
                return Err(CoreError::Validation {
                    field: "aliases.default_temperature",
                    reason: format!(
                        "alias `{name}` temperature must be finite and within 0.0..=2.0"
                    ),
                });
            }
            if !alias.default_top_p.is_finite()
                || alias.default_top_p <= 0.0
                || alias.default_top_p > 1.0
            {
                return Err(CoreError::Validation {
                    field: "aliases.default_top_p",
                    reason: format!("alias `{name}` top_p must be finite and within (0.0, 1.0]"),
                });
            }
            if alias.default_max_tokens == 0
                || alias.default_max_tokens > crate::core::types::MAX_GENERATION_TOKENS
            {
                return Err(CoreError::Validation {
                    field: "aliases.default_max_tokens",
                    reason: format!(
                        "alias `{name}` max_tokens must be within 1..={}",
                        crate::core::types::MAX_GENERATION_TOKENS
                    ),
                });
            }
        }
        if let Some(ref key) = self.api_key
            && key.expose_secret().trim().is_empty()
        {
            return Err(CoreError::Validation {
                field: "api_key",
                reason: "api_key must be non-empty when set".to_owned(),
            });
        }
        let is_loopback = match self.listen_addr.ip() {
            IpAddr::V4(v4) => v4.is_loopback(),
            IpAddr::V6(v6) => v6.is_loopback(),
        };
        if !is_loopback && self.api_key.is_none() && !self.allow_unauthenticated_remote {
            return Err(CoreError::Validation {
                field: "api_key",
                reason: "binding a non-loopback address requires `api_key` (or explicit \
                         `allow_unauthenticated_remote: true`)"
                    .to_owned(),
            });
        }
        Ok(())
    }
}
