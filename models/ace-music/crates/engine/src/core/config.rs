//! Compile-time protocol constants and YAML runtime configuration (`clade:DES-438`).

use std::{
    net::Ipv4Addr,
    path::{Path, PathBuf},
    sync::Arc,
};

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use crate::core::{
    error::{CoreError, CoreResult},
    library::acemusic_home,
    types::{ExecutionMode, LoopDepth, WeightPrecision},
};

/// Audio output sample rate in Hz (48 kHz stereo).
pub const SAMPLE_RATE: u32 = 48_000;
/// Acoustic semantic token frame rate in Hz.
pub const MUSIC_TOKEN_RATE_HZ: usize = 25;
/// Audio samples per semantic frame (`48_000 / 25`).
pub const SAMPLES_PER_FRAME: usize = 1_920;
/// Size of the contiguous acoustic semantic token vocabulary (`<|00000|>..<|32767|>`).
pub const MUSIC_TOKEN_VOCAB: usize = 32_768;
/// Maximum generated song duration in seconds (10 minutes).
pub const MAX_DURATION_SECS: u16 = 600;
/// Maximum generated acoustic semantic tokens (`600 * 25`).
pub const MAX_MUSIC_TOKENS: usize = 15_000;
/// LM maximum sequence context length.
pub const LM_CONTEXT_LIMIT: usize = 24_576;
/// Standard streaming `DiT` window length in frames (`30.72 s`).
pub const WINDOW_FRAMES: usize = 768;
/// Overlap / first-window context length in frames (`10.24 s`).
pub const CONTEXT_FRAMES: usize = 256;
/// Streaming hop step between consecutive windows in frames (`20.48 s`).
pub const HOP_FRAMES: usize = 512;
/// Default redo transition frames blended linearly at the end of overlap (`256 - 16 = 240` locked).
pub const DEFAULT_REDO_FRAMES: usize = 16;
/// Maximum accepted UTF-8 byte length for a caption.
pub const MAX_CAPTION_BYTES: usize = 4_096;
/// Maximum accepted UTF-8 byte length for lyrics.
pub const MAX_LYRICS_BYTES: usize = 32_768;
/// Default loopback HTTP service port.
pub const DEFAULT_PORT: u16 = 23_765;
/// Required community-license attribution text (`ACE Music v1 Flash Community License` §3).
pub const ATTRIBUTION_TEXT: &str = "ACE Music";
/// Required community-license attribution URL (`ACE Music v1 Flash Community License` §3).
pub const ATTRIBUTION_URL: &str = "https://acemusic.ai";

/// Runtime-tunable configuration loaded from YAML (`config` crate) and stored lock-free via
/// [`ArcSwap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct RuntimeConfig {
    /// Directory holding `ACE-Music-V1-Flash` model weights (`config.json`, `lm/`, `dit/`,
    /// `decoder/`).
    #[serde(default = "default_models_dir")]
    pub models_dir: PathBuf,
    /// Directory where generated songs and checkpoints are stored.
    #[serde(default = "default_output_dir")]
    pub output_dir: PathBuf,
    /// Loopback bind port (`127.0.0.1:<port>`).
    #[serde(default = "default_port")]
    pub port: u16,
    /// Default execution scheduling mode.
    #[serde(default)]
    pub mode: ExecutionMode,
    /// Language model projection precision.
    #[serde(default)]
    pub lm_precision: WeightPrecision,
    /// Looped transformer recurrent pass count (`1`, `2`, or `3`).
    #[serde(default)]
    pub loop_depth: LoopDepth,
    /// Whether to load and enable the `DSpark` drafter when present.
    #[serde(default = "default_true")]
    pub enable_drafter: bool,
    /// Maximum concurrent generation jobs (defaults to `1` to avoid GPU bandwidth contention).
    #[serde(default = "default_max_concurrency")]
    pub max_concurrency: usize,
    /// Per-request timeout in seconds for HTTP/serving operations.
    #[serde(default = "default_request_timeout_secs")]
    pub request_timeout_secs: u64,
}

/// Default Hugging Face repository ID for `ACE-Music-V1-Flash`.
pub const DEFAULT_MODEL_REPO: &str = "ACE-Music/ACE-Music-V1-Flash";

/// Resolves the canonical local model cache directory (`~/.acemusic/models/ACE-Music-V1-Flash`).
#[must_use]
pub fn default_models_dir() -> PathBuf {
    acemusic_home().join("models").join("ACE-Music-V1-Flash")
}

fn default_output_dir() -> PathBuf {
    PathBuf::from("outputs")
}

const fn default_port() -> u16 {
    DEFAULT_PORT
}

const fn default_true() -> bool {
    true
}

const fn default_max_concurrency() -> usize {
    1
}

const fn default_request_timeout_secs() -> u64 {
    600
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            output_dir: default_output_dir(),
            port: default_port(),
            mode: ExecutionMode::default(),
            lm_precision: WeightPrecision::default(),
            loop_depth: LoopDepth::default(),
            enable_drafter: true,
            max_concurrency: default_max_concurrency(),
            request_timeout_secs: default_request_timeout_secs(),
        }
    }
}

impl RuntimeConfig {
    /// Loopback bind address (`127.0.0.1`) mandated by the community license boundary.
    #[must_use]
    pub const fn bind_addr(&self) -> (Ipv4Addr, u16) {
        (Ipv4Addr::LOCALHOST, self.port)
    }

    /// Loads configuration from a YAML file on disk and validates runtime bounds.
    ///
    /// # Errors
    /// Returns [`CoreError::Config`] if YAML parsing fails or [`CoreError::Validation`] if bounds
    /// are violated.
    pub fn from_yaml_file(path: &Path) -> CoreResult<Self> {
        let settings = config::Config::builder()
            .add_source(config::File::from(path).format(config::FileFormat::Yaml))
            .build()?;
        let cfg: Self = settings.try_deserialize()?;
        cfg.validate_bounds()?;
        Ok(cfg)
    }

    /// Loads configuration from an in-memory YAML string.
    ///
    /// # Errors
    /// Returns [`CoreError::Config`] or [`CoreError::Validation`].
    pub fn from_yaml_str(yaml: &str) -> CoreResult<Self> {
        let settings = config::Config::builder()
            .add_source(config::File::from_str(yaml, config::FileFormat::Yaml))
            .build()?;
        let cfg: Self = settings.try_deserialize()?;
        cfg.validate_bounds()?;
        Ok(cfg)
    }

    /// Validates numeric limits on runtime configuration fields.
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] on invalid limits.
    pub fn validate_bounds(&self) -> CoreResult<()> {
        if self.port == 0 {
            return Err(CoreError::Validation("port must be non-zero".to_owned()));
        }
        if self.max_concurrency == 0 || self.max_concurrency > 4 {
            return Err(CoreError::Validation(format!(
                "max_concurrency must be within 1..=4, got {}",
                self.max_concurrency
            )));
        }
        if self.request_timeout_secs == 0 || self.request_timeout_secs > 3_600 {
            return Err(CoreError::Validation(format!(
                "request_timeout_secs must be within 1..=3600, got {}",
                self.request_timeout_secs
            )));
        }
        Ok(())
    }
}

/// Lock-free handle to [`RuntimeConfig`] backed by [`ArcSwap`].
#[derive(Debug, Clone)]
pub struct SharedConfig {
    inner: Arc<ArcSwap<RuntimeConfig>>,
}

impl SharedConfig {
    /// Wraps an initial validated [`RuntimeConfig`].
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if `initial` violates bounds checks.
    pub fn new(initial: RuntimeConfig) -> CoreResult<Self> {
        initial.validate_bounds()?;
        Ok(Self {
            inner: Arc::new(ArcSwap::from_pointee(initial)),
        })
    }

    /// Loads a lock-free snapshot of the current configuration.
    #[must_use]
    pub fn load(&self) -> Arc<RuntimeConfig> {
        self.inner.load_full()
    }

    /// Atomically swaps in a new validated configuration.
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if `next` fails bounds checks.
    pub fn replace(&self, next: RuntimeConfig) -> CoreResult<()> {
        next.validate_bounds()?;
        self.inner.store(Arc::new(next));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_yaml_runtime_config() {
        let yaml = r"
modelsDir: /tmp/ace-models
outputDir: /tmp/ace-out
port: 23766
mode: whole-song
lmPrecision: int8
loopDepth: 3
enableDrafter: false
maxConcurrency: 2
requestTimeoutSecs: 300
";
        let cfg = RuntimeConfig::from_yaml_str(yaml);
        assert!(cfg.is_ok());
        if let Ok(cfg) = cfg {
            assert_eq!(cfg.port, 23_766);
            assert_eq!(cfg.mode, ExecutionMode::WholeSong);
            assert_eq!(cfg.lm_precision, WeightPrecision::Int8);
            assert_eq!(cfg.loop_depth, LoopDepth::Three);
            assert!(!cfg.enable_drafter);
            assert_eq!(cfg.max_concurrency, 2);
            assert_eq!(cfg.bind_addr(), (Ipv4Addr::LOCALHOST, 23_766));
        }
    }

    #[test]
    fn test_should_reject_invalid_concurrency_in_yaml() {
        let yaml = "maxConcurrency: 16\n";
        let err = RuntimeConfig::from_yaml_str(yaml);
        assert!(matches!(err, Err(CoreError::Validation(_))));
    }

    #[test]
    fn test_should_swap_shared_config_lock_free() {
        let shared = SharedConfig::new(RuntimeConfig::default());
        assert!(shared.is_ok());
        if let Ok(shared) = shared {
            assert_eq!(shared.load().port, DEFAULT_PORT);
            let updated = RuntimeConfig {
                port: 24_000,
                ..RuntimeConfig::default()
            };
            assert!(shared.replace(updated).is_ok());
            assert_eq!(shared.load().port, 24_000);
        }
    }
}
