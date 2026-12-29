//! YAML-backed runtime server configuration and virtual model alias routing.

use std::{
    collections::HashMap,
    fmt,
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    str::FromStr,
};

use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;

use crate::core::{
    error::{CoreError, Result},
    types::ReasoningEffort,
};

/// Virtual model alias mapped onto the single resident `Qwen4-35B-A3B` weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct VirtualModelAlias {
    /// Human-readable description returned in `/v1/models` metadata.
    #[serde(default)]
    pub description: String,
    /// Default `reasoning_effort` injected into Qwen4's chat template when caller omits it.
    pub reasoning_effort: ReasoningEffort,
    /// Default sampling temperature when caller omits it.
    #[serde(default)]
    pub default_temperature: f32,
    /// Default `top_p` when caller omits it.
    #[serde(default = "default_one")]
    pub default_top_p: f32,
    /// Default `max_tokens` when caller omits it.
    #[serde(default = "default_alias_max_tokens")]
    pub default_max_tokens: usize,
    /// Whether callers are allowed to override `reasoning_effort` on this alias.
    #[serde(default = "default_true")]
    pub allow_effort_override: bool,
}

const fn default_one() -> f32 {
    1.0
}

const fn default_alias_max_tokens() -> usize {
    4096
}

const fn default_true() -> bool {
    true
}

/// Load-time bit-width policy for 8-bit dense projections (Gated DeltaNet, QSA, Hyper-Connections,
/// and MoE shared experts) (`clade:DES-397` Phase 4).
///
/// In `oQ4e-mtp`, 8-bit dense layers account for 63.3% (1.91 GB) of active bytes per decode step:
/// - `Native`: keep original checkpoint weights untouched (default, 100% lossless).
/// - `Bits6`: re-quantize 8-bit dense layers to 6-bit `g64` at load time (~470 MB/step saved,
///   cosine similarity ~0.9994 vs 0.9996).
/// - `Bits4`: re-quantize 8-bit dense layers to 4-bit `g64` at load time (~950 MB/step saved,
///   maximum decode throughput).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DenseBits {
    /// Keep original checkpoint precision untouched (default).
    #[default]
    Native,
    /// Re-quantize >6-bit dense projections to 6-bit affine `g64` at load time.
    Bits6,
    /// Re-quantize >4-bit dense projections to 4-bit affine `g64` at load time.
    Bits4,
}

impl DenseBits {
    /// Returns the target bit-width (`Some(6)` / `Some(4)`), or `None` for [`Self::Native`].
    #[must_use]
    pub const fn target_bits(self) -> Option<u32> {
        match self {
            Self::Native => None,
            Self::Bits6 => Some(6),
            Self::Bits4 => Some(4),
        }
    }
}

impl fmt::Display for DenseBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native => f.write_str("native"),
            Self::Bits6 => f.write_str("6"),
            Self::Bits4 => f.write_str("4"),
        }
    }
}

impl FromStr for DenseBits {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "8" | "default" => Ok(Self::Native),
            "6" | "bits6" | "q6" => Ok(Self::Bits6),
            "4" | "bits4" | "q4" => Ok(Self::Bits4),
            other => Err(CoreError::Validation {
                field: "dense_bits",
                reason: format!("invalid value `{other}`: expected `native`, `6`, or `4`"),
            }),
        }
    }
}

/// Output-head language vocabulary filter (`clade:DES-399`).
///
/// Compacts `lm_head` and MTP `draft_lm_head` rows at load time while preserving original token
/// IDs for `embed_tokens` and the 12.23 GiB Layer-1 PLE n-gram hash table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VocabFilter {
    /// Keep the full 248,320 vocabulary (default).
    #[default]
    All,
    /// Keep English/ASCII/Code + Chinese CJK + Symbols/Emoji + Byte-fallback + Special tokens
    /// (~183K rows, 26.2% less `lm_head` bandwidth per token).
    ZhEn,
}

impl fmt::Display for VocabFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("all"),
            Self::ZhEn => f.write_str("zh-en"),
        }
    }
}

impl FromStr for VocabFilter {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" | "full" | "none" | "default" => Ok(Self::All),
            "zh-en" | "zhen" | "en-zh" | "enzh" | "cjk-en" => Ok(Self::ZhEn),
            other => Err(CoreError::Validation {
                field: "vocab_filter",
                reason: format!("invalid value `{other}`: expected `all` or `zh-en`"),
            }),
        }
    }
}

/// Load-time bit-width policy for `lm_head` (`clade:DES-399`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LmHeadBits {
    /// Keep checkpoint native `lm_head` precision (6-bit `g64`, default).
    #[default]
    Native,
    /// Re-quantize `lm_head` to 4-bit affine `g64` on GPU at load time (~33% smaller; ~51%
    /// smaller when combined with `--vocab-filter zh-en`).
    Bits4,
}

impl LmHeadBits {
    /// Returns the target bit-width (`Some(4)`), or `None` for [`Self::Native`].
    #[must_use]
    pub const fn target_bits(self) -> Option<u32> {
        match self {
            Self::Native => None,
            Self::Bits4 => Some(4),
        }
    }
}

impl fmt::Display for LmHeadBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native => f.write_str("native"),
            Self::Bits4 => f.write_str("4"),
        }
    }
}

impl FromStr for LmHeadBits {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "6" | "default" => Ok(Self::Native),
            "4" | "bits4" | "q4" => Ok(Self::Bits4),
            other => Err(CoreError::Validation {
                field: "lm_head_bits",
                reason: format!("invalid value `{other}`: expected `native` or `4`"),
            }),
        }
    }
}

/// Load-time bit-width policy for the 12.23 GiB Layer-1 PLE n-gram table (`clade:DES-399`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PleBits {
    /// Keep checkpoint native 4-bit `g32` PLE table (12.23 GiB, default).
    #[default]
    Native,
    /// Stream-requantize the PLE table on GPU to 3-bit `g64` (~7.64 GiB, saves ~4.58 GiB RAM
    /// without peak-RAM spike).
    Bits3,
}

impl PleBits {
    /// Returns the target bit-width (`Some(3)`), or `None` for [`Self::Native`].
    #[must_use]
    pub const fn target_bits(self) -> Option<u32> {
        match self {
            Self::Native => None,
            Self::Bits3 => Some(3),
        }
    }
}

impl fmt::Display for PleBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native => f.write_str("native"),
            Self::Bits3 => f.write_str("3"),
        }
    }
}

impl FromStr for PleBits {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "4" | "default" => Ok(Self::Native),
            "3" | "bits3" | "q3" => Ok(Self::Bits3),
            other => Err(CoreError::Validation {
                field: "ple_bits",
                reason: format!("invalid value `{other}`: expected `native` or `3`"),
            }),
        }
    }
}

/// High-level runtime tuning profile preset bundling `--dense-bits`, `--vocab-filter`,
/// `--lm-head-bits`, `--ple-bits`, and `--ple-resident` (`clade:DES-399`).
///
/// Individual CLI or YAML flags always override specific fields of the chosen profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimeProfile {
    /// Lossless checkpoint defaults (`dense=native, vocab=all, lm_head=native, ple=native,
    /// ple_resident=true`).
    Native,
    /// Recommended daily driver for EN+ZH+Code on 48–64 GB Macs: near-lossless 6-bit dense,
    /// 100% lossless EN+ZH output pruning, and non-resident PLE (`19.6 GiB` wired RAM).
    Balanced,
    /// Maximum speed for EN+ZH+Code on 48–64 GB Macs: 4-bit dense, EN+ZH vocab pruning, 4-bit
    /// `lm_head` (-49% bandwidth), and non-resident PLE (`19.6 GiB` wired RAM).
    Fast,
    /// Minimum physical RAM (~36 GB Macs) & fastest cold boot (~7.1 s): `fast` plus 3-bit PLE
    /// (`-3.58 GiB` physical RAM, `19.6 GiB` wired RAM).
    Compact,
}

impl RuntimeProfile {
    /// All canonical profile variants in presentation order.
    pub const ALL: [Self; 4] = [Self::Native, Self::Balanced, Self::Fast, Self::Compact];

    /// Short human-readable summary shown in CLI help and `qwen4 models`.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Native => "Lossless defaults (8b dense, 248K vocab, 6b lm_head, 4b wired PLE)",
            Self::Balanced => {
                "Recommended EN+ZH daily driver (6b dense, zh-en vocab, 6b lm_head, non-resident \
                 PLE -> ~20 GiB wired)"
            }
            Self::Fast => {
                "Max speed EN+ZH (4b dense, zh-en vocab, 4b lm_head -49%, non-resident PLE -> \
                 ~19.6 GiB wired)"
            }
            Self::Compact => {
                "Lowest RAM / 36 GB Macs (4b dense, zh-en vocab, 4b lm_head, 3b non-resident PLE \
                 -> -3.6 GiB RAM, ~7s load)"
            }
        }
    }

    /// Returns the expanded `(dense_bits, vocab_filter, lm_head_bits, ple_bits, ple_resident)`
    /// tuple for this profile.
    #[must_use]
    pub const fn resolved_settings(self) -> (DenseBits, VocabFilter, LmHeadBits, PleBits, bool) {
        match self {
            Self::Native => (
                DenseBits::Native,
                VocabFilter::All,
                LmHeadBits::Native,
                PleBits::Native,
                true,
            ),
            Self::Balanced => (
                DenseBits::Bits6,
                VocabFilter::ZhEn,
                LmHeadBits::Native,
                PleBits::Native,
                false,
            ),
            Self::Fast => (
                DenseBits::Bits4,
                VocabFilter::ZhEn,
                LmHeadBits::Bits4,
                PleBits::Native,
                false,
            ),
            Self::Compact => (
                DenseBits::Bits4,
                VocabFilter::ZhEn,
                LmHeadBits::Bits4,
                PleBits::Bits3,
                false,
            ),
        }
    }
}

impl fmt::Display for RuntimeProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native => f.write_str("native"),
            Self::Balanced => f.write_str("balanced"),
            Self::Fast => f.write_str("fast"),
            Self::Compact => f.write_str("compact"),
        }
    }
}

impl FromStr for RuntimeProfile {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "lossless" | "default" => Ok(Self::Native),
            "balanced" | "daily" | "quality" => Ok(Self::Balanced),
            "fast" | "speed" | "turbo" => Ok(Self::Fast),
            "compact" | "low-mem" | "lowmem" | "36gb" => Ok(Self::Compact),
            other => Err(CoreError::Validation {
                field: "profile",
                reason: format!(
                    "invalid value `{other}`: expected `native`, `balanced`, `fast`, or `compact`"
                ),
            }),
        }
    }
}

/// Loading policy for Qwen4's embedded 27-layer ViT (`vision_tower`, 851.77 MiB BF16)
/// (`clade:DES-508`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VisionLoadPolicy {
    /// Load `vision_tower` lazily on the first multimodal request (0 MiB GPU memory on text-only
    /// workloads; default).
    #[default]
    Lazy,
    /// Load `vision_tower` eagerly during model startup whenever weights exist in the checkpoint.
    Eager,
    /// Never load `vision_tower`; multimodal image requests return a clear `400` error.
    Off,
}

impl fmt::Display for VisionLoadPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lazy => f.write_str("lazy"),
            Self::Eager => f.write_str("eager"),
            Self::Off => f.write_str("off"),
        }
    }
}

impl FromStr for VisionLoadPolicy {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lazy" | "auto" | "on-demand" | "default" => Ok(Self::Lazy),
            "eager" | "always" | "on" => Ok(Self::Eager),
            "off" | "none" | "disabled" => Ok(Self::Off),
            other => Err(CoreError::Validation {
                field: "vision_policy",
                reason: format!("invalid value `{other}`: expected `lazy`, `eager`, or `off`"),
            }),
        }
    }
}

/// Resolution governance tier for OpenAI-compatible `image_url.detail` (`clade:DES-508`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageDetail {
    /// Balanced default (`max_pixels = 1280 * 32 * 32`, up to 1,280 vision tokens).
    #[default]
    Auto,
    /// Low-latency tier (`max_pixels = 256 * 32 * 32`, up to 256 vision tokens, `< 60 ms` ViT).
    Low,
    /// High-resolution OCR/diagram tier (`max_pixels = 2560 * 32 * 32`, up to 2,560 vision tokens).
    High,
}

impl ImageDetail {
    /// Returns the `(min_pixels, max_pixels)` pixel budget for `Qwen4VLProcessor` smart resize.
    #[must_use]
    pub const fn pixel_budget(self, max_override: Option<usize>) -> (usize, usize) {
        // Default minimum matches `preprocessor_config.json`: `shortest_edge = 65536` (64 tokens).
        const MIN_PIXELS: usize = 65_536;
        let default_max = match self {
            Self::Low => 256 * 32 * 32,
            Self::Auto => 1_280 * 32 * 32,
            Self::High => 2_560 * 32 * 32,
        };
        let max_px = match max_override {
            Some(ov) if ov >= MIN_PIXELS => ov,
            _ => default_max,
        };
        (MIN_PIXELS, max_px)
    }
}

impl fmt::Display for ImageDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Low => f.write_str("low"),
            Self::High => f.write_str("high"),
        }
    }
}

impl FromStr for ImageDetail {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            other => Err(CoreError::Validation {
                field: "detail",
                reason: format!("invalid value `{other}`: expected `auto`, `low`, or `high`"),
            }),
        }
    }
}

/// Default token threshold above which [`PagedKvPolicy::Auto`] activates `PagedQ4Nvme`
/// (`32,768` tokens = `32K`): contexts `<= 32K` stay on lossless contiguous BF16 with full
/// continuous batching; contexts `> 32K` automatically switch to `< 1 GiB` paged Q4 + NVMe.
pub const DEFAULT_PAGED_KV_THRESHOLD: u32 = 32_768;

/// Activation policy for 1M-context paged Group-32 Q4 + INT8 indexer + NVMe cold-page KV caching
/// (`clade:DES-458`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PagedKvPolicy {
    /// Automatically enable `PagedQ4Nvme` when a session's context exceeds
    /// `qwen4_paged_kv_threshold` (default `32,768` tokens), keeping shorter contexts on lossless
    /// contiguous BF16 with full continuous batching (default).
    #[default]
    Auto,
    /// Disable paged KV (always use contiguous BF16).
    Off,
    /// Always enable `PagedQ4Nvme` regardless of context length.
    On,
}

impl fmt::Display for PagedKvPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::On => f.write_str("on"),
        }
    }
}

impl FromStr for PagedKvPolicy {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "false" | "0" | "no" | "disabled" => Ok(Self::Off),
            "on" | "true" | "1" | "yes" | "enabled" | "nvme" => Ok(Self::On),
            other => Err(CoreError::Validation {
                field: "qwen4_paged_kv",
                reason: format!("expected 'auto', 'on', or 'off'; got '{other}'"),
            }),
        }
    }
}

impl<'de> Deserialize<'de> for PagedKvPolicy {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct PolicyVisitor;
        impl serde::de::Visitor<'_> for PolicyVisitor {
            type Value = PagedKvPolicy;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("'auto', 'on', 'off', or a boolean")
            }

            fn visit_bool<E: serde::de::Error>(
                self,
                v: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(if v {
                    PagedKvPolicy::On
                } else {
                    PagedKvPolicy::Off
                })
            }

            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                v.parse().map_err(E::custom)
            }
        }
        deserializer.deserialize_any(PolicyVisitor)
    }
}

/// Apple Neural Engine heterogeneous prefill policy for Qwen4-35B-A3B (`Direct IOSurface`
/// zero-copy ANE Dense + Metal GPU Routed MoE/Core).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AnePrefillPolicy {
    /// Automatically enables zero-copy ANE+Metal prefill on compatible Apple Silicon Macs without
    /// GPU NAX matrix units (M1–M4) when the checkpoint matches the 40-layer Qwen4-35B-A3B layout
    /// and unified memory has sufficient headroom (`FP16` lossless at `>= 36 GiB` GPU working set,
    /// `Int8` at `24..36 GiB`); silently falls back to native GPU (Metal / CUDA) elsewhere.
    #[default]
    Auto,
    /// Explicitly requests 100% lossless FP16 ANE weights (`~3.56 GB`) on Apple Silicon; falls
    /// back to native GPU with a warning if unavailable.
    Fp16,
    /// Explicitly requests per-channel Int8 ANE weights (`~1.78 GB`; shared expert remains
    /// lossless FP16) for faster warm startup and lower ANE memory footprint.
    Int8,
    /// Disables heterogeneous ANE prefill and runs 100% on native GPU (Metal / CUDA).
    Off,
}

impl fmt::Display for AnePrefillPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fp16 => f.write_str("fp16"),
            Self::Int8 => f.write_str("int8"),
            Self::Off => f.write_str("off"),
        }
    }
}

impl FromStr for AnePrefillPolicy {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fp16" | "on" | "true" | "1" | "yes" | "enabled" => Ok(Self::Fp16),
            "int8" | "i8" => Ok(Self::Int8),
            "off" | "false" | "0" | "no" | "disabled" => Ok(Self::Off),
            other => Err(CoreError::Validation {
                field: "ane_prefill",
                reason: format!("expected 'auto', 'fp16', 'int8', or 'off'; got '{other}'"),
            }),
        }
    }
}

impl<'de> Deserialize<'de> for AnePrefillPolicy {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        struct AnePolicyVisitor;
        impl serde::de::Visitor<'_> for AnePolicyVisitor {
            type Value = AnePrefillPolicy;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("'auto', 'fp16', 'int8', 'off', or a boolean")
            }

            fn visit_bool<E: serde::de::Error>(
                self,
                v: bool,
            ) -> std::result::Result<Self::Value, E> {
                Ok(if v {
                    AnePrefillPolicy::Auto
                } else {
                    AnePrefillPolicy::Off
                })
            }

            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                v.parse().map_err(E::custom)
            }
        }
        deserializer.deserialize_any(AnePolicyVisitor)
    }
}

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
    /// Apple Neural Engine heterogeneous prefill policy (`auto` | `fp16` | `int8` | `off`,
    /// default: `auto`; also honors `TENSA_ANE_PREFILL`).
    #[serde(default)]
    pub ane_prefill: AnePrefillPolicy,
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
            .field("ane_prefill", &self.ane_prefill)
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
            ane_prefill: AnePrefillPolicy::Auto,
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

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;

    use secrecy::SecretString;

    use super::ServerConfig;

    #[test]
    fn test_should_redact_api_key_in_debug_and_verify_constant_time() {
        let cfg = ServerConfig {
            api_key: Some(SecretString::from("sk-super-secret-token".to_owned())),
            ..Default::default()
        };

        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("sk-super-secret-token"));
        assert!(rendered.contains("[REDACTED]"));

        assert!(cfg.verify_api_key(Some("sk-super-secret-token")));
        assert!(!cfg.verify_api_key(Some("sk-super-secret-tokeN")));
        assert!(!cfg.verify_api_key(None));
    }

    #[test]
    fn test_should_reject_unauthenticated_non_loopback_bind() {
        let mut cfg = ServerConfig {
            model_dir: "/tmp/model".into(),
            listen_addr: SocketAddr::from(([0, 0, 0, 0], 8080)),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        cfg.api_key = Some(SecretString::from("secret-123".to_owned()));
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn test_should_apply_runtime_profiles_and_allow_field_overrides() {
        use super::{DenseBits, LmHeadBits, PleBits, RuntimeProfile, VocabFilter};

        let mut cfg = ServerConfig::default();
        cfg.apply_profile(RuntimeProfile::Balanced);
        assert_eq!(cfg.dense_bits, DenseBits::Bits6);
        assert_eq!(cfg.vocab_filter, VocabFilter::ZhEn);
        assert_eq!(cfg.lm_head_bits, LmHeadBits::Native);
        assert_eq!(cfg.ple_bits, PleBits::Native);
        assert!(!cfg.ple_resident);

        cfg.apply_profile(RuntimeProfile::Fast);
        assert_eq!(cfg.dense_bits, DenseBits::Bits4);
        assert_eq!(cfg.vocab_filter, VocabFilter::ZhEn);
        assert_eq!(cfg.lm_head_bits, LmHeadBits::Bits4);
        assert_eq!(cfg.ple_bits, PleBits::Native);
        assert!(!cfg.ple_resident);

        cfg.apply_profile(RuntimeProfile::Compact);
        assert_eq!(cfg.dense_bits, DenseBits::Bits4);
        assert_eq!(cfg.vocab_filter, VocabFilter::ZhEn);
        assert_eq!(cfg.lm_head_bits, LmHeadBits::Bits4);
        assert_eq!(cfg.ple_bits, PleBits::Bits3);
        assert!(!cfg.ple_resident);

        // Explicit individual override after profile application
        cfg.vocab_filter = VocabFilter::All;
        assert_eq!(cfg.vocab_filter, VocabFilter::All);
        assert_eq!(cfg.ple_bits, PleBits::Bits3);

        assert_eq!(
            "compact".parse::<RuntimeProfile>().ok(),
            Some(RuntimeProfile::Compact)
        );
        assert_eq!(
            "36gb".parse::<RuntimeProfile>().ok(),
            Some(RuntimeProfile::Compact)
        );
        assert!("unknown-profile".parse::<RuntimeProfile>().is_err());

        // Claude Code `[1m]` suffix & stock `claude-*` alias routing
        assert!(cfg.resolve_alias("qwen4-35b-a3b[1m]").is_some());
        assert!(cfg.resolve_alias("qwen4-instant[1m]").is_some());
        assert_eq!(
            cfg.resolve_alias("claude-haiku-4-5")
                .map(|a| a.reasoning_effort),
            cfg.resolve_alias("qwen4-instant")
                .map(|a| a.reasoning_effort)
        );
        assert_eq!(
            cfg.resolve_alias("claude-opus-5-5[1m]")
                .map(|a| a.reasoning_effort),
            cfg.resolve_alias("qwen4-35b-a3b")
                .map(|a| a.reasoning_effort)
        );
        assert!(cfg.resolve_alias("nonexistent-model").is_none());
    }

    #[test]
    fn test_should_default_and_parse_paged_kv_policy_and_1m_context() {
        use super::{DEFAULT_PAGED_KV_THRESHOLD, PagedKvPolicy};

        let cfg = ServerConfig {
            model_dir: "/tmp/model".into(),
            ..Default::default()
        };
        assert_eq!(cfg.qwen4_paged_kv, PagedKvPolicy::Auto);
        assert_eq!(cfg.qwen4_paged_kv_threshold, DEFAULT_PAGED_KV_THRESHOLD);
        assert_eq!(cfg.qwen4_paged_kv_threshold, 32_768);
        assert_eq!(cfg.max_context_tokens, 1_048_576);
        assert!(cfg.validate().is_ok());

        // Exceeding 1M context is rejected.
        let mut too_big = cfg.clone();
        too_big.max_context_tokens = 1_048_577;
        assert!(too_big.validate().is_err());

        // String parsing via FromStr
        assert_eq!(
            "auto".parse::<PagedKvPolicy>().ok(),
            Some(PagedKvPolicy::Auto)
        );
        assert_eq!(
            "AUTO".parse::<PagedKvPolicy>().ok(),
            Some(PagedKvPolicy::Auto)
        );
        assert_eq!("on".parse::<PagedKvPolicy>().ok(), Some(PagedKvPolicy::On));
        assert_eq!(
            "true".parse::<PagedKvPolicy>().ok(),
            Some(PagedKvPolicy::On)
        );
        assert_eq!("1".parse::<PagedKvPolicy>().ok(), Some(PagedKvPolicy::On));
        assert_eq!(
            "off".parse::<PagedKvPolicy>().ok(),
            Some(PagedKvPolicy::Off)
        );
        assert_eq!(
            "false".parse::<PagedKvPolicy>().ok(),
            Some(PagedKvPolicy::Off)
        );
        assert_eq!("0".parse::<PagedKvPolicy>().ok(), Some(PagedKvPolicy::Off));
        assert!("invalid".parse::<PagedKvPolicy>().is_err());

        // Serde JSON/YAML deserialization supports both strings and legacy booleans.
        assert_eq!(
            serde_json::from_str::<PagedKvPolicy>("\"auto\"").ok(),
            Some(PagedKvPolicy::Auto)
        );
        assert_eq!(
            serde_json::from_str::<PagedKvPolicy>("\"on\"").ok(),
            Some(PagedKvPolicy::On)
        );
        assert_eq!(
            serde_json::from_str::<PagedKvPolicy>("\"off\"").ok(),
            Some(PagedKvPolicy::Off)
        );
        assert_eq!(
            serde_json::from_str::<PagedKvPolicy>("true").ok(),
            Some(PagedKvPolicy::On)
        );
        assert_eq!(
            serde_json::from_str::<PagedKvPolicy>("false").ok(),
            Some(PagedKvPolicy::Off)
        );
        assert!(serde_json::from_str::<PagedKvPolicy>("\"bogus\"").is_err());
    }

    #[test]
    fn test_should_default_and_parse_ane_prefill_policy() {
        use super::AnePrefillPolicy;

        let cfg = ServerConfig::default();
        assert_eq!(cfg.ane_prefill, AnePrefillPolicy::Auto);
        assert_eq!(
            "auto".parse::<AnePrefillPolicy>().ok(),
            Some(AnePrefillPolicy::Auto)
        );
        assert_eq!(
            "fp16".parse::<AnePrefillPolicy>().ok(),
            Some(AnePrefillPolicy::Fp16)
        );
        assert_eq!(
            "on".parse::<AnePrefillPolicy>().ok(),
            Some(AnePrefillPolicy::Fp16)
        );
        assert_eq!(
            "int8".parse::<AnePrefillPolicy>().ok(),
            Some(AnePrefillPolicy::Int8)
        );
        assert_eq!(
            "off".parse::<AnePrefillPolicy>().ok(),
            Some(AnePrefillPolicy::Off)
        );
        assert!("bogus".parse::<AnePrefillPolicy>().is_err());
        assert_eq!(
            serde_json::from_str::<AnePrefillPolicy>("\"int8\"").ok(),
            Some(AnePrefillPolicy::Int8)
        );
        assert_eq!(
            serde_json::from_str::<AnePrefillPolicy>("true").ok(),
            Some(AnePrefillPolicy::Auto)
        );
        assert_eq!(
            serde_json::from_str::<AnePrefillPolicy>("false").ok(),
            Some(AnePrefillPolicy::Off)
        );
    }
}
