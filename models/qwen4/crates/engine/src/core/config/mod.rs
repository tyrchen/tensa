//! YAML-backed runtime server configuration and virtual model alias routing.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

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

pub(super) const fn default_one() -> f32 {
    1.0
}

pub(super) const fn default_alias_max_tokens() -> usize {
    4096
}

pub(super) const fn default_true() -> bool {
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

mod server;
#[cfg(test)]
mod tests;

pub use server::{ServerConfig, default_aliases};
