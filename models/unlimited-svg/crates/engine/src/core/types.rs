//! Domain types for image-to-SVG tracing requests, streaming events, and telemetry.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Default Hugging Face model repository for Unlimited-SVG.
pub const DEFAULT_MODEL_REPO: &str = "baidu/Unlimited-SVG";

/// Default model input canvas resolution (2048x2048 global view without tiling).
pub const CANVAS_SIZE: u32 = 2048;

/// Load-time weight precision for the 12-layer MoE language decoder.
///
/// The DeepEncoder vision tower (SAM-ViT-B + CLIP-L-14 + projector, ~401M params) always remains
/// in native `BF16` to preserve spatial coordinate accuracy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Precision {
    /// Native `BF16` weights (~6.7 GB weights, ~8.2 GB total GPU memory).
    #[default]
    Bf16,
    /// Load-time GPU affine 8-bit group-64 quantization for MoE + `lm_head` (~4.2 GB weights).
    Q8,
    /// Load-time GPU affine 4-bit group-64 quantization for MoE + `lm_head` (~2.6 GB weights).
    Q4,
}

impl Precision {
    /// Parses a precision label (`bf16`, `q8`, `q4`).
    #[must_use]
    pub fn parse_label(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "native" | "fp16" => Some(Self::Bf16),
            "q8" | "8" | "8bit" | "int8" => Some(Self::Q8),
            "q4" | "4" | "4bit" | "int4" => Some(Self::Q4),
            _ => None,
        }
    }

    /// Returns canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

/// Options controlling SVG generation and sampling.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TraceOptions {
    /// Maximum number of SVG tokens to generate (default: `16384`).
    pub max_new_tokens: usize,
    /// Sampling temperature (`0.0` = deterministic greedy decoding; recommended `0.0-0.3` for
    /// diagrams/icons/CAD, `0.5-0.8` for natural scenes/illustrations).
    pub temperature: f32,
    /// Nucleus sampling cutoff when `temperature > 0.0` (default: `0.95`).
    pub top_p: f32,
    /// Optional RNG seed for reproducible stochastic sampling.
    pub seed: Option<u64>,
    /// Stop immediately once `</svg>` is emitted instead of waiting for EOS (default: `true`).
    pub stop_on_svg_close: bool,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 16_384,
            temperature: 0.0,
            top_p: 0.95,
            seed: None,
            stop_on_svg_close: true,
        }
    }
}

impl TraceOptions {
    /// Validates option bounds.
    ///
    /// # Errors
    ///
    /// Returns [`crate::core::CoreError::InvalidParameter`] if parameters are out of range.
    pub fn validate(&self) -> crate::core::Result<()> {
        if self.max_new_tokens == 0 || self.max_new_tokens > 30_000 {
            return Err(crate::core::CoreError::InvalidParameter(format!(
                "max_new_tokens must be in 1..=30000, got {}",
                self.max_new_tokens
            )));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 || self.temperature > 2.0 {
            return Err(crate::core::CoreError::InvalidParameter(format!(
                "temperature must be in 0.0..=2.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(crate::core::CoreError::InvalidParameter(format!(
                "top_p must be in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        Ok(())
    }
}

/// Structural summary of a generated SVG document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SvgStats {
    /// UTF-8 byte length of the extracted `<svg>...</svg>` document.
    pub bytes: usize,
    /// Total number of XML elements in the SVG tree.
    pub total_elements: usize,
    /// Element counts grouped by local XML tag name (e.g. `path`, `rect`, `g`, `text`).
    pub tag_counts: BTreeMap<String, usize>,
    /// Parsed `viewBox` attribute if present.
    pub view_box: Option<String>,
    /// Parsed `width` attribute if present.
    pub width: Option<String>,
    /// Parsed `height` attribute if present.
    pub height: Option<String>,
}

/// Timing and throughput telemetry for a single trace run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TraceMetrics {
    /// Image decode and 2048x2048 canvas preparation time in milliseconds.
    pub preprocess_ms: f64,
    /// DeepEncoder (SAM-ViT-B + CLIP-L-14 + Projector) GPU time in milliseconds.
    pub vision_ms: f64,
    /// 12-layer MoE prompt prefill time (1,060 tokens) in milliseconds.
    pub prefill_ms: f64,
    /// Total autoregressive decode time in milliseconds.
    pub decode_ms: f64,
    /// End-to-end wall time in milliseconds.
    pub total_ms: f64,
    /// Number of generated tokens.
    pub output_tokens: usize,
    /// Sustained decode speed in tokens per second.
    pub decode_tokens_per_sec: f64,
    /// Decoder weight precision used for this run.
    pub precision: Precision,
}

impl TraceMetrics {
    /// Creates a populated [`TraceMetrics`] snapshot.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        preprocess_ms: f64,
        vision_ms: f64,
        prefill_ms: f64,
        decode_ms: f64,
        total_ms: f64,
        output_tokens: usize,
        decode_tokens_per_sec: f64,
        precision: Precision,
    ) -> Self {
        Self {
            preprocess_ms,
            vision_ms,
            prefill_ms,
            decode_ms,
            total_ms,
            output_tokens,
            decode_tokens_per_sec,
            precision,
        }
    }
}

/// Complete output returned by a trace invocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TraceResult {
    /// Extracted, XML-validated `<svg ...>...</svg>` string (if closed cleanly).
    pub svg: Option<String>,
    /// Raw decoded model output text.
    pub raw_text: String,
    /// Structural SVG statistics when `svg` is present and valid XML.
    pub stats: Option<SvgStats>,
    /// Original input image dimensions `(width, height)`.
    pub input_dimensions: (u32, u32),
    /// Timing and throughput telemetry.
    pub metrics: TraceMetrics,
}

impl TraceResult {
    /// Creates a [`TraceResult`].
    #[must_use]
    pub const fn new(
        svg: Option<String>,
        raw_text: String,
        stats: Option<SvgStats>,
        input_dimensions: (u32, u32),
        metrics: TraceMetrics,
    ) -> Self {
        Self {
            svg,
            raw_text,
            stats,
            input_dimensions,
            metrics,
        }
    }
}

/// Incremental event emitted during streaming SVG generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamEvent {
    /// Preprocessing and vision encoding completed; decoding is starting.
    VisionComplete {
        /// Image preprocessing duration in milliseconds.
        preprocess_ms: f64,
        /// Vision encoding duration in milliseconds.
        vision_ms: f64,
        /// Prompt prefill duration in milliseconds.
        prefill_ms: f64,
    },
    /// A newly decoded text delta chunk.
    Token {
        /// Incremental UTF-8 text fragment.
        text: String,
        /// Total output tokens generated so far.
        tokens_generated: usize,
        /// Rolling decode throughput in tokens per second.
        tokens_per_sec: f64,
    },
    /// Generation finished with full validated result.
    Done {
        /// Final trace result.
        result: Box<TraceResult>,
    },
}
