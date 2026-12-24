//! Domain types, configuration enums, and result telemetry for `cohere-transcribe-rs`.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by `cohere-transcribe-core`.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Failed to decode or read an audio file/buffer.
    #[error("audio decode error: {0}")]
    AudioDecode(String),
    /// Invalid parameter or configuration value.
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    /// Alignment failed or had infeasible constraints.
    #[error("alignment error: {0}")]
    Alignment(String),
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Supported speech languages of `CohereLabs/cohere-transcribe-2.0` (`cohere_asr_v2`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    /// Automatic language detection (`<|unklang|>`).
    #[default]
    Auto,
    /// Arabic (`ar`).
    Ar,
    /// German (`de`).
    De,
    /// Greek (`el`).
    El,
    /// English (`en`).
    En,
    /// Spanish (`es`).
    Es,
    /// French (`fr`).
    Fr,
    /// Italian (`it`).
    It,
    /// Japanese (`ja`).
    Ja,
    /// Korean (`ko`).
    Ko,
    /// Dutch (`nl`).
    Nl,
    /// Polish (`pl`).
    Pl,
    /// Portuguese (`pt`).
    Pt,
    /// Vietnamese (`vi`).
    Vi,
    /// Chinese Mandarin (`zh`).
    Zh,
}

impl Language {
    /// Prompt token slot value (`unklang` for [`Language::Auto`], ISO-639-1 otherwise).
    #[must_use]
    pub const fn prompt_code(self) -> &'static str {
        match self {
            Self::Auto => "unklang",
            Self::Ar => "ar",
            Self::De => "de",
            Self::El => "el",
            Self::En => "en",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::It => "it",
            Self::Ja => "ja",
            Self::Ko => "ko",
            Self::Nl => "nl",
            Self::Pl => "pl",
            Self::Pt => "pt",
            Self::Vi => "vi",
            Self::Zh => "zh",
        }
    }

    /// Canonical short name (`auto` or ISO-639-1 code).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            other => other.prompt_code(),
        }
    }

    /// Whether this language is written without inter-word spaces (Chinese or Japanese).
    #[must_use]
    pub const fn is_no_space(self) -> bool {
        matches!(self, Self::Zh | Self::Ja)
    }

    /// All explicitly named languages (excluding [`Language::Auto`]).
    pub const ALL_EXPLICIT: [Self; 14] = [
        Self::Ar,
        Self::De,
        Self::El,
        Self::En,
        Self::Es,
        Self::Fr,
        Self::It,
        Self::Ja,
        Self::Ko,
        Self::Nl,
        Self::Pl,
        Self::Pt,
        Self::Vi,
        Self::Zh,
    ];
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Language {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "unklang" => Ok(Self::Auto),
            "ar" => Ok(Self::Ar),
            "de" => Ok(Self::De),
            "el" => Ok(Self::El),
            "en" => Ok(Self::En),
            "es" => Ok(Self::Es),
            "fr" => Ok(Self::Fr),
            "it" => Ok(Self::It),
            "ja" => Ok(Self::Ja),
            "ko" => Ok(Self::Ko),
            "nl" => Ok(Self::Nl),
            "pl" => Ok(Self::Pl),
            "pt" => Ok(Self::Pt),
            "vi" => Ok(Self::Vi),
            "zh" | "zh-cn" | "zh-hans" | "zh-tw" => Ok(Self::Zh),
            other => Err(CoreError::InvalidArg(format!(
                "unsupported language '{other}' (expected auto or one of \
                 ar,de,el,en,es,fr,it,ja,ko,nl,pl,pt,vi,zh)"
            ))),
        }
    }
}

/// Transcription style supported natively by `cohere_asr_v2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranscriptMode {
    /// Preserves disfluencies, fillers, stutters, and false starts (`<|verbatim|>`).
    #[default]
    Verbatim,
    /// Removes fillers and smooths disfluencies into clean prose (`<|clean|>`).
    Clean,
}

impl TranscriptMode {
    /// Prompt token slot name (`verbatim` or `clean`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Clean => "clean",
        }
    }
}

impl fmt::Display for TranscriptMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TranscriptMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "verbatim" => Ok(Self::Verbatim),
            "clean" => Ok(Self::Clean),
            other => Err(CoreError::InvalidArg(format!(
                "unsupported transcript mode '{other}' (expected verbatim or clean)"
            ))),
        }
    }
}

/// Weight quantization precision on Apple Metal 4.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// Full native BF16 weights (recommended default for 456M Nano: ~1.1 GiB VRAM).
    #[default]
    Bf16,
    /// Affine 8-bit group-64 quantization for linear projections.
    Q8,
    /// Affine 4-bit group-64 quantization for linear projections (ideal for 2B full model).
    Q4,
}

impl Precision {
    /// Canonical lowercase string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Precision {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "native" => Ok(Self::Bf16),
            "q8" | "8bit" | "int8" => Ok(Self::Q8),
            "q4" | "4bit" | "int4" => Ok(Self::Q4),
            other => Err(CoreError::InvalidArg(format!(
                "unsupported precision '{other}' (expected bf16, q8, or q4)"
            ))),
        }
    }
}

/// Runtime options for one transcription request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TranscribeOptions {
    /// Spoken language (default [`Language::Auto`]).
    pub language: Language,
    /// Verbatim (with disfluencies) or Clean prose.
    pub mode: TranscriptMode,
    /// Whether to compute 10 ms-refined word timestamps via the built-in CTC + boundary heads.
    pub timestamps: bool,
    /// Maximum tokens to generate per audio chunk (default 512).
    pub max_new_tokens: usize,
    /// Sampling temperature (`0.0` greedy default).
    pub temperature: f32,
    /// Apply deterministic dither (`1e-5` official default, `0.0` disables for deterministic
    /// parity).
    pub dither: f32,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: Language::Auto,
            mode: TranscriptMode::Verbatim,
            timestamps: true,
            max_new_tokens: 512,
            temperature: 0.0,
            dither: 0.0,
        }
    }
}

/// One timed word or CJK token produced by CTC + boundary alignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    /// Word or token surface text.
    pub text: String,
    /// Start time in seconds from the beginning of the audio.
    pub start: f64,
    /// End time in seconds from the beginning of the audio.
    pub end: f64,
    /// Mean CTC alignment posterior probability across the word's tokens (`0.0..=1.0`), when
    /// available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

/// Difference category comparing `verbatim` vs `clean` transcripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffKind {
    /// Word kept in both `verbatim` and `clean`.
    Keep,
    /// Disfluency, filler word, or repeated false start removed in `clean`.
    Removed,
    /// Normalized/inserted word present only in `clean`.
    Inserted,
}

/// One aligned segment in a `verbatim` vs `clean` diff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffSegment {
    /// Edit classification.
    pub kind: DiffKind,
    /// Surface text of this token/word.
    pub text: String,
    /// Start time in seconds (present for `Keep` and `Removed` segments when timestamps were
    /// aligned).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    /// End time in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
}

/// A contiguous removable filler/disfluency time span detected from `verbatim` vs `clean` diffing
/// (designed for CutDesk non-destructive editing, `clade:RFC-72`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FillerSpan {
    /// Concatenated filler / repeated text to cut.
    pub text: String,
    /// Start time in seconds.
    pub start: f64,
    /// End time in seconds.
    pub end: f64,
    /// Word indices in the `verbatim` timestamp list covered by this span.
    pub word_indices: Vec<usize>,
}

/// End-to-end performance telemetry for a transcription or alignment call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscribeMetrics {
    /// Audio duration in seconds.
    pub audio_duration_s: f64,
    /// Number of 35 s energy-split chunks processed.
    pub num_chunks: usize,
    /// Audio decode + resample + Log-Mel extraction time in milliseconds.
    pub frontend_ms: f64,
    /// FastConformer Encoder + Alignment heads time in milliseconds.
    pub encoder_ms: f64,
    /// Transformer Decoder total time in milliseconds.
    pub decoder_ms: f64,
    /// CTC Viterbi + boundary DP alignment time in milliseconds.
    pub align_ms: f64,
    /// Total wall-clock time in milliseconds.
    pub total_ms: f64,
    /// Total output tokens generated across all chunks.
    pub output_tokens: usize,
    /// Decode speed in tokens/sec.
    pub decode_tokens_per_sec: f64,
    /// Real-time factor speedup (`audio_duration_s / (total_ms / 1000.0)`).
    pub realtime_factor: f64,
    /// Precision string (`bf16`, `q8`, `q4`).
    pub precision: String,
}

/// Single-mode transcription output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscribeResult {
    /// Full reconstructed transcript text.
    pub text: String,
    /// Mode used (`verbatim` or `clean`).
    pub mode: TranscriptMode,
    /// Language requested (`auto` or explicit ISO code).
    pub language: Language,
    /// Word-level timestamps (empty when `timestamps == false`).
    pub words: Vec<WordTimestamp>,
    /// Any words that could not be aligned, if applicable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unaligned_words: Vec<String>,
    /// Optional non-fatal alignment warning (e.g., boundary DP fell back to 80 ms CTC times).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alignment_warning: Option<String>,
    /// Performance metrics.
    pub metrics: TranscribeMetrics,
}

/// Single-encode, dual-decode (`verbatim` + `clean`) transcription with automatic filler/repetition
/// detection (`clade:RFC-72`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DualTranscribeResult {
    /// Verbatim transcript (preserving disfluencies, fillers, stutters).
    pub verbatim: String,
    /// Clean transcript (disfluencies removed).
    pub clean: String,
    /// Language requested.
    pub language: Language,
    /// Word-level timestamps aligned to `verbatim`.
    pub words: Vec<WordTimestamp>,
    /// Token-by-token diff between `verbatim` and `clean`.
    pub diff: Vec<DiffSegment>,
    /// Contiguous removable filler / disfluency spans ready for CutDesk editing.
    pub fillers: Vec<FillerSpan>,
    /// Optional non-fatal alignment warning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alignment_warning: Option<String>,
    /// Combined performance metrics (encoder ran once!).
    pub metrics: TranscribeMetrics,
}

/// Forced alignment output for a caller-supplied reference transcript (skips Decoder completely!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignResult {
    /// Reference text that was aligned.
    pub text: String,
    /// Timed words/tokens.
    pub words: Vec<WordTimestamp>,
    /// Words that could not be aligned.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unaligned_words: Vec<String>,
    /// Optional alignment warning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alignment_warning: Option<String>,
    /// Timing telemetry (encoder + alignment only).
    pub metrics: TranscribeMetrics,
}

/// Progress events emitted during streaming transcription.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Processing a chunk has started.
    ChunkStart {
        /// 0-based chunk index.
        chunk_index: usize,
        /// Total number of chunks.
        total_chunks: usize,
        /// Chunk offset in seconds.
        offset_s: f64,
    },
    /// One decoded text piece arrived.
    Token {
        /// Chunk index.
        chunk_index: usize,
        /// Decoded text delta.
        delta: String,
        /// Cumulative tokens generated so far.
        tokens_generated: usize,
        /// Running decode speed (tok/s).
        tokens_per_sec: f64,
    },
    /// Completed transcription result.
    Done {
        /// Final result payload.
        result: Box<TranscribeResult>,
    },
}
