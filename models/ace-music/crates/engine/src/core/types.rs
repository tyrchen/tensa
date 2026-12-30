//! Strongly-typed domain primitives and validated generation requests (`clade:DES-438`).

use std::{fmt, num::NonZeroU16};

use serde::{Deserialize, Serialize};
use typed_builder::TypedBuilder;
use validator::Validate;

use crate::core::{
    config::{MAX_CAPTION_BYTES, MAX_DURATION_SECS, MAX_LYRICS_BYTES, MUSIC_TOKEN_VOCAB},
    error::{CoreError, CoreResult},
};

/// Maximum allowed beats per minute in generation requests.
pub const MAX_BPM: u16 = 300;
/// Minimum allowed beats per minute in generation requests.
pub const MIN_BPM: u16 = 20;

/// Validated song duration in whole seconds (`1..=600`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u16", into = "u16")]
pub struct DurationSecs(NonZeroU16);

impl DurationSecs {
    /// Creates a validated duration in seconds (`1..=600`).
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if `secs == 0` or `secs > 600`.
    pub fn new(secs: u16) -> CoreResult<Self> {
        if secs == 0 || secs > MAX_DURATION_SECS {
            return Err(CoreError::Validation(format!(
                "duration must be within 1..={MAX_DURATION_SECS} seconds, got {secs}"
            )));
        }
        let nz = NonZeroU16::new(secs)
            .ok_or_else(|| CoreError::Validation("duration cannot be zero".to_owned()))?;
        Ok(Self(nz))
    }

    /// Returns the raw duration in seconds.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    /// Maximum number of 25 Hz music tokens corresponding to this duration.
    #[must_use]
    pub const fn max_music_tokens(self) -> usize {
        (self.0.get() as usize) * crate::core::config::MUSIC_TOKEN_RATE_HZ
    }
}

impl TryFrom<u16> for DurationSecs {
    type Error = CoreError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<DurationSecs> for u16 {
    fn from(value: DurationSecs) -> Self {
        value.get()
    }
}

/// Validated tempo in beats per minute (`20..=300`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u16", into = "u16")]
pub struct Bpm(NonZeroU16);

impl Bpm {
    /// Creates a validated BPM within `20..=300`.
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if `bpm` is outside `20..=300`.
    pub fn new(bpm: u16) -> CoreResult<Self> {
        if !(MIN_BPM..=MAX_BPM).contains(&bpm) {
            return Err(CoreError::Validation(format!(
                "bpm must be within {MIN_BPM}..={MAX_BPM}, got {bpm}"
            )));
        }
        let nz = NonZeroU16::new(bpm)
            .ok_or_else(|| CoreError::Validation("bpm cannot be zero".to_owned()))?;
        Ok(Self(nz))
    }

    /// Returns the raw BPM value.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }
}

impl TryFrom<u16> for Bpm {
    type Error = CoreError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Bpm> for u16 {
    fn from(value: Bpm) -> Self {
        value.get()
    }
}

/// Number of passes through the 8-layer recurrent core of Looped Qwen3.5-2B (`clade:RES-186`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub enum LoopDepth {
    /// Single pass: 24 logical layers (`[0..8, 8..16, 16..24]`).
    One = 1,
    /// Two passes (default): 32 logical layers (`[0..8, 8..16, 8..16, 16..24]`).
    #[default]
    Two = 2,
    /// Three passes: 40 logical layers (`[0..8, 8..16, 8..16, 8..16, 16..24]`).
    Three = 3,
}

impl LoopDepth {
    /// Total logical layers evaluated per token (`16 + 8 * depth`).
    #[must_use]
    pub const fn logical_layers(self) -> usize {
        16 + 8 * (self as usize)
    }

    /// Returns the ordered mapping from logical visit index to physical layer index (`0..24`).
    #[must_use]
    pub fn physical_layer_map(self) -> Vec<usize> {
        let mut map = Vec::with_capacity(self.logical_layers());
        map.extend(0..8);
        for _ in 0..(self as usize) {
            map.extend(8..16);
        }
        map.extend(16..24);
        map
    }

    /// Default 5 logical layer tap indices for the `DSpark` drafter (matching upstream
    /// `ACE-Music-V1-Flash/drafter/config.json` `target_layer_ids_by_depth`).
    #[must_use]
    pub const fn default_drafter_taps(self) -> [usize; 5] {
        match self {
            Self::One => [1, 6, 15, 18, 21],
            Self::Two => [1, 6, 23, 26, 29],
            Self::Three => [1, 6, 31, 34, 37],
        }
    }
}

impl TryFrom<u8> for LoopDepth {
    type Error = CoreError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::One),
            2 => Ok(Self::Two),
            3 => Ok(Self::Three),
            other => Err(CoreError::Validation(format!(
                "loop_depth must be 1, 2, or 3; got {other}"
            ))),
        }
    }
}

impl From<LoopDepth> for u8 {
    fn from(value: LoopDepth) -> Self {
        value as Self
    }
}

/// Raw 25 Hz acoustic semantic token index in `0..32_768`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u16", into = "u16")]
pub struct MusicToken(u16);

impl MusicToken {
    /// Constructs a validated music token code in `0..32_768`.
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if `code >= 32_768`.
    pub fn new(code: u16) -> CoreResult<Self> {
        if usize::from(code) >= MUSIC_TOKEN_VOCAB {
            return Err(CoreError::Validation(format!(
                "music token out of range: {code} >= {MUSIC_TOKEN_VOCAB}"
            )));
        }
        Ok(Self(code))
    }

    /// Returns the raw `0..32_768` token code.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Converts this semantic code to a vocabulary token ID given `first_music_vocab_id`.
    #[must_use]
    pub const fn to_vocab_id(self, first_music_vocab_id: u32) -> u32 {
        first_music_vocab_id + self.0 as u32
    }
}

impl TryFrom<u16> for MusicToken {
    type Error = CoreError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<u32> for MusicToken {
    type Error = CoreError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        let narrowed = u16::try_from(value)
            .map_err(|_| CoreError::Validation(format!("music token out of u16 range: {value}")))?;
        Self::new(narrowed)
    }
}

impl From<MusicToken> for u16 {
    fn from(value: MusicToken) -> Self {
        value.0
    }
}

/// Validated music description caption (non-empty, byte-length capped at 4,096 bytes, no NUL).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Caption(String);

impl Caption {
    /// Creates a validated caption.
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if empty, contains NUL, or exceeds 4,096 UTF-8 bytes.
    pub fn new(raw: impl Into<String>) -> CoreResult<Self> {
        let s = raw.into();
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(CoreError::Validation(
                "caption must not be empty".to_owned(),
            ));
        }
        if s.as_bytes().contains(&0) {
            return Err(CoreError::Validation(
                "caption must not contain NUL bytes".to_owned(),
            ));
        }
        if s.len() > MAX_CAPTION_BYTES {
            return Err(CoreError::Validation(format!(
                "caption exceeds {MAX_CAPTION_BYTES} bytes (got {})",
                s.len()
            )));
        }
        Ok(Self(trimmed.to_owned()))
    }

    /// Borrows the caption string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for Caption {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Caption> for String {
    fn from(value: Caption) -> Self {
        value.0
    }
}

/// Validated song lyrics (byte-length capped at 32,768 bytes, no NUL).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Lyrics(String);

impl Lyrics {
    /// Creates validated lyrics; empty lyrics represent an instrumental piece.
    ///
    /// # Errors
    /// Returns [`CoreError::Validation`] if lyrics contain NUL or exceed 32,768 bytes.
    pub fn new(raw: impl Into<String>) -> CoreResult<Self> {
        let s = raw.into();
        if s.as_bytes().contains(&0) {
            return Err(CoreError::Validation(
                "lyrics must not contain NUL bytes".to_owned(),
            ));
        }
        if s.len() > MAX_LYRICS_BYTES {
            return Err(CoreError::Validation(format!(
                "lyrics exceed {MAX_LYRICS_BYTES} bytes (got {})",
                s.len()
            )));
        }
        Ok(Self(s))
    }

    /// Normalizes empty or section-header-only lyrics into `"[Instrumental]"` matching upstream
    /// `vendors/ACE-Music-V1-Flash/acemusic/lm/contract.py:41-65`.
    #[must_use]
    pub fn normalized(&self) -> String {
        let normalized_nl = self.0.replace("\r\n", "\n").replace('\r', "\n");
        let trimmed = normalized_nl.trim();
        if trimmed.is_empty() {
            return "[Instrumental]".to_owned();
        }
        let has_sung_line = trimmed.lines().any(|line| {
            let l = line.trim();
            !l.is_empty() && !is_tag_only_line(l)
        });
        if has_sung_line {
            trimmed.to_owned()
        } else {
            "[Instrumental]".to_owned()
        }
    }

    /// Whether the normalized lyrics are instrumental.
    #[must_use]
    pub fn is_instrumental(&self) -> bool {
        self.normalized() == "[Instrumental]"
    }

    /// Borrows the raw lyrics string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for Lyrics {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Lyrics> for String {
    fn from(value: Lyrics) -> Self {
        value.0
    }
}

/// Deterministic RNG seed shared across LM stage sampling and `DiT` Threefry2x32 noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Seed(pub u64);

/// Execution scheduling mode trading off first-audio latency, throughput, and peak memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExecutionMode {
    /// Streams windows while LM writes (`256` first window, then `+512` hops).
    #[default]
    Streamed,
    /// Runs LM to completion with full GPU bandwidth, then renders `DiT` + Decoder once.
    WholeSong,
    /// Unloads LM weights before loading `DiT` + Decoder for 16 GB unified-memory hosts.
    Staged,
}

/// Weight precision for the Looped Qwen3.5 language model linear projections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WeightPrecision {
    /// Group-32 4-bit quantized projections (lowest memory, highest decode bandwidth).
    #[default]
    Int4,
    /// Group-32 8-bit symmetric quantized projections.
    Int8,
    /// Unquantized BF16 projections.
    Bf16,
}

/// Active generation stage of the Looped Qwen3.5 language model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    /// Stage 1: `<think>` YAML metadata planning (tempo, key, duration, meter, language).
    Plan,
    /// Stage 2 (optional): `<abc>` musical score generation.
    Abc,
    /// Stage 3: 25 Hz acoustic semantic token sequence (`<|00000|>..<|32767|>`).
    Music,
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan => f.write_str("plan"),
            Self::Abc => f.write_str("abc"),
            Self::Music => f.write_str("music"),
        }
    }
}

/// Returns `true` if `line` consists exclusively of one or more bracketed tags `[...]` separated
/// only by whitespace (e.g. `"[00:12] [Chorus]"`), with no sung text outside brackets.
fn is_tag_only_line(line: &str) -> bool {
    let mut rest = line.trim();
    if rest.is_empty() {
        return true;
    }
    while !rest.is_empty() {
        let Some(after_open) = rest.strip_prefix('[') else {
            return false;
        };
        let Some(close_idx) = after_open.find(']') else {
            return false;
        };
        if close_idx == 0 {
            return false;
        }
        rest = after_open.get(close_idx + 1..).unwrap_or("").trim_start();
    }
    true
}

fn validate_finite_f32(val: f32) -> Result<(), validator::ValidationError> {
    if val.is_finite() {
        Ok(())
    } else {
        Err(validator::ValidationError::new("non_finite"))
    }
}

/// Per-stage token sampling hyperparameters validated against upstream bounds (`clade:RES-186`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Validate, TypedBuilder)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct SamplingParams {
    /// Softmax temperature in `[0.05, 2.0]`.
    #[validate(range(min = 0.05, max = 2.0), custom(function = "validate_finite_f32"))]
    pub temperature: f32,
    /// Exact top-k truncation count in `1..=1000`.
    #[validate(range(min = 1, max = 1000))]
    pub top_k: usize,
    /// Nucleus top-p threshold in `[0.01, 1.0]`.
    #[validate(range(min = 0.01, max = 1.0), custom(function = "validate_finite_f32"))]
    pub top_p: f32,
    /// Frequency-powered repetition penalty base in `[1.0, 2.0]`.
    #[validate(range(min = 1.0, max = 2.0), custom(function = "validate_finite_f32"))]
    pub penalty: f32,
    /// Trailing current-stage token window size in `0..=100` (`0` disables penalty).
    #[validate(range(min = 0, max = 100))]
    pub window: usize,
}

impl SamplingParams {
    /// Upstream default sampling parameters for the `plan` stage.
    #[must_use]
    pub const fn plan_default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.0,
            window: 0,
        }
    }

    /// Upstream default sampling parameters for the `abc` score stage.
    #[must_use]
    pub const fn abc_default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 30,
            top_p: 0.9,
            penalty: 1.005,
            window: 100,
        }
    }

    /// Upstream default sampling parameters for the `music` token stage.
    #[must_use]
    pub const fn music_default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 100,
            top_p: 0.95,
            penalty: 1.2,
            window: 50,
        }
    }

    /// Returns the upstream default sampling parameters for `stage`.
    #[must_use]
    pub const fn default_for(stage: Stage) -> Self {
        match stage {
            Stage::Plan => Self::plan_default(),
            Stage::Abc => Self::abc_default(),
            Stage::Music => Self::music_default(),
        }
    }
}

/// Validated song generation request accepted at CLI and HTTP API boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Validate, TypedBuilder)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct GenerationRequest {
    /// Natural-language musical description (genre, instruments, mood, vocal timbre).
    pub caption: Caption,
    /// Optional lyrics (empty or section-only produces instrumental music).
    #[builder(default)]
    #[serde(default)]
    pub lyrics: Lyrics,
    /// Optional explicit target duration (`1..=600` seconds).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<DurationSecs>,
    /// Optional explicit tempo (`20..=300` BPM).
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bpm: Option<Bpm>,
    /// Whether to generate an intermediate ABC score before music tokens.
    #[builder(default = false)]
    #[serde(default)]
    pub use_abc: bool,
    /// Optional deterministic RNG seed.
    #[builder(default)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<Seed>,
    /// Execution scheduling mode.
    #[builder(default)]
    #[serde(default)]
    pub mode: ExecutionMode,
    /// Sampling parameters for the `plan` stage.
    #[builder(default = SamplingParams::plan_default())]
    #[serde(default = "SamplingParams::plan_default")]
    #[validate(nested)]
    pub plan_sampling: SamplingParams,
    /// Sampling parameters for the `abc` stage.
    #[builder(default = SamplingParams::abc_default())]
    #[serde(default = "SamplingParams::abc_default")]
    #[validate(nested)]
    pub abc_sampling: SamplingParams,
    /// Sampling parameters for the `music` stage.
    #[builder(default = SamplingParams::music_default())]
    #[serde(default = "SamplingParams::music_default")]
    #[validate(nested)]
    pub music_sampling: SamplingParams,
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case(1, 25)]
    #[case(30, 750)]
    #[case(180, 4500)]
    #[case(600, 15000)]
    fn test_should_accept_valid_durations(#[case] secs: u16, #[case] expected_tokens: usize) {
        let d = DurationSecs::new(secs);
        assert!(d.is_ok());
        if let Ok(d) = d {
            assert_eq!(d.get(), secs);
            assert_eq!(d.max_music_tokens(), expected_tokens);
        }
    }

    #[rstest]
    #[case(0)]
    #[case(601)]
    #[case(u16::MAX)]
    fn test_should_reject_out_of_range_durations(#[case] secs: u16) {
        let err = DurationSecs::new(secs);
        assert!(matches!(err, Err(CoreError::Validation(_))));
    }

    #[test]
    fn test_should_expand_loop_depth_physical_layer_map() {
        assert_eq!(LoopDepth::One.logical_layers(), 24);
        assert_eq!(LoopDepth::Two.logical_layers(), 32);
        assert_eq!(LoopDepth::Three.logical_layers(), 40);

        let map = LoopDepth::Two.physical_layer_map();
        assert_eq!(map.len(), 32);
        assert_eq!(map.get(0..8), Some([0, 1, 2, 3, 4, 5, 6, 7].as_slice()));
        assert_eq!(
            map.get(8..16),
            Some([8, 9, 10, 11, 12, 13, 14, 15].as_slice())
        );
        assert_eq!(
            map.get(16..24),
            Some([8, 9, 10, 11, 12, 13, 14, 15].as_slice())
        );
        assert_eq!(
            map.get(24..32),
            Some([16, 17, 18, 19, 20, 21, 22, 23].as_slice())
        );
    }

    #[test]
    fn test_should_normalize_section_only_lyrics_to_instrumental() {
        let l1 = Lyrics::new("").ok();
        assert_eq!(
            l1.as_ref().map(Lyrics::normalized).as_deref(),
            Some("[Instrumental]")
        );

        let l2 = Lyrics::new("[Intro]\n\n[Chorus]\n").ok();
        assert!(l2.as_ref().is_some_and(Lyrics::is_instrumental));

        let l3 = Lyrics::new("[Verse]\nHello moonlight").ok();
        assert!(l3.as_ref().is_some_and(|l| !l.is_instrumental()));

        let l4 = Lyrics::new("[Verse] Hello world [echo]").ok();
        assert!(l4.as_ref().is_some_and(|l| !l.is_instrumental()));
    }

    #[test]
    fn test_should_reject_caption_with_nul_or_oversize() {
        assert!(matches!(
            Caption::new("hello\0world"),
            Err(CoreError::Validation(_))
        ));
        assert!(matches!(
            Caption::new("a".repeat(MAX_CAPTION_BYTES + 1)),
            Err(CoreError::Validation(_))
        ));
    }

    #[test]
    fn test_should_validate_default_sampling_params() {
        for stage in [Stage::Plan, Stage::Abc, Stage::Music] {
            let p = SamplingParams::default_for(stage);
            assert!(p.validate().is_ok());
        }
        let bad = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::music_default()
        };
        assert!(bad.validate().is_err());

        let nan_temp = SamplingParams {
            temperature: f32::NAN,
            ..SamplingParams::music_default()
        };
        assert!(nan_temp.validate().is_err());
    }

    proptest! {
        #[test]
        fn test_should_roundtrip_valid_music_tokens(code in 0u16..32_768u16) {
            let tok = MusicToken::new(code);
            prop_assert!(tok.is_ok());
            if let Ok(tok) = tok {
                prop_assert_eq!(tok.get(), code);
                prop_assert_eq!(tok.to_vocab_id(248_077), 248_077 + u32::from(code));
            }
        }
    }
}
