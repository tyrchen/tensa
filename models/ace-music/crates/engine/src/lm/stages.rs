//! Three-stage LM prompt formatting, `<think>` YAML planning parser, retry seed schedule, and
//! `<abc>` score bar truncation/fallback (`clade:RES-186` §1.1).

use std::fmt::Write as _;

use crate::{
    core::{Bpm, Caption, DurationSecs, Lyrics, MAX_DURATION_SECS, MUSIC_TOKEN_RATE_HZ},
    lm::error::{LmError, LmResult},
};

/// Minimum automatic duration in seconds when duration is not explicitly pinned by the user
/// (`vendors/ACE-Music-V1-Flash/acemusic/lm/contract.py:17`).
pub const MIN_AUTOMATIC_DURATION_SECS: u16 = 30;

fn is_sentinel_value(val: &str) -> bool {
    val.is_empty()
        || val.eq_ignore_ascii_case("n/a")
        || val.eq_ignore_ascii_case("none")
        || val.eq_ignore_ascii_case("null")
}
/// Maximum tokens allowed during the `plan` (`<think>`) stage.
pub const MAX_PLAN_TOKENS: usize = 1_024;
/// Maximum tokens allowed during the optional `abc` score stage.
pub const MAX_ABC_TOKENS: usize = 8_192;
/// Maximum retry attempts for `<think>` YAML parsing.
pub const MAX_PLAN_RETRIES: u64 = 5;
/// Seed stride between plan parse retries (`seed + attempt * 1_000_003`).
pub const PLAN_RETRY_SEED_STRIDE: u64 = 1_000_003;

/// System instruction matching `vendors/ACE-Music-V1-Flash/acemusic/lm/contract.py:20`.
pub const SYSTEM_PROMPT: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

/// Builds the exact chat wrapper prompt passed to the Looped Qwen3.5 LM
/// (`add_special_tokens=false`).
#[must_use]
pub fn build_chat_prompt(caption: &Caption, lyrics: &Lyrics, use_abc: bool) -> String {
    let norm_lyrics = lyrics.normalized();
    let mut user_prompt = format!(
        "# Caption\n{}\n\n# Lyric\n{}\n",
        caption.as_str(),
        norm_lyrics
    );
    if user_prompt.len() > 4_096 {
        let mut cut = 4_096;
        while cut > 0 && !user_prompt.is_char_boundary(cut) {
            cut -= 1;
        }
        user_prompt.truncate(cut);
    }
    let abc_flag = if use_abc { "true" } else { "false" };
    format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_prompt}\n\n# \
         Reference\nnone\nuse_abc: {abc_flag}<|im_end|>\n<|im_start|>assistant\n"
    )
}

/// Optional user-pinned metadata fields force-prefixed in exact upstream field order
/// (`bpm`, `caption`, `duration`, `keyscale`, `language`, `timesignature`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlanOverrides {
    /// Optional forced BPM.
    pub bpm: Option<Bpm>,
    /// Optional forced duration in seconds.
    pub duration: Option<DurationSecs>,
    /// Optional forced key/scale string (e.g. `"C major"`).
    pub keyscale: Option<String>,
    /// Optional forced time signature (e.g. `"4"`).
    pub timesignature: Option<String>,
}

/// Builds the `<think>\n` prefix with any contiguous user-overridden leading YAML keys.
#[must_use]
pub fn build_plan_prefix(overrides: &PlanOverrides) -> String {
    let mut out = String::from("<think>\n");
    if let Some(bpm) = overrides.bpm {
        let _ = writeln!(out, "bpm: {}", bpm.get());
    }
    out
}

/// Parsed musical plan emitted by the `<think>` stage and forwarded to `DiT` text encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanMetadata {
    /// Tempo in BPM (if planned).
    pub bpm: Option<u16>,
    /// Refined caption.
    pub caption: String,
    /// Target duration in seconds (`30..=600` clamped).
    pub duration_secs: u16,
    /// Key / scale string (e.g. `"A minor"`).
    pub keyscale: Option<String>,
    /// Primary vocal language code (e.g. `"en"`, `"zh"`).
    pub language: Option<String>,
    /// Meter / time signature (e.g. `"4"`).
    pub timesignature: Option<String>,
    /// Raw `<think>...</think>` block preserved verbatim for downstream stage prefixes.
    pub raw_think_block: String,
}

impl PlanMetadata {
    /// Computes the maximum acoustic semantic tokens to generate (`duration_secs * 25`).
    #[must_use]
    pub const fn max_music_tokens(&self) -> usize {
        (self.duration_secs as usize) * MUSIC_TOKEN_RATE_HZ
    }
}

/// Returns the deterministic seed for retry `attempt` (`0..MAX_PLAN_RETRIES`).
#[must_use]
pub const fn plan_retry_seed(base_seed: u64, attempt: u64) -> u64 {
    base_seed.wrapping_add(attempt.wrapping_mul(PLAN_RETRY_SEED_STRIDE))
}

/// Parses the YAML key-value pairs emitted inside `<think>...</think>`.
///
/// # Errors
/// Returns [`LmError::PlanParse`] if duration is missing/invalid or the block is empty.
pub fn parse_plan_yaml(raw_output: &str, fallback_caption: &str) -> LmResult<PlanMetadata> {
    let body = raw_output
        .strip_prefix("<think>")
        .unwrap_or(raw_output)
        .split("</think>")
        .next()
        .unwrap_or("")
        .trim();

    if body.is_empty() {
        return Err(LmError::PlanParse("empty <think> block".to_owned()));
    }

    let mut bpm: Option<u16> = None;
    let mut caption: Option<String> = None;
    let mut duration: Option<u16> = None;
    let mut keyscale: Option<String> = None;
    let mut language: Option<String> = None;
    let mut timesignature: Option<String> = None;

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim().trim_matches('"').trim_matches('\'');
        match key {
            "bpm" => {
                if let Ok(parsed) = val.parse::<u16>() {
                    bpm = Some(parsed);
                }
            }
            "caption" if !is_sentinel_value(val) => caption = Some(val.to_owned()),
            "duration" => {
                let digits = val.split_whitespace().next().unwrap_or(val);
                if let Ok(parsed) = digits.parse::<f32>()
                    && parsed.is_finite()
                    && parsed >= 1.0
                {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let secs = (parsed.round() as u16).clamp(1, MAX_DURATION_SECS);
                    duration = Some(secs);
                }
            }
            "keyscale" if !is_sentinel_value(val) => keyscale = Some(val.to_owned()),
            "language" if !is_sentinel_value(val) => language = Some(val.to_owned()),
            "timesignature" if !is_sentinel_value(val) => timesignature = Some(val.to_owned()),
            _ => {}
        }
    }

    let duration_secs = duration.ok_or_else(|| {
        LmError::PlanParse("missing valid 'duration' field in <think> YAML".to_owned())
    })?;

    let raw_think_block = format!("<think>\n{body}\n</think>");
    Ok(PlanMetadata {
        bpm,
        caption: caption.unwrap_or_else(|| fallback_caption.to_owned()),
        duration_secs,
        keyscale,
        language,
        timesignature,
        raw_think_block,
    })
}

/// Applies explicit user overrides (duration, bpm, keyscale, timesignature) onto a parsed
/// [`PlanMetadata`], rewrites `duration:` inside `raw_think_block` when duration is pinned, and
/// enforces [`MIN_AUTOMATIC_DURATION_SECS`] (`30s`) for unpinned automatic durations.
pub fn apply_plan_overrides(plan: &mut PlanMetadata, overrides: &PlanOverrides) {
    if let Some(bpm) = overrides.bpm {
        plan.bpm = Some(bpm.get());
    }
    if let Some(ref ks) = overrides.keyscale {
        plan.keyscale = Some(ks.clone());
    }
    if let Some(ref ts) = overrides.timesignature {
        plan.timesignature = Some(ts.clone());
    }
    if let Some(dur) = overrides.duration {
        let secs = dur.get();
        plan.duration_secs = secs;
        let rewritten: Vec<String> = plan
            .raw_think_block
            .lines()
            .map(|line| {
                if line.trim_start().starts_with("duration:") {
                    format!("duration: {secs}")
                } else {
                    line.to_owned()
                }
            })
            .collect();
        plan.raw_think_block = rewritten.join("\n");
    } else if plan.duration_secs < MIN_AUTOMATIC_DURATION_SECS {
        plan.duration_secs = MIN_AUTOMATIC_DURATION_SECS;
    }
}

/// Truncates an unclosed `<abc>` score to the last complete bar (`|`) matching upstream
/// `completed_abc_prefix` (`vendors/ACE-Music-V1-Flash/acemusic/lm/stages.py:106-120`).
///
/// Requires a `K:` header line and at least one note/rest character (`[A-Ga-gzZ]`) after the key
/// header; returns `None` otherwise, signalling fallback to `use_abc: false`.
#[must_use]
pub fn completed_abc_prefix(raw_abc: &str) -> Option<String> {
    let trimmed = raw_abc.trim();
    let candidate = if let Some(closed) = trimmed.strip_suffix("</abc>") {
        closed.trim_end()
    } else {
        let last_bar = trimmed.rfind('|')?;
        trimmed.get(..=last_bar)?.trim_end()
    };
    if candidate.is_empty() {
        return None;
    }
    let mut saw_key = false;
    let mut saw_note = false;
    for line in candidate.lines() {
        let l = line.trim();
        if l.starts_with('%') {
            continue;
        }
        if !saw_key {
            if l.starts_with("K:") {
                saw_key = true;
            }
            continue;
        }
        if l.contains('|')
            && l.bytes()
                .any(|b| matches!(b, b'A'..=b'G' | b'a'..=b'g' | b'z' | b'Z'))
        {
            saw_note = true;
            break;
        }
    }
    if !saw_key || !saw_note {
        return None;
    }
    Some(format!("{candidate}\n</abc>"))
}

/// Builds the music-stage prefix given the chat prompt, plan block, and optional completed ABC
/// score (`clade:RES-186` §1.1).
#[must_use]
pub fn build_music_stage_prefix(
    caption: &Caption,
    lyrics: &Lyrics,
    plan: &PlanMetadata,
    completed_abc: Option<&str>,
) -> String {
    if let Some(score) = completed_abc {
        let chat = build_chat_prompt(caption, lyrics, true);
        format!("{chat}{}\n<abc>\n{score}\n\n", plan.raw_think_block)
    } else {
        let chat = build_chat_prompt(caption, lyrics, false);
        format!("{chat}{}\n\n", plan.raw_think_block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_format_upstream_chat_prompt() {
        let cap = Caption::new("Warm acoustic guitar ballad");
        let lyr = Lyrics::new("");
        assert!(cap.is_ok() && lyr.is_ok());
        if let (Ok(cap), Ok(lyr)) = (cap, lyr) {
            let prompt = build_chat_prompt(&cap, &lyr, false);
            assert!(prompt.contains(SYSTEM_PROMPT));
            assert!(prompt.contains("# Lyric\n[Instrumental]\n"));
            assert!(prompt.contains("use_abc: false<|im_end|>"));
            assert!(prompt.ends_with("<|im_start|>assistant\n"));
        }
    }

    #[test]
    fn test_should_parse_think_yaml_and_compute_music_tokens() {
        let raw = "<think>\nbpm: 120\ncaption: Upbeat synth pop\nduration: 180\nkeyscale: C \
                   major\nlanguage: en\ntimesignature: 4\n</think>";
        let parsed = parse_plan_yaml(raw, "fallback");
        assert!(parsed.is_ok());
        if let Ok(plan) = parsed {
            assert_eq!(plan.bpm, Some(120));
            assert_eq!(plan.duration_secs, 180);
            assert_eq!(plan.max_music_tokens(), 4_500);
            assert_eq!(plan.keyscale.as_deref(), Some("C major"));
            assert_eq!(plan.language.as_deref(), Some("en"));
        }
    }

    #[test]
    fn test_should_truncate_unclosed_abc_or_fallback_when_no_bar() {
        let unclosed = "X:1\nM:4/4\nK:C\nC D E F | G A B c | d e";
        let kept = completed_abc_prefix(unclosed);
        assert_eq!(
            kept.as_deref(),
            Some("X:1\nM:4/4\nK:C\nC D E F | G A B c |\n</abc>")
        );

        let no_bar = "X:1\nM:4/4\nK:C\nC D E";
        assert!(completed_abc_prefix(no_bar).is_none());

        let no_key = "X:1\nM:4/4\nC D E F |";
        assert!(completed_abc_prefix(no_key).is_none());
    }

    #[test]
    fn test_should_enforce_plan_overrides_sentinels_and_auto_floor() {
        let raw = "<think>\nbpm: 95\ncaption: N/A\nduration: 12\nkeyscale: none\nlanguage: \
                   null\n</think>";
        let parsed = parse_plan_yaml(raw, "Fallback caption");
        assert!(parsed.is_ok());
        if let Ok(mut plan) = parsed {
            assert_eq!(plan.caption, "Fallback caption");
            assert!(plan.keyscale.is_none());
            assert!(plan.language.is_none());

            // Without duration override, automatic floor clamps 12s -> 30s.
            apply_plan_overrides(&mut plan, &PlanOverrides::default());
            assert_eq!(plan.duration_secs, MIN_AUTOMATIC_DURATION_SECS);

            // Explicit user override pins duration and rewrites raw_think_block.
            let pinned = DurationSecs::new(15);
            assert!(pinned.is_ok());
            if let Ok(dur) = pinned {
                apply_plan_overrides(
                    &mut plan,
                    &PlanOverrides {
                        duration: Some(dur),
                        ..PlanOverrides::default()
                    },
                );
                assert_eq!(plan.duration_secs, 15);
                assert!(plan.raw_think_block.contains("duration: 15"));
            }
        }
    }
}
