//! Bounded inline controls compiled into executable synthesis requests.

use std::{iter::repeat_n, ops::Range, str::FromStr};

use winnow::{Parser, error::ContextError, token::take_until};

use crate::{
    core::config::{
        DurationFactor, EmotionVector, Language, SpeakerSource, SynthesisRequest, SynthesisText,
        Temperature, VoiceId,
    },
    director::{DirectorError, Result, reading::reading_units},
};

const MAX_UTTERANCES: usize = 128;

/// One speech request with an exact amount of silence preceding its first audio chunk.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PlannedUtterance {
    /// The text, voice, language, and sampling parameters used for this utterance.
    pub request: SynthesisRequest,
    /// Silence to insert before this utterance, in milliseconds (`0..=5000`).
    pub pause_before_ms: u32,
    /// Byte range of the script this utterance's text was read from.
    pub source: Range<usize>,
}

/// A compiled script: utterances in reading order plus the byte ranges of every `[[...]]`
/// control, which are executed rather than spoken.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ReadingPlan {
    /// Utterances to synthesize in order.
    pub utterances: Vec<PlannedUtterance>,
    /// Byte ranges of control tags in the script, ascending.
    pub controls: Vec<Range<usize>>,
}

/// Compile `[[pause=600]]`, `[[speed=0.9]]`, `[[emo=melancholic:0.45,calm:0.25]]`,
/// `[[temp=0.75]]`, `[[voice=tyr]]`, `[[lang=zh]]`, and `[[reset]]`.
///
/// Controls apply until changed or reset; `[[speed=X]]` multiplies the request's own speed.
/// Existing `<行|hang2>` pronunciation annotations are
/// preserved. Blank lines create separate utterances; line-ending semicolons retain a strong
/// punctuation cue. Unknown controls, empty scripts, and more than 128 utterances are rejected.
///
/// # Errors
/// Returns [`DirectorError`] for malformed, out-of-range, or unsupported controls.
///
/// # Examples
/// ```
/// use tensa_index_tts::core::config::{SpeakerSource, SynthesisRequest, SynthesisText, VoiceId};
/// use tensa_index_tts::director::plan_utterances;
/// let request = SynthesisRequest::builder()
///     .text(SynthesisText::new(
///         "你好。[[pause=600]][[emo=melancholic:0.4,calm:0.3]][[temp=0.75]][[speed=0.9]]欢迎。",
///     )?)
///     .speaker(SpeakerSource::VoiceId(VoiceId::new("tyr")?))
///     .build();
/// let plan = plan_utterances(&request, 600)?;
/// assert_eq!(plan.utterances.len(), 2);
/// assert_eq!(plan.utterances.get(1).map(|part| part.pause_before_ms), Some(600));
/// assert_eq!(plan.controls.len(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn plan_utterances(base: &SynthesisRequest, paragraph_pause_ms: u32) -> Result<ReadingPlan> {
    if paragraph_pause_ms > 5000 {
        return Err(invalid("paragraph pause must be between 0 and 5000 ms"));
    }
    let script = base.text.as_str();
    let controls = control_ranges(script)?;
    let mut plan = Vec::new();
    let mut state = base.clone();
    let mut pause = 0;
    let mut explicit_pause = false;
    let mut cursor = 0;
    for control in &controls {
        let before = script
            .get(cursor..control.start)
            .ok_or_else(|| invalid("invalid control boundary"))?;
        let previous_len = plan.len();
        push_text(
            before,
            cursor,
            &state,
            paragraph_pause_ms,
            &mut pause,
            &mut plan,
        )?;
        if plan.len() > previous_len {
            explicit_pause = false;
        }
        let command = script
            .get(control.start + 2..control.end - 2)
            .ok_or_else(|| invalid("invalid control boundary"))?;
        apply_control(command, base, &mut state, &mut pause)?;
        if command.starts_with("pause=") {
            explicit_pause = true;
        }
        cursor = control.end;
    }
    let previous_len = plan.len();
    let tail = script
        .get(cursor..)
        .ok_or_else(|| invalid("invalid control boundary"))?;
    push_text(
        tail,
        cursor,
        &state,
        paragraph_pause_ms,
        &mut pause,
        &mut plan,
    )?;
    if plan.len() > previous_len {
        explicit_pause = false;
    }
    if plan.is_empty() {
        return Err(invalid("script must contain spoken text"));
    }
    if explicit_pause && pause != 0 {
        return Err(invalid("a pause must be followed by spoken text"));
    }
    Ok(ReadingPlan {
        utterances: plan,
        controls,
    })
}

/// Byte ranges of every `[[...]]` control tag in `script`, ascending. Commands are not
/// interpreted; each must end with `]]` within 256 bytes.
///
/// # Errors
/// Returns [`DirectorError::Invalid`] for an unterminated or oversized control.
///
/// # Examples
/// ```
/// use tensa_index_tts::director::control_ranges;
/// let script = "你好[[pause=300]]世界";
/// let ranges = control_ranges(script)?;
/// assert_eq!(ranges, vec![6..19]);
/// assert_eq!(&script[ranges[0].clone()], "[[pause=300]]");
/// # Ok::<(), tensa_index_tts::director::DirectorError>(())
/// ```
pub fn control_ranges(script: &str) -> Result<Vec<Range<usize>>> {
    let mut ranges = Vec::new();
    let mut input = script;
    while let Some(position) = input.find("[[") {
        let start = script.len() - input.len() + position;
        input = input
            .get(position.saturating_add(2)..)
            .ok_or_else(|| invalid("invalid control boundary"))?;
        let body = take_until::<_, _, ContextError>(1..=256, "]]")
            .parse_next(&mut input)
            .map_err(|_| invalid("control must end with ]] and fit within 256 bytes"))?;
        if body.len() > 256 {
            return Err(invalid("control must end with ]] and fit within 256 bytes"));
        }
        input = input
            .strip_prefix("]]")
            .ok_or_else(|| invalid("unterminated control"))?;
        ranges.push(start..script.len() - input.len());
    }
    Ok(ranges)
}

fn push_text(
    text: &str,
    offset: usize,
    state: &SynthesisRequest,
    paragraph_pause: u32,
    pause: &mut u32,
    plan: &mut Vec<PlannedUtterance>,
) -> Result<()> {
    for (index, unit) in reading_units(text)?.into_iter().enumerate() {
        if index > 0 {
            *pause = paragraph_pause;
        }
        if plan.len() >= MAX_UTTERANCES {
            return Err(invalid("at most 128 utterances are supported"));
        }
        let mut request = state.clone();
        request.text = SynthesisText::new(unit.text)?;
        plan.push(PlannedUtterance {
            request,
            pause_before_ms: *pause,
            source: offset + unit.source.start..offset + unit.source.end,
        });
    }
    if !text.trim().is_empty() {
        let trailing_newlines = text
            .chars()
            .rev()
            .take_while(|ch| ch.is_whitespace())
            .filter(|ch| *ch == '\n')
            .count();
        *pause = if trailing_newlines >= 2 {
            paragraph_pause
        } else {
            0
        };
    }
    Ok(())
}

fn apply_control(
    command: &str,
    base: &SynthesisRequest,
    state: &mut SynthesisRequest,
    pause: &mut u32,
) -> Result<()> {
    if command == "reset" {
        *state = base.clone();
        return Ok(());
    }
    let (name, value) = command
        .split_once('=')
        .ok_or_else(|| invalid("expected [[name=value]] or [[reset]]"))?;
    match name {
        "pause" => {
            let value = value.strip_suffix("ms").unwrap_or(value);
            let millis = value
                .parse::<u32>()
                .map_err(|_| invalid("pause must be an integer in milliseconds"))?;
            if millis > 5000 {
                return Err(invalid("pause must be between 0 and 5000 ms"));
            }
            *pause = millis;
        }
        "speed" => {
            let speed = value
                .parse::<f32>()
                .map_err(|_| invalid("speed must be a number"))?;
            if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
                return Err(invalid("speed must be between 0.25 and 4.0"));
            }
            // Relative to the request's own speed, so a job-wide pace setting still applies to
            // annotated scripts (`--speed 1.1` with `[[speed=0.9]]` speaks at 0.99).
            let duration = base.cfm.duration_factor.get() / speed;
            state.cfm.duration_factor = DurationFactor::new(duration.clamp(0.25, 4.0))?;
        }
        "voice" => state.speaker = SpeakerSource::VoiceId(VoiceId::new(value)?),
        "lang" => state.language = Language::from_str(value)?,
        "emo" => state.emo_vector = EmotionVector::parse_spec(value)?,
        "temp" | "temperature" => {
            let temp = value
                .parse::<f32>()
                .map_err(|_| invalid("temperature must be a number"))?;
            state.sampling.temperature = Temperature::new(temp)?;
        }
        _ => {
            return Err(invalid(
                "unsupported control; supported controls: pause, speed, emo, temp, voice, lang, \
                 reset",
            ));
        }
    }
    Ok(())
}

/// Insert exact digital silence before PCM audio, shared by playback, streams, and WAV output.
///
/// # Errors
/// Returns [`DirectorError`] for invalid duration, sample rate, or length overflow.
///
/// # Examples
/// ```
/// let mut pcm = vec![123_i16; 10];
/// tensa_index_tts::director::prepend_silence(&mut pcm, 22050, 200)?;
/// assert_eq!(pcm.len(), 4420);
/// # Ok::<(), tensa_index_tts::director::DirectorError>(())
/// ```
pub fn prepend_silence(pcm: &mut Vec<i16>, sample_rate: u32, duration_ms: u32) -> Result<()> {
    if duration_ms > 5000 || !(8000..=48000).contains(&sample_rate) {
        return Err(invalid("invalid silence duration or sample rate"));
    }
    let samples =
        usize::try_from(u64::from(sample_rate).saturating_mul(u64::from(duration_ms)) / 1000)
            .map_err(|_| invalid("silence length overflow"))?;
    pcm.len()
        .checked_add(samples)
        .ok_or_else(|| invalid("audio length overflow"))?;
    pcm.splice(..0, repeat_n(0, samples));
    Ok(())
}

fn invalid(message: &str) -> DirectorError {
    DirectorError::Invalid(message.to_owned())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{control_ranges, plan_utterances};
    use crate::{
        core::config::{
            DurationFactor, Language, SpeakerSource, SynthesisRequest, SynthesisText, VoiceId,
        },
        director::Result,
    };

    fn base(text: &str) -> Result<SynthesisRequest> {
        Ok(SynthesisRequest::builder()
            .text(SynthesisText::new(text)?)
            .speaker(SpeakerSource::VoiceId(VoiceId::new("tyr")?))
            .build())
    }

    #[test]
    fn test_should_execute_controls_without_speaking_them() -> Result<()> {
        let script = "一。[[pause=700ms]][[emo=低落:0.45,平静:0.25]][[temp=0.72]][[speed=0.\
                      9]][[lang=en]][[voice=other]]Two.[[reset]]三。";
        let reading = plan_utterances(&base(script)?, 600)?;
        assert_eq!(reading.controls.len(), 7);
        assert!(reading.controls.iter().all(|range| {
            script
                .get(range.clone())
                .is_some_and(|tag| tag.starts_with("[[") && tag.ends_with("]]"))
        }));
        let sources: Vec<&str> = reading
            .utterances
            .iter()
            .filter_map(|part| script.get(part.source.clone()))
            .collect();
        assert_eq!(sources, ["一。", "Two.", "三。"]);
        let plan = reading.utterances;
        assert_eq!(plan.len(), 3);
        let middle = plan
            .get(1)
            .ok_or_else(|| super::invalid("missing test utterance"))?;
        assert_eq!(middle.pause_before_ms, 700);
        assert_eq!(middle.request.text.as_str(), "Two.");
        assert_eq!(middle.request.language, Language::En);
        let base_duration = base(script)?.cfm.duration_factor.get();
        let duration = middle.request.cfm.duration_factor.get();
        assert!((duration - base_duration / 0.9).abs() < 1e-6, "{duration}");
        assert!((middle.request.sampling.temperature.get() - 0.72).abs() < 1e-6);
        let emo = middle
            .request
            .emo_vector
            .ok_or_else(|| super::invalid("missing emotion vector"))?;
        assert!((emo.melancholic - 0.45).abs() < 1e-6);
        assert!((emo.calm - 0.25).abs() < 1e-6);
        let last = plan
            .get(2)
            .ok_or_else(|| super::invalid("missing third test utterance"))?;
        assert_eq!(last.request.language, Language::Zh);
        assert!(last.request.emo_vector.is_none());
        assert!((last.request.sampling.temperature.get() - 0.8).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn test_should_scale_inline_speed_by_the_request_speed() -> Result<()> {
        let mut request = base("一。[[speed=0.9]]二。")?;
        request.cfm.duration_factor = DurationFactor::new(1.0 / 1.1)?;
        let plan = plan_utterances(&request, 600)?.utterances;
        let second = plan
            .get(1)
            .ok_or_else(|| super::invalid("missing utterance"))?;
        let speed = 1.0 / second.request.cfm.duration_factor.get();
        assert!((speed - 0.99).abs() < 1e-4, "{speed}");
        Ok(())
    }

    #[rstest]
    #[case("你好[[emotion=sad]]世界")]
    #[case("你好[[emo=unknown:0.5]]世界")]
    #[case("你好[[emo=sad:1.5]]世界")]
    #[case("你好[[temp=0.01]]世界")]
    #[case("你好[[temp=2.5]]世界")]
    #[case("你好[[pause=5001]]世界")]
    #[case("你好[[speed=NaN]]世界")]
    #[case("你好[[voice=../x]]世界")]
    #[case("你好[[pause=10")]
    #[case("[[pause=100]]")]
    fn test_should_reject_unsupported_or_invalid_controls(#[case] script: &str) -> Result<()> {
        assert!(plan_utterances(&base(script)?, 600).is_err());
        Ok(())
    }

    #[test]
    fn test_should_preserve_pronunciation_and_paragraph_boundaries() -> Result<()> {
        let plan = plan_utterances(&base("<行|hang2>业。\n\n第二段。")?, 800)?.utterances;
        assert_eq!(
            plan.first().map(|part| part.request.text.as_str()),
            Some("<行|hang2>业。")
        );
        assert_eq!(plan.get(1).map(|part| part.pause_before_ms), Some(800));
        Ok(())
    }

    #[test]
    fn test_should_find_the_same_control_ranges_the_plan_executes() -> Result<()> {
        let script = "一。[[pause=300]]二[[emo=calm:0.5]]。[[reset]]";
        assert_eq!(
            control_ranges(script)?,
            plan_utterances(&base(script)?, 600)?.controls
        );
        assert_eq!(
            control_ranges("plain text")?,
            Vec::<std::ops::Range<usize>>::new()
        );
        assert!(control_ranges("你好[[pause=10").is_err());
        Ok(())
    }
}
