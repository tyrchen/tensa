//! Incremental Gemma 4 native channel decoder (`<|channel>thought ... <channel|>` and
//! `<|tool_call>call:name{...}<tool_call|>`) and stop-sequence prefix-withholding matcher
//! (`clade:DES-479`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Native Gemma 4 string quote delimiter inside tool declarations and tool calls.
pub const GEMMA_QUOTE: &str = r#"<|"|>"#;

const THOUGHT_OPEN: &str = "<|channel>thought\n";
const CHANNEL_CLOSE: &str = "<channel|>";
const CALL_OPEN: &str = "<|tool_call>";
const CALL_CLOSE: &str = "<tool_call|>";

/// Semantic incremental delta emitted while streaming Gemma 4 assistant output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamDelta {
    /// Visible assistant text chunk.
    Text(String),
    /// Reasoning/thought channel chunk (`<|channel>thought ... <channel|>`).
    Thinking(String),
    /// Complete parsed tool call (`<|tool_call>call:name{...}<tool_call|>`).
    ToolCall {
        /// Validated function name.
        name: String,
        /// Parsed JSON object arguments.
        arguments: Value,
    },
}

/// Validates a Gemma 4 function/tool name against the strict ASCII allowlist (`1..=128` bytes).
#[must_use]
pub fn is_valid_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Mode {
    #[default]
    Text,
    Thinking,
    ToolCall,
}

/// Stateful incremental parser splitting Gemma 4 raw output into [`StreamDelta`] items across
/// arbitrary UTF-8 chunk boundaries.
#[derive(Debug, Default)]
pub struct ChannelDecoder {
    mode: Mode,
    pending: String,
}

impl ChannelDecoder {
    /// Creates a new decoder starting in visible text mode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mode: Mode::Text,
            pending: String::new(),
        }
    }

    /// Feeds the next decoded UTF-8 piece and returns any complete semantic deltas.
    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.pending.push_str(piece);
        self.drain(false)
    }

    /// Flushes all remaining buffered text at end-of-generation.
    pub fn finish(&mut self) -> Vec<StreamDelta> {
        self.drain(true)
    }

    fn drain(&mut self, end: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        loop {
            match self.mode {
                Mode::ToolCall => {
                    if let Some(close_idx) = self.pending.find(CALL_CLOSE) {
                        let body = self.pending[..close_idx].to_owned();
                        let rest_start = close_idx + CALL_CLOSE.len();
                        self.pending.drain(..rest_start);
                        if let Some((name, arguments)) = parse_tool_call_body(&body) {
                            out.push(StreamDelta::ToolCall { name, arguments });
                        } else {
                            out.push(StreamDelta::Text(format!("{CALL_OPEN}{body}{CALL_CLOSE}")));
                        }
                        self.mode = Mode::Text;
                        continue;
                    }
                    if end && !self.pending.is_empty() {
                        let tail = std::mem::take(&mut self.pending);
                        out.push(StreamDelta::Text(format!("{CALL_OPEN}{tail}")));
                        self.mode = Mode::Text;
                    }
                    break;
                }
                Mode::Thinking => {
                    if let Some(close_idx) = self.pending.find(CHANNEL_CLOSE) {
                        if close_idx > 0 {
                            let thought = self.pending[..close_idx].to_owned();
                            out.push(StreamDelta::Thinking(thought));
                        }
                        self.pending.drain(..close_idx + CHANNEL_CLOSE.len());
                        self.mode = Mode::Text;
                        continue;
                    }
                    let visible = visible_prefix_len(&self.pending, &[CHANNEL_CLOSE], end);
                    if visible > 0 {
                        let chunk: String = self.pending.drain(..visible).collect();
                        out.push(StreamDelta::Thinking(chunk));
                    }
                    break;
                }
                Mode::Text => {
                    let markers = [THOUGHT_OPEN, CALL_OPEN];
                    let found = markers
                        .iter()
                        .filter_map(|&m| self.pending.find(m).map(|idx| (idx, m)))
                        .min_by_key(|&(idx, _)| idx);

                    let visible = match found {
                        Some((idx, _)) => idx,
                        None => visible_prefix_len(&self.pending, &markers, end),
                    };
                    if visible > 0 {
                        let chunk: String = self.pending.drain(..visible).collect();
                        out.push(StreamDelta::Text(chunk));
                    }
                    let Some((_, marker)) = found else {
                        break;
                    };
                    self.pending.drain(..marker.len());
                    self.mode = if marker == THOUGHT_OPEN {
                        Mode::Thinking
                    } else {
                        Mode::ToolCall
                    };
                }
            }
        }
        out
    }
}

/// Computes how many leading bytes of `buf` are guaranteed not to start any marker in `markers`.
fn visible_prefix_len(buf: &str, markers: &[&str], end: bool) -> usize {
    if end || markers.is_empty() || buf.is_empty() {
        return buf.len();
    }
    let max_marker = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    // Only suffixes shorter than `max_marker` can be a partial prefix of a marker.
    for (idx, _) in buf.char_indices() {
        let suffix = &buf[idx..];
        if suffix.len() < max_marker && markers.iter().any(|m| m.starts_with(suffix)) {
            return idx;
        }
    }
    buf.len()
}

fn parse_tool_call_body(body: &str) -> Option<(String, Value)> {
    let trimmed = body.trim();
    let rest = trimmed.strip_prefix("call:")?;
    let (raw_name, raw_args) = rest.split_once('{')?;
    let name = raw_name.trim();
    if !is_valid_tool_name(name) {
        return None;
    }
    let candidate = format!("{{{raw_args}");
    let val: Value = serde_json::from_str(&candidate)
        .ok()
        .or_else(|| parse_gemma_native_json(&candidate))?;
    val.is_object().then_some((name.to_owned(), val))
}

/// Converts Gemma 4's native tool-argument syntax (bare keys, `<|"|>` string quotes, and
/// occasionally unquoted scalar strings inside arrays) into valid JSON before `serde_json` parsing.
fn parse_gemma_native_json(mut input: &str) -> Option<Value> {
    let mut json = String::with_capacity(input.len() + 16);
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix(GEMMA_QUOTE) {
            let (text, tail) = rest.split_once(GEMMA_QUOTE)?;
            json.push_str(&serde_json::to_string(text).ok()?);
            input = tail;
        } else if input.starts_with('"') {
            let mut escaped = false;
            let mut end = None;
            for (idx, ch) in input.char_indices().skip(1) {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    end = Some(idx + 1);
                    break;
                }
            }
            let end = end?;
            json.push_str(&input[..end]);
            input = &input[end..];
        } else {
            let ch = input.chars().next()?;
            if matches!(ch, '{' | '}' | '[' | ']' | ':' | ',') || ch.is_whitespace() {
                json.push(ch);
                input = &input[ch.len_utf8()..];
            } else {
                let mut len = 0;
                for (idx, c) in input.char_indices() {
                    if matches!(c, '{' | '}' | '[' | ']' | ':' | ',' | '"')
                        || input[idx..].starts_with(GEMMA_QUOTE)
                    {
                        break;
                    }
                    len = idx + c.len_utf8();
                }
                let (raw, rest) = input.split_at(len);
                let token = raw.trim_end();
                if rest.trim_start().starts_with(':') || !is_json_primitive(token) {
                    json.push_str(&serde_json::to_string(token).ok()?);
                } else {
                    json.push_str(token);
                }
                input = rest;
            }
        }
    }
    serde_json::from_str(&json).ok()
}

fn is_json_primitive(token: &str) -> bool {
    matches!(token, "true" | "false" | "null")
        || (token
            .bytes()
            .next()
            .is_some_and(|b| b == b'-' || b.is_ascii_digit())
            && serde_json::from_str::<serde_json::Number>(token).is_ok())
}

/// Streaming stop-sequence matcher withholding any trailing prefix that could still complete a
/// stop sequence on subsequent tokens.
#[derive(Debug)]
pub struct StopMatcher {
    stops: Vec<String>,
    pending: String,
    matched: Option<String>,
}

impl StopMatcher {
    /// Creates a new matcher for `stops` (empty strings ignored).
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            pending: String::new(),
            matched: None,
        }
    }

    /// Returns the matched stop sequence once triggered.
    #[must_use]
    pub fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Feeds `piece` and returns `(visible_prefix, hit_stop)`.
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.matched.is_some() {
            return (String::new(), true);
        }
        self.pending.push_str(piece);
        let hit = self
            .stops
            .iter()
            .filter_map(|stop| self.pending.find(stop).map(|idx| (idx, stop.clone())))
            .min_by_key(|(idx, _)| *idx);

        if let Some((idx, stop)) = hit {
            let visible = self.pending[..idx].to_owned();
            self.pending.clear();
            self.matched = Some(stop);
            return (visible, true);
        }

        let refs: Vec<&str> = self.stops.iter().map(String::as_str).collect();
        let visible_len = visible_prefix_len(&self.pending, &refs, false);
        let visible = if visible_len > 0 {
            self.pending.drain(..visible_len).collect()
        } else {
            String::new()
        };
        (visible, false)
    }

    /// Flushes any remaining non-stop text at natural end-of-generation.
    pub fn finish(&mut self) -> String {
        if self.matched.is_some() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use serde_json::json;

    use super::*;

    fn normalize_deltas(deltas: Vec<StreamDelta>) -> Vec<StreamDelta> {
        let mut out: Vec<StreamDelta> = Vec::new();
        for d in deltas {
            match (out.last_mut(), d) {
                (Some(StreamDelta::Text(a)), StreamDelta::Text(b)) => a.push_str(&b),
                (Some(StreamDelta::Thinking(a)), StreamDelta::Thinking(b)) => a.push_str(&b),
                (_, other) => out.push(other),
            }
        }
        out
    }

    #[test]
    fn test_should_decode_thought_text_and_native_tool_calls() {
        let raw = concat!(
            "<|channel>thought\nLet me check.<channel|>",
            "Checking now.",
            r#"<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>,units:<|"|>c<|"|>}<tool_call|>"#,
            " Done."
        );
        let mut dec = ChannelDecoder::new();
        let mut deltas = Vec::new();
        // Feed character-by-character to stress every partial marker boundary.
        for ch in raw.chars() {
            let mut buf = [0_u8; 4];
            deltas.extend(dec.push(ch.encode_utf8(&mut buf)));
        }
        deltas.extend(dec.finish());

        let norm = normalize_deltas(deltas);
        assert_eq!(
            norm,
            vec![
                StreamDelta::Thinking("Let me check.".to_owned()),
                StreamDelta::Text("Checking now.".to_owned()),
                StreamDelta::ToolCall {
                    name: "get_weather".to_owned(),
                    arguments: json!({"city": "Tokyo", "units": "c"}),
                },
                StreamDelta::Text(" Done.".to_owned()),
            ]
        );
    }

    #[test]
    fn test_should_withhold_partial_stop_prefixes_and_flush_non_matches() {
        let mut m = StopMatcher::new(vec!["你好".to_owned(), "END".to_owned()]);
        let mut out = String::new();
        for piece in ["hello ", "你", "好 world"] {
            let (vis, hit) = m.push(piece);
            out.push_str(&vis);
            if hit {
                break;
            }
        }
        out.push_str(&m.finish());
        assert_eq!(out, "hello ");
        assert_eq!(m.matched_stop(), Some("你好"));

        let mut m2 = StopMatcher::new(vec!["END".to_owned()]);
        let mut out2 = String::new();
        for piece in ["aE", "xEN"] {
            let (vis, hit) = m2.push(piece);
            out2.push_str(&vis);
            assert!(!hit);
        }
        out2.push_str(&m2.finish());
        assert_eq!(out2, "aExEN");
        assert_eq!(m2.matched_stop(), None);
    }

    proptest! {
        #[test]
        fn prop_channel_decoder_chunk_invariance(split in 1_usize..16) {
            let raw = "<|channel>thought\nStep 1.<channel|>Answer<|tool_call>call:ping{n:42}<tool_call|>!";
            let mut whole = ChannelDecoder::new();
            let mut expected = whole.push(raw);
            expected.extend(whole.finish());

            let mut chunked = ChannelDecoder::new();
            let mut actual = Vec::new();
            let chars: Vec<char> = raw.chars().collect();
            for group in chars.chunks(split) {
                let piece: String = group.iter().collect();
                actual.extend(chunked.push(&piece));
            }
            actual.extend(chunked.finish());

            prop_assert_eq!(normalize_deltas(actual), normalize_deltas(expected));
        }
    }
}
