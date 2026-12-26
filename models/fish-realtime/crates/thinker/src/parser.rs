//! Streaming `<think>...</think>` and `<tool_call>...</tool_call>` parser for Fish Thinker
//! (`clade:RFC-134`, mirroring `fish_duplex/rawtext.py` + `chat_template.jinja`).
//!
//! Handles:
//! - Both pre-opened thinking (`...thinking...</think>\n\nspeakable`, emitted when
//!   `add_generation_prompt=true` ends with `<think>\n`) and explicit `<think>...</think>` blocks.
//! - Both Qwen3.5 XML tool calls
//!   (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`, plus bare
//!   `<function=NAME>...</function>` when special tokens are skipped) and JSON tool calls.

use serde::{Deserialize, Serialize};

/// Parsed structured tool call emitted by Fish Thinker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Tool/function name.
    pub name: String,
    /// JSON arguments object.
    pub arguments: serde_json::Value,
}

/// Incremental event emitted while streaming raw Thinker text chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkerStreamEvent {
    /// Internal reasoning text inside `<think>...</think>` (never spoken by TTS).
    ThinkingDelta(String),
    /// Speakable response text safe to feed directly into the sentence chunker + VoxCPM2.
    SpeakDelta(String),
    /// Completed structured tool call extracted from `<tool_call>...</tool_call>`.
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Speak,
    Thinking,
    ToolCall,
}

/// Incremental streaming parser that separates `<think>` blocks, `<tool_call>` XML/JSON payloads,
/// and speakable assistant text with minimal buffering latency.
#[derive(Debug)]
pub struct ThinkerStreamParser {
    mode: ParserMode,
    buf: String,
    tool_buf: String,
    tool_closed_by_function_tag: bool,
    strip_leading_newlines: bool,
}

impl Default for ThinkerStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_TOOL: &str = "<tool_call>";
const CLOSE_TOOL: &str = "</tool_call>";
const OPEN_FUNC: &str = "<function=";
const CLOSE_FUNC: &str = "</function>";

impl ThinkerStreamParser {
    /// Creates a fresh parser starting in speakable text mode.
    #[must_use]
    pub const fn new() -> Self {
        Self::new_with_thinking(false)
    }

    /// Creates a fresh parser; pass `start_in_thinking = true` when the prompt already opened
    /// `<|im_start|>assistant\n<think>\n` (matches `fish_duplex/rawtext.py`).
    #[must_use]
    pub const fn new_with_thinking(start_in_thinking: bool) -> Self {
        Self {
            mode: if start_in_thinking {
                ParserMode::Thinking
            } else {
                ParserMode::Speak
            },
            buf: String::new(),
            tool_buf: String::new(),
            tool_closed_by_function_tag: false,
            strip_leading_newlines: false,
        }
    }

    /// Feeds the next decoded text delta and returns all ready [`ThinkerStreamEvent`]s.
    pub fn push(&mut self, delta: &str) -> Vec<ThinkerStreamEvent> {
        self.buf.push_str(delta);
        self.drain(false)
    }

    /// Flushes any trailing buffered text when generation finishes.
    pub fn finish(&mut self) -> Vec<ThinkerStreamEvent> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<ThinkerStreamEvent> {
        let mut events = Vec::new();
        loop {
            match self.mode {
                ParserMode::Speak => {
                    if self.strip_leading_newlines {
                        let trimmed = self
                            .buf
                            .find(|c: char| c != '\n' && c != '\r')
                            .unwrap_or(self.buf.len());
                        if trimmed > 0 {
                            self.buf.drain(..trimmed);
                        }
                        if !self.buf.is_empty() || eof {
                            self.strip_leading_newlines = false;
                        } else {
                            break;
                        }
                    }
                    if let Some((pos, tag, next_mode, keep_tag)) = find_earliest_open(&self.buf) {
                        if pos > 0 {
                            events.push(ThinkerStreamEvent::SpeakDelta(self.buf[..pos].to_owned()));
                        }
                        if keep_tag {
                            self.buf.drain(..pos);
                            self.tool_closed_by_function_tag = true;
                        } else {
                            self.buf.drain(..pos + tag.len());
                            self.tool_closed_by_function_tag = false;
                        }
                        self.mode = next_mode;
                        if next_mode == ParserMode::ToolCall {
                            self.tool_buf.clear();
                        }
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        trailing_tag_prefix_len(&self.buf, &[OPEN_THINK, OPEN_TOOL, OPEN_FUNC])
                    };
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        let out: String = self.buf.drain(..emit_len).collect();
                        events.push(ThinkerStreamEvent::SpeakDelta(out));
                    }
                    break;
                }
                ParserMode::Thinking => {
                    if let Some(pos) = self.buf.find(CLOSE_THINK) {
                        if pos > 0 {
                            events.push(ThinkerStreamEvent::ThinkingDelta(
                                self.buf[..pos].to_owned(),
                            ));
                        }
                        self.buf.drain(..pos + CLOSE_THINK.len());
                        // Trim leading newlines immediately after `</think>` across chunk
                        // boundaries so 1-char streaming matches batch parsing identically.
                        self.strip_leading_newlines = true;
                        self.mode = ParserMode::Speak;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        trailing_tag_prefix_len(&self.buf, &[CLOSE_THINK])
                    };
                    let emit_len = self.buf.len().saturating_sub(keep);
                    if emit_len > 0 {
                        let out: String = self.buf.drain(..emit_len).collect();
                        events.push(ThinkerStreamEvent::ThinkingDelta(out));
                    }
                    break;
                }
                ParserMode::ToolCall => {
                    let close_tag = if self.tool_closed_by_function_tag {
                        CLOSE_FUNC
                    } else {
                        CLOSE_TOOL
                    };
                    if let Some(pos) = self.buf.find(close_tag) {
                        let include_end = if self.tool_closed_by_function_tag {
                            pos + close_tag.len()
                        } else {
                            pos
                        };
                        self.tool_buf.push_str(&self.buf[..include_end]);
                        self.buf.drain(..pos + close_tag.len());
                        self.mode = ParserMode::Speak;
                        self.tool_closed_by_function_tag = false;
                        for call in parse_tool_calls(&self.tool_buf) {
                            events.push(ThinkerStreamEvent::ToolCall(call));
                        }
                        self.tool_buf.clear();
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        trailing_tag_prefix_len(&self.buf, &[close_tag])
                    };
                    let take_len = self.buf.len().saturating_sub(keep);
                    if take_len > 0 {
                        self.tool_buf.push_str(&self.buf[..take_len]);
                        self.buf.drain(..take_len);
                    }
                    if eof && !self.tool_buf.trim().is_empty() {
                        for call in parse_tool_calls(&self.tool_buf) {
                            events.push(ThinkerStreamEvent::ToolCall(call));
                        }
                        self.tool_buf.clear();
                    }
                    break;
                }
            }
        }
        events
    }
}

fn find_earliest_open(s: &str) -> Option<(usize, &'static str, ParserMode, bool)> {
    let candidates = [
        s.find(OPEN_THINK)
            .map(|p| (p, OPEN_THINK, ParserMode::Thinking, false)),
        s.find(OPEN_TOOL)
            .map(|p| (p, OPEN_TOOL, ParserMode::ToolCall, false)),
        s.find(OPEN_FUNC)
            .map(|p| (p, OPEN_FUNC, ParserMode::ToolCall, true)),
    ];
    candidates
        .into_iter()
        .flatten()
        .min_by_key(|(pos, _, _, _)| *pos)
}

fn trailing_tag_prefix_len(s: &str, tags: &[&str]) -> usize {
    let mut max_keep = 0_usize;
    for &tag in tags {
        let max_check = s.len().min(tag.len().saturating_sub(1));
        for len in 1..=max_check {
            if s.is_char_boundary(s.len() - len) && s.ends_with(&tag[..len]) {
                max_keep = max_keep.max(len);
            }
        }
    }
    max_keep
}

/// Parses one or more tool calls in either Qwen3.5 XML
/// (`<function=NAME><parameter=K>V</parameter></function>`) or JSON (`{"name": ..., "arguments":
/// ...}`) format.
fn parse_tool_calls(raw: &str) -> Vec<ParsedToolCall> {
    let trimmed = raw.trim();
    if trimmed.contains(OPEN_FUNC) {
        let xml_calls = parse_xml_tool_calls(trimmed);
        if !xml_calls.is_empty() {
            return xml_calls;
        }
    }
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed)
        && let Some(name) = v.get("name").and_then(serde_json::Value::as_str)
    {
        let arguments = v
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        return vec![ParsedToolCall {
            name: name.to_owned(),
            arguments,
        }];
    }
    Vec::new()
}

fn parse_xml_tool_calls(raw: &str) -> Vec<ParsedToolCall> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(start) = rest.find(OPEN_FUNC) {
        let after_open = &rest[start + OPEN_FUNC.len()..];
        let Some(gt) = after_open.find('>') else {
            break;
        };
        let fn_name = after_open[..gt].trim();
        let body_start = &after_open[gt + 1..];
        let (body, next_rest) = match body_start.find(CLOSE_FUNC) {
            Some(end) => (&body_start[..end], &body_start[end + CLOSE_FUNC.len()..]),
            None => (body_start, ""),
        };

        let mut args = serde_json::Map::new();
        let mut p_rest = body;
        while let Some(ps) = p_rest.find("<parameter=") {
            let after_p = &p_rest[ps + "<parameter=".len()..];
            let Some(pgt) = after_p.find('>') else {
                break;
            };
            let param_name = after_p[..pgt].trim();
            let val_start = &after_p[pgt + 1..];
            let Some(pend) = val_start.find("</parameter>") else {
                break;
            };
            let raw_val = val_start[..pend]
                .strip_prefix('\n')
                .unwrap_or(&val_start[..pend]);
            let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);
            let parsed_val = parse_xml_param_value(raw_val);
            args.insert(param_name.to_owned(), parsed_val);
            p_rest = &val_start[pend + "</parameter>".len()..];
        }

        if !fn_name.is_empty() {
            out.push(ParsedToolCall {
                name: fn_name.to_owned(),
                arguments: serde_json::Value::Object(args),
            });
        }
        rest = next_rest;
    }
    out
}

fn parse_xml_param_value(raw: &str) -> serde_json::Value {
    let t = raw.trim();
    if (t.starts_with('{') || t.starts_with('['))
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(t)
    {
        return v;
    }
    match t {
        "true" => serde_json::Value::Bool(true),
        "false" => serde_json::Value::Bool(false),
        "null" => serde_json::Value::Null,
        _ => serde_json::Value::String(raw.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_separate_thinking_speakable_and_json_tool_calls_across_chunk_boundaries() {
        let mut p = ThinkerStreamParser::new();
        let chunks = [
            "<thi",
            "nk>Checking the weather",
            "</thi",
            "nk>\n\nSure, let me check.",
            "<tool_",
            "call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>",
            " One moment.",
        ];
        let mut thinking = String::new();
        let mut speak = String::new();
        let mut calls = Vec::new();
        for ch in chunks {
            for ev in p.push(ch) {
                match ev {
                    ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                    ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                    ThinkerStreamEvent::ToolCall(c) => calls.push(c),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                ThinkerStreamEvent::ToolCall(c) => calls.push(c),
            }
        }
        assert_eq!(thinking, "Checking the weather");
        assert_eq!(speak, "Sure, let me check. One moment.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "SF");
    }

    #[test]
    fn test_should_parse_preopened_thinking_and_qwen35_xml_tool_calls() {
        let mut p = ThinkerStreamParser::new_with_thinking(true);
        let chunks = [
            "User asked for San Francisco weather.</th",
            "ink>\n\nLet me look that up for you.\n<tool_call>\n",
            "<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n",
            "<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>",
        ];
        let mut thinking = String::new();
        let mut speak = String::new();
        let mut calls = Vec::new();
        for ch in chunks {
            for ev in p.push(ch) {
                match ev {
                    ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                    ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                    ThinkerStreamEvent::ToolCall(c) => calls.push(c),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
                ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
                ThinkerStreamEvent::ToolCall(c) => calls.push(c),
            }
        }
        assert_eq!(thinking, "User asked for San Francisco weather.");
        assert_eq!(speak.trim(), "Let me look that up for you.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "San Francisco");
        assert_eq!(calls[0].arguments["metric"], true);
    }
}
