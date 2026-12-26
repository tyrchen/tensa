//! Incremental streaming parser for Qwen4 `<think>...</think>`, `<tool_call>...</tool_call>`,
//! and caller-specified stop sequences.

use std::collections::HashMap;

use qwen4_rs_core::{ToolCall, ToolDefinition};
use uuid::Uuid;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Map from `function_name -> (parameter_name -> declared JSON Schema type)` used for
/// schema-aware XML tool-call parameter deserialization (`clade:REV-57` H3).
pub type ToolParamSchemas = HashMap<String, HashMap<String, String>>;

/// Extracts declared JSON Schema property types for each tool function so `<parameter=k>` values
/// declared as `"string"` (or untyped) are preserved verbatim without unwanted JSON coercion.
#[must_use]
pub fn extract_tool_param_types(tools: &[ToolDefinition]) -> ToolParamSchemas {
    let mut schemas = HashMap::with_capacity(tools.len());
    for tool in tools {
        let Some(name) = tool
            .function
            .get("name")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        let mut param_types = HashMap::new();
        if let Some(props) = tool
            .function
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(serde_json::Value::as_object)
        {
            for (param_name, prop_schema) in props {
                if let Some(ty) = prop_schema.get("type").and_then(serde_json::Value::as_str) {
                    param_types.insert(param_name.clone(), ty.to_owned());
                } else if let Some(arr) = prop_schema
                    .get("type")
                    .and_then(serde_json::Value::as_array)
                {
                    // Handle nullable JSON Schema types like `["integer", "null"]`.
                    if let Some(primary) = arr
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .find(|&t| t != "null")
                    {
                        param_types.insert(param_name.clone(), primary.to_owned());
                    }
                }
            }
        }
        schemas.insert(name.to_owned(), param_types);
    }
    schemas
}

/// Structured incremental delta emitted by [`StreamEventParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    /// Reasoning / thinking content inside `<think>...</think>`.
    Thinking(String),
    /// Normal assistant text content.
    Text(String),
    /// A completely parsed Qwen4 tool invocation.
    ToolCall(ToolCall),
}

/// Output of pushing one text chunk into [`StreamEventParser`].
#[derive(Debug, Default)]
pub struct ParseStep {
    /// Incremental structured deltas ready to emit to SSE clients.
    pub deltas: Vec<StreamDelta>,
    /// `true` if a caller-configured stop sequence was matched.
    pub hit_stop_sequence: bool,
    /// Exact caller stop sequence that terminated the stream, if any (`clade:REV-57` H1).
    pub matched_stop_sequence: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Text,
    ToolCall,
}

/// Stateful incremental parser splitting Qwen4's raw token text stream into `Thinking`, `Text`,
/// and structured `ToolCall` deltas while buffering partial XML tags and stop sequences.
#[derive(Debug)]
pub struct StreamEventParser {
    mode: ParserMode,
    buf: String,
    tool_buf: String,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
    saw_tool_call: bool,
    stopped: bool,
    matched_stop: Option<String>,
}

impl StreamEventParser {
    /// Creates a parser starting in `Thinking` mode when `starts_in_thinking` is `true`
    /// (because Qwen4's chat template ends with `<|im_start|>assistant\n<think>` when thinking
    /// is enabled, and `<think></think>` when thinking is off).
    #[must_use]
    pub fn new(starts_in_thinking: bool, stop_sequences: Vec<String>) -> Self {
        Self {
            mode: if starts_in_thinking {
                ParserMode::Thinking
            } else {
                ParserMode::Text
            },
            buf: String::new(),
            tool_buf: String::new(),
            stop_sequences,
            tool_schemas: HashMap::new(),
            saw_tool_call: false,
            stopped: false,
            matched_stop: None,
        }
    }

    /// Attaches declared tool parameter JSON Schema types so XML `<parameter=...>` parsing obeys
    /// each tool's schema (`clade:REV-57` H3).
    #[must_use]
    pub fn with_tool_schemas(mut self, tool_schemas: ToolParamSchemas) -> Self {
        self.tool_schemas = tool_schemas;
        self
    }

    /// Returns `true` if at least one structured tool call was parsed during this stream.
    #[must_use]
    pub const fn saw_tool_call(&self) -> bool {
        self.saw_tool_call
    }

    /// Returns the exact matched stop sequence if generation halted on one (`clade:REV-57` H1).
    #[must_use]
    pub fn matched_stop_sequence(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    /// Feeds newly decoded UTF-8 text into the parser and drains all safe deltas.
    ///
    /// Once a stop sequence triggers, subsequent calls are immediate no-ops so buffered or
    /// in-flight GPU tokens can never leak past the stop sequence (`clade:REV-57` H1).
    pub fn push(&mut self, chunk: &str) -> ParseStep {
        let mut step = ParseStep::default();
        if self.stopped || chunk.is_empty() {
            return step;
        }
        self.buf.push_str(chunk);
        self.drain(&mut step, false);
        step
    }

    /// Flushes any remaining buffered text at end-of-stream.
    pub fn finish(&mut self) -> ParseStep {
        let mut step = ParseStep::default();
        if self.stopped {
            return step;
        }
        self.drain(&mut step, true);
        step
    }

    fn drain(&mut self, step: &mut ParseStep, eof: bool) {
        loop {
            // Check caller stop sequences first when outside tool call XML, unless a `<tool_call>`
            // tag (or `</think>` in Thinking mode) begins earlier in `self.buf` so single-chunk
            // and 1-char streaming parse identically when a stop string appears inside tool args.
            if self.mode != ParserMode::ToolCall
                && let Some((stop_pos, stop_seq)) = self.find_earliest_stop()
            {
                let earlier_tool = match self.mode {
                    ParserMode::Text => self.buf[..stop_pos].contains(TOOL_OPEN),
                    ParserMode::Thinking => {
                        matches!(
                            find_unclosed_think_tool_call(&self.buf, eof),
                            ToolCallScan::Found(tp) if tp < stop_pos
                        )
                    }
                    ParserMode::ToolCall => false,
                };
                let earlier_think_close =
                    self.mode == ParserMode::Thinking && self.buf[..stop_pos].contains(THINK_CLOSE);
                if !earlier_tool && !earlier_think_close {
                    let before = self.buf[..stop_pos].to_owned();
                    self.buf.clear();
                    self.emit_plain(&before, step);
                    self.stopped = true;
                    self.matched_stop = Some(stop_seq.clone());
                    step.hit_stop_sequence = true;
                    step.matched_stop_sequence = Some(stop_seq);
                    return;
                }
            }

            match self.mode {
                ParserMode::Thinking => {
                    let close_pos = self.buf.find(THINK_CLOSE);
                    let tool_scan = find_unclosed_think_tool_call(&self.buf, eof);
                    match (close_pos, tool_scan) {
                        (Some(cp), ToolCallScan::Found(tp)) if tp < cp => {
                            let thought = self.buf[..tp].to_owned();
                            self.buf.drain(..tp + TOOL_OPEN.len());
                            if !thought.is_empty() {
                                step.deltas.push(StreamDelta::Thinking(thought));
                            }
                            self.tool_buf.clear();
                            self.mode = ParserMode::ToolCall;
                            continue;
                        }
                        (Some(cp), _) => {
                            let thought = self.buf[..cp].to_owned();
                            self.buf.drain(..cp + THINK_CLOSE.len());
                            if !thought.is_empty() {
                                step.deltas.push(StreamDelta::Thinking(thought));
                            }
                            self.mode = ParserMode::Text;
                            continue;
                        }
                        (None, ToolCallScan::Found(tp)) => {
                            let thought = self.buf[..tp].to_owned();
                            self.buf.drain(..tp + TOOL_OPEN.len());
                            if !thought.is_empty() {
                                step.deltas.push(StreamDelta::Thinking(thought));
                            }
                            self.tool_buf.clear();
                            self.mode = ParserMode::ToolCall;
                            continue;
                        }
                        (None, ToolCallScan::NeedMore(tp)) => {
                            if tp > 0 {
                                let safe_len = floor_char_boundary(&self.buf, tp);
                                if safe_len > 0 {
                                    let s = self.buf[..safe_len].to_owned();
                                    self.buf.drain(..safe_len);
                                    step.deltas.push(StreamDelta::Thinking(s));
                                }
                            }
                            return;
                        }
                        (None, ToolCallScan::None) => {
                            let keep = if eof {
                                0
                            } else {
                                max_partial_suffix(
                                    &self.buf,
                                    &[THINK_CLOSE, TOOL_OPEN],
                                    &self.stop_sequences,
                                )
                            };
                            let emit_len = self.buf.len().saturating_sub(keep);
                            if emit_len > 0 {
                                let safe_len = floor_char_boundary(&self.buf, emit_len);
                                if safe_len > 0 {
                                    let s = self.buf[..safe_len].to_owned();
                                    self.buf.drain(..safe_len);
                                    step.deltas.push(StreamDelta::Thinking(s));
                                }
                            }
                            return;
                        }
                    }
                }
                ParserMode::Text => {
                    let next_tool = self.buf.find(TOOL_OPEN);
                    let next_think = self.buf.find(THINK_OPEN);
                    match (next_tool, next_think) {
                        (Some(tp), Some(hp)) if hp < tp => {
                            let before = self.buf[..hp].to_owned();
                            self.buf.drain(..hp + THINK_OPEN.len());
                            if !before.is_empty() {
                                step.deltas.push(StreamDelta::Text(before));
                            }
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        (Some(tp), _) => {
                            let before = self.buf[..tp].to_owned();
                            self.buf.drain(..tp + TOOL_OPEN.len());
                            if !before.is_empty() {
                                step.deltas.push(StreamDelta::Text(before));
                            }
                            self.tool_buf.clear();
                            self.mode = ParserMode::ToolCall;
                            continue;
                        }
                        (None, Some(hp)) => {
                            let before = self.buf[..hp].to_owned();
                            self.buf.drain(..hp + THINK_OPEN.len());
                            if !before.is_empty() {
                                step.deltas.push(StreamDelta::Text(before));
                            }
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        (None, None) => {
                            let keep = if eof {
                                0
                            } else {
                                max_partial_suffix(
                                    &self.buf,
                                    &[TOOL_OPEN, THINK_OPEN],
                                    &self.stop_sequences,
                                )
                            };
                            let emit_len = self.buf.len().saturating_sub(keep);
                            if emit_len > 0 {
                                let safe_len = floor_char_boundary(&self.buf, emit_len);
                                if safe_len > 0 {
                                    let s = self.buf[..safe_len].to_owned();
                                    self.buf.drain(..safe_len);
                                    step.deltas.push(StreamDelta::Text(s));
                                }
                            }
                            return;
                        }
                    }
                }
                ParserMode::ToolCall => {
                    if let Some(pos) = self.buf.find(TOOL_CLOSE) {
                        self.tool_buf.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + TOOL_CLOSE.len());
                        let parsed_calls =
                            parse_qwen4_tool_calls(&self.tool_buf, &self.tool_schemas);
                        if !parsed_calls.is_empty() {
                            self.saw_tool_call = true;
                            for tc in parsed_calls {
                                step.deltas.push(StreamDelta::ToolCall(tc));
                            }
                        } else if !self.tool_buf.is_empty() {
                            // Fall back to emitting raw text if malformed XML.
                            step.deltas.push(StreamDelta::Text(format!(
                                "{TOOL_OPEN}{}{TOOL_CLOSE}",
                                self.tool_buf
                            )));
                        }
                        self.tool_buf.clear();
                        self.mode = ParserMode::Text;
                        continue;
                    }
                    if eof {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                        if !self.tool_buf.is_empty() {
                            step.deltas
                                .push(StreamDelta::Text(format!("{TOOL_OPEN}{}", self.tool_buf)));
                            self.tool_buf.clear();
                        }
                        self.mode = ParserMode::Text;
                        return;
                    }
                    let keep = max_partial_suffix(&self.buf, &[TOOL_CLOSE], &[]);
                    let move_len = self.buf.len().saturating_sub(keep);
                    if move_len > 0 {
                        let safe_len = floor_char_boundary(&self.buf, move_len);
                        if safe_len > 0 {
                            self.tool_buf.push_str(&self.buf[..safe_len]);
                            self.buf.drain(..safe_len);
                        }
                    }
                    return;
                }
            }
        }
    }

    fn emit_plain(&self, text: &str, step: &mut ParseStep) {
        if text.is_empty() {
            return;
        }
        match self.mode {
            ParserMode::Thinking => step.deltas.push(StreamDelta::Thinking(text.to_owned())),
            ParserMode::Text | ParserMode::ToolCall => {
                step.deltas.push(StreamDelta::Text(text.to_owned()));
            }
        }
    }

    fn find_earliest_stop(&self) -> Option<(usize, String)> {
        self.stop_sequences
            .iter()
            .filter_map(|stop| self.buf.find(stop.as_str()).map(|pos| (pos, stop.clone())))
            .min_by_key(|(pos, _)| *pos)
    }
}

/// Strips at most ONE leading newline (`\r\n` or `\n`) and ONE trailing newline (`\r\n` or `\n`)
/// matching Qwen4's XML `<parameter=k>\n{value}\n</parameter>` framing while preserving all
/// indentation, spaces, and extra blank lines inside string payloads (`clade:REV-57` H3).
fn strip_single_boundary_newlines(raw: &str) -> &str {
    let s = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolCallScan {
    None,
    NeedMore(usize),
    Found(usize),
}

/// Scans a `Thinking` buffer for an actual `<tool_call>` block emitted when the model forgets
/// to close `</think>` first. Requires `<tool_call>` followed (ignoring whitespace) by
/// `<function=` or `{` so merely mentioning `<tool_call>` in prose never triggers false recovery.
fn find_unclosed_think_tool_call(buf: &str, eof: bool) -> ToolCallScan {
    const FN_PREFIX: &str = "<function=";
    let mut search_from = 0;
    while let Some(rel) = buf[search_from..].find(TOOL_OPEN) {
        let pos = search_from + rel;
        let after = &buf[pos + TOOL_OPEN.len()..];
        let trimmed = after.trim_start();
        if trimmed.is_empty() {
            return if eof {
                ToolCallScan::None
            } else {
                ToolCallScan::NeedMore(pos)
            };
        }
        if trimmed.starts_with(FN_PREFIX) || trimmed.starts_with('{') {
            return ToolCallScan::Found(pos);
        }
        if !eof && FN_PREFIX.starts_with(trimmed) {
            return ToolCallScan::NeedMore(pos);
        }
        search_from = pos + TOOL_OPEN.len();
    }
    ToolCallScan::None
}

/// Strips optional surrounding Markdown code fences (` ```json ... ``` `) inside a `<tool_call>`.
fn strip_markdown_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest.find('\n').map_or(rest, |nl| &rest[nl + 1..]);
        after_lang
            .trim_end()
            .strip_suffix("```")
            .map_or(trimmed, str::trim)
    } else {
        trimmed
    }
}

fn parse_json_tool_object(val: &serde_json::Value) -> Option<ToolCall> {
    let name = val.get("name").and_then(serde_json::Value::as_str)?;
    let arguments = match val.get("arguments") {
        Some(serde_json::Value::String(s)) => serde_json::from_str::<serde_json::Value>(s)
            .ok()
            .filter(serde_json::Value::is_object)
            .unwrap_or_else(|| serde_json::json!({ "raw": s })),
        Some(serde_json::Value::Object(map)) => serde_json::Value::Object(map.clone()),
        Some(other) if !other.is_null() => other.clone(),
        _ => serde_json::json!({}),
    };
    Some(ToolCall {
        id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]),
        name: name.to_owned(),
        arguments,
    })
}

/// Parses one or more Qwen4 native XML tool call payloads inside `<tool_call>...</tool_call>`:
/// ```text
/// <function=get_weather>
/// <parameter=city>
/// San Francisco
/// </parameter>
/// </function>
/// ```
/// Also supports JSON object/array fallbacks (including optional markdown code fences and
/// stringified JSON `arguments`).
fn parse_qwen4_tool_calls(raw: &str, tool_schemas: &ToolParamSchemas) -> Vec<ToolCall> {
    let trimmed = strip_markdown_fence(raw);
    if trimmed.is_empty() {
        return Vec::new();
    }

    // 1. JSON fallback (`{"name": ..., "arguments": ...}` or array of objects).
    if (trimmed.starts_with('{') || trimmed.starts_with('['))
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
    {
        if let Some(arr) = val.as_array() {
            let calls: Vec<ToolCall> = arr.iter().filter_map(parse_json_tool_object).collect();
            if !calls.is_empty() {
                return calls;
            }
        } else if let Some(tc) = parse_json_tool_object(&val) {
            return vec![tc];
        }
    }

    // 2. Native Qwen4 XML `<function=NAME>...</function>` (supports multiple functions per block).
    let mut calls = Vec::new();
    let mut rest = trimmed;
    while let Some(fn_open) = rest.find("<function=") {
        let after_eq = &rest[fn_open + "<function=".len()..];
        let Some(fn_gt) = after_eq.find('>') else {
            break;
        };
        let fn_name = after_eq[..fn_gt].trim();
        let body_start = &after_eq[fn_gt + 1..];
        let (body, next_rest) = match body_start.find("</function>") {
            Some(end) => (&body_start[..end], &body_start[end + "</function>".len()..]),
            None => (body_start, ""),
        };
        rest = next_rest;

        if fn_name.is_empty() {
            continue;
        }

        let fn_schema = tool_schemas.get(fn_name);
        let mut args = serde_json::Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let key = after_p[..p_gt].trim().to_owned();
            let val_rest = &after_p[p_gt + 1..];
            let Some(p_end) = val_rest.find("</parameter>") else {
                break;
            };
            let raw_val = strip_single_boundary_newlines(&val_rest[..p_end]);
            let declared_type = fn_schema.and_then(|m| m.get(&key)).map(String::as_str);
            let parsed_val = match declared_type {
                Some("integer" | "number" | "boolean" | "array" | "object" | "null") => {
                    serde_json::from_str::<serde_json::Value>(raw_val.trim())
                        .unwrap_or_else(|_| serde_json::Value::String(raw_val.to_owned()))
                }
                // `"string"` or undeclared parameter: preserve exact verbatim string
                // (`clade:REV-57` H3).
                _ => serde_json::Value::String(raw_val.to_owned()),
            };
            args.insert(key, parsed_val);
            cursor = &val_rest[p_end + "</parameter>".len()..];
        }

        calls.push(ToolCall {
            id: format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]),
            name: fn_name.to_owned(),
            arguments: serde_json::Value::Object(args),
        });
    }

    calls
}

/// Computes the longest suffix of `buf` that is a proper prefix of any XML tag or stop sequence
/// (`clade:REV-57` N3: prefix-aware holdback eliminates blind `max_stop_len - 1` TTFT latency).
fn max_partial_suffix(buf: &str, tags: &[&str], stop_sequences: &[String]) -> usize {
    let mut keep = 0_usize;
    let check_candidate = |candidate: &str, keep: &mut usize| {
        let max_check = candidate.len().saturating_sub(1).min(buf.len());
        for len in (1..=max_check).rev() {
            if len <= *keep {
                break;
            }
            if buf.is_char_boundary(buf.len() - len)
                && candidate.starts_with(&buf[buf.len() - len..])
            {
                *keep = len;
                break;
            }
        }
    };
    for tag in tags {
        check_candidate(tag, &mut keep);
    }
    for stop in stop_sequences {
        check_candidate(stop.as_str(), &mut keep);
    }
    keep.min(buf.len())
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use qwen4_rs_core::ToolDefinition;
    use serde_json::json;

    use super::{StreamDelta, StreamEventParser, extract_tool_param_types};

    #[test]
    fn test_should_split_thinking_text_and_xml_tool_call_across_small_chunks() {
        let schemas = extract_tool_param_types(&[ToolDefinition {
            kind: "function".to_owned(),
            function: json!({
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" }
                    }
                }
            }),
        }]);
        let mut p = StreamEventParser::new(true, Vec::new()).with_tool_schemas(schemas);
        let stream = "Let me check.</think>Here is the \
                      result:\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</\
                      parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

        let mut thinking = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();

        for ch in stream.as_bytes().chunks(5) {
            let s = std::str::from_utf8(ch).expect("ascii chunk");
            for d in p.push(s).deltas {
                match d {
                    StreamDelta::Thinking(t) => thinking.push_str(&t),
                    StreamDelta::Text(t) => text.push_str(&t),
                    StreamDelta::ToolCall(tc) => tools.push(tc),
                }
            }
        }
        for d in p.finish().deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
                StreamDelta::ToolCall(tc) => tools.push(tc),
            }
        }

        assert_eq!(thinking, "Let me check.");
        assert_eq!(text, "Here is the result:\n");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].arguments["city"], "Tokyo");
        assert_eq!(tools[0].arguments["days"], 3);
        assert!(p.saw_tool_call());
    }

    #[test]
    fn test_should_preserve_string_indentation_and_numeric_strings_in_tool_calls() {
        let schemas = extract_tool_param_types(&[ToolDefinition {
            kind: "function".to_owned(),
            function: json!({
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": { "type": "string" },
                        "version": { "type": "string" },
                        "flag": { "type": "string" },
                        "line": { "type": "integer" }
                    }
                }
            }),
        }]);
        let mut p = StreamEventParser::new(false, Vec::new()).with_tool_schemas(schemas);
        let xml = concat!(
            "<tool_call>\n<function=edit_file>\n",
            "<parameter=content>\n    fn main() {}\n\n</parameter>\n",
            "<parameter=version>\n123\n</parameter>\n",
            "<parameter=flag>\ntrue\n</parameter>\n",
            "<parameter=line>\n42\n</parameter>\n",
            "</function>\n</tool_call>",
        );
        let step = p.push(xml);
        assert_eq!(step.deltas.len(), 1);
        let StreamDelta::ToolCall(tc) = &step.deltas[0] else {
            panic!("expected tool call");
        };
        assert_eq!(tc.arguments["content"], json!("    fn main() {}\n"));
        assert_eq!(tc.arguments["version"], json!("123"));
        assert_eq!(tc.arguments["flag"], json!("true"));
        assert_eq!(tc.arguments["line"], json!(42));
    }

    #[test]
    fn test_should_halt_cleanly_on_stop_sequence_with_prefix_aware_holdback_and_latch() {
        let mut p = StreamEventParser::new(false, vec!["STOP!".to_owned()]);
        // Prefix-aware holdback (N3): non-matching text streams immediately with zero lag!
        let s0 = p.push("hello world ");
        assert!(!s0.hit_stop_sequence);
        assert_eq!(
            s0.deltas,
            vec![StreamDelta::Text("hello world ".to_owned())]
        );

        // Matching prefix "ST" is held back until resolved.
        let s1 = p.push("ST");
        assert!(!s1.hit_stop_sequence);
        assert!(s1.deltas.is_empty());

        let s2 = p.push("OP! trailing");
        assert!(s2.hit_stop_sequence);
        assert_eq!(s2.matched_stop_sequence.as_deref(), Some("STOP!"));
        assert_eq!(p.matched_stop_sequence(), Some("STOP!"));
        assert!(s2.deltas.is_empty());

        // H1 latch: any subsequent tokens or finish() must never leak after stop!
        let s3 = p.push("leaked tokens after stop");
        assert!(s3.deltas.is_empty());
        let s4 = p.finish();
        assert!(s4.deltas.is_empty());
    }

    #[test]
    fn test_should_recover_tool_call_emitted_without_closing_think_and_ignore_prose_mentions() {
        // 1. Merely mentioning `<tool_call>` inside prose must stay in Thinking mode.
        let mut p1 = StreamEventParser::new(true, Vec::new());
        let mut thoughts = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        for ch in "I will use a <tool_call> tag next.</think>Ready!"
            .as_bytes()
            .chunks(6)
        {
            for d in p1.push(std::str::from_utf8(ch).expect("utf8")).deltas {
                match d {
                    StreamDelta::Thinking(t) => thoughts.push_str(&t),
                    StreamDelta::Text(t) => text.push_str(&t),
                    StreamDelta::ToolCall(tc) => tools.push(tc),
                }
            }
        }
        for d in p1.finish().deltas {
            match d {
                StreamDelta::Thinking(t) => thoughts.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
                StreamDelta::ToolCall(tc) => tools.push(tc),
            }
        }
        assert_eq!(thoughts, "I will use a <tool_call> tag next.");
        assert_eq!(text, "Ready!");
        assert!(tools.is_empty());

        // 2. Real `<tool_call>\n<function=...>` emitted without `</think>` must recover!
        let mut p2 = StreamEventParser::new(true, Vec::new());
        let raw = "Need to read \
                   file.\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/lib.rs\n</\
                   parameter>\n</function>\n</tool_call>";
        let mut t2 = String::new();
        let mut calls2 = Vec::new();
        for ch in raw.as_bytes().chunks(7) {
            for d in p2.push(std::str::from_utf8(ch).expect("utf8")).deltas {
                match d {
                    StreamDelta::Thinking(t) => t2.push_str(&t),
                    StreamDelta::ToolCall(tc) => calls2.push(tc),
                    StreamDelta::Text(_) => {}
                }
            }
        }
        for d in p2.finish().deltas {
            if let StreamDelta::ToolCall(tc) = d {
                calls2.push(tc);
            }
        }
        assert_eq!(t2, "Need to read file.\n");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "read");
        assert_eq!(calls2[0].arguments["path"], "src/lib.rs");
        assert!(p2.saw_tool_call());
    }

    #[test]
    fn test_should_parse_multiple_functions_and_fenced_json_tool_calls() {
        let mut p = StreamEventParser::new(false, Vec::new());
        let multi = concat!(
            "<tool_call>\n",
            "<function=read>\n<parameter=path>\na.rs\n</parameter>\n</function>\n",
            "<function=read>\n<parameter=path>\nb.rs\n</parameter>\n</function>\n",
            "</tool_call>",
            "<tool_call>\n```json\n",
            r#"{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}"#,
            "\n```\n</tool_call>",
        );
        let mut calls = Vec::new();
        for d in p.push(multi).deltas {
            if let StreamDelta::ToolCall(tc) = d {
                calls.push(tc);
            }
        }
        for d in p.finish().deltas {
            if let StreamDelta::ToolCall(tc) = d {
                calls.push(tc);
            }
        }
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert_eq!(calls[1].name, "read");
        assert_eq!(calls[1].arguments["path"], "b.rs");
        assert_eq!(calls[2].name, "bash");
        assert_eq!(calls[2].arguments["cmd"], "ls");
    }
}
