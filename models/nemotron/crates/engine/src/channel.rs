//! Deterministic streaming `<think>...</think>` + `qwen3_coder` XML `<tool_call>` parser,
//! stop-sequence filter, and n-gram repetition loop guard for `tensa-nemotron` (`clade:RFC-160`).
//!
//! Matches NVIDIA's official `scripts/nano_v3_reasoning_parser.py` rule: when
//! `enable_thinking == false` and the model emits no closing `</think>`, the output is routed to
//! visible `Text` rather than trapped in `Reasoning`.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::template::ToolCallRecord;

/// Maximum raw `<tool_call>...</tool_call>` buffer size before flushing verbatim as text.
pub const MAX_TOOL_XML_BYTES: usize = 256 * 1024;
/// Maximum stop sequences accepted per request.
pub const MAX_STOP_SEQUENCES: usize = 32;
/// Maximum byte length per stop sequence.
pub const MAX_STOP_BYTES: usize = 1024;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Semantic incremental delta emitted during streaming generation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamDelta {
    /// Reasoning/thinking channel text (`<think>...</think>`).
    Reasoning(String),
    /// Visible assistant response text.
    Text(String),
    /// Parsed structured tool call (`<tool_call><function=...>`).
    ToolCall(ToolCallRecord),
}

/// Terminal stop reason for a generation call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// Model emitted EOS or end-of-turn stop token.
    Stop,
    /// Model emitted one or more structured tool calls.
    ToolCalls,
    /// Reached `max_tokens`.
    Length,
    /// Triggered a caller-supplied stop sequence.
    StopSequence,
    /// Stopped by cooperative cancellation.
    Cancelled,
    /// Stopped by n-gram repetition loop breaker.
    RepetitionLoop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserPhase {
    /// Expecting reasoning content inside an already-primed `<think>` block
    /// (`enable_thinking=true`).
    Think,
    /// Normal visible assistant text (may encounter `<think>` or `<tool_call>`).
    Text,
    /// Accumulating XML inside `<tool_call>...</tool_call>`.
    ToolCall,
}

/// Streaming finite-state parser splitting Nemotron-H output into `Reasoning`, `Text`, and
/// `ToolCall` deltas deterministically independent of chunk boundaries.
#[derive(Debug, Clone)]
pub struct NemotronChannelParser {
    phase: ParserPhase,
    pending: String,
    tool_buf: String,
    next_call_id: u64,
    enable_thinking: bool,
    saw_any_close_think: bool,
    strip_leading_newline: bool,
}

impl NemotronChannelParser {
    /// Creates a parser configured for `enable_thinking`.
    ///
    /// When `enable_thinking == true`, the chat template has already primed `<think>\n`, so the
    /// parser begins in `InThink` until `</think>` arrives. When `enable_thinking == false`, the
    /// parser starts directly in `InText` (`nano_v3_reasoning_parser.py` semantics).
    #[must_use]
    pub fn new(enable_thinking: bool) -> Self {
        Self {
            phase: if enable_thinking {
                ParserPhase::Think
            } else {
                ParserPhase::Text
            },
            pending: String::new(),
            tool_buf: String::new(),
            next_call_id: 0,
            enable_thinking,
            saw_any_close_think: false,
            strip_leading_newline: false,
        }
    }

    /// Feeds the next UTF-8 text chunk and returns all complete semantic deltas.
    pub fn push(&mut self, chunk: &str) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        self.pending.push_str(chunk);

        loop {
            match self.phase {
                ParserPhase::Think => {
                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        let before = &self.pending[..pos];
                        if !before.is_empty() {
                            out.push(StreamDelta::Reasoning(before.to_owned()));
                        }
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.phase = ParserPhase::Text;
                        self.saw_any_close_think = true;
                        self.strip_leading_newline = true;
                        continue;
                    }
                    let keep = suffix_prefix_overlap(&self.pending, THINK_CLOSE);
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        let emit = self.pending[..emit_len].to_owned();
                        self.pending.drain(..emit_len);
                        out.push(StreamDelta::Reasoning(emit));
                    }
                    break;
                }
                ParserPhase::Text => {
                    if self.strip_leading_newline {
                        while self.pending.starts_with('\n') {
                            self.pending.remove(0);
                        }
                        if !self.pending.is_empty() {
                            self.strip_leading_newline = false;
                        }
                    }

                    // Look for earliest `<tool_call>` or `<think>` (or stray `</think>` when
                    // enable_thinking == false).
                    let tool_pos = self.pending.find(TOOL_OPEN);
                    let think_pos = self.pending.find(THINK_OPEN);
                    let stray_close = if !self.enable_thinking {
                        self.pending.find(THINK_CLOSE)
                    } else {
                        None
                    };

                    let next_tag = [
                        tool_pos.map(|p| (p, 0u8)),
                        think_pos.map(|p| (p, 1u8)),
                        stray_close.map(|p| (p, 2u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min_by_key(|&(p, _)| p);

                    if let Some((pos, kind)) = next_tag {
                        if pos > 0 {
                            let before = self.pending[..pos].to_owned();
                            out.push(StreamDelta::Text(before));
                        }
                        match kind {
                            0 => {
                                self.pending.drain(..pos + TOOL_OPEN.len());
                                self.tool_buf.clear();
                                self.phase = ParserPhase::ToolCall;
                            }
                            1 => {
                                self.pending.drain(..pos + THINK_OPEN.len());
                                self.phase = ParserPhase::Think;
                            }
                            _ => {
                                // Drop stray `</think>` silently in non-thinking mode.
                                self.pending.drain(..pos + THINK_CLOSE.len());
                                self.strip_leading_newline = true;
                            }
                        }
                        continue;
                    }

                    let mut keep = suffix_prefix_overlap(&self.pending, TOOL_OPEN)
                        .max(suffix_prefix_overlap(&self.pending, THINK_OPEN));
                    if !self.enable_thinking {
                        keep = keep.max(suffix_prefix_overlap(&self.pending, THINK_CLOSE));
                    }
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        let emit = self.pending[..emit_len].to_owned();
                        self.pending.drain(..emit_len);
                        out.push(StreamDelta::Text(emit));
                    }
                    break;
                }
                ParserPhase::ToolCall => {
                    if let Some(pos) = self.pending.find(TOOL_CLOSE) {
                        self.tool_buf.push_str(&self.pending[..pos]);
                        self.pending.drain(..pos + TOOL_CLOSE.len());
                        let raw = std::mem::take(&mut self.tool_buf);
                        if let Some(record) = self.parse_xml_tool_call(&raw) {
                            out.push(StreamDelta::ToolCall(record));
                        } else {
                            // Unparseable XML falls back to verbatim text rather than dropping.
                            out.push(StreamDelta::Text(format!("{TOOL_OPEN}{raw}{TOOL_CLOSE}")));
                        }
                        self.phase = ParserPhase::Text;
                        continue;
                    }
                    let keep = suffix_prefix_overlap(&self.pending, TOOL_CLOSE);
                    let take_len = self.pending.len() - keep;
                    if take_len > 0 {
                        self.tool_buf.push_str(&self.pending[..take_len]);
                        self.pending.drain(..take_len);
                    }
                    if self.tool_buf.len() > MAX_TOOL_XML_BYTES {
                        let raw = std::mem::take(&mut self.tool_buf);
                        out.push(StreamDelta::Text(format!("{TOOL_OPEN}{raw}")));
                        self.phase = ParserPhase::Text;
                        continue;
                    }
                    break;
                }
            }
        }
        out
    }

    /// Flushes any buffered tail at end-of-stream.
    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        match self.phase {
            ParserPhase::Think => {
                if !self.pending.is_empty() {
                    let tail = std::mem::take(&mut self.pending);
                    out.push(StreamDelta::Reasoning(tail));
                }
            }
            ParserPhase::Text => {
                if self.strip_leading_newline {
                    while self.pending.starts_with('\n') {
                        self.pending.remove(0);
                    }
                    self.strip_leading_newline = false;
                }
                if !self.pending.is_empty() {
                    let tail = std::mem::take(&mut self.pending);
                    out.push(StreamDelta::Text(tail));
                }
            }
            ParserPhase::ToolCall => {
                self.tool_buf.push_str(&self.pending);
                self.pending.clear();
                let raw = std::mem::take(&mut self.tool_buf);
                if let Some(record) = self.parse_xml_tool_call(&raw) {
                    out.push(StreamDelta::ToolCall(record));
                } else if !raw.is_empty() {
                    out.push(StreamDelta::Text(format!("{TOOL_OPEN}{raw}")));
                }
            }
        }
        out
    }

    fn parse_xml_tool_call(&mut self, body: &str) -> Option<ToolCallRecord> {
        // Format: <function=NAME> <parameter=KEY>VAL</parameter> ... </function>
        let fn_start_tag = "<function=";
        let fn_idx = body.find(fn_start_tag)?;
        let after_fn = &body[fn_idx + fn_start_tag.len()..];
        let name_end = after_fn.find('>')?;
        let name = after_fn[..name_end].trim();
        if name.is_empty() {
            return None;
        }
        let mut rest = &after_fn[name_end + 1..];
        if let Some(close_fn) = rest.rfind("</function>") {
            rest = &rest[..close_fn];
        }

        let mut args = serde_json::Map::new();
        let param_open = "<parameter=";
        let param_close = "</parameter>";
        let mut cursor = rest;
        while let Some(p_idx) = cursor.find(param_open) {
            let after_p = &cursor[p_idx + param_open.len()..];
            let Some(k_end) = after_p.find('>') else {
                break;
            };
            let key = after_p[..k_end].trim().to_owned();
            let val_start = &after_p[k_end + 1..];
            let Some(v_end) = val_start.find(param_close) else {
                break;
            };
            let raw_val = strip_single_outer_newlines(&val_start[..v_end]);
            let parsed_val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
            if !key.is_empty() {
                args.insert(key, parsed_val);
            }
            cursor = &val_start[v_end + param_close.len()..];
        }

        self.next_call_id += 1;
        Some(ToolCallRecord {
            id: format!("call_{}", self.next_call_id),
            name: name.to_owned(),
            arguments: Value::Object(args),
        })
    }
}

fn strip_single_outer_newlines(s: &str) -> &str {
    let s = s.strip_prefix('\n').unwrap_or(s);
    s.strip_suffix('\n').unwrap_or(s)
}

/// Computes the longest byte length `k < tag.len()` such that `buf` ends with `&tag[..k]`,
/// guaranteed to fall on a valid UTF-8 char boundary in both `buf` and `tag`.
fn suffix_prefix_overlap(buf: &str, tag: &str) -> usize {
    let max_k = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let start = buf.len() - k;
        if buf.is_char_boundary(start) && tag.is_char_boundary(k) && buf[start..] == tag[..k] {
            return k;
        }
    }
    0
}

/// Streaming stop-sequence filter holding back at most `max_stop_len - 1` trailing bytes until
/// disambiguated.
#[derive(Debug, Clone)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    pending: String,
    max_len: usize,
    triggered: bool,
}

impl StopSequenceFilter {
    /// Creates a new filter from validated stop sequences (empty entries ignored).
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops
            .into_iter()
            .filter(|s| !s.is_empty() && s.len() <= MAX_STOP_BYTES)
            .take(MAX_STOP_SEQUENCES)
            .collect();
        let max_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            pending: String::new(),
            max_len,
            triggered: false,
        }
    }

    /// Pushes `chunk`, returning `(safe_emitted_prefix, triggered_stop)`.
    pub fn push(&mut self, chunk: &str) -> (String, bool) {
        if self.triggered {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (chunk.to_owned(), false);
        }
        self.pending.push_str(chunk);

        if let Some(pos) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()))
            .min()
        {
            let prefix = self.pending[..pos].to_owned();
            self.pending.clear();
            self.triggered = true;
            return (prefix, true);
        }

        let mut keep = 0usize;
        for s in &self.stops {
            keep = keep.max(suffix_prefix_overlap(&self.pending, s));
        }
        let emit_len = self.pending.len().saturating_sub(keep.min(self.max_len));
        if emit_len > 0 {
            let emit = self.pending[..emit_len].to_owned();
            self.pending.drain(..emit_len);
            (emit, false)
        } else {
            (String::new(), false)
        }
    }

    /// Flushes remaining buffered text if no stop sequence triggered.
    pub fn finish(&mut self) -> String {
        if self.triggered {
            self.pending.clear();
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

/// Detects degenerate n-gram repetition loops (`n = 8`, `repeats = 4`) in generated token streams.
#[derive(Debug, Clone)]
pub struct NgramLoopBreaker {
    ngram_len: usize,
    max_repeats: usize,
    history: VecDeque<u32>,
    max_window: usize,
}

impl NgramLoopBreaker {
    /// Creates a loop breaker with `ngram_len` tokens repeated `max_repeats` consecutive times.
    #[must_use]
    pub fn new(ngram_len: usize, max_repeats: usize) -> Self {
        let ngram_len = ngram_len.max(1);
        let max_repeats = max_repeats.max(2);
        let max_window = ngram_len * max_repeats;
        Self {
            ngram_len,
            max_repeats,
            history: VecDeque::with_capacity(max_window + 1),
            max_window,
        }
    }

    /// Pushes `token` and returns `true` if a degenerate consecutive n-gram loop is detected.
    pub fn push(&mut self, token: u32) -> bool {
        self.history.push_back(token);
        if self.history.len() > self.max_window {
            self.history.pop_front();
        }
        if self.history.len() < self.max_window {
            return false;
        }
        // Check if the last `max_repeats` contiguous blocks of `ngram_len` tokens are identical.
        let base = self.history.len() - self.max_window;
        for r in 1..self.max_repeats {
            for i in 0..self.ngram_len {
                if self.history[base + i] != self.history[base + r * self.ngram_len + i] {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn collect_deltas(
        enable_thinking: bool,
        chunks: &[&str],
    ) -> (String, String, Vec<ToolCallRecord>) {
        let mut p = NemotronChannelParser::new(enable_thinking);
        let mut reasoning = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        for c in chunks {
            for d in p.push(c) {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Text(s) => text.push_str(&s),
                    StreamDelta::ToolCall(tc) => tools.push(tc),
                }
            }
        }
        for d in p.finish() {
            match d {
                StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                StreamDelta::Text(s) => text.push_str(&s),
                StreamDelta::ToolCall(tc) => tools.push(tc),
            }
        }
        (reasoning, text, tools)
    }

    #[test]
    fn parses_thinking_text_and_xml_tool_call() {
        let full = "Let me check.\n</think>\nCalling tool \
                    now.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSan \
                    Francisco\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</\
                    tool_call>";
        let (r, t, tools) = collect_deltas(true, &[full]);
        assert_eq!(r, "Let me check.\n");
        assert_eq!(t, "Calling tool now.\n");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].arguments["city"], "San Francisco");
        assert_eq!(tools[0].arguments["days"], 3);
    }

    #[test]
    fn non_thinking_mode_routes_plain_output_to_text() {
        let (r, t, tools) = collect_deltas(false, &["Hello ", "world!"]);
        assert!(r.is_empty());
        assert_eq!(t, "Hello world!");
        assert!(tools.is_empty());
    }

    proptest! {
        #[test]
        fn streaming_splits_are_chunk_invariant(
            split_points in prop::collection::vec(0usize..240, 1..20),
            enable_thinking in any::<bool>(),
        ) {
            let sample = "step 1\n</think>\nHi <tool_call>\n<function=calc>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call> done!";
            let ref_res = collect_deltas(enable_thinking, &[sample]);

            let mut cuts: Vec<usize> = split_points
                .into_iter()
                .map(|p| p % (sample.len() + 1))
                .filter(|&p| sample.is_char_boundary(p))
                .collect();
            cuts.sort_unstable();
            cuts.dedup();
            let mut chunks = Vec::new();
            let mut prev = 0;
            for c in cuts {
                if c > prev {
                    chunks.push(&sample[prev..c]);
                    prev = c;
                }
            }
            if prev < sample.len() {
                chunks.push(&sample[prev..]);
            }
            let streamed = collect_deltas(enable_thinking, &chunks);
            prop_assert_eq!(streamed, ref_res);
        }
    }

    #[test]
    fn stop_sequence_filter_handles_multibyte_utf8_without_panic() {
        let mut filter = StopSequenceFilter::new(vec!["。".to_owned(), "✅完成".to_owned()]);
        let mut out = String::new();
        for ch in ["Hello", " world", "!", "测试", "。", "ignored"] {
            let (emitted, stopped) = filter.push(ch);
            out.push_str(&emitted);
            if stopped {
                break;
            }
        }
        assert_eq!(out, "Hello world!测试");
    }
}
