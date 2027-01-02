//! Shared test helpers, synthetic checkpoint builders, audio/DSP fixtures, duplex action
//! extractors, and Metal/GPU harnesses for `tensa-fish-realtime` integration tests.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::unwrap_used
)]

pub mod audio;
pub mod ckpt;
pub mod duplex;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod gpu;
#[cfg(target_os = "macos")]
pub mod metal;

use tensa_fish_realtime::{
    atd::TurnToken,
    duplex::SentenceChunker,
    thinker::{ParsedToolCall, ThinkerStreamEvent, ThinkerStreamParser},
};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub fn probs_with(entries: &[(TurnToken, f32)]) -> [f32; 8] {
    let mut p = [0.0_f32; 8];
    for &(tok, val) in entries {
        p[tok.index()] = val;
    }
    p
}

pub fn absorb_parser_events(
    events: Vec<ThinkerStreamEvent>,
    thinking: &mut String,
    speak: &mut String,
    tools: &mut Vec<ParsedToolCall>,
) {
    for ev in events {
        match ev {
            ThinkerStreamEvent::ThinkingDelta(s) => thinking.push_str(&s),
            ThinkerStreamEvent::SpeakDelta(s) => speak.push_str(&s),
            ThinkerStreamEvent::ToolCall(tc) => tools.push(tc),
        }
    }
}

pub fn collect_parsed_chunks(
    start_in_thinking: bool,
    chunks: &[&str],
) -> (String, String, Vec<ParsedToolCall>) {
    let mut parser = ThinkerStreamParser::new_with_thinking(start_in_thinking);
    let mut thinking = String::new();
    let mut speak = String::new();
    let mut tools = Vec::new();
    for &ch in chunks {
        absorb_parser_events(parser.push(ch), &mut thinking, &mut speak, &mut tools);
    }
    absorb_parser_events(parser.finish(), &mut thinking, &mut speak, &mut tools);
    (thinking, speak, tools)
}

pub fn collect_parser_chunked(
    input: &str,
    start_in_thinking: bool,
    char_step: usize,
) -> (String, String, Vec<ParsedToolCall>) {
    let mut parser = ThinkerStreamParser::new_with_thinking(start_in_thinking);
    let mut thinking = String::new();
    let mut speak = String::new();
    let mut tools = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut idx = 0_usize;
    while idx < chars.len() {
        let end = (idx + char_step).min(chars.len());
        let piece: String = chars[idx..end].iter().collect();
        absorb_parser_events(parser.push(&piece), &mut thinking, &mut speak, &mut tools);
        idx = end;
    }
    absorb_parser_events(parser.finish(), &mut thinking, &mut speak, &mut tools);
    (thinking, speak, tools)
}

pub fn assert_parser_step_invariance(
    payload: &str,
    start_in_thinking: bool,
    steps: &[usize],
) -> (String, String, Vec<ParsedToolCall>) {
    let single = collect_parser_chunked(payload, start_in_thinking, payload.chars().count().max(1));
    for &step in steps {
        let chunked = collect_parser_chunked(payload, start_in_thinking, step);
        assert_eq!(
            chunked, single,
            "parser diverged from single-shot at char_step={step}"
        );
    }
    single
}

pub fn run_chunker_stepped(input: &str, step: usize) -> Vec<String> {
    let mut chunker = SentenceChunker::default();
    let mut out = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let end = (i + step).min(chars.len());
        let piece: String = chars[i..end].iter().collect();
        out.extend(chunker.push(&piece));
        i = end;
    }
    if let Some(tail) = chunker.flush() {
        out.push(tail);
    }
    out
}
