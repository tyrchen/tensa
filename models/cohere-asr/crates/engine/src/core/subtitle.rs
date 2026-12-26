//! SRT and WebVTT subtitle formatting from word-level timestamps.

use std::fmt::Write as _;

use crate::core::types::WordTimestamp;

/// Groups timed words into readable caption cues (`max_chars` per cue, breaking at pauses >=
/// `pause_s`).
fn group_cues(
    words: &[WordTimestamp],
    no_space: bool,
    max_chars: usize,
    pause_s: f64,
) -> Vec<(f64, f64, String)> {
    if words.is_empty() {
        return Vec::new();
    }
    let mut cues = Vec::new();
    let mut cur_start = words[0].start;
    let mut cur_end = words[0].end;
    let mut cur_text = words[0].text.clone();

    for w in words.iter().skip(1) {
        let gap = (w.start - cur_end).max(0.0);
        let sep = if no_space { "" } else { " " };
        let next_len = cur_text.chars().count() + sep.len() + w.text.chars().count();
        let ends_sentence = cur_text.ends_with(['.', '?', '!', '。', '？', '！']);

        if gap >= pause_s || next_len > max_chars || ends_sentence {
            cues.push((cur_start, cur_end, cur_text));
            cur_start = w.start;
            cur_end = w.end;
            cur_text = w.text.clone();
        } else {
            cur_text.push_str(sep);
            cur_text.push_str(&w.text);
            cur_end = w.end;
        }
    }
    cues.push((cur_start, cur_end, cur_text));
    cues
}

fn fmt_time(secs: f64, comma: bool) -> String {
    let ms_total = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = ms_total % 1000;
    let s_total = ms_total / 1000;
    let s = s_total % 60;
    let m = (s_total / 60) % 60;
    let h = s_total / 3600;
    let sep = if comma { ',' } else { '.' };
    format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
}

/// Formats timed words as SubRip (`.srt`).
#[must_use]
pub fn format_srt(words: &[WordTimestamp], no_space: bool) -> String {
    let max_chars = if no_space { 22 } else { 48 };
    let cues = group_cues(words, no_space, max_chars, 0.7);
    let mut out = String::new();
    for (idx, (start, end, text)) in cues.into_iter().enumerate() {
        let _ = writeln!(
            out,
            "{}\n{} --> {}\n{}\n",
            idx + 1,
            fmt_time(start, true),
            fmt_time(end, true),
            text
        );
    }
    out
}

/// Formats timed words as WebVTT (`.vtt`).
#[must_use]
pub fn format_vtt(words: &[WordTimestamp], no_space: bool) -> String {
    let max_chars = if no_space { 22 } else { 48 };
    let cues = group_cues(words, no_space, max_chars, 0.7);
    let mut out = String::from("WEBVTT\n\n");
    for (start, end, text) in cues {
        let _ = writeln!(
            out,
            "{} --> {}\n{}\n",
            fmt_time(start, false),
            fmt_time(end, false),
            text
        );
    }
    out
}
