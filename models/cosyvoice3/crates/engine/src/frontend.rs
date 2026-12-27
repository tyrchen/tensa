//! Deterministic `winnow`-based protected text frontend, Chinese/English numeric normalizer,
//! and strict `<|endofprompt|>` template builder for Fun-CosyVoice 3.0 (`clade:DES-526` §5).
//!
//! Specifically addresses the empirical failures recorded in `clade:RES-48` when running without
//! `CosyVoice-ttsfrd` (such as `"5.5 米"` misread as `"五五米"` and `"5.5 metres"` misread as
//! `"five half"`), while preserving `[pinyin]` / `[CMU]` pronunciation inpainting spans and
//! control tags verbatim.
#![forbid(unsafe_code)]

use unicode_normalization::UnicodeNormalization as _;
use winnow::{
    Parser,
    error::ContextError,
    token::{literal, take_till, take_while},
};

use crate::error::{CosyVoice3Error, Result};

/// Maximum UTF-8 byte length for synthesis input text (`16 KiB`).
pub const MAX_TEXT_BYTES: usize = 16 * 1024;
/// Maximum UTF-8 byte length for style/dialect instruction text (`512` bytes).
pub const MAX_INSTRUCT_BYTES: usize = 512;
/// Reserved Qwen2 prompt-boundary marker that external callers may never inject verbatim.
pub const ENDOFPROMPT_MARKER: &str = "<|endofprompt|>";
/// Default system prefix expected by `Fun-CosyVoice3-0.5B-2512`.
pub const DEFAULT_SYSTEM_PREFIX: &str = "You are a helpful assistant.";

/// Validated synthesis text newtype (`1..=MAX_TEXT_BYTES`, no `<|endofprompt|>` injection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedText(String);

impl ValidatedText {
    /// Validates and constructs a [`ValidatedText`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] if empty, over [`MAX_TEXT_BYTES`], containing NUL,
    /// or attempting to inject `<|endofprompt|>`.
    pub fn new(raw: impl AsRef<str>) -> Result<Self> {
        let s = raw.as_ref().trim();
        if s.is_empty() {
            return Err(CosyVoice3Error::validation("text", "must not be empty"));
        }
        if s.len() > MAX_TEXT_BYTES {
            return Err(CosyVoice3Error::validation(
                "text",
                format!("exceeds {MAX_TEXT_BYTES} byte limit ({} bytes)", s.len()),
            ));
        }
        if s.contains('\0') {
            return Err(CosyVoice3Error::validation(
                "text",
                "must not contain NUL bytes",
            ));
        }
        if s.contains(ENDOFPROMPT_MARKER) {
            return Err(CosyVoice3Error::validation(
                "text",
                "raw <|endofprompt|> control token injection is forbidden",
            ));
        }
        Ok(Self(s.to_owned()))
    }

    /// Borrows the validated text slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated style/dialect instruction newtype (`1..=MAX_INSTRUCT_BYTES`, no control injection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedInstruct(String);

impl ValidatedInstruct {
    /// Validates and constructs a [`ValidatedInstruct`].
    ///
    /// # Errors
    ///
    /// Returns [`CosyVoice3Error::Validation`] on empty, oversized, NUL, or marker injection.
    pub fn new(raw: impl AsRef<str>) -> Result<Self> {
        let s = raw.as_ref().trim();
        if s.is_empty() {
            return Err(CosyVoice3Error::validation("instruct", "must not be empty"));
        }
        if s.len() > MAX_INSTRUCT_BYTES {
            return Err(CosyVoice3Error::validation(
                "instruct",
                format!(
                    "exceeds {MAX_INSTRUCT_BYTES} byte limit ({} bytes)",
                    s.len()
                ),
            ));
        }
        if s.contains('\0') {
            return Err(CosyVoice3Error::validation(
                "instruct",
                "must not contain NUL bytes",
            ));
        }
        if s.contains(ENDOFPROMPT_MARKER) {
            return Err(CosyVoice3Error::validation(
                "instruct",
                "raw <|endofprompt|> control token injection is forbidden",
            ));
        }
        Ok(Self(s.to_owned()))
    }

    /// Borrows the validated instruction string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Strongly-typed Fun-CosyVoice 3.0 prompt template ensuring `<|endofprompt|>` appears in the
/// exact canonical position required by `CosyVoice3LM`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PromptTemplate {
    /// Zero-shot voice cloning with reference transcript (`prompt_text`).
    ZeroShot {
        /// Transcript corresponding to the reference audio prompt.
        prompt_text: ValidatedText,
    },
    /// Cross-lingual voice cloning without reference transcript.
    CrossLingual,
    /// Instruction-steered synthesis (dialect, emotion, pace, style).
    Instruct {
        /// Natural-language instruction (e.g. `"请用四川话表达。"`).
        instruction: ValidatedInstruct,
    },
}

impl PromptTemplate {
    /// Renders the exact prompt prefix containing `<|endofprompt|>` (token ID `151646`).
    #[must_use]
    pub fn render_prompt_prefix(&self) -> String {
        match self {
            Self::ZeroShot { prompt_text } => {
                let norm = normalize_text(prompt_text.as_str());
                format!("{DEFAULT_SYSTEM_PREFIX}{ENDOFPROMPT_MARKER}{norm}")
            }
            Self::CrossLingual => format!("{DEFAULT_SYSTEM_PREFIX}{ENDOFPROMPT_MARKER}"),
            Self::Instruct { instruction } => {
                format!(
                    "{DEFAULT_SYSTEM_PREFIX} {}{ENDOFPROMPT_MARKER}",
                    instruction.as_str()
                )
            }
        }
    }
}

/// Segment emitted by the `winnow` protection lexer.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment<'a> {
    /// Protected `[pinyin]`, `[CMU]`, `[breath]`, `[laughter]`, or `<strong>...</strong>` span.
    Protected(&'a str),
    /// Plain prose subject to deterministic normalization.
    Plain(&'a str),
}

fn parse_bracket_tag<'a>(input: &mut &'a str) -> winnow::Result<&'a str, ContextError> {
    (
        literal("["),
        take_while(1..=24, |c: char| {
            c.is_alphanumeric() || c == '_' || c == '/' || c == '-'
        }),
        literal("]"),
    )
        .take()
        .parse_next(input)
}

fn parse_strong_tag<'a>(input: &mut &'a str) -> winnow::Result<&'a str, ContextError> {
    (
        literal("<strong>"),
        take_till(1.., '<'),
        literal("</strong>"),
    )
        .take()
        .parse_next(input)
}

fn parse_laughter_tag<'a>(input: &mut &'a str) -> winnow::Result<&'a str, ContextError> {
    (
        literal("<laughter>"),
        take_till(1.., '<'),
        literal("</laughter>"),
    )
        .take()
        .parse_next(input)
}

fn parse_inline_xml_tag<'a>(input: &mut &'a str) -> winnow::Result<&'a str, ContextError> {
    if input.starts_with("<strong>") {
        parse_strong_tag.parse_next(input)
    } else {
        parse_laughter_tag.parse_next(input)
    }
}

fn lex_segments(input: &str) -> Vec<Segment<'_>> {
    let mut out = Vec::new();
    let mut plain_start = 0usize;
    let mut cursor = 0usize;

    while cursor < input.len() {
        let rest = &input[cursor..];
        let mut try_str = rest;
        if rest.starts_with('[')
            && let Ok(tag) = parse_bracket_tag.parse_next(&mut try_str)
        {
            if cursor > plain_start {
                out.push(Segment::Plain(&input[plain_start..cursor]));
            }
            out.push(Segment::Protected(tag));
            cursor += tag.len();
            plain_start = cursor;
            continue;
        }
        let mut try_xml = rest;
        if (rest.starts_with("<strong>") || rest.starts_with("<laughter>"))
            && let Ok(tag) = parse_inline_xml_tag.parse_next(&mut try_xml)
        {
            if cursor > plain_start {
                out.push(Segment::Plain(&input[plain_start..cursor]));
            }
            out.push(Segment::Protected(tag));
            cursor += tag.len();
            plain_start = cursor;
            continue;
        }
        let ch_len = rest.chars().next().map_or(1, char::len_utf8);
        cursor += ch_len;
    }
    if plain_start < input.len() {
        out.push(Segment::Plain(&input[plain_start..]));
    }
    out
}

/// Normalizes plain text while keeping `[pinyin]` / `[CMU]` / control tags untouched.
///
/// Uses surrounding script context (CJK vs Latin) so Chinese decimals (`5.5 米` -> `五点五米`)
/// and English decimals (`5.5 metres` -> `five point five metres`) are always spoken accurately.
#[must_use]
pub fn normalize_text(raw: &str) -> String {
    normalize_streaming_chunk(raw, true, true)
}

/// Normalizes a streaming text span while optionally preserving boundary whitespace so word
/// separation across consecutive streaming deltas matches single-shot [`normalize_text`].
#[must_use]
pub fn normalize_streaming_chunk(raw: &str, trim_leading: bool, trim_trailing: bool) -> String {
    let nfc: String = raw.nfc().collect();
    let mut out = String::with_capacity(nfc.len() + 32);
    for seg in lex_segments(&nfc) {
        match seg {
            Segment::Protected(tag) => out.push_str(tag),
            Segment::Plain(text) => out.push_str(&normalize_plain_segment(text)),
        }
    }
    let slice = match (trim_leading, trim_trailing) {
        (true, true) => out.trim(),
        (true, false) => out.trim_start(),
        (false, true) => out.trim_end(),
        (false, false) => out.as_str(),
    };
    // Collapse repeated spaces while keeping single ASCII spaces intact.
    let mut collapsed = String::with_capacity(slice.len());
    let mut prev_space = false;
    for ch in slice.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    collapsed
}

/// Parses and splits a validated text into sentence-sized chunks suitable for streaming or long
/// utterances without breaking inside `[...]` or `<strong>...</strong>` protected tags.
#[must_use]
pub fn split_sentences(normalized: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(16);
    let mut chunks = Vec::new();
    let mut cur = String::new();

    for seg in lex_segments(normalized) {
        match seg {
            Segment::Protected(tag) => {
                cur.push_str(tag);
            }
            Segment::Plain(text) => {
                for ch in text.chars() {
                    cur.push(ch);
                    let is_hard_break = matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n')
                        || (ch == '.' && !cur.ends_with(".."));
                    let is_soft_break = matches!(ch, '，' | '；' | ';' | ',')
                        && cur.chars().count() >= max_chars / 2;
                    if is_hard_break || is_soft_break || cur.chars().count() >= max_chars {
                        let trimmed = cur.trim();
                        if !trimmed.is_empty() {
                            chunks.push(trimmed.to_owned());
                        }
                        cur.clear();
                    }
                }
            }
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        chunks.push(tail.to_owned());
    }
    chunks
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x3000..=0x303F | 0xFF00..=0xFFEF
    )
}

fn dominant_cjk(text: &str) -> bool {
    let cjk = text.chars().filter(|&c| is_cjk(c)).count();
    let latin = text.chars().filter(|c| c.is_ascii_alphabetic()).count();
    cjk > 0 && cjk * 2 >= latin
}

fn local_context_is_cjk(text: &str, byte_start: usize, byte_end: usize, default_cjk: bool) -> bool {
    let prev = text[..byte_start]
        .chars()
        .rev()
        .find(|c| !c.is_whitespace() && !c.is_ascii_punctuation());
    let next = text[byte_end..]
        .chars()
        .find(|c| !c.is_whitespace() && !c.is_ascii_punctuation());
    match (prev, next) {
        (Some(p), _) if is_cjk(p) => true,
        (_, Some(n)) if is_cjk(n) => true,
        (Some(p), _) if p.is_ascii_alphabetic() => false,
        (_, Some(n)) if n.is_ascii_alphabetic() => false,
        _ => default_cjk,
    }
}

fn normalize_plain_segment(text: &str) -> String {
    let default_cjk = dominant_cjk(text);
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 32);
    let mut i = 0usize;

    while i < text.len() {
        let ch = text[i..].chars().next().unwrap_or(' ');
        // Match signed/unsigned numbers, decimals, and optional trailing '%'
        if ch.is_ascii_digit()
            || (ch == '-'
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit()
                && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric()))
        {
            let start = i;
            let negative = ch == '-';
            if negative {
                i += 1;
            }
            let int_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let int_part = &text[int_start..i];
            let mut frac_part: Option<&str> = None;
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                let f_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                frac_part = Some(&text[f_start..i]);
            }
            let is_percent = i < bytes.len() && bytes[i] == b'%';
            if is_percent {
                i += 1;
            }
            let use_cjk = local_context_is_cjk(text, start, i, default_cjk);
            let next_str = &text[i..];

            if use_cjk {
                let is_year = !negative
                    && frac_part.is_none()
                    && !is_percent
                    && int_part.len() == 4
                    && next_str.trim_start().starts_with('年');
                let spoken = if is_year {
                    zh_digits_literal(int_part)
                } else {
                    zh_number(negative, int_part, frac_part, is_percent)
                };
                out.push_str(&spoken);
            } else {
                let is_year = !negative
                    && frac_part.is_none()
                    && !is_percent
                    && int_part.len() == 4
                    && int_part
                        .parse::<u32>()
                        .is_ok_and(|y| (1100..=2099).contains(&y))
                    && looks_like_en_year_context(&text[..start], next_str);
                let spoken = if is_year {
                    en_year(int_part)
                } else {
                    en_number(negative, int_part, frac_part, is_percent)
                };
                if out
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_ascii_alphanumeric())
                {
                    out.push(' ');
                }
                out.push_str(&spoken);
                if next_str
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric())
                {
                    out.push(' ');
                }
            }
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn looks_like_en_year_context(before: &str, after: &str) -> bool {
    let prev_word = before
        .split_whitespace()
        .last()
        .map(str::to_ascii_lowercase);
    if matches!(
        prev_word.as_deref(),
        Some("in" | "around" | "circa" | "since" | "until" | "year" | "by" | "from" | "to")
    ) {
        return true;
    }
    let next_trimmed = after.trim_start();
    next_trimmed.starts_with(',') || next_trimmed.starts_with('.') || next_trimmed.is_empty()
}

fn zh_digit(b: u8) -> &'static str {
    match b {
        b'0' => "零",
        b'1' => "一",
        b'2' => "二",
        b'3' => "三",
        b'4' => "四",
        b'5' => "五",
        b'6' => "六",
        b'7' => "七",
        b'8' => "八",
        b'9' => "九",
        _ => "",
    }
}

fn zh_digits_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        out.push_str(zh_digit(b));
    }
    out
}

fn zh_u64(n: u64) -> String {
    if n == 0 {
        return "零".to_owned();
    }
    if n >= 100_000_000 {
        let yi = n / 100_000_000;
        let rem = n % 100_000_000;
        let mut s = format!("{}亿", zh_u64(yi));
        if rem > 0 {
            if rem < 10_000_000 {
                s.push('零');
            }
            s.push_str(&zh_u64(rem));
        }
        return s;
    }
    if n >= 10_000 {
        let wan = n / 10_000;
        let rem = n % 10_000;
        let mut s = format!("{}万", zh_u64(wan));
        if rem > 0 {
            if rem < 1_000 {
                s.push('零');
            }
            s.push_str(&zh_u64(rem));
        }
        return s;
    }
    let units = ["", "十", "百", "千"];
    let digits = [(n / 1000) % 10, (n / 100) % 10, (n / 10) % 10, n % 10];
    let mut out = String::new();
    let mut zero_pending = false;
    for (idx, &d) in digits.iter().enumerate() {
        let unit_idx = 3 - idx;
        if d == 0 {
            if !out.is_empty() {
                zero_pending = true;
            }
        } else {
            if zero_pending {
                out.push('零');
                zero_pending = false;
            }
            if !(d == 1 && unit_idx == 1 && out.is_empty()) {
                out.push_str(zh_digit(b'0' + d as u8));
            }
            out.push_str(units[unit_idx]);
        }
    }
    out
}

fn zh_number(negative: bool, int_part: &str, frac_part: Option<&str>, is_percent: bool) -> String {
    let mut core = String::new();
    if let Ok(v) = int_part.parse::<u64>() {
        core.push_str(&zh_u64(v));
    } else {
        core.push_str(&zh_digits_literal(int_part));
    }
    if let Some(frac) = frac_part {
        core.push('点');
        core.push_str(&zh_digits_literal(frac));
    }
    let prefix = if negative { "负" } else { "" };
    if is_percent {
        format!("{prefix}百分之{core}")
    } else {
        format!("{prefix}{core}")
    }
}

fn en_digit_word(b: u8) -> &'static str {
    match b {
        b'0' => "zero",
        b'1' => "one",
        b'2' => "two",
        b'3' => "three",
        b'4' => "four",
        b'5' => "five",
        b'6' => "six",
        b'7' => "seven",
        b'8' => "eight",
        b'9' => "nine",
        _ => "",
    }
}

fn en_under_1000(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    let mut parts = Vec::new();
    let h = n / 100;
    let rem = n % 100;
    if h > 0 {
        parts.push(format!("{} hundred", ONES[h as usize]));
    }
    if rem > 0 || parts.is_empty() {
        if rem < 20 {
            parts.push(ONES[rem as usize].to_owned());
        } else {
            let t = rem / 10;
            let o = rem % 10;
            if o == 0 {
                parts.push(TENS[t as usize].to_owned());
            } else {
                parts.push(format!("{} {}", TENS[t as usize], ONES[o as usize]));
            }
        }
    }
    parts.join(" ")
}

fn en_u64(mut n: u64) -> String {
    if n == 0 {
        return "zero".to_owned();
    }
    let scales = [
        "",
        "thousand",
        "million",
        "billion",
        "trillion",
        "quadrillion",
        "quintillion",
    ];
    let mut groups = Vec::new();
    let mut idx = 0usize;
    while n > 0 && idx < scales.len() {
        let g = n % 1000;
        if g > 0 {
            let mut s = en_under_1000(g);
            if !scales[idx].is_empty() {
                s.push(' ');
                s.push_str(scales[idx]);
            }
            groups.push(s);
        }
        n /= 1000;
        idx += 1;
    }
    groups.reverse();
    groups.join(" ")
}

fn en_year(int_part: &str) -> String {
    let Ok(y) = int_part.parse::<u64>() else {
        return int_part.to_owned();
    };
    if (2000..=2009).contains(&y) {
        return en_u64(y);
    }
    let hi = y / 100;
    let lo = y % 100;
    if lo == 0 {
        format!("{} hundred", en_under_1000(hi))
    } else if lo < 10 {
        format!("{} oh {}", en_under_1000(hi), en_under_1000(lo))
    } else {
        format!("{} {}", en_under_1000(hi), en_under_1000(lo))
    }
}

fn en_number(negative: bool, int_part: &str, frac_part: Option<&str>, is_percent: bool) -> String {
    let mut parts = Vec::new();
    if negative {
        parts.push("minus".to_owned());
    }
    if let Ok(v) = int_part.parse::<u64>() {
        parts.push(en_u64(v));
    } else {
        for b in int_part.bytes() {
            parts.push(en_digit_word(b).to_owned());
        }
    }
    if let Some(frac) = frac_part {
        parts.push("point".to_owned());
        for b in frac.bytes() {
            parts.push(en_digit_word(b).to_owned());
        }
    }
    if is_percent {
        parts.push("percent".to_owned());
    }
    parts.join(" ")
}

/// Splits an accumulated streaming text buffer into `(stable_prefix, pending_tail)` so incremental
/// normalization never depends on arbitrary transport chunk boundaries.
///
/// Specifically:
/// - Unclosed protected tags (`[...` or `<strong>...`) stay in `pending_tail`.
/// - Trailing numeric/decimal/percentage spans (`"5."`, `"5.5"`, `"5.5 "` awaiting unit
///   disambiguation such as `"metres"` vs `"米"`) and trailing partial ASCII words stay in
///   `pending_tail` until a safe delimiter arrives or the session drains.
/// - Significant word-boundary whitespace is preserved verbatim (never stripped by per-delta
///   `trim()`).
#[must_use]
pub fn split_stable_streaming_prefix(buf: &str) -> (&str, &str) {
    if buf.is_empty() {
        return ("", "");
    }

    // Track protected spans and safe flush boundaries.
    let bytes = buf.as_bytes();
    let mut i = 0usize;
    let mut last_safe = 0usize;
    let mut prev_was_numeric_context = false;

    while i < bytes.len() {
        let rest = &buf[i..];

        // 1. Protected `[...]` tag: if closed, advance past it; if unclosed, stop before `[`.
        if let Some(inner) = rest.strip_prefix('[') {
            let mut try_s = rest;
            if let Ok(tag) = parse_bracket_tag.parse_next(&mut try_s) {
                i += tag.len();
                last_safe = i;
                prev_was_numeric_context = false;
                continue;
            }
            // Could be an incomplete `[pinyin...` tag at the tail if there is no `]` ahead and
            // all remaining chars are valid tag chars (up to 24 bytes).
            if inner.len() <= 24
                && !inner.contains(']')
                && inner
                    .chars()
                    .all(|c| c.is_alphanumeric() || c == '_' || c == '/' || c == '-')
            {
                break;
            }
        }

        // 2. Protected `<strong>...</strong>` / `<laughter>...</laughter>` tag: keep unclosed tail
        //    buffered.
        if rest.starts_with('<') {
            let mut try_xml = rest;
            if let Ok(tag) = parse_inline_xml_tag.parse_next(&mut try_xml) {
                i += tag.len();
                last_safe = i;
                prev_was_numeric_context = false;
                continue;
            }
            if "<strong>".starts_with(rest)
                || (rest.starts_with("<strong>") && !rest.contains("</strong>"))
                || "<laughter>".starts_with(rest)
                || (rest.starts_with("<laughter>") && !rest.contains("</laughter>"))
            {
                break;
            }
        }

        let Some(ch) = rest.chars().next() else {
            break;
        };
        let next_i = i + ch.len_utf8();

        if ch.is_ascii_digit() || matches!(ch, '+' | '-' | '%') {
            prev_was_numeric_context = true;
            i = next_i;
            continue;
        }
        if matches!(ch, '.' | ',' | ':' | '/') && prev_was_numeric_context {
            // Could be decimal `"5."`, thousands separator `"1,000"`, time `"12:30"`, or fraction
            // `"3/4"` — stay in numeric context until a clear non-numeric delimiter appears.
            i = next_i;
            continue;
        }
        if ch.is_whitespace() {
            // Whitespace after a bare number (e.g. `"5.5 "`) may be followed by `"metres"` or
            // `"米"`, which determines EN vs ZH normalization; defer splitting until the following
            // word/unit or sentence punctuation completes.
            if !prev_was_numeric_context {
                last_safe = next_i;
            }
            i = next_i;
            continue;
        }
        if matches!(
            ch,
            '。' | '！' | '？' | '；' | '，' | '、' | '：' | '!' | '?' | ';'
        ) {
            prev_was_numeric_context = false;
            last_safe = next_i;
            i = next_i;
            continue;
        }
        if ch == '.' || ch == ',' {
            // Non-numeric punctuation: flush only when not at the very end without trailing space
            // (so `"Mr."` or abbreviations flush on following space, while `"hello."` flushes once
            // followed by whitespace or on drain).
            prev_was_numeric_context = false;
            i = next_i;
            continue;
        }
        if ch.is_ascii_alphabetic() {
            // Keep building the current ASCII word (including a unit word after `"5.5 "`) until
            // whitespace or sentence punctuation closes it.
            prev_was_numeric_context = false;
            i = next_i;
            continue;
        }
        // CJK / other non-ASCII prose character: flush after completing any unit following a
        // number, or immediately if not preceded by an incomplete numeric span.
        prev_was_numeric_context = false;
        last_safe = next_i;
        i = next_i;
    }

    (&buf[..last_safe], &buf[last_safe..])
}
