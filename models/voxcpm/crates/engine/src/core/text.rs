//! Bilingual text normalization and punctuation-aware chunking for natural long-form synthesis.

/// Common English abbreviations that end with `.` and must not trigger sentence splits.
const ABBREVIATIONS: &[&str] = &[
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.",
    "no.", "fig.", "vol.", "inc.", "ltd.", "co.", "approx.", "est.", "jan.", "feb.", "mar.",
    "apr.", "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
];

/// Normalize raw input text before tokenization and chunking to improve prosody and prevent
/// awkward pauses or mispronunciations on Markdown, symbols, and stray whitespace.
///
/// Matches key cleanup steps from OpenBMB's `TextNormalizer` without pulling heavy external
/// Python/FST dependencies:
/// - Strips Markdown code fences, inline backticks, headings, image tags, link URLs, and bullet
///   markers while keeping the spoken text.
/// - Normalizes newlines, tabs, curly quotes, ellipses, dashes, and common math/unit symbols.
/// - Removes stray spaces around CJK characters while preserving spaces between ASCII words.
#[must_use]
pub fn normalize_text(raw: &str) -> String {
    let mut text = strip_markdown(raw);

    let has_cjk = text.chars().any(is_cjk);

    // Normalize common punctuation & symbols that otherwise cause unnatural pauses or stumbles.
    text = text
        .replace('\r', "\n")
        .replace('\t', " ")
        .replace("……", "，")
        .replace("...", if has_cjk { "，" } else { ", " })
        .replace("——", if has_cjk { "，" } else { ", " })
        .replace('—', if has_cjk { "，" } else { ", " });

    if has_cjk {
        // Normalize corner/bracket quotes into standard Chinese curly quotes `“...”` so
        // VoxCPM2 preserves natural emphasis and phrasing boundaries around quoted terms.
        text = text
            .replace(['「', '『', '【'], "“")
            .replace(['」', '』', '】'], "”")
            .replace('²', "平方")
            .replace('³', "立方")
            .replace('√', "根号")
            .replace('≈', "约等于")
            .replace('=', "等于");
        text = verbalize_cjk_percentages(&text);
    } else {
        text = text
            .replace(['“', '”', '「', '」', '『', '』'], "\"")
            .replace(['‘', '’'], "'")
            .replace(['【', '】'], " ");
    }

    // Verbalize standalone dot-prefixed technical identifiers (e.g. `.git`, `.env`) while
    // leaving decimals (`1.2`), versions (`v2.0`), and domains (`example.com`) untouched.
    text = verbalize_dotfiles(&text);

    // Preserve paragraph breaks as natural sentence boundaries if a line doesn't end with
    // terminal punctuation, otherwise collapse newlines to spaces.
    let mut joined = String::with_capacity(text.len());
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            let ends_punc = joined.chars().last().is_some_and(|c| {
                is_sentence_delim_char(c) || is_clause_delim(c) || is_closing_wrapper(c)
            });
            if !ends_punc {
                joined.push(if has_cjk { '。' } else { '.' });
            }
            if !has_cjk || needs_space_between(&joined, trimmed) {
                joined.push(' ');
            }
        }
        joined.push_str(trimmed);
    }

    let collapsed = collapse_spaces(&joined);
    if has_cjk {
        let spaced = remove_cjk_adjacent_spaces(&collapsed);
        pad_cjk_quoted_phrases(&spaced)
    } else {
        collapsed
    }
}

/// Strip Markdown syntax while retaining readable prose.
fn strip_markdown(input: &str) -> String {
    // 1. Remove fenced code blocks ```...```
    let mut without_fences = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("```") {
        without_fences.push_str(&rest[..start]);
        let after_open = &rest[start + 3..];
        if let Some(end) = after_open.find("```") {
            rest = &after_open[end + 3..];
        } else {
            rest = "";
            break;
        }
    }
    without_fences.push_str(rest);

    // 2. Process line-level headings and unordered list markers.
    let mut lines_out = String::with_capacity(without_fences.len());
    for (idx, line) in without_fences.lines().enumerate() {
        if idx > 0 {
            lines_out.push('\n');
        }
        let mut s = line.trim_start();
        // Strip heading prefixes (#, ##, ...)
        if s.starts_with('#') {
            let trimmed_hashes = s.trim_start_matches('#');
            if trimmed_hashes.starts_with(' ') || trimmed_hashes.is_empty() {
                s = trimmed_hashes.trim_start();
            }
        }
        // Strip list markers (- , * )
        if let Some(after) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
            s = after;
        }
        lines_out.push_str(s);
    }

    // 3. Strip Markdown images ![alt](url) -> "" and links [label](url) -> label.
    let mut out = String::with_capacity(lines_out.len());
    let bytes = lines_out.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Image: ![alt](url)
        if bytes[i] == b'!'
            && bytes.get(i + 1) == Some(&b'[')
            && let Some(close_b) = lines_out[i + 2..].find(']')
        {
            let after_b = i + 2 + close_b + 1;
            if bytes.get(after_b) == Some(&b'(')
                && let Some(close_p) = lines_out[after_b + 1..].find(')')
            {
                i = after_b + 1 + close_p + 1;
                continue;
            }
        }
        // Link: [label](url) -> label
        if bytes[i] == b'['
            && let Some(close_b) = lines_out[i + 1..].find(']')
        {
            let label = &lines_out[i + 1..i + 1 + close_b];
            let after_b = i + 1 + close_b + 1;
            if bytes.get(after_b) == Some(&b'(')
                && let Some(close_p) = lines_out[after_b + 1..].find(')')
            {
                out.push_str(label);
                i = after_b + 1 + close_p + 1;
                continue;
            }
        }
        // Inline backtick `code` -> keep inner text (useful for technical identifiers)
        if bytes[i] == b'`' {
            i += 1;
            continue;
        }
        // Bold / italic markers ** / __
        if (bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'*'))
            || (bytes[i] == b'_' && bytes.get(i + 1) == Some(&b'_'))
        {
            i += 2;
            continue;
        }
        if let Some(ch) = lines_out[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Convert `<digits>%` (including decimals like `99.5%`) to `百分之<digits>` in CJK text.
fn verbalize_cjk_percentages(text: &str) -> String {
    if !text.contains('%') {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            let mut j = i;
            while j < chars.len() && (chars[j].is_ascii_digit() || chars[j] == '.') {
                j += 1;
            }
            if j < chars.len() && chars[j] == '%' && j > start {
                out.push_str("百分之");
                for &c in &chars[start..j] {
                    out.push(c);
                }
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Verbalize standalone dot-prefixed technical identifiers (e.g. `.git`, `.env`, `.gitignore`)
/// into `dot <name>` with clean word spacing, while keeping decimals (`1.2`), versions (`v2.0`),
/// and domains (`example.com`) untouched.
fn verbalize_dotfiles(text: &str) -> String {
    if !text.contains('.') {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '.' {
            let prev_is_ident = i
                .checked_sub(1)
                .and_then(|p| chars.get(p).copied())
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '/');
            if !prev_is_ident {
                let mut j = i + 1;
                while j < chars.len() && (chars[j].is_ascii_alphabetic() || chars[j] == '_') {
                    j += 1;
                }
                if j >= i + 3 {
                    if !out.is_empty()
                        && !out.ends_with(|c: char| c.is_whitespace() || is_opening_wrapper(c))
                    {
                        out.push(' ');
                    }
                    out.push_str("dot ");
                    for &c in &chars[i + 1..j] {
                        out.push(c);
                    }
                    if chars
                        .get(j)
                        .is_some_and(|&c| is_cjk(c) || c.is_ascii_alphanumeric())
                    {
                        out.push(' ');
                    }
                    i = j;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn is_opening_wrapper(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '“' | '‘' | '「' | '『' | '(' | '（')
}

/// Remove stray spaces between CJK characters (and between CJK and CJK punctuation), while
/// preserving spaces around ASCII/English words so BPE tokenization of bilingual technical terms
/// (`一个 Markdown 文件`, `点 git`, `每个 agent 开工时`) remains clean and accurate.
fn remove_cjk_adjacent_spaces(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == ' ' {
            let prev = idx.checked_sub(1).and_then(|p| chars.get(p).copied());
            let next = chars.get(idx + 1).copied();
            let keep = match (prev, next) {
                (Some(a), Some(b)) if a.is_ascii_alphanumeric() && b.is_ascii_alphanumeric() => {
                    true
                }
                (Some(a), Some(b))
                    if is_ascii_word_boundary_punc(a) && b.is_ascii_alphanumeric() =>
                {
                    true
                }
                (Some(a), Some(b))
                    if (is_cjk(a) && b.is_ascii_alphanumeric())
                        || (a.is_ascii_alphanumeric() && is_cjk(b)) =>
                {
                    true
                }
                _ => false,
            };
            if keep {
                out.push(' ');
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Add subtle prosodic boundaries around Chinese quoted phrases (`“...”`) when they sit directly
/// adjacent to CJK words without punctuation, preventing TTS from running quoted terms together
/// with surrounding words (e.g. `「往仓库里写」成了` -> `“往仓库里写”，成了`, `好几个「最新」` ->
/// `好几个 “最新”`).
fn pad_cjk_quoted_phrases(s: &str) -> String {
    if !s.contains('“') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 16);
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '“' {
            // Find matching closing `”`
            if let Some(rel_end) = chars[i + 1..].iter().position(|&c| c == '”') {
                let end_idx = i + 1 + rel_end;
                let inner_len = end_idx - (i + 1);
                let prev_cjk = i
                    .checked_sub(1)
                    .and_then(|p| chars.get(p).copied())
                    .is_some_and(is_cjk);
                let next_cjk = chars.get(end_idx + 1).copied().is_some_and(is_cjk);

                if prev_cjk && !out.ends_with(' ') {
                    out.push(' ');
                }
                for &c in &chars[i..=end_idx] {
                    out.push(c);
                }
                if next_cjk {
                    if inner_len >= 4 {
                        out.push('，');
                    } else {
                        out.push(' ');
                    }
                }
                i = end_idx + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn is_ascii_word_boundary_punc(c: char) -> bool {
    matches!(c, '.' | ',' | '!' | '?' | ':' | ';')
}

/// Split long text into natural ~15–20 second synthesis chunks on sentence and clause
/// boundaries (Chinese & English), preventing acoustic drift and stop-head instability.
///
/// Respects decimal numbers (`1.2`, `v2.0`), ellipses (`...`), common English abbreviations
/// (`Mr.`, `Dr.`, `e.g.`), and closing quotation marks (`”`, `"`, `」`), and merges tiny
/// trailing fragments back into the preceding chunk to preserve natural phrasing.
///
/// `max_units` bounds the approximate "weighted length" of each chunk, where each CJK
/// character counts as ~2 units and ASCII characters count as 1 unit (default 180 units
/// ≈ 90 Chinese characters ≈ 15–20 seconds of natural speech).
#[must_use]
pub fn chunk_text(text: &str, max_units: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let max_units = max_units.max(20);
    if weighted_len(trimmed) <= max_units {
        return vec![trimmed.to_string()];
    }

    // First split into sentences keeping terminal punctuation and closing quotes attached.
    let sentences = split_sentences(trimmed);
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_units = 0usize;

    for sentence in sentences {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            continue;
        }
        let s_units = weighted_len(sentence);

        if s_units > max_units {
            // Flush current buffer first, then subdivide long sentence on clause delimiters.
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
                current_units = 0;
            }
            for sub in split_long_sentence(sentence, max_units) {
                chunks.push(sub);
            }
            continue;
        }

        if current_units + s_units > max_units && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current_units = 0;
        }

        if !current.is_empty() && needs_space_between(&current, sentence) {
            current.push(' ');
        }
        current.push_str(sentence);
        current_units += s_units;
    }

    if !current.is_empty() {
        // Merge tiny trailing fragments (< 24 weighted units) into the previous chunk when
        // doing so stays comfortably bounded, avoiding unnatural one-word isolated prosody.
        let min_tail_units = 24usize.min(max_units / 3);
        if current_units < min_tail_units
            && let Some(last) = chunks.last_mut()
            && weighted_len(last) + current_units <= max_units + min_tail_units
        {
            if needs_space_between(last, &current) {
                last.push(' ');
            }
            last.push_str(&current);
        } else {
            chunks.push(current);
        }
    }

    chunks
}

fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut parts = Vec::new();
    let mut start_byte = 0usize;
    let mut i = 0usize;

    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        let is_split = if ch == '.' {
            is_true_sentence_period(text, &chars, i)
        } else {
            is_sentence_delim_char(ch)
        };

        if is_split {
            let mut end_idx = i;
            // Absorb repeated terminal punctuation (e.g. `?!`, `!!`) and closing quotes/brackets.
            while end_idx + 1 < chars.len() {
                let next_ch = chars[end_idx + 1].1;
                if matches!(next_ch, '!' | '?' | '！' | '？' | '。') || is_closing_wrapper(next_ch)
                {
                    end_idx += 1;
                } else {
                    break;
                }
            }
            let end_byte = chars[end_idx].0 + chars[end_idx].1.len_utf8();
            let piece = text[start_byte..end_byte].trim();
            if !piece.is_empty() {
                parts.push(piece.to_string());
            }
            start_byte = end_byte;
            i = end_idx + 1;
            continue;
        }
        let _ = byte_idx;
        i += 1;
    }

    if start_byte < text.len() {
        let rest = text[start_byte..].trim();
        if !rest.is_empty() {
            parts.push(rest.to_string());
        }
    }
    parts
}

/// Determine whether `.` at `chars[i]` terminates a sentence rather than being part of a
/// decimal number (`1.2`), version (`v2.0`), ellipsis (`...`), domain/filename (`foo.rs`),
/// or common abbreviation (`Mr.`, `Dr.`, `e.g.`).
fn is_true_sentence_period(text: &str, chars: &[(usize, char)], i: usize) -> bool {
    let prev = i.checked_sub(1).map(|p| chars[p].1);
    let next = chars.get(i + 1).map(|&(_, c)| c);

    // Part of an ellipsis (`..` / `...`)
    if prev == Some('.') || next == Some('.') {
        return false;
    }
    // Decimal number or version (`1.2`, `3.14`, `v2.0`)
    if next.is_some_and(|c| c.is_ascii_digit()) {
        return false;
    }
    // Domain / extension / dotted identifier (`voxcpm.rs`, `foo.bar`)
    if prev.is_some_and(|c| c.is_ascii_alphanumeric())
        && next.is_some_and(|c| c.is_ascii_alphanumeric())
    {
        return false;
    }
    // Check preceding token against common abbreviations (case-insensitive)
    let end_byte = chars[i].0 + 1;
    let prefix = &text[..end_byte];
    let token_start = prefix
        .rfind(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\''))
        .map_or(0, |pos| pos + 1);
    let token = &prefix[token_start..];
    !ABBREVIATIONS.iter().any(|&a| token.eq_ignore_ascii_case(a))
}

fn split_long_sentence(sentence: &str, max_units: usize) -> Vec<String> {
    let clauses = split_preserving_delims(sentence, is_clause_delim);
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut buf_units = 0usize;

    for clause in clauses {
        let clause = clause.trim();
        if clause.is_empty() {
            continue;
        }
        let c_units = weighted_len(clause);
        if c_units > max_units {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
                buf_units = 0;
            }
            out.extend(hard_split(clause, max_units));
            continue;
        }

        if buf_units + c_units > max_units && !buf.is_empty() {
            out.push(std::mem::take(&mut buf));
            buf_units = 0;
        }
        if !buf.is_empty() && needs_space_between(&buf, clause) {
            buf.push(' ');
        }
        buf.push_str(clause);
        buf_units += c_units;
    }

    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

fn hard_split(text: &str, max_units: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut units = 0usize;

    for ch in text.chars() {
        let w = char_weight(ch);
        if units + w > max_units && !buf.is_empty() {
            out.push(buf.trim().to_string());
            buf.clear();
            units = 0;
        }
        buf.push(ch);
        units += w;
    }
    if !buf.trim().is_empty() {
        out.push(buf.trim().to_string());
    }
    out
}

fn split_preserving_delims(text: &str, is_delim: fn(char) -> bool) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;

    for (idx, ch) in text.char_indices() {
        if is_delim(ch) {
            let end = idx + ch.len_utf8();
            let piece = text[start..end].trim();
            if !piece.is_empty() {
                parts.push(piece.to_string());
            }
            start = end;
        }
    }
    if start < text.len() {
        let rest = text[start..].trim();
        if !rest.is_empty() {
            parts.push(rest.to_string());
        }
    }
    parts
}

fn is_sentence_delim_char(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n' | ';' | '；')
}

fn is_clause_delim(ch: char) -> bool {
    matches!(ch, '，' | '、' | ',' | '：' | ':' | '—')
}

fn is_closing_wrapper(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '”' | '’' | '」' | '』' | ')' | '）')
}

fn is_cjk(ch: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&ch)
        || ('\u{3040}'..='\u{30ff}').contains(&ch)
        || ('\u{ac00}'..='\u{d7af}').contains(&ch)
}

fn char_weight(ch: char) -> usize {
    if is_cjk(ch) { 2 } else { 1 }
}

fn weighted_len(s: &str) -> usize {
    s.chars().map(char_weight).sum()
}

fn needs_space_between(left: &str, right: &str) -> bool {
    let last_ascii = left.chars().last().is_some_and(|c| c.is_ascii());
    let first_ascii = right.chars().next().is_some_and(|c| c.is_ascii());
    last_ascii && first_ascii
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_keep_short_text_intact() {
        let chunks = chunk_text("Hello world! 你好世界。", 180);
        assert_eq!(chunks, vec!["Hello world! 你好世界。"]);
    }

    #[test]
    fn test_should_split_long_bilingual_text_at_sentence_boundaries() {
        let text = "第一句话讲的是苹果芯片上的机器学习推理优化。第二句话介绍如何用纯 Rust \
                    构建低延迟本地语音合成工具。Third sentence verifies English chunking works \
                    cleanly too!";
        let chunks = chunk_text(text, 60);
        assert!(chunks.len() >= 3);
        assert!(chunks[0].ends_with('。'));
        assert!(chunks[1].ends_with('。'));
    }

    #[test]
    fn test_should_not_split_on_decimals_versions_or_abbreviations() {
        let text = "Dr. Chen tested v2.0 at 1.2x speed and got 99.5% accuracy. Next sentence here \
                    is long enough to form a second chunk cleanly!";
        let chunks = chunk_text(text, 75);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].contains("Dr. Chen"));
        assert!(chunks[0].contains("v2.0"));
        assert!(chunks[0].contains("1.2x"));
        assert!(chunks[0].contains("99.5%"));
    }

    #[test]
    fn test_should_keep_closing_quotes_attached_to_sentences() {
        let text =
            "他说：“今天的录音效果非常自然。”然后他又补充了一句很长的说明文字用来测试分句逻辑。";
        let chunks = chunk_text(text, 40);
        assert!(chunks.len() >= 2);
        assert!(
            chunks[0].ends_with('”'),
            "expected closing quote to stay with first sentence, got {:?}",
            chunks
        );
    }

    #[test]
    fn test_should_normalize_markdown_symbols_and_cjk_spacing() {
        let raw =
            "## 标题\n这是 **VoxCPM2** 在 `Mac` 上实现 99.5% 准确率的 [项目](https://example.com) \
             —— 非常自然！";
        let norm = normalize_text(raw);
        assert!(!norm.contains("##"));
        assert!(!norm.contains("**"));
        assert!(!norm.contains('`'));
        assert!(!norm.contains("https://"));
        assert!(norm.contains("百分之99.5"));
        assert!(norm.contains("标题。"));
        assert!(norm.contains("项目，非常自然！"));
        assert!(norm.contains("这是 VoxCPM2 在 Mac 上"));
    }

    #[test]
    fn test_should_preserve_cjk_english_spaces_quotes_and_verbalize_dotfiles() {
        assert_eq!(
            normalize_text("每篇文档就是仓库里的一个 Markdown 文件。"),
            "每篇文档就是仓库里的一个 Markdown 文件。"
        );
        assert_eq!(
            normalize_text("放了一个只读的 .git，像一道影子。"),
            "放了一个只读的 dot git，像一道影子。"
        );
        assert_eq!(
            normalize_text("因为一路做下来，「往仓库里写」成了一个接口。"),
            "因为一路做下来，“往仓库里写”，成了一个接口。"
        );
        assert_eq!(
            normalize_text("并且允许同时有好几个「最新」。"),
            "并且允许同时有好几个 “最新”。"
        );
        // Decimals and filenames must not be touched by dotfile verbalization
        assert_eq!(
            normalize_text("版本 v2.0 提升了 1.2 倍，查看 main.rs。"),
            "版本 v2.0 提升了 1.2 倍，查看 main.rs。"
        );
    }
}
