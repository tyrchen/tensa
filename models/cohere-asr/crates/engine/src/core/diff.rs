//! Word-level diffing between `verbatim` and `clean` transcripts to detect filler words,
//! disfluencies, and repeated false starts with exact audio timestamps (`clade:RFC-72`).

use crate::core::{
    align::is_cjk_or_kana_char,
    types::{DiffKind, DiffSegment, FillerSpan, WordTimestamp},
};

/// Splits text into comparison tokens (whitespace-delimited words for Latin/alphabetic scripts,
/// individual characters for CJK/kana, stripping pure punctuation for normalized matching).
fn tokenize_for_diff(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let flush = |buf: &mut String, out: &mut Vec<(String, String)>| {
        if !buf.is_empty() {
            let norm = normalize_key(buf);
            if !norm.is_empty() {
                out.push((std::mem::take(buf), norm));
            } else {
                buf.clear();
            }
        }
    };

    for ch in text.chars() {
        if is_cjk_or_kana_char(ch) {
            flush(&mut buf, &mut out);
            let s = ch.to_string();
            let norm = normalize_key(&s);
            if !norm.is_empty() {
                out.push((s, norm));
            }
        } else if ch.is_whitespace() {
            flush(&mut buf, &mut out);
        } else {
            buf.push(ch);
        }
    }
    flush(&mut buf, &mut out);
    out
}

fn normalize_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'')
        .flat_map(char::to_lowercase)
        .collect()
}

type TimedToken = (String, String, Option<(f64, f64)>);

/// Maps word/subword timestamps onto canonical diff tokens produced by [`tokenize_for_diff`]
/// so subword splits (e.g. `"M"` + `"ac"` -> `"Mac"`) inherit the merged time span and never
/// cause false-positive diff removals when `verbatim == clean`.
fn attach_timestamps(
    raw_tokens: Vec<(String, String)>,
    verbatim_words: &[WordTimestamp],
) -> Vec<TimedToken> {
    if verbatim_words.is_empty() {
        return raw_tokens
            .into_iter()
            .map(|(surf, key)| (surf, key, None))
            .collect();
    }

    // Flatten normalized characters of verbatim_words with their source word index.
    let mut word_norm: Vec<(String, f64, f64)> = Vec::with_capacity(verbatim_words.len());
    for w in verbatim_words {
        let k = normalize_key(&w.text);
        if !k.is_empty() {
            word_norm.push((k, w.start, w.end));
        }
    }

    let mut out = Vec::with_capacity(raw_tokens.len());
    let mut wi = 0usize;
    let mut w_char_off = 0usize;

    for (surf, key) in raw_tokens {
        let mut need = key.chars().count();
        let mut span_start: Option<f64> = None;
        let mut span_end: Option<f64> = None;

        // Advance `wi` if the current aligned word doesn't match the start of `key`
        // (e.g. an unaligned word was skipped by CTC alignment).
        let mut probe = wi;
        let mut matched = false;
        while probe < word_norm.len() && probe <= wi + 4 {
            let rem: String = word_norm[probe]
                .0
                .chars()
                .skip(if probe == wi { w_char_off } else { 0 })
                .collect();
            if key.starts_with(&rem) || rem.starts_with(&key) {
                if probe != wi {
                    wi = probe;
                    w_char_off = 0;
                }
                matched = true;
                break;
            }
            probe += 1;
        }

        if matched {
            while need > 0 && wi < word_norm.len() {
                let (_, st, en) = word_norm[wi];
                let w_len = word_norm[wi].0.chars().count();
                let avail = w_len.saturating_sub(w_char_off);
                if avail == 0 {
                    wi += 1;
                    w_char_off = 0;
                    continue;
                }
                if span_start.is_none() {
                    span_start = Some(st);
                }
                span_end = Some(en);
                if avail <= need {
                    need -= avail;
                    wi += 1;
                    w_char_off = 0;
                } else {
                    w_char_off += need;
                    need = 0;
                }
            }
        }

        let ts = match (span_start, span_end) {
            (Some(s), Some(e)) => Some((s, e)),
            _ => None,
        };
        out.push((surf, key, ts));
    }
    out
}

/// Computes an LCS-based word diff between `verbatim` (with optional word timestamps) and `clean`.
#[must_use]
pub fn diff_verbatim_clean(
    verbatim_words: &[WordTimestamp],
    verbatim_text: &str,
    clean_text: &str,
) -> Vec<DiffSegment> {
    let v_tokens = attach_timestamps(tokenize_for_diff(verbatim_text), verbatim_words);
    let c_tokens = tokenize_for_diff(clean_text);
    let m = v_tokens.len();
    let n = c_tokens.len();

    // Standard DP LCS table (for single-chunk / utterance transcripts m,n are typically < 1000).
    let mut dp = vec![0u32; (m + 1) * (n + 1)];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i * (n + 1) + j] = if v_tokens[i].1 == c_tokens[j].1 {
                dp[(i + 1) * (n + 1) + (j + 1)] + 1
            } else {
                dp[(i + 1) * (n + 1) + j].max(dp[i * (n + 1) + (j + 1)])
            };
        }
    }

    let mut segs = Vec::with_capacity(m + n);
    let (mut i, mut j) = (0usize, 0usize);
    while i < m && j < n {
        if v_tokens[i].1 == c_tokens[j].1 {
            let (surf, _, ts) = &v_tokens[i];
            segs.push(DiffSegment {
                kind: DiffKind::Keep,
                text: surf.clone(),
                start: ts.map(|t| t.0),
                end: ts.map(|t| t.1),
            });
            i += 1;
            j += 1;
        } else if dp[(i + 1) * (n + 1) + j] >= dp[i * (n + 1) + (j + 1)] {
            let (surf, _, ts) = &v_tokens[i];
            segs.push(DiffSegment {
                kind: DiffKind::Removed,
                text: surf.clone(),
                start: ts.map(|t| t.0),
                end: ts.map(|t| t.1),
            });
            i += 1;
        } else {
            segs.push(DiffSegment {
                kind: DiffKind::Inserted,
                text: c_tokens[j].0.clone(),
                start: None,
                end: None,
            });
            j += 1;
        }
    }
    while i < m {
        let (surf, _, ts) = &v_tokens[i];
        segs.push(DiffSegment {
            kind: DiffKind::Removed,
            text: surf.clone(),
            start: ts.map(|t| t.0),
            end: ts.map(|t| t.1),
        });
        i += 1;
    }
    while j < n {
        segs.push(DiffSegment {
            kind: DiffKind::Inserted,
            text: c_tokens[j].0.clone(),
            start: None,
            end: None,
        });
        j += 1;
    }
    segs
}

/// Groups contiguous [`DiffKind::Removed`] segments with timestamps into CutDesk-ready
/// [`FillerSpan`] regions for one-click non-destructive audio cutting.
#[must_use]
pub fn extract_filler_spans(diff: &[DiffSegment], no_space: bool) -> Vec<FillerSpan> {
    let mut spans = Vec::new();
    let mut v_idx = 0usize;
    let mut cur_texts: Vec<&str> = Vec::new();
    let mut cur_indices: Vec<usize> = Vec::new();
    let mut cur_start: Option<f64> = None;
    let mut cur_end: Option<f64> = None;

    let flush = |spans: &mut Vec<FillerSpan>,
                 cur_texts: &mut Vec<&str>,
                 cur_indices: &mut Vec<usize>,
                 cur_start: &mut Option<f64>,
                 cur_end: &mut Option<f64>| {
        if let (Some(st), Some(en)) = (*cur_start, *cur_end)
            && !cur_texts.is_empty()
        {
            let joiner = if no_space { "" } else { " " };
            spans.push(FillerSpan {
                text: cur_texts.join(joiner),
                start: st,
                end: en,
                word_indices: std::mem::take(cur_indices),
            });
        }
        cur_texts.clear();
        cur_indices.clear();
        *cur_start = None;
        *cur_end = None;
    };

    for seg in diff {
        match seg.kind {
            DiffKind::Removed => {
                if let (Some(st), Some(en)) = (seg.start, seg.end) {
                    if cur_start.is_none() {
                        cur_start = Some(st);
                    }
                    cur_end = Some(en);
                    cur_texts.push(&seg.text);
                    cur_indices.push(v_idx);
                }
                v_idx += 1;
            }
            DiffKind::Keep => {
                flush(
                    &mut spans,
                    &mut cur_texts,
                    &mut cur_indices,
                    &mut cur_start,
                    &mut cur_end,
                );
                v_idx += 1;
            }
            DiffKind::Inserted => {
                // Insertion inside a replacement breaks pure filler deletion only if we aren't
                // merging.
                flush(
                    &mut spans,
                    &mut cur_texts,
                    &mut cur_indices,
                    &mut cur_start,
                    &mut cur_end,
                );
            }
        }
    }
    flush(
        &mut spans,
        &mut cur_texts,
        &mut cur_indices,
        &mut cur_start,
        &mut cur_end,
    );
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_english_fillers_and_stutters_with_timestamps() {
        let words = vec![
            WordTimestamp {
                text: "Um,".into(),
                start: 0.10,
                end: 0.35,
                score: None,
            },
            WordTimestamp {
                text: "so".into(),
                start: 0.36,
                end: 0.55,
                score: None,
            },
            WordTimestamp {
                text: "I".into(),
                start: 0.60,
                end: 0.72,
                score: None,
            },
            WordTimestamp {
                text: "I".into(),
                start: 0.75,
                end: 0.88,
                score: None,
            },
            WordTimestamp {
                text: "built".into(),
                start: 0.90,
                end: 1.20,
                score: None,
            },
            WordTimestamp {
                text: "this.".into(),
                start: 1.22,
                end: 1.50,
                score: None,
            },
        ];
        let diff = diff_verbatim_clean(&words, "Um, so I I built this.", "So I built this.");
        let fillers = extract_filler_spans(&diff, false);
        assert_eq!(fillers.len(), 2);
        assert_eq!(fillers[0].text, "Um,");
        assert!((fillers[0].start - 0.10).abs() < 1e-6);
        assert_eq!(fillers[1].text, "I");
    }
}
