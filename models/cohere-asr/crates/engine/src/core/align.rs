//! Pure-Rust Viterbi CTC forced alignment and 10 ms word-boundary refinement DP matching
//! `CohereAsrV2Processor.align_word_timestamps` (`torchaudio.functional.forced_align` +
//! `_place_word_boundaries`).

use unicode_normalization::UnicodeNormalization;

use crate::core::types::WordTimestamp;

/// Hyperparameters for word-level alignment (from `processor_config.json`).
#[derive(Debug, Clone, Copy)]
pub struct AlignmentParams {
    /// Encoder subsampling factor (8 spectrogram frames = 80 ms per encoder frame).
    pub subsampling_factor: usize,
    /// Duration of one spectrogram frame in seconds (`hop_length / sample_rate = 0.01`).
    pub hop_duration_s: f64,
    /// Maximum distance in spectrogram frames the boundary head may move a CTC anchor (48 = 480
    /// ms).
    pub word_boundary_window_frames: usize,
    /// Penalty per spectrogram frame away from the CTC anchor (0.05).
    pub word_boundary_penalty: f64,
    /// Minimum word duration in spectrogram frames (6 = 60 ms).
    pub word_boundary_min_duration_frames: usize,
}

impl Default for AlignmentParams {
    fn default() -> Self {
        Self {
            subsampling_factor: 8,
            hop_duration_s: 0.01,
            word_boundary_window_frames: 48,
            word_boundary_penalty: 0.05,
            word_boundary_min_duration_frames: 6,
        }
    }
}

/// One merged CTC token span on encoder frames `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtcSpan {
    /// CTC label ID.
    pub token: usize,
    /// Start frame index (inclusive).
    pub start: usize,
    /// End frame index (exclusive).
    pub end: usize,
    /// Mean frame probability/score across the span.
    pub score: f32,
}

/// Returns `true` if `ch` is a CJK ideograph or Japanese hiragana/katakana character.
#[must_use]
pub fn is_cjk_or_kana_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

/// Returns `true` if more than half of the alphabetic characters in `text` are CJK or kana.
#[must_use]
pub fn is_cjk_or_kana_script(text: &str) -> bool {
    let mut total = 0usize;
    let mut cjk = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            total += 1;
            if is_cjk_or_kana_char(ch) {
                cjk += 1;
            }
        }
    }
    2 * cjk > total
}

/// NFKC + Unicode case-folding helper matching `unicodedata.normalize("NFKC", s).casefold()`.
#[must_use]
pub fn normalize_for_alignment(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for ch in word.nfkc() {
        if ch == 'ß' {
            out.push_str("ss");
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Exact Viterbi CTC forced alignment matching `torchaudio.functional.forced_align`.
///
/// - `log_probs`: row-major `[num_frames, vocab_size]` log-probabilities (after `log_softmax`).
/// - `targets`: non-blank target label IDs (`len = L`).
/// - `blank`: blank token ID.
///
/// Returns `(frame_labels, frame_scores)` of length `num_frames`, or `None` if `num_frames` is too
/// short to emit `targets` with mandatory blanks between adjacent repeated tokens.
#[must_use]
pub fn ctc_forced_align(
    log_probs: &[f32],
    num_frames: usize,
    vocab_size: usize,
    targets: &[usize],
    blank: usize,
) -> Option<(Vec<usize>, Vec<f32>)> {
    let n_targets = targets.len();
    if n_targets == 0 || num_frames == 0 {
        return None;
    }

    let repeats = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if num_frames < n_targets + repeats {
        return None;
    }

    // Extended CTC state sequence: [blank, t0, blank, t1, ..., t_{L-1}, blank], length S = 2*L + 1.
    let s_len = 2 * n_targets + 1;
    let mut states = Vec::with_capacity(s_len);
    for &t in targets {
        states.push(blank);
        states.push(t);
    }
    states.push(blank);

    let neg_inf = f32::NEG_INFINITY;
    let mut prev = vec![neg_inf; s_len];
    let mut curr = vec![neg_inf; s_len];
    // Backpointer: 0 = stay (s), 1 = step from s-1, 2 = skip blank from s-2.
    let mut bp = vec![0u8; num_frames * s_len];

    // Initialization at t = 0: may start at blank (s=0) or first label (s=1).
    prev[0] = log_probs[states[0]];
    if s_len > 1 {
        prev[1] = log_probs[states[1]];
    }

    for t in 1..num_frames {
        let row = &log_probs[t * vocab_size..(t + 1) * vocab_size];
        let bp_row = &mut bp[t * s_len..(t + 1) * s_len];
        for s in 0..s_len {
            let emit = row[states[s]];
            let mut best = prev[s];
            let mut choice = 0u8;

            if s >= 1 && prev[s - 1] > best {
                best = prev[s - 1];
                choice = 1;
            }
            // Skip from s-2 allowed when s is a non-blank state and states[s] != states[s-2].
            if s >= 2 && (s % 2 == 1) && states[s] != states[s - 2] && prev[s - 2] > best {
                best = prev[s - 2];
                choice = 2;
            }

            curr[s] = if best.is_finite() {
                best + emit
            } else {
                neg_inf
            };
            bp_row[s] = choice;
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    // Final state must be either the last label (s_len - 2) or trailing blank (s_len - 1).
    let mut state = if prev[s_len - 1] >= prev[s_len - 2] {
        s_len - 1
    } else {
        s_len - 2
    };
    if !prev[state].is_finite() {
        return None;
    }

    let mut frame_labels = vec![0usize; num_frames];
    let mut frame_scores = vec![0.0_f32; num_frames];
    for t in (0..num_frames).rev() {
        let tok = states[state];
        frame_labels[t] = tok;
        frame_scores[t] = log_probs[t * vocab_size + tok].exp();
        if t > 0 {
            let choice = bp[t * s_len + state];
            state -= usize::from(choice);
        }
    }

    Some((frame_labels, frame_scores))
}

/// Collapses frame-level CTC alignment labels into token spans matching
/// `torchaudio.functional.merge_tokens`.
#[must_use]
pub fn merge_ctc_tokens(
    frame_labels: &[usize],
    frame_scores: &[f32],
    blank: usize,
) -> Vec<CtcSpan> {
    let mut spans = Vec::new();
    let n = frame_labels.len();
    let mut i = 0;
    while i < n {
        let tok = frame_labels[i];
        if tok == blank {
            i += 1;
            continue;
        }
        let start = i;
        let mut score_sum = frame_scores[i];
        i += 1;
        while i < n && frame_labels[i] == tok {
            score_sum += frame_scores[i];
            i += 1;
        }
        let len = (i - start) as f32;
        spans.push(CtcSpan {
            token: tok,
            start,
            end: i,
            score: score_sum / len,
        });
    }
    spans
}

/// Monotone dynamic program matching `CohereAsrV2Processor._place_word_boundaries`.
///
/// Places `(start_i, end_i)` on spectrogram frames (`10 ms`) such that
/// `start_1 < end_1 <= start_2 < end_2 <= ...`, `end_i - start_i >= min_duration`, and every
/// boundary stays within `window` frames of its CTC anchor, maximizing
/// `sum(boundary_score - penalty * |pos - anchor|)`.
#[must_use]
pub fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: usize,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let num_positions = start_scores.len();
    if num_positions == 0 || end_scores.len() != num_positions {
        return None;
    }

    let unreachable = -1e18_f64;
    let num_boundaries = 2 * anchors.len();
    let mut prev_start = 0usize;
    let mut prev_len = 0usize;
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_idx: Vec<usize> = Vec::new();
    let mut backpointers: Vec<(usize, Vec<usize>)> = Vec::with_capacity(num_boundaries);

    for b in 0..num_boundaries {
        let anchor = if b % 2 == 0 {
            anchors[b / 2].0
        } else {
            anchors[b / 2].1
        };
        let low = (anchor - window as f64).floor().max(0.0) as usize;
        let high = ((anchor + window as f64).ceil() as usize).min(num_positions - 1);
        if low > high {
            return None;
        }
        let width = high - low + 1;
        let score_arr = if b % 2 == 0 { start_scores } else { end_scores };
        let mut values = vec![unreachable; width];
        let mut bp_row = vec![0usize; width];

        if b == 0 {
            for (offset, val) in values.iter_mut().enumerate() {
                let pos = low + offset;
                *val = score_arr[pos] - penalty * (pos as f64 - anchor).abs();
            }
            backpointers.push((0, Vec::new()));
        } else {
            let gap = if b % 2 == 1 { min_duration } else { 0 };
            let prev_max_pos = prev_start + prev_len - 1;
            for offset in 0..width {
                let pos = low + offset;
                let s = score_arr[pos] - penalty * (pos as f64 - anchor).abs();
                if pos >= gap + prev_start {
                    let latest = (pos - gap).min(prev_max_pos) - prev_start;
                    let best = prev_best[latest];
                    if best > unreachable / 2.0 {
                        values[offset] = s + best;
                        bp_row[offset] = prev_best_idx[latest];
                    }
                }
            }
            backpointers.push((prev_start, bp_row));
        }

        let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max_val < unreachable / 2.0 {
            return None;
        }

        // Running prefix maxima (ties prefer the latest position, matching Python).
        let mut run_best = Vec::with_capacity(width);
        let mut run_idx = Vec::with_capacity(width);
        let mut cur_best = f64::NEG_INFINITY;
        let mut cur_idx = 0usize;
        for (idx, &v) in values.iter().enumerate() {
            if v >= cur_best {
                cur_best = v;
                cur_idx = idx;
            }
            run_best.push(cur_best);
            run_idx.push(cur_idx);
        }

        prev_start = low;
        prev_len = width;
        prev_best = run_best;
        prev_best_idx = run_idx;
    }

    // Argmax over final boundary values (stored in last run_idx/run_best: last element of
    // run_idx!).
    let mut pos = prev_start + *prev_best_idx.last()?;
    let mut path = Vec::with_capacity(num_boundaries);
    path.push(pos);
    let mut win_start = prev_start;
    for b in (1..num_boundaries).rev() {
        let (start, ref indices) = backpointers[b];
        pos = start + indices[pos - win_start];
        win_start = start;
        path.push(pos);
    }
    path.reverse();

    let mut out = Vec::with_capacity(anchors.len());
    for w in 0..anchors.len() {
        out.push((path[2 * w], path[2 * w + 1]));
    }
    Some(out)
}

/// Computes `log_softmax` per row over `[num_frames, vocab_size]`.
#[must_use]
pub fn log_softmax_rows(logits: &[f32], num_frames: usize, vocab_size: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; num_frames * vocab_size];
    for t in 0..num_frames {
        let src = &logits[t * vocab_size..(t + 1) * vocab_size];
        let dst = &mut out[t * vocab_size..(t + 1) * vocab_size];
        let max_v = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f64;
        for &v in src {
            sum += f64::from(v - max_v).exp();
        }
        let log_sum = (sum.ln() as f32) + max_v;
        for i in 0..vocab_size {
            dst[i] = src[i] - log_sum;
        }
    }
    out
}

/// Aligns a list of `(word_text, ctc_label_ids)` for a single chunk given raw CTC logits
/// (`[num_enc_frames, ctc_vocab]`) and optional word-boundary logits (`[valid_mel_frames, 2]`).
///
/// Returns `(timed_words, optional_warning)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn align_words_single_chunk(
    words_with_labels: &[(String, Vec<usize>)],
    ctc_logits: &[f32],
    num_enc_frames: usize,
    ctc_vocab: usize,
    blank_id: usize,
    boundary_logits: Option<&[f32]>,
    valid_mel_frames: usize,
    chunk_offset_s: f64,
    params: AlignmentParams,
) -> (Vec<WordTimestamp>, Option<String>) {
    let labels: Vec<usize> = words_with_labels
        .iter()
        .flat_map(|(_, ids)| ids.iter().copied())
        .collect();
    if labels.is_empty() || num_enc_frames == 0 {
        return (Vec::new(), None);
    }

    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    let split = if num_enc_frames >= labels.len() + repeats {
        1usize
    } else if num_enc_frames * 2 >= labels.len() + repeats {
        2usize
    } else {
        return (
            Vec::new(),
            Some(format!(
                "{num_enc_frames} encoder frames are too few for {} CTC labels ({repeats} repeats)",
                labels.len()
            )),
        );
    };

    let base_lp = log_softmax_rows(ctc_logits, num_enc_frames, ctc_vocab);
    let (lp, aligned_frames) = if split == 1 {
        (base_lp, num_enc_frames)
    } else {
        let mut doubled = Vec::with_capacity(base_lp.len() * 2);
        for t in 0..num_enc_frames {
            let row = &base_lp[t * ctc_vocab..(t + 1) * ctc_vocab];
            doubled.extend_from_slice(row);
            doubled.extend_from_slice(row);
        }
        (doubled, num_enc_frames * 2)
    };

    let Some((frame_labels, frame_scores)) =
        ctc_forced_align(&lp, aligned_frames, ctc_vocab, &labels, blank_id)
    else {
        return (
            Vec::new(),
            Some("CTC forced alignment found no valid path".to_owned()),
        );
    };

    let step = params.subsampling_factor / split;
    let spans = merge_ctc_tokens(&frame_labels, &frame_scores, blank_id);
    if spans.len() != labels.len() {
        return (
            Vec::new(),
            Some(format!(
                "merged CTC span count ({}) did not match label count ({})",
                spans.len(),
                labels.len()
            )),
        );
    }

    // Group token spans into word anchors on 10 ms spectrogram frames along with mean CTC
    // confidence.
    let mut cursor = 0usize;
    let mut word_anchors: Vec<(&str, usize, usize, f32)> = Vec::new();
    for (word, w_labels) in words_with_labels {
        if w_labels.is_empty() {
            continue;
        }
        let slice = &spans[cursor..cursor + w_labels.len()];
        let first = slice[0];
        let last = slice[slice.len() - 1];
        let mean_score = slice.iter().map(|s| s.score).sum::<f32>() / (slice.len() as f32);
        let score = (mean_score * 10_000.0).round() / 10_000.0;
        cursor += w_labels.len();
        word_anchors.push((word.as_str(), first.start * step, last.end * step, score));
    }

    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let ctc_timed = || -> Vec<WordTimestamp> {
        word_anchors
            .iter()
            .map(|&(w, st, en, score)| WordTimestamp {
                text: w.to_owned(),
                start: round2(chunk_offset_s + st as f64 * params.hop_duration_s),
                end: round2(
                    chunk_offset_s + en.min(valid_mel_frames) as f64 * params.hop_duration_s,
                ),
                score: Some(score),
            })
            .collect()
    };

    let Some(b_logits) = boundary_logits else {
        return (ctc_timed(), None);
    };
    if valid_mel_frames == 0 || b_logits.len() < valid_mel_frames * 2 {
        return (ctc_timed(), None);
    }

    // log_sigmoid(x) = -ln(1 + exp(-x)), plus repeated last position so the final word can end at
    // valid_mel_frames.
    let log_sigmoid = |x: f32| -> f64 {
        let xd = f64::from(x);
        if xd >= 0.0 {
            -(-xd).exp().ln_1p()
        } else {
            xd - xd.exp().ln_1p()
        }
    };

    let mut start_scores = Vec::with_capacity(valid_mel_frames + 1);
    let mut end_scores = Vec::with_capacity(valid_mel_frames + 1);
    for t in 0..valid_mel_frames {
        start_scores.push(log_sigmoid(b_logits[t * 2]));
        end_scores.push(log_sigmoid(b_logits[t * 2 + 1]));
    }
    if let (Some(&ls), Some(&le)) = (start_scores.last(), end_scores.last()) {
        start_scores.push(ls);
        end_scores.push(le);
    }

    let anchors_f64: Vec<(f64, f64)> = word_anchors
        .iter()
        .map(|&(_, st, en, _)| (st as f64, en as f64))
        .collect();

    match place_word_boundaries(
        &start_scores,
        &end_scores,
        &anchors_f64,
        params.word_boundary_window_frames,
        params.word_boundary_penalty,
        params.word_boundary_min_duration_frames,
    ) {
        Some(placed) => {
            let timed = word_anchors
                .iter()
                .zip(placed)
                .map(|(&(w, _, _, score), (st, en))| WordTimestamp {
                    text: w.to_owned(),
                    start: round2(chunk_offset_s + st as f64 * params.hop_duration_s),
                    end: round2(chunk_offset_s + en as f64 * params.hop_duration_s),
                    score: Some(score),
                })
                .collect();
            (timed, None)
        }
        None => (
            ctc_timed(),
            Some(format!(
                "infeasible word boundary placement for {} words in {valid_mel_frames} frames; \
                 kept 80 ms CTC times",
                word_anchors.len()
            )),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_forced_align_handles_repeats_and_blanks() {
        // 6 frames, vocab=4 (0=blank, 1=A, 2=B, 3=C), target=[1, 1, 2]
        let probs = [
            [0.05_f32, 0.90, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.90, 0.05, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.05, 0.03, 0.90, 0.02],
            [0.90, 0.03, 0.05, 0.02],
        ];
        let mut lp = Vec::new();
        for row in probs {
            for p in row {
                lp.push(p.ln());
            }
        }
        let (labels, scores) = ctc_forced_align(&lp, 6, 4, &[1, 1, 2], 0).expect("aligned");
        assert_eq!(labels, vec![1, 1, 0, 1, 2, 0]);
        let spans = merge_ctc_tokens(&labels, &scores, 0);
        assert_eq!(spans.len(), 3);
        assert_eq!((spans[0].token, spans[0].start, spans[0].end), (1, 0, 2));
        assert_eq!((spans[1].token, spans[1].start, spans[1].end), (1, 3, 4));
        assert_eq!((spans[2].token, spans[2].start, spans[2].end), (2, 4, 5));
    }

    #[test]
    fn place_word_boundaries_snaps_to_high_score_peaks() {
        let mut s = vec![-5.0_f64; 40];
        let mut e = vec![-5.0_f64; 40];
        s[5] = -0.1;
        e[15] = -0.1;
        s[18] = -0.1;
        e[30] = -0.1;
        let placed = place_word_boundaries(&s, &e, &[(7.0, 14.0), (19.0, 28.0)], 10, 0.05, 6)
            .expect("placed");
        assert_eq!(placed, vec![(5, 15), (18, 30)]);
    }

    #[test]
    fn align_words_single_chunk_emits_word_confidence_scores() {
        let probs = [
            [0.05_f32, 0.90, 0.03, 0.02],
            [0.05, 0.90, 0.03, 0.02],
            [0.90, 0.05, 0.03, 0.02],
            [0.05, 0.05, 0.85, 0.05],
        ];
        let logits: Vec<f32> = probs.into_iter().flatten().map(f32::ln).collect();
        let words = vec![("hello".to_owned(), vec![1]), ("world".to_owned(), vec![2])];
        let (timed, warn) = align_words_single_chunk(
            &words,
            &logits,
            4,
            4,
            0,
            None,
            32,
            0.0,
            AlignmentParams::default(),
        );
        assert!(warn.is_none());
        assert_eq!(timed.len(), 2);
        let s0 = timed[0].score.expect("score for word 0");
        let s1 = timed[1].score.expect("score for word 1");
        assert!((s0 - 0.90).abs() < 0.01, "expected ~0.90, got {s0}");
        assert!((s1 - 0.85).abs() < 0.01, "expected ~0.85, got {s1}");
    }
}
