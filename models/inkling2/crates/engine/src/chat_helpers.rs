//! Stream decoding, delta stop-filtering, and token sampling helpers for [`crate::chat`]
//! (`clade:PLAN-121` Phase 3.3).
#![forbid(unsafe_code)]

use std::collections::HashSet;

use tokenizers::Tokenizer;

use crate::{
    error::{Inkling2Error, Result},
    protocol::{GenerationOptions, StopSequenceFilter, StreamDelta, ToolCallRecord},
};

/// Incremental UTF-8-safe BPE stream decoder that reassembles multi-byte CJK/emoji characters
/// split across adjacent token IDs without emitting `\u{FFFD}` corruption.
#[derive(Debug, Default)]
pub(crate) struct IncrementalDecoder {
    token_ids: Vec<u32>,
    anchor_tok: usize,
    emitted_from_anchor: usize,
}

impl IncrementalDecoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn push(&mut self, tokenizer: &Tokenizer, token_id: u32) -> Result<String> {
        self.token_ids.push(token_id);
        let slice = self.token_ids.get(self.anchor_tok..).unwrap_or(&[]);
        let decoded = tokenizer
            .decode(slice, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        let trimmed = decoded.trim_end_matches('\u{FFFD}');
        if trimmed.len() <= self.emitted_from_anchor {
            return Ok(String::new());
        }
        let delta = trimmed
            .get(self.emitted_from_anchor..)
            .unwrap_or("")
            .to_owned();
        self.emitted_from_anchor = trimmed.len();

        // Compact the rolling decode window periodically once completely clean (no trailing FFFD)
        // while keeping the last 2 tokens as BPE context anchor so space/merge prefixes match.
        if trimmed.len() == decoded.len() && slice.len() >= 64 {
            let new_anchor = self.token_ids.len().saturating_sub(2);
            let ctx_slice = self.token_ids.get(new_anchor..).unwrap_or(&[]);
            if let Ok(ctx_text) = tokenizer.decode(ctx_slice, false)
                && !ctx_text.ends_with('\u{FFFD}')
            {
                self.anchor_tok = new_anchor;
                self.emitted_from_anchor = ctx_text.len();
            }
        }
        Ok(delta)
    }

    pub(crate) fn flush_pending(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let slice = self.token_ids.get(self.anchor_tok..).unwrap_or(&[]);
        if slice.is_empty() {
            return Ok(String::new());
        }
        let decoded = tokenizer
            .decode(slice, false)
            .map_err(|e| Inkling2Error::Tokenizer(e.to_string()))?;
        if decoded.len() <= self.emitted_from_anchor {
            return Ok(String::new());
        }
        let delta = decoded
            .get(self.emitted_from_anchor..)
            .unwrap_or("")
            .to_owned();
        self.emitted_from_anchor = decoded.len();
        Ok(delta)
    }
}

pub(crate) fn emit_filtered_deltas<F>(
    deltas: Vec<StreamDelta>,
    stop_filter: &mut StopSequenceFilter,
    text: &mut String,
    thinking: &mut String,
    tool_calls: &mut Vec<ToolCallRecord>,
    on_delta: &mut F,
) -> bool
where
    F: FnMut(StreamDelta),
{
    for d in deltas {
        match d {
            StreamDelta::Text(chunk) => {
                let (safe, matched) = stop_filter.push(&chunk);
                if !safe.is_empty() {
                    let out = StreamDelta::Text(safe);
                    record_delta(&out, text, thinking, tool_calls);
                    on_delta(out);
                }
                if matched {
                    return true;
                }
            }
            other => {
                record_delta(&other, text, thinking, tool_calls);
                on_delta(other);
            }
        }
    }
    false
}

pub(crate) fn record_delta(
    delta: &StreamDelta,
    text: &mut String,
    thinking: &mut String,
    tool_calls: &mut Vec<ToolCallRecord>,
) {
    match delta {
        StreamDelta::Thinking(s) => thinking.push_str(s),
        StreamDelta::Text(s) => text.push_str(s),
        StreamDelta::ToolCall(tc) => tool_calls.push(tc.clone()),
    }
}

pub(crate) fn sample_next_token(
    logits: &mut [f32],
    recent_tokens: &[u32],
    opts: &GenerationOptions,
    rng_state: &mut u64,
) -> u32 {
    if (opts.repetition_penalty - 1.0).abs() > 1e-6 {
        let window_start = recent_tokens.len().saturating_sub(64);
        if let Some(recent) = recent_tokens.get(window_start..) {
            let mut seen: HashSet<u32> = HashSet::with_capacity(recent.len());
            for &tok in recent {
                if seen.insert(tok)
                    && let Some(v) = logits.get_mut(tok as usize)
                {
                    if *v > 0.0 {
                        *v /= opts.repetition_penalty;
                    } else {
                        *v *= opts.repetition_penalty;
                    }
                }
            }
        }
    }

    if opts.temperature <= 1e-5 {
        return logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(idx, _)| idx as u32);
    }

    let inv_t = 1.0_f32 / opts.temperature;
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }

    if opts.top_k > 0 && pairs.len() > opts.top_k {
        pairs.select_nth_unstable_by(opts.top_k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(opts.top_k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = pairs.first().map_or(0.0, |p| p.1);
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f32;
    for (id, l) in pairs {
        let p = (l - max_l).exp();
        sum += p;
        probs.push((id, p));
    }
    if sum <= 0.0 || !sum.is_finite() {
        return probs.first().map_or(0, |p| p.0);
    }
    let inv_sum = 1.0_f32 / sum;
    let mut cum = 0.0_f32;
    let mut keep = 0usize;
    for (_, p) in &mut probs {
        *p *= inv_sum;
        cum += *p;
        keep += 1;
        if cum >= opts.top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));

    // Advance xorshift64*
    let mut x = *rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32)) * cum;

    let mut acc = 0.0_f32;
    for (id, p) in &probs {
        acc += *p;
        if acc >= u {
            return *id;
        }
    }
    probs.last().map_or(0, |p| p.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reassemble_split_multibyte_utf8_cjk_and_emoji_in_incremental_decoder() {
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "ä": 0,
                    "¸": 1,
                    "Ń": 2,
                    "ð": 3,
                    "Ł": 4,
                    "İ": 5,
                    "ī": 6
                },
                "merges": []
            }
        }"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes()).expect("byte-level tokenizer");
        let enc = tok.encode("中🎉", false).expect("encode");
        assert!(
            enc.get_ids().len() >= 7,
            "expected multi-token UTF-8 byte split, got {:?}",
            enc.get_ids()
        );

        let mut dec = IncrementalDecoder::new();
        let mut assembled = String::new();
        for &id in enc.get_ids() {
            let chunk = dec.push(&tok, id).expect("push");
            assert!(
                !chunk.contains('\u{FFFD}'),
                "incremental decoder must never emit U+FFFD for partial UTF-8 bytes"
            );
            assembled.push_str(&chunk);
        }
        assembled.push_str(&dec.flush_pending(&tok).expect("flush"));
        assert_eq!(assembled, "中🎉");
    }

    #[test]
    fn test_should_dedup_repetition_penalty_and_ignore_nan_in_greedy_sampling() {
        let opts = GenerationOptions {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        };

        let mut logits = [10.0_f32, 6.0_f32, f32::NAN, f32::INFINITY];
        let mut rng = 1_u64;
        let picked = sample_next_token(&mut logits, &[0, 0, 0, 0, 0], &opts, &mut rng);
        assert_eq!(picked, 1);
        assert!((logits[0] - 5.0).abs() < 1e-6);
    }
}
