//! Stream decoding, delta stop-filtering, and token sampling helpers for [`crate::chat`]
//! (`clade:PLAN-121` Phase 3.3), delegating sampling distribution construction and PRNG draws to
//! `tensa_model_kit::sampler`.
#![forbid(unsafe_code)]

use tensa_model_kit::{
    SamplerConfig, SamplingRng, apply_repetition_penalty, sample_from_distribution,
    truncated_distribution_lenient,
};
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

const REPETITION_PENALTY_WINDOW: usize = 64;

fn to_sampler_config(opts: &GenerationOptions) -> SamplerConfig {
    SamplerConfig {
        temperature: if opts.temperature <= 1e-5 {
            0.0
        } else {
            opts.temperature
        },
        top_k: opts.top_k,
        top_p: opts.top_p.clamp(1e-6, 1.0),
        min_p: 0.0,
        repetition_penalty: if opts.repetition_penalty.is_finite() && opts.repetition_penalty > 0.0
        {
            opts.repetition_penalty
        } else {
            1.0
        },
        seed: 0,
    }
}

fn recent_window(recent_tokens: &[u32]) -> &[u32] {
    let win_start = recent_tokens
        .len()
        .saturating_sub(REPETITION_PENALTY_WINDOW);
    recent_tokens.get(win_start..).unwrap_or(&[])
}

/// Builds the exact target sampling distribution `(token_id, probability)` over `raw_logits`
/// matching `(temperature, top_k, top_p, repetition_penalty)` via
/// [`tensa_model_kit::truncated_distribution_lenient`] without copying the full 200K vocab.
pub(crate) fn build_target_distribution_fast(
    raw_logits: &[f32],
    recent_tokens: &[u32],
    opts: &GenerationOptions,
) -> Vec<(u32, f32)> {
    let cfg = to_sampler_config(opts);
    truncated_distribution_lenient(raw_logits, recent_window(recent_tokens), &cfg)
        .unwrap_or_else(|_| vec![(0, 1.0_f32)])
}

pub(crate) fn sample_next_token(
    logits: &mut [f32],
    recent_tokens: &[u32],
    opts: &GenerationOptions,
    rng_state: &mut u64,
) -> u32 {
    let mut cfg = to_sampler_config(opts);
    // Preserve in-place repetition_penalty side effect expected by existing unit tests.
    apply_repetition_penalty(logits, recent_window(recent_tokens), cfg.repetition_penalty);
    cfg.repetition_penalty = 1.0;

    let probs =
        truncated_distribution_lenient(logits, &[], &cfg).unwrap_or_else(|_| vec![(0, 1.0_f32)]);
    if probs.len() <= 1 {
        return probs.first().map_or(0, |p| p.0);
    }

    let mut rng = SamplingRng::from_raw_state(*rng_state);
    let picked = sample_from_distribution(&probs, &mut rng)
        .unwrap_or_else(|_| probs.last().map_or(0, |p| p.0));
    *rng_state = rng.state();
    picked
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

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

    fn naive_target_distribution(
        raw_logits: &[f32],
        recent_tokens: &[u32],
        opts: &GenerationOptions,
    ) -> Vec<(u32, f32)> {
        let mut logits = raw_logits.to_vec();
        if (opts.repetition_penalty - 1.0).abs() > 1e-6 {
            let win_start = recent_tokens.len().saturating_sub(64);
            let mut seen = HashSet::new();
            for &tok in &recent_tokens[win_start..] {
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
        let inv_t = 1.0_f32 / opts.temperature;
        let mut cands: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v * inv_t))
            .collect();
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if opts.top_k > 0 && cands.len() > opts.top_k {
            cands.truncate(opts.top_k);
        }
        let max_l = cands[0].1;
        let sum: f64 = cands
            .iter()
            .map(|&(_, l)| f64::from((l - max_l).exp()))
            .sum();
        let mut probs = Vec::new();
        let mut cum = 0.0_f64;
        for (id, l) in cands {
            let p = f64::from((l - max_l).exp()) / sum;
            probs.push((id, p as f32));
            cum += p;
            if cum >= f64::from(opts.top_p) {
                break;
            }
        }
        for (_, p) in &mut probs {
            *p = (*p as f64 / cum) as f32;
        }
        probs
    }

    #[test]
    fn test_should_match_naive_full_vocab_distribution_in_fast_two_pass_builder() {
        let mut logits = vec![-12.0_f32; 4096];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = -18.0 + ((i * 7919) % 100) as f32 * 0.05;
        }
        logits[10] = 9.5;
        logits[42] = 9.1;
        logits[100] = 8.4;
        logits[500] = 7.2;
        logits[999] = 6.0;

        for (label, opts) in [
            (
                "sharp_top_p",
                GenerationOptions {
                    temperature: 0.7,
                    top_p: 0.95,
                    top_k: 0,
                    repetition_penalty: 1.15,
                    ..Default::default()
                },
            ),
            (
                "top_k_5",
                GenerationOptions {
                    temperature: 0.8,
                    top_p: 0.99,
                    top_k: 5,
                    repetition_penalty: 1.0,
                    ..Default::default()
                },
            ),
            (
                "flat_fallback",
                GenerationOptions {
                    temperature: 8.0,
                    top_p: 0.95,
                    top_k: 0,
                    repetition_penalty: 1.0,
                    ..Default::default()
                },
            ),
        ] {
            let fast = build_target_distribution_fast(&logits, &[10, 42], &opts);
            let naive = naive_target_distribution(&logits, &[10, 42], &opts);
            assert_eq!(fast.len(), naive.len(), "{label} length mismatch");
            for ((fi, fp), (ni, np)) in fast.iter().zip(naive.iter()) {
                assert_eq!(fi, ni, "{label} token id mismatch");
                assert!(
                    (fp - np).abs() < 1e-5,
                    "{label} prob mismatch for tok {fi}: fast={fp} naive={np}"
                );
            }
        }
    }
}
