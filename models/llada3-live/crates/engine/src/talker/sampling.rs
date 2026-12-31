//! Sampling configuration, frame outcomes, and host Codec0/MTP samplers for Talker.

use std::collections::{HashSet, VecDeque};

use half::bf16;
use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_core::Backend;

use crate::error::Result;

/// Sampling hyperparameters for Talker Codec0 and 15 residual MTP codebooks.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TalkerSamplingConfig {
    /// Sampling temperature (`<= 0.0` selects deterministic greedy decoding).
    pub temperature: f32,
    /// Top-K candidate truncation for Codec0 (`50`).
    pub top_k: usize,
    /// Nucleus top-p cutoff for Codec0 (`0.95`).
    pub top_p: f32,
    /// Top-K candidate truncation for residual MTP codebooks (`50`).
    pub mtp_top_k: usize,
    /// Repetition penalty applied to recently generated Codec0 tokens (`1.05`).
    pub repetition_penalty: f32,
    /// Sliding repetition-penalty window length (`64`, `0` = entire chunk).
    pub sliding_seen: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for TalkerSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.70,
            top_k: 30,
            top_p: 0.90,
            mtp_top_k: 50,
            repetition_penalty: 1.05,
            sliding_seen: 128,
            seed: 43,
        }
    }
}

impl TalkerSamplingConfig {
    /// Deterministic greedy decoding configuration (zero-sync single-CommandList MTP path).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            mtp_top_k: 1,
            repetition_penalty: 1.0,
            sliding_seen: 0,
            seed: 0,
        }
    }
}

/// Outcome of one 80 ms Talker frame step.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TalkerFrameResult {
    /// Emitted one full acoustic frame (`num_codebooks` tokens: `[codec0, res1..resN]`).
    Codes(Vec<u32>),
    /// Segment boundary EOS (`codec_seg_eos_id`) — triggers Scheme-2 KV Reindex between chunks.
    SegmentEos,
    /// Final utterance EOS (`codec_eos_token_id`).
    Eos,
}

/// Creates a seeded deterministic PRNG for Talker sampling.
#[must_use]
pub fn make_talker_rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

pub(super) fn read_bf16_as_f32<B: Backend>(
    dev: &B,
    buf: &B::Buffer,
    len: usize,
) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; len * 2];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b).to_f32())
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample_codec0(
    logits: &[f32],
    seen: &VecDeque<u32>,
    allow_eos: bool,
    allow_seg_eos: bool,
    acoustic_vocab: usize,
    eos_id: u32,
    seg_eos_id: u32,
    cfg: &TalkerSamplingConfig,
    rng: &mut StdRng,
) -> u32 {
    let mut x = logits.to_vec();
    if cfg.repetition_penalty != 1.0 && cfg.repetition_penalty > 0.0 && !seen.is_empty() {
        // Penalize each unique seen token at most once (matches upstream boolean `seen_mask`).
        let unique: HashSet<u32> = seen.iter().copied().collect();
        for id in unique {
            if let Some(slot) = x.get_mut(id as usize) {
                if *slot < 0.0 {
                    *slot *= cfg.repetition_penalty;
                } else {
                    *slot /= cfg.repetition_penalty;
                }
            }
        }
    }

    for (idx, v) in x.iter_mut().enumerate() {
        let id = idx as u32;
        let allowed = idx < acoustic_vocab
            || (allow_eos && id == eos_id)
            || (allow_seg_eos && id == seg_eos_id);
        if !allowed {
            *v = f32::NEG_INFINITY;
        }
    }

    if cfg.temperature <= 0.0 {
        return argmax_f32(&x);
    }

    let inv_t = 1.0 / cfg.temperature;
    let mut pairs: Vec<(usize, f32)> = x
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let topk_applied = cfg.top_k > 0 && cfg.top_k < pairs.len();
    if topk_applied {
        pairs.truncate(cfg.top_k);
    }

    let max_v = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs.iter().map(|&(i, v)| (i, (v - max_v).exp())).collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 {
        return probs[0].0 as u32;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if topk_applied && cfg.top_p < 1.0 && cfg.top_p > 0.0 {
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            if cum > cfg.top_p && keep > 0 {
                break;
            }
            cum += p;
            keep += 1;
        }
        probs.truncate(keep.max(1));
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        if renorm > 0.0 {
            for (_, p) in &mut probs {
                *p /= renorm;
            }
        }
    }

    let u: f32 = rng.random_range(0.0_f32..1.0_f32);
    let mut acc = 0.0_f32;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            return idx as u32;
        }
    }
    probs.last().map_or(0, |&(i, _)| i as u32)
}

pub(super) fn sample_topk(logits: &[f32], temperature: f32, top_k: usize, rng: &mut StdRng) -> u32 {
    if temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let inv_t = 1.0 / temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && top_k < pairs.len() {
        pairs.truncate(top_k);
    }
    let max_v = pairs[0].1;
    let weights: Vec<(usize, f32)> = pairs.iter().map(|&(i, v)| (i, (v - max_v).exp())).collect();
    let sum: f32 = weights.iter().map(|(_, w)| *w).sum();
    if sum <= 0.0 {
        return weights[0].0 as u32;
    }
    let u: f32 = rng.random_range(0.0_f32..1.0_f32) * sum;
    let mut acc = 0.0_f32;
    for &(idx, w) in &weights {
        acc += w;
        if u <= acc {
            return idx as u32;
        }
    }
    weights.last().map_or(0, |&(i, _)| i as u32)
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}
