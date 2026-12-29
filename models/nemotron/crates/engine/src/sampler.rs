//! Token sampling (greedy, temperature, top-k, top-p, repetition penalty) with deterministic
//! SplitMix64 PRNG for `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use crate::error::{NemotronError, Result};

/// Sampling hyperparameters for token generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 0.0` selects deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K candidate truncation (`0` disables Top-K).
    pub top_k: usize,
    /// Repetition penalty (`1.0` disables penalty).
    pub repetition_penalty: f32,
    /// Optional deterministic seed.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 40,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SamplingParams {
    /// Deterministic greedy decoding (`temperature = 0.0`, no repetition penalty).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }

    /// Returns `true` when sampling reduces to pure argmax over raw logits (eligible for fused GPU
    /// `lm_head_argmax`).
    #[must_use]
    pub fn is_pure_greedy(&self) -> bool {
        self.temperature <= 0.0 && (self.repetition_penalty - 1.0).abs() < 1e-6
    }

    /// Returns `Some(k)` when sampling can use the exact GPU Top-K fast path (`repetition_penalty
    /// == 1.0` and `1 <= top_k <= 64`, avoiding full-vocab D2H logits readback).
    #[must_use]
    pub fn gpu_topk_k(&self) -> Option<usize> {
        if self.temperature > 0.0
            && (self.repetition_penalty - 1.0).abs() < 1e-6
            && (1..=64).contains(&self.top_k)
        {
            Some(self.top_k)
        } else {
            None
        }
    }

    /// Validates parameter ranges.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on NaN or out-of-range parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(NemotronError::InvalidArgument(format!(
                "invalid temperature {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(NemotronError::InvalidArgument(format!(
                "top_p must be in (0, 1], got {}",
                self.top_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(NemotronError::InvalidArgument(format!(
                "repetition_penalty must be > 0, got {}",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Stateful sampler holding deterministic PRNG state across decode steps.
#[derive(Debug, Clone)]
pub struct TokenSampler {
    params: SamplingParams,
    rng_state: u64,
}

impl TokenSampler {
    /// Creates a new sampler after validating `params`.
    ///
    /// # Errors
    ///
    /// Propagates [`SamplingParams::validate`] errors.
    pub fn new(params: SamplingParams) -> Result<Self> {
        params.validate()?;
        Ok(Self {
            params,
            rng_state: params.seed ^ 0x9E37_79B9_7F4A_7C15,
        })
    }

    /// Samples the next token ID from `logits` (modified in-place for repetition penalty).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if `logits` is empty or
    /// [`NemotronError::Numerical`] if all logits are non-finite.
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> Result<u32> {
        if logits.is_empty() {
            return Err(NemotronError::InvalidArgument(
                "logits must not be empty".to_owned(),
            ));
        }

        // Apply repetition penalty once per unique token (HuggingFace sign-aware formula).
        if (self.params.repetition_penalty - 1.0).abs() > 1e-6 && !recent_tokens.is_empty() {
            let pen = self.params.repetition_penalty;
            let mut seen = std::collections::HashSet::with_capacity(recent_tokens.len());
            for &tok in recent_tokens {
                if !seen.insert(tok) {
                    continue;
                }
                if let Some(slot) = logits.get_mut(tok as usize) {
                    if *slot < 0.0 {
                        *slot *= pen;
                    } else {
                        *slot /= pen;
                    }
                }
            }
        }

        if self.params.temperature <= 0.0 {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            if !best_val.is_finite() {
                return Err(NemotronError::Numerical(
                    "all logits non-finite during greedy argmax".to_owned(),
                ));
            }
            return Ok(best_idx as u32);
        }

        let inv_temp = 1.0 / self.params.temperature;
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.is_finite().then_some((i as u32, v * inv_temp)))
            .collect();
        if pairs.is_empty() {
            return Err(NemotronError::Numerical(
                "all logits non-finite during sampling".to_owned(),
            ));
        }

        let k = if self.params.top_k > 0 && self.params.top_k < pairs.len() {
            self.params.top_k
        } else {
            pairs.len()
        };
        if k < pairs.len() {
            pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.sample_sorted_scaled_pairs(pairs)
    }

    /// Samples the next token ID directly from pre-sorted GPU Top-K `(ids, raw_vals)` candidates
    /// (exact match to [`Self::sample`] when `repetition_penalty == 1.0` and `1 <= top_k <= 64`).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Numerical`] if all candidate values are non-finite.
    pub fn sample_gpu_topk(&mut self, ids: &[u32], vals: &[f32]) -> Result<u32> {
        if ids.is_empty() || ids.len() != vals.len() {
            return Err(NemotronError::InvalidArgument(
                "GPU top-k ids and vals must be non-empty and equal length".to_owned(),
            ));
        }
        if self.params.temperature <= 0.0 {
            if !vals[0].is_finite() {
                return Err(NemotronError::Numerical(
                    "all top-k logits non-finite".to_owned(),
                ));
            }
            return Ok(ids[0]);
        }
        let inv_temp = 1.0 / self.params.temperature;
        let mut pairs: Vec<(u32, f32)> = ids
            .iter()
            .zip(vals.iter())
            .filter_map(|(&id, &v)| v.is_finite().then_some((id, v * inv_temp)))
            .collect();
        if pairs.is_empty() {
            return Err(NemotronError::Numerical(
                "all GPU top-k logits non-finite".to_owned(),
            ));
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        self.sample_sorted_scaled_pairs(pairs)
    }

    /// Computes normalized target probabilities for pre-sorted GPU Top-K `(ids, raw_vals)`
    /// candidates (used by lossless speculative rejection sampling).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Numerical`] if all candidate values are non-finite.
    pub fn topk_distribution(&self, ids: &[u32], vals: &[f32]) -> Result<Vec<(u32, f32)>> {
        if ids.is_empty() || ids.len() != vals.len() {
            return Err(NemotronError::InvalidArgument(
                "GPU top-k ids and vals must be non-empty and equal length".to_owned(),
            ));
        }
        if self.params.temperature <= 0.0 {
            if !vals[0].is_finite() {
                return Err(NemotronError::Numerical(
                    "all top-k logits non-finite".to_owned(),
                ));
            }
            return Ok(vec![(ids[0], 1.0)]);
        }
        let inv_temp = 1.0 / self.params.temperature;
        let mut pairs: Vec<(u32, f32)> = ids
            .iter()
            .zip(vals.iter())
            .filter_map(|(&id, &v)| v.is_finite().then_some((id, v * inv_temp)))
            .collect();
        if pairs.is_empty() {
            return Err(NemotronError::Numerical(
                "all GPU top-k logits non-finite".to_owned(),
            ));
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max_l = pairs[0].1;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
        let mut sum = 0.0f32;
        for (id, l) in pairs {
            let p = (l - max_l).exp();
            sum += p;
            probs.push((id, p));
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Ok(vec![(probs[0].0, 1.0)]);
        }
        let mut keep = probs.len();
        if self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let threshold = self.params.top_p * sum;
            for (idx, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= threshold {
                    keep = idx + 1;
                    break;
                }
            }
        }
        probs.truncate(keep.max(1));
        let norm_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut probs {
            *p /= norm_sum;
        }
        Ok(probs)
    }

    /// Samples one token from a normalized probability distribution (used by speculative decoding).
    #[must_use]
    pub fn sample_from_probs(&mut self, probs: &[(u32, f32)]) -> u32 {
        let u = self.next_f32();
        let mut acc = 0.0f32;
        for &(id, p) in probs {
            acc += p;
            if acc >= u {
                return id;
            }
        }
        probs[probs.len() - 1].0
    }

    /// Draws one uniform `f32` in `[0, 1)` from the deterministic PRNG.
    #[must_use]
    pub fn next_uniform_f32(&mut self) -> f32 {
        self.next_f32()
    }

    fn sample_sorted_scaled_pairs(&mut self, pairs: Vec<(u32, f32)>) -> Result<u32> {
        let max_l = pairs[0].1;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
        let mut sum = 0.0f32;
        for (id, l) in pairs {
            let p = (l - max_l).exp();
            sum += p;
            probs.push((id, p));
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Ok(probs[0].0);
        }

        // Nucleus (top-p) cutoff keeping at least the top-1 candidate.
        let mut keep = probs.len();
        if self.params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let threshold = self.params.top_p * sum;
            for (idx, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= threshold {
                    keep = idx + 1;
                    break;
                }
            }
        }
        probs.truncate(keep.max(1));
        let norm_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        let u = self.next_f32() * norm_sum;
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if acc >= u {
                return Ok(id);
            }
        }
        Ok(probs[probs.len() - 1].0)
    }

    fn next_f32(&mut self) -> f32 {
        // SplitMix64 step -> uniform [0, 1)
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_penalty_applies_once_per_unique_token() {
        let mut sampler = TokenSampler::new(SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        })
        .expect("sampler");
        let mut logits = vec![4.0, 3.0];
        // Token 0 appears 5 times; penalty must divide 4.0 once (-> 2.0), NOT by 2^5.
        let tok = sampler
            .sample(&mut logits, &[0, 0, 0, 0, 0])
            .expect("sample");
        assert_eq!(tok, 1);
        assert!((logits[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn tied_logits_break_ties_deterministically_matching_gpu_topk() {
        let sp = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 4,
            repetition_penalty: 1.0,
            seed: 2026,
        };
        // Multiple tokens tied at the exact same BF16-quantized logit value.
        let mut full_logits = vec![1.0_f32; 32];
        full_logits[3] = 2.0;
        full_logits[11] = 2.0;
        full_logits[19] = 2.0;
        full_logits[25] = 2.0;
        full_logits[29] = 2.0;
        let gpu_ids = [3u32, 11, 19, 25];
        let gpu_vals = [2.0_f32; 4];

        let mut cpu_s = TokenSampler::new(sp).expect("cpu");
        let mut gpu_s = TokenSampler::new(sp).expect("gpu");
        let cpu_tok = cpu_s.sample(&mut full_logits, &[]).expect("cpu sample");
        let gpu_tok = gpu_s
            .sample_gpu_topk(&gpu_ids, &gpu_vals)
            .expect("gpu sample");
        assert_eq!(cpu_tok, gpu_tok);
    }
}
