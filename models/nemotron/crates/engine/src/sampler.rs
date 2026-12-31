//! Token sampling (greedy, temperature, top-k, top-p, repetition penalty) backed by
//! `tensa-model-kit::sampler` for `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_model_kit::{
    ModelKitError, SamplerConfig, SamplingRng, apply_repetition_penalty, sample_from_distribution,
    truncated_candidates, truncated_distribution,
};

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
        self.to_kit_config().is_pure_greedy()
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

    /// Converts into [`SamplerConfig`].
    #[must_use]
    pub const fn to_kit_config(self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: 0.0,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
        }
    }

    /// Validates parameter ranges.
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] on NaN or out-of-range parameters.
    pub fn validate(&self) -> Result<()> {
        self.to_kit_config()
            .validate()
            .map_err(|e| NemotronError::InvalidArgument(e.to_string()))
    }
}

fn map_kit_err(err: ModelKitError) -> NemotronError {
    match err {
        ModelKitError::Numerical(msg) => NemotronError::Numerical(msg),
        other => NemotronError::InvalidArgument(other.to_string()),
    }
}

/// Stateful sampler holding deterministic PRNG state across decode steps.
#[derive(Debug, Clone)]
pub struct TokenSampler {
    params: SamplingParams,
    rng: SamplingRng,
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
            rng: SamplingRng::new(params.seed),
        })
    }

    /// Samples the next token ID from `logits` (modified in-place for repetition penalty).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::InvalidArgument`] if `logits` is empty or
    /// [`NemotronError::Numerical`] if logits are NaN or all non-finite.
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> Result<u32> {
        let cfg = self.params.to_kit_config();
        apply_repetition_penalty(logits, recent_tokens, cfg.repetition_penalty);
        let dist = truncated_distribution(logits, &cfg).map_err(map_kit_err)?;
        sample_from_distribution(&dist, &mut self.rng).map_err(map_kit_err)
    }

    /// Samples the next token ID directly from pre-sorted GPU Top-K `(ids, raw_vals)` candidates
    /// (exact match to [`Self::sample`] when `repetition_penalty == 1.0` and `1 <= top_k <= 64`).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Numerical`] if candidate values are NaN or all non-finite.
    pub fn sample_gpu_topk(&mut self, ids: &[u32], vals: &[f32]) -> Result<u32> {
        let dist = self.topk_distribution(ids, vals)?;
        sample_from_distribution(&dist, &mut self.rng).map_err(map_kit_err)
    }

    /// Computes normalized target probabilities for pre-sorted GPU Top-K `(ids, raw_vals)`
    /// candidates (used by lossless speculative rejection sampling).
    ///
    /// # Errors
    ///
    /// Returns [`NemotronError::Numerical`] if candidate values are NaN or all non-finite.
    pub fn topk_distribution(&self, ids: &[u32], vals: &[f32]) -> Result<Vec<(u32, f32)>> {
        if ids.is_empty() || ids.len() != vals.len() {
            return Err(NemotronError::InvalidArgument(
                "GPU top-k ids and vals must be non-empty and equal length".to_owned(),
            ));
        }
        let candidates: Vec<(u32, f32)> = ids.iter().copied().zip(vals.iter().copied()).collect();
        let mut cfg = self.params.to_kit_config();
        // GPU Top-K already selected top-k candidates; avoid truncating further if top_k == 0.
        cfg.top_k = 0;
        truncated_candidates(&candidates, &cfg).map_err(map_kit_err)
    }

    /// Samples one token from a normalized probability distribution (used by speculative decoding).
    #[must_use]
    pub fn sample_from_probs(&mut self, probs: &[(u32, f32)]) -> u32 {
        sample_from_distribution(probs, &mut self.rng)
            .unwrap_or_else(|_| probs.last().map_or(0, |&(id, _)| id))
    }

    /// Draws one uniform `f32` in `[0, 1)` from the deterministic PRNG.
    #[must_use]
    pub fn next_uniform_f32(&mut self) -> f32 {
        self.rng.next_f32()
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
