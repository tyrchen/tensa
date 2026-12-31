//! Unified, deterministic CPU token sampling primitives for Tensa models.
//!
//! Supports greedy argmax, temperature scaling, $O(V + K \log K)$ exact Top-K truncation with
//! deterministic lowest-ID tie-breaking, `min_p` filtering, Top-P nucleus truncation (always
//! retaining at least one candidate), HuggingFace sign-aware repetition penalty (both unique-set
//! and frequency-powered windowed variants), and deterministic SplitMix64 sampling with strict
//! NaN guards.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{ModelKitError, Result};

/// SplitMix64 Weyl increment constant.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic `SplitMix64` PRNG for reproducible autoregressive token sampling across CPU,
/// Metal, and CUDA runs without external RNG state drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplingRng {
    state: u64,
}

impl SamplingRng {
    /// Initializes a new [`SamplingRng`] from `seed` (XOR-mixed with the SplitMix64 Weyl constant
    /// so `seed = 0` starts from a well-distributed state).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ SPLITMIX_GAMMA,
        }
    }

    /// Initializes a [`SamplingRng`] directly from a raw internal SplitMix64 state word (used by
    /// models whose golden reference seeds expect raw un-XORed initialization).
    #[must_use]
    pub const fn from_raw_state(state: u64) -> Self {
        Self { state }
    }

    /// Returns the raw internal SplitMix64 state word so callers persisting external `u64` RNG
    /// state can round-trip seamlessly.
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Advances the generator and returns the next 64-bit unsigned integer.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Draws a uniform `f32` in `[0.0, 1.0)` using the top 24 mantissa bits.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f32(&mut self) -> f32 {
        let upper_24 = (self.next_u64() >> 40) as u32;
        (upper_24 as f32) * (1.0_f32 / ((1_u32 << 24) as f32))
    }
}

/// Configuration for autoregressive token sampling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplerConfig {
    /// Softmax temperature (`<= 0.0` selects deterministic greedy argmax).
    pub temperature: f32,
    /// Top-K candidate truncation (`0` disables Top-K).
    pub top_k: usize,
    /// Top-P nucleus cumulative probability threshold in `(0.0, 1.0]` (`1.0` disables Top-P).
    pub top_p: f32,
    /// Min-P relative probability threshold in `[0.0, 1.0]` (`0.0` disables Min-P).
    /// Retains candidates with `prob >= min_p * max_prob` (always keeping at least top-1).
    pub min_p: f32,
    /// Repetition penalty (`1.0` disables penalty; `> 1.0` discourages repeats).
    pub repetition_penalty: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
        }
    }
}

impl SamplerConfig {
    /// Deterministic greedy decoding (`temperature = 0.0`, no repetition penalty).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }

    /// Returns `true` when sampling reduces to pure argmax over raw logits (no temperature
    /// stochasticity and no repetition penalty).
    #[must_use]
    pub fn is_pure_greedy(&self) -> bool {
        self.temperature <= 0.0 && (self.repetition_penalty - 1.0).abs() < 1e-6
    }

    /// Validates all sampling hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on NaN, infinite, or out-of-range values.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "top_p must be finite in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "min_p must be finite in [0.0, 1.0], got {}",
                self.min_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "repetition_penalty must be finite and > 0.0, got {}",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

/// Applies HuggingFace sign-aware repetition penalty in-place once per unique token in
/// `recent_tokens`:
/// - `logit < 0.0 => logit *= penalty`
/// - `logit >= 0.0 => logit /= penalty`
///
/// Non-finite logits and out-of-range token IDs are left untouched.
pub fn apply_repetition_penalty(logits: &mut [f32], recent_tokens: &[u32], penalty: f32) {
    if !penalty.is_finite()
        || penalty <= 0.0
        || (penalty - 1.0).abs() < 1e-6
        || recent_tokens.is_empty()
    {
        return;
    }
    let mut seen = HashSet::with_capacity(recent_tokens.len());
    for &tok in recent_tokens {
        if !seen.insert(tok) {
            continue;
        }
        if let Some(slot) = logits.get_mut(tok as usize)
            && slot.is_finite()
        {
            if *slot < 0.0 {
                *slot *= penalty;
            } else {
                *slot /= penalty;
            }
        }
    }
}

/// Applies frequency-powered windowed repetition penalty strictly in FP32 over the trailing
/// `window` tokens of `recent_tokens`:
/// - For each distinct token `t` occurring `c` times in the window, `factor = (penalty as
///   f64).powi(c) as f32`
/// - `logit[t] < 0.0 => logit[t] *= factor`
/// - `logit[t] >= 0.0 => logit[t] /= factor`
pub fn apply_window_frequency_repetition_penalty(
    logits: &mut [f32],
    recent_tokens: &[u32],
    penalty: f32,
    window: usize,
) {
    if window == 0 || !penalty.is_finite() || penalty <= 1.0 || recent_tokens.is_empty() {
        return;
    }
    let start = recent_tokens.len().saturating_sub(window);
    let Some(tail) = recent_tokens.get(start..) else {
        return;
    };
    let mut counts: HashMap<u32, i32> = HashMap::new();
    for &tok in tail {
        let entry = counts.entry(tok).or_insert(0);
        *entry = entry.saturating_add(1);
    }
    let base = f64::from(penalty);
    for (tok, count) in counts {
        if let Some(slot) = logits.get_mut(tok as usize)
            && slot.is_finite()
        {
            #[allow(clippy::cast_possible_truncation)]
            let factor = base.powi(count) as f32;
            if *slot < 0.0 {
                *slot *= factor;
            } else {
                *slot /= factor;
            }
        }
    }
}

/// Deterministic greedy argmax over `logits`, breaking exact ties by lowest token ID.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if `logits` is empty, or [`ModelKitError::Numerical`]
/// if any logit is `NaN` or no finite logits exist.
pub fn argmax_logits(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(ModelKitError::InvalidInput(
            "logits must not be empty".to_owned(),
        ));
    }
    let mut best_id: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(ModelKitError::Numerical(format!(
                "NaN logit encountered at token index {idx}"
            )));
        }
        if v.is_finite() && (best_id.is_none() || v > best_val) {
            let id = u32::try_from(idx).map_err(|_| {
                ModelKitError::InvalidInput(format!("vocab index {idx} exceeds u32::MAX"))
            })?;
            best_val = v;
            best_id = Some(id);
        }
    }
    best_id.ok_or_else(|| {
        ModelKitError::Numerical("all logits are non-finite during greedy argmax".to_owned())
    })
}

/// Computes the exact normalized truncated sampling distribution `[(token_id, prob)]` from a full
/// vocabulary `logits` slice:
/// 1. Validates `config` and rejects `NaN` logits or empty/all-masked inputs.
/// 2. If `config.temperature <= 0.0`, returns `[(argmax, 1.0)]`.
/// 3. Scales finite logits by `1.0 / temperature` and selects exact Top-K in $O(V + K \log K)$ with
///    deterministic lowest-ID tie-breaking (`b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))`).
/// 4. Computes stable softmax in `f64`, applies optional `min_p` threshold (`prob >= min_p * max`),
///    applies inclusive Top-P nucleus cutoff (always keeping `>= 1` candidate), and renormalizes.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidConfig`], [`ModelKitError::InvalidInput`], or
/// [`ModelKitError::Numerical`].
pub fn truncated_distribution(logits: &[f32], config: &SamplerConfig) -> Result<Vec<(u32, f32)>> {
    config.validate()?;
    if logits.is_empty() {
        return Err(ModelKitError::InvalidInput(
            "logits must not be empty".to_owned(),
        ));
    }
    if config.temperature <= 0.0 {
        let best = argmax_logits(logits)?;
        return Ok(vec![(best, 1.0_f32)]);
    }

    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(logits.len());
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            return Err(ModelKitError::Numerical(format!(
                "NaN logit encountered at token index {idx}"
            )));
        }
        if v.is_finite() {
            let id = u32::try_from(idx).map_err(|_| {
                ModelKitError::InvalidInput(format!("vocab index {idx} exceeds u32::MAX"))
            })?;
            pairs.push((id, v));
        }
    }
    truncate_raw_pairs(pairs, config)
}

/// Computes the exact normalized truncated sampling distribution directly from sparse or
/// pre-sliced `(token_id, raw_logit)` candidates (e.g., GPU Top-K readback or stage-sliced vocab).
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidConfig`], [`ModelKitError::InvalidInput`], or
/// [`ModelKitError::Numerical`].
pub fn truncated_candidates(
    candidates: &[(u32, f32)],
    config: &SamplerConfig,
) -> Result<Vec<(u32, f32)>> {
    config.validate()?;
    if candidates.is_empty() {
        return Err(ModelKitError::InvalidInput(
            "candidates must not be empty".to_owned(),
        ));
    }
    if config.temperature <= 0.0 {
        let mut best: Option<(u32, f32)> = None;
        for &(id, v) in candidates {
            if v.is_nan() {
                return Err(ModelKitError::Numerical(format!(
                    "NaN logit encountered for candidate token {id}"
                )));
            }
            if v.is_finite() && best.is_none_or(|(b_id, b_v)| v > b_v || (v == b_v && id < b_id)) {
                best = Some((id, v));
            }
        }
        let (best_id, _) = best.ok_or_else(|| {
            ModelKitError::Numerical("all candidate logits are non-finite".to_owned())
        })?;
        return Ok(vec![(best_id, 1.0_f32)]);
    }

    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(candidates.len());
    for &(id, v) in candidates {
        if v.is_nan() {
            return Err(ModelKitError::Numerical(format!(
                "NaN logit encountered for candidate token {id}"
            )));
        }
        if v.is_finite() {
            pairs.push((id, v));
        }
    }
    truncate_raw_pairs(pairs, config)
}

fn truncate_raw_pairs(
    mut pairs: Vec<(u32, f32)>,
    config: &SamplerConfig,
) -> Result<Vec<(u32, f32)>> {
    if pairs.is_empty() {
        return Err(ModelKitError::Numerical(
            "all logits are non-finite (masked to -inf)".to_owned(),
        ));
    }

    let cmp_pair = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

    // Exact Top-K in O(V + K log K) with lowest-ID tie-breaking.
    if config.top_k > 0 && config.top_k < pairs.len() {
        pairs.select_nth_unstable_by(config.top_k - 1, cmp_pair);
        pairs.truncate(config.top_k);
    }
    pairs.sort_unstable_by(cmp_pair);

    let max_logit = pairs.first().map_or(f32::NEG_INFINITY, |&(_, v)| v);
    if !max_logit.is_finite() {
        return Err(ModelKitError::Numerical(
            "non-finite maximum logit".to_owned(),
        ));
    }

    // Subtract max_logit in f64 BEFORE scaling by 1/temperature so extreme finite logits
    // (e.g. near f32::MAX with small temperature) never overflow to +inf.
    let inv_temp = 1.0_f64 / f64::from(config.temperature.max(1e-5));
    let max_f64 = f64::from(max_logit);
    let mut weights: Vec<(u32, f64)> = Vec::with_capacity(pairs.len());
    let mut sum_exp = 0.0_f64;
    for &(id, v) in &pairs {
        let e = ((f64::from(v) - max_f64) * inv_temp).exp();
        if e > 0.0 && e.is_finite() {
            sum_exp += e;
            weights.push((id, e));
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() || weights.is_empty() {
        return Err(ModelKitError::Numerical(
            "zero or non-finite softmax partition sum".to_owned(),
        ));
    }

    // Min-P filtering relative to top-1 probability (always retaining top-1).
    if config.min_p > 0.0 {
        let top_w = weights[0].1;
        let min_w = f64::from(config.min_p) * top_w;
        let mut keep_min_p = 1_usize;
        for &(_, w) in weights.iter().skip(1) {
            if w >= min_w {
                keep_min_p += 1;
            } else {
                break;
            }
        }
        weights.truncate(keep_min_p);
    }

    // Top-P nucleus filtering over remaining mass (inclusive of crossing token, always >= 1).
    if config.top_p < 1.0 {
        let active_sum: f64 = weights.iter().map(|&(_, w)| w).sum();
        let threshold = f64::from(config.top_p) * active_sum;
        let mut cum = 0.0_f64;
        let mut keep_p = 0_usize;
        for &(_, w) in &weights {
            keep_p += 1;
            cum += w;
            if cum >= threshold {
                break;
            }
        }
        weights.truncate(keep_p.max(1));
    }

    let final_sum: f64 = weights.iter().map(|&(_, w)| w).sum();
    if final_sum <= 0.0 || !final_sum.is_finite() {
        return Err(ModelKitError::Numerical(
            "zero probability mass after truncation".to_owned(),
        ));
    }

    #[allow(clippy::cast_possible_truncation)]
    let out = weights
        .into_iter()
        .map(|(id, w)| (id, (w / final_sum) as f32))
        .collect();
    Ok(out)
}

/// Draws one token ID from a normalized probability distribution `[(token_id, prob)]` using `rng`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if `dist` is empty.
pub fn sample_from_distribution(dist: &[(u32, f32)], rng: &mut SamplingRng) -> Result<u32> {
    if dist.is_empty() {
        return Err(ModelKitError::InvalidInput(
            "cannot sample from empty distribution".to_owned(),
        ));
    }
    let u = f64::from(rng.next_f32());
    let mut acc = 0.0_f64;
    for &(id, prob) in dist {
        acc += f64::from(prob);
        if u < acc {
            return Ok(id);
        }
    }
    dist.last()
        .map(|&(id, _)| id)
        .ok_or_else(|| ModelKitError::InvalidInput("empty distribution".to_owned()))
}

/// Applies repetition penalty in-place over `logits` and samples the next token ID according to
/// `config` and `rng`.
///
/// Rejects `NaN` or all-non-finite logits cleanly via [`ModelKitError::Numerical`].
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidConfig`], [`ModelKitError::InvalidInput`], or
/// [`ModelKitError::Numerical`].
pub fn sample_next_token(
    logits: &mut [f32],
    recent_tokens: &[u32],
    config: &SamplerConfig,
    rng: &mut SamplingRng,
) -> Result<u32> {
    config.validate()?;
    if logits.is_empty() {
        return Err(ModelKitError::InvalidInput(
            "logits must not be empty".to_owned(),
        ));
    }
    apply_repetition_penalty(logits, recent_tokens, config.repetition_penalty);
    if config.temperature <= 0.0 {
        return argmax_logits(logits);
    }
    let dist = truncated_distribution(logits, config)?;
    sample_from_distribution(&dist, rng)
}

/// Fast two-pass lenient variant of [`truncated_distribution`] with zero-copy repetition penalty
/// overlay over `recent_tokens`.
///
/// Ignores non-finite (`NaN`, `±inf`) logits and returns `[(0, 1.0)]` if every entry is
/// non-finite. Avoids copying or sorting large 100K–256K vocabularies when `top_k == 0` by
/// collecting candidates within 16 nats of `max_logit / temperature` while accumulating the exact
/// partition sum across 25 nats, automatically falling back to a full-vocabulary pass on flat
/// distributions.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidConfig`] or [`ModelKitError::InvalidInput`] on invalid
/// configuration or empty logits.
pub fn truncated_distribution_lenient(
    logits: &[f32],
    recent_tokens: &[u32],
    config: &SamplerConfig,
) -> Result<Vec<(u32, f32)>> {
    config.validate()?;
    if logits.is_empty() {
        return Err(ModelKitError::InvalidInput(
            "logits must not be empty".to_owned(),
        ));
    }

    let apply_rep = (config.repetition_penalty - 1.0).abs() >= 1e-6 && !recent_tokens.is_empty();
    let mut rep_overrides: HashMap<u32, f32> = HashMap::new();
    if apply_rep {
        let mut seen = HashSet::with_capacity(recent_tokens.len());
        for &tok in recent_tokens {
            if seen.insert(tok)
                && let Some(&v) = logits.get(tok as usize)
                && v.is_finite()
            {
                let adj = if v < 0.0 {
                    v * config.repetition_penalty
                } else {
                    v / config.repetition_penalty
                };
                rep_overrides.insert(tok, adj);
            }
        }
    }

    let effective_logit = |idx: usize, raw: f32| -> f32 {
        if !rep_overrides.is_empty()
            && let Ok(id) = u32::try_from(idx)
            && let Some(&adj) = rep_overrides.get(&id)
        {
            return adj;
        }
        raw
    };

    if config.temperature <= 0.0 {
        let mut best_id = 0_u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &raw) in logits.iter().enumerate() {
            let v = effective_logit(idx, raw);
            if v.is_finite() && v > best_val {
                best_val = v;
                best_id = u32::try_from(idx).map_err(|_| {
                    ModelKitError::InvalidInput(format!("vocab index {idx} exceeds u32::MAX"))
                })?;
            }
        }
        return Ok(vec![(best_id, 1.0_f32)]);
    }

    // Pass 1: find exact maximum finite effective logit (O(V), zero allocations).
    let mut max_logit = f32::NEG_INFINITY;
    let mut finite_count = 0_usize;
    for (idx, &raw) in logits.iter().enumerate() {
        let v = effective_logit(idx, raw);
        if v.is_finite() {
            finite_count += 1;
            if v > max_logit {
                max_logit = v;
            }
        }
    }
    if finite_count == 0 || !max_logit.is_finite() {
        return Ok(vec![(0, 1.0_f32)]);
    }

    // Pass 2: collect candidates within 16 nats of max while accumulating exact partition sum
    // across 25 nats (subtracting max_logit BEFORE scaling prevents f32::MAX overflow).
    let inv_temp = 1.0_f64 / f64::from(config.temperature.max(1e-5));
    let max_f64 = f64::from(max_logit);
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut total_sum = 0.0_f64;
    let mut cand_sum = 0.0_f64;
    for (idx, &raw) in logits.iter().enumerate() {
        let v = effective_logit(idx, raw);
        if !v.is_finite() {
            continue;
        }
        let delta = (f64::from(v) - max_f64) * inv_temp;
        if delta >= -25.0_f64 {
            let e = delta.exp();
            if e > 0.0 && e.is_finite() {
                total_sum += e;
                if delta >= -16.0_f64 {
                    cand_sum += e;
                    let id = u32::try_from(idx).map_err(|_| {
                        ModelKitError::InvalidInput(format!("vocab index {idx} exceeds u32::MAX"))
                    })?;
                    cands.push((id, v));
                }
            }
        }
    }

    let need_fallback = total_sum <= 0.0
        || !total_sum.is_finite()
        || cands.is_empty()
        || (config.top_k > 0 && cands.len() < config.top_k && finite_count > cands.len())
        || (config.min_p > 0.0 && f64::from(config.min_p) < 1e-6 && finite_count > cands.len())
        || (config.top_p < 1.0
            && (cand_sum / total_sum) < f64::from(config.top_p)
            && finite_count > cands.len())
        || (config.top_p >= 1.0
            && config.top_k == 0
            && config.min_p <= 0.0
            && finite_count > cands.len());

    if need_fallback {
        let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(finite_count);
        for (idx, &raw) in logits.iter().enumerate() {
            let v = effective_logit(idx, raw);
            if v.is_finite() {
                let id = u32::try_from(idx).map_err(|_| {
                    ModelKitError::InvalidInput(format!("vocab index {idx} exceeds u32::MAX"))
                })?;
                pairs.push((id, v));
            }
        }
        return truncate_raw_pairs(pairs, config);
    }

    let cmp_pair = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let mut sum_is_exact_over_cands = false;
    if config.top_k > 0 && cands.len() > config.top_k {
        cands.select_nth_unstable_by(config.top_k - 1, cmp_pair);
        cands.truncate(config.top_k);
        sum_is_exact_over_cands = true;
    }
    cands.sort_unstable_by(cmp_pair);

    let mut weights: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
    let mut local_sum = 0.0_f64;
    for &(id, v) in &cands {
        let e = ((f64::from(v) - max_f64) * inv_temp).exp();
        if e > 0.0 && e.is_finite() {
            local_sum += e;
            weights.push((id, e));
        }
    }
    if weights.is_empty() {
        return Ok(vec![(cands.first().map_or(0, |&(id, _)| id), 1.0_f32)]);
    }

    let mut active_sum = if sum_is_exact_over_cands {
        local_sum
    } else {
        total_sum
    };

    if config.min_p > 0.0 {
        let top_w = weights[0].1;
        let min_w = f64::from(config.min_p) * top_w;
        let mut keep_min_p = 1_usize;
        for &(_, w) in weights.iter().skip(1) {
            if w >= min_w {
                keep_min_p += 1;
            } else {
                break;
            }
        }
        weights.truncate(keep_min_p);
        active_sum = weights.iter().map(|&(_, w)| w).sum();
    }

    if config.top_p < 1.0 {
        let threshold = f64::from(config.top_p) * active_sum;
        let mut cum = 0.0_f64;
        let mut keep_p = 0_usize;
        for &(_, w) in &weights {
            keep_p += 1;
            cum += w;
            if cum >= threshold {
                break;
            }
        }
        weights.truncate(keep_p.max(1));
    }

    let final_sum: f64 = weights.iter().map(|&(_, w)| w).sum();
    if final_sum <= 0.0 || !final_sum.is_finite() {
        return Ok(vec![(weights[0].0, 1.0_f32)]);
    }

    #[allow(clippy::cast_possible_truncation)]
    let out = weights
        .into_iter()
        .map(|(id, w)| (id, (w / final_sum) as f32))
        .collect();
    Ok(out)
}

/// Lenient variant of [`sample_next_token`] that treats non-finite (`NaN`, `±inf`) logits as
/// `-inf` and returns token `0` if every entry is non-finite (for legacy model contracts whose
/// callers require total functions over arbitrary `f32` logit buffers).
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidConfig`] or [`ModelKitError::InvalidInput`] on empty logits or
/// invalid sampling parameters.
pub fn sample_next_token_lenient(
    logits: &[f32],
    config: &SamplerConfig,
    rng: &mut SamplingRng,
) -> Result<u32> {
    let dist = truncated_distribution_lenient(logits, &[], config)?;
    sample_from_distribution(&dist, rng)
}
