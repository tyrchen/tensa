//! Exact float32 stage-masked sampling pipeline with frequency-powered window repetition penalty,
//! exact Top-K (lowest-ID tie-break), and Top-P nucleus truncation (`clade:RES-186`).

use std::collections::HashMap;

use crate::{
    core::{SamplingParams, Stage},
    lm::error::{LmError, LmResult},
};

/// Vocabulary slice layout matching `ACE-Music-V1-Flash` (`clade:RES-186` §1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabLayout {
    /// Total tied embedding / LM head rows (`280_845`).
    pub vocab_size: usize,
    /// First non-text token ID (`<|endoftext|>`, `248_044`).
    pub text_limit: u32,
    /// First acoustic semantic music token ID (`<|00000|>`).
    pub first_music_id: u32,
    /// Last acoustic semantic music token ID (`<|32767|>`, inclusive).
    pub last_music_id: u32,
    /// Primary EOS token ID.
    pub eos_token_id: u32,
    /// `<|im_end|>` chat end token ID.
    pub im_end_token_id: u32,
    /// `</think>` exact plan end token ID.
    pub think_end_token_id: u32,
}

impl VocabLayout {
    /// Whether `token_id` terminates the given `stage`.
    #[must_use]
    pub const fn is_stop_token(&self, stage: Stage, token_id: u32) -> bool {
        if token_id == self.eos_token_id || token_id == self.im_end_token_id {
            return true;
        }
        matches!(stage, Stage::Plan) && token_id == self.think_end_token_id
    }

    /// Converts a vocabulary token ID in `[first_music_id..=last_music_id]` into raw `0..32_768`.
    #[must_use]
    pub fn decode_music_token(&self, token_id: u32) -> Option<u16> {
        if token_id >= self.first_music_id && token_id <= self.last_music_id {
            u16::try_from(token_id - self.first_music_id).ok()
        } else {
            None
        }
    }

    /// Number of music-stage head rows (`32_768` music tokens + 2 stop tokens = `32_770`).
    #[must_use]
    pub const fn music_stage_rows(&self) -> usize {
        (self.last_music_id.saturating_sub(self.first_music_id) as usize) + 3
    }
}

/// Applies stage-specific vocabulary masking in-place on full-vocabulary FP32 logits.
///
/// - `Plan`: masks out `[first_music_id..=last_music_id]` while keeping `</think>` and text.
/// - `Abc`: masks out all token IDs `>= text_limit` (control and music tokens).
/// - `Music`: allows only `[first_music_id..=last_music_id] ∪ {eos_token_id, im_end_token_id}`.
pub fn apply_stage_vocab_mask(logits: &mut [f32], stage: Stage, vocab: &VocabLayout) {
    match stage {
        Stage::Plan => {
            let start = (vocab.first_music_id as usize).min(logits.len());
            let end = ((vocab.last_music_id as usize).saturating_add(1)).min(logits.len());
            if let Some(slice) = logits.get_mut(start..end) {
                slice.fill(f32::NEG_INFINITY);
            }
        }
        Stage::Abc => {
            let start = (vocab.text_limit as usize).min(logits.len());
            if let Some(slice) = logits.get_mut(start..) {
                slice.fill(f32::NEG_INFINITY);
            }
        }
        Stage::Music => {
            let first = vocab.first_music_id as usize;
            let last = vocab.last_music_id as usize;
            let eos = vocab.eos_token_id as usize;
            let im_end = vocab.im_end_token_id as usize;
            for (idx, val) in logits.iter_mut().enumerate() {
                let allowed = (idx >= first && idx <= last) || idx == eos || idx == im_end;
                if !allowed {
                    *val = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Applies frequency-powered window repetition penalty strictly in FP32 over the trailing `window`
/// tokens generated in the **current stage** (`clade:RES-186` §1.3).
///
/// For each distinct token `t` appearing `c` times in the trailing window:
/// - `factor = (penalty as f64).powi(c) as f32`
/// - `logit[t] < 0.0 => logit[t] *= factor`
/// - `logit[t] >= 0.0 => logit[t] /= factor`
pub fn apply_window_repetition_penalty(
    logits: &mut [f32],
    recent_stage_tokens: &[u32],
    penalty: f32,
    window: usize,
) {
    if window == 0 || penalty <= 1.0 || recent_stage_tokens.is_empty() {
        return;
    }
    let start = recent_stage_tokens.len().saturating_sub(window);
    let Some(tail) = recent_stage_tokens.get(start..) else {
        return;
    };

    let mut counts: HashMap<u32, i32> = HashMap::new();
    for &tok in tail {
        let entry = counts.entry(tok).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    let base = f64::from(penalty);
    for (tok, count) in counts {
        if let Some(logit) = logits.get_mut(tok as usize)
            && logit.is_finite()
        {
            #[allow(clippy::cast_possible_truncation)]
            let factor = base.powi(count) as f32;
            if *logit < 0.0 {
                *logit *= factor;
            } else {
                *logit /= factor;
            }
        }
    }
}

/// Deterministic `SplitMix64` PRNG for reproducible token sampling without external state drift.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Initializes RNG from a 64-bit seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next 64-bit pseudorandom integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa precision
        let bits = (self.next_u64() >> 40) as u32;
        #[allow(clippy::cast_precision_loss)]
        let u = (bits as f32) * (1.0 / 16_777_216.0);
        u
    }
}

/// Computes the exact truncated sampling distribution `(token_id, prob)` in FP32 following upstream
/// `sampled_round.py:94-140`:
/// 1. Temperature scaling (`max(temperature, 1e-5)`) + stable FP32 softmax.
/// 2. Exact Top-K keeping ties broken by **lowest token ID**.
/// 3. Exact Top-P over the renormalized Top-K mass (inclusive of crossing token, always `>= 1`).
///
/// # Errors
/// Returns [`LmError::NumericalInstability`] if no finite logits exist.
pub fn truncated_distribution(
    logits: &[f32],
    params: &SamplingParams,
) -> LmResult<Vec<(u32, f32)>> {
    if logits.is_empty() {
        return Err(LmError::NumericalInstability(
            "empty logits slice".to_owned(),
        ));
    }

    let inv_temp = 1.0f32 / params.temperature.max(1e-5);
    let mut max_scaled = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_nan() {
            return Err(LmError::NumericalInstability(
                "NaN logit encountered".to_owned(),
            ));
        }
        if v.is_finite() {
            let s = v * inv_temp;
            if s > max_scaled {
                max_scaled = s;
            }
        }
    }
    if !max_scaled.is_finite() {
        return Err(LmError::NumericalInstability(
            "all logits masked to -inf".to_owned(),
        ));
    }

    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(logits.len());
    let mut sum_exp = 0.0f64;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let e = (v * inv_temp - max_scaled).exp();
            if e > 0.0 {
                let id = u32::try_from(idx).map_err(|_| {
                    LmError::NumericalInstability(format!("vocab index {idx} exceeds u32"))
                })?;
                sum_exp += f64::from(e);
                pairs.push((id, e));
            }
        }
    }
    if sum_exp <= 0.0 || pairs.is_empty() {
        return Err(LmError::NumericalInstability(
            "zero softmax partition sum".to_owned(),
        ));
    }

    // Exact Top-K with deterministic lowest-ID tie-breaking in O(V + K log K) instead of O(V log
    // V).
    let cmp_pair = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let keep_k = params.top_k.max(1).min(pairs.len());
    if keep_k < pairs.len() {
        pairs.select_nth_unstable_by(keep_k - 1, cmp_pair);
        pairs.truncate(keep_k);
    }
    pairs.sort_unstable_by(cmp_pair);

    let top_k_sum: f64 = pairs.iter().map(|&(_, e)| f64::from(e)).sum();
    if top_k_sum <= 0.0 {
        return Err(LmError::NumericalInstability("zero top-k mass".to_owned()));
    }

    // Exact Top-P over renormalized Top-K probabilities (inclusive of crossing token).
    let top_p_limit = f64::from(params.top_p.clamp(0.01, 1.0)) * top_k_sum;
    let mut cum = 0.0f64;
    let mut keep_p = 0usize;
    for &(_, e) in &pairs {
        keep_p += 1;
        cum += f64::from(e);
        if cum >= top_p_limit {
            break;
        }
    }
    pairs.truncate(keep_p.max(1));

    let final_sum: f64 = pairs.iter().map(|&(_, e)| f64::from(e)).sum();
    for (_, p) in &mut pairs {
        #[allow(clippy::cast_possible_truncation)]
        {
            *p = (f64::from(*p) / final_sum) as f32;
        }
    }
    Ok(pairs)
}

/// Samples a single token ID from `logits` using the exact truncated FP32 distribution.
///
/// # Errors
/// Returns [`LmError::NumericalInstability`] if logits are NaN or all masked.
pub fn sample_from_logits(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut DeterministicRng,
) -> LmResult<u32> {
    let dist = truncated_distribution(logits, params)?;
    let u = f64::from(rng.next_f32());
    let mut acc = 0.0f64;
    for &(id, prob) in &dist {
        acc += f64::from(prob);
        if u < acc {
            return Ok(id);
        }
    }
    dist.last()
        .map(|&(id, _)| id)
        .ok_or_else(|| LmError::NumericalInstability("empty distribution".to_owned()))
}

/// Draws one token ID from a normalized truncated distribution `[(token_id, prob)]`.
///
/// # Errors
/// Returns [`LmError::NumericalInstability`] if `dist` is empty.
pub fn sample_from_distribution(dist: &[(u32, f32)], rng: &mut DeterministicRng) -> LmResult<u32> {
    let u = f64::from(rng.next_f32());
    let mut acc = 0.0f64;
    for &(id, prob) in dist {
        acc += f64::from(prob);
        if u < acc {
            return Ok(id);
        }
    }
    dist.last()
        .map(|&(id, _)| id)
        .ok_or_else(|| LmError::NumericalInstability("empty distribution".to_owned()))
}

/// Computes the exact truncated FP32 probability distribution strictly over the `32,768` music
/// tokens plus `(eos_logit, im_end_logit)`, applying windowed repetition penalty over `recent_ids`.
///
/// Produces bit-identical distributions to `apply_stage_vocab_mask` +
/// `apply_window_repetition_penalty` + `truncated_distribution` without allocating a 280k vector.
///
/// # Errors
/// Returns [`LmError::NumericalInstability`] if any logit is NaN or all logits are non-finite.
#[allow(clippy::too_many_arguments)]
pub fn truncated_music_distribution(
    music_logits: &mut [f32],
    mut eos_logit: f32,
    mut im_end_logit: f32,
    vocab: &VocabLayout,
    recent_ids: &[u32],
    params: &SamplingParams,
) -> LmResult<Vec<(u32, f32)>> {
    if params.window > 0 && params.penalty > 1.0 && !recent_ids.is_empty() {
        let start = recent_ids.len().saturating_sub(params.window);
        if let Some(tail) = recent_ids.get(start..) {
            let mut counts: HashMap<u32, i32> = HashMap::new();
            for &tok in tail {
                let entry = counts.entry(tok).or_insert(0);
                *entry = entry.saturating_add(1);
            }
            let base = f64::from(params.penalty);
            for (tok, count) in counts {
                #[allow(clippy::cast_possible_truncation)]
                let factor = base.powi(count) as f32;
                let apply = |slot: &mut f32| {
                    if slot.is_finite() {
                        if *slot < 0.0 {
                            *slot *= factor;
                        } else {
                            *slot /= factor;
                        }
                    }
                };
                if tok >= vocab.first_music_id && tok <= vocab.last_music_id {
                    if let Some(slot) = music_logits.get_mut((tok - vocab.first_music_id) as usize)
                    {
                        apply(slot);
                    }
                } else if tok == vocab.eos_token_id {
                    apply(&mut eos_logit);
                } else if tok == vocab.im_end_token_id {
                    apply(&mut im_end_logit);
                }
            }
        }
    }

    let inv_temp = 1.0f32 / params.temperature.max(1e-5);
    let mut max_scaled = f32::NEG_INFINITY;
    for &v in music_logits.iter().chain([&eos_logit, &im_end_logit]) {
        if v.is_nan() {
            return Err(LmError::NumericalInstability(
                "NaN logit encountered".to_owned(),
            ));
        }
        if v.is_finite() {
            let s = v * inv_temp;
            if s > max_scaled {
                max_scaled = s;
            }
        }
    }
    if !max_scaled.is_finite() {
        return Err(LmError::NumericalInstability(
            "all music logits masked to -inf".to_owned(),
        ));
    }

    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(music_logits.len() + 2);
    let mut sum_exp = 0.0f64;
    let first = vocab.first_music_id;
    for (idx, &v) in music_logits.iter().enumerate() {
        if v.is_finite() {
            let e = (v * inv_temp - max_scaled).exp();
            if e > 0.0 {
                #[allow(clippy::cast_possible_truncation)]
                let id = first + (idx as u32);
                sum_exp += f64::from(e);
                pairs.push((id, e));
            }
        }
    }
    for (id, v) in [
        (vocab.eos_token_id, eos_logit),
        (vocab.im_end_token_id, im_end_logit),
    ] {
        if (id < vocab.first_music_id || id > vocab.last_music_id) && v.is_finite() {
            let e = (v * inv_temp - max_scaled).exp();
            if e > 0.0 {
                sum_exp += f64::from(e);
                pairs.push((id, e));
            }
        }
    }
    if sum_exp <= 0.0 || pairs.is_empty() {
        return Err(LmError::NumericalInstability(
            "zero softmax partition sum".to_owned(),
        ));
    }

    let cmp_pair = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    let keep_k = params.top_k.max(1).min(pairs.len());
    if keep_k < pairs.len() {
        pairs.select_nth_unstable_by(keep_k - 1, cmp_pair);
        pairs.truncate(keep_k);
    }
    pairs.sort_unstable_by(cmp_pair);

    let top_k_sum: f64 = pairs.iter().map(|&(_, e)| f64::from(e)).sum();
    if top_k_sum <= 0.0 {
        return Err(LmError::NumericalInstability("zero top-k mass".to_owned()));
    }
    let top_p_limit = f64::from(params.top_p.clamp(0.01, 1.0)) * top_k_sum;
    let mut cum = 0.0f64;
    let mut keep_p = 0usize;
    for &(_, e) in &pairs {
        keep_p += 1;
        cum += f64::from(e);
        if cum >= top_p_limit {
            break;
        }
    }
    pairs.truncate(keep_p.max(1));

    let final_sum: f64 = pairs.iter().map(|&(_, e)| f64::from(e)).sum();
    for (_, p) in &mut pairs {
        #[allow(clippy::cast_possible_truncation)]
        {
            *p = (f64::from(*p) / final_sum) as f32;
        }
    }
    Ok(pairs)
}

/// Fast-path `Stage::Music` sampler operating strictly on the `32,768` active music logits plus
/// `(eos_logit, im_end_logit)`, avoiding 280k-element allocation and full-vocab scans while
/// producing bit-identical sampling distributions to `apply_stage_vocab_mask` +
/// `apply_window_repetition_penalty` + `sample_from_logits`.
///
/// # Errors
/// Returns [`LmError::NumericalInstability`] if any logit is NaN or all logits are non-finite.
#[allow(clippy::too_many_arguments)]
pub fn sample_music_sliced(
    music_logits: &mut [f32],
    eos_logit: f32,
    im_end_logit: f32,
    vocab: &VocabLayout,
    recent_ids: &[u32],
    params: &SamplingParams,
    rng: &mut DeterministicRng,
) -> LmResult<u32> {
    let dist = truncated_music_distribution(
        music_logits,
        eos_logit,
        im_end_logit,
        vocab,
        recent_ids,
        params,
    )?;
    sample_from_distribution(&dist, rng)
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn test_vocab() -> VocabLayout {
        VocabLayout {
            vocab_size: 100,
            text_limit: 60,
            first_music_id: 65,
            last_music_id: 96,
            eos_token_id: 98,
            im_end_token_id: 99,
            think_end_token_id: 62,
        }
    }

    #[test]
    fn test_should_apply_exact_frequency_powered_window_penalty() {
        let mut logits = vec![2.0f32, -2.0f32, 3.0f32, 4.0f32];
        // Window of 3 sees [0, 1, 0] -> token 0 count=2, token 1 count=1, token 2 outside window
        let history = vec![2u32, 0, 1, 0];
        apply_window_repetition_penalty(&mut logits, &history, 1.5, 3);
        assert!((logits[0] - (2.0 / 2.25)).abs() < 1e-5);
        assert!((logits[1] - (-2.0 * 1.5)).abs() < 1e-5);
        assert!((logits[2] - 3.0).abs() < 1e-6);
        assert!((logits[3] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_should_break_topk_ties_by_lowest_token_id() {
        let logits = vec![1.0f32, 5.0, 5.0, 5.0, 2.0];
        let params = SamplingParams::builder()
            .temperature(1.0)
            .top_k(2)
            .top_p(1.0)
            .penalty(1.0)
            .window(0)
            .build();
        let dist = truncated_distribution(&logits, &params);
        assert!(dist.is_ok());
        if let Ok(dist) = dist {
            assert_eq!(dist.len(), 2);
            assert_eq!(dist[0].0, 1);
            assert_eq!(dist[1].0, 2);
        }
    }

    #[test]
    fn test_should_enforce_stage_vocab_masks() {
        let vocab = test_vocab();
        let mut logits = vec![1.0f32; vocab.vocab_size];
        apply_stage_vocab_mask(&mut logits, Stage::Music, &vocab);
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        assert!(logits[65].is_finite());
        assert!(logits[96].is_finite());
        assert!(logits[98].is_finite());
        assert!(logits[99].is_finite());
        assert!(logits[62].is_infinite());

        let mut plan_logits = vec![1.0f32; vocab.vocab_size];
        apply_stage_vocab_mask(&mut plan_logits, Stage::Plan, &vocab);
        assert!(plan_logits[62].is_finite());
        assert!(plan_logits[65].is_infinite());
    }

    #[test]
    fn test_should_match_full_vocab_sampling_in_sample_music_sliced() {
        let vocab = test_vocab();
        let params = SamplingParams::builder()
            .temperature(0.85)
            .top_k(12)
            .top_p(0.92)
            .penalty(1.15)
            .window(8)
            .build();
        let recent = vec![65u32, 70, 65, 98, 72, 65];
        let base_logits: Vec<f32> = (0..vocab.vocab_size)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.08)
            .collect();

        for seed in 0..32u64 {
            let mut full = base_logits.clone();
            apply_stage_vocab_mask(&mut full, Stage::Music, &vocab);
            apply_window_repetition_penalty(&mut full, &recent, params.penalty, params.window);
            let mut rng_full = DeterministicRng::new(seed);
            let expected = sample_from_logits(&full, &params, &mut rng_full);

            let mut sliced =
                base_logits[vocab.first_music_id as usize..=vocab.last_music_id as usize].to_vec();
            let mut rng_sliced = DeterministicRng::new(seed);
            let got = sample_music_sliced(
                &mut sliced,
                base_logits[vocab.eos_token_id as usize],
                base_logits[vocab.im_end_token_id as usize],
                &vocab,
                &recent,
                &params,
                &mut rng_sliced,
            );
            assert!(expected.is_ok() && got.is_ok(), "seed {seed} failed");
            assert_eq!(got.ok(), expected.ok(), "seed {seed} mismatch");
        }
    }

    proptest! {
        #[test]
        fn test_should_always_return_valid_normalized_distribution(
            vals in proptest::collection::vec(-10.0f32..10.0f32, 4..32),
            top_k in 1usize..16usize,
            top_p in 0.05f32..1.0f32,
        ) {
            let params = SamplingParams::builder()
                .temperature(0.8)
                .top_k(top_k)
                .top_p(top_p)
                .penalty(1.0)
                .window(0)
                .build();
            let dist = truncated_distribution(&vals, &params);
            prop_assert!(dist.is_ok());
            if let Ok(dist) = dist {
                prop_assert!(!dist.is_empty());
                prop_assert!(dist.len() <= top_k.min(vals.len()));
                let sum: f32 = dist.iter().map(|&(_, p)| p).sum();
                prop_assert!((sum - 1.0).abs() < 1e-4);
            }
        }
    }
}
