//! Deterministic Box-Muller Gaussian sampling and ABC symbolic score nucleus (`top_p`) sampling
//! matching `groova/model/groova.py` (`clade:DES-597` §4).

use rand::{Rng, rngs::StdRng};

use crate::core::{
    error::{GroovaError, Result},
    tokenizer::QWEN25_BASE_VOCAB_LIMIT,
};

/// Samples `len` i.i.d. standard normal `N(0, 1)` floats using deterministic Box-Muller transform.
#[must_use]
pub(crate) fn sample_standard_normal_vec(rng: &mut StdRng, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let u1 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
        let u2 = rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        #[allow(clippy::cast_possible_truncation)]
        {
            out.push((r * theta.cos()) as f32);
            if i + 1 < len {
                out.push((r * theta.sin()) as f32);
            }
        }
        i += 2;
    }
    out
}

/// Samples the next ABC score token matching `groova/model/groova.py::generate_abc`:
/// - Allows ordinary Qwen2.5 BPE tokens `< 151643` plus `abc_end_token` (disallowed on token 0).
/// - Supports greedy (`temperature == 0`) and nucleus `top_p` sampling.
///
/// # Errors
/// Returns [`GroovaError::NumericalInstability`] if all permitted logits are non-finite.
pub fn sample_abc_token(
    logits: &mut [f32],
    abc_end_token: u32,
    is_first_token: bool,
    temperature: f32,
    top_p: f32,
    rng: &mut StdRng,
) -> Result<u32> {
    let limit = (QWEN25_BASE_VOCAB_LIMIT as usize).min(logits.len());
    let end_idx = abc_end_token as usize;
    for (idx, v) in logits.iter_mut().enumerate() {
        let allowed = if idx == end_idx {
            !is_first_token
        } else {
            idx < limit
        };
        if !allowed || !v.is_finite() {
            *v = f32::NEG_INFINITY;
        }
    }

    if temperature == 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        if !best_val.is_finite() {
            return Err(GroovaError::NumericalInstability {
                stage: "abc_sampling",
                detail: "all ABC logits are -inf/NaN".to_owned(),
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        return Ok(best_idx as u32);
    }

    let inv_t = 1.0_f32 / temperature;
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_finite().then_some((i, v * inv_t)))
        .collect();
    if pairs.is_empty() {
        return Err(GroovaError::NumericalInstability {
            stage: "abc_sampling",
            detail: "no finite ABC logits available".to_owned(),
        });
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_logit = pairs[0].1;
    let mut probs = Vec::with_capacity(pairs.len());
    let mut sum = 0.0_f64;
    for &(_, l) in &pairs {
        let p = f64::from((l - max_logit).exp());
        probs.push(p);
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        #[allow(clippy::cast_possible_truncation)]
        return Ok(pairs[0].0 as u32);
    }
    let mut cum = 0.0_f64;
    let mut keep = 0usize;
    for &p in &probs {
        keep += 1;
        cum += p / sum;
        if cum > f64::from(top_p) {
            break;
        }
    }
    let kept_sum: f64 = probs[..keep].iter().sum();
    let target = rng.random::<f64>() * kept_sum;
    let mut acc = 0.0_f64;
    for i in 0..keep {
        acc += probs[i];
        if acc >= target || i + 1 == keep {
            #[allow(clippy::cast_possible_truncation)]
            return Ok(pairs[i].0 as u32);
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(pairs[0].0 as u32)
}
