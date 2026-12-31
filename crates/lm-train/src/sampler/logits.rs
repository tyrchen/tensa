//! Sampling configuration, generated rollout trajectories, and FP64 host logit sampling helpers.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::SplitMix64,
};

/// Autoregressive sampling parameters for rollout generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Maximum number of newly generated tokens (`>= 1`).
    pub max_new_tokens: usize,
    /// Softmax sampling temperature (`0.0` = greedy argmax, `1.0` = unwarped policy).
    pub temperature: f32,
    /// Optional top-k truncation (`0` disables top-k).
    pub top_k: usize,
    /// Nucleus top-p cumulative probability cutoff (`1.0` disables top-p).
    pub top_p: f32,
    /// Stop token IDs (generation terminates immediately when any is sampled).
    pub stop_token_ids: Vec<u32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            stop_token_ids: Vec::new(),
        }
    }
}

/// One generated rollout trajectory carrying exact token IDs, per-step `sampling_logprobs`, and
/// per-step Shannon `entropies` (eliminating text re-tokenization drift).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedRollout {
    /// Original prompt token IDs (`[P]`).
    pub prompt_ids: Vec<u32>,
    /// Newly sampled completion token IDs (`[C]`, `C >= 1`).
    pub completion_ids: Vec<u32>,
    /// Exact log-probability $\log \pi_{\text{sample}}(y_t \mid x, y_{<t})$ recorded at generation
    /// time (`[C]`).
    pub sampling_logprobs: Vec<f32>,
    /// Exact policy Shannon entropy $H(\pi_{\text{sample}}(\cdot \mid x, y_{<t}))$ in nats
    /// (`[C]`).
    pub entropies: Vec<f32>,
    /// Whether generation terminated on a configured stop/EOS token.
    pub finished_eos: bool,
}

impl GeneratedRollout {
    /// Converts this rollout directly into a prompt-masked [`CausalExample`] using the exact
    /// sampled token IDs (zero re-tokenization drift).
    ///
    /// # Errors
    ///
    /// Propagates [`CausalExample::from_prompt_completion`] validation errors.
    pub fn to_causal_example(&self) -> Result<CausalExample> {
        CausalExample::from_prompt_completion(&self.prompt_ids, &self.completion_ids, 0)
    }

    /// Mean Shannon entropy across generated tokens.
    #[must_use]
    pub fn mean_entropy(&self) -> f64 {
        if self.entropies.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.entropies.iter().map(|&e| f64::from(e)).sum();
        #[allow(clippy::cast_precision_loss)]
        {
            sum / (self.entropies.len() as f64)
        }
    }
}

/// Result of sampling one token from raw logits in FP64.
#[derive(Debug, Clone, Copy)]
pub struct SampledToken {
    /// Selected token ID.
    pub token_id: u32,
    /// Exact log-probability of `token_id` under the unwarped (`T=1`) or temperature-scaled
    /// categorical distribution used for importance sampling.
    pub logprob: f32,
    /// Exact Shannon entropy $H(p)$ of the sampling distribution in nats.
    pub entropy: f32,
}

/// Samples one token from raw BF16/FP32 logits `[V]` in FP64 with exact `temperature`, `top_k`,
/// and `top_p` filtering, returning `(token_id, exact_logprob, exact_entropy)`.
///
/// # Errors
///
/// Returns [`LmTrainError::InvalidInput`] if `logits` is empty or parameters are invalid.
#[allow(clippy::cast_possible_truncation)]
pub fn sample_from_logits_f64(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
) -> Result<SampledToken> {
    if logits.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "logits must be non-empty".to_owned(),
        ));
    }
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(LmTrainError::InvalidInput(format!(
            "temperature must be finite and >= 0, got {}",
            params.temperature
        )));
    }

    // Compute exact unwarped log-softmax (used for greedy argmax & exact policy logprob when T=1)
    let temp = if params.temperature == 0.0 {
        1.0_f64
    } else {
        f64::from(params.temperature)
    };
    let inv_t = 1.0_f64 / temp;

    let mut max_s = f64::NEG_INFINITY;
    let mut argmax_idx = 0_usize;
    for (i, &z) in logits.iter().enumerate() {
        let s = f64::from(z) * inv_t;
        if s > max_s {
            max_s = s;
            argmax_idx = i;
        }
    }

    let mut sum_exp = 0.0_f64;
    for &z in logits {
        sum_exp += (f64::from(z) * inv_t - max_s).exp();
    }
    let lse = max_s + sum_exp.max(1e-300).ln();

    // Exact Shannon entropy over full distribution at active temperature
    let mut entropy = 0.0_f64;
    for &z in logits {
        let lp = f64::from(z) * inv_t - lse;
        let p = lp.exp();
        if p > 0.0 {
            entropy -= p * lp;
        }
    }

    if params.temperature == 0.0 {
        let lp = f64::from(logits[argmax_idx]) * inv_t - lse;
        return Ok(SampledToken {
            token_id: argmax_idx as u32,
            logprob: lp as f32,
            entropy: entropy as f32,
        });
    }

    // Fast path: full-distribution sampling (no top_k / top_p truncation)
    let use_filter = (params.top_k > 0 && params.top_k < logits.len())
        || (params.top_p > 0.0 && params.top_p < 1.0);
    if !use_filter {
        let u = rng.next_f64();
        let mut cdf = 0.0_f64;
        let mut chosen = logits.len() - 1;
        for (i, &z) in logits.iter().enumerate() {
            let p = (f64::from(z) * inv_t - lse).exp();
            cdf += p;
            if u < cdf {
                chosen = i;
                break;
            }
        }
        let lp = f64::from(logits[chosen]) * inv_t - lse;
        return Ok(SampledToken {
            token_id: chosen as u32,
            logprob: lp as f32,
            entropy: entropy as f32,
        });
    }

    // Filtered top-k / top-p sampling: sort candidates by descending logit
    let mut cands: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &z)| (i, (f64::from(z) * inv_t - lse).exp()))
        .collect();
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if params.top_k > 0 && params.top_k < cands.len() {
        cands.truncate(params.top_k);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0_f64;
        let mut keep = 0_usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= f64::from(params.top_p) {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let renorm: f64 = cands.iter().map(|&(_, p)| p).sum::<f64>().max(1e-300);
    let u = rng.next_f64() * renorm;
    let mut cdf = 0.0_f64;
    let mut chosen = cands[0].0;
    let mut chosen_p = cands[0].1;
    for &(idx, p) in &cands {
        cdf += p;
        if u < cdf {
            chosen = idx;
            chosen_p = p;
            break;
        }
    }
    let warped_lp = (chosen_p / renorm).max(1e-300).ln();
    let mut warped_ent = 0.0_f64;
    for &(_, p) in &cands {
        let q = p / renorm;
        if q > 0.0 {
            warped_ent -= q * q.ln();
        }
    }
    Ok(SampledToken {
        token_id: chosen as u32,
        logprob: warped_lp as f32,
        entropy: warped_ent as f32,
    })
}
