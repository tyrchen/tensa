//! Next-generation single-GPU RLVR policy losses & DAPO stability primitives (`clade:DES-557`,
//! `clade:PLAN-128` Phase 1.1):
//! - **DAPO**: Asymmetric Clip-Higher (`eps_low = 0.20`, `eps_high = 0.28`), Dynamic Sampling
//!   (skipping zero-variance groups), and Overlong Soft Reward Shaping.
//! - **GSPO** (Group Sequence Policy Optimization): sequence-level length-normalized importance
//!   ratio with exact chain-rule per-token gradients, stabilizing MoE router activations.
//! - **CISPO** (Clipped IS-Weight Policy Optimization): clips stop-gradient importance weights
//!   directly instead of zeroing objective gradients, preventing token gradient starvation.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;

use crate::{
    error::{LmTrainError, Result},
    rl::GrpoSeqGrad,
};

/// Policy-gradient surrogate family for single-GPU RLVR (`clade:DES-557` §1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyLossKind {
    /// Per-token clipped surrogate (standard GRPO / DAPO when `clip_eps_high > clip_eps_low`).
    #[default]
    Grpo,
    /// Sequence-level length-normalized importance ratio (MoE-friendly GSPO).
    Gspo,
    /// Clipped stop-gradient importance weights (non-vanishing gradient CISPO).
    Cispo,
}

/// DAPO Overlong Soft Reward Shaping configuration preventing length exploitation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OverlongShapingConfig {
    /// Number of trailing tokens before `max_new_tokens` over which the soft penalty ramps
    /// linearly (`0` disables overlong shaping).
    pub buffer_tokens: usize,
    /// Maximum penalty subtracted from raw reward at `completion_len >= max_new_tokens` or on
    /// truncation without EOS (must be `>= 0.0`, e.g. `0.5`).
    pub max_penalty: f32,
}

impl Default for OverlongShapingConfig {
    fn default() -> Self {
        Self {
            buffer_tokens: 0,
            max_penalty: 0.0,
        }
    }
}

impl OverlongShapingConfig {
    /// Recommended DAPO soft-shaping defaults for long reasoning traces.
    #[must_use]
    pub fn dapo(max_new_tokens: usize) -> Self {
        let buffer = (max_new_tokens / 4).max(1).min(max_new_tokens);
        Self {
            buffer_tokens: buffer,
            max_penalty: 0.5,
        }
    }
}

/// Applies DAPO Overlong Soft Reward Shaping to `raw_reward`.
///
/// - When `cfg.buffer_tokens == 0` or `cfg.max_penalty <= 0.0`, returns `raw_reward` unchanged.
/// - When `!finished_eos && completion_len >= max_new_tokens`, subtracts full `cfg.max_penalty`.
/// - When `completion_len` lies inside `[max_new_tokens - eff_buffer, max_new_tokens]` (where
///   `eff_buffer = cfg.buffer_tokens.min(max_new_tokens)`), subtracts a linearly interpolated
///   fraction of `cfg.max_penalty`.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn apply_overlong_soft_shaping(
    raw_reward: f32,
    completion_len: usize,
    max_new_tokens: usize,
    finished_eos: bool,
    cfg: OverlongShapingConfig,
) -> f32 {
    if cfg.buffer_tokens == 0
        || !cfg.max_penalty.is_finite()
        || cfg.max_penalty <= 0.0
        || max_new_tokens == 0
    {
        return raw_reward;
    }
    if !finished_eos && completion_len >= max_new_tokens {
        return raw_reward - cfg.max_penalty;
    }
    let eff_buffer = cfg.buffer_tokens.min(max_new_tokens);
    let threshold = max_new_tokens.saturating_sub(eff_buffer);
    if completion_len <= threshold {
        return raw_reward;
    }
    let excess = (completion_len - threshold).min(eff_buffer) as f64;
    let frac = excess / (eff_buffer as f64);
    (f64::from(raw_reward) - frac * f64::from(cfg.max_penalty)) as f32
}

/// Computes exact analytical per-token policy loss & log-prob gradient coefficients for
/// `Grpo` (including DAPO Clip-Higher), `Gspo` (sequence-level), or `Cispo` (clipped IS weight),
/// plus Schulman k3 KL regularization in FP64.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on mismatched lengths or non-finite parameters.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub fn compute_policy_token_coeffs(
    kind: PolicyLossKind,
    cur_lps: &[f32],
    sample_lps: &[f32],
    ref_lps: &[f32],
    targets: &[u32],
    advantage: f32,
    clip_eps_low: f32,
    clip_eps_high: f32,
    kl_coef: f32,
    inv_total_tokens: f32,
) -> Result<GrpoSeqGrad> {
    let s = targets.len();
    if cur_lps.len() != s || ref_lps.len() != s {
        return Err(LmTrainError::InvalidInput(format!(
            "cur_lps ({}) and ref_lps ({}) must match targets ({s})",
            cur_lps.len(),
            ref_lps.len()
        )));
    }
    if !advantage.is_finite()
        || !clip_eps_low.is_finite()
        || clip_eps_low < 0.0
        || !clip_eps_high.is_finite()
        || clip_eps_high < 0.0
        || !kl_coef.is_finite()
        || kl_coef < 0.0
        || !inv_total_tokens.is_finite()
        || inv_total_tokens < 0.0
    {
        return Err(LmTrainError::InvalidInput(
            "policy loss scalars must be finite and non-negative (advantage finite)".to_owned(),
        ));
    }

    // Collect supervised token positions & validate exact `sample_lps` length up front.
    let mut comp_positions: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(sample_lps.len());
    let mut diff_sum = 0.0_f64;
    let mut diff_max = 0.0_f64;
    for t in 0..s {
        if targets[t] == CCE_IGNORE_INDEX {
            continue;
        }
        let old_lp = sample_lps
            .get(comp_positions.len())
            .copied()
            .ok_or_else(|| {
                LmTrainError::InvalidInput(format!(
                    "sample_lps len ({}) smaller than supervised token count",
                    sample_lps.len()
                ))
            })?;
        let cur = f64::from(cur_lps[t]);
        let old = f64::from(old_lp);
        let r_lp = f64::from(ref_lps[t]);
        let diff = (cur - old).abs();
        diff_sum += diff;
        if diff > diff_max {
            diff_max = diff;
        }
        comp_positions.push((t, cur, old, r_lp));
    }
    if sample_lps.len() != comp_positions.len() {
        return Err(LmTrainError::InvalidInput(format!(
            "sample_lps len ({}) must equal supervised token count ({})",
            sample_lps.len(),
            comp_positions.len()
        )));
    }

    let c_len = comp_positions.len();
    let n_f = c_len.max(1) as f64;
    let adv = f64::from(advantage);
    let lo = (1.0_f64 - f64::from(clip_eps_low)).max(0.0);
    let hi = (1.0_f64 + f64::from(clip_eps_high)).max(lo);
    let beta = f64::from(kl_coef);
    let inv_n = f64::from(inv_total_tokens);

    let mut token_coeffs = vec![0.0_f32; s];
    let mut pg_loss_sum = 0.0_f64;
    let mut kl_sum = 0.0_f64;
    let mut clipped = 0_usize;

    match kind {
        PolicyLossKind::Grpo => {
            for &(t, cur, old, r_lp) in &comp_positions {
                let raw_log_ratio = cur - old;
                let exp_clamped = !(-20.0..=20.0).contains(&raw_log_ratio);
                let ratio = raw_log_ratio.clamp(-20.0, 20.0).exp();
                let clipped_ratio = ratio.clamp(lo, hi);
                let obj_unclipped = ratio * adv;
                let obj_clipped = clipped_ratio * adv;
                let (pg_t, d_pg_d_cur) = if obj_clipped < obj_unclipped {
                    clipped += 1;
                    (-obj_clipped, 0.0_f64)
                } else if exp_clamped {
                    (-obj_unclipped, 0.0_f64)
                } else {
                    (-obj_unclipped, -ratio * adv)
                };
                let (kl_t, d_kl_d_cur) = schulman_k3_kl(cur, r_lp);
                pg_loss_sum += pg_t;
                kl_sum += kl_t;
                token_coeffs[t] = (inv_n * (d_pg_d_cur + beta * d_kl_d_cur)) as f32;
            }
        }
        PolicyLossKind::Gspo => {
            // Token-weighted sequence-level importance ratio (GSPO):
            // log_ratio_seq = (1 / C) * sum_t (cur_t - old_t)
            // L_pg = -C * min(rho_seq * A, clip(rho_seq, lo, hi) * A)
            // When unclipped: d(L_pg) / d(cur_t) = -rho_seq * A (matches inv_total_tokens scale).
            let mean_log_ratio = if c_len == 0 {
                0.0
            } else {
                comp_positions
                    .iter()
                    .map(|&(_, cur, old, _)| cur - old)
                    .sum::<f64>()
                    / n_f
            };
            let exp_clamped = !(-20.0..=20.0).contains(&mean_log_ratio);
            let seq_ratio = mean_log_ratio.clamp(-20.0, 20.0).exp();
            let seq_clipped = seq_ratio.clamp(lo, hi);
            let obj_unclipped = seq_ratio * adv;
            let obj_clipped = seq_clipped * adv;
            let (pg_per_tok, d_pg_per_tok) = if obj_clipped < obj_unclipped {
                clipped = c_len;
                (-obj_clipped, 0.0_f64)
            } else if exp_clamped {
                (-obj_unclipped, 0.0_f64)
            } else {
                (-obj_unclipped, -seq_ratio * adv)
            };

            for &(t, cur, _old, r_lp) in &comp_positions {
                let (kl_t, d_kl_d_cur) = schulman_k3_kl(cur, r_lp);
                pg_loss_sum += pg_per_tok;
                kl_sum += kl_t;
                token_coeffs[t] = (inv_n * (d_pg_per_tok + beta * d_kl_d_cur)) as f32;
            }
        }
        PolicyLossKind::Cispo => {
            // Clipped IS-weight policy optimization (stop-gradient on clipped ratio):
            // w_t = sg(clip(exp(cur_t - old_t), lo, hi))
            // L_pg_t = -w_t * A * cur_t  =>  d(L_pg_t)/d(cur_t) = -w_t * A (never vanishes!)
            for &(t, cur, old, r_lp) in &comp_positions {
                let ratio = (cur - old).clamp(-20.0, 20.0).exp();
                let w_clipped = ratio.clamp(lo, hi);
                if (w_clipped - ratio).abs() > 1e-12 {
                    clipped += 1;
                }
                let pg_t = -w_clipped * adv * cur;
                let d_pg_d_cur = -w_clipped * adv;
                let (kl_t, d_kl_d_cur) = schulman_k3_kl(cur, r_lp);
                pg_loss_sum += pg_t;
                kl_sum += kl_t;
                token_coeffs[t] = (inv_n * (d_pg_d_cur + beta * d_kl_d_cur)) as f32;
            }
        }
    }

    let total_loss = inv_n * (pg_loss_sum + beta * kl_sum);
    Ok(GrpoSeqGrad {
        token_coeffs,
        total_loss,
        pg_loss: inv_n * pg_loss_sum,
        mean_kl: kl_sum / n_f,
        mean_sample_train_diff: diff_sum / n_f,
        max_sample_train_diff: diff_max,
        clip_fraction: (clipped as f64) / n_f,
        num_tokens: c_len,
    })
}

fn schulman_k3_kl(cur: f64, ref_lp: f64) -> (f64, f64) {
    let delta = (ref_lp - cur).clamp(-20.0, 20.0);
    let exp_delta = delta.exp();
    (exp_delta - delta - 1.0, 1.0 - exp_delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gspo_cispo_dapo_clip_higher_and_overlong_shaping() {
        let targets = vec![CCE_IGNORE_INDEX, 5, 7, 9, CCE_IGNORE_INDEX];
        let cur = vec![0.0_f32, -1.2, -0.8, -2.1, 0.0];
        let sample = vec![-1.15_f32, -0.85, -2.0];
        let ref_lp = vec![0.0_f32, -1.5, -0.6, -1.9, 0.0];
        let eps = 1e-4_f32;

        // 1. GSPO analytical gradient matches finite differences on all completion tokens.
        let gspo = compute_policy_token_coeffs(
            PolicyLossKind::Gspo,
            &cur,
            &sample,
            &ref_lp,
            &targets,
            0.8,
            0.20,
            0.28,
            0.04,
            1.0 / 3.0,
        )
        .expect("gspo");
        for t in [1_usize, 2, 3] {
            let mut plus = cur.clone();
            let mut minus = cur.clone();
            plus[t] += eps;
            minus[t] -= eps;
            let lp = compute_policy_token_coeffs(
                PolicyLossKind::Gspo,
                &plus,
                &sample,
                &ref_lp,
                &targets,
                0.8,
                0.20,
                0.28,
                0.04,
                1.0 / 3.0,
            )
            .expect("plus")
            .total_loss;
            let lm = compute_policy_token_coeffs(
                PolicyLossKind::Gspo,
                &minus,
                &sample,
                &ref_lp,
                &targets,
                0.8,
                0.20,
                0.28,
                0.04,
                1.0 / 3.0,
            )
            .expect("minus")
            .total_loss;
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (f64::from(gspo.token_coeffs[t]) - fd).abs() < 1e-3,
                "GSPO grad mismatch at t={t}: got={}, fd={fd}",
                gspo.token_coeffs[t]
            );
        }

        // 2. CISPO retains non-zero capped gradient even when ratio exceeds upper clip bound.
        let far_cur = vec![0.0_f32, -0.2, -0.8, -2.1, 0.0]; // ratio at t=1 is exp(0.95) ~ 2.58 > 1.28
        let cispo = compute_policy_token_coeffs(
            PolicyLossKind::Cispo,
            &far_cur,
            &sample,
            &ref_lp,
            &targets,
            1.0,
            0.20,
            0.28,
            0.0,
            1.0 / 3.0,
        )
        .expect("cispo");
        assert!(cispo.clip_fraction > 0.0);
        // Expected coeff at t=1: (1/3) * (-1.28 * 1.0)
        assert!((f64::from(cispo.token_coeffs[1]) - (-1.28 / 3.0)).abs() < 1e-5);

        // 3. DAPO Clip-Higher allows ratio = 1.24 unclipped when eps_high = 0.28 (unlike 0.20).
        let mid_cur = vec![0.0_f32, -0.935, -0.85, -2.0, 0.0]; // exp(0.215) ~ 1.24
        let dapo = compute_policy_token_coeffs(
            PolicyLossKind::Grpo,
            &mid_cur,
            &sample,
            &ref_lp,
            &targets,
            1.0,
            0.20,
            0.28,
            0.0,
            1.0 / 3.0,
        )
        .expect("dapo");
        assert_eq!(dapo.clip_fraction, 0.0);

        // 4. Overlong soft reward shaping smoothly ramps inside buffer and penalizes truncation.
        let cfg = OverlongShapingConfig {
            buffer_tokens: 40,
            max_penalty: 0.4,
        };
        assert!((apply_overlong_soft_shaping(1.0, 60, 128, true, cfg) - 1.0).abs() < 1e-6);
        assert!((apply_overlong_soft_shaping(1.0, 108, 128, true, cfg) - 0.8).abs() < 1e-5);
        assert!((apply_overlong_soft_shaping(1.0, 128, 128, false, cfg) - 0.6).abs() < 1e-6);

        // 5. Buffer clamping when buffer_tokens > max_new_tokens and NaN/length rejection.
        let wide_buf = OverlongShapingConfig {
            buffer_tokens: 200,
            max_penalty: 0.5,
        };
        assert!((apply_overlong_soft_shaping(1.0, 100, 100, true, wide_buf) - 0.5).abs() < 1e-6);
        assert!(
            compute_policy_token_coeffs(
                PolicyLossKind::Grpo,
                &cur,
                &sample,
                &ref_lp,
                &targets,
                f32::NAN,
                0.20,
                0.28,
                0.0,
                1.0 / 3.0,
            )
            .is_err()
        );
        assert!(
            compute_policy_token_coeffs(
                PolicyLossKind::Grpo,
                &cur,
                &sample,
                &ref_lp,
                &targets,
                1.0,
                0.20,
                f32::NAN,
                0.0,
                1.0 / 3.0,
            )
            .is_err()
        );
        let extra_sample = vec![-1.15_f32, -0.85, -2.0, -0.5];
        assert!(
            compute_policy_token_coeffs(
                PolicyLossKind::Grpo,
                &cur,
                &extra_sample,
                &ref_lp,
                &targets,
                1.0,
                0.20,
                0.28,
                0.0,
                1.0 / 3.0,
            )
            .is_err()
        );
    }
}
