//! Shared integration test helpers for `tensa-strands-decider`.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

pub mod ckpt;
pub mod config;
pub mod fixtures;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;

use std::path::Path;

use tensa_strands_decider::{
    AdvantageMode, exact_expected_reward_loss_and_grad, grpo_loss_and_grad,
    rl_train::{GrpoGradOutput, compute_advantages, policy_log_probs_f64},
};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Deterministic SplitMix64 PRNG for fixed-seed RL rollout sampling on CPU.
#[derive(Clone, Debug)]
pub struct DetRng(u64);

impl DetRng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    pub fn sample(&mut self, probs: &[f64]) -> usize {
        let u = self.next_f64();
        let mut cdf = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            cdf += p;
            if u < cdf {
                return i;
            }
        }
        probs.len().saturating_sub(1)
    }
}

pub fn f32_le_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn max_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

pub fn max_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

pub fn tamper_last_byte(path: &Path, mask: u8) -> TestResult {
    let mut bytes = std::fs::read(path)?;
    if let Some(last) = bytes.last_mut() {
        *last ^= mask;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

pub fn ref_log_probs_f32(
    logits: &[f32],
    softcap: f32,
    temp: f32,
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let (_, lp, _) = policy_log_probs_f64(logits, softcap, temp)?;
    Ok(lp.into_iter().map(|v| v as f32).collect())
}

/// Evaluates `grpo_loss_and_grad` with default `softcap=30.0`, `temp=1.0`, `weight=1.0`.
pub fn grpo_eval(
    logits: &[f32],
    ref_lp: &[f32],
    actions: &[usize],
    old_lp: &[f32],
    advantages: &[f32],
    eps_low: f32,
    eps_high: f32,
    kl_coef: f32,
    entropy_coef: f32,
) -> Result<GrpoGradOutput, Box<dyn std::error::Error>> {
    Ok(grpo_loss_and_grad(
        logits,
        ref_lp,
        actions,
        old_lp,
        advantages,
        30.0,
        1.0,
        eps_low,
        eps_high,
        kl_coef,
        entropy_coef,
        1.0,
    )?)
}

/// Evaluates `exact_expected_reward_loss_and_grad` with default `softcap=30.0`, `temp=1.0`,
/// `weight=1.0`.
pub fn exact_rl_eval(
    logits: &[f32],
    ref_lp: &[f32],
    rewards: &[f32],
    kl_coef: f32,
    entropy_coef: f32,
) -> Result<GrpoGradOutput, Box<dyn std::error::Error>> {
    Ok(exact_expected_reward_loss_and_grad(
        logits,
        ref_lp,
        rewards,
        30.0,
        1.0,
        kl_coef,
        entropy_coef,
        1.0,
    )?)
}

/// Runs `steps` gradient-descent updates on `logits` using `exact_rl_eval`.
pub fn run_exact_rl_gd(
    logits: &mut [f32],
    ref_lp: &[f32],
    rewards: &[f32],
    kl_coef: f32,
    entropy_coef: f32,
    lr: f32,
    steps: usize,
    assert_monotonic: bool,
) -> TestResult {
    let mut prev_loss = f64::INFINITY;
    for step in 0..steps {
        let out = exact_rl_eval(logits, ref_lp, rewards, kl_coef, entropy_coef)?;
        if assert_monotonic {
            assert!(
                out.total_loss <= prev_loss + 1e-6,
                "step {step} loss did not decrease monotonically: {} > {prev_loss}",
                out.total_loss
            );
        }
        prev_loss = out.total_loss;
        for (z, &g) in logits.iter_mut().zip(&out.d_logits_raw) {
            *z -= lr * g;
        }
    }
    Ok(())
}

/// Runs `steps` sampled on-policy GRPO/RLOO gradient-descent updates with a deterministic PRNG.
pub fn run_sampled_grpo_gd(
    logits: &mut [f32],
    ref_lp: &[f32],
    rewards_table: &[f32],
    mode: AdvantageMode,
    group_size: usize,
    kl_coef: f32,
    lr: f32,
    steps: usize,
    seed: u64,
) -> TestResult {
    let mut rng = DetRng::new(seed);
    for _ in 0..steps {
        let (probs, lp, _) = policy_log_probs_f64(logits, 30.0, 1.0)?;
        let (mut actions, mut old_lp, mut rewards) = (
            Vec::with_capacity(group_size),
            Vec::with_capacity(group_size),
            Vec::with_capacity(group_size),
        );
        for _ in 0..group_size {
            let a = rng.sample(&probs);
            actions.push(a);
            old_lp.push(lp[a] as f32);
            rewards.push(rewards_table[a]);
        }
        let adv = compute_advantages(&rewards, mode);
        let out = grpo_eval(
            logits, ref_lp, &actions, &old_lp, &adv, 0.2, 0.2, kl_coef, 0.0,
        )?;
        for (z, &g) in logits.iter_mut().zip(&out.d_logits_raw) {
            *z -= lr * g;
        }
    }
    Ok(())
}
