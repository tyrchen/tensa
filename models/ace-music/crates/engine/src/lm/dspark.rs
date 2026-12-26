//! `DSpark` 5-layer speculative drafter configuration and exact speculative verification /
//! acceptance-rejection algorithm (`clade:RES-186` §3).

use crate::lm::{
    error::{LmError, LmResult},
    sampler::DeterministicRng,
};

/// Configuration for the 5-layer `DSpark` draft model (`drafter/config.json`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DSparkConfig {
    /// Draft transformer layers (`5`).
    pub num_layers: usize,
    /// Model hidden dimension (`2048`).
    pub hidden_size: usize,
    /// Query attention heads (`8`, no output gate).
    pub num_q_heads: usize,
    /// Key/Value attention heads (`2`).
    pub num_kv_heads: usize,
    /// Per-head dimension (`256`, 100% `RoPE`).
    pub head_dim: usize,
    /// Maximum speculative block length (`8`).
    pub block_size: usize,
    /// Low-rank Markov head inner rank (`256`).
    pub markov_rank: usize,
    /// Mask token ID filling slots `1..block_size` (`248_077`).
    pub mask_token_id: u32,
    /// Logical target layer tap indices feeding `fc [2048, 10240]`.
    pub target_taps: [usize; 5],
}

impl DSparkConfig {
    /// Upstream `ACE-Music-V1-Flash` default `DSpark` configuration for loop depth 2.
    #[must_use]
    pub const fn flash_default() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 2_048,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            block_size: 8,
            markov_rank: 256,
            mask_token_id: 248_077,
            target_taps: [1, 8, 15, 22, 29],
        }
    }
}

/// Outcome of one lossless speculative verification round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    /// Number of drafted tokens accepted (`0..=draft_tokens.len()`).
    pub accepted_count: usize,
    /// Next anchor token (either redrawn from `norm(max(0, p - q))` or bonus from `p[k]`).
    pub next_anchor: u32,
}

/// Performs exact lossless speculative rejection sampling matching upstream
/// `acemusic/backend/mlx/batch_round.py:85-129` (`clade:RES-186` §3.2):
///
/// - For each drafted token `d_i` (`i in 0..k`), draws `u ~ U(0, 1)` and accepts while `u < min(1,
///   p_i(d_i) / max(q_i(d_i), 1e-9))`.
/// - On first rejection at `i`, redraws `next_anchor` from `norm(max(0, p_i - q_i))`.
/// - If all `k` draft tokens are accepted, samples bonus token from `p_k`.
///
/// # Errors
/// Returns [`LmError::NumericalInstability`] if distributions are malformed or lengths mismatch.
pub fn verify_speculative_block(
    draft_tokens: &[u32],
    draft_dists: &[Vec<(u32, f32)>],
    target_dists: &[Vec<(u32, f32)>],
    rng: &mut DeterministicRng,
) -> LmResult<VerifyOutcome> {
    let k = draft_tokens.len();
    if draft_dists.len() != k || target_dists.len() != k + 1 {
        return Err(LmError::NumericalInstability(format!(
            "speculative verify length mismatch: draft_tokens={k}, draft_dists={}, target_dists={}",
            draft_dists.len(),
            target_dists.len()
        )));
    }

    let mut accepted = 0usize;
    for i in 0..k {
        let Some(&tok) = draft_tokens.get(i) else {
            break;
        };
        let Some(q_dist) = draft_dists.get(i) else {
            break;
        };
        let Some(p_dist) = target_dists.get(i) else {
            break;
        };

        let q_prob = lookup_prob(q_dist, tok);
        let p_prob = lookup_prob(p_dist, tok);
        let ratio = (p_prob / q_prob.max(1e-9)).min(1.0);
        let u = rng.next_f32();
        if u < ratio {
            accepted += 1;
        } else {
            let next_anchor = sample_residual(p_dist, q_dist, rng)?;
            return Ok(VerifyOutcome {
                accepted_count: accepted,
                next_anchor,
            });
        }
    }

    let Some(bonus_dist) = target_dists.get(k) else {
        return Err(LmError::NumericalInstability(
            "missing target bonus distribution".to_owned(),
        ));
    };
    let next_anchor = sample_categorical(bonus_dist, rng)?;
    Ok(VerifyOutcome {
        accepted_count: accepted,
        next_anchor,
    })
}

fn lookup_prob(dist: &[(u32, f32)], token_id: u32) -> f32 {
    dist.iter()
        .find(|&&(id, _)| id == token_id)
        .map_or(0.0, |&(_, p)| p)
}

fn sample_categorical(dist: &[(u32, f32)], rng: &mut DeterministicRng) -> LmResult<u32> {
    if dist.is_empty() {
        return Err(LmError::NumericalInstability(
            "empty target distribution".to_owned(),
        ));
    }
    let u = f64::from(rng.next_f32());
    let mut acc = 0.0f64;
    for &(id, p) in dist {
        acc += f64::from(p);
        if u < acc {
            return Ok(id);
        }
    }
    dist.last()
        .map(|&(id, _)| id)
        .ok_or_else(|| LmError::NumericalInstability("empty categorical dist".to_owned()))
}

fn sample_residual(
    p_dist: &[(u32, f32)],
    q_dist: &[(u32, f32)],
    rng: &mut DeterministicRng,
) -> LmResult<u32> {
    let mut residual = Vec::with_capacity(p_dist.len());
    let mut total = 0.0f64;
    for &(id, p) in p_dist {
        let q = lookup_prob(q_dist, id);
        let diff = (p - q).max(0.0);
        if diff > 0.0 {
            total += f64::from(diff);
            residual.push((id, diff));
        }
    }
    if total <= 0.0 || residual.is_empty() {
        return sample_categorical(p_dist, rng);
    }
    for (_, p) in &mut residual {
        #[allow(clippy::cast_possible_truncation)]
        {
            *p = (f64::from(*p) / total) as f32;
        }
    }
    sample_categorical(&residual, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_accept_all_when_draft_matches_target_exactly() {
        let dist = vec![(10u32, 0.7f32), (11, 0.3)];
        let draft_tokens = vec![10u32, 11];
        let draft_dists = vec![dist.clone(), dist.clone()];
        let target_dists = vec![dist.clone(), dist.clone(), vec![(42u32, 1.0f32)]];
        let mut rng = DeterministicRng::new(123);

        let res = verify_speculative_block(&draft_tokens, &draft_dists, &target_dists, &mut rng);
        assert!(res.is_ok());
        if let Ok(out) = res {
            assert_eq!(out.accepted_count, 2);
            assert_eq!(out.next_anchor, 42);
        }
    }

    #[test]
    fn test_should_preserve_exact_target_distribution_under_rejection_sampling() {
        // Empirical test: q = (0.8, 0.2), p = (0.3, 0.7) -> output token must follow p closely.
        let q = vec![(0u32, 0.8f32), (1, 0.2)];
        let p = vec![(0u32, 0.3f32), (1, 0.7)];
        let bonus = vec![(99u32, 1.0f32)];
        let mut rng = DeterministicRng::new(777);

        let trials = 20_000usize;
        let mut count_one = 0usize;
        for _ in 0..trials {
            let d0 = u32::from(rng.next_f32() >= 0.8);
            let out = verify_speculative_block(
                &[d0],
                std::slice::from_ref(&q),
                &[p.clone(), bonus.clone()],
                &mut rng,
            );
            assert!(out.is_ok());
            if let Ok(out) = out {
                let emitted = if out.accepted_count == 1 {
                    d0
                } else {
                    out.next_anchor
                };
                if emitted == 1 {
                    count_one += 1;
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let freq = count_one as f64 / trials as f64;
        assert!(
            (freq - 0.7).abs() < 0.02,
            "speculative sampling drifted from target p(1)=0.7: got {freq}"
        );
    }
}
