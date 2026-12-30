//! `DSpark` 5-layer speculative drafter configuration and exact speculative verification /
//! acceptance-rejection algorithm (`clade:RES-186` §3).

use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

use serde::Deserialize;

use crate::{
    core::{LoopDepth, Stage},
    lm::{
        error::{LmError, LmResult},
        sampler::DeterministicRng,
    },
};

const MAX_DRAFTER_CONFIG_BYTES: u64 = 1024 * 1024;

/// Configuration for the 5-layer `DSpark` draft model (`drafter/config.json`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DSparkConfig {
    /// Draft transformer layers (`5`).
    pub num_layers: usize,
    /// Model hidden dimension (`2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size (`6144`).
    pub intermediate_size: usize,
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
    /// Vocabulary size (`280_845`).
    pub vocab_size: usize,
    /// Plain Qwen3 `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base frequency (`10_000_000.0`).
    pub rope_theta: f32,
    /// Context KV cache capacity (`24_576`).
    pub max_seq_len: usize,
    /// Logical target layer tap indices feeding `fc [2048, 10240]`.
    pub target_taps: [usize; 5],
}

#[derive(Debug, Deserialize)]
struct RawRopeParams {
    rope_theta: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawDSparkConfig {
    num_hidden_layers: Option<usize>,
    hidden_size: Option<usize>,
    intermediate_size: Option<usize>,
    num_attention_heads: Option<usize>,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    block_size: Option<usize>,
    markov_rank: Option<usize>,
    mask_token_id: Option<u32>,
    vocab_size: Option<usize>,
    rms_norm_eps: Option<f32>,
    rope_parameters: Option<RawRopeParams>,
    target_layer_ids: Option<Vec<usize>>,
    target_layer_ids_by_depth: Option<BTreeMap<String, Vec<usize>>>,
}

impl DSparkConfig {
    /// Upstream `ACE-Music-V1-Flash` default `DSpark` configuration for loop depth 2.
    #[must_use]
    pub const fn flash_default() -> Self {
        Self::for_loop_depth(LoopDepth::Two)
    }

    /// Upstream `ACE-Music-V1-Flash` `DSpark` configuration with exact per-depth logical taps.
    #[must_use]
    pub const fn for_loop_depth(depth: LoopDepth) -> Self {
        Self {
            num_layers: 5,
            hidden_size: 2_048,
            intermediate_size: 6_144,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            block_size: 8,
            markov_rank: 256,
            mask_token_id: 248_077,
            vocab_size: 280_845,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            max_seq_len: 24_576,
            target_taps: depth.default_drafter_taps(),
        }
    }

    /// Parses `drafter/config.json` and resolves exact `target_layer_ids_by_depth` for `depth`.
    ///
    /// # Errors
    /// Returns [`LmError::Config`] if the file cannot be read, parsed, or has invalid taps.
    #[allow(clippy::disallowed_types)] // Synchronous checkpoint config load inside blocking loader
    pub fn from_json_file(path: &Path, depth: LoopDepth) -> LmResult<Self> {
        let file = File::open(path).map_err(|e| {
            LmError::Config(format!(
                "failed opening drafter config '{}': {e}",
                path.display()
            ))
        })?;
        let mut bytes = Vec::new();
        file.take(MAX_DRAFTER_CONFIG_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| {
                LmError::Config(format!(
                    "failed reading drafter config '{}': {e}",
                    path.display()
                ))
            })?;
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_DRAFTER_CONFIG_BYTES {
            return Err(LmError::Config(format!(
                "drafter config '{}' exceeds {MAX_DRAFTER_CONFIG_BYTES} bytes",
                path.display()
            )));
        }
        let raw: RawDSparkConfig = serde_json::from_slice(&bytes).map_err(|e| {
            LmError::Config(format!("invalid drafter config '{}': {e}", path.display()))
        })?;
        let base = Self::for_loop_depth(depth);
        let depth_key = (depth as u8).to_string();
        let taps_vec = raw
            .target_layer_ids_by_depth
            .as_ref()
            .and_then(|m| m.get(&depth_key))
            .or(raw.target_layer_ids.as_ref());
        let target_taps = if let Some(v) = taps_vec {
            let logical_limit = depth.logical_layers();
            if v.len() != 5 || v.iter().any(|&idx| idx >= logical_limit) {
                return Err(LmError::Config(format!(
                    "invalid drafter target_layer_ids {v:?} for loop depth {depth:?} (max \
                     {logical_limit})"
                )));
            }
            [v[0], v[1], v[2], v[3], v[4]]
        } else {
            base.target_taps
        };
        Ok(Self {
            num_layers: raw.num_hidden_layers.unwrap_or(base.num_layers),
            hidden_size: raw.hidden_size.unwrap_or(base.hidden_size),
            intermediate_size: raw.intermediate_size.unwrap_or(base.intermediate_size),
            num_q_heads: raw.num_attention_heads.unwrap_or(base.num_q_heads),
            num_kv_heads: raw.num_key_value_heads.unwrap_or(base.num_kv_heads),
            head_dim: raw.head_dim.unwrap_or(base.head_dim),
            block_size: raw.block_size.unwrap_or(base.block_size),
            markov_rank: raw.markov_rank.unwrap_or(base.markov_rank),
            mask_token_id: raw.mask_token_id.unwrap_or(base.mask_token_id),
            vocab_size: raw.vocab_size.unwrap_or(base.vocab_size),
            rms_norm_eps: raw.rms_norm_eps.unwrap_or(base.rms_norm_eps),
            rope_theta: raw
                .rope_parameters
                .and_then(|r| r.rope_theta)
                .unwrap_or(base.rope_theta),
            max_seq_len: base.max_seq_len,
            target_taps,
        })
    }

    /// Optimal number of drafted tokens per speculative round for `stage` (matching upstream
    /// `DRAFT_CAP`: `7` for Plan/ABC text stages, `4` for Music acoustic tokens; overridable via
    /// `TENSA_ACE_DSPARK_TEXT_DRAFT` / `TENSA_ACE_DSPARK_MUSIC_DRAFT`).
    #[must_use]
    pub fn draft_count_for_stage(&self, stage: Stage) -> usize {
        let cap = self.block_size.saturating_sub(1).max(1);
        let default_n = match stage {
            Stage::Plan | Stage::Abc => 7usize.min(cap),
            Stage::Music => 4usize.min(cap),
        };
        let env_key = match stage {
            Stage::Plan | Stage::Abc => "TENSA_ACE_DSPARK_TEXT_DRAFT",
            Stage::Music => "TENSA_ACE_DSPARK_MUSIC_DRAFT",
        };
        std::env::var(env_key)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(default_n, |v| v.min(self.block_size))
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

    #[test]
    fn test_should_parse_drafter_config_taps_for_all_loop_depths() {
        let dir = tempfile::tempdir();
        assert!(dir.is_ok());
        if let Ok(dir) = dir {
            let path = dir.path().join("config.json");
            let json = r#"{
                "num_hidden_layers": 5,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "block_size": 8,
                "markov_rank": 256,
                "mask_token_id": 248077,
                "vocab_size": 280845,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000.0 },
                "target_layer_ids": [1, 6, 23, 26, 29],
                "target_layer_ids_by_depth": {
                    "1": [1, 6, 15, 18, 21],
                    "2": [1, 6, 23, 26, 29],
                    "3": [1, 6, 31, 34, 37]
                }
            }"#;
            #[allow(clippy::disallowed_methods)]
            let write_res = std::fs::write(&path, json);
            assert!(write_res.is_ok());
            for (depth, expected_taps) in [
                (LoopDepth::One, [1, 6, 15, 18, 21]),
                (LoopDepth::Two, [1, 6, 23, 26, 29]),
                (LoopDepth::Three, [1, 6, 31, 34, 37]),
            ] {
                let cfg = DSparkConfig::from_json_file(&path, depth);
                assert!(cfg.is_ok());
                if let Ok(cfg) = cfg {
                    assert_eq!(cfg.target_taps, expected_taps);
                    assert_eq!(cfg.block_size, 8);
                    assert_eq!(cfg.mask_token_id, 248_077);
                }
            }
        }
    }
}
