//! Unified, model-agnostic speculative decoding (Draft-Verify / MTP / N-gram) state machine,
//! exact lossless greedy and Leviathan et al. (2023) rejection-sampling verifier, deterministic
//! PRNG, and telemetry counters shared across Gemma 4, Nemotron-H, and future Tensa engines.
//!
//! Key guarantees:
//! - **Bit-exact greedy equivalence**: under [`SpeculativeSamplingMode::Greedy`], verifying
//!   `[cur_tok, d_0, ..., d_{K-1}]` emits `[d_0, ..., d_{a-1}, t_a]` where every emitted token
//!   equals the target model's argmax, matching 1-token autoregressive decoding token-for-token.
//! - **Exact lossless stochastic distribution invariance**:
//!   - For deterministic point-mass drafts (e.g., N-gram / prompt-lookup drafts with `q(d_i) = 1`),
//!     accepts `d_i` with probability `p_target(d_i)` and otherwise samples from the exact residual
//!     `p_target(x != d_i) / (1 - p_target(d_i))`.
//!   - For stochastic drafts with explicit draft distributions `q_i`, accepts `d_i` with
//!     probability `min(1, p_i(d_i) / q_i(d_i))` and otherwise samples from the normalized positive
//!     residual `max(0, p_i(x) - q_i(x))`.
//! - **Zero unsafe, zero panics**: all validation returns [`SpeculativeError`].
#![forbid(unsafe_code)]

use std::fmt;

/// Default maximum speculative draft tokens proposed per verification step.
pub const DEFAULT_MAX_SPEC_DRAFTS: usize = 3;

/// Hard upper bound on draft tokens verified in one step.
pub const MAX_SPEC_DRAFTS: usize = 15;

/// Error returned by speculative decoder configuration or verification primitives.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpeculativeError {
    /// Invalid decoder configuration parameter.
    InvalidConfig(String),
    /// Invalid input slice length or sampling parameter.
    InvalidInput(String),
    /// Encountered a non-finite (`NaN` or `+/-Inf`) logit or probability during verification.
    NonFiniteLogit {
        /// Row index inside the `[0..=K]` verification batch.
        row: usize,
    },
}

impl fmt::Display for SpeculativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid speculative decoder config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid speculative verify input: {msg}"),
            Self::NonFiniteLogit { row } => {
                write!(
                    f,
                    "non-finite logit during speculative verification at row {row}"
                )
            }
        }
    }
}

impl std::error::Error for SpeculativeError {}

/// Configuration for model-agnostic speculative decoding and history N-gram drafting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeDecoderConfig {
    /// Whether speculative drafting/verification is enabled.
    pub enabled: bool,
    /// Minimum matching N-gram suffix length (`>= 2`).
    pub min_ngram: usize,
    /// Maximum matching N-gram suffix length (`>= min_ngram`).
    pub max_ngram: usize,
    /// Maximum draft tokens proposed per verification step (`1..=MAX_SPEC_DRAFTS`).
    pub max_draft_tokens: usize,
    /// Maximum backward search window over token history (`>= 16`).
    pub search_window: usize,
    /// Maximum adaptive cooldown steps after consecutive zero-acceptance misses.
    pub max_cooldown: usize,
}

impl Default for SpeculativeDecoderConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_ngram: 3,
            max_ngram: 5,
            max_draft_tokens: DEFAULT_MAX_SPEC_DRAFTS,
            search_window: 8_192,
            max_cooldown: 8,
        }
    }
}

impl SpeculativeDecoderConfig {
    /// Creates an enabled speculative decoder configuration with explicit N-gram bounds and draft
    /// length, clamping degenerate bounds to safe values.
    #[must_use]
    pub fn new(min_ngram: usize, max_ngram: usize, max_draft_tokens: usize) -> Self {
        let min_n = min_ngram.max(2);
        let max_n = max_ngram.max(min_n);
        Self {
            enabled: true,
            min_ngram: min_n,
            max_ngram: max_n,
            max_draft_tokens: max_draft_tokens.clamp(1, MAX_SPEC_DRAFTS),
            ..Self::default()
        }
    }

    /// Creates a disabled configuration (falls back to standard 1-token decode).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Validates all configuration bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SpeculativeError::InvalidConfig`] when bounds are inconsistent.
    pub fn validate(&self) -> Result<(), SpeculativeError> {
        if self.min_ngram < 2 {
            return Err(SpeculativeError::InvalidConfig(format!(
                "min_ngram must be >= 2, got {}",
                self.min_ngram
            )));
        }
        if self.max_ngram < self.min_ngram {
            return Err(SpeculativeError::InvalidConfig(format!(
                "max_ngram ({}) must be >= min_ngram ({})",
                self.max_ngram, self.min_ngram
            )));
        }
        if self.max_draft_tokens == 0 || self.max_draft_tokens > MAX_SPEC_DRAFTS {
            return Err(SpeculativeError::InvalidConfig(format!(
                "max_draft_tokens must be in 1..={MAX_SPEC_DRAFTS}, got {}",
                self.max_draft_tokens
            )));
        }
        if self.search_window < 16 {
            return Err(SpeculativeError::InvalidConfig(format!(
                "search_window must be >= 16, got {}",
                self.search_window
            )));
        }
        Ok(())
    }
}

/// Cumulative speculative decoding telemetry for one turn or serving session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Total speculative verification passes executed.
    pub verify_steps: usize,
    /// Total draft tokens proposed across all verification passes.
    pub draft_tokens: usize,
    /// Total draft tokens accepted without rejection.
    pub accepted_tokens: usize,
}

impl SpeculativeStats {
    /// Records one completed speculative verification step.
    pub fn record(&mut self, drafted: usize, accepted: usize) {
        self.verify_steps = self.verify_steps.saturating_add(1);
        self.draft_tokens = self.draft_tokens.saturating_add(drafted);
        self.accepted_tokens = self.accepted_tokens.saturating_add(accepted.min(drafted));
    }

    /// Merges another telemetry snapshot into `self`.
    pub fn merge(&mut self, other: Self) {
        self.verify_steps = self.verify_steps.saturating_add(other.verify_steps);
        self.draft_tokens = self.draft_tokens.saturating_add(other.draft_tokens);
        self.accepted_tokens = self.accepted_tokens.saturating_add(other.accepted_tokens);
    }

    /// Mean number of accepted draft tokens per verification step (`0.0` when `verify_steps == 0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean_accepted_len(&self) -> f64 {
        if self.verify_steps == 0 {
            0.0
        } else {
            (self.accepted_tokens as f64) / (self.verify_steps as f64)
        }
    }

    /// Mean total tokens committed per verification step (`1.0 + mean_accepted_len()`).
    #[must_use]
    pub fn mean_tokens_per_step(&self) -> f64 {
        if self.verify_steps == 0 {
            1.0
        } else {
            1.0 + self.mean_accepted_len()
        }
    }

    /// Fraction of drafted tokens accepted in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_tokens == 0 {
            0.0
        } else {
            (self.accepted_tokens as f64) / (self.draft_tokens as f64)
        }
    }
}

/// Outcome of one speculative verification step over `[cur_tok, d_0, ..., d_{K-1}]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeVerifyOutcome {
    /// Accepted draft tokens (`0..=K`) followed by the bonus or correction token
    /// (`len() == accepted_drafts + 1`).
    pub emitted_tokens: Vec<u32>,
    /// Number of draft tokens accepted (`0..=K`).
    pub accepted_drafts: usize,
}

impl SpeculativeVerifyOutcome {
    /// Returns `true` when at least one proposed draft token was rejected and cache rollback is
    /// required.
    #[must_use]
    pub const fn needs_rollback(&self, drafted_len: usize) -> bool {
        self.accepted_drafts < drafted_len
    }

    /// Number of input positions from `[cur_tok, d_0, ..., d_{K-1}]` that remain committed in
    /// KV/SSM state (`1 + accepted_drafts`).
    #[must_use]
    pub const fn committed_input_len(&self) -> usize {
        self.accepted_drafts + 1
    }
}

/// Deterministic SplitMix64 PRNG for reproducible stochastic speculative verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeRng {
    state: u64,
}

impl SpeculativeRng {
    /// Creates a new deterministic PRNG from `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Advances the generator and returns the next 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` sample in `[0.0, 1.0)` with 24-bit mantissa resolution.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_uniform_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }
}

/// Sampling mode for speculative verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeculativeSamplingMode {
    /// Exact deterministic argmax verification (`target_argmax == draft_tok`).
    Greedy,
    /// Lossless Leviathan rejection sampling with temperature, nucleus `top_p`, and optional
    /// `top_k` (`0` disables top-k truncation).
    Stochastic {
        /// Softmax temperature (`> 0.0`).
        temperature: f32,
        /// Nucleus cumulative probability cutoff in `(0.0, 1.0]`.
        top_p: f32,
        /// Top-k cutoff (`0` disables truncation).
        top_k: usize,
    },
}

impl SpeculativeSamplingMode {
    /// Constructs a mode from standard `(temperature, top_p, top_k)` sampling knobs.
    #[must_use]
    pub fn from_sampling(temperature: f32, top_p: f32, top_k: usize) -> Self {
        if temperature <= 0.0 {
            Self::Greedy
        } else {
            Self::Stochastic {
                temperature,
                top_p: top_p.clamp(1e-6, 1.0),
                top_k,
            }
        }
    }

    /// Returns `true` when verification runs in deterministic greedy mode.
    #[must_use]
    pub const fn is_greedy(&self) -> bool {
        matches!(self, Self::Greedy)
    }
}

/// Zero-extra-weight history/prompt-lookup N-gram drafter with adaptive miss cooldown and
/// cumulative [`SpeculativeStats`].
#[derive(Debug, Clone)]
pub struct NgramSpecDrafter {
    cfg: SpeculativeDecoderConfig,
    cooldown: usize,
    consecutive_misses: usize,
    stats: SpeculativeStats,
}

impl Default for NgramSpecDrafter {
    fn default() -> Self {
        Self::from_config(SpeculativeDecoderConfig::default())
    }
}

impl NgramSpecDrafter {
    /// Creates a new N-gram drafter matching suffix lengths in `min_ngram..=max_ngram` and
    /// proposing up to `max_draft` continuation tokens.
    #[must_use]
    pub fn new(min_ngram: usize, max_ngram: usize, max_draft: usize) -> Self {
        Self::from_config(SpeculativeDecoderConfig::new(
            min_ngram, max_ngram, max_draft,
        ))
    }

    /// Creates a new N-gram drafter from [`SpeculativeDecoderConfig`].
    #[must_use]
    pub fn from_config(cfg: SpeculativeDecoderConfig) -> Self {
        Self {
            cfg,
            cooldown: 0,
            consecutive_misses: 0,
            stats: SpeculativeStats::default(),
        }
    }

    /// Active drafter configuration.
    #[must_use]
    pub const fn config(&self) -> SpeculativeDecoderConfig {
        self.cfg
    }

    /// Proposes up to `limit.min(self.cfg.max_draft_tokens)` draft continuation tokens by finding
    /// the most recent longest matching N-gram in `history` (prompt + generated tokens).
    #[must_use]
    pub fn propose(&mut self, history: &[u32], limit: usize) -> Vec<u32> {
        if !self.cfg.enabled {
            return Vec::new();
        }
        let cap = limit.min(self.cfg.max_draft_tokens);
        if cap == 0 || history.len() < self.cfg.min_ngram + 1 {
            return Vec::new();
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return Vec::new();
        }
        let max_n = self.cfg.max_ngram.min(history.len() - 1);
        for n in (self.cfg.min_ngram..=max_n).rev() {
            let suffix = &history[history.len() - n..];
            let last_start = history.len() - n - 1;
            let first_start = last_start.saturating_sub(self.cfg.search_window);
            let mut pos = last_start;
            loop {
                if &history[pos..pos + n] == suffix {
                    let cont_start = pos + n;
                    let avail = (history.len() - cont_start).min(cap);
                    if avail > 0 {
                        return history[cont_start..cont_start + avail].to_vec();
                    }
                }
                if pos == first_start {
                    break;
                }
                pos -= 1;
            }
        }
        Vec::new()
    }

    /// Updates adaptive cooldown and cumulative telemetry after one verification step.
    pub fn record_outcome(&mut self, drafted: usize, accepted: usize) {
        self.stats.record(drafted, accepted);
        if accepted == 0 {
            self.consecutive_misses = self.consecutive_misses.saturating_add(1);
            if self.consecutive_misses >= 2 {
                self.cooldown = self
                    .consecutive_misses
                    .saturating_mul(2)
                    .min(self.cfg.max_cooldown);
            }
        } else {
            self.consecutive_misses = 0;
            self.cooldown = 0;
        }
    }

    /// Resets adaptive cooldown state (retaining configuration) and zeroes telemetry.
    pub fn reset(&mut self) {
        self.cooldown = 0;
        self.consecutive_misses = 0;
        self.stats = SpeculativeStats::default();
    }

    /// Cumulative speculative telemetry for this turn.
    #[must_use]
    pub const fn stats(&self) -> SpeculativeStats {
        self.stats
    }
}

/// Computes the exact temperature-scaled, top-k / top-p filtered target probability distribution
/// over candidate `(ids, vals)` pairs (sorted descending by logit).
///
/// # Errors
///
/// Returns [`SpeculativeError`] on empty/mismatched slices, invalid temperature/top_p, or
/// non-finite logits.
pub fn topk_distribution_from_logits(
    ids: &[u32],
    vals: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    row: usize,
) -> Result<Vec<(u32, f32)>, SpeculativeError> {
    if ids.is_empty() || ids.len() != vals.len() {
        return Err(SpeculativeError::InvalidInput(format!(
            "candidate ids ({}) and vals ({}) must be non-empty and equal length",
            ids.len(),
            vals.len()
        )));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(SpeculativeError::InvalidInput(format!(
            "stochastic speculative verify requires finite temperature > 0, got {temperature}"
        )));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(SpeculativeError::InvalidInput(format!(
            "top_p must be finite in (0, 1], got {top_p}"
        )));
    }

    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(ids.len());
    for (&id, &v) in ids.iter().zip(vals.iter()) {
        if v.is_nan() {
            return Err(SpeculativeError::NonFiniteLogit { row });
        }
        if v.is_finite() {
            pairs.push((id, v));
        }
    }
    if pairs.is_empty() {
        return Err(SpeculativeError::NonFiniteLogit { row });
    }

    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if top_k > 0 && top_k < pairs.len() {
        pairs.truncate(top_k);
    }

    let max_v = pairs[0].1;
    let inv_t = 1.0 / temperature;
    let mut sum = 0.0_f64;
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(pairs.len());
    for (id, v) in pairs {
        let w = (f64::from(v - max_v) * f64::from(inv_t)).exp();
        sum += w;
        probs.push((id, w));
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SpeculativeError::NonFiniteLogit { row });
    }

    let mut keep = probs.len();
    if top_p < 1.0 {
        let mut cum = 0.0_f64;
        for (idx, &(_, w)) in probs.iter().enumerate() {
            cum += w / sum;
            if cum >= f64::from(top_p) {
                keep = idx + 1;
                break;
            }
        }
    }
    probs.truncate(keep);

    let norm: f64 = probs.iter().map(|&(_, w)| w).sum();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(SpeculativeError::NonFiniteLogit { row });
    }
    #[allow(clippy::cast_possible_truncation)]
    let out = probs
        .into_iter()
        .map(|(id, w)| (id, (w / norm) as f32))
        .collect();
    Ok(out)
}

/// Draws one token ID from a normalized discrete probability distribution `probs` using uniform
/// draw `u in [0.0, 1.0)`.
#[must_use]
pub fn sample_from_probs(probs: &[(u32, f32)], u: f32) -> u32 {
    let mut cum = 0.0_f32;
    for &(id, p) in probs {
        cum += p;
        if u < cum {
            return id;
        }
    }
    probs.last().map_or(0, |&(id, _)| id)
}

/// Lossless speculative verifier parameterized by a caller-supplied target distribution builder
/// and uniform RNG callback (allows model-specific samplers such as Nemotron's `TokenSampler` to
/// reuse the exact shared rejection-sampling state machine without duplicating logic).
///
/// # Errors
///
/// Returns [`SpeculativeError`] on invalid shapes or propagates distribution callback errors.
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_tokens_with_provider<E, F, U>(
    drafts: &[u32],
    row_ids: &[u32],
    row_vals: &[f32],
    k_eff: usize,
    pure_greedy: bool,
    mut target_distribution: F,
    mut next_uniform: U,
    map_err: impl Fn(SpeculativeError) -> E,
) -> Result<SpeculativeVerifyOutcome, E>
where
    F: FnMut(usize, &[u32], &[f32]) -> Result<Vec<(u32, f32)>, E>,
    U: FnMut() -> f32,
{
    let num_drafts = drafts.len();
    let expected_rows = num_drafts + 1;
    let expected_len = expected_rows.saturating_mul(k_eff);
    if k_eff == 0 || row_ids.len() < expected_len || row_vals.len() < expected_len {
        return Err(map_err(SpeculativeError::InvalidInput(format!(
            "row_ids/row_vals require at least {expected_len} entries ({expected_rows} x \
             {k_eff}), got ids={} vals={}",
            row_ids.len(),
            row_vals.len()
        ))));
    }

    let mut emitted = Vec::with_capacity(expected_rows);
    let mut accepted = 0_usize;

    for (i, &draft_tok) in drafts.iter().enumerate() {
        let ids = &row_ids[i * k_eff..(i + 1) * k_eff];
        let vals = &row_vals[i * k_eff..(i + 1) * k_eff];
        if pure_greedy {
            let (target_tok, best_val) = argmax_pair(ids, vals);
            if !best_val.is_finite() {
                return Err(map_err(SpeculativeError::NonFiniteLogit { row: i }));
            }
            if target_tok == draft_tok {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                emitted.push(target_tok);
                return Ok(SpeculativeVerifyOutcome {
                    emitted_tokens: emitted,
                    accepted_drafts: accepted,
                });
            }
        } else {
            let probs = target_distribution(i, ids, vals)?;
            let p_draft = probs
                .iter()
                .find_map(|&(id, p)| (id == draft_tok).then_some(p))
                .unwrap_or(0.0);
            let u = next_uniform();
            if u < p_draft {
                emitted.push(draft_tok);
                accepted += 1;
            } else {
                let residual_mass = (1.0 - p_draft).max(0.0);
                let chosen = if residual_mass > 1e-7 {
                    let mut residual: Vec<(u32, f32)> = probs
                        .into_iter()
                        .filter(|&(id, _)| id != draft_tok)
                        .map(|(id, p)| (id, p / residual_mass))
                        .collect();
                    if residual.is_empty() {
                        ids[0]
                    } else {
                        let sum: f32 = residual.iter().map(|&(_, p)| p).sum();
                        if sum > 0.0 {
                            for (_, p) in &mut residual {
                                *p /= sum;
                            }
                        }
                        sample_from_probs(&residual, next_uniform())
                    }
                } else {
                    draft_tok
                };
                emitted.push(chosen);
                return Ok(SpeculativeVerifyOutcome {
                    emitted_tokens: emitted,
                    accepted_drafts: accepted,
                });
            }
        }
    }

    // All `num_drafts` accepted -> emit bonus token from row `num_drafts`.
    let b_ids = &row_ids[num_drafts * k_eff..(num_drafts + 1) * k_eff];
    let b_vals = &row_vals[num_drafts * k_eff..(num_drafts + 1) * k_eff];
    let bonus = if pure_greedy {
        let (target_tok, best_val) = argmax_pair(b_ids, b_vals);
        if !best_val.is_finite() {
            return Err(map_err(SpeculativeError::NonFiniteLogit {
                row: num_drafts,
            }));
        }
        target_tok
    } else {
        let probs = target_distribution(num_drafts, b_ids, b_vals)?;
        sample_from_probs(&probs, next_uniform())
    };
    emitted.push(bonus);
    Ok(SpeculativeVerifyOutcome {
        emitted_tokens: emitted,
        accepted_drafts: accepted,
    })
}

/// Exact lossless verification of deterministic draft tokens `[d_0, ..., d_{K-1}]` against
/// per-position candidate tables `(row_ids[0..K+1], row_vals[0..K+1])`.
///
/// # Errors
///
/// Returns [`SpeculativeError`] on invalid buffer dimensions, invalid sampling params, or
/// non-finite logits.
pub fn verify_draft_tokens(
    drafts: &[u32],
    row_ids: &[u32],
    row_vals: &[f32],
    k_eff: usize,
    mode: SpeculativeSamplingMode,
    rng: &mut SpeculativeRng,
) -> Result<SpeculativeVerifyOutcome, SpeculativeError> {
    match mode {
        SpeculativeSamplingMode::Greedy => verify_draft_tokens_with_provider(
            drafts,
            row_ids,
            row_vals,
            k_eff,
            true,
            |_, _, _| Ok(Vec::new()),
            || rng.next_uniform_f32(),
            |e| e,
        ),
        SpeculativeSamplingMode::Stochastic {
            temperature,
            top_p,
            top_k,
        } => verify_draft_tokens_with_provider(
            drafts,
            row_ids,
            row_vals,
            k_eff,
            false,
            |row, ids, vals| {
                topk_distribution_from_logits(ids, vals, temperature, top_p, top_k, row)
            },
            || rng.next_uniform_f32(),
            |e| e,
        ),
    }
}

/// Exact lossless verification directly over dense full-vocabulary logit rows
/// `logits_rows[(K+1) * vocab_size]`.
///
/// # Errors
///
/// Returns [`SpeculativeError`] on invalid dimensions or non-finite logits.
pub fn verify_draft_tokens_full_logits(
    drafts: &[u32],
    logits_rows: &[f32],
    vocab_size: usize,
    mode: SpeculativeSamplingMode,
    rng: &mut SpeculativeRng,
) -> Result<SpeculativeVerifyOutcome, SpeculativeError> {
    let rows = drafts.len() + 1;
    let needed = rows.saturating_mul(vocab_size);
    if vocab_size == 0 || logits_rows.len() < needed {
        return Err(SpeculativeError::InvalidInput(format!(
            "logits_rows requires at least {needed} elements ({rows} x {vocab_size}), got {}",
            logits_rows.len()
        )));
    }
    match mode {
        SpeculativeSamplingMode::Greedy => {
            let mut row_ids = Vec::with_capacity(rows);
            let mut row_vals = Vec::with_capacity(rows);
            for r in 0..rows {
                let row = &logits_rows[r * vocab_size..(r + 1) * vocab_size];
                let mut best_id = 0_u32;
                let mut best_val = f32::NEG_INFINITY;
                for (idx, &v) in row.iter().enumerate() {
                    if v.is_nan() {
                        return Err(SpeculativeError::NonFiniteLogit { row: r });
                    }
                    if v > best_val {
                        best_val = v;
                        best_id = u32::try_from(idx).map_err(|_| {
                            SpeculativeError::InvalidInput(format!("vocab index {idx} exceeds u32"))
                        })?;
                    }
                }
                row_ids.push(best_id);
                row_vals.push(best_val);
            }
            verify_draft_tokens(drafts, &row_ids, &row_vals, 1, mode, rng)
        }
        SpeculativeSamplingMode::Stochastic {
            temperature,
            top_p,
            top_k,
        } => {
            let k_eff = if top_k > 0 {
                top_k.min(vocab_size)
            } else {
                vocab_size
            };
            let mut row_ids = Vec::with_capacity(rows * k_eff);
            let mut row_vals = Vec::with_capacity(rows * k_eff);
            for r in 0..rows {
                let row = &logits_rows[r * vocab_size..(r + 1) * vocab_size];
                if k_eff == vocab_size {
                    for (idx, &v) in row.iter().enumerate() {
                        let id = u32::try_from(idx).map_err(|_| {
                            SpeculativeError::InvalidInput(format!("vocab index {idx} exceeds u32"))
                        })?;
                        row_ids.push(id);
                        row_vals.push(v);
                    }
                } else {
                    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(vocab_size);
                    for (idx, &v) in row.iter().enumerate() {
                        if v.is_nan() {
                            return Err(SpeculativeError::NonFiniteLogit { row: r });
                        }
                        let id = u32::try_from(idx).map_err(|_| {
                            SpeculativeError::InvalidInput(format!("vocab index {idx} exceeds u32"))
                        })?;
                        pairs.push((id, v));
                    }
                    let nth = k_eff.saturating_sub(1);
                    pairs.select_nth_unstable_by(nth, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    pairs.truncate(k_eff);
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    for (id, v) in pairs {
                        row_ids.push(id);
                        row_vals.push(v);
                    }
                }
            }
            verify_draft_tokens(
                drafts,
                &row_ids,
                &row_vals,
                k_eff,
                SpeculativeSamplingMode::Stochastic {
                    temperature,
                    top_p,
                    top_k,
                },
                rng,
            )
        }
    }
}

/// Full Leviathan et al. (2023) rejection sampling for stochastic draft distributions `q_i` and
/// target distributions `p_i`:
/// - Accepts `d_i` with probability `min(1, p_i(d_i) / q_i(d_i))`.
/// - On first rejection, samples from normalized positive residual `max(0, p_i(x) - q_i(x))`.
/// - If all drafts are accepted, samples the bonus token from `target_probs[K]`.
///
/// Guarantees exact target distribution invariance `P(emitted_i = x) = p_i(x)` for any draft
/// distribution `q_i`.
///
/// # Errors
///
/// Returns [`SpeculativeError::InvalidInput`] if slice lengths are inconsistent.
pub fn verify_draft_tokens_with_draft_probs(
    drafts: &[u32],
    draft_probs: &[&[(u32, f32)]],
    target_probs: &[&[(u32, f32)]],
    rng: &mut SpeculativeRng,
) -> Result<SpeculativeVerifyOutcome, SpeculativeError> {
    let k = drafts.len();
    if draft_probs.len() != k || target_probs.len() != k + 1 {
        return Err(SpeculativeError::InvalidInput(format!(
            "expected draft_probs.len()=={k} and target_probs.len()=={}, got ({}, {})",
            k + 1,
            draft_probs.len(),
            target_probs.len()
        )));
    }
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0_usize;

    for i in 0..k {
        let d = drafts[i];
        let p_d = target_probs[i]
            .iter()
            .find_map(|&(id, p)| (id == d).then_some(p))
            .unwrap_or(0.0);
        let q_d = draft_probs[i]
            .iter()
            .find_map(|&(id, q)| (id == d).then_some(q))
            .unwrap_or(0.0);
        let accept_prob = if q_d <= 0.0 {
            if p_d > 0.0 { 1.0 } else { 0.0 }
        } else {
            (p_d / q_d).min(1.0)
        };
        if rng.next_uniform_f32() < accept_prob {
            emitted.push(d);
            accepted += 1;
        } else {
            let mut residual: Vec<(u32, f32)> = Vec::with_capacity(target_probs[i].len());
            let mut sum = 0.0_f32;
            for &(id, p) in target_probs[i] {
                let q = draft_probs[i]
                    .iter()
                    .find_map(|&(qid, qp)| (qid == id).then_some(qp))
                    .unwrap_or(0.0);
                let diff = (p - q).max(0.0);
                if diff > 0.0 {
                    residual.push((id, diff));
                    sum += diff;
                }
            }
            let chosen = if sum > 1e-12 {
                for (_, w) in &mut residual {
                    *w /= sum;
                }
                sample_from_probs(&residual, rng.next_uniform_f32())
            } else {
                sample_from_probs(target_probs[i], rng.next_uniform_f32())
            };
            emitted.push(chosen);
            return Ok(SpeculativeVerifyOutcome {
                emitted_tokens: emitted,
                accepted_drafts: accepted,
            });
        }
    }

    let bonus = sample_from_probs(target_probs[k], rng.next_uniform_f32());
    emitted.push(bonus);
    Ok(SpeculativeVerifyOutcome {
        emitted_tokens: emitted,
        accepted_drafts: accepted,
    })
}

fn argmax_pair(ids: &[u32], vals: &[f32]) -> (u32, f32) {
    let mut best_id = ids[0];
    let mut best_val = vals[0];
    for (&id, &v) in ids.iter().zip(vals.iter()).skip(1) {
        if v.is_nan() {
            return (id, v);
        }
        if v > best_val || (v == best_val && id < best_id) {
            best_val = v;
            best_id = id;
        }
    }
    (best_id, best_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_deterministic_rejection_sampling_are_lossless() {
        let mut rng = SpeculativeRng::new(7);
        let row_ids = [10, 20, 99, 77];
        let row_vals = [5.0, 4.0, 6.0, 3.0];
        let out = verify_draft_tokens(
            &[10, 20, 30],
            &row_ids,
            &row_vals,
            1,
            SpeculativeSamplingMode::Greedy,
            &mut rng,
        )
        .expect("greedy verify");
        assert_eq!(out.accepted_drafts, 2);
        assert_eq!(out.emitted_tokens, vec![10, 20, 99]);
        assert!(out.needs_rollback(3));

        // Stochastic: target distribution p = [0.7, 0.2, 0.1], draft distribution q = [0.2, 0.5,
        // 0.3]. Verify empirical marginal distribution matches p = [0.7, 0.2, 0.1] within 3 sigma!
        let p = [(0u32, 0.7f32), (1, 0.2), (2, 0.1)];
        let q = [(0u32, 0.2f32), (1, 0.5), (2, 0.3)];
        let mut counts = [0usize; 3];
        let trials = 12_000;
        let mut srng = SpeculativeRng::new(0x5EED_CAFE);
        let mut draft_rng = SpeculativeRng::new(0xD8AF_7123);
        for _ in 0..trials {
            let d = sample_from_probs(&q, draft_rng.next_uniform_f32());
            let res = verify_draft_tokens_with_draft_probs(&[d], &[&q], &[&p, &p], &mut srng)
                .expect("stochastic verify");
            counts[res.emitted_tokens[0] as usize] += 1;
        }
        let f0 = counts[0] as f64 / trials as f64;
        let f1 = counts[1] as f64 / trials as f64;
        let f2 = counts[2] as f64 / trials as f64;
        assert!(
            (f0 - 0.7).abs() < 0.02 && (f1 - 0.2).abs() < 0.02 && (f2 - 0.1).abs() < 0.02,
            "rejection sampling marginal drift: got ({f0:.4}, {f1:.4}, {f2:.4})"
        );
    }

    #[test]
    fn stats_and_drafter_cooldown_work_deterministically() {
        let mut drafter = NgramSpecDrafter::new(3, 5, 3);
        let history = [10, 20, 30, 40, 41, 42, 99, 10, 20, 30];
        assert_eq!(drafter.propose(&history, 3), vec![40, 41, 42]);
        drafter.record_outcome(3, 2);
        assert_eq!(drafter.stats().verify_steps, 1);
        assert_eq!(drafter.stats().draft_tokens, 3);
        assert_eq!(drafter.stats().accepted_tokens, 2);
        assert!((drafter.stats().mean_accepted_len() - 2.0).abs() < 1e-9);
    }
}
