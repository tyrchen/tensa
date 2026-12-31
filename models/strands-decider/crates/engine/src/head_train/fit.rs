//! Zero-shot evaluation, cross-validated head fitting, forward math, and deterministic PRNG.

use std::{
    f64::consts::{FRAC_2_SQRT_PI, PI, SQRT_2},
    time::Instant,
};

use super::{
    EvalMetrics, HeadArch, HeadExample, HeadFitReport, HeadInit, HeadTarget, HeadTrainConfig,
    HeadWeights, LAYER_NORM_EPS, TrainedHead,
    optim::{
        compute_metrics, fit_temperature_on_examples, logits_to_probs, loss_and_grad_single,
        train_single_trial,
    },
};
use crate::{
    error::{Result, StrandsDeciderError},
    request::QuestionKind,
};

/// Evaluates raw zero-shot probabilities directly from cached [`HeadExample`]s.
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] if examples are empty or mismatched.
pub fn evaluate_zero_shot(
    kind: QuestionKind,
    num_options: usize,
    base_temperature: f32,
    examples: &[HeadExample],
) -> Result<EvalMetrics> {
    if examples.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "cannot evaluate zero-shot on empty dataset".to_owned(),
        ));
    }
    let mut probs_list = Vec::with_capacity(examples.len());
    let mut targets = Vec::with_capacity(examples.len());
    for ex in examples {
        let base = base_logits_vec(kind, num_options, &ex.capped_logits, base_temperature)?;
        let base_f64: Vec<f64> = base.into_iter().map(f64::from).collect();
        probs_list.push(logits_to_probs(kind, &base_f64, 1.0));
        targets.push(ex.target);
    }
    Ok(compute_metrics(kind, num_options, &probs_list, &targets))
}

/// Trains a per-question head on `train` using `select` for architecture/LR/early-stopping and
/// post-hoc temperature calibration.
///
/// Epoch 0 (exact zero-shot) always enters the selection-fold competition so the returned head
/// never regresses selection loss below zero-shot.
///
/// # Errors
///
/// Returns [`StrandsDeciderError::InvalidRequest`] on empty inputs, invalid dimensions, or invalid
/// hyperparameters.
pub fn fit_head(
    question_name: impl Into<String>,
    train: &[HeadExample],
    select: Option<&[HeadExample]>,
    config: &HeadTrainConfig,
) -> Result<(TrainedHead, HeadFitReport)> {
    let t0 = Instant::now();
    if train.is_empty() {
        return Err(StrandsDeciderError::InvalidRequest(
            "train split must be non-empty".to_owned(),
        ));
    }
    if config.options.len() < 2 {
        return Err(StrandsDeciderError::InvalidRequest(
            "question must have at least 2 options".to_owned(),
        ));
    }
    if !config.base_temperature.is_finite() || config.base_temperature <= 0.0 {
        return Err(StrandsDeciderError::InvalidRequest(
            "base_temperature must be finite and positive".to_owned(),
        ));
    }
    let hidden_size = train[0].hidden.len();
    if hidden_size == 0 {
        return Err(StrandsDeciderError::InvalidRequest(
            "hidden vector cannot be empty".to_owned(),
        ));
    }
    let num_options = config.options.len();
    let out_dim = out_dim_for(config.kind, num_options);

    let train_prep = prepare_examples(
        train,
        hidden_size,
        config.kind,
        num_options,
        config.base_temperature,
    )?;
    let sel_prep = match select {
        Some(s) if !s.is_empty() => Some(prepare_examples(
            s,
            hidden_size,
            config.kind,
            num_options,
            config.base_temperature,
        )?),
        _ => None,
    };

    // Evaluate fair calibrated selection baseline: TempOnly with MAP temperature scaling.
    let (temp_only_t, temp_only_losses) = match sel_prep.as_deref() {
        Some(sel) => {
            let t = if config.fit_temperature {
                fit_temperature_on_examples(&HeadWeights::TempOnly, config.kind, sel)
            } else {
                1.0
            };
            (
                t,
                eval_losses_per_example(&HeadWeights::TempOnly, config.kind, sel, t),
            )
        }
        None => (1.0, Vec::new()),
    };
    let temp_only_mean_loss = if temp_only_losses.is_empty() {
        None
    } else {
        Some(temp_only_losses.iter().sum::<f64>() / (temp_only_losses.len() as f64))
    };
    let zero_shot_select_loss = sel_prep
        .as_ref()
        .map(|s| eval_loss(&HeadWeights::TempOnly, config.kind, s));

    let candidates: &[HeadArch] = if config.candidates.is_empty() {
        &[HeadArch::TempOnly]
    } else {
        &config.candidates
    };
    let has_temp_only_candidate = candidates.contains(&HeadArch::TempOnly);

    // Seed best candidate with TempOnly when included (or when comparing against zero-shot).
    let mut best_weights = HeadWeights::TempOnly;
    let mut best_arch = HeadArch::TempOnly;
    let mut best_lr: Option<f32> = None;
    let mut best_epoch = 0_usize;
    let mut best_temperature = temp_only_t;
    let mut best_loss = if has_temp_only_candidate {
        temp_only_mean_loss.unwrap_or(f64::INFINITY)
    } else {
        f64::INFINITY
    };
    let mut trials_evaluated = 0_usize;

    for (cand_idx, &arch) in candidates.iter().enumerate() {
        match arch {
            HeadArch::TempOnly => {
                trials_evaluated += 1;
            }
            HeadArch::LinearResidual | HeadArch::MlpResidual { .. } => {
                let lrs: &[f32] = if config.lrs.is_empty() {
                    &[1e-3]
                } else {
                    &config.lrs
                };
                for (lr_idx, &lr) in lrs.iter().enumerate() {
                    trials_evaluated += 1;
                    let trial_seed = config
                        .seed
                        .wrapping_add((cand_idx as u64).wrapping_mul(1009))
                        .wrapping_add((lr_idx as u64).wrapping_mul(101));
                    let (w, epoch, raw_loss) = train_single_trial(
                        arch,
                        hidden_size,
                        out_dim,
                        config.kind,
                        &train_prep,
                        sel_prep.as_deref(),
                        lr,
                        config,
                        trial_seed,
                    )?;
                    if let Some(sel) = sel_prep.as_deref() {
                        let cand_t = if config.fit_temperature {
                            fit_temperature_on_examples(&w, config.kind, sel)
                        } else {
                            1.0
                        };
                        let cand_losses = eval_losses_per_example(&w, config.kind, sel, cand_t);
                        let cand_mean =
                            cand_losses.iter().sum::<f64>() / (cand_losses.len().max(1) as f64);

                        // First-principles 1-SE paired-difference guard: when TempOnly is in the
                        // candidate pool, a high-dimensional head must beat calibrated TempOnly by
                        // more than 1 standard error (and >= 0.01 nats) to prevent selection-fold
                        // overfitting on small folds.
                        let passes_guard = if has_temp_only_candidate {
                            paired_beats_by_one_se(&temp_only_losses, &cand_losses, 0.01)
                        } else {
                            true
                        };
                        if passes_guard && cand_mean < best_loss {
                            best_loss = cand_mean;
                            best_weights = w;
                            best_arch = arch;
                            best_lr = Some(lr);
                            best_epoch = epoch;
                            best_temperature = cand_t;
                        }
                    } else if trials_evaluated == 1 || raw_loss < best_loss {
                        best_loss = raw_loss;
                        best_weights = w;
                        best_arch = arch;
                        best_lr = Some(lr);
                        best_epoch = epoch;
                        best_temperature = 1.0;
                    }
                }
            }
        }
    }

    let fitted_temperature = best_temperature;

    let head = TrainedHead {
        name: question_name.into(),
        kind: config.kind,
        options: config.options.clone(),
        hidden_size,
        base_temperature: config.base_temperature,
        temperature: fitted_temperature,
        arch: best_arch,
        prompt_sha256: None,
        weights: best_weights,
    };
    let report = HeadFitReport {
        best_arch,
        best_lr,
        best_epoch,
        zero_shot_select_loss,
        best_select_loss: sel_prep.is_some().then_some(best_loss),
        fitted_temperature,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        trials_evaluated,
    };
    Ok((head, report))
}

// ---------------------------------------------------------------------------
// Internal math, autograd-free forward/backward, AdamW, and calibration
// ---------------------------------------------------------------------------

pub(super) struct PreparedExample<'a> {
    pub(super) hidden: &'a [f32],
    pub(super) base: Vec<f32>,
    pub(super) target: HeadTarget,
}

pub(super) fn out_dim_for(kind: QuestionKind, num_options: usize) -> usize {
    match kind {
        QuestionKind::Noul => 1,
        QuestionKind::Choice | QuestionKind::Score => num_options,
    }
}

pub(super) fn base_logits_vec(
    kind: QuestionKind,
    num_options: usize,
    capped_logits: &[f32],
    base_temperature: f32,
) -> Result<Vec<f32>> {
    if capped_logits.len() < num_options {
        return Err(StrandsDeciderError::InvalidRequest(format!(
            "capped_logits length {} < num_options {num_options}",
            capped_logits.len()
        )));
    }
    let inv_t = 1.0_f32 / base_temperature;
    match kind {
        QuestionKind::Noul => {
            if num_options != 2 {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "noul question requires 2 options [false, true], got {num_options}"
                )));
            }
            // `strands-decider` orders noul options as `["false", "true"]` (`readout.rs:124`).
            Ok(vec![(capped_logits[1] - capped_logits[0]) * inv_t])
        }
        QuestionKind::Choice | QuestionKind::Score => Ok(capped_logits[..num_options]
            .iter()
            .map(|&z| z * inv_t)
            .collect()),
    }
}

pub(super) fn prepare_examples<'a>(
    examples: &'a [HeadExample],
    hidden_size: usize,
    kind: QuestionKind,
    num_options: usize,
    base_temperature: f32,
) -> Result<Vec<PreparedExample<'a>>> {
    let mut out = Vec::with_capacity(examples.len());
    for (idx, ex) in examples.iter().enumerate() {
        if ex.hidden.len() != hidden_size {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "example {idx}: hidden length {} != {hidden_size}",
                ex.hidden.len()
            )));
        }
        match (kind, ex.target) {
            (QuestionKind::Noul, HeadTarget::Noul(y)) if (0.0..=1.0).contains(&y) => {}
            (QuestionKind::Choice | QuestionKind::Score, HeadTarget::Class(c))
                if c < num_options => {}
            _ => {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "example {idx}: target {:?} incompatible with kind {:?} \
                     (num_options={num_options})",
                    ex.target, kind
                )));
            }
        }
        let base = base_logits_vec(kind, num_options, &ex.capped_logits, base_temperature)?;
        out.push(PreparedExample {
            hidden: &ex.hidden,
            base,
            target: ex.target,
        });
    }
    Ok(out)
}

/// Deterministic SplitMix64 PRNG for reproducible weight init, shuffling, and dropout.
#[derive(Debug, Clone)]
pub(super) struct Rng {
    state: u64,
}

impl Rng {
    pub(super) const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub(super) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn next_f32(&mut self) -> f32 {
        // Uniform in [0, 1) using top 24 bits.
        ((self.next_u64() >> 40) as f32) * (1.0_f32 / ((1u32 << 24) as f32))
    }

    pub(super) fn uniform_range(&mut self, bound: f32) -> f32 {
        (self.next_f32() * 2.0_f32 - 1.0_f32) * bound
    }

    pub(super) fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Pure-Rust `erf(x)` accurate to `< 1.5e-7` (Abramowitz & Stegun 7.1.26).
#[inline]
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
pub(super) fn gelu_erf_and_grad(x: f32) -> (f32, f32) {
    let xf = f64::from(x);
    let cdf = 0.5 * (1.0 + erf_f64(xf / SQRT_2));
    let pdf = (FRAC_2_SQRT_PI / (2.0 * SQRT_2)) * (-0.5 * xf * xf).exp();
    let y = xf * cdf;
    let dy = cdf + xf * pdf;
    let _ = PI;
    (y as f32, dy as f32)
}

#[inline]
pub(super) fn layer_norm_forward(
    h: &[f32],
    gamma: &[f32],
    beta: &[f32],
    x_hat: &mut [f32],
    y: &mut [f32],
) {
    let d = h.len() as f64;
    let mut sum = 0.0_f64;
    for &v in h {
        sum += f64::from(v);
    }
    let mean = sum / d;
    let mut var_sum = 0.0_f64;
    for &v in h {
        let diff = f64::from(v) - mean;
        var_sum += diff * diff;
    }
    let inv_std = (var_sum / d + f64::from(LAYER_NORM_EPS)).sqrt().recip();
    for i in 0..h.len() {
        let xh = ((f64::from(h[i]) - mean) * inv_std) as f32;
        x_hat[i] = xh;
        y[i] = xh * gamma[i] + beta[i];
    }
}

pub(super) fn init_weights(arch: HeadArch, d: usize, out_dim: usize, rng: &mut Rng) -> HeadWeights {
    match arch {
        HeadArch::TempOnly => HeadWeights::TempOnly,
        HeadArch::LinearResidual => HeadWeights::Linear {
            alpha: 1.0,
            norm_weight: vec![1.0; d],
            norm_bias: vec![0.0; d],
            weight: vec![0.0; out_dim * d],
            bias: vec![0.0; out_dim],
        },
        HeadArch::MlpResidual {
            hidden_dim, init, ..
        } => {
            let bound1 = (1.0_f32 / (d as f32)).sqrt();
            let fc1_weight: Vec<f32> = (0..hidden_dim * d)
                .map(|_| rng.uniform_range(bound1))
                .collect();
            let fc1_bias: Vec<f32> = (0..hidden_dim).map(|_| rng.uniform_range(bound1)).collect();
            let (alpha, train_alpha, fc2_weight, fc2_bias) = match init {
                HeadInit::Residual => (
                    1.0,
                    true,
                    vec![0.0; out_dim * hidden_dim],
                    vec![0.0; out_dim],
                ),
                HeadInit::Cold => {
                    let bound2 = (1.0_f32 / (hidden_dim as f32)).sqrt();
                    let w2 = (0..out_dim * hidden_dim)
                        .map(|_| rng.uniform_range(bound2))
                        .collect();
                    let b2 = (0..out_dim).map(|_| rng.uniform_range(bound2)).collect();
                    (0.0, false, w2, b2)
                }
            };
            HeadWeights::Mlp {
                alpha,
                train_alpha,
                hidden_dim,
                norm_weight: vec![1.0; d],
                norm_bias: vec![0.0; d],
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
            }
        }
    }
}

pub(super) fn forward_eval(weights: &HeadWeights, hidden: &[f32], base: &[f32]) -> Vec<f32> {
    match weights {
        HeadWeights::TempOnly => base.to_vec(),
        HeadWeights::Linear {
            alpha,
            norm_weight,
            norm_bias,
            weight,
            bias,
        } => {
            let d = hidden.len();
            let out_dim = bias.len();
            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);
            let mut logits = Vec::with_capacity(out_dim);
            for o in 0..out_dim {
                let row = &weight[o * d..(o + 1) * d];
                let mut acc = f64::from(*alpha) * f64::from(base[o]) + f64::from(bias[o]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                logits.push(acc as f32);
            }
            logits
        }
        HeadWeights::Mlp {
            alpha,
            hidden_dim,
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
            ..
        } => {
            let d = hidden.len();
            let h_dim = *hidden_dim;
            let out_dim = fc2_bias.len();
            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);
            let mut act = vec![0.0_f32; h_dim];
            for j in 0..h_dim {
                let row = &fc1_weight[j * d..(j + 1) * d];
                let mut acc = f64::from(fc1_bias[j]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                act[j] = gelu_erf_and_grad(acc as f32).0;
            }
            let mut logits = Vec::with_capacity(out_dim);
            for o in 0..out_dim {
                let row = &fc2_weight[o * h_dim..(o + 1) * h_dim];
                let mut acc = f64::from(*alpha) * f64::from(base[o]) + f64::from(fc2_bias[o]);
                for j in 0..h_dim {
                    acc += f64::from(row[j]) * f64::from(act[j]);
                }
                logits.push(acc as f32);
            }
            logits
        }
    }
}

pub(super) fn eval_loss(
    weights: &HeadWeights,
    kind: QuestionKind,
    data: &[PreparedExample<'_>],
) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    let mut d_dummy = Vec::new();
    for ex in data {
        let logits = forward_eval(weights, ex.hidden, &ex.base);
        d_dummy.resize(logits.len(), 0.0);
        total += loss_and_grad_single(kind, &logits, ex.target, &mut d_dummy);
    }
    total / (data.len() as f64)
}

pub(super) fn eval_losses_per_example(
    weights: &HeadWeights,
    kind: QuestionKind,
    data: &[PreparedExample<'_>],
    temperature: f32,
) -> Vec<f64> {
    let inv_t = 1.0_f32 / temperature;
    let mut out = Vec::with_capacity(data.len());
    let mut d_dummy = Vec::new();
    for ex in data {
        let mut logits = forward_eval(weights, ex.hidden, &ex.base);
        for z in &mut logits {
            *z *= inv_t;
        }
        d_dummy.resize(logits.len(), 0.0);
        out.push(loss_and_grad_single(kind, &logits, ex.target, &mut d_dummy));
    }
    out
}

/// Returns `true` iff `candidate` beats `baseline` on paired per-example losses by more than
/// 1 standard error AND at least `min_delta` nats.
pub(super) fn paired_beats_by_one_se(baseline: &[f64], candidate: &[f64], min_delta: f64) -> bool {
    let n = baseline.len().min(candidate.len());
    if n == 0 {
        return false;
    }
    let diffs: Vec<f64> = baseline
        .iter()
        .zip(candidate)
        .map(|(&b, &c)| b - c)
        .collect();
    let mean = diffs.iter().sum::<f64>() / (n as f64);
    if mean <= min_delta {
        return false;
    }
    if n < 2 {
        return true;
    }
    let var = diffs.iter().map(|&d| (d - mean) * (d - mean)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    mean > se
}
