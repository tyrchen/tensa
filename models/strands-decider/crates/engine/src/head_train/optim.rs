//! Loss/gradient computation, AdamW optimization loop, temperature calibration, and metrics.

use std::f64::consts::PI;

use super::{
    ADAM_BETA1, ADAM_BETA2, ADAM_EPS, EMD_WEIGHT, EvalMetrics, HeadArch, HeadTarget,
    HeadTrainConfig, HeadWeights,
    fit::{
        PreparedExample, Rng, eval_loss, forward_eval, gelu_erf_and_grad, init_weights,
        layer_norm_forward,
    },
};
use crate::{
    error::{Result, StrandsDeciderError},
    request::QuestionKind,
};

/// Computes per-example loss and exact gradient `d_loss / d_logits`.
pub(super) fn loss_and_grad_single(
    kind: QuestionKind,
    logits: &[f32],
    target: HeadTarget,
    d_logits: &mut [f32],
) -> f64 {
    match (kind, target) {
        (QuestionKind::Noul, HeadTarget::Noul(y)) => {
            let z = f64::from(logits[0]);
            let yf = f64::from(y);
            // Numerically stable BCE with logits: max(z, 0) - z * y + ln(1 + exp(-|z|))
            let loss = z.max(0.0) - z * yf + (-z.abs()).exp().ln_1p();
            let p = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            d_logits[0] = (p - yf) as f32;
            loss
        }
        (QuestionKind::Choice, HeadTarget::Class(y)) => {
            let k = logits.len();
            let max_z = logits
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0_f64;
            let mut probs = vec![0.0_f64; k];
            for (i, &z) in logits.iter().enumerate() {
                let e = (f64::from(z) - max_z).exp();
                probs[i] = e;
                sum_exp += e;
            }
            for p in &mut probs {
                *p /= sum_exp;
            }
            let loss = -(f64::from(logits[y]) - max_z - sum_exp.ln());
            for i in 0..k {
                let indicator = if i == y { 1.0 } else { 0.0 };
                d_logits[i] = (probs[i] - indicator) as f32;
            }
            loss
        }
        (QuestionKind::Score, HeadTarget::Class(y)) => {
            let k = logits.len();
            let max_z = logits
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0_f64;
            let mut probs = vec![0.0_f64; k];
            for (i, &z) in logits.iter().enumerate() {
                let e = (f64::from(z) - max_z).exp();
                probs[i] = e;
                sum_exp += e;
            }
            for p in &mut probs {
                *p /= sum_exp;
            }
            let ce = -(f64::from(logits[y]) - max_z - sum_exp.ln());

            // Squared Earth Mover's Distance between CDFs:
            // L_emd = EMD_WEIGHT * mean_j (F_j - T_j)^2, where F_j = sum_{i<=j} p_i, T_j = 1[j >=
            // y].
            let mut cdf = 0.0_f64;
            let mut g_cdf = vec![0.0_f64; k];
            let mut emd_sq_sum = 0.0_f64;
            for j in 0..k {
                cdf += probs[j];
                let truth = if j >= y { 1.0 } else { 0.0 };
                let diff = cdf - truth;
                emd_sq_sum += diff * diff;
                // d(EMD_WEIGHT * mean((F_j - T_j)^2)) / dF_j = (2 * EMD_WEIGHT / k) * (F_j - T_j)
                g_cdf[j] = (2.0 * f64::from(EMD_WEIGHT) / (k as f64)) * diff;
            }
            let emd_loss = f64::from(EMD_WEIGHT) * (emd_sq_sum / (k as f64));

            // Suffix sum S_i = sum_{j=i}^{k-1} g_cdf[j] = dL_emd / dp_i.
            let mut suffix = vec![0.0_f64; k];
            let mut acc = 0.0_f64;
            for i in (0..k).rev() {
                acc += g_cdf[i];
                suffix[i] = acc;
            }
            let dot_p_s: f64 = probs.iter().zip(&suffix).map(|(&p, &s)| p * s).sum();
            for i in 0..k {
                let indicator = if i == y { 1.0 } else { 0.0 };
                let d_ce = probs[i] - indicator;
                let d_emd = probs[i] * (suffix[i] - dot_p_s);
                d_logits[i] = (d_ce + d_emd) as f32;
            }
            ce + emd_loss
        }
        _ => 0.0,
    }
}

pub(super) struct GradAccum {
    pub(super) d_alpha: f32,
    pub(super) d_norm_weight: Vec<f32>,
    pub(super) d_norm_bias: Vec<f32>,
    pub(super) d_w1: Vec<f32>,
    pub(super) d_b1: Vec<f32>,
    pub(super) d_w2: Vec<f32>,
    pub(super) d_b2: Vec<f32>,
}

impl GradAccum {
    pub(super) fn for_weights(weights: &HeadWeights) -> Self {
        match weights {
            HeadWeights::TempOnly => Self {
                d_alpha: 0.0,
                d_norm_weight: Vec::new(),
                d_norm_bias: Vec::new(),
                d_w1: Vec::new(),
                d_b1: Vec::new(),
                d_w2: Vec::new(),
                d_b2: Vec::new(),
            },
            HeadWeights::Linear {
                norm_weight,
                weight,
                bias,
                ..
            } => Self {
                d_alpha: 0.0,
                d_norm_weight: vec![0.0; norm_weight.len()],
                d_norm_bias: vec![0.0; norm_weight.len()],
                d_w1: vec![0.0; weight.len()],
                d_b1: vec![0.0; bias.len()],
                d_w2: Vec::new(),
                d_b2: Vec::new(),
            },
            HeadWeights::Mlp {
                norm_weight,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                ..
            } => Self {
                d_alpha: 0.0,
                d_norm_weight: vec![0.0; norm_weight.len()],
                d_norm_bias: vec![0.0; norm_weight.len()],
                d_w1: vec![0.0; fc1_weight.len()],
                d_b1: vec![0.0; fc1_bias.len()],
                d_w2: vec![0.0; fc2_weight.len()],
                d_b2: vec![0.0; fc2_bias.len()],
            },
        }
    }

    fn zero(&mut self) {
        self.d_alpha = 0.0;
        self.d_norm_weight.fill(0.0);
        self.d_norm_bias.fill(0.0);
        self.d_w1.fill(0.0);
        self.d_b1.fill(0.0);
        self.d_w2.fill(0.0);
        self.d_b2.fill(0.0);
    }

    fn scale(&mut self, factor: f32) {
        self.d_alpha *= factor;
        for v in &mut self.d_norm_weight {
            *v *= factor;
        }
        for v in &mut self.d_norm_bias {
            *v *= factor;
        }
        for v in &mut self.d_w1 {
            *v *= factor;
        }
        for v in &mut self.d_b1 {
            *v *= factor;
        }
        for v in &mut self.d_w2 {
            *v *= factor;
        }
        for v in &mut self.d_b2 {
            *v *= factor;
        }
    }

    fn l2_norm(&self) -> f32 {
        let mut s = f64::from(self.d_alpha) * f64::from(self.d_alpha);
        for slice in [
            &self.d_norm_weight,
            &self.d_norm_bias,
            &self.d_w1,
            &self.d_b1,
            &self.d_w2,
            &self.d_b2,
        ] {
            for &g in slice {
                s += f64::from(g) * f64::from(g);
            }
        }
        s.sqrt() as f32
    }
}

struct AdamWState {
    m_alpha: f32,
    v_alpha: f32,
    m_nw: Vec<f32>,
    v_nw: Vec<f32>,
    m_nb: Vec<f32>,
    v_nb: Vec<f32>,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    step: u64,
}

impl AdamWState {
    fn for_weights(weights: &HeadWeights) -> Self {
        let g = GradAccum::for_weights(weights);
        Self {
            m_alpha: 0.0,
            v_alpha: 0.0,
            m_nw: vec![0.0; g.d_norm_weight.len()],
            v_nw: vec![0.0; g.d_norm_weight.len()],
            m_nb: vec![0.0; g.d_norm_bias.len()],
            v_nb: vec![0.0; g.d_norm_bias.len()],
            m_w1: vec![0.0; g.d_w1.len()],
            v_w1: vec![0.0; g.d_w1.len()],
            m_b1: vec![0.0; g.d_b1.len()],
            v_b1: vec![0.0; g.d_b1.len()],
            m_w2: vec![0.0; g.d_w2.len()],
            v_w2: vec![0.0; g.d_w2.len()],
            m_b2: vec![0.0; g.d_b2.len()],
            v_b2: vec![0.0; g.d_b2.len()],
            step: 0,
        }
    }

    fn apply(&mut self, weights: &mut HeadWeights, grads: &GradAccum, lr: f32, weight_decay: f32) {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0_f32 - ADAM_BETA1.powi(t);
        let bc2 = 1.0_f32 - ADAM_BETA2.powi(t);

        #[derive(Clone, Copy)]
        struct StepCfg {
            lr: f32,
            wd: f32,
            bc1: f32,
            bc2: f32,
        }

        #[inline]
        fn update_slice(
            params: &mut [f32],
            grads: &[f32],
            m: &mut [f32],
            v: &mut [f32],
            cfg: StepCfg,
        ) {
            for i in 0..params.len() {
                let g = grads[i];
                let mi = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * g;
                let vi = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * g * g;
                m[i] = mi;
                v[i] = vi;
                let m_hat = mi / cfg.bc1;
                let v_hat = vi / cfg.bc2;
                let mut p = params[i];
                if cfg.wd > 0.0 {
                    p -= cfg.lr * cfg.wd * p;
                }
                p -= cfg.lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
                params[i] = p;
            }
        }

        let no_decay = StepCfg {
            lr,
            wd: 0.0,
            bc1,
            bc2,
        };
        let with_decay = StepCfg {
            lr,
            wd: weight_decay,
            bc1,
            bc2,
        };

        match weights {
            HeadWeights::TempOnly => {}
            HeadWeights::Linear {
                alpha,
                norm_weight,
                norm_bias,
                weight,
                bias,
            } => {
                let mut a_arr = [*alpha];
                let mut ma_arr = [self.m_alpha];
                let mut va_arr = [self.v_alpha];
                update_slice(
                    &mut a_arr,
                    &[grads.d_alpha],
                    &mut ma_arr,
                    &mut va_arr,
                    no_decay,
                );
                *alpha = a_arr[0];
                self.m_alpha = ma_arr[0];
                self.v_alpha = va_arr[0];
                update_slice(
                    norm_weight,
                    &grads.d_norm_weight,
                    &mut self.m_nw,
                    &mut self.v_nw,
                    no_decay,
                );
                update_slice(
                    norm_bias,
                    &grads.d_norm_bias,
                    &mut self.m_nb,
                    &mut self.v_nb,
                    no_decay,
                );
                update_slice(
                    weight,
                    &grads.d_w1,
                    &mut self.m_w1,
                    &mut self.v_w1,
                    with_decay,
                );
                update_slice(bias, &grads.d_b1, &mut self.m_b1, &mut self.v_b1, no_decay);
            }
            HeadWeights::Mlp {
                alpha,
                train_alpha,
                norm_weight,
                norm_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
                ..
            } => {
                if *train_alpha {
                    let mut a_arr = [*alpha];
                    let mut ma_arr = [self.m_alpha];
                    let mut va_arr = [self.v_alpha];
                    update_slice(
                        &mut a_arr,
                        &[grads.d_alpha],
                        &mut ma_arr,
                        &mut va_arr,
                        no_decay,
                    );
                    *alpha = a_arr[0];
                    self.m_alpha = ma_arr[0];
                    self.v_alpha = va_arr[0];
                }
                update_slice(
                    norm_weight,
                    &grads.d_norm_weight,
                    &mut self.m_nw,
                    &mut self.v_nw,
                    no_decay,
                );
                update_slice(
                    norm_bias,
                    &grads.d_norm_bias,
                    &mut self.m_nb,
                    &mut self.v_nb,
                    no_decay,
                );
                update_slice(
                    fc1_weight,
                    &grads.d_w1,
                    &mut self.m_w1,
                    &mut self.v_w1,
                    with_decay,
                );
                update_slice(
                    fc1_bias,
                    &grads.d_b1,
                    &mut self.m_b1,
                    &mut self.v_b1,
                    no_decay,
                );
                update_slice(
                    fc2_weight,
                    &grads.d_w2,
                    &mut self.m_w2,
                    &mut self.v_w2,
                    with_decay,
                );
                update_slice(
                    fc2_bias,
                    &grads.d_b2,
                    &mut self.m_b2,
                    &mut self.v_b2,
                    no_decay,
                );
            }
        }
    }
}

/// Forward + exact backward for one example, accumulating into `grads`.
/// Because `h` is frozen, LayerNorm only computes `d_gamma` and `d_beta` (no `d_h` needed).
pub(super) fn forward_backward_example(
    weights: &HeadWeights,
    kind: QuestionKind,
    ex: &PreparedExample<'_>,
    dropout: f32,
    rng: &mut Rng,
    grads: &mut GradAccum,
) -> f64 {
    match weights {
        HeadWeights::TempOnly => 0.0,
        HeadWeights::Linear {
            alpha,
            norm_weight,
            norm_bias,
            weight,
            bias,
        } => {
            let d = ex.hidden.len();
            let out_dim = bias.len();
            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(ex.hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);

            let mut logits = vec![0.0_f32; out_dim];
            for o in 0..out_dim {
                let row = &weight[o * d..(o + 1) * d];
                let mut acc = f64::from(*alpha) * f64::from(ex.base[o]) + f64::from(bias[o]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                logits[o] = acc as f32;
            }

            let mut d_logits = vec![0.0_f32; out_dim];
            let loss = loss_and_grad_single(kind, &logits, ex.target, &mut d_logits);

            let mut d_x_ln = vec![0.0_f32; d];
            for o in 0..out_dim {
                let dl = d_logits[o];
                grads.d_alpha += dl * ex.base[o];
                grads.d_b1[o] += dl;
                let w_row = &weight[o * d..(o + 1) * d];
                let dw_row = &mut grads.d_w1[o * d..(o + 1) * d];
                for i in 0..d {
                    dw_row[i] += dl * x_ln[i];
                    d_x_ln[i] += dl * w_row[i];
                }
            }
            for i in 0..d {
                grads.d_norm_weight[i] += d_x_ln[i] * x_hat[i];
                grads.d_norm_bias[i] += d_x_ln[i];
            }
            loss
        }
        HeadWeights::Mlp {
            alpha,
            train_alpha,
            hidden_dim,
            norm_weight,
            norm_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
        } => {
            let d = ex.hidden.len();
            let h_dim = *hidden_dim;
            let out_dim = fc2_bias.len();

            let mut x_hat = vec![0.0_f32; d];
            let mut x_ln = vec![0.0_f32; d];
            layer_norm_forward(ex.hidden, norm_weight, norm_bias, &mut x_hat, &mut x_ln);

            let keep_prob = 1.0_f32 - dropout;
            let drop_scale = if dropout > 0.0 {
                1.0_f32 / keep_prob
            } else {
                1.0_f32
            };

            let mut act_dropped = vec![0.0_f32; h_dim];
            let mut gelu_grad_masked = vec![0.0_f32; h_dim];
            for j in 0..h_dim {
                let row = &fc1_weight[j * d..(j + 1) * d];
                let mut acc = f64::from(fc1_bias[j]);
                for i in 0..d {
                    acc += f64::from(row[i]) * f64::from(x_ln[i]);
                }
                let (g_val, g_der) = gelu_erf_and_grad(acc as f32);
                let kept = dropout <= 0.0 || rng.next_f32() < keep_prob;
                if kept {
                    act_dropped[j] = g_val * drop_scale;
                    gelu_grad_masked[j] = g_der * drop_scale;
                }
            }

            let mut logits = vec![0.0_f32; out_dim];
            for o in 0..out_dim {
                let row = &fc2_weight[o * h_dim..(o + 1) * h_dim];
                let mut acc = f64::from(*alpha) * f64::from(ex.base[o]) + f64::from(fc2_bias[o]);
                for j in 0..h_dim {
                    acc += f64::from(row[j]) * f64::from(act_dropped[j]);
                }
                logits[o] = acc as f32;
            }

            let mut d_logits = vec![0.0_f32; out_dim];
            let loss = loss_and_grad_single(kind, &logits, ex.target, &mut d_logits);

            let mut d_act = vec![0.0_f32; h_dim];
            for o in 0..out_dim {
                let dl = d_logits[o];
                if *train_alpha {
                    grads.d_alpha += dl * ex.base[o];
                }
                grads.d_b2[o] += dl;
                let w2_row = &fc2_weight[o * h_dim..(o + 1) * h_dim];
                let dw2_row = &mut grads.d_w2[o * h_dim..(o + 1) * h_dim];
                for j in 0..h_dim {
                    dw2_row[j] += dl * act_dropped[j];
                    d_act[j] += dl * w2_row[j];
                }
            }

            let mut d_x_ln = vec![0.0_f32; d];
            for j in 0..h_dim {
                let dh = d_act[j] * gelu_grad_masked[j];
                if dh == 0.0 {
                    continue;
                }
                grads.d_b1[j] += dh;
                let w1_row = &fc1_weight[j * d..(j + 1) * d];
                let dw1_row = &mut grads.d_w1[j * d..(j + 1) * d];
                for i in 0..d {
                    dw1_row[i] += dh * x_ln[i];
                    d_x_ln[i] += dh * w1_row[i];
                }
            }
            for i in 0..d {
                grads.d_norm_weight[i] += d_x_ln[i] * x_hat[i];
                grads.d_norm_bias[i] += d_x_ln[i];
            }
            loss
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn train_single_trial(
    arch: HeadArch,
    hidden_size: usize,
    out_dim: usize,
    kind: QuestionKind,
    train: &[PreparedExample<'_>],
    select: Option<&[PreparedExample<'_>]>,
    lr: f32,
    config: &HeadTrainConfig,
    seed: u64,
) -> Result<(HeadWeights, usize, f64)> {
    let mut rng = Rng::new(seed);
    let mut weights = init_weights(arch, hidden_size, out_dim, &mut rng);
    let mut grads = GradAccum::for_weights(&weights);
    let mut adam = AdamWState::for_weights(&weights);

    let dropout = match arch {
        HeadArch::MlpResidual { dropout, .. } => dropout.clamp(0.0, 0.9),
        HeadArch::TempOnly | HeadArch::LinearResidual => 0.0,
    };

    let mut best_weights = weights.clone();
    let mut best_epoch = 0_usize;
    let mut best_loss = match select {
        Some(sel) => eval_loss(&weights, kind, sel),
        None => eval_loss(&weights, kind, train),
    };
    let mut stale_epochs = 0_usize;

    let batch_size = config.batch_size.max(1).min(train.len());
    let mut order: Vec<usize> = (0..train.len()).collect();

    for epoch in 1..=config.max_epochs {
        rng.shuffle(&mut order);
        // Cosine decay from `lr` to `0.05 * lr`.
        let progress = (epoch.saturating_sub(1)) as f64 / config.max_epochs.max(1) as f64;
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        let epoch_lr = (f64::from(lr) * (0.05 + 0.95 * cosine)) as f32;

        for chunk in order.chunks(batch_size) {
            grads.zero();
            for &idx in chunk {
                forward_backward_example(
                    &weights,
                    kind,
                    &train[idx],
                    dropout,
                    &mut rng,
                    &mut grads,
                );
            }
            grads.scale(1.0_f32 / (chunk.len() as f32));
            let norm = grads.l2_norm();
            if !norm.is_finite() {
                return Err(StrandsDeciderError::InvalidRequest(
                    "non-finite gradient encountered during head training".to_owned(),
                ));
            }
            if config.grad_clip_norm > 0.0 && norm > config.grad_clip_norm {
                grads.scale(config.grad_clip_norm / norm);
            }
            adam.apply(&mut weights, &grads, epoch_lr, config.weight_decay);
        }

        let val_loss = match select {
            Some(sel) => eval_loss(&weights, kind, sel),
            None => eval_loss(&weights, kind, train),
        };
        if val_loss < best_loss - 1e-6 {
            best_loss = val_loss;
            best_weights = weights.clone();
            best_epoch = epoch;
            stale_epochs = 0;
        } else {
            stale_epochs += 1;
            if select.is_some() && config.patience > 0 && stale_epochs >= config.patience {
                break;
            }
        }
    }

    Ok((best_weights, best_epoch, best_loss))
}

/// Fits a post-hoc temperature scalar `T in [0.25, 5.0]` minimizing Bayesian MAP NLL on the
/// selection fold:
/// `mean_NLL(z / T) + (PRIOR_PREC / (2 * N)) * (ln T)^2`, where `PRIOR_PREC = 4.0`
/// (`log T ~ N(0, 0.5^2)`).
///
/// Asymptotically matches exact MLE as `N -> inf`, while preventing degenerate `T -> 0`
/// overconfidence collapse when a small selection fold has zero misclassifications.
pub(super) fn fit_temperature_on_examples(
    weights: &HeadWeights,
    kind: QuestionKind,
    select: &[PreparedExample<'_>],
) -> f32 {
    const PRIOR_PREC: f64 = 4.0;
    if select.is_empty() {
        return 1.0;
    }
    let cached: Vec<(Vec<f32>, HeadTarget)> = select
        .iter()
        .map(|ex| (forward_eval(weights, ex.hidden, &ex.base), ex.target))
        .collect();
    let n = cached.len() as f64;
    let reg = PRIOR_PREC / (2.0 * n);

    let obj_at = |log_t: f64| -> f64 {
        let inv_t = (-log_t).exp();
        let mut total = 0.0_f64;
        for (logits, target) in &cached {
            let scaled: Vec<f64> = logits.iter().map(|&z| f64::from(z) * inv_t).collect();
            let probs = logits_to_probs(kind, &scaled, 1.0);
            total += example_nll(kind, &probs, *target);
        }
        (total / n) + reg * log_t * log_t
    };

    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = 0.25_f64.ln();
    let mut b = 5.0_f64.ln();
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = obj_at(c);
    let mut fd = obj_at(d);

    for _ in 0..48 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = obj_at(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = obj_at(d);
        }
    }
    let best_log_t = 0.5 * (a + b);
    let best_t = best_log_t.exp();
    // Only deviate from 1.0 when MAP objective genuinely improves.
    if obj_at(best_log_t) + 1e-6 < obj_at(0.0) {
        best_t as f32
    } else {
        1.0
    }
}

pub(super) fn logits_to_probs(kind: QuestionKind, logits: &[f64], temperature: f64) -> Vec<f64> {
    let inv_t = 1.0 / temperature;
    match kind {
        QuestionKind::Noul => {
            let z = logits[0] * inv_t;
            let p_true = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            // `strands-decider` orders `noul` probabilities as `[p_false, p_true]`.
            vec![1.0 - p_true, p_true]
        }
        QuestionKind::Choice | QuestionKind::Score => {
            let max_s = logits
                .iter()
                .map(|&z| z * inv_t)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut exps = Vec::with_capacity(logits.len());
            let mut sum = 0.0_f64;
            for &z in logits {
                let e = (z * inv_t - max_s).exp();
                sum += e;
                exps.push(e);
            }
            exps.into_iter().map(|e| e / sum).collect()
        }
    }
}

fn example_nll(kind: QuestionKind, probs: &[f64], target: HeadTarget) -> f64 {
    const EPS: f64 = 1e-12;
    match (kind, target) {
        (QuestionKind::Noul, HeadTarget::Noul(y)) => {
            let yf = f64::from(y);
            let p_true = probs[1].clamp(EPS, 1.0 - EPS);
            -(yf * p_true.ln() + (1.0 - yf) * (1.0 - p_true).ln())
        }
        (QuestionKind::Choice | QuestionKind::Score, HeadTarget::Class(c)) => {
            -(probs[c].clamp(EPS, 1.0)).ln()
        }
        _ => 0.0,
    }
}

/// Computes Accuracy, Macro-F1, NLL, Brier score, and 10-bin ECE over predicted probability
/// vectors.
#[must_use]
pub fn compute_metrics(
    kind: QuestionKind,
    num_options: usize,
    probs_list: &[Vec<f64>],
    targets: &[HeadTarget],
) -> EvalMetrics {
    let n = probs_list.len().min(targets.len());
    if n == 0 {
        return EvalMetrics {
            count: 0,
            accuracy: 0.0,
            macro_f1: 0.0,
            nll: 0.0,
            brier: 0.0,
            ece: 0.0,
        };
    }

    let mut correct = 0_usize;
    let mut nll_sum = 0.0_f64;
    let mut brier_sum = 0.0_f64;
    let mut tp = vec![0_usize; num_options];
    let mut fp = vec![0_usize; num_options];
    let mut fn_cnt = vec![0_usize; num_options];
    let mut support = vec![0_usize; num_options];

    const BINS: usize = 10;
    let mut bin_count = [0_usize; BINS];
    let mut bin_conf = [0.0_f64; BINS];
    let mut bin_acc = [0.0_f64; BINS];

    for (probs, &target) in probs_list.iter().zip(targets.iter()) {
        nll_sum += example_nll(kind, probs, target);
        let (true_cls, pred_cls, conf) = match (kind, target) {
            (QuestionKind::Noul, HeadTarget::Noul(y)) => {
                let p_true = probs[1];
                let t = usize::from(y >= 0.5);
                let p = usize::from(p_true >= 0.5);
                let diff = p_true - f64::from(y);
                brier_sum += diff * diff;
                (t, p, if p == 1 { p_true } else { 1.0 - p_true })
            }
            (QuestionKind::Choice | QuestionKind::Score, HeadTarget::Class(c)) => {
                let mut best_i = 0_usize;
                let mut best_p = f64::NEG_INFINITY;
                for (i, &p) in probs.iter().enumerate() {
                    if p > best_p {
                        best_p = p;
                        best_i = i;
                    }
                    let y_i = if i == c { 1.0 } else { 0.0 };
                    let diff = p - y_i;
                    brier_sum += diff * diff;
                }
                (c, best_i, best_p)
            }
            _ => (0, 0, 0.0),
        };
        let is_right = pred_cls == true_cls;
        if is_right {
            correct += 1;
            tp[true_cls] += 1;
        } else {
            fp[pred_cls] += 1;
            fn_cnt[true_cls] += 1;
        }
        support[true_cls] += 1;

        let bin = ((conf * (BINS as f64)).floor() as usize).min(BINS - 1);
        bin_count[bin] += 1;
        bin_conf[bin] += conf;
        if is_right {
            bin_acc[bin] += 1.0;
        }
    }

    let mut f1_sum = 0.0_f64;
    let mut active_classes = 0_usize;
    for c in 0..num_options {
        if support[c] == 0 {
            continue;
        }
        active_classes += 1;
        let denom = 2 * tp[c] + fp[c] + fn_cnt[c];
        if denom > 0 {
            f1_sum += (2 * tp[c]) as f64 / (denom as f64);
        }
    }
    let macro_f1 = if active_classes > 0 {
        f1_sum / (active_classes as f64)
    } else {
        0.0
    };

    let mut ece = 0.0_f64;
    for b in 0..BINS {
        if bin_count[b] > 0 {
            let avg_conf = bin_conf[b] / (bin_count[b] as f64);
            let avg_acc = bin_acc[b] / (bin_count[b] as f64);
            ece += ((bin_count[b] as f64) / (n as f64)) * (avg_conf - avg_acc).abs();
        }
    }

    EvalMetrics {
        count: n,
        accuracy: (correct as f64) / (n as f64),
        macro_f1,
        nll: nll_sum / (n as f64),
        brier: brier_sum / (n as f64),
        ece,
    }
}
