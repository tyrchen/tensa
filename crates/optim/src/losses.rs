//! Complete Cross-Modal Differentiable Loss Library (16+ losses including exact log-space
//! [`ctc_loss`], [`info_nce_loss`], [`focal_loss`], [`kl_div_loss`], [`triplet_margin_loss`],
//! [`cosine_embedding_loss`], GAN Hinge / Non-Saturating, and higher-order [`wgan_gp_penalty`])
//! (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::sync::Arc;

use rayon::prelude::*;
use tensa_autograd::{GradNode, Variable, grad, is_grad_enabled};
use tensa_tensor::{PrimBackend, Tensor};

use crate::error::{OptimError, Result};

/// Standard mean cross-entropy loss over `[N, C]` logits and `[N]` `I32` targets.
///
/// # Errors
/// Propagates shape/execution errors.
pub fn cross_entropy<B: PrimBackend>(
    logits: &Variable<B>,
    targets: &Tensor<B>,
) -> Result<Variable<B>> {
    Ok(logits.cross_entropy_logits(targets)?)
}

/// Numerically stable Binary Cross-Entropy with Logits:
/// `mean(max(x, 0) - x * y + ln(1 + exp(-|x|)))`.
///
/// # Errors
/// Propagates shape/execution errors.
pub fn bce_with_logits<B: PrimBackend>(
    logits: &Variable<B>,
    targets: &Variable<B>,
) -> Result<Variable<B>> {
    let relu_x = logits.relu()?;
    let neg_abs = logits.abs()?.neg()?;
    let log_term = neg_abs.softplus()?; // ln(1 + exp(-|x|))
    Ok(relu_x
        .sub(&logits.mul(targets)?)?
        .add(&log_term)?
        .mean_all()?)
}

/// Mean squared error loss.
///
/// # Errors
/// Propagates execution errors.
pub fn mse_loss<B: PrimBackend>(pred: &Variable<B>, target: &Variable<B>) -> Result<Variable<B>> {
    Ok(pred.mse_loss(target)?)
}

/// Mean absolute error (L1) loss.
///
/// # Errors
/// Propagates execution errors.
pub fn l1_loss<B: PrimBackend>(pred: &Variable<B>, target: &Variable<B>) -> Result<Variable<B>> {
    Ok(pred.l1_loss(target)?)
}

/// Smooth L1 / Huber loss.
///
/// # Errors
/// Propagates execution errors.
pub fn smooth_l1_loss<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    beta: f32,
) -> Result<Variable<B>> {
    Ok(pred.huber_loss(target, beta)?)
}

/// KL Divergence `mean_batch(sum_class(target_probs * (log(target_probs) - log_probs)))`
/// (distillation / RLHF KL penalty).
///
/// # Errors
/// Propagates shape/execution errors.
pub fn kl_div_loss<B: PrimBackend>(
    student_log_probs: &Variable<B>,
    teacher_probs: &Variable<B>,
    eps: f32,
) -> Result<Variable<B>> {
    let log_t = teacher_probs.add_scalar(eps)?.log()?;
    let per_elem = teacher_probs.mul(&log_t.sub(student_log_probs)?)?;
    Ok(per_elem.sum_dim(-1, false)?.mean_all()?)
}

/// Symmetric CLIP / InfoNCE contrastive loss over `[N, D]` embeddings `a` and `b` with temperature.
///
/// # Errors
/// Propagates shape/execution errors.
pub fn info_nce_loss<B: PrimBackend>(
    emb_a: &Variable<B>,
    emb_b: &Variable<B>,
    temperature: f32,
) -> Result<Variable<B>> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(OptimError::InvalidConfig(format!(
            "info_nce_loss temperature must be finite and > 0, got {temperature}"
        )));
    }
    let norm_a = emb_a
        .square()?
        .sum_dim(-1, true)?
        .add_scalar(1e-8)?
        .rsqrt()?;
    let norm_b = emb_b
        .square()?
        .sum_dim(-1, true)?
        .add_scalar(1e-8)?
        .rsqrt()?;
    let a = emb_a.mul(&norm_a)?;
    let b = emb_b.mul(&norm_b)?;
    let logits = a
        .matmul_transposed(&b, false, true)?
        .div_scalar(temperature)?;
    let n = emb_a.dims()[0];
    let labels: Vec<i32> = (0..n as i32).collect();
    let tgt = Tensor::from_slice_i32(emb_a.device(), &labels, [n])?;
    let l1 = logits.cross_entropy_logits(&tgt)?;
    let l2 = logits.t()?.cross_entropy_logits(&tgt)?;
    Ok(l1.add(&l2)?.mul_scalar(0.5)?)
}

/// Multi-class Focal Loss (`-(1 - p_t)^gamma * log(p_t)`, Lin et al. 2017) over `[N, C]` logits.
///
/// # Errors
/// Propagates shape/execution errors.
pub fn focal_loss<B: PrimBackend>(
    logits: &Variable<B>,
    targets: &Tensor<B>,
    gamma: f32,
) -> Result<Variable<B>> {
    let lsm = logits.log_softmax(-1)?;
    let idx = targets.unsqueeze(1)?;
    let log_pt = lsm.gather(1, &idx)?;
    let pt = log_pt.exp()?;
    let modulating = pt.affine(-1.0, 1.0)?.pow_scalar(gamma)?;
    Ok(modulating.mul(&log_pt)?.neg()?.mean_all()?)
}

/// Triplet Margin Loss: `mean(max(0, ||a - p||_2 - ||a - n||_2 + margin))`.
///
/// # Errors
/// Propagates shape/execution errors.
pub fn triplet_margin_loss<B: PrimBackend>(
    anchor: &Variable<B>,
    positive: &Variable<B>,
    negative: &Variable<B>,
    margin: f32,
) -> Result<Variable<B>> {
    let dp = anchor
        .sub(positive)?
        .square()?
        .sum_dim(-1, false)?
        .add_scalar(1e-8)?
        .sqrt()?;
    let dn = anchor
        .sub(negative)?
        .square()?
        .sum_dim(-1, false)?
        .add_scalar(1e-8)?
        .sqrt()?;
    Ok(dp.sub(&dn)?.add_scalar(margin)?.relu()?.mean_all()?)
}

/// Cosine Embedding Loss (`y = +1 -> 1 - cos(a, b)`, `y = -1 -> max(0, cos(a, b) - margin)`).
///
/// # Errors
/// Propagates shape/execution errors.
pub fn cosine_embedding_loss<B: PrimBackend>(
    a: &Variable<B>,
    b: &Variable<B>,
    y_sign: &Tensor<B>,
    margin: f32,
) -> Result<Variable<B>> {
    let na = a.square()?.sum_dim(-1, true)?.add_scalar(1e-8)?.rsqrt()?;
    let nb = b.square()?.sum_dim(-1, true)?.add_scalar(1e-8)?.rsqrt()?;
    let cos = a.mul(&na)?.mul(&b.mul(&nb)?)?.sum_dim(-1, false)?;
    let pos_loss = cos.affine(-1.0, 1.0)?;
    let neg_loss = cos.sub_scalar(margin)?.relu()?;
    let zero = Tensor::zeros(a.device(), [1], tensa_core::DType::F32)?;
    let is_pos = y_sign.gt(&zero)?;
    Ok(pos_loss.where_cond(&is_pos, &neg_loss)?.mean_all()?)
}

/// GAN Hinge Discriminator loss: `mean(relu(1 - real) + relu(1 + fake))`.
///
/// # Errors
/// Propagates execution errors.
pub fn gan_hinge_d_loss<B: PrimBackend>(
    d_real: &Variable<B>,
    d_fake: &Variable<B>,
) -> Result<Variable<B>> {
    let lr = d_real.affine(-1.0, 1.0)?.relu()?.mean_all()?;
    let lf = d_fake.add_scalar(1.0)?.relu()?.mean_all()?;
    Ok(lr.add(&lf)?)
}

/// GAN Hinge Generator loss: `-mean(d_fake)`.
///
/// # Errors
/// Propagates execution errors.
pub fn gan_hinge_g_loss<B: PrimBackend>(d_fake: &Variable<B>) -> Result<Variable<B>> {
    Ok(d_fake.mean_all()?.neg()?)
}

/// Non-saturating GAN Discriminator loss (`softplus(-d_real) + softplus(d_fake)`).
///
/// # Errors
/// Propagates execution errors.
pub fn gan_nonsaturating_d_loss<B: PrimBackend>(
    d_real: &Variable<B>,
    d_fake: &Variable<B>,
) -> Result<Variable<B>> {
    Ok(d_real
        .neg()?
        .softplus()?
        .mean_all()?
        .add(&d_fake.softplus()?.mean_all()?)?)
}

/// Non-saturating GAN Generator loss (`softplus(-d_fake)`).
///
/// # Errors
/// Propagates execution errors.
pub fn gan_nonsaturating_g_loss<B: PrimBackend>(d_fake: &Variable<B>) -> Result<Variable<B>> {
    Ok(d_fake.neg()?.softplus()?.mean_all()?)
}

/// WGAN-GP Gradient Penalty (`lambda * mean((||grad_x D(x_hat)||_2 - 1)^2)`) built directly on
/// `tensa_autograd::grad(..., create_graph = true)` so `.backward()` differentiates cleanly into
/// the discriminator's weights!
///
/// # Errors
/// Propagates forward/autograd errors.
pub fn wgan_gp_penalty<B, F>(
    x_interp: &Variable<B>,
    discriminator: F,
    lambda_gp: f32,
) -> Result<Variable<B>>
where
    B: PrimBackend,
    F: FnOnce(&Variable<B>) -> tensa_autograd::Result<Variable<B>>,
{
    let d_out = discriminator(x_interp)?;
    let d_sum = d_out.sum_all()?;
    let gx = grad(&[&d_sum], &[x_interp], None, true, false)?
        .into_iter()
        .next()
        .flatten()
        .ok_or_else(|| OptimError::InvalidConfig("wgan_gp: x_interp unused".to_owned()))?;
    let flat = gx.flatten(1, -1)?;
    let norm = flat.square()?.sum_dim(1, false)?.add_scalar(1e-8)?.sqrt()?;
    Ok(norm
        .sub_scalar(1.0)?
        .square()?
        .mean_all()?
        .mul_scalar(lambda_gp)?)
}

// ================================================================================================
// Exact Log-Space Connectionist Temporal Classification (CTC) Loss + Exact Analytic Backward
// ================================================================================================

#[inline(always)]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Exact log-space Connectionist Temporal Classification (`CTC`) loss for Audio/ASR training
/// (Graves et al., 2006) with exact forward-backward analytic gradients matching PyTorch
/// `F.ctc_loss`.
///
/// - `logits`: `[B, T, V]` unnormalized frame logits (log_softmax computed internally).
/// - `targets`: per-batch target token sequences (excluding `blank_id`).
/// - `blank_id`: vocabulary index reserved for the CTC blank symbol (typically `0`).
///
/// # Errors
/// Returns [`OptimError::InvalidConfig`] on invalid shapes or `T < target_len`.
pub fn ctc_loss<B: PrimBackend>(
    logits: &Variable<B>,
    targets: &[&[usize]],
    blank_id: usize,
) -> Result<Variable<B>> {
    if logits.rank() != 3 || logits.dims()[0] != targets.len() {
        return Err(OptimError::InvalidConfig(format!(
            "ctc_loss expects logits [B, T, V] matching targets len {}, got {:?}",
            targets.len(),
            logits.dims()
        )));
    }
    let (batch, t_len, vocab) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
    if t_len == 0 || vocab == 0 || blank_id >= vocab {
        return Err(OptimError::InvalidConfig(format!(
            "ctc_loss requires T > 0, V > 0, and blank_id ({blank_id}) < V ({vocab}), got \
             T={t_len}"
        )));
    }
    for (b, tgt) in targets.iter().enumerate() {
        for &tok in *tgt {
            if tok >= vocab {
                return Err(OptimError::InvalidConfig(format!(
                    "ctc_loss target[{b}] token {tok} out of bounds for vocab {vocab}"
                )));
            }
        }
        let min_frames = tgt.len() + tgt.windows(2).filter(|w| w[0] == w[1]).count();
        if t_len < min_frames {
            return Err(OptimError::InvalidConfig(format!(
                "ctc_loss target[{b}] requires at least {min_frames} frames (target_len={}), but \
                 T={t_len}",
                tgt.len()
            )));
        }
    }
    let log_probs_t = logits.data().log_softmax(-1)?;
    let lp_h = log_probs_t.to_vec_f32()?;

    let mut grad_logits = vec![0.0_f32; batch * t_len * vocab];
    let inv_b = 1.0 / (batch.max(1) as f64);

    let total_loss: f64 = tensa_cpu::par_install(|| {
        grad_logits
            .par_chunks_mut(t_len * vocab)
            .enumerate()
            .map(|(b, grad_b)| {
                let tgt = targets[b];
                let s_len = 2 * tgt.len() + 1;
                let mut ext = vec![blank_id; s_len];
                for (i, &tok) in tgt.iter().enumerate() {
                    ext[2 * i + 1] = tok;
                }
                let lp_b = &lp_h[b * t_len * vocab..(b + 1) * t_len * vocab];

                // Flat contiguous DP arrays: alpha[t * s_len + s], beta[t * s_len + s]
                let mut alpha = vec![f64::NEG_INFINITY; t_len * s_len];
                alpha[0] = f64::from(lp_b[ext[0]]);
                if s_len > 1 {
                    alpha[1] = f64::from(lp_b[ext[1]]);
                }
                for t in 1..t_len {
                    let prev = (t - 1) * s_len;
                    let cur = t * s_len;
                    let lp_t = &lp_b[t * vocab..(t + 1) * vocab];
                    let s_max = (2 * t + 1).min(s_len - 1);
                    let rem_steps = 2 * (t_len - 1 - t) + 1;
                    let s_min = (s_len - 1).saturating_sub(rem_steps);
                    for s in s_min..=s_max {
                        let mut acc = alpha[prev + s];
                        if s >= 1 {
                            acc = log_add_exp(acc, alpha[prev + s - 1]);
                        }
                        if s >= 2 && ext[s] != blank_id && ext[s] != ext[s - 2] {
                            acc = log_add_exp(acc, alpha[prev + s - 2]);
                        }
                        alpha[cur + s] = acc + f64::from(lp_t[ext[s]]);
                    }
                }
                let last_row = (t_len - 1) * s_len;
                let log_z = if s_len > 1 {
                    log_add_exp(alpha[last_row + s_len - 1], alpha[last_row + s_len - 2])
                } else {
                    alpha[last_row]
                };

                let mut beta = vec![f64::NEG_INFINITY; t_len * s_len];
                beta[last_row + s_len - 1] = 0.0;
                if s_len > 1 {
                    beta[last_row + s_len - 2] = 0.0;
                }
                for t in (0..t_len - 1).rev() {
                    let next = (t + 1) * s_len;
                    let cur = t * s_len;
                    let lp_next = &lp_b[(t + 1) * vocab..(t + 2) * vocab];
                    let s_max = (2 * t + 1).min(s_len - 1);
                    let rem_steps = 2 * (t_len - 1 - t) + 1;
                    let s_min = (s_len - 1).saturating_sub(rem_steps);
                    for s in s_min..=s_max {
                        let mut acc = beta[next + s] + f64::from(lp_next[ext[s]]);
                        if s + 1 < s_len {
                            acc = log_add_exp(
                                acc,
                                beta[next + s + 1] + f64::from(lp_next[ext[s + 1]]),
                            );
                        }
                        if s + 2 < s_len && ext[s] != blank_id && ext[s] != ext[s + 2] {
                            acc = log_add_exp(
                                acc,
                                beta[next + s + 2] + f64::from(lp_next[ext[s + 2]]),
                            );
                        }
                        beta[cur + s] = acc;
                    }
                }

                let inv_b_f32 = inv_b as f32;
                for t in 0..t_len {
                    let lp_t = &lp_b[t * vocab..(t + 1) * vocab];
                    let out_t = &mut grad_b[t * vocab..(t + 1) * vocab];
                    for (o, &lp_v) in out_t.iter_mut().zip(lp_t) {
                        *o = lp_v.exp() * inv_b_f32;
                    }
                    let row = t * s_len;
                    let s_max = (2 * t + 1).min(s_len - 1);
                    let rem_steps = 2 * (t_len - 1 - t) + 1;
                    let s_min = (s_len - 1).saturating_sub(rem_steps);
                    for s in s_min..=s_max {
                        let log_ab = alpha[row + s] + beta[row + s] - log_z;
                        if log_ab > -80.0 {
                            out_t[ext[s]] -= (log_ab.exp() * inv_b) as f32;
                        }
                    }
                }
                -log_z * inv_b
            })
            .sum()
    });

    let loss_t = Tensor::from_slice_f32(logits.device(), &[total_loss as f32], [])?;
    let g_tensor = Tensor::from_slice_f32(logits.device(), &grad_logits, [batch, t_len, vocab])?;
    let gnode = (is_grad_enabled() && logits.requires_grad()).then(|| {
        Arc::new(GradNode::new(
            "ctc_loss",
            vec![logits.clone()],
            move |g_out| {
                let gv = Variable::constant(g_tensor.clone());
                Ok(vec![Some(gv.mul(g_out)?)])
            },
        ))
    });
    Ok(Variable::from_op(loss_t, gnode))
}
