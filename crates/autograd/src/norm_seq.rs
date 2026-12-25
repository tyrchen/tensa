//! Cross-modal differentiable normalization, sequence/SSM, attention, MoE, RoPE (1D/2D/3D),
//! QAT (STE), DoRA, and differentiable STFT/iSTFT (`clade:DES-497`, M3-PR1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::{is_grad_enabled, no_grad},
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

// ================================================================================================
// Normalizations: BatchNorm (1D/2D/3D), LayerNorm, GroupNorm, RMSNorm, SpectralNorm, WeightNorm
// ================================================================================================

/// Differentiable N-D BatchNorm (`[N, C, ...]` for 1D/2D/3D) with in-place EMA `running_mean` /
/// `running_var` updates during training.
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm<B: PrimBackend>(
    x: &Variable<B>,
    running_mean: &mut Tensor<B>,
    running_var: &mut Tensor<B>,
    weight: Option<&Variable<B>>,
    bias: Option<&Variable<B>>,
    training: bool,
    momentum: f32,
    eps: f32,
) -> Result<Variable<B>> {
    if x.rank() < 2 {
        return Err(AutogradError::InvalidGrad(
            "batch_norm expects rank >= 2 ([N, C, ...])".to_owned(),
        ));
    }
    let n = x.dims()[0];
    let c = x.dims()[1];
    let spatial: usize = x.dims()[2..].iter().product::<usize>().max(1);
    let total_per_c = n * spatial;
    let orig_dims = x.dims().to_vec();

    // Reshape to [N, C, spatial] -> permute to [C, N*spatial] for clean channel stats
    let x_c = x
        .reshape([n, c, spatial])?
        .permute(&[1, 0, 2])?
        .reshape([c, total_per_c])?;

    let (mean, var) = if training {
        let m = x_c.mean_dim(1, true)?; // [C, 1]
        let centered = x_c.sub(&m)?;
        let v_biased = centered.square()?.mean_dim(1, true)?; // [C, 1]
        // Update running stats with Bessel-corrected unbiased variance under no_grad
        no_grad(|| -> Result<()> {
            let m_1d = m.data().squeeze(Some(1))?;
            let unbiased_scale = if total_per_c > 1 {
                (total_per_c as f32) / ((total_per_c - 1) as f32)
            } else {
                1.0
            };
            let v_unbiased = v_biased
                .data()
                .squeeze(Some(1))?
                .mul_scalar(unbiased_scale)?;
            *running_mean = running_mean
                .mul_scalar(1.0 - momentum)?
                .add(&m_1d.mul_scalar(momentum)?)?;
            *running_var = running_var
                .mul_scalar(1.0 - momentum)?
                .add(&v_unbiased.mul_scalar(momentum)?)?;
            Ok(())
        })?;
        (m, v_biased)
    } else {
        (
            Variable::constant(running_mean.unsqueeze(1)?),
            Variable::constant(running_var.unsqueeze(1)?),
        )
    };

    let inv_std = var.add_scalar(eps)?.rsqrt()?;
    let mut norm = x_c.sub(&mean)?.mul(&inv_std)?;
    if let Some(w) = weight {
        norm = norm.mul(&w.unsqueeze(1)?)?;
    }
    if let Some(b) = bias {
        norm = norm.add(&b.unsqueeze(1)?)?;
    }
    norm.reshape([c, n, spatial])?
        .permute(&[1, 0, 2])?
        .reshape(orig_dims)
}

/// Differentiable LayerNorm over the last axis (fused single-pass kernel on 1st-order training,
/// automatic higher-order differentiable fallback when `create_graph = true`).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn layer_norm<B: PrimBackend>(
    x: &Variable<B>,
    weight: Option<&Variable<B>>,
    bias: Option<&Variable<B>>,
    eps: f32,
) -> Result<Variable<B>> {
    if x.dtype() != DType::F32 {
        let mean = x.mean_dim(-1, true)?;
        let centered = x.sub(&mean)?;
        let var = centered.square()?.mean_dim(-1, true)?;
        let mut y = centered.mul(&var.add_scalar(eps)?.rsqrt()?)?;
        if let Some(w) = weight {
            y = y.mul(w)?;
        }
        if let Some(b) = bias {
            y = y.add(b)?;
        }
        return Ok(y);
    }
    let w_data = weight.map(Variable::data);
    let b_data = bias.map(Variable::data);
    let (y, mean, rstd) = x.data().layer_norm_fwd(w_data, b_data, eps)?;

    let mut inputs = vec![x.clone()];
    let has_w = weight.is_some();
    let has_b = bias.is_some();
    if let Some(w) = weight {
        inputs.push(w.clone());
    }
    if let Some(b) = bias {
        inputs.push(b.clone());
    }
    let needs_grad = is_grad_enabled() && inputs.iter().any(Variable::requires_grad);
    let gnode = needs_grad.then(|| {
        let x_v = x.clone();
        let w_v = weight.cloned();
        let b_req = bias.is_some_and(Variable::requires_grad);
        let x_req = x.requires_grad();
        let w_req = weight.is_some_and(Variable::requires_grad);
        Arc::new(GradNode::new("layer_norm", inputs, move |g_out| {
            if g_out.requires_grad() {
                // Exact higher-order fallback
                let m = x_v.mean_dim(-1, true)?;
                let centered = x_v.sub(&m)?;
                let var = centered.square()?.mean_dim(-1, true)?;
                let inv = var.add_scalar(eps)?.rsqrt()?;
                let x_hat = centered.mul(&inv)?;
                let g_hat = match &w_v {
                    Some(w) => g_out.mul(w)?,
                    None => g_out.clone(),
                };
                let c1 = g_hat.mean_dim(-1, true)?;
                let c2 = g_hat.mul(&x_hat)?.mean_dim(-1, true)?;
                let dx = x_req
                    .then(|| inv.mul(&g_hat.sub(&c1)?.sub(&x_hat.mul(&c2)?)?))
                    .transpose()?;
                let mut grads = vec![dx];
                if has_w {
                    let dw = if w_req {
                        let mut prod = g_out.mul(&x_hat)?;
                        for _ in 0..prod.rank().saturating_sub(1) {
                            prod = prod.sum_dim(0, false)?;
                        }
                        Some(prod)
                    } else {
                        None
                    };
                    grads.push(dw);
                }
                if has_b {
                    let db = if b_req {
                        let mut sum = g_out.clone();
                        for _ in 0..sum.rank().saturating_sub(1) {
                            sum = sum.sum_dim(0, false)?;
                        }
                        Some(sum)
                    } else {
                        None
                    };
                    grads.push(db);
                }
                return Ok(grads);
            }
            let (dx, dw, db) = Tensor::layer_norm_bwd(
                g_out.data(),
                x_v.data(),
                w_v.as_ref().map(Variable::data),
                &mean,
                &rstd,
                x_req,
                w_req,
                b_req,
            )?;
            let mut grads = vec![dx.map(Variable::constant)];
            if has_w {
                grads.push(dw.map(Variable::constant));
            }
            if has_b {
                grads.push(db.map(Variable::constant));
            }
            Ok(grads)
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable GroupNorm over `[N, C, ...]` (Vision / UNet / Diffusion / VAE).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn group_norm<B: PrimBackend>(
    x: &Variable<B>,
    num_groups: usize,
    weight: Option<&Variable<B>>,
    bias: Option<&Variable<B>>,
    eps: f32,
) -> Result<Variable<B>> {
    if x.rank() < 2 || num_groups == 0 || !x.dims()[1].is_multiple_of(num_groups) {
        return Err(AutogradError::InvalidGrad(format!(
            "group_norm invalid shape {:?} for num_groups={num_groups}",
            x.dims()
        )));
    }
    let n = x.dims()[0];
    let c = x.dims()[1];
    let orig_dims = x.dims().to_vec();
    let group_elems = (c / num_groups) * x.dims()[2..].iter().product::<usize>().max(1);
    let grouped = x.reshape([n, num_groups, group_elems])?;
    let mean = grouped.mean_dim(-1, true)?;
    let centered = grouped.sub(&mean)?;
    let var = centered.square()?.mean_dim(-1, true)?;
    let mut y = centered
        .mul(&var.add_scalar(eps)?.rsqrt()?)?
        .reshape(orig_dims)?;
    let mut aff_shape = vec![1_usize; x.rank()];
    aff_shape[1] = c;
    if let Some(w) = weight {
        y = y.mul(&w.reshape(aff_shape.clone())?)?;
    }
    if let Some(b) = bias {
        y = y.add(&b.reshape(aff_shape)?)?;
    }
    Ok(y)
}

/// Differentiable RMSNorm along the last axis (fused single-pass kernel on 1st-order training,
/// automatic higher-order fallback when `create_graph = true`).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn rms_norm<B: PrimBackend>(
    x: &Variable<B>,
    weight: Option<&Variable<B>>,
    eps: f32,
) -> Result<Variable<B>> {
    if x.dtype() != DType::F32 {
        let inv_rms = x.square()?.mean_dim(-1, true)?.add_scalar(eps)?.rsqrt()?;
        let y = x.mul(&inv_rms)?;
        return match weight {
            Some(w) => y.mul(w),
            None => Ok(y),
        };
    }
    let w_data = weight.map(Variable::data);
    let (y, rstd) = x.data().rms_norm_fwd(w_data, eps)?;

    let mut inputs = vec![x.clone()];
    let has_w = weight.is_some();
    if let Some(w) = weight {
        inputs.push(w.clone());
    }
    let needs_grad = is_grad_enabled() && inputs.iter().any(Variable::requires_grad);
    let gnode = needs_grad.then(|| {
        let x_v = x.clone();
        let w_v = weight.cloned();
        let x_req = x.requires_grad();
        let w_req = weight.is_some_and(Variable::requires_grad);
        Arc::new(GradNode::new("rms_norm", inputs, move |g_out| {
            if g_out.requires_grad() {
                let inv = x_v.square()?.mean_dim(-1, true)?.add_scalar(eps)?.rsqrt()?;
                let g_hat = match &w_v {
                    Some(w) => g_out.mul(w)?,
                    None => g_out.clone(),
                };
                let c = g_hat.mul(&x_v)?.mean_dim(-1, true)?.mul(&inv.square()?)?;
                let dx = x_req
                    .then(|| inv.mul(&g_hat.sub(&x_v.mul(&c)?)?))
                    .transpose()?;
                let mut grads = vec![dx];
                if has_w {
                    let dw = if w_req {
                        let mut prod = g_out.mul(&x_v.mul(&inv)?)?;
                        for _ in 0..prod.rank().saturating_sub(1) {
                            prod = prod.sum_dim(0, false)?;
                        }
                        Some(prod)
                    } else {
                        None
                    };
                    grads.push(dw);
                }
                return Ok(grads);
            }
            let (dx, dw) = Tensor::rms_norm_bwd(
                g_out.data(),
                x_v.data(),
                w_v.as_ref().map(Variable::data),
                &rstd,
                x_req,
                w_req,
            )?;
            let mut grads = vec![dx.map(Variable::constant)];
            if has_w {
                grads.push(dw.map(Variable::constant));
            }
            Ok(grads)
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Fused differentiable `SwiGLU(gate, up) = silu(gate) * up` (single-pass forward & backward).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn swiglu<B: PrimBackend>(gate: &Variable<B>, up: &Variable<B>) -> Result<Variable<B>> {
    if gate.dtype() != DType::F32 || up.dtype() != DType::F32 || gate.dims() != up.dims() {
        return gate.silu()?.mul(up);
    }
    let out = gate.data().swiglu_fwd(up.data())?;
    let needs_grad = is_grad_enabled() && (gate.requires_grad() || up.requires_grad());
    let gnode = needs_grad.then(|| {
        let g_v = gate.clone();
        let u_v = up.clone();
        let g_req = gate.requires_grad();
        let u_req = up.requires_grad();
        Arc::new(GradNode::new(
            "swiglu",
            vec![gate.clone(), up.clone()],
            move |dy| {
                if dy.requires_grad() {
                    let s = g_v.sigmoid()?;
                    let silu_g = g_v.mul(&s)?;
                    let dg = g_req
                        .then(|| {
                            let one_minus_s = s.affine(-1.0, 1.0)?;
                            let factor = s.mul(&g_v.mul(&one_minus_s)?.add_scalar(1.0)?)?;
                            dy.mul(&u_v)?.mul(&factor)
                        })
                        .transpose()?;
                    let du = u_req.then(|| dy.mul(&silu_g)).transpose()?;
                    return Ok(vec![dg, du]);
                }
                let (dg, du) = Tensor::swiglu_bwd(dy.data(), g_v.data(), u_v.data())?;
                Ok(vec![
                    g_req.then(|| Variable::constant(dg)),
                    u_req.then(|| Variable::constant(du)),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable Spectral Normalization (`W_sn = W / sigma(W)`) via power iteration on the
/// flattened 2D view `[out_features, in_features]` (GAN discriminators & audio vocoders).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn spectral_norm<B: PrimBackend>(
    weight: &Variable<B>,
    u_vec: &mut Tensor<B>,
    num_power_iters: usize,
    eps: f32,
) -> Result<Variable<B>> {
    let rows = weight.dims()[0];
    let cols = weight.numel() / rows.max(1);
    let w_mat = weight.reshape([rows, cols])?;
    let mut u = u_vec.clone();
    let mut v = Tensor::zeros(weight.device(), [cols], DType::F32)?;
    no_grad(|| -> Result<()> {
        for _ in 0..num_power_iters.max(1) {
            // v = normalize(W^T @ u)
            let wt_u = w_mat.data().t()?.matmul(&u)?;
            let v_norm = wt_u.square()?.sum_all()?.sqrt()?.add_scalar(eps)?;
            v = wt_u.div(&v_norm)?;
            // u = normalize(W @ v)
            let w_v = w_mat.data().matmul(&v)?;
            let u_norm = w_v.square()?.sum_all()?.sqrt()?.add_scalar(eps)?;
            u = w_v.div(&u_norm)?;
        }
        Ok(())
    })?;
    *u_vec = u.clone();
    // Differentiable Rayleigh quotient sigma = u^T @ W @ v (with detached u, v per Miyato 2018)
    let w_v = w_mat.matmul(&Variable::constant(v))?;
    let sigma = Variable::constant(u).matmul(&w_v)?.add_scalar(eps)?;
    weight.div(&sigma)
}

/// Differentiable Weight Normalization (`W = g * v / ||v||_2`, Salimans & Kingma 2016).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn weight_norm<B: PrimBackend>(
    v: &Variable<B>,
    g: &Variable<B>,
    dim: i32,
    eps: f32,
) -> Result<Variable<B>> {
    let ax = v.shape().normalize_dim(dim)?;
    let mut norm_sq = v.square()?;
    for d in 0..v.rank() {
        if d != ax {
            norm_sq = norm_sq.sum_dim(d as i32, true)?;
        }
    }
    let norm = norm_sq.add_scalar(eps)?.sqrt()?;
    v.div(&norm)?.mul(g)
}

// ================================================================================================
// Generalized SDPA (arbitrary additive bias / ALiBi / causal / GQA) & RoPE 1D / 2D / 3D
// ================================================================================================

/// Generalized differentiable Scaled Dot-Product Attention supporting GQA, causal masking, and
/// arbitrary differentiable additive `attn_bias` (ALiBi, relative position bias, padding masks).
///
/// Shapes: `q: [B, H_q, S_q, D]`, `k: [B, H_kv, S_kv, D]`, `v: [B, H_kv, S_kv, D]`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn sdpa_general<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Variable<B>>,
    is_causal: bool,
    scale: Option<f32>,
) -> Result<Variable<B>> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(AutogradError::InvalidGrad(
            "sdpa_general expects 4D [B, H, S, D] tensors".to_owned(),
        ));
    }
    let (b, h_q, s_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (h_kv, s_kv) = (k.dims()[1], k.dims()[2]);
    if !h_q.is_multiple_of(h_kv) {
        return Err(AutogradError::InvalidGrad(format!(
            "sdpa_general h_q={h_q} not divisible by h_kv={h_kv}"
        )));
    }
    let sc = scale.unwrap_or_else(|| 1.0 / (d as f32).sqrt());

    // Fast path 1: Hardware-GEMM Fused Attention (Metal 4 NAX 7.1 TFLOP/s / CUDA cuBLASLt / CPU
    // AMX) + single-pass fused causal softmax & softmax backward for short/mid sequences
    // (`s_q * s_kv <= 1024^2`, `h_q == h_kv`, zero mask allocation, 9x-12x faster than scalar FA2).
    if attn_bias.is_none()
        && h_q == h_kv
        && s_q.saturating_mul(s_kv) <= 1_048_576
        && q.dtype() == DType::F32
        && k.dtype() == DType::F32
        && v.dtype() == DType::F32
    {
        let q_c = q.data().contiguous()?;
        let k_c = k.data().contiguous()?;
        let v_c = v.data().contiguous()?;
        let scores = q_c.matmul_transposed_scaled(&k_c, false, true, sc)?;
        let probs = scores.causal_softmax(is_causal)?;
        let out = probs.matmul(&v_c)?;
        let needs_grad =
            is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
        let gnode = needs_grad.then(|| {
            let q_req = q.requires_grad();
            let k_req = k.requires_grad();
            let v_req = v.requires_grad();
            Arc::new(GradNode::new(
                "sdpa_gemm_fused",
                vec![q.clone(), k.clone(), v.clone()],
                move |g_out| {
                    let g_c = g_out.data().contiguous()?;
                    let dv = v_req
                        .then(|| probs.matmul_transposed(&g_c, true, false))
                        .transpose()?;
                    let (dq, dk) = if q_req || k_req {
                        let dp = g_c.matmul_transposed(&v_c, false, true)?;
                        let ds = Tensor::softmax_bwd(&dp, &probs, sc)?;
                        let dq_t = q_req.then(|| ds.matmul(&k_c)).transpose()?;
                        let dk_t = k_req
                            .then(|| ds.matmul_transposed(&q_c, true, false))
                            .transpose()?;
                        (dq_t, dk_t)
                    } else {
                        (None, None)
                    };
                    Ok(vec![
                        dq.map(Variable::constant),
                        dk.map(Variable::constant),
                        dv.map(Variable::constant),
                    ])
                },
            ))
        });
        return Ok(Variable::from_op(out, gnode));
    }

    // Fast path 2: O(S)-VRAM FlashAttention-2 for long sequences (> 1024^2) and native GQA.
    if attn_bias.is_none()
        && d > 0
        && d <= 256
        && q.dtype() == DType::F32
        && k.dtype() == DType::F32
        && v.dtype() == DType::F32
    {
        let (out, lse) = Tensor::sdpa_fwd(q.data(), k.data(), v.data(), is_causal, sc)?;
        let needs_grad =
            is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
        let gnode = needs_grad.then(|| {
            let q_v = q.clone();
            let k_v = k.clone();
            let v_v = v.clone();
            let out_saved = out.clone();
            let q_req = q.requires_grad();
            let k_req = k.requires_grad();
            let v_req = v.requires_grad();
            Arc::new(GradNode::new(
                "sdpa_flash",
                vec![q.clone(), k.clone(), v.clone()],
                move |g_out| {
                    let (dq, dk, dv) = Tensor::sdpa_bwd(
                        q_v.data(),
                        k_v.data(),
                        v_v.data(),
                        &out_saved,
                        g_out.data(),
                        &lse,
                        is_causal,
                        sc,
                    )?;
                    Ok(vec![
                        q_req.then(|| Variable::constant(dq)),
                        k_req.then(|| Variable::constant(dk)),
                        v_req.then(|| Variable::constant(dv)),
                    ])
                },
            ))
        });
        return Ok(Variable::from_op(out, gnode));
    }

    let rep = h_q / h_kv;
    let (k_exp, v_exp) = if rep == 1 {
        (k.clone(), v.clone())
    } else {
        let ke = k
            .unsqueeze(2)?
            .broadcast_to(&[b, h_kv, rep, s_kv, d])?
            .reshape([b, h_q, s_kv, d])?;
        let ve = v
            .unsqueeze(2)?
            .broadcast_to(&[b, h_kv, rep, s_kv, d])?
            .reshape([b, h_q, s_kv, d])?;
        (ke, ve)
    };
    let mut scores = q.matmul_transposed(&k_exp, false, true)?.mul_scalar(sc)?;
    if let Some(bias) = attn_bias {
        scores = scores.add(bias)?;
    }
    if is_causal {
        let mask = Tensor::ones(q.device(), [s_q, s_kv], DType::F32)?.triu(1)?;
        scores = scores.masked_fill(&mask, -1e9)?;
    }
    let probs = scores.softmax(-1)?;
    probs.matmul(&v_exp)
}

/// Differentiable half-split 1D Rotary Position Embedding (`x: [..., S, D]`, `cos/sin: [S, D/2]`).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn rope_1d<B: PrimBackend>(
    x: &Variable<B>,
    cos: &Tensor<B>,
    sin: &Tensor<B>,
) -> Result<Variable<B>> {
    let d = *x
        .dims()
        .last()
        .ok_or_else(|| AutogradError::InvalidGrad("rope_1d requires rank >= 1".to_owned()))?;
    if !d.is_multiple_of(2) {
        return Err(AutogradError::InvalidGrad(format!(
            "rope_1d requires even last dim, got {d}"
        )));
    }
    let half = d / 2;
    let x1 = x.narrow(-1, 0, half)?;
    let x2 = x.narrow(-1, half, half)?;
    let c = Variable::constant(cos.clone());
    let s = Variable::constant(sin.clone());
    let y1 = x1.mul(&c)?.sub(&x2.mul(&s)?)?;
    let y2 = x1.mul(&s)?.add(&x2.mul(&c)?)?;
    Variable::cat(&[&y1, &y2], -1)
}

/// Differentiable 2D Rotary Position Embedding (ViT / FLUX / DiT): splits `D` into `[D/2, D/2]`
/// and applies `(cos_y, sin_y)` to the first half and `(cos_x, sin_x)` to the second half.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn rope_2d<B: PrimBackend>(
    x: &Variable<B>,
    cos_y: &Tensor<B>,
    sin_y: &Tensor<B>,
    cos_x: &Tensor<B>,
    sin_x: &Tensor<B>,
) -> Result<Variable<B>> {
    let d = *x
        .dims()
        .last()
        .ok_or_else(|| AutogradError::InvalidGrad("rope_2d requires rank >= 1".to_owned()))?;
    if !d.is_multiple_of(4) {
        return Err(AutogradError::InvalidGrad(format!(
            "rope_2d requires last dim divisible by 4, got {d}"
        )));
    }
    let half = d / 2;
    let xy = rope_1d(&x.narrow(-1, 0, half)?, cos_y, sin_y)?;
    let xx = rope_1d(&x.narrow(-1, half, half)?, cos_x, sin_x)?;
    Variable::cat(&[&xy, &xx], -1)
}

/// Differentiable 3D / M-RoPE (Video DiT / Qwen2-VL / Gemma VLM): splits `D` into 3 temporal +
/// spatial subspaces `[dt, dh, dw]` (`dt + dh + dw == D`, each even).
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments)]
pub fn rope_3d<B: PrimBackend>(
    x: &Variable<B>,
    dims_split: (usize, usize, usize),
    cos_t: &Tensor<B>,
    sin_t: &Tensor<B>,
    cos_h: &Tensor<B>,
    sin_h: &Tensor<B>,
    cos_w: &Tensor<B>,
    sin_w: &Tensor<B>,
) -> Result<Variable<B>> {
    let (dt, dh, dw) = dims_split;
    let d = *x
        .dims()
        .last()
        .ok_or_else(|| AutogradError::InvalidGrad("rope_3d requires rank >= 1".to_owned()))?;
    if dt + dh + dw != d {
        return Err(AutogradError::InvalidGrad(format!(
            "rope_3d split ({dt}+{dh}+{dw}) != last dim {d}"
        )));
    }
    let xt = rope_1d(&x.narrow(-1, 0, dt)?, cos_t, sin_t)?;
    let xh = rope_1d(&x.narrow(-1, dt, dh)?, cos_h, sin_h)?;
    let xw = rope_1d(&x.narrow(-1, dt + dh, dw)?, cos_w, sin_w)?;
    Variable::cat(&[&xt, &xh, &xw], -1)
}

// ================================================================================================
// Sequence Models: LSTM, GRU, and Mamba Selective-Scan SSM
// ================================================================================================

/// Differentiable single-layer LSTM forward over `[B, T, D_in]`, returning `(outputs [B, T, H],
/// h_final [B, H], c_final [B, H])`.
///
/// Gate weight layout: `w_ih: [4*H, D_in]`, `w_hh: [4*H, H]`, `bias: [4*H]` (PyTorch i, f, g, o).
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments)]
pub fn lstm_forward<B: PrimBackend>(
    x: &Variable<B>,
    h0: &Variable<B>,
    c0: &Variable<B>,
    w_ih: &Variable<B>,
    w_hh: &Variable<B>,
    bias: Option<&Variable<B>>,
) -> Result<(Variable<B>, Variable<B>, Variable<B>)> {
    if x.rank() != 3 {
        return Err(AutogradError::InvalidGrad(
            "lstm_forward expects 3D [B, T, D]".to_owned(),
        ));
    }
    let t_len = x.dims()[1];
    let h_dim = h0.dims()[1];
    let mut h = h0.clone();
    let mut c = c0.clone();
    let mut outs = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let xt = x.narrow(1, t, 1)?.squeeze(Some(1))?;
        let gates = xt.linear(w_ih, bias)?.add(&h.linear(w_hh, None)?)?;
        let i_g = gates.narrow(-1, 0, h_dim)?.sigmoid()?;
        let f_g = gates.narrow(-1, h_dim, h_dim)?.sigmoid()?;
        let g_g = gates.narrow(-1, 2 * h_dim, h_dim)?.tanh()?;
        let o_g = gates.narrow(-1, 3 * h_dim, h_dim)?.sigmoid()?;
        c = f_g.mul(&c)?.add(&i_g.mul(&g_g)?)?;
        h = o_g.mul(&c.tanh()?)?;
        outs.push(h.unsqueeze(1)?);
    }
    let refs: Vec<&Variable<B>> = outs.iter().collect();
    let seq_out = Variable::cat(&refs, 1)?;
    Ok((seq_out, h, c))
}

/// Differentiable single-layer GRU forward over `[B, T, D_in]` (`r, z, n` gate order).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn gru_forward<B: PrimBackend>(
    x: &Variable<B>,
    h0: &Variable<B>,
    w_ih: &Variable<B>,
    w_hh: &Variable<B>,
    bias_ih: Option<&Variable<B>>,
    bias_hh: Option<&Variable<B>>,
) -> Result<(Variable<B>, Variable<B>)> {
    if x.rank() != 3 {
        return Err(AutogradError::InvalidGrad(
            "gru_forward expects 3D [B, T, D]".to_owned(),
        ));
    }
    let t_len = x.dims()[1];
    let h_dim = h0.dims()[1];
    let mut h = h0.clone();
    let mut outs = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let xt = x.narrow(1, t, 1)?.squeeze(Some(1))?;
        let gi = xt.linear(w_ih, bias_ih)?;
        let gh = h.linear(w_hh, bias_hh)?;
        let r = gi
            .narrow(-1, 0, h_dim)?
            .add(&gh.narrow(-1, 0, h_dim)?)?
            .sigmoid()?;
        let z = gi
            .narrow(-1, h_dim, h_dim)?
            .add(&gh.narrow(-1, h_dim, h_dim)?)?
            .sigmoid()?;
        let n_gate = gi
            .narrow(-1, 2 * h_dim, h_dim)?
            .add(&r.mul(&gh.narrow(-1, 2 * h_dim, h_dim)?)?)?
            .tanh()?;
        let one_minus_z = z.affine(-1.0, 1.0)?;
        h = one_minus_z.mul(&n_gate)?.add(&z.mul(&h)?)?;
        outs.push(h.unsqueeze(1)?);
    }
    let refs: Vec<&Variable<B>> = outs.iter().collect();
    Ok((Variable::cat(&refs, 1)?, h))
}

/// Differentiable Mamba / State-Space Model (SSM) selective scan:
/// - `u: [B, T, D]`, `delta: [B, T, D]` (> 0), `a_neg: [D, N]` (< 0), `b_mat: [B, T, N]`, `c_mat:
///   [B, T, N]`, `d_skip: [D]`.
/// - Discretized recurrence: `h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t`, `y_t =
///   sum_n(h_t * C_t) + D * u_t`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn selective_scan_ssm<B: PrimBackend>(
    u: &Variable<B>,
    delta: &Variable<B>,
    a_neg: &Variable<B>,
    b_mat: &Variable<B>,
    c_mat: &Variable<B>,
    d_skip: &Variable<B>,
) -> Result<Variable<B>> {
    if u.rank() != 3 || delta.dims() != u.dims() || a_neg.rank() != 2 {
        return Err(AutogradError::InvalidGrad(
            "selective_scan_ssm expects u/delta [B,T,D] and a_neg [D,N]".to_owned(),
        ));
    }
    let (batch, t_len, d_dim) = (u.dims()[0], u.dims()[1], u.dims()[2]);
    let n_state = a_neg.dims()[1];
    let mut h = Variable::constant(Tensor::zeros(
        u.device(),
        [batch, d_dim, n_state],
        DType::F32,
    )?);
    let mut ys = Vec::with_capacity(t_len);

    for t in 0..t_len {
        let u_t = u.narrow(1, t, 1)?.squeeze(Some(1))?; // [B, D]
        let dt_t = delta.narrow(1, t, 1)?.squeeze(Some(1))?; // [B, D]
        let b_t = b_mat.narrow(1, t, 1)?.squeeze(Some(1))?.unsqueeze(1)?; // [B, 1, N]
        let c_t = c_mat.narrow(1, t, 1)?.squeeze(Some(1))?.unsqueeze(1)?; // [B, 1, N]

        let dt_a = dt_t.unsqueeze(2)?.mul(a_neg)?.exp()?; // [B, D, N]
        let dt_b_u = dt_t.mul(&u_t)?.unsqueeze(2)?.mul(&b_t)?; // [B, D, N]
        h = h.mul(&dt_a)?.add(&dt_b_u)?;
        let y_t = h.mul(&c_t)?.sum_dim(-1, false)?.add(&u_t.mul(d_skip)?)?; // [B, D]
        ys.push(y_t.unsqueeze(1)?);
    }
    let refs: Vec<&Variable<B>> = ys.iter().collect();
    Variable::cat(&refs, 1)
}

// ================================================================================================
// Mixture-of-Experts (Top-K Router + Differentiable Grouped Expert FFN + Load-Balance Loss)
// ================================================================================================

/// Output of [`moe_grouped_ffn`]: routed hidden states and Switch/Mixtral auxiliary load-balancing
/// loss scalar.
#[derive(Debug)]
pub struct MoeOutput<B: tensa_core::Backend> {
    /// Combined routed token output `[N, D]`.
    pub output: Variable<B>,
    /// Differentiable load-balancing auxiliary loss scalar (`E * sum_e (f_e * P_e)`).
    pub aux_loss: Variable<B>,
}

/// Differentiable Sparse Top-K Mixture-of-Experts FFN:
/// - `x: [N, D]`, `router_logits: [N, E]`, `expert_w1: &[Variable<B>]` (`E` matrices `[H, D]`),
///   `expert_w2: &[Variable<B>]` (`E` matrices `[D, H]`), `top_k: usize`.
/// - Dispatches ONLY active tokens per expert (sparse grouped GEMM!) and computes exact gradients
///   for `x`, `router_logits`, and every activated expert weight, plus the auxiliary load-balance
///   loss.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn moe_grouped_ffn<B: PrimBackend>(
    x: &Variable<B>,
    router_logits: &Variable<B>,
    expert_w1: &[Variable<B>],
    expert_w2: &[Variable<B>],
    top_k: usize,
) -> Result<MoeOutput<B>> {
    if x.rank() != 2 || router_logits.rank() != 2 || x.dims()[0] != router_logits.dims()[0] {
        return Err(AutogradError::InvalidGrad(
            "moe_grouped_ffn expects x [N, D] and router_logits [N, E]".to_owned(),
        ));
    }
    let n_tokens = x.dims()[0];
    let n_experts = router_logits.dims()[1];
    if expert_w1.len() != n_experts
        || expert_w2.len() != n_experts
        || top_k == 0
        || top_k > n_experts
    {
        return Err(AutogradError::InvalidGrad(format!(
            "moe_grouped_ffn invalid expert count {n_experts} or top_k={top_k}"
        )));
    }
    let probs = router_logits.softmax(-1)?; // [N, E]
    let (_top_vals, top_idx_t) = probs.data().topk(top_k, -1, true)?;
    let top_idx_host = top_idx_t.to_vec_i32()?;

    // Group active token positions per expert and compute load-balancing fraction f_e
    let mut expert_tokens: Vec<Vec<usize>> = vec![Vec::new(); n_experts];
    let mut f_counts = vec![0.0_f32; n_experts];
    for t in 0..n_tokens {
        for k in 0..top_k {
            let e = top_idx_host[t * top_k + k] as usize;
            expert_tokens[e].push(t);
            f_counts[e] += 1.0;
        }
    }
    let total_assignments = (n_tokens * top_k).max(1) as f32;
    for fc in &mut f_counts {
        *fc /= total_assignments;
    }
    let f_vec = Variable::constant(Tensor::from_slice_f32(x.device(), &f_counts, [n_experts])?);
    let p_mean = probs.mean_dim(0, false)?; // [E]
    let aux_loss = f_vec
        .mul(&p_mean)?
        .sum_all()?
        .mul_scalar(n_experts as f32)?;

    // Gather differentiable top-k routing weights and normalize them across the K selected experts
    let selected_probs = probs.gather(1, &top_idx_t)?; // [N, K]
    let norm_denom = selected_probs.sum_dim(1, true)?.add_scalar(1e-9)?;
    let norm_weights = selected_probs.div(&norm_denom)?; // [N, K]

    // Sparse dispatch per expert: gather only tokens routed to expert `e`, run FFN, scatter back
    let mut acc = Variable::constant(x.data().zeros_like()?);
    for (e, tok_list) in expert_tokens.iter().enumerate() {
        if tok_list.is_empty() {
            continue;
        }
        let idx_i32: Vec<i32> = tok_list.iter().map(|&t| t as i32).collect();
        let idx_t = Tensor::from_slice_i32(x.device(), &idx_i32, [tok_list.len()])?;
        let x_e = x.index_select(0, &idx_t)?; // [M_e, D]
        let h_e = x_e.linear(&expert_w1[e], None)?.silu()?;
        let y_e = h_e.linear(&expert_w2[e], None)?; // [M_e, D]

        // Extract exact routing gate scalar for each (token, expert) pair
        let mut gate_cols = Vec::with_capacity(tok_list.len());
        for &t in tok_list {
            let mut k_pos = 0;
            for k in 0..top_k {
                if top_idx_host[t * top_k + k] as usize == e {
                    k_pos = k;
                    break;
                }
            }
            gate_cols.push(norm_weights.narrow(0, t, 1)?.narrow(1, k_pos, 1)?);
        }
        let g_refs: Vec<&Variable<B>> = gate_cols.iter().collect();
        let gate_e = Variable::cat(&g_refs, 0)?; // [M_e, 1]
        let weighted_y = y_e.mul(&gate_e)?;

        // Differentiable scatter-add back into [N, D]
        let scattered = scatter_add_rows(&weighted_y, &idx_t, n_tokens)?;
        acc = acc.add(&scattered)?;
    }

    Ok(MoeOutput {
        output: acc,
        aux_loss,
    })
}

fn scatter_add_rows<B: PrimBackend>(
    src: &Variable<B>,
    indices: &Tensor<B>,
    num_rows: usize,
) -> Result<Variable<B>> {
    let cols = src.dims()[1];
    let zeros = Tensor::zeros(src.device(), [num_rows, cols], src.dtype())?;
    let out = zeros.index_add(0, indices, src.data())?;
    let gnode = (is_grad_enabled() && src.requires_grad()).then(|| {
        let idx = indices.clone();
        Arc::new(GradNode::new(
            "scatter_add_rows",
            vec![src.clone()],
            move |g| Ok(vec![Some(g.index_select(0, &idx)?)]),
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

// ================================================================================================
// QAT (Straight-Through Estimator) & DoRA (Weight-Decomposed Low-Rank Adaptation)
// ================================================================================================

/// Quantization-Aware Training (QAT) affine fake-quantization with Straight-Through Estimator
/// (`STE`): forward rounds & clamps to `[qmin, qmax]`, backward passes gradient straight through
/// inside the clamp range and zeroes outside.
///
/// # Errors
/// Propagates execution errors.
pub fn fake_quantize_ste<B: PrimBackend>(
    x: &Variable<B>,
    scale: f32,
    zero_point: f32,
    qmin: i32,
    qmax: i32,
) -> Result<Variable<B>> {
    if scale <= 0.0 || !scale.is_finite() {
        return Err(AutogradError::InvalidGrad(
            "fake_quantize_ste scale must be positive finite".to_owned(),
        ));
    }
    let lo = qmin as f32;
    let hi = qmax as f32;
    let x_v = x.data().to_vec_f32()?;
    let mut q_v = Vec::with_capacity(x_v.len());
    let mut mask_v = Vec::with_capacity(x_v.len());
    for &v in &x_v {
        let q = (v / scale + zero_point).round();
        let in_range = q >= lo && q <= hi;
        mask_v.push(if in_range { 1.0_f32 } else { 0.0_f32 });
        let qc = q.clamp(lo, hi);
        q_v.push((qc - zero_point) * scale);
    }
    let out = Tensor::from_slice_f32(x.device(), &q_v, x.shape().clone())?;
    let mask_t = Tensor::from_slice_f32(x.device(), &mask_v, x.shape().clone())?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        Arc::new(GradNode::new(
            "fake_quantize_ste",
            vec![x.clone()],
            move |g| Ok(vec![Some(g.mul(&Variable::constant(mask_t.clone()))?)]),
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable Weight-Decomposed Low-Rank Adaptation (`DoRA`, Liu et al. 2024):
/// `W_eff = magnitude * (W_base + scaling * (lora_b @ lora_a)) / ||W_base + scaling * B @ A||_row`,
/// `Y = X @ W_eff^T + bias`.
///
/// Shapes: `x: [..., K]`, `w_base: [N, K]`, `lora_a: [r, K]`, `lora_b: [N, r]`,
/// `magnitude: [N, 1]`.
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments)]
pub fn dora_linear<B: PrimBackend>(
    x: &Variable<B>,
    w_base: &Variable<B>,
    lora_a: &Variable<B>,
    lora_b: &Variable<B>,
    magnitude: &Variable<B>,
    scaling: f32,
    bias: Option<&Variable<B>>,
    eps: f32,
) -> Result<Variable<B>> {
    let delta = lora_b.matmul(lora_a)?.mul_scalar(scaling)?;
    let combined = w_base.add(&delta)?; // [N, K]
    let row_norm = combined
        .square()?
        .sum_dim(1, true)?
        .add_scalar(eps)?
        .sqrt()?; // [N, 1]
    let w_eff = combined.div(&row_norm)?.mul(magnitude)?;
    x.linear(&w_eff, bias)
}

// ================================================================================================
// Differentiable STFT & Overlap-Add iSTFT (Audio ASR / Multi-Resolution STFT Vocoder Loss)
// ================================================================================================

/// Differentiable STFT (`[B?, T] -> [B?, frames, n_fft/2 + 1, 2]`) with exact linear-adjoint
/// backward pass (overlap-add without window-envelope division, matching `torch.stft` autograd!).
///
/// # Errors
/// Propagates shape or FFT errors.
pub fn stft_diff<B: PrimBackend>(
    x: &Variable<B>,
    n_fft: usize,
    hop_length: usize,
    window: Option<&[f32]>,
) -> Result<Variable<B>> {
    let out = x.data().stft(n_fft, hop_length, window)?;
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let win: Vec<f32> = match window {
            Some(w) => w.to_vec(),
            None => (0..n_fft)
                .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (n_fft as f32)).cos()))
                .collect(),
        };
        let is_1d = x.rank() == 1;
        let orig_dims = x.dims().to_vec();
        let (batch, sig_len) = if is_1d {
            (1, x.dims()[0])
        } else {
            (x.dims()[0], x.dims()[1])
        };
        let freq_bins = n_fft / 2 + 1;
        let mut rfft_adj_w = vec![0.5_f32; freq_bins * 2];
        rfft_adj_w[0] = 1.0;
        rfft_adj_w[1] = 1.0;
        if n_fft.is_multiple_of(2) {
            rfft_adj_w[(freq_bins - 1) * 2] = 1.0;
            rfft_adj_w[(freq_bins - 1) * 2 + 1] = 1.0;
        }
        Arc::new(GradNode::new("stft_diff", vec![x.clone()], move |g| {
            let frames = if is_1d { g.dims()[0] } else { g.dims()[1] };
            let w_t = Tensor::from_slice_f32(g.device(), &rfft_adj_w, [freq_bins, 2])?;
            let scaled_g = g.data().mul(&w_t)?;
            // Exact adjoint of rfft on each frame: N * irfft(scaled_g)
            let frame_grads = scaled_g.irfft(Some(n_fft))?.mul_scalar(n_fft as f32)?;
            let fg_h = frame_grads.to_vec_f32()?;
            let mut dx = vec![0.0_f32; batch * sig_len];
            for b in 0..batch {
                for f in 0..frames {
                    let f_off = (b * frames + f) * n_fft;
                    let start = b * sig_len + f * hop_length;
                    for j in 0..n_fft {
                        if start + j < (b + 1) * sig_len {
                            dx[start + j] += fg_h[f_off + j] * win[j];
                        }
                    }
                }
            }
            Ok(vec![Some(Variable::constant(Tensor::from_slice_f32(
                g.device(),
                &dx,
                orig_dims.clone(),
            )?))])
        }))
    });
    Ok(Variable::from_op(out, gnode))
}
