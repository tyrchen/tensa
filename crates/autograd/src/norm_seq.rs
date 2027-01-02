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

fn ensure_f32_var<B: PrimBackend>(v: &Variable<B>) -> Result<Variable<B>> {
    if v.dtype() == DType::F32 {
        Ok(v.clone())
    } else {
        v.to_dtype(DType::F32)
    }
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
    if x.dtype() != DType::F32
        || weight.is_some_and(|w| w.dtype() != DType::F32)
        || bias.is_some_and(|b| b.dtype() != DType::F32)
    {
        let orig_dtype = x.dtype();
        let x32 = ensure_f32_var(x)?;
        let w32 = weight.map(ensure_f32_var).transpose()?;
        let b32 = bias.map(ensure_f32_var).transpose()?;
        let y32 = layer_norm(&x32, w32.as_ref(), b32.as_ref(), eps)?;
        return if orig_dtype == DType::F32 {
            Ok(y32)
        } else {
            y32.to_dtype(orig_dtype)
        };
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
            if is_grad_enabled() {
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
    if x.dtype() != DType::F32 || weight.is_some_and(|w| w.dtype() != DType::F32) {
        let orig_dtype = x.dtype();
        let x32 = ensure_f32_var(x)?;
        let w32 = weight.map(ensure_f32_var).transpose()?;
        let y32 = rms_norm(&x32, w32.as_ref(), eps)?;
        return if orig_dtype == DType::F32 {
            Ok(y32)
        } else {
            y32.to_dtype(orig_dtype)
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
            if is_grad_enabled() {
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
                if is_grad_enabled() {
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

/// Ergonomic alias for [`sdpa_general`] (`[B, H_q, Q, D] x [B, H_kv, K, D]`) supporting
/// native BF16 Tensor Core / FlashAttention-2 dispatch, causal/non-causal masking, GQA, and
/// arbitrary additive `attn_bias` (padding masks / ALiBi / cross-attention).
///
/// # Errors
/// Propagates shape or execution errors.
pub fn scaled_dot_product_attention<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Variable<B>>,
    is_causal: bool,
    scale: Option<f32>,
) -> Result<Variable<B>> {
    sdpa_general(q, k, v, attn_bias, is_causal, scale)
}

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
    let (h_q, d) = (q.dims()[1], q.dims()[3]);
    let h_kv = k.dims()[1];
    if !h_q.is_multiple_of(h_kv) {
        return Err(AutogradError::InvalidGrad(format!(
            "sdpa_general h_q={h_q} not divisible by h_kv={h_kv}"
        )));
    }
    let sc = scale.unwrap_or_else(|| 1.0 / (d as f32).sqrt());

    let orig_dtype = q.dtype();
    if let Some(target) = crate::amp::autocast_compute_dtype()
        && orig_dtype == DType::F32
    {
        let qc = crate::amp::autocast_var(q, target)?;
        let kc = crate::amp::autocast_var(k, target)?;
        let vc = crate::amp::autocast_var(v, target)?;
        if target == DType::BF16 {
            return crate::sdpa_bf16::sdpa_general_bf16(&qc, &kc, &vc, attn_bias, is_causal, sc);
        }
        let q32 = qc.to_dtype(DType::F32)?;
        let k32 = kc.to_dtype(DType::F32)?;
        let v32 = vc.to_dtype(DType::F32)?;
        let b32 = attn_bias.map(|ab| ab.to_dtype(DType::F32)).transpose()?;
        let out32 = sdpa_general_f32(&q32, &k32, &v32, b32.as_ref(), is_causal, sc)?;
        return out32.to_dtype(target);
    }
    if orig_dtype == DType::BF16 && k.dtype() == DType::BF16 && v.dtype() == DType::BF16 {
        return crate::sdpa_bf16::sdpa_general_bf16(q, k, v, attn_bias, is_causal, sc);
    }
    if orig_dtype != DType::F32 {
        let q32 = q.to_dtype(DType::F32)?;
        let k32 = k.to_dtype(DType::F32)?;
        let v32 = v.to_dtype(DType::F32)?;
        let b32 = attn_bias.map(|ab| ab.to_dtype(DType::F32)).transpose()?;
        let out32 = sdpa_general_f32(&q32, &k32, &v32, b32.as_ref(), is_causal, sc)?;
        return out32.to_dtype(orig_dtype);
    }
    sdpa_general_f32(q, k, v, attn_bias, is_causal, sc)
}

fn sdpa_general_f32<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Variable<B>>,
    is_causal: bool,
    sc: f32,
) -> Result<Variable<B>> {
    let (b, h_q, s_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (h_kv, s_kv) = (k.dims()[1], k.dims()[2]);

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

fn rope_1d_fused_dir<B: PrimBackend>(
    x: &Variable<B>,
    cos_2d: &Tensor<B>,
    sin_2d: &Tensor<B>,
    bshd_shape: [usize; 4],
    orig_dims: Vec<usize>,
    backward: bool,
) -> Result<Variable<B>> {
    let orig_dtype = x.dtype();
    let x4 = x.data().contiguous()?.reshape(bshd_shape)?;
    let y4 = x4.rope_half_split_bshd(cos_2d, sin_2d, backward)?;
    let y_cast = if orig_dtype == DType::F32 {
        y4
    } else {
        y4.to_dtype(orig_dtype)?
    };
    let y = y_cast.reshape(orig_dims.clone())?;
    let needs_grad = is_grad_enabled() && x.requires_grad();
    let gnode = needs_grad.then(|| {
        let cos_s = cos_2d.clone();
        let sin_s = sin_2d.clone();
        Arc::new(GradNode::new("rope_1d", vec![x.clone()], move |dy| {
            let dx =
                rope_1d_fused_dir(dy, &cos_s, &sin_s, bshd_shape, orig_dims.clone(), !backward)?;
            Ok(vec![Some(dx)])
        }))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable half-split 1D Rotary Position Embedding (`x: [..., S, D]`, `cos/sin: [S, D/2]`).
///
/// Automatically dispatches the single-kernel, single-node fused `rope_half_split_bshd` fast path
/// for `[..., S, D]` with `[S, D/2]` tables and `[B, S, H, D]` with `[S, 1, D/2]` /
/// `[1, S, 1, D/2]` tables, falling back to broadcasted elementwise ops for arbitrary shapes.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn rope_1d<B: PrimBackend>(
    x: &Variable<B>,
    cos: &Tensor<B>,
    sin: &Tensor<B>,
) -> Result<Variable<B>> {
    let dims = x.dims();
    let d = *dims
        .last()
        .ok_or_else(|| AutogradError::InvalidGrad("rope_1d requires rank >= 1".to_owned()))?;
    if !d.is_multiple_of(2) {
        return Err(AutogradError::InvalidGrad(format!(
            "rope_1d requires even last dim, got {d}"
        )));
    }
    let half = d / 2;
    let rank = dims.len();
    if rank >= 2 && cos.dims() == sin.dims() {
        let seq_last = dims[rank - 2];
        if cos.dims() == [seq_last, half] {
            let outer: usize = dims[..rank - 2].iter().product();
            return rope_1d_fused_dir(x, cos, sin, [outer, seq_last, 1, d], dims.to_vec(), false);
        }
        if rank == 4 && (cos.dims() == [dims[1], 1, half] || cos.dims() == [1, dims[1], 1, half]) {
            let s = dims[1];
            let cos_2d = cos.contiguous()?.reshape([s, half])?;
            let sin_2d = sin.contiguous()?.reshape([s, half])?;
            return rope_1d_fused_dir(
                x,
                &cos_2d,
                &sin_2d,
                [dims[0], s, dims[2], d],
                dims.to_vec(),
                false,
            );
        }
    }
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

/// Differentiable Mamba / State-Space Model (SSM) selective scan backed by the fused zero-sync
/// chunked SSD GPU/CPU kernel ([`tensa_ops::SharedMamba2BwdOps::chunked_ssd_fwd`] / `bwd`):
/// - `u: [B, T, D]`, `delta: [B, T, D]` (> 0), `a_neg: [D, N]` (< 0), `b_mat: [B, T, N]`, `c_mat:
///   [B, T, N]`, `d_skip: [D]`.
/// - Discretized recurrence: `h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t`, `y_t =
///   sum_n(h_t * C_t) + D * u_t`.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn selective_scan_ssm<B: PrimBackend + tensa_ops::TrainBackend>(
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
    let ops = Arc::new(u.device().backend().load_mamba2_bwd_ops()?);
    let u_4d = u.unsqueeze(3)?; // [B, T, D, 1]
    let b_4d = b_mat.unsqueeze(2)?; // [B, T, 1, N]
    let c_4d = c_mat.unsqueeze(2)?; // [B, T, 1, N]
    let y_4d =
        crate::families::mamba2_chunked_ssd(ops, &u_4d, delta, a_neg, &b_4d, &c_4d, d_skip, 16)?;
    y_4d.squeeze(Some(3))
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

/// Differentiable Sparse Top-K Mixture-of-Experts FFN backed by zero-sync GPU Grouped-MoE kernels
/// ([`tensa_ops::SharedMoeTrainOps`]):
/// - `x: [N, D]`, `router_logits: [N, E]`, `expert_w1: &[Variable<B>]` (`E` matrices `[H, D]`),
///   `expert_w2: &[Variable<B>]` (`E` matrices `[D, H]`), `top_k: usize`.
/// - Dispatches ONLY active tokens per expert via GPU-constructed homogeneous expert tiles (zero
///   D2H host synchronization, zero dense `E*N` expert work) and computes exact gradients for `x`,
///   `router_logits`, every activated expert weight, and Switch auxiliary load-balance loss.
///
/// # Errors
/// Propagates shape or execution errors.
pub fn moe_grouped_ffn<B: PrimBackend + tensa_ops::TrainBackend>(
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
    let ops = Arc::new(x.device().backend().load_moe_train_ops()?);
    let w1_refs: Vec<&Variable<B>> = expert_w1.iter().collect();
    let w2_refs: Vec<&Variable<B>> = expert_w2.iter().collect();
    let w1_stacked = Variable::stack(&w1_refs, 0)?;
    let w2_stacked = Variable::stack(&w2_refs, 0)?;
    let out = crate::moe::grouped_moe_ffn(
        ops,
        x,
        router_logits,
        None,
        &w1_stacked,
        &w2_stacked,
        top_k,
        true,
        crate::moe::MoeActivation::Silu,
    )?;
    Ok(MoeOutput {
        output: out.output,
        aux_loss: out.aux_loss,
    })
}

// ================================================================================================
// QAT (re-exported from `crate::qat`) & DoRA (Weight-Decomposed Low-Rank Adaptation)
// ================================================================================================

pub use crate::qat::fake_quantize_ste;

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
            let win_t = Tensor::from_slice_f32(g.device(), &win, [n_fft])?;
            let dx = frame_grads
                .overlap_add_1d(&win_t, batch, frames, n_fft, hop_length, sig_len)?
                .reshape(orig_dims.clone())?;
            Ok(vec![Some(Variable::constant(dx))])
        }))
    });
    Ok(Variable::from_op(out, gnode))
}
