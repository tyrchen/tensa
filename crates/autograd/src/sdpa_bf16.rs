//! Native BF16 Scaled Dot-Product Attention (`[B, H, Q, D] x [B, H, K, D]` and `[B, S, H, D]`)
//! running Q@K^T and P@V on hardware BF16 Tensor Cores (CUDA `cuBLASLt` / SM80+ TC FlashAttention-2
//! / Metal 4 NAX) while keeping softmax and accumulation in FP32 for numerical stability.
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::Result,
    variable::{GradNode, Variable, unbroadcast_var},
};

fn expand_kv_bf16<B: PrimBackend>(
    t: &Tensor<B>,
    b: usize,
    h_q: usize,
    h_kv: usize,
    s_kv: usize,
    d: usize,
) -> Result<Tensor<B>> {
    let rep = h_q / h_kv;
    if rep == 1 {
        Ok(t.contiguous()?)
    } else {
        Ok(t.unsqueeze(2)?
            .broadcast_to(&[b, h_kv, rep, s_kv, d])?
            .contiguous()?
            .reshape([b, h_q, s_kv, d])?)
    }
}

fn collapse_kv_grad<B: PrimBackend>(
    g: Tensor<B>,
    b: usize,
    h_kv: usize,
    rep: usize,
    s_kv: usize,
    d: usize,
) -> Result<Tensor<B>> {
    if rep == 1 {
        Ok(g)
    } else {
        Ok(g.reshape([b, h_kv, rep, s_kv, d])?
            .to_dtype(DType::F32)?
            .sum_dim(2, false)?
            .to_dtype(DType::BF16)?)
    }
}

/// Native BF16 `[B, H, S, D]` SDPA (supports causal/non-causal, cross-attention `S_q != S_kv`,
/// GQA, and arbitrary broadcastable additive `attn_bias` / padding masks).
pub(crate) fn sdpa_general_bf16<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Variable<B>>,
    is_causal: bool,
    sc: f32,
) -> Result<Variable<B>> {
    let (b, h_q, s_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (h_kv, s_kv) = (k.dims()[1], k.dims()[2]);
    let ops = q.device().prim_ops();

    // Long-sequence / GQA FlashAttention-2 fast path when `attn_bias` is absent and hardware
    // BF16 FlashAttention-2 (CUDA SM80+ TC / Metal 4 NAX) is available.
    if attn_bias.is_none()
        && s_q.saturating_mul(s_kv) > 1_048_576
        && ops.has_sdpa_bshd_nax_bf16(d)
        && (h_q == h_kv || ops.has_sdpa_bshd_tc(d))
    {
        let qt = q.transpose(1, 2)?;
        let kt = k.transpose(1, 2)?;
        let vt = v.transpose(1, 2)?;
        return sdpa_bshd_bf16_flash(&qt, &kt, &vt, is_causal, sc)?.transpose(1, 2);
    }

    // Standard hardware BF16 Tensor Core GEMM + FP32 softmax path (handles MHA, GQA, causal,
    // non-causal, cross-attention `S_q != S_kv`, and arbitrary additive `attn_bias` / masks).
    let q_c = q.data().contiguous()?;
    let k_exp = expand_kv_bf16(k.data(), b, h_q, h_kv, s_kv, d)?;
    let v_exp = expand_kv_bf16(v.data(), b, h_q, h_kv, s_kv, d)?;

    let mut scores_f32 = q_c.matmul_transposed_scaled_f32_out(&k_exp, false, true, sc)?;
    if let Some(bias) = attn_bias {
        let b_f32 = if bias.dtype() == DType::F32 {
            bias.data().clone()
        } else {
            bias.data().to_dtype(DType::F32)?
        };
        scores_f32 = scores_f32.add(&b_f32)?;
    }
    let probs_f32 = if attn_bias.is_none() {
        scores_f32.causal_softmax(is_causal)?
    } else if is_causal {
        let mask = Tensor::ones(q.device(), [s_q, s_kv], DType::F32)?.triu(1)?;
        scores_f32.masked_fill(&mask, -1e9)?.softmax(-1)?
    } else {
        scores_f32.softmax(-1)?
    };
    let probs_bf16 = probs_f32.to_dtype(DType::BF16)?;
    let out_bf16 = probs_bf16.matmul(&v_exp)?;

    let bias_req = attn_bias.is_some_and(Variable::requires_grad);
    let needs_grad = is_grad_enabled()
        && (q.requires_grad() || k.requires_grad() || v.requires_grad() || bias_req);

    let gnode = needs_grad.then(|| {
        let rep = h_q / h_kv;
        let q_req = q.requires_grad();
        let k_req = k.requires_grad();
        let v_req = v.requires_grad();
        let bias_meta = attn_bias.map(|ab| (ab.dims().to_vec(), ab.dtype()));
        let mut parents = vec![q.clone(), k.clone(), v.clone()];
        if let Some(ab) = attn_bias {
            parents.push(ab.clone());
        }
        Arc::new(GradNode::new("sdpa_bf16", parents, move |g_out| {
            let g_bf16 = if g_out.dtype() == DType::BF16 {
                g_out.data().contiguous()?
            } else {
                g_out.data().to_dtype(DType::BF16)?.contiguous()?
            };
            let dv = if v_req {
                let dv_exp = probs_bf16.matmul_transposed(&g_bf16, true, false)?;
                Some(Variable::constant(collapse_kv_grad(
                    dv_exp, b, h_kv, rep, s_kv, d,
                )?))
            } else {
                None
            };
            let (dq, dk, dbias) = if q_req || k_req || bias_req {
                let dp_f32 = g_bf16.matmul_transposed_scaled_f32_out(&v_exp, false, true, 1.0)?;
                let ds_unscaled_f32 = Tensor::softmax_bwd(&dp_f32, &probs_f32, 1.0)?;
                let db = if bias_req && let Some((ref b_dims, b_dt)) = bias_meta {
                    let unb =
                        unbroadcast_var(&Variable::constant(ds_unscaled_f32.clone()), b_dims)?;
                    let casted = if b_dt == DType::F32 {
                        unb
                    } else {
                        Variable::constant(unb.data().to_dtype(b_dt)?)
                    };
                    Some(casted)
                } else {
                    None
                };
                let (dq_v, dk_v) = if q_req || k_req {
                    let ds_bf16 = ds_unscaled_f32.mul_scalar(sc)?.to_dtype(DType::BF16)?;
                    let dq_t = q_req
                        .then(|| ds_bf16.matmul(&k_exp))
                        .transpose()?
                        .map(Variable::constant);
                    let dk_t = if k_req {
                        let dk_exp = ds_bf16.matmul_transposed(&q_c, true, false)?;
                        Some(Variable::constant(collapse_kv_grad(
                            dk_exp, b, h_kv, rep, s_kv, d,
                        )?))
                    } else {
                        None
                    };
                    (dq_t, dk_t)
                } else {
                    (None, None)
                };
                (dq_v, dk_v, db)
            } else {
                (None, None, None)
            };
            let mut grads = vec![dq, dk, dv];
            if bias_meta.is_some() {
                grads.push(dbias);
            }
            Ok(grads)
        }))
    });
    Ok(Variable::from_op(out_bf16, gnode))
}

/// Native BF16 `[B, S, H, D]` FlashAttention-2 forward (`prim_sdpa_bshd_{tc,nax}_fwd*_bf16`) +
/// hardware Tensor Core backward.
pub(crate) fn sdpa_bshd_bf16_flash<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    is_causal: bool,
    sc: f32,
) -> Result<Variable<B>> {
    let q_c = q.data().contiguous()?;
    let k_c = k.data().contiguous()?;
    let v_c = v.data().contiguous()?;
    let (out_f32, lse) = Tensor::sdpa_bshd_nax_fwd(&q_c, &k_c, &v_c, is_causal, sc)?;
    let out_bf16 = out_f32.to_dtype(DType::BF16)?;

    let needs_grad =
        is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
    let gnode = needs_grad.then(|| {
        let q_req = q.requires_grad();
        let k_req = k.requires_grad();
        let v_req = v.requires_grad();
        Arc::new(GradNode::new(
            "sdpa_bshd_bf16_flash",
            vec![q.clone(), k.clone(), v.clone()],
            move |g_out| {
                let q32 = q_c.to_dtype(DType::F32)?;
                let k32 = k_c.to_dtype(DType::F32)?;
                let v32 = v_c.to_dtype(DType::F32)?;
                let g32 = if g_out.dtype() == DType::F32 {
                    g_out.data().contiguous()?
                } else {
                    g_out.data().to_dtype(DType::F32)?.contiguous()?
                };
                let (dq, dk, dv) = Tensor::sdpa_bshd_nax_bwd(
                    &q32, &k32, &v32, &out_f32, &g32, &lse, is_causal, sc,
                )?;
                Ok(vec![
                    q_req
                        .then(|| dq.to_dtype(DType::BF16))
                        .transpose()?
                        .map(Variable::constant),
                    k_req
                        .then(|| dk.to_dtype(DType::BF16))
                        .transpose()?
                        .map(Variable::constant),
                    v_req
                        .then(|| dv.to_dtype(DType::BF16))
                        .transpose()?
                        .map(Variable::constant),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out_bf16, gnode))
}

/// Native BF16 `[B, S, H, D]` zero-transpose strided-BMM attention (for short/mid sequences where
/// strided BF16 Tensor Core GEMMs beat FlashAttention-2).
pub(crate) fn sdpa_bshd_bf16_strided<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    is_causal: bool,
    sc: f32,
) -> Result<Variable<B>> {
    let (b, s_q, h_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let s_kv = k.dims()[1];
    let q_c = q.data().contiguous()?;
    let k_c = k.data().contiguous()?;
    let v_c = v.data().contiguous()?;

    let q_bhr = (s_q * h_q * d, d, h_q * d);
    let kv_bhr = (s_kv * h_q * d, d, h_q * d);
    let s_bhr = (h_q * s_q * s_kv, s_q * s_kv, s_kv);

    let scores_f32 = q_c.bmm_strided_f32_out(
        &k_c,
        [b, h_q, s_q, s_kv],
        b,
        h_q,
        s_q,
        s_kv,
        d,
        false,
        true,
        q_bhr,
        kv_bhr,
        s_bhr,
        sc,
    )?;
    let probs_f32 = scores_f32.causal_softmax(is_causal)?;
    let probs_bf16 = probs_f32.to_dtype(DType::BF16)?;
    let out = probs_bf16.bmm_strided(
        &v_c,
        [b, s_q, h_q, d],
        b,
        h_q,
        s_q,
        d,
        s_kv,
        false,
        false,
        s_bhr,
        kv_bhr,
        q_bhr,
        1.0,
    )?;

    let needs_grad =
        is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
    let gnode = needs_grad.then(|| {
        let q_req = q.requires_grad();
        let k_req = k.requires_grad();
        let v_req = v.requires_grad();
        Arc::new(GradNode::new(
            "sdpa_bshd_bf16",
            vec![q.clone(), k.clone(), v.clone()],
            move |g_out| {
                let g_bf16 = if g_out.dtype() == DType::BF16 {
                    g_out.data().contiguous()?
                } else {
                    g_out.data().to_dtype(DType::BF16)?.contiguous()?
                };
                let dv = if v_req {
                    Some(probs_bf16.bmm_strided(
                        &g_bf16,
                        [b, s_kv, h_q, d],
                        b,
                        h_q,
                        s_kv,
                        d,
                        s_q,
                        true,
                        false,
                        s_bhr,
                        q_bhr,
                        kv_bhr,
                        1.0,
                    )?)
                } else {
                    None
                };
                let (dq, dk) = if q_req || k_req {
                    let dp_f32 = g_bf16.bmm_strided_f32_out(
                        &v_c,
                        [b, h_q, s_q, s_kv],
                        b,
                        h_q,
                        s_q,
                        s_kv,
                        d,
                        false,
                        true,
                        q_bhr,
                        kv_bhr,
                        s_bhr,
                        1.0,
                    )?;
                    let ds_bf16 =
                        Tensor::softmax_bwd(&dp_f32, &probs_f32, sc)?.to_dtype(DType::BF16)?;
                    let dq_t = if q_req {
                        Some(ds_bf16.bmm_strided(
                            &k_c,
                            [b, s_q, h_q, d],
                            b,
                            h_q,
                            s_q,
                            d,
                            s_kv,
                            false,
                            false,
                            s_bhr,
                            kv_bhr,
                            q_bhr,
                            1.0,
                        )?)
                    } else {
                        None
                    };
                    let dk_t = if k_req {
                        Some(ds_bf16.bmm_strided(
                            &q_c,
                            [b, s_kv, h_q, d],
                            b,
                            h_q,
                            s_kv,
                            d,
                            s_q,
                            true,
                            false,
                            s_bhr,
                            q_bhr,
                            kv_bhr,
                            1.0,
                        )?)
                    } else {
                        None
                    };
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
    Ok(Variable::from_op(out, gnode))
}
