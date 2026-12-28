//! Fused multi-projection Transformer & DiT autograd super-ops (`mha_qkv_sdpa`, `swiglu_mlp`,
//! `gelu_mlp_bias`) with in-place `beta = 1.0` backward `dX` accumulation (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

enum SdpaSaved<B: PrimBackend> {
    CpuFused { lse: Tensor<B>, out: Tensor<B> },
    MetalNax { lse: Tensor<B>, out: Tensor<B> },
    Strided { probs: Tensor<B> },
}

/// Fused Multi-Head Self-Attention (`Q/K/V` projections + zero-transpose `[B, S, H, D]` SDPA)
/// returning `[B, S, D]` under a single [`GradNode`].
///
/// Eliminates 7 intermediate autograd nodes per layer and replaces the 3-way backward `dX`
/// reduction (`gx_q + gx_k + gx_v`) with two hardware in-place `beta = 1.0` GEMM accumulations
/// (`matmul_add_inplace`), removing 2 full `[B, S, D]` allocations and 2 elementwise `Add`
/// dispatches per layer.
///
/// # Errors
/// Propagates shape/execution errors.
#[allow(clippy::too_many_arguments)]
pub fn mha_qkv_sdpa<B: PrimBackend>(
    x: &Variable<B>,
    w_q: &Variable<B>,
    b_q: Option<&Variable<B>>,
    w_k: &Variable<B>,
    b_k: Option<&Variable<B>>,
    w_v: &Variable<B>,
    b_v: Option<&Variable<B>>,
    num_heads: usize,
    is_causal: bool,
) -> Result<Variable<B>> {
    if x.rank() != 3 {
        return Err(AutogradError::InvalidGrad(
            "mha_qkv_sdpa expects 3D [B, S, D] input".to_owned(),
        ));
    }
    if x.dtype() != DType::F32 {
        let orig = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        let wq32 = w_q.to_dtype(DType::F32)?;
        let wk32 = w_k.to_dtype(DType::F32)?;
        let wv32 = w_v.to_dtype(DType::F32)?;
        let bq32 = b_q.map(|b| b.to_dtype(DType::F32)).transpose()?;
        let bk32 = b_k.map(|b| b.to_dtype(DType::F32)).transpose()?;
        let bv32 = b_v.map(|b| b.to_dtype(DType::F32)).transpose()?;
        let out32 = mha_qkv_sdpa(
            &x32,
            &wq32,
            bq32.as_ref(),
            &wk32,
            bk32.as_ref(),
            &wv32,
            bv32.as_ref(),
            num_heads,
            is_causal,
        )?;
        return out32.to_dtype(orig);
    }
    let (b, s, d_model) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let head_dim = d_model / num_heads;
    let m = b * s;
    let sc = 1.0 / (head_dim as f32).sqrt();

    let x2d = x.data().contiguous()?.reshape([m, d_model])?;
    let wq_t = w_q.data().contiguous()?;
    let wk_t = w_k.data().contiguous()?;
    let wv_t = w_v.data().contiguous()?;

    let q2d = match b_q {
        Some(bv) => x2d.linear_nt_bias(&wq_t, &bv.data().contiguous()?)?,
        None => x2d.matmul_transposed(&wq_t, false, true)?,
    };
    let k2d = match b_k {
        Some(bv) => x2d.linear_nt_bias(&wk_t, &bv.data().contiguous()?)?,
        None => x2d.matmul_transposed(&wk_t, false, true)?,
    };
    let v2d = match b_v {
        Some(bv) => x2d.linear_nt_bias(&wv_t, &bv.data().contiguous()?)?,
        None => x2d.matmul_transposed(&wv_t, false, true)?,
    };

    let q4 = q2d.reshape([b, s, num_heads, head_dim])?;
    let k4 = k2d.reshape([b, s, num_heads, head_dim])?;
    let v4 = v2d.reshape([b, s, num_heads, head_dim])?;

    let ops = x.device().prim_ops();
    let has_fused_cpu = ops.has_sdpa_bshd_fused();
    let use_fused_nax = s.saturating_mul(s) > 65_536 && ops.has_sdpa_bshd_nax(head_dim);
    let q_bhr = (s * num_heads * head_dim, head_dim, num_heads * head_dim);
    let s_bhr = (num_heads * s * s, s * s, s);

    let (out4, saved) = if has_fused_cpu {
        let (o, lse) = Tensor::sdpa_bshd_fwd(&q4, &k4, &v4, is_causal, sc)?;
        let o_clone = o.clone();
        (o, SdpaSaved::CpuFused { lse, out: o_clone })
    } else if use_fused_nax {
        let (o, lse) = Tensor::sdpa_bshd_nax_fwd(&q4, &k4, &v4, is_causal, sc)?;
        let o_clone = o.clone();
        (o, SdpaSaved::MetalNax { lse, out: o_clone })
    } else {
        let scores = q4.bmm_strided(
            &k4,
            [b, num_heads, s, s],
            b,
            num_heads,
            s,
            s,
            head_dim,
            false,
            true,
            q_bhr,
            q_bhr,
            s_bhr,
            sc,
        )?;
        let probs = scores.causal_softmax(is_causal)?;
        let o = probs.bmm_strided(
            &v4,
            [b, s, num_heads, head_dim],
            b,
            num_heads,
            s,
            head_dim,
            s,
            false,
            false,
            s_bhr,
            q_bhr,
            q_bhr,
            1.0,
        )?;
        (o, SdpaSaved::Strided { probs })
    };
    let out3 = out4.reshape([b, s, d_model])?;

    let bq_req = b_q.is_some_and(Variable::requires_grad);
    let bk_req = b_k.is_some_and(Variable::requires_grad);
    let bv_req = b_v.is_some_and(Variable::requires_grad);
    let needs_grad = is_grad_enabled()
        && (x.requires_grad()
            || w_q.requires_grad()
            || w_k.requires_grad()
            || w_v.requires_grad()
            || bq_req
            || bk_req
            || bv_req);

    let gnode = needs_grad.then(|| {
        let x_req = x.requires_grad();
        let wq_req = w_q.requires_grad();
        let wk_req = w_k.requires_grad();
        let wv_req = w_v.requires_grad();
        let mut parents = vec![x.clone(), w_q.clone(), w_k.clone(), w_v.clone()];
        let bq_idx = b_q.map(|bv| {
            let i = parents.len();
            parents.push(bv.clone());
            i
        });
        let bk_idx = b_k.map(|bv| {
            let i = parents.len();
            parents.push(bv.clone());
            i
        });
        let bv_idx = b_v.map(|bv| {
            let i = parents.len();
            parents.push(bv.clone());
            i
        });
        let n_parents = parents.len();
        Arc::new(GradNode::new("mha_qkv_sdpa", parents, move |g_out| {
            let g4 = g_out
                .data()
                .contiguous()?
                .reshape([b, s, num_heads, head_dim])?;
            let (dq4, dk4, dv4) = match &saved {
                SdpaSaved::CpuFused { lse, out } => {
                    Tensor::sdpa_bshd_bwd(&q4, &k4, &v4, out, &g4, lse, is_causal, sc)?
                }
                SdpaSaved::MetalNax { lse, out } => {
                    Tensor::sdpa_bshd_nax_bwd(&q4, &k4, &v4, out, &g4, lse, is_causal, sc)?
                }
                SdpaSaved::Strided { probs } => {
                    let dv_t = probs.bmm_strided(
                        &g4,
                        [b, s, num_heads, head_dim],
                        b,
                        num_heads,
                        s,
                        head_dim,
                        s,
                        true,
                        false,
                        s_bhr,
                        q_bhr,
                        q_bhr,
                        1.0,
                    )?;
                    let dp = g4.bmm_strided(
                        &v4,
                        [b, num_heads, s, s],
                        b,
                        num_heads,
                        s,
                        s,
                        head_dim,
                        false,
                        true,
                        q_bhr,
                        q_bhr,
                        s_bhr,
                        1.0,
                    )?;
                    let ds = Tensor::softmax_bwd(&dp, probs, sc)?;
                    let dq_t = ds.bmm_strided(
                        &k4,
                        [b, s, num_heads, head_dim],
                        b,
                        num_heads,
                        s,
                        head_dim,
                        s,
                        false,
                        false,
                        s_bhr,
                        q_bhr,
                        q_bhr,
                        1.0,
                    )?;
                    let dk_t = ds.bmm_strided(
                        &q4,
                        [b, s, num_heads, head_dim],
                        b,
                        num_heads,
                        s,
                        head_dim,
                        s,
                        true,
                        false,
                        s_bhr,
                        q_bhr,
                        q_bhr,
                        1.0,
                    )?;
                    (dq_t, dk_t, dv_t)
                }
            };

            let dq2d = dq4.reshape([m, d_model])?;
            let dk2d = dk4.reshape([m, d_model])?;
            let dv2d = dv4.reshape([m, d_model])?;

            let mut grads: Vec<Option<Variable<B>>> = vec![None; n_parents];
            if x_req {
                let gx2d = dq2d.matmul_transposed(&wq_t, false, false)?;
                dk2d.matmul_add_inplace(&wk_t, &gx2d, false, false)?;
                dv2d.matmul_add_inplace(&wv_t, &gx2d, false, false)?;
                grads[0] = Some(Variable::constant(gx2d.reshape([b, s, d_model])?));
            }
            if wq_req {
                grads[1] = Some(Variable::constant(
                    dq2d.matmul_transposed(&x2d, true, false)?,
                ));
            }
            if wk_req {
                grads[2] = Some(Variable::constant(
                    dk2d.matmul_transposed(&x2d, true, false)?,
                ));
            }
            if wv_req {
                grads[3] = Some(Variable::constant(
                    dv2d.matmul_transposed(&x2d, true, false)?,
                ));
            }
            if let Some(i) = bq_idx
                && bq_req
            {
                grads[i] = Some(Variable::constant(dq2d.sum_dim(0, false)?));
            }
            if let Some(i) = bk_idx
                && bk_req
            {
                grads[i] = Some(Variable::constant(dk2d.sum_dim(0, false)?));
            }
            if let Some(i) = bv_idx
                && bv_req
            {
                grads[i] = Some(Variable::constant(dv2d.sum_dim(0, false)?));
            }
            Ok(grads)
        }))
    });
    Ok(Variable::from_op(out3, gnode))
}

/// Fused SwiGLU MLP (`down(silu(gate(x)) * up(x))`, bias-free) under a single [`GradNode`] with
/// in-place `beta = 1.0` backward `dX` accumulation (`dX = dgate @ W_gate + dup @ W_up`).
///
/// # Errors
/// Propagates shape/execution errors.
pub fn swiglu_mlp<B: PrimBackend>(
    x: &Variable<B>,
    w_gate: &Variable<B>,
    w_up: &Variable<B>,
    w_down: &Variable<B>,
) -> Result<Variable<B>> {
    let rank = x.rank();
    let d_in = x.dims()[rank - 1];
    let d_out = w_down.dims()[0];
    let m = x.numel() / d_in.max(1);
    let mut out_dims = x.dims()[..rank - 1].to_vec();
    out_dims.push(d_out);

    let x2d = x.data().contiguous()?.reshape([m, d_in])?;
    let wg_t = w_gate.data().contiguous()?;
    let wu_t = w_up.data().contiguous()?;
    let wd_t = w_down.data().contiguous()?;

    let gate = x2d.matmul_transposed(&wg_t, false, true)?;
    let up = x2d.matmul_transposed(&wu_t, false, true)?;
    let act = gate.swiglu_fwd(&up)?;
    let out = act
        .matmul_transposed(&wd_t, false, true)?
        .reshape(out_dims)?;

    let needs_grad = is_grad_enabled()
        && (x.requires_grad()
            || w_gate.requires_grad()
            || w_up.requires_grad()
            || w_down.requires_grad());
    let gnode = needs_grad.then(|| {
        let x_dims = x.dims().to_vec();
        let x_req = x.requires_grad();
        let wg_req = w_gate.requires_grad();
        let wu_req = w_up.requires_grad();
        let wd_req = w_down.requires_grad();
        Arc::new(GradNode::new(
            "swiglu_mlp",
            vec![x.clone(), w_gate.clone(), w_up.clone(), w_down.clone()],
            move |g_out| {
                let g2d = g_out.data().contiguous()?.reshape([m, d_out])?;
                let dact = g2d.matmul_transposed(&wd_t, false, false)?;
                let dw_down = if wd_req {
                    Some(Variable::constant(
                        g2d.matmul_transposed(&act, true, false)?,
                    ))
                } else {
                    None
                };
                let (dgate, dup) = Tensor::swiglu_bwd(&dact, &gate, &up)?;
                let dx = if x_req {
                    let gx2d = dgate.matmul_transposed(&wg_t, false, false)?;
                    dup.matmul_add_inplace(&wu_t, &gx2d, false, false)?;
                    Some(Variable::constant(gx2d.reshape(x_dims.clone())?))
                } else {
                    None
                };
                let dw_gate = if wg_req {
                    Some(Variable::constant(
                        dgate.matmul_transposed(&x2d, true, false)?,
                    ))
                } else {
                    None
                };
                let dw_up = if wu_req {
                    Some(Variable::constant(
                        dup.matmul_transposed(&x2d, true, false)?,
                    ))
                } else {
                    None
                };
                Ok(vec![dx, dw_gate, dw_up, dw_down])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Fused biased GeLU MLP (`fc2(gelu(fc1(x) + b1)) + b2`) using register/L1-fused
/// [`Tensor::linear_nt_bias_gelu`] under a single [`GradNode`].
///
/// # Errors
/// Propagates shape/execution errors.
pub fn gelu_mlp_bias<B: PrimBackend>(
    x: &Variable<B>,
    w1: &Variable<B>,
    b1: &Variable<B>,
    w2: &Variable<B>,
    b2: &Variable<B>,
) -> Result<Variable<B>> {
    let rank = x.rank();
    let d_in = x.dims()[rank - 1];
    let d_out = w2.dims()[0];
    let m = x.numel() / d_in.max(1);
    let mut out_dims = x.dims()[..rank - 1].to_vec();
    out_dims.push(d_out);

    let x2d = x.data().contiguous()?.reshape([m, d_in])?;
    let w1_t = w1.data().contiguous()?;
    let b1_t = b1.data().contiguous()?;
    let w2_t = w2.data().contiguous()?;
    let b2_t = b2.data().contiguous()?;

    let (pre, act) = x2d.linear_nt_bias_gelu(&w1_t, &b1_t)?;
    let out = act.linear_nt_bias(&w2_t, &b2_t)?.reshape(out_dims)?;

    let needs_grad = is_grad_enabled()
        && (x.requires_grad()
            || w1.requires_grad()
            || b1.requires_grad()
            || w2.requires_grad()
            || b2.requires_grad());
    let gnode = needs_grad.then(|| {
        let x_dims = x.dims().to_vec();
        let x_req = x.requires_grad();
        let w1_req = w1.requires_grad();
        let b1_req = b1.requires_grad();
        let w2_req = w2.requires_grad();
        let b2_req = b2.requires_grad();
        Arc::new(GradNode::new(
            "gelu_mlp_bias",
            vec![x.clone(), w1.clone(), b1.clone(), w2.clone(), b2.clone()],
            move |g_out| {
                let g2d = g_out.data().contiguous()?.reshape([m, d_out])?;
                let dact = g2d.matmul_transposed(&w2_t, false, false)?;
                let dw2 = if w2_req {
                    Some(Variable::constant(
                        g2d.matmul_transposed(&act, true, false)?,
                    ))
                } else {
                    None
                };
                let db2 = if b2_req {
                    Some(Variable::constant(g2d.sum_dim(0, false)?))
                } else {
                    None
                };
                let dpre = dact.gelu_bwd(&pre)?;
                let dx = if x_req {
                    Some(Variable::constant(
                        dpre.matmul_transposed(&w1_t, false, false)?
                            .reshape(x_dims.clone())?,
                    ))
                } else {
                    None
                };
                let dw1 = if w1_req {
                    Some(Variable::constant(
                        dpre.matmul_transposed(&x2d, true, false)?,
                    ))
                } else {
                    None
                };
                let db1 = if b1_req {
                    Some(Variable::constant(dpre.sum_dim(0, false)?))
                } else {
                    None
                };
                Ok(vec![dx, dw1, db1, dw2, db2])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}
