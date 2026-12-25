//! Fused DiT / FiLM adaLN-Zero conditioning operators (`adaln_modulate`, `gate_residual_add`)
//! eliminating `narrow` slices, `add_scalar`, and 6-way broadcast reductions (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;
use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

/// Differentiable fused adaLN modulation:
/// `y[b, s, d] = x[b, s, d] * (1.0 + mod_all[b, scale_off + d]) + mod_all[b, shift_off + d]`.
///
/// # Errors
/// Returns [`AutogradError::InvalidGrad`] on invalid tensor ranks or shapes.
pub fn adaln_modulate<B: PrimBackend>(
    x: &Variable<B>,
    mod_all: &Variable<B>,
    shift_off: usize,
    scale_off: usize,
) -> Result<Variable<B>> {
    if x.rank() != 3 || mod_all.rank() != 2 || x.dims()[0] != mod_all.dims()[0] {
        return Err(AutogradError::InvalidGrad(format!(
            "adaln_modulate expects x [B,S,D] and mod_all [B,M], got {:?} and {:?}",
            x.dims(),
            mod_all.dims()
        )));
    }
    let d = x.dims()[2];
    if shift_off + d > mod_all.dims()[1] || scale_off + d > mod_all.dims()[1] {
        return Err(AutogradError::InvalidGrad(
            "adaln_modulate offset out of bounds for mod_all".to_owned(),
        ));
    }
    if x.dtype() != DType::F32 || mod_all.dtype() != DType::F32 {
        let m3 = mod_all.unsqueeze(1)?;
        let shift = m3.narrow(-1, shift_off, d)?;
        let scale = m3.narrow(-1, scale_off, d)?;
        return x.mul(&scale.add_scalar(1.0)?)?.add(&shift);
    }

    let y = x
        .data()
        .adaln_mod_fwd(mod_all.data(), shift_off, scale_off)?;
    let needs_grad = is_grad_enabled() && (x.requires_grad() || mod_all.requires_grad());
    let gnode = needs_grad.then(|| {
        let x_v = x.clone();
        let m_v = mod_all.clone();
        let x_req = x.requires_grad();
        let m_req = mod_all.requires_grad();
        Arc::new(GradNode::new(
            "adaln_modulate",
            vec![x.clone(), mod_all.clone()],
            move |dy| {
                let (dx, dmod) = Tensor::adaln_mod_bwd(
                    dy.data(),
                    x_v.data(),
                    m_v.data(),
                    shift_off,
                    scale_off,
                    x_req,
                    m_req,
                )?;
                Ok(vec![
                    dx.map(Variable::constant),
                    dmod.map(Variable::constant),
                ])
            },
        ))
    });
    Ok(Variable::from_op(y, gnode))
}

/// Differentiable fused gated residual add:
/// `out[b, s, d] = res[b, s, d] + x[b, s, d] * mod_all[b, gate_off + d]`.
///
/// # Errors
/// Returns [`AutogradError::InvalidGrad`] on invalid tensor ranks or shapes.
pub fn gate_residual_add<B: PrimBackend>(
    res: &Variable<B>,
    x: &Variable<B>,
    mod_all: &Variable<B>,
    gate_off: usize,
) -> Result<Variable<B>> {
    if res.rank() != 3
        || x.dims() != res.dims()
        || mod_all.rank() != 2
        || res.dims()[0] != mod_all.dims()[0]
    {
        return Err(AutogradError::InvalidGrad(format!(
            "gate_residual_add expects res/x [B,S,D] and mod_all [B,M], got {:?}, {:?}, {:?}",
            res.dims(),
            x.dims(),
            mod_all.dims()
        )));
    }
    let d = res.dims()[2];
    if gate_off + d > mod_all.dims()[1] {
        return Err(AutogradError::InvalidGrad(
            "gate_residual_add gate_off out of bounds for mod_all".to_owned(),
        ));
    }
    if res.dtype() != DType::F32 || x.dtype() != DType::F32 || mod_all.dtype() != DType::F32 {
        let gate = mod_all.unsqueeze(1)?.narrow(-1, gate_off, d)?;
        return res.add(&x.mul(&gate)?);
    }

    let out = res
        .data()
        .gate_add_fwd(x.data(), mod_all.data(), gate_off)?;
    let needs_grad =
        is_grad_enabled() && (res.requires_grad() || x.requires_grad() || mod_all.requires_grad());
    let gnode = needs_grad.then(|| {
        let x_v = x.clone();
        let m_v = mod_all.clone();
        let res_req = res.requires_grad();
        let x_req = x.requires_grad();
        let m_req = mod_all.requires_grad();
        Arc::new(GradNode::new(
            "gate_residual_add",
            vec![res.clone(), x.clone(), mod_all.clone()],
            move |dy| {
                let dres = res_req.then(|| dy.clone());
                let (dx, dmod) = Tensor::gate_add_bwd(
                    dy.data(),
                    x_v.data(),
                    m_v.data(),
                    gate_off,
                    x_req,
                    m_req,
                )?;
                Ok(vec![
                    dres,
                    dx.map(Variable::constant),
                    dmod.map(Variable::constant),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Zero-transpose Scaled Dot-Product Attention operating directly on `[B, S, H, D]` layout (the
/// contiguous output layout of `q_proj`/`k_proj`/`v_proj`), eliminating all 8
/// `[B,S,H,D]<->[B,H,S,D]` transpose copies per layer across Metal 4 NAX, CUDA, and CPU Accelerate
/// AMX.
///
/// Falls back cleanly to [`crate::sdpa_general`] when `attn_bias.is_some()`, `h_q != h_kv` (GQA),
/// or `s_q * s_kv > 1024^2` (long-context O(S) FlashAttention-2).
///
/// # Errors
/// Propagates shape/execution errors.
pub fn sdpa_bshd<B: PrimBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    attn_bias: Option<&Variable<B>>,
    is_causal: bool,
    scale: Option<f32>,
) -> Result<Variable<B>> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(AutogradError::InvalidGrad(
            "sdpa_bshd expects 4D [B, S, H, D] tensors".to_owned(),
        ));
    }
    let (b, s_q, h_q, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (s_kv, h_kv) = (k.dims()[1], k.dims()[2]);
    let ops = q.device().prim_ops();
    let has_fused_cpu = ops.has_sdpa_bshd_fused();
    // Empirically measured crossover on Apple M5 Pro Metal 4:
    // - S <= 256 (s_q * s_kv <= 65_536): [B,H,S,S] fits in L2 cache, so strided NAX BMM (5 GEMMs,
    //   zero backward QK recomputation) beats FlashAttention-2 (7 GEMMs) by 1.16x-1.53x.
    // - S > 256 (s_q * s_kv > 65_536): [B,H,S,S] spills L2 to DRAM, where Metal 4 NAX
    //   FlashAttention-2 beats strided BMM by 1.62x-1.69x+ with O(S) VRAM.
    let use_fused_nax = s_q.saturating_mul(s_kv) > 65_536 && ops.has_sdpa_bshd_nax(d);
    if attn_bias.is_some()
        || h_q != h_kv
        || (!has_fused_cpu && !use_fused_nax && s_q.saturating_mul(s_kv) > 1_048_576)
        || q.dtype() != DType::F32
        || k.dtype() != DType::F32
        || v.dtype() != DType::F32
    {
        let qt = q.transpose(1, 2)?;
        let kt = k.transpose(1, 2)?;
        let vt = v.transpose(1, 2)?;
        return crate::sdpa_general(&qt, &kt, &vt, attn_bias, is_causal, scale)?.transpose(1, 2);
    }

    let sc = scale.unwrap_or_else(|| 1.0 / (d as f32).sqrt());
    let q_c = q.data().contiguous()?;
    let k_c = k.data().contiguous()?;
    let v_c = v.data().contiguous()?;

    if has_fused_cpu || use_fused_nax {
        let (out, lse) = if has_fused_cpu {
            Tensor::sdpa_bshd_fwd(&q_c, &k_c, &v_c, is_causal, sc)?
        } else {
            Tensor::sdpa_bshd_nax_fwd(&q_c, &k_c, &v_c, is_causal, sc)?
        };
        let needs_grad =
            is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
        let gnode = needs_grad.then(|| {
            let q_req = q.requires_grad();
            let k_req = k.requires_grad();
            let v_req = v.requires_grad();
            let o_saved = out.clone();
            Arc::new(GradNode::new(
                if has_fused_cpu {
                    "sdpa_bshd_fused"
                } else {
                    "sdpa_bshd_nax"
                },
                vec![q.clone(), k.clone(), v.clone()],
                move |g_out| {
                    let g_c = g_out.data().contiguous()?;
                    let (dq, dk, dv) = if has_fused_cpu {
                        Tensor::sdpa_bshd_bwd(
                            &q_c, &k_c, &v_c, &o_saved, &g_c, &lse, is_causal, sc,
                        )?
                    } else {
                        Tensor::sdpa_bshd_nax_bwd(
                            &q_c, &k_c, &v_c, &o_saved, &g_c, &lse, is_causal, sc,
                        )?
                    };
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

    let q_bhr = (s_q * h_q * d, d, h_q * d);
    let kv_bhr = (s_kv * h_q * d, d, h_q * d);
    let s_bhr = (h_q * s_q * s_kv, s_q * s_kv, s_kv);

    let scores = q_c.bmm_strided(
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
    let probs = scores.causal_softmax(is_causal)?;
    let out = probs.bmm_strided(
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
            "sdpa_bshd",
            vec![q.clone(), k.clone(), v.clone()],
            move |g_out| {
                let g_c = g_out.data().contiguous()?;
                let dv = if v_req {
                    Some(probs.bmm_strided(
                        &g_c,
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
                    let dp = g_c.bmm_strided(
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
                    let ds = Tensor::softmax_bwd(&dp, &probs, sc)?;
                    let dq_t = if q_req {
                        Some(ds.bmm_strided(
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
                        Some(ds.bmm_strided(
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
