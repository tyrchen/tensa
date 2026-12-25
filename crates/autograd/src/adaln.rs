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
