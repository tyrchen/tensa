//! Differentiable fused 1-kernel first-order linear recurrence scan (`affine_scan_1d`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_tensor::{PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::Result,
    variable::{GradNode, Variable},
};

/// Differentiable fused 1-kernel first-order linear recurrence scan along axis `1` (`[B, T, D]`):
///
/// `s[b, 0, d] = u[b, 0, d]`
/// `s[b, t, d] = a[b, t, d] * s[b, t - 1, d] + u[b, t, d]` for `t = 1..T`
///
/// Dispatches the single fused Metal/CUDA/CPU forward kernel and registers a single [`GradNode`]
/// backed by [`Tensor::affine_scan_1d_bwd`] (saving only `a` and `s`, never `u`). Supports both
/// `DType::F32` and `DType::BF16` with `f32` register state accumulation.
///
/// # Errors
///
/// Propagates shape, dtype, or device execution errors from [`Tensor::affine_scan_1d`].
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use tensa_autograd::{Variable, affine_scan_1d};
/// # use tensa_cpu::CpuContext;
/// # use tensa_tensor::{Device, Tensor};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dev = Device::new(Arc::new(CpuContext::new()))?;
/// let a = Variable::new(
///     Tensor::from_slice_f32(&dev, &[0.0, 0.5, 0.25], [1, 3, 1])?,
///     true,
/// );
/// let u = Variable::new(
///     Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0], [1, 3, 1])?,
///     true,
/// );
/// let s = affine_scan_1d(&a, &u)?;
/// s.sum_all()?.backward()?;
/// assert!(a.grad().is_some());
/// assert!(u.grad().is_some());
/// # Ok(())
/// # }
/// ```
pub fn affine_scan_1d<B: PrimBackend>(a: &Variable<B>, u: &Variable<B>) -> Result<Variable<B>> {
    let s = a.data().affine_scan_1d(u.data())?;
    let needs_grad = is_grad_enabled() && (a.requires_grad() || u.requires_grad());
    let gnode = needs_grad.then(|| {
        let a_saved = a.data().clone();
        let s_saved = s.clone();
        let a_req = a.requires_grad();
        let u_req = u.requires_grad();
        let dtype = a.dtype();
        Arc::new(GradNode::new(
            "affine_scan_1d",
            vec![a.clone(), u.clone()],
            move |dy| {
                let dy_aligned = if dy.dtype() == dtype {
                    dy.data().clone()
                } else {
                    dy.data().to_dtype(dtype)?
                };
                let (ga, gu) = Tensor::affine_scan_1d_bwd(&a_saved, &s_saved, &dy_aligned)?;
                Ok(vec![
                    a_req.then(|| Variable::constant(ga)),
                    u_req.then(|| Variable::constant(gu)),
                ])
            },
        ))
    });
    Ok(Variable::from_op(s, gnode))
}

impl<B: PrimBackend> Variable<B> {
    /// Differentiable fused 1-kernel first-order linear recurrence scan along axis `1`
    /// (`s_t = self_t * s_{t-1} + u_t`, `s_0 = u_0`).
    ///
    /// Method form of [`affine_scan_1d`].
    ///
    /// # Errors
    ///
    /// Propagates shape, dtype, or device execution errors from [`affine_scan_1d`].
    pub fn affine_scan_1d(&self, u: &Self) -> Result<Self> {
        affine_scan_1d(self, u)
    }
}
