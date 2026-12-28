//! GPU-first Group-Wise STE QAT autograd bridge (`clade:DES-545` §2.3 #1, D2; `clade:PLAN-125`
//! PR-1.1).
//!
//! Wraps [`tensa_ops::SharedQatOps`] as a [`CustomFunction`] with zero host synchronization,
//! supporting both FP32 and BF16 weights, bit-exact `MlxAffine` and `Symmetric` schemes, and
//! optional 1-bit packed out-of-range gradient clipping.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, CommandList, DType, DeviceBuffer};
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend, qat_clip_mask_words};
use tensa_tensor::{Layout, PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

fn alloc_qat_tensor<B: PrimBackend>(
    device: &tensa_tensor::Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let elem_bytes = dtype.byte_size();
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        device
            .allocator()
            .alloc_zeroed(numel * elem_bytes, device.placement())?,
    );
    Ok(Tensor::from_storage(
        device.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
    )?)
}

/// Fused GPU-first Group-Wise STE QAT [`CustomFunction`] backed by [`SharedQatOps`].
pub struct FusedGroupQatSteFn<B: Backend> {
    qat_ops: Arc<SharedQatOps<B>>,
    bits: u32,
    group_size: u32,
    scheme: QatScheme,
    clip_grad_outside_range: bool,
}

impl<B: Backend> fmt::Debug for FusedGroupQatSteFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedGroupQatSteFn")
            .field("bits", &self.bits)
            .field("group_size", &self.group_size)
            .field("scheme", &self.scheme)
            .field("clip_grad_outside_range", &self.clip_grad_outside_range)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedGroupQatSteFn<B> {
    /// Creates a fused group-wise STE QAT op bound to pre-compiled `qat_ops`.
    #[must_use]
    pub const fn new(
        qat_ops: Arc<SharedQatOps<B>>,
        bits: u32,
        group_size: u32,
        scheme: QatScheme,
        clip_grad_outside_range: bool,
    ) -> Self {
        Self {
            qat_ops,
            bits,
            group_size,
            scheme,
            clip_grad_outside_range,
        }
    }

    /// Applies group-wise STE fake quantization to `x` using pre-compiled `qat_ops`.
    ///
    /// # Errors
    /// Propagates shape, dtype, or backend errors.
    pub fn apply(
        qat_ops: Arc<SharedQatOps<B>>,
        x: &Variable<B>,
        bits: u32,
        group_size: u32,
        scheme: QatScheme,
        clip_grad_outside_range: bool,
    ) -> Result<Variable<B>> {
        apply_custom(
            Self::new(qat_ops, bits, group_size, scheme, clip_grad_outside_range),
            &[x],
        )
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedGroupQatSteFn<B> {
    fn name(&self) -> &'static str {
        "FusedGroupQatSte"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 1 {
            return Err(AutogradError::InvalidGrad(
                "FusedGroupQatSte expects exactly 1 input tensor".to_owned(),
            ));
        }
        let x_orig = &inputs[0];
        let orig_dtype = x_orig.dtype();
        let compute_dtype = match orig_dtype {
            DType::F32 | DType::BF16 => orig_dtype,
            DType::F16 => DType::F32,
            other => {
                return Err(AutogradError::InvalidGrad(format!(
                    "FusedGroupQatSte requires F32/BF16/F16 input, got {other:?}"
                )));
            }
        };
        let last_dim = x_orig.dims().last().copied().unwrap_or(0);
        if last_dim == 0 || !last_dim.is_multiple_of(self.group_size as usize) {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedGroupQatSte last dim {last_dim} must be a non-zero multiple of group_size={}",
                self.group_size
            )));
        }
        let x = if x_orig.dtype() == compute_dtype {
            x_orig.contiguous()?
        } else {
            x_orig.to_dtype(compute_dtype)?.contiguous()?
        };
        let total_elems = x.numel();
        let out = alloc_qat_tensor(x.device(), x.dims(), compute_dtype)?;
        let mask_words = if self.clip_grad_outside_range {
            qat_clip_mask_words(total_elems).max(1)
        } else {
            1
        };
        let mask_t = alloc_qat_tensor(x.device(), &[mask_words], DType::U32)?;

        x.device().flush()?;
        let backend = x.device().backend();
        let mut batch = backend.begin_batch()?;
        match compute_dtype {
            DType::F32 => self.qat_ops.fake_quantize_group_ste_fwd_f32(
                &mut batch,
                x.storage().buffer().view(),
                out.storage().buffer().view(),
                mask_t.storage().buffer().view(),
                total_elems,
                self.bits,
                self.group_size,
                self.scheme,
                self.clip_grad_outside_range,
            )?,
            DType::BF16 => self.qat_ops.fake_quantize_group_ste_fwd_bf16(
                &mut batch,
                x.storage().buffer().view(),
                out.storage().buffer().view(),
                mask_t.storage().buffer().view(),
                total_elems,
                self.bits,
                self.group_size,
                self.scheme,
                self.clip_grad_outside_range,
            )?,
            _ => unreachable!("compute_dtype validated above"),
        }
        batch.commit_and_wait()?;

        if self.clip_grad_outside_range {
            ctx.save_for_backward(vec![mask_t]);
        }
        ctx.push_u64(total_elems as u64);
        ctx.push_u64(match orig_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        });

        if orig_dtype == compute_dtype {
            Ok(out)
        } else {
            Ok(out.to_dtype(orig_dtype)?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        if !self.clip_grad_outside_range {
            // Pure Straight-Through Estimator: exact identity pass-through with zero extra launch.
            return Ok(vec![Some(grad_output.clone())]);
        }
        let mask_t = ctx.saved_tensors().first().ok_or_else(|| {
            AutogradError::InvalidGrad("FusedGroupQatSte backward missing saved clip_mask".into())
        })?;
        let orig_tag = ctx.saved_u64().get(1).copied().unwrap_or(0);
        let orig_dtype = match orig_tag {
            1 => DType::BF16,
            2 => DType::F16,
            _ => DType::F32,
        };
        let compute_dtype = match orig_dtype {
            DType::BF16 => DType::BF16,
            _ => DType::F32,
        };
        let g_raw = grad_output.data();
        let g = if g_raw.dtype() == compute_dtype {
            g_raw.contiguous()?
        } else {
            g_raw.to_dtype(compute_dtype)?.contiguous()?
        };
        let count = g.numel();
        let grad_in = alloc_qat_tensor(g.device(), g.dims(), compute_dtype)?;

        g.device().flush()?;
        let backend = g.device().backend();
        let mut batch = backend.begin_batch()?;
        match compute_dtype {
            DType::F32 => self.qat_ops.fake_quantize_ste_bwd_f32(
                &mut batch,
                g.storage().buffer().view(),
                mask_t.storage().buffer().view(),
                grad_in.storage().buffer().view(),
                count,
                true,
            )?,
            DType::BF16 => self.qat_ops.fake_quantize_ste_bwd_bf16(
                &mut batch,
                g.storage().buffer().view(),
                mask_t.storage().buffer().view(),
                grad_in.storage().buffer().view(),
                count,
                true,
            )?,
            _ => unreachable!("compute_dtype validated above"),
        }
        batch.commit_and_wait()?;

        let out_t = if grad_in.dtype() == orig_dtype {
            grad_in
        } else {
            grad_in.to_dtype(orig_dtype)?
        };
        Ok(vec![Some(Variable::constant(out_t))])
    }
}

/// Quantization-Aware Training (QAT) per-tensor affine fake-quantization with Straight-Through
/// Estimator (`STE`): forward rounds (ties away from zero, without 1-ULP midpoint drift) & clamps
/// to `[qmin, qmax]` entirely on device with zero D2H host syncs; backward passes gradient
/// straight through inside the clamp range and zeroes outside (`clade:DES-545` §2.3 #1,
/// `clade:PLAN-125` PR-1.1).
///
/// For production group-wise (`group_size ∈ {32, 64, 128}`) MLX-affine or symmetric QAT, prefer
/// [`fake_quantize_group_ste`] / [`FusedGroupQatSteFn`].
///
/// # Errors
/// Propagates validation or execution errors.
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
    if !zero_point.is_finite() || qmin > qmax {
        return Err(AutogradError::InvalidGrad(
            "fake_quantize_ste requires finite zero_point and qmin <= qmax".to_owned(),
        ));
    }
    let lo = qmin as f32;
    let hi = qmax as f32;
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype == DType::F32 {
        x.data().clone()
    } else {
        x.data().to_dtype(DType::F32)?
    };
    let dev = x_f32.device();
    let shape = x_f32.shape().clone();

    // Pure on-device exact round-half-away-from-zero:
    // `abs_z = |z|; base = floor(abs_z); frac = abs_z - base; q_abs = base + (frac >= 0.5)`.
    // Splitting `base` and `frac` avoids the IEEE-754 `0.49999997 + 0.5 == 1.0` 1-ULP error and
    // preserves odd integers >= 2^23 where `x + 0.5` rounds to even.
    let z = x_f32.mul_scalar(1.0 / scale)?.add_scalar(zero_point)?;
    let zeros = Tensor::zeros(dev, shape.clone(), DType::F32)?;
    let ones = Tensor::ones(dev, shape.clone(), DType::F32)?;
    let neg_ones = Tensor::full(dev, shape.clone(), -1.0)?;
    let half_t = Tensor::full(dev, shape.clone(), 0.5)?;
    let is_neg = z.lt(&zeros)?;
    let sign = neg_ones.where_cond(&is_neg, &ones)?;
    let abs_z = z.abs()?;
    let base = abs_z.floor()?;
    let frac = abs_z.sub(&base)?;
    let round_up = frac.ge(&half_t)?;
    let q_raw = base.add(&round_up)?.mul(&sign)?;

    let lo_t = Tensor::full(dev, shape.clone(), lo)?;
    let hi_t = Tensor::full(dev, shape, hi)?;
    let in_lo = q_raw.ge(&lo_t)?;
    let in_hi = q_raw.le(&hi_t)?;
    let mask_f32 = in_lo.mul(&in_hi)?;

    let q_clamped = q_raw.clamp(lo, hi)?;
    let out_f32 = q_clamped.add_scalar(-zero_point)?.mul_scalar(scale)?;
    let out = if orig_dtype == DType::F32 {
        out_f32
    } else {
        out_f32.to_dtype(orig_dtype)?
    };
    let mask_t = if orig_dtype == DType::F32 {
        mask_f32
    } else {
        mask_f32.to_dtype(orig_dtype)?
    };

    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        Arc::new(GradNode::new(
            "fake_quantize_ste",
            vec![x.clone()],
            move |g| Ok(vec![Some(g.mul(&Variable::constant(mask_t.clone()))?)]),
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Convenience helper performing GPU-first group-wise STE QAT by loading [`SharedQatOps`] from
/// `x.device().backend()`. For tight training loops, prefer caching `Arc<SharedQatOps<B>>` and
/// calling [`FusedGroupQatSteFn::apply`] directly.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
pub fn fake_quantize_group_ste<B: PrimBackend + TrainBackend>(
    x: &Variable<B>,
    bits: u32,
    group_size: u32,
    scheme: QatScheme,
    clip_grad_outside_range: bool,
) -> Result<Variable<B>> {
    let qat_ops = Arc::new(x.device().backend().load_qat_ops()?);
    FusedGroupQatSteFn::apply(
        qat_ops,
        x,
        bits,
        group_size,
        scheme,
        clip_grad_outside_range,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_core::{SyncAuditGuard, SyncAuditMode};
    use tensa_cpu::CpuContext;
    use tensa_ops::{QatScheme, TrainBackend};
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::FusedGroupQatSteFn;
    use crate::{fake_quantize_ste, variable::Variable};

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    fn verify_autograd_qat_zero_sync<B: PrimBackend + TrainBackend>(
        dev: &Device<B>,
    ) -> TestResult<()> {
        let qat_ops = Arc::new(dev.backend().load_qat_ops()?);
        let data: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.03).collect();
        let x_t = Tensor::from_slice_f32(dev, &data, [2, 64])?;
        let w_scale: Vec<f32> = (0..128).map(|i| 1.0 + (i % 7) as f32 * 0.1).collect();
        let s_t = Tensor::from_slice_f32(dev, &w_scale, [2, 64])?;

        // 1. Group-wise STE QAT forward + backward MUST incur strictly zero D2H syncs.
        let x = Variable::new(x_t.clone(), true);
        let s = Variable::constant(s_t.clone());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let q = FusedGroupQatSteFn::apply(
                Arc::clone(&qat_ops),
                &x,
                4,
                64,
                QatScheme::MlxAffine,
                true,
            )?;
            let loss = q.mul(&s)?.sum_all()?;
            loss.backward()?;
            dev.flush()?;
            audit.assert_zero_syncs()?;
        }
        let g = x.grad().ok_or("group qat missing grad")?.to_vec_f32()?;
        for (a, b) in g.iter().zip(w_scale.iter()) {
            assert!((a - b).abs() < 1e-5, "STE grad mismatch: {a} vs {b}");
        }

        // 2. Per-tensor `fake_quantize_ste` MUST also run 100% on-device with zero D2H syncs and
        //    zero gradients outside `[qmin, qmax]`.
        let x2 = Variable::new(x_t, true);
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let q2 = fake_quantize_ste(&x2, 0.1, 0.0, -7, 7)?;
            let loss2 = q2.mul(&s)?.sum_all()?;
            loss2.backward()?;
            dev.flush()?;
            audit.assert_zero_syncs()?;
        }
        let g2 = x2
            .grad()
            .ok_or("per-tensor qat missing grad")?
            .to_vec_f32()?;
        for (i, (&v, (&gv, &sv))) in data.iter().zip(g2.iter().zip(w_scale.iter())).enumerate() {
            let q_raw = (v / 0.1).round();
            let expected = if (-7.0..=7.0).contains(&q_raw) {
                sv
            } else {
                0.0
            };
            assert!(
                (gv - expected).abs() < 1e-5,
                "per-tensor STE grad mismatch at {i} (v={v}, q_raw={q_raw}): got {gv} vs \
                 {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_should_run_group_and_pertensor_qat_ste_zero_sync_on_cpu() -> TestResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        verify_autograd_qat_zero_sync(&dev)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_run_group_and_pertensor_qat_ste_zero_sync_on_metal() -> TestResult<()> {
        let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        verify_autograd_qat_zero_sync(&dev)
    }
}
