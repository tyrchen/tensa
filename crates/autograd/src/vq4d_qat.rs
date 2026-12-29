//! GPU-first 4D Vector Quantization & Residual Vector Quantization (4D-VQ / 4D-RVQ) STE QAT
//! autograd bridge backed by [`tensa_ops::SharedQatOps`].
//!
//! Differentiable with respect to:
//! - Weight matrix `w` via Straight-Through Estimator (`dW = grad_output`, zero extra launch)
//! - Stage-1 codebook `c1` (`[K1, 4]`) and optional Stage-2 residual codebook `c2` (`[K2, 4]`) via
//!   zero-atomic deterministic [`SharedQatOps::vq4d_ste_bwd_codebook_f32`]
//!
//! Runs 100% on-device with zero host synchronizations across CPU, Apple Metal, and NVIDIA CUDA.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, DType};
use tensa_ops::{SharedQatOps, TrainBackend, Vq4dQatParams, validate_vq4d_qat_params};
use tensa_tensor::{Layout, PrimBackend, Tensor};

use crate::{
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    variable::Variable,
};

fn alloc_vq4d_tensor<B: PrimBackend>(
    device: &tensa_tensor::Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let elem_bytes = dtype.byte_size();
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        device
            .allocator()
            .alloc_zeroed((numel * elem_bytes).max(4), device.placement())?,
    );
    Ok(Tensor::from_storage(
        device.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
    )?)
}

fn dtype_tag(dt: DType) -> u64 {
    match dt {
        DType::BF16 => 1,
        DType::F16 => 2,
        _ => 0,
    }
}

fn tag_dtype(tag: u64) -> DType {
    match tag {
        1 => DType::BF16,
        2 => DType::F16,
        _ => DType::F32,
    }
}

/// Configuration for [`FusedVq4dQatFn`] / [`fake_quantize_vq4d_ste`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vq4dQatConfig {
    /// Per-group absmax scaling width (`0` for per-row scaling, or a non-zero multiple of `4`
    /// dividing the weight column dimension).
    pub group_size: u32,
    /// Pin centroid `0` to `(0, 0, 0, 0)` in forward and zero `dC1[0]` (and `dC2[0]`) in backward.
    pub zero_centroid: bool,
}

/// Fused GPU-first 4D-VQ / 4D-RVQ STE QAT [`CustomFunction`] backed by [`SharedQatOps`].
pub struct FusedVq4dQatFn<B: Backend> {
    qat_ops: Arc<SharedQatOps<B>>,
    config: Vq4dQatConfig,
}

impl<B: Backend> fmt::Debug for FusedVq4dQatFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedVq4dQatFn")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedVq4dQatFn<B> {
    /// Creates a fused 4D-VQ / 4D-RVQ STE QAT op bound to pre-compiled `qat_ops`.
    #[must_use]
    pub const fn new(qat_ops: Arc<SharedQatOps<B>>, config: Vq4dQatConfig) -> Self {
        Self { qat_ops, config }
    }

    /// Applies 4D-VQ (`c2 = None`) or 2-stage 4D-RVQ (`c2 = Some(...)`) STE fake quantization to
    /// `w` (`[rows, cols]`, `cols % 4 == 0`) with zero host synchronizations.
    ///
    /// # Errors
    /// Propagates shape, dtype, or backend errors.
    #[track_caller]
    pub fn apply(
        qat_ops: Arc<SharedQatOps<B>>,
        w: &Variable<B>,
        c1: &Variable<B>,
        c2: Option<&Variable<B>>,
        config: Vq4dQatConfig,
    ) -> Result<Variable<B>> {
        let func = Self::new(qat_ops, config);
        match c2 {
            Some(c2_var) => apply_custom(func, &[w, c1, c2_var]),
            None => apply_custom(func, &[w, c1]),
        }
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedVq4dQatFn<B> {
    fn name(&self) -> &'static str {
        "FusedVq4dQat"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if !(inputs.len() == 2 || inputs.len() == 3) {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedVq4dQat expects 2 (w, c1) or 3 (w, c1, c2) inputs, got {}",
                inputs.len()
            )));
        }
        let w_orig = &inputs[0];
        let c1_orig = &inputs[1];
        if w_orig.rank() != 2 || c1_orig.rank() != 2 || c1_orig.dims()[1] != 4 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedVq4dQat expects w [rows, cols] and c1 [K1, 4], got w={:?}, c1={:?}",
                w_orig.dims(),
                c1_orig.dims()
            )));
        }
        let rows = w_orig.dims()[0];
        let cols = w_orig.dims()[1];
        let k1 = c1_orig.dims()[0];

        let (k2, c2_dtype) = if let Some(c2_orig) = inputs.get(2) {
            if c2_orig.rank() != 2 || c2_orig.dims()[1] != 4 || c2_orig.dims()[0] == 0 {
                return Err(AutogradError::InvalidGrad(format!(
                    "FusedVq4dQat expects c2 [K2, 4] with K2 >= 1, got {:?}",
                    c2_orig.dims()
                )));
            }
            (c2_orig.dims()[0], c2_orig.dtype())
        } else {
            (0, DType::F32)
        };

        let params = Vq4dQatParams {
            rows: rows as u32,
            cols: cols as u32,
            group_size: self.config.group_size,
            k1: k1 as u32,
            k2: k2 as u32,
            zero_centroid: u32::from(self.config.zero_centroid),
            _pad0: 0,
            _pad1: 0,
        };
        let (num_groups, n_vecs) = validate_vq4d_qat_params("FusedVq4dQat", params)?;

        let dev = w_orig.device();
        let w_f32 = if w_orig.dtype() == DType::F32 {
            w_orig.contiguous()?
        } else {
            w_orig.to_dtype(DType::F32)?.contiguous()?
        };
        let c1_f32 = if c1_orig.dtype() == DType::F32 {
            c1_orig.contiguous()?
        } else {
            c1_orig.to_dtype(DType::F32)?.contiguous()?
        };
        let c2_f32 = if let Some(c2_orig) = inputs.get(2) {
            if c2_orig.dtype() == DType::F32 {
                c2_orig.contiguous()?
            } else {
                c2_orig.to_dtype(DType::F32)?.contiguous()?
            }
        } else {
            alloc_vq4d_tensor(dev, &[1, 4], DType::F32)?
        };

        let w_q = alloc_vq4d_tensor(dev, &[rows, cols], DType::F32)?;
        let scales = alloc_vq4d_tensor(dev, &[num_groups.max(1)], DType::F32)?;
        let idx1 = alloc_vq4d_tensor(dev, &[n_vecs.max(1)], DType::U32)?;
        let idx2 = alloc_vq4d_tensor(dev, &[if k2 > 0 { n_vecs.max(1) } else { 1 }], DType::U32)?;

        let qat_ops = Arc::clone(&self.qat_ops);
        dev.enqueue_custom(
            &[&w_f32, &c1_f32, &c2_f32],
            &[&w_q, &scales, &idx1, &idx2],
            move |batch, r, w_views| {
                qat_ops.vq4d_ste_fwd_f32(
                    batch, r[0], r[1], r[2], w_views[0], w_views[1], w_views[2], w_views[3], params,
                )?;
                Ok(())
            },
        )?;

        ctx.save_for_backward(vec![scales, idx1, idx2]);
        ctx.push_u64(rows as u64);
        ctx.push_u64(cols as u64);
        ctx.push_u64(k1 as u64);
        ctx.push_u64(k2 as u64);
        ctx.push_u64(dtype_tag(w_orig.dtype()));
        ctx.push_u64(dtype_tag(c1_orig.dtype()));
        ctx.push_u64(dtype_tag(c2_dtype));

        if w_orig.dtype() == DType::F32 {
            Ok(w_q)
        } else {
            Ok(w_q.to_dtype(w_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        if saved.len() != 3 {
            return Err(AutogradError::InvalidGrad(
                "FusedVq4dQat backward missing saved state".to_owned(),
            ));
        }
        let scales = &saved[0];
        let idx1 = &saved[1];
        let idx2 = &saved[2];
        let meta = ctx.saved_u64();
        let rows = meta[0] as usize;
        let cols = meta[1] as usize;
        let k1 = meta[2] as usize;
        let k2 = meta[3] as usize;
        let w_dtype = tag_dtype(meta[4]);
        let c1_dtype = tag_dtype(meta[5]);
        let c2_dtype = tag_dtype(meta[6]);

        let dy_raw = grad_output.data();
        let dy_f32 = if dy_raw.dtype() == DType::F32 {
            dy_raw.contiguous()?
        } else {
            dy_raw.to_dtype(DType::F32)?.contiguous()?
        };
        let dev = dy_f32.device();
        let dc1_f32 = alloc_vq4d_tensor(dev, &[k1, 4], DType::F32)?;
        let dc2_f32 = alloc_vq4d_tensor(dev, &[k2.max(1), 4], DType::F32)?;

        let params = Vq4dQatParams {
            rows: rows as u32,
            cols: cols as u32,
            group_size: self.config.group_size,
            k1: k1 as u32,
            k2: k2 as u32,
            zero_centroid: u32::from(self.config.zero_centroid),
            _pad0: 0,
            _pad1: 0,
        };
        let qat_ops = Arc::clone(&self.qat_ops);
        dev.enqueue_custom(
            &[&dy_f32, scales, idx1, idx2],
            &[&dc1_f32, &dc2_f32],
            move |batch, r, w_views| {
                qat_ops.vq4d_ste_bwd_codebook_f32(
                    batch, r[0], r[1], r[2], r[3], w_views[0], w_views[1], params,
                )?;
                Ok(())
            },
        )?;

        // Straight-Through Estimator identity for `w`.
        let dw = if grad_output.dtype() == w_dtype {
            grad_output.clone()
        } else {
            grad_output.to_dtype(w_dtype)?
        };
        let dc1 = if c1_dtype == DType::F32 {
            dc1_f32
        } else {
            dc1_f32.to_dtype(c1_dtype)?
        };

        if k2 > 0 {
            let dc2 = if c2_dtype == DType::F32 {
                dc2_f32
            } else {
                dc2_f32.to_dtype(c2_dtype)?
            };
            Ok(vec![
                Some(dw),
                Some(Variable::constant(dc1)),
                Some(Variable::constant(dc2)),
            ])
        } else {
            Ok(vec![Some(dw), Some(Variable::constant(dc1))])
        }
    }
}

/// Convenience helper performing 4D-VQ (`c2 = None`) or 2-stage 4D-RVQ (`c2 = Some(...)`) STE QAT
/// with zero host synchronizations.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[track_caller]
pub fn fake_quantize_vq4d_ste<B: PrimBackend + TrainBackend>(
    w: &Variable<B>,
    c1: &Variable<B>,
    c2: Option<&Variable<B>>,
    config: Vq4dQatConfig,
) -> Result<Variable<B>> {
    let qat_ops = Arc::new(w.device().backend().load_qat_ops()?);
    FusedVq4dQatFn::apply(qat_ops, w, c1, c2, config)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_core::{SyncAuditGuard, SyncAuditMode};
    use tensa_cpu::CpuContext;
    use tensa_ops::TrainBackend;
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::{FusedVq4dQatFn, Vq4dQatConfig};
    use crate::variable::Variable;

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    fn lcg_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn verify_vq4d_gradcheck_and_zero_sync<B: PrimBackend + TrainBackend>(
        dev: &Device<B>,
    ) -> TestResult<()> {
        let qat_ops = Arc::new(dev.backend().load_qat_ops()?);
        let rows = 4;
        let cols = 16;
        let k1 = 5;
        let k2 = 4;
        // Well-separated codebooks (margin >> eps = 1e-3) where every non-zero c1 centroid has
        // max-abs == 1.0 and c2 stays within [-0.2, 0.2], so `wn = w / group_amax` lands right
        // inside each Voronoi cell for both per-row (`group_size=0`) and per-group
        // (`group_size=8`).
        let c1_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, // centroid 0 (pinned when zero_centroid=true)
            1.0, 0.0, 0.0, 0.0, // centroid 1
            0.0, 1.0, 0.0, 0.0, // centroid 2
            0.0, 0.0, 1.0, 0.0, // centroid 3
            0.0, 0.0, 0.0, -1.0, // centroid 4
        ];
        let c2_data: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, // centroid 0 (pinned when zero_centroid=true)
            0.0, 0.18, -0.15, 0.12, // centroid 1
            0.0, -0.18, 0.15, -0.12, // centroid 2
            0.0, 0.12, 0.18, 0.15, // centroid 3
        ];
        let mut w_data = Vec::with_capacity(rows * cols);
        let n_vecs = rows * (cols / 4);
        for v in 0..n_vecs {
            // Ensure at least one vector per 2-vector group (`gs=8`) has max-abs == 1.0.
            let i1 = if v % 4 == 0 { 0 } else { 1 + (v % (k1 - 1)) };
            let i2 = (v / 2) % k2;
            let sc = 0.8 + 0.3 * ((v / 2) % 3) as f32;
            for d in 0..4 {
                w_data.push(sc * (c1_data[i1 * 4 + d] + c2_data[i2 * 4 + d]));
            }
        }
        let dy_weights = lcg_vec(0xABCD_0004, rows * cols, 1.0);
        let dy_var = Variable::constant(Tensor::from_slice_f32(dev, &dy_weights, [rows, cols])?);

        // Also exercise single-stage 4D-VQ (`c2 = None`) with zero host syncs.
        {
            let w_v = Variable::new(Tensor::from_slice_f32(dev, &w_data, [rows, cols])?, true);
            let c1_v = Variable::new(Tensor::from_slice_f32(dev, &c1_data, [k1, 4])?, true);
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let wq = FusedVq4dQatFn::apply(
                Arc::clone(&qat_ops),
                &w_v,
                &c1_v,
                None,
                Vq4dQatConfig {
                    group_size: 0,
                    zero_centroid: true,
                },
            )?;
            let loss = wq.mul(&dy_var)?.sum_all()?;
            loss.backward()?;
            dev.flush()?;
            audit.assert_zero_syncs()?;
            drop(audit);
            let dc1 = c1_v.grad().ok_or("missing 1-stage dC1")?.to_vec_f32()?;
            assert_eq!(&dc1[..4], &[0.0, 0.0, 0.0, 0.0]);
        }

        for &group_size in &[0u32, 8u32] {
            for &zero_centroid in &[false, true] {
                let cfg = Vq4dQatConfig {
                    group_size,
                    zero_centroid,
                };
                let w_var =
                    Variable::new(Tensor::from_slice_f32(dev, &w_data, [rows, cols])?, true);
                let c1_var = Variable::new(Tensor::from_slice_f32(dev, &c1_data, [k1, 4])?, true);
                let c2_var = Variable::new(Tensor::from_slice_f32(dev, &c2_data, [k2, 4])?, true);

                {
                    let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
                    let wq = FusedVq4dQatFn::apply(
                        Arc::clone(&qat_ops),
                        &w_var,
                        &c1_var,
                        Some(&c2_var),
                        cfg,
                    )?;
                    let loss = wq.mul(&dy_var)?.sum_all()?;
                    loss.backward()?;
                    dev.flush()?;
                    audit.assert_zero_syncs()?;
                }

                // 1. STE dW must equal upstream `dy_weights` identically.
                let dw = w_var.grad().ok_or("missing dW")?.to_vec_f32()?;
                for (a, b) in dw.iter().zip(dy_weights.iter()) {
                    assert!((a - b).abs() < 1e-6, "STE dW mismatch: {a} vs {b}");
                }

                // 2. When zero_centroid=true, dC1[0] and dC2[0] must be exactly 0.
                let dc1 = c1_var.grad().ok_or("missing dC1")?.to_vec_f32()?;
                let dc2 = c2_var.grad().ok_or("missing dC2")?.to_vec_f32()?;
                if zero_centroid {
                    assert_eq!(&dc1[..4], &[0.0, 0.0, 0.0, 0.0]);
                    assert_eq!(&dc2[..4], &[0.0, 0.0, 0.0, 0.0]);
                }

                // 3. Finite-difference gradient check on dC1 and dC2 (`eps = 1e-3`).
                let eps = 1e-3_f32;
                let w_const =
                    Variable::constant(Tensor::from_slice_f32(dev, &w_data, [rows, cols])?);
                let c2_const = Variable::constant(Tensor::from_slice_f32(dev, &c2_data, [k2, 4])?);
                let mut max_c1_err = 0.0_f32;
                for i in 0..c1_data.len() {
                    let mut p = c1_data.clone();
                    p[i] += eps;
                    let mut m = c1_data.clone();
                    m[i] -= eps;
                    let lp = FusedVq4dQatFn::apply(
                        Arc::clone(&qat_ops),
                        &w_const,
                        &Variable::constant(Tensor::from_slice_f32(dev, &p, [k1, 4])?),
                        Some(&c2_const),
                        cfg,
                    )?
                    .mul(&dy_var)?
                    .sum_all()?
                    .data()
                    .to_vec_f32()?[0];
                    let lm = FusedVq4dQatFn::apply(
                        Arc::clone(&qat_ops),
                        &w_const,
                        &Variable::constant(Tensor::from_slice_f32(dev, &m, [k1, 4])?),
                        Some(&c2_const),
                        cfg,
                    )?
                    .mul(&dy_var)?
                    .sum_all()?
                    .data()
                    .to_vec_f32()?[0];
                    let num_g = (lp - lm) / (2.0 * eps);
                    max_c1_err = max_c1_err.max((dc1[i] - num_g).abs());
                }
                assert!(
                    max_c1_err < 1e-3,
                    "dC1 gradcheck failed (gs={group_size}, zero_c={zero_centroid}): \
                     max_err={max_c1_err}"
                );

                let c1_const = Variable::constant(Tensor::from_slice_f32(dev, &c1_data, [k1, 4])?);
                let mut max_c2_err = 0.0_f32;
                for i in 0..c2_data.len() {
                    let mut p = c2_data.clone();
                    p[i] += eps;
                    let mut m = c2_data.clone();
                    m[i] -= eps;
                    let lp = FusedVq4dQatFn::apply(
                        Arc::clone(&qat_ops),
                        &w_const,
                        &c1_const,
                        Some(&Variable::constant(Tensor::from_slice_f32(
                            dev,
                            &p,
                            [k2, 4],
                        )?)),
                        cfg,
                    )?
                    .mul(&dy_var)?
                    .sum_all()?
                    .data()
                    .to_vec_f32()?[0];
                    let lm = FusedVq4dQatFn::apply(
                        Arc::clone(&qat_ops),
                        &w_const,
                        &c1_const,
                        Some(&Variable::constant(Tensor::from_slice_f32(
                            dev,
                            &m,
                            [k2, 4],
                        )?)),
                        cfg,
                    )?
                    .mul(&dy_var)?
                    .sum_all()?
                    .data()
                    .to_vec_f32()?[0];
                    let num_g = (lp - lm) / (2.0 * eps);
                    max_c2_err = max_c2_err.max((dc2[i] - num_g).abs());
                }
                assert!(
                    max_c2_err < 1e-3,
                    "dC2 gradcheck failed (gs={group_size}, zero_c={zero_centroid}): \
                     max_err={max_c2_err}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_pass_vq4d_ste_gradcheck_and_zero_sync_on_cpu() -> TestResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        verify_vq4d_gradcheck_and_zero_sync(&dev)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_pass_vq4d_ste_gradcheck_and_zero_sync_on_metal() -> TestResult<()> {
        let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        verify_vq4d_gradcheck_and_zero_sync(&dev)
    }
}
