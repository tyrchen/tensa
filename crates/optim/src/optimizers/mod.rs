//! First-class Optimizers with Parameter Groups (`AdamW` FP32/GPU-Q8, `Sgd`, `Muon`, `Adafactor`,
//! `Lion`, `RmsProp`, `Lbfgs`, `Ema`, `HybridOptimizer`) (`clade:DES-497`, `clade:DES-504`,
//! `clade:DES-545` §4.3).
#![forbid(unsafe_code)]

mod adamw;
mod hybrid;
mod lbfgs_ema;
mod muon_adafactor;
mod sgd_lion_rmsprop;

use std::sync::Arc;

pub use adamw::AdamW;
pub use hybrid::HybridOptimizer;
pub use lbfgs_ema::{Ema, Lbfgs};
pub use muon_adafactor::{Adafactor, Muon};
pub use sgd_lion_rmsprop::{Lion, RmsProp, Sgd};
use tensa_core::{CommandList, DType, DeviceBuffer};
use tensa_nn::{Parameter, StateDict};
use tensa_ops::SharedOptimFusedOps;
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::error::{OptimError, Result};

/// One parameter group sharing a learning rate, relative LR multiplier, and weight decay policy
/// (e.g., 0 weight decay on 1D norms/biases, non-zero weight decay on 2D+ matrices, or higher
/// `lr_scale` on LoRA-B / DUS / projector layers).
#[derive(Debug, Clone)]
pub struct ParamGroup<B: PrimBackend> {
    /// Parameters managed by this group.
    pub params: Vec<Parameter<B>>,
    /// Effective learning rate for this group (`base_lr * lr_scale`).
    pub lr: f32,
    /// Unscaled base learning rate preserved across `lr_scale == 0.0` freeze/unfreeze cycles.
    base_lr: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Per-group learning rate multiplier preserved across [`Optimizer::set_lr`] scheduler calls
    /// (`clade:DES-545` §4.3). Defaults to `1.0`.
    pub lr_scale: f32,
}

impl<B: PrimBackend> ParamGroup<B> {
    /// Creates a parameter group with explicit `lr`, `weight_decay`, and `lr_scale = 1.0`.
    #[must_use]
    pub fn new(params: Vec<Parameter<B>>, lr: f32, weight_decay: f32) -> Self {
        Self {
            params,
            lr,
            base_lr: lr,
            weight_decay,
            lr_scale: 1.0,
        }
    }

    /// Creates a parameter group using validated strongly-typed [`tensa_core::LearningRate`] and
    /// [`tensa_core::WeightDecay`] domain primitives (`clade:DES-504`).
    #[must_use]
    pub fn from_typed(
        params: Vec<Parameter<B>>,
        lr: tensa_core::LearningRate,
        weight_decay: tensa_core::WeightDecay,
    ) -> Self {
        let lr_val = lr.get();
        Self {
            params,
            lr: lr_val,
            base_lr: lr_val,
            weight_decay: weight_decay.get(),
            lr_scale: 1.0,
        }
    }

    /// Sets the relative learning-rate multiplier `lr_scale` preserved across `set_lr(base_lr)`
    /// calls, immediately recomputing `self.lr = self.base_lr * lr_scale`. Non-finite or negative
    /// values are clamped to `0.0`.
    #[must_use]
    pub fn with_lr_scale(mut self, lr_scale: f32) -> Self {
        let clamped = if lr_scale.is_finite() && lr_scale >= 0.0 {
            lr_scale
        } else {
            0.0
        };
        self.lr_scale = clamped;
        self.lr = self.base_lr * clamped;
        self
    }

    /// Updates `self.base_lr = base_lr` and effective `self.lr = base_lr * self.lr_scale`.
    #[inline]
    pub fn apply_base_lr(&mut self, base_lr: f32) {
        self.base_lr = base_lr;
        self.lr = base_lr * self.lr_scale;
    }

    /// Splits a flat parameter list into standard decay (rank >= 2) and no-decay (rank <= 1)
    /// groups matching PyTorch / HuggingFace LLM best practices.
    #[must_use]
    pub fn split_decay_groups(params: Vec<Parameter<B>>, lr: f32, weight_decay: f32) -> Vec<Self> {
        let mut decay = Vec::new();
        let mut no_decay = Vec::new();
        for p in params {
            if p.shape().rank() >= 2 {
                decay.push(p);
            } else {
                no_decay.push(p);
            }
        }
        let mut groups = Vec::new();
        if !decay.is_empty() {
            groups.push(Self::new(decay, lr, weight_decay));
        }
        if !no_decay.is_empty() {
            groups.push(Self::new(no_decay, lr, 0.0));
        }
        groups
    }
}

/// Shared helper updating `groups[idx].lr_scale` and recomputing its effective `lr`.
pub(crate) fn update_group_lr_scale<B: PrimBackend>(
    groups: &mut [ParamGroup<B>],
    group_idx: usize,
    scale: f32,
) -> Result<()> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(OptimError::InvalidConfig(format!(
            "group lr_scale must be finite and >= 0.0, got {scale}"
        )));
    }
    let group_len = groups.len();
    let group = groups.get_mut(group_idx).ok_or_else(|| {
        OptimError::InvalidConfig(format!(
            "group_idx {group_idx} out of bounds for {group_len} parameter group(s)"
        ))
    })?;
    group.lr_scale = scale;
    group.lr = group.base_lr * scale;
    Ok(())
}

/// Validates that a loaded optimizer state tensor matches expected `dtype` and `dims` before
/// copying it into optimizer internal state.
pub(crate) fn validate_state_tensor<B: PrimBackend>(
    key: &str,
    tensor: &Tensor<B>,
    expected_dtype: DType,
    expected_dims: &[usize],
) -> Result<()> {
    if tensor.dtype() != expected_dtype {
        return Err(OptimError::InvalidConfig(format!(
            "optimizer state '{key}' dtype mismatch: expected {expected_dtype:?}, got {:?}",
            tensor.dtype()
        )));
    }
    if tensor.dims() != expected_dims {
        return Err(OptimError::InvalidConfig(format!(
            "optimizer state '{key}' shape mismatch: expected {expected_dims:?}, got {:?}",
            tensor.dims()
        )));
    }
    Ok(())
}

/// Helper returning the first device found across `groups`, if any parameter exists.
pub(crate) fn first_group_device<B: PrimBackend>(groups: &[ParamGroup<B>]) -> Option<Device<B>> {
    groups
        .iter()
        .flat_map(|g| g.params.iter())
        .next()
        .map(|p| p.data().device().clone())
}

/// Allocates a zero-initialized contiguous device tensor of arbitrary [`DType`] (including `I8`,
/// `U8`, `U32`, `F32`) directly from the device's caching allocator.
pub(crate) fn alloc_zero_raw_tensor<B: PrimBackend>(
    dev: &Device<B>,
    dims: Vec<usize>,
    dtype: DType,
) -> Result<Tensor<B>> {
    let numel: usize = dims.iter().product();
    let bytes = numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
        OptimError::InvalidConfig(format!("tensor byte size overflow for {dims:?} {dtype:?}"))
    })?;
    let pb = Arc::new(dev.allocator().alloc_zeroed(bytes, dev.placement())?);
    Ok(Tensor::from_storage(
        dev.clone(),
        pb,
        Layout::contiguous(dims),
        dtype,
    )?)
}

/// Encodes a `u64` step counter into a 1-element `I64` tensor for Safetensors-compatible
/// `state_dict` persistence (`clade:DES-545` §4.3).
pub(crate) fn encode_step_tensor<B: PrimBackend>(dev: &Device<B>, step: u64) -> Result<Tensor<B>> {
    let mut pb = dev.allocator().alloc_zeroed(8, dev.placement())?;
    let val = i64::try_from(step).unwrap_or(i64::MAX);
    let raw = val.to_ne_bytes();
    dev.backend()
        .write_device_bytes_at(pb.buffer_mut(), 0, &raw)?;
    Ok(Tensor::from_storage(
        dev.clone(),
        Arc::new(pb),
        Layout::contiguous(vec![1]),
        DType::I64,
    )?)
}

/// Decodes a `u64` step counter persisted by [`encode_step_tensor`].
pub(crate) fn decode_step_tensor<B: PrimBackend>(t: &Tensor<B>) -> Result<u64> {
    if t.dtype() != DType::I64 || t.numel() != 1 {
        return Err(OptimError::InvalidConfig(format!(
            "optimizer step tensor must be 1-element I64, got {:?} {:?}",
            t.dtype(),
            t.dims()
        )));
    }
    let mut raw = [0u8; 8];
    t.device()
        .backend()
        .read_device_bytes_at(t.storage().buffer(), 0, &mut raw)?;
    let v = i64::from_ne_bytes(raw);
    u64::try_from(v).map_err(|_| {
        OptimError::InvalidConfig(format!(
            "negative optimizer step counter in state_dict: {v}"
        ))
    })
}

/// Common optimizer interface mirroring `torch.optim.Optimizer`.
pub trait Optimizer<B: PrimBackend> {
    /// Applies one parameter update step from accumulated `.grad()` tensors.
    ///
    /// # Errors
    /// Propagates device execution errors.
    fn step(&mut self) -> Result<()>;

    /// Clears gradients across all managed parameter groups.
    fn zero_grad(&self);

    /// Updates base learning rate across all parameter groups while preserving each group's
    /// `lr_scale` multiplier (`group.lr = base_lr * group.lr_scale`, `clade:DES-545` §4.3).
    fn set_lr(&mut self, lr: f32);

    /// Returns the primary effective learning rate (group 0).
    #[must_use]
    fn lr(&self) -> f32;

    /// Updates the relative learning-rate multiplier for parameter group `group_idx`.
    ///
    /// # Errors
    /// Returns [`OptimError::InvalidConfig`] on invalid `scale` or out-of-range `group_idx`.
    fn set_group_lr_scale(&mut self, group_idx: usize, scale: f32) -> Result<()> {
        let _ = (group_idx, scale);
        Err(OptimError::InvalidConfig(
            "optimizer does not expose parameter groups".to_owned(),
        ))
    }

    /// Exports all internal optimizer state tensors (moments, buffers, step counters) into a
    /// Safetensors-compatible [`StateDict`] for lossless checkpoint resume (`clade:DES-545` §4.3).
    ///
    /// # Errors
    /// Propagates device copy errors.
    fn state_dict(&self) -> Result<StateDict<B>> {
        Ok(StateDict::new())
    }

    /// Restores internal optimizer state from a previously exported [`StateDict`].
    ///
    /// # Errors
    /// Returns [`OptimError::InvalidConfig`] on missing/mismatched shapes or dtypes.
    fn load_state_dict(&mut self, state: &StateDict<B>) -> Result<()> {
        let _ = state;
        Ok(())
    }
}

/// Computes a 4-element `U32` device control tensor (`[clip_coef_bits, skip_step, 0, 0]`) from
/// global L2 gradient norm + `NaN`/`Inf` detection **without** mutating gradients in-place
/// (`clade:DES-545` §2.3 #6).
///
/// Pass the returned control tensor directly to [`AdamW::step_with_guard`] so gradient clipping
/// and parameter update fuse into a single memory pass with strictly **zero** D2H host syncs.
///
/// # Errors
/// Propagates kernel launch or allocation errors.
pub fn compute_grad_clip_guard<B: PrimBackend>(
    ops: &SharedOptimFusedOps<B>,
    params: &[Parameter<B>],
    max_norm: f32,
    loss_inv_scale: f32,
) -> Result<Tensor<B>> {
    let Some(first) = params.iter().find_map(|p| p.grad()) else {
        let Some(p0) = params.first() else {
            return Err(OptimError::InvalidConfig(
                "compute_grad_clip_guard requires at least one parameter".to_owned(),
            ));
        };
        let p0_data = p0.data();
        let dev = p0_data.device();
        let mut pb = dev.allocator().alloc_zeroed(16, dev.placement())?;
        let mut raw = [0u8; 16];
        raw[0..4].copy_from_slice(&loss_inv_scale.to_bits().to_ne_bytes());
        dev.backend()
            .write_device_bytes_at(pb.buffer_mut(), 0, &raw)?;
        return Ok(Tensor::from_storage(
            dev.clone(),
            Arc::new(pb),
            Layout::contiguous(vec![4]),
            DType::U32,
        )?);
    };
    let dev = first.device().clone();
    let stats = alloc_zero_raw_tensor(&dev, vec![2], DType::U32)?;
    let ctrl = alloc_zero_raw_tensor(&dev, vec![4], DType::U32)?;

    let mut prepared: Vec<Tensor<B>> = Vec::new();
    for p in params {
        let Some(g) = p.grad() else {
            continue;
        };
        let g_f32 = if g.dtype() == DType::F32 {
            g.contiguous()?
        } else {
            g.to_dtype(DType::F32)?.contiguous()?
        };
        prepared.push(g_f32);
    }

    dev.flush()?;
    let backend = dev.backend();
    let mut batch = backend.begin_concurrent_batch(false)?;
    for g_f32 in &prepared {
        ops.grad_norm_sq_and_inf_f32(
            &mut batch,
            g_f32.storage().buffer().view(),
            stats.storage().buffer().view(),
            g_f32.numel(),
        )?;
    }
    batch.barrier()?;
    ops.finalize_clip_and_guard_f32(
        &mut batch,
        stats.storage().buffer().view(),
        ctrl.storage().buffer().view(),
        max_norm,
        loss_inv_scale,
        1e-6,
    )?;
    batch.commit_and_wait()?;
    Ok(ctrl)
}

/// Zero-sync device-side global L2 gradient clipping (`clade:DES-545` §2.3 #6, `clade:PLAN-125`
/// PR-1.2).
///
/// Accumulates global gradient norm squared + non-finite flag on device, scales gradients
/// in-place, and returns a 4-element `U32` control tensor whose `ctrl[0]` is reset to `1.0` after
/// scaling while `ctrl[1]` preserves `skip_step` (preventing accidental double-clipping if the
/// returned control tensor is passed to [`AdamW::step_with_guard`]).
///
/// For maximum HBM bandwidth with [`AdamW`], prefer [`compute_grad_clip_guard`] +
/// [`AdamW::step_with_guard`] to fuse clipping directly into the optimizer pass without an extra
/// gradient read/write sweep.
///
/// # Errors
/// Propagates kernel launch or allocation errors.
pub fn clip_grad_norm_device<B: PrimBackend>(
    ops: &SharedOptimFusedOps<B>,
    params: &[Parameter<B>],
    max_norm: f32,
) -> Result<Tensor<B>> {
    let Some(first) = params.iter().find_map(|p| p.grad()) else {
        let Some(p0) = params.first() else {
            return Err(OptimError::InvalidConfig(
                "clip_grad_norm_device requires at least one parameter".to_owned(),
            ));
        };
        let p0_data = p0.data();
        let dev = p0_data.device();
        let mut pb = dev.allocator().alloc_zeroed(16, dev.placement())?;
        let mut raw = [0u8; 16];
        raw[0..4].copy_from_slice(&1.0_f32.to_bits().to_ne_bytes());
        dev.backend()
            .write_device_bytes_at(pb.buffer_mut(), 0, &raw)?;
        return Ok(Tensor::from_storage(
            dev.clone(),
            Arc::new(pb),
            Layout::contiguous(vec![4]),
            DType::U32,
        )?);
    };
    let dev = first.device().clone();
    let stats = alloc_zero_raw_tensor(&dev, vec![2], DType::U32)?;
    let ctrl = alloc_zero_raw_tensor(&dev, vec![4], DType::U32)?;

    let mut prepared: Vec<(usize, Tensor<B>, DType)> = Vec::new();
    for (idx, p) in params.iter().enumerate() {
        let Some(g) = p.grad() else {
            continue;
        };
        let orig_dtype = g.dtype();
        let g_f32 = if orig_dtype == DType::F32 {
            if g.storage_external_strong_count() > 2 {
                g.deep_copy()?
            } else {
                g.contiguous()?
            }
        } else {
            g.to_dtype(DType::F32)?.contiguous()?
        };
        prepared.push((idx, g_f32, orig_dtype));
    }

    dev.flush()?;
    let backend = dev.backend();
    let mut batch = backend.begin_concurrent_batch(false)?;
    for (_, g_f32, _) in &prepared {
        ops.grad_norm_sq_and_inf_f32(
            &mut batch,
            g_f32.storage().buffer().view(),
            stats.storage().buffer().view(),
            g_f32.numel(),
        )?;
    }
    batch.barrier()?;
    ops.finalize_clip_and_guard_f32(
        &mut batch,
        stats.storage().buffer().view(),
        ctrl.storage().buffer().view(),
        max_norm,
        1.0,
        1e-6,
    )?;
    batch.barrier()?;
    for (_, g_f32, _) in &prepared {
        ops.scale_grad_guarded_f32(
            &mut batch,
            g_f32.storage().buffer().view(),
            ctrl.storage().buffer().view(),
            g_f32.numel(),
        )?;
    }
    // Reset `ctrl[0]` to `1.0` while preserving `ctrl[1]` (`skip_step`) on device so downstream
    // `AdamW::step_with_guard(&ctrl)` never applies `clip_coef` a second time.
    batch.barrier()?;
    ops.finalize_clip_and_guard_f32(
        &mut batch,
        stats.storage().buffer().view(),
        ctrl.storage().buffer().view(),
        -1.0,
        1.0,
        1e-6,
    )?;
    batch.commit_and_wait()?;

    for (idx, g_f32, orig_dtype) in prepared {
        let final_g = if orig_dtype == DType::F32 {
            g_f32
        } else {
            g_f32.to_dtype(orig_dtype)?
        };
        params[idx].var().set_grad(Some(final_g));
    }
    Ok(ctrl)
}

/// Clips global L2 gradient norm across `params` in-place (on each parameter's accumulated grad),
/// returning the pre-clip global L2 norm.
///
/// Uses a single fused device-side reduction across all parameters followed by a single 8-byte
/// readback (reducing D2H syncs from `O(P)` to `1`). For strictly zero-D2H training steps, use
/// [`compute_grad_clip_guard`] or [`clip_grad_norm_device`].
///
/// # Errors
/// Propagates device execution errors.
pub fn clip_grad_norm<B: PrimBackend>(params: &[Parameter<B>], max_norm: f32) -> Result<f32> {
    let Some(first) = params.iter().find_map(|p| p.grad()) else {
        return Ok(0.0);
    };
    let dev = first.device().clone();
    let ops = dev.backend().load_optim_fused_ops()?;
    let stats = alloc_zero_raw_tensor(&dev, vec![2], DType::U32)?;
    let ctrl = alloc_zero_raw_tensor(&dev, vec![4], DType::U32)?;

    let mut prepared: Vec<(usize, Tensor<B>, DType)> = Vec::new();
    for (idx, p) in params.iter().enumerate() {
        let Some(g) = p.grad() else {
            continue;
        };
        let orig_dtype = g.dtype();
        let g_f32 = if orig_dtype == DType::F32 {
            if g.storage_external_strong_count() > 2 {
                g.deep_copy()?
            } else {
                g.contiguous()?
            }
        } else {
            g.to_dtype(DType::F32)?.contiguous()?
        };
        prepared.push((idx, g_f32, orig_dtype));
    }

    dev.flush()?;
    let backend = dev.backend();
    let mut batch = backend.begin_concurrent_batch(false)?;
    for (_, g_f32, _) in &prepared {
        ops.grad_norm_sq_and_inf_f32(
            &mut batch,
            g_f32.storage().buffer().view(),
            stats.storage().buffer().view(),
            g_f32.numel(),
        )?;
    }
    batch.barrier()?;
    if max_norm == 0.0 {
        batch.commit_and_wait()?;
        let mut raw = [0u8; 8];
        backend.read_device_bytes_at(stats.storage().buffer(), 0, &mut raw)?;
        let norm_sq = f32::from_bits(u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]));
        let flags = u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if (flags & 2) != 0 || norm_sq.is_nan() {
            return Ok(f32::NAN);
        }
        if (flags & 1) != 0 || !norm_sq.is_finite() {
            return Ok(f32::INFINITY);
        }
        for (idx, g_f32, orig_dtype) in prepared {
            let zero_g = Tensor::zeros(&dev, g_f32.shape().clone(), orig_dtype)?;
            params[idx].var().set_grad(Some(zero_g));
        }
        return Ok(norm_sq.sqrt());
    }
    ops.finalize_clip_and_guard_f32(
        &mut batch,
        stats.storage().buffer().view(),
        ctrl.storage().buffer().view(),
        max_norm,
        1.0,
        1e-6,
    )?;
    batch.barrier()?;
    for (_, g_f32, _) in &prepared {
        ops.scale_grad_guarded_f32(
            &mut batch,
            g_f32.storage().buffer().view(),
            ctrl.storage().buffer().view(),
            g_f32.numel(),
        )?;
    }
    batch.commit_and_wait()?;

    for (idx, g_f32, orig_dtype) in prepared {
        let final_g = if orig_dtype == DType::F32 {
            g_f32
        } else {
            g_f32.to_dtype(orig_dtype)?
        };
        params[idx].var().set_grad(Some(final_g));
    }

    let mut raw = [0u8; 8];
    backend.read_device_bytes_at(stats.storage().buffer(), 0, &mut raw)?;
    let norm_sq = f32::from_bits(u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]));
    let flags = u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if (flags & 2) != 0 || norm_sq.is_nan() {
        return Ok(f32::NAN);
    }
    if (flags & 1) != 0 || !norm_sq.is_finite() {
        return Ok(f32::INFINITY);
    }
    Ok(norm_sq.sqrt())
}
