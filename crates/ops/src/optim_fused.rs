//! Zero-sync device-side fused gradient norm/inf check, gradient clipping, and guarded FP32/Q8
//! AdamW kernels (`clade:DES-545` §2.3 #6, `clade:PLAN-125` PR-1.2).
//!
//! Eliminates all per-parameter `.item_f32()` / `to_vec_f32()` host round-trips during gradient
//! norm computation, FP16 overflow detection, gradient clipping, and 8-bit quantized AdamW
//! updates across CPU, Apple Metal, and NVIDIA CUDA.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Block size (elements per FP32 absmax scale) for device-resident 8-bit AdamW states
/// (`~3.94x` optimizer state memory compression matching `Q8State` / `Q8SqrtState`).
pub const OPTIM_Q8_BLOCK_SIZE: usize = 256;

/// `#[repr(C)]` parameters for [`SharedOptimFusedOps::grad_norm_sq_and_inf_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimNormParams {
    /// Element count of the gradient buffer.
    pub count: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedOptimFusedOps::finalize_clip_and_guard_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimGuardParams {
    /// Maximum global L2 norm (`<= 0.0` disables clipping while still propagating `found_inf`).
    pub max_norm: f32,
    /// Reciprocal loss scale (`1.0 / grad_scaler_scale`; `1.0` when FP16 loss scaling is off).
    pub loss_inv_scale: f32,
    /// Clipping denominator epsilon (standard: `1e-6`).
    pub eps: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for [`SharedOptimFusedOps::scale_grad_guarded_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimScaleParams {
    /// Element count of the gradient buffer.
    pub count: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedOptimFusedOps::advance_adamw_step_guarded_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimStepParams {
    /// First-moment decay `beta1`.
    pub beta1: f32,
    /// Second-moment decay `beta2`.
    pub beta2: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for [`SharedOptimFusedOps::adamw_fp32_guarded_f32`] and
/// [`SharedOptimFusedOps::adamw_q8_guarded_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimAdamWGuardedParams {
    /// Scalar element count.
    pub count: u32,
    /// Learning rate.
    pub lr: f32,
    /// First-moment decay `beta1`.
    pub beta1: f32,
    /// Second-moment decay `beta2`.
    pub beta2: f32,
    /// AdamW denominator `eps`.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Reciprocal bias correction `1 / (1 - beta1^t)`.
    pub bc1_inv: f32,
    /// Reciprocal bias correction `1 / (1 - beta2^t)`.
    pub bc2_inv: f32,
    /// Non-zero to read `[clip_coef_bits, skip_step]` from `ctrl` buffer.
    pub use_ctrl: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

fn check_view_bytes<B: Backend>(
    kernel: &'static str,
    name: &'static str,
    view: &B::View<'_>,
    min_bytes: usize,
) -> Result<()> {
    if view.len_bytes() < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "{name} buffer too small ({} < {min_bytes} bytes)",
                view.len_bytes()
            ),
        });
    }
    Ok(())
}

/// Pre-compiled backend-neutral zero-sync gradient norm/clip & guarded FP32/Q8 AdamW kernels.
pub struct SharedOptimFusedOps<B: Backend> {
    is_cuda: bool,
    grad_norm_sq_and_inf_f32: B::Kernel,
    finalize_clip_and_guard_f32: B::Kernel,
    scale_grad_guarded_f32: B::Kernel,
    advance_adamw_step_guarded_f32: B::Kernel,
    adamw_fp32_guarded_f32: B::Kernel,
    adamw_q8_guarded_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedOptimFusedOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedOptimFusedOps")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedOptimFusedOps<B> {
    /// Resolves all fused zero-sync optimizer kernels from `library`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Resolves all fused zero-sync optimizer kernels with backend-specific geometry (`is_cuda`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any kernel symbol is missing.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            grad_norm_sq_and_inf_f32: library.kernel("grad_norm_sq_and_inf_f32")?,
            finalize_clip_and_guard_f32: library.kernel("finalize_clip_and_guard_f32")?,
            scale_grad_guarded_f32: library.kernel("scale_grad_guarded_f32")?,
            advance_adamw_step_guarded_f32: library.kernel("advance_adamw_step_guarded_f32")?,
            adamw_fp32_guarded_f32: library.kernel("adamw_fp32_guarded_f32")?,
            adamw_q8_guarded_f32: library.kernel("adamw_q8_guarded_f32")?,
        })
    }

    /// Accumulates `sum(g^2)` into `stats[0]` (`f32` bits) and sets `stats[1] = 1` if any gradient
    /// element is non-finite (`NaN`/`Inf`). Caller must zero-initialize `stats` (`>= 8` bytes)
    /// once before accumulating across a parameter list.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on buffer bounds or count overflow.
    pub fn grad_norm_sq_and_inf_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        grad: B::View<'_>,
        stats: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let grad_bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "grad_norm_sq_and_inf_f32",
                reason: "grad byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("grad_norm_sq_and_inf_f32", "grad", &grad, grad_bytes)?;
        check_view_bytes::<B>("grad_norm_sq_and_inf_f32", "stats", &stats, 8)?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "grad_norm_sq_and_inf_f32",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = OptimNormParams {
            count: count_u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let blocks = if self.is_cuda {
            count.div_ceil(4096).clamp(1, 64)
        } else {
            count.div_ceil(1024).clamp(1, 512)
        };
        enc.set_kernel(&self.grad_norm_sq_and_inf_f32)?;
        enc.set_buffer(0, grad)?;
        enc.set_buffer(1, stats)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// Converts accumulated `stats: [norm_sq_bits, found_inf]` into device control block
    /// `ctrl: [clip_coef_bits, skip_step]` entirely on device (zero D2H syncs).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `stats` or `ctrl` is `< 8` bytes.
    pub fn finalize_clip_and_guard_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        stats: B::View<'_>,
        ctrl: B::View<'_>,
        max_norm: f32,
        loss_inv_scale: f32,
        eps: f32,
    ) -> Result<()> {
        check_view_bytes::<B>("finalize_clip_and_guard_f32", "stats", &stats, 8)?;
        check_view_bytes::<B>("finalize_clip_and_guard_f32", "ctrl", &ctrl, 8)?;
        let params = OptimGuardParams {
            max_norm,
            loss_inv_scale,
            eps,
            _pad0: 0,
        };
        enc.set_kernel(&self.finalize_clip_and_guard_f32)?;
        enc.set_buffer(0, stats)?;
        enc.set_buffer(1, ctrl)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (1, 1, 1))
    }

    /// Scales `grad` in-place by `ctrl[0]` (`clip_coef`) unless `ctrl[1] != 0` (`skip_step`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on buffer bounds or count overflow.
    pub fn scale_grad_guarded_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        grad: B::View<'_>,
        ctrl: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let grad_bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "scale_grad_guarded_f32",
                reason: "grad byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("scale_grad_guarded_f32", "grad", &grad, grad_bytes)?;
        check_view_bytes::<B>("scale_grad_guarded_f32", "ctrl", &ctrl, 8)?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "scale_grad_guarded_f32",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = OptimScaleParams {
            count: count_u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.scale_grad_guarded_f32)?;
        enc.set_buffer(0, grad)?;
        enc.set_buffer(1, ctrl)?;
        enc.set_bytes(2, &params)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Conditionally advances `step_buf[0]` by 1 on device when `ctrl[1] == 0` (no overflow) and
    /// writes reciprocal bias corrections `[bc1_inv_bits, bc2_inv_bits]` into `ctrl[2..4]`.
    ///
    /// Keeps `step_count` and bias corrections exact across skipped overflow steps with zero D2H
    /// host synchronizations.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `ctrl < 16` bytes or `step_buf < 4` bytes.
    pub fn advance_adamw_step_guarded_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ctrl: B::View<'_>,
        step_buf: B::View<'_>,
        beta1: f32,
        beta2: f32,
    ) -> Result<()> {
        check_view_bytes::<B>("advance_adamw_step_guarded_f32", "ctrl", &ctrl, 16)?;
        check_view_bytes::<B>("advance_adamw_step_guarded_f32", "step_buf", &step_buf, 4)?;
        let params = OptimStepParams {
            beta1,
            beta2,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.advance_adamw_step_guarded_f32)?;
        enc.set_buffer(0, ctrl)?;
        enc.set_buffer(1, step_buf)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (1, 1, 1))
    }

    /// Encodes device-guarded FP32 AdamW update reading optional `[clip_coef, skip_step]` from
    /// `ctrl` (`use_ctrl = 1` reads `ctrl[0..2]`; `use_ctrl = 2` also reads device bias
    /// corrections from `ctrl[2..4]`; `use_ctrl = 3` additionally reads device-resident `base_lr`
    /// from `ctrl[4]` and applies `eff_lr = base_lr * params.lr` for CUDA Graph replay across
    /// dynamic LR schedules).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on buffer bounds or parameter overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_fp32_guarded_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        param: B::View<'_>,
        grad: B::View<'_>,
        m: B::View<'_>,
        v: B::View<'_>,
        ctrl: B::View<'_>,
        params: &OptimAdamWGuardedParams,
    ) -> Result<()> {
        let count = params.count as usize;
        if count == 0 {
            return Ok(());
        }
        let bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "adamw_fp32_guarded_f32",
                reason: "byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("adamw_fp32_guarded_f32", "param", &param, bytes)?;
        check_view_bytes::<B>("adamw_fp32_guarded_f32", "grad", &grad, bytes)?;
        check_view_bytes::<B>("adamw_fp32_guarded_f32", "m", &m, bytes)?;
        check_view_bytes::<B>("adamw_fp32_guarded_f32", "v", &v, bytes)?;
        if params.use_ctrl != 0 {
            let min_ctrl = if params.use_ctrl >= 3 {
                20
            } else if params.use_ctrl == 2 {
                16
            } else {
                8
            };
            check_view_bytes::<B>("adamw_fp32_guarded_f32", "ctrl", &ctrl, min_ctrl)?;
        }
        enc.set_kernel(&self.adamw_fp32_guarded_f32)?;
        enc.set_buffer(0, param)?;
        enc.set_buffer(1, grad)?;
        enc.set_buffer(2, m)?;
        enc.set_buffer(3, v)?;
        enc.set_buffer(4, ctrl)?;
        enc.set_bytes(5, params)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Encodes device-resident 8-bit blockwise AdamW update (`BLOCK = 256`, `i8` `m` + `u8`
    /// `sqrt(v)` + FP32 block scales) with optional device `ctrl` clipping & overflow guard.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on buffer bounds or parameter overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_q8_guarded_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        param: B::View<'_>,
        grad: B::View<'_>,
        m_q: B::View<'_>,
        m_scales: B::View<'_>,
        v_sqrt_q: B::View<'_>,
        v_scales: B::View<'_>,
        ctrl: B::View<'_>,
        params: &OptimAdamWGuardedParams,
    ) -> Result<()> {
        let count = params.count as usize;
        if count == 0 {
            return Ok(());
        }
        let n_blocks = count.div_ceil(OPTIM_Q8_BLOCK_SIZE);
        let f32_bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "adamw_q8_guarded_f32",
                reason: "f32 byte length overflow".to_owned(),
            })?;
        let scale_bytes = n_blocks
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "adamw_q8_guarded_f32",
                reason: "scale byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("adamw_q8_guarded_f32", "param", &param, f32_bytes)?;
        check_view_bytes::<B>("adamw_q8_guarded_f32", "grad", &grad, f32_bytes)?;
        check_view_bytes::<B>("adamw_q8_guarded_f32", "m_q", &m_q, count)?;
        check_view_bytes::<B>("adamw_q8_guarded_f32", "m_scales", &m_scales, scale_bytes)?;
        check_view_bytes::<B>("adamw_q8_guarded_f32", "v_sqrt_q", &v_sqrt_q, count)?;
        check_view_bytes::<B>("adamw_q8_guarded_f32", "v_scales", &v_scales, scale_bytes)?;
        if params.use_ctrl != 0 {
            let min_ctrl = if params.use_ctrl >= 3 {
                20
            } else if params.use_ctrl == 2 {
                16
            } else {
                8
            };
            check_view_bytes::<B>("adamw_q8_guarded_f32", "ctrl", &ctrl, min_ctrl)?;
        }
        enc.set_kernel(&self.adamw_q8_guarded_f32)?;
        enc.set_buffer(0, param)?;
        enc.set_buffer(1, grad)?;
        enc.set_buffer(2, m_q)?;
        enc.set_buffer(3, m_scales)?;
        enc.set_buffer(4, v_sqrt_q)?;
        enc.set_buffer(5, v_scales)?;
        enc.set_buffer(6, ctrl)?;
        enc.set_bytes(7, params)?;
        enc.dispatch_threadgroups((n_blocks, 1, 1), (OPTIM_Q8_BLOCK_SIZE, 1, 1))
    }
}
