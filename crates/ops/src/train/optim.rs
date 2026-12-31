//! Readout cross-entropy backward, AdamW (FP32 / Q8 / multi-tensor), and gradient norm dispatchers.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use super::{
    ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, ReadoutCeBwdParams, ReadoutLossMode, SharedTrainOps,
};

impl<B: Backend> SharedTrainOps<B> {
    /// Encodes fused softcapped readout / CrossEntropy / Linear / Score(CE+EMD²) backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `temperature <= 0` or `ScoreEmd` has `vocab > 256`.
    #[allow(clippy::too_many_arguments)]
    pub fn readout_ce_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits_raw: B::View<'_>,
        targets: B::View<'_>,
        row_weights: B::View<'_>,
        d_logits_raw: B::View<'_>,
        loss_out: B::View<'_>,
        logprob_out: B::View<'_>,
        entropy_out: B::View<'_>,
        params: &ReadoutCeBwdParams,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "readout_ce_bwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if params.mode == ReadoutLossMode::ScoreEmd as u32 && params.vocab > 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "readout_ce_bwd_bf16",
                reason: "ScoreEmd mode supports vocab <= 256".to_owned(),
            });
        }
        if params.rows == 0 || params.vocab == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.readout_ce_bwd_bf16)?;
        enc.set_buffer(0, logits_raw)?;
        enc.set_buffer(1, targets)?;
        enc.set_buffer(2, row_weights)?;
        enc.set_buffer(3, d_logits_raw)?;
        enc.set_buffer(4, loss_out)?;
        enc.set_buffer(5, logprob_out)?;
        enc.set_buffer(6, entropy_out)?;
        enc.set_bytes(7, params)?;
        enc.dispatch_threadgroups((1, params.rows as usize, 1), (256, 1, 1))
    }

    /// Encodes a fused FP32 AdamW update with optional `zero_grad` and `sync_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        param_f32: B::View<'_>,
        grad_f32: B::View<'_>,
        m_f32: B::View<'_>,
        v_f32: B::View<'_>,
        param_bf16: B::View<'_>,
        params: &AdamWStepParams,
    ) -> Result<()> {
        if params.count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.adamw_step_f32)?;
        enc.set_buffer(0, param_f32)?;
        enc.set_buffer(1, grad_f32)?;
        enc.set_buffer(2, m_f32)?;
        enc.set_buffer(3, v_f32)?;
        enc.set_buffer(4, param_bf16)?;
        enc.set_bytes(5, params)?;
        let count = params.count as usize;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes a fused block-wise 8-bit quantized AdamW step (`BLOCK_SIZE = 256`, `3.94x`
    /// optimizer state memory compression, `clade:RES-233` P3).
    ///
    /// - `m_q8`: `[count]` signed `i8` first-moment buffer; `m_absmax`: `[ceil(count / 256)]` FP32.
    /// - `v_q8`: `[count]` unsigned `u8` `sqrt(v)` buffer; `v_absmax`: `[ceil(count / 256)]` FP32.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_q8_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        param_f32: B::View<'_>,
        grad_f32: B::View<'_>,
        m_q8: B::View<'_>,
        m_absmax: B::View<'_>,
        v_q8: B::View<'_>,
        v_absmax: B::View<'_>,
        param_bf16: B::View<'_>,
        params: &AdamWStepParams,
    ) -> Result<()> {
        if params.count == 0 {
            return Ok(());
        }
        let blocks = (params.count as usize).div_ceil(ADAMW_Q8_BLOCK_SIZE);
        enc.set_kernel(&self.adamw_step_q8_f32)?;
        enc.set_buffer(0, param_f32)?;
        enc.set_buffer(1, grad_f32)?;
        enc.set_buffer(2, m_q8)?;
        enc.set_buffer(3, m_absmax)?;
        enc.set_buffer(4, v_q8)?;
        enc.set_buffer(5, v_absmax)?;
        enc.set_buffer(6, param_bf16)?;
        enc.set_bytes(7, params)?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// Returns `true` when the single-launch multi-tensor fused AdamW kernel is available on this
    /// backend (Metal & CUDA; `false` on CPU).
    #[must_use]
    pub const fn has_multi_tensor_adamw(&self) -> bool {
        self.multi_tensor_adamw_f32.is_some()
    }

    /// Encodes a single-launch multi-tensor fused AdamW update across an entire parameter group or
    /// optimizer using a packed [`crate::MultiTensorAdamWEntry`] pointer table.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable or buffers are too small.
    pub fn multi_tensor_adamw_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        entries_table: B::View<'_>,
        ctrl: B::View<'_>,
        resident_rw_views: &[B::View<'_>],
        params: &crate::MultiTensorAdamWParams,
    ) -> Result<()> {
        if params.num_tensors == 0 || params.total_blocks == 0 {
            return Ok(());
        }
        let Some(ref kernel) = self.multi_tensor_adamw_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: "multi_tensor_adamw_f32",
                reason: "multi_tensor_adamw_f32 unavailable on this backend".to_owned(),
            });
        };
        let need_table = (params.num_tensors as usize)
            .checked_mul(std::mem::size_of::<crate::MultiTensorAdamWEntry>())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "multi_tensor_adamw_f32",
                reason: "entries_table byte length overflow".to_owned(),
            })?;
        if entries_table.len_bytes() < need_table {
            return Err(BackendError::InvalidArgs {
                kernel: "multi_tensor_adamw_f32",
                reason: format!(
                    "entries_table too small ({} < {need_table} bytes)",
                    entries_table.len_bytes()
                ),
            });
        }
        if params.use_ctrl != 0 {
            let min_ctrl = if params.use_ctrl == 2 { 16 } else { 8 };
            if ctrl.len_bytes() < min_ctrl {
                return Err(BackendError::InvalidArgs {
                    kernel: "multi_tensor_adamw_f32",
                    reason: format!(
                        "ctrl buffer too small ({} < {min_ctrl} bytes)",
                        ctrl.len_bytes()
                    ),
                });
            }
        }
        for v in resident_rw_views {
            enc.use_buffer_rw(B::reborrow(*v))?;
        }
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, entries_table)?;
        enc.set_buffer(1, ctrl)?;
        enc.set_bytes(2, params)?;
        enc.dispatch_threadgroups((params.total_blocks as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes partial sum-of-squares reduction of `grad_f32` into `partial_sq[num_blocks]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    pub fn grad_norm_sq_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        grad_f32: B::View<'_>,
        partial_sq: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if count == 0 || num_blocks == 0 {
            return Ok(());
        }
        let c = count as u32;
        enc.set_kernel(&self.grad_norm_sq_f32)?;
        enc.set_buffer(0, grad_f32)?;
        enc.set_buffer(1, partial_sq)?;
        enc.set_bytes(2, &c)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }
}
