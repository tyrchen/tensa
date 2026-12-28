//! Axis reduction encoding including deterministic two-stage multi-SM `inner == 1` reductions
//! (`clade:DES-539` §3).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceKind, KernelEncoder};

use super::{
    PrimOps, ReduceOp,
    params::{ReduceParams, to_u32},
};
use crate::error::{Result, TensorError};

/// Minimum `reduce_len` to engage the two-stage multi-SM `inner == 1` reduction.
pub(crate) const TWO_STAGE_REDUCE_MIN_LEN: usize = 8_192;
/// Maximum `outer` rows eligible for the two-stage multi-SM `inner == 1` reduction.
pub(crate) const TWO_STAGE_REDUCE_MAX_OUTER: usize = 64;

/// Computes the deterministic chunk count `(2..=256)` for a two-stage `inner == 1` reduction.
#[must_use]
pub(crate) fn two_stage_reduce_chunks(reduce_len: usize) -> usize {
    (reduce_len / 4_096).clamp(2, 256)
}

impl<B: Backend> PrimOps<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_reduce_f32(
        &self,
        backend: &B,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        partial: Option<(B::View<'_>, usize)>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    ) -> Result<()> {
        let total = outer.saturating_mul(inner);
        if total == 0 {
            return Ok(());
        }
        if reduce_len == 0 {
            return Err(TensorError::Shape(
                "cannot reduce along a zero-length dimension".to_owned(),
            ));
        }
        if inner == 1
            && backend.caps().kind != DeviceKind::Cpu
            && let Some((part_view, num_chunks)) = partial
            && num_chunks >= 2
            && let (Some(k_s1), Some(k_s2)) = (
                self.reduce_inner1_stage1_f32.as_ref(),
                self.reduce_inner1_stage2_f32.as_ref(),
            )
        {
            let stage_params = ReduceParams {
                outer: to_u32(outer, "outer")?,
                reduce_len: to_u32(reduce_len, "reduce_len")?,
                inner: to_u32(num_chunks, "num_chunks")?,
                op: op as u32,
            };
            batch.set_kernel(k_s1)?;
            batch.set_buffer(0, src)?;
            batch.set_buffer(1, B::reborrow(part_view))?;
            batch.set_bytes(2, &stage_params)?;
            batch.dispatch_threadgroups((num_chunks, outer, 1), (256, 1, 1))?;
            batch.barrier()?;
            batch.set_kernel(k_s2)?;
            batch.set_buffer(0, part_view)?;
            batch.set_buffer(1, dst)?;
            batch.set_bytes(2, &stage_params)?;
            batch.dispatch_threadgroups((outer, 1, 1), (256, 1, 1))?;
            return Ok(());
        }
        let params = ReduceParams {
            outer: to_u32(outer, "outer")?,
            reduce_len: to_u32(reduce_len, "reduce_len")?,
            inner: to_u32(inner, "inner")?,
            op: op as u32,
        };
        if inner == 1
            && reduce_len >= 32
            && backend.caps().kind != DeviceKind::Cpu
            && let Some(ref k_inner1) = self.reduce_inner1_f32
        {
            batch.set_kernel(k_inner1)?;
            batch.set_buffer(0, src)?;
            batch.set_buffer(1, dst)?;
            batch.set_bytes(2, &params)?;
            batch.dispatch_threadgroups((outer, 1, 1), (128, 1, 1))?;
            return Ok(());
        }
        if outer == 1
            && inner >= 16
            && reduce_len >= 32
            && matches!(op, ReduceOp::Sum | ReduceOp::Mean)
            && backend.caps().kind != DeviceKind::Cpu
            && let Some(ref k_col) = self.reduce_col_f32
        {
            batch.set_kernel(k_col)?;
            batch.set_buffer(0, src)?;
            batch.set_buffer(1, dst)?;
            batch.set_bytes(2, &params)?;
            batch.dispatch_threadgroups((inner.div_ceil(16), 1, 1), (128, 1, 1))?;
            return Ok(());
        }
        batch.set_kernel(&self.reduce_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Reduces a contiguous `f32` tensor shaped `[outer, reduce_len, inner]` along the middle axis.
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_f32(
        &self,
        backend: &B,
        src: B::View<'_>,
        dst: B::View<'_>,
        outer: usize,
        reduce_len: usize,
        inner: usize,
        op: ReduceOp,
    ) -> Result<()> {
        if outer.saturating_mul(inner) == 0 {
            return Ok(());
        }
        let mut batch = backend.begin_batch()?;
        self.encode_reduce_f32(
            backend, &mut batch, src, dst, None, outer, reduce_len, inner, op,
        )?;
        batch.commit_and_wait()?;
        Ok(())
    }
}
