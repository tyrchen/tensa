//! Multi-tensor foreach AdamW single-kernel descriptor & encoder (`clade:DES-539` §2C).
//!
//! Collapses all contiguous `F32` parameter updates in a `ParamGroup` into one GPU dispatch using
//! 64-bit device pointers (`DeviceView::gpu_address`) plus explicit `KernelEncoder::use_buffer_rw`
//! residency declarations for Apple Metal.
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, KernelEncoder};

use super::PrimOps;
use crate::{allocator::PooledBuffer, error::Result};

/// Per-tensor pointer-table entry matching `struct AdamWForeachEntry` in
/// `cuda/fused_ops.cu` and `shaders/fused_ops.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdamWForeachEntry {
    pub(crate) param_ptr: u64,
    pub(crate) grad_ptr: u64,
    pub(crate) m_ptr: u64,
    pub(crate) v_ptr: u64,
    pub(crate) count: u32,
    pub(crate) block_offset: u32,
    pub(crate) block_count: u32,
    pub(crate) pad0: u32,
}

/// Uniform parameters matching `struct AdamWForeachParams` in
/// `cuda/fused_ops.cu` and `shaders/fused_ops.metal`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AdamWForeachParams {
    pub(crate) num_tensors: u32,
    pub(crate) total_blocks: u32,
    pub(crate) beta1: f32,
    pub(crate) beta2: f32,
    pub(crate) one_minus_beta1: f32,
    pub(crate) one_minus_beta2: f32,
    pub(crate) inv_bc2: f32,
    pub(crate) step_size: f32,
    pub(crate) decay_factor: f32,
    pub(crate) eps: f32,
    pub(crate) pad0: u32,
    pub(crate) pad1: u32,
}

impl<B: Backend> PrimOps<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_adamw_foreach_f32(
        &self,
        cmd: &mut B::Batch,
        table: B::View<'_>,
        params_bufs: &[Arc<PooledBuffer<B>>],
        grads_bufs: &[Arc<PooledBuffer<B>>],
        m_bufs: &[Arc<PooledBuffer<B>>],
        v_bufs: &[Arc<PooledBuffer<B>>],
        params: AdamWForeachParams,
    ) -> Result<()> {
        if params.num_tensors == 0 || params.total_blocks == 0 {
            return Ok(());
        }
        let Some(ref k_foreach) = self.fused.adamw_foreach_f32 else {
            return Err(crate::error::TensorError::InvalidArg(
                "prim_adamw_foreach_f32 unavailable on this backend".to_owned(),
            ));
        };
        for b in params_bufs
            .iter()
            .chain(grads_bufs)
            .chain(m_bufs)
            .chain(v_bufs)
        {
            cmd.use_buffer_rw(b.view()?)?;
        }
        cmd.set_kernel(k_foreach)?;
        cmd.set_buffer(0, table)?;
        cmd.set_bytes(1, &params)?;
        cmd.dispatch_threadgroups((params.total_blocks as usize, 1, 1), (256, 1, 1))?;
        Ok(())
    }
}
