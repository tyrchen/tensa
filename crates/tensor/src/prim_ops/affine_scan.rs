//! Parameter structs, kernel handles, and backend-neutral command encoders for the fused 1-kernel
//! first-order linear recurrence scan (`affine_scan_1d`) across CPU, Metal, and CUDA.
#![forbid(unsafe_code)]

use tensa_core::{Backend, DType, KernelEncoder, KernelLibrary};

use super::PrimOps;
use crate::error::{Result, TensorError};

/// Minimum vectorized `(batch * dim / 4)` thread count before selecting the 4-wide vector path.
const VEC4_MIN_THREADS: usize = 256;

/// ABI-identical launch parameters shared across Rust, Metal (`shaders/affine_scan.metal`), and
/// CUDA (`cuda/affine_scan.cu`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AffineScan1dParams {
    pub(crate) batch: u32,
    pub(crate) seq: u32,
    pub(crate) dim: u32,
    pub(crate) use_vec4: u32,
}

impl AffineScan1dParams {
    #[must_use]
    pub(crate) const fn should_use_vec4(batch: usize, dim: usize) -> bool {
        dim.is_multiple_of(4) && batch.saturating_mul(dim >> 2) >= VEC4_MIN_THREADS
    }
}

/// Pre-compiled `affine_scan_1d` forward and backward kernels (`F32` and `BF16`).
#[derive(Debug)]
pub(crate) struct AffineScanOps<B: Backend> {
    pub(crate) fwd_f32: B::Kernel,
    pub(crate) bwd_f32: B::Kernel,
    pub(crate) fwd_bf16: B::Kernel,
    pub(crate) bwd_bf16: B::Kernel,
}

impl<B: Backend> AffineScanOps<B> {
    pub(crate) fn from_library(lib: &impl KernelLibrary<B>) -> Result<Self> {
        Ok(Self {
            fwd_f32: lib.kernel("prim_affine_scan_1d_fwd_f32")?,
            bwd_f32: lib.kernel("prim_affine_scan_1d_bwd_f32")?,
            fwd_bf16: lib.kernel("prim_affine_scan_1d_fwd_bf16")?,
            bwd_bf16: lib.kernel("prim_affine_scan_1d_bwd_bf16")?,
        })
    }
}

impl<B: Backend> PrimOps<B> {
    pub(crate) fn encode_affine_scan_1d_fwd(
        &self,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        u: B::View<'_>,
        s: B::View<'_>,
        dtype: DType,
        params: AffineScan1dParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq == 0 || params.dim == 0 {
            return Ok(());
        }
        let kernel = match dtype {
            DType::F32 => &self.affine_scan.fwd_f32,
            DType::BF16 => &self.affine_scan.fwd_bf16,
            got => {
                return Err(TensorError::DType {
                    expected: "F32 or BF16",
                    got,
                });
            }
        };
        let lanes = if params.use_vec4 != 0 {
            (params.batch as usize) * ((params.dim as usize) >> 2)
        } else {
            (params.batch as usize) * (params.dim as usize)
        };
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, a)?;
        cmd.set_buffer(1, u)?;
        cmd.set_buffer(2, s)?;
        cmd.set_bytes(3, &params)?;
        cmd.dispatch_threads((lanes, 1, 1), (256.min(lanes), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_affine_scan_1d_bwd(
        &self,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        s: B::View<'_>,
        grad_s: B::View<'_>,
        grad_a: B::View<'_>,
        grad_u: B::View<'_>,
        dtype: DType,
        params: AffineScan1dParams,
    ) -> Result<()> {
        if params.batch == 0 || params.seq == 0 || params.dim == 0 {
            return Ok(());
        }
        let kernel = match dtype {
            DType::F32 => &self.affine_scan.bwd_f32,
            DType::BF16 => &self.affine_scan.bwd_bf16,
            got => {
                return Err(TensorError::DType {
                    expected: "F32 or BF16",
                    got,
                });
            }
        };
        let lanes = if params.use_vec4 != 0 {
            (params.batch as usize) * ((params.dim as usize) >> 2)
        } else {
            (params.batch as usize) * (params.dim as usize)
        };
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, a)?;
        cmd.set_buffer(1, s)?;
        cmd.set_buffer(2, grad_s)?;
        cmd.set_buffer(3, grad_a)?;
        cmd.set_buffer(4, grad_u)?;
        cmd.set_bytes(5, &params)?;
        cmd.dispatch_threads((lanes, 1, 1), (256.min(lanes), 1, 1))?;
        Ok(())
    }
}
