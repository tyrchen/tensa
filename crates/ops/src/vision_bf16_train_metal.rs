//! Apple Metal 3 (`simdgroup_bfloat8x8`) and Metal 4 NAX (`matmul2d`) GEMM dispatch helpers
//! for [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::{SharedVisionBf16TrainOps, Vbf16GemmParams};

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dispatch_metal_gemm_nt<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: Option<B::View<'_>>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        params: &Vbf16GemmParams,
    ) -> Result<bool> {
        if m >= 64
            && let Some(kern) = &self.gemm_nt_nax_bm64
        {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            self.set_opt_buf(enc, 2, bias)?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
            return Ok(true);
        }
        if let Some(kern) = &self.gemm_nt_nax {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            self.set_opt_buf(enc, 2, bias)?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(true);
        }
        if (m >= 8 || n >= 8 || k >= 16)
            && let Some(kern) = &self.gemm_nt_tiled
        {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            self.set_opt_buf(enc, 2, bias)?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dispatch_metal_gemm_nn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        params: &Vbf16GemmParams,
    ) -> Result<bool> {
        if m >= 64
            && let Some(kern) = &self.gemm_nn_nax_bm64
        {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
            return Ok(true);
        }
        if let Some(kern) = &self.gemm_nn_nax {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(true);
        }
        if (m >= 8 || n >= 8 || k >= 16)
            && let Some(kern) = &self.gemm_nn_tiled
        {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_dispatch_metal_gemm_tn_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c_f32: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        params: &Vbf16GemmParams,
    ) -> Result<bool> {
        if m >= 64
            && let Some(kern) = &self.gemm_tn_f32_nax_bm64
        {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
            return Ok(true);
        }
        if let Some(kern) = &self.gemm_tn_f32_nax {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(true);
        }
        if (m >= 8 || n >= 8 || k >= 16)
            && let Some(kern) = &self.gemm_tn_f32_tiled
        {
            enc.set_kernel(kern)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(true);
        }
        Ok(false)
    }
}
