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
        let beta_is_zero = params.beta == 0.0;
        let beta_is_one = (params.beta - 1.0).abs() < 1e-6;
        let can_splitk = (beta_is_one || beta_is_zero) && k >= 1024;
        if can_splitk {
            let (bm, kern_opt) = if m >= 64 && self.gemm_tn_f32_nax_bm64_splitk.is_some() {
                (64usize, self.gemm_tn_f32_nax_bm64_splitk.as_ref())
            } else {
                (32usize, self.gemm_tn_f32_nax_splitk.as_ref())
            };
            let gx = n.div_ceil(64);
            let gy = m.div_ceil(bm);
            let tiles_mn = gx.saturating_mul(gy).max(1);
            if tiles_mn < 64
                && let Some(kern) = kern_opt
            {
                let max_splits_for_k = (k / 256).max(1);
                let split_k = 64usize
                    .div_ceil(tiles_mn)
                    .clamp(2, 64)
                    .min(max_splits_for_k);
                if split_k >= 2 {
                    if beta_is_zero {
                        self.zero_f32(enc, B::reborrow(c_f32), m.saturating_mul(n))?;
                    }
                    let mut sk_params = *params;
                    sk_params._pad0 = split_k as u32;
                    enc.set_kernel(kern)?;
                    enc.set_buffer(0, a)?;
                    enc.set_buffer(1, b)?;
                    enc.set_buffer(2, c_f32)?;
                    enc.set_bytes(3, &sk_params)?;
                    enc.dispatch_threadgroups((gx, gy, split_k), (128, 1, 1))?;
                    return Ok(true);
                }
            }
        }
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
