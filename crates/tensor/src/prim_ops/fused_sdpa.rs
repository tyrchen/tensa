//! Fused FlashAttention-2 SDPA kernel encoders across BHSD, CPU BSHD, and Metal 4 NAX BSHD
//! hardware-cooperative tensor ops (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder};

use super::{PrimOps, SdpaParams};
use crate::error::{Result, TensorError};

impl<B: Backend> PrimOps<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_fwd_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        lse: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let gx = (params.s_q as usize).div_ceil(4);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.sdpa_fwd_f32)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, o)?;
        cmd.set_buffer(4, lse)?;
        cmd.set_bytes(5, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bwd_dq_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        d_o: B::View<'_>,
        lse: B::View<'_>,
        dq: B::View<'_>,
        delta: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let gx = (params.s_q as usize).div_ceil(4);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.sdpa_bwd_dq_f32)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, o)?;
        cmd.set_buffer(4, d_o)?;
        cmd.set_buffer(5, lse)?;
        cmd.set_buffer(6, dq)?;
        cmd.set_buffer(7, delta)?;
        cmd.set_bytes(8, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bwd_dkv_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        d_o: B::View<'_>,
        lse: B::View<'_>,
        delta: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let gx = (params.s_kv as usize).div_ceil(4);
        let gy = (params.batch as usize) * (params.h_kv as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(&self.fused.sdpa_bwd_dkv_f32)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, d_o)?;
        cmd.set_buffer(4, lse)?;
        cmd.set_buffer(5, delta)?;
        cmd.set_buffer(6, dk)?;
        cmd.set_buffer(7, dv)?;
        cmd.set_bytes(8, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    /// Returns `true` when this backend provides native fused `[B, S, H, D]` FlashAttention
    /// kernels (`prim_sdpa_bshd_{fwd,bwd}_f32`).
    #[must_use]
    pub const fn has_sdpa_bshd_fused(&self) -> bool {
        self.fused.sdpa_bshd_fwd_f32.is_some() && self.fused.sdpa_bshd_bwd_f32.is_some()
    }

    /// Returns `true` when this backend provides Metal 4 NAX hardware-cooperative `[B, S, H, D]`
    /// FlashAttention-2 kernels for `head_dim` (`32`, `64`, or `128`).
    #[must_use]
    pub const fn has_sdpa_bshd_nax(&self, head_dim: usize) -> bool {
        match head_dim {
            32 => {
                self.fused.sdpa_bshd_nax_fwd32_f32.is_some()
                    && self.fused.sdpa_bshd_nax_bwd_dq32_f32.is_some()
                    && self.fused.sdpa_bshd_nax_bwd_dkv32_f32.is_some()
            }
            64 => {
                self.fused.sdpa_bshd_nax_fwd64_f32.is_some()
                    && self.fused.sdpa_bshd_nax_bwd_dq64_f32.is_some()
                    && self.fused.sdpa_bshd_nax_bwd_dkv64_f32.is_some()
            }
            128 => {
                self.fused.sdpa_bshd_nax_fwd128_f32.is_some()
                    && self.fused.sdpa_bshd_nax_bwd_dq128_f32.is_some()
                    && self.fused.sdpa_bshd_nax_bwd_dkv128_f32.is_some()
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bshd_fwd_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        lse: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let Some(ref kernel) = self.fused.sdpa_bshd_fwd_f32 else {
            return Err(TensorError::InvalidArg(
                "prim_sdpa_bshd_fwd_f32 unavailable on this backend".to_owned(),
            ));
        };
        let gx = (params.s_q as usize).div_ceil(32);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, o)?;
        cmd.set_buffer(4, lse)?;
        cmd.set_bytes(5, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bshd_bwd_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        d_o: B::View<'_>,
        lse: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let Some(ref kernel) = self.fused.sdpa_bshd_bwd_f32 else {
            return Err(TensorError::InvalidArg(
                "prim_sdpa_bshd_bwd_f32 unavailable on this backend".to_owned(),
            ));
        };
        let gx = (params.s_q as usize).div_ceil(32);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, o)?;
        cmd.set_buffer(4, d_o)?;
        cmd.set_buffer(5, lse)?;
        cmd.set_buffer(6, dq)?;
        cmd.set_buffer(7, dk)?;
        cmd.set_buffer(8, dv)?;
        cmd.set_bytes(9, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bshd_nax_fwd_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        lse: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let kernel = match params.d {
            32 => self.fused.sdpa_bshd_nax_fwd32_f32.as_ref(),
            64 => self.fused.sdpa_bshd_nax_fwd64_f32.as_ref(),
            128 => self.fused.sdpa_bshd_nax_fwd128_f32.as_ref(),
            _ => None,
        };
        let Some(kernel) = kernel else {
            return Err(TensorError::InvalidArg(
                "prim_sdpa_bshd_nax_fwd unavailable on this backend".to_owned(),
            ));
        };
        let gx = (params.s_q as usize).div_ceil(32);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, o)?;
        cmd.set_buffer(4, lse)?;
        cmd.set_bytes(5, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bshd_nax_bwd_dq_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        d_o: B::View<'_>,
        lse: B::View<'_>,
        dq: B::View<'_>,
        delta: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let kernel = match params.d {
            32 => self.fused.sdpa_bshd_nax_bwd_dq32_f32.as_ref(),
            64 => self.fused.sdpa_bshd_nax_bwd_dq64_f32.as_ref(),
            128 => self.fused.sdpa_bshd_nax_bwd_dq128_f32.as_ref(),
            _ => None,
        };
        let Some(kernel) = kernel else {
            return Err(TensorError::InvalidArg(
                "prim_sdpa_bshd_nax_bwd_dq unavailable on this backend".to_owned(),
            ));
        };
        let gx = (params.s_q as usize).div_ceil(32);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, o)?;
        cmd.set_buffer(4, d_o)?;
        cmd.set_buffer(5, lse)?;
        cmd.set_buffer(6, dq)?;
        cmd.set_buffer(7, delta)?;
        cmd.set_bytes(8, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bshd_nax_bwd_dkv_f32(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        d_o: B::View<'_>,
        lse: B::View<'_>,
        delta: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let kernel = match params.d {
            32 => self.fused.sdpa_bshd_nax_bwd_dkv32_f32.as_ref(),
            64 => self.fused.sdpa_bshd_nax_bwd_dkv64_f32.as_ref(),
            128 => self.fused.sdpa_bshd_nax_bwd_dkv128_f32.as_ref(),
            _ => None,
        };
        let Some(kernel) = kernel else {
            return Err(TensorError::InvalidArg(
                "prim_sdpa_bshd_nax_bwd_dkv unavailable on this backend".to_owned(),
            ));
        };
        let gx = (params.s_kv as usize).div_ceil(16);
        let gy = (params.batch as usize) * (params.h_q as usize);
        if gx == 0 || gy == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, q)?;
        cmd.set_buffer(1, k)?;
        cmd.set_buffer(2, v)?;
        cmd.set_buffer(3, d_o)?;
        cmd.set_buffer(4, lse)?;
        cmd.set_buffer(5, delta)?;
        cmd.set_buffer(6, dk)?;
        cmd.set_buffer(7, dv)?;
        cmd.set_bytes(8, &params)?;
        cmd.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))?;
        Ok(())
    }
}
