//! Fused FlashAttention-2 SDPA kernel encoders across BHSD, CPU BSHD, and Metal 4 NAX BSHD
//! hardware-cooperative tensor ops (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, KernelLibrary};

use super::{GroupedConv1dParams, PrimOps, SdpaParams};
use crate::error::{Result, TensorError};

/// Hardware-cooperative `[B, S, H, D]` FlashAttention-2 kernels (Metal 4 NAX & CUDA SM80+ TC).
#[derive(Debug)]
pub(crate) struct SdpaBshdHwKernels<B: Backend> {
    pub(crate) nax_fwd32_f32: Option<B::Kernel>,
    pub(crate) nax_fwd64_f32: Option<B::Kernel>,
    pub(crate) nax_fwd128_f32: Option<B::Kernel>,
    pub(crate) nax_fwd32_bf16: Option<B::Kernel>,
    pub(crate) nax_fwd64_bf16: Option<B::Kernel>,
    pub(crate) nax_fwd128_bf16: Option<B::Kernel>,
    pub(crate) nax_bwd_dq32_f32: Option<B::Kernel>,
    pub(crate) nax_bwd_dq64_f32: Option<B::Kernel>,
    pub(crate) nax_bwd_dq128_f32: Option<B::Kernel>,
    pub(crate) nax_bwd_dkv32_f32: Option<B::Kernel>,
    pub(crate) nax_bwd_dkv64_f32: Option<B::Kernel>,
    pub(crate) nax_bwd_dkv128_f32: Option<B::Kernel>,
    pub(crate) tc_fwd32_f32: Option<B::Kernel>,
    pub(crate) tc_fwd64_f32: Option<B::Kernel>,
    pub(crate) tc_fwd128_f32: Option<B::Kernel>,
    pub(crate) tc_fwd32_bf16: Option<B::Kernel>,
    pub(crate) tc_fwd64_bf16: Option<B::Kernel>,
    pub(crate) tc_fwd128_bf16: Option<B::Kernel>,
    pub(crate) tc_bwd_dq32_f32: Option<B::Kernel>,
    pub(crate) tc_bwd_dq64_f32: Option<B::Kernel>,
    pub(crate) tc_bwd_dq128_f32: Option<B::Kernel>,
    pub(crate) tc_bwd_dkv32_f32: Option<B::Kernel>,
    pub(crate) tc_bwd_dkv64_f32: Option<B::Kernel>,
    pub(crate) tc_bwd_dkv128_f32: Option<B::Kernel>,
}

impl<B: Backend> SdpaBshdHwKernels<B> {
    pub(crate) fn from_library(lib: &impl KernelLibrary<B>) -> Self {
        Self {
            nax_fwd32_f32: lib.kernel("prim_sdpa_bshd_nax_fwd32_f32").ok(),
            nax_fwd64_f32: lib.kernel("prim_sdpa_bshd_nax_fwd64_f32").ok(),
            nax_fwd128_f32: lib.kernel("prim_sdpa_bshd_nax_fwd128_f32").ok(),
            nax_fwd32_bf16: lib.kernel("prim_sdpa_bshd_nax_fwd32_bf16").ok(),
            nax_fwd64_bf16: lib.kernel("prim_sdpa_bshd_nax_fwd64_bf16").ok(),
            nax_fwd128_bf16: lib.kernel("prim_sdpa_bshd_nax_fwd128_bf16").ok(),
            nax_bwd_dq32_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dq32_f32").ok(),
            nax_bwd_dq64_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dq64_f32").ok(),
            nax_bwd_dq128_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dq128_f32").ok(),
            nax_bwd_dkv32_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dkv32_f32").ok(),
            nax_bwd_dkv64_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dkv64_f32").ok(),
            nax_bwd_dkv128_f32: lib.kernel("prim_sdpa_bshd_nax_bwd_dkv128_f32").ok(),
            tc_fwd32_f32: lib.kernel("prim_sdpa_bshd_tc_fwd32_f32").ok(),
            tc_fwd64_f32: lib.kernel("prim_sdpa_bshd_tc_fwd64_f32").ok(),
            tc_fwd128_f32: lib.kernel("prim_sdpa_bshd_tc_fwd128_f32").ok(),
            tc_fwd32_bf16: lib.kernel("prim_sdpa_bshd_tc_fwd32_bf16").ok(),
            tc_fwd64_bf16: lib.kernel("prim_sdpa_bshd_tc_fwd64_bf16").ok(),
            tc_fwd128_bf16: lib.kernel("prim_sdpa_bshd_tc_fwd128_bf16").ok(),
            tc_bwd_dq32_f32: lib.kernel("prim_sdpa_bshd_tc_bwd_dq32_f32").ok(),
            tc_bwd_dq64_f32: lib.kernel("prim_sdpa_bshd_tc_bwd_dq64_f32").ok(),
            tc_bwd_dq128_f32: lib.kernel("prim_sdpa_bshd_tc_bwd_dq128_f32").ok(),
            tc_bwd_dkv32_f32: lib.kernel("prim_sdpa_bshd_tc_bwd_dkv32_f32").ok(),
            tc_bwd_dkv64_f32: lib.kernel("prim_sdpa_bshd_tc_bwd_dkv64_f32").ok(),
            tc_bwd_dkv128_f32: lib.kernel("prim_sdpa_bshd_tc_bwd_dkv128_f32").ok(),
        }
    }
}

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

    /// Returns `true` when this backend provides hardware-cooperative `[B, S, H, D]`
    /// FlashAttention-2 kernels (Metal 4 NAX or CUDA SM80+ Tensor Core) for `head_dim`
    /// (`32`, `64`, or `128`).
    #[must_use]
    pub const fn has_sdpa_bshd_nax(&self, head_dim: usize) -> bool {
        let hw = &self.fused.sdpa_bshd_hw;
        self.has_sdpa_bshd_tc(head_dim)
            || match head_dim {
                32 => {
                    hw.nax_fwd32_f32.is_some()
                        && hw.nax_bwd_dq32_f32.is_some()
                        && hw.nax_bwd_dkv32_f32.is_some()
                }
                64 => {
                    hw.nax_fwd64_f32.is_some()
                        && hw.nax_bwd_dq64_f32.is_some()
                        && hw.nax_bwd_dkv64_f32.is_some()
                }
                128 => {
                    hw.nax_fwd128_f32.is_some()
                        && hw.nax_bwd_dq128_f32.is_some()
                        && hw.nax_bwd_dkv128_f32.is_some()
                }
                _ => false,
            }
    }

    /// Returns `true` when this backend provides CUDA SM80+ Tensor Core `[B, S, H, D]`
    /// FlashAttention-2 kernels (supporting GQA & causal skip) for `head_dim` (`32`, `64`, `128`).
    #[must_use]
    pub const fn has_sdpa_bshd_tc(&self, head_dim: usize) -> bool {
        let hw = &self.fused.sdpa_bshd_hw;
        match head_dim {
            32 => {
                hw.tc_fwd32_f32.is_some()
                    && hw.tc_bwd_dq32_f32.is_some()
                    && hw.tc_bwd_dkv32_f32.is_some()
            }
            64 => {
                hw.tc_fwd64_f32.is_some()
                    && hw.tc_bwd_dq64_f32.is_some()
                    && hw.tc_bwd_dkv64_f32.is_some()
            }
            128 => {
                hw.tc_fwd128_f32.is_some()
                    && hw.tc_bwd_dq128_f32.is_some()
                    && hw.tc_bwd_dkv128_f32.is_some()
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
        let hw = &self.fused.sdpa_bshd_hw;
        let tc_kernel = match params.d {
            32 => hw.tc_fwd32_f32.as_ref(),
            64 => hw.tc_fwd64_f32.as_ref(),
            128 => hw.tc_fwd128_f32.as_ref(),
            _ => None,
        };
        let (kernel, bq) = if let Some(k) = tc_kernel {
            (k, 64usize)
        } else {
            let nax_kernel = match params.d {
                32 => hw.nax_fwd32_f32.as_ref(),
                64 => hw.nax_fwd64_f32.as_ref(),
                128 => hw.nax_fwd128_f32.as_ref(),
                _ => None,
            };
            let Some(k) = nax_kernel else {
                return Err(TensorError::InvalidArg(
                    "prim_sdpa_bshd_nax_fwd unavailable on this backend".to_owned(),
                ));
            };
            (k, 32usize)
        };
        let gx = (params.s_q as usize).div_ceil(bq);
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
        let hw = &self.fused.sdpa_bshd_hw;
        let tc_kernel = match params.d {
            32 => hw.tc_bwd_dq32_f32.as_ref(),
            64 => hw.tc_bwd_dq64_f32.as_ref(),
            128 => hw.tc_bwd_dq128_f32.as_ref(),
            _ => None,
        };
        let (kernel, bq) = if let Some(k) = tc_kernel {
            (k, 64usize)
        } else {
            let nax_kernel = match params.d {
                32 => hw.nax_bwd_dq32_f32.as_ref(),
                64 => hw.nax_bwd_dq64_f32.as_ref(),
                128 => hw.nax_bwd_dq128_f32.as_ref(),
                _ => None,
            };
            let Some(k) = nax_kernel else {
                return Err(TensorError::InvalidArg(
                    "prim_sdpa_bshd_nax_bwd_dq unavailable on this backend".to_owned(),
                ));
            };
            (k, 32usize)
        };
        let gx = (params.s_q as usize).div_ceil(bq);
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
        let hw = &self.fused.sdpa_bshd_hw;
        let tc_kernel = match params.d {
            32 => hw.tc_bwd_dkv32_f32.as_ref(),
            64 => hw.tc_bwd_dkv64_f32.as_ref(),
            128 => hw.tc_bwd_dkv128_f32.as_ref(),
            _ => None,
        };
        let (kernel, bk, gy, tg_x) = if let Some(k) = tc_kernel {
            (
                k,
                64usize,
                (params.batch as usize) * (params.h_kv as usize),
                256usize,
            )
        } else {
            let nax_kernel = match params.d {
                32 => hw.nax_bwd_dkv32_f32.as_ref(),
                64 => hw.nax_bwd_dkv64_f32.as_ref(),
                128 => hw.nax_bwd_dkv128_f32.as_ref(),
                _ => None,
            };
            let Some(k) = nax_kernel else {
                return Err(TensorError::InvalidArg(
                    "prim_sdpa_bshd_nax_bwd_dkv unavailable on this backend".to_owned(),
                ));
            };
            (
                k,
                16usize,
                (params.batch as usize) * (params.h_q as usize),
                128usize,
            )
        };
        let gx = (params.s_kv as usize).div_ceil(bk);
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
        cmd.dispatch_threadgroups((gx, gy, 1), (tg_x, 1, 1))?;
        Ok(())
    }

    /// Returns `true` when this backend provides hardware-cooperative BF16 `[B, S, H, D]`
    /// FlashAttention-2 forward (Metal 4 NAX or CUDA SM80+ TC) for `head_dim` (`32`, `64`, `128`).
    #[must_use]
    pub const fn has_sdpa_bshd_nax_bf16(&self, head_dim: usize) -> bool {
        let hw = &self.fused.sdpa_bshd_hw;
        match head_dim {
            32 => hw.tc_fwd32_bf16.is_some() || hw.nax_fwd32_bf16.is_some(),
            64 => hw.tc_fwd64_bf16.is_some() || hw.nax_fwd64_bf16.is_some(),
            128 => hw.tc_fwd128_bf16.is_some() || hw.nax_fwd128_bf16.is_some(),
            _ => false,
        }
    }

    /// Returns `true` when this backend provides Metal 4 NAX BF16 `GroupedConv1d` (`g_dim == 64`).
    #[must_use]
    pub const fn has_grouped_conv1d_nax64_bf16(&self) -> bool {
        self.fused.grouped_conv1d_nax64_bf16_f32.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_sdpa_bshd_nax_fwd_bf16(
        &self,
        cmd: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        lse: B::View<'_>,
        params: SdpaParams,
    ) -> Result<()> {
        let hw = &self.fused.sdpa_bshd_hw;
        let tc_kernel = match params.d {
            32 => hw.tc_fwd32_bf16.as_ref(),
            64 => hw.tc_fwd64_bf16.as_ref(),
            128 => hw.tc_fwd128_bf16.as_ref(),
            _ => None,
        };
        let (kernel, bq) = if let Some(k) = tc_kernel {
            (k, 64usize)
        } else {
            let nax_kernel = match params.d {
                32 => hw.nax_fwd32_bf16.as_ref(),
                64 => hw.nax_fwd64_bf16.as_ref(),
                128 => hw.nax_fwd128_bf16.as_ref(),
                _ => None,
            };
            let Some(k) = nax_kernel else {
                return Err(TensorError::InvalidArg(
                    "prim_sdpa_bshd_nax_fwd_bf16 unavailable on this backend".to_owned(),
                ));
            };
            (k, 32usize)
        };
        let gx = (params.s_q as usize).div_ceil(bq);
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

    pub(crate) fn encode_grouped_conv1d_nax64_bf16_f32(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: GroupedConv1dParams,
    ) -> Result<()> {
        let Some(ref kernel) = self.fused.grouped_conv1d_nax64_bf16_f32 else {
            return Err(TensorError::InvalidArg(
                "prim_grouped_conv1d_nax64_bf16_f32 unavailable on this backend".to_owned(),
            ));
        };
        let gx = (params.seq as usize).div_ceil(64);
        let gy = params.groups as usize;
        let gz = params.batch as usize;
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        cmd.set_kernel(kernel)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, w)?;
        cmd.set_buffer(2, bias)?;
        cmd.set_buffer(3, y)?;
        cmd.set_bytes(4, &params)?;
        cmd.dispatch_threadgroups((gx, gy, gz), (128, 1, 1))?;
        Ok(())
    }
}
