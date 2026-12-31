//! Backend-generic shared compute bundle for `tensa-z-image` (`clade:RFC-176`, `clade:DES-604`).
//!
//! Zero custom Metal or CUDA shaders: every compute dispatch delegates directly to pre-compiled
//! `tensa-ops` primitives ([`SharedDiffusionOps`], [`SharedTrainOps`], [`SharedGgufOps`], and
//! optional [`SharedQuantOps`]) across CPU, Apple Metal 2/3/4 NAX, and NVIDIA CUDA SM75+.
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceKind, KernelEncoder, KernelLibrary, Placement,
};
use tensa_ops::{SharedDiffusionOps, SharedGgufOps, SharedQuantOps, SharedTrainOps};

use crate::error::Result;

/// Pre-compiled backend-generic compute kernels and tiny constant device buffers shared across
/// all blocks of [`crate::ZImageTransformer`].
pub struct ZImageOps<B: Backend> {
    /// DiT / Diffusion fused kernels (`adaln_modulate_bf16`, `gated_residual_add_bf16`,
    /// `rope_nd_bf16`, `timestep_sinusoidal_embed_f32`).
    pub diffusion: SharedDiffusionOps<B>,
    /// Shared BF16 GEMM/GEMV, RMSNorm, SwiGLU, FlashAttention-2 SDPA, and row utilities.
    pub train: SharedTrainOps<B>,
    /// Native packed GGUF (`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`/`IQ4_XS`) and 2D Block-FP8 (`128x128`)
    /// matmul kernels.
    pub gguf: SharedGgufOps<B>,
    /// Optional MLX affine / Marlin Q4/Q8 forward linear dispatcher (available on Metal & CUDA;
    /// CPU falls back cleanly to [`SharedTrainOps::qmm_nt_bf16`]).
    pub quant: Option<SharedQuantOps<B>>,
    silu_bf16: Option<B::Kernel>,
    ones_bf16: B::Buffer,
    zeros_bf16: B::Buffer,
    dummy_bias: B::Buffer,
    is_cuda: bool,
}

impl<B: Backend> fmt::Debug for ZImageOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZImageOps")
            .field("is_cuda", &self.is_cuda)
            .field("has_quant_ops", &self.quant.is_some())
            .field("has_direct_silu", &self.silu_bf16.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> ZImageOps<B> {
    /// Resolves all `tensa-ops` pipelines from `lib` bound to `dev` and allocates constant unit
    /// (`1.0`) and zero (`0.0`) BF16 vectors covering at least `const_vec_len` elements.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ZImageError::Backend`] if required kernels are missing or buffer
    /// allocation fails.
    pub fn from_library(dev: &B, lib: &B::Library, const_vec_len: usize) -> Result<Self> {
        let len = const_vec_len.max(64);
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        let diffusion = SharedDiffusionOps::from_library(lib)?;
        let train = SharedTrainOps::from_library_autotuned(dev, lib)?;
        let gguf = SharedGgufOps::from_library(lib)?;
        let quant = SharedQuantOps::from_library(dev, lib).ok();
        let silu_bf16 = lib.kernel("silu_bf16").ok();

        let ones_host = vec![bf16::ONE; len];
        let ones_bf16 = dev.device_buffer_from_slice(&ones_host)?;
        let zeros_bytes = len
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "ZImageOps::from_library",
                reason: "const_vec_len byte size overflow".to_owned(),
            })?;
        let zeros_bf16 = dev.alloc_zeroed_buffer(zeros_bytes, Placement::Device)?;
        let dummy_bias = dev.alloc_zeroed_buffer(64, Placement::Device)?;

        Ok(Self {
            diffusion,
            train,
            gguf,
            quant,
            silu_bf16,
            ones_bf16,
            zeros_bf16,
            dummy_bias,
            is_cuda,
        })
    }

    /// Returns `true` when executing on an NVIDIA CUDA backend.
    #[must_use]
    pub const fn is_cuda(&self) -> bool {
        self.is_cuda
    }

    /// Borrows the dummy bias view for bias-free [`SharedTrainOps::bf16_gemm_nt`] dispatches.
    #[must_use]
    pub fn dummy_bias_view(&self) -> B::View<'_> {
        self.dummy_bias.view()
    }

    /// Returns a BF16 view of `elems` zeros (used for zero shift in 4-chunk AdaLN blocks).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ZImageError::Backend`] if `elems` exceeds the pre-allocated capacity.
    pub fn zeros_bf16_view(&self, elems: usize) -> Result<B::View<'_>> {
        let bytes = elems
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "ZImageOps::zeros_bf16_view",
                reason: "element byte size overflow".to_owned(),
            })?;
        Ok(self.zeros_bf16.slice(0, bytes)?)
    }

    /// Returns a BF16 view of `elems` ones (used for unit-weight norms and SiLU fallback).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ZImageError::Backend`] if `elems` exceeds the pre-allocated capacity.
    pub fn ones_bf16_view(&self, elems: usize) -> Result<B::View<'_>> {
        let bytes = elems
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "ZImageOps::ones_bf16_view",
                reason: "element byte size overflow".to_owned(),
            })?;
        Ok(self.ones_bf16.slice(0, bytes)?)
    }

    /// Encodes elementwise `out[i] = silu(x[i])` in BF16 across CPU, Metal, and CUDA.
    ///
    /// Uses direct `silu_bf16` when exported by the backend library, falling back cleanly to
    /// `swiglu_bf16(x, 1.0, out)` on backends (such as `tensa-cpu`) that only register `swiglu`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ZImageError::Backend`] on dimension overflow or encoding failure.
    pub fn silu_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if let Some(kern) = &self.silu_bf16 {
            let n_u = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: "ZImageOps::silu_bf16",
                reason: format!("count ({count}) exceeds u32::MAX"),
            })?;
            enc.set_kernel(kern)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, out)?;
            enc.set_bytes(2, &n_u)?;
            enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
            return Ok(());
        }
        let ones = self.ones_bf16_view(count)?;
        self.train.swiglu_bf16(enc, x, ones, out, count)?;
        Ok(())
    }
}
