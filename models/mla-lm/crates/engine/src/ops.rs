//! Backend-generic `tensa-ops` pipeline bundle for `tensa-mla-lm` (`clade:RFC-176`,
//! `clade:DES-604`).
//!
//! Zero model-private shaders: every Metal and CUDA compute pipeline is resolved directly from
//! `tensa-ops` (`SharedDenseBf16Ops`, `SharedMlaOps`, `SharedGgufOps`, `SharedGgufMoeOps`,
//! `SharedSwiGluMoeOps`, `SharedMoeRouterOps`, `SharedQuantOps`, `SharedInferOps`).
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::Backend;
use tensa_ops::{
    ActivationDType, SharedDenseBf16Ops, SharedGgufMoeOps, SharedGgufOps, SharedInferOps,
    SharedMlaOps, SharedMoeRouterOps, SharedQuantOps, SharedSwiGluMoeOps,
};

use crate::error::Result;

/// Backend extension loading the shared `tensa-ops` compute pipelines for [`crate::MlaLmModel`].
pub trait MlaLmBackend: Backend {
    /// Resolves and caches all shared MLA, BF16, GGUF, Block-FP8, and MoE pipelines on `self`.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_mla_lm_ops(self: &Arc<Self>) -> Result<MlaLmOps<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl MlaLmBackend for tensa_metal::MetalContext {
    fn load_mla_lm_ops(self: &Arc<Self>) -> Result<MlaLmOps<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        MlaLmOps::from_library(self.as_ref(), lib.library())
    }
}

#[cfg(feature = "cuda")]
impl MlaLmBackend for tensa_cuda::CudaContext {
    fn load_mla_lm_ops(self: &Arc<Self>) -> Result<MlaLmOps<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        MlaLmOps::from_library(self.as_ref(), lib.library())
    }
}

#[cfg(feature = "cpu")]
impl MlaLmBackend for tensa_cpu::CpuContext {
    fn load_mla_lm_ops(self: &Arc<Self>) -> Result<MlaLmOps<Self>> {
        let gguf_lib = tensa_ops::CpuOpsLibrary::load();
        let mla_lib = crate::cpu_ops::build_mla_cpu_library();
        MlaLmOps::from_split_libraries(self.as_ref(), &mla_lib, gguf_lib.library())
    }
}

/// Complete zero-allocation handle bundle of shared `tensa-ops` pipelines used by
/// [`crate::MlaLmModel`].
pub struct MlaLmOps<B: Backend> {
    /// Shared dense BF16 linear, RMSNorm, SwiGLU, residual, and embedding kernels.
    pub bf16: SharedDenseBf16Ops<B>,
    /// Shared absorbed MLA attention, partial RoPE, compressed KV append, and head projection ops.
    pub mla: SharedMlaOps<B>,
    /// Shared native GGUF QMV/QMM/embed and 2D Block-FP8 GEMV/GEMM kernels.
    pub gguf: SharedGgufOps<B>,
    /// Shared native 3D GGUF Top-K MoE SwiGLU and weighted-sum kernels.
    pub gguf_moe: SharedGgufMoeOps<B>,
    /// Shared zero-sync BF16 / Q4 SwiGLU MoE kernels.
    pub swiglu_moe: SharedSwiGluMoeOps<B>,
    /// Shared warp-parallel Sigmoid + `e_score_correction_bias` Top-K MoE router kernels.
    pub router: SharedMoeRouterOps<B>,
    /// Optional MLX-Affine / Marlin quantized linear kernels (present on Metal and CUDA).
    pub quant: Option<SharedQuantOps<B>>,
    /// Optional shared inference ops (present on Metal and CUDA; enables zero-host D2D prefix
    /// cache snapshot/restore via [`tensa_model_kit::HybridDecoderSession::snapshot_prefix_d2d`]).
    pub infer: Option<SharedInferOps<B>>,
}

impl<B: Backend> fmt::Debug for MlaLmOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlaLmOps")
            .field("bf16", &self.bf16)
            .field("has_quant", &self.quant.is_some())
            .field("has_infer", &self.infer.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> MlaLmOps<B> {
    /// Resolves all pipelines from a single `tensa-ops` kernel library (Metal or CUDA).
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            bf16: SharedDenseBf16Ops::from_library(dev, lib)?,
            mla: SharedMlaOps::from_library(lib)?,
            gguf: SharedGgufOps::from_library(lib)?,
            gguf_moe: SharedGgufMoeOps::from_library(lib)?,
            swiglu_moe: SharedSwiGluMoeOps::from_library(dev, lib)?,
            router: SharedMoeRouterOps::from_library(dev, lib)?,
            quant: SharedQuantOps::from_library(dev, lib).ok(),
            infer: SharedInferOps::from_library(lib, ActivationDType::Bf16).ok(),
        })
    }

    /// Resolves MLA/BF16/MoE pipelines from `primary_lib` and GGUF/Block-FP8 pipelines from
    /// `gguf_lib` (used by the CPU backend to compose `tensa-ops`'s `CpuOpsLibrary` with CPU
    /// MLA/MoE reference kernels).
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel errors.
    pub fn from_split_libraries(
        dev: &B,
        primary_lib: &B::Library,
        gguf_lib: &B::Library,
    ) -> Result<Self> {
        Ok(Self {
            bf16: SharedDenseBf16Ops::from_library(dev, primary_lib)?,
            mla: SharedMlaOps::from_library(primary_lib)?,
            gguf: SharedGgufOps::from_library(gguf_lib)?,
            gguf_moe: SharedGgufMoeOps::from_library(gguf_lib)?,
            swiglu_moe: SharedSwiGluMoeOps::from_library(dev, primary_lib)?,
            router: SharedMoeRouterOps::from_library(dev, primary_lib)?,
            quant: SharedQuantOps::from_library(dev, primary_lib).ok(),
            infer: SharedInferOps::from_library(primary_lib, ActivationDType::Bf16).ok(),
        })
    }

    /// Borrows [`SharedInferOps<B>`] when available (Metal and CUDA), enabling GPU D2D
    /// `snapshot_prefix_d2d` / `restore_prefix_d2d`.
    #[must_use]
    pub const fn infer_ops(&self) -> Option<&SharedInferOps<B>> {
        self.infer.as_ref()
    }
}
