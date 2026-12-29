//! Model-private Metal & CUDA kernel handles and typed launchers for `tensa-inkling2`
//! (`clade:DES-525`, `clade:RES-289`).

use std::{fmt, sync::Arc};

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, DeviceView, GemmDescriptor, GemmLayout,
    KernelEncoder, KernelLibrary, Placement, Result as CoreResult,
};

fn check_len<V: DeviceView>(
    kernel: &'static str,
    name: &'static str,
    view: &V,
    min_bytes: usize,
) -> CoreResult<()> {
    let actual = view.len_bytes();
    if actual < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min_bytes} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, elems: &[usize], elem_bytes: usize) -> CoreResult<usize> {
    let mut acc = elem_bytes;
    for &e in elems {
        acc = acc
            .checked_mul(e)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

fn to_u32(kernel: &'static str, name: &'static str, v: usize) -> CoreResult<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("`{name}` ({v}) exceeds u32::MAX"),
    })
}
use tensa_ops::{SharedKvRotOps, SharedLowBitOps, SharedNvfpOps, SharedVisionOps};

pub use crate::kernel_params::{
    InkAttnResParams, InkDynamicSConvParams, InkElemParams, InkEmbedNormParams, InkKvAppendParams,
    InkLinearParams, InkMoeRouterParams, InkMsgGateParams, InkRelBiasAttnParams, InkRmsNormParams,
    InkStaticSConvParams, InkVisionAxialRopeParams, InkVisionMergeParams, InkVisionRowParams,
};
use crate::{
    fa_kernels::Inkling2FaKernels, mtp_kernels::Inkling2MtpKernels,
    vision_kernels::Inkling2VisionKernels,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
include!(concat!(env!("OUT_DIR"), "/inkling2_metallib.rs"));

/// Embedded CUDA source bundle for `tensa-inkling2` model-private kernels.
#[cfg(feature = "cuda")]
pub const INKLING2_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "inkling2_ops.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[
        ("inkling2_ops.cu", include_str!("../cuda/inkling2_ops.cu")),
        ("inkling2_fa.cu", include_str!("../cuda/inkling2_fa.cu")),
    ],
};

/// Bundle of shared and model-private GPU kernel handles loaded for `tensa-inkling2`.
pub type Inkling2OpBundle<B> = (
    SharedNvfpOps<B>,
    SharedKvRotOps<B>,
    SharedLowBitOps<B>,
    Inkling2Kernels<B>,
    Inkling2FaKernels<B>,
);

/// Backend extension loading both `tensa-ops` shared NVFP/MXFP/KV-Rot/LowBit kernels and
/// `tensa-inkling2` model-private kernels generically across Metal and CUDA.
pub trait Inkling2Backend: Backend {
    /// Loads [`SharedNvfpOps`], [`SharedKvRotOps`], [`SharedLowBitOps`], [`Inkling2Kernels`], and
    /// [`Inkling2FaKernels`].
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_inkling2_ops(self: &Arc<Self>) -> CoreResult<Inkling2OpBundle<Self>>;

    /// Loads shared GPU vision compute pipelines ([`SharedVisionOps`]) for `model.visual.*`.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_vision_ops(self: &Arc<Self>) -> CoreResult<SharedVisionOps<Self>>;

    /// Loads model-private fused vision kernels ([`Inkling2VisionKernels`]) for single-batch ViT
    /// execution (`2D axial RoPE`, `LayerScale`, exact `erf` `GELU`, `2x2` spatial merge).
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_vision_kernels(self: &Arc<Self>) -> CoreResult<Inkling2VisionKernels<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Inkling2Backend for tensa_metal::MetalContext {
    fn load_inkling2_ops(self: &Arc<Self>) -> CoreResult<Inkling2OpBundle<Self>> {
        let shared_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        let nvfp_ops = SharedNvfpOps::from_library(self.as_ref(), shared_lib.library())?;
        let kv_rot_ops = SharedKvRotOps::from_library(self.as_ref(), shared_lib.library())?;
        let lowbit_ops = SharedLowBitOps::from_library(self.as_ref(), shared_lib.library())?;
        let ink_lib = self.load_tiered_library(&INKLING2_METALLIB)?;
        let kernels =
            Inkling2Kernels::from_libraries(self.as_ref(), shared_lib.library(), &ink_lib)?;
        let fa_kernels = Inkling2FaKernels::from_library(self.as_ref(), &ink_lib)?;
        Ok((nvfp_ops, kv_rot_ops, lowbit_ops, kernels, fa_kernels))
    }

    fn load_vision_ops(self: &Arc<Self>) -> CoreResult<SharedVisionOps<Self>> {
        let shared_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        SharedVisionOps::from_library(self.as_ref(), shared_lib.library())
    }

    fn load_vision_kernels(self: &Arc<Self>) -> CoreResult<Inkling2VisionKernels<Self>> {
        let ink_lib = self.load_tiered_library(&INKLING2_METALLIB)?;
        Inkling2VisionKernels::from_library(&ink_lib)
    }
}

#[cfg(feature = "cuda")]
impl Inkling2Backend for tensa_cuda::CudaContext {
    fn load_inkling2_ops(self: &Arc<Self>) -> CoreResult<Inkling2OpBundle<Self>> {
        let shared_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        let nvfp_ops = SharedNvfpOps::from_library(self.as_ref(), shared_lib.library())?;
        let kv_rot_ops = SharedKvRotOps::from_library(self.as_ref(), shared_lib.library())?;
        let lowbit_ops = SharedLowBitOps::from_library(self.as_ref(), shared_lib.library())?;
        let ink_lib = self.load_source_bundle(&INKLING2_CUDA_BUNDLE)?;
        let kernels =
            Inkling2Kernels::from_libraries(self.as_ref(), shared_lib.library(), &ink_lib)?;
        let fa_kernels = Inkling2FaKernels::from_library(self.as_ref(), &ink_lib)?;
        Ok((nvfp_ops, kv_rot_ops, lowbit_ops, kernels, fa_kernels))
    }

    fn load_vision_ops(self: &Arc<Self>) -> CoreResult<SharedVisionOps<Self>> {
        let shared_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        SharedVisionOps::from_library(self.as_ref(), shared_lib.library())
    }

    fn load_vision_kernels(self: &Arc<Self>) -> CoreResult<Inkling2VisionKernels<Self>> {
        let ink_lib = self.load_source_bundle(&INKLING2_CUDA_BUNDLE)?;
        Inkling2VisionKernels::from_library(&ink_lib)
    }
}

/// Pre-compiled model-private GPU kernels for `tensa-inkling2`.
pub struct Inkling2Kernels<B: Backend> {
    is_cuda: bool,
    embed_norm_bf16: B::Kernel,
    rmsnorm_f32_to_bf16: B::Kernel,
    unweighted_rmsnorm_bf16: B::Kernel,
    bf16_linear_bf16: B::Kernel,
    bf16_linear_f32: B::Kernel,
    bf16_gemv_f32: B::Kernel,
    f32_bf16w_linear_f32: B::Kernel,
    f32_bf16w_gemv_f32: B::Kernel,
    bf16_gemv: Option<B::Kernel>,
    bf16_gemm: Option<B::Kernel>,
    bf16_gemm_bm32_bn64: Option<B::Kernel>,
    bf16_gemm_bm64: Option<B::Kernel>,
    bf16_gemm_nax: Option<B::Kernel>,
    bf16_gemm_nax_bm64: Option<B::Kernel>,
    bf16_gemm_nax_bm32_bn32: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm32: Option<B::Kernel>,
    bf16_gemm_nax_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm8: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm8_f32: Option<B::Kernel>,
    attn_res_mix_f32: B::Kernel,
    message_gate_prep_bf16: B::Kernel,
    message_gate_apply_f32: B::Kernel,
    sconv_static_bf16: B::Kernel,
    sconv_static_f32_out: B::Kernel,
    sconv_dynamic_bf16: B::Kernel,
    kv_append_bf16: B::Kernel,
    relbias_attn_bf16: B::Kernel,
    moe_router_f32: B::Kernel,
    sigmoid_gate_mul_bf16: B::Kernel,
    add_f32: B::Kernel,
    add_bf16_round_f32: B::Kernel,
    bf16_to_f32: B::Kernel,
    f32_to_bf16: B::Kernel,
    copy_f32: B::Kernel,
    mtp_kernels: Inkling2MtpKernels<B>,
    quant_ops: Option<tensa_ops::SharedQuantOps<B>>,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for Inkling2Kernels<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Inkling2Kernels").finish_non_exhaustive()
    }
}

impl<B: Backend> Inkling2Kernels<B> {
    /// Looks up all model-private kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> CoreResult<Self> {
        Self::from_libraries_opt(dev, None, lib)
    }

    /// Looks up all model-private kernels from `lib`, plus optional shared `tensa-ops` Metal 4
    /// NAX / CUDA Tensor Core `bf16_gemm*` kernels from `shared_lib` for fast prefill (`M >= 5`).
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy allocation errors.
    pub fn from_libraries(dev: &B, shared_lib: &B::Library, lib: &B::Library) -> CoreResult<Self> {
        Self::from_libraries_opt(dev, Some(shared_lib), lib)
    }

    fn from_libraries_opt(
        dev: &B,
        shared_lib: Option<&B::Library>,
        lib: &B::Library,
    ) -> CoreResult<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == tensa_core::DeviceKind::Cuda;
        let use_nax = caps.has_matrix_units;
        let opt_shared = |name: &str| shared_lib.and_then(|s| s.kernel(name).ok());
        Ok(Self {
            is_cuda,
            embed_norm_bf16: lib.kernel("inkling2_embed_norm_bf16")?,
            rmsnorm_f32_to_bf16: lib.kernel("inkling2_rmsnorm_f32_to_bf16")?,
            unweighted_rmsnorm_bf16: lib.kernel("inkling2_unweighted_rmsnorm_bf16")?,
            bf16_linear_bf16: lib.kernel("inkling2_bf16_linear_bf16")?,
            bf16_linear_f32: lib.kernel("inkling2_bf16_linear_f32")?,
            bf16_gemv_f32: lib.kernel("inkling2_bf16_gemv_f32")?,
            f32_bf16w_linear_f32: lib.kernel("inkling2_f32_bf16w_linear_f32")?,
            f32_bf16w_gemv_f32: lib.kernel("inkling2_f32_bf16w_gemv_f32")?,
            bf16_gemv: opt_shared("bf16_gemv"),
            bf16_gemm: opt_shared("bf16_gemm"),
            bf16_gemm_bm32_bn64: (!is_cuda)
                .then(|| opt_shared("bf16_gemm_bm32_bn64"))
                .flatten(),
            bf16_gemm_bm64: (!is_cuda).then(|| opt_shared("bf16_gemm_bm64")).flatten(),
            bf16_gemm_nax: use_nax.then(|| opt_shared("bf16_gemm_nax")).flatten(),
            bf16_gemm_nax_bm64: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_bm64"))
                .flatten(),
            bf16_gemm_nax_bm32_bn32: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_bm32_bn32"))
                .flatten(),
            bf16_gemm_nax_splitk_bm32: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_splitk_bm32"))
                .flatten(),
            bf16_gemm_nax_bm16: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_bm16"))
                .flatten(),
            bf16_gemm_nax_splitk_bm16: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_splitk_bm16"))
                .flatten(),
            bf16_gemm_nax_splitk_bm8: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_splitk_bm8"))
                .flatten(),
            bf16_gemm_nax_splitk_bm8_f32: (use_nax && !is_cuda)
                .then(|| opt_shared("bf16_gemm_nax_splitk_bm8_f32"))
                .flatten(),
            attn_res_mix_f32: lib.kernel("inkling2_attn_res_mix_f32")?,
            message_gate_prep_bf16: lib.kernel("inkling2_message_gate_prep_bf16")?,
            message_gate_apply_f32: lib.kernel("inkling2_message_gate_apply_f32")?,
            sconv_static_bf16: lib.kernel("inkling2_sconv_static_bf16")?,
            sconv_static_f32_out: lib.kernel("inkling2_sconv_static_f32_out")?,
            sconv_dynamic_bf16: lib.kernel("inkling2_sconv_dynamic_bf16")?,
            kv_append_bf16: lib.kernel("inkling2_kv_append_bf16")?,
            relbias_attn_bf16: lib.kernel("inkling2_relbias_attn_bf16")?,
            moe_router_f32: lib.kernel("inkling2_moe_router_f32")?,
            sigmoid_gate_mul_bf16: lib.kernel("inkling2_sigmoid_gate_mul_bf16")?,
            add_f32: lib.kernel("inkling2_add_f32")?,
            add_bf16_round_f32: lib.kernel("inkling2_add_bf16_round_f32")?,
            bf16_to_f32: lib.kernel("inkling2_bf16_to_f32")?,
            f32_to_bf16: lib.kernel("inkling2_f32_to_bf16")?,
            copy_f32: lib.kernel("inkling2_copy_f32")?,
            mtp_kernels: Inkling2MtpKernels::from_library(dev, lib)?,
            quant_ops: shared_lib
                .and_then(|s| tensa_ops::SharedQuantOps::from_library(dev, s).ok()),
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Reference to official MTP DFlare + zero-replay SConv rollback GPU kernels.
    #[inline]
    pub(crate) const fn mtp_kernels(&self) -> &Inkling2MtpKernels<B> {
        &self.mtp_kernels
    }

    /// Optional shared `tensa-ops` quantized/BF16 LM-head kernels (enables T=1 zero-copy GPU
    /// argmax without materializing `[vocab]` FP32 logits, `clade:DES-541` #I7).
    #[inline]
    pub(crate) const fn quant_ops(&self) -> Option<&tensa_ops::SharedQuantOps<B>> {
        self.quant_ops.as_ref()
    }

    /// Encodes normed token embedding lookup (`embed[id] -> RMSNorm -> bf16`).
    pub fn embed_norm_bf16(
        &self,
        enc: &mut B::Batch,
        token_ids: B::View<'_>,
        embed: B::View<'_>,
        gamma: B::View<'_>,
        out: B::View<'_>,
        params: InkEmbedNormParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::embed_norm_bf16";
        let t = params.num_tokens as usize;
        let d = params.hidden_dim as usize;
        let v = params.vocab_size as usize;
        if t == 0 || d == 0 || v == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, hidden_dim, and vocab_size must be > 0".to_owned(),
            });
        }
        check_len(K, "token_ids", &token_ids, checked_bytes(K, &[t], 4)?)?;
        check_len(K, "embed", &embed, checked_bytes(K, &[v, d], 2)?)?;
        check_len(K, "gamma", &gamma, checked_bytes(K, &[d], 2)?)?;
        check_len(K, "out", &out, checked_bytes(K, &[t, d], 2)?)?;
        enc.set_kernel(&self.embed_norm_bf16)?;
        enc.set_buffer(0, token_ids)?;
        enc.set_buffer(1, embed)?;
        enc.set_buffer(2, gamma)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((t, 1, 1), (32, 1, 1))
    }

    /// Encodes FP32-input RMSNorm with BF16 weight -> BF16 output.
    pub fn rmsnorm_f32_to_bf16(
        &self,
        enc: &mut B::Batch,
        x_f32: B::View<'_>,
        gamma_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        params: InkRmsNormParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::rmsnorm_f32_to_bf16";
        let r = params.num_rows as usize;
        let d = params.dim as usize;
        if r == 0 || d == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_rows and dim must be > 0".to_owned(),
            });
        }
        check_len(K, "x_f32", &x_f32, checked_bytes(K, &[r, d], 4)?)?;
        check_len(K, "gamma_bf16", &gamma_bf16, checked_bytes(K, &[d], 2)?)?;
        check_len(K, "y_bf16", &y_bf16, checked_bytes(K, &[r, d], 2)?)?;
        enc.set_kernel(&self.rmsnorm_f32_to_bf16)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, gamma_bf16)?;
        enc.set_buffer(2, y_bf16)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((r, 1, 1), (32, 1, 1))
    }

    /// Encodes weightless per-head RMSNorm on BF16 tensor (used for `V`).
    pub fn unweighted_rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        params: InkRmsNormParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::unweighted_rmsnorm_bf16";
        let r = params.num_rows as usize;
        let d = params.dim as usize;
        if r == 0 || d == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_rows and dim must be > 0".to_owned(),
            });
        }
        check_len(K, "x", &x, checked_bytes(K, &[r, d], 2)?)?;
        check_len(K, "y", &y, checked_bytes(K, &[r, d], 2)?)?;
        enc.set_kernel(&self.unweighted_rmsnorm_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((r, 1, 1), (32, 1, 1))
    }

    /// Encodes BF16 x BF16 -> BF16 linear projection (FP32 accumulation).
    pub fn bf16_linear_bf16(
        &self,
        enc: &mut B::Batch,
        a: B::View<'_>,
        w: B::View<'_>,
        c: B::View<'_>,
        params: InkLinearParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::bf16_linear_bf16";
        let (m, n, k) = (params.m as usize, params.n as usize, params.k as usize);
        if m == 0 || n == 0 || k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "M, N, and K must be > 0".to_owned(),
            });
        }
        check_len(K, "a", &a, checked_bytes(K, &[m, k], 2)?)?;
        check_len(K, "w", &w, checked_bytes(K, &[n, k], 2)?)?;
        check_len(K, "c", &c, checked_bytes(K, &[m, n], 2)?)?;

        // Dedicated low-register `bf16_gemv` (`tensa-ops`, 4 rows/TG) for M == 1 decode.
        if m == 1
            && let Some(gemv) = &self.bf16_gemv
        {
            let k_u = params.k;
            let n_u = params.n;
            let has_bias = 0u32;
            enc.set_kernel(gemv)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, &k_u)?;
            enc.set_bytes(5, &n_u)?;
            enc.set_bytes(6, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }

        // Hardware-accelerated `cuBLASLt` / Metal 4 NAX / CUDA Tensor Core GEMM for prefill
        // (`M >= 5`, production-sized projections `N, K >= 256`, `clade:DES-541` #I3).
        if self.is_cuda
            && m >= 16
            && enc.try_encode_gemm(
                B::reborrow(a),
                B::reborrow(w),
                None,
                B::reborrow(c),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(());
        }
        if m >= 5 && n >= 256 && k >= 256 {
            type Dim3 = (usize, usize, usize);
            let gemm_choice: Option<(&B::Kernel, Dim3, Dim3)> = if self.is_cuda {
                if let Some(nax) = &self.bf16_gemm_nax
                    && m >= 64
                {
                    Some((nax, (n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1)))
                } else {
                    self.bf16_gemm
                        .as_ref()
                        .map(|g| (g, (n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1)))
                }
            } else if let Some(nax_32) = &self.bf16_gemm_nax {
                let (pso, grid) = if m <= 8
                    && k >= 256
                    && let Some(p) = &self.bf16_gemm_nax_splitk_bm8
                {
                    (p, (n.div_ceil(16), m.div_ceil(8), 1))
                } else if m <= 16
                    && n <= 1024
                    && k >= 512
                    && let Some(p) = &self.bf16_gemm_nax_splitk_bm16
                {
                    (p, (n.div_ceil(16), m.div_ceil(16), 1))
                } else if m <= 16
                    && let Some(p) = &self.bf16_gemm_nax_bm16
                {
                    (p, (n.div_ceil(64), m.div_ceil(16), 1))
                } else if m <= 32
                    && n <= 1024
                    && k >= 512
                    && let Some(p) = &self.bf16_gemm_nax_splitk_bm32
                {
                    (p, (n.div_ceil(16), m.div_ceil(32), 1))
                } else if m <= 32
                    && n <= 4096
                    && let Some(p) = &self.bf16_gemm_nax_bm32_bn32
                {
                    (p, (n.div_ceil(32), m.div_ceil(32), 1))
                } else if m >= 64
                    && let Some(p) = &self.bf16_gemm_nax_bm64
                {
                    (p, (n.div_ceil(64), m.div_ceil(64), 1))
                } else {
                    (nax_32, (n.div_ceil(64), m.div_ceil(32), 1))
                };
                Some((pso, grid, (128, 1, 1)))
            } else if let Some(g) = &self.bf16_gemm {
                let (pso, grid) = if m >= 64
                    && (m.is_multiple_of(64) || m % 64 > 32)
                    && let Some(p) = &self.bf16_gemm_bm64
                {
                    (p, (n.div_ceil(64), m.div_ceil(64), 1))
                } else if m >= 17
                    && let Some(p) = &self.bf16_gemm_bm32_bn64
                {
                    (p, (n.div_ceil(64), m.div_ceil(32), 1))
                } else {
                    (g, (n.div_ceil(32), m.div_ceil(32), 1))
                };
                Some((pso, grid, (128, 1, 1)))
            } else {
                None
            };

            if let Some((pso, grid, tg)) = gemm_choice {
                let m_u = params.m;
                let k_u = params.k;
                let n_u = params.n;
                let has_bias = 0u32;
                enc.set_kernel(pso)?;
                enc.set_buffer(0, a)?;
                enc.set_buffer(1, w)?;
                enc.set_buffer(2, self.dummy_buf.view())?;
                enc.set_buffer(3, c)?;
                enc.set_bytes(4, &m_u)?;
                enc.set_bytes(5, &k_u)?;
                enc.set_bytes(6, &n_u)?;
                enc.set_bytes(7, &has_bias)?;
                return enc.dispatch_threadgroups(grid, tg);
            }
        }

        enc.set_kernel(&self.bf16_linear_bf16)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(8), m.div_ceil(4), 1), (128, 1, 1))
    }

    /// Encodes BF16 x BF16 -> FP32 linear projection.
    pub fn bf16_linear_f32(
        &self,
        enc: &mut B::Batch,
        a: B::View<'_>,
        w: B::View<'_>,
        c: B::View<'_>,
        params: InkLinearParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::bf16_linear_f32";
        let (m, n, k) = (params.m as usize, params.n as usize, params.k as usize);
        if m == 0 || n == 0 || k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "M, N, and K must be > 0".to_owned(),
            });
        }
        check_len(K, "a", &a, checked_bytes(K, &[m, k], 2)?)?;
        check_len(K, "w", &w, checked_bytes(K, &[n, k], 2)?)?;
        check_len(K, "c", &c, checked_bytes(K, &[m, n], 4)?)?;
        if m == 1 {
            enc.set_kernel(&self.bf16_gemv_f32)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, c)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        if self.is_cuda
            && m >= 8
            && enc.try_encode_gemm(
                B::reborrow(a),
                B::reborrow(w),
                None,
                B::reborrow(c),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::F32,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(());
        }
        // Single-pass Metal 4 NAX BF16 -> FP32 GEMM for `M = 5..=8` (MTP verify LM head &
        // Markov RNN context projection: 1 weight read, zero BF16 truncation!).
        if (5..=8).contains(&m)
            && n >= 256
            && k >= 256
            && let Some(nax_f32) = &self.bf16_gemm_nax_splitk_bm8_f32
        {
            let m_u = params.m;
            let k_u = params.k;
            let n_u = params.n;
            let has_bias = 0u32;
            enc.set_kernel(nax_f32)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(8), 1), (128, 1, 1));
        }
        enc.set_kernel(&self.bf16_linear_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(8), m.div_ceil(4), 1), (128, 1, 1))
    }

    /// Encodes FP32 x BF16 -> FP32 linear projection (used for MessageGate forget/gain & router).
    pub fn f32_bf16w_linear_f32(
        &self,
        enc: &mut B::Batch,
        a_f32: B::View<'_>,
        w_bf16: B::View<'_>,
        c_f32: B::View<'_>,
        params: InkLinearParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::f32_bf16w_linear_f32";
        let (m, n, k) = (params.m as usize, params.n as usize, params.k as usize);
        if m == 0 || n == 0 || k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "M, N, and K must be > 0".to_owned(),
            });
        }
        check_len(K, "a_f32", &a_f32, checked_bytes(K, &[m, k], 4)?)?;
        check_len(K, "w_bf16", &w_bf16, checked_bytes(K, &[n, k], 2)?)?;
        check_len(K, "c_f32", &c_f32, checked_bytes(K, &[m, n], 4)?)?;
        if m == 1 {
            enc.set_kernel(&self.f32_bf16w_gemv_f32)?;
            enc.set_buffer(0, a_f32)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        enc.set_kernel(&self.f32_bf16w_linear_f32)?;
        enc.set_buffer(0, a_f32)?;
        enc.set_buffer(1, w_bf16)?;
        enc.set_buffer(2, c_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(8), m.div_ceil(4), 1), (128, 1, 1))
    }

    /// Encodes Block Attention Residual / Cross-Pass MessageAttnRes depth mixing.
    pub fn attn_res_mix_f32(
        &self,
        enc: &mut B::Batch,
        blocks_f32: Option<B::View<'_>>,
        partial_f32: B::View<'_>,
        queries_f32: B::View<'_>,
        out_f32: B::View<'_>,
        params: InkAttnResParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::attn_res_mix_f32";
        let t = params.num_tokens as usize;
        let d = params.hidden_dim as usize;
        let nb = params.num_blocks as usize;
        let nq = params.num_queries as usize;
        if t == 0 || d == 0 || nq == 0 || nb > 31 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid attn_res dims: T={t}, D={d}, Q={nq}, blocks={nb}"),
            });
        }
        if (nb > 0) != blocks_f32.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "blocks buffer presence ({}) mismatches num_blocks ({nb})",
                    blocks_f32.is_some()
                ),
            });
        }
        if let Some(ref bv) = blocks_f32 {
            check_len(K, "blocks_f32", bv, checked_bytes(K, &[nb, t, d], 4)?)?;
        }
        check_len(
            K,
            "partial_f32",
            &partial_f32,
            checked_bytes(K, &[t, d], 4)?,
        )?;
        check_len(
            K,
            "queries_f32",
            &queries_f32,
            checked_bytes(K, &[nq, d], 4)?,
        )?;
        check_len(K, "out_f32", &out_f32, checked_bytes(K, &[nq, t, d], 4)?)?;
        let blk_view = match blocks_f32 {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(&self.attn_res_mix_f32)?;
        enc.set_buffer(0, blk_view)?;
        enc.set_buffer(1, partial_f32)?;
        enc.set_buffer(2, queries_f32)?;
        enc.set_buffer(3, out_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((nq, t, 1), (32, 1, 1))
    }

    /// Encodes `[UnweightedRMSNorm(H) || UnweightedRMSNorm(M)]` into BF16.
    pub fn message_gate_prep_bf16(
        &self,
        enc: &mut B::Batch,
        h_f32: B::View<'_>,
        m_f32: B::View<'_>,
        out_cat_bf16: B::View<'_>,
        params: InkMsgGateParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::message_gate_prep_bf16";
        let t = params.num_tokens as usize;
        let d = params.hidden_dim as usize;
        if t == 0 || d == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens and hidden_dim must be > 0".to_owned(),
            });
        }
        check_len(K, "h_f32", &h_f32, checked_bytes(K, &[t, d], 4)?)?;
        check_len(K, "m_f32", &m_f32, checked_bytes(K, &[t, d], 4)?)?;
        check_len(
            K,
            "out_cat_bf16",
            &out_cat_bf16,
            checked_bytes(K, &[t, 2, d], 2)?,
        )?;
        enc.set_kernel(&self.message_gate_prep_bf16)?;
        enc.set_buffer(0, h_f32)?;
        enc.set_buffer(1, m_f32)?;
        enc.set_buffer(2, out_cat_bf16)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((t, 1, 1), (32, 1, 1))
    }

    /// Encodes `(1 - tanh(forget)) * h + tanh(gain) * m` in FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_apply_f32(
        &self,
        enc: &mut B::Batch,
        h_f32: B::View<'_>,
        m_f32: B::View<'_>,
        forget_raw_f32: B::View<'_>,
        gain_raw_f32: B::View<'_>,
        out_f32: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::message_gate_apply_f32";
        if count == 0 {
            return Ok(());
        }
        let req = checked_bytes(K, &[count], 4)?;
        check_len(K, "h_f32", &h_f32, req)?;
        check_len(K, "m_f32", &m_f32, req)?;
        check_len(K, "forget_raw_f32", &forget_raw_f32, req)?;
        check_len(K, "gain_raw_f32", &gain_raw_f32, req)?;
        check_len(K, "out_f32", &out_f32, req)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.message_gate_apply_f32)?;
        enc.set_buffer(0, h_f32)?;
        enc.set_buffer(1, m_f32)?;
        enc.set_buffer(2, forget_raw_f32)?;
        enc.set_buffer(3, gain_raw_f32)?;
        enc.set_buffer(4, out_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes static causal SConv (`inv_scale = 1 / sqrt(K + 1)`) writing BF16 output.
    ///
    /// # Errors
    ///
    /// Propagates invalid-argument or backend encoding errors.
    pub fn sconv_static_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        weight_bf16: B::View<'_>,
        state_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: InkStaticSConvParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::sconv_static_bf16";
        let t = params.num_tokens as usize;
        let ch = params.channels as usize;
        let ks = params.kernel_size as usize;
        if t == 0 || ch == 0 || !(1..=8).contains(&ks) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid static sconv params: T={t}, C={ch}, K={ks} (K in 1..=8)"),
            });
        }
        check_len(K, "x_bf16", &x_bf16, checked_bytes(K, &[t, ch], 2)?)?;
        check_len(
            K,
            "weight_bf16",
            &weight_bf16,
            checked_bytes(K, &[ch, ks], 2)?,
        )?;
        check_len(
            K,
            "state_f32",
            &state_f32,
            checked_bytes(K, &[ks - 1, ch], 4)?,
        )?;
        check_len(K, "y_bf16", &y_bf16, checked_bytes(K, &[t, ch], 2)?)?;
        enc.set_kernel(&self.sconv_static_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, weight_bf16)?;
        enc.set_buffer(2, state_f32)?;
        enc.set_buffer(3, y_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((ch, 1, 1), (256.min(ch), 1, 1))
    }

    /// Encodes static causal SConv (`inv_scale = 1 / sqrt(K + 1)`) writing FP32 output.
    ///
    /// # Errors
    ///
    /// Propagates invalid-argument or backend encoding errors.
    pub fn sconv_static_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        weight_bf16: B::View<'_>,
        state_f32: B::View<'_>,
        y_f32: B::View<'_>,
        params: InkStaticSConvParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::sconv_static_f32";
        let t = params.num_tokens as usize;
        let ch = params.channels as usize;
        let ks = params.kernel_size as usize;
        if t == 0 || ch == 0 || !(1..=8).contains(&ks) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid static sconv params: T={t}, C={ch}, K={ks} (K in 1..=8)"),
            });
        }
        check_len(K, "x_bf16", &x_bf16, checked_bytes(K, &[t, ch], 2)?)?;
        check_len(
            K,
            "weight_bf16",
            &weight_bf16,
            checked_bytes(K, &[ch, ks], 2)?,
        )?;
        check_len(
            K,
            "state_f32",
            &state_f32,
            checked_bytes(K, &[ks - 1, ch], 4)?,
        )?;
        check_len(K, "y_f32", &y_f32, checked_bytes(K, &[t, ch], 4)?)?;
        enc.set_kernel(&self.sconv_static_f32_out)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, weight_bf16)?;
        enc.set_buffer(2, state_f32)?;
        enc.set_buffer(3, y_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((ch, 1, 1), (256.min(ch), 1, 1))
    }

    /// Encodes dynamic causal SConv (`inv_scale = 1 / sqrt(2K + 1)`) for Full attention K/V.
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dynamic_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        static_w_bf16: B::View<'_>,
        dyn_w_f32: B::View<'_>,
        state_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: InkDynamicSConvParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::sconv_dynamic_bf16";
        let t = params.num_tokens as usize;
        let nkv = params.n_kv_heads as usize;
        let hd = params.head_dim as usize;
        let ks = params.kernel_size as usize;
        let ch = nkv
            .checked_mul(hd)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "n_kv_heads * head_dim overflow".to_owned(),
            })?;
        if t == 0 || ch == 0 || !(1..=8).contains(&ks) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid dynamic sconv params: T={t}, C={ch}, K={ks} (K in 1..=8)"),
            });
        }
        check_len(K, "x_bf16", &x_bf16, checked_bytes(K, &[t, ch], 2)?)?;
        check_len(
            K,
            "static_w_bf16",
            &static_w_bf16,
            checked_bytes(K, &[ks, ch], 2)?,
        )?;
        check_len(
            K,
            "dyn_w_f32",
            &dyn_w_f32,
            checked_bytes(K, &[t, nkv, ks], 4)?,
        )?;
        check_len(
            K,
            "state_f32",
            &state_f32,
            checked_bytes(K, &[ks - 1, ch], 4)?,
        )?;
        check_len(K, "y_bf16", &y_bf16, checked_bytes(K, &[t, ch], 2)?)?;
        enc.set_kernel(&self.sconv_dynamic_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, static_w_bf16)?;
        enc.set_buffer(2, dyn_w_f32)?;
        enc.set_buffer(3, state_f32)?;
        enc.set_buffer(4, y_bf16)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((ch, 1, 1), (256.min(ch), 1, 1))
    }

    /// Appends `T` new K/V tokens into the logical slot's KV buffers.
    pub fn kv_append_bf16(
        &self,
        enc: &mut B::Batch,
        k_in: B::View<'_>,
        v_in: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: InkKvAppendParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::kv_append_bf16";
        let t = params.num_tokens as usize;
        let stride = (params.n_kv_heads as usize)
            .checked_mul(params.head_dim as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "kv stride overflow".to_owned(),
            })?;
        let max_seq = params.max_seq_len as usize;
        if t == 0 || stride == 0 || (params.start_pos as usize).saturating_add(t) > max_seq {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid kv_append params: T={t}, stride={stride}, start={}, max_seq={max_seq}",
                    params.start_pos
                ),
            });
        }
        let in_bytes = checked_bytes(K, &[t, stride], 2)?;
        let cache_bytes = checked_bytes(K, &[max_seq, stride], 2)?;
        check_len(K, "k_in", &k_in, in_bytes)?;
        check_len(K, "v_in", &v_in, in_bytes)?;
        check_len(K, "k_cache", &k_cache, cache_bytes)?;
        check_len(K, "v_cache", &v_cache, cache_bytes)?;
        enc.set_kernel(&self.kv_append_bf16)?;
        enc.set_buffer(0, k_in)?;
        enc.set_buffer(1, v_in)?;
        enc.set_buffer(2, k_cache)?;
        enc.set_buffer(3, v_cache)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((stride, t, 1), (256.min(stride), 1, 1))
    }

    /// Encodes fused RelBias + 0-Sink + SWA/Full attention.
    #[allow(clippy::too_many_arguments)]
    pub fn relbias_attn_bf16(
        &self,
        enc: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        r: B::View<'_>,
        p_rel_t: B::View<'_>,
        sink_f32: B::View<'_>,
        out: B::View<'_>,
        params: InkRelBiasAttnParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::relbias_attn_bf16";
        let q_len = params.q_len as usize;
        let kv_len = params.kv_len as usize;
        let nh = params.n_heads as usize;
        let nkv = params.n_kv_heads as usize;
        let hd = params.head_dim as usize;
        let dr = params.d_rel as usize;
        let ext = params.rel_extent as usize;
        if q_len == 0
            || kv_len == 0
            || nh == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || !(1..=256).contains(&hd)
            || dr == 0
            || ext == 0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid relbias_attn params: q={q_len}, kv={kv_len}, nh={nh}, nkv={nkv}, \
                     hd={hd}, dr={dr}, ext={ext}"
                ),
            });
        }
        check_len(K, "q", &q, checked_bytes(K, &[q_len, nh, hd], 2)?)?;
        check_len(
            K,
            "k_cache",
            &k_cache,
            checked_bytes(K, &[kv_len, nkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            &v_cache,
            checked_bytes(K, &[kv_len, nkv, hd], 2)?,
        )?;
        check_len(K, "r", &r, checked_bytes(K, &[q_len, nh, dr], 2)?)?;
        check_len(K, "p_rel_t", &p_rel_t, checked_bytes(K, &[ext, dr], 2)?)?;
        check_len(K, "sink_f32", &sink_f32, checked_bytes(K, &[q_len, nh], 4)?)?;
        check_len(K, "out", &out, checked_bytes(K, &[q_len, nh, hd], 2)?)?;
        enc.set_kernel(&self.relbias_attn_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_cache)?;
        enc.set_buffer(2, v_cache)?;
        enc.set_buffer(3, r)?;
        enc.set_buffer(4, p_rel_t)?;
        enc.set_buffer(5, sink_f32)?;
        enc.set_buffer(6, out)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((nh, q_len, 1), (32, 1, 1))
    }

    /// Encodes FP32 MoE Sigmoid + Bias Top-K routing.
    pub fn moe_router_f32(
        &self,
        enc: &mut B::Batch,
        logits_f32: B::View<'_>,
        bias_f32: Option<B::View<'_>>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        params: InkMoeRouterParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::moe_router_f32";
        let t = params.num_tokens as usize;
        let ne = params.num_experts as usize;
        let tk = params.top_k as usize;
        if t == 0 || !(1..=256).contains(&ne) || !(1..=16).contains(&tk) || tk > ne {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid router params: T={t}, E={ne} (1..=256), top_k={tk} (1..=16)"
                ),
            });
        }
        if (params.has_bias != 0) != bias_f32.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "bias buffer presence ({}) mismatches has_bias ({})",
                    bias_f32.is_some(),
                    params.has_bias
                ),
            });
        }
        check_len(K, "logits_f32", &logits_f32, checked_bytes(K, &[t, ne], 4)?)?;
        if let Some(ref bv) = bias_f32 {
            check_len(K, "bias_f32", bv, checked_bytes(K, &[ne], 4)?)?;
        }
        check_len(
            K,
            "topk_idx_u32",
            &topk_idx_u32,
            checked_bytes(K, &[t, tk], 4)?,
        )?;
        check_len(K, "topk_w_f32", &topk_w_f32, checked_bytes(K, &[t, tk], 4)?)?;
        let bias_view = match bias_f32 {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(&self.moe_router_f32)?;
        enc.set_buffer(0, logits_f32)?;
        enc.set_buffer(1, bias_view)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((t, 1, 1), (32, 1, 1))
    }

    /// Encodes `y = x * sigmoid(gate)` in BF16 (FP32 internal).
    pub fn sigmoid_gate_mul_bf16(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        gate: B::View<'_>,
        y: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::sigmoid_gate_mul_bf16";
        if count == 0 {
            return Ok(());
        }
        let req = checked_bytes(K, &[count], 2)?;
        check_len(K, "x", &x, req)?;
        check_len(K, "gate", &gate, req)?;
        check_len(K, "y", &y, req)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.sigmoid_gate_mul_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gate)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes `c = a + b` in FP32.
    pub fn add_f32(
        &self,
        enc: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::add_f32";
        if count == 0 {
            return Ok(());
        }
        let req = checked_bytes(K, &[count], 4)?;
        check_len(K, "a", &a, req)?;
        check_len(K, "b", &b, req)?;
        check_len(K, "c", &c, req)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.add_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes `c = bf16_round(a + b)` in FP32 (fuses residual add + BF16 round-trip).
    pub fn add_bf16_round_f32(
        &self,
        enc: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::add_bf16_round_f32";
        if count == 0 {
            return Ok(());
        }
        let req = checked_bytes(K, &[count], 4)?;
        check_len(K, "a", &a, req)?;
        check_len(K, "b", &b, req)?;
        check_len(K, "c", &c, req)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.add_bf16_round_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Converts BF16 -> FP32.
    pub fn bf16_to_f32(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::bf16_to_f32";
        if count == 0 {
            return Ok(());
        }
        check_len(K, "src", &src, checked_bytes(K, &[count], 2)?)?;
        check_len(K, "dst", &dst, checked_bytes(K, &[count], 4)?)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.bf16_to_f32)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Converts FP32 -> BF16.
    pub fn f32_to_bf16(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::f32_to_bf16";
        if count == 0 {
            return Ok(());
        }
        check_len(K, "src", &src, checked_bytes(K, &[count], 4)?)?;
        check_len(K, "dst", &dst, checked_bytes(K, &[count], 2)?)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.f32_to_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Copies `count` FP32 scalars on GPU.
    pub fn copy_f32(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2Kernels::copy_f32";
        if count == 0 {
            return Ok(());
        }
        let req = checked_bytes(K, &[count], 4)?;
        check_len(K, "src", &src, req)?;
        check_len(K, "dst", &dst, req)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.copy_f32)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }
}
