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

fn check_shape<V: DeviceView>(
    kernel: &'static str,
    name: &'static str,
    view: &V,
    elems: &[usize],
    elem_bytes: usize,
) -> CoreResult<()> {
    let min_bytes = checked_bytes(kernel, elems, elem_bytes)?;
    check_len(kernel, name, view, min_bytes)
}

fn invalid(kernel: &'static str, reason: impl Into<String>) -> BackendError {
    BackendError::InvalidArgs {
        kernel,
        reason: reason.into(),
    }
}

fn to_u32(kernel: &'static str, name: &'static str, v: usize) -> CoreResult<u32> {
    u32::try_from(v).map_err(|_| invalid(kernel, format!("`{name}` ({v}) exceeds u32::MAX")))
}
use tensa_ops::{
    SharedDenseBf16Ops, SharedKvRotOps, SharedLowBitOps, SharedNvfpOps, SharedVisionOps,
};

pub use crate::kernel_params::{
    InkAttnResParams, InkDynamicSConvParams, InkElemParams, InkEmbedNormParams, InkKvAppendParams,
    InkLinearParams, InkMoeRouterParams, InkMsgGateParams, InkRelBiasAttnParams, InkRmsNormParams,
    InkStaticSConvParams, InkVisionAxialRopeParams, InkVisionMergeParams, InkVisionRowParams,
};
use crate::{
    fa_kernels::{InkKvAppendPagedParams, Inkling2FaKernels},
    mtp_kernels::Inkling2MtpKernels,
    vision_kernels::Inkling2VisionKernels,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AddScaledParams {
    count: u32,
    alpha: f32,
    beta: f32,
}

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

fn load_bundle_from_libs<B: Backend>(
    dev: &B,
    shared_lib: &B::Library,
    ink_lib: &B::Library,
) -> CoreResult<Inkling2OpBundle<B>> {
    Ok((
        SharedNvfpOps::from_library(dev, shared_lib)?,
        SharedKvRotOps::from_library(dev, shared_lib)?,
        SharedLowBitOps::from_library(dev, shared_lib)?,
        Inkling2Kernels::from_libraries(dev, shared_lib, ink_lib)?,
        Inkling2FaKernels::from_library(dev, ink_lib)?,
    ))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Inkling2Backend for tensa_metal::MetalContext {
    fn load_inkling2_ops(self: &Arc<Self>) -> CoreResult<Inkling2OpBundle<Self>> {
        let shared_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        let ink_lib = self.load_tiered_library(&INKLING2_METALLIB)?;
        load_bundle_from_libs(self.as_ref(), shared_lib.library(), &ink_lib)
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
        let ink_lib = self.load_source_bundle(&INKLING2_CUDA_BUNDLE)?;
        load_bundle_from_libs(self.as_ref(), shared_lib.library(), &ink_lib)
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
    dense_ops: SharedDenseBf16Ops<B>,
    embed_norm_bf16: B::Kernel,
    rmsnorm_f32_to_bf16: B::Kernel,
    unweighted_rmsnorm_bf16: B::Kernel,
    bf16_linear_f32: B::Kernel,
    bf16_gemv_f32: B::Kernel,
    f32_bf16w_linear_f32: B::Kernel,
    f32_bf16w_gemv_f32: B::Kernel,
    bf16_gemm_nax_splitk_bm8_f32: Option<B::Kernel>,
    attn_res_mix_f32: B::Kernel,
    message_gate_prep_bf16: B::Kernel,
    message_gate_apply_f32: B::Kernel,
    sconv_static_bf16: B::Kernel,
    sconv_static_f32_out: B::Kernel,
    sconv_dynamic_bf16: B::Kernel,
    kv_append_ring_paged_bf16: B::Kernel,
    relbias_attn_bf16: B::Kernel,
    moe_router_f32: B::Kernel,
    sigmoid_gate_mul_bf16: B::Kernel,
    add_scaled_f32: B::Kernel,
    add_bf16_round_f32: B::Kernel,
    infer_copy_bf16: B::Kernel,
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
    /// Looks up all model-private kernels from `lib` and shared `tensa-ops` kernels from
    /// `shared_lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy allocation errors.
    pub fn from_libraries(dev: &B, shared_lib: &B::Library, lib: &B::Library) -> CoreResult<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == tensa_core::DeviceKind::Cuda;
        let use_nax = caps.has_matrix_units;
        Ok(Self {
            is_cuda,
            dense_ops: SharedDenseBf16Ops::from_library(dev, shared_lib)?,
            embed_norm_bf16: lib.kernel("inkling2_embed_norm_bf16")?,
            rmsnorm_f32_to_bf16: lib.kernel("inkling2_rmsnorm_f32_to_bf16")?,
            unweighted_rmsnorm_bf16: lib.kernel("inkling2_unweighted_rmsnorm_bf16")?,
            bf16_linear_f32: lib.kernel("inkling2_bf16_linear_f32")?,
            bf16_gemv_f32: lib.kernel("inkling2_bf16_gemv_f32")?,
            f32_bf16w_linear_f32: lib.kernel("inkling2_f32_bf16w_linear_f32")?,
            f32_bf16w_gemv_f32: lib.kernel("inkling2_f32_bf16w_gemv_f32")?,
            bf16_gemm_nax_splitk_bm8_f32: (use_nax && !is_cuda)
                .then(|| shared_lib.kernel("bf16_gemm_nax_splitk_bm8_f32").ok())
                .flatten(),
            attn_res_mix_f32: lib.kernel("inkling2_attn_res_mix_f32")?,
            message_gate_prep_bf16: lib.kernel("inkling2_message_gate_prep_bf16")?,
            message_gate_apply_f32: lib.kernel("inkling2_message_gate_apply_f32")?,
            sconv_static_bf16: lib.kernel("inkling2_sconv_static_bf16")?,
            sconv_static_f32_out: lib.kernel("inkling2_sconv_static_f32_out")?,
            sconv_dynamic_bf16: lib.kernel("inkling2_sconv_dynamic_bf16")?,
            kv_append_ring_paged_bf16: lib.kernel("inkling2_kv_append_ring_paged_bf16")?,
            relbias_attn_bf16: lib.kernel("inkling2_relbias_attn_bf16")?,
            moe_router_f32: lib.kernel("inkling2_moe_router_f32")?,
            sigmoid_gate_mul_bf16: lib.kernel("inkling2_sigmoid_gate_mul_bf16")?,
            add_scaled_f32: shared_lib.kernel("add_scaled_f32")?,
            add_bf16_round_f32: lib.kernel("inkling2_add_bf16_round_f32")?,
            infer_copy_bf16: shared_lib.kernel("infer_copy_bf16")?,
            mtp_kernels: Inkling2MtpKernels::from_libraries(dev, shared_lib, lib)?,
            quant_ops: tensa_ops::SharedQuantOps::from_library(dev, shared_lib).ok(),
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
        let (t, d, v) = (
            params.num_tokens as usize,
            params.hidden_dim as usize,
            params.vocab_size as usize,
        );
        if t == 0 || d == 0 || v == 0 {
            return Err(invalid(
                K,
                "num_tokens, hidden_dim, and vocab_size must be > 0",
            ));
        }
        check_shape(K, "token_ids", &token_ids, &[t], 4)?;
        check_shape(K, "embed", &embed, &[v, d], 2)?;
        check_shape(K, "gamma", &gamma, &[d], 2)?;
        check_shape(K, "out", &out, &[t, d], 2)?;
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
        let (r, d) = (params.num_rows as usize, params.dim as usize);
        if r == 0 || d == 0 {
            return Err(invalid(K, "num_rows and dim must be > 0"));
        }
        check_shape(K, "x_f32", &x_f32, &[r, d], 4)?;
        check_shape(K, "gamma_bf16", &gamma_bf16, &[d], 2)?;
        check_shape(K, "y_bf16", &y_bf16, &[r, d], 2)?;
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
        let (r, d) = (params.num_rows as usize, params.dim as usize);
        if r == 0 || d == 0 {
            return Err(invalid(K, "num_rows and dim must be > 0"));
        }
        check_shape(K, "x", &x, &[r, d], 2)?;
        check_shape(K, "y", &y, &[r, d], 2)?;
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
            return Err(invalid(K, "M, N, and K must be > 0"));
        }
        check_shape(K, "a", &a, &[m, k], 2)?;
        check_shape(K, "w", &w, &[n, k], 2)?;
        check_shape(K, "c", &c, &[m, n], 2)?;

        // Unified zero-cold-start CUDA BF16 Tensor Core / GEMV schedule from `tensa-ops`
        // (`bf16_gemv_nr2`, `bf16_gemm_m16*` TC, zero-cold-start `bf16_gemm_nax` prefill,
        // and `cuBLASLt` only for ultra-wide `lm_head` `n >= 16384`).
        if self.is_cuda
            && let Some(qops) = &self.quant_ops
            && qops.linear_bf16_cuda(enc, a, w, c, m, k, n)?
        {
            return Ok(());
        }

        self.dense_ops
            .linear_bf16(enc, a, w, None, c, m, k, n, true)
    }

    fn encode_linear_pair(
        gemv: &B::Kernel,
        linear: &B::Kernel,
        enc: &mut B::Batch,
        a: B::View<'_>,
        w: B::View<'_>,
        c: B::View<'_>,
        params: InkLinearParams,
    ) -> CoreResult<()> {
        let (m, n) = (params.m as usize, params.n as usize);
        let (kern, grid) = if m == 1 {
            (gemv, (n.div_ceil(4), 1, 1))
        } else {
            (linear, (n.div_ceil(8), m.div_ceil(4), 1))
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(grid, (128, 1, 1))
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
            return Self::encode_linear_pair(
                &self.bf16_gemv_f32,
                &self.bf16_linear_f32,
                enc,
                a,
                w,
                c,
                params,
            );
        }
        if self.is_cuda
            && (m >= 8 || m.saturating_mul(n).saturating_mul(k) >= 65_536)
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
            let has_bias = 0u32;
            enc.set_kernel(nax_f32)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, c)?;
            enc.set_bytes(4, &params.m)?;
            enc.set_bytes(5, &params.k)?;
            enc.set_bytes(6, &params.n)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(8), 1), (128, 1, 1));
        }
        Self::encode_linear_pair(
            &self.bf16_gemv_f32,
            &self.bf16_linear_f32,
            enc,
            a,
            w,
            c,
            params,
        )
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
            return Err(invalid(K, "M, N, and K must be > 0"));
        }
        check_shape(K, "a_f32", &a_f32, &[m, k], 4)?;
        check_shape(K, "w_bf16", &w_bf16, &[n, k], 2)?;
        check_shape(K, "c_f32", &c_f32, &[m, n], 4)?;
        Self::encode_linear_pair(
            &self.f32_bf16w_gemv_f32,
            &self.f32_bf16w_linear_f32,
            enc,
            a_f32,
            w_bf16,
            c_f32,
            params,
        )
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
        let (t, d, nb, nq) = (
            params.num_tokens as usize,
            params.hidden_dim as usize,
            params.num_blocks as usize,
            params.num_queries as usize,
        );
        if t == 0 || d == 0 || nq == 0 || nb > 31 {
            return Err(invalid(
                K,
                format!("invalid attn_res dims: T={t}, D={d}, Q={nq}, blocks={nb}"),
            ));
        }
        if (nb > 0) != blocks_f32.is_some() {
            return Err(invalid(
                K,
                format!(
                    "blocks buffer presence ({}) mismatches num_blocks ({nb})",
                    blocks_f32.is_some()
                ),
            ));
        }
        if let Some(ref bv) = blocks_f32 {
            check_shape(K, "blocks_f32", bv, &[nb, t, d], 4)?;
        }
        check_shape(K, "partial_f32", &partial_f32, &[t, d], 4)?;
        check_shape(K, "queries_f32", &queries_f32, &[nq, d], 4)?;
        check_shape(K, "out_f32", &out_f32, &[nq, t, d], 4)?;
        let blk_view = blocks_f32
            .map(B::reborrow)
            .unwrap_or_else(|| B::reborrow(self.dummy_buf.view()));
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
        let (t, d) = (params.num_tokens as usize, params.hidden_dim as usize);
        if t == 0 || d == 0 {
            return Err(invalid(K, "num_tokens and hidden_dim must be > 0"));
        }
        check_shape(K, "h_f32", &h_f32, &[t, d], 4)?;
        check_shape(K, "m_f32", &m_f32, &[t, d], 4)?;
        check_shape(K, "out_cat_bf16", &out_cat_bf16, &[t, 2, d], 2)?;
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

    #[allow(clippy::too_many_arguments)]
    fn sconv_static_impl(
        k: &'static str,
        kernel: &B::Kernel,
        out_elem_bytes: usize,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        weight_bf16: B::View<'_>,
        state_f32: B::View<'_>,
        y: B::View<'_>,
        params: InkStaticSConvParams,
    ) -> CoreResult<()> {
        let (t, ch, ks) = (
            params.num_tokens as usize,
            params.channels as usize,
            params.kernel_size as usize,
        );
        if t == 0 || ch == 0 || !(1..=8).contains(&ks) {
            return Err(invalid(
                k,
                format!("invalid static sconv params: T={t}, C={ch}, K={ks} (K in 1..=8)"),
            ));
        }
        check_shape(k, "x_bf16", &x_bf16, &[t, ch], 2)?;
        check_shape(k, "weight_bf16", &weight_bf16, &[ch, ks], 2)?;
        check_shape(k, "state_f32", &state_f32, &[ks - 1, ch], 4)?;
        check_shape(k, "y", &y, &[t, ch], out_elem_bytes)?;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, weight_bf16)?;
        enc.set_buffer(2, state_f32)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((ch, 1, 1), (256.min(ch), 1, 1))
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
        Self::sconv_static_impl(
            "Inkling2Kernels::sconv_static_bf16",
            &self.sconv_static_bf16,
            2,
            enc,
            x_bf16,
            weight_bf16,
            state_f32,
            y_bf16,
            params,
        )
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
        Self::sconv_static_impl(
            "Inkling2Kernels::sconv_static_f32",
            &self.sconv_static_f32_out,
            4,
            enc,
            x_bf16,
            weight_bf16,
            state_f32,
            y_f32,
            params,
        )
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
        let (t, nkv, hd, ks) = (
            params.num_tokens as usize,
            params.n_kv_heads as usize,
            params.head_dim as usize,
            params.kernel_size as usize,
        );
        let ch = nkv
            .checked_mul(hd)
            .ok_or_else(|| invalid(K, "n_kv_heads * head_dim overflow"))?;
        if t == 0 || ch == 0 || !(1..=8).contains(&ks) {
            return Err(invalid(
                K,
                format!("invalid dynamic sconv params: T={t}, C={ch}, K={ks} (K in 1..=8)"),
            ));
        }
        check_shape(K, "x_bf16", &x_bf16, &[t, ch], 2)?;
        check_shape(K, "static_w_bf16", &static_w_bf16, &[ks, ch], 2)?;
        check_shape(K, "dyn_w_f32", &dyn_w_f32, &[t, nkv, ks], 4)?;
        check_shape(K, "state_f32", &state_f32, &[ks - 1, ch], 4)?;
        check_shape(K, "y_bf16", &y_bf16, &[t, ch], 2)?;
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
            .ok_or_else(|| invalid(K, "kv stride overflow"))?;
        let max_seq = params.max_seq_len as usize;
        if t == 0 || stride == 0 || (params.start_pos as usize).saturating_add(t) > max_seq {
            return Err(invalid(
                K,
                format!(
                    "invalid kv_append params: T={t}, stride={stride}, start={}, max_seq={max_seq}",
                    params.start_pos
                ),
            ));
        }
        let in_bytes = checked_bytes(K, &[t, stride], 2)?;
        let cache_bytes = checked_bytes(K, &[max_seq, stride], 2)?;
        check_len(K, "k_in", &k_in, in_bytes)?;
        check_len(K, "v_in", &v_in, in_bytes)?;
        check_len(K, "k_cache", &k_cache, cache_bytes)?;
        check_len(K, "v_cache", &v_cache, cache_bytes)?;
        let paged = InkKvAppendPagedParams {
            num_tokens: params.num_tokens,
            n_kv_heads: params.n_kv_heads,
            head_dim: params.head_dim,
            start_pos: params.start_pos,
            capacity: params.max_seq_len,
            page_size: 0,
            num_pages: 0,
            pad: 0,
        };
        enc.set_kernel(&self.kv_append_ring_paged_bf16)?;
        enc.set_buffer(0, k_in)?;
        enc.set_buffer(1, v_in)?;
        enc.set_buffer(2, self.dummy_buf.view())?;
        enc.set_buffer(3, k_cache)?;
        enc.set_buffer(4, v_cache)?;
        enc.set_bytes(5, &paged)?;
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
        let (q_len, kv_len, nh, nkv, hd, dr, ext) = (
            params.q_len as usize,
            params.kv_len as usize,
            params.n_heads as usize,
            params.n_kv_heads as usize,
            params.head_dim as usize,
            params.d_rel as usize,
            params.rel_extent as usize,
        );
        if q_len == 0
            || kv_len == 0
            || nh == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || !(1..=256).contains(&hd)
            || dr == 0
            || ext == 0
        {
            return Err(invalid(
                K,
                format!(
                    "invalid relbias_attn params: q={q_len}, kv={kv_len}, nh={nh}, nkv={nkv}, \
                     hd={hd}, dr={dr}, ext={ext}"
                ),
            ));
        }
        check_shape(K, "q", &q, &[q_len, nh, hd], 2)?;
        check_shape(K, "k_cache", &k_cache, &[kv_len, nkv, hd], 2)?;
        check_shape(K, "v_cache", &v_cache, &[kv_len, nkv, hd], 2)?;
        check_shape(K, "r", &r, &[q_len, nh, dr], 2)?;
        check_shape(K, "p_rel_t", &p_rel_t, &[ext, dr], 2)?;
        check_shape(K, "sink_f32", &sink_f32, &[q_len, nh], 4)?;
        check_shape(K, "out", &out, &[q_len, nh, hd], 2)?;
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
        let (t, ne, tk) = (
            params.num_tokens as usize,
            params.num_experts as usize,
            params.top_k as usize,
        );
        if t == 0 || !(1..=256).contains(&ne) || !(1..=16).contains(&tk) || tk > ne {
            return Err(invalid(
                K,
                format!("invalid router params: T={t}, E={ne} (1..=256), top_k={tk} (1..=16)"),
            ));
        }
        if (params.has_bias != 0) != bias_f32.is_some() {
            return Err(invalid(
                K,
                format!(
                    "bias buffer presence ({}) mismatches has_bias ({})",
                    bias_f32.is_some(),
                    params.has_bias
                ),
            ));
        }
        check_shape(K, "logits_f32", &logits_f32, &[t, ne], 4)?;
        if let Some(ref bv) = bias_f32 {
            check_shape(K, "bias_f32", bv, &[ne], 4)?;
        }
        check_shape(K, "topk_idx_u32", &topk_idx_u32, &[t, tk], 4)?;
        check_shape(K, "topk_w_f32", &topk_w_f32, &[t, tk], 4)?;
        let bias_view = bias_f32
            .map(B::reborrow)
            .unwrap_or_else(|| B::reborrow(self.dummy_buf.view()));
        enc.set_kernel(&self.moe_router_f32)?;
        enc.set_buffer(0, logits_f32)?;
        enc.set_buffer(1, bias_view)?;
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((t, 1, 1), (32, 1, 1))
    }

    #[allow(clippy::too_many_arguments)]
    fn elem3_impl(
        kernel_name: &'static str,
        kernel: &B::Kernel,
        elem_bytes: usize,
        enc: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let req = checked_bytes(kernel_name, &[count], elem_bytes)?;
        check_len(kernel_name, "a", &a, req)?;
        check_len(kernel_name, "b", &b, req)?;
        check_len(kernel_name, "c", &c, req)?;
        let p = InkElemParams {
            count: to_u32(kernel_name, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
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
        Self::elem3_impl(
            "Inkling2Kernels::sigmoid_gate_mul_bf16",
            &self.sigmoid_gate_mul_bf16,
            2,
            enc,
            x,
            gate,
            y,
            count,
        )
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
        let p = AddScaledParams {
            count: to_u32(K, "count", count)?,
            alpha: 1.0,
            beta: 1.0,
        };
        enc.set_kernel(&self.add_scaled_f32)?;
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
        Self::elem3_impl(
            "Inkling2Kernels::add_bf16_round_f32",
            &self.add_bf16_round_f32,
            4,
            enc,
            a,
            b,
            c,
            count,
        )
    }

    /// Converts BF16 -> FP32.
    pub fn bf16_to_f32(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        self.dense_ops.bf16_to_f32(enc, src, dst, count)
    }

    /// Converts FP32 -> BF16.
    pub fn f32_to_bf16(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        self.dense_ops.f32_to_bf16(enc, src, dst, count)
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
        let bf16_count = count
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "copy_f32 count * 2 overflow".to_owned(),
            })?;
        let n_u = to_u32(K, "count", bf16_count)?;
        enc.set_kernel(&self.infer_copy_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &n_u)?;
        enc.dispatch_threads((bf16_count, 1, 1), (256.min(bf16_count), 1, 1))
    }
}
