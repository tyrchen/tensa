//! Model-private Metal & CUDA kernel handles and typed launchers for `tensa-inkling2`
//! (`clade:DES-525`, `clade:RES-289`).

use std::{fmt, sync::Arc};

use tensa_core::{
    Backend, BackendError, DeviceBuffer, KernelEncoder, KernelLibrary, Placement,
    Result as CoreResult,
};
use tensa_ops::SharedNvfpOps;

#[cfg(any(target_os = "macos", target_os = "ios"))]
include!(concat!(env!("OUT_DIR"), "/inkling2_metallib.rs"));

/// Embedded CUDA source bundle for `tensa-inkling2` model-private kernels.
#[cfg(feature = "cuda")]
pub const INKLING2_CUDA_BUNDLE: tensa_core::CudaSourceBundle = tensa_core::CudaSourceBundle {
    name: "inkling2_ops.cu",
    prelude_name: "common.cuh",
    prelude: tensa_ops::TENSA_CUDA_PRELUDE,
    sources: &[("inkling2_ops.cu", include_str!("../cuda/inkling2_ops.cu"))],
};

/// Uniform parameters for `inkling2_embed_norm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkEmbedNormParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden dimension `D`.
    pub hidden_dim: u32,
    /// Vocabulary row count.
    pub vocab_size: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Uniform parameters for RMSNorm kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkRmsNormParams {
    /// Row count.
    pub num_rows: u32,
    /// Inner dimension.
    pub dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for dense linear projections (`[M, K] @ [N, K]^T`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkLinearParams {
    /// Batch rows `M`.
    pub m: u32,
    /// Output width `N`.
    pub n: u32,
    /// Input width `K`.
    pub k: u32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_attn_res_mix_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkAttnResParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// Number of committed blocks (`0..=31`).
    pub num_blocks: u32,
    /// Query count (`1`, `3`, or `4`).
    pub num_queries: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_message_gate_prep_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMsgGateParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for static short causal convolution (`inv_scale = 1 / sqrt(K + 1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkStaticSConvParams {
    /// Sequence length `T`.
    pub num_tokens: u32,
    /// Channel count `C`.
    pub channels: u32,
    /// Kernel size `K` (`4`).
    pub kernel_size: u32,
    /// Residual scaling factor `1 / sqrt(K + 1)`.
    pub inv_scale: f32,
}

/// Uniform parameters for dynamic short causal convolution (`inv_scale = 1 / sqrt(2K + 1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkDynamicSConvParams {
    /// Sequence length `T`.
    pub num_tokens: u32,
    /// KV head count.
    pub n_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Kernel size `K` (`4`).
    pub kernel_size: u32,
    /// Residual scaling factor `1 / sqrt(2 * K + 1)`.
    pub inv_scale: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_kv_append_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkKvAppendParams {
    /// Number of new tokens `T`.
    pub num_tokens: u32,
    /// KV head count.
    pub n_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Write starting position.
    pub start_pos: u32,
    /// Allocated cache capacity.
    pub max_seq_len: u32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_relbias_attn_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkRelBiasAttnParams {
    /// Query length `T`.
    pub q_len: u32,
    /// Valid KV cache length including current tokens.
    pub kv_len: u32,
    /// Absolute position of query `0`.
    pub q_offset: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of KV heads.
    pub n_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Relative projection width `d_rel`.
    pub d_rel: u32,
    /// Relative position extent `rel_extent`.
    pub rel_extent: u32,
    /// Sliding window size (`0` for Full attention).
    pub swa_window: u32,
    /// `1 / sqrt(head_dim)`.
    pub scale: f32,
}

/// Uniform parameters for `inkling2_moe_router_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMoeRouterParams {
    /// Token count `T`.
    pub num_tokens: u32,
    /// Expert count `E` (`<= 256`).
    pub num_experts: u32,
    /// Active experts per token `K` (`<= 16`).
    pub top_k: u32,
    /// Non-zero when score correction bias is applied.
    pub has_bias: u32,
    /// Routing weight multiplier (`8.0`).
    pub route_scale: f32,
    /// Normalization denominator epsilon (`1e-20`).
    pub norm_eps: f32,
}

/// Uniform parameters for 1D elementwise glue kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkElemParams {
    /// Element count.
    pub count: u32,
    /// Padding (`0`).
    pub pad0: u32,
    /// Padding (`0`).
    pub pad1: u32,
    /// Padding (`0`).
    pub pad2: u32,
}

/// Backend extension loading both `tensa-ops` shared NVFP/MXFP kernels and `tensa-inkling2`
/// model-private kernels generically across Metal and CUDA.
pub trait Inkling2Backend: Backend {
    /// Loads [`SharedNvfpOps`] and [`Inkling2Kernels`] bound to this GPU context.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_inkling2_ops(
        self: &Arc<Self>,
    ) -> CoreResult<(SharedNvfpOps<Self>, Inkling2Kernels<Self>)>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Inkling2Backend for tensa_metal::MetalContext {
    fn load_inkling2_ops(
        self: &Arc<Self>,
    ) -> CoreResult<(SharedNvfpOps<Self>, Inkling2Kernels<Self>)> {
        let shared_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        let nvfp_ops = SharedNvfpOps::from_library(self.as_ref(), shared_lib.library())?;
        let ink_lib = self.load_tiered_library(&INKLING2_METALLIB)?;
        let kernels = Inkling2Kernels::from_library(self.as_ref(), &ink_lib)?;
        Ok((nvfp_ops, kernels))
    }
}

#[cfg(feature = "cuda")]
impl Inkling2Backend for tensa_cuda::CudaContext {
    fn load_inkling2_ops(
        self: &Arc<Self>,
    ) -> CoreResult<(SharedNvfpOps<Self>, Inkling2Kernels<Self>)> {
        let shared_lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        let nvfp_ops = SharedNvfpOps::from_library(self.as_ref(), shared_lib.library())?;
        let ink_lib = self.load_source_bundle(&INKLING2_CUDA_BUNDLE)?;
        let kernels = Inkling2Kernels::from_library(self.as_ref(), &ink_lib)?;
        Ok((nvfp_ops, kernels))
    }
}

/// Pre-compiled model-private GPU kernels for `tensa-inkling2`.
pub struct Inkling2Kernels<B: Backend> {
    embed_norm_bf16: B::Kernel,
    rmsnorm_f32_to_bf16: B::Kernel,
    unweighted_rmsnorm_bf16: B::Kernel,
    bf16_linear_bf16: B::Kernel,
    bf16_linear_f32: B::Kernel,
    f32_bf16w_linear_f32: B::Kernel,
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
    bf16_to_f32: B::Kernel,
    f32_to_bf16: B::Kernel,
    copy_f32: B::Kernel,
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
        Ok(Self {
            embed_norm_bf16: lib.kernel("inkling2_embed_norm_bf16")?,
            rmsnorm_f32_to_bf16: lib.kernel("inkling2_rmsnorm_f32_to_bf16")?,
            unweighted_rmsnorm_bf16: lib.kernel("inkling2_unweighted_rmsnorm_bf16")?,
            bf16_linear_bf16: lib.kernel("inkling2_bf16_linear_bf16")?,
            bf16_linear_f32: lib.kernel("inkling2_bf16_linear_f32")?,
            f32_bf16w_linear_f32: lib.kernel("inkling2_f32_bf16w_linear_f32")?,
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
            bf16_to_f32: lib.kernel("inkling2_bf16_to_f32")?,
            f32_to_bf16: lib.kernel("inkling2_f32_to_bf16")?,
            copy_f32: lib.kernel("inkling2_copy_f32")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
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
        enc.set_kernel(&self.embed_norm_bf16)?;
        enc.set_buffer(0, token_ids)?;
        enc.set_buffer(1, embed)?;
        enc.set_buffer(2, gamma)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((params.num_tokens as usize, 1, 1), (32, 1, 1))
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
        enc.set_kernel(&self.rmsnorm_f32_to_bf16)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, gamma_bf16)?;
        enc.set_buffer(2, y_bf16)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((params.num_rows as usize, 1, 1), (32, 1, 1))
    }

    /// Encodes weightless per-head RMSNorm on BF16 tensor (used for `V`).
    pub fn unweighted_rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        params: InkRmsNormParams,
    ) -> CoreResult<()> {
        enc.set_kernel(&self.unweighted_rmsnorm_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((params.num_rows as usize, 1, 1), (32, 1, 1))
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
        enc.set_kernel(&self.bf16_linear_bf16)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            ((params.n as usize).div_ceil(4), params.m as usize, 1),
            (128, 1, 1),
        )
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
        enc.set_kernel(&self.bf16_linear_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            ((params.n as usize).div_ceil(4), params.m as usize, 1),
            (128, 1, 1),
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
        enc.set_kernel(&self.f32_bf16w_linear_f32)?;
        enc.set_buffer(0, a_f32)?;
        enc.set_buffer(1, w_bf16)?;
        enc.set_buffer(2, c_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            ((params.n as usize).div_ceil(4), params.m as usize, 1),
            (128, 1, 1),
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
        if params.num_blocks > 31 {
            return Err(BackendError::InvalidArgs {
                kernel: "Inkling2Kernels::attn_res_mix_f32",
                reason: format!("num_blocks {} exceeds kernel limit 31", params.num_blocks),
            });
        }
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
        enc.dispatch_threadgroups(
            (params.num_queries as usize, params.num_tokens as usize, 1),
            (32, 1, 1),
        )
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
        enc.set_kernel(&self.message_gate_prep_bf16)?;
        enc.set_buffer(0, h_f32)?;
        enc.set_buffer(1, m_f32)?;
        enc.set_buffer(2, out_cat_bf16)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((params.num_tokens as usize, 1, 1), (32, 1, 1))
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
        let p = InkElemParams {
            count: count as u32,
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
    /// Propagates backend encoding errors.
    pub fn sconv_static_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        weight_bf16: B::View<'_>,
        state_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        params: InkStaticSConvParams,
    ) -> CoreResult<()> {
        let ch = params.channels as usize;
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
    /// Propagates backend encoding errors.
    pub fn sconv_static_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        weight_bf16: B::View<'_>,
        state_f32: B::View<'_>,
        y_f32: B::View<'_>,
        params: InkStaticSConvParams,
    ) -> CoreResult<()> {
        let ch = params.channels as usize;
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
        let ch = (params.n_kv_heads as usize) * (params.head_dim as usize);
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
        let stride = (params.n_kv_heads as usize) * (params.head_dim as usize);
        enc.set_kernel(&self.kv_append_bf16)?;
        enc.set_buffer(0, k_in)?;
        enc.set_buffer(1, v_in)?;
        enc.set_buffer(2, k_cache)?;
        enc.set_buffer(3, v_cache)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads(
            (stride, params.num_tokens as usize, 1),
            (256.min(stride), 1, 1),
        )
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
        enc.set_kernel(&self.relbias_attn_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_cache)?;
        enc.set_buffer(2, v_cache)?;
        enc.set_buffer(3, r)?;
        enc.set_buffer(4, p_rel_t)?;
        enc.set_buffer(5, sink_f32)?;
        enc.set_buffer(6, out)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.q_len as usize, 1),
            (32, 1, 1),
        )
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
        if params.num_experts > 256 || params.top_k > 16 {
            return Err(BackendError::InvalidArgs {
                kernel: "Inkling2Kernels::moe_router_f32",
                reason: format!(
                    "router limits exceeded: E={} (max 256), top_k={} (max 16)",
                    params.num_experts, params.top_k
                ),
            });
        }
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
        enc.dispatch_threadgroups((params.num_tokens as usize, 1, 1), (32, 1, 1))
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
        let p = InkElemParams {
            count: count as u32,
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
        let p = InkElemParams {
            count: count as u32,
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

    /// Converts BF16 -> FP32.
    pub fn bf16_to_f32(
        &self,
        enc: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        let p = InkElemParams {
            count: count as u32,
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
        let p = InkElemParams {
            count: count as u32,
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
        if count == 0 {
            return Ok(());
        }
        let p = InkElemParams {
            count: count as u32,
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

#[cfg(test)]
mod abi_tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn test_should_pin_inkling2_uniform_struct_abi_layouts() {
        assert_eq!(size_of::<InkEmbedNormParams>(), 16);
        assert_eq!(align_of::<InkEmbedNormParams>(), 4);
        assert_eq!(size_of::<InkRmsNormParams>(), 16);
        assert_eq!(size_of::<InkLinearParams>(), 16);
        assert_eq!(size_of::<InkAttnResParams>(), 24);
        assert_eq!(offset_of!(InkAttnResParams, eps), 16);
        assert_eq!(size_of::<InkMsgGateParams>(), 16);
        assert_eq!(size_of::<InkStaticSConvParams>(), 16);
        assert_eq!(size_of::<InkDynamicSConvParams>(), 24);
        assert_eq!(size_of::<InkKvAppendParams>(), 24);
        assert_eq!(size_of::<InkRelBiasAttnParams>(), 40);
        assert_eq!(offset_of!(InkRelBiasAttnParams, scale), 36);
        assert_eq!(size_of::<InkMoeRouterParams>(), 24);
        assert_eq!(offset_of!(InkMoeRouterParams, norm_eps), 20);
        assert_eq!(size_of::<InkElemParams>(), 16);
    }
}
