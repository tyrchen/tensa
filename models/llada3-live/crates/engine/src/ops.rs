//! Backend-generic `tensa-ops` kernel bundle for `tensa-llada3-live` (`clade:RFC-175`,
//! `clade:DES-598`).
//!
//! Zero model-private shaders: every compute kernel is resolved from `tensa-ops` identically on
//! Apple Metal (Metal 2/3/4 NAX) and NVIDIA CUDA (SM80+ Tensor Cores).
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceKind, KernelEncoder, KernelLibrary, Placement,
    Result as CoreResult,
};
use tensa_ops::{
    ActivationDType, SharedAudioInferOps, SharedDeltaAttnOps, SharedInferOps, SharedLinearWeight,
    SharedMlaOps, SharedMoeRouterOps, SharedQuantOps, SharedRopeShiftOps, SharedSwiGluMoeOps,
};

/// Backend extension loading the shared `tensa-ops` library generically across Metal and CUDA.
pub trait Llada3Backend: Backend {
    /// Loads all shared `tensa-ops` compute pipelines bound to `self`.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_llada3_ops(self: &Arc<Self>) -> CoreResult<Llada3Ops<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl Llada3Backend for tensa_metal::MetalContext {
    fn load_llada3_ops(self: &Arc<Self>) -> CoreResult<Llada3Ops<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        Llada3Ops::from_library(self.as_ref(), lib.library())
    }
}

#[cfg(feature = "cuda")]
impl Llada3Backend for tensa_cuda::CudaContext {
    fn load_llada3_ops(self: &Arc<Self>) -> CoreResult<Llada3Ops<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        Llada3Ops::from_library(self.as_ref(), lib.library())
    }
}

/// Complete zero-allocation handle bundle of `tensa-ops` compute pipelines for `LLaDA3.0-Live`.
pub struct Llada3Ops<B: Backend> {
    /// MLX-Affine Q4/Q8 & Marlin linear, embedding, and fused LM-head argmax ops.
    pub quant: SharedQuantOps<B>,
    /// Shared Qwen3-style GQA / RMSNorm / RoPE / SwiGLU / Residual inference ops (BF16).
    pub infer: SharedInferOps<B>,
    /// Shared AuT Conv2d / Windowed MHA / SnakeBeta / CausalConv1d / CausalTransConv1d audio ops.
    pub audio: SharedAudioInferOps<B>,
    /// Shared Multi-Head Latent Attention (compressed latent KV + interleaved RoPE + head gate).
    pub mla: SharedMlaOps<B>,
    /// Shared KDA & BiKDA linear attention ops.
    pub kda: SharedDeltaAttnOps<B>,
    /// Shared RoPE Delta KV Reindex ops (half-split & interleaved).
    pub rope_shift: SharedRopeShiftOps<B>,
    /// Shared Sigmoid + Bias group-limited Top-K MoE router & GPU logits Top-K.
    pub router: SharedMoeRouterOps<B>,
    /// Shared zero-sync BF16 / Q4 SwiGLU MoE ops.
    pub swiglu_moe: SharedSwiGluMoeOps<B>,
    bf16_gemv: B::Kernel,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemm: B::Kernel,
    bf16_gemm_nax: Option<B::Kernel>,
    f32_gemv: B::Kernel,
    f32_gemm: B::Kernel,
    f32_gemm_nax: Option<B::Kernel>,
    layernorm_f32: B::Kernel,
    rmsnorm_f32: B::Kernel,
    swiglu_f32: B::Kernel,
    f32_to_bf16: B::Kernel,
    bf16_to_f32: B::Kernel,
    embed_lookup_bf16: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    swiglu_bf16: B::Kernel,
    add_scaled_bf16: B::Kernel,
    dummy_buf: B::Buffer,
    is_cuda: bool,
}

impl<B: Backend> fmt::Debug for Llada3Ops<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Llada3Ops")
            .field("has_bf16_nax", &self.bf16_gemm_nax.is_some())
            .field("is_cuda", &self.is_cuda)
            .finish_non_exhaustive()
    }
}

fn to_u32(name: &'static str, v: usize) -> CoreResult<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel: name,
        reason: format!("dimension {v} exceeds u32"),
    })
}

impl<B: Backend> Llada3Ops<B> {
    /// Resolves all pipelines from an already-loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> CoreResult<Self> {
        let caps = dev.caps();
        let has_matrix = caps.has_matrix_units;
        let is_cuda = caps.kind == DeviceKind::Cuda;
        Ok(Self {
            quant: SharedQuantOps::from_library(dev, lib)?,
            infer: SharedInferOps::from_library(lib, ActivationDType::Bf16)?,
            audio: SharedAudioInferOps::from_library(lib, ActivationDType::Bf16)?,
            mla: SharedMlaOps::from_library(lib)?,
            kda: SharedDeltaAttnOps::from_library(lib)?,
            rope_shift: SharedRopeShiftOps::from_library(lib)?,
            router: SharedMoeRouterOps::from_library(dev, lib)?,
            swiglu_moe: SharedSwiGluMoeOps::from_library(dev, lib)?,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemv_smallm: lib.kernel("bf16_gemv_smallm")?,
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_nax: has_matrix
                .then(|| lib.kernel("bf16_gemm_nax").ok())
                .flatten(),
            f32_gemv: lib.kernel("f32_gemv")?,
            f32_gemm: lib.kernel("f32_gemm")?,
            f32_gemm_nax: has_matrix
                .then(|| lib.kernel("f32_gemm_nax").ok())
                .flatten(),
            layernorm_f32: lib.kernel("layernorm_f32")?,
            rmsnorm_f32: lib.kernel("rmsnorm_f32")?,
            swiglu_f32: lib.kernel("swiglu_f32")?,
            f32_to_bf16: lib.kernel("f32_to_bf16")?,
            bf16_to_f32: lib.kernel("bf16_to_f32")?,
            embed_lookup_bf16: lib.kernel("embed_lookup_bf16")?,
            rmsnorm_bf16: lib.kernel("rmsnorm_bf16")?,
            swiglu_bf16: lib.kernel("swiglu_bf16")?,
            add_scaled_bf16: lib.kernel("add_scaled_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
            is_cuda,
        })
    }

    /// Returns `true` when running on NVIDIA CUDA.
    #[must_use]
    pub const fn is_cuda(&self) -> bool {
        self.is_cuda
    }

    /// Encodes `y[m, n] = x[m, k] @ w[n, k]^T` across BF16, MLX affine Q4/Q8, or CUDA Marlin.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn linear_weight(
        &self,
        enc: &mut B::Batch,
        w: &SharedLinearWeight<B>,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        m: usize,
    ) -> CoreResult<()> {
        w.linear_bf16_with(
            enc,
            &self.quant,
            x_bf16,
            y_bf16,
            m,
            |b, x, wv, y, m, k, n| self.linear_bf16(b, x, wv, y, m, k, n),
        )
    }

    /// Encodes dense BF16 linear `y[m, n] = x[m, k] @ w[n, k]^T`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> CoreResult<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if self
            .quant
            .linear_bf16_cuda(enc, x_bf16, w_bf16, y_bf16, m, k, n)?
        {
            return Ok(());
        }
        let m_u = to_u32("linear_bf16.m", m)?;
        let k_u = to_u32("linear_bf16.k", k)?;
        let n_u = to_u32("linear_bf16.n", n)?;
        let has_bias = 0u32;

        if m == 1 {
            enc.set_kernel(&self.bf16_gemv)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &k_u)?;
            enc.set_bytes(5, &n_u)?;
            enc.set_bytes(6, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))
        } else if (2..=4).contains(&m) {
            enc.set_kernel(&self.bf16_gemv_smallm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1))
        } else if let Some(ref nax) = self.bf16_gemm_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            enc.set_kernel(&self.bf16_gemm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
        }
    }

    /// Encodes BF16 token embedding lookup `out[T, D] = embed[ids[t], :]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_bf16(
        &self,
        enc: &mut B::Batch,
        ids_u32: B::View<'_>,
        embed_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
    ) -> CoreResult<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let s_u = to_u32("embed_bf16.s", seq_len)?;
        let d_u = to_u32("embed_bf16.d", embed_dim)?;
        let v_u = to_u32("embed_bf16.v", vocab_size)?;
        let scale = 1.0_f32;
        enc.set_kernel(&self.embed_lookup_bf16)?;
        enc.set_buffer(0, ids_u32)?;
        enc.set_buffer(1, embed_bf16)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &s_u)?;
        enc.set_bytes(4, &d_u)?;
        enc.set_bytes(5, &v_u)?;
        enc.set_bytes(6, &scale)?;
        enc.dispatch_threadgroups((embed_dim.div_ceil(64), seq_len.div_ceil(4), 1), (64, 4, 1))
    }

    /// Encodes BF16 RMSNorm `y[T, D] = rmsnorm(x[T, D], eps) * w[D]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> CoreResult<()> {
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("rmsnorm_bf16.d", dim)?;
        enc.set_kernel(&self.rmsnorm_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w_bf16)?;
        enc.set_buffer(2, y_bf16)?;
        enc.set_bytes(3, &d_u)?;
        enc.set_bytes(4, &eps)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes BF16 elementwise SwiGLU `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn swiglu_bf16(
        &self,
        enc: &mut B::Batch,
        gate_bf16: B::View<'_>,
        up_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("swiglu_bf16.n", count)?;
        enc.set_kernel(&self.swiglu_bf16)?;
        enc.set_buffer(0, gate_bf16)?;
        enc.set_buffer(1, up_bf16)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes in-place residual add `dst[i] += scale * src[i]` in BF16.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn add_scaled_bf16(
        &self,
        enc: &mut B::Batch,
        dst_bf16: B::View<'_>,
        src_bf16: B::View<'_>,
        count: usize,
        scale: f32,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("add_scaled_bf16.n", count)?;
        enc.set_kernel(&self.add_scaled_bf16)?;
        enc.set_buffer(0, B::reborrow(dst_bf16))?;
        enc.set_buffer(1, src_bf16)?;
        enc.set_buffer(2, dst_bf16)?;
        enc.set_bytes(3, &scale)?;
        enc.set_bytes(4, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes dense FP32 linear `y[m, n] = x[m, k] @ w[n, k]^T [+ bias[n]]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_f32<'a>(
        &'a self,
        enc: &mut B::Batch,
        x_f32: B::View<'a>,
        w_f32: B::View<'a>,
        bias_f32: Option<B::View<'a>>,
        y_f32: B::View<'a>,
        m: usize,
        k: usize,
        n: usize,
    ) -> CoreResult<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let m_u = to_u32("linear_f32.m", m)?;
        let k_u = to_u32("linear_f32.k", k)?;
        let n_u = to_u32("linear_f32.n", n)?;
        let (has_bias, bias_view) = match bias_f32 {
            Some(b) => (1u32, b),
            None => (0u32, self.dummy_buf.view()),
        };
        if m == 1 {
            enc.set_kernel(&self.f32_gemv)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, w_f32)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, y_f32)?;
            enc.set_bytes(4, &k_u)?;
            enc.set_bytes(5, &n_u)?;
            enc.set_bytes(6, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))
        } else if let Some(ref nax) = self.f32_gemm_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, w_f32)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, y_f32)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else {
            enc.set_kernel(&self.f32_gemm)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, w_f32)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, y_f32)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
        }
    }

    /// Encodes FP32 RMSNorm `y[rows, cols] = rmsnorm(x, eps) * w`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32(
        &self,
        enc: &mut B::Batch,
        x_f32: B::View<'_>,
        w_f32: B::View<'_>,
        y_f32: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> CoreResult<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r_u = to_u32("rmsnorm_f32.rows", rows)?;
        let c_u = to_u32("rmsnorm_f32.cols", cols)?;
        let has_w = 1u32;
        enc.set_kernel(&self.rmsnorm_f32)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, w_f32)?;
        enc.set_buffer(2, y_f32)?;
        enc.set_bytes(3, &r_u)?;
        enc.set_bytes(4, &c_u)?;
        enc.set_bytes(5, &eps)?;
        enc.set_bytes(6, &has_w)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Encodes FP32 LayerNorm `y[rows, cols] = layernorm(x, eps) * w + b`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f32(
        &self,
        enc: &mut B::Batch,
        x_f32: B::View<'_>,
        w_f32: B::View<'_>,
        b_f32: B::View<'_>,
        y_f32: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> CoreResult<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r_u = to_u32("layernorm_f32.rows", rows)?;
        let c_u = to_u32("layernorm_f32.cols", cols)?;
        let has_affine = 1u32;
        enc.set_kernel(&self.layernorm_f32)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, w_f32)?;
        enc.set_buffer(2, b_f32)?;
        enc.set_buffer(3, y_f32)?;
        enc.set_bytes(4, &r_u)?;
        enc.set_bytes(5, &c_u)?;
        enc.set_bytes(6, &eps)?;
        enc.set_bytes(7, &has_affine)?;
        enc.dispatch_threadgroups((rows, 1, 1), (128, 1, 1))
    }

    /// Encodes FP32 split SwiGLU `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn swiglu_f32(
        &self,
        enc: &mut B::Batch,
        gate_f32: B::View<'_>,
        up_f32: B::View<'_>,
        out_f32: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("swiglu_f32.n", count)?;
        enc.set_kernel(&self.swiglu_f32)?;
        enc.set_buffer(0, gate_f32)?;
        enc.set_buffer(1, up_f32)?;
        enc.set_buffer(2, out_f32)?;
        enc.set_bytes(3, &n_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes elementwise FP32 -> BF16 cast.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn f32_to_bf16(
        &self,
        enc: &mut B::Batch,
        src_f32: B::View<'_>,
        dst_bf16: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("f32_to_bf16.n", count)?;
        enc.set_kernel(&self.f32_to_bf16)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_bf16)?;
        enc.set_bytes(2, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes elementwise BF16 -> FP32 cast.
    ///
    /// # Errors
    ///
    /// Propagates kernel dispatch errors.
    pub fn bf16_to_f32(
        &self,
        enc: &mut B::Batch,
        src_bf16: B::View<'_>,
        dst_f32: B::View<'_>,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("bf16_to_f32.n", count)?;
        enc.set_kernel(&self.bf16_to_f32)?;
        enc.set_buffer(0, src_bf16)?;
        enc.set_buffer(1, dst_f32)?;
        enc.set_bytes(2, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Returns a 64-byte zeroed dummy GPU buffer view for unused optional kernel bindings.
    #[must_use]
    pub fn dummy_view(&self) -> B::View<'_> {
        self.dummy_buf.view()
    }
}
