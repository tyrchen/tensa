//! Backend-generic `tensa-ops` kernel bundle and dense BF16 glue dispatchers for
//! `tensa-nemotron` (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Zero model-private shaders: every compute kernel is loaded from `tensa-ops` identically on
//! Apple Metal (Metal 2/3/4 NAX) and NVIDIA CUDA (SM80+ Tensor Cores).
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, DeviceKind, DeviceView, GemmDescriptor, GemmLayout,
    KernelEncoder, KernelLibrary, Placement, Result as CoreResult,
};
use tensa_ops::{
    SharedKvRotOps, SharedMamba2Ops, SharedMoeRouterOps, SharedNopeAttnOps, SharedNvfpOps,
    SharedQuantOps, SharedRelu2MoeOps,
};

/// Backend extension loading the shared `tensa-ops` library generically across Metal and CUDA.
pub trait NemotronBackend: Backend {
    /// Loads all shared `tensa-ops` compute pipelines bound to `self`.
    ///
    /// # Errors
    ///
    /// Propagates shader library compilation or kernel lookup errors.
    fn load_nemotron_ops(self: &Arc<Self>) -> CoreResult<NemotronOps<Self>>;
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl NemotronBackend for tensa_metal::MetalContext {
    fn load_nemotron_ops(self: &Arc<Self>) -> CoreResult<NemotronOps<Self>> {
        let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(self))?;
        NemotronOps::from_library(self.as_ref(), lib.library())
    }
}

#[cfg(feature = "cuda")]
impl NemotronBackend for tensa_cuda::CudaContext {
    fn load_nemotron_ops(self: &Arc<Self>) -> CoreResult<NemotronOps<Self>> {
        let lib = tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(self))?;
        NemotronOps::from_library(self.as_ref(), lib.library())
    }
}

/// Complete zero-allocation handle bundle of `tensa-ops` compute pipelines for `NemotronH`.
pub struct NemotronOps<B: Backend> {
    /// MLX-Affine Q4/Q8 linear, embedding, and fused LM-head argmax ops.
    pub quant: SharedQuantOps<B>,
    /// NVFP4 `[1,16]` & MXFP8 `[1,32]` linear + MoE down ops.
    pub nvfp: SharedNvfpOps<B>,
    /// Mamba-2 Conv1d+SiLU, `T=1` SSM step, Chunked SSD, and `MambaRMSNormGated` ops.
    pub mamba2: SharedMamba2Ops<B>,
    /// Warp-parallel Sigmoid + `e_score_correction_bias` Top-K MoE router.
    pub router: SharedMoeRouterOps<B>,
    /// 2-matrix ReLU² MoE (BF16 / NVFP4 / MXFP8 / MLX-Q4/Q8) and standalone `relu2`.
    pub relu2_moe: SharedRelu2MoeOps<B>,
    /// NoPE GQA FlashAttention & Split-KV FlashDecoding (BF16 & RotQ4 KV).
    pub nope_attn: SharedNopeAttnOps<B>,
    /// 4-bit Walsh-Hadamard rotated KV compression & FWHT ops.
    pub kv_rot: SharedKvRotOps<B>,
    // Shared BF16 primitives from `tensa-ops` (`dense_bf16.{metal,cu}`)
    bf16_gemv: B::Kernel,
    bf16_gemv_nr2: Option<B::Kernel>,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemv_medm: Option<B::Kernel>,
    bf16_gemm_m16_tc: Option<B::Kernel>,
    bf16_gemm_m16n16_tc: Option<B::Kernel>,
    bf16_gemm_m16n8_tc: Option<B::Kernel>,
    bf16_gemm: B::Kernel,
    bf16_gemm_nax: Option<B::Kernel>,
    embed_lookup_bf16: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    add_rmsnorm_bf16: B::Kernel,
    add_rmsnorm_fp4_bf16: Option<B::Kernel>,
    add_scaled_bf16: B::Kernel,
    f32_to_bf16: B::Kernel,
    bf16_to_f32: B::Kernel,
    dummy_buf: B::Buffer,
    pub(crate) is_cuda: bool,
}

impl<B: Backend> fmt::Debug for NemotronOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NemotronOps")
            .field("has_bf16_nax", &self.bf16_gemm_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> NemotronOps<B> {
    /// Resolves all pipelines from an already-loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> CoreResult<Self> {
        let caps = dev.caps();
        let has_matrix = caps.has_matrix_units;
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let nvfp = SharedNvfpOps::from_library(dev, lib)?;
        let has_sm120_w4a4 = nvfp.has_sm120_w4a4();
        Ok(Self {
            quant: SharedQuantOps::from_library(dev, lib)?,
            nvfp,
            mamba2: SharedMamba2Ops::from_library(dev, lib)?,
            router: SharedMoeRouterOps::from_library(dev, lib)?,
            relu2_moe: SharedRelu2MoeOps::from_library(lib)?,
            nope_attn: SharedNopeAttnOps::from_library(lib)?,
            kv_rot: SharedKvRotOps::from_library(dev, lib)?,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemv_nr2: is_cuda.then(|| lib.kernel("bf16_gemv_nr2").ok()).flatten(),
            bf16_gemv_smallm: lib.kernel("bf16_gemv_smallm")?,
            bf16_gemv_medm: is_cuda.then(|| lib.kernel("bf16_gemv_medm").ok()).flatten(),
            bf16_gemm_m16_tc: (is_cuda && has_matrix)
                .then(|| lib.kernel("bf16_gemm_m16_tc").ok())
                .flatten(),
            bf16_gemm_m16n16_tc: (is_cuda && has_matrix)
                .then(|| lib.kernel("bf16_gemm_m16n16_tc").ok())
                .flatten(),
            bf16_gemm_m16n8_tc: (is_cuda && has_matrix)
                .then(|| lib.kernel("bf16_gemm_m16n8_tc").ok())
                .flatten(),
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_nax: has_matrix
                .then(|| lib.kernel("bf16_gemm_nax").ok())
                .flatten(),
            embed_lookup_bf16: lib.kernel("embed_lookup_bf16")?,
            rmsnorm_bf16: lib.kernel("rmsnorm_bf16")?,
            add_rmsnorm_bf16: lib.kernel("add_rmsnorm_bf16")?,
            add_rmsnorm_fp4_bf16: has_sm120_w4a4
                .then(|| lib.kernel("add_rmsnorm_fp4_bf16").ok())
                .flatten(),
            add_scaled_bf16: lib.kernel("add_scaled_bf16")?,
            f32_to_bf16: lib.kernel("f32_to_bf16")?,
            bf16_to_f32: lib.kernel("bf16_to_f32")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
            is_cuda,
        })
    }

    /// Returns `true` when this kernel bundle targets NVIDIA CUDA.
    #[must_use]
    pub const fn is_cuda(&self) -> bool {
        self.is_cuda
    }

    /// Encodes BF16 embedding lookup `out[T, D] = embed[ids[t], :]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on overflow or undersized buffers.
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
        let m_u = to_u32("linear_bf16.m", m)?;
        let k_u = to_u32("linear_bf16.k", k)?;
        let n_u = to_u32("linear_bf16.n", n)?;
        let has_bias = 0u32;

        // Pre-warmed `cuBLASLt` BF16 Tensor Core fast path on CUDA for:
        // 1. Ultra-wide fixed projections (`m >= 4 && n >= 16384`, e.g. `lm_head` N=131072), AND
        // 2. Startup-prewarmed fixed CUDA Graph decode buckets (`m in {4, 8, 16} && n >= 128`),
        //    which run NVIDIA SASS Split-K Tensor Core kernels inside captured decode graphs with
        //    ZERO runtime JIT stall (while variable-length prefill `m > 16` stays on
        //    zero-cold-start NVRTC `bf16_gemm_nax` / `bf16_gemm` to avoid 58-81 ms heuristic JIT
        //    stalls!).
        if self.is_cuda
            && ((m >= 4 && n >= 16_384) || (matches!(m, 4 | 8 | 16) && n >= 128))
            && enc.try_encode_gemm(
                B::reborrow(x_bf16),
                B::reborrow(w_bf16),
                None,
                B::reborrow(y_bf16),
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

        if m == 1 {
            if self.is_cuda
                && n >= 1024
                && let Some(ref nr2) = self.bf16_gemv_nr2
            {
                enc.set_kernel(nr2)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w_bf16)?;
                enc.set_buffer(2, self.dummy_buf.view())?;
                enc.set_buffer(3, y_bf16)?;
                enc.set_bytes(4, &k_u)?;
                enc.set_bytes(5, &n_u)?;
                enc.set_bytes(6, &has_bias)?;
                return enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
            }
            enc.set_kernel(&self.bf16_gemv)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &k_u)?;
            enc.set_bytes(5, &n_u)?;
            enc.set_bytes(6, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))
        } else if (self.is_cuda && (2..=3).contains(&m)) || (!self.is_cuda && (2..=4).contains(&m))
        {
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
        } else if self.is_cuda
            && (4..=16).contains(&m)
            && (64..256).contains(&n)
            && k.is_multiple_of(64)
            && let Some(ref m16n8_tc) = self.bf16_gemm_m16n8_tc
        {
            enc.set_kernel(m16n8_tc)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(8), m.div_ceil(16), 1), (128, 1, 1))
        } else if self.is_cuda
            && (4..=16).contains(&m)
            && (256..3_072).contains(&n)
            && k.is_multiple_of(64)
            && let Some(ref m16n16_tc) = self.bf16_gemm_m16n16_tc
        {
            enc.set_kernel(m16n16_tc)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), 1), (128, 1, 1))
        } else if self.is_cuda
            && (4..=16).contains(&m)
            && n >= 256
            && k.is_multiple_of(64)
            && let Some(ref m16_tc) = self.bf16_gemm_m16_tc
        {
            enc.set_kernel(m16_tc)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(16), 1), (128, 1, 1))
        } else if self.is_cuda
            && (7..=16).contains(&m)
            && n < 16_384
            && let Some(ref medm) = self.bf16_gemv_medm
        {
            enc.set_kernel(medm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))
        } else if self.is_cuda {
            // Zero-cold-start NVRTC Tensor Core BF16 GEMMs (`bf16_gemm_nax` 128x128x32 3-stage
            // `cp.async` + 1-sync `bf16_gemm` 32x64x32): eliminates 58-81ms `cuBLASLt` lazy cubin
            // JIT stalls on first-seen prompt lengths and keeps CUDA Graph capture 100% pure-kernel
            // with zero child-graph overhead.
            if let Some(ref nax) = self.bf16_gemm_nax
                && m >= 128
                && n >= 512
            {
                enc.set_kernel(nax)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w_bf16)?;
                enc.set_buffer(2, self.dummy_buf.view())?;
                enc.set_buffer(3, y_bf16)?;
                enc.set_bytes(4, &m_u)?;
                enc.set_bytes(5, &k_u)?;
                enc.set_bytes(6, &n_u)?;
                enc.set_bytes(7, &has_bias)?;
                enc.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1))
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
                enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
            }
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

    /// Encodes BF16 RMSNorm `y[rows, d] = rmsnorm(x, eps) * weight`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero `d` or overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> CoreResult<()> {
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("rmsnorm_bf16.d", d)?;
        enc.set_kernel(&self.rmsnorm_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w_bf16)?;
        enc.set_buffer(2, y_bf16)?;
        enc.set_bytes(3, &d_u)?;
        enc.set_bytes(4, &eps)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes fused scaled residual add + RMSNorm:
    /// `res_out = a + scale * b`, `norm_out = rmsnorm(res_out, eps) * weight`.
    /// `res_out` may safely alias `a`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        b_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        res_out_bf16: B::View<'_>,
        norm_out_bf16: B::View<'_>,
        scale: f32,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> CoreResult<()> {
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("add_rmsnorm_bf16.d", d)?;
        enc.set_kernel(&self.add_rmsnorm_bf16)?;
        enc.set_buffer(0, a_bf16)?;
        enc.set_buffer(1, b_bf16)?;
        enc.set_buffer(2, w_bf16)?;
        enc.set_buffer(3, res_out_bf16)?;
        enc.set_buffer(4, norm_out_bf16)?;
        enc.set_bytes(5, &scale)?;
        enc.set_bytes(6, &d_u)?;
        enc.set_bytes(7, &eps)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Fused scaled residual add + RMSNorm + optional SM120a NVFP4 dynamic per-row quantization
    /// into `fp4_out` (`[pk | sf | row_scale]`).
    ///
    /// Returns `Ok(true)` if `fp4_out` was populated in the fused pass, or `Ok(false)` when it
    /// fell back to BF16-only [`Self::add_rmsnorm_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on overflow or undersized `fp4_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_opt_fp4_bf16(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        b_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        res_out_bf16: B::View<'_>,
        norm_out_bf16: B::View<'_>,
        fp4_out: Option<B::View<'_>>,
        scale: f32,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> CoreResult<bool> {
        if rows == 0 {
            return Ok(false);
        }
        let align256 = |n: usize| (n + 255) & !255;
        let pk_len = align256(rows.saturating_mul(d / 2));
        let sf_len = align256(rows.saturating_mul(d / 16));
        let rs_len = align256(rows.saturating_mul(4));
        let fp4_need = pk_len + sf_len + rs_len;
        if let (Some(k_fp4), Some(fp4_buf)) = (&self.add_rmsnorm_fp4_bf16, fp4_out)
            && self.nvfp.has_sm120_w4a4()
            && d > 0
            && d <= 4096
            && d.is_multiple_of(64)
            && fp4_buf.len_bytes() >= fp4_need
        {
            let d_u = to_u32("add_rmsnorm_fp4_bf16.d", d)?;
            let out_pk = fp4_buf.subslice(0, pk_len)?;
            let out_sf = fp4_buf.subslice(pk_len, sf_len)?;
            let out_rs = fp4_buf.subslice(pk_len + sf_len, rs_len)?;
            enc.set_kernel(k_fp4)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, b_bf16)?;
            enc.set_buffer(2, w_bf16)?;
            enc.set_buffer(3, res_out_bf16)?;
            enc.set_buffer(4, norm_out_bf16)?;
            enc.set_buffer(5, out_pk)?;
            enc.set_buffer(6, out_sf)?;
            enc.set_buffer(7, out_rs)?;
            enc.set_bytes(8, &scale)?;
            enc.set_bytes(9, &d_u)?;
            enc.set_bytes(10, &eps)?;
            enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;
            return Ok(true);
        }
        self.add_rmsnorm_bf16(
            enc,
            a_bf16,
            b_bf16,
            w_bf16,
            res_out_bf16,
            norm_out_bf16,
            scale,
            rows,
            d,
            eps,
        )?;
        Ok(false)
    }

    /// Encodes `dst = a + scale * b` in BF16 (supports `dst == a`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow.
    pub fn add_scaled_bf16(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        b_bf16: B::View<'_>,
        dst_bf16: B::View<'_>,
        scale: f32,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("add_scaled_bf16.count", count)?;
        enc.set_kernel(&self.add_scaled_bf16)?;
        enc.set_buffer(0, a_bf16)?;
        enc.set_buffer(1, b_bf16)?;
        enc.set_buffer(2, dst_bf16)?;
        enc.set_bytes(3, &scale)?;
        enc.set_bytes(4, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Converts FP32 buffer to BF16.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow.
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
        let n_u = to_u32("f32_to_bf16.count", count)?;
        enc.set_kernel(&self.f32_to_bf16)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_bf16)?;
        enc.set_bytes(2, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Converts BF16 buffer to FP32.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on count overflow.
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
        let n_u = to_u32("bf16_to_f32.count", count)?;
        enc.set_kernel(&self.bf16_to_f32)?;
        enc.set_buffer(0, src_bf16)?;
        enc.set_buffer(1, dst_f32)?;
        enc.set_bytes(2, &n_u)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }
}

fn to_u32(kernel: &'static str, v: usize) -> CoreResult<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("dimension {v} exceeds u32::MAX"),
    })
}
