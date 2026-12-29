//! Backend-generic dense BF16, MLX affine Q4/Q5/Q6/Q8, fused GeGLU, and fused LM-head argmax
//! compute kernels over [`tensa_core::Backend`] (`clade:DES-479`).
//!
//! Works uniformly across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1 NAX) and NVIDIA CUDA (SM80+
//! Tensor Cores) without backend-specific `#[cfg]` branches in downstream model crates.

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DType, DeviceBuffer, DeviceKind, DeviceView,
    GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary, Placement, QuantView, Result,
};

/// Maximum number of threadgroups launched by fused LM-head argmax pass 1.
///
/// Callers allocating scratch partial buffers should allocate `LM_HEAD_ARGMAX_MAX_TGS * 4` bytes
/// each for `partial_vals` (`f32`) and `partial_idxs` (`u32`).
pub const LM_HEAD_ARGMAX_MAX_TGS: usize = 512;

/// Compiled backend-generic `tensa-ops` forward quantized & fused readout kernels.
pub struct SharedQuantOps<B: Backend> {
    is_cuda: bool,
    qmv_affine_packed: B::Kernel,
    qmm_affine_5b: B::Kernel,
    qmm_affine_6b: B::Kernel,
    qmv_geglu_packed: B::Kernel,
    embed_lookup_packed: B::Kernel,
    qmv_lm_head_argmax_packed: B::Kernel,
    qmv_affine_8b: B::Kernel,
    qmv_affine_4b: B::Kernel,
    qmv_affine_4b_nr2: Option<B::Kernel>,
    qmv_lm_head_logits_4b: Option<B::Kernel>,
    qmv_affine_8b_smallm: B::Kernel,
    qmv_affine_4b_smallm: B::Kernel,
    qmv_affine_4b_medm: Option<B::Kernel>,
    qmm_affine_4b_m16_tc: Option<B::Kernel>,
    qmm_affine_8b: B::Kernel,
    qmm_affine_4b: B::Kernel,
    qmm_nax_8b: Option<B::Kernel>,
    qmm_nax_4b: Option<B::Kernel>,
    qmm_nax_4b_bn64: Option<B::Kernel>,
    embed_lookup_q8: B::Kernel,
    embed_lookup_q4: B::Kernel,
    qmv_geglu_8b: B::Kernel,
    qmv_geglu_4b: B::Kernel,
    qmv_geglu_mul_8b: B::Kernel,
    qmv_geglu_mul_4b: B::Kernel,
    qmv_lm_head_argmax_bf16: B::Kernel,
    qmv_lm_head_argmax_8b: B::Kernel,
    qmv_lm_head_argmax_4b: B::Kernel,
    qmv_lm_head_argmax_bf16_masked: Option<B::Kernel>,
    qmv_lm_head_argmax_8b_masked: Option<B::Kernel>,
    qmv_lm_head_argmax_4b_masked: Option<B::Kernel>,
    argmax_reduce_partials_f32: B::Kernel,
    // Shared zero-cold-start dense BF16 GEMV / Tensor Core GEMM pipelines
    // (`dense_bf16.{cu,metal}`).
    bf16_gemv: B::Kernel,
    bf16_gemv_nr2: Option<B::Kernel>,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemv_medm: Option<B::Kernel>,
    bf16_gemm_m16_tc: Option<B::Kernel>,
    bf16_gemm_m16n16_tc: Option<B::Kernel>,
    bf16_gemm_m16n8_tc: Option<B::Kernel>,
    bf16_gemm: B::Kernel,
    bf16_gemm_nax: Option<B::Kernel>,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedQuantOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedQuantOps")
            .field("is_cuda", &self.is_cuda)
            .field("has_qmm_nax_8b", &self.qmm_nax_8b.is_some())
            .field("has_qmm_nax_4b", &self.qmm_nax_4b.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedQuantOps<B> {
    /// Loads and caches all shared quantized/fused kernels from the already-loaded `tensa-ops`
    /// library bound to `dev`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let has_matrix_units = caps.has_matrix_units;
        Ok(Self {
            is_cuda,
            qmv_affine_packed: lib.kernel("qmv_affine_packed")?,
            qmm_affine_5b: lib.kernel("qmm_affine_5b")?,
            qmm_affine_6b: lib.kernel("qmm_affine_6b")?,
            qmv_geglu_packed: lib.kernel("qmv_geglu_packed")?,
            embed_lookup_packed: lib.kernel("embed_lookup_packed")?,
            qmv_lm_head_argmax_packed: lib.kernel("qmv_lm_head_argmax_packed")?,
            qmv_affine_8b: lib.kernel("qmv_affine_8b")?,
            qmv_affine_4b: lib.kernel("qmv_affine_4b")?,
            qmv_affine_4b_nr2: lib.kernel("qmv_affine_4b_nr2").ok(),
            qmv_lm_head_logits_4b: lib.kernel("qmv_lm_head_logits_4b").ok(),
            qmv_affine_8b_smallm: lib.kernel("qmv_affine_8b_smallm")?,
            qmv_affine_4b_smallm: lib.kernel("qmv_affine_4b_smallm")?,
            qmv_affine_4b_medm: lib.kernel("qmv_affine_4b_medm").ok(),
            qmm_affine_4b_m16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("qmm_affine_4b_m16_tc").ok())
                .flatten(),
            qmm_affine_8b: lib.kernel("qmm_affine_8b")?,
            qmm_affine_4b: lib.kernel("qmm_affine_4b")?,
            qmm_nax_8b: has_matrix_units
                .then(|| lib.kernel("qmm_nax_8b").ok())
                .flatten(),
            qmm_nax_4b: has_matrix_units
                .then(|| lib.kernel("qmm_nax_4b").ok())
                .flatten(),
            qmm_nax_4b_bn64: has_matrix_units
                .then(|| lib.kernel("qmm_nax_4b_bn64").ok())
                .flatten(),
            embed_lookup_q8: lib.kernel("embed_lookup_q8")?,
            embed_lookup_q4: lib.kernel("embed_lookup_q4")?,
            qmv_geglu_8b: lib.kernel("qmv_geglu_8b")?,
            qmv_geglu_4b: lib.kernel("qmv_geglu_4b")?,
            qmv_geglu_mul_8b: lib.kernel("qmv_geglu_mul_8b")?,
            qmv_geglu_mul_4b: lib.kernel("qmv_geglu_mul_4b")?,
            qmv_lm_head_argmax_bf16: lib.kernel("qmv_lm_head_argmax_bf16")?,
            qmv_lm_head_argmax_8b: lib.kernel("qmv_lm_head_argmax_8b")?,
            qmv_lm_head_argmax_4b: lib.kernel("qmv_lm_head_argmax_4b")?,
            qmv_lm_head_argmax_bf16_masked: lib.kernel("qmv_lm_head_argmax_bf16_masked").ok(),
            qmv_lm_head_argmax_8b_masked: lib.kernel("qmv_lm_head_argmax_8b_masked").ok(),
            qmv_lm_head_argmax_4b_masked: lib.kernel("qmv_lm_head_argmax_4b_masked").ok(),
            argmax_reduce_partials_f32: lib.kernel("argmax_reduce_partials_f32")?,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemv_nr2: is_cuda.then(|| lib.kernel("bf16_gemv_nr2").ok()).flatten(),
            bf16_gemv_smallm: lib.kernel("bf16_gemv_smallm")?,
            bf16_gemv_medm: is_cuda.then(|| lib.kernel("bf16_gemv_medm").ok()).flatten(),
            bf16_gemm_m16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16_tc").ok())
                .flatten(),
            bf16_gemm_m16n16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16n16_tc").ok())
                .flatten(),
            bf16_gemm_m16n8_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16n8_tc").ok())
                .flatten(),
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_nax: has_matrix_units
                .then(|| lib.kernel("bf16_gemm_nax").ok())
                .flatten(),
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes dense BF16 linear `y[m, n] = x[m, k] @ w[n, k]^T` using `tensa`'s unified
    /// zero-cold-start CUDA Tensor Core + GEMV schedule (`bf16_gemv_nr2` for `m == 1`,
    /// `bf16_gemm_m16{,n16,n8}_tc` for `4 <= m <= 16`, `bf16_gemm_nax` / `bf16_gemm` for
    /// variable-length prefill `m >= 17`, and pre-warmed `cuBLASLt` only for ultra-wide
    /// `n >= 16384` such as `lm_head`).
    ///
    /// Returns `Ok(true)` when the CUDA path encoded the op, or `Ok(false)` on non-CUDA backends
    /// so Metal callers retain their specialized Metal 4 NAX multi-tile / Split-K dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_cuda(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        if !self.is_cuda {
            return Ok(false);
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(true);
        }
        let m_u = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
            kernel: "SharedQuantOps::linear_bf16_cuda",
            reason: format!("m ({m}) exceeds u32"),
        })?;
        let k_u = u32::try_from(k).map_err(|_| BackendError::InvalidArgs {
            kernel: "SharedQuantOps::linear_bf16_cuda",
            reason: format!("k ({k}) exceeds u32"),
        })?;
        let n_u = u32::try_from(n).map_err(|_| BackendError::InvalidArgs {
            kernel: "SharedQuantOps::linear_bf16_cuda",
            reason: format!("n ({n}) exceeds u32"),
        })?;
        let has_bias = 0u32;

        // Pre-warmed `cuBLASLt` BF16 TC ONLY for ultra-wide matrices (`n >= 16384`, e.g. lm_head).
        // All projection matrices (`n < 16384`) use zero-cold-start NVRTC TC kernels so unseen
        // prompt lengths never trigger 58-81 ms `cuBLASLt` heuristic/JIT stalls, and decode
        // buckets `m in 4..=16` run faster than `cuBLASLt` inside pure-kernel CUDA Graphs.
        if m >= 4
            && n >= 16_384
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
            return Ok(true);
        }

        if m == 1 {
            if n >= 1024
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
                enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1))?;
                return Ok(true);
            }
            enc.set_kernel(&self.bf16_gemv)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &k_u)?;
            enc.set_bytes(5, &n_u)?;
            enc.set_bytes(6, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (2..=3).contains(&m) {
            enc.set_kernel(&self.bf16_gemv_smallm)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_bf16)?;
            enc.set_buffer(2, self.dummy_buf.view())?;
            enc.set_buffer(3, y_bf16)?;
            enc.set_bytes(4, &m_u)?;
            enc.set_bytes(5, &k_u)?;
            enc.set_bytes(6, &n_u)?;
            enc.set_bytes(7, &has_bias)?;
            enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=16).contains(&m)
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
            enc.dispatch_threadgroups((n.div_ceil(8), m.div_ceil(16), 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=16).contains(&m)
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
            enc.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (4..=16).contains(&m)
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
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(16), 1), (128, 1, 1))?;
            return Ok(true);
        }

        if (7..=16).contains(&m)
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
            enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))?;
            return Ok(true);
        }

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
            enc.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1))?;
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
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))?;
        }
        Ok(true)
    }

    /// Validates an affine Q4/Q5/Q6/Q8 weight view against input/output dimensions and buffer
    /// sizes.
    fn validate_quant_weight(kernel: &'static str, w: QuantView<'_, B>) -> Result<()> {
        if !matches!(w.bits, 4..=6 | 8) {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "unsupported affine bit width {} (expected 4, 5, 6 or 8)",
                    w.bits
                ),
            });
        }
        if !matches!(w.group_size, 32 | 64 | 128)
            || w.out_dim == 0
            || w.in_dim == 0
            || !w.in_dim.is_multiple_of(w.group_size)
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "invalid quant geometry: out_dim={}, in_dim={}, group_size={}",
                    w.out_dim, w.in_dim, w.group_size
                ),
            });
        }
        let groups = (w.in_dim / w.group_size) as usize;
        let w_need = (w.out_dim as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(w.bits as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "weight byte size overflow".to_owned(),
            })?
            / 8;
        let sb_need = (w.out_dim as usize)
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "scales/biases byte size overflow".to_owned(),
            })?;
        if w.w_q.len_bytes() < w_need
            || w.scales.len_bytes() < sb_need
            || w.biases.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: "quantized weight buffer smaller than declared dimensions".to_owned(),
            });
        }
        Ok(())
    }

    /// Encodes affine-quantized linear projection `out[m, N] = x[m, K] @ dequant(w[N, K])^T`
    /// (`bits` in `{4, 5, 6, 8}`, `group_size` in `{32, 64, 128}`).
    ///
    /// Automatically dispatches `qmv_affine` (`m == 1`), `qmv_affine_smallm` (`2..=4`),
    /// `qmm_nax` (Metal 4 NAX / CUDA SM80+ Tensor Cores), or tiled `qmm_affine`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, geometry, or buffer bounds.
    pub fn linear_affine_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::linear_affine_quantized";
        if m == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        let m_s = m as usize;
        let n_s = w.out_dim as usize;
        let k_s = w.in_dim as usize;
        let x_need = m_s
            .checked_mul(k_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "input byte size overflow".to_owned(),
            })?;
        let y_need = m_s
            .checked_mul(n_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if x.len_bytes() < x_need || out.len_bytes() < y_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }

        if m <= 4 && matches!(w.bits, 5 | 6) {
            batch.set_kernel(&self.qmv_affine_packed)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, out)?;
            batch.set_bytes(5, &w.in_dim)?;
            batch.set_bytes(6, &w.out_dim)?;
            batch.set_bytes(7, &w.group_size)?;
            batch.set_bytes(8, &w.bits)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), m_s, 1), (128, 1, 1));
        }
        let has_bias = 0_u32;
        if m == 1 {
            if w.bits == 4
                && n_s > 8192
                && let Some(lm_pso) = self.qmv_lm_head_logits_4b.as_ref()
            {
                let num_tgs = n_s.div_ceil(64).clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
                let num_tgs_u32 =
                    u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
                        kernel: KERNEL,
                        reason: "num_tgs exceeds u32".to_owned(),
                    })?;
                batch.set_kernel(lm_pso)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, w.biases)?;
                batch.set_buffer(4, out)?;
                batch.set_bytes(5, &w.in_dim)?;
                batch.set_bytes(6, &w.out_dim)?;
                batch.set_bytes(7, &w.group_size)?;
                batch.set_bytes(8, &num_tgs_u32)?;
                return batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1));
            }
            if w.bits == 4
                && !self.is_cuda
                && n_s <= 8192
                && let Some(nr2_pso) = self.qmv_affine_4b_nr2.as_ref()
            {
                batch.set_kernel(nr2_pso)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, w.biases)?;
                batch.set_buffer(4, self.dummy_buf.view())?;
                batch.set_buffer(5, out)?;
                batch.set_bytes(6, &w.in_dim)?;
                batch.set_bytes(7, &w.out_dim)?;
                batch.set_bytes(8, &w.group_size)?;
                batch.set_bytes(9, &has_bias)?;
                return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
            }
            let pso = if w.bits == 8 {
                &self.qmv_affine_8b
            } else {
                &self.qmv_affine_4b
            };
            let rows_per_tg = if self.is_cuda { 8 } else { 16 };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &w.in_dim)?;
            batch.set_bytes(7, &w.out_dim)?;
            batch.set_bytes(8, &w.group_size)?;
            batch.set_bytes(9, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        }

        if self.is_cuda
            && w.bits == 4
            && w.in_dim.is_multiple_of(64)
            && w.group_size >= 32
            && (((4..=32).contains(&m) && n_s >= 4096) || (9..=32).contains(&m))
            && let Some(m16_tc) = self.qmm_affine_4b_m16_tc.as_ref()
        {
            batch.set_kernel(m16_tc)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(32), m_s.div_ceil(16), 1), (128, 1, 1));
        }

        if (2..=4).contains(&m) || (self.is_cuda && w.bits == 4 && (2..=8).contains(&m)) {
            let pso = if w.bits == 8 {
                &self.qmv_affine_8b_smallm
            } else {
                &self.qmv_affine_4b_smallm
            };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
        }

        if self.is_cuda
            && w.bits == 4
            && (9..=16).contains(&m)
            && let Some(medm_pso) = self.qmv_affine_4b_medm.as_ref()
        {
            batch.set_kernel(medm_pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1));
        }

        let use_nax = if self.is_cuda {
            m_s >= 64 && n_s >= 64
        } else {
            m_s >= 4
        };
        if !self.is_cuda
            && w.bits == 4
            && m_s >= 16
            && n_s >= 64
            && w.in_dim.is_multiple_of(64)
            && w.group_size >= 64
            && let Some(nax64) = self.qmm_nax_4b_bn64.as_ref()
        {
            batch.set_kernel(nax64)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(32), 1), (128, 1, 1));
        }
        if use_nax
            && matches!(w.bits, 4 | 8)
            && let Some(nax) = if w.bits == 8 {
                self.qmm_nax_8b.as_ref()
            } else {
                self.qmm_nax_4b.as_ref()
            }
        {
            batch.set_kernel(nax)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_q)?;
            batch.set_buffer(2, w.scales)?;
            batch.set_buffer(3, w.biases)?;
            batch.set_buffer(4, self.dummy_buf.view())?;
            batch.set_buffer(5, out)?;
            batch.set_bytes(6, &m)?;
            batch.set_bytes(7, &w.in_dim)?;
            batch.set_bytes(8, &w.out_dim)?;
            batch.set_bytes(9, &w.group_size)?;
            batch.set_bytes(10, &has_bias)?;
            return if self.is_cuda {
                let m_tile = if w.bits == 4 { 64 } else { 128 };
                batch.dispatch_threadgroups(
                    (n_s.div_ceil(128), m_s.div_ceil(m_tile), 1),
                    (256, 1, 1),
                )
            } else {
                batch.dispatch_threadgroups((n_s.div_ceil(32), m_s.div_ceil(32), 1), (128, 1, 1))
            };
        }

        self.encode_qmm_affine(batch, x, w, out, m, w.out_dim)
    }

    /// Encodes affine-quantized linear projection writing `[m, w.out_dim]` into column slice
    /// `col_offset..col_offset + w.out_dim` of a row-major `[m, out_stride]` BF16 matrix.
    ///
    /// Used by mixed-width fused projections so prefill (`m > 1`) executes one tiled GEMM per
    /// width component instead of `m` single-token matvecs per component.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, geometry, column bounds, or
    /// buffer size mismatches.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_affine_quantized_strided(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        m: u32,
        out_stride: u32,
        col_offset: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::linear_affine_quantized_strided";
        if m == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        if col_offset
            .checked_add(w.out_dim)
            .is_none_or(|end| end > out_stride)
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "column slice {}..+{} exceeds out_stride {}",
                    col_offset, w.out_dim, out_stride
                ),
            });
        }
        if out_stride == w.out_dim && col_offset == 0 {
            return self.linear_affine_quantized(batch, x, w, out, m);
        }
        let m_s = m as usize;
        let k_s = w.in_dim as usize;
        let stride_s = out_stride as usize;
        let x_need = m_s
            .checked_mul(k_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "input byte size overflow".to_owned(),
            })?;
        let y_need = m_s
            .checked_mul(stride_s)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if x.len_bytes() < x_need || out.len_bytes() < y_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required strided BF16 shape".to_owned(),
            });
        }
        let col_byte_off =
            (col_offset as usize)
                .checked_mul(2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: "column byte offset overflow".to_owned(),
                })?;
        if m == 1 {
            let row_bytes =
                (w.out_dim as usize)
                    .checked_mul(2)
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: KERNEL,
                        reason: "output row byte size overflow".to_owned(),
                    })?;
            return self.linear_affine_quantized(
                batch,
                x,
                w,
                out.subslice(col_byte_off, row_bytes)?,
                1,
            );
        }
        let sub_len =
            out.len_bytes()
                .checked_sub(col_byte_off)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: "column offset exceeds output buffer".to_owned(),
                })?;
        self.encode_qmm_affine(
            batch,
            x,
            w,
            out.subslice(col_byte_off, sub_len)?,
            m,
            out_stride,
        )
    }

    fn encode_qmm_affine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        m: u32,
        out_stride: u32,
    ) -> Result<()> {
        let m_s = m as usize;
        let n_s = w.out_dim as usize;
        let has_bias = 0_u32;
        let pso = match w.bits {
            5 => &self.qmm_affine_5b,
            6 => &self.qmm_affine_6b,
            8 => &self.qmm_affine_8b,
            _ => &self.qmm_affine_4b,
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, self.dummy_buf.view())?;
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &m)?;
        batch.set_bytes(7, &w.in_dim)?;
        batch.set_bytes(8, &w.out_dim)?;
        batch.set_bytes(9, &w.group_size)?;
        batch.set_bytes(10, &has_bias)?;
        batch.set_bytes(11, &out_stride)?;
        let tile_n = if self.is_cuda { 64 } else { 32 };
        batch.dispatch_threadgroups((n_s.div_ceil(tile_n), m_s.div_ceil(32), 1), (128, 1, 1))
    }

    fn packed_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        mul: Option<B::View<'_>>,
        out: B::View<'_>,
    ) -> Result<()> {
        let n = if mul.is_some() {
            w.out_dim
        } else {
            w.out_dim / 2
        };
        batch.set_kernel(&self.qmv_geglu_packed)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        let external = u32::from(mul.is_some());
        if let Some(input) = mul {
            batch.set_buffer(4, input)?;
        } else {
            batch.set_buffer(4, self.dummy_buf.view())?;
        }
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &n)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &w.bits)?;
        batch.set_bytes(10, &external)?;
        batch.dispatch_threadgroups(((n as usize).div_ceil(4), 1, 1), (128, 1, 1))
    }

    /// Encodes fused single-token (`M == 1`) affine-quantized gate+up projection + GeGLU:
    /// `out[inter] = gelu_tanh(bf16(gate[inter])) * bf16(up[inter])`, where `w` holds stacked
    /// `[gate; up]` with `w.out_dim == 2 * inter`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `w.out_dim` is odd, unsupported bit width/group
    /// size, or buffer bounds are insufficient.
    pub fn qmv_geglu_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::qmv_geglu_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        if !w.out_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("fused gate_up out_dim must be even, got {}", w.out_dim),
            });
        }
        let inter = w.out_dim / 2;
        if x.len_bytes() < (w.in_dim as usize) * 2 || out.len_bytes() < (inter as usize) * 2 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }

        if matches!(w.bits, 5 | 6) {
            return self.packed_geglu(batch, x, w, None, out);
        }
        let pso = if w.bits == 8 {
            &self.qmv_geglu_8b
        } else {
            &self.qmv_geglu_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &w.in_dim)?;
        batch.set_bytes(6, &inter)?;
        batch.set_bytes(7, &w.group_size)?;
        batch.dispatch_threadgroups(((inter as usize).div_ceil(8), 1, 1), (128, 1, 1))
    }

    /// Encodes fused single-token (`M == 1`) affine-quantized projection + GeGLU elementwise
    /// multiply: `out[n] = gelu_tanh(bf16(dot(x, W[n]))) * bf16(mul_in[n])` (`NR = 1`, 4 rows/TG).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, group size, or buffer
    /// bounds.
    pub fn qmv_geglu_mul_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        mul_in: B::View<'_>,
        out: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::qmv_geglu_mul_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        let n_s = w.out_dim as usize;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || mul_in.len_bytes() < n_s * 2
            || out.len_bytes() < n_s * 2
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }
        if matches!(w.bits, 5 | 6) {
            return self.packed_geglu(batch, x, w, Some(mul_in), out);
        }
        let pso = if w.bits == 8 {
            &self.qmv_geglu_mul_8b
        } else {
            &self.qmv_geglu_mul_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, mul_in)?;
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1))
    }

    /// Encodes affine-quantized (`Q4`/`Q5`/`Q6`/`Q8`) embedding lookup `out[seq_len, D] =
    /// dequant(table[ids])
    /// * scale`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid weight geometry or buffer bounds.
    pub fn embed_lookup_affine_quantized(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        seq_len: u32,
        scale: f32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::embed_lookup_affine_quantized";
        if seq_len == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        let out_need = (seq_len as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if ids.len_bytes() < (seq_len as usize) * 4 || out.len_bytes() < out_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "ids or output buffer smaller than required shape".to_owned(),
            });
        }

        let packed = matches!(w.bits, 5 | 6);
        let pso = if packed {
            &self.embed_lookup_packed
        } else if w.bits == 8 {
            &self.embed_lookup_q8
        } else {
            &self.embed_lookup_q4
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, ids)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &seq_len)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &scale)?;
        if packed {
            batch.set_bytes(10, &w.bits)?;
        }
        batch.dispatch_threads((w.in_dim as usize, seq_len as usize, 1), (256, 1, 1))
    }

    /// Encodes 2-pass fused BF16 LM-head matvec + argmax directly into `out_idx[0]` (`u32`),
    /// avoiding materialization of `[vocab]` logits in VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on empty dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_bf16";
        if vocab == 0 || k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("vocab and k must be positive, got vocab={vocab}, k={k}"),
            });
        }
        let w_need = (vocab as usize)
            .checked_mul(k as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "weight byte size overflow".to_owned(),
            })?;
        let num_tgs = (vocab as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (k as usize) * 2
            || w.len_bytes() < w_need
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required LM-head argmax shape".to_owned(),
            });
        }

        batch.set_kernel(&self.qmv_lm_head_argmax_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, B::reborrow(partial_vals))?;
        batch.set_buffer(3, B::reborrow(partial_idxs))?;
        batch.set_bytes(4, &k)?;
        batch.set_bytes(5, &vocab)?;
        batch.set_bytes(6, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;

        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Encodes 2-pass fused affine-quantized (`Q4`/`Q5`/`Q6`/`Q8`) LM-head matvec + argmax directly
    /// into `out_idx[0]` (`u32`), avoiding materialization of `[vocab]` logits in VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported quantization spec or undersized
    /// buffers.
    pub fn lm_head_argmax_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        let num_tgs = (w.out_dim as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required LM-head argmax shape".to_owned(),
            });
        }

        let packed = matches!(w.bits, 5 | 6);
        let pso = if packed {
            &self.qmv_lm_head_argmax_packed
        } else if w.bits == 8 {
            &self.qmv_lm_head_argmax_8b
        } else {
            &self.qmv_lm_head_argmax_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, B::reborrow(partial_vals))?;
        batch.set_buffer(5, B::reborrow(partial_idxs))?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &num_tgs_u32)?;
        if packed {
            batch.set_bytes(10, &w.bits)?;
        }
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;

        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Returns `true` when fused `allow_mask` sparse LM-head argmax kernels are available for the
    /// requested weight format (`bits = None` for BF16, `Some(4)` or `Some(8)` for affine Q4/Q8).
    #[must_use]
    pub const fn has_masked_lm_head_argmax(&self, bits: Option<u32>) -> bool {
        match bits {
            None => self.qmv_lm_head_argmax_bf16_masked.is_some(),
            Some(8) => self.qmv_lm_head_argmax_8b_masked.is_some(),
            Some(4) => self.qmv_lm_head_argmax_4b_masked.is_some(),
            _ => false,
        }
    }

    /// Encodes 2-pass fused BF16 LM-head matvec + argmax with sparse `allow_mask` bit-skipping
    /// (`clade:DES-541` #I8), skipping all HBM weight loads for disallowed vocabulary rows.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unavailable or buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_bf16_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_bf16_masked";
        let Some(ref pso) = self.qmv_lm_head_argmax_bf16_masked else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "masked BF16 LM-head argmax unavailable on this backend".to_owned(),
            });
        };
        let mask_bytes = (vocab as usize).div_ceil(32) * 4;
        let num_tgs = (vocab as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if vocab == 0
            || k == 0
            || allow_mask.len_bytes() < mask_bytes
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required masked LM-head argmax shape".to_owned(),
            });
        }
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, allow_mask)?;
        batch.set_buffer(3, B::reborrow(partial_vals))?;
        batch.set_buffer(4, B::reborrow(partial_idxs))?;
        batch.set_bytes(5, &k)?;
        batch.set_bytes(6, &vocab)?;
        batch.set_bytes(7, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;
        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Encodes 2-pass fused Q4/Q8 LM-head matvec + argmax with sparse `allow_mask` bit-skipping
    /// (`clade:DES-541` #I8), skipping entire CTAs and weight rows denied by `tensa-guidance`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unavailable or buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_quantized_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_quantized_masked";
        Self::validate_quant_weight(KERNEL, w)?;
        let pso = match w.bits {
            8 => self.qmv_lm_head_argmax_8b_masked.as_ref(),
            4 => self.qmv_lm_head_argmax_4b_masked.as_ref(),
            _ => None,
        };
        let Some(pso) = pso else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "masked Q{} LM-head argmax unavailable on this backend",
                    w.bits
                ),
            });
        };
        let mask_bytes = (w.out_dim as usize).div_ceil(32) * 4;
        let num_tgs = (w.out_dim as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || allow_mask.len_bytes() < mask_bytes
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required masked LM-head argmax shape".to_owned(),
            });
        }
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, allow_mask)?;
        batch.set_buffer(5, B::reborrow(partial_vals))?;
        batch.set_buffer(6, B::reborrow(partial_idxs))?;
        batch.set_bytes(7, &w.in_dim)?;
        batch.set_bytes(8, &w.out_dim)?;
        batch.set_bytes(9, &w.group_size)?;
        batch.set_bytes(10, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;
        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    fn encode_argmax_reduce(
        &self,
        batch: &mut B::Batch,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        batch.set_kernel(&self.argmax_reduce_partials_f32)?;
        batch.set_buffer(0, partial_vals)?;
        batch.set_buffer(1, partial_idxs)?;
        batch.set_buffer(2, out_idx)?;
        batch.set_bytes(3, &count)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }
}
