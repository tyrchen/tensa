//! Dense BF16 and affine-quantized linear, embedding, fused QMV-GeGLU, and LM-head argmax
//! dispatch wrappers on [`Gemma4Kernels`].

use tensa_core::{BackendError, DeviceBuffer, KernelEncoder, QuantView, Result as CoreResult};

use super::{Gemma4Backend, Gemma4Kernels};
use crate::weights::LinearWeight;

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Encodes BF16 matrix multiply `out[m, n] = x[m, k] @ w[n, k]^T` via shared `tensa-ops`
    /// (Metal 4 NAX multi-tile + Split-K on Apple Silicon; SM80+ 146 TFLOPS Tensor Core on CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> CoreResult<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let m_s = m as usize;
        let n_s = n as usize;
        let k_s = k as usize;
        let has_bias = 0_u32;

        if self.is_cuda {
            // Unified zero-cold-start CUDA BF16 Tensor Core / GEMV schedule from `tensa-ops`
            // (`bf16_gemv_nr2`, `bf16_gemm_m16*` TC, zero-cold-start `bf16_gemm_nax` prefill,
            // and `cuBLASLt` only for ultra-wide `lm_head` `n >= 16384`).
            let _ = self
                .quant_ops
                .linear_bf16_cuda(batch, x, w, out, m_s, k_s, n_s)?;
            return Ok(());
        }

        if m_s == 1 {
            if let Some(nr2) = &self.bf16_gemv_nr2 {
                batch.set_kernel(nr2)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w)?;
                batch.set_buffer(2, out)?;
                batch.set_bytes(3, &k)?;
                batch.set_bytes(4, &n)?;
                return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
            }
            batch.set_kernel(&self.bf16_gemv)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &k)?;
            batch.set_bytes(5, &n)?;
            batch.set_bytes(6, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1));
        }
        if (2..=4).contains(&m_s) {
            batch.set_kernel(&self.bf16_gemv_smallm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups((n_s.div_ceil(8), 1, 1), (128, 1, 1));
        }

        // Apple Silicon Metal 4 NAX multi-tile + Split-K selection (matching `tensa-ops::metal`)
        if let Some(nax_32) = &self.bf16_gemm_nax {
            let (pso, grid) = if m_s <= 8
                && k_s >= 256
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm8
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(8), 1))
            } else if m_s <= 16
                && n_s <= 1024
                && k_s >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm16
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(16), 1))
            } else if m_s <= 16
                && let Some(p) = &self.bf16_gemm_nax_bm16
            {
                (p, (n_s.div_ceil(64), m_s.div_ceil(16), 1))
            } else if m_s <= 32
                && n_s <= 1024
                && k_s >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm32
            {
                (p, (n_s.div_ceil(16), m_s.div_ceil(32), 1))
            } else if m_s <= 32
                && n_s <= 4096
                && let Some(p) = &self.bf16_gemm_nax_bm32_bn32
            {
                (p, (n_s.div_ceil(32), m_s.div_ceil(32), 1))
            } else if m_s >= 64
                && n_s >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm64
            {
                (p, (n_s.div_ceil(64), m_s.div_ceil(64), 1))
            } else {
                (nax_32, (n_s.div_ceil(64), m_s.div_ceil(32), 1))
            };
            batch.set_kernel(pso)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w)?;
            batch.set_buffer(2, self.dummy_buf.view())?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &m)?;
            batch.set_bytes(5, &k)?;
            batch.set_bytes(6, &n)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups(grid, (128, 1, 1));
        }

        // Metal 2.4 / Metal 3 (`simdgroup_bfloat8x8` on Metal 3.1+, `simdgroup_float8x8` on Metal
        // 2.4)
        let (pso, grid) = if m_s >= 64
            && n_s >= 64
            && (m_s.is_multiple_of(64) || m_s % 64 > 32)
            && let Some(p) = &self.bf16_gemm_bm64
        {
            (p, (n_s.div_ceil(64), m_s.div_ceil(64), 1))
        } else if m_s >= 17
            && n_s >= 64
            && let Some(p) = &self.bf16_gemm_bm32_bn64
        {
            (p, (n_s.div_ceil(64), m_s.div_ceil(32), 1))
        } else {
            (&self.bf16_gemm, (n_s.div_ceil(32), m_s.div_ceil(32), 1))
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, self.dummy_buf.view())?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &m)?;
        batch.set_bytes(5, &k)?;
        batch.set_bytes(6, &n)?;
        batch.set_bytes(7, &has_bias)?;
        batch.dispatch_threadgroups(grid, (128, 1, 1))
    }

    /// Encodes forward linear projection `out[m, n] = x[m, k] @ W[n, k]^T` for either a BF16
    /// buffer or an MLX affine `Q4`/`Q5`/`Q6`/`Q8` quantized weight (`clade:DES-479`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_weight_fwd(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        out: B::View<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Bf16(buf) => self.linear_bf16(batch, x, buf.view(), out, m, n, k),
            LinearWeight::Mixed(parts) => {
                if parts.is_empty()
                    || parts.iter().any(|q| q.in_dim != k)
                    || parts
                        .iter()
                        .try_fold(0u32, |sum, q| sum.checked_add(q.out_dim))
                        != Some(n)
                {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_weight_fwd",
                        reason: "mixed projection shape mismatch".into(),
                    });
                }
                if m == 0 {
                    return Ok(());
                }
                // Each component writes its own columns in the row-major [m, n] output using a
                // single QMV (m == 1) or strided tiled QMM (m > 1) dispatch per component.
                let mut col_offset = 0u32;
                for part in parts {
                    self.quant_ops.linear_affine_quantized_strided(
                        batch,
                        B::reborrow(x),
                        part.as_view(),
                        B::reborrow(out),
                        m,
                        n,
                        col_offset,
                    )?;
                    col_offset = col_offset.checked_add(part.out_dim).ok_or_else(|| {
                        BackendError::InvalidArgs {
                            kernel: "linear_weight_fwd",
                            reason: "mixed projection column offset overflow".into(),
                        }
                    })?;
                }
                Ok(())
            }
            LinearWeight::Quant(qw) => {
                self.quant_ops
                    .linear_affine_quantized(batch, x, qw.as_view(), out, m)
            }
            LinearWeight::Marlin(mw) => {
                self.quant_ops
                    .linear_marlin_affine(batch, x, mw.as_view(), out, m)
            }
        }
    }

    /// Encodes backward input-gradient projection `dx[m, k] = beta * dx + alpha * dy[m, n] @
    /// W[n, k]` for either a BF16 buffer or a zero-materialization affine `Q4`/`Q8` weight
    /// (`clade:RES-233`, P1 QLoRA).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_weight_bwd(
        &self,
        batch: &mut B::Batch,
        dy: B::View<'_>,
        w: &LinearWeight<B>,
        dx: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "linear_weight_bwd",
                reason: "mixed and Marlin-repacked projections only support linear forward passes"
                    .into(),
            }),
            LinearWeight::Bf16(buf) => {
                self.train_ops
                    .bf16_gemm_nn(batch, dy, buf.view(), dx, m, n, k, alpha, beta, false)
            }
            LinearWeight::Quant(qw) => {
                let qv: QuantView<'_, B> = qw.as_view();
                self.train_ops
                    .qmm_nn_bf16(batch, dy, qv, dx, m, alpha, beta)
            }
        }
    }

    /// Encodes scaled embedding lookup for either BF16 or MLX affine `Q4`/`Q5`/`Q6`/`Q8` embedding
    /// tables.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_weight_scaled(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        table: &LinearWeight<B>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        vocab: u32,
        scale: f32,
    ) -> CoreResult<()> {
        match table {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "embed_weight_scaled",
                reason: "mixed and Marlin-repacked projections only support linear forward passes"
                    .into(),
            }),
            LinearWeight::Bf16(buf) => {
                self.embed_gather_scaled(batch, ids, buf.view(), out, s, d, vocab, scale)
            }
            LinearWeight::Quant(qw) => self.quant_ops.embed_lookup_affine_quantized(
                batch,
                ids,
                qw.as_view(),
                out,
                s,
                scale,
            ),
        }
    }

    /// Encodes single-token fused quantized gate+up GeGLU when `w` is affine quantized and `m ==
    /// 1`. Returns `Ok(true)` if encoded fused, `Ok(false)` if caller should run linear +
    /// `geglu_split`.
    pub fn try_qmv_geglu_weight(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        out: B::View<'_>,
        m: u32,
    ) -> CoreResult<bool> {
        if m != 1 {
            return Ok(false);
        }
        let LinearWeight::Quant(qw) = w else {
            return Ok(false);
        };
        self.quant_ops
            .qmv_geglu_quantized(batch, x, qw.as_view(), out)?;
        Ok(true)
    }

    /// Encodes single-token fused quantized PLE gate + GeGLU multiply (`NR = 1`, 4 rows/TG) when
    /// `w` is affine quantized and `m == 1`.
    pub fn try_qmv_geglu_mul_weight(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        mul_in: B::View<'_>,
        out: B::View<'_>,
        m: u32,
    ) -> CoreResult<bool> {
        if m != 1 {
            return Ok(false);
        }
        let LinearWeight::Quant(qw) = w else {
            return Ok(false);
        };
        self.quant_ops
            .qmv_geglu_mul_quantized(batch, x, qw.as_view(), mul_in, out)?;
        Ok(true)
    }

    /// Encodes fused LM-head matvec + argmax directly into `out_idx[0]` (`u32`) for BF16 or
    /// affine `Q4`/`Q5`/`Q6`/`Q8` weights, avoiding `[vocab]` logits materialization on greedy
    /// decode.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax",
                reason: "mixed and Marlin-repacked projections only support linear forward passes"
                    .into(),
            }),
            LinearWeight::Bf16(buf) => self.quant_ops.lm_head_argmax_bf16(
                batch,
                x,
                buf.view(),
                partial_vals,
                partial_idxs,
                out_idx,
                vocab,
                k,
            ),
            LinearWeight::Quant(qw) => self.quant_ops.lm_head_argmax_quantized(
                batch,
                x,
                qw.as_view(),
                partial_vals,
                partial_idxs,
                out_idx,
            ),
        }
    }

    /// Returns `true` when fused `allow_mask` sparse LM-head argmax is supported for `w`.
    #[must_use]
    pub const fn has_masked_lm_head_argmax(&self, w: &LinearWeight<B>) -> bool {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => false,
            LinearWeight::Bf16(_) => self.quant_ops.has_masked_lm_head_argmax(None),
            LinearWeight::Quant(qw) => self.quant_ops.has_masked_lm_head_argmax(Some(qw.bits)),
        }
    }

    /// Encodes sparse `tensa-guidance` masked LM-head argmax (`clade:DES-541` #I8) skipping HBM
    /// loads for all disallowed vocabulary rows.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: &LinearWeight<B>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> CoreResult<()> {
        match w {
            LinearWeight::Mixed(_) | LinearWeight::Marlin(_) => Err(BackendError::InvalidArgs {
                kernel: "lm_head_argmax_masked",
                reason: "mixed and Marlin-repacked projections do not support masked argmax".into(),
            }),
            LinearWeight::Bf16(buf) => self.quant_ops.lm_head_argmax_bf16_masked(
                batch,
                x,
                buf.view(),
                allow_mask,
                partial_vals,
                partial_idxs,
                out_idx,
                vocab,
                k,
            ),
            LinearWeight::Quant(qw) => self.quant_ops.lm_head_argmax_quantized_masked(
                batch,
                x,
                qw.as_view(),
                allow_mask,
                partial_vals,
                partial_idxs,
                out_idx,
            ),
        }
    }
}
