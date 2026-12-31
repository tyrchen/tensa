//! Linear projection dispatchers on [`SharedQuantOps`]: Marlin affine Q4/Q8, dense BF16 CUDA,
//! and MLX affine Q4/Q5/Q6/Q8 (contiguous and strided).

use tensa_core::{
    Backend, BackendError, DType, DeviceBuffer, DeviceView, GemmDescriptor, GemmLayout,
    KernelEncoder, QuantView, Result,
};

use super::{LM_HEAD_ARGMAX_MAX_TGS, MarlinAffineParams, MarlinAffineView, SharedQuantOps};

impl<B: Backend> SharedQuantOps<B> {
    /// Encodes unified Marlin tile-repacked affine Q4/Q8 linear projection
    /// `out[m, N] = x[m, K] @ dequant(w_marlin)^T`:
    /// - On CUDA SM80+: `marlin_affine_q{4,8}_gemv_b1` (`m == 1`), `m16_tc` (`2..=32`), `64x128_tc`
    ///   (`m > 32`) hitting Tensor Core throughput.
    /// - On Metal: `marlin_affine_q{4,8}_gemm_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry, unsupported bits, or missing
    /// backend kernels.
    pub fn linear_marlin_affine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinAffineView<'_, B>,
        out: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::linear_marlin_affine";
        if m == 0 {
            return Ok(());
        }
        if !matches!(w.bits, 4 | 8)
            || !matches!(w.group_size, 32 | 64 | 128)
            || w.out_dim == 0
            || w.in_dim == 0
            || !w.n_pad.is_multiple_of(16)
            || !w.k_pad.is_multiple_of(64)
            || w.n_pad < w.out_dim
            || w.k_pad < w.in_dim
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("invalid MarlinAffineView: {w:?}"),
            });
        }
        let m_s = m as usize;
        let n_s = w.out_dim as usize;
        let k_s = w.in_dim as usize;
        let num_nt = (w.n_pad as usize) / 16;
        let num_kt = (w.k_pad as usize) / 64;
        let w_need = num_nt * num_kt * 32 * 16 * if w.bits == 8 { 2 } else { 1 };
        let sb_need = num_nt * num_kt * 8 * 16;
        if x.len_bytes() < m_s * k_s * 2
            || out.len_bytes() < m_s * n_s * 2
            || w.w_marlin.len_bytes() < w_need
            || w.sb_marlin.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "Marlin affine buffer smaller than declared tile geometry".to_owned(),
            });
        }

        let p = MarlinAffineParams {
            m_dim: m,
            n_dim: w.out_dim,
            k_dim: w.in_dim,
            n_pad: w.n_pad,
            k_pad: w.k_pad,
            bits: w.bits,
            group_size: w.group_size,
            pad0: 0,
        };

        if self.is_cuda {
            let is_q8 = w.bits == 8;
            if m == 1 {
                let kern = if is_q8 {
                    self.marlin_q8_gemv_b1.as_ref()
                } else {
                    self.marlin_q4_gemv_b1.as_ref()
                }
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: "Marlin Q4/Q8 GEMV CUDA kernel unavailable".to_owned(),
                })?;
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch.dispatch_threadgroups((num_nt, 1, 1), (256, 1, 1));
            }
            let ctas_64x128 = n_s.div_ceil(128).saturating_mul(m_s.div_ceil(64));
            let ctas_64x64 = n_s.div_ceil(64).saturating_mul(m_s.div_ceil(64));
            let ctas_32x64 = n_s.div_ceil(64).saturating_mul(m_s.div_ceil(32));
            if m >= 192
                && ctas_64x128 >= 324
                && let Some(kern) = if is_q8 {
                    self.marlin_q8_64x128_tc.as_ref()
                } else {
                    self.marlin_q4_64x128_tc.as_ref()
                }
            {
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(128), m_s.div_ceil(64), 1), (256, 1, 1));
            }
            if m >= 48
                && ctas_64x64 >= 216
                && let Some(kern) = if is_q8 {
                    self.marlin_q8_64x64_tc.as_ref()
                } else {
                    self.marlin_q4_64x64_tc.as_ref()
                }
            {
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(64), 1), (128, 1, 1));
            }
            if m >= 24
                && ctas_32x64 >= 80
                && let Some(kern) = if is_q8 {
                    self.marlin_q8_32x64_tc.as_ref()
                } else {
                    self.marlin_q4_32x64_tc.as_ref()
                }
            {
                batch.set_kernel(kern)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &p)?;
                return batch
                    .dispatch_threadgroups((n_s.div_ceil(64), m_s.div_ceil(32), 1), (128, 1, 1));
            }
            let kern = if is_q8 {
                self.marlin_q8_m16_tc.as_ref()
            } else {
                self.marlin_q4_m16_tc.as_ref()
            }
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "Marlin Q4/Q8 m16 TC CUDA kernel unavailable".to_owned(),
            })?;
            batch.set_kernel(kern)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &p)?;
            return batch
                .dispatch_threadgroups((n_s.div_ceil(32), m_s.div_ceil(16), 1), (128, 1, 1));
        }

        let kern = if w.bits == 8 {
            self.marlin_q8_metal.as_ref()
        } else {
            self.marlin_q4_metal.as_ref()
        }
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "Marlin Q4/Q8 Metal kernel unavailable".to_owned(),
        })?;
        batch.set_kernel(kern)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_marlin)?;
        batch.set_buffer(2, w.sb_marlin)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &p)?;
        batch.dispatch_threadgroups((num_nt, m_s, 1), (32, 1, 1))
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

        if (4..=8).contains(&m) && n < 16_384 {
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

        if (9..=16).contains(&m)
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

        // On wide SM80/SM120 GPUs (e.g. 188-SM Blackwell), `qmv_affine_4b_smallm` (`M = 2..=8`,
        // `ceil(N/8)` CTAs) and `qmv_affine_4b_medm` (`M = 9..=16`, `ceil(N/4)` CTAs) issue
        // 512 B coalesced contiguous bursts per warp and achieve ~1.2 TB/s vs `m16_tc`'s
        // 32 B/row strided loads (~430 GB/s at `M <= 16`, `clade:RES-312`). Dispatch `m16_tc`
        // for `M >= 17` (overridable via `TENSA_Q4_M16_TC_MIN_M`).
        let m16_tc_min_m = q4_m16_tc_min_m();
        if self.is_cuda
            && w.bits == 4
            && w.in_dim.is_multiple_of(64)
            && w.group_size >= 32
            && (m16_tc_min_m..=32).contains(&m)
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
}

fn q4_m16_tc_min_m() -> u32 {
    static MIN_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("TENSA_Q4_M16_TC_MIN_M")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&m| (2..=33).contains(&m))
            .unwrap_or(17)
    })
}
