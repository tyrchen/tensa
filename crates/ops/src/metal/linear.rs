//! Metal-specific BF16, FP8, and MLX affine Q8/Q4 linear dispatchers (Metal 2/3/4 NAX tile
//! routing).
#![forbid(unsafe_code)]

use tensa_core::{BackendError, Result};
use tensa_metal::{BufferSlice, ScopedBatch, SharedBuffer};

use super::SharedBf16Ops;
use crate::shared_gpu_ops::{check_bf16_bounds, check_fp8_linear_bounds, to_u32};

impl SharedBf16Ops {
    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    ///
    /// Automatically chooses `bf16_gemv` (`m == 1`), Metal 4 NAX `bf16_gemm_nax`
    /// (`allow_nax && m >= 4`), or `simdgroup_matrix` `bf16_gemm`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        allow_nax: bool,
    ) -> Result<()> {
        self.linear_bf16_slices(
            batch,
            x,
            weight.as_slice(),
            bias.map(SharedBuffer::as_slice),
            y,
            m,
            k,
            n,
            allow_nax,
        )
    }

    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])` from arbitrary
    /// [`BufferSlice`] views.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds slices.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_slices(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        allow_nax: bool,
    ) -> Result<()> {
        check_bf16_bounds("linear_bf16.x", x, m, k)?;
        check_bf16_bounds("linear_bf16.weight", weight, n, k)?;
        check_bf16_bounds("linear_bf16.y", y, m, n)?;
        if let Some(b) = bias {
            check_bf16_bounds("linear_bf16.bias", b, 1, n)?;
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        let m_u = to_u32("linear_bf16.m", m)?;
        let k_u = to_u32("linear_bf16.k", k)?;
        let n_u = to_u32("linear_bf16.n", n)?;
        let (bias_slice, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (self.dummy_buf.as_slice(), 0u32),
        };

        if m == 1 {
            self.common
                .dispatch_bf16_gemv(batch, x, weight, bias_slice, y, k_u, n_u, n, has_bias);
        } else if (2..=4).contains(&m) {
            self.common.dispatch_bf16_gemv_smallm(
                batch, x, weight, bias_slice, y, m_u, k_u, n_u, n, has_bias,
            );
        } else if allow_nax && let Some(nax_32) = &self.bf16_gemm_nax {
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
            } else if m > 32
                && m <= 48
                && n <= 2048
                && k >= 1024
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm48
            {
                (p, (n.div_ceil(16), m.div_ceil(48), 1))
            } else if m > 32
                && m <= 48
                && n >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm48
            {
                (p, (n.div_ceil(64), m.div_ceil(48), 1))
            } else if m > 48
                && m <= 64
                && n <= 2048
                && k >= 1024
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm64
            {
                (p, (n.div_ceil(16), m.div_ceil(64), 1))
            } else if m > 32
                && n >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm64
            {
                (p, (n.div_ceil(64), m.div_ceil(64), 1))
            } else {
                (nax_32, (n.div_ceil(64), m.div_ceil(32), 1))
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups(grid, (128, 1, 1));
        } else {
            let (pso, grid) = if m >= 64 && n >= 64 && (m.is_multiple_of(64) || m % 64 > 32) {
                (&self.bf16_gemm_bm64, (n.div_ceil(64), m.div_ceil(64), 1))
            } else if m >= 17 && n >= 64 {
                (
                    &self.bf16_gemm_bm32_bn64,
                    (n.div_ceil(64), m.div_ceil(32), 1),
                )
            } else {
                (&self.bf16_gemm, (n.div_ceil(32), m.div_ceil(32), 1))
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups(grid, (128, 1, 1));
        }
        Ok(())
    }

    /// Encodes on-the-fly FP8 (`F8E4M3`) linear projection:
    /// `y[m, n] = (x[m, k] @ weight_fp8[n, k]^T) * scale + bias[n]`.
    ///
    /// Decodes 1-byte `F8E4M3` weights on-the-fly in Metal threadgroup memory without duplicating
    /// weights to BF16 (`clade:DES-460`, §2.1).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight_fp8: &SharedBuffer,
        scales: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        check_fp8_linear_bounds(x, weight_fp8, scales, y, m, k, n, per_channel_scale)?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let m_u = to_u32("linear_fp8_bf16.m", m)?;
        let k_u = to_u32("linear_fp8_bf16.k", k)?;
        let n_u = to_u32("linear_fp8_bf16.n", n)?;
        let scale_mode = u32::from(per_channel_scale);
        let (bias_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        if m == 1 {
            self.common.dispatch_fp8_gemv(
                batch, x, weight_fp8, scales, bias_buf, y, k_u, n_u, n, has_bias, scale_mode,
            );
        } else {
            let (pso, grid) = if m >= 64 && n >= 64 && (m.is_multiple_of(64) || m % 64 > 32) {
                (
                    &self.fp8_gemm_bf16_bm64,
                    (n.div_ceil(64), m.div_ceil(64), 1),
                )
            } else {
                (
                    &self.common.fp8_gemm_bf16,
                    (n.div_ceil(32), m.div_ceil(32), 1),
                )
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight_fp8, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, bias_buf, 0);
            batch.set_slice(4, y);
            batch.set_bytes(5, &m_u);
            batch.set_bytes(6, &k_u);
            batch.set_bytes(7, &n_u);
            batch.set_bytes(8, &has_bias);
            batch.set_bytes(9, &scale_mode);
            batch.dispatch_threadgroups(grid, (128, 1, 1));
        }
        Ok(())
    }

    /// Encodes MLX affine quantized 8-bit or 4-bit linear projection
    /// `y[m, n] = x[m, k] @ dequant(W[n, k])^T (+ bias[n])`.
    ///
    /// Automatically dispatches `qmv_affine_{8b,4b}` (`m == 1`), Metal 4 NAX `qmm_nax_{8b,4b}`
    /// (`m >= 4` on M5+), or `simdgroup_matrix` `qmm_affine_{8b,4b}`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits`, dimension overflow, or
    /// buffer bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_affine_quantized(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        scales: &SharedBuffer,
        zeros: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        bits: u8,
    ) -> Result<()> {
        check_bf16_bounds("linear_q.x", x, m, k)?;
        check_bf16_bounds("linear_q.y", y, m, n)?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let m_u = to_u32("linear_q.m", m)?;
        let k_u = to_u32("linear_q.k", k)?;
        let n_u = to_u32("linear_q.n", n)?;
        let gs_u = to_u32("linear_q.group_size", group_size)?;
        let (bias_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };

        if m == 1 {
            let pso = match bits {
                8 => &self.common.qmv_affine_8b,
                4 => &self.common.qmv_affine_4b,
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_affine_quantized",
                        reason: format!("unsupported affine bits {other}"),
                    });
                }
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &k_u);
            batch.set_bytes(7, &n_u);
            batch.set_bytes(8, &gs_u);
            batch.set_bytes(9, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(16), 1, 1), (128, 1, 1));
            return Ok(());
        }

        if (2..=4).contains(&m) {
            return self.common.dispatch_qmv_smallm(
                batch, x, weight, scales, zeros, bias_buf, y, m_u, k_u, n_u, n, gs_u, has_bias,
                bits,
            );
        }

        let pick = |p8, p4| match bits {
            8 => p8,
            4 => p4,
            _ => None,
        };
        let aligned_64 = k.is_multiple_of(64) && group_size >= 64 && group_size.is_power_of_two();
        let nax_choice = if aligned_64
            && m > 32
            && m <= 48
            && n <= 2048
            && k >= 1024
            && let Some(p) = pick(
                self.qmm_nax_8b_m48_splitk.as_ref(),
                self.qmm_nax_4b_m48_splitk.as_ref(),
            ) {
            Some((p, (n.div_ceil(16), m.div_ceil(48), 1)))
        } else if aligned_64
            && m > 32
            && m <= 48
            && n >= 64
            && let Some(p) = pick(
                self.qmm_nax_8b_m48_sg.as_ref(),
                self.qmm_nax_4b_m48_sg.as_ref(),
            )
        {
            Some((p, (n.div_ceil(64), m.div_ceil(48), 1)))
        } else if aligned_64
            && m > 48
            && m <= 64
            && n <= 2048
            && k >= 1024
            && let Some(p) = pick(
                self.qmm_nax_8b_m64_splitk.as_ref(),
                self.qmm_nax_4b_m64_splitk.as_ref(),
            )
        {
            Some((p, (n.div_ceil(16), m.div_ceil(64), 1)))
        } else if aligned_64
            && m > 32
            && n >= 64
            && let Some(p) = pick(
                self.qmm_nax_8b_m64_sg.as_ref(),
                self.qmm_nax_4b_m64_sg.as_ref(),
            )
        {
            Some((p, (n.div_ceil(64), m.div_ceil(64), 1)))
        } else if aligned_64
            && (16..=32).contains(&m)
            && n <= 2048
            && k >= 1024
            && let Some(p) = pick(
                self.qmm_nax_8b_m32_splitk.as_ref(),
                self.qmm_nax_4b_m32_splitk.as_ref(),
            )
        {
            Some((p, (n.div_ceil(16), m.div_ceil(32), 1)))
        } else if aligned_64
            && (16..=32).contains(&m)
            && n >= 64
            && let Some(p) = pick(
                self.qmm_nax_8b_m32_sg.as_ref(),
                self.qmm_nax_4b_m32_sg.as_ref(),
            )
        {
            Some((p, (n.div_ceil(64), m.div_ceil(32), 1)))
        } else if aligned_64
            && m >= 16
            && n >= 64
            && x.offset().is_multiple_of(8)
            && let Some(p) = pick(self.qmm_nax_8b_bn64.as_ref(), self.qmm_nax_4b_bn64.as_ref())
        {
            Some((p, (n.div_ceil(64), m.div_ceil(32), 1)))
        } else if m >= 4
            && let Some(p) = pick(self.qmm_nax_8b.as_ref(), self.qmm_nax_4b.as_ref())
        {
            Some((p, (n.div_ceil(32), m.div_ceil(32), 1)))
        } else {
            None
        };

        if let Some((pso, grid)) = nax_choice {
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &m_u);
            batch.set_bytes(7, &k_u);
            batch.set_bytes(8, &n_u);
            batch.set_bytes(9, &gs_u);
            batch.set_bytes(10, &has_bias);
            batch.dispatch_threadgroups(grid, (128, 1, 1));
        } else {
            let pso = match bits {
                8 => &self.common.qmm_affine_8b,
                4 => &self.common.qmm_affine_4b,
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_affine_quantized",
                        reason: format!("unsupported affine bits {other}"),
                    });
                }
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &m_u);
            batch.set_bytes(7, &k_u);
            batch.set_bytes(8, &n_u);
            batch.set_bytes(9, &gs_u);
            batch.set_bytes(10, &has_bias);
            batch.set_bytes(11, &n_u);
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }
}
