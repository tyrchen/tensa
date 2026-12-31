//! CUDA-specific BF16, FP8, dynamic FP8 quantization, and MLX affine Q8/Q4 linear dispatchers
//! (SM80+ Tensor Core routing).
#![forbid(unsafe_code)]

use tensa_core::{BackendError, Result};
use tensa_cuda::{BufferSlice, ScopedBatch, SharedBuffer};

use super::SharedBf16Ops;
use crate::shared_gpu_ops::{check_bf16_bounds, check_fp8_linear_bounds, to_u32};

impl SharedBf16Ops {
    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds violation.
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
    /// Returns [`BackendError::InvalidArgs`] on bounds violation.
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
        } else if allow_nax
            && let Some(nax) = &self.bf16_gemm_nax
            && m >= 64
            && n >= 64
        {
            batch.set_pipeline(nax);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        } else {
            batch.set_pipeline(&self.bf16_gemm);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Encodes on-the-fly FP8 (`F8E4M3`) linear projection via NVRTC CUDA kernel:
    /// `y[m, n] = (x[m, k] @ weight_fp8[n, k]^T) * scale + bias[n]`.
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
        } else if let Some(nax) = &self.fp8_gemm_nax_bf16
            && m >= 32
            && n >= 32
        {
            batch.set_pipeline(nax);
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
            batch.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        } else {
            batch.set_pipeline(&self.common.fp8_gemm_bf16);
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
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Quantizes BF16 `[count]` into FP8 (`F8E4M3`) using dynamic per-tensor absmax scaling
    /// (`scale_buf[0] = max(|x|) / 448.0`), ready for `cublasLtMatmul` FP8 Tensor Cores.
    ///
    /// When `scale_out` provides `>= 1040` bytes (`>= 260` `f32`s), uses a multi-block vectorized
    /// reduction (`bf16_absmax_fp8_partial` + `bf16_to_fp8_e4m3_from_partial`) that saturates all
    /// SMs; otherwise falls back to single-block vectorized `bf16_absmax_fp8_scale`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow.
    pub fn bf16_quant_to_fp8_dynamic(
        &self,
        batch: &ScopedBatch,
        src_bf16: BufferSlice<'_>,
        scale_out: BufferSlice<'_>,
        dst_fp8: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = to_u32("bf16_quant_to_fp8.count", count)?;
        let vec_threads = count.div_ceil(8);
        if scale_out.len() >= 1040 && count >= 4096 {
            let num_blocks = count.div_ceil(8192).clamp(1, 256);
            let nb_u = to_u32("bf16_quant_to_fp8.num_blocks", num_blocks)?;
            batch.set_pipeline(&self.bf16_absmax_fp8_partial);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_bytes(2, &c_u);
            batch.set_bytes(3, &nb_u);
            batch.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1));

            let quant_blocks = vec_threads.div_ceil(256);
            batch.set_pipeline(&self.bf16_to_fp8_e4m3_from_partial);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_slice(2, dst_fp8);
            batch.set_bytes(3, &c_u);
            batch.set_bytes(4, &nb_u);
            batch.dispatch_threadgroups((quant_blocks, 1, 1), (256, 1, 1));
        } else {
            batch.set_pipeline(&self.bf16_absmax_fp8_scale);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_bytes(2, &c_u);
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));

            batch.set_pipeline(&self.bf16_to_fp8_e4m3);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_slice(2, dst_fp8);
            batch.set_bytes(3, &c_u);
            batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        }
        Ok(())
    }

    /// Encodes MLX affine quantized 8-bit or 4-bit linear projection
    /// `y[m, n] = x[m, k] @ dequant(W[n, k])^T (+ bias[n])`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` or bounds violation.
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
            batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
        } else if (2..=4).contains(&m) {
            return self.common.dispatch_qmv_smallm(
                batch, x, weight, scales, zeros, bias_buf, y, m_u, k_u, n_u, n, gs_u, has_bias,
                bits,
            );
        } else if m >= 32
            && n >= 64
            && let Some(nax) = match bits {
                8 => self.qmm_nax_8b.as_ref(),
                4 => self.qmm_nax_4b.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax);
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
            let m_tile = if bits == 4 { 64 } else { 128 };
            batch.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(m_tile), 1), (256, 1, 1));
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
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Vectorized 128-bit per-tensor-scaled OCP `F8E4M3` -> `BF16` dequantization (`count`
    /// elements, `dst[i] = f8e4m3(src[i]) * scales[0]`) for pairing with standard host-alpha SM80
    /// `cublasLtMatmul` BF16 Tensor Cores (`265+ TFLOP/s`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds mismatch.
    pub fn dequant_fp8_to_bf16_scaled(
        &self,
        batch: &ScopedBatch,
        src_fp8: BufferSlice<'_>,
        scales: &SharedBuffer,
        dst_bf16: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if src_fp8.byte_len() < count || dst_bf16.byte_len() < count * 2 || scales.byte_len() < 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "dequant_fp8_to_bf16_scaled",
                reason: format!(
                    "buffer too small for count={count}: src={} B, dst={} B, scales={} B",
                    src_fp8.byte_len(),
                    dst_bf16.byte_len(),
                    scales.byte_len()
                ),
            });
        }
        let n_u = to_u32("dequant_fp8_to_bf16_scaled.count", count)?;
        let vec8_threads = count.div_ceil(8);
        batch.set_pipeline(&self.fp8_e4m3_to_bf16_scaled_vec8);
        batch.set_slice(0, src_fp8);
        batch.set_buffer(1, scales, 0);
        batch.set_slice(2, dst_bf16);
        batch.set_bytes(3, &n_u);
        batch.dispatch_threads((vec8_threads, 1, 1), (256.min(vec8_threads), 1, 1));
        Ok(())
    }
}
