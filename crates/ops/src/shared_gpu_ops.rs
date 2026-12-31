//! Backend-generic shared GPU compute dispatch helpers reused by both [`crate::metal`] and
//! [`crate::cuda`] (`clade:RFC-109`).
//!
//! Consolidates every genuinely identical bounds validator, kernel pipeline lookup, and
//! [`ScopedBatch`] dispatch across Apple Metal and NVIDIA CUDA over `B: Backend`, while leaving
//! hardware-specific GEMM tile routing (Metal 4 NAX split-K vs CUDA SM80+ Tensor Cores / dynamic
//! FP8 quantization) in each backend's dedicated module.
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, BackendError, BufferSlice, KernelLibrary, Result, ScopedBatch, SharedBuffer,
};

pub(crate) fn to_u32(label: &'static str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel: label,
        reason: format!("dimension {v} exceeds u32::MAX"),
    })
}

pub(crate) fn checked_bf16_bytes(label: &'static str, rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: label,
            reason: format!("bf16 size overflow for {rows}x{cols}"),
        })
}

pub(crate) fn check_bf16_bounds<B: Backend>(
    label: &'static str,
    slice: BufferSlice<'_, B>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if !slice.offset().is_multiple_of(2) {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!("offset {} is not 2-byte aligned", slice.offset()),
        });
    }
    let need = checked_bf16_bytes(label, rows, cols)?;
    if slice.len() < need {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!(
                "buffer slice too small ({} < {need} bytes for {rows}x{cols} bf16)",
                slice.len()
            ),
        });
    }
    Ok(())
}

pub(crate) fn check_f32_bounds<B: Backend>(
    label: &'static str,
    slice: BufferSlice<'_, B>,
    elems: usize,
) -> Result<()> {
    if !slice.offset().is_multiple_of(4) {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!("offset {} is not 4-byte aligned", slice.offset()),
        });
    }
    let need = elems
        .checked_mul(4)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: label,
            reason: format!("f32 size overflow for {elems}"),
        })?;
    if slice.len() < need {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!("buffer slice too small ({} < {need} bytes)", slice.len()),
        });
    }
    Ok(())
}

pub(crate) fn check_u32_ids_bounds<B: Backend>(
    ids: BufferSlice<'_, B>,
    seq_len: usize,
) -> Result<()> {
    if !ids.offset().is_multiple_of(4) {
        return Err(BackendError::InvalidArgs {
            kernel: "embed_lookup",
            reason: format!("ids offset {} is not 4-byte aligned", ids.offset()),
        });
    }
    let need = seq_len
        .checked_mul(4)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "embed_lookup",
            reason: "ids size overflow".to_owned(),
        })?;
    if ids.len() < need {
        return Err(BackendError::InvalidArgs {
            kernel: "embed_lookup",
            reason: format!("ids buffer too small: {} < {need}", ids.len()),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_fp8_linear_bounds<B: Backend>(
    x: BufferSlice<'_, B>,
    weight_fp8: &SharedBuffer<B>,
    scales: &SharedBuffer<B>,
    y: BufferSlice<'_, B>,
    m: usize,
    k: usize,
    n: usize,
    per_channel_scale: bool,
) -> Result<()> {
    check_bf16_bounds("linear_fp8_bf16.x", x, m, k)?;
    check_bf16_bounds("linear_fp8_bf16.y", y, m, n)?;
    let w_need = n.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
        kernel: "linear_fp8_bf16",
        reason: "weight size overflow".to_owned(),
    })?;
    if weight_fp8.byte_len() < w_need {
        return Err(BackendError::InvalidArgs {
            kernel: "linear_fp8_bf16",
            reason: format!(
                "weight buffer too small ({} < {w_need} bytes)",
                weight_fp8.byte_len()
            ),
        });
    }
    let s_need = if per_channel_scale { n * 4 } else { 4 };
    if scales.byte_len() < s_need {
        return Err(BackendError::InvalidArgs {
            kernel: "linear_fp8_bf16",
            reason: format!(
                "scale buffer too small ({} < {s_need} bytes)",
                scales.byte_len()
            ),
        });
    }
    Ok(())
}

/// Backend-generic pipelines and dispatchers identical across Metal and CUDA `SharedBf16Ops`.
pub(crate) struct SharedBf16Common<B: Backend> {
    pub(crate) bf16_gemv: B::Kernel,
    pub(crate) bf16_gemv_smallm: B::Kernel,
    pub(crate) qmv_affine_8b: B::Kernel,
    pub(crate) qmv_affine_4b: B::Kernel,
    pub(crate) qmv_affine_8b_smallm: B::Kernel,
    pub(crate) qmv_affine_4b_smallm: B::Kernel,
    pub(crate) qmm_affine_8b: B::Kernel,
    pub(crate) qmm_affine_4b: B::Kernel,
    embed_lookup_bf16: B::Kernel,
    embed_lookup_q8: B::Kernel,
    embed_lookup_q4: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    add_rmsnorm_bf16: B::Kernel,
    swiglu_bf16: B::Kernel,
    swiglu_split_bf16: B::Kernel,
    silu_bf16: B::Kernel,
    add_scaled_bf16: B::Kernel,
    f32_to_bf16: B::Kernel,
    bf16_to_f32: B::Kernel,
    fp8_e4m3_to_bf16: B::Kernel,
    fp8_e4m3_to_f32: B::Kernel,
    pub(crate) fp8_gemv_bf16: B::Kernel,
    pub(crate) fp8_gemm_bf16: B::Kernel,
}

impl<B: Backend> SharedBf16Common<B> {
    pub(crate) fn from_library(library: &B::Library) -> Result<Self> {
        Ok(Self {
            bf16_gemv: library.kernel("bf16_gemv")?,
            bf16_gemv_smallm: library.kernel("bf16_gemv_smallm")?,
            qmv_affine_8b: library.kernel("qmv_affine_8b")?,
            qmv_affine_4b: library.kernel("qmv_affine_4b")?,
            qmv_affine_8b_smallm: library.kernel("qmv_affine_8b_smallm")?,
            qmv_affine_4b_smallm: library.kernel("qmv_affine_4b_smallm")?,
            qmm_affine_8b: library.kernel("qmm_affine_8b")?,
            qmm_affine_4b: library.kernel("qmm_affine_4b")?,
            embed_lookup_bf16: library.kernel("embed_lookup_bf16")?,
            embed_lookup_q8: library.kernel("embed_lookup_q8")?,
            embed_lookup_q4: library.kernel("embed_lookup_q4")?,
            rmsnorm_bf16: library.kernel("rmsnorm_bf16")?,
            add_rmsnorm_bf16: library.kernel("add_rmsnorm_bf16")?,
            swiglu_bf16: library.kernel("swiglu_bf16")?,
            swiglu_split_bf16: library.kernel("swiglu_split_bf16")?,
            silu_bf16: library.kernel("silu_bf16")?,
            add_scaled_bf16: library.kernel("add_scaled_bf16")?,
            f32_to_bf16: library.kernel("f32_to_bf16")?,
            bf16_to_f32: library.kernel("bf16_to_f32")?,
            fp8_e4m3_to_bf16: library.kernel("fp8_e4m3_to_bf16")?,
            fp8_e4m3_to_f32: library.kernel("fp8_e4m3_to_f32")?,
            fp8_gemv_bf16: library.kernel("fp8_gemv_bf16")?,
            fp8_gemm_bf16: library.kernel("fp8_gemm_bf16")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_bf16_gemv(
        &self,
        batch: &ScopedBatch<B>,
        x: BufferSlice<'_, B>,
        weight: BufferSlice<'_, B>,
        bias_slice: BufferSlice<'_, B>,
        y: BufferSlice<'_, B>,
        k_u: u32,
        n_u: u32,
        n: usize,
        has_bias: u32,
    ) {
        batch.set_pipeline(&self.bf16_gemv);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, y);
        batch.set_bytes(4, &k_u);
        batch.set_bytes(5, &n_u);
        batch.set_bytes(6, &has_bias);
        batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_bf16_gemv_smallm(
        &self,
        batch: &ScopedBatch<B>,
        x: BufferSlice<'_, B>,
        weight: BufferSlice<'_, B>,
        bias_slice: BufferSlice<'_, B>,
        y: BufferSlice<'_, B>,
        m_u: u32,
        k_u: u32,
        n_u: u32,
        n: usize,
        has_bias: u32,
    ) {
        batch.set_pipeline(&self.bf16_gemv_smallm);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, y);
        batch.set_bytes(4, &m_u);
        batch.set_bytes(5, &k_u);
        batch.set_bytes(6, &n_u);
        batch.set_bytes(7, &has_bias);
        batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_fp8_gemv(
        &self,
        batch: &ScopedBatch<B>,
        x: BufferSlice<'_, B>,
        weight_fp8: &SharedBuffer<B>,
        scales: &SharedBuffer<B>,
        bias_buf: &SharedBuffer<B>,
        y: BufferSlice<'_, B>,
        k_u: u32,
        n_u: u32,
        n: usize,
        has_bias: u32,
        scale_mode: u32,
    ) {
        batch.set_pipeline(&self.fp8_gemv_bf16);
        batch.set_slice(0, x);
        batch.set_buffer(1, weight_fp8, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, bias_buf, 0);
        batch.set_slice(4, y);
        batch.set_bytes(5, &k_u);
        batch.set_bytes(6, &n_u);
        batch.set_bytes(7, &has_bias);
        batch.set_bytes(8, &scale_mode);
        batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_qmv_smallm(
        &self,
        batch: &ScopedBatch<B>,
        x: BufferSlice<'_, B>,
        weight: &SharedBuffer<B>,
        scales: &SharedBuffer<B>,
        zeros: &SharedBuffer<B>,
        bias_buf: &SharedBuffer<B>,
        y: BufferSlice<'_, B>,
        m_u: u32,
        k_u: u32,
        n_u: u32,
        n: usize,
        gs_u: u32,
        has_bias: u32,
        bits: u8,
    ) -> Result<()> {
        let pso = match bits {
            8 => &self.qmv_affine_8b_smallm,
            4 => &self.qmv_affine_4b_smallm,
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
        batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fp8_to_bf16(
        &self,
        batch: &ScopedBatch<B>,
        src_fp8: BufferSlice<'_, B>,
        scales: &SharedBuffer<B>,
        dst_bf16: BufferSlice<'_, B>,
        k_dim: usize,
        count: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let k_u = to_u32("fp8_to_bf16.k_dim", k_dim.max(1))?;
        let c_u = to_u32("fp8_to_bf16.count", count)?;
        let scale_mode = u32::from(per_channel_scale);
        batch.set_pipeline(&self.fp8_e4m3_to_bf16);
        batch.set_slice(0, src_fp8);
        batch.set_buffer(1, scales, 0);
        batch.set_slice(2, dst_bf16);
        batch.set_bytes(3, &k_u);
        batch.set_bytes(4, &c_u);
        batch.set_bytes(5, &scale_mode);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fp8_to_f32(
        &self,
        batch: &ScopedBatch<B>,
        src_fp8: BufferSlice<'_, B>,
        scales: &SharedBuffer<B>,
        dst_f32: BufferSlice<'_, B>,
        k_dim: usize,
        count: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let k_u = to_u32("fp8_to_f32.k_dim", k_dim.max(1))?;
        let c_u = to_u32("fp8_to_f32.count", count)?;
        let scale_mode = u32::from(per_channel_scale);
        batch.set_pipeline(&self.fp8_e4m3_to_f32);
        batch.set_slice(0, src_fp8);
        batch.set_buffer(1, scales, 0);
        batch.set_slice(2, dst_f32);
        batch.set_bytes(3, &k_u);
        batch.set_bytes(4, &c_u);
        batch.set_bytes(5, &scale_mode);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn embed_lookup_bf16(
        &self,
        batch: &ScopedBatch<B>,
        ids: BufferSlice<'_, B>,
        weight: &SharedBuffer<B>,
        out: BufferSlice<'_, B>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        check_u32_ids_bounds(ids, seq_len)?;
        check_bf16_bounds("embed.out", out, seq_len, embed_dim)?;
        if seq_len == 0 {
            return Ok(());
        }
        let s_u = to_u32("embed.seq_len", seq_len)?;
        let d_u = to_u32("embed.embed_dim", embed_dim)?;
        let v_u = to_u32("embed.vocab_size", vocab_size)?;
        batch.set_pipeline(&self.embed_lookup_bf16);
        batch.set_slice(0, ids);
        batch.set_buffer(1, weight, 0);
        batch.set_slice(2, out);
        batch.set_bytes(3, &s_u);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &v_u);
        batch.set_bytes(6, &scale);
        batch.dispatch_threads((embed_dim, seq_len, 1), (64, 4, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn embed_lookup_affine_quantized(
        &self,
        batch: &ScopedBatch<B>,
        ids: BufferSlice<'_, B>,
        weight: &SharedBuffer<B>,
        scales: &SharedBuffer<B>,
        zeros: &SharedBuffer<B>,
        out: BufferSlice<'_, B>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        group_size: usize,
        bits: u8,
        scale: f32,
    ) -> Result<()> {
        check_u32_ids_bounds(ids, seq_len)?;
        check_bf16_bounds("embed.out", out, seq_len, embed_dim)?;
        if seq_len == 0 {
            return Ok(());
        }
        let s_u = to_u32("embed.seq_len", seq_len)?;
        let d_u = to_u32("embed.embed_dim", embed_dim)?;
        let v_u = to_u32("embed.vocab_size", vocab_size)?;
        let gs_u = to_u32("embed.group_size", group_size)?;
        let pso = match bits {
            8 => &self.embed_lookup_q8,
            4 => &self.embed_lookup_q4,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "embed_lookup_affine_quantized",
                    reason: format!("unsupported embedding affine bits {other}"),
                });
            }
        };
        batch.set_pipeline(pso);
        batch.set_slice(0, ids);
        batch.set_buffer(1, weight, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, zeros, 0);
        batch.set_slice(4, out);
        batch.set_bytes(5, &s_u);
        batch.set_bytes(6, &d_u);
        batch.set_bytes(7, &v_u);
        batch.set_bytes(8, &gs_u);
        batch.set_bytes(9, &scale);
        batch.dispatch_threads((embed_dim, seq_len, 1), (64, 4, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rmsnorm_bf16_slices(
        &self,
        batch: &ScopedBatch<B>,
        x: BufferSlice<'_, B>,
        weight: BufferSlice<'_, B>,
        y: BufferSlice<'_, B>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if d_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "rmsnorm_bf16",
                reason: "d_dim must be non-zero".to_owned(),
            });
        }
        check_bf16_bounds("rmsnorm.x", x, rows, d_dim)?;
        check_bf16_bounds("rmsnorm.w", weight, 1, d_dim)?;
        check_bf16_bounds("rmsnorm.y", y, rows, d_dim)?;
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("rmsnorm.d", d_dim)?;
        batch.set_pipeline(&self.rmsnorm_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, y);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_rmsnorm_bf16_slices(
        &self,
        batch: &ScopedBatch<B>,
        a: BufferSlice<'_, B>,
        b: BufferSlice<'_, B>,
        weight: BufferSlice<'_, B>,
        res_out: BufferSlice<'_, B>,
        norm_out: BufferSlice<'_, B>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if d_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "add_rmsnorm_bf16",
                reason: "d_dim must be non-zero".to_owned(),
            });
        }
        check_bf16_bounds("add_rmsnorm.a", a, rows, d_dim)?;
        check_bf16_bounds("add_rmsnorm.b", b, rows, d_dim)?;
        check_bf16_bounds("add_rmsnorm.w", weight, 1, d_dim)?;
        check_bf16_bounds("add_rmsnorm.res_out", res_out, rows, d_dim)?;
        check_bf16_bounds("add_rmsnorm.norm_out", norm_out, rows, d_dim)?;
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("add_rmsnorm.d", d_dim)?;
        batch.set_pipeline(&self.add_rmsnorm_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, weight);
        batch.set_slice(3, res_out);
        batch.set_slice(4, norm_out);
        batch.set_bytes(5, &scale);
        batch.set_bytes(6, &d_u);
        batch.set_bytes(7, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    pub(crate) fn swiglu_split_bf16(
        &self,
        batch: &ScopedBatch<B>,
        gate_up: BufferSlice<'_, B>,
        out: BufferSlice<'_, B>,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let two_inter = inter
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "swiglu_split_bf16",
                reason: "inter * 2 overflow".to_owned(),
            })?;
        check_bf16_bounds("swiglu_split.gate_up", gate_up, rows, two_inter)?;
        check_bf16_bounds("swiglu_split.out", out, rows, inter)?;
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let r_u = to_u32("swiglu_split.rows", rows)?;
        let i_u = to_u32("swiglu_split.inter", inter)?;
        batch.set_pipeline(&self.swiglu_split_bf16);
        batch.set_slice(0, gate_up);
        batch.set_slice(1, out);
        batch.set_bytes(2, &r_u);
        batch.set_bytes(3, &i_u);
        batch.dispatch_threads((inter, rows, 1), (64, 4, 1));
        Ok(())
    }

    pub(crate) fn swiglu_bf16(
        &self,
        batch: &ScopedBatch<B>,
        gate: BufferSlice<'_, B>,
        up: BufferSlice<'_, B>,
        out: BufferSlice<'_, B>,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("swiglu.gate", gate, 1, count)?;
        check_bf16_bounds("swiglu.up", up, 1, count)?;
        check_bf16_bounds("swiglu.out", out, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("swiglu.count", count)?;
        batch.set_pipeline(&self.swiglu_bf16);
        batch.set_slice(0, gate);
        batch.set_slice(1, up);
        batch.set_slice(2, out);
        batch.set_bytes(3, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    pub(crate) fn silu_bf16(
        &self,
        batch: &ScopedBatch<B>,
        x: BufferSlice<'_, B>,
        out: BufferSlice<'_, B>,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("silu.x", x, 1, count)?;
        check_bf16_bounds("silu.out", out, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("silu.count", count)?;
        batch.set_pipeline(&self.silu_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    pub(crate) fn add_scaled_bf16(
        &self,
        batch: &ScopedBatch<B>,
        a: BufferSlice<'_, B>,
        b: BufferSlice<'_, B>,
        dst: BufferSlice<'_, B>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("add_scaled.a", a, 1, count)?;
        check_bf16_bounds("add_scaled.b", b, 1, count)?;
        check_bf16_bounds("add_scaled.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("add_scaled.count", count)?;
        batch.set_pipeline(&self.add_scaled_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &scale);
        batch.set_bytes(4, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    pub(crate) fn f32_to_bf16(
        &self,
        batch: &ScopedBatch<B>,
        src: BufferSlice<'_, B>,
        dst: BufferSlice<'_, B>,
        count: usize,
    ) -> Result<()> {
        check_f32_bounds("f32_to_bf16.src", src, count)?;
        check_bf16_bounds("f32_to_bf16.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("f32_to_bf16.count", count)?;
        batch.set_pipeline(&self.f32_to_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    pub(crate) fn bf16_to_f32(
        &self,
        batch: &ScopedBatch<B>,
        src: BufferSlice<'_, B>,
        dst: BufferSlice<'_, B>,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("bf16_to_f32.src", src, 1, count)?;
        check_f32_bounds("bf16_to_f32.dst", dst, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("bf16_to_f32.count", count)?;
        batch.set_pipeline(&self.bf16_to_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }
}

/// Backend-generic FP32 + affine Q8 pipeline cache shared by Metal and CUDA `SharedF32Ops`.
pub(crate) struct SharedF32Common<B: Backend> {
    f32_gemv: B::Kernel,
    f32_gemm: B::Kernel,
    f32_gemm_nax: Option<B::Kernel>,
    qmv_affine_8b_f32: B::Kernel,
    qmm_affine_8b_f32: B::Kernel,
    layernorm_f32: B::Kernel,
    rmsnorm_f32: B::Kernel,
    swiglu_f32: B::Kernel,
}

impl<B: Backend> SharedF32Common<B> {
    pub(crate) fn from_library(library: &B::Library, supports_nax: bool) -> Result<Self> {
        let f32_gemm_nax = if supports_nax {
            library.kernel("f32_gemm_nax").ok()
        } else {
            None
        };
        Ok(Self {
            f32_gemv: library.kernel("f32_gemv")?,
            f32_gemm: library.kernel("f32_gemm")?,
            f32_gemm_nax,
            qmv_affine_8b_f32: library.kernel("qmv_affine_8b_f32")?,
            qmm_affine_8b_f32: library.kernel("qmm_affine_8b_f32")?,
            layernorm_f32: library.kernel("layernorm_f32")?,
            rmsnorm_f32: library.kernel("rmsnorm_f32")?,
            swiglu_f32: library.kernel("swiglu_f32")?,
        })
    }

    pub(crate) const fn f32_gemv(&self) -> &B::Kernel {
        &self.f32_gemv
    }

    pub(crate) const fn f32_gemm(&self) -> &B::Kernel {
        &self.f32_gemm
    }

    pub(crate) const fn f32_gemm_nax(&self) -> Option<&B::Kernel> {
        self.f32_gemm_nax.as_ref()
    }

    pub(crate) const fn qmv_affine_8b_f32(&self) -> &B::Kernel {
        &self.qmv_affine_8b_f32
    }

    pub(crate) const fn qmm_affine_8b_f32(&self) -> &B::Kernel {
        &self.qmm_affine_8b_f32
    }

    pub(crate) const fn layernorm_f32(&self) -> &B::Kernel {
        &self.layernorm_f32
    }

    pub(crate) const fn rmsnorm_f32(&self) -> &B::Kernel {
        &self.rmsnorm_f32
    }

    pub(crate) const fn swiglu_f32(&self) -> &B::Kernel {
        &self.swiglu_f32
    }
}
