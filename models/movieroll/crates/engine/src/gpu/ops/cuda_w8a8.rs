//! CUDA SM75+/SM89+/SM120 W8A8 (INT8 & FP8 E4M3) Tensor Core linear & fused block dispatchers.
#![forbid(unsafe_code)]

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{
        BufferSlice, GpuLinear, GpuWeightStorage, Int8W8A8Scratch, MovieRollGpu, ScopedBatch,
        SharedBuffer,
        ops::{Scalar, to_u32, u32s},
    },
};

#[derive(Clone, Copy)]
enum W8Format {
    Int8,
    Fp8,
}

impl W8Format {
    fn from_storage(storage: &GpuWeightStorage) -> Option<(&SharedBuffer, &SharedBuffer, Self)> {
        match storage {
            GpuWeightStorage::Fp8Rowwise {
                weight_fp8,
                scales_f32,
            } => Some((weight_fp8, scales_f32, Self::Fp8)),
            GpuWeightStorage::Int8Rowwise {
                weight_i8,
                scales_f32,
            } => Some((weight_i8, scales_f32, Self::Int8)),
            GpuWeightStorage::Bf16(_) => None,
        }
    }

    const fn pad_m(self, m: usize) -> usize {
        match self {
            Self::Fp8 => m.next_multiple_of(16),
            Self::Int8 => m,
        }
    }

    const fn acc_elem_bytes(self) -> usize {
        match self {
            Self::Fp8 => 2,
            Self::Int8 => 4,
        }
    }

    fn can_run(self, gpu: &MovieRollGpu, m: usize, k: usize, n: usize) -> bool {
        match self {
            Self::Int8 => gpu.can_run_int8_w8a8(m, k, n),
            Self::Fp8 => gpu.can_run_fp8_w8a8(m, k, n),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemm(
        self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        x_q: BufferSlice<'_>,
        w_buf: &SharedBuffer,
        acc: BufferSlice<'_>,
        m_pad: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        let w_s = BufferSlice::whole(w_buf).subslice(0, n * k)?;
        let (in_dtype, out_dtype) = match self {
            Self::Fp8 => (tensa_core::DType::F8E4M3, tensa_core::DType::BF16),
            Self::Int8 => (tensa_core::DType::I8, tensa_core::DType::I32),
        };
        let desc = tensa_core::GemmDescriptor {
            layout: tensa_core::GemmLayout::Nt,
            in_dtype,
            out_dtype,
            m: m_pad,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
        };
        match self {
            Self::Fp8 => {
                let one_s = BufferSlice::whole(&gpu.one_f32).subslice(0, 4)?;
                Ok(batch.try_encode_fp8_gemm(x_q, w_s, one_s, one_s, None, acc, desc)?)
            }
            Self::Int8 => Ok(batch.try_encode_gemm(x_q, w_s, None, acc, desc)?),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rowwise_quant(
        self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        x_q: BufferSlice<'_>,
        x_sc: BufferSlice<'_>,
        rows: usize,
        m_pad: usize,
        k: usize,
    ) -> Result<()> {
        let bufs = [x_bf16, x_q, x_sc];
        match self {
            Self::Fp8 => {
                let p = u32s([rows, k / 4], "quant_fp8")?;
                gpu.dispatch_rows(batch, &gpu.quantize_rowwise_fp8, m_pad, &bufs, &p);
            }
            Self::Int8 => {
                let k_u = to_u32(k, "k")?;
                gpu.dispatch_rows(batch, &gpu.quantize_rowwise_i8, rows, &bufs, &[k_u]);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_adaln_quant(
        self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        x_q: BufferSlice<'_>,
        x_sc: BufferSlice<'_>,
        rows: usize,
        m_pad: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<()> {
        let [d_u, tpf_u, ms_u] = u32s([dim, tpf.max(1), mod_stride], "adaln_quant")?;
        let bufs = [x_bf16, shift, scale, x_q, x_sc];
        match self {
            Self::Fp8 => {
                let rows_u = to_u32(rows, "rows")?;
                gpu.dispatch_scalars(
                    batch,
                    &gpu.adaln_modulate_quantize_fp8,
                    (m_pad, 1, 1),
                    (256, 1, 1),
                    &bufs,
                    &[
                        Scalar::U(rows_u),
                        Scalar::U(d_u),
                        Scalar::U(tpf_u),
                        Scalar::F(eps),
                        Scalar::U(ms_u),
                    ],
                );
            }
            Self::Int8 => {
                gpu.dispatch_scalars(
                    batch,
                    &gpu.adaln_modulate_quantize_i8,
                    (rows, 1, 1),
                    (256, 1, 1),
                    &bufs,
                    &[
                        Scalar::U(d_u),
                        Scalar::U(tpf_u),
                        Scalar::F(eps),
                        Scalar::U(ms_u),
                    ],
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear_epilogue(
        self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        acc: BufferSlice<'_>,
        x_sc: BufferSlice<'_>,
        w_sc: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        n: usize,
    ) -> Result<()> {
        let rows_u = to_u32(m, "m")?;
        let (pipe, cols_u, grid) = match self {
            Self::Fp8 => {
                let cols4 = n / 4;
                (
                    &gpu.dequant_bf16_to_bf16_vec4_epilogue,
                    to_u32(cols4, "cols4")?,
                    (cols4.div_ceil(256), m, 1),
                )
            }
            Self::Int8 if n.is_multiple_of(4) && y_bf16.offset().is_multiple_of(8) => {
                let cols4 = n / 4;
                (
                    &gpu.dequant_i32_to_bf16_vec4_epilogue,
                    to_u32(cols4, "cols4")?,
                    (cols4.div_ceil(256), m, 1),
                )
            }
            Self::Int8 => (
                &gpu.dequant_i32_to_bf16_epilogue,
                to_u32(n, "n")?,
                ((m * n).div_ceil(256), 1, 1),
            ),
        };
        gpu.dispatch_u32(
            batch,
            pipe,
            grid,
            (256, 1, 1),
            &[
                acc,
                x_sc,
                BufferSlice::whole(w_sc),
                gpu.opt_buf(bias),
                y_bf16,
            ],
            &[rows_u, cols_u, u32::from(bias.is_some())],
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gate_residual_epilogue(
        self,
        gpu: &MovieRollGpu,
        batch: &ScopedBatch,
        acc: BufferSlice<'_>,
        x_sc: BufferSlice<'_>,
        w_sc: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        res_in: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        n: usize,
        tpf: usize,
        mod_stride: usize,
    ) -> Result<()> {
        let cols4 = n / 4;
        let [rows_u, cols4_u, tpf_u, ms4_u] =
            u32s([rows, cols4, tpf.max(1), mod_stride / 4], "gate_res_epi")?;
        let pipe = match self {
            Self::Fp8 => &gpu.dequant_bf16_gate_residual_bf16,
            Self::Int8 => &gpu.dequant_i32_gate_residual_bf16,
        };
        gpu.dispatch_u32(
            batch,
            pipe,
            (cols4.div_ceil(256), rows, 1),
            (256, 1, 1),
            &[
                acc,
                x_sc,
                BufferSlice::whole(w_sc),
                gpu.opt_buf(bias),
                res_in,
                gate,
                out_bf16,
            ],
            &[rows_u, cols4_u, tpf_u, ms4_u, u32::from(bias.is_some())],
        );
        Ok(())
    }
}

impl MovieRollGpu {
    fn with_w8a8_scratch<F>(
        &self,
        x_q_bytes: usize,
        x_sc_bytes: usize,
        acc_bytes: usize,
        f: F,
    ) -> Result<bool>
    where
        F: FnOnce(&Int8W8A8Scratch) -> Result<bool>,
    {
        let mut guard = self
            .int8_w8a8_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("int8_w8a8_scratch poisoned".to_owned()))?;
        let scratch = ensure_scratch!(self, guard, Int8W8A8Scratch, "int8_w8a8_scratch", {
            x_i8: x_q_bytes,
            x_scales: x_sc_bytes,
            x_scales_alt: x_sc_bytes,
            acc_i32: acc_bytes,
        })?;
        f(scratch)
    }

    fn with_w8a8_slices<F>(
        &self,
        x_q_bytes: usize,
        x_sc_bytes: usize,
        acc_bytes: usize,
        f: F,
    ) -> Result<bool>
    where
        F: FnOnce(BufferSlice<'_>, BufferSlice<'_>, BufferSlice<'_>) -> Result<bool>,
    {
        self.with_w8a8_scratch(x_q_bytes, x_sc_bytes, acc_bytes, |s| {
            f(
                BufferSlice::whole(&s.x_i8).subslice(0, x_q_bytes)?,
                BufferSlice::whole(&s.x_scales).subslice(0, x_sc_bytes)?,
                BufferSlice::whole(&s.acc_i32).subslice(0, acc_bytes)?,
            )
        })
    }

    fn can_run_int8_w8a8(&self, m: usize, k: usize, n: usize) -> bool {
        self.rt.shared_context().cublaslt_enabled()
            && self.rt.compute_capability() >= (7, 5)
            && m >= 4
            && k.is_multiple_of(4)
            && n.is_multiple_of(4)
            && (m as u64).saturating_mul(n as u64).saturating_mul(k as u64) >= 32_768
    }

    fn can_run_fp8_w8a8(&self, m: usize, k: usize, n: usize) -> bool {
        let m_pad = m.next_multiple_of(16);
        self.supports_cuda_fp8_tensor_cores()
            && self.rt.shared_context().cublaslt_enabled()
            && m > 0
            && k >= 16
            && n >= 16
            && k.is_multiple_of(16)
            && n.is_multiple_of(16)
            && (m_pad as u64)
                .saturating_mul(n as u64)
                .saturating_mul(k as u64)
                >= 32_768
    }

    #[allow(clippy::too_many_arguments)]
    fn run_int8_w8a8_with_quant<F>(
        &self,
        batch: &ScopedBatch,
        w_i8: &SharedBuffer,
        w_scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        encode_quant: F,
    ) -> Result<bool>
    where
        F: FnOnce(BufferSlice<'_>, BufferSlice<'_>) -> Result<()>,
    {
        if !self.can_run_int8_w8a8(m, k, n) {
            return Ok(false);
        }
        let x_i8_bytes = m
            .checked_mul(k)
            .ok_or_else(|| MovieRollError::Invariant("INT8 x_i8 size overflow".to_owned()))?;
        let x_sc_bytes = m
            .checked_mul(4)
            .ok_or_else(|| MovieRollError::Invariant("INT8 x_scales size overflow".to_owned()))?;
        let acc_bytes = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MovieRollError::Invariant("INT8 acc_i32 size overflow".to_owned()))?;

        self.with_w8a8_slices(
            x_i8_bytes,
            x_sc_bytes,
            acc_bytes,
            |x_i8_s, x_sc_s, acc_s| {
                encode_quant(x_i8_s, x_sc_s)?;
                if !W8Format::Int8.encode_gemm(self, batch, x_i8_s, w_i8, acc_s, m, k, n)? {
                    return Ok(false);
                }
                W8Format::Int8.encode_linear_epilogue(
                    self,
                    batch,
                    acc_s,
                    x_sc_s,
                    w_scales_f32,
                    bias_bf16,
                    y_bf16,
                    m,
                    n,
                )?;
                Ok(true)
            },
        )
    }

    /// Fallback rowwise FP8 E4M3 -> BF16 weight dequantization on CUDA via `tensa-ops`
    /// `fp8_e4m3_to_bf16` (when cuBLASLt is off).
    pub fn dequant_fp8_rowwise_bf16(
        &self,
        batch: &ScopedBatch,
        w_fp8: BufferSlice<'_>,
        scales_f32: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows * cols;
        if total == 0 {
            return Ok(());
        }
        let [k_u, count_u] = u32s([cols.max(1), total], "dequant_fp8")?;
        self.dispatch_1d(
            batch,
            &self.dequant_fp8_rowwise_bf16,
            total,
            &[w_fp8, scales_f32, out_bf16],
            &[k_u, count_u, 1],
        );
        Ok(())
    }

    /// Executes SM89+/SM120 native rowwise FP8 E4M3 W8A8 GEMM (`cuBLASLt` `FAST_ACCUM=1`,
    /// `BF16` intermediate accumulator) + vectorized rowwise dequant/bias epilogue
    /// (`clade:DES-592`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_linear_fp8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        w_fp8: &SharedBuffer,
        w_scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        if !self.can_run_fp8_w8a8(m, k, n)
            || !x_bf16.offset().is_multiple_of(8)
            || !y_bf16.offset().is_multiple_of(8)
        {
            return Ok(false);
        }
        let m_pad = W8Format::Fp8.pad_m(m);
        self.with_w8a8_slices(m_pad * k, m * 4, m_pad * n * 2, |x_fp8_s, x_sc_s, acc_s| {
            W8Format::Fp8
                .encode_rowwise_quant(self, batch, x_bf16, x_fp8_s, x_sc_s, m, m_pad, k)?;
            if !W8Format::Fp8.encode_gemm(self, batch, x_fp8_s, w_fp8, acc_s, m_pad, k, n)? {
                return Ok(false);
            }
            W8Format::Fp8.encode_linear_epilogue(
                self,
                batch,
                acc_s,
                x_sc_s,
                w_scales_f32,
                bias_bf16,
                y_bf16,
                m,
                n,
            )?;
            Ok(true)
        })
    }

    /// Attempts native CUDA SM75+ INT8 Tensor Core W8A8 GEMM (`mr_quantize_rowwise_i8` ->
    /// `cuBLASLt INT8 GEMM -> INT32` -> `mr_dequant_i32_to_bf16_vec4_epilogue`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_linear_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        w_i8: &SharedBuffer,
        w_scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool> {
        self.run_int8_w8a8_with_quant(
            batch,
            w_i8,
            w_scales_f32,
            bias_bf16,
            y_bf16,
            m,
            k,
            n,
            |x_i8, x_sc| {
                W8Format::Int8.encode_rowwise_quant(self, batch, x_bf16, x_i8, x_sc, m, m, k)
            },
        )
    }

    /// Fused `AdaLN + Dynamic INT8 Quantize -> cuBLASLt INT8 GEMM -> Epilogue` on CUDA.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_adaln_linear_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        lin: &GpuLinear,
        y_bf16: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<bool> {
        let GpuWeightStorage::Int8Rowwise {
            weight_i8,
            scales_f32,
        } = &lin.storage
        else {
            return Ok(false);
        };
        if dim > 2048
            || !dim.is_multiple_of(8)
            || !mod_stride.is_multiple_of(8)
            || ![x_bf16, shift, scale]
                .iter()
                .all(|s| s.offset().is_multiple_of(16))
        {
            return Ok(false);
        }
        self.run_int8_w8a8_with_quant(
            batch,
            weight_i8,
            scales_f32,
            lin.bias.as_ref(),
            y_bf16,
            rows,
            dim,
            lin.out_features,
            |x_i8, x_sc| {
                W8Format::Int8.encode_adaln_quant(
                    self, batch, x_bf16, shift, scale, x_i8, x_sc, rows, rows, dim, tpf, eps,
                    mod_stride,
                )
            },
        )
    }

    /// Fused `GELU_tanh + Dynamic INT8 Quantize -> cuBLASLt INT8 GEMM -> Epilogue` on CUDA.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gelu_linear_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        lin: &GpuLinear,
        y_bf16: BufferSlice<'_>,
        rows: usize,
    ) -> Result<bool> {
        let GpuWeightStorage::Int8Rowwise {
            weight_i8,
            scales_f32,
        } = &lin.storage
        else {
            return Ok(false);
        };
        let cols = lin.in_features;
        if !cols.is_multiple_of(8) || !x_bf16.offset().is_multiple_of(16) {
            return Ok(false);
        }
        let c_u = to_u32(cols, "cols")?;
        self.run_int8_w8a8_with_quant(
            batch,
            weight_i8,
            scales_f32,
            lin.bias.as_ref(),
            y_bf16,
            rows,
            cols,
            lin.out_features,
            |x_i8, x_sc| {
                self.dispatch_rows(
                    batch,
                    &self.gelu_tanh_quantize_i8,
                    rows,
                    &[x_bf16, x_i8, x_sc],
                    &[c_u],
                );
                Ok(())
            },
        )
    }

    /// Fused `AdaLN+Quant_W8 -> cuBLASLt W8 QKV -> Dequant + Split + QK-RMSNorm + optional 3D
    /// RoPE` (`clade:DES-592`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_adaln_qkv_split_qknorm_rope_int8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        qkv_lin: &GpuLinear,
        q_norm: BufferSlice<'_>,
        k_norm: BufferSlice<'_>,
        rope: Option<(BufferSlice<'_>, BufferSlice<'_>, bool, bool)>,
        q_out: BufferSlice<'_>,
        k_out: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        num_tokens: usize,
        heads_num: usize,
        head_dim: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<bool> {
        let Some((w_buf, scales_f32, fmt)) = W8Format::from_storage(&qkv_lin.storage) else {
            return Ok(false);
        };
        let hidden = heads_num * head_dim;
        if head_dim != 128
            || hidden > 2048
            || qkv_lin.in_features != hidden
            || qkv_lin.out_features != 3 * hidden
            || !fmt.can_run(self, num_tokens, hidden, 3 * hidden)
            || !mod_stride.is_multiple_of(8)
            || ![x_bf16, shift, scale]
                .iter()
                .all(|s| s.offset().is_multiple_of(16))
            || ![q_out, k_out, v_out]
                .iter()
                .all(|s| s.offset().is_multiple_of(8))
        {
            return Ok(false);
        }
        let m_pad = fmt.pad_m(num_tokens);
        self.with_w8a8_slices(
            m_pad * hidden,
            num_tokens * 4,
            m_pad * 3 * hidden * fmt.acc_elem_bytes(),
            |x_q_s, x_sc_s, acc_s| {
                fmt.encode_adaln_quant(
                    self, batch, x_bf16, shift, scale, x_q_s, x_sc_s, num_tokens, m_pad, hidden,
                    tpf, eps, mod_stride,
                )?;
                if !fmt.encode_gemm(self, batch, x_q_s, w_buf, acc_s, m_pad, hidden, 3 * hidden)? {
                    return Ok(false);
                }
                let [n_u, h_u] = u32s([num_tokens, heads_num], "qkv_split")?;
                let (cos_s, sin_s, apply_q, apply_k) = match rope {
                    Some((c, s, aq, ak)) => (c, s, u32::from(aq), u32::from(ak)),
                    None => (
                        BufferSlice::whole(&self.dummy_buf),
                        BufferSlice::whole(&self.dummy_buf),
                        0,
                        0,
                    ),
                };
                let pipe = match fmt {
                    W8Format::Fp8 => &self.qkv_bf16_split_qknorm_rope_bf16,
                    W8Format::Int8 => &self.qkv_i32_split_qknorm_rope_bf16,
                };
                self.dispatch_scalars(
                    batch,
                    pipe,
                    (heads_num.div_ceil(4), num_tokens, 1),
                    (128, 1, 1),
                    &[
                        acc_s,
                        x_sc_s,
                        BufferSlice::whole(scales_f32),
                        self.opt_buf(qkv_lin.bias.as_ref()),
                        q_norm,
                        k_norm,
                        cos_s,
                        sin_s,
                        q_out,
                        k_out,
                        v_out,
                    ],
                    &[
                        Scalar::U(n_u),
                        Scalar::U(h_u),
                        Scalar::F(eps),
                        Scalar::U(u32::from(qkv_lin.bias.is_some())),
                        Scalar::U(apply_q),
                        Scalar::U(apply_k),
                    ],
                );
                Ok(true)
            },
        )
    }

    /// Fused `Quant_W8 -> cuBLASLt W8 GEMM -> Dequant + Strided Gate Residual` (`clade:DES-592`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_linear_gate_residual_int8_w8a8_cuda(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        lin: &GpuLinear,
        res_in: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        tpf: usize,
        mod_stride: usize,
    ) -> Result<bool> {
        let Some((w_buf, scales_f32, fmt)) = W8Format::from_storage(&lin.storage) else {
            return Ok(false);
        };
        let (k, n) = (lin.in_features, lin.out_features);
        if !fmt.can_run(self, rows, k, n)
            || !n.is_multiple_of(4)
            || !mod_stride.is_multiple_of(4)
            || ![x_bf16, res_in, gate, out_bf16]
                .iter()
                .all(|s| s.offset().is_multiple_of(8))
        {
            return Ok(false);
        }
        let m_pad = fmt.pad_m(rows);
        self.with_w8a8_slices(
            m_pad * k,
            rows * 4,
            m_pad * n * fmt.acc_elem_bytes(),
            |x_q_s, x_sc_s, acc_s| {
                fmt.encode_rowwise_quant(self, batch, x_bf16, x_q_s, x_sc_s, rows, m_pad, k)?;
                if !fmt.encode_gemm(self, batch, x_q_s, w_buf, acc_s, m_pad, k, n)? {
                    return Ok(false);
                }
                fmt.encode_gate_residual_epilogue(
                    self,
                    batch,
                    acc_s,
                    x_sc_s,
                    scales_f32,
                    lin.bias.as_ref(),
                    res_in,
                    gate,
                    out_bf16,
                    rows,
                    n,
                    tpf,
                    mod_stride,
                )?;
                Ok(true)
            },
        )
    }

    /// Fully fused MLP block (`AdaLN+Quant_W8 -> FC1 -> Dequant+GELU+Quant_W8 -> FC2 ->
    /// Dequant+GateResidual`, `clade:DES-592`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_adaln_mlp_fused_gate_residual_int8_cuda(
        &self,
        batch: &ScopedBatch,
        res_in: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        fc1: &GpuLinear,
        fc2: &GpuLinear,
        out_bf16: BufferSlice<'_>,
        rows: usize,
        tpf: usize,
        eps: f32,
        mod_stride: usize,
    ) -> Result<bool> {
        let (Some((w1_buf, w1_sc, fmt1)), Some((w2_buf, w2_sc, fmt2))) = (
            W8Format::from_storage(&fc1.storage),
            W8Format::from_storage(&fc2.storage),
        ) else {
            return Ok(false);
        };
        let fmt = match (fmt1, fmt2) {
            (W8Format::Fp8, W8Format::Fp8) => W8Format::Fp8,
            (W8Format::Int8, W8Format::Int8) => W8Format::Int8,
            _ => return Ok(false),
        };
        let (h, mlp_h) = (fc1.in_features, fc1.out_features);
        if fc2.in_features != mlp_h
            || fc2.out_features != h
            || h > 2048
            || !h.is_multiple_of(8)
            || !mlp_h.is_multiple_of(4)
            || !mod_stride.is_multiple_of(8)
            || !fmt.can_run(self, rows, h, mlp_h)
            || !fmt.can_run(self, rows, mlp_h, h)
            || ![res_in, shift, scale]
                .iter()
                .all(|s| s.offset().is_multiple_of(16))
            || ![gate, out_bf16]
                .iter()
                .all(|s| s.offset().is_multiple_of(8))
        {
            return Ok(false);
        }

        let m_pad = fmt.pad_m(rows);
        let acc_b = fmt.acc_elem_bytes();
        let x_sc_bytes = rows * 4;
        self.with_w8a8_scratch(
            m_pad * h.max(mlp_h),
            x_sc_bytes,
            m_pad * mlp_h.max(h) * acc_b,
            |scratch| {
                let x1_q = BufferSlice::whole(&scratch.x_i8).subslice(0, m_pad * h)?;
                let x1_sc = BufferSlice::whole(&scratch.x_scales).subslice(0, x_sc_bytes)?;
                let acc1 =
                    BufferSlice::whole(&scratch.acc_i32).subslice(0, m_pad * mlp_h * acc_b)?;
                let x2_q = BufferSlice::whole(&scratch.x_i8).subslice(0, m_pad * mlp_h)?;
                let x2_sc = BufferSlice::whole(&scratch.x_scales_alt).subslice(0, x_sc_bytes)?;
                let acc2 = BufferSlice::whole(&scratch.acc_i32).subslice(0, m_pad * h * acc_b)?;

                fmt.encode_adaln_quant(
                    self, batch, res_in, shift, scale, x1_q, x1_sc, rows, m_pad, h, tpf, eps,
                    mod_stride,
                )?;
                if !fmt.encode_gemm(self, batch, x1_q, w1_buf, acc1, m_pad, h, mlp_h)? {
                    return Ok(false);
                }

                let has_b1 = u32::from(fc1.bias.is_some());
                let gelu_bufs = [
                    acc1,
                    x1_sc,
                    BufferSlice::whole(w1_sc),
                    self.opt_buf(fc1.bias.as_ref()),
                    x2_q,
                    x2_sc,
                ];
                match fmt {
                    W8Format::Fp8 => {
                        let [rows_u, mlp4_u] = u32s([rows, mlp_h / 4], "mlp_gelu_fp8")?;
                        self.dispatch_rows(
                            batch,
                            &self.dequant_bf16_gelu_quantize_fp8,
                            m_pad,
                            &gelu_bufs,
                            &[rows_u, mlp4_u, has_b1],
                        );
                    }
                    W8Format::Int8 => {
                        let mlp_u = to_u32(mlp_h, "mlp_h")?;
                        self.dispatch_rows(
                            batch,
                            &self.dequant_i32_gelu_quantize_i8,
                            rows,
                            &gelu_bufs,
                            &[mlp_u, has_b1],
                        );
                    }
                }

                if !fmt.encode_gemm(self, batch, x2_q, w2_buf, acc2, m_pad, mlp_h, h)? {
                    return Ok(false);
                }
                fmt.encode_gate_residual_epilogue(
                    self,
                    batch,
                    acc2,
                    x2_sc,
                    w2_sc,
                    fc2.bias.as_ref(),
                    res_in,
                    gate,
                    out_bf16,
                    rows,
                    h,
                    tpf,
                    mod_stride,
                )?;
                Ok(true)
            },
        )
    }
}
