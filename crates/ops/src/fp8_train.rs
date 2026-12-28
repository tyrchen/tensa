//! GPU-first Mixed FP8 Training Kernels (`F8E4M3` / `F8E5M2`, `clade:DES-545` §2.3 #5,
//! `clade:PLAN-125` PR-6.2).
//!
//! Provides fused per-tensor quantization + device `atomicMax` amax reduction, 32×33 tiled fused
//! transpose + quantization + amax, dequantization, and zero-D2H device-side delayed scale
//! history updates with `max_nan_strikes` circuit-breaker tracking.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, DType, DeviceView, F8E4M3_MAX, F8E5M2_MAX, KernelEncoder, KernelLibrary,
    Result,
};

/// FP8 operand encoding format selected for fused quantization / dequantization kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Fp8Format {
    /// OCP `float8_e4m3fn` (`max = 448.0`, forward activations & weights).
    E4m3 = 0,
    /// OCP `float8_e5m2` (`max = 57344.0`, backward upstream gradients `dY`).
    E5m2 = 1,
}

impl Fp8Format {
    /// Maximum finite representable magnitude for this FP8 format.
    #[must_use]
    pub const fn max_finite(self) -> f32 {
        match self {
            Self::E4m3 => F8E4M3_MAX,
            Self::E5m2 => F8E5M2_MAX,
        }
    }

    /// Matching [`DType`] variant.
    #[must_use]
    pub const fn dtype(self) -> DType {
        match self {
            Self::E4m3 => DType::F8E4M3,
            Self::E5m2 => DType::F8E5M2,
        }
    }
}

/// `#[repr(C)]` parameters for fused quantization and dequantization kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8QuantParams {
    /// Number of scalar elements.
    pub count: u32,
    /// Format tag (`0 = E4M3`, `1 = E5M2`).
    pub format: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for fused tiled transpose + FP8 quantization + amax kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8TransposeQuantParams {
    /// Input row count `R`.
    pub rows: u32,
    /// Input column count `C` (output shape is `[C, R]`).
    pub cols: u32,
    /// Format tag (`0 = E4M3`, `1 = E5M2`).
    pub format: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for device-side delayed scaling update kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8DelayedUpdateParams {
    /// Target FP8 maximum finite magnitude (`448.0` for E4M3, `57344.0` for E5M2).
    pub fp8_max: f32,
    /// Power-of-two safety margin (`scale = fp8_max / (amax * 2^margin)`).
    pub margin: i32,
    /// Circular history window length (`>= 1`).
    pub history_len: u32,
    /// NaN/Inf strike count triggering BF16 circuit-breaker fallback (`0` disables fallback).
    pub max_nan_strikes: u32,
}

fn check_view_bytes<B: Backend>(
    kernel: &'static str,
    name: &'static str,
    view: &B::View<'_>,
    min_bytes: usize,
) -> Result<()> {
    if view.len_bytes() < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "{name} buffer too small ({} < {min_bytes} bytes)",
                view.len_bytes()
            ),
        });
    }
    Ok(())
}

/// Pre-compiled backend-neutral mixed FP8 training kernels (`E4M3` / `E5M2`).
pub struct SharedFp8TrainOps<B: Backend> {
    is_cuda: bool,
    quant_amax_f32: B::Kernel,
    quant_amax_bf16: B::Kernel,
    quant_transpose_amax_f32: B::Kernel,
    quant_transpose_amax_bf16: B::Kernel,
    dequant_to_f32: B::Kernel,
    dequant_to_bf16: B::Kernel,
    update_delayed_scale_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedFp8TrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedFp8TrainOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedFp8TrainOps<B> {
    /// Resolves all mixed FP8 training kernels from `library`.
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if any kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Resolves all mixed FP8 training kernels with backend-specific CTA geometry (`is_cuda`).
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if any kernel symbol is missing.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            quant_amax_f32: library.kernel("fp8_quant_amax_f32")?,
            quant_amax_bf16: library.kernel("fp8_quant_amax_bf16")?,
            quant_transpose_amax_f32: library.kernel("fp8_quant_transpose_amax_f32")?,
            quant_transpose_amax_bf16: library.kernel("fp8_quant_transpose_amax_bf16")?,
            dequant_to_f32: library.kernel("fp8_dequant_to_f32")?,
            dequant_to_bf16: library.kernel("fp8_dequant_to_bf16")?,
            update_delayed_scale_f32: library.kernel("fp8_update_delayed_scale_f32")?,
        })
    }

    /// Fused quantization (`F32` -> `E4M3` or `E5M2`) + device `atomicMax` amax reduction.
    ///
    /// Caller must zero `amax_bits_out` (`>= 4` bytes) once before accumulating for the step.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds/count overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_amax_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_f32: B::View<'_>,
        dst_fp8: B::View<'_>,
        scale: B::View<'_>,
        amax_bits_out: B::View<'_>,
        count: usize,
        format: Fp8Format,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let src_bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_quant_amax_f32",
                reason: "src byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("fp8_quant_amax_f32", "src", &src_f32, src_bytes)?;
        check_view_bytes::<B>("fp8_quant_amax_f32", "dst", &dst_fp8, count)?;
        check_view_bytes::<B>("fp8_quant_amax_f32", "scale", &scale, 4)?;
        check_view_bytes::<B>("fp8_quant_amax_f32", "amax_bits_out", &amax_bits_out, 4)?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_quant_amax_f32",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = Fp8QuantParams {
            count: count_u32,
            format: format as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let blocks = count.div_ceil(1024).clamp(1, 512);
        enc.set_kernel(&self.quant_amax_f32)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_fp8)?;
        enc.set_buffer(2, scale)?;
        enc.set_buffer(3, amax_bits_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// Fused quantization (`BF16` -> `E4M3` or `E5M2`) + device `atomicMax` amax reduction.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds/count overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_amax_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_bf16: B::View<'_>,
        dst_fp8: B::View<'_>,
        scale: B::View<'_>,
        amax_bits_out: B::View<'_>,
        count: usize,
        format: Fp8Format,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let src_bytes = count
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_quant_amax_bf16",
                reason: "src byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("fp8_quant_amax_bf16", "src", &src_bf16, src_bytes)?;
        check_view_bytes::<B>("fp8_quant_amax_bf16", "dst", &dst_fp8, count)?;
        check_view_bytes::<B>("fp8_quant_amax_bf16", "scale", &scale, 4)?;
        check_view_bytes::<B>("fp8_quant_amax_bf16", "amax_bits_out", &amax_bits_out, 4)?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_quant_amax_bf16",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = Fp8QuantParams {
            count: count_u32,
            format: format as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let blocks = count.div_ceil(1024).clamp(1, 512);
        enc.set_kernel(&self.quant_amax_bf16)?;
        enc.set_buffer(0, src_bf16)?;
        enc.set_buffer(1, dst_fp8)?;
        enc.set_buffer(2, scale)?;
        enc.set_buffer(3, amax_bits_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// Fused 32×33 tiled transpose + FP8 quantization + amax (`F32` `[rows, cols]` -> FP8
    /// `[cols, rows]`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds/dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_transpose_amax_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_f32: B::View<'_>,
        dst_t_fp8: B::View<'_>,
        scale: B::View<'_>,
        amax_bits_out: B::View<'_>,
        rows: usize,
        cols: usize,
        format: Fp8Format,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_quant_transpose_amax_f32",
                reason: "rows * cols overflow".to_owned(),
            })?;
        let src_bytes = numel
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_quant_transpose_amax_f32",
                reason: "src byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("fp8_quant_transpose_amax_f32", "src", &src_f32, src_bytes)?;
        check_view_bytes::<B>("fp8_quant_transpose_amax_f32", "dst_t", &dst_t_fp8, numel)?;
        check_view_bytes::<B>("fp8_quant_transpose_amax_f32", "scale", &scale, 4)?;
        check_view_bytes::<B>(
            "fp8_quant_transpose_amax_f32",
            "amax_bits_out",
            &amax_bits_out,
            4,
        )?;
        let rows_u32 = u32::try_from(rows).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_quant_transpose_amax_f32",
            reason: format!("rows={rows} exceeds u32::MAX"),
        })?;
        let cols_u32 = u32::try_from(cols).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_quant_transpose_amax_f32",
            reason: format!("cols={cols} exceeds u32::MAX"),
        })?;
        let params = Fp8TransposeQuantParams {
            rows: rows_u32,
            cols: cols_u32,
            format: format as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.quant_transpose_amax_f32)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_t_fp8)?;
        enc.set_buffer(2, scale)?;
        enc.set_buffer(3, amax_bits_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((cols.div_ceil(32), rows.div_ceil(32), 1), (256, 1, 1))
    }

    /// Fused 32×33 tiled transpose + FP8 quantization + amax (`BF16` `[rows, cols]` -> FP8
    /// `[cols, rows]`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds/dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_transpose_amax_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_bf16: B::View<'_>,
        dst_t_fp8: B::View<'_>,
        scale: B::View<'_>,
        amax_bits_out: B::View<'_>,
        rows: usize,
        cols: usize,
        format: Fp8Format,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let numel = rows
            .checked_mul(cols)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_quant_transpose_amax_bf16",
                reason: "rows * cols overflow".to_owned(),
            })?;
        let src_bytes = numel
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_quant_transpose_amax_bf16",
                reason: "src byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("fp8_quant_transpose_amax_bf16", "src", &src_bf16, src_bytes)?;
        check_view_bytes::<B>("fp8_quant_transpose_amax_bf16", "dst_t", &dst_t_fp8, numel)?;
        check_view_bytes::<B>("fp8_quant_transpose_amax_bf16", "scale", &scale, 4)?;
        check_view_bytes::<B>(
            "fp8_quant_transpose_amax_bf16",
            "amax_bits_out",
            &amax_bits_out,
            4,
        )?;
        let rows_u32 = u32::try_from(rows).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_quant_transpose_amax_bf16",
            reason: format!("rows={rows} exceeds u32::MAX"),
        })?;
        let cols_u32 = u32::try_from(cols).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_quant_transpose_amax_bf16",
            reason: format!("cols={cols} exceeds u32::MAX"),
        })?;
        let params = Fp8TransposeQuantParams {
            rows: rows_u32,
            cols: cols_u32,
            format: format as u32,
            _pad0: 0,
        };
        enc.set_kernel(&self.quant_transpose_amax_bf16)?;
        enc.set_buffer(0, src_bf16)?;
        enc.set_buffer(1, dst_t_fp8)?;
        enc.set_buffer(2, scale)?;
        enc.set_buffer(3, amax_bits_out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((cols.div_ceil(32), rows.div_ceil(32), 1), (256, 1, 1))
    }

    /// Dequantizes FP8 (`E4M3` or `E5M2`) -> `F32` multiplying by `inv_scale[0]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds/count overflow.
    pub fn dequant_to_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_fp8: B::View<'_>,
        dst_f32: B::View<'_>,
        inv_scale: B::View<'_>,
        count: usize,
        format: Fp8Format,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let dst_bytes = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_dequant_to_f32",
                reason: "dst byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("fp8_dequant_to_f32", "src", &src_fp8, count)?;
        check_view_bytes::<B>("fp8_dequant_to_f32", "dst", &dst_f32, dst_bytes)?;
        check_view_bytes::<B>("fp8_dequant_to_f32", "inv_scale", &inv_scale, 4)?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_dequant_to_f32",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = Fp8QuantParams {
            count: count_u32,
            format: format as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.dequant_to_f32)?;
        enc.set_buffer(0, src_fp8)?;
        enc.set_buffer(1, dst_f32)?;
        enc.set_buffer(2, inv_scale)?;
        enc.set_bytes(3, &params)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (256.min(work), 1, 1))
    }

    /// Dequantizes FP8 (`E4M3` or `E5M2`) -> `BF16` multiplying by `inv_scale[0]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds/count overflow.
    pub fn dequant_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_fp8: B::View<'_>,
        dst_bf16: B::View<'_>,
        inv_scale: B::View<'_>,
        count: usize,
        format: Fp8Format,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let dst_bytes = count
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_dequant_to_bf16",
                reason: "dst byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>("fp8_dequant_to_bf16", "src", &src_fp8, count)?;
        check_view_bytes::<B>("fp8_dequant_to_bf16", "dst", &dst_bf16, dst_bytes)?;
        check_view_bytes::<B>("fp8_dequant_to_bf16", "inv_scale", &inv_scale, 4)?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "fp8_dequant_to_bf16",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = Fp8QuantParams {
            count: count_u32,
            format: format as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.dequant_to_bf16)?;
        enc.set_buffer(0, src_fp8)?;
        enc.set_buffer(1, dst_bf16)?;
        enc.set_buffer(2, inv_scale)?;
        enc.set_bytes(3, &params)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (256.min(work), 1, 1))
    }

    /// Zero-D2H device-side delayed scaling update (`amax_history` circular window + `scale` /
    /// `inv_scale` refresh + `nan_strikes` circuit breaker).
    ///
    /// - `amax_cur_bits`: 4 bytes (`u32`, reset to `0` on exit)
    /// - `amax_history`: `history_len * 4` bytes (`f32`)
    /// - `scale_buf`: `8` bytes (`[scale, inv_scale]`)
    /// - `state_u32`: `16` bytes (`[cursor, nan_strikes, skip_step, fallen_back_bf16]`)
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on undersized buffers or `history_len == 0`.
    pub fn update_delayed_scale_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        amax_cur_bits: B::View<'_>,
        amax_history: B::View<'_>,
        scale_buf: B::View<'_>,
        state_u32: B::View<'_>,
        params: Fp8DelayedUpdateParams,
    ) -> Result<()> {
        if params.history_len == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "fp8_update_delayed_scale_f32",
                reason: "history_len must be >= 1".to_owned(),
            });
        }
        let hist_bytes = (params.history_len as usize)
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "fp8_update_delayed_scale_f32",
                reason: "history byte length overflow".to_owned(),
            })?;
        check_view_bytes::<B>(
            "fp8_update_delayed_scale_f32",
            "amax_cur",
            &amax_cur_bits,
            4,
        )?;
        check_view_bytes::<B>(
            "fp8_update_delayed_scale_f32",
            "amax_history",
            &amax_history,
            hist_bytes,
        )?;
        check_view_bytes::<B>("fp8_update_delayed_scale_f32", "scale_buf", &scale_buf, 8)?;
        check_view_bytes::<B>("fp8_update_delayed_scale_f32", "state_u32", &state_u32, 16)?;
        enc.set_kernel(&self.update_delayed_scale_f32)?;
        enc.set_buffer(0, amax_cur_bits)?;
        enc.set_buffer(1, amax_history)?;
        enc.set_buffer(2, scale_buf)?;
        enc.set_buffer(3, state_u32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (1, 1, 1))
    }
}
