//! Weight representations (native `BF16` and load-time GPU affine `Q8` / `Q4` group-64).

use tensa_core::{CommandList, DeviceBuffer, KernelEncoder};

use crate::{
    core::Precision,
    metal_runtime::{
        buffer::{MetalBuffer, StorageMode},
        context::MetalContext,
        error::{MetalError, Result},
    },
};

/// Quantization group size used by `Q8` and `Q4` affine kernels.
pub const QUANT_GROUP_SIZE: usize = 64;

/// A 2D or stacked-3D matrix weight stored on GPU in `BF16`, `Q8`, or `Q4` precision.
#[derive(Debug)]
pub enum WeightMatrix {
    /// Native `BF16` row-major buffer `[rows, cols]`.
    Bf16 {
        /// Backing `BF16` buffer.
        buf: MetalBuffer,
        /// Number of output rows (or `experts * rows` for stacked MoE weights).
        rows: usize,
        /// Inner reduction dimension `K`.
        cols: usize,
    },
    /// Affine group-64 quantized buffer (`w_hat = scale * q + bias`).
    Affine {
        /// Packed quantized weights (`[rows, cols]` for 8-bit, `[rows, cols/2]` for 4-bit).
        q_buf: MetalBuffer,
        /// Per-group BF16 scales `[rows, cols / 64]`.
        scales: MetalBuffer,
        /// Per-group BF16 zero-point biases `[rows, cols / 64]`.
        biases: MetalBuffer,
        /// Bit-width (`4` or `8`).
        bits: u8,
        /// Number of rows.
        rows: usize,
        /// Inner reduction dimension `K` (multiple of 64).
        cols: usize,
    },
}

impl WeightMatrix {
    /// Wraps an existing `BF16` buffer as a [`WeightMatrix::Bf16`].
    #[must_use]
    pub const fn bf16(buf: MetalBuffer, rows: usize, cols: usize) -> Self {
        Self::Bf16 { buf, rows, cols }
    }

    /// Converts a `BF16` GPU buffer into `precision` on GPU at load time, immediately dropping
    /// the original `BF16` buffer when `Q8` or `Q4` is selected.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if dimensions are incompatible with group-64 quantization or GPU
    /// dispatch fails.
    pub fn from_bf16_buffer(
        ctx: &MetalContext,
        src: MetalBuffer,
        rows: usize,
        cols: usize,
        precision: Precision,
    ) -> Result<Self> {
        match precision {
            Precision::Bf16 => Ok(Self::Bf16 {
                buf: src,
                rows,
                cols,
            }),
            Precision::Q8 | Precision::Q4 => {
                if !cols.is_multiple_of(QUANT_GROUP_SIZE) {
                    return Err(MetalError::InvalidArgs {
                        kernel: "requantize_bf16",
                        reason: format!("cols ({cols}) must be a multiple of {QUANT_GROUP_SIZE}"),
                    });
                }
                let bits: u8 = if precision == Precision::Q8 { 8 } else { 4 };
                let q_bytes = if bits == 8 {
                    rows * cols
                } else {
                    rows * (cols / 2)
                };
                let n_groups = cols / QUANT_GROUP_SIZE;
                let meta_bytes = rows * n_groups * 2;

                let q_buf = ctx.alloc_buffer(q_bytes, StorageMode::Private)?;
                let scales = ctx.alloc_buffer(meta_bytes, StorageMode::Private)?;
                let biases = ctx.alloc_buffer(meta_bytes, StorageMode::Private)?;

                let kernel_name = if bits == 8 {
                    "requantize_bf16_q8"
                } else {
                    "requantize_bf16_q4"
                };
                let pipe = ctx.pipeline(kernel_name)?;
                let mut batch = ctx.begin_batch()?;
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct RequantParams {
                    rows: u32,
                    cols: u32,
                }
                let params = RequantParams {
                    rows: rows as u32,
                    cols: cols as u32,
                };
                batch.set_kernel(&pipe)?;
                batch.set_buffer(0, src.view())?;
                batch.set_buffer(1, q_buf.view())?;
                batch.set_buffer(2, scales.view())?;
                batch.set_buffer(3, biases.view())?;
                batch.set_bytes(4, &params)?;
                batch.dispatch_threadgroups((n_groups, rows, 1), (32, 1, 1))?;
                batch.commit_and_wait()?;
                drop(src);

                Ok(Self::Affine {
                    q_buf,
                    scales,
                    biases,
                    bits,
                    rows,
                    cols,
                })
            }
        }
    }

    /// Collects references to all backing [`MetalBuffer`]s for `MTLResidencySet` registration.
    pub fn push_buffers<'a>(&'a self, out: &mut Vec<&'a MetalBuffer>) {
        match self {
            Self::Bf16 { buf, .. } => out.push(buf),
            Self::Affine {
                q_buf,
                scales,
                biases,
                ..
            } => {
                out.push(q_buf);
                out.push(scales);
                out.push(biases);
            }
        }
    }

    /// Total GPU bytes occupied by this matrix.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { buf, .. } => buf.len_bytes(),
            Self::Affine {
                q_buf,
                scales,
                biases,
                ..
            } => q_buf.len_bytes() + scales.len_bytes() + biases.len_bytes(),
        }
    }
}
