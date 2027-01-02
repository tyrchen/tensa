//! Weight representations (native `BF16` and load-time MLX-affine `Q8` / `Q4` group-64).

use tensa_core::{DeviceBuffer, quantize_bf16_mlx_affine};

use crate::{
    core::Precision,
    metal_runtime::{
        buffer::MetalBuffer,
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
                let expected_bytes = rows * cols * 2;
                let mut raw_bf16 = src.to_vec::<u8>()?;
                raw_bf16.truncate(expected_bytes);
                drop(src);

                let (packed, scales_bf, biases_bf) = quantize_bf16_mlx_affine(
                    &raw_bf16,
                    rows,
                    cols,
                    u32::from(bits),
                    QUANT_GROUP_SIZE as u32,
                )?;
                let scales_u16: Vec<u16> = scales_bf.into_iter().map(half::bf16::to_bits).collect();
                let biases_u16: Vec<u16> = biases_bf.into_iter().map(half::bf16::to_bits).collect();

                let q_buf = ctx.buffer_from_slice(&packed)?;
                let scales = ctx.buffer_from_slice(&scales_u16)?;
                let biases = ctx.buffer_from_slice(&biases_u16)?;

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
