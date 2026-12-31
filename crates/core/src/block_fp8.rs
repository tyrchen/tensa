//! 2D block-wise FP8 (`float8_e4m3fn`, typically `128×128`) weight contract and reference
//! CPU quantizer/dequantizer matching DeepSeek-V3/V4, Qwen3-FP8, and ComfyUI FP8 checkpoints
//! (`clade:RFC-176`, `clade:DES-602`).
#![forbid(unsafe_code)]

use std::fmt;

use crate::{
    device::{Backend, DeviceBuffer},
    error::{BackendError, Result},
    fp8::{F8E4M3_MAX, f8e4m3_to_f32, f32_to_f8e4m3},
};

/// Default 2D FP8 block edge length used by DeepSeek / Qwen / ComfyUI FP8 checkpoints.
pub const DEFAULT_FP8_BLOCK_SIZE: u32 = 128;

/// Device-resident 2D block-scaled FP8 (`F8E4M3`) weight matrix `[out_dim, in_dim]`.
///
/// Stores `w_fp8` (1 byte/elem) alongside `scale_inv` (`F32`, `[ceil(out_dim / block_n),
/// ceil(in_dim / block_k)]`) where dequantization computes
/// `w[r, c] = f8e4m3_to_f32(w_fp8[r, c]) * scale_inv[r / block_n, c / block_k]`.
pub struct BlockFp8Weight<B: Backend> {
    /// Packed `F8E4M3` matrix `[out_dim, in_dim]`.
    pub w_fp8: B::Buffer,
    /// Per-2D-block `F32` inverse quantization scales `[scale_rows, scale_cols]`.
    pub scale_inv: B::Buffer,
    /// Logical output dimension `N`.
    pub out_dim: u32,
    /// Logical input dimension `K`.
    pub in_dim: u32,
    /// Block height along `out_dim` (`N`), typically `128`.
    pub block_n: u32,
    /// Block width along `in_dim` (`K`), typically `128`.
    pub block_k: u32,
}

impl<B: Backend> fmt::Debug for BlockFp8Weight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockFp8Weight")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("block_n", &self.block_n)
            .field("block_k", &self.block_k)
            .finish_non_exhaustive()
    }
}

/// Non-owning view into a [`BlockFp8Weight<B>`] for zero-allocation kernel dispatch.
pub struct BlockFp8View<'a, B: Backend> {
    /// Borrowed `F8E4M3` weight bytes `[out_dim, in_dim]`.
    pub w_fp8: B::View<'a>,
    /// Borrowed `F32` 2D scale matrix `[ceil(out_dim/block_n), ceil(in_dim/block_k)]`.
    pub scale_inv: B::View<'a>,
    /// Logical output dimension `N`.
    pub out_dim: u32,
    /// Logical input dimension `K`.
    pub in_dim: u32,
    /// Block height along `out_dim` (`N`).
    pub block_n: u32,
    /// Block width along `in_dim` (`K`).
    pub block_k: u32,
}

impl<B: Backend> Clone for BlockFp8View<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for BlockFp8View<'_, B> {}

impl<B: Backend> fmt::Debug for BlockFp8View<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockFp8View")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("block_n", &self.block_n)
            .field("block_k", &self.block_k)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlockFp8View<'_, B> {
    /// Number of scale columns (`ceil(in_dim / block_k)`).
    #[must_use]
    pub const fn scale_cols(&self) -> u32 {
        self.in_dim.div_ceil(self.block_k)
    }

    /// Number of scale rows (`ceil(out_dim / block_n)`).
    #[must_use]
    pub const fn scale_rows(&self) -> u32 {
        self.out_dim.div_ceil(self.block_n)
    }
}

impl<B: Backend> BlockFp8Weight<B> {
    /// Validates geometry and uploads host `F8E4M3` weights and `F32` `scale_inv` to `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero dimensions/block sizes or length mismatch, or
    /// propagates GPU allocation/upload errors.
    pub fn from_slices(
        dev: &B,
        w_fp8: &[u8],
        scale_inv: &[f32],
        out_dim: usize,
        in_dim: usize,
        block_n: u32,
        block_k: u32,
    ) -> Result<Self> {
        const K: &str = "BlockFp8Weight::from_slices";
        validate_block_fp8_geometry(
            K,
            w_fp8.len(),
            scale_inv.len(),
            out_dim,
            in_dim,
            block_n,
            block_k,
        )?;
        let out_u32 = u32::try_from(out_dim).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("out_dim={out_dim} exceeds u32::MAX"),
        })?;
        let in_u32 = u32::try_from(in_dim).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("in_dim={in_dim} exceeds u32::MAX"),
        })?;
        let w_buf = dev.device_buffer_from_slice(w_fp8)?;
        let s_buf = dev.device_buffer_from_slice(scale_inv)?;
        Ok(Self {
            w_fp8: w_buf,
            scale_inv: s_buf,
            out_dim: out_u32,
            in_dim: in_u32,
            block_n,
            block_k,
        })
    }

    /// Borrows this weight as a zero-cost [`BlockFp8View`].
    #[must_use]
    pub fn as_view(&self) -> BlockFp8View<'_, B> {
        BlockFp8View {
            w_fp8: self.w_fp8.view(),
            scale_inv: self.scale_inv.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            block_n: self.block_n,
            block_k: self.block_k,
        }
    }

    /// Total device memory bytes occupied by weights and scales.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.w_fp8.len_bytes() + self.scale_inv.len_bytes()
    }
}

fn validate_block_fp8_geometry(
    kernel: &'static str,
    w_len: usize,
    scale_len: usize,
    out_dim: usize,
    in_dim: usize,
    block_n: u32,
    block_k: u32,
) -> Result<(usize, usize)> {
    if out_dim == 0 || in_dim == 0 || block_n == 0 || block_k == 0 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "dimensions and block sizes must be > 0 (got {out_dim}x{in_dim}, block \
                 {block_n}x{block_k})"
            ),
        });
    }
    let expected_w = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "weight element count overflow".to_owned(),
        })?;
    if w_len != expected_w {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("w_fp8 len {w_len} != expected {expected_w} ({out_dim}x{in_dim})"),
        });
    }
    let scale_rows = out_dim.div_ceil(block_n as usize);
    let scale_cols = in_dim.div_ceil(block_k as usize);
    let expected_s =
        scale_rows
            .checked_mul(scale_cols)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "scale_inv element count overflow".to_owned(),
            })?;
    if scale_len != expected_s {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "scale_inv len {scale_len} != expected {expected_s} ({scale_rows}x{scale_cols})"
            ),
        });
    }
    Ok((scale_rows, scale_cols))
}

/// Quantizes a row-major `[out_dim, in_dim]` `f32` matrix into 2D block-scaled `F8E4M3` weights
/// and `F32` `scale_inv` (`[ceil(out_dim/block_n), ceil(in_dim/block_k)]`), supporting arbitrary
/// non-multiple tail blocks.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on zero dimensions/block sizes or length mismatch.
pub fn quantize_f32_to_block_fp8_e4m3(
    src: &[f32],
    out_dim: usize,
    in_dim: usize,
    block_n: u32,
    block_k: u32,
) -> Result<(Vec<u8>, Vec<f32>)> {
    const K: &str = "quantize_f32_to_block_fp8_e4m3";
    if out_dim == 0 || in_dim == 0 || block_n == 0 || block_k == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "dimensions and block sizes must be > 0".to_owned(),
        });
    }
    let expected = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "element count overflow".to_owned(),
        })?;
    if src.len() != expected {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("src len {} != expected {expected}", src.len()),
        });
    }
    let bn = block_n as usize;
    let bk = block_k as usize;
    let scale_rows = out_dim.div_ceil(bn);
    let scale_cols = in_dim.div_ceil(bk);

    let mut w_fp8 = vec![0_u8; expected];
    let mut scale_inv = vec![1.0_f32; scale_rows * scale_cols];

    for br in 0..scale_rows {
        let r0 = br * bn;
        let r1 = (r0 + bn).min(out_dim);
        for bc in 0..scale_cols {
            let c0 = bc * bk;
            let c1 = (c0 + bk).min(in_dim);
            let mut amax = 0.0_f32;
            for r in r0..r1 {
                let row = &src[r * in_dim + c0..r * in_dim + c1];
                for &v in row {
                    if v.is_finite() {
                        amax = amax.max(v.abs());
                    }
                }
            }
            let s = if amax == 0.0 {
                1.0_f32
            } else {
                ((f64::from(amax) / f64::from(F8E4M3_MAX)) as f32).max(f32::MIN_POSITIVE)
            };
            scale_inv[br * scale_cols + bc] = s;
            let inv_s = 1.0_f64 / f64::from(s);
            for r in r0..r1 {
                let src_row = &src[r * in_dim + c0..r * in_dim + c1];
                let dst_row = &mut w_fp8[r * in_dim + c0..r * in_dim + c1];
                for (dst, &v) in dst_row.iter_mut().zip(src_row) {
                    *dst = f32_to_f8e4m3((f64::from(v) * inv_s) as f32);
                }
            }
        }
    }
    Ok((w_fp8, scale_inv))
}

/// Dequantizes a 2D block-scaled `F8E4M3` matrix `[out_dim, in_dim]` into `f32`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on invalid geometry or mismatched buffer lengths.
pub fn dequantize_block_fp8_e4m3_to_f32(
    w_fp8: &[u8],
    scale_inv: &[f32],
    out_dim: usize,
    in_dim: usize,
    block_n: u32,
    block_k: u32,
) -> Result<Vec<f32>> {
    const K: &str = "dequantize_block_fp8_e4m3_to_f32";
    let (_, scale_cols) = validate_block_fp8_geometry(
        K,
        w_fp8.len(),
        scale_inv.len(),
        out_dim,
        in_dim,
        block_n,
        block_k,
    )?;
    let bn = block_n as usize;
    let bk = block_k as usize;
    let mut out = vec![0.0_f32; out_dim * in_dim];
    for r in 0..out_dim {
        let br = r / bn;
        let row_off = r * in_dim;
        for c in 0..in_dim {
            let bc = c / bk;
            let s = scale_inv[br * scale_cols + bc];
            out[row_off + c] = f8e4m3_to_f32(w_fp8[row_off + c]) * s;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_roundtrip_block_fp8_128x128_and_non_multiple_tail_blocks() {
        let (n, k) = (200, 300); // non-multiple of 128 on both axes -> 2x3 scale grid
        let src: Vec<f32> = (0..n * k)
            .map(|i| {
                let r = i / k;
                let c = i % k;
                // Distinct dynamic range per 128x128 tile
                let tile_gain = if r >= 128 && c >= 256 {
                    20.0
                } else if c >= 128 {
                    0.05
                } else {
                    1.5
                };
                tile_gain * (((i * 17) % 97) as f32 / 48.5 - 1.0)
            })
            .collect();
        let (q, scale_inv) =
            quantize_f32_to_block_fp8_e4m3(&src, n, k, 128, 128).expect("quantize");
        assert_eq!(scale_inv.len(), 2 * 3);
        let deq =
            dequantize_block_fp8_e4m3_to_f32(&q, &scale_inv, n, k, 128, 128).expect("dequantize");
        for (&a, &b) in src.iter().zip(&deq) {
            let err = (a - b).abs();
            assert!(err <= a.abs() * 0.07 + 2e-2, "a={a}, b={b}, err={err}");
        }
        // Reject wrong scale_inv length
        assert!(dequantize_block_fp8_e4m3_to_f32(&q, &scale_inv[..5], n, k, 128, 128).is_err());
        assert!(quantize_f32_to_block_fp8_e4m3(&src, n, k, 0, 128).is_err());
    }
}
