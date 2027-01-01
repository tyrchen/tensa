//! Owned device-resident NVFP4 `[1, 16]` quantized linear weight storage (`NvfpWeight<B>`)
//! supporting both row-major ModelOpt layout and SM80+ Marlin tile-repacked layout
//! (`clade:DES-525`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceBuffer, Result};

use crate::{
    nvfp::{Nvfp4View, repack_nvfp4_marlin_2d},
    quant_ops::should_repack_affine_marlin,
};

/// Device-resident NVIDIA NVFP4 `[1, 16]` (`E2M1` + `F8_E4M3` block scales + global `outer_scale`)
/// 2D weight matrix `[out_dim, in_dim]`, stored either in row-major ModelOpt layout or CUDA SM80+
/// Marlin tile-repacked layout.
pub struct NvfpWeight<B: Backend> {
    /// Packed `E2M1` weight bytes (`[out_dim, in_dim / 2]`), row-major or Marlin-repacked.
    pub packed: B::Buffer,
    /// Per-16-element `F8_E4M3` block scales (`[out_dim, in_dim / 16]`), row-major or Marlin.
    pub scales: B::Buffer,
    /// Global outer scale (`amax / outer_scale_denominator`).
    pub outer_scale: f32,
    /// Logical output dimension `N`.
    pub out_dim: usize,
    /// Logical input dimension `K` (multiple of `16`; multiple of `64` when `is_marlin` is
    /// `true`).
    pub in_dim: usize,
    /// Whether `packed` and `scales` are repacked via [`repack_nvfp4_marlin_2d`].
    pub is_marlin: bool,
}

impl<B: Backend> fmt::Debug for NvfpWeight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvfpWeight")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("outer_scale", &self.outer_scale)
            .field("is_marlin", &self.is_marlin)
            .field("bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> NvfpWeight<B> {
    /// Validates row-major NVFP4 packed bytes (`[out_dim, in_dim / 2]`) and `F8_E4M3` block scale
    /// bytes (`[out_dim, in_dim / 16]`), automatically repacking into SM80+ Marlin tiles on CUDA
    /// when `allow_marlin` is `true` and dimensions satisfy Marlin alignment (`out_dim % 16 == 0`,
    /// `in_dim % 64 == 0`), and uploads them to `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid alignment, non-finite `outer_scale`, or
    /// byte length mismatch, or propagates GPU upload errors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_bytes(
        dev: &B,
        packed: &[u8],
        scales: &[u8],
        outer_scale: f32,
        out_dim: usize,
        in_dim: usize,
        allow_marlin: bool,
    ) -> Result<Self> {
        const K: &str = "NvfpWeight::from_raw_bytes";
        validate_nvfp_geometry(K, packed.len(), scales.len(), outer_scale, out_dim, in_dim)?;

        if allow_marlin
            && out_dim.is_multiple_of(16)
            && in_dim.is_multiple_of(64)
            && should_repack_affine_marlin(dev)
        {
            let (w_marlin, ws_marlin) = repack_nvfp4_marlin_2d(packed, scales, out_dim, in_dim)?;
            return Ok(Self {
                packed: dev.device_buffer_from_slice(&w_marlin)?,
                scales: dev.device_buffer_from_slice(&ws_marlin)?,
                outer_scale,
                out_dim,
                in_dim,
                is_marlin: true,
            });
        }

        Ok(Self {
            packed: dev.device_buffer_from_slice(packed)?,
            scales: dev.device_buffer_from_slice(scales)?,
            outer_scale,
            out_dim,
            in_dim,
            is_marlin: false,
        })
    }

    /// Wraps pre-uploaded NVFP4 device buffers without re-uploading after validating alignment and
    /// exact buffer lengths.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid alignment, non-finite `outer_scale`, or
    /// undersized buffers.
    pub fn from_buffers(
        packed: B::Buffer,
        scales: B::Buffer,
        outer_scale: f32,
        out_dim: usize,
        in_dim: usize,
        is_marlin: bool,
    ) -> Result<Self> {
        const K: &str = "NvfpWeight::from_buffers";
        if is_marlin && (!out_dim.is_multiple_of(16) || !in_dim.is_multiple_of(64)) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "Marlin NVFP4 requires out_dim%16==0 and in_dim%64==0, got ({out_dim}, \
                     {in_dim})"
                ),
            });
        }
        validate_nvfp_geometry(
            K,
            packed.len_bytes(),
            scales.len_bytes(),
            outer_scale,
            out_dim,
            in_dim,
        )?;
        Ok(Self {
            packed,
            scales,
            outer_scale,
            out_dim,
            in_dim,
            is_marlin,
        })
    }

    /// Borrows this weight as a zero-cost [`Nvfp4View`].
    #[must_use]
    pub fn as_view(&self) -> Nvfp4View<'_, B> {
        Nvfp4View {
            packed: self.packed.view(),
            scales: self.scales.view(),
            outer_scale: self.outer_scale,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
        }
    }

    /// Total device memory bytes occupied by packed weights and block scales.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.packed.len_bytes() + self.scales.len_bytes()
    }
}

fn validate_nvfp_geometry(
    kernel: &'static str,
    packed_len: usize,
    scales_len: usize,
    outer_scale: f32,
    out_dim: usize,
    in_dim: usize,
) -> Result<()> {
    if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(16) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "NVFP4 requires out_dim > 0 and in_dim % 16 == 0, got ({out_dim}, {in_dim})"
            ),
        });
    }
    if !outer_scale.is_finite() {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("non-finite NVFP4 outer_scale {outer_scale}"),
        });
    }
    let pk_need = out_dim
        .checked_mul(in_dim / 2)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "NVFP4 packed byte count overflow".to_owned(),
        })?;
    let sc_need = out_dim
        .checked_mul(in_dim / 16)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "NVFP4 scale byte count overflow".to_owned(),
        })?;
    if packed_len != pk_need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("packed len {packed_len} != expected {pk_need} ({out_dim}x{in_dim})"),
        });
    }
    if scales_len != sc_need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("scales len {scales_len} != expected {sc_need} ({out_dim}x{in_dim})"),
        });
    }
    Ok(())
}
