//! GPU-first Group-Wise Straight-Through Estimator (STE) QAT kernels (`clade:DES-545` §2.3 #1,
//! D2; `clade:PLAN-125` PR-1.1).
//!
//! Provides bit-exact MLX-affine (`MlxAffine`) and symmetric (`Symmetric`) group-wise fake
//! quantization across CPU, Apple Metal, and NVIDIA CUDA with zero host synchronization:
//! - Supports `bits ∈ {2, 3, 4, 6, 8}` and `group_size ∈ {32, 64, 128}`.
//! - `MlxAffine` strictly reproduces `tensa_core::quantize_bf16_mlx_affine` (signed-scale exact
//!   zero-point edge selection, BF16-rounded `scale`/`bias`, round-half-away-from-zero, and FMA
//!   dequantization) so `dequant(quant(W)) == fake_quantize_group_ste(W)` with `max_abs_err ==
//!   0.0`.
//! - Backward STE optionally masks out-of-range elements using a 1-bit packed `u32` clip mask (32x
//!   smaller than an FP32 mask).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Quantization scheme for group-wise STE QAT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum QatScheme {
    /// MLX-compatible group affine quantization with exact-zero signed-scale edge selection and
    /// BF16-rounded `(scale, bias)` storage (bit-exact with `tensa_core::quant`).
    MlxAffine = 0,
    /// Symmetric signed quantization `q ∈ [-qmax, qmax]`, `scale = max(absmax / qmax, 1e-7)`.
    Symmetric = 1,
}

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal (`qat_ste.metal`), and CUDA
/// (`qat_ste.cu`) for [`SharedQatOps::fake_quantize_group_ste_fwd_f32`] / `bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupQatParams {
    /// Total number of groups (`total_elements / group_size`).
    pub num_groups: u32,
    /// Group length (`32`, `64`, or `128`).
    pub group_size: u32,
    /// Quantization bit width (`2`, `3`, `4`, `6`, or `8`).
    pub bits: u32,
    /// [`QatScheme`] discriminant (`0` = `MlxAffine`, `1` = `Symmetric`).
    pub scheme: u32,
    /// Non-zero to write the 1-bit packed in-range mask (`num_groups * (group_size / 32)` words).
    pub write_mask: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedQatOps::fake_quantize_ste_bwd_f32`] / `bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QatSteBwdParams {
    /// Total scalar element count.
    pub count: u32,
    /// Non-zero to zero gradients whose corresponding bit in `clip_mask` is `0`.
    pub apply_mask: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// Validates group-wise QAT geometry and parameters.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on unsupported `bits`, `group_size`, or non-divisible
/// element count.
pub fn validate_group_qat_spec(
    kernel: &'static str,
    total_elems: usize,
    bits: u32,
    group_size: u32,
) -> Result<usize> {
    if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("unsupported QAT bits={bits} (expected one of 2, 3, 4, 6, 8)"),
        });
    }
    if !matches!(group_size, 32 | 64 | 128) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "unsupported QAT group_size={group_size} (expected one of 32, 64, 128)"
            ),
        });
    }
    let gs = group_size as usize;
    if !total_elems.is_multiple_of(gs) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "total element count {total_elems} must be divisible by group_size={group_size}"
            ),
        });
    }
    let _ = u32::try_from(total_elems).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("total_elems={total_elems} exceeds u32::MAX"),
    })?;
    Ok(total_elems / gs)
}

/// Number of `u32` words required for the 1-bit packed STE clip mask of `total_elems` elements.
#[inline]
#[must_use]
pub const fn qat_clip_mask_words(total_elems: usize) -> usize {
    total_elems.div_ceil(32)
}

fn check_qat_buffer_bytes<B: Backend>(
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

#[allow(clippy::too_many_arguments)]
fn validate_qat_views<B: Backend>(
    kernel: &'static str,
    a: &B::View<'_>,
    a_name: &'static str,
    b: &B::View<'_>,
    b_name: &'static str,
    mask: &B::View<'_>,
    elem_count: usize,
    elem_bytes: usize,
    use_mask: bool,
) -> Result<()> {
    let data_bytes =
        elem_count
            .checked_mul(elem_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "element byte length overflow".to_owned(),
            })?;
    check_qat_buffer_bytes::<B>(kernel, a_name, a, data_bytes)?;
    check_qat_buffer_bytes::<B>(kernel, b_name, b, data_bytes)?;
    if use_mask {
        let mask_bytes = qat_clip_mask_words(elem_count)
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "clip_mask byte length overflow".to_owned(),
            })?;
        check_qat_buffer_bytes::<B>(kernel, "clip_mask", mask, mask_bytes)?;
    }
    Ok(())
}

/// Pre-compiled backend-neutral Group-STE QAT kernels (`CPU` / `Metal` / `CUDA`).
pub struct SharedQatOps<B: Backend> {
    is_cuda: bool,
    fwd_f32: B::Kernel,
    fwd_bf16: B::Kernel,
    bwd_f32: B::Kernel,
    bwd_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedQatOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedQatOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedQatOps<B> {
    /// Resolves all Group-STE QAT kernels from `library`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any QAT kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Resolves all Group-STE QAT kernels with backend-specific CTA geometry (`is_cuda`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any QAT kernel symbol is missing.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            fwd_f32: library.kernel("fake_quantize_group_ste_fwd_f32")?,
            fwd_bf16: library.kernel("fake_quantize_group_ste_fwd_bf16")?,
            bwd_f32: library.kernel("fake_quantize_ste_bwd_f32")?,
            bwd_bf16: library.kernel("fake_quantize_ste_bwd_bf16")?,
        })
    }

    /// Encodes FP32 group-wise STE QAT forward (`src_f32 -> dst_f32`, optional 1-bit packed
    /// `clip_mask_u32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid QAT spec or count overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn fake_quantize_group_ste_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        clip_mask: B::View<'_>,
        total_elems: usize,
        bits: u32,
        group_size: u32,
        scheme: QatScheme,
        write_mask: bool,
    ) -> Result<()> {
        let num_groups = validate_group_qat_spec(
            "fake_quantize_group_ste_fwd_f32",
            total_elems,
            bits,
            group_size,
        )?;
        if num_groups == 0 {
            return Ok(());
        }
        validate_qat_views::<B>(
            "fake_quantize_group_ste_fwd_f32",
            &src,
            "src",
            &dst,
            "dst",
            &clip_mask,
            total_elems,
            4,
            write_mask,
        )?;
        let num_groups_u32 = u32::try_from(num_groups).map_err(|_| BackendError::InvalidArgs {
            kernel: "fake_quantize_group_ste_fwd_f32",
            reason: format!("num_groups={num_groups} exceeds u32::MAX"),
        })?;
        let params = GroupQatParams {
            num_groups: num_groups_u32,
            group_size,
            bits,
            scheme: scheme as u32,
            write_mask: u32::from(write_mask),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.fwd_f32)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_buffer(2, clip_mask)?;
        enc.set_bytes(3, &params)?;
        // 8 warps / simdgroups (256 threads) per CTA, 1 warp per group: full occupancy, zero smem.
        enc.dispatch_threadgroups((num_groups.div_ceil(8), 1, 1), (256, 1, 1))
    }

    /// Encodes BF16 group-wise STE QAT forward (`src_bf16 -> dst_bf16`, optional 1-bit packed
    /// `clip_mask_u32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid QAT spec or count overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn fake_quantize_group_ste_fwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        clip_mask: B::View<'_>,
        total_elems: usize,
        bits: u32,
        group_size: u32,
        scheme: QatScheme,
        write_mask: bool,
    ) -> Result<()> {
        let num_groups = validate_group_qat_spec(
            "fake_quantize_group_ste_fwd_bf16",
            total_elems,
            bits,
            group_size,
        )?;
        if num_groups == 0 {
            return Ok(());
        }
        validate_qat_views::<B>(
            "fake_quantize_group_ste_fwd_bf16",
            &src,
            "src",
            &dst,
            "dst",
            &clip_mask,
            total_elems,
            2,
            write_mask,
        )?;
        let num_groups_u32 = u32::try_from(num_groups).map_err(|_| BackendError::InvalidArgs {
            kernel: "fake_quantize_group_ste_fwd_bf16",
            reason: format!("num_groups={num_groups} exceeds u32::MAX"),
        })?;
        let use_subwarp_gs64 = self.is_cuda && group_size == 64;
        let params = GroupQatParams {
            num_groups: num_groups_u32,
            group_size,
            bits,
            scheme: scheme as u32,
            write_mask: u32::from(write_mask),
            _pad0: u32::from(use_subwarp_gs64),
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.fwd_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_buffer(2, clip_mask)?;
        enc.set_bytes(3, &params)?;
        let ctas = if use_subwarp_gs64 {
            num_groups.div_ceil(32)
        } else {
            num_groups.div_ceil(8)
        };
        enc.dispatch_threadgroups((ctas, 1, 1), (256, 1, 1))
    }

    /// Encodes FP32 STE backward (`grad_out -> grad_in`), optionally masking elements where the
    /// corresponding bit in `clip_mask` is `0`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on element count overflow.
    pub fn fake_quantize_ste_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        grad_out: B::View<'_>,
        clip_mask: B::View<'_>,
        grad_in: B::View<'_>,
        count: usize,
        apply_mask: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        validate_qat_views::<B>(
            "fake_quantize_ste_bwd_f32",
            &grad_out,
            "grad_out",
            &grad_in,
            "grad_in",
            &clip_mask,
            count,
            4,
            apply_mask,
        )?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "fake_quantize_ste_bwd_f32",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = QatSteBwdParams {
            count: count_u32,
            apply_mask: u32::from(apply_mask),
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.bwd_f32)?;
        enc.set_buffer(0, grad_out)?;
        enc.set_buffer(1, clip_mask)?;
        enc.set_buffer(2, grad_in)?;
        enc.set_bytes(3, &params)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Encodes BF16 STE backward (`grad_out_bf16 -> grad_in_bf16`), optionally masking out-of-range
    /// elements using `clip_mask`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on element count overflow.
    pub fn fake_quantize_ste_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        grad_out: B::View<'_>,
        clip_mask: B::View<'_>,
        grad_in: B::View<'_>,
        count: usize,
        apply_mask: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        validate_qat_views::<B>(
            "fake_quantize_ste_bwd_bf16",
            &grad_out,
            "grad_out",
            &grad_in,
            "grad_in",
            &clip_mask,
            count,
            2,
            apply_mask,
        )?;
        let count_u32 = u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
            kernel: "fake_quantize_ste_bwd_bf16",
            reason: format!("count={count} exceeds u32::MAX"),
        })?;
        let params = QatSteBwdParams {
            count: count_u32,
            apply_mask: u32::from(apply_mask),
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.bwd_bf16)?;
        enc.set_buffer(0, grad_out)?;
        enc.set_buffer(1, clip_mask)?;
        enc.set_buffer(2, grad_in)?;
        enc.set_bytes(3, &params)?;
        let work = if self.is_cuda {
            count.div_ceil(8)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }
}
