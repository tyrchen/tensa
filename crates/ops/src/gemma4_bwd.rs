//! Gemma 4 Training Forward & Backward Operators (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.1).
//!
//! Provides backend-generic CUDA/Metal/CPU kernels for:
//! - Proportional Partial RoPE forward & backward (supporting `head_dim <= 512`)
//! - 2D Axial RoPE forward & backward for Gemma 4 VisionTower
//! - Clamped activation forward & backward for VisionTower Clipped Linear layers
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

fn check_bytes(
    kernel: &'static str,
    name: &'static str,
    actual: usize,
    elems: usize,
    elem_bytes: usize,
) -> Result<()> {
    let req = elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` byte size overflow"),
        })?;
    if actual < req {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < {req} bytes"),
        });
    }
    Ok(())
}

/// Maximum `head_dim` supported by Gemma 4 Partial RoPE kernels.
pub const GEMMA4_MAX_HEAD_DIM: usize = 512;

/// `#[repr(C)]` parameters for `gemma4_partial_rope_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartialRopeParams {
    /// Batch size `B`.
    pub num_seqs: u32,
    /// Number of attention heads `H`.
    pub num_heads: u32,
    /// Sequence length `S`.
    pub seq_len: u32,
    /// Per-head dimension `D` (even, `<= 512`).
    pub head_dim: u32,
    /// Rotated leading channel width (even, `<= head_dim`).
    pub rotary_dim: u32,
    /// Starting position offset.
    pub pos_offset: u32,
    /// RoPE base frequency (`10_000.0` sliding, `1_000_000.0` full).
    pub rope_theta: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for `gemma4_axial_rope_2d_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxialRope2dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Number of attention heads `H`.
    pub num_heads: u32,
    /// Number of vision patches `N`.
    pub num_patches: u32,
    /// Per-head dimension `D` (multiple of 4).
    pub head_dim: u32,
    /// RoPE base frequency (`100.0` for Gemma 4 VisionTower).
    pub rope_theta: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for `gemma4_clamp_act_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClampActParams {
    /// Element count.
    pub count: u32,
    /// Lower clamp bound.
    pub min_val: f32,
    /// Upper clamp bound.
    pub max_val: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// Pre-compiled Gemma 4 training forward & backward pipelines bound to a [`Backend`].
pub struct SharedGemma4BwdOps<B: Backend> {
    is_cuda: bool,
    partial_rope_fwd: B::Kernel,
    partial_rope_bwd: B::Kernel,
    axial_rope_2d_fwd: B::Kernel,
    axial_rope_2d_bwd: B::Kernel,
    clamp_act_fwd: B::Kernel,
    clamp_act_bwd: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedGemma4BwdOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedGemma4BwdOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedGemma4BwdOps<B> {
    /// Looks up Gemma 4 training kernels from `library`.
    ///
    /// # Errors
    /// Propagates missing kernel errors.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Looks up Gemma 4 training kernels with backend-specific CTA geometry (`is_cuda`).
    ///
    /// # Errors
    /// Propagates missing kernel errors.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            partial_rope_fwd: library.kernel("gemma4_partial_rope_fwd_f32")?,
            partial_rope_bwd: library.kernel("gemma4_partial_rope_bwd_f32")?,
            axial_rope_2d_fwd: library.kernel("gemma4_axial_rope_2d_fwd_f32")?,
            axial_rope_2d_bwd: library.kernel("gemma4_axial_rope_2d_bwd_f32")?,
            clamp_act_fwd: library.kernel("gemma4_clamp_act_fwd_f32")?,
            clamp_act_bwd: library.kernel("gemma4_clamp_act_bwd_f32")?,
        })
    }

    fn validate_partial_rope(p: &PartialRopeParams) -> Result<()> {
        if p.head_dim == 0
            || (p.head_dim as usize) > GEMMA4_MAX_HEAD_DIM
            || !p.head_dim.is_multiple_of(2)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "gemma4_partial_rope",
                reason: format!(
                    "head_dim={} must be even and in 2..={GEMMA4_MAX_HEAD_DIM}",
                    p.head_dim
                ),
            });
        }
        if p.rotary_dim > p.head_dim || !p.rotary_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "gemma4_partial_rope",
                reason: format!(
                    "rotary_dim={} must be even and <= head_dim={}",
                    p.rotary_dim, p.head_dim
                ),
            });
        }
        Ok(())
    }

    /// Encodes Gemma 4 partial RoPE forward on `[B, H, S, D]`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    pub fn partial_rope_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        p: PartialRopeParams,
    ) -> Result<()> {
        Self::validate_partial_rope(&p)?;
        let elems = (p.num_seqs as usize)
            .checked_mul(p.num_heads as usize)
            .and_then(|v| v.checked_mul(p.seq_len as usize))
            .and_then(|v| v.checked_mul(p.head_dim as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "gemma4_partial_rope_fwd",
                reason: "element count overflow".to_owned(),
            })?;
        check_bytes("gemma4_partial_rope_fwd", "x", x.len_bytes(), elems, 4)?;
        check_bytes("gemma4_partial_rope_fwd", "y", y.len_bytes(), elems, 4)?;
        let pairs = elems / 2;
        if pairs == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.partial_rope_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((pairs, 1, 1), (pairs.min(256), 1, 1))
    }

    /// Encodes Gemma 4 partial RoPE backward on `[B, H, S, D]`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    pub fn partial_rope_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        p: PartialRopeParams,
    ) -> Result<()> {
        Self::validate_partial_rope(&p)?;
        let elems = (p.num_seqs as usize)
            .checked_mul(p.num_heads as usize)
            .and_then(|v| v.checked_mul(p.seq_len as usize))
            .and_then(|v| v.checked_mul(p.head_dim as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "gemma4_partial_rope_bwd",
                reason: "element count overflow".to_owned(),
            })?;
        check_bytes("gemma4_partial_rope_bwd", "dy", dy.len_bytes(), elems, 4)?;
        check_bytes("gemma4_partial_rope_bwd", "dx", dx.len_bytes(), elems, 4)?;
        let pairs = elems / 2;
        if pairs == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.partial_rope_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((pairs, 1, 1), (pairs.min(256), 1, 1))
    }

    fn validate_axial(p: &AxialRope2dParams) -> Result<()> {
        if p.head_dim == 0 || !p.head_dim.is_multiple_of(4) {
            return Err(BackendError::InvalidArgs {
                kernel: "gemma4_axial_rope_2d",
                reason: format!("head_dim={} must be a non-zero multiple of 4", p.head_dim),
            });
        }
        Ok(())
    }

    /// Encodes Gemma 4 VisionTower 2D Axial RoPE forward on `[B, H, N, D]`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    pub fn axial_rope_2d_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        pos_x: B::View<'_>,
        pos_y: B::View<'_>,
        y: B::View<'_>,
        p: AxialRope2dParams,
    ) -> Result<()> {
        Self::validate_axial(&p)?;
        let elems = (p.batch as usize)
            .checked_mul(p.num_heads as usize)
            .and_then(|v| v.checked_mul(p.num_patches as usize))
            .and_then(|v| v.checked_mul(p.head_dim as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "gemma4_axial_rope_2d_fwd",
                reason: "element count overflow".to_owned(),
            })?;
        check_bytes("gemma4_axial_rope_2d_fwd", "x", x.len_bytes(), elems, 4)?;
        check_bytes(
            "gemma4_axial_rope_2d_fwd",
            "pos_x",
            pos_x.len_bytes(),
            p.num_patches as usize,
            4,
        )?;
        check_bytes(
            "gemma4_axial_rope_2d_fwd",
            "pos_y",
            pos_y.len_bytes(),
            p.num_patches as usize,
            4,
        )?;
        check_bytes("gemma4_axial_rope_2d_fwd", "y", y.len_bytes(), elems, 4)?;
        let pairs = elems / 2;
        if pairs == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.axial_rope_2d_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, pos_x)?;
        enc.set_buffer(2, pos_y)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threads((pairs, 1, 1), (pairs.min(256), 1, 1))
    }

    /// Encodes Gemma 4 VisionTower 2D Axial RoPE backward on `[B, H, N, D]`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    pub fn axial_rope_2d_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        pos_x: B::View<'_>,
        pos_y: B::View<'_>,
        dx: B::View<'_>,
        p: AxialRope2dParams,
    ) -> Result<()> {
        Self::validate_axial(&p)?;
        let elems = (p.batch as usize)
            .checked_mul(p.num_heads as usize)
            .and_then(|v| v.checked_mul(p.num_patches as usize))
            .and_then(|v| v.checked_mul(p.head_dim as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "gemma4_axial_rope_2d_bwd",
                reason: "element count overflow".to_owned(),
            })?;
        check_bytes("gemma4_axial_rope_2d_bwd", "dy", dy.len_bytes(), elems, 4)?;
        check_bytes(
            "gemma4_axial_rope_2d_bwd",
            "pos_x",
            pos_x.len_bytes(),
            p.num_patches as usize,
            4,
        )?;
        check_bytes(
            "gemma4_axial_rope_2d_bwd",
            "pos_y",
            pos_y.len_bytes(),
            p.num_patches as usize,
            4,
        )?;
        check_bytes("gemma4_axial_rope_2d_bwd", "dx", dx.len_bytes(), elems, 4)?;
        let pairs = elems / 2;
        if pairs == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.axial_rope_2d_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, pos_x)?;
        enc.set_buffer(2, pos_y)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threads((pairs, 1, 1), (pairs.min(256), 1, 1))
    }

    fn validate_clamp(p: &ClampActParams) -> Result<()> {
        if !p.min_val.is_finite() || !p.max_val.is_finite() || p.min_val > p.max_val {
            return Err(BackendError::InvalidArgs {
                kernel: "gemma4_clamp_act",
                reason: format!(
                    "invalid clamp bounds [{}, {}] (must be finite and min <= max)",
                    p.min_val, p.max_val
                ),
            });
        }
        Ok(())
    }

    /// Encodes Clipped Linear clamp forward `y = clamp(x, min_val, max_val)`.
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn clamp_act_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        p: ClampActParams,
    ) -> Result<()> {
        Self::validate_clamp(&p)?;
        let n = p.count as usize;
        check_bytes("gemma4_clamp_act_fwd", "x", x.len_bytes(), n, 4)?;
        check_bytes("gemma4_clamp_act_fwd", "y", y.len_bytes(), n, 4)?;
        if n == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.clamp_act_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &p)?;
        let work = if self.is_cuda { n.div_ceil(4) } else { n };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Encodes Clipped Linear clamp backward.
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn clamp_act_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        p: ClampActParams,
    ) -> Result<()> {
        Self::validate_clamp(&p)?;
        let n = p.count as usize;
        check_bytes("gemma4_clamp_act_bwd", "x", x.len_bytes(), n, 4)?;
        check_bytes("gemma4_clamp_act_bwd", "dy", dy.len_bytes(), n, 4)?;
        check_bytes("gemma4_clamp_act_bwd", "dx", dx.len_bytes(), n, 4)?;
        if n == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.clamp_act_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &p)?;
        let work = if self.is_cuda { n.div_ceil(4) } else { n };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }
}
