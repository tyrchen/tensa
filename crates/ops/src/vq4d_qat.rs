//! GPU-first 4D Vector Quantization & Residual Vector Quantization (4D-VQ / 4D-RVQ) STE QAT
//! kernels across CPU, Apple Metal 2/3/4, and NVIDIA CUDA SM80+.
//!
//! Supports per-row (`group_size == 0`) and per-group (`group_size % 4 == 0`) absmax scaling,
//! 1-stage 4D-VQ (`k2 == 0`) and 2-stage residual 4D-RVQ (`k2 > 0`), optional pinned zero centroid
//! (`zero_centroid != 0`), shared-memory codebook caching with `float4` loads, and zero-atomic
//! deterministic codebook backward reductions.
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use crate::qat::SharedQatOps;

/// Maximum codebook entries per stage (`K1 <= 256`, `K2 <= 256`, `<= 4 KiB` per codebook in
/// shared/threadgroup memory).
pub const VQ4D_MAX_CODEBOOK_SIZE: usize = 256;

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal (`qat_ste.metal`), and CUDA
/// (`qat_ste.cu`) for [`SharedQatOps::vq4d_ste_fwd_f32`] and
/// [`SharedQatOps::vq4d_ste_bwd_codebook_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vq4dQatParams {
    /// Weight matrix row count.
    pub rows: u32,
    /// Weight matrix column count (must be a non-zero multiple of `4`).
    pub cols: u32,
    /// Absmax scaling group length (`0` = per-row, or a non-zero multiple of `4` dividing `cols`).
    pub group_size: u32,
    /// Stage-1 codebook size `K1` (`1..=256`).
    pub k1: u32,
    /// Stage-2 residual codebook size `K2` (`0..=256`; `0` disables the residual stage).
    pub k2: u32,
    /// Non-zero to pin centroid `0` to `(0, 0, 0, 0)` and zero its gradient `dc1[0]` (and
    /// `dc2[0]`).
    pub zero_centroid: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// Validates [`Vq4dQatParams`] and returns `(num_groups, n_vecs)`.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on invalid matrix shape, grouping, or codebook sizes.
pub fn validate_vq4d_qat_params(
    kernel: &'static str,
    params: Vq4dQatParams,
) -> Result<(usize, usize)> {
    let rows = params.rows as usize;
    let cols = params.cols as usize;
    let gs = params.group_size as usize;
    let k1 = params.k1 as usize;
    let k2 = params.k2 as usize;

    if k1 == 0 || k1 > VQ4D_MAX_CODEBOOK_SIZE {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("k1 ({k1}) must be in 1..={VQ4D_MAX_CODEBOOK_SIZE}"),
        });
    }
    if k2 > VQ4D_MAX_CODEBOOK_SIZE {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("k2 ({k2}) must be in 0..={VQ4D_MAX_CODEBOOK_SIZE}"),
        });
    }
    if rows == 0 {
        return Ok((0, 0));
    }
    if cols == 0 || !cols.is_multiple_of(4) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("cols ({cols}) must be a non-zero multiple of 4"),
        });
    }
    let eff_gs = if gs == 0 {
        cols
    } else {
        if !gs.is_multiple_of(4) || !cols.is_multiple_of(gs) {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "group_size ({gs}) must be 0 or a multiple of 4 dividing cols ({cols})"
                ),
            });
        }
        gs
    };
    let groups_per_row = cols / eff_gs;
    let num_groups = rows
        .checked_mul(groups_per_row)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "num_groups overflow".to_owned(),
        })?;
    let n_vecs = rows
        .checked_mul(cols / 4)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: "n_vecs overflow".to_owned(),
        })?;
    Ok((num_groups, n_vecs))
}

fn check_vq4d_bytes<B: Backend>(
    kernel: &'static str,
    name: &'static str,
    view: &B::View<'_>,
    elems: usize,
    elem_bytes: usize,
) -> Result<()> {
    let req = elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` byte length overflow"),
        })?;
    if view.len_bytes() < req {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "buffer `{name}` too small ({} < {req} bytes)",
                view.len_bytes()
            ),
        });
    }
    Ok(())
}

impl<B: Backend> SharedQatOps<B> {
    /// Encodes FP32 4D-VQ / 4D-RVQ STE QAT forward pass:
    /// - Computes per-row (`group_size == 0`) or per-group absmax scale `s = max(amax, 1e-7)`.
    /// - Finds nearest centroid `a1 = argmin_k ||w/s - c1[k]||^2` (and residual `a2` when `k2 >
    ///   0`).
    /// - Writes `w_q = s * (c1[a1] + c2[a2])`, `scales`, `idx1`, and (when `k2 > 0`) `idx2`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn vq4d_ste_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        w: B::View<'_>,
        c1: B::View<'_>,
        c2: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        idx1: B::View<'_>,
        idx2: B::View<'_>,
        params: Vq4dQatParams,
    ) -> Result<()> {
        const K: &str = "vq4d_ste_fwd_f32";
        let (num_groups, n_vecs) = validate_vq4d_qat_params(K, params)?;
        if num_groups == 0 {
            return Ok(());
        }
        let total = (params.rows as usize) * (params.cols as usize);
        let k1 = params.k1 as usize;
        let k2 = params.k2 as usize;

        check_vq4d_bytes::<B>(K, "w", &w, total, 4)?;
        check_vq4d_bytes::<B>(K, "c1", &c1, k1 * 4, 4)?;
        check_vq4d_bytes::<B>(K, "w_q", &w_q, total, 4)?;
        check_vq4d_bytes::<B>(K, "scales", &scales, num_groups, 4)?;
        check_vq4d_bytes::<B>(K, "idx1", &idx1, n_vecs, 4)?;
        if k2 > 0 {
            check_vq4d_bytes::<B>(K, "c2", &c2, k2 * 4, 4)?;
            check_vq4d_bytes::<B>(K, "idx2", &idx2, n_vecs, 4)?;
        }

        enc.set_kernel(&self.vq4d_fwd_f32)?;
        enc.set_buffer(0, w)?;
        enc.set_buffer(1, c1)?;
        enc.set_buffer(2, c2)?;
        enc.set_buffer(3, w_q)?;
        enc.set_buffer(4, scales)?;
        enc.set_buffer(5, idx1)?;
        enc.set_buffer(6, idx2)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((num_groups, 1, 1), (256, 1, 1))
    }

    /// Encodes deterministic zero-atomic FP32 codebook backward pass for 4D-VQ / 4D-RVQ:
    /// `dc1[k] = sum_{i: idx1[i] == k} scales[g(i)] * dy[i]` (and `dc2[j]` when `k2 > 0`),
    /// pinning `dc1[0] = 0` (and `dc2[0] = 0`) when `zero_centroid != 0`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn vq4d_ste_bwd_codebook_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        scales: B::View<'_>,
        idx1: B::View<'_>,
        idx2: B::View<'_>,
        dc1: B::View<'_>,
        dc2: B::View<'_>,
        params: Vq4dQatParams,
    ) -> Result<()> {
        const K: &str = "vq4d_ste_bwd_codebook_f32";
        let (num_groups, n_vecs) = validate_vq4d_qat_params(K, params)?;
        if num_groups == 0 {
            return Ok(());
        }
        let total = (params.rows as usize) * (params.cols as usize);
        let k1 = params.k1 as usize;
        let k2 = params.k2 as usize;

        check_vq4d_bytes::<B>(K, "dy", &dy, total, 4)?;
        check_vq4d_bytes::<B>(K, "scales", &scales, num_groups, 4)?;
        check_vq4d_bytes::<B>(K, "idx1", &idx1, n_vecs, 4)?;
        check_vq4d_bytes::<B>(K, "dc1", &dc1, k1 * 4, 4)?;
        if k2 > 0 {
            check_vq4d_bytes::<B>(K, "idx2", &idx2, n_vecs, 4)?;
            check_vq4d_bytes::<B>(K, "dc2", &dc2, k2 * 4, 4)?;
        }

        enc.set_kernel(&self.vq4d_bwd_cb_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, scales)?;
        enc.set_buffer(2, idx1)?;
        enc.set_buffer(3, idx2)?;
        enc.set_buffer(4, dc1)?;
        enc.set_buffer(5, dc2)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((k1 + k2, 1, 1), (256, 1, 1))
    }
}
