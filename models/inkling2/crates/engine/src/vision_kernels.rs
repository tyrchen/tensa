//! Typed GPU launchers for the 5 fused `model.visual.*` vision kernels in
//! `inkling2_ops.{metal,cu}` (`clade:PLAN-121` Phase 5).
//!
//! Together with `tensa-ops` [`tensa_ops::SharedVisionOps`], these kernels allow the entire
//! 23-layer ViT + 2×2 spatial merger + MLP projector to execute in a **single** GPU command batch
//! with zero mid-forward host round-trips.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result as CoreResult,
};

use crate::kernel_params::{
    InkElemParams, InkVisionAxialRopeParams, InkVisionMergeParams, InkVisionRowParams,
};

fn check_len<V: DeviceView>(
    kernel: &'static str,
    name: &'static str,
    view: &V,
    min_bytes: usize,
) -> CoreResult<()> {
    let actual = view.len_bytes();
    if actual < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min_bytes} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, elems: &[usize], elem_bytes: usize) -> CoreResult<usize> {
    let mut acc = elem_bytes;
    for &e in elems {
        acc = acc
            .checked_mul(e)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "vision buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

fn to_u32(kernel: &'static str, name: &'static str, v: usize) -> CoreResult<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("`{name}` ({v}) exceeds u32::MAX"),
    })
}

/// Pre-compiled model-private GPU kernels for the `Inkling-2-Mini` multimodal vision tower.
pub struct Inkling2VisionKernels<B: Backend> {
    assemble_embed_f32: B::Kernel,
    axial_rope_2d_f32: B::Kernel,
    layerscale_add_f32: B::Kernel,
    gelu_erf_f32: B::Kernel,
    merge_spatial_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for Inkling2VisionKernels<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Inkling2VisionKernels")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> Inkling2VisionKernels<B> {
    /// Looks up all 5 fused vision kernels from the compiled `inkling2` shader library.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel errors.
    pub fn from_library(lib: &B::Library) -> CoreResult<Self> {
        Ok(Self {
            assemble_embed_f32: lib.kernel("inkling2_vision_assemble_embed_f32")?,
            axial_rope_2d_f32: lib.kernel("inkling2_vision_axial_rope_2d_f32")?,
            layerscale_add_f32: lib.kernel("inkling2_vision_layerscale_add_f32")?,
            gelu_erf_f32: lib.kernel("inkling2_vision_gelu_erf_f32")?,
            merge_spatial_f32: lib.kernel("inkling2_vision_merge_spatial_f32")?,
        })
    }

    /// Assembles `[CLS + cls_pos, patch_proj + pos_interp]` into `out [seq_len, hidden_dim]`.
    pub fn assemble_embed_f32(
        &self,
        enc: &mut B::Batch,
        patch_proj: B::View<'_>,
        cls_and_pos: B::View<'_>,
        out: B::View<'_>,
        seq_len: usize,
        hidden_dim: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2VisionKernels::assemble_embed_f32";
        if seq_len < 2 || hidden_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid dims: seq_len={seq_len} (>=2), hidden_dim={hidden_dim}"),
            });
        }
        let n_patches = seq_len - 1;
        let total = seq_len
            .checked_mul(hidden_dim)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "seq_len * hidden_dim overflow".to_owned(),
            })?;
        check_len(
            K,
            "patch_proj",
            &patch_proj,
            checked_bytes(K, &[n_patches, hidden_dim], 4)?,
        )?;
        check_len(
            K,
            "cls_and_pos",
            &cls_and_pos,
            checked_bytes(K, &[seq_len, hidden_dim], 4)?,
        )?;
        check_len(K, "out", &out, checked_bytes(K, &[seq_len, hidden_dim], 4)?)?;
        let _ = to_u32(K, "total", total)?;
        let p = InkVisionRowParams {
            seq_len: to_u32(K, "seq_len", seq_len)?,
            hidden_dim: to_u32(K, "hidden_dim", hidden_dim)?,
            pad0: 0,
            pad1: 0,
        };
        enc.set_kernel(&self.assemble_embed_f32)?;
        enc.set_buffer(0, patch_proj)?;
        enc.set_buffer(1, cls_and_pos)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))
    }

    /// Applies in-place 2D axial vision RoPE (`cos_sin [seq_len, head_dim]`) to `x [seq_len,
    /// num_heads, head_dim]`.
    pub fn axial_rope_2d_f32(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        cos_sin: B::View<'_>,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2VisionKernels::axial_rope_2d_f32";
        if seq_len == 0 || num_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid axial rope dims: seq_len={seq_len}, heads={num_heads}, \
                     head_dim={head_dim}"
                ),
            });
        }
        let half_hd = head_dim / 2;
        let total_pairs = seq_len
            .checked_mul(num_heads)
            .and_then(|v| v.checked_mul(half_hd))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "axial rope pair count overflow".to_owned(),
            })?;
        check_len(
            K,
            "x",
            &x,
            checked_bytes(K, &[seq_len, num_heads, head_dim], 4)?,
        )?;
        check_len(
            K,
            "cos_sin",
            &cos_sin,
            checked_bytes(K, &[seq_len, head_dim], 4)?,
        )?;
        let _ = to_u32(K, "total_pairs", total_pairs)?;
        let p = InkVisionAxialRopeParams {
            seq_len: to_u32(K, "seq_len", seq_len)?,
            num_heads: to_u32(K, "num_heads", num_heads)?,
            head_dim: to_u32(K, "head_dim", head_dim)?,
            pad0: 0,
        };
        enc.set_kernel(&self.axial_rope_2d_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, cos_sin)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((total_pairs, 1, 1), (256.min(total_pairs), 1, 1))
    }

    /// Encodes in-place LayerScale residual `h[t, c] += delta[t, c] * gamma[c]`.
    pub fn layerscale_add_f32(
        &self,
        enc: &mut B::Batch,
        h: B::View<'_>,
        delta: B::View<'_>,
        gamma: B::View<'_>,
        seq_len: usize,
        hidden_dim: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2VisionKernels::layerscale_add_f32";
        if seq_len == 0 || hidden_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "seq_len and hidden_dim must be > 0".to_owned(),
            });
        }
        let total = seq_len
            .checked_mul(hidden_dim)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "layerscale element count overflow".to_owned(),
            })?;
        let mat_bytes = checked_bytes(K, &[seq_len, hidden_dim], 4)?;
        check_len(K, "h", &h, mat_bytes)?;
        check_len(K, "delta", &delta, mat_bytes)?;
        check_len(K, "gamma", &gamma, checked_bytes(K, &[hidden_dim], 4)?)?;
        let _ = to_u32(K, "total", total)?;
        let p = InkVisionRowParams {
            seq_len: to_u32(K, "seq_len", seq_len)?,
            hidden_dim: to_u32(K, "hidden_dim", hidden_dim)?,
            pad0: 0,
            pad1: 0,
        };
        enc.set_kernel(&self.layerscale_add_f32)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, delta)?;
        enc.set_buffer(2, gamma)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))
    }

    /// Encodes in-place exact (`erf`) GELU on `count` FP32 elements.
    pub fn gelu_erf_f32(&self, enc: &mut B::Batch, x: B::View<'_>, count: usize) -> CoreResult<()> {
        const K: &str = "Inkling2VisionKernels::gelu_erf_f32";
        if count == 0 {
            return Ok(());
        }
        check_len(K, "x", &x, checked_bytes(K, &[count], 4)?)?;
        let p = InkElemParams {
            count: to_u32(K, "count", count)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.gelu_erf_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_bytes(1, &p)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Drops `[CLS]` token and merges `merge_size x merge_size` spatial neighborhoods into
    /// `out [(grid_h / m) * (grid_w / m), m * m * hidden_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_spatial_f32(
        &self,
        enc: &mut B::Batch,
        h: B::View<'_>,
        out: B::View<'_>,
        grid_h: usize,
        grid_w: usize,
        merge_size: usize,
        hidden_dim: usize,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2VisionKernels::merge_spatial_f32";
        if grid_h == 0
            || grid_w == 0
            || merge_size == 0
            || hidden_dim == 0
            || !grid_h.is_multiple_of(merge_size)
            || !grid_w.is_multiple_of(merge_size)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid merge dims: grid={grid_h}x{grid_w}, merge={merge_size}, \
                     dv={hidden_dim}"
                ),
            });
        }
        let n_patches = grid_h
            .checked_mul(grid_w)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "grid_h * grid_w overflow".to_owned(),
            })?;
        let seq_len = n_patches
            .checked_add(1)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "seq_len overflow".to_owned(),
            })?;
        let total = n_patches
            .checked_mul(hidden_dim)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "merged element count overflow".to_owned(),
            })?;
        check_len(K, "h", &h, checked_bytes(K, &[seq_len, hidden_dim], 4)?)?;
        check_len(K, "out", &out, checked_bytes(K, &[total], 4)?)?;
        let _ = to_u32(K, "total", total)?;
        let p = InkVisionMergeParams {
            grid_h: to_u32(K, "grid_h", grid_h)?,
            grid_w: to_u32(K, "grid_w", grid_w)?,
            merge_size: to_u32(K, "merge_size", merge_size)?,
            hidden_dim: to_u32(K, "hidden_dim", hidden_dim)?,
        };
        enc.set_kernel(&self.merge_spatial_f32)?;
        enc.set_buffer(0, h)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))
    }
}
