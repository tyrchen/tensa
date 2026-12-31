//! Backend-generic RoPE Delta KV Reindex kernels (half-split and interleaved) over
//! [`tensa_core::Backend`] (`clade:RFC-175`, `clade:DES-598`).
//!
//! Enables bounded-memory infinite-horizon sliding-window and Anchor+Recent KV caches (e.g.,
//! LLaDA3.0-Live Talker Backbone, Temporal Codebook MTP, and StreamingLLM decoders) by shifting
//! cached KV rows and rotating K positions in FP32 by an integer position delta.
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Uniform parameters for `rope_shift_kv_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeShiftParams {
    /// Number of token rows to shift and rotate.
    pub count: u32,
    /// KV head count (`H_kv`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`D`, even).
    pub head_dim: u32,
    /// Source starting row index in `k_src` / `v_src`.
    pub src_start: u32,
    /// Destination starting row index in `k_dst` / `v_dst`.
    pub dst_start: u32,
    /// Integer position delta applied to K rotation (typically negative when compacting).
    pub delta_pos: i32,
    /// `0` for half-split RoPE, `1` for interleaved `(even, odd)` RoPE.
    pub interleaved: u32,
    /// RoPE base frequency (`1_000_000.0` for LLaDA3 Talker / MTP).
    pub rope_theta: f32,
}
const _: () = assert!(size_of::<RopeShiftParams>() == 32);

fn check_len(kernel: &'static str, name: &'static str, actual: usize, min: usize) -> Result<()> {
    if actual < min {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

/// Pre-compiled backend-generic RoPE Delta KV Reindex pipelines.
pub struct SharedRopeShiftOps<B: Backend> {
    shift_kv_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedRopeShiftOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedRopeShiftOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedRopeShiftOps<B> {
    /// Resolves RoPE shift kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            shift_kv_bf16: lib.kernel("rope_shift_kv_bf16")?,
        })
    }

    /// Rotates `count` cached K rows from `k_src[src_start..]` by `delta_pos` in FP32 and writes
    /// into `k_dst[dst_start..]`, copying matching V rows into `v_dst[dst_start..]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn shift_kv_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        k_dst: B::View<'_>,
        v_dst: B::View<'_>,
        count: usize,
        n_kv_heads: usize,
        head_dim: usize,
        src_start: usize,
        dst_start: usize,
        delta_pos: i32,
        interleaved: bool,
        rope_theta: f32,
    ) -> Result<()> {
        const K: &str = "SharedRopeShiftOps::shift_kv_bf16";
        if count == 0 || n_kv_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count, n_kv_heads must be non-zero and head_dim must be non-zero even"
                    .to_owned(),
            });
        }
        let src_end = src_start
            .checked_add(count)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "src_start + count overflow".to_owned(),
            })?;
        let dst_end = dst_start
            .checked_add(count)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "dst_start + count overflow".to_owned(),
            })?;
        let src_need = checked_bytes(K, &[src_end, n_kv_heads, head_dim], 2)?;
        let dst_need = checked_bytes(K, &[dst_end, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_src", k_src.len_bytes(), src_need)?;
        check_len(K, "v_src", v_src.len_bytes(), src_need)?;
        check_len(K, "k_dst", k_dst.len_bytes(), dst_need)?;
        check_len(K, "v_dst", v_dst.len_bytes(), dst_need)?;

        let p = RopeShiftParams {
            count: count as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            src_start: src_start as u32,
            dst_start: dst_start as u32,
            delta_pos,
            interleaved: u32::from(interleaved),
            rope_theta,
        };
        let pairs = n_kv_heads * (head_dim / 2);
        enc.set_kernel(&self.shift_kv_bf16)?;
        enc.set_buffer(0, k_src)?;
        enc.set_buffer(1, v_src)?;
        enc.set_buffer(2, k_dst)?;
        enc.set_buffer(3, v_dst)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((pairs.div_ceil(64), count, 1), (64, 1, 1))
    }
}
