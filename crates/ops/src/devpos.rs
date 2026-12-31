//! Graph-invariant device-resident `(start_pos, kv_len)` tables for zero-node-update CUDA Graph
//! and Metal autoregressive decoding (`clade:DES-479`).
//!
//! Storing per-step sequence positions and KV lengths in fixed-address device buffers lets
//! `B == 1` and batched (`1 <= B <= max_batch`) decode graphs replay across arbitrary sequence
//! lengths without per-step `cuGraphExecKernelNodeSetParams` updates.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceBuffer, Placement, Result};

/// Fixed-address device buffer pair holding `[u32; max_batch]` sequence write positions and
/// post-append KV lengths for zero-update autoregressive decode graphs.
pub struct DevicePosTable<B: Backend> {
    start_pos: B::Buffer,
    kv_lens: B::Buffer,
    max_batch: usize,
}

impl<B: Backend> fmt::Debug for DevicePosTable<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DevicePosTable")
            .field("max_batch", &self.max_batch)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DevicePosTable<B> {
    /// Allocates a zero-initialized device position table supporting up to `max_batch` concurrent
    /// decode slots (`max_batch >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `max_batch == 0`, or propagates GPU allocation
    /// errors.
    pub fn new(dev: &B, max_batch: usize) -> Result<Self> {
        if max_batch == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "DevicePosTable::new",
                reason: "max_batch must be >= 1".to_owned(),
            });
        }
        let bytes = max_batch.saturating_mul(4).max(64);
        let start_pos = dev.alloc_zeroed_buffer(bytes, Placement::Host)?;
        let kv_lens = dev.alloc_zeroed_buffer(bytes, Placement::Host)?;
        Ok(Self {
            start_pos,
            kv_lens,
            max_batch,
        })
    }

    /// Maximum batch slots supported by this table.
    #[must_use]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Updates slot 0 for a single-token decode step at `pos` (`start_pos[0] = pos`,
    /// `kv_lens[0] = pos + 1`).
    ///
    /// # Errors
    ///
    /// Propagates host-to-device upload errors.
    pub fn set_solo_decode(&mut self, dev: &B, pos: u32) -> Result<()> {
        self.set_solo_pos_and_len(dev, pos, pos.saturating_add(1))
    }

    /// Updates slot 0 with explicit `(pos, kv_len)` scalars.
    ///
    /// # Errors
    ///
    /// Propagates host-to-device upload errors.
    pub fn set_solo_pos_and_len(&mut self, dev: &B, pos: u32, kv_len: u32) -> Result<()> {
        dev.write_device_slice(&mut self.start_pos, &[pos])?;
        dev.write_device_slice(&mut self.kv_lens, &[kv_len])?;
        Ok(())
    }

    /// Updates slots `0..start_positions.len()` for a batched decode step.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if slice lengths mismatch or exceed `max_batch`, or
    /// propagates host-to-device upload errors.
    pub fn set_batch(&mut self, dev: &B, start_positions: &[u32], kv_lens: &[u32]) -> Result<()> {
        if start_positions.len() != kv_lens.len() || start_positions.len() > self.max_batch {
            return Err(BackendError::InvalidArgs {
                kernel: "DevicePosTable::set_batch",
                reason: format!(
                    "batch length mismatch: start_positions={} kv_lens={} max_batch={}",
                    start_positions.len(),
                    kv_lens.len(),
                    self.max_batch
                ),
            });
        }
        if start_positions.is_empty() {
            return Ok(());
        }
        dev.write_device_slice(&mut self.start_pos, start_positions)?;
        dev.write_device_slice(&mut self.kv_lens, kv_lens)?;
        Ok(())
    }

    /// View covering `count` `u32` entries of `start_pos` (`count * 4` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `count > max_batch`.
    pub fn pos_view(&self, count: usize) -> Result<B::View<'_>> {
        self.start_pos.slice(0, count.saturating_mul(4))
    }

    /// View covering `count` `u32` entries of `kv_lens` (`count * 4` bytes).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `count > max_batch`.
    pub fn kv_len_view(&self, count: usize) -> Result<B::View<'_>> {
        self.kv_lens.slice(0, count.saturating_mul(4))
    }

    /// Total GPU memory bytes occupied by both buffers.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.start_pos.len_bytes() + self.kv_lens.len_bytes()
    }
}
