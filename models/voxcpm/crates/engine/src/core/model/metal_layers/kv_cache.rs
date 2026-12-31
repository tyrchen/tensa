use crate::{
    core::error::{Result, VoxCpmError},
    metal_runtime::{MetalBuffer, MetalContext},
};

/// Pre-allocated, growable per-layer KV cache stored in `[max_seq, H_kv, D]` BF16 layout.
#[derive(Debug)]
pub struct MetalLayerKvCache {
    pub(super) k_buf: MetalBuffer,
    pub(super) v_buf: MetalBuffer,
    kv_stride: usize,
    capacity: usize,
    pub(super) len: usize,
}

impl MetalLayerKvCache {
    fn new(ctx: &MetalContext, initial_cap: usize, kv_stride: usize) -> Result<Self> {
        let cap = initial_cap.max(64);
        let bytes = cap
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| VoxCpmError::Config("KV cache byte size overflow".into()))?;
        Ok(Self {
            k_buf: ctx.alloc_buffer(bytes)?,
            v_buf: ctx.alloc_buffer(bytes)?,
            kv_stride,
            capacity: cap,
            len: 0,
        })
    }

    /// Ensures the cache has room for at least `needed_len` tokens, growing geometrically if
    /// required (must be called outside an active GPU command buffer referencing old buffers).
    fn ensure_capacity(&mut self, ctx: &MetalContext, needed_len: usize) -> Result<()> {
        if needed_len <= self.capacity {
            return Ok(());
        }
        let mut new_cap = self.capacity;
        while new_cap < needed_len {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| VoxCpmError::InvalidInput("KV cache capacity overflow".into()))?;
        }
        let new_bytes = new_cap
            .checked_mul(self.kv_stride)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| VoxCpmError::InvalidInput("KV cache byte overflow".into()))?;
        let mut new_k = ctx.alloc_buffer(new_bytes)?;
        let mut new_v = ctx.alloc_buffer(new_bytes)?;
        let used_bytes = self.len * self.kv_stride * 2;
        if used_bytes > 0 {
            new_k.copy_from(0, &self.k_buf, 0, used_bytes)?;
            new_v.copy_from(0, &self.v_buf, 0, used_bytes)?;
        }
        self.k_buf = new_k;
        self.v_buf = new_v;
        self.capacity = new_cap;
        Ok(())
    }

    /// Current cached sequence length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Collection of per-layer pre-allocated KV caches for a [`super::MetalMiniCpmModel`].
#[derive(Debug)]
pub struct MetalModelKvCache {
    pub(super) layers: Vec<MetalLayerKvCache>,
    pub(super) pos_dev: MetalBuffer,
    pub(super) kv_len_dev: MetalBuffer,
    pub(super) devpos_ready: Option<(usize, usize)>,
}

impl MetalModelKvCache {
    /// Allocates pre-sized KV caches for `num_layers` layers.
    pub fn new(
        ctx: &MetalContext,
        num_layers: usize,
        initial_cap: usize,
        kv_stride: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(MetalLayerKvCache::new(ctx, initial_cap, kv_stride)?);
        }
        let pos_dev = ctx.alloc_buffer(4)?;
        let kv_len_dev = ctx.alloc_buffer(4)?;
        Ok(Self {
            layers,
            pos_dev,
            kv_len_dev,
            devpos_ready: None,
        })
    }

    /// Writes `(offset, offset + seq_len)` into device buffers before beginning a command batch so
    /// single-token decode kernels read positions from GPU memory with zero scalar param updates.
    pub fn prepare_devpos(&mut self, seq_len: usize) -> Result<()> {
        let off = self.offset();
        let next = off
            .checked_add(seq_len)
            .ok_or_else(|| VoxCpmError::InvalidInput("KV cache offset overflow".into()))?;
        self.pos_dev.write_slice(0, &[off as u32])?;
        self.kv_len_dev.write_slice(0, &[next as u32])?;
        self.devpos_ready = Some((off, seq_len));
        Ok(())
    }

    /// Current cached token offset.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.layers.first().map_or(0, MetalLayerKvCache::len)
    }

    /// Ensures every layer has room for `needed_len` tokens before encoding a new batch.
    pub fn ensure_capacity(&mut self, ctx: &MetalContext, needed_len: usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.ensure_capacity(ctx, needed_len)?;
        }
        Ok(())
    }

    /// Current allocated token capacity across layers.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.layers.first().map_or(0, |l| l.capacity)
    }

    /// Explicitly sets logical sequence lengths across all layers (keeping host metadata
    /// idempotent across CUDA Graph capture, replay, and fallback).
    pub fn set_len(&mut self, new_len: usize) {
        let changed = self.layers.first().is_some_and(|l| l.len != new_len);
        for layer in &mut self.layers {
            layer.len = new_len;
        }
        if changed {
            self.devpos_ready = None;
        }
    }

    /// Resets logical sequence lengths to 0 without deallocating GPU buffers.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.len = 0;
        }
        self.devpos_ready = None;
    }
}
