//! Prefix snapshot and restore (`snapshot`, `snapshot_d2d`, `restore`, `restore_d2d`) for
//! [`UnifiedKvCache<B>`], including isolated copies of companion quantized scale buffers.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::SharedInferOps;

use super::{KvCacheConfig, KvDType, UnifiedKvCache};
use crate::error::{ModelKitError, Result};

/// Immutable prefix snapshot of a [`UnifiedKvCache<B>`] stored in isolated device buffers.
pub struct KvCacheSnapshot<B: Backend> {
    pub(super) config: KvCacheConfig,
    pub(super) layer_dtypes: Vec<KvDType>,
    pub(super) k: Vec<B::Buffer>,
    pub(super) v: Vec<B::Buffer>,
    pub(super) k_scales: Vec<Option<B::Buffer>>,
    pub(super) v_scales: Vec<Option<B::Buffer>>,
    pub(super) layer_rows: Vec<usize>,
    pub(super) seq_len: usize,
    pub(super) tokens: Vec<u32>,
    pub(super) memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for KvCacheSnapshot<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvCacheSnapshot")
            .field("layers", &self.k.len())
            .field("dtype", &self.config.dtype)
            .field("seq_len", &self.seq_len)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> KvCacheSnapshot<B> {
    /// Logical sequence length captured in this snapshot.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Token IDs captured in this prefix snapshot.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Total device memory bytes occupied by snapshot buffers (including quantized scales).
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Configuration of the source cache.
    #[must_use]
    pub const fn config(&self) -> &KvCacheConfig {
        &self.config
    }
}

impl<B: Backend> UnifiedKvCache<B> {
    /// Captures an isolated prefix snapshot of all active KV rows (and companion quantized scale
    /// buffers when present) on any backend without mutating `self`.
    ///
    /// For zero-host-bounce single-batch GPU D2D snapshotting on Metal/CUDA with 16-bit KV caches,
    /// prefer [`Self::snapshot_d2d`].
    ///
    /// # Errors
    ///
    /// Propagates allocation or transfer errors.
    pub fn snapshot(&self, dev: &B) -> Result<KvCacheSnapshot<B>> {
        let num_layers = self.k.len();
        let mut k_bufs = Vec::with_capacity(num_layers);
        let mut v_bufs = Vec::with_capacity(num_layers);
        let mut k_scale_bufs = Vec::with_capacity(num_layers);
        let mut v_scale_bufs = Vec::with_capacity(num_layers);
        let mut layer_rows = Vec::with_capacity(num_layers);
        let mut memory_bytes = 0_usize;
        let mut staging: Vec<u8> = Vec::new();

        for l in 0..num_layers {
            let rows = self.effective_kv_len(l)?;
            let row_bytes = self.layer_row_bytes(l)?;
            let active_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                ModelKitError::InvalidInput("KV snapshot byte overflow".to_owned())
            })?;
            let alloc_bytes = active_bytes.max(64);
            let mut k_dst = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
            let mut v_dst = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
            if active_bytes > 0 {
                staging.resize(active_bytes, 0);
                dev.read_device_bytes_at(&self.k[l], 0, &mut staging)?;
                dev.write_device_bytes_at(&mut k_dst, 0, &staging)?;
                dev.read_device_bytes_at(&self.v[l], 0, &mut staging)?;
                dev.write_device_bytes_at(&mut v_dst, 0, &staging)?;
            }
            memory_bytes = memory_bytes
                .saturating_add(k_dst.len_bytes())
                .saturating_add(v_dst.len_bytes());
            k_bufs.push(k_dst);
            v_bufs.push(v_dst);

            if let (Some(ks_src), Some(vs_src)) =
                (self.k_scales[l].as_ref(), self.v_scales[l].as_ref())
            {
                let scale_row_bytes = self.layer_scale_row_bytes(l)?;
                let active_s_bytes = rows.checked_mul(scale_row_bytes).ok_or_else(|| {
                    ModelKitError::InvalidInput("KV scale snapshot byte overflow".to_owned())
                })?;
                let alloc_s_bytes = active_s_bytes.max(64);
                let mut ks_dst = dev.alloc_zeroed_buffer(alloc_s_bytes, Placement::Device)?;
                let mut vs_dst = dev.alloc_zeroed_buffer(alloc_s_bytes, Placement::Device)?;
                if active_s_bytes > 0 {
                    staging.resize(active_s_bytes, 0);
                    dev.read_device_bytes_at(ks_src, 0, &mut staging)?;
                    dev.write_device_bytes_at(&mut ks_dst, 0, &staging)?;
                    dev.read_device_bytes_at(vs_src, 0, &mut staging)?;
                    dev.write_device_bytes_at(&mut vs_dst, 0, &staging)?;
                }
                memory_bytes = memory_bytes
                    .saturating_add(ks_dst.len_bytes())
                    .saturating_add(vs_dst.len_bytes());
                k_scale_bufs.push(Some(ks_dst));
                v_scale_bufs.push(Some(vs_dst));
            } else {
                k_scale_bufs.push(None);
                v_scale_bufs.push(None);
            }
            layer_rows.push(rows);
        }

        Ok(KvCacheSnapshot {
            config: self.config.clone(),
            layer_dtypes: self.layer_dtypes.clone(),
            k: k_bufs,
            v: v_bufs,
            k_scales: k_scale_bufs,
            v_scales: v_scale_bufs,
            layer_rows,
            seq_len: self.seq_len,
            tokens: self.tokens.clone(),
            memory_bytes,
        })
    }

    /// Captures an isolated prefix snapshot in a single zero-host-bounce GPU D2D command batch
    /// using [`SharedInferOps::copy`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] if `dtype` does not match `ops.dtype()`, or
    /// propagates GPU allocation / dispatch errors.
    pub fn snapshot_d2d(&self, dev: &B, ops: &SharedInferOps<B>) -> Result<KvCacheSnapshot<B>> {
        self.verify_d2d_ops_dtype(ops)?;
        let num_layers = self.k.len();
        let row_bytes = self.config.row_bytes();
        let row_elems = self.config.row_elements();
        let mut k_bufs = Vec::with_capacity(num_layers);
        let mut v_bufs = Vec::with_capacity(num_layers);
        let mut layer_rows = Vec::with_capacity(num_layers);
        let mut memory_bytes = 0_usize;

        let mut batch = dev.begin_batch()?;
        for l in 0..num_layers {
            let rows = self.effective_kv_len(l)?;
            let active_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                ModelKitError::InvalidInput("KV snapshot byte overflow".to_owned())
            })?;
            let alloc_bytes = active_bytes.max(64);
            let k_dst = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
            let v_dst = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
            if rows > 0 {
                let count = u32::try_from(rows.checked_mul(row_elems).ok_or_else(|| {
                    ModelKitError::InvalidInput("KV snapshot element count overflow".to_owned())
                })?)
                .map_err(|_| {
                    ModelKitError::InvalidInput("KV snapshot element count exceeds u32".to_owned())
                })?;
                ops.copy(
                    &mut batch,
                    self.k[l].slice(0, active_bytes)?,
                    k_dst.slice(0, active_bytes)?,
                    count,
                )?;
                ops.copy(
                    &mut batch,
                    self.v[l].slice(0, active_bytes)?,
                    v_dst.slice(0, active_bytes)?,
                    count,
                )?;
            }
            memory_bytes = memory_bytes
                .saturating_add(k_dst.len_bytes())
                .saturating_add(v_dst.len_bytes());
            k_bufs.push(k_dst);
            v_bufs.push(v_dst);
            layer_rows.push(rows);
        }
        batch.commit_and_wait()?;

        Ok(KvCacheSnapshot {
            config: self.config.clone(),
            layer_dtypes: self.layer_dtypes.clone(),
            k: k_bufs,
            v: v_bufs,
            k_scales: (0..num_layers).map(|_| None).collect(),
            v_scales: (0..num_layers).map(|_| None).collect(),
            layer_rows,
            seq_len: self.seq_len,
            tokens: self.tokens.clone(),
            memory_bytes,
        })
    }

    /// Restores an immutable [`KvCacheSnapshot<B>`] into `self`, replacing all active KV rows,
    /// companion quantized scale buffers (when present), sequence length, tracked tokens, and
    /// [`tensa_ops::DevicePosTable<B>`] state with complete isolation.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::SnapshotMismatch`] if snapshot geometry is incompatible with
    /// `self`, or propagates backend transfer errors.
    pub fn restore(&mut self, dev: &B, snap: &KvCacheSnapshot<B>) -> Result<()> {
        self.validate_snapshot_compat(snap)?;
        let mut staging: Vec<u8> = Vec::new();
        for l in 0..snap.k.len() {
            let rows = snap.layer_rows[l];
            let row_bytes = self.layer_row_bytes(l)?;
            let active_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                ModelKitError::InvalidInput("KV restore byte overflow".to_owned())
            })?;
            if active_bytes > 0 {
                staging.resize(active_bytes, 0);
                dev.read_device_bytes_at(&snap.k[l], 0, &mut staging)?;
                dev.write_device_bytes_at(&mut self.k[l], 0, &staging)?;
                dev.read_device_bytes_at(&snap.v[l], 0, &mut staging)?;
                dev.write_device_bytes_at(&mut self.v[l], 0, &staging)?;
            }
            let scale_row_bytes = self.layer_scale_row_bytes(l)?;
            if let (Some(ks_src), Some(vs_src), Some(ks_dst), Some(vs_dst)) = (
                snap.k_scales[l].as_ref(),
                snap.v_scales[l].as_ref(),
                self.k_scales[l].as_mut(),
                self.v_scales[l].as_mut(),
            ) {
                let active_s_bytes = rows.checked_mul(scale_row_bytes).ok_or_else(|| {
                    ModelKitError::InvalidInput("KV scale restore byte overflow".to_owned())
                })?;
                if active_s_bytes > 0 {
                    staging.resize(active_s_bytes, 0);
                    dev.read_device_bytes_at(ks_src, 0, &mut staging)?;
                    dev.write_device_bytes_at(ks_dst, 0, &staging)?;
                    dev.read_device_bytes_at(vs_src, 0, &mut staging)?;
                    dev.write_device_bytes_at(vs_dst, 0, &staging)?;
                }
            }
        }
        self.finish_restore_metadata(dev, snap)
    }

    /// Restores an immutable [`KvCacheSnapshot<B>`] in a single zero-host-bounce GPU D2D batch
    /// using [`SharedInferOps::copy`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::SnapshotMismatch`] or [`ModelKitError::InvalidConfig`] on
    /// mismatch, or propagates GPU dispatch errors.
    pub fn restore_d2d(
        &mut self,
        dev: &B,
        ops: &SharedInferOps<B>,
        snap: &KvCacheSnapshot<B>,
    ) -> Result<()> {
        self.verify_d2d_ops_dtype(ops)?;
        self.validate_snapshot_compat(snap)?;
        let row_bytes = self.config.row_bytes();
        let row_elems = self.config.row_elements();

        let mut batch = dev.begin_batch()?;
        for l in 0..snap.k.len() {
            let rows = snap.layer_rows[l];
            if rows > 0 {
                let active_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
                    ModelKitError::InvalidInput("KV restore byte overflow".to_owned())
                })?;
                let count = u32::try_from(rows.checked_mul(row_elems).ok_or_else(|| {
                    ModelKitError::InvalidInput("KV restore element count overflow".to_owned())
                })?)
                .map_err(|_| {
                    ModelKitError::InvalidInput("KV restore element count exceeds u32".to_owned())
                })?;
                ops.copy(
                    &mut batch,
                    snap.k[l].slice(0, active_bytes)?,
                    self.k[l].slice(0, active_bytes)?,
                    count,
                )?;
                ops.copy(
                    &mut batch,
                    snap.v[l].slice(0, active_bytes)?,
                    self.v[l].slice(0, active_bytes)?,
                    count,
                )?;
            }
        }
        batch.commit_and_wait()?;
        self.finish_restore_metadata(dev, snap)
    }

    fn verify_d2d_ops_dtype(&self, ops: &SharedInferOps<B>) -> Result<()> {
        if self.has_quantized_layers() || self.layer_dtypes.iter().any(|&d| d != self.config.dtype)
        {
            return Err(ModelKitError::InvalidConfig(
                "snapshot_d2d/restore_d2d require uniform 16-bit (Bf16/F16) KV storage".to_owned(),
            ));
        }
        let Some(act) = self.config.dtype.as_activation_dtype() else {
            return Err(ModelKitError::InvalidConfig(
                "snapshot_d2d/restore_d2d require 16-bit (Bf16/F16) KV storage".to_owned(),
            ));
        };
        if act != ops.dtype() {
            return Err(ModelKitError::InvalidConfig(format!(
                "KV cache dtype {:?} does not match SharedInferOps dtype {:?}",
                self.config.dtype,
                ops.dtype()
            )));
        }
        Ok(())
    }

    fn validate_snapshot_compat(&self, snap: &KvCacheSnapshot<B>) -> Result<()> {
        if snap.config.layer_layouts != self.config.layer_layouts
            || snap.config.num_kv_heads != self.config.num_kv_heads
            || snap.config.head_dim != self.config.head_dim
            || snap.layer_dtypes != self.layer_dtypes
        {
            return Err(ModelKitError::SnapshotMismatch(
                "snapshot geometry (layer_layouts/num_kv_heads/head_dim/layer_dtypes) does not \
                 match target UnifiedKvCache"
                    .to_owned(),
            ));
        }
        if snap.seq_len > self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: snap.seq_len,
                capacity: self.config.max_seq_len,
            });
        }
        for (l, &rows) in snap.layer_rows.iter().enumerate() {
            if rows > self.layer_capacities[l] {
                return Err(ModelKitError::SnapshotMismatch(format!(
                    "snapshot layer {l} rows ({rows}) exceed target capacity ({})",
                    self.layer_capacities[l]
                )));
            }
        }
        Ok(())
    }

    fn finish_restore_metadata(&mut self, dev: &B, snap: &KvCacheSnapshot<B>) -> Result<()> {
        self.seq_len = snap.seq_len;
        self.tokens.clear();
        self.tokens.extend_from_slice(&snap.tokens);
        self.bump_revision();
        let pos_u32 = u32::try_from(snap.seq_len.saturating_sub(1)).unwrap_or(0);
        let len_u32 = u32::try_from(snap.seq_len).map_err(|_| {
            ModelKitError::InvalidInput(format!("snapshot seq_len {} exceeds u32", snap.seq_len))
        })?;
        self.pos_table.set_solo_pos_and_len(dev, pos_u32, len_u32)?;
        Ok(())
    }
}
