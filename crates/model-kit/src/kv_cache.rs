//! Unified backend-generic KV cache (`UnifiedKvCache<B>`) supporting hybrid `Full` and
//! `SlidingWindow` layer layouts, fixed-address [`tensa_ops::DevicePosTable`] integration, $O(1)$
//! speculative rollback via `truncate`, and GPU D2D `snapshot`/`restore` for prefix caching.
#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{ActivationDType, DevicePosTable, SharedInferOps};

use crate::error::{ModelKitError, Result};

/// Attention cache retention layout for a single transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvLayerLayout {
    /// Full causal attention retaining all `0..max_seq_len` positions.
    Full,
    /// Sliding-window ring buffer retaining only the most recent `window_size` positions.
    SlidingWindow {
        /// Number of ring slots retained (`>= 1`).
        window_size: usize,
    },
}

/// Element storage precision for KV cache tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum KvDType {
    /// Brain floating-point 16 (2 bytes/element).
    #[default]
    Bf16,
    /// IEEE-754 binary16 (2 bytes/element).
    F16,
    /// Single-precision float32 (4 bytes/element).
    F32,
}

impl KvDType {
    /// Element size in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Matching `tensa-ops` [`ActivationDType`] when using 16-bit KV storage (`Bf16`/`F16`).
    #[must_use]
    pub const fn as_activation_dtype(self) -> Option<ActivationDType> {
        match self {
            Self::Bf16 => Some(ActivationDType::Bf16),
            Self::F16 => Some(ActivationDType::F16),
            Self::F32 => None,
        }
    }
}

/// Structural configuration for [`UnifiedKvCache<B>`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheConfig {
    /// Per-layer layout (`Full` or `SlidingWindow { window_size }`).
    pub layer_layouts: Vec<KvLayerLayout>,
    /// Number of key/value attention heads per layer.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Maximum logical sequence length supported by this cache.
    pub max_seq_len: usize,
    /// Maximum concurrent batch slots in the integrated [`DevicePosTable`].
    pub max_batch: usize,
    /// Element dtype for stored K/V tensors.
    pub dtype: KvDType,
}

impl KvCacheConfig {
    /// Builds a homogeneous full-attention KV cache config across `num_layers`.
    #[must_use]
    pub fn uniform_full(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            layer_layouts: vec![KvLayerLayout::Full; num_layers],
            num_kv_heads,
            head_dim,
            max_seq_len,
            max_batch: 1,
            dtype: KvDType::Bf16,
        }
    }

    /// Builds a homogeneous sliding-window KV cache config across `num_layers`.
    #[must_use]
    pub fn uniform_sliding(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        window_size: usize,
    ) -> Self {
        Self {
            layer_layouts: vec![KvLayerLayout::SlidingWindow { window_size }; num_layers],
            num_kv_heads,
            head_dim,
            max_seq_len,
            max_batch: 1,
            dtype: KvDType::Bf16,
        }
    }

    /// Number of transformer layers in this cache.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layer_layouts.len()
    }

    /// Elements per token row (`num_kv_heads * head_dim`).
    #[must_use]
    pub const fn row_elements(&self) -> usize {
        self.num_kv_heads.saturating_mul(self.head_dim)
    }

    /// Byte stride per token row (`num_kv_heads * head_dim * dtype.byte_size()`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_elements().saturating_mul(self.dtype.byte_size())
    }

    /// Validates all configuration bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on zero dimensions or overflow.
    pub fn validate(&self) -> Result<()> {
        if self.layer_layouts.is_empty() {
            return Err(ModelKitError::InvalidConfig(
                "layer_layouts must not be empty".to_owned(),
            ));
        }
        if self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err(ModelKitError::InvalidConfig(format!(
                "num_kv_heads ({}) and head_dim ({}) must be > 0",
                self.num_kv_heads, self.head_dim
            )));
        }
        if self.max_seq_len == 0 {
            return Err(ModelKitError::InvalidConfig(
                "max_seq_len must be > 0".to_owned(),
            ));
        }
        if self.max_batch == 0 {
            return Err(ModelKitError::InvalidConfig(
                "max_batch must be >= 1".to_owned(),
            ));
        }
        for (idx, layout) in self.layer_layouts.iter().enumerate() {
            if let KvLayerLayout::SlidingWindow { window_size } = layout
                && *window_size == 0
            {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {idx} sliding window_size must be > 0"
                )));
            }
        }
        let row_bytes = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .and_then(|n| n.checked_mul(self.dtype.byte_size()))
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("KV cache row byte size overflow".to_owned())
            })?;
        let _ = row_bytes.checked_mul(self.max_seq_len).ok_or_else(|| {
            ModelKitError::InvalidConfig("KV cache total size overflow".to_owned())
        })?;
        Ok(())
    }

    fn layer_rows_capacity(&self, layer: usize) -> Result<usize> {
        let layout = self.layer_layouts.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.layer_layouts.len()
            ))
        })?;
        Ok(match *layout {
            KvLayerLayout::Full => self.max_seq_len,
            KvLayerLayout::SlidingWindow { window_size } => window_size.min(self.max_seq_len),
        })
    }
}

/// Immutable prefix snapshot of a [`UnifiedKvCache<B>`] stored in isolated device buffers.
pub struct KvCacheSnapshot<B: Backend> {
    config: KvCacheConfig,
    k: Vec<B::Buffer>,
    v: Vec<B::Buffer>,
    layer_rows: Vec<usize>,
    seq_len: usize,
    tokens: Vec<u32>,
    memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for KvCacheSnapshot<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvCacheSnapshot")
            .field("layers", &self.k.len())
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

    /// Total device memory bytes occupied by snapshot buffers.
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

/// Unified backend-generic KV cache supporting hybrid `Full` and `SlidingWindow` layers,
/// fixed-address [`DevicePosTable<B>`] for zero-update CUDA Graph decode steps, $O(1)$ speculative
/// rollback via [`Self::truncate`], and isolated prefix caching via `snapshot`/`restore`.
pub struct UnifiedKvCache<B: Backend> {
    config: KvCacheConfig,
    k: Vec<B::Buffer>,
    v: Vec<B::Buffer>,
    layer_capacities: Vec<usize>,
    pos_table: DevicePosTable<B>,
    seq_len: usize,
    tokens: Vec<u32>,
    memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for UnifiedKvCache<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnifiedKvCache")
            .field("layers", &self.k.len())
            .field("seq_len", &self.seq_len)
            .field("max_seq_len", &self.config.max_seq_len)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> UnifiedKvCache<B> {
    /// Allocates a zero-initialized [`UnifiedKvCache<B>`] and its integrated [`DevicePosTable<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid geometry or [`ModelKitError::Backend`]
    /// on allocation failure.
    pub fn new(dev: &B, config: KvCacheConfig) -> Result<Self> {
        config.validate()?;
        let num_layers = config.num_layers();
        let row_bytes = config.row_bytes();
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        let mut layer_capacities = Vec::with_capacity(num_layers);
        let mut memory_bytes = 0_usize;

        for l in 0..num_layers {
            let cap = config.layer_rows_capacity(l)?;
            let bytes = cap
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelKitError::InvalidConfig("KV buffer size overflow".to_owned()))?
                .max(64);
            let kb = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
            let vb = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
            memory_bytes = memory_bytes
                .saturating_add(kb.len_bytes())
                .saturating_add(vb.len_bytes());
            k.push(kb);
            v.push(vb);
            layer_capacities.push(cap);
        }

        let pos_table = DevicePosTable::new(dev, config.max_batch)?;
        memory_bytes = memory_bytes.saturating_add(pos_table.memory_bytes());

        Ok(Self {
            config,
            k,
            v,
            layer_capacities,
            pos_table,
            seq_len: 0,
            tokens: Vec::new(),
            memory_bytes,
        })
    }

    /// Cache structural configuration.
    #[must_use]
    pub const fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    /// Number of transformer layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.k.len()
    }

    /// Current logical sequence length committed in the cache.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum logical sequence length supported.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.config.max_seq_len
    }

    /// Committed token history tracked alongside KV rows.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Total device memory bytes allocated for K/V tensors and position table.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Physical row capacity allocated for `layer` (`max_seq_len` for `Full`,
    /// `window_size.min(max_seq_len)` for `SlidingWindow`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_capacity(&self, layer: usize) -> Result<usize> {
        self.layer_capacities.get(layer).copied().ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.k.len()
            ))
        })
    }

    /// Active KV rows visible to attention at `layer` (`seq_len` for `Full`,
    /// `seq_len.min(window_size)` for `SlidingWindow`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn effective_kv_len(&self, layer: usize) -> Result<usize> {
        let cap = self.layer_capacity(layer)?;
        Ok(self.seq_len.min(cap))
    }

    /// Maps a `logical_pos` into its physical ring slot inside `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds, or
    /// [`ModelKitError::CacheCapacityExceeded`] if `logical_pos >= max_seq_len`.
    pub fn slot_for_pos(&self, layer: usize, logical_pos: usize) -> Result<usize> {
        if logical_pos >= self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: logical_pos.saturating_add(1),
                capacity: self.config.max_seq_len,
            });
        }
        let layout = self.config.layer_layouts.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.k.len()
            ))
        })?;
        Ok(match *layout {
            KvLayerLayout::Full => logical_pos,
            KvLayerLayout::SlidingWindow { window_size } => {
                logical_pos % window_size.min(self.config.max_seq_len)
            }
        })
    }

    /// Borrows the key device buffer for `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_k(&self, layer: usize) -> Result<&B::Buffer> {
        self.k.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.k.len()
            ))
        })
    }

    /// Borrows the value device buffer for `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_v(&self, layer: usize) -> Result<&B::Buffer> {
        self.v.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.v.len()
            ))
        })
    }

    /// Mutably borrows the key device buffer for `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_k_mut(&mut self, layer: usize) -> Result<&mut B::Buffer> {
        let len = self.k.len();
        self.k.get_mut(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("layer index {layer} out of bounds (layers={len})"))
        })
    }

    /// Mutably borrows the value device buffer for `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_v_mut(&mut self, layer: usize) -> Result<&mut B::Buffer> {
        let len = self.v.len();
        self.v.get_mut(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("layer index {layer} out of bounds (layers={len})"))
        })
    }

    /// Borrows the fixed-address [`DevicePosTable<B>`] for graph-invariant decode kernels.
    #[must_use]
    pub const fn pos_table(&self) -> &DevicePosTable<B> {
        &self.pos_table
    }

    /// Mutably borrows the fixed-address [`DevicePosTable<B>`].
    #[must_use]
    pub const fn pos_table_mut(&mut self) -> &mut DevicePosTable<B> {
        &mut self.pos_table
    }

    /// Updates slot 0 of the fixed-address [`DevicePosTable<B>`] for the upcoming decode step.
    ///
    /// # Errors
    ///
    /// Propagates host-to-device upload errors.
    pub fn prepare_step_pos(&mut self, dev: &B, start_pos: u32, kv_len: u32) -> Result<()> {
        self.pos_table
            .set_solo_pos_and_len(dev, start_pos, kv_len)?;
        Ok(())
    }

    /// Advances the logical sequence length by `appended_tokens`, updating the fixed-address
    /// [`DevicePosTable<B>`] and returning the new `seq_len`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::CacheCapacityExceeded`] if the new sequence length exceeds
    /// `max_seq_len`.
    pub fn advance(&mut self, dev: &B, appended_tokens: &[u32]) -> Result<usize> {
        let start_pos = self.seq_len;
        let new_len = start_pos.checked_add(appended_tokens.len()).ok_or(
            ModelKitError::CacheCapacityExceeded {
                requested: usize::MAX,
                capacity: self.config.max_seq_len,
            },
        )?;
        if new_len > self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: new_len,
                capacity: self.config.max_seq_len,
            });
        }
        let start_u32 = u32::try_from(start_pos).map_err(|_| {
            ModelKitError::InvalidInput(format!("start_pos {start_pos} exceeds u32::MAX"))
        })?;
        let new_len_u32 = u32::try_from(new_len).map_err(|_| {
            ModelKitError::InvalidInput(format!("new_len {new_len} exceeds u32::MAX"))
        })?;
        self.pos_table
            .set_solo_pos_and_len(dev, start_u32, new_len_u32)?;
        self.seq_len = new_len;
        self.tokens.extend_from_slice(appended_tokens);
        Ok(new_len)
    }

    /// $O(1)$ sequence rollback for speculative decoding.
    ///
    /// Updates `seq_len`, truncates tracked `tokens`, and synchronizes the integrated
    /// [`DevicePosTable<B>`] without copying or reallocating any KV buffers.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `new_len > self.seq_len`, or
    /// [`ModelKitError::SnapshotMismatch`] if a `SlidingWindow` layer has already wrapped past
    /// its ring capacity and `0 < new_len < self.seq_len` (because overwritten ring entries cannot
    /// be recovered by pointer rewind alone; use [`Self::restore`] from a snapshot instead).
    pub fn truncate(&mut self, dev: &B, new_len: usize) -> Result<()> {
        if new_len > self.seq_len {
            return Err(ModelKitError::InvalidInput(format!(
                "cannot truncate KV cache from {} to larger length {new_len}",
                self.seq_len
            )));
        }
        if new_len == self.seq_len {
            return Ok(());
        }
        if new_len > 0 {
            for (idx, layout) in self.config.layer_layouts.iter().enumerate() {
                if let KvLayerLayout::SlidingWindow { window_size } = *layout {
                    let ring_cap = window_size.min(self.config.max_seq_len);
                    if self.seq_len > ring_cap {
                        return Err(ModelKitError::SnapshotMismatch(format!(
                            "cannot O(1) truncate sliding-window layer {idx} from seq_len={} to \
                             {new_len} after ring wrap (window_size={ring_cap})",
                            self.seq_len
                        )));
                    }
                }
            }
        }
        self.seq_len = new_len;
        self.tokens.truncate(new_len);
        let pos_u32 = u32::try_from(new_len.saturating_sub(1)).unwrap_or(0);
        let len_u32 = u32::try_from(new_len).map_err(|_| {
            ModelKitError::InvalidInput(format!("new_len {new_len} exceeds u32::MAX"))
        })?;
        self.pos_table.set_solo_pos_and_len(dev, pos_u32, len_u32)?;
        Ok(())
    }

    /// Resets the KV cache to empty (`seq_len = 0`) in $O(1)$.
    ///
    /// # Errors
    ///
    /// Propagates [`DevicePosTable`] update errors.
    pub fn clear(&mut self, dev: &B) -> Result<()> {
        self.seq_len = 0;
        self.tokens.clear();
        self.pos_table.set_solo_pos_and_len(dev, 0, 0)?;
        Ok(())
    }

    /// Writes raw K and V row bytes for `(layer, logical_pos)` (mapping `logical_pos` through the
    /// layer's `Full` or `SlidingWindow` slot formula).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on layer/byte-size mismatch or propagates backend
    /// transfer errors.
    pub fn write_row_bytes(
        &mut self,
        dev: &B,
        layer: usize,
        logical_pos: usize,
        k_bytes: &[u8],
        v_bytes: &[u8],
    ) -> Result<()> {
        let row_bytes = self.config.row_bytes();
        if k_bytes.len() != row_bytes || v_bytes.len() != row_bytes {
            return Err(ModelKitError::InvalidInput(format!(
                "KV row bytes mismatch: expected {row_bytes}, got k={} v={}",
                k_bytes.len(),
                v_bytes.len()
            )));
        }
        let slot = self.slot_for_pos(layer, logical_pos)?;
        let offset = slot
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelKitError::InvalidInput("KV row byte offset overflow".to_owned()))?;
        dev.write_device_bytes_at(&mut self.k[layer], offset, k_bytes)?;
        dev.write_device_bytes_at(&mut self.v[layer], offset, v_bytes)?;
        Ok(())
    }

    /// Reads raw K and V row bytes for `(layer, logical_pos)`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] on layer/byte-size mismatch or propagates backend
    /// transfer errors.
    pub fn read_row_bytes(
        &self,
        dev: &B,
        layer: usize,
        logical_pos: usize,
        k_out: &mut [u8],
        v_out: &mut [u8],
    ) -> Result<()> {
        let row_bytes = self.config.row_bytes();
        if k_out.len() != row_bytes || v_out.len() != row_bytes {
            return Err(ModelKitError::InvalidInput(format!(
                "KV row output mismatch: expected {row_bytes}, got k={} v={}",
                k_out.len(),
                v_out.len()
            )));
        }
        let slot = self.slot_for_pos(layer, logical_pos)?;
        let offset = slot
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelKitError::InvalidInput("KV row byte offset overflow".to_owned()))?;
        dev.read_device_bytes_at(&self.k[layer], offset, k_out)?;
        dev.read_device_bytes_at(&self.v[layer], offset, v_out)?;
        Ok(())
    }

    /// Captures an isolated prefix snapshot of all active KV rows on any backend (CPU, Metal, or
    /// CUDA) without mutating `self`.
    ///
    /// For zero-host-bounce single-batch GPU D2D snapshotting on Metal/CUDA with 16-bit KV caches,
    /// prefer [`Self::snapshot_d2d`].
    ///
    /// # Errors
    ///
    /// Propagates allocation or transfer errors.
    pub fn snapshot(&self, dev: &B) -> Result<KvCacheSnapshot<B>> {
        let num_layers = self.k.len();
        let row_bytes = self.config.row_bytes();
        let mut k_bufs = Vec::with_capacity(num_layers);
        let mut v_bufs = Vec::with_capacity(num_layers);
        let mut layer_rows = Vec::with_capacity(num_layers);
        let mut memory_bytes = 0_usize;
        let mut staging: Vec<u8> = Vec::new();

        for l in 0..num_layers {
            let rows = self.effective_kv_len(l)?;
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
            layer_rows.push(rows);
        }

        Ok(KvCacheSnapshot {
            config: self.config.clone(),
            k: k_bufs,
            v: v_bufs,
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
            k: k_bufs,
            v: v_bufs,
            layer_rows,
            seq_len: self.seq_len,
            tokens: self.tokens.clone(),
            memory_bytes,
        })
    }

    /// Restores an immutable [`KvCacheSnapshot<B>`] into `self`, replacing all active KV rows,
    /// sequence length, tracked tokens, and [`DevicePosTable<B>`] state with complete isolation.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::SnapshotMismatch`] if snapshot geometry is incompatible with
    /// `self`, or propagates backend transfer errors.
    pub fn restore(&mut self, dev: &B, snap: &KvCacheSnapshot<B>) -> Result<()> {
        self.validate_snapshot_compat(snap)?;
        let row_bytes = self.config.row_bytes();
        let mut staging: Vec<u8> = Vec::new();
        for l in 0..snap.k.len() {
            let rows = snap.layer_rows[l];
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
            || snap.config.dtype != self.config.dtype
        {
            return Err(ModelKitError::SnapshotMismatch(
                "snapshot geometry (layer_layouts/num_kv_heads/head_dim/dtype) does not match \
                 target UnifiedKvCache"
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
        let pos_u32 = u32::try_from(snap.seq_len.saturating_sub(1)).unwrap_or(0);
        let len_u32 = u32::try_from(snap.seq_len).map_err(|_| {
            ModelKitError::InvalidInput(format!("snapshot seq_len {} exceeds u32", snap.seq_len))
        })?;
        self.pos_table.set_solo_pos_and_len(dev, pos_u32, len_u32)?;
        Ok(())
    }
}
