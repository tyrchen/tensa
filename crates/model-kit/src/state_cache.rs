//! Heterogeneous per-layer state cache (`UnifiedStateCache<B>`) supporting arbitrary mixes of
//! `FullKv`, `SlidingWindowKv`, `LatentMlaKv`, `RecurrentSsm`, and `BlockSparseKv` layers in a
//! single backend-generic cache (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::SharedInferOps;

use crate::{
    error::{ModelKitError, Result},
    kv_cache::KvDType,
};

const MIN_BUFFER_BYTES: usize = 64;

/// Per-layer state layout specification inside [`UnifiedStateCache<B>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateLayerLayout {
    /// Standard full causal KV cache `[max_seq_len, num_kv_heads, head_dim]`.
    FullKv {
        /// Number of KV heads (`>= 1`).
        num_kv_heads: usize,
        /// Per-head dimension (`>= 1`).
        head_dim: usize,
    },
    /// Ring-buffered sliding-window KV cache `[min(window_size, max_seq_len), num_kv_heads,
    /// head_dim]`.
    SlidingWindowKv {
        /// Number of KV heads (`>= 1`).
        num_kv_heads: usize,
        /// Per-head dimension (`>= 1`).
        head_dim: usize,
        /// Sliding window retention length (`>= 1`).
        window_size: usize,
    },
    /// Packed compressed latent MLA KV cache `[max_seq_len, kv_lora_rank + rope_dim]`.
    LatentMlaKv {
        /// Compressed KV latent width (`>= 1`).
        kv_lora_rank: usize,
        /// Shared RoPE key width (`>= 1`).
        rope_dim: usize,
    },
    /// Fixed-size recurrent state-space / linear-attention layer (Mamba-2, Gated DeltaNet, KDA).
    RecurrentSsm {
        /// Short causal depthwise convolution channel count (`>= 1`).
        conv_channels: usize,
        /// Convolution kernel width / history depth (`>= 1`).
        conv_kernel: usize,
        /// Number of recurrent state heads (`>= 1`).
        state_heads: usize,
        /// Recurrent key/state dimension per head (`>= 1`).
        state_dim: usize,
        /// Recurrent value dimension per head (`>= 1`).
        value_dim: usize,
    },
    /// Block-sparse KV cache holding full K/V plus compressed block keys.
    BlockSparseKv {
        /// Number of KV heads (`>= 1`).
        num_kv_heads: usize,
        /// Per-head dimension (`>= 1`).
        head_dim: usize,
        /// Contiguous tokens compressed per block key (`>= 1`).
        block_size: usize,
    },
}

impl StateLayerLayout {
    /// Returns `true` for fixed-size recurrent layers whose state cannot be rewound in $O(1)$.
    #[must_use]
    pub const fn is_recurrent(self) -> bool {
        matches!(self, Self::RecurrentSsm { .. })
    }

    /// Validates all per-layer dimensions are strictly non-zero and do not overflow.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidConfig`] on zero dimensions or overflow.
    pub fn validate(self, idx: usize) -> Result<()> {
        let _ = self.checked_geometry(idx, 1, KvDType::Bf16, KvDType::F32)?;
        Ok(())
    }

    fn checked_geometry(
        self,
        idx: usize,
        max_seq_len: usize,
        kv_dtype: KvDType,
        rec_dtype: KvDType,
    ) -> Result<(Vec<usize>, LayerMeta)> {
        let (kv_eb, rec_eb) = (kv_dtype.byte_size(), rec_dtype.byte_size());
        let nz = |ok: bool| {
            if ok {
                Ok(())
            } else {
                Err(ModelKitError::InvalidConfig(format!(
                    "layer {idx} zero dimension: {self:?}"
                )))
            }
        };
        let mut m = LayerMeta {
            layout: self,
            dtype: kv_dtype,
            ..LayerMeta::empty(self)
        };
        let sizes = match self {
            Self::FullKv {
                num_kv_heads: h,
                head_dim: d,
            } => {
                nz(h > 0 && d > 0)?;
                m.row_bytes = checked_product(&[h, d, kv_eb], idx, "kv")?;
                m.row_capacity = max_seq_len;
                let b = checked_product(&[max_seq_len, m.row_bytes], idx, "kv")?;
                vec![b, b]
            }
            Self::SlidingWindowKv {
                num_kv_heads: h,
                head_dim: d,
                window_size: w,
            } => {
                nz(h > 0 && d > 0 && w > 0)?;
                m.row_capacity = w.min(max_seq_len);
                m.row_bytes = checked_product(&[h, d, kv_eb], idx, "sw")?;
                let b = checked_product(&[m.row_capacity, m.row_bytes], idx, "sw")?;
                vec![b, b]
            }
            Self::LatentMlaKv {
                kv_lora_rank: r,
                rope_dim: p,
            } => {
                nz(r > 0 && p > 0)?;
                let stride = r.checked_add(p).ok_or_else(|| {
                    ModelKitError::InvalidConfig(format!("layer {idx} MLA stride overflow"))
                })?;
                m.row_capacity = max_seq_len;
                m.row_bytes = checked_product(&[stride, kv_eb], idx, "mla")?;
                vec![checked_product(&[max_seq_len, m.row_bytes], idx, "mla")?]
            }
            Self::RecurrentSsm {
                conv_channels: c,
                conv_kernel: k,
                state_heads: h,
                state_dim: s,
                value_dim: v,
            } => {
                nz(c > 0 && k > 0 && h > 0 && s > 0 && v > 0)?;
                m.dtype = rec_dtype;
                m.conv_bytes = checked_product(&[c, k, rec_eb], idx, "ssm conv")?;
                m.ssm_bytes = checked_product(&[h, s, v, rec_eb], idx, "ssm state")?;
                vec![m.conv_bytes, m.ssm_bytes]
            }
            Self::BlockSparseKv {
                num_kv_heads: h,
                head_dim: d,
                block_size: bs,
            } => {
                nz(h > 0 && d > 0 && bs > 0)?;
                m.row_capacity = max_seq_len;
                m.row_bytes = checked_product(&[h, d, kv_eb], idx, "sparse")?;
                m.max_blocks = max_seq_len.div_ceil(bs);
                let kv = checked_product(&[max_seq_len, m.row_bytes], idx, "sparse kv")?;
                let blk = checked_product(&[m.max_blocks, m.row_bytes], idx, "sparse blk")?;
                vec![kv, kv, blk]
            }
        };
        Ok((sizes, m))
    }
}

#[derive(Clone, Copy)]
struct LayerMeta {
    layout: StateLayerLayout,
    dtype: KvDType,
    row_capacity: usize,
    row_bytes: usize,
    max_blocks: usize,
    conv_bytes: usize,
    ssm_bytes: usize,
}

impl LayerMeta {
    const fn empty(layout: StateLayerLayout) -> Self {
        Self {
            layout,
            dtype: KvDType::Bf16,
            row_capacity: 0,
            row_bytes: 0,
            max_blocks: 0,
            conv_bytes: 0,
            ssm_bytes: 0,
        }
    }
}

fn checked_product(factors: &[usize], idx: usize, label: &str) -> Result<usize> {
    let mut acc = 1_usize;
    for &f in factors {
        acc = acc.checked_mul(f).ok_or_else(|| {
            ModelKitError::InvalidConfig(format!("layer {idx} {label} byte size overflow"))
        })?;
    }
    Ok(acc)
}

/// Structural configuration for [`UnifiedStateCache<B>`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateCacheConfig {
    /// Ordered per-layer state layouts.
    pub layer_layouts: Vec<StateLayerLayout>,
    /// Maximum logical sequence length supported by sequence-indexed layers.
    pub max_seq_len: usize,
    /// Storage precision for KV, MLA latent, and block-sparse key tensors.
    pub kv_dtype: KvDType,
    /// Storage precision for recurrent SSM/GDN conv and hidden state tensors (default FP32).
    pub recurrent_state_dtype: KvDType,
}

impl StateCacheConfig {
    /// Creates a new configuration with default BF16 KV storage and FP32 recurrent state storage.
    #[must_use]
    pub fn new(layer_layouts: Vec<StateLayerLayout>, max_seq_len: usize) -> Self {
        Self {
            layer_layouts,
            max_seq_len,
            kv_dtype: KvDType::Bf16,
            recurrent_state_dtype: KvDType::F32,
        }
    }

    /// Overrides KV / MLA / BlockSparse tensor storage dtype.
    #[must_use]
    pub const fn with_kv_dtype(mut self, dtype: KvDType) -> Self {
        self.kv_dtype = dtype;
        self
    }

    /// Overrides recurrent SSM conv and state tensor storage dtype.
    #[must_use]
    pub const fn with_recurrent_state_dtype(mut self, dtype: KvDType) -> Self {
        self.recurrent_state_dtype = dtype;
        self
    }

    /// Number of heterogeneous layers configured.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layer_layouts.len()
    }

    /// Returns `true` if any layer uses [`StateLayerLayout::RecurrentSsm`].
    #[must_use]
    pub fn has_recurrent_layers(&self) -> bool {
        self.layer_layouts.iter().any(|l| l.is_recurrent())
    }

    /// Validates all layer layouts and checks every buffer allocation size against overflow.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidConfig`] on empty layers, zero dimensions, or byte overflow.
    pub fn validate(&self) -> Result<()> {
        if self.layer_layouts.is_empty() {
            return Err(ModelKitError::InvalidConfig(
                "layer_layouts must not be empty".to_owned(),
            ));
        }
        if self.max_seq_len == 0 {
            return Err(ModelKitError::InvalidConfig(
                "max_seq_len must be > 0".to_owned(),
            ));
        }
        for (idx, &layout) in self.layer_layouts.iter().enumerate() {
            let _ = layout.checked_geometry(
                idx,
                self.max_seq_len,
                self.kv_dtype,
                self.recurrent_state_dtype,
            )?;
        }
        Ok(())
    }
}

/// Typed view (shared or mutable) of a `FullKv` or `SlidingWindowKv` layer.
#[derive(Debug)]
#[non_exhaustive]
pub struct KvLayerView<Buf> {
    /// Key tensor buffer `[row_capacity, num_kv_heads, head_dim]`.
    pub k: Buf,
    /// Value tensor buffer `[row_capacity, num_kv_heads, head_dim]`.
    pub v: Buf,
    /// Number of KV heads.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Physical row capacity allocated.
    pub row_capacity: usize,
    /// Sliding window size if `SlidingWindowKv`, or `None` for `FullKv`.
    pub window_size: Option<usize>,
    /// Element storage precision.
    pub dtype: KvDType,
}

impl<Buf> KvLayerView<Buf> {
    /// Byte stride per token row (`num_kv_heads * head_dim * dtype.byte_size()`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.num_kv_heads
            .saturating_mul(self.head_dim)
            .saturating_mul(self.dtype.byte_size())
    }

    /// Maps `logical_pos` to its physical ring slot (`logical_pos % row_capacity` for sliding).
    #[must_use]
    pub const fn slot_for_pos(&self, logical_pos: usize) -> usize {
        match self.window_size {
            Some(_) if self.row_capacity > 0 => logical_pos % self.row_capacity,
            _ => logical_pos,
        }
    }
}

/// Shared typed view of a `FullKv` or `SlidingWindowKv` layer.
pub type KvLayerState<'a, B> = KvLayerView<&'a <B as Backend>::Buffer>;
/// Mutable typed view of a `FullKv` or `SlidingWindowKv` layer.
pub type KvLayerStateMut<'a, B> = KvLayerView<&'a mut <B as Backend>::Buffer>;

/// Typed view (shared or mutable) of a `LatentMlaKv` layer.
#[derive(Debug)]
#[non_exhaustive]
pub struct MlaLayerView<Buf> {
    /// Packed compressed latent KV buffer `[capacity, kv_lora_rank + rope_dim]`.
    pub kv_cache: Buf,
    /// Compressed KV latent width.
    pub kv_lora_rank: usize,
    /// Shared RoPE key width.
    pub rope_dim: usize,
    /// Physical row capacity (`max_seq_len`).
    pub capacity: usize,
    /// Element storage precision.
    pub dtype: KvDType,
}

impl<Buf> MlaLayerView<Buf> {
    /// Elements per row (`kv_lora_rank + rope_dim`).
    #[must_use]
    pub const fn row_stride(&self) -> usize {
        self.kv_lora_rank.saturating_add(self.rope_dim)
    }

    /// Bytes per row.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_stride().saturating_mul(self.dtype.byte_size())
    }
}

/// Shared typed view of a `LatentMlaKv` layer.
pub type MlaLayerState<'a, B> = MlaLayerView<&'a <B as Backend>::Buffer>;
/// Mutable typed view of a `LatentMlaKv` layer.
pub type MlaLayerStateMut<'a, B> = MlaLayerView<&'a mut <B as Backend>::Buffer>;

/// Typed view (shared or mutable) of a `RecurrentSsm` layer.
#[derive(Debug)]
#[non_exhaustive]
pub struct SsmLayerView<Buf> {
    /// Depthwise causal conv rolling buffer `[conv_channels, conv_kernel]`.
    pub conv_state: Buf,
    /// Recurrent state tensor `[state_heads, state_dim, value_dim]`.
    pub ssm_state: Buf,
    /// Conv channels.
    pub conv_channels: usize,
    /// Conv kernel width.
    pub conv_kernel: usize,
    /// Number of state heads.
    pub state_heads: usize,
    /// Per-head key/state dimension.
    pub state_dim: usize,
    /// Per-head value dimension.
    pub value_dim: usize,
    /// Logical byte size of `conv_state`.
    pub conv_bytes: usize,
    /// Logical byte size of `ssm_state`.
    pub ssm_bytes: usize,
    /// Element storage precision.
    pub dtype: KvDType,
}

/// Shared typed view of a `RecurrentSsm` layer.
pub type SsmLayerState<'a, B> = SsmLayerView<&'a <B as Backend>::Buffer>;
/// Mutable typed view of a `RecurrentSsm` layer.
pub type SsmLayerStateMut<'a, B> = SsmLayerView<&'a mut <B as Backend>::Buffer>;

/// Typed view (shared or mutable) of a `BlockSparseKv` layer.
#[derive(Debug)]
#[non_exhaustive]
pub struct SparseKvLayerView<Buf> {
    /// Full key buffer `[capacity, num_kv_heads, head_dim]`.
    pub k: Buf,
    /// Full value buffer `[capacity, num_kv_heads, head_dim]`.
    pub v: Buf,
    /// Mean-pooled compressed block-key buffer `[max_blocks, num_kv_heads, head_dim]`.
    pub block_keys: Buf,
    /// Number of KV heads.
    pub num_kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Contiguous tokens per compressed block.
    pub block_size: usize,
    /// Physical token row capacity (`max_seq_len`).
    pub capacity: usize,
    /// Maximum compressed block rows (`ceil(max_seq_len / block_size)`).
    pub max_blocks: usize,
    /// Element storage precision.
    pub dtype: KvDType,
}

impl<Buf> SparseKvLayerView<Buf> {
    /// Byte stride per token (or block-key) row.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.num_kv_heads
            .saturating_mul(self.head_dim)
            .saturating_mul(self.dtype.byte_size())
    }

    /// Number of active compressed blocks for `seq_len`.
    #[must_use]
    pub const fn active_blocks(&self, seq_len: usize) -> usize {
        if seq_len == 0 || self.block_size == 0 {
            0
        } else {
            seq_len.div_ceil(self.block_size)
        }
    }
}

/// Shared typed view of a `BlockSparseKv` layer.
pub type SparseKvLayerState<'a, B> = SparseKvLayerView<&'a <B as Backend>::Buffer>;
/// Mutable typed view of a `BlockSparseKv` layer.
pub type SparseKvLayerStateMut<'a, B> = SparseKvLayerView<&'a mut <B as Backend>::Buffer>;

struct LayerBuffers<B: Backend> {
    buffers: Vec<B::Buffer>,
    meta: LayerMeta,
}

impl<B: Backend> LayerBuffers<B> {
    fn active_byte_lens(&self, seq_len: usize) -> Result<Vec<usize>> {
        let m = self.meta;
        let mul = |rows: usize| {
            rows.checked_mul(m.row_bytes)
                .ok_or_else(|| ModelKitError::InvalidInput("state active byte overflow".into()))
        };
        match m.layout {
            StateLayerLayout::FullKv { .. } | StateLayerLayout::SlidingWindowKv { .. } => {
                let b = mul(seq_len.min(m.row_capacity))?;
                Ok(vec![b, b])
            }
            StateLayerLayout::LatentMlaKv { .. } => Ok(vec![mul(seq_len.min(m.row_capacity))?]),
            StateLayerLayout::RecurrentSsm { .. } => Ok(vec![m.conv_bytes, m.ssm_bytes]),
            StateLayerLayout::BlockSparseKv { block_size, .. } => {
                let rows = seq_len.min(m.row_capacity);
                let blocks = if rows == 0 {
                    0
                } else {
                    rows.div_ceil(block_size).min(m.max_blocks)
                };
                let kv = mul(rows)?;
                Ok(vec![kv, kv, mul(blocks)?])
            }
        }
    }
}

/// Immutable heterogeneous prefix snapshot of a [`UnifiedStateCache<B>`] stored in isolated
/// device buffers covering every layer variant (KV, SlidingWindow, MLA, RecurrentSSM,
/// BlockSparse).
pub struct StateCacheSnapshot<B: Backend> {
    config: StateCacheConfig,
    layers: Vec<Vec<(B::Buffer, usize)>>,
    seq_len: usize,
    memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for StateCacheSnapshot<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateCacheSnapshot")
            .field("layers", &self.layers.len())
            .field("seq_len", &self.seq_len)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> StateCacheSnapshot<B> {
    /// Logical sequence length captured in this snapshot.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Total device memory bytes occupied by snapshot buffers.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Structural configuration of the source cache.
    #[must_use]
    pub const fn config(&self) -> &StateCacheConfig {
        &self.config
    }
}

/// Unified heterogeneous per-layer state cache managing arbitrary mixes of `FullKv`,
/// `SlidingWindowKv`, `LatentMlaKv`, `RecurrentSsm`, and `BlockSparseKv` layers.
pub struct UnifiedStateCache<B: Backend> {
    config: StateCacheConfig,
    layers: Vec<LayerBuffers<B>>,
    seq_len: usize,
    memory_bytes: usize,
}

impl<B: Backend> fmt::Debug for UnifiedStateCache<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnifiedStateCache")
            .field("layers", &self.layers.len())
            .field("seq_len", &self.seq_len)
            .field("max_seq_len", &self.config.max_seq_len)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> UnifiedStateCache<B> {
    /// Allocates a zero-initialized [`UnifiedStateCache<B>`] for `config`.
    ///
    /// # Errors
    /// Returns [`ModelKitError::InvalidConfig`] on invalid geometry/overflow or
    /// [`ModelKitError::Backend`] on device allocation failure.
    pub fn new(dev: &B, config: StateCacheConfig) -> Result<Self> {
        config.validate()?;
        let mut layers = Vec::with_capacity(config.layer_layouts.len());
        let mut memory_bytes = 0_usize;

        for (idx, &layout) in config.layer_layouts.iter().enumerate() {
            let (buf_sizes, meta) = layout.checked_geometry(
                idx,
                config.max_seq_len,
                config.kv_dtype,
                config.recurrent_state_dtype,
            )?;
            let mut buffers = Vec::with_capacity(buf_sizes.len());
            for bytes in buf_sizes {
                let buf =
                    dev.alloc_zeroed_buffer(bytes.max(MIN_BUFFER_BYTES), Placement::Device)?;
                memory_bytes = memory_bytes.saturating_add(buf.len_bytes());
                buffers.push(buf);
            }
            layers.push(LayerBuffers { buffers, meta });
        }

        Ok(Self {
            config,
            layers,
            seq_len: 0,
            memory_bytes,
        })
    }

    /// Structural cache configuration.
    #[must_use]
    pub const fn config(&self) -> &StateCacheConfig {
        &self.config
    }

    /// Total number of heterogeneous layers managed by this cache.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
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

    /// Total allocated device memory bytes across all layers.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Returns `true` if any layer in this cache is a [`StateLayerLayout::RecurrentSsm`].
    #[must_use]
    pub fn has_recurrent_layers(&self) -> bool {
        self.config.has_recurrent_layers()
    }

    /// Returns the layout specification for `layer`.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_layout(&self, layer: usize) -> Result<StateLayerLayout> {
        self.get_layer(layer).map(|l| l.meta.layout)
    }

    /// Active KV rows visible at `layer` (`0` for fixed-size `RecurrentSsm`).
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn effective_kv_len(&self, layer: usize) -> Result<usize> {
        let m = self.get_layer(layer)?.meta;
        Ok(if m.layout.is_recurrent() {
            0
        } else {
            self.seq_len.min(m.row_capacity)
        })
    }

    /// Returns `true` if [`Self::truncate`] to `new_len` can execute safely in $O(1)$.
    #[must_use]
    pub fn can_truncate_o1(&self, new_len: usize) -> bool {
        if new_len > self.seq_len {
            return false;
        }
        if new_len == self.seq_len {
            return true;
        }
        !self.has_recurrent_layers()
            && (new_len == 0
                || !self.layers.iter().any(|l| {
                    matches!(l.meta.layout, StateLayerLayout::SlidingWindowKv { .. })
                        && self.seq_len > l.meta.row_capacity
                }))
    }

    /// Advances the logical sequence length by `delta` and returns the updated `seq_len`.
    /// # Errors
    /// Returns [`ModelKitError::CacheCapacityExceeded`] if `seq_len + delta > max_seq_len`.
    pub fn advance(&mut self, delta: usize) -> Result<usize> {
        let new_len =
            self.seq_len
                .checked_add(delta)
                .ok_or(ModelKitError::CacheCapacityExceeded {
                    requested: usize::MAX,
                    capacity: self.config.max_seq_len,
                })?;
        if new_len > self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: new_len,
                capacity: self.config.max_seq_len,
            });
        }
        self.seq_len = new_len;
        Ok(new_len)
    }

    /// $O(1)$ sequence rollback for KV / MLA / BlockSparse / unwrapped SlidingWindow layers.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] if `new_len > self.seq_len`, or
    /// [`ModelKitError::SnapshotMismatch`] if recurrent or wrapped sliding layers require restore.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.seq_len {
            return Err(ModelKitError::InvalidInput(format!(
                "cannot truncate state cache from {} to larger length {new_len}",
                self.seq_len
            )));
        }
        if new_len == self.seq_len {
            return Ok(());
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            match layer.meta.layout {
                StateLayerLayout::RecurrentSsm { .. } => {
                    return Err(ModelKitError::SnapshotMismatch(format!(
                        "cannot O(1) truncate RecurrentSsm layer {idx} from {} to {new_len}; \
                         restore from StateCacheSnapshot or call reset()",
                        self.seq_len
                    )));
                }
                StateLayerLayout::SlidingWindowKv { .. }
                    if new_len > 0 && self.seq_len > layer.meta.row_capacity =>
                {
                    return Err(ModelKitError::SnapshotMismatch(format!(
                        "cannot O(1) truncate SlidingWindowKv layer {idx} from {} to {new_len} \
                         after ring wrap (window={}); restore from snapshot",
                        self.seq_len, layer.meta.row_capacity
                    )));
                }
                _ => {}
            }
        }
        self.seq_len = new_len;
        Ok(())
    }

    /// Resets the cache to `seq_len = 0` and zeroes all recurrent SSM/GDN state buffers on `dev`.
    /// # Errors
    /// Propagates device zeroing errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        for layer in &mut self.layers {
            if layer.meta.layout.is_recurrent() {
                for buf in &mut layer.buffers {
                    dev.zero_buffer(buf)?;
                }
            }
        }
        self.seq_len = 0;
        Ok(())
    }

    /// Borrows a typed view of a `FullKv` or `SlidingWindowKv` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn kv_layer(&self, layer: usize) -> Result<KvLayerState<'_, B>> {
        let l = self.get_layer(layer)?;
        build_kv_view(l.meta, slice_n(&l.buffers, layer, "KV")?, layer)
    }

    /// Mutably borrows a typed view of a `FullKv` or `SlidingWindowKv` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn kv_layer_mut(&mut self, layer: usize) -> Result<KvLayerStateMut<'_, B>> {
        let l = self.get_layer_mut(layer)?;
        build_kv_view(l.meta, slice_n_mut(&mut l.buffers, layer, "KV")?, layer)
    }

    /// Borrows a typed view of a `LatentMlaKv` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn mla_layer(&self, layer: usize) -> Result<MlaLayerState<'_, B>> {
        let l = self.get_layer(layer)?;
        build_mla_view(l.meta, slice_n(&l.buffers, layer, "MLA")?, layer)
    }

    /// Mutably borrows a typed view of a `LatentMlaKv` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn mla_layer_mut(&mut self, layer: usize) -> Result<MlaLayerStateMut<'_, B>> {
        let l = self.get_layer_mut(layer)?;
        build_mla_view(l.meta, slice_n_mut(&mut l.buffers, layer, "MLA")?, layer)
    }

    /// Borrows a typed view of a `RecurrentSsm` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn ssm_layer(&self, layer: usize) -> Result<SsmLayerState<'_, B>> {
        let l = self.get_layer(layer)?;
        build_ssm_view(l.meta, slice_n(&l.buffers, layer, "SSM")?, layer)
    }

    /// Mutably borrows a typed view of a `RecurrentSsm` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn ssm_layer_mut(&mut self, layer: usize) -> Result<SsmLayerStateMut<'_, B>> {
        let l = self.get_layer_mut(layer)?;
        build_ssm_view(l.meta, slice_n_mut(&mut l.buffers, layer, "SSM")?, layer)
    }

    /// Borrows a typed view of a `BlockSparseKv` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn sparse_kv_layer(&self, layer: usize) -> Result<SparseKvLayerState<'_, B>> {
        let l = self.get_layer(layer)?;
        build_sparse_view(l.meta, slice_n(&l.buffers, layer, "BlockSparse")?, layer)
    }

    /// Mutably borrows a typed view of a `BlockSparseKv` layer.
    /// # Errors
    /// Returns [`ModelKitError::InvalidInput`] on out-of-bounds index or layout mismatch.
    pub fn sparse_kv_layer_mut(&mut self, layer: usize) -> Result<SparseKvLayerStateMut<'_, B>> {
        let l = self.get_layer_mut(layer)?;
        build_sparse_view(
            l.meta,
            slice_n_mut(&mut l.buffers, layer, "BlockSparse")?,
            layer,
        )
    }

    /// Captures an isolated prefix snapshot across ALL heterogeneous layers on any backend.
    ///
    /// # Errors
    /// Propagates allocation or transfer errors.
    pub fn snapshot(&self, dev: &B) -> Result<StateCacheSnapshot<B>> {
        let mut staging = Vec::new();
        self.snapshot_with(|src, active_bytes| {
            let mut dst =
                dev.alloc_zeroed_buffer(active_bytes.max(MIN_BUFFER_BYTES), Placement::Device)?;
            if active_bytes > 0 {
                staging.resize(active_bytes, 0);
                dev.read_device_bytes_at(src, 0, &mut staging)?;
                dev.write_device_bytes_at(&mut dst, 0, &staging)?;
            }
            Ok(dst)
        })
    }

    /// Captures an isolated prefix snapshot across ALL heterogeneous layers in a single GPU D2D
    /// command batch using [`SharedInferOps::copy`].
    ///
    /// # Errors
    /// Propagates GPU allocation, bounds, or dispatch errors.
    pub fn snapshot_d2d(&self, dev: &B, ops: &SharedInferOps<B>) -> Result<StateCacheSnapshot<B>> {
        let mut batch = dev.begin_batch()?;
        let snap = self.snapshot_with(|src, active_bytes| {
            let dst =
                dev.alloc_zeroed_buffer(active_bytes.max(MIN_BUFFER_BYTES), Placement::Device)?;
            encode_d2d_copy(ops, &mut batch, src, &dst, active_bytes)?;
            Ok(dst)
        })?;
        batch.commit_and_wait()?;
        Ok(snap)
    }

    /// Restores an immutable [`StateCacheSnapshot<B>`] into `self` across ALL heterogeneous layers.
    ///
    /// # Errors
    /// Returns [`ModelKitError::SnapshotMismatch`] or [`ModelKitError::CacheCapacityExceeded`] on
    /// mismatch, or propagates transfer errors.
    pub fn restore(&mut self, dev: &B, snap: &StateCacheSnapshot<B>) -> Result<()> {
        let mut staging = Vec::new();
        self.restore_with(snap, |src, dst, active_bytes| {
            if active_bytes > 0 {
                staging.resize(active_bytes, 0);
                dev.read_device_bytes_at(src, 0, &mut staging)?;
                dev.write_device_bytes_at(dst, 0, &staging)?;
            }
            Ok(())
        })
    }

    /// Restores an immutable [`StateCacheSnapshot<B>`] into `self` in a single GPU D2D batch.
    ///
    /// # Errors
    /// Returns [`ModelKitError::SnapshotMismatch`] or [`ModelKitError::CacheCapacityExceeded`] on
    /// mismatch, or propagates GPU dispatch errors.
    pub fn restore_d2d(
        &mut self,
        dev: &B,
        ops: &SharedInferOps<B>,
        snap: &StateCacheSnapshot<B>,
    ) -> Result<()> {
        let mut batch = dev.begin_batch()?;
        self.restore_with(snap, |src, dst, active_bytes| {
            encode_d2d_copy(ops, &mut batch, src, dst, active_bytes)
        })?;
        batch.commit_and_wait()?;
        Ok(())
    }

    fn snapshot_with(
        &self,
        mut copy_fn: impl FnMut(&B::Buffer, usize) -> Result<B::Buffer>,
    ) -> Result<StateCacheSnapshot<B>> {
        let mut snap_layers = Vec::with_capacity(self.layers.len());
        let mut memory_bytes = 0_usize;
        for layer in &self.layers {
            let active_lens = layer.active_byte_lens(self.seq_len)?;
            let mut copied = Vec::with_capacity(layer.buffers.len());
            for (buf, active_bytes) in layer.buffers.iter().zip(active_lens) {
                let dst = copy_fn(buf, active_bytes)?;
                memory_bytes = memory_bytes.saturating_add(dst.len_bytes());
                copied.push((dst, active_bytes));
            }
            snap_layers.push(copied);
        }
        Ok(StateCacheSnapshot {
            config: self.config.clone(),
            layers: snap_layers,
            seq_len: self.seq_len,
            memory_bytes,
        })
    }

    fn restore_with(
        &mut self,
        snap: &StateCacheSnapshot<B>,
        mut copy_fn: impl FnMut(&B::Buffer, &mut B::Buffer, usize) -> Result<()>,
    ) -> Result<()> {
        if snap.config.layer_layouts != self.config.layer_layouts
            || snap.config.kv_dtype != self.config.kv_dtype
            || snap.config.recurrent_state_dtype != self.config.recurrent_state_dtype
        {
            return Err(ModelKitError::SnapshotMismatch(
                "snapshot geometry does not match target UnifiedStateCache".to_owned(),
            ));
        }
        if snap.seq_len > self.config.max_seq_len {
            return Err(ModelKitError::CacheCapacityExceeded {
                requested: snap.seq_len,
                capacity: self.config.max_seq_len,
            });
        }
        for (dst_layer, src_layer) in self.layers.iter_mut().zip(snap.layers.iter()) {
            if dst_layer.buffers.len() != src_layer.len() {
                return Err(ModelKitError::SnapshotMismatch(
                    "snapshot layer buffer count mismatch".to_owned(),
                ));
            }
            for (dst_buf, (src_buf, active_bytes)) in
                dst_layer.buffers.iter_mut().zip(src_layer.iter())
            {
                copy_fn(src_buf, dst_buf, *active_bytes)?;
            }
        }
        self.seq_len = snap.seq_len;
        Ok(())
    }

    fn get_layer(&self, layer: usize) -> Result<&LayerBuffers<B>> {
        self.layers.get(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.layers.len()
            ))
        })
    }

    fn get_layer_mut(&mut self, layer: usize) -> Result<&mut LayerBuffers<B>> {
        let len = self.layers.len();
        self.layers.get_mut(layer).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("layer index {layer} out of bounds (layers={len})"))
        })
    }
}

fn slice_n<'a, const N: usize, T>(s: &'a [T], layer: usize, kind: &str) -> Result<[&'a T; N]> {
    let arr: &'a [T; N] = s
        .try_into()
        .map_err(|_| ModelKitError::InvalidInput(format!("layer {layer} is not a {kind} layer")))?;
    Ok(arr.each_ref())
}

fn slice_n_mut<'a, const N: usize, T>(
    s: &'a mut [T],
    layer: usize,
    kind: &str,
) -> Result<[&'a mut T; N]> {
    let arr: &'a mut [T; N] = s
        .try_into()
        .map_err(|_| ModelKitError::InvalidInput(format!("layer {layer} is not a {kind} layer")))?;
    Ok(arr.each_mut())
}

fn build_kv_view<Buf>(m: LayerMeta, [k, v]: [Buf; 2], layer: usize) -> Result<KvLayerView<Buf>> {
    let (num_kv_heads, head_dim, window_size) = match m.layout {
        StateLayerLayout::FullKv {
            num_kv_heads,
            head_dim,
        } => (num_kv_heads, head_dim, None),
        StateLayerLayout::SlidingWindowKv {
            num_kv_heads,
            head_dim,
            window_size,
        } => (num_kv_heads, head_dim, Some(window_size)),
        _ => {
            return Err(ModelKitError::InvalidInput(format!(
                "layer {layer} is not KV"
            )));
        }
    };
    Ok(KvLayerView {
        k,
        v,
        num_kv_heads,
        head_dim,
        row_capacity: m.row_capacity,
        window_size,
        dtype: m.dtype,
    })
}

fn build_mla_view<Buf>(
    m: LayerMeta,
    [kv_cache]: [Buf; 1],
    layer: usize,
) -> Result<MlaLayerView<Buf>> {
    let StateLayerLayout::LatentMlaKv {
        kv_lora_rank,
        rope_dim,
    } = m.layout
    else {
        return Err(ModelKitError::InvalidInput(format!(
            "layer {layer} is not LatentMlaKv"
        )));
    };
    Ok(MlaLayerView {
        kv_cache,
        kv_lora_rank,
        rope_dim,
        capacity: m.row_capacity,
        dtype: m.dtype,
    })
}

fn build_ssm_view<Buf>(
    m: LayerMeta,
    [conv_state, ssm_state]: [Buf; 2],
    layer: usize,
) -> Result<SsmLayerView<Buf>> {
    let StateLayerLayout::RecurrentSsm {
        conv_channels,
        conv_kernel,
        state_heads,
        state_dim,
        value_dim,
    } = m.layout
    else {
        return Err(ModelKitError::InvalidInput(format!(
            "layer {layer} is not RecurrentSsm"
        )));
    };
    Ok(SsmLayerView {
        conv_state,
        ssm_state,
        conv_channels,
        conv_kernel,
        state_heads,
        state_dim,
        value_dim,
        conv_bytes: m.conv_bytes,
        ssm_bytes: m.ssm_bytes,
        dtype: m.dtype,
    })
}

fn build_sparse_view<Buf>(
    m: LayerMeta,
    [k, v, block_keys]: [Buf; 3],
    layer: usize,
) -> Result<SparseKvLayerView<Buf>> {
    let StateLayerLayout::BlockSparseKv {
        num_kv_heads,
        head_dim,
        block_size,
    } = m.layout
    else {
        return Err(ModelKitError::InvalidInput(format!(
            "layer {layer} is not BlockSparseKv"
        )));
    };
    Ok(SparseKvLayerView {
        k,
        v,
        block_keys,
        num_kv_heads,
        head_dim,
        block_size,
        capacity: m.row_capacity,
        max_blocks: m.max_blocks,
        dtype: m.dtype,
    })
}

fn encode_d2d_copy<B: Backend>(
    ops: &SharedInferOps<B>,
    batch: &mut B::Batch,
    src: &B::Buffer,
    dst: &B::Buffer,
    active_bytes: usize,
) -> Result<()> {
    if active_bytes == 0 {
        return Ok(());
    }
    if !active_bytes.is_multiple_of(2) {
        return Err(ModelKitError::InvalidInput(format!(
            "D2D state copy byte length ({active_bytes}) must be a multiple of 2"
        )));
    }
    let count_u16 = u32::try_from(active_bytes / 2).map_err(|_| {
        ModelKitError::InvalidInput(format!(
            "D2D state copy element count ({}) exceeds u32::MAX",
            active_bytes / 2
        ))
    })?;
    ops.copy(
        batch,
        src.slice(0, active_bytes)?,
        dst.slice(0, active_bytes)?,
        count_u16,
    )?;
    Ok(())
}
