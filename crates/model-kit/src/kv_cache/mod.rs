//! Unified backend-generic KV cache (`UnifiedKvCache<B>`) supporting hybrid `Full` and
//! `SlidingWindow` layer layouts, lossless (`Bf16`/`F16`/`F32`) and quantized
//! (`Fp8E4m3`/`Int8`/`RotQ4`) storage with pre-allocated fixed-address companion scale buffers,
//! fixed-address [`tensa_ops::DevicePosTable`] integration, $O(1)$ speculative rollback via
//! `truncate`, and GPU D2D `snapshot`/`restore` for prefix caching.
#![forbid(unsafe_code)]

mod quant;
mod rotq4;
mod snapshot;

use std::fmt;

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceBuffer, Placement};
use tensa_ops::{ActivationDType, DevicePosTable, is_valid_kv_rot_head_dim, kv_rot_4b_group_size};

pub use self::{
    quant::{
        dequantize_row_fp8_e4m3, dequantize_row_int8, dequantize_row_rotq4, quantize_row_fp8_e4m3,
        quantize_row_int8, quantize_row_rotq4,
    },
    snapshot::KvCacheSnapshot,
};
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
    /// Brain floating-point 16 (2 bytes/element, lossless fast path).
    #[default]
    Bf16,
    /// IEEE-754 binary16 (2 bytes/element).
    F16,
    /// Single-precision float32 (4 bytes/element).
    F32,
    /// OCP FP8 `float8_e4m3fn` (1 byte/element) + per-`(token, head)` FP32 absmax scale.
    ///
    /// Wire-compatible with [`tensa_ops::SharedPagedInferOps::paged_kv_scatter_fp8`] and
    /// [`tensa_ops::SharedPagedInferOps::paged_gqa_decode_fp8`] (`block_size = 1`).
    Fp8E4m3,
    /// Symmetric signed 8-bit integer (`i8` in `-127..=127`, 1 byte/element) + per-`(token, head)`
    /// FP32 absmax scale.
    Int8,
    /// 4-bit Walsh-Hadamard rotated asymmetric group-quantized KV (`0.5` bytes/element packed
    /// nibbles + per-group `f16` `(scale, min)` metadata, `group_size = min(32, head_dim)`).
    ///
    /// Wire-compatible with [`tensa_ops::SharedKvRotOps`] and
    /// [`tensa_ops::SharedNopeAttnOps::gqa_attn_rotq4_bf16`].
    RotQ4,
}

/// Runtime KV-cache quantization mode selectable by serving engines and CLI flags
/// (`--kv-cache <bf16|fp8|int8|rotq4>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvQuantMode {
    /// Lossless BF16 KV cache (default fast path).
    #[default]
    Bf16,
    /// OCP FP8 E4M3 quantized KV cache (~2x VRAM savings).
    #[serde(rename = "fp8", alias = "fp8_e4m3", alias = "fp8e4m3")]
    Fp8E4m3,
    /// Symmetric signed 8-bit integer quantized KV cache (~2x VRAM savings).
    Int8,
    /// 4-bit Walsh-Hadamard rotated quantized KV cache (~3.2x-4x VRAM savings).
    RotQ4,
}

impl KvQuantMode {
    /// Converts this runtime mode into its corresponding [`KvDType`].
    #[must_use]
    pub const fn to_kv_dtype(self) -> KvDType {
        match self {
            Self::Bf16 => KvDType::Bf16,
            Self::Fp8E4m3 => KvDType::Fp8E4m3,
            Self::Int8 => KvDType::Int8,
            Self::RotQ4 => KvDType::RotQ4,
        }
    }

    /// Canonical lowercase CLI / API wire string (`"bf16"`, `"fp8"`, `"int8"`, `"rotq4"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8",
            Self::Int8 => "int8",
            Self::RotQ4 => "rotq4",
        }
    }
}

impl fmt::Display for KvQuantMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvQuantMode {
    type Err = ModelKitError;

    fn from_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "16" => Ok(Self::Bf16),
            "fp8" | "fp8_e4m3" | "fp8e4m3" | "e4m3" => Ok(Self::Fp8E4m3),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            "rotq4" | "q4" | "4" => Ok(Self::RotQ4),
            other => Err(ModelKitError::InvalidConfig(format!(
                "invalid kv-cache mode `{other}` (expected `bf16`, `fp8`, `int8`, or `rotq4`)"
            ))),
        }
    }
}

impl From<KvQuantMode> for KvDType {
    fn from(mode: KvQuantMode) -> Self {
        mode.to_kv_dtype()
    }
}

impl TryFrom<KvDType> for KvQuantMode {
    type Error = ModelKitError;

    fn try_from(dtype: KvDType) -> Result<Self> {
        match dtype {
            KvDType::Bf16 => Ok(Self::Bf16),
            KvDType::Fp8E4m3 => Ok(Self::Fp8E4m3),
            KvDType::Int8 => Ok(Self::Int8),
            KvDType::RotQ4 => Ok(Self::RotQ4),
            other => Err(ModelKitError::InvalidConfig(format!(
                "KvDType::{other:?} is not a supported runtime KvQuantMode"
            ))),
        }
    }
}

impl KvDType {
    /// Nominal element size in bytes (`2` for `Bf16`/`F16`, `4` for `F32`, `1` for 8-bit and
    /// sub-byte packed formats).
    ///
    /// For exact packed payload byte stride (including 4-bit `RotQ4`), use
    /// [`Self::packed_row_bytes`].
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::Fp8E4m3 | Self::Int8 | Self::RotQ4 => 1,
        }
    }

    /// Storage bits per scalar element in the primary KV payload buffer.
    #[must_use]
    pub const fn bits_per_element(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 16,
            Self::F32 => 32,
            Self::Fp8E4m3 | Self::Int8 => 8,
            Self::RotQ4 => 4,
        }
    }

    /// Returns `true` for quantized KV storage formats that allocate companion scale buffers.
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        matches!(self, Self::Fp8E4m3 | Self::Int8 | Self::RotQ4)
    }

    /// Matching `tensa-ops` [`ActivationDType`] when using 16-bit KV storage (`Bf16`/`F16`).
    #[must_use]
    pub const fn as_activation_dtype(self) -> Option<ActivationDType> {
        match self {
            Self::Bf16 => Some(ActivationDType::Bf16),
            Self::F16 => Some(ActivationDType::F16),
            Self::F32 | Self::Fp8E4m3 | Self::Int8 | Self::RotQ4 => None,
        }
    }

    /// Exact packed payload bytes per token row (`num_kv_heads * head_dim` elements).
    ///
    /// Returns `None` on overflow or if `RotQ4` is paired with an odd `head_dim`.
    #[must_use]
    pub const fn packed_row_bytes(self, num_kv_heads: usize, head_dim: usize) -> Option<usize> {
        match self {
            Self::Bf16 | Self::F16 => match num_kv_heads.checked_mul(head_dim) {
                Some(elems) => elems.checked_mul(2),
                None => None,
            },
            Self::F32 => match num_kv_heads.checked_mul(head_dim) {
                Some(elems) => elems.checked_mul(4),
                None => None,
            },
            Self::Fp8E4m3 | Self::Int8 => num_kv_heads.checked_mul(head_dim),
            Self::RotQ4 => {
                if !head_dim.is_multiple_of(2) {
                    return None;
                }
                num_kv_heads.checked_mul(head_dim / 2)
            }
        }
    }

    /// Companion scale/metadata bytes per token row (`0` for unquantized `Bf16`/`F16`/`F32`).
    ///
    /// - `Fp8E4m3` / `Int8`: `num_kv_heads * 4` bytes (one `f32` absmax scale per KV head).
    /// - `RotQ4`: `num_kv_heads * (head_dim / group_size) * 4` bytes (two `f16` values `(scale,
    ///   min)` per quantization group of `min(32, head_dim)`).
    #[must_use]
    pub const fn scale_row_bytes(self, num_kv_heads: usize, head_dim: usize) -> Option<usize> {
        match self {
            Self::Bf16 | Self::F16 | Self::F32 => Some(0),
            Self::Fp8E4m3 | Self::Int8 => num_kv_heads.checked_mul(4),
            Self::RotQ4 => {
                if head_dim == 0 {
                    return None;
                }
                let gs = kv_rot_4b_group_size(head_dim);
                if gs == 0 || !head_dim.is_multiple_of(gs) {
                    return None;
                }
                let groups = head_dim / gs;
                match num_kv_heads.checked_mul(groups) {
                    Some(total_groups) => total_groups.checked_mul(4),
                    None => None,
                }
            }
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

    /// Overrides the KV storage precision (e.g., `KvDType::Fp8E4m3`, `KvDType::Int8`,
    /// `KvDType::RotQ4`).
    #[must_use]
    pub const fn with_dtype(mut self, dtype: KvDType) -> Self {
        self.dtype = dtype;
        self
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

    /// Packed payload byte stride per token row (`num_kv_heads * head_dim * bits / 8`).
    ///
    /// For `Bf16` and `F16`, this is identically `num_kv_heads * head_dim * 2`.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        match self
            .dtype
            .packed_row_bytes(self.num_kv_heads, self.head_dim)
        {
            Some(bytes) => bytes,
            None => 0,
        }
    }

    /// Companion scale/metadata byte stride per token row (`0` for `Bf16`/`F16`/`F32`).
    #[must_use]
    pub const fn scale_row_bytes(&self) -> usize {
        match self.dtype.scale_row_bytes(self.num_kv_heads, self.head_dim) {
            Some(bytes) => bytes,
            None => 0,
        }
    }

    /// Validates all configuration bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on zero dimensions, unsupported `RotQ4`
    /// `head_dim`, or byte-size overflow.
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
        if self.dtype == KvDType::RotQ4 && !is_valid_kv_rot_head_dim(self.head_dim) {
            return Err(ModelKitError::InvalidConfig(format!(
                "KvDType::RotQ4 requires power-of-two head_dim in 16..=256, got {}",
                self.head_dim
            )));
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
            .dtype
            .packed_row_bytes(self.num_kv_heads, self.head_dim)
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("KV cache row byte size overflow".to_owned())
            })?;
        let _ = row_bytes.checked_mul(self.max_seq_len).ok_or_else(|| {
            ModelKitError::InvalidConfig("KV cache total size overflow".to_owned())
        })?;
        let scale_row_bytes = self
            .dtype
            .scale_row_bytes(self.num_kv_heads, self.head_dim)
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("KV cache scale row byte size overflow".to_owned())
            })?;
        let _ = scale_row_bytes
            .checked_mul(self.max_seq_len)
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("KV cache scale total size overflow".to_owned())
            })?;
        Ok(())
    }

    pub(crate) fn layer_rows_capacity(&self, layer: usize) -> Result<usize> {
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

/// Unified backend-generic KV cache supporting hybrid `Full` and `SlidingWindow` layers,
/// lossless (`Bf16`/`F16`/`F32`) and quantized (`Fp8E4m3`/`Int8`/`RotQ4`) storage with
/// pre-allocated fixed-address scale buffers, fixed-address [`DevicePosTable<B>`] for
/// zero-update CUDA Graph decode steps, $O(1)$ speculative rollback via [`Self::truncate`], and
/// isolated prefix caching via `snapshot`/`restore`.
pub struct UnifiedKvCache<B: Backend> {
    config: KvCacheConfig,
    layer_dtypes: Vec<KvDType>,
    k: Vec<B::Buffer>,
    v: Vec<B::Buffer>,
    k_scales: Vec<Option<B::Buffer>>,
    v_scales: Vec<Option<B::Buffer>>,
    layer_capacities: Vec<usize>,
    pos_table: DevicePosTable<B>,
    seq_len: usize,
    tokens: Vec<u32>,
    kv_storage_bytes: usize,
    memory_bytes: usize,
    revision: u64,
}

impl<B: Backend> fmt::Debug for UnifiedKvCache<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnifiedKvCache")
            .field("layers", &self.k.len())
            .field("dtype", &self.config.dtype)
            .field("seq_len", &self.seq_len)
            .field("max_seq_len", &self.config.max_seq_len)
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> UnifiedKvCache<B> {
    /// Allocates a zero-initialized [`UnifiedKvCache<B>`] and its integrated [`DevicePosTable<B>`].
    ///
    /// For `Bf16`/`F16`/`F32`, allocates zero companion scale buffers so memory layout and fast
    /// paths stay 100% identical. For `Fp8E4m3`/`Int8`/`RotQ4`, pre-allocates fixed-address
    /// `k_scales`/`v_scales` device buffers up front for CUDA Graph capture/replay compatibility.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid geometry or [`ModelKitError::Backend`]
    /// on allocation failure.
    pub fn new(dev: &B, config: KvCacheConfig) -> Result<Self> {
        let layer_dtypes = vec![config.dtype; config.num_layers()];
        Self::new_with_layer_dtypes(dev, config, layer_dtypes)
    }

    /// Allocates a [`UnifiedKvCache<B>`] with explicit per-layer [`KvDType`] precision (enabling
    /// mixed-precision outlier-layer protection such as lossless `Bf16` boundary layers paired
    /// with `Fp8E4m3` / `RotQ4` / `Int8` interior layers).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidConfig`] on invalid geometry or dtype length mismatch, or
    /// [`ModelKitError::Backend`] on allocation failure.
    pub fn new_with_layer_dtypes(
        dev: &B,
        config: KvCacheConfig,
        layer_dtypes: Vec<KvDType>,
    ) -> Result<Self> {
        config.validate()?;
        let num_layers = config.num_layers();
        if layer_dtypes.len() != num_layers {
            return Err(ModelKitError::InvalidConfig(format!(
                "layer_dtypes length ({}) must equal num_layers ({num_layers})",
                layer_dtypes.len()
            )));
        }

        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        let mut k_scales = Vec::with_capacity(num_layers);
        let mut v_scales = Vec::with_capacity(num_layers);
        let mut layer_capacities = Vec::with_capacity(num_layers);
        let mut kv_storage_bytes = 0_usize;

        for (l, &ldtype) in layer_dtypes.iter().enumerate() {
            if ldtype == KvDType::RotQ4 && !is_valid_kv_rot_head_dim(config.head_dim) {
                return Err(ModelKitError::InvalidConfig(format!(
                    "layer {l} KvDType::RotQ4 requires power-of-two head_dim in 16..=256, got {}",
                    config.head_dim
                )));
            }
            let row_bytes = ldtype
                .packed_row_bytes(config.num_kv_heads, config.head_dim)
                .ok_or_else(|| {
                    ModelKitError::InvalidConfig("KV cache row byte size overflow".to_owned())
                })?;
            let scale_row_bytes = ldtype
                .scale_row_bytes(config.num_kv_heads, config.head_dim)
                .ok_or_else(|| {
                    ModelKitError::InvalidConfig("KV cache scale row byte size overflow".to_owned())
                })?;
            let cap = config.layer_rows_capacity(l)?;
            let bytes = cap
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelKitError::InvalidConfig("KV buffer size overflow".to_owned()))?
                .max(64);
            let kb = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
            let vb = dev.alloc_zeroed_buffer(bytes, Placement::Device)?;
            kv_storage_bytes = kv_storage_bytes
                .saturating_add(kb.len_bytes())
                .saturating_add(vb.len_bytes());
            k.push(kb);
            v.push(vb);

            if ldtype.is_quantized() {
                let s_bytes = cap
                    .checked_mul(scale_row_bytes)
                    .ok_or_else(|| {
                        ModelKitError::InvalidConfig("KV scale buffer size overflow".to_owned())
                    })?
                    .max(64);
                let ksb = dev.alloc_zeroed_buffer(s_bytes, Placement::Device)?;
                let vsb = dev.alloc_zeroed_buffer(s_bytes, Placement::Device)?;
                kv_storage_bytes = kv_storage_bytes
                    .saturating_add(ksb.len_bytes())
                    .saturating_add(vsb.len_bytes());
                k_scales.push(Some(ksb));
                v_scales.push(Some(vsb));
            } else {
                k_scales.push(None);
                v_scales.push(None);
            }
            layer_capacities.push(cap);
        }

        let pos_table = DevicePosTable::new(dev, config.max_batch)?;
        let memory_bytes = kv_storage_bytes.saturating_add(pos_table.memory_bytes());

        Ok(Self {
            config,
            layer_dtypes,
            k,
            v,
            k_scales,
            v_scales,
            layer_capacities,
            pos_table,
            seq_len: 0,
            tokens: Vec::new(),
            kv_storage_bytes,
            memory_bytes,
            revision: 0,
        })
    }

    /// Per-layer storage precision slice (`len == num_layers()`).
    #[must_use]
    pub fn layer_dtypes(&self) -> &[KvDType] {
        &self.layer_dtypes
    }

    /// Storage precision of `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_dtype(&self, layer: usize) -> Result<KvDType> {
        self.layer_dtypes.get(layer).copied().ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.k.len()
            ))
        })
    }

    /// Returns `true` if any layer uses `dtype`.
    #[must_use]
    pub fn has_dtype(&self, dtype: KvDType) -> bool {
        self.layer_dtypes.contains(&dtype)
    }

    /// Returns `true` if any layer uses a quantized storage precision.
    #[must_use]
    pub fn has_quantized_layers(&self) -> bool {
        self.layer_dtypes.iter().any(|d| d.is_quantized())
    }

    /// Monotonic revision bumped on every mutation (`clear`, `truncate`, `restore`, host writes).
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn layer_row_bytes(&self, layer: usize) -> Result<usize> {
        let dt = self.layer_dtype(layer)?;
        dt.packed_row_bytes(self.config.num_kv_heads, self.config.head_dim)
            .ok_or_else(|| ModelKitError::InvalidConfig("KV row byte size overflow".to_owned()))
    }

    pub(crate) fn layer_scale_row_bytes(&self, layer: usize) -> Result<usize> {
        let dt = self.layer_dtype(layer)?;
        dt.scale_row_bytes(self.config.num_kv_heads, self.config.head_dim)
            .ok_or_else(|| {
                ModelKitError::InvalidConfig("KV scale row byte size overflow".to_owned())
            })
    }

    pub(crate) fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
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

    /// Total device memory bytes allocated for K/V tensors, quantized scales, and position table.
    #[must_use]
    pub const fn memory_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Alias for [`Self::memory_bytes`] returning total allocated device bytes (K/V payloads +
    /// quantized scales + [`DevicePosTable`]).
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.memory_bytes
    }

    /// Total device bytes allocated strictly for K/V payloads and companion scales (excluding the
    /// fixed-address [`DevicePosTable`]).
    #[must_use]
    pub const fn kv_storage_bytes(&self) -> usize {
        self.kv_storage_bytes
    }

    /// Equivalent K/V payload byte footprint for an identical [`KvDType::Bf16`] cache.
    #[must_use]
    pub fn bf16_equivalent_bytes(&self) -> usize {
        let bf16_row = self.config.row_elements().saturating_mul(2);
        self.layer_capacities.iter().fold(0_usize, |acc, &cap| {
            let per_tensor = cap.saturating_mul(bf16_row).max(64);
            acc.saturating_add(per_tensor.saturating_mul(2))
        })
    }

    /// Realized K/V VRAM compression ratio relative to [`KvDType::Bf16`] (`bf16_bytes /
    /// kv_storage_bytes`, including companion scale buffers).
    ///
    /// Returns `1.0` for `Bf16`/`F16`, `0.5` for `F32`, `~1.94x` for `Fp8E4m3`/`Int8` at
    /// `head_dim = 128`, and `~3.2x` for `RotQ4` at `head_dim = 128`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        if self.kv_storage_bytes == 0 {
            return 1.0;
        }
        self.bf16_equivalent_bytes() as f64 / self.kv_storage_bytes as f64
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

    /// Borrows the companion key scale/metadata buffer for `layer` (`None` for unquantized
    /// `Bf16`/`F16`/`F32`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_k_scales(&self, layer: usize) -> Result<Option<&B::Buffer>> {
        self.k_scales.get(layer).map(Option::as_ref).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.k.len()
            ))
        })
    }

    /// Borrows the companion value scale/metadata buffer for `layer` (`None` for unquantized
    /// `Bf16`/`F16`/`F32`).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_v_scales(&self, layer: usize) -> Result<Option<&B::Buffer>> {
        self.v_scales.get(layer).map(Option::as_ref).ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "layer index {layer} out of bounds (layers={})",
                self.v.len()
            ))
        })
    }

    /// Mutably borrows the companion key scale/metadata buffer for `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_k_scales_mut(&mut self, layer: usize) -> Result<Option<&mut B::Buffer>> {
        let len = self.k.len();
        self.k_scales
            .get_mut(layer)
            .map(Option::as_mut)
            .ok_or_else(|| {
                ModelKitError::InvalidInput(format!(
                    "layer index {layer} out of bounds (layers={len})"
                ))
            })
    }

    /// Mutably borrows the companion value scale/metadata buffer for `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `layer` is out of bounds.
    pub fn layer_v_scales_mut(&mut self, layer: usize) -> Result<Option<&mut B::Buffer>> {
        let len = self.v.len();
        self.v_scales
            .get_mut(layer)
            .map(Option::as_mut)
            .ok_or_else(|| {
                ModelKitError::InvalidInput(format!(
                    "layer index {layer} out of bounds (layers={len})"
                ))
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
    /// [`DevicePosTable<B>`] without copying or reallocating any KV or scale buffers.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`] if `new_len > self.seq_len`, or
    /// [`ModelKitError::SnapshotMismatch`] if a `SlidingWindow` layer has already wrapped past
    /// its ring capacity and `0 < new_len < self.seq_len`.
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
        self.bump_revision();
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
        self.bump_revision();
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
        let row_bytes = self.layer_row_bytes(layer)?;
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
        self.bump_revision();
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
        let row_bytes = self.layer_row_bytes(layer)?;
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
}
