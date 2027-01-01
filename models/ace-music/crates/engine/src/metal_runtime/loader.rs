//! Direct-`pread` `.safetensors` loader targeting unified-memory [`MetalBuffer`] allocations
//! via [`tensa_core::SafetensorsRepo`], plus group-32 INT8/INT4 linear quantization
//! (`clade:RFC-109`, `clade:DES-438`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use serde::Serialize;
use tensa_core::{SafetensorsRepo, ShardTensorMeta};

pub use crate::metal_runtime::quant_pack::{
    QUANT_GROUP_SIZE, quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
};
use crate::{
    core::WeightPrecision,
    metal_runtime::{
        MetalError, MetalResult,
        context::{MetalBuffer, MetalContext, MetalResidencySet},
        quant_cache::QuantCache,
        quant_pack::{
            bytes_to_bf16_vec, quantize_bf16_to_int4_g32_cached, quantize_bf16_to_int8_g32_cached,
            with_bias,
        },
    },
};

/// Metadata for a tensor stored inside one of the opened `.safetensors` files.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype tag (e.g. `"BF16"`, `"F16"`, `"F32"`, `"I32"`, `"U8"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Raw byte length of the tensor payload.
    pub byte_len: usize,
}

impl From<&ShardTensorMeta> for TensorInfo {
    fn from(meta: &ShardTensorMeta) -> Self {
        Self {
            dtype: meta.dtype_str().to_owned(),
            shape: meta.shape.clone(),
            byte_len: meta.len_bytes,
        }
    }
}

/// High-level summary of an opened `.safetensors` checkpoint.
#[derive(Debug, Clone, Serialize)]
pub struct CheckpointSummary {
    /// Total tensor count (excluding `__metadata__`).
    pub total_tensors: usize,
    /// Total tensor payload size in bytes.
    pub total_bytes: u64,
    /// Breakdown of `(dtype -> (tensor_count, total_bytes))`.
    pub dtype_breakdown: BTreeMap<String, (usize, u64)>,
    /// Top-level `__metadata__` keys present in the header.
    pub metadata_keys: Vec<String>,
}

/// Loaded GPU linear layer weight supporting dense BF16, group-32 symmetric INT8, and group-32
/// affine INT4.
#[derive(Debug)]
#[non_exhaustive]
pub enum LinearWeight {
    /// Unquantized BF16 weight `[out_features, in_features]` + optional BF16 bias `[out_features]`.
    Bf16 {
        /// Weight matrix `[N, K]` in BF16.
        weight: MetalBuffer,
        /// Optional bias `[N]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features (`K`).
        in_features: usize,
        /// Output features (`N`).
        out_features: usize,
    },
    /// Group-32 affine 8-bit weight `[N, K]` (`u8` in `0..=255`) + BF16 `scales[N, K/32]` +
    /// `q_biases[N, K/32]` (`w = q * scale + q_bias`, executed via `tensa-ops` `SharedBf16Ops`).
    Int8G32 {
        /// Unsigned 8-bit quantized weight matrix `[N, K]`.
        weight: MetalBuffer,
        /// Per-group BF16 scales `[N, K/32]`.
        scales: MetalBuffer,
        /// Per-group BF16 affine offsets `[N, K/32]`.
        q_biases: MetalBuffer,
        /// Optional bias `[N]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features (`K`, multiple of 32).
        in_features: usize,
        /// Output features (`N`).
        out_features: usize,
    },
    /// Group-32 affine INT4 weight: `packed[N, K/8]: u32` (8 unsigned nibbles LSB-first),
    /// `scales[N, K/32]: bf16`, `q_biases[N, K/32]: bf16` (`w = q * scale + q_bias`).
    Int4G32 {
        /// Packed 4-bit weights `[N, K/8]` in `u32`.
        packed: MetalBuffer,
        /// Per-group BF16 scales `[N, K/32]`.
        scales: MetalBuffer,
        /// Per-group BF16 affine offsets `[N, K/32]`.
        q_biases: MetalBuffer,
        /// Optional bias `[N]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features (`K`, multiple of 32).
        in_features: usize,
        /// Output features (`N`).
        out_features: usize,
    },
}

impl LinearWeight {
    /// Input feature dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. }
            | Self::Int8G32 { in_features, .. }
            | Self::Int4G32 { in_features, .. } => *in_features,
        }
    }

    /// Output feature dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. }
            | Self::Int8G32 { out_features, .. }
            | Self::Int4G32 { out_features, .. } => *out_features,
        }
    }

    /// Total GPU bytes occupied by this linear layer.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        let bias_bytes =
            |bias: &Option<MetalBuffer>| bias.as_ref().map_or(0, MetalBuffer::byte_len);
        match self {
            Self::Bf16 { weight, bias, .. } => weight.byte_len() + bias_bytes(bias),
            Self::Int8G32 {
                weight,
                scales,
                q_biases,
                bias,
                ..
            } => weight.byte_len() + scales.byte_len() + q_biases.byte_len() + bias_bytes(bias),
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
                bias,
                ..
            } => packed.byte_len() + scales.byte_len() + q_biases.byte_len() + bias_bytes(bias),
        }
    }

    /// Registers all GPU buffers belonging to this linear layer into a [`MetalResidencySet`].
    pub fn add_to_residency(&self, residency: &mut MetalResidencySet) {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                residency.add_buffer(weight);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
            Self::Int8G32 {
                weight,
                scales,
                q_biases,
                bias,
                ..
            } => {
                residency.add_buffer(weight);
                residency.add_buffer(scales);
                residency.add_buffer(q_biases);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
                bias,
                ..
            } => {
                residency.add_buffer(packed);
                residency.add_buffer(scales);
                residency.add_buffer(q_biases);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
        }
    }
}

/// Direct-`pread` reader over one or more `.safetensors` shard files backed by
/// [`tensa_core::SafetensorsRepo`].
#[derive(Debug)]
pub struct SafetensorsReader {
    repo: SafetensorsRepo,
    quant_cache: Option<QuantCache>,
}

impl SafetensorsReader {
    /// Opens a single `.safetensors` file and parses its header index.
    ///
    /// # Errors
    /// Returns [`MetalError::Io`] or [`MetalError::Safetensors`].
    pub fn open(path: &Path) -> MetalResult<Self> {
        let repo = SafetensorsRepo::open_file(path)?;
        Ok(Self {
            repo,
            quant_cache: None,
        })
    }

    /// Opens a single `.safetensors` file with an attached on-disk pre-quantized weight cache
    /// keyed by `(canonical_path, size, mtime, cache_tag)`.
    ///
    /// # Errors
    /// Returns [`MetalError::Io`] or [`MetalError::Safetensors`].
    pub fn open_with_quant_cache(path: &Path, cache_tag: &str) -> MetalResult<Self> {
        let mut reader = Self::open(path)?;
        reader.quant_cache = QuantCache::open_for_source(path, cache_tag);
        Ok(reader)
    }

    /// Commits any newly quantized weights staged during loading into the on-disk cache.
    pub fn commit_quant_cache(&self) {
        if let Some(ref cache) = self.quant_cache {
            cache.commit();
        }
    }

    /// Opens one or more `.safetensors` shard files and builds a unified tensor index.
    ///
    /// # Errors
    /// Returns [`MetalError::Io`] or [`MetalError::Safetensors`].
    pub fn open_sharded(paths: &[PathBuf]) -> MetalResult<Self> {
        let repo = SafetensorsRepo::open_files(paths)?;
        Ok(Self {
            repo,
            quant_cache: None,
        })
    }

    /// Returns `true` if `weight_name` is an MLX pre-quantized 4-bit weight (`U32` packed +
    /// sibling `.scales` and `.biases` tensors).
    #[must_use]
    pub fn is_mlx_int4(&self, weight_name: &str) -> bool {
        let Some(meta) = self.repo.meta(weight_name) else {
            return false;
        };
        if meta.dtype_str() != "U32" || meta.shape.len() != 2 {
            return false;
        }
        let Some(prefix) = weight_name.strip_suffix(".weight") else {
            return false;
        };
        self.contains(&format!("{prefix}.scales")) && self.contains(&format!("{prefix}.biases"))
    }

    fn require_meta(&self, name: &str) -> MetalResult<&ShardTensorMeta> {
        self.repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))
    }

    fn load_mlx_meta_as_g32(
        &self,
        ctx: &MetalContext,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> MetalResult<MetalBuffer> {
        let meta = self.require_meta(name)?;
        let &[rows, cols] = meta.shape.as_slice() else {
            return Err(MetalError::Shape(format!(
                "expected 2D MLX quant meta '{name}', got {:?}",
                meta.shape
            )));
        };
        if rows != out_features {
            return Err(MetalError::Shape(format!(
                "MLX quant meta '{name}' rows {rows} != {out_features}"
            )));
        }
        let g32_cols = in_features / QUANT_GROUP_SIZE;
        if cols == g32_cols && meta.dtype_str() == "BF16" {
            return self.load_buffer(ctx, name);
        }
        let raw_bf16: Vec<bf16> = if meta.dtype_str() == "BF16" {
            bytes_to_bf16_vec(&self.read_raw_bytes(name)?)?
        } else {
            self.load_f32_vec(name)?
                .into_iter()
                .map(bf16::from_f32)
                .collect()
        };
        if cols == g32_cols {
            return Ok(ctx.buffer_from_slice(&raw_bf16)?);
        }
        if cols.saturating_mul(2) == g32_cols {
            let mut expanded = Vec::with_capacity(out_features.saturating_mul(g32_cols));
            for &v in &raw_bf16 {
                expanded.push(v);
                expanded.push(v);
            }
            return Ok(ctx.buffer_from_slice(&expanded)?);
        }
        Err(MetalError::Shape(format!(
            "unsupported MLX quant group cols {cols} for in_features={in_features} on '{name}'"
        )))
    }

    fn load_mlx_int4_linear(
        &self,
        ctx: &MetalContext,
        weight_name: &str,
        bias: Option<MetalBuffer>,
    ) -> MetalResult<LinearWeight> {
        let meta = self.require_meta(weight_name)?;
        let &[out_features, packed_cols] = meta.shape.as_slice() else {
            return Err(MetalError::Shape(format!(
                "expected 2D U32 weight '{weight_name}', got {:?}",
                meta.shape
            )));
        };
        let in_features = packed_cols.saturating_mul(8);
        let prefix = weight_name
            .strip_suffix(".weight")
            .ok_or_else(|| MetalError::Safetensors(format!("expected .weight: '{weight_name}'")))?;
        let packed = self.load_buffer(ctx, weight_name)?;
        let scales =
            self.load_mlx_meta_as_g32(ctx, &format!("{prefix}.scales"), out_features, in_features)?;
        let q_biases =
            self.load_mlx_meta_as_g32(ctx, &format!("{prefix}.biases"), out_features, in_features)?;
        Ok(LinearWeight::Int4G32 {
            packed,
            scales,
            q_biases,
            bias,
            in_features,
            out_features,
        })
    }

    fn load_stacked_mlx_int4_linear(
        &self,
        ctx: &MetalContext,
        first_weight: &str,
        second_weight: &str,
    ) -> MetalResult<LinearWeight> {
        let meta_a = self.require_meta(first_weight)?;
        let meta_b = self.require_meta(second_weight)?;
        let (&[out_a, cols_a], &[out_b, cols_b]) =
            (meta_a.shape.as_slice(), meta_b.shape.as_slice())
        else {
            return Err(MetalError::Shape(format!(
                "expected 2D U32 weights for '{first_weight}'/'{second_weight}'"
            )));
        };
        if cols_a != cols_b {
            return Err(MetalError::Shape(format!(
                "cannot stack MLX INT4 '{first_weight}' (cols={cols_a}) with '{second_weight}' \
                 (cols={cols_b})"
            )));
        }
        let in_features = cols_a.saturating_mul(8);
        let out_features = out_a.saturating_add(out_b);
        let total_packed_bytes = meta_a.len_bytes.saturating_add(meta_b.len_bytes);
        let mut packed = ctx.alloc_buffer(total_packed_bytes)?;
        if total_packed_bytes > 0 {
            let dst = packed.as_mut_bytes()?;
            let (dst_a, rest) = dst.split_at_mut(meta_a.len_bytes);
            let dst_b = rest.get_mut(..meta_b.len_bytes).ok_or_else(|| {
                MetalError::Shape("stacked MLX packed buffer shorter than payload".to_owned())
            })?;
            self.repo.read_into(first_weight, dst_a)?;
            self.repo.read_into(second_weight, dst_b)?;
        }
        let pre_a = first_weight.strip_suffix(".weight").ok_or_else(|| {
            MetalError::Safetensors(format!("expected .weight: '{first_weight}'"))
        })?;
        let pre_b = second_weight.strip_suffix(".weight").ok_or_else(|| {
            MetalError::Safetensors(format!("expected .weight: '{second_weight}'"))
        })?;
        let stack_meta = |suffix: &str| -> MetalResult<MetalBuffer> {
            let buf_a =
                self.load_mlx_meta_as_g32(ctx, &format!("{pre_a}.{suffix}"), out_a, in_features)?;
            let buf_b =
                self.load_mlx_meta_as_g32(ctx, &format!("{pre_b}.{suffix}"), out_b, in_features)?;
            let mut combined = ctx.alloc_buffer(buf_a.byte_len() + buf_b.byte_len())?;
            let bytes_a = buf_a.read_vec::<u8>(0, buf_a.byte_len())?;
            let bytes_b = buf_b.read_vec::<u8>(0, buf_b.byte_len())?;
            combined.write_bytes(0, &bytes_a)?;
            combined.write_bytes(bytes_a.len(), &bytes_b)?;
            Ok(combined)
        };
        Ok(LinearWeight::Int4G32 {
            packed,
            scales: stack_meta("scales")?,
            q_biases: stack_meta("biases")?,
            bias: None,
            in_features,
            out_features,
        })
    }

    /// Returns metadata for tensor `name`, if present.
    #[must_use]
    pub fn info(&self, name: &str) -> Option<TensorInfo> {
        self.repo.meta(name).map(TensorInfo::from)
    }

    /// Whether tensor `name` exists in the checkpoint.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.repo.contains(name)
    }

    /// Produces a summary of tensor counts, dtypes, and payload sizes.
    #[must_use]
    pub fn summary(&self) -> CheckpointSummary {
        let mut dtype_breakdown: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut total_bytes = 0u64;
        for name in self.repo.tensor_names() {
            let Some(meta) = self.repo.meta(name) else {
                continue;
            };
            let b = u64::try_from(meta.len_bytes).unwrap_or(u64::MAX);
            total_bytes = total_bytes.saturating_add(b);
            let entry = dtype_breakdown
                .entry(meta.dtype_str().to_owned())
                .or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(b);
        }
        let mut metadata_keys: Vec<String> = self.repo.metadata().keys().cloned().collect();
        metadata_keys.sort();
        CheckpointSummary {
            total_tensors: self.repo.len(),
            total_bytes,
            dtype_breakdown,
            metadata_keys,
        }
    }

    /// Directly `pread`s (or zero-copy maps on Apple Silicon) tensor `name` into a unified-memory
    /// [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if missing or [`MetalError::Io`] on read failure.
    pub fn load_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let (_, raw) = self.repo.load_buffer(ctx.backend(), name)?;
        Ok(MetalBuffer::from_inner(raw))
    }

    /// Reads raw bytes of tensor `name` into host memory (useful for small vectors or
    /// quantization).
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] or [`MetalError::Io`].
    pub fn read_raw_bytes(&self, name: &str) -> MetalResult<Vec<u8>> {
        let (_, bytes) = self.repo.read_vec(name)?;
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn quantize_cached_or_pack(
        &self,
        ctx: &MetalContext,
        precision: WeightPrecision,
        cache_key: &str,
        out_features: usize,
        in_features: usize,
        bias: Option<MetalBuffer>,
        load_bf16: impl FnOnce() -> MetalResult<Vec<bf16>>,
    ) -> MetalResult<LinearWeight> {
        if let Some(ref cache) = self.quant_cache {
            let hit = match precision {
                WeightPrecision::Int8 => {
                    cache.try_load_int8(ctx, cache_key, out_features, in_features, None)?
                }
                WeightPrecision::Int4 => {
                    cache.try_load_int4(ctx, cache_key, out_features, in_features, None)?
                }
                WeightPrecision::Bf16 => None,
            };
            if let Some(w) = hit {
                return Ok(with_bias(w, bias));
            }
        }
        let bf16_vals = load_bf16()?;
        match precision {
            WeightPrecision::Int8 => quantize_bf16_to_int8_g32_cached(
                ctx,
                &bf16_vals,
                out_features,
                in_features,
                bias,
                self.quant_cache.as_ref(),
                cache_key,
            ),
            WeightPrecision::Int4 => quantize_bf16_to_int4_g32_cached(
                ctx,
                &bf16_vals,
                out_features,
                in_features,
                bias,
                self.quant_cache.as_ref(),
                cache_key,
            ),
            WeightPrecision::Bf16 => Ok(LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&bf16_vals)?,
                bias,
                in_features,
                out_features,
            }),
        }
    }

    /// Loads a 2D BF16 linear layer `[out_features, in_features]` into [`LinearWeight`], applying
    /// on-load group-32 quantization when `precision` is [`WeightPrecision::Int8`] or
    /// [`WeightPrecision::Int4`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on shape, dtype, or I/O mismatch.
    pub fn load_bf16_linear(
        &self,
        ctx: &MetalContext,
        weight_name: &str,
        bias_name: Option<&str>,
        precision: WeightPrecision,
    ) -> MetalResult<LinearWeight> {
        let meta = self.require_meta(weight_name)?;
        if meta.dtype_str() != "BF16" {
            return Err(MetalError::Safetensors(format!(
                "expected BF16 for '{weight_name}', got '{}'",
                meta.dtype_str()
            )));
        }
        let &[out_features, in_features] = meta.shape.as_slice() else {
            return Err(MetalError::Shape(format!(
                "expected 2D matrix for '{weight_name}', got {:?}",
                meta.shape
            )));
        };

        let bias = match bias_name {
            Some(bname) if self.contains(bname) => {
                let bmeta = self.require_meta(bname)?;
                if bmeta.dtype_str() != "BF16" {
                    return Err(MetalError::Safetensors(format!(
                        "expected BF16 bias '{bname}', got '{}'",
                        bmeta.dtype_str()
                    )));
                }
                if bmeta.shape.as_slice() != [out_features] || bmeta.len_bytes != out_features * 2 {
                    return Err(MetalError::Shape(format!(
                        "bias '{bname}' shape {:?} ({}B) != [{out_features}] ({}B)",
                        bmeta.shape,
                        bmeta.len_bytes,
                        out_features * 2
                    )));
                }
                Some(self.load_buffer(ctx, bname)?)
            }
            _ => None,
        };

        if precision == WeightPrecision::Bf16 {
            let weight = self.load_buffer(ctx, weight_name)?;
            return Ok(LinearWeight::Bf16 {
                weight,
                bias,
                in_features,
                out_features,
            });
        }

        self.quantize_cached_or_pack(
            ctx,
            precision,
            weight_name,
            out_features,
            in_features,
            bias,
            || bytes_to_bf16_vec(&self.read_raw_bytes(weight_name)?),
        )
    }

    /// Loads and vertically stacks two 2D BF16 linear weights `[n_a, K]` and `[n_b, K]` into a
    /// single contiguous `[n_a + n_b, K]` [`LinearWeight`] (used to fuse `mlp_gate` + `mlp_up`
    /// into one GEMV/GEMM followed by `swiglu_split_bf16`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, dtype mismatch, or incompatible `in_features`.
    pub fn load_stacked_bf16_linear(
        &self,
        ctx: &MetalContext,
        first_weight: &str,
        second_weight: &str,
        precision: WeightPrecision,
    ) -> MetalResult<LinearWeight> {
        let meta_a = self.require_meta(first_weight)?;
        let meta_b = self.require_meta(second_weight)?;
        if meta_a.dtype_str() != "BF16" || meta_b.dtype_str() != "BF16" {
            return Err(MetalError::Safetensors(format!(
                "expected BF16 for '{first_weight}'/'{second_weight}', got '{}'/'{}'",
                meta_a.dtype_str(),
                meta_b.dtype_str()
            )));
        }
        let (&[out_a, in_a], &[out_b, in_b]) = (meta_a.shape.as_slice(), meta_b.shape.as_slice())
        else {
            return Err(MetalError::Shape(format!(
                "expected 2D matrices for '{first_weight}'/'{second_weight}', got {:?}/{:?}",
                meta_a.shape, meta_b.shape
            )));
        };
        if in_a != in_b {
            return Err(MetalError::Shape(format!(
                "cannot stack '{first_weight}' (K={in_a}) with '{second_weight}' (K={in_b})"
            )));
        }
        let out_features = out_a.saturating_add(out_b);
        let in_features = in_a;

        if precision == WeightPrecision::Bf16 {
            let total_bytes = meta_a.len_bytes.saturating_add(meta_b.len_bytes);
            let mut weight = ctx.alloc_buffer(total_bytes)?;
            if total_bytes > 0 {
                let dst = weight.as_mut_bytes()?;
                let (dst_a, rest) = dst.split_at_mut(meta_a.len_bytes);
                let dst_b = rest.get_mut(..meta_b.len_bytes).ok_or_else(|| {
                    MetalError::Shape("stacked weight buffer shorter than payload".to_owned())
                })?;
                self.repo.read_into(first_weight, dst_a)?;
                self.repo.read_into(second_weight, dst_b)?;
            }
            return Ok(LinearWeight::Bf16 {
                weight,
                bias: None,
                in_features,
                out_features,
            });
        }

        let cache_key = format!("{first_weight}+{second_weight}");
        self.quantize_cached_or_pack(
            ctx,
            precision,
            &cache_key,
            out_features,
            in_features,
            None,
            || {
                let mut raw = self.read_raw_bytes(first_weight)?;
                raw.extend_from_slice(&self.read_raw_bytes(second_weight)?);
                bytes_to_bf16_vec(&raw)
            },
        )
    }

    /// Loads and vertically stacks two 2D (or `[R, C, 1]`) linear weights of any float dtype
    /// (`BF16`, `F16`, `F32`) into a single `[n_a + n_b, K]` [`LinearWeight`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, shape mismatch, or I/O failure.
    pub fn load_stacked_linear_flex(
        &self,
        ctx: &MetalContext,
        first_weight: &str,
        second_weight: &str,
        precision: WeightPrecision,
    ) -> MetalResult<LinearWeight> {
        let meta_a = self.require_meta(first_weight)?;
        let meta_b = self.require_meta(second_weight)?;
        if self.is_mlx_int4(first_weight) && self.is_mlx_int4(second_weight) {
            return self.load_stacked_mlx_int4_linear(ctx, first_weight, second_weight);
        }
        if meta_a.dtype_str() == "BF16"
            && meta_b.dtype_str() == "BF16"
            && meta_a.shape.len() == 2
            && meta_b.shape.len() == 2
        {
            return self.load_stacked_bf16_linear(ctx, first_weight, second_weight, precision);
        }
        let (&(out_a, in_a), &(out_b, in_b)) =
            match (meta_a.shape.as_slice(), meta_b.shape.as_slice()) {
                (&[ra, ca] | &[ra, ca, 1], &[rb, cb] | &[rb, cb, 1]) => (&(ra, ca), &(rb, cb)),
                _ => {
                    return Err(MetalError::Shape(format!(
                        "expected 2D or [R, C, 1] tensors for '{first_weight}'/'{second_weight}', \
                         got {:?}/{:?}",
                        meta_a.shape, meta_b.shape
                    )));
                }
            };
        if in_a != in_b {
            return Err(MetalError::Shape(format!(
                "cannot stack '{first_weight}' (K={in_a}) with '{second_weight}' (K={in_b})"
            )));
        }
        let out_features = out_a.saturating_add(out_b);
        let in_features = in_a;
        let mut vals_f32 = self.load_f32_vec(first_weight)?;
        vals_f32.extend(self.load_f32_vec(second_weight)?);
        let bf16_vals: Vec<bf16> = vals_f32.into_iter().map(bf16::from_f32).collect();
        match precision {
            WeightPrecision::Bf16 => Ok(LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&bf16_vals)?,
                bias: None,
                in_features,
                out_features,
            }),
            WeightPrecision::Int8 => {
                quantize_bf16_to_int8_g32(ctx, &bf16_vals, out_features, in_features, None)
            }
            WeightPrecision::Int4 => {
                quantize_bf16_to_int4_g32(ctx, &bf16_vals, out_features, in_features, None)
            }
        }
    }

    /// Reads tensor `name` into a host `Vec<f32>`, converting from `F32`, `BF16`, `F16`, or
    /// `F8_E4M3`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the tensor is missing or has an unsupported float dtype.
    pub fn load_f32_vec(&self, name: &str) -> MetalResult<Vec<f32>> {
        Ok(self.repo.load_f32_vec(name)?)
    }

    /// Loads tensor `name` into a unified-memory `f32` [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, unsupported dtype, or allocation failure.
    pub fn load_f32_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let meta = self.require_meta(name)?;
        if meta.dtype_str() == "F32" {
            return self.load_buffer(ctx, name);
        }
        let raw = self.repo.load_f32_buffer(ctx.backend(), name)?;
        Ok(MetalBuffer::from_inner(raw))
    }

    /// Loads tensor `name` into a unified-memory `bf16` [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, unsupported dtype, or allocation failure.
    pub fn load_bf16_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let raw = self.repo.load_bf16_converting(ctx.backend(), name)?;
        Ok(MetalBuffer::from_inner(raw))
    }

    /// Loads tensor `name` into a unified-memory `f16` [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, unsupported dtype, or allocation failure.
    pub fn load_f16_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let meta = self.require_meta(name)?;
        if meta.dtype_str() == "F16" {
            return self.load_buffer(ctx, name);
        }
        let vals: Vec<f16> = self
            .load_f32_vec(name)?
            .into_iter()
            .map(f16::from_f32)
            .collect();
        Ok(ctx.buffer_from_slice(&vals)?)
    }

    /// Loads a 2D `[out, in]` or 1x1-conv `[out, in, 1]` (or transposed `[in, out, 1]`) linear
    /// weight into [`LinearWeight`], supporting `BF16`, `F16`, or `F32` source tensors and optional
    /// group-32 INT8/INT4 quantization.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, shape mismatch, or I/O failure.
    pub fn load_linear_flex(
        &self,
        ctx: &MetalContext,
        weight_name: &str,
        bias_name: Option<&str>,
        transpose_2d: bool,
        precision: WeightPrecision,
    ) -> MetalResult<LinearWeight> {
        let meta = self.require_meta(weight_name)?;
        let (raw_rows, raw_cols) = match meta.shape.as_slice() {
            &[r, c] | &[r, c, 1] => (r, c),
            other => {
                return Err(MetalError::Shape(format!(
                    "expected 2D or [R, C, 1] tensor for '{weight_name}', got {other:?}"
                )));
            }
        };
        let (out_features, in_features) = if transpose_2d {
            (raw_cols, raw_rows)
        } else {
            (raw_rows, raw_cols)
        };

        // Fast path: pre-quantized MLX INT4 or non-transposed BF16 2D matrix.
        if !transpose_2d && self.is_mlx_int4(weight_name) {
            let bias = match bias_name {
                Some(bname) if self.contains(bname) => Some(self.load_bf16_buffer(ctx, bname)?),
                _ => None,
            };
            return self.load_mlx_int4_linear(ctx, weight_name, bias);
        }
        if !transpose_2d && meta.dtype_str() == "BF16" && meta.shape.len() == 2 {
            return self.load_bf16_linear(ctx, weight_name, bias_name, precision);
        }

        let bias = match bias_name {
            Some(bname) if self.contains(bname) => {
                let bmeta = self.require_meta(bname)?;
                if bmeta.shape.as_slice() != [out_features] {
                    return Err(MetalError::Shape(format!(
                        "bias '{bname}' shape {:?} != [{out_features}]",
                        bmeta.shape
                    )));
                }
                Some(self.load_bf16_buffer(ctx, bname)?)
            }
            _ => None,
        };

        let vals_f32 = self.load_f32_vec(weight_name)?;
        let mut bf16_vals = Vec::with_capacity(out_features.saturating_mul(in_features));
        if transpose_2d {
            for r in 0..out_features {
                for c in 0..in_features {
                    let v = vals_f32
                        .get(c.saturating_mul(out_features).saturating_add(r))
                        .copied()
                        .unwrap_or(0.0);
                    bf16_vals.push(bf16::from_f32(v));
                }
            }
        } else {
            bf16_vals.extend(vals_f32.into_iter().map(bf16::from_f32));
        }

        if precision == WeightPrecision::Bf16 {
            return Ok(LinearWeight::Bf16 {
                weight: ctx.buffer_from_slice(&bf16_vals)?,
                bias,
                in_features,
                out_features,
            });
        }
        self.quantize_cached_or_pack(
            ctx,
            precision,
            weight_name,
            out_features,
            in_features,
            bias,
            || Ok(bf16_vals),
        )
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use std::io::Write as _;

    use tempfile::NamedTempFile;

    use super::*;

    fn write_test_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Option<NamedTempFile> {
        let mut header_obj = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header_obj.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_obj).ok()?;
        let mut f = NamedTempFile::new().ok()?;
        let len_u64 = u64::try_from(header_bytes.len()).ok()?;
        f.write_all(&len_u64.to_le_bytes()).ok()?;
        f.write_all(&header_bytes).ok()?;
        f.write_all(&payload).ok()?;
        f.flush().ok()?;
        Some(f)
    }

    #[test]
    fn test_should_pread_bf16_and_quantize_on_load() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let rows = 4usize;
            let cols = 64usize;
            let vals: Vec<bf16> = (0..rows * cols)
                .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.125))
                .collect();
            let raw_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

            let file = write_test_safetensors(&[("w.weight", "BF16", &[rows, cols], &raw_bytes)]);
            assert!(file.is_some());
            if let Some(file) = file {
                let reader = SafetensorsReader::open(file.path());
                assert!(reader.is_ok());
                if let Ok(reader) = reader {
                    let summary = reader.summary();
                    assert_eq!(summary.total_tensors, 1);

                    let w_bf16 =
                        reader.load_bf16_linear(&ctx, "w.weight", None, WeightPrecision::Bf16);
                    assert!(w_bf16.is_ok());
                    let w_q8 =
                        reader.load_bf16_linear(&ctx, "w.weight", None, WeightPrecision::Int8);
                    assert!(w_q8.is_ok());
                    let w_q4 =
                        reader.load_bf16_linear(&ctx, "w.weight", None, WeightPrecision::Int4);
                    assert!(w_q4.is_ok());
                    if let (Ok(w_bf16), Ok(w_q8), Ok(w_q4)) = (w_bf16, w_q8, w_q4) {
                        assert!(w_q8.byte_len() < w_bf16.byte_len());
                        assert!(w_q4.byte_len() < w_q8.byte_len());
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_load_native_mlx_int4_group64_and_match_dequant_reference() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let rows = 8usize;
        let cols = 128usize; // 2 groups of 64 -> expanded to 4 groups of 32
        let packed_words: Vec<u32> = (0..rows * (cols / 8))
            .map(|i| {
                let mut w = 0u32;
                for n in 0..8 {
                    let q = ((i * 7 + n * 3) % 16) as u32;
                    w |= q << (n * 4);
                }
                w
            })
            .collect();
        let scales_g64: Vec<bf16> = (0..rows * (cols / 64))
            .map(|i| bf16::from_f32(0.05 + (i % 5) as f32 * 0.02))
            .collect();
        let biases_g64: Vec<bf16> = (0..rows * (cols / 64))
            .map(|i| bf16::from_f32(-0.4 + (i % 3) as f32 * 0.1))
            .collect();

        let p_bytes: Vec<u8> = packed_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = scales_g64.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = biases_g64.iter().flat_map(|v| v.to_le_bytes()).collect();

        let Some(file) = write_test_safetensors(&[
            ("proj.weight", "U32", &[rows, cols / 8], &p_bytes),
            ("proj.scales", "BF16", &[rows, cols / 64], &s_bytes),
            ("proj.biases", "BF16", &[rows, cols / 64], &b_bytes),
        ]) else {
            return;
        };
        let Ok(reader) = SafetensorsReader::open(file.path()) else {
            return;
        };
        assert!(reader.is_mlx_int4("proj.weight"));
        let lin = reader.load_linear_flex(&ctx, "proj.weight", None, false, WeightPrecision::Int4);
        assert!(matches!(lin, Ok(LinearWeight::Int4G32 { .. })));
        if let Ok(lin) = lin {
            let x_vals: Vec<bf16> = (0..cols)
                .map(|c| bf16::from_f32(((c % 11) as f32 - 5.0) * 0.1))
                .collect();
            let Ok(x_buf) = ctx.buffer_from_slice(&x_vals) else {
                return;
            };
            let Ok(y_buf) = ctx.alloc_buffer(rows * 2) else {
                return;
            };
            let Ok(batch) = ctx.begin_batch() else {
                return;
            };
            assert!(
                crate::metal_runtime::ops::encode_linear(
                    &ctx,
                    &batch,
                    x_buf.as_slice(),
                    &lin,
                    y_buf.as_slice(),
                    1,
                )
                .is_ok()
            );
            assert!(batch.commit_and_wait().is_ok());
            if let Ok(got) = y_buf.read_vec::<bf16>(0, rows) {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        let w_word = packed_words[r * (cols / 8) + c / 8];
                        let q = ((w_word >> ((c % 8) * 4)) & 0xF) as f32;
                        let g64 = c / 64;
                        let sc = scales_g64[r * (cols / 64) + g64].to_f32();
                        let qb = biases_g64[r * (cols / 64) + g64].to_f32();
                        acc += x_vals[c].to_f32() * (q * sc + qb);
                    }
                    let err = (got[r].to_f32() - acc).abs();
                    assert!(
                        err < 5e-2,
                        "MLX int4 row {r}: got={} expected={acc}",
                        got[r].to_f32()
                    );
                }
            }
        }
    }
}
