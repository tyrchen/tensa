//! Direct-`pread` safetensors loader (single-file, sharded, and LoRA adapters) backed by
//! [`tensa_core::SafetensorsRepo`] targeting unified-memory [`MetalBuffer`] allocations with zero
//! intermediate full-tensor copies.

use std::path::{Path, PathBuf};

use half::bf16;
use tensa_core::{SafetensorsRepo, ShardTensorMeta};

use crate::metal_runtime::{
    MetalError,
    context::{MetalBuffer, MetalContext, MetalResidencySet},
};

/// Metadata for a tensor stored in one of the opened `.safetensors` files.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype tag (e.g. `"BF16"`, `"F32"`, `"F16"`, `"U32"`, `"I32"`).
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

/// Direct-`pread` safetensors reader supporting single-file and multi-shard checkpoints via
/// [`tensa_core::SafetensorsRepo`].
#[derive(Debug)]
pub struct SafetensorsReader {
    repo: SafetensorsRepo,
}

impl SafetensorsReader {
    /// Opens one or more `.safetensors` shard files and parses their JSON headers.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any file cannot be opened or has a malformed header.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self, MetalError> {
        let repo = SafetensorsRepo::open_files(paths)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok(Self { repo })
    }

    /// Opens a single `.safetensors` file (e.g. a LoRA checkpoint).
    ///
    /// # Errors
    /// Returns [`MetalError`] if the file cannot be read or parsed.
    pub fn open_file(path: &Path) -> Result<Self, MetalError> {
        let repo =
            SafetensorsRepo::open_file(path).map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok(Self { repo })
    }

    /// Total number of tensors indexed across all shard files.
    #[must_use]
    pub fn len(&self) -> usize {
        self.repo.len()
    }

    /// Whether no tensors are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.repo.is_empty()
    }

    /// Returns whether tensor `name` exists.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.repo.contains(name)
    }

    /// Returns metadata for tensor `name` if present.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<TensorInfo> {
        self.repo.meta(name).map(TensorInfo::from)
    }

    /// Iterates over all tensor names.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.repo.tensor_names()
    }

    /// Reads raw bytes for tensor `name` into a newly allocated `Vec<u8>`.
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if `name` is missing, or [`MetalError::Io`] on read
    /// failure.
    pub fn read_raw_bytes(&self, name: &str) -> Result<(Vec<u8>, TensorInfo), MetalError> {
        let (meta, buf) = self
            .repo
            .read_vec(name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok((buf, TensorInfo::from(meta)))
    }

    /// Directly `pread`s (or zero-copy maps on Apple Silicon) tensor `name` into a unified-memory
    /// [`MetalBuffer`] without any extra host copy, registering it in `residency` when supplied.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, I/O error, or allocation failure.
    pub fn load_raw_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, TensorInfo), MetalError> {
        let (meta, raw) = self
            .repo
            .load_buffer(ctx.backend(), name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let buf = MetalBuffer::from_inner(raw);
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, TensorInfo::from(&meta)))
    }

    /// Loads tensor `name` into a `BF16` [`MetalBuffer`], converting from `F32`/`F16` if needed.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, unsupported dtype, I/O, or allocation error.
    pub fn load_bf16_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, Vec<usize>), MetalError> {
        let shape = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?
            .shape
            .clone();
        let raw = self
            .repo
            .load_bf16_converting(ctx.backend(), name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let buf = MetalBuffer::from_inner(raw);
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, shape))
    }

    /// Loads tensor `name` into an `F32` [`MetalBuffer`], converting from `BF16`/`F16` if needed.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, unsupported dtype, I/O, or allocation error.
    pub fn load_f32_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, Vec<usize>), MetalError> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        if meta.dtype_str() == "F32" {
            let (buf, info) = self.load_raw_buffer(name, ctx, residency)?;
            return Ok((buf, info.shape));
        }
        let shape = meta.shape.clone();
        let raw = self
            .repo
            .load_f32_buffer(ctx.backend(), name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let buf = MetalBuffer::from_inner(raw);
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, shape))
    }

    /// Loads tensor `name` as a host `Vec<f32>` (converting `BF16`/`F16` if necessary).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key or unsupported dtype.
    pub fn load_f32_vec(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), MetalError> {
        let shape = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?
            .shape
            .clone();
        let vals = self
            .repo
            .load_f32_vec(name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        Ok((vals, shape))
    }

    /// Reads tensor `name` into a destination BF16 byte slice (using direct `pread` when already
    /// `BF16`, or converting host-side from `F32`/`F16` without allocating a temporary GPU buffer).
    fn read_bf16_into(&self, name: &str, dst: &mut [u8]) -> Result<Vec<usize>, MetalError> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let shape = meta.shape.clone();
        if meta.dtype_str() == "BF16" {
            self.repo
                .read_into(name, dst)
                .map_err(|e| MetalError::Safetensors(e.to_string()))?;
            return Ok(shape);
        }
        let vals = self
            .repo
            .load_f32_vec(name)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let expected_bytes = vals.len() * 2;
        if dst.len() != expected_bytes {
            return Err(MetalError::Shape(format!(
                "'{name}' BF16 byte len {expected_bytes} != dst len {}",
                dst.len()
            )));
        }
        for (slot, v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(vals) {
            *slot = bf16::from_f32(v).to_le_bytes();
        }
        Ok(shape)
    }

    /// Loads tensor `name` as a host `Vec<i32>` (`I32` or `I64` safetensors dtype).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, unsupported dtype, or integer overflow.
    pub fn load_i32_vec(&self, name: &str) -> Result<(Vec<i32>, Vec<usize>), MetalError> {
        let (raw, info) = self.read_raw_bytes(name)?;
        let vals: Vec<i32> = match info.dtype.as_str() {
            "I32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' I32 payload length {} not divisible by 4",
                        raw.len()
                    )));
                }
                chunks.iter().map(|c| i32::from_le_bytes(*c)).collect()
            }
            "I64" => {
                let (chunks, rem) = raw.as_chunks::<8>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' I64 payload length {} not divisible by 8",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| {
                        let v = i64::from_le_bytes(*c);
                        i32::try_from(v).map_err(|_| {
                            MetalError::Safetensors(format!(
                                "tensor '{name}' I64 value {v} out of i32 range"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            other => {
                return Err(MetalError::Safetensors(format!(
                    "tensor '{name}' has unsupported dtype '{other}' for I32 vec load"
                )));
            }
        };
        Ok((vals, info.shape))
    }
}

/// Optional additive low-rank LoRA adapter (`x @ A^T @ B^T * scale`) stored in BF16 on GPU.
#[derive(Debug)]
pub struct LoraWeights {
    /// Down-projection weight `[rank, in_features]` in BF16.
    pub lora_a: MetalBuffer,
    /// Up-projection weight `[out_features, rank]` in BF16.
    pub lora_b: MetalBuffer,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
    /// Scaling factor (`alpha / rank`).
    pub scale: f32,
}

/// Storage format for a dense BF16 or MLX affine-quantized linear weight matrix `[out_dim,
/// in_dim]`.
#[derive(Debug)]
pub enum LinearWeight {
    /// Dense BF16 matrix `[out_dim, in_dim]` (row-major).
    Bf16 {
        /// Weight matrix `[out_dim, in_dim]` in BF16.
        weight: MetalBuffer,
        /// Optional bias `[out_dim]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features `K`.
        in_features: usize,
        /// Output features `N`.
        out_features: usize,
    },
    /// MLX affine-quantized weight matrix (`4`-bit or `8`-bit packed `U32`, BF16
    /// `scales`/`biases`).
    AffineQuantized {
        /// Packed `U32` weights `[out_dim, in_dim * bits / 32]` (viewed as `uchar*` in Metal).
        weight: MetalBuffer,
        /// Per-group BF16 scales `[out_dim, in_dim / group_size]`.
        scales: MetalBuffer,
        /// Per-group BF16 biases/zeros `[out_dim, in_dim / group_size]`.
        biases: MetalBuffer,
        /// Optional additive bias `[out_dim]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features `K`.
        in_features: usize,
        /// Output features `N`.
        out_features: usize,
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: usize,
        /// Bit width (`4` or `8`).
        bits: usize,
    },
}

struct MlxAffineTriplet {
    weight: MetalBuffer,
    scales: MetalBuffer,
    biases: MetalBuffer,
    group_size: usize,
    bits: usize,
}

#[allow(clippy::too_many_arguments)]
fn load_mlx_affine_triplet(
    reader: &SafetensorsReader,
    prefix: &str,
    expected_rows: usize,
    expected_cols: usize,
    default_group_size: Option<usize>,
    default_bits: Option<usize>,
    ctx: &MetalContext,
    mut residency: Option<&mut MetalResidencySet>,
) -> Result<MlxAffineTriplet, MetalError> {
    let weight_key = format!("{prefix}.weight");
    let scales_key = format!("{prefix}.scales");
    let biases_key = format!("{prefix}.biases");

    let (w_buf, w_info) = reader.load_raw_buffer(&weight_key, ctx, residency.as_deref_mut())?;
    let (s_buf, s_shape) = reader.load_bf16_buffer(&scales_key, ctx, residency.as_deref_mut())?;
    let (z_buf, z_shape) = reader.load_bf16_buffer(&biases_key, ctx, residency)?;
    if w_info.dtype != "U32" {
        return Err(MetalError::Shape(format!(
            "'{weight_key}' quantized weight must have dtype U32, got '{}'",
            w_info.dtype
        )));
    }
    if s_shape != z_shape {
        return Err(MetalError::Shape(format!(
            "'{prefix}' scales {s_shape:?} != biases {z_shape:?}"
        )));
    }
    if w_info.shape.len() != 2 || w_info.shape[0] != expected_rows {
        return Err(MetalError::Shape(format!(
            "'{weight_key}' expected rows={expected_rows}, got {:?}",
            w_info.shape
        )));
    }
    if s_shape.len() != 2 || s_shape[0] != expected_rows {
        return Err(MetalError::Shape(format!(
            "'{scales_key}' expected rows={expected_rows}, got {s_shape:?}"
        )));
    }
    let (group_size, bits) = infer_quant_params(
        &weight_key,
        &w_info.shape,
        &s_shape,
        expected_cols,
        default_group_size,
        default_bits,
    )?;
    Ok(MlxAffineTriplet {
        weight: w_buf,
        scales: s_buf,
        biases: z_buf,
        group_size,
        bits,
    })
}

impl LinearWeight {
    /// Input feature dimension `K`.
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. } | Self::AffineQuantized { in_features, .. } => {
                *in_features
            }
        }
    }

    /// Output feature dimension `N`.
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. } | Self::AffineQuantized { out_features, .. } => {
                *out_features
            }
        }
    }

    /// Loads a dense BF16 or MLX affine-quantized linear layer at `prefix` from `reader`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensors, shape mismatch, or unsupported quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        expect_bias: bool,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self, MetalError> {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let bias_key = format!("{prefix}.bias");

        let bias = if expect_bias || reader.contains(&bias_key) {
            let (b_buf, b_shape) =
                reader.load_bf16_buffer(&bias_key, ctx, residency.as_deref_mut())?;
            if b_shape != [out_features] {
                return Err(MetalError::Shape(format!(
                    "'{bias_key}' expected [{out_features}], got {b_shape:?}"
                )));
            }
            Some(b_buf)
        } else {
            None
        };

        if reader.contains(&scales_key) {
            let q = load_mlx_affine_triplet(
                reader,
                prefix,
                out_features,
                in_features,
                default_group_size,
                default_bits,
                ctx,
                residency,
            )?;
            Ok(Self::AffineQuantized {
                weight: q.weight,
                scales: q.scales,
                biases: q.biases,
                bias,
                in_features,
                out_features,
                group_size: q.group_size,
                bits: q.bits,
            })
        } else {
            let (w_buf, w_shape) = reader.load_bf16_buffer(&weight_key, ctx, residency)?;
            if w_shape != [out_features, in_features] {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' expected [{out_features}, {in_features}], got {w_shape:?}"
                )));
            }
            Ok(Self::Bf16 {
                weight: w_buf,
                bias,
                in_features,
                out_features,
            })
        }
    }

    /// Loads and row-concatenates multiple projections sharing `in_features` (such as Q+K+V or
    /// Gate+Up) into a single contiguous GPU [`LinearWeight`] with zero duplicate allocations.
    ///
    /// # Errors
    /// Returns [`MetalError`] if parts are empty, mismatched in quantization format/params, or
    /// fail to read from safetensors.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fused(
        reader: &SafetensorsReader,
        parts: &[(&str, usize)],
        in_features: usize,
        expect_bias: bool,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self, MetalError> {
        let first_prefix = parts
            .first()
            .ok_or_else(|| MetalError::Shape("load_fused requires >= 1 part".to_owned()))?
            .0;
        let total_out: usize = parts.iter().map(|(_, n)| *n).sum();
        let is_quant = reader.contains(&format!("{first_prefix}.scales"));
        let has_bias = expect_bias
            || parts
                .iter()
                .any(|(p, _)| reader.contains(&format!("{p}.bias")));

        let bias = if has_bias {
            let mut b_buf = ctx.alloc_buffer(total_out * 2)?;
            let mut byte_off = 0usize;
            for &(prefix, out_n) in parts {
                let b_key = format!("{prefix}.bias");
                let part_bytes = out_n * 2;
                if reader.contains(&b_key) {
                    let dst = &mut b_buf.as_mut_bytes()?[byte_off..byte_off + part_bytes];
                    let shape = reader.read_bf16_into(&b_key, dst)?;
                    if shape != [out_n] {
                        return Err(MetalError::Shape(format!(
                            "'{b_key}' expected [{out_n}], got {shape:?}"
                        )));
                    }
                } else {
                    b_buf.zero_range(byte_off, part_bytes)?;
                }
                byte_off += part_bytes;
            }
            if let Some(res) = residency.as_deref_mut() {
                res.add_buffer(&b_buf);
            }
            Some(b_buf)
        } else {
            None
        };

        if is_quant {
            let mut group_size = 0usize;
            let mut bits = 0usize;
            let mut w_total_bytes = 0usize;
            let mut s_total_bytes = 0usize;
            let mut meta_list = Vec::with_capacity(parts.len());

            for &(prefix, out_n) in parts {
                let w_key = format!("{prefix}.weight");
                let s_key = format!("{prefix}.scales");
                let z_key = format!("{prefix}.biases");
                let w_info = reader
                    .repo
                    .meta(&w_key)
                    .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{w_key}'")))?;
                let s_info = reader
                    .repo
                    .meta(&s_key)
                    .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{s_key}'")))?;
                if w_info.dtype_str() != "U32" {
                    return Err(MetalError::Shape(format!(
                        "'{w_key}' quantized weight must be U32, got '{}'",
                        w_info.dtype_str()
                    )));
                }
                if w_info.shape.len() != 2 || w_info.shape[0] != out_n {
                    return Err(MetalError::Shape(format!(
                        "'{w_key}' expected rows={out_n}, got {:?}",
                        w_info.shape
                    )));
                }
                let (gs, b) = infer_quant_params(
                    &w_key,
                    &w_info.shape,
                    &s_info.shape,
                    in_features,
                    default_group_size,
                    default_bits,
                )?;
                if group_size == 0 {
                    group_size = gs;
                    bits = b;
                } else if group_size != gs || bits != b {
                    return Err(MetalError::Shape(format!(
                        "mismatched quant params in load_fused at '{prefix}': ({gs},{b}) != \
                         ({group_size},{bits})"
                    )));
                }
                let s_bytes = out_n * (in_features / gs) * 2;
                w_total_bytes += w_info.len_bytes;
                s_total_bytes += s_bytes;
                meta_list.push((w_key, s_key, z_key, w_info.len_bytes, s_bytes));
            }

            let mut w_buf = ctx.alloc_buffer(w_total_bytes)?;
            let mut s_buf = ctx.alloc_buffer(s_total_bytes)?;
            let mut z_buf = ctx.alloc_buffer(s_total_bytes)?;
            let mut w_off = 0usize;
            let mut s_off = 0usize;

            for (w_key, s_key, z_key, w_bytes, s_bytes) in meta_list {
                reader
                    .repo
                    .read_into(&w_key, &mut w_buf.as_mut_bytes()?[w_off..w_off + w_bytes])
                    .map_err(|e| MetalError::Safetensors(e.to_string()))?;
                reader
                    .read_bf16_into(&s_key, &mut s_buf.as_mut_bytes()?[s_off..s_off + s_bytes])?;
                reader
                    .read_bf16_into(&z_key, &mut z_buf.as_mut_bytes()?[s_off..s_off + s_bytes])?;
                w_off += w_bytes;
                s_off += s_bytes;
            }
            if let Some(res) = residency {
                res.add_buffer(&w_buf);
                res.add_buffer(&s_buf);
                res.add_buffer(&z_buf);
            }
            Ok(Self::AffineQuantized {
                weight: w_buf,
                scales: s_buf,
                biases: z_buf,
                bias,
                in_features,
                out_features: total_out,
                group_size,
                bits,
            })
        } else {
            let total_bytes = total_out * in_features * 2;
            let mut w_buf = ctx.alloc_buffer(total_bytes)?;
            let mut byte_off = 0usize;
            for &(prefix, out_n) in parts {
                let w_key = format!("{prefix}.weight");
                let info = reader
                    .repo
                    .meta(&w_key)
                    .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{w_key}'")))?;
                if info.shape != [out_n, in_features] {
                    return Err(MetalError::Shape(format!(
                        "'{w_key}' expected [{out_n}, {in_features}], got {:?}",
                        info.shape
                    )));
                }
                let part_bytes = out_n * in_features * 2;
                reader.read_bf16_into(
                    &w_key,
                    &mut w_buf.as_mut_bytes()?[byte_off..byte_off + part_bytes],
                )?;
                byte_off += part_bytes;
            }
            if let Some(res) = residency {
                res.add_buffer(&w_buf);
            }
            Ok(Self::Bf16 {
                weight: w_buf,
                bias,
                in_features,
                out_features: total_out,
            })
        }
    }
}

/// Storage format for a dense BF16 or MLX affine-quantized token embedding table.
#[derive(Debug)]
pub enum EmbeddingWeight {
    /// Dense BF16 table `[vocab_size, embed_dim]`.
    Bf16 {
        /// Embedding weights `[vocab_size, embed_dim]` in BF16.
        weight: MetalBuffer,
        /// Vocabulary size.
        vocab_size: usize,
        /// Embedding dimension.
        embed_dim: usize,
    },
    /// MLX affine-quantized embedding table (`4`-bit or `8`-bit).
    AffineQuantized {
        /// Packed `U32` weights `[vocab_size, embed_dim * bits / 32]`.
        weight: MetalBuffer,
        /// Per-group BF16 scales `[vocab_size, embed_dim / group_size]`.
        scales: MetalBuffer,
        /// Per-group BF16 biases `[vocab_size, embed_dim / group_size]`.
        biases: MetalBuffer,
        /// Vocabulary size.
        vocab_size: usize,
        /// Embedding dimension.
        embed_dim: usize,
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: usize,
        /// Bit width (`4` or `8`).
        bits: usize,
    },
}

impl EmbeddingWeight {
    /// Embedding dimension.
    #[must_use]
    pub const fn embed_dim(&self) -> usize {
        match self {
            Self::Bf16 { embed_dim, .. } | Self::AffineQuantized { embed_dim, .. } => *embed_dim,
        }
    }

    /// Loads a dense or MLX affine-quantized embedding table at `prefix` from `reader`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensors or incompatible shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self, MetalError> {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");

        if reader.contains(&scales_key) {
            let q = load_mlx_affine_triplet(
                reader,
                prefix,
                vocab_size,
                embed_dim,
                default_group_size,
                default_bits,
                ctx,
                residency,
            )?;
            Ok(Self::AffineQuantized {
                weight: q.weight,
                scales: q.scales,
                biases: q.biases,
                vocab_size,
                embed_dim,
                group_size: q.group_size,
                bits: q.bits,
            })
        } else {
            let (w_buf, w_shape) = reader.load_bf16_buffer(&weight_key, ctx, residency)?;
            if w_shape != [vocab_size, embed_dim] {
                return Err(MetalError::Shape(format!(
                    "'{weight_key}' expected [{vocab_size}, {embed_dim}], got {w_shape:?}"
                )));
            }
            Ok(Self::Bf16 {
                weight: w_buf,
                vocab_size,
                embed_dim,
            })
        }
    }
}

/// Infers `(group_size, bits)` for MLX affine-quantized `U32` tensors from `(weight, scales)`
/// shapes.
fn infer_quant_params(
    key: &str,
    weight_shape: &[usize],
    scales_shape: &[usize],
    in_features: usize,
    default_group_size: Option<usize>,
    default_bits: Option<usize>,
) -> Result<(usize, usize), MetalError> {
    if weight_shape.len() != 2 || scales_shape.len() != 2 {
        return Err(MetalError::Shape(format!(
            "'{key}' expected 2D quantized weight & scales, got {weight_shape:?} and \
             {scales_shape:?}"
        )));
    }
    let n_groups = scales_shape[1];
    let packed_cols = weight_shape[1];

    let group_size = if n_groups > 0 && in_features.is_multiple_of(n_groups) {
        in_features / n_groups
    } else if let Some(gs) = default_group_size {
        gs
    } else {
        return Err(MetalError::Shape(format!(
            "'{key}' cannot infer group_size for in_features={in_features}, n_groups={n_groups}"
        )));
    };

    let packed_bits = packed_cols.checked_mul(32).ok_or_else(|| {
        MetalError::Shape(format!("'{key}' packed_cols overflow ({packed_cols} * 32)"))
    })?;
    let bits = if in_features > 0 && packed_bits.is_multiple_of(in_features) {
        packed_bits / in_features
    } else if let Some(b) = default_bits {
        b
    } else {
        return Err(MetalError::Shape(format!(
            "'{key}' cannot infer bits for in_features={in_features}, packed_cols={packed_cols}"
        )));
    };

    if !matches!(bits, 4 | 8) {
        return Err(MetalError::Shape(format!(
            "'{key}' unsupported affine quantization bit width {bits} (supported: 4, 8)"
        )));
    }
    if !matches!(group_size, 32 | 64 | 128) || !in_features.is_multiple_of(group_size) {
        return Err(MetalError::Shape(format!(
            "'{key}' unsupported group_size {group_size} for in_features={in_features}"
        )));
    }
    if n_groups != in_features / group_size || packed_bits != in_features.saturating_mul(bits) {
        return Err(MetalError::Shape(format!(
            "'{key}' quantized layout mismatch: in_features={in_features} group_size={group_size} \
             bits={bits} scales={scales_shape:?} weight={weight_shape:?}"
        )));
    }
    Ok((group_size, bits))
}
