//! Direct-`pread` safetensors loader backed by [`tensa_core::SafetensorsRepo`] targeting
//! unified-memory [`MetalBuffer`] allocations with zero intermediate full-tensor copies and
//! FP32/FP16/8-bit affine linear weight helpers.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use tensa_core::{SafetensorsRepo, ShardTensorMeta};

use crate::metal_runtime::{
    MetalError,
    context::{MetalBuffer, MetalContext, MetalResidencySet},
};

/// Metadata for a tensor stored in one of the opened `.safetensors` files.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype tag (e.g. `"F32"`, `"F16"`, `"BF16"`, `"U32"`, `"I32"`).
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
    infos: HashMap<String, TensorInfo>,
}

/// Dense `F32` linear weight (`[out_features, in_features]`) with optional `F32` bias.
#[derive(Debug)]
pub struct LinearWeightF32 {
    /// Weight matrix `[out_features, in_features]` in row-major `F32`.
    pub weight: MetalBuffer,
    /// Optional bias vector `[out_features]` in `F32`.
    pub bias: Option<MetalBuffer>,
    /// Number of input columns (`K`).
    pub in_features: usize,
    /// Number of output rows (`N`).
    pub out_features: usize,
}

/// MLX-format 8-bit affine quantized linear weight (`group_size` typically 64 or 32) with `F32`
/// scales, biases (zeros), and optional linear bias.
#[derive(Debug)]
pub struct QuantizedLinearF32 {
    /// Packed unsigned 8-bit quantized weights (`[out_features, in_features]` bytes; raw LE `u32`
    /// words reinterpret identically as `u8` stream).
    pub wq: MetalBuffer,
    /// Per-group `F32` scales `[out_features, in_features / group_size]`.
    pub scales: MetalBuffer,
    /// Per-group `F32` additive zero-points / biases `[out_features, in_features / group_size]`.
    pub zeros: MetalBuffer,
    /// Optional `F32` linear bias `[out_features]`.
    pub bias: Option<MetalBuffer>,
    /// Number of input columns (`K`).
    pub in_features: usize,
    /// Number of output rows (`N`).
    pub out_features: usize,
    /// Quantization group size (typically 64 for GPT or 32 for GGUF `Q8_0`).
    pub group_size: usize,
}

/// Either a dense `F32` or 8-bit affine quantized linear projection.
#[derive(Debug)]
pub enum AnyLinearF32 {
    /// Dense FP32 linear weight.
    Dense(LinearWeightF32),
    /// 8-bit MLX affine quantized linear weight.
    Quantized(QuantizedLinearF32),
}

impl AnyLinearF32 {
    /// Output feature dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Dense(w) => w.out_features,
            Self::Quantized(w) => w.out_features,
        }
    }

    /// Input feature dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Dense(w) => w.in_features,
            Self::Quantized(w) => w.in_features,
        }
    }
}

impl SafetensorsReader {
    /// Opens one or more `.safetensors` shard files and parses their JSON headers.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any file cannot be opened or has a malformed header.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self, MetalError> {
        let repo = SafetensorsRepo::open_files(paths)
            .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        let mut infos = HashMap::with_capacity(repo.len());
        for name in repo.tensor_names() {
            if let Some(meta) = repo.meta(name) {
                infos.insert(name.to_owned(), TensorInfo::from(meta));
            }
        }
        Ok(Self { repo, infos })
    }

    /// Opens a single `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the file cannot be read or parsed.
    pub fn open_file(path: &Path) -> Result<Self, MetalError> {
        Self::open_files(&[path.to_path_buf()])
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
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.infos.get(name)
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

    /// Directly `pread`s tensor `name` into a unified-memory [`MetalBuffer`] without any extra
    /// host copy, registering it in `residency` when supplied.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, I/O error, or allocation failure.
    pub fn load_raw_buffer(
        &self,
        name: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<(MetalBuffer, TensorInfo), MetalError> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let info = TensorInfo::from(meta);
        let mut buf = ctx.alloc_buffer(info.byte_len)?;
        if info.byte_len > 0 {
            let dst = buf
                .as_mut_bytes()?
                .get_mut(..info.byte_len)
                .ok_or_else(|| {
                    MetalError::Shape("buffer smaller than tensor byte_len".to_owned())
                })?;
            self.repo
                .read_into(name, dst)
                .map_err(|e| MetalError::Safetensors(e.to_string()))?;
        }
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, info))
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
        let info = self
            .infos
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?
            .clone();
        if info.dtype == "F32" {
            let (buf, info) = self.load_raw_buffer(name, ctx, residency)?;
            return Ok((buf, info.shape));
        }
        let (vals, shape) = self.load_f32_vec(name)?;
        let buf = ctx.buffer_from_slice(&vals)?;
        if let Some(res) = residency {
            res.add_buffer(&buf);
        }
        Ok((buf, shape))
    }

    /// Loads tensor `name` into an `F32` [`MetalBuffer`] and validates its exact `expected_shape`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key, shape mismatch, or I/O error.
    pub fn load_f32_buffer_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<MetalBuffer, MetalError> {
        let (buf, shape) = self.load_f32_buffer(name, ctx, residency)?;
        if shape != expected_shape {
            return Err(MetalError::Shape(format!(
                "tensor '{name}' expected shape {expected_shape:?}, got {shape:?}"
            )));
        }
        Ok(buf)
    }

    /// Loads tensor `name` as a host `Vec<f32>` (converting `BF16`/`F16` if necessary).
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing key or unsupported dtype.
    pub fn load_f32_vec(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), MetalError> {
        let (raw, info) = self.read_raw_bytes(name)?;
        let vals: Vec<f32> = match info.dtype.as_str() {
            "F32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' F32 payload length {} not divisible by 4",
                        raw.len()
                    )));
                }
                chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
            }
            "BF16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' BF16 payload length {} not divisible by 2",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| bf16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            "F16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "tensor '{name}' F16 payload length {} not divisible by 2",
                        raw.len()
                    )));
                }
                chunks
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            other => {
                return Err(MetalError::Safetensors(format!(
                    "tensor '{name}' has unsupported dtype '{other}' for F32 load"
                )));
            }
        };
        Ok((vals, info.shape))
    }

    /// Loads a linear projection (`{prefix}.weight` + optional `{prefix}.bias`), automatically
    /// handling either dense `F32` or MLX 8-bit affine quantized (`{prefix}.scales` +
    /// `{prefix}.biases`) formats.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensors or shape mismatches.
    pub fn load_linear_f32(
        &self,
        prefix: &str,
        expected_out: usize,
        expected_in: usize,
        has_bias: bool,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<AnyLinearF32, MetalError> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let z_key = format!("{prefix}.biases");
        let b_key = format!("{prefix}.bias");

        let bias = if has_bias {
            Some(self.load_f32_buffer_shaped(
                &b_key,
                &[expected_out],
                ctx,
                residency.as_deref_mut(),
            )?)
        } else {
            None
        };

        if self.contains(&s_key) {
            let (wq, wq_info) = self.load_raw_buffer(&w_key, ctx, residency.as_deref_mut())?;
            if wq_info.dtype != "U32" {
                return Err(MetalError::Safetensors(format!(
                    "quantized weight '{w_key}' expected dtype U32, got {}",
                    wq_info.dtype
                )));
            }
            if !matches!(
                wq_info.shape.as_slice(),
                &[out_d, in_packed] if out_d == expected_out && in_packed * 4 == expected_in
            ) {
                return Err(MetalError::Shape(format!(
                    "quantized weight '{w_key}' shape {:?} incompatible with [{expected_out}, \
                     {expected_in}]",
                    wq_info.shape
                )));
            }
            let (scales, s_shape) = self.load_f32_buffer(&s_key, ctx, residency.as_deref_mut())?;
            let (zeros, z_shape) = self.load_f32_buffer(&z_key, ctx, residency)?;
            let &[s_out, num_groups] = s_shape.as_slice() else {
                return Err(MetalError::Shape(format!(
                    "quantized scales for '{prefix}' have non-2D shape {s_shape:?}"
                )));
            };
            if s_out != expected_out || s_shape != z_shape {
                return Err(MetalError::Shape(format!(
                    "quantized scales/biases for '{prefix}' have invalid shapes {s_shape:?} / \
                     {z_shape:?}"
                )));
            }
            if num_groups == 0 || !expected_in.is_multiple_of(num_groups) {
                return Err(MetalError::Shape(format!(
                    "invalid group count {num_groups} for in_features={expected_in} in '{prefix}'"
                )));
            }
            let group_size = expected_in / num_groups;
            Ok(AnyLinearF32::Quantized(QuantizedLinearF32 {
                wq,
                scales,
                zeros,
                bias,
                in_features: expected_in,
                out_features: expected_out,
                group_size,
            }))
        } else {
            let weight =
                self.load_f32_buffer_shaped(&w_key, &[expected_out, expected_in], ctx, residency)?;
            Ok(AnyLinearF32::Dense(LinearWeightF32 {
                weight,
                bias,
                in_features: expected_in,
                out_features: expected_out,
            }))
        }
    }
}

/// Transposes a `PyTorch` `Conv1d` weight `[O, I, K]` to channel-last `[O, K, I]`.
#[must_use]
pub fn transpose_conv1d_oik_to_oki(src: &[f32], o: usize, i: usize, k: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; o * k * i];
    for oc in 0..o {
        for ic in 0..i {
            for ki in 0..k {
                if let (Some(&val), Some(slot)) = (
                    src.get((oc * i + ic) * k + ki),
                    dst.get_mut((oc * k + ki) * i + ic),
                ) {
                    *slot = val;
                }
            }
        }
    }
    dst
}

/// Transposes a `PyTorch` `ConvTranspose1d` weight `[I, O, K]` to channel-last `[O, K, I]`
/// (keeping kernel order unflipped so `t_raw = t_in * stride + k`).
#[must_use]
pub fn transpose_conv_transpose1d_iok_to_oki(
    src: &[f32],
    i: usize,
    o: usize,
    k: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0_f32; o * k * i];
    for ic in 0..i {
        for oc in 0..o {
            for ki in 0..k {
                if let (Some(&val), Some(slot)) = (
                    src.get((ic * o + oc) * k + ki),
                    dst.get_mut((oc * k + ki) * i + ic),
                ) {
                    *slot = val;
                }
            }
        }
    }
    dst
}

/// Transposes a `PyTorch` `Conv2d` weight `[O, I, Kh, Kw]` to channel-last `[O, Kh, Kw, I]`.
#[must_use]
pub fn transpose_conv2d_oihw_to_ohwi(
    src: &[f32],
    o: usize,
    i: usize,
    kh: usize,
    kw: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0_f32; o * kh * kw * i];
    for oc in 0..o {
        for ic in 0..i {
            for h in 0..kh {
                for w in 0..kw {
                    if let (Some(&val), Some(slot)) = (
                        src.get(((oc * i + ic) * kh + h) * kw + w),
                        dst.get_mut(((oc * kh + h) * kw + w) * i + ic),
                    ) {
                        *slot = val;
                    }
                }
            }
        }
    }
    dst
}
