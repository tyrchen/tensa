//! Unified safetensors weight loader (`ModelWeightLoader<B>`) with exact shape & byte-size
//! validation and automatic MLX/Marlin Q4/Q8 linear weight repacking.
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, SafetensorsRepo, ShardTensorMeta};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use crate::error::{ModelKitError, Result};

/// Backend-generic typed model weight loader wrapping [`SafetensorsRepo`] and
/// [`SharedLinearWeight<B>`].
///
/// Enforces exact tensor shape and payload byte-size checks before uploading to device memory,
/// handles BF16 / F16 / F32 conversions transparently, and automatically repacks MLX affine or
/// load-time quantized `Q4`/`Q8` linear weights into Marlin tiles on CUDA SM80+ when enabled.
pub struct ModelWeightLoader<B: Backend> {
    dev: Arc<B>,
    repo: SafetensorsRepo,
    default_quant: LoadTimeQuantBits,
    allow_marlin: bool,
}

impl<B: Backend> fmt::Debug for ModelWeightLoader<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelWeightLoader")
            .field("device", &self.dev.device_name())
            .field("tensors", &self.repo.len())
            .field("default_quant", &self.default_quant)
            .field("allow_marlin", &self.allow_marlin)
            .finish()
    }
}

impl<B: Backend> ModelWeightLoader<B> {
    /// Opens a single-file or sharded safetensors checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::Backend`] if the checkpoint cannot be opened or validated.
    pub fn open(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open(model_dir)?;
        Ok(Self::from_repo(dev, repo))
    }

    /// Opens an explicit single `.safetensors` file.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::Backend`] if the file cannot be opened or has a corrupt header.
    pub fn open_file(dev: Arc<B>, path: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open_file(path)?;
        Ok(Self::from_repo(dev, repo))
    }

    /// Opens an explicit list of `.safetensors` shard files.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::Backend`] if `paths` is empty or any shard header is invalid.
    pub fn open_files(dev: Arc<B>, paths: &[PathBuf]) -> Result<Self> {
        let repo = SafetensorsRepo::open_files(paths)?;
        Ok(Self::from_repo(dev, repo))
    }

    /// Wraps an already-opened [`SafetensorsRepo`].
    #[must_use]
    pub const fn from_repo(dev: Arc<B>, repo: SafetensorsRepo) -> Self {
        Self {
            dev,
            repo,
            default_quant: LoadTimeQuantBits::None,
            allow_marlin: true,
        }
    }

    /// Sets the default load-time quantization policy for dense BF16 linear projections.
    #[must_use]
    pub const fn with_default_quant(mut self, quant: LoadTimeQuantBits) -> Self {
        self.default_quant = quant;
        self
    }

    /// Controls whether Q4/Q8 linear projections may be repacked into Marlin tiles on CUDA SM80+.
    #[must_use]
    pub const fn with_allow_marlin(mut self, allow: bool) -> Self {
        self.allow_marlin = allow;
        self
    }

    /// Borrows the target compute backend.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Borrows the underlying [`SafetensorsRepo`].
    #[must_use]
    pub const fn repo(&self) -> &SafetensorsRepo {
        &self.repo
    }

    /// Active default load-time quantization policy.
    #[must_use]
    pub const fn default_quant(&self) -> LoadTimeQuantBits {
        self.default_quant
    }

    /// Returns `true` when `name` is present in the checkpoint.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.repo.contains(name)
    }

    /// Returns safetensors metadata for `name`, if present.
    #[must_use]
    pub fn meta(&self, name: &str) -> Option<&ShardTensorMeta> {
        self.repo.meta(name)
    }

    /// Validates that tensor `name` exists, matches `expected_shape` exactly, and has an exact
    /// byte length equal to `product(expected_shape) * dtype_byte_size`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::MissingTensor`], [`ModelKitError::ShapeMismatch`],
    /// [`ModelKitError::ByteSizeMismatch`], or [`ModelKitError::UnsupportedDtype`].
    pub fn validate_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<&ShardTensorMeta> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| ModelKitError::MissingTensor {
                name: name.to_owned(),
            })?;
        if meta.shape.as_slice() != expected_shape {
            return Err(ModelKitError::ShapeMismatch {
                name: name.to_owned(),
                expected: expected_shape.to_vec(),
                actual: meta.shape.clone(),
            });
        }
        let elem_bytes =
            dtype_byte_size(meta.dtype).ok_or_else(|| ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            })?;
        let expected_bytes = expected_shape
            .iter()
            .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                ModelKitError::InvalidInput(format!(
                    "byte length overflow for tensor '{name}' with shape {expected_shape:?}"
                ))
            })?;
        if meta.len_bytes != expected_bytes {
            return Err(ModelKitError::ByteSizeMismatch {
                name: name.to_owned(),
                expected: expected_bytes,
                actual: meta.len_bytes,
            });
        }
        Ok(meta)
    }

    /// Loads a `BF16` device buffer (accepting `BF16`, `F16`, `F32`, or `F8_E4M3` source tensors)
    /// after verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        let meta = self.validate_tensor(name, expected_shape)?;
        if !matches!(
            meta.dtype,
            StDtype::BF16 | StDtype::F16 | StDtype::F32 | StDtype::F8_E4M3
        ) {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        Ok(self.repo.load_bf16_converting(self.dev.as_ref(), name)?)
    }

    /// Loads an `F16` device buffer (accepting `F16`, `BF16`, or `F32` source tensors) after
    /// verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_f16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        let meta = self.validate_tensor(name, expected_shape)?;
        if meta.dtype == StDtype::F16 {
            let (_, buf) = self.repo.load_buffer(self.dev.as_ref(), name)?;
            return Ok(buf);
        }
        let (_, raw) = self.repo.read_vec(name)?;
        let out_u16: Vec<u16> = match meta.dtype {
            StDtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_f32(bf16::from_le_bytes(c).to_f32()).to_bits())
                .collect(),
            StDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f16::from_f32(f32::from_le_bytes(c)).to_bits())
                .collect(),
            _ => {
                return Err(ModelKitError::UnsupportedDtype {
                    name: name.to_owned(),
                    dtype: meta.dtype_str().to_owned(),
                });
            }
        };
        Ok(self.dev.buffer_from_slice(&out_u16)?)
    }

    /// Loads an `F32` device buffer (accepting `F32`, `BF16`, `F16`, or `F8_E4M3` source tensors)
    /// after verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_f32(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        let meta = self.validate_tensor(name, expected_shape)?;
        if !matches!(
            meta.dtype,
            StDtype::F32 | StDtype::BF16 | StDtype::F16 | StDtype::F8_E4M3
        ) {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        Ok(self.repo.load_f32_buffer(self.dev.as_ref(), name)?)
    }

    /// Loads a 1D `[dim]` BF16 RMSNorm/LayerNorm weight vector, optionally folding `1.0 + w` on
    /// host (for Gemma / Qwen3.5 zero-centered norm weights).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, or unsupported dtype.
    pub fn load_norm_bf16(&self, name: &str, dim: usize, add_one: bool) -> Result<B::Buffer> {
        let meta = self.validate_tensor(name, &[dim])?;
        if meta.dtype == StDtype::F16 {
            let vals = self.repo.load_f32_vec(name)?;
            let out: Vec<u16> = vals
                .into_iter()
                .map(|v| bf16::from_f32(if add_one { v + 1.0 } else { v }).to_bits())
                .collect();
            return Ok(self.dev.buffer_from_slice(&out)?);
        }
        if !matches!(meta.dtype, StDtype::BF16 | StDtype::F32) {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        Ok(self
            .repo
            .load_bf16_norm_weight(self.dev.as_ref(), name, add_one)?)
    }

    /// Loads an optional 1D `[dim]` BF16 bias vector, returning `Ok(None)` when `name` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] when `name` exists but fails shape/byte/dtype validation.
    pub fn load_optional_bias_bf16(&self, name: &str, dim: usize) -> Result<Option<B::Buffer>> {
        if !self.contains(name) {
            return Ok(None);
        }
        self.load_bf16(name, &[dim]).map(Some)
    }

    /// Loads an optional 1D `[dim]` FP32 bias vector, returning `Ok(None)` when `name` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] when `name` exists but fails shape/byte/dtype validation.
    pub fn load_optional_bias_f32(&self, name: &str, dim: usize) -> Result<Option<B::Buffer>> {
        if !self.contains(name) {
            return Ok(None);
        }
        self.load_f32(name, &[dim]).map(Some)
    }

    /// Loads a 2D linear projection `[out_dim, in_dim]` into [`SharedLinearWeight<B>`].
    ///
    /// Auto-detects checkpoint storage format:
    /// 1. If `"{prefix}.weight"`, `"{prefix}.scales"`, and `"{prefix}.biases"` all exist, loads the
    ///    MLX affine quantized tensor triplet, validates exact packed shapes & byte lengths, infers
    ///    `(bits, group_size)`, and automatically repacks `Q4`/`Q8` into Marlin tiles on CUDA SM80+
    ///    when `allow_marlin` is enabled.
    /// 2. Otherwise loads `"{prefix}.weight"` (or exact key `prefix` if `prefix` itself is a tensor
    ///    key), validates `[out_dim, in_dim]`, converts to row-major BF16 bytes, and calls
    ///    [`SharedLinearWeight::from_bf16_bytes`] with the effective [`LoadTimeQuantBits`] and
    ///    Marlin repacking policy.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensors, shape/byte mismatches, invalid quantization
    /// geometry, or GPU upload failure.
    pub fn load_linear(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant_override: Option<LoadTimeQuantBits>,
        allow_marlin_override: Option<bool>,
    ) -> Result<SharedLinearWeight<B>> {
        let allow_marlin = allow_marlin_override.unwrap_or(self.allow_marlin);
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");

        if self.contains(&weight_key) && self.contains(&scales_key) && self.contains(&biases_key) {
            return self.load_mlx_quant_linear(
                &weight_key,
                &scales_key,
                &biases_key,
                out_dim,
                in_dim,
                allow_marlin,
            );
        }

        let resolved_key = if self.contains(&weight_key) {
            weight_key
        } else if self.contains(prefix) {
            prefix.to_owned()
        } else {
            return Err(ModelKitError::MissingTensor { name: weight_key });
        };

        let bf16_bytes = self.read_as_bf16_bytes(&resolved_key, &[out_dim, in_dim])?;
        let quant_bits = quant_override.unwrap_or(self.default_quant);
        Ok(SharedLinearWeight::from_bf16_bytes(
            self.dev.as_ref(),
            &bf16_bytes,
            out_dim,
            in_dim,
            quant_bits,
            allow_marlin,
        )?)
    }

    fn load_mlx_quant_linear(
        &self,
        weight_key: &str,
        scales_key: &str,
        biases_key: &str,
        out_dim: usize,
        in_dim: usize,
        allow_marlin: bool,
    ) -> Result<SharedLinearWeight<B>> {
        let w_meta = self
            .repo
            .meta(weight_key)
            .ok_or_else(|| ModelKitError::MissingTensor {
                name: weight_key.to_owned(),
            })?;
        let s_meta = self
            .repo
            .meta(scales_key)
            .ok_or_else(|| ModelKitError::MissingTensor {
                name: scales_key.to_owned(),
            })?;

        if w_meta.shape.len() != 2 || w_meta.shape[0] != out_dim {
            return Err(ModelKitError::ShapeMismatch {
                name: weight_key.to_owned(),
                expected: vec![out_dim, 0],
                actual: w_meta.shape.clone(),
            });
        }
        if s_meta.shape.len() != 2 || s_meta.shape[0] != out_dim || s_meta.shape[1] == 0 {
            return Err(ModelKitError::ShapeMismatch {
                name: scales_key.to_owned(),
                expected: vec![out_dim, 1],
                actual: s_meta.shape.clone(),
            });
        }
        let n_groups = s_meta.shape[1];
        if !in_dim.is_multiple_of(n_groups) {
            return Err(ModelKitError::InvalidInput(format!(
                "in_dim ({in_dim}) is not divisible by scales groups ({n_groups}) for \
                 '{scales_key}'"
            )));
        }
        let group_size = u32::try_from(in_dim / n_groups).map_err(|_| {
            ModelKitError::InvalidInput(format!("group_size exceeds u32 for '{scales_key}'"))
        })?;

        let packed_u32_cols = w_meta.shape[1];
        let total_bits = packed_u32_cols.checked_mul(32).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("packed column overflow for '{weight_key}'"))
        })?;
        if !total_bits.is_multiple_of(in_dim) {
            return Err(ModelKitError::InvalidInput(format!(
                "cannot infer bit width from packed_cols={packed_u32_cols} and in_dim={in_dim} \
                 for '{weight_key}'"
            )));
        }
        let bits = u32::try_from(total_bits / in_dim).map_err(|_| {
            ModelKitError::InvalidInput(format!("inferred bits exceed u32 for '{weight_key}'"))
        })?;
        if !matches!(bits, 4 | 5 | 6 | 8) {
            return Err(ModelKitError::InvalidInput(format!(
                "unsupported MLX quant bit width {bits} for '{weight_key}'"
            )));
        }

        // Exact shape & byte-size validation on all three tensors.
        self.validate_tensor(weight_key, &[out_dim, packed_u32_cols])?;
        let scales_bf16 = self.read_as_bf16_bytes(scales_key, &[out_dim, n_groups])?;
        let biases_bf16 = self.read_as_bf16_bytes(biases_key, &[out_dim, n_groups])?;
        let (_, w_bytes) = self.repo.read_vec(weight_key)?;

        Ok(SharedLinearWeight::from_mlx_quant_bf16_bytes(
            self.dev.as_ref(),
            &w_bytes,
            &scales_bf16,
            &biases_bf16,
            out_dim,
            in_dim,
            bits,
            group_size,
            allow_marlin,
        )?)
    }

    fn read_as_bf16_bytes(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>> {
        let meta = self.validate_tensor(name, expected_shape)?;
        let (_, raw) = self.repo.read_vec(name)?;
        match meta.dtype {
            StDtype::BF16 => Ok(raw),
            StDtype::F16 => {
                let mut out = Vec::with_capacity(raw.len());
                for &c in raw.as_chunks::<2>().0 {
                    let b = bf16::from_f32(f16::from_le_bytes(c).to_f32());
                    out.extend_from_slice(&b.to_le_bytes());
                }
                Ok(out)
            }
            StDtype::F32 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for &c in raw.as_chunks::<4>().0 {
                    let b = bf16::from_f32(f32::from_le_bytes(c));
                    out.extend_from_slice(&b.to_le_bytes());
                }
                Ok(out)
            }
            _ => Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            }),
        }
    }
}

const fn dtype_byte_size(dtype: StDtype) -> Option<usize> {
    match dtype {
        StDtype::BOOL | StDtype::U8 | StDtype::I8 | StDtype::F8_E5M2 | StDtype::F8_E4M3 => Some(1),
        StDtype::I16 | StDtype::U16 | StDtype::F16 | StDtype::BF16 => Some(2),
        StDtype::I32 | StDtype::U32 | StDtype::F32 => Some(4),
        StDtype::I64 | StDtype::U64 | StDtype::F64 => Some(8),
        _ => None,
    }
}
