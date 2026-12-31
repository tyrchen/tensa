//! Unified safetensors weight loader (`ModelWeightLoader<B>` and borrowed
//! `WeightLoaderRef<'a, B>`) with exact shape & byte-size validation and automatic MLX/Marlin
//! Q4/Q8 linear weight repacking.
#![forbid(unsafe_code)]

mod loader_ref;
mod repo_io;

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

pub use loader_ref::WeightLoaderRef;
pub use repo_io::{
    read_bf16_bytes, read_f32_vec, read_scalar_f32, read_u8_bytes, require_meta, resolve_candidate,
    to_bf16_bytes, validate_elems, validate_shape_any, validate_tensor,
};
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, QuantWeight, SafetensorsRepo, ShardTensorMeta};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use crate::error::Result;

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
    /// Returns [`crate::ModelKitError::Backend`] if the checkpoint cannot be opened or validated.
    pub fn open(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open(model_dir)?;
        Ok(Self::from_repo(dev, repo))
    }

    /// Opens an explicit single `.safetensors` file.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError::Backend`] if the file cannot be opened or has a corrupt
    /// header.
    pub fn open_file(dev: Arc<B>, path: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open_file(path)?;
        Ok(Self::from_repo(dev, repo))
    }

    /// Opens an explicit list of `.safetensors` shard files.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError::Backend`] if `paths` is empty or any shard header is
    /// invalid.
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

    /// Borrows this loader as a lightweight [`WeightLoaderRef<'_, B>`].
    #[must_use]
    pub fn as_ref(&self) -> WeightLoaderRef<'_, B> {
        WeightLoaderRef {
            dev: self.dev.as_ref(),
            repo: &self.repo,
            default_quant: self.default_quant,
            allow_marlin: self.allow_marlin,
        }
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

    /// Resolves the first tensor key in `candidates` that exists in the checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError::MissingTensor`] if none of `candidates` exist.
    pub fn resolve_candidate<'a>(&self, candidates: &[&'a str]) -> Result<&'a str> {
        self.as_ref().resolve_candidate(candidates)
    }

    /// Returns metadata for `name` or [`crate::ModelKitError::MissingTensor`] if absent.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError::MissingTensor`] if `name` is absent.
    pub fn require_meta(&self, name: &str) -> Result<&ShardTensorMeta> {
        self.as_ref().require_meta(name)
    }

    /// Validates that tensor `name` exists, matches `expected_shape` exactly, and has an exact
    /// byte length equal to `product(expected_shape) * dtype_byte_size`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, or unsupported
    /// dtype.
    pub fn validate_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<&ShardTensorMeta> {
        self.as_ref().validate_tensor(name, expected_shape)
    }

    /// Validates that tensor `name` exists, matches at least one shape in `allowed`, and has an
    /// exact byte length equal to `product(shape) * dtype_byte_size`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on empty `allowed`, missing tensor, shape/byte mismatch,
    /// or unsupported dtype.
    pub fn validate_shape_any(&self, name: &str, allowed: &[&[usize]]) -> Result<&ShardTensorMeta> {
        self.as_ref().validate_shape_any(name, allowed)
    }

    /// Loads raw tensor bytes directly into a device buffer after validating exact
    /// `expected_dtype`, `expected_shape`, and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, dtype/shape/byte mismatch, or upload
    /// failure.
    pub fn load_raw(
        &self,
        name: &str,
        expected_dtype: StDtype,
        expected_shape: &[usize],
    ) -> Result<B::Buffer> {
        self.as_ref().load_raw(name, expected_dtype, expected_shape)
    }

    /// Loads a `BF16` device buffer (accepting `BF16`, `F16`, `F32`, or `F8_E4M3` source tensors)
    /// after verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or upload failure.
    pub fn load_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.as_ref().load_bf16(name, expected_shape)
    }

    /// Resolves the first candidate in `candidates`, validates its shape against `allowed_shapes`,
    /// and loads it as a `BF16` device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing candidate, shape/byte mismatch, unsupported
    /// dtype, or upload failure.
    pub fn load_bf16_any(
        &self,
        candidates: &[&str],
        allowed_shapes: &[&[usize]],
    ) -> Result<B::Buffer> {
        self.as_ref().load_bf16_any(candidates, allowed_shapes)
    }

    /// Loads an `F16` device buffer (accepting `F16`, `BF16`, or `F32` source tensors) after
    /// verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or upload failure.
    pub fn load_f16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.as_ref().load_f16(name, expected_shape)
    }

    /// Loads an `F32` device buffer (accepting `F32`, `BF16`, `F16`, or `F8_E4M3` source tensors)
    /// after verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or upload failure.
    pub fn load_f32(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.as_ref().load_f32(name, expected_shape)
    }

    /// Resolves the first candidate in `candidates`, validates its shape against `allowed_shapes`,
    /// and loads it as an `F32` device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing candidate, shape/byte mismatch, unsupported
    /// dtype, or upload failure.
    pub fn load_f32_any(
        &self,
        candidates: &[&str],
        allowed_shapes: &[&[usize]],
    ) -> Result<B::Buffer> {
        self.as_ref().load_f32_any(candidates, allowed_shapes)
    }

    /// Loads a floating-point tensor into host `Vec<f32>` after verifying exact total element
    /// count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or I/O failure.
    pub fn load_f32_vec(&self, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
        self.as_ref().load_f32_vec(name, expected_elems)
    }

    /// Loads a floating-point tensor into packed little-endian `BF16` host bytes after verifying
    /// exact total element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or I/O failure.
    pub fn load_bf16_bytes(&self, name: &str, expected_elems: usize) -> Result<Vec<u8>> {
        self.as_ref().load_bf16_bytes(name, expected_elems)
    }

    /// Loads a floating-point tensor into an `F32` device buffer after verifying exact total
    /// element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or upload failure.
    pub fn load_f32_by_elems(&self, name: &str, expected_elems: usize) -> Result<B::Buffer> {
        self.as_ref().load_f32_by_elems(name, expected_elems)
    }

    /// Loads a floating-point tensor into a `BF16` device buffer after verifying exact total
    /// element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or upload failure.
    pub fn load_bf16_by_elems(&self, name: &str, expected_elems: usize) -> Result<B::Buffer> {
        self.as_ref().load_bf16_by_elems(name, expected_elems)
    }

    /// Loads a 1D `[dim]` BF16 RMSNorm/LayerNorm weight vector, optionally folding `1.0 + w` on
    /// host (for Gemma / Qwen3.5 zero-centered norm weights).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, or unsupported
    /// dtype.
    pub fn load_norm_bf16(&self, name: &str, dim: usize, add_one: bool) -> Result<B::Buffer> {
        self.as_ref().load_norm_bf16(name, dim, add_one)
    }

    /// Loads an optional 1D `[dim]` BF16 bias vector, returning `Ok(None)` when `name` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] when `name` exists but fails shape/byte/dtype validation.
    pub fn load_optional_bias_bf16(&self, name: &str, dim: usize) -> Result<Option<B::Buffer>> {
        self.as_ref().load_optional_bias_bf16(name, dim)
    }

    /// Loads an optional 1D `[dim]` FP32 bias vector, returning `Ok(None)` when `name` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] when `name` exists but fails shape/byte/dtype validation.
    pub fn load_optional_bias_f32(&self, name: &str, dim: usize) -> Result<Option<B::Buffer>> {
        self.as_ref().load_optional_bias_f32(name, dim)
    }

    /// Loads an MLX affine quantized tensor triplet (`{prefix}.weight`, `{prefix}.scales`,
    /// `{prefix}.biases`) into a [`QuantWeight<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on invalid quantization geometry, missing tensors,
    /// byte-size/element mismatches, or GPU upload failures.
    pub fn load_mlx_quant_weight(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<QuantWeight<B>> {
        self.as_ref()
            .load_mlx_quant_weight(prefix, out_dim, in_dim, bits, group_size)
    }

    /// Loads a 2D linear projection `[out_dim, in_dim]` into [`SharedLinearWeight<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensors, shape/byte mismatches, invalid
    /// quantization geometry, or GPU upload failure.
    pub fn load_linear(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant_override: Option<LoadTimeQuantBits>,
        allow_marlin_override: Option<bool>,
    ) -> Result<SharedLinearWeight<B>> {
        self.as_ref().load_linear(
            prefix,
            out_dim,
            in_dim,
            quant_override,
            allow_marlin_override,
        )
    }
}
