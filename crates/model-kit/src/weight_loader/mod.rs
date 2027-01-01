//! Unified multi-format weight loader (`ModelWeightLoader<B>`, [`WeightSource`], and borrowed
//! [`WeightLoaderRef<'a, B>`]) supporting SafeTensors, GGUF v2/v3, 2D Block-FP8 (`128×128`),
//! AWQ, GPTQ, and MLX/Marlin affine Q4/Q8 weights (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

mod loader_ref;
mod repo_io;
mod source;
mod unified;

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use half::bf16;
pub use loader_ref::WeightLoaderRef;
pub use repo_io::{
    read_bf16_bytes, read_f32_vec, read_i32_vec, read_scalar_f32, read_u8_bytes, read_u32_words,
    require_meta, resolve_candidate, to_bf16_bytes, validate_elems, validate_shape_any,
    validate_tensor,
};
use safetensors::Dtype as StDtype;
pub use source::WeightSource;
use tensa_core::{
    Backend, BlockFp8Weight, GgufRepo, QuantWeight, SafetensorsRepo, ShardTensorMeta,
};
use tensa_ops::{GgufWeight, GptqZeroOffset, LoadTimeQuantBits, SharedLinearWeight};

use self::{
    repo_io::{checked_shape_elems, f32_slice_to_bf16_bytes},
    source::{validate_gguf_elems, validate_gguf_shape, validate_gguf_shape_any},
};
use crate::error::{ModelKitError, Result};

/// Backend-generic typed multi-format model weight loader wrapping [`WeightSource`]
/// ([`SafetensorsRepo`] or [`GgufRepo`]) and [`SharedLinearWeight<B>`].
///
/// Enforces exact tensor shape and payload byte-size checks before uploading to device memory,
/// handles BF16 / F16 / F32 / F8 / GGUF / Block-FP8 / AWQ / GPTQ conversions transparently, and
/// automatically repacks MLX/AWQ/GPTQ or load-time quantized `Q4`/`Q8` linear weights into Marlin
/// tiles on CUDA SM80+ when enabled.
pub struct ModelWeightLoader<B: Backend> {
    dev: Arc<B>,
    source: WeightSource,
    default_quant: LoadTimeQuantBits,
    allow_marlin: bool,
}

impl<B: Backend> fmt::Debug for ModelWeightLoader<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelWeightLoader")
            .field("device", &self.dev.device_name())
            .field(
                "format",
                &if self.source.is_gguf() {
                    "gguf"
                } else {
                    "safetensors"
                },
            )
            .field("tensors", &self.source.len())
            .field("default_quant", &self.default_quant)
            .field("allow_marlin", &self.allow_marlin)
            .finish()
    }
}

impl<B: Backend> ModelWeightLoader<B> {
    /// Opens a single-file or sharded SafeTensors checkpoint directory.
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

    /// Opens a single `.gguf` file or a directory of `.gguf` shards (excluding companion
    /// `mmproj*` / `dflash*` / `mtp*` files and automatically attaching sibling split shards).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] if no main `.gguf` shards exist or any shard header is
    /// corrupt.
    pub fn open_gguf(dev: Arc<B>, path: &Path) -> Result<Self> {
        let source = WeightSource::open_gguf(path)?;
        Ok(Self::from_source(dev, source))
    }

    /// Auto-detects checkpoint format at `path`: opens GGUF when `path` is a `.gguf` file or
    /// GGUF directory (excluding `mmproj*` / `dflash*` / `mtp*`), otherwise opens SafeTensors.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] if `path` does not exist or cannot be opened.
    pub fn open_auto(dev: Arc<B>, path: &Path) -> Result<Self> {
        let source = WeightSource::open_auto(path)?;
        Ok(Self::from_source(dev, source))
    }

    /// Wraps an already-opened [`SafetensorsRepo`].
    #[must_use]
    pub const fn from_repo(dev: Arc<B>, repo: SafetensorsRepo) -> Self {
        Self::from_source(dev, WeightSource::Safetensors(repo))
    }

    /// Wraps an already-opened [`GgufRepo`].
    #[must_use]
    pub const fn from_gguf_repo(dev: Arc<B>, repo: GgufRepo) -> Self {
        Self::from_source(dev, WeightSource::Gguf(repo))
    }

    /// Wraps an already-opened multi-format [`WeightSource`].
    #[must_use]
    pub const fn from_source(dev: Arc<B>, source: WeightSource) -> Self {
        Self {
            dev,
            source,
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

    /// Borrows this loader as a lightweight [`WeightLoaderRef<'_, B>`] if backed by SafeTensors,
    /// returning `None` for GGUF-backed loaders.
    #[must_use]
    pub fn try_as_ref(&self) -> Option<WeightLoaderRef<'_, B>> {
        self.source.as_safetensors().map(|repo| WeightLoaderRef {
            dev: self.dev.as_ref(),
            repo,
            default_quant: self.default_quant,
            allow_marlin: self.allow_marlin,
        })
    }

    /// Borrows this SafeTensors-backed loader as a lightweight [`WeightLoaderRef<'_, B>`].
    ///
    /// Prefer [`Self::try_as_ref`] when working with loaders created via [`Self::open_auto`] or
    /// [`Self::open_gguf`].
    ///
    /// # Panics
    ///
    /// Panics if called on a GGUF-backed [`ModelWeightLoader`].
    #[must_use]
    pub fn as_ref(&self) -> WeightLoaderRef<'_, B> {
        match self.try_as_ref() {
            Some(loader_ref) => loader_ref,
            None => panic!(
                "ModelWeightLoader::as_ref called on a GGUF WeightSource; use try_as_ref() or \
                 source()"
            ),
        }
    }

    /// Borrows the target compute backend.
    #[must_use]
    pub const fn dev(&self) -> &Arc<B> {
        &self.dev
    }

    /// Borrows the underlying multi-format [`WeightSource`].
    #[must_use]
    pub const fn source(&self) -> &WeightSource {
        &self.source
    }

    /// Borrows the underlying [`SafetensorsRepo`] if SafeTensors-backed.
    #[must_use]
    pub const fn safetensors_repo(&self) -> Option<&SafetensorsRepo> {
        self.source.as_safetensors()
    }

    /// Borrows the underlying [`GgufRepo`] if GGUF-backed.
    #[must_use]
    pub const fn gguf_repo(&self) -> Option<&GgufRepo> {
        self.source.as_gguf()
    }

    /// Borrows the underlying [`SafetensorsRepo`] for backward-compatible SafeTensors callers.
    ///
    /// Prefer [`Self::safetensors_repo`] or [`Self::source`] on loaders opened via
    /// [`Self::open_auto`] / [`Self::open_gguf`].
    ///
    /// # Panics
    ///
    /// Panics if called on a GGUF-backed [`ModelWeightLoader`].
    #[must_use]
    pub fn repo(&self) -> &SafetensorsRepo {
        match &self.source {
            WeightSource::Safetensors(repo) => repo,
            WeightSource::Gguf(_) => panic!(
                "ModelWeightLoader::repo called on a GGUF WeightSource; use safetensors_repo(), \
                 gguf_repo(), or source()"
            ),
        }
    }

    /// Active default load-time quantization policy.
    #[must_use]
    pub const fn default_quant(&self) -> LoadTimeQuantBits {
        self.default_quant
    }

    /// Returns `true` when `name` is present in the checkpoint (SafeTensors or GGUF).
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.source.contains(name)
    }

    /// Returns the canonical row-major shape of tensor `name` across SafeTensors and GGUF.
    #[must_use]
    pub fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        self.source.tensor_shape(name)
    }

    /// Returns SafeTensors metadata for `name`, or `None` if absent or GGUF-backed.
    #[must_use]
    pub fn meta(&self, name: &str) -> Option<&ShardTensorMeta> {
        self.source
            .as_safetensors()
            .and_then(|repo| repo.meta(name))
    }

    fn require_safetensors_ref(&self, op: &str) -> Result<WeightLoaderRef<'_, B>> {
        self.try_as_ref().ok_or_else(|| {
            ModelKitError::InvalidInput(format!("{op} requires a SafeTensors WeightSource"))
        })
    }

    fn require_gguf_repo(&self, op: &str) -> Result<&GgufRepo> {
        self.source.as_gguf().ok_or_else(|| {
            ModelKitError::InvalidInput(format!("{op} requires a GGUF WeightSource"))
        })
    }

    /// Resolves the first tensor key in `candidates` that exists in the checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError::MissingTensor`] if none of `candidates` exist.
    pub fn resolve_candidate<'a>(&self, candidates: &[&'a str]) -> Result<&'a str> {
        self.source.resolve_candidate(candidates)
    }

    /// Returns SafeTensors metadata for `name` or an error if absent / GGUF-backed.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError::MissingTensor`] if `name` is absent, or
    /// [`crate::ModelKitError::InvalidInput`] if backed by GGUF.
    pub fn require_meta(&self, name: &str) -> Result<&ShardTensorMeta> {
        self.require_safetensors_ref("require_meta")?
            .require_meta(name)
    }

    /// Validates that SafeTensors tensor `name` exists, matches `expected_shape` exactly, and has
    /// an exact byte length equal to `product(expected_shape) * dtype_byte_size`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported
    /// dtype, or non-SafeTensors source.
    pub fn validate_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<&ShardTensorMeta> {
        self.require_safetensors_ref("validate_tensor")?
            .validate_tensor(name, expected_shape)
    }

    /// Validates that SafeTensors tensor `name` exists, matches at least one shape in `allowed`,
    /// and has an exact byte length equal to `product(shape) * dtype_byte_size`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on empty `allowed`, missing tensor, shape/byte mismatch,
    /// unsupported dtype, or non-SafeTensors source.
    pub fn validate_shape_any(&self, name: &str, allowed: &[&[usize]]) -> Result<&ShardTensorMeta> {
        self.require_safetensors_ref("validate_shape_any")?
            .validate_shape_any(name, allowed)
    }

    /// Loads raw SafeTensors bytes directly into a device buffer after validating exact
    /// `expected_dtype`, `expected_shape`, and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, dtype/shape/byte mismatch, upload
    /// failure, or non-SafeTensors source.
    pub fn load_raw(
        &self,
        name: &str,
        expected_dtype: StDtype,
        expected_shape: &[usize],
    ) -> Result<B::Buffer> {
        self.require_safetensors_ref("load_raw")?
            .load_raw(name, expected_dtype, expected_shape)
    }

    /// Loads tensor `name` into host `Vec<f32>` seamlessly across both SafeTensors and GGUF after
    /// verifying exact row-major `expected_shape`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or I/O / dequantization failure.
    pub fn load_f32_auto(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        match &self.source {
            WeightSource::Safetensors(repo) => {
                let meta = validate_tensor(repo, name, expected_shape)?;
                if !matches!(
                    meta.dtype,
                    StDtype::F32 | StDtype::BF16 | StDtype::F16 | StDtype::F8_E4M3
                ) {
                    return Err(ModelKitError::UnsupportedDtype {
                        name: name.to_owned(),
                        dtype: meta.dtype_str().to_owned(),
                    });
                }
                Ok(repo.load_f32_vec(name)?)
            }
            WeightSource::Gguf(repo) => {
                validate_gguf_shape(repo, name, expected_shape)?;
                let expected_elems = checked_shape_elems(name, expected_shape)?;
                let (_, vals) = repo.load_f32_vec(name)?;
                if vals.len() != expected_elems {
                    return Err(ModelKitError::ShapeMismatch {
                        name: name.to_owned(),
                        expected: expected_shape.to_vec(),
                        actual: vec![vals.len()],
                    });
                }
                Ok(vals)
            }
        }
    }

    /// Loads tensor `name` into a `BF16` device buffer seamlessly across both SafeTensors and
    /// GGUF after verifying exact row-major `expected_shape`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or upload failure.
    pub fn load_bf16_auto(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_bf16(name, expected_shape),
            WeightSource::Gguf(repo) => {
                validate_gguf_shape(repo, name, expected_shape)?;
                let (_, buf) = repo.load_bf16_buffer(self.dev.as_ref(), name)?;
                Ok(buf)
            }
        }
    }

    /// Loads a `BF16` device buffer across SafeTensors and GGUF after verifying exact
    /// `expected_shape`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or upload failure.
    pub fn load_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.load_bf16_auto(name, expected_shape)
    }

    /// Resolves the first candidate in `candidates`, validates its shape against `allowed_shapes`,
    /// and loads it as a `BF16` device buffer across SafeTensors and GGUF.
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
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_bf16_any(candidates, allowed_shapes),
            WeightSource::Gguf(repo) => {
                let name = self.source.resolve_candidate(candidates)?;
                validate_gguf_shape_any(repo, name, allowed_shapes)?;
                let (_, buf) = repo.load_bf16_buffer(self.dev.as_ref(), name)?;
                Ok(buf)
            }
        }
    }

    /// Loads an `F16` device buffer (accepting `F16`, `BF16`, or `F32` SafeTensors tensors) after
    /// verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// upload failure, or non-SafeTensors source.
    pub fn load_f16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.require_safetensors_ref("load_f16")?
            .load_f16(name, expected_shape)
    }

    /// Loads an `F32` device buffer across SafeTensors and GGUF after verifying exact
    /// `expected_shape`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or upload failure.
    pub fn load_f32(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_f32(name, expected_shape),
            WeightSource::Gguf(_) => {
                let vals = self.load_f32_auto(name, expected_shape)?;
                Ok(self.dev.device_buffer_from_slice(&vals)?)
            }
        }
    }

    /// Resolves the first candidate in `candidates`, validates its shape against `allowed_shapes`,
    /// and loads it as an `F32` device buffer across SafeTensors and GGUF.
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
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_f32_any(candidates, allowed_shapes),
            WeightSource::Gguf(repo) => {
                let name = self.source.resolve_candidate(candidates)?;
                validate_gguf_shape_any(repo, name, allowed_shapes)?;
                let (_, vals) = repo.load_f32_vec(name)?;
                Ok(self.dev.device_buffer_from_slice(&vals)?)
            }
        }
    }

    /// Loads a tensor into host `Vec<f32>` across SafeTensors and GGUF after verifying exact
    /// total element count.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or I/O failure.
    pub fn load_f32_vec(&self, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
        match &self.source {
            WeightSource::Safetensors(repo) => read_f32_vec(repo, name, expected_elems),
            WeightSource::Gguf(repo) => {
                validate_gguf_elems(repo, name, expected_elems)?;
                let (_, vals) = repo.load_f32_vec(name)?;
                Ok(vals)
            }
        }
    }

    /// Loads a tensor into packed little-endian `BF16` host bytes across SafeTensors and GGUF
    /// after verifying exact total element count.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or I/O failure.
    pub fn load_bf16_bytes(&self, name: &str, expected_elems: usize) -> Result<Vec<u8>> {
        match &self.source {
            WeightSource::Safetensors(repo) => read_bf16_bytes(repo, name, expected_elems),
            WeightSource::Gguf(repo) => {
                validate_gguf_elems(repo, name, expected_elems)?;
                let (_, vals) = repo.load_f32_vec(name)?;
                Ok(f32_slice_to_bf16_bytes(&vals))
            }
        }
    }

    /// Loads a tensor into an `F32` device buffer across SafeTensors and GGUF after verifying
    /// exact total element count.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or upload failure.
    pub fn load_f32_by_elems(&self, name: &str, expected_elems: usize) -> Result<B::Buffer> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_f32_by_elems(name, expected_elems),
            WeightSource::Gguf(_) => {
                let vals = self.load_f32_vec(name, expected_elems)?;
                Ok(self.dev.device_buffer_from_slice(&vals)?)
            }
        }
    }

    /// Loads a tensor into a `BF16` device buffer across SafeTensors and GGUF after verifying
    /// exact total element count.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, element-count/byte mismatch,
    /// unsupported dtype, or upload failure.
    pub fn load_bf16_by_elems(&self, name: &str, expected_elems: usize) -> Result<B::Buffer> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_bf16_by_elems(name, expected_elems),
            WeightSource::Gguf(repo) => {
                validate_gguf_elems(repo, name, expected_elems)?;
                let (_, buf) = repo.load_bf16_buffer(self.dev.as_ref(), name)?;
                Ok(buf)
            }
        }
    }

    /// Loads a 1D `[dim]` BF16 RMSNorm/LayerNorm weight vector across SafeTensors and GGUF,
    /// optionally folding `1.0 + w` on host (for Gemma / Qwen3.5 zero-centered norm weights).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, or unsupported
    /// dtype.
    pub fn load_norm_bf16(&self, name: &str, dim: usize, add_one: bool) -> Result<B::Buffer> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_norm_bf16(name, dim, add_one),
            WeightSource::Gguf(_) => {
                if !add_one {
                    return self.load_bf16_auto(name, &[dim]);
                }
                let vals = self.load_f32_auto(name, &[dim])?;
                let out: Vec<u16> = vals
                    .into_iter()
                    .map(|v| bf16::from_f32(v + 1.0).to_bits())
                    .collect();
                Ok(self.dev.device_buffer_from_slice(&out)?)
            }
        }
    }

    /// Loads an optional 1D `[dim]` BF16 bias vector, returning `Ok(None)` when `name` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] when `name` exists but fails shape/byte/dtype validation.
    pub fn load_optional_bias_bf16(&self, name: &str, dim: usize) -> Result<Option<B::Buffer>> {
        if !self.contains(name) {
            return Ok(None);
        }
        self.load_bf16_auto(name, &[dim]).map(Some)
    }

    /// Loads an optional 1D `[dim]` FP32 bias vector, returning `Ok(None)` when `name` is absent.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] when `name` exists but fails shape/byte/dtype validation.
    pub fn load_optional_bias_f32(&self, name: &str, dim: usize) -> Result<Option<B::Buffer>> {
        if !self.contains(name) {
            return Ok(None);
        }
        self.load_f32(name, &[dim]).map(Some)
    }

    /// Loads an MLX affine quantized tensor triplet (`{prefix}.weight`, `{prefix}.scales`,
    /// `{prefix}.biases`) into a [`QuantWeight<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on invalid quantization geometry, missing tensors,
    /// byte-size/element mismatches, GPU upload failures, or non-SafeTensors source.
    pub fn load_mlx_quant_weight(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<QuantWeight<B>> {
        self.require_safetensors_ref("load_mlx_quant_weight")?
            .load_mlx_quant_weight(prefix, out_dim, in_dim, bits, group_size)
    }

    /// Loads a 2D linear projection `[out_dim, in_dim]` into [`SharedLinearWeight<B>`] across
    /// SafeTensors (auto-detecting MLX affine triplets vs dense weights) and GGUF.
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
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_linear(
                prefix,
                out_dim,
                in_dim,
                quant_override,
                allow_marlin_override,
            ),
            WeightSource::Gguf(_) => {
                let weight_key = format!("{prefix}.weight");
                let resolved_key = if self.contains(&weight_key) {
                    weight_key
                } else if self.contains(prefix) {
                    prefix.to_owned()
                } else {
                    return Err(ModelKitError::MissingTensor { name: weight_key });
                };
                let vals = self.load_f32_auto(&resolved_key, &[out_dim, in_dim])?;
                let bf16_bytes = f32_slice_to_bf16_bytes(&vals);
                let quant_bits = quant_override.unwrap_or(self.default_quant);
                let allow_marlin = allow_marlin_override.unwrap_or(self.allow_marlin);
                Ok(SharedLinearWeight::from_bf16_bytes(
                    self.dev.as_ref(),
                    &bf16_bytes,
                    out_dim,
                    in_dim,
                    quant_bits,
                    allow_marlin,
                )?)
            }
        }
    }

    /// Loads a 2D dense linear weight `[out_dim, in_dim]` as a [`SharedLinearWeight::Bf16`]
    /// seamlessly across both SafeTensors and GGUF without load-time re-quantization.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype,
    /// or GPU upload failure.
    pub fn load_linear_bf16(
        &self,
        name: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<SharedLinearWeight<B>> {
        match &self.source {
            WeightSource::Safetensors(repo) => WeightLoaderRef {
                dev: self.dev.as_ref(),
                repo,
                default_quant: self.default_quant,
                allow_marlin: self.allow_marlin,
            }
            .load_linear_bf16(name, out_dim, in_dim),
            WeightSource::Gguf(_) => {
                let vals = self.load_f32_auto(name, &[out_dim, in_dim])?;
                let bf16_bytes = f32_slice_to_bf16_bytes(&vals);
                Ok(SharedLinearWeight::from_bf16_bytes(
                    self.dev.as_ref(),
                    &bf16_bytes,
                    out_dim,
                    in_dim,
                    LoadTimeQuantBits::None,
                    false,
                )?)
            }
        }
    }

    /// Loads a native packed 2D GGUF quantized weight `[out_dim, in_dim]` directly onto the
    /// device without host dequantization (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
    /// `IQ4_NL`, `IQ4_XS`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] if not GGUF-backed, tensor is missing, row-major shape
    /// mismatches `[out_dim, in_dim]`, GGML type has no fused GPU kernel, or GPU upload fails.
    pub fn load_gguf_weight(
        &self,
        name: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<GgufWeight<B>> {
        let repo = self.require_gguf_repo("load_gguf_weight")?;
        let info = validate_gguf_shape(repo, name, &[out_dim, in_dim])?;
        if !info.ggml_type.has_fused_gpu_kernel() {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: info.ggml_type.name().to_owned(),
            });
        }
        Ok(GgufWeight::from_gguf_repo(self.dev.as_ref(), repo, name)?)
    }

    /// Loads a 2D block-scaled FP8 (`F8_E4M3`, typically `128×128`) SafeTensors weight and its
    /// `scale_inv` grid `[ceil(out_dim / block_n), ceil(in_dim / block_k)]` into a
    /// [`BlockFp8Weight<B>`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on non-SafeTensors source, invalid geometry, missing
    /// tensors, shape/byte/dtype mismatches, or GPU upload failure.
    pub fn load_block_fp8_weight(
        &self,
        weight_name: &str,
        scale_name: &str,
        out_dim: usize,
        in_dim: usize,
        block_n: usize,
        block_k: usize,
    ) -> Result<BlockFp8Weight<B>> {
        self.require_safetensors_ref("load_block_fp8_weight")?
            .load_block_fp8_weight(weight_name, scale_name, out_dim, in_dim, block_n, block_k)
    }

    /// Loads an AutoAWQ 4-bit quantized SafeTensors linear projection (`qweight`, `scales`,
    /// `qzeros`), repacking into native affine Q4 (or CUDA SM80+ Marlin tiles when enabled).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on non-SafeTensors source, invalid group geometry,
    /// missing tensors, shape/byte/dtype mismatches, or GPU upload failure.
    pub fn load_awq_linear(
        &self,
        qweight: &str,
        scales: &str,
        qzeros: &str,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<SharedLinearWeight<B>> {
        self.require_safetensors_ref("load_awq_linear")?
            .load_awq_linear(qweight, scales, qzeros, out_dim, in_dim, group_size)
    }

    /// Loads an AutoGPTQ / GPTQModel 4-bit quantized SafeTensors linear projection (`qweight`,
    /// `scales`, optional `qzeros`, optional `g_idx`), repacking into native affine Q4 (or CUDA
    /// SM80+ Marlin tiles when enabled).
    ///
    /// # Errors
    ///
    /// Returns [`crate::ModelKitError`] on non-SafeTensors source, invalid group geometry,
    /// missing tensors, shape/byte/dtype mismatches, out-of-range `g_idx`, or GPU upload failure.
    #[allow(clippy::too_many_arguments)]
    pub fn load_gptq_linear(
        &self,
        qweight: &str,
        scales: &str,
        qzeros: Option<&str>,
        g_idx: Option<&str>,
        zero_offset: GptqZeroOffset,
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> Result<SharedLinearWeight<B>> {
        self.require_safetensors_ref("load_gptq_linear")?
            .load_gptq_linear(
                qweight,
                scales,
                qzeros,
                g_idx,
                zero_offset,
                out_dim,
                in_dim,
                group_size,
            )
    }
}
