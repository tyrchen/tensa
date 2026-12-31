//! Borrowed backend-generic weight loader (`WeightLoaderRef<'a, B>`).
#![forbid(unsafe_code)]

use std::fmt;

use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, QuantWeight, SafetensorsRepo, ShardTensorMeta};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use super::repo_io::{
    read_bf16_bytes, read_f32_vec, require_meta, resolve_candidate, to_bf16_bytes, validate_elems,
    validate_shape_any, validate_tensor,
};
use crate::error::{ModelKitError, Result};

/// Borrowed view over a target compute backend `&B` and opened [`SafetensorsRepo`].
///
/// Enables model loaders that receive `(&B, &SafetensorsRepo)` references to reuse every typed
/// validation, conversion, and quantization helper in [`super::ModelWeightLoader<B>`] without
/// cloning `Arc<B>` or reopening the checkpoint.
pub struct WeightLoaderRef<'a, B: Backend> {
    pub(super) dev: &'a B,
    pub(super) repo: &'a SafetensorsRepo,
    pub(super) default_quant: LoadTimeQuantBits,
    pub(super) allow_marlin: bool,
}

impl<B: Backend> Clone for WeightLoaderRef<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for WeightLoaderRef<'_, B> {}

impl<B: Backend> fmt::Debug for WeightLoaderRef<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightLoaderRef")
            .field("device", &self.dev.device_name())
            .field("tensors", &self.repo.len())
            .field("default_quant", &self.default_quant)
            .field("allow_marlin", &self.allow_marlin)
            .finish()
    }
}

impl<'a, B: Backend> WeightLoaderRef<'a, B> {
    /// Creates a borrowed weight loader targeting `dev` and reading from `repo`.
    #[must_use]
    pub const fn new(dev: &'a B, repo: &'a SafetensorsRepo) -> Self {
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
    pub const fn dev(&self) -> &'a B {
        self.dev
    }

    /// Borrows the underlying [`SafetensorsRepo`].
    #[must_use]
    pub const fn repo(&self) -> &'a SafetensorsRepo {
        self.repo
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
    pub fn meta(&self, name: &str) -> Option<&'a ShardTensorMeta> {
        self.repo.meta(name)
    }

    /// Resolves the first tensor key in `candidates` that exists in the checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::MissingTensor`] if none of `candidates` exist.
    pub fn resolve_candidate<'b>(&self, candidates: &[&'b str]) -> Result<&'b str> {
        resolve_candidate(self.repo, candidates)
    }

    /// Returns metadata for `name` or [`ModelKitError::MissingTensor`] if absent.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::MissingTensor`] if `name` is absent.
    pub fn require_meta(&self, name: &str) -> Result<&'a ShardTensorMeta> {
        require_meta(self.repo, name)
    }

    /// Validates exact tensor shape and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::MissingTensor`], [`ModelKitError::ShapeMismatch`],
    /// [`ModelKitError::ByteSizeMismatch`], or [`ModelKitError::UnsupportedDtype`].
    pub fn validate_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<&'a ShardTensorMeta> {
        validate_tensor(self.repo, name, expected_shape)
    }

    /// Validates that `name` matches at least one shape in `allowed` and has an exact byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::InvalidInput`], [`ModelKitError::MissingTensor`],
    /// [`ModelKitError::ShapeMismatch`], [`ModelKitError::ByteSizeMismatch`], or
    /// [`ModelKitError::UnsupportedDtype`].
    pub fn validate_shape_any(
        &self,
        name: &str,
        allowed: &[&[usize]],
    ) -> Result<&'a ShardTensorMeta> {
        validate_shape_any(self.repo, name, allowed)
    }

    /// Loads raw tensor bytes directly into a device buffer after validating exact
    /// `expected_dtype`, `expected_shape`, and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, dtype/shape/byte mismatch, or upload failure.
    pub fn load_raw(
        &self,
        name: &str,
        expected_dtype: StDtype,
        expected_shape: &[usize],
    ) -> Result<B::Buffer> {
        let meta = self.validate_tensor(name, expected_shape)?;
        if meta.dtype != expected_dtype {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        let (_, buf) = self.repo.load_buffer(self.dev, name)?;
        Ok(buf)
    }

    /// Loads a `BF16` device buffer (accepting `BF16`, `F16`, `F32`, or `F8_E4M3` source tensors)
    /// after verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_bf16(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.load_bf16_any(&[name], &[expected_shape])
    }

    /// Resolves the first candidate in `candidates`, validates its shape against `allowed_shapes`,
    /// and loads it as a `BF16` device buffer (converting `F16`/`F32`/`F8_E4M3` when needed).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing candidate, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_bf16_any(
        &self,
        candidates: &[&str],
        allowed_shapes: &[&[usize]],
    ) -> Result<B::Buffer> {
        let name = resolve_candidate(self.repo, candidates)?;
        let meta = validate_shape_any(self.repo, name, allowed_shapes)?;
        if !matches!(
            meta.dtype,
            StDtype::BF16 | StDtype::F16 | StDtype::F32 | StDtype::F8_E4M3
        ) {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        Ok(self.repo.load_bf16_converting(self.dev, name)?)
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
            let (_, buf) = self.repo.load_buffer(self.dev, name)?;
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
        Ok(self.dev.device_buffer_from_slice(&out_u16)?)
    }

    /// Loads an `F32` device buffer (accepting `F32`, `BF16`, `F16`, or `F8_E4M3` source tensors)
    /// after verifying exact `expected_shape` and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_f32(&self, name: &str, expected_shape: &[usize]) -> Result<B::Buffer> {
        self.load_f32_any(&[name], &[expected_shape])
    }

    /// Resolves the first candidate in `candidates`, validates its shape against `allowed_shapes`,
    /// and loads it as an `F32` device buffer (converting `BF16`/`F16`/`F8_E4M3` when needed).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing candidate, shape/byte mismatch, unsupported dtype, or
    /// upload failure.
    pub fn load_f32_any(
        &self,
        candidates: &[&str],
        allowed_shapes: &[&[usize]],
    ) -> Result<B::Buffer> {
        let name = resolve_candidate(self.repo, candidates)?;
        let meta = validate_shape_any(self.repo, name, allowed_shapes)?;
        if !matches!(
            meta.dtype,
            StDtype::F32 | StDtype::BF16 | StDtype::F16 | StDtype::F8_E4M3
        ) {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        Ok(self.repo.load_f32_buffer(self.dev, name)?)
    }

    /// Loads a floating-point tensor (`F32`, `BF16`, `F16`, or `F8_E4M3`) into host `Vec<f32>`
    /// after verifying exact total element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, element-count/byte mismatch, unsupported
    /// dtype, or I/O failure.
    pub fn load_f32_vec(&self, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
        read_f32_vec(self.repo, name, expected_elems)
    }

    /// Loads a floating-point tensor (`BF16`, `F16`, or `F32`) into packed little-endian `BF16`
    /// host bytes after verifying exact total element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, element-count/byte mismatch, unsupported
    /// dtype, or I/O failure.
    pub fn load_bf16_bytes(&self, name: &str, expected_elems: usize) -> Result<Vec<u8>> {
        read_bf16_bytes(self.repo, name, expected_elems)
    }

    /// Loads a floating-point tensor (`F32`, `BF16`, `F16`, or `F8_E4M3`) into an `F32` device
    /// buffer after verifying exact total element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, element-count/byte mismatch, unsupported
    /// dtype, or upload failure.
    pub fn load_f32_by_elems(&self, name: &str, expected_elems: usize) -> Result<B::Buffer> {
        let meta = validate_elems(self.repo, name, expected_elems)?;
        if meta.dtype == StDtype::F32 {
            let (_, buf) = self.repo.load_buffer(self.dev, name)?;
            return Ok(buf);
        }
        let vals = read_f32_vec(self.repo, name, expected_elems)?;
        Ok(self.dev.device_buffer_from_slice(&vals)?)
    }

    /// Loads a floating-point tensor (`BF16`, `F16`, or `F32`) into a `BF16` device buffer after
    /// verifying exact total element count and byte length.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on missing tensor, element-count/byte mismatch, unsupported
    /// dtype, or upload failure.
    pub fn load_bf16_by_elems(&self, name: &str, expected_elems: usize) -> Result<B::Buffer> {
        let meta = validate_elems(self.repo, name, expected_elems)?;
        if meta.dtype == StDtype::BF16 {
            let (_, buf) = self.repo.load_buffer(self.dev, name)?;
            return Ok(buf);
        }
        let bf16_bytes = read_bf16_bytes(self.repo, name, expected_elems)?;
        Ok(self.dev.device_buffer_from_slice(&bf16_bytes)?)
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
            return Ok(self.dev.device_buffer_from_slice(&out)?);
        }
        if !matches!(meta.dtype, StDtype::BF16 | StDtype::F32) {
            return Err(ModelKitError::UnsupportedDtype {
                name: name.to_owned(),
                dtype: meta.dtype_str().to_owned(),
            });
        }
        Ok(self.repo.load_bf16_norm_weight(self.dev, name, add_one)?)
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

    /// Loads an MLX affine quantized tensor triplet (`{prefix}.weight`, `{prefix}.scales`,
    /// `{prefix}.biases`) into a [`QuantWeight<B>`].
    ///
    /// Supports both 2D projections (`[out_dim, packed_cols]`) and 3D pre-stacked expert tensors
    /// (`[E, per_expert_out, packed_cols]` with `out_dim = E * per_expert_out`) by validating
    /// quantization geometry, exact packed weight byte length, and exact BF16 scale/bias element
    /// counts.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] on invalid quantization geometry (`bits`, `group_size`, overflow),
    /// missing tensors, byte-size/element mismatches, or GPU upload failures.
    pub fn load_mlx_quant_weight(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
    ) -> Result<QuantWeight<B>> {
        if out_dim == 0 || in_dim == 0 {
            return Err(ModelKitError::InvalidInput(format!(
                "MLX quant dims must be > 0 for '{prefix}' (out_dim={out_dim}, in_dim={in_dim})"
            )));
        }
        if !matches!(bits, 4 | 5 | 6 | 8) {
            return Err(ModelKitError::InvalidInput(format!(
                "unsupported MLX quant bit width {bits} for '{prefix}'"
            )));
        }
        let gs = group_size as usize;
        if gs == 0 || !in_dim.is_multiple_of(gs) {
            return Err(ModelKitError::InvalidInput(format!(
                "in_dim ({in_dim}) is not divisible by group_size ({group_size}) for '{prefix}'"
            )));
        }
        let out_u32 = u32::try_from(out_dim).map_err(|_| {
            ModelKitError::InvalidInput(format!("out_dim ({out_dim}) exceeds u32 for '{prefix}'"))
        })?;
        let in_u32 = u32::try_from(in_dim).map_err(|_| {
            ModelKitError::InvalidInput(format!("in_dim ({in_dim}) exceeds u32 for '{prefix}'"))
        })?;
        let total_bits = out_dim
            .checked_mul(in_dim)
            .and_then(|n| n.checked_mul(bits as usize))
            .ok_or_else(|| {
                ModelKitError::InvalidInput(format!("MLX packed size overflow for '{prefix}'"))
            })?;
        if !total_bits.is_multiple_of(8) {
            return Err(ModelKitError::InvalidInput(format!(
                "MLX packed bit length ({total_bits}) is not byte-aligned for '{prefix}'"
            )));
        }
        let expected_w_bytes = total_bits / 8;
        let groups = in_dim / gs;
        let sb_elems = out_dim.checked_mul(groups).ok_or_else(|| {
            ModelKitError::InvalidInput(format!("MLX scales/biases overflow for '{prefix}'"))
        })?;

        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");

        let w_meta = require_meta(self.repo, &w_name)?;
        if w_meta.len_bytes != expected_w_bytes {
            return Err(ModelKitError::ByteSizeMismatch {
                name: w_name,
                expected: expected_w_bytes,
                actual: w_meta.len_bytes,
            });
        }
        let scales = self.load_bf16_by_elems(&s_name, sb_elems)?;
        let biases = self.load_bf16_by_elems(&b_name, sb_elems)?;
        let (_, w_q) = self.repo.load_buffer(self.dev, &w_name)?;

        Ok(QuantWeight {
            w_q,
            scales,
            biases,
            out_dim: out_u32,
            in_dim: in_u32,
            bits,
            group_size,
        })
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
            self.dev,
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
        let w_meta = require_meta(self.repo, weight_key)?;
        let s_meta = require_meta(self.repo, scales_key)?;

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
            self.dev,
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
        to_bf16_bytes(name, meta.dtype, &raw)
    }
}
