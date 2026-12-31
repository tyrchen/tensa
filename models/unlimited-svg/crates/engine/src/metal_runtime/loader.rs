//! Direct-`pread` safetensors weight loader for `baidu/Unlimited-SVG` backed by the shared
//! [`tensa_core::SafetensorsRepo`] (`clade:DES-401`, `clade:RFC-109`).

use std::path::{Path, PathBuf};

use tensa_core::{SafetensorsRepo, ShardTensorMeta};

use crate::metal_runtime::{
    buffer::MetalBuffer,
    context::MetalContext,
    error::{MetalError, Result},
};

/// Parsed metadata for a single tensor in a `.safetensors` file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Safetensors dtype string (e.g. `"BF16"`, `"F32"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset in the `.safetensors` file.
    pub file_offset: u64,
    /// Byte length of the raw tensor payload.
    pub byte_len: usize,
}

impl From<&ShardTensorMeta> for TensorInfo {
    fn from(meta: &ShardTensorMeta) -> Self {
        Self {
            dtype: meta.dtype_str().to_owned(),
            shape: meta.shape.clone(),
            file_offset: meta.file_offset as u64,
            byte_len: meta.len_bytes,
        }
    }
}

/// Direct-`pread` reader for a `.safetensors` checkpoint file.
#[derive(Debug)]
pub struct SafetensorsReader {
    path: PathBuf,
    repo: SafetensorsRepo,
}

impl SafetensorsReader {
    /// Opens a `.safetensors` file and parses only its JSON header via [`SafetensorsRepo`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Io`] or [`MetalError::WeightLoad`] if header parsing fails.
    pub fn open(path: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open_file(path)
            .map_err(|err| MetalError::WeightLoad(err.to_string()))?;
        Ok(Self {
            path: path.to_path_buf(),
            repo,
        })
    }

    /// Path to the backing `.safetensors` file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Total number of tensors in this checkpoint.
    #[must_use]
    pub fn len(&self) -> usize {
        self.repo.len()
    }

    /// Returns `true` if no tensors were parsed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.repo.is_empty()
    }

    /// Looks up metadata for a named tensor.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::WeightLoad`] if missing.
    pub fn info(&self, name: &str) -> Result<TensorInfo> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| MetalError::WeightLoad(format!("missing tensor '{name}'")))?;
        Ok(TensorInfo::from(meta))
    }

    /// Reads a tensor's raw bytes into a host `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::WeightLoad`] or [`MetalError::Io`].
    pub fn read_raw_bytes(&self, name: &str) -> Result<(TensorInfo, Vec<u8>)> {
        let (meta, raw) = self
            .repo
            .read_vec(name)
            .map_err(|err| MetalError::WeightLoad(err.to_string()))?;
        Ok((TensorInfo::from(meta), raw))
    }

    /// Reads a float (`BF16`, `F16`, `F32`, or `F8_E4M3`) tensor into host `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::WeightLoad`] if missing or unsupported dtype.
    pub fn read_f32(&self, name: &str) -> Result<(TensorInfo, Vec<f32>)> {
        let info = self.info(name)?;
        let out = self
            .repo
            .load_f32_vec(name)
            .map_err(|err| MetalError::WeightLoad(err.to_string()))?;
        Ok((info, out))
    }

    /// Directly `pread`s (or zero-copy maps on Apple Silicon) a `BF16` tensor straight into a
    /// host-visible Metal/CUDA GPU buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if the tensor is missing, wrong dtype, or allocation fails.
    pub fn load_bf16_buffer(
        &self,
        ctx: &MetalContext,
        name: &str,
    ) -> Result<(TensorInfo, MetalBuffer)> {
        let info = self.info(name)?;
        if info.dtype != "BF16" {
            return Err(MetalError::WeightLoad(format!(
                "expected BF16 for '{name}', found {}",
                info.dtype
            )));
        }
        let (_, buf) = self
            .repo
            .load_buffer(ctx.shared().as_ref(), name)
            .map_err(|err| MetalError::WeightLoad(err.to_string()))?;
        Ok((info, buf))
    }

    /// Directly `pread`s `count` per-expert tensors in parallel into ONE contiguous stacked
    /// host-visible GPU buffer of shape `[count, rows, cols]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if any expert tensor is missing or mismatched in byte size.
    pub fn load_stacked_bf16_experts(
        &self,
        ctx: &MetalContext,
        names: &[String],
    ) -> Result<(Vec<usize>, MetalBuffer)> {
        let first_name = names
            .first()
            .ok_or_else(|| MetalError::WeightLoad("empty expert tensor list".to_owned()))?;
        let first = self.info(first_name)?;
        if first.dtype != "BF16" {
            return Err(MetalError::WeightLoad(format!(
                "expected BF16 for '{first_name}', found {}",
                first.dtype
            )));
        }
        let elem_bytes = first.byte_len;
        for name in names.iter().skip(1) {
            let info = self.info(name)?;
            if info.byte_len != elem_bytes || info.dtype != "BF16" {
                return Err(MetalError::WeightLoad(format!(
                    "expert tensor '{name}' shape/dtype mismatch (expected {elem_bytes}B BF16)"
                )));
            }
        }
        let buf = self
            .repo
            .load_concat_parallel(ctx.shared().as_ref(), names)
            .map_err(|err| MetalError::WeightLoad(err.to_string()))?;

        let mut stacked_shape = Vec::with_capacity(first.shape.len() + 1);
        stacked_shape.push(names.len());
        stacked_shape.extend_from_slice(&first.shape);
        Ok((stacked_shape, buf))
    }
}
