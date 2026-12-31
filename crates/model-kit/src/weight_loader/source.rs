//! Multi-format checkpoint weight source (`WeightSource`) unifying SafeTensors and GGUF v2/v3
//! repositories behind a single validated abstraction (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]

use std::path::Path;

use tensa_core::{GgufRepo, GgufTensorInfo, SafetensorsRepo};

use crate::{
    error::{ModelKitError, Result},
    hub::{discover_gguf_shards, is_gguf_checkpoint_path},
};

/// Multi-format checkpoint repository unifying direct-`pread` [`SafetensorsRepo`] and
/// [`GgufRepo`] checkpoints (`clade:RFC-176`, `clade:DES-603`).
#[derive(Debug)]
#[non_exhaustive]
pub enum WeightSource {
    /// Single-file or sharded SafeTensors checkpoint repository.
    Safetensors(SafetensorsRepo),
    /// Single-file or multi-shard GGUF v2/v3 checkpoint repository.
    Gguf(GgufRepo),
}

impl From<SafetensorsRepo> for WeightSource {
    fn from(repo: SafetensorsRepo) -> Self {
        Self::Safetensors(repo)
    }
}

impl From<GgufRepo> for WeightSource {
    fn from(repo: GgufRepo) -> Self {
        Self::Gguf(repo)
    }
}

impl WeightSource {
    /// Opens a SafeTensors file or checkpoint directory.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if the path does not exist or the SafeTensors headers are
    /// invalid.
    pub fn open_safetensors(path: &Path) -> Result<Self> {
        if path.is_file() {
            Ok(Self::Safetensors(SafetensorsRepo::open_file(path)?))
        } else if path.is_dir() {
            Ok(Self::Safetensors(SafetensorsRepo::open(path)?))
        } else {
            Err(ModelKitError::InvalidInput(format!(
                "SafeTensors path does not exist: {}",
                path.display()
            )))
        }
    }

    /// Opens a GGUF file or checkpoint directory (automatically filtering out companion
    /// `mmproj*` / `dflash*` / `mtp*` files and discovering sibling split shards).
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if no main `.gguf` shards exist or any shard header is invalid.
    pub fn open_gguf(path: &Path) -> Result<Self> {
        let shards = discover_gguf_shards(path)?;
        Ok(Self::Gguf(GgufRepo::open_files(&shards)?))
    }

    /// Auto-detects checkpoint format at `path`: opens as [`WeightSource::Gguf`] when `path` is a
    /// `.gguf` file or a GGUF directory (excluding companion artifacts), otherwise opens as
    /// [`WeightSource::Safetensors`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError`] if `path` does not exist or cannot be opened in either format.
    pub fn open_auto(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Err(ModelKitError::InvalidInput(format!(
                "checkpoint path does not exist: {}",
                path.display()
            )));
        }
        if is_gguf_checkpoint_path(path) {
            Self::open_gguf(path)
        } else {
            Self::open_safetensors(path)
        }
    }

    /// Total number of tensors indexed across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Safetensors(repo) => repo.len(),
            Self::Gguf(repo) => repo.len(),
        }
    }

    /// Returns `true` when zero tensors are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when tensor `name` is present in this checkpoint.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        match self {
            Self::Safetensors(repo) => repo.contains(name),
            Self::Gguf(repo) => repo.contains(name),
        }
    }

    /// Returns the underlying [`SafetensorsRepo`] if this source is SafeTensors-backed.
    #[must_use]
    pub const fn as_safetensors(&self) -> Option<&SafetensorsRepo> {
        match self {
            Self::Safetensors(repo) => Some(repo),
            Self::Gguf(_) => None,
        }
    }

    /// Returns the underlying [`GgufRepo`] if this source is GGUF-backed.
    #[must_use]
    pub const fn as_gguf(&self) -> Option<&GgufRepo> {
        match self {
            Self::Safetensors(_) => None,
            Self::Gguf(repo) => Some(repo),
        }
    }

    /// Returns `true` when backed by SafeTensors.
    #[must_use]
    pub const fn is_safetensors(&self) -> bool {
        matches!(self, Self::Safetensors(_))
    }

    /// Returns `true` when backed by GGUF.
    #[must_use]
    pub const fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_))
    }

    /// Returns the canonical row-major shape of tensor `name` if present.
    ///
    /// For GGUF tensors, dimensions are returned in row-major order via
    /// [`GgufTensorInfo::row_major_shape`] (e.g. GGUF `[K, N]` is returned as `[N, K]`, matching
    /// SafeTensors / PyTorch / Tensa conventions).
    #[must_use]
    pub fn tensor_shape(&self, name: &str) -> Option<Vec<usize>> {
        match self {
            Self::Safetensors(repo) => repo.meta(name).map(|m| m.shape.clone()),
            Self::Gguf(repo) => repo.meta(name).map(GgufTensorInfo::row_major_shape),
        }
    }

    /// Returns the first candidate tensor key present in this checkpoint.
    ///
    /// # Errors
    ///
    /// Returns [`ModelKitError::MissingTensor`] if `candidates` is empty or none exist.
    pub fn resolve_candidate<'a>(&self, candidates: &[&'a str]) -> Result<&'a str> {
        for &name in candidates {
            if self.contains(name) {
                return Ok(name);
            }
        }
        Err(ModelKitError::MissingTensor {
            name: candidates.join(" | "),
        })
    }
}

pub(super) fn require_gguf_info<'a>(repo: &'a GgufRepo, name: &str) -> Result<&'a GgufTensorInfo> {
    repo.meta(name).ok_or_else(|| ModelKitError::MissingTensor {
        name: name.to_owned(),
    })
}

pub(super) fn validate_gguf_shape<'a>(
    repo: &'a GgufRepo,
    name: &str,
    expected_shape: &[usize],
) -> Result<&'a GgufTensorInfo> {
    let info = require_gguf_info(repo, name)?;
    let actual = info.row_major_shape();
    if actual.as_slice() != expected_shape {
        return Err(ModelKitError::ShapeMismatch {
            name: name.to_owned(),
            expected: expected_shape.to_vec(),
            actual,
        });
    }
    Ok(info)
}

pub(super) fn validate_gguf_shape_any<'a>(
    repo: &'a GgufRepo,
    name: &str,
    allowed: &[&[usize]],
) -> Result<&'a GgufTensorInfo> {
    if allowed.is_empty() {
        return Err(ModelKitError::InvalidInput(format!(
            "allowed shapes must not be empty for tensor '{name}'"
        )));
    }
    let info = require_gguf_info(repo, name)?;
    let actual = info.row_major_shape();
    if !allowed.contains(&actual.as_slice()) {
        return Err(ModelKitError::ShapeMismatch {
            name: name.to_owned(),
            expected: allowed.first().map_or_else(Vec::new, |s| (*s).to_vec()),
            actual,
        });
    }
    Ok(info)
}

pub(super) fn validate_gguf_elems<'a>(
    repo: &'a GgufRepo,
    name: &str,
    expected_elems: usize,
) -> Result<&'a GgufTensorInfo> {
    let info = require_gguf_info(repo, name)?;
    let actual_elems = usize::try_from(info.num_elements()).map_err(|_| {
        ModelKitError::InvalidInput(format!(
            "element count overflow for GGUF tensor '{name}' with dims {:?}",
            info.gguf_dims
        ))
    })?;
    if actual_elems != expected_elems {
        return Err(ModelKitError::ShapeMismatch {
            name: name.to_owned(),
            expected: vec![expected_elems],
            actual: info.row_major_shape(),
        });
    }
    Ok(info)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod tests {
    use super::*;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn minimal_gguf_with_f32_tensor(name: &str, cols: u64, rows: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes());
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut out, "qwen4exp");

        push_str(&mut out, name);
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&cols.to_le_bytes());
        out.extend_from_slice(&rows.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes()); // F32
        out.extend_from_slice(&0_u64.to_le_bytes());
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let elems = (cols * rows) as usize;
        for i in 0..elems {
            out.extend_from_slice(&(i as f32).to_le_bytes());
        }
        out
    }

    #[test]
    fn test_should_open_auto_gguf_and_expose_row_major_shape() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("model.gguf"),
            minimal_gguf_with_f32_tensor("blk.0.w", 8, 4),
        )
        .expect("write");
        let src = WeightSource::open_auto(dir.path()).expect("open_auto");
        assert!(src.is_gguf());
        assert!(!src.is_safetensors());
        assert_eq!(src.len(), 1);
        assert!(!src.is_empty());
        assert!(src.contains("blk.0.w"));
        assert_eq!(src.tensor_shape("blk.0.w"), Some(vec![4, 8]));
        assert_eq!(
            src.resolve_candidate(&["missing", "blk.0.w"]).ok(),
            Some("blk.0.w")
        );
        assert!(src.as_gguf().is_some());
        assert!(src.as_safetensors().is_none());
    }
}
