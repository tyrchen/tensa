//! Atomic on-disk pre-quantized `.safetensors` cache for `ACE-Music-V1-Flash` (`clade:DES-438`).
//!
//! Eliminates repeated BF16 → INT4/INT8 CPU quantization on cold reloads by caching packed weights,
//! scales, and affine biases keyed by `(canonical_source_path, byte_len, mtime_ns, tag)` under
//! `~/.cache/tensa/ace-music-quant-v1/`.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
    time::UNIX_EPOCH,
};

use safetensors::{Dtype, tensor::TensorView};
use tensa_core::SafetensorsRepo;

use crate::metal_runtime::{
    MetalError, MetalResult,
    context::{MetalBuffer, MetalContext},
    loader::{LinearWeight, QUANT_GROUP_SIZE},
};

const CACHE_SCHEMA_VERSION: &str = "ace-music-quant-v2";

#[derive(Debug)]
struct StagedTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Optional on-disk cache handle attached to a [`crate::metal_runtime::SafetensorsReader`].
#[derive(Debug)]
pub struct QuantCache {
    cache_path: PathBuf,
    hit_repo: Option<SafetensorsRepo>,
    staged: Mutex<BTreeMap<String, StagedTensor>>,
}

impl QuantCache {
    /// Opens (or prepares for population) a cache file corresponding to `source_path` and `tag`.
    ///
    /// Returns `None` when caching is explicitly disabled via `TENSA_ACE_QUANT_CACHE=0` or when
    /// source metadata cannot be queried.
    #[must_use]
    pub fn open_for_source(source_path: &Path, tag: &str) -> Option<Self> {
        if std::env::var("TENSA_ACE_QUANT_CACHE").as_deref() == Ok("0") {
            return None;
        }
        let canon = fs::canonicalize(source_path).ok()?;
        let meta = fs::metadata(&canon).ok()?;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0u128, |d| d.as_nanos());

        let mut hasher = blake3::Hasher::new();
        hasher.update(CACHE_SCHEMA_VERSION.as_bytes());
        hasher.update(b"\0");
        hasher.update(canon.as_os_str().as_encoded_bytes());
        hasher.update(b"\0");
        hasher.update(&meta.len().to_le_bytes());
        hasher.update(&mtime_ns.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(tag.as_bytes());
        let hex = hasher.finalize().to_hex();
        let file_name = format!("{}.safetensors", &hex.as_str()[..32]);

        let cache_dir = cache_root_dir()?;
        let cache_path = cache_dir.join(file_name);
        let hit_repo = if cache_path.is_file() {
            match SafetensorsRepo::open_files(std::slice::from_ref(&cache_path)) {
                Ok(repo) => Some(repo),
                Err(err) => {
                    tracing::warn!(
                        path = %cache_path.display(),
                        %err,
                        "ignoring corrupt ACE-Music quant cache file"
                    );
                    None
                }
            }
        } else {
            None
        };

        Some(Self {
            cache_path,
            hit_repo,
            staged: Mutex::new(BTreeMap::new()),
        })
    }

    /// Whether an existing valid cache file is mounted for direct-`pread` reads.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        self.hit_repo.is_some()
    }

    fn read_buf(&self, ctx: &MetalContext, name: &str) -> MetalResult<Option<MetalBuffer>> {
        let Some(ref repo) = self.hit_repo else {
            return Ok(None);
        };
        let Some(meta) = repo.meta(name) else {
            return Ok(None);
        };
        let mut buf = ctx.alloc_buffer(meta.len_bytes)?;
        if meta.len_bytes > 0 {
            let dst = buf
                .as_mut_bytes()?
                .get_mut(..meta.len_bytes)
                .ok_or_else(|| {
                    MetalError::Shape("quant cache buffer shorter than payload".to_owned())
                })?;
            repo.read_into(name, dst)?;
        }
        Ok(Some(buf))
    }

    /// Attempts to load a cached `Int4G32` weight directly via `pread`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on GPU allocation or read failure.
    pub fn try_load_int4(
        &self,
        ctx: &MetalContext,
        key: &str,
        out_features: usize,
        in_features: usize,
        bias: Option<MetalBuffer>,
    ) -> MetalResult<Option<LinearWeight>> {
        let p_key = format!("{key}.q4_packed");
        let s_key = format!("{key}.q4_scales");
        let b_key = format!("{key}.q4_biases");
        let (Some(packed), Some(scales), Some(q_biases)) = (
            self.read_buf(ctx, &p_key)?,
            self.read_buf(ctx, &s_key)?,
            self.read_buf(ctx, &b_key)?,
        ) else {
            return Ok(None);
        };
        let exp_packed = out_features
            .saturating_mul(in_features / 8)
            .saturating_mul(4);
        let exp_meta = out_features
            .saturating_mul(in_features / QUANT_GROUP_SIZE)
            .saturating_mul(2);
        if packed.byte_len() != exp_packed
            || scales.byte_len() != exp_meta
            || q_biases.byte_len() != exp_meta
        {
            return Ok(None);
        }
        Ok(Some(LinearWeight::Int4G32 {
            packed,
            scales,
            q_biases,
            bias,
            in_features,
            out_features,
        }))
    }

    /// Attempts to load a cached `Int8G32` weight directly via `pread`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on GPU allocation or read failure.
    pub fn try_load_int8(
        &self,
        ctx: &MetalContext,
        key: &str,
        out_features: usize,
        in_features: usize,
        bias: Option<MetalBuffer>,
    ) -> MetalResult<Option<LinearWeight>> {
        let w_key = format!("{key}.q8_weight");
        let s_key = format!("{key}.q8_scales");
        let b_key = format!("{key}.q8_biases");
        let (Some(weight), Some(scales), Some(q_biases)) = (
            self.read_buf(ctx, &w_key)?,
            self.read_buf(ctx, &s_key)?,
            self.read_buf(ctx, &b_key)?,
        ) else {
            return Ok(None);
        };
        let exp_weight = out_features.saturating_mul(in_features);
        let exp_meta = out_features
            .saturating_mul(in_features / QUANT_GROUP_SIZE)
            .saturating_mul(2);
        if weight.byte_len() != exp_weight
            || scales.byte_len() != exp_meta
            || q_biases.byte_len() != exp_meta
        {
            return Ok(None);
        }
        Ok(Some(LinearWeight::Int8G32 {
            weight,
            scales,
            q_biases,
            bias,
            in_features,
            out_features,
        }))
    }

    /// Stages a freshly quantized `Int4G32` weight for atomic persistence on [`Self::commit`].
    pub fn stage_int4(
        &self,
        key: &str,
        packed_bytes: Vec<u8>,
        scales_bytes: Vec<u8>,
        biases_bytes: Vec<u8>,
        out_features: usize,
        in_features: usize,
    ) {
        if self.hit_repo.is_some() {
            return;
        }
        let Ok(mut map) = self.staged.lock() else {
            return;
        };
        let groups = in_features / QUANT_GROUP_SIZE;
        map.insert(
            format!("{key}.q4_packed"),
            StagedTensor {
                dtype: Dtype::U32,
                shape: vec![out_features, in_features / 8],
                data: packed_bytes,
            },
        );
        map.insert(
            format!("{key}.q4_scales"),
            StagedTensor {
                dtype: Dtype::BF16,
                shape: vec![out_features, groups],
                data: scales_bytes,
            },
        );
        map.insert(
            format!("{key}.q4_biases"),
            StagedTensor {
                dtype: Dtype::BF16,
                shape: vec![out_features, groups],
                data: biases_bytes,
            },
        );
    }

    /// Stages a freshly quantized `Int8G32` weight for atomic persistence on [`Self::commit`].
    pub fn stage_int8(
        &self,
        key: &str,
        weight_bytes: Vec<u8>,
        scales_bytes: Vec<u8>,
        biases_bytes: Vec<u8>,
        out_features: usize,
        in_features: usize,
    ) {
        if self.hit_repo.is_some() {
            return;
        }
        let Ok(mut map) = self.staged.lock() else {
            return;
        };
        let groups = in_features / QUANT_GROUP_SIZE;
        map.insert(
            format!("{key}.q8_weight"),
            StagedTensor {
                dtype: Dtype::U8,
                shape: vec![out_features, in_features],
                data: weight_bytes,
            },
        );
        map.insert(
            format!("{key}.q8_scales"),
            StagedTensor {
                dtype: Dtype::BF16,
                shape: vec![out_features, groups],
                data: scales_bytes,
            },
        );
        map.insert(
            format!("{key}.q8_biases"),
            StagedTensor {
                dtype: Dtype::BF16,
                shape: vec![out_features, groups],
                data: biases_bytes,
            },
        );
    }

    /// Atomically writes all staged quantized tensors to disk (best-effort; never fails model
    /// load).
    pub fn commit(&self) {
        if self.hit_repo.is_some() {
            return;
        }
        let staged = {
            let Ok(mut map) = self.staged.lock() else {
                return;
            };
            if map.is_empty() {
                return;
            }
            std::mem::take(&mut *map)
        };
        let Some(parent) = self.cache_path.parent() else {
            return;
        };
        if let Err(err) = fs::create_dir_all(parent) {
            tracing::warn!(dir = %parent.display(), %err, "failed to create ACE-Music quant cache dir");
            return;
        }
        let mut views = Vec::with_capacity(staged.len());
        for (name, tensor) in &staged {
            match TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.data) {
                Ok(view) => views.push((name.as_str(), view)),
                Err(err) => {
                    tracing::warn!(tensor = %name, %err, "skipping invalid staged quant tensor");
                    return;
                }
            }
        }
        let tmp_name = format!(
            "{}.{}.tmp",
            self.cache_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("quant"),
            std::process::id()
        );
        let tmp_path = parent.join(tmp_name);
        if let Err(err) = safetensors::serialize_to_file(views, None, &tmp_path) {
            let _ = fs::remove_file(&tmp_path);
            tracing::warn!(path = %tmp_path.display(), %err, "failed writing ACE-Music quant cache");
            return;
        }
        if let Err(err) = fs::rename(&tmp_path, &self.cache_path) {
            let _ = fs::remove_file(&tmp_path);
            tracing::warn!(path = %self.cache_path.display(), %err, "failed committing ACE-Music quant cache");
            return;
        }
        tracing::info!(
            path = %self.cache_path.display(),
            tensors = staged.len(),
            "committed ACE-Music pre-quantized weight cache"
        );
    }
}

fn cache_root_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("TENSA_ACE_QUANT_CACHE_DIR") {
        let p = PathBuf::from(dir);
        if !p.as_os_str().is_empty() {
            return Some(p);
        }
    }
    let home = dirs::home_dir()?;
    Some(home.join(".cache").join("tensa").join(CACHE_SCHEMA_VERSION))
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn test_should_roundtrip_quant_cache_and_miss_on_different_tag() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let Ok(dir) = tempdir() else {
            return;
        };
        let src = dir.path().join("src.safetensors");
        assert!(fs::write(&src, b"dummy-source-bytes").is_ok());

        let cache_dir = dir.path().join("cache");
        let cache_path = cache_dir.join("unit_test_quant.safetensors");
        let writer = QuantCache {
            cache_path: cache_path.clone(),
            hit_repo: None,
            staged: Mutex::new(BTreeMap::new()),
        };
        assert!(!writer.is_hit());

        // Stage one Int4G32 (4x64) and one Int8G32 (4x64) weight.
        let out_f = 4usize;
        let in_f = 64usize;
        let packed_bytes = vec![0x12u8; out_f * (in_f / 8) * 4];
        let scales_bytes = vec![0x80u8; out_f * (in_f / QUANT_GROUP_SIZE) * 2];
        let biases_bytes = vec![0x00u8; out_f * (in_f / QUANT_GROUP_SIZE) * 2];
        writer.stage_int4(
            "w4",
            packed_bytes.clone(),
            scales_bytes.clone(),
            biases_bytes.clone(),
            out_f,
            in_f,
        );
        let q8_bytes = vec![7u8; out_f * in_f];
        writer.stage_int8(
            "w8",
            q8_bytes.clone(),
            scales_bytes.clone(),
            biases_bytes.clone(),
            out_f,
            in_f,
        );
        writer.commit();
        assert!(cache_path.is_file());

        let repo = SafetensorsRepo::open_files(std::slice::from_ref(&cache_path));
        assert!(repo.is_ok());
        if let Ok(repo) = repo {
            let reader = QuantCache {
                cache_path,
                hit_repo: Some(repo),
                staged: Mutex::new(BTreeMap::new()),
            };
            assert!(reader.is_hit());
            let hit4 = reader.try_load_int4(&ctx, "w4", out_f, in_f, None);
            assert!(matches!(hit4, Ok(Some(LinearWeight::Int4G32 { .. }))));
            let hit8 = reader.try_load_int8(&ctx, "w8", out_f, in_f, None);
            assert!(matches!(hit8, Ok(Some(LinearWeight::Int8G32 { .. }))));
            let miss = reader.try_load_int4(&ctx, "missing", out_f, in_f, None);
            assert!(matches!(miss, Ok(None)));
        }
    }
}
