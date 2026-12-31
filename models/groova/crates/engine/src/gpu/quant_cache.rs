//! Atomic on-disk `blake3`-keyed pre-quantized `.safetensors` cache and parallel MLX affine
//! group-64 quantizer (`clade:DES-597` §2).
//!
//! Eliminates repeated 11.93 GB FP32 -> BF16/Q8/Q4 quantization on cold reloads by caching packed
//! weights, scales, and affine biases under `~/.cache/tensa/groova-quant-v1/`.
#![allow(
    clippy::disallowed_methods,
    reason = "synchronous model weight QuantCache invoked during cold model load"
)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
    time::UNIX_EPOCH,
};

use half::bf16;
use rayon::prelude::*;
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::SafetensorsRepo;

use crate::core::error::{GroovaError, Result};

/// Group size used for MLX affine 4-bit and 8-bit quantization (hits 100% active-lane QMV/QMM
/// and Metal 4.1 NAX / CUDA Tensor Core fast paths in `tensa-ops`).
pub const QUANT_GROUP_SIZE: usize = 64;

const CACHE_SCHEMA_VERSION: &str = "groova-quant-v1";

/// Quantized affine group-64 host payload ready for GPU upload or `QuantCache` staging.
#[derive(Debug, Clone)]
pub struct AffineQuantizedHost {
    /// Packed `u8` weights: `[N, K]` for 8-bit or `[N, K / 2]` for 4-bit (2 nibbles/byte, low
    /// nibble first).
    pub weight_u8: Vec<u8>,
    /// Per-group `bf16` scales as raw little-endian bytes (`[N, K / 64]`).
    pub scales_bf16_bytes: Vec<u8>,
    /// Per-group `bf16` additive zero-points (`min_val`) as raw little-endian bytes (`[N, K /
    /// 64]`).
    pub zeros_bf16_bytes: Vec<u8>,
    /// Bit width (`4` or `8`).
    pub bits: u8,
    /// Number of output rows `N`.
    pub out_features: usize,
    /// Number of input columns `K`.
    pub in_features: usize,
}

/// Quantizes row-major `f32` matrix `[out_features, in_features]` into MLX affine `group_size=64`
/// `4`-bit or `8`-bit representation in parallel using `rayon`.
///
/// Dequantization formula matches `tensa-ops` `qmv_affine_{4b,8b}` / `qmm_nax_{4b,8b}`:
/// `w_hat = q * scale + zero`, where `q in 0..=15` (4-bit) or `0..=255` (8-bit).
///
/// # Errors
/// Returns [`GroovaError::Shape`] if `in_features` is not divisible by `QUANT_GROUP_SIZE`,
/// `bits` is not 4 or 8, or slice length mismatches `out_features * in_features`.
pub fn quantize_f32_affine_g64(
    src: &[f32],
    out_features: usize,
    in_features: usize,
    bits: u8,
) -> Result<AffineQuantizedHost> {
    if bits != 4 && bits != 8 {
        return Err(GroovaError::Shape(format!(
            "unsupported affine quantization bits {bits} (expected 4 or 8)"
        )));
    }
    if in_features == 0 || !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(GroovaError::Shape(format!(
            "in_features ({in_features}) must be a positive multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    let expected = out_features
        .checked_mul(in_features)
        .ok_or_else(|| GroovaError::Shape("quantize shape overflow".to_owned()))?;
    if src.len() != expected {
        return Err(GroovaError::Shape(format!(
            "quantize src length {} != {out_features} * {in_features}",
            src.len()
        )));
    }

    let num_groups = in_features / QUANT_GROUP_SIZE;
    let packed_cols = if bits == 4 {
        in_features / 2
    } else {
        in_features
    };
    let max_q = if bits == 4 { 15.0_f32 } else { 255.0_f32 };

    let mut weight_u8 = vec![0u8; out_features * packed_cols];
    let mut scales_bf16_bytes = vec![0u8; out_features * num_groups * 2];
    let mut zeros_bf16_bytes = vec![0u8; out_features * num_groups * 2];

    weight_u8
        .par_chunks_mut(packed_cols)
        .zip(scales_bf16_bytes.par_chunks_mut(num_groups * 2))
        .zip(zeros_bf16_bytes.par_chunks_mut(num_groups * 2))
        .enumerate()
        .for_each(|(row, ((w_row, s_row), z_row))| {
            let src_row = &src[row * in_features..(row + 1) * in_features];
            for g in 0..num_groups {
                let g_start = g * QUANT_GROUP_SIZE;
                let group = &src_row[g_start..g_start + QUANT_GROUP_SIZE];

                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for &v in group {
                    let vf = if v.is_finite() { v } else { 0.0 };
                    if vf < lo {
                        lo = vf;
                    }
                    if vf > hi {
                        hi = vf;
                    }
                }
                if !lo.is_finite() || !hi.is_finite() {
                    lo = 0.0;
                    hi = 0.0;
                }

                // Round zero and scale to BF16 first so quantized codes optimize for exact
                // runtime BF16 dequantization.
                let zero_bf16 = bf16::from_f32(lo);
                let zero_f32 = zero_bf16.to_f32();
                let span = (hi - zero_f32).max(0.0);
                let scale_bf16 = if span > 1e-12 {
                    bf16::from_f32(span / max_q)
                } else {
                    bf16::from_f32(0.0)
                };
                let scale_f32 = scale_bf16.to_f32();
                let inv_scale = if scale_f32 > 0.0 {
                    1.0 / scale_f32
                } else {
                    0.0
                };

                let sb = scale_bf16.to_le_bytes();
                let zb = zero_bf16.to_le_bytes();
                s_row[g * 2] = sb[0];
                s_row[g * 2 + 1] = sb[1];
                z_row[g * 2] = zb[0];
                z_row[g * 2 + 1] = zb[1];

                if bits == 8 {
                    let dst = &mut w_row[g_start..g_start + QUANT_GROUP_SIZE];
                    for (i, &v) in group.iter().enumerate() {
                        let vf = if v.is_finite() { v } else { 0.0 };
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let q = ((vf - zero_f32) * inv_scale).round().clamp(0.0, 255.0) as u8;
                        dst[i] = q;
                    }
                } else {
                    let dst = &mut w_row[g_start / 2..(g_start + QUANT_GROUP_SIZE) / 2];
                    for pair in 0..(QUANT_GROUP_SIZE / 2) {
                        let v0 = group[pair * 2];
                        let v1 = group[pair * 2 + 1];
                        let f0 = if v0.is_finite() { v0 } else { 0.0 };
                        let f1 = if v1.is_finite() { v1 } else { 0.0 };
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let q0 = ((f0 - zero_f32) * inv_scale).round().clamp(0.0, 15.0) as u8;
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let q1 = ((f1 - zero_f32) * inv_scale).round().clamp(0.0, 15.0) as u8;
                        dst[pair] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                    }
                }
            }
        });

    Ok(AffineQuantizedHost {
        weight_u8,
        scales_bf16_bytes,
        zeros_bf16_bytes,
        bits,
        out_features,
        in_features,
    })
}

/// Converts a row-major `f32` slice into raw little-endian `bf16` bytes in parallel.
#[must_use]
pub fn f32_slice_to_bf16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 2];
    out.par_chunks_mut(2)
        .zip(src.par_iter())
        .for_each(|(dst, &v)| {
            let b = bf16::from_f32(v).to_le_bytes();
            dst[0] = b[0];
            dst[1] = b[1];
        });
    out
}

#[derive(Debug)]
struct StagedTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Atomic on-disk pre-quantized `.safetensors` cache keyed by source file metadata and precision.
#[derive(Debug)]
pub struct QuantCache {
    cache_path: PathBuf,
    hit_repo: Option<SafetensorsRepo>,
    staged: Mutex<BTreeMap<String, StagedTensor>>,
}

impl QuantCache {
    /// Opens an existing cache hit or prepares a new cache entry for `source_path` and `tag`.
    ///
    /// Disabled when `TENSA_GROOVA_QUANT_CACHE=0`. Cache directory defaults to
    /// `~/.cache/tensa/groova-quant-v1/` and may be overridden via `TENSA_GROOVA_CACHE_DIR`.
    #[must_use]
    pub fn open_for_source(source_path: &Path, tag: &str) -> Option<Self> {
        if std::env::var("TENSA_GROOVA_QUANT_CACHE").as_deref() == Ok("0") {
            return None;
        }
        let cache_dir = cache_root_dir()?;
        Self::open_in_dir(source_path, tag, &cache_dir)
    }

    /// Opens a cache inside an explicit `cache_dir` (deterministic for tests and custom
    /// deployments).
    #[must_use]
    pub fn open_in_dir(source_path: &Path, tag: &str, cache_dir: &Path) -> Option<Self> {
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
        let cache_path = cache_dir.join(file_name);

        let hit_repo = if cache_path.is_file() {
            match SafetensorsRepo::open_files(std::slice::from_ref(&cache_path)) {
                Ok(repo) => Some(repo),
                Err(err) => {
                    tracing::warn!(
                        path = %cache_path.display(),
                        %err,
                        "ignoring corrupt GroovaMusic quant cache file"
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

    /// Returns `true` when an existing valid cache file was mounted.
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        self.hit_repo.is_some()
    }

    /// Cache file path on disk.
    #[must_use]
    pub fn cache_path(&self) -> &Path {
        &self.cache_path
    }

    /// Attempts to read raw cached tensor bytes for `name`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Weight`] on corrupt read.
    pub fn read_raw(&self, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(ref repo) = self.hit_repo else {
            return Ok(None);
        };
        if !repo.contains(name) {
            return Ok(None);
        }
        let (_, bytes) = repo
            .read_vec(name)
            .map_err(|err| GroovaError::weight(name, format!("quant cache read failed: {err}")))?;
        Ok(Some(bytes))
    }

    /// Attempts to load a cached quantized tensor triple (`wq`, `scales`, `zeros`) for `key`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] if a cached entry exists but fails shape/read checks.
    pub fn try_load_affine(
        &self,
        key: &str,
        out_features: usize,
        in_features: usize,
        bits: u8,
    ) -> Result<Option<AffineQuantizedHost>> {
        let w_key = format!("{key}.q{bits}_w");
        let s_key = format!("{key}.q{bits}_s");
        let z_key = format!("{key}.q{bits}_z");
        let (Some(w), Some(s), Some(z)) = (
            self.read_raw(&w_key)?,
            self.read_raw(&s_key)?,
            self.read_raw(&z_key)?,
        ) else {
            return Ok(None);
        };
        let packed_cols = if bits == 4 {
            in_features / 2
        } else {
            in_features
        };
        let num_groups = in_features / QUANT_GROUP_SIZE;
        if w.len() != out_features * packed_cols
            || s.len() != out_features * num_groups * 2
            || z.len() != out_features * num_groups * 2
        {
            return Ok(None);
        }
        Ok(Some(AffineQuantizedHost {
            weight_u8: w,
            scales_bf16_bytes: s,
            zeros_bf16_bytes: z,
            bits,
            out_features,
            in_features,
        }))
    }

    /// Stages a raw `BF16` tensor (`[rows, cols]` or `[len]`) for atomic persistence on
    /// [`Self::commit`].
    pub fn stage_bf16(&self, name: &str, shape: Vec<usize>, bf16_bytes: Vec<u8>) {
        if self.hit_repo.is_some() {
            return;
        }
        if let Ok(mut guard) = self.staged.lock() {
            guard.insert(
                name.to_owned(),
                StagedTensor {
                    dtype: Dtype::BF16,
                    shape,
                    data: bf16_bytes,
                },
            );
        }
    }

    /// Stages an [`AffineQuantizedHost`] triple for atomic persistence on [`Self::commit`].
    pub fn stage_affine(&self, key: &str, q: &AffineQuantizedHost) {
        if self.hit_repo.is_some() {
            return;
        }
        let packed_cols = if q.bits == 4 {
            q.in_features / 2
        } else {
            q.in_features
        };
        let num_groups = q.in_features / QUANT_GROUP_SIZE;
        if let Ok(mut guard) = self.staged.lock() {
            guard.insert(
                format!("{key}.q{}_w", q.bits),
                StagedTensor {
                    dtype: Dtype::U8,
                    shape: vec![q.out_features, packed_cols],
                    data: q.weight_u8.clone(),
                },
            );
            guard.insert(
                format!("{key}.q{}_s", q.bits),
                StagedTensor {
                    dtype: Dtype::BF16,
                    shape: vec![q.out_features, num_groups],
                    data: q.scales_bf16_bytes.clone(),
                },
            );
            guard.insert(
                format!("{key}.q{}_z", q.bits),
                StagedTensor {
                    dtype: Dtype::BF16,
                    shape: vec![q.out_features, num_groups],
                    data: q.zeros_bf16_bytes.clone(),
                },
            );
        }
    }

    /// Atomically writes all staged tensors to disk via a temporary file + rename.
    pub fn commit(&self) {
        if self.hit_repo.is_some() {
            return;
        }
        let Ok(mut guard) = self.staged.lock() else {
            return;
        };
        if guard.is_empty() {
            return;
        }
        let staged = std::mem::take(&mut *guard);
        drop(guard);

        let Some(parent) = self.cache_path.parent() else {
            return;
        };
        if let Err(err) = fs::create_dir_all(parent) {
            tracing::warn!(path = %parent.display(), %err, "failed to create quant cache dir");
            return;
        }

        let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(staged.len());
        for (name, tensor) in &staged {
            match TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.data) {
                Ok(view) => views.push((name.clone(), view)),
                Err(err) => {
                    tracing::warn!(tensor = %name, %err, "skipping invalid staged cache tensor");
                    return;
                }
            }
        }
        static TMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let pid = std::process::id();
        let nonce = TMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = self.cache_path.with_extension(format!("tmp.{pid}.{nonce}"));
        if let Err(err) = safetensors::tensor::serialize_to_file(views, None, &tmp_path) {
            tracing::warn!(path = %tmp_path.display(), %err, "failed to write Groova quant cache");
            let _ = fs::remove_file(&tmp_path);
            return;
        }
        if let Err(err) = fs::rename(&tmp_path, &self.cache_path) {
            tracing::warn!(
                path = %self.cache_path.display(),
                %err,
                "failed to atomically rename Groova quant cache"
            );
            let _ = fs::remove_file(&tmp_path);
        } else {
            tracing::info!(path = %self.cache_path.display(), "saved GroovaMusic quant cache");
        }
    }
}

fn cache_root_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("TENSA_GROOVA_CACHE_DIR")
        && !custom.is_empty()
    {
        return Some(PathBuf::from(custom));
    }
    dirs::cache_dir().map(|d| d.join("tensa").join(CACHE_SCHEMA_VERSION))
}
