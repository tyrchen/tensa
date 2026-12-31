//! Host-only safetensors metadata validation, candidate resolution, and dtype conversion helpers.
#![forbid(unsafe_code)]

use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use tensa_core::{SafetensorsRepo, ShardTensorMeta};

use crate::error::{ModelKitError, Result};

/// Returns the first candidate tensor key present in `repo`.
///
/// # Errors
///
/// Returns [`ModelKitError::MissingTensor`] if `candidates` is empty or none exist in `repo`.
pub fn resolve_candidate<'a>(repo: &SafetensorsRepo, candidates: &[&'a str]) -> Result<&'a str> {
    for &name in candidates {
        if repo.meta(name).is_some() {
            return Ok(name);
        }
    }
    Err(ModelKitError::MissingTensor {
        name: candidates.join(" | "),
    })
}

/// Returns safetensors metadata for `name`, or [`ModelKitError::MissingTensor`] if absent.
///
/// # Errors
///
/// Returns [`ModelKitError::MissingTensor`] when `name` is not found in `repo`.
pub fn require_meta<'a>(repo: &'a SafetensorsRepo, name: &str) -> Result<&'a ShardTensorMeta> {
    repo.meta(name).ok_or_else(|| ModelKitError::MissingTensor {
        name: name.to_owned(),
    })
}

/// Validates that `name` exists in `repo`, matches `expected_shape` exactly, and has an exact
/// byte length equal to `product(expected_shape) * dtype_byte_size`.
///
/// # Errors
///
/// Returns [`ModelKitError::MissingTensor`], [`ModelKitError::ShapeMismatch`],
/// [`ModelKitError::ByteSizeMismatch`], [`ModelKitError::UnsupportedDtype`], or
/// [`ModelKitError::InvalidInput`].
pub fn validate_tensor<'a>(
    repo: &'a SafetensorsRepo,
    name: &str,
    expected_shape: &[usize],
) -> Result<&'a ShardTensorMeta> {
    let meta = require_meta(repo, name)?;
    if meta.shape.as_slice() != expected_shape {
        return Err(ModelKitError::ShapeMismatch {
            name: name.to_owned(),
            expected: expected_shape.to_vec(),
            actual: meta.shape.clone(),
        });
    }
    validate_meta_byte_len(name, meta)?;
    Ok(meta)
}

/// Validates that `name` exists in `repo`, matches at least one shape in `allowed`, and has an
/// exact byte length equal to `product(shape) * dtype_byte_size`.
///
/// # Errors
///
/// Returns [`ModelKitError::InvalidInput`] if `allowed` is empty, or
/// [`ModelKitError::MissingTensor`], [`ModelKitError::ShapeMismatch`],
/// [`ModelKitError::ByteSizeMismatch`], or [`ModelKitError::UnsupportedDtype`].
pub fn validate_shape_any<'a>(
    repo: &'a SafetensorsRepo,
    name: &str,
    allowed: &[&[usize]],
) -> Result<&'a ShardTensorMeta> {
    if allowed.is_empty() {
        return Err(ModelKitError::InvalidInput(format!(
            "allowed shapes must not be empty for tensor '{name}'"
        )));
    }
    let meta = require_meta(repo, name)?;
    if !allowed.contains(&meta.shape.as_slice()) {
        return Err(ModelKitError::ShapeMismatch {
            name: name.to_owned(),
            expected: allowed.first().map_or_else(Vec::new, |s| (*s).to_vec()),
            actual: meta.shape.clone(),
        });
    }
    validate_meta_byte_len(name, meta)?;
    Ok(meta)
}

/// Validates that `name` exists in `repo`, has total element count equal to `expected_elems`, and
/// has an exact byte length equal to `expected_elems * dtype_byte_size`.
///
/// # Errors
///
/// Returns [`ModelKitError::MissingTensor`], [`ModelKitError::ShapeMismatch`],
/// [`ModelKitError::ByteSizeMismatch`], [`ModelKitError::UnsupportedDtype`], or
/// [`ModelKitError::InvalidInput`].
pub fn validate_elems<'a>(
    repo: &'a SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<&'a ShardTensorMeta> {
    let meta = require_meta(repo, name)?;
    let actual_elems = meta
        .shape
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "element count overflow for tensor '{name}' with shape {:?}",
                meta.shape
            ))
        })?;
    if actual_elems != expected_elems {
        return Err(ModelKitError::ShapeMismatch {
            name: name.to_owned(),
            expected: vec![expected_elems],
            actual: meta.shape.clone(),
        });
    }
    validate_meta_byte_len(name, meta)?;
    Ok(meta)
}

/// Converts raw floating-point bytes (`BF16`, `F16`, or `F32`) into packed little-endian `BF16`
/// bytes.
///
/// # Errors
///
/// Returns [`ModelKitError::UnsupportedDtype`] for non-float dtypes or
/// [`ModelKitError::ByteSizeMismatch`] if `raw.len()` is not aligned to the source element width.
pub fn to_bf16_bytes(name: &str, dtype: StDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        StDtype::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(ModelKitError::ByteSizeMismatch {
                    name: name.to_owned(),
                    expected: raw.len() & !1,
                    actual: raw.len(),
                });
            }
            Ok(raw.to_vec())
        }
        StDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(ModelKitError::ByteSizeMismatch {
                    name: name.to_owned(),
                    expected: raw.len() & !1,
                    actual: raw.len(),
                });
            }
            let mut out = Vec::with_capacity(raw.len());
            for &c in raw.as_chunks::<2>().0 {
                let b = bf16::from_f32(f16::from_le_bytes(c).to_f32());
                out.extend_from_slice(&b.to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(ModelKitError::ByteSizeMismatch {
                    name: name.to_owned(),
                    expected: raw.len() & !3,
                    actual: raw.len(),
                });
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for &c in raw.as_chunks::<4>().0 {
                let b = bf16::from_f32(f32::from_le_bytes(c));
                out.extend_from_slice(&b.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(ModelKitError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: format!("{other:?}"),
        }),
    }
}

/// Reads a floating-point tensor (`F32`, `BF16`, `F16`, or `F8_E4M3`) into host `Vec<f32>` after
/// verifying exact total element count and byte length.
///
/// # Errors
///
/// Returns [`ModelKitError`] on missing tensor, element-count/byte mismatch, unsupported dtype,
/// or I/O failure.
pub fn read_f32_vec(repo: &SafetensorsRepo, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
    let meta = validate_elems(repo, name, expected_elems)?;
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

/// Reads a floating-point tensor (`BF16`, `F16`, or `F32`) as packed little-endian `BF16` bytes
/// after verifying exact total element count and byte length.
///
/// # Errors
///
/// Returns [`ModelKitError`] on missing tensor, element-count/byte mismatch, unsupported dtype,
/// or I/O failure.
pub fn read_bf16_bytes(
    repo: &SafetensorsRepo,
    name: &str,
    expected_elems: usize,
) -> Result<Vec<u8>> {
    let meta = validate_elems(repo, name, expected_elems)?;
    let (_, raw) = repo.read_vec(name)?;
    to_bf16_bytes(name, meta.dtype, &raw)
}

/// Reads a single scalar floating-point tensor (`shape: []` or `[1]`) as `f32`.
///
/// # Errors
///
/// Returns [`ModelKitError`] if missing, non-scalar, unsupported dtype, or I/O failure.
pub fn read_scalar_f32(repo: &SafetensorsRepo, name: &str) -> Result<f32> {
    let vals = read_f32_vec(repo, name, 1)?;
    vals.first()
        .copied()
        .ok_or_else(|| ModelKitError::InvalidInput(format!("empty scalar tensor '{name}'")))
}

/// Reads a raw `U8` or `F8_E4M3` tensor after verifying exact byte length.
///
/// # Errors
///
/// Returns [`ModelKitError`] on missing tensor, dtype mismatch, byte-length mismatch, or I/O
/// failure.
pub fn read_u8_bytes(repo: &SafetensorsRepo, name: &str, expected_bytes: usize) -> Result<Vec<u8>> {
    let meta = require_meta(repo, name)?;
    if !matches!(meta.dtype, StDtype::U8 | StDtype::F8_E4M3) {
        return Err(ModelKitError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: meta.dtype_str().to_owned(),
        });
    }
    if meta.len_bytes != expected_bytes {
        return Err(ModelKitError::ByteSizeMismatch {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: meta.len_bytes,
        });
    }
    let (_, bytes) = repo.read_vec(name)?;
    if bytes.len() != expected_bytes {
        return Err(ModelKitError::ByteSizeMismatch {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }
    Ok(bytes)
}

/// Reads an `I32` or `U32` tensor into host `Vec<u32>` (preserving raw little-endian bit pattern,
/// as used by AutoAWQ / AutoGPTQ packed 4-bit `qweight` and `qzeros` tensors) after verifying
/// exact shape and byte length.
///
/// # Errors
///
/// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, or I/O
/// failure.
pub fn read_u32_words(
    repo: &SafetensorsRepo,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u32>> {
    let meta = validate_tensor(repo, name, expected_shape)?;
    if !matches!(meta.dtype, StDtype::I32 | StDtype::U32) {
        return Err(ModelKitError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: meta.dtype_str().to_owned(),
        });
    }
    let (_, raw) = repo.read_vec(name)?;
    if raw.len() != meta.len_bytes || !raw.len().is_multiple_of(4) {
        return Err(ModelKitError::ByteSizeMismatch {
            name: name.to_owned(),
            expected: meta.len_bytes,
            actual: raw.len(),
        });
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

/// Reads an `I32` (or non-negative `U32` fitting in `i32`) tensor into host `Vec<i32>` (as used
/// by GPTQ `g_idx` channel-to-group maps) after verifying exact shape and byte length.
///
/// # Errors
///
/// Returns [`ModelKitError`] on missing tensor, shape/byte mismatch, unsupported dtype, value
/// overflow, or I/O failure.
pub fn read_i32_vec(
    repo: &SafetensorsRepo,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<i32>> {
    let meta = validate_tensor(repo, name, expected_shape)?;
    if !matches!(meta.dtype, StDtype::I32 | StDtype::U32) {
        return Err(ModelKitError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: meta.dtype_str().to_owned(),
        });
    }
    let (_, raw) = repo.read_vec(name)?;
    if raw.len() != meta.len_bytes || !raw.len().is_multiple_of(4) {
        return Err(ModelKitError::ByteSizeMismatch {
            name: name.to_owned(),
            expected: meta.len_bytes,
            actual: raw.len(),
        });
    }
    if meta.dtype == StDtype::I32 {
        return Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect());
    }
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| {
            let v = u32::from_le_bytes(c);
            i32::try_from(v).map_err(|_| {
                ModelKitError::InvalidInput(format!("u32 value {v} in '{name}' exceeds i32::MAX"))
            })
        })
        .collect()
}

pub(super) fn checked_shape_elems(name: &str, shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "element count overflow for tensor '{name}' with shape {shape:?}"
            ))
        })
}

pub(super) fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn validate_meta_byte_len(name: &str, meta: &ShardTensorMeta) -> Result<()> {
    let elem_bytes =
        dtype_byte_size(meta.dtype).ok_or_else(|| ModelKitError::UnsupportedDtype {
            name: name.to_owned(),
            dtype: meta.dtype_str().to_owned(),
        })?;
    let expected_bytes = meta
        .shape
        .iter()
        .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| {
            ModelKitError::InvalidInput(format!(
                "byte length overflow for tensor '{name}' with shape {:?}",
                meta.shape
            ))
        })?;
    if meta.len_bytes != expected_bytes {
        return Err(ModelKitError::ByteSizeMismatch {
            name: name.to_owned(),
            expected: expected_bytes,
            actual: meta.len_bytes,
        });
    }
    Ok(())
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
