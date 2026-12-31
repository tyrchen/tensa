//! Pure-Rust, zero-`unsafe` direct-`pread` GGUF v2/v3 checkpoint reader (`clade:RFC-176`,
//! `clade:DES-602`).
//!
//! Parses GGUF v2/v3 headers (single-file or multi-shard), exposes typed metadata accessors and
//! bounds-validated tensor descriptors, and reads packed quantized tensor blocks directly via
//! `FileExt::read_exact_at` (`pread`) into host or device buffers of any [`Backend`].
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read, Seek},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use half::bf16;

use crate::{
    device::{Backend, Placement},
    error::{BackendError, Result},
    gguf_dequant::{GgmlType, dequantize_gguf_bytes_to_f32},
    names::{CheckpointRoot, FileName},
};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const MAX_GGUF_ALIGNMENT: u64 = 65_536;
const MAX_GGUF_KV_COUNT: u64 = 100_000;
const MAX_GGUF_TENSOR_COUNT: u64 = 1_000_000;
const MAX_GGUF_KEY_BYTES: usize = 65_536;
const MAX_GGUF_STRING_BYTES: usize = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: usize = 1_000_000;
const MAX_GGUF_ARRAY_DEPTH: usize = 4;
const MAX_GGUF_NDIMS: u32 = 4;

/// Typed metadata value stored in a GGUF v2/v3 header.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GgufValue {
    /// Unsigned 8-bit integer (`type = 0`).
    U8(u8),
    /// Signed 8-bit integer (`type = 1`).
    I8(i8),
    /// Unsigned 16-bit integer (`type = 2`).
    U16(u16),
    /// Signed 16-bit integer (`type = 3`).
    I16(i16),
    /// Unsigned 32-bit integer (`type = 4`).
    U32(u32),
    /// Signed 32-bit integer (`type = 5`).
    I32(i32),
    /// 32-bit IEEE float (`type = 6`).
    F32(f32),
    /// Boolean (`type = 7`).
    Bool(bool),
    /// UTF-8 string (`type = 8`).
    String(String),
    /// Homogeneous array of GGUF values (`type = 9`).
    Array(Vec<Self>),
    /// Unsigned 64-bit integer (`type = 10`).
    U64(u64),
    /// Signed 64-bit integer (`type = 11`).
    I64(i64),
    /// 64-bit IEEE float (`type = 12`).
    F64(f64),
}

impl GgufValue {
    /// Returns this value as a `&str` if it is [`Self::String`].
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns this value as a `u64` if it is a non-negative integer variant.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Returns this value as a `u32` if it fits in `u32`.
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    /// Returns this value as an `f32` if it is a float variant.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    /// Returns this value as a `bool` if it is [`Self::Bool`].
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Returns this value as a slice if it is [`Self::Array`].
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

/// Validated metadata for one tensor inside a GGUF shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Index of the GGUF shard file owning this tensor.
    pub shard_idx: usize,
    /// Canonical GGUF tensor name (e.g. `"blk.0.attn_q.weight"`).
    pub name: String,
    /// Dimensions in GGUF on-disk order (`[ne0, ne1, ...]`, innermost first — `[K, N]` for 2D).
    pub gguf_dims: Vec<u64>,
    /// GGML quantization / element type.
    pub ggml_type: GgmlType,
    /// Absolute byte offset from the start of the owning shard file.
    pub file_offset: u64,
    /// Exact byte size of the encoded tensor payload.
    pub byte_len: u64,
}

impl GgufTensorInfo {
    /// Returns tensor dimensions reversed into row-major (PyTorch / Safetensors / Tensa) order,
    /// e.g. GGUF `[K, N]` becomes `[N, K]`.
    #[must_use]
    pub fn row_major_shape(&self) -> Vec<usize> {
        self.gguf_dims.iter().rev().map(|&d| d as usize).collect()
    }

    /// Total number of logical scalar elements in this tensor.
    #[must_use]
    pub fn num_elements(&self) -> u64 {
        self.gguf_dims
            .iter()
            .copied()
            .fold(1_u64, u64::saturating_mul)
    }
}

/// Multi-shard direct-`pread` GGUF v2/v3 checkpoint repository.
#[derive(Debug)]
pub struct GgufRepo {
    #[allow(clippy::disallowed_types)]
    shards: Vec<File>,
    shard_paths: Vec<PathBuf>,
    shard_lens: Vec<u64>,
    version: u32,
    alignment: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensorInfo>,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0_u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0_u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R, max_bytes: usize, label: &str) -> Result<String> {
    let raw_len = read_u64(r)?;
    let len = usize::try_from(raw_len).map_err(|_| BackendError::InvalidArgs {
        kernel: "GgufRepo::parse",
        reason: format!("{label} length {raw_len} overflows usize"),
    })?;
    if len > max_bytes {
        return Err(BackendError::InvalidArgs {
            kernel: "GgufRepo::parse",
            reason: format!("{label} length {len} exceeds limit {max_bytes}"),
        });
    }
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| BackendError::InvalidArgs {
        kernel: "GgufRepo::parse",
        reason: format!("{label} is not valid UTF-8: {e}"),
    })
}

fn read_value<R: Read>(r: &mut R, val_type: u32, depth: usize) -> Result<GgufValue> {
    const K: &str = "GgufRepo::read_value";
    match val_type {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => match read_u8(r)? {
            0 => Ok(GgufValue::Bool(false)),
            1 => Ok(GgufValue::Bool(true)),
            other => Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid GGUF bool byte {other}"),
            }),
        },
        8 => Ok(GgufValue::String(read_string(
            r,
            MAX_GGUF_STRING_BYTES,
            "metadata string",
        )?)),
        9 => {
            if depth >= MAX_GGUF_ARRAY_DEPTH {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("GGUF nested array depth exceeds {MAX_GGUF_ARRAY_DEPTH}"),
                });
            }
            let elem_type = read_u32(r)?;
            let raw_len = read_u64(r)?;
            let len = usize::try_from(raw_len).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: format!("GGUF array length {raw_len} overflows usize"),
            })?;
            if len > MAX_GGUF_ARRAY_LEN {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("GGUF array length {len} exceeds limit {MAX_GGUF_ARRAY_LEN}"),
                });
            }
            let mut items = Vec::with_capacity(len.min(4096));
            for _ in 0..len {
                items.push(read_value(r, elem_type, depth + 1)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("unknown GGUF metadata value type {other}"),
        }),
    }
}

fn align_up_u64(val: u64, align: u64) -> Result<u64> {
    let rem = val % align;
    if rem == 0 {
        Ok(val)
    } else {
        val.checked_add(align - rem)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "GgufRepo::align_up",
                reason: format!("alignment overflow for offset {val} and alignment {align}"),
            })
    }
}

struct ParsedShard {
    version: u32,
    alignment: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensorInfo>,
}

fn parse_gguf_shard<R: Read + Seek>(
    reader: &mut R,
    shard_idx: usize,
    file_len: u64,
) -> Result<ParsedShard> {
    const K: &str = "GgufRepo::parse_shard";
    let mut magic = [0_u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("invalid GGUF magic {magic:?}"),
        });
    }
    let version = read_u32(reader)?;
    if version != 2 && version != 3 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("unsupported GGUF version {version} (expected 2 or 3)"),
        });
    }
    let tensor_count = read_u64(reader)?;
    if tensor_count > MAX_GGUF_TENSOR_COUNT {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("tensor_count {tensor_count} exceeds limit {MAX_GGUF_TENSOR_COUNT}"),
        });
    }
    let kv_count = read_u64(reader)?;
    if kv_count > MAX_GGUF_KV_COUNT {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("metadata_kv_count {kv_count} exceeds limit {MAX_GGUF_KV_COUNT}"),
        });
    }

    let mut metadata = HashMap::with_capacity((kv_count as usize).min(4096));
    for _ in 0..kv_count {
        let key = read_string(reader, MAX_GGUF_KEY_BYTES, "metadata key")?;
        let val_type = read_u32(reader)?;
        let value = read_value(reader, val_type, 0)?;
        metadata.insert(key, value);
    }

    let alignment = match metadata.get("general.alignment") {
        Some(v) => {
            let a = v.as_u64().ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "general.alignment metadata is not an unsigned integer".to_owned(),
            })?;
            if a == 0 || a > MAX_GGUF_ALIGNMENT || !a.is_power_of_two() {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!(
                        "general.alignment={a} must be a power of two in 1..={MAX_GGUF_ALIGNMENT}"
                    ),
                });
            }
            a
        }
        None => GGUF_DEFAULT_ALIGNMENT,
    };

    struct RawTensorDesc {
        name: String,
        gguf_dims: Vec<u64>,
        ggml_type: GgmlType,
        rel_offset: u64,
        byte_len: u64,
    }

    let mut raw_tensors = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        let name = read_string(reader, MAX_GGUF_KEY_BYTES, "tensor name")?;
        let n_dims = read_u32(reader)?;
        if n_dims == 0 || n_dims > MAX_GGUF_NDIMS {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "tensor `{name}` n_dims={n_dims} out of range 1..={MAX_GGUF_NDIMS}"
                ),
            });
        }
        let mut gguf_dims = Vec::with_capacity(n_dims as usize);
        let mut total_elems = 1_u64;
        for _ in 0..n_dims {
            let d = read_u64(reader)?;
            if d == 0 {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("tensor `{name}` has zero-sized dimension"),
                });
            }
            total_elems = total_elems
                .checked_mul(d)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("tensor `{name}` element count overflow"),
                })?;
            gguf_dims.push(d);
        }
        let ggml_type = GgmlType::from_u32(read_u32(reader)?);
        let rel_offset = read_u64(reader)?;
        let byte_len = ggml_type.tensor_byte_len(gguf_dims[0], total_elems)?;
        raw_tensors.push(RawTensorDesc {
            name,
            gguf_dims,
            ggml_type,
            rel_offset,
            byte_len,
        });
    }

    let header_end = reader.stream_position()?;
    let data_offset = align_up_u64(header_end, alignment)?;
    if data_offset > file_len {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("GGUF data_offset {data_offset} exceeds file length {file_len}"),
        });
    }

    let mut tensors = Vec::with_capacity(raw_tensors.len());
    for desc in raw_tensors {
        let file_offset =
            data_offset
                .checked_add(desc.rel_offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("tensor `{}` file_offset overflow", desc.name),
                })?;
        let end =
            file_offset
                .checked_add(desc.byte_len)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("tensor `{}` byte range overflow", desc.name),
                })?;
        if end > file_len {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "tensor `{}` range {file_offset}..{end} exceeds file length {file_len}",
                    desc.name
                ),
            });
        }
        tensors.push(GgufTensorInfo {
            shard_idx,
            name: desc.name,
            gguf_dims: desc.gguf_dims,
            ggml_type: desc.ggml_type,
            file_offset,
            byte_len: desc.byte_len,
        });
    }

    Ok(ParsedShard {
        version,
        alignment,
        metadata,
        tensors,
    })
}

impl GgufRepo {
    /// Opens and validates a single `.gguf` checkpoint file.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on I/O failure or malformed GGUF header/bounds.
    pub fn open_file(path: &Path) -> Result<Self> {
        Self::open_files(&[path.to_path_buf()])
    }

    /// Opens and validates all `.gguf` shard files inside `dir` (sorted lexicographically so
    /// `*-00001-of-0000N.gguf` loads shard 1 metadata first), enforcing [`CheckpointRoot`]
    /// symlink containment.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `dir` has no `.gguf` files, a symlink escapes the allowed
    /// checkpoint roots, or any shard header is corrupt.
    #[allow(clippy::disallowed_methods)]
    pub fn open_dir(dir: &Path) -> Result<Self> {
        const K: &str = "GgufRepo::open_dir";
        let root = CheckpointRoot::open(dir)?;
        let mut names: Vec<FileName> = Vec::new();
        for entry in std::fs::read_dir(root.root())? {
            let entry = entry?;
            let os_name = entry.file_name();
            let Some(name_str) = os_name.to_str() else {
                continue;
            };
            if name_str.ends_with(".gguf") {
                let fname = FileName::parse(name_str).map_err(|e| BackendError::InvalidArgs {
                    kernel: K,
                    reason: e.to_string(),
                })?;
                names.push(fname);
            }
        }
        names.sort();
        if names.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("no .gguf files found in {}", dir.display()),
            });
        }
        let mut paths = Vec::with_capacity(names.len());
        for fname in names {
            let resolved = root.resolve_file_with_kernel(&fname, fname.as_str(), K)?;
            paths.push(resolved);
        }
        Self::open_files(&paths)
    }

    /// Opens and validates an explicit ordered slice of `.gguf` shard files.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `paths` is empty, any shard is unreadable or malformed, or two
    /// shards declare duplicate tensor names.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        const K: &str = "GgufRepo::open_files";
        if paths.is_empty() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "paths must not be empty".to_owned(),
            });
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut shard_paths = Vec::with_capacity(paths.len());
        let mut shard_lens = Vec::with_capacity(paths.len());
        let mut merged_metadata = HashMap::new();
        let mut tensors = HashMap::new();
        let mut version = 0_u32;
        let mut alignment = GGUF_DEFAULT_ALIGNMENT;

        for (idx, path) in paths.iter().enumerate() {
            let file = File::open(path)?;
            let file_len = file.metadata()?.len();
            let mut reader = BufReader::new(&file);
            let parsed = parse_gguf_shard(&mut reader, idx, file_len)?;
            if idx == 0 {
                version = parsed.version;
                alignment = parsed.alignment;
            }
            for (k, v) in parsed.metadata {
                merged_metadata.entry(k).or_insert(v);
            }
            for t in parsed.tensors {
                if tensors.contains_key(&t.name) {
                    return Err(BackendError::InvalidArgs {
                        kernel: K,
                        reason: format!("duplicate tensor `{}` across GGUF shards", t.name),
                    });
                }
                tensors.insert(t.name.clone(), t);
            }
            shards.push(file);
            shard_paths.push(path.clone());
            shard_lens.push(file_len);
        }

        Ok(Self {
            shards,
            shard_paths,
            shard_lens,
            version,
            alignment,
            metadata: merged_metadata,
            tensors,
        })
    }

    /// GGUF format version (`2` or `3`) from the primary shard.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Tensor data alignment in bytes (default `32`).
    #[must_use]
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Number of tensors indexed across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` when the repository indexes zero tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Canonical paths of the opened `.gguf` shards.
    #[must_use]
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Total on-disk byte size across all opened `.gguf` shards.
    #[must_use]
    pub fn total_file_bytes(&self) -> u64 {
        self.shard_lens.iter().copied().sum()
    }

    /// Returns all parsed header metadata entries.
    #[must_use]
    pub const fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    /// Convenience accessor for `general.architecture`.
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// Looks up a UTF-8 string metadata entry.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    /// Looks up an integer metadata entry as `u32`.
    #[must_use]
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufValue::as_u32)
    }

    /// Looks up an integer metadata entry as `u64`.
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    /// Looks up a float metadata entry as `f32`.
    #[must_use]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    /// Returns `true` if tensor `name` is indexed.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns descriptor metadata for tensor `name`, if present.
    #[must_use]
    pub fn meta(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    /// Iterates over all indexed tensor names.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Reads an arbitrary byte slice from shard `shard_idx` at absolute `file_offset` via direct
    /// `pread` (used by zero-GPU-resident on-disk PLE tables and streaming expert caches).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds shard index or byte range, or an I/O
    /// error on read failure.
    pub fn read_slice_at(&self, shard_idx: usize, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        const K: &str = "GgufRepo::read_slice_at";
        let Some(file) = self.shards.get(shard_idx) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "shard_idx={shard_idx} out of range (shards={})",
                    self.shards.len()
                ),
            });
        };
        let shard_len = self.shard_lens[shard_idx];
        let end =
            file_offset
                .checked_add(dst.len() as u64)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "file_offset + len overflow".to_owned(),
                })?;
        if end > shard_len {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("range {file_offset}..{end} exceeds shard length {shard_len}"),
            });
        }
        if !dst.is_empty() {
            file.read_exact_at(dst, file_offset)?;
        }
        Ok(())
    }

    /// Reads the raw encoded payload of tensor `name` via direct `pread`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `name` is missing or its payload exceeds `usize`,
    /// or an I/O error on read failure.
    pub fn read_raw_vec(&self, name: &str) -> Result<(GgufTensorInfo, Vec<u8>)> {
        const K: &str = "GgufRepo::read_raw_vec";
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: format!("tensor `{name}` not found in GGUF repo"),
            })?;
        let byte_len = usize::try_from(info.byte_len).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("tensor `{name}` byte_len {} overflows usize", info.byte_len),
        })?;
        let mut buf = vec![0_u8; byte_len];
        if byte_len > 0 {
            self.shards[info.shard_idx].read_exact_at(&mut buf, info.file_offset)?;
        }
        Ok((info.clone(), buf))
    }

    /// Loads the raw encoded payload of tensor `name` directly into a GPU [`Placement::Device`]
    /// buffer (pre-checking live memory headroom via [`Backend::check_memory_available`]).
    ///
    /// # Errors
    ///
    /// Propagates missing-tensor, memory-guard, I/O, or GPU upload errors.
    pub fn load_raw_buffer<B: Backend>(
        &self,
        dev: &B,
        name: &str,
    ) -> Result<(GgufTensorInfo, B::Buffer)> {
        let (info, raw) = self.read_raw_vec(name)?;
        dev.check_memory_available(info.byte_len, "GgufRepo::load_raw_buffer")?;
        let buf = if raw.is_empty() {
            dev.alloc_zeroed_buffer(16, Placement::Device)?
        } else {
            dev.device_buffer_from_slice(&raw)?
        };
        Ok((info, buf))
    }

    /// Reads and CPU-dequantizes tensor `name` into an `f32` vector in row-major order.
    ///
    /// # Errors
    ///
    /// Propagates read errors or unsupported GGML quantization type errors.
    pub fn load_f32_vec(&self, name: &str) -> Result<(GgufTensorInfo, Vec<f32>)> {
        const K: &str = "GgufRepo::load_f32_vec";
        let (info, raw) = self.read_raw_vec(name)?;
        let num_elems =
            usize::try_from(info.num_elements()).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: format!("tensor `{name}` element count overflows usize"),
            })?;
        let vals = dequantize_gguf_bytes_to_f32(info.ggml_type, &raw, num_elems)?;
        Ok((info, vals))
    }

    /// Loads tensor `name` as a BF16 device buffer (reading natively for `BF16` or converting from
    /// any supported float/quantized GGML type via FP32).
    ///
    /// # Errors
    ///
    /// Propagates read, dequantization, memory-guard, or GPU upload errors.
    pub fn load_bf16_buffer<B: Backend>(
        &self,
        dev: &B,
        name: &str,
    ) -> Result<(GgufTensorInfo, B::Buffer)> {
        let (info, raw) = self.read_raw_vec(name)?;
        let out_bytes =
            info.num_elements()
                .checked_mul(2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "GgufRepo::load_bf16_buffer",
                    reason: format!("BF16 byte length overflow for `{name}`"),
                })?;
        dev.check_memory_available(out_bytes, "GgufRepo::load_bf16_buffer")?;
        if info.ggml_type == GgmlType::Bf16 {
            let buf = dev.device_buffer_from_slice(&raw)?;
            return Ok((info, buf));
        }
        let num_elems =
            usize::try_from(info.num_elements()).map_err(|_| BackendError::InvalidArgs {
                kernel: "GgufRepo::load_bf16_buffer",
                reason: format!("tensor `{name}` element count overflows usize"),
            })?;
        let f32_vals = dequantize_gguf_bytes_to_f32(info.ggml_type, &raw, num_elems)?;
        let bf16_u16: Vec<u16> = f32_vals
            .into_iter()
            .map(|v| bf16::from_f32(v).to_bits())
            .collect();
        let buf = dev.device_buffer_from_slice(&bf16_u16)?;
        Ok((info, buf))
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
mod tests {
    use std::io::Write;

    use half::f16;

    use super::*;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf(
        arch: &str,
        tensor_name: &str,
        dims_gguf: &[u64],
        ggml_type: GgmlType,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes()); // 1 tensor
        out.extend_from_slice(&3_u64.to_le_bytes()); // 3 metadata KVs

        // 1. general.architecture (string)
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut out, arch);

        // 2. llama.block_count (u32)
        push_str(&mut out, "llama.block_count");
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&28_u32.to_le_bytes());

        // 3. tokenizer.scores (array of f32)
        push_str(&mut out, "tokenizer.scores");
        out.extend_from_slice(&9_u32.to_le_bytes());
        out.extend_from_slice(&6_u32.to_le_bytes()); // f32
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&1.5_f32.to_le_bytes());
        out.extend_from_slice(&(-2.25_f32).to_le_bytes());

        // Tensor info
        push_str(&mut out, tensor_name);
        out.extend_from_slice(&(dims_gguf.len() as u32).to_le_bytes());
        for &d in dims_gguf {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ggml_type.as_u32().to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes()); // rel offset 0

        // Pad to 32-byte alignment
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn test_should_parse_gguf_v3_metadata_and_dequantize_q8_0_tensor() {
        let mut payload = vec![0_u8; 2 * 34]; // 2 rows x 32 cols Q8_0
        for row in 0..2 {
            let base = row * 34;
            payload[base..base + 2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
            for j in 0..32 {
                payload[base + 2 + j] = ((row * 32 + j) as i32 - 32) as i8 as u8;
            }
        }
        // GGUF dims: [ne0=32 (K), ne1=2 (N)] -> row_major_shape = [2, 32]
        let bytes = build_synthetic_gguf(
            "qwen3",
            "blk.0.attn_q.weight",
            &[32, 2],
            GgmlType::Q8_0,
            &payload,
        );
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.gguf");
        std::fs::File::create(&path)
            .expect("create")
            .write_all(&bytes)
            .expect("write");

        let repo = GgufRepo::open_dir(dir.path()).expect("open_dir");
        assert_eq!(repo.version(), 3);
        assert_eq!(repo.alignment(), 32);
        assert_eq!(repo.architecture(), Some("qwen3"));
        assert_eq!(repo.get_u32("llama.block_count"), Some(28));
        assert_eq!(repo.len(), 1);

        let info = repo.meta("blk.0.attn_q.weight").expect("tensor info");
        assert_eq!(info.gguf_dims, vec![32, 2]);
        assert_eq!(info.row_major_shape(), vec![2, 32]);
        assert_eq!(info.ggml_type, GgmlType::Q8_0);

        let (_, vals) = repo
            .load_f32_vec("blk.0.attn_q.weight")
            .expect("load_f32_vec");
        assert_eq!(vals.len(), 64);
        for (i, &v) in vals.iter().enumerate() {
            let exp = 0.25 * ((i as i32 - 32) as f32);
            assert!((v - exp).abs() < 1e-6, "i={i} got={v} exp={exp}");
        }
    }

    #[test]
    fn test_should_reject_malformed_truncated_and_oversized_gguf_headers() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Bad magic
        let p_magic = dir.path().join("bad_magic.gguf");
        std::fs::write(&p_magic, b"NOPE\x03\x00\x00\x00").expect("write");
        assert!(GgufRepo::open_file(&p_magic).is_err());

        // 2. Unsupported version 99
        let p_ver = dir.path().join("bad_ver.gguf");
        let mut ver_bytes = b"GGUF".to_vec();
        ver_bytes.extend_from_slice(&99_u32.to_le_bytes());
        ver_bytes.extend_from_slice(&0_u64.to_le_bytes());
        ver_bytes.extend_from_slice(&0_u64.to_le_bytes());
        std::fs::write(&p_ver, &ver_bytes).expect("write");
        assert!(GgufRepo::open_file(&p_ver).is_err());

        // 3. Adversarial huge tensor_count (DoS guard)
        let p_dos = dir.path().join("dos.gguf");
        let mut dos_bytes = b"GGUF".to_vec();
        dos_bytes.extend_from_slice(&3_u32.to_le_bytes());
        dos_bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        dos_bytes.extend_from_slice(&0_u64.to_le_bytes());
        std::fs::write(&p_dos, &dos_bytes).expect("write");
        assert!(GgufRepo::open_file(&p_dos).is_err());

        // 4. Truncated tensor payload (out-of-bounds offset+len)
        let valid = build_synthetic_gguf("llama", "w", &[32, 2], GgmlType::Q8_0, &[0_u8; 68]);
        let p_trunc = dir.path().join("trunc.gguf");
        std::fs::write(&p_trunc, &valid[..valid.len() - 1]).expect("write");
        assert!(GgufRepo::open_file(&p_trunc).is_err());

        // 5. Misaligned Q4_K inner dim (ne0=32 not divisible by 256)
        let bad_align = build_synthetic_gguf("llama", "w", &[32, 2], GgmlType::Q4K, &[]);
        let p_align = dir.path().join("align.gguf");
        std::fs::write(&p_align, &bad_align).expect("write");
        assert!(GgufRepo::open_file(&p_align).is_err());
    }
}
