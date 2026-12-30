//! Direct-`pread` multi-shard safetensors checkpoint loader (`clade:DES-398`, `clade:DES-439`,
//! `clade:RFC-109`).
//!
//! Parses only the lightweight JSON headers of single-file or sharded HuggingFace checkpoints (no
//! full-file `mmap` virtual memory bloat) and reads each tensor via `FileExt::read_exact_at`
//! (`pread`) directly into a [`Placement::Host`] buffer of any [`Backend`].

use std::{
    any::{Any, TypeId},
    collections::HashMap,
    fmt,
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::Mutex,
};

use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use serde::Deserialize;

use crate::{
    device::{Backend, DeviceBuffer, Placement},
    error::{BackendError, Result},
    names::{CheckpointRoot, FileName, ShardIndex},
};

#[derive(Debug, Deserialize)]
struct RawTensorHeader {
    dtype: StDtype,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Metadata for one tensor stored inside a safetensors shard.
#[derive(Debug, Clone)]
pub struct ShardTensorMeta {
    /// Index of the shard file holding this tensor inside the repository.
    pub shard_idx: usize,
    /// Safetensors dtype (`BF16`, `F16`, `F32`, `U32`, `I32`, etc.).
    pub dtype: StDtype,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset from the start of the shard file.
    pub file_offset: usize,
    /// Byte length of the tensor payload.
    pub len_bytes: usize,
}

impl ShardTensorMeta {
    /// Returns the canonical safetensors dtype tag (`"BF16"`, `"F32"`, `"F16"`, `"U32"`, etc.).
    #[must_use]
    pub fn dtype_str(&self) -> &'static str {
        match self.dtype {
            StDtype::BOOL => "BOOL",
            StDtype::U8 => "U8",
            StDtype::I8 => "I8",
            StDtype::F8_E5M2 => "F8_E5M2",
            StDtype::F8_E4M3 => "F8_E4M3",
            StDtype::I16 => "I16",
            StDtype::U16 => "U16",
            StDtype::F16 => "F16",
            StDtype::BF16 => "BF16",
            StDtype::I32 => "I32",
            StDtype::U32 => "U32",
            StDtype::F32 => "F32",
            StDtype::F64 => "F64",
            StDtype::I64 => "I64",
            StDtype::U64 => "U64",
            _ => "UNKNOWN",
        }
    }
}

/// Per-shard cached zero-copy read-only backend mapping (`clade:RFC-169`, `clade:DES-577`).
struct ShardZeroCopySlot {
    cached: Mutex<Option<(TypeId, Box<dyn Any + Send + Sync>)>>,
}

impl ShardZeroCopySlot {
    const fn new() -> Self {
        Self {
            cached: Mutex::new(None),
        }
    }
}

impl fmt::Debug for ShardZeroCopySlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShardZeroCopySlot").finish_non_exhaustive()
    }
}

/// Direct-`pread` & zero-copy shard-`mmap` multi-shard safetensors repository.
#[derive(Debug)]
pub struct SafetensorsRepo {
    #[allow(clippy::disallowed_types)]
    shards: Vec<File>,
    shard_paths: Vec<PathBuf>,
    shard_lens: Vec<usize>,
    shard_fingerprints: Vec<(u64, u64)>,
    shard_mappings: Vec<ShardZeroCopySlot>,
    tensors: HashMap<String, ShardTensorMeta>,
    metadata: HashMap<String, serde_json::Value>,
}

/// Returns the canonicalized directories that symlinks inside `model_dir` may resolve into.
///
/// The returned list always begins with the canonicalized `model_dir`. When `model_dir` is a
/// Hugging Face Hub snapshot directory (`<hub>/<repo>/snapshots/<rev>`, or a component
/// subdirectory up to 4 levels below it), the repository-local `<repo>/blobs` directory and the
/// Hub-wide shared `<hub>/blobs` directory are also included if they exist on disk.
///
/// # Errors
///
/// Returns [`std::io::Error`] if `model_dir` cannot be canonicalized.
#[allow(clippy::disallowed_methods)]
pub fn allowed_checkpoint_roots(model_dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    const MAX_SNAPSHOT_SUBDIR_DEPTH: usize = 4;

    let root_canon = std::fs::canonicalize(model_dir)?;
    let mut roots = vec![root_canon.clone()];

    let mut rev_candidate = root_canon.as_path();
    for _ in 0..=MAX_SNAPSHOT_SUBDIR_DEPTH {
        let Some(snapshots_dir) = rev_candidate.parent() else {
            break;
        };
        if snapshots_dir.file_name().and_then(|n| n.to_str()) == Some("snapshots") {
            if let Some(repo_dir) = snapshots_dir.parent() {
                for blobs_dir in [
                    Some(repo_dir.join("blobs")),
                    repo_dir.parent().map(|hub| hub.join("blobs")),
                ]
                .into_iter()
                .flatten()
                {
                    if blobs_dir.is_dir()
                        && let Ok(blobs_canon) = std::fs::canonicalize(&blobs_dir)
                        && !roots.contains(&blobs_canon)
                    {
                        roots.push(blobs_canon);
                    }
                }
            }
            break;
        }
        rev_candidate = snapshots_dir;
    }

    Ok(roots)
}

impl SafetensorsRepo {
    /// Opens and parses the JSON headers of all `.safetensors` shards in `model_dir` (supporting
    /// both sharded `model.safetensors.index.json` and single-file `model.safetensors`).
    ///
    /// Shard names come from the checkpoint's index, so each must be a plain [`FileName`]. Symlinks
    /// inside `model_dir` are canonicalized and verified against [`allowed_checkpoint_roots`]
    /// (`model_dir` itself plus the repository-local `<repo>/blobs` and shared `<hub>/blobs`
    /// stores for Hugging Face Hub snapshots).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on missing index/shards, shard names that are not plain
    /// filenames, symlinks escaping [`allowed_checkpoint_roots`], dangling symlinks, or corrupted
    /// safetensors headers.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open(model_dir: &Path) -> Result<Self> {
        let root = CheckpointRoot::open(model_dir)?;
        let shard_paths: Vec<PathBuf> = if let Some((idx, _)) =
            ShardIndex::load_with_bytes_in_kernel(&root, "SafetensorsRepo::open")?
        {
            let unique = idx.into_unique_shards();
            let mut paths = Vec::with_capacity(unique.len());
            for name in unique {
                let canonical_shard = root.resolve_file_with_kernel(
                    &name,
                    &format!("shard `{name}`"),
                    "SafetensorsRepo::open",
                )?;
                paths.push(canonical_shard);
            }
            paths
        } else {
            let single_name = FileName::parse(ShardIndex::SINGLE_FILE_NAME).map_err(|e| {
                BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: e.to_string(),
                }
            })?;
            let Some(canonical_single) = root.resolve_optional_file_with_kernel(
                &single_name,
                ShardIndex::SINGLE_FILE_NAME,
                "SafetensorsRepo::open",
            )?
            else {
                return Err(BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("no safetensors files found in {}", model_dir.display()),
                });
            };
            vec![canonical_single]
        };
        Self::open_shards(&shard_paths, model_dir)
    }

    /// Probes all tensor names in `model_dir` with minimal I/O, suitable for control-plane
    /// checkpoint inspection during on-demand registration.
    ///
    /// - For sharded checkpoints (`model.safetensors.index.json`), reads **only** the shard index
    ///   without opening any `.safetensors` shard files.
    /// - For single-file checkpoints (`model.safetensors`), parses **only** the JSON header keys
    ///   without allocating tensor metadata or emitting device-upload indexing logs.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on missing index/weights, symlink escapes, or corrupt headers.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn probe_tensor_names(model_dir: &Path) -> Result<Vec<String>> {
        const KERNEL: &str = "SafetensorsRepo::probe_tensor_names";
        let root = CheckpointRoot::open(model_dir)?;
        if let Some((idx, _)) = ShardIndex::load_with_bytes_in_kernel(&root, KERNEL)? {
            return Ok(idx.weight_map.into_keys().collect());
        }
        let single_name = FileName::parse(ShardIndex::SINGLE_FILE_NAME).map_err(|e| {
            BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: e.to_string(),
            }
        })?;
        let Some(canonical_single) = root.resolve_optional_file_with_kernel(
            &single_name,
            ShardIndex::SINGLE_FILE_NAME,
            KERNEL,
        )?
        else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("no safetensors files found in {}", model_dir.display()),
            });
        };
        let file = File::open(&canonical_single)?;
        let file_len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
        let mut len_buf = [0_u8; 8];
        file.read_exact_at(&mut len_buf, 0)?;
        let header_len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| {
            BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("corrupt header length in {}", canonical_single.display()),
            }
        })?;
        if header_len == 0 || header_len > 256 * 1024 * 1024 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "invalid header length {header_len} in {}",
                    canonical_single.display()
                ),
            });
        }
        let data_base =
            8_usize
                .checked_add(header_len)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: KERNEL,
                    reason: format!("header offset overflow in {}", canonical_single.display()),
                })?;
        if data_base > file_len {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "header end {data_base} exceeds file length {file_len} in {}",
                    canonical_single.display()
                ),
            });
        }
        let mut header_bytes = vec![0_u8; header_len];
        file.read_exact_at(&mut header_bytes, 8)?;
        let parsed: HashMap<String, serde::de::IgnoredAny> = serde_json::from_slice(&header_bytes)
            .map_err(|e| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "failed to parse header JSON of {}: {e}",
                    canonical_single.display()
                ),
            })?;
        Ok(parsed
            .into_keys()
            .filter(|name| name != "__metadata__")
            .collect())
    }

    /// Returns `true` if any tensor name in `model_dir` matches `pred`, using
    /// [`Self::probe_tensor_names`] without opening sharded `.safetensors` files.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::probe_tensor_names`] errors.
    pub fn any_tensor_name(model_dir: &Path, mut pred: impl FnMut(&str) -> bool) -> Result<bool> {
        let names = Self::probe_tensor_names(model_dir)?;
        Ok(names.iter().any(|name| pred(name)))
    }

    /// Opens a single explicit `.safetensors` file for direct-`pread` loading.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if the file cannot be opened or has a corrupt header.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open_file(path: &Path) -> Result<Self> {
        Self::open_shards(&[path.to_path_buf()], path)
    }

    /// Opens an explicit list of `.safetensors` shard files for direct-`pread` loading.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `paths` is empty, any file cannot be opened, or a header is
    /// corrupt.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let Some(first) = paths.first() else {
            return Err(BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::open_files",
                reason: "no safetensors files supplied".to_owned(),
            });
        };
        Self::open_shards(paths, first)
    }

    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    fn open_shards(shard_paths: &[PathBuf], label: &Path) -> Result<Self> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut kept_paths = Vec::with_capacity(shard_paths.len());
        let mut shard_lens = Vec::with_capacity(shard_paths.len());
        let mut shard_fingerprints = Vec::with_capacity(shard_paths.len());
        let mut shard_mappings = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();

        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let file = File::open(path)?;
            let meta = file.metadata()?;
            let file_len_u64 = meta.len();
            let mtime_s = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            shard_fingerprints.push((file_len_u64, mtime_s));
            let file_len = usize::try_from(file_len_u64).unwrap_or(usize::MAX);
            kept_paths.push(path.clone());
            shard_lens.push(file_len);
            shard_mappings.push(ShardZeroCopySlot::new());
            let mut len_buf = [0_u8; 8];
            file.read_exact_at(&mut len_buf, 0)?;
            let header_len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| {
                BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("corrupt header length in {}", path.display()),
                }
            })?;
            if header_len == 0 || header_len > 256 * 1024 * 1024 {
                return Err(BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("invalid header length {header_len} in {}", path.display()),
                });
            }
            let data_base =
                8_usize
                    .checked_add(header_len)
                    .ok_or_else(|| BackendError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!("header offset overflow in {}", path.display()),
                    })?;
            if data_base > file_len {
                return Err(BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!(
                        "header end {data_base} exceeds file length {file_len} in {}",
                        path.display()
                    ),
                });
            }
            let mut header_bytes = vec![0_u8; header_len];
            file.read_exact_at(&mut header_bytes, 8)?;
            let parsed: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
                .map_err(|e| BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::open",
                    reason: format!("failed to parse header JSON of {}: {e}", path.display()),
                })?;
            for (name, val) in parsed {
                if name == "__metadata__" {
                    if let Some(obj) = val.as_object() {
                        for (mk, mv) in obj {
                            metadata.insert(mk.clone(), mv.clone());
                        }
                    }
                    continue;
                }
                let entry: RawTensorHeader =
                    serde_json::from_value(val).map_err(|e| BackendError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!("invalid tensor header `{name}`: {e}"),
                    })?;
                let [start, end] = entry.data_offsets;
                if end < start {
                    return Err(BackendError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!("negative span for tensor `{name}`"),
                    });
                }
                let file_offset =
                    data_base
                        .checked_add(start)
                        .ok_or_else(|| BackendError::InvalidArgs {
                            kernel: "SafetensorsRepo::open",
                            reason: format!("offset overflow for tensor `{name}`"),
                        })?;
                let len_bytes = end - start;
                if file_offset
                    .checked_add(len_bytes)
                    .is_none_or(|abs_end| abs_end > file_len)
                {
                    return Err(BackendError::InvalidArgs {
                        kernel: "SafetensorsRepo::open",
                        reason: format!(
                            "tensor `{name}` exceeds file length {file_len} in {}",
                            path.display()
                        ),
                    });
                }
                tensors.insert(
                    name,
                    ShardTensorMeta {
                        shard_idx,
                        dtype: entry.dtype,
                        shape: entry.shape,
                        file_offset,
                        len_bytes,
                    },
                );
            }
            shards.push(file);
        }

        tracing::info!(
            source = %label.display(),
            shards = shards.len(),
            tensors = tensors.len(),
            "indexed safetensors checkpoint for direct-pread device upload"
        );
        Ok(Self {
            shards,
            shard_paths: kept_paths,
            shard_lens,
            shard_fingerprints,
            shard_mappings,
            tensors,
            metadata,
        })
    }

    /// Returns merged `__metadata__` key-value entries from all opened shards.
    #[must_use]
    pub const fn metadata(&self) -> &HashMap<String, serde_json::Value> {
        &self.metadata
    }

    /// Returns `true` if tensor `name` is present in the repository.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns metadata for tensor `name`, if present.
    #[must_use]
    pub fn meta(&self, name: &str) -> Option<&ShardTensorMeta> {
        self.tensors.get(name)
    }

    /// Iterates over all indexed tensor names.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Reads an arbitrary byte slice from shard `shard_idx` at `file_offset` via `pread`
    /// (`FileExt::read_exact_at`), thread-safe for concurrent multi-threaded expert slab loading.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `shard_idx` is out of bounds or I/O fails.
    pub fn read_slice_at(&self, shard_idx: usize, file_offset: u64, dst: &mut [u8]) -> Result<()> {
        let file = self
            .shards
            .get(shard_idx)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::read_slice_at",
                reason: format!(
                    "shard_idx {shard_idx} out of bounds (shards={})",
                    self.shards.len()
                ),
            })?;
        file.read_exact_at(dst, file_offset)?;
        Ok(())
    }

    /// Reads tensor `name` directly into caller-provided `dst` via `pread` (`read_exact_at`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `name` is missing, `dst.len() != meta.len_bytes`, or I/O fails.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<&ShardTensorMeta> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::read_into",
                reason: format!("missing tensor '{name}'"),
            })?;
        if dst.len() != meta.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::read_into",
                reason: format!(
                    "dst len {} != tensor '{}' len {}",
                    dst.len(),
                    name,
                    meta.len_bytes
                ),
            });
        }
        self.shards[meta.shard_idx].read_exact_at(dst, meta.file_offset as u64)?;
        Ok(meta)
    }

    /// Reads tensor `name` into an owned host `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `name` is missing or I/O fails.
    pub fn read_vec(&self, name: &str) -> Result<(&ShardTensorMeta, Vec<u8>)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::read_vec",
                reason: format!("missing tensor '{name}'"),
            })?;
        let mut buf = vec![0_u8; meta.len_bytes];
        self.shards[meta.shard_idx].read_exact_at(&mut buf, meta.file_offset as u64)?;
        Ok((meta, buf))
    }

    /// Loads tensor `name` into a [`Placement::Host`] device buffer.
    ///
    /// On unified-memory backends (Apple Silicon Metal) when shared zero-copy mapping is enabled
    /// (`TENSA_SHARED_ARENA != 0`) and the tensor offset inside its `.safetensors` shard is
    /// 16-byte aligned, maps the shard file once via [`Backend::map_readonly_file`]
    /// (`mmap(PROT_READ, MAP_SHARED)` + `newBufferWithBytesNoCopy`) and returns a zero-copy
    /// `slice_owned` sub-buffer—sharing physical DRAM pages across processes with zero extra disk
    /// space (`clade:RFC-169`, `clade:DES-577`). Otherwise falls back transparently to direct
    /// `pread`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `name` is missing, allocation fails, or I/O fails.
    pub fn load_buffer<B: Backend>(
        &self,
        dev: &B,
        name: &str,
    ) -> Result<(ShardTensorMeta, B::Buffer)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SafetensorsRepo::load_buffer",
                reason: format!("missing tensor '{name}'"),
            })?;
        if meta.len_bytes > 0
            && meta.file_offset.is_multiple_of(16)
            && crate::shared_arena::SharedArenaCache::is_enabled()
            && dev.memory_telemetry().is_some_and(|t| t.unified_memory)
            && let Some(buf) = self.try_load_zero_copy_slice(dev, meta)?
        {
            return Ok((meta.clone(), buf));
        }
        let mut buf = dev.alloc_buffer(meta.len_bytes, Placement::Host)?;
        if meta.len_bytes > 0 {
            self.shards[meta.shard_idx]
                .read_exact_at(buf.as_mut_bytes()?, meta.file_offset as u64)?;
        }
        Ok((meta.clone(), buf))
    }

    fn try_load_zero_copy_slice<B: Backend>(
        &self,
        dev: &B,
        meta: &ShardTensorMeta,
    ) -> Result<Option<B::Buffer>> {
        let slot = &self.shard_mappings[meta.shard_idx];
        let mut guard = slot
            .cached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let target_tid = TypeId::of::<B>();
        if let Some((tid, boxed)) = guard.as_ref()
            && *tid == target_tid
            && let Some(shard_buf) = boxed.downcast_ref::<B::Buffer>()
        {
            return Ok(Some(
                shard_buf.slice_owned(meta.file_offset, meta.len_bytes)?,
            ));
        }
        let shard_path = &self.shard_paths[meta.shard_idx];
        let shard_len = self.shard_lens[meta.shard_idx];
        match dev.map_readonly_file(shard_path, 0, shard_len) {
            Ok(shard_buf) => {
                let slice = shard_buf.slice_owned(meta.file_offset, meta.len_bytes)?;
                *guard = Some((target_tid, Box::new(shard_buf)));
                Ok(Some(slice))
            }
            Err(err @ BackendError::InsufficientMemory(_)) => Err(err),
            Err(err) => {
                tracing::debug!(
                    shard = %shard_path.display(),
                    error = %err,
                    "direct shard zero-copy mmap unavailable; falling back to pread"
                );
                Ok(None)
            }
        }
    }

    /// Allocates one contiguous host-visible device buffer and reads all `names` directly into
    /// their respective slices in parallel across up to 8 OS threads.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any tensor is missing, allocation fails, or I/O fails.
    pub fn load_concat_parallel<B: Backend>(&self, dev: &B, names: &[String]) -> Result<B::Buffer> {
        type PreadSpan = (usize, u64, usize, usize);
        let mut spans: Vec<PreadSpan> = Vec::with_capacity(names.len());
        let mut total = 0_usize;
        for name in names {
            let meta = self
                .tensors
                .get(name)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "SafetensorsRepo::load_concat_parallel",
                    reason: format!("missing tensor '{name}'"),
                })?;
            spans.push((
                meta.shard_idx,
                meta.file_offset as u64,
                total,
                meta.len_bytes,
            ));
            total += meta.len_bytes;
        }
        let mut dst = dev.alloc_buffer(total, Placement::Host)?;
        if total == 0 {
            return Ok(dst);
        }
        let dst_bytes = dst.as_mut_bytes()?;
        let n_threads = 8_usize.min(spans.len().max(1));
        if n_threads <= 1 {
            for &(shard_idx, file_off, dst_off, len) in &spans {
                self.shards[shard_idx]
                    .read_exact_at(&mut dst_bytes[dst_off..dst_off + len], file_off)?;
            }
            return Ok(dst);
        }

        let chunk_items = spans.len().div_ceil(n_threads);
        let mut ranges: Vec<(&[PreadSpan], &mut [u8], usize)> = Vec::with_capacity(n_threads);
        let mut rem_slice = dst_bytes;
        let mut base_off = 0_usize;
        for span_chunk in spans.chunks(chunk_items) {
            let chunk_bytes: usize = span_chunk.iter().map(|s| s.3).sum();
            let (head, tail) = rem_slice.split_at_mut(chunk_bytes);
            ranges.push((span_chunk, head, base_off));
            base_off += chunk_bytes;
            rem_slice = tail;
        }

        std::thread::scope(|s| -> Result<()> {
            let mut handles = Vec::with_capacity(ranges.len());
            for (span_chunk, slice, slice_base) in ranges {
                let shards = &self.shards;
                handles.push(s.spawn(move || -> Result<()> {
                    for &(shard_idx, file_off, dst_off, len) in span_chunk {
                        let rel = dst_off - slice_base;
                        shards[shard_idx].read_exact_at(&mut slice[rel..rel + len], file_off)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| {
                    BackendError::Execution("parallel pread worker panicked".to_owned())
                })??;
            }
            Ok(())
        })?;
        Ok(dst)
    }

    /// Loads any tensor (`F32`, `BF16`, `F16`, or `F8_E4M3`) into a host `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing or unsupported dtype.
    pub fn load_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (meta, raw) = self.read_vec(name)?;
        match meta.dtype {
            StDtype::F32 => Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            StDtype::BF16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect()),
            StDtype::F16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect()),
            StDtype::F8_E4M3 => Ok(raw.iter().map(|&b| crate::fp8::f8e4m3_to_f32(b)).collect()),
            other => Err(BackendError::InvalidArgs {
                kernel: "load_f32_vec",
                reason: format!("unsupported dtype {other:?} for '{name}'"),
            }),
        }
    }

    /// Loads a scalar (`shape: []` or `[1]`) `f32` tensor (e.g., FP8 `scale_weight` /
    /// `weight_scale` / `scale_input`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing, empty, or not a single scalar element.
    pub fn load_f32_scalar(&self, name: &str) -> Result<f32> {
        let vals = self.load_f32_vec(name)?;
        if vals.len() != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: "load_f32_scalar",
                reason: format!(
                    "expected scalar tensor for '{name}', got len={}",
                    vals.len()
                ),
            });
        }
        Ok(vals[0])
    }

    /// Loads a tensor (`BF16`, `F16`, or `F32`) directly into a `BF16` device buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing, unsupported dtype, or allocation fails.
    pub fn load_bf16_converting<B: Backend>(&self, dev: &B, name: &str) -> Result<B::Buffer> {
        let meta = self.meta(name).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "load_bf16_converting",
            reason: format!("missing tensor '{name}'"),
        })?;
        if meta.dtype == StDtype::BF16 {
            let (_, buf) = self.load_buffer(dev, name)?;
            return Ok(buf);
        }
        let (_, raw) = self.read_vec(name)?;
        let out_u16: Vec<u16> = match meta.dtype {
            StDtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_f32(f16::from_le_bytes(c).to_f32()).to_bits())
                .collect(),
            StDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| bf16::from_f32(f32::from_le_bytes(c)).to_bits())
                .collect(),
            StDtype::F8_E4M3 => raw
                .iter()
                .map(|&b| crate::fp8::f8e4m3_to_bf16(b).to_bits())
                .collect(),
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "load_bf16_converting",
                    reason: format!("unsupported dtype {other:?} for '{name}'"),
                });
            }
        };
        dev.buffer_from_slice(&out_u16)
    }

    /// Loads a 1D tensor as an FP32 device buffer (accepting BF16, F16, or F32 source dtypes).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing or unsupported dtype.
    pub fn load_f32_buffer<B: Backend>(&self, dev: &B, name: &str) -> Result<B::Buffer> {
        let out_f32 = self.load_f32_vec(name)?;
        dev.buffer_from_slice(&out_f32)
    }

    /// Loads a 1D BF16 RMSNorm weight and optionally folds `1.0 + w` on host.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if missing or dtype is not BF16/F32.
    pub fn load_bf16_norm_weight<B: Backend>(
        &self,
        dev: &B,
        name: &str,
        add_one: bool,
    ) -> Result<B::Buffer> {
        let (meta, raw) = self.read_vec(name)?;
        let out_u16: Vec<u16> = match meta.dtype {
            StDtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| {
                    let v = bf16::from_le_bytes(c).to_f32();
                    let w = if add_one { v + 1.0 } else { v };
                    bf16::from_f32(w).to_bits()
                })
                .collect(),
            StDtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| {
                    let v = f32::from_le_bytes(c);
                    let w = if add_one { v + 1.0 } else { v };
                    bf16::from_f32(w).to_bits()
                })
                .collect(),
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "load_bf16_norm_weight",
                    reason: format!("unsupported norm dtype {other:?} for '{name}'"),
                });
            }
        };
        dev.buffer_from_slice(&out_u16)
    }

    /// Total number of indexed tensors across all shards.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if no tensors were indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Sum of raw payload bytes across all indexed tensors.
    #[must_use]
    pub fn total_payload_bytes(&self) -> u64 {
        self.tensors
            .values()
            .fold(0_u64, |acc, meta| acc.saturating_add(meta.len_bytes as u64))
    }

    /// Computes a deterministic, allowlist-valid cache key for [`crate::SharedArenaCache`] from
    /// shard file lengths, modification timestamps, tensor count, and a caller `tag` (e.g.
    /// `"qwen3_f16"`).
    #[must_use]
    pub fn cache_fingerprint(&self, tag: &str) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(tag.as_bytes());
        hasher.update(&(self.shards.len() as u64).to_le_bytes());
        hasher.update(&(self.tensors.len() as u64).to_le_bytes());
        for &(len, mtime) in &self.shard_fingerprints {
            hasher.update(&len.to_le_bytes());
            hasher.update(&mtime.to_le_bytes());
        }
        let hex = hasher.finalize().to_hex();
        let clean_tag: String = tag
            .bytes()
            .filter(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            .take(32)
            .map(char::from)
            .collect();
        if clean_tag.is_empty() {
            format!("arena_{}", &hex[..32])
        } else {
            format!("{clean_tag}_{}", &hex[..32])
        }
    }

    /// Pre-flight check ensuring `needed_bytes` fits safely within live OS/GPU memory and
    /// cross-process reservations (`clade:RFC-169`, `clade:DES-577`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InsufficientMemory`] when safe available memory or wired headroom
    /// is insufficient.
    pub fn preflight_bytes<B: Backend>(
        dev: &B,
        needed_bytes: u64,
        label: &str,
    ) -> Result<Option<crate::memory_guard::MemoryReservation>> {
        let res = crate::memory_guard::CrossProcessMemoryGuard::default().reserve(
            dev.memory_telemetry().as_ref(),
            needed_bytes,
            label,
            None,
        )?;
        dev.check_memory_available(needed_bytes, label)?;
        Ok(res)
    }

    /// Pre-flight check ensuring the indexed tensors plus `extra_overhead_bytes` (KV cache,
    /// scratch, dequantization headroom) fit safely within live OS/GPU memory and cross-process
    /// reservations (`clade:RFC-169`, `clade:DES-577`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InsufficientMemory`] when safe available memory or wired headroom
    /// is insufficient.
    pub fn preflight_memory_check<B: Backend>(
        &self,
        dev: &B,
        extra_overhead_bytes: u64,
        label: &str,
    ) -> Result<Option<crate::memory_guard::MemoryReservation>> {
        let needed = self
            .total_payload_bytes()
            .saturating_add(extra_overhead_bytes);
        Self::preflight_bytes(dev, needed, label)
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod probe_tests {
    use super::*;

    fn write_minimal_safetensors(path: &Path, header: &str, payload: &[u8]) {
        let header_bytes = header.as_bytes();
        let mut buf = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_bytes);
        buf.extend_from_slice(payload);
        std::fs::write(path, buf).expect("write safetensors");
    }

    #[test]
    fn test_should_probe_sharded_tensor_names_without_opening_shard_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Intentionally omit the referenced shard files on disk: `probe_tensor_names` must read
        // only `model.safetensors.index.json` and never open `.safetensors` shard files.
        let index = serde_json::json!({
            "metadata": { "total_size": 128 },
            "weight_map": {
                "model.visual.patch_embed.weight": "model-00001-of-00002.safetensors",
                "backbone.layers.0.mixer.in_proj.weight_scale_2": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&index).expect("serialize index"),
        )
        .expect("write index");

        let mut names = SafetensorsRepo::probe_tensor_names(dir.path()).expect("probe index");
        names.sort();
        assert_eq!(
            names,
            vec![
                "backbone.layers.0.mixer.in_proj.weight_scale_2",
                "model.visual.patch_embed.weight",
            ]
        );
        assert!(
            SafetensorsRepo::any_tensor_name(dir.path(), |n| n.starts_with("model.visual."))
                .expect("any_tensor_name")
        );
        assert!(
            !SafetensorsRepo::any_tensor_name(dir.path(), |n| n.starts_with("nonexistent."))
                .expect("any_tensor_name negative")
        );
        // Full `SafetensorsRepo::open` must still fail because shard files are absent.
        assert!(SafetensorsRepo::open(dir.path()).is_err());
    }

    #[test]
    fn test_should_probe_single_file_header_keys_and_exclude_metadata() {
        let dir = tempfile::tempdir().expect("tempdir");
        let header = r#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b.bias":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#;
        write_minimal_safetensors(&dir.path().join("model.safetensors"), header, &[0_u8; 8]);

        let mut names = SafetensorsRepo::probe_tensor_names(dir.path()).expect("probe single file");
        names.sort();
        assert_eq!(names, vec!["a.weight", "b.bias"]);
    }

    #[test]
    fn test_should_reject_corrupt_single_file_header_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Header claims 4096 bytes in a 16-byte file.
        let mut corrupt = Vec::new();
        corrupt.extend_from_slice(&4096_u64.to_le_bytes());
        corrupt.extend_from_slice(b"short");
        std::fs::write(dir.path().join("model.safetensors"), corrupt).expect("write corrupt");

        assert!(SafetensorsRepo::probe_tensor_names(dir.path()).is_err());
    }
}
