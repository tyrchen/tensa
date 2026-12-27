//! Security, adversarial fuzzing, multi-threaded arena torture, and quantization outlier
//! error-budget E2E tests for `tensa-core` (`clade:VP-50`, Domain D39).
//!
//! Strictly orthogonal to `core_primitives_e2e.rs`: focuses on CWE-22 path traversal attack
//! surfaces, adversarial safetensors headers, 16-thread `AtomicScratchArena` interval-disjointness
//! sweeps, `SharedBuffer` / `UnifiedArenaBuilder` concurrency, and Q4/Q8/FP8 outlier & poison
//! matrices under `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::HashMap,
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tempfile::TempDir;
use tensa_core::{
    ARENA_ALIGN, AtomicScratchArena, Backend, BackendError, BatchOptions, BufferSlice, CommandList,
    DeviceBuffer, DeviceCaps, DeviceKind, DeviceView, KernelEncoder, KernelLibrary, ModelRuntime,
    PendingWork, Placement, PodElement, QuantWeight, ResidencySet, Result as CoreResult,
    SafetensorsRepo, ScratchArena, SharedBuffer, UnifiedArenaBuilder, dequantize_f8e4m3_to_f32,
    dequantize_mlx_affine_f32, f8e4m3_to_bf16, f8e4m3_to_f32, f32_to_f8e4m3,
    quantize_bf16_mlx_affine, quantize_f32_to_f8e4m3_per_tensor,
};

// ---------------------------------------------------------------------------
// Minimal zero-unsafe MockBackend for Backend-generic torture tests
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct TortureBackend {
    live_bytes: Arc<AtomicUsize>,
    fail_next_alloc: AtomicBool,
}

impl TortureBackend {
    fn new() -> Self {
        Self {
            live_bytes: Arc::new(AtomicUsize::new(0)),
            fail_next_alloc: AtomicBool::new(false),
        }
    }
}

#[derive(Debug)]
struct TortureBuffer {
    data: Vec<u8>,
    placement: Placement,
    live_bytes: Arc<AtomicUsize>,
    tracked: usize,
}

impl Drop for TortureBuffer {
    fn drop(&mut self) {
        if self.tracked > 0 {
            self.live_bytes.fetch_sub(self.tracked, Ordering::SeqCst);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TortureView {
    id: usize,
    offset: usize,
    len_bytes: usize,
}

impl DeviceView for TortureView {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = rel_offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "TortureView::subslice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "TortureView::subslice",
                reason: "out of bounds".to_owned(),
            });
        }
        Ok(Self {
            id: self.id,
            offset: self.offset + rel_offset,
            len_bytes,
        })
    }
}

impl DeviceBuffer<TortureBackend> for TortureBuffer {
    fn len_bytes(&self) -> usize {
        self.data.len()
    }

    fn placement(&self) -> Placement {
        self.placement
    }

    fn view(&self) -> TortureView {
        TortureView {
            id: self.data.as_ptr() as usize,
            offset: 0,
            len_bytes: self.data.len(),
        }
    }

    fn slice(&self, offset: usize, len_bytes: usize) -> CoreResult<TortureView> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "TortureBuffer::slice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.data.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "TortureBuffer::slice",
                reason: format!("range {offset}..{end} exceeds {}", self.data.len()),
            });
        }
        Ok(TortureView {
            id: self.data.as_ptr() as usize,
            offset,
            len_bytes,
        })
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "TortureBuffer::slice_owned",
                reason: "overflow".to_owned(),
            })?;
        let sub = self
            .data
            .get(offset..end)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "TortureBuffer::slice_owned",
                reason: "out of bounds".to_owned(),
            })?;
        Ok(Self {
            data: sub.to_vec(),
            placement: self.placement,
            live_bytes: Arc::clone(&self.live_bytes),
            tracked: 0,
        })
    }

    fn as_bytes(&self) -> CoreResult<&[u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "TortureBuffer::as_bytes",
                reason: "non-host placement".to_owned(),
            });
        }
        Ok(&self.data)
    }

    fn as_mut_bytes(&mut self) -> CoreResult<&mut [u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "TortureBuffer::as_mut_bytes",
                reason: "non-host placement".to_owned(),
            });
        }
        Ok(&mut self.data)
    }

    fn to_vec<T: Copy + Default>(&self) -> CoreResult<Vec<T>> {
        Err(BackendError::InvalidArgs {
            kernel: "TortureBuffer::to_vec",
            reason: "typed copy unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn write_slice<T: Copy>(&mut self, _data: &[T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "TortureBuffer::write_slice",
            reason: "typed write unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn read_scalar<T: Copy + Default>(&self, _index: usize) -> CoreResult<T> {
        Err(BackendError::InvalidArgs {
            kernel: "TortureBuffer::read_scalar",
            reason: "typed scalar unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn as_typed_slice<T: PodElement>(&self, _count: usize) -> CoreResult<&[T]> {
        Err(BackendError::InvalidArgs {
            kernel: "TortureBuffer::as_typed_slice",
            reason: "typed slice unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn read_into<T: Copy>(&self, _dst: &mut [T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "TortureBuffer::read_into",
            reason: "typed read_into unsupported in zero-unsafe mock".to_owned(),
        })
    }
}

#[derive(Debug, Clone)]
struct TortureKernel;

#[derive(Debug)]
struct TortureLibrary;

impl KernelLibrary<TortureBackend> for TortureLibrary {
    fn kernel(&self, _name: &str) -> CoreResult<TortureKernel> {
        Ok(TortureKernel)
    }

    fn library_bytes(&self) -> usize {
        64
    }
}

#[derive(Debug)]
struct TorturePending;

impl PendingWork for TorturePending {
    fn wait(self) -> CoreResult<()> {
        Ok(())
    }
}

#[derive(Debug, Default)]
struct TortureBatch {
    dispatches: usize,
}

impl CommandList for TortureBatch {
    type Pending = TorturePending;

    fn barrier(&mut self) -> CoreResult<()> {
        Ok(())
    }

    fn dispatch_count(&self) -> usize {
        self.dispatches
    }

    fn commit_async(self) -> Self::Pending {
        TorturePending
    }

    fn commit_and_wait(self) -> CoreResult<()> {
        Ok(())
    }
}

impl KernelEncoder<TortureBackend> for TortureBatch {
    fn set_kernel(&mut self, _kernel: &TortureKernel) -> CoreResult<()> {
        Ok(())
    }

    fn set_buffer(&mut self, _index: usize, _view: TortureView) -> CoreResult<()> {
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, _index: usize, _value: &T) -> CoreResult<()> {
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        _grid: (usize, usize, usize),
        _threadgroup: (usize, usize, usize),
    ) -> CoreResult<()> {
        self.dispatches += 1;
        Ok(())
    }

    fn dispatch_threadgroups(
        &mut self,
        _threadgroups: (usize, usize, usize),
        _threadgroup: (usize, usize, usize),
    ) -> CoreResult<()> {
        self.dispatches += 1;
        Ok(())
    }
}

#[derive(Debug)]
struct TortureResidency {
    bytes: u64,
    count: usize,
}

impl ResidencySet for TortureResidency {
    fn allocated_bytes(&self) -> u64 {
        self.bytes
    }

    fn buffer_count(&self) -> usize {
        self.count
    }
}

impl Backend for TortureBackend {
    type Buffer = TortureBuffer;
    type View<'a> = TortureView;
    type Batch = TortureBatch;
    type Kernel = TortureKernel;
    type Library = TortureLibrary;
    type Residency = TortureResidency;

    const NAME: &'static str = "TortureMock";

    fn open() -> CoreResult<Self> {
        Ok(Self::new())
    }

    fn device_name(&self) -> &str {
        "TortureMock"
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Cpu,
            metal_tier: None,
            has_matrix_units: false,
            has_native_bf16: false,
            is_wide_gpu: false,
            compute_units: 16,
            compute_capability: None,
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::SeqCst)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        1024 * 1024 * 1024
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> CoreResult<Self::Buffer> {
        if self.fail_next_alloc.swap(false, Ordering::SeqCst) {
            return Err(BackendError::Allocation(
                "injected alloc failure".to_owned(),
            ));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len_bytes)
            .map_err(|e| BackendError::Allocation(format!("try_reserve failed: {e}")))?;
        data.resize(len_bytes, 0);
        self.live_bytes.fetch_add(len_bytes, Ordering::SeqCst);
        Ok(TortureBuffer {
            data,
            placement,
            live_bytes: Arc::clone(&self.live_bytes),
            tracked: len_bytes,
        })
    }

    fn alloc_zeroed_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> CoreResult<Self::Buffer> {
        self.alloc_buffer(len_bytes, placement)
    }

    fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> CoreResult<Self::Buffer> {
        let mut buf = self.alloc_buffer(std::mem::size_of_val(data), Placement::Host)?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    fn wire_buffers(&self, buffers: &[&Self::Buffer]) -> CoreResult<Self::Residency> {
        let bytes = buffers.iter().map(|b| b.len_bytes() as u64).sum();
        Ok(TortureResidency {
            bytes,
            count: buffers.len(),
        })
    }

    fn begin(&self, _opts: BatchOptions) -> CoreResult<Self::Batch> {
        Ok(TortureBatch::default())
    }

    fn reborrow<'short, 'long: 'short>(view: Self::View<'long>) -> Self::View<'short> {
        view
    }
}

// ---------------------------------------------------------------------------
// Helpers for safetensors construction, PRNG, and signal metrics
// ---------------------------------------------------------------------------

fn write_valid_safetensors(
    path: &Path,
    tensor_name: &str,
    vals: &[f32],
) -> Result<(), Box<dyn Error>> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut views = HashMap::new();
    views.insert(
        tensor_name,
        TensorView::new(StDtype::F32, vec![vals.len()], &bytes)?,
    );
    let raw = safetensors::serialize(&views, None)?;
    fs::write(path, raw)?;
    Ok(())
}

fn write_index_json(dir: &Path, entries: &[(&str, &str)]) -> Result<(), Box<dyn Error>> {
    let map: serde_json::Map<String, serde_json::Value> = entries
        .iter()
        .map(|(k, v)| ((*k).to_owned(), serde_json::Value::String((*v).to_owned())))
        .collect();
    let doc = serde_json::json!({ "weight_map": map });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_string(&doc)?,
    )?;
    Ok(())
}

fn build_raw_safetensors(header_len: u64, header: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + payload.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header);
    out.extend_from_slice(payload);
    out
}

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 40) as f32) / ((1_u32 << 24) as f32);
    u * 2.0 - 1.0
}

fn bf16_bytes_from_f32(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    let mut quantized_ref = Vec::with_capacity(vals.len());
    for &v in vals {
        let b = bf16::from_f32(v);
        bytes.extend_from_slice(&b.to_le_bytes());
        quantized_ref.push(b.to_f32());
    }
    (bytes, quantized_ref)
}

fn cosine_and_snr_db(reference: &[f32], approx: &[f32]) -> (f64, f64) {
    let mut dot = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut err2 = 0.0_f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        let rf = f64::from(r);
        let af = f64::from(a);
        dot += rf * af;
        norm_r += rf * rf;
        norm_a += af * af;
        let d = rf - af;
        err2 += d * d;
    }
    let cos = if norm_r > 0.0 && norm_a > 0.0 {
        dot / (norm_r.sqrt() * norm_a.sqrt())
    } else {
        1.0
    };
    let snr_db = if err2 == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (norm_r / err2).log10()
    };
    (cos, snr_db)
}

// ===========================================================================
// Section A: CWE-22 Path Traversal Full Attack Matrix on `SafetensorsRepo::open` (15 tests)
// ===========================================================================

#[test]
fn cwe22_rejects_relative_parent_traversal() -> Result<(), Box<dyn Error>> {
    let parent = TempDir::new()?;
    let model_dir = parent.path().join("model");
    fs::create_dir(&model_dir)?;
    write_valid_safetensors(
        &parent.path().join("secret.safetensors"),
        "secret",
        &[1.0, 2.0],
    )?;
    write_index_json(&model_dir, &[("secret", "../secret.safetensors")])?;

    let err = SafetensorsRepo::open(&model_dir);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn cwe22_rejects_nested_parent_traversal() -> Result<(), Box<dyn Error>> {
    let parent = TempDir::new()?;
    let model_dir = parent.path().join("model");
    fs::create_dir_all(model_dir.join("a"))?;
    write_valid_safetensors(&parent.path().join("escape.safetensors"), "w", &[3.0])?;
    write_index_json(&model_dir, &[("w", "a/../../escape.safetensors")])?;

    let err = SafetensorsRepo::open(&model_dir);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn cwe22_rejects_nested_subdirectory_path() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    fs::create_dir(dir.path().join("sub"))?;
    write_valid_safetensors(&dir.path().join("sub/shard.safetensors"), "w", &[1.0])?;
    write_index_json(dir.path(), &[("w", "sub/shard.safetensors")])?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn cwe22_rejects_absolute_posix_path() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let real_abs = dir.path().join("real.safetensors");
    write_valid_safetensors(&real_abs, "w", &[4.0])?;
    let real_abs_str = real_abs.to_string_lossy().into_owned();

    for target in ["/etc/passwd", real_abs_str.as_str()] {
        write_index_json(dir.path(), &[("w", target)])?;
        let err = SafetensorsRepo::open(dir.path());
        assert!(
            matches!(err, Err(BackendError::InvalidArgs { .. })),
            "absolute target `{target}` must be rejected"
        );
    }
    Ok(())
}

#[test]
fn cwe22_rejects_windows_backslash_traversal() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    for payload in [
        r"..\foo.safetensors",
        r"a\..\..\b.safetensors",
        r"sub\shard.safetensors",
    ] {
        write_index_json(dir.path(), &[("w", payload)])?;
        let err = SafetensorsRepo::open(dir.path());
        assert!(
            matches!(err, Err(BackendError::InvalidArgs { .. })),
            "backslash payload `{payload}` must be rejected"
        );
    }
    Ok(())
}

#[test]
fn cwe22_rejects_embedded_nul_byte() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    write_index_json(dir.path(), &[("w", "foo\0.safetensors")])?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn cwe22_rejects_empty_shard_filename() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    write_index_json(dir.path(), &[("w", "")])?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn cwe22_rejects_dot_and_dotdot_entries() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    for name in [".", ".."] {
        write_index_json(dir.path(), &[("w", name)])?;
        let err = SafetensorsRepo::open(dir.path());
        assert!(
            matches!(err, Err(BackendError::InvalidArgs { .. })),
            "`{name}` must be rejected"
        );
    }
    Ok(())
}

#[test]
fn cwe22_rejects_current_dir_prefixed_filename() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    write_valid_safetensors(&dir.path().join("shard.safetensors"), "w", &[1.0])?;
    write_index_json(dir.path(), &[("w", "./shard.safetensors")])?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn cwe22_rejects_trailing_slash_filename() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    write_index_json(dir.path(), &[("w", "shard.safetensors/")])?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

/// Creates `<hub>/models--org--repo/{blobs,snapshots/rev}` and returns `(blobs, snapshot)`.
#[cfg(unix)]
fn hf_repo_layout(hub: &Path) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let repo = hub.join("models--org--repo");
    let (blobs, snapshot) = (repo.join("blobs"), repo.join("snapshots/rev"));
    fs::create_dir_all(&blobs)?;
    fs::create_dir_all(&snapshot)?;
    Ok((blobs, snapshot))
}

#[cfg(unix)]
#[test]
fn hf_cache_single_file_loads_through_relative_and_absolute_symlinks() -> Result<(), Box<dyn Error>>
{
    use std::os::unix::fs::symlink;

    let hub = TempDir::new()?;
    let (blobs, snapshot) = hf_repo_layout(hub.path())?;
    write_valid_safetensors(&blobs.join("abc123"), "w", &[1.0, 2.0])?;
    let link = snapshot.join("model.safetensors");

    for target in [PathBuf::from("../../blobs/abc123"), blobs.join("abc123")] {
        symlink(&target, &link)?;
        let repo = SafetensorsRepo::open(&snapshot)?;
        assert_eq!(repo.load_f32_vec("w")?, vec![1.0, 2.0], "via {target:?}");
        fs::remove_file(&link)?;
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn hf_cache_sharded_loads_with_symlinked_index_and_shards() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let hub = TempDir::new()?;
    let (blobs, snapshot) = hf_repo_layout(hub.path())?;
    write_valid_safetensors(&blobs.join("blob1"), "a", &[1.0])?;
    write_valid_safetensors(&blobs.join("blob2"), "b", &[2.0])?;
    write_index_json(
        &blobs,
        &[("a", "s-1.safetensors"), ("b", "s-2.safetensors")],
    )?;
    symlink(
        "../../blobs/model.safetensors.index.json",
        snapshot.join("model.safetensors.index.json"),
    )?;
    symlink("../../blobs/blob1", snapshot.join("s-1.safetensors"))?;
    symlink(blobs.join("blob2"), snapshot.join("s-2.safetensors"))?;

    let repo = SafetensorsRepo::open(&snapshot)?;
    assert_eq!(repo.load_f32_vec("a")?, vec![1.0]);
    assert_eq!(repo.load_f32_vec("b")?, vec![2.0]);
    Ok(())
}

/// Newer Hub caches share blobs between repositories: `<repo>/blobs/<hash>` is itself a link into
/// `<hub>/blobs/<xx>/<hash>`, outside the repository's own cache directory.
#[cfg(unix)]
#[test]
fn hf_cache_shared_blob_store_loads_through_chained_symlinks() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let hub = TempDir::new()?;
    let (blobs, snapshot) = hf_repo_layout(hub.path())?;
    let shared = hub.path().join("blobs/ab");
    fs::create_dir_all(&shared)?;
    write_valid_safetensors(&shared.join("cdef"), "w", &[3.0])?;
    symlink("../../blobs/ab/cdef", blobs.join("etag"))?;

    symlink("../../blobs/etag", snapshot.join("model.safetensors"))?;
    let single = SafetensorsRepo::open(&snapshot)?;
    assert_eq!(single.load_f32_vec("w")?, vec![3.0]);

    symlink("../../blobs/etag", snapshot.join("s-1.safetensors"))?;
    write_index_json(&snapshot, &[("w", "s-1.safetensors")])?;
    let sharded = SafetensorsRepo::open(&snapshot)?;
    assert_eq!(sharded.load_f32_vec("w")?, vec![3.0]);
    Ok(())
}

#[cfg(unix)]
#[test]
fn dangling_symlinks_name_the_link_and_its_missing_target() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let hub = TempDir::new()?;
    let (blobs, snapshot) = hf_repo_layout(hub.path())?;
    let assert_dangling = |link: &str, expected_target: &str| {
        let err = SafetensorsRepo::open(&snapshot);
        assert!(
            matches!(&err, Err(BackendError::InvalidArgs { reason, .. })
                if reason.contains("dangling symlink")
                    && reason.contains(link)
                    && reason.contains(expected_target)),
            "expected dangling symlink error naming `{link}` and `{expected_target}`, got {err:?}"
        );
    };

    // Single-file dangling symlink.
    symlink("../../blobs/pruned", snapshot.join("model.safetensors"))?;
    assert_dangling("model.safetensors", "../../blobs/pruned");

    // Multi-hop shared-blob dangling symlink must report the actually missing final hop.
    fs::remove_file(snapshot.join("model.safetensors"))?;
    symlink("../../blobs/ab/pruned_shared", blobs.join("etag"))?;
    symlink("../../blobs/etag", snapshot.join("model.safetensors"))?;
    assert_dangling("model.safetensors", "../../blobs/ab/pruned_shared");

    // Dangling index symlink must not fall through to "no safetensors files found".
    fs::remove_file(snapshot.join("model.safetensors"))?;
    symlink(
        "../../blobs/pruned_index",
        snapshot.join("model.safetensors.index.json"),
    )?;
    assert_dangling("model.safetensors.index.json", "../../blobs/pruned_index");

    // Dangling shard referenced by a valid index.
    fs::remove_file(snapshot.join("model.safetensors.index.json"))?;
    symlink("../../blobs/pruned", snapshot.join("s-1.safetensors"))?;
    write_index_json(&snapshot, &[("w", "s-1.safetensors")])?;
    assert_dangling("s-1.safetensors", "../../blobs/pruned");
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlink_loop_propagates_io_error_instead_of_missing_files() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new()?;
    symlink("loop_b", dir.path().join("model.safetensors"))?;
    symlink("model.safetensors", dir.path().join("loop_b"))?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(
        matches!(err, Err(BackendError::Io(_))),
        "symlink loop on model.safetensors must propagate IO error, got {err:?}"
    );

    fs::remove_file(dir.path().join("model.safetensors"))?;
    fs::remove_file(dir.path().join("loop_b"))?;
    symlink("idx_b", dir.path().join("model.safetensors.index.json"))?;
    symlink("model.safetensors.index.json", dir.path().join("idx_b"))?;

    let idx_err = SafetensorsRepo::open(dir.path());
    assert!(
        matches!(idx_err, Err(BackendError::Io(_))),
        "symlink loop on index must propagate IO error, got {idx_err:?}"
    );
    Ok(())
}

/// An index inside an HF snapshot cannot name a blob (or anything else) by path, even though links
/// to the same blob are followed.
#[cfg(unix)]
#[test]
fn cwe22_rejects_index_traversal_inside_hf_cache_layout() -> Result<(), Box<dyn Error>> {
    let hub = TempDir::new()?;
    let (blobs, snapshot) = hf_repo_layout(hub.path())?;
    let blob = blobs.join("abc123");
    write_valid_safetensors(&blob, "w", &[1.0])?;

    let absolute = blob.to_string_lossy().into_owned();
    for name in ["../../blobs/abc123", absolute.as_str()] {
        write_index_json(&snapshot, &[("w", name)])?;
        assert!(
            matches!(
                SafetensorsRepo::open(&snapshot),
                Err(BackendError::InvalidArgs { .. })
            ),
            "`{name}` must be rejected"
        );
    }
    Ok(())
}

/// Component subdirectories inside an HF snapshot (e.g. `snapshots/<rev>/transformer`) still
/// resolve symlinks into `<repo>/blobs` and `<hub>/blobs`.
#[cfg(unix)]
#[test]
fn hf_cache_component_subdir_loads_through_blobs_symlinks() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let hub = TempDir::new()?;
    let (blobs, snapshot) = hf_repo_layout(hub.path())?;
    let component = snapshot.join("transformer");
    fs::create_dir_all(&component)?;
    write_valid_safetensors(&blobs.join("abc123"), "w", &[7.0])?;
    symlink("../../../blobs/abc123", component.join("model.safetensors"))?;

    let repo = SafetensorsRepo::open(&component)?;
    assert_eq!(repo.load_f32_vec("w")?, vec![7.0]);
    Ok(())
}

#[cfg(unix)]
#[test]
fn cwe22_rejects_escaping_symlink_to_existing_valid_safetensors() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let outside = TempDir::new()?;
    let model_dir = TempDir::new()?;
    let secret = outside.path().join("outside_valid.safetensors");
    write_valid_safetensors(&secret, "secret", &[9.0, 8.0, 7.0])?;

    // Single-file escaping symlink must be rejected.
    let single = model_dir.path().join("model.safetensors");
    symlink(&secret, &single)?;
    assert!(
        matches!(
            SafetensorsRepo::open(model_dir.path()),
            Err(BackendError::InvalidArgs { .. })
        ),
        "single-file escaping symlink must be rejected"
    );
    fs::remove_file(&single)?;

    // Sharded escaping symlink must be rejected.
    let link = model_dir.path().join("evil_link.safetensors");
    symlink(&secret, &link)?;
    write_index_json(model_dir.path(), &[("secret", "evil_link.safetensors")])?;
    assert!(
        matches!(
            SafetensorsRepo::open(model_dir.path()),
            Err(BackendError::InvalidArgs { .. })
        ),
        "sharded escaping symlink must be rejected"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn cwe22_rejects_chained_escaping_symlink_and_untrusted_hf_siblings() -> Result<(), Box<dyn Error>>
{
    use std::os::unix::fs::symlink;

    // 1. Chained escaping symlink outside a plain model_dir.
    let outside = TempDir::new()?;
    let model_dir = TempDir::new()?;
    let secret = outside.path().join("target.safetensors");
    write_valid_safetensors(&secret, "t", &[42.0])?;

    let hop1 = model_dir.path().join("hop1.safetensors");
    let hop2 = model_dir.path().join("hop2.safetensors");
    symlink(&secret, &hop1)?;
    symlink(&hop1, &hop2)?;
    write_index_json(model_dir.path(), &[("t", "hop2.safetensors")])?;
    assert!(matches!(
        SafetensorsRepo::open(model_dir.path()),
        Err(BackendError::InvalidArgs { .. })
    ));

    // 2. Inside an HF snapshot, symlinks to sibling directories other than `blobs/` (or another
    //    repo's `blobs/`) and escaping index symlinks must be rejected.
    let hub = TempDir::new()?;
    let (_, snapshot) = hf_repo_layout(hub.path())?;
    let evil_dir = hub.path().join("models--org--repo/evil");
    let other_repo_blobs = hub.path().join("models--other--secret/blobs");
    fs::create_dir_all(&evil_dir)?;
    fs::create_dir_all(&other_repo_blobs)?;
    write_valid_safetensors(&evil_dir.join("not_a_blob"), "w", &[1.0])?;
    write_valid_safetensors(&other_repo_blobs.join("secret_blob"), "w", &[2.0])?;

    for bad_target in [
        "../../evil/not_a_blob",
        "../../../models--other--secret/blobs/secret_blob",
    ] {
        let link = snapshot.join("model.safetensors");
        symlink(bad_target, &link)?;
        assert!(
            matches!(
                SafetensorsRepo::open(&snapshot),
                Err(BackendError::InvalidArgs { .. })
            ),
            "untrusted HF symlink `{bad_target}` must be rejected"
        );
        fs::remove_file(&link)?;
    }

    write_index_json(&evil_dir, &[("w", "s-1.safetensors")])?;
    symlink(
        "../../evil/model.safetensors.index.json",
        snapshot.join("model.safetensors.index.json"),
    )?;
    assert!(
        matches!(
            SafetensorsRepo::open(&snapshot),
            Err(BackendError::InvalidArgs { .. })
        ),
        "escaping index.json symlink must be rejected"
    );
    Ok(())
}

#[cfg(unix)]
#[test]
fn cwe22_accepts_valid_symlink_pointing_inside_model_dir() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    let model_dir = TempDir::new()?;
    let real = model_dir.path().join("real_shard.safetensors");
    write_valid_safetensors(&real, "layer.weight", &[1.25, -2.5, 3.75])?;

    let link = model_dir.path().join("alias_shard.safetensors");
    symlink(&real, &link)?;
    write_index_json(
        model_dir.path(),
        &[("layer.weight", "alias_shard.safetensors")],
    )?;

    let repo = SafetensorsRepo::open(model_dir.path())?;
    let vals = repo.load_f32_vec("layer.weight")?;
    assert_eq!(vals, vec![1.25, -2.5, 3.75]);
    Ok(())
}

#[test]
fn cwe22_rejects_mixed_valid_and_poisoned_shard_in_weight_map() -> Result<(), Box<dyn Error>> {
    let parent = TempDir::new()?;
    let model_dir = parent.path().join("model");
    fs::create_dir(&model_dir)?;
    write_valid_safetensors(&model_dir.join("good.safetensors"), "a", &[1.0])?;
    write_valid_safetensors(&parent.path().join("evil.safetensors"), "b", &[2.0])?;
    write_index_json(
        &model_dir,
        &[("a", "good.safetensors"), ("b", "../evil.safetensors")],
    )?;

    let err = SafetensorsRepo::open(&model_dir);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

// ===========================================================================
// Section B: Safetensors Adversarial Format Fuzzing (15 tests)
// ===========================================================================

#[test]
fn safetensors_fuzz_header_len_zero_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("zero_hdr.safetensors");
    let raw = build_raw_safetensors(0, b"{}", &[0; 16]);
    fs::write(&path, raw)?;

    let err = SafetensorsRepo::open_file(&path);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn safetensors_fuzz_header_len_u64_max_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("u64max_hdr.safetensors");
    let raw = build_raw_safetensors(u64::MAX, b"{}", &[]);
    fs::write(&path, raw)?;

    let err = SafetensorsRepo::open_file(&path);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn safetensors_fuzz_header_len_exceeds_file_len_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("hdr_gt_file.safetensors");
    let header = b"{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    let raw = build_raw_safetensors((header.len() + 100) as u64, header, &[0; 4]);
    fs::write(&path, raw)?;

    let err = SafetensorsRepo::open_file(&path);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn safetensors_fuzz_header_len_exceeds_dos_cap_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    for claim in [100 * 1024 * 1024 + 1, 256 * 1024 * 1024 + 1, 1_u64 << 40] {
        let path = dir.path().join(format!("dos_{claim}.safetensors"));
        let raw = build_raw_safetensors(claim, b"{}", &[]);
        fs::write(&path, raw)?;
        let err = SafetensorsRepo::open_file(&path);
        assert!(
            matches!(err, Err(BackendError::InvalidArgs { .. })),
            "claimed header_len={claim} must be rejected without allocating"
        );
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_file_shorter_than_8_byte_prefix_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    for len in [0_usize, 1, 4, 7] {
        let path = dir.path().join(format!("tiny_{len}.safetensors"));
        fs::write(&path, vec![0xAA_u8; len])?;
        assert!(SafetensorsRepo::open_file(&path).is_err());
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_inverted_offsets_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("inverted.safetensors");
    let header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[16,8]}}"#;
    let raw = build_raw_safetensors(header.len() as u64, header, &[0_u8; 32]);
    fs::write(&path, raw)?;

    let err = SafetensorsRepo::open_file(&path);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn safetensors_fuzz_offset_usize_max_overflow_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("off_overflow.safetensors");
    let header = format!(
        r#"{{"w":{{"dtype":"U8","shape":[1],"data_offsets":[{},{}]}}}}"#,
        usize::MAX,
        usize::MAX
    );
    let raw = build_raw_safetensors(header.len() as u64, header.as_bytes(), &[0_u8; 16]);
    fs::write(&path, raw)?;

    let err = SafetensorsRepo::open_file(&path);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn safetensors_fuzz_overlapping_offsets_non_panicking_audit() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("overlap.safetensors");
    let header = br#"{"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]},"b":{"dtype":"U8","shape":[16],"data_offsets":[8,24]}}"#;
    let payload: Vec<u8> = (0_u8..24).collect();
    let raw = build_raw_safetensors(header.len() as u64, header, &payload);
    fs::write(&path, raw)?;

    // Audit: SafetensorsRepo::open_shards currently does not reject overlapping spans;
    // verify whether rejected or accepted safely with bounded reads and zero panics.
    match SafetensorsRepo::open_file(&path) {
        Err(BackendError::InvalidArgs { .. }) => {}
        Ok(repo) => {
            let (_, a) = repo.read_vec("a")?;
            let (_, b) = repo.read_vec("b")?;
            assert_eq!(a, (0_u8..16).collect::<Vec<_>>());
            assert_eq!(b, (8_u8..24).collect::<Vec<_>>());
        }
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_shape_product_usize_max_overflow_audit() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("shape_overflow.safetensors");
    let header = format!(
        r#"{{"huge":{{"dtype":"F32","shape":[{},2],"data_offsets":[0,8]}}}}"#,
        usize::MAX
    );
    let mut payload = Vec::new();
    payload.extend_from_slice(&1.5_f32.to_le_bytes());
    payload.extend_from_slice(&(-2.5_f32).to_le_bytes());
    let raw = build_raw_safetensors(header.len() as u64, header.as_bytes(), &payload);
    fs::write(&path, raw)?;

    // Must NEVER panic or OOM on shape product overflow.
    match SafetensorsRepo::open_file(&path) {
        Err(BackendError::InvalidArgs { .. }) => {}
        Ok(repo) => {
            // Bounded by data_offsets (8 bytes), never allocates by shape product.
            let vals = repo.load_f32_vec("huge")?;
            assert_eq!(vals, vec![1.5, -2.5]);
        }
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_mismatched_byte_count_vs_shape_dtype_audit() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let path = dir.path().join("mismatch_bytes.safetensors");
    // Declares F32 shape [100] (400 bytes), but data_offsets spans only 3 bytes (not a multiple of
    // 4).
    let header = br#"{"bad":{"dtype":"F32","shape":[100],"data_offsets":[0,3]}}"#;
    let raw = build_raw_safetensors(header.len() as u64, header, &[1_u8, 2, 3, 4]);
    fs::write(&path, raw)?;

    // Must never panic on open, read_vec, or load_f32_vec.
    match SafetensorsRepo::open_file(&path) {
        Err(BackendError::InvalidArgs { .. }) => {}
        Ok(repo) => {
            let (_, raw_bytes) = repo.read_vec("bad")?;
            assert_eq!(raw_bytes.len(), 3);
            let vals = repo.load_f32_vec("bad")?;
            assert!(vals.is_empty());
        }
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_duplicate_tensor_keys_across_shards_audit() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let s0 = dir.path().join("shard0.safetensors");
    let s1 = dir.path().join("shard1.safetensors");
    write_valid_safetensors(&s0, "dup.weight", &[1.0, 2.0])?;
    write_valid_safetensors(&s1, "dup.weight", &[9.0, 10.0])?;

    match SafetensorsRepo::open_files(&[s0, s1]) {
        Err(BackendError::InvalidArgs { .. }) => {}
        Ok(repo) => {
            assert_eq!(repo.len(), 1);
            let vals = repo.load_f32_vec("dup.weight")?;
            assert_eq!(vals, vec![9.0, 10.0]);
        }
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_empty_weight_map_in_index_json() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    write_index_json(dir.path(), &[])?;

    match SafetensorsRepo::open(dir.path()) {
        Err(BackendError::InvalidArgs { .. }) => {}
        Ok(repo) => {
            assert!(repo.is_empty());
            assert_eq!(repo.len(), 0);
        }
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_truncated_second_shard_in_multi_shard_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let s0 = dir.path().join("shard0.safetensors");
    let s1 = dir.path().join("shard1.safetensors");
    write_valid_safetensors(&s0, "a", &[1.0, 2.0])?;
    let header = br#"{"b":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
    // Truncate payload to 12 bytes instead of 16.
    let raw = build_raw_safetensors(header.len() as u64, header, &[0_u8; 12]);
    fs::write(&s1, raw)?;
    write_index_json(
        dir.path(),
        &[("a", "shard0.safetensors"), ("b", "shard1.safetensors")],
    )?;

    let err = SafetensorsRepo::open(dir.path());
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn safetensors_fuzz_non_utf8_and_non_object_header_rejected() -> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let cases: [(&str, &[u8]); 4] = [
        ("non_utf8", &[0xFF, 0xFE, 0x00, 0x80]),
        ("json_array", b"[1,2,3]"),
        ("json_number", b"42"),
        (
            "bad_dtype",
            br#"{"w":{"dtype":"COMPLEX999","shape":[1],"data_offsets":[0,4]}}"#,
        ),
    ];
    for (label, hdr) in cases {
        let p = dir.path().join(format!("{label}.safetensors"));
        let raw = build_raw_safetensors(hdr.len() as u64, hdr, &[0_u8; 16]);
        fs::write(&p, raw)?;
        assert!(
            matches!(
                SafetensorsRepo::open_file(&p),
                Err(BackendError::InvalidArgs { .. })
            ),
            "case `{label}` must be rejected"
        );
    }
    Ok(())
}

#[test]
fn safetensors_fuzz_zero_byte_empty_tensor_and_load_f32_scalar_errors() -> Result<(), Box<dyn Error>>
{
    let dir = TempDir::new()?;
    let path = dir.path().join("empty_and_vec.safetensors");
    let header = br#"{"empty":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"pair":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut payload = Vec::new();
    payload.extend_from_slice(&1.0_f32.to_le_bytes());
    payload.extend_from_slice(&2.0_f32.to_le_bytes());
    fs::write(
        &path,
        build_raw_safetensors(header.len() as u64, header, &payload),
    )?;

    let repo = SafetensorsRepo::open_file(&path)?;
    assert!(repo.load_f32_vec("empty")?.is_empty());
    assert!(matches!(
        repo.load_f32_scalar("empty"),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        repo.load_f32_scalar("pair"),
        Err(BackendError::InvalidArgs { .. })
    ));
    let mut off_by_one = [0_u8; 7];
    assert!(matches!(
        repo.read_into("pair", &mut off_by_one),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

// ===========================================================================
// Section C: 16-Thread AtomicScratchArena, UnifiedArenaBuilder & SharedBuffer Torture (15 tests)
// ===========================================================================

#[test]
fn atomic_arena_16_thread_disjoint_interval_sweep_and_256b_align() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 16;
    const ALLOCS_PER_THREAD: usize = 64;
    const SIZES: [usize; 10] = [1, 7, 15, 16, 17, 63, 255, 256, 257, 513];

    let backend = TortureBackend::new();
    // Generous capacity: worst case 16 * 64 * 768 = 786_432 bytes.
    let arena = Arc::new(AtomicScratchArena::new_on_backend(&backend, 1024 * 1024)?);
    let start_barrier = Arc::new(Barrier::new(THREADS));

    let mut intervals: Vec<(usize, usize)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let a = Arc::clone(&arena);
            let b = Arc::clone(&start_barrier);
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(ALLOCS_PER_THREAD);
                b.wait();
                for i in 0..ALLOCS_PER_THREAD {
                    let req = SIZES[(tid * 7 + i) % SIZES.len()];
                    let Ok(offset) = a.alloc(req) else {
                        panic!("arena unexpectedly exhausted on tid={tid} i={i}");
                    };
                    assert_eq!(offset % ARENA_ALIGN, 0, "offset {offset} not 256B aligned");
                    local.push((offset, offset + req.max(16)));
                }
                local
            }));
        }
        let mut all = Vec::with_capacity(THREADS * ALLOCS_PER_THREAD);
        for h in handles {
            let Ok(chunk) = h.join() else {
                panic!("worker panicked");
            };
            all.extend(chunk);
        }
        all
    });

    assert_eq!(intervals.len(), THREADS * ALLOCS_PER_THREAD);
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        let (s0, e0) = pair[0];
        let (s1, _e1) = pair[1];
        assert!(
            e0 <= s1,
            "OVERLAPPING INTERVALS DETECTED: [{s0}, {e0}) overlaps [{s1}, ...)"
        );
    }
    let Some(&(_, max_end)) = intervals.last() else {
        panic!("expected non-empty intervals");
    };
    assert!(arena.used_bytes() >= max_end);
    assert!(arena.used_bytes() <= arena.capacity());
    Ok(())
}

#[test]
fn atomic_arena_16_thread_contention_exhaustion_no_wraparound() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 16;
    let backend = TortureBackend::new();
    let arena = Arc::new(AtomicScratchArena::new_on_backend(&backend, 16 * 256)?);
    let barrier = Arc::new(Barrier::new(THREADS));

    let successes: Vec<(usize, usize)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let a = Arc::clone(&arena);
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                let mut ok = Vec::new();
                b.wait();
                // Hammer with overflow-inducing sizes alongside valid 200-byte requests.
                for step in 0..32 {
                    let req = match (tid + step) % 5 {
                        0 => usize::MAX,
                        1 => usize::MAX - 15,
                        2 => usize::MAX - 255,
                        _ => 200,
                    };
                    if let Ok(off) = a.alloc(req) {
                        assert_eq!(off % ARENA_ALIGN, 0);
                        assert!(off + req <= a.capacity());
                        ok.push((off, off + req));
                    }
                }
                ok
            }));
        }
        let mut all = Vec::new();
        for h in handles {
            let Ok(v) = h.join() else {
                panic!("worker panicked");
            };
            all.extend(v);
        }
        all
    });

    // Exactly 16 slots of 256 bytes fit in 16 * 256 bytes.
    assert_eq!(successes.len(), 16);
    assert!(arena.used_bytes() <= arena.capacity());
    assert!(arena.alloc(1).is_err());
    Ok(())
}

#[test]
fn atomic_arena_16_thread_multi_cycle_reset_and_reuse() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 16;
    let backend = TortureBackend::new();
    let arena = Arc::new(AtomicScratchArena::new_on_backend(&backend, 128 * 1024)?);

    for _cycle in 0..10 {
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut spans: Vec<(usize, usize)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(THREADS);
            for tid in 0..THREADS {
                let a = Arc::clone(&arena);
                let b = Arc::clone(&barrier);
                handles.push(s.spawn(move || {
                    b.wait();
                    let mut out = Vec::with_capacity(16);
                    for j in 0..16 {
                        let len = 32 + ((tid + j) % 9) * 17;
                        let Ok(slice) = a.alloc_slice(len) else {
                            panic!("alloc_slice failed");
                        };
                        assert_eq!(slice.offset() % ARENA_ALIGN, 0);
                        assert_eq!(slice.len(), len);
                        out.push((slice.offset(), slice.offset() + len));
                    }
                    out
                }));
            }
            let mut all = Vec::new();
            for h in handles {
                let Ok(v) = h.join() else {
                    panic!("worker panicked");
                };
                all.extend(v);
            }
            all
        });
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn atomic_arena_mark_restore_nested_overlays_and_zero_size_alloc() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    let arena = AtomicScratchArena::new_on_backend(&backend, 4096)?;

    let s0 = arena.alloc_slice(0)?;
    assert_eq!(s0.offset(), 0);
    assert!(s0.is_empty());
    assert_eq!(arena.used_bytes(), 16);

    let m1 = arena.mark();
    let s1 = arena.alloc_f32(32)?;
    assert_eq!(s1.offset(), 256);
    let m2 = arena.mark();
    let s2 = arena.alloc_f16(64)?;
    assert_eq!(s2.offset(), 512);

    arena.restore(m2);
    let s2_reuse = arena.alloc_elems::<u64>(8)?;
    assert_eq!(s2_reuse.offset(), 512);

    arena.restore(m1);
    let s1_reuse = arena.alloc_slice(100)?;
    assert_eq!(s1_reuse.offset(), 256);

    assert!(arena.alloc_f32(usize::MAX).is_err());
    assert!(arena.alloc_f16(usize::MAX).is_err());
    assert!(arena.alloc_elems::<u64>(usize::MAX / 4).is_err());
    Ok(())
}

#[test]
fn atomic_arena_alloc_slice_read_write_isolation_across_16_slots() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    let rt = ModelRuntime::new(Arc::new(backend), TortureLibrary);
    let mut buf = rt.alloc_buffer(16 * 512)?;

    for slot in 0..16_usize {
        let pattern = vec![(slot as u8).wrapping_mul(17).wrapping_add(3); 300];
        buf.write_bytes(slot * 512, &pattern)?;
    }

    for slot in 0..16_usize {
        let sub = buf.subslice(slot * 512, 300)?;
        let raw = sub.buffer().inner().as_bytes()?;
        let got = &raw[sub.offset()..sub.offset() + sub.len()];
        let expected = vec![(slot as u8).wrapping_mul(17).wrapping_add(3); 300];
        assert_eq!(got, expected.as_slice());
    }
    Ok(())
}

#[test]
fn shared_buffer_16_thread_concurrent_read_and_subslice_stress() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 16;
    let backend = TortureBackend::new();
    let rt = ModelRuntime::new(Arc::new(backend), TortureLibrary);
    let payload: Vec<u8> = (0..16_384_usize)
        .map(|i| ((i * 131 + 17) & 0xFF) as u8)
        .collect();
    let shared = Arc::new(rt.buffer_from_bytes(&payload)?);
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let buf = Arc::clone(&shared);
            let b = Arc::clone(&barrier);
            let expected_ref = &payload;
            handles.push(s.spawn(move || {
                b.wait();
                for iter in 0..64 {
                    let off = (tid * 97 + iter * 53) % (expected_ref.len() - 257);
                    let len = 1 + ((tid + iter) % 256);
                    let Ok(sl) = buf.subslice(off, len) else {
                        panic!("subslice failed");
                    };
                    let Ok(nested) = sl.subslice(0, len) else {
                        panic!("nested subslice failed");
                    };
                    let Ok(raw) = nested.buffer().inner().as_bytes() else {
                        panic!("as_bytes failed");
                    };
                    let got = &raw[nested.offset()..nested.offset() + nested.len()];
                    assert_eq!(got, &expected_ref[off..off + len]);
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
    Ok(())
}

#[test]
fn shared_buffer_overflow_and_boundary_rejections() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    let mut a: SharedBuffer<TortureBackend> =
        SharedBuffer::from_inner(backend.alloc_buffer(64, Placement::Host)?);
    let b: SharedBuffer<TortureBackend> =
        SharedBuffer::from_inner(backend.alloc_buffer(32, Placement::Host)?);

    assert!(a.zero_range(usize::MAX, 1).is_err());
    assert!(a.zero_range(60, 5).is_err());
    assert!(a.write_bytes(usize::MAX, &[1]).is_err());
    assert!(a.write_bytes(64, &[1]).is_err());
    assert!(a.copy_from(usize::MAX, &b, 0, 1).is_err());
    assert!(a.copy_from(0, &b, usize::MAX, 1).is_err());
    assert!(a.copy_from(0, &b, 0, 33).is_err());
    assert!(a.copy_from(40, &b, 0, 25).is_err());
    assert!(a.read_vec::<u32>(0, usize::MAX).is_err());
    assert!(a.read_vec::<u32>(60, 2).is_err());
    assert!(a.write_slice::<u32>(64, &[1_u32]).is_err());
    assert!(BufferSlice::from_offset(&a, 65).is_err());
    assert!(BufferSlice::new(&a, usize::MAX, 1).is_err());
    assert!(a.as_slice().subslice(usize::MAX, 1).is_err());
    assert!(a.as_slice().read_vec::<u32>(usize::MAX).is_err());
    Ok(())
}

#[test]
fn unified_arena_builder_many_prime_sized_tensors_256b_alignment_and_zero_overlap()
-> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let prime_lens: [usize; 16] = [
        1, 2, 3, 5, 7, 11, 13, 17, 31, 63, 127, 255, 257, 311, 509, 773,
    ];

    let mut owned_blobs: Vec<Vec<u8>> = Vec::new();
    let mut views_data: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, &len) in prime_lens.iter().enumerate() {
        let bytes: Vec<u8> = (0..len)
            .map(|j| ((idx * 31 + j * 7 + 5) & 0xFF) as u8)
            .collect();
        views_data.push((format!("t_{idx}"), bytes.clone()));
        owned_blobs.push(bytes);
    }
    let mut views = HashMap::new();
    for (name, bytes) in &views_data {
        views.insert(
            name.as_str(),
            TensorView::new(StDtype::U8, vec![bytes.len()], bytes)?,
        );
    }
    let raw = safetensors::serialize(&views, None)?;
    let shard = dir.path().join("model.safetensors");
    fs::write(&shard, raw)?;
    let repo = SafetensorsRepo::open(dir.path())?;

    let mut builder = UnifiedArenaBuilder::new();
    let mut spans = Vec::new();
    for (idx, (name, _)) in views_data.iter().enumerate() {
        let sp = builder.push_raw_tensors(&repo, &[name.as_str()])?;
        assert_eq!(sp.offset % ARENA_ALIGN, 0);
        assert_eq!(sp.len_bytes, prime_lens[idx]);
        spans.push((sp, owned_blobs[idx].clone()));
        let owned_sp = builder.push_owned_bytes(owned_blobs[idx].clone())?;
        assert_eq!(owned_sp.offset % ARENA_ALIGN, 0);
        spans.push((owned_sp, owned_blobs[idx].clone()));
    }

    // Check disjoint intervals.
    for w in spans.windows(2) {
        assert!(w[0].0.offset + w[0].0.len_bytes <= w[1].0.offset);
    }

    let packed = builder.build_into_vec(Some(&repo))?;
    for (sp, expected) in &spans {
        assert_eq!(
            &packed[sp.offset..sp.offset + sp.len_bytes],
            expected.as_slice()
        );
    }
    Ok(())
}

#[test]
fn unified_arena_builder_multi_dtype_concat_f16_and_bf16_exact_values() -> Result<(), Box<dyn Error>>
{
    let dir = TempDir::new()?;
    let f16_b: Vec<u8> = [f16::from_f32(1.0), f16::from_f32(-0.5)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bf16_b: Vec<u8> = [bf16::from_f32(2.0), bf16::from_f32(-3.0)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f32_b: Vec<u8> = [4.5_f32, -6.25_f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let fp8_b = vec![f32_to_f8e4m3(1.5), f32_to_f8e4m3(-2.0)];

    let mut views = HashMap::new();
    views.insert("a_f16", TensorView::new(StDtype::F16, vec![2], &f16_b)?);
    views.insert("b_bf16", TensorView::new(StDtype::BF16, vec![2], &bf16_b)?);
    views.insert("c_f32", TensorView::new(StDtype::F32, vec![2], &f32_b)?);
    views.insert("d_fp8", TensorView::new(StDtype::F8_E4M3, vec![2], &fp8_b)?);

    let path = dir.path().join("mix.safetensors");
    fs::write(&path, safetensors::serialize(&views, None)?)?;
    let repo = SafetensorsRepo::open_file(&path)?;

    let mut builder = UnifiedArenaBuilder::new();
    let sp_f16 = builder.push_tensors_as_f16(&repo, &["a_f16", "b_bf16", "c_f32"])?;
    let sp_bf16 = builder.push_tensors_as_bf16(&repo, &["b_bf16", "a_f16", "c_f32", "d_fp8"])?;

    let packed = builder.build_into_vec(Some(&repo))?;
    let got_f16: Vec<f32> = packed[sp_f16.offset..sp_f16.offset + sp_f16.len_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16::from_le_bytes(c).to_f32())
        .collect();
    assert_eq!(got_f16, vec![1.0, -0.5, 2.0, -3.0, 4.5, -6.25]);

    let got_bf16: Vec<f32> = packed[sp_bf16.offset..sp_bf16.offset + sp_bf16.len_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect();
    assert_eq!(got_bf16, vec![2.0, -3.0, 1.0, -0.5, 4.5, -6.25, 1.5, -2.0]);
    Ok(())
}

#[test]
fn unified_arena_builder_rejects_f16_nan_inf_and_neg_overflow_from_bf16_and_f32()
-> Result<(), Box<dyn Error>> {
    let dir = TempDir::new()?;
    let cases: [(&str, StDtype, Vec<u8>); 4] = [
        (
            "bf16_ovf",
            StDtype::BF16,
            bf16::from_f32(-100_000.0).to_le_bytes().to_vec(),
        ),
        (
            "f32_inf",
            StDtype::F32,
            f32::INFINITY.to_le_bytes().to_vec(),
        ),
        (
            "f32_ninf",
            StDtype::F32,
            f32::NEG_INFINITY.to_le_bytes().to_vec(),
        ),
        ("f32_nan", StDtype::F32, f32::NAN.to_le_bytes().to_vec()),
    ];

    for (name, dt, bytes) in cases {
        let mut views = HashMap::new();
        views.insert(name, TensorView::new(dt, vec![1], &bytes)?);
        let p = dir.path().join(format!("{name}.safetensors"));
        fs::write(&p, safetensors::serialize(&views, None)?)?;
        let repo = SafetensorsRepo::open_file(&p)?;

        let mut b = UnifiedArenaBuilder::new();
        let _ = b.push_tensors_as_f16(&repo, &[name])?;
        assert!(
            matches!(
                b.build_into_vec(Some(&repo)),
                Err(BackendError::InvalidArgs { .. })
            ),
            "case `{name}` must fail FP16 finite validation"
        );
    }
    Ok(())
}

#[test]
fn unified_arena_builder_empty_builder_and_zero_len_owned_bytes() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    let empty = UnifiedArenaBuilder::new();
    assert_eq!(empty.total_bytes(), 0);
    let (buf, total) = empty.build(&backend, None)?;
    assert_eq!(total, 0);
    assert_eq!(buf.len_bytes(), 16);

    let mut b = UnifiedArenaBuilder::new();
    let sp0 = b.push_owned_bytes(Vec::new())?;
    let sp1 = b.push_owned_bytes(vec![0x77; 5])?;
    assert_eq!(sp0.offset, 0);
    assert_eq!(sp0.len_bytes, 0);
    assert_eq!(sp1.offset, ARENA_ALIGN);
    let vec = b.build_into_vec(None)?;
    assert_eq!(&vec[sp1.offset..sp1.offset + 5], &[0x77; 5]);
    Ok(())
}

#[test]
fn unified_arena_builder_concurrent_16_thread_build_from_shared_repo() -> Result<(), Box<dyn Error>>
{
    const THREADS: usize = 16;
    let dir = TempDir::new()?;
    let mut vals = Vec::new();
    for i in 0..512 {
        vals.push((i as f32) * 0.25 - 50.0);
    }
    let path = dir.path().join("shared.safetensors");
    write_valid_safetensors(&path, "w", &vals)?;
    let repo = Arc::new(SafetensorsRepo::open_file(&path)?);
    let barrier = Arc::new(Barrier::new(THREADS));

    let expected_raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let r = Arc::clone(&repo);
            let b = Arc::clone(&barrier);
            let exp = &expected_raw;
            handles.push(s.spawn(move || {
                b.wait();
                for _ in 0..8 {
                    let mut builder = UnifiedArenaBuilder::new();
                    let Ok(sp) = builder.push_raw_tensors(&r, &["w"]) else {
                        panic!("push_raw_tensors failed");
                    };
                    let Ok(out) = builder.build_into_vec(Some(&r)) else {
                        panic!("build_into_vec failed");
                    };
                    assert_eq!(&out[sp.offset..sp.offset + sp.len_bytes], exp.as_slice());
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
    Ok(())
}

#[test]
fn scratch_arena_extreme_overflow_and_aliasing_overlay_integrity() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    assert!(matches!(
        ScratchArena::new(&backend, usize::MAX, Placement::Host),
        Err(BackendError::Allocation(_))
    ));
    assert!(matches!(
        ScratchArena::new(&backend, usize::MAX - (ARENA_ALIGN - 2), Placement::Host),
        Err(BackendError::Allocation(_))
    ));

    let mut arena = ScratchArena::new(&backend, 1024, Placement::Host)?;
    assert!(matches!(
        arena.reserve(usize::MAX - 10),
        Err(BackendError::Allocation(_))
    ));

    let a = arena.reserve(200)?;
    let cp = arena.checkpoint();
    let b = arena.reserve(500)?;
    assert_eq!(arena.used_bytes(), 768);
    arena.rewind_to(cp);
    // Peak must not decrease on rewind.
    assert_eq!(arena.used_bytes(), 768);
    let c = arena.reserve(100)?;
    assert_eq!(c.offset, b.offset);
    assert_eq!(a.offset, 0);
    assert!(
        arena
            .view(tensa_core::ArenaSlot {
                offset: 1024,
                len_bytes: 16
            })
            .is_err()
    );
    Ok(())
}

#[test]
fn safetensors_repo_16_thread_concurrent_pread_torture() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 16;
    let dir = TempDir::new()?;
    let mut shard_paths = Vec::new();
    let mut expected: Vec<(String, Vec<f32>)> = Vec::new();
    for s in 0..4_usize {
        let vals: Vec<f32> = (0..128).map(|i| (s * 1000 + i) as f32 * 0.125).collect();
        let name = format!("layer.{s}.w");
        let p = dir.path().join(format!("shard_{s}.safetensors"));
        write_valid_safetensors(&p, &name, &vals)?;
        shard_paths.push(p);
        expected.push((name, vals));
    }
    let repo = Arc::new(SafetensorsRepo::open_files(&shard_paths)?);
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let r = Arc::clone(&repo);
            let b = Arc::clone(&barrier);
            let exp = &expected;
            handles.push(s.spawn(move || {
                let mock = TortureBackend::new();
                b.wait();
                for iter in 0..16 {
                    let idx = (tid + iter) % exp.len();
                    let (ref name, ref exp_vals) = exp[idx];
                    let Ok(got) = r.load_f32_vec(name) else {
                        panic!("load_f32_vec failed");
                    };
                    assert_eq!(&got, exp_vals);
                }
                let names: Vec<String> = exp.iter().map(|(n, _)| n.clone()).collect();
                let Ok(cat) = r.load_concat_parallel(&mock, &names) else {
                    panic!("load_concat_parallel failed");
                };
                assert_eq!(cat.len_bytes(), 4 * 128 * 4);
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
    Ok(())
}

#[test]
fn model_runtime_concurrent_buffer_alloc_and_residency_lifecycle() -> Result<(), Box<dyn Error>> {
    const THREADS: usize = 16;
    let backend = Arc::new(TortureBackend::new());
    let rt = Arc::new(ModelRuntime::new(Arc::clone(&backend), TortureLibrary));
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let rt = Arc::clone(&rt);
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                b.wait();
                for cycle in 0..32 {
                    let len = 64 + ((tid * 13 + cycle * 7) % 1024);
                    let Ok(mut buf) = rt.alloc_buffer(len) else {
                        panic!("alloc_buffer failed");
                    };
                    assert!(buf.write_bytes(0, &[0xAB_u8; 16]).is_ok());
                    let mut res = rt.new_residency_set(4);
                    res.add_buffer(&buf);
                    res.commit_and_request();
                    assert_eq!(res.total_bytes(), buf.byte_len() as u64);
                    res.end_residency();
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });

    assert_eq!(backend.current_allocated_bytes(), 0);
    Ok(())
}

// ===========================================================================
// Section D: Quantization Outlier & Error-Budget Matrix (15 tests)
// ===========================================================================

#[test]
fn quant_q4_q8_100x_outlier_channel_snr_and_cosine_lower_bound() -> Result<(), Box<dyn Error>> {
    let out_dim = 16;
    let in_dim = 128;
    let mut state = 0xCAFE_BABE_1234_5678_u64;
    let mut src = Vec::with_capacity(out_dim * in_dim);
    for r in 0..out_dim {
        for c in 0..in_dim {
            let mut v = lcg_f32(&mut state) * 0.5;
            // Inject 100x outlier channel on column 17 and column 83.
            if c == 17 || c == 83 {
                v = if (r + c).is_multiple_of(2) {
                    50.0
                } else {
                    -50.0
                };
            }
            src.push(v);
        }
    }
    let (bytes, ref_f32) = bf16_bytes_from_f32(&src);

    for gs in [32_u32, 64, 128] {
        let (p4, s4, b4) = quantize_bf16_mlx_affine(&bytes, out_dim, in_dim, 4, gs)?;
        let dq4 = dequantize_mlx_affine_f32(&p4, &s4, &b4, out_dim, in_dim, 4, gs)?;
        let (cos4, snr4) = cosine_and_snr_db(&ref_f32, &dq4);

        let (p8, s8, b8) = quantize_bf16_mlx_affine(&bytes, out_dim, in_dim, 8, gs)?;
        let dq8 = dequantize_mlx_affine_f32(&p8, &s8, &b8, out_dim, in_dim, 8, gs)?;
        let (cos8, snr8) = cosine_and_snr_db(&ref_f32, &dq8);

        assert!(
            cos4 > 0.99,
            "Q4 gs={gs} cos={cos4} too low under 100x outlier"
        );
        assert!(snr4 > 20.0, "Q4 gs={gs} snr={snr4} dB too low");
        assert!(
            cos8 > 0.9999,
            "Q8 gs={gs} cos={cos8} too low under 100x outlier"
        );
        assert!(snr8 > 38.0, "Q8 gs={gs} snr={snr8} dB too low");
        assert!(
            snr8 > snr4 + 10.0,
            "Q8 SNR ({snr8:.2} dB) must strictly dominate Q4 ({snr4:.2} dB)"
        );
    }
    Ok(())
}

#[test]
fn quant_q4_q8_all_zero_groups_exact_zero_recovery() -> Result<(), Box<dyn Error>> {
    let out_dim = 8;
    let in_dim = 128;
    let src = vec![0.0_f32; out_dim * in_dim];
    let (bytes, _) = bf16_bytes_from_f32(&src);

    for bits in [4_u32, 8] {
        for gs in [32_u32, 64, 128] {
            let (p, s, b) = quantize_bf16_mlx_affine(&bytes, out_dim, in_dim, bits, gs)?;
            let dq = dequantize_mlx_affine_f32(&p, &s, &b, out_dim, in_dim, bits, gs)?;
            assert!(s.iter().all(|v| v.to_f32().is_finite()));
            assert!(b.iter().all(|v| v.to_f32().is_finite()));
            assert!(
                dq.iter().all(|&v| v == 0.0),
                "all-zero group must recover exact 0.0 for bits={bits} gs={gs}"
            );
        }
    }
    Ok(())
}

#[test]
fn quant_q4_q8_constant_nonzero_positive_and_negative_groups() -> Result<(), Box<dyn Error>> {
    let constants = [3.25_f32, -7.5, 1e-4, -1e-4, 1024.0, -1024.0];
    let in_dim = 64;
    for &c in &constants {
        let src = vec![c; 2 * in_dim];
        let (bytes, ref_f32) = bf16_bytes_from_f32(&src);
        for bits in [4_u32, 8] {
            let (p, s, b) = quantize_bf16_mlx_affine(&bytes, 2, in_dim, bits, 32)?;
            let dq = dequantize_mlx_affine_f32(&p, &s, &b, 2, in_dim, bits, 32)?;
            for (&got, &exp) in dq.iter().zip(&ref_f32) {
                assert!(got.is_finite());
                assert!(
                    (got - exp).abs() <= exp.abs() * 0.02 + 1e-6,
                    "constant {c} bits={bits}: got={got} exp={exp}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn quant_q4_q8_alternating_plus_minus_max_dynamic_range() -> Result<(), Box<dyn Error>> {
    let in_dim = 64;
    for amp in [1000.0_f32, 1e10_f32] {
        let src: Vec<f32> = (0..4 * in_dim)
            .map(|i| if i % 2 == 0 { amp } else { -amp })
            .collect();
        let (bytes, ref_f32) = bf16_bytes_from_f32(&src);
        for bits in [4_u32, 8] {
            let (p, s, b) = quantize_bf16_mlx_affine(&bytes, 4, in_dim, bits, 64)?;
            let dq = dequantize_mlx_affine_f32(&p, &s, &b, 4, in_dim, bits, 64)?;
            let (cos, snr) = cosine_and_snr_db(&ref_f32, &dq);
            assert!(dq.iter().all(|v| v.is_finite()));
            assert!(cos > 0.99, "amp={amp} bits={bits} cos={cos}");
            assert!(snr > 20.0, "amp={amp} bits={bits} snr={snr}");
        }
    }
    Ok(())
}

#[test]
fn quant_q4_q8_subnormals_1e_minus_38_finite_stability() -> Result<(), Box<dyn Error>> {
    let in_dim = 64;
    let src: Vec<f32> = (0..2 * in_dim)
        .map(|i| if i % 2 == 0 { 1e-38_f32 } else { -1e-38_f32 })
        .collect();
    let (bytes, _) = bf16_bytes_from_f32(&src);

    for bits in [4_u32, 8] {
        let (p, s, b) = quantize_bf16_mlx_affine(&bytes, 2, in_dim, bits, 32)?;
        let dq = dequantize_mlx_affine_f32(&p, &s, &b, 2, in_dim, bits, 32)?;
        assert!(s.iter().all(|v| v.to_f32().is_finite()));
        assert!(b.iter().all(|v| v.to_f32().is_finite()));
        assert!(dq.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn quant_q4_q8_inf_and_nan_poisoning_does_not_panic_and_isolates_groups()
-> Result<(), Box<dyn Error>> {
    let out_dim = 4;
    let in_dim = 64;
    let mut state = 0x1122_3344_5566_7788_u64;
    let clean: Vec<f32> = (0..out_dim * in_dim)
        .map(|_| lcg_f32(&mut state) * 2.0)
        .collect();
    let (clean_bytes, _) = bf16_bytes_from_f32(&clean);

    let mut poisoned = clean.clone();
    // Poison only row 0, group 0 (indices 0..32).
    poisoned[0] = f32::NAN;
    poisoned[5] = f32::INFINITY;
    poisoned[11] = f32::NEG_INFINITY;
    let (poison_bytes, _) = bf16_bytes_from_f32(&poisoned);

    for bits in [4_u32, 8] {
        let (cp, cs, cb) = quantize_bf16_mlx_affine(&clean_bytes, out_dim, in_dim, bits, 32)?;
        let cdq = dequantize_mlx_affine_f32(&cp, &cs, &cb, out_dim, in_dim, bits, 32)?;

        let (pp, ps, pb) = quantize_bf16_mlx_affine(&poison_bytes, out_dim, in_dim, bits, 32)?;
        let pdq = dequantize_mlx_affine_f32(&pp, &ps, &pb, out_dim, in_dim, bits, 32)?;

        // Group 1 of row 0 (32..64) and rows 1..4 (64..256) MUST be bit-for-bit identical!
        for idx in 32..(out_dim * in_dim) {
            assert_eq!(
                pdq[idx].to_bits(),
                cdq[idx].to_bits(),
                "bits={bits} poison leaked from group 0 into idx={idx}"
            );
        }
    }
    Ok(())
}

#[test]
fn quant_q4_q8_high_row_count_multithread_determinism() -> Result<(), Box<dyn Error>> {
    // out_dim = 257 triggers multi-threaded quantization across worker threads.
    let out_dim = 257;
    let in_dim = 64;
    let mut state = 0xDEAD_C0DE_55AA_1234_u64;
    let src: Vec<f32> = (0..out_dim * in_dim).map(|_| lcg_f32(&mut state)).collect();
    let (bytes, _) = bf16_bytes_from_f32(&src);

    for bits in [4_u32, 8] {
        let (p0, s0, b0) = quantize_bf16_mlx_affine(&bytes, out_dim, in_dim, bits, 64)?;
        for _ in 0..4 {
            let (p1, s1, b1) = quantize_bf16_mlx_affine(&bytes, out_dim, in_dim, bits, 64)?;
            assert_eq!(p0, p1);
            assert_eq!(s0, s1);
            assert_eq!(b0, b1);
        }
    }
    Ok(())
}

#[test]
fn fp8_e4m3_100x_outlier_channel_cosine_and_snr_budget() {
    let mut state = 0x9876_5432_10FE_DCBA_u64;
    let mut src: Vec<f32> = (0..1024).map(|_| lcg_f32(&mut state) * 0.5).collect();
    // 100x outlier channel.
    src[19] = 50.0;
    src[511] = -50.0;

    let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(&src);
    assert!(scale.is_finite() && scale > 0.0);
    let dq = dequantize_f8e4m3_to_f32(&q, scale);
    let (cos, snr) = cosine_and_snr_db(&src, &dq);
    assert!(cos > 0.995, "FP8 100x outlier cosine={cos} too low");
    assert!(snr > 20.0, "FP8 100x outlier SNR={snr} dB too low");
    assert!((dq[19] - 50.0).abs() <= 50.0 * 0.07);
    assert!((dq[511] + 50.0).abs() <= 50.0 * 0.07);
}

#[test]
fn fp8_e4m3_all_zero_constant_and_alternating_extremes() {
    // All zero
    let (qz, sz) = quantize_f32_to_f8e4m3_per_tensor(&[0.0_f32; 64]);
    assert_eq!(sz, 1.0);
    assert!(qz.iter().all(|&b| b == 0));

    // Constant nonzero
    let (qc, sc) = quantize_f32_to_f8e4m3_per_tensor(&[-42.0_f32; 64]);
    let dqc = dequantize_f8e4m3_to_f32(&qc, sc);
    assert!(dqc.iter().all(|&v| (v + 42.0).abs() < 1e-4));

    // Alternating +/- 1e30
    let alt: Vec<f32> = (0..64)
        .map(|i| if i % 2 == 0 { 1e30 } else { -1e30 })
        .collect();
    let (qa, sa) = quantize_f32_to_f8e4m3_per_tensor(&alt);
    let dqa = dequantize_f8e4m3_to_f32(&qa, sa);
    assert!(sa.is_finite() && sa > 0.0);
    for (&got, &exp) in dqa.iter().zip(&alt) {
        assert!(got.is_finite());
        assert!((got - exp).abs() <= exp.abs() * 1e-5);
    }
}

#[test]
fn fp8_e4m3_subnormal_and_non_finite_poison_matrix() {
    // Tiny finite scale where `1.0 / (amax / 448.0)` stays finite (amax = 1e-34).
    let tiny = [1e-34_f32, -1e-34, 0.0, 0.5e-34];
    let (qt, st) = quantize_f32_to_f8e4m3_per_tensor(&tiny);
    assert!(st.is_finite() && st > 0.0);
    let dqt = dequantize_f8e4m3_to_f32(&qt, st);
    assert!(dqt.iter().all(|v| v.is_finite()));
    assert_eq!(dqt[2], 0.0);

    // Mixed +/-Inf and NaN alongside finite values: scale stays finite and matches finite amax.
    let mixed = [1.0_f32, -2.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let (qm, sm) = quantize_f32_to_f8e4m3_per_tensor(&mixed);
    assert!(sm.is_finite() && (sm - 2.0 / 448.0).abs() < 1e-7);
    assert_eq!(qm[2], 0x7E);
    assert_eq!(qm[3], 0xFE);
    assert_eq!(qm[4], 0x7F);

    // Subnormal 1e-38 audit: `1.0 / (1e-38 / 448.0)` overflows f32::MAX to +Inf in current
    // `quantize_f32_to_f8e4m3_per_tensor`; must still never panic and scale remains finite.
    let sub = [1e-38_f32, -1e-38, 0.0];
    let (qs, ss) = quantize_f32_to_f8e4m3_per_tensor(&sub);
    assert!(ss.is_finite() && ss > 0.0);
    assert_eq!(qs.len(), 3);
}

#[test]
fn fp8_e4m3_to_bf16_exhaustive_256_pattern_equivalence() {
    for b in 0_u8..=255 {
        let via_helper = f8e4m3_to_bf16(b);
        let via_f32 = bf16::from_f32(f8e4m3_to_f32(b));
        if via_f32.is_nan() {
            assert!(via_helper.is_nan(), "byte 0x{b:02X} expected NaN");
        } else {
            assert_eq!(
                via_helper.to_bits(),
                via_f32.to_bits(),
                "byte 0x{b:02X} bf16 bit mismatch"
            );
        }
    }
}

#[test]
fn quant_weight_concat_rows_u32_out_dim_overflow_rejection() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    let mk = |out_dim: u32| -> CoreResult<QuantWeight<TortureBackend>> {
        Ok(QuantWeight {
            w_q: backend.alloc_buffer(16, Placement::Host)?,
            scales: backend.alloc_buffer(4, Placement::Host)?,
            biases: backend.alloc_buffer(4, Placement::Host)?,
            out_dim,
            in_dim: 32,
            bits: 4,
            group_size: 32,
        })
    };
    let a = mk(u32::MAX - 1)?;
    let b = mk(2)?;
    let err = QuantWeight::concat_rows(&backend, &[&a, &b]);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn quant_weight_concat_rows_scales_biases_length_mismatch_rejection() -> Result<(), Box<dyn Error>>
{
    let backend = TortureBackend::new();
    let bad = QuantWeight {
        w_q: backend.alloc_buffer(16, Placement::Host)?,
        scales: backend.alloc_buffer(8, Placement::Host)?,
        biases: backend.alloc_buffer(4, Placement::Host)?,
        out_dim: 1,
        in_dim: 32,
        bits: 4,
        group_size: 32,
    };
    let err = QuantWeight::concat_rows(&backend, &[&bad]);
    assert!(matches!(err, Err(BackendError::InvalidArgs { .. })));
    Ok(())
}

#[test]
fn quant_weight_concat_rows_device_placement_rejection_zero_leak() -> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();
    let dev_part = QuantWeight {
        w_q: backend.alloc_buffer(32, Placement::Device)?,
        scales: backend.alloc_buffer(4, Placement::Device)?,
        biases: backend.alloc_buffer(4, Placement::Device)?,
        out_dim: 2,
        in_dim: 32,
        bits: 4,
        group_size: 32,
    };
    let baseline = backend.current_allocated_bytes();
    assert!(matches!(
        QuantWeight::concat_rows(&backend, &[&dev_part]),
        Err(BackendError::InvalidArgs { .. })
    ));
    // Any temporary output buffers allocated inside `concat_rows` must have been dropped cleanly.
    assert_eq!(backend.current_allocated_bytes(), baseline);
    Ok(())
}

#[test]
fn quant_weight_slice_and_compact_q3_q5_q6_overflow_and_zero_group_size_rejection()
-> Result<(), Box<dyn Error>> {
    let backend = TortureBackend::new();

    // Valid Q3, Q5, Q6 weights (in_dim = 64, group_size = 32 -> 2 groups/row).
    for bits in [3_u32, 5, 6] {
        let w_row_bytes = (64 * bits as usize) / 8;
        let out_dim = 4_u32;
        let qw: QuantWeight<TortureBackend> = QuantWeight {
            w_q: backend.alloc_buffer(out_dim as usize * w_row_bytes, Placement::Host)?,
            scales: backend.alloc_buffer(out_dim as usize * 4, Placement::Host)?,
            biases: backend.alloc_buffer(out_dim as usize * 4, Placement::Host)?,
            out_dim,
            in_dim: 64,
            bits,
            group_size: 32,
        };
        let sliced = qw.slice_rows_view(2)?;
        assert_eq!(sliced.out_dim, 2);
        assert_eq!(sliced.w_q.len_bytes(), 2 * w_row_bytes);

        let compacted = qw.compact_rows(&backend, &[3, 0, 2])?;
        assert_eq!(compacted.out_dim, 3);
        assert_eq!(compacted.w_q.len_bytes(), 3 * w_row_bytes);
    }

    // group_size = 0 must be rejected cleanly in both slice_rows_view and compact_rows.
    let zero_gs = QuantWeight {
        w_q: backend.alloc_buffer(32, Placement::Host)?,
        scales: backend.alloc_buffer(4, Placement::Host)?,
        biases: backend.alloc_buffer(4, Placement::Host)?,
        out_dim: 2,
        in_dim: 32,
        bits: 4,
        group_size: 0,
    };
    assert!(matches!(
        zero_gs.slice_rows_view(1),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        zero_gs.compact_rows(&backend, &[0]),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Truncated source weight buffer must be rejected cleanly in compact_rows.
    let truncated = QuantWeight {
        w_q: backend.alloc_buffer(8, Placement::Host)?,
        scales: backend.alloc_buffer(4, Placement::Host)?,
        biases: backend.alloc_buffer(4, Placement::Host)?,
        out_dim: 2,
        in_dim: 64,
        bits: 4,
        group_size: 32,
    };
    assert!(matches!(
        truncated.compact_rows(&backend, &[1]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

// Keep unused PathBuf import out of warnings by verifying open_files with PathBuf works in compile.
#[allow(dead_code)]
fn _assert_pathbuf_api(_: &[PathBuf]) {}
