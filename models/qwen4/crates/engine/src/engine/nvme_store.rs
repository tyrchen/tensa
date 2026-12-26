//! NVMe Cold Page Store for 1M-context Qwen4 Paged Q4 QSA KV caching
//! (`clade:DES-458`, Phase 3).
//!
//! Stores evicted `40 KiB` (10 × 4 KiB sector aligned) Group-32 Q4 KV pages in a private (`0600`)
//! session spill file with:
//! - **Lazy file creation**: zero directories or temp files are touched on disk until the very
//!   first cold page is actually evicted (zero FD/disk overhead for sessions fitting in the hot
//!   pool).
//! - Lock-free positional `pread`/`pwrite` (`std::os::unix::fs::FileExt` on Unix) inside the
//!   synchronous GPU forward loop — zero `unsafe`, zero per-page heap allocations on read.
//! - Refcounted Copy-on-Write (`CoW`) snapshot sharing via [`NvmeColdStore::fork_cow`] so
//!   `/v1/state/fork` duplicates only lightweight metadata (~64 KiB) with zero disk copies.
//! - Guaranteed temp-file cleanup when the last handle drops (`Drop` on `ColdStoreBacking`).
//! - Hard disk-space cap (`max_file_bytes`) and spill-directory path validation.
#![forbid(unsafe_code)]
// Synchronous GPU decode/prefill steps perform positional `pread`/`pwrite` directly on the spill
// file outside Tokio tasks; `std::fs` is isolated strictly to this module.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, File, OpenOptions},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::engine::error::{EngineError, Result};

/// Default maximum spill file size (`16 GiB`, comfortably covering 1M tokens across 10 QSA layers
/// + CoW forks while bounding runaway disk usage).
pub const DEFAULT_MAX_SPILL_BYTES: u64 = 16_u64 * 1024 * 1024 * 1024;

/// Maximum number of dirty `40 KiB` KV pages buffered in the async background write-back queue
/// (~2.5 MiB peak RAM; bounds memory while hiding NVMe `pwrite` latency from GPU decode).
const MAX_ASYNC_DIRTY_PAGES: usize = 64;

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);
static NVME_ASYNC_INFLIGHT_HITS: AtomicU64 = AtomicU64::new(0);

/// Returns the cumulative count of NVMe cold-KV page reads served directly from the
/// in-flight RAM write-back cache (zero NVMe round-trip).
#[must_use]
pub fn nvme_async_inflight_hits() -> u64 {
    NVME_ASYNC_INFLIGHT_HITS.load(Ordering::Relaxed)
}

fn async_flush_enabled() -> bool {
    std::env::var("TENSA_NVME_ASYNC_FLUSH")
        .ok()
        .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off" | "no"))
}

fn apply_nocache_hint(file: &File) {
    #[cfg(target_os = "macos")]
    {
        if let Err(err) = tensa_metal::set_file_nocache(file) {
            tracing::debug!(error = %err, "F_NOCACHE hint skipped on NVMe spill file");
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = file;
    }
}

#[derive(Debug)]
struct OpenedSpillFile {
    path: PathBuf,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
}

impl OpenedSpillFile {
    fn write_raw(&self, off: u64, data: &[u8]) -> Result<()> {
        #[cfg(unix)]
        {
            self.file.write_all_at(data, off).map_err(|e| {
                EngineError::InvalidInput(format!(
                    "NVMe cold store write_all_at(off={off}) failed: {e}"
                ))
            })
        }
        #[cfg(not(unix))]
        {
            let mut guard = self.file.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store mutex poisoned".to_owned())
            })?;
            guard
                .seek(SeekFrom::Start(off))
                .and_then(|_| guard.write_all(data))
                .map_err(|e| {
                    EngineError::InvalidInput(format!("NVMe cold store write failed: {e}"))
                })
        }
    }
}

#[derive(Debug, Default)]
struct AsyncFlushState {
    queue: VecDeque<(u64, Arc<[u8]>)>,
    inflight: HashMap<u64, Arc<[u8]>>,
    active_workers: usize,
    shutdown: bool,
    sticky_error: Option<String>,
}

#[derive(Debug)]
struct AsyncFlusher {
    state: Arc<(Mutex<AsyncFlushState>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl AsyncFlusher {
    fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(AsyncFlushState::default()), Condvar::new())),
            worker: Mutex::new(None),
        }
    }

    fn ensure_worker(&self, opened: &Arc<OpenedSpillFile>, page_bytes: usize) -> Result<()> {
        let mut guard = self.worker.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe async flush worker mutex poisoned".to_owned())
        })?;
        if guard.is_some() {
            return Ok(());
        }
        let state = Arc::clone(&self.state);
        let file = Arc::clone(opened);
        let pb = page_bytes as u64;
        let handle = thread::Builder::new()
            .name("tensa-nvme-flush".to_owned())
            .spawn(move || {
                let (lock, cv) = &*state;
                loop {
                    let job = {
                        let Ok(mut st) = lock.lock() else {
                            return;
                        };
                        while st.queue.is_empty() && !st.shutdown {
                            let Ok(next) = cv.wait(st) else {
                                return;
                            };
                            st = next;
                        }
                        if let Some(item) = st.queue.pop_front() {
                            st.active_workers = st.active_workers.saturating_add(1);
                            cv.notify_all();
                            Some(item)
                        } else {
                            None
                        }
                    };
                    let Some((slot, bytes)) = job else {
                        return;
                    };
                    let write_res = slot
                        .checked_mul(pb)
                        .ok_or_else(|| {
                            EngineError::InvalidInput(
                                "NVMe cold KV store file offset overflow".to_owned(),
                            )
                        })
                        .and_then(|off| file.write_raw(off, &bytes));
                    if let Ok(mut st) = lock.lock() {
                        if let Err(err) = write_res
                            && st.sticky_error.is_none()
                        {
                            st.sticky_error = Some(err.to_string());
                        }
                        // Only remove from `inflight` if no newer write superseded this slot!
                        if let Some(cur) = st.inflight.get(&slot)
                            && Arc::ptr_eq(cur, &bytes)
                        {
                            st.inflight.remove(&slot);
                        }
                        st.active_workers = st.active_workers.saturating_sub(1);
                        cv.notify_all();
                    }
                }
            })
            .map_err(|e| {
                EngineError::InvalidInput(format!("failed to spawn NVMe flush worker: {e}"))
            })?;
        *guard = Some(handle);
        Ok(())
    }

    fn enqueue(
        &self,
        opened: &Arc<OpenedSpillFile>,
        page_bytes: usize,
        slot: u64,
        data: &[u8],
    ) -> Result<()> {
        self.ensure_worker(opened, page_bytes)?;
        let bytes: Arc<[u8]> = Arc::from(data);
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe async flush state mutex poisoned".to_owned())
        })?;
        if let Some(ref err) = st.sticky_error {
            return Err(EngineError::InvalidInput(err.clone()));
        }
        while st.queue.len() >= MAX_ASYNC_DIRTY_PAGES && !st.shutdown {
            st = cv.wait(st).map_err(|_| {
                EngineError::InvalidInput("NVMe async flush condvar wait poisoned".to_owned())
            })?;
        }
        if let Some(ref err) = st.sticky_error {
            return Err(EngineError::InvalidInput(err.clone()));
        }
        st.inflight.insert(slot, Arc::clone(&bytes));
        st.queue.push_back((slot, bytes));
        cv.notify_one();
        Ok(())
    }

    fn read_inflight(&self, slot: u64, dst: &mut [u8]) -> Result<bool> {
        let (lock, _) = &*self.state;
        let st = lock.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe async flush state mutex poisoned".to_owned())
        })?;
        if let Some(bytes) = st.inflight.get(&slot) {
            if bytes.len() != dst.len() {
                return Err(EngineError::InvalidInput(format!(
                    "in-flight cold store page size mismatch: got {}, expected {}",
                    dst.len(),
                    bytes.len()
                )));
            }
            dst.copy_from_slice(bytes);
            NVME_ASYNC_INFLIGHT_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }
        Ok(false)
    }

    fn flush_all(&self) -> Result<()> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe async flush state mutex poisoned".to_owned())
        })?;
        while !st.queue.is_empty() || st.active_workers > 0 {
            st = cv.wait(st).map_err(|_| {
                EngineError::InvalidInput("NVMe async flush condvar wait poisoned".to_owned())
            })?;
        }
        if let Some(ref err) = st.sticky_error {
            return Err(EngineError::InvalidInput(err.clone()));
        }
        Ok(())
    }

    fn shutdown(&self) {
        let (lock, cv) = &*self.state;
        if let Ok(mut st) = lock.lock() {
            st.shutdown = true;
            cv.notify_all();
        }
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

#[derive(Debug)]
struct ColdStoreBacking {
    spill_dir: PathBuf,
    opened: Mutex<Option<Arc<OpenedSpillFile>>>,
    page_bytes: usize,
    max_slots: u64,
    next_slot: AtomicU64,
    async_flush: bool,
    flusher: AsyncFlusher,
}

impl ColdStoreBacking {
    fn ensure_file(&self) -> Result<Arc<OpenedSpillFile>> {
        let mut guard = self.opened.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe cold store file mutex poisoned".to_owned())
        })?;
        if let Some(ref existing) = *guard {
            return Ok(Arc::clone(existing));
        }

        fs::create_dir_all(&self.spill_dir).map_err(|e| {
            EngineError::InvalidConfig(format!(
                "failed to create NVMe spill dir {}: {e}",
                self.spill_dir.display()
            ))
        })?;
        let canonical_dir = fs::canonicalize(&self.spill_dir).map_err(|e| {
            EngineError::InvalidConfig(format!(
                "failed to canonicalize NVMe spill dir {}: {e}",
                self.spill_dir.display()
            ))
        })?;

        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        let mut created: Option<(PathBuf, File)> = None;
        for _ in 0..16 {
            let seq = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let filename = format!("tensa-qwen4-kv-{pid}-{nanos:x}-{seq}.spill");
            let candidate = canonical_dir.join(filename);
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(f) => {
                    created = Some((candidate, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(EngineError::InvalidConfig(format!(
                        "failed to create NVMe spill file {}: {e}",
                        candidate.display()
                    )));
                }
            }
        }
        let Some((path, file)) = created else {
            return Err(EngineError::InvalidConfig(
                "exhausted attempts to create unique NVMe spill file".to_owned(),
            ));
        };
        apply_nocache_hint(&file);

        let opened = Arc::new(OpenedSpillFile {
            path,
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
        });
        *guard = Some(Arc::clone(&opened));
        Ok(opened)
    }

    fn current_file(&self) -> Result<Option<Arc<OpenedSpillFile>>> {
        let guard = self.opened.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe cold store file mutex poisoned".to_owned())
        })?;
        Ok(guard.as_ref().map(Arc::clone))
    }

    fn alloc_slot(&self) -> Result<u64> {
        let slot = self.next_slot.fetch_add(1, Ordering::Relaxed);
        if slot >= self.max_slots {
            return Err(EngineError::InvalidInput(format!(
                "NVMe cold KV store reached max capacity ({} slots × {} B)",
                self.max_slots, self.page_bytes
            )));
        }
        Ok(slot)
    }

    fn slot_offset(&self, slot: u64) -> Result<u64> {
        slot.checked_mul(self.page_bytes as u64).ok_or_else(|| {
            EngineError::InvalidInput("NVMe cold KV store file offset overflow".to_owned())
        })
    }

    fn write_slot(&self, slot: u64, data: &[u8]) -> Result<()> {
        if data.len() != self.page_bytes {
            return Err(EngineError::InvalidInput(format!(
                "cold store page write size mismatch: got {}, expected {}",
                data.len(),
                self.page_bytes
            )));
        }
        let opened = self.ensure_file()?;
        if self.async_flush {
            return self.flusher.enqueue(&opened, self.page_bytes, slot, data);
        }
        let off = self.slot_offset(slot)?;
        opened.write_raw(off, data)
    }

    fn flush_all(&self) -> Result<()> {
        if self.async_flush {
            self.flusher.flush_all()?;
        }
        Ok(())
    }

    fn read_slot(&self, slot: u64, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.page_bytes {
            return Err(EngineError::InvalidInput(format!(
                "cold store page read size mismatch: got {}, expected {}",
                dst.len(),
                self.page_bytes
            )));
        }
        // Serve recently spilled dirty pages directly from the in-flight RAM write-back cache
        // (zero read-after-write race, zero NVMe round-trip!).
        if self.async_flush && self.flusher.read_inflight(slot, dst)? {
            return Ok(());
        }
        let Some(opened) = self.current_file()? else {
            return Err(EngineError::InvalidInput(
                "NVMe cold store read attempted before any page was spilled".to_owned(),
            ));
        };
        let off = self.slot_offset(slot)?;
        #[cfg(unix)]
        {
            opened.file.read_exact_at(dst, off).map_err(|e| {
                EngineError::InvalidInput(format!(
                    "NVMe cold store read_exact_at(off={off}) failed: {e}"
                ))
            })?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = opened.file.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store mutex poisoned".to_owned())
            })?;
            guard
                .seek(SeekFrom::Start(off))
                .and_then(|_| guard.read_exact(dst))
                .map_err(|e| {
                    EngineError::InvalidInput(format!("NVMe cold store read failed: {e}"))
                })?;
        }
        Ok(())
    }
}

impl Drop for ColdStoreBacking {
    fn drop(&mut self) {
        self.flusher.shutdown();
        if let Ok(mut guard) = self.opened.lock()
            && let Some(opened) = guard.take()
        {
            let _ = fs::remove_file(&opened.path);
        }
    }
}

#[derive(Debug)]
struct ReadonlyBacking {
    path: PathBuf,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    page_bytes: usize,
    total_slots: u64,
}

impl ReadonlyBacking {
    fn open(path: &Path, page_bytes: usize) -> Result<Self> {
        if page_bytes == 0 {
            return Err(EngineError::InvalidConfig(
                "NVMe cold store page_bytes must be > 0".to_owned(),
            ));
        }
        let file = OpenOptions::new().read(true).open(path).map_err(|e| {
            EngineError::InvalidInput(format!(
                "failed to open read-only snapshot spill file {}: {e}",
                path.display()
            ))
        })?;
        apply_nocache_hint(&file);
        let len = file
            .metadata()
            .map_err(|e| {
                EngineError::InvalidInput(format!(
                    "failed to stat read-only snapshot spill file {}: {e}",
                    path.display()
                ))
            })?
            .len();
        let pb = page_bytes as u64;
        if !len.is_multiple_of(pb) {
            return Err(EngineError::InvalidInput(format!(
                "snapshot spill file {} length {len} is not a multiple of page_bytes={page_bytes}",
                path.display()
            )));
        }
        Ok(Self {
            path: path.to_path_buf(),
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            page_bytes,
            total_slots: len / pb,
        })
    }

    fn read_slot(&self, slot: u64, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.page_bytes {
            return Err(EngineError::InvalidInput(format!(
                "cold store page read size mismatch: got {}, expected {}",
                dst.len(),
                self.page_bytes
            )));
        }
        if slot >= self.total_slots {
            return Err(EngineError::InvalidInput(format!(
                "read-only snapshot slot {slot} >= total_slots {}",
                self.total_slots
            )));
        }
        let off = slot.checked_mul(self.page_bytes as u64).ok_or_else(|| {
            EngineError::InvalidInput("read-only snapshot offset overflow".to_owned())
        })?;
        #[cfg(unix)]
        {
            self.file.read_exact_at(dst, off).map_err(|e| {
                EngineError::InvalidInput(format!(
                    "read-only snapshot read_exact_at(path={}, off={off}) failed: {e}",
                    self.path.display()
                ))
            })?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = self.file.lock().map_err(|_| {
                EngineError::InvalidInput("read-only snapshot mutex poisoned".to_owned())
            })?;
            guard
                .seek(SeekFrom::Start(off))
                .and_then(|_| guard.read_exact(dst))
                .map_err(|e| {
                    EngineError::InvalidInput(format!(
                        "read-only snapshot read(path={}) failed: {e}",
                        self.path.display()
                    ))
                })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotOrigin {
    /// Immutable page stored in a persisted snapshot's `kv_pages.spill` file.
    ReadonlyBase,
    /// Writable page stored in the session's private temp overlay `ColdStoreBacking`.
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ColdSlot {
    origin: SlotOrigin,
    file_slot: u64,
    /// When `true`, this slot is shared (either with a CoW fork or an immutable snapshot base)
    /// and must be copied to a fresh slot in the overlay on write.
    shared: bool,
}

/// Sparse per-layer `(logical_page, file_slot)` cold-storage mapping persisted in snapshots.
pub type LayerSlotMap = Vec<(u32, u64)>;

/// Per-layer Copy-on-Write NVMe cold page store handle.
///
/// Multiple [`NvmeColdStore`] handles (across QSA layers of one session, or across forked
/// `/v1/state/fork` snapshots) share ONE lazily created writable overlay temp file via
/// `Arc<ColdStoreBacking>`, plus an optional immutable read-only base file (`Arc<ReadonlyBacking>`)
/// when loaded from a persisted KV snapshot. Zero overlay files are created on disk unless a page
/// actually spills or mutates; once created, the overlay temp file is unlinked automatically when
/// the final handle drops (the read-only base file is never modified or unlinked).
#[derive(Debug)]
pub struct NvmeColdStore {
    base: Option<Arc<ReadonlyBacking>>,
    backing: Arc<ColdStoreBacking>,
    /// Logical page -> backing file slot map (`None` if never spilled). Wrapped in an uncontended
    /// `Mutex` so [`Self::fork_cow`] can mark slots shared through `&self` (e.g., `clone_on_gpu`).
    slots: Mutex<Vec<Option<ColdSlot>>>,
}

/// Validates a caller-supplied spill directory path against NUL bytes and parent traversal (`..`).
fn validate_spill_dir(dir: &Path) -> Result<()> {
    let raw = dir.to_string_lossy();
    if raw.is_empty() || raw.contains('\0') {
        return Err(EngineError::InvalidConfig(
            "NVMe spill directory must be non-empty and contain no NUL bytes".to_owned(),
        ));
    }
    for comp in dir.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(EngineError::InvalidConfig(format!(
                "NVMe spill directory must not contain '..': {}",
                dir.display()
            )));
        }
    }
    Ok(())
}

/// Returns the default temporary spill directory (`std::env::temp_dir().join("tensa-qwen4-kv")`).
#[must_use]
pub fn default_spill_dir() -> PathBuf {
    std::env::temp_dir().join("tensa-qwen4-kv")
}

impl NvmeColdStore {
    /// Creates `num_layers` per-layer [`NvmeColdStore`] handles sharing one lazily created backing
    /// spill file under `spill_dir` (zero disk IO until the first cold page is written).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] on invalid directory/sizes.
    pub fn create_session_stores(
        spill_dir: &Path,
        page_bytes: usize,
        num_logical_pages: u32,
        num_layers: usize,
        max_file_bytes: u64,
    ) -> Result<Vec<Self>> {
        validate_spill_dir(spill_dir)?;
        if page_bytes == 0 || !page_bytes.is_multiple_of(4096) {
            return Err(EngineError::InvalidConfig(format!(
                "NVMe cold store page_bytes ({page_bytes}) must be a positive multiple of 4096"
            )));
        }
        let max_slots = max_file_bytes / (page_bytes as u64);
        if max_slots == 0 {
            return Err(EngineError::InvalidConfig(
                "NVMe cold store max_file_bytes too small for a single page".to_owned(),
            ));
        }

        let backing = Arc::new(ColdStoreBacking {
            spill_dir: spill_dir.to_path_buf(),
            opened: Mutex::new(None),
            page_bytes,
            max_slots,
            next_slot: AtomicU64::new(0),
            async_flush: async_flush_enabled(),
            flusher: AsyncFlusher::new(),
        });

        let cap = num_logical_pages as usize;
        Ok((0..num_layers)
            .map(|_| Self {
                base: None,
                backing: Arc::clone(&backing),
                slots: Mutex::new(vec![None; cap]),
            })
            .collect())
    }

    /// Mounts a persisted read-only snapshot `spill_path` across `layer_slot_maps.len()` QSA
    /// layers with a lazily created session-private CoW overlay under `overlay_spill_dir`.
    ///
    /// Every `(logical_page, file_slot)` pair is validated up front against the file's slot count
    /// and `num_logical_pages`. The read-only file is never written to or unlinked on `Drop`; any
    /// subsequent cold page writes go to the session's private overlay file.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] / [`EngineError::InvalidInput`] on invalid paths,
    /// size mismatch, or out-of-range slot mappings.
    pub fn open_readonly_session(
        spill_path: Option<&Path>,
        overlay_spill_dir: &Path,
        page_bytes: usize,
        num_logical_pages: u32,
        layer_slot_maps: &[&[(u32, u64)]],
        max_overlay_bytes: u64,
    ) -> Result<Vec<Self>> {
        validate_spill_dir(overlay_spill_dir)?;
        if page_bytes == 0 || max_overlay_bytes < page_bytes as u64 {
            return Err(EngineError::InvalidConfig(format!(
                "invalid NVMe cold store sizes: page_bytes={page_bytes}, \
                 max_overlay_bytes={max_overlay_bytes}"
            )));
        }
        let base = spill_path
            .map(|p| ReadonlyBacking::open(p, page_bytes).map(Arc::new))
            .transpose()?;
        let base_slots = base.as_ref().map_or(0, |b| b.total_slots);
        let overlay = Arc::new(ColdStoreBacking {
            spill_dir: overlay_spill_dir.to_path_buf(),
            opened: Mutex::new(None),
            page_bytes,
            max_slots: max_overlay_bytes / (page_bytes as u64),
            next_slot: AtomicU64::new(0),
            async_flush: async_flush_enabled(),
            flusher: AsyncFlusher::new(),
        });

        let mut stores = Vec::with_capacity(layer_slot_maps.len());
        for &pairs in layer_slot_maps {
            let mut table = vec![None; num_logical_pages as usize];
            for &(lp, file_slot) in pairs {
                let Some(entry) = table.get_mut(lp as usize) else {
                    return Err(EngineError::InvalidInput(format!(
                        "snapshot logical page {lp} >= num_logical_pages {num_logical_pages}"
                    )));
                };
                if file_slot >= base_slots {
                    return Err(EngineError::InvalidInput(format!(
                        "snapshot file_slot {file_slot} >= spill total_slots {base_slots}"
                    )));
                }
                *entry = Some(ColdSlot {
                    origin: SlotOrigin::ReadonlyBase,
                    file_slot,
                    shared: true,
                });
            }
            stores.push(Self {
                base: base.as_ref().map(Arc::clone),
                backing: Arc::clone(&overlay),
                slots: Mutex::new(table),
            });
        }
        Ok(stores)
    }

    /// Creates a single-layer [`NvmeColdStore`] backed by its own lazily created spill file.
    ///
    /// # Errors
    ///
    /// Propagates directory validation or size errors.
    pub fn create_single(
        spill_dir: &Path,
        page_bytes: usize,
        num_logical_pages: u32,
        max_file_bytes: u64,
    ) -> Result<Self> {
        let mut stores = Self::create_session_stores(
            spill_dir,
            page_bytes,
            num_logical_pages,
            1,
            max_file_bytes,
        )?;
        stores.pop().ok_or_else(|| {
            EngineError::InvalidConfig("failed to create single NVMe cold store".to_owned())
        })
    }

    /// Configured spill directory path.
    #[must_use]
    pub fn spill_dir(&self) -> &Path {
        &self.backing.spill_dir
    }

    /// Path of the underlying spill file once lazily created (`None` if no page has spilled yet).
    #[must_use]
    pub fn spill_path(&self) -> Option<PathBuf> {
        self.backing
            .opened
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|o| o.path.clone()))
    }

    /// Exact byte size per cold page (`40,960` for Qwen4 Group-32 Q4).
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.backing.page_bytes
    }

    /// Number of cold file slots currently allocated across all handles sharing this backing file.
    #[must_use]
    pub fn allocated_slots(&self) -> u64 {
        self.backing.next_slot.load(Ordering::Relaxed)
    }

    /// Returns `true` if `logical_page` has been persisted to the cold store.
    #[must_use]
    pub fn contains(&self, logical_page: u32) -> bool {
        self.slots
            .lock()
            .ok()
            .and_then(|g| g.get(logical_page as usize).copied())
            .flatten()
            .is_some()
    }

    /// Grows the logical page table if `max_ctx` expands.
    pub fn grow_logical_pages(&mut self, new_num_logical_pages: u32) {
        if let Ok(mut guard) = self.slots.lock() {
            let target = new_num_logical_pages as usize;
            if target > guard.len() {
                guard.resize(target, None);
            }
        }
    }

    /// Resets all logical page mappings for cache reuse (existing file slots become unreferenced;
    /// when `reset` is called on an unshared session, slots are reclaimed only if refcount == 1).
    pub fn reset(&mut self) {
        self.base = None;
        if let Ok(mut guard) = self.slots.lock() {
            guard.fill(None);
        }
        if Arc::strong_count(&self.backing) == 1 {
            self.backing.next_slot.store(0, Ordering::Relaxed);
        }
    }

    /// Creates an empty sibling handle sharing the same underlying session spill file backing
    /// (used for lazily-created auxiliary layers such as the 1-layer Lightning MTP cache so all
    /// layers remain in one session spill file and qualify for zero-copy APFS/reflink snapshot
    /// export).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if the internal slot-table lock is poisoned.
    pub fn new_sibling(&self) -> Result<Self> {
        let len = self
            .slots
            .lock()
            .map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?
            .len();
        Ok(Self {
            base: None,
            backing: Arc::clone(&self.backing),
            slots: Mutex::new(vec![None; len]),
        })
    }

    /// Creates a zero-copy Copy-on-Write (`CoW`) fork of this cold store handle.
    ///
    /// Both `self` and the returned child mark all existing cold slots as `shared = true`, so any
    /// subsequent write to a shared logical page in either handle allocates a fresh backing slot
    /// without mutating the other handle's view.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if the internal slot-table lock is poisoned.
    pub fn fork_cow(&self) -> Result<Self> {
        let mut guard = self.slots.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
        })?;
        for slot in guard.iter_mut() {
            if let Some(s) = slot.as_mut() {
                s.shared = true;
            }
        }
        Ok(Self {
            base: self.base.as_ref().map(Arc::clone),
            backing: Arc::clone(&self.backing),
            slots: Mutex::new(guard.clone()),
        })
    }

    /// Exports all live cold pages across `stores` into a clean, immutable snapshot file at
    /// `dst_path`, returning `(total_slots, per_layer_slot_pairs)`.
    ///
    /// Fast path: when all live slots reside contiguously in a single overlay file with zero dead
    /// CoW holes (`base.is_none()` and `live_slots == allocated_slots`), uses `std::fs::copy`
    /// (which invokes kernel CoW `fclonefileat` on macOS APFS and `copy_file_range`/reflink on
    /// Linux — `< 1 ms`, zero extra disk blocks!).
    ///
    /// General path (merged `base + overlay` or fragmented CoW slots): compacts all live pages
    /// sequentially into `dst_path` with dense `0..total_slots` IDs.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on IO failure, inconsistent page sizes, or poisoned
    /// locks.
    pub fn export_session_spill_file(
        stores: &[&Self],
        dst_path: &Path,
    ) -> Result<(u64, Vec<LayerSlotMap>)> {
        if stores.is_empty() {
            return Ok((0, Vec::new()));
        }
        let page_bytes = stores[0].backing.page_bytes;
        let first_backing = &stores[0].backing;

        // Collect all live (logical_page, ColdSlot) entries per layer.
        let mut live_per_layer: Vec<Vec<(u32, ColdSlot)>> = Vec::with_capacity(stores.len());
        let mut total_live: u64 = 0;
        let mut all_single_overlay = true;
        for s in stores {
            if s.backing.page_bytes != page_bytes {
                return Err(EngineError::InvalidInput(
                    "inconsistent page_bytes across QSA cold stores during snapshot export"
                        .to_owned(),
                ));
            }
            if !Arc::ptr_eq(&s.backing, first_backing) || s.base.is_some() {
                all_single_overlay = false;
            }
            let guard = s.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            let mut entries = Vec::new();
            for (lp, opt) in guard.iter().enumerate() {
                if let Some(cs) = *opt {
                    if cs.origin != SlotOrigin::Overlay {
                        all_single_overlay = false;
                    }
                    entries.push((lp as u32, cs));
                    total_live = total_live.saturating_add(1);
                }
            }
            live_per_layer.push(entries);
        }

        if total_live == 0 {
            return Ok((0, vec![Vec::new(); stores.len()]));
        }

        // Drain any in-flight async dirty writes before cloning or compacting the spill file!
        for s in stores {
            s.backing.flush_all()?;
        }

        // Zero-copy fast path: single backing file with zero dead CoW holes -> `fs::copy`
        // triggers instant APFS CoW `fclonefileat` on macOS and `copy_file_range` on Linux!
        let allocated = first_backing.next_slot.load(Ordering::Relaxed);
        if all_single_overlay
            && total_live == allocated
            && let Some(opened) = first_backing.current_file()?
        {
            let expected_len = allocated.checked_mul(page_bytes as u64).ok_or_else(|| {
                EngineError::InvalidInput("snapshot spill size overflow".to_owned())
            })?;
            #[cfg(unix)]
            let cur_len = opened.file.metadata().map(|m| m.len()).unwrap_or(0);
            #[cfg(not(unix))]
            let cur_len = opened
                .file
                .lock()
                .ok()
                .and_then(|f| f.metadata().ok())
                .map(|m| m.len())
                .unwrap_or(0);
            if cur_len == expected_len {
                fs::copy(&opened.path, dst_path).map_err(|e| {
                    EngineError::InvalidInput(format!(
                        "failed to clone spill file {} -> {}: {e}",
                        opened.path.display(),
                        dst_path.display()
                    ))
                })?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(dst_path, fs::Permissions::from_mode(0o600));
                }
                if let Ok(f) = OpenOptions::new().read(true).open(dst_path) {
                    let _ = f.sync_all();
                }
                let maps = live_per_layer
                    .into_iter()
                    .map(|entries| {
                        entries
                            .into_iter()
                            .map(|(lp, cs)| (lp, cs.file_slot))
                            .collect()
                    })
                    .collect();
                return Ok((allocated, maps));
            }
        }

        // General compacting path: stream all live pages (from both ReadOnlyBase and Overlay)
        // into a clean, hole-free `dst_path` with dense `0..total_live` slots.
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            opts.mode(0o600);
        }
        let mut out_file = opts.open(dst_path).map_err(|e| {
            EngineError::InvalidInput(format!(
                "failed to create snapshot spill file {}: {e}",
                dst_path.display()
            ))
        })?;

        let mut next_out_slot: u64 = 0;
        let mut maps: Vec<Vec<(u32, u64)>> = Vec::with_capacity(stores.len());
        const BATCH_PAGES: usize = 64; // 64 * 40 KiB = 2.5 MiB staging buffer
        let mut stage = vec![0_u8; BATCH_PAGES * page_bytes];

        for (s, entries) in stores.iter().zip(live_per_layer.iter()) {
            let mut layer_map = Vec::with_capacity(entries.len());
            for chunk in entries.chunks(BATCH_PAGES) {
                let n = chunk.len();
                let active_stage = stage
                    .get_mut(..n * page_bytes)
                    .ok_or_else(|| EngineError::InvalidInput("stage slice overflow".to_owned()))?;
                {
                    let mut jobs: Vec<(u32, &mut [u8])> = Vec::with_capacity(n);
                    for (&(lp, _), dst_slice) in
                        chunk.iter().zip(active_stage.chunks_exact_mut(page_bytes))
                    {
                        jobs.push((lp, dst_slice));
                    }
                    s.read_pages_batch(&mut jobs)?;
                }
                std::io::Write::write_all(&mut out_file, active_stage).map_err(|e| {
                    EngineError::InvalidInput(format!(
                        "failed to write compacted snapshot spill file {}: {e}",
                        dst_path.display()
                    ))
                })?;
                for &(lp, _) in chunk {
                    layer_map.push((lp, next_out_slot));
                    next_out_slot = next_out_slot.saturating_add(1);
                }
            }
            maps.push(layer_map);
        }
        out_file.sync_all().map_err(|e| {
            EngineError::InvalidInput(format!(
                "failed to fsync snapshot spill file {}: {e}",
                dst_path.display()
            ))
        })?;
        Ok((next_out_slot, maps))
    }

    /// Persists `data` (exact length `page_bytes`) for `logical_page`, lazily creating the spill
    /// file on first write and honoring Copy-on-Write semantics if the existing slot is shared or
    /// lives in an immutable read-only snapshot base.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on size mismatch, capacity exhaustion, or IO error.
    pub fn write_page(&mut self, logical_page: u32, data: &[u8]) -> Result<()> {
        let lp = logical_page as usize;
        let file_slot = {
            let mut guard = self.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            if lp >= guard.len() {
                guard.resize(lp + 1, None);
            }
            match guard[lp] {
                Some(existing) if existing.origin == SlotOrigin::Overlay && !existing.shared => {
                    existing.file_slot
                }
                _ => {
                    let fresh = self.backing.alloc_slot()?;
                    guard[lp] = Some(ColdSlot {
                        origin: SlotOrigin::Overlay,
                        file_slot: fresh,
                        shared: false,
                    });
                    fresh
                }
            }
        };
        self.backing.write_slot(file_slot, data)
    }

    /// Loads `logical_page` into `dst` (exact length `page_bytes`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if the page was never written, size mismatches, or
    /// IO fails.
    pub fn read_page(&self, logical_page: u32, dst: &mut [u8]) -> Result<()> {
        let slot = {
            let guard = self.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            let Some(Some(slot)) = guard.get(logical_page as usize) else {
                return Err(EngineError::InvalidInput(format!(
                    "NVMe cold store page fault for unwritten logical page {logical_page}"
                )));
            };
            *slot
        };
        match slot.origin {
            SlotOrigin::ReadonlyBase => {
                let base = self.base.as_ref().ok_or_else(|| {
                    EngineError::InvalidInput(
                        "NVMe cold store missing read-only base backing".to_owned(),
                    )
                })?;
                base.read_slot(slot.file_slot, dst)
            }
            SlotOrigin::Overlay => self.backing.read_slot(slot.file_slot, dst),
        }
    }

    /// Persists a batch of `(logical_page, data)` pages, using scoped multi-threaded positional
    /// `pwrite` on Unix when `pages.len() >= 8` to saturate NVMe queue depth.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on size mismatch, capacity exhaustion, or IO error.
    pub fn write_pages_batch(&mut self, pages: &[(u32, &[u8])]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        if pages.len() < 8 {
            for &(lp, data) in pages {
                self.write_page(lp, data)?;
            }
            return Ok(());
        }
        let mut resolved: Vec<(u64, &[u8])> = Vec::with_capacity(pages.len());
        {
            let mut guard = self.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            for &(logical_page, data) in pages {
                let lp = logical_page as usize;
                if lp >= guard.len() {
                    guard.resize(lp + 1, None);
                }
                let file_slot = match guard[lp] {
                    Some(existing)
                        if existing.origin == SlotOrigin::Overlay && !existing.shared =>
                    {
                        existing.file_slot
                    }
                    _ => {
                        let fresh = self.backing.alloc_slot()?;
                        guard[lp] = Some(ColdSlot {
                            origin: SlotOrigin::Overlay,
                            file_slot: fresh,
                            shared: false,
                        });
                        fresh
                    }
                };
                resolved.push((file_slot, data));
            }
        }
        // Lazily create/open the backing file once before spawning parallel writers.
        let _ = self.backing.ensure_file()?;
        let n_threads = pages.len().div_ceil(4).clamp(2, 8);
        let chunk_len = resolved.len().div_ceil(n_threads);
        let backing = &self.backing;
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(n_threads);
            for chunk in resolved.chunks(chunk_len) {
                handles.push(scope.spawn(move || -> Result<()> {
                    for &(slot, data) in chunk {
                        backing.write_slot(slot, data)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| {
                    EngineError::InvalidInput("NVMe parallel write worker panicked".to_owned())
                })??;
            }
            Ok(())
        })
    }

    /// Loads a batch of `(logical_page, dst)` pages, using scoped multi-threaded positional
    /// `pread` on Unix when `pages.len() >= 8` to saturate NVMe queue depth.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if any page was never written, size mismatches, or
    /// IO fails.
    pub fn read_pages_batch(&self, pages: &mut [(u32, &mut [u8])]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        if pages.len() < 8 {
            for (lp, dst) in pages.iter_mut() {
                self.read_page(*lp, dst)?;
            }
            return Ok(());
        }
        let mut resolved: Vec<(ColdSlot, &mut [u8])> = Vec::with_capacity(pages.len());
        {
            let guard = self.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            for (logical_page, dst) in pages.iter_mut() {
                let Some(Some(slot)) = guard.get(*logical_page as usize) else {
                    return Err(EngineError::InvalidInput(format!(
                        "NVMe cold store page fault for unwritten logical page {logical_page}"
                    )));
                };
                resolved.push((*slot, dst));
            }
        }
        let n_threads = resolved.len().div_ceil(4).clamp(2, 8);
        let chunk_len = resolved.len().div_ceil(n_threads);
        let base = self.base.as_deref();
        let backing = &self.backing;
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(n_threads);
            for chunk in resolved.chunks_mut(chunk_len) {
                handles.push(scope.spawn(move || -> Result<()> {
                    for (slot, dst) in chunk.iter_mut() {
                        match slot.origin {
                            SlotOrigin::ReadonlyBase => {
                                let b = base.ok_or_else(|| {
                                    EngineError::InvalidInput(
                                        "NVMe cold store missing read-only base backing".to_owned(),
                                    )
                                })?;
                                b.read_slot(slot.file_slot, dst)?;
                            }
                            SlotOrigin::Overlay => {
                                backing.read_slot(slot.file_slot, dst)?;
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| {
                    EngineError::InvalidInput("NVMe parallel read worker panicked".to_owned())
                })??;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, default_spill_dir};

    #[test]
    fn test_should_lazily_create_roundtrip_isolate_cow_forks_and_cleanup_on_drop() {
        let dir = default_spill_dir();
        let page_bytes = 40_960;
        let mut parent =
            NvmeColdStore::create_single(&dir, page_bytes, 16, DEFAULT_MAX_SPILL_BYTES)
                .expect("create cold store");
        // Lazy guarantee: zero spill files created before the first cold page is evicted!
        assert!(parent.spill_path().is_none());

        let page0: Vec<u8> = (0..page_bytes)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        let page3: Vec<u8> = (0..page_bytes)
            .map(|i| (i.wrapping_mul(17) & 0xFF) as u8)
            .collect();
        parent.write_page(0, &page0).expect("write page 0");
        let spill_path = parent
            .spill_path()
            .expect("spill file created on first write");
        assert!(spill_path.exists());
        parent.write_page(3, &page3).expect("write page 3");

        let mut buf = vec![0_u8; page_bytes];
        parent.read_page(0, &mut buf).expect("read page 0");
        assert_eq!(buf, page0);
        parent.read_page(3, &mut buf).expect("read page 3");
        assert_eq!(buf, page3);

        // CoW fork: zero disk copies, both see identical pages.
        let mut child = parent.fork_cow().expect("cow fork");
        assert_eq!(child.spill_path(), Some(spill_path.clone()));
        child.read_page(0, &mut buf).expect("child read page 0");
        assert_eq!(buf, page0);

        // Mutating page 0 in child allocates a fresh CoW slot without touching parent's page 0!
        let child_page0 = vec![0xA5_u8; page_bytes];
        child.write_page(0, &child_page0).expect("child cow write");
        assert_eq!(child.allocated_slots(), 3);

        parent.read_page(0, &mut buf).expect("parent still intact");
        assert_eq!(buf, page0);
        child.read_page(0, &mut buf).expect("child sees updated");
        assert_eq!(buf, child_page0);

        // Dropping parent keeps file alive while child lives.
        drop(parent);
        assert!(spill_path.exists());
        child
            .read_page(3, &mut buf)
            .expect("child reads page 3 after parent drop");
        assert_eq!(buf, page3);

        // Dropping final handle deletes temp spill file cleanly!
        drop(child);
        assert!(!spill_path.exists());
    }

    #[test]
    fn test_should_enforce_max_file_bytes_and_reject_traversal() {
        let bad = std::path::Path::new("/tmp/../etc");
        assert!(NvmeColdStore::create_single(bad, 40_960, 4, DEFAULT_MAX_SPILL_BYTES).is_err());

        let dir = default_spill_dir();
        let mut store =
            NvmeColdStore::create_single(&dir, 40_960, 4, 40_960 * 2).expect("2-page cap store");
        let page = vec![1_u8; 40_960];
        store.write_page(0, &page).expect("slot 0");
        store.write_page(1, &page).expect("slot 1");
        assert!(store.write_page(2, &page).is_err());
    }

    #[test]
    fn test_should_mount_readonly_base_isolate_cow_overlay_and_export_merged_snapshot() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "tensa-nvme-ro-test-{}-{nanos:x}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create test root");
        let spill_dir = root.join("spill");
        let snap1_file = root.join("snap1.spill");
        let snap2_file = root.join("snap2.spill");
        let page_bytes = 40_960;

        // 1. Write 2 layers into a live session and export via zero-copy fast path.
        let mut stores = NvmeColdStore::create_session_stores(
            &spill_dir,
            page_bytes,
            8,
            2,
            DEFAULT_MAX_SPILL_BYTES,
        )
        .expect("create stores");
        let p_l0_0 = vec![0x11_u8; page_bytes];
        let p_l0_2 = vec![0x22_u8; page_bytes];
        let p_l1_1 = vec![0x33_u8; page_bytes];
        stores[0].write_page(0, &p_l0_0).expect("l0 p0");
        stores[0].write_page(2, &p_l0_2).expect("l0 p2");
        stores[1].write_page(1, &p_l1_1).expect("l1 p1");

        let refs: Vec<&NvmeColdStore> = stores.iter().collect();
        let (total_slots, maps) =
            NvmeColdStore::export_session_spill_file(&refs, &snap1_file).expect("export snap1");
        assert_eq!(total_slots, 3);
        assert!(snap1_file.exists());
        drop(stores); // Original temp spill file deleted; snap1_file must remain!
        assert!(snap1_file.exists());

        // 2. Mount snap1_file read-only with a lazy overlay: zero overlay file created on open!
        let map_slices: Vec<&[(u32, u64)]> = maps.iter().map(Vec::as_slice).collect();
        let mut mounted = NvmeColdStore::open_readonly_session(
            Some(&snap1_file),
            &spill_dir,
            page_bytes,
            8,
            &map_slices,
            DEFAULT_MAX_SPILL_BYTES,
        )
        .expect("open readonly");
        assert!(mounted[0].spill_path().is_none());

        let mut buf = vec![0_u8; page_bytes];
        mounted[0].read_page(0, &mut buf).expect("read base l0 p0");
        assert_eq!(buf, p_l0_0);
        mounted[1].read_page(1, &mut buf).expect("read base l1 p1");
        assert_eq!(buf, p_l1_1);

        // 3. Mutate page 0 & append page 4 -> goes to overlay without touching snap1_file!
        let p_l0_0_new = vec![0xAA_u8; page_bytes];
        let p_l0_4_new = vec![0xBB_u8; page_bytes];
        mounted[0].write_page(0, &p_l0_0_new).expect("cow write p0");
        mounted[0].write_page(4, &p_l0_4_new).expect("append p4");
        let overlay_path = mounted[0].spill_path().expect("overlay lazily created");
        assert!(overlay_path.exists());

        // Fork from mounted (base + overlay) works seamlessly.
        let forked0 = mounted[0].fork_cow().expect("fork mounted");
        forked0.read_page(0, &mut buf).expect("fork reads overlay");
        assert_eq!(buf, p_l0_0_new);
        forked0.read_page(2, &mut buf).expect("fork reads base");
        assert_eq!(buf, p_l0_2);

        // 4. Export merged (base + overlay) -> snap2_file (compacted 4 live slots)!
        let mrefs: Vec<&NvmeColdStore> = mounted.iter().collect();
        let (total2, maps2) =
            NvmeColdStore::export_session_spill_file(&mrefs, &snap2_file).expect("export snap2");
        assert_eq!(total2, 4);
        drop(forked0);
        drop(mounted);
        // Overlay deleted, BOTH snap1_file and snap2_file untouched!
        assert!(!overlay_path.exists());
        assert!(snap1_file.exists());
        assert!(snap2_file.exists());

        // Re-open snap1_file and prove page 0 is STILL the original 0x11!
        let reopened1 = NvmeColdStore::open_readonly_session(
            Some(&snap1_file),
            &spill_dir,
            page_bytes,
            8,
            &map_slices,
            DEFAULT_MAX_SPILL_BYTES,
        )
        .expect("reopen snap1");
        reopened1[0]
            .read_page(0, &mut buf)
            .expect("snap1 p0 intact");
        assert_eq!(buf, p_l0_0);

        // Re-open snap2_file and prove merged state has 0xAA on p0, 0x22 on p2, 0xBB on p4!
        let map2_slices: Vec<&[(u32, u64)]> = maps2.iter().map(Vec::as_slice).collect();
        let reopened2 = NvmeColdStore::open_readonly_session(
            Some(&snap2_file),
            &spill_dir,
            page_bytes,
            8,
            &map2_slices,
            DEFAULT_MAX_SPILL_BYTES,
        )
        .expect("reopen snap2");
        reopened2[0].read_page(0, &mut buf).expect("snap2 p0");
        assert_eq!(buf, p_l0_0_new);
        reopened2[0].read_page(2, &mut buf).expect("snap2 p2");
        assert_eq!(buf, p_l0_2);
        reopened2[0].read_page(4, &mut buf).expect("snap2 p4");
        assert_eq!(buf, p_l0_4_new);
        reopened2[1].read_page(1, &mut buf).expect("snap2 l1 p1");
        assert_eq!(buf, p_l1_1);

        drop(reopened1);
        drop(reopened2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_should_serve_inflight_async_dirty_pages_without_read_after_write_race() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "tensa-nvme-async-test-{}-{nanos:x}",
            std::process::id()
        ));
        let spill_dir = root.join("spill");
        let export_file = root.join("exported.spill");
        let page_bytes = 40_960;

        let mut store =
            NvmeColdStore::create_single(&spill_dir, page_bytes, 32, DEFAULT_MAX_SPILL_BYTES)
                .expect("create async cold store");
        let mut buf = vec![0_u8; page_bytes];

        // Burst-write 24 pages and immediately read-after-write + overwrite page 0 while the
        // background worker is actively flushing dirty pages to disk.
        for lp in 0_u32..24 {
            let pattern = vec![(lp as u8).wrapping_mul(11).wrapping_add(3); page_bytes];
            store.write_page(lp, &pattern).expect("async write");
            store
                .read_page(lp, &mut buf)
                .expect("immediate read-after-write");
            assert_eq!(buf, pattern);
        }
        let updated_p0 = vec![0xEE_u8; page_bytes];
        store
            .write_page(0, &updated_p0)
            .expect("overwrite page 0 in flight");
        store.read_page(0, &mut buf).expect("read overwritten p0");
        assert_eq!(buf, updated_p0);

        // Export must flush all pending dirty writes and match every page byte-for-byte.
        let (total_slots, maps) = NvmeColdStore::export_session_spill_file(&[&store], &export_file)
            .expect("export flushed spill");
        assert_eq!(total_slots, 24);
        let map_slices: Vec<&[(u32, u64)]> = maps.iter().map(Vec::as_slice).collect();
        let reopened = NvmeColdStore::open_readonly_session(
            Some(&export_file),
            &spill_dir,
            page_bytes,
            32,
            &map_slices,
            DEFAULT_MAX_SPILL_BYTES,
        )
        .expect("reopen exported");
        reopened[0]
            .read_page(0, &mut buf)
            .expect("read exported p0");
        assert_eq!(buf, updated_p0);
        for lp in 1_u32..24 {
            let expected = vec![(lp as u8).wrapping_mul(11).wrapping_add(3); page_bytes];
            reopened[0].read_page(lp, &mut buf).expect("read exported");
            assert_eq!(buf, expected);
        }

        drop(reopened);
        drop(store);
        let _ = std::fs::remove_dir_all(&root);
    }
}
