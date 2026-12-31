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
    path::{Path, PathBuf},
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
pub(super) const MAX_ASYNC_DIRTY_PAGES: usize = 64;

pub(super) static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static NVME_ASYNC_INFLIGHT_HITS: AtomicU64 = AtomicU64::new(0);

/// Returns the cumulative count of NVMe cold-KV page reads served directly from the
/// in-flight RAM write-back cache (zero NVMe round-trip).
#[must_use]
pub fn nvme_async_inflight_hits() -> u64 {
    NVME_ASYNC_INFLIGHT_HITS.load(Ordering::Relaxed)
}

pub(super) fn async_flush_enabled() -> bool {
    std::env::var("TENSA_NVME_ASYNC_FLUSH")
        .ok()
        .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off" | "no"))
}

pub(super) fn apply_nocache_hint(file: &File) {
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
pub(super) struct OpenedSpillFile {
    pub(super) path: PathBuf,
    #[cfg(unix)]
    pub(super) file: File,
    #[cfg(not(unix))]
    pub(super) file: Mutex<File>,
}

impl OpenedSpillFile {
    pub(super) fn write_raw(&self, off: u64, data: &[u8]) -> Result<()> {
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
pub(super) struct AsyncFlushState {
    pub(super) queue: VecDeque<(u64, Arc<[u8]>)>,
    pub(super) inflight: HashMap<u64, Arc<[u8]>>,
    pub(super) active_workers: usize,
    pub(super) shutdown: bool,
    pub(super) sticky_error: Option<String>,
}

#[derive(Debug)]
pub(super) struct AsyncFlusher {
    pub(super) state: Arc<(Mutex<AsyncFlushState>, Condvar)>,
    pub(super) worker: Mutex<Option<JoinHandle<()>>>,
}

impl AsyncFlusher {
    pub(super) fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(AsyncFlushState::default()), Condvar::new())),
            worker: Mutex::new(None),
        }
    }

    pub(super) fn ensure_worker(
        &self,
        opened: &Arc<OpenedSpillFile>,
        page_bytes: usize,
    ) -> Result<()> {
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

    pub(super) fn enqueue(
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

    pub(super) fn read_inflight(&self, slot: u64, dst: &mut [u8]) -> Result<bool> {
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

    pub(super) fn flush_all(&self) -> Result<()> {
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

    pub(super) fn shutdown(&self) {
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
pub(super) struct ColdStoreBacking {
    pub(super) spill_dir: PathBuf,
    pub(super) opened: Mutex<Option<Arc<OpenedSpillFile>>>,
    pub(super) page_bytes: usize,
    pub(super) max_slots: u64,
    pub(super) next_slot: AtomicU64,
    pub(super) async_flush: bool,
    pub(super) flusher: AsyncFlusher,
}

impl ColdStoreBacking {
    pub(super) fn ensure_file(&self) -> Result<Arc<OpenedSpillFile>> {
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

    pub(super) fn current_file(&self) -> Result<Option<Arc<OpenedSpillFile>>> {
        let guard = self.opened.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe cold store file mutex poisoned".to_owned())
        })?;
        Ok(guard.as_ref().map(Arc::clone))
    }

    pub(super) fn alloc_slot(&self) -> Result<u64> {
        let slot = self.next_slot.fetch_add(1, Ordering::Relaxed);
        if slot >= self.max_slots {
            return Err(EngineError::InvalidInput(format!(
                "NVMe cold KV store reached max capacity ({} slots × {} B)",
                self.max_slots, self.page_bytes
            )));
        }
        Ok(slot)
    }

    pub(super) fn slot_offset(&self, slot: u64) -> Result<u64> {
        slot.checked_mul(self.page_bytes as u64).ok_or_else(|| {
            EngineError::InvalidInput("NVMe cold KV store file offset overflow".to_owned())
        })
    }

    pub(super) fn write_slot(&self, slot: u64, data: &[u8]) -> Result<()> {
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

    pub(super) fn flush_all(&self) -> Result<()> {
        if self.async_flush {
            self.flusher.flush_all()?;
        }
        Ok(())
    }

    pub(super) fn read_slot(&self, slot: u64, dst: &mut [u8]) -> Result<()> {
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
pub(super) struct ReadonlyBacking {
    pub(super) path: PathBuf,
    #[cfg(unix)]
    pub(super) file: File,
    #[cfg(not(unix))]
    pub(super) file: Mutex<File>,
    pub(super) page_bytes: usize,
    pub(super) total_slots: u64,
}

impl ReadonlyBacking {
    pub(super) fn open(path: &Path, page_bytes: usize) -> Result<Self> {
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

    pub(super) fn read_slot(&self, slot: u64, dst: &mut [u8]) -> Result<()> {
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
pub(super) enum SlotOrigin {
    /// Immutable page stored in a persisted snapshot's `kv_pages.spill` file.
    ReadonlyBase,
    /// Writable page stored in the session's private temp overlay `ColdStoreBacking`.
    Overlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ColdSlot {
    pub(super) origin: SlotOrigin,
    pub(super) file_slot: u64,
    /// When `true`, this slot is shared (either with a CoW fork or an immutable snapshot base)
    /// and must be copied to a fresh slot in the overlay on write.
    pub(super) shared: bool,
}

/// Sparse per-layer `(logical_page, file_slot)` cold-storage mapping persisted in snapshots.
pub type LayerSlotMap = Vec<(u32, u64)>;

mod store;
#[cfg(test)]
mod tests;

pub use store::{NvmeColdStore, default_spill_dir};
