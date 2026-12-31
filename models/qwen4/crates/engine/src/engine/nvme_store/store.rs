#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    fs::{self, OpenOptions},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use super::{
    AsyncFlusher, ColdSlot, ColdStoreBacking, LayerSlotMap, ReadonlyBacking, SlotOrigin,
    async_flush_enabled,
};
use crate::engine::error::{EngineError, Result};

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
