//! Paged QSA KV cache page table, LRU hot-slot allocator, and virtual->physical token remapper
//! (`clade:DES-458`, Phase 1).
//!
//! Each logical KV page holds [`PAGE_TOKENS`] = 64 consecutive tokens (an exact multiple of the
//! QSA sparse indexer block ratio `r = 4`, i.e., 16 indexer blocks per page). A [`PageTable`]
//! maps logical pages (`0..num_logical_pages`) into a bounded GPU hot pool (`0..hot_pages`) using
//! clock-LRU eviction while keeping active step pages pinned.
#![forbid(unsafe_code)]

use std::path::PathBuf;

use crate::engine::error::{EngineError, Result};

/// Number of consecutive tokens stored per logical QSA KV page (`64` = `16 * r` for `r = 4`).
pub const PAGE_TOKENS: u32 = 64;
/// Bit shift corresponding to [`PAGE_TOKENS`] (`1 << 6 == 64`).
pub const PAGE_SHIFT: u32 = 6;
/// Bit mask for the intra-page token offset (`t & PAGE_MASK`).
pub const PAGE_MASK: u32 = PAGE_TOKENS - 1;

/// Minimum physical hot pages required so one QSA sparse top-k step (`2048` selected tokens +
/// active write tail) can always fit simultaneously when every token lies in a distinct page.
pub const MIN_HOT_PAGES: u32 = 36;

/// Quantization group size along `head_dim` for Group-32 affine Q4 KV pages (`D = 256 -> 8
/// groups`).
pub const Q4_GROUP_SIZE: u32 = 32;

/// Returns the exact byte size of one physical [`PAGE_TOKENS`]-token Group-32 Q4 KV page
/// (`[K_data, K_meta, V_data, V_meta]`), or `None` if `head_dim` is not a multiple of
/// [`Q4_GROUP_SIZE`] or arithmetic overflows.
///
/// For Qwen4 (`hk = 2, head_dim = 256`): `2 * 2 * 64 * (128 + 32) = 40,960` bytes (`40 KiB`,
/// exact 10 × 4 KiB NVMe sector alignment).
#[must_use]
pub const fn q4_page_bytes(hk: u32, head_dim: u32) -> Option<usize> {
    if head_dim == 0 || !head_dim.is_multiple_of(Q4_GROUP_SIZE) {
        return None;
    }
    let data_per_tok = (head_dim / 2) as usize;
    let groups = (head_dim / Q4_GROUP_SIZE) as usize;
    let Some(meta_per_tok) = groups.checked_mul(4) else {
        return None;
    };
    let Some(bytes_per_tok) = data_per_tok.checked_add(meta_per_tok) else {
        return None;
    };
    let Some(kv_heads) = (hk as usize).checked_mul(2) else {
        return None;
    };
    let Some(per_tok_all) = kv_heads.checked_mul(bytes_per_tok) else {
        return None;
    };
    per_tok_all.checked_mul(PAGE_TOKENS as usize)
}

/// Storage mode for QSA KV layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QsaKvMode {
    /// Existing contiguous BF16 `[HK, max_ctx, D]` GPU cache (default fast path for short/medium
    /// contexts, zero overhead).
    #[default]
    ContiguousBf16,
    /// Paged BF16 GPU hot pool with page-table virtual->physical slot remapping (Phase 1).
    PagedBf16,
    /// Paged Group-32 Q4 GPU hot pool (`40 KiB/page`) + INT8 split `block_keys` (Phase 2).
    PagedQ4,
    /// Paged Group-32 Q4 GPU hot pool + INT8 split `block_keys` + on-demand NVMe cold page store
    /// (`< 1 GiB` RAM/VRAM at 1M tokens, Phase 3).
    PagedQ4Nvme,
}

/// Configuration for a paged QSA KV cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvConfig {
    /// Maximum logical context length in tokens (up to `1_048_576`).
    pub max_ctx: u32,
    /// Number of physical [`PAGE_TOKENS`]-token pages resident in the GPU hot pool.
    pub hot_pages: u32,
    /// Storage mode (`PagedBf16`, `PagedQ4`, `PagedQ4Nvme`).
    pub mode: QsaKvMode,
    /// Optional spill directory for [`QsaKvMode::PagedQ4Nvme`] (defaults to
    /// [`crate::engine::nvme_store::default_spill_dir`] when `None`).
    pub spill_dir: Option<PathBuf>,
    /// Maximum cold spill file size in bytes (defaults to
    /// [`crate::engine::nvme_store::DEFAULT_MAX_SPILL_BYTES`]).
    pub max_spill_bytes: u64,
}

impl PagedKvConfig {
    /// Creates and validates a paged KV configuration.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if `max_ctx == 0` or `hot_pages == 0`.
    pub fn new(max_ctx: u32, hot_pages: u32, mode: QsaKvMode) -> Result<Self> {
        if max_ctx == 0 {
            return Err(EngineError::InvalidConfig(
                "paged KV max_ctx must be non-zero".to_owned(),
            ));
        }
        if hot_pages == 0 {
            return Err(EngineError::InvalidConfig(
                "paged KV hot_pages must be non-zero".to_owned(),
            ));
        }
        Ok(Self {
            max_ctx,
            hot_pages,
            mode,
            spill_dir: None,
            max_spill_bytes: crate::engine::nvme_store::DEFAULT_MAX_SPILL_BYTES,
        })
    }

    /// Sets an explicit NVMe spill directory for [`QsaKvMode::PagedQ4Nvme`].
    #[must_use]
    pub fn with_spill_dir(mut self, dir: PathBuf) -> Self {
        self.spill_dir = Some(dir);
        self
    }

    /// Sets the maximum NVMe spill file capacity in bytes.
    #[must_use]
    pub const fn with_max_spill_bytes(mut self, max_bytes: u64) -> Self {
        self.max_spill_bytes = max_bytes;
        self
    }

    /// Number of logical pages required to cover `max_ctx`.
    #[must_use]
    pub const fn num_logical_pages(&self) -> u32 {
        self.max_ctx.div_ceil(PAGE_TOKENS)
    }

    /// Physical token capacity of the GPU hot pool (`hot_pages * PAGE_TOKENS`).
    #[must_use]
    pub const fn hot_tokens(&self) -> u32 {
        self.hot_pages.saturating_mul(PAGE_TOKENS)
    }
}

/// Describes a hot-pool physical page evicted to make room for another logical page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvictedPage {
    /// Logical page index that was evicted.
    pub logical_page: u32,
    /// Physical hot-pool page index now reassigned.
    pub phys_page: u32,
    /// Whether the evicted page had unflushed writes (`true` -> must flush to cold store before
    /// overwriting in Phase 3 NVMe mode).
    pub dirty: bool,
}

/// Describes a cold logical page faulted into a physical hot-pool slot during remapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageFault {
    /// Logical page index to fetch from the cold store.
    pub logical_page: u32,
    /// Destination physical hot-pool page index.
    pub phys_page: u32,
}

/// Output of [`PageTable::remap_token_indices`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemapOutcome {
    /// Newly faulted `(logical_page -> phys_page)` loads required from the cold store.
    pub faulted: Vec<PageFault>,
    /// Existing hot pages evicted to make room for `faulted`.
    pub evicted: Vec<EvictedPage>,
}

/// Result of ensuring a logical page is resident in the GPU hot pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageAllocOutcome {
    /// Logical page was already resident at `phys_page` (LRU refreshed and pinned).
    Hit {
        /// Physical hot-pool page index.
        phys_page: u32,
    },
    /// Logical page was newly mapped to `phys_page` (and pinned), optionally evicting an LRU page.
    Allocated {
        /// Newly assigned physical hot-pool page index.
        phys_page: u32,
        /// Previous occupant if an existing hot page had to be evicted.
        evicted: Option<EvictedPage>,
    },
}

/// Host-side logical->physical page table with clock-LRU eviction, dirty tracking, and per-step
/// pinning for one paged QSA layer.
#[derive(Debug, Clone)]
pub struct PageTable {
    max_ctx: u32,
    hot_pages: u32,
    logical_to_phys: Vec<i32>,
    phys_to_logical: Vec<i32>,
    last_used: Vec<u64>,
    dirty: Vec<bool>,
    pinned: Vec<bool>,
    clock: u64,
    has_spilled: bool,
}

impl PageTable {
    /// Creates an empty page table covering `max_ctx` logical tokens backed by `hot_pages`
    /// physical hot-pool pages.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] if `max_ctx == 0` or `hot_pages == 0`.
    pub fn new(max_ctx: u32, hot_pages: u32) -> Result<Self> {
        if max_ctx == 0 || hot_pages == 0 {
            return Err(EngineError::InvalidConfig(format!(
                "invalid PageTable dims: max_ctx={max_ctx}, hot_pages={hot_pages}"
            )));
        }
        let num_logical = max_ctx.div_ceil(PAGE_TOKENS) as usize;
        let hp = hot_pages as usize;
        Ok(Self {
            max_ctx,
            hot_pages,
            logical_to_phys: vec![-1; num_logical],
            phys_to_logical: vec![-1; hp],
            last_used: vec![0; hp],
            dirty: vec![false; hp],
            pinned: vec![false; hp],
            clock: 0,
            has_spilled: false,
        })
    }

    /// Maximum logical token capacity.
    #[must_use]
    pub const fn max_ctx(&self) -> u32 {
        self.max_ctx
    }

    /// Number of physical pages in the GPU hot pool.
    #[must_use]
    pub const fn hot_pages(&self) -> u32 {
        self.hot_pages
    }

    /// Number of physical token slots in the GPU hot pool (`hot_pages * PAGE_TOKENS`).
    #[must_use]
    pub const fn hot_tokens(&self) -> u32 {
        self.hot_pages.saturating_mul(PAGE_TOKENS)
    }

    /// Number of logical pages tracked by this table.
    #[must_use]
    pub fn num_logical_pages(&self) -> u32 {
        self.logical_to_phys.len() as u32
    }

    /// Raw `logical_to_phys` slice (`-1` for non-resident pages), ready to upload to GPU for
    /// `qsa_remap_tok_indices_native`.
    #[must_use]
    pub fn logical_to_phys_slice(&self) -> &[i32] {
        &self.logical_to_phys
    }

    /// Returns the physical page index currently holding `logical_page`, if resident.
    #[must_use]
    pub fn phys_page_of(&self, logical_page: u32) -> Option<u32> {
        let p = *self.logical_to_phys.get(logical_page as usize)?;
        u32::try_from(p).ok()
    }

    /// Returns the physical hot-pool slot index for `logical_tok`, if its page is resident.
    #[must_use]
    pub fn phys_slot_of(&self, logical_tok: u32) -> Option<u32> {
        let lp = logical_tok >> PAGE_SHIFT;
        let pp = self.phys_page_of(lp)?;
        Some((pp << PAGE_SHIFT) | (logical_tok & PAGE_MASK))
    }

    /// Clears all per-step pins (called at the start/end of each attention step).
    pub fn unpin_all(&mut self) {
        self.pinned.fill(false);
    }

    /// Marks physical page `phys_page` as clean (after flushing to cold store).
    pub fn mark_clean(&mut self, phys_page: u32) {
        if let Some(d) = self.dirty.get_mut(phys_page as usize) {
            *d = false;
        }
    }

    /// Returns `true` if at least one logical page has been evicted to the cold store since the
    /// last [`Self::reset`]. While `false`, every written token is guaranteed resident in the GPU
    /// hot pool and QSA runs in a single zero-sync GPU command list.
    #[must_use]
    pub const fn has_spilled(&self) -> bool {
        self.has_spilled
    }

    /// Lists all currently resident dirty `(logical_page, phys_page)` pairs.
    #[must_use]
    pub fn dirty_resident_pages(&self) -> Vec<(u32, u32)> {
        self.phys_to_logical
            .iter()
            .enumerate()
            .filter_map(|(pp, &lp)| {
                if lp >= 0 && self.dirty[pp] {
                    Some((lp as u32, pp as u32))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Resets all page mappings, dirty bits, and pins without reallocating host vectors.
    pub fn reset(&mut self) {
        self.logical_to_phys.fill(-1);
        self.phys_to_logical.fill(-1);
        self.last_used.fill(0);
        self.dirty.fill(false);
        self.pinned.fill(false);
        self.clock = 0;
        self.has_spilled = false;
    }

    /// Grows `max_ctx` (and `logical_to_phys`) without disturbing existing physical hot-pool
    /// assignments.
    pub fn grow_max_ctx(&mut self, new_max_ctx: u32) {
        if new_max_ctx <= self.max_ctx {
            return;
        }
        let new_logical = new_max_ctx.div_ceil(PAGE_TOKENS) as usize;
        if new_logical > self.logical_to_phys.len() {
            self.logical_to_phys.resize(new_logical, -1);
        }
        self.max_ctx = new_max_ctx;
    }

    /// Returns all currently resident `(logical_page, phys_page, dirty)` entries in the hot pool.
    #[must_use]
    pub fn resident_pages(&self) -> Vec<(u32, u32, bool)> {
        self.phys_to_logical
            .iter()
            .enumerate()
            .filter_map(|(pp, &lp)| {
                if lp >= 0 {
                    Some((
                        lp as u32,
                        pp as u32,
                        self.dirty.get(pp).copied().unwrap_or(false),
                    ))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Marks this page table as having spilled cold pages in `NvmeColdStore` (required when
    /// mounting a persisted read-only snapshot so on-demand paging is active immediately).
    pub fn mark_spilled(&mut self) {
        self.has_spilled = true;
    }

    /// Assigns a free physical hot-pool slot to `logical_page` as clean and unpinned (used for
    /// warm-tail preloading when loading a persisted NVMe snapshot).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `logical_page` is out of range or no free hot
    /// slot remains.
    pub fn preload_clean_page(&mut self, logical_page: u32) -> Result<u32> {
        let lp_idx = logical_page as usize;
        let Some(&existing) = self.logical_to_phys.get(lp_idx) else {
            return Err(EngineError::InvalidInput(format!(
                "preload logical page {logical_page} out of range (num_logical_pages={})",
                self.logical_to_phys.len()
            )));
        };
        if existing >= 0 {
            return Ok(existing as u32);
        }
        let Some(free_pp) = self.phys_to_logical.iter().position(|&lp| lp < 0) else {
            return Err(EngineError::InvalidInput(
                "hot pool full during snapshot warm-tail preload".to_owned(),
            ));
        };
        self.clock = self.clock.wrapping_add(1);
        self.logical_to_phys[lp_idx] = free_pp as i32;
        self.phys_to_logical[free_pp] = logical_page as i32;
        self.last_used[free_pp] = self.clock;
        self.dirty[free_pp] = false;
        self.pinned[free_pp] = false;
        Ok(free_pp as u32)
    }

    /// Ensures `logical_page` is resident and pinned in the GPU hot pool, allocating a free slot
    /// or evicting the least-recently-used unpinned page if full.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if `logical_page` is out of range or every physical
    /// hot page is pinned.
    pub fn ensure_resident(&mut self, logical_page: u32) -> Result<PageAllocOutcome> {
        let lp_idx = logical_page as usize;
        let Some(&existing) = self.logical_to_phys.get(lp_idx) else {
            return Err(EngineError::InvalidInput(format!(
                "logical page {logical_page} out of range (num_logical_pages={})",
                self.logical_to_phys.len()
            )));
        };

        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;

        if existing >= 0 {
            let pp = existing as usize;
            self.last_used[pp] = tick;
            self.pinned[pp] = true;
            return Ok(PageAllocOutcome::Hit {
                phys_page: existing as u32,
            });
        }

        // 1. Prefer an unused physical slot first.
        if let Some(free_pp) = self.phys_to_logical.iter().position(|&lp| lp < 0) {
            self.logical_to_phys[lp_idx] = free_pp as i32;
            self.phys_to_logical[free_pp] = logical_page as i32;
            self.last_used[free_pp] = tick;
            self.dirty[free_pp] = false;
            self.pinned[free_pp] = true;
            return Ok(PageAllocOutcome::Allocated {
                phys_page: free_pp as u32,
                evicted: None,
            });
        }

        // 2. Otherwise evict the least-recently-used unpinned physical page.
        let Some(victim_pp) = self
            .last_used
            .iter()
            .enumerate()
            .filter(|&(pp, _)| !self.pinned[pp])
            .min_by_key(|&(_, &used)| used)
            .map(|(pp, _)| pp)
        else {
            return Err(EngineError::InvalidInput(format!(
                "all {} hot KV pages are pinned; cannot allocate logical page {logical_page}",
                self.hot_pages
            )));
        };

        let old_lp = self.phys_to_logical[victim_pp] as u32;
        let was_dirty = self.dirty[victim_pp];
        self.logical_to_phys[old_lp as usize] = -1;
        self.has_spilled = true;

        self.logical_to_phys[lp_idx] = victim_pp as i32;
        self.phys_to_logical[victim_pp] = logical_page as i32;
        self.last_used[victim_pp] = tick;
        self.dirty[victim_pp] = false;
        self.pinned[victim_pp] = true;

        Ok(PageAllocOutcome::Allocated {
            phys_page: victim_pp as u32,
            evicted: Some(EvictedPage {
                logical_page: old_lp,
                phys_page: victim_pp as u32,
                dirty: was_dirty,
            }),
        })
    }

    /// Ensures every logical page touched by appending `s` tokens at `offset` is resident, pinned,
    /// and marked dirty, returning physical `dst_slots[0..s]` plus any evicted pages.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on context overflow or hot-pool pin exhaustion.
    pub fn prepare_write_slots(
        &mut self,
        offset: u32,
        s: u32,
    ) -> Result<(Vec<u32>, Vec<EvictedPage>)> {
        let end = offset
            .checked_add(s)
            .ok_or_else(|| EngineError::InvalidInput("paged KV offset + s overflow".to_owned()))?;
        if end > self.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "paged QSA KV overflow: offset={offset} + s={s} > max_ctx={}",
                self.max_ctx
            )));
        }
        let mut dst_slots = Vec::with_capacity(s as usize);
        let mut evicted = Vec::new();
        for i in 0..s {
            let tok = offset + i;
            let lp = tok >> PAGE_SHIFT;
            let pp = match self.ensure_resident(lp)? {
                PageAllocOutcome::Hit { phys_page } => phys_page,
                PageAllocOutcome::Allocated {
                    phys_page,
                    evicted: ev,
                } => {
                    if let Some(e) = ev {
                        evicted.push(e);
                    }
                    phys_page
                }
            };
            self.dirty[pp as usize] = true;
            dst_slots.push((pp << PAGE_SHIFT) | (tok & PAGE_MASK));
        }
        Ok((dst_slots, evicted))
    }

    /// Remaps `logical_indices` in-place from logical token IDs to physical hot-pool slot indices
    /// (preserving `-1` masks). Returns a [`RemapOutcome`] listing newly faulted pages to load
    /// from the cold store and any evicted victims.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if an index exceeds `max_ctx` or all hot pages are
    /// pinned.
    pub fn remap_token_indices(&mut self, logical_indices: &mut [i32]) -> Result<RemapOutcome> {
        let mut faulted = Vec::new();
        let mut evicted = Vec::new();
        for slot in logical_indices.iter_mut() {
            let t = *slot;
            if t < 0 {
                continue;
            }
            let tok = t as u32;
            if tok >= self.max_ctx {
                return Err(EngineError::InvalidInput(format!(
                    "logical token index {tok} >= max_ctx {}",
                    self.max_ctx
                )));
            }
            let lp = tok >> PAGE_SHIFT;
            let pp = match self.ensure_resident(lp)? {
                PageAllocOutcome::Hit { phys_page } => phys_page,
                PageAllocOutcome::Allocated {
                    phys_page,
                    evicted: ev,
                } => {
                    if let Some(e) = ev {
                        evicted.push(e);
                    }
                    faulted.push(PageFault {
                        logical_page: lp,
                        phys_page,
                    });
                    phys_page
                }
            };
            *slot = ((pp << PAGE_SHIFT) | (tok & PAGE_MASK)) as i32;
        }
        Ok(RemapOutcome { faulted, evicted })
    }
    /// Ensures every logical page in `logical_pages` is resident and pinned in the hot pool.
    ///
    /// Much faster than calling [`Self::remap_token_indices`] on multi-pass prefill buffers
    /// because it touches each distinct logical page once (`<= hot_pages` iterations instead of
    /// `S * sel_k`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if a logical page exceeds `num_logical_pages` or all
    /// hot pages are pinned.
    pub fn ensure_pages_resident(&mut self, logical_pages: &[u32]) -> Result<RemapOutcome> {
        let mut faulted = Vec::new();
        let mut evicted = Vec::new();
        for &lp in logical_pages {
            match self.ensure_resident(lp)? {
                PageAllocOutcome::Hit { .. } => {}
                PageAllocOutcome::Allocated {
                    phys_page,
                    evicted: ev,
                } => {
                    if let Some(e) = ev {
                        evicted.push(e);
                    }
                    faulted.push(PageFault {
                        logical_page: lp,
                        phys_page,
                    });
                }
            }
        }
        Ok(RemapOutcome { faulted, evicted })
    }
}

/// Zero-HashSet, L1-cache-resident multi-pass page partitioning plan for NVMe QSA paging.
///
/// Groups distinct logical pages referenced by a `[S, sel_k]` token index matrix into the minimum
/// number of passes (`<= hot_pages` distinct pages per pass), placing already-resident hot pages
/// into Pass 0 first so they are consumed before any cold eviction occurs.
#[derive(Debug)]
pub struct PagePartitionPlan {
    page_to_pass: Vec<u16>,
    pass_pages: Vec<Vec<u32>>,
}

impl PagePartitionPlan {
    /// Builds a partition plan over `logical_indices` using a flat `O(num_logical_pages)` table.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if any non-negative token index exceeds
    /// `page_table.max_ctx()` or the number of passes overflows `u16::MAX`.
    pub fn build(logical_indices: &[i32], page_table: &PageTable) -> Result<Self> {
        let num_logical = page_table.num_logical_pages() as usize;
        let max_ctx = page_table.max_ctx();
        let cap = (page_table.hot_pages() as usize).max(1);
        let l2p = page_table.logical_to_phys_slice();

        let mut page_to_pass = vec![u16::MAX; num_logical];
        let mut resident = Vec::new();
        let mut cold = Vec::new();

        for &t in logical_indices {
            if t < 0 {
                continue;
            }
            let tok = t as u32;
            if tok >= max_ctx {
                return Err(EngineError::InvalidInput(format!(
                    "logical token index {tok} >= max_ctx {max_ctx}"
                )));
            }
            let lp = (tok >> PAGE_SHIFT) as usize;
            if let Some(entry) = page_to_pass.get_mut(lp)
                && *entry == u16::MAX
            {
                *entry = 0;
                if l2p.get(lp).copied().unwrap_or(-1) >= 0 {
                    resident.push(lp as u32);
                } else {
                    cold.push(lp as u32);
                }
            }
        }

        let total_unique = resident.len().saturating_add(cold.len());
        if total_unique <= cap {
            resident.extend_from_slice(&cold);
            return Ok(Self {
                page_to_pass,
                pass_pages: vec![resident],
            });
        }

        // Keep already-resident hot pages in Pass 0 so they are consumed before eviction, and
        // sort cold pages sequentially for better NVMe read locality.
        cold.sort_unstable();
        resident.extend_from_slice(&cold);

        let num_passes = resident.len().div_ceil(cap);
        if num_passes >= usize::from(u16::MAX) {
            return Err(EngineError::InvalidInput(format!(
                "page partition pass count {num_passes} exceeds u16::MAX"
            )));
        }
        let mut pass_pages = Vec::with_capacity(num_passes);
        for (p_idx, chunk) in resident.chunks(cap).enumerate() {
            let pid = p_idx as u16;
            for &lp in chunk {
                if let Some(entry) = page_to_pass.get_mut(lp as usize) {
                    *entry = pid;
                }
            }
            pass_pages.push(chunk.to_vec());
        }
        Ok(Self {
            page_to_pass,
            pass_pages,
        })
    }

    /// Number of SDPA passes required (`1` when all unique pages fit in `hot_pages`).
    #[must_use]
    pub fn num_passes(&self) -> usize {
        self.pass_pages.len()
    }

    /// Distinct logical pages needed by `pass_idx`.
    #[must_use]
    pub fn pass_pages(&self, pass_idx: usize) -> &[u32] {
        self.pass_pages.get(pass_idx).map_or(&[], Vec::as_slice)
    }

    /// Remaps `logical_indices` for `pass_idx` into `dst` (same length), masking pages belonging
    /// to other passes to `-1` and translating this pass's pages to physical hot-pool token slots.
    ///
    /// Caller must have called [`PageTable::ensure_pages_resident`] on `self.pass_pages(pass_idx)`
    /// beforehand so every page in this pass has a valid non-negative entry in `logical_to_phys`.
    pub fn fill_pass_remapped(
        &self,
        logical_indices: &[i32],
        pass_idx: u16,
        logical_to_phys: &[i32],
        dst: &mut [i32],
    ) {
        let p2p = self.page_to_pass.as_slice();
        for (&t, out) in logical_indices.iter().zip(dst.iter_mut()) {
            if t < 0 {
                *out = -1;
                continue;
            }
            let tok = t as u32;
            let lp = (tok >> PAGE_SHIFT) as usize;
            if p2p.get(lp).copied() == Some(pass_idx) {
                let pp = logical_to_phys.get(lp).copied().unwrap_or(-1);
                *out = if pp >= 0 {
                    (((pp as u32) << PAGE_SHIFT) | (tok & PAGE_MASK)) as i32
                } else {
                    -1
                };
            } else {
                *out = -1;
            }
        }
    }
}

/// Partitions `logical_indices` into the minimum number of sub-passes such that each pass touches
/// at most `max_pages_per_pass` distinct logical pages (masking out-of-partition entries to `-1`).
///
/// When all referenced pages already fit in `max_pages_per_pass` (the common case), returns a
/// single pass equal to `logical_indices`.
#[must_use]
pub fn partition_indices_by_hot_pages(
    logical_indices: &[i32],
    max_pages_per_pass: usize,
) -> Vec<Vec<i32>> {
    let cap = max_pages_per_pass.max(1);
    let mut max_lp = 0_usize;
    let mut any_valid = false;
    for &t in logical_indices {
        if t >= 0 {
            any_valid = true;
            let lp = ((t as u32) >> PAGE_SHIFT) as usize;
            if lp > max_lp {
                max_lp = lp;
            }
        }
    }
    if !any_valid {
        return vec![logical_indices.to_vec()];
    }
    let mut page_to_pass = vec![u16::MAX; max_lp.saturating_add(1)];
    let mut unique_pages = Vec::new();
    for &t in logical_indices {
        if t >= 0 {
            let lp = ((t as u32) >> PAGE_SHIFT) as usize;
            if let Some(slot) = page_to_pass.get_mut(lp)
                && *slot == u16::MAX
            {
                *slot = 0;
                unique_pages.push(lp as u32);
            }
        }
    }
    if unique_pages.len() <= cap {
        return vec![logical_indices.to_vec()];
    }
    unique_pages.sort_unstable();
    let num_passes = unique_pages.len().div_ceil(cap);
    for (p_idx, chunk) in unique_pages.chunks(cap).enumerate() {
        let pid = u16::try_from(p_idx).unwrap_or(u16::MAX - 1);
        for &lp in chunk {
            if let Some(slot) = page_to_pass.get_mut(lp as usize) {
                *slot = pid;
            }
        }
    }
    let mut passes = Vec::with_capacity(num_passes);
    for p_idx in 0..num_passes {
        let pid = u16::try_from(p_idx).unwrap_or(u16::MAX - 1);
        let masked: Vec<i32> = logical_indices
            .iter()
            .map(|&t| {
                if t >= 0
                    && page_to_pass
                        .get(((t as u32) >> PAGE_SHIFT) as usize)
                        .copied()
                        == Some(pid)
                {
                    t
                } else {
                    -1
                }
            })
            .collect();
        passes.push(masked);
    }
    passes
}

#[cfg(test)]
mod tests {
    use super::{
        EvictedPage, PAGE_TOKENS, PageAllocOutcome, PageFault, PageTable, PagedKvConfig, QsaKvMode,
    };

    #[test]
    fn test_should_map_logical_pages_and_slots_deterministically() {
        let cfg = PagedKvConfig::new(256, 4, QsaKvMode::PagedBf16).expect("valid config");
        assert_eq!(cfg.num_logical_pages(), 4);
        assert_eq!(cfg.hot_tokens(), 256);

        let mut pt = PageTable::new(256, 4).expect("page table");
        let (slots, evicted) = pt
            .prepare_write_slots(62, 4)
            .expect("write across page boundary");
        assert!(evicted.is_empty());
        // Tokens 62, 63 -> logical page 0 (phys page 0, slots 62, 63)
        // Tokens 64, 65 -> logical page 1 (phys page 1, slots 64, 65)
        assert_eq!(slots, vec![62, 63, 64, 65]);
        assert_eq!(pt.phys_slot_of(63), Some(63));
        assert_eq!(pt.phys_slot_of(64), Some(64));
        assert_eq!(pt.phys_slot_of(128), None);
    }

    #[test]
    fn test_should_evict_lru_unpinned_page_and_preserve_pinned_pages() {
        let mut pt = PageTable::new(512, 2).expect("2 hot pages");
        // Fill logical page 0 (phys 0) and page 1 (phys 1).
        let (s0, ev0) = pt.prepare_write_slots(0, 1).expect("page 0");
        assert_eq!(s0, vec![0]);
        assert!(ev0.is_empty());
        let (s1, ev1) = pt.prepare_write_slots(PAGE_TOKENS, 1).expect("page 1");
        assert_eq!(s1, vec![PAGE_TOKENS]);
        assert!(ev1.is_empty());

        // End step, then touch page 0 (making page 1 the LRU victim) and leave page 0 pinned.
        pt.unpin_all();
        assert_eq!(
            pt.ensure_resident(0).expect("hit page 0"),
            PageAllocOutcome::Hit { phys_page: 0 }
        );

        // Allocate logical page 2 -> must evict page 1 (phys 1, dirty=true), keeping page 0.
        let outcome = pt.ensure_resident(2).expect("evict page 1");
        assert_eq!(
            outcome,
            PageAllocOutcome::Allocated {
                phys_page: 1,
                evicted: Some(EvictedPage {
                    logical_page: 1,
                    phys_page: 1,
                    dirty: true,
                }),
            }
        );
        assert_eq!(pt.phys_page_of(0), Some(0));
        assert_eq!(pt.phys_page_of(1), None);
        assert_eq!(pt.phys_page_of(2), Some(1));
    }

    #[test]
    fn test_should_remap_sparse_token_indices_and_preserve_negative_masks() {
        let mut pt = PageTable::new(512, 4).expect("4 hot pages");
        // Deliberately assign logical page 3 -> phys 0, logical page 1 -> phys 1.
        assert_eq!(
            pt.ensure_resident(3).expect("alloc lp3"),
            PageAllocOutcome::Allocated {
                phys_page: 0,
                evicted: None,
            }
        );
        assert_eq!(
            pt.ensure_resident(1).expect("alloc lp1"),
            PageAllocOutcome::Allocated {
                phys_page: 1,
                evicted: None,
            }
        );
        pt.unpin_all();

        let mut indices = vec![
            (3 * PAGE_TOKENS + 5) as i32,
            -1,
            (PAGE_TOKENS + 17) as i32,
            (2 * PAGE_TOKENS + 3) as i32, // faults lp 2 -> phys 2
        ];
        let outcome = pt.remap_token_indices(&mut indices).expect("remap");
        assert_eq!(
            outcome.faulted,
            vec![PageFault {
                logical_page: 2,
                phys_page: 2,
            }]
        );
        assert!(outcome.evicted.is_empty());
        assert_eq!(
            indices,
            vec![
                5,                            // phys 0 * 64 + 5
                -1,                           // mask preserved
                (PAGE_TOKENS + 17) as i32,    // phys 1 * 64 + 17
                (2 * PAGE_TOKENS + 3) as i32  // phys 2 * 64 + 3
            ]
        );
    }

    #[test]
    fn test_should_error_cleanly_when_all_hot_pages_are_pinned() {
        let mut pt = PageTable::new(512, 2).expect("2 hot pages");
        pt.ensure_resident(0).expect("pin lp 0");
        pt.ensure_resident(1).expect("pin lp 1");
        assert!(pt.ensure_resident(2).is_err());
    }
}
