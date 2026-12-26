//! Optional bounded scan-resistant SLRU GPU Slab Expert Cache for MoE layers (`clade:RES-236`
//! P0-2).
//!
//! When enabled via [`crate::engine::ModelLoadOptions::expert_cache_mib`] or
//! `TENSA_EXPERT_CACHE_MIB`, routed 256-expert `switch_mlp` tensors are NOT eagerly loaded into GPU
//! RAM. Instead:
//! - A fixed pool of 128 MiB `Placement::Host` GPU slabs (zero-copy unified memory on Apple
//!   Silicon) is pre-allocated up front and wired into the model's `ResidencySet`, keeping
//!   `MTLBuffer` count small (~48 slabs for 6 GiB instead of thousands of small buffers).
//! - Each slab is carved into 256-byte-aligned expert slots holding all 9 tensors of one expert
//!   (`gate/up/down` × `weight/scales/biases`). A single 64-bit GPU address per `(layer, expert)`
//!   in `expert_addrs[layer][E]` gives the GPU direct zero-copy pointer access (`0` = cold miss).
//! - A byte-weighted scan-resistant Segmented LRU (25% probationary / 75% protected, O(1) array
//!   doubly-linked list) prevents long prefill scans from evicting hot decode working sets.
//! - Cache misses load only the missing experts via multi-threaded `FileExt::read_exact_at`
//!   (`pread`) directly into the destination slab slices with zero intermediate heap copies.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex, mpsc},
    thread::JoinHandle,
};

use tensa_qwen4_backend::{
    Backend, DeviceBuffer, DeviceView, ExpertPagedLayout, Placement, SafetensorsRepo,
};

use crate::engine::error::{EngineError, Result};

/// Fixed GPU slab size (128 MiB), matching `inferrax`'s verified Metal residency-friendly pool.
pub const EXPERT_SLAB_BYTES: usize = 128 * 1024 * 1024;
/// Required alignment of every sub-tensor inside an expert slab slot (256 B for Metal/CUDA).
const SLOT_ALIGN: usize = 256;
/// Sentinel index for empty intrusive doubly-linked list links.
const NONE_IDX: u32 = u32::MAX;
/// Maximum number of pre-fetched experts retained in host staging RAM (~24 MiB cap).
const MAX_PREFETCH_STAGED: usize = 16;

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + (align - 1)) & !(align - 1)
}

/// Reads optional `TENSA_EXPERT_CACHE_MIB` env override (positive MiB value enables paged cache).
#[must_use]
pub fn expert_cache_mib_from_env() -> Option<usize> {
    std::env::var("TENSA_EXPERT_CACHE_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mib| mib > 0)
}

/// Snapshot of runtime cache telemetry for [`ExpertSlabCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    /// Total routed expert requests served from resident GPU slabs.
    pub hits: u64,
    /// Total routed expert requests requiring disk `pread` into a slab slot.
    pub misses: u64,
    /// Total resident expert slots evicted by SLRU.
    pub evictions: u64,
    /// Number of cache misses satisfied immediately from the async background prefetcher staging
    /// pool (`memcpy` instead of blocking NVMe `pread`).
    pub prefetch_hits: u64,
    /// Cumulative bytes read from SafeTensors shards via `pread`.
    pub bytes_read: u64,
    /// Number of experts currently resident in GPU slabs.
    pub resident_experts: usize,
    /// Maximum resident expert capacity across all allocated slabs.
    pub capacity_experts: usize,
    /// Number of 128 MiB (or tail) GPU slab buffers allocated.
    pub slabs_allocated: usize,
    /// Total GPU memory allocated by the slab pool in bytes.
    pub total_slab_bytes: usize,
}

/// Disk location `(shard_idx, base_file_offset, per_expert_bytes)` for one 3D `[E, ...]`
/// `switch_mlp` tensor on disk.
#[derive(Debug, Clone, Copy)]
struct TensorDiskSpan {
    shard_idx: usize,
    base_offset: u64,
    expert_bytes: usize,
}

/// Per-layer disk layout for all 9 routed expert tensors (`gate/up/down` × `w/s/b`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerExpertDiskLayout {
    spans: [TensorDiskSpan; 9],
}

impl LayerExpertDiskLayout {
    /// Inspects `SafetensorsRepo` headers for `prefix.switch_mlp.*` without reading tensor data.
    pub(crate) fn from_repo(
        repo: &SafetensorsRepo,
        prefix: &str,
        num_experts: usize,
    ) -> Result<(Self, ExpertPagedLayout)> {
        let names = [
            format!("{prefix}.switch_mlp.gate_proj.weight"),
            format!("{prefix}.switch_mlp.gate_proj.scales"),
            format!("{prefix}.switch_mlp.gate_proj.biases"),
            format!("{prefix}.switch_mlp.up_proj.weight"),
            format!("{prefix}.switch_mlp.up_proj.scales"),
            format!("{prefix}.switch_mlp.up_proj.biases"),
            format!("{prefix}.switch_mlp.down_proj.weight"),
            format!("{prefix}.switch_mlp.down_proj.scales"),
            format!("{prefix}.switch_mlp.down_proj.biases"),
        ];
        let mut spans = [TensorDiskSpan {
            shard_idx: 0,
            base_offset: 0,
            expert_bytes: 0,
        }; 9];
        let mut offsets = [0_u32; 9];
        let mut cur = 0_usize;
        for (idx, name) in names.iter().enumerate() {
            let meta = repo.meta(name).ok_or_else(|| {
                EngineError::InvalidConfig(format!("missing switch_mlp tensor '{name}'"))
            })?;
            if num_experts == 0 || !meta.len_bytes.is_multiple_of(num_experts) {
                return Err(EngineError::InvalidConfig(format!(
                    "tensor '{name}' byte length {} not divisible by num_experts={num_experts}",
                    meta.len_bytes
                )));
            }
            let expert_bytes = meta.len_bytes / num_experts;
            spans[idx] = TensorDiskSpan {
                shard_idx: meta.shard_idx,
                base_offset: meta.file_offset as u64,
                expert_bytes,
            };
            offsets[idx] = u32::try_from(cur).map_err(|_| {
                EngineError::InvalidConfig("expert slab slot offset exceeds u32::MAX".to_owned())
            })?;
            cur = align_up(cur.saturating_add(expert_bytes), SLOT_ALIGN);
        }
        let slot_bytes = u32::try_from(cur).map_err(|_| {
            EngineError::InvalidConfig("expert slab slot_bytes exceeds u32::MAX".to_owned())
        })?;
        let layout = ExpertPagedLayout {
            off_gate_w: offsets[0],
            off_gate_s: offsets[1],
            off_gate_b: offsets[2],
            off_up_w: offsets[3],
            off_up_s: offsets[4],
            off_up_b: offsets[5],
            off_down_w: offsets[6],
            off_down_s: offsets[7],
            off_down_b: offsets[8],
            slot_bytes,
        };
        Ok((Self { spans }, layout))
    }

    #[inline]
    const fn layout_offsets(layout: &ExpertPagedLayout) -> [usize; 9] {
        [
            layout.off_gate_w as usize,
            layout.off_gate_s as usize,
            layout.off_gate_b as usize,
            layout.off_up_w as usize,
            layout.off_up_s as usize,
            layout.off_up_b as usize,
            layout.off_down_w as usize,
            layout.off_down_s as usize,
            layout.off_down_b as usize,
        ]
    }
}

/// Which SLRU segment a resident slot currently belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    Free,
    Probationary,
    Protected,
}

/// Intrusive doubly-linked list over a fixed `Vec<SlotMeta>` array.
#[derive(Debug, Default)]
struct LruList {
    head: u32, // MRU
    tail: u32, // LRU
    len: usize,
}

impl LruList {
    const fn new() -> Self {
        Self {
            head: NONE_IDX,
            tail: NONE_IDX,
            len: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    slab_idx: u32,
    slot_in_slab: u32,
    gpu_addr: u64,
    key: Option<(u16, u16)>, // (layer_idx, expert_id)
    seg: Segment,
    prev: u32,
    next: u32,
    pin_epoch: u64,
}

/// Pure scan-resistant Segmented LRU tracker (25% probationary / 75% protected) decoupled from GPU
/// buffers so both unit tests and runtime share identical eviction semantics.
#[derive(Debug)]
struct SlruTracker {
    slots: Vec<SlotMeta>,
    free_list: Vec<u32>,
    prob: LruList,
    prot: LruList,
    prot_cap: usize,
    map: HashMap<(u16, u16), u32>,
    epoch: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

type ExpertKey = (u16, u16);

#[derive(Debug, Clone, Copy)]
struct MissLoad {
    expert_id: u16,
    slot_idx: u32,
    evicted: Option<ExpertKey>,
}

impl SlruTracker {
    fn new(slots: Vec<SlotMeta>) -> Self {
        let cap = slots.len();
        // 75% protected, 25% probationary (at least 1 probationary slot when cap >= 2).
        let prot_cap = if cap <= 1 {
            0
        } else {
            ((cap * 3) / 4).min(cap - 1)
        };
        let free_list = (0..cap as u32).rev().collect();
        Self {
            slots,
            free_list,
            prob: LruList::new(),
            prot: LruList::new(),
            prot_cap,
            map: HashMap::with_capacity(cap),
            epoch: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn detach(&mut self, idx: u32) {
        let node = self.slots[idx as usize];
        let list = match node.seg {
            Segment::Probationary => &mut self.prob,
            Segment::Protected => &mut self.prot,
            Segment::Free => return,
        };
        if node.prev != NONE_IDX {
            self.slots[node.prev as usize].next = node.next;
        } else {
            list.head = node.next;
        }
        if node.next != NONE_IDX {
            self.slots[node.next as usize].prev = node.prev;
        } else {
            list.tail = node.prev;
        }
        list.len = list.len.saturating_sub(1);
        self.slots[idx as usize].prev = NONE_IDX;
        self.slots[idx as usize].next = NONE_IDX;
        self.slots[idx as usize].seg = Segment::Free;
    }

    fn push_front(&mut self, seg: Segment, idx: u32) {
        let list = match seg {
            Segment::Probationary => &mut self.prob,
            Segment::Protected => &mut self.prot,
            Segment::Free => return,
        };
        let old_head = list.head;
        self.slots[idx as usize].seg = seg;
        self.slots[idx as usize].prev = NONE_IDX;
        self.slots[idx as usize].next = old_head;
        if old_head != NONE_IDX {
            self.slots[old_head as usize].prev = idx;
        } else {
            list.tail = idx;
        }
        list.head = idx;
        list.len += 1;
    }

    fn touch(&mut self, idx: u32, is_prefill: bool) {
        self.slots[idx as usize].pin_epoch = self.epoch;
        let seg = self.slots[idx as usize].seg;
        match seg {
            Segment::Protected => {
                self.detach(idx);
                self.push_front(Segment::Protected, idx);
            }
            Segment::Probationary => {
                self.detach(idx);
                if is_prefill || self.prot_cap == 0 {
                    // Scan-resistant: single-pass prefill touches stay in probationary!
                    self.push_front(Segment::Probationary, idx);
                } else {
                    self.push_front(Segment::Protected, idx);
                    if self.prot.len > self.prot_cap
                        && let Some(demote) = self.find_unpinned_tail(Segment::Protected)
                    {
                        self.detach(demote);
                        self.push_front(Segment::Probationary, demote);
                    }
                }
            }
            Segment::Free => {}
        }
    }

    fn find_unpinned_tail(&self, seg: Segment) -> Option<u32> {
        let mut cur = match seg {
            Segment::Probationary => self.prob.tail,
            Segment::Protected => self.prot.tail,
            Segment::Free => NONE_IDX,
        };
        while cur != NONE_IDX {
            let s = &self.slots[cur as usize];
            if s.pin_epoch != self.epoch {
                return Some(cur);
            }
            cur = s.prev;
        }
        None
    }

    fn alloc_slot_for(
        &mut self,
        key: ExpertKey,
    ) -> std::result::Result<(u32, Option<ExpertKey>), &'static str> {
        let (slot_idx, evicted) = if let Some(free) = self.free_list.pop() {
            (free, None)
        } else {
            let victim = self
                .find_unpinned_tail(Segment::Probationary)
                .or_else(|| self.find_unpinned_tail(Segment::Protected))
                .ok_or("all expert slab cache slots are pinned for the active step")?;
            let old_key = self.slots[victim as usize].key.take();
            if let Some(k) = old_key {
                self.map.remove(&k);
            }
            self.detach(victim);
            self.evictions += 1;
            (victim, old_key)
        };
        self.slots[slot_idx as usize].key = Some(key);
        self.slots[slot_idx as usize].pin_epoch = self.epoch;
        self.push_front(Segment::Probationary, slot_idx);
        self.map.insert(key, slot_idx);
        Ok((slot_idx, evicted))
    }

    /// Touches every unique `(layer, expert)` in `experts`, returning the list of cache-miss
    /// assignments that need `pread`.
    fn ensure_batch(
        &mut self,
        layer_idx: u16,
        experts: &[u16],
        is_prefill: bool,
    ) -> std::result::Result<Vec<MissLoad>, &'static str> {
        self.epoch = self.epoch.wrapping_add(1).max(1);
        let mut unique = Vec::with_capacity(experts.len());
        let mut seen = HashSet::with_capacity(experts.len());
        for &e in experts {
            if seen.insert(e) {
                unique.push(e);
            }
        }
        // First pass: pin and touch all hits BEFORE any eviction runs!
        let mut misses = Vec::new();
        for &e in &unique {
            if let Some(&slot_idx) = self.map.get(&(layer_idx, e)) {
                self.hits += 1;
                self.touch(slot_idx, is_prefill);
            } else {
                self.misses += 1;
                misses.push(e);
            }
        }
        // Second pass: allocate or evict unpinned slots for misses.
        let mut plan = Vec::with_capacity(misses.len());
        for e in misses {
            let (slot_idx, evicted) = self.alloc_slot_for((layer_idx, e))?;
            plan.push(MissLoad {
                expert_id: e,
                slot_idx,
                evicted,
            });
        }
        Ok(plan)
    }
}

struct SlabInner<B: Backend> {
    slabs: Vec<B::Buffer>,
    expert_addrs: Vec<B::Buffer>,
    miss_flag: B::Buffer,
    host_top_idx: B::Buffer,
    tracker: SlruTracker,
    last_routed: Vec<Vec<u16>>,
    prefetch_hits: u64,
    bytes_read: u64,
}

#[derive(Default)]
struct PrefetchStaging {
    entries: HashMap<ExpertKey, Vec<u8>>,
    fifo: VecDeque<ExpertKey>,
}

impl PrefetchStaging {
    fn insert(&mut self, key: ExpertKey, data: Vec<u8>) {
        if self.entries.contains_key(&key) {
            return;
        }
        while self.entries.len() >= MAX_PREFETCH_STAGED {
            let Some(old) = self.fifo.pop_front() else {
                break;
            };
            self.entries.remove(&old);
        }
        self.entries.insert(key, data);
        self.fifo.push_back(key);
    }

    fn take(&mut self, key: ExpertKey) -> Option<Vec<u8>> {
        self.entries.remove(&key)
    }

    fn contains(&self, key: ExpertKey) -> bool {
        self.entries.contains_key(&key)
    }
}

struct PrefetchJob {
    layer_idx: usize,
    experts: Vec<u16>,
}

/// Non-blocking single-worker background prefetcher that overlaps layer `li + 1` NVMe `pread`
/// with GPU execution of layer `li`, completely decoupled from the GPU slab mutex (`clade:DES-474`
/// Phase 6B).
struct ExpertPrefetcher {
    tx: Option<mpsc::SyncSender<PrefetchJob>>,
    staging: Arc<Mutex<PrefetchStaging>>,
    worker: Option<JoinHandle<()>>,
}

impl ExpertPrefetcher {
    fn spawn(
        repo: Arc<SafetensorsRepo>,
        layer_disk: Arc<[LayerExpertDiskLayout]>,
        layout: ExpertPagedLayout,
        slot_bytes: usize,
    ) -> Self {
        let staging = Arc::new(Mutex::new(PrefetchStaging::default()));
        let staging_bg = Arc::clone(&staging);
        let (tx, rx) = mpsc::sync_channel::<PrefetchJob>(4);
        let sub_offs = LayerExpertDiskLayout::layout_offsets(&layout);
        let worker = std::thread::Builder::new()
            .name("tensa-expert-prefetch".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let Some(disk) = layer_disk.get(job.layer_idx).copied() else {
                        continue;
                    };
                    let Ok(layer_u16) = u16::try_from(job.layer_idx) else {
                        continue;
                    };
                    for expert_id in job.experts {
                        let key = (layer_u16, expert_id);
                        {
                            let g = staging_bg.lock().unwrap_or_else(|e| e.into_inner());
                            if g.contains(key) {
                                continue;
                            }
                        }
                        let mut buf = vec![0_u8; slot_bytes];
                        if load_one_expert_into_slot(&repo, &disk, &sub_offs, expert_id, &mut buf)
                            .is_ok()
                        {
                            let mut g = staging_bg.lock().unwrap_or_else(|e| e.into_inner());
                            g.insert(key, buf);
                        }
                    }
                }
            })
            .ok();
        Self {
            tx: worker.as_ref().map(|_| tx),
            staging,
            worker,
        }
    }

    fn try_prefetch(&self, layer_idx: usize, experts: Vec<u16>) {
        if experts.is_empty() {
            return;
        }
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(PrefetchJob { layer_idx, experts });
        }
    }

    fn take_staged(&self, layer_u16: u16, expert_id: u16) -> Option<Vec<u8>> {
        let mut g = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        g.take((layer_u16, expert_id))
    }

    fn is_staged(&self, layer_u16: u16, expert_id: u16) -> bool {
        let g = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        g.contains((layer_u16, expert_id))
    }
}

impl Drop for ExpertPrefetcher {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Bounded scan-resistant SLRU GPU Slab Cache for routed MoE experts (`clade:RES-236` P0-2,
/// `clade:DES-474` Phase 6B async lookahead prefetcher).
pub struct ExpertSlabCache<B: Backend> {
    repo: Arc<SafetensorsRepo>,
    layer_disk: Arc<[LayerExpertDiskLayout]>,
    layout: ExpertPagedLayout,
    slot_bytes: usize,
    num_experts: usize,
    total_slab_bytes: usize,
    prefetcher: ExpertPrefetcher,
    inner: Mutex<SlabInner<B>>,
}

impl<B: Backend> std::fmt::Debug for ExpertSlabCache<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("ExpertSlabCache")
            .field("layers", &self.layer_disk.len())
            .field("num_experts", &self.num_experts)
            .field("slot_bytes", &self.slot_bytes)
            .field("slabs_allocated", &stats.slabs_allocated)
            .field("capacity_experts", &stats.capacity_experts)
            .field("resident_experts", &stats.resident_experts)
            .field("hits", &stats.hits)
            .field("misses", &stats.misses)
            .finish()
    }
}

impl<B: Backend> ExpertSlabCache<B> {
    /// Allocates a bounded GPU slab pool up to `budget_mib` MiB for `layer_disk` routed experts.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError`] if the backend does not expose 64-bit `gpu_address()`, if
    /// `budget_mib` cannot fit at least `min_experts` (e.g., `top_k`), or on allocation failure.
    pub(crate) fn new(
        ctx: &B,
        repo: Arc<SafetensorsRepo>,
        layer_disk: Vec<LayerExpertDiskLayout>,
        layout: ExpertPagedLayout,
        num_experts: usize,
        budget_mib: usize,
        min_experts: usize,
    ) -> Result<Self> {
        let slot_bytes = layout.slot_bytes as usize;
        if slot_bytes == 0 {
            return Err(EngineError::InvalidConfig(
                "expert slab slot_bytes must be non-zero".to_owned(),
            ));
        }
        let budget_bytes = budget_mib.saturating_mul(1024 * 1024);
        let max_total_experts = layer_disk.len().saturating_mul(num_experts);
        let requested_experts = (budget_bytes / slot_bytes).clamp(min_experts, max_total_experts);
        let target_bytes = requested_experts.saturating_mul(slot_bytes);
        let slots_per_full_slab = (EXPERT_SLAB_BYTES / slot_bytes).max(1);
        let full_slab_bytes = slots_per_full_slab.saturating_mul(slot_bytes);

        let mut slabs = Vec::new();
        let mut slots = Vec::with_capacity(requested_experts);
        let mut remaining = requested_experts;
        let mut total_slab_bytes = 0_usize;

        while remaining > 0 {
            let take = remaining.min(slots_per_full_slab);
            let slab_bytes = if take == slots_per_full_slab {
                full_slab_bytes
            } else {
                take.saturating_mul(slot_bytes)
            };
            let slab = ctx.alloc_zeroed_buffer(slab_bytes, Placement::Host)?;
            let base_gpu_addr = slab.view().gpu_address().ok_or_else(|| {
                EngineError::InvalidConfig(
                    "backend does not expose 64-bit gpu_address() required for ExpertSlabCache"
                        .to_owned(),
                )
            })?;
            let slab_idx = u32::try_from(slabs.len()).map_err(|_| {
                EngineError::InvalidConfig("slab count exceeds u32::MAX".to_owned())
            })?;
            for s in 0..take {
                slots.push(SlotMeta {
                    slab_idx,
                    slot_in_slab: s as u32,
                    gpu_addr: base_gpu_addr.saturating_add((s * slot_bytes) as u64),
                    key: None,
                    seg: Segment::Free,
                    prev: NONE_IDX,
                    next: NONE_IDX,
                    pin_epoch: 0,
                });
            }
            total_slab_bytes = total_slab_bytes.saturating_add(slab_bytes);
            slabs.push(slab);
            remaining -= take;
        }

        let mut expert_addrs = Vec::with_capacity(layer_disk.len());
        for _ in 0..layer_disk.len() {
            expert_addrs.push(ctx.alloc_zeroed_buffer(num_experts * 8, Placement::Host)?);
        }
        let miss_flag = ctx.alloc_zeroed_buffer(4, Placement::Host)?;
        // Reusable host-visible top-k routing scratch (initial 16 KiB covers up to S=512, top_k=8).
        let host_top_idx = ctx.alloc_zeroed_buffer(16 * 1024, Placement::Host)?;

        tracing::info!(
            budget_mib,
            actual_mib = target_bytes / (1024 * 1024),
            slabs = slabs.len(),
            capacity_experts = slots.len(),
            total_model_experts = max_total_experts,
            slot_kib = slot_bytes / 1024,
            "initialized bounded SLRU GPU Slab Expert Cache"
        );

        let num_layers = layer_disk.len();
        let layer_disk_arc: Arc<[LayerExpertDiskLayout]> = Arc::from(layer_disk);
        let prefetcher = ExpertPrefetcher::spawn(
            Arc::clone(&repo),
            Arc::clone(&layer_disk_arc),
            layout,
            slot_bytes,
        );

        Ok(Self {
            repo,
            layer_disk: layer_disk_arc,
            layout,
            slot_bytes,
            num_experts,
            total_slab_bytes,
            prefetcher,
            inner: Mutex::new(SlabInner {
                slabs,
                expert_addrs,
                miss_flag,
                host_top_idx,
                tracker: SlruTracker::new(slots),
                last_routed: vec![Vec::new(); num_layers],
                prefetch_hits: 0,
                bytes_read: 0,
            }),
        })
    }

    /// Issues a non-blocking lookahead prefetch hint for `layer_idx` using its most recently
    /// routed decode experts that are not currently resident in GPU slabs or already staged.
    pub(crate) fn prefetch_layer_hint(&self, layer_idx: usize) {
        if layer_idx >= self.layer_disk.len() {
            return;
        }
        let Ok(layer_u16) = u16::try_from(layer_idx) else {
            return;
        };
        let candidates: Vec<u16> = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(prev) = guard.last_routed.get(layer_idx) else {
                return;
            };
            prev.iter()
                .copied()
                .filter(|&e| !guard.tracker.map.contains_key(&(layer_u16, e)))
                .take(8)
                .collect()
        };
        let to_fetch: Vec<u16> = candidates
            .into_iter()
            .filter(|&e| !self.prefetcher.is_staged(layer_u16, e))
            .collect();
        self.prefetcher.try_prefetch(layer_idx, to_fetch);
    }

    /// Returns the fixed sub-tensor byte layout inside every expert slab slot.
    #[must_use]
    pub const fn layout(&self) -> ExpertPagedLayout {
        self.layout
    }

    /// Invokes `f` with references to all GPU buffers owned by this cache so the caller can wire
    /// them into the model's `ResidencySet` in one shot.
    pub(crate) fn with_residency_buffers<R>(&self, f: impl FnOnce(&[&B::Buffer]) -> R) -> R {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut refs: Vec<&B::Buffer> =
            Vec::with_capacity(guard.slabs.len() + guard.expert_addrs.len() + 2);
        for s in &guard.slabs {
            refs.push(s);
        }
        for a in &guard.expert_addrs {
            refs.push(a);
        }
        refs.push(&guard.miss_flag);
        refs.push(&guard.host_top_idx);
        f(&refs)
    }

    /// Ensures `host_top_idx` fits `n_slots` `i32` entries, clears `miss_flag = 0`, and invokes
    /// `encode` with `(host_top_idx_view, expert_addrs_view, miss_flag_view)` for `layer_idx`.
    pub(crate) fn with_layer_step_views(
        &self,
        ctx: &B,
        layer_idx: usize,
        n_slots: usize,
        encode: impl FnOnce(B::View<'_>, B::View<'_>, B::View<'_>) -> Result<()>,
    ) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let need_bytes = n_slots.saturating_mul(4).max(16);
        if guard.host_top_idx.len_bytes() < need_bytes {
            guard.host_top_idx = ctx.alloc_zeroed_buffer(need_bytes, Placement::Host)?;
        }
        guard.miss_flag.as_mut_bytes()?[..4].copy_from_slice(&0_u32.to_le_bytes());
        let top_idx_view = guard.host_top_idx.view();
        let addr_view = guard
            .expert_addrs
            .get(layer_idx)
            .ok_or_else(|| {
                EngineError::InvalidInput(format!("expert_addrs layer {layer_idx} out of bounds"))
            })?
            .view();
        let miss_view = guard.miss_flag.view();
        encode(top_idx_view, addr_view, miss_view)
    }

    /// Reads the GPU `miss_flag` (`true` when at least one selected expert was not resident) and
    /// returns the `n_slots` selected expert IDs from `host_top_idx`.
    pub(crate) fn read_step_routing(&self, n_slots: usize) -> Result<(bool, Vec<i32>)> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mbytes = guard.miss_flag.as_bytes()?;
        let missed = u32::from_le_bytes([mbytes[0], mbytes[1], mbytes[2], mbytes[3]]) != 0;
        let ibytes = guard.host_top_idx.as_bytes()?;
        let mut ids = Vec::with_capacity(n_slots);
        let (chunks, _) = ibytes[..n_slots * 4].as_chunks::<4>();
        for &chunk in chunks {
            ids.push(i32::from_le_bytes(chunk));
        }
        Ok((missed, ids))
    }

    /// Ensures every expert in `selected_experts` for `layer_idx` is resident in the GPU slab
    /// pool, loading misses via multi-threaded `pread` directly into unified GPU memory and
    /// atomically updating `expert_addrs`.
    pub(crate) fn ensure_experts(
        &self,
        layer_idx: usize,
        selected_experts: &[i32],
        is_prefill: bool,
    ) -> Result<usize> {
        let layer_u16 = u16::try_from(layer_idx)
            .map_err(|_| EngineError::InvalidInput("layer_idx exceeds u16::MAX".to_owned()))?;
        let mut experts_u16 = Vec::with_capacity(selected_experts.len());
        for &e in selected_experts {
            let eu = usize::try_from(e).map_err(|_| {
                EngineError::InvalidInput(format!("negative routed expert index {e}"))
            })?;
            if eu >= self.num_experts {
                return Err(EngineError::InvalidInput(format!(
                    "routed expert index {eu} >= num_experts {}",
                    self.num_experts
                )));
            }
            experts_u16.push(eu as u16);
        }

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !is_prefill && let Some(hist) = guard.last_routed.get_mut(layer_idx) {
            hist.clear();
            let mut seen = HashSet::with_capacity(experts_u16.len().min(16));
            for &e in &experts_u16 {
                if seen.insert(e) {
                    hist.push(e);
                    if hist.len() >= 16 {
                        break;
                    }
                }
            }
        }
        let plan = guard
            .tracker
            .ensure_batch(layer_u16, &experts_u16, is_prefill)
            .map_err(|e| EngineError::InvalidInput(e.to_owned()))?;
        if plan.is_empty() {
            return Ok(0);
        }

        // 1. Zero out evicted `(old_layer, old_expert)` entries in their GPU address tables.
        for item in &plan {
            if let Some((ev_layer, ev_expert)) = item.evicted {
                let bytes = guard.expert_addrs[ev_layer as usize].as_mut_bytes()?;
                let off = (ev_expert as usize) * 8;
                bytes[off..off + 8].copy_from_slice(&0_u64.to_le_bytes());
            }
        }

        // 2. Group miss reads by slab so disjoint `chunks_exact_mut(slot_bytes)` slices can be
        //    filled concurrently with `std::thread::scope` and ZERO `unsafe`! Any expert already
        //    staged by the background lookahead prefetcher is copied directly from RAM (~35 µs).
        let disk = self.layer_disk[layer_idx];
        let sub_offs = LayerExpertDiskLayout::layout_offsets(&self.layout);
        let slot_bytes = self.slot_bytes;
        let repo = &self.repo;
        let mut by_slab: HashMap<usize, HashMap<usize, u16>> = HashMap::new();
        let mut bytes_loaded = 0_u64;
        for item in &plan {
            let meta = guard.tracker.slots[item.slot_idx as usize];
            by_slab
                .entry(meta.slab_idx as usize)
                .or_default()
                .insert(meta.slot_in_slab as usize, item.expert_id);
            for span in &disk.spans {
                bytes_loaded = bytes_loaded.saturating_add(span.expert_bytes as u64);
            }
        }

        let mut prefetch_hits_this_step = 0_u64;
        for (slab_idx, slot_map) in by_slab {
            let slab_bytes = guard.slabs[slab_idx].as_mut_bytes()?;
            let mut disk_jobs: Vec<(u16, &mut [u8])> = Vec::with_capacity(slot_map.len());
            for (slot_in_slab, slice) in slab_bytes.chunks_exact_mut(slot_bytes).enumerate() {
                if let Some(&expert_id) = slot_map.get(&slot_in_slab) {
                    if let Some(staged) = self.prefetcher.take_staged(layer_u16, expert_id)
                        && staged.len() == slice.len()
                    {
                        slice.copy_from_slice(&staged);
                        prefetch_hits_this_step += 1;
                    } else {
                        disk_jobs.push((expert_id, slice));
                    }
                }
            }
            if disk_jobs.len() <= 1 {
                for (expert_id, dst_slot) in disk_jobs {
                    load_one_expert_into_slot(repo, &disk, &sub_offs, expert_id, dst_slot)?;
                }
            } else {
                let first_err: Mutex<Option<EngineError>> = Mutex::new(None);
                std::thread::scope(|s| {
                    let workers = disk_jobs.len().min(8);
                    let chunk = disk_jobs.len().div_ceil(workers);
                    for part in disk_jobs.chunks_mut(chunk) {
                        let first_err = &first_err;
                        s.spawn(move || {
                            for (expert_id, dst_slot) in part.iter_mut() {
                                if let Err(err) = load_one_expert_into_slot(
                                    repo, &disk, &sub_offs, *expert_id, dst_slot,
                                ) {
                                    let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                    if g.is_none() {
                                        *g = Some(err);
                                    }
                                    return;
                                }
                            }
                        });
                    }
                });
                if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(err);
                }
            }
        }

        // 3. Publish newly loaded 64-bit GPU addresses into `expert_addrs[layer_idx]`.
        let addr_entries: Vec<(u16, u64)> = plan
            .iter()
            .map(|item| {
                (
                    item.expert_id,
                    guard.tracker.slots[item.slot_idx as usize].gpu_addr,
                )
            })
            .collect();
        let addr_bytes = guard.expert_addrs[layer_idx].as_mut_bytes()?;
        for (expert_id, gpu_addr) in addr_entries {
            let off = (expert_id as usize) * 8;
            addr_bytes[off..off + 8].copy_from_slice(&gpu_addr.to_le_bytes());
        }
        guard.prefetch_hits = guard.prefetch_hits.saturating_add(prefetch_hits_this_step);
        guard.bytes_read = guard.bytes_read.saturating_add(bytes_loaded);
        Ok(plan.len())
    }

    /// Returns a snapshot of hit/miss/eviction/bytes-read statistics.
    #[must_use]
    pub fn stats(&self) -> ExpertCacheStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        ExpertCacheStats {
            hits: guard.tracker.hits,
            misses: guard.tracker.misses,
            evictions: guard.tracker.evictions,
            prefetch_hits: guard.prefetch_hits,
            bytes_read: guard.bytes_read,
            resident_experts: guard.tracker.map.len(),
            capacity_experts: guard.tracker.slots.len(),
            slabs_allocated: guard.slabs.len(),
            total_slab_bytes: self.total_slab_bytes,
        }
    }
}

fn load_one_expert_into_slot(
    repo: &SafetensorsRepo,
    disk: &LayerExpertDiskLayout,
    sub_offs: &[usize; 9],
    expert_id: u16,
    dst_slot: &mut [u8],
) -> Result<()> {
    let e_usize = expert_id as usize;
    for (idx, span) in disk.spans.iter().enumerate() {
        let file_off = span
            .base_offset
            .saturating_add((e_usize.saturating_mul(span.expert_bytes)) as u64);
        let dst_off = sub_offs[idx];
        let dst_end = dst_off.saturating_add(span.expert_bytes);
        let slice = dst_slot.get_mut(dst_off..dst_end).ok_or_else(|| {
            EngineError::InvalidInput("expert slab slot slice out of bounds".to_owned())
        })?;
        repo.read_slice_at(span.shard_idx, file_off, slice)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{NONE_IDX, Segment, SlotMeta, SlruTracker};

    fn make_tracker(cap: usize) -> SlruTracker {
        let slots = (0..cap)
            .map(|i| SlotMeta {
                slab_idx: 0,
                slot_in_slab: i as u32,
                gpu_addr: 0x1000_0000 + (i as u64) * 4096,
                key: None,
                seg: Segment::Free,
                prev: NONE_IDX,
                next: NONE_IDX,
                pin_epoch: 0,
            })
            .collect();
        SlruTracker::new(slots)
    }

    #[test]
    fn test_should_enforce_slru_capacity_and_scan_resistance() {
        // Capacity = 8 -> 6 protected (75%), 2 probationary (25%).
        let mut tr = make_tracker(8);
        assert_eq!(tr.prot_cap, 6);

        // Warm 6 hot experts with two decode touches each so they promote into Protected!
        let hot = [0_u16, 1, 2, 3, 4, 5];
        assert_eq!(tr.ensure_batch(0, &hot, false).expect("insert").len(), 6);
        assert_eq!(tr.ensure_batch(0, &hot, false).expect("promote").len(), 0);
        assert_eq!(tr.prot.len, 6);
        assert_eq!(tr.prob.len, 0);

        // Now run a long prefill scan of 20 cold experts (1..2 at a time): scan-resistant SLRU
        // MUST keep all 6 protected hot decode experts resident and recycle only probationary
        // slots!
        for e in 10_u16..30 {
            let plan = tr.ensure_batch(0, &[e], true).expect("scan");
            assert_eq!(plan.len(), 1);
            // Even a second prefill scan touch must NOT promote into protected!
            assert_eq!(tr.ensure_batch(0, &[e], true).expect("rescan").len(), 0);
        }
        assert_eq!(
            tr.prot.len, 6,
            "protected segment must survive prefill scan"
        );
        for &h in &hot {
            assert!(
                tr.map.contains_key(&(0, h)),
                "hot decode expert {h} must NOT be evicted by prefill scan"
            );
        }

        // Verify pinning: a single step requesting 8 distinct experts succeeds with 0 pin errors.
        let step8 = [100_u16, 101, 102, 103, 104, 105, 106, 107];
        assert_eq!(
            tr.ensure_batch(0, &step8, false).expect("full cap").len(),
            8
        );
        assert_eq!(tr.map.len(), 8);
        // Requesting 9 distinct experts in a single step exceeds capacity and returns a clean
        // error.
        let step9 = [200_u16, 201, 202, 203, 204, 205, 206, 207, 208];
        assert!(tr.ensure_batch(0, &step9, false).is_err());
    }

    #[test]
    fn test_should_cap_prefetch_staging_without_unbounded_growth() {
        let mut st = super::PrefetchStaging::default();
        for i in 0..(super::MAX_PREFETCH_STAGED as u16 + 10) {
            st.insert((0, i), vec![i as u8; 16]);
        }
        assert_eq!(st.entries.len(), super::MAX_PREFETCH_STAGED);
        assert!(
            st.take((0, 0)).is_none(),
            "oldest staged entry must be evicted"
        );
        let newest = (super::MAX_PREFETCH_STAGED as u16) + 9;
        assert_eq!(
            st.take((0, newest)).expect("newest present")[0],
            newest as u8
        );
    }
}
