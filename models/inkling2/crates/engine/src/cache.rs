//! Logical-slot Ring SWA (40 slots), Paged Full KV (8 slots, BF16 or 4-bit Hadamard rotated),
//! and 4-way SConv rolling state cache with atomic transaction staging and rollback for
//! `tensa-inkling2` (`clade:DES-525` §4.3 & §4.4, `clade:PLAN-121` Phase 3.2).
//!
//! Indexed strictly by [`CacheSlotIdx`] (never [`crate::schedule::PhysLayerIdx`]) so loop passes
//! `0..num_passes` never alias each other's KV or convolution states.

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{is_valid_kv_rot_head_dim, kv_rot_4b_group_size};

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    kernels::Inkling2Kernels,
    model_scratch::ForwardScratch,
    schedule::{CacheSlotIdx, LoopedSchedule},
};

/// Physical page size (tokens per page) for Full-attention Paged KV pools.
pub const KV_PAGE_SIZE: usize = 64;

/// Extra physical ring slots above `sliding_window_size` so speculative / transaction branches
/// up to `SWA_RING_SLACK` tokens never overwrite the committed `[L - W, L)` SWA window prior to
/// rollback (`clade:DES-525` §4.4).
pub const SWA_RING_SLACK: usize = 32;

/// KV cache precision policy for the 8 global Full-attention slots (`clade:DES-525` §4.3).
///
/// The 40 local SWA slots are always ring-buffered at `min(max_seq_len, sliding_window_size)`
/// in BF16 (~160 MiB total for `Inkling-2-Mini` regardless of context length).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum KvPrecision {
    /// Full-precision BF16 paged KV (`<= 4.2 GiB` total @ 131K for `Inkling-2-Mini`).
    #[default]
    Bf16,
    /// 4-bit Walsh-Hadamard rotated paged KV (`<= 1.45 GiB` total @ 131K for `Inkling-2-Mini`).
    RotQ4,
}

/// Per-slot KV storage backend (ring SWA or paged Full KV).
#[derive(Debug)]
#[non_exhaustive]
pub enum KvSlot<B: Backend> {
    /// True ring-buffered BF16 storage for SWA layers (`ring_cap = min(max_seq, swa_window)`).
    SwaRingBf16 {
        /// Key ring buffer (`[ring_cap, n_kv_heads, head_dim]` BF16).
        k: B::Buffer,
        /// Value ring buffer (`[ring_cap, n_kv_heads, head_dim]` BF16).
        v: B::Buffer,
        /// Physical slot capacity (`ring_cap`).
        ring_cap: usize,
    },
    /// On-demand paged BF16 storage for global Full-attention layers (`KV_PAGE_SIZE = 64`).
    FullPagedBf16 {
        /// Physical key page pool (`[allocated_pages * KV_PAGE_SIZE, n_kv_heads, head_dim]` BF16).
        k_pool: B::Buffer,
        /// Physical value page pool (`[allocated_pages * KV_PAGE_SIZE, n_kv_heads, head_dim]`
        /// BF16).
        v_pool: B::Buffer,
        /// Logical-page -> physical-page mapping on host.
        page_table: Vec<u32>,
        /// Device copy of `page_table` (`[max_pages]` u32).
        page_table_buf: B::Buffer,
        /// Recycled physical page indices available for allocation.
        free_pages: Vec<u32>,
        /// Total physical pages allocated in `k_pool` / `v_pool`.
        allocated_pages: usize,
    },
    /// On-demand paged 4-bit Walsh-Hadamard rotated storage for global Full-attention layers.
    FullPagedRotQ4 {
        /// Packed 4-bit rotated keys (`[allocated_pages * KV_PAGE_SIZE, n_kv_heads, D / 2]` u8).
        k_packed: B::Buffer,
        /// FP16 `(scale, min)` metadata for keys (`[cap, n_kv_heads, num_groups, 2]` f16).
        k_meta: B::Buffer,
        /// Packed 4-bit rotated values (`[allocated_pages * KV_PAGE_SIZE, n_kv_heads, D / 2]` u8).
        v_packed: B::Buffer,
        /// FP16 `(scale, min)` metadata for values (`[cap, n_kv_heads, num_groups, 2]` f16).
        v_meta: B::Buffer,
        /// Quantization group size (`min(32, head_dim)`).
        group_size: usize,
        /// Logical-page -> physical-page mapping on host.
        page_table: Vec<u32>,
        /// Device copy of `page_table` (`[max_pages]` u32).
        page_table_buf: B::Buffer,
        /// Recycled physical page indices.
        free_pages: Vec<u32>,
        /// Total physical pages allocated in pools.
        allocated_pages: usize,
    },
}

impl<B: Backend> KvSlot<B> {
    /// Physical token slot capacity currently resident on GPU for this logical slot.
    #[must_use]
    pub const fn physical_capacity(&self) -> usize {
        match self {
            Self::SwaRingBf16 { ring_cap, .. } => *ring_cap,
            Self::FullPagedBf16 {
                allocated_pages, ..
            }
            | Self::FullPagedRotQ4 {
                allocated_pages, ..
            } => *allocated_pages * KV_PAGE_SIZE,
        }
    }

    /// Number of currently mapped logical pages (0 for ring SWA slots).
    #[must_use]
    pub fn mapped_pages(&self) -> usize {
        match self {
            Self::SwaRingBf16 { .. } => 0,
            Self::FullPagedBf16 { page_table, .. } | Self::FullPagedRotQ4 { page_table, .. } => {
                page_table.len()
            }
        }
    }

    /// Resident GPU memory bytes held by this slot.
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        match self {
            Self::SwaRingBf16 { k, v, .. } => (k.len_bytes() + v.len_bytes()) as u64,
            Self::FullPagedBf16 {
                k_pool,
                v_pool,
                page_table_buf,
                ..
            } => (k_pool.len_bytes() + v_pool.len_bytes() + page_table_buf.len_bytes()) as u64,
            Self::FullPagedRotQ4 {
                k_packed,
                k_meta,
                v_packed,
                v_meta,
                page_table_buf,
                ..
            } => {
                (k_packed.len_bytes()
                    + k_meta.len_bytes()
                    + v_packed.len_bytes()
                    + v_meta.len_bytes()
                    + page_table_buf.len_bytes()) as u64
            }
        }
    }
}

/// Estimates total worst-case KV + SConv GPU footprint (in bytes) at `seq_len` tokens for
/// admission control and memory budget verification (`clade:PLAN-121` Phase 3.2).
#[must_use]
pub fn estimate_cache_memory_bytes(
    cfg: &Inkling2TextConfig,
    schedule: &LoopedSchedule,
    seq_len: usize,
    precision: KvPrecision,
) -> u64 {
    let n_full = schedule.num_full_slots() as u64;
    let n_swa = (schedule.num_cache_slots() - schedule.num_full_slots()) as u64;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u64;
    let swa_cap = seq_len.min(cfg.sliding_window_size.saturating_add(SWA_RING_SLACK)) as u64;
    let swa_bytes = n_swa * 2 * swa_cap * kv_dim * 2;

    let full_slots = (seq_len.div_ceil(KV_PAGE_SIZE) * KV_PAGE_SIZE) as u64;
    let full_bytes = match precision {
        KvPrecision::Bf16 => n_full * 2 * full_slots * kv_dim * 2,
        KvPrecision::RotQ4 => {
            let gs = kv_rot_4b_group_size(cfg.head_dim) as u64;
            let ng = (cfg.head_dim as u64) / gs.max(1);
            let per_head = (cfg.head_dim as u64) / 2 + ng * 4;
            n_full * 2 * full_slots * (cfg.num_key_value_heads as u64) * per_head
        }
    };

    let hist = cfg.sconv_kernel_size.saturating_sub(1) as u64;
    let sconv_per_slot = hist * (2 * kv_dim + 2 * cfg.hidden_size as u64) * 4;
    let sconv_bytes = 3 * (schedule.num_cache_slots() as u64) * sconv_per_slot;
    swa_bytes + full_bytes + sconv_bytes
}

/// 4-way FP32 SConv rolling history for one logical slot (`k`, `v`, `post_attn`, `post_mlp`),
/// packed contiguously as `(kernel_size - 1) * (2 * kv_dim + 2 * hidden_dim)` floats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SlotConvOffsets {
    /// Byte offset of `k_sconv` state (`(K - 1) * kv_dim` f32).
    pub k_off: usize,
    /// Byte offset of `v_sconv` state (`(K - 1) * kv_dim` f32).
    pub v_off: usize,
    /// Byte offset of `post_attn_sconv` state (`(K - 1) * hidden_dim` f32).
    pub post_attn_off: usize,
    /// Byte offset of `post_mlp_sconv` state (`(K - 1) * hidden_dim` f32).
    pub post_mlp_off: usize,
    /// Byte size of `k_sconv` or `v_sconv` state.
    pub kv_bytes: usize,
    /// Byte size of `post_attn` or `post_mlp` state.
    pub hidden_bytes: usize,
    /// Total bytes per logical slot.
    pub slot_bytes: usize,
}

impl SlotConvOffsets {
    /// Computes checked byte offsets for one logical slot's 4 SConv states.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on arithmetic overflow.
    pub fn try_from_config(cfg: &Inkling2TextConfig) -> Result<Self> {
        let hist = cfg.sconv_kernel_size.saturating_sub(1);
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| Inkling2Error::InvalidArgs("kv_dim overflow".to_owned()))?;
        let kv_bytes = hist
            .checked_mul(kv_dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Inkling2Error::InvalidArgs("kv SConv byte size overflow".to_owned()))?;
        let hidden_bytes = hist
            .checked_mul(cfg.hidden_size)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                Inkling2Error::InvalidArgs("hidden SConv byte size overflow".to_owned())
            })?;
        let two_kv = kv_bytes
            .checked_mul(2)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv offset overflow".to_owned()))?;
        let post_mlp_off = two_kv
            .checked_add(hidden_bytes)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv offset overflow".to_owned()))?;
        let slot_bytes = post_mlp_off
            .checked_add(hidden_bytes)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv slot_bytes overflow".to_owned()))?;
        Ok(Self {
            k_off: 0,
            v_off: kv_bytes,
            post_attn_off: two_kv,
            post_mlp_off,
            kv_bytes,
            hidden_bytes,
            slot_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheGeometry {
    num_slots: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    sconv_kernel_size: usize,
    swa_window: usize,
}

impl CacheGeometry {
    const fn from_cfg(cfg: &Inkling2TextConfig, schedule: &LoopedSchedule) -> Self {
        Self {
            num_slots: schedule.num_cache_slots(),
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            hidden_size: cfg.hidden_size,
            sconv_kernel_size: cfg.sconv_kernel_size,
            swa_window: cfg.sliding_window_size,
        }
    }
}

/// Full mutable inference state for one sequence across all `total_logical_layers` cache slots:
/// 40 ring SWA slots, 8 on-demand paged Full slots (`Bf16` or `RotQ4`), and 48×4 FP32 SConv
/// rolling buffers with transaction staging and rollback.
#[derive(Debug)]
pub struct LoopedStateCache<B: Backend> {
    kv_slots: Vec<KvSlot<B>>,
    conv_active: B::Buffer,
    conv_staging: B::Buffer,
    conv_checkpoint: B::Buffer,
    conv_offsets: SlotConvOffsets,
    total_conv_bytes: usize,
    geometry: CacheGeometry,
    precision: KvPrecision,
    max_seq_len: usize,
    max_pages: usize,
    swa_ring_cap: usize,
    committed_len: usize,
    checkpoint_len: Option<usize>,
    checkpoint_swa_valid: bool,
    scratch: Option<ForwardScratch<B>>,
}

impl<B: Backend> LoopedStateCache<B> {
    /// Allocates a BF16 cache sized up to `max_seq_len` tokens (40 ring SWA + 8 paged Full).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid `max_seq_len` or propagates GPU errors.
    pub fn allocate(
        dev: &B,
        cfg: &Inkling2TextConfig,
        schedule: &LoopedSchedule,
        max_seq_len: usize,
    ) -> Result<Self> {
        Self::allocate_with_precision(dev, cfg, schedule, max_seq_len, KvPrecision::Bf16)
    }

    /// Allocates a cache with explicit Full-layer [`KvPrecision`] (`Bf16` or `RotQ4`).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid capacity/alignment or propagates GPU
    /// allocation errors.
    pub fn allocate_with_precision(
        dev: &B,
        cfg: &Inkling2TextConfig,
        schedule: &LoopedSchedule,
        max_seq_len: usize,
        precision: KvPrecision,
    ) -> Result<Self> {
        cfg.validate()?;
        if max_seq_len == 0 || max_seq_len > cfg.model_max_length {
            return Err(Inkling2Error::InvalidArgs(format!(
                "max_seq_len {max_seq_len} must be in 1..={}",
                cfg.model_max_length
            )));
        }
        if precision == KvPrecision::RotQ4 && !is_valid_kv_rot_head_dim(cfg.head_dim) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "RotQ4 KV requires power-of-two head_dim in 16..=256, got {}",
                cfg.head_dim
            )));
        }

        let geometry = CacheGeometry::from_cfg(cfg, schedule);
        let max_pages = max_seq_len.div_ceil(KV_PAGE_SIZE);
        let init_pages = max_pages.clamp(1, 4);
        let ring_cap = max_seq_len.min(cfg.sliding_window_size.saturating_add(SWA_RING_SLACK));
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| Inkling2Error::InvalidArgs("kv_dim overflow".to_owned()))?;
        let swa_bytes = ring_cap
            .checked_mul(kv_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Inkling2Error::InvalidArgs("SWA ring byte size overflow".to_owned()))?;

        let mut kv_slots = Vec::with_capacity(geometry.num_slots);
        for kind in schedule.slot_attn_kinds() {
            if kind.is_sliding() {
                let k = dev.alloc_zeroed_buffer(swa_bytes, Placement::Device)?;
                let v = dev.alloc_zeroed_buffer(swa_bytes, Placement::Device)?;
                kv_slots.push(KvSlot::SwaRingBf16 { k, v, ring_cap });
            } else {
                let init_slots = init_pages
                    .checked_mul(KV_PAGE_SIZE)
                    .ok_or_else(|| Inkling2Error::InvalidArgs("page pool overflow".to_owned()))?;
                let pt_bytes = max_pages
                    .checked_mul(4)
                    .ok_or_else(|| Inkling2Error::InvalidArgs("page table overflow".to_owned()))?;
                let page_table_buf = dev.alloc_zeroed_buffer(pt_bytes.max(64), Placement::Host)?;
                let free_pages: Vec<u32> = (0..init_pages as u32).rev().collect();
                match precision {
                    KvPrecision::Bf16 => {
                        let pool_bytes = init_slots
                            .checked_mul(kv_dim)
                            .and_then(|v| v.checked_mul(2))
                            .ok_or_else(|| {
                                Inkling2Error::InvalidArgs("Full KV pool overflow".to_owned())
                            })?;
                        let k_pool = dev.alloc_zeroed_buffer(pool_bytes, Placement::Device)?;
                        let v_pool = dev.alloc_zeroed_buffer(pool_bytes, Placement::Device)?;
                        kv_slots.push(KvSlot::FullPagedBf16 {
                            k_pool,
                            v_pool,
                            page_table: Vec::with_capacity(max_pages),
                            page_table_buf,
                            free_pages,
                            allocated_pages: init_pages,
                        });
                    }
                    KvPrecision::RotQ4 => {
                        let gs = kv_rot_4b_group_size(cfg.head_dim);
                        let ng = cfg.head_dim / gs;
                        let packed_bytes = init_slots
                            .checked_mul(cfg.num_key_value_heads)
                            .and_then(|v| v.checked_mul(cfg.head_dim / 2))
                            .ok_or_else(|| {
                                Inkling2Error::InvalidArgs("Q4 packed pool overflow".to_owned())
                            })?;
                        let meta_bytes = init_slots
                            .checked_mul(cfg.num_key_value_heads)
                            .and_then(|v| v.checked_mul(ng))
                            .and_then(|v| v.checked_mul(4))
                            .ok_or_else(|| {
                                Inkling2Error::InvalidArgs("Q4 meta pool overflow".to_owned())
                            })?;
                        kv_slots.push(KvSlot::FullPagedRotQ4 {
                            k_packed: dev.alloc_zeroed_buffer(packed_bytes, Placement::Device)?,
                            k_meta: dev.alloc_zeroed_buffer(meta_bytes, Placement::Device)?,
                            v_packed: dev.alloc_zeroed_buffer(packed_bytes, Placement::Device)?,
                            v_meta: dev.alloc_zeroed_buffer(meta_bytes, Placement::Device)?,
                            group_size: gs,
                            page_table: Vec::with_capacity(max_pages),
                            page_table_buf,
                            free_pages,
                            allocated_pages: init_pages,
                        });
                    }
                }
            }
        }

        let conv_offsets = SlotConvOffsets::try_from_config(cfg)?;
        let total_conv_bytes = conv_offsets
            .slot_bytes
            .checked_mul(geometry.num_slots)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv state size overflow".to_owned()))?;
        let alloc_bytes = total_conv_bytes.max(64);
        let conv_active = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
        let conv_staging = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;
        let conv_checkpoint = dev.alloc_zeroed_buffer(alloc_bytes, Placement::Device)?;

        Ok(Self {
            kv_slots,
            conv_active,
            conv_staging,
            conv_checkpoint,
            conv_offsets,
            total_conv_bytes,
            geometry,
            precision,
            max_seq_len,
            max_pages,
            swa_ring_cap: ring_cap,
            committed_len: 0,
            checkpoint_len: None,
            checkpoint_swa_valid: false,
            scratch: None,
        })
    }

    /// Active Full-layer KV precision mode.
    #[inline]
    #[must_use]
    pub const fn precision(&self) -> KvPrecision {
        self.precision
    }

    /// Number of tokens currently committed in this cache (single source of truth).
    #[inline]
    #[must_use]
    pub const fn committed_len(&self) -> usize {
        self.committed_len
    }

    /// Maximum sequence length capacity configured for this cache.
    #[inline]
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Verifies that this cache matches the model's exact geometry.
    pub(crate) fn check_geometry(
        &self,
        cfg: &Inkling2TextConfig,
        schedule: &LoopedSchedule,
    ) -> Result<()> {
        let expected = CacheGeometry::from_cfg(cfg, schedule);
        if self.geometry != expected {
            return Err(Inkling2Error::InvalidArgs(format!(
                "cache geometry {:?} does not match model geometry {:?}",
                self.geometry, expected
            )));
        }
        Ok(())
    }

    /// Ensures every Full-attention paged slot has physical pages mapped for `0..end_pos`,
    /// growing pools on demand (up to `max_pages`) while preserving committed pages intact.
    pub(crate) fn ensure_pages_for(
        &mut self,
        dev: &B,
        kernels: &Inkling2Kernels<B>,
        end_pos: usize,
    ) -> Result<()> {
        self.check_swa_snapshot_wrap(end_pos);
        let needed_pages = end_pos.div_ceil(KV_PAGE_SIZE);
        if needed_pages > self.max_pages {
            return Err(Inkling2Error::InvalidArgs(format!(
                "needed pages {needed_pages} exceeds max_pages {}",
                self.max_pages
            )));
        }
        let kv_dim = self.geometry.n_kv_heads * self.geometry.head_dim;
        for slot in &mut self.kv_slots {
            match slot {
                KvSlot::SwaRingBf16 { .. } => {}
                KvSlot::FullPagedBf16 {
                    k_pool,
                    v_pool,
                    page_table,
                    page_table_buf,
                    free_pages,
                    allocated_pages,
                } => {
                    if page_table.len() >= needed_pages {
                        continue;
                    }
                    if needed_pages > *allocated_pages {
                        let new_pages = needed_pages.max(*allocated_pages * 2).min(self.max_pages);
                        let old_bytes = *allocated_pages * KV_PAGE_SIZE * kv_dim * 2;
                        let new_bytes = new_pages * KV_PAGE_SIZE * kv_dim * 2;
                        let new_k = dev.alloc_zeroed_buffer(new_bytes, Placement::Device)?;
                        let new_v = dev.alloc_zeroed_buffer(new_bytes, Placement::Device)?;
                        let mut batch = dev.begin_batch()?;
                        kernels.copy_f32(&mut batch, k_pool.view(), new_k.view(), old_bytes / 4)?;
                        kernels.copy_f32(&mut batch, v_pool.view(), new_v.view(), old_bytes / 4)?;
                        batch.commit_and_wait()?;
                        for p in (*allocated_pages as u32..new_pages as u32).rev() {
                            free_pages.push(p);
                        }
                        *k_pool = new_k;
                        *v_pool = new_v;
                        *allocated_pages = new_pages;
                    }
                    while page_table.len() < needed_pages {
                        let phys = free_pages.pop().ok_or_else(|| {
                            Inkling2Error::InvalidArgs("paged KV free list exhausted".to_owned())
                        })?;
                        page_table.push(phys);
                    }
                    Self::sync_page_table(page_table, page_table_buf)?;
                }
                KvSlot::FullPagedRotQ4 {
                    k_packed,
                    k_meta,
                    v_packed,
                    v_meta,
                    group_size,
                    page_table,
                    page_table_buf,
                    free_pages,
                    allocated_pages,
                } => {
                    if page_table.len() >= needed_pages {
                        continue;
                    }
                    if needed_pages > *allocated_pages {
                        let new_pages = needed_pages.max(*allocated_pages * 2).min(self.max_pages);
                        let ng = self.geometry.head_dim / *group_size;
                        let old_pk = *allocated_pages
                            * KV_PAGE_SIZE
                            * self.geometry.n_kv_heads
                            * (self.geometry.head_dim / 2);
                        let new_pk = new_pages
                            * KV_PAGE_SIZE
                            * self.geometry.n_kv_heads
                            * (self.geometry.head_dim / 2);
                        let old_mt =
                            *allocated_pages * KV_PAGE_SIZE * self.geometry.n_kv_heads * ng * 4;
                        let new_mt = new_pages * KV_PAGE_SIZE * self.geometry.n_kv_heads * ng * 4;
                        let new_kp = dev.alloc_zeroed_buffer(new_pk, Placement::Device)?;
                        let new_km = dev.alloc_zeroed_buffer(new_mt, Placement::Device)?;
                        let new_vp = dev.alloc_zeroed_buffer(new_pk, Placement::Device)?;
                        let new_vm = dev.alloc_zeroed_buffer(new_mt, Placement::Device)?;
                        let mut batch = dev.begin_batch()?;
                        kernels.copy_f32(&mut batch, k_packed.view(), new_kp.view(), old_pk / 4)?;
                        kernels.copy_f32(&mut batch, k_meta.view(), new_km.view(), old_mt / 4)?;
                        kernels.copy_f32(&mut batch, v_packed.view(), new_vp.view(), old_pk / 4)?;
                        kernels.copy_f32(&mut batch, v_meta.view(), new_vm.view(), old_mt / 4)?;
                        batch.commit_and_wait()?;
                        for p in (*allocated_pages as u32..new_pages as u32).rev() {
                            free_pages.push(p);
                        }
                        *k_packed = new_kp;
                        *k_meta = new_km;
                        *v_packed = new_vp;
                        *v_meta = new_vm;
                        *allocated_pages = new_pages;
                    }
                    while page_table.len() < needed_pages {
                        let phys = free_pages.pop().ok_or_else(|| {
                            Inkling2Error::InvalidArgs("Q4 paged KV free list exhausted".to_owned())
                        })?;
                        page_table.push(phys);
                    }
                    Self::sync_page_table(page_table, page_table_buf)?;
                }
            }
        }
        Ok(())
    }

    fn reclaim_pages_above(&mut self, target_len: usize) -> Result<()> {
        let keep_pages = target_len.div_ceil(KV_PAGE_SIZE);
        for slot in &mut self.kv_slots {
            match slot {
                KvSlot::SwaRingBf16 { .. } => {}
                KvSlot::FullPagedBf16 {
                    page_table,
                    page_table_buf,
                    free_pages,
                    ..
                }
                | KvSlot::FullPagedRotQ4 {
                    page_table,
                    page_table_buf,
                    free_pages,
                    ..
                } => {
                    if page_table.len() > keep_pages {
                        while page_table.len() > keep_pages {
                            if let Some(p) = page_table.pop() {
                                free_pages.push(p);
                            }
                        }
                        Self::sync_page_table(page_table, page_table_buf)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the KV slot storage for `slot`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if `slot` is out of range.
    pub fn kv_slot(&self, slot: CacheSlotIdx) -> Result<&KvSlot<B>> {
        self.kv_slots.get(slot.as_usize()).ok_or_else(|| {
            Inkling2Error::InvalidArgs(format!("cache slot {:?} out of range", slot))
        })
    }

    fn conv_view_in<'a>(
        &'a self,
        buf: &'a B::Buffer,
        slot: CacheSlotIdx,
        cid: u8,
    ) -> Result<B::View<'a>> {
        let s = slot.as_usize();
        if s >= self.geometry.num_slots {
            return Err(Inkling2Error::InvalidArgs(format!(
                "cache slot {:?} out of range",
                slot
            )));
        }
        let base = s
            .checked_mul(self.conv_offsets.slot_bytes)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv slot offset overflow".to_owned()))?;
        let (rel, len) = match cid {
            0 => (self.conv_offsets.k_off, self.conv_offsets.kv_bytes),
            1 => (self.conv_offsets.v_off, self.conv_offsets.kv_bytes),
            2 => (
                self.conv_offsets.post_attn_off,
                self.conv_offsets.hidden_bytes,
            ),
            3 => (
                self.conv_offsets.post_mlp_off,
                self.conv_offsets.hidden_bytes,
            ),
            _ => {
                return Err(Inkling2Error::InvalidArgs(format!(
                    "invalid SConv state index {cid} (expected 0..4)"
                )));
            }
        };
        let off = base
            .checked_add(rel)
            .ok_or_else(|| Inkling2Error::InvalidArgs("SConv slice offset overflow".to_owned()))?;
        Ok(buf.slice(off, len)?)
    }

    /// Returns a bounds-checked device view for one of the 4 active SConv states (`cid in 0..4`).
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] on invalid slot or `cid`.
    pub fn conv_state_view(&self, slot: CacheSlotIdx, cid: u8) -> Result<B::View<'_>> {
        self.conv_view_in(&self.conv_active, slot, cid)
    }

    pub(crate) fn conv_staging_view(&self, slot: CacheSlotIdx, cid: u8) -> Result<B::View<'_>> {
        self.conv_view_in(&self.conv_staging, slot, cid)
    }

    pub(crate) fn conv_staging_copy_views(&self) -> (B::View<'_>, B::View<'_>, usize) {
        (
            self.conv_active.view(),
            self.conv_staging.view(),
            self.total_conv_bytes / 4,
        )
    }

    /// Invalidates the SWA ring snapshot integrity flag whenever a write up to `new_end` wraps
    /// over any token still inside the snapshot's live SWA window `[earliest_live, cp)`.
    fn check_swa_snapshot_wrap(&mut self, new_end: usize) {
        if let Some(cp) = self.checkpoint_len
            && self.checkpoint_swa_valid
            && self.swa_ring_cap < self.max_seq_len
            && cp > 0
        {
            let earliest_live = cp.saturating_sub(self.geometry.swa_window);
            if new_end > earliest_live.saturating_add(self.swa_ring_cap) {
                self.checkpoint_swa_valid = false;
            }
        }
    }

    pub(crate) fn commit_staging_and_advance(&mut self, delta: usize) -> Result<()> {
        let next = self
            .committed_len
            .checked_add(delta)
            .ok_or_else(|| Inkling2Error::InvalidArgs("committed_len overflow".to_owned()))?;
        if next > self.max_seq_len {
            return Err(Inkling2Error::InvalidArgs(format!(
                "committed_len {next} exceeds max_seq_len {}",
                self.max_seq_len
            )));
        }
        self.check_swa_snapshot_wrap(next);
        std::mem::swap(&mut self.conv_active, &mut self.conv_staging);
        self.committed_len = next;
        Ok(())
    }

    /// Advances `committed_len` after a forward pass succeeds on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if advancing would exceed `max_seq_len`.
    pub fn advance(&mut self, delta: usize) -> Result<()> {
        let next = self
            .committed_len
            .checked_add(delta)
            .ok_or_else(|| Inkling2Error::InvalidArgs("committed_len overflow".to_owned()))?;
        if next > self.max_seq_len {
            return Err(Inkling2Error::InvalidArgs(format!(
                "committed_len {next} exceeds max_seq_len {}",
                self.max_seq_len
            )));
        }
        self.check_swa_snapshot_wrap(next);
        self.committed_len = next;
        Ok(())
    }

    /// Truncates logical KV length to `new_len <= committed_len`, recycling freed Full KV pages.
    ///
    /// Note: callers that require exact SConv rolling state at `new_len` must use
    /// [`Self::snapshot`] + [`Self::rollback_to_snapshot`] so SConv history matches `new_len`.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] if `new_len > committed_len`.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.committed_len {
            return Err(Inkling2Error::InvalidArgs(format!(
                "cannot truncate committed_len {} up to {new_len}",
                self.committed_len
            )));
        }
        self.committed_len = new_len;
        if let Some(cp) = self.checkpoint_len
            && cp > new_len
        {
            self.checkpoint_len = None;
            self.checkpoint_swa_valid = false;
        }
        self.reclaim_pages_above(new_len)
    }

    /// Snapshots `committed_len` and all 48 slots of SConv rolling state on GPU for atomic
    /// transaction / speculative-decode rollback (`clade:DES-525` §4.4).
    ///
    /// # Errors
    ///
    /// Propagates GPU copy errors.
    pub fn snapshot(&mut self, dev: &B, kernels: &Inkling2Kernels<B>) -> Result<()> {
        self.checkpoint_len = None;
        self.checkpoint_swa_valid = false;
        let total_floats = self.total_conv_bytes / 4;
        let mut batch = dev.begin_batch()?;
        kernels.copy_f32(
            &mut batch,
            self.conv_active.view(),
            self.conv_checkpoint.view(),
            total_floats,
        )?;
        batch.commit_and_wait()?;
        self.checkpoint_len = Some(self.committed_len);
        self.checkpoint_swa_valid = true;
        Ok(())
    }

    /// Atomically rolls back `committed_len`, all 48 SConv states, and paged KV allocations to
    /// the last [`Self::snapshot`], leaving zero ghost SConv residue.
    ///
    /// # Errors
    ///
    /// Returns [`Inkling2Error::InvalidArgs`] when no snapshot exists or subsequent writes wrapped
    /// past the SWA ring slack window (`SWA_RING_SLACK`), or propagates GPU errors.
    pub fn rollback_to_snapshot(&mut self, dev: &B, kernels: &Inkling2Kernels<B>) -> Result<()> {
        let saved_len = self.checkpoint_len.ok_or_else(|| {
            Inkling2Error::InvalidArgs("cannot rollback: no active cache snapshot".to_owned())
        })?;
        if !self.checkpoint_swa_valid {
            self.checkpoint_len = None;
            return Err(Inkling2Error::InvalidArgs(
                "cannot rollback: SWA ring buffer wrapped past snapshot slack".to_owned(),
            ));
        }
        let total_floats = self.total_conv_bytes / 4;
        let mut batch = dev.begin_batch()?;
        kernels.copy_f32(
            &mut batch,
            self.conv_checkpoint.view(),
            self.conv_active.view(),
            total_floats,
        )?;
        batch.commit_and_wait()?;
        self.committed_len = saved_len;
        self.reclaim_pages_above(saved_len)?;
        Ok(())
    }

    /// Resets the cache to empty (`committed_len = 0`, all Full KV pages recycled, all 48 SConv
    /// active/staging/checkpoint states zeroed, snapshot cleared).
    ///
    /// # Errors
    ///
    /// Propagates buffer zeroing errors.
    pub fn reset(&mut self, dev: &B) -> Result<()> {
        self.committed_len = 0;
        self.checkpoint_len = None;
        self.checkpoint_swa_valid = false;
        self.reclaim_pages_above(0)?;
        dev.zero_buffer(&mut self.conv_active)?;
        dev.zero_buffer(&mut self.conv_staging)?;
        dev.zero_buffer(&mut self.conv_checkpoint)?;
        Ok(())
    }

    /// Takes the cached reusable [`ForwardScratch`] or grows/allocates one sized for at least
    /// `(t_len, logit_rows, num_taps)`, eliminating per-token Metal/CUDA buffer creation and
    /// `MTLResidencySet.commit()` churn.
    pub(crate) fn take_or_alloc_scratch(
        &mut self,
        dev: &B,
        tc: &Inkling2TextConfig,
        t_len: usize,
        max_blocks: usize,
        logit_rows: usize,
        num_taps: usize,
    ) -> Result<ForwardScratch<B>> {
        if let Some(existing) = self.scratch.take() {
            if existing.can_serve(t_len, logit_rows, num_taps) {
                return Ok(existing);
            }
            let cap_t = t_len.max(existing.capacity_tokens);
            let cap_l = logit_rows.max(existing.max_logit_rows);
            let cap_taps = num_taps.max(existing.max_taps);
            drop(existing);
            return ForwardScratch::allocate(dev, tc, cap_t, max_blocks, cap_l, cap_taps);
        }
        ForwardScratch::allocate(dev, tc, t_len, max_blocks, logit_rows, num_taps)
    }

    /// Returns a borrowed reusable [`ForwardScratch`] to the cache after a forward call.
    #[inline]
    pub(crate) fn put_scratch(&mut self, scratch: ForwardScratch<B>) {
        self.scratch = Some(scratch);
    }

    /// Total GPU memory footprint currently allocated in bytes (KV + SConv buffers).
    #[must_use]
    pub fn memory_bytes(&self) -> u64 {
        let kv: u64 = self.kv_slots.iter().map(KvSlot::memory_bytes).sum();
        kv + self.conv_active.len_bytes() as u64
            + self.conv_staging.len_bytes() as u64
            + self.conv_checkpoint.len_bytes() as u64
    }

    fn sync_page_table(page_table: &[u32], buf: &mut B::Buffer) -> Result<()> {
        let dst = buf.as_mut_bytes()?;
        for (idx, &phys) in page_table.iter().enumerate() {
            let off = idx * 4;
            if let Some(slot) = dst.get_mut(off..off + 4) {
                slot.copy_from_slice(&phys.to_le_bytes());
            }
        }
        Ok(())
    }
}
