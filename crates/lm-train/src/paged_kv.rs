//! Block-paged physical KV-cache pool with RAII [`BlockLease`] ownership and integrated
//! [`RadixPrefixCache`] eviction (`clade:RFC-172`, `clade:DES-581`).
//!
//! Enforces the strict 3-state block accounting invariant at every operation:
//!
//! `free_blocks + active_blocks + cached_cold_blocks == total_blocks`
//!
//! Physical storage per decoder layer:
//! - `Bf16`: `k_pools[l], v_pools[l]` of shape `[num_blocks, n_kv_heads, 16, head_dim]` (`bf16`).
//! - `Fp8E4M3`: `k_pools[l], v_pools[l]` of shape `[num_blocks, n_kv_heads, 16, head_dim]` (`u8`)
//!   paired with per-token-head FP32 absmax scales `[num_blocks, n_kv_heads, 16]`.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, Mutex, PoisonError},
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceKind, MemoryPolicy, MemoryTelemetry, Placement};
use tensa_ops::PAGED_KV_BLOCK_SIZE;

use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    prefix_cache::{BlockHash, RadixPrefixCache},
};

/// Strongly typed physical KV block identifier (`0..total_blocks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockId(pub u32);

impl BlockId {
    /// Raw `u32` block index for GPU block-table uploads.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    /// Raw `usize` block index.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Physical storage precision for [`PagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvCacheDType {
    /// Native BF16 (2 bytes per element, lossless vs contiguous BF16 KV cache).
    #[default]
    Bf16,
    /// FP8 E4M3FN with per-token-head FP32 absmax scales (~49% KV VRAM reduction).
    Fp8E4M3,
}

impl KvCacheDType {
    /// Domain-separation tag mixed into [`BlockHash::root_seed`].
    #[must_use]
    pub const fn hash_tag(self) -> u8 {
        match self {
            Self::Bf16 => 1,
            Self::Fp8E4M3 => 2,
        }
    }

    /// Bytes per physical block across all `num_hidden_layers` (K + V + optional FP32 scales).
    #[must_use]
    pub const fn bytes_per_block(self, cfg: &CausalLmConfig) -> usize {
        let elems_per_layer = cfg.num_key_value_heads * PAGED_KV_BLOCK_SIZE * cfg.head_dim;
        let kv_bytes_per_layer = match self {
            Self::Bf16 => 2 * elems_per_layer * 2,
            Self::Fp8E4M3 => {
                let scale_bytes = 2 * cfg.num_key_value_heads * PAGED_KV_BLOCK_SIZE * 4;
                2 * elems_per_layer + scale_bytes
            }
        };
        cfg.num_hidden_layers * kv_bytes_per_layer
    }
}

/// Snapshot of [`PagedKvCache`] block accounting and prefix-cache telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PagedKvStats {
    /// Total physical blocks allocated in the GPU pool.
    pub total_blocks: usize,
    /// Unassigned free blocks immediately available.
    pub free_blocks: usize,
    /// Blocks held by one or more live [`BlockLease`]s (`ref_count >= 1`).
    pub active_blocks: usize,
    /// Idle published prefix blocks (`ref_count == 0`) sitting in the cold LRU queue.
    pub cached_cold_blocks: usize,
    /// Total GPU memory occupied by the physical KV pool in bytes.
    pub pool_bytes: usize,
    /// Cumulative prefix block hits.
    pub prefix_hits: u64,
    /// Cumulative prefix block misses.
    pub prefix_misses: u64,
    /// Cumulative cold prefix evictions.
    pub evictions: u64,
}

impl PagedKvStats {
    /// Prefix cache hit ratio in `[0.0, 1.0]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn prefix_hit_rate(&self) -> f64 {
        let denom = self.prefix_hits.saturating_add(self.prefix_misses);
        if denom == 0 {
            0.0
        } else {
            (self.prefix_hits as f64) / (denom as f64)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockSlotState {
    Free,
    Active { ref_count: u32 },
    CachedCold,
}

#[derive(Debug)]
struct BlockPoolCore {
    total_blocks: usize,
    states: Vec<BlockSlotState>,
    free_list: VecDeque<BlockId>,
    active_count: usize,
    radix: RadixPrefixCache,
}

impl BlockPoolCore {
    #[allow(clippy::cast_possible_truncation)]
    fn new(total_blocks: usize, root_seed: BlockHash, enable_prefix_cache: bool) -> Self {
        let mut free_list = VecDeque::with_capacity(total_blocks);
        for id in 0..total_blocks {
            free_list.push_back(BlockId(id as u32));
        }
        Self {
            total_blocks,
            states: vec![BlockSlotState::Free; total_blocks],
            free_list,
            active_count: 0,
            radix: RadixPrefixCache::new(root_seed, enable_prefix_cache),
        }
    }

    fn alloc_raw(&mut self) -> Option<BlockId> {
        if let Some(id) = self.free_list.pop_front() {
            let slot = &mut self.states[id.as_usize()];
            debug_assert_eq!(*slot, BlockSlotState::Free);
            *slot = BlockSlotState::Active { ref_count: 1 };
            self.active_count += 1;
            return Some(id);
        }
        if let Some(id) = self.radix.evict_lru_cold() {
            let slot = &mut self.states[id.as_usize()];
            debug_assert_eq!(*slot, BlockSlotState::CachedCold);
            *slot = BlockSlotState::Active { ref_count: 1 };
            self.active_count += 1;
            return Some(id);
        }
        None
    }

    fn acquire_cached(&mut self, id: BlockId) {
        let slot = &mut self.states[id.as_usize()];
        match *slot {
            BlockSlotState::Active { ref_count } => {
                *slot = BlockSlotState::Active {
                    ref_count: ref_count.saturating_add(1),
                };
            }
            BlockSlotState::CachedCold => {
                let removed = self.radix.promote_from_cold(id);
                debug_assert!(removed);
                *slot = BlockSlotState::Active { ref_count: 1 };
                self.active_count += 1;
            }
            BlockSlotState::Free => {
                debug_assert!(false, "prefix cache referenced a Free block");
            }
        }
    }

    fn release_raw(&mut self, id: BlockId) {
        let slot = &mut self.states[id.as_usize()];
        if let BlockSlotState::Active { ref_count } = *slot {
            if ref_count > 1 {
                *slot = BlockSlotState::Active {
                    ref_count: ref_count - 1,
                };
            } else {
                self.active_count = self.active_count.saturating_sub(1);
                if self.radix.is_published(id) {
                    *slot = BlockSlotState::CachedCold;
                    self.radix.mark_cold(id);
                } else {
                    *slot = BlockSlotState::Free;
                    self.free_list.push_back(id);
                }
            }
        }
    }

    fn verify_invariants(&self) -> Result<()> {
        let free = self.free_list.len();
        let active = self.active_count;
        let cold = self.radix.cold_len();
        if free + active + cold != self.total_blocks {
            return Err(LmTrainError::Config(format!(
                "PagedKvCache block accounting invariant violated: free({free}) + \
                 active({active}) + cached_cold({cold}) != total({})",
                self.total_blocks
            )));
        }
        let mut s_free = 0_usize;
        let mut s_active = 0_usize;
        let mut s_cold = 0_usize;
        for (i, &st) in self.states.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let bid = BlockId(i as u32);
            match st {
                BlockSlotState::Free => {
                    s_free += 1;
                    if self.radix.is_published(bid) {
                        return Err(LmTrainError::Config(format!(
                            "Free block {bid:?} is still published in RadixPrefixCache"
                        )));
                    }
                }
                BlockSlotState::Active { ref_count } => {
                    if ref_count == 0 {
                        return Err(LmTrainError::Config(format!(
                            "Active block {bid:?} has ref_count == 0"
                        )));
                    }
                    s_active += 1;
                }
                BlockSlotState::CachedCold => {
                    s_cold += 1;
                    if !self.radix.is_published(bid) {
                        return Err(LmTrainError::Config(format!(
                            "CachedCold block {bid:?} is missing from RadixPrefixCache"
                        )));
                    }
                }
            }
        }
        if s_free != free || s_active != active || s_cold != cold {
            return Err(LmTrainError::Config(format!(
                "PagedKvCache state table mismatch: states=({s_free},{s_active},{s_cold}) vs \
                 counters=({free},{active},{cold})"
            )));
        }
        self.radix
            .verify_consistency()
            .map_err(LmTrainError::Config)?;
        Ok(())
    }
}

/// RAII lease granting ownership (or shared read-only prefix reference) of one physical KV block.
///
/// Automatically decrements the block's reference count on `Drop`, transitioning to `CachedCold`
/// (if published in [`RadixPrefixCache`]) or returning immediately to `free_list` — eliminating KV
/// block leaks across normal completion, mid-flight cancellation, and error unwinds.
pub struct BlockLease {
    id: BlockId,
    core: Arc<Mutex<BlockPoolCore>>,
}

impl fmt::Debug for BlockLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockLease").field("id", &self.id).finish()
    }
}

impl BlockLease {
    /// Physical block ID owned/referenced by this lease.
    #[must_use]
    pub const fn id(&self) -> BlockId {
        self.id
    }
}

impl Drop for BlockLease {
    fn drop(&mut self) {
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        core.release_raw(self.id);
    }
}

/// Per-layer block-paged GPU KV-cache pool with RAII [`BlockLease`] management and optional
/// [`RadixPrefixCache`] prefix sharing.
pub struct PagedKvCache<B: Backend> {
    kv_dtype: KvCacheDType,
    num_blocks: usize,
    pool_bytes: usize,
    k_pools: Vec<B::Buffer>,
    v_pools: Vec<B::Buffer>,
    k_scales: Option<Vec<B::Buffer>>,
    v_scales: Option<Vec<B::Buffer>>,
    core: Arc<Mutex<BlockPoolCore>>,
}

impl<B: Backend> fmt::Debug for PagedKvCache<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("PagedKvCache")
            .field("kv_dtype", &self.kv_dtype)
            .field("layers", &self.k_pools.len())
            .field("stats", &stats)
            .finish_non_exhaustive()
    }
}

/// Pure memory-budget helper computing recommended physical KV blocks while clamping against both
/// `gpu_memory_utilization` and live [`MemoryPolicy`] safe available headroom so `PagedKvCache`
/// allocation never trips `MemoryPolicy::check_alloc` even at `gpu_memory_utilization =
/// 0.88..0.95`.
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]
pub(crate) fn compute_auto_kv_blocks_for_budget(
    kind: DeviceKind,
    ws_bytes: u64,
    telemetry: Option<MemoryTelemetry>,
    cfg: &CausalLmConfig,
    kv_dtype: KvCacheDType,
    model_memory_bytes: usize,
    scratch_bytes: usize,
    gpu_memory_utilization: f32,
    max_num_seqs: usize,
    max_model_len: usize,
) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    let bytes_per_block = kv_dtype.bytes_per_block(cfg).max(1);
    let max_needed_blocks = max_num_seqs
        .saturating_mul(max_model_len.div_ceil(PAGED_KV_BLOCK_SIZE))
        .max(16);

    if kind == DeviceKind::Cpu {
        return max_needed_blocks.clamp(16, 2048);
    }

    if ws_bytes == 0 && telemetry.is_none() {
        return max_needed_blocks.clamp(16, 1024);
    }

    let util = f64::from(gpu_memory_utilization.clamp(0.05, 0.98));
    let reserved = (model_memory_bytes as u64).saturating_add(scratch_bytes as u64);
    let util_avail = if ws_bytes > 0 {
        let target_bytes = (ws_bytes as f64 * util) as u64;
        target_bytes.saturating_sub(reserved)
    } else {
        u64::MAX
    };

    if let Some(tel) = telemetry {
        let policy = MemoryPolicy::default();
        let live_safe = policy.safe_available_bytes(&tel, 0);
        // Reserve any portion of `model_memory_bytes + scratch_bytes` not yet reflected in
        // `tel.device_allocated_bytes` (e.g., if queried prior to allocating `BatchWorkspace`).
        let unallocated_reserved = reserved.saturating_sub(tel.device_allocated_bytes);
        // Keep explicit runtime headroom below the memory-guard ceiling for cuBLASLt workspaces,
        // CUDA Graph capture pools, and driver allocator alignment.
        let target_runtime_margin = if tel.total_bytes >= 16 * GIB {
            512 * MIB
        } else {
            256 * MIB
        };
        let runtime_margin = target_runtime_margin.min(live_safe / 8);
        let safe_avail = live_safe
            .saturating_sub(unallocated_reserved)
            .saturating_sub(runtime_margin);
        let safe_cap = (safe_avail as usize / bytes_per_block).max(1);
        let avail = util_avail.min(safe_avail) as usize;
        let from_mem = avail / bytes_per_block;
        let min_blocks = 16_usize.min(safe_cap);
        return from_mem.clamp(min_blocks, max_needed_blocks.min(safe_cap));
    }

    let from_mem = (util_avail as usize) / bytes_per_block;
    from_mem.clamp(16, max_needed_blocks)
}

/// Computes the recommended number of physical KV blocks from available GPU working-set memory
/// and live [`MemoryPolicy`] safe headroom.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn compute_auto_kv_blocks<B: Backend>(
    dev: &B,
    cfg: &CausalLmConfig,
    kv_dtype: KvCacheDType,
    model_memory_bytes: usize,
    scratch_bytes: usize,
    gpu_memory_utilization: f32,
    max_num_seqs: usize,
    max_model_len: usize,
) -> usize {
    compute_auto_kv_blocks_for_budget(
        dev.caps().kind,
        dev.recommended_max_working_set_bytes(),
        dev.memory_telemetry(),
        cfg,
        kv_dtype,
        model_memory_bytes,
        scratch_bytes,
        gpu_memory_utilization,
        max_num_seqs,
        max_model_len,
    )
}

impl<B: Backend> PagedKvCache<B> {
    /// Allocates a new physical block-paged KV pool on `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if `num_blocks == 0`, or propagates GPU allocation errors.
    pub fn allocate(
        dev: &B,
        cfg: &CausalLmConfig,
        kv_dtype: KvCacheDType,
        num_blocks: usize,
        model_fingerprint: &[u8],
        enable_prefix_cache: bool,
    ) -> Result<Self> {
        if num_blocks == 0 {
            return Err(LmTrainError::Config(
                "PagedKvCache num_blocks must be >= 1".to_owned(),
            ));
        }
        let n_layers = cfg.num_hidden_layers;
        let elems_per_layer = num_blocks
            .checked_mul(cfg.num_key_value_heads)
            .and_then(|v| v.checked_mul(PAGED_KV_BLOCK_SIZE))
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .ok_or_else(|| {
                LmTrainError::Config("PagedKvCache element count overflow".to_owned())
            })?;

        let mut k_pools = Vec::with_capacity(n_layers);
        let mut v_pools = Vec::with_capacity(n_layers);
        let mut pool_bytes = 0_usize;

        let (k_scales, v_scales) = match kv_dtype {
            KvCacheDType::Bf16 => {
                let layer_bytes = elems_per_layer.checked_mul(2).ok_or_else(|| {
                    LmTrainError::Config("PagedKvCache BF16 byte size overflow".to_owned())
                })?;
                for _ in 0..n_layers {
                    k_pools.push(dev.alloc_buffer(layer_bytes, Placement::Device)?);
                    v_pools.push(dev.alloc_buffer(layer_bytes, Placement::Device)?);
                    pool_bytes = pool_bytes.saturating_add(layer_bytes * 2);
                }
                (None, None)
            }
            KvCacheDType::Fp8E4M3 => {
                let scale_bytes = num_blocks
                    .saturating_mul(cfg.num_key_value_heads)
                    .saturating_mul(PAGED_KV_BLOCK_SIZE)
                    .saturating_mul(4);
                let mut ks = Vec::with_capacity(n_layers);
                let mut vs = Vec::with_capacity(n_layers);
                for _ in 0..n_layers {
                    k_pools.push(dev.alloc_buffer(elems_per_layer, Placement::Device)?);
                    v_pools.push(dev.alloc_buffer(elems_per_layer, Placement::Device)?);
                    ks.push(dev.alloc_buffer(scale_bytes, Placement::Device)?);
                    vs.push(dev.alloc_buffer(scale_bytes, Placement::Device)?);
                    pool_bytes = pool_bytes.saturating_add(elems_per_layer * 2 + scale_bytes * 2);
                }
                (Some(ks), Some(vs))
            }
        };

        let root_seed = BlockHash::root_seed(model_fingerprint, kv_dtype, "");
        let core = Arc::new(Mutex::new(BlockPoolCore::new(
            num_blocks,
            root_seed,
            enable_prefix_cache,
        )));

        Ok(Self {
            kv_dtype,
            num_blocks,
            pool_bytes,
            k_pools,
            v_pools,
            k_scales,
            v_scales,
            core,
        })
    }

    /// Physical KV storage precision (`Bf16` or `Fp8E4M3`).
    #[must_use]
    pub const fn kv_dtype(&self) -> KvCacheDType {
        self.kv_dtype
    }

    /// Total physical blocks in this pool.
    #[must_use]
    pub const fn total_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Number of blocks currently available for allocation (`free + cached_cold`).
    #[must_use]
    pub fn available_blocks(&self) -> usize {
        let core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        core.free_list.len() + core.radix.cold_len()
    }

    /// Per-layer K pool buffer.
    #[must_use]
    pub fn k_pool(&self, layer: usize) -> &B::Buffer {
        &self.k_pools[layer]
    }

    /// Per-layer V pool buffer.
    #[must_use]
    pub fn v_pool(&self, layer: usize) -> &B::Buffer {
        &self.v_pools[layer]
    }

    /// Per-layer FP32 K scale buffer (present iff `kv_dtype == Fp8E4M3`).
    #[must_use]
    pub fn k_scales(&self, layer: usize) -> Option<&B::Buffer> {
        self.k_scales.as_ref().map(|v| &v[layer])
    }

    /// Per-layer FP32 V scale buffer (present iff `kv_dtype == Fp8E4M3`).
    #[must_use]
    pub fn v_scales(&self, layer: usize) -> Option<&B::Buffer> {
        self.v_scales.as_ref().map(|v| &v[layer])
    }

    /// Allocates one exclusive physical KV block wrapped in an RAII [`BlockLease`].
    ///
    /// Returns `None` when every block in the pool is currently `Active` (caller should apply
    /// backpressure instead of OOM-crashing).
    #[must_use]
    pub fn allocate_block(&self) -> Option<BlockLease> {
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        let id = core.alloc_raw()?;
        Some(BlockLease {
            id,
            core: Arc::clone(&self.core),
        })
    }

    /// Matches the longest contiguous prefix of full 16-token blocks in `prompt_tokens` against
    /// [`RadixPrefixCache`], leaving **at least 1 uncached token** so the caller always runs at
    /// least one forward token to obtain first-step logits (`clade:DES-581`).
    ///
    /// Returns `(matched_leases, matched_hashes)` where `matched_leases.len() * 16 <
    /// prompt_tokens.len()`.
    #[must_use]
    pub fn match_prefix(&self, prompt_tokens: &[u32]) -> (Vec<BlockLease>, Vec<BlockHash>) {
        if prompt_tokens.len() <= PAGED_KV_BLOCK_SIZE {
            return (Vec::new(), Vec::new());
        }
        // Leave at least 1 uncached token at the tail of the prompt.
        let max_cached_blocks = (prompt_tokens.len() - 1) / PAGED_KV_BLOCK_SIZE;
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        if !core.radix.is_enabled() {
            return (Vec::new(), Vec::new());
        }
        let mut cur_hash = core.radix.root_seed();
        let mut leases = Vec::with_capacity(max_cached_blocks);
        let mut hashes = Vec::with_capacity(max_cached_blocks);
        for blk_idx in 0..max_cached_blocks {
            let chunk =
                &prompt_tokens[blk_idx * PAGED_KV_BLOCK_SIZE..(blk_idx + 1) * PAGED_KV_BLOCK_SIZE];
            let Some(next_hash) = BlockHash::chain(cur_hash, chunk) else {
                break;
            };
            if let Some(block_id) = core.radix.get(&next_hash) {
                core.radix.record_lookup(true);
                core.acquire_cached(block_id);
                leases.push(BlockLease {
                    id: block_id,
                    core: Arc::clone(&self.core),
                });
                hashes.push(next_hash);
                cur_hash = next_hash;
            } else {
                core.radix.record_lookup(false);
                break;
            }
        }
        (leases, hashes)
    }

    /// Computes the chained [`BlockHash`] for a full 16-token block given its predecessor hash
    /// (or the pool's root seed when `prev_hash` is `None`).
    #[must_use]
    pub fn compute_block_hash(
        &self,
        prev_hash: Option<BlockHash>,
        block_tokens: &[u32],
    ) -> Option<BlockHash> {
        let parent = match prev_hash {
            Some(h) => h,
            None => {
                let core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
                core.radix.root_seed()
            }
        };
        BlockHash::chain(parent, block_tokens)
    }

    /// Publishes an active full 16-token [`BlockLease`] into [`RadixPrefixCache`] under `hash`.
    ///
    /// Returns `true` if registered as the canonical block for `hash`.
    pub fn publish_block(&self, lease: &BlockLease, hash: BlockHash) -> bool {
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        core.radix.publish_active(lease.id(), hash)
    }

    /// Evicts all cold (`ref_count == 0`) cached prefix blocks back to `free_list`.
    pub fn clear_prefix_cache(&self) {
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        let drained = core.radix.drain_all_cold();
        for id in drained {
            core.states[id.as_usize()] = BlockSlotState::Free;
            core.free_list.push_back(id);
        }
    }

    /// Invalidates all cached prefix KV blocks and rotates the cryptographic radix root seed for
    /// a new adapter revision (`adapter_tag`), returning the number of invalidated cold blocks.
    ///
    /// Guarantees `free_blocks == total_blocks && active_blocks == 0 && cached_cold_blocks == 0`
    /// upon return so zero stale KV entries can ever leak across LoRA weight updates.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if any sequence still holds active KV block leases.
    pub fn invalidate_for_revision(
        &self,
        model_fingerprint: &[u8],
        adapter_tag: &str,
    ) -> Result<usize> {
        let mut core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        if core.active_count > 0 {
            return Err(LmTrainError::Config(format!(
                "cannot invalidate PagedKvCache for revision `{adapter_tag}` while {} active KV \
                 blocks are still leased",
                core.active_count
            )));
        }
        let new_root = BlockHash::root_seed(model_fingerprint, self.kv_dtype, adapter_tag);
        let drained = core.radix.reset_root_seed(new_root);
        let invalidated = drained.len();
        for id in drained {
            core.states[id.as_usize()] = BlockSlotState::Free;
            core.free_list.push_back(id);
        }
        core.verify_invariants()?;
        Ok(invalidated)
    }

    /// Returns a consistent snapshot of block accounting and prefix-cache telemetry.
    #[must_use]
    pub fn stats(&self) -> PagedKvStats {
        let core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        PagedKvStats {
            total_blocks: core.total_blocks,
            free_blocks: core.free_list.len(),
            active_blocks: core.active_count,
            cached_cold_blocks: core.radix.cold_len(),
            pool_bytes: self.pool_bytes,
            prefix_hits: core.radix.hits(),
            prefix_misses: core.radix.misses(),
            evictions: core.radix.evictions(),
        }
    }

    /// Verifies the full 3-state accounting invariant (`free + active + cached_cold == total`) and
    /// internal radix consistency.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if any accounting or radix invariant is violated.
    pub fn assert_invariants(&self) -> Result<()> {
        let core = self.core.lock().unwrap_or_else(PoisonError::into_inner);
        core.verify_invariants()
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use tensa_cpu::CpuContext;

    use super::*;
    use crate::config::CausalLmFamily;

    fn tiny_cfg() -> CausalLmConfig {
        CausalLmConfig {
            model_type: "llama".to_owned(),
            family: CausalLmFamily::Llama,
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            max_position_embeddings: 256,
            tie_word_embeddings: true,
            attention_bias: false,
            has_qk_norm: false,
            query_pre_attn_scalar: None,
            final_logit_softcapping: None,
            layer_specs: Vec::new(),
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
        }
    }

    #[test]
    fn test_should_enforce_block_lease_lifecycle_prefix_reuse_and_lru_eviction() {
        let cpu = CpuContext::new();
        let cfg = tiny_cfg();
        let cache = PagedKvCache::allocate(&cpu, &cfg, KvCacheDType::Bf16, 4, b"test-v1", true)
            .expect("kv");
        cache.assert_invariants().expect("init invariants");
        assert_eq!(cache.stats().free_blocks, 4);

        // Allocate 2 blocks, publish block 0 as a shared 16-token prefix, keep block 1 unpublished.
        let b0 = cache.allocate_block().expect("b0");
        let b1 = cache.allocate_block().expect("b1");
        let prompt: Vec<u32> = (10..30).collect(); // 20 tokens -> 1 full cached block (0..16)
        let h0 = cache
            .compute_block_hash(None, &prompt[..16])
            .expect("hash 0");
        assert!(cache.publish_block(&b0, h0));
        cache.assert_invariants().expect("active invariants");
        assert_eq!(cache.stats().active_blocks, 2);
        assert_eq!(cache.stats().free_blocks, 2);

        // Drop both leases: b0 -> CachedCold, b1 -> Free.
        drop(b0);
        drop(b1);
        cache.assert_invariants().expect("post-drop invariants");
        let st = cache.stats();
        assert_eq!(st.free_blocks, 3);
        assert_eq!(st.active_blocks, 0);
        assert_eq!(st.cached_cold_blocks, 1);

        // Prefix hit promotes b0 back from CachedCold -> Active!
        let (matched, hashes) = cache.match_prefix(&prompt);
        assert_eq!(matched.len(), 1);
        assert_eq!(hashes, vec![h0]);
        assert_eq!(cache.stats().active_blocks, 1);
        assert_eq!(cache.stats().cached_cold_blocks, 0);
        assert_eq!(cache.stats().prefix_hits, 1);
        cache.assert_invariants().expect("hit invariants");

        // Exact 16-token prompt MUST leave at least 1 uncached token (so 0 blocks matched).
        let (exact_16, _) = cache.match_prefix(&prompt[..16]);
        assert!(exact_16.is_empty());

        // Drop matched lease so b0 becomes cold again, then allocate all 4 blocks -> forces LRU
        // eviction!
        drop(matched);
        let l1 = cache.allocate_block().expect("l1");
        let l2 = cache.allocate_block().expect("l2");
        let l3 = cache.allocate_block().expect("l3");
        let l4 = cache.allocate_block().expect("l4 (evicts cold b0)");
        assert!(
            cache.allocate_block().is_none(),
            "OOM backpressure returns None"
        );
        let st2 = cache.stats();
        assert_eq!(st2.active_blocks, 4);
        assert_eq!(st2.free_blocks, 0);
        assert_eq!(st2.cached_cold_blocks, 0);
        assert_eq!(st2.evictions, 1);
        cache.assert_invariants().expect("full invariants");

        drop((l1, l2, l3, l4));
        cache.assert_invariants().expect("reclaimed invariants");
        assert_eq!(cache.stats().free_blocks, 4);
    }

    #[test]
    fn test_should_clamp_auto_kv_blocks_within_memory_guard_headroom_at_high_utilization() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Qwen3-1.7B geometry on a 39.49 GiB A100-SXM4-40GB.
        let qwen3_1_7b = CausalLmConfig {
            model_type: "qwen3".to_owned(),
            family: CausalLmFamily::Qwen3,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            max_position_embeddings: 40_960,
            tie_word_embeddings: true,
            attention_bias: false,
            has_qk_norm: true,
            query_pre_attn_scalar: None,
            final_logit_softcapping: None,
            layer_specs: Vec::new(),
            bos_token_id: Some(151_643),
            eos_token_ids: vec![151_645],
        };
        let total = 39_490 * 1024 * 1024_u64; // ~38.56 GiB / ~39.49 GB A100
        let model_bytes = (3_400 * 1024 * 1024_u64) as usize;
        let fused_and_ws_bytes = (3_200 * 1024 * 1024_u64) as usize;
        let cuda_ctx_bytes = 1_200 * 1024 * 1024_u64;
        let allocated_now = (model_bytes + fused_and_ws_bytes) as u64;
        let avail_now = total - allocated_now - cuda_ctx_bytes;
        let tel = MemoryTelemetry {
            total_bytes: total,
            available_bytes: avail_now,
            wired_bytes: 0,
            wired_limit_bytes: 0,
            device_allocated_bytes: allocated_now,
            recommended_working_set_bytes: total,
            pressure: tensa_core::MemoryPressure::Normal,
            unified_memory: false,
        };
        let policy = MemoryPolicy::default();
        let safe_now = policy.safe_available_bytes(&tel, 0);
        let bpb_bf16 = KvCacheDType::Bf16.bytes_per_block(&qwen3_1_7b) as u64;

        // Both default 0.88 and aggressive 0.95 must stay strictly below `safe_now` with >= 512 MiB
        // runtime headroom left for cuBLASLt / CUDA Graph capture!
        for util in [0.88_f32, 0.95_f32] {
            let blocks = compute_auto_kv_blocks_for_budget(
                DeviceKind::Cuda,
                total,
                Some(tel),
                &qwen3_1_7b,
                KvCacheDType::Bf16,
                model_bytes,
                fused_and_ws_bytes,
                util,
                256,
                8192,
            );
            let pool_bytes = (blocks as u64) * bpb_bf16;
            assert!(
                pool_bytes + 512 * 1024 * 1024 <= safe_now,
                "util={util}: pool_bytes ({pool_bytes}) + 512 MiB exceeded safe_now ({safe_now})"
            );
            assert!(
                blocks >= 10_000,
                "util={util}: expected generous KV pool on 40 GiB A100, got {blocks} blocks"
            );
        }

        // Pre-workspace query (when `BatchWorkspace` ~0.52 GiB is NOT yet reflected in
        // `device_allocated_bytes`) must ALSO reserve `scratch_bytes` + runtime headroom!
        let ws_unalloc = (520 * 1024 * 1024_u64) as usize;
        let pre_ws_tel = MemoryTelemetry {
            available_bytes: total - (model_bytes as u64) - cuda_ctx_bytes,
            device_allocated_bytes: model_bytes as u64,
            ..tel
        };
        let safe_pre_ws = policy.safe_available_bytes(&pre_ws_tel, 0);
        let blocks_pre = compute_auto_kv_blocks_for_budget(
            DeviceKind::Cuda,
            total,
            Some(pre_ws_tel),
            &qwen3_1_7b,
            KvCacheDType::Bf16,
            model_bytes,
            ws_unalloc,
            0.95,
            256,
            8192,
        );
        let pool_pre = (blocks_pre as u64) * bpb_bf16;
        assert!(
            pool_pre + (ws_unalloc as u64) + 512 * 1024 * 1024 <= safe_pre_ws,
            "pre-workspace query must leave full BatchWorkspace + 512 MiB headroom"
        );

        // Lower utilization (0.50) must still honor the smaller utilization budget.
        let blocks_50 = compute_auto_kv_blocks_for_budget(
            DeviceKind::Cuda,
            total,
            Some(tel),
            &qwen3_1_7b,
            KvCacheDType::Bf16,
            model_bytes,
            fused_and_ws_bytes,
            0.50,
            256,
            8192,
        );
        let blocks_88 = compute_auto_kv_blocks_for_budget(
            DeviceKind::Cuda,
            total,
            Some(tel),
            &qwen3_1_7b,
            KvCacheDType::Bf16,
            model_bytes,
            fused_and_ws_bytes,
            0.88,
            256,
            8192,
        );
        assert!(blocks_50 < blocks_88);
        assert!((blocks_50 as u64) * bpb_bf16 <= (total / 2) - (model_bytes as u64) + GIB);
    }
}
