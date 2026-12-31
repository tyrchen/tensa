//! Cryptographic BLAKE3-128 chained block-hash Radix Prefix Cache (`clade:RFC-172`,
//! `clade:DES-581`).
//!
//! Indexes full 16-token KV blocks using domain-separated chained BLAKE3-128 digests:
//! - Root seed: `H_0 = BLAKE3("tensa.radix_kv.v1" || model_fingerprint || kv_dtype || adapter_tag)`
//! - Block `k`: `H_{k+1} = BLAKE3(H_k || tokens[16*k..16*k+16].le_bytes())[..16]`
//!
//! Only cold blocks (`ref_count == 0`) reside in the LRU eviction queue, guaranteeing that blocks
//! referenced by active sequences are never evicted while idle shared-prefix blocks remain
//! instantly reusable across prompts.
#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};

use tensa_ops::PAGED_KV_BLOCK_SIZE;

use crate::paged_kv::{BlockId, KvCacheDType};

const RADIX_DOMAIN_SEP: &[u8] = b"tensa.radix_kv.v1";

/// 128-bit cryptographic chained block digest (`BLAKE3` truncated to 16 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash([u8; 16]);

impl BlockHash {
    /// Computes the root seed `H_0` binding all subsequent block hashes to a specific model
    /// geometry/revision, KV precision, and optional adapter tag.
    #[must_use]
    pub fn root_seed(model_fingerprint: &[u8], kv_dtype: KvCacheDType, adapter_tag: &str) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(RADIX_DOMAIN_SEP);
        h.update(&(model_fingerprint.len() as u64).to_le_bytes());
        h.update(model_fingerprint);
        h.update(&[kv_dtype.hash_tag()]);
        h.update(&(adapter_tag.len() as u64).to_le_bytes());
        h.update(adapter_tag.as_bytes());
        let out = h.finalize();
        let mut bytes = [0_u8; 16];
        bytes.copy_from_slice(&out.as_bytes()[..16]);
        Self(bytes)
    }

    /// Computes the next chained block hash `H_{k+1} = BLAKE3(parent || tokens[0..16])`.
    ///
    /// Returns `None` if `block_tokens.len() != PAGED_KV_BLOCK_SIZE`.
    #[must_use]
    pub fn chain(parent: Self, block_tokens: &[u32]) -> Option<Self> {
        if block_tokens.len() != PAGED_KV_BLOCK_SIZE {
            return None;
        }
        let mut h = blake3::Hasher::new();
        h.update(&parent.0);
        for &tok in block_tokens {
            h.update(&tok.to_le_bytes());
        }
        let out = h.finalize();
        let mut bytes = [0_u8; 16];
        bytes.copy_from_slice(&out.as_bytes()[..16]);
        Some(Self(bytes))
    }

    /// Computes chained hashes for every complete [`PAGED_KV_BLOCK_SIZE`]-token chunk in `tokens`.
    #[must_use]
    pub fn chain_all_full_blocks(root: Self, tokens: &[u32]) -> Vec<Self> {
        let n_full = tokens.len() / PAGED_KV_BLOCK_SIZE;
        let mut hashes = Vec::with_capacity(n_full);
        let mut cur = root;
        for blk in 0..n_full {
            let chunk = &tokens[blk * PAGED_KV_BLOCK_SIZE..(blk + 1) * PAGED_KV_BLOCK_SIZE];
            if let Some(next) = Self::chain(cur, chunk) {
                hashes.push(next);
                cur = next;
            }
        }
        hashes
    }

    /// Raw 16-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

/// Pure index + cold-LRU eviction state backing [`crate::PagedKvCache`]'s prefix reuse.
///
/// Tracks:
/// - `hash_to_block`: canonical mapping `BlockHash -> BlockId` for every published full block
///   (whether currently `Active` or `CachedCold`).
/// - `block_to_hash`: reverse mapping so eviction or invalidation is `O(1)`.
/// - `cold_lru`: FIFO/LRU queue of `CachedCold` blocks (`ref_count == 0`) eligible for eviction
///   under VRAM pressure.
#[derive(Debug)]
pub struct RadixPrefixCache {
    root_seed: BlockHash,
    enabled: bool,
    hash_to_block: HashMap<BlockHash, BlockId>,
    block_to_hash: HashMap<BlockId, BlockHash>,
    cold_lru: VecDeque<BlockId>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl RadixPrefixCache {
    /// Creates a new empty prefix cache bound to `root_seed`.
    #[must_use]
    pub fn new(root_seed: BlockHash, enabled: bool) -> Self {
        Self {
            root_seed,
            enabled,
            hash_to_block: HashMap::new(),
            block_to_hash: HashMap::new(),
            cold_lru: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Root BLAKE3 seed for this cache.
    #[must_use]
    pub const fn root_seed(&self) -> BlockHash {
        self.root_seed
    }

    /// Whether prefix caching is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Number of cold (`ref_count == 0`) cached blocks currently sitting in the eviction queue.
    #[must_use]
    pub fn cold_len(&self) -> usize {
        self.cold_lru.len()
    }

    /// Total number of published blocks (active + cold) indexed in the radix map.
    #[must_use]
    pub fn indexed_len(&self) -> usize {
        self.hash_to_block.len()
    }

    /// Cumulative prefix block hits.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative prefix block misses.
    #[must_use]
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Cumulative cold block evictions.
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Prefix cache hit ratio in `[0.0, 1.0]` (`0.0` when no lookups have occurred).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }

    /// Looks up a single chained block hash. Returns the canonical [`BlockId`] if cached.
    #[must_use]
    pub fn get(&self, hash: &BlockHash) -> Option<BlockId> {
        if !self.enabled {
            return None;
        }
        self.hash_to_block.get(hash).copied()
    }

    /// Returns whether `block` is currently published in the radix index.
    #[must_use]
    pub fn is_published(&self, block: BlockId) -> bool {
        self.block_to_hash.contains_key(&block)
    }

    /// Records a cache hit or miss for telemetry.
    pub(crate) fn record_lookup(&mut self, hit: bool) {
        if hit {
            self.hits = self.hits.saturating_add(1);
        } else {
            self.misses = self.misses.saturating_add(1);
        }
    }

    /// Publishes an active block under `hash`.
    ///
    /// Returns `true` if `block` became the canonical entry for `hash`, or `false` if caching is
    /// disabled, `hash` was already registered by another block, or `block` is already published.
    pub(crate) fn publish_active(&mut self, block: BlockId, hash: BlockHash) -> bool {
        if !self.enabled {
            return false;
        }
        if self.hash_to_block.contains_key(&hash) || self.block_to_hash.contains_key(&block) {
            return false;
        }
        self.hash_to_block.insert(hash, block);
        self.block_to_hash.insert(block, hash);
        true
    }

    /// Marks a published block whose `ref_count` just reached `0` as `CachedCold` (back of LRU).
    pub(crate) fn mark_cold(&mut self, block: BlockId) {
        if self.block_to_hash.contains_key(&block) {
            self.cold_lru.push_back(block);
        }
    }

    /// Promotes a `CachedCold` block back to `Active` on a prefix hit, removing it from `cold_lru`.
    ///
    /// Returns `true` if the block was removed from `cold_lru`.
    pub(crate) fn promote_from_cold(&mut self, block: BlockId) -> bool {
        if let Some(pos) = self.cold_lru.iter().position(|&b| b == block) {
            self.cold_lru.remove(pos);
            true
        } else {
            false
        }
    }

    /// Evicts the least-recently-used cold (`ref_count == 0`) block, removing it from the radix
    /// maps and returning its [`BlockId`] for immediate reuse.
    pub(crate) fn evict_lru_cold(&mut self) -> Option<BlockId> {
        let block = self.cold_lru.pop_front()?;
        if let Some(hash) = self.block_to_hash.remove(&block) {
            self.hash_to_block.remove(&hash);
        }
        self.evictions = self.evictions.saturating_add(1);
        Some(block)
    }

    /// Clears all cold blocks, returning their [`BlockId`]s to be recycled into the free list.
    pub(crate) fn drain_all_cold(&mut self) -> Vec<BlockId> {
        let mut drained = Vec::with_capacity(self.cold_lru.len());
        while let Some(block) = self.cold_lru.pop_front() {
            if let Some(hash) = self.block_to_hash.remove(&block) {
                self.hash_to_block.remove(&hash);
            }
            drained.push(block);
        }
        drained
    }

    /// Rotates the cryptographic root seed (e.g. after a LoRA adapter revision bump) and drains
    /// all cached cold blocks so zero stale prefix KV entries can survive across weight updates.
    pub(crate) fn reset_root_seed(&mut self, new_root_seed: BlockHash) -> Vec<BlockId> {
        let drained = self.drain_all_cold();
        self.hash_to_block.clear();
        self.block_to_hash.clear();
        self.root_seed = new_root_seed;
        drained
    }

    /// Verifies internal radix consistency: `hash_to_block` and `block_to_hash` are exact
    /// bijections and every `cold_lru` entry is unique and present in `block_to_hash`.
    pub(crate) fn verify_consistency(&self) -> Result<(), String> {
        if self.hash_to_block.len() != self.block_to_hash.len() {
            return Err(format!(
                "radix map asymmetry: hash_to_block={} != block_to_hash={}",
                self.hash_to_block.len(),
                self.block_to_hash.len()
            ));
        }
        for (h, &b) in &self.hash_to_block {
            if self.block_to_hash.get(&b) != Some(h) {
                return Err(format!("radix reverse lookup mismatch for block {b:?}"));
            }
        }
        let mut seen = std::collections::HashSet::with_capacity(self.cold_lru.len());
        for &b in &self.cold_lru {
            if !self.block_to_hash.contains_key(&b) {
                return Err(format!("cold LRU contains unpublished block {b:?}"));
            }
            if !seen.insert(b) {
                return Err(format!("duplicate block {b:?} in cold LRU"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_chain_blake3_block_hashes_deterministically_and_isolate_seeds() {
        let root_a = BlockHash::root_seed(b"model-a", KvCacheDType::Bf16, "");
        let root_b = BlockHash::root_seed(b"model-a", KvCacheDType::Fp8E4M3, "");
        let root_c = BlockHash::root_seed(b"model-b", KvCacheDType::Bf16, "");
        assert_ne!(root_a, root_b);
        assert_ne!(root_a, root_c);

        let toks: Vec<u32> = (0..35).collect();
        let h_a = BlockHash::chain_all_full_blocks(root_a, &toks);
        let h_b = BlockHash::chain_all_full_blocks(root_b, &toks);
        assert_eq!(h_a.len(), 2);
        assert_eq!(h_b.len(), 2);
        assert_ne!(h_a[0], h_b[0]);
        assert_ne!(h_a[0], h_a[1]);

        // Changing token 0 must change BOTH block 0 and chained block 1!
        let mut toks_mut = toks;
        toks_mut[0] = 999;
        let h_mut = BlockHash::chain_all_full_blocks(root_a, &toks_mut);
        assert_ne!(h_a[0], h_mut[0]);
        assert_ne!(h_a[1], h_mut[1]);
    }
}
