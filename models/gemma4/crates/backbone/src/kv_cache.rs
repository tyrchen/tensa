//! Persistent causal KV cache with zero-copy ring buffers for sliding-window layers and
//! O(1) rollback / recompute detection (`clade:DES-479`, `clade:RFC-137#s10`).

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};

use crate::{
    config::{Gemma4TextConfig, LayerAttentionType},
    error::{Gemma4Error, Result},
    kernels::{Gemma4Backend, Gemma4Kernels},
};

/// Logical identity of one cached sequence position (used for multi-turn prefix reuse and
/// `truncate` validation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheToken {
    /// Standard text vocabulary token ID.
    Text(u32),
    /// One soft token belonging to an image with content hash `digest_lo` and offset `patch_idx`.
    ImageSoft {
        /// First 64 bits of the image BLAKE3 digest.
        digest_lo: u64,
        /// Soft-token index within that image.
        patch_idx: u32,
    },
    /// External embedding token (e.g. audio soft token from `clade:RFC-137`).
    External(u64),
}

/// Result of [`KvCache::truncate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncateOutcome {
    /// Rollback succeeded in O(1) — all sliding and full layers retain every KV row needed to
    /// continue decoding from `new_len`.
    Truncated,
    /// One or more sliding-window layers already overwrote ring slots needed at `new_len`
    /// (`seq_len` had advanced past `sliding_window`). The cache has been reset to `from_pos`
    /// (`0`) and the caller must re-prefill from its authoritative token/embedding log.
    NeedsRecompute {
        /// Safe position to re-prefill from (`0` when sliding history was overwritten).
        from_pos: usize,
    },
}

/// Persistent GPU KV cache for layers `0..first_kv_shared_layer()`.
///
/// - **Sliding-attention layers**: fixed `[sliding_window + PREFILL_CHUNK_SIZE, kv_heads *
///   head_dim]` BF16 ring buffer. The extra `PREFILL_CHUNK_SIZE` headroom guarantees that writing
///   an entire prefill chunk into `k_cache[pos % ring_capacity]` before running `causal_ring_sdpa`
///   can never overwrite any historical key within `sliding_window` read by any query in the same
///   chunk.
/// - **Full-attention layers**: linear `[full_capacity, kv_heads * head_dim]` BF16 buffer that
///   grows geometrically when `seq_len` exceeds `full_capacity`, capped at `max_seq_len`.
pub struct KvCache<B: Backend> {
    pub(crate) k: Vec<B::Buffer>,
    pub(crate) v: Vec<B::Buffer>,
    pub(crate) layer_types: Vec<LayerAttentionType>,
    pub(crate) layer_widths: Vec<usize>,
    pub(crate) sliding_window: usize,
    pub(crate) ring_capacity: usize,
    pub(crate) has_sliding: bool,
    pub(crate) full_capacity: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) seq_len: usize,
    pub(crate) tokens: Vec<CacheToken>,
}

impl<B: Backend> std::fmt::Debug for KvCache<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCache")
            .field("cached_layers", &self.k.len())
            .field("sliding_window", &self.sliding_window)
            .field("ring_capacity", &self.ring_capacity)
            .field("full_capacity", &self.full_capacity)
            .field("max_seq_len", &self.max_seq_len)
            .field("seq_len", &self.seq_len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> KvCache<B> {
    /// Allocates a new empty KV cache for `tc` with initial full-attention capacity `init_full_cap`
    /// (clamped to `1..=max_seq_len`) and hard ceiling `max_seq_len`.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error`] on invalid bounds or GPU allocation failure.
    pub fn allocate(
        dev: &B,
        tc: &Gemma4TextConfig,
        init_full_cap: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        if max_seq_len == 0 {
            return Err(Gemma4Error::InvalidRequest(
                "KvCache max_seq_len must be positive".to_owned(),
            ));
        }
        let first_shared = tc.first_kv_shared_layer();
        let sliding_window = tc.effective_sliding_window();
        let ring_capacity = sliding_window.saturating_add(crate::backbone::PREFILL_CHUNK_SIZE);
        let full_capacity = init_full_cap.max(64).min(max_seq_len);

        let mut k = Vec::with_capacity(first_shared);
        let mut v = Vec::with_capacity(first_shared);
        let mut layer_types = Vec::with_capacity(first_shared);
        let mut layer_widths = Vec::with_capacity(first_shared);
        let mut has_sliding = false;

        for l in 0..first_shared {
            let attn_type = tc.layer_types[l];
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let width = kvh.saturating_mul(hd);
            let rows = match attn_type {
                LayerAttentionType::SlidingAttention => {
                    has_sliding = true;
                    ring_capacity
                }
                LayerAttentionType::FullAttention => full_capacity,
            };
            let bytes = rows
                .checked_mul(width)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| Gemma4Error::InvalidRequest("KV cache byte size overflow".into()))?
                .max(64);
            k.push(dev.alloc_buffer(bytes, Placement::Device)?);
            v.push(dev.alloc_buffer(bytes, Placement::Device)?);
            layer_types.push(attn_type);
            layer_widths.push(width);
        }

        Ok(Self {
            k,
            v,
            layer_types,
            layer_widths,
            sliding_window,
            ring_capacity,
            has_sliding,
            full_capacity,
            max_seq_len,
            seq_len: 0,
            tokens: Vec::with_capacity(full_capacity),
        })
    }

    /// Current logical sequence length stored in this cache.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Current allocated capacity for full-attention layers.
    #[must_use]
    pub const fn full_capacity(&self) -> usize {
        self.full_capacity
    }

    /// Maximum sequence length permitted by this cache.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Appends one committed token to logical history (used by pipelined async decode).
    pub fn commit_single_token(&mut self, token: CacheToken) {
        self.tokens.push(token);
        self.seq_len += 1;
    }

    /// Effective sliding window size of sliding-attention layers.
    #[must_use]
    pub const fn sliding_window(&self) -> usize {
        self.sliding_window
    }

    /// Physical ring buffer row capacity for sliding-attention layers
    /// (`sliding_window + PREFILL_CHUNK_SIZE`).
    #[must_use]
    pub const fn ring_capacity(&self) -> usize {
        self.ring_capacity
    }

    /// Logical token history stored in this cache (`len() == seq_len()`).
    #[must_use]
    pub fn cached_tokens(&self) -> &[CacheToken] {
        &self.tokens
    }

    /// Total GPU VRAM currently allocated by this cache in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.k
            .iter()
            .chain(self.v.iter())
            .map(DeviceBuffer::len_bytes)
            .sum()
    }

    /// Computes the longest common prefix length between this cache and `incoming`.
    #[must_use]
    pub fn common_prefix_len(&self, incoming: &[CacheToken]) -> usize {
        self.tokens
            .iter()
            .zip(incoming.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Resets logical sequence length to `0` while keeping GPU buffers allocated for reuse.
    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.tokens.clear();
    }

    /// Truncates the cache back to logical length `new_len`.
    ///
    /// - If `new_len >= self.seq_len`: no-op (`Truncated`).
    /// - If no sliding layer exists, or every sliding-window row needed at `new_len` is still
    ///   intact in the ring buffer (`self.seq_len <= self.sliding_window` OR
    ///   `new_len.saturating_sub(self.sliding_window) >= self.seq_len - self.sliding_window` —
    ///   which holds whenever `new_len == self.seq_len` or `self.seq_len <= self.sliding_window`),
    ///   truncates in O(1) (`Truncated`).
    /// - Otherwise, the ring buffer already overwrote at least one row within
    ///   `[new_len.saturating_sub(sliding_window) .. new_len)`. Resets `seq_len = 0` and returns
    ///   [`TruncateOutcome::NeedsRecompute`] so callers never read stale ring slots.
    pub fn truncate(&mut self, new_len: usize) -> TruncateOutcome {
        if new_len >= self.seq_len {
            return TruncateOutcome::Truncated;
        }
        if new_len == 0 {
            self.clear();
            return TruncateOutcome::Truncated;
        }
        if self.has_sliding && self.seq_len > self.ring_capacity {
            // The ring currently holds absolute positions `[oldest_in_ring .. self.seq_len)`.
            // Continuing from `new_len` requires `[needed_oldest .. new_len)` to be intact.
            let oldest_in_ring = self.seq_len - self.ring_capacity;
            let needed_oldest = new_len.saturating_sub(self.sliding_window);
            if needed_oldest < oldest_in_ring {
                self.clear();
                return TruncateOutcome::NeedsRecompute { from_pos: 0 };
            }
        }
        self.seq_len = new_len;
        self.tokens.truncate(new_len);
        TruncateOutcome::Truncated
    }

    /// Ensures full-attention layers can hold at least `needed_len` rows, growing geometrically
    /// while preserving existing `0..self.seq_len` rows. Sliding-attention ring buffers are
    /// untouched.
    ///
    /// # Errors
    ///
    /// Returns [`Gemma4Error::InvalidRequest`] if `needed_len > self.max_seq_len`, or propagates
    /// GPU errors.
    pub(crate) fn ensure_full_capacity(
        &mut self,
        dev: &B,
        kernels: &Gemma4Kernels<B>,
        needed_len: usize,
    ) -> Result<()>
    where
        B: Gemma4Backend,
    {
        if needed_len > self.max_seq_len {
            return Err(Gemma4Error::InvalidRequest(format!(
                "sequence length {needed_len} exceeds KV cache limit {}",
                self.max_seq_len
            )));
        }
        if needed_len <= self.full_capacity {
            return Ok(());
        }
        let next_cap = needed_len
            .next_power_of_two()
            .max(self.full_capacity.saturating_mul(2))
            .min(self.max_seq_len);

        let mut batch = if self.seq_len > 0 {
            Some(dev.begin_batch()?)
        } else {
            None
        };
        // Keep replaced buffers alive until after `commit_and_wait()` so uncommitted
        // `scatter_rows` commands never read freed/unresident GPU memory (Metal 4 & CUDA).
        let mut old_keepalive = Vec::new();

        for l in 0..self.k.len() {
            if self.layer_types[l] != LayerAttentionType::FullAttention {
                continue;
            }
            let width = self.layer_widths[l];
            let new_bytes = next_cap
                .checked_mul(width)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| Gemma4Error::InvalidRequest("KV growth size overflow".into()))?
                .max(64);
            let new_k = dev.alloc_buffer(new_bytes, Placement::Device)?;
            let new_v = dev.alloc_buffer(new_bytes, Placement::Device)?;
            if let Some(b) = batch.as_mut() {
                let copy_bytes = self.seq_len.saturating_mul(width).saturating_mul(2).max(64);
                kernels.scatter_rows(
                    b,
                    self.k[l].slice(0, copy_bytes)?,
                    new_k.view(),
                    self.seq_len as u32,
                    width as u32,
                    0,
                )?;
                kernels.scatter_rows(
                    b,
                    self.v[l].slice(0, copy_bytes)?,
                    new_v.view(),
                    self.seq_len as u32,
                    width as u32,
                    0,
                )?;
            }
            let old_k = std::mem::replace(&mut self.k[l], new_k);
            let old_v = std::mem::replace(&mut self.v[l], new_v);
            old_keepalive.push(old_k);
            old_keepalive.push(old_v);
        }
        if let Some(b) = batch {
            b.commit_and_wait()?;
        }
        drop(old_keepalive);
        self.full_capacity = next_cap;
        Ok(())
    }

    pub(crate) fn commit_tokens(&mut self, appended: &[CacheToken]) {
        self.tokens.extend_from_slice(appended);
        self.seq_len = self.tokens.len();
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    /// Pure-logic mirror of [`KvCache::truncate`] sliding-window validity check.
    fn sliding_truncate_safe(
        seq_len: usize,
        new_len: usize,
        window: usize,
        ring_capacity: usize,
    ) -> bool {
        if new_len >= seq_len || new_len == 0 || seq_len <= ring_capacity {
            return true;
        }
        let oldest_in_ring = seq_len - ring_capacity;
        let needed_oldest = new_len.saturating_sub(window);
        needed_oldest >= oldest_in_ring
    }

    #[test]
    fn test_should_allow_o1_truncate_before_ring_wrap_and_flag_recompute_after_wrap() {
        // With window = 512, chunk = 512 => ring_capacity = 1024:
        // Before ring wrap (seq_len <= 1024): any truncate is safe.
        assert!(sliding_truncate_safe(512, 100, 512, 1024));
        assert!(sliding_truncate_safe(1024, 1, 512, 1024));
        // After ring wrap (seq_len = 1200 => ring holds [176..1200)):
        // Truncating to 800 needs [288..800), still intact in [176..1200) -> safe!
        assert!(sliding_truncate_safe(1200, 800, 512, 1024));
        // Truncating to 600 needs [88..600), but 88..176 were overwritten -> NeedsRecompute!
        assert!(!sliding_truncate_safe(1200, 600, 512, 1024));
        // Truncating to 0 always clears cleanly.
        assert!(sliding_truncate_safe(1200, 0, 512, 1024));
        // 12B/31B window = 1024, ring_capacity = 1536:
        assert!(sliding_truncate_safe(1500, 200, 1024, 1536));
        assert!(!sliding_truncate_safe(1700, 1100, 1024, 1536));
    }

    proptest! {
        #[test]
        fn prop_sliding_truncate_never_exposes_overwritten_ring_slot(
            window in prop::sample::select(vec![16_usize, 512, 1024]),
            chunk in prop::sample::select(vec![16_usize, 512]),
            seq_len in 1_usize..4096,
            new_len in 0_usize..4096,
        ) {
            let ring_capacity = window + chunk;
            let new_len = new_len.min(seq_len);
            if sliding_truncate_safe(seq_len, new_len, window, ring_capacity) && new_len > 0 {
                // Every position required at `new_len` must still hold its original value in the ring.
                let needed_start = new_len.saturating_sub(window);
                let ring_oldest = seq_len.saturating_sub(ring_capacity);
                prop_assert!(needed_start >= ring_oldest);
            }
        }
    }
}
