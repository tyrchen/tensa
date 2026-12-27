//! Bounded LRU prefix snapshot cache (`NemotronPrefixCache`) for hybrid Mamba-2 + NoPE Attention
//! states (`clade:RFC-160`, `clade:PLAN-122` Phase 3).
//!
//! Because Mamba-2 recurrent states (`conv_state` + FP32 `ssm_state`) cannot be rolled back to an
//! earlier token position, multi-turn agentic prefix reuse stores atomic full-prefix snapshots
//! (all 23 Mamba states + valid `0..prefix_len` slices of all 6 NoPE KV layers) keyed by
//! `blake3(prefix_tokens)`.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use tensa_core::{Backend, DeviceBuffer};

use crate::{
    cache::{AttnLayerCache, NemotronCache, NemotronKvPrecision},
    error::{NemotronError, Result},
};

/// Default bounded LRU slot count for [`NemotronPrefixCache`].
pub const DEFAULT_PREFIX_CACHE_SLOTS: usize = 4;

/// Telemetry counters for [`NemotronPrefixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    /// Number of snapshot restores that skipped prefill tokens.
    pub hits: u64,
    /// Number of lookups with no matching cached prefix.
    pub misses: u64,
    /// Number of LRU slots evicted due to capacity bounds.
    pub evictions: u64,
    /// Currently resident snapshot count.
    pub slots_used: usize,
    /// Total snapshot payload bytes held in host memory.
    pub bytes_used: u64,
}

#[derive(Debug, Clone)]
enum AttnKvSliceSnapshot {
    Bf16 {
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
    },
    RotQ4 {
        k_packed: Vec<u8>,
        k_meta: Vec<u8>,
        v_packed: Vec<u8>,
        v_meta: Vec<u8>,
    },
}

impl AttnKvSliceSnapshot {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Bf16 { k_bytes, v_bytes } => (k_bytes.len() + v_bytes.len()) as u64,
            Self::RotQ4 {
                k_packed,
                k_meta,
                v_packed,
                v_meta,
            } => (k_packed.len() + k_meta.len() + v_packed.len() + v_meta.len()) as u64,
        }
    }
}

#[derive(Debug, Clone)]
struct PrefixSnapshot {
    key_hash: [u8; 32],
    prefix_tokens: Vec<u32>,
    precision: NemotronKvPrecision,
    mamba_conv: Vec<Vec<u8>>,
    mamba_ssm: Vec<Vec<u8>>,
    attn_kv: Vec<AttnKvSliceSnapshot>,
    bytes: u64,
}

/// Bounded LRU pool of immutable hybrid Mamba-2 + NoPE Attention prefix snapshots.
#[derive(Debug)]
pub struct NemotronPrefixCache {
    max_slots: usize,
    /// Back = most recently used, front = least recently used.
    entries: VecDeque<PrefixSnapshot>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl NemotronPrefixCache {
    /// Creates a new bounded prefix cache (`max_slots == 0` disables caching).
    #[must_use]
    pub fn new(max_slots: usize) -> Self {
        Self {
            max_slots,
            entries: VecDeque::with_capacity(max_slots),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Maximum configured LRU slots.
    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Current number of cached prefix snapshots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no snapshots are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops all cached snapshots immediately.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns current hit/miss/eviction/memory statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        let bytes_used: u64 = self.entries.iter().map(|e| e.bytes).sum();
        PrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            slots_used: self.entries.len(),
            bytes_used,
        }
    }

    /// Atomically captures the committed state of `cache` into an immutable LRU snapshot.
    ///
    /// Returns `Ok(true)` if a new snapshot was stored, or `Ok(false)` if caching is disabled,
    /// `cache` is empty, or an identical prefix snapshot is already cached (in which case its LRU
    /// recency is refreshed).
    ///
    /// # Errors
    ///
    /// Propagates GPU-to-host read errors. On error, existing cache entries remain untouched.
    pub fn capture<B: Backend>(&mut self, dev: &B, cache: &NemotronCache<B>) -> Result<bool> {
        if self.max_slots == 0 || cache.seq_len() == 0 {
            return Ok(false);
        }
        let tokens = cache.committed_tokens();
        if tokens.len() != cache.seq_len() {
            return Err(NemotronError::Poisoned(format!(
                "cache seq_len ({}) != committed_tokens.len() ({})",
                cache.seq_len(),
                tokens.len()
            )));
        }
        let key_hash = hash_tokens(tokens);
        let precision = cache.precision();
        if let Some(pos) = self.entries.iter().position(|e| {
            e.key_hash == key_hash && e.precision == precision && e.prefix_tokens == tokens
        }) {
            if let Some(entry) = self.entries.remove(pos) {
                self.entries.push_back(entry);
            }
            return Ok(false);
        }

        // Read all Mamba-2 states and valid 0..seq_len Attention KV slices before publishing.
        let mut mamba_conv = Vec::with_capacity(cache.mamba_slots().len());
        let mut mamba_ssm = Vec::with_capacity(cache.mamba_slots().len());
        let mut total_bytes = 0u64;

        for slot in cache.mamba_slots() {
            let conv_buf = slot.active_conv_buf();
            let mut conv_bytes = vec![0u8; conv_buf.len_bytes()];
            dev.read_device_bytes_at(conv_buf, 0, &mut conv_bytes)?;
            total_bytes += conv_bytes.len() as u64;
            mamba_conv.push(conv_bytes);

            let mut ssm_bytes = vec![0u8; slot.ssm_state_f32.len_bytes()];
            dev.read_device_bytes_at(&slot.ssm_state_f32, 0, &mut ssm_bytes)?;
            total_bytes += ssm_bytes.len() as u64;
            mamba_ssm.push(ssm_bytes);
        }

        let seq_len = cache.seq_len();
        let n_kv = cache.n_kv_heads();
        let hd = cache.head_dim();
        let mut attn_kv = Vec::with_capacity(cache.attn_slots().len());
        for slot in cache.attn_slots() {
            let snap = match slot {
                AttnLayerCache::Bf16 { k, v } => {
                    let valid_bytes = seq_len * n_kv * hd * 2;
                    let mut k_bytes = vec![0u8; valid_bytes];
                    let mut v_bytes = vec![0u8; valid_bytes];
                    dev.read_device_bytes_at(k, 0, &mut k_bytes)?;
                    dev.read_device_bytes_at(v, 0, &mut v_bytes)?;
                    AttnKvSliceSnapshot::Bf16 { k_bytes, v_bytes }
                }
                AttnLayerCache::RotQ4 {
                    k_packed,
                    k_meta,
                    v_packed,
                    v_meta,
                    group_size,
                } => {
                    let n_grps = hd / *group_size;
                    let pk_bytes = seq_len * n_kv * (hd / 2);
                    let mt_bytes = seq_len * n_kv * n_grps * 4;
                    let mut kp = vec![0u8; pk_bytes];
                    let mut km = vec![0u8; mt_bytes];
                    let mut vp = vec![0u8; pk_bytes];
                    let mut vm = vec![0u8; mt_bytes];
                    dev.read_device_bytes_at(k_packed, 0, &mut kp)?;
                    dev.read_device_bytes_at(k_meta, 0, &mut km)?;
                    dev.read_device_bytes_at(v_packed, 0, &mut vp)?;
                    dev.read_device_bytes_at(v_meta, 0, &mut vm)?;
                    AttnKvSliceSnapshot::RotQ4 {
                        k_packed: kp,
                        k_meta: km,
                        v_packed: vp,
                        v_meta: vm,
                    }
                }
            };
            total_bytes += snap.byte_len();
            attn_kv.push(snap);
        }

        while self.entries.len() >= self.max_slots {
            self.entries.pop_front();
            self.evictions += 1;
        }
        self.entries.push_back(PrefixSnapshot {
            key_hash,
            prefix_tokens: tokens.to_vec(),
            precision,
            mamba_conv,
            mamba_ssm,
            attn_kv,
            bytes: total_bytes,
        });
        Ok(true)
    }

    /// Searches for the longest cached snapshot that is a **strict** prefix of `prompt_tokens`
    /// (`snapshot_len < prompt_tokens.len()`, leaving at least 1 token to evaluate for logits) and
    /// restores it atomically into `cache`.
    ///
    /// Returns the number of restored prefix tokens (`0` on miss).
    ///
    /// # Errors
    ///
    /// Propagates GPU upload errors (and resets `cache` on partial-restore failure so no corrupt
    /// state survives).
    pub fn restore_longest_prefix<B: Backend>(
        &mut self,
        dev: &B,
        prompt_tokens: &[u32],
        cache: &mut NemotronCache<B>,
    ) -> Result<usize> {
        if self.max_slots == 0 || prompt_tokens.len() <= 1 {
            self.misses += 1;
            return Ok(0);
        }
        let precision = cache.precision();
        let best_idx = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.precision == precision
                    && !e.prefix_tokens.is_empty()
                    && e.prefix_tokens.len() < prompt_tokens.len()
                    && e.prefix_tokens.len() <= cache.max_context()
                    && prompt_tokens.starts_with(&e.prefix_tokens)
            })
            .max_by_key(|(_, e)| e.prefix_tokens.len())
            .map(|(i, _)| i);

        let Some(idx) = best_idx else {
            self.misses += 1;
            return Ok(0);
        };

        // Move matched entry to MRU back.
        let Some(entry) = self.entries.remove(idx) else {
            self.misses += 1;
            return Ok(0);
        };
        let restore_res = apply_snapshot_to_cache(dev, &entry, cache);
        let restored_len = entry.prefix_tokens.len();
        self.entries.push_back(entry);

        match restore_res {
            Ok(()) => {
                self.hits += 1;
                Ok(restored_len)
            }
            Err(err) => {
                let _ = cache.reset(dev);
                Err(err)
            }
        }
    }
}

fn apply_snapshot_to_cache<B: Backend>(
    dev: &B,
    snap: &PrefixSnapshot,
    cache: &mut NemotronCache<B>,
) -> Result<()> {
    if snap.mamba_conv.len() != cache.mamba_slots().len()
        || snap.attn_kv.len() != cache.attn_slots().len()
    {
        return Err(NemotronError::InvalidArgument(
            "prefix snapshot slot geometry mismatch".to_owned(),
        ));
    }

    for ((slot, conv_bytes), ssm_bytes) in cache
        .mamba_slots_mut()
        .iter_mut()
        .zip(snap.mamba_conv.iter())
        .zip(snap.mamba_ssm.iter())
    {
        dev.write_device_bytes_at(slot.active_conv_buf_mut(), 0, conv_bytes)?;
        dev.write_device_bytes_at(&mut slot.ssm_state_f32, 0, ssm_bytes)?;
    }

    for (slot, kv_snap) in cache.attn_slots_mut().iter_mut().zip(snap.attn_kv.iter()) {
        match (slot, kv_snap) {
            (AttnLayerCache::Bf16 { k, v }, AttnKvSliceSnapshot::Bf16 { k_bytes, v_bytes }) => {
                dev.write_device_bytes_at(k, 0, k_bytes)?;
                dev.write_device_bytes_at(v, 0, v_bytes)?;
            }
            (
                AttnLayerCache::RotQ4 {
                    k_packed,
                    k_meta,
                    v_packed,
                    v_meta,
                    ..
                },
                AttnKvSliceSnapshot::RotQ4 {
                    k_packed: kp,
                    k_meta: km,
                    v_packed: vp,
                    v_meta: vm,
                },
            ) => {
                dev.write_device_bytes_at(k_packed, 0, kp)?;
                dev.write_device_bytes_at(k_meta, 0, km)?;
                dev.write_device_bytes_at(v_packed, 0, vp)?;
                dev.write_device_bytes_at(v_meta, 0, vm)?;
            }
            _ => {
                return Err(NemotronError::InvalidArgument(
                    "prefix snapshot KV precision mismatch".to_owned(),
                ));
            }
        }
    }

    cache.set_committed_tokens(&snap.prefix_tokens);
    Ok(())
}

/// Computes canonical `blake3` hash over a token sequence.
#[must_use]
pub fn hash_tokens(tokens: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    *h.finalize().as_bytes()
}
