//! Automatic L3 NVMe PrefixCache tier (`clade:DES-478` V5-P2).
//!
//! When GPU L1 `PrefixCache` evicts an unpinned context (`>= MIN_L3_SPILL_TOKENS`) under memory
//! pressure, this module spills it to NVMe under a content-addressed `l3_<blake3>` snapshot name
//! bounded by a strict disk-byte LRU quota (`TENSA_PREFIX_DISK_MIB`, default `4096 MiB`, `0`
//! disables). On subsequent requests whose longest prefix exceeds any L1 GPU match, the tier
//! transparently reloads the cached state from NVMe, eliminating multi-second cold re-prefill
//! across multi-agent session rotations.
#![forbid(unsafe_code)]

use std::{collections::VecDeque, time::Instant};

/// Default L3 NVMe prefix cache disk quota (`4 GiB`; override via `TENSA_PREFIX_DISK_MIB`, `0`
/// disables).
pub const DEFAULT_PREFIX_DISK_MIB: u64 = 4_096;

/// Minimum token count eligible for automatic L3 NVMe spill (short prompts are cheaper to
/// re-prefill in a single forward pass than to round-trip through disk).
pub const MIN_L3_SPILL_TOKENS: usize = 256;

/// Parses `TENSA_PREFIX_DISK_MIB` into a byte budget (`0` disables L3 spilling).
#[must_use]
pub fn prefix_disk_budget_bytes_from_env() -> u64 {
    let mib = std::env::var("TENSA_PREFIX_DISK_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PREFIX_DISK_MIB);
    mib.saturating_mul(1024 * 1024)
}

/// Computes a deterministic, snapshot-allowlist-safe `l3_<24-hex>` content key from `token_ids`.
#[must_use]
pub fn l3_snapshot_name(token_ids: &[u32]) -> String {
    let mut hasher = blake3::Hasher::new();
    for &tok in token_ids {
        hasher.update(&tok.to_le_bytes());
    }
    let hex = hasher.finalize().to_hex();
    format!("l3_{}", &hex[..24])
}

#[derive(Debug, Clone)]
struct L3Entry {
    name: String,
    token_ids: Vec<u32>,
    disk_bytes: u64,
    last_used_at: Instant,
}

/// Bounded-byte LRU index governing automatic L3 NVMe prefix snapshots (`l3_*`).
#[derive(Debug)]
pub struct DiskPrefixTier {
    max_bytes: u64,
    total_bytes: u64,
    entries: VecDeque<L3Entry>,
}

impl DiskPrefixTier {
    /// Creates an empty L3 index with hard disk quota `max_bytes` (`0` disables L3 tiering).
    #[must_use]
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    /// Returns `true` when automatic L3 spilling and recall are enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.max_bytes > 0
    }

    /// Returns `true` if `token_ids` is eligible to spill into L3 and not already resident there.
    #[must_use]
    pub fn should_spill(&self, token_ids: &[u32]) -> bool {
        if self.max_bytes == 0 || token_ids.len() < MIN_L3_SPILL_TOKENS {
            return false;
        }
        let name = l3_snapshot_name(token_ids);
        !self.entries.iter().any(|e| e.name == name)
    }

    /// Current total disk bytes occupied by tracked L3 prefix snapshots.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Number of tracked L3 prefix entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no L3 entries are tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Records a newly spilled L3 snapshot, enforcing `max_bytes` by evicting oldest LRU entries
    /// and invoking `delete_fn(&name)` for each evicted snapshot.
    pub fn record_spilled<F>(
        &mut self,
        name: String,
        token_ids: Vec<u32>,
        disk_bytes: u64,
        mut delete_fn: F,
    ) where
        F: FnMut(&str),
    {
        if self.max_bytes == 0 || disk_bytes > self.max_bytes {
            delete_fn(&name);
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.name == name)
            && let Some(old) = self.entries.remove(pos)
        {
            self.total_bytes = self.total_bytes.saturating_sub(old.disk_bytes);
        }
        while self.total_bytes.saturating_add(disk_bytes) > self.max_bytes {
            let Some(victim) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(victim.disk_bytes);
            delete_fn(&victim.name);
        }
        self.total_bytes = self.total_bytes.saturating_add(disk_bytes);
        self.entries.push_back(L3Entry {
            name,
            token_ids,
            disk_bytes,
            last_used_at: Instant::now(),
        });
    }

    /// Finds the longest exact prefix in L3 that is strictly shorter than `prompt_ids.len()` AND
    /// strictly longer than `min_exclusive_len` (e.g. any L1 GPU match). Promotes the matched
    /// entry to MRU position and returns `Some((snapshot_name, matched_len))`.
    pub fn match_longest_beyond(
        &mut self,
        prompt_ids: &[u32],
        min_exclusive_len: usize,
    ) -> Option<(String, usize)> {
        if self.max_bytes == 0 || prompt_ids.len() <= MIN_L3_SPILL_TOKENS {
            return None;
        }
        let floor = min_exclusive_len.max(MIN_L3_SPILL_TOKENS.saturating_sub(1));
        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let n = e.token_ids.len();
            if n > floor
                && n < prompt_ids.len()
                && prompt_ids.get(..n) == Some(e.token_ids.as_slice())
                && best.is_none_or(|(_, bl)| n > bl)
            {
                best = Some((idx, n));
            }
        }
        let (best_idx, best_len) = best?;
        let mut entry = self.entries.remove(best_idx)?;
        entry.last_used_at = Instant::now();
        let name = entry.name.clone();
        self.entries.push_back(entry);
        Some((name, best_len))
    }

    /// Removes a stale or unreadable entry (e.g. after a model fingerprint mismatch) from the L3
    /// index without touching live GPU state.
    pub fn remove_by_name(&mut self, name: &str) -> bool {
        let Some(pos) = self.entries.iter().position(|e| e.name == name) else {
            return false;
        };
        if let Some(old) = self.entries.remove(pos) {
            self.total_bytes = self.total_bytes.saturating_sub(old.disk_bytes);
            true
        } else {
            false
        }
    }

    /// Deletes all tracked automatic `l3_*` snapshots on clean actor shutdown so temporary L3
    /// spills never leak unbounded disk space across restarts.
    pub fn clear_all<F>(&mut self, mut delete_fn: F)
    where
        F: FnMut(&str),
    {
        while let Some(e) = self.entries.pop_front() {
            delete_fn(&e.name);
        }
        self.total_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::{DiskPrefixTier, l3_snapshot_name};

    #[test]
    fn test_should_spill_recall_longest_prefix_and_enforce_disk_lru_quota() {
        let mut tier = DiskPrefixTier::new(1000);
        let p_short: Vec<u32> = (0..300).collect();
        let p_long: Vec<u32> = (0..600).collect();
        let p_other: Vec<u32> = (10_000..10_400).collect();

        let n_short = l3_snapshot_name(&p_short);
        let n_long = l3_snapshot_name(&p_long);
        let n_other = l3_snapshot_name(&p_other);
        assert!(n_short.starts_with("l3_"));
        assert_eq!(n_short.len(), 27);

        let mut deleted = Vec::new();
        tier.record_spilled(n_short.clone(), p_short.clone(), 400, |n| {
            deleted.push(n.to_owned());
        });
        tier.record_spilled(n_long.clone(), p_long.clone(), 500, |n| {
            deleted.push(n.to_owned());
        });
        assert!(deleted.is_empty());
        assert_eq!(tier.total_bytes(), 900);

        // Query matching both p_short and p_long must pick p_long (and promote p_long to MRU).
        let mut query = p_long.clone();
        query.extend(999_000..999_020);
        assert_eq!(
            tier.match_longest_beyond(&query, 0),
            Some((n_long.clone(), 600))
        );
        // When L1 already matched 600 tokens, L3 must NOT return an equal-or-shorter prefix.
        assert_eq!(tier.match_longest_beyond(&query, 600), None);

        // Inserting 400 B exceeds 1000 B cap -> must evict LRU `n_short` while keeping MRU
        // `n_long`.
        tier.record_spilled(n_other.clone(), p_other, 400, |n| {
            deleted.push(n.to_owned());
        });
        assert_eq!(deleted, vec![n_short]);
        assert_eq!(tier.total_bytes(), 900);
        assert_eq!(tier.match_longest_beyond(&query, 0), Some((n_long, 600)));
    }
}
