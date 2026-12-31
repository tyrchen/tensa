//! Model-agnostic, cryptographic SHA-256 keyed LRU prefix snapshot cache shared by continuous-
//! batching serving actors (`gemma4`, `nemotron`, and future families) without depending on
//! training crates (`tensa-lm-train`).
//!
//! Design invariants:
//! - **Zero cross-request leakage**: every cached snapshot is immutable and matched by BOTH its
//!   256-bit domain-separated SHA-256 prefix digest AND exact token-slice equality (`entry.tokens
//!   == incoming[..len]`).
//! - **Deterministic LRU eviction**: respects both `max_entries` and `max_bytes` caps, evicting
//!   strictly least-recently-used entries first and tracking `hits`, `misses`, `hit_tokens`,
//!   `evictions`, and `bytes_used`.
//! - **Zero external crypto crate coupling**: uses a self-contained FIPS 180-4 SHA-256 primitive so
//!   all feature combinations (`--features gemma4`, `--features nemotron`, default) compile
//!   cleanly.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

const PREFIX_DOMAIN_SEP: &[u8] = b"tensa.serving_prefix.v1";

/// Default maximum cached prefix snapshots per serving actor.
pub const DEFAULT_PREFIX_MAX_ENTRIES: usize = 8;

/// Default maximum device/host memory budget for cached prefix snapshots (512 MiB).
pub const DEFAULT_PREFIX_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// Default minimum prefix length worth snapshotting.
pub const DEFAULT_MIN_PREFIX_TOKENS: usize = 16;

/// 256-bit domain-separated SHA-256 prefix digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixHash([u8; 32]);

impl PrefixHash {
    /// Computes the root seed `H_0` binding all prefix keys to a specific model geometry,
    /// quantization mode, and optional adapter tag.
    #[must_use]
    pub fn root_seed(model_fingerprint: &[u8], namespace_tag: &str) -> Self {
        let mut h = Sha256::new();
        h.update(PREFIX_DOMAIN_SEP);
        h.update(&(model_fingerprint.len() as u64).to_le_bytes());
        h.update(model_fingerprint);
        h.update(&(namespace_tag.len() as u64).to_le_bytes());
        h.update(namespace_tag.as_bytes());
        Self(h.finalize())
    }

    /// Computes the chained digest `SHA256(parent || len || tokens.le_bytes())`.
    #[must_use]
    pub fn hash_prefix(root: Self, tokens: &[u32]) -> Self {
        let mut h = Sha256::new();
        h.update(&root.0);
        h.update(&(tokens.len() as u64).to_le_bytes());
        for &tok in tokens {
            h.update(&tok.to_le_bytes());
        }
        Self(h.finalize())
    }

    /// Raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Configuration for [`SharedPrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheConfig {
    /// Enable prefix lookup and insertion (`false` disables all caching).
    pub enabled: bool,
    /// Maximum number of resident immutable prefix snapshots.
    pub max_entries: usize,
    /// Hard memory ceiling in bytes (`0` disables byte cap and enforces `max_entries` only).
    pub max_bytes: u64,
    /// Minimum prefix length eligible for insertion.
    pub min_prefix_tokens: usize,
}

impl Default for PrefixCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_entries: DEFAULT_PREFIX_MAX_ENTRIES,
            max_bytes: DEFAULT_PREFIX_MAX_BYTES,
            min_prefix_tokens: DEFAULT_MIN_PREFIX_TOKENS,
        }
    }
}

impl PrefixCacheConfig {
    /// Creates a bounded enabled cache configuration.
    #[must_use]
    pub const fn bounded(max_entries: usize, max_bytes: u64, min_prefix_tokens: usize) -> Self {
        Self {
            enabled: max_entries > 0,
            max_entries,
            max_bytes,
            min_prefix_tokens,
        }
    }

    /// Creates a disabled prefix cache configuration.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            max_entries: 0,
            max_bytes: 0,
            min_prefix_tokens: DEFAULT_MIN_PREFIX_TOKENS,
        }
    }
}

/// Point-in-time telemetry snapshot for [`SharedPrefixCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    /// Total prefix cache hits.
    pub hits: u64,
    /// Total prefix cache misses.
    pub misses: u64,
    /// Total prompt tokens skipped via prefix cache hits.
    pub hit_tokens: u64,
    /// Total LRU evictions due to entry count or byte budget limits.
    pub evictions: u64,
    /// Currently resident snapshot count.
    pub entries: usize,
    /// Total bytes held by resident snapshots.
    pub bytes_used: u64,
}

impl PrefixCacheStats {
    /// Hit ratio in `[0.0, 1.0]` (`0.0` when no lookups have occurred).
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
}

#[derive(Debug)]
struct PrefixEntry<V> {
    hash: PrefixHash,
    tokens: Vec<u32>,
    bytes: u64,
    value: V,
}

/// Generic bounded LRU prefix snapshot cache keyed by domain-separated SHA-256 digests and
/// verified by exact token equality.
#[derive(Debug)]
pub struct SharedPrefixCache<V> {
    root_seed: PrefixHash,
    cfg: PrefixCacheConfig,
    /// Front = least recently used, back = most recently used.
    entries: VecDeque<PrefixEntry<V>>,
    bytes_used: u64,
    hits: u64,
    misses: u64,
    hit_tokens: u64,
    evictions: u64,
}

impl<V> SharedPrefixCache<V> {
    /// Creates an empty prefix cache bound to `root_seed` and `cfg`.
    #[must_use]
    pub fn new(root_seed: PrefixHash, cfg: PrefixCacheConfig) -> Self {
        Self {
            root_seed,
            cfg,
            entries: VecDeque::with_capacity(cfg.max_entries),
            bytes_used: 0,
            hits: 0,
            misses: 0,
            hit_tokens: 0,
            evictions: 0,
        }
    }

    /// Root cryptographic seed isolating this cache by model/quant/adapter identity.
    #[must_use]
    pub const fn root_seed(&self) -> PrefixHash {
        self.root_seed
    }

    /// Number of currently cached entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no snapshots are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current resident payload bytes.
    #[must_use]
    pub const fn bytes_used(&self) -> u64 {
        self.bytes_used
    }

    /// Returns current hit/miss/eviction/memory statistics.
    #[must_use]
    pub fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            hits: self.hits,
            misses: self.misses,
            hit_tokens: self.hit_tokens,
            evictions: self.evictions,
            entries: self.entries.len(),
            bytes_used: self.bytes_used,
        }
    }

    /// Returns `true` if an exact snapshot for `prefix_tokens` is already resident (without
    /// altering hit/miss telemetry).
    #[must_use]
    pub fn contains_exact(&self, prefix_tokens: &[u32]) -> bool {
        if !self.cfg.enabled || prefix_tokens.is_empty() {
            return false;
        }
        let hash = PrefixHash::hash_prefix(self.root_seed, prefix_tokens);
        self.entries
            .iter()
            .any(|e| e.hash == hash && e.tokens.as_slice() == prefix_tokens)
    }

    /// Finds the longest cached prefix strictly shorter than `incoming_tokens` (leaving at least 1
    /// suffix token so the caller always produces fresh next-token logits), promotes the matched
    /// entry to MRU, and returns `(matched_len, &value)`.
    pub fn lookup_longest_prefix(&mut self, incoming_tokens: &[u32]) -> Option<(usize, &V)> {
        if !self.cfg.enabled || incoming_tokens.len() <= 1 {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        let max_prefix = incoming_tokens.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0_usize;

        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.tokens.len();
            if len == 0 || len > max_prefix || len <= best_len {
                continue;
            }
            if incoming_tokens[..len] == entry.tokens[..]
                && PrefixHash::hash_prefix(self.root_seed, &incoming_tokens[..len]) == entry.hash
            {
                best_len = len;
                best_idx = Some(idx);
            }
        }

        let Some(idx) = best_idx else {
            self.misses = self.misses.saturating_add(1);
            return None;
        };

        // Promote matched entry to MRU (back of VecDeque).
        if let Some(entry) = self.entries.remove(idx) {
            self.entries.push_back(entry);
        }
        self.hits = self.hits.saturating_add(1);
        self.hit_tokens = self.hit_tokens.saturating_add(best_len as u64);
        self.entries.back().map(|e| (e.tokens.len(), &e.value))
    }

    /// Inserts an immutable prefix snapshot into the cache, enforcing both `max_entries` and
    /// `max_bytes` via deterministic LRU eviction.
    ///
    /// Returns `true` when inserted, or `false` if caching is disabled, the prefix is shorter than
    /// `min_prefix_tokens`, `bytes` exceeds `max_bytes`, or an identical prefix is already cached.
    pub fn insert(&mut self, prefix_tokens: Vec<u32>, value: V, bytes: u64) -> bool {
        if !self.cfg.enabled
            || self.cfg.max_entries == 0
            || prefix_tokens.len() < self.cfg.min_prefix_tokens
            || (self.cfg.max_bytes > 0 && bytes > self.cfg.max_bytes)
        {
            return false;
        }
        let hash = PrefixHash::hash_prefix(self.root_seed, &prefix_tokens);
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.tokens == prefix_tokens)
        {
            if let Some(existing) = self.entries.remove(pos) {
                self.entries.push_back(existing);
            }
            return false;
        }

        while self.entries.len() >= self.cfg.max_entries
            || (self.cfg.max_bytes > 0
                && self.bytes_used.saturating_add(bytes) > self.cfg.max_bytes
                && !self.entries.is_empty())
        {
            if let Some(evicted) = self.entries.pop_front() {
                self.bytes_used = self.bytes_used.saturating_sub(evicted.bytes);
                self.evictions = self.evictions.saturating_add(1);
            }
        }

        self.bytes_used = self.bytes_used.saturating_add(bytes);
        self.entries.push_back(PrefixEntry {
            hash,
            tokens: prefix_tokens,
            bytes,
            value,
        });
        true
    }

    /// Drops all cached snapshots immediately (zero leaks) and optionally rotates `root_seed`.
    pub fn invalidate_all(&mut self, new_root_seed: Option<PrefixHash>) {
        self.entries.clear();
        self.bytes_used = 0;
        if let Some(seed) = new_root_seed {
            self.root_seed = seed;
        }
    }
}

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (zero external crate coupling, `#![forbid(unsafe_code)]`)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            self.compress(chunk);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (dst, &word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state.iter()) {
            *dst = word.to_be_bytes();
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        let mut h = Sha256::new();
        h.update(b"abc");
        let digest = h.finalize();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn prefix_cache_matches_longest_isolates_diverging_and_evicts_lru() {
        let root = PrefixHash::root_seed(b"gemma4-test-v1", "bf16");
        let mut cache = SharedPrefixCache::new(root, PrefixCacheConfig::bounded(2, 200, 4));

        // Insert short prefix [1..=4] and longer prefix [1..=8].
        assert!(cache.insert(vec![1, 2, 3, 4], "short", 80));
        assert!(cache.insert(vec![1, 2, 3, 4, 5, 6, 7, 8], "long", 80));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes_used(), 160);

        // Prompt extending long prefix hits "long" (8 tokens) and promotes it to MRU.
        let (matched, val) = cache
            .lookup_longest_prefix(&[1, 2, 3, 4, 5, 6, 7, 8, 99])
            .expect("long hit");
        assert_eq!(matched, 8);
        assert_eq!(*val, "long");

        // Prompt diverging after 4 tokens hits "short" (4 tokens) and promotes "short" to MRU.
        let (matched, val) = cache
            .lookup_longest_prefix(&[1, 2, 3, 4, 77, 88])
            .expect("short hit");
        assert_eq!(matched, 4);
        assert_eq!(*val, "short");

        // Completely unrelated prompt misses cleanly.
        assert!(cache.lookup_longest_prefix(&[9, 9, 9, 9, 9]).is_none());

        // Inserting a 3rd entry evicts LRU ("long") due to max_entries=2 / max_bytes=200.
        assert!(cache.insert(vec![10, 11, 12, 13], "other", 100));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.bytes_used(), 180);
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.contains_exact(&[1, 2, 3, 4]));
        assert!(!cache.contains_exact(&[1, 2, 3, 4, 5, 6, 7, 8]));
        assert!(cache.contains_exact(&[10, 11, 12, 13]));

        // Invalidate releases all entries and zeroes byte accounting.
        cache.invalidate_all(Some(PrefixHash::root_seed(b"gemma4-test-v2", "q4")));
        assert!(cache.is_empty());
        assert_eq!(cache.bytes_used(), 0);
    }
}
