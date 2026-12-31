//! Automatic multi-tier LRU prefix cache (`L1` Q8-compressed GPU snapshots + `L3` bounded NVMe
//! spill/recall + pin governance + cache recycling) for [`super::EngineActor`].
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use tensa_qwen4::core::ImageSpanMeta;

use super::{
    ContextListResponse, ContextOpError, ContextSummary, EngineCache, EngineModel,
    MIN_AUTO_PREFIX_HIT, PIN_MAX_FRAC,
};
use crate::qwen4::{
    metrics::ServerMetrics,
    prefix_disk::{DiskPrefixTier, l3_snapshot_name},
};

/// Classification of automatic prefix-cache entries so shared `system+tools` headers survive
/// multi-agent churn and superseded same-session parent prefixes are pruned automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefixKind {
    /// Shared `system+tools` prompt header (evicted last so concurrent agents sharing tools keep
    /// instant header hits).
    SystemHeader,
    /// Pre-generation checkpoint right before `<|im_start|>assistant\n<think>` (retained for
    /// clients that omit `reasoning_content` on the next turn).
    PreGen,
    /// Complete post-generation conversation state (`prompt_ids + cached_generated_ids`).
    Conversation,
}

impl PrefixKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::SystemHeader => "systemHeader",
            Self::PreGen => "preGen",
            Self::Conversation => "conversation",
        }
    }
}

/// Verifies that a cached prefix of length `prefix_len` with `entry_spans` matches a new
/// prompt's `prompt_spans` over `[0..prefix_len)` without ever splitting mid-image or confusing
/// two distinct images that share identical `<|image_pad|>` token counts (`clade:DES-508`).
pub(super) fn spans_match_prefix(
    entry_spans: &[ImageSpanMeta],
    prompt_spans: &[ImageSpanMeta],
    prefix_len: usize,
) -> bool {
    if entry_spans.is_empty() && prompt_spans.is_empty() {
        return true;
    }
    if prompt_spans
        .iter()
        .any(|sp| sp.token_start < prefix_len && sp.token_start + sp.num_tokens > prefix_len)
    {
        return false;
    }
    let mut ei = 0_usize;
    let mut pi = 0_usize;
    loop {
        let e = entry_spans.get(ei).filter(|sp| sp.token_start < prefix_len);
        let p = prompt_spans
            .get(pi)
            .filter(|sp| sp.token_start < prefix_len);
        match (e, p) {
            (None, None) => return true,
            (Some(es), Some(ps)) if es == ps => {
                ei += 1;
                pi += 1;
            }
            _ => return false,
        }
    }
}

pub(super) struct PrefixEntry<V> {
    pub(super) id: String,
    pub(super) token_ids: Vec<u32>,
    pub(super) image_spans: Vec<ImageSpanMeta>,
    pub(super) kind: PrefixKind,
    pub(super) cache: V,
    pub(super) pinned: bool,
    pub(super) pin_expires_at: Option<Instant>,
    pub(super) created_at: Instant,
    pub(super) last_used_at: Instant,
}

impl<V> PrefixEntry<V> {
    pub(super) fn summary(&self, now: Instant) -> ContextSummary {
        let pin_ttl_remaining_secs = if self.pinned {
            self.pin_expires_at
                .map(|exp| exp.saturating_duration_since(now).as_secs())
        } else {
            None
        };
        ContextSummary {
            id: self.id.clone(),
            kind: self.kind.as_str(),
            tokens: self.token_ids.len(),
            pinned: self.pinned,
            pin_ttl_remaining_secs,
            age_secs: now.saturating_duration_since(self.created_at).as_secs(),
            idle_secs: now.saturating_duration_since(self.last_used_at).as_secs(),
        }
    }
}

pub(super) struct PrefixCache<V = EngineCache> {
    max_entries: usize,
    max_tokens: usize,
    pub(super) entries: VecDeque<PrefixEntry<V>>,
    pub(super) total_tokens: usize,
    next_id: u64,
    recycle: Vec<V>,
    max_recycle: usize,
    disk_l3: DiskPrefixTier,
    metrics: Option<Arc<ServerMetrics>>,
}

impl<V> PrefixCache<V> {
    #[cfg(test)]
    pub(super) fn new(max_entries: usize, max_tokens: usize) -> Self {
        Self::with_recycle_pool(max_entries, max_tokens, 0)
    }

    pub(super) fn with_recycle_pool(
        max_entries: usize,
        max_tokens: usize,
        max_recycle: usize,
    ) -> Self {
        Self {
            max_entries,
            max_tokens: max_tokens.max(MIN_AUTO_PREFIX_HIT),
            entries: VecDeque::new(),
            total_tokens: 0,
            next_id: 1,
            recycle: Vec::new(),
            max_recycle,
            disk_l3: DiskPrefixTier::new(0),
            metrics: None,
        }
    }

    pub(super) fn configure_l3(&mut self, max_disk_bytes: u64, metrics: Arc<ServerMetrics>) {
        self.disk_l3 = DiskPrefixTier::new(max_disk_bytes);
        self.metrics = Some(metrics);
    }

    fn alloc_id(&mut self) -> String {
        let seq = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        format!("ctx_{seq}")
    }

    const fn max_pinned_tokens(&self) -> usize {
        self.max_tokens / 2
    }

    fn expire_pins(&mut self, now: Instant) {
        for entry in &mut self.entries {
            if entry.pinned
                && let Some(exp) = entry.pin_expires_at
                && now >= exp
            {
                entry.pinned = false;
                entry.pin_expires_at = None;
            }
        }
    }

    pub(super) fn pinned_tokens(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.pinned)
            .map(|e| e.token_ids.len())
            .sum()
    }

    pub(super) fn list_contexts(&mut self, now: Instant) -> ContextListResponse {
        self.expire_pins(now);
        let contexts = self.entries.iter().map(|e| e.summary(now)).collect();
        ContextListResponse {
            contexts,
            total_tokens: self.total_tokens,
            max_tokens: self.max_tokens,
            pinned_tokens: self.pinned_tokens(),
            max_pinned_tokens: self.max_pinned_tokens(),
            pin_max_frac: PIN_MAX_FRAC,
        }
    }

    pub(super) fn pin_context(
        &mut self,
        id: &str,
        ttl: Option<Duration>,
        now: Instant,
    ) -> std::result::Result<ContextSummary, ContextOpError> {
        self.expire_pins(now);
        let Some(pos) = self.entries.iter().position(|e| e.id == id) else {
            return Err(ContextOpError::NotFound(format!(
                "context `{id}` not found"
            )));
        };
        let entry_tokens = self.entries[pos].token_ids.len();
        let already_pinned = self.entries[pos].pinned;
        let current_pinned = self.pinned_tokens();
        let projected_pinned = if already_pinned {
            current_pinned
        } else {
            current_pinned.saturating_add(entry_tokens)
        };
        let cap = self.max_pinned_tokens();
        if projected_pinned > cap {
            return Err(ContextOpError::PinBudgetExceeded(format!(
                "pinning `{id}` ({entry_tokens} tokens) would use {projected_pinned}/{cap} pinned \
                 tokens (PIN_MAX_FRAC = 0.50 of {} total prefix-cache budget)",
                self.max_tokens
            )));
        }
        let entry = &mut self.entries[pos];
        entry.pinned = true;
        entry.pin_expires_at = ttl.and_then(|d| now.checked_add(d));
        Ok(entry.summary(now))
    }

    pub(super) fn unpin_context(
        &mut self,
        id: &str,
        now: Instant,
    ) -> std::result::Result<ContextSummary, ContextOpError> {
        self.expire_pins(now);
        let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) else {
            return Err(ContextOpError::NotFound(format!(
                "context `{id}` not found"
            )));
        };
        entry.pinned = false;
        entry.pin_expires_at = None;
        Ok(entry.summary(now))
    }

    pub(super) fn remove_context(&mut self, id: &str) -> Option<PrefixEntry<V>> {
        let pos = self.entries.iter().position(|e| e.id == id)?;
        let removed = self.entries.remove(pos)?;
        self.total_tokens = self.total_tokens.saturating_sub(removed.token_ids.len());
        Some(removed)
    }

    pub(super) fn recycle_cache(&mut self, cache: V) {
        if self.recycle.len() < self.max_recycle {
            self.recycle.push(cache);
        }
    }

    fn pop_recycled(&mut self) -> Option<V> {
        self.recycle.pop()
    }

    /// Finds the longest exact prefix entry strictly shorter than `prompt_ids.len()` (at least
    /// `MIN_AUTO_PREFIX_HIT` tokens).
    pub(super) fn longest_match_len(&self, prompt_ids: &[u32]) -> usize {
        self.longest_match_len_mm(prompt_ids, &[])
    }

    pub(super) fn longest_match_len_mm(
        &self,
        prompt_ids: &[u32],
        prompt_spans: &[ImageSpanMeta],
    ) -> usize {
        if self.max_entries == 0 || prompt_ids.len() <= MIN_AUTO_PREFIX_HIT {
            return 0;
        }
        self.entries
            .iter()
            .filter_map(|entry| {
                let n = entry.token_ids.len();
                (n >= MIN_AUTO_PREFIX_HIT
                    && n < prompt_ids.len()
                    && prompt_ids.get(..n) == Some(entry.token_ids.as_slice())
                    && spans_match_prefix(&entry.image_spans, prompt_spans, n))
                .then_some(n)
            })
            .max()
            .unwrap_or(0)
    }

    pub(super) fn match_longest_with_mm<F, E>(
        &mut self,
        prompt_ids: &[u32],
        prompt_spans: &[ImageSpanMeta],
        clone_fn: F,
    ) -> std::result::Result<Option<(V, usize)>, E>
    where
        F: FnOnce(&V) -> std::result::Result<V, E>,
    {
        if self.max_entries == 0 || prompt_ids.len() <= MIN_AUTO_PREFIX_HIT {
            return Ok(None);
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let n = entry.token_ids.len();
            if n >= MIN_AUTO_PREFIX_HIT
                && n < prompt_ids.len()
                && prompt_ids.get(..n) == Some(entry.token_ids.as_slice())
                && spans_match_prefix(&entry.image_spans, prompt_spans, n)
                && best.is_none_or(|(_, b_len)| n > b_len)
            {
                best = Some((idx, n));
            }
        }
        let Some((best_idx, best_len)) = best else {
            return Ok(None);
        };
        let Some(mut entry) = self.entries.remove(best_idx) else {
            return Ok(None);
        };
        let forked = clone_fn(&entry.cache)?;
        entry.last_used_at = Instant::now();
        self.entries.push_back(entry);
        Ok(Some((forked, best_len)))
    }

    /// Evicts one unpinned LRU entry, preferring non-`SystemHeader` entries so shared system/tool
    /// prompts and live pinned contexts survive multi-agent churn.
    fn evict_one_entry(&mut self) -> Option<PrefixEntry<V>> {
        self.expire_pins(Instant::now());
        let victim_idx = self
            .entries
            .iter()
            .position(|e| !e.pinned && e.kind != PrefixKind::SystemHeader)
            .or_else(|| self.entries.iter().position(|e| !e.pinned))?;
        let old = self.entries.remove(victim_idx)?;
        self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
        Some(old)
    }

    /// Proactively evicts oldest unpinned non-header entries BEFORE a large incoming prefill so
    /// GPU memory stays within budget without wiping shared `SystemHeader` or pinned contexts.
    pub(super) fn make_room_for(&mut self, incoming_tokens: usize) {
        if self.max_entries == 0 || incoming_tokens < 16_384 {
            return;
        }
        self.expire_pins(Instant::now());
        while !self.entries.is_empty()
            && self.total_tokens.saturating_add(incoming_tokens) > self.max_tokens
        {
            if let Some(idx) = self
                .entries
                .iter()
                .position(|e| !e.pinned && e.kind != PrefixKind::SystemHeader)
            {
                if let Some(old) = self.entries.remove(idx) {
                    self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
                    self.recycle_cache(old.cache);
                }
            } else {
                break;
            }
        }
    }

    /// Inserts a prefix cache entry while automatically pruning superseded same-session parent
    /// prefixes so a single multi-turn agent never fills the cache with stale ancestors.
    pub(super) fn insert(
        &mut self,
        token_ids: Vec<u32>,
        cache: V,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        self.insert_mm(token_ids, Vec::new(), cache, kind, keep_pregen_len);
    }

    pub(super) fn insert_mm(
        &mut self,
        token_ids: Vec<u32>,
        image_spans: Vec<ImageSpanMeta>,
        cache: V,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        let evicted =
            self.insert_collecting_evicted(token_ids, image_spans, cache, kind, keep_pregen_len);
        for old in evicted {
            self.recycle_cache(old.cache);
        }
    }

    fn insert_collecting_evicted(
        &mut self,
        token_ids: Vec<u32>,
        image_spans: Vec<ImageSpanMeta>,
        cache: V,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) -> Vec<PrefixEntry<V>> {
        let mut evicted_out = Vec::new();
        let new_len = token_ids.len();
        if self.max_entries == 0 || new_len < MIN_AUTO_PREFIX_HIT {
            self.recycle_cache(cache);
            return evicted_out;
        }
        let now = Instant::now();
        self.expire_pins(now);

        let mut preserved_id: Option<String> = None;
        let mut preserved_pin: Option<(bool, Option<Instant>)> = None;

        let mut idx = 0;
        while idx < self.entries.len() {
            let (is_exact, remove) = {
                let e = &self.entries[idx];
                if e.token_ids == token_ids && e.image_spans == image_spans {
                    (true, true)
                } else if !e.pinned
                    && kind != PrefixKind::SystemHeader
                    && e.kind != PrefixKind::SystemHeader
                    && e.token_ids.len() < new_len
                    && token_ids.starts_with(&e.token_ids)
                    && spans_match_prefix(&e.image_spans, &image_spans, e.token_ids.len())
                {
                    let preserve_current_pregen = e.kind == PrefixKind::PreGen
                        && keep_pregen_len.is_some_and(|p| e.token_ids.len() == p);
                    (false, !preserve_current_pregen)
                } else {
                    (false, false)
                }
            };
            if remove {
                if let Some(old) = self.entries.remove(idx) {
                    self.total_tokens = self.total_tokens.saturating_sub(old.token_ids.len());
                    if is_exact {
                        preserved_id = Some(old.id);
                        preserved_pin = Some((old.pinned, old.pin_expires_at));
                    }
                    self.recycle_cache(old.cache);
                }
            } else {
                idx += 1;
            }
        }

        while self.entries.len() >= self.max_entries
            || (self.total_tokens.saturating_add(new_len) > self.max_tokens
                && !self.entries.is_empty())
        {
            if let Some(victim) = self.evict_one_entry() {
                evicted_out.push(victim);
            } else {
                break;
            }
        }
        if self.entries.len() < self.max_entries
            && self.total_tokens.saturating_add(new_len) <= self.max_tokens
        {
            let id = preserved_id.unwrap_or_else(|| self.alloc_id());
            let (pinned, pin_expires_at) = preserved_pin.unwrap_or((false, None));
            self.total_tokens = self.total_tokens.saturating_add(new_len);
            self.entries.push_back(PrefixEntry {
                id,
                token_ids,
                image_spans,
                kind,
                cache,
                pinned,
                pin_expires_at,
                created_at: now,
                last_used_at: now,
            });
        } else {
            self.recycle_cache(cache);
        }
        evicted_out
    }
}

impl PrefixCache<EngineCache> {
    pub(super) fn match_longest_mm(
        &mut self,
        model: &EngineModel,
        prompt_ids: &[u32],
        prompt_spans: &[ImageSpanMeta],
    ) -> std::result::Result<Option<(EngineCache, usize)>, String> {
        let l1_len = self.longest_match_len_mm(prompt_ids, prompt_spans);
        if prompt_spans.is_empty()
            && let Some((l3_name, l3_len)) = self.disk_l3.match_longest_beyond(prompt_ids, l1_len)
        {
            match model.load_cache_snapshot(&l3_name) {
                Ok(loaded) if loaded.token_ids.len() == l3_len => {
                    if let Some(ref m) = self.metrics {
                        m.record_prefix_l3_hit();
                    }
                    tracing::debug!(
                        snapshot = %l3_name,
                        tokens = l3_len,
                        l1_len,
                        "recalled longer prefix from automatic L3 NVMe tier"
                    );
                    return Ok(Some((loaded.cache, l3_len)));
                }
                Ok(_) => {
                    self.disk_l3.remove_by_name(&l3_name);
                    let _ = model.delete_cache_snapshot(&l3_name);
                }
                Err(err) => {
                    tracing::debug!(
                        snapshot = %l3_name,
                        error = %err,
                        "evicting stale/incompatible L3 NVMe prefix entry"
                    );
                    self.disk_l3.remove_by_name(&l3_name);
                    let _ = model.delete_cache_snapshot(&l3_name);
                    if let Some(ref m) = self.metrics {
                        m.set_prefix_l3_bytes(self.disk_l3.total_bytes());
                    }
                }
            }
        }
        self.match_longest_with_mm(prompt_ids, prompt_spans, |c| {
            model.clone_cache(c).map_err(|e| e.to_string())
        })
    }

    fn spill_evicted_to_l3(&mut self, model: &EngineModel, mut evicted: PrefixEntry<EngineCache>) {
        if evicted.image_spans.is_empty() && self.disk_l3.should_spill(&evicted.token_ids) {
            let name = l3_snapshot_name(&evicted.token_ids);
            let save_res = if evicted.cache.is_qsa_frozen_q8() {
                model.clone_cache(&evicted.cache).and_then(|mut live| {
                    model.save_cache_snapshot(&mut live, &evicted.token_ids, &name, true)
                })
            } else {
                model.save_cache_snapshot(&mut evicted.cache, &evicted.token_ids, &name, true)
            };
            match save_res {
                Ok(saved) => {
                    self.disk_l3.record_spilled(
                        name,
                        evicted.token_ids,
                        saved.total_disk_bytes,
                        |old_name| {
                            let _ = model.delete_cache_snapshot(old_name);
                        },
                    );
                    if let Some(ref m) = self.metrics {
                        m.record_prefix_l3_spill();
                        m.set_prefix_l3_bytes(self.disk_l3.total_bytes());
                    }
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        tokens = evicted.token_ids.len(),
                        "automatic L3 NVMe prefix spill skipped"
                    );
                }
            }
        }
        self.recycle_cache(evicted.cache);
    }

    /// Compresses dense BF16 QSA layers to symmetric INT8 (`clade:DES-477` V4-P3) before storing
    /// the frozen snapshot inside `PrefixCache`, and automatically spills evicted L1 entries to
    /// the bounded L3 NVMe tier (`clade:DES-478` V5-P2).
    pub(super) fn insert_compressed(
        &mut self,
        model: &EngineModel,
        token_ids: Vec<u32>,
        cache: EngineCache,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        self.insert_compressed_mm(model, token_ids, Vec::new(), cache, kind, keep_pregen_len);
    }

    pub(super) fn insert_compressed_mm(
        &mut self,
        model: &EngineModel,
        token_ids: Vec<u32>,
        image_spans: Vec<ImageSpanMeta>,
        mut cache: EngineCache,
        kind: PrefixKind,
        keep_pregen_len: Option<usize>,
    ) {
        if self.max_entries > 0 && token_ids.len() >= MIN_AUTO_PREFIX_HIT {
            let _ = model.compress_cache_for_prefix(&mut cache);
        }
        let evicted =
            self.insert_collecting_evicted(token_ids, image_spans, cache, kind, keep_pregen_len);
        for old in evicted {
            self.spill_evicted_to_l3(model, old);
        }
    }

    pub(super) fn clear_disk_l3(&mut self, model: &EngineModel) {
        self.disk_l3.clear_all(|name| {
            let _ = model.delete_cache_snapshot(name);
        });
        if let Some(ref m) = self.metrics {
            m.set_prefix_l3_bytes(0);
        }
    }

    /// Pops a live (uncompressed) recycled `EngineCache` from the free-list, dropping any
    /// Q8-frozen caches that were evicted from `PrefixCache`.
    pub(super) fn pop_recycled_live(&mut self) -> Option<EngineCache> {
        while let Some(c) = self.pop_recycled() {
            if !c.is_qsa_frozen_q8() {
                return Some(c);
            }
        }
        None
    }
}
