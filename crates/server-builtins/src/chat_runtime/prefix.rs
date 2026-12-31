//! Shared prefix-cache boundary selection and lookup helpers built cleanly on top of
//! [`crate::prefix_cache::SharedPrefixCache`].
#![forbid(unsafe_code)]

use crate::prefix_cache::{DEFAULT_MIN_PREFIX_TOKENS, PrefixHash, SharedPrefixCache};

/// Builds a deterministic root [`PrefixHash`] isolating cached snapshots by model family and
/// geometry fingerprint.
#[must_use]
pub fn model_geometry_root_seed(family: &str, fingerprint: &str) -> PrefixHash {
    PrefixHash::root_seed(fingerprint.as_bytes(), family)
}

/// Picks the best single reusable prefix length to snapshot after prefill:
/// - Prefers the latest chat turn boundary (`turn_end_id`) when at least `min_prefix_tokens` long
///   and strictly shorter than `prompt_ids.len()`.
/// - Falls back to `prompt_ids.len() - 1` when no turn boundary qualifies and the prompt exceeds
///   `min_prefix_tokens` tokens.
#[must_use]
pub fn pick_snapshot_prefix_len(
    prompt_ids: &[u32],
    turn_end_id: Option<u32>,
    min_prefix_tokens: usize,
) -> Option<usize> {
    let min_len = min_prefix_tokens.max(1);
    if prompt_ids.len() <= min_len {
        return None;
    }
    if let Some(end_id) = turn_end_id
        && let Some(pos) = prompt_ids[..prompt_ids.len() - 1]
            .iter()
            .rposition(|&t| t == end_id)
    {
        let boundary_len = pos + 1;
        if boundary_len >= min_len && boundary_len < prompt_ids.len() {
            return Some(boundary_len);
        }
    }
    Some(prompt_ids.len() - 1)
}

/// Convenience wrapper using [`DEFAULT_MIN_PREFIX_TOKENS`].
#[must_use]
pub fn pick_default_snapshot_prefix_len(
    prompt_ids: &[u32],
    turn_end_id: Option<u32>,
) -> Option<usize> {
    pick_snapshot_prefix_len(prompt_ids, turn_end_id, DEFAULT_MIN_PREFIX_TOKENS)
}

/// Computes sorted, deduplicated mid-prefill snapshot boundaries (first turn boundary, last turn
/// boundary, and optional stride-aligned fallback boundary) strictly past `cached_len` and
/// leaving at least `min_suffix_tokens` trailing tokens.
#[must_use]
pub fn select_turn_snapshot_boundaries(
    prompt_ids: &[u32],
    cached_len: usize,
    turn_end_id: u32,
    min_boundary_tokens: usize,
    min_suffix_tokens: usize,
    aligned_stride: usize,
) -> Vec<usize> {
    let mut boundaries = Vec::with_capacity(3);
    let qualifies = |b: usize| {
        b >= min_boundary_tokens
            && b > cached_len
            && b.saturating_add(min_suffix_tokens) <= prompt_ids.len()
    };

    if let Some(first) = prompt_ids
        .iter()
        .position(|&tok| tok == turn_end_id)
        .map(|idx| idx + 1)
        .filter(|&b| qualifies(b))
    {
        boundaries.push(first);
    }
    if let Some(last) = prompt_ids
        .iter()
        .rposition(|&tok| tok == turn_end_id)
        .map(|idx| idx + 1)
        .filter(|&b| qualifies(b))
        && !boundaries.contains(&last)
    {
        boundaries.push(last);
    }
    if aligned_stride > 0 && prompt_ids.len() >= aligned_stride.saturating_add(32) {
        let aligned = ((prompt_ids.len().saturating_sub(33)) / aligned_stride) * aligned_stride;
        if aligned >= aligned_stride
            && aligned > cached_len
            && aligned < prompt_ids.len()
            && !boundaries.contains(&aligned)
        {
            boundaries.push(aligned);
        }
    }
    boundaries.sort_unstable();
    boundaries
}

/// Finds the clean (non-dirty) pooled cache entry with the longest matching prefix (`> 0`).
#[must_use]
pub fn best_pool_prefix_match<T>(
    pool: &[(T, bool)],
    common_prefix_len: impl Fn(&T) -> usize,
) -> Option<(usize, usize)> {
    pool.iter()
        .enumerate()
        .filter_map(|(i, (entry, dirty))| {
            if *dirty {
                None
            } else {
                let matched = common_prefix_len(entry);
                (matched > 0).then_some((i, matched))
            }
        })
        .max_by_key(|&(_, matched)| matched)
}

/// Looks up the longest cached snapshot in `cache` that strictly improves over
/// `existing_match_len` tokens already matched in a pooled live cache.
pub fn lookup_better_prefix<'a, V>(
    cache: &'a mut SharedPrefixCache<V>,
    prompt_ids: &[u32],
    existing_match_len: usize,
) -> Option<(usize, &'a V)> {
    let (snap_len, snap) = cache.lookup_longest_prefix(prompt_ids)?;
    (snap_len > existing_match_len).then_some((snap_len, snap))
}
