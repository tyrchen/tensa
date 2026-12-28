//! Variable-Length Sequence Packing (`VarlenTokenPacker`) eliminating padding waste for LLM /
//! multimodal training (`clade:DES-545` §4.5, `clade:PLAN-125` PR-7.1).
//!
//! Packs variable-length token sequences into fixed-budget `max_seq_len` rows using First-Fit
//! Decreasing (FFD) bin packing and emits FlashAttention-compatible `cu_seqlens`, per-segment
//! reset `position_ids`, and optional `loss_mask` arrays.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{DataError, Result};

/// One input variable-length tokenized sequence ready for packing.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenSequence {
    /// Input token IDs.
    pub token_ids: Vec<i32>,
    /// Optional per-token loss mask (`1.0` = compute loss, `0.0` = prompt/ignore); defaults to all
    /// `1.0` when empty.
    pub loss_mask: Vec<f32>,
}

impl TokenSequence {
    /// Creates a [`TokenSequence`] with uniform loss weight `1.0`.
    #[must_use]
    pub const fn new(token_ids: Vec<i32>) -> Self {
        Self {
            token_ids,
            loss_mask: Vec::new(),
        }
    }

    /// Creates a [`TokenSequence`] with explicit per-token `loss_mask`.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] if `loss_mask.len() != token_ids.len()`.
    pub fn with_loss_mask(token_ids: Vec<i32>, loss_mask: Vec<f32>) -> Result<Self> {
        if token_ids.len() != loss_mask.len() {
            return Err(DataError::InvalidData(format!(
                "token_ids len {} != loss_mask len {}",
                token_ids.len(),
                loss_mask.len()
            )));
        }
        Ok(Self {
            token_ids,
            loss_mask,
        })
    }
}

/// One packed fixed-capacity bin containing one or more concatenated variable-length sequences
/// with zero cross-sequence attention leakage (`cu_seqlens` + reset `position_ids`).
#[derive(Debug, Clone, PartialEq)]
pub struct PackedSequenceBin {
    /// Packed token IDs of length `capacity` (trailing unused slots padded with `pad_token_id`).
    pub token_ids: Vec<i32>,
    /// Per-token position IDs resetting to `0` at every segment boundary.
    pub position_ids: Vec<i32>,
    /// Per-token loss weights (`0.0` on trailing pad tokens).
    pub loss_mask: Vec<f32>,
    /// Cumulative segment boundaries `[0, len_0, len_0 + len_1, ...]` for varlen FlashAttention.
    pub cu_seqlens: Vec<i32>,
    /// Number of real non-pad tokens in this bin.
    pub active_tokens: usize,
    /// Fixed bin capacity (`max_seq_len`).
    pub capacity: usize,
}

impl PackedSequenceBin {
    /// Fraction of bin slots occupied by real tokens (`active_tokens / capacity`).
    #[must_use]
    pub fn utilization(&self) -> f64 {
        if self.capacity == 0 {
            return 0.0;
        }
        (self.active_tokens as f64) / (self.capacity as f64)
    }

    /// Number of packed segments in this bin.
    #[must_use]
    pub fn num_segments(&self) -> usize {
        self.cu_seqlens.len().saturating_sub(1)
    }
}

/// First-Fit Decreasing (FFD) variable-length sequence packer (`clade:PLAN-125` PR-7.1).
#[derive(Debug, Clone, Copy)]
pub struct VarlenTokenPacker {
    max_seq_len: usize,
    pad_token_id: i32,
    truncate_oversized: bool,
}

impl VarlenTokenPacker {
    /// Creates a packer targeting fixed bin length `max_seq_len` with `pad_token_id`.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] if `max_seq_len == 0`.
    pub fn new(max_seq_len: usize, pad_token_id: i32) -> Result<Self> {
        if max_seq_len == 0 || max_seq_len > i32::MAX as usize {
            return Err(DataError::InvalidData(format!(
                "VarlenTokenPacker requires 1 <= max_seq_len <= i32::MAX, got {max_seq_len}"
            )));
        }
        Ok(Self {
            max_seq_len,
            pad_token_id,
            truncate_oversized: true,
        })
    }

    /// Configures whether sequences longer than `max_seq_len` are truncated (`true`, default) or
    /// rejected with an error (`false`).
    #[must_use]
    pub const fn with_truncate_oversized(mut self, truncate: bool) -> Self {
        self.truncate_oversized = truncate;
        self
    }

    /// Packs `sequences` into fixed-capacity [`PackedSequenceBin`]s using First-Fit Decreasing
    /// bin packing to maximize token density and minimize padding bubbles.
    ///
    /// # Errors
    /// Returns [`DataError::InvalidData`] on oversized sequence when `truncate_oversized == false`.
    pub fn pack(&self, sequences: &[TokenSequence]) -> Result<Vec<PackedSequenceBin>> {
        let mut order: Vec<usize> = (0..sequences.len()).collect();
        order.sort_by(|&a, &b| {
            sequences[b]
                .token_ids
                .len()
                .cmp(&sequences[a].token_ids.len())
                .then_with(|| a.cmp(&b))
        });

        let mut bins: Vec<PackedSequenceBin> = Vec::new();
        // Best-Fit Decreasing index: remaining_capacity -> set of bin indices (`O(N log B)`).
        let mut by_free: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for idx in order {
            let seq = &sequences[idx];
            if seq.token_ids.is_empty() {
                continue;
            }
            if !seq.loss_mask.is_empty() && seq.loss_mask.len() != seq.token_ids.len() {
                return Err(DataError::InvalidData(format!(
                    "sequence[{idx}] loss_mask len {} != token_ids len {}",
                    seq.loss_mask.len(),
                    seq.token_ids.len()
                )));
            }
            let raw_len = seq.token_ids.len();
            if raw_len > self.max_seq_len && !self.truncate_oversized {
                return Err(DataError::InvalidData(format!(
                    "sequence length {raw_len} exceeds max_seq_len {}",
                    self.max_seq_len
                )));
            }
            let len = raw_len.min(self.max_seq_len);

            // O(log B) search for tightest-fitting open bin with `free >= len`.
            let found = by_free
                .range(len..)
                .next()
                .and_then(|(&free_cap, set)| set.iter().next().copied().map(|bi| (free_cap, bi)));
            let bin_idx = if let Some((old_free, bi)) = found {
                if let Some(set) = by_free.get_mut(&old_free) {
                    set.remove(&bi);
                    if set.is_empty() {
                        by_free.remove(&old_free);
                    }
                }
                bi
            } else {
                let bi = bins.len();
                bins.push(PackedSequenceBin {
                    token_ids: vec![self.pad_token_id; self.max_seq_len],
                    position_ids: vec![0; self.max_seq_len],
                    loss_mask: vec![0.0; self.max_seq_len],
                    cu_seqlens: vec![0],
                    active_tokens: 0,
                    capacity: self.max_seq_len,
                });
                bi
            };
            let bin = &mut bins[bin_idx];

            let start = bin.active_tokens;
            bin.token_ids[start..start + len].copy_from_slice(&seq.token_ids[..len]);
            for pos in 0..len {
                bin.position_ids[start + pos] = pos as i32;
                bin.loss_mask[start + pos] = seq.loss_mask.get(pos).copied().unwrap_or(1.0);
            }
            bin.active_tokens += len;
            let new_free = bin.capacity - bin.active_tokens;
            if new_free > 0 {
                by_free.entry(new_free).or_default().insert(bin_idx);
            }
            bin.cu_seqlens.push(bin.active_tokens as i32);
        }
        Ok(bins)
    }

    /// Computes aggregate packing efficiency (`total_active_tokens / total_bin_slots`) across
    /// `bins`.
    #[must_use]
    pub fn aggregate_efficiency(bins: &[PackedSequenceBin]) -> f64 {
        let active: usize = bins.iter().map(|b| b.active_tokens).sum();
        let total: usize = bins.iter().map(|b| b.capacity).sum();
        if total == 0 {
            1.0
        } else {
            (active as f64) / (total as f64)
        }
    }
}
