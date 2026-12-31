//! Hierarchical KV-cache manager (`HieraKV`, `P3`) and periodic / event-boundary KV
//! recomputation chunk selector (`P4`) (`movieroll/models/transformers/modules/kv_cache.py`,
//! `clade:DES-578` §3).
//!
//! Enforces three critical MovieRoll invariants by construction:
//! 1. Shallow blocks `[0, full_history_block_num)` retain full history; deeper blocks
//!    `[full_history_block_num, depth)` retain strictly `sink (1 chunk) + recent (1 chunk)`.
//! 2. For `SinkRecent` layers, [`HieraKvCache::append_clean_chunk`] atomically trims to the sink
//!    **before** appending the newly encoded chunk.
//! 3. Compact 0-based frame ranges are maintained per layer so `CompactRopeTable` always aligns
//!    with training slot distances.

use std::collections::BTreeSet;

use crate::core::{
    config::SamplingMode,
    error::{MovieRollError, Result},
};

/// Half-open compact frame range `[start_frame, end_frame)` inside a layer's KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRange {
    /// Inclusive compact start frame index (0-based).
    pub start_frame: usize,
    /// Exclusive compact end frame index.
    pub end_frame: usize,
}

impl FrameRange {
    /// Number of latent frames covered by this range.
    #[must_use]
    pub const fn num_frames(&self) -> usize {
        self.end_frame.saturating_sub(self.start_frame)
    }

    /// Number of spatial-temporal tokens covered by this range for a `tokens_per_frame` grid.
    #[must_use]
    pub const fn num_tokens(&self, tokens_per_frame: usize) -> usize {
        self.num_frames().saturating_mul(tokens_per_frame)
    }
}

/// Layer-level history visibility regime under HieraKV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerHistoryPolicy {
    /// Retains all clean history chunks until KV recomputation compacts them (`blocks[0..6]`).
    FullHistory,
    /// Retains strictly `{chunk 0 (sink), most recent 1 chunk}` (`blocks[6..54]`).
    SinkRecent,
}

/// Reason a KV recomputation check was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecomputeTrigger {
    /// Full-history chunk count reached `kv_recompute_threshold`.
    ThresholdReached,
    /// Popped clean chunk crossed a multi-event prompt boundary.
    EventTransition,
}

/// Result of selecting historical clean chunks to keep during KV recomputation (`P4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecomputeSelection {
    /// Strictly increasing global chunk indices to concatenate and re-encode at `t = 0`.
    pub kept_chunk_indices: Vec<usize>,
    /// Whether recomputation should actually execute (false when nothing is compressed and the
    /// sampling regime allows falling back to a plain single-chunk append).
    pub should_recompute: bool,
}

/// Selects historical chunks to retain when compacting the KV cache (`_select_recompute_chunks`).
///
/// Selection rules (matching `movieroll/pipelines/movieroll_pipeline.py`):
/// 1. Always keep chunk `0` (the T2V first chunk or I2V image anchor sink).
/// 2. Keep the middle chunk of every completed/active event interval (`event_split_indices`).
/// 3. Keep the `recent_k` most recent clean chunks in `0..total_clean_chunks`.
///
/// If the selection covers every chunk in `0..total_clean_chunks`:
/// - `SamplingMode::Base` falls back to a plain append regardless of trigger;
/// - `SamplingMode::Distilled` falls back on `ThresholdReached` but **forces** recomputation on
///   `EventTransition`.
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] if `total_clean_chunks == 0`.
pub fn select_recompute_chunks(
    total_clean_chunks: usize,
    event_boundaries: &[(usize, usize)],
    recent_k: usize,
    trigger: RecomputeTrigger,
    mode: SamplingMode,
) -> Result<RecomputeSelection> {
    if total_clean_chunks == 0 {
        return Err(MovieRollError::Invariant(
            "cannot select recompute chunks from empty history".to_owned(),
        ));
    }

    let mut chosen = BTreeSet::new();
    // 1. Always preserve sink chunk 0.
    chosen.insert(0);

    // 2. Preserve midpoint of every event range that overlaps `0..total_clean_chunks`.
    for &(start, end) in event_boundaries {
        if start < total_clean_chunks && start < end {
            let clamped_end = end.min(total_clean_chunks);
            let mid = start + (clamped_end - start) / 2;
            chosen.insert(mid);
        }
    }

    // 3. Preserve the `recent_k` most recent chunks.
    let recent_start = total_clean_chunks.saturating_sub(recent_k);
    for idx in recent_start..total_clean_chunks {
        chosen.insert(idx);
    }

    let kept_chunk_indices: Vec<usize> = chosen.into_iter().collect();
    let compresses = kept_chunk_indices.len() < total_clean_chunks;
    let should_recompute = match (compresses, mode, trigger) {
        (true, _, _) => true,
        (false, SamplingMode::Distilled, RecomputeTrigger::EventTransition) => true,
        (false, _, _) => false,
    };

    Ok(RecomputeSelection {
        kept_chunk_indices,
        should_recompute,
    })
}

/// One stored chunk's pre-RoPE key/value payload together with its compact frame count.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CachedChunkEntry<T> {
    frames: usize,
    payload: T,
}

/// Per-layer KV cache slot storing pre-RoPE KV chunks and their compact frame ranges.
#[derive(Debug, Clone)]
struct LayerKvSlot<T> {
    policy: LayerHistoryPolicy,
    entries: Vec<CachedChunkEntry<T>>,
}

impl<T> LayerKvSlot<T> {
    const fn new(policy: LayerHistoryPolicy) -> Self {
        Self {
            policy,
            entries: Vec::new(),
        }
    }

    fn total_frames(&self) -> usize {
        self.entries.iter().map(|e| e.frames).sum()
    }

    fn chunk_count(&self) -> usize {
        self.entries.len()
    }

    fn frame_ranges(&self) -> Vec<FrameRange> {
        let mut cursor = 0usize;
        let mut ranges = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let end = cursor + entry.frames;
            ranges.push(FrameRange {
                start_frame: cursor,
                end_frame: end,
            });
            cursor = end;
        }
        ranges
    }

    /// Trims a `SinkRecent` layer down to at most the sink chunk (`entries[0]`) BEFORE writing.
    fn trim_to_sink(&mut self) {
        if self.policy == LayerHistoryPolicy::SinkRecent && self.entries.len() > 1 {
            self.entries.truncate(1);
        }
    }

    fn append_chunk(&mut self, frames: usize, payload: T) {
        self.trim_to_sink();
        self.entries.push(CachedChunkEntry { frames, payload });
    }

    fn replace_all(&mut self, chunks: Vec<(usize, T)>) -> Result<()> {
        if self.policy == LayerHistoryPolicy::SinkRecent && chunks.len() > 2 {
            return Err(MovieRollError::Invariant(format!(
                "SinkRecent layer may hold at most 2 chunks (sink + recent), got {}",
                chunks.len()
            )));
        }
        self.entries = chunks
            .into_iter()
            .map(|(frames, payload)| CachedChunkEntry { frames, payload })
            .collect();
        Ok(())
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Generic HieraKV cache parameterized over backend KV tensor storage `T`.
///
/// Layers `[0, full_history_block_num)` use [`LayerHistoryPolicy::FullHistory`];
/// layers `[full_history_block_num, num_layers)` use [`LayerHistoryPolicy::SinkRecent`].
#[derive(Debug, Clone)]
pub struct HieraKvCache<T> {
    num_layers: usize,
    full_history_block_num: usize,
    recompute_threshold: usize,
    layers: Vec<LayerKvSlot<T>>,
}

impl<T> HieraKvCache<T> {
    /// Creates an empty HieraKV cache for `num_layers` double-stream blocks.
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if `num_layers == 0` or
    /// `full_history_block_num > num_layers`.
    pub fn new(
        num_layers: usize,
        full_history_block_num: usize,
        recompute_threshold: usize,
    ) -> Result<Self> {
        if num_layers == 0 {
            return Err(MovieRollError::InvalidConfig(
                "num_layers must be positive".to_owned(),
            ));
        }
        if full_history_block_num > num_layers {
            return Err(MovieRollError::InvalidConfig(format!(
                "full_history_block_num ({full_history_block_num}) exceeds num_layers \
                 ({num_layers})"
            )));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for idx in 0..num_layers {
            let policy = if idx < full_history_block_num {
                LayerHistoryPolicy::FullHistory
            } else {
                LayerHistoryPolicy::SinkRecent
            };
            layers.push(LayerKvSlot::new(policy));
        }
        Ok(Self {
            num_layers,
            full_history_block_num,
            recompute_threshold,
            layers,
        })
    }

    /// Total number of transformer layers tracked.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Number of shallow layers keeping full history.
    #[must_use]
    pub const fn full_history_block_num(&self) -> usize {
        self.full_history_block_num
    }

    /// Returns the history policy for `layer_idx`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `layer_idx >= num_layers`.
    pub fn layer_policy(&self, layer_idx: usize) -> Result<LayerHistoryPolicy> {
        self.layers
            .get(layer_idx)
            .map(|l| l.policy)
            .ok_or_else(|| MovieRollError::Invariant(format!("layer_idx {layer_idx} out of range")))
    }

    /// Number of cached chunks currently stored in layer `0` (the reference full-history layer).
    ///
    /// Returns `0` when `full_history_block_num == 0` (all layers are `SinkRecent`).
    #[must_use]
    pub fn full_history_chunk_count(&self) -> usize {
        if self.full_history_block_num == 0 {
            return 0;
        }
        self.layers.first().map_or(0, LayerKvSlot::chunk_count)
    }

    /// Returns `true` when the full-history layer has reached `recompute_threshold`.
    #[must_use]
    pub fn should_recompute_on_threshold(&self) -> bool {
        self.recompute_threshold > 0 && self.full_history_chunk_count() >= self.recompute_threshold
    }

    /// Compact cached latent frame count for `layer_idx`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `layer_idx >= num_layers`.
    pub fn layer_cached_frames(&self, layer_idx: usize) -> Result<usize> {
        self.layers
            .get(layer_idx)
            .map(LayerKvSlot::total_frames)
            .ok_or_else(|| MovieRollError::Invariant(format!("layer_idx {layer_idx} out of range")))
    }

    /// Compact 0-based frame ranges stored in `layer_idx`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `layer_idx >= num_layers`.
    pub fn layer_frame_ranges(&self, layer_idx: usize) -> Result<Vec<FrameRange>> {
        self.layers
            .get(layer_idx)
            .map(LayerKvSlot::frame_ranges)
            .ok_or_else(|| MovieRollError::Invariant(format!("layer_idx {layer_idx} out of range")))
    }

    /// Read-only view of all cached chunk payloads in `layer_idx` (used by `DenoisePass`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `layer_idx >= num_layers`.
    pub fn layer_payloads(&self, layer_idx: usize) -> Result<Vec<&T>> {
        let slot = self.layers.get(layer_idx).ok_or_else(|| {
            MovieRollError::Invariant(format!("layer_idx {layer_idx} out of range"))
        })?;
        Ok(slot.entries.iter().map(|e| &e.payload).collect())
    }

    /// Appends one `t = 0` encoded clean chunk to `layer_idx`.
    ///
    /// For [`LayerHistoryPolicy::SinkRecent`] layers, trims back to `{sink}` **before** writing
    /// so the layer holds strictly `{sink, recent}` afterwards.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `layer_idx >= num_layers` or `frames == 0`.
    pub fn append_clean_chunk(
        &mut self,
        layer_idx: usize,
        frames: usize,
        payload: T,
    ) -> Result<()> {
        if frames == 0 {
            return Err(MovieRollError::Invariant(
                "cannot append a zero-frame KV chunk".to_owned(),
            ));
        }
        let slot = self.layers.get_mut(layer_idx).ok_or_else(|| {
            MovieRollError::Invariant(format!("layer_idx {layer_idx} out of range"))
        })?;
        slot.append_chunk(frames, payload);
        Ok(())
    }

    /// Atomically replaces a layer's cached chunks after FBCA KV recomputation (`P4`).
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if `layer_idx >= num_layers`, any chunk has 0 frames,
    /// or a `SinkRecent` layer receives more than 2 chunks.
    pub fn replace_recomputed(&mut self, layer_idx: usize, chunks: Vec<(usize, T)>) -> Result<()> {
        if chunks.iter().any(|(f, _)| *f == 0) {
            return Err(MovieRollError::Invariant(
                "recomputed KV chunks must all have positive frame counts".to_owned(),
            ));
        }
        let slot = self.layers.get_mut(layer_idx).ok_or_else(|| {
            MovieRollError::Invariant(format!("layer_idx {layer_idx} out of range"))
        })?;
        slot.replace_all(chunks)
    }

    /// Clears all cached chunks across every layer (called on soft-clear or rollout end).
    pub fn clear(&mut self) {
        for slot in &mut self.layers {
            slot.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hierakv_trims_sink_recent_before_write() {
        let cache = HieraKvCache::<u32>::new(54, 6, 18);
        assert!(cache.is_ok());
        let mut cache = cache.unwrap_or_else(|_| unreachable!());

        // Push 5 chunks: chunk 0 has 5 frames (T2V), chunks 1..5 have 4 frames each.
        for chunk_id in 0..5_u32 {
            let frames = if chunk_id == 0 { 5 } else { 4 };
            for layer in 0..54 {
                assert!(cache.append_clean_chunk(layer, frames, chunk_id).is_ok());
            }
        }

        // Shallow layer 0 keeps all 5 chunks (5 + 4*4 = 21 frames).
        assert_eq!(cache.layer_cached_frames(0).unwrap_or(0), 21);
        assert_eq!(
            cache.layer_payloads(0).unwrap_or_default(),
            vec![&0, &1, &2, &3, &4]
        );

        // Deep layer 6 keeps strictly {sink=0, recent=4} (5 + 4 = 9 frames).
        assert_eq!(cache.layer_cached_frames(6).unwrap_or(0), 9);
        assert_eq!(cache.layer_payloads(6).unwrap_or_default(), vec![&0, &4]);
        let ranges = cache.layer_frame_ranges(6).unwrap_or_default();
        assert_eq!(
            ranges,
            vec![
                FrameRange {
                    start_frame: 0,
                    end_frame: 5
                },
                FrameRange {
                    start_frame: 5,
                    end_frame: 9
                }
            ]
        );
    }

    #[test]
    fn test_select_recompute_chunks_keeps_sink_event_midpoints_and_recent_k() {
        // 18 chunks across 2 events: [0, 9) and [9, 18)
        let sel = select_recompute_chunks(
            18,
            &[(0, 9), (9, 18)],
            3,
            RecomputeTrigger::ThresholdReached,
            SamplingMode::Distilled,
        );
        assert!(sel.is_ok());
        if let Ok(s) = sel {
            assert!(s.should_recompute);
            // sink=0, mid(0..9)=4, mid(9..18)=13, recent_3={15, 16, 17}
            assert_eq!(s.kept_chunk_indices, vec![0, 4, 13, 15, 16, 17]);
        }

        // When nothing compresses (e.g. 3 chunks total, recent_k=3):
        // Distilled skips threshold trigger but forces event transition.
        let no_comp_thresh = select_recompute_chunks(
            3,
            &[(0, 3)],
            3,
            RecomputeTrigger::ThresholdReached,
            SamplingMode::Distilled,
        );
        assert!(no_comp_thresh.is_ok());
        assert!(
            !no_comp_thresh
                .unwrap_or_else(|_| unreachable!())
                .should_recompute
        );

        let no_comp_ev = select_recompute_chunks(
            3,
            &[(0, 3)],
            3,
            RecomputeTrigger::EventTransition,
            SamplingMode::Distilled,
        );
        assert!(no_comp_ev.is_ok());
        assert!(
            no_comp_ev
                .unwrap_or_else(|_| unreachable!())
                .should_recompute
        );
    }
}
