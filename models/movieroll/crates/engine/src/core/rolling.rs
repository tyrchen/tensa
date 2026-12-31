//! Rolling window queue state machine driving MovieRoll's prefill -> steady -> drain rollout
//! (`movieroll/models/transformers/modules/rolling_queue.py`, `clade:DES-578` §2).

use std::collections::VecDeque;

use crate::core::{
    chunking::EventChunkSpan,
    error::{MovieRollError, Result},
};

/// One chunk currently residing inside the active denoising window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowChunk {
    /// Zero-based generated chunk index (`0..num_gen_chunks`).
    pub gen_chunk_index: usize,
    /// Global output chunk index (equals `gen_chunk_index` in T2V, `gen_chunk_index + 1` in I2V).
    pub global_chunk_index: usize,
    /// Number of latent frames in this chunk (`1 + C` or `C`).
    pub latent_frames: usize,
    /// Event prompt index owning this chunk.
    pub event_index: usize,
    /// Current progress along the window ladder (`0` = newest/noisiest, `window_size - 1` =
    /// cleanest).
    pub age_slots: usize,
}

/// Phase of a rolling round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundPhase {
    /// Window is growing from `1` chunk up to `window_size`.
    Prefill,
    /// Window is full (`window_size` chunks); each round emits one clean chunk and pushes a new
    /// one.
    Steady,
    /// All noisy chunks have been pushed; remaining chunks drain out until empty.
    Drain,
}

/// Action to take on a popped clean chunk after denoising finishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkAction {
    /// Encode into the KV cache at `t = 0` (non-final chunk).
    EncodeToKvCache {
        /// Whether this popped chunk crosses an event boundary relative to the next chunk.
        event_transition: bool,
    },
    /// Final chunk of the entire video — skip KV encoding (nobody will read it).
    EmitFinalSkipKv,
}

/// Deterministic plan emitted by [`RollingQueue::next_round`] for one denoising round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundPlan {
    /// Zero-based round index (`0..total_rounds`).
    pub round_index: usize,
    /// Current rollout phase.
    pub phase: RoundPhase,
    /// New noisy chunk pushed at the start of this round (if any).
    pub pushed_chunk: Option<WindowChunk>,
    /// Snapshot of chunks in the active window (cleanest first, noisiest last).
    pub active_window: Vec<WindowChunk>,
    /// Event prompt index driving text conditioning for this round (always the cleanest chunk's
    /// event).
    pub active_event_index: usize,
    /// Chunk popped as fully clean at the end of this round (if any), paired with its KV action.
    pub popped_clean: Option<(WindowChunk, ChunkAction)>,
}

/// Stateful scheduler of MovieRoll's rolling window.
///
/// Enforces:
/// - Total active rounds equals `num_gen_chunks + window_size - 1` (each chunk spends exactly
///   `window_size` rounds in the window before popping clean).
/// - Active prompt always tracks the cleanest chunk (`active_window[0].event_index`).
/// - The final generated chunk is never encoded into the KV cache.
#[derive(Debug, Clone)]
pub struct RollingQueue {
    window_size: usize,
    global_chunk_offset: usize,
    gen_chunk_sizes: Vec<usize>,
    chunk_events: Vec<usize>,
    window: VecDeque<WindowChunk>,
    next_push_idx: usize,
    round_index: usize,
}

impl RollingQueue {
    /// Creates a new rolling queue from generated chunk sizes and event spans.
    ///
    /// Pass `global_chunk_offset = 0` for T2V and `1` for I2V (where chunk 0 is the anchor image).
    ///
    /// # Errors
    /// Returns [`MovieRollError::InvalidConfig`] if `window_size == 0`, `gen_chunk_sizes` is
    /// empty, or `event_spans` does not cover `0..gen_chunk_sizes.len()`.
    pub fn new(
        window_size: usize,
        global_chunk_offset: usize,
        gen_chunk_sizes: Vec<usize>,
        event_spans: &[EventChunkSpan],
    ) -> Result<Self> {
        if window_size == 0 {
            return Err(MovieRollError::InvalidConfig(
                "window_size must be positive".to_owned(),
            ));
        }
        if gen_chunk_sizes.is_empty() || gen_chunk_sizes.contains(&0) {
            return Err(MovieRollError::InvalidConfig(
                "gen_chunk_sizes must be non-empty and contain only positive frame counts"
                    .to_owned(),
            ));
        }
        let n = gen_chunk_sizes.len();
        let mut chunk_events = vec![usize::MAX; n];
        for span in event_spans {
            if span.end_chunk > n {
                return Err(MovieRollError::InvalidConfig(format!(
                    "event span end ({}) exceeds generated chunks ({n})",
                    span.end_chunk
                )));
            }
            for slot in chunk_events
                .iter_mut()
                .take(span.end_chunk)
                .skip(span.start_chunk)
            {
                *slot = span.event_index;
            }
        }
        if chunk_events.contains(&usize::MAX) {
            return Err(MovieRollError::InvalidConfig(
                "event_spans did not cover every generated chunk".to_owned(),
            ));
        }

        Ok(Self {
            window_size,
            global_chunk_offset,
            gen_chunk_sizes,
            chunk_events,
            window: VecDeque::with_capacity(window_size),
            next_push_idx: 0,
            round_index: 0,
        })
    }

    /// Total number of denoising rounds required to emit all chunks cleanly.
    #[must_use]
    pub fn total_rounds(&self) -> usize {
        self.gen_chunk_sizes.len() + self.window_size - 1
    }

    /// Number of generated chunks scheduled in this rollout.
    #[must_use]
    pub fn num_gen_chunks(&self) -> usize {
        self.gen_chunk_sizes.len()
    }

    /// Returns `true` when all chunks have been pushed and drained cleanly.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.next_push_idx >= self.gen_chunk_sizes.len() && self.window.is_empty()
    }

    /// Advances the rolling state machine by one denoising round and returns its [`RoundPlan`].
    ///
    /// Returns `Ok(None)` once [`Self::is_finished`] is `true`.
    ///
    /// # Errors
    /// Returns [`MovieRollError::Invariant`] if internal indices are ever inconsistent.
    pub fn next_round(&mut self) -> Result<Option<RoundPlan>> {
        if self.is_finished() {
            return Ok(None);
        }

        // 1. Push a fresh noisy chunk if any remain.
        let pushed_chunk =
            if self.next_push_idx < self.gen_chunk_sizes.len() {
                let idx = self.next_push_idx;
                let latent_frames = *self.gen_chunk_sizes.get(idx).ok_or_else(|| {
                    MovieRollError::Invariant("push index out of bounds".to_owned())
                })?;
                let event_index = *self.chunk_events.get(idx).ok_or_else(|| {
                    MovieRollError::Invariant("event index out of bounds".to_owned())
                })?;
                let chunk = WindowChunk {
                    gen_chunk_index: idx,
                    global_chunk_index: idx + self.global_chunk_offset,
                    latent_frames,
                    event_index,
                    age_slots: 0,
                };
                self.window.push_back(chunk);
                self.next_push_idx += 1;
                Some(chunk)
            } else {
                None
            };

        let active_window: Vec<WindowChunk> = self.window.iter().copied().collect();
        let cleanest = *active_window.first().ok_or_else(|| {
            MovieRollError::Invariant("active window unexpectedly empty".to_owned())
        })?;
        let active_event_index = cleanest.event_index;

        let phase = if pushed_chunk.is_none() {
            RoundPhase::Drain
        } else if active_window.len() < self.window_size {
            RoundPhase::Prefill
        } else {
            RoundPhase::Steady
        };

        // 2. Age every active chunk by one denoising round; pop the head once it completes
        //    `window_size` rounds (`age_slots == window_size`).
        for c in &mut self.window {
            c.age_slots += 1;
        }
        let popped_clean = if self
            .window
            .front()
            .is_some_and(|head| head.age_slots >= self.window_size)
        {
            let head = self
                .window
                .pop_front()
                .ok_or_else(|| MovieRollError::Invariant("popped from empty window".to_owned()))?;
            let is_last = head.gen_chunk_index + 1 == self.gen_chunk_sizes.len();
            let action = if is_last {
                ChunkAction::EmitFinalSkipKv
            } else {
                let next_event = self.chunk_events.get(head.gen_chunk_index + 1).copied();
                let event_transition =
                    next_event.is_some_and(|next_ev| next_ev != head.event_index);
                ChunkAction::EncodeToKvCache { event_transition }
            };
            Some((head, action))
        } else {
            None
        };

        let round_index = self.round_index;
        self.round_index += 1;

        Ok(Some(RoundPlan {
            round_index,
            phase,
            pushed_chunk,
            active_window,
            active_event_index,
            popped_clean,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{chunking::compute_event_chunk_spans, config::SamplingMode};

    #[test]
    fn test_rolling_queue_full_lifecycle_and_event_transition() {
        let spans = compute_event_chunk_spans(8, 2, SamplingMode::Distilled);
        assert!(spans.is_ok());
        let spans = spans.unwrap_or_default();
        let sizes = vec![5, 4, 4, 4, 4, 4, 4, 4];
        let queue = RollingQueue::new(5, 0, sizes, &spans);
        assert!(queue.is_ok());
        let mut queue = queue.unwrap_or_else(|_| unreachable!());
        assert_eq!(queue.total_rounds(), 12);

        let mut emitted = Vec::new();
        let mut transitions = Vec::new();
        let mut rounds = 0usize;
        while let Ok(Some(plan)) = queue.next_round() {
            rounds += 1;
            assert!(plan.active_window.len() <= 5);
            if let Some((chunk, action)) = plan.popped_clean {
                emitted.push(chunk.gen_chunk_index);
                match action {
                    ChunkAction::EncodeToKvCache { event_transition } => {
                        if event_transition {
                            transitions.push(chunk.gen_chunk_index);
                        }
                    }
                    ChunkAction::EmitFinalSkipKv => {
                        assert_eq!(chunk.gen_chunk_index, 7);
                    }
                }
            }
        }
        assert_eq!(rounds, 12);
        assert_eq!(emitted, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(transitions, vec![3]); // event 0 owns 0..4, event 1 owns 4..8
        assert!(queue.is_finished());
    }
}
