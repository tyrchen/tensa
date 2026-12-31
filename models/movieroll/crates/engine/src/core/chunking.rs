//! Chunk layout arithmetic (`[1+C, C, ...]` for T2V, `[1, C, ...]` for I2V),
//! multi-event chunk range partitioning, and quoted glyph-text extraction
//! (`movieroll/models/transformers/modules/chunking.py` & `glyph_text.py`, `clade:DES-578` §1).

use crate::core::{
    config::{SamplingMode, TaskMode},
    error::{MovieRollError, Result},
};

/// Contiguous range of generated chunk indices belonging to a single event prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventChunkSpan {
    /// Zero-based event index in `request.events`.
    pub event_index: usize,
    /// Inclusive first chunk index (in generated-chunk space, excluding the I2V anchor).
    pub start_chunk: usize,
    /// Exclusive end chunk index (in generated-chunk space).
    pub end_chunk: usize,
}

impl EventChunkSpan {
    /// Number of generated chunks assigned to this event.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end_chunk.saturating_sub(self.start_chunk)
    }

    /// Returns `true` when the span covers zero chunks.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start_chunk >= self.end_chunk
    }
}

/// Computes latent frame counts per chunk for a video with `latent_frames` frames.
///
/// MovieRoll invariant (`P1`): `latent_frames % chunk_size == 1` and `latent_frames > chunk_size`.
/// - `TaskMode::T2v`: first chunk absorbs the leftover frame (`[1 + C, C, C, ...]`).
/// - `TaskMode::I2v`: leftover frame becomes chunk 0 anchor (`[1, C, C, ...]`).
///
/// # Errors
/// Returns [`MovieRollError::Invariant`] if `chunk_size == 0` or `latent_frames` violates
/// `latent_frames % chunk_size == 1` or has fewer than 1 generated chunk.
pub fn compute_chunk_sizes(
    latent_frames: usize,
    chunk_size: usize,
    task: TaskMode,
) -> Result<Vec<usize>> {
    if chunk_size == 0 {
        return Err(MovieRollError::Invariant(
            "chunk_size must be positive".to_owned(),
        ));
    }
    if latent_frames <= chunk_size || !(latent_frames - 1).is_multiple_of(chunk_size) {
        return Err(MovieRollError::Invariant(format!(
            "latent_frames ({latent_frames}) must satisfy `(latent_frames - 1) % {chunk_size} == \
             0` and `latent_frames > {chunk_size}`"
        )));
    }
    let num_regular = (latent_frames - 1) / chunk_size;
    match task {
        TaskMode::T2v => {
            let mut sizes = Vec::with_capacity(num_regular);
            sizes.push(chunk_size + 1);
            for _ in 1..num_regular {
                sizes.push(chunk_size);
            }
            Ok(sizes)
        }
        TaskMode::I2v => {
            let mut sizes = Vec::with_capacity(num_regular + 1);
            sizes.push(1);
            for _ in 0..num_regular {
                sizes.push(chunk_size);
            }
            Ok(sizes)
        }
    }
}

/// Partitions `num_gen_chunks` evenly across `num_events` sequential events.
///
/// Matches upstream behavior:
/// - `Distilled`: rejects `num_events > num_gen_chunks` with an error (every event must own at
///   least one chunk).
/// - `Base`: truncates excess trailing events beyond `num_gen_chunks`.
///
/// # Errors
/// Returns [`MovieRollError::InvalidConfig`] if `num_events == 0`, `num_gen_chunks == 0`, or
/// `num_events > num_gen_chunks` under `SamplingMode::Distilled`.
pub fn compute_event_chunk_spans(
    num_gen_chunks: usize,
    num_events: usize,
    mode: SamplingMode,
) -> Result<Vec<EventChunkSpan>> {
    if num_events == 0 {
        return Err(MovieRollError::InvalidConfig(
            "num_events must be at least 1".to_owned(),
        ));
    }
    if num_gen_chunks == 0 {
        return Err(MovieRollError::InvalidConfig(
            "num_gen_chunks must be at least 1".to_owned(),
        ));
    }
    let active_events = if num_events > num_gen_chunks {
        match mode {
            SamplingMode::Distilled => {
                return Err(MovieRollError::InvalidConfig(format!(
                    "distilled mode requires num_events ({num_events}) <= num_gen_chunks \
                     ({num_gen_chunks})"
                )));
            }
            SamplingMode::Base => num_gen_chunks,
        }
    } else {
        num_events
    };

    let base_len = num_gen_chunks / active_events;
    let remainder = num_gen_chunks % active_events;
    let mut spans = Vec::with_capacity(active_events);
    let mut cursor = 0usize;
    for event_index in 0..active_events {
        let len = base_len + usize::from(event_index < remainder);
        let end_chunk = cursor + len;
        spans.push(EventChunkSpan {
            event_index,
            start_chunk: cursor,
            end_chunk,
        });
        cursor = end_chunk;
    }
    Ok(spans)
}

/// Extracts quoted glyph strings from `prompt` in order of appearance, matching
/// `movieroll/models/text_encoders/glyph_text.py` (`"..."` and curly `“...”`).
///
/// Duplicates are dropped while preserving first-occurrence order.
#[must_use]
pub fn extract_glyph_texts(prompt: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = prompt.chars().peekable();
    while let Some(ch) = chars.next() {
        let close = match ch {
            '"' => '"',
            '\u{201C}' => '\u{201D}',
            _ => continue,
        };
        let mut buf = String::new();
        let mut closed = false;
        for inner in chars.by_ref() {
            if inner == close {
                closed = true;
                break;
            }
            buf.push(inner);
        }
        if closed && !out.contains(&buf) {
            out.push(buf);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_chunk_sizes_t2v_and_i2v() {
        // 721 pixel frames -> 181 latent frames -> 45 chunks
        let t2v = compute_chunk_sizes(181, 4, TaskMode::T2v);
        assert!(t2v.is_ok());
        if let Ok(chunks) = t2v {
            assert_eq!(chunks.len(), 45);
            assert_eq!(chunks.first(), Some(&5));
            assert_eq!(chunks.iter().sum::<usize>(), 181);
        }

        let i2v = compute_chunk_sizes(181, 4, TaskMode::I2v);
        assert!(i2v.is_ok());
        if let Ok(chunks) = i2v {
            assert_eq!(chunks.len(), 46);
            assert_eq!(chunks.first(), Some(&1));
            assert_eq!(chunks.get(1), Some(&4));
            assert_eq!(chunks.iter().sum::<usize>(), 181);
        }
    }

    #[test]
    fn test_event_spans_and_distilled_error() {
        let spans = compute_event_chunk_spans(10, 3, SamplingMode::Distilled);
        assert!(spans.is_ok());
        if let Ok(s) = spans {
            assert_eq!(s.len(), 3);
            assert_eq!(s.first().map(EventChunkSpan::len), Some(4));
            assert_eq!(s.get(1).map(EventChunkSpan::len), Some(3));
            assert_eq!(s.get(2).map(EventChunkSpan::len), Some(3));
            assert_eq!(s.last().map(|x| x.end_chunk), Some(10));
        }

        assert!(compute_event_chunk_spans(2, 5, SamplingMode::Distilled).is_err());
        let base = compute_event_chunk_spans(2, 5, SamplingMode::Base);
        assert!(base.is_ok());
        if let Ok(s) = base {
            assert_eq!(s.len(), 2);
        }
    }

    #[test]
    fn test_extract_glyph_texts_straight_and_curly() {
        let p = r#"A neon sign reads "OPEN 24H" beside “咖啡厅” and another "OPEN 24H"."#;
        assert_eq!(extract_glyph_texts(p), vec!["OPEN 24H", "咖啡厅"]);
        assert!(extract_glyph_texts("A fox walking in snow without quotes.").is_empty());
    }

    proptest! {
        #[test]
        fn prop_chunk_sizes_sum_to_latent_frames(k in 1usize..=90, c in 1usize..=8) {
            let latent_frames = k * c + 1;
            let t2v = compute_chunk_sizes(latent_frames, c, TaskMode::T2v);
            prop_assert!(t2v.is_ok());
            if let Ok(v) = t2v {
                prop_assert_eq!(v.iter().sum::<usize>(), latent_frames);
                prop_assert_eq!(v.len(), k);
            }
            let i2v = compute_chunk_sizes(latent_frames, c, TaskMode::I2v);
            prop_assert!(i2v.is_ok());
            if let Ok(v) = i2v {
                prop_assert_eq!(v.iter().sum::<usize>(), latent_frames);
                prop_assert_eq!(v.len(), k + 1);
                prop_assert_eq!(v.first(), Some(&1));
            }
        }
    }
}
