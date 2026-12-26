//! Pluggable streaming TTS trait ([`TalkerStream`]) and sample-clock playout synchronizer
//! (`clade:RFC-134`).
//!
//! Phase 1 binds [`TalkerStream`] to `VoxCPM2` (`SynthesizeStream` 48 kHz -> 24 kHz decimation);
//! future phases can swap in `fishaudio/s2-pro` with zero changes to `fish-duplex`.

use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, atomic::AtomicBool},
};

use tokio::sync::mpsc;

/// One synthesized 24 kHz mono PCM audio chunk tagged with its sentence transcript and generation.
#[derive(Debug, Clone)]
pub struct TalkerAudioChunk {
    /// Monotonic generation ID to drop stale audio after barge-in or draft cancellation.
    pub generation_id: u64,
    /// Optional transcript text associated with this sentence (carried on the first chunk).
    pub sentence_text: Option<String>,
    /// Normalized `[-1.0, 1.0]` mono PCM samples at `24 kHz`.
    pub pcm_24k: Vec<f32>,
    /// True if this is the final chunk for this sentence.
    pub is_sentence_end: bool,
}

/// Pluggable streaming TTS interface consumed by [`crate::duplex::DuplexSession`].
pub trait TalkerStream: fmt::Debug + Send + Sync + 'static {
    /// Starts streaming synthesis for `sentence` tagged with `generation_id`, sending 24 kHz PCM
    /// chunks to `tx` until completion or `cancel` becomes `true`.
    fn synthesize_sentence(
        &self,
        generation_id: u64,
        sentence: String,
        voice: Option<String>,
        cancel: Arc<AtomicBool>,
        tx: mpsc::Sender<TalkerAudioChunk>,
    );
}

#[derive(Debug, Clone)]
struct QueuedUtterance {
    text: String,
    samples_24k: VecDeque<f32>,
    total_samples: usize,
    played_samples: usize,
}

/// Tracks queued assistant audio against the caller's sample clock so barge-in truncates the
/// conversation history to the exact portion the caller has actually heard.
#[derive(Debug, Default)]
pub struct PlayoutSynchronizer {
    queue: VecDeque<QueuedUtterance>,
    heard_sentences: Vec<String>,
    total_played_samples_24k: u64,
    turn_played_samples_24k: u64,
}

impl PlayoutSynchronizer {
    /// Creates an empty playout synchronizer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a synthesized 24 kHz audio chunk for a sentence.
    pub fn push_chunk(&mut self, chunk: TalkerAudioChunk) {
        if let Some(text) = chunk.sentence_text {
            self.queue.push_back(QueuedUtterance {
                text,
                samples_24k: chunk.pcm_24k.iter().copied().collect(),
                total_samples: chunk.pcm_24k.len(),
                played_samples: 0,
            });
        } else if let Some(back) = self.queue.back_mut() {
            back.samples_24k.extend(chunk.pcm_24k.iter().copied());
            back.total_samples += chunk.pcm_24k.len();
        }
    }

    /// Returns `true` if there is queued audio awaiting playout.
    #[must_use]
    pub fn is_playing(&self) -> bool {
        self.queue.iter().any(|u| !u.samples_24k.is_empty())
    }

    /// Advances playout by at most `budget_samples_24k` (driven by incoming caller audio samples
    /// on the sample clock!), returning `(pcm_24k_to_send, newly_started_transcripts)`.
    pub fn pull_samples(&mut self, budget_samples_24k: usize) -> (Vec<f32>, Vec<String>) {
        let mut out = Vec::with_capacity(budget_samples_24k);
        let mut transcripts = Vec::new();
        let mut remaining = budget_samples_24k;

        while remaining > 0 {
            let Some(front) = self.queue.front_mut() else {
                break;
            };
            if front.played_samples == 0 && !front.samples_24k.is_empty() {
                transcripts.push(front.text.clone());
            }
            let take = remaining.min(front.samples_24k.len());
            for _ in 0..take {
                if let Some(s) = front.samples_24k.pop_front() {
                    out.push(s);
                }
            }
            front.played_samples += take;
            self.total_played_samples_24k += take as u64;
            self.turn_played_samples_24k += take as u64;
            remaining -= take;

            if front.samples_24k.is_empty()
                && let Some(done) = self.queue.pop_front()
                && done.played_samples > 0
            {
                self.heard_sentences.push(done.text);
            }
        }
        (out, transcripts)
    }

    /// Immediately stops playout on barge-in and returns the exact transcript heard by the caller
    /// (complete sentences + proportional char prefix of any partially played sentence).
    pub fn interrupt_and_collect_heard(&mut self) -> String {
        let mut parts = std::mem::take(&mut self.heard_sentences);
        if let Some(partial) = self.queue.pop_front()
            && partial.played_samples > 0
            && partial.total_samples > 0
        {
            let ratio = (partial.played_samples as f64) / (partial.total_samples as f64);
            let total_chars = partial.text.chars().count();
            let heard_chars = ((total_chars as f64) * ratio).ceil() as usize;
            let prefix: String = partial.text.chars().take(heard_chars.max(1)).collect();
            parts.push(prefix);
        }
        self.queue.clear();
        self.turn_played_samples_24k = 0;
        parts.join(" ")
    }

    /// Finishes normal playout and returns the complete spoken transcript.
    pub fn finish_and_collect_heard(&mut self) -> String {
        let mut parts = std::mem::take(&mut self.heard_sentences);
        while let Some(u) = self.queue.pop_front() {
            if u.played_samples > 0 {
                parts.push(u.text);
            }
        }
        self.turn_played_samples_24k = 0;
        parts.join(" ")
    }

    /// Clears all buffered audio without recording heard transcript (used when an `eager` draft
    /// is discarded on `EV_RESUMED`).
    pub fn discard_all(&mut self) {
        self.queue.clear();
        self.heard_sentences.clear();
        self.turn_played_samples_24k = 0;
    }

    /// Total 24 kHz samples played to the caller across this session.
    #[must_use]
    pub const fn total_played_samples_24k(&self) -> u64 {
        self.total_played_samples_24k
    }

    /// 24 kHz samples played during the current assistant turn (resets per turn).
    #[must_use]
    pub const fn turn_played_samples_24k(&self) -> u64 {
        self.turn_played_samples_24k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_truncate_heard_transcript_proportionally_on_barge_in() {
        let mut sync = PlayoutSynchronizer::new();
        sync.push_chunk(TalkerAudioChunk {
            generation_id: 1,
            sentence_text: Some("Hello world.".to_owned()),
            pcm_24k: vec![0.1; 100],
            is_sentence_end: true,
        });
        sync.push_chunk(TalkerAudioChunk {
            generation_id: 1,
            sentence_text: Some("Second sentence here.".to_owned()),
            pcm_24k: vec![0.2; 100],
            is_sentence_end: true,
        });

        // Play all of sentence 1 (100 samples) + half of sentence 2 (50 samples).
        let (pcm, started) = sync.pull_samples(150);
        assert_eq!(pcm.len(), 150);
        assert_eq!(started, vec!["Hello world.", "Second sentence here."]);
        assert!(sync.is_playing());

        // Barge-in interrupts at 50% of sentence 2!
        let heard = sync.interrupt_and_collect_heard();
        assert!(
            heard.starts_with("Hello world. Second sent"),
            "heard={heard}"
        );
        assert!(
            !heard.ends_with("here."),
            "should truncate unheard tail: {heard}"
        );
        assert!(!sync.is_playing());
    }
}
