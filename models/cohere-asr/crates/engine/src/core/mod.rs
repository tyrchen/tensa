//! Pure-Rust audio frontend, CTC + word-boundary alignment, verbatim/clean filler diffing, and
//! subtitle export for `cohere-transcribe-rs` (`clade:DES-405`, `clade:RFC-72`).
pub mod align;
pub mod audio;
pub mod diff;
pub mod subtitle;
pub mod types;

pub use align::{
    AlignmentParams, CtcSpan, align_words_single_chunk, ctc_forced_align, is_cjk_or_kana_char,
    is_cjk_or_kana_script, merge_ctc_tokens, place_word_boundaries,
};
pub use audio::{
    AudioChunk, MelConfig, MelSpectrogram, SAMPLE_RATE, decode_audio_bytes, decode_audio_file,
    extract_log_mel, resample_to_16k, slaney_mel_filter_bank, split_audio_chunks_energy,
};
pub use diff::{diff_verbatim_clean, extract_filler_spans};
pub use subtitle::{format_srt, format_vtt};
pub use types::{
    AlignResult, CoreError, DiffKind, DiffSegment, DualTranscribeResult, FillerSpan, Language,
    Precision, StreamEvent, TranscribeMetrics, TranscribeOptions, TranscribeResult, TranscriptMode,
    WordTimestamp,
};
