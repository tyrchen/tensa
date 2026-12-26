//! Zero-MLX native Apple Metal 4 speech-to-text, dual-track verbatim/clean filler detection, and
//! 10 ms word-level forced alignment engine for `CohereLabs/cohere-transcribe-2.0`
//! (`clade:DES-405`).
//!
//! # Quick Example
//!
//! ```no_run
//! use tensa_cohere_asr::engine::{EngineConfig, Language, TranscribeEngine, TranscribeOptions};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let mut engine = TranscribeEngine::from_pretrained(EngineConfig::default()).await?;
//! let mut opts = TranscribeOptions::default();
//! opts.language = Language::En;
//! let res = engine.transcribe_file("speech.wav", &opts)?;
//! println!("{} ({:.1}x realtime)", res.text, res.metrics.realtime_factor);
//! # Ok(())
//! # }
//! ```
pub mod config;
#[allow(clippy::module_inception)]
pub mod engine;
pub mod hub;
pub mod lora_train;
pub mod model;

pub use config::ModelConfig;
pub use engine::{
    DEFAULT_MODEL, EngineConfig, EngineError, FULL_MODEL, NANO_MODEL, TranscribeEngine,
};
pub use lora_train::{
    AsrLoraConfig, AsrLoraInfo, AsrLoraMetrics, AsrLoraTrainer, AsrTrainingSample,
    load_asr_lora_adapter,
};

pub use crate::core::{
    AlignResult, AlignmentParams, CoreError, DiffKind, DiffSegment, DualTranscribeResult,
    FillerSpan, Language, MelConfig, Precision, SAMPLE_RATE, StreamEvent, TranscribeMetrics,
    TranscribeOptions, TranscribeResult, TranscriptMode, WordTimestamp, format_srt, format_vtt,
};
