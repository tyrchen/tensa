//! Native Metal / CUDA full-duplex speech-to-speech inference engine for
//! `inclusionAI/LLaDA3.0-Live` (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
//!
//! Consolidated single-crate engine (`clade:RFC-157`) built entirely atop shared `tensa-ops`
//! compute kernels (`SharedMlaOps`, `SharedDeltaAttnOps`, `SharedRopeShiftOps`,
//! `SharedSwiGluMoeOps`, `SharedMoeRouterOps`, `SharedAudioInferOps`, `SharedQuantOps`).
#![forbid(unsafe_code)]

pub mod audio_enc;
pub mod config;
pub mod error;
pub mod ops;
pub mod protocol;
pub mod thinker;
pub mod weights;

pub use audio_enc::{AuTLeft8State, AudioEncoder, AudioEncoderWeights, WhisperLogMel};
pub use config::{
    AudioEncoderConfig, Code2WavConfig, ComponentPaths, DUPLEX_CHUNK_SAMPLES, DecodeMode,
    DuplexConfig, DuplexProtocolConfig, DuplexSpecialIds, INPUT_SAMPLE_RATE, Llada3LiveRootConfig,
    Llada3TalkerRootConfig, Llada3ThinkerRootConfig, OUTPUT_SAMPLE_RATE, SelfSpecConfig,
    TALKER_FRAME_SAMPLES, TalkerBackboneConfig, TemporalMtpConfig, ThinkerInnerConfig,
    ThinkerTextConfig, WeightPrecision, safe_join_relative,
};
pub use error::{Llada3Error, Result};
pub use ops::{Llada3Backend, Llada3Ops};
pub use protocol::{
    DelegationParser, DuplexProtocol, DuplexState, MAX_DUPLEX_CHUNK_TOKENS, ParsedDuplexChunk,
    SpeechPolicy,
};
pub use thinker::{ThinkerCache, ThinkerEngine, ThinkerGenResult};
pub use weights::ThinkerWeights;
