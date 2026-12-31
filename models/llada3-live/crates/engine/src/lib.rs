//! Native Metal / CUDA full-duplex speech-to-speech inference engine for
//! `inclusionAI/LLaDA3.0-Live` (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
//!
//! Consolidated single-crate engine (`clade:RFC-157`) built entirely atop shared `tensa-ops`
//! compute kernels (`SharedMlaOps`, `SharedDeltaAttnOps`, `SharedRopeShiftOps`,
//! `SharedSwiGluMoeOps`, `SharedMoeRouterOps`, `SharedAudioInferOps`, `SharedQuantOps`).
#![forbid(unsafe_code)]

pub mod audio_enc;
pub mod code2wav;
pub mod config;
pub mod error;
pub mod ops;
pub mod protocol;
pub mod router;
pub mod session;
pub mod talker;
pub mod talker_weights;
pub mod thinker;
pub mod weights;

pub use audio_enc::{AuTLeft8State, AudioEncoder, AudioEncoderWeights, WhisperLogMel};
pub use code2wav::{Code2WavDecoder, Code2WavStreamState, Code2WavWeights};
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
pub use router::{RouterStreamConfig, ThinkerToTalkerRouter};
pub use session::{
    DuplexChunkTelemetry, DuplexTurnEvent, FullDuplexConfig, FullDuplexSession, Llada3LiveBundle,
};
pub use talker::{
    TalkerCache, TalkerEngine, TalkerFrameResult, TalkerSamplingConfig, make_talker_rng,
};
pub use talker_weights::TalkerWeights;
pub use thinker::{ThinkerCache, ThinkerEngine, ThinkerGenResult};
pub use weights::ThinkerWeights;
