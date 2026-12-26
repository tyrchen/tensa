//! Fish Audio Realtime1-Mini Automatic Turn Detection (ATD) engine on `tensa` Metal/CUDA
//! (`clade:RFC-134`).
//!
//! Combines `fish-audio-encoder` (16 kHz streaming log-mel + 0.6B causal encoder), the 32-layer
//! 4B hybrid GDN + GQA backbone (reusing `qwen4-rs-backend` kernels), an 8-row fast turn head,
//! and the streaming post-processing decode chain.
pub mod config;
pub mod decode_chain;
pub mod error;
pub mod model;
pub mod session;

pub use config::{
    AtdRopeParams, DecodeDefaults, FishAtdConfig, FishAtdTextConfig, StateTokenIds,
    TurnDetectionConfig,
};
pub use decode_chain::{
    ALL_TURN_TOKENS, AggregatorParams, EVENT_TOKENS, HARD_RESET_CHUNKS, RESET_QUIET_CHUNKS,
    SOFT_RESET_CHUNKS, SessionReset, SessionResetPolicy, TurnStateMachine, TurnToken,
    TwoChunkAggregator,
};
pub use error::{FishAtdError, Result};
pub use model::{AtdCache, CHUNK_TOKENS, FishAtdModel};
pub use session::{AtdSessionOptions, AtdStreamingSession, ChunkResult};
