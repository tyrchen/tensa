//! Consolidated Fish Audio Realtime1-Mini full-duplex voice engine (`clade:RFC-157`,
//! `clade:DES-522`).
#![forbid(unsafe_code)]

/// Automatic Turn Detection (ATD) streaming engine.
pub mod atd;
/// Shared 16 kHz streaming log-mel frontend and 0.6B causal streaming audio encoder.
pub mod audio_encoder;
/// Full-duplex voice agent orchestrator, playout synchronizer, and OpenAI Realtime GA protocol.
pub mod duplex;
/// 35B-A3B speech-in reasoning and tool-calling Thinker engine.
pub mod thinker;
