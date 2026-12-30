//! Native Rust streaming long-form video generation engine for **MovieRoll**
//! (`Tencent-Hunyuan/MovieRoll`, `MovieRoll-16164-MMDiT`) inside `tensa`
//! (`clade:RFC-170`, `clade:DES-578`, `clade:PLAN-143`).
//!
//! This crate enforces the load-bearing numerical and architectural invariants of MovieRoll
//! at the type and module boundary:
//! - Strict separation between read-only denoising passes and `t = 0` clean-chunk KV encoding
//! - `HieraKV` hierarchical cache compression (`6` full-history + `48` sink-recent blocks)
//! - Compact 0-based 3D RoPE (`[16, 56, 56]`) and atomic KV recomputation
//! - `AdaLN-128` SVD modulation folding and rowwise `INT8 W8A8` quantization metadata
//! - VRAM-tiered execution planning across Apple Silicon unified memory and NVIDIA CUDA GPUs
#![forbid(unsafe_code)]

pub mod core;

pub use crate::core::{
    AnnealCfg, CheckpointMetadata, ChunkAction, CompactRopeTable, DenoiseStepSpec,
    DeterministicRng, DeviceMemorySnapshot, EventChunkSpan, EventPrompt,
    FlowMatchStreamingScheduler, FrameRange, HieraKvCache, KvPlacement, LayerHistoryPolicy,
    MovieRollArchConfig, MovieRollConfig, MovieRollError, MovieRollModelPaths,
    MovieRollModelRegistry, MovieRollRequest, QuantFormat, RecomputeSelection, Result,
    RollingQueue, RoundPhase, RoundPlan, SamplingMode, StreamingSchedulerWrapper, TaskMode,
    VramPlan, VramTier, VramTierPlanner, WindowChunk,
};
