//! Native Rust streaming long-form video generation engine for **`MovieRoll`**
//! (`Tencent-Hunyuan/MovieRoll`, `MovieRoll-16164-MMDiT`) inside `tensa`
//! (`clade:RFC-170`, `clade:DES-578`, `clade:PLAN-143`).
//!
//! This crate enforces the load-bearing numerical and architectural invariants of `MovieRoll`
//! at the type and module boundary:
//! - Strict separation between read-only denoising passes and `t = 0` clean-chunk KV encoding
//! - `HieraKV` hierarchical cache compression (`6` full-history + `48` sink-recent blocks)
//! - Compact 0-based 3D `RoPE` (`[16, 56, 56]`) and atomic KV recomputation
//! - `AdaLN-128` SVD modulation folding and rowwise `INT8 W8A8` quantization
//! - Streaming Causal 3D VAE (`16x16x4`, `32ch`) with incremental fMP4/MP4 output
//! - VRAM-tiered execution planning across Apple Silicon unified memory and NVIDIA CUDA GPUs
#![forbid(unsafe_code)]

pub mod backend;
pub mod core;
pub mod dit;
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub mod gpu;
pub mod pipeline;
pub mod text;
pub mod vae;

pub use crate::{
    backend::{AttentionPolicy, DenseReason, KvChunk, MovieRollLinear, WeightStorage},
    core::{
        AdaLnBasis, AnnealCfg, CheckpointMetadata, ChunkAction, CompactRopeTable, DenoiseStepSpec,
        DeterministicRng, DeviceMemorySnapshot, EventChunkSpan, EventPrompt,
        FlowMatchStreamingScheduler, FrameRange, HieraKvCache, KvPlacement, LayerHistoryPolicy,
        MovieRollArchConfig, MovieRollConfig, MovieRollError, MovieRollModelPaths,
        MovieRollModelRegistry, MovieRollRequest, QuantFormat, RecomputeSelection,
        RecomputeTrigger, Result, RollingQueue, RoundPhase, RoundPlan, SamplingMode,
        StreamingSchedulerWrapper, TaskMode, VramPlan, VramTier, VramTierPlanner,
        compute_chunk_sizes, compute_event_chunk_spans,
    },
    dit::{MMDoubleStreamBlock, MovieRollDit, MovieRollDitEngine, MovieRollKvState, TextCondition},
    pipeline::{
        DecodedChunk, GenerationStats, MovieRollPipeline, MovieRollProgress, MuxMode,
        StreamingMp4Muxer,
    },
    text::{
        DEFAULT_PROMPT_CACHE_CAPACITY, DeterministicTextConditioner, EncodedPrompt,
        PromptEmbedLruCache, TextConditioner, render_video_prompt_template,
    },
    vae::{
        AttentionTCache, ConvTCache, DecoderStreamState, RgbFrame, StreamingVae,
        SyntheticStreamingVae, VaeConfig,
    },
};
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use crate::{
    dit::{GpuKvChunk, GpuMovieRollDit},
    gpu::{GpuLinear, GpuWeightStorage, MovieRollGpu},
    text::{
        BYT5_EOS_TOKEN_ID, BYT5_MAX_LEN, ByT5Config, DEFAULT_QWEN_HIDDEN_STATE_SKIP,
        DualTextEncoder, LazyByT5GlyphEncoder, Qwen25VlConfig, Qwen25VlTextEncoder,
    },
    vae::GpuStreamingCausalVae3d,
};
