//! Core mathematical contracts, state machines, configuration, quantization helpers,
//! VRAM tier planning, and safe checkpoint discovery for `tensa-movieroll` (`clade:DES-578`).

pub mod chunking;
pub mod config;
pub mod context_noise;
pub mod error;
pub mod kv_cache;
pub mod quant;
pub mod registry;
pub mod rolling;
pub mod rope;
pub mod scheduler;
pub mod vram_policy;

pub use chunking::{
    EventChunkSpan, compute_chunk_sizes, compute_event_chunk_spans, extract_glyph_texts,
};
pub use config::{
    EventPrompt, MAX_EVENTS, MAX_NUM_FRAMES, MAX_PROMPT_BYTES, MODEL_TYPE, MovieRollArchConfig,
    MovieRollConfig, MovieRollRequest, SamplingMode, TaskMode,
};
pub use context_noise::{DeterministicRng, apply_context_noise};
pub use error::{MovieRollError, Result};
pub use kv_cache::{
    FrameRange, HieraKvCache, LayerHistoryPolicy, RecomputeSelection, RecomputeTrigger,
    select_recompute_chunks,
};
pub use quant::{
    ADALN_DEFAULT_RANK, AdaLnBasis, CheckpointMetadata, INT8_QUANTIZATION_TAG, QuantFormat,
    compute_adaln_basis_svd, dequantize_rowwise_i8, fold_adaln_linear, parse_safetensors_metadata,
    quantize_rowwise_i8, sinusoidal_timestep_embedding,
};
pub use registry::{MovieRollModelPaths, MovieRollModelRegistry, validate_safe_subpath};
pub use rolling::{ChunkAction, RollingQueue, RoundPhase, RoundPlan, WindowChunk};
pub use rope::{CompactRopeTable, RopeSlice};
pub use scheduler::{
    AnnealCfg, DenoiseStepSpec, FlowMatchStreamingScheduler, StreamingSchedulerWrapper,
};
pub use vram_policy::{DeviceMemorySnapshot, KvPlacement, VramPlan, VramTier, VramTierPlanner};
