//! Backend-generic Metal & CUDA hybrid Mamba-2 + ReLU² MoE + NoPE GQA inference engine for
//! `NemotronHForCausalLM` (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) (`clade:RFC-160`).
#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]

pub mod batch_decode;
pub mod batch_prefill;
pub mod cache;
pub mod channel;
pub mod chat;
pub mod config;
pub mod error;
pub mod model;
mod model_layers;
mod model_profile;
mod model_scratch;
pub mod ops;
pub mod prefix_cache;
pub mod sampler;
pub mod session;
pub mod speculative;
pub mod template;
pub mod weights;
pub mod weights_bf16;
pub mod weights_io;
pub mod weights_mlx;
pub mod weights_nvfp4;

pub use batch_decode::{MAX_BATCH_DECODE, PendingBatchDecode};
pub use cache::{
    AttnLayerCache, MambaLayerState, NemotronCache, NemotronKvPrecision, SsmStateBuffer,
};
pub use channel::{
    FinishReason, NemotronChannelParser, NgramLoopBreaker, StopSequenceFilter, StreamDelta,
};
pub use chat::{
    GenerationOptions, GenerationResult, IncrementalDecoder, NemotronChatModel,
    NemotronPromptEncoder,
};
pub use config::{
    AttnSlotIdx, BlockType, LayerIdx, LayerSlot, LoadTimeQuantBits, MambaSlotIdx, MlpSlotIdx,
    MlxQuantConfig, MoeSlotIdx, NemotronConfig, NemotronSchedule, SsmStatePrecision,
};
pub use error::{NemotronError, Result};
pub use model::{NemotronEngine, PREFILL_CHUNK_SIZE, PendingSoloDecode};
pub use model_profile::NemotronProfileBreakdown;
pub use ops::{NemotronBackend, NemotronOps};
pub use prefix_cache::{
    DEFAULT_PREFIX_CACHE_SLOTS, NemotronPrefixCache, PrefixCacheStats, hash_tokens,
};
pub use sampler::{SamplingParams, TokenSampler};
pub use session::{NemotronSessionId, SessionState};
pub use speculative::{
    NgramSpecDrafter, SPEC_STAGE_SLOTS, SpecVerifyOutcome, SpeculativeDecoderConfig,
    SpeculativeMambaStage, SpeculativeRng, SpeculativeSamplingMode, SpeculativeStats,
    SpeculativeVerifyOutcome,
};
pub use template::{
    ChatMessage, ChatRole, NemotronChatTemplate, TemplateRenderOptions, ToolCallRecord,
    ToolDefinition,
};
pub use weights::{
    MambaSideWeights, MoeRouterSideWeights, NemotronLinearTag, NemotronSideWeights,
    NemotronWeightBackend, NemotronWeightFormat, detect_weight_format,
    detect_weight_format_from_dir, load_nemotron_weights,
};
pub use weights_bf16::Bf16Weights;
pub use weights_mlx::MlxAffineWeights;
pub use weights_nvfp4::Nvfp4ModelOptWeights;
