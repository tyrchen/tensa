//! Native backend-generic `inkling2_loop` (Inkling-2 / Neutrino-2 architecture) looped MoE
//! inference engine for Tensa (`clade:DES-525`, `clade:RES-289`, `clade:PLAN-121`).
//!
//! Consolidated into a single model crate per `clade:RFC-157` with `#![forbid(unsafe_code)]`,
//! compile-time separation of physical layers (`PhysLayerIdx`), logical cache slots
//! (`CacheSlotIdx`), and forward visit steps (`VisitStepIdx`), plus a pluggable
//! [`Inkling2WeightBackend`] trait.
#![forbid(unsafe_code)]

pub mod cache;
pub mod chat;
pub mod config;
pub mod error;
pub mod fa_kernels;
mod kernel_params;
pub mod kernels;
pub mod model;
mod model_aux;
pub mod protocol;
pub mod schedule;
pub mod weights;
mod weights_io;

pub use cache::{
    KV_PAGE_SIZE, KvPrecision, KvSlot, LoopedStateCache, SWA_RING_SLACK, SlotConvOffsets,
    estimate_cache_memory_bytes,
};
pub use chat::{
    Inkling2ChatModel, PREFILL_CHUNK_SIZE, SessionId, count_chat_tokens_with_tokenizer,
};
pub use config::{Inkling2Config, Inkling2MtpConfig, Inkling2TextConfig, LoopConfig};
pub use error::{Inkling2Error, Result};
pub use fa_kernels::{
    InkFaReduceParams, InkKvAppendPagedParams, InkRelBiasFaParams, Inkling2FaKernels,
    MAX_FA_SPLITS, choose_decode_splits,
};
pub use kernels::{
    InkAttnResParams, InkDynamicSConvParams, InkElemParams, InkEmbedNormParams, InkKvAppendParams,
    InkLinearParams, InkMoeRouterParams, InkMsgGateParams, InkRelBiasAttnParams, InkRmsNormParams,
    InkStaticSConvParams, Inkling2Backend, Inkling2Kernels, Inkling2OpBundle,
};
pub use model::Inkling2Model;
pub use model_aux::ForwardOutput;
pub use protocol::{
    CTRL_IM_END, CTRL_IM_START, CTRL_TEXT, CTRL_THINKING, CTRL_TOOL_CALL, CTRL_TOOL_RESULT,
    ChannelParser, ChatMessage, ChatRole, FinishReason, GenerationOptions, GenerationResult,
    MAX_CHAT_MESSAGES, MAX_STOP_BYTES, MAX_STOP_SEQUENCES, MAX_TOOLS, NgramLoopBreaker,
    ParserChannel, ReasoningEffort, StopSequenceFilter, StreamDelta, ToolCallRecord,
    ToolDefinition, is_valid_tool_name, render_chat_prompt, sanitize_control_tokens,
};
pub use schedule::{
    CacheSlotIdx, LayerAttentionKind, LogicalStep, LoopedSchedule, PhysLayerIdx, VisitStepIdx,
};
pub use tokenizers::Tokenizer as Inkling2Tokenizer;
pub use weights::{
    Inkling2SideWeights, Inkling2WeightBackend, LayerAttnNorms, LayerKvSConv, LayerSideWeights,
    LinearTag, OfficialMixedWeights,
};
