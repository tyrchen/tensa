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
mod chat_helpers;
mod chat_multimodal;
pub mod config;
pub mod error;
pub mod fa_kernels;
mod kernel_params;
pub mod kernels;
pub mod model;
mod model_aux;
mod model_scratch;
pub mod mtp;
mod mtp_dflare;
mod mtp_io;
mod mtp_kernels;
pub mod protocol;
pub mod requant;
mod requant_io;
pub mod schedule;
pub mod vision;
pub mod vision_decode;
mod vision_io;
pub mod vision_kernels;
pub mod weights;
mod weights_io;

pub use cache::{
    KV_PAGE_SIZE, KvPrecision, KvSlot, LoopedStateCache, SWA_RING_SLACK, SlotConvOffsets,
    estimate_cache_memory_bytes,
};
pub use chat::{
    Inkling2ChatModel, PREFILL_CHUNK_SIZE, SessionId, count_chat_tokens_with_tokenizer,
    count_chat_tokens_with_vision,
};
pub use config::{
    Inkling2Config, Inkling2MtpConfig, Inkling2TextConfig, Inkling2VisionConfig, LoopConfig,
};
pub use error::{Inkling2Error, Result};
pub use fa_kernels::{
    InkFaReduceParams, InkKvAppendPagedParams, InkRelBiasFaParams, Inkling2FaKernels,
    MAX_FA_SPLITS, choose_decode_splits,
};
pub use kernels::{
    InkAttnResParams, InkDynamicSConvParams, InkElemParams, InkEmbedNormParams, InkKvAppendParams,
    InkLinearParams, InkMoeRouterParams, InkMsgGateParams, InkRelBiasAttnParams, InkRmsNormParams,
    InkStaticSConvParams, InkVisionAxialRopeParams, InkVisionMergeParams, InkVisionRowParams,
    Inkling2Backend, Inkling2Kernels, Inkling2OpBundle,
};
pub use model::Inkling2Model;
pub use model_aux::ForwardOutput;
pub use mtp::{
    Inkling2MtpHead, MAX_SAFE_DRAFT_TOKENS, SpeculativeVerifyResult,
    save_synthetic_mtp_safetensors, verify_and_commit_speculative_step,
    verify_and_commit_speculative_step_sampled,
};
pub use protocol::{
    CTRL_END_MESSAGE, CTRL_END_SAMPLING, CTRL_IMAGE, CTRL_IMAGE_TAG, CTRL_MSG_MODEL,
    CTRL_MSG_SYSTEM, CTRL_MSG_TOOL, CTRL_MSG_USER, CTRL_TEXT, CTRL_THINKING, CTRL_TOOL_CALL,
    CTRL_XML, ChannelParser, ChatMessage, ChatRole, FinishReason, GenerationOptions,
    GenerationResult, MAX_CHAT_MESSAGES, MAX_STOP_BYTES, MAX_STOP_SEQUENCES, MAX_TOOLS,
    NgramLoopBreaker, ParserChannel, ReasoningEffort, StopSequenceFilter, StreamDelta,
    ToolCallRecord, ToolDefinition, is_valid_tool_name, render_chat_prompt,
    sanitize_control_tokens,
};
pub use requant::{
    REQUANT_FORMAT_TAG, RequantConfig, RequantExpertMode, RequantMemoryEstimate,
    RequantizedWeights, estimate_requantized_weight_bytes, load_requant_manifest_config,
    save_requantized_checkpoint,
};
pub use schedule::{
    CacheSlotIdx, LayerAttentionKind, LogicalStep, LoopedSchedule, PhysLayerIdx, VisitStepIdx,
};
pub use tensa_ops::SharedNvfpOps;
pub use tokenizers::Tokenizer as Inkling2Tokenizer;
pub use vision::{
    Inkling2ImagePreprocessConfig, Inkling2VisionTower, MAX_VISION_IMAGE_DIM,
    compute_vision_axial_rope_cos_sin, interpolate_pos_embeddings_bilinear, preprocess_rgb_patches,
    save_synthetic_vision_safetensors,
};
pub use vision_decode::{
    MAX_IMAGE_BYTES, MAX_IMAGE_CHARS, MAX_IMAGES, decode_inline_rgb_image,
    inspect_inline_image_vision_tokens, validate_inline_image_uri,
};
pub use vision_kernels::Inkling2VisionKernels;
pub use weights::{
    Inkling2SideWeights, Inkling2WeightBackend, LayerAttnNorms, LayerKvSConv, LayerSideWeights,
    LinearTag, OfficialMixedWeights,
};
