//! Native Rust + Metal 4 / CUDA Gemma 4 Dense (`E2B` / `E4B` / `12B` / `31B`) chat and
//! multimodal generation engine (`clade:DES-479`).
#![forbid(unsafe_code)]

pub mod channel;
pub mod engine;
pub mod error;
pub mod prompt;

pub use channel::{ChannelDecoder, GEMMA_QUOTE, StopMatcher, StreamDelta, is_valid_tool_name};
pub use engine::{
    FormattedGenerationOptions, Gemma4ChatModel, GenerationOptions, GenerationProgress,
    GenerationResult, ToolCallRecord,
};
pub use error::{Error, Result};
pub use prompt::{
    ChatContent, ChatMessage, ContentPart, MAX_CONTEXT_TOKENS, MAX_IMAGE_CHARS, MAX_IMAGES,
    MAX_TOOLS, PreparedPrompt, ToolDefinition, append_plain_tokens, prepare_chat_prompt,
    prepare_completion_prompt, push_native_value, special_token_id,
};
pub use tensa_gemma4_backbone::{
    BaseQuantMode, CacheToken, Gemma4Backbone, Gemma4Backend, Gemma4KvSnapshot, Gemma4ModelConfig,
    KvCache, LoadOptions, MAX_BATCH_DECODE, MAX_GEMMA4_SPEC_DRAFTS, NgramSpecDrafter,
    SamplingParams, SpeculativeDecoderConfig, SpeculativeRng, SpeculativeSamplingMode,
    SpeculativeStats, SpeculativeVerifyOutcome, TruncateOutcome,
};
pub use tensa_guidance::{CompiledGrammar, GuidanceError, ResponseFormat};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
/// Default platform GPU backend on Apple Silicon.
pub type DefaultBackend = tensa_metal::MetalContext;

#[cfg(any(feature = "cuda", not(target_os = "macos")))]
/// Default platform GPU backend on NVIDIA CUDA hosts.
pub type DefaultBackend = tensa_cuda::CudaContext;
