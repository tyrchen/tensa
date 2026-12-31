//! Zero-Python Qwen4 tokenizer, Jinja chat template renderer, incremental `<think>` /
//! `<tool_call>` stream parser, and in-process `llguidance` structured output engine.

pub mod chat;
pub mod error;
pub mod gguf_tokenizer;
pub mod guidance;
pub mod parser;

pub use chat::{
    EncodedChatPrompt, EncodedMultimodalPrompt, ImagePlaceholderSpec, IncrementalDecoder,
    Qwen4Tokenizer, assistant_prefill_has_content, expand_image_placeholders, is_assistant_prefill,
};
pub use error::{Result, TokenizerError};
pub use gguf_tokenizer::tokenizer_from_gguf;
pub use guidance::{GuidanceFactory, GuidanceMatcher};
pub use parser::{
    ParseStep, StreamDelta, StreamEventParser, ToolParamSchemas, extract_tool_param_types,
};
