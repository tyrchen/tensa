//! Core domain types, validated boundary primitives, and YAML configuration for `qwen4-rs`.

pub mod config;
pub mod error;
pub mod types;

pub use config::{
    AnePrefillPolicy, DEFAULT_PAGED_KV_THRESHOLD, DenseBits, ImageDetail, LmHeadBits,
    PagedKvPolicy, PleBits, RuntimeProfile, ServerConfig, VirtualModelAlias, VisionLoadPolicy,
    VocabFilter, default_aliases,
};
pub use error::{CoreError, Result};
pub use types::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, FinishReason, ImageAttachment,
    ImageSpanMeta, MAX_CHAT_MESSAGES, MAX_GENERATION_TOKENS, MAX_IMAGE_BYTES,
    MAX_IMAGES_PER_REQUEST, MAX_STATE_ID_BYTES, MAX_STOP_SEQUENCE_BYTES, MAX_STOP_SEQUENCES,
    MultimodalChatMessage, MultimodalPart, ReasoningEffort, ResponseConstraint, SamplingParams,
    StateId, ToolCall, ToolDefinition,
};

/// Crate version, taken from `Cargo.toml` at compile time.
///
/// # Examples
///
/// ```
/// assert!(!tensa_qwen4::core::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn test_should_expose_package_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}
