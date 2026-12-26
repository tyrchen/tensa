//! Validated domain primitives shared across tokenizer, model engine, and HTTP server.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::core::error::{CoreError, Result};

/// Maximum length in bytes for a caller-supplied [`StateId`].
pub const MAX_STATE_ID_BYTES: usize = 64;

/// Maximum stop sequences accepted per generation request.
pub const MAX_STOP_SEQUENCES: usize = 8;

/// Maximum length in bytes of a single stop sequence.
pub const MAX_STOP_SEQUENCE_BYTES: usize = 64;

/// Maximum generated tokens allowed per request (full 128K Qwen4 context window).
pub const MAX_GENERATION_TOKENS: usize = 131_072;

/// Maximum prompt messages accepted per request.
pub const MAX_CHAT_MESSAGES: usize = 256;

/// Maximum number of images accepted in a single multimodal request (`clade:DES-508`).
pub const MAX_IMAGES_PER_REQUEST: usize = 16;

/// Maximum raw encoded image payload size in bytes (`16 MiB`, matching Gemma 4 safety bounds).
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;

/// Validated opaque identifier for a resident hybrid-state snapshot / fork handle.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct StateId(String);

impl StateId {
    /// Generates a new cryptographically random `st_<uuid>` handle ID.
    #[must_use]
    pub fn generate() -> Self {
        Self(format!("st_{}", Uuid::new_v4().simple()))
    }

    /// Validates a user-supplied state handle (`^[a-zA-Z0-9_-]{1,64}$`).
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if empty, longer than 64 bytes, or containing
    /// characters outside `[a-zA-Z0-9_-]`.
    pub fn parse(raw: impl Into<String>) -> Result<Self> {
        let s = raw.into();
        if s.is_empty() || s.len() > MAX_STATE_ID_BYTES {
            return Err(CoreError::Validation {
                field: "state_id",
                reason: format!("length must be 1..={MAX_STATE_ID_BYTES} bytes"),
            });
        }
        if !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(CoreError::Validation {
                field: "state_id",
                reason: "only ASCII alphanumeric, '_' and '-' are permitted".to_owned(),
            });
        }
        Ok(Self(s))
    }

    /// Returns the validated string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for StateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for StateId {
    type Error = CoreError;

    fn try_from(value: String) -> Result<Self> {
        Self::parse(value)
    }
}

impl FromStr for StateId {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl From<StateId> for String {
    fn from(id: StateId) -> Self {
        id.0
    }
}

/// Qwen4 native `reasoning_effort` levels supported by `chat_template.jinja`.
///
/// Also accepts common OpenAI / Codex aliases (`"none"` -> `Off`, `"minimal"` -> `Low`,
/// `"medium"` -> `High`) while always rendering canonical Qwen4 template strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// Disables `<think>` block (`enable_thinking: false`).
    #[serde(alias = "none")]
    Off,
    /// Brief thinking budget.
    #[serde(alias = "minimal")]
    Low,
    /// Standard high reasoning effort (Qwen4 default).
    #[serde(alias = "medium")]
    High,
    /// Extended deep reasoning effort.
    Xhigh,
}

impl ReasoningEffort {
    /// Returns the exact string expected by Qwen4's Jinja chat template.
    #[must_use]
    pub const fn as_template_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }

    /// Returns `true` when thinking output (`<think>...</think>`) is active.
    #[must_use]
    pub const fn thinking_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Validated sampling and stopping parameters for one generation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` = deterministic greedy decoding).
    #[serde(default)]
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold (`0.0 < top_p <= 1.0`).
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Optional top-k truncation (`0` disables top-k).
    #[serde(default)]
    pub top_k: usize,
    /// Minimum probability relative to the top token (`0.0` disables min-p).
    #[serde(default)]
    pub min_p: f32,
    /// Repetition penalty (`1.0` disables penalty).
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    /// OpenAI additive presence penalty (`-2.0..=2.0`, `0.0` disables penalty).
    #[serde(default)]
    pub presence_penalty: f32,
    /// OpenAI additive frequency penalty per prior occurrence (`-2.0..=2.0`, `0.0` disables).
    #[serde(default)]
    pub frequency_penalty: f32,
    /// Optional RNG seed for reproducible stochastic sampling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Maximum number of new tokens to generate (`1..=MAX_GENERATION_TOKENS`).
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    /// Plain-text stop sequences that terminate generation when matched.
    #[serde(default)]
    pub stop_sequences: Vec<String>,
}

const fn default_top_p() -> f32 {
    1.0
}

const fn default_repetition_penalty() -> f32 {
    1.0
}

const fn default_max_tokens() -> usize {
    2048
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
            max_tokens: default_max_tokens(),
            stop_sequences: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// Validates all numeric bounds and collection limits at the API boundary.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if any field is out of range or NaN/infinite.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || !(0.0..=2.0).contains(&self.temperature) {
            return Err(CoreError::Validation {
                field: "temperature",
                reason: "must be finite and within 0.0..=2.0".to_owned(),
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(CoreError::Validation {
                field: "top_p",
                reason: "must be finite and within (0.0, 1.0]".to_owned(),
            });
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(CoreError::Validation {
                field: "min_p",
                reason: "must be finite and within 0.0..=1.0".to_owned(),
            });
        }
        if !self.repetition_penalty.is_finite() || !(0.5..=2.0).contains(&self.repetition_penalty) {
            return Err(CoreError::Validation {
                field: "repetition_penalty",
                reason: "must be finite and within 0.5..=2.0".to_owned(),
            });
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(CoreError::Validation {
                field: "presence_penalty",
                reason: "must be finite and within -2.0..=2.0".to_owned(),
            });
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(CoreError::Validation {
                field: "frequency_penalty",
                reason: "must be finite and within -2.0..=2.0".to_owned(),
            });
        }
        if self.max_tokens == 0 || self.max_tokens > MAX_GENERATION_TOKENS {
            return Err(CoreError::Validation {
                field: "max_tokens",
                reason: format!("must be within 1..={MAX_GENERATION_TOKENS}"),
            });
        }
        if self.stop_sequences.len() > MAX_STOP_SEQUENCES {
            return Err(CoreError::Validation {
                field: "stop",
                reason: format!("at most {MAX_STOP_SEQUENCES} stop sequences permitted"),
            });
        }
        for s in &self.stop_sequences {
            if s.is_empty() || s.len() > MAX_STOP_SEQUENCE_BYTES {
                return Err(CoreError::Validation {
                    field: "stop",
                    reason: format!(
                        "each stop sequence must be 1..={MAX_STOP_SEQUENCE_BYTES} bytes"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Returns `true` when any token penalty (`repetition_penalty`, `presence_penalty`, or
    /// `frequency_penalty`) is active.
    #[must_use]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() >= f32::EPSILON
            || self.presence_penalty.abs() >= f32::EPSILON
            || self.frequency_penalty.abs() >= f32::EPSILON
    }

    /// Returns `true` when sampling is strictly deterministic greedy decoding with no penalties.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && !self.has_penalties()
    }
}

/// Grammar constraint for zero-overhead in-process `llguidance` structured decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "type")]
#[non_exhaustive]
pub enum ResponseConstraint {
    /// Arbitrary valid JSON object (`{"type": "object"}`).
    JsonObject,
    /// Strict JSON Schema grammar.
    JsonSchema {
        /// Schema name (for telemetry / OpenAI compatibility).
        name: String,
        /// JSON Schema definition object.
        schema: serde_json::Value,
    },
    /// Regular expression grammar.
    Regex {
        /// Regex pattern.
        pattern: String,
    },
    /// Lark context-free grammar.
    Lark {
        /// Lark grammar source.
        grammar: String,
    },
}

/// Terminal reason a generation request stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Hit model EOS token or grammar stop state.
    Stop,
    /// Matched a caller-configured stop sequence (`clade:REV-57` H1).
    StopSequence,
    /// Reached caller-requested `max_tokens`.
    Length,
    /// Emitted one or more structured tool calls.
    ToolCalls,
    /// Aborted because the client disconnected or timed out.
    Cancelled,
}

impl FinishReason {
    /// OpenAI `/v1/chat/completions` `finish_reason` string.
    #[must_use]
    pub const fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop | Self::StopSequence | Self::Cancelled => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }

    /// Anthropic `/v1/messages` `stop_reason` string.
    #[must_use]
    pub const fn as_anthropic_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "end_turn",
            Self::StopSequence => "stop_sequence",
            Self::Length => "max_tokens",
            Self::ToolCalls => "tool_use",
        }
    }
}

/// A parsed function/tool invocation emitted by Qwen4.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    /// Unique call ID (e.g. `call_...` or `toolu_...`).
    pub id: String,
    /// Function name.
    pub name: String,
    /// Parsed JSON arguments object.
    pub arguments: serde_json::Value,
}

/// Canonical chat message passed to the Qwen4 Jinja template renderer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Role: `system`, `developer`, `user`, `assistant`, or `tool`.
    pub role: String,
    /// Text content (empty string when assistant message only holds tool calls).
    #[serde(default)]
    pub content: String,
    /// Optional assistant reasoning / thinking trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Optional tool calls invoked by an assistant message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCallMessage>,
    /// Optional `tool_call_id` for `role == "tool"` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Tool call shape compatible with Qwen4's `chat_template.jinja` `render_tool_calls` macro.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatToolCallMessage {
    /// Optional call ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Function descriptor with `name` and dict `arguments`.
    pub function: ChatToolFunction,
}

/// Function name and JSON object arguments inside [`ChatToolCallMessage`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatToolFunction {
    /// Function name.
    pub name: String,
    /// Arguments object (Qwen4's Jinja template expects a mapping).
    pub arguments: serde_json::Value,
}

/// Validated image payload (base64 or `data:image/...;base64,...`) attached to a request
/// (`clade:DES-508`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageAttachment {
    /// Base64 payload or `data:image/<subtype>;base64,<payload>` URI.
    pub data: String,
    /// Resolution governance tier (`auto` | `low` | `high`).
    #[serde(default)]
    pub detail: crate::core::config::ImageDetail,
}

impl ImageAttachment {
    /// Validates payload size bounds before decoding.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if the payload is empty or exceeds the base64 limit
    /// corresponding to [`MAX_IMAGE_BYTES`].
    pub fn validate(&self) -> Result<()> {
        let trimmed = self.data.trim();
        if trimmed.is_empty() {
            return Err(CoreError::Validation {
                field: "image",
                reason: "image payload must not be empty".to_owned(),
            });
        }
        // Account for up to 64 bytes of `data:image/...;base64,` prefix plus base64 expansion.
        let max_b64_bytes = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 128;
        if trimmed.len() > max_b64_bytes {
            return Err(CoreError::Validation {
                field: "image",
                reason: format!("image payload exceeds {MAX_IMAGE_BYTES} byte decoded limit"),
            });
        }
        Ok(())
    }
}

/// One ordered content part inside a [`MultimodalChatMessage`] (`clade:DES-508`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MultimodalPart {
    /// Literal user/assistant/tool text segment (encoded via anti-injection `encode_literal`).
    Text {
        /// Text content.
        text: String,
    },
    /// Positional image marker corresponding to one entry in the request's image list.
    Image,
}

/// Multimodal chat message preserving exact interleaved text/image ordering for
/// `chat_template.jinja` (`clade:DES-508`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultimodalChatMessage {
    /// Role: `system`, `developer`, `user`, `assistant`, or `tool`.
    pub role: String,
    /// Ordered text and image parts (empty when assistant message only holds tool calls).
    #[serde(default)]
    pub parts: Vec<MultimodalPart>,
    /// Optional assistant reasoning / thinking trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Optional tool calls invoked by an assistant message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCallMessage>,
    /// Optional `tool_call_id` for `role == "tool"` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl From<ChatMessage> for MultimodalChatMessage {
    fn from(m: ChatMessage) -> Self {
        let parts = if m.content.is_empty() {
            Vec::new()
        } else {
            vec![MultimodalPart::Text { text: m.content }]
        };
        Self {
            role: m.role,
            parts,
            reasoning_content: m.reasoning_content,
            tool_calls: m.tool_calls,
            tool_call_id: m.tool_call_id,
        }
    }
}

impl MultimodalChatMessage {
    /// Returns `true` if this message contains at least one [`MultimodalPart::Image`].
    #[must_use]
    pub fn has_images(&self) -> bool {
        self.parts
            .iter()
            .any(|p| matches!(p, MultimodalPart::Image))
    }

    /// Concatenates text-only parts into a plain [`ChatMessage`] (used for assistant-prefill
    /// detection and text-only fast paths).
    #[must_use]
    pub fn to_plain_text_message(&self) -> ChatMessage {
        let mut content = String::new();
        for p in &self.parts {
            if let MultimodalPart::Text { text } = p {
                content.push_str(text);
            }
        }
        ChatMessage {
            role: self.role.clone(),
            content,
            reasoning_content: self.reasoning_content.clone(),
            tool_calls: self.tool_calls.clone(),
            tool_call_id: self.tool_call_id.clone(),
        }
    }
}

/// Exact token span and 3D grid metadata of one expanded image inside a prompt sequence
/// (`clade:DES-508`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageSpanMeta {
    /// First `<|image_pad|>` token index inside `token_ids`.
    pub token_start: usize,
    /// Number of consecutive `<|image_pad|>` tokens (`grid_t * (grid_h / merge) * (grid_w /
    /// merge)`).
    pub num_tokens: usize,
    /// Temporal patch grid size (`1` for static images).
    pub grid_t: u32,
    /// Spatial patch grid height before spatial merge (`target_h / patch_size`).
    pub grid_h: u32,
    /// Spatial patch grid width before spatial merge (`target_w / patch_size`).
    pub grid_w: u32,
    /// BLAKE3 digest of the raw image payload for collision-free `PrefixCache` and Vision LRU
    /// keys.
    pub digest: [u8; 32],
}

/// Canonical OpenAI-style tool schema passed to `chat_template.jinja`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Tool type (always `"function"`).
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    /// Function metadata (`name`, `description`, `parameters`).
    pub function: serde_json::Value,
}

fn default_tool_type() -> String {
    "function".to_owned()
}

#[cfg(test)]
mod tests {
    use super::{MAX_GENERATION_TOKENS, SamplingParams, StateId};

    #[test]
    fn test_should_validate_state_id_allowlist() {
        assert!(StateId::parse("st_abc-123_XYZ").is_ok());
        assert!(StateId::parse("").is_err());
        assert!(StateId::parse("../etc/passwd").is_err());
        assert!(StateId::parse("a".repeat(65)).is_err());
        assert!(StateId::generate().as_str().starts_with("st_"));
    }

    #[test]
    fn test_should_reject_out_of_range_sampling_params() {
        let mut p = SamplingParams::default();
        assert!(p.validate().is_ok());
        assert!(p.is_greedy());

        p.temperature = 2.5;
        assert!(p.validate().is_err());

        p.temperature = 0.7;
        p.max_tokens = MAX_GENERATION_TOKENS + 1;
        assert!(p.validate().is_err());
    }
}
