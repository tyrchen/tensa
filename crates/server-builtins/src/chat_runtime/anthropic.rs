//! Unified Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) request schemas, converters,
//! response builders, and SSE event stream emitter shared across `nemotron`, `gemma4`, and future
//! chat model families.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock},
};

use axum::{
    Json,
    response::{IntoResponse, Response, sse::Event},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;

use super::{
    ChatApiError, ChatCompletionOutput, ChatEventSource, ChatStreamDelta, ChatStreamEvent,
    NormalizedToolDef, RequestLifecycleGuard, ResolvedToolChoice, SseEventEncoder,
    drive_sse_stream, new_wire_id,
    openai::{DEFAULT_MAX_CHAT_MESSAGES, DEFAULT_MAX_CONTENT_PARTS, validate_message_count},
};

/// Unified Anthropic `/v1/messages` request body shared by `gemma4` and `nemotron`.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    /// Requested model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional system prompt (string or array of text blocks).
    #[serde(default)]
    pub system: Option<Value>,
    /// Ordered conversation messages.
    pub messages: Vec<Value>,
    /// Optional Anthropic tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional Anthropic `tool_choice` object.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Maximum output tokens to generate.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P nucleus cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K sampling cutoff.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Stop sequences.
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    /// Stream Anthropic SSE events when `true`.
    #[serde(default)]
    pub stream: bool,
    /// Extended thinking configuration (`{"type": "enabled" | "adaptive" | "disabled"}`).
    #[serde(default)]
    pub thinking: Option<Value>,
}

/// Unified Anthropic `/v1/messages/count_tokens` request body shared by `gemma4` and `nemotron`.
#[derive(Debug, Deserialize)]
pub struct AnthropicCountTokensRequest {
    /// Requested model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional system prompt.
    #[serde(default)]
    pub system: Option<Value>,
    /// Conversation messages.
    pub messages: Vec<Value>,
    /// Optional tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional tool choice directive.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Optional thinking configuration.
    #[serde(default)]
    pub thinking: Option<Value>,
}

/// Normalized Anthropic content block returned by [`parse_anthropic_messages`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedAnthropicBlock {
    /// Plain text block.
    Text(String),
    /// Thinking / reasoning block.
    Thinking(String),
    /// Tool invocation emitted by assistant.
    ToolUse {
        /// Tool call identifier.
        id: String,
        /// Tool function name.
        name: String,
        /// JSON arguments value.
        input: Value,
    },
    /// Tool result supplied by user.
    ToolResult {
        /// Originating `tool_use` ID.
        tool_use_id: String,
        /// Flattened text content of the tool result.
        content: String,
    },
    /// Inline base64 image converted to a `data:<media_type>;base64,<data>` URI.
    ImageDataUri(String),
    /// Deterministic placeholder for an omitted multimodal/unknown attachment.
    Placeholder(&'static str),
}

/// Normalized Anthropic conversation turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedAnthropicMessage {
    /// `"user"` or `"assistant"`.
    pub role: &'static str,
    /// Ordered content blocks in this message.
    pub blocks: Vec<NormalizedAnthropicBlock>,
}

/// Resolves Anthropic `thinking.type` (`"enabled" | "adaptive" | "disabled"`) into a boolean.
///
/// # Errors
///
/// Returns `400 Bad Request` when `strict` is `true` and `thinking_type` is unsupported.
pub fn resolve_anthropic_thinking(
    thinking_type: Option<&str>,
    strict: bool,
) -> Result<bool, ChatApiError> {
    match thinking_type {
        None | Some("enabled" | "adaptive") => Ok(true),
        Some("disabled") => Ok(false),
        Some(other) if strict => Err(ChatApiError::bad_request(format!(
            "unsupported Anthropic thinking.type `{other}`"
        ))),
        Some(_) => Ok(true),
    }
}

/// Extracts `thinking.type` from an optional Anthropic `thinking` JSON object and resolves it.
///
/// # Errors
///
/// Propagates [`resolve_anthropic_thinking`] validation errors.
pub fn resolve_anthropic_thinking_value(
    thinking: Option<&Value>,
    strict: bool,
) -> Result<bool, ChatApiError> {
    let kind = thinking.and_then(|v| v.get("type")).and_then(Value::as_str);
    resolve_anthropic_thinking(kind, strict)
}

/// Parses an Anthropic `tool_choice` object (`auto`, `none`, `any`, or `tool`).
///
/// # Errors
///
/// Returns `400 Bad Request` on malformed or unsupported tool choices.
pub fn parse_anthropic_tool_choice(
    raw: Option<Value>,
    validate_name: Option<fn(&str) -> bool>,
) -> Result<ResolvedToolChoice, ChatApiError> {
    let Some(val) = raw else {
        return Ok(ResolvedToolChoice::Auto);
    };
    let Some(obj) = val.as_object() else {
        return Err(ChatApiError::bad_request(
            "Anthropic tool_choice must be an object",
        ));
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("auto") => Ok(ResolvedToolChoice::Auto),
        Some("none") => Ok(ResolvedToolChoice::None),
        Some("any") => Ok(ResolvedToolChoice::Required),
        Some("tool") => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ChatApiError::bad_request("tool_choice.type=`tool` needs `name`"))?;
            if let Some(check) = validate_name
                && !check(name)
            {
                return Err(ChatApiError::bad_request(format!(
                    "invalid tool_choice name `{name}`"
                )));
            }
            Ok(ResolvedToolChoice::Named(name.to_owned()))
        }
        other => Err(ChatApiError::bad_request(format!(
            "unsupported Anthropic tool_choice type `{other:?}`"
        ))),
    }
}

/// Parses Anthropic `tools` array (`name`, `description`, `input_schema`).
///
/// # Errors
///
/// Returns `400 Bad Request` when `max_tools` or `validate_name` is violated.
pub fn parse_anthropic_tools(
    raw: &[Value],
    max_tools: Option<usize>,
    validate_name: Option<fn(&str) -> bool>,
) -> Result<Vec<NormalizedToolDef>, ChatApiError> {
    if let Some(cap) = max_tools
        && raw.len() > cap
    {
        return Err(ChatApiError::bad_request(format!(
            "at most {cap} tools are accepted"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for t in raw {
        let Some(name) = t.get("name").and_then(Value::as_str) else {
            continue;
        };
        if let Some(check) = validate_name
            && !check(name)
        {
            return Err(ChatApiError::bad_request(format!(
                "invalid tool name `{name}`"
            )));
        }
        out.push(NormalizedToolDef {
            name: name.to_owned(),
            description: t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            parameters: t.get("input_schema").cloned(),
        });
    }
    Ok(out)
}

/// Flattens an optional Anthropic `system` prompt (`string` or `[{type: "text", text: ...}]`).
///
/// # Errors
///
/// Returns `400 Bad Request` when the system block count exceeds [`DEFAULT_MAX_CONTENT_PARTS`].
pub fn extract_anthropic_system(system: Option<&Value>) -> Result<Option<String>, ChatApiError> {
    let Some(sys) = system else {
        return Ok(None);
    };
    let text = match sys {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => {
            if blocks.len() > DEFAULT_MAX_CONTENT_PARTS {
                return Err(ChatApiError::bad_request(format!(
                    "at most {DEFAULT_MAX_CONTENT_PARTS} system blocks are accepted"
                )));
            }
            blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        }
        Value::Null => String::new(),
        other => other.to_string(),
    };
    Ok((!text.trim().is_empty()).then_some(text))
}

/// Parses Anthropic `messages` into normalized turns + blocks, validating roles, block bounds,
/// and base64 image media types when `parse_images` is `true`.
///
/// # Errors
///
/// Returns `400 Bad Request` on invalid roles, oversized block arrays, or unsupported images.
pub fn parse_anthropic_messages(
    raw: &[Value],
    parse_images: bool,
    validate_tool_name: Option<fn(&str) -> bool>,
) -> Result<Vec<NormalizedAnthropicMessage>, ChatApiError> {
    parse_anthropic_messages_ext(raw, parse_images, validate_tool_name, false, false)
}

/// Extended Anthropic message parser supporting optional inline `system`/`developer` roles,
/// `is_error` tool-result prefixing, and deterministic multimodal omission placeholders.
pub(crate) fn parse_anthropic_messages_ext(
    raw: &[Value],
    parse_images: bool,
    validate_tool_name: Option<fn(&str) -> bool>,
    allow_system_role: bool,
    emit_placeholders: bool,
) -> Result<Vec<NormalizedAnthropicMessage>, ChatApiError> {
    validate_message_count(raw.len(), DEFAULT_MAX_CHAT_MESSAGES)?;
    let mut out = Vec::with_capacity(raw.len());
    for m in raw {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("user") => "user",
            Some("assistant") => "assistant",
            Some("system" | "developer") if allow_system_role => "system",
            other => {
                return Err(ChatApiError::bad_request(format!(
                    "unsupported Anthropic role `{other:?}`"
                )));
            }
        };
        let mut blocks = Vec::new();
        match m.get("content") {
            Some(Value::String(s)) if !s.is_empty() || emit_placeholders => {
                blocks.push(NormalizedAnthropicBlock::Text(s.clone()));
            }
            Some(Value::Array(items)) => {
                if items.len() > DEFAULT_MAX_CONTENT_PARTS {
                    return Err(ChatApiError::bad_request(format!(
                        "at most {DEFAULT_MAX_CONTENT_PARTS} content blocks are accepted per \
                         message"
                    )));
                }
                for b in items {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = b.get("text").and_then(Value::as_str)
                                && !t.is_empty()
                            {
                                blocks.push(NormalizedAnthropicBlock::Text(t.to_owned()));
                            }
                        }
                        Some("thinking") => {
                            if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                blocks.push(NormalizedAnthropicBlock::Thinking(t.to_owned()));
                            }
                        }
                        Some("redacted_thinking") => {}
                        Some("tool_use") => {
                            let id = b
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("call_0")
                                .to_owned();
                            let name = b
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            if !name.is_empty() {
                                if let Some(check) = validate_tool_name
                                    && !check(&name)
                                {
                                    return Err(ChatApiError::bad_request(format!(
                                        "invalid tool_use name `{name}`"
                                    )));
                                }
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                blocks.push(NormalizedAnthropicBlock::ToolUse { id, name, input });
                            }
                        }
                        Some("tool_result") => {
                            let tool_use_id = b
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_owned();
                            let mut content = match b.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(bs)) => {
                                    if bs.len() > DEFAULT_MAX_CONTENT_PARTS {
                                        return Err(ChatApiError::bad_request(format!(
                                            "at most {DEFAULT_MAX_CONTENT_PARTS} tool_result \
                                             blocks are accepted"
                                        )));
                                    }
                                    bs.iter()
                                        .filter_map(|p| {
                                            match p.get("type").and_then(Value::as_str) {
                                                Some("image") if emit_placeholders => {
                                                    Some("[image omitted]")
                                                }
                                                Some("document") if emit_placeholders => {
                                                    Some("[document omitted]")
                                                }
                                                _ => p.get("text").and_then(Value::as_str),
                                            }
                                        })
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                }
                                _ => String::new(),
                            };
                            if b.get("is_error").and_then(Value::as_bool).unwrap_or(false)
                                && !content.starts_with("[Tool Error]")
                            {
                                content = format!("[Tool Error]\n{content}");
                            }
                            blocks.push(NormalizedAnthropicBlock::ToolResult {
                                tool_use_id,
                                content,
                            });
                        }
                        Some("image") if parse_images => {
                            let src = b.get("source").ok_or_else(|| {
                                ChatApiError::bad_request("image block missing `source`")
                            })?;
                            if src.get("type").and_then(Value::as_str) != Some("base64") {
                                return Err(ChatApiError::bad_request(
                                    "only `base64` Anthropic image sources are supported",
                                ));
                            }
                            let data =
                                src.get("data").and_then(Value::as_str).ok_or_else(|| {
                                    ChatApiError::bad_request("image source missing `data`")
                                })?;
                            let media = src
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("image/png")
                                .trim();
                            let valid_media = if allow_system_role {
                                media.starts_with("image/")
                            } else {
                                matches!(
                                    media,
                                    "image/png" | "image/jpeg" | "image/webp" | "image/gif"
                                )
                            };
                            if !valid_media {
                                return Err(ChatApiError::bad_request(format!(
                                    "unsupported Anthropic image media_type `{media}`"
                                )));
                            }
                            blocks.push(NormalizedAnthropicBlock::ImageDataUri(format!(
                                "data:{media};base64,{data}"
                            )));
                        }
                        Some("image") if emit_placeholders => {
                            blocks.push(NormalizedAnthropicBlock::Placeholder("[image omitted]"));
                        }
                        Some("document") if emit_placeholders => {
                            blocks
                                .push(NormalizedAnthropicBlock::Placeholder("[document omitted]"));
                        }
                        _ if emit_placeholders => {
                            blocks.push(NormalizedAnthropicBlock::Placeholder(
                                "[attachment omitted]",
                            ));
                        }
                        _ => {}
                    }
                }
            }
            _ if emit_placeholders => {
                return Err(ChatApiError::bad_request(
                    "message `content` must be a string or array of content blocks",
                ));
            }
            _ => {}
        }
        out.push(NormalizedAnthropicMessage { role, blocks });
    }
    Ok(out)
}

// ============================================================================
// Pure SSE Event Formatters & JSON Response Builders
// ============================================================================

/// Formats a single Anthropic SSE event frame (`event: <name>\ndata: <json>\n\n`).
#[must_use]
pub fn format_anthropic_sse_event(event_name: &str, payload: &Value) -> String {
    format!("event: {event_name}\ndata: {payload}\n\n")
}

/// Wraps a named Anthropic SSE event into an Axum [`Event`].
pub fn anthropic_sse_event(event_name: &str, payload: &Value) -> Event {
    Event::default().event(event_name).data(payload.to_string())
}

/// Builds the ordered Anthropic `content` block array (`thinking`, `text`, `tool_use`) for a
/// completed turn.
#[must_use]
pub fn build_anthropic_content_blocks(output: &ChatCompletionOutput) -> Vec<Value> {
    build_anthropic_content_blocks_with_options(output, None, true)
}

/// Builds the ordered Anthropic `content` block array with optional thinking signature and
/// configurable empty-text block omission.
#[must_use]
pub fn build_anthropic_content_blocks_with_options(
    output: &ChatCompletionOutput,
    thinking_signature: Option<&str>,
    include_empty_text_when_no_tools: bool,
) -> Vec<Value> {
    let mut blocks = Vec::new();
    if !output.reasoning.is_empty() {
        let mut blk = json!({ "type": "thinking", "thinking": output.reasoning });
        if let Some(sig) = thinking_signature
            && let Some(obj) = blk.as_object_mut()
        {
            obj.insert("signature".to_owned(), Value::String(sig.to_owned()));
        }
        blocks.push(blk);
    }
    if !output.text.is_empty()
        || (include_empty_text_when_no_tools
            && output.reasoning.is_empty()
            && output.tool_calls.is_empty())
    {
        blocks.push(json!({ "type": "text", "text": output.text }));
    }
    for tc in &output.tool_calls {
        let id = if tc.id.is_empty() {
            new_wire_id("toolu", '_')
        } else {
            tc.id.replace("call_", "toolu_")
        };
        blocks.push(json!({
            "type": "tool_use",
            "id": id,
            "name": tc.name,
            "input": tc.arguments,
        }));
    }
    blocks
}

/// Builds a non-streaming Anthropic `/v1/messages` JSON response body.
#[must_use]
pub fn build_anthropic_message_json(
    msg_id: &str,
    model_id: &str,
    output: &ChatCompletionOutput,
) -> Value {
    build_anthropic_message_json_with_options(msg_id, model_id, output, None, true, None)
}

/// Builds a non-streaming Anthropic `/v1/messages` JSON response body with optional thinking
/// signature, empty-text policy, and stateful `state_id` attachment.
#[must_use]
pub fn build_anthropic_message_json_with_options(
    msg_id: &str,
    model_id: &str,
    output: &ChatCompletionOutput,
    thinking_signature: Option<&str>,
    include_empty_text_when_no_tools: bool,
    saved_state_id: Option<&str>,
) -> Value {
    let mut body = json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_id,
        "content": build_anthropic_content_blocks_with_options(
            output,
            thinking_signature,
            include_empty_text_when_no_tools,
        ),
        "stop_reason": output.finish_reason.as_anthropic_str(),
        "stop_sequence": output.matched_stop,
        "usage": {
            "input_tokens": output.usage.prompt_tokens,
            "cache_read_input_tokens": output.usage.cached_tokens,
            "output_tokens": output.usage.completion_tokens,
        }
    });
    if let Some(sid) = saved_state_id
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("state_id".to_owned(), json!(sid));
    }
    body
}

/// Builds the Anthropic `/v1/messages/count_tokens` JSON response.
#[must_use]
pub fn build_anthropic_count_tokens_response(input_tokens: usize) -> Response {
    Json(json!({ "input_tokens": input_tokens })).into_response()
}

/// Configuration for [`build_anthropic_messages_sse`].
#[derive(Debug, Clone)]
pub struct AnthropicSseConfig {
    /// Message ID (`msg_...`).
    pub msg_id: String,
    /// Model ID echoed in `message_start`.
    pub model_id: String,
    /// Optional keep-alive interval in seconds (`None` uses Axum default).
    pub keep_alive_secs: Option<u64>,
}

/// Optional crate-internal extensions for [`build_anthropic_messages_sse_with_extras`].
#[derive(Debug, Default)]
pub(crate) struct AnthropicSseExtras {
    pub(crate) initial_input_tokens: usize,
    pub(crate) thinking_signature: Option<String>,
    pub(crate) saved_state_id: Option<Arc<OnceLock<String>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
}

struct AnthropicSseEncoder {
    msg_id: String,
    model_id: String,
    extras: AnthropicSseExtras,
    active_block: Option<(usize, ActiveBlockKind)>,
    next_block_idx: usize,
}

impl AnthropicSseEncoder {
    fn close_active_block(&mut self, out: &mut VecDeque<Event>) {
        if let Some((idx, kind)) = self.active_block.take() {
            if kind == ActiveBlockKind::Thinking
                && let Some(ref sig) = self.extras.thinking_signature
            {
                out.push_back(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "signature_delta", "signature": sig }
                    }),
                ));
            }
            out.push_back(anthropic_sse_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": idx }),
            ));
        }
    }

    fn ensure_block(&mut self, kind: ActiveBlockKind, out: &mut VecDeque<Event>) -> usize {
        if let Some((idx, cur)) = self.active_block {
            if cur == kind {
                return idx;
            }
            self.close_active_block(out);
        }
        let idx = self.next_block_idx;
        self.next_block_idx = self.next_block_idx.saturating_add(1);
        let block = match kind {
            ActiveBlockKind::Thinking => json!({ "type": "thinking", "thinking": "" }),
            ActiveBlockKind::Text => json!({ "type": "text", "text": "" }),
        };
        out.push_back(anthropic_sse_event(
            "content_block_start",
            &json!({ "type": "content_block_start", "index": idx, "content_block": block }),
        ));
        self.active_block = Some((idx, kind));
        idx
    }
}

impl SseEventEncoder for AnthropicSseEncoder {
    fn push_initial(&mut self, out: &mut VecDeque<Event>) {
        out.push_back(anthropic_sse_event(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model_id,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": self.extras.initial_input_tokens, "output_tokens": 0 }
                }
            }),
        ));
    }

    fn on_delta(&mut self, delta: ChatStreamDelta, out: &mut VecDeque<Event>) {
        match delta {
            ChatStreamDelta::Reasoning(thought) => {
                let idx = self.ensure_block(ActiveBlockKind::Thinking, out);
                out.push_back(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "thinking_delta", "thinking": thought }
                    }),
                ));
            }
            ChatStreamDelta::Text(text) => {
                let idx = self.ensure_block(ActiveBlockKind::Text, out);
                out.push_back(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "text_delta", "text": text }
                    }),
                ));
            }
            ChatStreamDelta::ToolCall(tc) => {
                self.close_active_block(out);
                let idx = self.next_block_idx;
                self.next_block_idx = self.next_block_idx.saturating_add(1);
                let id = if tc.id.is_empty() {
                    new_wire_id("toolu", '_')
                } else {
                    tc.id.replace("call_", "toolu_")
                };
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                out.push_back(anthropic_sse_event(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": { "type": "tool_use", "id": id, "name": tc.name, "input": {} }
                    }),
                ));
                out.push_back(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "input_json_delta", "partial_json": args_str }
                    }),
                ));
                out.push_back(anthropic_sse_event(
                    "content_block_stop",
                    &json!({ "type": "content_block_stop", "index": idx }),
                ));
            }
        }
    }

    fn on_done(&mut self, done: ChatCompletionOutput, out: &mut VecDeque<Event>) {
        self.close_active_block(out);
        let mut payload = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": done.finish_reason.as_anthropic_str(),
                "stop_sequence": done.matched_stop,
            },
            "usage": {
                "input_tokens": done.usage.prompt_tokens,
                "cache_read_input_tokens": done.usage.cached_tokens,
                "output_tokens": done.usage.completion_tokens,
            }
        });
        if let Some(sid) = self.extras.saved_state_id.as_ref().and_then(|s| s.get())
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert("state_id".to_owned(), Value::String(sid.clone()));
        }
        out.push_back(anthropic_sse_event("message_delta", &payload));
        out.push_back(anthropic_sse_event(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
    }

    fn on_error(&mut self, err: ChatApiError, out: &mut VecDeque<Event>) {
        self.close_active_block(out);
        out.push_back(anthropic_sse_event(
            "error",
            &json!({ "type": "error", "error": { "type": err.kind, "message": err.message } }),
        ));
    }

    fn on_eof(&mut self, out: &mut VecDeque<Event>) {
        self.close_active_block(out);
        out.push_back(anthropic_sse_event(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
    }
}

/// Builds an Axum SSE [`Response`] emitting the full Anthropic `/v1/messages` event lifecycle:
/// `message_start` -> `content_block_start` -> `content_block_delta` -> `content_block_stop` ->
/// `message_delta` -> `message_stop` (plus `error` on failure).
pub fn build_anthropic_messages_sse<S, F>(
    cfg: AnthropicSseConfig,
    rx: S,
    shutdown_rx: Option<watch::Receiver<bool>>,
    guard: Option<RequestLifecycleGuard>,
    map_event: F,
) -> Response
where
    S: ChatEventSource,
    F: FnMut(S::Item) -> Option<ChatStreamEvent> + Send + 'static,
{
    build_anthropic_messages_sse_with_extras(
        cfg,
        AnthropicSseExtras::default(),
        rx,
        shutdown_rx,
        guard,
        map_event,
    )
}

/// Crate-internal variant of [`build_anthropic_messages_sse`] attaching optional initial input
/// token count, thinking block signature, and post-generation `state_id`.
pub(crate) fn build_anthropic_messages_sse_with_extras<S, F>(
    cfg: AnthropicSseConfig,
    extras: AnthropicSseExtras,
    rx: S,
    shutdown_rx: Option<watch::Receiver<bool>>,
    guard: Option<RequestLifecycleGuard>,
    map_event: F,
) -> Response
where
    S: ChatEventSource,
    F: FnMut(S::Item) -> Option<ChatStreamEvent> + Send + 'static,
{
    drive_sse_stream(
        rx,
        shutdown_rx,
        guard,
        cfg.keep_alive_secs,
        map_event,
        AnthropicSseEncoder {
            msg_id: cfg.msg_id,
            model_id: cfg.model_id,
            extras,
            active_block: None,
            next_block_idx: 0,
        },
    )
}
