//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) protocol adapter for Inkling-2
//! (`clade:PLAN-121` Phase 3.4, `clade:DES-525`), delegating shared response builders,
//! SSE block-lifecycle emission, and lifecycle guards to [`crate::chat_runtime::anthropic`].
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{http::HeaderMap, response::Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_inkling2::{
    ChatMessage, ChatRole, MAX_CHAT_MESSAGES, MAX_TOOLS, ReasoningEffort, ToolCallRecord,
    ToolDefinition, is_valid_tool_name,
};

use super::{
    Inkling2ApiError, Inkling2AppState, Inkling2ChatInput,
    protocol::{
        DEFAULT_CHAT_MAX_TOKENS, INKLING2_SSE_KEEP_ALIVE_SECS, MAX_CONTENT_PARTS, StopSpec,
        build_options, extract_text_content, map_inkling2_output, map_inkling2_stream_event,
        parse_stop_spec, session_from_headers, validate_and_count_image,
    },
};
use crate::chat_runtime::{
    RequestLifecycleGuard,
    anthropic::{
        AnthropicSseConfig, build_anthropic_count_tokens_response, build_anthropic_message_json,
        build_anthropic_messages_sse,
    },
    keep_alive_from_headers, new_wire_id,
    openai::{json_ok, validate_message_count},
};

/// Anthropic `/v1/messages` request payload.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    /// Target model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional system prompt string or block array.
    #[serde(default)]
    pub system: Option<Value>,
    /// Conversation messages.
    pub messages: Vec<AnthropicMessage>,
    /// Tool definitions.
    #[serde(default)]
    pub tools: Vec<AnthropicTool>,
    /// Max output tokens.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional thinking budget config (`{ "type": "enabled"|"disabled", "budget_tokens": ... }`).
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
    /// Stop sequences.
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    /// Stream SSE flag.
    #[serde(default)]
    pub stream: bool,
}

/// Anthropic thinking configuration.
#[derive(Debug, Deserialize)]
pub struct AnthropicThinkingConfig {
    /// `"enabled"`, `"adaptive"`, or `"disabled"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Optional thinking token budget.
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

/// One Anthropic message.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    /// `"user"` or `"assistant"`.
    pub role: String,
    /// String or block list.
    pub content: Value,
}

/// Anthropic tool schema.
#[derive(Debug, Deserialize)]
pub struct AnthropicTool {
    /// Tool name.
    pub name: String,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// JSON Schema input definition.
    #[serde(default)]
    pub input_schema: Value,
}

fn convert_anthropic_input(
    system: Option<&Value>,
    messages: &[AnthropicMessage],
    tools: &[AnthropicTool],
) -> Result<(Vec<ChatMessage>, Vec<ToolDefinition>), Inkling2ApiError> {
    validate_message_count(messages.len(), MAX_CHAT_MESSAGES)?;
    if tools.len() > MAX_TOOLS {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_TOOLS} tools supported"
        )));
    }
    let mut out_msgs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let sys_txt = extract_text_content(sys);
        if !sys_txt.is_empty() {
            out_msgs.push(ChatMessage::text(ChatRole::System, sys_txt));
        }
    }
    let mut image_count = 0usize;
    for m in messages {
        match m.role.as_str() {
            "user" => push_anthropic_user_message(&m.content, &mut image_count, &mut out_msgs)?,
            "assistant" => push_anthropic_assistant_message(&m.content, &mut out_msgs)?,
            other => {
                return Err(Inkling2ApiError::bad_request(format!(
                    "unsupported Anthropic role `{other}`"
                )));
            }
        }
    }
    let mut out_tools = Vec::with_capacity(tools.len());
    for t in tools {
        if !is_valid_tool_name(&t.name) {
            return Err(Inkling2ApiError::bad_request(format!(
                "invalid tool name {:?}",
                t.name
            )));
        }
        let def: ToolDefinition = serde_json::from_value(json!({
            "name": t.name,
            "description": t.description,
            "parameters": t.input_schema,
        }))
        .map_err(|e| Inkling2ApiError::bad_request(e.to_string()))?;
        out_tools.push(def);
    }
    Ok((out_msgs, out_tools))
}

fn push_anthropic_user_message(
    content: &Value,
    image_count: &mut usize,
    out: &mut Vec<ChatMessage>,
) -> Result<(), Inkling2ApiError> {
    let Some(blocks) = content.as_array() else {
        out.push(ChatMessage::text(
            ChatRole::User,
            extract_text_content(content),
        ));
        return Ok(());
    };
    if blocks.len() > MAX_CONTENT_PARTS {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_CONTENT_PARTS} content blocks are accepted per message"
        )));
    }
    let mut text_buf = String::new();
    let mut images_buf = Vec::new();
    for block in blocks {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
        match kind {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text_buf.push_str(t);
                }
            }
            "image" => {
                let source = block
                    .get("source")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        Inkling2ApiError::bad_request("Anthropic image block missing `source`")
                    })?;
                let src_type = source.get("type").and_then(Value::as_str).unwrap_or("");
                if src_type != "base64" {
                    return Err(Inkling2ApiError::bad_request(
                        "only `base64` Anthropic image sources are supported",
                    ));
                }
                let media_type = source
                    .get("media_type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        Inkling2ApiError::bad_request("Anthropic image source missing `media_type`")
                    })?;
                let data = source.get("data").and_then(Value::as_str).ok_or_else(|| {
                    Inkling2ApiError::bad_request("Anthropic image source missing `data`")
                })?;
                let uri = format!("data:{media_type};base64,{data}");
                images_buf.push(validate_and_count_image(&uri, image_count)?);
            }
            "tool_result" => {
                if !text_buf.is_empty() || !images_buf.is_empty() {
                    out.push(ChatMessage::with_images(
                        ChatRole::User,
                        std::mem::take(&mut text_buf),
                        std::mem::take(&mut images_buf),
                    ));
                }
                let call_id = block
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let result_text = block
                    .get("content")
                    .map(extract_text_content)
                    .unwrap_or_default();
                let mut tool_msg = ChatMessage::text(ChatRole::Tool, result_text);
                tool_msg.tool_call_id = call_id;
                out.push(tool_msg);
            }
            other => {
                return Err(Inkling2ApiError::bad_request(format!(
                    "unsupported Anthropic user content block type `{other}`"
                )));
            }
        }
    }
    if !text_buf.is_empty() || !images_buf.is_empty() || blocks.is_empty() {
        out.push(ChatMessage::with_images(
            ChatRole::User,
            text_buf,
            images_buf,
        ));
    }
    Ok(())
}

fn push_anthropic_assistant_message(
    content: &Value,
    out: &mut Vec<ChatMessage>,
) -> Result<(), Inkling2ApiError> {
    let Some(blocks) = content.as_array() else {
        out.push(ChatMessage::text(
            ChatRole::Assistant,
            extract_text_content(content),
        ));
        return Ok(());
    };
    if blocks.len() > MAX_CONTENT_PARTS {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_CONTENT_PARTS} content blocks are accepted per message"
        )));
    }
    let mut text_buf = String::new();
    let mut thinking_buf = String::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
        match kind {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text_buf.push_str(t);
                }
            }
            "thinking" => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                    thinking_buf.push_str(t);
                }
            }
            "tool_use" => {
                let name = block.get("name").and_then(Value::as_str).ok_or_else(|| {
                    Inkling2ApiError::bad_request("tool_use block missing `name`")
                })?;
                if !is_valid_tool_name(name) {
                    return Err(Inkling2ApiError::bad_request(format!(
                        "invalid tool_use name {name:?}"
                    )));
                }
                let args = block
                    .get("input")
                    .map_or_else(|| "{}".to_owned(), Value::to_string);
                let mut rec = ToolCallRecord::new(name.to_owned(), args);
                if let Some(id) = block.get("id").and_then(Value::as_str) {
                    rec.id = id.to_owned();
                }
                tool_calls.push(rec);
            }
            other => {
                return Err(Inkling2ApiError::bad_request(format!(
                    "unsupported Anthropic assistant content block type `{other}`"
                )));
            }
        }
    }
    let mut msg = ChatMessage::text(ChatRole::Assistant, text_buf);
    if !thinking_buf.is_empty() {
        msg.thinking = Some(thinking_buf);
    }
    msg.tool_calls = tool_calls;
    out.push(msg);
    Ok(())
}

fn parse_anthropic_thinking(
    cfg: Option<&AnthropicThinkingConfig>,
) -> Result<(ReasoningEffort, Option<usize>), Inkling2ApiError> {
    match cfg {
        None => Ok((ReasoningEffort::Medium, None)),
        Some(c) if c.kind.eq_ignore_ascii_case("disabled") => Ok((ReasoningEffort::None, Some(0))),
        Some(c)
            if c.kind.eq_ignore_ascii_case("enabled")
                || c.kind.eq_ignore_ascii_case("adaptive") =>
        {
            let effort = if c.budget_tokens == Some(0) {
                ReasoningEffort::None
            } else {
                ReasoningEffort::High
            };
            Ok((effort, c.budget_tokens))
        }
        Some(c) => Err(Inkling2ApiError::bad_request(format!(
            "invalid Anthropic thinking.type {:?} (expected `enabled`, `adaptive`, or `disabled`)",
            c.kind
        ))),
    }
}

/// Handles `POST /v1/messages` for Inkling-2 (streaming SSE or JSON).
pub async fn handle_anthropic_messages(
    state: Inkling2AppState,
    headers: HeaderMap,
    req: AnthropicMessagesRequest,
) -> Result<Response, Inkling2ApiError> {
    let keep_alive = keep_alive_from_headers(&headers);
    let session_id = session_from_headers(&headers);
    let (messages, tools) =
        convert_anthropic_input(req.system.as_ref(), &req.messages, &req.tools)?;
    let (effort, budget) = parse_anthropic_thinking(req.thinking.as_ref())?;
    let stops = parse_stop_spec(
        (!req.stop_sequences.is_empty()).then_some(StopSpec::Multiple(req.stop_sequences)),
    )?;
    let options = build_options(
        req.max_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        effort,
        budget,
        stops,
    )?;
    let model_name = state.resolve_model_id(req.model.as_deref())?;
    let input = Inkling2ChatInput {
        session_id,
        messages,
        tools,
        options,
        keep_alive,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let mut shutdown_rx = state.shutdown.subscribe();
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );

    if req.stream {
        let rx = tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
                cancel.store(true, Ordering::Release);
                return Err(Inkling2ApiError::service_unavailable("server shutting down", 1));
            }
            res = state.executor.generate_chat_stream(input, Arc::clone(&cancel)) => match res {
                Ok(rx) => rx,
                Err(err) => {
                    guard.mark_failed();
                    return Err(err);
                }
            }
        };
        return Ok(build_anthropic_messages_sse(
            AnthropicSseConfig {
                msg_id: new_wire_id("msg", '_'),
                model_id: model_name,
                keep_alive_secs: Some(INKLING2_SSE_KEEP_ALIVE_SECS),
            },
            rx,
            Some(shutdown_rx),
            Some(guard),
            map_inkling2_stream_event,
        ));
    }

    let res = tokio::select! {
        biased;
        () = tensa_server::wait_shutdown_rx(&mut shutdown_rx) => {
            cancel.store(true, Ordering::Release);
            return Err(Inkling2ApiError::service_unavailable("server shutting down", 1));
        }
        res = state.executor.generate_chat(input, Arc::clone(&cancel)) => match res {
            Ok(res) => res,
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        }
    };
    guard.mark_completed();
    Ok(json_ok(build_anthropic_message_json(
        &new_wire_id("msg", '_'),
        &model_name,
        &map_inkling2_output(&res),
    )))
}

/// Handles `POST /v1/messages/count_tokens` for Inkling-2.
pub async fn handle_anthropic_count_tokens(
    state: Inkling2AppState,
    headers: HeaderMap,
    req: AnthropicMessagesRequest,
) -> Result<Response, Inkling2ApiError> {
    let _ = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = keep_alive_from_headers(&headers);
    let (messages, tools) =
        convert_anthropic_input(req.system.as_ref(), &req.messages, &req.tools)?;
    let (effort, _) = parse_anthropic_thinking(req.thinking.as_ref())?;
    let count = state
        .executor
        .count_chat_tokens(messages, tools, effort, keep_alive)
        .await?;
    Ok(build_anthropic_count_tokens_response(count))
}
