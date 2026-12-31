//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) protocol handlers for Gemma 4,
//! delegating request parsing, response formatting, and SSE emission to
//! [`crate::chat_runtime::anthropic`].
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use axum::{http::HeaderMap, response::Response};
use serde_json::Value;
use tensa_gemma4::{
    ChatContent, ChatMessage, ContentPart, MAX_TOOLS, ResponseFormat, is_valid_tool_name,
};

use super::{
    Gemma4ApiError, Gemma4AppState, Gemma4ChatInput,
    protocol::{
        DEFAULT_CHAT_MAX_TOKENS, GEMMA4_SSE_KEEP_ALIVE_SECS, append_native_tool_call,
        append_native_tool_response, apply_tool_choice, build_generation_options,
        map_gemma_stream_event, to_gemma_tools, validate_inline_image,
    },
};
use crate::chat_runtime::{
    RequestLifecycleGuard,
    anthropic::{
        AnthropicCountTokensRequest, AnthropicMessagesRequest, AnthropicSseConfig,
        NormalizedAnthropicBlock, build_anthropic_count_tokens_response,
        build_anthropic_message_json, build_anthropic_messages_sse, extract_anthropic_system,
        parse_anthropic_messages, parse_anthropic_tool_choice, parse_anthropic_tools,
        resolve_anthropic_thinking_value,
    },
    keep_alive_from_headers, new_wire_id,
    openai::{
        DEFAULT_MAX_STOP_BYTES, DEFAULT_MAX_STOP_SEQUENCES, StopSpec, collect_chat_stream_output,
        json_ok, validate_stop_spec,
    },
};

/// Request body for Anthropic `POST /v1/messages` on Gemma 4.
pub type Gemma4AnthropicMessagesRequest = AnthropicMessagesRequest;
/// Request body for Anthropic `POST /v1/messages/count_tokens` on Gemma 4.
pub type Gemma4AnthropicCountTokensRequest = AnthropicCountTokensRequest;

fn convert_anthropic_messages(
    system: Option<&Value>,
    raw_messages: &[Value],
) -> Result<Vec<ChatMessage>, Gemma4ApiError> {
    let mut out = Vec::with_capacity(raw_messages.len() + 1);
    if let Some(sys) = extract_anthropic_system(system)? {
        out.push(ChatMessage {
            role: "system".to_owned(),
            content: ChatContent::Text(sys),
        });
    }

    let normalized = parse_anthropic_messages(raw_messages, true, Some(is_valid_tool_name))?;
    let mut call_id_to_name = std::collections::HashMap::<String, String>::new();
    let mut image_count = 0_usize;

    for msg in normalized {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            "user"
        };
        let mut parts = Vec::new();
        for block in msg.blocks {
            match block {
                NormalizedAnthropicBlock::Text(text) => parts.push(ContentPart::Text(text)),
                NormalizedAnthropicBlock::Thinking(_) => {}
                NormalizedAnthropicBlock::ToolUse { id, name, input } => {
                    call_id_to_name.insert(id, name.clone());
                    append_native_tool_call(&mut parts, &name, &input);
                }
                NormalizedAnthropicBlock::ToolResult {
                    tool_use_id,
                    content,
                } => {
                    let fn_name = call_id_to_name
                        .get(&tool_use_id)
                        .map_or("tool", String::as_str);
                    append_native_tool_response(&mut parts, fn_name, &content);
                }
                NormalizedAnthropicBlock::ImageDataUri(uri) => {
                    parts.push(ContentPart::Image(validate_inline_image(
                        &uri,
                        &mut image_count,
                    )?));
                }
            }
        }
        out.push(ChatMessage {
            role: role.to_owned(),
            content: ChatContent::Parts(parts),
        });
    }
    Ok(out)
}

/// Handles Anthropic `POST /v1/messages/count_tokens` on Gemma 4.
pub async fn handle_anthropic_count_tokens(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4AnthropicCountTokensRequest,
) -> Result<Response, Gemma4ApiError> {
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = keep_alive_from_headers(&headers);
    let enable_thinking = resolve_anthropic_thinking_value(req.thinking.as_ref(), true)?;
    let mut messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let mut tools = to_gemma_tools(parse_anthropic_tools(
        &req.tools,
        Some(MAX_TOOLS),
        Some(is_valid_tool_name),
    )?);
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice, Some(is_valid_tool_name))?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let count = state
        .executor
        .count_chat_tokens(model_id, keep_alive, messages, tools, enable_thinking)
        .await?;
    Ok(build_anthropic_count_tokens_response(count))
}

/// Handles Anthropic `POST /v1/messages` on Gemma 4 (JSON + streaming SSE).
pub async fn handle_anthropic_messages(
    state: Gemma4AppState,
    headers: HeaderMap,
    req: Gemma4AnthropicMessagesRequest,
) -> Result<Response, Gemma4ApiError> {
    let model_id = state.resolve_model_id(req.model.as_deref())?;
    let keep_alive = keep_alive_from_headers(&headers);
    let enable_thinking = resolve_anthropic_thinking_value(req.thinking.as_ref(), true)?;
    let stops = validate_stop_spec(
        req.stop_sequences.map(StopSpec::Multiple),
        DEFAULT_MAX_STOP_SEQUENCES,
        DEFAULT_MAX_STOP_BYTES,
    )?;
    let options = build_generation_options(
        req.max_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        stops,
    )?;

    let mut messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let mut tools = to_gemma_tools(parse_anthropic_tools(
        &req.tools,
        Some(MAX_TOOLS),
        Some(is_valid_tool_name),
    )?);
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice, Some(is_valid_tool_name))?;
    apply_tool_choice(&tool_choice, &mut tools, &mut messages)?;

    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestLifecycleGuard::new_cancel_on_drop(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
    let rx = state
        .executor
        .start_chat_stream(Gemma4ChatInput {
            response_format: ResponseFormat::Text,
            model_id: model_id.clone(),
            keep_alive,
            messages,
            tools,
            enable_thinking,
            options,
            seed: None,
            cancel,
        })
        .await?;

    let msg_id = new_wire_id("msg", '_');
    if !req.stream {
        let done = collect_chat_stream_output(
            rx,
            Some(state.shutdown.subscribe()),
            Some(guard),
            map_gemma_stream_event,
        )
        .await?;
        return Ok(json_ok(build_anthropic_message_json(
            &msg_id, &model_id, &done,
        )));
    }
    Ok(build_anthropic_messages_sse(
        AnthropicSseConfig {
            msg_id,
            model_id,
            keep_alive_secs: Some(GEMMA4_SSE_KEEP_ALIVE_SECS),
        },
        rx,
        Some(state.shutdown.subscribe()),
        Some(guard),
        map_gemma_stream_event,
    ))
}
