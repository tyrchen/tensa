//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) protocol handlers for `Nemotron-H`
//! (`clade:RFC-160`, `clade:PLAN-122` Phase 3), delegating request parsing, response formatting,
//! and SSE streaming to [`crate::chat_runtime::anthropic`].
#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::AtomicBool};

use axum::{http::HeaderMap, response::Response};
use serde_json::Value;
use tensa_nemotron::{ChatMessage, ChatRole, GenerationOptions, SamplingParams, ToolCallRecord};

use super::{
    NemotronApiError, NemotronAppState, NemotronChatInput,
    protocol::{
        MAX_TOKENS_LIMIT, map_nemotron_output, map_nemotron_stream_event, session_from_headers,
        to_nemotron_tools,
    },
};
pub use crate::chat_runtime::anthropic::{AnthropicCountTokensRequest, AnthropicMessagesRequest};
use crate::chat_runtime::{
    ChatEngineBackend, RequestLifecycleGuard,
    anthropic::{
        AnthropicSseConfig, NormalizedAnthropicBlock, build_anthropic_count_tokens_response,
        build_anthropic_message_json, build_anthropic_messages_sse, extract_anthropic_system,
        parse_anthropic_messages, parse_anthropic_tools, resolve_anthropic_thinking_value,
    },
    keep_alive_from_headers, new_wire_id,
    openai::json_ok,
};

fn convert_anthropic_messages(
    system: Option<&Value>,
    raw: &[Value],
) -> Result<Vec<ChatMessage>, NemotronApiError> {
    let mut out = Vec::new();
    if let Some(sys) = extract_anthropic_system(system)? {
        out.push(ChatMessage::text(ChatRole::System, sys));
    }
    for m in parse_anthropic_messages(raw, false, None)? {
        let role = if m.role == "assistant" {
            ChatRole::Assistant
        } else {
            ChatRole::User
        };
        let mut text = String::new();
        let mut reasoning = None;
        let mut tool_calls = Vec::new();
        for block in m.blocks {
            match block {
                NormalizedAnthropicBlock::Text(t) => text.push_str(&t),
                NormalizedAnthropicBlock::Thinking(t) => reasoning = Some(t),
                NormalizedAnthropicBlock::ToolUse { id, name, input } => {
                    tool_calls.push(ToolCallRecord {
                        id,
                        name,
                        arguments: input,
                    });
                }
                NormalizedAnthropicBlock::ToolResult {
                    tool_use_id,
                    content,
                } => {
                    out.push(ChatMessage {
                        role: ChatRole::Tool,
                        content,
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: (!tool_use_id.is_empty()).then_some(tool_use_id),
                    });
                }
                NormalizedAnthropicBlock::ImageDataUri(_) => {}
            }
        }
        if !text.is_empty() || reasoning.is_some() || !tool_calls.is_empty() {
            out.push(ChatMessage {
                role,
                content: text,
                reasoning_content: reasoning,
                tool_calls,
                tool_call_id: None,
            });
        }
    }
    if out.is_empty() {
        return Err(NemotronApiError::bad_request("messages must not be empty"));
    }
    Ok(out)
}

/// Handles `POST /v1/messages` (Anthropic Messages API) for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on invalid payloads, overload, shutdown, or inference failure.
pub async fn handle_anthropic_messages(
    state: NemotronAppState,
    headers: HeaderMap,
    req: AnthropicMessagesRequest,
) -> Result<Response, NemotronApiError> {
    state.check_not_shutting_down()?;
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let tools = to_nemotron_tools(parse_anthropic_tools(&req.tools, None, None)?);
    let enable_thinking = resolve_anthropic_thinking_value(req.thinking.as_ref(), false)?;
    let mut sampling = SamplingParams::default();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    let input = NemotronChatInput {
        session_id: session_from_headers(&headers),
        messages,
        tools,
        options: GenerationOptions {
            max_tokens: req.max_tokens.unwrap_or(4096).min(MAX_TOKENS_LIMIT),
            sampling,
            enable_thinking,
            stop_sequences: req.stop_sequences.unwrap_or_default(),
            ..GenerationOptions::default()
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestLifecycleGuard::new_track_incomplete(
        Arc::clone(&cancel),
        Arc::clone(state.metrics.counters()),
    );
    let msg_id = new_wire_id("msg", '_');

    if !req.stream {
        let res = state
            .executor
            .generate_chat(input, cancel)
            .await
            .inspect_err(|_| guard.mark_failed())?;
        guard.mark_completed();
        return Ok(json_ok(build_anthropic_message_json(
            &msg_id,
            &model,
            &map_nemotron_output(&res),
        )));
    }

    let rx = state
        .executor
        .generate_chat_stream(input, cancel)
        .await
        .inspect_err(|_| guard.mark_failed())?;
    Ok(build_anthropic_messages_sse(
        AnthropicSseConfig {
            msg_id,
            model_id: model,
            keep_alive_secs: None,
        },
        rx,
        None,
        Some(guard),
        map_nemotron_stream_event,
    ))
}

/// Handles `POST /v1/messages/count_tokens` for Nemotron-H.
///
/// # Errors
///
/// Returns [`NemotronApiError`] on shutdown, invalid payloads, or tokenization failure.
pub async fn handle_anthropic_count_tokens(
    state: NemotronAppState,
    headers: HeaderMap,
    req: AnthropicCountTokensRequest,
) -> Result<Response, NemotronApiError> {
    state.check_not_shutting_down()?;
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let tools = to_nemotron_tools(parse_anthropic_tools(&req.tools, None, None)?);
    let enable_thinking = resolve_anthropic_thinking_value(req.thinking.as_ref(), false)?;
    let count = state
        .executor
        .count_chat_tokens(
            messages,
            tools,
            enable_thinking,
            keep_alive_from_headers(&headers),
        )
        .await?;
    Ok(build_anthropic_count_tokens_response(count))
}
