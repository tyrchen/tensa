//! OpenAI `/v1/responses` protocol adapter for Inkling-2 with structured message-array input
//! parsing, tool-call output items, and cooperative shutdown (`clade:PLAN-121` Phase 3.4),
//! delegating JSON/SSE emission and lifecycle guards to [`crate::chat_runtime::openai`].
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use axum::{http::HeaderMap, response::Response};
use serde_json::{Value, json};
use tensa_inkling2::{
    ChatMessage, ChatRole, MAX_CHAT_MESSAGES, MAX_TOOLS, ToolCallRecord, ToolDefinition,
    is_valid_tool_name,
};

use super::{
    Inkling2ApiError, Inkling2AppState, Inkling2ChatInput,
    protocol::{
        DEFAULT_CHAT_MAX_TOKENS, INKLING2_SSE_KEEP_ALIVE_SECS, build_options,
        extract_content_and_images, extract_text_content, map_inkling2_output,
        map_inkling2_stream_event, parse_reasoning_effort, session_from_headers,
    },
};
pub use crate::chat_runtime::openai::{OpenAiResponsesRequest, ResponsesReasoning};
use crate::chat_runtime::{
    RequestLifecycleGuard, keep_alive_from_headers, new_wire_id,
    openai::{
        build_responses_json, build_responses_sse, json_ok, parse_openai_tools,
        validate_message_count,
    },
    unix_timestamp,
};

fn parse_responses_tools(raw: &[Value]) -> Result<Vec<ToolDefinition>, Inkling2ApiError> {
    let normalized = parse_openai_tools(raw, true, Some(MAX_TOOLS), Some(is_valid_tool_name))?;
    let mut out = Vec::with_capacity(normalized.len());
    for t in normalized {
        let def: ToolDefinition = serde_json::from_value(json!({
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters.unwrap_or(Value::Null),
        }))
        .map_err(|e| Inkling2ApiError::bad_request(e.to_string()))?;
        out.push(def);
    }
    Ok(out)
}

fn parse_responses_input(
    instructions: Option<&str>,
    input: &Value,
) -> Result<Vec<ChatMessage>, Inkling2ApiError> {
    let mut messages = Vec::new();
    if let Some(sys) = instructions
        && !sys.is_empty()
    {
        messages.push(ChatMessage::text(ChatRole::System, sys.to_owned()));
    }
    match input {
        Value::String(s) => {
            if s.is_empty() {
                return Err(Inkling2ApiError::bad_request(
                    "responses input string must be non-empty",
                ));
            }
            messages.push(ChatMessage::text(ChatRole::User, s.clone()));
        }
        Value::Array(items) => {
            validate_message_count(items.len(), MAX_CHAT_MESSAGES)?;
            let mut image_count = 0usize;
            for item in items {
                let obj = item.as_object().ok_or_else(|| {
                    Inkling2ApiError::bad_request(
                        "responses input array items must be JSON objects",
                    )
                })?;
                if let Some(role_str) = obj.get("role").and_then(Value::as_str) {
                    let role = match role_str {
                        "system" | "developer" => ChatRole::System,
                        "user" => ChatRole::User,
                        "assistant" => ChatRole::Assistant,
                        "tool" => ChatRole::Tool,
                        other => {
                            return Err(Inkling2ApiError::bad_request(format!(
                                "unsupported responses message role `{other}`"
                            )));
                        }
                    };
                    let (content, images) = match obj.get("content") {
                        Some(v) => extract_content_and_images(v, &mut image_count)?,
                        None => (String::new(), Vec::new()),
                    };
                    if !images.is_empty() && role != ChatRole::User {
                        return Err(Inkling2ApiError::bad_request(
                            "input_image content parts are only supported on `user` messages",
                        ));
                    }
                    messages.push(ChatMessage::with_images(role, content, images));
                } else if obj.get("type").and_then(Value::as_str) == Some("function_call") {
                    let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                        Inkling2ApiError::bad_request("function_call item missing `name`")
                    })?;
                    if !is_valid_tool_name(name) {
                        return Err(Inkling2ApiError::bad_request(format!(
                            "invalid function_call name {name:?}"
                        )));
                    }
                    let args = obj
                        .get("arguments")
                        .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
                        .unwrap_or_else(|| "{}".to_owned());
                    let mut rec = ToolCallRecord::new(name.to_owned(), args);
                    if let Some(call_id) = obj
                        .get("call_id")
                        .or_else(|| obj.get("id"))
                        .and_then(Value::as_str)
                    {
                        rec.id = call_id.to_owned();
                    }
                    let mut msg = ChatMessage::text(ChatRole::Assistant, String::new());
                    msg.tool_calls.push(rec);
                    messages.push(msg);
                } else if obj.get("type").and_then(Value::as_str) == Some("function_call_output") {
                    let call_id = obj
                        .get("call_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                    let output_text = obj
                        .get("output")
                        .map(extract_text_content)
                        .unwrap_or_default();
                    let mut msg = ChatMessage::text(ChatRole::Tool, output_text);
                    msg.tool_call_id = call_id;
                    messages.push(msg);
                } else {
                    return Err(Inkling2ApiError::bad_request(
                        "responses input array item missing `role` or supported `type`",
                    ));
                }
            }
        }
        _ => {
            return Err(Inkling2ApiError::bad_request(
                "responses `input` must be a string or message array",
            ));
        }
    }
    Ok(messages)
}

/// Handles `POST /v1/responses` for Inkling-2.
pub async fn handle_responses(
    state: Inkling2AppState,
    headers: HeaderMap,
    req: OpenAiResponsesRequest,
) -> Result<Response, Inkling2ApiError> {
    let keep_alive = keep_alive_from_headers(&headers);
    let session_id = session_from_headers(&headers);
    let messages = parse_responses_input(req.instructions.as_deref(), &req.input)?;
    let tools = parse_responses_tools(&req.tools)?;
    let effort = parse_reasoning_effort(
        req.reasoning.as_ref().and_then(|r| r.effort.as_deref()),
        None,
    )?;
    let options = build_options(
        req.max_output_tokens,
        DEFAULT_CHAT_MAX_TOKENS,
        req.temperature,
        req.top_p,
        req.top_k,
        effort,
        None,
        Vec::new(),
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
        return Ok(build_responses_sse(
            new_wire_id("resp", '_'),
            model_name,
            unix_timestamp(),
            Some(INKLING2_SSE_KEEP_ALIVE_SECS),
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
    Ok(json_ok(build_responses_json(
        &new_wire_id("resp", '_'),
        &model_name,
        unix_timestamp(),
        &map_inkling2_output(&res),
        None,
        &[],
        true,
    )))
}
