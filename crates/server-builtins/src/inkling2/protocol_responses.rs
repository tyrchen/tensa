//! OpenAI `/v1/responses` protocol adapter for Inkling-2 with structured message-array input
//! parsing, tool-call output items, and cooperative shutdown (`clade:PLAN-121` Phase 3.4).
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use axum::{
    Json,
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_inkling2::{
    ChatMessage, ChatRole, FinishReason, MAX_CHAT_MESSAGES, MAX_TOOLS, StreamDelta, ToolCallRecord,
    ToolDefinition, is_valid_tool_name,
};
use tokio::sync::{mpsc, watch};

use super::{
    Inkling2ApiError, Inkling2AppState, Inkling2ChatInput, Inkling2RequestGuard,
    Inkling2StreamEvent,
    protocol::{
        DEFAULT_CHAT_MAX_TOKENS, build_options, extract_content_and_images, extract_text_content,
        keep_alive_from_headers, new_id, parse_reasoning_effort, session_from_headers,
        unix_timestamp,
    },
};

/// Optional `reasoning` block on OpenAI `/v1/responses` requests.
#[derive(Debug, Deserialize)]
pub struct ResponsesReasoning {
    /// Reasoning effort (`auto`, `off`, `none`, `low`, `medium`, `high`, `xhigh`).
    #[serde(default)]
    pub effort: Option<String>,
}

/// OpenAI `/v1/responses` request subset.
#[derive(Debug, Deserialize)]
pub struct OpenAiResponsesRequest {
    /// Target model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// String or structured message array input.
    pub input: Value,
    /// Optional system instructions.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Optional tool schemas.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional reasoning configuration (`{ "effort": "..." }`).
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    /// Max output tokens.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-P.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Stream flag.
    #[serde(default)]
    pub stream: bool,
}

fn parse_responses_tools(raw: &[Value]) -> Result<Vec<ToolDefinition>, Inkling2ApiError> {
    if raw.len() > MAX_TOOLS {
        return Err(Inkling2ApiError::bad_request(format!(
            "at most {MAX_TOOLS} tools supported"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for item in raw {
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| {
                item.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
            })
            .ok_or_else(|| Inkling2ApiError::bad_request("responses tool missing `name`"))?;
        if !is_valid_tool_name(name) {
            return Err(Inkling2ApiError::bad_request(format!(
                "invalid responses tool name {name:?}"
            )));
        }
        let desc = item
            .get("description")
            .and_then(Value::as_str)
            .or_else(|| {
                item.get("function")
                    .and_then(|f| f.get("description"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("");
        let params = item
            .get("parameters")
            .or_else(|| item.get("function").and_then(|f| f.get("parameters")))
            .cloned()
            .unwrap_or(Value::Null);
        let def: ToolDefinition = serde_json::from_value(json!({
            "name": name,
            "description": desc,
            "parameters": params,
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
            if items.is_empty() || items.len() > MAX_CHAT_MESSAGES {
                return Err(Inkling2ApiError::bad_request(format!(
                    "responses input array length {} must be in 1..={MAX_CHAT_MESSAGES}",
                    items.len()
                )));
            }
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
        None,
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
    let mut guard = Inkling2RequestGuard::new(Arc::clone(&state.metrics), Arc::clone(&cancel));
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
        return Ok(build_openai_responses_sse(
            rx,
            shutdown_rx,
            new_id("resp"),
            model_name,
            unix_timestamp(),
            guard,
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
    let mut output = Vec::new();
    if !res.text.is_empty() || res.tool_calls.is_empty() {
        output.push(json!({
            "id": new_id("msg"),
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": res.text }],
        }));
    }
    for tc in &res.tool_calls {
        output.push(json!({
            "id": tc.id,
            "call_id": tc.id,
            "type": "function_call",
            "name": tc.name,
            "arguments": tc.arguments,
        }));
    }
    let is_incomplete = res.finish_reason == FinishReason::Length;
    let status_str = if is_incomplete {
        "incomplete"
    } else {
        "completed"
    };
    let mut body = json!({
        "id": new_id("resp"),
        "object": "response",
        "created_at": unix_timestamp(),
        "status": status_str,
        "model": model_name,
        "output": output,
        "output_text": res.text,
        "usage": {
            "input_tokens": res.prompt_tokens,
            "output_tokens": res.completion_tokens,
            "total_tokens": res.prompt_tokens + res.completion_tokens,
            "input_tokens_details": {
                "cached_tokens": res.cached_prefix_tokens,
            },
        }
    });
    if is_incomplete && let Some(obj) = body.as_object_mut() {
        obj.insert(
            "incomplete_details".into(),
            json!({ "reason": "max_output_tokens" }),
        );
    }
    Ok(Json(body).into_response())
}

fn build_openai_responses_sse(
    rx: mpsc::Receiver<Inkling2StreamEvent>,
    shutdown_rx: watch::Receiver<bool>,
    resp_id: String,
    model_name: String,
    created: u64,
    guard: Inkling2RequestGuard,
) -> Response {
    struct State {
        rx: mpsc::Receiver<Inkling2StreamEvent>,
        shutdown_rx: watch::Receiver<bool>,
        resp_id: String,
        model_name: String,
        created: u64,
        guard: Inkling2RequestGuard,
        started: bool,
        pending: VecDeque<Event>,
        done: bool,
    }

    let st = State {
        rx,
        shutdown_rx,
        resp_id,
        model_name,
        created,
        guard,
        started: false,
        pending: VecDeque::new(),
        done: false,
    };

    let s = stream::unfold(st, |mut st| async move {
        if let Some(ev) = st.pending.pop_front() {
            return Some((Ok::<Event, Infallible>(ev), st));
        }
        if st.done {
            return None;
        }
        if !st.started {
            st.started = true;
            let payload = json!({
                "type": "response.created",
                "response": {
                    "id": st.resp_id,
                    "object": "response",
                    "created_at": st.created,
                    "status": "in_progress",
                    "model": st.model_name,
                    "output": [],
                }
            });
            return Some((
                Ok(Event::default()
                    .event("response.created")
                    .data(payload.to_string())),
                st,
            ));
        }
        let next_ev = tokio::select! {
            biased;
            () = tensa_server::wait_shutdown_rx(&mut st.shutdown_rx) => {
                return None;
            }
            ev = st.rx.recv() => ev,
        };
        match next_ev {
            Some(Inkling2StreamEvent::Delta(StreamDelta::Thinking(t))) => {
                let payload = json!({
                    "type": "response.reasoning_summary_text.delta",
                    "delta": t,
                });
                Some((
                    Ok(Event::default()
                        .event("response.reasoning_summary_text.delta")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Delta(StreamDelta::Text(t))) => {
                let payload = json!({
                    "type": "response.output_text.delta",
                    "delta": t,
                });
                Some((
                    Ok(Event::default()
                        .event("response.output_text.delta")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Delta(StreamDelta::ToolCall(tc))) => {
                let payload = json!({
                    "type": "response.output_item.done",
                    "item": {
                        "id": tc.id,
                        "call_id": tc.id,
                        "type": "function_call",
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                });
                Some((
                    Ok(Event::default()
                        .event("response.output_item.done")
                        .data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Delta(_)) => Some((Ok(Event::default().comment("skip")), st)),
            Some(Inkling2StreamEvent::Done(res)) => {
                st.guard.mark_completed();
                st.done = true;
                let mut output = Vec::new();
                if !res.text.is_empty() || res.tool_calls.is_empty() {
                    output.push(json!({
                        "id": new_id("msg"),
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": res.text }],
                    }));
                }
                for tc in &res.tool_calls {
                    output.push(json!({
                        "id": tc.id,
                        "call_id": tc.id,
                        "type": "function_call",
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }));
                }
                let is_incomplete = res.finish_reason == FinishReason::Length;
                let (ev_name, status_str) = if is_incomplete {
                    ("response.incomplete", "incomplete")
                } else {
                    ("response.completed", "completed")
                };
                let mut resp_obj = json!({
                    "id": st.resp_id,
                    "object": "response",
                    "created_at": st.created,
                    "status": status_str,
                    "model": st.model_name,
                    "output": output,
                    "output_text": res.text,
                    "usage": {
                        "input_tokens": res.prompt_tokens,
                        "output_tokens": res.completion_tokens,
                        "total_tokens": res.prompt_tokens + res.completion_tokens,
                        "input_tokens_details": {
                            "cached_tokens": res.cached_prefix_tokens,
                        },
                    }
                });
                if is_incomplete && let Some(obj) = resp_obj.as_object_mut() {
                    obj.insert(
                        "incomplete_details".into(),
                        json!({ "reason": "max_output_tokens" }),
                    );
                }
                let payload = json!({
                    "type": ev_name,
                    "response": resp_obj,
                });
                Some((
                    Ok(Event::default().event(ev_name).data(payload.to_string())),
                    st,
                ))
            }
            Some(Inkling2StreamEvent::Error(err)) => {
                st.guard.mark_failed();
                st.done = true;
                let err_obj = json!({ "type": err.kind, "message": err.message });
                let payload = json!({
                    "type": "response.failed",
                    "response": {
                        "id": st.resp_id,
                        "object": "response",
                        "created_at": st.created,
                        "status": "failed",
                        "model": st.model_name,
                        "error": err_obj,
                    },
                    "error": err_obj,
                });
                Some((
                    Ok(Event::default()
                        .event("response.failed")
                        .data(payload.to_string())),
                    st,
                ))
            }
            None => {
                st.guard.mark_failed();
                None
            }
        }
    });
    Sse::new(s)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}
