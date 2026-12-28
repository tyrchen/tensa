//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) protocol handlers for `Nemotron-H`
//! (`clade:RFC-160`, `clade:PLAN-122` Phase 3).
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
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
use tensa_nemotron::{
    ChatMessage, ChatRole, FinishReason, GenerationOptions, SamplingParams, StreamDelta,
    ToolCallRecord, ToolDefinition,
};
use tokio::sync::mpsc;
use uuid::Uuid;

use super::{
    NemotronApiError, NemotronAppState, NemotronChatInput, NemotronStreamEvent,
    protocol::{
        MAX_TOKENS_LIMIT, StreamLifecycleGuard, check_shutdown, extract_text_content,
        keep_alive_from_headers, session_from_headers,
    },
};

/// Anthropic `/v1/messages` request subset.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    /// Requested model ID.
    pub model: Option<String>,
    /// Optional system prompt (string or content blocks).
    pub system: Option<Value>,
    /// Conversation messages.
    pub messages: Vec<Value>,
    /// Optional Anthropic tool declarations.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Maximum tokens to generate.
    pub max_tokens: Option<usize>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Top-P.
    pub top_p: Option<f32>,
    /// Top-K.
    pub top_k: Option<usize>,
    /// Stop sequences.
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    /// Stream Anthropic SSE events when `true`.
    #[serde(default)]
    pub stream: bool,
    /// Anthropic extended thinking config (`{"type": "enabled" | "disabled"}`).
    pub thinking: Option<Value>,
}

/// Anthropic `/v1/messages/count_tokens` request subset.
#[derive(Debug, Deserialize)]
pub struct AnthropicCountTokensRequest {
    /// Optional system prompt.
    pub system: Option<Value>,
    /// Messages.
    pub messages: Vec<Value>,
    /// Optional tools.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional thinking config.
    pub thinking: Option<Value>,
}

fn anthropic_stop_reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "end_turn",
        FinishReason::StopSequence => "stop_sequence",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Length | FinishReason::RepetitionLoop => "max_tokens",
        FinishReason::Cancelled | _ => "end_turn",
    }
}

fn parse_anthropic_messages(
    system: Option<&Value>,
    raw: &[Value],
) -> Result<Vec<ChatMessage>, NemotronApiError> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        let s = extract_text_content(sys);
        if !s.is_empty() {
            out.push(ChatMessage::text(ChatRole::System, s));
        }
    }
    for m in raw {
        let role = match m.get("role").and_then(Value::as_str) {
            Some("user") => ChatRole::User,
            Some("assistant") => ChatRole::Assistant,
            other => {
                return Err(NemotronApiError::bad_request(format!(
                    "unsupported Anthropic role `{other:?}`"
                )));
            }
        };
        let mut text = String::new();
        let mut reasoning = None;
        let mut tool_calls = Vec::new();
        match m.get("content") {
            Some(Value::String(s)) => text.push_str(s),
            Some(Value::Array(blocks)) => {
                for b in blocks {
                    match b.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                text.push_str(t);
                            }
                        }
                        Some("thinking") => {
                            if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                reasoning = Some(t.to_owned());
                            }
                        }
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
                            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            if !name.is_empty() {
                                tool_calls.push(ToolCallRecord {
                                    id,
                                    name,
                                    arguments: input,
                                });
                            }
                        }
                        Some("tool_result") => {
                            let call_id = b
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(ToOwned::to_owned);
                            let content = b
                                .get("content")
                                .map(extract_text_content)
                                .unwrap_or_default();
                            out.push(ChatMessage {
                                role: ChatRole::Tool,
                                content,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: call_id,
                            });
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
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

fn parse_anthropic_tools(raw: &[Value]) -> Vec<ToolDefinition> {
    raw.iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?.to_owned();
            let description = t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let parameters = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            Some(ToolDefinition {
                name,
                description,
                parameters,
            })
        })
        .collect()
}

fn anthropic_enable_thinking(thinking: Option<&Value>) -> bool {
    match thinking.and_then(|v| v.get("type")).and_then(Value::as_str) {
        Some("disabled") => false,
        Some("enabled") | None => true,
        _ => true,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlockKind {
    Thinking,
    Text,
}

fn sse_ev(name: &str, payload: &Value) -> Event {
    Event::default().event(name).data(payload.to_string())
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
    check_shutdown(&state)?;
    let messages = parse_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let tools = parse_anthropic_tools(&req.tools);
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref());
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
            stop_sequences: req.stop_sequences,
            ..GenerationOptions::default()
        },
        keep_alive: keep_alive_from_headers(&headers),
    };
    let model = req.model.unwrap_or_else(|| state.model_id.clone());
    let cancel = Arc::new(AtomicBool::new(false));
    state.metrics.inc_in_flight();

    if !req.stream {
        let mut guard = StreamLifecycleGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics));
        let res = match state.executor.generate_chat(input, cancel).await {
            Ok(res) => {
                guard.mark_completed();
                res
            }
            Err(err) => {
                guard.mark_failed();
                return Err(err);
            }
        };
        let mut blocks = Vec::new();
        if !res.reasoning.is_empty() {
            blocks.push(json!({ "type": "thinking", "thinking": res.reasoning }));
        }
        if !res.text.is_empty() || res.tool_calls.is_empty() {
            blocks.push(json!({ "type": "text", "text": res.text }));
        }
        for tc in &res.tool_calls {
            blocks.push(json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments
            }));
        }
        return Ok(Json(json!({
            "id": format!("msg_{}", Uuid::new_v4().simple()),
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": blocks,
            "stop_reason": anthropic_stop_reason(res.finish_reason),
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": res.prompt_tokens,
                "output_tokens": res.completion_tokens,
                "cache_read_input_tokens": res.cached_prompt_tokens
            }
        }))
        .into_response());
    }

    let rx = state
        .executor
        .generate_chat_stream(input, Arc::clone(&cancel))
        .await
        .inspect_err(|_| {
            state.metrics.record_failure();
            state.metrics.dec_in_flight();
        })?;
    let guard = StreamLifecycleGuard::new(cancel, Arc::clone(&state.metrics));
    Ok(build_anthropic_sse(model, rx, guard).into_response())
}

fn build_anthropic_sse(
    model: String,
    rx: mpsc::Receiver<NemotronStreamEvent>,
    guard: StreamLifecycleGuard,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct AnthSse {
        rx: mpsc::Receiver<NemotronStreamEvent>,
        guard: StreamLifecycleGuard,
        pending: VecDeque<Event>,
        active_block: Option<(usize, ActiveBlockKind)>,
        next_block_idx: usize,
        finished: bool,
    }
    impl AnthSse {
        fn close_active_block(&mut self) {
            if let Some((idx, _)) = self.active_block.take() {
                self.pending.push_back(sse_ev(
                    "content_block_stop",
                    &json!({ "type": "content_block_stop", "index": idx }),
                ));
            }
        }

        fn ensure_block(&mut self, kind: ActiveBlockKind) -> usize {
            if let Some((idx, cur)) = self.active_block {
                if cur == kind {
                    return idx;
                }
                self.close_active_block();
            }
            let idx = self.next_block_idx;
            self.next_block_idx += 1;
            let block = match kind {
                ActiveBlockKind::Thinking => json!({ "type": "thinking", "thinking": "" }),
                ActiveBlockKind::Text => json!({ "type": "text", "text": "" }),
            };
            self.pending.push_back(sse_ev(
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": block,
                }),
            ));
            self.active_block = Some((idx, kind));
            idx
        }
    }

    let mut pending = VecDeque::new();
    pending.push_back(sse_ev(
        "message_start",
        &json!({
            "type": "message_start",
            "message": {
                "id": format!("msg_{}", Uuid::new_v4().simple()),
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": Value::Null,
                "usage": { "input_tokens": 0, "output_tokens": 0 }
            }
        }),
    ));
    let st = AnthSse {
        rx,
        guard,
        pending,
        active_block: None,
        next_block_idx: 0,
        finished: false,
    };

    let s = stream::unfold(st, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            match st.rx.recv().await {
                Some(NemotronStreamEvent::Delta(delta)) => match delta {
                    StreamDelta::Reasoning(r) => {
                        let idx = st.ensure_block(ActiveBlockKind::Thinking);
                        st.pending.push_back(sse_ev(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": r }
                            }),
                        ));
                    }
                    StreamDelta::Text(t) => {
                        let idx = st.ensure_block(ActiveBlockKind::Text);
                        st.pending.push_back(sse_ev(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "text_delta", "text": t }
                            }),
                        ));
                    }
                    StreamDelta::ToolCall(tc) => {
                        st.close_active_block();
                        let idx = st.next_block_idx;
                        st.next_block_idx += 1;
                        let args_str = serde_json::to_string(&tc.arguments)
                            .unwrap_or_else(|_| "{}".to_owned());
                        st.pending.push_back(sse_ev(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": {}
                                }
                            }),
                        ));
                        st.pending.push_back(sse_ev(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": args_str
                                }
                            }),
                        ));
                        st.pending.push_back(sse_ev(
                            "content_block_stop",
                            &json!({ "type": "content_block_stop", "index": idx }),
                        ));
                    }
                    _ => {}
                },
                Some(NemotronStreamEvent::Done(done)) => {
                    st.guard.mark_completed();
                    st.finished = true;
                    st.close_active_block();
                    st.pending.push_back(sse_ev(
                        "message_delta",
                        &json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": anthropic_stop_reason(done.finish_reason) },
                            "usage": {
                                "input_tokens": done.prompt_tokens,
                                "output_tokens": done.completion_tokens,
                                "cache_read_input_tokens": done.cached_prompt_tokens
                            }
                        }),
                    ));
                    st.pending
                        .push_back(sse_ev("message_stop", &json!({ "type": "message_stop" })));
                }
                Some(NemotronStreamEvent::Error(err)) => {
                    st.guard.mark_failed();
                    st.finished = true;
                    st.pending.push_back(sse_ev(
                        "error",
                        &json!({
                            "type": "error",
                            "error": { "type": err.kind, "message": err.message }
                        }),
                    ));
                }
                None => {
                    st.guard.mark_completed();
                    st.finished = true;
                    st.close_active_block();
                    st.pending
                        .push_back(sse_ev("message_stop", &json!({ "type": "message_stop" })));
                }
            }
        }
    });
    Sse::new(s).keep_alive(KeepAlive::default())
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
    check_shutdown(&state)?;
    let messages = parse_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let tools = parse_anthropic_tools(&req.tools);
    let enable_thinking = anthropic_enable_thinking(req.thinking.as_ref());
    let count = state
        .executor
        .count_chat_tokens(
            messages,
            tools,
            enable_thinking,
            keep_alive_from_headers(&headers),
        )
        .await?;
    Ok(Json(json!({ "input_tokens": count })).into_response())
}
