//! OpenAI SSE stream encoders (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and
//! non-streaming collector backed by [`crate::chat_runtime::drive_sse_stream`].
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use axum::response::{Response, sse::Event};
use serde_json::{Value, json};
use tokio::sync::watch;

use super::{
    build_chat_completion_chunk, build_openai_usage_json, build_responses_json, sse_data_event,
    sse_done_event,
};
use crate::chat_runtime::{
    ChatApiError, ChatCompletionOutput, ChatEventSource, ChatStreamDelta, ChatStreamEvent,
    RequestLifecycleGuard, SseEventEncoder, drive_sse_stream, new_wire_id, recv_with_shutdown,
};

fn named_event(name: &str, payload: &Value) -> Event {
    Event::default().event(name).data(payload.to_string())
}

fn push_openai_error(err: ChatApiError, emit_done: bool, out: &mut VecDeque<Event>) {
    out.push_back(sse_data_event(&json!({
        "error": { "type": err.kind, "message": err.message }
    })));
    if emit_done {
        out.push_back(sse_done_event());
    }
}

/// Controls how token usage is attached at the end of an OpenAI chat SSE stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatSseUsageMode {
    /// Omit usage from SSE chunks.
    None,
    /// Attach `usage` inline on the final `finish_reason` chunk.
    InlineFinalChunk,
    /// Emit a separate trailing `choices: []` usage chunk (`stream_options.include_usage`).
    SeparateUsageChunk,
}

/// Configuration for [`build_chat_completion_sse`].
#[derive(Debug, Clone)]
pub struct ChatSseConfig {
    /// Completion ID (`chatcmpl-...`).
    pub id: String,
    /// Model name echoed in each SSE chunk.
    pub model: String,
    /// Unix creation timestamp.
    pub created: u64,
    /// Emit an initial `delta: {"role": "assistant"}` chunk before content deltas.
    pub emit_initial_role: bool,
    /// How usage is emitted at stream completion.
    pub usage_mode: ChatSseUsageMode,
    /// Include `prompt_tokens_details.cached_tokens` inside usage payloads.
    pub include_cached_details: bool,
    /// Emit a trailing `data: [DONE]` after an in-band error payload.
    pub emit_done_on_error: bool,
    /// Optional SSE keep-alive interval in seconds (`None` uses Axum default).
    pub keep_alive_secs: Option<u64>,
}

/// Collects a non-streaming [`ChatCompletionOutput`] from any [`ChatEventSource`], respecting
/// cooperative server shutdown.
///
/// # Errors
///
/// Returns [`ChatApiError`] on shutdown, backend error, or premature channel closure.
pub async fn collect_chat_stream_output<S, F>(
    mut rx: S,
    mut shutdown_rx: Option<watch::Receiver<bool>>,
    mut guard: Option<RequestLifecycleGuard>,
    mut map_event: F,
) -> Result<ChatCompletionOutput, ChatApiError>
where
    S: ChatEventSource,
    F: FnMut(S::Item) -> Option<ChatStreamEvent>,
{
    loop {
        let Some(next) = recv_with_shutdown(&mut rx, &mut shutdown_rx).await else {
            if let Some(g) = guard.as_mut() {
                g.mark_failed();
            }
            return Err(ChatApiError::service_unavailable("server shutting down", 1));
        };
        let Some(raw) = next else {
            if let Some(g) = guard.as_mut() {
                g.mark_failed();
            }
            return Err(ChatApiError::internal(
                "generation stream terminated without final result",
            ));
        };
        match map_event(raw) {
            Some(ChatStreamEvent::Done(done)) => {
                if let Some(g) = guard.as_mut() {
                    g.mark_completed();
                }
                return Ok(done);
            }
            Some(ChatStreamEvent::Error(err)) => {
                if let Some(g) = guard.as_mut() {
                    g.mark_failed();
                }
                return Err(err);
            }
            Some(ChatStreamEvent::Delta(_)) | None => {}
        }
    }
}

struct OpenAiChatSseEncoder {
    cfg: ChatSseConfig,
    tool_call_index: usize,
}

impl SseEventEncoder for OpenAiChatSseEncoder {
    fn push_initial(&mut self, out: &mut VecDeque<Event>) {
        if self.cfg.emit_initial_role {
            out.push_back(sse_data_event(&build_chat_completion_chunk(
                &self.cfg.id,
                self.cfg.created,
                &self.cfg.model,
                json!({ "role": "assistant" }),
                None,
                None,
            )));
        }
    }

    fn on_delta(&mut self, delta: ChatStreamDelta, out: &mut VecDeque<Event>) {
        let delta_json = match delta {
            ChatStreamDelta::Text(text) => json!({ "content": text }),
            ChatStreamDelta::Reasoning(thought) => json!({ "reasoning_content": thought }),
            ChatStreamDelta::ToolCall(tc) => {
                let idx = self.tool_call_index;
                self.tool_call_index = self.tool_call_index.saturating_add(1);
                let id = if tc.id.is_empty() {
                    new_wire_id("call", '_')
                } else {
                    tc.id
                };
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": id,
                        "type": "function",
                        "function": { "name": tc.name, "arguments": args_str }
                    }]
                })
            }
        };
        out.push_back(sse_data_event(&build_chat_completion_chunk(
            &self.cfg.id,
            self.cfg.created,
            &self.cfg.model,
            delta_json,
            None,
            None,
        )));
    }

    fn on_done(&mut self, done: ChatCompletionOutput, out: &mut VecDeque<Event>) {
        let inline_usage = (self.cfg.usage_mode == ChatSseUsageMode::InlineFinalChunk)
            .then(|| build_openai_usage_json(&done, self.cfg.include_cached_details));
        out.push_back(sse_data_event(&build_chat_completion_chunk(
            &self.cfg.id,
            self.cfg.created,
            &self.cfg.model,
            json!({}),
            Some(done.finish_reason.as_openai_str()),
            inline_usage,
        )));
        if self.cfg.usage_mode == ChatSseUsageMode::SeparateUsageChunk {
            out.push_back(sse_data_event(&json!({
                "id": self.cfg.id,
                "object": "chat.completion.chunk",
                "created": self.cfg.created,
                "model": self.cfg.model,
                "choices": [],
                "usage": build_openai_usage_json(&done, self.cfg.include_cached_details),
            })));
        }
        out.push_back(sse_done_event());
    }

    fn on_error(&mut self, err: ChatApiError, out: &mut VecDeque<Event>) {
        push_openai_error(err, self.cfg.emit_done_on_error, out);
    }

    fn on_eof(&mut self, out: &mut VecDeque<Event>) {
        out.push_back(sse_done_event());
    }
}

/// Builds an Axum SSE [`Response`] streaming OpenAI `/v1/chat/completions` chunks.
pub fn build_chat_completion_sse<S, F>(
    cfg: ChatSseConfig,
    rx: S,
    shutdown_rx: Option<watch::Receiver<bool>>,
    guard: Option<RequestLifecycleGuard>,
    map_event: F,
) -> Response
where
    S: ChatEventSource,
    F: FnMut(S::Item) -> Option<ChatStreamEvent> + Send + 'static,
{
    let keep_alive = cfg.keep_alive_secs;
    drive_sse_stream(
        rx,
        shutdown_rx,
        guard,
        keep_alive,
        map_event,
        OpenAiChatSseEncoder {
            cfg,
            tool_call_index: 0,
        },
    )
}

/// Configuration for [`build_text_completion_sse`].
#[derive(Debug, Clone)]
pub struct TextCompletionSseConfig {
    /// Completion ID (`cmpl-...`).
    pub id: String,
    /// Model name echoed in each SSE chunk.
    pub model: String,
    /// Unix creation timestamp.
    pub created: u64,
    /// Include `usage` on the final completion chunk.
    pub include_final_usage: bool,
    /// Emit `[DONE]` after an in-band error payload.
    pub emit_done_on_error: bool,
    /// Optional keep-alive interval in seconds.
    pub keep_alive_secs: Option<u64>,
}

struct TextCompletionSseEncoder(TextCompletionSseConfig);

impl SseEventEncoder for TextCompletionSseEncoder {
    fn on_delta(&mut self, delta: ChatStreamDelta, out: &mut VecDeque<Event>) {
        if let ChatStreamDelta::Text(text) = delta {
            out.push_back(sse_data_event(&json!({
                "id": self.0.id,
                "object": "text_completion",
                "created": self.0.created,
                "model": self.0.model,
                "choices": [{ "index": 0, "text": text, "finish_reason": Value::Null }],
            })));
        }
    }

    fn on_done(&mut self, done: ChatCompletionOutput, out: &mut VecDeque<Event>) {
        let mut chunk = json!({
            "id": self.0.id,
            "object": "text_completion",
            "created": self.0.created,
            "model": self.0.model,
            "choices": [{ "index": 0, "text": "", "finish_reason": done.finish_reason.as_openai_str() }],
        });
        if self.0.include_final_usage
            && let Some(obj) = chunk.as_object_mut()
        {
            obj.insert(
                "usage".to_owned(),
                build_openai_usage_json(&done, done.usage.cached_tokens > 0),
            );
        }
        out.push_back(sse_data_event(&chunk));
        out.push_back(sse_done_event());
    }

    fn on_error(&mut self, err: ChatApiError, out: &mut VecDeque<Event>) {
        push_openai_error(err, self.0.emit_done_on_error, out);
    }

    fn on_eof(&mut self, out: &mut VecDeque<Event>) {
        out.push_back(sse_done_event());
    }
}

/// Builds an Axum SSE [`Response`] streaming OpenAI legacy `/v1/completions` chunks.
pub fn build_text_completion_sse<S, F>(
    cfg: TextCompletionSseConfig,
    rx: S,
    shutdown_rx: Option<watch::Receiver<bool>>,
    guard: Option<RequestLifecycleGuard>,
    map_event: F,
) -> Response
where
    S: ChatEventSource,
    F: FnMut(S::Item) -> Option<ChatStreamEvent> + Send + 'static,
{
    let keep_alive = cfg.keep_alive_secs;
    drive_sse_stream(
        rx,
        shutdown_rx,
        guard,
        keep_alive,
        map_event,
        TextCompletionSseEncoder(cfg),
    )
}

struct ResponsesSseEncoder {
    response_id: String,
    model_id: String,
    created: u64,
    msg_item_id: String,
    emitted_calls: Vec<(String, String)>,
}

impl SseEventEncoder for ResponsesSseEncoder {
    fn push_initial(&mut self, out: &mut VecDeque<Event>) {
        out.push_back(named_event(
            "response.created",
            &json!({
                "type": "response.created",
                "response": {
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created,
                    "status": "in_progress",
                    "model": self.model_id,
                    "output": [],
                }
            }),
        ));
    }

    fn on_delta(&mut self, delta: ChatStreamDelta, out: &mut VecDeque<Event>) {
        match delta {
            ChatStreamDelta::Reasoning(thought) => out.push_back(named_event(
                "response.reasoning_summary_text.delta",
                &json!({ "type": "response.reasoning_summary_text.delta", "delta": thought }),
            )),
            ChatStreamDelta::Text(text) => out.push_back(named_event(
                "response.output_text.delta",
                &json!({
                    "type": "response.output_text.delta",
                    "item_id": self.msg_item_id,
                    "delta": text,
                }),
            )),
            ChatStreamDelta::ToolCall(tc) => {
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                let fc_id = new_wire_id("fc", '_');
                let call_id = if tc.id.is_empty() {
                    new_wire_id("call", '_')
                } else {
                    tc.id
                };
                self.emitted_calls.push((fc_id.clone(), call_id.clone()));
                out.push_back(named_event(
                    "response.output_item.done",
                    &json!({
                        "type": "response.output_item.done",
                        "item": {
                            "id": fc_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": call_id,
                            "name": tc.name,
                            "arguments": args_str,
                        }
                    }),
                ));
            }
        }
    }

    fn on_done(&mut self, done: ChatCompletionOutput, out: &mut VecDeque<Event>) {
        let is_incomplete = done.finish_reason == crate::chat_runtime::ChatFinishReason::Length;
        let ev_name = if is_incomplete {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let resp_obj = build_responses_json(
            &self.response_id,
            &self.model_id,
            self.created,
            &done,
            Some(&self.msg_item_id),
            &self.emitted_calls,
            true,
        );
        out.push_back(named_event(
            ev_name,
            &json!({ "type": ev_name, "response": resp_obj }),
        ));
    }

    fn on_error(&mut self, err: ChatApiError, out: &mut VecDeque<Event>) {
        let err_obj = json!({ "type": err.kind, "message": err.message });
        out.push_back(named_event(
            "response.failed",
            &json!({
                "type": "response.failed",
                "response": {
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created,
                    "status": "failed",
                    "model": self.model_id,
                    "error": err_obj,
                },
                "error": err_obj,
            }),
        ));
    }

    fn on_eof(&mut self, _out: &mut VecDeque<Event>) {}
}

/// Builds an Axum SSE [`Response`] streaming OpenAI `/v1/responses` events with correlated
/// `function_call` IDs between `response.output_item.done` and `response.completed`.
#[allow(clippy::too_many_arguments)]
pub fn build_responses_sse<S, F>(
    response_id: String,
    model_id: String,
    created: u64,
    keep_alive_secs: Option<u64>,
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
        keep_alive_secs,
        map_event,
        ResponsesSseEncoder {
            response_id,
            model_id,
            created,
            msg_item_id: new_wire_id("msg", '_'),
            emitted_calls: Vec::new(),
        },
    )
}
