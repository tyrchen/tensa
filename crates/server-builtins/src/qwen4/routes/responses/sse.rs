//! OpenAI Responses API SSE stream encoder and non-streaming JSON collector for Qwen4, driven by
//! [`crate::chat_runtime::drive_sse_stream`] and [`crate::qwen4::routes::Qwen4ChatEventSource`].
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock},
};

use axum::response::{Response, sse::Event};
use serde_json::{Value, json};
use tensa_qwen4::core::StateId;

use crate::{
    chat_runtime::{
        ChatApiError, ChatCompletionOutput, ChatFinishReason, ChatStreamDelta, SseEventEncoder,
        drive_sse_stream, new_wire_id, openai::build_responses_envelope,
    },
    qwen4::{middleware::ApiError, routes::DispatchedGeneration},
};

fn reasoning_item(id: &str, text: &str) -> Value {
    json!({
        "id": id, "type": "reasoning", "status": "completed",
        "summary": [{ "type": "summary_text", "text": text }],
        "content": [{ "type": "reasoning_text", "text": text }],
    })
}

fn message_item(id: &str, part: Value) -> Value {
    json!({ "id": id, "type": "message", "status": "completed", "role": "assistant", "content": [part] })
}

fn function_call_item(id: &str, status: &str, call_id: &str, name: &str, arguments: &str) -> Value {
    json!({ "id": id, "type": "function_call", "status": status, "call_id": call_id, "name": name, "arguments": arguments })
}

fn finish_envelope_fields(
    out: &ChatCompletionOutput,
) -> (&'static str, Option<&'static str>, &'static str, Value) {
    let (status, incomplete, event) = match out.finish_reason {
        ChatFinishReason::Length => (
            "incomplete",
            Some("max_output_tokens"),
            "response.incomplete",
        ),
        _ => ("completed", None, "response.completed"),
    };
    let usage = json!({
        "input_tokens": out.usage.prompt_tokens,
        "input_tokens_details": { "cached_tokens": out.usage.cached_tokens },
        "output_tokens": out.usage.completion_tokens,
        "output_tokens_details": { "reasoning_tokens": 0 },
        "total_tokens": out.usage.total_tokens(),
    });
    (status, incomplete, event, usage)
}

enum ActiveItem {
    None,
    Reasoning { id: String, idx: usize, buf: String },
    Message { id: String, idx: usize, buf: String },
}

struct Qwen4ResponsesSseEncoder {
    response_id: String,
    created_at: u64,
    model_name: String,
    previous_response_id: Option<String>,
    saved_state_id: Arc<OnceLock<String>>,
    seq: usize,
    next_idx: usize,
    active: ActiveItem,
    completed: Vec<Value>,
    output_text: String,
}

impl Qwen4ResponsesSseEncoder {
    fn push_event(&mut self, out: &mut VecDeque<Event>, event_type: &str, mut body: Value) {
        let cur = self.seq;
        self.seq = self.seq.saturating_add(1);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("type".to_owned(), json!(event_type));
            obj.insert("sequence_number".to_owned(), json!(cur));
        }
        out.push_back(Event::default().event(event_type).data(body.to_string()));
    }

    fn alloc_item(
        &mut self,
        prefix: &str,
        item: Value,
        out: &mut VecDeque<Event>,
    ) -> (usize, String) {
        let (idx, id) = (self.next_idx, new_wire_id(prefix, '_'));
        self.next_idx += 1;
        let mut item = item;
        if let Some(obj) = item.as_object_mut() {
            obj.insert("id".to_owned(), json!(id));
        }
        self.push_event(
            out,
            "response.output_item.added",
            json!({ "output_index": idx, "item": item }),
        );
        (idx, id)
    }

    fn finish_item(&mut self, idx: usize, item: Value, out: &mut VecDeque<Event>) {
        self.push_event(
            out,
            "response.output_item.done",
            json!({ "output_index": idx, "item": item }),
        );
        self.completed.push(item);
    }

    fn close_active(&mut self, out: &mut VecDeque<Event>) {
        match std::mem::replace(&mut self.active, ActiveItem::None) {
            ActiveItem::None => {}
            ActiveItem::Reasoning { id, idx, buf } => {
                self.push_event(
                    out,
                    "response.reasoning_text.done",
                    json!({ "item_id": id, "output_index": idx, "content_index": 0, "text": buf }),
                );
                let item = reasoning_item(&id, &buf);
                self.finish_item(idx, item, out);
            }
            ActiveItem::Message { id, idx, buf } => {
                self.push_event(
                    out,
                    "response.output_text.done",
                    json!({ "item_id": id, "output_index": idx, "content_index": 0, "text": buf }),
                );
                let part = json!({ "type": "output_text", "text": buf, "annotations": [] });
                self.push_event(
                    out,
                    "response.content_part.done",
                    json!({ "item_id": id, "output_index": idx, "content_index": 0, "part": part }),
                );
                let item = message_item(&id, part);
                self.finish_item(idx, item, out);
            }
        }
    }

    fn envelope(
        &self,
        status: &str,
        incomplete: Option<&str>,
        usage: Option<Value>,
        sid: Option<&str>,
        err: Option<Value>,
    ) -> Value {
        build_responses_envelope(
            &self.response_id,
            self.created_at,
            &self.model_name,
            status,
            incomplete,
            self.previous_response_id.as_deref(),
            &self.completed,
            &self.output_text,
            usage,
            sid,
            err,
        )
    }

    fn emit_failed(&mut self, code: &str, message: &str, out: &mut VecDeque<Event>) {
        let failed = self.envelope(
            "failed",
            None,
            None,
            None,
            Some(json!({ "code": code, "message": message })),
        );
        self.push_event(out, "response.failed", json!({ "response": failed }));
    }
}

impl SseEventEncoder for Qwen4ResponsesSseEncoder {
    fn push_initial(&mut self, out: &mut VecDeque<Event>) {
        let skeleton = self.envelope("in_progress", None, None, None, None);
        self.push_event(out, "response.created", json!({ "response": skeleton }));
        self.push_event(out, "response.in_progress", json!({ "response": skeleton }));
    }

    fn on_delta(&mut self, delta: ChatStreamDelta, out: &mut VecDeque<Event>) {
        match delta {
            ChatStreamDelta::Reasoning(t) => {
                if !matches!(self.active, ActiveItem::Reasoning { .. }) {
                    self.close_active(out);
                    let (idx, id) = self.alloc_item("rs", json!({ "type": "reasoning", "status": "in_progress", "summary": [], "content": [] }), out);
                    self.active = ActiveItem::Reasoning {
                        id,
                        idx,
                        buf: String::new(),
                    };
                }
                if let ActiveItem::Reasoning { id, idx, buf } = &mut self.active {
                    buf.push_str(&t);
                    let (id, idx) = (id.clone(), *idx);
                    self.push_event(out, "response.reasoning_text.delta", json!({ "item_id": id, "output_index": idx, "content_index": 0, "delta": t }));
                }
            }
            ChatStreamDelta::Text(t) => {
                if !matches!(self.active, ActiveItem::Message { .. }) {
                    self.close_active(out);
                    let (idx, id) = self.alloc_item("msg", json!({ "type": "message", "status": "in_progress", "role": "assistant", "content": [] }), out);
                    self.push_event(out, "response.content_part.added", json!({ "item_id": id, "output_index": idx, "content_index": 0, "part": { "type": "output_text", "text": "", "annotations": [] } }));
                    self.active = ActiveItem::Message {
                        id,
                        idx,
                        buf: String::new(),
                    };
                }
                self.output_text.push_str(&t);
                if let ActiveItem::Message { id, idx, buf } = &mut self.active {
                    buf.push_str(&t);
                    let (id, idx) = (id.clone(), *idx);
                    self.push_event(out, "response.output_text.delta", json!({ "item_id": id, "output_index": idx, "content_index": 0, "delta": t }));
                }
            }
            ChatStreamDelta::ToolCall(tc) => {
                self.close_active(out);
                let args = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                let (idx, id) = self.alloc_item(
                    "fc",
                    function_call_item("", "in_progress", &tc.id, &tc.name, ""),
                    out,
                );
                self.push_event(
                    out,
                    "response.function_call_arguments.delta",
                    json!({ "item_id": id, "output_index": idx, "delta": args }),
                );
                self.push_event(
                    out,
                    "response.function_call_arguments.done",
                    json!({ "item_id": id, "output_index": idx, "arguments": args }),
                );
                let done_item = function_call_item(&id, "completed", &tc.id, &tc.name, &args);
                self.finish_item(idx, done_item, out);
            }
        }
    }

    fn on_done(&mut self, done: ChatCompletionOutput, out: &mut VecDeque<Event>) {
        self.close_active(out);
        let (status, incomplete, event, usage) = finish_envelope_fields(&done);
        let resp = self.envelope(
            status,
            incomplete,
            Some(usage),
            self.saved_state_id.get().map(String::as_str),
            None,
        );
        self.push_event(out, event, json!({ "response": resp }));
    }

    fn on_error(&mut self, err: ChatApiError, out: &mut VecDeque<Event>) {
        self.emit_failed(err.kind, &err.message, out);
    }

    fn on_eof(&mut self, out: &mut VecDeque<Event>) {
        self.emit_failed(
            "internal_error",
            "inference stream terminated unexpectedly",
            out,
        );
    }
}

pub(super) fn build_responses_sse(
    dispatched: DispatchedGeneration,
    response_id: String,
    created_at: u64,
    model_name: String,
    previous_response_id: Option<String>,
    stop_sequences: Vec<String>,
) -> Response {
    let saved_state_id = Arc::new(OnceLock::new());
    let src = dispatched.into_chat_source(
        stop_sequences,
        Arc::clone(&saved_state_id),
        Some("inference stream terminated unexpectedly"),
    );
    drive_sse_stream(
        src,
        None,
        None,
        Some(15),
        Some,
        Qwen4ResponsesSseEncoder {
            response_id,
            created_at,
            model_name,
            previous_response_id,
            saved_state_id,
            seq: 0,
            next_idx: 0,
            active: ActiveItem::None,
            completed: Vec::new(),
            output_text: String::new(),
        },
    )
}

pub(super) async fn collect_responses_json(
    dispatched: DispatchedGeneration,
    response_id: String,
    created_at: u64,
    model_name: String,
    previous_response_id: Option<String>,
    stop_sequences: Vec<String>,
) -> Result<Value, ApiError> {
    let collected = dispatched.collect_chat(stop_sequences).await?;
    let out = collected.output;
    let mut items = Vec::new();
    if !out.reasoning.is_empty() {
        items.push(reasoning_item(&new_wire_id("rs", '_'), &out.reasoning));
    }
    if !out.text.is_empty() || out.tool_calls.is_empty() {
        items.push(message_item(
            &new_wire_id("msg", '_'),
            json!({ "type": "output_text", "text": out.text, "annotations": [] }),
        ));
    }
    for tc in &out.tool_calls {
        let args = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
        items.push(function_call_item(
            &new_wire_id("fc", '_'),
            "completed",
            &tc.id,
            &tc.name,
            &args,
        ));
    }
    let (status, incomplete, _, usage) = finish_envelope_fields(&out);
    Ok(build_responses_envelope(
        &response_id,
        created_at,
        &model_name,
        status,
        incomplete,
        previous_response_id.as_deref(),
        &items,
        &out.text,
        Some(usage),
        collected.saved_state_id.as_ref().map(StateId::as_str),
        None,
    ))
}
