//! OpenAI Responses API SSE stream encoder and non-streaming JSON collector for Qwen4.
#![forbid(unsafe_code)]

use std::{collections::VecDeque, convert::Infallible, time::Duration};

use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::stream;
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{FinishReason, StateId},
    tokenizer::{
        IncrementalDecoder, Qwen4Tokenizer, StreamDelta, StreamEventParser, ToolParamSchemas,
    },
};
use tokio::sync::mpsc;

use crate::{
    chat_runtime::{ChatFinishReason, new_wire_id, openai::build_responses_envelope},
    qwen4::{
        actor::TokenEvent,
        middleware::ApiError,
        routes::{
            MAX_SSE_COALESCE_TOKENS, RequestGuard, collect_parsed_generation, drain_token_burst,
        },
    },
};

#[derive(Debug, Clone, PartialEq, Eq)]
enum ActiveOutputItem {
    None,
    Reasoning {
        item_id: String,
        output_index: usize,
        accumulated: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        accumulated: String,
    },
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_responses_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: Qwen4Tokenizer,
    response_id: String,
    created_at: u64,
    model_name: String,
    previous_response_id: Option<String>,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
    request_timeout: Duration,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct RespSseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        deadline: tokio::time::Instant,
        decoder: IncrementalDecoder,
        parser: StreamEventParser,
        response_id: String,
        created_at: u64,
        model_name: String,
        previous_response_id: Option<String>,
        started: bool,
        seq: usize,
        next_output_index: usize,
        active_item: ActiveOutputItem,
        completed_items: Vec<Value>,
        output_text: String,
        token_batch: Vec<u32>,
        deferred_terminal: Option<TokenEvent>,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let initial = RespSseState {
        rx,
        guard,
        deadline: tokio::time::Instant::now() + request_timeout,
        decoder: IncrementalDecoder::new(tokenizer),
        parser: StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas),
        response_id,
        created_at,
        model_name,
        previous_response_id,
        started: false,
        seq: 0,
        next_output_index: 0,
        active_item: ActiveOutputItem::None,
        completed_items: Vec::new(),
        output_text: String::new(),
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
        pending: VecDeque::with_capacity(12),
        finished: false,
    };

    let s = stream::unfold(initial, |mut st| async move {
        loop {
            if let Some(ev) = st.pending.pop_front() {
                return Some((Ok(ev), st));
            }
            if st.finished {
                return None;
            }
            if !st.started {
                st.started = true;
                let skeleton = build_responses_envelope(
                    &st.response_id,
                    st.created_at,
                    &st.model_name,
                    "in_progress",
                    None,
                    st.previous_response_id.as_deref(),
                    &[],
                    "",
                    None,
                    None,
                    None,
                );
                push_sse_event(
                    &mut st.pending,
                    &mut st.seq,
                    "response.created",
                    json!({ "response": skeleton }),
                );
                push_sse_event(
                    &mut st.pending,
                    &mut st.seq,
                    "response.in_progress",
                    json!({ "response": skeleton }),
                );
                continue;
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else {
                match tokio::time::timeout_at(st.deadline, st.rx.recv()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => {
                        let failed = build_responses_envelope(
                            &st.response_id,
                            st.created_at,
                            &st.model_name,
                            "failed",
                            None,
                            st.previous_response_id.as_deref(),
                            &st.completed_items,
                            &st.output_text,
                            None,
                            None,
                            Some(json!({
                                "code": "internal_error",
                                "message": "inference stream terminated unexpectedly",
                            })),
                        );
                        push_sse_event(
                            &mut st.pending,
                            &mut st.seq,
                            "response.failed",
                            json!({ "response": failed }),
                        );
                        st.finished = true;
                        continue;
                    }
                    Err(_) => {
                        st.guard.cancel_now();
                        let failed = build_responses_envelope(
                            &st.response_id,
                            st.created_at,
                            &st.model_name,
                            "failed",
                            None,
                            st.previous_response_id.as_deref(),
                            &st.completed_items,
                            &st.output_text,
                            None,
                            None,
                            Some(json!({
                                "code": "timeout_error",
                                "message": "streaming generation request timed out",
                            })),
                        );
                        push_sse_event(
                            &mut st.pending,
                            &mut st.seq,
                            "response.failed",
                            json!({ "response": failed }),
                        );
                        st.finished = true;
                        continue;
                    }
                }
            };

            match ev {
                TokenEvent::Token(first_id) => {
                    drain_token_burst(
                        first_id,
                        &mut st.rx,
                        &mut st.token_batch,
                        &mut st.deferred_terminal,
                    );
                    let chunk = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !chunk.is_empty() {
                        let parsed = st.parser.push(&chunk);
                        push_responses_deltas(
                            &mut st.pending,
                            &mut st.seq,
                            &mut st.active_item,
                            &mut st.next_output_index,
                            &mut st.completed_items,
                            &mut st.output_text,
                            parsed.deltas,
                        );
                        if parsed.hit_stop_sequence {
                            st.guard.cancel_now();
                        }
                    }
                }
                TokenEvent::Done {
                    stats,
                    saved_state_id,
                } => {
                    let tail = st.decoder.finish().unwrap_or_default();
                    let p1 = st.parser.push(&tail);
                    let p2 = st.parser.finish();
                    push_responses_deltas(
                        &mut st.pending,
                        &mut st.seq,
                        &mut st.active_item,
                        &mut st.next_output_index,
                        &mut st.completed_items,
                        &mut st.output_text,
                        p1.deltas,
                    );
                    push_responses_deltas(
                        &mut st.pending,
                        &mut st.seq,
                        &mut st.active_item,
                        &mut st.next_output_index,
                        &mut st.completed_items,
                        &mut st.output_text,
                        p2.deltas,
                    );
                    close_active_output_item(
                        &mut st.pending,
                        &mut st.seq,
                        &mut st.active_item,
                        &mut st.completed_items,
                    );

                    let finish = if st.parser.matched_stop_sequence().is_some() {
                        FinishReason::StopSequence
                    } else if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else {
                        stats.finish_reason
                    };
                    let (status_str, incomplete_reason, terminal_event) = match finish {
                        FinishReason::Length => (
                            "incomplete",
                            Some("max_output_tokens"),
                            "response.incomplete",
                        ),
                        _ => ("completed", None, "response.completed"),
                    };
                    let usage = responses_usage_json(
                        stats.prompt_tokens,
                        stats.cached_prefix_tokens,
                        stats.generated_tokens,
                    );
                    let final_resp = build_responses_envelope(
                        &st.response_id,
                        st.created_at,
                        &st.model_name,
                        status_str,
                        incomplete_reason,
                        st.previous_response_id.as_deref(),
                        &st.completed_items,
                        &st.output_text,
                        Some(usage),
                        saved_state_id.as_ref().map(StateId::as_str),
                        None,
                    );
                    push_sse_event(
                        &mut st.pending,
                        &mut st.seq,
                        terminal_event,
                        json!({ "response": final_resp }),
                    );
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    let failed = build_responses_envelope(
                        &st.response_id,
                        st.created_at,
                        &st.model_name,
                        "failed",
                        None,
                        st.previous_response_id.as_deref(),
                        &st.completed_items,
                        &st.output_text,
                        None,
                        None,
                        Some(json!({
                            "code": api_err.kind,
                            "message": api_err.message,
                        })),
                    );
                    push_sse_event(
                        &mut st.pending,
                        &mut st.seq,
                        "response.failed",
                        json!({ "response": failed }),
                    );
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn responses_usage_json(prompt_tokens: usize, cached_tokens: usize, output_tokens: usize) -> Value {
    json!({
        "input_tokens": prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens,
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {
            "reasoning_tokens": 0,
        },
        "total_tokens": prompt_tokens.saturating_add(output_tokens),
    })
}

fn push_sse_event(
    pending: &mut VecDeque<Event>,
    seq: &mut usize,
    event_type: &str,
    mut body: Value,
) {
    let cur = *seq;
    *seq = seq.saturating_add(1);
    if let Some(obj) = body.as_object_mut() {
        obj.insert("type".to_owned(), json!(event_type));
        obj.insert("sequence_number".to_owned(), json!(cur));
    }
    pending.push_back(Event::default().event(event_type).data(body.to_string()));
}

fn close_active_output_item(
    pending: &mut VecDeque<Event>,
    seq: &mut usize,
    active: &mut ActiveOutputItem,
    completed_items: &mut Vec<Value>,
) {
    match std::mem::replace(active, ActiveOutputItem::None) {
        ActiveOutputItem::None => {}
        ActiveOutputItem::Reasoning {
            item_id,
            output_index,
            accumulated,
        } => {
            push_sse_event(
                pending,
                seq,
                "response.reasoning_text.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "text": accumulated,
                }),
            );
            let item = json!({
                "id": item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{ "type": "summary_text", "text": accumulated }],
                "content": [{ "type": "reasoning_text", "text": accumulated }],
            });
            push_sse_event(
                pending,
                seq,
                "response.output_item.done",
                json!({
                    "output_index": output_index,
                    "item": item,
                }),
            );
            completed_items.push(item);
        }
        ActiveOutputItem::Message {
            item_id,
            output_index,
            accumulated,
        } => {
            push_sse_event(
                pending,
                seq,
                "response.output_text.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "text": accumulated,
                }),
            );
            let part = json!({
                "type": "output_text",
                "text": accumulated,
                "annotations": [],
            });
            push_sse_event(
                pending,
                seq,
                "response.content_part.done",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": part,
                }),
            );
            let item = json!({
                "id": item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part],
            });
            push_sse_event(
                pending,
                seq,
                "response.output_item.done",
                json!({
                    "output_index": output_index,
                    "item": item,
                }),
            );
            completed_items.push(item);
        }
    }
}

fn push_responses_deltas(
    pending: &mut VecDeque<Event>,
    seq: &mut usize,
    active: &mut ActiveOutputItem,
    next_output_index: &mut usize,
    completed_items: &mut Vec<Value>,
    output_text: &mut String,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        match d {
            StreamDelta::Thinking(t) => {
                if !matches!(active, ActiveOutputItem::Reasoning { .. }) {
                    close_active_output_item(pending, seq, active, completed_items);
                    let idx = *next_output_index;
                    *next_output_index += 1;
                    let item_id = new_wire_id("rs", '_');
                    push_sse_event(
                        pending,
                        seq,
                        "response.output_item.added",
                        json!({
                            "output_index": idx,
                            "item": {
                                "id": item_id,
                                "type": "reasoning",
                                "status": "in_progress",
                                "summary": [],
                                "content": [],
                            }
                        }),
                    );
                    *active = ActiveOutputItem::Reasoning {
                        item_id,
                        output_index: idx,
                        accumulated: String::new(),
                    };
                }
                if let ActiveOutputItem::Reasoning {
                    item_id,
                    output_index,
                    accumulated,
                } = active
                {
                    accumulated.push_str(&t);
                    push_sse_event(
                        pending,
                        seq,
                        "response.reasoning_text.delta",
                        json!({
                            "item_id": item_id,
                            "output_index": *output_index,
                            "content_index": 0,
                            "delta": t,
                        }),
                    );
                }
            }
            StreamDelta::Text(t) => {
                if !matches!(active, ActiveOutputItem::Message { .. }) {
                    close_active_output_item(pending, seq, active, completed_items);
                    let idx = *next_output_index;
                    *next_output_index += 1;
                    let item_id = new_wire_id("msg", '_');
                    push_sse_event(
                        pending,
                        seq,
                        "response.output_item.added",
                        json!({
                            "output_index": idx,
                            "item": {
                                "id": item_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            }
                        }),
                    );
                    push_sse_event(
                        pending,
                        seq,
                        "response.content_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": idx,
                            "content_index": 0,
                            "part": {
                                "type": "output_text",
                                "text": "",
                                "annotations": [],
                            }
                        }),
                    );
                    *active = ActiveOutputItem::Message {
                        item_id,
                        output_index: idx,
                        accumulated: String::new(),
                    };
                }
                output_text.push_str(&t);
                if let ActiveOutputItem::Message {
                    item_id,
                    output_index,
                    accumulated,
                } = active
                {
                    accumulated.push_str(&t);
                    push_sse_event(
                        pending,
                        seq,
                        "response.output_text.delta",
                        json!({
                            "item_id": item_id,
                            "output_index": *output_index,
                            "content_index": 0,
                            "delta": t,
                        }),
                    );
                }
            }
            StreamDelta::ToolCall(tc) => {
                close_active_output_item(pending, seq, active, completed_items);
                let idx = *next_output_index;
                *next_output_index += 1;
                let item_id = new_wire_id("fc", '_');
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                push_sse_event(
                    pending,
                    seq,
                    "response.output_item.added",
                    json!({
                        "output_index": idx,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": "",
                        }
                    }),
                );
                push_sse_event(
                    pending,
                    seq,
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "delta": args_str,
                    }),
                );
                push_sse_event(
                    pending,
                    seq,
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "arguments": args_str,
                    }),
                );
                let done_item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": args_str,
                });
                push_sse_event(
                    pending,
                    seq,
                    "response.output_item.done",
                    json!({
                        "output_index": idx,
                        "item": done_item,
                    }),
                );
                completed_items.push(done_item);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn collect_responses_json(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: Qwen4Tokenizer,
    response_id: String,
    created_at: u64,
    model_name: String,
    previous_response_id: Option<String>,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Result<Value, ApiError> {
    let collected = collect_parsed_generation(
        rx,
        guard,
        tokenizer,
        starts_in_thinking,
        stop_sequences,
        tool_schemas,
    )
    .await?;
    let out = collected.output;

    let mut output_items = Vec::new();
    if !out.reasoning.is_empty() {
        output_items.push(json!({
            "id": new_wire_id("rs", '_'),
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": out.reasoning }],
            "content": [{ "type": "reasoning_text", "text": out.reasoning }],
        }));
    }
    if !out.text.is_empty() || out.tool_calls.is_empty() {
        output_items.push(json!({
            "id": new_wire_id("msg", '_'),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": out.text,
                "annotations": [],
            }],
        }));
    }
    for tc in &out.tool_calls {
        let args_str = serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
        output_items.push(json!({
            "id": new_wire_id("fc", '_'),
            "type": "function_call",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": args_str,
        }));
    }

    let (status_str, incomplete_reason) = match out.finish_reason {
        ChatFinishReason::Length => ("incomplete", Some("max_output_tokens")),
        _ => ("completed", None),
    };
    let usage = responses_usage_json(
        out.usage.prompt_tokens,
        out.usage.cached_tokens,
        out.usage.completion_tokens,
    );
    Ok(build_responses_envelope(
        &response_id,
        created_at,
        &model_name,
        status_str,
        incomplete_reason,
        previous_response_id.as_deref(),
        &output_items,
        &out.text,
        Some(usage),
        collected.saved_state_id.as_ref().map(StateId::as_str),
        None,
    ))
}
