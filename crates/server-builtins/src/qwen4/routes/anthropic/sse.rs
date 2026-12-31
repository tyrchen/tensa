//! Anthropic Messages API SSE event-stream emitter for Qwen4 (`message_start`,
//! `content_block_start`/`delta`/`stop` with thinking signature, `message_delta`, `message_stop`).
#![forbid(unsafe_code)]

use std::{collections::VecDeque, convert::Infallible, time::Duration};

use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::stream;
use serde::Serialize;
use serde_json::json;
use tensa_qwen4::{
    core::FinishReason,
    tokenizer::{
        IncrementalDecoder, Qwen4Tokenizer, StreamDelta, StreamEventParser, ToolParamSchemas,
    },
};
use tokio::sync::mpsc;

use crate::{
    chat_runtime::anthropic::anthropic_sse_event,
    qwen4::{
        actor::TokenEvent,
        middleware::ApiError,
        routes::{MAX_SSE_COALESCE_TOKENS, RequestGuard, drain_token_burst},
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
}

#[derive(Serialize)]
struct AnthropicThinkingDeltaEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: AnthropicThinkingDeltaBody<'a>,
}

#[derive(Serialize)]
struct AnthropicThinkingDeltaBody<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'a str,
}

#[derive(Serialize)]
struct AnthropicTextDeltaEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: AnthropicTextDeltaBody<'a>,
}

#[derive(Serialize)]
struct AnthropicTextDeltaBody<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_anthropic_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: Qwen4Tokenizer,
    msg_id: String,
    model_name: String,
    input_tokens_est: usize,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
    request_timeout: Duration,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct SseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        deadline: tokio::time::Instant,
        decoder: IncrementalDecoder,
        parser: StreamEventParser,
        msg_id: String,
        model_name: String,
        input_tokens_est: usize,
        started: bool,
        active_block: ActiveBlock,
        next_block_index: usize,
        json_buf: Vec<u8>,
        token_batch: Vec<u32>,
        deferred_terminal: Option<TokenEvent>,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let initial = SseState {
        rx,
        guard,
        deadline: tokio::time::Instant::now() + request_timeout,
        decoder: IncrementalDecoder::new(tokenizer),
        parser: StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas),
        msg_id,
        model_name,
        input_tokens_est,
        started: false,
        active_block: ActiveBlock::None,
        next_block_index: 0,
        json_buf: Vec::with_capacity(512),
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
        pending: VecDeque::with_capacity(8),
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
                let payload = json!({
                    "type": "message_start",
                    "message": {
                        "id": st.msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": st.model_name,
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {
                            "input_tokens": st.input_tokens_est,
                            "output_tokens": 0,
                        }
                    }
                });
                return Some((Ok(anthropic_sse_event("message_start", &payload)), st));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else {
                match tokio::time::timeout_at(st.deadline, st.rx.recv()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => {
                        close_active_block(&mut st.pending, &mut st.active_block);
                        st.pending.push_back(
                            Event::default()
                                .event("message_stop")
                                .data(r#"{"type":"message_stop"}"#),
                        );
                        st.finished = true;
                        continue;
                    }
                    Err(_) => {
                        st.guard.cancel_now();
                        close_active_block(&mut st.pending, &mut st.active_block);
                        st.pending.push_back(anthropic_sse_event(
                            "error",
                            &json!({
                                "type": "error",
                                "error": {
                                    "type": "timeout_error",
                                    "message": "streaming generation request timed out"
                                }
                            }),
                        ));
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
                    let s = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !s.is_empty() {
                        let parsed = st.parser.push(&s);
                        push_anthropic_deltas(
                            &mut st.pending,
                            &mut st.active_block,
                            &mut st.next_block_index,
                            &mut st.json_buf,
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
                    push_anthropic_deltas(
                        &mut st.pending,
                        &mut st.active_block,
                        &mut st.next_block_index,
                        &mut st.json_buf,
                        p1.deltas,
                    );
                    push_anthropic_deltas(
                        &mut st.pending,
                        &mut st.active_block,
                        &mut st.next_block_index,
                        &mut st.json_buf,
                        p2.deltas,
                    );
                    close_active_block(&mut st.pending, &mut st.active_block);

                    let matched_stop = st.parser.matched_stop_sequence();
                    let finish = if matched_stop.is_some() {
                        FinishReason::StopSequence
                    } else if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else {
                        stats.finish_reason
                    };
                    let mut delta_payload = json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": finish.as_anthropic_str(),
                            "stop_sequence": matched_stop,
                        },
                        "usage": {
                            "input_tokens": stats.prompt_tokens,
                            "output_tokens": stats.generated_tokens,
                            "cache_read_input_tokens": stats.cached_prefix_tokens,
                        }
                    });
                    if let Some(ref sid) = saved_state_id
                        && let Some(obj) = delta_payload.as_object_mut()
                    {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
                    st.pending
                        .push_back(anthropic_sse_event("message_delta", &delta_payload));
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(r#"{"type":"message_stop"}"#),
                    );
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    st.pending.push_back(anthropic_sse_event(
                        "error",
                        &json!({
                            "type": "error",
                            "error": { "type": api_err.kind, "message": api_err.message }
                        }),
                    ));
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn close_active_block(pending: &mut VecDeque<Event>, active: &mut ActiveBlock) {
    let idx = match *active {
        ActiveBlock::None => return,
        ActiveBlock::Thinking(i) => {
            // Emit a signature_delta before closing thinking blocks so Claude Code / Anthropic
            // SDKs can round-trip multi-turn thinking blocks cleanly.
            pending.push_back(
                Event::default().event("content_block_delta").data(format!(
                    r#"{{"type":"content_block_delta","index":{i},"delta":{{"type":"signature_delta","signature":"qwen4_rs_local"}}}}"#
                )),
            );
            i
        }
        ActiveBlock::Text(i) => i,
    };
    *active = ActiveBlock::None;
    pending.push_back(
        Event::default()
            .event("content_block_stop")
            .data(format!(r#"{{"type":"content_block_stop","index":{idx}}}"#)),
    );
}

fn push_anthropic_deltas(
    pending: &mut VecDeque<Event>,
    active: &mut ActiveBlock,
    next_index: &mut usize,
    json_buf: &mut Vec<u8>,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        match d {
            StreamDelta::Thinking(t) => {
                let idx = match *active {
                    ActiveBlock::Thinking(i) => i,
                    _ => {
                        close_active_block(pending, active);
                        let i = *next_index;
                        *next_index += 1;
                        *active = ActiveBlock::Thinking(i);
                        pending.push_back(
                            Event::default().event("content_block_start").data(format!(
                                r#"{{"type":"content_block_start","index":{i},"content_block":{{"type":"thinking","thinking":""}}}}"#
                            )),
                        );
                        i
                    }
                };
                json_buf.clear();
                let payload = AnthropicThinkingDeltaEvent {
                    kind: "content_block_delta",
                    index: idx,
                    delta: AnthropicThinkingDeltaBody {
                        kind: "thinking_delta",
                        thinking: &t,
                    },
                };
                if serde_json::to_writer(&mut *json_buf, &payload).is_ok()
                    && let Ok(s) = std::str::from_utf8(json_buf)
                {
                    pending.push_back(Event::default().event("content_block_delta").data(s));
                }
            }
            StreamDelta::Text(t) => {
                let idx = match *active {
                    ActiveBlock::Text(i) => i,
                    _ => {
                        close_active_block(pending, active);
                        let i = *next_index;
                        *next_index += 1;
                        *active = ActiveBlock::Text(i);
                        pending.push_back(
                            Event::default().event("content_block_start").data(format!(
                                r#"{{"type":"content_block_start","index":{i},"content_block":{{"type":"text","text":""}}}}"#
                            )),
                        );
                        i
                    }
                };
                json_buf.clear();
                let payload = AnthropicTextDeltaEvent {
                    kind: "content_block_delta",
                    index: idx,
                    delta: AnthropicTextDeltaBody {
                        kind: "text_delta",
                        text: &t,
                    },
                };
                if serde_json::to_writer(&mut *json_buf, &payload).is_ok()
                    && let Ok(s) = std::str::from_utf8(json_buf)
                {
                    pending.push_back(Event::default().event("content_block_delta").data(s));
                }
            }
            StreamDelta::ToolCall(tc) => {
                close_active_block(pending, active);
                let i = *next_index;
                *next_index += 1;
                let tool_id = tc.id.replace("call_", "toolu_");
                let input_json =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                pending.push_back(anthropic_sse_event(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": i,
                        "content_block": {
                            "type": "tool_use",
                            "id": tool_id,
                            "name": tc.name,
                            "input": {}
                        }
                    }),
                ));
                pending.push_back(anthropic_sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": i,
                        "delta": { "type": "input_json_delta", "partial_json": input_json }
                    }),
                ));
                pending.push_back(
                    Event::default()
                        .event("content_block_stop")
                        .data(format!(r#"{{"type":"content_block_stop","index":{i}}}"#)),
                );
            }
        }
    }
}
