//! Unified Qwen4 token-stream adapter (`Qwen4ChatEventSource`) implementing
//! [`crate::chat_runtime::ChatEventSource`] and shared non-streaming collector.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::Duration,
};

use tensa_qwen4::{
    core::{FinishReason, StateId},
    engine::StreamGenerationStats,
    tokenizer::{
        IncrementalDecoder, Qwen4Tokenizer, StreamDelta, StreamEventParser, ToolParamSchemas,
    },
};
use tokio::{sync::mpsc, time::Sleep};

use crate::{
    chat_runtime::{
        ChatApiError, ChatCompletionOutput, ChatEventSource, ChatFinishReason, ChatStreamDelta,
        ChatStreamEvent, ChatToolCall, ChatUsage, StopSequenceTracker,
    },
    qwen4::{
        actor::TokenEvent,
        middleware::ApiError,
        routes::{MAX_SSE_COALESCE_TOKENS, RequestGuard, drain_token_burst},
    },
};

fn map_finish(reason: FinishReason) -> ChatFinishReason {
    match reason {
        FinishReason::Stop => ChatFinishReason::Stop,
        FinishReason::StopSequence => ChatFinishReason::StopSequence,
        FinishReason::ToolCalls => ChatFinishReason::ToolCalls,
        FinishReason::Length => ChatFinishReason::Length,
        FinishReason::Cancelled => ChatFinishReason::Cancelled,
    }
}

pub(crate) enum ParseMode {
    Chat {
        starts_in_thinking: bool,
        tool_schemas: ToolParamSchemas,
    },
    Completion {
        echo_prefix: Option<String>,
    },
}

enum ParseState {
    Chat(StreamEventParser),
    Completion(StopSequenceTracker),
}

impl ParseState {
    fn from_mode(mode: ParseMode, stop_sequences: Vec<String>) -> Self {
        match mode {
            ParseMode::Chat {
                starts_in_thinking,
                tool_schemas,
            } => Self::Chat(
                StreamEventParser::new(starts_in_thinking, stop_sequences)
                    .with_tool_schemas(tool_schemas),
            ),
            ParseMode::Completion { .. } => {
                Self::Completion(StopSequenceTracker::new(stop_sequences))
            }
        }
    }

    fn push(&mut self, text: &str, out: &mut VecDeque<ChatStreamEvent>) -> bool {
        match self {
            Self::Chat(p) => {
                let parsed = p.push(text);
                push_deltas(parsed.deltas, out);
                parsed.hit_stop_sequence
            }
            Self::Completion(f) => {
                let (vis, hit) = f.push(text);
                if !vis.is_empty() {
                    out.push_back(ChatStreamEvent::Delta(ChatStreamDelta::Text(vis)));
                }
                hit
            }
        }
    }

    fn finish(
        &mut self,
        tail: &str,
        stats: &StreamGenerationStats,
        out: &mut VecDeque<ChatStreamEvent>,
    ) -> ChatCompletionOutput {
        let (finish_reason, matched_stop) = match self {
            Self::Chat(p) => {
                push_deltas(p.push(tail).deltas, out);
                push_deltas(p.finish().deltas, out);
                let matched = p.matched_stop_sequence().map(str::to_owned);
                let reason = if matched.is_some() {
                    ChatFinishReason::StopSequence
                } else if p.saw_tool_call() {
                    ChatFinishReason::ToolCalls
                } else {
                    map_finish(stats.finish_reason)
                };
                (reason, matched)
            }
            Self::Completion(f) => {
                let (mut vis, _) = f.push(tail);
                vis.push_str(&f.finish());
                if !vis.is_empty() {
                    out.push_back(ChatStreamEvent::Delta(ChatStreamDelta::Text(vis)));
                }
                let reason = if f.hit_stop() {
                    ChatFinishReason::StopSequence
                } else {
                    map_finish(stats.finish_reason)
                };
                (reason, f.matched_stop().map(str::to_owned))
            }
        };
        ChatCompletionOutput {
            text: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            finish_reason,
            matched_stop,
            usage: ChatUsage {
                prompt_tokens: stats.prompt_tokens,
                completion_tokens: stats.generated_tokens,
                cached_tokens: stats.cached_prefix_tokens,
            },
        }
    }
}

fn push_deltas(deltas: Vec<StreamDelta>, out: &mut VecDeque<ChatStreamEvent>) {
    for d in deltas {
        let delta = match d {
            StreamDelta::Thinking(t) => ChatStreamDelta::Reasoning(t),
            StreamDelta::Text(t) => ChatStreamDelta::Text(t),
            StreamDelta::ToolCall(tc) => ChatStreamDelta::ToolCall(ChatToolCall {
                id: tc.id,
                name: tc.name,
                arguments: tc.arguments,
            }),
        };
        out.push_back(ChatStreamEvent::Delta(delta));
    }
}

/// [`ChatEventSource`] bridging Qwen4's [`TokenEvent`] channel into [`crate::chat_runtime`] SSE.
pub(crate) struct Qwen4ChatEventSource {
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    deadline: Pin<Box<Sleep>>,
    decoder: IncrementalDecoder,
    parse: ParseState,
    token_batch: Vec<u32>,
    deferred: Option<TokenEvent>,
    queued: VecDeque<ChatStreamEvent>,
    saved_state_id: Arc<OnceLock<String>>,
    timeout_msg: &'static str,
    eof_error: Option<&'static str>,
    done: bool,
}

impl Qwen4ChatEventSource {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        tokenizer: Qwen4Tokenizer,
        mode: ParseMode,
        stop_sequences: Vec<String>,
        timeout: Duration,
        saved_state_id: Arc<OnceLock<String>>,
        eof_error: Option<&'static str>,
    ) -> Self {
        let timeout_msg = match mode {
            ParseMode::Chat { .. } => "streaming generation request timed out",
            ParseMode::Completion { .. } => "streaming completion request timed out",
        };
        Self {
            rx,
            guard,
            deadline: Box::pin(tokio::time::sleep(timeout)),
            decoder: IncrementalDecoder::new(tokenizer),
            parse: ParseState::from_mode(mode, stop_sequences),
            token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
            deferred: None,
            queued: VecDeque::with_capacity(8),
            saved_state_id,
            timeout_msg,
            eof_error,
            done: false,
        }
    }
}

impl ChatEventSource for Qwen4ChatEventSource {
    type Item = ChatStreamEvent;

    fn poll_next_item(&mut self, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.queued.pop_front() {
                return Poll::Ready(Some(ev));
            }
            if self.done {
                return Poll::Ready(None);
            }
            let raw = if let Some(d) = self.deferred.take() {
                Some(d)
            } else {
                match self.rx.poll_recv(cx) {
                    Poll::Ready(opt) => opt,
                    Poll::Pending => {
                        if self.deadline.as_mut().poll(cx).is_ready() {
                            self.guard.cancel_now();
                            self.done = true;
                            return Poll::Ready(Some(ChatStreamEvent::Error(
                                ChatApiError::timeout(self.timeout_msg),
                            )));
                        }
                        return Poll::Pending;
                    }
                }
            };
            let Some(ev) = raw else {
                self.done = true;
                return Poll::Ready(
                    self.eof_error
                        .map(|m| ChatStreamEvent::Error(ChatApiError::internal(m))),
                );
            };
            match ev {
                TokenEvent::Token(first_id) => {
                    drain_token_burst(
                        first_id,
                        &mut self.rx,
                        &mut self.token_batch,
                        &mut self.deferred,
                    );
                    let chunk = self
                        .decoder
                        .push_batch(&self.token_batch)
                        .unwrap_or_default();
                    if !chunk.is_empty() && self.parse.push(&chunk, &mut self.queued) {
                        self.guard.cancel_now();
                    }
                }
                TokenEvent::Done {
                    stats,
                    saved_state_id,
                } => {
                    if let Some(sid) = saved_state_id {
                        let _ = self.saved_state_id.set(sid.as_str().to_owned());
                    }
                    let tail = self.decoder.finish().unwrap_or_default();
                    let out = self.parse.finish(&tail, &stats, &mut self.queued);
                    self.queued.push_back(ChatStreamEvent::Done(out));
                    self.done = true;
                }
                TokenEvent::Error(err) => {
                    self.done = true;
                    return Poll::Ready(Some(ChatStreamEvent::Error(ApiError::from(err))));
                }
            }
        }
    }
}

/// Normalized non-streaming generation output shared across all Qwen4 generation endpoints.
pub(crate) struct CollectedGeneration {
    pub(crate) output: ChatCompletionOutput,
    pub(crate) saved_state_id: Option<StateId>,
}

/// Collects a non-streaming Qwen4 token stream with bulk-decode fast path when no stop sequences
/// are configured.
pub(crate) async fn collect_qwen4_generation(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: Qwen4Tokenizer,
    stop_sequences: Vec<String>,
    mode: ParseMode,
) -> Result<CollectedGeneration, ApiError> {
    let mut decoder =
        (!stop_sequences.is_empty()).then(|| IncrementalDecoder::new(tokenizer.clone()));
    let mut bulk_ids = Vec::with_capacity(if decoder.is_some() { 0 } else { 256 });
    let mut text = match &mode {
        ParseMode::Completion { echo_prefix } => echo_prefix.clone().unwrap_or_default(),
        ParseMode::Chat { .. } => String::new(),
    };
    let (mut reasoning, mut tool_calls) = (String::new(), Vec::new());
    let mut parse = ParseState::from_mode(mode, stop_sequences);
    let mut scratch = VecDeque::new();

    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(id) => {
                if let Some(ref mut dec) = decoder {
                    let s = dec
                        .push(id)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let hit = parse.push(&s, &mut scratch);
                    drain_deltas(&mut scratch, &mut text, &mut reasoning, &mut tool_calls);
                    if hit {
                        guard.cancel_now();
                    }
                } else {
                    bulk_ids.push(id);
                }
            }
            TokenEvent::Done {
                stats,
                saved_state_id,
            } => {
                let tail = match decoder {
                    Some(mut dec) => dec
                        .finish()
                        .map_err(|e| ApiError::internal(e.to_string()))?,
                    None if !bulk_ids.is_empty() => tokenizer
                        .decode(&bulk_ids, false)
                        .map_err(|e| ApiError::internal(e.to_string()))?,
                    None => String::new(),
                };
                let mut output = parse.finish(&tail, &stats, &mut scratch);
                drain_deltas(&mut scratch, &mut text, &mut reasoning, &mut tool_calls);
                (output.text, output.reasoning, output.tool_calls) = (text, reasoning, tool_calls);
                return Ok(CollectedGeneration {
                    output,
                    saved_state_id,
                });
            }
            TokenEvent::Error(err) => return Err(ApiError::from(err)),
        }
    }
    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

fn drain_deltas(
    q: &mut VecDeque<ChatStreamEvent>,
    text: &mut String,
    reasoning: &mut String,
    tool_calls: &mut Vec<ChatToolCall>,
) {
    while let Some(ChatStreamEvent::Delta(d)) = q.pop_front() {
        match d {
            ChatStreamDelta::Text(s) => text.push_str(&s),
            ChatStreamDelta::Reasoning(s) => reasoning.push_str(&s),
            ChatStreamDelta::ToolCall(c) => tool_calls.push(c),
        }
    }
}
