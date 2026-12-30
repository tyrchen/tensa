//! Anthropic Messages API (`POST /v1/messages`) compatible with Claude Code and Anthropic SDKs.
//!
//! Supports `thinking` blocks, `tool_use` / `tool_result` multi-turn flows, system prompts, and
//! full Anthropic SSE event framing (`message_start`, `content_block_start`/`delta`/`stop`,
//! `message_delta`, `message_stop`).

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tensa_qwen4::{
    core::{
        ChatMessage, ChatToolCallMessage, ChatToolFunction, FinishReason, MAX_CHAT_MESSAGES,
        ReasoningEffort, ResponseConstraint, SamplingParams, StateId, ToolCall, ToolDefinition,
    },
    tokenizer::{
        IncrementalDecoder, StreamDelta, StreamEventParser, ToolParamSchemas,
        assistant_prefill_has_content, extract_tool_param_types,
    },
};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::qwen4::{
    AppState,
    actor::{ActorCommand, GenerateCommand, TokenEvent},
    middleware::ApiError,
    parse_keep_alive_header,
    routes::{
        MAX_CONTENT_PARTS, MAX_TOOLS, RequestGuard, ResolvedToolChoice, apply_tool_choice,
        prepare_prompt_and_guidance,
    },
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicTextBlock {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicImageSource {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    media_type: String,
    #[serde(default)]
    data: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    RedactedThinking {},
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
        #[serde(default)]
        is_error: bool,
    },
    Image {
        #[serde(default)]
        source: Option<AnthropicImageSource>,
    },
    Document {},
    #[serde(other)]
    Unsupported,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolResultBlock {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicToolResultBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicContent,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    input_schema: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    budget_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct AnthropicToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicOutputConfig {
    #[serde(default)]
    format: Option<AnthropicOutputFormat>,
}

#[derive(Debug, Deserialize)]
struct AnthropicOutputFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    schema: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessagesRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoice>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
    #[serde(default)]
    output_config: Option<AnthropicOutputConfig>,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension: save the post-generation hybrid state and return its handle.
    #[serde(default)]
    save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicCountTokensRequest {
    model: String,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Vec<AnthropicTool>,
    #[serde(default)]
    tool_choice: Option<AnthropicToolChoice>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingConfig>,
}

/// `POST /v1/messages/count_tokens`: computes exact Qwen4 BPE + chat-template token count for
/// Claude Code and Anthropic SDK context-window accounting.
pub(crate) async fn count_tokens(
    State(state): State<AppState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Result<impl IntoResponse, ApiError> {
    if req.messages.is_empty() || req.messages.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "messages length must be 1..={MAX_CHAT_MESSAGES}"
        )));
    }
    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let effort = resolve_anthropic_effort(alias, req.thinking.as_ref())?;
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice)?;
    let mut chat_messages = convert_anthropic_messages(req.system, req.messages)?;
    let mut tools = convert_anthropic_tools(req.tools)?;
    apply_tool_choice(&tool_choice, &mut tools, &mut chat_messages, false)?;

    let tokenizer = state.tokenizer().await?;
    let (encoded, _) = prepare_prompt_and_guidance(
        &tokenizer,
        None,
        chat_messages,
        tools,
        effort,
        true,
        false,
        None,
    )
    .await?;

    Ok(Json(json!({ "input_tokens": encoded.token_ids.len() })))
}

/// `POST /v1/messages` handler (Anthropic SSE + non-streaming JSON).
pub(crate) async fn create_message(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    if req.messages.is_empty() || req.messages.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "messages length must be 1..={MAX_CHAT_MESSAGES}"
        )));
    }

    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let constraint = parse_anthropic_output_config(req.output_config)?;
    let explicit_thinking_enabled = matches!(
        req.thinking.as_ref().map(|t| t.kind.as_str()),
        Some("enabled" | "adaptive")
    );
    let effort = if constraint.is_some() && !explicit_thinking_enabled {
        // Still validate thinking.type even when constrained output disables thinking by default.
        let _ = resolve_anthropic_effort(alias, req.thinking.as_ref())?;
        ReasoningEffort::Off
    } else {
        resolve_anthropic_effort(alias, req.thinking.as_ref())?
    };
    let matcher_activate_after_thinking = constraint.is_some() && effort.thinking_enabled();

    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.max_tokens = req.max_tokens;
    params.stop_sequences.clone_from(&req.stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let tool_choice = parse_anthropic_tool_choice(req.tool_choice)?;
    let has_raw_images = req.messages.iter().any(|m| {
        matches!(
            m.content,
            AnthropicContent::Blocks(ref bs)
                if bs.iter().any(|b| matches!(b, AnthropicContentBlock::Image { .. }))
        )
    });

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE tokenization so burst traffic cannot
    // exhaust CPU/RAM behind the semaphore gate.
    let permit = state
        .concurrency
        .clone()
        .try_acquire_owned()
        .map_err(|_| ApiError::overloaded("server concurrency limit reached"))?;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard = RequestGuard::new(Arc::clone(&cancel), Arc::clone(&state.metrics), permit);

    let cache_drop = super::parse_cache_drop(req.cache.as_deref())?;
    let (actor, lease) = state.acquire_actor(keep_alive).await?;
    guard.attach_lease(lease);
    let tokenizer = state.tokenizer().await?;
    let matcher_activate_after = matcher_activate_after_thinking
        .then(|| tokenizer.token_id("</think>"))
        .flatten();

    let mut tools = convert_anthropic_tools(req.tools)?;
    let use_native_vision =
        has_raw_images && actor.info().supports_vision && req.state_id.is_none();
    let (
        prompt_ids,
        checkpoint_offsets,
        image_spans,
        prepared_images,
        matcher,
        starts_in_thinking,
        tool_schemas,
    ) = if use_native_vision {
        let (mut mm_messages, attachments) =
            convert_anthropic_messages_multimodal(req.system, req.messages)?;
        let mut plain_for_tc: Vec<ChatMessage> = mm_messages
            .iter()
            .map(tensa_qwen4::core::MultimodalChatMessage::to_plain_text_message)
            .collect();
        apply_tool_choice(&tool_choice, &mut tools, &mut plain_for_tc, false)?;
        if plain_for_tc.len() == mm_messages.len() + 1 {
            mm_messages.insert(0, plain_for_tc[0].clone().into());
        } else if !plain_for_tc.is_empty() && plain_for_tc[0].role == "system" {
            mm_messages[0] = plain_for_tc[0].clone().into();
        }
        let tool_schemas = extract_tool_param_types(&tools);
        let starts_in_thinking =
            effort.thinking_enabled() && !assistant_prefill_has_content(&plain_for_tc);
        let prep = super::multimodal::prepare_multimodal_prompt_and_guidance(
            &tokenizer,
            Some(&state.guidance),
            actor.info().vision_config.as_ref(),
            actor.info().image_token_id,
            mm_messages,
            attachments,
            tools,
            effort,
            true,
            constraint,
        )
        .await?;
        (
            prep.token_ids,
            prep.checkpoint_offsets,
            prep.image_spans,
            prep.images,
            prep.matcher,
            starts_in_thinking,
            tool_schemas,
        )
    } else {
        let mut chat_messages = convert_anthropic_messages(req.system, req.messages)?;
        apply_tool_choice(
            &tool_choice,
            &mut tools,
            &mut chat_messages,
            req.state_id.is_some(),
        )?;
        let tool_schemas = extract_tool_param_types(&tools);
        let starts_in_thinking =
            effort.thinking_enabled() && !assistant_prefill_has_content(&chat_messages);
        let (encoded, matcher) = prepare_prompt_and_guidance(
            &tokenizer,
            Some(&state.guidance),
            chat_messages,
            tools,
            effort,
            true,
            req.state_id.is_some(),
            constraint,
        )
        .await?;
        (
            encoded.token_ids,
            encoded.checkpoint_offsets,
            Vec::new(),
            Vec::new(),
            matcher,
            starts_in_thinking,
            tool_schemas,
        )
    };
    let input_tokens_est = prompt_ids.len();

    // P7 (`clade:REV-57`): reject requests whose prompt + max_tokens exceeds max_context_tokens.
    if input_tokens_est.saturating_add(params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({input_tokens_est}) + max_tokens ({}) exceeds max_context_tokens ({})",
            params.max_tokens, cfg.max_context_tokens
        )));
    }

    let (tx, rx) = mpsc::unbounded_channel();
    actor
        .send(ActorCommand::Generate(Box::new(GenerateCommand {
            prompt_ids,
            checkpoint_offsets,
            image_spans,
            images: prepared_images,
            base_state_id: req.state_id,
            save_state: req.save_state,
            cache_drop,
            requested_state_id: None,
            params,
            matcher,
            matcher_activate_after,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let msg_id = format!("msg_{}", Uuid::new_v4().simple());
    let model_name = req.model;

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_anthropic_sse(
            rx,
            guard,
            tokenizer,
            msg_id,
            model_name,
            input_tokens_est,
            starts_in_thinking,
            req.stop_sequences,
            tool_schemas,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let body = tokio::time::timeout(
            timeout_dur,
            collect_anthropic_json(
                rx,
                guard,
                tokenizer,
                msg_id,
                model_name,
                starts_in_thinking,
                req.stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(body).into_response())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
}

/// Maximum simultaneous MTP-burst tokens coalesced into a single Anthropic SSE pass.
const MAX_SSE_COALESCE_TOKENS: usize = 16;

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
fn build_anthropic_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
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
                return Some((
                    Ok(Event::default()
                        .event("message_start")
                        .data(payload.to_string())),
                    st,
                ));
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
                        st.pending.push_back(
                            Event::default().event("error").data(
                                json!({
                                    "type": "error",
                                    "error": {
                                        "type": "timeout_error",
                                        "message": "streaming generation request timed out"
                                    }
                                })
                                .to_string(),
                            ),
                        );
                        st.finished = true;
                        continue;
                    }
                }
            };

            match ev {
                TokenEvent::Token(first_id) => {
                    st.token_batch.clear();
                    st.token_batch.push(first_id);
                    while st.token_batch.len() < MAX_SSE_COALESCE_TOKENS {
                        match st.rx.try_recv() {
                            Ok(TokenEvent::Token(id)) => st.token_batch.push(id),
                            Ok(other) => {
                                st.deferred_terminal = Some(other);
                                break;
                            }
                            Err(_) => break,
                        }
                    }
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
                    st.pending.push_back(
                        Event::default()
                            .event("message_delta")
                            .data(delta_payload.to_string()),
                    );
                    st.pending.push_back(
                        Event::default()
                            .event("message_stop")
                            .data(r#"{"type":"message_stop"}"#),
                    );
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    st.pending.push_back(
                        Event::default().event("error").data(
                            json!({
                                "type": "error",
                                "error": { "type": api_err.kind, "message": api_err.message }
                            })
                            .to_string(),
                        ),
                    );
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
                pending.push_back(
                    Event::default().event("content_block_start").data(
                        json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {
                                "type": "tool_use",
                                "id": tool_id,
                                "name": tc.name,
                                "input": {}
                            }
                        })
                        .to_string(),
                    ),
                );
                pending.push_back(
                    Event::default().event("content_block_delta").data(
                        json!({
                            "type": "content_block_delta",
                            "index": i,
                            "delta": { "type": "input_json_delta", "partial_json": input_json }
                        })
                        .to_string(),
                    ),
                );
                pending.push_back(
                    Event::default()
                        .event("content_block_stop")
                        .data(format!(r#"{{"type":"content_block_stop","index":{i}}}"#)),
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn collect_anthropic_json(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    msg_id: String,
    model_name: String,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
) -> Result<Value, ApiError> {
    let has_stops = !stop_sequences.is_empty();
    let mut decoder = has_stops.then(|| IncrementalDecoder::new(tokenizer.clone()));
    let mut bulk_ids: Vec<u32> = if has_stops {
        Vec::new()
    } else {
        Vec::with_capacity(256)
    };
    let mut parser =
        StreamEventParser::new(starts_in_thinking, stop_sequences).with_tool_schemas(tool_schemas);
    let mut thinking = String::new();
    let mut text = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    let mut apply = |deltas: Vec<StreamDelta>| {
        for d in deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => text.push_str(&t),
                StreamDelta::ToolCall(tc) => tool_calls.push(tc),
            }
        }
    };

    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token(id) => {
                if let Some(ref mut dec) = decoder {
                    let s = dec
                        .push(id)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    let parsed = parser.push(&s);
                    apply(parsed.deltas);
                    if parsed.hit_stop_sequence {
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
                if let Some(ref mut dec) = decoder {
                    let tail = dec
                        .finish()
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    apply(parser.push(&tail).deltas);
                } else if !bulk_ids.is_empty() {
                    let full = tokenizer
                        .decode(&bulk_ids, false)
                        .map_err(|e| ApiError::internal(e.to_string()))?;
                    apply(parser.push(&full).deltas);
                }
                apply(parser.finish().deltas);

                let mut blocks = Vec::new();
                if !thinking.is_empty() {
                    blocks.push(json!({
                        "type": "thinking",
                        "thinking": thinking,
                        "signature": "qwen4_rs_local",
                    }));
                }
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for tc in &tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id.replace("call_", "toolu_"),
                        "name": tc.name,
                        "input": tc.arguments,
                    }));
                }
                let matched_stop = parser.matched_stop_sequence();
                let finish = if matched_stop.is_some() {
                    FinishReason::StopSequence
                } else if !tool_calls.is_empty() {
                    FinishReason::ToolCalls
                } else {
                    stats.finish_reason
                };
                let mut resp = json!({
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": blocks,
                    "stop_reason": finish.as_anthropic_str(),
                    "stop_sequence": matched_stop,
                    "usage": {
                        "input_tokens": stats.prompt_tokens,
                        "output_tokens": stats.generated_tokens,
                        "cache_read_input_tokens": stats.cached_prefix_tokens,
                    }
                });
                if let Some(ref sid) = saved_state_id
                    && let Some(obj) = resp.as_object_mut()
                {
                    obj.insert("state_id".to_owned(), json!(sid.as_str()));
                }
                return Ok(resp);
            }
            TokenEvent::Error(err) => return Err(ApiError::from(err)),
        }
    }

    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

fn resolve_anthropic_effort(
    alias: &tensa_qwen4::core::VirtualModelAlias,
    thinking: Option<&AnthropicThinkingConfig>,
) -> Result<ReasoningEffort, ApiError> {
    let Some(cfg) = thinking else {
        return Ok(alias.reasoning_effort);
    };
    let resolved = match cfg.kind.as_str() {
        "disabled" => ReasoningEffort::Off,
        "enabled" | "adaptive" => match cfg.budget_tokens {
            Some(b) if b <= 2048 => ReasoningEffort::Low,
            Some(b) if b <= 8192 => ReasoningEffort::High,
            Some(_) => ReasoningEffort::Xhigh,
            None => {
                if alias.reasoning_effort == ReasoningEffort::Off {
                    ReasoningEffort::High
                } else {
                    alias.reasoning_effort
                }
            }
        },
        other => {
            return Err(ApiError::bad_request(format!(
                "unsupported thinking.type `{other}` (expected `enabled`, `disabled`, or \
                 `adaptive`)"
            )));
        }
    };
    if alias.allow_effort_override {
        Ok(resolved)
    } else {
        Ok(alias.reasoning_effort)
    }
}

fn convert_anthropic_tools(raw: Vec<AnthropicTool>) -> Result<Vec<ToolDefinition>, ApiError> {
    if raw.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }
    Ok(raw
        .into_iter()
        .map(|t| {
            let params = if t.input_schema.is_object() {
                t.input_schema
            } else {
                json!({ "type": "object", "properties": {} })
            };
            ToolDefinition {
                kind: "function".to_owned(),
                function: json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": params,
                }),
            }
        })
        .collect())
}

fn parse_anthropic_tool_choice(
    choice: Option<AnthropicToolChoice>,
) -> Result<ResolvedToolChoice, ApiError> {
    let Some(c) = choice else {
        return Ok(ResolvedToolChoice::Auto);
    };
    match c.kind.as_str() {
        "auto" => Ok(ResolvedToolChoice::Auto),
        "none" => Ok(ResolvedToolChoice::None),
        "any" => Ok(ResolvedToolChoice::Required),
        "tool" => {
            let name = c
                .name
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ApiError::bad_request("tool_choice.name is required for `tool`"))?;
            Ok(ResolvedToolChoice::Named(name))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported tool_choice.type `{other}` (expected `auto`, `any`, `none`, or `tool`)"
        ))),
    }
}

fn parse_anthropic_output_config(
    cfg: Option<AnthropicOutputConfig>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(fmt) = cfg.and_then(|c| c.format) else {
        return Ok(None);
    };
    match fmt.kind.as_str() {
        "json_schema" => {
            let schema = fmt.schema.ok_or_else(|| {
                ApiError::bad_request("output_config.format.schema is required for `json_schema`")
            })?;
            Ok(Some(ResponseConstraint::JsonSchema {
                name: "anthropic_output".to_owned(),
                schema,
            }))
        }
        "text" => Ok(None),
        other => Err(ApiError::bad_request(format!(
            "unsupported output_config.format.type `{other}`"
        ))),
    }
}

fn convert_anthropic_messages(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(messages.len().saturating_add(1));
    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(bs) => bs
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: sys_text,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
    }

    for msg in messages {
        let normalized_role = match msg.role.as_str() {
            "user" | "assistant" => msg.role,
            // Newer Claude Code builds occasionally emit inline `system`/`developer` messages
            // inside the Anthropic `messages` array; accept them cleanly while still rejecting
            // arbitrary hostile role strings.
            "system" | "developer" => "system".to_owned(),
            other => {
                return Err(ApiError::bad_request(format!(
                    "unsupported message role `{other}` (Anthropic Messages accepts `user`, \
                     `assistant`, `system`, or `developer`)"
                )));
            }
        };
        match msg.content {
            AnthropicContent::Text(s) => {
                out.push(ChatMessage {
                    role: normalized_role,
                    content: s,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
            AnthropicContent::Blocks(blocks) => {
                if blocks.len() > MAX_CONTENT_PARTS {
                    return Err(ApiError::bad_request(format!(
                        "message content blocks length must be <= {MAX_CONTENT_PARTS}"
                    )));
                }
                // H6 (`clade:REV-57`): preserve exact content-block order so `tool_result` blocks
                // stay immediately adjacent to the preceding assistant `tool_calls` instead of
                // being pushed behind interleaved text blocks.
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                let role = normalized_role;

                let flush_segment =
                    |out: &mut Vec<ChatMessage>,
                     role: &str,
                     text: &mut String,
                     thinking: &mut String,
                     tool_calls: &mut Vec<ChatToolCallMessage>| {
                        if !text.is_empty() || !thinking.is_empty() || !tool_calls.is_empty() {
                            out.push(ChatMessage {
                                role: role.to_owned(),
                                content: std::mem::take(text),
                                reasoning_content: (!thinking.is_empty())
                                    .then(|| std::mem::take(thinking)),
                                tool_calls: std::mem::take(tool_calls),
                                tool_call_id: None,
                            });
                        }
                    };

                let mut after_placeholder = false;
                for b in blocks {
                    match b {
                        AnthropicContentBlock::Text { text: t } => {
                            crate::qwen4::routes::push_text_part(
                                &mut text,
                                &mut after_placeholder,
                                &t,
                            );
                        }
                        AnthropicContentBlock::Thinking { thinking: th } => thinking.push_str(&th),
                        AnthropicContentBlock::RedactedThinking {} => {}
                        AnthropicContentBlock::ToolUse { id, name, input } => {
                            let arguments = if input.is_object() { input } else { json!({}) };
                            tool_calls.push(ChatToolCallMessage {
                                id: Some(id),
                                function: ChatToolFunction { name, arguments },
                            });
                        }
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            flush_segment(
                                &mut out,
                                &role,
                                &mut text,
                                &mut thinking,
                                &mut tool_calls,
                            );
                            after_placeholder = false;
                            let mut tr_text = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s,
                                Some(AnthropicToolResultContent::Blocks(bs)) => {
                                    let mut buf = String::new();
                                    let mut tr_after = false;
                                    for blk in bs {
                                        match blk.kind.as_str() {
                                            "image" => {
                                                crate::qwen4::routes::push_multimodal_placeholder(
                                                    &mut buf,
                                                    &mut tr_after,
                                                    "[image omitted]",
                                                );
                                            }
                                            "document" => {
                                                crate::qwen4::routes::push_multimodal_placeholder(
                                                    &mut buf,
                                                    &mut tr_after,
                                                    "[document omitted]",
                                                );
                                            }
                                            _ => {
                                                crate::qwen4::routes::push_text_part(
                                                    &mut buf,
                                                    &mut tr_after,
                                                    &blk.text,
                                                );
                                            }
                                        }
                                    }
                                    buf
                                }
                            };
                            if is_error && !tr_text.starts_with("[Tool Error]") {
                                tr_text = format!("[Tool Error]\n{tr_text}");
                            }
                            out.push(ChatMessage {
                                role: "tool".to_owned(),
                                content: tr_text,
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: Some(tool_use_id),
                            });
                        }
                        AnthropicContentBlock::Image { .. } => {
                            crate::qwen4::routes::push_multimodal_placeholder(
                                &mut text,
                                &mut after_placeholder,
                                "[image omitted]",
                            );
                        }
                        AnthropicContentBlock::Document {} => {
                            crate::qwen4::routes::push_multimodal_placeholder(
                                &mut text,
                                &mut after_placeholder,
                                "[document omitted]",
                            );
                        }
                        AnthropicContentBlock::Unsupported => {
                            crate::qwen4::routes::push_multimodal_placeholder(
                                &mut text,
                                &mut after_placeholder,
                                "[attachment omitted]",
                            );
                        }
                    }
                }

                flush_segment(&mut out, &role, &mut text, &mut thinking, &mut tool_calls);
            }
        }
    }

    Ok(out)
}

fn convert_anthropic_messages_multimodal(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Result<
    (
        Vec<tensa_qwen4::core::MultimodalChatMessage>,
        Vec<tensa_qwen4::core::ImageAttachment>,
    ),
    ApiError,
> {
    use tensa_qwen4::core::{MultimodalChatMessage, MultimodalPart};
    let mut out = Vec::new();
    let mut attachments = Vec::new();

    if let Some(sys) = system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(bs) => bs
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n"),
        };
        if !sys_text.is_empty() {
            out.push(MultimodalChatMessage {
                role: "system".to_owned(),
                parts: vec![MultimodalPart::Text { text: sys_text }],
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
    }

    for msg in messages {
        let normalized_role = match msg.role.as_str() {
            "user" | "assistant" => msg.role,
            "system" | "developer" => "system".to_owned(),
            other => {
                return Err(ApiError::bad_request(format!(
                    "unsupported message role `{other}` (Anthropic Messages accepts `user`, \
                     `assistant`, `system`, or `developer`)"
                )));
            }
        };
        match msg.content {
            AnthropicContent::Text(s) => {
                out.push(MultimodalChatMessage {
                    role: normalized_role,
                    parts: if s.is_empty() {
                        Vec::new()
                    } else {
                        vec![MultimodalPart::Text { text: s }]
                    },
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                });
            }
            AnthropicContent::Blocks(blocks) => {
                if blocks.len() > MAX_CONTENT_PARTS {
                    return Err(ApiError::bad_request(format!(
                        "message content blocks length must be <= {MAX_CONTENT_PARTS}"
                    )));
                }
                let mut parts = Vec::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
                let role = normalized_role;

                let flush_segment =
                    |out: &mut Vec<MultimodalChatMessage>,
                     role: &str,
                     parts: &mut Vec<MultimodalPart>,
                     thinking: &mut String,
                     tool_calls: &mut Vec<ChatToolCallMessage>| {
                        if !parts.is_empty() || !thinking.is_empty() || !tool_calls.is_empty() {
                            out.push(MultimodalChatMessage {
                                role: role.to_owned(),
                                parts: std::mem::take(parts),
                                reasoning_content: (!thinking.is_empty())
                                    .then(|| std::mem::take(thinking)),
                                tool_calls: std::mem::take(tool_calls),
                                tool_call_id: None,
                            });
                        }
                    };

                for b in blocks {
                    match b {
                        AnthropicContentBlock::Text { text: t } => {
                            if !t.is_empty() {
                                parts.push(MultimodalPart::Text { text: t });
                            }
                        }
                        AnthropicContentBlock::Thinking { thinking: th } => thinking.push_str(&th),
                        AnthropicContentBlock::RedactedThinking {} => {}
                        AnthropicContentBlock::ToolUse { id, name, input } => {
                            let arguments = if input.is_object() { input } else { json!({}) };
                            tool_calls.push(ChatToolCallMessage {
                                id: Some(id),
                                function: ChatToolFunction { name, arguments },
                            });
                        }
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            flush_segment(
                                &mut out,
                                &role,
                                &mut parts,
                                &mut thinking,
                                &mut tool_calls,
                            );
                            let mut tr_text = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s,
                                Some(AnthropicToolResultContent::Blocks(bs)) => {
                                    let mut buf = String::new();
                                    let mut tr_after = false;
                                    for blk in bs {
                                        match blk.kind.as_str() {
                                            "image" => {
                                                crate::qwen4::routes::push_multimodal_placeholder(
                                                    &mut buf,
                                                    &mut tr_after,
                                                    "[image omitted]",
                                                );
                                            }
                                            "document" => {
                                                crate::qwen4::routes::push_multimodal_placeholder(
                                                    &mut buf,
                                                    &mut tr_after,
                                                    "[document omitted]",
                                                );
                                            }
                                            _ => {
                                                crate::qwen4::routes::push_text_part(
                                                    &mut buf,
                                                    &mut tr_after,
                                                    &blk.text,
                                                );
                                            }
                                        }
                                    }
                                    buf
                                }
                            };
                            if is_error && !tr_text.starts_with("[Tool Error]") {
                                tr_text = format!("[Tool Error]\n{tr_text}");
                            }
                            out.push(MultimodalChatMessage {
                                role: "tool".to_owned(),
                                parts: if tr_text.is_empty() {
                                    Vec::new()
                                } else {
                                    vec![MultimodalPart::Text { text: tr_text }]
                                },
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: Some(tool_use_id),
                            });
                        }
                        AnthropicContentBlock::Image { source } => {
                            let src = source.ok_or_else(|| {
                                ApiError::bad_request("Anthropic image block requires `source`")
                            })?;
                            if src.kind != "base64" {
                                return Err(ApiError::bad_request(format!(
                                    "unsupported Anthropic image source.type `{}` (expected \
                                     `base64`)",
                                    src.kind
                                )));
                            }
                            let att = super::multimodal::validate_anthropic_base64_image(
                                &src.media_type,
                                &src.data,
                            )?;
                            attachments.push(att);
                            parts.push(MultimodalPart::Image);
                        }
                        AnthropicContentBlock::Document {} => {
                            parts.push(MultimodalPart::Text {
                                text: "[document omitted]\n".to_owned(),
                            });
                        }
                        AnthropicContentBlock::Unsupported => {
                            parts.push(MultimodalPart::Text {
                                text: "[attachment omitted]\n".to_owned(),
                            });
                        }
                    }
                }
                flush_segment(&mut out, &role, &mut parts, &mut thinking, &mut tool_calls);
            }
        }
    }

    Ok((out, attachments))
}
