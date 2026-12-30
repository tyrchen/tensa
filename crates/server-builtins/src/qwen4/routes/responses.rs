//! OpenAI Responses API (`POST /v1/responses`) compatible with Codex CLI, OpenAI Agents SDK,
//! and `openai` Python/TypeScript SDKs (streaming SSE + non-streaming JSON).
//!
//! Supports `input` (string or structured message / `function_call` / `function_call_output`
//! items), `instructions`, flat and nested function `tools`, `tool_choice`, `reasoning.effort`,
//! `text.format` (`json_object` / `json_schema` / `regex` / `lark` via `llguidance` MTP), and
//! zero-copy `previous_response_id` continuation backed directly by the resident `StatePool`.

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
use serde::Deserialize;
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
        prepare_prompt_and_guidance, unix_timestamp, validate_and_normalize_openai_role,
    },
};

const MAX_SSE_COALESCE_TOKENS: usize = 16;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInput {
    Text(String),
    Items(Vec<ResponsesInputItem>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesContent {
    Text(String),
    Parts(Vec<ResponsesContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesImageUrlSpec {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct ResponsesContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<ResponsesImageUrlSpec>,
    #[serde(default)]
    detail: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponsesInputItem {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: Option<ResponsesContent>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<Value>,
    #[serde(default)]
    output: Option<ResponsesContent>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTool {
    #[serde(rename = "type", default = "default_function_kind")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
    #[serde(default)]
    function: Option<Value>,
    /// Nested tools inside OpenAI Responses API `namespace` tool groups (used by Codex CLI).
    #[serde(default)]
    tools: Vec<ResponsesTool>,
}

fn default_function_kind() -> String {
    "function".to_owned()
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesToolChoice {
    Mode(String),
    Named(ResponsesNamedToolChoice),
}

#[derive(Debug, Deserialize)]
struct ResponsesNamedToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    function: Option<ResponsesNamedFunction>,
}

#[derive(Debug, Deserialize)]
struct ResponsesNamedFunction {
    name: String,
}

#[derive(Debug, Deserialize)]
struct ResponsesReasoning {
    #[serde(default)]
    effort: Option<ReasoningEffort>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextConfig {
    #[serde(default)]
    format: Option<ResponsesTextFormat>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    schema: Option<Value>,
    #[serde(default)]
    json_schema: Option<ResponsesNestedSchema>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponsesNestedSchema {
    #[serde(default)]
    name: String,
    schema: Value,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesStopSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct CreateResponseRequest {
    model: String,
    input: ResponsesInput,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Vec<ResponsesTool>,
    #[serde(default)]
    tool_choice: Option<ResponsesToolChoice>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    text: Option<ResponsesTextConfig>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<ResponsesStopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    /// When `true` (default, matching OpenAI Responses API spec), persists the post-generation
    /// hybrid GPU state under this response's `resp_*` ID so a follow-up request can pass
    /// `previous_response_id` with zero repeat prefill.
    #[serde(default = "default_true")]
    store: bool,
    /// Continue directly from a prior stored response (`resp_*`) or `/v1/state/*` handle.
    #[serde(default)]
    previous_response_id: Option<StateId>,
    /// Private extension alias for `previous_response_id`.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension alias for `store`.
    #[serde(default)]
    save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

/// `POST /v1/responses` handler (OpenAI Responses API SSE + JSON).
pub(crate) async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateResponseRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let constraint = parse_text_format(req.text.and_then(|t| t.format))?;
    let requested_effort = req.reasoning.and_then(|r| r.effort);
    let explicit_thinking = matches!(requested_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking {
        ReasoningEffort::Off
    } else if alias.allow_effort_override {
        requested_effort.unwrap_or(alias.reasoning_effort)
    } else {
        alias.reasoning_effort
    };
    let matcher_activate_after_thinking = constraint.is_some() && effort.thinking_enabled();

    let stop_sequences = match req.stop {
        Some(ResponsesStopSpec::Single(s)) => vec![s],
        Some(ResponsesStopSpec::Multiple(v)) => v,
        None => Vec::new(),
    };
    let mut params = SamplingParams::default();
    params.temperature = req.temperature.unwrap_or(alias.default_temperature);
    params.top_p = req.top_p.unwrap_or(alias.default_top_p);
    params.top_k = req.top_k.unwrap_or(0);
    params.min_p = req.min_p.unwrap_or(0.0);
    params.repetition_penalty = req.repetition_penalty.unwrap_or(1.0);
    params.presence_penalty = req.presence_penalty.unwrap_or(0.0);
    params.frequency_penalty = req.frequency_penalty.unwrap_or(0.0);
    params.seed = req.seed;
    params.max_tokens = req.max_output_tokens.unwrap_or(alias.default_max_tokens);
    params.stop_sequences.clone_from(&stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let base_state_id = req.previous_response_id.clone().or(req.state_id);
    let is_continuation = base_state_id.is_some();

    let mut tools = convert_responses_tools(req.tools)?;
    let tool_choice = parse_responses_tool_choice(req.tool_choice)?;
    let has_raw_images = matches!(
        req.input,
        ResponsesInput::Items(ref items)
            if items.iter().any(|it| matches!(
                it.content,
                Some(ResponsesContent::Parts(ref parts))
                    if parts.iter().any(|p| matches!(p.kind.as_str(), "input_image" | "image_url" | "image"))
            ))
    );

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

    let use_native_vision = has_raw_images && actor.info().supports_vision && !is_continuation;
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
            convert_responses_input_multimodal(req.instructions, req.input)?;
        if mm_messages.is_empty() || mm_messages.len() > MAX_CHAT_MESSAGES {
            return Err(ApiError::bad_request(format!(
                "input must resolve to 1..={MAX_CHAT_MESSAGES} messages"
            )));
        }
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
        let mut chat_messages =
            convert_responses_input(req.instructions, req.input, is_continuation)?;
        if chat_messages.is_empty() || chat_messages.len() > MAX_CHAT_MESSAGES {
            return Err(ApiError::bad_request(format!(
                "input must resolve to 1..={MAX_CHAT_MESSAGES} messages"
            )));
        }
        apply_tool_choice(
            &tool_choice,
            &mut tools,
            &mut chat_messages,
            is_continuation,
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
            is_continuation,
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

    if prompt_ids.len().saturating_add(params.max_tokens) > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + max_output_tokens ({}) exceeds max_context_tokens ({})",
            prompt_ids.len(),
            params.max_tokens,
            cfg.max_context_tokens
        )));
    }

    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let should_save = req.store || req.save_state;
    let requested_state_id = if should_save {
        StateId::parse(response_id.clone()).ok()
    } else {
        None
    };

    let (tx, rx) = mpsc::unbounded_channel();
    actor
        .send(ActorCommand::Generate(Box::new(GenerateCommand {
            prompt_ids,
            checkpoint_offsets,
            image_spans,
            images: prepared_images,
            base_state_id,
            save_state: should_save,
            cache_drop,
            requested_state_id,
            params,
            matcher,
            matcher_activate_after,
            cancel,
            tx,
        })))
        .await
        .map_err(ApiError::internal)?;

    let created_at = unix_timestamp();
    let model_name = req.model;
    let previous_response_id = req.previous_response_id.map(|id| id.as_str().to_owned());

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_responses_sse(
            rx,
            guard,
            tokenizer,
            response_id,
            created_at,
            model_name,
            previous_response_id,
            starts_in_thinking,
            stop_sequences,
            tool_schemas,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let body = tokio::time::timeout(
            timeout_dur,
            collect_responses_json(
                rx,
                guard,
                tokenizer,
                response_id,
                created_at,
                model_name,
                previous_response_id,
                starts_in_thinking,
                stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        Ok(Json(body).into_response())
    }
}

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
fn build_responses_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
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
                let skeleton = build_response_envelope(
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
                        let failed = build_response_envelope(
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
                        let failed = build_response_envelope(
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
                    let usage = json!({
                        "input_tokens": stats.prompt_tokens,
                        "input_tokens_details": {
                            "cached_tokens": stats.cached_prefix_tokens,
                        },
                        "output_tokens": stats.generated_tokens,
                        "output_tokens_details": {
                            "reasoning_tokens": 0,
                        },
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    });
                    let final_resp = build_response_envelope(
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
                    let failed = build_response_envelope(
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
                    let item_id = format!("rs_{}", Uuid::new_v4().simple());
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
                    let item_id = format!("msg_{}", Uuid::new_v4().simple());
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
                let item_id = format!("fc_{}", Uuid::new_v4().simple());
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
async fn collect_responses_json(
    mut rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    response_id: String,
    created_at: u64,
    model_name: String,
    previous_response_id: Option<String>,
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
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    let mut apply = |deltas: Vec<StreamDelta>| {
        for d in deltas {
            match d {
                StreamDelta::Thinking(t) => thinking.push_str(&t),
                StreamDelta::Text(t) => content.push_str(&t),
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

                let mut output_items = Vec::new();
                if !thinking.is_empty() {
                    output_items.push(json!({
                        "id": format!("rs_{}", Uuid::new_v4().simple()),
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [{ "type": "summary_text", "text": thinking }],
                        "content": [{ "type": "reasoning_text", "text": thinking }],
                    }));
                }
                if !content.is_empty() || tool_calls.is_empty() {
                    output_items.push(json!({
                        "id": format!("msg_{}", Uuid::new_v4().simple()),
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": content,
                            "annotations": [],
                        }],
                    }));
                }
                for tc in &tool_calls {
                    let args_str =
                        serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                    output_items.push(json!({
                        "id": format!("fc_{}", Uuid::new_v4().simple()),
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": args_str,
                    }));
                }

                let finish = if parser.matched_stop_sequence().is_some() {
                    FinishReason::StopSequence
                } else if !tool_calls.is_empty() {
                    FinishReason::ToolCalls
                } else {
                    stats.finish_reason
                };
                let (status_str, incomplete_reason) = match finish {
                    FinishReason::Length => ("incomplete", Some("max_output_tokens")),
                    _ => ("completed", None),
                };
                let usage = json!({
                    "input_tokens": stats.prompt_tokens,
                    "input_tokens_details": {
                        "cached_tokens": stats.cached_prefix_tokens,
                    },
                    "output_tokens": stats.generated_tokens,
                    "output_tokens_details": {
                        "reasoning_tokens": 0,
                    },
                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                });
                let resp = build_response_envelope(
                    &response_id,
                    created_at,
                    &model_name,
                    status_str,
                    incomplete_reason,
                    previous_response_id.as_deref(),
                    &output_items,
                    &content,
                    Some(usage),
                    saved_state_id.as_ref().map(StateId::as_str),
                    None,
                );
                return Ok(resp);
            }
            TokenEvent::Error(err) => return Err(ApiError::from(err)),
        }
    }

    Err(ApiError::internal(
        "inference stream terminated unexpectedly",
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_response_envelope(
    id: &str,
    created_at: u64,
    model: &str,
    status: &str,
    incomplete_reason: Option<&str>,
    previous_response_id: Option<&str>,
    output: &[Value],
    output_text: &str,
    usage: Option<Value>,
    saved_state_id: Option<&str>,
    error: Option<Value>,
) -> Value {
    let mut obj = json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_reason.map(|r| json!({ "reason": r })),
        "model": model,
        "output": output,
        "output_text": output_text,
        "previous_response_id": previous_response_id,
    });
    if let Some(u) = usage
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("usage".to_owned(), u);
    }
    if let Some(sid) = saved_state_id
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("state_id".to_owned(), json!(sid));
    }
    obj
}

fn extract_responses_content(content: Option<ResponsesContent>) -> Result<String, ApiError> {
    match content {
        None => Ok(String::new()),
        Some(ResponsesContent::Text(s)) => Ok(s),
        Some(ResponsesContent::Parts(parts)) => {
            if parts.len() > MAX_CONTENT_PARTS {
                return Err(ApiError::bad_request(format!(
                    "content parts length must be <= {MAX_CONTENT_PARTS}"
                )));
            }
            let mut out = String::new();
            let mut after_placeholder = false;
            for p in parts {
                match p.kind.as_str() {
                    "text" | "input_text" | "output_text" | "summary_text" | "reasoning_text" => {
                        if let Some(t) = p.text {
                            crate::qwen4::routes::push_text_part(
                                &mut out,
                                &mut after_placeholder,
                                &t,
                            );
                        }
                    }
                    "input_image" | "image_url" | "image" => {
                        crate::qwen4::routes::push_multimodal_placeholder(
                            &mut out,
                            &mut after_placeholder,
                            "[image omitted]",
                        );
                    }
                    "input_audio" => {
                        crate::qwen4::routes::push_multimodal_placeholder(
                            &mut out,
                            &mut after_placeholder,
                            "[audio omitted]",
                        );
                    }
                    "input_file" | "file" | "document" => {
                        crate::qwen4::routes::push_multimodal_placeholder(
                            &mut out,
                            &mut after_placeholder,
                            "[file omitted]",
                        );
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
    }
}

fn convert_responses_input_multimodal(
    instructions: Option<String>,
    input: ResponsesInput,
) -> Result<
    (
        Vec<tensa_qwen4::core::MultimodalChatMessage>,
        Vec<tensa_qwen4::core::ImageAttachment>,
    ),
    ApiError,
> {
    use tensa_qwen4::core::{ImageDetail, MultimodalChatMessage, MultimodalPart};
    let mut out = Vec::new();
    let mut attachments = Vec::new();
    if let Some(inst) = instructions
        && !inst.is_empty()
    {
        out.push(MultimodalChatMessage {
            role: "system".to_owned(),
            parts: vec![MultimodalPart::Text { text: inst }],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }

    match input {
        ResponsesInput::Text(s) => {
            if s.is_empty() {
                return Err(ApiError::bad_request("input string must be non-empty"));
            }
            out.push(MultimodalChatMessage {
                role: "user".to_owned(),
                parts: vec![MultimodalPart::Text { text: s }],
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
        ResponsesInput::Items(items) => {
            if items.len() > MAX_CHAT_MESSAGES {
                return Err(ApiError::bad_request(format!(
                    "input items length must be <= {MAX_CHAT_MESSAGES}"
                )));
            }
            for item in items {
                let kind = item.kind.as_deref().unwrap_or("message");
                match kind {
                    "message" => {
                        let raw_role = item.role.as_deref().unwrap_or("user");
                        let role = validate_and_normalize_openai_role(raw_role)?;
                        let mut parts = Vec::new();
                        match item.content {
                            None => {}
                            Some(ResponsesContent::Text(s)) => {
                                if !s.is_empty() {
                                    parts.push(MultimodalPart::Text { text: s });
                                }
                            }
                            Some(ResponsesContent::Parts(raw_parts)) => {
                                if raw_parts.len() > MAX_CONTENT_PARTS {
                                    return Err(ApiError::bad_request(format!(
                                        "content parts length must be <= {MAX_CONTENT_PARTS}"
                                    )));
                                }
                                for p in raw_parts {
                                    match p.kind.as_str() {
                                        "text" | "input_text" | "output_text" | "summary_text"
                                        | "reasoning_text" => {
                                            if let Some(t) = p.text
                                                && !t.is_empty()
                                            {
                                                parts.push(MultimodalPart::Text { text: t });
                                            }
                                        }
                                        "input_image" | "image_url" | "image" => {
                                            let spec = p.image_url.ok_or_else(|| {
                                                ApiError::bad_request(
                                                    "input_image content part requires `image_url`",
                                                )
                                            })?;
                                            let (url, detail_str) = match spec {
                                                ResponsesImageUrlSpec::Url(u) => (u, p.detail),
                                                ResponsesImageUrlSpec::Object { url, detail } => {
                                                    (url, detail.or(p.detail))
                                                }
                                            };
                                            let detail = match detail_str {
                                                Some(ref s) => {
                                                    s.parse::<ImageDetail>().map_err(|e| {
                                                        ApiError::bad_request(e.to_string())
                                                    })?
                                                }
                                                None => ImageDetail::Auto,
                                            };
                                            let att =
                                                super::multimodal::validate_image_url_or_data(
                                                    &url, detail,
                                                )?;
                                            attachments.push(att);
                                            parts.push(MultimodalPart::Image);
                                        }
                                        "input_audio" => {
                                            parts.push(MultimodalPart::Text {
                                                text: "[audio omitted]\n".to_owned(),
                                            });
                                        }
                                        "input_file" | "file" | "document" => {
                                            parts.push(MultimodalPart::Text {
                                                text: "[file omitted]\n".to_owned(),
                                            });
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        out.push(MultimodalChatMessage {
                            role,
                            parts,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        });
                    }
                    "function_call" => {
                        let name = item.name.filter(|n| !n.is_empty()).ok_or_else(|| {
                            ApiError::bad_request("function_call item requires `name`")
                        })?;
                        let arguments = match item.arguments {
                            Some(Value::String(s)) => {
                                serde_json::from_str(&s).unwrap_or_else(|_| json!({}))
                            }
                            Some(Value::Object(map)) => Value::Object(map),
                            _ => json!({}),
                        };
                        let tc = ChatToolCallMessage {
                            id: item.call_id,
                            function: ChatToolFunction { name, arguments },
                        };
                        if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                            last.tool_calls.push(tc);
                        } else {
                            out.push(MultimodalChatMessage {
                                role: "assistant".to_owned(),
                                parts: Vec::new(),
                                reasoning_content: None,
                                tool_calls: vec![tc],
                                tool_call_id: None,
                            });
                        }
                    }
                    "function_call_output" => {
                        let text = extract_responses_content(item.output)?;
                        out.push(MultimodalChatMessage {
                            role: "tool".to_owned(),
                            parts: if text.is_empty() {
                                Vec::new()
                            } else {
                                vec![MultimodalPart::Text { text }]
                            },
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: item.call_id,
                        });
                    }
                    _ => {}
                }
            }
        }
    }
    Ok((out, attachments))
}

fn convert_responses_input(
    instructions: Option<String>,
    input: ResponsesInput,
    is_continuation: bool,
) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::new();
    if !is_continuation
        && let Some(inst) = instructions
        && !inst.is_empty()
    {
        out.push(ChatMessage {
            role: "system".to_owned(),
            content: inst,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }

    match input {
        ResponsesInput::Text(s) => {
            if s.is_empty() {
                return Err(ApiError::bad_request("input string must be non-empty"));
            }
            out.push(ChatMessage {
                role: "user".to_owned(),
                content: s,
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            });
        }
        ResponsesInput::Items(items) => {
            if items.len() > MAX_CHAT_MESSAGES {
                return Err(ApiError::bad_request(format!(
                    "input items length must be <= {MAX_CHAT_MESSAGES}"
                )));
            }
            for item in items {
                let kind = item.kind.as_deref().unwrap_or("message");
                match kind {
                    "message" => {
                        let raw_role = item.role.as_deref().unwrap_or("user");
                        let role = validate_and_normalize_openai_role(raw_role)?;
                        let text = extract_responses_content(item.content)?;
                        out.push(ChatMessage {
                            role,
                            content: text,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        });
                    }
                    "function_call" => {
                        let name = item.name.filter(|n| !n.is_empty()).ok_or_else(|| {
                            ApiError::bad_request("function_call item requires `name`")
                        })?;
                        let arguments = match item.arguments {
                            Some(Value::String(s)) => {
                                serde_json::from_str(&s).unwrap_or_else(|_| json!({}))
                            }
                            Some(Value::Object(map)) => Value::Object(map),
                            _ => json!({}),
                        };
                        let tc = ChatToolCallMessage {
                            id: item.call_id,
                            function: ChatToolFunction { name, arguments },
                        };
                        if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                            last.tool_calls.push(tc);
                        } else {
                            out.push(ChatMessage {
                                role: "assistant".to_owned(),
                                content: String::new(),
                                reasoning_content: None,
                                tool_calls: vec![tc],
                                tool_call_id: None,
                            });
                        }
                    }
                    "function_call_output" => {
                        let call_id = item.call_id.filter(|c| !c.is_empty()).ok_or_else(|| {
                            ApiError::bad_request("function_call_output item requires `call_id`")
                        })?;
                        let text = extract_responses_content(item.output)?;
                        out.push(ChatMessage {
                            role: "tool".to_owned(),
                            content: text,
                            reasoning_content: None,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(call_id),
                        });
                    }
                    "reasoning" => {
                        // Prior reasoning summaries are optional; skip gracefully on replay.
                    }
                    other => {
                        return Err(ApiError::bad_request(format!(
                            "unsupported input item type `{other}`"
                        )));
                    }
                }
            }
        }
    }

    Ok(out)
}

fn push_responses_tool(t: ResponsesTool, out: &mut Vec<ToolDefinition>) -> Result<(), ApiError> {
    if out.len() >= MAX_TOOLS {
        return Ok(());
    }
    match t.kind.as_str() {
        "function" => {
            let func_obj = if let Some(nested) = t.function {
                nested
            } else {
                let name = t
                    .name
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| ApiError::bad_request("function tool requires `name`"))?;
                json!({
                    "name": name,
                    "description": t.description.unwrap_or_default(),
                    "parameters": t.parameters.unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                })
            };
            out.push(ToolDefinition {
                kind: "function".to_owned(),
                function: func_obj,
            });
            Ok(())
        }
        "namespace" => {
            for child in t.tools {
                push_responses_tool(child, out)?;
                if out.len() >= MAX_TOOLS {
                    tracing::debug!(
                        max_tools = MAX_TOOLS,
                        "truncated nested namespace tools at MAX_TOOLS"
                    );
                    break;
                }
            }
            Ok(())
        }
        "web_search"
        | "web_search_preview"
        | "web_search_preview_2025_03_11"
        | "file_search"
        | "code_interpreter"
        | "computer_use_preview"
        | "mcp"
        | "custom" => {
            tracing::debug!(
                tool_type = %t.kind,
                "ignoring hosted/non-local OpenAI Responses tool type"
            );
            Ok(())
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported tool type `{other}` (only `function` and `namespace` tools are supported \
             locally)"
        ))),
    }
}

fn convert_responses_tools(raw: Vec<ResponsesTool>) -> Result<Vec<ToolDefinition>, ApiError> {
    if raw.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }
    let mut out = Vec::with_capacity(raw.len());
    for t in raw {
        push_responses_tool(t, &mut out)?;
    }
    Ok(out)
}

fn parse_responses_tool_choice(
    choice: Option<ResponsesToolChoice>,
) -> Result<ResolvedToolChoice, ApiError> {
    let Some(c) = choice else {
        return Ok(ResolvedToolChoice::Auto);
    };
    match c {
        ResponsesToolChoice::Mode(mode) => match mode.as_str() {
            "auto" => Ok(ResolvedToolChoice::Auto),
            "none" => Ok(ResolvedToolChoice::None),
            "required" => Ok(ResolvedToolChoice::Required),
            other => Err(ApiError::bad_request(format!(
                "unsupported tool_choice `{other}`"
            ))),
        },
        ResponsesToolChoice::Named(named) => {
            if named.kind != "function" {
                return Err(ApiError::bad_request(format!(
                    "unsupported tool_choice.type `{}`",
                    named.kind
                )));
            }
            let name = named
                .name
                .or_else(|| named.function.map(|f| f.name))
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ApiError::bad_request("tool_choice requires function `name`"))?;
            Ok(ResolvedToolChoice::Named(name))
        }
    }
}

fn parse_text_format(
    fmt: Option<ResponsesTextFormat>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(f) = fmt else {
        return Ok(None);
    };
    match f.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            if let Some(nested) = f.json_schema {
                Ok(Some(ResponseConstraint::JsonSchema {
                    name: nested.name,
                    schema: nested.schema,
                }))
            } else if let Some(schema) = f.schema {
                Ok(Some(ResponseConstraint::JsonSchema {
                    name: f.name.unwrap_or_default(),
                    schema,
                }))
            } else {
                Err(ApiError::bad_request(
                    "text.format.schema is required for `json_schema`",
                ))
            }
        }
        "regex" => {
            let pattern = f
                .pattern
                .ok_or_else(|| ApiError::bad_request("text.format.pattern is required"))?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "lark" => {
            let grammar = f
                .grammar
                .ok_or_else(|| ApiError::bad_request("text.format.grammar is required"))?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported text.format.type `{other}`"
        ))),
    }
}
