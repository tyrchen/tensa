//! OpenAI-compatible `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, and
//! `/v1/completions` handlers (SSE + JSON), delegating shared schemas, response builders, and
//! stop-sequence tracking to [`crate::chat_runtime`].
#![forbid(unsafe_code)]

mod completions;
mod messages;

use std::{
    collections::VecDeque,
    convert::Infallible,
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use axum::{
    Json,
    extract::{Path, State},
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
        ChatMessage, FinishReason, MAX_CHAT_MESSAGES, ReasoningEffort, ResponseConstraint,
        SamplingParams, StateId, ToolDefinition,
    },
    tokenizer::{
        IncrementalDecoder, StreamDelta, StreamEventParser, ToolParamSchemas,
        assistant_prefill_has_content, extract_tool_param_types,
    },
};
use tokio::sync::mpsc;

pub(crate) use self::completions::completions;
use self::messages::{OpenAiMessage, convert_messages, convert_messages_multimodal};
use crate::{
    chat_runtime::{
        new_wire_id,
        openai::{
            StopSpec, build_chat_completion_json, sse_data_event, sse_done_event,
            validate_message_count,
        },
    },
    qwen4::{
        AppState,
        actor::{ActorCommand, GenerateCommand, TokenEvent},
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            MAX_SSE_COALESCE_TOKENS, MAX_TOOLS, RequestGuard, ResolvedToolChoice,
            apply_tool_choice, collect_parsed_generation, drain_token_burst,
            prepare_prompt_and_guidance, system_fingerprint, unix_timestamp,
        },
    },
};

/// `GET /v1/models` returning all virtual model aliases mapped to the resident Qwen4 weights.
pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let cfg = state.config.load();
    let created = unix_timestamp();
    let mut names: Vec<&String> = cfg.aliases.keys().collect();
    names.sort();

    let data: Vec<Value> = names
        .into_iter()
        .filter_map(|name| {
            let alias = cfg.aliases.get(name)?;
            Some(model_object_json(name, alias, created))
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": data,
    }))
}

/// `GET /v1/models/{model_id}` retrieving one virtual model alias by ID.
pub async fn get_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&model_id)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{model_id}`")))?;
    Ok(Json(model_object_json(&model_id, alias, unix_timestamp())))
}

fn model_object_json(
    id: &str,
    alias: &tensa_qwen4::core::VirtualModelAlias,
    created: u64,
) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "qwen4-rs",
        "description": alias.description,
        "reasoning_effort": alias.reasoning_effort,
    })
}

#[derive(Debug, Deserialize)]
struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<OpenAiJsonSchemaSpec>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    grammar: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiJsonSchemaSpec {
    #[serde(default)]
    name: String,
    schema: Value,
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenAiStreamOptions {
    #[serde(default)]
    pub(super) include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiToolChoice {
    Mode(String),
    Named(OpenAiNamedToolChoice),
}

#[derive(Debug, Deserialize)]
struct OpenAiNamedToolChoice {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    function: Option<OpenAiNamedToolFunction>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiNamedToolFunction {
    name: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    tool_choice: Option<OpenAiToolChoice>,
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
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    response_format: Option<OpenAiResponseFormat>,
    /// Private extension: continue directly from a `/v1/state/snapshot` or `/v1/state/fork`
    /// handle.
    #[serde(default)]
    state_id: Option<StateId>,
    /// Private extension: persist the post-generation hybrid state and return its new `state_id`.
    #[serde(default)]
    save_state: bool,
    /// Prefix-cache write policy (`"auto"` default, `"drop"` skips inserting ephemeral turns).
    #[serde(default, alias = "cacheMode")]
    cache: Option<String>,
}

/// `POST /v1/chat/completions` handler (OpenAI streaming SSE + non-streaming JSON).
pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    validate_message_count(req.messages.len(), MAX_CHAT_MESSAGES)?;
    if let Some(n) = req.n
        && n != 1
    {
        return Err(ApiError::bad_request(
            "only `n = 1` is supported; use `/v1/state/fork` for multi-branch sampling",
        ));
    }

    let cfg = state.config.load();
    let alias = cfg
        .resolve_alias(&req.model)
        .ok_or_else(|| ApiError::not_found(format!("unknown model `{}`", req.model)))?;

    let tool_choice = parse_openai_tool_choice(req.tool_choice)?;
    let constraint = parse_response_format(req.response_format)?;
    // H2 / Owner Decision 3 (`clade:REV-57`): requests with `response_format` default to
    // `ReasoningEffort::Off` (constraint active from token 0) unless the caller explicitly
    // enabled thinking, in which case thinking runs freely until `</think>` and the grammar
    // activates on the very next token.
    let explicit_thinking_requested = req.enable_thinking == Some(true)
        || matches!(req.reasoning_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking_requested {
        let _ = resolve_effort(alias, req.reasoning_effort, req.enable_thinking)?;
        ReasoningEffort::Off
    } else {
        resolve_effort(alias, req.reasoning_effort, req.enable_thinking)?
    };
    let matcher_activate_after_thinking = constraint.is_some() && effort.thinking_enabled();

    let stop_sequences = match req.stop {
        Some(StopSpec::Single(s)) => vec![s],
        Some(StopSpec::Multiple(v)) => v,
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
    params.max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(alias.default_max_tokens);
    params.stop_sequences.clone_from(&stop_sequences);
    params
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    if req.tools.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }
    let has_raw_images = req.messages.iter().any(OpenAiMessage::has_raw_images);

    // N2 (`clade:REV-57`): acquire concurrency permit BEFORE tokenization & image decoding so
    // burst traffic cannot exhaust CPU/RAM behind the semaphore gate.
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

    let mut tools = req.tools;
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
        let (mut mm_messages, attachments) = convert_messages_multimodal(req.messages)?;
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
        let mut chat_messages = convert_messages(req.messages)?;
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

    // P7 (`clade:REV-57`): reject requests whose prompt + max_tokens exceeds max_context_tokens.
    let projected_tokens = prompt_ids.len().saturating_add(params.max_tokens);
    if projected_tokens > cfg.max_context_tokens {
        return Err(ApiError::bad_request(format!(
            "prompt ({}) + max_tokens ({}) exceeds max_context_tokens ({})",
            prompt_ids.len(),
            params.max_tokens,
            cfg.max_context_tokens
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

    let completion_id = new_wire_id("chatcmpl", '-');
    let created = unix_timestamp();
    let model_name = req.model;
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(true);

    let timeout_dur = Duration::from_secs(cfg.request_timeout_secs);
    if req.stream {
        let sse = build_openai_sse(
            rx,
            guard,
            tokenizer,
            completion_id,
            created,
            model_name,
            starts_in_thinking,
            stop_sequences,
            tool_schemas,
            include_usage,
            timeout_dur,
        );
        Ok(sse.into_response())
    } else {
        let collected = tokio::time::timeout(
            timeout_dur,
            collect_parsed_generation(
                rx,
                guard,
                tokenizer,
                starts_in_thinking,
                stop_sequences,
                tool_schemas,
            ),
        )
        .await
        .map_err(|_| ApiError::internal("generation request timed out"))??;
        let mut resp = build_chat_completion_json(
            &completion_id,
            created,
            &model_name,
            &collected.output,
            true,
            true,
        );
        if let Some(obj) = resp.as_object_mut() {
            obj.insert(
                "system_fingerprint".to_owned(),
                Value::String(system_fingerprint()),
            );
            if let Some(ref sid) = collected.saved_state_id {
                obj.insert("state_id".to_owned(), json!(sid.as_str()));
            }
        }
        Ok(Json(resp).into_response())
    }
}

#[derive(Serialize)]
struct OpenAiContentDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct OpenAiReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn build_openai_sse(
    rx: mpsc::UnboundedReceiver<TokenEvent>,
    guard: RequestGuard,
    tokenizer: tensa_qwen4::tokenizer::Qwen4Tokenizer,
    completion_id: String,
    created: u64,
    model_name: String,
    starts_in_thinking: bool,
    stop_sequences: Vec<String>,
    tool_schemas: ToolParamSchemas,
    include_usage: bool,
    request_timeout: Duration,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    struct SseState {
        rx: mpsc::UnboundedReceiver<TokenEvent>,
        guard: RequestGuard,
        deadline: tokio::time::Instant,
        decoder: IncrementalDecoder,
        parser: StreamEventParser,
        completion_id: String,
        created: u64,
        model_name: String,
        fingerprint: String,
        include_usage: bool,
        chunk_prefix: String,
        json_buf: Vec<u8>,
        token_batch: Vec<u32>,
        deferred_terminal: Option<TokenEvent>,
        sent_role: bool,
        tool_index: usize,
        pending: VecDeque<Event>,
        finished: bool,
    }

    let fingerprint = system_fingerprint();
    let escaped_id = serde_json::to_string(&completion_id).unwrap_or_else(|_| "\"\"".to_owned());
    let escaped_model = serde_json::to_string(&model_name).unwrap_or_else(|_| "\"\"".to_owned());
    let escaped_fp = serde_json::to_string(&fingerprint).unwrap_or_else(|_| "\"\"".to_owned());
    let chunk_prefix = format!(
        r#"{{"id":{escaped_id},"object":"chat.completion.chunk","created":{created},"model":{escaped_model},"system_fingerprint":{escaped_fp},"choices":[{{"index":0,"delta":"#
    );

    let initial = SseState {
        rx,
        guard,
        deadline: tokio::time::Instant::now() + request_timeout,
        decoder: IncrementalDecoder::new(tokenizer),
        parser: StreamEventParser::new(starts_in_thinking, stop_sequences)
            .with_tool_schemas(tool_schemas),
        completion_id,
        created,
        model_name,
        fingerprint,
        include_usage,
        chunk_prefix,
        json_buf: Vec::with_capacity(512),
        token_batch: Vec::with_capacity(MAX_SSE_COALESCE_TOKENS),
        deferred_terminal: None,
        sent_role: false,
        tool_index: 0,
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
            if !st.sent_role {
                st.sent_role = true;
                st.json_buf.clear();
                st.json_buf.extend_from_slice(st.chunk_prefix.as_bytes());
                st.json_buf
                    .extend_from_slice(br#"{"role":"assistant"},"finish_reason":null}]}"#);
                let data = std::str::from_utf8(&st.json_buf).unwrap_or_default();
                return Some((Ok(Event::default().data(data)), st));
            }

            let ev = if let Some(deferred) = st.deferred_terminal.take() {
                deferred
            } else {
                match tokio::time::timeout_at(st.deadline, st.rx.recv()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => {
                        st.finished = true;
                        return Some((Ok(sse_done_event()), st));
                    }
                    Err(_) => {
                        st.guard.cancel_now();
                        st.pending.push_back(sse_data_event(&json!({
                            "error": {
                                "type": "timeout_error",
                                "message": "streaming generation request timed out"
                            }
                        })));
                        st.pending.push_back(sse_done_event());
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
                    let chunk_str = st.decoder.push_batch(&st.token_batch).unwrap_or_default();
                    if !chunk_str.is_empty() {
                        let parsed = st.parser.push(&chunk_str);
                        push_openai_deltas(
                            &mut st.pending,
                            &st.chunk_prefix,
                            &mut st.json_buf,
                            &mut st.tool_index,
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
                    push_openai_deltas(
                        &mut st.pending,
                        &st.chunk_prefix,
                        &mut st.json_buf,
                        &mut st.tool_index,
                        p1.deltas,
                    );
                    push_openai_deltas(
                        &mut st.pending,
                        &st.chunk_prefix,
                        &mut st.json_buf,
                        &mut st.tool_index,
                        p2.deltas,
                    );

                    let finish = if st.parser.matched_stop_sequence().is_some() {
                        FinishReason::StopSequence
                    } else if st.parser.saw_tool_call() {
                        FinishReason::ToolCalls
                    } else {
                        stats.finish_reason
                    };
                    let mut final_chunk = json!({
                        "id": st.completion_id,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model_name,
                        "system_fingerprint": st.fingerprint,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish.as_openai_str(),
                        }],
                    });
                    if st.include_usage
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert(
                            "usage".to_owned(),
                            json!({
                                "prompt_tokens": stats.prompt_tokens,
                                "completion_tokens": stats.generated_tokens,
                                "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": stats.cached_prefix_tokens,
                                }
                            }),
                        );
                    }
                    if let Some(ref sid) = saved_state_id
                        && let Some(obj) = final_chunk.as_object_mut()
                    {
                        obj.insert("state_id".to_owned(), json!(sid.as_str()));
                    }
                    st.pending.push_back(sse_data_event(&final_chunk));
                    st.pending.push_back(sse_done_event());
                    st.finished = true;
                }
                TokenEvent::Error(err) => {
                    let api_err = ApiError::from(err);
                    st.pending.push_back(sse_data_event(&json!({
                        "error": { "type": api_err.kind, "message": api_err.message }
                    })));
                    st.pending.push_back(sse_done_event());
                    st.finished = true;
                }
            }
        }
    });

    Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn push_openai_deltas(
    pending: &mut VecDeque<Event>,
    chunk_prefix: &str,
    json_buf: &mut Vec<u8>,
    tool_index: &mut usize,
    deltas: Vec<StreamDelta>,
) {
    for d in deltas {
        json_buf.clear();
        json_buf.extend_from_slice(chunk_prefix.as_bytes());
        match d {
            StreamDelta::Thinking(t) => {
                let _ = serde_json::to_writer(
                    &mut *json_buf,
                    &OpenAiReasoningDelta {
                        reasoning_content: &t,
                    },
                );
            }
            StreamDelta::Text(t) => {
                let _ = serde_json::to_writer(&mut *json_buf, &OpenAiContentDelta { content: &t });
            }
            StreamDelta::ToolCall(tc) => {
                let idx = *tool_index;
                *tool_index += 1;
                let args_str =
                    serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".to_owned());
                let delta_val = json!({
                    "tool_calls": [{
                        "index": idx,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": args_str,
                        }
                    }]
                });
                let _ = serde_json::to_writer(&mut *json_buf, &delta_val);
            }
        }
        json_buf.extend_from_slice(br#","finish_reason":null}]}"#);
        if let Ok(s) = std::str::from_utf8(json_buf) {
            pending.push_back(Event::default().data(s));
        }
    }
}

fn resolve_effort(
    alias: &tensa_qwen4::core::VirtualModelAlias,
    requested_effort: Option<ReasoningEffort>,
    requested_thinking: Option<bool>,
) -> Result<ReasoningEffort, ApiError> {
    if !alias.allow_effort_override {
        return Ok(alias.reasoning_effort);
    }
    match (requested_thinking, requested_effort) {
        (Some(false), Some(e)) if e != ReasoningEffort::Off => Err(ApiError::bad_request(
            "conflicting enable_thinking=false and non-off reasoning_effort",
        )),
        (Some(false), _) => Ok(ReasoningEffort::Off),
        (Some(true), Some(ReasoningEffort::Off)) => Err(ApiError::bad_request(
            "conflicting enable_thinking=true and reasoning_effort=off",
        )),
        (Some(true), Some(e)) => Ok(e),
        (Some(true), None) => Ok(if alias.reasoning_effort == ReasoningEffort::Off {
            ReasoningEffort::High
        } else {
            alias.reasoning_effort
        }),
        (None, Some(e)) => Ok(e),
        (None, None) => Ok(alias.reasoning_effort),
    }
}

fn parse_response_format(
    fmt: Option<OpenAiResponseFormat>,
) -> Result<Option<ResponseConstraint>, ApiError> {
    let Some(f) = fmt else {
        return Ok(None);
    };
    match f.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            let spec = f
                .json_schema
                .ok_or_else(|| ApiError::bad_request("response_format.json_schema is required"))?;
            Ok(Some(ResponseConstraint::JsonSchema {
                name: spec.name,
                schema: spec.schema,
            }))
        }
        "regex" => {
            let pattern = f
                .pattern
                .ok_or_else(|| ApiError::bad_request("response_format.pattern is required"))?;
            Ok(Some(ResponseConstraint::Regex { pattern }))
        }
        "lark" => {
            let grammar = f
                .grammar
                .ok_or_else(|| ApiError::bad_request("response_format.grammar is required"))?;
            Ok(Some(ResponseConstraint::Lark { grammar }))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported response_format.type `{other}`"
        ))),
    }
}

fn parse_openai_tool_choice(
    choice: Option<OpenAiToolChoice>,
) -> Result<ResolvedToolChoice, ApiError> {
    let Some(c) = choice else {
        return Ok(ResolvedToolChoice::Auto);
    };
    match c {
        OpenAiToolChoice::Mode(mode) => match mode.as_str() {
            "auto" => Ok(ResolvedToolChoice::Auto),
            "none" => Ok(ResolvedToolChoice::None),
            "required" => Ok(ResolvedToolChoice::Required),
            other => Err(ApiError::bad_request(format!(
                "unsupported tool_choice `{other}` (expected `auto`, `none`, `required`, or \
                 function object)"
            ))),
        },
        OpenAiToolChoice::Named(named) => {
            if named.kind != "function" {
                return Err(ApiError::bad_request(format!(
                    "unsupported tool_choice.type `{}` (expected `function`)",
                    named.kind
                )));
            }
            let name = named
                .function
                .map(|f| f.name)
                .or(named.name)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| ApiError::bad_request("tool_choice.function.name is required"))?;
            Ok(ResolvedToolChoice::Named(name))
        }
    }
}
