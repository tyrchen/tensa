//! OpenAI-compatible `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`, and
//! `/v1/completions` handlers (SSE + JSON), backed by [`crate::chat_runtime`].
#![forbid(unsafe_code)]

mod completions;

use std::sync::{Arc, OnceLock};

use axum::{
    Json,
    extract::{Path, State},
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::core::{MAX_CHAT_MESSAGES, ReasoningEffort, ToolDefinition, VirtualModelAlias};

pub(crate) use self::completions::completions;
use crate::{
    chat_runtime::{
        new_wire_id,
        openai::{
            ChatSseConfig, ChatSseExtras, ChatSseUsageMode, StopSpec, build_chat_completion_json,
            build_chat_completion_sse_with_extras, parse_openai_tool_choice,
            validate_message_count,
        },
    },
    qwen4::{
        AppState,
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            ChatDispatchSpec, MAX_TOOLS, Qwen4SamplingFields, Qwen4StreamOptions,
            dispatch_qwen4_chat,
            messages::{any_raw_images, convert_openai_messages},
            parse_constraint_value, resolve_qwen4_alias, stop_spec_to_vec, system_fingerprint,
            unix_timestamp,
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
        .filter_map(|name| Some(model_object_json(name, cfg.aliases.get(name)?, created)))
        .collect();

    Json(json!({ "object": "list", "data": data }))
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

fn model_object_json(id: &str, alias: &VirtualModelAlias, created: u64) -> Value {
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
pub(crate) struct OpenAiChatRequest {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    stream_options: Option<Qwen4StreamOptions>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(flatten)]
    sampling: Qwen4SamplingFields,
}

/// `POST /v1/chat/completions` handler (OpenAI streaming SSE + non-streaming JSON).
pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    validate_message_count(req.messages.len(), MAX_CHAT_MESSAGES)?;
    if req.n.is_some_and(|n| n != 1) {
        return Err(ApiError::bad_request(
            "only `n = 1` is supported; use `/v1/state/fork` for multi-branch sampling",
        ));
    }
    if req.tools.len() > MAX_TOOLS {
        return Err(ApiError::bad_request(format!(
            "tools length must be <= {MAX_TOOLS}"
        )));
    }

    let alias = resolve_qwen4_alias(&state, &req.model)?;

    let tool_choice = parse_openai_tool_choice(req.tool_choice, None)?;
    let constraint = parse_constraint_value(req.response_format, "response_format", "", true)?;
    let explicit_thinking = req.enable_thinking == Some(true)
        || matches!(req.reasoning_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking {
        let _ = resolve_effort(&alias, req.reasoning_effort, req.enable_thinking)?;
        ReasoningEffort::Off
    } else {
        resolve_effort(&alias, req.reasoning_effort, req.enable_thinking)?
    };

    let stop_sequences = stop_spec_to_vec(req.stop);
    let params = req.sampling.build_sampling_params(
        &alias,
        req.max_completion_tokens.or(req.max_tokens),
        &stop_sequences,
    )?;
    let has_raw_images = any_raw_images(&req.messages, &["image_url", "image"]);
    let raw_messages = req.messages;

    let dispatched = dispatch_qwen4_chat(
        &state,
        ChatDispatchSpec {
            keep_alive,
            has_raw_images,
            tools: req.tools,
            tool_choice,
            effort,
            constraint,
            params,
            base_state_id: req.sampling.state_id,
            save_state: req.sampling.save_state,
            requested_state_id: None,
            cache: req.sampling.cache,
            max_tokens_field: "max_tokens",
        },
        move |native_vision| convert_openai_messages(&raw_messages, native_vision),
    )
    .await?;

    let completion_id = new_wire_id("chatcmpl", '-');
    let created = unix_timestamp();
    let include_usage = req
        .stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(true);

    if req.sampling.stream {
        let saved_state_id = Arc::new(OnceLock::new());
        let src = dispatched.into_chat_source(stop_sequences, Arc::clone(&saved_state_id), None);
        return Ok(build_chat_completion_sse_with_extras(
            ChatSseConfig {
                id: completion_id,
                model: req.model,
                created,
                emit_initial_role: true,
                usage_mode: if include_usage {
                    ChatSseUsageMode::InlineFinalChunk
                } else {
                    ChatSseUsageMode::None
                },
                include_cached_details: true,
                emit_done_on_error: true,
                keep_alive_secs: Some(15),
            },
            ChatSseExtras {
                system_fingerprint: Some(system_fingerprint()),
                saved_state_id: Some(saved_state_id),
            },
            src,
            None,
            None,
            Some,
        ));
    }

    let collected = dispatched.collect_chat(stop_sequences).await?;

    let mut resp = build_chat_completion_json(
        &completion_id,
        created,
        &req.model,
        &collected.output,
        true,
        true,
    );
    crate::qwen4::routes::DispatchedGeneration::attach_openai_json_meta(
        &mut resp,
        collected.saved_state_id.as_ref(),
        false,
    );
    Ok(Json(resp).into_response())
}

fn resolve_effort(
    alias: &VirtualModelAlias,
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
