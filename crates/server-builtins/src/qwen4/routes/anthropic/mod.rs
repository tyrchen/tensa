//! Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`) compatible
//! with Claude Code and Anthropic SDKs, backed by [`crate::chat_runtime`].
#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock};

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::core::{
    MAX_CHAT_MESSAGES, ReasoningEffort, StateId, ToolDefinition, VirtualModelAlias,
};

use crate::{
    chat_runtime::{
        anthropic::{
            AnthropicSseConfig, AnthropicSseExtras, build_anthropic_count_tokens_response,
            build_anthropic_message_json_with_options, build_anthropic_messages_sse_with_extras,
            parse_anthropic_tool_choice, parse_anthropic_tools,
        },
        new_wire_id,
        openai::validate_message_count,
    },
    qwen4::{
        AppState,
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            ChatDispatchSpec, ConvertedMessages, MAX_TOOLS, Qwen4SamplingFields, apply_tool_choice,
            dispatch_qwen4_chat,
            messages::{any_raw_images, convert_anthropic_messages},
            parse_constraint_value, prepare_prompt_and_guidance, resolve_qwen4_alias,
        },
    },
};

const THINKING_SIGNATURE: &str = "qwen4_rs_local";

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicMessagesRequest {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    max_tokens: usize,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    output_config: Option<Value>,
    #[serde(flatten)]
    sampling: Qwen4SamplingFields,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicCountTokensRequest {
    model: String,
    messages: Vec<Value>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
}

/// `POST /v1/messages/count_tokens`: computes exact Qwen4 BPE + chat-template token count.
pub(crate) async fn count_tokens(
    State(state): State<AppState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Result<impl IntoResponse, ApiError> {
    validate_message_count(req.messages.len(), MAX_CHAT_MESSAGES)?;
    let alias = resolve_qwen4_alias(&state, &req.model)?;
    let effort = resolve_anthropic_effort(&alias, req.thinking.as_ref())?;
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice, None)?;
    let ConvertedMessages::Plain(mut chat_messages) =
        convert_anthropic_messages(req.system.as_ref(), &req.messages, false)?
    else {
        return Err(ApiError::internal("unexpected multimodal messages"));
    };
    let mut tools = convert_anthropic_tools(&req.tools)?;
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
    Ok(build_anthropic_count_tokens_response(
        encoded.token_ids.len(),
    ))
}

/// `POST /v1/messages` handler (Anthropic SSE + non-streaming JSON).
pub(crate) async fn create_message(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    validate_message_count(req.messages.len(), MAX_CHAT_MESSAGES)?;
    let alias = resolve_qwen4_alias(&state, &req.model)?;

    let format_val = req
        .output_config
        .and_then(|mut c| c.as_object_mut().and_then(|o| o.remove("format")));
    let constraint = parse_constraint_value(
        format_val,
        "output_config.format",
        "anthropic_output",
        false,
    )?;
    let explicit_thinking = matches!(
        req.thinking
            .as_ref()
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str),
        Some("enabled" | "adaptive")
    );
    let effort = if constraint.is_some() && !explicit_thinking {
        let _ = resolve_anthropic_effort(&alias, req.thinking.as_ref())?;
        ReasoningEffort::Off
    } else {
        resolve_anthropic_effort(&alias, req.thinking.as_ref())?
    };

    let params =
        req.sampling
            .build_sampling_params(&alias, Some(req.max_tokens), &req.stop_sequences)?;
    let tool_choice = parse_anthropic_tool_choice(req.tool_choice, None)?;
    let tools = convert_anthropic_tools(&req.tools)?;
    let has_raw_images = any_raw_images(&req.messages, &["image"]);
    let (raw_system, raw_messages) = (req.system, req.messages);

    let dispatched = dispatch_qwen4_chat(
        &state,
        ChatDispatchSpec {
            keep_alive,
            has_raw_images,
            tools,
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
        move |mm| convert_anthropic_messages(raw_system.as_ref(), &raw_messages, mm),
    )
    .await?;

    let msg_id = new_wire_id("msg", '_');
    if req.sampling.stream {
        let saved_state_id = Arc::new(OnceLock::new());
        let prompt_tokens = dispatched.prompt_tokens;
        let src =
            dispatched.into_chat_source(req.stop_sequences, Arc::clone(&saved_state_id), None);
        return Ok(build_anthropic_messages_sse_with_extras(
            AnthropicSseConfig {
                msg_id,
                model_id: req.model,
                keep_alive_secs: Some(15),
            },
            AnthropicSseExtras {
                initial_input_tokens: prompt_tokens,
                thinking_signature: Some(THINKING_SIGNATURE.to_owned()),
                saved_state_id: Some(saved_state_id),
            },
            src,
            None,
            None,
            Some,
        ));
    }

    let collected = dispatched.collect_chat(req.stop_sequences).await?;
    let body = build_anthropic_message_json_with_options(
        &msg_id,
        &req.model,
        &collected.output,
        Some(THINKING_SIGNATURE),
        false,
        collected.saved_state_id.as_ref().map(StateId::as_str),
    );
    Ok(Json(body).into_response())
}

fn resolve_anthropic_effort(
    alias: &VirtualModelAlias,
    thinking: Option<&Value>,
) -> Result<ReasoningEffort, ApiError> {
    let Some(cfg) = thinking else {
        return Ok(alias.reasoning_effort);
    };
    let kind = cfg.get("type").and_then(Value::as_str).unwrap_or("");
    let budget = cfg
        .get("budget_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let resolved = match kind {
        "disabled" => ReasoningEffort::Off,
        "enabled" | "adaptive" => match budget {
            Some(b) if b <= 2048 => ReasoningEffort::Low,
            Some(b) if b <= 8192 => ReasoningEffort::High,
            Some(_) => ReasoningEffort::Xhigh,
            None if alias.reasoning_effort == ReasoningEffort::Off => ReasoningEffort::High,
            None => alias.reasoning_effort,
        },
        other => {
            return Err(ApiError::bad_request(format!(
                "unsupported thinking.type `{other}` (expected `enabled`, `disabled`, or \
                 `adaptive`)"
            )));
        }
    };
    Ok(if alias.allow_effort_override {
        resolved
    } else {
        alias.reasoning_effort
    })
}

fn convert_anthropic_tools(raw: &[Value]) -> Result<Vec<ToolDefinition>, ApiError> {
    let defs = parse_anthropic_tools(raw, Some(MAX_TOOLS), None)?;
    Ok(defs
        .into_iter()
        .map(|t| {
            let params = t
                .parameters
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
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
