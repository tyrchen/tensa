//! OpenAI Responses API (`POST /v1/responses`) compatible with Codex CLI, OpenAI Agents SDK,
//! and `openai` Python/TypeScript SDKs (streaming SSE + non-streaming JSON), backed by
//! [`crate::chat_runtime`].
#![forbid(unsafe_code)]

mod sse;

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::core::{ReasoningEffort, StateId, ToolDefinition};

use self::sse::{build_responses_sse, collect_responses_json};
use crate::{
    chat_runtime::{
        new_wire_id,
        openai::{StopSpec, parse_openai_tool_choice},
    },
    qwen4::{
        AppState,
        middleware::ApiError,
        parse_keep_alive_header,
        routes::{
            ChatDispatchSpec, MAX_TOOLS, Qwen4SamplingFields, dispatch_qwen4_chat,
            messages::{any_raw_images, convert_responses_input},
            parse_constraint_value, resolve_qwen4_alias, stop_spec_to_vec, unix_timestamp,
        },
    },
};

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
struct ResponsesReasoning {
    #[serde(default)]
    effort: Option<ReasoningEffort>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextConfig {
    #[serde(default)]
    format: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CreateResponseRequest {
    model: String,
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Vec<ResponsesTool>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    text: Option<ResponsesTextConfig>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopSpec>,
    /// When `true` (default), persists the post-generation hybrid GPU state under this response's
    /// `resp_*` ID so follow-up requests can pass `previous_response_id` with zero repeat prefill.
    #[serde(default = "default_true")]
    store: bool,
    /// Continue directly from a prior stored response (`resp_*`) or `/v1/state/*` handle.
    #[serde(default)]
    previous_response_id: Option<StateId>,
    #[serde(flatten)]
    sampling: Qwen4SamplingFields,
}

/// `POST /v1/responses` handler (OpenAI Responses API SSE + JSON).
pub(crate) async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CreateResponseRequest>,
) -> Result<Response, ApiError> {
    let keep_alive = parse_keep_alive_header(&headers);
    let alias = resolve_qwen4_alias(&state, &req.model)?;

    let constraint =
        parse_constraint_value(req.text.and_then(|t| t.format), "text.format", "", true)?;
    let requested_effort = req.reasoning.and_then(|r| r.effort);
    let explicit_thinking = matches!(requested_effort, Some(e) if e != ReasoningEffort::Off);
    let effort = if constraint.is_some() && !explicit_thinking {
        ReasoningEffort::Off
    } else if alias.allow_effort_override {
        requested_effort.unwrap_or(alias.reasoning_effort)
    } else {
        alias.reasoning_effort
    };

    let stop_sequences = stop_spec_to_vec(req.stop);
    let params =
        req.sampling
            .build_sampling_params(&alias, req.max_output_tokens, &stop_sequences)?;

    let base_state_id = req.previous_response_id.clone().or(req.sampling.state_id);
    let is_continuation = base_state_id.is_some();
    let tools = convert_responses_tools(req.tools)?;
    let tool_choice = parse_openai_tool_choice(req.tool_choice, None)?;
    let has_raw_images = req
        .input
        .as_array()
        .is_some_and(|items| any_raw_images(items, &["input_image", "image_url", "image"]));
    let (raw_instructions, raw_input) = (req.instructions, req.input);

    let response_id = new_wire_id("resp", '_');
    let should_save = req.store || req.sampling.save_state;
    let requested_state_id = should_save
        .then(|| StateId::parse(response_id.clone()).ok())
        .flatten();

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
            base_state_id,
            save_state: should_save,
            requested_state_id,
            cache: req.sampling.cache,
            max_tokens_field: "max_output_tokens",
        },
        move |native_vision| {
            convert_responses_input(raw_instructions, &raw_input, is_continuation, native_vision)
        },
    )
    .await?;

    let created_at = unix_timestamp();
    let previous_response_id = req.previous_response_id.map(|id| id.as_str().to_owned());

    if req.sampling.stream {
        return Ok(build_responses_sse(
            dispatched,
            response_id,
            created_at,
            req.model,
            previous_response_id,
            stop_sequences,
        ));
    }

    let body = collect_responses_json(
        dispatched,
        response_id,
        created_at,
        req.model,
        previous_response_id,
        stop_sequences,
    )
    .await?;
    Ok(Json(body).into_response())
}

fn push_responses_tool(t: ResponsesTool, out: &mut Vec<ToolDefinition>) -> Result<(), ApiError> {
    if out.len() >= MAX_TOOLS {
        return Ok(());
    }
    match t.kind.as_str() {
        "function" => {
            let function = match t.function {
                Some(nested) => nested,
                None => {
                    let name = t
                        .name
                        .filter(|n| !n.is_empty())
                        .ok_or_else(|| ApiError::bad_request("function tool requires `name`"))?;
                    json!({
                        "name": name,
                        "description": t.description.unwrap_or_default(),
                        "parameters": t.parameters.unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
                    })
                }
            };
            out.push(ToolDefinition {
                kind: "function".to_owned(),
                function,
            });
        }
        "namespace" => {
            for child in t.tools {
                push_responses_tool(child, out)?;
                if out.len() >= MAX_TOOLS {
                    break;
                }
            }
        }
        "web_search"
        | "web_search_preview"
        | "web_search_preview_2025_03_11"
        | "file_search"
        | "code_interpreter"
        | "computer_use_preview"
        | "mcp"
        | "custom" => {}
        other => {
            return Err(ApiError::bad_request(format!(
                "unsupported tool type `{other}` (only `function` and `namespace` tools are \
                 supported locally)"
            )));
        }
    }
    Ok(())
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
