//! Shared OpenAI Chat, OpenAI Responses, and Anthropic Messages inbound message parsers reused
//! across `gemma4`, `inkling2`, `nemotron`, `mla_lm`, and `blueprint_lm`.
#![forbid(unsafe_code)]

use serde_json::{Value, json};

use super::{
    ChatApiError,
    anthropic::{NormalizedAnthropicBlock, extract_anthropic_system, parse_anthropic_messages_ext},
    openai::{DEFAULT_MAX_CONTENT_PARTS, extract_image_url, validate_message_count},
};

/// Normalized conversation role shared across OpenAI Chat, Responses, and Anthropic parsers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum NormalizedRole {
    /// System or developer instruction.
    System,
    /// User turn.
    #[default]
    User,
    /// Assistant / model turn.
    Assistant,
    /// Tool output turn.
    Tool,
}

/// Rejects remote URL schemes (`http://`, `https://`, `file://`, `ftp://`) at HTTP boundaries
/// to prevent SSRF when accepting inline base64 image payloads.
///
/// # Errors
///
/// Returns `400 Bad Request` if `raw` begins with a disallowed remote scheme.
pub fn reject_remote_image_url(raw: &str) -> Result<(), ChatApiError> {
    let lower = raw.get(..16).unwrap_or(raw).to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
        || (lower.starts_with("data:") && !lower.starts_with("data:image/"))
    {
        return Err(ChatApiError::bad_request(
            "remote HTTP(S), file://, ftp://, or non-image URLs are not fetched by tensa-server; \
             pass inline base64 `data:image/...;base64,...` data instead",
        ));
    }
    Ok(())
}

/// Ordered content fragment preserving text/image interleaving for multimodal backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedContentPart {
    /// Text fragment.
    Text(String),
    /// Validated inline image payload / data URI.
    Image(String),
    /// Inline image payload with optional OpenAI/Responses `detail` hint (`auto`/`low`/`high`).
    DetailedImage {
        /// Image data URI or base64 payload.
        url: String,
        /// Optional resolution hint.
        detail: Option<String>,
    },
    /// Deterministic omission placeholder (e.g. `"[image omitted]"`).
    Placeholder(&'static str),
}

/// Normalized inbound assistant tool call parsed from OpenAI Chat, Responses, or Anthropic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedInboundToolCall {
    /// Optional caller-supplied call identifier.
    pub id: Option<String>,
    /// Function/tool name.
    pub name: String,
    /// Raw JSON `arguments` / `input` value (string or structured JSON).
    pub arguments: Value,
}

impl NormalizedInboundToolCall {
    /// Parses `arguments` as a JSON value, falling back to an empty JSON object.
    #[must_use]
    pub fn arguments_as_object(&self) -> Value {
        match &self.arguments {
            Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
            Value::Null => json!({}),
            other => other.clone(),
        }
    }

    /// Parses `arguments` as a JSON value, keeping the raw string if not valid JSON.
    #[must_use]
    pub fn arguments_as_value(&self) -> Value {
        match &self.arguments {
            Value::String(s) => {
                serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
            }
            Value::Null => json!({}),
            other => other.clone(),
        }
    }

    /// Formats `arguments` as a JSON string (`default_if_null` when `Null`).
    #[must_use]
    pub fn arguments_as_string(&self, default_if_null: &str) -> String {
        match &self.arguments {
            Value::String(s) => s.clone(),
            Value::Null => default_if_null.to_owned(),
            other => other.to_string(),
        }
    }
}

/// Normalized inbound chat message produced by the shared wire parsers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NormalizedMessage {
    /// Normalized role.
    pub role: NormalizedRole,
    /// Ordered text and image content parts.
    pub parts: Vec<NormalizedContentPart>,
    /// Optional prior assistant reasoning text.
    pub reasoning: Option<String>,
    /// Inbound assistant tool calls.
    pub tool_calls: Vec<NormalizedInboundToolCall>,
    /// Optional `tool_call_id` / `call_id` for tool outputs.
    pub tool_call_id: Option<String>,
    /// Optional `name` field for tool outputs.
    pub name: Option<String>,
}

impl NormalizedMessage {
    /// Creates a message with `role` and `parts`.
    #[must_use]
    pub fn with_parts(role: NormalizedRole, parts: Vec<NormalizedContentPart>) -> Self {
        Self {
            role,
            parts,
            ..Self::default()
        }
    }

    /// Creates a single-text message.
    #[must_use]
    pub fn text_msg(role: NormalizedRole, text: String) -> Self {
        let parts = (!text.is_empty())
            .then_some(NormalizedContentPart::Text(text))
            .into_iter()
            .collect();
        Self::with_parts(role, parts)
    }

    /// Concatenates all text parts into a single string.
    #[must_use]
    pub fn text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match p {
                NormalizedContentPart::Text(t) => Some(t.as_str()),
                NormalizedContentPart::Image(_)
                | NormalizedContentPart::DetailedImage { .. }
                | NormalizedContentPart::Placeholder(_) => None,
            })
            .collect()
    }

    /// Splits parts into `(concatenated_text, image_uris)`.
    #[must_use]
    pub fn into_text_and_images(self) -> (String, Vec<String>) {
        let (mut text, mut images) = (String::new(), Vec::new());
        for p in self.parts {
            match p {
                NormalizedContentPart::Text(t) => text.push_str(&t),
                NormalizedContentPart::Image(u)
                | NormalizedContentPart::DetailedImage { url: u, .. } => images.push(u),
                NormalizedContentPart::Placeholder(ph) => text.push_str(ph),
            }
        }
        (text, images)
    }
}

/// Validator and counter callback for inline image payloads.
pub type ImageValidatorFn = fn(&str, &mut usize) -> Result<String, ChatApiError>;

/// Per-family validation policy for wire message parsers.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
pub struct MessageParsePolicy {
    /// Maximum accepted message count (`usize::MAX` for unbounded).
    pub max_messages: usize,
    /// Accept `"model"` as an alias for `"assistant"`.
    pub allow_model_role: bool,
    /// Parse `image_url` / `input_image` / Anthropic `image` content parts.
    pub accept_images: bool,
    /// Reject image content parts on non-`user` messages.
    pub reject_non_user_images: bool,
    /// Reject unknown content part `type` values and non-string/non-array `content`.
    pub strict_content_parts: bool,
    /// Also accept a top-level `url` field on image content parts.
    pub allow_image_part_top_url: bool,
    /// Optional validator for tool/function names.
    pub validate_tool_name: Option<fn(&str) -> bool>,
    /// Optional validator and counter for inline image payloads.
    pub validate_image: Option<ImageValidatorFn>,
    /// Return `400 Bad Request` when a `tool_calls` entry is missing `name`.
    pub strict_tool_call_name: bool,
    /// Parse Responses `function_call` / `function_call_output` items strictly.
    pub strict_responses_items: bool,
    /// Reject empty string `input` on `/v1/responses`.
    pub require_non_empty_responses_string: bool,
    /// Fold Anthropic `thinking` blocks into text.
    pub fold_anthropic_thinking_into_text: bool,
    /// Emit deterministic `Placeholder` parts for omitted media attachments.
    pub emit_omitted_placeholders: bool,
    /// Preserve optional OpenAI/Responses `detail` hints via `DetailedImage`.
    pub capture_image_detail: bool,
    /// Merge consecutive Responses `function_call` items into the trailing assistant turn and
    /// ignore replayed `reasoning` items.
    pub qwen4_responses_mode: bool,
    /// Accept inline `system`/`developer` roles inside Anthropic `messages`.
    pub allow_anthropic_system_role: bool,
}

impl MessageParsePolicy {
    /// Lenient text-only policy used by `nemotron`, `mla_lm`, and `blueprint_lm`.
    pub const LENIENT_TEXT: Self = Self {
        max_messages: usize::MAX,
        allow_model_role: false,
        accept_images: false,
        reject_non_user_images: false,
        strict_content_parts: false,
        allow_image_part_top_url: false,
        validate_tool_name: None,
        validate_image: None,
        strict_tool_call_name: false,
        strict_responses_items: false,
        require_non_empty_responses_string: false,
        fold_anthropic_thinking_into_text: false,
        emit_omitted_placeholders: false,
        capture_image_detail: false,
        qwen4_responses_mode: false,
        allow_anthropic_system_role: false,
    };
}

fn parse_role(role: &str, allow_model: bool) -> Result<NormalizedRole, ChatApiError> {
    match role {
        "system" | "developer" => Ok(NormalizedRole::System),
        "user" => Ok(NormalizedRole::User),
        "assistant" => Ok(NormalizedRole::Assistant),
        "model" if allow_model => Ok(NormalizedRole::Assistant),
        "tool" => Ok(NormalizedRole::Tool),
        other => Err(ChatApiError::bad_request(format!(
            "unsupported message role `{other}`"
        ))),
    }
}

fn check_tool_name(p: &MessageParsePolicy, label: &str, name: &str) -> Result<(), ChatApiError> {
    if p.validate_tool_name.is_some_and(|f| !f(name)) {
        return Err(ChatApiError::bad_request(format!(
            "invalid {label} `{name}`"
        )));
    }
    Ok(())
}

fn parse_content_parts(
    content: Option<&Value>,
    p: &MessageParsePolicy,
    image_count: &mut usize,
) -> Result<(Vec<NormalizedContentPart>, bool), ChatApiError> {
    let (mut parts, mut has_image) = (Vec::new(), false);
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if !s.is_empty() => {
            parts.push(NormalizedContentPart::Text(s.clone()))
        }
        Some(Value::String(_)) => {}
        Some(Value::Array(raw)) => {
            if raw.len() > DEFAULT_MAX_CONTENT_PARTS
                && (p.strict_content_parts || p.accept_images || p.emit_omitted_placeholders)
            {
                return Err(ChatApiError::bad_request(format!(
                    "at most {DEFAULT_MAX_CONTENT_PARTS} content parts are accepted per message"
                )));
            }
            for part in raw {
                let kind = match part.get("type").and_then(Value::as_str) {
                    Some(k) => k,
                    None if p.strict_content_parts => {
                        return Err(ChatApiError::bad_request("content part missing `type`"));
                    }
                    None => "text",
                };
                match kind {
                    "image_url" | "input_image" | "image" if p.accept_images => {
                        let img_field = part.get("image_url");
                        let url = img_field
                            .and_then(extract_image_url)
                            .or_else(|| {
                                p.allow_image_part_top_url
                                    .then(|| part.get("url").and_then(Value::as_str))
                                    .flatten()
                            })
                            .ok_or_else(|| {
                                ChatApiError::bad_request(format!(
                                    "`{kind}` part missing `image_url`"
                                ))
                            })?;
                        let validated = match p.validate_image {
                            Some(v) => v(url, image_count)?,
                            None => url.trim().to_owned(),
                        };
                        has_image = true;
                        if p.capture_image_detail {
                            let detail = img_field
                                .and_then(|v| v.get("detail"))
                                .and_then(Value::as_str)
                                .or_else(|| part.get("detail").and_then(Value::as_str))
                                .map(str::to_owned);
                            parts.push(NormalizedContentPart::DetailedImage {
                                url: validated,
                                detail,
                            });
                        } else {
                            parts.push(NormalizedContentPart::Image(validated));
                        }
                    }
                    "image_url" | "input_image" | "image" if p.emit_omitted_placeholders => {
                        parts.push(NormalizedContentPart::Placeholder("[image omitted]"));
                    }
                    "input_audio" if p.emit_omitted_placeholders => {
                        parts.push(NormalizedContentPart::Placeholder("[audio omitted]"));
                    }
                    "file" | "document" | "input_file" if p.emit_omitted_placeholders => {
                        parts.push(NormalizedContentPart::Placeholder("[file omitted]"));
                    }
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = part.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            parts.push(NormalizedContentPart::Text(t.to_owned()));
                        }
                    }
                    "summary_text" | "reasoning_text" if p.emit_omitted_placeholders => {
                        if let Some(t) = part.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            parts.push(NormalizedContentPart::Text(t.to_owned()));
                        }
                    }
                    other if p.strict_content_parts => {
                        return Err(ChatApiError::bad_request(format!(
                            "unsupported content part type `{other}`"
                        )));
                    }
                    _ if p.emit_omitted_placeholders => {}
                    _ => {
                        if let Some(t) = part.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            parts.push(NormalizedContentPart::Text(t.to_owned()));
                        }
                    }
                }
            }
        }
        Some(_) if p.strict_content_parts => {
            return Err(ChatApiError::bad_request(
                "message content must be a string or content part array",
            ));
        }
        Some(other) => parts.push(NormalizedContentPart::Text(other.to_string())),
    }
    Ok((parts, has_image))
}

/// Parses OpenAI `/v1/chat/completions` `messages` into [`NormalizedMessage`] records.
///
/// # Errors
///
/// Returns `400 Bad Request` on validation or boundary violations configured by `p`.
pub fn parse_openai_messages(
    raw: &[Value],
    p: &MessageParsePolicy,
) -> Result<Vec<NormalizedMessage>, ChatApiError> {
    if p.max_messages < usize::MAX {
        validate_message_count(raw.len(), p.max_messages)?;
    } else if raw.is_empty() {
        return Err(ChatApiError::bad_request("messages must not be empty"));
    }
    let mut image_count = 0usize;
    let mut out = Vec::with_capacity(raw.len());
    for msg in raw {
        let role_str = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| ChatApiError::bad_request("message missing string `role`"))?;
        let role = parse_role(role_str, p.allow_model_role)?;
        let name = msg.get("name").and_then(Value::as_str).map(str::to_owned);
        if role == NormalizedRole::Tool
            && let Some(ref n) = name
        {
            check_tool_name(p, "tool message name", n)?;
        }
        let (parts, has_image) = parse_content_parts(msg.get("content"), p, &mut image_count)?;
        if has_image && p.reject_non_user_images && role != NormalizedRole::User {
            return Err(ChatApiError::bad_request(
                "image content parts are only supported on `user` messages",
            ));
        }
        let mut tool_calls = Vec::new();
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let f = tc.get("function").unwrap_or(tc);
                let tc_name = f.get("name").and_then(Value::as_str).unwrap_or("");
                if tc_name.is_empty() {
                    if p.strict_tool_call_name {
                        return Err(ChatApiError::bad_request("tool_call missing function name"));
                    }
                    continue;
                }
                check_tool_name(p, "tool_call function name", tc_name)?;
                tool_calls.push(NormalizedInboundToolCall {
                    id: tc.get("id").and_then(Value::as_str).map(str::to_owned),
                    name: tc_name.to_owned(),
                    arguments: f.get("arguments").cloned().unwrap_or(Value::Null),
                });
            }
        }
        out.push(NormalizedMessage {
            role,
            parts,
            reasoning: msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            tool_calls,
            tool_call_id: msg
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            name,
        });
    }
    Ok(out)
}

/// Parses OpenAI `/v1/responses` `(instructions, input)` into [`NormalizedMessage`] records.
///
/// # Errors
///
/// Returns `400 Bad Request` on invalid item shapes or policy violations.
pub fn parse_responses_messages(
    instructions: Option<&str>,
    input: &Value,
    p: &MessageParsePolicy,
) -> Result<Vec<NormalizedMessage>, ChatApiError> {
    let mut out = Vec::new();
    if let Some(sys) = instructions
        && !sys.trim().is_empty()
    {
        out.push(NormalizedMessage::text_msg(
            NormalizedRole::System,
            sys.to_owned(),
        ));
    }
    match input {
        Value::String(s) => {
            if p.require_non_empty_responses_string && s.is_empty() {
                return Err(ChatApiError::bad_request(
                    "responses input string must be non-empty",
                ));
            }
            out.push(NormalizedMessage::text_msg(NormalizedRole::User, s.clone()));
        }
        Value::Array(items) if !p.strict_responses_items => {
            out.extend(parse_openai_messages(items, p)?);
        }
        Value::Array(items) => {
            validate_message_count(items.len(), p.max_messages)?;
            let mut image_count = 0usize;
            for item in items {
                let obj = item.as_object().ok_or_else(|| {
                    ChatApiError::bad_request("responses input array items must be JSON objects")
                })?;
                let kind = obj.get("type").and_then(Value::as_str);
                match kind {
                    Some("function_call") => {
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|n| !n.is_empty())
                            .ok_or_else(|| {
                                ChatApiError::bad_request("function_call item missing `name`")
                            })?;
                        check_tool_name(p, "function_call name", name)?;
                        let tc = NormalizedInboundToolCall {
                            id: obj
                                .get("call_id")
                                .or_else(|| obj.get("id"))
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            name: name.to_owned(),
                            arguments: obj.get("arguments").cloned().unwrap_or(Value::Null),
                        };
                        if p.qwen4_responses_mode
                            && let Some(last) = out
                                .last_mut()
                                .filter(|m| m.role == NormalizedRole::Assistant)
                        {
                            last.tool_calls.push(tc);
                        } else {
                            out.push(NormalizedMessage {
                                role: NormalizedRole::Assistant,
                                tool_calls: vec![tc],
                                ..NormalizedMessage::default()
                            });
                        }
                    }
                    Some("function_call_output") => {
                        let name = obj.get("name").and_then(Value::as_str).map(str::to_owned);
                        if let Some(ref n) = name {
                            check_tool_name(p, "function_call_output name", n)?;
                        }
                        let call_id = obj
                            .get("call_id")
                            .and_then(Value::as_str)
                            .filter(|c| !c.is_empty())
                            .map(str::to_owned);
                        if p.qwen4_responses_mode && !p.accept_images && call_id.is_none() {
                            return Err(ChatApiError::bad_request(
                                "function_call_output item requires `call_id`",
                            ));
                        }
                        let (parts, _) =
                            parse_content_parts(obj.get("output"), p, &mut image_count)?;
                        out.push(NormalizedMessage {
                            role: NormalizedRole::Tool,
                            parts,
                            tool_call_id: call_id,
                            name,
                            ..NormalizedMessage::default()
                        });
                    }
                    Some("reasoning") if p.qwen4_responses_mode => {}
                    Some("message") | None
                        if obj.contains_key("role") || kind == Some("message") =>
                    {
                        let role = parse_role(
                            obj.get("role").and_then(Value::as_str).unwrap_or("user"),
                            p.allow_model_role,
                        )?;
                        let (parts, has_image) =
                            parse_content_parts(obj.get("content"), p, &mut image_count)?;
                        if has_image && p.reject_non_user_images && role != NormalizedRole::User {
                            return Err(ChatApiError::bad_request(
                                "input_image content parts are only supported on `user` messages",
                            ));
                        }
                        out.push(NormalizedMessage::with_parts(role, parts));
                    }
                    Some(_) if p.qwen4_responses_mode && p.accept_images => {}
                    Some(other) => {
                        return Err(ChatApiError::bad_request(format!(
                            "unsupported responses input item type `{other}`"
                        )));
                    }
                    None => {
                        return Err(ChatApiError::bad_request(
                            "responses input array item missing `role` or supported `type`",
                        ));
                    }
                }
            }
        }
        _ => {
            return Err(ChatApiError::bad_request(
                "input must be a string or array of items",
            ));
        }
    }
    Ok(out)
}

/// Parses Anthropic `(system, messages)` into [`NormalizedMessage`] records.
///
/// # Errors
///
/// Returns `400 Bad Request` on invalid roles, images, or boundary violations.
pub fn parse_anthropic_as_messages(
    system: Option<&Value>,
    raw_messages: &[Value],
    p: &MessageParsePolicy,
) -> Result<Vec<NormalizedMessage>, ChatApiError> {
    let normalized = parse_anthropic_messages_ext(
        raw_messages,
        p.accept_images,
        p.validate_tool_name,
        p.allow_anthropic_system_role,
        p.emit_omitted_placeholders,
    )?;
    if p.max_messages < usize::MAX && normalized.len() > p.max_messages {
        return Err(ChatApiError::bad_request(format!(
            "messages length must be 1..={}",
            p.max_messages
        )));
    }
    let mut out = Vec::with_capacity(normalized.len() + 1);
    if let Some(sys) = extract_anthropic_system(system)? {
        out.push(NormalizedMessage::text_msg(NormalizedRole::System, sys));
    }
    let mut image_count = 0usize;
    for msg in normalized {
        let role = match msg.role {
            "assistant" => NormalizedRole::Assistant,
            "system" => NormalizedRole::System,
            _ => NormalizedRole::User,
        };
        let (mut parts, mut reasoning, mut tool_calls, mut saw_tool_result) =
            (Vec::new(), Option::<String>::None, Vec::new(), false);
        for block in msg.blocks {
            match block {
                NormalizedAnthropicBlock::Text(t) => parts.push(NormalizedContentPart::Text(t)),
                NormalizedAnthropicBlock::Thinking(t) => {
                    if p.fold_anthropic_thinking_into_text {
                        parts.push(NormalizedContentPart::Text(t));
                    } else if !t.is_empty() {
                        reasoning.get_or_insert_with(String::new).push_str(&t);
                    }
                }
                NormalizedAnthropicBlock::ToolUse { id, name, input } => {
                    tool_calls.push(NormalizedInboundToolCall {
                        id: Some(id),
                        name,
                        arguments: input,
                    });
                }
                NormalizedAnthropicBlock::ToolResult {
                    tool_use_id,
                    content,
                } => {
                    saw_tool_result = true;
                    if !parts.is_empty() || reasoning.is_some() || !tool_calls.is_empty() {
                        out.push(NormalizedMessage {
                            role,
                            parts: std::mem::take(&mut parts),
                            reasoning: reasoning.take(),
                            tool_calls: std::mem::take(&mut tool_calls),
                            ..NormalizedMessage::default()
                        });
                    }
                    let mut tm = NormalizedMessage::text_msg(NormalizedRole::Tool, content);
                    tm.tool_call_id = (!tool_use_id.is_empty()).then_some(tool_use_id);
                    out.push(tm);
                }
                NormalizedAnthropicBlock::ImageDataUri(uri) if p.accept_images => {
                    let validated = match p.validate_image {
                        Some(v) => v(&uri, &mut image_count)?,
                        None => uri,
                    };
                    parts.push(NormalizedContentPart::Image(validated));
                }
                NormalizedAnthropicBlock::ImageDataUri(_) => {}
                NormalizedAnthropicBlock::Placeholder(ph) => {
                    parts.push(NormalizedContentPart::Placeholder(ph));
                }
            }
        }
        if !parts.is_empty()
            || reasoning.is_some()
            || !tool_calls.is_empty()
            || (p.accept_images && !saw_tool_result)
        {
            out.push(NormalizedMessage {
                role,
                parts,
                reasoning,
                tool_calls,
                ..NormalizedMessage::default()
            });
        }
    }
    if out.is_empty() {
        return Err(ChatApiError::bad_request("messages must not be empty"));
    }
    Ok(out)
}
