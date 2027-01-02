//! Qwen4 message lowering on top of [`crate::chat_runtime::messages`] for OpenAI Chat,
//! OpenAI Responses, and Anthropic Messages endpoints (both plain-text and native vision).
#![forbid(unsafe_code)]

use serde_json::{Value, json};
use tensa_qwen4::core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, ImageAttachment, ImageDetail,
    MAX_CHAT_MESSAGES, MultimodalChatMessage, MultimodalPart,
};

use crate::{
    chat_runtime::messages::{
        MessageParsePolicy, NormalizedContentPart, NormalizedInboundToolCall, NormalizedMessage,
        NormalizedRole, parse_anthropic_as_messages, parse_openai_messages,
        parse_responses_messages,
    },
    qwen4::{middleware::ApiError, routes::multimodal},
};

/// Result of converting OpenAI, Responses, or Anthropic messages in plain or native-vision mode.
pub(crate) enum ConvertedMessages {
    Plain(Vec<ChatMessage>),
    Multimodal(Vec<MultimodalChatMessage>, Vec<ImageAttachment>),
}

const fn qwen4_parse_policy(native_vision: bool) -> MessageParsePolicy {
    MessageParsePolicy {
        max_messages: MAX_CHAT_MESSAGES,
        accept_images: native_vision,
        strict_tool_call_name: true,
        strict_responses_items: true,
        require_non_empty_responses_string: true,
        emit_omitted_placeholders: true,
        capture_image_detail: native_vision,
        qwen4_responses_mode: true,
        allow_anthropic_system_role: true,
        ..MessageParsePolicy::LENIENT_TEXT
    }
}

/// Returns `true` if any message/item contains raw image content parts matching `kinds`.
pub(crate) fn any_raw_images(items: &[Value], kinds: &[&str]) -> bool {
    items.iter().any(|item| {
        item.get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|p| {
                    p.get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|k| kinds.contains(&k))
                })
            })
    })
}

fn lower_tool_calls(
    raw: Vec<NormalizedInboundToolCall>,
    keep_raw_on_err: bool,
) -> Vec<ChatToolCallMessage> {
    raw.into_iter()
        .map(|tc| {
            let arguments = match tc.arguments {
                Value::String(s) => match serde_json::from_str::<Value>(&s) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    Ok(other) if keep_raw_on_err => json!({ "value": other }),
                    Err(_) if keep_raw_on_err && !s.trim().is_empty() => json!({ "raw": s }),
                    _ => json!({}),
                },
                Value::Object(map) => Value::Object(map),
                _ => json!({}),
            };
            ChatToolCallMessage {
                id: tc.id,
                function: ChatToolFunction {
                    name: tc.name,
                    arguments,
                },
            }
        })
        .collect()
}

fn role_str(role: NormalizedRole) -> String {
    match role {
        NormalizedRole::System => "system",
        NormalizedRole::User => "user",
        NormalizedRole::Assistant => "assistant",
        NormalizedRole::Tool => "tool",
    }
    .to_owned()
}

fn lower_qwen4_messages(
    msgs: Vec<NormalizedMessage>,
    native_vision: bool,
    keep_raw_tool_args: bool,
) -> Result<ConvertedMessages, ApiError> {
    if !native_vision {
        let plain = msgs
            .into_iter()
            .map(|m| {
                let (mut content, mut after_ph) = (String::new(), false);
                for p in m.parts {
                    match p {
                        NormalizedContentPart::Text(t) if !t.is_empty() => {
                            if after_ph && !t.starts_with('\n') && !content.ends_with('\n') {
                                content.push('\n');
                            }
                            content.push_str(&t);
                            after_ph = false;
                        }
                        NormalizedContentPart::Text(_) => {}
                        NormalizedContentPart::Placeholder(ph) => {
                            if !content.is_empty() && !content.ends_with('\n') {
                                content.push('\n');
                            }
                            content.push_str(ph);
                            after_ph = true;
                        }
                        NormalizedContentPart::Image(_)
                        | NormalizedContentPart::DetailedImage { .. } => {
                            if !content.is_empty() && !content.ends_with('\n') {
                                content.push('\n');
                            }
                            content.push_str("[image omitted]");
                            after_ph = true;
                        }
                    }
                }
                ChatMessage {
                    role: role_str(m.role),
                    content,
                    reasoning_content: m.reasoning,
                    tool_calls: lower_tool_calls(m.tool_calls, keep_raw_tool_args),
                    tool_call_id: m.tool_call_id,
                }
            })
            .collect();
        return Ok(ConvertedMessages::Plain(plain));
    }

    let mut mm = Vec::with_capacity(msgs.len());
    let mut attachments = Vec::new();
    for m in msgs {
        let mut parts = Vec::with_capacity(m.parts.len());
        for p in m.parts {
            match p {
                NormalizedContentPart::Text(t) if !t.is_empty() => {
                    parts.push(MultimodalPart::Text { text: t });
                }
                NormalizedContentPart::Text(_) => {}
                NormalizedContentPart::Placeholder(ph) => {
                    parts.push(MultimodalPart::Text {
                        text: format!("{ph}\n"),
                    });
                }
                NormalizedContentPart::Image(url) => {
                    attachments.push(multimodal::validate_image_url_or_data(
                        &url,
                        ImageDetail::Auto,
                    )?);
                    parts.push(MultimodalPart::Image);
                }
                NormalizedContentPart::DetailedImage { url, detail } => {
                    let det = match detail {
                        Some(ref s) => s
                            .parse::<ImageDetail>()
                            .map_err(|e| ApiError::bad_request(e.to_string()))?,
                        None => ImageDetail::Auto,
                    };
                    attachments.push(multimodal::validate_image_url_or_data(&url, det)?);
                    parts.push(MultimodalPart::Image);
                }
            }
        }
        mm.push(MultimodalChatMessage {
            role: role_str(m.role),
            parts,
            reasoning_content: m.reasoning,
            tool_calls: lower_tool_calls(m.tool_calls, keep_raw_tool_args),
            tool_call_id: m.tool_call_id,
        });
    }
    Ok(ConvertedMessages::Multimodal(mm, attachments))
}

pub(crate) fn convert_openai_messages(
    raw: &[Value],
    native_vision: bool,
) -> Result<ConvertedMessages, ApiError> {
    let parsed = parse_openai_messages(raw, &qwen4_parse_policy(native_vision))?;
    lower_qwen4_messages(parsed, native_vision, true)
}

pub(crate) fn convert_responses_input(
    instructions: Option<String>,
    input: &Value,
    is_continuation: bool,
    native_vision: bool,
) -> Result<ConvertedMessages, ApiError> {
    let inst = (!is_continuation || native_vision)
        .then_some(instructions)
        .flatten();
    let parsed =
        parse_responses_messages(inst.as_deref(), input, &qwen4_parse_policy(native_vision))?;
    if parsed.is_empty() || parsed.len() > MAX_CHAT_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "input must resolve to 1..={MAX_CHAT_MESSAGES} messages"
        )));
    }
    lower_qwen4_messages(parsed, native_vision, false)
}

pub(crate) fn convert_anthropic_messages(
    system: Option<&Value>,
    messages: &[Value],
    native_vision: bool,
) -> Result<ConvertedMessages, ApiError> {
    let parsed = parse_anthropic_as_messages(system, messages, &qwen4_parse_policy(native_vision))?;
    lower_qwen4_messages(parsed, native_vision, false)
}
