//! OpenAI `/v1/chat/completions` inbound message schemas and text/multimodal converters.
#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, ImageAttachment, ImageDetail,
    MultimodalChatMessage, MultimodalPart,
};

use crate::qwen4::{
    middleware::ApiError,
    routes::{
        MAX_CONTENT_PARTS, multimodal, push_multimodal_placeholder, push_text_part,
        validate_and_normalize_openai_role,
    },
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OpenAiImageUrlSpec {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenAiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<OpenAiImageUrlSpec>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenAiToolCall {
    #[serde(default)]
    id: Option<String>,
    function: OpenAiToolFunction,
}

#[derive(Debug, Deserialize)]
struct OpenAiToolFunction {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
pub(super) struct OpenAiMessage {
    role: String,
    #[serde(default)]
    content: Option<OpenAiContent>,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<OpenAiToolCall>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

impl OpenAiMessage {
    pub(super) fn has_raw_images(&self) -> bool {
        matches!(
            self.content,
            Some(OpenAiContent::Parts(ref parts))
                if parts.iter().any(|p| matches!(p.kind.as_str(), "image_url" | "image"))
        )
    }
}

fn convert_inbound_tool_calls(raw: Vec<OpenAiToolCall>) -> Vec<ChatToolCallMessage> {
    let mut tool_calls = Vec::with_capacity(raw.len());
    for tc in raw {
        let arguments = match tc.function.arguments {
            Value::String(s) => match serde_json::from_str::<Value>(&s) {
                Ok(Value::Object(map)) => Value::Object(map),
                Ok(other) => json!({ "value": other }),
                Err(_) if s.trim().is_empty() => json!({}),
                Err(_) => json!({ "raw": s }),
            },
            Value::Object(map) => Value::Object(map),
            _ => json!({}),
        };
        tool_calls.push(ChatToolCallMessage {
            id: tc.id,
            function: ChatToolFunction {
                name: tc.function.name,
                arguments,
            },
        });
    }
    tool_calls
}

pub(super) fn convert_messages_multimodal(
    raw: Vec<OpenAiMessage>,
) -> Result<(Vec<MultimodalChatMessage>, Vec<ImageAttachment>), ApiError> {
    let mut out = Vec::with_capacity(raw.len());
    let mut attachments = Vec::new();
    for m in raw {
        let role = validate_and_normalize_openai_role(&m.role)?;
        let mut parts = Vec::new();
        match m.content {
            None => {}
            Some(OpenAiContent::Text(s)) => {
                if !s.is_empty() {
                    parts.push(MultimodalPart::Text { text: s });
                }
            }
            Some(OpenAiContent::Parts(raw_parts)) => {
                if raw_parts.len() > MAX_CONTENT_PARTS {
                    return Err(ApiError::bad_request(format!(
                        "message content parts length must be <= {MAX_CONTENT_PARTS}"
                    )));
                }
                for p in raw_parts {
                    match p.kind.as_str() {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = p.text
                                && !t.is_empty()
                            {
                                parts.push(MultimodalPart::Text { text: t });
                            }
                        }
                        "image_url" | "image" => {
                            let spec = p.image_url.ok_or_else(|| {
                                ApiError::bad_request(
                                    "image_url content part requires an `image_url` field",
                                )
                            })?;
                            let (url, detail) = match spec {
                                OpenAiImageUrlSpec::Url(u) => (u, ImageDetail::Auto),
                                OpenAiImageUrlSpec::Object { url, detail } => {
                                    let d = match detail {
                                        Some(ref s) => s
                                            .parse::<ImageDetail>()
                                            .map_err(|e| ApiError::bad_request(e.to_string()))?,
                                        None => ImageDetail::Auto,
                                    };
                                    (url, d)
                                }
                            };
                            let att = multimodal::validate_image_url_or_data(&url, detail)?;
                            attachments.push(att);
                            parts.push(MultimodalPart::Image);
                        }
                        "input_audio" => {
                            parts.push(MultimodalPart::Text {
                                text: "[audio omitted]\n".to_owned(),
                            });
                        }
                        "file" | "document" => {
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
            reasoning_content: m.reasoning_content,
            tool_calls: convert_inbound_tool_calls(m.tool_calls),
            tool_call_id: m.tool_call_id,
        });
    }
    Ok((out, attachments))
}

pub(super) fn convert_messages(raw: Vec<OpenAiMessage>) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(raw.len());
    for m in raw {
        let role = validate_and_normalize_openai_role(&m.role)?;
        let content = match m.content {
            None => String::new(),
            Some(OpenAiContent::Text(s)) => s,
            Some(OpenAiContent::Parts(parts)) => {
                if parts.len() > MAX_CONTENT_PARTS {
                    return Err(ApiError::bad_request(format!(
                        "message content parts length must be <= {MAX_CONTENT_PARTS}"
                    )));
                }
                let mut joined = String::new();
                let mut after_placeholder = false;
                for p in parts {
                    match p.kind.as_str() {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = p.text {
                                push_text_part(&mut joined, &mut after_placeholder, &t);
                            }
                        }
                        "image_url" | "image" => {
                            push_multimodal_placeholder(
                                &mut joined,
                                &mut after_placeholder,
                                "[image omitted]",
                            );
                        }
                        "input_audio" => {
                            push_multimodal_placeholder(
                                &mut joined,
                                &mut after_placeholder,
                                "[audio omitted]",
                            );
                        }
                        "file" | "document" => {
                            push_multimodal_placeholder(
                                &mut joined,
                                &mut after_placeholder,
                                "[file omitted]",
                            );
                        }
                        _ => {}
                    }
                }
                joined
            }
        };
        out.push(ChatMessage {
            role,
            content,
            reasoning_content: m.reasoning_content,
            tool_calls: convert_inbound_tool_calls(m.tool_calls),
            tool_call_id: m.tool_call_id,
        });
    }
    Ok(out)
}
