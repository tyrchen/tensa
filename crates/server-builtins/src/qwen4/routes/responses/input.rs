//! OpenAI `/v1/responses` inbound item schemas and text/multimodal input converters.
#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, ImageAttachment, ImageDetail,
    MAX_CHAT_MESSAGES, MultimodalChatMessage, MultimodalPart,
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
pub(super) enum ResponsesInput {
    Text(String),
    Items(Vec<ResponsesInputItem>),
}

impl ResponsesInput {
    pub(super) fn has_raw_images(&self) -> bool {
        matches!(
            self,
            Self::Items(items)
                if items.iter().any(|it| matches!(
                    it.content,
                    Some(ResponsesContent::Parts(ref parts))
                        if parts.iter().any(|p| matches!(p.kind.as_str(), "input_image" | "image_url" | "image"))
                ))
        )
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum ResponsesContent {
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
pub(super) struct ResponsesContentPart {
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
pub(super) struct ResponsesInputItem {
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
                            push_text_part(&mut out, &mut after_placeholder, &t);
                        }
                    }
                    "input_image" | "image_url" | "image" => {
                        push_multimodal_placeholder(
                            &mut out,
                            &mut after_placeholder,
                            "[image omitted]",
                        );
                    }
                    "input_audio" => {
                        push_multimodal_placeholder(
                            &mut out,
                            &mut after_placeholder,
                            "[audio omitted]",
                        );
                    }
                    "input_file" | "file" | "document" => {
                        push_multimodal_placeholder(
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

fn parse_function_call_item(item: ResponsesInputItem) -> Result<ChatToolCallMessage, ApiError> {
    let name = item
        .name
        .filter(|n| !n.is_empty())
        .ok_or_else(|| ApiError::bad_request("function_call item requires `name`"))?;
    let arguments = match item.arguments {
        Some(Value::String(s)) => serde_json::from_str(&s).unwrap_or_else(|_| json!({})),
        Some(Value::Object(map)) => Value::Object(map),
        _ => json!({}),
    };
    Ok(ChatToolCallMessage {
        id: item.call_id,
        function: ChatToolFunction { name, arguments },
    })
}

pub(super) fn convert_responses_input_multimodal(
    instructions: Option<String>,
    input: ResponsesInput,
) -> Result<(Vec<MultimodalChatMessage>, Vec<ImageAttachment>), ApiError> {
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
                                            let att = multimodal::validate_image_url_or_data(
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
                        let tc = parse_function_call_item(item)?;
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

pub(super) fn convert_responses_input(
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
                        let tc = parse_function_call_item(item)?;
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
