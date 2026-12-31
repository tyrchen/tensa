//! Anthropic `/v1/messages` inbound message schemas and text/multimodal converters.
#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::{Value, json};
use tensa_qwen4::core::{
    ChatMessage, ChatToolCallMessage, ChatToolFunction, ImageAttachment, MultimodalChatMessage,
    MultimodalPart,
};

use crate::qwen4::{
    middleware::ApiError,
    routes::{MAX_CONTENT_PARTS, multimodal, push_multimodal_placeholder, push_text_part},
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicTextBlock {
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
pub(super) struct AnthropicMessage {
    role: String,
    content: AnthropicContent,
}

impl AnthropicMessage {
    pub(super) fn has_raw_images(&self) -> bool {
        matches!(
            self.content,
            AnthropicContent::Blocks(ref bs)
                if bs.iter().any(|b| matches!(b, AnthropicContentBlock::Image { .. }))
        )
    }
}

fn extract_system_text(system: Option<AnthropicSystem>) -> Option<String> {
    let sys_text = match system? {
        AnthropicSystem::Text(s) => s,
        AnthropicSystem::Blocks(bs) => bs
            .into_iter()
            .map(|b| b.text)
            .collect::<Vec<_>>()
            .join("\n"),
    };
    (!sys_text.is_empty()).then_some(sys_text)
}

fn normalize_anthropic_role(role: String) -> Result<String, ApiError> {
    match role.as_str() {
        "user" | "assistant" => Ok(role),
        // Newer Claude Code builds occasionally emit inline `system`/`developer` messages inside
        // the Anthropic `messages` array; accept them cleanly while rejecting hostile strings.
        "system" | "developer" => Ok("system".to_owned()),
        other => Err(ApiError::bad_request(format!(
            "unsupported message role `{other}` (Anthropic Messages accepts `user`, `assistant`, \
             `system`, or `developer`)"
        ))),
    }
}

fn flatten_tool_result(content: Option<AnthropicToolResultContent>, is_error: bool) -> String {
    let mut tr_text = match content {
        None => String::new(),
        Some(AnthropicToolResultContent::Text(s)) => s,
        Some(AnthropicToolResultContent::Blocks(bs)) => {
            let mut buf = String::new();
            let mut tr_after = false;
            for blk in bs {
                match blk.kind.as_str() {
                    "image" => {
                        push_multimodal_placeholder(&mut buf, &mut tr_after, "[image omitted]");
                    }
                    "document" => {
                        push_multimodal_placeholder(&mut buf, &mut tr_after, "[document omitted]");
                    }
                    _ => push_text_part(&mut buf, &mut tr_after, &blk.text),
                }
            }
            buf
        }
    };
    if is_error && !tr_text.starts_with("[Tool Error]") {
        tr_text = format!("[Tool Error]\n{tr_text}");
    }
    tr_text
}

pub(super) fn convert_anthropic_messages(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(messages.len().saturating_add(1));
    if let Some(sys_text) = extract_system_text(system) {
        out.push(ChatMessage {
            role: "system".to_owned(),
            content: sys_text,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }

    for msg in messages {
        let role = normalize_anthropic_role(msg.role)?;
        match msg.content {
            AnthropicContent::Text(s) => {
                out.push(ChatMessage {
                    role,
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
                // stay immediately adjacent to the preceding assistant `tool_calls`.
                let mut text = String::new();
                let mut thinking = String::new();
                let mut tool_calls = Vec::new();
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
                            push_text_part(&mut text, &mut after_placeholder, &t);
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
                            out.push(ChatMessage {
                                role: "tool".to_owned(),
                                content: flatten_tool_result(content, is_error),
                                reasoning_content: None,
                                tool_calls: Vec::new(),
                                tool_call_id: Some(tool_use_id),
                            });
                        }
                        AnthropicContentBlock::Image { .. } => {
                            push_multimodal_placeholder(
                                &mut text,
                                &mut after_placeholder,
                                "[image omitted]",
                            );
                        }
                        AnthropicContentBlock::Document {} => {
                            push_multimodal_placeholder(
                                &mut text,
                                &mut after_placeholder,
                                "[document omitted]",
                            );
                        }
                        AnthropicContentBlock::Unsupported => {
                            push_multimodal_placeholder(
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

pub(super) fn convert_anthropic_messages_multimodal(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
) -> Result<(Vec<MultimodalChatMessage>, Vec<ImageAttachment>), ApiError> {
    let mut out = Vec::new();
    let mut attachments = Vec::new();

    if let Some(sys_text) = extract_system_text(system) {
        out.push(MultimodalChatMessage {
            role: "system".to_owned(),
            parts: vec![MultimodalPart::Text { text: sys_text }],
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        });
    }

    for msg in messages {
        let role = normalize_anthropic_role(msg.role)?;
        match msg.content {
            AnthropicContent::Text(s) => {
                out.push(MultimodalChatMessage {
                    role,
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
                            let tr_text = flatten_tool_result(content, is_error);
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
                            let att = multimodal::validate_anthropic_base64_image(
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
