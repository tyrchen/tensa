//! Gemma 4 chat prompt formatting, tool-schema serialization, and multimodal image preparation
//! (`clade:DES-479`).

use std::sync::{Arc, atomic::AtomicBool};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tensa_gemma4_backbone::{
    CacheToken, Gemma4ModelConfig, MAX_IMAGE_BYTES, PreparedImage, decode_and_prepare_image,
};
use tokenizers::Tokenizer;

use crate::{
    channel::{GEMMA_QUOTE, is_valid_tool_name},
    error::{Error, Result},
};

/// Conservative maximum context length shared across Gemma 4 chat and server routes.
pub const MAX_CONTEXT_TOKENS: usize = 131_072;

/// Maximum number of images accepted across all turns in a single prompt.
pub const MAX_IMAGES: usize = 4;

/// Maximum base64 character length for one image (16 MiB decoded + data URI prefix).
pub const MAX_IMAGE_CHARS: usize = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 128;

/// Maximum length of one tool description or parameter string.
const MAX_TOOL_SCHEMA_BYTES: usize = 64 * 1024;

/// Maximum number of tool definitions per request.
pub const MAX_TOOLS: usize = 128;

/// One chat message accepted by the Gemma 4 formatter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Role (`system`, `developer`, `user`, `assistant`, `model`, or `tool`).
    pub role: String,
    /// Plain text or ordered text/image/control parts.
    pub content: ChatContent,
}

/// Chat message content in wire order.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    /// Plain text content (never matches special control tokens).
    Text(String),
    /// Interleaved parts.
    Parts(Vec<ContentPart>),
}

/// One segment inside a multipart chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ContentPart {
    /// Literal user/assistant text (encoded without matching special control tokens).
    Text(String),
    /// Inline base64 image or `data:image/...;base64,...` URI.
    Image(String),
    /// Trusted Gemma 4 special control token (e.g. `<|tool>`, `<tool|>`, `<|"|>`, `<|think|>`).
    Control(String),
}

/// Tool/function declaration serialized into Gemma 4's native `<|tool>declaration:...<tool|>`
/// system header.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Function name (`[A-Za-z0-9_.-]{1,128}`).
    pub name: String,
    /// Optional human description.
    #[serde(default)]
    pub description: String,
    /// Optional JSON Schema parameters object.
    #[serde(default)]
    pub parameters: Option<Value>,
}

/// Tokenized prompt + prepared images + per-request controls ready for generation.
#[derive(Debug)]
pub struct PreparedPrompt {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) cache_tokens: Vec<CacheToken>,
    pub(crate) images: Vec<PreparedImage>,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) seed: Option<u64>,
    pub(crate) has_channels: bool,
}

impl PreparedPrompt {
    /// Total prompt token count including template controls and image soft-token placeholders.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_ids.len()
    }

    /// Number of prepared images embedded in this prompt.
    #[must_use]
    pub const fn image_count(&self) -> usize {
        self.images.len()
    }

    /// Tokenized prompt IDs including template controls and image soft-token placeholders.
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Cache-key tokens aligned 1:1 with [`Self::token_ids`] for KV prefix matching.
    #[must_use]
    pub fn cache_tokens(&self) -> &[CacheToken] {
        &self.cache_tokens
    }

    /// Per-request cooperative cancellation signal.
    #[must_use]
    pub const fn cancel_flag(&self) -> &Arc<AtomicBool> {
        &self.cancel
    }

    /// Optional deterministic RNG seed attached to this request.
    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Attaches a per-request cancellation signal and optional deterministic RNG seed.
    #[must_use]
    pub fn with_controls(mut self, cancel: Arc<AtomicBool>, seed: Option<u64>) -> Self {
        self.cancel = cancel;
        self.seed = seed;
        self
    }

    pub(crate) fn from_parts(
        token_ids: Vec<u32>,
        cache_tokens: Vec<CacheToken>,
        images: Vec<PreparedImage>,
    ) -> Self {
        Self {
            token_ids,
            cache_tokens,
            images,
            cancel: Arc::default(),
            seed: None,
            has_channels: false,
        }
    }
}

/// Formats and tokenizes raw completion text (`<bos>` + plain text, no chat turns).
///
/// # Errors
///
/// Returns [`Error`] if `<bos>` is missing or tokenization fails.
pub fn prepare_completion_prompt(tokenizer: &Tokenizer, text: &str) -> Result<PreparedPrompt> {
    let bos = special_token_id(tokenizer, "<bos>")?;
    let mut token_ids = vec![bos];
    append_plain_tokens(tokenizer, &mut token_ids, text)?;
    let cache_tokens = token_ids.iter().copied().map(CacheToken::Text).collect();
    Ok(PreparedPrompt::from_parts(
        token_ids,
        cache_tokens,
        Vec::new(),
    ))
}

/// Formats and tokenizes a Gemma 4 chat history with optional tool declarations, thinking mode,
/// and inline images.
///
/// # Errors
///
/// Returns [`Error`] on empty messages, invalid tool schemas, invalid/oversized images, missing
/// vision tower, or tokenizer failures.
pub fn prepare_chat_prompt(
    tokenizer: &Tokenizer,
    config: &Gemma4ModelConfig,
    supports_images: bool,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    enable_thinking: bool,
) -> Result<PreparedPrompt> {
    if messages.is_empty() {
        return Err(Error::InvalidInput("messages must not be empty".to_owned()));
    }
    if tools.len() > MAX_TOOLS {
        return Err(Error::InvalidInput(format!(
            "at most {MAX_TOOLS} tools are accepted"
        )));
    }

    let bos = special_token_id(tokenizer, "<bos>")?;
    let turn_open = special_token_id(tokenizer, "<|turn>")?;
    let turn_close = special_token_id(tokenizer, "<turn|>")?;

    let mut token_ids = vec![bos];
    let mut cache_tokens = vec![CacheToken::Text(bos)];
    let mut images: Vec<PreparedImage> = Vec::new();

    // Synthesize leading system turn if tools or thinking are enabled and no system turn leads.
    let has_leading_system = messages
        .first()
        .is_some_and(|m| matches!(m.role.as_str(), "system" | "developer"));

    if (!tools.is_empty() || enable_thinking) && !has_leading_system {
        push_token(&mut token_ids, &mut cache_tokens, turn_open);
        push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, "system\n")?;
        if enable_thinking {
            let think_id = special_token_id(tokenizer, "<|think|>")?;
            push_token(&mut token_ids, &mut cache_tokens, think_id);
            push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, "\n")?;
        }
        append_tool_declarations(tokenizer, &mut token_ids, &mut cache_tokens, tools)?;
        push_token(&mut token_ids, &mut cache_tokens, turn_close);
        push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, "\n")?;
    }

    for (idx, msg) in messages.iter().enumerate() {
        let gemma_role = match msg.role.as_str() {
            "system" | "developer" => "system",
            "user" | "tool" => "user",
            "assistant" | "model" => "model",
            other => {
                return Err(Error::InvalidInput(format!(
                    "unsupported chat role `{other}`"
                )));
            }
        };
        push_token(&mut token_ids, &mut cache_tokens, turn_open);
        push_plain_with_cache(
            tokenizer,
            &mut token_ids,
            &mut cache_tokens,
            &format!("{gemma_role}\n"),
        )?;

        if idx == 0 && has_leading_system && enable_thinking {
            let think_id = special_token_id(tokenizer, "<|think|>")?;
            push_token(&mut token_ids, &mut cache_tokens, think_id);
            push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, "\n")?;
        }

        match &msg.content {
            ChatContent::Text(t) => {
                push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, t)?;
            }
            ChatContent::Parts(parts) => {
                for part in parts {
                    match part {
                        ContentPart::Text(t) => {
                            push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, t)?;
                        }
                        ContentPart::Control(tok) => {
                            let id = special_token_id(tokenizer, tok)?;
                            push_token(&mut token_ids, &mut cache_tokens, id);
                        }
                        ContentPart::Image(data) => {
                            let mut img =
                                prepare_one_image(config, supports_images, data, images.len())?;
                            let digest = image_digest_lo(&img);
                            push_token(&mut token_ids, &mut cache_tokens, config.boi_token_id);
                            img.span_start = token_ids.len();
                            for patch_idx in 0..img.num_soft_tokens {
                                token_ids.push(config.image_token_id);
                                cache_tokens.push(CacheToken::ImageSoft {
                                    digest_lo: digest,
                                    patch_idx: u32::try_from(patch_idx).unwrap_or(u32::MAX),
                                });
                            }
                            push_token(&mut token_ids, &mut cache_tokens, config.eoi_token_id);
                            images.push(img);
                        }
                    }
                }
            }
        }

        if idx == 0 && has_leading_system {
            append_tool_declarations(tokenizer, &mut token_ids, &mut cache_tokens, tools)?;
        }

        push_token(&mut token_ids, &mut cache_tokens, turn_close);
        push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, "\n")?;
    }

    // Open the assistant generation turn.
    push_token(&mut token_ids, &mut cache_tokens, turn_open);
    push_plain_with_cache(tokenizer, &mut token_ids, &mut cache_tokens, "model\n")?;

    if token_ids.len() > MAX_CONTEXT_TOKENS {
        return Err(Error::InvalidInput(format!(
            "rendered prompt length {} exceeds {MAX_CONTEXT_TOKENS} token context limit",
            token_ids.len()
        )));
    }

    let mut prompt = PreparedPrompt::from_parts(token_ids, cache_tokens, images);
    prompt.has_channels = enable_thinking || !tools.is_empty();
    Ok(prompt)
}

fn prepare_one_image(
    config: &Gemma4ModelConfig,
    supports_images: bool,
    data: &str,
    existing_count: usize,
) -> Result<PreparedImage> {
    if existing_count >= MAX_IMAGES || data.len() > MAX_IMAGE_CHARS {
        return Err(Error::InvalidInput(format!(
            "at most {MAX_IMAGES} images of {MAX_IMAGE_BYTES} bytes each are accepted"
        )));
    }
    let Some(vcfg) = config.vision.as_ref().filter(|_| supports_images) else {
        return Err(Error::InvalidInput(
            "vision is disabled or this checkpoint has no vision tower".to_owned(),
        ));
    };
    if vcfg.patch_size == 0
        || vcfg.pooling_kernel_size == 0
        || !(1..=512).contains(&vcfg.default_output_length)
    {
        return Err(Error::InvalidInput(
            "unsupported Gemma 4 vision geometry".to_owned(),
        ));
    }
    Ok(decode_and_prepare_image(
        data,
        vcfg.patch_size,
        vcfg.pooling_kernel_size,
        vcfg.default_output_length,
    )?)
}

fn image_digest_lo(img: &PreparedImage) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&(img.patch_w as u64).to_le_bytes());
    h.update(&(img.patch_h as u64).to_le_bytes());
    for v in &img.patches_bf16 {
        h.update(&v.to_le_bytes());
    }
    let bytes = h.finalize();
    let b = bytes.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn append_tool_declarations(
    tokenizer: &Tokenizer,
    token_ids: &mut Vec<u32>,
    cache_tokens: &mut Vec<CacheToken>,
    tools: &[ToolDefinition],
) -> Result<()> {
    if tools.is_empty() {
        return Ok(());
    }
    let tool_open = special_token_id(tokenizer, "<|tool>")?;
    let tool_close = special_token_id(tokenizer, "<tool|>")?;
    let quote = special_token_id(tokenizer, GEMMA_QUOTE)?;

    for tool in tools {
        if !is_valid_tool_name(&tool.name) {
            return Err(Error::InvalidInput(format!(
                "invalid tool name `{}`",
                tool.name
            )));
        }
        let mut parts = Vec::new();
        parts.push(ContentPart::Control("<|tool>".to_owned()));
        parts.push(ContentPart::Text(format!("declaration:{}{{", tool.name)));
        let mut first = true;
        if !tool.description.is_empty() {
            if tool.description.len() > MAX_TOOL_SCHEMA_BYTES {
                return Err(Error::InvalidInput(
                    "tool description exceeds byte limit".to_owned(),
                ));
            }
            parts.push(ContentPart::Text("description:".to_owned()));
            push_native_value(&mut parts, &Value::String(tool.description.clone()));
            first = false;
        }
        if let Some(params) = &tool.parameters {
            let sanitized = sanitize_schema_node(params);
            let encoded = serde_json::to_string(&sanitized)
                .map_err(|e| Error::InvalidInput(format!("invalid tool schema: {e}")))?;
            if encoded.len() > MAX_TOOL_SCHEMA_BYTES {
                return Err(Error::InvalidInput(
                    "tool parameter schema exceeds byte limit".to_owned(),
                ));
            }
            if !first {
                parts.push(ContentPart::Text(",".to_owned()));
            }
            parts.push(ContentPart::Text("parameters:".to_owned()));
            push_native_value(&mut parts, &sanitized);
        }
        parts.push(ContentPart::Text("}".to_owned()));
        parts.push(ContentPart::Control("<tool|>".to_owned()));

        for part in parts {
            match part {
                ContentPart::Text(t) => {
                    push_plain_with_cache(tokenizer, token_ids, cache_tokens, &t)?;
                }
                ContentPart::Control(tok) => {
                    let id = match tok.as_str() {
                        "<|tool>" => tool_open,
                        "<tool|>" => tool_close,
                        GEMMA_QUOTE => quote,
                        other => special_token_id(tokenizer, other)?,
                    };
                    push_token(token_ids, cache_tokens, id);
                }
                ContentPart::Image(_) => {}
            }
        }
    }
    Ok(())
}

/// Encodes a JSON value into Gemma 4 native syntax (`<|"|>` quoted strings, dict-sorted keys).
pub fn push_native_value(parts: &mut Vec<ContentPart>, value: &Value) {
    match value {
        Value::String(s) => {
            parts.push(ContentPart::Control(GEMMA_QUOTE.to_owned()));
            parts.push(ContentPart::Text(s.clone()));
            parts.push(ContentPart::Control(GEMMA_QUOTE.to_owned()));
        }
        Value::Object(obj) => {
            parts.push(ContentPart::Text("{".to_owned()));
            let mut pairs: Vec<(&String, &Value)> = obj.iter().collect();
            pairs.sort_unstable_by_key(|(k, _)| *k);
            for (i, (k, v)) in pairs.into_iter().enumerate() {
                if i > 0 {
                    parts.push(ContentPart::Text(",".to_owned()));
                }
                parts.push(ContentPart::Text(format!("{k}:")));
                push_native_value(parts, v);
            }
            parts.push(ContentPart::Text("}".to_owned()));
        }
        Value::Array(arr) => {
            parts.push(ContentPart::Text("[".to_owned()));
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    parts.push(ContentPart::Text(",".to_owned()));
                }
                push_native_value(parts, v);
            }
            parts.push(ContentPart::Text("]".to_owned()));
        }
        other => parts.push(ContentPart::Text(other.to_string())),
    }
}

fn sanitize_schema_node(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };
    let mut out = Map::new();
    if let Some(desc) = obj
        .get("description")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.insert("description".to_owned(), Value::String(desc.to_owned()));
    }
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        out.insert("enum".to_owned(), Value::Array(enum_vals.clone()));
    }
    if let Some(items) = obj.get("items") {
        out.insert("items".to_owned(), sanitize_schema_node(items));
    }
    if let Some(props) = obj.get("properties").and_then(Value::as_object) {
        let mut clean = Map::new();
        for (k, v) in props {
            clean.insert(k.clone(), sanitize_schema_node(v));
        }
        out.insert("properties".to_owned(), Value::Object(clean));
    }
    if let Some(req) = obj.get("required").and_then(Value::as_array) {
        out.insert("required".to_owned(), Value::Array(req.clone()));
    }
    if let Some(ty) = obj.get("type") {
        match ty {
            Value::String(s) => {
                out.insert("type".to_owned(), Value::String(s.to_ascii_uppercase()));
            }
            Value::Array(items) => {
                let mut nullable = false;
                let mut types = Vec::new();
                for item in items {
                    if let Some(s) = item.as_str() {
                        if s.eq_ignore_ascii_case("null") {
                            nullable = true;
                        } else {
                            types.push(Value::String(s.to_ascii_uppercase()));
                        }
                    }
                }
                if types.len() == 1 {
                    if let Some(single) = types.into_iter().next() {
                        out.insert("type".to_owned(), single);
                    }
                } else if !types.is_empty() {
                    out.insert("type".to_owned(), Value::Array(types));
                }
                if nullable {
                    out.insert("nullable".to_owned(), Value::Bool(true));
                }
            }
            _ => {}
        }
    }
    Value::Object(out)
}

fn push_token(token_ids: &mut Vec<u32>, cache_tokens: &mut Vec<CacheToken>, id: u32) {
    token_ids.push(id);
    cache_tokens.push(CacheToken::Text(id));
}

fn push_plain_with_cache(
    tokenizer: &Tokenizer,
    token_ids: &mut Vec<u32>,
    cache_tokens: &mut Vec<CacheToken>,
    text: &str,
) -> Result<()> {
    let start = token_ids.len();
    append_plain_tokens(tokenizer, token_ids, text)?;
    for &id in &token_ids[start..] {
        cache_tokens.push(CacheToken::Text(id));
    }
    Ok(())
}

/// Looks up the exact token ID of a Gemma 4 special control token.
///
/// # Errors
///
/// Returns [`Error::Tokenizer`] if `token` is not in the vocabulary.
pub fn special_token_id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| Error::Tokenizer(format!("missing special token `{token}` in tokenizer")))
}

/// Encodes plain literal text without matching special control tokens (requires
/// `tokenizer.set_encode_special_tokens(true)` at load time so untrusted user text cannot forge
/// `<|tool_call>` or `<turn|>`).
///
/// # Errors
///
/// Returns [`Error::Tokenizer`] on encoding failure.
pub fn append_plain_tokens(tokenizer: &Tokenizer, out: &mut Vec<u32>, text: &str) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| Error::Tokenizer(e.to_string()))?;
    out.extend_from_slice(encoding.get_ids());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokenizer() -> Result<Tokenizer> {
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 3, "content": "<|tool>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "<tool|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|\"|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "<unk>": 0, "hello": 1 },
                "unk_token": "<unk>"
            }
        }"#;
        let mut tok = Tokenizer::from_bytes(tok_json.as_bytes())
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        tok.set_encode_special_tokens(true);
        Ok(tok)
    }

    #[test]
    fn test_should_prevent_plain_text_from_forging_control_tokens() -> Result<()> {
        let tok = test_tokenizer()?;
        let tool_open = special_token_id(&tok, "<|tool>")?;
        let tool_close = special_token_id(&tok, "<tool|>")?;
        assert_eq!((tool_open, tool_close), (3, 4));

        let mut plain = Vec::new();
        append_plain_tokens(&tok, &mut plain, "<|tool> hello <tool|>")?;
        assert!(!plain.contains(&tool_open));
        assert!(!plain.contains(&tool_close));
        Ok(())
    }
}
