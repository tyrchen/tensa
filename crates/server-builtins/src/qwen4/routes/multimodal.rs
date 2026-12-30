//! Shared multimodal image validation, SSRF-safe data-URI parsing, async `spawn_blocking`
//! preprocessing, and tokenizer placeholder expansion for OpenAI, Anthropic, and Responses routes
//! (`clade:DES-508`).

use tensa_qwen4::{
    core::{
        ImageAttachment, ImageDetail, ImageSpanMeta, MAX_IMAGES_PER_REQUEST, MultimodalChatMessage,
        ReasoningEffort, ResponseConstraint, ToolDefinition,
    },
    engine::{PreparedQwen4Image, VisionConfig, decode_and_prepare_qwen4_image},
    tokenizer::{GuidanceMatcher, ImagePlaceholderSpec, Qwen4Tokenizer},
};
use tokio::task;

use super::super::{LazyGuidanceFactory, middleware::ApiError};

/// Prepared multimodal prompt ready for [`crate::qwen4::actor::GenerateCommand`].
pub(crate) struct PreparedMultimodalPrompt {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) checkpoint_offsets: Vec<usize>,
    pub(crate) image_spans: Vec<ImageSpanMeta>,
    pub(crate) images: Vec<PreparedQwen4Image>,
    pub(crate) matcher: Option<GuidanceMatcher>,
}

/// Validates an OpenAI / Responses `image_url` string at the HTTP boundary:
/// accepts `data:image/<subtype>;base64,<payload>` or raw base64, and explicitly rejects
/// `http://`, `https://`, `file://`, and other external URLs to eliminate SSRF (`clade:DES-508`).
pub(crate) fn validate_image_url_or_data(
    raw: &str,
    detail: ImageDetail,
) -> Result<ImageAttachment, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request("image_url must not be empty"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
    {
        return Err(ApiError::bad_request(
            "remote image URLs are disabled for security; pass a base64 \
             `data:image/...;base64,...` URI",
        ));
    }
    let att = ImageAttachment {
        data: trimmed.to_owned(),
        detail,
    };
    att.validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(att)
}

/// Validates an Anthropic `image` block (`source.type == "base64"`, `media_type`, `data`).
pub(crate) fn validate_anthropic_base64_image(
    media_type: &str,
    data: &str,
) -> Result<ImageAttachment, ApiError> {
    let mt = media_type.trim();
    if !mt.starts_with("image/") {
        return Err(ApiError::bad_request(format!(
            "unsupported image media_type `{mt}`"
        )));
    }
    let att = ImageAttachment {
        data: data.trim().to_owned(),
        detail: ImageDetail::Auto,
    };
    att.validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(att)
}

/// Asynchronously decodes & patchifies all attached images on Tokio's blocking pool (never
/// stalling the single-thread GPU actor) and encodes the multimodal chat conversation with exact
/// `<|image_pad|>` expansion and anti-injection sentinel isolation (`clade:DES-508`).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_multimodal_prompt_and_guidance(
    tokenizer: &Qwen4Tokenizer,
    guidance: Option<&LazyGuidanceFactory>,
    vision_config: Option<&VisionConfig>,
    image_token_id: u32,
    messages: Vec<MultimodalChatMessage>,
    attachments: Vec<ImageAttachment>,
    tools: Vec<ToolDefinition>,
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    constraint: Option<ResponseConstraint>,
) -> Result<PreparedMultimodalPrompt, ApiError> {
    if attachments.len() > MAX_IMAGES_PER_REQUEST {
        return Err(ApiError::bad_request(format!(
            "at most {MAX_IMAGES_PER_REQUEST} images permitted per request"
        )));
    }
    if attachments.is_empty() {
        let plain: Vec<_> = messages
            .iter()
            .map(MultimodalChatMessage::to_plain_text_message)
            .collect();
        let (encoded, matcher) = super::prepare_prompt_and_guidance(
            tokenizer,
            guidance,
            plain,
            tools,
            effort,
            add_generation_prompt,
            false,
            constraint,
        )
        .await?;
        return Ok(PreparedMultimodalPrompt {
            token_ids: encoded.token_ids,
            checkpoint_offsets: encoded.checkpoint_offsets,
            image_spans: Vec::new(),
            images: Vec::new(),
            matcher,
        });
    }

    let vcfg = vision_config.cloned().ok_or_else(|| {
        ApiError::bad_request(
            "loaded Qwen4 model does not have vision support enabled (use a multimodal checkpoint \
             such as Qwen4-35B-A3B-oQ4e-mtp)",
        )
    })?;
    let tok = tokenizer.clone();
    let gf = guidance.cloned();

    task::spawn_blocking(move || {
        let matcher = match constraint {
            Some(ref c) => {
                let factory = gf
                    .as_ref()
                    .and_then(LazyGuidanceFactory::get_or_init)
                    .ok_or_else(|| {
                        ApiError::bad_request("structured output guidance engine is unavailable")
                    })?;
                Some(
                    factory
                        .create_matcher(c)
                        .map_err(|e| ApiError::bad_request(e.to_string()))?,
                )
            }
            None => None,
        };

        let mut prepared = Vec::with_capacity(attachments.len());
        let mut specs = Vec::with_capacity(attachments.len());
        for att in &attachments {
            let im = decode_and_prepare_qwen4_image(&att.data, &vcfg, att.detail, None)
                .map_err(|e| ApiError::bad_request(e.to_string()))?;
            specs.push(ImagePlaceholderSpec {
                num_tokens: im.num_vision_tokens,
                grid_t: im.grid_t,
                grid_h: im.grid_h,
                grid_w: im.grid_w,
                digest: im.digest,
            });
            prepared.push(im);
        }

        let encoded = tok
            .encode_multimodal_chat_with_checkpoints(
                &messages,
                &tools,
                effort,
                add_generation_prompt,
                image_token_id,
                &specs,
            )
            .map_err(|e| ApiError::bad_request(e.to_string()))?;

        Ok(PreparedMultimodalPrompt {
            token_ids: encoded.token_ids,
            checkpoint_offsets: encoded.checkpoint_offsets,
            image_spans: encoded.image_spans,
            images: prepared,
            matcher,
        })
    })
    .await
    .map_err(|e| ApiError::internal(format!("multimodal prompt preparation failed: {e}")))?
}
