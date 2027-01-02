//! Backend-generic monomorphized multimodal Vision-Language serving engine backed by
//! [`tensa_model_kit::BlueprintVlmModel<B>`] (`Qwen2.5-VL`, `Qwen2-VL`, `Qwen3-VL`, `Pixtral` /
//! `Mistral3`, `Gemma3` vision, and `SigLIP2` + `DecoderBlueprint` checkpoints).
#![forbid(unsafe_code)]

use std::{
    fmt,
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

use tensa::ops::LoadTimeQuantBits;
use tensa_core::Backend;
use tensa_model_kit::{
    BlueprintOpsBackend, BlueprintSession, BlueprintVlmModel, DecoderBlueprint, KvQuantMode,
    RawImage, SamplerConfig, VisionArchitecture, VisionOpsBackend, VlmOpsBackend,
};

use super::engine::{
    BlueprintLmDelta, BlueprintLmGenerationOptions, BlueprintLmGenerationResult, BlueprintLmRole,
    BlueprintPromptEncoder, build_blueprint_encoder,
};
use crate::chat_runtime::{
    ChatApiError,
    messages::reject_remote_image_url,
    token_lm::{TokenLmStepper, run_token_lm_decode},
};

/// Default maximum HTTP request body size for Blueprint VLM multimodal requests (64 MiB).
pub const DEFAULT_BLUEPRINT_VLM_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Maximum base64 character length for one inline image URI (16 MiB).
pub const MAX_VLM_IMAGE_BASE64_CHARS: usize = 16 * 1024 * 1024;
/// Maximum decoded compressed image payload size per image (12 MiB).
pub const MAX_VLM_IMAGE_DECODED_BYTES: usize = 12 * 1024 * 1024;
/// Maximum single image edge length in pixels (anti-decompression-bomb cap).
pub const MAX_VLM_IMAGE_EDGE: u32 = 4096;
/// Maximum total pixels per single image (`4096 * 4096`).
pub const MAX_VLM_IMAGE_PIXELS: usize = 4096 * 4096;
/// Maximum images accepted per multimodal chat request.
pub const MAX_VLM_IMAGES_PER_REQUEST: usize = 16;

/// Ordered multimodal content part inside a [`BlueprintVlmMessage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlueprintVlmPart {
    /// Text fragment.
    Text(String),
    /// Validated inline `data:image/...;base64,...` URI (or raw base64 payload).
    ImageUri(String),
}

/// Multimodal conversation message consumed by [`BlueprintVlmEngine<B>`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlueprintVlmMessage {
    /// Conversation role.
    pub role: BlueprintLmRole,
    /// Ordered text and inline image parts.
    pub parts: Vec<BlueprintVlmPart>,
}

impl BlueprintVlmMessage {
    /// Constructs a plain-text multimodal message.
    #[must_use]
    pub fn text(role: BlueprintLmRole, content: impl Into<String>) -> Self {
        let s = content.into();
        let parts = (!s.is_empty())
            .then_some(BlueprintVlmPart::Text(s))
            .into_iter()
            .collect();
        Self { role, parts }
    }
}

/// Owned decoded RGB8 image produced by [`decode_inline_image_uri`].
#[derive(Debug, Clone)]
pub struct OwnedRgbImage {
    /// Packed RGB8 bytes (`width * height * 3`).
    pub rgb_u8: Vec<u8>,
    /// Image width in pixels (`1..=4096`).
    pub width: usize,
    /// Image height in pixels (`1..=4096`).
    pub height: usize,
}

impl OwnedRgbImage {
    /// Borrows this owned image as a [`RawImage`].
    #[must_use]
    pub fn as_raw(&self) -> RawImage<'_> {
        RawImage {
            rgb_u8: &self.rgb_u8,
            width: self.width,
            height: self.height,
        }
    }
}

/// Validates an inline image URI at HTTP request parse time (SSRF rejection, base64 size cap,
/// and per-request image count cap).
///
/// # Errors
///
/// Returns `400 Bad Request` on remote URLs, oversized payloads, or too many images.
pub fn validate_vlm_inline_image(
    raw: &str,
    image_count: &mut usize,
) -> Result<String, ChatApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ChatApiError::bad_request("image payload must not be empty"));
    }
    if trimmed.len() > MAX_VLM_IMAGE_BASE64_CHARS {
        return Err(ChatApiError::bad_request(format!(
            "image payload exceeds maximum {} base64 bytes",
            MAX_VLM_IMAGE_BASE64_CHARS
        )));
    }
    reject_remote_image_url(trimmed)?;
    *image_count = image_count.saturating_add(1);
    if *image_count > MAX_VLM_IMAGES_PER_REQUEST {
        return Err(ChatApiError::bad_request(format!(
            "at most {MAX_VLM_IMAGES_PER_REQUEST} images are accepted per request"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Pure-Rust RFC 4648 standard base64 decoder with strict output byte cap (zero external deps,
/// `#![forbid(unsafe_code)]`).
fn decode_base64_bounded(input: &str, max_decoded: usize) -> Result<Vec<u8>, ChatApiError> {
    let mut out = Vec::with_capacity((input.len() / 4).saturating_mul(3).min(max_decoded));
    let mut buf = [0_u8; 4];
    let mut buf_len = 0_usize;
    let mut pad_seen = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad_seen = true;
            buf[buf_len] = 0;
            buf_len += 1;
        } else {
            if pad_seen {
                return Err(ChatApiError::bad_request(
                    "invalid base64 image payload: data after padding",
                ));
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => {
                    return Err(ChatApiError::bad_request(
                        "invalid base64 image payload: unexpected character",
                    ));
                }
            };
            buf[buf_len] = val;
            buf_len += 1;
        }
        if buf_len == 4 {
            let n_out = if pad_seen {
                // Count actual '=' padding chars in this quartet by scanning backwards from raw end
                // handled below via `emit_quartet`.
                break;
            } else {
                3
            };
            if out.len().saturating_add(n_out) > max_decoded {
                return Err(ChatApiError::bad_request(format!(
                    "decoded image exceeds maximum {max_decoded} bytes"
                )));
            }
            out.push((buf[0] << 2) | (buf[1] >> 4));
            out.push((buf[1] << 4) | (buf[2] >> 2));
            out.push((buf[2] << 6) | buf[3]);
            buf_len = 0;
        }
    }

    if pad_seen {
        // Count trailing '=' characters among non-whitespace bytes.
        let mut eq_count = 0_usize;
        for b in input.bytes().rev() {
            if b.is_ascii_whitespace() {
                continue;
            }
            if b == b'=' {
                eq_count += 1;
            } else {
                break;
            }
        }
        if buf_len != 4 || eq_count == 0 || eq_count > 2 {
            return Err(ChatApiError::bad_request(
                "invalid base64 image payload padding",
            ));
        }
        let n_out = 3 - eq_count;
        if out.len().saturating_add(n_out) > max_decoded {
            return Err(ChatApiError::bad_request(format!(
                "decoded image exceeds maximum {max_decoded} bytes"
            )));
        }
        out.push((buf[0] << 2) | (buf[1] >> 4));
        if n_out == 2 {
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
    } else if buf_len != 0 {
        if buf_len == 1 {
            return Err(ChatApiError::bad_request(
                "invalid base64 image payload length",
            ));
        }
        let n_out = buf_len - 1;
        if out.len().saturating_add(n_out) > max_decoded {
            return Err(ChatApiError::bad_request(format!(
                "decoded image exceeds maximum {max_decoded} bytes"
            )));
        }
        out.push((buf[0] << 2) | (buf[1] >> 4));
        if buf_len == 3 {
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
    }

    if out.is_empty() {
        return Err(ChatApiError::bad_request("decoded image payload is empty"));
    }
    Ok(out)
}

/// Decodes a validated inline `data:image/...;base64,...` URI (or raw base64 image payload) into
/// bounded RGB8 pixels with strict dimension and anti-decompression-bomb limits.
///
/// # Errors
///
/// Returns `400 Bad Request` on SSRF URLs, malformed base64, unsupported/corrupt image formats,
/// or oversized dimensions (`> 4096x4096`).
pub fn decode_inline_image_uri(raw: &str) -> Result<OwnedRgbImage, ChatApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_VLM_IMAGE_BASE64_CHARS {
        return Err(ChatApiError::bad_request(
            "image payload must be non-empty and within 16 MiB base64 limit",
        ));
    }
    reject_remote_image_url(trimmed)?;

    let b64_payload = if let Some(rest) = trimmed
        .strip_prefix("data:")
        .or_else(|| trimmed.strip_prefix("DATA:"))
    {
        let (header, data) = rest.split_once(',').ok_or_else(|| {
            ChatApiError::bad_request(
                "invalid image data URI: expected `data:image/<type>;base64,<payload>`",
            )
        })?;
        let header_low = header.to_ascii_lowercase();
        if !header_low.starts_with("image/") || !header_low.contains(";base64") {
            return Err(ChatApiError::bad_request(
                "invalid image data URI: must use `data:image/<subtype>;base64,...`",
            ));
        }
        data
    } else {
        trimmed
    };

    let raw_bytes = decode_base64_bounded(b64_payload, MAX_VLM_IMAGE_DECODED_BYTES)?;
    decode_image_bytes(&raw_bytes)
}

#[cfg(feature = "image")]
fn decode_image_bytes(bytes: &[u8]) -> Result<OwnedRgbImage, ChatApiError> {
    use std::io::Cursor;

    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ChatApiError::bad_request(format!("failed to sniff image format: {e}")))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_VLM_IMAGE_EDGE);
    limits.max_image_height = Some(MAX_VLM_IMAGE_EDGE);
    limits.max_alloc = Some(64 * 1024 * 1024);
    reader.limits(limits);

    let (w, h) = reader.into_dimensions().map_err(|e| {
        ChatApiError::bad_request(format!("invalid or oversized image header: {e}"))
    })?;
    if w == 0 || h == 0 || w > MAX_VLM_IMAGE_EDGE || h > MAX_VLM_IMAGE_EDGE {
        return Err(ChatApiError::bad_request(format!(
            "image dimensions {w}x{h} exceed maximum {MAX_VLM_IMAGE_EDGE}x{MAX_VLM_IMAGE_EDGE}"
        )));
    }
    let pixels = (w as usize).saturating_mul(h as usize);
    if pixels > MAX_VLM_IMAGE_PIXELS {
        return Err(ChatApiError::bad_request(format!(
            "image pixel count {pixels} exceeds maximum {MAX_VLM_IMAGE_PIXELS}"
        )));
    }

    let mut reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ChatApiError::bad_request(format!("failed to decode image format: {e}")))?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_VLM_IMAGE_EDGE);
    limits.max_image_height = Some(MAX_VLM_IMAGE_EDGE);
    limits.max_alloc = Some(64 * 1024 * 1024);
    reader.limits(limits);

    let dyn_img = reader
        .decode()
        .map_err(|e| ChatApiError::bad_request(format!("failed to decode image payload: {e}")))?;
    let rgb = dyn_img.to_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    Ok(OwnedRgbImage {
        rgb_u8: rgb.into_raw(),
        width,
        height,
    })
}

#[cfg(not(feature = "image"))]
fn decode_image_bytes(bytes: &[u8]) -> Result<OwnedRgbImage, ChatApiError> {
    // Minimal PPM P6 fallback when compiled without the `image` crate feature.
    if !bytes.starts_with(b"P6") {
        return Err(ChatApiError::bad_request(
            "compressed image decoding requires building tensa-server-builtins with the `image` \
             feature",
        ));
    }
    let mut idx = 2_usize;
    let skip_ws = |pos: &mut usize| {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
    };
    let read_usize = |pos: &mut usize| -> Result<usize, ChatApiError> {
        skip_ws(pos);
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        let s = std::str::from_utf8(&bytes[start..*pos])
            .map_err(|_| ChatApiError::bad_request("invalid PPM header"))?;
        s.parse::<usize>()
            .map_err(|_| ChatApiError::bad_request("invalid PPM dimension"))
    };
    let width = read_usize(&mut idx)?;
    let height = read_usize(&mut idx)?;
    let maxval = read_usize(&mut idx)?;
    if width == 0
        || height == 0
        || width > MAX_VLM_IMAGE_EDGE as usize
        || height > MAX_VLM_IMAGE_EDGE as usize
        || maxval != 255
    {
        return Err(ChatApiError::bad_request("invalid or oversized PPM image"));
    }
    if idx >= bytes.len() {
        return Err(ChatApiError::bad_request("truncated PPM image"));
    }
    idx += 1;
    let expected = width.saturating_mul(height).saturating_mul(3);
    let rgb = bytes
        .get(idx..idx + expected)
        .ok_or_else(|| ChatApiError::bad_request("truncated PPM pixel payload"))?;
    Ok(OwnedRgbImage {
        rgb_u8: rgb.to_vec(),
        width,
        height,
    })
}

/// Statically monomorphized declarative VLM serving engine over backend `B`.
pub struct BlueprintVlmEngine<B: Backend> {
    model: Arc<BlueprintVlmModel<B>>,
    session: BlueprintSession<B>,
    encoder: BlueprintPromptEncoder,
    vision_start_token: Option<u32>,
    vision_end_token: Option<u32>,
    max_context: usize,
    memory_bytes: u64,
    pending_images: Vec<OwnedRgbImage>,
}

impl<B: Backend> fmt::Debug for BlueprintVlmEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlueprintVlmEngine")
            .field("model", &self.model)
            .field("max_context", &self.max_context)
            .field("kv_mode", &self.session.kv_quant_mode())
            .field("memory_bytes", &self.memory_bytes)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> BlueprintVlmEngine<B> {
    /// Loads a VLM checkpoint onto any GPU backend implementing [`BlueprintOpsBackend`] +
    /// [`VisionOpsBackend`] + [`VlmOpsBackend`] (`MetalContext` or `CudaContext`).
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_gpu(
        dev: Arc<B>,
        model_dir: &Path,
        max_context: usize,
        default_quant: LoadTimeQuantBits,
        kv_mode: KvQuantMode,
    ) -> Result<Self, String>
    where
        B: BlueprintOpsBackend + VisionOpsBackend + VlmOpsBackend,
    {
        let model = Arc::new(
            BlueprintVlmModel::load_from_dir(dev, model_dir, default_quant, kv_mode)
                .map_err(|e| format!("failed to load blueprint VLM weights: {e}"))?,
        );
        let encoder = BlueprintPromptEncoder::load_from_dir(model_dir, |tok| {
            build_blueprint_encoder(tok, model.decoder().blueprint())
        })?;
        Self::from_model(model, encoder, max_context, kv_mode)
    }

    /// Loads a VLM checkpoint onto a CPU backend (`DeviceKind::Cpu`) for deterministic testing.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on config, weight, tokenizer, or KV allocation failure.
    pub fn load_cpu(
        dev: Arc<B>,
        model_dir: &Path,
        max_context: usize,
        kv_mode: KvQuantMode,
    ) -> Result<Self, String> {
        let model = Arc::new(
            BlueprintVlmModel::load_from_dir_with_library(
                dev,
                None,
                model_dir,
                LoadTimeQuantBits::None,
                kv_mode,
            )
            .map_err(|e| format!("failed to load CPU blueprint VLM weights: {e}"))?,
        );
        let encoder = BlueprintPromptEncoder::load_from_dir(model_dir, |tok| {
            build_blueprint_encoder(tok, model.decoder().blueprint())
        })?;
        Self::from_model(model, encoder, max_context, kv_mode)
    }

    /// Wraps an already-loaded [`BlueprintVlmModel<B>`] and [`BlueprintPromptEncoder`].
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the session KV cache cannot be allocated.
    pub fn from_model(
        model: Arc<BlueprintVlmModel<B>>,
        encoder: BlueprintPromptEncoder,
        max_context: usize,
        kv_mode: KvQuantMode,
    ) -> Result<Self, String> {
        let effective_ctx = max_context
            .min(model.decoder().blueprint().max_position_embeddings)
            .max(1);
        let session = model
            .new_session_with_kv_mode(effective_ctx, SamplerConfig::default(), kv_mode)
            .map_err(|e| format!("failed to allocate blueprint VLM KV cache: {e}"))?;
        let tok = encoder.tokenizer();
        let vision_start_token = tok
            .token_to_id("<|vision_start|>")
            .or_else(|| tok.token_to_id("<start_of_image>"));
        let vision_end_token = tok
            .token_to_id("<|vision_end|>")
            .or_else(|| tok.token_to_id("<end_of_image>"));
        let weight_bytes = u64::try_from(model.memory_bytes()).unwrap_or(u64::MAX);
        let kv_bytes = u64::try_from(session.kv_cache().total_bytes()).unwrap_or(u64::MAX);
        Ok(Self {
            model,
            session,
            encoder,
            vision_start_token,
            vision_end_token,
            max_context: effective_ctx,
            memory_bytes: weight_bytes.saturating_add(kv_bytes),
            pending_images: Vec::new(),
        })
    }

    /// Total resident device bytes held by weights and KV cache.
    #[must_use]
    pub const fn resident_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Realized KV cache compression ratio vs BF16.
    #[must_use]
    pub fn kv_compression_ratio(&self) -> f64 {
        self.session.kv_cache().compression_ratio_vs_bf16()
    }

    /// Active runtime [`KvQuantMode`].
    #[must_use]
    pub const fn kv_mode(&self) -> KvQuantMode {
        self.session.kv_quant_mode()
    }

    /// Effective context window capacity in tokens.
    #[must_use]
    pub const fn max_context(&self) -> usize {
        self.max_context
    }

    /// Shared prompt encoder for tokenization.
    #[must_use]
    pub fn prompt_encoder(&self) -> BlueprintPromptEncoder {
        self.encoder.clone()
    }

    /// Borrows the resident [`BlueprintVlmModel<B>`].
    #[must_use]
    pub const fn model(&self) -> &Arc<BlueprintVlmModel<B>> {
        &self.model
    }

    /// Optional vision boundary token IDs `(vision_start, vision_end)`.
    #[must_use]
    pub const fn vision_boundary_tokens(&self) -> (Option<u32>, Option<u32>) {
        (self.vision_start_token, self.vision_end_token)
    }

    /// Vision architecture backing this VLM.
    #[must_use]
    pub fn vision_architecture(&self) -> VisionArchitecture {
        self.model.vision_tower().config().architecture
    }

    /// Underlying validated [`DecoderBlueprint`].
    #[must_use]
    pub fn blueprint(&self) -> &DecoderBlueprint {
        self.model.decoder().blueprint()
    }

    /// Encodes a multimodal chat conversation into `(prompt_tokens, decoded_images)`, expanding
    /// each image part at its exact position into `grid_t * merged_h * merged_w` placeholder
    /// tokens (`image_token_id`).
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError::bad_request`] on invalid images, safety cap violations, or
    /// tokenization errors.
    pub fn encode_multimodal_chat(
        &self,
        messages: &[BlueprintVlmMessage],
        enable_thinking: bool,
    ) -> Result<(Vec<u32>, Vec<OwnedRgbImage>), ChatApiError> {
        encode_vlm_chat_with_model(
            &self.model,
            &self.encoder,
            self.vision_start_token,
            self.vision_end_token,
            messages,
            enable_thinking,
        )
    }

    /// Runs multimodal chat prefill + autoregressive decode, invoking `on_delta` for each
    /// completed UTF-8 text fragment.
    ///
    /// # Errors
    ///
    /// Returns [`ChatApiError`] on image validation, context overflow, sampling, or compute error.
    pub fn generate_multimodal(
        &mut self,
        messages: &[BlueprintVlmMessage],
        opts: &BlueprintLmGenerationOptions,
        cancel: &AtomicBool,
        on_delta: impl FnMut(BlueprintLmDelta),
    ) -> Result<BlueprintLmGenerationResult, ChatApiError>
    where
        B: 'static,
    {
        let (prompt_tokens, images) =
            self.encode_multimodal_chat(messages, opts.enable_thinking)?;
        self.pending_images = images;
        let res = run_token_lm_decode(self, &prompt_tokens, opts, cancel, on_delta);
        self.pending_images.clear();
        res
    }

    /// Runs text-only raw completion prefill + decode (for `/v1/completions`).
    ///
    /// # Errors
    ///
    /// Propagates decode errors.
    pub fn generate_text_tokens(
        &mut self,
        prompt_tokens: &[u32],
        opts: &BlueprintLmGenerationOptions,
        cancel: &AtomicBool,
        on_delta: impl FnMut(BlueprintLmDelta),
    ) -> Result<BlueprintLmGenerationResult, ChatApiError>
    where
        B: 'static,
    {
        self.pending_images.clear();
        run_token_lm_decode(self, prompt_tokens, opts, cancel, on_delta)
    }
}

impl<B: Backend + 'static> TokenLmStepper for BlueprintVlmEngine<B> {
    fn encoder(&self) -> &BlueprintPromptEncoder {
        &self.encoder
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn seq_len(&self) -> usize {
        self.session.seq_len()
    }

    fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<(Vec<f32>, usize), ChatApiError> {
        let images = std::mem::take(&mut self.pending_images);
        let raw_refs: Vec<RawImage<'_>> = images.iter().map(OwnedRgbImage::as_raw).collect();
        self.model
            .prefill_session_logits(&mut self.session, prompt_tokens, &raw_refs)
            .map_err(|e| ChatApiError::internal(format!("blueprint VLM prefill failed: {e}")))
    }

    fn decode_step(&mut self, token: u32) -> Result<Vec<f32>, ChatApiError> {
        self.session
            .decode_step_logits(token)
            .map_err(|e| ChatApiError::internal(format!("blueprint VLM decode failed: {e}")))
    }
}

/// Shared multimodal chat encoder used by both [`BlueprintVlmEngine<B>`] and
/// [`super::batch_service::BlueprintVlmBatchRunner<B>`].
pub(crate) fn encode_vlm_chat_with_model<B: Backend>(
    model: &BlueprintVlmModel<B>,
    encoder: &BlueprintPromptEncoder,
    vision_start_token: Option<u32>,
    vision_end_token: Option<u32>,
    messages: &[BlueprintVlmMessage],
    enable_thinking: bool,
) -> Result<(Vec<u32>, Vec<OwnedRgbImage>), ChatApiError> {
    let mut decoded_images = Vec::new();
    for msg in messages {
        for part in &msg.parts {
            if let BlueprintVlmPart::ImageUri(uri) = part {
                if decoded_images.len() >= MAX_VLM_IMAGES_PER_REQUEST {
                    return Err(ChatApiError::bad_request(format!(
                        "at most {MAX_VLM_IMAGES_PER_REQUEST} images are accepted per request"
                    )));
                }
                decoded_images.push(decode_inline_image_uri(uri)?);
            }
        }
    }

    if decoded_images.is_empty() {
        let plain: Vec<super::BlueprintLmMessage> = messages
            .iter()
            .map(|m| {
                let text: String = m
                    .parts
                    .iter()
                    .filter_map(|p| match p {
                        BlueprintVlmPart::Text(t) => Some(t.as_str()),
                        BlueprintVlmPart::ImageUri(_) => None,
                    })
                    .collect();
                super::BlueprintLmMessage::text(m.role, text)
            })
            .collect();
        let toks = encoder.encode_chat(&plain, enable_thinking)?;
        return Ok((toks, Vec::new()));
    }

    let raw_refs: Vec<RawImage<'_>> = decoded_images.iter().map(OwnedRgbImage::as_raw).collect();
    let token_counts = model
        .expected_image_token_counts(&raw_refs)
        .map_err(|e| ChatApiError::bad_request(format!("image preprocessing rejected: {e}")))?;

    const SENTINEL_PREFIX: &str = "\u{E000}TENSA_VLM_IMG_";
    const SENTINEL_SUFFIX: &str = "\u{E001}";

    let mut img_idx = 0_usize;
    let mut formatted_msgs = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut content = String::new();
        for part in &msg.parts {
            match part {
                BlueprintVlmPart::Text(t) => content.push_str(t),
                BlueprintVlmPart::ImageUri(_) => {
                    content.push_str(SENTINEL_PREFIX);
                    content.push_str(&img_idx.to_string());
                    content.push_str(SENTINEL_SUFFIX);
                    img_idx += 1;
                }
            }
        }
        formatted_msgs.push(super::BlueprintLmMessage::text(msg.role, content));
    }
    let formatted = encoder.format_chat(&formatted_msgs, enable_thinking);

    let image_tok = model.image_token_id();
    let mut prompt_tokens = Vec::new();
    let mut cursor = 0_usize;
    for (i, &vis_count) in token_counts.iter().enumerate() {
        let marker = format!("{SENTINEL_PREFIX}{i}{SENTINEL_SUFFIX}");
        let Some(rel_pos) = formatted[cursor..].find(&marker) else {
            return Err(ChatApiError::internal(
                "multimodal image sentinel lost during chat formatting",
            ));
        };
        let abs_pos = cursor + rel_pos;
        let text_seg = &formatted[cursor..abs_pos];
        if !text_seg.is_empty() {
            let ids = encoder
                .tokenizer()
                .encode(text_seg, false)
                .map_err(|e| ChatApiError::bad_request(format!("tokenization failed: {e}")))?;
            prompt_tokens.extend_from_slice(ids.get_ids());
        }
        if let Some(vs) = vision_start_token {
            prompt_tokens.push(vs);
        }
        prompt_tokens.extend(std::iter::repeat_n(image_tok, vis_count));
        if let Some(ve) = vision_end_token {
            prompt_tokens.push(ve);
        }
        cursor = abs_pos + marker.len();
    }
    let tail = &formatted[cursor..];
    if !tail.is_empty() {
        let ids = encoder
            .tokenizer()
            .encode(tail, false)
            .map_err(|e| ChatApiError::bad_request(format!("tokenization failed: {e}")))?;
        prompt_tokens.extend_from_slice(ids.get_ids());
    }
    if prompt_tokens.is_empty() {
        return Err(ChatApiError::bad_request(
            "tokenized multimodal prompt must not be empty",
        ));
    }
    Ok((prompt_tokens, decoded_images))
}
