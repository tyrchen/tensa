//! Safe Multimodal Image + Chat Dataset Pipeline (`vlm_data.rs`).
//!
//! Parses OpenAI / HuggingFace / LLaVA multimodal JSONL records with defense-in-depth security:
//! - Rejects remote image URLs (`http://`, `https://`, `ftp://`, `file://`, `//...`) to prevent
//!   SSRF.
//! - Enforces strict sandbox root containment for local relative image paths (rejecting `..`,
//!   absolute paths, NUL bytes, control characters, symlinks escaping `sandbox_root`, and oversized
//!   files before allocation).
//! - Supports `data:image/{png,jpeg,webp};base64,...` inline images with byte and pixel limits.
//! - Expands every image into `num_merged_tokens` placeholder tokens with dynamic-resolution grid
//!   metadata `(t, h, w)` for 3D mRoPE / 2D RoPE alignment.
//! - Constructs strict causal assistant-only loss masks (`target = -100` on all system, user,
//!   vision-framing, and image placeholder tokens).
#![forbid(unsafe_code)]

use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use super::vlm_image::{
    DecodedRgbImage, ImageGridThw, ImagePreprocessConfig, PreprocessedImage, decode_data_uri_image,
    decode_image_bytes, preprocess_image,
};
use crate::error::{LmTrainError, Result};

/// Maximum images permitted in a single multimodal training example.
pub const HARD_MAX_IMAGES_PER_EXAMPLE: usize = 16;
/// Maximum chat turns permitted in a single training example.
pub const MAX_MESSAGES_PER_EXAMPLE: usize = 64;
/// Maximum records parsed from a single JSONL file.
pub const MAX_DATASET_RECORDS: usize = 100_000;
/// Maximum length in bytes of a single local relative image path string.
pub const MAX_IMAGE_PATH_BYTES: usize = 1024;
/// Maximum text bytes permitted across a single message.
pub const MAX_TEXT_CONTENT_BYTES: usize = 256 * 1024;
/// Maximum bytes permitted for a single JSONL line (accommodating inline base64 images).
pub const MAX_JSONL_LINE_BYTES: usize = 32 * 1024 * 1024;

/// Token span within a VLM input sequence corresponding to one embedded image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmImageSpan {
    /// Starting token offset inside `input_ids`.
    pub start_token: usize,
    /// Number of consecutive `image_token_id` placeholder tokens.
    pub num_tokens: usize,
    /// 3D patch grid `(t, h, w)` before spatial merging.
    pub grid_thw: ImageGridThw,
}

/// Configuration controlling dataset parsing, security bounds, and sequence tokenization.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmDataConfig {
    /// Image decoding, pixel cap, and normalization settings.
    pub image: ImagePreprocessConfig,
    /// Maximum images allowed per example (`1..=16`).
    pub max_images_per_example: usize,
    /// Maximum total sequence length in tokens (text + merged vision tokens).
    pub max_seq_len: usize,
    /// Special placeholder token ID replaced by vision embeddings.
    pub image_token_id: u32,
    /// Optional `<|vision_start|>` token inserted before each image span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_start_token_id: Option<u32>,
    /// Optional `<|vision_end|>` token inserted after each image span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_end_token_id: Option<u32>,
    /// End-of-turn / EOS token ID appended after assistant completions.
    pub eos_token_id: u32,
    /// Target LLM vocabulary size (for token ID validation).
    pub vocab_size: usize,
}

impl VlmDataConfig {
    /// Validates dataset bounds and token IDs.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid or out-of-range settings.
    pub fn validate(&self) -> Result<()> {
        self.image.validate()?;
        if self.max_images_per_example == 0
            || self.max_images_per_example > HARD_MAX_IMAGES_PER_EXAMPLE
        {
            return Err(LmTrainError::Config(format!(
                "max_images_per_example must be in 1..={HARD_MAX_IMAGES_PER_EXAMPLE}, got {}",
                self.max_images_per_example
            )));
        }
        if self.max_seq_len < 8 || self.max_seq_len > 131_072 {
            return Err(LmTrainError::Config(format!(
                "max_seq_len must be in 8..=131072, got {}",
                self.max_seq_len
            )));
        }
        if self.vocab_size == 0 {
            return Err(LmTrainError::Config(
                "VlmDataConfig vocab_size must be >= 1".to_owned(),
            ));
        }
        if usize::try_from(self.image_token_id).unwrap_or(usize::MAX) >= self.vocab_size {
            return Err(LmTrainError::Config(format!(
                "image_token_id ({}) >= vocab_size ({})",
                self.image_token_id, self.vocab_size
            )));
        }
        Ok(())
    }
}

/// Tokenized multimodal SFT example with preprocessed images, placeholder spans, strict
/// assistant-only loss targets, and 3D mRoPE position IDs `[3, seq_len]`.
#[derive(Debug, Clone)]
pub struct VlmSftExample {
    /// Input token sequence (`[seq_len]`), containing `image_token_id` placeholders at each span.
    pub input_ids: Vec<u32>,
    /// Shifted causal targets (`[seq_len]`): `targets[i]` is the next-token target predicted from
    /// position `i`, with [`CCE_IGNORE_INDEX`] on every system, user, vision-framing, and image
    /// placeholder token.
    pub targets: Vec<u32>,
    /// Preprocessed patch-aligned images (`[1, 3, H_k, W_k]` CHW) in appearance order.
    pub images: Vec<PreprocessedImage>,
    /// Placeholder spans inside `input_ids` corresponding 1-to-1 with `images`.
    pub image_spans: Vec<VlmImageSpan>,
    /// 3D mRoPE position IDs `(t_positions, h_positions, w_positions)`, each of length `seq_len`.
    pub mrope_positions: [Vec<i32>; 3],
    /// Number of supervised assistant tokens (`targets.iter().filter(|&&t| t != -100).count()`).
    pub supervised_tokens: usize,
}

impl VlmSftExample {
    /// Sequence length in tokens.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.input_ids.len()
    }
}

/// Parsed content block inside a multimodal message.
#[derive(Debug, Clone)]
enum ParsedPart {
    Text(String),
    ImageRef(String),
}

/// Parsed chat turn from a JSONL record.
#[derive(Debug, Clone)]
struct ParsedMessage {
    role: String,
    parts: Vec<ParsedPart>,
}

/// Raw JSONL record supporting OpenAI `messages`, HF `content` arrays, and LLaVA `images` field.
#[derive(Debug, Deserialize)]
struct RawVlmRecord {
    messages: Vec<RawVlmMessage>,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    images: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawVlmMessage {
    role: String,
    content: RawVlmContent,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawVlmContent {
    Text(String),
    Parts(Vec<RawVlmPart>),
}

#[derive(Debug, Deserialize)]
struct RawVlmPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    image_url: Option<RawImageUrlField>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawImageUrlField {
    Url(String),
    Obj { url: String },
}

/// Validates an image reference against SSRF and path-traversal rules and loads/decodes the RGB
/// image from `sandbox_root` or an inline `data:image/...;base64,...` URI.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on remote URLs, path traversal (`..`), absolute paths,
/// symlinks escaping `sandbox_root`, oversized files, or corrupt image payloads.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn validate_and_load_image_source(
    source: &str,
    sandbox_root: &Path,
    cfg: &ImagePreprocessConfig,
) -> Result<DecodedRgbImage> {
    cfg.validate()?;
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "image reference must not be empty".to_owned(),
        ));
    }
    if trimmed.as_bytes().contains(&0) {
        return Err(LmTrainError::InvalidInput(
            "image reference contains NUL byte".to_owned(),
        ));
    }

    // 1. Inline base64 data URI.
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        return decode_data_uri_image(trimmed, cfg);
    }

    // 2. Reject every remote URL / scheme (SSRF protection).
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("ftp://")
        || lower.starts_with("file://")
        || lower.starts_with("gopher://")
        || lower.starts_with("ws://")
        || lower.starts_with("wss://")
        || lower.starts_with("//")
        || trimmed.contains("://")
    {
        return Err(LmTrainError::InvalidInput(format!(
            "remote image URLs are forbidden (SSRF protection): `{}`",
            truncate_for_err(trimmed)
        )));
    }

    // 3. Strict local relative path validation inside `sandbox_root`.
    if trimmed.len() > MAX_IMAGE_PATH_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "image path length {} exceeds maximum {MAX_IMAGE_PATH_BYTES} bytes",
            trimmed.len()
        )));
    }
    if trimmed.bytes().any(|b| b.is_ascii_control()) {
        return Err(LmTrainError::InvalidInput(
            "image path contains control characters".to_owned(),
        ));
    }
    if trimmed.contains('\\') {
        return Err(LmTrainError::InvalidInput(
            "image path must use forward slashes (no backslashes)".to_owned(),
        ));
    }

    let rel = Path::new(trimmed);
    if rel.is_absolute() {
        return Err(LmTrainError::InvalidInput(format!(
            "absolute image paths are forbidden; path must be relative to sandbox root: \
             `{trimmed}`"
        )));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(LmTrainError::InvalidInput(format!(
                    "path traversal forbidden in image path: `{trimmed}`"
                )));
            }
        }
    }

    let canon_root = fs::canonicalize(sandbox_root).map_err(|e| {
        LmTrainError::InvalidInput(format!(
            "failed to canonicalize image sandbox root {}: {e}",
            sandbox_root.display()
        ))
    })?;
    let candidate = canon_root.join(rel);
    let canon_file = fs::canonicalize(&candidate).map_err(|e| {
        LmTrainError::InvalidInput(format!("image file `{trimmed}` not accessible: {e}"))
    })?;
    if !canon_file.starts_with(&canon_root) {
        return Err(LmTrainError::InvalidInput(format!(
            "image path `{trimmed}` escapes sandbox root (symlink traversal blocked)"
        )));
    }

    let meta = fs::metadata(&canon_file).map_err(|e| {
        LmTrainError::InvalidInput(format!("failed to stat image `{trimmed}`: {e}"))
    })?;
    if !meta.is_file() {
        return Err(LmTrainError::InvalidInput(format!(
            "image path `{trimmed}` is not a regular file"
        )));
    }
    if meta.len() > cfg.max_file_bytes as u64 {
        return Err(LmTrainError::InvalidInput(format!(
            "image file `{trimmed}` ({} bytes) exceeds max_file_bytes={}",
            meta.len(),
            cfg.max_file_bytes
        )));
    }

    let file = File::open(&canon_file)?;
    let limit = (cfg.max_file_bytes as u64).saturating_add(1);
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(limit).read_to_end(&mut buf)?;
    if buf.len() > cfg.max_file_bytes {
        return Err(LmTrainError::InvalidInput(format!(
            "image file `{trimmed}` exceeded max_file_bytes={} during read",
            cfg.max_file_bytes
        )));
    }

    decode_image_bytes(&buf, cfg)
}

/// Loads, validates, decodes, preprocesses, and tokenizes a multimodal JSONL dataset file.
///
/// Relative image paths inside the JSONL are strictly confined to `sandbox_root`. Pass
/// `tokenizer = Some(&tok)` for production HuggingFace tokenizers, or `None` to use a
/// deterministic byte-level tokenizer (useful for synthetic nano tests).
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] or [`LmTrainError::Config`] on malformed JSONL,
/// security violations (path traversal, symlink escape, SSRF), oversized images, or empty
/// datasets.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn load_vlm_sft_jsonl(
    jsonl_path: &Path,
    sandbox_root: &Path,
    tokenizer: Option<&Tokenizer>,
    cfg: &VlmDataConfig,
) -> Result<Vec<VlmSftExample>> {
    cfg.validate()?;
    let file = File::open(jsonl_path).map_err(|e| {
        LmTrainError::InvalidInput(format!(
            "failed to open VLM dataset {}: {e}",
            jsonl_path.display()
        ))
    })?;
    let mut reader = BufReader::new(file);
    let mut examples = Vec::new();
    let mut line = String::new();
    let mut line_no = 0_usize;

    loop {
        line.clear();
        let bytes_read = read_bounded_line(&mut reader, &mut line, MAX_JSONL_LINE_BYTES)?;
        if bytes_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if examples.len() >= MAX_DATASET_RECORDS {
            return Err(LmTrainError::InvalidInput(format!(
                "VLM dataset exceeds maximum {MAX_DATASET_RECORDS} records"
            )));
        }
        let ex = parse_vlm_jsonl_line(trimmed, sandbox_root, tokenizer, cfg)
            .map_err(|e| LmTrainError::InvalidInput(format!("line {line_no}: {e}")))?;
        examples.push(ex);
    }

    if examples.is_empty() {
        return Err(LmTrainError::InvalidInput(format!(
            "VLM dataset {} contains no valid examples",
            jsonl_path.display()
        )));
    }
    Ok(examples)
}

/// Parses a single multimodal JSONL line into a [`VlmSftExample`].
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on malformed JSON, security violation, missing
/// assistant turns, or invalid image payloads.
pub fn parse_vlm_jsonl_line(
    line: &str,
    sandbox_root: &Path,
    tokenizer: Option<&Tokenizer>,
    cfg: &VlmDataConfig,
) -> Result<VlmSftExample> {
    cfg.validate()?;
    if line.len() > MAX_JSONL_LINE_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "JSONL record exceeds {MAX_JSONL_LINE_BYTES} bytes"
        )));
    }
    let raw: RawVlmRecord = serde_json::from_str(line)
        .map_err(|e| LmTrainError::InvalidInput(format!("malformed VLM JSONL record: {e}")))?;

    if raw.messages.is_empty() || raw.messages.len() > MAX_MESSAGES_PER_EXAMPLE {
        return Err(LmTrainError::InvalidInput(format!(
            "messages count {} must be in 1..={MAX_MESSAGES_PER_EXAMPLE}",
            raw.messages.len()
        )));
    }

    // Collect optional top-level LLaVA `image` / `images` list.
    let mut top_images: Vec<String> = Vec::new();
    if let Some(img) = raw.image {
        top_images.push(img);
    }
    top_images.extend(raw.images);
    let mut top_img_cursor = 0_usize;

    let mut parsed_msgs = Vec::with_capacity(raw.messages.len());
    let mut total_images = 0_usize;

    for msg in raw.messages {
        let role = msg.role.trim().to_ascii_lowercase();
        if !matches!(role.as_str(), "system" | "user" | "assistant") {
            return Err(LmTrainError::InvalidInput(format!(
                "unsupported message role `{}` (expected system, user, or assistant)",
                truncate_for_err(&msg.role)
            )));
        }
        let mut parts = Vec::new();
        let mut text_bytes = 0_usize;
        match msg.content {
            RawVlmContent::Text(txt) => {
                text_bytes = text_bytes.saturating_add(txt.len());
                if text_bytes > MAX_TEXT_CONTENT_BYTES {
                    return Err(LmTrainError::InvalidInput(format!(
                        "message text exceeds {MAX_TEXT_CONTENT_BYTES} bytes"
                    )));
                }
                if txt.contains("<image>") {
                    let segments: Vec<&str> = txt.split("<image>").collect();
                    for (idx, seg) in segments.iter().enumerate() {
                        if !seg.is_empty() {
                            parts.push(ParsedPart::Text((*seg).to_owned()));
                        }
                        if idx + 1 < segments.len() {
                            let img_ref = top_images.get(top_img_cursor).ok_or_else(|| {
                                LmTrainError::InvalidInput(
                                    "`<image>` placeholder has no matching entry in `images`"
                                        .to_owned(),
                                )
                            })?;
                            top_img_cursor += 1;
                            total_images += 1;
                            parts.push(ParsedPart::ImageRef(img_ref.clone()));
                        }
                    }
                } else {
                    parts.push(ParsedPart::Text(txt));
                }
            }
            RawVlmContent::Parts(raw_parts) => {
                if raw_parts.len() > 64 {
                    return Err(LmTrainError::InvalidInput(
                        "message content array exceeds 64 parts".to_owned(),
                    ));
                }
                for p in raw_parts {
                    match p.kind.trim().to_ascii_lowercase().as_str() {
                        "text" => {
                            let t = p.text.unwrap_or_default();
                            text_bytes = text_bytes.saturating_add(t.len());
                            if text_bytes > MAX_TEXT_CONTENT_BYTES {
                                return Err(LmTrainError::InvalidInput(format!(
                                    "message text exceeds {MAX_TEXT_CONTENT_BYTES} bytes"
                                )));
                            }
                            parts.push(ParsedPart::Text(t));
                        }
                        "image_url" => {
                            let url = match p.image_url {
                                Some(RawImageUrlField::Url(u)) => u,
                                Some(RawImageUrlField::Obj { url }) => url,
                                None => {
                                    return Err(LmTrainError::InvalidInput(
                                        "`image_url` content block missing `image_url` field"
                                            .to_owned(),
                                    ));
                                }
                            };
                            total_images += 1;
                            parts.push(ParsedPart::ImageRef(url));
                        }
                        "image" => {
                            let img_ref = if let Some(src) = p.image {
                                src
                            } else if let Some(src) = top_images.get(top_img_cursor) {
                                top_img_cursor += 1;
                                src.clone()
                            } else {
                                return Err(LmTrainError::InvalidInput(
                                    "`image` content block missing `image` path or `images` entry"
                                        .to_owned(),
                                ));
                            };
                            total_images += 1;
                            parts.push(ParsedPart::ImageRef(img_ref));
                        }
                        other => {
                            return Err(LmTrainError::InvalidInput(format!(
                                "unsupported multimodal content part type `{}`",
                                truncate_for_err(other)
                            )));
                        }
                    }
                }
            }
        }
        if total_images > cfg.max_images_per_example {
            return Err(LmTrainError::InvalidInput(format!(
                "example contains {total_images} images, exceeding max_images_per_example={}",
                cfg.max_images_per_example
            )));
        }
        parsed_msgs.push(ParsedMessage { role, parts });
    }

    // If top-level `images` were supplied without explicit `<image>` placeholders, attach them to
    // the first user turn so shorthand LLaVA datasets work seamlessly.
    if top_img_cursor < top_images.len() {
        let remaining = top_images.len() - top_img_cursor;
        if total_images.saturating_add(remaining) > cfg.max_images_per_example {
            return Err(LmTrainError::InvalidInput(format!(
                "example contains {} images, exceeding max_images_per_example={}",
                total_images + remaining,
                cfg.max_images_per_example
            )));
        }
        let user_msg = parsed_msgs
            .iter_mut()
            .find(|m| m.role == "user")
            .ok_or_else(|| {
                LmTrainError::InvalidInput(
                    "top-level `images` provided without a `user` message".to_owned(),
                )
            })?;
        let mut prefix: Vec<ParsedPart> = top_images[top_img_cursor..]
            .iter()
            .cloned()
            .map(ParsedPart::ImageRef)
            .collect();
        prefix.append(&mut user_msg.parts);
        user_msg.parts = prefix;
    }

    build_vlm_example(&parsed_msgs, sandbox_root, tokenizer, cfg)
}

fn build_vlm_example(
    messages: &[ParsedMessage],
    sandbox_root: &Path,
    tokenizer: Option<&Tokenizer>,
    cfg: &VlmDataConfig,
) -> Result<VlmSftExample> {
    let mut input_ids: Vec<u32> = Vec::new();
    // `is_assistant_token[i]` is `true` ONLY for assistant response tokens (never prompt, role
    // prefix, vision boundary, or image placeholder tokens).
    let mut is_assistant_token: Vec<bool> = Vec::new();
    let mut images: Vec<PreprocessedImage> = Vec::new();
    let mut image_spans: Vec<VlmImageSpan> = Vec::new();

    for msg in messages {
        let is_assistant = msg.role == "assistant";
        let header = format!("<|im_start|>{}\n", msg.role);
        let header_ids = encode_text_segment(&header, tokenizer, cfg)?;
        input_ids.extend_from_slice(&header_ids);
        is_assistant_token.resize(input_ids.len(), false);

        for part in &msg.parts {
            match part {
                ParsedPart::Text(txt) => {
                    if txt.is_empty() {
                        continue;
                    }
                    let ids = encode_text_segment(txt, tokenizer, cfg)?;
                    input_ids.extend_from_slice(&ids);
                    is_assistant_token.resize(input_ids.len(), is_assistant);
                }
                ParsedPart::ImageRef(src) => {
                    if is_assistant {
                        return Err(LmTrainError::InvalidInput(
                            "assistant turns cannot contain input image placeholders".to_owned(),
                        ));
                    }
                    let decoded = validate_and_load_image_source(src, sandbox_root, &cfg.image)?;
                    let pre = preprocess_image(&decoded, &cfg.image)?;
                    let num_vis_tokens = pre
                        .grid_thw
                        .num_merged_tokens(cfg.image.spatial_merge_size)
                        .max(1);

                    if let Some(vs) = cfg.vision_start_token_id {
                        input_ids.push(vs);
                        is_assistant_token.push(false);
                    }
                    let start_token = input_ids.len();
                    input_ids.resize(start_token + num_vis_tokens, cfg.image_token_id);
                    is_assistant_token.resize(input_ids.len(), false);
                    image_spans.push(VlmImageSpan {
                        start_token,
                        num_tokens: num_vis_tokens,
                        grid_thw: pre.grid_thw,
                    });
                    images.push(pre);
                    if let Some(ve) = cfg.vision_end_token_id {
                        input_ids.push(ve);
                        is_assistant_token.push(false);
                    }
                }
            }
        }

        // End of turn token: supervised only for assistant turns.
        input_ids.push(cfg.eos_token_id);
        is_assistant_token.push(is_assistant);
    }

    if input_ids.len() > cfg.max_seq_len {
        return Err(LmTrainError::InvalidInput(format!(
            "multimodal sequence length {} exceeds max_seq_len={} (increase --max-seq-len or \
             reduce --max-image-pixels)",
            input_ids.len(),
            cfg.max_seq_len
        )));
    }
    if input_ids.len() < 2 {
        return Err(LmTrainError::InvalidInput(
            "multimodal sequence must contain at least 2 tokens".to_owned(),
        ));
    }

    // Causal shifted targets: position `i` predicts `input_ids[i + 1]` iff `i + 1` is an
    // assistant token (and NOT an image placeholder).
    let seq_len = input_ids.len();
    let mut targets = vec![CCE_IGNORE_INDEX; seq_len];
    let mut supervised_tokens = 0_usize;
    for i in 0..(seq_len - 1) {
        let next_id = input_ids[i + 1];
        if is_assistant_token[i + 1] && next_id != cfg.image_token_id {
            targets[i] = next_id;
            supervised_tokens += 1;
        }
    }
    if supervised_tokens == 0 {
        return Err(LmTrainError::InvalidInput(
            "example contains zero supervised assistant tokens".to_owned(),
        ));
    }

    let mrope_positions =
        build_mrope_3d_positions(seq_len, &image_spans, cfg.image.spatial_merge_size);

    Ok(VlmSftExample {
        input_ids,
        targets,
        images,
        image_spans,
        mrope_positions,
        supervised_tokens,
    })
}

/// Builds 3D mRoPE position IDs `[3, seq_len]` (`(t, h, w)`) aligning text tokens along the
/// diagonal `(p, p, p)` and image span tokens along their 2D merged spatial grid `(p, p + r,
/// p + c)`.
#[must_use]
pub fn build_mrope_3d_positions(
    seq_len: usize,
    spans: &[VlmImageSpan],
    spatial_merge_size: usize,
) -> [Vec<i32>; 3] {
    let m = spatial_merge_size.max(1);
    let mut pos_t = vec![0_i32; seq_len];
    let mut pos_h = vec![0_i32; seq_len];
    let mut pos_w = vec![0_i32; seq_len];
    let mut span_idx = 0_usize;
    let mut tok = 0_usize;
    let mut cur_pos = 0_i32;

    while tok < seq_len {
        if let Some(sp) = spans.get(span_idx)
            && tok == sp.start_token
        {
            let mh = (sp.grid_thw.h / m).max(1);
            let mw = (sp.grid_thw.w / m).max(1);
            for k in 0..sp.num_tokens {
                if tok + k >= seq_len {
                    break;
                }
                let r = (k / mw) as i32;
                let c = (k % mw) as i32;
                pos_t[tok + k] = cur_pos;
                pos_h[tok + k] = cur_pos + r;
                pos_w[tok + k] = cur_pos + c;
            }
            tok += sp.num_tokens;
            cur_pos += (mh.max(mw)) as i32;
            span_idx += 1;
        } else {
            pos_t[tok] = cur_pos;
            pos_h[tok] = cur_pos;
            pos_w[tok] = cur_pos;
            tok += 1;
            cur_pos += 1;
        }
    }

    [pos_t, pos_h, pos_w]
}

fn encode_text_segment(
    text: &str,
    tokenizer: Option<&Tokenizer>,
    cfg: &VlmDataConfig,
) -> Result<Vec<u32>> {
    if let Some(tok) = tokenizer {
        let enc = tok
            .encode(text, false)
            .map_err(|e| LmTrainError::InvalidInput(format!("tokenizer encode failed: {e}")))?;
        let mut ids = Vec::with_capacity(enc.get_ids().len());
        for &id in enc.get_ids() {
            if usize::try_from(id).unwrap_or(usize::MAX) >= cfg.vocab_size {
                return Err(LmTrainError::InvalidInput(format!(
                    "token ID {id} out of range for vocab_size={}",
                    cfg.vocab_size
                )));
            }
            ids.push(id);
        }
        return Ok(ids);
    }

    // Deterministic byte-level fallback tokenizer reserving special vision/EOS IDs.
    let usable = (cfg.vocab_size as u32).saturating_sub(4).max(1);
    let mut ids = Vec::with_capacity(text.len());
    for b in text.bytes() {
        let mut id = u32::from(b) % usable;
        if id == cfg.image_token_id
            || id == cfg.eos_token_id
            || cfg.vision_start_token_id == Some(id)
            || cfg.vision_end_token_id == Some(id)
        {
            id = (id + 1) % usable;
        }
        ids.push(id);
    }
    Ok(ids)
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    out: &mut String,
    max_bytes: usize,
) -> Result<usize> {
    let mut buf = Vec::new();
    let mut total = 0_usize;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            break;
        }
        let nl_pos = avail.iter().position(|&b| b == b'\n');
        let take = nl_pos.map_or(avail.len(), |p| p + 1);
        total = total.saturating_add(take);
        if total > max_bytes {
            return Err(LmTrainError::InvalidInput(format!(
                "JSONL line exceeds maximum {max_bytes} bytes"
            )));
        }
        buf.extend_from_slice(&avail[..take]);
        reader.consume(take);
        if nl_pos.is_some() {
            break;
        }
    }
    if buf.is_empty() {
        return Ok(0);
    }
    let s = String::from_utf8(buf)
        .map_err(|e| LmTrainError::InvalidInput(format!("non-UTF-8 JSONL line: {e}")))?;
    out.push_str(&s);
    Ok(total)
}

/// Loads a multimodal JSONL dataset, automatically loading `model_dir/tokenizer.json` when
/// present (falling back to the deterministic byte tokenizer when absent).
///
/// # Errors
/// Propagates tokenizer load, JSONL parse, or image security validation errors.
#[allow(clippy::disallowed_methods)]
pub fn load_vlm_sft_jsonl_for_model_dir(
    jsonl_path: &Path,
    sandbox_root: &Path,
    model_dir: Option<&Path>,
    cfg: &VlmDataConfig,
) -> Result<Vec<VlmSftExample>> {
    let tok_opt = model_dir
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.is_file())
        .map(|p| {
            Tokenizer::from_file(&p).map_err(|e| {
                LmTrainError::Config(format!("failed to load tokenizer {}: {e}", p.display()))
            })
        })
        .transpose()?;
    load_vlm_sft_jsonl(jsonl_path, sandbox_root, tok_opt.as_ref(), cfg)
}

/// Resolves the canonical sandbox root for relative image paths: uses `explicit_root` when
/// provided, otherwise falls back to the parent directory of `dataset_path`.
#[must_use]
pub fn resolve_image_sandbox_root(dataset_path: &Path, explicit_root: Option<&Path>) -> PathBuf {
    if let Some(r) = explicit_root {
        return r.to_path_buf();
    }
    dataset_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn truncate_for_err(s: &str) -> String {
    if s.chars().count() <= 96 {
        s.to_owned()
    } else {
        let head: String = s.chars().take(96).collect();
        format!("{head}...")
    }
}
