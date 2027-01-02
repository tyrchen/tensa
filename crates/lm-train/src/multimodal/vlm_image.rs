//! Zero-dependency, panic-free, decompression-bomb-safe image decoding and VLM dynamic-resolution
//! preprocessing (`PNG`, baseline `JPEG`, `data:image/...` base64, bilinear resize, and
//! patch-aligned CHW normalization).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{map_t, vlm_deflate::zlib_inflate, vlm_jpeg::decode_jpeg_baseline};
use crate::error::{LmTrainError, Result};

/// Hard ceiling on decoded image width or height to defend against pixel-flood DoS.
pub const HARD_MAX_IMAGE_DIMENSION: u32 = 8192;
/// Hard ceiling on raw decoded RGB/PNG scanline bytes (64 MiB) to defend against decompression
/// bombs.
pub const HARD_MAX_DECODED_BYTES: usize = 64 * 1024 * 1024;
/// Hard ceiling on single image input file/payload size (24 MiB).
pub const HARD_MAX_IMAGE_FILE_BYTES: usize = 24 * 1024 * 1024;

/// 3D temporal/height/width patch grid metadata for VLM mRoPE / 2D RoPE alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGridThw {
    /// Temporal grid dimension (`1` for still images).
    pub t: usize,
    /// Patch grid height (`H_aligned / patch_size`).
    pub h: usize,
    /// Patch grid width (`W_aligned / patch_size`).
    pub w: usize,
}

impl ImageGridThw {
    /// Total raw ViT patches (`t * h * w`).
    #[must_use]
    pub const fn num_patches(self) -> usize {
        self.t.saturating_mul(self.h).saturating_mul(self.w)
    }

    /// Number of merged visual tokens injected into the LLM sequence (`t * (h/m) * (w/m)`).
    #[must_use]
    pub const fn num_merged_tokens(self, spatial_merge_size: usize) -> usize {
        let m = if spatial_merge_size == 0 {
            1
        } else {
            spatial_merge_size
        };
        self.t.saturating_mul(self.h / m).saturating_mul(self.w / m)
    }
}

/// Image decoding and dynamic-resolution preprocessing configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImagePreprocessConfig {
    /// Vision encoder patch size (`14` or `16` for production VLMs, `4` for nano tests).
    pub patch_size: usize,
    /// Spatial patch merge size (`2` for Qwen2.5-VL / Qwen3-VL, `1` for Pixtral).
    pub spatial_merge_size: usize,
    /// Minimum aligned pixel area (`H_aligned * W_aligned`).
    pub min_pixels: usize,
    /// Maximum aligned pixel area (`H_aligned * W_aligned`).
    pub max_pixels: usize,
    /// Maximum allowed decoded source image width or height (pixels).
    pub max_dimension: u32,
    /// Maximum allowed encoded file or data-URI payload size in bytes.
    pub max_file_bytes: usize,
    /// Channel normalization mean (RGB, `[0, 1]` scale).
    pub mean: [f32; 3],
    /// Channel normalization std (RGB, `[0, 1]` scale).
    pub std: [f32; 3],
}

impl Default for ImagePreprocessConfig {
    fn default() -> Self {
        Self {
            patch_size: 14,
            spatial_merge_size: 2,
            min_pixels: 28 * 28,
            max_pixels: 1024 * 1024,
            max_dimension: 4096,
            max_file_bytes: 20 * 1024 * 1024,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        }
    }
}

impl ImagePreprocessConfig {
    /// Builds a preprocessing config aligned with a vision tower's `(patch_size,
    /// spatial_merge_size)` and caller `max_pixels` budget.
    #[must_use]
    pub fn for_vision(patch_size: usize, spatial_merge_size: usize, max_pixels: usize) -> Self {
        let factor = patch_size.max(1).saturating_mul(spatial_merge_size.max(1));
        let min_pixels = factor.saturating_mul(factor);
        Self {
            patch_size: patch_size.max(1),
            spatial_merge_size: spatial_merge_size.max(1),
            min_pixels,
            max_pixels: max_pixels.max(min_pixels),
            ..Self::default()
        }
    }

    /// Validates all bounds against hard security ceilings.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid or unbounded parameters.
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0 || self.spatial_merge_size == 0 {
            return Err(LmTrainError::Config(
                "patch_size and spatial_merge_size must be >= 1".to_owned(),
            ));
        }
        if self.max_dimension == 0 || self.max_dimension > HARD_MAX_IMAGE_DIMENSION {
            return Err(LmTrainError::Config(format!(
                "max_dimension must be in 1..={HARD_MAX_IMAGE_DIMENSION}, got {}",
                self.max_dimension
            )));
        }
        if self.max_file_bytes == 0 || self.max_file_bytes > HARD_MAX_IMAGE_FILE_BYTES {
            return Err(LmTrainError::Config(format!(
                "max_file_bytes must be in 1..={HARD_MAX_IMAGE_FILE_BYTES}, got {}",
                self.max_file_bytes
            )));
        }
        if self.min_pixels == 0 || self.max_pixels < self.min_pixels {
            return Err(LmTrainError::Config(format!(
                "invalid pixel bounds: min_pixels={}, max_pixels={}",
                self.min_pixels, self.max_pixels
            )));
        }
        for (i, &s) in self.std.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(LmTrainError::Config(format!(
                    "image normalization std[{i}] must be positive finite, got {s}"
                )));
            }
        }
        Ok(())
    }
}

/// Decoded 8-bit sRGB image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRgbImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Packed row-major RGB8 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

/// Normalized, patch-aligned CHW image tensor + dynamic-resolution grid metadata.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Normalized FP32 pixel tensor in `[1, 3, height, width]` CHW layout.
    pub pixel_values: Vec<f32>,
    /// Aligned pixel height (`grid_thw.h * patch_size`).
    pub height: usize,
    /// Aligned pixel width (`grid_thw.w * patch_size`).
    pub width: usize,
    /// 3D grid metadata `(t=1, h, w)` for 3D mRoPE / 2D RoPE alignment.
    pub grid_thw: ImageGridThw,
}

impl PreprocessedImage {
    /// Uploads this preprocessed image to `dev` as a `[1, 3, H, W]` FP32 tensor.
    ///
    /// # Errors
    /// Propagates tensor allocation errors.
    pub fn to_tensor<B: PrimBackend>(&self, dev: &Device<B>) -> Result<Tensor<B>> {
        Tensor::from_slice_f32(dev, &self.pixel_values, [1, 3, self.height, self.width])
            .map_err(map_t)
    }
}

/// Decodes a `data:image/{png,jpeg,jpg,webp};base64,...` URI with strict payload & pixel caps.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on unsupported MIME type, malformed base64, or
/// oversized/corrupt image data.
pub fn decode_data_uri_image(uri: &str, cfg: &ImagePreprocessConfig) -> Result<DecodedRgbImage> {
    cfg.validate()?;
    let rest = uri.strip_prefix("data:").ok_or_else(|| {
        LmTrainError::InvalidInput("expected `data:image/...;base64,...` URI".to_owned())
    })?;
    let (header, payload) = rest.split_once(',').ok_or_else(|| {
        LmTrainError::InvalidInput("malformed data URI: missing comma separator".to_owned())
    })?;
    let header_lower = header.trim().to_ascii_lowercase();
    let allowed = matches!(
        header_lower.as_str(),
        "image/png;base64" | "image/jpeg;base64" | "image/jpg;base64" | "image/webp;base64"
    );
    if !allowed {
        return Err(LmTrainError::InvalidInput(format!(
            "unsupported image data URI media type `{header}` (allowed: png, jpeg, webp with \
             base64)"
        )));
    }
    let raw = decode_base64(payload, cfg.max_file_bytes)?;
    decode_image_bytes(&raw, cfg)
}

/// Decodes standard RFC 4648 base64 (ignoring ASCII whitespace) up to `max_decoded_bytes`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on invalid characters, padding, or size overflow.
pub fn decode_base64(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>> {
    let mut cleaned = Vec::with_capacity(input.len().min(max_decoded_bytes.saturating_mul(2)));
    for b in input.bytes() {
        if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
            continue;
        }
        cleaned.push(b);
        if (cleaned.len() / 4).saturating_mul(3) > max_decoded_bytes.saturating_add(3) {
            return Err(LmTrainError::InvalidInput(format!(
                "base64 payload exceeds limit of {max_decoded_bytes} decoded bytes"
            )));
        }
    }
    if cleaned.is_empty() || !cleaned.len().is_multiple_of(4) {
        return Err(LmTrainError::InvalidInput(
            "invalid base64 length (must be non-empty multiple of 4)".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    let mut i = 0_usize;
    while i < cleaned.len() {
        let c0 = cleaned[i];
        let c1 = cleaned[i + 1];
        let c2 = cleaned[i + 2];
        let c3 = cleaned[i + 3];
        let v0 = b64_val(c0)?;
        let v1 = b64_val(c1)?;
        let pad2 = c2 == b'=';
        let pad3 = c3 == b'=';
        if pad2 && !pad3 {
            return Err(LmTrainError::InvalidInput(
                "invalid base64 padding".to_owned(),
            ));
        }
        if (pad2 || pad3) && i + 4 != cleaned.len() {
            return Err(LmTrainError::InvalidInput(
                "unexpected base64 padding before end of stream".to_owned(),
            ));
        }
        out.push((v0 << 2) | (v1 >> 4));
        if !pad2 {
            let v2 = b64_val(c2)?;
            out.push((v1 << 4) | (v2 >> 2));
            if !pad3 {
                let v3 = b64_val(c3)?;
                out.push((v2 << 6) | v3);
            }
        }
        if out.len() > max_decoded_bytes {
            return Err(LmTrainError::InvalidInput(format!(
                "decoded base64 payload exceeds {max_decoded_bytes} bytes"
            )));
        }
        i += 4;
    }
    Ok(out)
}

fn b64_val(b: u8) -> Result<u8> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' | b'-' => Ok(62),
        b'/' | b'_' => Ok(63),
        _ => Err(LmTrainError::InvalidInput(format!(
            "invalid base64 byte 0x{b:02x}"
        ))),
    }
}

/// Decodes raw image bytes (`PNG`, baseline `JPEG`, or `PPM P6`) enforcing strict dimension and
/// decompression-bomb bounds.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] on corrupt, unsupported, or oversized images.
pub fn decode_image_bytes(bytes: &[u8], cfg: &ImagePreprocessConfig) -> Result<DecodedRgbImage> {
    cfg.validate()?;
    if bytes.is_empty() {
        return Err(LmTrainError::InvalidInput("empty image payload".to_owned()));
    }
    if bytes.len() > cfg.max_file_bytes {
        return Err(LmTrainError::InvalidInput(format!(
            "image payload {} bytes exceeds max_file_bytes={}",
            bytes.len(),
            cfg.max_file_bytes
        )));
    }
    if bytes.len() >= 8 && bytes[..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
        return decode_png(bytes, cfg);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        return decode_jpeg_baseline(bytes, cfg);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Err(LmTrainError::InvalidInput(
            "WebP container detected; convert to PNG or baseline JPEG for zero-dependency VLM \
             loading"
                .to_owned(),
        ));
    }
    Err(LmTrainError::InvalidInput(
        "unrecognized image format (expected PNG or baseline JPEG)".to_owned(),
    ))
}

/// Computes dynamic-resolution patch-aligned `(target_h, target_w)` respecting aspect ratio,
/// `min_pixels`, `max_pixels`, and divisibility by `patch_size * spatial_merge_size`.
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if dimensions are zero or invalid.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn compute_dynamic_resolution(
    src_h: u32,
    src_w: u32,
    cfg: &ImagePreprocessConfig,
) -> Result<(usize, usize)> {
    cfg.validate()?;
    if src_h == 0 || src_w == 0 {
        return Err(LmTrainError::InvalidInput(
            "image width and height must be >= 1".to_owned(),
        ));
    }
    let factor = cfg
        .patch_size
        .checked_mul(cfg.spatial_merge_size)
        .ok_or_else(|| LmTrainError::Config("patch factor overflow".to_owned()))?;
    let f = factor as f64;
    let mut h_bar = (((src_h as f64) / f).round() as usize).max(1) * factor;
    let mut w_bar = (((src_w as f64) / f).round() as usize).max(1) * factor;

    let area = h_bar.saturating_mul(w_bar);
    if area > cfg.max_pixels {
        let beta = ((src_h as f64 * src_w as f64) / (cfg.max_pixels as f64)).sqrt();
        h_bar = (((src_h as f64) / beta / f).floor() as usize).max(1) * factor;
        w_bar = (((src_w as f64) / beta / f).floor() as usize).max(1) * factor;
    } else if area < cfg.min_pixels {
        let beta = ((cfg.min_pixels as f64) / (src_h as f64 * src_w as f64)).sqrt();
        h_bar = (((src_h as f64) * beta / f).ceil() as usize).max(1) * factor;
        w_bar = (((src_w as f64) * beta / f).ceil() as usize).max(1) * factor;
    }
    // Clamp one final time if ceil overshot max_pixels.
    while h_bar.saturating_mul(w_bar) > cfg.max_pixels && (h_bar > factor || w_bar > factor) {
        if h_bar >= w_bar && h_bar > factor {
            h_bar -= factor;
        } else if w_bar > factor {
            w_bar -= factor;
        } else {
            break;
        }
    }
    Ok((h_bar, w_bar))
}

/// Resizes `img` to patch-aligned dynamic resolution and normalizes into `[1, 3, H, W]` CHW FP32.
///
/// # Errors
/// Propagates validation or dimension errors.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn preprocess_image(
    img: &DecodedRgbImage,
    cfg: &ImagePreprocessConfig,
) -> Result<PreprocessedImage> {
    cfg.validate()?;
    if img.width == 0 || img.height == 0 {
        return Err(LmTrainError::InvalidInput(
            "decoded image has zero dimension".to_owned(),
        ));
    }
    if img.width > cfg.max_dimension || img.height > cfg.max_dimension {
        return Err(LmTrainError::InvalidInput(format!(
            "image dimensions {}x{} exceed max_dimension={}",
            img.width, img.height, cfg.max_dimension
        )));
    }
    let expected_len = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| LmTrainError::InvalidInput("image pixel count overflow".to_owned()))?;
    if img.rgb.len() != expected_len {
        return Err(LmTrainError::InvalidInput(format!(
            "RGB buffer length {} != expected {expected_len}",
            img.rgb.len()
        )));
    }

    let (dst_h, dst_w) = compute_dynamic_resolution(img.height, img.width, cfg)?;
    let src_h = img.height as usize;
    let src_w = img.width as usize;
    let plane = dst_h.saturating_mul(dst_w);
    let mut pixel_values = vec![0.0_f32; 3 * plane];

    for dy in 0..dst_h {
        let sy_f = if dst_h == 1 {
            0.0_f32
        } else {
            ((dy as f32 + 0.5) * (src_h as f32) / (dst_h as f32) - 0.5)
                .clamp(0.0, (src_h - 1) as f32)
        };
        let y0 = sy_f.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy_f - (y0 as f32);

        for dx in 0..dst_w {
            let sx_f = if dst_w == 1 {
                0.0_f32
            } else {
                ((dx as f32 + 0.5) * (src_w as f32) / (dst_w as f32) - 0.5)
                    .clamp(0.0, (src_w - 1) as f32)
            };
            let x0 = sx_f.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx_f - (x0 as f32);

            let i00 = (y0 * src_w + x0) * 3;
            let i01 = (y0 * src_w + x1) * 3;
            let i10 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;
            let dst_idx = dy * dst_w + dx;

            for c in 0..3 {
                let v00 = f32::from(img.rgb[i00 + c]);
                let v01 = f32::from(img.rgb[i01 + c]);
                let v10 = f32::from(img.rgb[i10 + c]);
                let v11 = f32::from(img.rgb[i11 + c]);
                let top = v00 + (v01 - v00) * wx;
                let bot = v10 + (v11 - v10) * wx;
                let val = (top + (bot - top) * wy) / 255.0;
                pixel_values[c * plane + dst_idx] = (val - cfg.mean[c]) / cfg.std[c];
            }
        }
    }

    Ok(PreprocessedImage {
        pixel_values,
        height: dst_h,
        width: dst_w,
        grid_thw: ImageGridThw {
            t: 1,
            h: dst_h / cfg.patch_size,
            w: dst_w / cfg.patch_size,
        },
    })
}

/// Encodes an 8-bit RGB buffer into a standards-compliant PNG (uncompressed zlib stored blocks
/// with valid CRC-32 and Adler-32 checksums).
///
/// # Errors
/// Returns [`LmTrainError::InvalidInput`] if dimensions or buffer length are invalid.
pub fn encode_rgb8_png(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    if width == 0
        || height == 0
        || width > HARD_MAX_IMAGE_DIMENSION
        || height > HARD_MAX_IMAGE_DIMENSION
    {
        return Err(LmTrainError::InvalidInput(format!(
            "invalid PNG dimensions {width}x{height}"
        )));
    }
    let row_bytes = (width as usize)
        .checked_mul(3)
        .ok_or_else(|| LmTrainError::InvalidInput("PNG row overflow".to_owned()))?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| LmTrainError::InvalidInput("PNG size overflow".to_owned()))?;
    if rgb.len() != expected {
        return Err(LmTrainError::InvalidInput(format!(
            "encode_rgb8_png rgb len {} != {expected}",
            rgb.len()
        )));
    }

    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw_scanlines.push(0_u8); // Filter type 0 (None)
        raw_scanlines.extend_from_slice(&rgb[y * row_bytes..(y + 1) * row_bytes]);
    }

    // Wrap raw scanlines in zlib stored-block stream (RFC 1950 + RFC 1951 BTYPE=00).
    let mut zlib = Vec::with_capacity(raw_scanlines.len() + 64);
    zlib.push(0x78); // CMF: deflate, 32K window
    zlib.push(0x01); // FLG: no dict, check bits valid (0x7801 % 31 == 0)
    let mut offset = 0_usize;
    while offset < raw_scanlines.len() || offset == 0 {
        let rem = raw_scanlines.len().saturating_sub(offset);
        let chunk_len = rem.min(65_535);
        let is_final = offset + chunk_len >= raw_scanlines.len();
        zlib.push(u8::from(is_final)); // BFINAL | BTYPE=00
        let len_u16 = chunk_len as u16;
        let nlen_u16 = !len_u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&nlen_u16.to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines[offset..offset + chunk_len]);
        offset += chunk_len;
        if is_final {
            break;
        }
    }
    zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0_u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolor RGB
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn write_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % MOD;
        s2 = (s2 + s1) % MOD;
    }
    (s2 << 16) | s1
}

// ---------------------------------------------------------------------------
// Complete Pure-Rust PNG + RFC 1950/1951 Deflate Decoder
// ---------------------------------------------------------------------------

fn decode_png(bytes: &[u8], cfg: &ImagePreprocessConfig) -> Result<DecodedRgbImage> {
    let mut pos = 8_usize;
    let mut width = 0_u32;
    let mut height = 0_u32;
    let mut bit_depth = 0_u8;
    let mut color_type = 0_u8;
    let mut saw_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            return Err(LmTrainError::InvalidInput(
                "PNG chunk length overflow".to_owned(),
            ));
        };
        if data_end + 4 > bytes.len() {
            return Err(LmTrainError::InvalidInput("truncated PNG chunk".to_owned()));
        }
        let chunk_data = &bytes[data_start..data_end];
        pos = data_end + 4;

        match ctype {
            b"IHDR" => {
                if chunk_data.len() != 13 {
                    return Err(LmTrainError::InvalidInput(
                        "invalid PNG IHDR length".to_owned(),
                    ));
                }
                width = u32::from_be_bytes([
                    chunk_data[0],
                    chunk_data[1],
                    chunk_data[2],
                    chunk_data[3],
                ]);
                height = u32::from_be_bytes([
                    chunk_data[4],
                    chunk_data[5],
                    chunk_data[6],
                    chunk_data[7],
                ]);
                bit_depth = chunk_data[8];
                color_type = chunk_data[9];
                let interlace = chunk_data[12];
                saw_ihdr = true;
                if width == 0
                    || height == 0
                    || width > cfg.max_dimension
                    || height > cfg.max_dimension
                {
                    return Err(LmTrainError::InvalidInput(format!(
                        "PNG dimensions {width}x{height} exceed limit {}",
                        cfg.max_dimension
                    )));
                }
                if interlace != 0 {
                    return Err(LmTrainError::InvalidInput(
                        "interlaced Adam7 PNG is not supported".to_owned(),
                    ));
                }
            }
            b"PLTE" => {
                if !chunk_data.len().is_multiple_of(3) {
                    return Err(LmTrainError::InvalidInput(
                        "invalid PNG PLTE chunk".to_owned(),
                    ));
                }
                palette = chunk_data.as_chunks::<3>().0.to_vec();
            }
            b"IDAT" => {
                if idat.len().saturating_add(chunk_data.len()) > cfg.max_file_bytes {
                    return Err(LmTrainError::InvalidInput(
                        "PNG IDAT exceeds max_file_bytes".to_owned(),
                    ));
                }
                idat.extend_from_slice(chunk_data);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if !saw_ihdr || idat.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "malformed PNG: missing IHDR or IDAT".to_owned(),
        ));
    }
    let samples_per_pixel: usize = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => {
            return Err(LmTrainError::InvalidInput(format!(
                "unsupported PNG color_type={color_type}"
            )));
        }
    };
    if !matches!(bit_depth, 8 | 16) || (color_type == 3 && bit_depth != 8) {
        return Err(LmTrainError::InvalidInput(format!(
            "unsupported PNG bit_depth={bit_depth} for color_type={color_type}"
        )));
    }
    let bpp = samples_per_pixel * usize::from(bit_depth / 8);
    let stride = (width as usize)
        .checked_mul(bpp)
        .ok_or_else(|| LmTrainError::InvalidInput("PNG stride overflow".to_owned()))?;
    let expected_raw = stride
        .checked_add(1)
        .and_then(|r| r.checked_mul(height as usize))
        .ok_or_else(|| LmTrainError::InvalidInput("PNG raw size overflow".to_owned()))?;
    if expected_raw > HARD_MAX_DECODED_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "PNG decompressed size {expected_raw} exceeds hard limit {HARD_MAX_DECODED_BYTES}"
        )));
    }

    let raw = zlib_inflate(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(LmTrainError::InvalidInput(format!(
            "PNG decompressed byte count {} != expected {expected_raw}",
            raw.len()
        )));
    }

    let mut prev_row = vec![0_u8; stride];
    let mut cur_row = vec![0_u8; stride];
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);

    for y in 0..(height as usize) {
        let row_off = y * (stride + 1);
        let filter = raw[row_off];
        let src = &raw[row_off + 1..row_off + 1 + stride];
        for i in 0..stride {
            let a = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let b = prev_row[i];
            let c = if i >= bpp { prev_row[i - bpp] } else { 0 };
            let recon = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => src[i].wrapping_add(paeth_predictor(a, b, c)),
                _ => {
                    return Err(LmTrainError::InvalidInput(format!(
                        "invalid PNG scanline filter type {filter}"
                    )));
                }
            };
            cur_row[i] = recon;
        }

        let step = usize::from(bit_depth / 8);
        for x in 0..(width as usize) {
            let off = x * bpp;
            match color_type {
                0 => {
                    let g = cur_row[off];
                    rgb.extend_from_slice(&[g, g, g]);
                }
                2 => {
                    rgb.push(cur_row[off]);
                    rgb.push(cur_row[off + step]);
                    rgb.push(cur_row[off + 2 * step]);
                }
                3 => {
                    let idx = usize::from(cur_row[off]);
                    let entry = palette.get(idx).ok_or_else(|| {
                        LmTrainError::InvalidInput("PNG palette index out of range".to_owned())
                    })?;
                    rgb.extend_from_slice(entry);
                }
                4 => {
                    let g = cur_row[off];
                    rgb.extend_from_slice(&[g, g, g]);
                }
                6 => {
                    rgb.push(cur_row[off]);
                    rgb.push(cur_row[off + step]);
                    rgb.push(cur_row[off + 2 * step]);
                }
                _ => unreachable!(),
            }
        }
        prev_row.copy_from_slice(&cur_row);
    }

    Ok(DecodedRgbImage { width, height, rgb })
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ai = i32::from(a);
    let bi = i32::from(b);
    let ci = i32::from(c);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}
