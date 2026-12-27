//! Safe inline base64 / data-URI image decoding for `Inkling2ChatModel` multimodal prompts
//! (`clade:DES-525` §5.1).
//!
//! Enforces strict SSRF prevention (rejects remote/file URLs), base64 and decoded byte ceilings,
//! format allowlist (`PNG`/`JPEG`/`WebP`/`GIF`), pre-decoder [`image::Limits`] decompression-bomb
//! caps, EXIF orientation normalization, RGBA alpha compositing onto white, and aspect-preserving
//! downscaling so large Studio uploads fit comfortably within KV and vision scratch budgets.
#![forbid(unsafe_code)]

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use image::{ImageDecoder, ImageFormat, ImageReader, Limits, imageops::FilterType};

use crate::{
    config::Inkling2VisionConfig,
    error::{Inkling2Error, Result},
    vision::MAX_VISION_IMAGE_DIM,
};

/// Maximum inline images accepted per multimodal chat request.
pub const MAX_IMAGES: usize = 16;
/// Maximum raw string length of one base64 or `data:image/...;base64,...` payload (~16 MiB bin).
pub const MAX_IMAGE_CHARS: usize = 24 * 1024 * 1024;
/// Maximum decoded image file size in bytes (16 MiB).
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum decoded pixel count (16 megapixels) before pixel allocation to block zip/PNG bombs.
const MAX_DECODE_PIXELS: u64 = 16 * 1024 * 1024;
/// Maximum decoder internal allocation budget enforced via [`image::Limits`] (64 MiB).
const MAX_DECODER_ALLOC_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum longest side after aspect-preserving resize (`1280px` -> `<= 1024` vision tokens at
/// `40px` stride).
const MAX_VISION_LONG_SIDE: u32 = 1280;

#[inline]
fn starts_with_ascii_ci(s: &str, prefix: &[u8]) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn image_reader_limits() -> Limits {
    let mut limits = Limits::default();
    let max_side = MAX_VISION_IMAGE_DIM as u32;
    limits.max_image_width = Some(max_side);
    limits.max_image_height = Some(max_side);
    limits.max_alloc = Some(MAX_DECODER_ALLOC_BYTES);
    limits
}

/// Validates an inline image URI or raw base64 payload and returns the stripped base64 slice.
///
/// Rejects empty strings, payloads exceeding [`MAX_IMAGE_CHARS`], remote/file URLs (`http://`,
/// `https://`, `file://`, `ftp://`), and non-raster `data:` URIs (such as `image/svg+xml`).
/// Supports case-insensitive `data:` / `;base64,` headers and optional MIME parameters (e.g.
/// `data:image/png;charset=utf-8;BASE64,...`).
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on any violated security or format constraint.
pub fn validate_inline_image_uri(raw: &str) -> Result<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_IMAGE_CHARS {
        return Err(Inkling2Error::InvalidArgs(
            "image payload must be non-empty and within 16 MiB base64 limit".to_owned(),
        ));
    }
    if starts_with_ascii_ci(trimmed, b"http://")
        || starts_with_ascii_ci(trimmed, b"https://")
        || starts_with_ascii_ci(trimmed, b"file://")
        || starts_with_ascii_ci(trimmed, b"ftp://")
    {
        return Err(Inkling2Error::InvalidArgs(
            "remote HTTP(S), file://, or ftp:// image URLs are not fetched; pass inline base64 \
             `data:image/...;base64,...` data instead"
                .to_owned(),
        ));
    }
    if starts_with_ascii_ci(trimmed, b"data:") {
        let Some(rest) = trimmed.get(5..) else {
            return Err(Inkling2Error::InvalidArgs("malformed data URI".to_owned()));
        };
        let Some((header, b64_raw)) = rest.split_once(',') else {
            return Err(Inkling2Error::InvalidArgs(
                "malformed data URI: missing `,` delimiter".to_owned(),
            ));
        };
        let mut header_parts = header.split(';');
        let mime_lower = header_parts
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let has_base64 = header_parts.any(|seg| seg.trim().eq_ignore_ascii_case("base64"));
        if !has_base64 {
            return Err(Inkling2Error::InvalidArgs(
                "data URI must use `;base64,` encoding".to_owned(),
            ));
        }
        if !matches!(
            mime_lower.as_str(),
            "image/png" | "image/jpeg" | "image/jpg" | "image/webp" | "image/gif"
        ) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "unsupported image MIME type `{mime_lower}`; expected PNG/JPEG/WebP/GIF"
            )));
        }
        let b64 = b64_raw.trim();
        if b64.is_empty() {
            return Err(Inkling2Error::InvalidArgs(
                "empty base64 payload in data URI".to_owned(),
            ));
        }
        return Ok(b64);
    }
    Ok(trimmed)
}

fn decode_validated_image_bytes(data: &str) -> Result<Vec<u8>> {
    let b64 = validate_inline_image_uri(data)?;
    if b64.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err(Inkling2Error::InvalidArgs(format!(
            "base64 image exceeds {MAX_IMAGE_BYTES} byte decoded limit"
        )));
    }
    let raw = BASE64_STANDARD
        .decode(b64)
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image is not valid base64: {e}")))?;
    if raw.is_empty() || raw.len() > MAX_IMAGE_BYTES {
        return Err(Inkling2Error::InvalidArgs(format!(
            "decoded image size {} must be in 1..={MAX_IMAGE_BYTES} bytes",
            raw.len()
        )));
    }
    Ok(raw)
}

fn open_bounded_reader(raw: &[u8]) -> Result<ImageReader<Cursor<&[u8]>>> {
    let mut reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image header unreadable: {e}")))?;
    reader.limits(image_reader_limits());
    let format = reader.format().ok_or_else(|| {
        Inkling2Error::InvalidArgs("image could not be identified as PNG/JPEG/WebP/GIF".to_owned())
    })?;
    if !matches!(
        format,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif
    ) {
        return Err(Inkling2Error::InvalidArgs(format!(
            "unsupported image format {format:?}; expected PNG/JPEG/WebP/GIF"
        )));
    }
    Ok(reader)
}

fn validate_header_dims(w: u32, h: u32) -> Result<()> {
    let max_side = MAX_VISION_IMAGE_DIM as u32;
    if w == 0 || h == 0 || w.max(h) > max_side {
        return Err(Inkling2Error::InvalidArgs(format!(
            "image dimensions {w}x{h} must be in 1..={max_side}"
        )));
    }
    if u64::from(w).saturating_mul(u64::from(h)) > MAX_DECODE_PIXELS {
        return Err(Inkling2Error::InvalidArgs(format!(
            "image pixel count {w}x{h} exceeds {MAX_DECODE_PIXELS} decompression limit"
        )));
    }
    Ok(())
}

/// Computes resized dimensions matching `image::DynamicImage::resize(max, max, _)`.
fn aspect_downscaled_dims(w: u32, h: u32) -> (usize, usize) {
    if w <= MAX_VISION_LONG_SIDE && h <= MAX_VISION_LONG_SIDE {
        return (w as usize, h as usize);
    }
    let ratio = (f64::from(MAX_VISION_LONG_SIDE) / f64::from(w))
        .min(f64::from(MAX_VISION_LONG_SIDE) / f64::from(h));
    let nw = (f64::from(w) * ratio).round().max(1.0) as usize;
    let nh = (f64::from(h) * ratio).round().max(1.0) as usize;
    (nw, nh)
}

/// Inspects an inline image header (without decoding pixels or touching GPU) and returns the exact
/// number of vision tokens produced by [`crate::Inkling2VisionTower::encode_rgb_image`].
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on invalid URI, base64, format, or dimensions.
pub fn inspect_inline_image_vision_tokens(
    data: &str,
    vcfg: &Inkling2VisionConfig,
) -> Result<usize> {
    let align = vcfg
        .native_patch_size
        .checked_mul(vcfg.adapter_merge_size)
        .filter(|&v| v > 0)
        .ok_or_else(|| Inkling2Error::InvalidArgs("invalid vision patch/merge size".to_owned()))?;
    let raw = decode_validated_image_bytes(data)?;
    let reader = open_bounded_reader(&raw)?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image decoder init failed: {e}")))?;
    let (hdr_w, hdr_h) = decoder.dimensions();
    validate_header_dims(hdr_w, hdr_h)?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let (ow, oh) = match orientation {
        image::metadata::Orientation::Rotate90
        | image::metadata::Orientation::Rotate270
        | image::metadata::Orientation::Rotate90FlipH
        | image::metadata::Orientation::Rotate270FlipH => (hdr_h, hdr_w),
        _ => (hdr_w, hdr_h),
    };
    let (w, h) = aspect_downscaled_dims(ow, oh);
    let merged_w = w.div_ceil(align);
    let merged_h = h.div_ceil(align);
    merged_w
        .checked_mul(merged_h)
        .ok_or_else(|| Inkling2Error::InvalidArgs("vision token count overflow".to_owned()))
}

/// Decodes one inline base64 / `data:image/...;base64,...` image into packed `HWC` RGB `u8`
/// bytes `(rgb_u8, width, height)` suitable for [`crate::Inkling2VisionTower::encode_rgb_image`].
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on invalid base64, unsupported format, oversized
/// dimensions/pixels, or corrupted image data.
pub fn decode_inline_rgb_image(data: &str) -> Result<(Vec<u8>, usize, usize)> {
    let raw = decode_validated_image_bytes(data)?;
    let reader = open_bounded_reader(&raw)?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image decoder init failed: {e}")))?;
    let (hdr_w, hdr_h) = decoder.dimensions();
    validate_header_dims(hdr_w, hdr_h)?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);

    let mut img = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image decode failed: {e}")))?;
    img.apply_orientation(orientation);

    // Downscale very large photos while preserving aspect ratio (post-EXIF orientation)
    let img = if img.width() > MAX_VISION_LONG_SIDE || img.height() > MAX_VISION_LONG_SIDE {
        img.resize(
            MAX_VISION_LONG_SIDE,
            MAX_VISION_LONG_SIDE,
            FilterType::Triangle,
        )
    } else {
        img
    };

    // Composite RGBA alpha cleanly onto white background
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let (w_usize, h_usize) = (w as usize, h as usize);
    let mut rgb = Vec::with_capacity(w_usize.saturating_mul(h_usize).saturating_mul(3));
    for px in rgba.pixels() {
        let [r, g, b, a] = px.0;
        if a == 255 {
            rgb.extend_from_slice(&[r, g, b]);
        } else {
            let a16 = u16::from(a);
            let inv = 255u16 - a16;
            let blend = |c: u8| -> u8 { ((u16::from(c) * a16 + 255 * inv + 127) / 255) as u8 };
            rgb.extend_from_slice(&[blend(r), blend(g), blend(b)]);
        }
    }
    Ok((rgb, w_usize, h_usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_png_rgba(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
        let mut buf = image::RgbaImage::new(w, h);
        for p in buf.pixels_mut() {
            *p = image::Rgba(px);
        }
        let mut out = Vec::new();
        image::DynamicImage::ImageRgba8(buf)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("png");
        out
    }

    #[test]
    fn test_should_decode_png_data_uri_case_insensitive_params_and_alpha_compositing() {
        let png = encode_png_rgba(8, 6, [0, 128, 255, 0]); // fully transparent -> white
        let uri = format!(
            "DATA:image/png;charset=utf-8;BASE64, {} ",
            BASE64_STANDARD.encode(&png)
        );
        let (rgb, w, h) = decode_inline_rgb_image(&uri).expect("decode");
        assert_eq!((w, h), (8, 6));
        assert_eq!(rgb.len(), 8 * 6 * 3);
        assert!(rgb.iter().all(|&v| v == 255));

        // Header-only vision token inspection matches padded merge grid
        let vcfg: Inkling2VisionConfig = serde_json::from_value(serde_json::json!({
            "text_hidden_size": 64,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "projection_hidden_dim": 32,
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "posemb_grid_size": 4
        }))
        .expect("vcfg");
        // 8x6 with align=8 -> 1x1 merged token
        assert_eq!(
            inspect_inline_image_vision_tokens(&uri, &vcfg).expect("toks"),
            1
        );

        // Raw base64 opaque pixel
        let png2 = encode_png_rgba(4, 4, [10, 20, 30, 255]);
        let (rgb2, w2, h2) = decode_inline_rgb_image(&BASE64_STANDARD.encode(&png2)).expect("raw");
        assert_eq!((w2, h2), (4, 4));
        assert_eq!(&rgb2[..3], &[10, 20, 30]);
    }

    #[test]
    fn test_should_reject_ssrf_urls_svg_and_corrupt_payloads() {
        for bad in [
            "",
            "https://example.com/a.png",
            "HTTP://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
            "ftp://host/img.png",
            "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            "data:text/plain;base64,SGVsbG8=",
            "data:image/png;base64,",
            "data:image/png,raw-not-base64",
            "!!!not-base64!!!",
            "SGVsbG8=", // valid base64, not an image
        ] {
            assert!(decode_inline_rgb_image(bad).is_err(), "must reject {bad:?}");
        }
    }
}
