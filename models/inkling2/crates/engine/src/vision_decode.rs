//! Safe inline base64 / data-URI image decoding for `Inkling2ChatModel` multimodal prompts
//! (`clade:DES-525` §5.1).
//!
//! Enforces strict SSRF prevention (rejects remote/file URLs), base64 and decoded byte ceilings,
//! format allowlist (`PNG`/`JPEG`/`WebP`/`GIF`), header-first decompression-bomb checks, RGBA
//! alpha compositing onto white, and aspect-preserving downscaling so large Studio uploads fit
//! comfortably within KV and vision scratch budgets.
#![forbid(unsafe_code)]

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use image::{ImageDecoder, ImageFormat, ImageReader, imageops::FilterType};

use crate::{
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
/// Maximum longest side after aspect-preserving resize (`1280px` -> `<= 1024` vision tokens at
/// `40px` stride).
const MAX_VISION_LONG_SIDE: u32 = 1280;

/// Validates an inline image URI or raw base64 payload and returns the stripped base64 slice.
///
/// Rejects empty strings, payloads exceeding [`MAX_IMAGE_CHARS`], remote/file URLs (`http://`,
/// `https://`, `file://`, `ftp://`), and non-raster `data:` URIs (such as `image/svg+xml`).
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
    let prefix = trimmed.get(..16).unwrap_or(trimmed).to_ascii_lowercase();
    if prefix.starts_with("http://")
        || prefix.starts_with("https://")
        || prefix.starts_with("file://")
        || prefix.starts_with("ftp://")
    {
        return Err(Inkling2Error::InvalidArgs(
            "remote HTTP(S), file://, or ftp:// image URLs are not fetched; pass inline base64 \
             `data:image/...;base64,...` data instead"
                .to_owned(),
        ));
    }
    if prefix.starts_with("data:") {
        let Some(rest) = trimmed.get(5..) else {
            return Err(Inkling2Error::InvalidArgs("malformed data URI".to_owned()));
        };
        let Some((mime, b64)) = rest.split_once(";base64,") else {
            return Err(Inkling2Error::InvalidArgs(
                "data URI must use `;base64,` encoding".to_owned(),
            ));
        };
        let mime_lower = mime.trim().to_ascii_lowercase();
        if !matches!(
            mime_lower.as_str(),
            "image/png" | "image/jpeg" | "image/jpg" | "image/webp" | "image/gif"
        ) {
            return Err(Inkling2Error::InvalidArgs(format!(
                "unsupported image MIME type `{mime_lower}`; expected PNG/JPEG/WebP/GIF"
            )));
        }
        if b64.is_empty() {
            return Err(Inkling2Error::InvalidArgs(
                "empty base64 payload in data URI".to_owned(),
            ));
        }
        return Ok(b64);
    }
    Ok(trimmed)
}

/// Decodes one inline base64 / `data:image/...;base64,...` image into packed `HWC` RGB `u8`
/// bytes `(rgb_u8, width, height)` suitable for [`crate::Inkling2VisionTower::encode_rgb_image`].
///
/// # Errors
///
/// Returns [`Inkling2Error::InvalidArgs`] on invalid base64, unsupported format, oversized
/// dimensions/pixels, or corrupted image data.
pub fn decode_inline_rgb_image(data: &str) -> Result<(Vec<u8>, usize, usize)> {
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

    let reader = ImageReader::new(Cursor::new(&raw))
        .with_guessed_format()
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image header unreadable: {e}")))?;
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

    let decoder = reader
        .into_decoder()
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image decoder init failed: {e}")))?;
    let (hdr_w, hdr_h) = decoder.dimensions();
    let max_side = MAX_VISION_IMAGE_DIM as u32;
    if hdr_w == 0 || hdr_h == 0 || hdr_w.max(hdr_h) > max_side {
        return Err(Inkling2Error::InvalidArgs(format!(
            "image dimensions {hdr_w}x{hdr_h} must be in 1..={max_side}"
        )));
    }
    if u64::from(hdr_w).saturating_mul(u64::from(hdr_h)) > MAX_DECODE_PIXELS {
        return Err(Inkling2Error::InvalidArgs(format!(
            "image pixel count {}x{} exceeds {MAX_DECODE_PIXELS} decompression limit",
            hdr_w, hdr_h
        )));
    }

    let img = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| Inkling2Error::InvalidArgs(format!("image decode failed: {e}")))?;

    // Downscale very large photos while preserving aspect ratio so vision tokens stay bounded
    let img = if hdr_w > MAX_VISION_LONG_SIDE || hdr_h > MAX_VISION_LONG_SIDE {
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
    fn test_should_decode_png_data_uri_and_composite_alpha_onto_white() {
        let png = encode_png_rgba(8, 6, [0, 128, 255, 0]); // fully transparent -> white
        let uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png));
        let (rgb, w, h) = decode_inline_rgb_image(&uri).expect("decode");
        assert_eq!((w, h), (8, 6));
        assert_eq!(rgb.len(), 8 * 6 * 3);
        assert!(rgb.iter().all(|&v| v == 255));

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
            "http://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
            "ftp://host/img.png",
            "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            "data:text/plain;base64,SGVsbG8=",
            "data:image/png;base64,",
            "!!!not-base64!!!",
            "SGVsbG8=", // valid base64, not an image
        ] {
            assert!(decode_inline_rgb_image(bad).is_err(), "must reject {bad:?}");
        }
    }
}
