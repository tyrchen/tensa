#![forbid(unsafe_code)]
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::io::Cursor;

use image::{DynamicImage, ImageFormat, RgbImage, RgbaImage};
use tensa_qwen4::{core::ImageSpanMeta, engine::PreparedQwen4Image};

pub fn encode_rgb_image(img: &RgbImage, fmt: ImageFormat) -> Vec<u8> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), fmt)
        .expect("encode image");
    buf
}

pub fn encode_rgba_png(img: &RgbaImage) -> Vec<u8> {
    let mut buf = Vec::new();
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .expect("encode rgba png");
    buf
}

/// Computes IEEE 802.3 CRC-32 for crafting valid minimal PNG IHDR test headers.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Builds a minimal structurally valid PNG header carrying arbitrary `(width, height)` in IHDR
/// so `prepare_qwen4_image_bytes` exercises its pre-decode dimension guard in microseconds.
pub fn make_minimal_png_header(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, no interlace
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32_ieee(&ihdr).to_be_bytes());
    out
}

/// Splices a big-endian EXIF APP1 Orientation tag (`0x0112 = orientation`) directly after a
/// JPEG's SOI marker (`0xFF 0xD8`).
pub fn inject_jpeg_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    assert!(jpeg.len() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    let mut app1 = Vec::with_capacity(36);
    app1.extend_from_slice(&[0xFF, 0xE1]); // APP1 marker
    app1.extend_from_slice(&34_u16.to_be_bytes()); // segment length including these 2 bytes
    app1.extend_from_slice(b"Exif\0\0");
    app1.extend_from_slice(b"MM"); // big-endian TIFF
    app1.extend_from_slice(&42_u16.to_be_bytes()); // TIFF magic
    app1.extend_from_slice(&8_u32.to_be_bytes()); // IFD0 offset
    app1.extend_from_slice(&1_u16.to_be_bytes()); // 1 entry
    app1.extend_from_slice(&0x0112_u16.to_be_bytes()); // Orientation tag
    app1.extend_from_slice(&3_u16.to_be_bytes()); // SHORT
    app1.extend_from_slice(&1_u32.to_be_bytes()); // count = 1
    app1.extend_from_slice(&orientation.to_be_bytes());
    app1.extend_from_slice(&[0x00, 0x00]); // padding
    app1.extend_from_slice(&0_u32.to_be_bytes()); // next IFD = 0

    let mut out = Vec::with_capacity(jpeg.len() + app1.len());
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpeg[2..]);
    out
}

pub fn make_image_span(token_start: usize, prep: &PreparedQwen4Image) -> ImageSpanMeta {
    ImageSpanMeta {
        token_start,
        num_tokens: prep.num_vision_tokens,
        grid_t: prep.grid_t,
        grid_h: prep.grid_h,
        grid_w: prep.grid_w,
        digest: prep.digest,
    }
}

pub fn img_span(
    token_start: usize,
    num_tokens: usize,
    grid_h: u32,
    grid_w: u32,
    digest_byte: u8,
) -> ImageSpanMeta {
    ImageSpanMeta {
        token_start,
        num_tokens,
        grid_t: 1,
        grid_h,
        grid_w,
        digest: [digest_byte; 32],
    }
}
