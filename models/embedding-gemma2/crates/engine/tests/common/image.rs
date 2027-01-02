#![forbid(unsafe_code)]
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::io::Cursor;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};

pub fn encode_solid_rgb_image(w: u32, h: u32, rgb: [u8; 3], fmt: ImageFormat) -> String {
    let img = RgbImage::from_pixel(w, h, Rgb(rgb));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, fmt).expect("encode rgb image");
    BASE64_STANDARD.encode(buf.into_inner())
}

pub fn encode_solid_rgba_png(w: u32, h: u32, rgba: [u8; 4]) -> String {
    let img = RgbaImage::from_pixel(w, h, Rgba(rgba));
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .expect("encode rgba png");
    BASE64_STANDARD.encode(buf.into_inner())
}

pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    let mut chunk = Vec::with_capacity(4 + payload.len());
    chunk.extend_from_slice(tag);
    chunk.extend_from_slice(payload);
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&chunk);
    out.extend_from_slice(&crc32_ieee(&chunk).to_be_bytes());
}

/// Crafts a minimal structurally valid PNG header carrying arbitrary `(w, h)` in IHDR so image
/// decoders hit dimension/pixel-count guards without allocating pixel buffers.
pub fn craft_png_header(w: u32, h: u32, include_idat: bool) -> Vec<u8> {
    let mut png = Vec::with_capacity(64);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    if include_idat {
        push_png_chunk(&mut png, b"IDAT", &[]);
    }
    push_png_chunk(&mut png, b"IEND", &[]);
    png
}
