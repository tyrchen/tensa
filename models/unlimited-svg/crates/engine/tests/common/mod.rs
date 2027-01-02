//! Shared test fixtures, math oracles, SVG helpers, and Metal/canary runners for
//! `tensa-unlimited-svg` integration tests.

#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod canary;
pub mod cpu_ref;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;
pub mod svg;

use std::{io::Cursor, path::Path};

use half::bf16;
use image::{DynamicImage, ImageFormat};
use tensa_unlimited_svg::core::{CANVAS_SIZE, TraceOptions, preprocess::PreprocessedImage};

pub type TestRes<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub type TestResult = TestRes<()>;

pub fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32 * scale
        })
        .collect()
}

pub fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

pub fn det_bf16(seed: u64, len: usize, scale: f32) -> Vec<bf16> {
    to_bf16(&det_f32(seed, len, scale))
}

pub fn wave_bf16(len: usize, freq: f32, scale: f32, cosine: bool) -> Vec<bf16> {
    (0..len)
        .map(|i| {
            let t = (i as f32) * freq;
            bf16::from_f32(if cosine { t.cos() } else { t.sin() } * scale)
        })
        .collect()
}

pub fn bf16_bytes(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn encode_image(img: &DynamicImage, fmt: ImageFormat) -> TestRes<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, fmt)?;
    Ok(cursor.into_inner())
}

pub fn assert_preprocessed_canvas(pre: &PreprocessedImage, expected_orig: (u32, u32)) {
    assert_eq!(
        (pre.orig_size, pre.canvas_size),
        (expected_orig, CANVAS_SIZE)
    );
    assert_eq!(pre.chw_f32.len(), 3 * (CANVAS_SIZE as usize).pow(2));
    assert!(
        pre.chw_f32
            .iter()
            .all(|&v| v.is_finite() && (-1.001..=1.001).contains(&v))
    );
}

pub fn assert_trace_options_roundtrip(opt: &TraceOptions) -> TestResult {
    opt.validate()?;
    let back: TraceOptions = serde_json::from_str(&serde_json::to_string(opt)?)?;
    assert_eq!(
        (back.max_new_tokens, back.seed, back.stop_on_svg_close),
        (opt.max_new_tokens, opt.seed, opt.stop_on_svg_close)
    );
    assert!((back.temperature - opt.temperature).abs() < 1e-6);
    assert!((back.top_p - opt.top_p).abs() < 1e-6);
    Ok(())
}

pub fn write_stub_model_dir(dir: &Path, cfg: &str, tok: &str, weights: &[u8]) -> TestResult {
    std::fs::write(dir.join("config.json"), cfg)?;
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    std::fs::write(dir.join("model-00001-of-000001.safetensors"), weights)?;
    Ok(())
}

pub fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}
