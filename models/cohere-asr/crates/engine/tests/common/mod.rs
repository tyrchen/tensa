//! Shared test helpers, DSP/WAV builders, deterministic generators, and assertion utilities
//! for `tensa-cohere-asr` integration test suites.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::too_many_arguments
)]

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub mod ckpt;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod cpu_ref;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;

use std::{collections::BTreeMap, f64::consts::PI, io::Cursor, path::Path};

use hound::{SampleFormat, WavSpec, WavWriter};
use tensa_cohere_asr::core::WordTimestamp;

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// Audio / DSP / RIFF-WAVE Helpers
// ---------------------------------------------------------------------------

pub fn sine_wave(freq_hz: f64, sr: u32, duration_s: f64, amp: f32) -> Vec<f32> {
    let n = (duration_s * f64::from(sr)).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f64) / f64::from(sr);
            ((2.0 * PI * freq_hz * t).sin() as f32) * amp
        })
        .collect()
}

pub fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sum_sq / (samples.len() as f64)).sqrt()
}

pub fn dft_magnitude(samples: &[f32], sr: u32, freq_hz: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let omega = 2.0 * PI * freq_hz / f64::from(sr);
    for (i, &s) in samples.iter().enumerate() {
        let p = omega * (i as f64);
        re += f64::from(s) * p.cos();
        im -= f64::from(s) * p.sin();
    }
    (re * re + im * im).sqrt() / (samples.len() as f64)
}

pub fn build_raw_wav(
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_data: &[u8],
    declared_data_size: Option<u32>,
    declared_riff_size: Option<u32>,
    prefix_chunks: &[(&[u8; 4], &[u8])],
) -> Vec<u8> {
    let block_align = channels.saturating_mul(bits_per_sample / 8);
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");

    for &(tag, payload) in prefix_chunks {
        body.extend_from_slice(tag);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            body.push(0);
        }
    }

    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&16_u32.to_le_bytes());
    body.extend_from_slice(&audio_format.to_le_bytes());
    body.extend_from_slice(&channels.to_le_bytes());
    body.extend_from_slice(&sample_rate.to_le_bytes());
    body.extend_from_slice(&byte_rate.to_le_bytes());
    body.extend_from_slice(&block_align.to_le_bytes());
    body.extend_from_slice(&bits_per_sample.to_le_bytes());

    let data_sz = declared_data_size.unwrap_or(pcm_data.len() as u32);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&data_sz.to_le_bytes());
    body.extend_from_slice(pcm_data);
    if pcm_data.len() % 2 == 1 {
        body.push(0);
    }

    let riff_sz = declared_riff_size.unwrap_or(body.len() as u32);
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_sz.to_le_bytes());
    out.extend_from_slice(&body);
    out
}

pub fn build_wav(
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_data: &[u8],
    extra_prefix_chunk: Option<(&[u8; 4], &[u8])>,
) -> Vec<u8> {
    let slice: Vec<(&[u8; 4], &[u8])> = extra_prefix_chunk.into_iter().collect();
    build_raw_wav(
        audio_format,
        channels,
        sample_rate,
        bits_per_sample,
        pcm_data,
        None,
        None,
        &slice,
    )
}

pub fn encode_wav_pcm16(samples: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    {
        let mut writer =
            WavWriter::new(&mut cursor, spec).unwrap_or_else(|e| panic!("WavWriter failed: {e}"));
        for &s in samples {
            let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            writer
                .write_sample(q)
                .unwrap_or_else(|e| panic!("write_sample failed: {e}"));
        }
        writer
            .finalize()
            .unwrap_or_else(|e| panic!("finalize wav failed: {e}"));
    }
    cursor.into_inner()
}

pub fn encode_wav_f32(samples: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    {
        let mut writer =
            WavWriter::new(&mut cursor, spec).unwrap_or_else(|e| panic!("WavWriter failed: {e}"));
        for &s in samples {
            writer
                .write_sample(s)
                .unwrap_or_else(|e| panic!("write_sample failed: {e}"));
        }
        writer
            .finalize()
            .unwrap_or_else(|e| panic!("finalize wav failed: {e}"));
    }
    cursor.into_inner()
}

pub fn wt(text: &str, start: f64, end: f64) -> WordTimestamp {
    WordTimestamp {
        text: text.to_owned(),
        start,
        end,
        score: None,
    }
}

// ---------------------------------------------------------------------------
// Config & Tokenizer JSON Builders
// ---------------------------------------------------------------------------

pub fn minimal_valid_config_json(num_layers: usize) -> String {
    serde_json::json!({
        "encoder_config": {
            "hidden_size": 128,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "intermediate_size": 256
        },
        "decoder_config": {
            "vocab_size": 64,
            "hidden_size": 128,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 2,
            "intermediate_size": 256
        },
        "alignment_head_config": {}
    })
    .to_string()
}

pub fn build_minimal_word_tokenizer_json(
    vocab: &[(&str, u32)],
    special_tokens: &[(&str, u32)],
) -> String {
    let mut vocab_map = serde_json::Map::new();
    for &(tok, id) in vocab {
        vocab_map.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    for &(tok, id) in special_tokens {
        vocab_map.insert(tok.to_owned(), serde_json::Value::from(id));
    }
    let added: Vec<serde_json::Value> = special_tokens
        .iter()
        .map(|&(tok, id)| {
            serde_json::json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab_map,
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// Deterministic Generators, Byte Conversions & Scalar Oracles
// ---------------------------------------------------------------------------

pub fn pseudo_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

pub fn u16_to_bytes(vals: &[u16]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

pub fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

pub fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

pub fn exact_gelu_f64(x: f64) -> f64 {
    let z = x * std::f64::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf_v = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf_v)
}

pub fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> TestResult {
    let mut header = BTreeMap::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            name,
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header)?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Assertion Helpers
// ---------------------------------------------------------------------------

pub fn assert_close_f32(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let (mut max_diff, mut worst_i) = (0.0_f32, 0_usize);
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite GPU output at {i}: {g}");
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{label}: max_diff={max_diff} > tol={tol} at idx={worst_i} (got={} want={})",
        got[worst_i],
        want[worst_i]
    );
}

pub fn assert_f32_close(got: &[f32], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let (mut max_d, mut worst) = (0.0_f64, 0_usize);
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite at {i}: {g}");
        let d = (f64::from(g) - w).abs();
        if d > max_d {
            max_d = d;
            worst = i;
        }
    }
    assert!(
        max_d <= tol,
        "{label}: max_diff={max_d:.5} > tol={tol:.5} at {worst} (got={} want={})",
        got[worst],
        want[worst]
    );
}

pub fn assert_f32_bit_exact(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: bit mismatch at {i}: got={g} (0x{:08X}) want={w} (0x{:08X})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub fn pseudo_bf16_bits(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    pseudo_f32(len, seed, scale)
        .into_iter()
        .map(|v| half::bf16::from_f32(v).to_bits())
        .collect()
}

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub fn bits_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter()
        .map(|&b| half::bf16::from_bits(b).to_f32())
        .collect()
}

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub fn bits_to_f64(bits: &[u16]) -> Vec<f64> {
    bits.iter()
        .map(|&b| f64::from(half::bf16::from_bits(b).to_f32()))
        .collect()
}

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub fn assert_bf16_close(got_bits: &[u16], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got_bits.len(), want.len(), "{label}: len mismatch");
    let (mut max_d, mut worst) = (0.0_f64, 0_usize);
    for (i, (&gb, &w)) in got_bits.iter().zip(want.iter()).enumerate() {
        let g = f64::from(half::bf16::from_bits(gb).to_f32());
        assert!(g.is_finite(), "{label}: non-finite at {i}: {g}");
        let d = (g - w).abs();
        if d > max_d {
            max_d = d;
            worst = i;
        }
    }
    assert!(
        max_d <= tol,
        "{label}: max_diff={max_d:.5} > tol={tol:.5} at {worst} (got={} want={})",
        half::bf16::from_bits(got_bits[worst]).to_f32(),
        want[worst]
    );
}

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
pub fn assert_u16_bit_exact(got: &[u16], want: &[u16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g,
            w,
            "{label}: bit mismatch at {i}: got=0x{g:04X} ({}) want=0x{w:04X} ({})",
            half::bf16::from_bits(g).to_f32(),
            half::bf16::from_bits(w).to_f32()
        );
    }
}
