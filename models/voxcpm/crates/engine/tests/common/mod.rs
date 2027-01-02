//! Shared test helpers for `tensa-voxcpm` integration test binaries.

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
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

pub mod ckpt;
pub mod cpu_ref;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub mod metal;

use std::{f32::consts::PI, io::Cursor};

use half::{bf16, f16};
use hound::{SampleFormat, WavSpec, WavWriter};
use tensa_voxcpm::core::{SaveVoiceInput, VoiceName, audio::encode_wav_pcm16_bytes};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Deterministic splitmix64 PRNG producing values uniformly in `[-scale, +scale]`.
pub fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

pub fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

pub fn bf16_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn f16_bytes(vals: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn u32_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn i64_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Pack quantized unsigned integers into MLX `U32` little-endian bytes (`bits` in `{4, 8}`).
/// Returns `(packed_bytes, raw_q_matrix)`.
pub fn pack_mlx_affine_u32(
    rows: usize,
    cols: usize,
    bits: usize,
    seed: usize,
) -> (Vec<u8>, Vec<u8>) {
    let packed_row = (cols * bits) / 8;
    let mut packed = vec![0u8; rows * packed_row];
    let mut raw_q = vec![0u8; rows * cols];
    let mask = if bits == 8 { 0xFFu8 } else { 0x0Fu8 };
    for r in 0..rows {
        for c in 0..cols {
            let q = ((r.wrapping_mul(29) + c.wrapping_mul(43) + seed) as u8) & mask;
            raw_q[r * cols + c] = q;
            if bits == 8 {
                packed[r * packed_row + c] = q;
            } else if c % 2 == 0 {
                packed[r * packed_row + c / 2] |= q;
            } else {
                packed[r * packed_row + c / 2] |= q << 4;
            }
        }
    }
    (packed, raw_q)
}

pub fn synth_sine(sample_rate: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs).round() as usize;
    (0..n)
        .map(|i| (2.0 * PI * freq_hz * (i as f32) / (sample_rate as f32)).sin() * amp)
        .collect()
}

pub fn estimate_dominant_hz(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.len() < 8 {
        return 0.0;
    }
    let start = samples.len() / 5;
    let end = samples.len() * 4 / 5;
    let slice = &samples[start..end];
    let mut crossings = 0usize;
    for pair in slice.windows(2) {
        if pair[0] <= 0.0 && pair[1] > 0.0 {
            crossings += 1;
        }
    }
    (crossings as f32) * (sample_rate as f32) / (slice.len().max(1) as f32)
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

pub fn make_sine_wav_bytes(
    sample_rate: u32,
    freq_hz: f32,
    secs: f32,
    amp: f32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let samples = synth_sine(sample_rate, freq_hz, secs, amp);
    Ok(encode_wav_pcm16_bytes(&samples, sample_rate)?)
}

/// Encode mono samples replicated across `channels` into an in-memory WAV with arbitrary bit depth.
pub fn encode_wav_spec_mono(
    samples: &[f32],
    sample_rate: u32,
    bits_per_sample: u16,
    sample_format: SampleFormat,
    channels: u16,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut cursor = Cursor::new(Vec::new());
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample,
        sample_format,
    };
    {
        let mut w = WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            for _ in 0..channels {
                match (sample_format, bits_per_sample) {
                    (SampleFormat::Float, 32) => w.write_sample(s)?,
                    (SampleFormat::Int, 8) => w.write_sample((s * 127.0).round() as i8)?,
                    (SampleFormat::Int, 16) => w.write_sample((s * 32_767.0).round() as i16)?,
                    (SampleFormat::Int, 24) => w.write_sample((s * 8_388_607.0).round() as i32)?,
                    (SampleFormat::Int, 32) => {
                        w.write_sample((f64::from(s) * 2_147_483_647.0).round() as i32)?;
                    }
                    _ => return Err("unsupported test WAV spec".into()),
                }
            }
        }
        w.finalize()?;
    }
    Ok(cursor.into_inner())
}

/// Default `SaveVoiceInput` with `trim_silence_vad: true` and all optional fields `None`.
pub fn voice_input(name: VoiceName) -> SaveVoiceInput {
    SaveVoiceInput {
        name,
        description: None,
        instruct: None,
        ref_wav_bytes: None,
        prompt_wav_bytes: None,
        prompt_text: None,
        trim_silence_vad: true,
    }
}
