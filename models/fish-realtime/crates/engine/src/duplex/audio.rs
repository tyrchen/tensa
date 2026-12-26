//! Audio codec conversions and anti-aliased resampling for full-duplex voice calls
//! (`clade:RFC-134`).
//!
//! Handles OpenAI Realtime GA wire formats (`pcm16` 24 kHz, `g711_ulaw` 8 kHz), 16 kHz ATD/Thinker
//! input, and 48 kHz -> 24 kHz VoxCPM2 playout decimation.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};

/// OpenAI Realtime wire audio format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WireAudioFormat {
    /// 24 kHz signed 16-bit little-endian mono PCM (`audio/pcm`).
    #[default]
    #[serde(rename = "pcm16", alias = "audio/pcm")]
    Pcm16_24k,
    /// 8 kHz G.711 μ-law mono (`audio/pcmu`).
    #[serde(rename = "g711_ulaw", alias = "audio/pcmu")]
    G711Ulaw8k,
}

impl WireAudioFormat {
    /// Nominal sample rate in Hz for this wire format.
    #[must_use]
    pub const fn sample_rate(self) -> usize {
        match self {
            Self::Pcm16_24k => 24_000,
            Self::G711Ulaw8k => 8_000,
        }
    }
}

/// Decodes a base64 wire audio payload into normalized `[-1.0, 1.0]` f32 samples at the format's
/// native sample rate.
///
/// # Errors
///
/// Returns a descriptive error string if base64 decoding fails or PCM16 byte length is odd.
pub fn decode_wire_audio(b64: &str, format: WireAudioFormat) -> Result<Vec<f32>, String> {
    let bytes = STANDARD
        .decode(b64)
        .map_err(|e| format!("invalid base64 audio payload: {e}"))?;
    match format {
        WireAudioFormat::Pcm16_24k => {
            if !bytes.len().is_multiple_of(2) {
                return Err(format!("odd PCM16 byte count: {}", bytes.len()));
            }
            let out = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from(i16::from_le_bytes(b)) / 32_768.0)
                .collect();
            Ok(out)
        }
        WireAudioFormat::G711Ulaw8k => Ok(bytes.into_iter().map(ulaw_to_f32).collect()),
    }
}

/// Encodes `24 kHz` normalized f32 samples into base64 wire format (`pcm16` 24 kHz or `g711_ulaw`
/// 8 kHz).
#[must_use]
pub fn encode_wire_audio_from_24k(samples_24k: &[f32], format: WireAudioFormat) -> String {
    match format {
        WireAudioFormat::Pcm16_24k => {
            let mut bytes = Vec::with_capacity(samples_24k.len() * 2);
            for &s in samples_24k {
                let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            STANDARD.encode(bytes)
        }
        WireAudioFormat::G711Ulaw8k => {
            let s8 = resample_linear(samples_24k, 24_000, 8_000);
            let bytes: Vec<u8> = s8.into_iter().map(f32_to_ulaw).collect();
            STANDARD.encode(bytes)
        }
    }
}

/// Converts wire-format f32 samples to 16 kHz mono f32 for ATD and Thinker.
#[must_use]
pub fn wire_to_16k(samples: &[f32], format: WireAudioFormat) -> Vec<f32> {
    resample_linear(samples, format.sample_rate(), 16_000)
}

/// Decimates 48 kHz VoxCPM2 mono PCM to 24 kHz with a 7-tap symmetric low-pass FIR filter
/// (`[-1, 0, 9, 16, 9, 0, -1] / 32`) to prevent aliasing while keeping latency to 3 samples.
#[must_use]
pub fn decimate_48k_to_24k(samples_48k: &[f32]) -> Vec<f32> {
    let n = samples_48k.len();
    if n < 2 {
        return Vec::new();
    }
    let out_len = n / 2;
    let mut out = Vec::with_capacity(out_len);
    let get = |idx: isize| -> f32 {
        let clamped = idx.clamp(0, (n - 1) as isize) as usize;
        samples_48k[clamped]
    };
    for i in 0..out_len {
        let c = (i * 2) as isize;
        let v = (-get(c - 3) + 9.0 * get(c - 1) + 16.0 * get(c) + 9.0 * get(c + 1) - get(c + 3))
            * (1.0 / 32.0);
        out.push(v.clamp(-1.0, 1.0));
    }
    out
}

/// Linear resampler preserving exact sample ratios (`24k <-> 16k`, `8k <-> 16k`, `24k -> 8k`).
#[must_use]
pub fn resample_linear(samples: &[f32], src_rate: usize, dst_rate: usize) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let out_len = (samples.len() * dst_rate) / src_rate;
    let mut out = Vec::with_capacity(out_len);
    let ratio = (src_rate as f64) / (dst_rate as f64);
    let last = samples.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - (idx as f64)) as f32;
        out.push(samples[idx].mul_add(1.0 - frac, samples[next] * frac));
    }
    out
}

/// ITU-T G.711 μ-law decode to normalized f32.
#[inline]
#[must_use]
pub fn ulaw_to_f32(byte: u8) -> f32 {
    let u = !byte;
    let sign = (u & 0x80) != 0;
    let exponent = i32::from((u >> 4) & 0x07);
    let mantissa = i32::from(u & 0x0F);
    let sample = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    let signed = if sign { -sample } else { sample };
    (signed as f32) / 32_768.0
}

/// ITU-T G.711 μ-law encode from normalized f32.
#[inline]
#[must_use]
pub fn f32_to_ulaw(sample: f32) -> u8 {
    const BIAS: i32 = 0x84;
    const CLIP: i32 = 32_635;
    let pcm = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i32;
    let sign = if pcm < 0 { 0x80_u8 } else { 0x00_u8 };
    let mag = pcm.abs().min(CLIP) + BIAS;
    let mut exp = 7_u8;
    let mut mask = 0x4000_i32;
    while exp > 0 && (mag & mask) == 0 {
        exp -= 1;
        mask >>= 1;
    }
    let mantissa = ((mag >> (exp + 3)) & 0x0F) as u8;
    !(sign | (exp << 4) | mantissa)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_roundtrip_pcm16_and_ulaw_wire_audio() {
        let orig: Vec<f32> = (0..480).map(|i| ((i as f32) * 0.05).sin() * 0.6).collect();
        let b64 = encode_wire_audio_from_24k(&orig, WireAudioFormat::Pcm16_24k);
        let dec = decode_wire_audio(&b64, WireAudioFormat::Pcm16_24k)
            .unwrap_or_else(|e| panic!("decode failed: {e}"));
        assert_eq!(dec.len(), orig.len());
        for (a, b) in orig.iter().zip(&dec) {
            assert!((a - b).abs() < 2e-4);
        }

        // G.711 μ-law roundtrip sanity check.
        for &v in &[-0.75_f32, -0.1, 0.0, 0.1, 0.75] {
            let decoded = ulaw_to_f32(f32_to_ulaw(v));
            assert!((decoded - v).abs() < 0.04, "v={v} decoded={decoded}");
        }
    }

    #[test]
    fn test_should_decimate_48k_to_24k_with_exact_half_length() {
        let s48 = vec![0.25_f32; 960];
        let s24 = decimate_48k_to_24k(&s48);
        assert_eq!(s24.len(), 480);
        for v in s24 {
            assert!((v - 0.25).abs() < 1e-5);
        }
    }
}
