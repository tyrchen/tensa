//! PCM/WAV codecs, session configuration validation, and duplex event mapping for `LLaDA3.0-Live`.

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexTurnEvent, FullDuplexConfig, INPUT_SAMPLE_RATE,
};

use super::ServerWsMessage;

/// Maximum decoded WAV duration accepted by `/v1/realtime/llada3/wav` (60s @ 16 kHz).
pub(super) const MAX_WAV_SAMPLES_16K: usize = INPUT_SAMPLE_RATE * 60;

/// Maximum system prompt byte length accepted from WS/HTTP callers (8 KiB).
pub(super) const MAX_SYSTEM_PROMPT_BYTES: usize = 8 * 1024;

/// Maximum speaker or language identifier byte length.
pub(super) const MAX_IDENT_BYTES: usize = 64;

/// Maximum accepted base64 PCM payload per 400 ms chunk (`6400 * 4` bytes raw -> ~35 KiB b64).
pub(super) const MAX_PCM_B64_BYTES: usize = 64 * 1024;

pub(super) fn decode_pcm_f32_chunk(b64: &str) -> Result<Vec<f32>, String> {
    if b64.len() > MAX_PCM_B64_BYTES {
        return Err(format!(
            "pcm_f32_b64 exceeds max allowed length ({MAX_PCM_B64_BYTES} bytes)"
        ));
    }
    let raw = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 PCM payload: {e}"))?;
    let expected = DUPLEX_CHUNK_SAMPLES * 4;
    if raw.len() != expected {
        return Err(format!(
            "expected {expected} PCM F32 bytes ({DUPLEX_CHUNK_SAMPLES} samples @ 16kHz), got {}",
            raw.len()
        ));
    }
    let mut pcm = Vec::with_capacity(DUPLEX_CHUNK_SAMPLES);
    for chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err("PCM payload contains non-finite sample".to_owned());
        }
        pcm.push(v);
    }
    Ok(pcm)
}

pub(super) fn encode_pcm_f32_b64(samples: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    BASE64.encode(bytes)
}

fn parse_decode_mode(raw: Option<&str>, fallback: DecodeMode) -> Result<DecodeMode, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(fallback),
        Some("ar") | Some("Ar") => Ok(DecodeMode::Ar),
        Some("self_spec") | Some("self-spec") | Some("SelfSpec") => Ok(DecodeMode::SelfSpec),
        Some(other) => Err(format!(
            "unsupported decode_mode `{other}` (expected `ar` or `self_spec`)"
        )),
    }
}

pub(super) fn build_session_config(
    default_mode: DecodeMode,
    decode_mode: Option<&str>,
    speaker: Option<&str>,
    language: Option<&str>,
    system_prompt: Option<&str>,
) -> Result<FullDuplexConfig, String> {
    let mut cfg = FullDuplexConfig::default();
    cfg.decode_mode = parse_decode_mode(decode_mode, default_mode)?;
    if let Some(spk) = speaker.map(str::trim).filter(|s| !s.is_empty()) {
        if spk.len() > MAX_IDENT_BYTES {
            return Err(format!("speaker exceeds {MAX_IDENT_BYTES} bytes"));
        }
        cfg.speaker = spk.to_owned();
    }
    if let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty()) {
        if lang.len() > MAX_IDENT_BYTES {
            return Err(format!("language exceeds {MAX_IDENT_BYTES} bytes"));
        }
        if !lang.eq_ignore_ascii_case("auto") {
            cfg.language = Some(lang.to_lowercase());
        }
    }
    if let Some(prompt) = system_prompt {
        if prompt.len() > MAX_SYSTEM_PROMPT_BYTES {
            return Err(format!(
                "system_prompt exceeds {MAX_SYSTEM_PROMPT_BYTES} bytes"
            ));
        }
        if !prompt.trim().is_empty() {
            cfg.system_prompt = Some(prompt.to_owned());
        }
    }
    Ok(cfg)
}

pub(super) fn decode_wav_to_16k_mono(b64: &str) -> Result<Vec<f32>, String> {
    let raw = BASE64
        .decode(b64)
        .map_err(|e| format!("invalid base64 WAV payload: {e}"))?;
    if raw.len() < 44 || raw.get(0..4) != Some(b"RIFF") || raw.get(8..12) != Some(b"WAVE") {
        return Err("invalid WAV header (expected RIFF/WAVE)".to_owned());
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while let Some(hdr) = raw.get(pos..pos.saturating_add(8)) {
        let id = &hdr[0..4];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(raw.len());
        if id == b"fmt " {
            let Some(fmt) = raw.get(body_start..body_start.saturating_add(16)) else {
                return Err("truncated WAV fmt chunk".to_owned());
            };
            audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if id == b"data" {
            data_slice = raw.get(body_start..body_end);
        }
        pos = body_end.saturating_add(size & 1);
    }

    let Some(data) = data_slice else {
        return Err("WAV missing data chunk".to_owned());
    };
    if channels == 0 || channels > 8 || !(8_000..=96_000).contains(&sample_rate) {
        return Err(format!(
            "unsupported WAV geometry: channels={channels}, sample_rate={sample_rate}"
        ));
    }
    let ch = channels as usize;
    let mut mono = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let stride = ch * 2;
            let frames = data.len() / stride;
            mono.reserve(frames);
            for frame in data.chunks_exact(stride) {
                let mut acc = 0.0_f32;
                for c in frame.as_chunks::<2>().0 {
                    acc += f32::from(i16::from_le_bytes(*c)) / 32768.0;
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let stride = ch * 4;
            let frames = data.len() / stride;
            mono.reserve(frames);
            for frame in data.chunks_exact(stride) {
                let mut acc = 0.0_f32;
                for c in frame.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(*c);
                    if !v.is_finite() {
                        return Err("WAV contains non-finite float sample".to_owned());
                    }
                    acc += v;
                }
                mono.push(acc / ch as f32);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV format={audio_format}, bits={bits_per_sample} (expected PCM16 or \
                 IEEE float32)"
            ));
        }
    }

    let out = if sample_rate as usize == INPUT_SAMPLE_RATE {
        mono
    } else {
        let out_len = ((mono.len() as f64) * (INPUT_SAMPLE_RATE as f64) / f64::from(sample_rate))
            .round() as usize;
        if out_len > MAX_WAV_SAMPLES_16K {
            return Err(format!(
                "decoded WAV exceeds maximum duration ({}s)",
                MAX_WAV_SAMPLES_16K / INPUT_SAMPLE_RATE
            ));
        }
        let ratio = f64::from(sample_rate) / (INPUT_SAMPLE_RATE as f64);
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src = (i as f64) * ratio;
            let idx = src.floor() as usize;
            let frac = (src - idx as f64) as f32;
            let a = mono.get(idx).copied().unwrap_or(0.0);
            let b = mono.get(idx + 1).copied().unwrap_or(a);
            resampled.push(a + (b - a) * frac);
        }
        resampled
    };

    if out.is_empty() || out.len() > MAX_WAV_SAMPLES_16K {
        return Err(format!(
            "WAV sample count {} out of allowed range 1..={MAX_WAV_SAMPLES_16K}",
            out.len()
        ));
    }
    Ok(out)
}

pub(super) fn encode_wav_mono_16_b64(samples: &[f32], sample_rate: u32) -> String {
    let data_bytes = (samples.len().saturating_mul(2)) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&data_bytes.saturating_add(36).to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        buf.extend_from_slice(&v.to_le_bytes());
    }
    BASE64.encode(buf)
}

pub(super) fn map_event(ev: DuplexTurnEvent) -> ServerWsMessage {
    match ev {
        DuplexTurnEvent::StateChanged { from, to } => ServerWsMessage::StateChanged {
            from: format!("{from:?}"),
            to: format!("{to:?}"),
        },
        DuplexTurnEvent::TextDelta {
            thinker_token_ids,
            talker_token_ids,
            spoken_text,
        } => ServerWsMessage::TextDelta {
            thinker_token_ids,
            talker_token_ids,
            spoken_text,
        },
        DuplexTurnEvent::AudioFrame {
            utterance_epoch,
            frame_index,
            pcm_24k,
        } => ServerWsMessage::AudioFrame {
            utterance_epoch,
            frame_index,
            sample_rate: 24_000,
            pcm_f32_b64: encode_pcm_f32_b64(&pcm_24k),
        },
        DuplexTurnEvent::DelegationCall { payload } => ServerWsMessage::DelegationCall { payload },
        DuplexTurnEvent::BargeInCancelled {
            cancelled_epoch,
            new_epoch,
        } => ServerWsMessage::BargeInCancelled {
            cancelled_epoch,
            new_epoch,
        },
        DuplexTurnEvent::Telemetry(t) => ServerWsMessage::Telemetry(t),
        _ => ServerWsMessage::Error {
            message: "unsupported duplex event variant".to_owned(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_resample_to_16k_works() {
        let samples_24k: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let wav_b64 = encode_wav_mono_16_b64(&samples_24k, 24_000);
        let decoded_16k = decode_wav_to_16k_mono(&wav_b64).expect("decode 24k wav to 16k");
        assert_eq!(decoded_16k.len(), 1600);
        assert!(decoded_16k.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn build_session_config_validates_bounds_and_modes() {
        let cfg = build_session_config(
            DecodeMode::Ar,
            Some("self_spec"),
            Some("llada_female"),
            Some("Chinese"),
            Some("Test prompt"),
        )
        .expect("valid config");
        assert_eq!(cfg.decode_mode, DecodeMode::SelfSpec);
        assert_eq!(cfg.speaker, "llada_female");
        assert_eq!(cfg.language.as_deref(), Some("chinese"));
        assert_eq!(cfg.system_prompt.as_deref(), Some("Test prompt"));

        assert!(build_session_config(DecodeMode::Ar, Some("bogus"), None, None, None).is_err());
        let huge = "a".repeat(MAX_SYSTEM_PROMPT_BYTES + 1);
        assert!(build_session_config(DecodeMode::Ar, None, None, None, Some(&huge)).is_err());
    }
}
