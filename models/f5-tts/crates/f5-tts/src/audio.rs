//! Reusable 24 kHz WAV decode/resample/encode helpers and F5-TTS clip synthesis shared between
//! the standalone CLI and `tensa-server-builtins`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::{io::Cursor, path::Path, time::Instant};

use tensa_audio_train::{AudioTrainError, Result, Vocos24k, verify};
use tensa_autograd::no_grad;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{F5DiT, F5Tokenizer, SampleProfile, normalize_zh_numbers};

/// Native sample rate of `F5-TTS` v1 Base + `Vocos24k` (24 kHz).
pub const TARGET_SR: u32 = 24_000;

/// Target reference RMS floor matching `SWivid/F5-TTS` (`target_rms = 0.1`).
pub const TARGET_RMS: f32 = 0.1;

/// Minimum allowed input reference WAV sample rate in Hz (guards against OOM upsampling bombs).
pub const MIN_REF_SAMPLE_RATE: u32 = 8_000;

/// Maximum allowed input reference WAV sample rate in Hz.
pub const MAX_REF_SAMPLE_RATE: u32 = 192_000;

/// Maximum allowed channel count for reference WAV uploads.
pub const MAX_REF_CHANNELS: usize = 8;

/// Maximum allowed reference WAV duration in seconds (`60 s` = `1_440_000` samples at 24 kHz).
pub const MAX_REF_DURATION_SECS: usize = 60;

/// Maximum resampled mono sample count at [`TARGET_SR`].
pub const MAX_REF_OUTPUT_SAMPLES: usize = (TARGET_SR as usize) * MAX_REF_DURATION_SECS;

/// Maximum total Log-Mel frames (`ref + gen`) permitted per F5-TTS synthesis request
/// (`4096` frames ~= `43.7 s` at 24 kHz / hop 256), preventing OOM from adversarial prompt ratios.
pub const MAX_SYNTHESIS_FRAMES: usize = 4096;

/// Linearly resamples mono audio from `src_sr` to `dst_sr`.
#[must_use]
pub fn linear_resample(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if src_sr == dst_sr || samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return samples.to_vec();
    }
    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let last = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(last);
        let nxt = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        out.push(samples[idx] * (1.0 - frac) + samples[nxt] * frac);
    }
    out
}

/// Normalizes mono 24 kHz audio RMS up to [`TARGET_RMS`] without boosting already-loud clips.
#[must_use]
pub fn normalize_rms_24k(wav: Vec<f32>) -> (Vec<f32>, f32) {
    let rms = (wav.iter().map(|&v| v * v).sum::<f32>() / wav.len().max(1) as f32).sqrt();
    let scaled = if rms > 1e-6 && rms < TARGET_RMS {
        let g = TARGET_RMS / rms;
        wav.into_iter()
            .map(|v| (v * g).clamp(-0.99, 0.99))
            .collect()
    } else {
        wav
    };
    (scaled, rms)
}

/// Loads a WAV file from disk, resamples to 24 kHz mono, and applies RMS normalization.
///
/// # Errors
/// Propagates file I/O or WAV decoding errors.
pub fn load_wav_24k_normalized(path: &Path) -> Result<(Vec<f32>, f32)> {
    let (raw, sr) = verify::load_wav_mono(path)?;
    if raw.is_empty() {
        return Err(AudioTrainError::InvalidArg(format!(
            "WAV file {} contains zero samples",
            path.display()
        )));
    }
    let wav = linear_resample(&raw, sr, TARGET_SR);
    Ok(normalize_rms_24k(wav))
}

/// Decodes in-memory WAV bytes (`16`/`24`/`32`-bit int or `32`-bit float, mono or multi-channel),
/// mixes to mono, resamples to 24 kHz, and applies RMS normalization.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] if the bytes are not a valid non-empty WAV stream.
pub fn decode_wav_bytes_24k_normalized(bytes: &[u8]) -> Result<(Vec<f32>, f32)> {
    let reader = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| AudioTrainError::InvalidArg(format!("invalid WAV payload: {e}")))?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 || channels > MAX_REF_CHANNELS {
        return Err(AudioTrainError::InvalidArg(format!(
            "unsupported WAV channel count: {channels} (expected 1..={MAX_REF_CHANNELS})"
        )));
    }
    if !(MIN_REF_SAMPLE_RATE..=MAX_REF_SAMPLE_RATE).contains(&spec.sample_rate) {
        return Err(AudioTrainError::InvalidArg(format!(
            "unsupported WAV sample rate: {} Hz (expected \
             {MIN_REF_SAMPLE_RATE}..={MAX_REF_SAMPLE_RATE} Hz)",
            spec.sample_rate
        )));
    }
    let declared_frames = reader.duration() as usize;
    let max_input_frames = (spec.sample_rate as usize).saturating_mul(MAX_REF_DURATION_SECS);
    if declared_frames > max_input_frames {
        return Err(AudioTrainError::InvalidArg(format!(
            "reference WAV exceeds maximum duration ({MAX_REF_DURATION_SECS}s)"
        )));
    }
    let max_raw_samples = max_input_frames
        .saturating_mul(channels)
        .saturating_add(channels);
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .take(max_raw_samples)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| AudioTrainError::InvalidArg(format!("corrupt float WAV samples: {e}")))?,
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if bits == 0 || bits > 32 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "unsupported WAV bit depth: {bits}"
                )));
            }
            let scale = (1_u64 << (bits - 1)) as f32;
            reader
                .into_samples::<i32>()
                .take(max_raw_samples)
                .map(|r| r.map(|s| (s as f32) / scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| AudioTrainError::InvalidArg(format!("corrupt int WAV samples: {e}")))?
        }
    };
    if interleaved.len() < channels {
        return Err(AudioTrainError::InvalidArg(
            "WAV payload contains zero audio frames".into(),
        ));
    }
    let mono_frames = interleaved.len() / channels;
    if mono_frames > max_input_frames {
        return Err(AudioTrainError::InvalidArg(format!(
            "reference WAV exceeds maximum duration ({MAX_REF_DURATION_SECS}s)"
        )));
    }
    let est_out_len = ((mono_frames as f64) * f64::from(TARGET_SR) / f64::from(spec.sample_rate))
        .round()
        .max(1.0) as usize;
    if est_out_len > MAX_REF_OUTPUT_SAMPLES {
        return Err(AudioTrainError::InvalidArg(format!(
            "resampled reference WAV exceeds maximum length ({MAX_REF_OUTPUT_SAMPLES} samples)"
        )));
    }
    let mono: Vec<f32> = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|ch| ch.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    let wav = linear_resample(&mono, spec.sample_rate, TARGET_SR);
    if wav.len() < 256 {
        return Err(AudioTrainError::InvalidArg(
            "reference WAV is too short (must be at least 256 samples at 24 kHz)".into(),
        ));
    }
    Ok(normalize_rms_24k(wav))
}

/// Encodes mono 24 kHz `f32` samples as a standard 16-bit PCM WAV byte vector.
///
/// # Errors
/// Propagates WAV encoding errors.
pub fn encode_wav_pcm16_24k_bytes(samples: &[f32]) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SR,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = Vec::with_capacity(44 + samples.len().saturating_mul(2));
    {
        let mut writer = hound::WavWriter::new(Cursor::new(&mut buf), spec)
            .map_err(|e| AudioTrainError::InvalidArg(format!("WAV header encode error: {e}")))?;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            #[allow(clippy::cast_possible_truncation)]
            let v = (clamped * 32767.0).round() as i16;
            writer
                .write_sample(v)
                .map_err(|e| AudioTrainError::InvalidArg(format!("WAV sample write error: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| AudioTrainError::InvalidArg(format!("WAV finalize error: {e}")))?;
    }
    Ok(buf)
}

/// Normalizes a reference transcript by appending terminal punctuation + space to match
/// `SWivid/F5-TTS` prompt conditioning conventions.
#[must_use]
pub fn normalize_ref_text(ref_text: &str) -> String {
    let trimmed = ref_text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let last = trimmed.chars().last().unwrap_or(' ');
    if matches!(last, '。' | '，' | '！' | '？' | '.' | ',' | '!' | '?') {
        format!("{trimmed} ")
    } else {
        format!("{trimmed}. ")
    }
}

/// Estimates total Log-Mel frame duration (`ref_frames + gen_frames`) proportionally to UTF-8
/// byte lengths after Chinese numeral normalization.
#[must_use]
pub fn compute_total_duration(
    ref_frames: usize,
    ref_text_clean: &str,
    gen_text: &str,
    speed: f32,
) -> usize {
    let ref_norm = normalize_zh_numbers(ref_text_clean);
    let gen_norm = normalize_zh_numbers(gen_text.trim());
    let ref_bytes = ref_norm.len().max(1) as f32;
    let gen_bytes = gen_norm.len().max(1) as f32;
    let spd = speed.clamp(0.5, 2.0);
    let gen_frames = ((ref_frames as f32) / ref_bytes * gen_bytes / spd).round() as usize;
    ref_frames + gen_frames.max(24)
}

/// Synthesizes a single 24 kHz mono clip from an already-encoded reference Log-Mel `[1, T_ref,
/// 100]` and normalized reference transcript, returning `(wav_24k, gen_frames, ode_profile,
/// vocos_ms)`.
///
/// # Errors
/// Propagates GPU sampling or vocoder errors.
pub fn synthesize_f5_clip<B: PrimBackend>(
    dev: &Device<B>,
    model: &F5DiT<B>,
    vocos: &Vocos24k<B>,
    tok: &F5Tokenizer,
    ref_mel: &Tensor<B>,
    ref_text_clean: &str,
    gen_text: &str,
    steps: usize,
    use_epss: bool,
    cfg: f32,
    sway: f32,
    speed: f32,
    seed: u64,
) -> Result<(Vec<f32>, usize, SampleProfile, f32)> {
    let ref_frames = ref_mel.dims()[1];
    let gen_trimmed = gen_text.trim();
    if ref_text_clean.len() > crate::voices::MAX_REF_TEXT_BYTES + 4 {
        return Err(AudioTrainError::InvalidArg(format!(
            "reference transcript exceeds maximum length ({} bytes)",
            crate::voices::MAX_REF_TEXT_BYTES
        )));
    }
    if gen_trimmed.len() > 16_384 {
        return Err(AudioTrainError::InvalidArg(
            "target text exceeds maximum length (16384 bytes)".into(),
        ));
    }
    let total_dur = compute_total_duration(ref_frames, ref_text_clean, gen_trimmed, speed);
    if total_dur > MAX_SYNTHESIS_FRAMES {
        return Err(AudioTrainError::InvalidArg(format!(
            "estimated synthesis length ({total_dur} frames) exceeds maximum allowed \
             ({MAX_SYNTHESIS_FRAMES} frames, ~43s); shorten the input text or reference audio"
        )));
    }
    let full_text = format!("{ref_text_clean}{gen_trimmed}");
    let full_ids = tok.encode(&full_text);
    let effective_dur = total_dur
        .max(ref_frames.saturating_add(16))
        .max(full_ids.len().saturating_add(2));
    if effective_dur > MAX_SYNTHESIS_FRAMES {
        return Err(AudioTrainError::InvalidArg(format!(
            "estimated synthesis length ({effective_dur} frames) exceeds maximum allowed \
             ({MAX_SYNTHESIS_FRAMES} frames, ~43s); shorten the input text or reference audio"
        )));
    }
    let (gen_mel, prof) = model.sample_mel_profiled(
        ref_mel, &full_ids, total_dur, steps, cfg, sway, use_epss, seed,
    )?;
    let t_voc = Instant::now();
    let wav_var = no_grad(|| vocos.forward(&gen_mel))?;
    let mut wav = wav_var.data().to_vec_f32()?;
    let vocos_ms = t_voc.elapsed().as_secs_f32() * 1000.0;
    let peak = wav.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if peak > 0.98 {
        let g = 0.98 / peak;
        for v in &mut wav {
            *v *= g;
        }
    }
    let _ = dev;
    Ok((wav, gen_mel.dims()[1], prof, vocos_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wav_encode_decode_roundtrip_and_invalid_rejected() -> Result<()> {
        let samples: Vec<f32> = (0..2400)
            .map(|i| ((i as f32) * 0.05).sin() * 0.25)
            .collect();
        let bytes = encode_wav_pcm16_24k_bytes(&samples)?;
        let (decoded, rms) = decode_wav_bytes_24k_normalized(&bytes)?;
        assert_eq!(decoded.len(), samples.len());
        assert!(rms > 0.1);
        assert!(decode_wav_bytes_24k_normalized(b"not a wav").is_err());

        // Guard against 1 Hz upsampling OOM bomb: rejected before resampling allocation.
        let mut bomb = Vec::new();
        {
            let mut w = hound::WavWriter::new(
                Cursor::new(&mut bomb),
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 1,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )
            .expect("writer");
            for _ in 0..1024 {
                w.write_sample(0_i16).expect("sample");
            }
            w.finalize().expect("finalize");
        }
        assert!(decode_wav_bytes_24k_normalized(&bomb).is_err());
        Ok(())
    }
}
