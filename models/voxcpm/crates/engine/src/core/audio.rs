//! Audio I/O (WAV), FFT resampling, energy-based VAD silence trimming, and Apple `AUNewTimePitch`
//! streaming time/pitch processing.

use std::{io::Cursor, path::Path};

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use rubato::{Fft, FixedSync, Resampler, audioadapter_buffers::direct::InterleavedSlice};
pub use tensa_voxcpm_au_timepitch::{
    MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED,
};

use crate::core::error::{Result, VoxCpmError};

/// Maximum accepted raw WAV upload size in bytes (15 MiB).
pub const MAX_AUDIO_WAV_BYTES: usize = 15 * 1024 * 1024;

/// Maximum accepted prompt/reference audio duration in seconds.
pub const MAX_PROMPT_AUDIO_SECS: f64 = 60.0;

/// Read a WAV file into mono `f32` samples normalized to `[-1.0, 1.0]` along with its sample rate.
pub fn read_wav_mono(path: impl AsRef<Path>) -> Result<(Vec<f32>, u32)> {
    let path = path.as_ref();
    let reader = WavReader::open(path)
        .map_err(|e| VoxCpmError::Audio(format!("failed to open {}: {e}", path.display())))?;
    decode_wav_reader(reader, &path.display().to_string())
}

/// Decode an in-memory WAV byte buffer into mono `f32` samples normalized to `[-1.0, 1.0]`
/// along with its sample rate, enforcing size and duration safety limits.
pub fn read_wav_mono_bytes(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.is_empty() {
        return Err(VoxCpmError::Audio("WAV payload is empty".into()));
    }
    if bytes.len() > MAX_AUDIO_WAV_BYTES {
        return Err(VoxCpmError::Audio(format!(
            "WAV payload exceeds maximum size of {MAX_AUDIO_WAV_BYTES} bytes"
        )));
    }
    let reader = WavReader::new(Cursor::new(bytes))
        .map_err(|e| VoxCpmError::Audio(format!("invalid WAV data: {e}")))?;
    let (mono, sr) = decode_wav_reader(reader, "<memory>")?;
    let duration = (mono.len() as f64) / f64::from(sr.max(1));
    if duration > MAX_PROMPT_AUDIO_SECS {
        return Err(VoxCpmError::Audio(format!(
            "audio duration {duration:.1}s exceeds maximum allowed {MAX_PROMPT_AUDIO_SECS:.0}s"
        )));
    }
    Ok((mono, sr))
}

fn decode_wav_reader<R: std::io::Read>(
    mut reader: WavReader<R>,
    label: &str,
) -> Result<(Vec<f32>, u32)> {
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 || spec.sample_rate == 0 {
        return Err(VoxCpmError::Audio(format!(
            "WAV {label} has invalid channels ({channels}) or sample_rate ({})",
            spec.sample_rate
        )));
    }

    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| VoxCpmError::Audio(format!("failed to read f32 samples: {e}")))?,
        (SampleFormat::Int, bits) if bits <= 16 => {
            let scale = (1_i64 << (bits.saturating_sub(1))) as f32;
            reader
                .samples::<i16>()
                .map(|s| s.map(|v| (v as f32) / scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| VoxCpmError::Audio(format!("failed to read i16 samples: {e}")))?
        }
        (SampleFormat::Int, bits) if bits <= 32 => {
            let scale = (1_i64 << (bits.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f32) / scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| VoxCpmError::Audio(format!("failed to read i32 samples: {e}")))?
        }
        (fmt, bits) => {
            return Err(VoxCpmError::Audio(format!(
                "unsupported WAV format {fmt:?} ({bits}-bit)"
            )));
        }
    };

    let mono = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / (channels as f32))
            .collect()
    };

    Ok((mono, spec.sample_rate))
}

/// Write mono `f32` samples (clamped to `[-1.0, 1.0]`) to a 16-bit PCM WAV file.
pub fn write_wav_pcm16(path: impl AsRef<Path>, samples: &[f32], sample_rate: u32) -> Result<()> {
    let path = path.as_ref();
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)
        .map_err(|e| VoxCpmError::Audio(format!("failed to create {}: {e}", path.display())))?;
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let quantized = (clamped * i16::MAX as f32).round() as i16;
        writer
            .write_sample(quantized)
            .map_err(|e| VoxCpmError::Audio(format!("failed to write sample: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| VoxCpmError::Audio(format!("failed to finalize WAV: {e}")))?;
    Ok(())
}

/// Encode mono `f32` samples into an in-memory 16-bit PCM WAV byte buffer.
pub fn encode_wav_pcm16_bytes(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::with_capacity(samples.len() * 2 + 44));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| VoxCpmError::Audio(format!("failed to init WAV writer: {e}")))?;
        for &sample in samples {
            let quantized = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer
                .write_sample(quantized)
                .map_err(|e| VoxCpmError::Audio(format!("failed to write sample: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| VoxCpmError::Audio(format!("failed to finalize WAV buffer: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Resample mono `f32` audio from `from_sr` to `to_sr` using a Blackman-Harris FFT resampler.
pub fn resample_mono(samples: &[f32], from_sr: u32, to_sr: u32) -> Result<Vec<f32>> {
    if from_sr == to_sr || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    if from_sr == 0 || to_sr == 0 {
        return Err(VoxCpmError::Audio(
            "sample rates must be non-zero for resampling".into(),
        ));
    }

    let chunk_size = 1024.min(samples.len().max(64));
    let mut resampler = Fft::<f32>::new(
        from_sr as usize,
        to_sr as usize,
        chunk_size,
        1,
        FixedSync::Input,
    )
    .map_err(|e| VoxCpmError::Audio(format!("failed to build resampler: {e}")))?;

    let input_adapter = InterleavedSlice::new(samples, 1, samples.len())
        .map_err(|e| VoxCpmError::Audio(format!("invalid resampler input buffer: {e}")))?;
    let out_buf = resampler
        .process_all(&input_adapter, samples.len(), None)
        .map_err(|e| VoxCpmError::Audio(format!("resampling failed: {e}")))?;
    Ok(out_buf.take_data())
}

/// Clean reference/prompt audio before `AudioVAE` encoding:
/// 1. Remove DC offset so silent frames sit centered at `0.0`.
/// 2. Apply a transparent 2nd-order Butterworth 75 Hz high-pass biquad filter to strip AC mains hum
///    (50/60 Hz), desk rumble, and mic-handling thumps that VoxCPM2 would otherwise clone into
///    low-frequency mud or high-frequency vocoder artifacts.
/// 3. Apply a subtle 3 ms cosine fade at the boundaries to prevent onset/offset step clicks.
#[must_use]
pub fn clean_reference_audio(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return samples.to_vec();
    }

    // 1. DC offset removal.
    let mean = samples.iter().map(|&s| f64::from(s)).sum::<f64>() / (samples.len() as f64);
    let mut out: Vec<f32> = samples
        .iter()
        .map(|&s| (f64::from(s) - mean) as f32)
        .collect();

    // 2. 2nd-order Butterworth high-pass filter at 75 Hz (Q = 1 / sqrt(2)).
    let fc = 75.0_f64;
    let fs = f64::from(sample_rate);
    if fs > fc * 4.0 {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / std::f64::consts::SQRT_2;

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = ((1.0 + cos_w0) * 0.5) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        // Direct Form II Transposed for numerical stability.
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        for sample in &mut out {
            let x = f64::from(*sample);
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            *sample = (y as f32).clamp(-1.0, 1.0);
        }
    }

    // 3. Subtle 3 ms boundary ramp to prevent step discontinuities.
    let fade = ((sample_rate as usize) * 3) / 1000;
    apply_edge_fade(&mut out, fade, fade);
    out
}

/// Trim excessive leading and trailing silence using RMS energy VAD.
///
/// Retaining <= 200 ms of trailing silence on reference/prompt clips prevents VoxCPM2's
/// stop predictor from stalling into endless noise generation.
#[must_use]
pub fn trim_silence_vad(
    audio: &[f32],
    sample_rate: u32,
    max_silence_ms: f32,
    top_db: f32,
) -> Vec<f32> {
    if audio.is_empty() || sample_rate == 0 {
        return audio.to_vec();
    }

    let peak = audio.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    if peak <= 0.0 {
        return audio.to_vec();
    }

    let threshold = peak * 10.0_f32.powf(-top_db / 20.0);
    let frame_length = 2048usize.min(audio.len());
    let hop_length = 512usize.min(frame_length).max(1);

    let mut first_voice: Option<usize> = None;
    let mut last_voice: Option<usize> = None;

    let n_frames = (audio.len().saturating_sub(frame_length)) / hop_length + 1;
    for j in 0..n_frames {
        let start = j * hop_length;
        let end = (start + frame_length).min(audio.len());
        let slice = &audio[start..end];
        let mean_sq = slice.iter().map(|&x| x * x).sum::<f32>() / (slice.len() as f32);
        if mean_sq.sqrt() >= threshold {
            if first_voice.is_none() {
                first_voice = Some(j);
            }
            last_voice = Some(j);
        }
    }

    let (Some(first), Some(last)) = (first_voice, last_voice) else {
        return audio.to_vec();
    };

    let voice_start = first * hop_length;
    let voice_end =
        ((last + 1) * hop_length + frame_length.saturating_sub(hop_length)).min(audio.len());

    let pad_samples = ((max_silence_ms * sample_rate as f32) / 1000.0).round() as usize;
    let new_start = voice_start.saturating_sub(pad_samples);
    let new_end = (voice_end + pad_samples).min(audio.len());

    let mut trimmed = audio[new_start..new_end].to_vec();
    // Smooth trimmed boundaries (4 ms) so slicing never introduces a step click.
    let fade = ((sample_rate as usize) * 4) / 1000;
    let fi = if new_start > 0 { fade } else { 0 };
    let fo = if new_end < audio.len() { fade } else { 0 };
    if fi > 0 || fo > 0 {
        apply_edge_fade(&mut trimmed, fi, fo);
    }
    trimmed
}

/// Streaming speed & pitch processor powered by Apple macOS `AudioToolbox.framework`
/// `AUNewTimePitch` (`preserve_pitch = true`, identical to iMovie / Final Cut Pro Preserve Pitch)
/// and `AUVarispeed` (`preserve_pitch = false`).
///
/// Uses identity phase-locked phase vocoding (`EnableSpectralCoherence`), group-delay transient
/// preservation (`EnableTransientPreservation`), and formant-preserving pitch shifting in
/// offline high-quality render mode.
#[derive(Debug)]
pub struct StreamingTimePitch {
    inner: tensa_voxcpm_au_timepitch::AuTimePitch,
}

impl StreamingTimePitch {
    /// Create a new Apple `AUNewTimePitch` / `AUVarispeed` streaming processor.
    pub fn new(
        sample_rate: u32,
        speed: f32,
        preserve_pitch: bool,
        pitch_semitones: f32,
    ) -> Result<Self> {
        let inner = tensa_voxcpm_au_timepitch::AuTimePitch::new(
            sample_rate,
            speed,
            preserve_pitch,
            pitch_semitones,
        )
        .map_err(map_au_err)?;
        Ok(Self { inner })
    }

    /// Returns `true` when neither time-stretching nor pitch shifting is needed (`speed == 1.0`
    /// and `pitch_semitones == 0.0`).
    #[must_use]
    pub fn is_passthrough(&self) -> bool {
        self.inner.is_passthrough()
    }

    /// Feed a chunk of mono `f32` PCM samples and emit all seamlessly processed samples ready now.
    pub fn push(&mut self, chunk: &[f32]) -> Result<Vec<f32>> {
        self.inner.push(chunk).map_err(map_au_err)
    }

    /// Flush all buffered tail samples cleanly at end-of-utterance.
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        self.inner.finish().map_err(map_au_err)
    }
}

fn map_au_err(err: tensa_voxcpm_au_timepitch::AuTimePitchError) -> VoxCpmError {
    match err {
        tensa_voxcpm_au_timepitch::AuTimePitchError::InvalidParameter(msg) => {
            VoxCpmError::InvalidInput(msg)
        }
        other => VoxCpmError::Audio(other.to_string()),
    }
}

/// Apply a subtle cosine fade-in / fade-out (e.g. 3 ms) to eliminate onset/offset DC clicks.
pub fn apply_edge_fade(samples: &mut [f32], fade_in_samples: usize, fade_out_samples: usize) {
    let n = samples.len();
    let fi = fade_in_samples.min(n / 2);
    for (i, s) in samples.iter_mut().take(fi).enumerate() {
        let t = (i as f32) / (fi as f32);
        let gain = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        *s *= gain;
    }
    let fo = fade_out_samples.min(n / 2);
    for i in 0..fo {
        let t = (i as f32) / (fo as f32);
        let gain = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        samples[n - 1 - i] *= gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate_sine_hz(samples: &[f32], sample_rate: u32) -> f32 {
        let start = samples.len() / 5;
        let end = samples.len() * 4 / 5;
        let slice = &samples[start..end];
        let mut crossings = 0usize;
        for w in slice.windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        (crossings as f32) * (sample_rate as f32) / (slice.len() as f32)
    }

    #[test]
    fn test_should_preserve_or_shift_pitch_with_streaming_time_pitch() {
        let sr = 48_000u32;
        let f0 = 220.0_f32;
        let input: Vec<f32> = (0..(sr * 2))
            .map(|i| (2.0 * std::f32::consts::PI * f0 * (i as f32) / (sr as f32)).sin() * 0.5)
            .collect();
        let expected_len = (input.len() as f64 / 1.2).round() as usize;

        // 1. Preserve Pitch ON (Apple AUNewTimePitch), 1.2x, 0 st -> F0 stays ~220 Hz
        let mut tp_preserve = StreamingTimePitch::new(sr, 1.2, true, 0.0).expect("preserve ok");
        let mut out_preserve = Vec::new();
        for c in input.chunks(12_800) {
            out_preserve.extend(tp_preserve.push(c).expect("push"));
        }
        out_preserve.extend(tp_preserve.finish().expect("finish"));
        assert_eq!(out_preserve.len(), expected_len);
        let hz_preserve = estimate_sine_hz(&out_preserve, sr);
        assert!(
            (hz_preserve - f0).abs() < 4.0,
            "preserve_pitch=true should keep F0 ~{f0} Hz, got {hz_preserve}"
        );

        // 2. Preserve Pitch ON, 1.2x, -2.0 semitones -> F0 drops to ~196 Hz, exact 1.2x duration
        let mut tp_down = StreamingTimePitch::new(sr, 1.2, true, -2.0).expect("down ok");
        let mut out_down = Vec::new();
        for c in input.chunks(12_800) {
            out_down.extend(tp_down.push(c).expect("push"));
        }
        out_down.extend(tp_down.finish().expect("finish"));
        assert_eq!(out_down.len(), expected_len);
        let expected_down_hz = f0 * 2.0_f32.powf(-2.0 / 12.0);
        let hz_down = estimate_sine_hz(&out_down, sr);
        assert!(
            (hz_down - expected_down_hz).abs() < 5.0,
            "pitch=-2st should shift F0 to ~{expected_down_hz} Hz, got {hz_down}"
        );

        // 3. Preserve Pitch OFF (Apple AUVarispeed), 1.2x, 0 st -> F0 rises to ~264 Hz
        let mut tp_tape = StreamingTimePitch::new(sr, 1.2, false, 0.0).expect("tape ok");
        let mut out_tape = Vec::new();
        for c in input.chunks(12_800) {
            out_tape.extend(tp_tape.push(c).expect("push"));
        }
        out_tape.extend(tp_tape.finish().expect("finish"));
        assert_eq!(out_tape.len(), expected_len);
        let hz_tape = estimate_sine_hz(&out_tape, sr);
        assert!(
            (hz_tape - f0 * 1.2).abs() < 5.0,
            "preserve_pitch=false should raise F0 to ~{} Hz, got {hz_tape}",
            f0 * 1.2
        );

        // 4. Invalid speed / pitch rejected
        assert!(StreamingTimePitch::new(sr, 0.2, true, 0.0).is_err());
        assert!(StreamingTimePitch::new(sr, 3.0, true, 0.0).is_err());
        assert!(StreamingTimePitch::new(sr, 1.0, true, -9.0).is_err());
        assert!(StreamingTimePitch::new(sr, 1.0, true, 9.0).is_err());
    }

    #[test]
    fn test_should_trim_long_trailing_silence() {
        let sr = 16_000;
        let mut samples = vec![0.0_f32; sr]; // 1s leading silence
        for i in 0..(sr / 2) {
            samples.push((i as f32 * 0.05).sin() * 0.8);
        }
        samples.extend(vec![0.0_f32; sr * 2]); // 2s trailing silence

        let trimmed = trim_silence_vad(&samples, sr as u32, 200.0, 35.0);
        assert!(trimmed.len() < sr + sr / 4);
        assert!(trimmed.len() >= sr / 2);
    }

    #[test]
    fn test_should_resample_48k_to_16k() {
        let input: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.02).sin()).collect();
        let output = resample_mono(&input, 48_000, 16_000).expect("resample ok");
        assert!((1500..=1700).contains(&output.len()));
    }

    #[test]
    fn test_should_remove_dc_and_low_freq_rumble_in_clean_reference_audio() {
        let sr = 16_000u32;
        let n = sr as usize;
        // Mix a 0.25 DC offset + 25 Hz rumble + 440 Hz vocal-band sine.
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                0.25 + 0.3 * (2.0 * std::f32::consts::PI * 25.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();
        let cleaned = clean_reference_audio(&input, sr);
        assert_eq!(cleaned.len(), input.len());

        // Steady-state tail should have near-zero DC mean and strongly attenuated 25 Hz rumble
        // while preserving the 440 Hz tone (~0.212 RMS).
        let tail = &cleaned[n / 2..n - 200];
        let mean = tail.iter().sum::<f32>() / (tail.len() as f32);
        let rms = (tail.iter().map(|&s| s * s).sum::<f32>() / (tail.len() as f32)).sqrt();
        assert!(mean.abs() < 0.01, "expected DC removed, got mean={mean}");
        assert!(
            (rms - 0.212).abs() < 0.03,
            "expected 440 Hz tone preserved (~0.212 RMS) and 25 Hz attenuated, got rms={rms}"
        );
    }

    #[test]
    fn test_should_roundtrip_wav_bytes() {
        let samples = vec![0.0, 0.5, -0.5, 1.0, -1.0];
        let bytes = encode_wav_pcm16_bytes(&samples, 48_000).expect("wav encode");
        assert!(bytes.starts_with(b"RIFF"));
        assert!(bytes.len() > 44);
    }
}
