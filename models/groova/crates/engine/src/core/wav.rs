//! 48 kHz stereo PCM16 and WAV encoding matching `groova/msvae.py` (`clade:DES-597` §5).
#![allow(
    clippy::disallowed_methods,
    reason = "synchronous WAV export helper invoked by CLI or spawn_blocking"
)]

use std::{io::Cursor, path::Path};

use hound::{SampleFormat, WavSpec, WavWriter};

use crate::core::{
    config::{GROOVA_AUDIO_CHANNELS, GROOVA_SAMPLE_RATE},
    error::{GroovaError, Result},
};

/// Validates planar stereo `[left, right]` waveforms and encodes interleaved little-endian
/// signed 16-bit PCM bytes (`L0, R0, L1, R1, ...`).
///
/// # Errors
/// Returns [`GroovaError::Audio`] if channels have unequal lengths, are empty, or contain
/// non-finite values.
pub fn encode_stereo_pcm16(stereo: &[Vec<f32>; 2], normalize: bool) -> Result<Vec<u8>> {
    let left = &stereo[0];
    let right = &stereo[1];
    if left.is_empty() || left.len() != right.len() {
        return Err(GroovaError::Audio(format!(
            "invalid stereo buffers: left={} right={}",
            left.len(),
            right.len()
        )));
    }
    let mut peak = 0.0_f32;
    for (&l, &r) in left.iter().zip(right.iter()) {
        if !l.is_finite() || !r.is_finite() {
            return Err(GroovaError::NumericalInstability {
                stage: "wav_encode",
                detail: "non-finite sample in decoded stereo waveform".to_owned(),
            });
        }
        peak = peak.max(l.abs()).max(r.abs());
    }
    let scale = if normalize && peak > 1e-8 {
        1.0 / peak
    } else if normalize {
        0.0
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(left.len() * GROOVA_AUDIO_CHANNELS * 2);
    for (&l, &r) in left.iter().zip(right.iter()) {
        let li = float_to_i16(l * scale);
        let ri = float_to_i16(r * scale);
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    Ok(out)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn float_to_i16(v: f32) -> i16 {
    (v * 32_767.0).clamp(-32_768.0, 32_767.0) as i16
}

/// Encodes planar stereo `f32` audio into a complete 48 kHz 16-bit stereo RIFF WAV byte buffer.
///
/// # Errors
/// Returns [`GroovaError::Audio`] on validation or WAV writer failure.
pub fn encode_stereo_wav_bytes(stereo: &[Vec<f32>; 2], normalize: bool) -> Result<Vec<u8>> {
    let pcm = encode_stereo_pcm16(stereo, normalize)?;
    pcm16_to_wav_bytes(&pcm)
}

/// Wraps interleaved 48 kHz stereo signed 16-bit LE PCM bytes into a standard WAV container.
///
/// # Errors
/// Returns [`GroovaError::Audio`] if `pcm16_le` length is not aligned to 4-byte stereo frames.
pub fn pcm16_to_wav_bytes(pcm16_le: &[u8]) -> Result<Vec<u8>> {
    if !pcm16_le.len().is_multiple_of(4) {
        return Err(GroovaError::Audio(format!(
            "stereo PCM16 byte length {} not divisible by 4",
            pcm16_le.len()
        )));
    }
    let spec = WavSpec {
        channels: 2,
        sample_rate: GROOVA_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + pcm16_le.len()));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|err| GroovaError::Audio(format!("WAV header error: {err}")))?;
        let (chunks, _) = pcm16_le.as_chunks::<2>();
        for pair in chunks {
            let sample = i16::from_le_bytes(*pair);
            writer
                .write_sample(sample)
                .map_err(|err| GroovaError::Audio(format!("WAV sample write error: {err}")))?;
        }
        writer
            .finalize()
            .map_err(|err| GroovaError::Audio(format!("WAV finalize error: {err}")))?;
    }
    Ok(cursor.into_inner())
}

/// Writes planar stereo `f32` audio directly to a 48 kHz stereo WAV file on disk.
///
/// # Errors
/// Returns [`GroovaError`] on encoding or filesystem error.
pub fn write_stereo_wav_file(
    path: impl AsRef<Path>,
    stereo: &[Vec<f32>; 2],
    normalize: bool,
) -> Result<()> {
    let bytes = encode_stereo_wav_bytes(stereo, normalize)?;
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}
