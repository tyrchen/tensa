//! Compact binary dataset loader (`.tcdat`) and 24 kHz WAV writer (`clade:DES-481`).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use crate::{
    error::{AudioTrainError, Result},
    spectral::SR,
};

const MAGIC_V1: &[u8; 8] = b"TCDAT001";
const MAGIC_V2: &[u8; 8] = b"TCDAT002";

/// One aligned utterance entry loaded from `.tcdat`.
#[derive(Debug, Clone)]
pub struct AudioExample {
    /// Domain ID (`0 = synth_teacher`, `1 = studio_real`).
    pub domain: u32,
    /// Phoneme token IDs `[P]`.
    pub ids: Vec<u32>,
    /// Per-phoneme frame durations `[P]`.
    pub dur: Vec<u32>,
    /// Per-frame fundamental frequency `F0` in Hz `[T]` (`0.0` = unvoiced; empty for `TCDAT001`).
    pub f0: Vec<f32>,
    /// 24 kHz PCM waveform samples (normalized `[-1, 1]`).
    pub wav: Vec<f32>,
}

const MAX_RECORDS: usize = 1_000_000;
const MAX_TOKENS_PER_RECORD: usize = 65_536;
const MAX_FRAMES_PER_RECORD: usize = 1_000_000;
const MAX_WAV_SAMPLES_PER_RECORD: usize = 48_000_000;

fn check_bounded_len(
    field: &str,
    len: usize,
    max_cap: usize,
    elem_bytes: usize,
    remaining_bytes: u64,
    path: &Path,
) -> Result<usize> {
    if len > max_cap {
        return Err(AudioTrainError::InvalidArg(format!(
            "{}: declared {field}={len} exceeds cap {max_cap}",
            path.display()
        )));
    }
    let bytes = len.checked_mul(elem_bytes).ok_or_else(|| {
        AudioTrainError::InvalidArg(format!("{}: {field} byte length overflow", path.display()))
    })?;
    if (bytes as u64) > remaining_bytes {
        return Err(AudioTrainError::InvalidArg(format!(
            "{}: declared {field}={len} requires {bytes} bytes, but only {remaining_bytes} bytes \
             remain",
            path.display()
        )));
    }
    Ok(bytes)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// Loads all aligned examples from a `.tcdat` file (`TCDAT001` or `TCDAT002` with F0).
///
/// # Errors
/// Returns [`AudioTrainError`] on magic mismatch, out-of-bounds declared lengths, or truncated
/// payload.
pub fn load_tcdat(path: &Path) -> Result<Vec<AudioExample>> {
    let file = File::open(path)?;
    let total_len = file.metadata()?.len();
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    let is_v2 = if &magic == MAGIC_V1 {
        false
    } else if &magic == MAGIC_V2 {
        true
    } else {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid tcdat magic in {}",
            path.display()
        )));
    };
    let count = read_u32(&mut r)? as usize;
    let mut pos: u64 = 12;
    let min_rec_bytes = if is_v2 { 16usize } else { 12usize };
    check_bounded_len(
        "count",
        count,
        MAX_RECORDS,
        min_rec_bytes,
        total_len.saturating_sub(pos),
        path,
    )?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let domain = read_u32(&mut r)?;
        let p_len = read_u32(&mut r)? as usize;
        let t_len = if is_v2 { read_u32(&mut r)? as usize } else { 0 };
        let wav_len = read_u32(&mut r)? as usize;
        pos = pos.saturating_add(min_rec_bytes as u64);

        let ids_dur_bytes = check_bounded_len(
            "p_len",
            p_len,
            MAX_TOKENS_PER_RECORD,
            8,
            total_len.saturating_sub(pos),
            path,
        )?;
        let f0_bytes = if is_v2 {
            check_bounded_len(
                "t_len",
                t_len,
                MAX_FRAMES_PER_RECORD,
                4,
                total_len
                    .saturating_sub(pos)
                    .saturating_sub(ids_dur_bytes as u64),
                path,
            )?
        } else {
            0
        };
        let wav_bytes = check_bounded_len(
            "wav_len",
            wav_len,
            MAX_WAV_SAMPLES_PER_RECORD,
            2,
            total_len
                .saturating_sub(pos)
                .saturating_sub((ids_dur_bytes + f0_bytes) as u64),
            path,
        )?;

        let mut ids = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            ids.push(read_u32(&mut r)?);
        }
        let mut dur = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            dur.push(read_u32(&mut r)?);
        }
        let f0 = if is_v2 {
            let mut raw_f0 = vec![0u8; f0_bytes];
            r.read_exact(&mut raw_f0)?;
            raw_f0
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        } else {
            Vec::new()
        };
        let mut raw = vec![0u8; wav_bytes];
        r.read_exact(&mut raw)?;
        pos = pos.saturating_add((ids_dur_bytes + f0_bytes + wav_bytes) as u64);
        let wav: Vec<f32> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32767.0)
            .collect();
        out.push(AudioExample {
            domain,
            ids,
            dur,
            f0,
            wav,
        });
    }
    Ok(out)
}

/// Writes a mono 16-bit PCM WAV file at `sample_rate` Hz.
///
/// # Errors
/// Propagates WAV encoding or I/O errors.
pub fn write_wav_mono(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if sample_rate == 0 {
        return Err(AudioTrainError::InvalidArg(
            "WAV sample_rate must be > 0".into(),
        ));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w =
        hound::WavWriter::create(path, spec).map_err(|e| AudioTrainError::Wav(e.to_string()))?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        w.write_sample(v)
            .map_err(|e| AudioTrainError::Wav(e.to_string()))?;
    }
    w.finalize()
        .map_err(|e| AudioTrainError::Wav(e.to_string()))?;
    Ok(())
}

/// Writes a mono 24 kHz 16-bit PCM WAV file.
///
/// # Errors
/// Propagates WAV encoding or I/O errors.
pub fn write_wav_24k(path: &Path, samples: &[f32]) -> Result<()> {
    write_wav_mono(path, samples, SR as u32)
}
