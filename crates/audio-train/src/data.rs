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
const MAGIC_MEL256: &[u8; 8] = b"TCMEL256";

/// One precomputed `hop=256` 100-bin Vocos-24kHz Mel utterance loaded from `.mel256`.
#[derive(Debug, Clone)]
pub struct Mel256Example {
    /// Domain ID (`0 = synth_teacher`, `1 = studio_real`).
    pub domain: u32,
    /// Phoneme token IDs `[P]`.
    pub ids: Vec<u32>,
    /// Per-phoneme frame durations `[P]` at `hop=256`.
    pub dur: Vec<u32>,
    /// Per-frame fundamental frequency `F0` in Hz `[T]` (`0.0` = unvoiced).
    pub f0: Vec<f32>,
    /// Precomputed quantized `mel * 1000` `[T * n_mel]` in channel-last order.
    pub mel_q: Vec<i16>,
}

/// Complete `.mel256` dataset with global normalization statistics.
#[derive(Debug, Clone)]
pub struct Mel256Dataset {
    /// Mel channel count (`100`).
    pub n_mel: usize,
    /// Global log-Mel mean.
    pub mel_mean: f32,
    /// Global log-Mel standard deviation.
    pub mel_std: f32,
    /// Aligned utterance entries.
    pub items: Vec<Mel256Example>,
}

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

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// Loads all aligned examples from a `.tcdat` file (`TCDAT001` or `TCDAT002` with F0).
///
/// # Errors
/// Returns [`AudioTrainError`] on magic mismatch or truncated file.
pub fn load_tcdat(path: &Path) -> Result<Vec<AudioExample>> {
    let mut r = BufReader::new(File::open(path)?);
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
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let domain = read_u32(&mut r)?;
        let p_len = read_u32(&mut r)? as usize;
        let t_len = if is_v2 { read_u32(&mut r)? as usize } else { 0 };
        let wav_len = read_u32(&mut r)? as usize;
        let mut ids = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            ids.push(read_u32(&mut r)?);
        }
        let mut dur = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            dur.push(read_u32(&mut r)?);
        }
        let f0 = if is_v2 {
            let mut raw_f0 = vec![0u8; t_len * 4];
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
        let mut raw = vec![0u8; wav_len * 2];
        r.read_exact(&mut raw)?;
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

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

/// Loads a precomputed `TCMEL256` dataset (`hop=256`, 100-bin `charactr/vocos-mel-24khz` Mels).
///
/// # Errors
/// Returns [`AudioTrainError`] on magic mismatch or truncated file.
pub fn load_mel256(path: &Path) -> Result<Mel256Dataset> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC_MEL256 {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid mel256 magic in {}",
            path.display()
        )));
    }
    let count = read_u32(&mut r)? as usize;
    let n_mel = read_u32(&mut r)? as usize;
    let mel_mean = read_f32(&mut r)?;
    let mel_std = read_f32(&mut r)?;
    let mut items = Vec::with_capacity(count);
    for _ in 0..count {
        let domain = read_u32(&mut r)?;
        let p_len = read_u32(&mut r)? as usize;
        let t_len = read_u32(&mut r)? as usize;
        let mut ids = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            ids.push(read_u32(&mut r)?);
        }
        let mut dur = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            dur.push(read_u32(&mut r)?);
        }
        let mut raw_f0 = vec![0u8; t_len * 4];
        r.read_exact(&mut raw_f0)?;
        let f0: Vec<f32> = raw_f0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut raw_mel = vec![0u8; t_len * n_mel * 2];
        r.read_exact(&mut raw_mel)?;
        let mel_q: Vec<i16> = raw_mel
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect();
        items.push(Mel256Example {
            domain,
            ids,
            dur,
            f0,
            mel_q,
        });
    }
    Ok(Mel256Dataset {
        n_mel,
        mel_mean,
        mel_std,
        items,
    })
}

/// Writes a mono 24 kHz 16-bit PCM WAV file.
///
/// # Errors
/// Propagates WAV encoding or I/O errors.
pub fn write_wav_24k(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SR as u32,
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
