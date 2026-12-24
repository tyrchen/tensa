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

const MAGIC: &[u8; 8] = b"TCDAT001";

/// One aligned utterance entry loaded from `.tcdat`.
#[derive(Debug, Clone)]
pub struct AudioExample {
    /// Domain ID (`0 = synth_teacher`, `1 = studio_real`).
    pub domain: u32,
    /// Phoneme token IDs `[P]`.
    pub ids: Vec<u32>,
    /// Per-phoneme frame durations `[P]`.
    pub dur: Vec<u32>,
    /// 24 kHz PCM waveform samples (normalized `[-1, 1]`).
    pub wav: Vec<f32>,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// Loads all aligned examples from a `.tcdat` file.
///
/// # Errors
/// Returns [`AudioTrainError`] on magic mismatch or truncated file.
pub fn load_tcdat(path: &Path) -> Result<Vec<AudioExample>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(AudioTrainError::InvalidArg(format!(
            "invalid tcdat magic in {}",
            path.display()
        )));
    }
    let count = read_u32(&mut r)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let domain = read_u32(&mut r)?;
        let p_len = read_u32(&mut r)? as usize;
        let wav_len = read_u32(&mut r)? as usize;
        let mut ids = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            ids.push(read_u32(&mut r)?);
        }
        let mut dur = Vec::with_capacity(p_len);
        for _ in 0..p_len {
            dur.push(read_u32(&mut r)?);
        }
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
            wav,
        });
    }
    Ok(out)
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
