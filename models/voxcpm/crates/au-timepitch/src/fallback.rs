//! Portable pure-Rust WSOLA + resampling time-stretch/pitch-shift fallback for non-macOS hosts
//! (e.g. Linux CUDA servers) where Apple `AudioToolbox.framework` is unavailable.

use crate::{AuTimePitchError, MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED};

/// Portable time-scale and pitch-shift processor for non-macOS hosts.
#[derive(Debug)]
pub struct AuTimePitch {
    sample_rate: u32,
    speed: f32,
    preserve_pitch: bool,
    pitch_semitones: f32,
    passthrough: bool,
    buf: Vec<f32>,
}

impl AuTimePitch {
    /// Creates a new portable time-pitch processor validating the same parameter bounds as macOS
    /// `AUNewTimePitch`.
    ///
    /// # Errors
    /// Returns [`AuTimePitchError::InvalidParameter`] when `sample_rate`, `speed`, or
    /// `pitch_semitones` is out of range.
    pub fn new(
        sample_rate: u32,
        speed: f32,
        preserve_pitch: bool,
        pitch_semitones: f32,
    ) -> Result<Self, AuTimePitchError> {
        if sample_rate == 0 {
            return Err(AuTimePitchError::InvalidParameter(
                "sample_rate must be > 0".into(),
            ));
        }
        if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
            return Err(AuTimePitchError::InvalidParameter(format!(
                "speed must be finite and in {MIN_SPEED}..={MAX_SPEED}, got {speed}"
            )));
        }
        if !pitch_semitones.is_finite()
            || !(MIN_PITCH_SEMITONES..=MAX_PITCH_SEMITONES).contains(&pitch_semitones)
        {
            return Err(AuTimePitchError::InvalidParameter(format!(
                "pitch_semitones must be finite and in \
                 {MIN_PITCH_SEMITONES}..={MAX_PITCH_SEMITONES}, got {pitch_semitones}"
            )));
        }
        let passthrough = (speed - 1.0).abs() < 1e-3 && pitch_semitones.abs() < 1e-3;
        Ok(Self {
            sample_rate,
            speed,
            preserve_pitch,
            pitch_semitones,
            passthrough,
            buf: Vec::new(),
        })
    }

    /// Returns `true` when neither time-stretching nor pitch shifting is active.
    #[must_use]
    pub const fn is_passthrough(&self) -> bool {
        self.passthrough
    }

    /// Pushes mono `f32` PCM samples.
    ///
    /// # Errors
    /// Never fails on the portable fallback path.
    pub fn push(&mut self, chunk: &[f32]) -> Result<Vec<f32>, AuTimePitchError> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if self.passthrough {
            return Ok(chunk.to_vec());
        }
        self.buf.extend_from_slice(chunk);
        Ok(Vec::new())
    }

    /// Flushes and processes buffered samples with exact target length (`len / speed`).
    ///
    /// # Errors
    /// Never fails on the portable fallback path.
    pub fn finish(&mut self) -> Result<Vec<f32>, AuTimePitchError> {
        if self.passthrough || self.buf.is_empty() {
            self.buf.clear();
            return Ok(Vec::new());
        }
        let input = std::mem::take(&mut self.buf);
        let pitch_ratio = 2.0_f64.powf(f64::from(self.pitch_semitones) / 12.0);
        if !self.preserve_pitch {
            let combined_rate = f64::from(self.speed) * pitch_ratio;
            let varispeed_len = ((input.len() as f64) / combined_rate).round() as usize;
            if varispeed_len == 0 {
                return Ok(Vec::new());
            }
            return Ok(resample_linear(&input, varispeed_len));
        }

        let target_len = ((input.len() as f64) / f64::from(self.speed)).round() as usize;
        if target_len == 0 {
            return Ok(Vec::new());
        }
        // First time-stretch by `speed / pitch_ratio` using WSOLA (preserving pitch), then
        // resample by `pitch_ratio` to land at exact `target_len` with shifted pitch.
        let stretched_len = ((target_len as f64) * pitch_ratio).round().max(1.0) as usize;
        let stretched = wsola_stretch(&input, stretched_len, self.sample_rate);
        if (pitch_ratio - 1.0).abs() < 1e-6 {
            Ok(stretched)
        } else {
            Ok(resample_linear(&stretched, target_len))
        }
    }
}

fn resample_linear(input: &[f32], out_len: usize) -> Vec<f32> {
    if input.is_empty() || out_len == 0 {
        return Vec::new();
    }
    let ratio = (input.len() as f64) / (out_len as f64);
    let last = input.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        out.push(input[idx] + (input[next] - input[idx]) * frac);
    }
    out
}

/// Pure-Rust WSOLA (Waveform Similarity Overlap-Add) time-scale modification preserving pitch.
fn wsola_stretch(input: &[f32], target_len: usize, sample_rate: u32) -> Vec<f32> {
    let win = ((sample_rate as usize) / 40).clamp(256, 2048) & !1; // ~25 ms Hann window
    let hop_syn = win / 2;
    if input.len() <= win {
        return resample_linear(input, target_len);
    }

    let hann: Vec<f32> = (0..win)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (i as f32) / (win as f32)).cos())
        .collect();

    let mut out = vec![0.0_f32; target_len + win];
    let mut norm = vec![0.0_f32; target_len + win];
    let search = hop_syn / 2;
    let scale = (input.len() - win) as f64 / (target_len.saturating_sub(hop_syn).max(1) as f64);

    // Seed first frame at offset 0
    for i in 0..win {
        let w = hann[i];
        out[i] += input[i] * w;
        norm[i] += w;
    }

    let mut prev_in_pos: usize = 0;
    let mut out_pos: usize = hop_syn;
    while out_pos < target_len {
        let ideal_in = ((out_pos as f64) * scale).round() as usize;
        let ref_pos = (prev_in_pos + hop_syn).min(input.len() - win);
        let lo = ideal_in.saturating_sub(search);
        let hi = (ideal_in + search).min(input.len() - win);

        let mut best_pos = ideal_in.min(input.len() - win);
        let mut best_corr = f32::NEG_INFINITY;
        // Stride 4 during coarse correlation search for speed
        let mut cand = lo;
        while cand <= hi {
            let mut dot = 0.0_f32;
            let mut i = 0;
            while i < hop_syn {
                dot += input[ref_pos + i] * input[cand + i];
                i += 4;
            }
            if dot > best_corr {
                best_corr = dot;
                best_pos = cand;
            }
            cand += 2;
        }

        for i in 0..win {
            let w = hann[i];
            out[out_pos + i] += input[best_pos + i] * w;
            norm[out_pos + i] += w;
        }
        prev_in_pos = best_pos;
        out_pos += hop_syn;
    }

    out.truncate(target_len);
    for (y, n) in out.iter_mut().zip(norm.iter()) {
        if *n > 1e-6 {
            *y /= *n;
        }
    }
    out
}
