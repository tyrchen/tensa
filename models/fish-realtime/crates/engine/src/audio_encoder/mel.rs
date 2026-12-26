//! Streaming 16 kHz log-mel spectrogram extractor for Fish Audio Realtime1-Mini (`clade:RFC-134`).
//!
//! Matches `fishaudio/realtime1-mini-atd/audio_mel.py` bit-for-bit:
//! - Single continuous `center = false` STFT on the 16 kHz sample clock
//! - 400-sample periodic Hann window, 160-sample hop (10 ms/frame)
//! - 128 Slaney-scale, area-normalized mel bins (`[0, 8000]` Hz)
//! - `log10(max(mel_power, 1e-10))`, clamped at calibrated `floor`, then `(x + offset) / scale`
//! - 320 ms chunk = 32 frames = 5120 samples; 15 ms overhang = 240 samples

use std::{f32::consts::PI, path::Path, sync::Arc};

use realfft::{RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};

use crate::audio_encoder::error::{FishAudioError, Result};

/// Fixed input audio sample rate (16 kHz).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT window size (`25 ms` at 16 kHz).
pub const N_FFT: usize = 400;
/// STFT analysis window length.
pub const WIN_LENGTH: usize = 400;
/// STFT hop size (`10 ms` at 16 kHz).
pub const HOP_LENGTH: usize = 160;
/// Number of real-FFT frequency bins (`N_FFT / 2 + 1 = 201`).
pub const N_FREQS: usize = N_FFT / 2 + 1;
/// Number of Slaney mel bins.
pub const N_MELS: usize = 128;
/// Default minimum mel frequency (Hz).
pub const F_MIN: f32 = 0.0;
/// Default maximum mel frequency (Hz).
pub const F_MAX: f32 = 8_000.0;
/// Mel frames per 320 ms ATD chunk.
pub const CHUNK_FRAMES: usize = 32;
/// Samples per 320 ms ATD chunk (`32 * 160 = 5120`).
pub const CHUNK_SAMPLES: usize = CHUNK_FRAMES * HOP_LENGTH;
/// Trailing lookahead overhang samples needed to finalize the last STFT frame (`400 - 160 = 240`).
pub const CHUNK_OVERHANG_SAMPLES: usize = WIN_LENGTH - HOP_LENGTH;
/// Default calibrated log10 floor matching `realtime1-mini-atd/mel_calibration.json`.
pub const DEFAULT_LOG10_FLOOR: f32 = -6.558_402_5;

/// Number of complete `center = false` STFT frames available in `n_samples` samples.
#[must_use]
pub const fn frames_available(n_samples: usize) -> usize {
    if n_samples < WIN_LENGTH {
        0
    } else {
        (n_samples - WIN_LENGTH) / HOP_LENGTH + 1
    }
}

/// Minimum sample count required to finalize `n_frames` complete STFT frames.
#[must_use]
pub const fn samples_needed(n_frames: usize) -> usize {
    if n_frames == 0 {
        0
    } else {
        (n_frames - 1) * HOP_LENGTH + WIN_LENGTH
    }
}

/// Minimum sample count at which 0-based chunk `chunk` has all 32 frames finalized.
#[must_use]
pub const fn chunk_available_at_samples(chunk: usize) -> usize {
    samples_needed(CHUNK_FRAMES * (chunk + 1))
}

/// Fixed log-mel geometry, floor, and affine normalization parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MelCalibration {
    /// Sample rate (`16000`).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    /// FFT size (`400`).
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    /// Window length (`400`).
    #[serde(default = "default_win_length")]
    pub win_length: usize,
    /// Hop length (`160`).
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    /// Number of mel bins (`128`).
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    /// Minimum frequency in Hz (`0.0`).
    #[serde(default = "default_f_min")]
    pub f_min: f32,
    /// Maximum frequency in Hz (`8000.0`).
    #[serde(default = "default_f_max")]
    pub f_max: f32,
    /// Must be `false` for causal streaming STFT.
    #[serde(default)]
    pub center: bool,
    /// Log10 power floor (`-6.558402478694916`).
    #[serde(default = "default_floor")]
    pub floor: f32,
    /// Additive offset applied after flooring (`4.0`).
    #[serde(default = "default_norm_offset")]
    pub norm_offset: f32,
    /// Divisor applied after offset (`4.0`).
    #[serde(default = "default_norm_scale")]
    pub norm_scale: f32,
}

impl Default for MelCalibration {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            win_length: WIN_LENGTH,
            hop_length: HOP_LENGTH,
            n_mels: N_MELS,
            f_min: F_MIN,
            f_max: F_MAX,
            center: false,
            floor: DEFAULT_LOG10_FLOOR,
            norm_offset: 4.0,
            norm_scale: 4.0,
        }
    }
}

impl MelCalibration {
    /// Loads and validates `mel_calibration.json` from disk (synchronous model-load path).
    ///
    /// # Errors
    ///
    /// Returns an I/O, JSON, or validation error.
    #[allow(clippy::disallowed_methods)]
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cal: Self = serde_json::from_str(&text)?;
        cal.validate()?;
        Ok(cal)
    }

    /// Validates all fixed geometry and numeric constraints.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::InvalidArg`] if any parameter is unsupported or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate != SAMPLE_RATE {
            return Err(FishAudioError::InvalidArg {
                field: "sample_rate",
                reason: format!("expected {SAMPLE_RATE}, got {}", self.sample_rate),
            });
        }
        if self.n_fft != N_FFT || self.win_length != WIN_LENGTH || self.hop_length != HOP_LENGTH {
            return Err(FishAudioError::InvalidArg {
                field: "stft_geometry",
                reason: format!(
                    "expected n_fft={N_FFT}, win_length={WIN_LENGTH}, hop_length={HOP_LENGTH}"
                ),
            });
        }
        if self.n_mels != N_MELS {
            return Err(FishAudioError::InvalidArg {
                field: "n_mels",
                reason: format!("expected {N_MELS}, got {}", self.n_mels),
            });
        }
        if self.center {
            return Err(FishAudioError::InvalidArg {
                field: "center",
                reason: "center=true is not supported for causal streaming STFT".to_owned(),
            });
        }
        for (field, val) in [
            ("f_min", self.f_min),
            ("f_max", self.f_max),
            ("floor", self.floor),
            ("norm_offset", self.norm_offset),
            ("norm_scale", self.norm_scale),
        ] {
            if !val.is_finite() {
                return Err(FishAudioError::InvalidArg {
                    field,
                    reason: format!("expected finite number, got {val}"),
                });
            }
        }
        let nyquist = (self.sample_rate as f32) * 0.5;
        if !(0.0 <= self.f_min && self.f_min < self.f_max && self.f_max <= nyquist) {
            return Err(FishAudioError::InvalidArg {
                field: "f_min/f_max",
                reason: format!(
                    "invalid mel frequency bounds [{}, {}] for {} Hz",
                    self.f_min, self.f_max, self.sample_rate
                ),
            });
        }
        if self.norm_scale <= 0.0 {
            return Err(FishAudioError::InvalidArg {
                field: "norm_scale",
                reason: format!("expected > 0, got {}", self.norm_scale),
            });
        }
        Ok(())
    }

    /// Applies floor clamp and affine normalization to a single raw `log10` mel value.
    #[inline]
    #[must_use]
    pub fn normalize_log10_value(&self, raw_log10: f32) -> f32 {
        (raw_log10.max(self.floor) + self.norm_offset) / self.norm_scale
    }
}

/// Builds the `[n_mels, n_freqs]` row-major Slaney-scale, area-normalized mel filterbank
/// matching `torchaudio.functional.melscale_fbanks(..., norm="slaney", mel_scale="slaney")`.
#[must_use]
pub fn build_slaney_mel_fbanks(
    n_freqs: usize,
    f_min: f32,
    f_max: f32,
    n_mels: usize,
    sample_rate: usize,
) -> Vec<f32> {
    let f_sp: f64 = 200.0 / 3.0;
    let min_log_hz: f64 = 1000.0;
    let min_log_mel: f64 = min_log_hz / f_sp;
    let logstep: f64 = 6.4_f64.ln() / 27.0;

    let hz_to_mel = |freq: f64| -> f64 {
        if freq >= min_log_hz {
            min_log_mel + (freq / min_log_hz).ln() / logstep
        } else {
            freq / f_sp
        }
    };

    let nyquist = (sample_rate / 2) as f64;
    let all_freqs: Vec<f64> = (0..n_freqs)
        .map(|i| {
            if n_freqs <= 1 {
                0.0
            } else {
                nyquist * (i as f64) / ((n_freqs - 1) as f64)
            }
        })
        .collect();

    let m_lo = hz_to_mel(f64::from(f_min));
    let m_hi = hz_to_mel(f64::from(f_max));
    let n_pts = n_mels + 2;
    let f_pts: Vec<f64> = (0..n_pts)
        .map(|i| {
            let m = m_lo + (m_hi - m_lo) * (i as f64) / ((n_pts - 1) as f64);
            if m >= min_log_mel {
                min_log_hz * (logstep * (m - min_log_mel)).exp()
            } else {
                f_sp * m
            }
        })
        .collect();

    let mut fb = vec![0.0_f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        let d_left = f_center - f_left;
        let d_right = f_right - f_center;
        for (k, &freq) in all_freqs.iter().enumerate() {
            let down = (freq - f_left) / d_left;
            let up = (f_right - freq) / d_right;
            let w = down.min(up).max(0.0) * enorm;
            fb[m * n_freqs + k] = w as f32;
        }
    }
    fb
}

/// Whole-clip and frame-level causal `center = false` log10-mel spectrogram extractor.
pub struct LogMelSpectrogram {
    calibration: MelCalibration,
    /// `[N_MELS, N_FREQS]` row-major mel filterbank.
    fb: Vec<f32>,
    /// Periodic Hann window of length `WIN_LENGTH` (`torch.hann_window(400)`).
    window: Vec<f32>,
    /// Pre-planned 400-point real-to-complex FFT.
    fft: Arc<dyn RealToComplex<f32>>,
}

impl std::fmt::Debug for LogMelSpectrogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogMelSpectrogram")
            .field("calibration", &self.calibration)
            .finish_non_exhaustive()
    }
}

impl LogMelSpectrogram {
    /// Creates a new log-mel spectrogram extractor for the given calibration.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::InvalidArg`] if `calibration` fails validation.
    pub fn new(calibration: MelCalibration) -> Result<Self> {
        calibration.validate()?;
        let fb = build_slaney_mel_fbanks(
            N_FREQS,
            calibration.f_min,
            calibration.f_max,
            calibration.n_mels,
            calibration.sample_rate,
        );
        // Periodic Hann window matches `torch.hann_window(400)` (periodic=True default).
        let window: Vec<f32> = (0..WIN_LENGTH)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f32) / (WIN_LENGTH as f32)).cos()))
            .collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        Ok(Self {
            calibration,
            fb,
            window,
            fft,
        })
    }

    /// Returns the active [`MelCalibration`].
    #[must_use]
    pub const fn calibration(&self) -> &MelCalibration {
        &self.calibration
    }

    /// Computes raw `log10` mel frames `[n_frames, N_MELS]` (time-major) from a contiguous PCM
    /// slice starting at the exact boundary of frame 0.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::InvalidArg`] if `pcm` contains non-finite values.
    pub fn compute_raw_log10_frames(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        if pcm.iter().any(|v| !v.is_finite()) {
            return Err(FishAudioError::InvalidArg {
                field: "pcm",
                reason: "waveform contains NaN or infinite values".to_owned(),
            });
        }
        let n_frames = frames_available(pcm.len());
        if n_frames == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0_f32; n_frames * N_MELS];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0.0_f32; N_FREQS];

        for frame_idx in 0..n_frames {
            let start = frame_idx * HOP_LENGTH;
            for (dst, (&sample, &win)) in input
                .iter_mut()
                .zip(pcm[start..start + WIN_LENGTH].iter().zip(&self.window))
            {
                *dst = sample * win;
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .map_err(|e| FishAudioError::InvalidArg {
                    field: "fft",
                    reason: e.to_string(),
                })?;
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.re.mul_add(c.re, c.im * c.im);
            }
            let frame_out = &mut out[frame_idx * N_MELS..(frame_idx + 1) * N_MELS];
            for m in 0..N_MELS {
                let row = &self.fb[m * N_FREQS..(m + 1) * N_FREQS];
                let mut acc = 0.0_f32;
                for (&w, &p) in row.iter().zip(&power) {
                    acc = w.mul_add(p, acc);
                }
                frame_out[m] = acc.max(1e-10).log10();
            }
        }
        Ok(out)
    }

    /// Computes normalized whole-clip log-mel features in `[N_MELS, n_frames]` (mel-major) layout,
    /// matching `LogMelSpectrogram.forward()` in `audio_mel.py`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::compute_raw_log10_frames`].
    pub fn forward_mel_major(&self, pcm: &[f32]) -> Result<(Vec<f32>, usize)> {
        let raw = self.compute_raw_log10_frames(pcm)?;
        let n_frames = raw.len() / N_MELS;
        let mut out = vec![0.0_f32; N_MELS * n_frames];
        for t in 0..n_frames {
            for m in 0..N_MELS {
                out[m * n_frames + t] = self.calibration.normalize_log10_value(raw[t * N_MELS + m]);
            }
        }
        Ok((out, n_frames))
    }
}

/// Incremental 16 kHz streaming log-mel extractor maintaining a continuous `center = false` STFT
/// clock and producing causal 300-frame encoder windows per 320 ms chunk.
#[derive(Debug)]
pub struct StreamingLogMel {
    transform: LogMelSpectrogram,
    pcm: Vec<f32>,
    pcm_offset: usize,
    /// Time-major raw `log10` frames `[frames_final, N_MELS]`, compacted periodically if desired.
    raw_frames: Vec<f32>,
    frames_offset: usize,
    n_frames: usize,
    samples_seen: usize,
}

impl StreamingLogMel {
    /// Creates a new streaming log-mel extractor starting at sample 0.
    ///
    /// # Errors
    ///
    /// Propagates calibration validation errors.
    pub fn new(calibration: MelCalibration) -> Result<Self> {
        Ok(Self {
            transform: LogMelSpectrogram::new(calibration)?,
            pcm: Vec::new(),
            pcm_offset: 0,
            raw_frames: Vec::new(),
            frames_offset: 0,
            n_frames: 0,
            samples_seen: 0,
        })
    }

    /// Returns the active calibration.
    #[must_use]
    pub const fn calibration(&self) -> &MelCalibration {
        self.transform.calibration()
    }

    /// Total 16 kHz samples appended so far.
    #[must_use]
    pub const fn samples_seen(&self) -> usize {
        self.samples_seen
    }

    /// Total finalized STFT frames produced so far.
    #[must_use]
    pub const fn frames_final(&self) -> usize {
        self.n_frames
    }

    /// Total finalized 320 ms chunks produced so far.
    #[must_use]
    pub const fn chunks_final(&self) -> usize {
        self.n_frames / CHUNK_FRAMES
    }

    /// Appends a slice of 16 kHz float32 PCM samples and returns the number of newly finalized
    /// mel frames.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::InvalidArg`] if `samples` contains non-finite values.
    pub fn append(&mut self, samples: &[f32]) -> Result<usize> {
        if samples.iter().any(|v| !v.is_finite()) {
            return Err(FishAudioError::InvalidArg {
                field: "samples",
                reason: "PCM chunk contains NaN or infinite values".to_owned(),
            });
        }
        self.pcm.extend_from_slice(samples);
        self.samples_seen = self
            .samples_seen
            .checked_add(samples.len())
            .ok_or_else(|| FishAudioError::InvalidArg {
                field: "samples_seen",
                reason: "sample counter overflow".to_owned(),
            })?;

        let n_avail = frames_available(self.samples_seen);
        let new_count = n_avail.saturating_sub(self.n_frames);
        if new_count == 0 {
            return Ok(0);
        }

        let lo = self.n_frames * HOP_LENGTH - self.pcm_offset;
        let hi = (n_avail - 1) * HOP_LENGTH + WIN_LENGTH - self.pcm_offset;
        let new_raw = self.transform.compute_raw_log10_frames(&self.pcm[lo..hi])?;
        debug_assert_eq!(new_raw.len(), new_count * N_MELS);
        self.raw_frames.extend_from_slice(&new_raw);
        self.n_frames = n_avail;

        let keep_from = n_avail * HOP_LENGTH - self.pcm_offset;
        if keep_from > 0 {
            self.pcm.drain(..keep_from);
            self.pcm_offset += keep_from;
        }
        Ok(new_count)
    }

    /// Discards raw mel frames strictly older than `keep_from_frame` to bound long-call memory.
    pub fn trim_before(&mut self, keep_from_frame: usize) {
        let clamped = keep_from_frame.min(self.n_frames);
        if clamped > self.frames_offset {
            let drop_frames = clamped - self.frames_offset;
            self.raw_frames.drain(..drop_frames * N_MELS);
            self.frames_offset = clamped;
        }
    }

    /// Returns a normalized `[N_MELS, window_frames]` (mel-major) causal encoder window ending at
    /// chunk `chunk`, left zero-padded before `start_frame`.
    ///
    /// Returns `Ok(None)` if chunk `chunk` does not yet have all 32 frames finalized.
    ///
    /// # Errors
    ///
    /// Returns [`FishAudioError::InvalidArg`] if `start_frame` is out of bounds or already trimmed.
    pub fn history_window(
        &self,
        chunk: usize,
        window_frames: usize,
        start_frame: usize,
    ) -> Result<Option<Vec<f32>>> {
        if start_frame > chunk * CHUNK_FRAMES {
            return Err(FishAudioError::InvalidArg {
                field: "start_frame",
                reason: format!(
                    "start_frame {start_frame} outside [0, {}] for chunk {chunk}",
                    chunk * CHUNK_FRAMES
                ),
            });
        }
        let hi = (chunk + 1) * CHUNK_FRAMES;
        if hi > self.n_frames {
            return Ok(None);
        }
        let lo = hi.saturating_sub(window_frames);
        let first = lo.max(start_frame);
        if first < self.frames_offset {
            return Err(FishAudioError::InvalidArg {
                field: "start_frame",
                reason: format!(
                    "requested frame {first} was already trimmed (frames_offset={})",
                    self.frames_offset
                ),
            });
        }
        let pad_left = window_frames.saturating_sub(hi - first);
        let mut out = vec![0.0_f32; N_MELS * window_frames];
        let cal = self.transform.calibration();
        for abs_t in first..hi {
            let src_idx = (abs_t - self.frames_offset) * N_MELS;
            let dst_t = pad_left + (abs_t - first);
            for m in 0..N_MELS {
                out[m * window_frames + dst_t] =
                    cal.normalize_log10_value(self.raw_frames[src_idx + m]);
            }
        }
        Ok(Some(out))
    }
}

const fn default_sample_rate() -> usize {
    SAMPLE_RATE
}
const fn default_n_fft() -> usize {
    N_FFT
}
const fn default_win_length() -> usize {
    WIN_LENGTH
}
const fn default_hop_length() -> usize {
    HOP_LENGTH
}
const fn default_n_mels() -> usize {
    N_MELS
}
const fn default_f_min() -> f32 {
    F_MIN
}
const fn default_f_max() -> f32 {
    F_MAX
}
const fn default_floor() -> f32 {
    DEFAULT_LOG10_FLOOR
}
const fn default_norm_offset() -> f32 {
    4.0
}
const fn default_norm_scale() -> f32 {
    4.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_match_streaming_and_whole_clip_log_mel_exactly() -> Result<()> {
        // Generate 2.0 seconds of synthetic multi-tone 16 kHz PCM.
        let n_samples = 32_000;
        let pcm: Vec<f32> = (0..n_samples)
            .map(|i| {
                let t = (i as f32) / (SAMPLE_RATE as f32);
                0.4 * (2.0 * PI * 440.0 * t).sin() + 0.25 * (2.0 * PI * 1320.0 * t).cos()
            })
            .collect();

        let cal = MelCalibration::default();
        let whole = LogMelSpectrogram::new(cal.clone())?;
        let (whole_mel, whole_frames) = whole.forward_mel_major(&pcm)?;

        let mut stream = StreamingLogMel::new(cal)?;
        // Feed in irregular slice sizes (simulating 20 ms / 17 ms network packets).
        let mut cursor = 0;
        let step_sizes = [320, 271, 513, 1024, 199, 640];
        let mut si = 0;
        while cursor < pcm.len() {
            let take = step_sizes[si % step_sizes.len()].min(pcm.len() - cursor);
            stream.append(&pcm[cursor..cursor + take])?;
            cursor += take;
            si += 1;
        }
        assert_eq!(stream.frames_final(), whole_frames);

        // Compare chunk 5 (frames 0..192 inside 300-frame left-padded window).
        let win = stream
            .history_window(5, 300, 0)?
            .ok_or_else(|| FishAudioError::InvalidArg {
                field: "chunk",
                reason: "expected chunk 5 to be finalized".to_owned(),
            })?;
        let valid_frames = 6 * CHUNK_FRAMES; // 192
        let pad_left = 300 - valid_frames; // 108
        for m in 0..N_MELS {
            for t in 0..pad_left {
                assert_eq!(win[m * 300 + t], 0.0);
            }
            for t in 0..valid_frames {
                let s_val = win[m * 300 + pad_left + t];
                let w_val = whole_mel[m * whole_frames + t];
                assert!(
                    (s_val - w_val).abs() < 1e-6,
                    "mismatch at mel={m} t={t}: stream={s_val} whole={w_val}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_should_compute_exact_chunk_sample_boundaries() {
        assert_eq!(chunk_available_at_samples(0), 5360);
        assert_eq!(chunk_available_at_samples(1), 10480);
        assert_eq!(frames_available(399), 0);
        assert_eq!(frames_available(400), 1);
        assert_eq!(frames_available(5360), 32);
    }

    #[test]
    fn test_should_reject_non_finite_pcm() -> Result<()> {
        let mut stream = StreamingLogMel::new(MelCalibration::default())?;
        let err = stream.append(&[0.0, f32::NAN, 0.0]);
        assert!(matches!(
            err,
            Err(FishAudioError::InvalidArg {
                field: "samples",
                ..
            })
        ));
        Ok(())
    }
}
