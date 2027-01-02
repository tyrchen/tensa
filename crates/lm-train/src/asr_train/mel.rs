//! Exact Whisper / `Qwen3-ASR` (`WhisperFeatureExtractor`) Log-Mel spectrogram extractor.
//!
//! Matches HuggingFace `WhisperFeatureExtractor` and `Qwen3-ASR` production inference bit-for-bit:
//! - Sample rate `16_000 Hz`, `n_fft = 400`, `hop_length = 160`
//! - Periodic Hann window `0.5 * (1 - cos(2*pi*i / n_fft))`
//! - Center reflect padding (`pad = n_fft / 2 = 200`), dropping trailing extra frame so `T_mel =
//!   samples.len() / 160` (at least `1` frame for tiny clips)
//! - Slaney-scaled area-normalized Mel filterbank (`0..8000 Hz`, `norm = "slaney"`)
//! - Power spectrum `|STFT|^2`, `log10(max(mel, 1e-10))`, dynamic-range clamp `[max - 8.0, max]`,
//!   and Whisper normalization `(log_spec + 4.0) / 4.0`.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    f64::consts::PI,
    fmt,
    sync::{Arc, Mutex, OnceLock},
};

use realfft::{RealFftPlanner, RealToComplex};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::map_t;
use crate::error::{LmTrainError, Result};

/// Whisper / `Qwen3-ASR` audio sample rate in Hz.
pub const WHISPER_SAMPLE_RATE: usize = 16_000;
/// Whisper / `Qwen3-ASR` STFT FFT size.
pub const WHISPER_N_FFT: usize = 400;
/// Whisper / `Qwen3-ASR` STFT hop length (`10 ms` at `16 kHz`).
pub const WHISPER_HOP_LENGTH: usize = 160;

/// Reusable CPU Whisper / `Qwen3-ASR` Log-Mel feature extractor (`sr=16000, n_fft=400, hop=160`).
pub struct WhisperMelExtractor {
    n_mels: usize,
    window: Vec<f32>,
    mel_filters: Vec<f32>, // Row-major [n_mels, n_fft / 2 + 1]
    fft: Arc<dyn RealToComplex<f32>>,
}

impl fmt::Debug for WhisperMelExtractor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WhisperMelExtractor")
            .field("sample_rate", &WHISPER_SAMPLE_RATE)
            .field("n_fft", &WHISPER_N_FFT)
            .field("hop_length", &WHISPER_HOP_LENGTH)
            .field("n_mels", &self.n_mels)
            .finish_non_exhaustive()
    }
}

impl WhisperMelExtractor {
    /// Constructs a Slaney-normalized Whisper Log-Mel extractor for `n_mels` bins.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `n_mels == 0`.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn new(n_mels: usize) -> Result<Self> {
        if n_mels == 0 {
            return Err(LmTrainError::InvalidInput(
                "WhisperMelExtractor requires n_mels >= 1".to_owned(),
            ));
        }
        let n_freqs = WHISPER_N_FFT / 2 + 1;
        let window: Vec<f32> = (0..WHISPER_N_FFT)
            .map(|i| (0.5 * (1.0 - (2.0 * PI * (i as f64) / (WHISPER_N_FFT as f64)).cos())) as f32)
            .collect();
        let mel_filters = build_slaney_mel_filterbank(
            n_freqs,
            n_mels,
            0.0,
            (WHISPER_SAMPLE_RATE as f64) * 0.5,
            WHISPER_SAMPLE_RATE as f64,
        );
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(WHISPER_N_FFT);
        Ok(Self {
            n_mels,
            window,
            mel_filters,
            fft,
        })
    }

    /// Extracts `[n_mels, T_mel]` row-major Whisper log-mel features (with `T_mel =
    /// (pcm_16k.len() / 160).max(1)`) on CPU.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `pcm_16k` is empty or contains non-finite values.
    pub fn extract_f32(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if pcm_16k.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "extract_whisper_mel_f32 requires non-empty 16 kHz audio".to_owned(),
            ));
        }
        if !pcm_16k.iter().all(|v| v.is_finite()) {
            return Err(LmTrainError::InvalidInput(
                "extract_whisper_mel_f32 encountered NaN or Inf sample".to_owned(),
            ));
        }

        let pad = WHISPER_N_FFT / 2;
        let n_frames = (pcm_16k.len() / WHISPER_HOP_LENGTH).max(1);
        let needed_padded =
            ((n_frames - 1) * WHISPER_HOP_LENGTH + WHISPER_N_FFT).max(pcm_16k.len() + 2 * pad);
        let mut padded = vec![0.0_f32; needed_padded];
        for (dst_idx, dst) in padded.iter_mut().enumerate() {
            let src_rel = (dst_idx as isize) - (pad as isize);
            *dst = if pcm_16k.len() == 1 {
                if src_rel == 0 { pcm_16k[0] } else { 0.0 }
            } else {
                pcm_16k[reflect_index(src_rel, pcm_16k.len())]
            };
        }

        let n_freqs = WHISPER_N_FFT / 2 + 1;
        let mut power = vec![0.0_f32; n_frames * n_freqs];
        let mut frame_in = vec![0.0_f32; WHISPER_N_FFT];
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();

        for f in 0..n_frames {
            let start = f * WHISPER_HOP_LENGTH;
            for i in 0..WHISPER_N_FFT {
                frame_in[i] = padded[start + i] * self.window[i];
            }
            self.fft
                .process_with_scratch(&mut frame_in, &mut spectrum, &mut scratch)
                .map_err(|e| LmTrainError::Config(format!("Whisper STFT FFT failed: {e}")))?;
            let p_off = f * n_freqs;
            for (k, c) in spectrum.iter().enumerate() {
                power[p_off + k] = c.re * c.re + c.im * c.im;
            }
        }

        let mut mel = vec![0.0_f32; self.n_mels * n_frames];
        let mut max_val = f32::NEG_INFINITY;
        for m in 0..self.n_mels {
            let f_off = m * n_freqs;
            let m_off = m * n_frames;
            let filt = &self.mel_filters[f_off..f_off + n_freqs];
            for f in 0..n_frames {
                let p_slice = &power[f * n_freqs..(f + 1) * n_freqs];
                let mut acc = 0.0_f32;
                for (w, p) in filt.iter().zip(p_slice) {
                    acc += w * p;
                }
                let lv = acc.max(1e-10_f32).log10();
                mel[m_off + f] = lv;
                if lv > max_val {
                    max_val = lv;
                }
            }
        }

        let floor = max_val - 8.0_f32;
        for v in &mut mel {
            *v = (v.max(floor) + 4.0_f32) * 0.25_f32;
        }
        Ok((mel, n_frames))
    }
}

/// Reflect-mode index folding matching `numpy.pad(..., mode="reflect")` / `torch.stft(...,
/// center=True, pad_mode="reflect")` for any `len >= 2`.
fn reflect_index(mut idx: isize, len: usize) -> usize {
    let max_idx = (len - 1) as isize;
    while idx < 0 || idx > max_idx {
        if idx < 0 {
            idx = -idx;
        }
        if idx > max_idx {
            idx = 2 * max_idx - idx;
        }
    }
    idx as usize
}

/// Builds a Slaney-scaled, area-normalized triangular Mel filterbank `[n_mels, n_freqs]` matching
/// `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney")` and
/// `librosa.filters.mel(..., htk=False, norm="slaney")`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(crate) fn build_slaney_mel_filterbank(
    n_freqs: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
    sample_rate: f64,
) -> Vec<f32> {
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp; // 15.0
        let logstep = (6.4_f64).ln() / 27.0;
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp; // 15.0
        let logstep = (6.4_f64).ln() / 27.0;
        if m >= min_log_mel {
            min_log_hz * ((m - min_log_mel) * logstep).exp()
        } else {
            m * f_sp
        }
    };

    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let pts: Vec<f64> = (0..=n_mels + 1)
        .map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let fft_freqs: Vec<f64> = (0..n_freqs)
        .map(|k| (sample_rate * 0.5) * (k as f64) / ((n_freqs.saturating_sub(1)).max(1) as f64))
        .collect();

    let mut bank = vec![0.0_f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (f_l, f_c, f_r) = (pts[m], pts[m + 1], pts[m + 2]);
        let enorm = 2.0 / (f_r - f_l).max(1e-12);
        let row = &mut bank[m * n_freqs..(m + 1) * n_freqs];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_l) / (f_c - f_l).max(1e-12);
            let upper = (f_r - f) / (f_r - f_c).max(1e-12);
            let w = lower.min(upper).max(0.0);
            row[k] = (w * enorm) as f32;
        }
    }
    bank
}

fn cached_extractor(num_mel_bins: usize) -> Result<Arc<WhisperMelExtractor>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<WhisperMelExtractor>>>> = OnceLock::new();
    let map_mutex = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ext) = guard.get(&num_mel_bins) {
        return Ok(Arc::clone(ext));
    }
    let ext = Arc::new(WhisperMelExtractor::new(num_mel_bins)?);
    guard.insert(num_mel_bins, Arc::clone(&ext));
    Ok(ext)
}

/// Extracts `[num_mel_bins, T_mel]` row-major Whisper / `Qwen3-ASR` log-Mel features on CPU
/// (`sr=16000, n_fft=400, hop=160, Slaney filterbank, log10 dynamic-range clamp, (x + 4) / 4`).
///
/// # Errors
/// Propagates validation or FFT errors.
pub fn extract_whisper_mel_f32(pcm_16k: &[f32], num_mel_bins: usize) -> Result<(Vec<f32>, usize)> {
    cached_extractor(num_mel_bins)?.extract_f32(pcm_16k)
}

/// Converts a 16 kHz mono waveform into a `[1, 1, num_mel_bins, T_mel]` Whisper / `Qwen3-ASR`
/// log-Mel spectrogram tensor suitable for [`crate::multimodal::AuTAudioTower::encode`].
///
/// # Errors
/// Propagates validation, FFT, or device upload errors.
pub fn extract_asr_mel_tensor<B: PrimBackend>(
    dev: &Device<B>,
    pcm_16k: &[f32],
    num_mel_bins: usize,
) -> Result<Tensor<B>> {
    let (mel_data, n_frames) = extract_whisper_mel_f32(pcm_16k, num_mel_bins)?;
    Tensor::from_slice_f32(dev, &mel_data, [1, 1, num_mel_bins, n_frames]).map_err(map_t)
}
