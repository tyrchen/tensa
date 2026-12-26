//! Pure-Rust audio quality & spectral buzz verification (`realfft` + `rubato` + `hound`).
//!
//! Provides deterministic, zero-Python acoustic diagnostics calibrated against human listening
//! anchors: Welch PSD spectral centroid, 4-band energy distribution, 1.2–12 kHz narrowband
//! metallic-spike excess above local median floor, 80 Hz periodic buzz envelope modulation,
//! 80-bin Log-Mel frequency/time harmonic sharpness (`df_sharp` / `dt_sharp`), and hard PASS/FAIL
//! verification gates.
#![forbid(unsafe_code)]

use std::{f32::consts::PI, path::Path};

use realfft::RealFftPlanner;
use rubato::{Fft, FixedSync, Resampler, audioadapter_buffers::direct::InterleavedSlice};
use serde::{Deserialize, Serialize};

use crate::{
    error::{AudioTrainError, Result},
    spectral::{hann_window, make_mel_fb},
};

/// Loads a mono FP32 waveform and its sample rate from a WAV file (`16/24/32-bit PCM` or `f32`).
///
/// # Errors
/// Returns an error if the file cannot be opened or decoded.
pub fn load_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).map_err(|e| {
        AudioTrainError::Io(std::io::Error::other(format!("{}: {e}", path.display())))
    })?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<f32>, _>>()
            .map_err(|e| {
                AudioTrainError::Io(std::io::Error::other(format!(
                    "{}: failed to decode f32 WAV sample: {e}",
                    path.display()
                )))
            })?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|res| res.map(|s| s as f32 * scale))
                .collect::<std::result::Result<Vec<f32>, _>>()
                .map_err(|e| {
                    AudioTrainError::Io(std::io::Error::other(format!(
                        "{}: failed to decode PCM WAV sample: {e}",
                        path.display()
                    )))
                })?
        }
    };
    let mono = if ch == 1 {
        raw
    } else {
        raw.chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / ch as f32)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

/// High-quality FFT resampling of a mono waveform to 16 kHz (matching UTMOS22 / CAM++ /
/// Cohere-ASR).
///
/// # Errors
/// Returns an error if `src_sr == 0` or the resampler fails.
pub fn resample_to_16k(samples: &[f32], src_sr: u32) -> Result<Vec<f32>> {
    if src_sr == 0 {
        return Err(AudioTrainError::InvalidArg(
            "sample rate must be > 0".into(),
        ));
    }
    if src_sr == 16_000 || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let chunk_size = 1024.min(samples.len().max(64));
    let mut resampler = Fft::<f32>::new(src_sr as usize, 16_000, chunk_size, 1, FixedSync::Input)
        .map_err(|e| AudioTrainError::InvalidArg(format!("rubato init: {e}")))?;
    let input_adapter = InterleavedSlice::new(samples, 1, samples.len())
        .map_err(|e| AudioTrainError::InvalidArg(format!("rubato input: {e}")))?;
    let out_buf = resampler
        .process_all(&input_adapter, samples.len(), None)
        .map_err(|e| AudioTrainError::InvalidArg(format!("rubato process: {e}")))?;
    Ok(out_buf.take_data())
}

/// Pure-Rust DSP & spectral buzz metrics for a single audio clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpectralAudit {
    /// Audio duration in seconds.
    pub dur_s: f32,
    /// Root-mean-square amplitude.
    pub rms: f32,
    /// Peak absolute amplitude.
    pub peak: f32,
    /// Welch PSD spectral centroid in Hz.
    pub cent_hz: f32,
    /// Energy ratios in `[0..1k, 1..4k, 4..8k, 8..12k] Hz`.
    pub bands: [f32; 4],
    /// Maximum narrowband spectral spike (dB) above local median floor in `1.2..11.8 kHz`.
    pub max_spike_db: f32,
    /// Frequency (Hz) where `max_spike_db` occurred.
    pub spike_hz: f32,
    /// 80 Hz envelope modulation excess (dB) vs `50..70 / 90..120 Hz` background.
    pub env80_db: f32,
    /// Mean `|Δ_f log_mel|` harmonic sharpness (catches whisper/L1 over-smoothing).
    pub df_sharp: f32,
    /// Mean `|Δ_t log_mel|` temporal sharpness.
    pub dt_sharp: f32,
}

fn welch_psd(signal: &[f32], sr: u32, nperseg: usize) -> (Vec<f32>, Vec<f64>) {
    let n = nperseg.min(signal.len()).next_power_of_two()
        / if nperseg.min(signal.len()).is_power_of_two() {
            1
        } else {
            2
        };
    let n = n.max(256).min(signal.len());
    let hop = (n / 2).max(1);
    let n_bins = n / 2 + 1;
    let win = hann_window(n);
    let win_norm: f64 = win
        .iter()
        .map(|&w| (w as f64) * (w as f64))
        .sum::<f64>()
        .max(1e-12);

    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let mut input = vec![0.0f32; n];
    let mut spec = fft.make_output_vec();
    let mut psd = vec![0.0f64; n_bins];
    let mut count = 0usize;

    let mut pos = 0usize;
    while pos + n <= signal.len() {
        let seg = &signal[pos..pos + n];
        let mean: f32 = seg.iter().sum::<f32>() / n as f32;
        for i in 0..n {
            input[i] = (seg[i] - mean) * win[i];
        }
        if fft.process(&mut input, &mut spec).is_ok() {
            for (k, c) in spec.iter().enumerate() {
                let mag2 = (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
                let scale = if k == 0 || k + 1 == n_bins { 1.0 } else { 2.0 };
                psd[k] += scale * mag2 / (win_norm * sr as f64);
            }
            count += 1;
        }
        pos += hop;
    }
    if count > 0 {
        for v in &mut psd {
            *v = (*v / count as f64).max(1e-18);
        }
    }
    let freqs: Vec<f32> = (0..n_bins)
        .map(|k| k as f32 * sr as f32 / n as f32)
        .collect();
    (freqs, psd)
}

fn median_slice(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m == 0 {
        0.0
    } else if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

/// Computes deterministic DSP spectral buzz, energy balance, and Mel harmonic sharpness metrics.
#[must_use]
pub fn spectral_audit(samples: &[f32], sr: u32) -> SpectralAudit {
    let dur_s = if sr > 0 {
        samples.len() as f32 / sr as f32
    } else {
        0.0
    };
    if samples.len() < 1024 || sr == 0 {
        return SpectralAudit {
            dur_s,
            rms: 0.0,
            peak: 0.0,
            cent_hz: 0.0,
            bands: [0.0; 4],
            max_spike_db: 0.0,
            spike_hz: 0.0,
            env80_db: -99.0,
            df_sharp: 0.0,
            dt_sharp: 0.0,
        };
    }
    let rms = (samples
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt() as f32;
    let peak = samples.iter().fold(0.0f32, |m, &x| m.max(x.abs()));

    // 1. Welch PSD for centroid, 4 bands, and narrowband metallic spike detection
    let (freqs, psd) = welch_psd(samples, sr, 4096);
    let tot: f64 = psd.iter().sum::<f64>().max(1e-18);
    let cent_hz = (freqs
        .iter()
        .zip(&psd)
        .map(|(&f, &p)| f as f64 * p)
        .sum::<f64>()
        / tot) as f32;
    let mut bands = [0.0f64; 4];
    for (&f, &p) in freqs.iter().zip(&psd) {
        if f < 1000.0 {
            bands[0] += p;
        } else if f < 4000.0 {
            bands[1] += p;
        } else if f < 8000.0 {
            bands[2] += p;
        } else if f <= 12_000.0 {
            bands[3] += p;
        }
    }
    let bands = [
        (bands[0] / tot) as f32,
        (bands[1] / tot) as f32,
        (bands[2] / tot) as f32,
        (bands[3] / tot) as f32,
    ];

    let f_hi = 11_800.0f32.min(sr as f32 * 0.5 - 200.0);
    let hi_bins: Vec<(f32, f64)> = freqs
        .iter()
        .zip(&psd)
        .filter(|&(&f, _)| f >= 1200.0 && f <= f_hi)
        .map(|(&f, &p)| (f, 10.0 * p.log10()))
        .collect();
    let win_r = 15usize;
    let mut max_spike_db = 0.0f32;
    let mut spike_hz = 0.0f32;
    if !hi_bins.is_empty() {
        let mut scratch = Vec::with_capacity(2 * win_r + 1);
        for i in 0..hi_bins.len() {
            scratch.clear();
            for off in -(win_r as isize)..=(win_r as isize) {
                let j = (i as isize + off).clamp(0, hi_bins.len() as isize - 1) as usize;
                scratch.push(hi_bins[j].1);
            }
            let exc = (hi_bins[i].1 - median_slice(&mut scratch)) as f32;
            if exc > max_spike_db {
                max_spike_db = exc;
                spike_hz = hi_bins[i].0;
            }
        }
    }

    // 2. 80 Hz envelope modulation excess (catches periodic pulse buzz)
    let env: Vec<f32> = samples.iter().map(|&x| x.abs()).collect();
    let (ef, ep) = welch_psd(&env, sr, 4096);
    let mut m80_max = f64::NEG_INFINITY;
    let mut bg = Vec::new();
    for (&f, &p) in ef.iter().zip(&ep) {
        let db = 10.0 * p.log10();
        if (75.0..=85.0).contains(&f) {
            m80_max = m80_max.max(db);
        } else if (50.0..70.0).contains(&f) || (90.0..=120.0).contains(&f) {
            bg.push(db);
        }
    }
    let env80_db = if m80_max.is_finite() && !bg.is_empty() {
        (m80_max - median_slice(&mut bg)) as f32
    } else {
        -99.0
    };

    // 3. 80-bin Log-Mel frequency/time harmonic sharpness (df_sharp / dt_sharp)
    let n_fft = 1024usize;
    let hop = 256usize;
    let n_mel = 80usize;
    let n_freq = n_fft / 2 + 1;
    let fb = make_mel_fb(
        n_fft,
        n_mel,
        sr as usize,
        40.0,
        (sr as f32 * 0.5).min(12_000.0),
    );
    let win = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n_fft as f32).cos())
        .collect::<Vec<_>>();
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut frame = vec![0.0f32; n_fft];
    let mut spec = fft.make_output_vec();
    let n_frames = (samples.len().saturating_sub(n_fft)) / hop + 1;
    let mut mels = Vec::with_capacity(n_frames * n_mel);
    for t in 0..n_frames {
        let s = t * hop;
        for i in 0..n_fft {
            frame[i] = samples[s + i] * win[i];
        }
        if fft.process(&mut frame, &mut spec).is_ok() {
            let mags: Vec<f32> = spec
                .iter()
                .map(|c| (c.re * c.re + c.im * c.im).sqrt())
                .collect();
            for m in 0..n_mel {
                let mut acc = 0.0f32;
                let row = &fb[m * n_freq..(m + 1) * n_freq];
                for k in 0..n_freq {
                    acc += row[k] * mags[k];
                }
                mels.push(acc.max(1e-5).ln());
            }
        }
    }
    let t_cnt = mels.len() / n_mel;
    let mut df_sum = 0.0f64;
    let mut df_n = 0usize;
    let mut dt_sum = 0.0f64;
    let mut dt_n = 0usize;
    for t in 0..t_cnt {
        for m in 0..n_mel - 1 {
            df_sum += (mels[t * n_mel + m + 1] - mels[t * n_mel + m]).abs() as f64;
            df_n += 1;
        }
        if t + 1 < t_cnt {
            for m in 0..n_mel {
                dt_sum += (mels[(t + 1) * n_mel + m] - mels[t * n_mel + m]).abs() as f64;
                dt_n += 1;
            }
        }
    }
    let df_sharp = if df_n > 0 {
        (df_sum / df_n as f64) as f32
    } else {
        0.0
    };
    let dt_sharp = if dt_n > 0 {
        (dt_sum / dt_n as f64) as f32
    } else {
        0.0
    };

    SpectralAudit {
        dur_s,
        rms,
        peak,
        cent_hz,
        bands,
        max_spike_db,
        spike_hz,
        env80_db,
        df_sharp,
        dt_sharp,
    }
}

/// Pure-Rust prosody & native-naturalness metrics computed via YIN F0 + normalized-RMS VAD.
///
/// Catches robotic/foreign-accented prosody that ASR and English-trained MOS models miss:
/// exaggerated pitch swings (`f0_iqr_hz`, `f0_range_st`), wrong speaker pitch register
/// (`f0_med_hz`), choppy intra-sentence pauses (`inner_sil_ratio`, `inner_pauses`), and
/// unnatural speaking rate (`speech_rate_cps`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProsodyAudit {
    /// Active speech span duration in seconds (leading & trailing silence trimmed).
    pub active_dur_s: f32,
    /// Fraction of frames inside the active speech span below the 8%-of-P95 RMS silence floor.
    pub inner_sil_ratio: f32,
    /// Count of intra-sentence silence runs lasting at least 80 ms (5 frames @ 16 ms).
    pub inner_pauses: u32,
    /// Median voiced fundamental frequency (Hz).
    pub f0_med_hz: f32,
    /// Voiced F0 interquartile range `P75 - P25` (Hz).
    pub f0_iqr_hz: f32,
    /// Voiced F0 `P90 - P10` span in semitones (`12 * log2(f0 / 100)`).
    pub f0_range_st: f32,
    /// Effective speaking rate in characters per active second (when text is provided).
    pub speech_rate_cps: Option<f32>,
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Pure-Rust YIN pitch estimation for a single 16 kHz frame (`frame_len = 1024`, lags `[50..250]`
/// covering `64..320 Hz`), returning `Some(f0_hz)` if periodic with CMNDF dip `< 0.20`.
fn yin_frame_16k(frame: &[f32]) -> Option<f32> {
    let half = frame.len() / 2; // 512
    let min_tau = 50usize; // 16000 / 50 = 320 Hz
    let max_tau = 250usize.min(half.saturating_sub(1)); // 16000 / 250 = 64 Hz
    let mut diff = vec![0.0f32; max_tau + 1];
    for tau in 1..=max_tau {
        let mut s = 0.0f32;
        for i in 0..half {
            let d = frame[i] - frame[i + tau];
            s += d * d;
        }
        diff[tau] = s;
    }
    let mut cmndf = vec![1.0f32; max_tau + 1];
    let mut run_sum = 0.0f32;
    for tau in 1..=max_tau {
        run_sum += diff[tau];
        cmndf[tau] = if run_sum > 1e-12 {
            diff[tau] * (tau as f32) / run_sum
        } else {
            1.0
        };
    }
    let thresh = 0.20f32;
    let mut best_tau: Option<usize> = None;
    let mut t = min_tau;
    while t <= max_tau {
        if cmndf[t] < thresh {
            while t < max_tau && cmndf[t + 1] < cmndf[t] {
                t += 1;
            }
            best_tau = Some(t);
            break;
        }
        t += 1;
    }
    let tau = best_tau.or_else(|| {
        let (idx, &val) = cmndf[min_tau..=max_tau]
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))?;
        (val < 0.35).then_some(min_tau + idx)
    })?;
    // Parabolic interpolation around `tau` (vertex of parabola through (-1, s0), (0, s1), (+1, s2))
    let refined = if tau > min_tau && tau < max_tau {
        let s0 = cmndf[tau - 1];
        let s1 = cmndf[tau];
        let s2 = cmndf[tau + 1];
        let denom = 2.0 * (s0 - 2.0 * s1 + s2);
        if denom.abs() > 1e-12 {
            tau as f32 + (s0 - s2) / denom
        } else {
            tau as f32
        }
    } else {
        tau as f32
    };
    (refined > 1.0).then_some(16_000.0 / refined)
}

/// Computes pure-Rust YIN F0 prosody, intra-sentence silence/pause, and speaking-rate audit on 16
/// kHz audio.
#[must_use]
pub fn prosody_audit_16k(wav_16k: &[f32], text_chars: Option<usize>) -> ProsodyAudit {
    let frame_len = 1024usize;
    let hop = 256usize; // 16 ms @ 16 kHz
    if wav_16k.len() < frame_len {
        return ProsodyAudit {
            active_dur_s: wav_16k.len() as f32 / 16_000.0,
            inner_sil_ratio: 1.0,
            inner_pauses: 0,
            f0_med_hz: 0.0,
            f0_iqr_hz: 0.0,
            f0_range_st: 0.0,
            speech_rate_cps: None,
        };
    }
    let n_frames = (wav_16k.len() - frame_len) / hop + 1;
    let mut rms = Vec::with_capacity(n_frames);
    let mut f0s = Vec::with_capacity(n_frames);
    for fi in 0..n_frames {
        let sl = &wav_16k[fi * hop..fi * hop + frame_len];
        let r = (sl.iter().map(|&x| x * x).sum::<f32>() / frame_len as f32).sqrt();
        rms.push(r);
        f0s.push(yin_frame_16k(sl));
    }
    let mut rms_sorted = rms.clone();
    rms_sorted.sort_by(f32::total_cmp);
    let p95 = percentile_sorted(&rms_sorted, 0.95).max(1e-7);
    let sil_mask: Vec<bool> = rms.iter().map(|&r| (r / p95) < 0.08).collect();

    let first_act = sil_mask.iter().position(|&s| !s);
    let last_act = sil_mask.iter().rposition(|&s| !s);
    let (active_dur_s, inner_sil_ratio, inner_pauses) = match (first_act, last_act) {
        (Some(a), Some(b)) if b > a + 2 => {
            let inner = &sil_mask[a..=b];
            let dur = (inner.len() * hop) as f32 / 16_000.0;
            let sil_cnt = inner.iter().filter(|&&s| s).count();
            let mut runs = 0u32;
            let mut cur = 0usize;
            for &is_sil in inner {
                if is_sil {
                    cur += 1;
                } else {
                    if cur >= 5 {
                        runs += 1;
                    }
                    cur = 0;
                }
            }
            (dur, sil_cnt as f32 / inner.len() as f32, runs)
        }
        _ => (wav_16k.len() as f32 / 16_000.0, 1.0, 0),
    };

    let mut voiced_f0: Vec<f32> = sil_mask
        .iter()
        .zip(&f0s)
        .filter_map(|(&is_sil, &f0)| (!is_sil).then_some(f0).flatten())
        .filter(|&f| (65.0..=300.0).contains(&f))
        .collect();
    voiced_f0.sort_by(f32::total_cmp);
    let (f0_med_hz, f0_iqr_hz, f0_range_st) = if voiced_f0.len() >= 6 {
        let med = percentile_sorted(&voiced_f0, 0.50);
        let iqr = percentile_sorted(&voiced_f0, 0.75) - percentile_sorted(&voiced_f0, 0.25);
        let p10 = percentile_sorted(&voiced_f0, 0.10).max(1.0);
        let p90 = percentile_sorted(&voiced_f0, 0.90).max(1.0);
        let range_st = 12.0 * (p90 / p10).log2();
        (med, iqr, range_st)
    } else {
        (0.0, 0.0, 0.0)
    };

    let speech_rate_cps = text_chars
        .filter(|&c| c > 0 && active_dur_s > 0.2)
        .map(|c| c as f32 / active_dur_s);

    ProsodyAudit {
        active_dur_s,
        inner_sil_ratio,
        inner_pauses,
        f0_med_hz,
        f0_iqr_hz,
        f0_range_st,
        speech_rate_cps,
    }
}

/// Hard verification gate thresholds calibrated against human listening anchors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioVerifyGates {
    /// Minimum required mean UTMOS22 score across all clips.
    pub utmos_mean_min: f32,
    /// Minimum allowed UTMOS22 score on any single clip.
    pub utmos_min_floor: f32,
    /// Minimum required mean speaker cosine similarity (CAM++).
    pub speaker_sim_mean_min: f32,
    /// Minimum allowed speaker cosine similarity on any single clip.
    pub speaker_sim_min_floor: f32,
    /// Minimum required mean ABX impostor margin `S(target) - max(S(impostor))` (catches SV
    /// spoofing).
    pub abx_margin_mean_min: f32,
    /// Optional reference speaker median F0 (Hz) for register deviation gating.
    pub ref_f0_med_hz: Option<f32>,
    /// Maximum allowed absolute median F0 deviation from `ref_f0_med_hz` (Hz).
    pub f0_med_max_diff_hz: f32,
    /// Maximum allowed mean voiced F0 IQR (Hz) (catches exaggerated roller-coaster foreign
    /// cadence).
    pub f0_iqr_max_hz: f32,
    /// Maximum allowed mean intra-sentence silence ratio (`0.0..=1.0`, catches choppy word-by-word
    /// pacing).
    pub inner_sil_max: f32,
    /// Maximum allowed mean intra-sentence pause count (`>= 80 ms` runs).
    pub inner_pauses_max: f32,
    /// Maximum allowed mean normalized ASR character error rate (`0.0..=1.0`).
    pub asr_cer_mean_max: f32,
    /// Maximum allowed mean high-frequency narrowband spike excess (dB).
    pub spike_db_mean_max: f32,
    /// Minimum required mean Mel harmonic sharpness `df_sharp`.
    pub df_sharp_mean_min: f32,
}

impl Default for AudioVerifyGates {
    fn default() -> Self {
        Self {
            utmos_mean_min: 3.25,
            utmos_min_floor: 2.85,
            speaker_sim_mean_min: 0.62,
            speaker_sim_min_floor: 0.48,
            abx_margin_mean_min: 0.38,
            ref_f0_med_hz: None,
            f0_med_max_diff_hz: 8.0,
            f0_iqr_max_hz: 45.0,
            inner_sil_max: 0.16,
            inner_pauses_max: 2.3,
            asr_cer_mean_max: 0.075,
            spike_db_mean_max: 8.2,
            df_sharp_mean_min: 0.34,
        }
    }
}

/// Per-clip objective verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipVerifyReport {
    /// Clip file stem or identifier.
    pub name: String,
    /// Pure-Rust DSP & spectral buzz metrics.
    pub spectral: SpectralAudit,
    /// Pure-Rust YIN F0 & VAD prosody metrics.
    pub prosody: ProsodyAudit,
    /// Native GPU UTMOS22 MOS score (`1.0..=5.0`), if enabled.
    pub utmos: Option<f32>,
    /// Native GPU CAM++ speaker cosine similarity against reference voice, if enabled.
    pub speaker_sim: Option<f32>,
    /// Maximum CAM++ similarity against impostor voice(s), if `--impostor-dir` is given.
    pub impostor_sim: Option<f32>,
    /// Anti-spoofing ABX margin `speaker_sim - impostor_sim`.
    pub abx_margin: Option<f32>,
    /// Active duration ratio against same-clip gold native reference, if `--gold-dir` is given.
    pub gold_dur_ratio: Option<f32>,
    /// Native GPU Cohere-ASR transcript, if enabled.
    pub asr_text: Option<String>,
    /// Normalized CER against reference text manifest, if provided.
    pub asr_cer: Option<f32>,
}

/// Aggregate directory verification report with deterministic PASS/FAIL verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirVerifyReport {
    /// Directory or experiment label.
    pub label: String,
    /// Per-clip verification details.
    pub clips: Vec<ClipVerifyReport>,
    /// Mean UTMOS22 score across evaluated clips.
    pub utmos_mean: Option<f32>,
    /// Minimum UTMOS22 score across evaluated clips.
    pub utmos_min: Option<f32>,
    /// Mean CAM++ speaker cosine similarity.
    pub speaker_sim_mean: Option<f32>,
    /// Minimum CAM++ speaker cosine similarity.
    pub speaker_sim_min: Option<f32>,
    /// Mean ABX impostor margin `S(target) - max(S(impostor))`.
    pub abx_margin_mean: Option<f32>,
    /// Mean voiced F0 median (Hz).
    pub f0_med_mean: f32,
    /// Mean voiced F0 IQR (Hz).
    pub f0_iqr_mean: f32,
    /// Mean intra-sentence silence ratio (`0.0..=1.0`).
    pub inner_sil_mean: f32,
    /// Mean intra-sentence pause count (`>= 80 ms`).
    pub inner_pauses_mean: f32,
    /// Mean effective speaking rate (chars/s), if text manifest provided.
    pub speech_rate_mean: Option<f32>,
    /// Mean active duration ratio against gold native reference, if provided.
    pub gold_dur_ratio_mean: Option<f32>,
    /// Mean normalized ASR CER.
    pub asr_cer_mean: Option<f32>,
    /// Mean narrowband high-frequency spike excess (dB).
    pub spike_db_mean: f32,
    /// Mean Mel harmonic sharpness `df_sharp`.
    pub df_sharp_mean: f32,
    /// List of failed gate descriptions (empty iff `passed == true`).
    pub failed_gates: Vec<String>,
    /// Overall hard gate pass/fail verdict.
    pub passed: bool,
}

impl DirVerifyReport {
    /// Evaluates hard gates against collected clip metrics.
    #[must_use]
    pub fn evaluate(
        label: impl Into<String>,
        clips: Vec<ClipVerifyReport>,
        gates: &AudioVerifyGates,
    ) -> Self {
        let n = clips.len().max(1) as f32;
        let spike_db_mean = clips.iter().map(|c| c.spectral.max_spike_db).sum::<f32>() / n;
        let df_sharp_mean = clips.iter().map(|c| c.spectral.df_sharp).sum::<f32>() / n;

        let f0_vals: Vec<f32> = clips
            .iter()
            .map(|c| c.prosody.f0_med_hz)
            .filter(|&v| v > 1.0)
            .collect();
        let f0_med_mean = if f0_vals.is_empty() {
            0.0
        } else {
            f0_vals.iter().sum::<f32>() / f0_vals.len() as f32
        };
        let iqr_vals: Vec<f32> = clips
            .iter()
            .map(|c| c.prosody.f0_iqr_hz)
            .filter(|&v| v > 0.0)
            .collect();
        let f0_iqr_mean = if iqr_vals.is_empty() {
            0.0
        } else {
            iqr_vals.iter().sum::<f32>() / iqr_vals.len() as f32
        };
        let inner_sil_mean = clips.iter().map(|c| c.prosody.inner_sil_ratio).sum::<f32>() / n;
        let inner_pauses_mean = clips
            .iter()
            .map(|c| c.prosody.inner_pauses as f32)
            .sum::<f32>()
            / n;

        let rate_vals: Vec<f32> = clips
            .iter()
            .filter_map(|c| c.prosody.speech_rate_cps)
            .collect();
        let speech_rate_mean =
            (!rate_vals.is_empty()).then(|| rate_vals.iter().sum::<f32>() / rate_vals.len() as f32);

        let gold_vals: Vec<f32> = clips.iter().filter_map(|c| c.gold_dur_ratio).collect();
        let gold_dur_ratio_mean =
            (!gold_vals.is_empty()).then(|| gold_vals.iter().sum::<f32>() / gold_vals.len() as f32);

        let utmos_vals: Vec<f32> = clips.iter().filter_map(|c| c.utmos).collect();
        let (utmos_mean, utmos_min) = if utmos_vals.is_empty() {
            (None, None)
        } else {
            (
                Some(utmos_vals.iter().sum::<f32>() / utmos_vals.len() as f32),
                utmos_vals.iter().copied().reduce(f32::min),
            )
        };

        let spk_vals: Vec<f32> = clips.iter().filter_map(|c| c.speaker_sim).collect();
        let (speaker_sim_mean, speaker_sim_min) = if spk_vals.is_empty() {
            (None, None)
        } else {
            (
                Some(spk_vals.iter().sum::<f32>() / spk_vals.len() as f32),
                spk_vals.iter().copied().reduce(f32::min),
            )
        };

        let abx_vals: Vec<f32> = clips.iter().filter_map(|c| c.abx_margin).collect();
        let abx_margin_mean =
            (!abx_vals.is_empty()).then(|| abx_vals.iter().sum::<f32>() / abx_vals.len() as f32);

        let cer_vals: Vec<f32> = clips.iter().filter_map(|c| c.asr_cer).collect();
        let asr_cer_mean = if cer_vals.is_empty() {
            None
        } else {
            Some(cer_vals.iter().sum::<f32>() / cer_vals.len() as f32)
        };

        let mut failed_gates = Vec::new();
        if let Some(m) = utmos_mean
            && (!m.is_finite() || m < gates.utmos_mean_min)
        {
            failed_gates.push(format!("UTMOS_mean {m:.2} < {:.2}", gates.utmos_mean_min));
        }
        if let Some(m) = utmos_min
            && (!m.is_finite() || m < gates.utmos_min_floor)
        {
            failed_gates.push(format!("UTMOS_min {m:.2} < {:.2}", gates.utmos_min_floor));
        }
        if let Some(m) = speaker_sim_mean
            && (!m.is_finite() || m < gates.speaker_sim_mean_min)
        {
            failed_gates.push(format!(
                "SpkSim_mean {m:.3} < {:.3}",
                gates.speaker_sim_mean_min
            ));
        }
        if let Some(m) = speaker_sim_min
            && (!m.is_finite() || m < gates.speaker_sim_min_floor)
        {
            failed_gates.push(format!(
                "SpkSim_min {m:.3} < {:.3}",
                gates.speaker_sim_min_floor
            ));
        }
        if let Some(m) = abx_margin_mean
            && (!m.is_finite() || m < gates.abx_margin_mean_min)
        {
            failed_gates.push(format!(
                "ABX_margin {m:+.3} < {:+.3}",
                gates.abx_margin_mean_min
            ));
        }
        if let Some(ref_f0) = gates.ref_f0_med_hz
            && (!f0_med_mean.is_finite()
                || (f0_med_mean > 1.0 && (f0_med_mean - ref_f0).abs() > gates.f0_med_max_diff_hz))
        {
            failed_gates.push(format!(
                "F0_med {f0_med_mean:.1}Hz vs ref {ref_f0:.1}Hz (|diff|>{:.0}Hz)",
                gates.f0_med_max_diff_hz
            ));
        }
        if !f0_iqr_mean.is_finite() || f0_iqr_mean > gates.f0_iqr_max_hz {
            failed_gates.push(format!(
                "F0_IQR {f0_iqr_mean:.1}Hz > {:.1}Hz",
                gates.f0_iqr_max_hz
            ));
        }
        if !inner_sil_mean.is_finite() || inner_sil_mean > gates.inner_sil_max {
            failed_gates.push(format!(
                "InSil {:.1}% > {:.1}%",
                inner_sil_mean * 100.0,
                gates.inner_sil_max * 100.0
            ));
        }
        if !inner_pauses_mean.is_finite() || inner_pauses_mean > gates.inner_pauses_max {
            failed_gates.push(format!(
                "Pauses {inner_pauses_mean:.1} > {:.1}",
                gates.inner_pauses_max
            ));
        }
        if let Some(m) = asr_cer_mean
            && (!m.is_finite() || m > gates.asr_cer_mean_max)
        {
            failed_gates.push(format!(
                "ASR_CER_mean {:.1}% > {:.1}%",
                m * 100.0,
                gates.asr_cer_mean_max * 100.0
            ));
        }
        if !spike_db_mean.is_finite() || spike_db_mean > gates.spike_db_mean_max {
            failed_gates.push(format!(
                "Spike_mean {spike_db_mean:.1}dB > {:.1}dB",
                gates.spike_db_mean_max
            ));
        }
        if !df_sharp_mean.is_finite() || df_sharp_mean < gates.df_sharp_mean_min {
            failed_gates.push(format!(
                "df_sharp_mean {df_sharp_mean:.3} < {:.3}",
                gates.df_sharp_mean_min
            ));
        }
        let passed = failed_gates.is_empty();
        Self {
            label: label.into(),
            clips,
            utmos_mean,
            utmos_min,
            speaker_sim_mean,
            speaker_sim_min,
            abx_margin_mean,
            f0_med_mean,
            f0_iqr_mean,
            inner_sil_mean,
            inner_pauses_mean,
            speech_rate_mean,
            gold_dur_ratio_mean,
            asr_cer_mean,
            spike_db_mean,
            df_sharp_mean,
            failed_gates,
            passed,
        }
    }
}

/// Computes normalized character error rate (CER) for Chinese/English mixed text (ignoring
/// punctuation/case/spaces).
#[must_use]
pub fn normalized_cer(reference: &str, hypothesis: &str) -> f32 {
    let norm = |s: &str| -> Vec<char> {
        s.to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(c))
            .collect()
    };
    let r = norm(reference);
    let h = norm(hypothesis);
    if r.is_empty() {
        return 0.0;
    }
    let m = r.len();
    let n = h.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n] as f32 / m as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prosody_audit_tracks_f0_and_pauses() {
        // 2.0 s of 130 Hz sine with a 200 ms silence gap in the middle
        let sr = 16_000usize;
        let mut wav = vec![0.0f32; sr * 2];
        for (i, s) in wav.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            if !(0.9..=1.1).contains(&t) {
                *s = 0.2 * (2.0 * PI * 130.0 * t).sin();
            }
        }
        let p = prosody_audit_16k(&wav, Some(10));
        assert!(
            (p.f0_med_hz - 130.0).abs() < 2.0,
            "expected ~130 Hz, got {}",
            p.f0_med_hz
        );
        assert!(
            p.f0_iqr_hz < 2.0,
            "constant pitch should have tiny IQR, got {}",
            p.f0_iqr_hz
        );
        assert_eq!(
            p.inner_pauses, 1,
            "expected 1 pause gap, got {}",
            p.inner_pauses
        );
        assert!((p.inner_sil_ratio - 0.10).abs() < 0.05);
    }

    #[test]
    fn spectral_audit_detects_narrowband_tone() {
        let sr = 24_000u32;
        let n = sr as usize;
        // Deterministic pseudo-noise + pure 2400 Hz tone
        let mut x = 12345u64;
        let mut clean = Vec::with_capacity(n);
        let mut tonal = Vec::with_capacity(n);
        for i in 0..n {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((x >> 33) as f32 / (u32::MAX as f32) - 0.5) * 0.05;
            clean.push(noise);
            let tone = 0.05 * (2.0 * PI * 2400.0 * i as f32 / sr as f32).sin();
            tonal.push(noise + tone);
        }
        let a_clean = spectral_audit(&clean, sr);
        let a_tonal = spectral_audit(&tonal, sr);
        assert!(
            a_tonal.max_spike_db > 15.0,
            "expected tone spike > 15 dB, got {}",
            a_tonal.max_spike_db
        );
        assert!(
            a_clean.max_spike_db < 10.0,
            "expected clean spike < 10 dB, got {}",
            a_clean.max_spike_db
        );
        assert!((a_tonal.spike_hz - 2400.0).abs() < 30.0);
    }

    #[test]
    fn normalized_cer_handles_zh_en() {
        assert_eq!(
            normalized_cer(
                "这台机器的 CPU 和 GPU 性能都非常强劲。",
                "这台机器的cpu和gpu性能都非常强劲"
            ),
            0.0
        );
        let c = normalized_cer("版本二点零", "版本二点五");
        assert!((c - 0.2).abs() < 1e-5);
    }
}
