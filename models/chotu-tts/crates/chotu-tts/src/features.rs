//! Pure-Rust 80 Hz acoustic feature extraction (`mcep[48]`, `bap[5]`, `log_f0`, `voicing`,
//! `energy`) matching upstream `Chotu-TTS v0.3` with spectral-ratio voicing refinement.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::f64::consts::PI;

use realfft::RealFftPlanner;

use crate::config::{FEAT_N_BINS, FEAT_N_FFT, FS, HOP_80HZ, N_BAP, N_MCEP};

const OVERLAP: usize = FEAT_N_FFT - HOP_80HZ; // 724
const PAD_LEFT: usize = OVERLAP / 2; // 362
const BAP_EDGES_HZ: [f32; N_BAP + 1] = [0.0, 1000.0, 2000.0, 4000.0, 8000.0, FS as f32 * 0.5];

/// Extracted 80 Hz frame features for one 24 kHz utterance.
#[derive(Debug, Clone)]
pub struct ExtractedFeatures {
    /// Number of 80 Hz frames (`T`).
    pub n_frames: usize,
    /// Flattened `[T, 48]` mel-cepstrum.
    pub mcep: Vec<f32>,
    /// Flattened `[T, 5]` band aperiodicity.
    pub bap: Vec<f32>,
    /// Interpolated log-F0 `[T]`.
    pub log_f0: Vec<f32>,
    /// Voicing flag `[T]` (`0.0` or `1.0`).
    pub voicing: Vec<f32>,
    /// Raw 80 Hz log-RMS energy `[T]` (before corpus z-scoring).
    pub energy: Vec<f32>,
}

/// Number of 80 Hz frames covering `n_samples` at 24 kHz.
#[must_use]
pub fn n_frames_80hz(n_samples: usize) -> usize {
    n_samples.div_ceil(HOP_80HZ).max(1)
}

/// Reusable 80 Hz acoustic feature extractor matching upstream `data/features.py`.
pub struct FeatureExtractor80Hz {
    w_cola_sqrt: Vec<f32>,
    win_rms_sq: f32,
    w_ana: Vec<f32>, // [FEAT_N_BINS, N_MCEP]
    band_ranges: [(usize, usize); N_BAP],
    hf_start_bin: usize,
    lf_lo_bin: usize,
    lf_hi_bin: usize,
    mid_hi_bin: usize,
    r2c_1024: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    r2c_2048: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    c2r_2048: std::sync::Arc<dyn realfft::ComplexToReal<f32>>,
}

impl std::fmt::Debug for FeatureExtractor80Hz {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeatureExtractor80Hz")
            .field("n_fft", &FEAT_N_FFT)
            .field("n_mcep", &N_MCEP)
            .finish()
    }
}

impl Default for FeatureExtractor80Hz {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureExtractor80Hz {
    /// Creates a new [`FeatureExtractor80Hz`] with precomputed COLA window and mel-cepstrum
    /// pseudo-inverse matrix.
    #[must_use]
    pub fn new() -> Self {
        let mut w = vec![1.0_f64; FEAT_N_FFT];
        for i in 0..OVERLAP {
            let taper = 0.5 * (1.0 - (PI * (i as f64 + 0.5) / OVERLAP as f64).cos());
            w[i] = taper;
            w[FEAT_N_FFT - OVERLAP + i] = 1.0 - taper;
        }
        let w_cola_sqrt: Vec<f32> = w
            .into_iter()
            .map(|v| v.clamp(0.0, 1.0).sqrt() as f32)
            .collect();
        let win_rms_sq = w_cola_sqrt.iter().map(|&v| v * v).sum::<f32>() / FEAT_N_FFT as f32;

        let w_ana = compute_w_ana_48();
        let df = FS as f32 / FEAT_N_FFT as f32;
        let band_ranges = std::array::from_fn(|b| {
            let lo = (BAP_EDGES_HZ[b] / df).ceil() as usize;
            let hi = if b == N_BAP - 1 {
                FEAT_N_BINS
            } else {
                ((BAP_EDGES_HZ[b + 1] / df).ceil() as usize).min(FEAT_N_BINS)
            };
            (lo.min(FEAT_N_BINS), hi.max(lo.min(FEAT_N_BINS)))
        });

        let mut planner = RealFftPlanner::<f32>::new();
        Self {
            w_cola_sqrt,
            win_rms_sq,
            w_ana,
            band_ranges,
            hf_start_bin: (3500.0 / df).round() as usize,
            lf_lo_bin: (60.0 / df).floor() as usize,
            lf_hi_bin: (500.0 / df).ceil() as usize,
            mid_hi_bin: (2000.0 / df).ceil() as usize,
            r2c_1024: planner.plan_fft_forward(FEAT_N_FFT),
            r2c_2048: planner.plan_fft_forward(FEAT_N_FFT * 2),
            c2r_2048: planner.plan_fft_inverse(FEAT_N_FFT * 2),
        }
    }

    /// Extracts 80 Hz features from 24 kHz mono audio.
    ///
    /// When `spectral_voicing_gate` is `true`, additionally applies the spectral-ratio fricative
    /// guard (suppressing false voicing on high-frequency unvoiced Chinese fricatives like `x/sh/s`
    /// while preserving true voiced frames, followed by 3-frame median smoothing).
    #[must_use]
    pub fn extract(&self, wav: &[f32], spectral_voicing_gate: bool) -> ExtractedFeatures {
        let t80 = n_frames_80hz(wav.len());
        let energy = compute_log_energy_80hz(wav, t80);

        let target_len = t80 * HOP_80HZ + OVERLAP;
        let mut x_pad = vec![0.0_f32; target_len];
        let n_copy = wav.len().min(target_len - PAD_LEFT);
        x_pad[PAD_LEFT..PAD_LEFT + n_copy].copy_from_slice(&wav[..n_copy]);

        let mut f0 = vec![0.0_f32; t80];
        let mut voicing = vec![0.0_f32; t80];
        let mut power_all = vec![0.0_f32; t80 * FEAT_N_BINS];
        let mut frame_energy = vec![0.0_f32; t80];

        let lag_max = (FEAT_N_FFT / 2).min((FS as f32 / 60.0) as usize);
        let yin_lag_min = (FS as f32 / 420.0) as usize; // 57 (~421 Hz)
        let yin_lag_max = (FEAT_N_FFT - FEAT_N_FFT / 2 - 1).min(lag_max); // 400 (60 Hz)
        let norm_pow = FEAT_N_FFT as f32 * self.win_rms_sq + 1e-12;

        let mut win_buf = vec![0.0_f32; FEAT_N_FFT];
        let mut spec_1024 = self.r2c_1024.make_output_vec();
        let mut ac_in = vec![0.0_f32; FEAT_N_FFT * 2];
        let mut ac_spec = self.r2c_2048.make_output_vec();
        let mut ac_out = vec![0.0_f32; FEAT_N_FFT * 2];
        let mut cmndf_all = vec![1.0_f32; t80 * (yin_lag_max + 1)];
        let mut ac_peak_all = vec![0.0_f32; t80];
        let mut pass1_f0: Vec<f32> = Vec::new();

        for t in 0..t80 {
            let start = t * HOP_80HZ;
            for i in 0..FEAT_N_FFT {
                win_buf[i] = x_pad[start + i] * self.w_cola_sqrt[i];
            }

            // Power spectrum for mcep / bap / optional spectral voicing gate.
            let mut fft_in = win_buf.clone();
            let _ = self.r2c_1024.process(&mut fft_in, &mut spec_1024);
            let p_slice = &mut power_all[t * FEAT_N_BINS..(t + 1) * FEAT_N_BINS];
            let mut tot_p = 0.0_f32;
            for k in 0..FEAT_N_BINS {
                let p = (spec_1024[k].re * spec_1024[k].re + spec_1024[k].im * spec_1024[k].im)
                    / norm_pow;
                p_slice[k] = p;
                tot_p += p;
            }
            frame_energy[t] = tot_p;

            // Upstream-compatible normalized autocorrelation peak on zero-mean windowed frame
            // (recovers genuine voiced vowel tails & creaky 3rd-tone lows that strict YIN drops
            // to bap=1.0 noise, while keeping YIN's utterance-anchored octave-free F0).
            let w_mean = win_buf.iter().sum::<f32>() / (FEAT_N_FFT as f32);
            let mut w_energy = 0.0_f32;
            for i in 0..FEAT_N_FFT {
                let v = win_buf[i] - w_mean;
                ac_in[i] = v;
                w_energy += v * v;
            }
            if w_energy >= 1e-7 {
                ac_in[FEAT_N_FFT..].fill(0.0);
                let _ = self.r2c_2048.process(&mut ac_in, &mut ac_spec);
                for c in &mut ac_spec {
                    let p = c.re * c.re + c.im * c.im;
                    c.re = p;
                    c.im = 0.0;
                }
                let _ = self.c2r_2048.process(&mut ac_spec, &mut ac_out);
                let ac0 = ac_out[0].max(1e-12);
                let mut best_ac = 0.0_f32;
                for &v in ac_out.iter().take(yin_lag_max + 1).skip(yin_lag_min) {
                    let r = v / ac0;
                    if r > best_ac {
                        best_ac = r;
                    }
                }
                ac_peak_all[t] = best_ac;
            }

            // YIN (CMNDF) on unwindowed frame (W = 512, tau in [57..=400] -> 60..420 Hz).
            let raw = &x_pad[start..start + FEAT_N_FFT];
            let w_yin = FEAT_N_FFT / 2;
            let mut prefix_sq = vec![0.0_f64; FEAT_N_FFT + 1];
            for i in 0..FEAT_N_FFT {
                let v = f64::from(raw[i]);
                prefix_sq[i + 1] = prefix_sq[i] + v * v;
            }
            let e0 = prefix_sq[w_yin];
            if e0 < 1e-7 {
                continue;
            }
            let mut a_in = vec![0.0_f32; FEAT_N_FFT * 2];
            a_in[..w_yin].copy_from_slice(&raw[..w_yin]);
            ac_in[..FEAT_N_FFT].copy_from_slice(raw);
            ac_in[FEAT_N_FFT..].fill(0.0);
            let mut a_spec = self.r2c_2048.make_output_vec();
            let _ = self.r2c_2048.process(&mut a_in, &mut a_spec);
            let _ = self.r2c_2048.process(&mut ac_in, &mut ac_spec);
            for (c_b, c_a) in ac_spec.iter_mut().zip(a_spec.iter()) {
                let re = c_b.re * c_a.re + c_b.im * c_a.im;
                let im = c_b.im * c_a.re - c_b.re * c_a.im;
                c_b.re = re;
                c_b.im = im;
            }
            let _ = self.c2r_2048.process(&mut ac_spec, &mut ac_out);
            let inv_fft = 1.0_f64 / (FEAT_N_FFT * 2) as f64;

            let c_row = &mut cmndf_all[t * (yin_lag_max + 1)..(t + 1) * (yin_lag_max + 1)];
            let mut running_sum = 0.0_f64;
            for tau in 1..=yin_lag_max {
                let e_tau = prefix_sq[tau + w_yin] - prefix_sq[tau];
                let xcorr = f64::from(ac_out[tau]) * inv_fft;
                let d_tau = (e0 + e_tau - 2.0 * xcorr).max(0.0);
                running_sum += d_tau;
                c_row[tau] = if running_sum > 1e-12 {
                    (d_tau * (tau as f64) / running_sum) as f32
                } else {
                    1.0
                };
            }

            // Pass 1: collect high-confidence voiced pitch anchors (cmndf < 0.15).
            let mut tau = yin_lag_min;
            while tau <= yin_lag_max {
                if c_row[tau] < 0.15 {
                    while tau < yin_lag_max && c_row[tau + 1] < c_row[tau] {
                        tau += 1;
                    }
                    pass1_f0.push(FS as f32 / tau as f32);
                    break;
                }
                tau += 1;
            }
        }

        // Two-pass utterance-anchored F0 band: constrains YIN lag search to [0.48*med, 2.05*med],
        // mathematically preventing 380-420 Hz consonant/breathiness spikes on bass male voices.
        let peak_e = frame_energy.iter().copied().fold(1e-12_f32, f32::max);
        let min_e = peak_e * 1e-4; // -40 dB floor suppresses breathy trailing silence glitches
        let (eff_lag_min, eff_lag_max) = if pass1_f0.len() >= 3 {
            pass1_f0.sort_by(|a, b| a.total_cmp(b));
            let med = pass1_f0[pass1_f0.len() / 2];
            let f_hi = (med * 2.05).clamp(120.0, 420.0);
            let f_lo = (med * 0.48).clamp(60.0, 260.0);
            let l_min = ((FS as f32 / f_hi).floor() as usize).clamp(yin_lag_min, yin_lag_max);
            let l_max = ((FS as f32 / f_lo).ceil() as usize).clamp(l_min, yin_lag_max);
            (l_min, l_max)
        } else {
            (yin_lag_min, yin_lag_max)
        };

        for t in 0..t80 {
            if frame_energy[t] < min_e {
                continue;
            }
            let c_row = &cmndf_all[t * (yin_lag_max + 1)..(t + 1) * (yin_lag_max + 1)];
            let mut best_v = 1.0_f32;
            let mut chosen: Option<usize> = None;
            let mut tau = eff_lag_min;
            while tau <= eff_lag_max {
                if c_row[tau] < 0.15 {
                    while tau < eff_lag_max && c_row[tau + 1] < c_row[tau] {
                        tau += 1;
                    }
                    best_v = c_row[tau];
                    chosen = Some(tau);
                    break;
                }
                tau += 1;
            }
            if chosen.is_none() {
                let mut best_t = eff_lag_min;
                best_v = c_row[eff_lag_min];
                for (k, &v) in c_row
                    .iter()
                    .enumerate()
                    .take(eff_lag_max + 1)
                    .skip(eff_lag_min + 1)
                {
                    if v < best_v {
                        best_v = v;
                        best_t = k;
                    }
                }
                if best_v < 0.36 || (ac_peak_all[t] > 0.25 && best_v < 0.72) {
                    chosen = Some(best_t);
                }
            }
            if let Some(best_lag) = chosen {
                let mut lag_f = best_lag as f64;
                if best_lag > eff_lag_min && best_lag < eff_lag_max {
                    let y0 = f64::from(c_row[best_lag - 1]);
                    let y1 = f64::from(c_row[best_lag]);
                    let y2 = f64::from(c_row[best_lag + 1]);
                    let denom = y0 - 2.0 * y1 + y2;
                    if denom.abs() > 1e-9 {
                        let shift = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                        lag_f += shift;
                    }
                }
                f0[t] = (FS as f64 / lag_f.max(1.0)).clamp(60.0, 420.0) as f32;
                // Continuous soft voicing confidence matching upstream Chotu-TTS v0.3 vocoder
                // contract (prevents abrupt 0/1 voicing drops and harsh buzz on male vowel tails).
                let ac_conf = ((ac_peak_all[t] - 0.20) / 0.45).clamp(0.0, 1.0);
                let yin_conf = ((0.55 - best_v) / 0.40).clamp(0.0, 1.0);
                let soft_v = ac_conf.max(yin_conf).clamp(0.0, 1.0);
                if soft_v > 0.15 {
                    voicing[t] = soft_v;
                } else {
                    f0[t] = 0.0;
                }
            }
        }

        // 3-frame median F0 smoothing on contiguous voiced runs eliminates single-frame male
        // pitch/octave glitches while preserving crisp tonal slopes.
        if t80 >= 3 {
            let f0_orig = f0.clone();
            for t in 1..t80 - 1 {
                if voicing[t] > 0.35 && voicing[t - 1] > 0.35 && voicing[t + 1] > 0.35 {
                    let mut tri = [f0_orig[t - 1], f0_orig[t], f0_orig[t + 1]];
                    tri.sort_by(|a, b| a.total_cmp(b));
                    f0[t] = tri[1];
                }
            }
        }

        if spectral_voicing_gate {
            let mut raw_v = voicing.clone();
            for t in 0..t80 {
                if raw_v[t] <= 0.15 {
                    continue;
                }
                let p = &power_all[t * FEAT_N_BINS..(t + 1) * FEAT_N_BINS];
                let lf_low: f32 = p[self.lf_lo_bin..self.lf_hi_bin.min(FEAT_N_BINS)]
                    .iter()
                    .sum();
                let lf_mid: f32 = p[self.lf_lo_bin..self.mid_hi_bin.min(FEAT_N_BINS)]
                    .iter()
                    .sum();
                let hf: f32 = p[self.hf_start_bin.min(FEAT_N_BINS)..].iter().sum();
                let hf_lf_log = ((hf + 1e-12) / (lf_mid + 1e-12)).ln();
                let low_share = (lf_low + 1e-12) / (frame_energy[t] + 1e-12);
                // Conservative guard: only suppress extreme high-frequency pure unvoiced sibilants
                // (never drop voiced vowels).
                if hf_lf_log >= 0.5 || low_share <= 0.005 {
                    raw_v[t] = 0.0;
                }
            }
            for t in 0..t80 {
                let a = if t > 0 { raw_v[t - 1] } else { raw_v[t] };
                let b = raw_v[t];
                let c = if t + 1 < t80 { raw_v[t + 1] } else { raw_v[t] };
                let support = u8::from(a > 0.25) + u8::from(b > 0.25) + u8::from(c > 0.25);
                if support >= 2 {
                    voicing[t] = if b > 0.15 { b } else { 0.5 * (a + c) };
                } else {
                    voicing[t] = 0.0;
                    f0[t] = 0.0;
                }
            }
        }

        let log_f0 = interpolate_log_f0(&f0, &voicing);
        let df = FS as f32 / FEAT_N_FFT as f32;
        let mut mcep = vec![0.0_f32; t80 * N_MCEP];
        let mut bap = vec![1.0_f32; t80 * N_BAP];
        let mut log_env = vec![0.0_f32; FEAT_N_BINS];

        for t in 0..t80 {
            let pt = &power_all[t * FEAT_N_BINS..(t + 1) * FEAT_N_BINS];
            let w_bins = if voicing[t] > 0.35 && f0[t] > 45.0 {
                let mut w = (f0[t] / df).round().max(3.0) as usize;
                if w.is_multiple_of(2) {
                    w += 1;
                }
                w
            } else {
                5
            };
            let half = w_bins / 2;
            let inv_w = 1.0 / (w_bins as f32);
            for (k, env_slot) in log_env.iter_mut().enumerate().take(FEAT_N_BINS) {
                let mut s = 0.0_f32;
                for j in 0..w_bins {
                    let idx = (k + j).saturating_sub(half).min(FEAT_N_BINS - 1);
                    s += pt[idx];
                }
                *env_slot = 0.5 * (s * inv_w).max(1e-10).ln();
            }
            for m in 0..N_MCEP {
                let mut acc = 0.0_f32;
                for k in 0..FEAT_N_BINS {
                    acc += log_env[k] * self.w_ana[k * N_MCEP + m];
                }
                mcep[t * N_MCEP + m] = acc;
            }
            if voicing[t] > 0.35 && f0[t] > 45.0 {
                for b in 0..N_BAP {
                    let (lo, hi) = self.band_ranges[b];
                    if hi <= lo + 2 {
                        bap[t * N_BAP + b] = 0.1;
                        continue;
                    }
                    let mut seg = pt[lo..hi].to_vec();
                    let mean = seg.iter().sum::<f32>() / seg.len() as f32;
                    seg.sort_by(|a, c| a.total_cmp(c));
                    let med = if seg.len().is_multiple_of(2) {
                        0.5 * (seg[seg.len() / 2 - 1] + seg[seg.len() / 2])
                    } else {
                        seg[seg.len() / 2]
                    };
                    let ratio = med / (mean + 1e-12);
                    bap[t * N_BAP + b] = ((ratio - 0.05) / 0.65).clamp(0.03, 0.95);
                }
            } else {
                for b in 0..N_BAP {
                    bap[t * N_BAP + b] = 1.0;
                }
            }
        }

        ExtractedFeatures {
            n_frames: t80,
            mcep,
            bap,
            log_f0,
            voicing,
            energy,
        }
    }
}

/// Computes native 80 Hz (`win=600, hop=300`) log-RMS energy matching upstream
/// `compute_log_energy_80hz`.
#[must_use]
pub fn compute_log_energy_80hz(wav: &[f32], t80: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t80);
    for t in 0..t80 {
        let s = t * HOP_80HZ;
        let mut sq = 0.0_f32;
        for i in 0..600 {
            let v = wav.get(s + i).copied().unwrap_or(0.0);
            sq += v * v;
        }
        let rms = (sq / 600.0 + 1e-8).sqrt();
        out.push((rms + 1e-4).ln());
    }
    out
}

fn interpolate_log_f0(f0: &[f32], voicing: &[f32]) -> Vec<f32> {
    let voiced: Vec<(usize, f32)> = f0
        .iter()
        .zip(voicing.iter())
        .enumerate()
        .filter(|&(_, (&f, &v))| v > 0.35 && f > 40.0)
        .map(|(i, (&f, _))| (i, f.clamp(50.0, 500.0).ln()))
        .collect();
    if voiced.is_empty() {
        return vec![180.0_f32.ln(); f0.len()];
    }
    let mut out = vec![0.0_f32; f0.len()];
    let mut ptr = 0usize;
    for (t, slot) in out.iter_mut().enumerate() {
        if t <= voiced[0].0 {
            *slot = voiced[0].1;
        } else if t >= voiced[voiced.len() - 1].0 {
            *slot = voiced[voiced.len() - 1].1;
        } else {
            while ptr + 1 < voiced.len() && voiced[ptr + 1].0 < t {
                ptr += 1;
            }
            let (t0, v0) = voiced[ptr];
            let (t1, v1) = voiced[ptr + 1];
            let alpha = (t - t0) as f32 / (t1 - t0).max(1) as f32;
            *slot = v0 + alpha * (v1 - v0);
        }
    }
    out
}

fn compute_w_ana_48() -> Vec<f32> {
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_max = hz_to_mel(FS as f64 * 0.5);
    let u: Vec<f64> = (0..FEAT_N_BINS)
        .map(|k| {
            let f = (FS as f64 * 0.5) * (k as f64) / ((FEAT_N_BINS - 1) as f64);
            hz_to_mel(f) / mel_max
        })
        .collect();
    let mut du = vec![0.0_f64; FEAT_N_BINS];
    du[0] = u[1] - u[0];
    for k in 1..FEAT_N_BINS - 1 {
        du[k] = 0.5 * (u[k + 1] - u[k - 1]);
    }
    du[FEAT_N_BINS - 1] = u[FEAT_N_BINS - 1] - u[FEAT_N_BINS - 2];
    let mut w: Vec<f64> = du.into_iter().map(|v| v.max(1e-6)).collect();
    let w_sum: f64 = w.iter().sum();
    for v in &mut w {
        *v /= w_sum;
    }

    let mut phi = vec![0.0_f64; N_MCEP * FEAT_N_BINS];
    for m in 0..N_MCEP {
        for k in 0..FEAT_N_BINS {
            phi[m * FEAT_N_BINS + k] = (PI * m as f64 * u[k]).cos();
        }
    }

    // Solve (Phi W Phi^T + 1e-6 I) X = Phi W via Gauss-Jordan elimination (48x48).
    let mut a = vec![0.0_f64; N_MCEP * N_MCEP];
    let mut rhs = vec![0.0_f64; N_MCEP * FEAT_N_BINS];
    for i in 0..N_MCEP {
        for k in 0..FEAT_N_BINS {
            let pw = phi[i * FEAT_N_BINS + k] * w[k];
            rhs[i * FEAT_N_BINS + k] = pw;
        }
        for j in 0..N_MCEP {
            let mut s = if i == j { 1e-6 } else { 0.0 };
            for k in 0..FEAT_N_BINS {
                s += rhs[i * FEAT_N_BINS + k] * phi[j * FEAT_N_BINS + k];
            }
            a[i * N_MCEP + j] = s;
        }
    }
    for col in 0..N_MCEP {
        let mut pivot = col;
        for r in col + 1..N_MCEP {
            if a[r * N_MCEP + col].abs() > a[pivot * N_MCEP + col].abs() {
                pivot = r;
            }
        }
        if pivot != col {
            for c in 0..N_MCEP {
                a.swap(col * N_MCEP + c, pivot * N_MCEP + c);
            }
            for c in 0..FEAT_N_BINS {
                rhs.swap(col * FEAT_N_BINS + c, pivot * FEAT_N_BINS + c);
            }
        }
        let diag = a[col * N_MCEP + col];
        for c in col..N_MCEP {
            a[col * N_MCEP + c] /= diag;
        }
        for c in 0..FEAT_N_BINS {
            rhs[col * FEAT_N_BINS + c] /= diag;
        }
        for r in 0..N_MCEP {
            if r == col {
                continue;
            }
            let f = a[r * N_MCEP + col];
            if f == 0.0 {
                continue;
            }
            for c in col..N_MCEP {
                a[r * N_MCEP + c] -= f * a[col * N_MCEP + c];
            }
            for c in 0..FEAT_N_BINS {
                rhs[r * FEAT_N_BINS + c] -= f * rhs[col * FEAT_N_BINS + c];
            }
        }
    }

    // Transpose [N_MCEP, FEAT_N_BINS] -> [FEAT_N_BINS, N_MCEP].
    let mut out = vec![0.0_f32; FEAT_N_BINS * N_MCEP];
    for m in 0..N_MCEP {
        for k in 0..FEAT_N_BINS {
            out[k * N_MCEP + m] = rhs[m * FEAT_N_BINS + k] as f32;
        }
    }
    out
}
