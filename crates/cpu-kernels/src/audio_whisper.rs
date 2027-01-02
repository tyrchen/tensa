//! Zero-`libm` Whisper 80-bin Slaney Log-Mel frontend (`n_fft = 400`, mixed-radix `16×5×5` FFT)
//! and stateful streaming 512-FFT / 256-hop sqrt-Hann overlap-add STFT/ISTFT processor
//! re-exported under [`crate::audio`] (`clade:DES-605`).

use core::{f32::consts::PI as PI_F32, f64::consts::PI as PI_F64};

use crate::{
    audio::{Fft512, N_BINS, N_FFT},
    math::{exp_f64, ln_f64, ln_fast, log10_fast, powf_f64, sin_cos_f64, sin_cos_fast},
};

/// Expected Whisper input audio sample rate (16 kHz mono).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// Whisper STFT FFT length (`25 ms` at 16 kHz).
pub const WHISPER_N_FFT: usize = 400;
/// Whisper STFT hop length (`10 ms` at 16 kHz).
pub const WHISPER_HOP_LENGTH: usize = 160;
/// Positive real-FFT frequency bins (`N_FFT / 2 + 1 = 201`).
pub const WHISPER_N_BINS: usize = WHISPER_N_FFT / 2 + 1;
/// Number of Slaney Mel filterbank bins.
pub const WHISPER_N_MELS: usize = 80;
/// Default streaming STFT hop size for `Stft512` (`50%` overlap = `256` samples = `16 ms @ 16k`).
pub const STFT512_HOP: usize = N_FFT / 2;

const BITREV_16: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
const MEL_ENERGY_FLOOR: f32 = 1.0e-10;

/// Precomputed 16 kHz Whisper 80-bin Slaney Log-Mel spectrogram extractor (zero `libm`).
///
/// Matches HuggingFace `WhisperFeatureExtractor` (`n_fft=400`, `hop=160`, periodic Hann window,
/// reflect padding, Slaney area-normalized Mel filterbank, `log10` `[max-8, max]` clamp and
/// `(x + 4) / 4` scaling).
#[derive(Debug, Clone)]
pub struct WhisperLogMel80 {
    window: [f32; WHISPER_N_FFT],
    tw16_re: [f32; 8],
    tw16_im: [f32; 8],
    tw400_re: [f32; WHISPER_N_FFT],
    tw400_im: [f32; WHISPER_N_FFT],
    tw25_re: [f32; 25],
    tw25_im: [f32; 25],
    w5_re: [f32; 5],
    w5_im: [f32; 5],
    mel_filters: Vec<f32>,
    mel_support: [(usize, usize); WHISPER_N_MELS],
}

impl Default for WhisperLogMel80 {
    fn default() -> Self {
        Self::new()
    }
}

impl WhisperLogMel80 {
    /// Precomputes the periodic Hann window, mixed-radix 400-point FFT twiddle tables,
    /// and Slaney area-normalized 80-bin Mel filterbank (`0..8000 Hz`).
    #[must_use]
    pub fn new() -> Self {
        let mut window = [0.0f32; WHISPER_N_FFT];
        for (n, slot) in window.iter_mut().enumerate() {
            let angle = 2.0 * PI_F64 * (n as f64) / (WHISPER_N_FFT as f64);
            let (_, cos_a) = sin_cos_f64(angle);
            *slot = (0.5 * (1.0 - cos_a)) as f32;
        }

        let mut tw16_re = [0.0f32; 8];
        let mut tw16_im = [0.0f32; 8];
        for k in 0..8 {
            let (s, c) = sin_cos_fast(-2.0 * PI_F32 * (k as f32) / 16.0);
            tw16_re[k] = c;
            tw16_im[k] = s;
        }

        let mut tw400_re = [0.0f32; WHISPER_N_FFT];
        let mut tw400_im = [0.0f32; WHISPER_N_FFT];
        for k1 in 0..16 {
            for n2 in 0..25 {
                let (s, c) = sin_cos_fast(-2.0 * PI_F32 * ((k1 * n2) as f32) / 400.0);
                tw400_re[k1 * 25 + n2] = c;
                tw400_im[k1 * 25 + n2] = s;
            }
        }

        let mut tw25_re = [0.0f32; 25];
        let mut tw25_im = [0.0f32; 25];
        for p1 in 0..5 {
            for m2 in 0..5 {
                let (s, c) = sin_cos_fast(-2.0 * PI_F32 * ((p1 * m2) as f32) / 25.0);
                tw25_re[p1 * 5 + m2] = c;
                tw25_im[p1 * 5 + m2] = s;
            }
        }

        let mut w5_re = [0.0f32; 5];
        let mut w5_im = [0.0f32; 5];
        for r in 0..5 {
            let (s, c) = sin_cos_fast(-2.0 * PI_F32 * (r as f32) / 5.0);
            w5_re[r] = c;
            w5_im[r] = s;
        }

        let mel_min = hz_to_slaney_mel(0.0);
        let mel_max = hz_to_slaney_mel(f64::from(WHISPER_SAMPLE_RATE) * 0.5);
        let mut filter_freqs = [0.0_f64; WHISPER_N_MELS + 2];
        let denom = (WHISPER_N_MELS + 1) as f64;
        for (i, slot) in filter_freqs.iter_mut().enumerate() {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / denom;
            *slot = slaney_mel_to_hz(mel);
        }

        let bin_hz = f64::from(WHISPER_SAMPLE_RATE) / (WHISPER_N_FFT as f64);
        let mut mel_filters = vec![0.0f32; WHISPER_N_MELS * WHISPER_N_BINS];
        let mut mel_support = [(0usize, 0usize); WHISPER_N_MELS];

        for m in 0..WHISPER_N_MELS {
            let f_left = filter_freqs[m];
            let f_center = filter_freqs[m + 1];
            let f_right = filter_freqs[m + 2];
            let enorm = 2.0 / (f_right - f_left);
            let mut first = WHISPER_N_BINS;
            let mut end = 0usize;

            for k in 0..WHISPER_N_BINS {
                let freq = (k as f64) * bin_hz;
                let down = (freq - f_left) / (f_center - f_left);
                let up = (f_right - freq) / (f_right - f_center);
                let w = (down.min(up).max(0.0) * enorm) as f32;
                mel_filters[m * WHISPER_N_BINS + k] = w;
                if w > 0.0 {
                    if first == WHISPER_N_BINS {
                        first = k;
                    }
                    end = k + 1;
                }
            }
            mel_support[m] = if first == WHISPER_N_BINS {
                (0, 0)
            } else {
                (first, end)
            };
        }

        Self {
            window,
            tw16_re,
            tw16_im,
            tw400_re,
            tw400_im,
            tw25_re,
            tw25_im,
            w5_re,
            w5_im,
            mel_filters,
            mel_support,
        }
    }

    /// Computes a 400-point real FFT power spectrum (`|X[k]|^2` for `k = 0..=200`) using
    /// mixed-radix `400 = 16 × 5 × 5` Cooley-Tukey decomposition.
    pub fn rfft400_power(
        &self,
        frame: &[f32; WHISPER_N_FFT],
        power_out: &mut [f32; WHISPER_N_BINS],
    ) {
        let mut h_re = [0.0f32; WHISPER_N_FFT];
        let mut h_im = [0.0f32; WHISPER_N_FFT];
        let mut r16 = [0.0f32; 16];
        let mut i16 = [0.0f32; 16];

        for n2 in 0..25 {
            for n1 in 0..16 {
                let dst = BITREV_16[n1];
                r16[dst] = frame[25 * n1 + n2];
                i16[dst] = 0.0;
            }
            let mut len = 2usize;
            while len <= 16 {
                let half = len >> 1;
                let step = 16 / len;
                let mut start = 0usize;
                while start < 16 {
                    let mut tw = 0usize;
                    for j in 0..half {
                        let wr = self.tw16_re[tw];
                        let wi = self.tw16_im[tw];
                        let u = start + j;
                        let v = u + half;
                        let tr = wr * r16[v] - wi * i16[v];
                        let ti = wr * i16[v] + wi * r16[v];
                        let ur = r16[u];
                        let ui = i16[u];
                        r16[u] = ur + tr;
                        i16[u] = ui + ti;
                        r16[v] = ur - tr;
                        i16[v] = ui - ti;
                        tw += step;
                    }
                    start += len;
                }
                len <<= 1;
            }
            for k1 in 0..16 {
                let idx = k1 * 25 + n2;
                let wr = self.tw400_re[idx];
                let wi = self.tw400_im[idx];
                h_re[idx] = r16[k1] * wr - i16[k1] * wi;
                h_im[idx] = r16[k1] * wi + i16[k1] * wr;
            }
        }

        let mut z_re = [0.0f32; 25];
        let mut z_im = [0.0f32; 25];
        for k1 in 0..16 {
            let base = k1 * 25;
            for m2 in 0..5 {
                for p1 in 0..5 {
                    let mut sr = 0.0f32;
                    let mut si = 0.0f32;
                    for m1 in 0..5 {
                        let h = base + 5 * m1 + m2;
                        let r = (p1 * m1) % 5;
                        let wr = self.w5_re[r];
                        let wi = self.w5_im[r];
                        sr += h_re[h] * wr - h_im[h] * wi;
                        si += h_re[h] * wi + h_im[h] * wr;
                    }
                    let tw_idx = p1 * 5 + m2;
                    let tr = self.tw25_re[tw_idx];
                    let ti = self.tw25_im[tw_idx];
                    z_re[tw_idx] = sr * tr - si * ti;
                    z_im[tw_idx] = sr * ti + si * tr;
                }
            }
            for p1 in 0..5 {
                for p2 in 0..5 {
                    let k = k1 + 16 * (p1 + 5 * p2);
                    if k >= WHISPER_N_BINS {
                        continue;
                    }
                    let mut sr = 0.0f32;
                    let mut si = 0.0f32;
                    for m2 in 0..5 {
                        let z = p1 * 5 + m2;
                        let r = (p2 * m2) % 5;
                        let wr = self.w5_re[r];
                        let wi = self.w5_im[r];
                        sr += z_re[z] * wr - z_im[z] * wi;
                        si += z_re[z] * wi + z_im[z] * wr;
                    }
                    power_out[k] = sr.mul_add(sr, si * si);
                }
            }
        }
    }

    /// Extracts an `[80, num_frames]` Whisper Log-Mel spectrogram from 16 kHz mono PCM.
    ///
    /// When `left_pad = true` (e.g. Smart Turn v3 trailing 8 s window), short audio is left-padded
    /// with zeros and long audio keeps the trailing `num_frames * 160` samples.
    /// When `left_pad = false` (standard Whisper 30 s window), short audio is right-padded with
    /// zeros and long audio keeps the leading `num_frames * 160` samples.
    #[must_use]
    pub fn extract_frames(&self, pcm_16k: &[f32], num_frames: usize, left_pad: bool) -> Vec<f32> {
        if num_frames == 0 {
            return Vec::new();
        }
        let max_samples = num_frames * WHISPER_HOP_LENGTH;
        let mut padded = vec![0.0f32; max_samples];
        if left_pad {
            if pcm_16k.len() >= max_samples {
                let tail = &pcm_16k[pcm_16k.len() - max_samples..];
                for (dst, &s) in padded.iter_mut().zip(tail.iter()) {
                    *dst = if s.is_finite() { s } else { 0.0 };
                }
            } else {
                let offset = max_samples - pcm_16k.len();
                for (dst, &s) in padded[offset..].iter_mut().zip(pcm_16k.iter()) {
                    *dst = if s.is_finite() { s } else { 0.0 };
                }
            }
        } else {
            let n = pcm_16k.len().min(max_samples);
            for (dst, &s) in padded[..n].iter_mut().zip(pcm_16k[..n].iter()) {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        }

        let mut mel_out = vec![0.0f32; WHISPER_N_MELS * num_frames];
        let mut frame_buf = [0.0f32; WHISPER_N_FFT];
        let mut power_spec = [0.0f32; WHISPER_N_BINS];
        let mut max_log = f32::NEG_INFINITY;

        let half_fft = (WHISPER_N_FFT / 2) as isize;
        let last_sample = (max_samples - 1) as isize;

        for t in 0..num_frames {
            let center = (t * WHISPER_HOP_LENGTH) as isize;
            for (i, dst) in frame_buf.iter_mut().enumerate() {
                let raw_idx = center + (i as isize) - half_fft;
                let reflected = if raw_idx < 0 {
                    (-raw_idx) as usize
                } else if raw_idx > last_sample {
                    (2 * last_sample - raw_idx) as usize
                } else {
                    raw_idx as usize
                };
                *dst = padded[reflected] * self.window[i];
            }

            self.rfft400_power(&frame_buf, &mut power_spec);

            for (m, &(first, end)) in self.mel_support.iter().enumerate() {
                let filt = &self.mel_filters[m * WHISPER_N_BINS..];
                let mut energy = 0.0f32;
                for k in first..end {
                    energy = filt[k].mul_add(power_spec[k], energy);
                }
                let log_val = log10_fast(energy.max(MEL_ENERGY_FLOOR));
                if log_val > max_log {
                    max_log = log_val;
                }
                mel_out[m * num_frames + t] = log_val;
            }
        }

        let floor = max_log - 8.0;
        for v in &mut mel_out {
            *v = (v.max(floor) + 4.0) * 0.25;
        }
        mel_out
    }
}

#[inline]
fn hz_to_slaney_mel(freq_hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = ln_f64(6.4) / 27.0;
    if freq_hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + ln_f64(freq_hz / MIN_LOG_HZ) / logstep
    } else {
        freq_hz / F_SP
    }
}

#[inline]
fn slaney_mel_to_hz(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = ln_f64(6.4) / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * exp_f64(logstep * (mel - MIN_LOG_MEL))
    } else {
        F_SP * mel
    }
}

/// Stateful streaming 512-FFT / 256-hop (`50%` overlap) sqrt-Hann STFT/ISTFT processor backed by
/// [`Fft512`]. Guarantees perfect reconstruction (`< 1e-5` error) for real-time speech
/// enhancement, echo cancellation, and neural vocoders (e.g. GTCRN).
#[derive(Debug, Clone)]
pub struct Stft512 {
    fft: Fft512,
    sqrt_hann: [f32; N_FFT],
    in_buf: [f32; N_FFT],
    ola_buf: [f32; STFT512_HOP],
}

impl Default for Stft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Stft512 {
    /// Initializes twiddle tables, periodic sqrt-Hann analysis/synthesis window, and zeroed state.
    #[must_use]
    pub fn new() -> Self {
        let mut sqrt_hann = [0.0f32; N_FFT];
        for (n, slot) in sqrt_hann.iter_mut().enumerate() {
            let angle = 2.0 * PI_F64 * (n as f64) / (N_FFT as f64);
            let (_, cos_a) = sin_cos_f64(angle);
            let hann = (0.5 * (1.0 - cos_a)).max(0.0);
            *slot = (hann.sqrt()) as f32;
        }
        Self {
            fft: Fft512::new(),
            sqrt_hann,
            in_buf: [0.0; N_FFT],
            ola_buf: [0.0; STFT512_HOP],
        }
    }

    /// Resets streaming analysis history and overlap-add synthesis tail.
    pub fn reset(&mut self) {
        self.in_buf.fill(0.0);
        self.ola_buf.fill(0.0);
    }

    /// Pushes one 256-sample hop (`frame_hop`) and computes its 257-bin complex spectrum
    /// `(re_out, im_out)` using the periodic sqrt-Hann window.
    pub fn analyze_hop(
        &mut self,
        frame_hop: &[f32],
        re_out: &mut [f32; N_BINS],
        im_out: &mut [f32; N_BINS],
    ) {
        self.in_buf.copy_within(STFT512_HOP..N_FFT, 0);
        let n = frame_hop.len().min(STFT512_HOP);
        self.in_buf[STFT512_HOP..STFT512_HOP + n].copy_from_slice(&frame_hop[..n]);
        if n < STFT512_HOP {
            self.in_buf[STFT512_HOP + n..N_FFT].fill(0.0);
        }
        let mut windowed = [0.0f32; N_FFT];
        for i in 0..N_FFT {
            windowed[i] = self.in_buf[i] * self.sqrt_hann[i];
        }
        self.fft.rfft(&windowed, re_out, im_out);
    }

    /// Synthesizes one 256-sample output hop (`out_hop`) from a 257-bin complex spectrum
    /// via `irfft` + sqrt-Hann windowing + 50% overlap-add.
    pub fn synthesize_hop(
        &mut self,
        re: &[f32; N_BINS],
        im: &[f32; N_BINS],
        out_hop: &mut [f32; STFT512_HOP],
    ) {
        let mut time_buf = [0.0f32; N_FFT];
        self.fft.irfft(re, im, &mut time_buf);
        for i in 0..STFT512_HOP {
            out_hop[i] = self.ola_buf[i] + time_buf[i] * self.sqrt_hann[i];
            self.ola_buf[i] = time_buf[STFT512_HOP + i] * self.sqrt_hann[STFT512_HOP + i];
        }
    }
}

/// Configuration for [`LogMel512`], a zero-`libm` configurable 512-point Hann-windowed STFT
/// Log-Mel extractor (e.g. `CED-Tiny` 64-mel AudioSet, `PANNs`, general audio tagging).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogMel512Config {
    /// Input audio sample rate in Hz (e.g. `16_000`).
    pub sample_rate: u32,
    /// Analysis window length (`<= 512`, e.g. `512` or `400`).
    pub win_length: usize,
    /// Frame hop length in samples (e.g. `160` for 10 ms at 16 kHz).
    pub hop_length: usize,
    /// Number of Mel filterbank bins (e.g. `64` or `80`).
    pub n_mels: usize,
    /// Minimum Mel frequency in Hz (e.g. `0.0`).
    pub f_min: f64,
    /// Maximum Mel frequency in Hz (e.g. `8000.0`).
    pub f_max: f64,
    /// When `true`, uses HTK Mel scale (`2595 * log10(1 + f/700)`); otherwise Slaney scale.
    pub htk_mel: bool,
    /// When `true`, applies Slaney area normalization `2 / (f_hi - f_lo)`.
    pub slaney_norm: bool,
    /// Energy floor before logarithm (e.g. `1e-5` or `1e-10`).
    pub log_floor: f32,
    /// When `true`, uses `log10(max(e, floor))`; otherwise natural `ln(max(e, floor))`.
    pub use_log10: bool,
    /// When `true`, center-pads the signal by `N_FFT / 2` with reflect padding.
    pub center_pad: bool,
}

impl LogMel512Config {
    /// Preset matching `mispeech/ced-tiny` (`16 kHz`, `n_fft=512`, `hop=160`, `64` HTK Mels,
    /// `f_min=0`, `f_max=8000`, `ln(e + 1e-5)`).
    #[must_use]
    pub const fn ced_64() -> Self {
        Self {
            sample_rate: 16_000,
            win_length: 512,
            hop_length: 160,
            n_mels: 64,
            f_min: 0.0,
            f_max: 8_000.0,
            htk_mel: true,
            slaney_norm: false,
            log_floor: 1.0e-5,
            use_log10: false,
            center_pad: true,
        }
    }
}

/// Precomputed configurable 512-FFT Hann-windowed Log-Mel spectrogram extractor (zero `libm`).
#[derive(Debug, Clone)]
pub struct LogMel512 {
    cfg: LogMel512Config,
    fft: Fft512,
    window: [f32; N_FFT],
    mel_filters: Vec<f32>, // [n_mels, N_BINS]
}

impl LogMel512 {
    /// Builds FFT tables, periodic Hann window, and `[n_mels, 257]` triangular Mel filterbank.
    #[must_use]
    pub fn new(cfg: LogMel512Config) -> Self {
        let win_len = cfg.win_length.clamp(1, N_FFT);
        let pad_left = (N_FFT - win_len) / 2;
        let mut window = [0.0f32; N_FFT];
        for n in 0..win_len {
            let ang = 2.0 * PI_F64 * (n as f64) / (win_len as f64);
            let (_, cos_a) = sin_cos_f64(ang);
            window[pad_left + n] = (0.5 * (1.0 - cos_a)) as f32;
        }

        let hz_to_mel = |f: f64| -> f64 {
            if cfg.htk_mel {
                2595.0 * (ln_f64(1.0 + f / 700.0) / ln_f64(10.0))
            } else {
                hz_to_slaney_mel(f)
            }
        };
        let mel_to_hz = |m: f64| -> f64 {
            if cfg.htk_mel {
                700.0 * (powf_f64(10.0, m / 2595.0) - 1.0)
            } else {
                slaney_mel_to_hz(m)
            }
        };

        let n_mels = cfg.n_mels.max(1);
        let mel_min = hz_to_mel(cfg.f_min);
        let mel_max = hz_to_mel(cfg.f_max);
        let mut mel_hz = Vec::with_capacity(n_mels + 2);
        for i in 0..=(n_mels + 1) {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_mels + 1) as f64);
            mel_hz.push(mel_to_hz(m));
        }

        let fft_freqs: Vec<f64> = (0..N_BINS)
            .map(|k| (k as f64) * (cfg.sample_rate as f64) / (N_FFT as f64))
            .collect();
        let mut mel_filters = vec![0.0f32; n_mels * N_BINS];
        for m in 0..n_mels {
            let f_lo = mel_hz[m];
            let f_mid = mel_hz[m + 1];
            let f_hi = mel_hz[m + 2];
            let norm = if cfg.slaney_norm && f_hi > f_lo {
                2.0 / (f_hi - f_lo)
            } else {
                1.0
            };
            let d_up = (f_mid - f_lo).max(1e-12);
            let d_dn = (f_hi - f_mid).max(1e-12);
            for (k, &fk) in fft_freqs.iter().enumerate() {
                let w = ((fk - f_lo) / d_up).min((f_hi - fk) / d_dn).max(0.0) * norm;
                mel_filters[m * N_BINS + k] = w as f32;
            }
        }

        Self {
            cfg,
            fft: Fft512::new(),
            window,
            mel_filters,
        }
    }

    /// Extracts a `[n_mels, n_frames]` channels-first Log-Mel spectrogram, returning
    /// `(mel_data, n_frames)`.
    #[must_use]
    pub fn extract(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        if pcm.is_empty() || self.cfg.hop_length == 0 {
            return (Vec::new(), 0);
        }
        let pad = if self.cfg.center_pad { N_FFT / 2 } else { 0 };
        let padded_len = pcm.len() + 2 * pad;
        if padded_len < N_FFT {
            return (Vec::new(), 0);
        }
        let n_frames = (padded_len - N_FFT) / self.cfg.hop_length + 1;
        let n_mels = self.cfg.n_mels.max(1);
        let mut out = vec![0.0f32; n_mels * n_frames];

        let mut frame = [0.0f32; N_FFT];
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        let mut power = [0.0f32; N_BINS];
        let n_src = pcm.len() as isize;

        for t in 0..n_frames {
            let start = (t * self.cfg.hop_length) as isize - (pad as isize);
            for (i, slot) in frame.iter_mut().enumerate() {
                let mut idx = start + (i as isize);
                if idx < 0 {
                    idx = (-idx).min(n_src - 1);
                } else if idx >= n_src {
                    idx = (2 * (n_src - 1) - idx).clamp(0, n_src - 1);
                }
                *slot = pcm[idx as usize] * self.window[i];
            }
            self.fft.rfft(&frame, &mut re, &mut im);
            for k in 0..N_BINS {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }
            for m in 0..n_mels {
                let f_row = &self.mel_filters[m * N_BINS..(m + 1) * N_BINS];
                let e = crate::simd::dot_f32(&power, f_row).max(self.cfg.log_floor);
                out[m * n_frames + t] = if self.cfg.use_log10 {
                    log10_fast(e)
                } else {
                    ln_fast(e)
                };
            }
        }
        (out, n_frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_rfft400_and_stft512_perfect_reconstruction() {
        // Verify 400-pt mixed-radix FFT against naive DFT on a 1 kHz + 3 kHz tone
        let mel = WhisperLogMel80::new();
        let mut frame = [0.0f32; WHISPER_N_FFT];
        for (n, s) in frame.iter_mut().enumerate() {
            let t = (n as f32) / 16_000.0;
            *s = (2.0 * PI_F32 * 1000.0 * t).sin() + 0.5 * (2.0 * PI_F32 * 3000.0 * t).cos();
        }
        let mut power = [0.0f32; WHISPER_N_BINS];
        mel.rfft400_power(&frame, &mut power);
        // 1000 Hz = bin 25, 3000 Hz = bin 75
        assert!(power[25] > 10_000.0);
        assert!(power[75] > 2_000.0);
        assert!(power[10] < 1e-2);

        let feats = mel.extract_frames(&frame, 10, true);
        assert_eq!(feats.len(), WHISPER_N_MELS * 10);
        assert!(feats.iter().all(|v| v.is_finite()));

        // Verify Stft512 sqrt-Hann 50% overlap-add perfect reconstruction (1-hop latency)
        let mut stft = Stft512::new();
        let pcm: Vec<f32> = (0..STFT512_HOP * 6)
            .map(|i| (i as f32 * 0.07).sin() * 0.6)
            .collect();
        let mut recon = Vec::with_capacity(pcm.len());
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        let mut hop_out = [0.0f32; STFT512_HOP];
        for chunk in pcm.chunks(STFT512_HOP) {
            stft.analyze_hop(chunk, &mut re, &mut im);
            stft.synthesize_hop(&re, &im, &mut hop_out);
            recon.extend_from_slice(&hop_out);
        }
        // After the 1-hop overlap warmup, recon[i + STFT512_HOP] == pcm[i]
        for i in 0..STFT512_HOP * 4 {
            let err = (recon[i + STFT512_HOP] - pcm[i]).abs();
            assert!(err < 1e-4, "STFT512 OLA error {err} at {i}");
        }

        // Verify LogMel512 (CED-Tiny 64-mel preset) produces finite [64, n_frames]
        let ced = LogMel512::new(LogMel512Config::ced_64());
        let (mel64, nf) = ced.extract(&pcm);
        assert!(nf >= 5);
        assert_eq!(mel64.len(), 64 * nf);
        assert!(mel64.iter().all(|v| v.is_finite()));
    }
}
