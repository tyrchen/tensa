//! Zero-`libm` pure-Rust audio DSP microkernels: 512-point radix-2 FFT/RFFT/IRFFT, 16 kHz Kaldi
//! Povey 80-bin log-Mel filterbank, speech RMS auto-gain, and energy-based silence trimming
//! (`clade:DES-605`).

use core::{f32::consts::PI as PI_F32, f64::consts::PI as PI_F64};

pub use crate::audio_whisper::{
    LogMel512, LogMel512Config, STFT512_HOP, Stft512, WHISPER_HOP_LENGTH, WHISPER_N_BINS,
    WHISPER_N_FFT, WHISPER_N_MELS, WHISPER_SAMPLE_RATE, WhisperLogMel80,
};
use crate::math::{ln_f64, powf_f64, sin_cos_f64, sin_cos_fast};

/// Standard 512-point FFT length (`2^9`).
pub const N_FFT: usize = 512;
/// Positive real-FFT frequency bins (`N_FFT / 2 + 1 = 257`).
pub const N_BINS: usize = N_FFT / 2 + 1;

/// Standard Kaldi 16 kHz sample rate.
pub const KALDI_SAMPLE_RATE: u32 = 16_000;
/// Standard Kaldi 25 ms frame length at 16 kHz (`400` samples).
pub const KALDI_FRAME_LEN: usize = 400;
/// Standard Kaldi 10 ms frame shift at 16 kHz (`160` samples).
pub const KALDI_FRAME_SHIFT: usize = 160;
/// Standard Kaldi 80 Mel bins.
pub const KALDI_NUM_MELS: usize = 80;
/// Standard Kaldi preemphasis coefficient (`0.97`).
pub const KALDI_PREEMPH: f64 = 0.97;
/// Standard Kaldi Mel energy floor (`f32::EPSILON`).
pub const KALDI_MEL_FLOOR: f64 = 1.192_092_955_078_125e-7;

/// Precomputed radix-2 twiddle and bit-reversal tables for 512-point `f32` FFT.
#[derive(Debug, Clone)]
pub struct Fft512 {
    bitrev: [u16; N_FFT],
    tw_re: [f32; N_FFT / 2],
    tw_im: [f32; N_FFT / 2],
}

impl Default for Fft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fft512 {
    /// Precomputes bit-reversal indices and `exp(-i * 2*pi*k / 512)` twiddle factors.
    #[must_use]
    pub fn new() -> Self {
        let mut bitrev = [0u16; N_FFT];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..9 {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *slot = r as u16;
        }
        let mut tw_re = [0.0f32; N_FFT / 2];
        let mut tw_im = [0.0f32; N_FFT / 2];
        for k in 0..(N_FFT / 2) {
            let ang = -2.0 * PI_F32 * (k as f32) / (N_FFT as f32);
            let (s, c) = sin_cos_fast(ang);
            tw_re[k] = c;
            tw_im[k] = s;
        }
        Self {
            bitrev,
            tw_re,
            tw_im,
        }
    }

    fn fft_inplace(&self, re: &mut [f32; N_FFT], im: &mut [f32; N_FFT], inverse: bool) {
        for (i, &rev) in self.bitrev.iter().enumerate() {
            let j = usize::from(rev);
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let im_sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut len = 2usize;
        while len <= N_FFT {
            let half = len >> 1;
            let step = N_FFT / len;
            let mut start = 0usize;
            while start < N_FFT {
                let mut tw_idx = 0usize;
                for j in 0..half {
                    let wr = self.tw_re[tw_idx];
                    let wi = self.tw_im[tw_idx] * im_sign;
                    let u_idx = start + j;
                    let v_idx = u_idx + half;
                    let vr = re[v_idx];
                    let vi = im[v_idx];
                    let tr = wr * vr - wi * vi;
                    let ti = wr * vi + wi * vr;
                    let ur = re[u_idx];
                    let ui = im[u_idx];
                    re[u_idx] = ur + tr;
                    im[u_idx] = ui + ti;
                    re[v_idx] = ur - tr;
                    im[v_idx] = ui - ti;
                    tw_idx += step;
                }
                start += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / (N_FFT as f32);
            for i in 0..N_FFT {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    /// Forward 512-point real FFT (`[512] -> ([257], [257])`).
    pub fn rfft(
        &self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_BINS],
        out_im: &mut [f32; N_BINS],
    ) {
        let mut re = *input;
        let mut im = [0.0f32; N_FFT];
        self.fft_inplace(&mut re, &mut im, false);
        out_re.copy_from_slice(&re[..N_BINS]);
        out_im.copy_from_slice(&im[..N_BINS]);
    }

    /// Inverse 512-point Hermitian-symmetric real FFT (`([257], [257]) -> [512]`).
    pub fn irfft(&self, in_re: &[f32; N_BINS], in_im: &[f32; N_BINS], output: &mut [f32; N_FFT]) {
        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        re[..N_BINS].copy_from_slice(in_re);
        im[..N_BINS].copy_from_slice(in_im);
        for k in 1..(N_FFT / 2) {
            re[N_FFT - k] = in_re[k];
            im[N_FFT - k] = -in_im[k];
        }
        self.fft_inplace(&mut re, &mut im, true);
        output.copy_from_slice(&re);
    }
}

/// In-place high-precision zero-`libm` iterative Cooley-Tukey radix-2 `f64` FFT for `N = 512`.
pub fn fft_radix2_512_f64(re: &mut [f64; N_FFT], im: &mut [f64; N_FFT]) {
    let mut j = 0usize;
    for i in 1..N_FFT {
        let mut bit = N_FFT >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= N_FFT {
        let half = len >> 1;
        let angle = -2.0 * PI_F64 / (len as f64);
        let (wlen_im, wlen_re) = sin_cos_f64(angle);
        let mut start = 0usize;
        while start < N_FFT {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let ur = re[u_idx];
                let ui = im[u_idx];
                let vr = re[v_idx];
                let vi = im[v_idx];
                let tr = w_re * vr - w_im * vi;
                let ti = w_re * vi + w_im * vr;
                re[u_idx] = ur + tr;
                im[u_idx] = ui + ti;
                re[v_idx] = ur - tr;
                im[v_idx] = ui - ti;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Precomputed 16 kHz Kaldi Povey 80-bin log-Mel filterbank extractor (zero `libm`).
///
/// Matches Kaldi `ExtractWindow` (DC offset removal, `0.97` preemphasis, symmetric Povey window,
/// 512-point radix-2 FFT power spectrum, Kaldi Mel scale `1127 * ln(1 + f / 700)`, and optional
/// utterance cepstral mean normalization).
#[derive(Debug, Clone)]
pub struct KaldiFbank80 {
    window: [f64; KALDI_FRAME_LEN],
    mel_filters: Vec<f64>,
    mel_support: [(usize, usize); KALDI_NUM_MELS],
}

impl Default for KaldiFbank80 {
    fn default() -> Self {
        Self::new(20.0, f64::from(KALDI_SAMPLE_RATE) / 2.0)
    }
}

impl KaldiFbank80 {
    /// Builds a 16 kHz 80-bin Kaldi filterbank spanning `[low_freq, high_freq]` Hz.
    #[must_use]
    pub fn new(low_freq: f64, high_freq: f64) -> Self {
        let mut window = [0.0_f64; KALDI_FRAME_LEN];
        let denom = (KALDI_FRAME_LEN - 1) as f64;
        for (n, slot) in window.iter_mut().enumerate() {
            let a = 2.0 * PI_F64 * (n as f64) / denom;
            let (_, cos_a) = sin_cos_f64(a);
            *slot = powf_f64((0.5 - 0.5 * cos_a).max(0.0), 0.85);
        }

        let mel_low = hz_to_kaldi_mel(low_freq);
        let mel_high = hz_to_kaldi_mel(high_freq);
        let mel_delta = (mel_high - mel_low) / ((KALDI_NUM_MELS + 1) as f64);
        let fft_bin_width = f64::from(KALDI_SAMPLE_RATE) / (N_FFT as f64);

        let mut mel_filters = vec![0.0_f64; KALDI_NUM_MELS * N_BINS];
        let mut mel_support = [(0usize, 0usize); KALDI_NUM_MELS];
        for m in 0..KALDI_NUM_MELS {
            let left_mel = mel_low + (m as f64) * mel_delta;
            let center_mel = mel_low + ((m + 1) as f64) * mel_delta;
            let right_mel = mel_low + ((m + 2) as f64) * mel_delta;
            let mut first = N_BINS;
            let mut end = 0usize;
            for k in 0..N_BINS {
                let freq = (k as f64) * fft_bin_width;
                let mel = hz_to_kaldi_mel(freq);
                let up = (mel - left_mel) / (center_mel - left_mel);
                let down = (right_mel - mel) / (right_mel - center_mel);
                let w = up.min(down).max(0.0);
                mel_filters[m * N_BINS + k] = w;
                if w != 0.0 {
                    if first == N_BINS {
                        first = k;
                    }
                    end = k + 1;
                }
            }
            mel_support[m] = if first == N_BINS {
                (0, 0)
            } else {
                (first, end)
            };
        }

        Self {
            window,
            mel_filters,
            mel_support,
        }
    }

    /// Extracts `[num_frames, 80]` row-major log-Mel filterbank features from 16 kHz mono PCM.
    ///
    /// Returns `None` if `audio_16k.len() < 400` or contains non-finite values.
    #[must_use]
    pub fn extract(&self, audio_16k: &[f32], apply_cmn: bool) -> Option<(Vec<f32>, usize)> {
        if audio_16k.len() < KALDI_FRAME_LEN || audio_16k.iter().any(|s| !s.is_finite()) {
            return None;
        }
        let num_frames = 1 + (audio_16k.len() - KALDI_FRAME_LEN) / KALDI_FRAME_SHIFT;
        let mut frame_buf = [0.0_f64; KALDI_FRAME_LEN];
        let mut fft_re = [0.0_f64; N_FFT];
        let mut fft_im = [0.0_f64; N_FFT];
        let mut power_spec = [0.0_f64; N_BINS];
        let mut out = Vec::with_capacity(num_frames.saturating_mul(KALDI_NUM_MELS));

        for frame_idx in 0..num_frames {
            let start = frame_idx.saturating_mul(KALDI_FRAME_SHIFT);
            let raw_slice = audio_16k.get(start..start + KALDI_FRAME_LEN)?;

            let mut sum = 0.0_f64;
            for (dst, &s) in frame_buf.iter_mut().zip(raw_slice.iter()) {
                let val = f64::from(s);
                *dst = val;
                sum += val;
            }
            let mean = sum / (KALDI_FRAME_LEN as f64);
            for sample in &mut frame_buf {
                *sample -= mean;
            }

            fft_re.fill(0.0);
            fft_im.fill(0.0);
            fft_re[0] = frame_buf[0] * (1.0 - KALDI_PREEMPH) * self.window[0];
            for n in 1..KALDI_FRAME_LEN {
                fft_re[n] = (frame_buf[n] - KALDI_PREEMPH * frame_buf[n - 1]) * self.window[n];
            }

            fft_radix2_512_f64(&mut fft_re, &mut fft_im);
            for k in 0..N_BINS {
                let re = fft_re[k];
                let im = fft_im[k];
                power_spec[k] = re.mul_add(re, im * im);
            }

            for (mel_row, &(first, end)) in self
                .mel_filters
                .as_chunks::<N_BINS>()
                .0
                .iter()
                .zip(self.mel_support.iter())
            {
                let mut energy = 0.0_f64;
                for (&w, &p) in mel_row[first..end]
                    .iter()
                    .zip(power_spec[first..end].iter())
                {
                    energy = w.mul_add(p, energy);
                }
                out.push(ln_f64(energy.max(KALDI_MEL_FLOOR)) as f32);
            }
        }

        if apply_cmn {
            let inv_t = 1.0_f32 / (num_frames as f32);
            let mut means = [0.0_f32; KALDI_NUM_MELS];
            for row in out.as_chunks::<KALDI_NUM_MELS>().0 {
                for (m, &v) in means.iter_mut().zip(row.iter()) {
                    *m += v;
                }
            }
            for m in &mut means {
                *m *= inv_t;
            }
            for row in out.as_chunks_mut::<KALDI_NUM_MELS>().0 {
                for (v, &m) in row.iter_mut().zip(means.iter()) {
                    *v -= m;
                }
            }
        }

        Some((out, num_frames))
    }
}

#[inline]
fn hz_to_kaldi_mel(hz: f64) -> f64 {
    1127.0 * ln_f64(1.0 + hz / 700.0)
}

/// Applies safe RMS auto-gain to quiet speech (`5e-4 < rms < 0.03`) so low-level microphones
/// stay well above log-mel floors. Silence and normal speech return `None`.
#[must_use]
pub fn apply_auto_gain(pcm: &[f32]) -> Option<Vec<f32>> {
    if pcm.is_empty() {
        return None;
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in pcm {
        sum_sq += f64::from(s) * f64::from(s);
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    let rms = (sum_sq / (pcm.len() as f64)).sqrt() as f32;
    if rms <= 5.0e-4 || rms >= 0.03 || peak <= 1.0e-6 {
        return None;
    }
    let gain = (0.06 / rms).min(0.95 / peak).min(40.0);
    if gain <= 1.05 {
        return None;
    }
    Some(pcm.iter().map(|&s| (s * gain).clamp(-1.0, 1.0)).collect())
}

/// Trims leading and trailing low-energy silence frames with a configurable padding margin.
#[must_use]
pub fn trim_silence(pcm: &[f32], sample_rate: u32, pad_ms: u32) -> &[f32] {
    if pcm.is_empty() || sample_rate == 0 {
        return pcm;
    }
    let frame_len = ((sample_rate as usize) / 50).max(1);
    let mut max_rms = 0.0f32;
    for chunk in pcm.chunks(frame_len) {
        let mut s2 = 0.0f32;
        for &v in chunk {
            s2 += v * v;
        }
        let rms = (s2 / (chunk.len() as f32)).sqrt();
        if rms > max_rms {
            max_rms = rms;
        }
    }
    let thresh = (max_rms * 0.08).max(0.002);
    let mut first_active = None;
    let mut last_active = 0usize;
    for (idx, chunk) in pcm.chunks(frame_len).enumerate() {
        let mut s2 = 0.0f32;
        for &v in chunk {
            s2 += v * v;
        }
        let rms = (s2 / (chunk.len() as f32)).sqrt();
        if rms >= thresh {
            if first_active.is_none() {
                first_active = Some(idx * frame_len);
            }
            last_active = ((idx + 1) * frame_len).min(pcm.len());
        }
    }
    let Some(start) = first_active else {
        return pcm;
    };
    let pad = ((sample_rate as usize) * (pad_ms as usize)) / 1000;
    let s0 = start.saturating_sub(pad);
    let s1 = (last_active + pad).min(pcm.len());
    &pcm[s0..s1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfft_irfft_roundtrip_and_kaldi_fbank_cmn() {
        let fft = Fft512::new();
        let mut x = [0.0f32; N_FFT];
        for (i, slot) in x.iter_mut().enumerate() {
            let t = i as f32 / N_FFT as f32;
            *slot = (2.0 * PI_F32 * 7.0 * t).cos() + 0.5 * (2.0 * PI_F32 * 31.0 * t).sin() - 0.25;
        }
        let mut re = [0.0f32; N_BINS];
        let mut im = [0.0f32; N_BINS];
        let mut y = [0.0f32; N_FFT];
        fft.rfft(&x, &mut re, &mut im);
        fft.irfft(&re, &im, &mut y);
        let max_err = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "roundtrip max_err={max_err}");

        let fbank = KaldiFbank80::default();
        let pcm: Vec<f32> = (0..1600)
            .map(|i| (2.0 * PI_F32 * 440.0 * (i as f32) / 16_000.0).sin() * 0.25)
            .collect();
        let extracted = fbank.extract(&pcm, true);
        assert!(extracted.is_some());
        if let Some((feats, frames)) = extracted {
            assert_eq!(frames, 8);
            assert_eq!(feats.len(), 8 * 80);
            // CMN guarantees per-bin mean is ~0
            for bin in 0..80 {
                let m: f32 = (0..frames).map(|t| feats[t * 80 + bin]).sum::<f32>() / frames as f32;
                assert!(m.abs() < 1e-5, "cmn bin {bin} mean={m}");
            }
        }
    }
}
