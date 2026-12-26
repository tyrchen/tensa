//! Pure-Rust 16 kHz Kaldi Povey 80-bin Filterbank for `CAMPPlus` speaker encoding
//! (`clade:DES-526`).
//!
//! Matches Kaldi `ExtractWindow` (DC offset removal, `0.97` preemphasis, symmetric Povey window,
//! 512-point radix-2 FFT power spectrum, Kaldi Mel scale `1127 * ln(1 + f / 700)`, and utterance
//! mean normalization) with zero external FFT crate dependencies so `tensa-ops` stays lightweight.
#![forbid(unsafe_code)]

use std::{f64::consts::PI, sync::LazyLock};

use tensa_core::{BackendError, Result};

/// Input sample rate for Kaldi filterbank extraction (`16000` Hz).
pub const CAMP_FBANK_SAMPLE_RATE: u32 = 16_000;
/// Frame window length in samples (`25 ms @ 16 kHz = 400`).
pub const CAMP_FBANK_FRAME_LEN: usize = 400;
/// Frame hop length in samples (`10 ms @ 16 kHz = 160`).
pub const CAMP_FBANK_FRAME_SHIFT: usize = 160;
/// Power-of-two FFT length (`512`).
pub const CAMP_FBANK_FFT_LEN: usize = 512;
/// One-sided RFFT bin count (`512 / 2 + 1 = 257`).
pub const CAMP_FBANK_FREQ_BINS: usize = CAMP_FBANK_FFT_LEN / 2 + 1;
/// Number of Kaldi Mel bins (`80`).
pub const CAMP_FBANK_NUM_MELS: usize = 80;
/// Kaldi preemphasis coefficient (`0.97`).
pub const CAMP_FBANK_PREEMPH: f64 = 0.97;
/// Kaldi energy floor (`f32::EPSILON`).
pub const CAMP_FBANK_MEL_FLOOR: f64 = 1.192_092_955_078_125e-7;

static POVEY_WINDOW_400: LazyLock<Vec<f64>> = LazyLock::new(|| povey_window(CAMP_FBANK_FRAME_LEN));
static KALDI_MEL_FILTERS_80: LazyLock<Vec<f64>> = LazyLock::new(|| {
    kaldi_mel_filter_bank(
        CAMP_FBANK_FREQ_BINS,
        CAMP_FBANK_NUM_MELS,
        20.0,
        f64::from(CAMP_FBANK_SAMPLE_RATE) / 2.0,
        CAMP_FBANK_SAMPLE_RATE,
    )
});
static KALDI_MEL_SUPPORT_80: LazyLock<Vec<(usize, usize)>> = LazyLock::new(|| {
    KALDI_MEL_FILTERS_80
        .as_chunks::<CAMP_FBANK_FREQ_BINS>()
        .0
        .iter()
        .map(|row| {
            let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = row
                .iter()
                .rposition(|&w| w != 0.0)
                .map_or(first, |last| last + 1);
            (first, end)
        })
        .collect()
});

/// Utterance-mean-normalized `CAMPPlus` filterbank matrix of shape `[1, num_frames, 80]`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CampPlusFbank {
    /// Row-major `f32` values of length `num_frames * num_mels`.
    pub data: Vec<f32>,
    /// Number of extracted time frames (`T`).
    pub num_frames: usize,
    /// Number of Mel bins (`80`).
    pub num_mels: usize,
}

/// Computes `campplus_fbank`: 80-bin Kaldi Povey log-Mel filterbank followed by utterance-level
/// cepstral mean normalization (`feat - mean(feat, axis=0)`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `audio_16k` has fewer than 400 samples (25 ms) or
/// contains non-finite values.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn campplus_fbank(audio_16k: &[f32]) -> Result<CampPlusFbank> {
    if audio_16k.len() < CAMP_FBANK_FRAME_LEN {
        return Err(BackendError::InvalidArgs {
            kernel: "campplus_fbank",
            reason: format!(
                "16 kHz audio length {} is shorter than 1 frame ({CAMP_FBANK_FRAME_LEN} samples)",
                audio_16k.len()
            ),
        });
    }
    if audio_16k.iter().any(|s| !s.is_finite()) {
        return Err(BackendError::InvalidArgs {
            kernel: "campplus_fbank",
            reason: "16 kHz audio contains NaN or Inf".to_owned(),
        });
    }

    let num_frames = 1 + (audio_16k.len() - CAMP_FBANK_FRAME_LEN) / CAMP_FBANK_FRAME_SHIFT;
    let window = &*POVEY_WINDOW_400;
    let mel_filters = &*KALDI_MEL_FILTERS_80;
    let mel_support = &*KALDI_MEL_SUPPORT_80;

    let mut frame_buf = [0.0_f64; CAMP_FBANK_FRAME_LEN];
    let mut fft_re = [0.0_f64; CAMP_FBANK_FFT_LEN];
    let mut fft_im = [0.0_f64; CAMP_FBANK_FFT_LEN];
    let mut power_spec = [0.0_f64; CAMP_FBANK_FREQ_BINS];
    let mut out = Vec::with_capacity(num_frames.saturating_mul(CAMP_FBANK_NUM_MELS));

    for frame_idx in 0..num_frames {
        let start = frame_idx.saturating_mul(CAMP_FBANK_FRAME_SHIFT);
        let raw_slice = audio_16k
            .get(start..start.saturating_add(CAMP_FBANK_FRAME_LEN))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "campplus_fbank",
                reason: "fbank frame slice out of bounds".to_owned(),
            })?;

        let mut sum = 0.0_f64;
        for (dst, &s) in frame_buf.iter_mut().zip(raw_slice.iter()) {
            let val = f64::from(s);
            *dst = val;
            sum += val;
        }
        let mean = sum / (CAMP_FBANK_FRAME_LEN as f64);
        for sample in &mut frame_buf {
            *sample -= mean;
        }

        fft_re.fill(0.0);
        fft_im.fill(0.0);
        if let (Some(&first_val), Some(&w0), Some(dst0)) =
            (frame_buf.first(), window.first(), fft_re.first_mut())
        {
            *dst0 = first_val * (1.0 - CAMP_FBANK_PREEMPH) * w0;
        }
        for n in 1..CAMP_FBANK_FRAME_LEN {
            if let (Some(&curr), Some(&prev), Some(&win), Some(dst)) = (
                frame_buf.get(n),
                frame_buf.get(n - 1),
                window.get(n),
                fft_re.get_mut(n),
            ) {
                *dst = (curr - CAMP_FBANK_PREEMPH * prev) * win;
            }
        }

        fft_radix2_512(&mut fft_re, &mut fft_im);
        for k in 0..CAMP_FBANK_FREQ_BINS {
            let re = fft_re.get(k).copied().unwrap_or(0.0);
            let im = fft_im.get(k).copied().unwrap_or(0.0);
            if let Some(p_slot) = power_spec.get_mut(k) {
                *p_slot = re.mul_add(re, im * im);
            }
        }

        for (mel_row, &(first, end)) in mel_filters
            .as_chunks::<CAMP_FBANK_FREQ_BINS>()
            .0
            .iter()
            .zip(mel_support.iter())
        {
            let mut energy = 0.0_f64;
            let weights = mel_row.get(first..end).unwrap_or_default();
            let powers = power_spec.get(first..end).unwrap_or_default();
            for (&w, &p) in weights.iter().zip(powers.iter()) {
                energy = w.mul_add(p, energy);
            }
            out.push(energy.max(CAMP_FBANK_MEL_FLOOR).ln() as f32);
        }
    }

    // Utterance cepstral mean normalization (CMN).
    let inv_t = 1.0_f32 / (num_frames as f32);
    let mut means = [0.0_f32; CAMP_FBANK_NUM_MELS];
    for row in out.as_chunks::<CAMP_FBANK_NUM_MELS>().0 {
        for (m, &v) in means.iter_mut().zip(row.iter()) {
            *m += v;
        }
    }
    for m in &mut means {
        *m *= inv_t;
    }
    for row in out.as_chunks_mut::<CAMP_FBANK_NUM_MELS>().0 {
        for (v, &m) in row.iter_mut().zip(means.iter()) {
            *v -= m;
        }
    }

    Ok(CampPlusFbank {
        data: out,
        num_frames,
        num_mels: CAMP_FBANK_NUM_MELS,
    })
}

#[allow(clippy::cast_precision_loss)]
fn povey_window(len: usize) -> Vec<f64> {
    let denom = (len.saturating_sub(1)) as f64;
    (0..len)
        .map(|n| {
            let a = 2.0 * PI * (n as f64) / denom;
            (0.5 - 0.5 * a.cos()).powf(0.85)
        })
        .collect()
}

fn hz_to_kaldi_mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

#[allow(clippy::cast_precision_loss)]
fn kaldi_mel_filter_bank(
    num_fft_bins: usize,
    num_mels: usize,
    low_freq: f64,
    high_freq: f64,
    sample_rate: u32,
) -> Vec<f64> {
    let mel_low = hz_to_kaldi_mel(low_freq);
    let mel_high = hz_to_kaldi_mel(high_freq);
    let mel_delta = (mel_high - mel_low) / ((num_mels + 1) as f64);
    let fft_bin_width = f64::from(sample_rate) / ((num_fft_bins.saturating_sub(1) * 2) as f64);

    let mut bank = vec![0.0_f64; num_mels * num_fft_bins];
    for m in 0..num_mels {
        let left_mel = mel_low + (m as f64) * mel_delta;
        let center_mel = mel_low + ((m + 1) as f64) * mel_delta;
        let right_mel = mel_low + ((m + 2) as f64) * mel_delta;
        for k in 0..num_fft_bins {
            let freq = (k as f64) * fft_bin_width;
            let mel = hz_to_kaldi_mel(freq);
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let w = up.min(down).max(0.0);
            if let Some(slot) = bank.get_mut(m * num_fft_bins + k) {
                *slot = w;
            }
        }
    }
    bank
}

/// In-place iterative Cooley-Tukey radix-2 FFT for `N = 512`.
#[allow(clippy::cast_precision_loss)]
fn fft_radix2_512(re: &mut [f64; CAMP_FBANK_FFT_LEN], im: &mut [f64; CAMP_FBANK_FFT_LEN]) {
    let n = CAMP_FBANK_FFT_LEN;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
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
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0usize;
        while start < n {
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
