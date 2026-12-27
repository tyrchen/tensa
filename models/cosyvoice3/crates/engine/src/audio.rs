//! Audio decoding, boundary validation, resampling, Matcha 24 kHz 80-bin Mel extraction,
//! Whisper 16 kHz 128-bin log-Mel extraction, and 24 kHz PCM16 WAV encoding (`clade:DES-526`).
#![forbid(unsafe_code)]

use std::{f64::consts::PI, io::Cursor, sync::LazyLock};

use hound::{SampleFormat, WavSpec, WavWriter};
use realfft::RealFftPlanner;
use rubato::{Fft, FixedSync, Resampler as _, audioadapter_buffers::direct::InterleavedSlice};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, formats::FormatOptions, io::MediaSourceStream,
    meta::MetadataOptions, probe::Hint,
};

use crate::{
    config::{COSYVOICE3_SAMPLE_RATE, MelConfig},
    error::{CosyVoice3Error, Result},
};

/// Maximum raw reference audio payload size (`20 MiB`).
pub const MAX_REF_AUDIO_BYTES: usize = 20 * 1024 * 1024;
/// Minimum reference audio duration in seconds (`1.0 s`).
pub const MIN_REF_AUDIO_SECS: f32 = 1.0;
/// Maximum reference audio duration in seconds (`30.0 s`).
pub const MAX_REF_AUDIO_SECS: f32 = 30.0;
/// Minimum RMS energy floor to reject dead-silent reference clips.
pub const MIN_REF_AUDIO_RMS: f32 = 1e-4;

/// Whisper 128-bin log-mel parameters (`speech_tokenizer_v3`).
pub const WHISPER_SR: u32 = 16_000;
/// Whisper STFT FFT window size (`400` samples = 25 ms @ 16 kHz).
pub const WHISPER_N_FFT: usize = 400;
/// Whisper STFT hop size (`160` samples = 10 ms @ 16 kHz -> 100 Hz mel).
pub const WHISPER_HOP: usize = 160;
/// Whisper Mel bin count (`128`).
pub const WHISPER_N_MELS: usize = 128;

static WHISPER_MEL_FB_128: LazyLock<Vec<f64>> =
    LazyLock::new(|| slaney_mel_filterbank(WHISPER_SR, WHISPER_N_FFT, WHISPER_N_MELS, 0.0, 8000.0));
static MATCHA_MEL_FB_80: LazyLock<Vec<f64>> =
    LazyLock::new(|| slaney_mel_filterbank(COSYVOICE3_SAMPLE_RATE, 1920, 80, 0.0, 12_000.0));

/// Decoded mono `f32` audio with sample rate metadata.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    /// Mono PCM samples normalized to `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Source sample rate in Hz.
    pub sample_rate: u32,
}

/// Decodes arbitrary WAV/FLAC/MP3/OGG/AAC bytes into mono `f32` samples with strict size bounds.
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Validation`] if `bytes` is empty or exceeds [`MAX_REF_AUDIO_BYTES`],
/// or [`CosyVoice3Error::Audio`] on decode failure.
pub fn decode_audio_bytes(bytes: &[u8]) -> Result<DecodedAudio> {
    if bytes.is_empty() || bytes.len() > MAX_REF_AUDIO_BYTES {
        return Err(CosyVoice3Error::validation(
            "ref_audio",
            format!(
                "audio byte length {} must be in 1..={MAX_REF_AUDIO_BYTES}",
                bytes.len()
            ),
        ));
    }

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| CosyVoice3Error::Audio(format!("failed to probe audio container: {e}")))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| CosyVoice3Error::Audio("audio stream has no default track".to_owned()))?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| CosyVoice3Error::Audio("missing sample_rate metadata".to_owned()))?;
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(CosyVoice3Error::validation(
            "ref_audio",
            format!("unsupported audio sample_rate {sample_rate} Hz (expected 8000..=192000)"),
        ));
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| CosyVoice3Error::Audio(format!("failed to open audio decoder: {e}")))?;

    let mut mono = Vec::new();
    let max_samples = (sample_rate as usize).saturating_mul(60);
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(CosyVoice3Error::Audio(format!("decode failed: {e}"))),
        };
        let spec = *decoded.spec();
        let pkt_channels = spec.channels.count().max(1);
        let mut sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let interleaved = sbuf.samples();
        if pkt_channels <= 1 {
            mono.extend_from_slice(interleaved);
        } else {
            #[allow(clippy::cast_precision_loss)]
            let inv = 1.0_f32 / (pkt_channels as f32);
            for frame in interleaved.chunks(pkt_channels) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv);
            }
        }
        if mono.len() > max_samples {
            return Err(CosyVoice3Error::validation(
                "ref_audio",
                "reference audio exceeds hard 60 s decode cap",
            ));
        }
    }

    if mono.is_empty() {
        return Err(CosyVoice3Error::Audio(
            "decoded audio contains 0 samples".to_owned(),
        ));
    }
    Ok(DecodedAudio {
        samples: mono,
        sample_rate,
    })
}

/// Validates reference audio bounds (`1.0 s..=30.0 s`, finite samples, non-silent RMS).
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Validation`] if duration, finiteness, or RMS checks fail.
#[allow(clippy::cast_precision_loss)]
pub fn validate_reference_audio(audio: &DecodedAudio) -> Result<()> {
    if audio.sample_rate == 0 || audio.samples.is_empty() {
        return Err(CosyVoice3Error::validation(
            "ref_audio",
            "audio sample_rate and length must be > 0",
        ));
    }
    let secs = (audio.samples.len() as f32) / (audio.sample_rate as f32);
    if !(MIN_REF_AUDIO_SECS..=MAX_REF_AUDIO_SECS).contains(&secs) {
        return Err(CosyVoice3Error::validation(
            "ref_audio",
            format!(
                "reference audio duration {secs:.2}s must be in \
                 {MIN_REF_AUDIO_SECS}..={MAX_REF_AUDIO_SECS}s"
            ),
        ));
    }
    if audio.samples.iter().any(|s| !s.is_finite()) {
        return Err(CosyVoice3Error::validation(
            "ref_audio",
            "reference audio contains NaN or Inf",
        ));
    }
    let rms = ((audio
        .samples
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>())
        / (audio.samples.len() as f64))
        .sqrt() as f32;
    if rms < MIN_REF_AUDIO_RMS {
        return Err(CosyVoice3Error::validation(
            "ref_audio",
            format!("reference audio RMS {rms:.2e} is below silence floor {MIN_REF_AUDIO_RMS:.1e}"),
        ));
    }
    Ok(())
}

/// Resamples mono `f32` audio from `from_sr` to `to_sr` using FFT resampling (`rubato`).
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Audio`] if resampling fails.
pub fn resample_mono(samples: &[f32], from_sr: u32, to_sr: u32) -> Result<Vec<f32>> {
    if from_sr == to_sr || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let chunk = 1024usize.min(samples.len().max(64));
    let mut resampler =
        Fft::<f32>::new(from_sr as usize, to_sr as usize, chunk, 1, FixedSync::Input)
            .map_err(|e| CosyVoice3Error::Audio(format!("resampler init failed: {e}")))?;
    let input_adapter = InterleavedSlice::new(samples, 1, samples.len())
        .map_err(|e| CosyVoice3Error::Audio(format!("resampler input failed: {e}")))?;
    let out_buf = resampler
        .process_all(&input_adapter, samples.len(), None)
        .map_err(|e| CosyVoice3Error::Audio(format!("resample failed: {e}")))?;
    Ok(out_buf.take_data())
}

/// Computes Whisper-compatible 128-bin log-Mel spectrogram `[128, T]` from `16 kHz` audio
/// (matching `s3tokenizer.utils.log_mel_spectrogram`).
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Audio`] if `audio_16k` is empty.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn whisper_log_mel_128(audio_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
    if audio_16k.is_empty() {
        return Err(CosyVoice3Error::Audio(
            "cannot compute whisper mel on empty audio".to_owned(),
        ));
    }
    let pad = WHISPER_N_FFT / 2;
    let padded = reflect_pad_1d(audio_16k, pad, pad);
    let n_frames = (padded.len().saturating_sub(WHISPER_N_FFT)) / WHISPER_HOP;
    if n_frames == 0 {
        return Err(CosyVoice3Error::Audio(
            "audio too short for whisper mel".to_owned(),
        ));
    }

    let window = hann_periodic(WHISPER_N_FFT);
    let fb = &*WHISPER_MEL_FB_128;
    let n_bins = WHISPER_N_FFT / 2 + 1;
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(WHISPER_N_FFT);
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();

    // Output layout [128, n_frames]
    let mut mel = vec![0.0_f64; WHISPER_N_MELS * n_frames];
    let mut max_val = f64::NEG_INFINITY;
    let mut power = vec![0.0_f64; n_bins];

    for t in 0..n_frames {
        let start = t * WHISPER_HOP;
        for i in 0..WHISPER_N_FFT {
            fft_in[i] = f64::from(padded[start + i]) * window[i];
        }
        r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut scratch)
            .map_err(|e| CosyVoice3Error::Audio(format!("whisper RFFT failed: {e}")))?;
        for (p, c) in power.iter_mut().zip(fft_out.iter()) {
            *p = c.re.mul_add(c.re, c.im * c.im);
        }
        for m in 0..WHISPER_N_MELS {
            let row = &fb[m * n_bins..(m + 1) * n_bins];
            let mut acc = 0.0_f64;
            for (&w, &p) in row.iter().zip(power.iter()) {
                acc = w.mul_add(p, acc);
            }
            let log10 = acc.max(1e-10).log10();
            if log10 > max_val {
                max_val = log10;
            }
            mel[m * n_frames + t] = log10;
        }
    }

    let floor = max_val - 8.0;
    let out: Vec<f32> = mel
        .into_iter()
        .map(|v| ((v.max(floor) + 4.0) / 4.0) as f32)
        .collect();
    Ok((out, n_frames))
}

/// Computes Matcha 24 kHz 80-bin log-Mel spectrogram `[T, 80]` (`n_fft=1920, hop=480, win=1920,
/// center=False` with manual `(n_fft - hop) / 2` reflection padding matching `matcha.utils.audio`).
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Audio`] if `audio_24k` is empty.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn matcha_mel_24k(audio_24k: &[f32], cfg: &MelConfig) -> Result<(Vec<f32>, usize)> {
    if audio_24k.is_empty() {
        return Err(CosyVoice3Error::Audio(
            "cannot compute 24k mel on empty audio".to_owned(),
        ));
    }
    let n_fft = cfg.n_fft;
    let hop = cfg.hop_size;
    let n_mels = cfg.num_mels;
    let pad = (n_fft.saturating_sub(hop)) / 2;
    let padded = reflect_pad_1d(audio_24k, pad, pad);
    if padded.len() < n_fft {
        return Err(CosyVoice3Error::Audio(
            "audio too short for 24k mel".to_owned(),
        ));
    }
    let n_frames = (padded.len() - n_fft) / hop + 1;

    let window = hann_periodic(n_fft);
    let n_bins = n_fft / 2 + 1;
    let owned_fb;
    let fb: &[f64] = if n_fft == 1920 && n_mels == 80 && cfg.sampling_rate == COSYVOICE3_SAMPLE_RATE
    {
        &MATCHA_MEL_FB_80
    } else {
        owned_fb = slaney_mel_filterbank(
            cfg.sampling_rate,
            n_fft,
            n_mels,
            f64::from(cfg.fmin),
            f64::from(cfg.fmax.unwrap_or((cfg.sampling_rate as f32) * 0.5)),
        );
        &owned_fb
    };

    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut mag = vec![0.0_f64; n_bins];
    let mut out = vec![0.0_f32; n_frames * n_mels];

    for t in 0..n_frames {
        let start = t * hop;
        for i in 0..n_fft {
            fft_in[i] = f64::from(padded[start + i]) * window[i];
        }
        r2c.process_with_scratch(&mut fft_in, &mut fft_out, &mut scratch)
            .map_err(|e| CosyVoice3Error::Audio(format!("matcha RFFT failed: {e}")))?;
        for (m_slot, c) in mag.iter_mut().zip(fft_out.iter()) {
            *m_slot = c.re.mul_add(c.re, c.im * c.im + 1e-9).sqrt();
        }
        for m in 0..n_mels {
            let row = &fb[m * n_bins..(m + 1) * n_bins];
            let mut acc = 0.0_f64;
            for (&w, &v) in row.iter().zip(mag.iter()) {
                acc = w.mul_add(v, acc);
            }
            out[t * n_mels + m] = acc.max(1e-5).ln() as f32;
        }
    }
    Ok((out, n_frames))
}

/// Encodes mono `f32` samples in `[-1.0, 1.0]` as a 16-bit PCM WAV byte buffer.
///
/// # Errors
///
/// Returns [`CosyVoice3Error::Audio`] if WAV serialization fails.
#[allow(clippy::cast_possible_truncation)]
pub fn encode_wav_pcm16_bytes(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 64));
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| CosyVoice3Error::Audio(format!("wav header failed: {e}")))?;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let i16_val = (clamped * 32_767.0).round() as i16;
            writer
                .write_sample(i16_val)
                .map_err(|e| CosyVoice3Error::Audio(format!("wav write failed: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| CosyVoice3Error::Audio(format!("wav finalize failed: {e}")))?;
    }
    Ok(cursor.into_inner())
}

fn reflect_pad_1d(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(left + n + right);
    for i in (1..=left).rev() {
        let idx = if n <= 1 { 0 } else { reflect_index(i, n) };
        out.push(x[idx]);
    }
    out.extend_from_slice(x);
    for i in 1..=right {
        let idx = if n <= 1 {
            0
        } else {
            n - 1 - reflect_index(i, n)
        };
        out.push(x[idx]);
    }
    out
}

pub(crate) fn reflect_index(offset: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let m = offset % period;
    if m < len { m } else { period - m }
}

#[allow(clippy::cast_precision_loss)]
fn hann_periodic(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / (len as f64)).cos())
        .collect()
}

fn hz_to_slaney_mel(f: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        (f - f_min) / f_sp
    }
}

fn slaney_mel_to_hz(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

/// Slaney-normalized triangular mel filterbank matching `librosa.filters.mel(..., norm='slaney')`.
#[allow(clippy::cast_precision_loss)]
fn slaney_mel_filterbank(sr: u32, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    let n_bins = n_fft / 2 + 1;
    let mel_min = hz_to_slaney_mel(fmin);
    let mel_max = hz_to_slaney_mel(fmax);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..=(n_mels + 1) {
        let t = (i as f64) / ((n_mels + 1) as f64);
        mel_pts.push(slaney_mel_to_hz(mel_min + t * (mel_max - mel_min)));
    }
    let mut fft_freqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        fft_freqs.push((k as f64) * f64::from(sr) / (n_fft as f64));
    }

    let mut fb = vec![0.0_f64; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        for k in 0..n_bins {
            let f = fft_freqs[k];
            let lower = (f - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - f) / (f_right - f_center).max(1e-12);
            fb[m * n_bins + k] = lower.min(upper).max(0.0) * enorm;
        }
    }
    fb
}
