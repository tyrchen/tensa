//! Pure-Rust audio decoding (`symphonia`), 16 kHz resampling, energy-based chunking, and
//! PyTorch-parity Slaney Log-Mel spectrogram extraction (`CohereAsrFeatureExtractor`).

use std::{f64::consts::PI, io::Cursor, path::Path, sync::Arc};

use rustfft::{FftPlanner, num_complex::Complex};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymphoniaError,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

use crate::core::types::CoreError;

/// Model sampling rate (16 kHz mono).
pub const SAMPLE_RATE: u32 = 16_000;

/// Exact epsilon from `CohereAsrFeatureExtractor`.
const NORM_EPSILON: f64 = 1e-5;
/// Exact `2^-24` log floor from `CohereAsrFeatureExtractor`.
const LOG_ZERO_GUARD: f64 = 1.0 / 16_777_216.0;

/// Feature extractor hyperparameters (matches `processor_config.json`).
#[derive(Debug, Clone)]
pub struct MelConfig {
    /// Number of Mel bins (128).
    pub num_mel_bins: usize,
    /// Target sampling rate in Hz (16000).
    pub sampling_rate: u32,
    /// FFT size (512).
    pub n_fft: usize,
    /// Window length (400 = 25 ms).
    pub win_length: usize,
    /// Hop length (160 = 10 ms).
    pub hop_length: usize,
    /// First-order pre-emphasis factor (0.97).
    pub preemphasis: f32,
    /// Maximum audio chunk length in seconds (35.0).
    pub max_audio_clip_s: f64,
    /// Boundary quiet-point search window in seconds (5.0).
    pub overlap_chunk_second: f64,
    /// Energy sliding window in samples (1600 = 100 ms).
    pub min_energy_window_samples: usize,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            num_mel_bins: 128,
            sampling_rate: SAMPLE_RATE,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            preemphasis: 0.97,
            max_audio_clip_s: 35.0,
            overlap_chunk_second: 5.0,
            min_energy_window_samples: 1600,
        }
    }
}

/// One energy-split audio chunk with its sample offset in the full 16 kHz waveform.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    /// 0-based chunk index.
    pub index: usize,
    /// Start sample index in the original 16 kHz mono waveform.
    pub start_sample: usize,
    /// End sample index (exclusive).
    pub end_sample: usize,
    /// Mono 16 kHz PCM samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

impl AudioChunk {
    /// Start offset in seconds.
    #[must_use]
    pub fn start_s(&self) -> f64 {
        self.start_sample as f64 / f64::from(SAMPLE_RATE)
    }

    /// Chunk duration in seconds.
    #[must_use]
    pub fn duration_s(&self) -> f64 {
        self.samples.len() as f64 / f64::from(SAMPLE_RATE)
    }
}

/// Normalized Log-Mel spectrogram matching `CohereAsrFeatureExtractor`.
#[derive(Debug, Clone)]
pub struct MelSpectrogram {
    /// Total STFT frames (`valid_frames + 1` due to `center=True` STFT; trailing frame is masked
    /// 0).
    pub total_frames: usize,
    /// Valid unmasked frames (`audio_len / hop_length`).
    pub valid_frames: usize,
    /// Number of Mel bins (128).
    pub num_mel_bins: usize,
    /// Row-major `[total_frames, num_mel_bins]` normalized `f32` values.
    pub data: Vec<f32>,
}

/// Decodes an audio file (WAV, MP3, FLAC, OGG, M4A/AAC) into mono 16 kHz `f32` samples.
///
/// # Errors
/// Returns [`CoreError`] if the file cannot be read or decoded.
#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
pub fn decode_audio_file(path: &Path) -> Result<Vec<f32>, CoreError> {
    let bytes = std::fs::read(path)?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    decode_audio_bytes(&bytes, ext.as_deref())
}

/// Decodes an in-memory audio byte buffer into mono 16 kHz `f32` samples.
///
/// # Errors
/// Returns [`CoreError::AudioDecode`] on unsupported or corrupt audio streams.
pub fn decode_audio_bytes(bytes: &[u8], ext_hint: Option<&str>) -> Result<Vec<f32>, CoreError> {
    // Reject RIFF/WAVE inputs with `sample_rate == 0` up front before symphonia panics
    // constructing a zero-denominator `TimeBase`.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let mut pos = 12_usize;
        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let data_start = pos + 8;
            if chunk_id == b"fmt " && data_start + 8 <= bytes.len() {
                let sr = u32::from_le_bytes([
                    bytes[data_start + 4],
                    bytes[data_start + 5],
                    bytes[data_start + 6],
                    bytes[data_start + 7],
                ]);
                if sr == 0 {
                    return Err(CoreError::AudioDecode(
                        "invalid WAV header: sample_rate must be non-zero".to_owned(),
                    ));
                }
                break;
            }
            let padded = chunk_size.saturating_add(chunk_size & 1);
            let Some(next) = data_start.checked_add(padded) else {
                break;
            };
            pos = next;
        }
    }

    let owned = bytes.to_vec();
    let cursor = Cursor::new(owned);
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = ext_hint {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| CoreError::AudioDecode(format!("failed to probe audio format: {e}")))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| CoreError::AudioDecode("no audio track found".to_owned()))?;
    let track_id = track.id;
    let codec_params = track.codec_params.clone();
    let src_rate = codec_params
        .sample_rate
        .ok_or_else(|| CoreError::AudioDecode("missing sample rate in audio stream".to_owned()))?;
    if src_rate == 0 {
        return Err(CoreError::AudioDecode(
            "invalid audio stream: sample_rate must be non-zero".to_owned(),
        ));
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| CoreError::AudioDecode(format!("unsupported audio codec: {e}")))?;

    let mut mono = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(CoreError::AudioDecode(format!(
                    "error reading audio packet: {e}"
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => {
                return Err(CoreError::AudioDecode(format!(
                    "error decoding audio packet: {e}"
                )));
            }
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(frames as u64, spec));
        if buf.capacity() < frames * channels {
            *buf = SampleBuffer::<f32>::new(frames as u64, spec);
        }
        buf.copy_interleaved_ref(decoded);
        let interleaved = buf.samples();

        if channels == 1 {
            mono.extend_from_slice(interleaved);
        } else {
            let inv = 1.0 / (channels as f32);
            for frame in interleaved.chunks_exact(channels) {
                let sum: f32 = frame.iter().copied().sum();
                mono.push(sum * inv);
            }
        }
    }

    if mono.is_empty() {
        return Err(CoreError::AudioDecode(
            "decoded audio contains zero samples".to_owned(),
        ));
    }

    if src_rate == SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_to_16k(&mono, src_rate))
    }
}

/// Resamples a mono waveform from `src_rate` Hz to 16,000 Hz using a windowed-sinc anti-aliased
/// filter (Lanczos-16 kernel) to avoid high-frequency aliasing into Mel bins.
#[must_use]
pub fn resample_to_16k(samples: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == 0 {
        return Vec::new();
    }
    if src_rate == SAMPLE_RATE || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(SAMPLE_RATE) / f64::from(src_rate);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);

    // Low-pass cutoff for downsampling; full bandwidth for upsampling.
    let cutoff = ratio.min(1.0);
    let half_taps: isize = 16;
    let radius = (half_taps as f64) / cutoff;
    let n = samples.len() as isize;

    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let start = (center - radius.ceil() as isize).max(0);
        let end = (center + radius.ceil() as isize).min(n - 1);

        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for j in start..=end {
            let x = (src_pos - j as f64) * cutoff;
            let w = if x.abs() < 1e-9 {
                1.0
            } else if x.abs() >= half_taps as f64 {
                0.0
            } else {
                let px = PI * x;
                let pa = px / (half_taps as f64);
                (px.sin() / px) * (pa.sin() / pa)
            };
            acc += f64::from(samples[j as usize]) * w;
            w_sum += w;
        }
        out.push(if w_sum.abs() > 1e-12 {
            (acc / w_sum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Splits long 16 kHz mono audio at quiet energy-based boundaries matching
/// `CohereAsrFeatureExtractor._split_audio_chunks_energy`.
#[must_use]
pub fn split_audio_chunks_energy(waveform: &[f32], cfg: &MelConfig) -> Vec<AudioChunk> {
    let total = waveform.len();
    let fast_threshold = ((cfg.max_audio_clip_s - cfg.overlap_chunk_second).max(0.0)
        * f64::from(cfg.sampling_rate))
    .round() as usize;
    let chunk_size = (cfg.max_audio_clip_s * f64::from(cfg.sampling_rate))
        .round()
        .max(1.0) as usize;
    let boundary_ctx = (cfg.overlap_chunk_second * f64::from(cfg.sampling_rate))
        .round()
        .max(1.0) as usize;

    if total <= fast_threshold || total <= chunk_size {
        return vec![AudioChunk {
            index: 0,
            start_sample: 0,
            end_sample: total,
            samples: waveform.to_vec(),
        }];
    }

    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let mut chunk_idx = 0usize;
    while idx < total {
        if idx + chunk_size >= total {
            chunks.push(AudioChunk {
                index: chunk_idx,
                start_sample: idx,
                end_sample: total,
                samples: waveform[idx..total].to_vec(),
            });
            break;
        }
        let effective_boundary_ctx = boundary_ctx.min(chunk_size / 2);
        let search_start = (idx + chunk_size)
            .saturating_sub(effective_boundary_ctx)
            .max(idx);
        let search_end = (idx + chunk_size).min(total);
        let split_point = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_split_point_energy(
                waveform,
                search_start,
                search_end,
                cfg.min_energy_window_samples,
            )
        };
        let split_point = split_point.clamp(idx + 1, total);
        chunks.push(AudioChunk {
            index: chunk_idx,
            start_sample: idx,
            end_sample: split_point,
            samples: waveform[idx..split_point].to_vec(),
        });
        idx = split_point;
        chunk_idx += 1;
    }
    chunks
}

fn find_split_point_energy(waveform: &[f32], start: usize, end: usize, win: usize) -> usize {
    let seg = &waveform[start..end];
    if seg.len() <= win || win == 0 {
        return (start + end) / 2;
    }
    let mut min_energy = f64::INFINITY;
    let mut quietest = start;
    let upper = seg.len() - win;
    let mut i = 0usize;
    while i < upper {
        let slice = &seg[i..i + win];
        let sq: f64 = slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let rms = (sq / win as f64).sqrt();
        if rms < min_energy {
            min_energy = rms;
            quietest = start + i;
        }
        i += win;
    }
    quietest
}

/// Computes the exact Slaney-scale, Slaney-area-normalized Mel filter bank matching
/// `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney")`.
///
/// Returned matrix is row-major `[num_mel_bins, num_freq_bins]`.
#[must_use]
pub fn slaney_mel_filter_bank(
    num_freq_bins: usize,
    num_mel_bins: usize,
    min_freq: f64,
    max_freq: f64,
    sampling_rate: u32,
) -> Vec<f32> {
    // Slaney Hertz <-> Mel conversion (matches librosa / transformers audio_utils).
    fn hz_to_mel(hz: f64) -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4_f64).ln() / 27.0;
        if hz >= min_log_hz {
            min_log_mel + (hz / min_log_hz).ln() / logstep
        } else {
            hz / f_sp
        }
    }

    fn mel_to_hz(mel: f64) -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4_f64).ln() / 27.0;
        if mel >= min_log_mel {
            min_log_hz * (logstep * (mel - min_log_mel)).exp()
        } else {
            mel * f_sp
        }
    }

    let mel_min = hz_to_mel(min_freq);
    let mel_max = hz_to_mel(max_freq);
    let n_pts = num_mel_bins + 2;
    let mut filter_freqs = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = (i as f64) / ((n_pts - 1) as f64);
        filter_freqs.push(mel_to_hz(mel_min + t * (mel_max - mel_min)));
    }

    let nyquist = f64::from(sampling_rate) / 2.0;
    let mut fft_freqs = Vec::with_capacity(num_freq_bins);
    for k in 0..num_freq_bins {
        fft_freqs.push(nyquist * (k as f64) / ((num_freq_bins - 1) as f64));
    }

    let mut bank = vec![0.0_f32; num_mel_bins * num_freq_bins];
    for m in 0..num_mel_bins {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        let row = &mut bank[m * num_freq_bins..(m + 1) * num_freq_bins];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / (f_center - f_left);
            let up = (f_right - f) / (f_right - f_center);
            let w = down.min(up).max(0.0) * enorm;
            row[k] = w as f32;
        }
    }
    bank
}

/// Extracts normalized 128-bin Log-Mel features matching `CohereAsrFeatureExtractor.__call__`
/// (with `dither = 0.0` deterministic mode, or optional Gaussian dither).
///
/// # Errors
/// Returns [`CoreError::InvalidArg`] if the waveform is empty.
pub fn extract_log_mel(
    waveform: &[f32],
    cfg: &MelConfig,
    dither: f32,
) -> Result<MelSpectrogram, CoreError> {
    if waveform.is_empty() {
        return Err(CoreError::InvalidArg("empty audio waveform".to_owned()));
    }

    let n = waveform.len();
    let mut x: Vec<f32> = waveform.to_vec();

    // Optional deterministic dither (seeded by length, matching CohereAsrFeatureExtractor).
    if dither > 0.0 {
        // Simple Box-Muller deterministic LCG seeded by n when caller requests non-zero dither.
        let mut state: u64 = (n as u64).wrapping_mul(6_364_136_223_846_793_005) ^ 0x9E37_79B9;
        let mut next_u = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12)
        };
        let mut i = 0;
        while i < n {
            let u1 = next_u();
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * PI * u2;
            x[i] += dither * (r * theta.cos()) as f32;
            if i + 1 < n {
                x[i + 1] += dither * (r * theta.sin()) as f32;
            }
            i += 2;
        }
    }

    // First-order preemphasis: x'[0] = x[0], x'[t] = x[t] - preemphasis * x[t-1].
    if cfg.preemphasis != 0.0 {
        let mut prev = x[0];
        for sample in x.iter_mut().skip(1) {
            let cur = *sample;
            *sample = cur - cfg.preemphasis * prev;
            prev = cur;
        }
    }

    // Center-padded STFT with constant zero padding of `n_fft / 2` on both sides.
    let pad = cfg.n_fft / 2;
    let padded_len = n + 2 * pad;
    let mut padded = vec![0.0_f32; padded_len];
    padded[pad..pad + n].copy_from_slice(&x);

    // Symmetric Hann window (`periodic=False`, length `win_length`) centered inside `n_fft`.
    let mut window = vec![0.0_f32; cfg.n_fft];
    let win_pad = (cfg.n_fft - cfg.win_length) / 2;
    let denom = (cfg.win_length - 1).max(1) as f64;
    for k in 0..cfg.win_length {
        let v = 0.5 - 0.5 * (2.0 * PI * (k as f64) / denom).cos();
        window[win_pad + k] = v as f32;
    }

    let total_frames = (padded_len - cfg.n_fft) / cfg.hop_length + 1;
    // Matches `features_lengths = (audio_len + 2*(n_fft//2) - n_fft) // hop_length = audio_len //
    // hop_length`.
    let valid_frames = (n / cfg.hop_length).min(total_frames);
    let num_freq_bins = cfg.n_fft / 2 + 1;

    let mel_filters = slaney_mel_filter_bank(
        num_freq_bins,
        cfg.num_mel_bins,
        0.0,
        f64::from(cfg.sampling_rate) / 2.0,
        cfg.sampling_rate,
    );

    let mut planner = FftPlanner::<f32>::new();
    let fft: Arc<dyn rustfft::Fft<f32>> = planner.plan_fft_forward(cfg.n_fft);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); cfg.n_fft];
    let mut power = vec![0.0_f32; num_freq_bins];
    let mut data = vec![0.0_f32; total_frames * cfg.num_mel_bins];

    for t in 0..total_frames {
        let offset = t * cfg.hop_length;
        for k in 0..cfg.n_fft {
            fft_buf[k] = Complex::new(padded[offset + k] * window[k], 0.0);
        }
        fft.process(&mut fft_buf);
        for k in 0..num_freq_bins {
            let c = fft_buf[k];
            power[k] = c.re * c.re + c.im * c.im;
        }
        let out_row = &mut data[t * cfg.num_mel_bins..(t + 1) * cfg.num_mel_bins];
        for m in 0..cfg.num_mel_bins {
            let filt = &mel_filters[m * num_freq_bins..(m + 1) * num_freq_bins];
            let mut sum = 0.0_f64;
            for k in 0..num_freq_bins {
                sum += f64::from(filt[k]) * f64::from(power[k]);
            }
            out_row[m] = (sum + LOG_ZERO_GUARD).ln() as f32;
        }
    }

    // Per-mel-bin normalization across `valid_frames` (unbiased variance: `valid_frames - 1`),
    // then zero out masked frames (`t >= valid_frames`).
    let bins = cfg.num_mel_bins;
    if valid_frames > 1 {
        let vf = valid_frames as f64;
        let vf_m1 = (valid_frames - 1) as f64;
        for m in 0..bins {
            let mut sum = 0.0_f64;
            for t in 0..valid_frames {
                sum += f64::from(data[t * bins + m]);
            }
            let mean = sum / vf;
            let mut var_sum = 0.0_f64;
            for t in 0..valid_frames {
                let d = f64::from(data[t * bins + m]) - mean;
                var_sum += d * d;
            }
            let denom = (var_sum / vf_m1).sqrt() + NORM_EPSILON;
            for t in 0..valid_frames {
                let v = (f64::from(data[t * bins + m]) - mean) / denom;
                data[t * bins + m] = v as f32;
            }
        }
    }
    for t in valid_frames..total_frames {
        for m in 0..bins {
            data[t * bins + m] = 0.0;
        }
    }

    Ok(MelSpectrogram {
        total_frames,
        valid_frames,
        num_mel_bins: bins,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_mel_bank_has_expected_shape_and_non_negative_weights() {
        let bank = slaney_mel_filter_bank(257, 128, 0.0, 8000.0, 16_000);
        assert_eq!(bank.len(), 128 * 257);
        assert!(bank.iter().all(|&v| v >= 0.0 && v.is_finite()));
        // Each filter should have positive mass
        for m in 0..128 {
            let s: f32 = bank[m * 257..(m + 1) * 257].iter().sum();
            assert!(s > 0.0, "mel bin {m} has zero mass");
        }
    }

    #[test]
    fn log_mel_dimensions_and_masking_match_cohere() {
        let cfg = MelConfig::default();
        // 5 seconds @ 16 kHz = 80,000 samples -> 501 total frames, 500 valid frames
        let wav: Vec<f32> = (0..80_000)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / 16_000.0).sin() as f32 * 0.25)
            .collect();
        let mel = extract_log_mel(&wav, &cfg, 0.0).expect("extract mel");
        assert_eq!(mel.total_frames, 501);
        assert_eq!(mel.valid_frames, 500);
        assert_eq!(mel.num_mel_bins, 128);
        assert_eq!(mel.data.len(), 501 * 128);
        // Last masked frame is strictly zero
        assert!(mel.data[500 * 128..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn energy_chunking_splits_at_quiet_pause() {
        let cfg = MelConfig::default();
        // 40s audio: loud everywhere except a silent pause at 32.0s..33.0s
        let mut wav = vec![0.3_f32; 40 * 16_000];
        for s in &mut wav[32 * 16_000..33 * 16_000] {
            *s = 0.0;
        }
        let chunks = split_audio_chunks_energy(&wav, &cfg);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].end_sample >= 32 * 16_000 && chunks[0].end_sample <= 33 * 16_000);
        assert_eq!(chunks[1].start_sample, chunks[0].end_sample);
        assert_eq!(chunks[1].end_sample, wav.len());
    }
}
