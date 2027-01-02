//! Audio waveform fixtures, mel-spectrogram window assertions, and WAV loaders.

#![forbid(unsafe_code)]

use std::{f32::consts::PI, path::Path};

use tensa_fish_realtime::audio_encoder::{N_MELS, SAMPLE_RATE};

pub fn sine_wave(hz: f32, amp: f32, n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|i| amp * (2.0 * PI * hz * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect()
}

pub fn tri_tone_16k(n_samples: usize, f1: f32, f2: f32, f3: f32) -> Vec<f32> {
    (0..n_samples)
        .map(|i| {
            let t = (i as f32) / (SAMPLE_RATE as f32);
            0.35 * (2.0 * PI * f1 * t).sin()
                + 0.25 * (2.0 * PI * f2 * t).cos()
                + 0.15 * (2.0 * PI * f3 * t).sin()
        })
        .collect()
}

pub fn multi_tone_16k(n_samples: usize) -> Vec<f32> {
    tri_tone_16k(n_samples, 330.0, 1_100.0, 2_800.0)
}

pub fn slice_mel_prefix(full_mel: &[f32], n_frames: usize, len: usize) -> Vec<f32> {
    let mut buf = vec![0.0_f32; N_MELS * len];
    for m in 0..N_MELS {
        buf[m * len..(m + 1) * len].copy_from_slice(&full_mel[m * n_frames..m * n_frames + len]);
    }
    buf
}

pub fn assert_mel_window_close(
    win: &[f32],
    win_frames: usize,
    pad_left: usize,
    valid: usize,
    off_mel: &[f32],
    off_frames: usize,
    off_lo: usize,
    tol: f32,
    ctx: &str,
) {
    for m in 0..N_MELS {
        for t in 0..pad_left {
            assert_eq!(
                win[m * win_frames + t],
                0.0,
                "{ctx}: left pad non-zero at mel={m} t={t}"
            );
        }
        for dt in 0..valid {
            let sv = win[m * win_frames + pad_left + dt];
            let ov = off_mel[m * off_frames + off_lo + dt];
            assert!(
                (sv - ov).abs() < tol,
                "{ctx}: mel={m} dt={dt}: {sv} vs {ov}"
            );
        }
    }
}

pub fn load_wav_16k_mono(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "expected 16 kHz WAV");
    assert_eq!(spec.channels, 1, "expected mono WAV");
    match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap_or_else(|e| panic!("{e}"))) / 32_768.0)
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.unwrap_or_else(|e| panic!("{e}")))
            .collect(),
    }
}
