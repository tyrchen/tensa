//! Strictly orthogonal, fast, deterministic, zero-network standalone E2E suite for
//! `cohere-transcribe-core` (`clade:VP-50` Domain D30).
//!
//! Covers deep standalone invariants of:
//! - Audio decoding (`decode_audio_bytes`, `decode_audio_file`): PCM8/16/24/32, F32, 3/4/6-channel
//!   downmix, `sample_rate == 0` rejection regression lock (including JUNK-prefixed odd-padded RIFF
//!   headers), auto-probing without extension hint, zero-sample/corrupt/overflow rejection.
//! - Resampling (`resample_to_16k`): `src_rate == 0` safe guard, all standard & nonstandard rates,
//!   DC unity gain, Lanczos-16 impulse symmetry, passband vs stopband frequency response,
//!   linearity/superposition.
//! - Log-Mel spectrogram (`slaney_mel_filter_bank`, `extract_log_mel`): Slaney linear/log bend &
//!   area normalization, custom frequency bounds, framing/single-frame edge cases, per-bin
//!   zero-mean/unit-variance normalization, pre-emphasis, dither determinism, amplitude scale
//!   invariance.
//! - Energy chunking (`split_audio_chunks_energy`): empty/tiny/threshold boundaries, multi-chunk
//!   quiet pause placement vs continuous speech fallback, zero-window guard, contiguous partition.
//! - Viterbi CTC alignment & word-boundary DP (`ctc_forced_align`, `merge_ctc_tokens`,
//!   `place_word_boundaries`, `align_words_single_chunk`, `normalize_for_alignment`,
//!   `is_cjk_or_kana_char`, `is_cjk_or_kana_script`): brute-force Viterbi optimality, repeat-blank
//!   invariants, split-2 frame doubling, boundary fallback, confidence bounds, Unicode/CJK blocks.
//! - Verbatim vs Clean diffing (`diff_verbatim_clean`, `extract_filler_spans`): English/CJK
//!   fillers, contractions, insertion splitting, missing timestamps, unaligned lookahead.
//! - Subtitles & core types (`format_srt`, `format_vtt`, `Language`, `Precision`, `TranscriptMode`,
//!   serde roundtrips): `>= 1 hour` / `>= 100 hour` formatting, millisecond carry rounding,
//!   negative clamp, pause/sentence/char-width boundaries.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{f64::consts::PI, str::FromStr};

use cohere_transcribe_core::{
    AlignResult, AlignmentParams, CoreError, CtcSpan, DiffKind, DualTranscribeResult, Language,
    MelConfig, Precision, SAMPLE_RATE, StreamEvent, TranscribeMetrics, TranscribeOptions,
    TranscribeResult, TranscriptMode, WordTimestamp,
    align::{log_softmax_rows, normalize_for_alignment},
    align_words_single_chunk, ctc_forced_align, decode_audio_bytes, decode_audio_file,
    diff_verbatim_clean, extract_filler_spans, extract_log_mel, format_srt, format_vtt,
    is_cjk_or_kana_char, is_cjk_or_kana_script, merge_ctc_tokens, place_word_boundaries,
    resample_to_16k, slaney_mel_filter_bank, split_audio_chunks_energy,
};
use tempfile::tempdir;

// ---------------------------------------------------------------------------
// Pure-Rust RIFF/WAVE & DSP test helpers
// ---------------------------------------------------------------------------

fn build_wav(
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_data: &[u8],
    extra_prefix_chunk: Option<(&[u8; 4], &[u8])>,
) -> Vec<u8> {
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");

    if let Some((tag, payload)) = extra_prefix_chunk {
        body.extend_from_slice(tag);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            body.push(0);
        }
    }

    // fmt chunk (16 bytes)
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&16_u32.to_le_bytes());
    body.extend_from_slice(&audio_format.to_le_bytes());
    body.extend_from_slice(&channels.to_le_bytes());
    body.extend_from_slice(&sample_rate.to_le_bytes());
    body.extend_from_slice(&byte_rate.to_le_bytes());
    body.extend_from_slice(&block_align.to_le_bytes());
    body.extend_from_slice(&bits_per_sample.to_le_bytes());

    // data chunk
    body.extend_from_slice(b"data");
    body.extend_from_slice(&(pcm_data.len() as u32).to_le_bytes());
    body.extend_from_slice(pcm_data);
    if pcm_data.len() % 2 == 1 {
        body.push(0);
    }

    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn sine_wave(freq_hz: f64, sr: u32, duration_s: f64, amp: f32) -> Vec<f32> {
    let n = (duration_s * f64::from(sr)).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f64) / f64::from(sr);
            ((2.0 * PI * freq_hz * t).sin() as f32) * amp
        })
        .collect()
}

fn dft_magnitude(samples: &[f32], sr: u32, freq_hz: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    let omega = 2.0 * PI * freq_hz / f64::from(sr);
    for (i, &s) in samples.iter().enumerate() {
        let p = omega * (i as f64);
        re += f64::from(s) * p.cos();
        im -= f64::from(s) * p.sin();
    }
    (re * re + im * im).sqrt() / (samples.len() as f64)
}

fn wt(text: &str, start: f64, end: f64) -> WordTimestamp {
    WordTimestamp {
        text: text.to_owned(),
        start,
        end,
        score: None,
    }
}

// ===========================================================================
// 1. Audio Decoding (Tests 1-7)
// ===========================================================================

#[test]
fn test_decode_wav_pcm8_unsigned_roundtrip() -> Result<(), CoreError> {
    let src = sine_wave(500.0, SAMPLE_RATE, 0.1, 0.6);
    // Unsigned 8-bit PCM: 128 = 0.0, range [0..=255]
    let pcm: Vec<u8> = src
        .iter()
        .map(|&s| ((s.clamp(-1.0, 1.0) * 127.0) + 128.0).round() as u8)
        .collect();
    let wav = build_wav(1, 1, SAMPLE_RATE, 8, &pcm, None);
    let dec = decode_audio_bytes(&wav, Some("wav"))?;
    assert_eq!(dec.len(), src.len());
    for (a, b) in src.iter().zip(&dec) {
        assert!((a - b).abs() < 0.02, "pcm8 mismatch: {a} vs {b}");
    }
    Ok(())
}

#[test]
fn test_decode_wav_pcm24_signed_roundtrip() -> Result<(), CoreError> {
    let src = sine_wave(750.0, SAMPLE_RATE, 0.1, 0.75);
    let mut pcm = Vec::with_capacity(src.len() * 3);
    for &s in &src {
        let q = (f64::from(s.clamp(-1.0, 1.0)) * 8_388_607.0).round() as i32;
        let bytes = q.to_le_bytes();
        pcm.extend_from_slice(&bytes[0..3]);
    }
    let wav = build_wav(1, 1, SAMPLE_RATE, 24, &pcm, None);
    let dec = decode_audio_bytes(&wav, Some("wav"))?;
    assert_eq!(dec.len(), src.len());
    for (a, b) in src.iter().zip(&dec) {
        assert!((a - b).abs() < 1e-4, "pcm24 mismatch: {a} vs {b}");
    }
    Ok(())
}

#[test]
fn test_decode_wav_pcm32_signed_roundtrip() -> Result<(), CoreError> {
    let src = sine_wave(1100.0, SAMPLE_RATE, 0.1, 0.8);
    let mut pcm = Vec::with_capacity(src.len() * 4);
    for &s in &src {
        let q = (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32;
        pcm.extend_from_slice(&q.to_le_bytes());
    }
    let wav = build_wav(1, 1, SAMPLE_RATE, 32, &pcm, None);
    let dec = decode_audio_bytes(&wav, Some("wav"))?;
    assert_eq!(dec.len(), src.len());
    for (a, b) in src.iter().zip(&dec) {
        assert!((a - b).abs() < 1e-5, "pcm32 mismatch: {a} vs {b}");
    }
    Ok(())
}

#[test]
fn test_decode_wav_multichannel_3ch_4ch_6ch_downmix_exact_mean() -> Result<(), CoreError> {
    let cases: &[(u16, &[f32])] = &[
        (3, &[0.9, -0.3, 0.0]),                // mean = 0.2
        (4, &[0.8, 0.4, -0.4, 0.0]),           // mean = 0.2
        (6, &[0.6, 0.6, -0.6, 0.0, 0.3, 0.3]), // mean = 0.2
    ];
    for &(ch, frame) in cases {
        let frames = 320_usize;
        let mut pcm = Vec::with_capacity(frames * usize::from(ch) * 4);
        for _ in 0..frames {
            for &v in frame {
                pcm.extend_from_slice(&v.to_le_bytes());
            }
        }
        let wav = build_wav(3, ch, SAMPLE_RATE, 32, &pcm, None);
        let dec = decode_audio_bytes(&wav, Some("wav"))?;
        assert_eq!(dec.len(), frames, "frame count mismatch for {ch}ch");
        let expected_mean: f32 = frame.iter().sum::<f32>() / f32::from(ch);
        for &v in &dec {
            assert!(
                (v - expected_mean).abs() < 1e-5,
                "{ch}ch downmix expected {expected_mean}, got {v}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_decode_wav_rejects_sample_rate_zero_regression_lock() {
    // Standard WAV with sample_rate == 0 must return AudioDecode error, never panic in symphonia.
    let pcm = vec![0_u8; 64];
    let wav_sr0 = build_wav(1, 1, 0, 16, &pcm, None);
    let err = decode_audio_bytes(&wav_sr0, Some("wav"));
    assert!(
        matches!(err, Err(CoreError::AudioDecode(_))),
        "expected AudioDecode for sr=0, got {err:?}"
    );

    // WAV with an odd-sized JUNK chunk preceding fmt (exercises RIFF chunk-walk + pad alignment).
    let wav_junk_sr0 = build_wav(1, 1, 0, 16, &pcm, Some((b"JUNK", b"abcde")));
    let err_junk = decode_audio_bytes(&wav_junk_sr0, None);
    assert!(
        matches!(err_junk, Err(CoreError::AudioDecode(_))),
        "expected AudioDecode for JUNK+sr=0, got {err_junk:?}"
    );
}

#[test]
fn test_decode_wav_without_extension_hint_auto_probes_and_rejects_zero_samples()
-> Result<(), CoreError> {
    let src = sine_wave(440.0, SAMPLE_RATE, 0.05, 0.5);
    let mut pcm = Vec::with_capacity(src.len() * 4);
    for &s in &src {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    let wav = build_wav(3, 1, SAMPLE_RATE, 32, &pcm, None);
    // No extension hint -> symphonia auto-probes RIFF/WAVE magic bytes.
    let dec = decode_audio_bytes(&wav, None)?;
    assert_eq!(dec.len(), src.len());

    // Valid WAV header with 0-byte data chunk must return AudioDecode error.
    let empty_data_wav = build_wav(1, 1, SAMPLE_RATE, 16, &[], None);
    let err = decode_audio_bytes(&empty_data_wav, Some("wav"));
    assert!(
        matches!(err, Err(CoreError::AudioDecode(_))),
        "expected AudioDecode for zero-sample WAV, got {err:?}"
    );
    Ok(())
}

#[test]
fn test_decode_wav_rejects_corrupt_truncated_empty_and_overflow_chunk_size() -> Result<(), CoreError>
{
    assert!(matches!(
        decode_audio_bytes(&[], Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));
    assert!(matches!(
        decode_audio_bytes(b"RIFF\x24\x00\x00\x00WAVE", Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));
    assert!(matches!(
        decode_audio_bytes(b"not an audio stream at all!!", None),
        Err(CoreError::AudioDecode(_))
    ));

    // Craft a RIFF header whose first chunk declares chunk_size = u32::MAX (overflow guard).
    let mut overflow_riff = Vec::new();
    overflow_riff.extend_from_slice(b"RIFF\x20\x00\x00\x00WAVEJUNK");
    overflow_riff.extend_from_slice(&u32::MAX.to_le_bytes());
    overflow_riff.extend_from_slice(&[0_u8; 16]);
    assert!(matches!(
        decode_audio_bytes(&overflow_riff, Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));

    // File helper round-trip + missing file IO error.
    let dir = tempdir()?;
    let missing = dir.path().join("does_not_exist.wav");
    assert!(matches!(decode_audio_file(&missing), Err(CoreError::Io(_))));

    let pcm: Vec<u8> = [0.25_f32; 160]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let wav_path = dir.path().join("tone.WAV");
    std::fs::write(&wav_path, build_wav(3, 1, SAMPLE_RATE, 32, &pcm, None))?;
    let loaded = decode_audio_file(&wav_path)?;
    assert_eq!(loaded.len(), 160);
    assert!((loaded[80] - 0.25).abs() < 1e-5);
    Ok(())
}

// ===========================================================================
// 2. Resampling (Tests 8-12)
// ===========================================================================

#[test]
fn test_resample_to_16k_zero_rate_safe_guard_and_empty_inputs() {
    assert!(resample_to_16k(&[0.5_f32; 128], 0).is_empty());
    assert!(resample_to_16k(&[], 0).is_empty());
    assert!(resample_to_16k(&[], 44_100).is_empty());
    assert!(resample_to_16k(&[], SAMPLE_RATE).is_empty());

    let exact = vec![-0.75_f32, 0.0, 0.125, 0.999_99];
    assert_eq!(resample_to_16k(&exact, SAMPLE_RATE), exact);
}

#[test]
fn test_resample_to_16k_all_standard_and_nonstandard_rates_length_and_dc() {
    for &sr in &[
        8_000_u32, 11_025, 12_000, 22_050, 32_000, 44_100, 48_000, 96_000,
    ] {
        let len = (sr as usize) / 10; // 100 ms
        let dc = vec![0.73_f32; len];
        let out = resample_to_16k(&dc, sr);
        let expected_len = ((len as f64) * f64::from(SAMPLE_RATE) / f64::from(sr))
            .round()
            .max(1.0) as usize;
        assert_eq!(out.len(), expected_len, "len mismatch for sr={sr}");
        // Normalized Lanczos preserves constant DC everywhere (even at edges because w_sum
        // normalizes).
        for (i, &v) in out.iter().enumerate() {
            assert!(
                (v - 0.73).abs() < 1e-5,
                "DC drift at sr={sr}, idx={i}: got {v}"
            );
        }
    }
}

#[test]
fn test_resample_to_16k_lanczos_impulse_symmetry() {
    // 32 kHz -> 16 kHz (exact 2:1): impulse at even index 128 maps cleanly to output index 64.
    let mut imp32 = vec![0.0_f32; 257];
    imp32[128] = 1.0;
    let out32 = resample_to_16k(&imp32, 32_000);
    let center = 64_usize;
    let peak_idx = out32
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx);
    assert_eq!(peak_idx, center, "impulse peak shifted");
    for k in 1..24 {
        let diff = (out32[center - k] - out32[center + k]).abs();
        assert!(
            diff < 1e-5,
            "32k impulse asymmetry at offset {k}: {} vs {}",
            out32[center - k],
            out32[center + k]
        );
    }

    // 8 kHz -> 16 kHz (exact 1:2 upsample): impulse at index 64 maps to output index 128.
    let mut imp8 = vec![0.0_f32; 129];
    imp8[64] = 1.0;
    let out8 = resample_to_16k(&imp8, 8_000);
    let c8 = 128_usize;
    for k in 1..24 {
        let diff = (out8[c8 - k] - out8[c8 + k]).abs();
        assert!(
            diff < 1e-5,
            "8k impulse asymmetry at offset {k}: {} vs {}",
            out8[c8 - k],
            out8[c8 + k]
        );
    }
}

#[test]
fn test_resample_to_16k_lanczos_passband_vs_stopband_frequency_response() {
    // 48 kHz -> 16 kHz (Nyquist = 8 kHz).
    for &pass_hz in &[1_000.0_f64, 3_000.0, 6_000.0] {
        let sig = sine_wave(pass_hz, 48_000, 0.2, 0.5);
        let out = resample_to_16k(&sig, 48_000);
        let interior = &out[48..out.len() - 48];
        let mag = dft_magnitude(interior, SAMPLE_RATE, pass_hz);
        // Ideal single-sided magnitude of 0.5*sin is 0.25.
        assert!(
            mag > 0.22,
            "passband tone {pass_hz} Hz attenuated too much: mag={mag}"
        );
    }

    for &stop_hz in &[9_500.0_f64, 15_000.0, 20_000.0] {
        let sig = sine_wave(stop_hz, 48_000, 0.2, 0.8);
        let out = resample_to_16k(&sig, 48_000);
        let interior = &out[48..out.len() - 48];
        let rms = (interior
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (interior.len() as f64))
            .sqrt();
        assert!(
            rms < 0.02,
            "stopband tone {stop_hz} Hz leaked through anti-alias filter: rms={rms}"
        );
    }
}

#[test]
fn test_resample_to_16k_linearity_superposition() {
    let x = sine_wave(350.0, 44_100, 0.1, 0.7);
    let y = sine_wave(2_100.0, 44_100, 0.1, 0.5);
    let combo: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| 0.6 * a + 0.4 * b).collect();
    let rx = resample_to_16k(&x, 44_100);
    let ry = resample_to_16k(&y, 44_100);
    let rc = resample_to_16k(&combo, 44_100);
    assert_eq!(rc.len(), rx.len());
    for i in 0..rc.len() {
        let expected = 0.6 * rx[i] + 0.4 * ry[i];
        assert!(
            (rc[i] - expected).abs() < 1e-5,
            "linearity broken at {i}: {} vs {expected}",
            rc[i]
        );
    }
}

// ===========================================================================
// 3. Log-Mel Spectrogram & Slaney Filterbank (Tests 13-18)
// ===========================================================================

#[test]
fn test_slaney_mel_filterbank_piecewise_linear_log_and_area_normalization() {
    let n_freq = 257_usize;
    let n_mel = 128_usize;
    let bank = slaney_mel_filter_bank(n_freq, n_mel, 0.0, 8_000.0, SAMPLE_RATE);
    assert_eq!(bank.len(), n_mel * n_freq);

    let df = 8_000.0 / ((n_freq - 1) as f64);
    let mut peak_freqs = Vec::with_capacity(n_mel);
    for m in 0..n_mel {
        let row = &bank[m * n_freq..(m + 1) * n_freq];
        // Unimodal triangle: strictly non-decreasing to peak, then non-increasing.
        let peak_k = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(k, _)| k);
        for k in 1..=peak_k {
            assert!(row[k] >= row[k - 1] - 1e-7, "non-monotone rise at mel {m}");
        }
        for k in (peak_k + 1)..n_freq {
            assert!(row[k] <= row[k - 1] + 1e-7, "non-monotone fall at mel {m}");
        }
        peak_freqs.push(peak_k as f64 * df);

        // Slaney area normalization: integral of triangle is 1.0 (discrete Riemann sum ~ 1.0 once
        // filter bandwidth spans several FFT bins, i.e. upper log-spaced bins m >= 80).
        if m >= 80 && m < n_mel - 2 {
            let area: f64 = row.iter().map(|&w| f64::from(w) * df).sum();
            assert!(
                (area - 1.0).abs() < 0.08,
                "Slaney area normalization off at mel {m}: area={area}"
            );
        }
    }
    // On a fine FFT grid (4097 bins, df ~ 1.95 Hz), EVERY interior Slaney filter integrates to 1.0!
    let fine_freq = 4097_usize;
    let fine_bank = slaney_mel_filter_bank(fine_freq, n_mel, 0.0, 8_000.0, SAMPLE_RATE);
    let fine_df = 8_000.0 / ((fine_freq - 1) as f64);
    for m in 1..(n_mel - 1) {
        let area: f64 = fine_bank[m * fine_freq..(m + 1) * fine_freq]
            .iter()
            .map(|&w| f64::from(w) * fine_df)
            .sum();
        assert!(
            (area - 1.0).abs() < 0.02,
            "fine-grid Slaney area off at mel {m}: area={area}"
        );
    }
    // Peak frequencies are non-decreasing and span below and above the 1000 Hz Slaney bend.
    assert!(peak_freqs.windows(2).all(|w| w[1] >= w[0]));
    assert!(peak_freqs[0] < 100.0);
    assert!(peak_freqs[n_mel - 1] > 7_000.0);
}

#[test]
fn test_slaney_mel_filterbank_custom_band_bounds() {
    let n_freq = 257_usize;
    let n_mel = 40_usize;
    let bank = slaney_mel_filter_bank(n_freq, n_mel, 300.0, 4_000.0, SAMPLE_RATE);
    let df = 8_000.0 / ((n_freq - 1) as f64);
    for m in 0..n_mel {
        let row = &bank[m * n_freq..(m + 1) * n_freq];
        for (k, &w) in row.iter().enumerate() {
            let f = (k as f64) * df;
            if !(300.0..=4_000.0).contains(&f) {
                assert_eq!(w, 0.0, "mel {m} leaked outside [300, 4000] Hz at f={f}");
            }
        }
    }
}

#[test]
fn test_extract_log_mel_framing_padding_and_single_frame_edge_cases() -> Result<(), CoreError> {
    let cfg = MelConfig::default();
    assert!(matches!(
        extract_log_mel(&[], &cfg, 0.0),
        Err(CoreError::InvalidArg(_))
    ));

    // 1 sample: valid_frames = 0, total_frames = 1 (masked to exact 0.0).
    let m1 = extract_log_mel(&[0.25], &cfg, 0.0)?;
    assert_eq!(m1.total_frames, 1);
    assert_eq!(m1.valid_frames, 0);
    assert!(m1.data.iter().all(|&v| v == 0.0));

    // 160 samples (= 1 hop): valid_frames = 1, total_frames = 2 (no div-by-zero in variance!).
    let m160 = extract_log_mel(&vec![0.1; 160], &cfg, 0.0)?;
    assert_eq!(m160.valid_frames, 1);
    assert_eq!(m160.total_frames, 2);
    assert!(m160.data.iter().all(|v| v.is_finite()));
    assert!(m160.data[128..].iter().all(|&v| v == 0.0));

    // 320 samples (= 2 hops): valid_frames = 2, total_frames = 3.
    let m320 = extract_log_mel(&sine_wave(500.0, SAMPLE_RATE, 0.02, 0.5), &cfg, 0.0)?;
    assert_eq!(m320.valid_frames, 2);
    assert_eq!(m320.total_frames, 3);
    assert!(m320.data[2 * 128..].iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn test_extract_log_mel_per_bin_zero_mean_unit_variance_normalization() -> Result<(), CoreError> {
    let cfg = MelConfig::default();
    // Chirp-like multi-frequency burst with varying envelope so every Mel bin has nonzero variance.
    let n = 16_000_usize;
    let wav: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(SAMPLE_RATE);
            let env = (2.0 * PI * 3.0 * t).sin().abs();
            let f = 100.0 + 6_500.0 * t;
            (env * (2.0 * PI * f * t).sin() * 0.4) as f32
        })
        .collect();
    let mel = extract_log_mel(&wav, &cfg, 0.0)?;
    assert_eq!(mel.valid_frames, 100);
    assert_eq!(mel.total_frames, 101);

    let bins = mel.num_mel_bins;
    for m in 0..bins {
        let mut sum = 0.0_f64;
        for t in 0..mel.valid_frames {
            sum += f64::from(mel.data[t * bins + m]);
        }
        let mean = sum / (mel.valid_frames as f64);
        assert!(mean.abs() < 1e-4, "bin {m} mean={mean} != 0");

        let var: f64 = (0..mel.valid_frames)
            .map(|t| {
                let d = f64::from(mel.data[t * bins + m]) - mean;
                d * d
            })
            .sum::<f64>()
            / ((mel.valid_frames - 1) as f64);
        let std = var.sqrt();
        assert!(
            (std - 1.0).abs() < 2e-3,
            "bin {m} unbiased std={std} != 1.0"
        );
    }
    Ok(())
}

#[test]
fn test_extract_log_mel_preemphasis_and_dither_determinism() -> Result<(), CoreError> {
    // Pure silence with dither=0 produces identical zero-normalized values across all valid frames.
    let cfg = MelConfig::default();
    let silence = vec![0.0_f32; 3_200];
    let mel_silent = extract_log_mel(&silence, &cfg, 0.0)?;
    assert!(mel_silent.data.iter().all(|&v| v == 0.0));

    // Non-zero dither breaks silence flatness AND is 100% deterministic for identical length.
    let mel_d1 = extract_log_mel(&silence, &cfg, 1e-4)?;
    let mel_d2 = extract_log_mel(&silence, &cfg, 1e-4)?;
    assert_eq!(mel_d1.data, mel_d2.data);
    assert!(
        mel_d1.data.iter().any(|&v| v.abs() > 0.5),
        "dither did not introduce signal variation"
    );

    // Preemphasis changes output on a broadband waveform vs preemphasis=0.0.
    let mut cfg_no_pre = cfg.clone();
    cfg_no_pre.preemphasis = 0.0;
    let wav = sine_wave(120.0, SAMPLE_RATE, 0.25, 0.5);
    let m_pre = extract_log_mel(&wav, &cfg, 0.0)?;
    let m_raw = extract_log_mel(&wav, &cfg_no_pre, 0.0)?;
    let max_diff = m_pre
        .data
        .iter()
        .zip(&m_raw.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-2,
        "preemphasis had no observable effect: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn test_extract_log_mel_amplitude_scale_invariance_above_guard() -> Result<(), CoreError> {
    // Scaling a strong broadband signal by 4x shifts log(power) by +2*ln(4) on every frame,
    // which per-bin mean normalization cancels out across ALL 128 Mel bins!
    let cfg = MelConfig::default();
    let n = 8_000_usize;
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let base: Vec<f32> = (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f64) / ((1_u32 << 24) as f64) * 2.0 - 1.0;
            let env = 0.4
                + 0.6
                    * (2.0 * PI * 3.0 * (i as f64) / f64::from(SAMPLE_RATE))
                        .sin()
                        .abs();
            (u * env * 2.0) as f32
        })
        .collect();
    let scaled: Vec<f32> = base.iter().map(|&v| v * 4.0).collect();
    let m1 = extract_log_mel(&base, &cfg, 0.0)?;
    let m2 = extract_log_mel(&scaled, &cfg, 0.0)?;
    let max_diff = m1
        .data
        .iter()
        .zip(&m2.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 5e-3,
        "expected broadband amplitude scale invariance across all bins, max_diff={max_diff}"
    );
    Ok(())
}

// ===========================================================================
// 4. Energy-Based Audio Chunking (Tests 19-20)
// ===========================================================================

#[test]
fn test_split_audio_chunks_energy_tiny_empty_and_fast_threshold() {
    let cfg = MelConfig::default();

    let empty = split_audio_chunks_energy(&[], &cfg);
    assert_eq!(empty.len(), 1);
    assert_eq!(
        (empty[0].index, empty[0].start_sample, empty[0].end_sample),
        (0, 0, 0)
    );
    assert_eq!(empty[0].start_s(), 0.0);
    assert_eq!(empty[0].duration_s(), 0.0);

    let tiny = split_audio_chunks_energy(&[0.2; 100], &cfg);
    assert_eq!(tiny.len(), 1);
    assert_eq!(tiny[0].samples.len(), 100);

    // Exactly max_audio_clip_s (35.0s) stays a single chunk without splitting.
    let exact = vec![0.3_f32; 35 * SAMPLE_RATE as usize];
    let exact_chunks = split_audio_chunks_energy(&exact, &cfg);
    assert_eq!(exact_chunks.len(), 1);
    assert!((exact_chunks[0].duration_s() - 35.0).abs() < 1e-9);
}

#[test]
fn test_split_audio_chunks_energy_quiet_pause_vs_continuous_speech_multi_chunk() {
    let cfg = MelConfig {
        max_audio_clip_s: 10.0,
        overlap_chunk_second: 2.0,
        min_energy_window_samples: 1_600,
        ..MelConfig::default()
    };
    let sr = SAMPLE_RATE as usize;

    // 25s audio with loud tone everywhere EXCEPT quiet pauses at [8.5s..9.0s] and [17.0s..17.5s].
    let mut wav = vec![0.5_f32; 25 * sr];
    wav[85 * sr / 10..90 * sr / 10].fill(0.0);
    wav[170 * sr / 10..175 * sr / 10].fill(0.0);

    let chunks = split_audio_chunks_energy(&wav, &cfg);
    assert_eq!(chunks.len(), 3);
    // Split 0 lands inside the [8.5s..9.0s] quiet pause.
    assert!(
        chunks[0].end_sample >= 85 * sr / 10 && chunks[0].end_sample <= 90 * sr / 10,
        "chunk 0 split at {}s outside [8.5, 9.0]",
        chunks[0].end_sample as f64 / sr as f64
    );
    // Exact contiguous full-coverage partition.
    assert_eq!(chunks[0].start_sample, 0);
    for (idx, c) in chunks.iter().enumerate() {
        assert_eq!(c.index, idx);
        assert_eq!(c.samples.len(), c.end_sample - c.start_sample);
        assert!((c.start_s() - c.start_sample as f64 / sr as f64).abs() < 1e-9);
        assert!((c.duration_s() - c.samples.len() as f64 / sr as f64).abs() < 1e-9);
        if idx > 0 {
            assert_eq!(c.start_sample, chunks[idx - 1].end_sample);
        }
    }
    assert_eq!(chunks[chunks.len() - 1].end_sample, wav.len());

    // Continuous constant speech with min_energy_window_samples == 0 falls back cleanly to
    // midpoint.
    let cfg_zero_win = MelConfig {
        min_energy_window_samples: 0,
        ..cfg
    };
    let continuous = vec![0.4_f32; 25 * sr];
    let c_chunks = split_audio_chunks_energy(&continuous, &cfg_zero_win);
    assert!(c_chunks.len() >= 3);
    assert_eq!(c_chunks[0].start_sample, 0);
    assert_eq!(c_chunks[c_chunks.len() - 1].end_sample, continuous.len());
    for w in c_chunks.windows(2) {
        assert_eq!(w[0].end_sample, w[1].start_sample);
    }
}

// ===========================================================================
// 5. CTC Forced Alignment & Word-Boundary DP (Tests 21-30)
// ===========================================================================

#[test]
fn test_ctc_forced_align_edge_cases_empty_zero_single_frame_and_neg_inf() {
    let lp_1x3 = log_softmax_rows(&[0.0, 2.0, -1.0], 1, 3);

    // Empty targets or zero frames -> None.
    assert!(ctc_forced_align(&lp_1x3, 1, 3, &[], 0).is_none());
    assert!(ctc_forced_align(&[], 0, 3, &[1], 0).is_none());

    // Single frame, single target -> exact match.
    let res = ctc_forced_align(&lp_1x3, 1, 3, &[1], 0);
    assert!(res.is_some());
    if let Some((labels, scores)) = res {
        assert_eq!(labels, vec![1]);
        assert!(scores[0] > 0.8 && scores[0] <= 1.0);
    }

    // Exact feasibility boundary for repeated tokens: targets=[1, 1] needs 3 frames (1, blank, 1).
    let lp_2x3 = log_softmax_rows(&[0.0, 2.0, -1.0, 0.0, 2.0, -1.0], 2, 3);
    assert!(ctc_forced_align(&lp_2x3, 2, 3, &[1, 1], 0).is_none());

    let lp_3x3 = log_softmax_rows(&[0.0, 2.0, -1.0, 2.0, 0.0, -1.0, 0.0, 2.0, -1.0], 3, 3);
    let aligned = ctc_forced_align(&lp_3x3, 3, 3, &[1, 1], 0);
    assert_eq!(aligned.map(|(l, _)| l), Some(vec![1, 0, 1]));

    // All -inf log_probs -> infeasible (None).
    let neg_inf = vec![f32::NEG_INFINITY; 4 * 3];
    assert!(ctc_forced_align(&neg_inf, 4, 3, &[1, 2], 0).is_none());
}

#[test]
fn test_ctc_forced_align_blank_collapse_repeated_vs_distinct_and_confidence_bounds() {
    // 3 identical targets [1, 1, 1] in minimum 5 frames must emit [1, 0, 1, 0, 1].
    let logits_rep = [
        0.0_f32, 3.0, -2.0, // t=0
        3.0, 0.0, -2.0, // t=1
        0.0, 3.0, -2.0, // t=2
        3.0, 0.0, -2.0, // t=3
        0.0, 3.0, -2.0, // t=4
    ];
    let lp_rep = log_softmax_rows(&logits_rep, 5, 3);
    let Some((labels_rep, scores_rep)) = ctc_forced_align(&lp_rep, 5, 3, &[1, 1, 1], 0) else {
        panic!("expected valid alignment for [1, 1, 1]");
    };
    assert_eq!(labels_rep, vec![1, 0, 1, 0, 1]);
    assert!(scores_rep.iter().all(|&s| (0.0..=1.0).contains(&s)));
    let spans_rep = merge_ctc_tokens(&labels_rep, &scores_rep, 0);
    assert_eq!(spans_rep.len(), 3);
    assert!(
        spans_rep
            .iter()
            .all(|s| s.token == 1 && (0.0..=1.0).contains(&s.score))
    );

    // 3 distinct targets [1, 2, 1] in 3 frames need NO blanks (skip-blank transitions).
    let logits_dist = [
        -2.0_f32, 4.0, -2.0, // t=0 -> 1
        -2.0, -2.0, 4.0, // t=1 -> 2
        -2.0, 4.0, -2.0, // t=2 -> 1
    ];
    let lp_dist = log_softmax_rows(&logits_dist, 3, 3);
    let Some((labels_dist, scores_dist)) = ctc_forced_align(&lp_dist, 3, 3, &[1, 2, 1], 0) else {
        panic!("expected valid alignment for [1, 2, 1]");
    };
    assert_eq!(labels_dist, vec![1, 2, 1]);
    assert!(scores_dist.iter().all(|&s| s > 0.99 && s <= 1.0));
}

#[test]
fn test_ctc_forced_align_viterbi_matches_brute_force_optimal_path() {
    // T = 5, V = 4 (blank=0), targets = [1, 2, 1].
    let raw_logits = [
        0.2_f32, 1.1, -0.5, -1.0, // t=0
        0.8, 0.9, 1.4, -0.3, // t=1
        1.2, 0.5, 1.3, -0.8, // t=2
        0.1, 1.7, 0.6, -0.4, // t=3
        1.5, 0.4, -0.2, -0.9, // t=4
    ];
    let t_len = 5_usize;
    let vocab = 4_usize;
    let blank = 0_usize;
    let targets = [1_usize, 2, 1];
    let lp = log_softmax_rows(&raw_logits, t_len, vocab);

    // Brute-force all 4^5 = 1024 frame sequences.
    let mut best_score = f32::NEG_INFINITY;
    for code in 0..(vocab.pow(t_len as u32)) {
        let mut path = [0_usize; 5];
        let mut x = code;
        for slot in &mut path {
            *slot = x % vocab;
            x /= vocab;
        }
        // Collapse CTC path (dedup adjacent, strip blanks).
        let mut collapsed = Vec::new();
        let mut prev = None;
        for &tok in &path {
            if Some(tok) != prev {
                if tok != blank {
                    collapsed.push(tok);
                }
                prev = Some(tok);
            }
        }
        if collapsed == targets {
            let s: f32 = path
                .iter()
                .enumerate()
                .map(|(t, &tok)| lp[t * vocab + tok])
                .sum();
            if s > best_score {
                best_score = s;
            }
        }
    }

    let Some((vit_labels, _)) = ctc_forced_align(&lp, t_len, vocab, &targets, blank) else {
        panic!("Viterbi returned None");
    };
    let vit_score: f32 = vit_labels
        .iter()
        .enumerate()
        .map(|(t, &tok)| lp[t * vocab + tok])
        .sum();
    assert!(
        (vit_score - best_score).abs() < 1e-5,
        "Viterbi suboptimal: vit={vit_score} brute_force={best_score}"
    );
}

#[test]
fn test_merge_ctc_tokens_all_blanks_leading_trailing_blanks_and_mean_score() {
    assert!(merge_ctc_tokens(&[0, 0, 0, 0], &[0.9; 4], 0).is_empty());
    assert!(merge_ctc_tokens(&[], &[], 0).is_empty());

    let labels = [0, 0, 2, 2, 2, 0, 3, 2, 0];
    let scores = [0.9, 0.8, 0.6, 0.9, 0.3, 0.95, 0.5, 0.7, 0.99];
    let spans = merge_ctc_tokens(&labels, &scores, 0);
    assert_eq!(
        spans,
        vec![
            CtcSpan {
                token: 2,
                start: 2,
                end: 5,
                score: (0.6 + 0.9 + 0.3) / 3.0,
            },
            CtcSpan {
                token: 3,
                start: 6,
                end: 7,
                score: 0.5,
            },
            CtcSpan {
                token: 2,
                start: 7,
                end: 8,
                score: 0.7,
            },
        ]
    );
}

#[test]
fn test_place_word_boundaries_empty_invalid_and_infeasible_constraints() {
    let s = vec![-1.0_f64; 20];
    let e = vec![-1.0_f64; 20];
    assert_eq!(place_word_boundaries(&s, &e, &[], 5, 0.05, 4), Some(vec![]));
    assert!(place_word_boundaries(&[], &[], &[(1.0, 5.0)], 5, 0.05, 2).is_none());
    assert!(place_word_boundaries(&s, &e[..10], &[(1.0, 5.0)], 5, 0.05, 2).is_none());

    // 3 words each requiring min_duration=10 cannot fit in 20 frames (need >= 30).
    assert!(
        place_word_boundaries(
            &s,
            &e,
            &[(0.0, 8.0), (8.0, 14.0), (14.0, 19.0)],
            10,
            0.05,
            10
        )
        .is_none()
    );

    // Anchor far past end of buffer with narrow window -> low > high -> None.
    assert!(place_word_boundaries(&s, &e, &[(50.0, 55.0)], 5, 0.05, 2).is_none());
}

#[test]
fn test_place_word_boundaries_window_penalty_monotonicity_and_tie_breaking() {
    let n = 50_usize;
    let mut s = vec![-3.0_f64; n];
    let mut e = vec![-3.0_f64; n];
    // Plant strong start/end peaks 6 frames away from anchors.
    s[4] = -0.05;
    e[18] = -0.05;
    s[20] = -0.05;
    e[38] = -0.05;
    let anchors = [(10.0, 16.0), (24.0, 32.0)];

    // Zero penalty snaps cleanly to the planted peaks within window=10.
    let zero_pen = place_word_boundaries(&s, &e, &anchors, 10, 0.0, 6);
    assert_eq!(zero_pen, Some(vec![(4, 18), (20, 38)]));

    // Huge penalty pins every boundary directly to its anchor despite peaks elsewhere.
    let high_pen = place_word_boundaries(&s, &e, &anchors, 10, 100.0, 6);
    assert_eq!(high_pen, Some(vec![(10, 16), (24, 32)]));

    // Monotonicity and window invariants hold on both solutions.
    if let Some(placed) = zero_pen {
        for (i, &(st, en)) in placed.iter().enumerate() {
            assert!(en >= st + 6);
            assert!((st as f64 - anchors[i].0).abs() <= 10.0);
            assert!((en as f64 - anchors[i].1).abs() <= 10.0);
            if i > 0 {
                assert!(st >= placed[i - 1].1);
            }
        }
    }

    // Equal-score tie with penalty=0 prefers the latest position in window (matching Python DP).
    let flat = vec![-1.0_f64; 30];
    let tied = place_word_boundaries(&flat, &flat, &[(5.0, 15.0)], 3, 0.0, 4);
    assert_eq!(tied, Some(vec![(8, 18)]));
}

#[test]
fn test_align_words_single_chunk_split2_doubling_infeasible_and_chunk_offset() {
    // 2 encoder frames, 3 labels [1, 2, 1] -> split=2 doubles to 4 frames (step = 8/2 = 4).
    let logits_2x4 = [
        -3.0_f32, 4.0, 3.0, -3.0, // enc 0
        -3.0, 3.5, 2.0, -3.0, // enc 1
    ];
    let words = vec![
        ("a".to_owned(), vec![1]),
        ("empty_skipped".to_owned(), vec![]),
        ("b".to_owned(), vec![2]),
        ("c".to_owned(), vec![1]),
    ];
    let (timed, warn) = align_words_single_chunk(
        &words,
        &logits_2x4,
        2,
        4,
        0,
        None,
        10, // valid_mel_frames clamps final word end to 10 * 0.01 = 0.10
        35.0,
        AlignmentParams::default(),
    );
    assert!(warn.is_none(), "unexpected warning: {warn:?}");
    assert_eq!(timed.len(), 3, "empty-label word should be skipped");
    assert_eq!(timed[0].text, "a");
    assert_eq!(timed[2].text, "c");
    assert!(timed[0].start >= 35.0);
    assert!(
        timed[2].end <= 35.10 + 1e-6,
        "end should be clamped to valid_mel_frames: {}",
        timed[2].end
    );

    // 1 encoder frame, 3 labels [1, 2, 1] -> even split=2 gives 2 < 3 -> infeasible warning.
    let (empty, warn_inf) = align_words_single_chunk(
        &words,
        &logits_2x4[..4],
        1,
        4,
        0,
        None,
        8,
        0.0,
        AlignmentParams::default(),
    );
    assert!(empty.is_empty());
    assert!(warn_inf.is_some());
}

#[test]
fn test_align_words_single_chunk_boundary_refinement_and_infeasible_fallback() {
    let logits = [
        -3.0_f32, 4.0, -3.0, // enc 0 -> tok 1 (mel 0..8)
        -3.0, 4.0, -3.0, // enc 1 -> tok 1 (mel 8..16)
        4.0, -3.0, -3.0, // enc 2 -> blank (mel 16..24)
        -3.0, -3.0, 4.0, // enc 3 -> tok 2 (mel 24..32)
        -3.0, -3.0, 4.0, // enc 4 -> tok 2 (mel 32..40)
    ];
    let words = vec![("hi".to_owned(), vec![1]), ("there".to_owned(), vec![2])];

    // Plant sharp boundary peaks at (3, 14) and (21, 37) on 40 mel frames.
    let mut b_logits = vec![-8.0_f32; 40 * 2];
    b_logits[3 * 2] = 6.0;
    b_logits[14 * 2 + 1] = 6.0;
    b_logits[21 * 2] = 6.0;
    b_logits[37 * 2 + 1] = 6.0;

    let (refined, warn) = align_words_single_chunk(
        &words,
        &logits,
        5,
        3,
        0,
        Some(&b_logits),
        40,
        1.0,
        AlignmentParams::default(),
    );
    assert!(warn.is_none());
    assert_eq!(refined.len(), 2);
    assert!((refined[0].start - 1.03).abs() < 1e-6);
    assert!((refined[0].end - 1.14).abs() < 1e-6);
    assert!((refined[1].start - 1.21).abs() < 1e-6);
    assert!((refined[1].end - 1.37).abs() < 1e-6);

    // Too-short boundary_logits silently falls back to CTC without warning.
    let (short_fb, warn_short) = align_words_single_chunk(
        &words,
        &logits,
        5,
        3,
        0,
        Some(&b_logits[..10]),
        40,
        0.0,
        AlignmentParams::default(),
    );
    assert!(warn_short.is_none());
    assert!((short_fb[0].start - 0.0).abs() < 1e-6);
    assert!((short_fb[0].end - 0.16).abs() < 1e-6);

    // Infeasible min_duration=30 for 2 words in 40 mel frames triggers fallback + warning.
    let infeasible_params = AlignmentParams {
        word_boundary_min_duration_frames: 30,
        ..AlignmentParams::default()
    };
    let (fb, warn_fb) = align_words_single_chunk(
        &words,
        &logits,
        5,
        3,
        0,
        Some(&b_logits),
        40,
        0.0,
        infeasible_params,
    );
    assert!(warn_fb.is_some());
    assert_eq!(fb.len(), 2);
    assert!((fb[0].end - 0.16).abs() < 1e-6);
}

#[test]
fn test_cjk_script_detection_all_unicode_blocks_and_half_threshold() {
    // Representative chars across every covered CJK/Kana Unicode range.
    for ch in [
        '中',        // CJK Unified (4E00..9FFF)
        '\u{3400}',  // CJK Ext A
        '\u{20000}', // CJK Ext B
        '\u{F900}',  // CJK Compatibility Ideographs
        'あ',        // Hiragana
        'カ',        // Katakana
        '\u{31F0}',  // Katakana Phonetic Extensions
        '\u{FF71}',  // Halfwidth Katakana
    ] {
        assert!(is_cjk_or_kana_char(ch), "expected CJK/kana for {ch:?}");
    }
    for ch in ['A', 'z', '0', ' ', '!', 'é', 'α', '한'] {
        assert!(!is_cjk_or_kana_char(ch), "unexpected CJK/kana for {ch:?}");
    }

    // Strict > 50% alphabetic threshold (`2 * cjk > total`).
    assert!(!is_cjk_or_kana_script(""));
    assert!(!is_cjk_or_kana_script("12345 !@#"));
    assert!(!is_cjk_or_kana_script("ab中文")); // 2 of 4 = 50% -> false
    assert!(is_cjk_or_kana_script("ab中文的")); // 3 of 5 = 60% -> true
    assert!(is_cjk_or_kana_script("123 日本語 456")); // digits ignored -> 3 of 3 -> true
}

#[test]
fn test_normalize_for_alignment_nfkc_eszett_and_casefold() {
    assert_eq!(normalize_for_alignment("ＡＢＣ１２３"), "abc123");
    assert_eq!(normalize_for_alignment("ﬁle"), "file");
    assert_eq!(normalize_for_alignment("Straße"), "strasse");
    assert_eq!(normalize_for_alignment("CAFÉ"), "café");
    assert_eq!(normalize_for_alignment("ΜΕΛΟΣ"), "μελοσ");
}

// ===========================================================================
// 6. Verbatim vs Clean Diffing (Tests 31-33)
// ===========================================================================

#[test]
fn test_diff_verbatim_clean_english_fillers_stutters_contractions_and_case_punct() {
    // Identical normalized tokens with differing case/punctuation -> all Keep, 0 fillers.
    let same_words = vec![wt("Don't", 0.0, 0.3), wt("stop!", 0.3, 0.6)];
    let same_diff = diff_verbatim_clean(&same_words, "Don't stop!", "don't stop.");
    assert!(same_diff.iter().all(|s| s.kind == DiffKind::Keep));
    assert!(extract_filler_spans(&same_diff, false).is_empty());

    // Multi-word filler ("uh", "you", "know") merged into a single FillerSpan.
    let words = vec![
        wt("So", 0.0, 0.2),
        wt("uh", 0.25, 0.40),
        wt("you", 0.42, 0.55),
        wt("know", 0.56, 0.72),
        wt("I'm", 0.75, 0.95),
        wt("ready.", 1.0, 1.4),
    ];
    let diff = diff_verbatim_clean(&words, "So uh you know I'm ready.", "So I'm ready.");
    let fillers = extract_filler_spans(&diff, false);
    assert_eq!(fillers.len(), 1);
    assert_eq!(fillers[0].text, "uh you know");
    assert!((fillers[0].start - 0.25).abs() < 1e-6);
    assert!((fillers[0].end - 0.72).abs() < 1e-6);
    assert_eq!(fillers[0].word_indices, vec![1, 2, 3]);

    // Empty edge cases.
    assert!(diff_verbatim_clean(&[], "", "").is_empty());
    let all_ins = diff_verbatim_clean(&[], "", "hello world");
    assert_eq!(all_ins.len(), 2);
    assert!(
        all_ins
            .iter()
            .all(|s| s.kind == DiffKind::Inserted && s.start.is_none())
    );
}

#[test]
fn test_diff_verbatim_clean_cjk_fillers_and_insertion_breaks_span() {
    // Chinese fillers merged with no_space = true.
    let zh_words = vec![
        wt("嗯", 0.0, 0.2),
        wt("那", 0.2, 0.35),
        wt("个", 0.35, 0.5),
        wt("今", 0.6, 0.8),
        wt("天", 0.8, 1.0),
    ];
    let diff = diff_verbatim_clean(&zh_words, "嗯那个今天", "今天");
    let fillers = extract_filler_spans(&diff, true);
    assert_eq!(fillers.len(), 1);
    assert_eq!(fillers[0].text, "嗯那个");
    assert!((fillers[0].start - 0.0).abs() < 1e-6);
    assert!((fillers[0].end - 0.5).abs() < 1e-6);
    assert_eq!(fillers[0].word_indices, vec![0, 1, 2]);

    // Replacement (Removed + Inserted) flushes the filler span cleanly rather than merging across.
    let rep_words = vec![
        wt("a", 0.0, 0.1),
        wt("b", 0.1, 0.2),
        wt("c", 0.2, 0.3),
        wt("d", 0.3, 0.4),
    ];
    let rep_diff = diff_verbatim_clean(&rep_words, "a b c d", "a X d");
    let rep_fillers = extract_filler_spans(&rep_diff, false);
    assert_eq!(rep_fillers.len(), 1);
    assert_eq!(rep_fillers[0].text, "b c");
    assert!(
        rep_diff
            .iter()
            .any(|s| s.kind == DiffKind::Inserted && s.text == "X")
    );
}

#[test]
fn test_diff_verbatim_clean_missing_timestamps_and_unaligned_lookahead() {
    // Empty verbatim_words -> timestamps are None and extract_filler_spans returns empty.
    let untimed = diff_verbatim_clean(&[], "um hello world", "hello world");
    assert_eq!(untimed[0].kind, DiffKind::Removed);
    assert!(untimed[0].start.is_none());
    assert!(extract_filler_spans(&untimed, false).is_empty());

    // Lookahead up to 4 words when verbatim_words has an extra/unmatched word before match.
    let sparse_words = vec![
        wt("skip1", 0.0, 0.1),
        wt("skip2", 0.1, 0.2),
        wt("um", 0.5, 0.7),
        wt("hello", 0.8, 1.1),
    ];
    let diff = diff_verbatim_clean(&sparse_words, "um hello", "hello");
    let fillers = extract_filler_spans(&diff, false);
    assert_eq!(fillers.len(), 1);
    assert_eq!(fillers[0].text, "um");
    assert!((fillers[0].start - 0.5).abs() < 1e-6);
    assert!((fillers[0].end - 0.7).abs() < 1e-6);
}

// ===========================================================================
// 7. Subtitle Export & Core Types Serde (Tests 34-35)
// ===========================================================================

#[test]
fn test_subtitle_srt_and_vtt_hour_rollover_ms_rounding_and_negative_clamp() {
    // Empty inputs.
    assert_eq!(format_srt(&[], false), "");
    assert_eq!(format_vtt(&[], false), "WEBVTT\n\n");

    let words = vec![
        // Negative start clamped to 00:00:00,000; 59.9996 rounds with carry -> 00:01:00,000.
        wt("Carry.", -0.5, 59.9996),
        // Exact hour carry: 3599.9996 -> 01:00:00,000; 3661.505 -> 01:01:01,505.
        wt("Hour.", 3599.9996, 3661.505),
        // >= 100 hours formatting.
        wt("Long.", 360_000.0, 360_001.25),
    ];
    let srt = format_srt(&words, false);
    assert!(
        srt.contains("00:00:00,000 --> 00:01:00,000\nCarry."),
        "srt:\n{srt}"
    );
    assert!(
        srt.contains("01:00:00,000 --> 01:01:01,505\nHour."),
        "srt:\n{srt}"
    );
    assert!(
        srt.contains("100:00:00,000 --> 100:00:01,250\nLong."),
        "srt:\n{srt}"
    );

    let vtt = format_vtt(&words, false);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(
        vtt.contains("00:00:00.000 --> 00:01:00.000\nCarry."),
        "vtt:\n{vtt}"
    );
    assert!(
        vtt.contains("01:00:00.000 --> 01:01:01.505\nHour."),
        "vtt:\n{vtt}"
    );
    assert!(
        vtt.contains("100:00:00.000 --> 100:00:01.250\nLong."),
        "vtt:\n{vtt}"
    );
}

#[test]
fn test_subtitle_cue_splitting_pause_sentence_max_chars_and_core_types_serde()
-> Result<(), Box<dyn std::error::Error>> {
    // Pause boundary: 0.69s stays merged; 0.70s splits into cue 2.
    let pause_words = vec![
        wt("one", 0.0, 0.30),
        wt("two", 0.99, 1.20),   // gap = 0.69 < 0.70 -> same cue
        wt("three", 1.90, 2.10), // gap = 0.70 >= 0.70 -> new cue
    ];
    let srt = format_srt(&pause_words, false);
    assert!(srt.contains("one two\n"), "expected merged cue: {srt}");
    assert!(srt.contains("\n2\n00:00:01,900 --> 00:00:02,100\nthree\n"));

    // All 6 sentence terminators trigger splits.
    let sent_words = vec![
        wt("A.", 0.0, 0.1),
        wt("B?", 0.1, 0.2),
        wt("C!", 0.2, 0.3),
        wt("甲。", 0.3, 0.4),
        wt("乙？", 0.4, 0.5),
        wt("丙！", 0.5, 0.6),
        wt("End", 0.6, 0.7),
    ];
    let sent_srt = format_srt(&sent_words, false);
    assert!(sent_srt.contains("\n7\n"), "expected 7 cues:\n{sent_srt}");

    // CJK max_chars=22 wrapping boundary with no_space=true.
    let cjk_words: Vec<WordTimestamp> = (0..25)
        .map(|i| wt("字", i as f64 * 0.1, (i + 1) as f64 * 0.1))
        .collect();
    let cjk_vtt = format_vtt(&cjk_words, true);
    let text_lines: Vec<&str> = cjk_vtt.lines().filter(|l| l.starts_with('字')).collect();
    assert_eq!(text_lines.len(), 2);
    assert_eq!(text_lines[0].chars().count(), 22);
    assert_eq!(text_lines[1].chars().count(), 3);

    // Language::ALL_EXPLICIT completeness, aliases, is_no_space, Display, FromStr.
    assert_eq!(Language::ALL_EXPLICIT.len(), 14);
    assert_eq!(Language::Auto.prompt_code(), "unklang");
    assert_eq!(Language::Auto.as_str(), "auto");
    assert_eq!(Language::from_str("")?, Language::Auto);
    assert_eq!(Language::from_str(" UNKLANG ")?, Language::Auto);
    for alias in ["zh-cn", "zh-hans", "zh-tw"] {
        assert_eq!(Language::from_str(alias)?, Language::Zh);
    }
    for lang in Language::ALL_EXPLICIT {
        assert_eq!(Language::from_str(&lang.to_string())?, lang);
        assert_eq!(
            lang.is_no_space(),
            matches!(lang, Language::Zh | Language::Ja)
        );
    }
    assert!(Language::from_str("xx").is_err());

    // Precision & TranscriptMode aliases + rejections.
    for (s, exp) in [
        ("bf16", Precision::Bf16),
        ("fp16", Precision::Bf16),
        ("native", Precision::Bf16),
        ("q8", Precision::Q8),
        ("8bit", Precision::Q8),
        ("int8", Precision::Q8),
        ("q4", Precision::Q4),
        ("4bit", Precision::Q4),
        ("int4", Precision::Q4),
    ] {
        assert_eq!(Precision::from_str(s)?, exp);
    }
    assert!(Precision::from_str("q2").is_err());
    assert_eq!(
        TranscriptMode::from_str("VERBATIM")?,
        TranscriptMode::Verbatim
    );
    assert_eq!(TranscriptMode::from_str("clean")?, TranscriptMode::Clean);
    assert!(TranscriptMode::from_str("raw").is_err());

    // Serde roundtrip for StreamEvent, TranscribeResult, DualTranscribeResult, AlignResult.
    let opts = TranscribeOptions::default();
    let opts_rt: TranscribeOptions = serde_json::from_str(&serde_json::to_string(&opts)?)?;
    assert_eq!(opts_rt.language, Language::Auto);
    assert_eq!(opts_rt.max_new_tokens, 512);

    let tr = TranscribeResult {
        text: "hello".to_owned(),
        mode: TranscriptMode::Clean,
        language: Language::En,
        words: vec![wt("hello", 0.0, 0.5)],
        unaligned_words: vec![],
        alignment_warning: None,
        metrics: TranscribeMetrics::default(),
    };
    let ev = StreamEvent::Done {
        result: Box::new(tr.clone()),
    };
    let ev_json = serde_json::to_string(&ev)?;
    assert!(ev_json.contains("\"type\":\"done\""));
    let _: StreamEvent = serde_json::from_str(&ev_json)?;

    let dual = DualTranscribeResult {
        verbatim: "um hello".to_owned(),
        clean: "hello".to_owned(),
        language: Language::En,
        words: vec![wt("um", 0.0, 0.2), wt("hello", 0.2, 0.5)],
        diff: vec![],
        fillers: vec![],
        alignment_warning: None,
        metrics: TranscribeMetrics::default(),
    };
    let _: DualTranscribeResult = serde_json::from_str(&serde_json::to_string(&dual)?)?;

    let ar = AlignResult {
        text: "hello".to_owned(),
        words: tr.words,
        unaligned_words: vec!["x".to_owned()],
        alignment_warning: Some("fallback".to_owned()),
        metrics: TranscribeMetrics::default(),
    };
    let ar_rt: AlignResult = serde_json::from_str(&serde_json::to_string(&ar)?)?;
    assert_eq!(ar_rt.unaligned_words, vec!["x"]);
    assert_eq!(ar_rt.alignment_warning.as_deref(), Some("fallback"));
    Ok(())
}
