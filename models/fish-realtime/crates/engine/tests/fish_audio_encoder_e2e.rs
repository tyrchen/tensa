//! Standalone deep end-to-end integration tests for `fish-audio-encoder` (Domain D33 of
//! `clade:VP-50`).
//!
//! Covers streaming log-mel ring buffer parity across arbitrary chunk sizes (`1, 17, 160, 320,
//! 512, 4096`), `trim_before` edge cases (`0`, exact frame, `> len`, idempotence), non-finite
//! rejection state preservation, `MelCalibration` custom affine parameters & JSON loading,
//! silence/impulse/sine/DC spectral invariants, Slaney filterbank partition properties,
//! `FishAudioEncoderConfig` boundary validation, and Metal GPU synthetic `FishAudioEncoder` &
//! kernel parity.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::f32::consts::PI;

use tensa_fish_realtime::audio_encoder::{
    AudioRopeParams, AudioSdpaParams, CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES,
    Conv2dParams, ConvPackParams, DEFAULT_LOG10_FLOOR, ElemParams, F_MAX, F_MIN,
    FishAudioEncoderConfig, FishAudioError, HOP_LENGTH, LayerNormParams, LinearParams,
    LogMelSpectrogram, MelCalibration, N_FFT, N_FREQS, N_MELS, SAMPLE_RATE, StreamingLogMel,
    WIN_LENGTH, build_slaney_mel_fbanks, chunk_available_at_samples, feat_extract_output_len,
    frames_available, samples_needed,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn synthetic_waveform(n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|i| {
            let t = (i as f32) / (SAMPLE_RATE as f32);
            0.35 * (2.0 * PI * 261.63 * t).sin()
                + 0.25 * (2.0 * PI * 880.0 * t).cos()
                + 0.15 * (2.0 * PI * 3100.0 * t).sin()
        })
        .collect()
}

fn sine_wave(hz: f32, amp: f32, n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|i| amp * (2.0 * PI * hz * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect()
}

// ============================================================================
// A. Streaming Log-Mel Ring Buffer, Chunking & trim_before Invariants (8)
// ============================================================================

#[test]
fn e2e_streaming_mel_exact_parity_across_fixed_chunk_sizes() -> TestResult {
    let pcm = synthetic_waveform(40_000); // 2.5 s -> 248 frames -> 7 full chunks
    let cal = MelCalibration::default();
    let offline = LogMelSpectrogram::new(cal.clone())?;
    let (off_mel, off_frames) = offline.forward_mel_major(&pcm)?;

    for chunk_size in [1_usize, 17, 160, 320, 512, 4096] {
        let mut stream = StreamingLogMel::new(cal.clone())?;
        let mut total_added = 0_usize;
        for slice in pcm.chunks(chunk_size) {
            total_added += stream.append(slice)?;
        }
        assert_eq!(stream.samples_seen(), pcm.len());
        assert_eq!(stream.frames_final(), off_frames);
        assert_eq!(total_added, off_frames);
        assert_eq!(stream.chunks_final(), off_frames / CHUNK_FRAMES);

        let last_chunk = stream.chunks_final() - 1;
        let win = stream
            .history_window(last_chunk, 300, 0)?
            .ok_or("expected finalized chunk")?;
        let valid = (last_chunk + 1) * CHUNK_FRAMES;
        let pad_left = 300 - valid;
        for m in 0..N_MELS {
            for t in 0..pad_left {
                assert_eq!(
                    win[m * 300 + t],
                    0.0,
                    "chunk_size={chunk_size} left pad non-zero"
                );
            }
            for t in 0..valid {
                let sv = win[m * 300 + pad_left + t];
                let ov = off_mel[m * off_frames + t];
                assert!(
                    (sv - ov).abs() < 1e-6,
                    "chunk_size={chunk_size} mel={m} t={t}: {sv} vs {ov}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn e2e_streaming_mel_trim_before_edge_cases_zero_exact_beyond_and_idempotent() -> TestResult {
    let cal = MelCalibration::default();
    let mut stream = StreamingLogMel::new(cal)?;

    // trim_before on empty stream is a safe no-op even for huge frame indices.
    stream.trim_before(0);
    stream.trim_before(10_000);
    assert_eq!(stream.frames_final(), 0);

    // Feed 5 chunks of audio.
    let pcm = synthetic_waveform(chunk_available_at_samples(4));
    let _ = stream.append(&pcm)?;
    assert_eq!(stream.chunks_final(), 5);
    assert_eq!(stream.frames_final(), 5 * CHUNK_FRAMES);

    // trim_before(0) leaves everything accessible.
    stream.trim_before(0);
    assert!(stream.history_window(4, 300, 0)?.is_some());

    // Exact frame trim at 64: start_frame=64 succeeds, start_frame=63 fails.
    stream.trim_before(64);
    assert!(stream.history_window(4, 300, 64)?.is_some());
    assert!(matches!(
        stream.history_window(4, 300, 63),
        Err(FishAudioError::InvalidArg {
            field: "start_frame",
            ..
        })
    ));

    // Calling trim_before with a smaller or equal frame is idempotent.
    stream.trim_before(32);
    stream.trim_before(64);
    assert!(stream.history_window(4, 300, 64)?.is_some());

    // trim_before(> n_frames) clamps to n_frames cleanly and subsequent chunks continue working!
    let n_now = stream.frames_final();
    stream.trim_before(n_now + 5000);
    let more = synthetic_waveform(CHUNK_SAMPLES);
    let added = stream.append(&more)?;
    assert_eq!(added, CHUNK_FRAMES);
    assert_eq!(stream.chunks_final(), 6);
    let w5 = stream
        .history_window(5, 300, n_now)?
        .ok_or("chunk 5 should be available after clamp trim")?;
    assert_eq!(w5.len(), N_MELS * 300);
    Ok(())
}

#[test]
fn e2e_streaming_mel_history_window_boundaries_and_error_paths() -> TestResult {
    let mut stream = StreamingLogMel::new(MelCalibration::default())?;
    let pcm = synthetic_waveform(chunk_available_at_samples(2));
    let _ = stream.append(&pcm)?;
    assert_eq!(stream.chunks_final(), 3);

    // Unfinalized chunk 3 returns Ok(None).
    assert!(stream.history_window(3, 300, 0)?.is_none());

    // start_frame > chunk * CHUNK_FRAMES returns InvalidArg even when chunk is finalized.
    assert!(matches!(
        stream.history_window(2, 300, 2 * CHUNK_FRAMES + 1),
        Err(FishAudioError::InvalidArg {
            field: "start_frame",
            ..
        })
    ));

    // Exact boundary start_frame == chunk * CHUNK_FRAMES returns 32 valid frames at right edge.
    let w_exact = stream
        .history_window(2, 64, 2 * CHUNK_FRAMES)?
        .ok_or("expected chunk 2 window")?;
    assert_eq!(w_exact.len(), N_MELS * 64);
    for m in 0..N_MELS {
        for t in 0..32 {
            assert_eq!(w_exact[m * 64 + t], 0.0);
        }
    }

    // Small window_frames (< 32) returns exact trailing slice with zero left padding.
    let w_small = stream
        .history_window(2, 16, 0)?
        .ok_or("expected small window")?;
    assert_eq!(w_small.len(), N_MELS * 16);
    let w_full = stream
        .history_window(2, 32, 2 * CHUNK_FRAMES)?
        .ok_or("expected 32-frame window")?;
    for m in 0..N_MELS {
        for t in 0..16 {
            assert_eq!(w_small[m * 16 + t], w_full[m * 32 + 16 + t]);
        }
    }
    Ok(())
}

#[test]
fn e2e_streaming_mel_nan_pos_inf_neg_inf_rejection_preserves_state() -> TestResult {
    let mut stream = StreamingLogMel::new(MelCalibration::default())?;
    let good = synthetic_waveform(1000);
    let added = stream.append(&good)?;
    let seen_before = stream.samples_seen();
    let frames_before = stream.frames_final();

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut corrupt = vec![0.0_f32; 200];
        corrupt[100] = bad;
        assert!(matches!(
            stream.append(&corrupt),
            Err(FishAudioError::InvalidArg {
                field: "samples",
                ..
            })
        ));
        assert_eq!(stream.samples_seen(), seen_before);
        assert_eq!(stream.frames_final(), frames_before);
    }

    // Valid append after rejected inputs continues with zero corruption.
    let tail = synthetic_waveform(chunk_available_at_samples(0) - seen_before);
    let added2 = stream.append(&tail)?;
    assert_eq!(added + added2, CHUNK_FRAMES);
    assert_eq!(stream.chunks_final(), 1);
    Ok(())
}

#[test]
fn e2e_streaming_mel_long_stream_with_rolling_trim_matches_offline_tail() -> TestResult {
    let total_samples = SAMPLE_RATE * 10; // 10 s = 160,000 samples (~31 chunks)
    let pcm = synthetic_waveform(total_samples);
    let cal = MelCalibration::default();
    let offline = LogMelSpectrogram::new(cal.clone())?;
    let (off_mel, off_frames) = offline.forward_mel_major(&pcm)?;

    let mut stream = StreamingLogMel::new(cal)?;
    let packet_sizes = [320_usize, 640, 1280, 160, 480, 960];
    let mut pos = 0_usize;
    let mut step = 0_usize;
    while pos < pcm.len() {
        let take = packet_sizes[step % packet_sizes.len()].min(pcm.len() - pos);
        let _ = stream.append(&pcm[pos..pos + take])?;
        if stream.frames_final() > 400 {
            stream.trim_before(stream.frames_final() - 350);
        }
        pos += take;
        step += 1;
    }
    assert_eq!(stream.samples_seen(), total_samples);
    assert_eq!(stream.frames_final(), off_frames);

    let last_chunk = stream.chunks_final() - 1;
    let hi = (last_chunk + 1) * CHUNK_FRAMES;
    let lo = hi - 300;
    let win = stream
        .history_window(last_chunk, 300, lo)?
        .ok_or("expected final chunk window")?;
    for m in 0..N_MELS {
        for dt in 0..300 {
            assert!((win[m * 300 + dt] - off_mel[m * off_frames + lo + dt]).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn e2e_stft_geometry_monotonicity_and_inverse_identities() {
    assert_eq!(CHUNK_SAMPLES, CHUNK_FRAMES * HOP_LENGTH);
    assert_eq!(CHUNK_OVERHANG_SAMPLES, WIN_LENGTH - HOP_LENGTH);
    assert_eq!(N_FREQS, N_FFT / 2 + 1);

    // Monotonicity across 0..5000 samples.
    let mut prev = 0_usize;
    for s in 0..5000 {
        let f = frames_available(s);
        assert!(f >= prev);
        prev = f;
    }

    // Exact inverse identities across 1..=200 frames.
    assert_eq!(samples_needed(0), 0);
    for f in 1..=200 {
        let n = samples_needed(f);
        assert_eq!(frames_available(n), f);
        assert_eq!(frames_available(n - 1), f - 1);
    }

    // Constant chunk stride across chunks 0..50.
    for c in 0..50 {
        assert_eq!(
            chunk_available_at_samples(c + 1) - chunk_available_at_samples(c),
            CHUNK_SAMPLES
        );
    }
}

#[test]
fn e2e_log_mel_short_clips_below_win_length_and_exact_win_length() -> TestResult {
    let mel = LogMelSpectrogram::new(MelCalibration::default())?;
    for n in [0_usize, 1, 160, 399] {
        let (buf, frames) = mel.forward_mel_major(&vec![0.1_f32; n])?;
        assert_eq!(frames, 0);
        assert!(buf.is_empty());
    }
    let (b1, f1) = mel.forward_mel_major(&vec![0.1_f32; WIN_LENGTH])?;
    assert_eq!(f1, 1);
    assert_eq!(b1.len(), N_MELS);

    let (b1b, f1b) = mel.forward_mel_major(&vec![0.1_f32; WIN_LENGTH + HOP_LENGTH - 1])?;
    assert_eq!(f1b, 1);
    assert_eq!(b1b.len(), N_MELS);

    let (b2, f2) = mel.forward_mel_major(&vec![0.1_f32; WIN_LENGTH + HOP_LENGTH])?;
    assert_eq!(f2, 2);
    assert_eq!(b2.len(), N_MELS * 2);
    Ok(())
}

#[test]
fn e2e_log_mel_non_finite_offline_rejection() -> TestResult {
    let mel = LogMelSpectrogram::new(MelCalibration::default())?;
    for pos in [0_usize, 200, 399] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut buf = vec![0.0_f32; 400];
            buf[pos] = bad;
            assert!(mel.compute_raw_log10_frames(&buf).is_err());
            assert!(mel.forward_mel_major(&buf).is_err());
        }
    }
    Ok(())
}

// ============================================================================
// B. MelCalibration, Spectral Invariants & Slaney Filterbank (7)
// ============================================================================

#[test]
fn e2e_mel_calibration_custom_floor_offset_scale_affine_linearity() -> TestResult {
    let custom = MelCalibration {
        f_min: 100.0,
        f_max: 4_000.0,
        floor: -8.0,
        norm_offset: 6.0,
        norm_scale: 2.0,
        ..MelCalibration::default()
    };
    custom.validate()?;
    let mel = LogMelSpectrogram::new(custom.clone())?;
    let pcm = synthetic_waveform(2000);
    let raw = mel.compute_raw_log10_frames(&pcm)?;
    let (norm, frames) = mel.forward_mel_major(&pcm)?;
    assert_eq!(frames, frames_available(pcm.len()));

    for t in 0..frames {
        for m in 0..N_MELS {
            let expected = (raw[t * N_MELS + m].max(-8.0) + 6.0) / 2.0;
            assert!((norm[m * frames + t] - expected).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn e2e_mel_calibration_load_from_json_defaults_and_corrupt_rejection() -> TestResult {
    let dir = tempfile::tempdir()?;

    // Missing file fails.
    assert!(MelCalibration::load(&dir.path().join("missing.json")).is_err());

    // Empty JSON object fills exact defaults.
    let def_path = dir.path().join("defaults.json");
    std::fs::write(&def_path, "{}")?;
    let loaded = MelCalibration::load(&def_path)?;
    assert_eq!(loaded, MelCalibration::default());
    assert!((loaded.floor - DEFAULT_LOG10_FLOOR).abs() < 1e-6);
    assert_eq!(loaded.f_min, F_MIN);
    assert_eq!(loaded.f_max, F_MAX);

    // Corrupt JSON fails.
    let bad_json = dir.path().join("corrupt.json");
    std::fs::write(&bad_json, "{bad")?;
    assert!(MelCalibration::load(&bad_json).is_err());

    // Out-of-range fields fail validation on load.
    for payload in [
        r#"{"norm_scale": -2.0}"#,
        r#"{"f_min": -10.0}"#,
        r#"{"win_length": 512}"#,
        r#"{"hop_length": 80}"#,
    ] {
        let p = dir.path().join("invalid.json");
        std::fs::write(&p, payload)?;
        assert!(MelCalibration::load(&p).is_err());
    }
    Ok(())
}

#[test]
fn e2e_spectral_silence_exact_floor_constant_across_all_bins_and_frames() -> TestResult {
    let cal = MelCalibration::default();
    let expected = cal.normalize_log10_value(-10.0);
    let mel = LogMelSpectrogram::new(cal)?;

    let (pos_zero, f1) = mel.forward_mel_major(&vec![0.0_f32; 4000])?;
    let (neg_zero, f2) = mel.forward_mel_major(&vec![-0.0_f32; 4000])?;
    assert_eq!(f1, f2);
    assert!(f1 > 0);
    assert!(pos_zero.iter().all(|&v| (v - expected).abs() < 1e-6));
    assert_eq!(pos_zero, neg_zero);
    Ok(())
}

#[test]
fn e2e_spectral_impulse_broadband_energy_and_frame_localization() -> TestResult {
    let cal = MelCalibration::default();
    let floor_val = cal.normalize_log10_value(-10.0);
    let mel = LogMelSpectrogram::new(cal)?;

    let mut pcm = vec![0.0_f32; 3200];
    pcm[1600] = 1.0; // Single Dirac impulse at sample 1600 -> falls inside frames covering [1600]
    let (spec, frames) = mel.forward_mel_major(&pcm)?;

    // Frame 0 covers [0..400), far before impulse -> exact silence floor everywhere.
    for m in 0..N_MELS {
        assert!((spec[m * frames] - floor_val).abs() < 1e-6);
    }

    // Frame 9 covers [1440..1840), centered near 1600 -> broadband energy across low/mid/high bins!
    let low_band = spec[10 * frames + 9];
    let mid_band = spec[64 * frames + 9];
    let high_band = spec[115 * frames + 9];
    assert!(low_band > floor_val + 0.1);
    assert!(mid_band > floor_val + 0.1);
    assert!(high_band > floor_val + 0.1);
    Ok(())
}

#[test]
fn e2e_spectral_sine_sweep_monotonic_peak_mel_bin_and_amplitude_scaling() -> TestResult {
    let cal = MelCalibration::default();
    let mel = LogMelSpectrogram::new(cal.clone())?;

    let mut prev_peak = 0_usize;
    for (idx, hz) in [250.0_f32, 500.0, 1000.0, 2000.0, 4000.0, 6000.0]
        .into_iter()
        .enumerate()
    {
        let (spec, frames) = mel.forward_mel_major(&sine_wave(hz, 0.5, 4000))?;
        let peak = (0..N_MELS)
            .max_by(|&a, &b| {
                let sa: f32 = spec[a * frames..(a + 1) * frames].iter().sum();
                let sb: f32 = spec[b * frames..(b + 1) * frames].iter().sum();
                sa.total_cmp(&sb)
            })
            .unwrap_or(0);
        if idx > 0 {
            assert!(
                peak > prev_peak,
                "non-monotonic peak bin at {hz} Hz: {peak} <= {prev_peak}"
            );
        }
        prev_peak = peak;
    }

    // 10x amplitude increase -> 100x power -> +2.0 in log10 -> +2.0 / norm_scale in normalized mel!
    let (s_lo, f_lo) = mel.forward_mel_major(&sine_wave(1000.0, 0.05, 3200))?;
    let (s_hi, f_hi) = mel.forward_mel_major(&sine_wave(1000.0, 0.50, 3200))?;
    assert_eq!(f_lo, f_hi);
    let peak_bin = (0..N_MELS)
        .max_by(|&a, &b| s_hi[a * f_hi + 5].total_cmp(&s_hi[b * f_hi + 5]))
        .unwrap_or(0);
    let diff = s_hi[peak_bin * f_hi + 5] - s_lo[peak_bin * f_lo + 5];
    let expected_diff = 2.0 / cal.norm_scale;
    assert!(
        (diff - expected_diff).abs() < 1e-4,
        "10x amplitude shift: diff={diff}, expected={expected_diff}"
    );
    Ok(())
}

#[test]
fn e2e_spectral_dc_offset_concentrated_in_lowest_mel_bins() -> TestResult {
    let cal = MelCalibration::default();
    let mel = LogMelSpectrogram::new(cal)?;
    let (spec, frames) = mel.forward_mel_major(&vec![0.5_f32; 2000])?;

    let low = spec[0]; // bin 0, frame 0
    let mid = spec[64 * frames];
    let high = spec[120 * frames];
    assert!(
        low > mid + 0.5 && low > high + 0.5,
        "expected DC energy in bin 0 ({low}) >> mid ({mid}) / high ({high})"
    );
    Ok(())
}

#[test]
fn e2e_slaney_mel_filterbank_partition_triangular_and_edge_frequencies() {
    let fb = build_slaney_mel_fbanks(N_FREQS, 0.0, 8_000.0, N_MELS, SAMPLE_RATE);
    assert_eq!(fb.len(), N_MELS * N_FREQS);

    let mut prev_peak_k = 0_usize;
    for m in 0..N_MELS {
        let row = &fb[m * N_FREQS..(m + 1) * N_FREQS];
        let row_sum: f32 = row.iter().sum();
        assert!(row_sum > 0.0, "mel bin {m} has zero filterbank support");
        let peak_k = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        assert!(peak_k >= prev_peak_k);
        prev_peak_k = peak_k;
    }

    // Band-limited filterbank [300, 3400] Hz has exact zero weights at DC (k=0) and Nyquist
    // (k=200).
    let narrow = build_slaney_mel_fbanks(N_FREQS, 300.0, 3400.0, N_MELS, SAMPLE_RATE);
    for m in 0..N_MELS {
        assert_eq!(narrow[m * N_FREQS], 0.0);
        assert_eq!(narrow[m * N_FREQS + (N_FREQS - 1)], 0.0);
    }
}

// ============================================================================
// C. FishAudioEncoderConfig & feat_extract_output_len Boundaries (5)
// ============================================================================

#[test]
fn e2e_encoder_config_serde_defaults_and_conv_chunksize_alias() -> TestResult {
    let empty: FishAudioEncoderConfig = serde_json::from_str("{}")?;
    assert_eq!(empty, FishAudioEncoderConfig::default());
    empty.validate()?;

    // Legacy `conv_chunksize` alias maps to `conv_block_limit`.
    let aliased: FishAudioEncoderConfig = serde_json::from_str(r#"{"conv_chunksize": 250}"#)?;
    assert_eq!(aliased.conv_block_limit, 250);

    let roundtrip: FishAudioEncoderConfig = serde_json::from_str(&serde_json::to_string(&empty)?)?;
    assert_eq!(roundtrip, empty);
    Ok(())
}

#[test]
fn e2e_encoder_config_boundary_validation_all_error_fields() {
    let base = FishAudioEncoderConfig::default();

    // "block" attention_segment_mode is valid.
    let block_mode = FishAudioEncoderConfig {
        attention_segment_mode: "block".to_owned(),
        ..base.clone()
    };
    assert!(block_mode.validate().is_ok());

    let bad_cases = [
        FishAudioEncoderConfig {
            n_window: 0,
            ..base.clone()
        },
        FishAudioEncoderConfig {
            n_window: 49,
            ..base.clone()
        },
        FishAudioEncoderConfig {
            n_window: 51,
            ..base.clone()
        },
        FishAudioEncoderConfig {
            encoder_attention_heads: 0,
            ..base.clone()
        },
        FishAudioEncoderConfig {
            d_model: 130,
            encoder_attention_heads: 4,
            ..base.clone()
        },
        FishAudioEncoderConfig {
            pe_mode: String::new(),
            ..base.clone()
        },
        FishAudioEncoderConfig {
            pe_mode: "learned".to_owned(),
            ..base.clone()
        },
        FishAudioEncoderConfig {
            attention_segment_mode: String::new(),
            ..base.clone()
        },
        FishAudioEncoderConfig {
            attention_segment_mode: "window".to_owned(),
            ..base
        },
    ];
    for cfg in bad_cases {
        assert!(matches!(
            cfg.validate(),
            Err(FishAudioError::InvalidArg { .. })
        ));
    }
}

#[test]
fn e2e_encoder_config_derived_geometry_and_window_layer_overrides() {
    let mut cfg = FishAudioEncoderConfig {
        num_mel_bins: 129,
        d_model: 256,
        encoder_attention_heads: 4,
        downsample_hidden_size: 16,
        proj_hidden_dim: None,
        attention_window_size: Some([127, 0]),
        first_layer_attention_window_size: Some([63, 0]),
        ..FishAudioEncoderConfig::default()
    };
    assert_eq!(cfg.head_dim(), 64);
    // 129 -> ceil(65) -> ceil(33) -> ceil(17) => 16 * 17 = 272.
    assert_eq!(cfg.conv_out_in_dim(), 16 * 17);
    assert_eq!(cfg.proj_hidden(), 256);

    cfg.proj_hidden_dim = Some(512);
    assert_eq!(cfg.proj_hidden(), 512);
    assert_eq!(cfg.window_for_layer(0), Some([63, 0]));
    assert_eq!(cfg.window_for_layer(1), Some([127, 0]));

    cfg.attention_window_size = None;
    cfg.first_layer_attention_window_size = None;
    assert_eq!(cfg.window_for_layer(0), None);
    assert_eq!(cfg.window_for_layer(5), None);
}

#[test]
fn e2e_feat_extract_output_len_exhaustive_block_and_tail_invariants() {
    assert_eq!(feat_extract_output_len(0), 0);
    let mut prev = 0_usize;
    for n in 0..=450 {
        let out = feat_extract_output_len(n);
        assert!(out >= prev, "non-monotonic at n={n}");
        prev = out;
        if n <= 350 {
            assert_eq!(
                feat_extract_output_len(n + 100),
                out + 13,
                "100-frame block periodicity broken at n={n}"
            );
        }
    }
}

#[test]
fn e2e_encoder_params_repr_c_layout_and_error_display() {
    assert_eq!(std::mem::size_of::<Conv2dParams>(), 7 * 4);
    assert_eq!(std::mem::size_of::<ConvPackParams>(), 4 * 4);
    assert_eq!(std::mem::size_of::<LinearParams>(), 5 * 4);
    assert_eq!(std::mem::size_of::<LayerNormParams>(), 3 * 4);
    assert_eq!(std::mem::size_of::<AudioRopeParams>(), 4 * 4);
    assert_eq!(std::mem::size_of::<AudioSdpaParams>(), 6 * 4);
    assert_eq!(std::mem::size_of::<ElemParams>(), 3 * 4);

    let err = FishAudioError::Weight {
        name: "audio_encoder.conv2d1.weight".into(),
        reason: "missing".into(),
    };
    assert!(err.to_string().contains("conv2d1.weight"));
}

// ============================================================================
// D. Metal GPU Synthetic FishAudioEncoder & Kernel Parity (5)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::collections::BTreeMap;

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::TempDir;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, SafetensorsRepo};
    use tensa_fish_realtime::audio_encoder::{
        FishAudioEncoder, FishAudioEncoderConfig, FishAudioError, FishAudioKernels,
        LogMelSpectrogram, MelCalibration, N_MELS, feat_extract_output_len,
    };
    use tensa_metal::MetalContext;
    use tensa_qwen4_backend::Qwen4Kernels;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn bf16_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.023 + seed).sin()) * 0.03;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn read_bf16_buf(
        dev: &MetalContext,
        buf: &tensa_metal::MetalBuffer,
        elems: usize,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut bytes = vec![0_u8; elems * 2];
        dev.read_device_bytes_at(buf, 0, &mut bytes)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect())
    }

    fn build_synthetic_encoder_repo(
        cfg: &FishAudioEncoderConfig,
        drop_key: Option<&str>,
    ) -> Result<TempDir, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let ds = cfg.downsample_hidden_size;
        let d = cfg.d_model;
        let ffn = cfg.encoder_ffn_dim;
        let proj_h = cfg.proj_hidden();
        let out_d = cfg.output_dim;
        let conv_in = cfg.conv_out_in_dim();

        let mut storage: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>, seed: f32| {
            if drop_key == Some(name.as_str()) {
                return;
            }
            let elems: usize = shape.iter().product();
            storage.insert(name, (shape, bf16_bytes(elems, seed)));
        };

        let p = "audio_encoder";
        add(format!("{p}.conv2d1.weight"), vec![ds, 1, 3, 3], 0.1);
        add(format!("{p}.conv2d1.bias"), vec![ds], 0.2);
        add(format!("{p}.conv2d2.weight"), vec![ds, ds, 3, 3], 0.3);
        add(format!("{p}.conv2d2.bias"), vec![ds], 0.4);
        add(format!("{p}.conv2d3.weight"), vec![ds, ds, 3, 3], 0.5);
        add(format!("{p}.conv2d3.bias"), vec![ds], 0.6);
        add(format!("{p}.conv_out.weight"), vec![d, conv_in], 0.7);
        for l in 0..cfg.encoder_layers {
            let lp = format!("{p}.layers.{l}");
            let s = (l + 1) as f32;
            add(
                format!("{lp}.self_attn_layer_norm.weight"),
                vec![d],
                s + 0.1,
            );
            add(format!("{lp}.self_attn_layer_norm.bias"), vec![d], s + 0.2);
            add(format!("{lp}.self_attn.q_proj.weight"), vec![d, d], s + 0.3);
            add(format!("{lp}.self_attn.q_proj.bias"), vec![d], s + 0.4);
            add(format!("{lp}.self_attn.k_proj.weight"), vec![d, d], s + 0.5);
            add(format!("{lp}.self_attn.k_proj.bias"), vec![d], s + 0.6);
            add(format!("{lp}.self_attn.v_proj.weight"), vec![d, d], s + 0.7);
            add(format!("{lp}.self_attn.v_proj.bias"), vec![d], s + 0.8);
            add(
                format!("{lp}.self_attn.out_proj.weight"),
                vec![d, d],
                s + 0.9,
            );
            add(format!("{lp}.self_attn.out_proj.bias"), vec![d], s + 1.0);
            add(format!("{lp}.final_layer_norm.weight"), vec![d], s + 1.1);
            add(format!("{lp}.final_layer_norm.bias"), vec![d], s + 1.2);
            add(format!("{lp}.fc1.weight"), vec![ffn, d], s + 1.3);
            add(format!("{lp}.fc1.bias"), vec![ffn], s + 1.4);
            add(format!("{lp}.fc2.weight"), vec![d, ffn], s + 1.5);
            add(format!("{lp}.fc2.bias"), vec![d], s + 1.6);
        }
        add(format!("{p}.ln_post.weight"), vec![d], 5.1);
        add(format!("{p}.ln_post.bias"), vec![d], 5.2);
        add(format!("{p}.proj1.weight"), vec![proj_h, d], 5.3);
        add(format!("{p}.proj1.bias"), vec![proj_h], 5.4);
        add(format!("{p}.proj2.weight"), vec![out_d, proj_h], 5.5);
        add(format!("{p}.proj2.bias"), vec![out_d], 5.6);

        let views: BTreeMap<String, TensorView<'_>> = storage
            .iter()
            .map(|(k, (shape, bytes))| {
                let tv = TensorView::new(Dtype::BF16, shape.clone(), bytes)
                    .unwrap_or_else(|e| panic!("view {k}: {e}"));
                (k.clone(), tv)
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))?;
        Ok(dir)
    }

    fn compact_encoder_cfg(segment_mode: &str, ds: usize) -> FishAudioEncoderConfig {
        FishAudioEncoderConfig {
            num_mel_bins: N_MELS,
            d_model: 128,
            encoder_layers: 2,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            downsample_hidden_size: ds,
            output_dim: 192,
            proj_hidden_dim: Some(128),
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 4096,
            pe_mode: "rope".to_owned(),
            rope_base: 10_000,
            attention_segment_mode: segment_mode.to_owned(),
            attention_window_size: Some([255, 0]),
            first_layer_attention_window_size: None,
            conv_block_limit: 500,
            scale_embedding: false,
        }
    }

    #[test]
    fn e2e_metal_encoder_load_single_and_multi_segment_concatenation_parity() -> TestResult {
        // ds=16 exercises the fast im2col + GEMM Conv2d stages 2 & 3 on Metal!
        let cfg = compact_encoder_cfg("sample", 16);
        let dir = build_synthetic_encoder_repo(&cfg, None)?;
        let dev = MetalContext::new()?;
        let audio_k = FishAudioKernels::load(&dev)?;
        let qwen_k = Qwen4Kernels::load(&dev)?;
        let repo = SafetensorsRepo::open(dir.path())?;
        let enc = FishAudioEncoder::load(&dev, &repo, cfg.clone(), "audio_encoder")?;
        assert!(enc.memory_bytes() > 0);

        let mel = LogMelSpectrogram::new(MelCalibration::default())?;
        let (m1, f1) = mel.forward_mel_major(&super::sine_wave(440.0, 0.3, 8_000))?;
        let (m2, f2) = mel.forward_mel_major(&super::sine_wave(1200.0, 0.4, 16_000))?;

        let out1 = enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &m1, &[f1])?;
        let out2 = enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &m2, &[f2])?;

        // Concatenate along time axis (mel-major [128, f1 + f2]) and encode together.
        let total_t = f1 + f2;
        let mut concat = vec![0.0_f32; N_MELS * total_t];
        for m in 0..N_MELS {
            concat[m * total_t..m * total_t + f1].copy_from_slice(&m1[m * f1..(m + 1) * f1]);
            concat[m * total_t + f1..m * total_t + total_t]
                .copy_from_slice(&m2[m * f2..(m + 1) * f2]);
        }
        let out_both = enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &concat, &[f1, f2])?;
        assert_eq!(
            out_both.segment_frames,
            vec![out1.total_frames, out2.total_frames]
        );
        assert_eq!(out_both.total_frames, out1.total_frames + out2.total_frames);

        let v1 = read_bf16_buf(
            &dev,
            &out1.hidden_states,
            out1.total_frames * cfg.output_dim,
        )?;
        let v2 = read_bf16_buf(
            &dev,
            &out2.hidden_states,
            out2.total_frames * cfg.output_dim,
        )?;
        let vb = read_bf16_buf(
            &dev,
            &out_both.hidden_states,
            out_both.total_frames * cfg.output_dim,
        )?;
        assert!(vb.iter().all(|v| v.is_finite()));
        for (a, b) in v1.iter().zip(&vb[..v1.len()]) {
            assert!((a - b).abs() < 2e-2, "seg1 mismatch: {a} vs {b}");
        }
        for (a, b) in v2.iter().zip(&vb[v1.len()..]) {
            assert!((a - b).abs() < 2e-2, "seg2 mismatch: {a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_encoder_block_segment_mode_and_multi_100_frame_tail() -> TestResult {
        let cfg = compact_encoder_cfg("block", 8);
        let dir = build_synthetic_encoder_repo(&cfg, None)?;
        let dev = MetalContext::new()?;
        let audio_k = FishAudioKernels::load(&dev)?;
        let qwen_k = Qwen4Kernels::load(&dev)?;
        let repo = SafetensorsRepo::open(dir.path())?;
        let enc = FishAudioEncoder::load(&dev, &repo, cfg.clone(), "audio_encoder")?;

        // Non-multiple-of-100 mel lengths: 137 and 250 frames.
        let total_t = 137 + 250;
        let mels: Vec<f32> = (0..N_MELS * total_t)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let r1 = enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &mels, &[137, 250])?;
        let r2 = enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &mels, &[137, 250])?;

        assert_eq!(
            r1.segment_frames,
            vec![feat_extract_output_len(137), feat_extract_output_len(250)]
        );
        let d1 = read_bf16_buf(&dev, &r1.hidden_states, r1.total_frames * cfg.output_dim)?;
        let d2 = read_bf16_buf(&dev, &r2.hidden_states, r2.total_frames * cfg.output_dim)?;
        assert!(d1.iter().all(|v| v.is_finite()));
        assert_eq!(d1, d2, "encoder output must be bit-deterministic");
        Ok(())
    }

    #[test]
    fn e2e_metal_encoder_rejects_empty_segments_shape_mismatch_and_missing_weights() -> TestResult {
        let cfg = compact_encoder_cfg("sample", 8);
        let dev = MetalContext::new()?;

        // Missing weight tensor fails load with Weight error.
        let bad_dir = build_synthetic_encoder_repo(&cfg, Some("audio_encoder.proj2.weight"))?;
        let bad_repo = SafetensorsRepo::open(bad_dir.path())?;
        assert!(matches!(
            FishAudioEncoder::load(&dev, &bad_repo, cfg.clone(), "audio_encoder"),
            Err(FishAudioError::Weight { .. })
        ));

        let ok_dir = build_synthetic_encoder_repo(&cfg, None)?;
        let ok_repo = SafetensorsRepo::open(ok_dir.path())?;
        let enc = FishAudioEncoder::load(&dev, &ok_repo, cfg, "audio_encoder")?;
        let audio_k = FishAudioKernels::load(&dev)?;
        let qwen_k = Qwen4Kernels::load(&dev)?;

        // Empty feature_lens, all-zero feature_lens, and wrong mel_features length rejected.
        assert!(matches!(
            enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &[], &[]),
            Err(FishAudioError::InvalidArg {
                field: "feature_lens",
                ..
            })
        ));
        assert!(matches!(
            enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &[], &[0]),
            Err(FishAudioError::InvalidArg {
                field: "feature_lens",
                ..
            })
        ));
        assert!(matches!(
            enc.encode_mel_segments(&dev, &audio_k, &qwen_k, &[0.0; 10], &[5]),
            Err(FishAudioError::InvalidArg {
                field: "mel_features",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn e2e_metal_kernels_layernorm_and_residual_add_cpu_reference_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let kernels = FishAudioKernels::load(&dev)?;
        let s = 3_usize;
        let d = 128_usize;

        let x: Vec<f32> = (0..s * d)
            .map(|i| ((i as f32) * 0.17).sin() * 1.5 + 0.3)
            .collect();
        let w: Vec<f32> = (0..d).map(|i| 0.8 + (i as f32) * 0.003).collect();
        let b: Vec<f32> = (0..d).map(|i| -0.2 + (i as f32) * 0.002).collect();

        let to_u16 =
            |xs: &[f32]| -> Vec<u16> { xs.iter().map(|&v| bf16::from_f32(v).to_bits()).collect() };
        let d_x = dev.buffer_from_slice(&to_u16(&x))?;
        let d_w = dev.buffer_from_slice(&to_u16(&w))?;
        let d_b = dev.buffer_from_slice(&to_u16(&b))?;
        let d_out = dev.alloc_buffer(s * d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        kernels.layernorm(
            &mut batch,
            d_x.view(),
            d_w.view(),
            d_b.view(),
            d_out.view(),
            s as u32,
            d as u32,
            1e-5,
        )?;
        batch.commit_and_wait()?;
        let got_ln = read_bf16_buf(&dev, &d_out, s * d)?;

        for row in 0..s {
            let xr: Vec<f64> = x[row * d..(row + 1) * d]
                .iter()
                .map(|&v| f64::from(bf16::from_f32(v).to_f32()))
                .collect();
            let mean = xr.iter().sum::<f64>() / (d as f64);
            let var = xr.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (d as f64);
            let inv_std = 1.0 / (var + 1e-5).sqrt();
            for col in 0..d {
                let wf = f64::from(bf16::from_f32(w[col]).to_f32());
                let bf = f64::from(bf16::from_f32(b[col]).to_f32());
                let exp = ((xr[col] - mean) * inv_std * wf + bf) as f32;
                assert!(
                    (got_ln[row * d + col] - exp).abs() < 2e-2,
                    "LN mismatch r={row} c={col}: {} vs {exp}",
                    got_ln[row * d + col]
                );
            }
        }

        // Verify residual_add in-place: d_out += d_x.
        let mut batch2 = dev.begin_batch()?;
        kernels.residual_add(&mut batch2, d_out.view(), d_x.view(), s as u32, d as u32)?;
        batch2.commit_and_wait()?;
        let got_add = read_bf16_buf(&dev, &d_out, s * d)?;
        for i in 0..s * d {
            let exp = got_ln[i] + bf16::from_f32(x[i]).to_f32();
            assert!((got_add[i] - exp).abs() < 3e-2);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_kernels_gather_and_splice_rows_exact_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let kernels = FishAudioKernels::load(&dev)?;
        let d = 64_usize;
        let src_rows = 8_usize;
        let src_vals: Vec<u16> = (0..src_rows * d)
            .map(|i| bf16::from_f32((i as f32) * 0.01).to_bits())
            .collect();
        let d_src = dev.buffer_from_slice(&src_vals)?;

        // Gather rows [5, 1, 7, 3] into contiguous 4-row output.
        let gather_idx = [5_u32, 1, 7, 3];
        let d_idx = dev.buffer_from_slice(&gather_idx)?;
        let d_gathered = dev.alloc_buffer(4 * d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        kernels.gather_rows(
            &mut batch,
            d_src.view(),
            d_idx.view(),
            d_gathered.view(),
            4,
            d as u32,
        )?;
        batch.commit_and_wait()?;

        let mut got_g = vec![0_u16; 4 * d];
        d_gathered.read_into(&mut got_g)?;
        for (out_r, &src_r) in gather_idx.iter().enumerate() {
            let s0 = (src_r as usize) * d;
            assert_eq!(&got_g[out_r * d..(out_r + 1) * d], &src_vals[s0..s0 + d]);
        }

        // Splice gathered rows [0, 2] into dst rows [4, 1], leaving other dst rows untouched.
        let dst_init = vec![bf16::from_f32(-9.0).to_bits(); 6 * d];
        let d_dst = dev.buffer_from_slice(&dst_init)?;
        let dst_idx = dev.buffer_from_slice(&[4_u32, 1])?;
        let src_idx = dev.buffer_from_slice(&[0_u32, 2])?;

        let mut batch2 = dev.begin_batch()?;
        kernels.splice_rows(
            &mut batch2,
            d_dst.view(),
            d_gathered.view(),
            dst_idx.view(),
            src_idx.view(),
            2,
            d as u32,
        )?;
        batch2.commit_and_wait()?;

        let mut got_dst = vec![0_u16; 6 * d];
        d_dst.read_into(&mut got_dst)?;
        assert_eq!(&got_dst[4 * d..5 * d], &got_g[0..d]);
        assert_eq!(&got_dst[d..2 * d], &got_g[2 * d..3 * d]);
        assert_eq!(&got_dst[0..d], &dst_init[0..d]);
        assert_eq!(&got_dst[2 * d..3 * d], &dst_init[2 * d..3 * d]);
        Ok(())
    }
}
