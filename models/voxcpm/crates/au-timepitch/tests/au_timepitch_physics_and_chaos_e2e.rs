//! Acoustic DFT frequency-peak pitch-shift physics, varispeed combined-rate parity,
//! irregular prime chunk-schedule chaos, 20-cycle reuse, and 8-thread concurrency E2E
//! tests for `voxcpm-au-timepitch` (Domain D52 of `clade:VP-50`, strictly orthogonal to
//! `au_timepitch_e2e.rs`).

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]

use std::{f64::consts::PI, thread};

use tensa_voxcpm_au_timepitch::{
    AuTimePitch, AuTimePitchError, MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const PRIME_SCHEDULE: [usize; 9] = [1, 3, 7, 13, 29, 0, 513, 2, 1024];

fn synth_sine(sample_rate: u32, freq_hz: f64, secs: f64, amp: f32) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(sample_rate) * secs).round() as usize;
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    (0..n)
        .map(|i| {
            let phase = 2.0 * PI * freq_hz * (i as f64) / f64::from(sample_rate);
            (phase.sin() as f32) * amp
        })
        .collect()
}

/// Computes the Hann-windowed DFT magnitude at frequency `freq_hz` over the interior steady-state
/// region `[25%..75%]` (capped at `8192` samples for instant runtime).
fn dft_magnitude_at(samples: &[f32], sample_rate: u32, freq_hz: f64) -> f64 {
    if samples.len() < 32 {
        return 0.0;
    }
    let start = samples.len() / 4;
    let end = (samples.len() * 3 / 4).min(start + 8_192);
    let slice = &samples[start..end];
    let n = slice.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f64 = n as f64;
    let omega = 2.0 * PI * freq_hz / f64::from(sample_rate);

    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (k, &s) in slice.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let kf = k as f64;
        let win = 0.5 * (1.0 - (2.0 * PI * kf / n_f64).cos());
        let x = f64::from(s) * win;
        let ang = omega * kf;
        re += x * ang.cos();
        im -= x * ang.sin();
    }
    (re * re + im * im).sqrt() / n_f64
}

/// Finds the dominant spectral peak in `[min_hz, max_hz]` via coarse-to-fine DFT search
/// (`4 Hz` coarse grid refined to `0.5 Hz` around the peak).
fn dft_peak_hz(samples: &[f32], sample_rate: u32, min_hz: f64, max_hz: f64) -> f64 {
    let mut best_freq = min_hz;
    let mut best_mag = -1.0_f64;

    let mut f = min_hz;
    while f <= max_hz {
        let mag = dft_magnitude_at(samples, sample_rate, f);
        if mag > best_mag {
            best_mag = mag;
            best_freq = f;
        }
        f += 4.0;
    }

    let refine_lo = (best_freq - 6.0).max(min_hz);
    let refine_hi = (best_freq + 6.0).min(max_hz);
    let mut rf = refine_lo;
    while rf <= refine_hi {
        let mag = dft_magnitude_at(samples, sample_rate, rf);
        if mag > best_mag {
            best_mag = mag;
            best_freq = rf;
        }
        rf += 0.5;
    }
    best_freq
}

fn run_schedule(
    sr: u32,
    speed: f32,
    preserve_pitch: bool,
    pitch_semitones: f32,
    input: &[f32],
    schedule: &[usize],
) -> Result<Vec<f32>, AuTimePitchError> {
    let mut tp = AuTimePitch::new(sr, speed, preserve_pitch, pitch_semitones)?;
    let mut out = Vec::new();
    let mut pos = 0_usize;
    let mut step = 0_usize;
    while pos < input.len() {
        let sz = schedule[step % schedule.len()];
        step += 1;
        let end = (pos + sz).min(input.len());
        out.extend(tp.push(&input[pos..end])?);
        pos = end;
    }
    out.extend(tp.finish()?);
    Ok(out)
}

fn run_offline(
    sr: u32,
    speed: f32,
    preserve_pitch: bool,
    pitch_semitones: f32,
    input: &[f32],
) -> Result<Vec<f32>, AuTimePitchError> {
    let mut tp = AuTimePitch::new(sr, speed, preserve_pitch, pitch_semitones)?;
    let mut out = tp.push(input)?;
    out.extend(tp.finish()?);
    Ok(out)
}

// ============================================================================
// Section 1: DFT Frequency-Peak Pitch-Shift & Varispeed Physics (9 tests)
// ============================================================================

#[test]
fn physics_dft_440hz_pitch_shift_plus_6_semitones_preserve_duration() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);
    let out = run_offline(sr, 1.0, true, 6.0, &input)?;

    assert_eq!(
        out.len(),
        input.len(),
        "preserve_pitch duration must be exact"
    );
    let expected_hz = 440.0 * 2.0_f64.powf(6.0 / 12.0); // ~622.25 Hz
    let peak = dft_peak_hz(&out, sr, 200.0, 1_000.0);
    assert!(
        (peak - expected_hz).abs() < 12.0,
        "+6st DFT peak expected ~{expected_hz:.2} Hz, got {peak:.2} Hz"
    );
    Ok(())
}

#[test]
fn physics_dft_440hz_pitch_shift_minus_6_semitones_preserve_duration() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);
    let out = run_offline(sr, 1.0, true, -6.0, &input)?;

    assert_eq!(
        out.len(),
        input.len(),
        "preserve_pitch duration must be exact"
    );
    let expected_hz = 440.0 * 2.0_f64.powf(-6.0 / 12.0); // ~311.13 Hz
    let peak = dft_peak_hz(&out, sr, 150.0, 800.0);
    assert!(
        (peak - expected_hz).abs() < 10.0,
        "-6st DFT peak expected ~{expected_hz:.2} Hz, got {peak:.2} Hz"
    );
    Ok(())
}

#[test]
fn physics_dft_440hz_pitch_shift_plus_5_and_minus_3_semitones_preserve_duration() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);

    for semitones in [5.0_f32, -3.0_f32] {
        let out = run_offline(sr, 1.0, true, semitones, &input)?;
        assert_eq!(out.len(), input.len());
        let expected_hz = 440.0 * 2.0_f64.powf(f64::from(semitones) / 12.0);
        let peak = dft_peak_hz(&out, sr, 200.0, 900.0);
        assert!(
            (peak - expected_hz).abs() < 12.0,
            "{semitones:+}st DFT peak expected ~{expected_hz:.2} Hz, got {peak:.2} Hz"
        );
    }
    Ok(())
}

#[test]
fn physics_dft_out_of_range_octave_plus12_minus12_plus7_rejected() {
    for bad_pitch in [12.0_f32, -12.0, 7.0, -7.0, 6.001, -6.001] {
        for preserve_pitch in [true, false] {
            let err = AuTimePitch::new(48_000, 1.0, preserve_pitch, bad_pitch);
            assert!(
                matches!(err, Err(AuTimePitchError::InvalidParameter(_))),
                "out-of-range pitch={bad_pitch} (preserve={preserve_pitch}) must be rejected"
            );
        }
    }
}

#[test]
fn physics_dft_time_stretch_preserve_pitch_keeps_440hz_spectral_peak() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);

    for speed in [0.75_f32, 1.5_f32] {
        let out = run_offline(sr, speed, true, 0.0, &input)?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let expected_len = (input.len() as f64 / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected_len);

        let peak = dft_peak_hz(&out, sr, 200.0, 900.0);
        assert!(
            (peak - 440.0).abs() < 10.0,
            "preserve_pitch speed={speed} must hold 440 Hz peak, got {peak:.2} Hz"
        );
    }
    Ok(())
}

#[test]
fn physics_varispeed_combined_speed_1_25_and_pitch_plus_6_rate_and_dft_parity() -> TestResult {
    // Locks PR #201 varispeed combined-rate parity across macOS AUVarispeed & fallback.rs!
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);
    let speed = 1.25_f32;
    let pitch = 6.0_f32;

    let combined_rate = f64::from(speed) * 2.0_f64.powf(f64::from(pitch) / 12.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let expected_len = (input.len() as f64 / combined_rate).round() as usize;
    let expected_hz = 440.0 * combined_rate; // ~777.82 Hz

    let out = run_offline(sr, speed, false, pitch, &input)?;
    assert_eq!(
        out.len(),
        expected_len,
        "varispeed combined rate length mismatch"
    );

    let peak = dft_peak_hz(&out, sr, 300.0, 1_200.0);
    assert!(
        (peak - expected_hz).abs() < 12.0,
        "varispeed DFT peak expected ~{expected_hz:.2} Hz, got {peak:.2} Hz"
    );
    Ok(())
}

#[test]
fn physics_varispeed_combined_speed_0_8_and_pitch_minus_4_rate_and_dft_parity() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);
    let speed = 0.8_f32;
    let pitch = -4.0_f32;

    let combined_rate = f64::from(speed) * 2.0_f64.powf(f64::from(pitch) / 12.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let expected_len = (input.len() as f64 / combined_rate).round() as usize;
    let expected_hz = 440.0 * combined_rate; // ~279.38 Hz

    let out = run_offline(sr, speed, false, pitch, &input)?;
    assert_eq!(out.len(), expected_len);

    let peak = dft_peak_hz(&out, sr, 120.0, 600.0);
    assert!(
        (peak - expected_hz).abs() < 10.0,
        "varispeed slow+down DFT peak expected ~{expected_hz:.2} Hz, got {peak:.2} Hz"
    );
    Ok(())
}

#[test]
fn physics_varispeed_canceling_speed_and_pitch_near_unity_rate() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 1.0, 0.5);
    // Choose speed = 2^(-3/12) and pitch = +3.0 st -> combined_rate == 1.0!
    let speed = 2.0_f32.powf(-3.0 / 12.0);
    let pitch = 3.0_f32;

    let out = run_offline(sr, speed, false, pitch, &input)?;
    assert!(
        out.len().abs_diff(input.len()) <= 2,
        "canceling varispeed rate should preserve duration: {} vs {}",
        out.len(),
        input.len()
    );
    let peak = dft_peak_hz(&out, sr, 250.0, 700.0);
    assert!(
        (peak - 440.0).abs() < 10.0,
        "canceling varispeed rate should hold 440 Hz peak, got {peak:.2} Hz"
    );
    Ok(())
}

#[test]
fn physics_two_tone_chord_pitch_shift_preserves_harmonic_ratio() -> TestResult {
    let sr = 48_000_u32;
    let f1 = 330.0_f64;
    let f2 = 660.0_f64;
    let s1 = synth_sine(sr, f1, 1.0, 0.35);
    let s2 = synth_sine(sr, f2, 1.0, 0.35);
    let chord: Vec<f32> = s1.iter().zip(&s2).map(|(&a, &b)| a + b).collect();

    let out = run_offline(sr, 1.0, true, 4.0, &chord)?;
    let ratio = 2.0_f64.powf(4.0 / 12.0);
    let p1 = dft_peak_hz(&out, sr, 350.0, 520.0);
    let p2 = dft_peak_hz(&out, sr, 700.0, 1_000.0);

    assert!(
        (p1 - f1 * ratio).abs() < 12.0,
        "lower harmonic expected ~{:.2} Hz, got {p1:.2} Hz",
        f1 * ratio
    );
    assert!(
        (p2 - f2 * ratio).abs() < 18.0,
        "upper harmonic expected ~{:.2} Hz, got {p2:.2} Hz",
        f2 * ratio
    );
    let harmonic_ratio = p2 / p1;
    assert!(
        (harmonic_ratio - 2.0).abs() < 0.06,
        "octave harmonic ratio drifted: {harmonic_ratio:.4}"
    );
    Ok(())
}

// ============================================================================
// Section 2: Prime Chunk-Schedule Chaos, Reuse & Concurrency (11 tests)
// ============================================================================

#[test]
fn chaos_irregular_prime_chunk_schedule_vs_offline_preserve_pitch() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 0.8, 0.45);

    let offline = run_offline(sr, 1.25, true, 2.0, &input)?;
    let streamed = run_schedule(sr, 1.25, true, 2.0, &input, &PRIME_SCHEDULE)?;

    assert_eq!(streamed.len(), offline.len());
    assert!(
        streamed
            .iter()
            .all(|v| v.is_finite() && (-1.001..=1.001).contains(v))
    );

    let p_off = dft_peak_hz(&offline, sr, 300.0, 800.0);
    let p_str = dft_peak_hz(&streamed, sr, 300.0, 800.0);
    assert!(
        (p_off - p_str).abs() < 8.0,
        "prime chunk schedule diverged in DFT peak: offline={p_off:.2} Hz vs streamed={p_str:.2} \
         Hz"
    );
    Ok(())
}

#[test]
fn chaos_irregular_prime_chunk_schedule_vs_offline_varispeed() -> TestResult {
    let sr = 48_000_u32;
    let input = synth_sine(sr, 440.0, 0.8, 0.45);

    let offline = run_offline(sr, 1.25, false, 4.0, &input)?;
    let streamed = run_schedule(sr, 1.25, false, 4.0, &input, &PRIME_SCHEDULE)?;

    assert_eq!(streamed.len(), offline.len());
    assert!(
        streamed
            .iter()
            .all(|v| v.is_finite() && (-1.001..=1.001).contains(v))
    );

    let p_off = dft_peak_hz(&offline, sr, 400.0, 1_100.0);
    let p_str = dft_peak_hz(&streamed, sr, 400.0, 1_100.0);
    assert!(
        (p_off - p_str).abs() < 8.0,
        "varispeed prime schedule diverged: offline={p_off:.2} Hz vs streamed={p_str:.2} Hz"
    );
    Ok(())
}

#[test]
fn chaos_20_consecutive_instance_cycles_zero_ghost_state() -> TestResult {
    let sr = 24_000_u32;
    let loud = synth_sine(sr, 660.0, 0.25, 0.9);
    let silence = vec![0.0_f32; (sr / 4) as usize];

    let golden_loud = run_schedule(sr, 1.2, true, 3.0, &loud, &PRIME_SCHEDULE)?;
    let golden_peak = dft_peak_hz(&golden_loud, sr, 400.0, 1_200.0);

    for cycle in 0_usize..20 {
        let preserve = cycle % 2 == 0;
        let out_loud = run_schedule(sr, 1.2, preserve, 3.0, &loud, &PRIME_SCHEDULE)?;
        assert!(out_loud.iter().all(|v| v.is_finite()));
        if preserve {
            assert_eq!(out_loud.len(), golden_loud.len());
            let pk = dft_peak_hz(&out_loud, sr, 400.0, 1_200.0);
            assert!(
                (pk - golden_peak).abs() < 10.0,
                "cycle {cycle}: peak drifted {pk:.2} vs {golden_peak:.2}"
            );
        }

        // Immediately run pure silence on a fresh instance -> must be exact zero with zero DC
        // ghost.
        let out_sil = run_schedule(sr, 1.2, preserve, 3.0, &silence, &PRIME_SCHEDULE)?;
        let max_abs = out_sil.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_abs <= 1e-6,
            "cycle {cycle}: silence ghost leakage max_abs={max_abs}"
        );
    }
    Ok(())
}

#[test]
fn chaos_8_thread_concurrent_instances_zero_cross_instance_interference() -> TestResult {
    let sr = 24_000_u32;
    let configs: [(f32, f32, bool, f64); 8] = [
        (1.0, 0.0, true, 440.0),
        (1.25, 0.0, true, 440.0),
        (0.8, 0.0, true, 440.0),
        (1.0, 4.0, true, 440.0),
        (1.0, -4.0, true, 440.0),
        (1.25, 3.0, false, 440.0),
        (0.75, -3.0, false, 440.0),
        (1.5, 2.0, true, 330.0),
    ];

    let mut handles = Vec::with_capacity(8);
    for (tid, (speed, pitch, preserve, freq)) in configs.into_iter().enumerate() {
        handles.push(thread::spawn(move || -> Result<(), String> {
            let input = synth_sine(sr, freq, 0.5, 0.45);
            let combined_rate = if preserve {
                f64::from(speed)
            } else {
                f64::from(speed) * 2.0_f64.powf(f64::from(pitch) / 12.0)
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let expected_len = (input.len() as f64 / combined_rate).round() as usize;
            let expected_hz = if preserve {
                freq * 2.0_f64.powf(f64::from(pitch) / 12.0)
            } else {
                freq * combined_rate
            };

            for iter_idx in 0_usize..5 {
                let out = run_schedule(sr, speed, preserve, pitch, &input, &PRIME_SCHEDULE)
                    .map_err(|e| format!("t{tid} iter {iter_idx}: {e}"))?;
                if out.len() != expected_len {
                    return Err(format!(
                        "t{tid} len {} != expected {expected_len}",
                        out.len()
                    ));
                }
                let peak = dft_peak_hz(&out, sr, 120.0, 1_500.0);
                if (peak - expected_hz).abs() >= 15.0 {
                    return Err(format!(
                        "t{tid} peak {peak:.2} Hz diverged from {expected_hz:.2} Hz"
                    ));
                }
            }
            Ok(())
        }));
    }

    for h in handles {
        let res = h
            .join()
            .map_err(|_| "concurrent AuTimePitch thread panicked")?;
        res.map_err(|e| format!("worker failed: {e}"))?;
    }
    Ok(())
}

#[test]
fn chaos_silence_in_exact_zero_dc_across_all_modes_and_rates() -> TestResult {
    for sr in [8_000_u32, 16_000, 24_000, 44_100, 48_000] {
        let n = (sr / 5) as usize;
        let silence = vec![0.0_f32; n];
        for (speed, pitch, preserve) in [
            (1.0_f32, 0.0_f32, true),
            (0.5, 5.0, true),
            (2.0, -5.0, true),
            (1.25, 6.0, false),
        ] {
            let out = run_schedule(sr, speed, preserve, pitch, &silence, &PRIME_SCHEDULE)?;
            let rate = if preserve {
                f64::from(speed)
            } else {
                f64::from(speed) * 2.0_f64.powf(f64::from(pitch) / 12.0)
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let expected_len = (n as f64 / rate).round() as usize;
            assert_eq!(out.len(), expected_len);
            let max_abs = out.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            #[allow(clippy::cast_precision_loss)]
            let dc = out.iter().map(|&v| f64::from(v)).sum::<f64>() / (out.len().max(1) as f64);
            assert!(max_abs <= 1e-6, "sr={sr} silence max_abs={max_abs}");
            assert!(dc.abs() <= 1e-7, "sr={sr} silence dc={dc}");
        }
    }
    Ok(())
}

#[test]
fn chaos_double_finish_idempotency_and_empty_stream_finish() -> TestResult {
    for (speed, pitch, preserve) in [
        (1.0_f32, 0.0_f32, true),
        (1.25, 2.0, true),
        (1.25, 2.0, false),
    ] {
        // 1. Empty stream: finish twice returns empty both times.
        let mut empty_tp = AuTimePitch::new(24_000, speed, preserve, pitch)?;
        assert!(empty_tp.finish()?.is_empty());
        assert!(empty_tp.finish()?.is_empty());

        // 2. Non-empty stream: second finish returns empty without duplicating tail.
        let mut tp = AuTimePitch::new(24_000, speed, preserve, pitch)?;
        let input = synth_sine(24_000, 440.0, 0.1, 0.4);
        let _ = tp.push(&input)?;
        let tail1 = tp.finish()?;
        let tail2 = tp.finish()?;
        assert!(!tail1.is_empty() || tp.is_passthrough());
        assert!(tail2.is_empty(), "second finish() must return empty");
    }
    Ok(())
}

#[test]
fn chaos_nan_inf_and_denormal_samples_do_not_panic_or_corrupt_length() -> TestResult {
    let mut poisoned = vec![0.0_f32; 4_096];
    poisoned[10] = f32::NAN;
    poisoned[100] = f32::INFINITY;
    poisoned[200] = f32::NEG_INFINITY;
    poisoned[300] = f32::MIN_POSITIVE * 0.5; // subnormal / denormal
    poisoned[400] = -f32::MIN_POSITIVE * 0.5;

    for (speed, pitch, preserve) in [
        (1.0_f32, 0.0_f32, true),
        (1.25, 2.0, true),
        (1.25, 2.0, false),
    ] {
        let out = run_schedule(24_000, speed, preserve, pitch, &poisoned, &PRIME_SCHEDULE)?;
        let rate = if preserve {
            f64::from(speed)
        } else {
            f64::from(speed) * 2.0_f64.powf(f64::from(pitch) / 12.0)
        };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let expected_len = (poisoned.len() as f64 / rate).round() as usize;
        assert_eq!(out.len(), expected_len);
    }
    Ok(())
}

#[test]
fn chaos_extreme_parameter_bounds_rejection_matrix() {
    assert!(matches!(
        AuTimePitch::new(0, 1.0, true, 0.0),
        Err(AuTimePitchError::InvalidParameter(_))
    ));
    assert!(matches!(
        AuTimePitch::new(0, 1.0, false, 0.0),
        Err(AuTimePitchError::InvalidParameter(_))
    ));

    for bad_speed in [
        -1.0_f32,
        0.0,
        MIN_SPEED - 0.001,
        MAX_SPEED + 0.001,
        100.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        for preserve in [true, false] {
            assert!(
                matches!(
                    AuTimePitch::new(48_000, bad_speed, preserve, 0.0),
                    Err(AuTimePitchError::InvalidParameter(_))
                ),
                "speed={bad_speed} preserve={preserve} must be rejected"
            );
        }
    }

    for bad_pitch in [
        MIN_PITCH_SEMITONES - 0.001,
        MAX_PITCH_SEMITONES + 0.001,
        -24.0,
        24.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        for preserve in [true, false] {
            assert!(
                matches!(
                    AuTimePitch::new(48_000, 1.0, preserve, bad_pitch),
                    Err(AuTimePitchError::InvalidParameter(_))
                ),
                "pitch={bad_pitch} preserve={preserve} must be rejected"
            );
        }
    }
}

#[test]
fn chaos_near_passthrough_epsilon_boundary_behavior() -> TestResult {
    // Inside 1e-3 epsilon -> passthrough.
    assert!(AuTimePitch::new(48_000, 1.000_5, true, 0.000_5)?.is_passthrough());
    assert!(AuTimePitch::new(48_000, 0.999_5, false, -0.000_5)?.is_passthrough());

    // Outside 1e-3 epsilon -> active DSP.
    assert!(!AuTimePitch::new(48_000, 1.002, true, 0.0)?.is_passthrough());
    assert!(!AuTimePitch::new(48_000, 1.0, true, 0.002)?.is_passthrough());
    assert!(!AuTimePitch::new(48_000, 1.0, false, -0.002)?.is_passthrough());
    Ok(())
}

#[test]
fn chaos_impulse_dc_step_and_nyquist_alternating_bounded_stability() -> TestResult {
    let n = 4_096_usize;
    let mut impulse = vec![0.0_f32; n];
    impulse[n / 2] = 1.0;
    let dc_step = vec![1.0_f32; n];
    let nyquist: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();

    for signal in [&impulse, &dc_step, &nyquist] {
        for (speed, pitch, preserve) in [(1.3_f32, 3.0_f32, true), (0.8, -3.0, false)] {
            let out = run_schedule(24_000, speed, preserve, pitch, signal, &PRIME_SCHEDULE)?;
            assert!(!out.is_empty());
            for (i, &s) in out.iter().enumerate() {
                assert!(
                    s.is_finite() && (-1.001..=1.001).contains(&s),
                    "unstable output sample[{i}] = {s}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn chaos_tiny_inputs_1_to_15_samples_across_extreme_rates() -> TestResult {
    for len in [1_usize, 2, 3, 5, 7, 11, 15] {
        let input: Vec<f32> = (0..len)
            .map(|i| if i % 2 == 0 { 0.3 } else { -0.3 })
            .collect();
        for (speed, pitch, preserve) in [
            (MIN_SPEED, 0.0_f32, true),
            (MAX_SPEED, 0.0, true),
            (MIN_SPEED, MIN_PITCH_SEMITONES, false),
            (MAX_SPEED, MAX_PITCH_SEMITONES, false),
        ] {
            let out = run_schedule(24_000, speed, preserve, pitch, &input, &[1, 2, 0, 3])?;
            let rate = if preserve {
                f64::from(speed)
            } else {
                f64::from(speed) * 2.0_f64.powf(f64::from(pitch) / 12.0)
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let expected_len = (len as f64 / rate).round() as usize;
            assert_eq!(
                out.len(),
                expected_len,
                "len={len} speed={speed} pitch={pitch}"
            );
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
    Ok(())
}
