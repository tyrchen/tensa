//! End-to-end integration tests for `voxcpm-au-timepitch` (Domain D32 of VP-50).
//!
//! Covers cross-platform streaming and offline time-stretching, pitch-shifting, varispeed,
//! chunk-size invariance, sample-rate sweeps, silence/energy/determinism invariants, thread
//! safety, and strict parameter validation.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]

use std::thread;

use tensa_voxcpm_au_timepitch::{
    AuTimePitch, AuTimePitchError, MAX_PITCH_SEMITONES, MAX_SPEED, MIN_PITCH_SEMITONES, MIN_SPEED,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn synth_sine(sample_rate: u32, freq_hz: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f32) / (sample_rate as f32);
            (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp
        })
        .collect()
}

fn synth_multitone(sample_rate: u32, secs: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f32) / (sample_rate as f32);
            let p = 2.0 * std::f32::consts::PI * t;
            0.30 * (220.0 * p).sin() + 0.15 * (440.0 * p).sin() + 0.08 * (660.0 * p).sin()
        })
        .collect()
}

fn estimate_dominant_hz(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.len() < 8 {
        return 0.0;
    }
    let start = samples.len() / 5;
    let end = samples.len() * 4 / 5;
    let slice = &samples[start..end];
    let mut crossings = 0usize;
    for pair in slice.windows(2) {
        if pair[0] <= 0.0 && pair[1] > 0.0 {
            crossings += 1;
        }
    }
    (crossings as f32) * (sample_rate as f32) / (slice.len().max(1) as f32)
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

fn run_streamed(
    sr: u32,
    speed: f32,
    preserve_pitch: bool,
    pitch_semitones: f32,
    input: &[f32],
    chunk_size: usize,
) -> Result<Vec<f32>, AuTimePitchError> {
    let mut tp = AuTimePitch::new(sr, speed, preserve_pitch, pitch_semitones)?;
    let mut out = Vec::new();
    for chunk in input.chunks(chunk_size.max(1)) {
        out.extend(tp.push(chunk)?);
    }
    out.extend(tp.finish()?);
    Ok(out)
}

fn assert_all_finite_clamped(samples: &[f32], context: &str) {
    for (idx, &s) in samples.iter().enumerate() {
        assert!(
            s.is_finite() && (-1.0001..=1.0001).contains(&s),
            "{context}: sample[{idx}] = {s} out of finite [-1, 1] range"
        );
    }
}

#[test]
fn e2e_constants_match_documented_bounds() {
    assert!((MIN_SPEED - 0.5).abs() < 1e-6);
    assert!((MAX_SPEED - 2.0).abs() < 1e-6);
    assert!((MIN_PITCH_SEMITONES - (-6.0)).abs() < 1e-6);
    assert!((MAX_PITCH_SEMITONES - 6.0).abs() < 1e-6);
}

#[test]
fn e2e_passthrough_detection_exact_and_epsilon_tolerance() -> TestResult {
    assert!(AuTimePitch::new(48_000, 1.0, true, 0.0)?.is_passthrough());
    assert!(AuTimePitch::new(48_000, 1.0, false, 0.0)?.is_passthrough());
    assert!(AuTimePitch::new(48_000, 1.0005, true, 0.0005)?.is_passthrough());
    assert!(AuTimePitch::new(48_000, 0.9995, true, -0.0005)?.is_passthrough());

    assert!(!AuTimePitch::new(48_000, 1.01, true, 0.0)?.is_passthrough());
    assert!(!AuTimePitch::new(48_000, 0.99, true, 0.0)?.is_passthrough());
    assert!(!AuTimePitch::new(48_000, 1.0, true, 0.01)?.is_passthrough());
    assert!(!AuTimePitch::new(48_000, 1.0, false, -0.01)?.is_passthrough());
    Ok(())
}

#[test]
fn e2e_passthrough_bit_exact_streaming_across_chunk_sizes() -> TestResult {
    let input = synth_sine(48_000, 310.0, 0.3, 0.65);
    for chunk_size in [1usize, 64, 256, 333, 1024, 4096] {
        let mut tp = AuTimePitch::new(48_000, 1.0, true, 0.0)?;
        assert!(tp.is_passthrough());
        let mut out = Vec::new();
        for c in input.chunks(chunk_size) {
            out.extend(tp.push(c)?);
        }
        let tail = tp.finish()?;
        assert!(tail.is_empty(), "passthrough finish must emit 0 tail");
        assert_eq!(out, input, "chunk_size={chunk_size}");
    }
    Ok(())
}

#[test]
fn e2e_speed_sweep_preserve_pitch_duration_and_f0() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    for speed in [0.5_f32, 0.75, 1.0, 1.25, 1.5, 2.0] {
        let out = run_streamed(sr, speed, true, 0.0, &input, 4096)?;
        let expected_len = ((input.len() as f64) / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected_len, "speed={speed}");
        assert_all_finite_clamped(&out, &format!("speed={speed}"));

        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - f0).abs() < 14.0,
            "preserve_pitch=true speed={speed}: expected ~{f0} Hz, got {hz} Hz"
        );
    }
    Ok(())
}

#[test]
fn e2e_pitch_shift_sweep_preserve_duration_and_shift_f0() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    for st in [-6.0_f32, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0] {
        let out = run_streamed(sr, 1.0, true, st, &input, 4096)?;
        assert_eq!(out.len(), input.len(), "pitch={st} st");
        assert_all_finite_clamped(&out, &format!("pitch={st}"));

        let expected_hz = f0 * 2.0_f32.powf(st / 12.0);
        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - expected_hz).abs() < 14.0,
            "pitch={st} st: expected ~{expected_hz} Hz, got {hz} Hz"
        );
    }
    Ok(())
}

#[test]
fn e2e_combined_speed_and_pitch_preserve_pitch_matrix() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    for (speed, st) in [(0.75_f32, 3.0_f32), (0.75, -3.0), (1.5, 4.0), (1.5, -4.0)] {
        let out = run_streamed(sr, speed, true, st, &input, 4096)?;
        let expected_len = ((input.len() as f64) / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected_len, "speed={speed} st={st}");
        assert_all_finite_clamped(&out, &format!("speed={speed},st={st}"));

        let expected_hz = f0 * 2.0_f32.powf(st / 12.0);
        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - expected_hz).abs() < 16.0,
            "speed={speed} st={st}: expected ~{expected_hz} Hz, got {hz} Hz"
        );
    }
    Ok(())
}

#[test]
fn e2e_varispeed_mode_speed_sweep_scales_both_duration_and_f0() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    for speed in [0.5_f32, 0.75, 1.25, 1.5, 2.0] {
        let out = run_streamed(sr, speed, false, 0.0, &input, 4096)?;
        let expected_len = ((input.len() as f64) / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected_len, "varispeed={speed}");
        assert_all_finite_clamped(&out, &format!("varispeed={speed}"));

        let expected_hz = f0 * speed;
        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - expected_hz).abs() < 12.0,
            "varispeed={speed}: expected ~{expected_hz} Hz, got {hz} Hz"
        );
    }
    Ok(())
}

#[test]
fn e2e_chunk_size_sweep_64_256_333_1024_4096_length_and_pitch_invariance() -> TestResult {
    let sr = 48_000u32;
    let f0 = 240.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.45);
    let speed = 1.3_f32;
    let pitch = -1.5_f32;
    let expected_len = ((input.len() as f64) / f64::from(speed)).round() as usize;
    let expected_hz = f0 * 2.0_f32.powf(pitch / 12.0);
    let mut ref_rms: Option<f32> = None;

    for chunk_size in [64usize, 256, 333, 1024, 4096] {
        let out = run_streamed(sr, speed, true, pitch, &input, chunk_size)?;
        assert_eq!(out.len(), expected_len, "chunk_size={chunk_size}");
        assert_all_finite_clamped(&out, &format!("chunk_size={chunk_size}"));

        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - expected_hz).abs() < 14.0,
            "chunk_size={chunk_size}: expected ~{expected_hz} Hz, got {hz} Hz"
        );

        let e = rms(&out);
        if let Some(r) = ref_rms {
            assert!(
                (e - r).abs() < 0.08,
                "chunk_size={chunk_size}: RMS drifted from {r} to {e}"
            );
        } else {
            ref_rms = Some(e);
        }
    }
    Ok(())
}

#[test]
fn e2e_offline_single_push_vs_streaming_chunked_consistency() -> TestResult {
    let sr = 48_000u32;
    let f0 = 260.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    let offline = run_streamed(sr, 1.2, true, 1.0, &input, input.len())?;
    let streamed = run_streamed(sr, 1.2, true, 1.0, &input, 512)?;

    assert_eq!(offline.len(), streamed.len());
    let hz_off = estimate_dominant_hz(&offline, sr);
    let hz_str = estimate_dominant_hz(&streamed, sr);
    assert!(
        (hz_off - hz_str).abs() < 6.0,
        "offline F0 ({hz_off}) vs streamed F0 ({hz_str})"
    );
    let rms_off = rms(&offline);
    let rms_str = rms(&streamed);
    assert!(
        (rms_off - rms_str).abs() < 0.06,
        "offline RMS ({rms_off}) vs streamed RMS ({rms_str})"
    );
    Ok(())
}

#[test]
fn e2e_single_sample_push_stream_completes_cleanly() -> TestResult {
    let sr = 16_000u32;
    let input = synth_sine(sr, 220.0, 0.3, 0.4);
    let out = run_streamed(sr, 1.25, true, 0.0, &input, 1)?;
    let expected = ((input.len() as f64) / 1.25).round() as usize;
    assert_eq!(out.len(), expected);
    assert_all_finite_clamped(&out, "1-sample chunks");
    Ok(())
}

#[test]
fn e2e_variable_irregular_chunk_schedule() -> TestResult {
    let sr = 48_000u32;
    let input = synth_sine(sr, 300.0, 1.0, 0.45);
    let schedule = [1usize, 7, 13, 64, 333, 0, 1024, 5, 4096, 0, 17, 777];

    let mut tp = AuTimePitch::new(sr, 1.15, true, -0.5)?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut step = 0usize;
    while pos < input.len() {
        let len = schedule[step % schedule.len()];
        step += 1;
        let end = (pos + len).min(input.len());
        out.extend(tp.push(&input[pos..end])?);
        pos = end;
    }
    out.extend(tp.finish()?);

    let expected = ((input.len() as f64) / 1.15_f64).round() as usize;
    assert_eq!(out.len(), expected);
    assert_all_finite_clamped(&out, "irregular schedule");
    Ok(())
}

#[test]
fn e2e_empty_push_and_empty_finish_no_op() -> TestResult {
    for (speed, preserve, pitch) in [(1.0, true, 0.0), (1.3, true, -2.0), (0.8, false, 0.0)] {
        let mut tp = AuTimePitch::new(48_000, speed, preserve, pitch)?;
        assert!(tp.push(&[])?.is_empty());
        assert!(tp.finish()?.is_empty());
        assert!(tp.finish()?.is_empty());
    }

    // Double finish after non-empty push must emit zero extra samples on second call.
    let mut tp = AuTimePitch::new(48_000, 1.2, true, 0.0)?;
    let input = synth_sine(48_000, 220.0, 0.2, 0.4);
    let _ = tp.push(&input)?;
    let _ = tp.finish()?;
    assert!(tp.finish()?.is_empty());
    Ok(())
}

#[test]
fn e2e_very_short_inputs_below_window_and_latency() -> TestResult {
    let sr = 48_000u32;
    for len in [1usize, 10, 64, 255, 512] {
        let input: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.1).sin() * 0.4).collect();
        for speed in [0.5_f32, 1.25, 2.0] {
            let out = run_streamed(sr, speed, true, 0.0, &input, len)?;
            let expected = ((len as f64) / f64::from(speed)).round() as usize;
            assert_eq!(out.len(), expected, "len={len} speed={speed}");
            assert_all_finite_clamped(&out, &format!("short len={len} speed={speed}"));
        }
    }
    Ok(())
}

#[test]
fn e2e_silence_in_produces_silence_out_across_modes() -> TestResult {
    let sr = 48_000u32;
    let silence = vec![0.0_f32; sr as usize];

    for (speed, preserve, pitch) in [
        (1.25_f32, true, 0.0_f32),
        (0.75, true, 3.0),
        (1.5, false, 0.0),
        (1.0, true, -4.0),
    ] {
        let out = run_streamed(sr, speed, preserve, pitch, &silence, 2048)?;
        let expected = ((silence.len() as f64) / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected);
        let peak = out.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        assert!(
            peak < 1e-5,
            "silence invariant violated ({speed}, {preserve}, {pitch}): peak={peak}"
        );
    }
    Ok(())
}

#[test]
fn e2e_rms_energy_preservation_preserve_pitch_and_varispeed() -> TestResult {
    let sr = 48_000u32;
    let input = synth_multitone(sr, 1.5);
    let in_rms = rms(&input);

    for (speed, preserve, pitch) in [
        (0.6_f32, true, 0.0_f32),
        (0.85, true, -2.0),
        (1.15, true, 2.0),
        (1.6, true, 0.0),
        (1.3, false, 0.0),
    ] {
        let out = run_streamed(sr, speed, preserve, pitch, &input, 4096)?;
        let out_rms = rms(&out);
        assert!(
            out_rms > in_rms * 0.55 && out_rms < in_rms * 1.45,
            "energy distorted ({speed}, {preserve}, {pitch}): in={in_rms} out={out_rms}"
        );
    }
    Ok(())
}

#[test]
fn e2e_sample_rate_sweep_16k_24k_44k1_48k() -> TestResult {
    let f0 = 220.0_f32;
    for sr in [16_000u32, 24_000, 44_100, 48_000] {
        let input = synth_sine(sr, f0, 1.5, 0.5);
        let out = run_streamed(sr, 1.2, true, 0.0, &input, 2048)?;
        let expected = ((input.len() as f64) / 1.2_f64).round() as usize;
        assert_eq!(out.len(), expected, "sr={sr}");
        assert_all_finite_clamped(&out, &format!("sr={sr}"));

        let hz = estimate_dominant_hz(&out, sr);
        assert!(
            (hz - f0).abs() < 14.0,
            "sr={sr}: expected ~{f0} Hz, got {hz} Hz"
        );
    }
    Ok(())
}

#[test]
fn e2e_high_sample_rate_96k_and_low_sample_rate_8k() -> TestResult {
    for sr in [8_000u32, 96_000] {
        let input = synth_sine(sr, 300.0, 0.6, 0.45);
        let out = run_streamed(sr, 1.25, true, 0.0, &input, 2048)?;
        let expected = ((input.len() as f64) / 1.25_f64).round() as usize;
        assert_eq!(out.len(), expected, "sr={sr}");
        assert_all_finite_clamped(&out, &format!("sr={sr}"));
    }
    Ok(())
}

#[test]
fn e2e_consecutive_independent_clips_zero_ghost_state() -> TestResult {
    let sr = 48_000u32;
    let loud_440 = synth_sine(sr, 440.0, 1.0, 0.8);
    let silence = vec![0.0_f32; sr as usize];
    let tone_220 = synth_sine(sr, 220.0, 1.2, 0.5);

    let out_loud = run_streamed(sr, 1.25, true, 0.0, &loud_440, 4096)?;
    assert!(rms(&out_loud) > 0.3);

    let out_silence = run_streamed(sr, 1.25, true, 0.0, &silence, 4096)?;
    let silent_peak = out_silence.iter().fold(0.0_f32, |a, &s| a.max(s.abs()));
    assert!(silent_peak < 1e-5, "ghost energy leaked: {silent_peak}");

    let out_220 = run_streamed(sr, 1.25, true, 0.0, &tone_220, 4096)?;
    let hz = estimate_dominant_hz(&out_220, sr);
    assert!((hz - 220.0).abs() < 12.0, "expected ~220 Hz, got {hz} Hz");
    Ok(())
}

#[test]
fn e2e_determinism_identical_inputs_yield_identical_outputs() -> TestResult {
    let sr = 48_000u32;
    let input = synth_multitone(sr, 1.0);

    let out_a = run_streamed(sr, 1.2, true, -1.5, &input, 1024)?;
    let out_b = run_streamed(sr, 1.2, true, -1.5, &input, 1024)?;
    assert_eq!(out_a.len(), out_b.len());

    let max_diff = out_a
        .iter()
        .zip(&out_b)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "non-deterministic output: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn e2e_output_clamping_with_hot_input_signal() -> TestResult {
    let sr = 48_000u32;
    let hot = synth_sine(sr, 330.0, 0.8, 0.99);
    let out = run_streamed(sr, 1.35, true, 2.0, &hot, 2048)?;
    assert_all_finite_clamped(&out, "hot signal");
    assert!(rms(&out) > 0.3);
    Ok(())
}

#[test]
fn e2e_multitone_harmonic_preservation_under_time_stretch() -> TestResult {
    let sr = 48_000u32;
    let input = synth_multitone(sr, 1.2);
    for speed in [0.75_f32, 1.4] {
        let out = run_streamed(sr, speed, true, 0.0, &input, 4096)?;
        assert_all_finite_clamped(&out, &format!("multitone speed={speed}"));
        let interior = &out[2000..out.len() - 2000];
        let max_step = interior
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_step < 0.25,
            "unexpected discontinuity in multitone stretch speed={speed}: max_step={max_step}"
        );
    }
    Ok(())
}

#[test]
fn e2e_extreme_boundary_speeds_half_and_double() -> TestResult {
    let sr = 48_000u32;
    let input = synth_sine(sr, 220.0, 1.0, 0.45);

    for preserve in [true, false] {
        let slow = run_streamed(sr, MIN_SPEED, preserve, 0.0, &input, 4096)?;
        assert_eq!(slow.len(), input.len() * 2);
        assert_all_finite_clamped(&slow, "MIN_SPEED");

        let fast = run_streamed(sr, MAX_SPEED, preserve, 0.0, &input, 4096)?;
        assert_eq!(fast.len(), input.len() / 2);
        assert_all_finite_clamped(&fast, "MAX_SPEED");
    }
    Ok(())
}

#[test]
fn e2e_extreme_boundary_pitch_minus6_and_plus6() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.2, 0.45);

    for (speed, pitch) in [
        (MIN_SPEED, MIN_PITCH_SEMITONES),
        (MIN_SPEED, MAX_PITCH_SEMITONES),
        (MAX_SPEED, MIN_PITCH_SEMITONES),
        (MAX_SPEED, MAX_PITCH_SEMITONES),
    ] {
        let out = run_streamed(sr, speed, true, pitch, &input, 4096)?;
        let expected = ((input.len() as f64) / f64::from(speed)).round() as usize;
        assert_eq!(out.len(), expected);
        assert_all_finite_clamped(&out, &format!("boundary ({speed}, {pitch})"));
    }
    Ok(())
}

#[test]
fn e2e_invalid_sample_rate_zero_rejected() {
    for (speed, preserve, pitch) in [(1.0, true, 0.0), (1.2, true, 1.0), (1.2, false, 0.0)] {
        assert!(matches!(
            AuTimePitch::new(0, speed, preserve, pitch),
            Err(AuTimePitchError::InvalidParameter(_))
        ));
    }
}

#[test]
fn e2e_invalid_speed_out_of_range_and_non_finite_rejected() {
    for bad_speed in [
        0.0_f32,
        -1.0,
        0.499,
        2.001,
        10.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(
            matches!(
                AuTimePitch::new(48_000, bad_speed, true, 0.0),
                Err(AuTimePitchError::InvalidParameter(_))
            ),
            "expected InvalidParameter for speed={bad_speed}"
        );
    }
}

#[test]
fn e2e_invalid_pitch_out_of_range_and_non_finite_rejected() {
    for bad_pitch in [
        -6.01_f32,
        6.01,
        -12.0,
        12.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(
            matches!(
                AuTimePitch::new(48_000, 1.0, true, bad_pitch),
                Err(AuTimePitchError::InvalidParameter(_))
            ),
            "expected InvalidParameter for pitch={bad_pitch}"
        );
    }
}

#[test]
fn e2e_error_display_and_debug_formatting() -> TestResult {
    let err = match AuTimePitch::new(0, 1.0, true, 0.0) {
        Err(e) => e,
        Ok(_) => return Err("expected error for zero sample_rate".into()),
    };
    let msg = err.to_string();
    assert!(msg.contains("sample_rate"), "unexpected msg: {msg}");

    let tp = AuTimePitch::new(48_000, 1.25, true, -1.0)?;
    let dbg = format!("{tp:?}");
    assert!(dbg.contains("AuTimePitch"));
    assert!(dbg.contains("48000"));
    Ok(())
}

#[test]
fn e2e_send_across_threads_concurrent_processors() -> TestResult {
    let sr = 24_000u32;
    let base_input = synth_sine(sr, 220.0, 0.8, 0.45);
    let configs = [
        (0.75_f32, true, 0.0_f32),
        (1.25, true, -2.0),
        (1.5, true, 2.0),
        (1.2, false, 0.0),
    ];

    let mut handles = Vec::new();
    for (speed, preserve, pitch) in configs {
        let mut tp = AuTimePitch::new(sr, speed, preserve, pitch)?;
        let input = base_input.clone();
        handles.push(thread::spawn(move || -> Result<usize, AuTimePitchError> {
            let mut out = Vec::new();
            for c in input.chunks(1024) {
                out.extend(tp.push(c)?);
            }
            out.extend(tp.finish()?);
            Ok(out.len())
        }));
    }

    for (handle, (speed, _, _)) in handles.into_iter().zip(configs) {
        let len = handle.join().map_err(|_| "worker thread panicked")??;
        let expected = ((base_input.len() as f64) / f64::from(speed)).round() as usize;
        assert_eq!(len, expected);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_macos_varispeed_combined_speed_and_pitch_rate() -> TestResult {
    let sr = 48_000u32;
    let f0 = 220.0_f32;
    let input = synth_sine(sr, f0, 1.5, 0.5);

    let speed = 1.2_f32;
    let pitch_st = 2.0_f32;
    let combined = f64::from(speed) * 2.0_f64.powf(f64::from(pitch_st) / 12.0);
    let out = run_streamed(sr, speed, false, pitch_st, &input, 4096)?;

    let expected_len = ((input.len() as f64) / combined).round() as usize;
    assert_eq!(out.len(), expected_len);
    let hz = estimate_dominant_hz(&out, sr);
    let expected_hz = f0 * (combined as f32);
    assert!(
        (hz - expected_hz).abs() < 10.0,
        "AUVarispeed combined rate expected ~{expected_hz} Hz, got {hz} Hz"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_macos_default_output_rejects_zero_sample_rate() {
    use tensa_voxcpm_au_timepitch::AuDefaultOutput;

    assert!(matches!(
        AuDefaultOutput::open(0),
        Err(AuTimePitchError::InvalidParameter(_))
    ));
}
