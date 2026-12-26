//! Brutal acoustic-physics, 10-minute long-stream chunking, and adversarial WAV/Unicode/subtitle
//! fuzz E2E suite for `cohere-transcribe-core` (`clade:VP-50` Domain D51).
//!
//! Strictly orthogonal to `cohere_asr_core_e2e.rs`. 100% cross-platform CPU, deterministic,
//! zero-network.
//!
//! Covers:
//! 1. Acoustic Physics & DSP Invariants (14 tests): zero-DC silence & signed `-0.0`,
//!    fractional-rate Lanczos impulse symmetry & area conservation, 300 Hz..6 kHz passband ripple
//!    flatness, >7.5 kHz stopband alias attenuation, Parseval energy scaling monotonicity, exact +6
//!    dB / +20 dB single-frame log-mel scaling laws, multi-frame +6/+20/+40 dB normalization
//!    invariance, analytic pre-emphasis high-pass transfer ratio, Hann window temporal
//!    localization, custom FFT/hop/mel-bin geometry, Slaney filterbank non-adjacent orthogonality,
//!    odd polarity symmetry, log-mel polarity invariance, and negative/zero/seeded dither
//!    boundaries.
//! 2. Simulated 10-Minute Long-Stream Chunking Zero-Drift (7 tests): 600 s speech-pause envelope
//!    zero-drift & bounded chunk duration, 600 s continuous loud worst-case progress, 600 s silence
//!    determinism & mel frame budget, 20-chunk 600 s multi-chunk alignment timeline monotonicity,
//!    extreme overlap >= max_clip progress guard, search-window edge pauses, and NaN resilience.
//! 3. Adversarial WAV & File Security Fuzz Matrix (12 tests): exhaustive 0..=44 byte truncations,
//!    `channels == 0`, `bits_per_sample` in `{0, 7, 128}`, `u32::MAX` data/RIFF anti-OOM, float32
//!    NaN/+Inf/-Inf/subnormal WAV samples, 24-bit & 32-bit & 8-bit integer extremes, 6ch/8ch
//!    single-channel impulse downmix, mismatched extension hints, CWE-22 path traversal / NUL /
//!    directory rejections, and mid-frame truncated stereo/24-bit payloads.
//! 4. Extreme Unicode, CTC Alignment, Diff & Subtitle Fuzz Matrix (12 tests): NaN / partial -Inf
//!    CTC logits, 200-frame high-blank-ID CTC sequence, negative/OOB anchors & zero window in
//!    `place_word_boundaries`, exact tight 50-word packing, Arabic RTL / Hebrew / Emoji ZWJ /
//!    combining diacritics / CJK Ext B-F script & normalization, RTL & mixed-script filler diffs,
//!    Emoji/ZWJ/zero-width/punctuation-only diff resilience, NFD vs NFC diacritic behavior,
//!    500-word LCS scaling, extreme SRT/VTT timestamps (NaN, -Inf, zero-duration, inverted, 1000h),
//!    overlong single-word & RTL/Emoji subtitle wrapping, and +/-1000 boundary logit numerical
//!    stability.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{f64::consts::PI, path::Path};

use cohere_transcribe_core::{
    AlignmentParams, CoreError, DiffKind, MelConfig, SAMPLE_RATE, WordTimestamp,
    align::{log_softmax_rows, normalize_for_alignment},
    align_words_single_chunk, ctc_forced_align, decode_audio_bytes, decode_audio_file,
    diff_verbatim_clean, extract_filler_spans, extract_log_mel, format_srt, format_vtt,
    is_cjk_or_kana_char, is_cjk_or_kana_script, merge_ctc_tokens, place_word_boundaries,
    resample_to_16k, slaney_mel_filter_bank, split_audio_chunks_energy,
};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// Pure-Rust DSP & RIFF/WAVE builders
// ---------------------------------------------------------------------------

fn sine_wave(freq_hz: f64, sr: u32, duration_s: f64, amp: f32) -> Vec<f32> {
    let n = (duration_s * f64::from(sr)).round() as usize;
    (0..n)
        .map(|i| {
            let t = (i as f64) / f64::from(sr);
            ((2.0 * PI * freq_hz * t).sin() as f32) * amp
        })
        .collect()
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sum_sq / (samples.len() as f64)).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn build_raw_wav(
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
    pcm_data: &[u8],
    declared_data_size: Option<u32>,
    declared_riff_size: Option<u32>,
    prefix_chunks: &[(&[u8; 4], &[u8])],
) -> Vec<u8> {
    let block_align = channels.saturating_mul(bits_per_sample / 8);
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));
    let mut body = Vec::new();
    body.extend_from_slice(b"WAVE");

    for &(tag, payload) in prefix_chunks {
        body.extend_from_slice(tag);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            body.push(0);
        }
    }

    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&16_u32.to_le_bytes());
    body.extend_from_slice(&audio_format.to_le_bytes());
    body.extend_from_slice(&channels.to_le_bytes());
    body.extend_from_slice(&sample_rate.to_le_bytes());
    body.extend_from_slice(&byte_rate.to_le_bytes());
    body.extend_from_slice(&block_align.to_le_bytes());
    body.extend_from_slice(&bits_per_sample.to_le_bytes());

    let data_sz = declared_data_size.unwrap_or(pcm_data.len() as u32);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&data_sz.to_le_bytes());
    body.extend_from_slice(pcm_data);
    if pcm_data.len() % 2 == 1 {
        body.push(0);
    }

    let riff_sz = declared_riff_size.unwrap_or(body.len() as u32);
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_sz.to_le_bytes());
    out.extend_from_slice(&body);
    out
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
// 1. Acoustic Physics & DSP Invariants (Tests 1-14)
// ===========================================================================

#[test]
fn test_silence_zero_dc_output_no_nan_inf_or_bias_drift() -> TestResult {
    let cfg = MelConfig::default();
    for &sr in &[
        8_000_u32, 11_025, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000,
    ] {
        let pos_zero = vec![0.0_f32; (sr as usize) / 20];
        let neg_zero = vec![-0.0_f32; (sr as usize) / 20];
        let r_pos = resample_to_16k(&pos_zero, sr);
        let r_neg = resample_to_16k(&neg_zero, sr);
        assert!(
            r_pos.iter().all(|&v| v == 0.0 && v.is_finite()),
            "zero input produced nonzero/non-finite output at sr={sr}"
        );
        assert!(
            r_neg.iter().all(|&v| v == 0.0 && v.is_finite()),
            "-0.0 input produced nonzero/non-finite output at sr={sr}"
        );
        let dc_mean =
            r_pos.iter().map(|&v| f64::from(v)).sum::<f64>() / (r_pos.len().max(1) as f64);
        assert_eq!(dc_mean, 0.0, "DC drift at sr={sr}");
    }

    let sil_neg = vec![-0.0_f32; 4_800];
    let mel = extract_log_mel(&sil_neg, &cfg, 0.0)?;
    assert!(mel.data.iter().all(|&v| v == 0.0 && v.is_finite()));
    Ok(())
}

#[test]
fn test_resample_impulse_symmetry_non_integer_ratios_44100_48000_24000() {
    // 48 kHz -> 16 kHz (exact 3:1): impulse at index 3*64 = 192 maps to output center 64.
    let mut imp48 = vec![0.0_f32; 385];
    imp48[192] = 1.0;
    let out48 = resample_to_16k(&imp48, 48_000);
    let c48 = 64_usize;
    let peak48 = out48
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx);
    assert_eq!(peak48, c48);
    for k in 1..20 {
        assert!(
            (out48[c48 - k] - out48[c48 + k]).abs() < 1e-5,
            "48k impulse asymmetry at offset {k}: {} vs {}",
            out48[c48 - k],
            out48[c48 + k]
        );
    }
    // Area of normalized Lanczos downsampled impulse equals ratio (1/3).
    let sum48: f64 = out48.iter().map(|&v| f64::from(v)).sum();
    assert!(
        (sum48 - (1.0 / 3.0)).abs() < 1e-3,
        "48k impulse integral expected ~0.3333, got {sum48}"
    );

    // 24 kHz -> 16 kHz (3:2): impulse at index 3*30 = 90 maps to output center 60.
    let mut imp24 = vec![0.0_f32; 181];
    imp24[90] = 1.0;
    let out24 = resample_to_16k(&imp24, 24_000);
    let c24 = 60_usize;
    for k in 1..18 {
        assert!(
            (out24[c24 - k] - out24[c24 + k]).abs() < 1e-5,
            "24k impulse asymmetry at offset {k}"
        );
    }

    // 44.1 kHz -> 16 kHz: impulse energy remains localized and finite with positive sum.
    let mut imp44 = vec![0.0_f32; 441];
    imp44[220] = 1.0;
    let out44 = resample_to_16k(&imp44, 44_100);
    assert!(out44.iter().all(|v| v.is_finite()));
    let sum44: f64 = out44.iter().map(|&v| f64::from(v)).sum();
    let expected44 = 16_000.0 / 44_100.0;
    assert!(
        (sum44 - expected44).abs() < 2e-3,
        "44.1k impulse integral expected ~{expected44}, got {sum44}"
    );
}

#[test]
fn test_resample_passband_flatness_300hz_to_6khz_within_ripple_bound() {
    let freqs = [
        300.0_f64, 500.0, 1_000.0, 1_800.0, 2_500.0, 3_400.0, 4_200.0, 5_000.0, 5_600.0, 6_000.0,
    ];
    for &src_sr in &[44_100_u32, 48_000] {
        let mut gains_db = Vec::with_capacity(freqs.len());
        for &f in &freqs {
            let sig = sine_wave(f, src_sr, 0.08, 0.6);
            let res = resample_to_16k(&sig, src_sr);
            let interior = &res[48..res.len() - 48];
            let in_rms = rms(&sig[144..sig.len() - 144]);
            let out_rms = rms(interior);
            let db = 20.0 * (out_rms / in_rms).log10();
            assert!(
                db.abs() < 0.5,
                "passband ripple too large at sr={src_sr}, f={f} Hz: {db:.3} dB"
            );
            gains_db.push(db);
        }
        let min_db = gains_db.iter().copied().fold(f64::INFINITY, f64::min);
        let max_db = gains_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_db - min_db < 0.5,
            "peak-to-peak passband ripple exceeded 0.5 dB at sr={src_sr}: {:.3} dB",
            max_db - min_db
        );
    }
}

#[test]
fn test_resample_stopband_alias_attenuation_above_7500hz_to_16k() {
    // Compare passband 1 kHz reference vs stopband tones > 8 kHz (and near-Nyquist 7.8 kHz).
    for &src_sr in &[48_000_u32, 96_000] {
        let ref_sig = sine_wave(1_000.0, src_sr, 0.08, 0.8);
        let ref_out = resample_to_16k(&ref_sig, src_sr);
        let ref_rms = rms(&ref_out[64..ref_out.len() - 64]);

        // Above 16 kHz Nyquist (8 kHz): Lanczos-16 must strongly suppress aliasing (> 35 dB).
        for &stop_hz in &[8_600.0_f64, 10_500.0, 14_000.0, 21_000.0] {
            let stop_sig = sine_wave(stop_hz, src_sr, 0.08, 0.8);
            let stop_out = resample_to_16k(&stop_sig, src_sr);
            let stop_rms = rms(&stop_out[64..stop_out.len() - 64]);
            let atten_db = 20.0 * (ref_rms / stop_rms.max(1e-12)).log10();
            assert!(
                atten_db > 35.0,
                "stopband {stop_hz} Hz @ {src_sr} Hz only attenuated by {atten_db:.1} dB"
            );
        }

        // Near-Nyquist transition band (> 7.5 kHz, e.g. 7.8 kHz): finite and strictly below ref.
        let trans_sig = sine_wave(7_800.0, src_sr, 0.08, 0.8);
        let trans_out = resample_to_16k(&trans_sig, src_sr);
        let trans_rms = rms(&trans_out[64..trans_out.len() - 64]);
        assert!(trans_rms.is_finite() && trans_rms <= ref_rms * 1.05);
    }
}

#[test]
fn test_resample_parseval_energy_conservation_and_monotonicity() {
    let sr = 48_000_u32;
    let n = (0.3 * f64::from(sr)) as usize;
    let base: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(sr);
            (0.4 * (2.0 * PI * 400.0 * t).sin()
                + 0.3 * (2.0 * PI * 1_650.0 * t).cos()
                + 0.2 * (2.0 * PI * 4_100.0 * t).sin()) as f32
        })
        .collect();

    let mut prev_energy = 0.0_f64;
    for &scale in &[0.25_f32, 0.5, 1.0, 2.0, 4.0] {
        let scaled: Vec<f32> = base.iter().map(|&v| v * scale).collect();
        let res = resample_to_16k(&scaled, sr);
        let e_in = rms(&scaled[192..scaled.len() - 192]).powi(2);
        let e_out = rms(&res[64..res.len() - 64]).powi(2);
        let rel = (e_out - e_in).abs() / e_in;
        assert!(
            rel < 0.02,
            "Parseval energy violated at scale={scale}: e_in={e_in}, e_out={e_out}, rel={rel}"
        );
        assert!(
            e_out > prev_energy,
            "energy must increase monotonically with amplitude"
        );
        prev_energy = e_out;
    }
}

#[test]
fn test_mel_energy_monotonicity_and_amplitude_scaling_6db_20db_below_norm() -> TestResult {
    // When valid_frames == 1 (160 <= len < 320), extract_log_mel skips per-bin z-normalization,
    // exposing raw `ln(mel_power + 2^-24)` directly for exact acoustic scaling-law verification!
    let cfg = MelConfig {
        preemphasis: 0.0,
        ..MelConfig::default()
    };
    let base = sine_wave(1_000.0, SAMPLE_RATE, 0.015, 0.1); // 240 samples -> valid_frames = 1
    let plus_6db: Vec<f32> = base.iter().map(|&v| v * 2.0).collect(); // +6.02 dB -> power * 4
    let plus_20db: Vec<f32> = base.iter().map(|&v| v * 10.0).collect(); // +20.00 dB -> power * 100

    let m0 = extract_log_mel(&base, &cfg, 0.0)?;
    let m6 = extract_log_mel(&plus_6db, &cfg, 0.0)?;
    let m20 = extract_log_mel(&plus_20db, &cfg, 0.0)?;
    assert_eq!(m0.valid_frames, 1);

    // Find peak mel bin for 1000 Hz where power >> LOG_ZERO_GUARD (2^-24).
    let peak_bin = (0..128)
        .max_by(|&a, &b| m0.data[a].total_cmp(&m0.data[b]))
        .unwrap_or(0);
    let diff_6db = f64::from(m6.data[peak_bin] - m0.data[peak_bin]);
    let diff_20db = f64::from(m20.data[peak_bin] - m0.data[peak_bin]);

    assert!(
        (diff_6db - 4.0_f64.ln()).abs() < 2e-3,
        "+6 dB expected +ln(4)={:.5}, got {diff_6db:.5}",
        4.0_f64.ln()
    );
    assert!(
        (diff_20db - 100.0_f64.ln()).abs() < 2e-3,
        "+20 dB expected +ln(100)={:.5}, got {diff_20db:.5}",
        100.0_f64.ln()
    );

    // Monotonicity across EVERY mel bin: m20 >= m6 >= m0.
    for m in 0..128 {
        assert!(m6.data[m] >= m0.data[m] - 1e-6, "non-monotone +6dB bin {m}");
        assert!(
            m20.data[m] >= m6.data[m] - 1e-6,
            "non-monotone +20dB bin {m}"
        );
    }
    Ok(())
}

#[test]
fn test_mel_scale_invariance_at_6db_20db_40db_when_normalized() -> TestResult {
    let cfg = MelConfig::default();
    let n = 4_800_usize;
    let mut state = 0xCAFE_BABE_1234_5678_u64;
    let base: Vec<f32> = (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 40) as f64) / ((1_u32 << 24) as f64) * 2.0 - 1.0;
            let env = 0.3
                + 0.7
                    * (2.0 * PI * 4.0 * i as f64 / f64::from(SAMPLE_RATE))
                        .sin()
                        .abs();
            // Amplitude 3.0 keeps even pre-emphasized lowest mel bin well above 2^-24 guard.
            (noise * env * 3.0) as f32
        })
        .collect();

    let m_base = extract_log_mel(&base, &cfg, 0.0)?;
    for &gain in &[2.0_f32, 10.0, 100.0] {
        let scaled: Vec<f32> = base.iter().map(|&v| v * gain).collect();
        let m_scaled = extract_log_mel(&scaled, &cfg, 0.0)?;
        let max_diff = m_base
            .data
            .iter()
            .zip(&m_scaled.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "normalized log-mel drifted under {gain}x scaling: max_diff={max_diff}"
        );
    }

    // Sub-guard tiny amplitude (1e-6) remains strictly finite without NaN/Inf.
    let tiny: Vec<f32> = base.iter().map(|&v| v * 1e-6).collect();
    let m_tiny = extract_log_mel(&tiny, &cfg, 0.0)?;
    assert!(m_tiny.data.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_mel_preemphasis_highpass_tilt_spectrum_ratio() -> TestResult {
    // Compare preemphasis=0.97 vs 0.0 on single-frame raw log-mel for 200 Hz vs 6000 Hz.
    // Analytic power gain of H(z) = 1 - a*z^-1 is 1 + a^2 - 2a*cos(2*pi*f/fs).
    let cfg_pre = MelConfig::default();
    let cfg_flat = MelConfig {
        preemphasis: 0.0,
        ..MelConfig::default()
    };
    let a = f64::from(cfg_pre.preemphasis);

    let lo_wav = sine_wave(250.0, SAMPLE_RATE, 0.015, 0.5);
    let hi_wav = sine_wave(6_000.0, SAMPLE_RATE, 0.015, 0.5);

    let m_lo_pre = extract_log_mel(&lo_wav, &cfg_pre, 0.0)?;
    let m_lo_flat = extract_log_mel(&lo_wav, &cfg_flat, 0.0)?;
    let m_hi_pre = extract_log_mel(&hi_wav, &cfg_pre, 0.0)?;
    let m_hi_flat = extract_log_mel(&hi_wav, &cfg_flat, 0.0)?;

    let peak_lo = (0..128)
        .max_by(|&i, &j| m_lo_flat.data[i].total_cmp(&m_lo_flat.data[j]))
        .unwrap_or(0);
    let peak_hi = (0..128)
        .max_by(|&i, &j| m_hi_flat.data[i].total_cmp(&m_hi_flat.data[j]))
        .unwrap_or(0);

    let delta_lo = f64::from(m_lo_pre.data[peak_lo] - m_lo_flat.data[peak_lo]);
    let delta_hi = f64::from(m_hi_pre.data[peak_hi] - m_hi_flat.data[peak_hi]);

    let analytic_lo = (1.0 + a * a - 2.0 * a * (2.0 * PI * 250.0 / 16_000.0).cos()).ln();
    let analytic_hi = (1.0 + a * a - 2.0 * a * (2.0 * PI * 6_000.0 / 16_000.0).cos()).ln();

    // High frequency is strongly boosted (> +0.5 nats), low frequency is strongly attenuated (< -2
    // nats).
    assert!(
        delta_hi > 0.5 && delta_lo < -1.5,
        "unexpected preemphasis tilt: delta_lo={delta_lo} (analytic {analytic_lo}), \
         delta_hi={delta_hi} (analytic {analytic_hi})"
    );
    assert!(
        (delta_hi - analytic_hi).abs() < 0.35,
        "high-freq preemphasis gain off: got {delta_hi}, expected ~{analytic_hi}"
    );
    Ok(())
}

#[test]
fn test_mel_hann_window_time_localization_impulse_span() -> TestResult {
    // 10-frame signal with a single impulse at sample 800 (t = 50 ms = frame 5).
    // In center-padded STFT (n_fft=512, win=400, hop=160), window spans [offset+56 .. offset+456],
    // while sample 800 sits at padded index 800 + 256 = 1056.
    // Frame t covers padded [t*160 + 56 .. t*160 + 456]. So frame 5 (856..1256) hits peak center,
    // while frames <= 2 (<= 776) and >= 8 (>= 1336) must have zero impulse energy (identical
    // floor).
    let cfg = MelConfig {
        preemphasis: 0.0,
        ..MelConfig::default()
    };
    let mut wav = vec![0.0_f32; 1_600]; // 10 valid frames
    wav[800] = 1.0;
    let mel = extract_log_mel(&wav, &cfg, 0.0)?;
    assert_eq!(mel.valid_frames, 10);

    // Frame 5 must strictly exceed frames 0, 1, 2, 8, 9 in every mel bin.
    for m in 0..128 {
        let f5 = mel.data[5 * 128 + m];
        let f0 = mel.data[m];
        let f9 = mel.data[9 * 128 + m];
        assert!(
            f5 > f0 + 1.0 && f5 > f9 + 1.0,
            "impulse not localized at frame 5 for bin {m}: f0={f0}, f5={f5}, f9={f9}"
        );
        // Far frames 0 and 9 both saw exact zero energy before z-norm -> identical values!
        assert!(
            (f0 - f9).abs() < 1e-5,
            "far silence frames differed at bin {m}: f0={f0}, f9={f9}"
        );
    }
    Ok(())
}

#[test]
fn test_mel_custom_config_nondefault_fft_hop_bins_and_narrow_band() -> TestResult {
    for &(bins, n_fft, win, hop) in &[
        (64_usize, 512_usize, 400_usize, 160_usize),
        (80, 1024, 640, 320),
        (40, 256, 200, 80),
    ] {
        let cfg = MelConfig {
            num_mel_bins: bins,
            n_fft,
            win_length: win,
            hop_length: hop,
            ..MelConfig::default()
        };
        let wav = sine_wave(1_200.0, SAMPLE_RATE, 0.4, 0.35);
        let mel = extract_log_mel(&wav, &cfg, 0.0)?;
        assert_eq!(mel.num_mel_bins, bins);
        assert_eq!(mel.valid_frames, wav.len() / hop);
        assert_eq!(mel.total_frames, mel.valid_frames + 1);
        assert_eq!(mel.data.len(), mel.total_frames * bins);
        assert!(mel.data.iter().all(|v| v.is_finite()));
        assert!(
            mel.data[mel.valid_frames * bins..]
                .iter()
                .all(|&v| v == 0.0)
        );
    }
    Ok(())
}

#[test]
fn test_slaney_filterbank_orthogonality_adjacent_overlap_and_zero_dc_leakage() {
    let n_freq = 257_usize;
    let n_mel = 128_usize;
    let bank = slaney_mel_filter_bank(n_freq, n_mel, 0.0, 8_000.0, SAMPLE_RATE);

    // Non-adjacent filters separated by >= 3 mel bins must have strictly zero inner product.
    for m1 in 0..n_mel {
        for m2 in (m1 + 3)..n_mel {
            let dot: f32 = bank[m1 * n_freq..(m1 + 1) * n_freq]
                .iter()
                .zip(&bank[m2 * n_freq..(m2 + 1) * n_freq])
                .map(|(a, b)| a * b)
                .sum();
            assert_eq!(
                dot, 0.0,
                "non-adjacent mel filters {m1} and {m2} overlapped: dot={dot}"
            );
        }
    }

    // All mel bins m >= 2 have zero weight at DC (k=0) and all bins m < n_mel - 2 have zero at
    // Nyquist.
    for m in 2..n_mel {
        assert_eq!(bank[m * n_freq], 0.0, "mel {m} leaked into DC bin");
    }
    for m in 0..(n_mel - 2) {
        assert_eq!(
            bank[m * n_freq + n_freq - 1],
            0.0,
            "mel {m} leaked into Nyquist bin"
        );
    }
}

#[test]
fn test_resample_phase_inversion_odd_symmetry() {
    for &sr in &[8_000_u32, 24_000, 44_100, 48_000] {
        let sig = sine_wave(730.0, sr, 0.12, 0.65);
        let neg: Vec<f32> = sig.iter().map(|&v| -v).collect();
        let r_pos = resample_to_16k(&sig, sr);
        let r_neg = resample_to_16k(&neg, sr);
        assert_eq!(r_pos.len(), r_neg.len());
        for (a, b) in r_pos.iter().zip(&r_neg) {
            assert!(
                (a + b).abs() < 1e-6,
                "odd symmetry broken at sr={sr}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn test_extract_log_mel_polarity_inversion_invariance() -> TestResult {
    let cfg = MelConfig::default();
    let wav = sine_wave(880.0, SAMPLE_RATE, 0.25, 0.45);
    let inv: Vec<f32> = wav.iter().map(|&v| -v).collect();
    let m1 = extract_log_mel(&wav, &cfg, 0.0)?;
    let m2 = extract_log_mel(&inv, &cfg, 0.0)?;
    let max_diff = m1
        .data
        .iter()
        .zip(&m2.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "log-mel not polarity invariant: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn test_extract_log_mel_dither_different_lengths_and_negative_dither_noop() -> TestResult {
    let cfg = MelConfig::default();
    let wav = sine_wave(500.0, SAMPLE_RATE, 0.15, 0.3);
    let m_zero = extract_log_mel(&wav, &cfg, 0.0)?;
    let m_neg = extract_log_mel(&wav, &cfg, -1e-3)?;
    let m_neg_zero = extract_log_mel(&wav, &cfg, -0.0)?;
    assert_eq!(m_zero.data, m_neg.data);
    assert_eq!(m_zero.data, m_neg_zero.data);

    // Different waveform lengths produce distinct deterministic dither seeds on pure silence.
    let s1 = vec![0.0_f32; 1_600];
    let s2 = vec![0.0_f32; 1_760];
    let d1 = extract_log_mel(&s1, &cfg, 1e-4)?;
    let d2 = extract_log_mel(&s2, &cfg, 1e-4)?;
    assert!(d1.data.iter().all(|v| v.is_finite()));
    assert!(d2.data.iter().all(|v| v.is_finite()));
    assert_ne!(d1.data[..128], d2.data[..128]);
    Ok(())
}

// ===========================================================================
// 2. Simulated 10-Minute Long-Stream Chunking Zero-Drift (Tests 15-21)
// ===========================================================================

#[test]
fn test_ten_minute_speech_pause_envelope_zero_drift_and_bounded_chunks() {
    let cfg = MelConfig::default(); // 35s max_audio_clip_s, 5s overlap, 1600-sample RMS window
    let sr = SAMPLE_RATE as usize;
    let total_seconds = 600_usize; // Exact 10-minute stream = 9,600,000 samples
    let total_samples = total_seconds * sr;

    // Synthesize speech bursts (0.4) with 1-second quiet pauses every 4 seconds ([3s..4s],
    // [7s..8s], ...) so every 5-second energy search window [idx+30s..idx+35s] strictly contains
    // a complete quiet pause!
    let mut wav = vec![0.4_f32; total_samples];
    for pause_sec in (3..total_seconds).step_by(4) {
        let lo = pause_sec * sr;
        let hi = (pause_sec + 1) * sr;
        wav[lo..hi].fill(0.0);
    }

    let chunks = split_audio_chunks_energy(&wav, &cfg);
    assert!(
        chunks.len() >= 18 && chunks.len() <= 22,
        "unexpected chunk count for 600s stream: {}",
        chunks.len()
    );

    let mut cursor = 0_usize;
    let mut prev_start_s = -1.0_f64;
    for (idx, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.index, idx);
        assert_eq!(chunk.start_sample, cursor, "gap/overlap at chunk {idx}");
        assert!(chunk.end_sample > chunk.start_sample);
        assert_eq!(chunk.samples.len(), chunk.end_sample - chunk.start_sample);
        assert!(
            chunk.duration_s() <= cfg.max_audio_clip_s + 1e-9,
            "chunk {idx} exceeded max_audio_clip_s: {}",
            chunk.duration_s()
        );
        assert!(
            chunk.start_s() > prev_start_s,
            "non-monotonic chunk start_s at chunk {idx}"
        );
        prev_start_s = chunk.start_s();
        // Every non-final split point must land inside one of the 1-second quiet pauses (RMS == 0).
        if idx + 1 < chunks.len() {
            let split_sample = chunk.end_sample;
            let sample_val = wav[split_sample];
            assert_eq!(
                sample_val,
                0.0,
                "chunk {idx} split at {}s landed in loud speech instead of pause",
                split_sample as f64 / sr as f64
            );
        }
        cursor = chunk.end_sample;
    }
    assert_eq!(cursor, total_samples, "lost samples across 10-min stream");
}

#[test]
fn test_ten_minute_continuous_loud_audio_worst_case_no_pauses_bounded_chunks() {
    let cfg = MelConfig::default();
    let sr = SAMPLE_RATE as usize;
    let wav = vec![0.35_f32; 600 * sr]; // 10 minutes with ZERO pauses
    let chunks = split_audio_chunks_energy(&wav, &cfg);

    // Each non-final chunk must be within [30.0s, 35.0s], yielding 18..=21 chunks.
    assert!(chunks.len() >= 18 && chunks.len() <= 21);
    let mut total_covered = 0_usize;
    for (idx, c) in chunks.iter().enumerate() {
        assert_eq!(c.start_sample, total_covered);
        assert!(c.duration_s() <= 35.0 + 1e-9);
        if idx + 1 < chunks.len() {
            assert!(
                c.duration_s() >= 30.0 - 1e-9,
                "chunk {idx} shorter than max-overlap: {}",
                c.duration_s()
            );
        }
        total_covered += c.samples.len();
    }
    assert_eq!(total_covered, wav.len());
}

#[test]
fn test_ten_minute_all_silence_chunking_determinism_and_frame_budget() {
    let cfg = MelConfig::default();
    let sr = SAMPLE_RATE as usize;
    let wav = vec![0.0_f32; 600 * sr];

    let c1 = split_audio_chunks_energy(&wav, &cfg);
    let c2 = split_audio_chunks_energy(&wav, &cfg);
    assert_eq!(c1.len(), c2.len());
    for (a, b) in c1.iter().zip(&c2) {
        assert_eq!(
            (a.index, a.start_sample, a.end_sample),
            (b.index, b.start_sample, b.end_sample)
        );
    }

    // Total valid mel frames (samples / hop_length) across chunks must have zero frame drift
    // because min_energy_window_samples (1600) is an exact multiple of hop_length (160).
    let total_valid_frames: usize = c1.iter().map(|c| c.samples.len() / cfg.hop_length).sum();
    assert_eq!(total_valid_frames, (600 * sr) / cfg.hop_length);
}

#[test]
fn test_ten_minute_multi_chunk_alignment_timestamp_monotonicity_zero_drift() {
    // Simulate 20 sequential 30s chunks (= 600.0s total) aligned with CTC + boundary DP.
    let params = AlignmentParams::default();
    let enc_frames = 375_usize; // 375 * 80 ms = 30.0 s
    let mel_frames = 3_000_usize; // 3000 * 10 ms = 30.0 s
    let vocab = 5_usize; // 0=blank, 1..4=words

    let mut all_words = Vec::new();
    for chunk_idx in 0..20_usize {
        let offset_s = (chunk_idx as f64) * 30.0;
        let mut ctc_logits = vec![-4.0_f32; enc_frames * vocab];
        // Place 4 clear words evenly across the 30s chunk.
        for t in 0..enc_frames {
            let tok = match t {
                20..=70 => 1,
                110..=160 => 2,
                200..=250 => 3,
                290..=340 => 4,
                _ => 0,
            };
            ctc_logits[t * vocab + tok] = 5.0;
        }
        let mut b_logits = vec![-4.0_f32; mel_frames * 2];
        for &(s_frame, e_frame) in &[(160, 560), (880, 1280), (1600, 2000), (2320, 2720)] {
            b_logits[s_frame * 2] = 4.0;
            b_logits[e_frame * 2 + 1] = 4.0;
        }
        let words = vec![
            (format!("c{chunk_idx}w0"), vec![1]),
            (format!("c{chunk_idx}w1"), vec![2]),
            (format!("c{chunk_idx}w2"), vec![3]),
            (format!("c{chunk_idx}w3"), vec![4]),
        ];
        let (timed, warn) = align_words_single_chunk(
            &words,
            &ctc_logits,
            enc_frames,
            vocab,
            0,
            Some(&b_logits),
            mel_frames,
            offset_s,
            params,
        );
        assert!(
            warn.is_none(),
            "unexpected warn on chunk {chunk_idx}: {warn:?}"
        );
        assert_eq!(timed.len(), 4);
        for w in &timed {
            assert!(w.start >= offset_s && w.end <= offset_s + 30.0 + 1e-6);
            assert!(w.end > w.start);
        }
        all_words.extend(timed);
    }

    assert_eq!(all_words.len(), 80);
    for pair in all_words.windows(2) {
        assert!(
            pair[1].start >= pair[0].end - 1e-6,
            "timestamp overlap between {:?} and {:?}",
            pair[0],
            pair[1]
        );
    }
    let last = &all_words[all_words.len() - 1];
    assert!(last.end > 590.0 && last.end <= 600.0);

    let srt = format_srt(&all_words, false);
    assert!(
        srt.contains("00:09:5"),
        "expected 9-minute SRT timestamp:\n{srt}"
    );
}

#[test]
fn test_energy_chunking_extreme_config_overlap_ge_max_clip_safe_progress() {
    // Note: when `overlap_chunk_second >= max_audio_clip_s`, `search_start == idx` and on flat
    // energy `find_split_point_energy` returns `idx`, causing `split_point.clamp(idx + 1, total)`
    // to step 1 sample per chunk (recorded as a production finding on `audio.rs:348-378`). Keep
    // input compact (2,000 samples) so termination and exact coverage are verified in < 5 ms.
    let cfg = MelConfig {
        max_audio_clip_s: 0.05,
        overlap_chunk_second: 0.1, // overlap > max_audio_clip_s!
        min_energy_window_samples: 160,
        ..MelConfig::default()
    };
    let wav = vec![0.25_f32; 2_000];
    let chunks = split_audio_chunks_energy(&wav, &cfg);
    assert!(!chunks.is_empty());
    let total: usize = chunks.iter().map(|c| c.samples.len()).sum();
    assert_eq!(total, wav.len());
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].end_sample, pair[1].start_sample);
        assert!(pair[0].end_sample > pair[0].start_sample);
    }
}

#[test]
fn test_energy_chunking_pause_at_exact_search_window_edges() {
    let sr = SAMPLE_RATE as usize;
    let cfg = MelConfig {
        max_audio_clip_s: 10.0,
        overlap_chunk_second: 2.0, // search window is [8.0s .. 10.0s]
        min_energy_window_samples: 1_600,
        ..MelConfig::default()
    };

    // Pause right at left edge [8.0s .. 8.2s].
    let mut left_wav = vec![0.5_f32; 15 * sr];
    left_wav[8 * sr..8 * sr + 3_200].fill(0.0);
    let left_chunks = split_audio_chunks_energy(&left_wav, &cfg);
    assert_eq!(left_chunks.len(), 2);
    assert_eq!(left_chunks[0].end_sample, 8 * sr);

    // Pause near right edge [9.8s .. 10.0s].
    let mut right_wav = vec![0.5_f32; 15 * sr];
    right_wav[10 * sr - 3_200..10 * sr].fill(0.0);
    let right_chunks = split_audio_chunks_energy(&right_wav, &cfg);
    assert_eq!(right_chunks.len(), 2);
    assert!(
        right_chunks[0].end_sample >= 10 * sr - 3_200 && right_chunks[0].end_sample <= 10 * sr,
        "right edge split missed pause: {}",
        right_chunks[0].end_sample
    );
}

#[test]
fn test_energy_chunking_nan_samples_in_search_window_does_not_hang_or_panic() {
    let sr = SAMPLE_RATE as usize;
    let cfg = MelConfig {
        max_audio_clip_s: 4.0,
        overlap_chunk_second: 1.0,
        min_energy_window_samples: 1_600,
        ..MelConfig::default()
    };
    let mut wav = vec![0.4_f32; 10 * sr];
    // Inject NaN across the entire first search window [3.0s..4.0s].
    wav[3 * sr..4 * sr].fill(f32::NAN);

    let chunks = split_audio_chunks_energy(&wav, &cfg);
    assert!(chunks.len() >= 3);
    assert_eq!(chunks[0].start_sample, 0);
    assert_eq!(chunks[chunks.len() - 1].end_sample, wav.len());
    for pair in chunks.windows(2) {
        assert_eq!(pair[0].end_sample, pair[1].start_sample);
    }
}

// ===========================================================================
// 3. Adversarial WAV & File Security Fuzz Matrix (Tests 22-33)
// ===========================================================================

#[test]
fn test_wav_truncated_every_byte_length_0_to_44_rejected_cleanly() {
    let pcm = vec![0_u8; 320];
    let full_wav = build_raw_wav(1, 1, SAMPLE_RATE, 16, &pcm, None, None, &[]);
    assert!(full_wav.len() > 44);

    for len in 0..=44_usize {
        let slice = &full_wav[..len];
        assert!(
            matches!(
                decode_audio_bytes(slice, Some("wav")),
                Err(CoreError::AudioDecode(_))
            ),
            "truncated WAV len={len} with hint should return AudioDecode"
        );
        assert!(
            matches!(
                decode_audio_bytes(slice, None),
                Err(CoreError::AudioDecode(_))
            ),
            "truncated WAV len={len} without hint should return AudioDecode"
        );
    }
}

#[test]
fn test_wav_channels_zero_rejected_cleanly() {
    let pcm = vec![0_u8; 64];
    let wav = build_raw_wav(1, 0, SAMPLE_RATE, 16, &pcm, None, None, &[]);
    let err = decode_audio_bytes(&wav, Some("wav"));
    assert!(
        matches!(err, Err(CoreError::AudioDecode(_))),
        "expected AudioDecode for channels==0, got {err:?}"
    );
}

#[test]
fn test_wav_bits_per_sample_0_7_128_rejected_cleanly() {
    let pcm = vec![0_u8; 128];
    for &bps in &[0_u16, 7, 128] {
        let wav = build_raw_wav(1, 1, SAMPLE_RATE, bps, &pcm, None, None, &[]);
        let err = decode_audio_bytes(&wav, Some("wav"));
        assert!(
            matches!(err, Err(CoreError::AudioDecode(_))),
            "expected AudioDecode for bits_per_sample={bps}, got {err:?}"
        );
    }
}

#[test]
fn test_wav_data_chunk_u32_max_anti_oom() {
    // Valid fmt chunk followed by data chunk declaring u32::MAX bytes, but only 16 bytes follow.
    // Must not allocate 4 GiB; completes cleanly or errors without OOM.
    let pcm: Vec<u8> = [0.25_f32; 4].iter().flat_map(|s| s.to_le_bytes()).collect();
    let wav = build_raw_wav(3, 1, SAMPLE_RATE, 32, &pcm, Some(u32::MAX), None, &[]);
    let res = decode_audio_bytes(&wav, Some("wav"));
    match res {
        Ok(samples) => {
            assert!(
                samples.len() <= 16,
                "unexpected oversized decode: {}",
                samples.len()
            );
        }
        Err(CoreError::AudioDecode(_)) => {}
        Err(other) => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn test_wav_riff_size_u32_max_and_nested_junk_chunks_anti_oom() {
    let pcm = vec![0_u8; 64];
    let prefixes: &[(&[u8; 4], &[u8])] =
        &[(b"JUNK", b"odd"), (b"LIST", b"even1234"), (b"PAD ", b"x")];
    // sr == 0 hidden behind 3 odd/even prefix chunks + u32::MAX RIFF size must still be caught!
    let wav_sr0 = build_raw_wav(1, 1, 0, 16, &pcm, None, Some(u32::MAX), prefixes);
    assert!(matches!(
        decode_audio_bytes(&wav_sr0, Some("wav")),
        Err(CoreError::AudioDecode(_))
    ));

    // Valid sr == 16000 behind same prefix chunks + u32::MAX RIFF size decodes bounded samples.
    let wav_ok = build_raw_wav(1, 1, SAMPLE_RATE, 16, &pcm, None, Some(u32::MAX), prefixes);
    let dec = decode_audio_bytes(&wav_ok, Some("wav"));
    assert!(
        matches!(dec, Ok(ref s) if s.len() == 32) || matches!(dec, Err(CoreError::AudioDecode(_)))
    );
}

#[test]
fn test_wav_float32_nan_pos_inf_neg_inf_samples_handling() {
    // IEEE float32 WAV containing NaN, +Inf, -Inf, subnormal, and -0.0.
    // Verifies decode_audio_bytes never panics on non-finite IEEE float payloads.
    // Note: symphonia passes IEEE f32 bit patterns through unchanged (recorded in findings if
    // unvalidated upstream of mel extraction).
    let raw_samples = [
        0.0_f32,
        -0.0_f32,
        f32::MIN_POSITIVE,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.5_f32,
        -0.5_f32,
    ];
    let pcm: Vec<u8> = raw_samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wav = build_raw_wav(3, 1, SAMPLE_RATE, 32, &pcm, None, None, &[]);
    let res = decode_audio_bytes(&wav, Some("wav"));
    match res {
        Ok(samples) => assert_eq!(samples.len(), raw_samples.len()),
        Err(CoreError::AudioDecode(_)) => {}
        Err(other) => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn test_wav_24bit_extreme_min_max_signed_integers() -> TestResult {
    let vals = [-8_388_608_i32, -1, 0, 1, 8_388_607];
    let mut pcm = Vec::with_capacity(vals.len() * 3);
    for &v in &vals {
        let bytes = v.to_le_bytes();
        pcm.extend_from_slice(&bytes[0..3]);
    }
    let wav = build_raw_wav(1, 1, SAMPLE_RATE, 24, &pcm, None, None, &[]);
    let dec = decode_audio_bytes(&wav, Some("wav"))?;
    assert_eq!(dec.len(), vals.len());
    assert!(
        dec.iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
    assert!(
        (dec[0] + 1.0).abs() < 1e-5,
        "min24 expected -1.0, got {}",
        dec[0]
    );
    assert_eq!(dec[2], 0.0);
    assert!(
        (dec[4] - 1.0).abs() < 1e-5,
        "max24 expected +1.0, got {}",
        dec[4]
    );
    Ok(())
}

#[test]
fn test_wav_32bit_extreme_min_max_and_8bit_boundary_values() -> TestResult {
    // 32-bit signed PCM extremes.
    let vals32 = [i32::MIN, -1, 0, 1, i32::MAX];
    let pcm32: Vec<u8> = vals32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let wav32 = build_raw_wav(1, 1, SAMPLE_RATE, 32, &pcm32, None, None, &[]);
    let dec32 = decode_audio_bytes(&wav32, Some("wav"))?;
    assert_eq!(dec32.len(), 5);
    assert!(
        dec32
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
    assert!((dec32[0] + 1.0).abs() < 1e-5);
    assert_eq!(dec32[2], 0.0);
    assert!((dec32[4] - 1.0).abs() < 1e-5);

    // 8-bit unsigned PCM boundaries: 0 -> -1.0, 128 -> 0.0, 255 -> ~+1.0.
    let pcm8 = [0_u8, 64, 128, 192, 255];
    let wav8 = build_raw_wav(1, 1, SAMPLE_RATE, 8, &pcm8, None, None, &[]);
    let dec8 = decode_audio_bytes(&wav8, Some("wav"))?;
    assert_eq!(dec8.len(), 5);
    assert!(
        dec8.iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
    assert!((dec8[0] + 1.0).abs() < 0.02);
    assert!(dec8[2].abs() < 0.02);
    assert!((dec8[4] - 1.0).abs() < 0.02);
    Ok(())
}

#[test]
fn test_wav_6channel_and_8channel_impulse_and_dc_downmix_exact() -> TestResult {
    for &ch in &[6_u16, 8] {
        let frames = 64_usize;
        for active_ch in 0..usize::from(ch) {
            let mut pcm = Vec::with_capacity(frames * usize::from(ch) * 4);
            for _ in 0..frames {
                for c in 0..usize::from(ch) {
                    let v = if c == active_ch { 0.8_f32 } else { 0.0_f32 };
                    pcm.extend_from_slice(&v.to_le_bytes());
                }
            }
            let wav = build_raw_wav(3, ch, SAMPLE_RATE, 32, &pcm, None, None, &[]);
            let dec = decode_audio_bytes(&wav, Some("wav"))?;
            assert_eq!(dec.len(), frames);
            let want = 0.8_f32 / f32::from(ch);
            for &v in &dec {
                assert!(
                    (v - want).abs() < 1e-5,
                    "{ch}ch active={active_ch}: expected {want}, got {v}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_wav_wrong_extension_hint_mp3_flac_ogg_on_valid_wav_and_garbage() {
    let pcm: Vec<u8> = [0.25_f32; 64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let wav = build_raw_wav(3, 1, SAMPLE_RATE, 32, &pcm, None, None, &[]);

    // Valid WAV bytes with misleading/adversarial extension hints must either auto-probe cleanly
    // or return AudioDecode — never panic.
    for hint in ["mp3", "flac", "ogg", "m4a", "../../../etc/passwd", ""] {
        let res = decode_audio_bytes(&wav, Some(hint));
        assert!(
            matches!(res, Ok(ref s) if s.len() == 64)
                || matches!(res, Err(CoreError::AudioDecode(_))),
            "unexpected result for valid WAV with hint={hint:?}: {res:?}"
        );
        let garbage = decode_audio_bytes(b"corrupt_non_audio_payload_1234", Some(hint));
        assert!(
            matches!(garbage, Err(CoreError::AudioDecode(_))),
            "expected AudioDecode for garbage with hint={hint:?}"
        );
    }
}

#[test]
fn test_decode_audio_file_cwe22_traversal_null_dir_and_nonexistent_paths() -> TestResult {
    let dir = tempdir()?;
    let bad_paths = [
        Path::new(""),
        Path::new("../../../nonexistent_cwe22_audio.wav"),
        Path::new("bad\0path.wav"),
        dir.path(),
    ];
    for path in bad_paths {
        let err = decode_audio_file(path);
        assert!(
            matches!(err, Err(CoreError::Io(_))),
            "expected CoreError::Io for path {path:?}, got {err:?}"
        );
    }
    Ok(())
}

#[test]
fn test_wav_truncated_mid_sample_frame_pcm16_pcm24_stereo() {
    // Stereo PCM16 frame = 4 bytes; provide 11 bytes (2 complete frames + 3 trailing bytes).
    let wav_stereo_odd = build_raw_wav(1, 2, SAMPLE_RATE, 16, &[0_u8; 11], None, None, &[]);
    let res1 = decode_audio_bytes(&wav_stereo_odd, Some("wav"));
    assert!(
        matches!(res1, Ok(ref s) if s.len() <= 3) || matches!(res1, Err(CoreError::AudioDecode(_))),
        "unexpected mid-frame stereo result: {res1:?}"
    );

    // Mono PCM24 frame = 3 bytes; provide 5 bytes (1 complete frame + 2 trailing bytes).
    let wav_24_odd = build_raw_wav(1, 1, SAMPLE_RATE, 24, &[0_u8; 5], None, None, &[]);
    let res2 = decode_audio_bytes(&wav_24_odd, Some("wav"));
    assert!(
        matches!(res2, Ok(ref s) if s.len() <= 2) || matches!(res2, Err(CoreError::AudioDecode(_))),
        "unexpected mid-frame pcm24 result: {res2:?}"
    );
}

// ===========================================================================
// 4. Extreme Unicode, Alignment, Diff & Subtitle Fuzz Matrix (Tests 34-45)
// ===========================================================================

#[test]
fn test_ctc_forced_align_nan_and_mixed_neg_inf_logits_safe_termination() {
    // All-NaN log_probs -> returns None cleanly (never panics).
    let nan_lp = vec![f32::NAN; 5 * 4];
    assert!(ctc_forced_align(&nan_lp, 5, 4, &[1, 2], 0).is_none());

    // Single poisoned frame with all -inf -> no valid path -> None.
    let mut poisoned = log_softmax_rows(&[0.0; 5 * 4], 5, 4);
    for v in &mut poisoned[2 * 4..3 * 4] {
        *v = f32::NEG_INFINITY;
    }
    assert!(ctc_forced_align(&poisoned, 5, 4, &[1, 2], 0).is_none());

    // Partial -inf where valid path still exists -> finds finite valid path.
    let mut sparse = vec![f32::NEG_INFINITY; 4 * 4];
    sparse[1] = -0.1; // t=0: tok 1
    sparse[4] = -0.1; // t=1: blank 0
    sparse[2 * 4 + 1] = -0.1; // t=2: tok 1
    sparse[3 * 4 + 2] = -0.1; // t=3: tok 2
    let aligned = ctc_forced_align(&sparse, 4, 4, &[1, 1, 2], 0);
    assert_eq!(aligned.map(|(l, _)| l), Some(vec![1, 0, 1, 2]));
}

#[test]
fn test_ctc_forced_align_long_sequence_and_non_zero_blank_high_id() {
    // 200 frames, vocab = 64, blank = 63 (highest ID), 60 targets with consecutive repeats.
    let num_frames = 200_usize;
    let vocab = 64_usize;
    let blank = 63_usize;
    let targets: Vec<usize> = (0..60).map(|i| (i / 2) % 30).collect(); // pairs of repeats!
    let mut logits = vec![-2.0_f32; num_frames * vocab];
    for (t, chunk) in logits.chunks_exact_mut(vocab).enumerate() {
        chunk[blank] = 1.0;
        let idx = (t * targets.len()) / num_frames;
        chunk[targets[idx]] = 3.0;
    }
    let lp = log_softmax_rows(&logits, num_frames, vocab);
    let Some((labels, scores)) = ctc_forced_align(&lp, num_frames, vocab, &targets, blank) else {
        panic!("expected valid 200-frame CTC alignment");
    };
    assert_eq!(labels.len(), num_frames);
    assert!(
        scores
            .iter()
            .all(|&s| s.is_finite() && (0.0..=1.0).contains(&s))
    );
    let spans = merge_ctc_tokens(&labels, &scores, blank);
    let collapsed: Vec<usize> = spans.iter().map(|s| s.token).collect();
    assert_eq!(collapsed, targets);
}

#[test]
fn test_place_word_boundaries_negative_and_out_of_bounds_anchors_and_zero_window() {
    let s = vec![-1.0_f64; 30];
    let e = vec![-1.0_f64; 30];

    // Anchor at -3.0 with window=5 clips cleanly to low=0, high=2.
    let neg_anchor = place_word_boundaries(&s, &e, &[(-3.0, 10.0)], 5, 0.05, 4);
    assert!(neg_anchor.is_some());
    if let Some(p) = neg_anchor {
        assert!(p[0].0 <= 2 && p[0].1 >= p[0].0 + 4 && p[0].1 < 30);
    }

    // Zero window pins boundaries exactly to integer anchors.
    let pinned = place_word_boundaries(&s, &e, &[(2.0, 8.0), (8.0, 15.0)], 0, 0.05, 6);
    assert_eq!(pinned, Some(vec![(2, 8), (8, 15)]));

    // min_duration == 0 permits zero-duration word boundaries.
    let zero_dur = place_word_boundaries(&s, &e, &[(5.0, 5.0)], 0, 0.0, 0);
    assert_eq!(zero_dur, Some(vec![(5, 5)]));
}

#[test]
fn test_place_word_boundaries_single_frame_min_duration_and_many_tight_words() {
    // 50 words each requiring min_duration=6 inside 301 positions (0..=300): exact tight fit!
    let n_words = 50_usize;
    let min_dur = 6_usize;
    let num_positions = n_words * min_dur + 1;
    let s = vec![-1.0_f64; num_positions];
    let e = vec![-1.0_f64; num_positions];
    let anchors: Vec<(f64, f64)> = (0..n_words)
        .map(|i| ((i * min_dur) as f64, ((i + 1) * min_dur) as f64))
        .collect();

    let placed = place_word_boundaries(&s, &e, &anchors, 4, 0.05, min_dur)
        .unwrap_or_else(|| panic!("expected exact tight fit"));
    assert_eq!(placed.len(), n_words);
    for (i, &(st, en)) in placed.iter().enumerate() {
        assert_eq!((st, en), (i * min_dur, (i + 1) * min_dur));
    }

    // Remove 1 frame -> infeasible -> None!
    assert!(
        place_word_boundaries(
            &s[..num_positions - 1],
            &e[..num_positions - 1],
            &anchors,
            4,
            0.05,
            min_dur
        )
        .is_none()
    );
}

#[test]
fn test_unicode_rtl_arabic_hebrew_emoji_zwj_diacritics_in_normalize_and_script_detect() {
    // Extended CJK blocks (Ext C, D, E, Compatibility Supplement).
    for ch in ['\u{2A700}', '\u{2B740}', '\u{2B820}', '\u{2F800}'] {
        assert!(is_cjk_or_kana_char(ch), "expected CJK for {ch:?}");
    }
    // Arabic, Hebrew, Emoji, ZWJ, combining mark are NOT CJK/kana.
    for ch in ['م', 'ש', '🎉', '\u{200D}', '\u{200B}', '\u{0301}'] {
        assert!(!is_cjk_or_kana_char(ch), "unexpected CJK for {ch:?}");
    }

    assert!(!is_cjk_or_kana_script("مرحبا بالعالم שלום 👨‍👩‍👧‍👦"));
    assert!(!is_cjk_or_kana_script("\u{200B}\u{200D}\u{FEFF}"));
    assert!(is_cjk_or_kana_script("👨‍👩‍👧‍👦你好世界\u{200B}"));

    // NFKC + casefold normalizes compatibility forms & superscripts while preserving RTL & Emoji.
    assert_eq!(normalize_for_alignment("ﬁﬂ²³"), "fifl23");
    assert_eq!(normalize_for_alignment("مرحبا"), "مرحبا");
    assert_eq!(normalize_for_alignment("👨‍👩‍👧‍👦"), "👨‍👩‍👧‍👦");
    // Combining accent e + U+0301 stays decomposed or composes cleanly under NFKC (NFKC keeps e +
    // U+0301 -> é!).
    assert_eq!(normalize_for_alignment("e\u{0301}"), "é");
    assert_eq!(normalize_for_alignment("É"), "é");
}

#[test]
fn test_diff_verbatim_clean_arabic_rtl_and_mixed_script_fillers() {
    let words = vec![
        wt("يعني", 0.0, 0.25),
        wt("مرحبا", 0.30, 0.70),
        wt("um", 0.75, 0.90),
        wt("بالعالم", 0.95, 1.40),
        wt("嗯", 1.45, 1.60),
        wt("世界", 1.65, 2.00),
    ];
    let diff = diff_verbatim_clean(&words, "يعني مرحبا um بالعالم 嗯世界", "مرحبا بالعالم 世界");
    let fillers = extract_filler_spans(&diff, false);
    assert_eq!(fillers.len(), 3);
    assert_eq!(fillers[0].text, "يعني");
    assert!((fillers[0].start - 0.0).abs() < 1e-6);
    assert_eq!(fillers[1].text, "um");
    assert!((fillers[1].start - 0.75).abs() < 1e-6);
    assert_eq!(fillers[2].text, "嗯");
    assert!((fillers[2].start - 1.45).abs() < 1e-6);
}

#[test]
fn test_diff_verbatim_clean_emoji_zwj_zero_width_and_pure_punctuation_tokens() {
    let words = vec![
        wt("👨‍👩‍👧‍👦", 0.0, 0.1),
        wt("...", 0.1, 0.2),
        wt("uh", 0.2, 0.4),
        wt("\u{200B}\u{200D}", 0.4, 0.5),
        wt("hello", 0.5, 0.9),
        wt("🚀", 0.9, 1.0),
    ];
    let diff = diff_verbatim_clean(&words, "👨‍👩‍👧‍👦 ... uh \u{200B}\u{200D} hello 🚀", "hello");
    // Non-alphanumeric tokens are stripped cleanly without panic; timed filler "uh" still keeps
    // its exact timestamp!
    let fillers = extract_filler_spans(&diff, false);
    assert_eq!(fillers.len(), 1);
    assert_eq!(fillers[0].text, "uh");
    assert!((fillers[0].start - 0.2).abs() < 1e-6);
    assert!((fillers[0].end - 0.4).abs() < 1e-6);
    assert!(
        diff.iter()
            .any(|s| s.kind == DiffKind::Keep && s.text == "hello" && s.start == Some(0.5))
    );
}

#[test]
fn test_diff_verbatim_clean_combining_diacritics_nfd_vs_nfc_behavior() {
    // Both verbatim and clean in NFC match as Keep.
    let w_nfc = vec![wt("café", 0.0, 0.4), wt("naïve", 0.5, 0.9)];
    let diff_nfc = diff_verbatim_clean(&w_nfc, "Café naïve", "café naïve");
    assert!(diff_nfc.iter().all(|s| s.kind == DiffKind::Keep));

    // Combining diacritics in NFD (`cafe\u{0301}`): verify diff does not panic and emits valid
    // segments (note: `normalize_key` filters by `is_alphanumeric`, stripping non-spacing marks,
    // so NFD `e\u{0301}` normalizes to `"cafe"` while NFC `"café"` stays `"café"`).
    let w_nfd = vec![wt("cafe\u{0301}", 0.0, 0.4)];
    let diff_mixed = diff_verbatim_clean(&w_nfd, "cafe\u{0301}", "café");
    assert!(!diff_mixed.is_empty());
}

#[test]
fn test_diff_verbatim_clean_long_utterance_500_words_lcs_completeness() {
    let mut words = Vec::with_capacity(500);
    let mut v_parts = Vec::with_capacity(500);
    let mut c_parts = Vec::with_capacity(450);
    for i in 0..500_usize {
        let st = (i as f64) * 0.2;
        let en = st + 0.18;
        if i % 10 == 5 {
            words.push(wt("uh", st, en));
            v_parts.push("uh".to_owned());
        } else {
            let tok = format!("word{i}");
            words.push(wt(&tok, st, en));
            v_parts.push(tok.clone());
            c_parts.push(tok);
        }
    }
    let diff = diff_verbatim_clean(&words, &v_parts.join(" "), &c_parts.join(" "));
    let fillers = extract_filler_spans(&diff, false);
    assert_eq!(fillers.len(), 50);
    for (idx, f) in fillers.iter().enumerate() {
        assert_eq!(f.text, "uh");
        assert_eq!(f.word_indices, vec![idx * 10 + 5]);
        if idx > 0 {
            assert!(f.start > fillers[idx - 1].end);
        }
    }
}

#[test]
fn test_subtitle_srt_vtt_extreme_timestamps_nan_neg_inf_zero_duration_and_1000h() {
    let words = vec![
        wt("NaN.", f64::NAN, f64::NAN),
        wt("NegInf.", f64::NEG_INFINITY, -50.0),
        wt("ZeroDur.", 12.345, 12.345),
        wt("Inverted.", 20.0, 15.0),
        wt("ThousandHours.", 3_600_000.0, 3_600_005.5),
    ];
    let srt = format_srt(&words, false);
    let vtt = format_vtt(&words, false);

    assert!(
        srt.contains("00:00:00,000 --> 00:00:00,000\nNaN."),
        "srt:\n{srt}"
    );
    assert!(
        srt.contains("00:00:00,000 --> 00:00:00,000\nNegInf."),
        "srt:\n{srt}"
    );
    assert!(
        srt.contains("00:00:12,345 --> 00:00:12,345\nZeroDur."),
        "srt:\n{srt}"
    );
    assert!(
        srt.contains("00:00:20,000 --> 00:00:15,000\nInverted."),
        "srt:\n{srt}"
    );
    assert!(
        srt.contains("1000:00:00,000 --> 1000:00:05,500\nThousandHours."),
        "srt:\n{srt}"
    );

    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(
        vtt.contains("1000:00:00.000 --> 1000:00:05.500\nThousandHours."),
        "vtt:\n{vtt}"
    );
}

#[test]
fn test_subtitle_srt_vtt_unicode_emoji_rtl_multiline_and_single_overlong_word() {
    let long_word = "supercalifragilisticexpialidocious".repeat(3); // 102 chars > max_chars=48
    let words = vec![
        wt("مرحبا", 0.0, 0.3),
        wt("👨‍👩‍👧‍👦", 0.3, 0.6),
        wt(&long_word, 0.6, 1.2),
        wt("end", 1.2, 1.5),
    ];
    let srt = format_srt(&words, false);
    let vtt = format_vtt(&words, false);
    assert!(srt.contains(&long_word));
    assert!(srt.contains("مرحبا"));
    assert!(srt.contains("👨‍👩‍👧‍👦"));
    assert!(srt.contains("end"));
    assert!(vtt.contains(&long_word));

    // Verify SRT cue indices are strictly contiguous 1..=N.
    let blocks: Vec<&str> = srt.trim().split("\n\n").collect();
    assert_eq!(blocks.len(), 3);
    for (idx, block) in blocks.iter().enumerate() {
        let first_line = block.lines().next().unwrap_or("");
        assert_eq!(first_line, (idx + 1).to_string());
    }
}

#[test]
fn test_align_words_single_chunk_extreme_boundary_logits_plus_minus_1000() {
    // Tests numerical stability of `log_sigmoid` at +/- 1000.0 (naive exp(1000) would overflow to
    // Inf/NaN).
    let logits = [
        -5.0_f32, 6.0, -5.0, // enc 0 -> tok 1
        -5.0, 6.0, -5.0, // enc 1 -> tok 1
        6.0, -5.0, -5.0, // enc 2 -> blank
        -5.0, -5.0, 6.0, // enc 3 -> tok 2
        -5.0, -5.0, 6.0, // enc 4 -> tok 2
    ];
    let words = vec![("alpha".to_owned(), vec![1]), ("beta".to_owned(), vec![2])];

    let mut b_logits = vec![-1000.0_f32; 40 * 2];
    b_logits[2 * 2] = 1000.0;
    b_logits[12 * 2 + 1] = 1000.0;
    b_logits[22 * 2] = 1000.0;
    b_logits[34 * 2 + 1] = 1000.0;

    let (timed, warn) = align_words_single_chunk(
        &words,
        &logits,
        5,
        3,
        0,
        Some(&b_logits),
        40,
        0.0,
        AlignmentParams::default(),
    );
    assert!(warn.is_none(), "unexpected warning: {warn:?}");
    assert_eq!(timed.len(), 2);
    assert!((timed[0].start - 0.02).abs() < 1e-6);
    assert!((timed[0].end - 0.12).abs() < 1e-6);
    assert!((timed[1].start - 0.22).abs() < 1e-6);
    assert!((timed[1].end - 0.34).abs() < 1e-6);
    assert!(
        timed
            .iter()
            .all(|w| w.start.is_finite() && w.end.is_finite())
    );
}
