//! Strictly orthogonal, brutal, acoustic/DSP physics & Metal GPU E2E test suite for
//! `ace-music-decoder` (`clade:VP-50`, Domain D53).
//!
//! - **Cross-platform CPU suite (18 tests)**:
//!   - Silence -> zero-DC finite stereo WAV chain
//!   - Parseval / RMS energy quadratic scaling monotonicity & multitone orthogonality additivity
//!   - Centered iSTFT phase-shift delay accuracy, quadrature cosine/sine orthogonality, prime frame
//!     counts (`1, 3, 7, 17, 33`), and invalid config/shape rejection matrix
//!   - 4x oversampled soft clipping RMS drive monotonicity, zero-DC symmetry under heavy drive, and
//!     extreme finite/subnormal safety
//!   - BS.1770 `-16 LUFS` loudness invariance across a 40 dB input range, L/R swap symmetry,
//!     mono-vs-stereo exact `+3.01 dB` law, and DC high-pass rejection
//!   - 24-bit stereo WAV exact interleave/de-interleave bijection, NaN/Inf safety, channel
//!     isolation, and prime-length chunk partition invariants
//! - **Apple Metal GPU E2E suite (12 tests, `#[cfg(all(target_os = "macos", not(feature =
//!   "cuda")))]`)**:
//!   - Synthetic tiny EAR-VAE2 `SpecDecoder`: **chunked vs full-sequence seam continuity** (zero
//!     step-discontinuity artifact at tile/chunk boundaries), prime temporal lengths (`1, 3, 7, 17,
//!     33`), prime bottleneck channels (`7, 13`), silence-in bounded output, 15-cycle reuse
//!     zero-drift determinism, FP16 stability across magnitudes, stereo L/R split isolation,
//!     perturbation sensitivity, decoder -> mastering -> WAV E2E, overlap sweep consistency,
//!     progress/cancel recovery, and safetensors validation matrix.
//!
//! Zero overlap with `ace_music_decoder_e2e.rs` and `ace_music_e2e.rs`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use realfft::{RealFftPlanner, num_complex::Complex32};
use tensa_ace_music::decoder::{
    CenteredIstft, DecoderError, EAR_FFT_SIZE, EAR_HOP_SIZE, TARGET_LUFS, compute_decoder_chunks,
    integrated_loudness_lufs, master_stereo_pcm, soft_clip_channel_4x, write_wav_24bit_stereo,
};

fn decode_i24_le(b: [u8; 3]) -> i32 {
    let raw = i32::from(b[0]) | (i32::from(b[1]) << 8) | (i32::from(b[2]) << 16);
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    }
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / (samples.len() as f64);
    mean_sq.sqrt()
}

fn forward_centered_stft(signal: &[f32], fft_size: usize, hop_size: usize) -> Vec<f32> {
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_size);
    let window: Vec<f32> = (0..fft_size)
        .map(|n| {
            let phase = 2.0 * std::f64::consts::PI * (n as f64) / (fft_size as f64);
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect();
    let pad = fft_size / 2;
    let n_frames = signal.len() / hop_size;
    let padded_len = fft_size + (n_frames - 1) * hop_size;
    let mut padded = vec![0.0f32; padded_len];
    let copy_len = signal.len().min(padded_len - pad);
    padded[pad..pad + copy_len].copy_from_slice(&signal[..copy_len]);

    let full_bins = fft_size / 2 + 1;
    let mut out = vec![0.0f32; n_frames * full_bins * 2];
    let mut frame_buf = vec![0.0f32; fft_size];
    let mut spec = vec![Complex32::new(0.0, 0.0); full_bins];
    let mut scratch = r2c.make_scratch_vec();

    for f in 0..n_frames {
        let start = f * hop_size;
        for ((dst, &s), &w) in frame_buf
            .iter_mut()
            .zip(&padded[start..start + fft_size])
            .zip(&window)
        {
            *dst = s * w;
        }
        r2c.process_with_scratch(&mut frame_buf, &mut spec, &mut scratch)
            .expect("r2c");
        let base = f * full_bins * 2;
        for (bin, c) in spec.iter().enumerate() {
            out[base + bin * 2] = c.re;
            out[base + bin * 2 + 1] = c.im;
        }
    }
    out
}

// ===========================================================================
// Cross-platform CPU acoustic & DSP physics invariants (18 tests)
// ===========================================================================

#[test]
fn decoder_phys_silence_zero_dc_finite_stereo_through_full_chain() {
    let istft = CenteredIstft::new(256, 64).expect("istft");
    let frames = 16usize;
    let bins = 129usize;
    let zero_spec = vec![0.0f32; frames * bins * 2];
    let mono = istft.inverse(&zero_spec, frames, bins).expect("inverse");
    assert_eq!(mono.len(), frames * 64);

    let (ml, mr) = master_stereo_pcm(&mono, &mono);
    assert!(ml.iter().all(|&s| s.is_finite() && s == 0.0));
    assert!(mr.iter().all(|&s| s.is_finite() && s == 0.0));
    let dc_l: f64 = ml.iter().map(|&s| f64::from(s)).sum::<f64>() / (ml.len() as f64);
    assert_eq!(dc_l, 0.0);

    let mut wav = Vec::new();
    write_wav_24bit_stereo(&mut wav, &ml, &mr).expect("wav");
    assert_eq!(wav.len(), 44 + ml.len() * 6);
    assert!(wav[44..].iter().all(|&b| b == 0));
}

#[test]
fn decoder_phys_parseval_rms_energy_monotonicity_across_amplitudes() {
    let istft = CenteredIstft::new(512, 128).expect("istft");
    let frames = 20usize;
    let bins = 257usize;
    let base_spec: Vec<f32> = (0..frames * bins * 2)
        .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.02)
        .collect();

    let scales = [0.05f32, 0.2, 0.8, 3.2];
    let mut energies = Vec::new();
    for &k in &scales {
        let scaled: Vec<f32> = base_spec.iter().map(|&v| v * k).collect();
        let pcm = istft.inverse(&scaled, frames, bins).expect("inverse");
        let energy: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        energies.push(energy);
    }

    // Strict quadratic scaling: E(k * X) == k^2 * E(X).
    assert!(energies.windows(2).all(|w| w[0] < w[1]));
    for i in 1..scales.len() {
        let expected_ratio = f64::from(scales[i] / scales[0]).powi(2);
        let got_ratio = energies[i] / energies[0];
        assert!(
            (got_ratio - expected_ratio).abs() / expected_ratio < 1e-5,
            "Parseval scaling violated at idx {i}: got={got_ratio}, want={expected_ratio}"
        );
    }
}

#[test]
fn decoder_phys_parseval_multitone_orthogonality_energy_additivity() {
    let fft_size = 512usize;
    let hop_size = 128usize;
    let istft = CenteredIstft::new(fft_size, hop_size).expect("istft");
    let frames = 32usize;
    let n = frames * hop_size;
    let sr = 48_000.0f64;

    // Bin-aligned frequencies (k=4 -> 375 Hz, k=16 -> 1500 Hz) are strictly orthogonal.
    let s1: Vec<f32> = (0..n)
        .map(|i| (0.35 * (2.0 * std::f64::consts::PI * 375.0 * (i as f64) / sr).sin()) as f32)
        .collect();
    let s2: Vec<f32> = (0..n)
        .map(|i| (0.25 * (2.0 * std::f64::consts::PI * 1500.0 * (i as f64) / sr).cos()) as f32)
        .collect();
    let sum_sig: Vec<f32> = s1.iter().zip(&s2).map(|(&a, &b)| a + b).collect();

    let y1 = istft
        .inverse(&forward_centered_stft(&s1, fft_size, hop_size), frames, 257)
        .expect("y1");
    let y2 = istft
        .inverse(&forward_centered_stft(&s2, fft_size, hop_size), frames, 257)
        .expect("y2");
    let ys = istft
        .inverse(
            &forward_centered_stft(&sum_sig, fft_size, hop_size),
            frames,
            257,
        )
        .expect("ys");

    let e = |x: &[f32]| -> f64 {
        x[fft_size..n - fft_size]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum()
    };
    let e1 = e(&y1);
    let e2 = e(&y2);
    let es = e(&ys);
    assert!(
        (es - (e1 + e2)).abs() / es < 1e-4,
        "orthogonal energy additivity failed: e1={e1}, e2={e2}, es={es}"
    );
}

#[test]
fn decoder_phys_istft_phase_shift_delay_accuracy() {
    // Multiplying every frame's frequency bin k by exp(-j * 2*pi*k*d / N) on a pure bin-aligned
    // tone delays the time-domain waveform by exact `d` samples!
    let fft_size = 256usize;
    let hop_size = 64usize;
    let istft = CenteredIstft::new(fft_size, hop_size).expect("istft");
    let frames = 24usize;
    let bins = fft_size / 2 + 1;
    let k_bin = 8usize; // exact 8 cycles per 256 samples => period = 32 samples
    let delay_samples = 7usize;

    let make_spec = |extra_phase: f64| -> Vec<f32> {
        let mut spec = vec![0.0f32; frames * bins * 2];
        for f in 0..frames {
            // Frame starts at sample `f * hop_size`, advance phase by 2*pi*k*(f*hop)/N.
            let frame_phase = 2.0 * std::f64::consts::PI * (k_bin as f64) * ((f * hop_size) as f64)
                / (fft_size as f64)
                - extra_phase;
            let base = (f * bins + k_bin) * 2;
            spec[base] = (10.0 * frame_phase.cos()) as f32;
            spec[base + 1] = (10.0 * frame_phase.sin()) as f32;
        }
        spec
    };

    let y0 = istft.inverse(&make_spec(0.0), frames, bins).expect("y0");
    let phase_shift =
        2.0 * std::f64::consts::PI * (k_bin as f64) * (delay_samples as f64) / (fft_size as f64);
    let yd = istft
        .inverse(&make_spec(phase_shift), frames, bins)
        .expect("yd");

    let max_err = (fft_size..y0.len() - fft_size)
        .map(|i| (yd[i] - y0[i - delay_samples]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "phase-shift delay accuracy drifted: max_err={max_err}"
    );
}

#[test]
fn decoder_phys_istft_quadrature_cosine_sine_orthogonality() {
    let fft_size = 256usize;
    let hop_size = 64usize;
    let istft = CenteredIstft::new(fft_size, hop_size).expect("istft");
    let frames = 20usize;
    let bins = fft_size / 2 + 1;
    let k_bin = 4usize; // 4 cycles per 256 samples => exact integer cycles per hop (1 cycle/hop)

    let mut spec_cos = vec![0.0f32; frames * bins * 2];
    let mut spec_sin = vec![0.0f32; frames * bins * 2];
    for f in 0..frames {
        let base = (f * bins + k_bin) * 2;
        spec_cos[base] = 16.0;
        spec_sin[base + 1] = 16.0;
    }
    let yc = istft.inverse(&spec_cos, frames, bins).expect("cos");
    let ys = istft.inverse(&spec_sin, frames, bins).expect("sin");

    let inner = fft_size..yc.len() - fft_size;
    let dot: f64 = yc[inner.clone()]
        .iter()
        .zip(&ys[inner.clone()])
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let norm = (rms(&yc[inner.clone()]) * rms(&ys[inner.clone()]) * (inner.len() as f64)).max(1e-9);
    assert!(
        (dot / norm).abs() < 1e-4,
        "quadrature orthogonality violated: normalized dot = {}",
        dot / norm
    );
}

#[test]
fn decoder_phys_soft_clip_rms_energy_monotonicity_under_drive() {
    let n = 1_024usize;
    let sine: Vec<f32> = (0..n)
        .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();

    let drives = [0.25f32, 0.5, 1.0, 2.0, 4.0, 8.0];
    let mut prev_rms = 0.0f64;
    for &g in &drives {
        let out = soft_clip_channel_4x(&sine, g);
        assert!(
            out.iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        let cur_rms = rms(&out[128..n - 128]);
        assert!(
            cur_rms > prev_rms,
            "drive={g}: RMS must increase monotonically ({cur_rms} <= {prev_rms})"
        );
        prev_rms = cur_rms;
    }
}

#[test]
fn decoder_phys_soft_clip_zero_dc_symmetry_under_heavy_drive() {
    let n = 2_400usize; // Exact 20 cycles of 400 Hz at 48 kHz (120 samples/cycle)
    let sine: Vec<f32> = (0..n)
        .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 400.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let out = soft_clip_channel_4x(&sine, 6.0);
    // [240..2160) is exact 16 full cycles (1920 samples), clear of the 34-sample FIR boundary.
    let inner = &out[240..n - 240];
    let mean = inner.iter().map(|&s| f64::from(s)).sum::<f64>() / (inner.len() as f64);
    assert!(
        mean.abs() < 1e-5,
        "symmetric soft clipping introduced DC offset: mean={mean}"
    );
}

#[test]
fn decoder_phys_soft_clip_extreme_finite_and_subnormal_safety() {
    let subnormals = [
        1e-40f32,
        -1e-40,
        0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        0.0,
        1e-38,
        -1e-38,
    ];
    let out_sub = soft_clip_channel_4x(&subnormals, 1.0);
    assert!(
        out_sub
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
    );

    let huge = [1e10f32, -1e10, 1e12, -1e12, 0.0, 1e8, -1e8, 0.0];
    let out_huge = soft_clip_channel_4x(&huge, 10.0);
    assert!(
        out_huge
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
    );
}

#[test]
fn decoder_phys_mastering_loudness_invariance_across_40db_input_range() {
    let n = 24_000usize; // 0.5s > one 400ms BS.1770 loudness block
    let unit_tone: Vec<f32> = (0..n)
        .map(|i| {
            let t = (i as f32) / 48_000.0;
            0.5 * (2.0 * std::f32::consts::PI * 880.0 * t).sin()
                + 0.3 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin()
        })
        .collect();

    for &amp in &[0.01f32, 0.05, 0.2, 0.5] {
        let scaled: Vec<f32> = unit_tone.iter().map(|&s| s * amp).collect();
        let (ml, mr) = master_stereo_pcm(&scaled, &scaled);
        let lufs = integrated_loudness_lufs(&ml, &mr).expect("mastered lufs");
        assert!(
            (lufs - TARGET_LUFS).abs() < 0.35,
            "amp={amp} mastered to {lufs} LUFS (target {TARGET_LUFS})"
        );
    }
}

#[test]
fn decoder_phys_loudness_channel_swap_symmetry_and_mono_vs_stereo_3db() {
    let n = 48_000usize;
    let left: Vec<f32> = (0..n)
        .map(|i| 0.12 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let right: Vec<f32> = (0..n)
        .map(|i| 0.04 * (2.0 * std::f32::consts::PI * 660.0 * (i as f32) / 48_000.0).cos())
        .collect();
    let zeros = vec![0.0f32; n];

    let lr = integrated_loudness_lufs(&left, &right).expect("lr");
    let rl = integrated_loudness_lufs(&right, &left).expect("rl");
    assert!(
        (lr - rl).abs() < 1e-10,
        "L/R swap broke symmetry: {lr} vs {rl}"
    );

    let l_mono = integrated_loudness_lufs(&left, &zeros).expect("mono");
    let l_stereo = integrated_loudness_lufs(&left, &left).expect("stereo");
    let expected_delta = 10.0 * 2.0f64.log10(); // +3.0103 dB
    assert!(
        ((l_stereo - l_mono) - expected_delta).abs() < 1e-4,
        "mono-vs-stereo delta={} != {expected_delta}",
        l_stereo - l_mono
    );
}

#[test]
fn decoder_phys_loudness_dc_rejected_by_k_weighting_highpass() {
    let n = 48_000usize;
    let dc = vec![0.5f32; n];
    let sine_same_rms: Vec<f32> = (0..n)
        .map(|i| {
            0.5 * std::f32::consts::SQRT_2
                * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin()
        })
        .collect();

    let l_sine = integrated_loudness_lufs(&sine_same_rms, &sine_same_rms).expect("sine");
    if let Some(l_dc) = integrated_loudness_lufs(&dc, &dc) {
        assert!(
            l_dc < l_sine - 25.0,
            "BS.1770 K-weighting must strongly attenuate DC: l_dc={l_dc}, l_sine={l_sine}"
        );
    }
}

#[test]
fn decoder_phys_wav_24bit_stereo_interleave_roundtrip_bijection() {
    // Choose exact dyadic 24-bit representable floats k / 2^23 so quantization is an exact
    // bijection!
    let ints_l: Vec<i32> = vec![
        -8_388_608, -4_000_000, -123_456, -1, 0, 1, 65_536, 4_194_304, 8_388_607,
    ];
    let ints_r: Vec<i32> = vec![
        8_388_607, 3_333_333, -777_777, 1, 0, -1, -999_999, 2_000_000, -8_388_608,
    ];
    let left: Vec<f32> = ints_l.iter().map(|&k| (k as f32) / 8_388_608.0).collect();
    let right: Vec<f32> = ints_r.iter().map(|&k| (k as f32) / 8_388_608.0).collect();

    let mut wav = Vec::new();
    write_wav_24bit_stereo(&mut wav, &left, &right).expect("wav");
    let payload = &wav[44..];
    for i in 0..ints_l.len() {
        let dec_l = decode_i24_le([payload[i * 6], payload[i * 6 + 1], payload[i * 6 + 2]]);
        let dec_r = decode_i24_le([payload[i * 6 + 3], payload[i * 6 + 4], payload[i * 6 + 5]]);
        assert_eq!(dec_l, ints_l[i], "left bijection drift at frame {i}");
        assert_eq!(dec_r, ints_r[i], "right bijection drift at frame {i}");
    }
}

#[test]
fn decoder_phys_wav_24bit_nan_inf_clamping_safety() {
    let left = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0];
    let right = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5];
    let mut wav = Vec::new();
    write_wav_24bit_stereo(&mut wav, &left, &right).expect("wav handles non-finite safely");
    assert_eq!(wav.len(), 44 + 4 * 6);
    let p = &wav[44..];
    assert_eq!(decode_i24_le([p[0], p[1], p[2]]), 8_388_607);
    assert_eq!(decode_i24_le([p[6], p[7], p[8]]), -8_388_608);
    assert_eq!(decode_i24_le([p[12], p[13], p[14]]), 0); // NaN -> 0
    assert_eq!(decode_i24_le([p[3], p[4], p[5]]), 0); // NaN -> 0
    assert_eq!(decode_i24_le([p[9], p[10], p[11]]), 8_388_607);
    assert_eq!(decode_i24_le([p[15], p[16], p[17]]), -8_388_608);
}

#[test]
fn decoder_phys_wav_24bit_channel_isolation_left_only_vs_right_only() {
    let sig = [0.25f32, -0.5, 0.75, -0.125];
    let zeros = [0.0f32; 4];

    let mut wav_l = Vec::new();
    write_wav_24bit_stereo(&mut wav_l, &sig, &zeros).expect("left only");
    let mut wav_r = Vec::new();
    write_wav_24bit_stereo(&mut wav_r, &zeros, &sig).expect("right only");

    for f in 0..sig.len() {
        let base = 44 + f * 6;
        assert_eq!(&wav_l[base + 3..base + 6], &[0, 0, 0]);
        assert_ne!(&wav_l[base..base + 3], &[0, 0, 0]);
        assert_eq!(&wav_r[base..base + 3], &[0, 0, 0]);
        assert_eq!(&wav_r[base + 3..base + 6], &wav_l[base..base + 3]);
    }
}

#[test]
fn decoder_phys_istft_config_and_input_rejection_matrix() {
    for &(fft, hop) in &[
        (0, 4),
        (2, 1),
        (14, 4),
        (17, 4),
        (1025, 256),
        (64, 0),
        (64, 65),
    ] {
        assert!(
            matches!(CenteredIstft::new(fft, hop), Err(DecoderError::Shape(_))),
            "expected Shape error for fft={fft}, hop={hop}"
        );
    }

    let istft = CenteredIstft::new(64, 16).expect("istft");
    for bad_bins in [0usize, 31, 34, 64] {
        assert!(matches!(
            istft.inverse(&vec![0.0; 2 * bad_bins * 2], 2, bad_bins),
            Err(DecoderError::Shape(_))
        ));
    }
    assert!(matches!(
        istft.inverse(&vec![0.0; 2 * 32 * 2 - 1], 2, 32),
        Err(DecoderError::Shape(_))
    ));
    assert!(matches!(
        istft.inverse(&vec![0.0; 2 * 32 * 2 + 1], 2, 32),
        Err(DecoderError::Shape(_))
    ));
}

#[test]
fn decoder_phys_chunk_partition_prime_lengths_and_monotonic_bounds() {
    for &(chunk_frames, overlap) in &[(8usize, 2usize), (16, 4), (32, 8), (128, 32)] {
        for total in [1usize, 2, 3, 5, 7, 13, 17, 31, 33, 67, 127, 131, 257, 509] {
            let chunks =
                compute_decoder_chunks(total, chunk_frames, overlap).expect("prime partition");
            assert!(!chunks.is_empty());
            let mut cursor = 0usize;
            for ch in &chunks {
                assert!(ch.end - ch.start <= chunk_frames);
                assert!(ch.keep_local_start < ch.keep_local_end);
                assert_eq!(ch.start + ch.keep_local_start, cursor);
                cursor = ch.start + ch.keep_local_end;
            }
            assert_eq!(cursor, total);
        }
    }
}

#[test]
fn decoder_phys_chunk_partition_error_matrix() {
    for &(chunk_frames, overlap) in &[(0usize, 0usize), (0, 1), (16, 16), (16, 32), (1, 1)] {
        assert!(
            matches!(
                compute_decoder_chunks(64, chunk_frames, overlap),
                Err(DecoderError::Shape(_))
            ),
            "expected error for chunk={chunk_frames}, overlap={overlap}"
        );
    }
}

#[test]
fn decoder_phys_istft_prime_frame_counts_exact_sample_length() {
    let istft = CenteredIstft::new(EAR_FFT_SIZE, EAR_HOP_SIZE).expect("istft");
    let half_bins = EAR_FFT_SIZE / 2;
    let full_bins = half_bins + 1;

    for frames in [1usize, 3, 7, 17, 33] {
        for bins in [half_bins, full_bins] {
            let spec: Vec<f32> = (0..frames * bins * 2)
                .map(|i| if i % 97 == 0 { 0.25 } else { 0.0 })
                .collect();
            let pcm = istft.inverse(&spec, frames, bins).expect("prime istft");
            assert_eq!(pcm.len(), frames * EAR_HOP_SIZE);
            assert!(pcm.iter().all(|s| s.is_finite()));
        }
    }
}

// ===========================================================================
// Apple Metal GPU EAR-VAE2 SpecDecoder physics E2E suite (12 tests)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        io::Write as _,
        sync::{Arc, OnceLock},
    };

    use half::f16;
    use tempfile::NamedTempFile;
    use tensa_ace_music::{
        decoder::{
            Bottleneck1dWeights, DecoderBlockSpec, DecoderBlockWeights, DecoderError, SpecDecoder,
            master_stereo_pcm, write_wav_24bit_stereo,
        },
        metal_runtime::{MetalBuffer, MetalContext, SafetensorsReader},
    };

    use super::rms;

    fn shared_ctx() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| Arc::new(MetalContext::new().expect("MetalContext"))))
    }

    fn f32_buf(ctx: &MetalContext, n: usize, val: f32) -> MetalBuffer {
        ctx.buffer_from_slice(&vec![val; n]).expect("f32 buf")
    }

    fn f16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
        let v: Vec<f16> = (0..n)
            .map(|i| f16::from_f32((((i * 5 + salt * 7) % 13) as f32 - 6.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).expect("f16 buf")
    }

    fn mini_block(ctx: &MetalContext, spec: DecoderBlockSpec, salt: usize) -> DecoderBlockWeights {
        DecoderBlockWeights {
            spec,
            act_alpha_f32: f32_buf(ctx, spec.in_freq, 1.0),
            act_inv_beta_f32: f32_buf(ctx, spec.in_freq, 0.5),
            conv1_weight_f16: f16_buf(ctx, spec.c_out * 9 * spec.c_in, salt + 1, 0.015),
            conv1_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
            tconv_weight_f16: f16_buf(
                ctx,
                spec.c_out * spec.k_t * spec.k_f * spec.c_out,
                salt + 2,
                0.015,
            ),
            tconv_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
            proj_weight_f16: f16_buf(ctx, spec.c_out * spec.c_in, salt + 3, 0.015),
            proj_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
        }
    }

    fn build_mini_decoder(
        ctx: Arc<MetalContext>,
        in_channels: usize,
        chunk_frames: usize,
        chunk_overlap: usize,
    ) -> SpecDecoder {
        let bn_out = 32usize; // pre_split c_in(8) * in_freq(4) = 32
        let bn = Bottleneck1dWeights {
            act1_alpha: f32_buf(&ctx, in_channels, 1.0),
            act1_inv_beta: f32_buf(&ctx, in_channels, 0.5),
            conv1_weight: f32_buf(&ctx, bn_out * in_channels, 0.02),
            conv1_bias: f32_buf(&ctx, bn_out, 0.0),
            act2_alpha: f32_buf(&ctx, bn_out, 1.0),
            act2_inv_beta: f32_buf(&ctx, bn_out, 0.5),
            conv2_weight: f32_buf(&ctx, bn_out * bn_out, 0.01),
            conv2_bias: f32_buf(&ctx, bn_out, 0.0),
            shortcut_weight: f32_buf(&ctx, bn_out * in_channels, 0.02),
            shortcut_bias: f32_buf(&ctx, bn_out, 0.0),
            in_channels,
            out_channels: bn_out,
        };
        let pre = mini_block(
            &ctx,
            DecoderBlockSpec {
                c_in: 8,
                c_out: 16,
                in_freq: 4,
                stride_t: 1,
                stride_f: 1,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            },
            10,
        );
        let stream = vec![
            mini_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 8,
                    in_freq: 4,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
                20,
            ),
            mini_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 4,
                    in_freq: 8,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
                30,
            ),
        ];
        let out_w = f16_buf(&ctx, 2 * 9 * 4, 40, 0.04);
        let out_b = f32_buf(&ctx, 2, 0.0);
        SpecDecoder::from_parts(
            ctx,
            bn,
            pre,
            stream,
            out_w,
            out_b,
            3,
            32,
            8,
            chunk_frames,
            chunk_overlap,
        )
        .expect("mini decoder")
    }

    fn smooth_latents(frames: usize, ch: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * ch);
        for t in 0..frames {
            for c in 0..ch {
                let phase = 2.0 * std::f32::consts::PI * (t as f32) / 16.0 + (c as f32) * 0.4;
                out.push(0.4 * phase.sin() + 0.15 * (2.0 * phase).cos());
            }
        }
        out
    }

    fn write_safetensors(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> NamedTempFile {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hb = serde_json::to_vec(&header).expect("ser");
        let mut f = NamedTempFile::new().expect("tmp");
        f.write_all(&(hb.len() as u64).to_le_bytes()).expect("len");
        f.write_all(&hb).expect("hdr");
        f.write_all(&payload).expect("payload");
        f.flush().expect("flush");
        f
    }

    #[test]
    fn decoder_metal_chunked_vs_full_sequence_seam_continuity() {
        let ctx = shared_ctx();
        let dec_full = build_mini_decoder(Arc::clone(&ctx), 8, 64, 0);
        let dec_chunked = build_mini_decoder(ctx, 8, 12, 6);

        let frames = 20usize;
        let latents = smooth_latents(frames, 8);
        let full = dec_full.decode_latents(&latents, frames).expect("full");
        let chunked = dec_chunked
            .decode_latents(&latents, frames)
            .expect("chunked");

        assert_eq!(full.left.len(), frames * 32);
        assert_eq!(chunked.left.len(), full.left.len());
        assert_eq!(chunked.right.len(), full.right.len());

        // Chunk 0 keeps [0..9), chunk 1 keeps [9..15), chunk 2 keeps [15..20).
        // Verify seam samples at frame boundaries 9*32=288 and 15*32=480 match full-sequence
        // decode closely with ZERO step-discontinuity artifact!
        let max_full_step = full
            .left
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        for seam in [9 * 32usize, 15 * 32usize] {
            let seam_jump_l = (chunked.left[seam] - chunked.left[seam - 1]).abs();
            let seam_jump_r = (chunked.right[seam] - chunked.right[seam - 1]).abs();
            let seam_err_l = (chunked.left[seam] - full.left[seam]).abs();
            let seam_err_r = (chunked.right[seam] - full.right[seam]).abs();
            assert!(
                seam_jump_l <= max_full_step * 2.5 + 1e-3,
                "left step discontinuity at seam {seam}: jump={seam_jump_l}, \
                 max_full_step={max_full_step}"
            );
            assert!(
                seam_jump_r <= max_full_step * 2.5 + 1e-3,
                "right step discontinuity at seam {seam}: jump={seam_jump_r}, \
                 max_full_step={max_full_step}"
            );
            assert!(
                seam_err_l < 5e-2 && seam_err_r < 5e-2,
                "chunked vs full drift at seam {seam}: err_l={seam_err_l}, err_r={seam_err_r}"
            );
        }

        // Global RMS difference between chunked and full decode must be tiny.
        let diff_l: Vec<f32> = full
            .left
            .iter()
            .zip(&chunked.left)
            .map(|(&a, &b)| a - b)
            .collect();
        let rel_err = rms(&diff_l) / rms(&full.left).max(1e-6);
        assert!(
            rel_err < 0.05,
            "chunked vs full relative RMS error too high: {rel_err}"
        );
    }

    #[test]
    fn decoder_metal_prime_temporal_lengths_1_3_7_17_33() {
        let dec = build_mini_decoder(shared_ctx(), 8, 10, 4);
        for frames in [1usize, 3, 7, 17, 33] {
            let latents = smooth_latents(frames, 8);
            let pcm = dec.decode_latents(&latents, frames).expect("prime decode");
            assert_eq!(pcm.left.len(), frames * 32);
            assert_eq!(pcm.right.len(), frames * 32);
            assert!(
                pcm.left.iter().all(|v| v.is_finite()) && pcm.right.iter().all(|v| v.is_finite()),
                "non-finite PCM for T={frames}"
            );
        }
    }

    #[test]
    fn decoder_metal_prime_bottleneck_channels_7_and_13() {
        let ctx = shared_ctx();
        for ch in [7usize, 13] {
            let dec = build_mini_decoder(Arc::clone(&ctx), ch, 8, 2);
            let frames = 7usize;
            let latents = smooth_latents(frames, ch);
            let pcm = dec.decode_latents(&latents, frames).expect("prime ch");
            assert_eq!(pcm.left.len(), frames * 32);
            assert_eq!(pcm.right.len(), frames * 32);
            assert!(pcm.left.iter().all(|v| v.is_finite()));
            assert!(pcm.right.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn decoder_metal_silence_zero_latents_bounded_finite_output() {
        let dec = build_mini_decoder(shared_ctx(), 8, 8, 2);
        let frames = 10usize;
        let zeros = vec![0.0f32; frames * 8];
        let pcm = dec.decode_latents(&zeros, frames).expect("silence");
        assert_eq!(pcm.left.len(), frames * 32);
        assert!(pcm.left.iter().all(|v| v.is_finite()));
        assert!(pcm.right.iter().all(|v| v.is_finite()));
        let peak_l = pcm.left.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let peak_r = pcm.right.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            peak_l < 1e-4 && peak_r < 1e-4,
            "zero latents with zero bias should stay near silence: peak_l={peak_l}, \
             peak_r={peak_r}"
        );
    }

    #[test]
    fn decoder_metal_15_cycle_reuse_determinism_zero_drift() {
        let dec = build_mini_decoder(shared_ctx(), 8, 8, 2);
        let canon = smooth_latents(9, 8);
        let baseline = dec.decode_latents(&canon, 9).expect("baseline");

        for cycle in 0..15usize {
            if cycle % 3 == 0 {
                let got = dec.decode_latents(&canon, 9).expect("canon");
                assert_eq!(got.left, baseline.left, "left drift at cycle {cycle}");
                assert_eq!(got.right, baseline.right, "right drift at cycle {cycle}");
            } else {
                let frames = 3 + (cycle % 11);
                let alt: Vec<f32> = (0..frames * 8)
                    .map(|i| (((i + cycle * 17) % 19) as f32 - 9.0) * 0.2)
                    .collect();
                let pcm = dec.decode_latents(&alt, frames).expect("alt");
                assert!(pcm.left.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn decoder_metal_f16_stability_tiny_nominal_and_large_latent_magnitudes() {
        let dec = build_mini_decoder(shared_ctx(), 8, 8, 2);
        let base = smooth_latents(7, 8);
        for &scale in &[1e-4f32, 0.5, 5.0] {
            let scaled: Vec<f32> = base.iter().map(|&v| v * scale).collect();
            let pcm = dec.decode_latents(&scaled, 7).expect("scale decode");
            assert!(
                pcm.left.iter().all(|v| v.is_finite()) && pcm.right.iter().all(|v| v.is_finite()),
                "FP16 decoder instability at latent scale={scale}"
            );
        }
    }

    #[test]
    fn decoder_metal_stereo_channel_separation_asymmetric_pre_split() {
        let ctx = shared_ctx();
        let bn = Bottleneck1dWeights {
            act1_alpha: f32_buf(&ctx, 8, 1.0),
            act1_inv_beta: f32_buf(&ctx, 8, 0.5),
            conv1_weight: f32_buf(&ctx, 32 * 8, 0.05),
            conv1_bias: f32_buf(&ctx, 32, 0.0),
            act2_alpha: f32_buf(&ctx, 32, 1.0),
            act2_inv_beta: f32_buf(&ctx, 32, 0.5),
            conv2_weight: f32_buf(&ctx, 32 * 32, 0.02),
            conv2_bias: f32_buf(&ctx, 32, 0.0),
            shortcut_weight: f32_buf(&ctx, 32 * 8, 0.05),
            shortcut_bias: f32_buf(&ctx, 32, 0.0),
            in_channels: 8,
            out_channels: 32,
        };
        // Pre-split outputs 16 channels: [0..8] -> Left, [8..16] -> Right.
        // Zero out all weights feeding Right channels [8..16] so Right MUST stay strictly silent!
        let pre_spec = DecoderBlockSpec {
            c_in: 8,
            c_out: 16,
            in_freq: 4,
            stride_t: 1,
            stride_f: 1,
            k_t: 3,
            k_f: 3,
            pad_t: 1,
            pad_f: 1,
        };
        let mut conv1_w = vec![f16::ZERO; 16 * 9 * 8];
        let mut tconv_w = vec![f16::ZERO; 16 * 9 * 16];
        let mut proj_w = vec![f16::ZERO; 16 * 8];
        for c_out in 0..8 {
            for idx in 0..(9 * 8) {
                conv1_w[c_out * 9 * 8 + idx] = f16::from_f32(0.05);
            }
            for idx in 0..(9 * 16) {
                tconv_w[c_out * 9 * 16 + idx] = f16::from_f32(0.03);
            }
            for idx in 0..8 {
                proj_w[c_out * 8 + idx] = f16::from_f32(0.08);
            }
        }
        let pre = DecoderBlockWeights {
            spec: pre_spec,
            act_alpha_f32: f32_buf(&ctx, 4, 1.0),
            act_inv_beta_f32: f32_buf(&ctx, 4, 0.5),
            conv1_weight_f16: ctx.buffer_from_slice(&conv1_w).expect("c1"),
            conv1_bias_f32: f32_buf(&ctx, 16, 0.0),
            tconv_weight_f16: ctx.buffer_from_slice(&tconv_w).expect("tc"),
            tconv_bias_f32: f32_buf(&ctx, 16, 0.0),
            proj_weight_f16: ctx.buffer_from_slice(&proj_w).expect("pj"),
            proj_bias_f32: f32_buf(&ctx, 16, 0.0),
        };
        let stream = vec![
            mini_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 8,
                    in_freq: 4,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
                20,
            ),
            mini_block(
                &ctx,
                DecoderBlockSpec {
                    c_in: 8,
                    c_out: 4,
                    in_freq: 8,
                    stride_t: 2,
                    stride_f: 2,
                    k_t: 4,
                    k_f: 4,
                    pad_t: 1,
                    pad_f: 1,
                },
                30,
            ),
        ];
        let dec = SpecDecoder::from_parts(
            Arc::clone(&ctx),
            bn,
            pre,
            stream,
            f16_buf(&ctx, 2 * 9 * 4, 40, 0.1),
            f32_buf(&ctx, 2, 0.0),
            3,
            32,
            8,
            8,
            2,
        )
        .expect("asym dec");

        let latents = smooth_latents(6, 8);
        let pcm = dec.decode_latents(&latents, 6).expect("decode");
        let peak_l = pcm.left.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let peak_r = pcm.right.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            peak_l > 1e-4,
            "expected active left channel: peak_l={peak_l}"
        );
        assert!(
            peak_r < 1e-6,
            "right channel must remain isolated/silent: peak_r={peak_r}"
        );
    }

    #[test]
    fn decoder_metal_input_latent_perturbation_sensitivity() {
        let dec = build_mini_decoder(shared_ctx(), 8, 12, 0);
        let lat_a = smooth_latents(8, 8);
        let mut lat_b = lat_a.clone();
        for c in 0..8 {
            lat_b[3 * 8 + c] += 1.5;
        }
        let pa = dec.decode_latents(&lat_a, 8).expect("pa");
        let pb = dec.decode_latents(&lat_b, 8).expect("pb");
        let diff_l: Vec<f32> = pa.left.iter().zip(&pb.left).map(|(&a, &b)| a - b).collect();
        assert!(
            rms(&diff_l) > 1e-5,
            "latent perturbation must produce measurable PCM change"
        );
    }

    #[test]
    fn decoder_metal_decoder_to_mastering_to_wav_end_to_end() {
        let dec = build_mini_decoder(shared_ctx(), 8, 8, 2);
        let latents = smooth_latents(12, 8);
        let pcm = dec.decode_latents(&latents, 12).expect("decode");
        let (ml, mr) = master_stereo_pcm(&pcm.left, &pcm.right);
        assert_eq!(ml.len(), 12 * 32);
        assert!(
            ml.iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        assert!(
            mr.iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );

        let mut wav = Vec::new();
        write_wav_24bit_stereo(&mut wav, &ml, &mr).expect("wav");
        assert_eq!(wav.len(), 44 + 12 * 32 * 6);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn decoder_metal_multi_chunk_overlap_sweep_consistency() {
        let ctx = shared_ctx();
        let dec_full = build_mini_decoder(Arc::clone(&ctx), 8, 32, 0);
        let dec_ov2 = build_mini_decoder(Arc::clone(&ctx), 8, 8, 2);
        let dec_ov4 = build_mini_decoder(ctx, 8, 8, 4);

        let frames = 16usize;
        let latents = smooth_latents(frames, 8);
        let full = dec_full.decode_latents(&latents, frames).expect("full");
        let ov2 = dec_ov2.decode_latents(&latents, frames).expect("ov2");
        let ov4 = dec_ov4.decode_latents(&latents, frames).expect("ov4");

        assert_eq!(ov2.left.len(), full.left.len());
        assert_eq!(ov4.left.len(), full.left.len());

        let err_ov2 = rms(&full
            .left
            .iter()
            .zip(&ov2.left)
            .map(|(&a, &b)| a - b)
            .collect::<Vec<_>>());
        let err_ov4 = rms(&full
            .left
            .iter()
            .zip(&ov4.left)
            .map(|(&a, &b)| a - b)
            .collect::<Vec<_>>());
        assert!(
            err_ov4 <= err_ov2 + 1e-4,
            "larger overlap should not worsen chunked error: err_ov2={err_ov2}, err_ov4={err_ov4}"
        );
    }

    #[test]
    fn decoder_metal_mid_stream_cancel_and_clean_recovery() {
        let dec = build_mini_decoder(shared_ctx(), 8, 4, 2);
        let latents = smooth_latents(10, 8);
        let baseline = dec.decode_latents(&latents, 10).expect("baseline");

        let mut seen = 0usize;
        let cancelled = dec.decode_latents_with_progress(&latents, 10, |p| {
            seen += 1;
            if p.chunk_index == 2 && p.channel == "L" {
                Err(DecoderError::Shape("mid-stream cancel".to_owned()))
            } else {
                Ok(())
            }
        });
        assert!(cancelled.is_err());
        assert!(seen >= 4);

        let recovered = dec.decode_latents(&latents, 10).expect("recovered");
        assert_eq!(recovered.left, baseline.left);
        assert_eq!(recovered.right, baseline.right);
    }

    #[test]
    fn decoder_metal_safetensors_shape_validation_matrix() {
        let ctx = shared_ctx();

        // 1) Wrong bottleneck shortcut shape rejected.
        let f_bad_sc = write_safetensors(&[
            (
                "bottleneck_block.conv1.weight",
                "F32",
                &[16, 8],
                vec![0u8; 16 * 8 * 4],
            ),
            (
                "bottleneck_block.conv2.weight",
                "F32",
                &[16, 16],
                vec![0u8; 16 * 16 * 4],
            ),
            (
                "bottleneck_block.shortcut.weight",
                "F32",
                &[16, 4],
                vec![0u8; 16 * 4 * 4],
            ),
        ]);
        let r1 = SafetensorsReader::open(f_bad_sc.path()).expect("r1");
        assert!(matches!(
            SpecDecoder::from_safetensors(Arc::clone(&ctx), &r1, 4096, 480, 128, 32),
            Err(DecoderError::Shape(_))
        ));

        // 2) Missing pre_split_block.act.alpha after valid bottleneck shapes rejected.
        let f_missing_pre = write_safetensors(&[
            ("bottleneck_block.act.alpha", "F32", &[8], vec![0u8; 8 * 4]),
            (
                "bottleneck_block.act.inverse_beta",
                "F32",
                &[8],
                vec![0u8; 8 * 4],
            ),
            (
                "bottleneck_block.conv1.weight",
                "F32",
                &[16, 8],
                vec![0u8; 16 * 8 * 4],
            ),
            (
                "bottleneck_block.conv1.bias",
                "F32",
                &[16],
                vec![0u8; 16 * 4],
            ),
            (
                "bottleneck_block.act2.alpha",
                "F32",
                &[16],
                vec![0u8; 16 * 4],
            ),
            (
                "bottleneck_block.act2.inverse_beta",
                "F32",
                &[16],
                vec![0u8; 16 * 4],
            ),
            (
                "bottleneck_block.conv2.weight",
                "F32",
                &[16, 16],
                vec![0u8; 16 * 16 * 4],
            ),
            (
                "bottleneck_block.conv2.bias",
                "F32",
                &[16],
                vec![0u8; 16 * 4],
            ),
            (
                "bottleneck_block.shortcut.weight",
                "F32",
                &[16, 8],
                vec![0u8; 16 * 8 * 4],
            ),
            (
                "bottleneck_block.shortcut.bias",
                "F32",
                &[16],
                vec![0u8; 16 * 4],
            ),
        ]);
        let r2 = SafetensorsReader::open(f_missing_pre.path()).expect("r2");
        assert!(matches!(
            SpecDecoder::from_safetensors(ctx, &r2, 4096, 480, 128, 32),
            Err(DecoderError::Shape(_))
        ));
    }
}
