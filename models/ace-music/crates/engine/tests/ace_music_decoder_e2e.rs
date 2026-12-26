//! Orthogonal end-to-end test suite for `ace-music-decoder` (`clade:VP-50`, Domain D34).
//!
//! Covers `EAR_VAE2_STREAM_SPECS` upsampling geometry, overlapping chunk partitioning,
//! `CenteredIstft` linearity/window/energy/2048-vs-2049 equivalence, BS.1770 `-16 LUFS` loudness
//! K-weighting/scaling/short-signal padding, 4x oversampled soft clipping symmetry & true-peak
//! ceiling, 24-bit stereo WAV sample quantization & I/O error guards, and (`macOS` Metal)
//! synthetic `SpecDecoder` multi-chunk progress, cancellation, and safetensors validation.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::io::{self, Write};

use realfft::{RealFftPlanner, num_complex::Complex32};
use tensa_ace_music::{
    core::{SAMPLE_RATE, SAMPLES_PER_FRAME},
    decoder::{
        CenteredIstft, DecoderError, EAR_FFT_SIZE, EAR_HOP_SIZE, EAR_VAE2_STREAM_SPECS,
        TARGET_LUFS, compute_decoder_chunks, integrated_loudness_gain, integrated_loudness_lufs,
        master_stereo_pcm, soft_clip_channel_4x, write_wav_24bit_stereo,
    },
};

struct FailingWriter;

impl Write for FailingWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "injected write error",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn decode_i24_le(bytes: [u8; 3]) -> i32 {
    let raw = i32::from(bytes[0]) | (i32::from(bytes[1]) << 8) | (i32::from(bytes[2]) << 16);
    if (raw & 0x0080_0000) != 0 {
        raw | !0x00FF_FFFF
    } else {
        raw
    }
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

#[test]
fn decoder_e2e_ear_vae2_stream_specs_upsampling_geometry() {
    assert_eq!(EAR_VAE2_STREAM_SPECS.len(), 7);
    let mut freq = EAR_VAE2_STREAM_SPECS[0].in_freq;
    assert_eq!(freq, 8);
    let mut time_scale = 1usize;

    for (i, blk) in EAR_VAE2_STREAM_SPECS.iter().enumerate() {
        assert_eq!(blk.in_freq, freq, "freq discontinuity at block {i}");
        if i + 1 < EAR_VAE2_STREAM_SPECS.len() {
            assert_eq!(
                blk.c_out,
                EAR_VAE2_STREAM_SPECS[i + 1].c_in,
                "channel discontinuity at block {i}"
            );
        }
        freq *= blk.stride_f;
        time_scale *= blk.stride_t;
    }

    assert_eq!(freq, EAR_FFT_SIZE / 2);
    assert_eq!(time_scale, 4);
    assert_eq!(time_scale * EAR_HOP_SIZE, SAMPLES_PER_FRAME);
    assert_eq!(EAR_VAE2_STREAM_SPECS[6].c_out, 128);
}

#[test]
fn decoder_e2e_chunk_partition_overlap_symmetry_and_margins() {
    // Single-chunk shortcut when total <= chunk_frames.
    let single = compute_decoder_chunks(128, 128, 32).expect("single");
    assert_eq!(single.len(), 1);
    assert_eq!((single[0].start, single[0].end), (0, 128));
    assert_eq!(
        (single[0].keep_local_start, single[0].keep_local_end),
        (0, 128)
    );

    // Zero overlap produces exact disjoint tiles.
    let disjoint = compute_decoder_chunks(250, 100, 0).expect("disjoint");
    assert_eq!(disjoint.len(), 3);
    assert_eq!(
        disjoint
            .iter()
            .map(|c| (c.start + c.keep_local_start, c.start + c.keep_local_end))
            .collect::<Vec<_>>(),
        vec![(0, 100), (100, 200), (200, 250)]
    );

    // Odd overlap still partitions [0..total) contiguously without gaps or double coverage.
    for total in [17usize, 33, 99, 257] {
        let chunks = compute_decoder_chunks(total, 16, 5).expect("odd overlap");
        let mut cursor = 0usize;
        for ch in &chunks {
            assert_eq!(ch.start + ch.keep_local_start, cursor);
            cursor = ch.start + ch.keep_local_end;
        }
        assert_eq!(cursor, total);
    }
}

#[test]
fn decoder_e2e_istft_valid_config_boundaries_and_dc_nyquist_imag_cleanup() {
    // Minimum valid fft_size=16 with hop=1 and hop=16.
    let i_min = CenteredIstft::new(16, 1).expect("min hop");
    assert_eq!(i_min.hop_size(), 1);
    let i_max = CenteredIstft::new(16, 16).expect("max hop");
    assert_eq!(i_max.hop_size(), 16);

    // Non-zero imaginary values injected on DC (bin 0) and Nyquist (bin N/2) must be sanitized
    // internally so `realfft` succeeds cleanly and outputs finite PCM.
    let bins = 9usize; // 16/2 + 1
    let mut spec = vec![0.0f32; 4 * bins * 2];
    for f in 0..4 {
        spec[f * bins * 2] = 1.0; // DC re
        spec[f * bins * 2 + 1] = 999.0; // DC im (invalid for realfft if not zeroed)
        spec[f * bins * 2 + (bins - 1) * 2] = -0.5; // Nyq re
        spec[f * bins * 2 + (bins - 1) * 2 + 1] = -999.0; // Nyq im
    }
    let pcm = i_min.inverse(&spec, 4, bins).expect("sanitized dc/nyq");
    assert_eq!(pcm.len(), 4);
    assert!(pcm.iter().all(|s| s.is_finite()));
}

#[test]
fn decoder_e2e_istft_linearity_and_scaling_invariance() {
    let istft = CenteredIstft::new(512, 128).expect("istft");
    let frames = 12usize;
    let bins = 257usize;
    let spec_a: Vec<f32> = (0..frames * bins * 2)
        .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let spec_b: Vec<f32> = (0..frames * bins * 2)
        .map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.08)
        .collect();
    let (alpha, beta) = (1.75f32, -0.6f32);
    let spec_comb: Vec<f32> = spec_a
        .iter()
        .zip(spec_b.iter())
        .map(|(&a, &b)| alpha * a + beta * b)
        .collect();

    let ya = istft.inverse(&spec_a, frames, bins).expect("ya");
    let yb = istft.inverse(&spec_b, frames, bins).expect("yb");
    let yc = istft.inverse(&spec_comb, frames, bins).expect("yc");

    for i in 0..yc.len() {
        let want = alpha * ya[i] + beta * yb[i];
        assert!(
            (yc[i] - want).abs() < 1e-5,
            "linearity drift at {i}: {} vs {want}",
            yc[i]
        );
    }
}

#[test]
fn decoder_e2e_istft_2048_vs_2049_zero_nyquist_equivalence() {
    let istft = CenteredIstft::new(EAR_FFT_SIZE, EAR_HOP_SIZE).expect("istft");
    let frames = 6usize;
    let half_bins = EAR_FFT_SIZE / 2;
    let full_bins = half_bins + 1;

    let mut spec_half = vec![0.0f32; frames * half_bins * 2];
    let mut spec_full = vec![0.0f32; frames * full_bins * 2];
    for f in 0..frames {
        for b in 1..half_bins {
            let re = (((f * 13 + b * 3) % 17) as f32 - 8.0) * 0.05;
            let im = (((f * 5 + b * 7) % 13) as f32 - 6.0) * 0.05;
            spec_half[(f * half_bins + b) * 2] = re;
            spec_half[(f * half_bins + b) * 2 + 1] = im;
            spec_full[(f * full_bins + b) * 2] = re;
            spec_full[(f * full_bins + b) * 2 + 1] = im;
        }
    }

    let pcm_half = istft.inverse(&spec_half, frames, half_bins).expect("half");
    let pcm_full = istft.inverse(&spec_full, frames, full_bins).expect("full");
    assert_eq!(pcm_half.len(), pcm_full.len());
    for (a, b) in pcm_half.iter().zip(pcm_full.iter()) {
        assert!((a - b).abs() < 1e-7, "2048 vs 2049 drift: {a} vs {b}");
    }
}

#[test]
fn decoder_e2e_istft_window_energy_and_single_tone_frequency_accuracy() {
    let fft_size = 512usize;
    let hop_size = 128usize;
    let istft = CenteredIstft::new(fft_size, hop_size).expect("istft");
    let frames = 40usize;
    let n_samples = frames * hop_size;
    let freq_hz = 750.0f64;
    let sr = 48_000.0f64;
    let signal: Vec<f32> = (0..n_samples)
        .map(|i| (0.5 * (2.0 * std::f64::consts::PI * freq_hz * (i as f64) / sr).sin()) as f32)
        .collect();

    let spec = forward_centered_stft(&signal, fft_size, hop_size);
    let recon = istft
        .inverse(&spec, frames, fft_size / 2 + 1)
        .expect("recon");

    // Verify interior RMS energy preservation (Parseval) and exact zero-crossing rate.
    let interior_orig = &signal[fft_size..n_samples - fft_size];
    let interior_rec = &recon[fft_size..n_samples - fft_size];
    let energy_orig: f64 = interior_orig.iter().map(|&x| f64::from(x).powi(2)).sum();
    let energy_rec: f64 = interior_rec.iter().map(|&x| f64::from(x).powi(2)).sum();
    assert!(
        (energy_rec - energy_orig).abs() / energy_orig < 1e-5,
        "energy mismatch: orig={energy_orig}, rec={energy_rec}"
    );

    let crossings = interior_rec
        .windows(2)
        .filter(|w| w[0] <= 0.0 && w[1] > 0.0)
        .count();
    let expected_cycles = (interior_rec.len() as f64) * freq_hz / sr;
    assert!(
        ((crossings as f64) - expected_cycles).abs() <= 1.0,
        "crossings={crossings}, expected={expected_cycles}"
    );
}

#[test]
fn decoder_e2e_loudness_short_signal_padding_and_mismatch_len() {
    assert!(integrated_loudness_lufs(&[], &[]).is_none());
    assert_eq!(integrated_loudness_gain(&[], &[]), 1.0);
    assert_eq!(
        integrated_loudness_gain(&vec![0.0; 24_000], &vec![0.0; 24_000]),
        1.0
    );

    // Signal shorter than one 400ms BS.1770 block (4 * 4800 = 19,200 samples) still produces
    // finite loudness via zero-padding.
    let short: Vec<f32> = (0..4_800)
        .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let lufs_short = integrated_loudness_lufs(&short, &short).expect("short lufs");
    assert!(lufs_short.is_finite() && lufs_short > -40.0 && lufs_short < 0.0);

    // Mismatched left/right lengths use min(left.len(), right.len()) safely.
    let long = vec![0.1f32; 24_000];
    let lufs_mis = integrated_loudness_lufs(&short, &long).expect("mismatched len");
    assert!(lufs_mis.is_finite());
}

#[test]
fn decoder_e2e_loudness_scale_decibel_linearity() {
    let n = 48_000usize;
    let base: Vec<f32> = (0..n)
        .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let doubled: Vec<f32> = base.iter().map(|&s| s * 2.0).collect();
    let halved: Vec<f32> = base.iter().map(|&s| s * 0.5).collect();

    let l_base = integrated_loudness_lufs(&base, &base).expect("base");
    let l_2x = integrated_loudness_lufs(&doubled, &doubled).expect("2x");
    let l_half = integrated_loudness_lufs(&halved, &halved).expect("half");

    let db_2x = 20.0 * 2.0f64.log10(); // +6.0205999...
    assert!((l_2x - l_base - db_2x).abs() < 1e-4);
    assert!((l_base - l_half - db_2x).abs() < 1e-4);
}

#[test]
fn decoder_e2e_loudness_bs1770_k_weighting_frequency_response() {
    // BS.1770 K-weighting has a high-pass rolloff below ~60 Hz and a +4 dB high-shelf above ~1.5
    // kHz; therefore at identical RMS amplitude, 3 kHz MUST measure louder than 1 kHz, which MUST
    // measure much louder than 30 Hz.
    let make_sine = |hz: f32| -> Vec<f32> {
        (0..48_000)
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * hz * (i as f32) / 48_000.0).sin())
            .collect()
    };
    let s30 = make_sine(30.0);
    let s1k = make_sine(1_000.0);
    let s3k = make_sine(3_000.0);

    let l30 = integrated_loudness_lufs(&s30, &s30).expect("30Hz");
    let l1k = integrated_loudness_lufs(&s1k, &s1k).expect("1kHz");
    let l3k = integrated_loudness_lufs(&s3k, &s3k).expect("3kHz");
    assert!(l30 < l1k - 2.0, "expected 30Hz < 1kHz: {l30} vs {l1k}");
    assert!(l3k > l1k + 2.0, "expected 3kHz > 1kHz: {l3k} vs {l1k}");

    // Relative gate (-10 LU): appending 1s of -26 dB quieter tone excludes all pure-quiet blocks;
    // only the 3 overlapping 400ms boundary transition windows pull loudness down by ~0.7 dB
    // instead of the ~3.0 dB drop that an ungated RMS average would produce.
    let mut gated = s1k.clone();
    gated.extend(s1k.iter().map(|&v| v * 0.05));
    let l_gated = integrated_loudness_lufs(&gated, &gated).expect("gated");
    assert!(
        (l_gated - l1k).abs() < 0.9,
        "relative gate failed: {l_gated} vs {l1k}"
    );
}

#[test]
fn decoder_e2e_soft_clip_odd_symmetry_unity_small_signal_and_true_peak_ceiling() {
    let n = 2_048usize;
    let sig: Vec<f32> = (0..n)
        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let neg_sig: Vec<f32> = sig.iter().map(|&v| -v).collect();

    // Odd symmetry: f(-x) == -f(x).
    let pos_out = soft_clip_channel_4x(&sig, 5.0);
    let neg_out = soft_clip_channel_4x(&neg_sig, 5.0);
    for (a, b) in pos_out.iter().zip(neg_out.iter()) {
        assert!((a + b).abs() < 1e-6, "odd symmetry failed: {a} vs {b}");
    }

    // Small signal below knee passes through linearly in interior (excluding FIR edge transients).
    let linear_out = soft_clip_channel_4x(&sig, 1.0);
    let max_err = sig[128..n - 128]
        .iter()
        .zip(linear_out[128..n - 128].iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 2e-3,
        "small-signal passband distortion: {max_err}"
    );

    // Extreme +24 dB square wave strictly clamped to [-1.0, 1.0].
    let square: Vec<f32> = (0..512)
        .map(|i| if (i / 16) % 2 == 0 { 16.0 } else { -16.0 })
        .collect();
    let limited = soft_clip_channel_4x(&square, 1.0);
    assert!(
        limited
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
    );
}

#[test]
fn decoder_e2e_master_stereo_pcm_preserves_stereo_channel_balance() {
    let n = 48_000usize;
    let left: Vec<f32> = (0..n)
        .map(|i| 0.04 * (2.0 * std::f32::consts::PI * 1000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let right: Vec<f32> = left.iter().map(|&s| s * 0.5).collect();

    let (ml, mr) = master_stereo_pcm(&left, &right);
    let lufs = integrated_loudness_lufs(&ml, &mr).expect("lufs");
    assert!((lufs - TARGET_LUFS).abs() < 0.25, "got {lufs} LUFS");

    // Shared stereo gain preserves exact 2:1 L/R energy ratio in interior.
    let el: f64 = ml[256..n - 256].iter().map(|&x| f64::from(x).powi(2)).sum();
    let er: f64 = mr[256..n - 256].iter().map(|&x| f64::from(x).powi(2)).sum();
    assert!(
        ((el / er) - 4.0).abs() < 1e-2,
        "stereo balance drifted: L/R energy ratio = {}",
        el / er
    );
}

#[test]
fn decoder_e2e_wav_24bit_sample_quantization_extrema_and_sign_extension() {
    let left = [-1.0f32, -0.5, 0.0, 0.5, 1.0, -2.5, 2.5];
    let right = [1.0f32, 0.25, 0.0, -0.25, -1.0, 3.0, -3.0];
    let mut wav = Vec::new();
    write_wav_24bit_stereo(&mut wav, &left, &right).expect("write wav");
    assert_eq!(wav.len(), 44 + left.len() * 6);

    let payload = &wav[44..];
    let decoded_l: Vec<i32> = (0..left.len())
        .map(|i| decode_i24_le([payload[i * 6], payload[i * 6 + 1], payload[i * 6 + 2]]))
        .collect();
    let decoded_r: Vec<i32> = (0..right.len())
        .map(|i| decode_i24_le([payload[i * 6 + 3], payload[i * 6 + 4], payload[i * 6 + 5]]))
        .collect();

    assert_eq!(decoded_l[0], -8_388_608);
    assert_eq!(decoded_l[1], -4_194_304);
    assert_eq!(decoded_l[2], 0);
    assert_eq!(decoded_l[3], 4_194_304);
    assert_eq!(decoded_l[4], 8_388_607); // Clamped max signed 24-bit int
    assert_eq!(decoded_l[5], -8_388_608); // Clamped from -2.5
    assert_eq!(decoded_l[6], 8_388_607); // Clamped from +2.5

    assert_eq!(decoded_r[0], 8_388_607);
    assert_eq!(decoded_r[1], 2_097_152);
    assert_eq!(decoded_r[2], 0);
    assert_eq!(decoded_r[3], -2_097_152);
    assert_eq!(decoded_r[4], -8_388_608);
}

#[test]
fn decoder_e2e_wav_24bit_zero_frames_and_mono_identical_channels() {
    // 0 frames produces exact 44-byte valid RIFF/WAVE header.
    let mut empty_wav = Vec::new();
    write_wav_24bit_stereo(&mut empty_wav, &[], &[]).expect("empty wav");
    assert_eq!(empty_wav.len(), 44);
    assert_eq!(
        u32::from_le_bytes([empty_wav[4], empty_wav[5], empty_wav[6], empty_wav[7]]),
        36
    );
    assert_eq!(
        u32::from_le_bytes([empty_wav[28], empty_wav[29], empty_wav[30], empty_wav[31]]),
        SAMPLE_RATE * 6
    );
    assert_eq!(
        u32::from_le_bytes([empty_wav[40], empty_wav[41], empty_wav[42], empty_wav[43]]),
        0
    );

    // Mono signal duplicated to L and R produces identical 3-byte triplets per frame.
    let mono = [0.123f32, -0.456, 0.789, -0.012];
    let mut mono_wav = Vec::new();
    write_wav_24bit_stereo(&mut mono_wav, &mono, &mono).expect("mono wav");
    for f in 0..mono.len() {
        let base = 44 + f * 6;
        assert_eq!(&mono_wav[base..base + 3], &mono_wav[base + 3..base + 6]);
    }
}

#[test]
fn decoder_e2e_wav_24bit_io_error_propagation() {
    let mut sink = FailingWriter;
    let err = write_wav_24bit_stereo(&mut sink, &[0.0, 0.1], &[0.0, -0.1]);
    assert!(matches!(err, Err(DecoderError::Io(_))));
}

#[test]
fn decoder_e2e_decoder_error_display_and_conversions() {
    let e_shape = DecoderError::Shape("bad dims".to_owned());
    assert!(e_shape.to_string().contains("bad dims"));
    let e_istft = DecoderError::Istft("fft fail".to_owned());
    assert!(e_istft.to_string().contains("fft fail"));
    let e_backend = DecoderError::from(tensa_core::BackendError::NoDevice);
    assert!(matches!(e_backend, DecoderError::Metal(_)));
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{io::Write as _, sync::Arc};

    use half::f16;
    use tempfile::NamedTempFile;
    use tensa_ace_music::{
        decoder::{
            Bottleneck1dWeights, DecoderBlockSpec, DecoderBlockWeights, DecoderError,
            DecoderProgress, SpecDecoder,
        },
        metal_runtime::{MetalBuffer, MetalContext, SafetensorsReader},
    };

    fn f32_buf(ctx: &MetalContext, n: usize, val: f32) -> MetalBuffer {
        ctx.buffer_from_slice(&vec![val; n]).expect("f32 buf")
    }

    fn f16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
        let v: Vec<f16> = (0..n)
            .map(|i| f16::from_f32((((i + salt * 3) % 11) as f32 - 5.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).expect("f16 buf")
    }

    fn mini_block(ctx: &MetalContext, spec: DecoderBlockSpec, salt: usize) -> DecoderBlockWeights {
        DecoderBlockWeights {
            spec,
            act_alpha_f32: f32_buf(ctx, spec.in_freq, 1.0),
            act_inv_beta_f32: f32_buf(ctx, spec.in_freq, 0.5),
            conv1_weight_f16: f16_buf(ctx, spec.c_out * 9 * spec.c_in, salt + 1, 0.02),
            conv1_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
            tconv_weight_f16: f16_buf(
                ctx,
                spec.c_out * spec.k_t * spec.k_f * spec.c_out,
                salt + 2,
                0.02,
            ),
            tconv_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
            proj_weight_f16: f16_buf(ctx, spec.c_out * spec.c_in, salt + 3, 0.02),
            proj_bias_f32: f32_buf(ctx, spec.c_out, 0.0),
        }
    }

    fn build_mini_decoder(
        ctx: Arc<MetalContext>,
        bn_out: usize,
        chunk_frames: usize,
        chunk_overlap: usize,
    ) -> SpecDecoder {
        let bn = Bottleneck1dWeights {
            act1_alpha: f32_buf(&ctx, 8, 1.0),
            act1_inv_beta: f32_buf(&ctx, 8, 0.5),
            conv1_weight: f32_buf(&ctx, bn_out * 8, 0.02),
            conv1_bias: f32_buf(&ctx, bn_out, 0.0),
            act2_alpha: f32_buf(&ctx, bn_out, 1.0),
            act2_inv_beta: f32_buf(&ctx, bn_out, 0.5),
            conv2_weight: f32_buf(&ctx, bn_out * bn_out, 0.01),
            conv2_bias: f32_buf(&ctx, bn_out, 0.0),
            shortcut_weight: f32_buf(&ctx, bn_out * 8, 0.02),
            shortcut_bias: f32_buf(&ctx, bn_out, 0.0),
            in_channels: 8,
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
        let out_w = f16_buf(&ctx, 2 * 9 * 4, 40, 0.05);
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
    fn decoder_e2e_metal_spec_decoder_zero_frames_and_shape_mismatch() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let dec = build_mini_decoder(Arc::clone(&ctx), 32, 4, 2);

        // Zero frames yields empty stereo PCM.
        let empty = dec.decode_latents(&[], 0).expect("empty");
        assert!(empty.left.is_empty() && empty.right.is_empty());

        // Mismatched latent length rejected cleanly.
        assert!(matches!(
            dec.decode_latents(&[0.0; 10], 2),
            Err(DecoderError::Shape(_))
        ));

        // Bottleneck out_channels mismatch (`24 != pre_split.c_in(8) * in_freq(4) = 32`) rejected.
        let bad_bn = build_mini_decoder(ctx, 24, 4, 2);
        assert!(matches!(
            bad_bn.decode_latents(&[0.0; 16], 2),
            Err(DecoderError::Shape(_))
        ));
    }

    #[test]
    fn decoder_e2e_metal_spec_decoder_multi_chunk_determinism_and_progress() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        // chunk_frames=4, overlap=2, hop=2 => 8 frames requires 3 overlapping chunks!
        let dec = build_mini_decoder(ctx, 32, 4, 2);
        let frames = 8usize;
        let latents: Vec<f32> = (0..frames * 8)
            .map(|i| (((i * 5) % 13) as f32 - 6.0) * 0.15)
            .collect();

        let mut events: Vec<DecoderProgress> = Vec::new();
        let pcm1 = dec
            .decode_latents_with_progress(&latents, frames, |ev| {
                events.push(ev);
                Ok(())
            })
            .expect("decode 1");
        let pcm2 = dec.decode_latents(&latents, frames).expect("decode 2");

        assert_eq!(pcm1.left.len(), frames * 32);
        assert_eq!(pcm1.right.len(), frames * 32);
        assert!(pcm1.left.iter().all(|v| v.is_finite()));
        assert!(pcm1.right.iter().all(|v| v.is_finite()));
        assert_eq!(pcm1.left, pcm2.left);
        assert_eq!(pcm1.right, pcm2.right);

        // 3 chunks, each emits "pre", "L", "R" (3 callbacks per chunk = 9 callbacks).
        assert_eq!(events.len(), 9);
        assert!(events.iter().all(|e| e.total_chunks == 3));
        assert!(
            events
                .windows(2)
                .all(|w| w[0].completed_units < w[1].completed_units)
        );
        let labels: Vec<&str> = events.iter().map(|e| e.channel).collect();
        assert_eq!(
            labels,
            vec!["pre", "L", "R", "pre", "L", "R", "pre", "L", "R"]
        );
    }

    #[test]
    fn decoder_e2e_metal_spec_decoder_progress_cooperative_cancellation() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let dec = build_mini_decoder(ctx, 32, 4, 2);
        let latents = vec![0.1f32; 8 * 8];
        let mut seen = 0usize;
        let err = dec.decode_latents_with_progress(&latents, 8, |_| {
            seen += 1;
            Err(DecoderError::Shape("cancelled".to_owned()))
        });
        assert!(err.is_err());
        assert_eq!(seen, 1);
    }

    #[test]
    fn decoder_e2e_metal_spec_decoder_from_parts_invalid_istft_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let bn = Bottleneck1dWeights {
            act1_alpha: f32_buf(&ctx, 8, 1.0),
            act1_inv_beta: f32_buf(&ctx, 8, 0.5),
            conv1_weight: f32_buf(&ctx, 32 * 8, 0.02),
            conv1_bias: f32_buf(&ctx, 32, 0.0),
            act2_alpha: f32_buf(&ctx, 32, 1.0),
            act2_inv_beta: f32_buf(&ctx, 32, 0.5),
            conv2_weight: f32_buf(&ctx, 32 * 32, 0.01),
            conv2_bias: f32_buf(&ctx, 32, 0.0),
            shortcut_weight: f32_buf(&ctx, 32 * 8, 0.02),
            shortcut_bias: f32_buf(&ctx, 32, 0.0),
            in_channels: 8,
            out_channels: 32,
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
            1,
        );
        let res = SpecDecoder::from_parts(
            Arc::clone(&ctx),
            bn,
            pre,
            Vec::new(),
            f16_buf(&ctx, 2 * 9 * 8, 2, 0.02),
            f32_buf(&ctx, 2, 0.0),
            3,
            15, // invalid odd FFT size
            4,
            4,
            2,
        );
        assert!(matches!(res, Err(DecoderError::Shape(_))));
    }

    #[test]
    fn decoder_e2e_metal_spec_decoder_from_safetensors_missing_and_bad_shape_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));

        // 1) Missing bottleneck_block.conv1.weight rejected.
        let f_missing = write_safetensors(&[("dummy", "F32", &[4], vec![0u8; 16])]);
        let r1 = SafetensorsReader::open(f_missing.path()).expect("r1");
        assert!(matches!(
            SpecDecoder::from_safetensors(Arc::clone(&ctx), &r1, 4096, 480, 128, 32),
            Err(DecoderError::Shape(_))
        ));

        // 2) Wrong bottleneck_block.conv2.weight shape rejected.
        let f_bad_shape = write_safetensors(&[
            (
                "bottleneck_block.conv1.weight",
                "F32",
                &[16, 8],
                vec![0u8; 16 * 8 * 4],
            ),
            (
                "bottleneck_block.conv2.weight",
                "F32",
                &[8, 8],
                vec![0u8; 8 * 8 * 4],
            ),
        ]);
        let r2 = SafetensorsReader::open(f_bad_shape.path()).expect("r2");
        assert!(matches!(
            SpecDecoder::from_safetensors(ctx, &r2, 4096, 480, 128, 32),
            Err(DecoderError::Shape(_))
        ));
    }
}
