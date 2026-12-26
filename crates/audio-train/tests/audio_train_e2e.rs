//! Orthogonal End-to-End Integration Suite for `tensa-audio-train` (D10).
//!
//! Strictly deterministic, zero-network, `#![forbid(unsafe_code)]` E2E tests covering:
//! - Acoustic & prosody `verify` audit suite: clean harmonic speech-like signal passes gates, pure
//!   silence flagged, hard-clipped + metallic narrowband spike flagged, DC offset / low-SNR / empty
//!   / NaN / corrupt WAV handling, reference-vs-candidate prosody/ABX/UTMOS/CER gating, JSON
//!   serialization roundtrip, PCM16/F32/stereo WAV roundtrip
//! - Binary `.tcdat` V1/V2 dataset I/O, framing/batching, and malicious/truncated header rejection
//! - Spectral config validation, Hann window & Slaney Mel filterbank invariants
//! - GPU Multi-Resolution STFT + Log-Mel loss identity (`loss(x, x) ~ 0`), finite backward grads,
//!   and direct waveform gradient-descent convergence
//! - HiFi-GAN `CombinedDisc` MPD(5) + MRD(3) architecture, forward determinism, Hinge D-step
//!   optimization, LSGAN D+G adversarial & 37-layer feature-matching steps, `acc_beta` blending,
//!   and combined alternating D+G adversarial training loop
//! - Parameter store (`GpuParam`, `AdamWWorkspace`, `DeviceAdamWWorkspace`) & Safetensors
//!   checkpoint save/reload roundtrip
//! - `Utmos22` neural MOS scoring pipeline on synthetic deterministic checkpoint (finite bounded
//!   scores, exact determinism, short-input & malformed-checkpoint validation)
//! - Pure-Rust CPU (`realfft`) vs Apple Metal numerical parity on Mel extraction & Multi-Res STFT
//!   loss, plus FP32 vs FP16-acc discriminator parity (`#[cfg(target_os = "macos")]`).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{f32::consts::PI, fs};

use tensa_audio_train::{
    MelConfig, MultiResSpecConfig, StftResConfig, hann_window, load_tcdat, make_mel_fb,
    verify::{
        AudioVerifyGates, ClipVerifyReport, DirVerifyReport, ProsodyAudit, SpectralAudit,
        load_wav_mono, normalized_cer, prosody_audit_16k, resample_to_16k, spectral_audit,
    },
    write_wav_24k, write_wav_mono,
};

// ================================================================================================
// Deterministic Synthetic Waveform Helpers
// ================================================================================================

fn synth_harmonic_voice_n(sr: u32, n: usize, f0_hz: f32, amp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    let mut phase = 0.0_f32;
    for i in 0..n {
        let t = i as f32 / sr as f32;
        // Subtle natural vibrato (+-3 Hz) and formant-weighted harmonics (1..=8)
        let f_inst = f0_hz + 3.0 * (2.0 * PI * 4.0 * t).sin();
        phase += 2.0 * PI * f_inst / sr as f32;
        let mut s = 0.0_f32;
        for h in 1..=8 {
            let w = 1.0 / (h as f32).powf(1.2);
            s += w * (h as f32 * phase).sin();
        }
        // Smooth speech-like amplitude envelope (no 80 Hz buzz)
        let env = 0.75 + 0.25 * (2.0 * PI * 3.0 * t).sin();
        out.push((s * env * amp).clamp(-0.95, 0.95));
    }
    out
}

fn synth_harmonic_voice(sr: u32, dur_s: f32, f0_hz: f32, amp: f32) -> Vec<f32> {
    let n = (sr as f32 * dur_s).round() as usize;
    synth_harmonic_voice_n(sr, n, f0_hz, amp)
}

fn synth_prng_noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
            u * amp
        })
        .collect()
}

// ================================================================================================
// 1. Acoustic & Prosody `verify` Audit Suite (Tests 1-7)
// ================================================================================================

#[test]
fn e2e_01_verify_clean_harmonic_signal_passes_spectral_and_prosody_gates() {
    let sr = 24_000u32;
    let wav = synth_harmonic_voice(sr, 1.5, 150.0, 0.20);
    let spec = spectral_audit(&wav, sr);
    assert!(spec.rms > 0.05 && spec.peak < 0.98);
    assert!(spec.cent_hz > 100.0 && spec.cent_hz < 4000.0);
    assert!(
        spec.df_sharp > 0.34,
        "harmonic voice must have sharp Mel spectrum: {}",
        spec.df_sharp
    );

    let wav16 = resample_to_16k(&wav, sr).unwrap();
    let pros = prosody_audit_16k(&wav16, Some(12));
    assert!(
        (pros.f0_med_hz - 150.0).abs() < 5.0,
        "expected F0 ~150 Hz, got {:.2}",
        pros.f0_med_hz
    );
    assert!(pros.inner_sil_ratio < 0.05);
    assert_eq!(pros.inner_pauses, 0);
    assert!(pros.speech_rate_cps.is_some());

    let clip = ClipVerifyReport {
        name: "clean_harmonic".to_owned(),
        spectral: spec,
        prosody: pros,
        utmos: Some(4.1),
        speaker_sim: Some(0.85),
        impostor_sim: Some(0.20),
        abx_margin: Some(0.65),
        gold_dur_ratio: Some(1.0),
        asr_text: Some("hello world".to_owned()),
        asr_cer: Some(0.0),
    };
    let gates = AudioVerifyGates {
        ref_f0_med_hz: Some(150.0),
        spike_db_mean_max: 25.0, // pure 8-harmonic comb has sharp harmonic peaks
        ..AudioVerifyGates::default()
    };
    let rep = DirVerifyReport::evaluate("clean_run", vec![clip], &gates);
    assert!(
        rep.passed && rep.failed_gates.is_empty(),
        "clean harmonic clip should pass gates, failed: {:?}",
        rep.failed_gates
    );
}

#[test]
fn e2e_02_verify_pure_silence_flagged_by_gates() {
    let sr = 24_000u32;
    let silence = vec![0.0_f32; sr as usize];
    let spec = spectral_audit(&silence, sr);
    assert_eq!(spec.rms, 0.0);
    assert_eq!(spec.peak, 0.0);
    assert_eq!(spec.df_sharp, 0.0);

    let wav16 = resample_to_16k(&silence, sr).unwrap();
    let pros = prosody_audit_16k(&wav16, Some(8));
    assert_eq!(pros.inner_sil_ratio, 1.0);
    assert_eq!(pros.f0_med_hz, 0.0);

    let clip = ClipVerifyReport {
        name: "pure_silence".to_owned(),
        spectral: spec,
        prosody: pros,
        utmos: None,
        speaker_sim: None,
        impostor_sim: None,
        abx_margin: None,
        gold_dur_ratio: None,
        asr_text: None,
        asr_cer: None,
    };
    let rep = DirVerifyReport::evaluate("silence_run", vec![clip], &AudioVerifyGates::default());
    assert!(!rep.passed, "pure silence must fail verification gates");
    assert!(rep.failed_gates.iter().any(|g| g.contains("InSil")));
    assert!(rep.failed_gates.iter().any(|g| g.contains("df_sharp")));
}

#[test]
fn e2e_03_verify_hard_clipped_and_metallic_buzz_flagged() {
    let sr = 24_000u32;
    let n = sr as usize;
    let noise = synth_prng_noise(n, 3003, 0.04);
    let mut clipped_buzz = Vec::with_capacity(n);
    for (i, &nz) in noise.iter().enumerate() {
        let t = i as f32 / sr as f32;
        // Hard-clipped high-amplitude low-freq square + strong 3200 Hz metallic whistle
        let loud = (3.5 * (2.0 * PI * 180.0 * t).sin()).clamp(-1.0, 1.0);
        let whistle = 0.25 * (2.0 * PI * 3200.0 * t).sin();
        clipped_buzz.push((loud * 0.8 + whistle + nz).clamp(-1.0, 1.0));
    }

    let spec = spectral_audit(&clipped_buzz, sr);
    assert!(
        spec.peak >= 0.99,
        "hard-clipped signal should hit peak ~1.0: {}",
        spec.peak
    );
    assert!(
        spec.max_spike_db > 12.0,
        "metallic narrowband whistle must trigger high max_spike_db: {}",
        spec.max_spike_db
    );

    let wav16 = resample_to_16k(&clipped_buzz, sr).unwrap();
    let pros = prosody_audit_16k(&wav16, None);
    let clip = ClipVerifyReport {
        name: "clipped_buzz".to_owned(),
        spectral: spec,
        prosody: pros,
        utmos: None,
        speaker_sim: None,
        impostor_sim: None,
        abx_margin: None,
        gold_dur_ratio: None,
        asr_text: None,
        asr_cer: None,
    };
    let rep = DirVerifyReport::evaluate("buzz_run", vec![clip], &AudioVerifyGates::default());
    assert!(
        !rep.passed,
        "clipped metallic signal must fail Spike_mean gate"
    );
    assert!(rep.failed_gates.iter().any(|g| g.contains("Spike_mean")));
}

#[test]
fn e2e_04_verify_dc_offset_low_snr_and_empty_or_corrupt_wav_handling() {
    let sr = 24_000u32;

    // 1. DC offset signal: RMS reflects offset, Welch PSD removes DC mean so centroid stays finite
    let dc_sig: Vec<f32> = synth_harmonic_voice(sr, 0.5, 160.0, 0.1)
        .into_iter()
        .map(|x| (x + 0.45).clamp(-1.0, 1.0))
        .collect();
    let dc_spec = spectral_audit(&dc_sig, sr);
    assert!(dc_spec.rms > 0.40 && dc_spec.cent_hz.is_finite());

    // 2. Low-SNR noise-dominated clip -> lower harmonic sharpness than harmonic voice & unvoiced F0
    let clean_spec = spectral_audit(&synth_harmonic_voice(sr, 1.0, 160.0, 0.2), sr);
    let low_snr = synth_prng_noise(sr as usize, 3004, 0.15);
    let low_spec = spectral_audit(&low_snr, sr);
    assert!(
        low_spec.df_sharp < clean_spec.df_sharp,
        "white noise df_sharp ({:.3}) should be lower than harmonic voice ({:.3})",
        low_spec.df_sharp,
        clean_spec.df_sharp
    );
    let low_pros = prosody_audit_16k(&resample_to_16k(&low_snr, sr).unwrap(), None);
    assert_eq!(
        low_pros.f0_med_hz, 0.0,
        "noise should not produce voiced F0"
    );

    // 3. Empty / ultra-short / sr=0 waveforms return graceful zero metrics without panicking
    let empty_spec = spectral_audit(&[], sr);
    assert_eq!(empty_spec.rms, 0.0);
    assert_eq!(empty_spec.dur_s, 0.0);
    let zero_sr_spec = spectral_audit(&low_snr, 0);
    assert_eq!(zero_sr_spec.dur_s, 0.0);
    let short_pros = prosody_audit_16k(&[0.1; 100], None);
    assert_eq!(short_pros.inner_sil_ratio, 1.0);

    // 4. NaN sample in waveform does not panic `spectral_audit` / `prosody_audit_16k`
    let mut nan_sig = vec![0.05_f32; 2048];
    nan_sig[500] = f32::NAN;
    let _ = spectral_audit(&nan_sig, sr);
    let _ = prosody_audit_16k(&nan_sig, None);

    // 5. Invalid sample rates & empty/corrupt WAV files return clean errors
    let dir = tempfile::tempdir().unwrap();
    assert!(write_wav_mono(&dir.path().join("z.wav"), &[0.0; 16], 0).is_err());
    assert!(resample_to_16k(&[0.0; 16], 0).is_err());
    let empty_wav = dir.path().join("empty.wav");
    fs::write(&empty_wav, b"").unwrap();
    assert!(load_wav_mono(&empty_wav).is_err());
    assert!(load_wav_mono(&dir.path().join("missing.wav")).is_err());
}

#[test]
fn e2e_05_verify_reference_vs_candidate_comparison_and_prosody_gates() {
    // Candidate with pitch register shift (210 Hz vs ref 140 Hz), 3 intra-sentence pauses,
    // high CER, low ABX margin, and low UTMOS -> every single violated gate reported cleanly!
    let sr = 16_000usize;
    let mut choppy = vec![0.0_f32; sr * 2];
    for (i, s) in choppy.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let in_gap =
            (0.30..=0.52).contains(&t) || (0.85..=1.07).contains(&t) || (1.40..=1.62).contains(&t);
        if !in_gap {
            // Wide roller-coaster pitch sweep between 120 Hz and 250 Hz
            let f = if t < 1.0 { 120.0 } else { 250.0 };
            *s = 0.25 * (2.0 * PI * f * t).sin();
        }
    }
    let pros = prosody_audit_16k(&choppy, Some(10));
    assert!(
        pros.inner_pauses >= 3,
        "expected >=3 pauses, got {}",
        pros.inner_pauses
    );
    assert!(
        pros.f0_iqr_hz > 50.0,
        "expected large F0 IQR, got {}",
        pros.f0_iqr_hz
    );

    let cer = normalized_cer("Hello world 今天天气很好", "Hello word 今天天气很差");
    assert!(cer > 0.10, "expected CER > 0.10, got {cer}");

    let clip = ClipVerifyReport {
        name: "bad_cand".to_owned(),
        spectral: spectral_audit(&choppy, 16_000),
        prosody: pros,
        utmos: Some(2.5),
        speaker_sim: Some(0.40),
        impostor_sim: Some(0.35),
        abx_margin: Some(0.05),
        gold_dur_ratio: Some(1.4),
        asr_text: Some("Hello word 今天天气很差".to_owned()),
        asr_cer: Some(cer),
    };
    let gates = AudioVerifyGates {
        ref_f0_med_hz: Some(140.0),
        ..AudioVerifyGates::default()
    };
    let rep = DirVerifyReport::evaluate("cand_vs_ref", vec![clip], &gates);
    assert!(!rep.passed);
    for expected_tag in [
        "UTMOS_mean",
        "UTMOS_min",
        "SpkSim_mean",
        "ABX_margin",
        "F0_IQR",
        "InSil",
        "Pauses",
        "ASR_CER_mean",
    ] {
        assert!(
            rep.failed_gates.iter().any(|g| g.contains(expected_tag)),
            "missing expected gate failure `{expected_tag}` in {:?}",
            rep.failed_gates
        );
    }
}

#[test]
fn e2e_06_verify_report_json_serialization_roundtrip() {
    let wav = synth_harmonic_voice(24_000, 0.5, 165.0, 0.2);
    let spec: SpectralAudit = spectral_audit(&wav, 24_000);
    let pros: ProsodyAudit = prosody_audit_16k(&resample_to_16k(&wav, 24_000).unwrap(), Some(6));
    let clip = ClipVerifyReport {
        name: "clip_01".to_owned(),
        spectral: spec,
        prosody: pros,
        utmos: Some(3.85),
        speaker_sim: Some(0.77),
        impostor_sim: Some(0.18),
        abx_margin: Some(0.59),
        gold_dur_ratio: Some(0.98),
        asr_text: Some("testing one two".to_owned()),
        asr_cer: Some(0.02),
    };
    let rep = DirVerifyReport::evaluate("json_test", vec![clip], &AudioVerifyGates::default());
    let json = serde_json::to_string_pretty(&rep).unwrap();
    let decoded: DirVerifyReport = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.label, "json_test");
    assert_eq!(decoded.clips.len(), 1);
    assert_eq!(decoded.passed, rep.passed);
    assert!((decoded.utmos_mean.unwrap() - 3.85).abs() < 1e-5);
    assert!((decoded.clips[0].spectral.rms - rep.clips[0].spectral.rms).abs() < 1e-6);
}

#[test]
fn e2e_07_verify_wav_pcm16_f32_and_stereo_downmix_roundtrip() {
    let dir = tempfile::tempdir().unwrap();

    // 1. 24 kHz PCM16 via `write_wav_24k`
    let p24 = dir.path().join("mono24.wav");
    let tone: Vec<f32> = (0..1200)
        .map(|i| 0.3 * (2.0 * PI * 220.0 * i as f32 / 24_000.0).sin())
        .collect();
    write_wav_24k(&p24, &tone).unwrap();
    let (loaded24, sr24) = load_wav_mono(&p24).unwrap();
    assert_eq!(sr24, 24_000);
    assert_eq!(loaded24.len(), 1200);

    // 2. 16 kHz mono via `write_wav_mono`
    let p16 = dir.path().join("mono16.wav");
    write_wav_mono(&p16, &tone[..800], 16_000).unwrap();
    let (loaded16, sr16) = load_wav_mono(&p16).unwrap();
    assert_eq!(sr16, 16_000);
    assert_eq!(loaded16.len(), 800);

    // 3. Stereo 32-bit float WAV downmixes to exact channel average
    let p_stereo = dir.path().join("stereo_f32.wav");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(&p_stereo, spec).unwrap();
    for i in 0..256 {
        let l = 0.4_f32;
        let r = if i % 2 == 0 { 0.2_f32 } else { -0.2_f32 };
        w.write_sample(l).unwrap();
        w.write_sample(r).unwrap();
    }
    w.finalize().unwrap();
    let (mono, sr_s) = load_wav_mono(&p_stereo).unwrap();
    assert_eq!(sr_s, 16_000);
    assert_eq!(mono.len(), 256);
    assert!((mono[0] - 0.3).abs() < 1e-5);
    assert!((mono[1] - 0.1).abs() < 1e-5);
}

// ================================================================================================
// 2. `.tcdat` Binary Dataset I/O & Framing (Test 8)
// ================================================================================================

#[test]
fn e2e_08_data_tcdat_v1_v2_roundtrip_framing_and_error_rejection() {
    let dir = tempfile::tempdir().unwrap();

    // Build a valid 2-example TCDAT002 archive with F0 and PCM16 waveforms
    let v2_path = dir.path().join("train_v2.tcdat");
    let mut buf = Vec::new();
    buf.extend_from_slice(b"TCDAT002");
    buf.extend_from_slice(&2u32.to_le_bytes()); // count = 2
    for rec in 0..2u32 {
        let ids = [10 + rec, 20 + rec, 30 + rec];
        let dur = [4u32, 6, 5];
        let f0 = [140.0_f32 + rec as f32 * 10.0, 145.0, 0.0, 150.0];
        let wav_len = 600usize; // 2 * HOP
        buf.extend_from_slice(&rec.to_le_bytes()); // domain
        buf.extend_from_slice(&(ids.len() as u32).to_le_bytes()); // p_len
        buf.extend_from_slice(&(f0.len() as u32).to_le_bytes()); // t_len
        buf.extend_from_slice(&(wav_len as u32).to_le_bytes()); // wav_len
        for &id in &ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &d in &dur {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        for &f in &f0 {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        for i in 0..wav_len {
            let s = (0.25 * (2.0 * PI * 200.0 * i as f32 / 24_000.0).sin() * 32767.0) as i16;
            buf.extend_from_slice(&s.to_le_bytes());
        }
    }
    fs::write(&v2_path, &buf).unwrap();
    let exs = load_tcdat(&v2_path).unwrap();
    assert_eq!(exs.len(), 2);
    assert_eq!(exs[0].domain, 0);
    assert_eq!(exs[1].domain, 1);
    assert_eq!(exs[0].ids, vec![10, 20, 30]);
    assert_eq!(exs[1].dur, vec![4, 6, 5]);
    assert_eq!(exs[1].f0.len(), 4);
    assert!((exs[1].f0[0] - 150.0).abs() < 1e-4);
    assert_eq!(exs[0].wav.len(), 600);

    // Fixed-length waveform framing & batching across loaded examples
    let crop_len = 300usize;
    let mut batched = Vec::with_capacity(exs.len() * crop_len);
    for ex in &exs {
        assert!(ex.wav.len() >= crop_len);
        batched.extend_from_slice(&ex.wav[..crop_len]);
    }
    assert_eq!(batched.len(), 2 * crop_len);

    // Build a valid TCDAT001 archive (no F0 field)
    let v1_path = dir.path().join("train_v1.tcdat");
    let mut b1 = Vec::new();
    b1.extend_from_slice(b"TCDAT001");
    b1.extend_from_slice(&1u32.to_le_bytes());
    b1.extend_from_slice(&0u32.to_le_bytes()); // domain
    b1.extend_from_slice(&2u32.to_le_bytes()); // p_len
    b1.extend_from_slice(&4u32.to_le_bytes()); // wav_len
    for v in [1u32, 2, 3, 4] {
        b1.extend_from_slice(&v.to_le_bytes());
    }
    for s in [0i16, 16384, -16384, 0] {
        b1.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&v1_path, &b1).unwrap();
    let exs1 = load_tcdat(&v1_path).unwrap();
    assert_eq!(exs1.len(), 1);
    assert!(exs1[0].f0.is_empty());
    assert_eq!(exs1[0].wav.len(), 4);

    // Invalid magic rejected
    let bad_magic = dir.path().join("bad_magic.tcdat");
    fs::write(&bad_magic, b"NOTTCDAT00000000").unwrap();
    assert!(load_tcdat(&bad_magic).is_err());
}

// ================================================================================================
// 3. Spectral Config, Hann Window & Slaney Mel Filterbank Invariants (Test 9)
// ================================================================================================

#[test]
fn e2e_09_spectral_configs_hann_window_and_mel_filterbank_invariants() {
    for cfg in [
        MelConfig::speech_16k(),
        MelConfig::speech_24k(),
        MelConfig::vocos_24k(),
        MelConfig::audio_44k(),
        MelConfig::audio_48k(),
    ] {
        assert!(cfg.validate().is_ok());
    }
    // Invalid MelConfig rejections
    let mut bad = MelConfig::speech_24k();
    bad.n_fft = 1000; // non-power-of-two
    assert!(bad.validate().is_err());
    bad = MelConfig::speech_24k();
    bad.hop = 0;
    assert!(bad.validate().is_err());
    bad = MelConfig::speech_24k();
    bad.min_val = 0.0;
    assert!(bad.validate().is_err());

    // Invalid MultiResSpecConfig rejections
    let bad_mres = MultiResSpecConfig {
        sample_rate: 24_000,
        fmin: 0.0,
        fmax: 12_000.0,
        resolutions: vec![StftResConfig {
            n_fft: 300,
            hop: 64,
            n_mels: 32,
        }],
    };
    assert!(bad_mres.validate().is_err());

    // Periodic Hann window properties
    let w = hann_window(512);
    assert_eq!(w.len(), 512);
    assert!(w[0].abs() < 1e-6);
    assert!((w[256] - 1.0).abs() < 1e-5);
    assert!(w.iter().all(|&v| (-1e-6..=1.0 + 1e-6).contains(&v)));

    // Slaney Mel filterbank: non-negative, every bin non-empty, monotonic peak frequencies
    let n_fft = 1024;
    let n_mel = 80;
    let n_freq = n_fft / 2 + 1;
    let fb = make_mel_fb(n_fft, n_mel, 24_000, 0.0, 12_000.0);
    assert_eq!(fb.len(), n_mel * n_freq);
    assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));
    let mut prev_peak = 0usize;
    for m in 0..n_mel {
        let row = &fb[m * n_freq..(m + 1) * n_freq];
        let (peak_idx, &peak_val) = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(peak_val > 0.0, "mel bin {m} is empty");
        assert!(
            peak_idx >= prev_peak,
            "mel bin peaks must be non-decreasing"
        );
        prev_peak = peak_idx;
    }
}

// ================================================================================================
// 4. Metal GPU Spectral Loss, HiFi-GAN MPD+MRD, Param Store, UTMOS22 & Parity (Tests 10-22)
// ================================================================================================

#[cfg(target_os = "macos")]
mod gpu_tests {
    use std::{collections::BTreeMap, sync::Arc};

    use realfft::RealFftPlanner;
    use safetensors::{Dtype, SafeTensors, tensor::TensorView};
    use tensa_audio_train::{
        AdamWWorkspace, CombinedDisc, DeviceAdamWWorkspace, GpuMelExtractor, GpuMultiResSpecLoss,
        GpuParam, MelConfig, MultiResSpecConfig, adamw_clip_step, hann_window, make_mel_fb,
        save_params_safetensors, utmos::Utmos22,
    };
    use tensa_core::{Backend, CommandList, DeviceBuffer};
    use tensa_ops::TrainBackend;

    use super::{synth_harmonic_voice, synth_harmonic_voice_n, synth_prng_noise};

    fn open_metal() -> Option<Arc<tensa_metal::MetalContext>> {
        tensa_metal::MetalContext::new().ok().map(Arc::new)
    }

    macro_rules! require_metal {
        () => {
            match open_metal() {
                Some(dev) => dev,
                None => return,
            }
        };
    }

    /// Independent pure-Rust CPU centered-STFT magnitude (`reflect` padding, matching GPU kernel).
    fn cpu_stft_mag(wav: &[f32], n_fft: usize, hop: usize) -> (usize, usize, Vec<f32>) {
        let pad = n_fft / 2;
        let len = wav.len();
        let mut padded = vec![0.0_f32; len + 2 * pad];
        for (i, dst) in padded.iter_mut().enumerate() {
            let idx = i as isize - pad as isize;
            let r = if idx < 0 {
                (-idx) as usize
            } else if (idx as usize) >= len {
                2 * len - 2 - idx as usize
            } else {
                idx as usize
            };
            *dst = wav[r.min(len - 1)];
        }
        let n_frames = (padded.len() - n_fft) / hop + 1;
        let n_freq = n_fft / 2 + 1;
        let win = hann_window(n_fft);
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut frame = vec![0.0_f32; n_fft];
        let mut spec = fft.make_output_vec();
        let mut mags = Vec::with_capacity(n_frames * n_freq);
        for t in 0..n_frames {
            let s = t * hop;
            for i in 0..n_fft {
                frame[i] = padded[s + i] * win[i];
            }
            fft.process(&mut frame, &mut spec).unwrap();
            for c in &spec {
                mags.push((c.re * c.re + c.im * c.im + 1e-7_f32).sqrt());
            }
        }
        (n_frames, n_freq, mags)
    }

    #[test]
    fn e2e_10_gpu_multires_stft_loss_zero_identity_and_grad_scaling() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();

        let wav_len = 4_096usize;
        let x = synth_harmonic_voice_n(24_000, wav_len, 180.0, 0.25);
        let y = synth_harmonic_voice_n(24_000, wav_len, 240.0, 0.22);
        let bx = dev.buffer_from_slice(&x).unwrap();
        let by = dev.buffer_from_slice(&y).unwrap();

        // Identity: loss(x, x) ~ 0 and backward gradients must be zero (no fast-math log ULP sign
        // jitter).
        let (id_loss, id_grad_buf) = spec_loss
            .loss_and_grad(dev.as_ref(), &audio, &bx, &bx, 1, wav_len, 1.0)
            .unwrap();
        let id_grad: Vec<f32> = id_grad_buf.to_vec().unwrap();
        assert!(
            id_loss < 1e-4,
            "expected zero identity STFT loss, got {id_loss}"
        );
        let max_id_grad = id_grad.iter().fold(0.0_f32, |m, &v| {
            assert!(v.is_finite(), "identity gradient must be finite");
            m.max(v.abs())
        });
        assert!(
            max_id_grad < 1e-4,
            "expected near-zero identity STFT gradient, got max_abs={max_id_grad}"
        );

        // Distinct waveforms: positive loss, finite non-zero grad, linear weight scaling
        let (l1, g1_buf) = spec_loss
            .loss_and_grad(dev.as_ref(), &audio, &bx, &by, 1, wav_len, 1.0)
            .unwrap();
        let (l2, g2_buf) = spec_loss
            .loss_and_grad(dev.as_ref(), &audio, &bx, &by, 1, wav_len, 2.5)
            .unwrap();
        assert!(l1.is_finite() && l1 > 0.1);
        assert!((l1 - l2).abs() < 1e-4, "raw reported loss is unweighted");
        let g1: Vec<f32> = g1_buf.to_vec().unwrap();
        let g2: Vec<f32> = g2_buf.to_vec().unwrap();
        assert!(g1.iter().all(|v| v.is_finite()));
        let max_g1 = g1.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(max_g1 > 1e-6, "expected non-zero STFT backward grad");
        for (&a, &b) in g1.iter().zip(&g2) {
            assert!((b - 2.5 * a).abs() < 1e-4 + 1e-2 * b.abs());
        }
    }

    #[test]
    fn e2e_11_gpu_multires_stft_waveform_gradient_descent_convergence() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();

        // Broadband harmonic + deterministic texture target keeps STFT/Mel bins well above
        // the log clamp floor so direct waveform gradient descent converges smoothly.
        let wav_len = 4_096usize;
        let harmonic = synth_harmonic_voice_n(24_000, wav_len, 220.0, 0.25);
        let tex_gt = synth_prng_noise(wav_len, 1101, 0.12);
        let tex_init = synth_prng_noise(wav_len, 1102, 0.18);
        let target: Vec<f32> = harmonic
            .iter()
            .zip(&tex_gt)
            .map(|(h, t)| (h + t).clamp(-0.95, 0.95))
            .collect();
        let mut pred: Vec<f32> = harmonic
            .iter()
            .zip(&tex_init)
            .map(|(h, t)| (0.5 * h + t).clamp(-0.95, 0.95))
            .collect();
        let b_gt = dev.buffer_from_slice(&target).unwrap();

        let mut l0 = 0.0_f32;
        let mut l_last = 0.0_f32;
        for step in 0..40 {
            let b_p = dev.buffer_from_slice(&pred).unwrap();
            let (loss, g_buf) = spec_loss
                .loss_and_grad(dev.as_ref(), &audio, &b_p, &b_gt, 1, wav_len, 1.0)
                .unwrap();
            assert!(loss.is_finite());
            if step == 0 {
                l0 = loss;
            }
            l_last = loss;
            let grad: Vec<f32> = g_buf.to_vec().unwrap();
            let gnorm = grad.iter().map(|&g| g * g).sum::<f32>().sqrt().max(1e-8);
            let step_mag = if step < 20 { 0.35_f32 } else { 0.15_f32 };
            let lr = step_mag / gnorm;
            for (p, &g) in pred.iter_mut().zip(&grad) {
                *p = (*p - lr * g).clamp(-0.99, 0.99);
            }
        }
        assert!(
            l_last < l0 * 0.55,
            "Multi-Res STFT direct waveform GD failed: {l0:.4} -> {l_last:.4}"
        );
    }

    #[test]
    fn e2e_12_gpu_mel_extractor_identity_and_batch_consistency() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let mel = GpuMelExtractor::with_config(dev.as_ref(), MelConfig::speech_24k()).unwrap();

        let wav_len = 2_400usize; // 8 * HOP
        let w0 = synth_prng_noise(wav_len, 1201, 0.25);
        let w1 = synth_prng_noise(wav_len, 1202, 0.22);
        let mut w_batch = Vec::with_capacity(2 * wav_len);
        w_batch.extend_from_slice(&w0);
        w_batch.extend_from_slice(&w1);

        let b0 = dev.buffer_from_slice(&w0).unwrap();
        let b1 = dev.buffer_from_slice(&w1).unwrap();
        let bb = dev.buffer_from_slice(&w_batch).unwrap();

        let m0 = mel
            .extract_host(dev.as_ref(), &audio, &b0, 1, wav_len)
            .unwrap();
        let m1 = mel
            .extract_host(dev.as_ref(), &audio, &b1, 1, wav_len)
            .unwrap();
        let mb = mel
            .extract_host(dev.as_ref(), &audio, &bb, 2, wav_len)
            .unwrap();
        assert_eq!(mb.len(), m0.len() + m1.len());
        for (&a, &b) in m0.iter().zip(&mb[..m0.len()]) {
            assert!((a - b).abs() < 1e-5);
        }
        for (&a, &b) in m1.iter().zip(&mb[m0.len()..]) {
            assert!((a - b).abs() < 1e-5);
        }

        // Mel L1 identity: loss(w0, w0) == 0
        let ws_p = mel.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_g = mel.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let dwav = dev.buffer_from_slice(&vec![0.0_f32; wav_len]).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            mel.encode_extract(&mut enc, &audio, b0.view(), &ws_p)
                .unwrap();
            mel.encode_extract(&mut enc, &audio, b0.view(), &ws_g)
                .unwrap();
            mel.encode_mel_l1_from_ws(&mut enc, &audio, &ws_p, &ws_g, dwav.view(), 1.0, 0.0)
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let id_l = ws_p.loss_buf.to_vec::<f32>().unwrap()[0];
        assert!(id_l.abs() < 1e-6, "Mel L1 identity must be 0, got {id_l}");
    }

    #[test]
    fn e2e_13_gpu_hifigan_combined_disc_architecture_and_forward_determinism() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let disc = CombinedDisc::new(dev.as_ref(), 8, 8, 1300).unwrap();
        assert_eq!(disc.num_heads(), 8, "3 MRD + 5 MPD = 8 heads");
        assert_eq!(disc.num_fm_layers(), 37, "3*4 + 5*5 = 37 FM layers");
        assert!(disc.num_params() > 10_000);

        let wav_len = 4_096usize;
        let real = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 1301, 0.2))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 1302, 0.2))
            .unwrap();
        let ws_r = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_f = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();

        let run_d = || {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_d_step(
                &mut enc,
                &audio,
                real.view(),
                fake.view(),
                &ws_r,
                &ws_f,
                true,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            ws_r.read_loss_d().unwrap()
        };
        let l1 = run_d();
        let l2 = run_d();
        assert!(l1.is_finite() && l1 > 0.0);
        assert!(
            (l1 - l2).abs() < 1e-5,
            "CombinedDisc forward must be deterministic: {l1} vs {l2}"
        );
    }

    #[test]
    fn e2e_14_gpu_combined_disc_hinge_d_step_optimization_converges() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let disc = CombinedDisc::new(dev.as_ref(), 8, 8, 1400).unwrap();
        let params = disc.params();
        let w0_before = params[0].read_w().unwrap();
        let opt_ws = DeviceAdamWWorkspace::new(dev.as_ref(), params.len()).unwrap();

        let wav_len = 4_096usize;
        let real = dev
            .buffer_from_slice(&synth_harmonic_voice_n(24_000, wav_len, 160.0, 0.3))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 1402, 0.25))
            .unwrap();
        let ws_r = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_f = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();

        let mut d0 = 0.0_f32;
        let mut d_last = 0.0_f32;
        for step in 1..=8_u64 {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_d_step(
                &mut enc,
                &audio,
                real.view(),
                fake.view(),
                &ws_r,
                &ws_f,
                true,
            )
            .unwrap();
            opt_ws
                .encode_step(
                    &mut enc, &audio, &params, step, 2e-3, 0.8, 0.99, 1e-8, 0.0, 10.0,
                )
                .unwrap();
            enc.commit_and_wait().unwrap();
            let ld = ws_r.read_loss_d().unwrap();
            let gn = opt_ws.read_last_grad_norm().unwrap();
            assert!(ld.is_finite() && gn.is_finite() && gn >= 0.0);
            if step == 1 {
                d0 = ld;
            }
            d_last = ld;
        }
        assert!(
            d_last < d0 * 0.75,
            "CombinedDisc Hinge D-step failed to separate real vs fake: {d0:.4} -> {d_last:.4}"
        );
        assert_ne!(params[0].read_w().unwrap(), w0_before);
    }

    #[test]
    fn e2e_15_gpu_combined_disc_lsgan_d_and_g_step_with_feature_matching() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let disc = CombinedDisc::new(dev.as_ref(), 8, 8, 1500).unwrap();

        let wav_len = 4_096usize;
        let real = dev
            .buffer_from_slice(&synth_harmonic_voice_n(24_000, wav_len, 180.0, 0.25))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 1502, 0.25))
            .unwrap();
        let dwav = dev.buffer_from_slice(&vec![0.0_f32; wav_len]).unwrap();
        let ws_r = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_f = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();

        // LSGAN D-step
        {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_d_step_lsgan(
                &mut enc,
                &audio,
                real.view(),
                fake.view(),
                &ws_r,
                &ws_f,
                true,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let ld = ws_r.read_loss_d().unwrap();
        assert!(ld.is_finite() && ld > 0.0);

        // LSGAN G-step on distinct fake -> positive adv + FM loss + non-zero finite d_wav
        {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_g_step_lsgan(
                &mut enc,
                &audio,
                real.view(),
                fake.view(),
                &ws_r,
                &ws_f,
                dwav.view(),
                1.0,
                2.0,
                0.0,
                true,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let (ladv, lfm) = ws_f.read_loss_g().unwrap();
        assert!(ladv.is_finite() && ladv > 0.0);
        assert!(lfm.is_finite() && lfm > 0.0);
        let grad: Vec<f32> = dwav.to_vec().unwrap();
        assert!(grad.iter().all(|v| v.is_finite()));
        assert!(grad.iter().any(|&v| v.abs() > 1e-6));

        // Feature-matching identity: when fake == real, loss_fm must be ~0!
        {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_g_step_lsgan(
                &mut enc,
                &audio,
                real.view(),
                real.view(),
                &ws_r,
                &ws_f,
                dwav.view(),
                1.0,
                2.0,
                0.0,
                true,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let (_, lfm_id) = ws_f.read_loss_g().unwrap();
        assert!(
            lfm_id.abs() < 1e-5,
            "FM identity loss must be 0, got {lfm_id}"
        );
    }

    #[test]
    fn e2e_16_gpu_combined_disc_adversarial_d_g_training_loop() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let disc = CombinedDisc::new(dev.as_ref(), 8, 8, 1600).unwrap();
        let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
        let d_params = disc.params();
        let opt_d = DeviceAdamWWorkspace::new(dev.as_ref(), d_params.len()).unwrap();

        let wav_len = 4_096usize;
        let real_vec: Vec<f32> = synth_harmonic_voice_n(24_000, wav_len, 170.0, 0.25)
            .into_iter()
            .zip(synth_prng_noise(wav_len, 1600, 0.08))
            .map(|(h, t)| (h + t).clamp(-0.95, 0.95))
            .collect();
        let mut fake_vec: Vec<f32> = real_vec
            .iter()
            .zip(synth_prng_noise(wav_len, 1601, 0.15))
            .map(|(r, n)| (r * 0.6 + n).clamp(-0.95, 0.95))
            .collect();
        let b_real = dev.buffer_from_slice(&real_vec).unwrap();
        let ws_r = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_f = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let sws = spec_loss.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let dwav_g = dev.buffer_from_slice(&vec![0.0_f32; wav_len]).unwrap();

        let mut spec0 = 0.0_f32;
        let mut spec_last = 0.0_f32;
        for step in 1..=10_u64 {
            let b_fake = dev.buffer_from_slice(&fake_vec).unwrap();
            // 1. Discriminator update
            {
                let mut enc = dev.begin_batch().unwrap();
                disc.encode_d_step(
                    &mut enc,
                    &audio,
                    b_real.view(),
                    b_fake.view(),
                    &ws_r,
                    &ws_f,
                    true,
                )
                .unwrap();
                opt_d
                    .encode_step(
                        &mut enc, &audio, &d_params, step, 5e-4, 0.8, 0.99, 1e-8, 0.0, 10.0,
                    )
                    .unwrap();
                enc.commit_and_wait().unwrap();
            }
            assert!(ws_r.read_loss_d().unwrap().is_finite());

            // 2. Generator step: Multi-Res STFT + Hinge Adversarial + 37-layer FM
            {
                let mut enc = dev.begin_batch().unwrap();
                spec_loss
                    .encode_loss_and_grad(&mut enc, &audio, b_fake.view(), b_real.view(), &sws, 1.0)
                    .unwrap();
                disc.encode_g_step(
                    &mut enc,
                    &audio,
                    b_real.view(),
                    b_fake.view(),
                    &ws_r,
                    &ws_f,
                    dwav_g.view(),
                    0.05,
                    0.2,
                    0.0,
                    true,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
            }
            let sl = sws.read_loss().unwrap();
            let (ladv, lfm) = ws_f.read_loss_g().unwrap();
            assert!(sl.is_finite() && ladv.is_finite() && lfm.is_finite());
            if step == 1 {
                spec0 = sl;
            }
            spec_last = sl;

            let g_stft: Vec<f32> = sws.d_wav.to_vec().unwrap();
            let g_gan: Vec<f32> = dwav_g.to_vec().unwrap();
            let g_tot: Vec<f32> = g_stft.iter().zip(&g_gan).map(|(a, b)| a + b).collect();
            let gnorm = g_tot.iter().map(|&g| g * g).sum::<f32>().sqrt().max(1e-8);
            let lr = 0.25_f32 / gnorm;
            for i in 0..wav_len {
                fake_vec[i] = (fake_vec[i] - lr * g_tot[i]).clamp(-0.99, 0.99);
            }
        }
        assert!(
            spec_last < spec0 * 0.75,
            "Combined D+G loop failed to reduce spectral loss: {spec0:.4} -> {spec_last:.4}"
        );
    }

    #[test]
    fn e2e_17_gpu_param_store_adamw_and_safetensors_checkpoint_roundtrip() {
        let dev = require_metal!();
        let train_ops = dev.load_train_ops().unwrap();
        let audio = dev.load_audio_ops().unwrap();

        // 1. GpuParam shape validation + AdamWWorkspace / adamw_clip_step
        assert!(GpuParam::new(dev.as_ref(), "bad", vec![2, 3], &[0.0; 5], false).is_err());
        let mut p =
            GpuParam::new(dev.as_ref(), "w", vec![4], &[1.0, -2.0, 0.5, 3.0], true).unwrap();
        p.g = dev.buffer_from_slice(&[0.5_f32, -0.5, 1.0, -1.0]).unwrap();
        let ws = AdamWWorkspace::new(dev.as_ref(), &[&p]).unwrap();
        let gn = ws
            .step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p],
                1,
                1e-1,
                0.9,
                0.999,
                1e-8,
                1e-2,
                10.0,
            )
            .unwrap();
        assert!(gn.is_finite() && gn > 1.0);
        let w_after = p.read_w().unwrap();
        assert!(w_after[0] < 1.0 && w_after[1] > -2.0);
        assert!(
            p.read_g().unwrap().iter().all(|&g| g == 0.0),
            "AdamW must zero_grad"
        );

        p.g = dev.buffer_from_slice(&[100.0_f32, 0.0, 0.0, 0.0]).unwrap();
        let gn2 = adamw_clip_step(
            dev.as_ref(),
            &train_ops,
            &mut [&mut p],
            2,
            1e-2,
            0.9,
            0.999,
            1e-8,
            0.0,
            1.0,
        )
        .unwrap();
        assert!((gn2 - 100.0).abs() < 1e-2);

        // 2. Full CombinedDisc save_params_safetensors -> load_safetensors roundtrip parity
        let disc1 = CombinedDisc::new(dev.as_ref(), 8, 8, 1701).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("disc.safetensors");
        save_params_safetensors(&ckpt, &disc1.params()).unwrap();

        let bytes = std::fs::read(&ckpt).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let mut disc2 = CombinedDisc::new(dev.as_ref(), 8, 8, 9999).unwrap();
        disc2.load_safetensors(dev.as_ref(), &st, "").unwrap();

        let wav_len = 4_096usize;
        let real = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 1702, 0.2))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 1703, 0.2))
            .unwrap();
        let ws1r = disc1.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws1f = disc1.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws2r = disc2.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws2f = disc2.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();

        let eval_d = |d: &CombinedDisc<_>, wr, wf| {
            let mut enc = dev.begin_batch().unwrap();
            d.encode_d_step(&mut enc, &audio, real.view(), fake.view(), wr, wf, true)
                .unwrap();
            enc.commit_and_wait().unwrap();
            wr.read_loss_d().unwrap()
        };
        let ld1 = eval_d(&disc1, &ws1r, &ws1f);
        let ld2 = eval_d(&disc2, &ws2r, &ws2f);
        assert!(
            (ld1 - ld2).abs() < 1e-5,
            "CombinedDisc checkpoint reload diverged: {ld1:.6} vs {ld2:.6}"
        );
    }

    #[test]
    fn e2e_18_gpu_utmos22_synthetic_checkpoint_scoring_determinism_and_validation() {
        let dev = require_metal!();
        let tmp = tempfile::tempdir().unwrap();

        // 1. Malformed / missing-tensor safetensors must be rejected cleanly
        let bad_path = tmp.path().join("bad_utmos.safetensors");
        let tiny_bytes = [0u8; 4];
        let mut bad_map = BTreeMap::new();
        bad_map.insert(
            "wrong_key".to_owned(),
            TensorView::new(Dtype::F32, vec![1], &tiny_bytes).unwrap(),
        );
        std::fs::write(&bad_path, safetensors::serialize(&bad_map, None).unwrap()).unwrap();
        assert!(Utmos22::load(Arc::clone(&dev), &bad_path).is_err());

        // 2. Synthesize a complete, deterministic zero-network `utmos22_strong.safetensors` with
        //    non-trivial small weights so UTMOS22 runs full Wav2Vec2 + 12L Transformer + BiLSTM +
        //    Projection head natively on Metal!
        let mut storage: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_const = |name: String, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n * 4);
            let le = val.to_le_bytes();
            for _ in 0..n {
                bytes.extend_from_slice(&le);
            }
            storage.push((name, shape, bytes));
        };

        let conv_specs = [
            (1usize, 512usize, 10usize),
            (512, 512, 3),
            (512, 512, 3),
            (512, 512, 3),
            (512, 512, 3),
            (512, 512, 2),
            (512, 512, 2),
        ];
        for (i, &(c_in, c_out, k)) in conv_specs.iter().enumerate() {
            push_const(
                format!("wav2vec2.feature_extractor.conv_layers.{i}.0.weight"),
                vec![c_out, c_in, k],
                0.002,
            );
        }
        push_const(
            "wav2vec2.feature_extractor.conv_layers.0.2.weight".into(),
            vec![512],
            1.0,
        );
        push_const(
            "wav2vec2.feature_extractor.conv_layers.0.2.bias".into(),
            vec![512],
            0.0,
        );
        push_const("wav2vec2.layer_norm.weight".into(), vec![512], 1.0);
        push_const("wav2vec2.layer_norm.bias".into(), vec![512], 0.0);
        push_const(
            "wav2vec2.post_extract_proj.weight".into(),
            vec![768, 512],
            0.001,
        );
        push_const("wav2vec2.post_extract_proj.bias".into(), vec![768], 0.0);
        push_const(
            "wav2vec2.encoder.pos_conv.0.weight_g".into(),
            vec![1, 1, 128],
            0.1,
        );
        push_const(
            "wav2vec2.encoder.pos_conv.0.weight_v".into(),
            vec![768, 48, 128],
            0.001,
        );
        push_const("wav2vec2.encoder.pos_conv.0.bias".into(), vec![768], 0.0);
        push_const("wav2vec2.encoder.layer_norm.weight".into(), vec![768], 1.0);
        push_const("wav2vec2.encoder.layer_norm.bias".into(), vec![768], 0.0);

        for i in 0..12 {
            let p = format!("wav2vec2.encoder.layers.{i}");
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push_const(
                    format!("{p}.self_attn.{proj}.weight"),
                    vec![768, 768],
                    0.0005,
                );
                push_const(format!("{p}.self_attn.{proj}.bias"), vec![768], 0.0);
            }
            push_const(format!("{p}.self_attn_layer_norm.weight"), vec![768], 1.0);
            push_const(format!("{p}.self_attn_layer_norm.bias"), vec![768], 0.0);
            push_const(format!("{p}.fc1.weight"), vec![3072, 768], 0.0005);
            push_const(format!("{p}.fc1.bias"), vec![3072], 0.0);
            push_const(format!("{p}.fc2.weight"), vec![768, 3072], 0.0005);
            push_const(format!("{p}.fc2.bias"), vec![768], 0.0);
            push_const(format!("{p}.final_layer_norm.weight"), vec![768], 1.0);
            push_const(format!("{p}.final_layer_norm.bias"), vec![768], 0.0);
        }
        push_const("domain_emb".into(), vec![128], 0.05);
        push_const("judge_emb".into(), vec![128], 0.05);
        for suf in ["", "_reverse"] {
            push_const(format!("blstm.weight_ih_l0{suf}"), vec![2048, 1024], 0.001);
            push_const(format!("blstm.bias_ih_l0{suf}"), vec![2048], 0.0);
            push_const(format!("blstm.bias_hh_l0{suf}"), vec![2048], 0.0);
            push_const(format!("blstm.weight_hh_l0{suf}"), vec![2048, 512], 0.001);
        }
        push_const("projection.0.weight".into(), vec![2048, 1024], 0.001);
        push_const("projection.0.bias".into(), vec![2048], 0.01);
        push_const("projection.2.weight".into(), vec![1, 2048], 0.001);
        push_const("projection.2.bias".into(), vec![1], 0.25);

        let utmos_path = tmp.path().join("synth_utmos22.safetensors");
        {
            let mut views = BTreeMap::new();
            for (k, sh, b) in &storage {
                views.insert(
                    k.clone(),
                    TensorView::new(Dtype::F32, sh.clone(), b).unwrap(),
                );
            }
            std::fs::write(&utmos_path, safetensors::serialize(&views, None).unwrap()).unwrap();
        }
        drop(storage);

        let model = Utmos22::load(dev, &utmos_path).unwrap();
        // Short waveform (< 400 samples) must be rejected
        assert!(model.score_16k(&[0.0; 200]).is_err());

        // Score a 1600-sample (0.1s @ 16 kHz) synthetic harmonic clip twice -> finite, bounded,
        // deterministic
        let wav16 = synth_harmonic_voice(16_000, 0.1, 160.0, 0.25);
        let s1 = model.score_16k(&wav16).unwrap();
        let s2 = model.score_16k(&wav16).unwrap();
        assert!(
            s1.is_finite() && (1.0..=5.0).contains(&s1),
            "UTMOS22 score out of [1.0, 5.0]: {s1}"
        );
        assert!(
            (s1 - s2).abs() < 1e-5,
            "UTMOS22 must be deterministic: {s1} vs {s2}"
        );
    }

    #[test]
    fn e2e_19_cpu_vs_metal_mel_extractor_numerical_parity() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let cfg = MelConfig::speech_24k();
        let mel = GpuMelExtractor::with_config(dev.as_ref(), cfg).unwrap();

        let wav_len = 2_400usize; // t_out = 8 frames
        let wav = synth_harmonic_voice_n(24_000, wav_len, 175.0, 0.25);
        let b_wav = dev.buffer_from_slice(&wav).unwrap();
        let gpu_mel = mel
            .extract_host(dev.as_ref(), &audio, &b_wav, 1, wav_len)
            .unwrap();

        // Independent CPU reference via `realfft` + `make_mel_fb`
        let (n_frames, n_freq, mags) = cpu_stft_mag(&wav, cfg.n_fft, cfg.hop);
        let fb = make_mel_fb(cfg.n_fft, cfg.n_mel, cfg.sample_rate, cfg.fmin, cfg.fmax);
        let t_out = wav_len / cfg.hop;
        assert!(n_frames >= t_out);
        let mut cpu_mel = Vec::with_capacity(t_out * cfg.n_mel);
        for t in 0..t_out {
            let m_row = &mags[t * n_freq..(t + 1) * n_freq];
            for k in 0..cfg.n_mel {
                let fb_row = &fb[k * n_freq..(k + 1) * n_freq];
                let mut acc = 0.0_f32;
                for f in 0..n_freq {
                    acc += m_row[f] * fb_row[f];
                }
                cpu_mel.push(acc.max(cfg.min_val).ln());
            }
        }
        assert_eq!(gpu_mel.len(), cpu_mel.len());
        let max_diff = gpu_mel
            .iter()
            .zip(&cpu_mel)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-3,
            "CPU vs Metal GpuMelExtractor max_diff={max_diff:.6}"
        );
    }

    #[test]
    fn e2e_20_cpu_vs_metal_multires_stft_loss_numerical_parity() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let cfg = MultiResSpecConfig::speech_24k();
        let spec_loss = GpuMultiResSpecLoss::with_config(dev.as_ref(), &cfg).unwrap();

        let wav_len = 4_096usize;
        let pred = synth_harmonic_voice_n(24_000, wav_len, 180.0, 0.25);
        let gt = synth_harmonic_voice_n(24_000, wav_len, 210.0, 0.22);
        let bp = dev.buffer_from_slice(&pred).unwrap();
        let bg = dev.buffer_from_slice(&gt).unwrap();
        let (gpu_loss, _) = spec_loss
            .loss_and_grad(dev.as_ref(), &audio, &bp, &bg, 1, wav_len, 1.0)
            .unwrap();

        // Independent CPU multi-resolution (0.5*log_mag_l1 + log_mel_l1 + 0.5*sc) / n_res reference
        let n_res = cfg.resolutions.len() as f64;
        let mut cpu_total = 0.0_f64;
        for r in &cfg.resolutions {
            let (nf, n_freq, mp) = cpu_stft_mag(&pred, r.n_fft, r.hop);
            let (_, _, mg) = cpu_stft_mag(&gt, r.n_fft, r.hop);
            let mut diff_sq = 0.0_f64;
            let mut gt_sq = 0.0_f64;
            let mut lmag_sum = 0.0_f64;
            for (&a, &b) in mp.iter().zip(&mg) {
                let d = f64::from(a - b);
                diff_sq += d * d;
                gt_sq += f64::from(b) * f64::from(b);
                lmag_sum += f64::from((a.max(1e-4).ln() - b.max(1e-4).ln()).abs());
            }
            let sc = (diff_sq + 1e-12).sqrt() / gt_sq.sqrt().max(1.0);
            let log_mag_l1 = lmag_sum / ((nf * n_freq) as f64);

            let fb = make_mel_fb(r.n_fft, r.n_mels, cfg.sample_rate, cfg.fmin, cfg.fmax);
            let mut l1_sum = 0.0_f64;
            for t in 0..nf {
                for m in 0..r.n_mels {
                    let mut ap = 0.0_f32;
                    let mut ag = 0.0_f32;
                    let fb_row = &fb[m * n_freq..(m + 1) * n_freq];
                    for f in 0..n_freq {
                        ap += mp[t * n_freq + f] * fb_row[f];
                        ag += mg[t * n_freq + f] * fb_row[f];
                    }
                    l1_sum += f64::from((ap.max(1e-5).ln() - ag.max(1e-5).ln()).abs());
                }
            }
            let mel_l1 = l1_sum / ((nf * r.n_mels) as f64);
            cpu_total += (0.5 * log_mag_l1 + mel_l1 + 0.5 * sc) / n_res;
        }
        let rel_err = (f64::from(gpu_loss) - cpu_total).abs() / cpu_total.max(1e-6);
        assert!(
            rel_err < 1e-2,
            "CPU vs Metal MultiResSpecLoss mismatch: gpu={gpu_loss:.5}, cpu={cpu_total:.5}, \
             rel_err={rel_err:.4}"
        );
    }

    #[test]
    fn e2e_21_gpu_combined_disc_fp32_vs_fp16_acc_forward_parity() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();

        let disc_f32 = CombinedDisc::new(dev.as_ref(), 8, 8, 2100).unwrap();
        let disc_f16 = CombinedDisc::new(dev.as_ref(), 8, 8, 2100)
            .unwrap()
            .with_f16_acc(true);

        let wav_len = 4_096usize;
        let real = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 2101, 0.25))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 2102, 0.25))
            .unwrap();
        let dwav = dev.buffer_from_slice(&vec![0.0_f32; wav_len]).unwrap();

        let run = |d: &CombinedDisc<_>| {
            let wr = d.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
            let wf = d.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
            {
                let mut enc = dev.begin_batch().unwrap();
                d.encode_d_step(&mut enc, &audio, real.view(), fake.view(), &wr, &wf, true)
                    .unwrap();
                enc.commit_and_wait().unwrap();
            }
            let ld = wr.read_loss_d().unwrap();
            {
                let mut enc = dev.begin_batch().unwrap();
                d.encode_g_step(
                    &mut enc,
                    &audio,
                    real.view(),
                    fake.view(),
                    &wr,
                    &wf,
                    dwav.view(),
                    0.5,
                    2.0,
                    0.0,
                    true,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
            }
            let (ladv, lfm) = wf.read_loss_g().unwrap();
            (ld, ladv, lfm)
        };

        let (ld32, la32, fm32) = run(&disc_f32);
        let (ld16, la16, fm16) = run(&disc_f16);
        assert!(
            (ld32 - ld16).abs() < 2e-2,
            "FP32 vs FP16-acc D-loss mismatch: {ld32:.5} vs {ld16:.5}"
        );
        assert!(
            (la32 - la16).abs() < 2e-2,
            "FP32 vs FP16-acc G-adv mismatch: {la32:.5} vs {la16:.5}"
        );
        assert!(
            (fm32 - fm16).abs() < 2e-2,
            "FP32 vs FP16-acc FM mismatch: {fm32:.5} vs {fm16:.5}"
        );
    }

    #[test]
    fn e2e_22_gpu_combined_disc_hinge_g_step_grad_accumulation_beta() {
        let dev = require_metal!();
        let audio = dev.load_audio_ops().unwrap();
        let disc = CombinedDisc::new(dev.as_ref(), 8, 8, 2200).unwrap();

        let wav_len = 4_096usize;
        let real = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 2201, 0.25))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_prng_noise(wav_len, 2202, 0.25))
            .unwrap();
        let ws_r = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_f = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();

        // Pass 1: acc_beta = 0.0 (overwrite seed buffer)
        let d_ow = dev.buffer_from_slice(&vec![0.75_f32; wav_len]).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_g_step(
                &mut enc,
                &audio,
                real.view(),
                fake.view(),
                &ws_r,
                &ws_f,
                d_ow.view(),
                0.5,
                1.0,
                0.0,
                false,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let g_only: Vec<f32> = d_ow.to_vec().unwrap();

        // Pass 2: acc_beta = 1.0 (accumulate onto 0.75 seed buffer)
        let d_acc = dev.buffer_from_slice(&vec![0.75_f32; wav_len]).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_g_step(
                &mut enc,
                &audio,
                real.view(),
                fake.view(),
                &ws_r,
                &ws_f,
                d_acc.view(),
                0.5,
                1.0,
                1.0,
                false,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let g_plus_seed: Vec<f32> = d_acc.to_vec().unwrap();

        let max_err = g_only
            .iter()
            .zip(&g_plus_seed)
            .map(|(&g, &a)| ((g + 0.75) - a).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "acc_beta=1.0 accumulation mismatch: max_err={max_err:.6}"
        );
    }
}
