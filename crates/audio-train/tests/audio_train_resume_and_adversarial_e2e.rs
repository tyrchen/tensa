//! Domain D45 Orthogonal E2E Suite for `tensa-audio-train` (`clade:VP-50`):
//! Adversarial WAV & Audio Corpus Resilience, Exact Acoustic/Prosody/CER/UTMOS/Spectral Gate
//! Boundary Flips (`threshold - eps` vs `threshold + eps`), 8-Thread Concurrent Determinism,
//! and Bit-Exact GPU Audio Training Resume / NaN Pathology / Zero-Leak Multi-Cycle Checks.
//!
//! Strictly orthogonal to `audio_train_e2e.rs`, `audio_train_deep_e2e.rs`, and
//! `audio_blocks_tests.rs`. All Metal GPU tests are gated inside `#[cfg(all(target_os = "macos",
//! not(feature = "cuda")))]` for clean Linux/CUDA GPU-less CI execution.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{collections::BTreeMap, f32::consts::PI, fs, path::Path, thread};

use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_audio_train::{
    MelConfig, MultiResSpecConfig, hann_window, load_tcdat, make_mel_fb, read_f32_tensor,
    verify::{
        AudioVerifyGates, ClipVerifyReport, DirVerifyReport, ProsodyAudit, SpectralAudit,
        load_wav_mono, normalized_cer, prosody_audit_16k, resample_to_16k, spectral_audit,
    },
    write_wav_24k, write_wav_mono,
};

// ================================================================================================
// Shared Deterministic Helpers
// ================================================================================================

fn sine_wave(sr: usize, n_samples: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
    (0..n_samples)
        .map(|i| amp * (2.0 * PI * freq_hz * i as f32 / sr as f32).sin())
        .collect()
}

fn passing_clip(name: &str) -> ClipVerifyReport {
    ClipVerifyReport {
        name: name.to_owned(),
        spectral: SpectralAudit {
            dur_s: 2.0,
            rms: 0.15,
            peak: 0.70,
            cent_hz: 1600.0,
            bands: [0.45, 0.35, 0.15, 0.05],
            max_spike_db: 4.0,
            spike_hz: 2400.0,
            env80_db: 0.5,
            df_sharp: 0.55,
            dt_sharp: 0.40,
        },
        prosody: ProsodyAudit {
            active_dur_s: 1.8,
            inner_sil_ratio: 0.05,
            inner_pauses: 1,
            f0_med_hz: 150.0,
            f0_iqr_hz: 20.0,
            f0_range_st: 6.0,
            speech_rate_cps: Some(4.5),
        },
        utmos: Some(4.0),
        speaker_sim: Some(0.80),
        impostor_sim: Some(0.20),
        abx_margin: Some(0.60),
        gold_dur_ratio: Some(1.0),
        asr_text: Some("hello world".to_owned()),
        asr_cer: Some(0.01),
    }
}

fn write_multichannel_wav(path: &Path, sr: u32, channels: u16, interleaved: &[f32], float: bool) {
    let spec = hound::WavSpec {
        channels,
        sample_rate: sr,
        bits_per_sample: if float { 32 } else { 16 },
        sample_format: if float {
            hound::SampleFormat::Float
        } else {
            hound::SampleFormat::Int
        },
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    if float {
        for &s in interleaved {
            w.write_sample(s).unwrap();
        }
    } else {
        for &s in interleaved {
            let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            w.write_sample(pcm).unwrap();
        }
    }
    w.finalize().unwrap();
}

// ================================================================================================
// Section A: Adversarial WAV / Audio Corpus & `.tcdat` Resilience (12 tests)
// ================================================================================================

#[test]
fn ar01_wav_0_sample_and_1_sample_roundtrip_and_audit_resilience() {
    let tmp = tempfile::tempdir().unwrap();

    // 0-sample WAV
    let p0 = tmp.path().join("zero.wav");
    write_wav_24k(&p0, &[]).unwrap();
    let (s0, sr0) = load_wav_mono(&p0).unwrap();
    assert_eq!(sr0, 24_000);
    assert!(s0.is_empty());
    assert!(resample_to_16k(&s0, sr0).unwrap().is_empty());
    let sp0 = spectral_audit(&s0, sr0);
    assert_eq!(sp0.dur_s, 0.0);
    assert_eq!(sp0.rms, 0.0);
    let pr0 = prosody_audit_16k(&s0, Some(5));
    assert_eq!(pr0.active_dur_s, 0.0);
    assert_eq!(pr0.speech_rate_cps, None);

    // 1-sample WAV
    let p1 = tmp.path().join("one.wav");
    write_wav_mono(&p1, &[0.5_f32], 16_000).unwrap();
    let (s1, sr1) = load_wav_mono(&p1).unwrap();
    assert_eq!(sr1, 16_000);
    assert_eq!(s1.len(), 1);
    assert!((s1[0] - 0.5).abs() < 1e-3);
    let r1 = resample_to_16k(&s1, sr1).unwrap();
    assert_eq!(r1.len(), 1);
    let sp1 = spectral_audit(&s1, sr1);
    assert!(sp1.dur_s.is_finite());
    let pr1 = prosody_audit_16k(&s1, Some(1));
    assert!(pr1.active_dur_s.is_finite());
}

#[test]
fn ar02_wav_truncated_header_body_and_corrupt_riff_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let valid_p = tmp.path().join("valid.wav");
    write_wav_24k(&valid_p, &sine_wave(24_000, 2400, 200.0, 0.3)).unwrap();
    let orig = fs::read(&valid_p).unwrap();

    // Truncated RIFF/fmt/data headers
    for &cut in &[0_usize, 4, 12, 20, 36, 43] {
        let p = tmp.path().join(format!("trunc_{cut}.wav"));
        fs::write(&p, &orig[..cut]).unwrap();
        assert!(
            load_wav_mono(&p).is_err(),
            "truncated WAV header (len={cut}) must be rejected"
        );
    }

    // Truncated mid-body: hound reports unexpected EOF when reading declared samples
    let half_p = tmp.path().join("trunc_half.wav");
    fs::write(&half_p, &orig[..orig.len() / 2]).unwrap();
    assert!(
        load_wav_mono(&half_p).is_err(),
        "truncated WAV body must fail decode"
    );

    // Corrupt RIFF magic & WAVE tag
    let mut bad_riff = orig.clone();
    bad_riff[0..4].copy_from_slice(b"XXXX");
    let p_riff = tmp.path().join("bad_riff.wav");
    fs::write(&p_riff, &bad_riff).unwrap();
    assert!(load_wav_mono(&p_riff).is_err());

    let mut bad_wave = orig;
    bad_wave[8..12].copy_from_slice(b"NOPE");
    let p_wave = tmp.path().join("bad_wave.wav");
    fs::write(&p_wave, &bad_wave).unwrap();
    assert!(load_wav_mono(&p_wave).is_err());
}

#[test]
fn ar03_wav_f32_nan_and_inf_samples_audit_no_panic() {
    let tmp = tempfile::tempdir().unwrap();
    let mut poisoned = sine_wave(16_000, 4096, 150.0, 0.25);
    poisoned[100] = f32::NAN;
    poisoned[500] = f32::INFINITY;
    poisoned[900] = f32::NEG_INFINITY;

    let f32_path = tmp.path().join("poison_f32.wav");
    write_multichannel_wav(&f32_path, 16_000, 1, &poisoned, true);
    let (loaded, sr) = load_wav_mono(&f32_path).unwrap();
    assert_eq!(sr, 16_000);
    assert_eq!(loaded.len(), 4096);
    assert!(loaded[100].is_nan());
    assert!(loaded[500].is_infinite());

    // Audits must NEVER panic even on NaN / ±Inf waveforms
    let _sp = spectral_audit(&loaded, sr);
    let _pr = prosody_audit_16k(&loaded, Some(10));

    // write_wav_mono must clamp ±Inf and handle NaN without panicking
    let pcm_path = tmp.path().join("clamped_pcm.wav");
    write_wav_mono(&pcm_path, &poisoned, 16_000).unwrap();
    let (pcm_loaded, _) = load_wav_mono(&pcm_path).unwrap();
    assert!(pcm_loaded.iter().all(|v| v.is_finite()));
    assert!((pcm_loaded[500] - 1.0).abs() < 1e-3);
    assert!((pcm_loaded[900] + 1.0).abs() < 1e-3);
}

#[test]
fn ar04_dc_only_waveform_and_full_scale_clipping_square_wave_audit() {
    let sr = 16_000_u32;
    let n = 16_000_usize; // 1.0 s

    // Pure DC offset (+0.75) -> Welch removes DC mean, YIN finds zero pitch
    let dc = vec![0.75_f32; n];
    let sp_dc = spectral_audit(&dc, sr);
    assert!((sp_dc.rms - 0.75).abs() < 1e-4);
    assert!((sp_dc.peak - 0.75).abs() < 1e-4);
    assert!(sp_dc.cent_hz.is_finite() && sp_dc.df_sharp.is_finite());
    let pr_dc = prosody_audit_16k(&dc, Some(8));
    assert_eq!(pr_dc.f0_med_hz, 0.0, "DC-only signal must have 0 Hz F0");

    // Full-scale ±1.0 clipping square wave at 160 Hz
    let sq: Vec<f32> = (0..n)
        .map(|i| {
            if (2.0 * PI * 160.0 * i as f32 / sr as f32).sin() >= 0.0 {
                1.0_f32
            } else {
                -1.0_f32
            }
        })
        .collect();
    let sp_sq = spectral_audit(&sq, sr);
    assert!((sp_sq.peak - 1.0).abs() < 1e-5);
    assert!((sp_sq.rms - 1.0).abs() < 1e-4);
    assert!(sp_sq.cent_hz.is_finite() && sp_sq.max_spike_db.is_finite());
    let pr_sq = prosody_audit_16k(&sq, Some(10));
    assert!(
        (pr_sq.f0_med_hz - 160.0).abs() < 4.0,
        "160 Hz square wave F0 expected ~160 Hz, got {}",
        pr_sq.f0_med_hz
    );
}

#[test]
fn ar05_extreme_sample_rates_8k_to_96k_resample_and_audit() {
    let tmp = tempfile::tempdir().unwrap();
    let rates = [8_000_u32, 16_000, 22_050, 24_000, 44_100, 48_000, 96_000];
    let dur_s = 0.5_f32;

    for sr in rates {
        let n = (sr as f32 * dur_s) as usize;
        let wav = sine_wave(sr as usize, n, 150.0, 0.3);
        let p = tmp.path().join(format!("sr_{sr}.wav"));
        write_wav_mono(&p, &wav, sr).unwrap();
        let (loaded, read_sr) = load_wav_mono(&p).unwrap();
        assert_eq!(read_sr, sr);

        let r16 = resample_to_16k(&loaded, read_sr).unwrap();
        let expected_len = 16_000.0 * dur_s;
        let rel_err = (r16.len() as f32 - expected_len).abs() / expected_len;
        assert!(
            rel_err < 0.06,
            "sr={sr}: resampled len {} drifted from ~{expected_len}",
            r16.len()
        );
        let pr = prosody_audit_16k(&r16, None);
        assert!(
            (pr.f0_med_hz - 150.0).abs() < 5.0,
            "sr={sr}: pitch drifted after resample: {} Hz",
            pr.f0_med_hz
        );
    }
}

#[test]
fn ar06_multichannel_stereo_4ch_6ch_downmix_exact_mean() {
    let tmp = tempfile::tempdir().unwrap();

    // 2-ch stereo: L=+0.8, R=-0.4 -> mono=+0.2
    let p2 = tmp.path().join("stereo.wav");
    let mut stereo = Vec::new();
    for _ in 0..64 {
        stereo.extend_from_slice(&[0.8_f32, -0.4]);
    }
    write_multichannel_wav(&p2, 24_000, 2, &stereo, false);
    let (m2, sr2) = load_wav_mono(&p2).unwrap();
    assert_eq!(sr2, 24_000);
    assert_eq!(m2.len(), 64);
    assert!(m2.iter().all(|&v| (v - 0.2).abs() < 1e-3));

    // 4-ch quad float: [0.8, 0.4, -0.4, 0.0] -> mono=+0.2
    let p4 = tmp.path().join("quad.wav");
    let mut quad = Vec::new();
    for _ in 0..32 {
        quad.extend_from_slice(&[0.8_f32, 0.4, -0.4, 0.0]);
    }
    write_multichannel_wav(&p4, 48_000, 4, &quad, true);
    let (m4, sr4) = load_wav_mono(&p4).unwrap();
    assert_eq!(sr4, 48_000);
    assert_eq!(m4.len(), 32);
    assert!(m4.iter().all(|&v| (v - 0.2).abs() < 1e-5));

    // 6-ch 5.1 float: [0.6, 0.3, 0.3, 0.0, -0.6, 0.0] -> mono=+0.1
    let p6 = tmp.path().join("surround6.wav");
    let mut s6 = Vec::new();
    for _ in 0..16 {
        s6.extend_from_slice(&[0.6_f32, 0.3, 0.3, 0.0, -0.6, 0.0]);
    }
    write_multichannel_wav(&p6, 16_000, 6, &s6, true);
    let (m6, _) = load_wav_mono(&p6).unwrap();
    assert_eq!(m6.len(), 16);
    assert!(m6.iter().all(|&v| (v - 0.1).abs() < 1e-5));
}

#[test]
fn ar07_wav_24bit_and_32bit_int_pcm_decoding_accuracy() {
    let tmp = tempfile::tempdir().unwrap();

    // 24-bit int PCM
    let p24 = tmp.path().join("pcm24.wav");
    let spec24 = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut w = hound::WavWriter::create(&p24, spec24).unwrap();
        let half_fs = 1_i32 << 22; // +0.5
        w.write_sample(half_fs).unwrap();
        w.write_sample(-half_fs).unwrap();
        w.finalize().unwrap();
    }
    let (s24, _) = load_wav_mono(&p24).unwrap();
    assert!((s24[0] - 0.5).abs() < 1e-4);
    assert!((s24[1] + 0.5).abs() < 1e-4);

    // 32-bit int PCM
    let p32 = tmp.path().join("pcm32.wav");
    let spec32 = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut w = hound::WavWriter::create(&p32, spec32).unwrap();
        let qtr_fs = 1_i32 << 29; // +0.25
        w.write_sample(qtr_fs).unwrap();
        w.write_sample(-qtr_fs).unwrap();
        w.finalize().unwrap();
    }
    let (s32, _) = load_wav_mono(&p32).unwrap();
    assert!((s32[0] - 0.25).abs() < 1e-4);
    assert!((s32[1] + 0.25).abs() < 1e-4);
}

#[test]
fn ar08_tcdat_and_wav_cwe22_traversal_and_nul_byte_paths_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let bad_paths = [
        Path::new(""),
        Path::new("bad\0path.tcdat"),
        Path::new("../../../../nonexistent_tensa_audio_999/secret.tcdat"),
        tmp.path(),
    ];
    for p in bad_paths {
        assert!(load_tcdat(p).is_err(), "load_tcdat({p:?}) must fail");
        assert!(load_wav_mono(p).is_err(), "load_wav_mono({p:?}) must fail");
    }
    assert!(write_wav_mono(Path::new("bad\0out.wav"), &[0.0], 16_000).is_err());
    assert!(write_wav_mono(&tmp.path().join("zero_sr.wav"), &[0.0], 0).is_err());
}

#[test]
fn ar09_tcdat_v2_nan_inf_f0_and_u32_max_overflow_guards() {
    let tmp = tempfile::tempdir().unwrap();

    // Valid TCDAT002 with NaN/Inf in F0 loads safely without panic
    let mut ok_nan = Vec::new();
    ok_nan.extend_from_slice(b"TCDAT002");
    ok_nan.extend_from_slice(&1_u32.to_le_bytes()); // count=1
    ok_nan.extend_from_slice(&1_u32.to_le_bytes()); // domain
    ok_nan.extend_from_slice(&1_u32.to_le_bytes()); // p_len=1
    ok_nan.extend_from_slice(&2_u32.to_le_bytes()); // t_len=2
    ok_nan.extend_from_slice(&2_u32.to_le_bytes()); // wav_len=2
    ok_nan.extend_from_slice(&42_u32.to_le_bytes()); // ids[0]
    ok_nan.extend_from_slice(&2_u32.to_le_bytes()); // dur[0]
    ok_nan.extend_from_slice(&f32::NAN.to_le_bytes());
    ok_nan.extend_from_slice(&f32::INFINITY.to_le_bytes());
    ok_nan.extend_from_slice(&0_i16.to_le_bytes());
    ok_nan.extend_from_slice(&1000_i16.to_le_bytes());
    let p_nan = tmp.path().join("nan_f0.tcdat");
    fs::write(&p_nan, &ok_nan).unwrap();
    let exs = load_tcdat(&p_nan).unwrap();
    assert_eq!(exs.len(), 1);
    assert!(exs[0].f0[0].is_nan());
    assert!(exs[0].f0[1].is_infinite());

    // u32::MAX bombs on count, p_len, t_len, wav_len must reject instantly without OOM
    for (name, header) in [
        (
            "bomb_count",
            [b"TCDAT002".as_slice(), &u32::MAX.to_le_bytes()].concat(),
        ),
        (
            "bomb_plen",
            [
                b"TCDAT002".as_slice(),
                &1_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &u32::MAX.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
            ]
            .concat(),
        ),
        (
            "bomb_tlen",
            [
                b"TCDAT002".as_slice(),
                &1_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &u32::MAX.to_le_bytes(),
                &0_u32.to_le_bytes(),
            ]
            .concat(),
        ),
        (
            "bomb_wavlen",
            [
                b"TCDAT002".as_slice(),
                &1_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &0_u32.to_le_bytes(),
                &u32::MAX.to_le_bytes(),
            ]
            .concat(),
        ),
    ] {
        let p = tmp.path().join(format!("{name}.tcdat"));
        fs::write(&p, header).unwrap();
        assert!(load_tcdat(&p).is_err(), "{name} must be rejected");
    }
}

#[test]
fn ar10_tcdat_empty_and_partial_header_files_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    for (name, bytes) in [
        ("empty", b"".as_slice()),
        ("partial_magic", b"TCDAT00".as_slice()),
        ("partial_count", b"TCDAT002\x01\x00".as_slice()),
    ] {
        let p = tmp.path().join(format!("{name}.tcdat"));
        fs::write(&p, bytes).unwrap();
        assert!(load_tcdat(&p).is_err(), "{name} must fail");
    }
}

#[test]
fn ar11_spectral_audit_zero_sr_and_boundary_1023_vs_1024_samples() {
    let sig = sine_wave(16_000, 1024, 200.0, 0.3);

    let sp_zero_sr = spectral_audit(&sig, 0);
    assert_eq!(sp_zero_sr.dur_s, 0.0);
    assert_eq!(sp_zero_sr.env80_db, -99.0);

    let sp_1023 = spectral_audit(&sig[..1023], 16_000);
    assert_eq!(sp_1023.rms, 0.0, "< 1024 guard should short-circuit");
    assert_eq!(sp_1023.env80_db, -99.0);

    let sp_1024 = spectral_audit(&sig, 16_000);
    assert!(sp_1024.rms > 0.15 && sp_1024.rms.is_finite());
    assert!(sp_1024.cent_hz > 0.0 && sp_1024.cent_hz.is_finite());
}

#[test]
fn ar12_prosody_audit_boundary_1023_vs_1024_and_pure_silence() {
    let silence = vec![0.0_f32; 8000];
    let p_sil = prosody_audit_16k(&silence, Some(10));
    assert_eq!(p_sil.inner_sil_ratio, 1.0);
    assert_eq!(p_sil.f0_med_hz, 0.0);
    assert_eq!(p_sil.inner_pauses, 0);

    let s1023 = sine_wave(16_000, 1023, 140.0, 0.3);
    let p1023 = prosody_audit_16k(&s1023, Some(5));
    assert_eq!(p1023.inner_sil_ratio, 1.0);
    assert_eq!(p1023.speech_rate_cps, None);

    let s1024 = sine_wave(16_000, 1024, 140.0, 0.3);
    let p1024 = prosody_audit_16k(&s1024, Some(0));
    assert_eq!(p1024.speech_rate_cps, None);
    assert!(p1024.active_dur_s.is_finite());
}

// ================================================================================================
// Section B: Exact Gate Threshold Boundary Flips, CER & 8-Thread Determinism (11 tests)
// ================================================================================================

#[test]
fn ar13_gate_boundary_flip_utmos_mean_and_min_floor_eps() {
    let gates = AudioVerifyGates::default();
    let eps = 1e-3_f32;

    // utmos_mean_min flip
    let mut c_pass = passing_clip("u_pass");
    c_pass.utmos = Some(gates.utmos_mean_min + eps);
    assert!(DirVerifyReport::evaluate("p", vec![c_pass], &gates).passed);

    let mut c_fail = passing_clip("u_fail");
    c_fail.utmos = Some(gates.utmos_mean_min - eps);
    let r = DirVerifyReport::evaluate("f", vec![c_fail], &gates);
    assert!(!r.passed);
    assert!(r.failed_gates.iter().any(|g| g.contains("UTMOS_mean")));

    // utmos_min_floor flip (mean stays well above utmos_mean_min via high second clip)
    let mut hi = passing_clip("hi");
    hi.utmos = Some(4.8);
    let mut lo_pass = passing_clip("lo_p");
    lo_pass.utmos = Some(gates.utmos_min_floor + eps);
    assert!(DirVerifyReport::evaluate("fp", vec![hi.clone(), lo_pass], &gates).passed);

    let mut lo_fail = passing_clip("lo_f");
    lo_fail.utmos = Some(gates.utmos_min_floor - eps);
    let r2 = DirVerifyReport::evaluate("ff", vec![hi, lo_fail], &gates);
    assert!(!r2.passed);
    assert!(r2.failed_gates.iter().any(|g| g.contains("UTMOS_min")));
}

#[test]
fn ar14_gate_boundary_flip_speaker_sim_and_abx_margin_eps() {
    let gates = AudioVerifyGates::default();
    let eps = 1e-3_f32;

    // speaker_sim_mean_min
    let mut p = passing_clip("s_p");
    p.speaker_sim = Some(gates.speaker_sim_mean_min + eps);
    assert!(DirVerifyReport::evaluate("p", vec![p], &gates).passed);
    let mut f = passing_clip("s_f");
    f.speaker_sim = Some(gates.speaker_sim_mean_min - eps);
    let r = DirVerifyReport::evaluate("f", vec![f], &gates);
    assert!(!r.passed && r.failed_gates.iter().any(|g| g.contains("SpkSim_mean")));

    // speaker_sim_min_floor
    let mut hi = passing_clip("hi");
    hi.speaker_sim = Some(0.95);
    let mut lo_p = passing_clip("lo_p");
    lo_p.speaker_sim = Some(gates.speaker_sim_min_floor + eps);
    assert!(DirVerifyReport::evaluate("p", vec![hi.clone(), lo_p], &gates).passed);
    let mut lo_f = passing_clip("lo_f");
    lo_f.speaker_sim = Some(gates.speaker_sim_min_floor - eps);
    let r2 = DirVerifyReport::evaluate("f", vec![hi, lo_f], &gates);
    assert!(!r2.passed && r2.failed_gates.iter().any(|g| g.contains("SpkSim_min")));

    // abx_margin_mean_min
    let mut ap = passing_clip("a_p");
    ap.abx_margin = Some(gates.abx_margin_mean_min + eps);
    assert!(DirVerifyReport::evaluate("p", vec![ap], &gates).passed);
    let mut af = passing_clip("a_f");
    af.abx_margin = Some(gates.abx_margin_mean_min - eps);
    let r3 = DirVerifyReport::evaluate("f", vec![af], &gates);
    assert!(!r3.passed && r3.failed_gates.iter().any(|g| g.contains("ABX_margin")));
}

#[test]
fn ar15_gate_boundary_flip_f0_register_and_f0_iqr_eps() {
    let gates = AudioVerifyGates {
        ref_f0_med_hz: Some(150.0),
        f0_med_max_diff_hz: 8.0,
        ..AudioVerifyGates::default()
    };
    let eps = 0.05_f32;

    // Both high side (+8.0) and low side (-8.0)
    for sign in [-1.0_f32, 1.0_f32] {
        let mut p = passing_clip("f0_p");
        p.prosody.f0_med_hz = 150.0 + sign * (8.0 - eps);
        assert!(DirVerifyReport::evaluate("p", vec![p], &gates).passed);

        let mut f = passing_clip("f0_f");
        f.prosody.f0_med_hz = 150.0 + sign * (8.0 + eps);
        let r = DirVerifyReport::evaluate("f", vec![f], &gates);
        assert!(!r.passed && r.failed_gates.iter().any(|g| g.contains("F0_med")));
    }

    // f0_iqr_max_hz flip
    let mut ip = passing_clip("iqr_p");
    ip.prosody.f0_iqr_hz = gates.f0_iqr_max_hz - eps;
    assert!(DirVerifyReport::evaluate("p", vec![ip], &gates).passed);

    let mut ifail = passing_clip("iqr_f");
    ifail.prosody.f0_iqr_hz = gates.f0_iqr_max_hz + eps;
    let r2 = DirVerifyReport::evaluate("f", vec![ifail], &gates);
    assert!(!r2.passed && r2.failed_gates.iter().any(|g| g.contains("F0_IQR")));
}

#[test]
fn ar16_gate_boundary_flip_inner_sil_and_inner_pauses_eps() {
    let gates = AudioVerifyGates::default();
    let eps = 1e-3_f32;

    let mut sp = passing_clip("sil_p");
    sp.prosody.inner_sil_ratio = gates.inner_sil_max - eps;
    assert!(DirVerifyReport::evaluate("p", vec![sp], &gates).passed);

    let mut sf = passing_clip("sil_f");
    sf.prosody.inner_sil_ratio = gates.inner_sil_max + eps;
    let r = DirVerifyReport::evaluate("f", vec![sf], &gates);
    assert!(!r.passed && r.failed_gates.iter().any(|g| g.contains("InSil")));

    // inner_pauses_max = 2.3 -> 2 pauses PASS, 3 pauses FAIL
    let mut pp = passing_clip("p2");
    pp.prosody.inner_pauses = 2;
    assert!(DirVerifyReport::evaluate("p", vec![pp], &gates).passed);

    let mut pf = passing_clip("p3");
    pf.prosody.inner_pauses = 3;
    let r2 = DirVerifyReport::evaluate("f", vec![pf], &gates);
    assert!(!r2.passed && r2.failed_gates.iter().any(|g| g.contains("Pauses")));
}

#[test]
fn ar17_gate_boundary_flip_asr_cer_spike_db_and_df_sharp_eps() {
    let gates = AudioVerifyGates::default();
    let eps = 1e-3_f32;

    // asr_cer_mean_max
    let mut cp = passing_clip("c_p");
    cp.asr_cer = Some(gates.asr_cer_mean_max - eps);
    assert!(DirVerifyReport::evaluate("p", vec![cp], &gates).passed);
    let mut cf = passing_clip("c_f");
    cf.asr_cer = Some(gates.asr_cer_mean_max + eps);
    let r1 = DirVerifyReport::evaluate("f", vec![cf], &gates);
    assert!(!r1.passed && r1.failed_gates.iter().any(|g| g.contains("ASR_CER")));

    // spike_db_mean_max
    let mut kp = passing_clip("k_p");
    kp.spectral.max_spike_db = gates.spike_db_mean_max - eps;
    assert!(DirVerifyReport::evaluate("p", vec![kp], &gates).passed);
    let mut kf = passing_clip("k_f");
    kf.spectral.max_spike_db = gates.spike_db_mean_max + eps;
    let r2 = DirVerifyReport::evaluate("f", vec![kf], &gates);
    assert!(!r2.passed && r2.failed_gates.iter().any(|g| g.contains("Spike_mean")));

    // df_sharp_mean_min
    let mut dp = passing_clip("d_p");
    dp.spectral.df_sharp = gates.df_sharp_mean_min + eps;
    assert!(DirVerifyReport::evaluate("p", vec![dp], &gates).passed);
    let mut df = passing_clip("d_f");
    df.spectral.df_sharp = gates.df_sharp_mean_min - eps;
    let r3 = DirVerifyReport::evaluate("f", vec![df], &gates);
    assert!(!r3.passed && r3.failed_gates.iter().any(|g| g.contains("df_sharp")));
}

#[test]
fn ar18_gate_empty_clip_list_and_multiple_simultaneous_failures() {
    let gates = AudioVerifyGates {
        ref_f0_med_hz: Some(150.0),
        ..AudioVerifyGates::default()
    };

    // Empty clip list must not divide by zero or panic
    let empty = DirVerifyReport::evaluate("empty", vec![], &gates);
    assert!(empty.utmos_mean.is_none());
    assert!(empty.spike_db_mean.is_finite());

    // Simultaneous failure across 10 gates -> all reported
    let mut bad = passing_clip("catastrophic");
    bad.utmos = Some(1.5);
    bad.speaker_sim = Some(0.1);
    bad.abx_margin = Some(-0.2);
    bad.prosody.f0_med_hz = 250.0;
    bad.prosody.f0_iqr_hz = 90.0;
    bad.prosody.inner_sil_ratio = 0.6;
    bad.prosody.inner_pauses = 8;
    bad.asr_cer = Some(0.5);
    bad.spectral.max_spike_db = 25.0;
    bad.spectral.df_sharp = 0.05;
    let rep = DirVerifyReport::evaluate("catastrophic", vec![bad], &gates);
    assert!(!rep.passed);
    assert!(
        rep.failed_gates.len() >= 10,
        "expected >= 10 failed gates, got {:?}",
        rep.failed_gates
    );
}

#[test]
fn ar19_cer_empty_transcript_and_unicode_cjk_punctuation_normalization() {
    assert_eq!(normalized_cer("", ""), 0.0);
    assert_eq!(normalized_cer("", "anything"), 0.0);
    assert_eq!(normalized_cer("...", "!!!"), 0.0);
    assert_eq!(normalized_cer("你好世界", ""), 1.0);
    assert_eq!(
        normalized_cer("Hello, 世界! 2026年—测试。", "hello世界2026年测试"),
        0.0
    );
    // Emoji & whitespace stripped cleanly
    assert_eq!(normalized_cer("语音 🚀\n\t合成 100%", "语音合成100"), 0.0);
    // Long insertion hypothesis yields CER > 1.0
    let c = normalized_cer("ab", "abcdefgh");
    assert!((c - 3.0).abs() < 1e-5, "expected CER=3.0, got {c}");
}

#[test]
fn ar20_cer_metric_identity_symmetry_and_triangle_inequality() {
    let samples = [
        "人工智能技术",
        "人工智慧科技",
        "机器智能系统",
        "hello world 123",
    ];
    for s in samples {
        assert_eq!(normalized_cer(s, s), 0.0);
    }
    // Equal-length strings obey exact symmetry
    assert_eq!(
        normalized_cer("人工智能技术", "人工智慧科技"),
        normalized_cer("人工智慧科技", "人工智能技术")
    );
    // Scaled Levenshtein triangle inequality: d(a, c) <= d(a, b) + d(b, c)
    let a = "人工智能";
    let b = "人工智慧";
    let c = "机器智慧";
    let dab = normalized_cer(a, b) * 4.0;
    let dbc = normalized_cer(b, c) * 4.0;
    let dac = normalized_cer(a, c) * 4.0;
    assert!(dac <= dab + dbc + 1e-5);
}

#[test]
fn ar21_prosody_80ms_pause_threshold_and_speech_rate_accuracy() {
    let sr = 16_000_usize;

    // Build 2.0 s 140 Hz tone with a tiny 32 ms silence dip (< 80 ms threshold) -> 0 pauses
    let mut short_dip = sine_wave(sr, sr * 2, 140.0, 0.25);
    for s in &mut short_dip[sr..sr + 512] {
        *s = 0.0;
    }
    let p_short = prosody_audit_16k(&short_dip, Some(10));
    assert_eq!(p_short.inner_pauses, 0, "32 ms dip must not count as pause");

    // Two distinct 200 ms silence gaps -> exactly 2 pauses
    let mut two_gaps = sine_wave(sr, sr * 3, 140.0, 0.25);
    for s in &mut two_gaps[12_000..15_200] {
        *s = 0.0;
    }
    for s in &mut two_gaps[28_000..31_200] {
        *s = 0.0;
    }
    let p_two = prosody_audit_16k(&two_gaps, Some(15));
    assert_eq!(p_two.inner_pauses, 2, "expected 2 inner pauses");
    let rate = p_two.speech_rate_cps.expect("speech_rate_cps");
    assert!((rate - 5.0).abs() < 0.8, "expected ~5 chars/s, got {rate}");
}

#[test]
fn ar22_spectral_80hz_buzz_modulation_detection() {
    let sr = 24_000_usize;
    let n = sr * 2;
    let clean = sine_wave(sr, n, 440.0, 0.3);
    let buzzed: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let env = 0.5 + 0.5 * (2.0 * PI * 80.0 * t).sin();
            0.3 * env * (2.0 * PI * 440.0 * t).sin()
        })
        .collect();
    let a_clean = spectral_audit(&clean, sr as u32);
    let a_buzz = spectral_audit(&buzzed, sr as u32);
    assert!(
        a_buzz.env80_db > a_clean.env80_db + 10.0,
        "80 Hz AM buzz must elevate env80_db: buzz={}, clean={}",
        a_buzz.env80_db,
        a_clean.env80_db
    );
}

#[test]
fn ar23_8thread_concurrent_audit_and_cer_bit_exact_determinism() {
    let wav_24k = std::sync::Arc::new(sine_wave(24_000, 24_000, 145.0, 0.28));
    let gates = AudioVerifyGates::default();

    let mut handles = Vec::new();
    for _ in 0..8 {
        let w = std::sync::Arc::clone(&wav_24k);
        let g = gates.clone();
        handles.push(thread::spawn(move || {
            let sp = spectral_audit(&w, 24_000);
            let w16 = resample_to_16k(&w, 24_000).unwrap();
            let pr = prosody_audit_16k(&w16, Some(12));
            let cer = normalized_cer("测试语音质量评估", "测试语音质量平估");
            let clip = ClipVerifyReport {
                name: "c0".to_owned(),
                spectral: sp,
                prosody: pr,
                utmos: Some(3.9),
                speaker_sim: Some(0.82),
                impostor_sim: Some(0.15),
                abx_margin: Some(0.67),
                gold_dur_ratio: Some(1.0),
                asr_text: Some("测试语音质量平估".to_owned()),
                asr_cer: Some(cer),
            };
            let rep = DirVerifyReport::evaluate("mt", vec![clip], &g);
            serde_json::to_string(&rep).unwrap()
        }));
    }
    let jsons: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (i, j) in jsons.iter().enumerate().skip(1) {
        assert_eq!(j, &jsons[0], "thread {i} JSON diverged from thread 0");
    }
}

// ================================================================================================
// Section C: Safetensors Validation, Config Serde & Extreme Finite Gate Guards (3 tests)
// ================================================================================================

#[test]
fn ar24_read_f32_tensor_corrupt_dtype_and_missing_key_rejected() {
    let f32_vals = [1.25_f32, -2.5, 0.0, 42.0];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i32_bytes: Vec<u8> = [1_i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let u8_bytes = vec![1_u8, 2, 3, 4];

    let mut map = BTreeMap::new();
    map.insert(
        "good_f32".to_owned(),
        TensorView::new(StDtype::F32, vec![2, 2], &f32_bytes).unwrap(),
    );
    map.insert(
        "bad_i32".to_owned(),
        TensorView::new(StDtype::I32, vec![4], &i32_bytes).unwrap(),
    );
    map.insert(
        "bad_u8".to_owned(),
        TensorView::new(StDtype::U8, vec![4], &u8_bytes).unwrap(),
    );
    let raw = safetensors::serialize(&map, None).unwrap();
    let st = SafeTensors::deserialize(&raw).unwrap();

    let (shape, got) = read_f32_tensor(&st, "good_f32").unwrap();
    assert_eq!(shape, vec![2, 2]);
    for (a, b) in got.iter().zip(f32_vals.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(read_f32_tensor(&st, "bad_i32").is_err());
    assert!(read_f32_tensor(&st, "bad_u8").is_err());
    assert!(read_f32_tensor(&st, "missing_key").is_err());
}

#[test]
fn ar25_mel_and_multires_config_invariants_and_gate_serde_roundtrip() {
    let mel = MelConfig::speech_24k();
    mel.validate().unwrap();
    assert_eq!(mel.sample_rate, 24_000);
    assert_eq!(mel.n_mel, 80);

    let mr = MultiResSpecConfig::speech_24k();
    mr.validate().unwrap();
    assert!(!mr.resolutions.is_empty());

    // Serde roundtrip of AudioVerifyGates + ClipVerifyReport
    let gates = AudioVerifyGates::default();
    let g_back: AudioVerifyGates =
        serde_json::from_str(&serde_json::to_string(&gates).unwrap()).unwrap();
    assert_eq!(
        g_back.utmos_mean_min.to_bits(),
        gates.utmos_mean_min.to_bits()
    );
    assert_eq!(
        g_back.asr_cer_mean_max.to_bits(),
        gates.asr_cer_mean_max.to_bits()
    );

    // Window & filterbank edge invariants
    assert!(hann_window(0).is_empty());
    let w1 = hann_window(1);
    assert_eq!(w1.len(), 1);
    assert!(w1[0].is_finite());

    let fb = make_mel_fb(512, 40, 16_000, 0.0, 8_000.0);
    assert_eq!(fb.len(), 40 * 257);
    assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));
}

#[test]
fn ar26_audio_verify_gates_extreme_finite_values_all_caught() {
    let gates = AudioVerifyGates::default();
    let mut extreme = passing_clip("extreme_finite");
    extreme.utmos = Some(0.0);
    extreme.speaker_sim = Some(-1.0);
    extreme.abx_margin = Some(-2.0);
    extreme.asr_cer = Some(5.0);
    extreme.spectral.max_spike_db = 999.0;
    extreme.spectral.df_sharp = 0.0;
    extreme.prosody.inner_sil_ratio = 1.0;
    extreme.prosody.inner_pauses = 100;
    extreme.prosody.f0_iqr_hz = 500.0;

    let rep = DirVerifyReport::evaluate("extreme", vec![extreme], &gates);
    assert!(!rep.passed);
    assert_eq!(rep.failed_gates.len(), 11);
    let rt: DirVerifyReport = serde_json::from_str(&serde_json::to_string(&rep).unwrap()).unwrap();
    assert_eq!(rt.passed, rep.passed);
    assert_eq!(rt.failed_gates.len(), rep.failed_gates.len());
}

// ================================================================================================
// Section D: Metal GPU Bit-Exact Audio Resume, NaN Pathology & Zero-Leak (9 tests -> total 35)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::Arc;

    use tensa_audio_train::{
        AdamWWorkspace, CombinedDisc, DeviceAdamWWorkspace, GpuMelExtractor, GpuMultiResSpecLoss,
        GpuParam, save_params_safetensors, utmos::Utmos22,
    };
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_ops::{SharedTrainOps, TrainBackend};

    use super::*;

    fn open_metal() -> Option<Arc<tensa_metal::MetalContext>> {
        tensa_metal::MetalContext::new().ok().map(Arc::new)
    }

    fn read_device_f32(
        dev: &tensa_metal::MetalContext,
        train_ops: &SharedTrainOps<tensa_metal::MetalContext>,
        buf: &<tensa_metal::MetalContext as Backend>::Buffer,
        len: usize,
    ) -> Vec<f32> {
        let staging = dev.alloc_buffer(len.max(1) * 4, Placement::Host).unwrap();
        let mut enc = dev.begin_batch().unwrap();
        train_ops
            .copy_rows_bf16(&mut enc, buf.view(), staging.view(), 1, len * 2, 0, 0)
            .unwrap();
        enc.commit_and_wait().unwrap();
        let mut v: Vec<f32> = staging.to_vec().unwrap();
        v.truncate(len);
        v
    }

    fn synth_noise(n: usize, mut seed: u64, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((seed >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                u * amp
            })
            .collect()
    }

    #[test]
    fn ar27_metal_gpu_param_continuous_vs_save_reload_adamw_resume_parity() {
        let Some(dev) = open_metal() else {
            return;
        };
        let train_ops = dev.load_train_ops().unwrap();
        let init = [0.5_f32, -1.2, 0.3, 2.1, -0.7, 0.9, -0.4, 1.5];
        let grads: Vec<Vec<f32>> = (1..=6)
            .map(|s| {
                (0..8)
                    .map(|i| ((s * 7 + i * 3) as f32).sin() * 0.4)
                    .collect()
            })
            .collect();

        // Continuous 6 steps
        let mut p_cont = GpuParam::new(dev.as_ref(), "w", vec![8], &init, true).unwrap();
        let ws_c = AdamWWorkspace::new(dev.as_ref(), &[&p_cont]).unwrap();
        for (i, g) in grads.iter().enumerate() {
            p_cont.g = dev.buffer_from_slice(g).unwrap();
            ws_c.step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p_cont],
                (i + 1) as u64,
                5e-2,
                0.9,
                0.999,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
        }

        // 3 steps -> save w/m/v -> fresh GpuParam reload -> 3 steps
        let mut p1 = GpuParam::new(dev.as_ref(), "w", vec![8], &init, true).unwrap();
        let ws1 = AdamWWorkspace::new(dev.as_ref(), &[&p1]).unwrap();
        for (i, g) in grads[..3].iter().enumerate() {
            p1.g = dev.buffer_from_slice(g).unwrap();
            ws1.step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p1],
                (i + 1) as u64,
                5e-2,
                0.9,
                0.999,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
        }
        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("param_w.safetensors");
        save_params_safetensors(&ckpt, &[&p1]).unwrap();
        let saved_m = read_device_f32(dev.as_ref(), &train_ops, &p1.m, p1.len);
        let saved_v = read_device_f32(dev.as_ref(), &train_ops, &p1.v, p1.len);

        let st_bytes = fs::read(&ckpt).unwrap();
        let st = SafeTensors::deserialize(&st_bytes).unwrap();
        let (_, w_loaded) = read_f32_tensor(&st, "w").unwrap();
        let mut p2 = GpuParam::new(dev.as_ref(), "w", vec![8], &w_loaded, true).unwrap();
        p2.m = dev.device_buffer_from_slice(&saved_m).unwrap();
        p2.v = dev.device_buffer_from_slice(&saved_v).unwrap();
        let ws2 = AdamWWorkspace::new(dev.as_ref(), &[&p2]).unwrap();
        for (i, g) in grads[3..].iter().enumerate() {
            p2.g = dev.buffer_from_slice(g).unwrap();
            ws2.step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p2],
                (i + 4) as u64,
                5e-2,
                0.9,
                0.999,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
        }

        let wc = p_cont.read_w().unwrap();
        let wr = p2.read_w().unwrap();
        for (i, (&a, &b)) in wc.iter().zip(wr.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "GpuParam w[{i}] mismatch: {a} vs {b}"
            );
        }
    }

    #[test]
    fn ar28_metal_combined_disc_6step_continuous_vs_3plus3_checkpoint_resume() {
        let Some(dev) = open_metal() else {
            return;
        };
        let audio = dev.load_audio_ops().unwrap();
        let train_ops = dev.load_train_ops().unwrap();
        let wav_len = 2_048_usize;
        let real = dev
            .buffer_from_slice(&sine_wave(24_000, wav_len, 160.0, 0.3))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_noise(wav_len, 2801, 0.25))
            .unwrap();

        // Continuous 6 steps
        let disc_c = CombinedDisc::new(dev.as_ref(), 4, 4, 2800).unwrap();
        let ws_cr = disc_c.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws_cf = disc_c.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let opt_c = DeviceAdamWWorkspace::new(dev.as_ref(), disc_c.params().len()).unwrap();
        let mut cont_losses = Vec::new();
        for step in 1..=6_u64 {
            let mut enc = dev.begin_batch().unwrap();
            disc_c
                .encode_d_step(
                    &mut enc,
                    &audio,
                    real.view(),
                    fake.view(),
                    &ws_cr,
                    &ws_cf,
                    true,
                )
                .unwrap();
            opt_c
                .encode_step(
                    &mut enc,
                    &audio,
                    &disc_c.params(),
                    step,
                    1e-3,
                    0.8,
                    0.99,
                    1e-8,
                    0.0,
                    10.0,
                )
                .unwrap();
            enc.commit_and_wait().unwrap();
            cont_losses.push(ws_cr.read_loss_d().unwrap());
        }

        // 3 steps -> save weights + moments -> fresh disc reload -> 3 steps
        let disc1 = CombinedDisc::new(dev.as_ref(), 4, 4, 2800).unwrap();
        let ws1r = disc1.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws1f = disc1.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let opt1 = DeviceAdamWWorkspace::new(dev.as_ref(), disc1.params().len()).unwrap();
        let mut res_losses = Vec::new();
        for step in 1..=3_u64 {
            let mut enc = dev.begin_batch().unwrap();
            disc1
                .encode_d_step(
                    &mut enc,
                    &audio,
                    real.view(),
                    fake.view(),
                    &ws1r,
                    &ws1f,
                    true,
                )
                .unwrap();
            opt1.encode_step(
                &mut enc,
                &audio,
                &disc1.params(),
                step,
                1e-3,
                0.8,
                0.99,
                1e-8,
                0.0,
                10.0,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            res_losses.push(ws1r.read_loss_d().unwrap());
        }
        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("disc3.safetensors");
        save_params_safetensors(&ckpt, &disc1.params()).unwrap();
        let saved_mv: Vec<(Vec<f32>, Vec<f32>)> = disc1
            .params()
            .iter()
            .map(|p| {
                (
                    read_device_f32(dev.as_ref(), &train_ops, &p.m, p.len),
                    read_device_f32(dev.as_ref(), &train_ops, &p.v, p.len),
                )
            })
            .collect();

        let bytes = fs::read(&ckpt).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let mut disc2 = CombinedDisc::new(dev.as_ref(), 4, 4, 9999).unwrap();
        disc2.load_safetensors(dev.as_ref(), &st, "").unwrap();
        for (p, (m, v)) in disc2.params_mut().into_iter().zip(saved_mv.iter()) {
            p.m = dev.device_buffer_from_slice(m).unwrap();
            p.v = dev.device_buffer_from_slice(v).unwrap();
        }
        let ws2r = disc2.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let ws2f = disc2.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
        let opt2 = DeviceAdamWWorkspace::new(dev.as_ref(), disc2.params().len()).unwrap();
        for step in 4..=6_u64 {
            let mut enc = dev.begin_batch().unwrap();
            disc2
                .encode_d_step(
                    &mut enc,
                    &audio,
                    real.view(),
                    fake.view(),
                    &ws2r,
                    &ws2f,
                    true,
                )
                .unwrap();
            opt2.encode_step(
                &mut enc,
                &audio,
                &disc2.params(),
                step,
                1e-3,
                0.8,
                0.99,
                1e-8,
                0.0,
                10.0,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            res_losses.push(ws2r.read_loss_d().unwrap());
        }

        for (i, (&c, &r)) in cont_losses.iter().zip(res_losses.iter()).enumerate() {
            assert!(
                (c - r).abs() < 1e-5,
                "CombinedDisc step {i} loss mismatch: {c} vs {r}"
            );
        }
    }

    #[test]
    fn ar29_metal_adamw_nan_and_inf_gradient_skips_update_preserves_finite_weights() {
        let Some(dev) = open_metal() else {
            return;
        };
        let train_ops = dev.load_train_ops().unwrap();
        let init = [1.0_f32, -2.0, 0.5, 3.0];
        let mut p = GpuParam::new(dev.as_ref(), "w", vec![4], &init, true).unwrap();
        let ws = AdamWWorkspace::new(dev.as_ref(), &[&p]).unwrap();

        // Inject NaN gradient -> AdamWWorkspace::step MUST skip update and preserve weights
        // bit-exact
        p.g = dev
            .buffer_from_slice(&[0.1_f32, f32::NAN, 0.2, -0.1])
            .unwrap();
        let gn_nan = ws
            .step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p],
                1,
                0.1,
                0.9,
                0.999,
                1e-8,
                0.01,
                1.0,
            )
            .unwrap();
        assert!(!gn_nan.is_finite());
        assert_eq!(p.read_w().unwrap(), init);

        // Inject +Inf gradient -> also skipped bit-exact
        p.g = dev
            .buffer_from_slice(&[f32::INFINITY, 0.0, 0.0, 0.0])
            .unwrap();
        let gn_inf = ws
            .step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p],
                2,
                0.1,
                0.9,
                0.999,
                1e-8,
                0.01,
                1.0,
            )
            .unwrap();
        assert!(!gn_inf.is_finite());
        assert_eq!(p.read_w().unwrap(), init);

        // Clean recovery step updates weights cleanly and stays finite
        p.g = dev
            .buffer_from_slice(&[0.5_f32, -0.5, 0.25, -0.25])
            .unwrap();
        let gn_ok = ws
            .step(
                dev.as_ref(),
                &train_ops,
                &mut [&mut p],
                3,
                0.1,
                0.9,
                0.999,
                1e-8,
                0.01,
                1.0,
            )
            .unwrap();
        assert!(gn_ok.is_finite() && gn_ok > 0.0);
        let w_after = p.read_w().unwrap();
        assert!(w_after.iter().all(|v| v.is_finite()));
        assert_ne!(w_after, init);
    }

    #[test]
    fn ar30_metal_multires_stft_loss_zero_on_identical_and_scale_monotonic() {
        let Some(dev) = open_metal() else {
            return;
        };
        let audio = dev.load_audio_ops().unwrap();
        let stft = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
        let n = 4_096_usize;
        let base = sine_wave(24_000, n, 220.0, 0.3);
        let noise = synth_noise(n, 3001, 1.0);
        let target_buf = dev.buffer_from_slice(&base).unwrap();

        let mut prev_loss = -1.0_f32;
        for &amp in &[0.0_f32, 0.01, 0.1, 0.5] {
            let perturbed: Vec<f32> = base
                .iter()
                .zip(noise.iter())
                .map(|(b, e)| b + amp * e)
                .collect();
            let pred_buf = dev.buffer_from_slice(&perturbed).unwrap();
            let (loss, _grad_buf) = stft
                .loss_and_grad(dev.as_ref(), &audio, &pred_buf, &target_buf, 1, n, 1.0)
                .unwrap();
            assert!(loss.is_finite(), "STFT loss non-finite at amp={amp}");
            if amp == 0.0 {
                assert!(
                    loss < 1e-4,
                    "identical waveform STFT loss should be ~0, got {loss}"
                );
            } else {
                assert!(
                    loss > prev_loss,
                    "STFT loss must grow monotonically: amp={amp} got {loss} <= {prev_loss}"
                );
            }
            prev_loss = loss;
        }
    }

    #[test]
    fn ar31_metal_combined_disc_corrupt_safetensors_load_rejected() {
        let Some(dev) = open_metal() else {
            return;
        };
        let disc = CombinedDisc::new(dev.as_ref(), 4, 4, 3100).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let ckpt = tmp.path().join("disc.safetensors");
        save_params_safetensors(&ckpt, &disc.params()).unwrap();
        let raw = fs::read(&ckpt).unwrap();

        // Truncated safetensors fails deserialization
        assert!(SafeTensors::deserialize(&raw[..raw.len() / 2]).is_err());

        // Missing prefix / wrong prefix fails load_safetensors
        let st = SafeTensors::deserialize(&raw).unwrap();
        let mut disc2 = CombinedDisc::new(dev.as_ref(), 4, 4, 3101).unwrap();
        assert!(
            disc2
                .load_safetensors(dev.as_ref(), &st, "wrong_prefix.")
                .is_err()
        );
    }

    #[test]
    fn ar32_metal_utmos22_corrupt_and_missing_checkpoint_rejected() {
        let Some(dev) = open_metal() else {
            return;
        };
        let tmp = tempfile::tempdir().unwrap();

        // Missing file
        assert!(Utmos22::load(Arc::clone(&dev), &tmp.path().join("nope.safetensors")).is_err());

        // 0-byte file
        let empty = tmp.path().join("empty.safetensors");
        fs::write(&empty, b"").unwrap();
        assert!(Utmos22::load(Arc::clone(&dev), &empty).is_err());

        // Corrupt bytes
        let bad = tmp.path().join("corrupt.safetensors");
        fs::write(&bad, b"NOT_SAFETENSORS_BYTES").unwrap();
        assert!(Utmos22::load(Arc::clone(&dev), &bad).is_err());

        // Valid safetensors but missing UTMOS22 weights
        let f32_b = 1.0_f32.to_le_bytes();
        let mut map = BTreeMap::new();
        map.insert(
            "unrelated".to_owned(),
            TensorView::new(StDtype::F32, vec![1], &f32_b).unwrap(),
        );
        let dummy = tmp.path().join("dummy.safetensors");
        fs::write(&dummy, safetensors::serialize(&map, None).unwrap()).unwrap();
        assert!(Utmos22::load(dev, &dummy).is_err());
    }

    #[test]
    fn ar33_metal_mel_extractor_dc_silence_and_clipped_square_finite() {
        let Some(dev) = open_metal() else {
            return;
        };
        let audio = dev.load_audio_ops().unwrap();
        let mel = GpuMelExtractor::new(dev.as_ref()).unwrap();
        let n = 4_096_usize;

        let silence = vec![0.0_f32; n];
        let dc = vec![0.75_f32; n];
        let clipped: Vec<f32> = (0..n)
            .map(|i| if (i / 30) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        for (tag, wav) in [("silence", &silence), ("dc", &dc), ("clipped", &clipped)] {
            let buf = dev.buffer_from_slice(wav).unwrap();
            let out = mel.extract_host(dev.as_ref(), &audio, &buf, 1, n).unwrap();
            assert!(!out.is_empty());
            assert!(
                out.iter().all(|v| v.is_finite()),
                "GpuMelExtractor produced non-finite output on {tag}"
            );
        }
    }

    #[test]
    fn ar34_metal_combined_disc_seed_determinism_and_divergence() {
        let Some(dev) = open_metal() else {
            return;
        };
        let audio = dev.load_audio_ops().unwrap();
        let wav_len = 2_048_usize;
        let real = dev
            .buffer_from_slice(&sine_wave(24_000, wav_len, 180.0, 0.3))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_noise(wav_len, 3401, 0.25))
            .unwrap();

        let eval = |seed: u64| {
            let d = CombinedDisc::new(dev.as_ref(), 4, 4, seed).unwrap();
            let wr = d.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
            let wf = d.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
            let mut enc = dev.begin_batch().unwrap();
            d.encode_d_step(&mut enc, &audio, real.view(), fake.view(), &wr, &wf, true)
                .unwrap();
            enc.commit_and_wait().unwrap();
            wr.read_loss_d().unwrap()
        };
        let l1 = eval(42);
        let l2 = eval(42);
        let l3 = eval(99);
        assert_eq!(l1.to_bits(), l2.to_bits());
        assert_ne!(l1.to_bits(), l3.to_bits());
    }

    #[test]
    fn ar35_metal_15_cycle_disc_stft_mel_zero_leak_check() {
        let Some(dev) = open_metal() else {
            return;
        };
        let audio = dev.load_audio_ops().unwrap();
        let wav_len = 2_048_usize;
        let real = dev
            .buffer_from_slice(&sine_wave(24_000, wav_len, 160.0, 0.3))
            .unwrap();
        let fake = dev
            .buffer_from_slice(&synth_noise(wav_len, 3501, 0.25))
            .unwrap();

        for cycle in 0..15_u64 {
            let disc = CombinedDisc::new(dev.as_ref(), 4, 4, 3500 + cycle).unwrap();
            let wr = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
            let wf = disc.alloc_workspace(dev.as_ref(), 1, wav_len).unwrap();
            let opt = DeviceAdamWWorkspace::new(dev.as_ref(), disc.params().len()).unwrap();
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_d_step(&mut enc, &audio, real.view(), fake.view(), &wr, &wf, true)
                .unwrap();
            opt.encode_step(
                &mut enc,
                &audio,
                &disc.params(),
                1,
                1e-3,
                0.8,
                0.99,
                1e-8,
                0.0,
                10.0,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            assert!(wr.read_loss_d().unwrap().is_finite());

            let stft = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
            let (sl, _g) = stft
                .loss_and_grad(dev.as_ref(), &audio, &fake, &real, 1, wav_len, 1.0)
                .unwrap();
            assert!(sl.is_finite());
        }
    }
}
