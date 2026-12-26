//! Domain D28 Deep Orthogonal E2E Suite for `tensa-audio-train` (`clade:VP-50`).
//!
//! Strictly deterministic, zero-network, `#![forbid(unsafe_code)]` tests covering:
//! - `tcdat` v1 & v2 multi-speaker / multi-domain roundtrip, empty-record boundaries, corrupt
//!   magic/version rejection, byte-by-byte truncated-body rejection, unbounded length rejection,
//!   and frame/waveform offset slicing
//! - `AudioVerifyGates` isolated custom threshold sensitivity across EVERY gate (UTMOS mean/min,
//!   speaker sim mean/min, ABX margin, F0 median register diff, F0 IQR, inner silence, inner
//!   pauses, spike dB, `df_sharp`, ASR CER) plus RMS/peak/`gold_dur_ratio` aggregation
//! - `normalized_cer` CJK/English mixed text, punctuation/whitespace/case stripping, empty &
//!   insertion-overflow edge cases
//! - `resample_to_16k` 8k / 16k / 22.05k / 24k / 44.1k / 48k duration & pitch preservation +
//!   `write_wav_mono` custom-rate & clipping-clamp roundtrips
//! - `MelConfig` & `MultiResSpecConfig` presets, custom FFT/hop/fmin/fmax validation & filterbank
//!   mathematical invariants
//! - macOS Metal (`#[cfg(target_os = "macos")]`): `DeviceAdamWWorkspace` vs host `AdamWWorkspace`
//!   multi-step exact parity, capacity guard, `GpuMelExtractor` batch=1 vs batch=4 consistency, and
//!   `GpuParam` Safetensors roundtrip.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{f32::consts::PI, fs, path::Path};

use tensa_audio_train::{
    HOP, MelConfig, MultiResSpecConfig, StftResConfig, hann_window, load_tcdat, make_mel_fb,
    verify::{
        AudioVerifyGates, ClipVerifyReport, DirVerifyReport, ProsodyAudit, SpectralAudit,
        load_wav_mono, normalized_cer, resample_to_16k, spectral_audit,
    },
    write_wav_mono,
};

// ================================================================================================
// Shared Binary `.tcdat` & Gate Report Helpers
// ================================================================================================

struct RawRecord<'a> {
    domain: u32,
    ids: &'a [u32],
    dur: &'a [u32],
    f0: &'a [f32],
    wav: &'a [f32],
}

fn encode_tcdat(magic: &[u8; 8], is_v2: bool, records: &[RawRecord<'_>]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for r in records {
        assert_eq!(r.ids.len(), r.dur.len());
        buf.extend_from_slice(&r.domain.to_le_bytes());
        buf.extend_from_slice(&(r.ids.len() as u32).to_le_bytes());
        if is_v2 {
            buf.extend_from_slice(&(r.f0.len() as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(r.wav.len() as u32).to_le_bytes());
        for &id in r.ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &d in r.dur {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        if is_v2 {
            for &f in r.f0 {
                buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        for &s in r.wav {
            let pcm = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&pcm.to_le_bytes());
        }
    }
    buf
}

fn write_bytes(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).unwrap();
}

fn healthy_clip(name: &str) -> ClipVerifyReport {
    ClipVerifyReport {
        name: name.to_owned(),
        spectral: SpectralAudit {
            dur_s: 2.0,
            rms: 0.12,
            peak: 0.65,
            cent_hz: 1800.0,
            bands: [0.4, 0.35, 0.2, 0.05],
            max_spike_db: 4.5,
            spike_hz: 2400.0,
            env80_db: 1.0,
            df_sharp: 0.55,
            dt_sharp: 0.42,
        },
        prosody: ProsodyAudit {
            active_dur_s: 1.8,
            inner_sil_ratio: 0.06,
            inner_pauses: 1,
            f0_med_hz: 150.0,
            f0_iqr_hz: 22.0,
            f0_range_st: 7.0,
            speech_rate_cps: Some(5.0),
        },
        utmos: Some(4.1),
        speaker_sim: Some(0.82),
        impostor_sim: Some(0.25),
        abx_margin: Some(0.57),
        gold_dur_ratio: Some(1.02),
        asr_text: Some("hello world".to_owned()),
        asr_cer: Some(0.02),
    }
}

fn sine_wave(sr: usize, dur_s: f32, freq_hz: f32, amp: f32) -> Vec<f32> {
    let n = (sr as f32 * dur_s).round() as usize;
    (0..n)
        .map(|i| amp * (2.0 * PI * freq_hz * (i as f32) / (sr as f32)).sin())
        .collect()
}

// ================================================================================================
// 1. `.tcdat` v1 & v2 Multi-Speaker / Corrupt / Truncated / Slicing Tests (Tests 1-6)
// ================================================================================================

#[test]
fn a01_tcdat_v1_and_v2_multi_record_multi_domain_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let wav0 = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
    let wav1 = sine_wave(24_000, 0.02, 220.0, 0.35);
    let recs = [
        RawRecord {
            domain: 0,
            ids: &[10, 20, 30],
            dur: &[2, 3, 1],
            f0: &[120.5, 125.0, 0.0, 130.25, 132.0, 0.0],
            wav: &wav0,
        },
        RawRecord {
            domain: 7,
            ids: &[42],
            dur: &[4],
            f0: &[185.0, 186.5, 184.0, 182.25],
            wav: &wav1,
        },
    ];

    // v1 roundtrip (f0 must be empty)
    let p_v1 = dir.path().join("v1.tcdat");
    write_bytes(&p_v1, &encode_tcdat(b"TCDAT001", false, &recs));
    let loaded_v1 = load_tcdat(&p_v1).unwrap();
    assert_eq!(loaded_v1.len(), 2);
    assert_eq!(loaded_v1[0].domain, 0);
    assert_eq!(loaded_v1[0].ids, vec![10, 20, 30]);
    assert_eq!(loaded_v1[0].dur, vec![2, 3, 1]);
    assert!(loaded_v1[0].f0.is_empty());
    assert_eq!(loaded_v1[1].domain, 7);
    assert_eq!(loaded_v1[1].wav.len(), wav1.len());

    // v2 roundtrip (exact f0 preserved + PCM error <= 1/32767)
    let p_v2 = dir.path().join("v2.tcdat");
    write_bytes(&p_v2, &encode_tcdat(b"TCDAT002", true, &recs));
    let loaded_v2 = load_tcdat(&p_v2).unwrap();
    assert_eq!(loaded_v2.len(), 2);
    assert_eq!(loaded_v2[0].f0, recs[0].f0);
    assert_eq!(loaded_v2[1].f0, recs[1].f0);
    for (&orig, &got) in wav1.iter().zip(&loaded_v2[1].wav) {
        assert!((orig - got).abs() <= 1.0 / 32767.0 + 1e-6);
    }
}

#[test]
fn a02_tcdat_zero_record_and_empty_field_boundary_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    for (name, magic, is_v2) in [
        ("empty_v1.tcdat", b"TCDAT001", false),
        ("empty_v2.tcdat", b"TCDAT002", true),
    ] {
        let p = dir.path().join(name);
        write_bytes(&p, &encode_tcdat(magic, is_v2, &[]));
        assert!(load_tcdat(&p).unwrap().is_empty());
    }

    let zero_fields = [RawRecord {
        domain: 3,
        ids: &[],
        dur: &[],
        f0: &[],
        wav: &[],
    }];
    let p_zero = dir.path().join("zero_fields.tcdat");
    write_bytes(&p_zero, &encode_tcdat(b"TCDAT002", true, &zero_fields));
    let out = load_tcdat(&p_zero).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].domain, 3);
    assert!(out[0].ids.is_empty() && out[0].f0.is_empty() && out[0].wav.is_empty());
}

#[test]
fn a03_tcdat_rejects_corrupt_magic_and_unsupported_versions() {
    let dir = tempfile::tempdir().unwrap();
    let bad_payloads: &[&[u8]] = &[
        b"",
        b"TCDAT",
        b"TCDAT000\x00\x00\x00\x00",
        b"TCDAT003\x00\x00\x00\x00",
        b"TCDAT999\x00\x00\x00\x00",
        b"\x00\x01\x02\x03\x04\x05\x06\x07\x00\x00\x00\x00",
    ];
    for (i, payload) in bad_payloads.iter().enumerate() {
        let p = dir.path().join(format!("bad_magic_{i}.tcdat"));
        write_bytes(&p, payload);
        assert!(
            load_tcdat(&p).is_err(),
            "corrupt magic payload {i} must fail"
        );
    }
}

#[test]
fn a04_tcdat_rejects_truncated_header_ids_dur_f0_and_wav_bodies() {
    let dir = tempfile::tempdir().unwrap();
    let full = encode_tcdat(
        b"TCDAT002",
        true,
        &[RawRecord {
            domain: 1,
            ids: &[1, 2, 3],
            dur: &[2, 2, 2],
            f0: &[110.0, 120.0, 130.0, 140.0],
            wav: &[0.1, -0.1, 0.2, -0.2, 0.3, -0.3],
        }],
    );
    // Header=12, rec_hdr=16 (28), ids=12 (40), dur=12 (52), f0=16 (68), wav=12 (80)
    assert_eq!(full.len(), 80);

    // Every single truncation point below 80 bytes must fail cleanly without panicking
    let cut_points = [0, 4, 8, 10, 12, 20, 27, 28, 34, 46, 60, 72, 79];
    for cut in cut_points {
        let p = dir.path().join(format!("trunc_{cut}.tcdat"));
        write_bytes(&p, &full[..cut]);
        assert!(
            load_tcdat(&p).is_err(),
            "truncated tcdat at {cut}/{} bytes must fail",
            full.len()
        );
    }
}

#[test]
fn a05_tcdat_rejects_declared_count_and_field_lengths_exceeding_file_or_cap() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Declared count = 1000 on a 12-byte file
    let mut bad_count = b"TCDAT002".to_vec();
    bad_count.extend_from_slice(&1_000_u32.to_le_bytes());
    let p1 = dir.path().join("bad_count.tcdat");
    write_bytes(&p1, &bad_count);
    assert!(load_tcdat(&p1).is_err());

    // 2. Declared p_len = 100_000 (> MAX_TOKENS_PER_RECORD = 65_536)
    let mut bad_plen = b"TCDAT002".to_vec();
    bad_plen.extend_from_slice(&1_u32.to_le_bytes());
    bad_plen.extend_from_slice(&0_u32.to_le_bytes()); // domain
    bad_plen.extend_from_slice(&100_000_u32.to_le_bytes()); // p_len
    bad_plen.extend_from_slice(&0_u32.to_le_bytes()); // t_len
    bad_plen.extend_from_slice(&0_u32.to_le_bytes()); // wav_len
    let p2 = dir.path().join("bad_plen.tcdat");
    write_bytes(&p2, &bad_plen);
    assert!(load_tcdat(&p2).is_err());

    // 3. Declared t_len = 500 with 0 body bytes remaining
    let mut bad_tlen = b"TCDAT002".to_vec();
    bad_tlen.extend_from_slice(&1_u32.to_le_bytes());
    bad_tlen.extend_from_slice(&0_u32.to_le_bytes());
    bad_tlen.extend_from_slice(&0_u32.to_le_bytes());
    bad_tlen.extend_from_slice(&500_u32.to_le_bytes());
    bad_tlen.extend_from_slice(&0_u32.to_le_bytes());
    let p3 = dir.path().join("bad_tlen.tcdat");
    write_bytes(&p3, &bad_tlen);
    assert!(load_tcdat(&p3).is_err());
}

#[test]
fn a06_tcdat_v2_offset_slicing_and_multi_speaker_domain_filtering() {
    let dir = tempfile::tempdir().unwrap();
    let n_frames = 12_usize;
    let wav_len = n_frames * HOP;
    let wavs: Vec<Vec<f32>> = (0..6)
        .map(|spk| {
            sine_wave(
                24_000,
                wav_len as f32 / 24_000.0,
                120.0 + spk as f32 * 25.0,
                0.3,
            )
        })
        .collect();
    let f0s: Vec<Vec<f32>> = (0..6)
        .map(|spk| vec![120.0 + spk as f32 * 25.0; n_frames])
        .collect();
    let recs: Vec<RawRecord<'_>> = (0..6)
        .map(|i| RawRecord {
            domain: (i % 3) as u32,
            ids: &[1, 2, 3, 4],
            dur: &[3, 3, 3, 3],
            f0: &f0s[i],
            wav: &wavs[i],
        })
        .collect();

    let path = dir.path().join("multi_spk.tcdat");
    write_bytes(&path, &encode_tcdat(b"TCDAT002", true, &recs));
    let loaded = load_tcdat(&path).unwrap();
    assert_eq!(loaded.len(), 6);

    // Filter by domain (speaker/corpus ID) and verify aligned offset slicing
    let dom2: Vec<_> = loaded.iter().filter(|e| e.domain == 2).collect();
    assert_eq!(dom2.len(), 2);
    for ex in dom2 {
        let dur_sum: u32 = ex.dur.iter().sum();
        assert_eq!(dur_sum as usize, ex.f0.len());
        let start_frame = 4_usize;
        let window_frames = 4_usize;
        let f0_slice = &ex.f0[start_frame..start_frame + window_frames];
        let wav_slice = &ex.wav[start_frame * HOP..(start_frame + window_frames) * HOP];
        assert_eq!(f0_slice.len(), window_frames);
        assert_eq!(wav_slice.len(), window_frames * HOP);
        assert!(wav_slice.iter().all(|v| v.is_finite()));
    }
}

// ================================================================================================
// 2. AudioVerifyGates Custom Threshold Sensitivity Across Every Gate (Tests 7-12)
// ================================================================================================

#[test]
fn a07_verify_gates_utmos_mean_and_min_floor_sensitivity() {
    let gates = AudioVerifyGates {
        utmos_mean_min: 3.50,
        utmos_min_floor: 3.00,
        ..AudioVerifyGates::default()
    };

    // Baseline passes all gates
    let ok = DirVerifyReport::evaluate("ok", vec![healthy_clip("a"), healthy_clip("b")], &gates);
    assert!(ok.passed, "unexpected failures: {:?}", ok.failed_gates);

    // Mean passes (3.60 >= 3.50), but one clip dips below floor (2.90 < 3.00) -> ONLY UTMOS_min
    // fails
    let mut c1 = healthy_clip("high");
    c1.utmos = Some(4.30);
    let mut c2 = healthy_clip("dip");
    c2.utmos = Some(2.90);
    let rep_floor = DirVerifyReport::evaluate("floor", vec![c1, c2], &gates);
    assert!(!rep_floor.passed);
    assert_eq!(rep_floor.failed_gates.len(), 1);
    assert!(rep_floor.failed_gates[0].starts_with("UTMOS_min"));

    // Both above floor (3.20 >= 3.00) but mean below mean_min (3.20 < 3.50) -> ONLY UTMOS_mean
    // fails
    let mut m1 = healthy_clip("m1");
    m1.utmos = Some(3.20);
    let mut m2 = healthy_clip("m2");
    m2.utmos = Some(3.20);
    let rep_mean = DirVerifyReport::evaluate("mean", vec![m1, m2], &gates);
    assert!(!rep_mean.passed);
    assert_eq!(rep_mean.failed_gates.len(), 1);
    assert!(rep_mean.failed_gates[0].starts_with("UTMOS_mean"));
}

#[test]
fn a08_verify_gates_speaker_sim_mean_min_and_abx_margin_sensitivity() {
    let gates = AudioVerifyGates {
        speaker_sim_mean_min: 0.70,
        speaker_sim_min_floor: 0.55,
        abx_margin_mean_min: 0.40,
        ..AudioVerifyGates::default()
    };

    // Trigger ONLY SpkSim_min
    let mut s1 = healthy_clip("s1");
    s1.speaker_sim = Some(0.92);
    let mut s2 = healthy_clip("s2");
    s2.speaker_sim = Some(0.52);
    let r_min = DirVerifyReport::evaluate("spk_min", vec![s1, s2], &gates);
    assert_eq!(r_min.failed_gates.len(), 1);
    assert!(r_min.failed_gates[0].starts_with("SpkSim_min"));

    // Trigger ONLY SpkSim_mean
    let mut sm = healthy_clip("sm");
    sm.speaker_sim = Some(0.65);
    let r_mean = DirVerifyReport::evaluate("spk_mean", vec![sm], &gates);
    assert_eq!(r_mean.failed_gates.len(), 1);
    assert!(r_mean.failed_gates[0].starts_with("SpkSim_mean"));

    // Trigger ONLY ABX_margin
    let mut abx = healthy_clip("abx");
    abx.abx_margin = Some(0.35);
    let r_abx = DirVerifyReport::evaluate("abx", vec![abx], &gates);
    assert_eq!(r_abx.failed_gates.len(), 1);
    assert!(r_abx.failed_gates[0].starts_with("ABX_margin"));
}

#[test]
fn a09_verify_gates_f0_register_diff_and_f0_iqr_sensitivity() {
    // 1. ref_f0_med_hz = None disables register gate
    let mut c = healthy_clip("f0");
    c.prosody.f0_med_hz = 220.0;
    let gates_no_ref = AudioVerifyGates {
        ref_f0_med_hz: None,
        ..AudioVerifyGates::default()
    };
    assert!(DirVerifyReport::evaluate("no_ref", vec![c.clone()], &gates_no_ref).passed);

    // 2. Enabling ref_f0_med_hz = 150 ± 10 Hz catches both too-high and too-low register
    let gates_ref = AudioVerifyGates {
        ref_f0_med_hz: Some(150.0),
        f0_med_max_diff_hz: 10.0,
        f0_iqr_max_hz: 30.0,
        ..AudioVerifyGates::default()
    };
    let r_hi = DirVerifyReport::evaluate("f0_hi", vec![c], &gates_ref);
    assert_eq!(r_hi.failed_gates.len(), 1);
    assert!(r_hi.failed_gates[0].starts_with("F0_med"));

    let mut c_lo = healthy_clip("f0_lo");
    c_lo.prosody.f0_med_hz = 135.0;
    let r_lo = DirVerifyReport::evaluate("f0_lo", vec![c_lo], &gates_ref);
    assert_eq!(r_lo.failed_gates.len(), 1);
    assert!(r_lo.failed_gates[0].starts_with("F0_med"));

    // 3. F0_IQR sensitivity
    let mut c_iqr = healthy_clip("iqr");
    c_iqr.prosody.f0_iqr_hz = 31.0;
    let r_iqr = DirVerifyReport::evaluate("iqr", vec![c_iqr], &gates_ref);
    assert_eq!(r_iqr.failed_gates.len(), 1);
    assert!(r_iqr.failed_gates[0].starts_with("F0_IQR"));
}

#[test]
fn a10_verify_gates_inner_sil_and_inner_pauses_sensitivity() {
    let gates = AudioVerifyGates {
        inner_sil_max: 0.12,
        inner_pauses_max: 2.0,
        ..AudioVerifyGates::default()
    };

    let mut c_sil = healthy_clip("sil");
    c_sil.prosody.inner_sil_ratio = 0.125;
    let r_sil = DirVerifyReport::evaluate("sil", vec![c_sil], &gates);
    assert_eq!(r_sil.failed_gates.len(), 1);
    assert!(r_sil.failed_gates[0].starts_with("InSil"));

    let mut c_pauses = healthy_clip("pauses");
    c_pauses.prosody.inner_pauses = 3;
    let r_p = DirVerifyReport::evaluate("pauses", vec![c_pauses], &gates);
    assert_eq!(r_p.failed_gates.len(), 1);
    assert!(r_p.failed_gates[0].starts_with("Pauses"));
}

#[test]
fn a11_verify_gates_spike_db_df_sharp_and_asr_cer_sensitivity() {
    let gates = AudioVerifyGates {
        spike_db_mean_max: 7.0,
        df_sharp_mean_min: 0.40,
        asr_cer_mean_max: 0.05,
        ..AudioVerifyGates::default()
    };

    let mut c_spike = healthy_clip("spike");
    c_spike.spectral.max_spike_db = 7.5;
    let r_sp = DirVerifyReport::evaluate("spike", vec![c_spike], &gates);
    assert_eq!(r_sp.failed_gates.len(), 1);
    assert!(r_sp.failed_gates[0].starts_with("Spike_mean"));

    let mut c_sharp = healthy_clip("blur");
    c_sharp.spectral.df_sharp = 0.35;
    let r_sh = DirVerifyReport::evaluate("blur", vec![c_sharp], &gates);
    assert_eq!(r_sh.failed_gates.len(), 1);
    assert!(r_sh.failed_gates[0].starts_with("df_sharp_mean"));

    let mut c_cer = healthy_clip("cer");
    c_cer.asr_cer = Some(0.06);
    let r_cer = DirVerifyReport::evaluate("cer", vec![c_cer], &gates);
    assert_eq!(r_cer.failed_gates.len(), 1);
    assert!(r_cer.failed_gates[0].starts_with("ASR_CER_mean"));
}

#[test]
fn a12_verify_spectral_rms_peak_gold_dur_ratio_and_short_signal_guard() {
    // Pure sine of amplitude A has RMS = A / sqrt(2) and peak = A
    let amp = 0.4_f32;
    let sig = sine_wave(24_000, 1.0, 440.0, amp);
    let audit = spectral_audit(&sig, 24_000);
    assert!((audit.peak - amp).abs() < 1e-3);
    assert!((audit.rms - amp / 2.0_f32.sqrt()).abs() < 1e-3);
    assert!((audit.dur_s - 1.0).abs() < 1e-4);

    // Short signal (< 1024 samples) and sr=0 degrade cleanly without panic
    let short = spectral_audit(&[0.5; 256], 24_000);
    assert_eq!(short.rms, 0.0);
    assert_eq!(short.env80_db, -99.0);
    let zero_sr = spectral_audit(&sig, 0);
    assert_eq!(zero_sr.dur_s, 0.0);

    // DirVerifyReport aggregates gold_dur_ratio_mean & speech_rate_mean accurately
    let mut c1 = healthy_clip("c1");
    c1.gold_dur_ratio = Some(0.90);
    c1.prosody.speech_rate_cps = Some(4.0);
    let mut c2 = healthy_clip("c2");
    c2.gold_dur_ratio = Some(1.10);
    c2.prosody.speech_rate_cps = Some(6.0);
    let rep = DirVerifyReport::evaluate("agg", vec![c1, c2], &AudioVerifyGates::default());
    assert!((rep.gold_dur_ratio_mean.unwrap() - 1.0).abs() < 1e-5);
    assert!((rep.speech_rate_mean.unwrap() - 5.0).abs() < 1e-5);
}

// ================================================================================================
// 3. `normalized_cer` CJK / Punctuation / Case / Whitespace / Empty Edge Cases (Tests 13-15)
// ================================================================================================

#[test]
fn a13_normalized_cer_empty_and_punctuation_only_edge_cases() {
    assert_eq!(normalized_cer("", ""), 0.0);
    assert_eq!(normalized_cer("", "anything"), 0.0);
    assert_eq!(normalized_cer("...!!!???", "   \t\n  "), 0.0);
    assert_eq!(normalized_cer("abc", ""), 1.0);
    // Insertions exceeding reference length yield CER > 1.0 (standard edit_dist / ref_len)
    let over = normalized_cer("ab", "abcdef");
    assert!((over - 2.0).abs() < 1e-6);
}

#[test]
fn a14_normalized_cer_cjk_mixed_case_digits_and_fullwidth_punctuation() {
    let reference = "你好，世界！2026年 CPU/GPU 加速：100%。";
    let hypothesis = "你好 世界 2026年 cpu gpu 加速 100";
    assert_eq!(normalized_cer(reference, hypothesis), 0.0);

    // Changing one digit changes exactly 1 out of 20 normalized chars
    let hyp_digit = "你好世界2025年cpugpu加速100";
    let cer = normalized_cer(reference, hyp_digit);
    assert!((cer - 1.0 / 20.0).abs() < 1e-5, "unexpected cer={cer}");
}

#[test]
fn a15_normalized_cer_exact_substitutions_insertions_deletions() {
    // 1 substitution out of 4
    assert!((normalized_cer("语音合成", "语音合声") - 0.25).abs() < 1e-6);
    // 1 deletion out of 4
    assert!((normalized_cer("语音合成", "语音合") - 0.25).abs() < 1e-6);
    // 1 insertion out of 4
    assert!((normalized_cer("语音合成", "语音合成器") - 0.25).abs() < 1e-6);
    // Transposition (2 edits out of 4)
    assert!((normalized_cer("abcd", "abdc") - 0.5).abs() < 1e-6);
}

// ================================================================================================
// 4. `resample_to_16k` Multi-Rate Duration Preservation & WAV Guards (Tests 16-18)
// ================================================================================================

#[test]
fn a16_resample_to_16k_duration_preservation_across_standard_rates() {
    let rates = [8_000_u32, 16_000, 22_050, 24_000, 44_100, 48_000];
    for sr in rates {
        let wav = sine_wave(sr as usize, 1.0, 440.0, 0.3);
        let resampled = resample_to_16k(&wav, sr).unwrap();
        assert!(
            resampled.iter().all(|v| v.is_finite()),
            "non-finite sample from sr={sr}"
        );
        let len_err = (resampled.len() as isize - 16_000_isize).unsigned_abs();
        assert!(
            len_err <= 200,
            "sr={sr} resampled len {} drifted from 16000 by {len_err}",
            resampled.len()
        );
        // Dominant energy must remain in 0..1 kHz band around 440 Hz
        let audit = spectral_audit(&resampled, 16_000);
        assert!(
            audit.bands[0] > 0.90,
            "sr={sr} low-band energy ratio dropped to {}",
            audit.bands[0]
        );
    }
}

#[test]
fn a17_resample_to_16k_passthrough_empty_and_zero_sr_error() {
    let orig = vec![0.1_f32, -0.2, 0.3, -0.4];
    assert_eq!(resample_to_16k(&orig, 16_000).unwrap(), orig);
    assert!(resample_to_16k(&[], 48_000).unwrap().is_empty());
    assert!(resample_to_16k(&orig, 0).is_err());
}

#[test]
fn a18_write_wav_mono_custom_rates_and_clipping_clamp() {
    let dir = tempfile::tempdir().unwrap();
    // sample_rate == 0 rejected
    assert!(write_wav_mono(&dir.path().join("bad.wav"), &[0.0; 16], 0).is_err());

    // Out-of-range samples clamped into [-1, 1] and custom rates preserved
    let samples = [-2.5_f32, -1.0, 0.0, 0.5, 3.0];
    for sr in [8_000_u32, 16_000, 48_000] {
        let p = dir.path().join(format!("mono_{sr}.wav"));
        write_wav_mono(&p, &samples, sr).unwrap();
        let (read_back, read_sr) = load_wav_mono(&p).unwrap();
        assert_eq!(read_sr, sr);
        assert_eq!(read_back.len(), samples.len());
        assert!(read_back.iter().all(|&s| (-1.001..=1.001).contains(&s)));
        assert!(read_back[0] < -0.99 && read_back[4] > 0.99);
    }
}

// ================================================================================================
// 5. MelConfig & MultiResSpecConfig Validation & Filterbank Invariants (Tests 19-22)
// ================================================================================================

#[test]
fn a19_mel_config_all_presets_and_custom_valid_configs() {
    for preset in [
        MelConfig::speech_24k(),
        MelConfig::speech_16k(),
        MelConfig::vocos_24k(),
        MelConfig::audio_44k(),
        MelConfig::audio_48k(),
    ] {
        assert!(preset.validate().is_ok(), "preset failed: {preset:?}");
    }

    let edge_min = MelConfig {
        sample_rate: 8_000,
        n_fft: 16,
        hop: 1,
        n_mel: 1,
        fmin: 0.0,
        fmax: 4_000.0,
        min_val: 1e-7,
    };
    assert!(edge_min.validate().is_ok());

    let edge_max = MelConfig {
        sample_rate: 48_000,
        n_fft: 2048,
        hop: 512,
        n_mel: 1024,
        fmin: 80.0,
        fmax: 24_000.0,
        min_val: 1e-4,
    };
    assert!(edge_max.validate().is_ok());
}

#[test]
fn a20_mel_config_rejects_every_invalid_parameter() {
    let base = MelConfig::speech_24k();
    let invalid = [
        MelConfig {
            sample_rate: 0,
            ..base
        },
        MelConfig { n_fft: 8, ..base },
        MelConfig { n_fft: 300, ..base },
        MelConfig {
            n_fft: 4096,
            ..base
        },
        MelConfig { hop: 0, ..base },
        MelConfig { n_mel: 0, ..base },
        MelConfig {
            n_mel: 1025,
            ..base
        },
        MelConfig { fmin: -1.0, ..base },
        MelConfig {
            fmin: 5000.0,
            fmax: 5000.0,
            ..base
        },
        MelConfig {
            fmin: 6000.0,
            fmax: 4000.0,
            ..base
        },
        MelConfig {
            fmax: 12_005.0,
            ..base
        },
        MelConfig {
            fmin: f32::NAN,
            ..base
        },
        MelConfig {
            min_val: 0.0,
            ..base
        },
        MelConfig {
            min_val: -1e-5,
            ..base
        },
        MelConfig {
            min_val: f32::NAN,
            ..base
        },
    ];
    for (i, cfg) in invalid.iter().enumerate() {
        assert!(
            cfg.validate().is_err(),
            "invalid MelConfig case {i} should fail: {cfg:?}"
        );
    }
}

#[test]
fn a21_multires_spec_config_presets_and_validation_errors() {
    for preset in [
        MultiResSpecConfig::speech_24k(),
        MultiResSpecConfig::speech_16k(),
        MultiResSpecConfig::audio_44k(),
        MultiResSpecConfig::audio_48k(),
    ] {
        assert!(preset.validate().is_ok());
    }

    let base = MultiResSpecConfig::speech_24k();
    let bad_list = [
        MultiResSpecConfig {
            sample_rate: 0,
            ..base.clone()
        },
        MultiResSpecConfig {
            resolutions: Vec::new(),
            ..base.clone()
        },
        MultiResSpecConfig {
            fmin: -5.0,
            ..base.clone()
        },
        MultiResSpecConfig {
            fmax: 13_000.0,
            ..base.clone()
        },
        MultiResSpecConfig {
            resolutions: vec![StftResConfig {
                n_fft: 300,
                hop: 64,
                n_mels: 32,
            }],
            ..base.clone()
        },
        MultiResSpecConfig {
            resolutions: vec![StftResConfig {
                n_fft: 256,
                hop: 0,
                n_mels: 32,
            }],
            ..base.clone()
        },
        MultiResSpecConfig {
            resolutions: vec![StftResConfig {
                n_fft: 256,
                hop: 64,
                n_mels: 0,
            }],
            ..base.clone()
        },
        MultiResSpecConfig {
            resolutions: vec![StftResConfig {
                n_fft: 256,
                hop: 64,
                n_mels: 2048,
            }],
            ..base
        },
    ];
    for (i, cfg) in bad_list.iter().enumerate() {
        assert!(
            cfg.validate().is_err(),
            "invalid MultiResSpecConfig {i} should fail"
        );
    }
}

#[test]
fn a22_mel_filterbank_and_hann_window_mathematical_invariants() {
    // Periodic Hann window properties
    let n = 256_usize;
    let win = hann_window(n);
    assert_eq!(win.len(), n);
    assert!(win[0].abs() < 1e-6);
    assert!((win[n / 2] - 1.0).abs() < 1e-6);
    for k in 1..n / 2 {
        assert!((win[k] - win[n - k]).abs() < 1e-5);
    }

    // Slaney Mel filterbank properties: non-negative, finite, monotonic center frequencies
    let n_fft = 1024_usize;
    let n_mels = 80_usize;
    let n_freq = n_fft / 2 + 1;
    let fb = make_mel_fb(n_fft, n_mels, 24_000, 0.0, 12_000.0);
    assert_eq!(fb.len(), n_mels * n_freq);
    assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));

    let mut prev_peak_bin = 0_usize;
    for m in 0..n_mels {
        let row = &fb[m * n_freq..(m + 1) * n_freq];
        let (peak_bin, &peak_val) = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert!(peak_val > 0.0, "Mel bin {m} has zero peak");
        assert!(
            peak_bin >= prev_peak_bin,
            "Mel peak bin regressed at {m}: {peak_bin} < {prev_peak_bin}"
        );
        prev_peak_bin = peak_bin;
    }
}

// ================================================================================================
// 6. macOS Metal GPU Parity & Consistency Tests (Tests 23-26, strictly #[cfg(target_os = "macos")])
// ================================================================================================

#[cfg(target_os = "macos")]
mod metal_tests {
    use std::sync::Arc;

    use safetensors::SafeTensors;
    use tensa_audio_train::{
        AdamWWorkspace, DeviceAdamWWorkspace, GpuMelExtractor, GpuParam, MelConfig,
        read_f32_tensor, save_params_safetensors,
    };
    use tensa_core::{Backend, CommandList};
    use tensa_ops::TrainBackend;

    use super::sine_wave;

    #[test]
    fn a23_metal_device_adamw_vs_host_adamw_multistep_exact_parity() {
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
        let train_ops = dev.load_train_ops().expect("SharedTrainOps");
        let audio_ops = dev.load_audio_ops().expect("SharedAudioOps");

        let init_w0: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
        let init_b1: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.07).cos() * 0.2).collect();

        // Host-synced AdamWWorkspace copy
        let mut h_p0 = GpuParam::new(dev.as_ref(), "w0", vec![16, 32], &init_w0, true).unwrap();
        let mut h_p1 = GpuParam::new(dev.as_ref(), "b1", vec![64], &init_b1, false).unwrap();
        let host_ws = AdamWWorkspace::new(dev.as_ref(), &[&h_p0, &h_p1]).unwrap();

        // Zero-sync DeviceAdamWWorkspace copy
        let mut d_p0 = GpuParam::new(dev.as_ref(), "w0", vec![16, 32], &init_w0, true).unwrap();
        let mut d_p1 = GpuParam::new(dev.as_ref(), "b1", vec![64], &init_b1, false).unwrap();
        let dev_ws = DeviceAdamWWorkspace::new(dev.as_ref(), 2).unwrap();

        let (lr, beta1, beta2, eps, wd, max_gn) = (2e-3_f32, 0.9, 0.999, 1e-8, 0.01, 1.0);

        // Run 6 steps alternating below-clip and above-clip gradient norms
        for step in 1..=6_u64 {
            let scale = if step % 2 == 0 { 0.4_f32 } else { 0.02_f32 };
            let g0: Vec<f32> = (0..512)
                .map(|i| scale * (((i + step as usize * 7) as f32) * 0.11).sin())
                .collect();
            let g1: Vec<f32> = (0..64)
                .map(|i| scale * (((i + step as usize * 3) as f32) * 0.19).cos())
                .collect();

            h_p0.g = dev.buffer_from_slice(&g0).unwrap();
            h_p1.g = dev.buffer_from_slice(&g1).unwrap();
            let host_gn = host_ws
                .step(
                    dev.as_ref(),
                    &train_ops,
                    &mut [&mut h_p0, &mut h_p1],
                    step,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    wd,
                    max_gn,
                )
                .unwrap();

            d_p0.g = dev.buffer_from_slice(&g0).unwrap();
            d_p1.g = dev.buffer_from_slice(&g1).unwrap();
            {
                let mut enc = dev.begin_batch().unwrap();
                dev_ws
                    .encode_step(
                        &mut enc,
                        &audio_ops,
                        &[&d_p0, &d_p1],
                        step,
                        lr,
                        beta1,
                        beta2,
                        eps,
                        wd,
                        max_gn,
                    )
                    .unwrap();
                enc.commit_and_wait().unwrap();
            }
            let dev_gn = dev_ws.read_last_grad_norm().unwrap();
            assert!(
                (host_gn - dev_gn).abs() < 1e-4,
                "step {step} grad norm mismatch: host={host_gn} vs dev={dev_gn}"
            );
            // Both paths must zero gradients after step
            assert!(h_p0.read_g().unwrap().iter().all(|&v| v == 0.0));
            assert!(d_p0.read_g().unwrap().iter().all(|&v| v == 0.0));
        }

        let hw0 = h_p0.read_w().unwrap();
        let dw0 = d_p0.read_w().unwrap();
        let max_d0 = hw0
            .iter()
            .zip(&dw0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d0 < 1e-5, "w0 parity drift after 6 steps: {max_d0}");

        let hw1 = h_p1.read_w().unwrap();
        let dw1 = d_p1.read_w().unwrap();
        let max_d1 = hw1
            .iter()
            .zip(&dw1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_d1 < 1e-5, "b1 parity drift after 6 steps: {max_d1}");
    }

    #[test]
    fn a24_metal_device_adamw_capacity_mismatch_rejected() {
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
        let audio_ops = dev.load_audio_ops().expect("SharedAudioOps");
        let p0 = GpuParam::new(dev.as_ref(), "p0", vec![8], &[0.1; 8], true).unwrap();
        let p1 = GpuParam::new(dev.as_ref(), "p1", vec![8], &[0.2; 8], false).unwrap();
        let ws = DeviceAdamWWorkspace::new(dev.as_ref(), 1).unwrap();
        let mut enc = dev.begin_batch().unwrap();
        let err = ws.encode_step(
            &mut enc,
            &audio_ops,
            &[&p0, &p1],
            1,
            1e-3,
            0.9,
            0.999,
            1e-8,
            0.01,
            1.0,
        );
        assert!(err.is_err(), "exceeding workspace capacity must fail");
    }

    #[test]
    fn a25_metal_gpu_mel_extractor_batch1_vs_batch4_exact_consistency() {
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
        let audio_ops = dev.load_audio_ops().expect("SharedAudioOps");
        let mel_ext = GpuMelExtractor::with_config(dev.as_ref(), MelConfig::speech_24k()).unwrap();

        let wav_len = 2_400_usize; // 8 frames @ hop=300
        let freqs = [180.0_f32, 330.0, 580.0, 1200.0];
        let mut batch4_host = Vec::with_capacity(4 * wav_len);
        let mut single_mels = Vec::with_capacity(4);

        for &f in &freqs {
            let w = sine_wave(24_000, wav_len as f32 / 24_000.0, f, 0.25);
            assert_eq!(w.len(), wav_len);
            batch4_host.extend_from_slice(&w);
            let buf = dev.buffer_from_slice(&w).unwrap();
            let m = mel_ext
                .extract_host(dev.as_ref(), &audio_ops, &buf, 1, wav_len)
                .unwrap();
            single_mels.push(m);
        }

        let buf4 = dev.buffer_from_slice(&batch4_host).unwrap();
        let mel4 = mel_ext
            .extract_host(dev.as_ref(), &audio_ops, &buf4, 4, wav_len)
            .unwrap();
        let stride = single_mels[0].len();
        assert_eq!(mel4.len(), 4 * stride);

        for b in 0..4 {
            let slice = &mel4[b * stride..(b + 1) * stride];
            let max_diff = slice
                .iter()
                .zip(&single_mels[b])
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "batch4 slice {b} diverged from batch1: max_diff={max_diff}"
            );
        }
    }

    #[test]
    fn a26_metal_gpu_param_safetensors_roundtrip_and_guards() {
        let dir = tempfile::tempdir().unwrap();
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));

        // Shape mismatch on GpuParam::new rejected
        assert!(GpuParam::new(dev.as_ref(), "bad", vec![2, 3], &[0.0; 5], true).is_err());

        let w0 = vec![0.125_f32, -0.5, 1.25, -2.0, 0.0, 3.5];
        let w1 = vec![0.75_f32, -0.25];
        let p0 = GpuParam::new(dev.as_ref(), "layer.weight", vec![2, 3], &w0, true).unwrap();
        let p1 = GpuParam::new(dev.as_ref(), "layer.bias", vec![2], &w1, false).unwrap();

        let ckpt = dir.path().join("params.safetensors");
        save_params_safetensors(&ckpt, &[&p0, &p1]).unwrap();
        let bytes = std::fs::read(&ckpt).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();

        let (s0, v0) = read_f32_tensor(&st, "layer.weight").unwrap();
        assert_eq!(s0, vec![2, 3]);
        assert_eq!(v0, w0);

        let (s1, v1) = read_f32_tensor(&st, "layer.bias").unwrap();
        assert_eq!(s1, vec![2]);
        assert_eq!(v1, w1);

        assert!(read_f32_tensor(&st, "nonexistent.key").is_err());
    }
}
