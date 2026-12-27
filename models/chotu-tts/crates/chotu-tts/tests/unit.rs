//! Unit tests for `tensa-chotu-tts` covering DSP extraction, spectral voicing gate,
//! phoneme-to-frame alignment, Gate-0 corpus hygiene, and CPU/GPU autograd contracts.
#![forbid(unsafe_code)]

use std::f32::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use tensa_chotu_tts::{
    ChotuSample, ChotuV03Predictor, ChotuV03Vocoder, FS, FeatureExtractor80Hz, HOP_80HZ, N_BAP,
    N_MCEP, PredictorConfig, VocoderConfig, assert_corpus_hygiene, build_batch,
    build_expansion_single_host, frame_positions, lr_scale, split_train_val,
};
use tensa_cpu::CpuContext;
use tensa_tensor::Device;

#[test]
fn expansion_and_frame_positions_match_upstream_contract() {
    let durs = vec![3usize, 1, 5];
    let (p2f, pos) = build_expansion_single_host(&durs, 10);
    assert_eq!(p2f, vec![0, 0, 0, 1, 2, 2, 2, 2, 2]);
    assert_eq!(pos.len(), 9 * 6);
    // Single-frame phoneme has frac == 0.5
    assert!((pos[3 * 6] - 0.5).abs() < 1e-6);

    let durs_i32 = vec![3i32, 1, 5];
    let (p2f_crop, pos_crop) = frame_positions(&durs_i32, 3, 4);
    assert_eq!(p2f_crop, vec![1, 2, 2, 2]);
    assert_eq!(pos_crop.len(), 4 * 6);
    assert!((pos_crop[0] - 0.5).abs() < 1e-6);
}

#[test]
fn feature_extractor_spectral_voicing_gate_distinguishes_vowel_vs_fricative() {
    let ext = FeatureExtractor80Hz::new();
    let n_samp = 24 * HOP_80HZ;

    // Pure 220 Hz harmonic tone -> voiced.
    let vowel: Vec<f32> = (0..n_samp)
        .map(|n| 0.3 * (2.0 * PI * 220.0 * n as f32 / FS as f32).sin())
        .collect();
    let f_vowel = ext.extract(&vowel, true);
    let voiced_ratio =
        f_vowel.voicing.iter().filter(|&&v| v > 0.5).count() as f32 / f_vowel.n_frames as f32;
    assert!(
        voiced_ratio > 0.75,
        "220 Hz vowel should be mostly voiced, got {voiced_ratio:.2}"
    );

    // High-frequency 6 kHz + 7.5 kHz unvoiced fricative-like signal -> unvoiced under gate.
    let fric: Vec<f32> = (0..n_samp)
        .map(|n| {
            let t = n as f32 / FS as f32;
            0.25 * (2.0 * PI * 6000.0 * t).sin() + 0.25 * (2.0 * PI * 7500.0 * t).sin()
        })
        .collect();
    let f_fric = ext.extract(&fric, true);
    let fric_voiced =
        f_fric.voicing.iter().filter(|&&v| v > 0.5).count() as f32 / f_fric.n_frames as f32;
    assert!(
        fric_voiced < 0.1,
        "high-freq fricative should be unvoiced under spectral gate, got {fric_voiced:.2}"
    );
}

#[test]
fn gate0_corpus_hygiene_rejects_corrupt_samples() {
    let good = ChotuSample {
        id: "ok".into(),
        text: "ok".into(),
        lang: "zh".into(),
        speaker: "s0".into(),
        spk_id: 0,
        wav_pcm16: vec![0; 16 * HOP_80HZ],
        ids: vec![0, 5, 10, 0],
        durs: vec![4, 4, 4, 4],
        mcep: vec![-1.0; 16 * N_MCEP],
        bap: vec![0.2; 16 * N_BAP],
        log_f0: vec![5.1; 16],
        voicing: vec![1.0; 16],
        energy: vec![0.0; 16],
    };
    let rep = assert_corpus_hygiene(std::slice::from_ref(&good), 179, 8).expect("valid sample");
    assert_eq!(rep.total_clips, 1);

    let mut bad_nan = good.clone();
    bad_nan.mcep[0] = f32::NAN;
    assert!(assert_corpus_hygiene(&[bad_nan], 179, 8).is_err());

    let mut bad_dur = good.clone();
    bad_dur.durs = vec![1, 1, 1, 1];
    assert!(assert_corpus_hygiene(&[bad_dur], 179, 8).is_err());

    let mut bad_spk = good;
    bad_spk.spk_id = 8;
    assert!(assert_corpus_hygiene(&[bad_spk], 179, 8).is_err());
}

#[test]
fn cpu_forward_and_stage_freezing_contract() {
    let dev = Device::new(std::sync::Arc::new(CpuContext::new())).expect("cpu device");
    let p_cfg = PredictorConfig {
        vocab_size: 32,
        pad_id: 31,
        num_speakers: 2,
        ..Default::default()
    };
    let v_cfg = VocoderConfig::default();
    let pred = ChotuV03Predictor::new(&dev, p_cfg.clone()).expect("predictor");
    let voc = ChotuV03Vocoder::new(&dev, v_cfg).expect("vocoder");

    pred.apply_stage_freezing(1, false);
    assert!(pred.dur_head_2.weight.requires_grad());
    assert!(!pred.out_head.weight.requires_grad());

    pred.apply_stage_freezing(2, false);
    assert!(!pred.dur_head_2.weight.requires_grad());
    assert!(pred.out_head.weight.requires_grad());

    let s = ChotuSample {
        id: "u0".into(),
        text: "u0".into(),
        lang: "en".into(),
        speaker: "s0".into(),
        spk_id: 0,
        wav_pcm16: vec![1000; 12 * HOP_80HZ],
        ids: vec![0, 4, 8, 0],
        durs: vec![3, 3, 3, 3],
        mcep: vec![-2.0; 12 * N_MCEP],
        bap: vec![0.2; 12 * N_BAP],
        log_f0: vec![5.0; 12],
        voicing: vec![1.0; 12],
        energy: vec![0.0; 12],
    };
    let mut rng = StdRng::seed_from_u64(1);
    let batch = build_batch(&dev, &[&s], 12, 31, true, &mut rng).expect("batch");
    let out = pred
        .forward_teacher_forced(
            &batch.ids,
            &batch.spk,
            &batch.p_mask,
            &batch.p_mask_host,
            &batch.p2f_flat,
            &batch.pos,
            &batch.f_mask,
            &batch.f_mask_host,
        )
        .expect("pred fwd");
    let wav = voc
        .forward(
            &out.lf0,
            &out.voi,
            &out.mcep,
            &out.bap,
            &out.latent,
            &out.energy,
            &out.dec_spk,
            true,
        )
        .expect("voc fwd");
    assert_eq!(wav.dims(), &[1, 12 * HOP_80HZ]);

    let (tr, va) = split_train_val(&[s.clone(), s], 0.5, 42);
    assert_eq!(tr.len(), 1);
    assert_eq!(va.len(), 1);
    assert!((lr_scale(0, 100, 10, 0.1) - 0.1).abs() < 1e-6);
    assert!((lr_scale(99, 100, 10, 0.1) - 0.1).abs() < 1e-2);
}
