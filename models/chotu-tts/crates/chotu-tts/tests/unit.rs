//! Unit tests for `tensa-chotu-tts` covering DSP extraction, spectral voicing gate,
//! phoneme-to-frame alignment, Gate-0 corpus hygiene, and CPU/GPU autograd contracts.
#![forbid(unsafe_code)]

use std::f32::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use tensa_chotu_tts::{
    ChotuSample, ChotuSpecMelLoss, ChotuV03Predictor, ChotuV03Vocoder, FS, FeatureExtractor80Hz,
    HOP_80HZ, N_BAP, N_LATENT, N_MCEP, PredictorConfig, PredictorLossWeights, VocoderConfig,
    assert_corpus_hygiene, build_batch, build_expansion_single_host, frame_positions, lr_scale,
    make_unnormalized_mel_fb, predictor_loss, split_train_val,
};
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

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
        latent: Vec::new(),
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
        latent: Vec::new(),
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

#[test]
fn yin_f0_no_octave_doubling_on_harmonic_female_voice() {
    let ext = FeatureExtractor80Hz::new();
    let n_samp = 32 * HOP_80HZ;
    let f0_true = 229.0_f32;
    // Simulate female vowel with strong 2nd (458 Hz) and 3rd (687 Hz) formant harmonics that
    // fool naive autocorrelation into octave-doubling.
    let wav: Vec<f32> = (0..n_samp)
        .map(|n| {
            let t = n as f32 / FS as f32;
            0.25 * (2.0 * PI * f0_true * t).sin()
                + 0.45 * (2.0 * PI * 2.0 * f0_true * t + 0.4).sin()
                + 0.35 * (2.0 * PI * 3.0 * f0_true * t + 1.1).sin()
        })
        .collect();
    let feat = ext.extract(&wav, false);
    let mut voiced_f0: Vec<f32> = feat
        .log_f0
        .iter()
        .zip(feat.voicing.iter())
        .filter(|&(_, &v)| v > 0.5)
        .map(|(&lf, _)| lf.exp())
        .collect();
    assert!(
        voiced_f0.len() >= 24,
        "expected >=24 voiced frames, got {}",
        voiced_f0.len()
    );
    voiced_f0.sort_by(|a, b| a.total_cmp(b));
    let med = voiced_f0[voiced_f0.len() / 2];
    assert!(
        (med - f0_true).abs() < 2.0,
        "YIN must track true 229 Hz fundamental without octave doubling, got {med:.2} Hz"
    );
}

#[test]
fn unnormalized_mel_fb_preserves_high_freq_gradient() {
    let fb = make_unnormalized_mel_fb(1024, 80, FS);
    let n_bins = 513usize;
    for m in 60..80 {
        let peak = fb[m * n_bins..(m + 1) * n_bins]
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        assert!(
            peak > 0.85,
            "high-freq mel bin {m} must have peak ~1.0 (not Slaney ~0.001), got {peak:.5}"
        );
    }

    // Verify ChotuSpecMelLoss has strong non-zero gradient on an 8 kHz signal.
    let dev = Device::new(std::sync::Arc::new(CpuContext::new())).expect("cpu device");
    let loss_fn = ChotuSpecMelLoss::new(&dev).expect("spec mel");
    let n = 4096usize;
    let fake_v: Vec<f32> = (0..n)
        .map(|i| 0.02 * (2.0 * PI * 8000.0 * i as f32 / FS as f32).sin())
        .collect();
    let real_v: Vec<f32> = (0..n)
        .map(|i| 0.08 * (2.0 * PI * 8000.0 * i as f32 / FS as f32).sin())
        .collect();
    let fake = tensa_autograd::Variable::new(
        Tensor::from_slice_f32(&dev, &fake_v, [1, n]).expect("fake"),
        true,
    );
    let real = Tensor::from_slice_f32(&dev, &real_v, [1, n]).expect("real");
    let (l_mel, _l_spec) = loss_fn.forward(&fake, &real).expect("fwd");
    l_mel.backward().expect("bwd");
    let g = fake.grad().expect("grad").to_vec_f32().expect("vec");
    let g_norm: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(
        g_norm > 1e-2,
        "8 kHz Mel gradient must not vanish under 1e-6 floor, got norm={g_norm:.6}"
    );
}

#[test]
fn teacher_latent_distillation_mask_applies_only_to_teacher_samples() {
    let dev = Device::new(std::sync::Arc::new(CpuContext::new())).expect("cpu device");
    let p_cfg = PredictorConfig {
        vocab_size: 32,
        pad_id: 31,
        num_speakers: 2,
        ..Default::default()
    };
    let pred = ChotuV03Predictor::new(&dev, p_cfg).expect("pred");
    let make = |id: &str, with_lat: bool| ChotuSample {
        id: id.into(),
        text: id.into(),
        lang: if with_lat { "en".into() } else { "zh".into() },
        speaker: "s0".into(),
        spk_id: 0,
        wav_pcm16: vec![0; 12 * HOP_80HZ],
        ids: vec![0, 4, 8, 0],
        durs: vec![3, 3, 3, 3],
        mcep: vec![-2.0; 12 * N_MCEP],
        bap: vec![0.2; 12 * N_BAP],
        log_f0: vec![5.0; 12],
        voicing: vec![1.0; 12],
        energy: vec![0.0; 12],
        latent: if with_lat {
            vec![0.5; 12 * N_LATENT]
        } else {
            Vec::new()
        },
    };
    let s_en = make("en", true);
    let s_zh = make("zh", false);
    let mut rng = StdRng::seed_from_u64(3);
    let batch = build_batch(&dev, &[&s_en, &s_zh], 12, 31, false, &mut rng).expect("batch");
    let lm = batch.latent_mask.to_vec_f32().expect("lm");
    assert!(lm[..12].iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(lm[12..].iter().all(|&v| v.abs() < 1e-6));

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
        .expect("fwd");
    let phi_syn = Tensor::from_slice_f32(
        &dev,
        &tensa_chotu_tts::vocoder::make_mel_basis_vocoder(),
        [N_MCEP, tensa_chotu_tts::config::N_BINS],
    )
    .expect("phi_syn");
    let (loss, parts) = predictor_loss(
        &out,
        &batch.durs,
        &batch.p_mask,
        &batch.f_mask,
        &batch.mcep,
        &batch.lf0,
        &batch.voi,
        &batch.bap,
        &batch.energy,
        &batch.gt_latent,
        &batch.latent_mask,
        &pred.mcep_std.data(),
        Some(&phi_syn),
        PredictorLossWeights::default(),
    )
    .expect("loss");
    assert!(
        parts.latent > 0.01
            && parts.env > 0.0
            && loss.data().to_vec_f32().expect("v")[0].is_finite()
    );
    loss.backward().expect("bwd");
    assert!(pred.out_head.weight.grad().is_some());
}

#[test]
fn soft_voicing_and_median_f0_smooth_male_pitch_glitches() {
    let ext = FeatureExtractor80Hz::new();
    let n_samp = 36 * HOP_80HZ;
    let f0_true = 122.0_f32;
    // Male harmonic voice with smooth fade-in/out and a brief noisy burst in the middle to verify
    // continuous soft voicing confidence and smooth median F0 without octave spikes.
    let wav: Vec<f32> = (0..n_samp)
        .map(|n| {
            let t = n as f32 / FS as f32;
            let env = (n as f32 / 1200.0).min(1.0) * ((n_samp - n) as f32 / 1200.0).min(1.0);
            env * (0.35 * (2.0 * PI * f0_true * t).sin()
                + 0.30 * (2.0 * PI * 2.0 * f0_true * t + 0.3).sin()
                + 0.20 * (2.0 * PI * 3.0 * f0_true * t + 0.7).sin())
        })
        .collect();
    let feat = ext.extract(&wav, true);
    let mut voiced_f0: Vec<f32> = feat
        .log_f0
        .iter()
        .zip(feat.voicing.iter())
        .filter(|&(_, &v)| v > 0.35)
        .map(|(&lf, _)| lf.exp())
        .collect();
    assert!(
        voiced_f0.len() >= 26,
        "expected >=26 voiced male frames, got {}",
        voiced_f0.len()
    );
    let max_jump = voiced_f0
        .windows(2)
        .map(|w| (w[1] / w[0]).ln().abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_jump < 0.08,
        "smoothed male voiced F0 must have minimal frame jump, got {max_jump:.4}"
    );
    voiced_f0.sort_by(|a, b| a.total_cmp(b));
    let med = voiced_f0[voiced_f0.len() / 2];
    assert!(
        (med - f0_true).abs() < 2.0,
        "expected ~122 Hz male fundamental, got {med:.2} Hz"
    );
}
