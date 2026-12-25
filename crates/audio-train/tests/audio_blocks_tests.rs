//! Self-contained unit & GPU lifecycle tests for reusable `tensa-audio-train` primitives:
//! `GpuMelExtractor`, `GpuMultiResSpecLoss`, `CombinedDisc` (Hinge & LSGAN), WAV I/O, and
//! spectral/prosody/CER verification helpers.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::f32::consts::PI;

use tensa_audio_train::{
    verify::{load_wav_mono, normalized_cer, prosody_audit_16k, resample_to_16k, spectral_audit},
    write_wav_24k,
};

#[test]
fn test_should_roundtrip_wav_and_audit_clean_sine() {
    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("tone.wav");
    let sr = 24_000u32;
    let n = sr as usize;
    let tone: Vec<f32> = (0..n)
        .map(|i| 0.25 * (2.0 * PI * 140.0 * (i as f32) / (sr as f32)).sin())
        .collect();
    write_wav_24k(&wav_path, &tone).unwrap();

    let (loaded, got_sr) = load_wav_mono(&wav_path).unwrap();
    assert_eq!(got_sr, sr);
    assert_eq!(loaded.len(), n);
    let max_diff = loaded
        .iter()
        .zip(&tone)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-3, "WAV PCM16 roundtrip error: {max_diff}");

    let spec = spectral_audit(&loaded, got_sr);
    assert!(spec.rms > 0.10 && spec.rms < 0.25);

    let wav16 = resample_to_16k(&loaded, got_sr).unwrap();
    let pros = prosody_audit_16k(&wav16, None);
    assert!(
        (pros.f0_med_hz - 140.0).abs() < 3.0,
        "expected ~140 Hz F0, got {}",
        pros.f0_med_hz
    );
}

#[test]
fn test_should_compute_normalized_bilingual_cer() {
    assert_eq!(normalized_cer("Hello, world!", "hello world"), 0.0);
    assert_eq!(normalized_cer("今天天气很好。", "今天天气很好"), 0.0);
    let cer = normalized_cer("今天天气很好", "今天天气不错");
    assert!((cer - 2.0 / 6.0).abs() < 1e-4, "unexpected CER: {cer}");
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_run_spectral_and_combined_disc_steps_on_metal() {
    use std::sync::Arc;

    use tensa_audio_train::{CombinedDisc, GpuMelExtractor, GpuMultiResSpecLoss};
    use tensa_core::{Backend, CommandList, DeviceBuffer};
    use tensa_ops::TrainBackend;

    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    let audio = dev.load_audio_ops().expect("SharedAudioOps");

    let batch = 1usize;
    let wav_len = 8_192usize;
    let real_wav: Vec<f32> = (0..wav_len)
        .map(|i| 0.2 * (2.0 * PI * 180.0 * (i as f32) / 24_000.0).sin())
        .collect();
    let fake_wav: Vec<f32> = (0..wav_len)
        .map(|i| 0.18 * (2.0 * PI * 210.0 * (i as f32) / 24_000.0).sin())
        .collect();

    let b_real = dev.buffer_from_slice(&real_wav).unwrap();
    let b_fake = dev.buffer_from_slice(&fake_wav).unwrap();
    let b_dwav = dev.buffer_from_slice(&vec![0.0f32; wav_len]).unwrap();

    // 1. GpuMelExtractor + GpuMultiResSpecLoss
    let mel_ext = GpuMelExtractor::new(dev.as_ref()).unwrap();
    let mel_host = mel_ext
        .extract_host(dev.as_ref(), &audio, &b_real, batch, wav_len)
        .unwrap();
    assert!(!mel_host.is_empty());
    assert!(mel_host.iter().all(|v| v.is_finite()));

    let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
    let sws = spec_loss
        .alloc_workspace(dev.as_ref(), batch, wav_len)
        .unwrap();
    {
        let mut enc = dev.begin_batch().unwrap();
        spec_loss
            .encode_loss_and_grad(&mut enc, &audio, b_fake.view(), b_real.view(), &sws, 1.0)
            .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let sl = sws.read_loss().unwrap();
    assert!(
        sl.is_finite() && sl > 0.0,
        "expected positive spec loss: {sl}"
    );

    // 2. CombinedDisc Hinge & LSGAN forward + backward
    let disc = CombinedDisc::new(dev.as_ref(), 8, 8, 42).unwrap();
    let ws_r = disc.alloc_workspace(dev.as_ref(), batch, wav_len).unwrap();
    let ws_f = disc.alloc_workspace(dev.as_ref(), batch, wav_len).unwrap();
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
        enc.commit_and_wait().unwrap();
    }
    let ld = ws_r.read_loss_d().unwrap();
    assert!(
        ld.is_finite() && ld > 0.0,
        "expected finite hinge D loss: {ld}"
    );

    {
        let mut enc = dev.begin_batch().unwrap();
        disc.encode_g_step_lsgan(
            &mut enc,
            &audio,
            b_real.view(),
            b_fake.view(),
            &ws_r,
            &ws_f,
            b_dwav.view(),
            0.2,
            2.0,
            0.0,
            true,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let (ladv, lfm) = ws_f.read_loss_g().unwrap();
    assert!(ladv.is_finite() && lfm.is_finite());
}
