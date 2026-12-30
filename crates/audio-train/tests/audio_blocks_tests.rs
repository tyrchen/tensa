//! Self-contained unit & GPU lifecycle tests for reusable `tensa-audio-train` primitives:
//! `GpuMelExtractor`, `GpuMultiResSpecLoss`, `CombinedDisc` (Hinge & LSGAN), WAV I/O, and
//! spectral/prosody/CER verification helpers.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::f32::consts::PI;

use tensa_audio_train::{
    load_tcdat,
    verify::{load_wav_mono, normalized_cer, prosody_audit_16k, resample_to_16k, spectral_audit},
    write_wav_24k,
};

#[test]
fn test_should_reject_unbounded_or_truncated_binary_datasets() {
    let dir = tempfile::tempdir().unwrap();

    // Malformed TCDAT002 claiming t_len = u32::MAX with zero payload must fail before allocating
    let bad_tcdat = dir.path().join("bad.tcdat");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"TCDAT002");
    bytes.extend_from_slice(&1u32.to_le_bytes()); // count = 1
    bytes.extend_from_slice(&0u32.to_le_bytes()); // domain
    bytes.extend_from_slice(&1u32.to_le_bytes()); // p_len = 1
    bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // t_len = u32::MAX
    bytes.extend_from_slice(&1u32.to_le_bytes()); // wav_len = 1
    std::fs::write(&bad_tcdat, &bytes).unwrap();
    assert!(
        load_tcdat(&bad_tcdat).is_err(),
        "must reject oversized TCDAT002 header without allocating"
    );
}

#[test]
fn test_should_track_subbin_yin_f0_accurately() {
    // 299 Hz falls right between integer lags at 16 kHz (53.51 samples), catching any sign error
    // in parabolic vertex interpolation (wrong sign biases down to ~293.6 Hz).
    let sr = 16_000.0f32;
    let tone: Vec<f32> = (0..4_096)
        .map(|i| 0.3 * (2.0 * PI * 299.0 * (i as f32) / sr).sin())
        .collect();
    let pros = prosody_audit_16k(&tone, None);
    assert!(
        (pros.f0_med_hz - 299.0).abs() < 0.25,
        "expected sub-bin YIN F0 ~299.0 Hz, got {:.3} Hz",
        pros.f0_med_hz
    );
}

#[test]
fn test_should_validate_mel_and_multires_configs() {
    use tensa_audio_train::{MelConfig, MultiResSpecConfig};

    assert!(MelConfig::speech_16k().validate().is_ok());
    assert!(MelConfig::speech_24k().validate().is_ok());
    assert!(MelConfig::vocos_24k().validate().is_ok());
    assert!(MelConfig::audio_44k().validate().is_ok());
    assert!(MelConfig::audio_48k().validate().is_ok());
    let mut bad = MelConfig::speech_16k();
    bad.fmax = 10_000.0; // > Nyquist 8000 Hz
    assert!(bad.validate().is_err());

    assert!(MultiResSpecConfig::speech_16k().validate().is_ok());
    assert!(MultiResSpecConfig::speech_24k().validate().is_ok());
    assert!(MultiResSpecConfig::audio_44k().validate().is_ok());
    assert!(MultiResSpecConfig::audio_48k().validate().is_ok());
    let mut empty = MultiResSpecConfig::speech_16k();
    empty.resolutions.clear();
    assert!(empty.validate().is_err());
}

#[test]
fn test_should_reject_truncated_wav_payload() {
    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("trunc.wav");
    write_wav_24k(&wav_path, &vec![0.1f32; 240]).unwrap();
    // Truncate payload mid-sample while keeping valid RIFF/WAV header
    let mut raw = std::fs::read(&wav_path).unwrap();
    raw.truncate(raw.len() - 51);
    std::fs::write(&wav_path, &raw).unwrap();
    assert!(
        load_wav_mono(&wav_path).is_err(),
        "load_wav_mono must propagate truncated WAV decode errors"
    );
}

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

    // 3. Finite-difference gradient check for GpuMelExtractor::encode_mel_l1_from_ws with batch=2
    //    (verifies excluded centered-STFT trailing frame `t_out..n_frames` is zeroed per batch item
    //    and normalization matches `batch * t_out * N_MEL`).
    let b2 = 2usize;
    let wlen = 2_400usize; // 8 * HOP (n_frames = 9, t_out = 8)
    // Broadband deterministic waveforms so all 80 Mel bins stay well above the 1e-5 clamp kink
    let mk_broadband = |seed: u64, amp: f32| -> Vec<f32> {
        let mut s = seed;
        (0..b2 * wlen)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                amp * u
            })
            .collect()
    };
    let mut pred2 = mk_broadband(11, 0.25);
    let gt2 = mk_broadband(29, 0.30);
    let ws_p2 = mel_ext.alloc_workspace(dev.as_ref(), b2, wlen).unwrap();
    let ws_g2 = mel_ext.alloc_workspace(dev.as_ref(), b2, wlen).unwrap();
    let b_gt2 = dev.buffer_from_slice(&gt2).unwrap();
    {
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, b_gt2.view(), &ws_g2)
            .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let b_pred2 = dev.buffer_from_slice(&pred2).unwrap();
    let b_dwav2 = dev.buffer_from_slice(&vec![0.0f32; b2 * wlen]).unwrap();
    let loss_weight = 2.5f32;
    {
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, b_pred2.view(), &ws_p2)
            .unwrap();
        mel_ext
            .encode_mel_l1_from_ws(
                &mut enc,
                &audio,
                &ws_p2,
                &ws_g2,
                b_dwav2.view(),
                loss_weight,
                0.0,
            )
            .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let dwav2: Vec<f32> = b_dwav2.to_vec().unwrap();
    let eval_loss = |wav: &[f32]| -> f32 {
        let bp = dev.buffer_from_slice(wav).unwrap();
        let bd = dev.buffer_from_slice(&vec![0.0f32; wav.len()]).unwrap();
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, bp.view(), &ws_p2)
            .unwrap();
        mel_ext
            .encode_mel_l1_from_ws(
                &mut enc,
                &audio,
                &ws_p2,
                &ws_g2,
                bd.view(),
                loss_weight,
                0.0,
            )
            .unwrap();
        enc.commit_and_wait().unwrap();
        ws_p2.loss_buf.to_vec::<f32>().unwrap()[0] * loss_weight
    };
    let eps = 1e-3f32;
    // Probe interior sample in batch 0, batch 1, and tail sample near the cropped boundary
    for idx in [300usize, wlen + 300, wlen - 10, 2 * wlen - 10] {
        let orig = pred2[idx];
        pred2[idx] = orig + eps;
        let lp = eval_loss(&pred2);
        pred2[idx] = orig - eps;
        let lm = eval_loss(&pred2);
        pred2[idx] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let ana = dwav2[idx];
        let diff = (fd - ana).abs();
        let tol = 5e-4 + 0.05 * fd.abs().max(ana.abs());
        assert!(
            diff <= tol,
            "encode_mel_l1_from_ws grad mismatch at idx={idx}: ana={ana:.6e} fd={fd:.6e} \
             diff={diff:.6e} (tol={tol:.6e})"
        );
    }

    // 4. Custom MelConfig.min_val must match in both forward clamp and backward gradient: with a
    //    large clamp (min_val = 100.0) and small waveforms, forward loss is 0.0 and backward
    //    gradient must also be identically 0.0.
    let mut high_clamp = tensa_audio_train::MelConfig::speech_24k();
    high_clamp.min_val = 100.0;
    let mel_hc = GpuMelExtractor::with_config(dev.as_ref(), high_clamp).unwrap();
    let ws_hc_p = mel_hc.alloc_workspace(dev.as_ref(), 1, wlen).unwrap();
    let ws_hc_g = mel_hc.alloc_workspace(dev.as_ref(), 1, wlen).unwrap();
    let quiet_p = dev.buffer_from_slice(&vec![0.001f32; wlen]).unwrap();
    let quiet_g = dev.buffer_from_slice(&vec![0.002f32; wlen]).unwrap();
    let dwav_hc = dev.buffer_from_slice(&vec![1.0f32; wlen]).unwrap();
    {
        let mut enc = dev.begin_batch().unwrap();
        mel_hc
            .encode_extract(&mut enc, &audio, quiet_p.view(), &ws_hc_p)
            .unwrap();
        mel_hc
            .encode_extract(&mut enc, &audio, quiet_g.view(), &ws_hc_g)
            .unwrap();
        mel_hc
            .encode_mel_l1_from_ws(
                &mut enc,
                &audio,
                &ws_hc_p,
                &ws_hc_g,
                dwav_hc.view(),
                1.0,
                0.0,
            )
            .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let loss_hc = ws_hc_p.loss_buf.to_vec::<f32>().unwrap()[0];
    let grad_hc: Vec<f32> = dwav_hc.to_vec().unwrap();
    assert!(
        loss_hc.abs() < 1e-6,
        "expected zero clamped Mel loss, got {loss_hc}"
    );
    assert!(
        grad_hc.iter().all(|&g| g.abs() < 1e-6),
        "expected zero backward gradient under custom MelConfig.min_val clamp"
    );
}

fn verify_convnext_fused_dw_parity_and_gradcheck<B: tensa_tensor::PrimBackend>(
    dev: &tensa_tensor::Device<B>,
    label: &str,
) {
    use tensa_audio_train::ConvNeXtBlockFilm;
    use tensa_autograd::Variable;
    use tensa_nn::Module;
    use tensa_tensor::Tensor;

    let cases = [
        (1usize, 8usize, 7usize, 7usize, 1usize, true),
        (2usize, 12usize, 13usize, 7usize, 2usize, true),
        (2usize, 6usize, 11usize, 5usize, 2usize, false),
    ];

    for (bsz, ch, t_len, k_sz, dilation, symmetric) in cases {
        let block = ConvNeXtBlockFilm::new(dev, ch, ch * 2, k_sz, dilation, symmetric)
            .expect("ConvNeXtBlockFilm::new");

        let x_data: Vec<f32> = (0..bsz * t_len * ch)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.6)
            .collect();
        let scale_data: Vec<f32> = (0..bsz * ch)
            .map(|i| ((i as f32 * 0.23).cos()) * 0.2)
            .collect();
        let shift_data: Vec<f32> = (0..bsz * ch)
            .map(|i| ((i as f32 * 0.19).sin()) * 0.15)
            .collect();
        let dy_data: Vec<f32> = (0..bsz * t_len * ch)
            .map(|i| ((i as f32 * 0.51 + 0.3).cos()) * 0.4)
            .collect();

        // 1. Reference unfused forward (exact shifted-slice formula)
        let x_ref = Variable::new(
            Tensor::from_slice_f32(dev, &x_data, [bsz, t_len, ch]).expect("x_ref"),
            true,
        );
        let scale_v = Variable::constant(
            Tensor::from_slice_f32(dev, &scale_data, [bsz, 1, ch]).expect("scale"),
        );
        let shift_v = Variable::constant(
            Tensor::from_slice_f32(dev, &shift_data, [bsz, 1, ch]).expect("shift"),
        );
        let dy_v = Variable::constant(
            Tensor::from_slice_f32(dev, &dy_data, [bsz, t_len, ch]).expect("dy"),
        );

        let x_pad = x_ref
            .pad(&[(0, 0), (block.pad_left, block.pad_right), (0, 0)], 0.0)
            .expect("pad");
        let dw_w_ref = Variable::new(block.dw_weight.data().deep_copy().expect("dw_w"), true);
        let dw_b_ref = Variable::new(block.dw_bias.data().deep_copy().expect("dw_b"), true);
        let mut acc: Option<Variable<B>> = None;
        for j in 0..block.kernel_size {
            let slice = x_pad.narrow(1, j * block.dilation, t_len).expect("narrow");
            let wj = dw_w_ref
                .narrow(0, j, 1)
                .expect("w narrow")
                .reshape([1, 1, ch])
                .expect("reshape");
            let term = slice.mul(&wj).expect("mul");
            acc = Some(match acc {
                Some(a) => a.add(&term).expect("add"),
                None => term,
            });
        }
        let h_ref = acc
            .expect("acc")
            .add(&dw_b_ref.reshape([1, 1, ch]).expect("b reshape"))
            .expect("b add");
        let h_ref = block
            .norm
            .forward(&h_ref)
            .expect("norm")
            .mul(&scale_v.add_scalar(1.0).expect("s+1"))
            .expect("mul")
            .add(&shift_v)
            .expect("shift");
        let h_ref = block
            .pw2
            .forward(
                &block
                    .pw1
                    .forward(&h_ref)
                    .expect("pw1")
                    .silu()
                    .expect("silu"),
            )
            .expect("pw2");
        let y_ref = x_ref.add(&h_ref).expect("res");
        let loss_ref = y_ref.mul(&dy_v).expect("mul").sum_all().expect("sum");
        loss_ref.backward().expect("ref bwd");
        let y_ref_vec = y_ref.data().to_vec_f32().expect("y_ref vec");
        let dx_ref = x_ref
            .grad()
            .expect("dx_ref")
            .to_vec_f32()
            .expect("dx_ref vec");
        let dw_ref = dw_w_ref
            .grad()
            .expect("dw_ref")
            .to_vec_f32()
            .expect("dw_ref vec");
        let db_ref = dw_b_ref
            .grad()
            .expect("db_ref")
            .to_vec_f32()
            .expect("db_ref vec");

        // Clear any grads accumulated on block's norm/pw1/pw2 from reference pass
        for p in block.parameters() {
            p.zero_grad();
        }

        // 2. Fused ConvNeXtBlockFilm forward + backward
        let x_fused = Variable::new(
            Tensor::from_slice_f32(dev, &x_data, [bsz, t_len, ch]).expect("x_fused"),
            true,
        );
        let y_fused = block
            .forward(&x_fused, &scale_v, &shift_v)
            .expect("fused fwd");
        let loss_fused = y_fused.mul(&dy_v).expect("mul").sum_all().expect("sum");
        loss_fused.backward().expect("fused bwd");

        let y_fused_vec = y_fused.data().to_vec_f32().expect("y_fused vec");
        let dx_fused = x_fused
            .grad()
            .expect("dx_fused")
            .to_vec_f32()
            .expect("dx_fused vec");
        let dw_fused = block
            .dw_weight
            .grad()
            .expect("dw_fused")
            .to_vec_f32()
            .expect("dw_fused vec");
        let db_fused = block
            .dw_bias
            .grad()
            .expect("db_fused")
            .to_vec_f32()
            .expect("db_fused vec");

        let assert_close = |name: &str, a: &[f32], b: &[f32], tol: f32| {
            assert_eq!(a.len(), b.len(), "{label}:{name} len mismatch");
            let max_err = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < tol,
                "{label}:{name} (B={bsz},C={ch},T={t_len},K={k_sz},d={dilation},sym={symmetric}) \
                 max_err={max_err:.3e} >= {tol:.3e}"
            );
        };
        assert_close("y", &y_fused_vec, &y_ref_vec, 1e-4);
        assert_close("dx", &dx_fused, &dx_ref, 1e-4);
        assert_close("dw", &dw_fused, &dw_ref, 1e-4);
        assert_close("db", &db_fused, &db_ref, 1e-4);

        // 3. Numerical finite-difference spot-check on x, dw_weight, dw_bias (boundary + interior)
        let eps = 1e-3_f32;
        let eval_loss = |xv: &[f32], wv: &[f32], bv: &[f32]| -> f32 {
            block
                .dw_weight
                .set_data(Tensor::from_slice_f32(dev, wv, [k_sz, ch]).expect("set w"));
            block
                .dw_bias
                .set_data(Tensor::from_slice_f32(dev, bv, [ch]).expect("set b"));
            let x_var = Variable::constant(
                Tensor::from_slice_f32(dev, xv, [bsz, t_len, ch]).expect("x_var"),
            );
            let y = block.forward(&x_var, &scale_v, &shift_v).expect("fd fwd");
            y.mul(&dy_v)
                .expect("fd mul")
                .sum_all()
                .expect("fd sum")
                .data()
                .to_vec_f32()
                .expect("fd scalar")[0]
        };
        let mut x_mut = x_data.clone();
        let mut w_mut = block.dw_weight.data().to_vec_f32().expect("w_mut");
        let mut b_mut = block.dw_bias.data().to_vec_f32().expect("b_mut");

        for idx in [0usize, (t_len / 2) * ch + 1, (t_len - 1) * ch + (ch - 1)] {
            let orig = x_mut[idx];
            x_mut[idx] = orig + eps;
            let lp = eval_loss(&x_mut, &w_mut, &b_mut);
            x_mut[idx] = orig - eps;
            let lm = eval_loss(&x_mut, &w_mut, &b_mut);
            x_mut[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (fd - dx_fused[idx]).abs() < 2e-3,
                "{label}:fd dx[{idx}] ana={} fd={fd}",
                dx_fused[idx]
            );
        }
        for idx in [0usize, (k_sz / 2) * ch + 1, (k_sz - 1) * ch + (ch - 1)] {
            let orig = w_mut[idx];
            w_mut[idx] = orig + eps;
            let lp = eval_loss(&x_mut, &w_mut, &b_mut);
            w_mut[idx] = orig - eps;
            let lm = eval_loss(&x_mut, &w_mut, &b_mut);
            w_mut[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (fd - dw_fused[idx]).abs() < 2e-3,
                "{label}:fd dw[{idx}] ana={} fd={fd}",
                dw_fused[idx]
            );
        }
        for idx in [0usize, ch - 1] {
            let orig = b_mut[idx];
            b_mut[idx] = orig + eps;
            let lp = eval_loss(&x_mut, &w_mut, &b_mut);
            b_mut[idx] = orig - eps;
            let lm = eval_loss(&x_mut, &w_mut, &b_mut);
            b_mut[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (fd - db_fused[idx]).abs() < 2e-3,
                "{label}:fd db[{idx}] ana={} fd={fd}",
                db_fused[idx]
            );
        }
    }
}

#[test]
fn test_convnext_fused_dw_parity_and_gradcheck_cpu() {
    let dev = tensa_tensor::Device::new(std::sync::Arc::new(tensa_cpu::CpuContext::new()))
        .expect("cpu dev");
    verify_convnext_fused_dw_parity_and_gradcheck(&dev, "cpu");
}

#[cfg(target_os = "macos")]
#[test]
fn test_convnext_fused_dw_parity_and_gradcheck_metal() {
    let dev = tensa_tensor::Device::new(std::sync::Arc::new(
        tensa_metal::MetalContext::new().expect("metal"),
    ))
    .expect("metal dev");
    verify_convnext_fused_dw_parity_and_gradcheck(&dev, "metal");
}

#[cfg(feature = "cuda")]
#[test]
fn test_convnext_fused_dw_parity_and_gradcheck_cuda() {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    let dev = tensa_tensor::Device::new(std::sync::Arc::new(cuda)).expect("cuda dev");
    verify_convnext_fused_dw_parity_and_gradcheck(&dev, "cuda");
}
