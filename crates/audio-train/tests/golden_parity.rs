//! End-to-end PyTorch golden tensor parity & Metal throughput benchmark for `tensa-audio-train`
//! (`clade:RFC-146`, `clade:DES-481`).
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::{
    path::Path,
    sync::{Arc, Mutex, MutexGuard},
    time::Instant,
};

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu() -> MutexGuard<'static, ()> {
    GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

use rand::SeedableRng;
use safetensors::SafeTensors;
use tensa_audio_train::{
    AcousticCfm, AcousticCfmConfig, AcousticConfig, AcousticMini, AdamWWorkspace, CombinedDisc,
    DeviceAdamWWorkspace, GpuMelExtractor, GpuMultiResSpecLoss, HOP, N_MEL, NsfIstftNetMini,
    VocosConfig, VocosMini, compute_har_spec_host, read_f32_tensor,
};
use tensa_core::{Backend, CommandList, DeviceBuffer, PendingWork, Placement};
use tensa_ops::{SharedAudioOps, SharedTrainOps, TrainBackend};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type TestBackend = tensa_metal::MetalContext;

fn setup() -> (
    Arc<TestBackend>,
    SharedAudioOps<TestBackend>,
    SharedTrainOps<TestBackend>,
) {
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext"));
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    let audio = dev.load_audio_ops().expect("load_audio_ops");
    let train = dev.load_train_ops().expect("load_train_ops");
    (dev, audio, train)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    (num / den.max(1e-12)).sqrt()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn transpose_ct_to_tc(ct: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ci in 0..c {
        for ti in 0..t {
            out[ti * c + ci] = ct[ci * t + ti];
        }
    }
    out
}

#[test]
fn test_pytorch_golden_parity_full_tierc() {
    let _g = lock_gpu();
    let golden_path = Path::new(
        "/Users/tchen/.gemini/antigravity-cli/brain/7c04e7ce-1ea7-40b3-87b5-0379aba9ac00/scratch/\
         tierc/golden_step.safetensors",
    );
    if !golden_path.exists() {
        eprintln!(
            "Skipping golden parity: {} not found",
            golden_path.display()
        );
        return;
    }

    let bytes = std::fs::read(golden_path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (dev, audio, _train) = setup();

    let mut ac = AcousticMini::new(dev.as_ref(), AcousticConfig::default(), 0).unwrap();
    let mut voc = VocosMini::new(dev.as_ref(), VocosConfig::default(), 0).unwrap();
    ac.load_safetensors(dev.as_ref(), &st, "ac.w.").unwrap();
    voc.load_safetensors(dev.as_ref(), &st, "voc.w.").unwrap();

    let (_, ids_f) = read_f32_tensor(&st, "ids").unwrap();
    let (_, dur_f) = read_f32_tensor(&st, "dur").unwrap();
    let (_, dom_f) = read_f32_tensor(&st, "domain").unwrap();
    let (_, wav_gt) = read_f32_tensor(&st, "wav_gt").unwrap();
    let (_, mel_gt_ct) = read_f32_tensor(&st, "mel_gt").unwrap();
    let (_, mel_pred_ref_ct) = read_f32_tensor(&st, "mel_pred").unwrap();
    let (_, log_dur_ref) = read_f32_tensor(&st, "log_dur").unwrap();
    let (_, wav_pred_ref) = read_f32_tensor(&st, "wav_pred").unwrap();
    let (_, loss_spec_ref) = read_f32_tensor(&st, "loss_spec").unwrap();

    let ids: Vec<u32> = ids_f.iter().map(|&v| v as u32).collect();
    let dur: Vec<u32> = dur_f.iter().map(|&v| v as u32).collect();
    let dom: Vec<u32> = dom_f.iter().map(|&v| v as u32).collect();
    let p_len = ids.len();
    let t_len: usize = dur.iter().map(|&d| d as usize).sum();
    let wav_len = t_len * HOP;

    let mel_gt_cl = transpose_ct_to_tc(&mel_gt_ct, N_MEL, t_len);
    let mel_pred_ref_cl = transpose_ct_to_tc(&mel_pred_ref_ct, N_MEL, t_len);

    // 1. Check MelExtractor parity
    let mel_ext = GpuMelExtractor::new(dev.as_ref()).unwrap();
    let b_wav_gt = dev.buffer_from_slice(&wav_gt).unwrap();
    let mel_got = mel_ext
        .extract_host(dev.as_ref(), &audio, &b_wav_gt, 1, wav_len)
        .unwrap();
    let mel_err = max_abs(&mel_got, &mel_gt_cl);
    println!(
        "MelExtractor max_abs={mel_err:.3e} rel_l2={:.3e}",
        rel_l2(&mel_got, &mel_gt_cl)
    );
    assert!(mel_err < 2e-3, "MelExtractor mismatch: {mel_err}");

    // 2. Check VocosMini forward + MultiResSpecLoss + backward parity
    let mut ws = voc.alloc_workspace(dev.as_ref(), 1, t_len).unwrap();
    voc.forward_mel(dev.as_ref(), &audio, &mel_pred_ref_cl, &mut ws)
        .unwrap();
    let wav_got: Vec<f32> = ws.wav_out.to_vec().unwrap();
    let wav_rel = rel_l2(&wav_got, &wav_pred_ref);
    let wav_max = max_abs(&wav_got, &wav_pred_ref);
    println!(
        "VocosMini forward wav: rel_l2={wav_rel:.3e} max_abs={wav_max:.3e} | head={:.3e} \
         mid={:.3e} tail={:.3e} | g0..4={:?} r0..4={:?}",
        rel_l2(&wav_got[..600], &wav_pred_ref[..600]),
        rel_l2(&wav_got[2000..12000], &wav_pred_ref[2000..12000]),
        rel_l2(&wav_got[wav_len - 600..], &wav_pred_ref[wav_len - 600..]),
        &wav_got[1000..1004],
        &wav_pred_ref[1000..1004]
    );
    assert!(
        wav_rel < 2e-3,
        "VocosMini wav_pred mismatch: rel_l2={wav_rel}"
    );

    let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
    let (ls_got, b_dwav) = spec_loss
        .loss_and_grad(
            dev.as_ref(),
            &audio,
            &ws.wav_out,
            &b_wav_gt,
            1,
            wav_len,
            1.0,
        )
        .unwrap();
    let ls_err = (ls_got - loss_spec_ref[0]).abs();
    println!(
        "MultiResSpecLoss: got={ls_got:.6} ref={:.6} abs_err={ls_err:.3e}",
        loss_spec_ref[0]
    );
    assert!(
        ls_err < 2e-3,
        "MultiResSpecLoss mismatch: {ls_got} vs {}",
        loss_spec_ref[0]
    );

    {
        let mut enc = dev.begin_batch().unwrap();
        voc.encode_backward(&mut enc, &audio, b_dwav.view(), &ws)
            .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let mut worst_voc_rel = 0.0f64;
    let mut worst_voc_name = String::new();
    for p in voc.params() {
        let (_, g_ref) = read_f32_tensor(&st, &format!("voc.g.{}", p.name)).unwrap();
        let g_got = p.read_g().unwrap();
        let r = rel_l2(&g_got, &g_ref);
        if r > worst_voc_rel {
            worst_voc_rel = r;
            worst_voc_name = p.name.clone();
        }
    }
    println!(
        "VocosMini ALL {} param grads worst rel_l2={worst_voc_rel:.3e} ({worst_voc_name})",
        voc.params().len()
    );
    assert!(
        worst_voc_rel < 5e-3,
        "VocosMini grad mismatch on {worst_voc_name}: {worst_voc_rel}"
    );

    // 3. Check AcousticMini forward + backward parity (combined mel L1 + vocos d_mel + smooth L1
    //    dur)
    let d_mel_from_voc: Vec<f32> = ws.d_mel.to_vec().unwrap();
    let pmask = vec![1.0f32; p_len];
    let fmask = vec![1.0f32; t_len];
    let (mel_pred_got, log_dur_got) = ac
        .forward_and_backward(
            dev.as_ref(),
            &audio,
            &ids,
            &dur,
            &dom,
            &pmask,
            &fmask,
            1,
            p_len,
            |mp, ld, _tl| {
                // d_mel = (1/(T*80)) * sign(mp - mel_gt) + d_mel_from_voc
                let n = mp.len() as f32;
                let mut dm = vec![0.0f32; mp.len()];
                for i in 0..mp.len() {
                    let diff = mp[i] - mel_gt_cl[i];
                    let sgn = if diff > 0.0 {
                        1.0
                    } else if diff < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    dm[i] = sgn / n + d_mel_from_voc[i];
                }
                // d_ld = SmoothL1(beta=0.2) / P
                let mut dld = vec![0.0f32; ld.len()];
                for i in 0..ld.len() {
                    let diff = ld[i] - (dur[i] as f32).ln();
                    let ad = diff.abs();
                    dld[i] = if ad < 0.2 {
                        diff / 0.2
                    } else if diff > 0.0 {
                        1.0
                    } else {
                        -1.0
                    } / (ld.len() as f32);
                }
                (dm, dld)
            },
        )
        .unwrap();

    let ac_mel_rel = rel_l2(&mel_pred_got, &mel_pred_ref_cl);
    let ac_dur_max = max_abs(&log_dur_got, &log_dur_ref);
    println!("AcousticMini forward: mel rel_l2={ac_mel_rel:.3e}, log_dur max_abs={ac_dur_max:.3e}");
    assert!(
        ac_mel_rel < 2e-3,
        "AcousticMini mel_pred mismatch: {ac_mel_rel}"
    );
    assert!(
        ac_dur_max < 2e-3,
        "AcousticMini log_dur mismatch: {ac_dur_max}"
    );

    let mut worst_ac_rel = 0.0f64;
    let mut worst_ac_name = String::new();
    for p in ac.params() {
        let (_, g_ref) = read_f32_tensor(&st, &format!("ac.g.{}", p.name)).unwrap();
        let g_got = p.read_g().unwrap();
        let r = rel_l2(&g_got, &g_ref);
        if r > worst_ac_rel {
            worst_ac_rel = r;
            worst_ac_name = p.name.clone();
        }
    }
    println!(
        "AcousticMini ALL {} param grads worst rel_l2={worst_ac_rel:.3e} ({worst_ac_name})",
        ac.params().len()
    );
    assert!(
        worst_ac_rel < 8e-3,
        "AcousticMini grad mismatch on {worst_ac_name}: {worst_ac_rel}"
    );
}

#[test]
fn test_vocos_training_step_throughput_and_convergence() {
    let _g = lock_gpu();
    let (dev, audio, train) = setup();
    let mut voc = VocosMini::new(dev.as_ref(), VocosConfig::default(), 7).unwrap();
    let batch = 16;
    let t_len = 64; // 0.8s clips, same as Stage 1
    let wav_len = t_len * HOP;
    let ws = voc.alloc_workspace(dev.as_ref(), batch, t_len).unwrap();
    let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
    let spec_ws = spec_loss
        .alloc_workspace(dev.as_ref(), batch, wav_len)
        .unwrap();

    // Synthetic smooth harmonic target waveform
    let mut wav_gt = vec![0.0f32; batch * wav_len];
    for b in 0..batch {
        let f0 = 120.0 + (b as f32) * 5.0;
        for n in 0..wav_len {
            let t = n as f32 / 24000.0;
            wav_gt[b * wav_len + n] = 0.3 * (2.0 * std::f32::consts::PI * f0 * t).sin();
        }
    }
    let b_wav_gt = dev.buffer_from_slice(&wav_gt).unwrap();
    let mel_ext = GpuMelExtractor::new(dev.as_ref()).unwrap();
    let mel_ws = mel_ext
        .alloc_workspace(dev.as_ref(), batch, wav_len)
        .unwrap();
    {
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, b_wav_gt.view(), &mel_ws)
            .unwrap();
        enc.commit_and_wait().unwrap();
    }

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    let adamw_ws = AdamWWorkspace::new(dev.as_ref(), &voc.params()).unwrap();
    // Warmup 2 steps
    for step in 0..2 {
        {
            let mut enc = dev.begin_batch().unwrap();
            voc.encode_forward_from_gpu_mel(&mut enc, &audio, mel_ws.log_mel.view(), &ws)
                .unwrap();
            spec_loss
                .encode_loss_and_grad(
                    &mut enc,
                    &audio,
                    ws.wav_out.view(),
                    b_wav_gt.view(),
                    &spec_ws,
                    1.0,
                )
                .unwrap();
            voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &ws)
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let mut params = voc.params_mut();
        let _ = adamw_ws
            .step(
                dev.as_ref(),
                &train,
                &mut params,
                (step + 1) as u64,
                1e-3,
                0.8,
                0.99,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
    }
    let t0 = Instant::now();
    let n_steps = 20usize;
    for step in 0..n_steps {
        {
            let mut enc = dev.begin_batch().unwrap();
            voc.encode_forward_from_gpu_mel(&mut enc, &audio, mel_ws.log_mel.view(), &ws)
                .unwrap();
            spec_loss
                .encode_loss_and_grad(
                    &mut enc,
                    &audio,
                    ws.wav_out.view(),
                    b_wav_gt.view(),
                    &spec_ws,
                    1.0,
                )
                .unwrap();
            voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &ws)
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let mut params = voc.params_mut();
        let _gn = adamw_ws
            .step(
                dev.as_ref(),
                &train,
                &mut params,
                (step + 3) as u64,
                1e-3,
                0.8,
                0.99,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
        if step == 0 {
            first_loss = spec_ws.read_loss().unwrap();
        }
        if step == n_steps - 1 {
            last_loss = spec_ws.read_loss().unwrap();
        }
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n_steps as f64);
    println!(
        "tensa VocosMini (bs={batch}, T={t_len}, 2.66M params): {dt_ms:.2} ms/step ({:.1} \
         clips/s), loss {first_loss:.4} -> {last_loss:.4}",
        1000.0 * (batch as f64) / dt_ms
    );
    assert!(
        last_loss < first_loss,
        "VocosMini loss did not decrease: {first_loss} -> {last_loss}"
    );
}

#[test]
fn test_pytorch_golden_parity_combined_disc() {
    let _g = lock_gpu();
    let golden_path = Path::new(
        "/Users/tchen/.gemini/antigravity-cli/brain/7c04e7ce-1ea7-40b3-87b5-0379aba9ac00/scratch/\
         tierc/golden_disc.safetensors",
    );
    if !golden_path.exists() {
        eprintln!(
            "Skipping disc golden parity: {} not found",
            golden_path.display()
        );
        return;
    }
    let bytes = std::fs::read(golden_path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (dev, audio, _train) = setup();

    let mut disc = CombinedDisc::new(dev.as_ref(), 24, 24, 0).unwrap();
    disc.load_safetensors(dev.as_ref(), &st, "disc.w.").unwrap();

    let (shape_r, wav_real) = read_f32_tensor(&st, "wav_real").unwrap();
    let (_, wav_fake) = read_f32_tensor(&st, "wav_fake").unwrap();
    let (_, loss_d_ref) = read_f32_tensor(&st, "loss_d").unwrap();
    let (_, loss_adv_ref) = read_f32_tensor(&st, "loss_adv").unwrap();
    let (_, loss_fm_ref) = read_f32_tensor(&st, "loss_fm").unwrap();
    let (_, dwav_fake_ref) = read_f32_tensor(&st, "dwav_fake").unwrap();

    let batch = shape_r[0];
    let wav_len = shape_r[1];
    let b_real = dev.buffer_from_slice(&wav_real).unwrap();
    let b_fake = dev.buffer_from_slice(&wav_fake).unwrap();
    let ws_r = disc.alloc_workspace(dev.as_ref(), batch, wav_len).unwrap();
    let ws_f = disc.alloc_workspace(dev.as_ref(), batch, wav_len).unwrap();

    // 1. Discriminator D-step parity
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
    let loss_d_got = ws_r.read_loss_d().unwrap();
    println!(
        "CombinedDisc loss_d: got={loss_d_got:.6} ref={:.6} err={:.3e}",
        loss_d_ref[0],
        (loss_d_got - loss_d_ref[0]).abs()
    );
    assert!((loss_d_got - loss_d_ref[0]).abs() < 2e-3);

    let mut worst_d_rel = 0.0f64;
    let mut worst_d_name = String::new();
    for p in disc.params() {
        let (_, g_ref) = read_f32_tensor(&st, &format!("disc.g.{}", p.name)).unwrap();
        let g_got = p.read_g().unwrap();
        let r = rel_l2(&g_got, &g_ref);
        if r > worst_d_rel {
            worst_d_rel = r;
            worst_d_name = p.name.clone();
        }
    }
    println!(
        "CombinedDisc ALL {} param grads worst rel_l2={worst_d_rel:.3e} ({worst_d_name})",
        disc.params().len()
    );
    assert!(
        worst_d_rel < 5e-3,
        "CombinedDisc grad mismatch on {worst_d_name}: {worst_d_rel}"
    );

    // 2. Generator G-step (adv + 37-layer FM) parity
    let b_dwav = dev
        .buffer_from_slice(&vec![0.0f32; batch * wav_len])
        .unwrap();
    {
        let mut enc = dev.begin_batch().unwrap();
        disc.encode_g_step(
            &mut enc,
            &audio,
            b_real.view(),
            b_fake.view(),
            &ws_r,
            &ws_f,
            b_dwav.view(),
            0.25,
            3.0,
            0.0,
            true,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let (loss_adv_got, loss_fm_got) = ws_f.read_loss_g().unwrap();
    let dwav_got: Vec<f32> = b_dwav.to_vec().unwrap();
    let dwav_rel = rel_l2(&dwav_got, &dwav_fake_ref);
    println!(
        "CombinedDisc G-step: adv got={loss_adv_got:.6} ref={:.6}, fm got={loss_fm_got:.6} \
         ref={:.6}, d_wav rel_l2={dwav_rel:.3e}",
        loss_adv_ref[0], loss_fm_ref[0]
    );
    assert!((loss_adv_got - loss_adv_ref[0]).abs() < 2e-3);
    assert!((loss_fm_got - loss_fm_ref[0]).abs() < 2e-3);
    assert!(dwav_rel < 5e-3, "CombinedDisc G d_wav mismatch: {dwav_rel}");

    // 3. Verify FP16-input / FP32-accumulate mixed-precision Conv2d parity (both D-step & G-step)
    disc.set_f16_acc(true);
    {
        let mut enc = dev.begin_unretained_batch().unwrap();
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
    let loss_d_f16 = ws_r.read_loss_d().unwrap();
    let mut worst_d_f16 = 0.0f64;
    let mut worst_d_f16_abs = 0.0f32;
    let mut worst_d_f16_name = String::new();
    for p in disc.params() {
        let (_, g_ref) = read_f32_tensor(&st, &format!("disc.g.{}", p.name)).unwrap();
        let g_got = p.read_g().unwrap();
        let abs_e = max_abs(&g_got, &g_ref);
        let r = rel_l2(&g_got, &g_ref);
        if abs_e > 1e-4 && r > worst_d_f16 {
            worst_d_f16 = r;
            worst_d_f16_name = p.name.clone();
        }
        worst_d_f16_abs = worst_d_f16_abs.max(abs_e);
    }
    {
        let mut enc = dev.begin_unretained_batch().unwrap();
        disc.encode_g_step(
            &mut enc,
            &audio,
            b_real.view(),
            b_fake.view(),
            &ws_r,
            &ws_f,
            b_dwav.view(),
            0.25,
            3.0,
            0.0,
            true,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    }
    let (loss_adv_f16, loss_fm_f16) = ws_f.read_loss_g().unwrap();
    let dwav_f16: Vec<f32> = b_dwav.to_vec().unwrap();
    let dwav_rel_f16 = rel_l2(&dwav_f16, &dwav_fake_ref);
    println!(
        "CombinedDisc BF16-Acc: loss_d_err={:.3e} worst_grad={worst_d_f16:.3e} \
         (max_abs={worst_d_f16_abs:.3e}, {worst_d_f16_name}) adv_err={:.3e} fm_err={:.3e} \
         d_wav_rel={dwav_rel_f16:.3e}",
        (loss_d_f16 - loss_d_ref[0]).abs(),
        (loss_adv_f16 - loss_adv_ref[0]).abs(),
        (loss_fm_f16 - loss_fm_ref[0]).abs(),
    );
    assert!((loss_d_f16 - loss_d_ref[0]).abs() < 1e-2);
    assert!(
        worst_d_f16_abs < 5e-4,
        "BF16-Acc disc grad max_abs mismatch: {worst_d_f16_abs}"
    );
    assert!(
        dwav_rel_f16 < 3e-2,
        "BF16-Acc disc G d_wav mismatch: {dwav_rel_f16}"
    );
}

#[test]
#[ignore]
fn profile_tierc_breakdown() {
    let _g = lock_gpu();
    let (dev, audio, train) = setup();
    let batch = 16usize;
    let t_len = 64usize;
    let wav_len = t_len * HOP;

    let mut voc = VocosMini::new(dev.as_ref(), VocosConfig::default(), 1).unwrap();
    let mut disc = CombinedDisc::new(dev.as_ref(), 24, 24, 2).unwrap();
    let mel_ext = GpuMelExtractor::new(dev.as_ref()).unwrap();
    let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();

    let voc_ws = voc.alloc_workspace(dev.as_ref(), batch, t_len).unwrap();
    let mel_ws_gt = mel_ext
        .alloc_workspace(dev.as_ref(), batch, wav_len)
        .unwrap();
    let mel_ws_fk = mel_ext
        .alloc_workspace(dev.as_ref(), batch, wav_len)
        .unwrap();
    let spec_ws = spec_loss
        .alloc_workspace(dev.as_ref(), batch, wav_len)
        .unwrap();
    let disc_ws_r = disc.alloc_workspace(dev.as_ref(), batch, wav_len).unwrap();
    let disc_ws_f = disc.alloc_workspace(dev.as_ref(), batch, wav_len).unwrap();
    let opt_v = AdamWWorkspace::new(dev.as_ref(), &voc.params()).unwrap();
    let opt_d = AdamWWorkspace::new(dev.as_ref(), &disc.params()).unwrap();

    let wav_h = vec![0.1f32; batch * wav_len];
    let b_real = dev.buffer_from_slice(&wav_h).unwrap();

    // Warmup 2 iterations
    for s in 0..2 {
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, b_real.view(), &mel_ws_gt)
            .unwrap();
        voc.encode_forward_from_gpu_mel(&mut enc, &audio, mel_ws_gt.log_mel.view(), &voc_ws)
            .unwrap();
        disc.encode_d_step(
            &mut enc,
            &audio,
            b_real.view(),
            voc_ws.wav_out.view(),
            &disc_ws_r,
            &disc_ws_f,
            false,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let mut dp = disc.params_mut();
        let _ = opt_d
            .step(
                dev.as_ref(),
                &train,
                &mut dp,
                s + 1,
                2e-4,
                0.8,
                0.99,
                1e-8,
                0.0,
                5.0,
            )
            .unwrap();
        let mut enc = dev.begin_batch().unwrap();
        spec_loss
            .encode_loss_and_grad(
                &mut enc,
                &audio,
                voc_ws.wav_out.view(),
                b_real.view(),
                &spec_ws,
                2.0,
            )
            .unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, voc_ws.wav_out.view(), &mel_ws_fk)
            .unwrap();
        mel_ext
            .encode_mel_l1_from_ws(
                &mut enc,
                &audio,
                &mel_ws_fk,
                &mel_ws_gt,
                spec_ws.d_wav.view(),
                4.0,
                1.0,
            )
            .unwrap();
        disc.encode_g_step(
            &mut enc,
            &audio,
            b_real.view(),
            voc_ws.wav_out.view(),
            &disc_ws_r,
            &disc_ws_f,
            spec_ws.d_wav.view(),
            0.25,
            3.0,
            1.0,
            false,
        )
        .unwrap();
        voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &voc_ws)
            .unwrap();
        enc.commit_and_wait().unwrap();
        let mut vp = voc.params_mut();
        let _ = opt_v
            .step(
                dev.as_ref(),
                &train,
                &mut vp,
                s + 1,
                3e-4,
                0.8,
                0.99,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
    }

    let n = 5usize;
    fn time_fn(label: &str, n: usize, mut f: impl FnMut()) {
        let t0 = Instant::now();
        for _ in 0..n {
            f();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
        println!("  {label:<32}: {ms:7.2} ms");
    }

    println!("=== S1 Breakdown (bs=16, T=64) ===");
    time_fn("1. Mel(real) + Vocos fwd", n, || {
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, b_real.view(), &mel_ws_gt)
            .unwrap();
        voc.encode_forward_from_gpu_mel(&mut enc, &audio, mel_ws_gt.log_mel.view(), &voc_ws)
            .unwrap();
        enc.commit_and_wait().unwrap();
    });
    time_fn("2. Disc fwd (1x)", n, || {
        let mut enc = dev.begin_batch().unwrap();
        disc.encode_forward(&mut enc, &audio, b_real.view(), &disc_ws_r)
            .unwrap();
        enc.commit_and_wait().unwrap();
    });
    time_fn("3. Disc D-step (2x fwd + 2x bwd)", n, || {
        let mut enc = dev.begin_batch().unwrap();
        disc.encode_d_step(
            &mut enc,
            &audio,
            b_real.view(),
            voc_ws.wav_out.view(),
            &disc_ws_r,
            &disc_ws_f,
            false,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    });
    time_fn("4. SpecLoss + MelL1", n, || {
        let mut enc = dev.begin_batch().unwrap();
        spec_loss
            .encode_loss_and_grad(
                &mut enc,
                &audio,
                voc_ws.wav_out.view(),
                b_real.view(),
                &spec_ws,
                2.0,
            )
            .unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, voc_ws.wav_out.view(), &mel_ws_fk)
            .unwrap();
        mel_ext
            .encode_mel_l1_from_ws(
                &mut enc,
                &audio,
                &mel_ws_fk,
                &mel_ws_gt,
                spec_ws.d_wav.view(),
                4.0,
                1.0,
            )
            .unwrap();
        enc.commit_and_wait().unwrap();
    });
    time_fn("5. Disc G-step (2x fwd + dx bwd)", n, || {
        let mut enc = dev.begin_batch().unwrap();
        disc.encode_g_step(
            &mut enc,
            &audio,
            b_real.view(),
            voc_ws.wav_out.view(),
            &disc_ws_r,
            &disc_ws_f,
            spec_ws.d_wav.view(),
            0.25,
            3.0,
            1.0,
            false,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
    });
    time_fn("6. Vocos bwd", n, || {
        let mut enc = dev.begin_batch().unwrap();
        voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &voc_ws)
            .unwrap();
        enc.commit_and_wait().unwrap();
    });
    time_fn("7. AdamW (disc + voc)", n, || {
        let mut dp = disc.params_mut();
        let _ = opt_d
            .step(
                dev.as_ref(),
                &train,
                &mut dp,
                10,
                2e-4,
                0.8,
                0.99,
                1e-8,
                0.0,
                5.0,
            )
            .unwrap();
        let mut vp = voc.params_mut();
        let _ = opt_v
            .step(
                dev.as_ref(),
                &train,
                &mut vp,
                10,
                3e-4,
                0.8,
                0.99,
                1e-8,
                1e-2,
                5.0,
            )
            .unwrap();
    });

    println!("=== S2 Breakdown (bs=16, P=96, T=384) ===");
    let mut ac = AcousticMini::new(dev.as_ref(), AcousticConfig::default(), 3).unwrap();
    let opt_a_dev = DeviceAdamWWorkspace::new(dev.as_ref(), ac.params().len()).unwrap();
    let opt_v_dev = DeviceAdamWWorkspace::new(dev.as_ref(), voc.params().len()).unwrap();
    let opt_d_dev = DeviceAdamWWorkspace::new(dev.as_ref(), disc.params().len()).unwrap();
    let vp_refs = voc.params();

    // Also benchmark fused 1-CB P0/P1/P2 S1 step (FP32 and FP16-Acc) with async ping-pong!
    for f16 in [false, true] {
        disc.set_f16_acc(f16);
        let dp_refs = disc.params();
        let mut staging = [
            dev.alloc_zeroed_buffer(batch * wav_len * 4, Placement::Host)
                .unwrap(),
            dev.alloc_zeroed_buffer(batch * wav_len * 4, Placement::Host)
                .unwrap(),
        ];
        dev.write_device_slice(&mut staging[0], &wav_h).unwrap();
        dev.write_device_slice(&mut staging[1], &wav_h).unwrap();
        // Warmup 2
        for s in 0..2usize {
            let mut enc = dev.begin_unretained_batch().unwrap();
            let rv = staging[s & 1].view();
            mel_ext
                .encode_extract(&mut enc, &audio, rv, &mel_ws_gt)
                .unwrap();
            voc.encode_forward_from_gpu_mel(&mut enc, &audio, mel_ws_gt.log_mel.view(), &voc_ws)
                .unwrap();
            disc.encode_d_step(
                &mut enc,
                &audio,
                rv,
                voc_ws.wav_out.view(),
                &disc_ws_r,
                &disc_ws_f,
                false,
            )
            .unwrap();
            opt_d_dev
                .encode_step(
                    &mut enc,
                    &audio,
                    &dp_refs,
                    (s + 1) as u64,
                    2e-4,
                    0.8,
                    0.99,
                    1e-8,
                    0.0,
                    5.0,
                )
                .unwrap();
            spec_loss
                .encode_loss_and_grad(&mut enc, &audio, voc_ws.wav_out.view(), rv, &spec_ws, 2.0)
                .unwrap();
            mel_ext
                .encode_extract(&mut enc, &audio, voc_ws.wav_out.view(), &mel_ws_fk)
                .unwrap();
            mel_ext
                .encode_mel_l1_from_ws(
                    &mut enc,
                    &audio,
                    &mel_ws_fk,
                    &mel_ws_gt,
                    spec_ws.d_wav.view(),
                    4.0,
                    1.0,
                )
                .unwrap();
            disc.encode_g_step(
                &mut enc,
                &audio,
                rv,
                voc_ws.wav_out.view(),
                &disc_ws_r,
                &disc_ws_f,
                spec_ws.d_wav.view(),
                0.25,
                3.0,
                1.0,
                false,
            )
            .unwrap();
            voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &voc_ws)
                .unwrap();
            opt_v_dev
                .encode_step(
                    &mut enc,
                    &audio,
                    &vp_refs,
                    (s + 1) as u64,
                    3e-4,
                    0.8,
                    0.99,
                    1e-8,
                    1e-2,
                    5.0,
                )
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let t_s1 = Instant::now();
        let mut in_flight: Option<<TestBackend as Backend>::Batch> = None;
        let _ = in_flight.take();
        let mut pending: Option<<<TestBackend as Backend>::Batch as CommandList>::Pending> = None;
        for s in 0..n {
            let mut enc = dev.begin_unretained_batch().unwrap();
            let rv = staging[s & 1].view();
            mel_ext
                .encode_extract(&mut enc, &audio, rv, &mel_ws_gt)
                .unwrap();
            voc.encode_forward_from_gpu_mel(&mut enc, &audio, mel_ws_gt.log_mel.view(), &voc_ws)
                .unwrap();
            disc.encode_d_step(
                &mut enc,
                &audio,
                rv,
                voc_ws.wav_out.view(),
                &disc_ws_r,
                &disc_ws_f,
                false,
            )
            .unwrap();
            opt_d_dev
                .encode_step(
                    &mut enc,
                    &audio,
                    &dp_refs,
                    (s + 10) as u64,
                    2e-4,
                    0.8,
                    0.99,
                    1e-8,
                    0.0,
                    5.0,
                )
                .unwrap();
            spec_loss
                .encode_loss_and_grad(&mut enc, &audio, voc_ws.wav_out.view(), rv, &spec_ws, 2.0)
                .unwrap();
            mel_ext
                .encode_extract(&mut enc, &audio, voc_ws.wav_out.view(), &mel_ws_fk)
                .unwrap();
            mel_ext
                .encode_mel_l1_from_ws(
                    &mut enc,
                    &audio,
                    &mel_ws_fk,
                    &mel_ws_gt,
                    spec_ws.d_wav.view(),
                    4.0,
                    1.0,
                )
                .unwrap();
            disc.encode_g_step(
                &mut enc,
                &audio,
                rv,
                voc_ws.wav_out.view(),
                &disc_ws_r,
                &disc_ws_f,
                spec_ws.d_wav.view(),
                0.25,
                3.0,
                1.0,
                false,
            )
            .unwrap();
            voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &voc_ws)
                .unwrap();
            opt_v_dev
                .encode_step(
                    &mut enc,
                    &audio,
                    &vp_refs,
                    (s + 10) as u64,
                    3e-4,
                    0.8,
                    0.99,
                    1e-8,
                    1e-2,
                    5.0,
                )
                .unwrap();
            let cur = enc.commit_async();
            if let Some(prev) = pending.replace(cur) {
                prev.wait().unwrap();
            }
        }
        if let Some(prev) = pending.take() {
            prev.wait().unwrap();
        }
        let ms = t_s1.elapsed().as_secs_f64() * 1000.0 / n as f64;
        println!(
            "  S1 1-CB fused (f16_acc={f16:<5})  : {ms:7.2} ms ({:.1} clips/s)",
            1000.0 * batch as f64 / ms
        );
    }
    let _ = opt_a_dev;
    let opt_a = AdamWWorkspace::new(dev.as_ref(), &ac.params()).unwrap();
    let ids = vec![10u32; batch * 96];
    let dur = vec![4u32; batch * 96];
    let dom = vec![1u32; batch];
    let pmask = vec![1.0f32; batch * 96];
    let fmask = vec![1.0f32; batch * 384];
    // Warmup
    let _ = ac
        .forward_and_backward(
            dev.as_ref(),
            &audio,
            &ids,
            &dur,
            &dom,
            &pmask,
            &fmask,
            batch,
            96,
            |mp, ld, _| (vec![0.001; mp.len()], vec![0.001; ld.len()]),
        )
        .unwrap();
    let t0 = Instant::now();
    for s in 0..n {
        let _ = ac
            .forward_and_backward(
                dev.as_ref(),
                &audio,
                &ids,
                &dur,
                &dom,
                &pmask,
                &fmask,
                batch,
                96,
                |mp, ld, _| (vec![0.001; mp.len()], vec![0.001; ld.len()]),
            )
            .unwrap();
        let mut ap = ac.params_mut();
        let _ = opt_a
            .step(
                dev.as_ref(),
                &train,
                &mut ap,
                (s + 1) as u64,
                4e-4,
                0.9,
                0.98,
                1e-8,
                1e-2,
                3.0,
            )
            .unwrap();
    }
    let ms_s2 = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
    println!(
        "  AcousticMini full step          : {ms_s2:7.2} ms ({:.1} clips/s)",
        16000.0 / ms_s2
    );
}

#[test]
fn test_nsf_istftnet_v2_golden_parity() {
    let _g = lock_gpu();
    let path = std::path::PathBuf::from(
        "/Users/tchen/.gemini/antigravity-cli/brain/7c04e7ce-1ea7-40b3-87b5-0379aba9ac00/scratch/\
         tierc/golden_v2_voc_spec.safetensors",
    );
    if !path.exists() {
        eprintln!("Skipping v2 golden parity: {} not found", path.display());
        return;
    }
    let bytes = std::fs::read(&path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (dev, audio, train) = setup();

    let (mel_shape, mel_gt_cf) = read_f32_tensor(&st, "mel_gt").unwrap();
    let (b, n_mel, t_len) = (mel_shape[0], mel_shape[1], mel_shape[2]);
    assert_eq!(n_mel, N_MEL);
    let (_, f0_gt) = read_f32_tensor(&st, "f0_gt").unwrap();
    let (_, wav_gt) = read_f32_tensor(&st, "wav_gt").unwrap();
    let (_, wav_pred_ref) = read_f32_tensor(&st, "wav_pred").unwrap();

    let mut mel_cl = vec![0.0f32; b * t_len * N_MEL];
    for bi in 0..b {
        for m in 0..N_MEL {
            for ti in 0..t_len {
                mel_cl[(bi * t_len + ti) * N_MEL + m] = mel_gt_cf[(bi * N_MEL + m) * t_len + ti];
            }
        }
    }

    let mut voc = NsfIstftNetMini::new(dev.as_ref(), 256, 42).unwrap();
    voc.load_safetensors(&st, "voc.w.").unwrap();
    let mut ws = voc.alloc_workspace(dev.as_ref(), b, t_len).unwrap();
    let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
    let spec_ws = spec_loss
        .alloc_workspace(dev.as_ref(), b, t_len * HOP)
        .unwrap();

    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let har = compute_har_spec_host(
        &f0_gt,
        b,
        t_len,
        &voc.host_merge_w,
        voc.host_merge_b,
        false,
        &mut rng,
    );
    ws.har_spec.write_slice(&har).unwrap();
    let b_mel_gt = dev.buffer_from_slice(&mel_cl).unwrap();
    let b_wav_gt = dev.buffer_from_slice(&wav_gt).unwrap();

    for p in voc.params_mut() {
        p.zero_grad(dev.as_ref()).unwrap();
    }

    let mut enc = dev.begin_batch().unwrap();
    voc.encode_forward_from_mel(&mut enc, &audio, b_mel_gt.view(), &ws)
        .unwrap();
    spec_loss
        .encode_loss_and_grad(
            &mut enc,
            &audio,
            ws.wav_out.view(),
            b_wav_gt.view(),
            &spec_ws,
            1.0,
        )
        .unwrap();
    voc.encode_backward(&mut enc, &audio, spec_ws.d_wav.view(), &ws)
        .unwrap();
    enc.commit_and_wait().unwrap();

    let wav_got: Vec<f32> = ws.wav_out.to_vec().unwrap();
    let wav_rel = rel_l2(&wav_got, &wav_pred_ref);
    let wav_max = max_abs(&wav_got, &wav_pred_ref);
    println!("NSF-ISTFTNet-Mini forward: wav rel_l2={wav_rel:.3e}, max_abs={wav_max:.3e}");
    assert!(
        wav_rel < 5e-4,
        "NSF wav mismatch: rel={wav_rel:.3e} max={wav_max:.3e}"
    );

    let mut errs: Vec<(f64, f32, f64, String)> = Vec::new();
    for p in voc.params() {
        let (_, g_ref) = read_f32_tensor(&st, &format!("voc.g.{}", p.name)).unwrap();
        let g_got = p.read_g().unwrap();
        let r = rel_l2(&g_got, &g_ref);
        let ma = max_abs(&g_got, &g_ref);
        let nrm: f64 = g_ref
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        errs.push((r, ma, nrm, p.name.clone()));
    }
    errs.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (r, ma, nrm, name) in errs.iter().take(5) {
        println!("  grad {name:42} rel_l2={r:.3e} max_abs={ma:.3e} ref_l2={nrm:.3e}");
    }
    let (worst_rel, worst_ma, _, worst_name) = errs[0].clone();
    println!(
        "NSF-ISTFTNet-Mini ALL {} param grads worst rel_l2={worst_rel:.3e} max_abs={worst_ma:.3e} \
         ({worst_name})",
        voc.params().len()
    );
    assert!(
        worst_rel < 2e-3,
        "NSF grad mismatch on {worst_name}: rel={worst_rel:.3e} max_abs={worst_ma:.3e}"
    );

    // Quick throughput benchmark for Stage 1 NSF-ISTFTNet-Mini + CombinedDisc (LSGAN, BF16-Acc) @
    // batch=16, T=48
    let (bb, tt) = (16usize, 48usize);
    let wl = tt * HOP;
    let mut voc_b = NsfIstftNetMini::new(dev.as_ref(), 256, 7).unwrap();
    let mut disc = CombinedDisc::new(dev.as_ref(), 24, 24, 9).unwrap();
    disc.set_f16_acc(true);
    let vws = voc_b.alloc_workspace(dev.as_ref(), bb, tt).unwrap();
    let dws_r = disc.alloc_workspace(dev.as_ref(), bb, wl).unwrap();
    let dws_f = disc.alloc_workspace(dev.as_ref(), bb, wl).unwrap();
    let mel_ext = GpuMelExtractor::new(dev.as_ref()).unwrap();
    let mws_r = mel_ext.alloc_workspace(dev.as_ref(), bb, wl).unwrap();
    let mws_f = mel_ext.alloc_workspace(dev.as_ref(), bb, wl).unwrap();
    let sl = GpuMultiResSpecLoss::new(dev.as_ref()).unwrap();
    let sws = sl.alloc_workspace(dev.as_ref(), bb, wl).unwrap();
    let b_real = dev.buffer_from_slice(&vec![0.1f32; bb * wl]).unwrap();
    let b_dwav = dev.buffer_from_slice(&vec![0.0f32; bb * wl]).unwrap();
    let mut opt_v = DeviceAdamWWorkspace::new(dev.as_ref(), voc_b.params().len()).unwrap();
    let mut opt_d = DeviceAdamWWorkspace::new(dev.as_ref(), disc.params().len()).unwrap();

    for s in 0..5 {
        let t0 = Instant::now();
        let mut enc = dev.begin_batch().unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, b_real.view(), &mws_r)
            .unwrap();
        voc_b
            .encode_forward_from_mel(&mut enc, &audio, mws_r.log_mel.view(), &vws)
            .unwrap();
        disc.encode_d_step_lsgan(
            &mut enc,
            &audio,
            b_real.view(),
            vws.wav_out.view(),
            &dws_r,
            &dws_f,
            false,
        )
        .unwrap();
        opt_d
            .encode_step(
                &mut enc,
                &audio,
                &disc.params(),
                (s + 1) as u64,
                2e-4,
                0.8,
                0.99,
                1e-8,
                0.0,
                10.0,
            )
            .unwrap();
        disc.encode_g_step_lsgan(
            &mut enc,
            &audio,
            b_real.view(),
            vws.wav_out.view(),
            &dws_r,
            &dws_f,
            b_dwav.view(),
            1.0,
            2.0,
            0.0,
            false,
        )
        .unwrap();
        mel_ext
            .encode_extract(&mut enc, &audio, vws.wav_out.view(), &mws_f)
            .unwrap();
        mel_ext
            .encode_mel_l1_from_ws(&mut enc, &audio, &mws_f, &mws_r, b_dwav.view(), 45.0, 1.0)
            .unwrap();
        sl.encode_loss_and_grad(
            &mut enc,
            &audio,
            vws.wav_out.view(),
            b_real.view(),
            &sws,
            15.0,
        )
        .unwrap();
        audio
            .axpby(
                &mut enc,
                b_dwav.view(),
                sws.d_wav.view(),
                b_dwav.view(),
                bb * wl,
                1.0,
                1.0,
            )
            .unwrap();
        voc_b
            .encode_backward(&mut enc, &audio, b_dwav.view(), &vws)
            .unwrap();
        opt_v
            .encode_step(
                &mut enc,
                &audio,
                &voc_b.params(),
                (s + 1) as u64,
                2.5e-4,
                0.8,
                0.99,
                1e-8,
                1e-2,
                10.0,
            )
            .unwrap();
        enc.commit_and_wait().unwrap();
        if s >= 2 {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  NSF-ISTFTNet-Mini + LSGAN S1 full step [{s}]: {ms:.2} ms ({:.1} clips/s)",
                16000.0 / ms
            );
        }
    }
    let _ = (&mut voc_b, &train, &mut opt_v, &mut opt_d);
}

#[test]
fn test_acoustic_cfm_v2_golden_parity() {
    let _g = lock_gpu();
    let path = std::path::PathBuf::from(
        "/Users/tchen/.gemini/antigravity-cli/brain/7c04e7ce-1ea7-40b3-87b5-0379aba9ac00/scratch/\
         tierc/golden_v2_ac.safetensors",
    );
    if !path.exists() {
        eprintln!(
            "Skipping AcousticCFM golden parity: {} not found",
            path.display()
        );
        return;
    }
    let bytes = std::fs::read(&path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (dev, audio, _train) = setup();

    let read_u32 = |name: &str| -> Vec<u32> {
        let tv = st.tensor(name).unwrap();
        tv.data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as u32)
            .collect()
    };
    let ids = read_u32("ids");
    let dur = read_u32("dur");
    let dom = read_u32("domain");
    let (mel_shape, mel_gt_cf) = read_f32_tensor(&st, "mel_gt").unwrap();
    let (b, n_mel, t_len) = (mel_shape[0], mel_shape[1], mel_shape[2]);
    let (_, log_f0_gt) = read_f32_tensor(&st, "log_f0_gt").unwrap();
    let (_, vuv_gt) = read_f32_tensor(&st, "vuv_gt").unwrap();
    let (_, t_cfm) = read_f32_tensor(&st, "t_cfm").unwrap();
    let (_, eps_cf) = read_f32_tensor(&st, "eps").unwrap();

    let mut mel_cl = vec![0.0f32; b * t_len * n_mel];
    let mut eps_cl = vec![0.0f32; b * t_len * n_mel];
    for bi in 0..b {
        for m in 0..n_mel {
            for ti in 0..t_len {
                let src = (bi * n_mel + m) * t_len + ti;
                let dst = (bi * t_len + ti) * n_mel + m;
                mel_cl[dst] = mel_gt_cf[src];
                eps_cl[dst] = eps_cf[src];
            }
        }
    }
    let p_len = ids.len() / b;
    let pmask = vec![1.0f32; b * p_len];
    let fmask = vec![1.0f32; b * t_len];
    let mut tail_m = vec![0.0f32; b * t_len];
    let tail_st = t_len.saturating_sub(25);
    tail_m[tail_st..t_len].fill(1.0);

    let mut ac = AcousticCfm::new(dev.as_ref(), AcousticCfmConfig::default(), 42).unwrap();
    ac.load_safetensors(&st, "ac.w.").unwrap();
    let losses = ac
        .train_step(
            dev.as_ref(),
            &audio,
            &ids,
            &dur,
            &dom,
            &mel_cl,
            &log_f0_gt,
            &vuv_gt,
            &pmask,
            &fmask,
            &tail_m,
            b,
            p_len,
            &t_cfm,
            &eps_cl,
            false,
            false,
        )
        .unwrap();
    println!(
        "AcousticCFM losses: mu={:.4} cfm={:.4} f0={:.4} vuv={:.4} dur={:.4}",
        losses.mu, losses.cfm, losses.f0, losses.vuv, losses.dur
    );

    let mut errs: Vec<(f64, f32, String)> = Vec::new();
    for p in ac.params() {
        let (_, g_ref) = read_f32_tensor(&st, &format!("ac.g.{}", p.name)).unwrap();
        let g_got = p.read_g().unwrap();
        errs.push((
            rel_l2(&g_got, &g_ref),
            max_abs(&g_got, &g_ref),
            p.name.clone(),
        ));
    }
    for (r, ma, name) in &errs {
        if name.contains("mu_head")
            || name.contains("cfm_out")
            || name.contains("cfm_blocks.5.pw2")
            || name.contains("cfm_blocks.0.pw2")
            || name.contains("cfm_in")
            || name.contains("t_mlp")
        {
            println!("  probe {name:36} rel_l2={r:.3e} max_abs={ma:.3e}");
        }
    }
    errs.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (r, ma, name) in errs.iter().take(12) {
        println!("  ac grad {name:36} rel_l2={r:.3e} max_abs={ma:.3e}");
    }
    let (worst_rel, worst_ma, worst_name) = errs[0].clone();
    println!(
        "AcousticCFM ALL {} param grads worst rel_l2={worst_rel:.3e} max_abs={worst_ma:.3e} \
         ({worst_name})",
        ac.params().len()
    );
    assert!(
        worst_rel < 5e-3 || worst_ma < 1e-4,
        "AcousticCFM grad mismatch on {worst_name}: rel={worst_rel:.3e} max_abs={worst_ma:.3e}"
    );
}
