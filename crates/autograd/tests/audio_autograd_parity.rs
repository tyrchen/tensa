//! Finite-difference numerical gradient parity tests for `tensa-autograd` audio ops (`snake1d`,
//! `adain1d`, `mel_spectrogram`, `multi_res_stft_loss`, and fused GPU `SharedAudioOps` bridges).
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::sync::Arc;

use tensa_autograd::{
    MelSpecConfig, Variable, adain1d, mel_spectrogram, multi_res_stft_loss, snake1d,
};
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

fn cpu_dev() -> Device<CpuContext> {
    Device::new(Arc::new(CpuContext::new())).unwrap()
}

fn check_fd(name: &str, ana: &[f32], eval_fn: impl Fn(&[f32]) -> f32, base: &[f32], eps: f32) {
    let mut x = base.to_vec();
    for i in 0..base.len() {
        let orig = x[i];
        x[i] = orig + eps;
        let lp = eval_fn(&x);
        x[i] = orig - eps;
        let lm = eval_fn(&x);
        x[i] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let diff = (fd - ana[i]).abs();
        let tol = 2e-3 + 2e-2 * fd.abs().max(ana[i].abs());
        assert!(
            diff <= tol,
            "{name} grad mismatch at idx={i}: ana={:.6e} fd={:.6e} diff={diff:.6e} (tol={tol:.6e})",
            ana[i],
            fd
        );
    }
}

#[test]
fn test_should_match_finite_diff_for_snake1d_and_adain1d_on_cpu() {
    let dev = cpu_dev();
    let x_vals: Vec<f32> = (0..2 * 3 * 6).map(|i| -0.6 + 0.04 * (i as f32)).collect();
    let a_vals = vec![0.8_f32, 1.3, 2.1];
    let gb_vals: Vec<f32> = (0..2 * 6).map(|i| -0.3 + 0.07 * (i as f32)).collect();

    // 1. snake1d
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 3, 6]).unwrap());
    let a = Variable::param(Tensor::from_slice_f32(&dev, &a_vals, [3]).unwrap());
    let y = snake1d(&x, &a).unwrap();
    let loss = y.square().unwrap().mean_all().unwrap();
    loss.backward().unwrap();
    let gx = x.grad().unwrap().to_vec_f32().unwrap();
    let ga = a.grad().unwrap().to_vec_f32().unwrap();

    check_fd(
        "snake1d.dx",
        &gx,
        |xv| {
            let xt = Variable::constant(Tensor::from_slice_f32(&dev, xv, [2, 3, 6]).unwrap());
            let at = Variable::constant(Tensor::from_slice_f32(&dev, &a_vals, [3]).unwrap());
            snake1d(&xt, &at)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        },
        &x_vals,
        1e-3,
    );
    check_fd(
        "snake1d.dalpha",
        &ga,
        |av| {
            let xt = Variable::constant(Tensor::from_slice_f32(&dev, &x_vals, [2, 3, 6]).unwrap());
            let at = Variable::constant(Tensor::from_slice_f32(&dev, av, [3]).unwrap());
            snake1d(&xt, &at)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        },
        &a_vals,
        1e-3,
    );

    // 2. adain1d
    let x2 = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 3, 6]).unwrap());
    let gb = Variable::param(Tensor::from_slice_f32(&dev, &gb_vals, [2, 6]).unwrap());
    let y2 = adain1d(&x2, &gb, true, 1e-5).unwrap();
    let loss2 = y2.square().unwrap().mean_all().unwrap();
    loss2.backward().unwrap();
    let gx2 = x2.grad().unwrap().to_vec_f32().unwrap();
    let ggb = gb.grad().unwrap().to_vec_f32().unwrap();

    check_fd(
        "adain1d.dx",
        &gx2,
        |xv| {
            let xt = Variable::constant(Tensor::from_slice_f32(&dev, xv, [2, 3, 6]).unwrap());
            let gbt = Variable::constant(Tensor::from_slice_f32(&dev, &gb_vals, [2, 6]).unwrap());
            adain1d(&xt, &gbt, true, 1e-5)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        },
        &x_vals,
        1e-3,
    );
    check_fd(
        "adain1d.dgb",
        &ggb,
        |gbv| {
            let xt = Variable::constant(Tensor::from_slice_f32(&dev, &x_vals, [2, 3, 6]).unwrap());
            let gbt = Variable::constant(Tensor::from_slice_f32(&dev, gbv, [2, 6]).unwrap());
            adain1d(&xt, &gbt, true, 1e-5)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .data()
                .to_vec_f32()
                .unwrap()[0]
        },
        &gb_vals,
        1e-3,
    );
}

#[test]
fn test_should_backprop_through_mel_spectrogram_and_multires_stft_loss() {
    let dev = cpu_dev();
    let pred_vals: Vec<f32> = (0..128)
        .map(|i| 0.25 * ((i as f32) * 0.17).sin() + 0.1 * ((i as f32) * 0.43).cos())
        .collect();
    let tgt_vals: Vec<f32> = (0..128)
        .map(|i| 0.20 * ((i as f32) * 0.21).sin() - 0.12 * ((i as f32) * 0.37).cos())
        .collect();

    let cfg = MelSpecConfig {
        sample_rate: 16_000,
        n_fft: 32,
        hop_length: 16,
        n_mel: 12,
        fmin: 0.0,
        fmax: 8_000.0,
        min_val: 1e-5,
    };
    let wav = Variable::param(Tensor::from_slice_f32(&dev, &pred_vals, [1, 128]).unwrap());
    let mel = mel_spectrogram(&wav, cfg).unwrap();
    assert_eq!(mel.dims()[0], 1);
    assert_eq!(mel.dims()[2], 12);
    mel.mean_all().unwrap().backward().unwrap();
    let g_mel = wav.grad().unwrap().to_vec_f32().unwrap();
    assert!(g_mel.iter().all(|v| v.is_finite()));
    assert!(g_mel.iter().any(|v| v.abs() > 1e-4));

    let pred = Variable::param(Tensor::from_slice_f32(&dev, &pred_vals, [1, 128]).unwrap());
    let tgt = Variable::constant(Tensor::from_slice_f32(&dev, &tgt_vals, [1, 128]).unwrap());
    let loss = multi_res_stft_loss(&pred, &tgt, &[(32, 16), (64, 32)]).unwrap();
    let lv = loss.data().to_vec_f32().unwrap()[0];
    assert!(lv.is_finite() && lv > 0.0);
    loss.backward().unwrap();
    let g_stft = pred.grad().unwrap().to_vec_f32().unwrap();
    assert!(g_stft.iter().all(|v| v.is_finite()));
    assert!(g_stft.iter().any(|v| v.abs() > 1e-4));
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_fused_gpu_audio_custom_functions_on_metal() {
    use tensa_autograd::{FusedAdaIn1dFn, FusedAdaIn1dLeakyReluFn, FusedSnake1dFn, FusedStftFn};
    use tensa_metal::MetalContext;
    use tensa_ops::TrainBackend;

    let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
    let audio_ops = Arc::new(ctx.load_audio_ops().expect("SharedAudioOps"));
    let dev = Device::new(Arc::clone(&ctx)).unwrap();

    let x_vals: Vec<f32> = (0..2 * 8 * 4).map(|i| -0.5 + 0.02 * (i as f32)).collect();
    let log_a_vals = vec![-0.3_f32, 0.1, 0.4, 0.6];
    let gb_vals: Vec<f32> = (0..2 * 8).map(|i| -0.2 + 0.05 * (i as f32)).collect();

    // FusedSnake1dFn (channel-last [B, T, C] + log_alpha) vs generic snake1d
    let x_ref = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 8, 4]).unwrap());
    let la_ref = Variable::param(Tensor::from_slice_f32(&dev, &log_a_vals, [4]).unwrap());
    let alpha_ref = la_ref.exp().unwrap();
    let x_bct = x_ref.transpose(1, 2).unwrap();
    let y_ref = snake1d(&x_bct, &alpha_ref)
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    y_ref
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();

    let x_f = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 8, 4]).unwrap());
    let la_f = Variable::param(Tensor::from_slice_f32(&dev, &log_a_vals, [4]).unwrap());
    let y_f = FusedSnake1dFn::apply(Arc::clone(&audio_ops), &x_f, &la_f).unwrap();
    y_f.square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();

    for (a, b) in y_ref
        .data()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&y_f.data().to_vec_f32().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-4,
            "FusedSnake1d fwd mismatch: {a} vs {b}"
        );
    }
    for (a, b) in x_ref
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&x_f.grad().unwrap().to_vec_f32().unwrap())
    {
        assert!((a - b).abs() < 1e-4, "FusedSnake1d dx mismatch: {a} vs {b}");
    }
    for (a, b) in la_ref
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&la_f.grad().unwrap().to_vec_f32().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-4,
            "FusedSnake1d dlog_a mismatch: {a} vs {b}"
        );
    }

    // FusedAdaIn1dFn (channel-last [B, T, C]) vs generic adain1d ([B, C, T])
    let x2_ref = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 8, 4]).unwrap());
    let gb_ref = Variable::param(Tensor::from_slice_f32(&dev, &gb_vals, [2, 8]).unwrap());
    adain1d(&x2_ref.transpose(1, 2).unwrap(), &gb_ref, true, 1e-5)
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();

    let x2_f = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 8, 4]).unwrap());
    let gb_f = Variable::param(Tensor::from_slice_f32(&dev, &gb_vals, [2, 8]).unwrap());
    FusedAdaIn1dFn::apply(Arc::clone(&audio_ops), &x2_f, &gb_f, true, 1e-5)
        .unwrap()
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();

    for (a, b) in x2_ref
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&x2_f.grad().unwrap().to_vec_f32().unwrap())
    {
        assert!((a - b).abs() < 1e-4, "FusedAdaIn1d dx mismatch: {a} vs {b}");
    }
    for (a, b) in gb_ref
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&gb_f.grad().unwrap().to_vec_f32().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-4,
            "FusedAdaIn1d dgb mismatch: {a} vs {b}"
        );
    }

    // FusedAdaIn1dLeakyReluFn vs generic adain1d + leaky_relu
    let x3_ref = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 8, 4]).unwrap());
    let gb3_ref = Variable::param(Tensor::from_slice_f32(&dev, &gb_vals, [2, 8]).unwrap());
    let pre3 = adain1d(&x3_ref.transpose(1, 2).unwrap(), &gb3_ref, true, 1e-5)
        .unwrap()
        .transpose(1, 2)
        .unwrap();
    let y3_ref = pre3.leaky_relu(0.1).unwrap();
    y3_ref
        .square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();

    let x3_f = Variable::param(Tensor::from_slice_f32(&dev, &x_vals, [2, 8, 4]).unwrap());
    let gb3_f = Variable::param(Tensor::from_slice_f32(&dev, &gb_vals, [2, 8]).unwrap());
    let y3_f =
        FusedAdaIn1dLeakyReluFn::apply(Arc::clone(&audio_ops), &x3_f, &gb3_f, true, 1e-5, 0.1)
            .unwrap();
    y3_f.square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();

    for (a, b) in y3_ref
        .data()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&y3_f.data().to_vec_f32().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-4,
            "FusedAdaIn1dLeakyRelu fwd mismatch: {a} vs {b}"
        );
    }
    for (a, b) in x3_ref
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&x3_f.grad().unwrap().to_vec_f32().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-4,
            "FusedAdaIn1dLeakyRelu dx mismatch: {a} vs {b}"
        );
    }
    for (a, b) in gb3_ref
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(&gb3_f.grad().unwrap().to_vec_f32().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-4,
            "FusedAdaIn1dLeakyRelu dgb mismatch: {a} vs {b}"
        );
    }

    // FusedStftFn forward + backward finite check
    let wav_vals: Vec<f32> = (0..2 * 1024)
        .map(|i| 0.2 * ((i as f32) * 0.05).sin())
        .collect();
    let wav = Variable::param(Tensor::from_slice_f32(&dev, &wav_vals, [2, 1024]).unwrap());
    let spec = FusedStftFn::apply(audio_ops, &wav, 256, 64, true).unwrap();
    spec.square()
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();
    let g_wav = wav.grad().unwrap().to_vec_f32().unwrap();
    assert_eq!(g_wav.len(), 2 * 1024);
    assert!(g_wav.iter().all(|v| v.is_finite()));
    assert!(g_wav.iter().any(|v| v.abs() > 1e-5));
}
