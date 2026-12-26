//! End-to-end `tensa-nn` audio layer composition tests (`Conv1d`, `AdaIn1d`, `Snake1d`,
//! `MelSpectrogram`, `MultiResStftLoss`).
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::disallowed_methods)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::{Conv1dConfig, Variable};
use tensa_cpu::CpuContext;
use tensa_nn::{AdaIn1d, Conv1d, MelSpecConfig, MelSpectrogram, Module, MultiResStftLoss, Snake1d};
use tensa_tensor::{Device, Tensor};

#[test]
fn test_should_run_end_to_end_nn_audio_block_forward_and_backward() {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();

    let conv = Conv1d::new(
        &dev,
        4,
        4,
        3,
        Conv1dConfig {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        true,
    )
    .unwrap();
    let adain = AdaIn1d::new(&dev, 8, 4).unwrap();
    let snake = Snake1d::new(&dev, 4).unwrap();
    let out_proj = Conv1d::new(&dev, 4, 1, 1, Conv1dConfig::default(), true).unwrap();
    let mel = MelSpectrogram::new(MelSpecConfig {
        sample_rate: 16_000,
        n_fft: 32,
        hop_length: 16,
        n_mel: 12,
        fmin: 0.0,
        fmax: 8_000.0,
        min_val: 1e-5,
    })
    .unwrap();
    let stft_loss = MultiResStftLoss::new(vec![(32, 16), (64, 32)]);

    let mut params = BTreeMap::new();
    conv.named_parameters("conv", &mut params);
    adain.named_parameters("adain", &mut params);
    snake.named_parameters("snake", &mut params);
    out_proj.named_parameters("out", &mut params);
    assert!(params.contains_key("snake.alpha"));
    assert!(params.contains_key("adain.fc.weight"));

    let x_data: Vec<f32> = (0..4 * 128)
        .map(|i| 0.1 * ((i as f32) * 0.13).sin())
        .collect();
    let style_data: Vec<f32> = (0..8).map(|i| 0.2 * (i as f32) - 0.5).collect();
    let tgt_data: Vec<f32> = (0..128).map(|i| 0.2 * ((i as f32) * 0.19).cos()).collect();

    let x = Variable::constant(Tensor::from_slice_f32(&dev, &x_data, [1, 4, 128]).unwrap());
    let style = Variable::constant(Tensor::from_slice_f32(&dev, &style_data, [1, 8]).unwrap());
    let tgt = Variable::constant(Tensor::from_slice_f32(&dev, &tgt_data, [1, 128]).unwrap());

    let h = conv.forward(&x).unwrap();
    let h = adain.forward(&h, &style).unwrap();
    let h = snake.forward(&h).unwrap();
    let wav = out_proj.forward(&h).unwrap().reshape([1, 128]).unwrap();

    let m = mel.forward(&wav).unwrap();
    assert_eq!(m.dims()[2], 12);

    let loss = stft_loss.forward(&wav, &tgt).unwrap();
    loss.backward().unwrap();

    for (name, p) in &params {
        let g = p
            .var()
            .grad()
            .unwrap_or_else(|| panic!("missing grad for {name}"));
        let gv = g.to_vec_f32().unwrap();
        assert!(
            gv.iter().all(|v| v.is_finite()),
            "non-finite grad in {name}"
        );
        assert!(gv.iter().any(|v| v.abs() > 1e-6), "all-zero grad in {name}");
    }
}
