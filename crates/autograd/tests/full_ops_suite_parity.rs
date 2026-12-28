//! Finite-difference gradient parity tests for the complete M3-PR1 cross-modal operator suite
//! across CPU and Apple Metal (`clade:DES-497`, M3-PR1).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::sync::Arc;

use anyhow::Result;
use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Conv3dConfig, Variable, adaptive_avg_pool2d, avg_pool2d,
    batch_norm, conv_transpose1d, conv_transpose2d, conv1d, conv2d, conv3d, dora_linear,
    fake_quantize_ste, grid_sample_2d, group_norm, gru_forward, layer_norm, lstm_forward,
    max_pool2d, moe_grouped_ffn, no_grad, rope_1d, rope_2d, rope_3d, sdpa_general,
    selective_scan_ssm, spectral_norm, stft_diff, weight_norm,
};
use tensa_conformance::{ParityTolerance, assert_parity};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

const FD_EPS: f32 = 1e-3;

fn fd_check<B: PrimBackend>(
    dev: &Device<B>,
    name: &str,
    init: &[f32],
    shape: impl Into<Shape>,
    f: impl Fn(&Variable<B>) -> Result<Variable<B>>,
) -> Result<()> {
    let tol = ParityTolerance {
        max_abs_err: 2.5e-2,
        min_cosine_sim: 0.999,
        max_relative_l2: Some(1.5e-2),
    };
    let shape = shape.into();
    let x = Variable::param(Tensor::from_slice_f32(dev, init, shape.clone())?);
    let loss = f(&x)?;
    loss.backward()?;
    let analytic = x.grad().expect("grad").to_vec_f32()?;

    let mut numeric = vec![0.0_f32; init.len()];
    for i in 0..init.len() {
        let mut p = init.to_vec();
        p[i] += FD_EPS;
        let mut m = init.to_vec();
        m[i] -= FD_EPS;
        let lp = no_grad(|| {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &p, shape.clone())?);
            Ok::<f32, anyhow::Error>(f(&v)?.data().item_f32()?)
        })?;
        let lm = no_grad(|| {
            let v = Variable::constant(Tensor::from_slice_f32(dev, &m, shape.clone())?);
            Ok::<f32, anyhow::Error>(f(&v)?.data().item_f32()?)
        })?;
        numeric[i] = ((f64::from(lp) - f64::from(lm)) / (2.0 * f64::from(FD_EPS))) as f32;
    }
    assert_parity(name, &analytic, &numeric, tol)?;
    Ok(())
}

fn seq_vals(n: usize, freq: f32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + 1.0) * freq).sin() * scale)
        .collect()
}

fn run_full_ops_suite<B: PrimBackend + tensa_ops::TrainBackend>(
    dev: &Device<B>,
    label: &str,
) -> Result<()> {
    // 1. Conv1d (groups=2, dilation=2, stride=2, padding=1) -> dX & dW
    let c1_x = seq_vals(2 * 4 * 9, 0.23, 0.7);
    let c1_w = seq_vals(6 * 2 * 3, 0.31, 0.4);
    let c1_b = seq_vals(6, 0.19, 0.2);
    let c1_cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 2,
    };
    let c1_w_c = Variable::constant(Tensor::from_slice_f32(dev, &c1_w, [6, 2, 3])?);
    let c1_b_c = Variable::constant(Tensor::from_slice_f32(dev, &c1_b, [6])?);
    let c1_x_c = Variable::constant(Tensor::from_slice_f32(dev, &c1_x, [2, 4, 9])?);
    fd_check(dev, &format!("{label}:conv1d_dx"), &c1_x, [2, 4, 9], |x| {
        Ok(conv1d(x, &c1_w_c, Some(&c1_b_c), c1_cfg)?
            .square()?
            .mean_all()?)
    })?;
    fd_check(dev, &format!("{label}:conv1d_dw"), &c1_w, [6, 2, 3], |w| {
        Ok(conv1d(&c1_x_c, w, Some(&c1_b_c), c1_cfg)?
            .square()?
            .mean_all()?)
    })?;

    // 2. Conv2d (groups=2, stride=(2,1), padding=(1,1)) -> dX & dW
    let c2_x = seq_vals(2 * 4 * 5 * 5, 0.17, 0.6);
    let c2_w = seq_vals(4 * 2 * 3 * 3, 0.29, 0.35);
    let c2_cfg = Conv2dConfig {
        stride: (2, 1),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 2,
    };
    let c2_w_c = Variable::constant(Tensor::from_slice_f32(dev, &c2_w, [4, 2, 3, 3])?);
    let c2_x_c = Variable::constant(Tensor::from_slice_f32(dev, &c2_x, [2, 4, 5, 5])?);
    fd_check(
        dev,
        &format!("{label}:conv2d_dx"),
        &c2_x,
        [2, 4, 5, 5],
        |x| Ok(conv2d(x, &c2_w_c, None, c2_cfg)?.square()?.mean_all()?),
    )?;
    fd_check(
        dev,
        &format!("{label}:conv2d_dw"),
        &c2_w,
        [4, 2, 3, 3],
        |w| Ok(conv2d(&c2_x_c, w, None, c2_cfg)?.square()?.mean_all()?),
    )?;

    // 3. Conv3d (Video 3D conv) -> dX & dW
    let c3_x = seq_vals(2 * 2 * 3 * 3 * 3, 0.21, 0.6);
    let c3_w = seq_vals(3 * 2 * 2 * 2 * 2, 0.37, 0.3);
    let c3_cfg = Conv3dConfig::default();
    let c3_w_c = Variable::constant(Tensor::from_slice_f32(dev, &c3_w, [3, 2, 2, 2, 2])?);
    let c3_x_c = Variable::constant(Tensor::from_slice_f32(dev, &c3_x, [2, 2, 3, 3, 3])?);
    fd_check(
        dev,
        &format!("{label}:conv3d_dx"),
        &c3_x,
        [2, 2, 3, 3, 3],
        |x| Ok(conv3d(x, &c3_w_c, None, c3_cfg)?.square()?.mean_all()?),
    )?;
    fd_check(
        dev,
        &format!("{label}:conv3d_dw"),
        &c3_w,
        [3, 2, 2, 2, 2],
        |w| Ok(conv3d(&c3_x_c, w, None, c3_cfg)?.square()?.mean_all()?),
    )?;

    // 4. ConvTranspose1d & ConvTranspose2d -> dX & dW
    let ct1_x = seq_vals(2 * 3 * 4, 0.25, 0.6);
    let ct1_w = seq_vals(3 * 2 * 3, 0.19, 0.4);
    let ct1_cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let ct1_w_c = Variable::constant(Tensor::from_slice_f32(dev, &ct1_w, [3, 2, 3])?);
    let ct1_x_c = Variable::constant(Tensor::from_slice_f32(dev, &ct1_x, [2, 3, 4])?);
    fd_check(
        dev,
        &format!("{label}:conv_transpose1d_dx"),
        &ct1_x,
        [2, 3, 4],
        |x| {
            Ok(conv_transpose1d(x, &ct1_w_c, None, ct1_cfg, 1)?
                .square()?
                .mean_all()?)
        },
    )?;
    fd_check(
        dev,
        &format!("{label}:conv_transpose1d_dw"),
        &ct1_w,
        [3, 2, 3],
        |w| {
            Ok(conv_transpose1d(&ct1_x_c, w, None, ct1_cfg, 1)?
                .square()?
                .mean_all()?)
        },
    )?;

    let ct2_x = seq_vals(2 * 3 * 3, 0.27, 0.6);
    let ct2_w = seq_vals(2 * 2 * 2 * 2, 0.33, 0.4);
    let ct2_cfg = Conv2dConfig {
        stride: (2, 2),
        padding: (0, 0),
        dilation: (1, 1),
        groups: 1,
    };
    let ct2_w_c = Variable::constant(Tensor::from_slice_f32(dev, &ct2_w, [2, 2, 2, 2])?);
    fd_check(
        dev,
        &format!("{label}:conv_transpose2d_dx"),
        &ct2_x,
        [1, 2, 3, 3],
        |x| {
            Ok(conv_transpose2d(x, &ct2_w_c, None, ct2_cfg, (0, 0))?
                .square()?
                .mean_all()?)
        },
    )?;

    // 5. Pooling (MaxPool2d, AvgPool2d, AdaptiveAvgPool2d) & grid_sample_2d (both d_in & d_grid!)
    let pool_x: Vec<f32> = (0..32)
        .map(|i| (i as f32) * 0.13 + ((i * 7) % 5) as f32 * 0.3)
        .collect();
    fd_check(
        dev,
        &format!("{label}:max_pool2d"),
        &pool_x,
        [1, 2, 4, 4],
        |x| {
            Ok(max_pool2d(x, (2, 2), (2, 2), (0, 0))?
                .square()?
                .mean_all()?)
        },
    )?;
    fd_check(
        dev,
        &format!("{label}:avg_pool2d"),
        &pool_x,
        [1, 2, 4, 4],
        |x| {
            Ok(avg_pool2d(x, (2, 2), (2, 2), (0, 0))?
                .square()?
                .mean_all()?)
        },
    )?;
    fd_check(
        dev,
        &format!("{label}:adaptive_avg_pool2d"),
        &pool_x,
        [1, 2, 4, 4],
        |x| Ok(adaptive_avg_pool2d(x, (2, 3))?.square()?.mean_all()?),
    )?;

    let gs_grid = vec![-0.4, 0.2, 0.3, -0.3, -0.1, 0.5, 0.6, 0.1];
    let gs_inp_c = Variable::constant(Tensor::from_slice_f32(dev, &pool_x, [1, 2, 4, 4])?);
    let gs_grid_c = Variable::constant(Tensor::from_slice_f32(dev, &gs_grid, [1, 2, 2, 2])?);
    fd_check(
        dev,
        &format!("{label}:grid_sample_din"),
        &pool_x,
        [1, 2, 4, 4],
        |x| Ok(grid_sample_2d(x, &gs_grid_c, true)?.square()?.mean_all()?),
    )?;
    fd_check(
        dev,
        &format!("{label}:grid_sample_dgrid"),
        &gs_grid,
        [1, 2, 2, 2],
        |g| Ok(grid_sample_2d(&gs_inp_c, g, true)?.square()?.mean_all()?),
    )?;

    // 6. BatchNorm, LayerNorm, GroupNorm, SpectralNorm, WeightNorm
    let bn_x = seq_vals(2 * 4 * 3 * 3, 0.31, 1.2);
    let bn_proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(2 * 4 * 3 * 3, 0.23, 0.9),
        [2, 4, 3, 3],
    )?);
    let ln_proj = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(24, 0.29, 0.9),
        [3, 8],
    )?);
    let bn_w = Variable::constant(Tensor::from_slice_f32(dev, &[1.1, 0.9, 1.2, 0.8], [4])?);
    let bn_b = Variable::constant(Tensor::from_slice_f32(dev, &[0.1, -0.1, 0.2, -0.2], [4])?);
    fd_check(
        dev,
        &format!("{label}:batch_norm"),
        &bn_x,
        [2, 4, 3, 3],
        |x| {
            let mut rm = Tensor::zeros(dev, [4], DType::F32)?;
            let mut rv = Tensor::ones(dev, [4], DType::F32)?;
            Ok(batch_norm(
                x,
                &mut rm,
                &mut rv,
                Some(&bn_w),
                Some(&bn_b),
                true,
                0.1,
                1e-5,
            )?
            .mul(&bn_proj)?
            .mean_all()?)
        },
    )?;
    fd_check(
        dev,
        &format!("{label}:group_norm"),
        &bn_x,
        [2, 4, 3, 3],
        |x| {
            Ok(group_norm(x, 2, Some(&bn_w), Some(&bn_b), 1e-5)?
                .mul(&bn_proj)?
                .mean_all()?)
        },
    )?;
    fd_check(
        dev,
        &format!("{label}:layer_norm"),
        &c1_x[..24],
        [3, 8],
        |x| Ok(layer_norm(x, None, None, 1e-5)?.mul(&ln_proj)?.mean_all()?),
    )?;

    // SpectralNorm & WeightNorm
    let sn_w = seq_vals(12, 0.43, 0.9);
    let u_init = Tensor::from_slice_f32(dev, &[0.5, -0.5, 0.7], [3])?;
    let mut u_converged = u_init;
    // Converge u once so Rayleigh quotient derivative is exact at stationary singular vector
    let _ = spectral_norm(
        &Variable::constant(Tensor::from_slice_f32(dev, &sn_w, [3, 4])?),
        &mut u_converged,
        15,
        1e-6,
    )?;
    let sn_target = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(12, 0.17, 1.0),
        [3, 4],
    )?);
    fd_check(dev, &format!("{label}:spectral_norm"), &sn_w, [3, 4], |w| {
        let mut u_tmp = u_converged.clone();
        Ok(spectral_norm(w, &mut u_tmp, 1, 1e-6)?
            .mul(&sn_target)?
            .sum_all()?)
    })?;
    let wn_g = Variable::constant(Tensor::from_slice_f32(dev, &[1.2, 0.8, 1.5], [3, 1])?);
    fd_check(dev, &format!("{label}:weight_norm"), &sn_w, [3, 4], |v| {
        Ok(weight_norm(v, &wn_g, 0, 1e-6)?.mul(&sn_target)?.sum_all()?)
    })?;

    // 7. SDPA general (GQA + causal + differentiable attn_bias) + RoPE 1D / 2D / 3D
    let q_v = seq_vals(4 * 5 * 4, 0.19, 0.6);
    let k_v = seq_vals(2 * 5 * 4, 0.23, 0.6);
    let v_v = seq_vals(2 * 5 * 4, 0.29, 0.6);
    let bias_v = seq_vals(4 * 5 * 5, 0.13, 0.2);
    let q_c = Variable::constant(Tensor::from_slice_f32(dev, &q_v, [1, 4, 5, 4])?);
    let k_c = Variable::constant(Tensor::from_slice_f32(dev, &k_v, [1, 2, 5, 4])?);
    let v_c = Variable::constant(Tensor::from_slice_f32(dev, &v_v, [1, 2, 5, 4])?);
    fd_check(
        dev,
        &format!("{label}:sdpa_dbias"),
        &bias_v,
        [1, 4, 5, 5],
        |b| {
            Ok(sdpa_general(&q_c, &k_c, &v_c, Some(b), true, None)?
                .square()?
                .mean_all()?)
        },
    )?;

    let cos4 = Tensor::from_slice_f32(dev, &seq_vals(4 * 4, 0.2, 1.0), [4, 4])?;
    let sin4 = Tensor::from_slice_f32(dev, &seq_vals(4 * 4, 0.3, 1.0), [4, 4])?;
    let cos2 = Tensor::from_slice_f32(dev, &seq_vals(4 * 2, 0.2, 1.0), [4, 2])?;
    let sin2 = Tensor::from_slice_f32(dev, &seq_vals(4 * 2, 0.3, 1.0), [4, 2])?;
    let cos1 = Tensor::from_slice_f32(dev, &seq_vals(4, 0.2, 1.0), [4, 1])?;
    let sin1 = Tensor::from_slice_f32(dev, &seq_vals(4, 0.3, 1.0), [4, 1])?;
    let rope_x = seq_vals(2 * 4 * 8, 0.17, 0.7);
    let rope_w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(2 * 4 * 8, 0.31, 0.8),
        [2, 4, 8],
    )?);
    fd_check(dev, &format!("{label}:rope_1d"), &rope_x, [2, 4, 8], |x| {
        Ok(rope_1d(x, &cos4, &sin4)?.mul(&rope_w)?.sum_all()?)
    })?;
    fd_check(dev, &format!("{label}:rope_2d"), &rope_x, [2, 4, 8], |x| {
        Ok(rope_2d(x, &cos2, &sin2, &cos2, &sin2)?
            .mul(&rope_w)?
            .sum_all()?)
    })?;
    fd_check(dev, &format!("{label}:rope_3d"), &rope_x, [2, 4, 8], |x| {
        Ok(
            rope_3d(x, (2, 2, 4), &cos1, &sin1, &cos1, &sin1, &cos2, &sin2)?
                .mul(&rope_w)?
                .sum_all()?,
        )
    })?;

    // 8. LSTM, GRU, and Mamba Selective-Scan SSM
    let seq_x = seq_vals(2 * 3 * 4, 0.23, 0.6);
    let h0 = Variable::constant(Tensor::zeros(dev, [2, 3], DType::F32)?);
    let c0 = Variable::constant(Tensor::zeros(dev, [2, 3], DType::F32)?);
    let w_ih_l = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(12 * 4, 0.19, 0.4),
        [12, 4],
    )?);
    let w_hh_l = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(12 * 3, 0.29, 0.4),
        [12, 3],
    )?);
    fd_check(dev, &format!("{label}:lstm_dx"), &seq_x, [2, 3, 4], |x| {
        let (o, _, _) = lstm_forward(x, &h0, &c0, &w_ih_l, &w_hh_l, None)?;
        Ok(o.square()?.mean_all()?)
    })?;

    let w_ih_g = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(9 * 4, 0.17, 0.4),
        [9, 4],
    )?);
    let w_hh_g = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(9 * 3, 0.27, 0.4),
        [9, 3],
    )?);
    fd_check(dev, &format!("{label}:gru_dx"), &seq_x, [2, 3, 4], |x| {
        let (o, _) = gru_forward(x, &h0, &w_ih_g, &w_hh_g, None, None)?;
        Ok(o.square()?.mean_all()?)
    })?;

    let ssm_dt = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.25_f32; 2 * 3 * 4],
        [2, 3, 4],
    )?);
    let ssm_a = Variable::constant(Tensor::from_slice_f32(dev, &[-1.2_f32; 4 * 2], [4, 2])?);
    let ssm_b = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(2 * 3 * 2, 0.31, 0.5),
        [2, 3, 2],
    )?);
    let ssm_c = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(2 * 3 * 2, 0.41, 0.5),
        [2, 3, 2],
    )?);
    let ssm_d = Variable::constant(Tensor::from_slice_f32(dev, &[0.5, 0.6, 0.7, 0.8], [4])?);
    fd_check(
        dev,
        &format!("{label}:mamba_ssm_du"),
        &seq_x,
        [2, 3, 4],
        |u| {
            Ok(
                selective_scan_ssm(u, &ssm_dt, &ssm_a, &ssm_b, &ssm_c, &ssm_d)?
                    .square()?
                    .mean_all()?,
            )
        },
    )?;

    // 9. MoE Top-2 Grouped FFN -> dX + router logits + aux_loss
    let moe_x = seq_vals(4 * 6, 0.19, 0.6);
    let router_logits = vec![
        1.5, 0.8, -0.5, -1.2, -0.8, 1.4, 0.9, -1.0, -1.1, -0.4, 1.6, 0.7, 0.9, -1.2, -0.3, 1.5,
    ];
    let router_c = Variable::constant(Tensor::from_slice_f32(dev, &router_logits, [4, 4])?);
    let exp_w1: Vec<Variable<B>> = (0..4)
        .map(|e| {
            Ok(Variable::constant(Tensor::from_slice_f32(
                dev,
                &seq_vals(8 * 6, 0.13 + (e as f32) * 0.05, 0.35),
                [8, 6],
            )?))
        })
        .collect::<Result<_>>()?;
    let exp_w2: Vec<Variable<B>> = (0..4)
        .map(|e| {
            Ok(Variable::constant(Tensor::from_slice_f32(
                dev,
                &seq_vals(6 * 8, 0.17 + (e as f32) * 0.04, 0.35),
                [6, 8],
            )?))
        })
        .collect::<Result<_>>()?;
    fd_check(dev, &format!("{label}:moe_dx"), &moe_x, [4, 6], |x| {
        let m = moe_grouped_ffn(x, &router_c, &exp_w1, &exp_w2, 2)?;
        Ok(m.output
            .square()?
            .mean_all()?
            .add(&m.aux_loss.mul_scalar(0.01)?)?)
    })?;
    let moe_x_c = Variable::constant(Tensor::from_slice_f32(dev, &moe_x, [4, 6])?);
    fd_check(
        dev,
        &format!("{label}:moe_drouter"),
        &router_logits,
        [4, 4],
        |r| {
            let m = moe_grouped_ffn(&moe_x_c, r, &exp_w1, &exp_w2, 2)?;
            Ok(m.output
                .square()?
                .mean_all()?
                .add(&m.aux_loss.mul_scalar(0.1)?)?)
        },
    )?;

    // 10. QAT (STE) & DoRA Linear
    let qat_in = Variable::param(Tensor::from_slice_f32(
        dev,
        &[-20.0, -0.37, 0.62, 20.0],
        [4],
    )?);
    let qat_out = fake_quantize_ste(&qat_in, 0.1, 0.0, -127, 127)?;
    assert_eq!(qat_out.data().to_vec_f32()?, [-12.7, -0.4, 0.6, 12.7]);
    qat_out.sum_all()?.backward()?;
    assert_eq!(
        qat_in.grad().expect("qat").to_vec_f32()?,
        [0.0, 1.0, 1.0, 0.0]
    );

    let dora_x = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(3 * 6, 0.21, 0.7),
        [3, 6],
    )?);
    let dora_w0 = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(5 * 6, 0.17, 0.5),
        [5, 6],
    )?);
    let dora_a = seq_vals(2 * 6, 0.23, 0.3);
    let dora_b = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(5 * 2, 0.29, 0.3),
        [5, 2],
    )?);
    let dora_m = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[1.1, 0.9, 1.0, 1.2, 0.8],
        [5, 1],
    )?);
    fd_check(dev, &format!("{label}:dora_da"), &dora_a, [2, 6], |la| {
        Ok(
            dora_linear(&dora_x, &dora_w0, la, &dora_b, &dora_m, 2.0, None, 1e-6)?
                .square()?
                .mean_all()?,
        )
    })?;

    // 11. Differentiable STFT exact adjoint check
    let sig = seq_vals(32, 0.37, 0.8);
    let spec_w = Variable::constant(Tensor::from_slice_f32(
        dev,
        &seq_vals(5 * 9 * 2, 0.23, 0.5),
        [5, 9, 2],
    )?);
    fd_check(dev, &format!("{label}:stft_diff"), &sig, [32], |s| {
        Ok(stft_diff(s, 16, 4, None)?.mul(&spec_w)?.sum_all()?)
    })?;

    Ok(())
}

#[test]
fn test_should_pass_full_m3_ops_suite_finite_diff_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_full_ops_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_full_m3_ops_suite_finite_diff_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_full_ops_suite(&dev, "metal")
}
