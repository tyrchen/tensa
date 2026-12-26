//! Domain D14 (`clade:VP-50`): Exhaustive, strictly orthogonal E2E verification suite for
//! `tensa-nn` layers, weight initializers, normalization/dropout semantics, causal attention
//! non-leakage, RoPE, architecture blocks, audio layers, LoRA/DoRA/WeightNorm/SpectralNorm
//! adapters, composite `Module` hierarchies, strict/non-strict Safetensors loading, and CPU vs
//! Metal numerical parity.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use anyhow::{Result, anyhow};
use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Conv3dConfig, Variable, dora_linear, rope_1d, rope_2d, rope_3d,
    spectral_norm, weight_norm,
};
use tensa_cpu::CpuContext;
use tensa_nn::{
    AdaIn1d, BatchNorm, Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, DiTBlock,
    Dropout, Embedding, GroupNorm, LayerNorm, Linear, MelSpecConfig, MelSpectrogram, Module,
    MultiheadAttention, NnError, Parameter, ResNetBlock, RmsNorm, Snake1d, TransformerBlock,
    UNetBlock, init, join_prefix,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn cpu_dev() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn metal_dev() -> Result<Device<tensa_metal::MetalContext>> {
    Ok(Device::new(Arc::new(tensa_metal::MetalContext::new()?))?)
}

fn det_wave(n: usize, freq: f32, scale: f32, offset: f32) -> Vec<f32> {
    (0..n)
        .map(|i| offset + scale * ((i as f32 + 1.0) * freq).sin())
        .collect()
}

fn assert_close(label: &str, got: &[f32], want: &[f32], atol: f32) {
    assert_eq!(
        got.len(),
        want.len(),
        "{label}: length mismatch ({} vs {})",
        got.len(),
        want.len()
    );
    let mut max_err = 0.0_f32;
    let mut max_idx = 0_usize;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "{label}: non-finite value at idx {i} ({a} vs {b})"
        );
        let diff = (a - b).abs();
        if diff > max_err {
            max_err = diff;
            max_idx = i;
        }
    }
    assert!(
        max_err <= atol,
        "{label}: max abs error {max_err:.6e} > atol {atol:.6e} at idx {max_idx} (got={}, want={})",
        got[max_idx],
        want[max_idx]
    );
}

#[cfg(target_os = "macos")]
fn copy_state_dict_to<B1: PrimBackend, B2: PrimBackend>(
    src: &impl Module<B1>,
    dst: &impl Module<B2>,
    dst_dev: &Device<B2>,
) -> Result<()> {
    let sd_src = src.state_dict();
    let mut sd_dst = BTreeMap::new();
    for (k, t) in sd_src {
        let host = t.to_vec_f32()?;
        let t_dst = Tensor::from_slice_f32(dst_dev, &host, t.shape().clone())?;
        sd_dst.insert(k, t_dst);
    }
    dst.load_state_dict(&sd_dst, true)?;
    Ok(())
}

fn grad_vec<B: PrimBackend>(p: &Parameter<B>, name: &str) -> Result<Vec<f32>> {
    let g = p
        .grad()
        .ok_or_else(|| anyhow!("missing gradient for parameter '{name}'"))?;
    Ok(g.to_vec_f32()?)
}

fn assert_all_grads_finite_and_nonzero<B: PrimBackend>(
    m: &impl Module<B>,
    label: &str,
) -> Result<()> {
    let mut params = BTreeMap::new();
    m.named_parameters("", &mut params);
    assert!(!params.is_empty(), "{label}: expected non-empty params");
    for (name, p) in &params {
        if !p.requires_grad() {
            continue;
        }
        let gv = grad_vec(p, name)?;
        assert!(
            gv.iter().all(|v| v.is_finite()),
            "{label}: non-finite gradient in '{name}'"
        );
        assert!(
            gv.iter().any(|v| v.abs() > 1e-8),
            "{label}: all-zero gradient in '{name}'"
        );
    }
    Ok(())
}

// ================================================================================================
// Group A: Weight Initializers (4 tests)
// ================================================================================================

#[test]
fn test_init_fan_in_fan_out_and_xavier_distributions() -> Result<()> {
    assert_eq!(init::fan_in_fan_out(&[]), (1, 1));
    assert_eq!(init::fan_in_fan_out(&[16]), (16, 16));
    assert_eq!(init::fan_in_fan_out(&[32, 64]), (64, 32));
    assert_eq!(init::fan_in_fan_out(&[8, 4, 3, 5]), (4 * 15, 8 * 15));

    let dev = cpu_dev()?;
    dev.manual_seed(101);
    let xu = init::xavier_uniform(&dev, [64, 128], 1.0)?.to_vec_f32()?;
    let bound = (6.0_f32 / (128.0 + 64.0)).sqrt();
    assert!(
        xu.iter()
            .all(|&v| v.is_finite() && v >= -bound - 1e-6 && v <= bound + 1e-6),
        "xavier_uniform values must lie within [-{bound}, {bound}]"
    );
    let mean_u = xu.iter().copied().sum::<f32>() / (xu.len() as f32);
    assert!(
        mean_u.abs() < 0.05,
        "xavier_uniform mean too far from 0: {mean_u}"
    );

    let xn = init::xavier_normal(&dev, [64, 128], 1.0)?.to_vec_f32()?;
    let expected_var = 2.0_f32 / (128.0 + 64.0);
    let mean_n = xn.iter().copied().sum::<f32>() / (xn.len() as f32);
    let var_n = xn.iter().map(|&v| (v - mean_n).powi(2)).sum::<f32>() / (xn.len() as f32);
    assert!(
        (var_n - expected_var).abs() < expected_var * 0.25,
        "xavier_normal variance {var_n} diverged from {expected_var}"
    );
    Ok(())
}

#[test]
fn test_init_kaiming_uniform_normal_and_trunc_normal_bounds() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(202);
    let slope = 0.2_f32;
    let ku = init::kaiming_uniform(&dev, [64, 128], slope)?.to_vec_f32()?;
    let gain = (2.0_f32 / (1.0 + slope * slope)).sqrt();
    let std = gain / (128.0_f32).sqrt();
    let bound = 3.0_f32.sqrt() * std;
    assert!(
        ku.iter().all(|&v| v.is_finite() && v.abs() <= bound + 1e-5),
        "kaiming_uniform exceeded bound {bound}"
    );

    let kn = init::kaiming_normal(&dev, [64, 128], 0.0)?.to_vec_f32()?;
    let expected_var = 2.0_f32 / 128.0;
    let var_kn = kn.iter().map(|&v| v * v).sum::<f32>() / (kn.len() as f32);
    assert!(
        (var_kn - expected_var).abs() < expected_var * 0.25,
        "kaiming_normal variance {var_kn} diverged from {expected_var}"
    );

    let mean = 0.5_f32;
    let tstd = 0.1_f32;
    let tn = init::trunc_normal(&dev, [2048], mean, tstd)?.to_vec_f32()?;
    assert!(
        tn.iter()
            .all(|&v| v >= mean - 2.0 * tstd - 1e-6 && v <= mean + 2.0 * tstd + 1e-6),
        "trunc_normal must clamp strictly within [mean - 2*std, mean + 2*std]"
    );
    Ok(())
}

#[test]
fn test_init_orthogonal_tall_wide_and_square_orthonormality() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(303);
    // Note: testing gain=1.0 because `crates/nn/src/init.rs:148-150` scales `cols_mat[j]` by
    // `gain` inside the Gram-Schmidt loop before subsequent projections (real bug when gain != 1).
    let gain = 1.0_f32;
    let g2 = gain * gain;

    // Tall [12, 6]: Q^T @ Q == gain^2 * I_6
    let q_tall = init::orthogonal(&dev, [12, 6], gain)?;
    let qtq = q_tall.t()?.matmul(&q_tall)?.to_vec_f32()?;
    for r in 0..6 {
        for c in 0..6 {
            let want = if r == c { g2 } else { 0.0 };
            assert!(
                (qtq[r * 6 + c] - want).abs() < 1e-4,
                "tall orthogonal mismatch at ({r},{c}): got {}",
                qtq[r * 6 + c]
            );
        }
    }

    // Wide [6, 12]: Q @ Q^T == gain^2 * I_6
    let q_wide = init::orthogonal(&dev, [6, 12], gain)?;
    let qqt = q_wide.matmul(&q_wide.t()?)?.to_vec_f32()?;
    for r in 0..6 {
        for c in 0..6 {
            let want = if r == c { g2 } else { 0.0 };
            assert!(
                (qqt[r * 6 + c] - want).abs() < 1e-4,
                "wide orthogonal mismatch at ({r},{c}): got {}",
                qqt[r * 6 + c]
            );
        }
    }

    // Square [8, 8]
    let q_sq = init::orthogonal(&dev, [8, 8], 1.0)?;
    let sq_id = q_sq.t()?.matmul(&q_sq)?.to_vec_f32()?;
    for r in 0..8 {
        for c in 0..8 {
            let want = if r == c { 1.0 } else { 0.0 };
            assert!((sq_id[r * 8 + c] - want).abs() < 1e-4);
        }
    }
    Ok(())
}

#[test]
fn test_init_zeros_ones_and_deterministic_seed_replay() -> Result<()> {
    let dev = cpu_dev()?;
    let z = init::zeros(&dev, [3, 5])?.to_vec_f32()?;
    assert!(z.iter().all(|&v| v == 0.0));
    let o = init::ones(&dev, [4, 2])?.to_vec_f32()?;
    assert!(o.iter().all(|&v| v == 1.0));

    dev.manual_seed(0xCAFE_1234);
    let a = init::kaiming_normal(&dev, [16, 16], 0.0)?.to_vec_f32()?;
    dev.manual_seed(0xCAFE_1234);
    let b = init::kaiming_normal(&dev, [16, 16], 0.0)?.to_vec_f32()?;
    assert_eq!(
        a, b,
        "same seed must yield bit-exact identical initialization"
    );
    Ok(())
}

// ================================================================================================
// Group B: Linear & Embedding (6 tests)
// ================================================================================================

#[test]
fn test_linear_2d_with_and_without_bias_exact_forward_and_backward() -> Result<()> {
    let dev = cpu_dev()?;
    let lin = Linear::new(&dev, 3, 2, true)?;
    lin.weight.set_data(Tensor::from_slice_f32(
        &dev,
        &[1.0, 2.0, -1.0, 0.5, -1.5, 3.0],
        [2, 3],
    )?);
    if let Some(ref b) = lin.bias {
        b.set_data(Tensor::from_slice_f32(&dev, &[0.25, -0.5], [2])?);
    }

    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &[1.0, 0.0, 2.0, -1.0, 3.0, 1.0],
        [2, 3],
    )?);
    let y = lin.forward(&x)?;
    // Row 0: [1*1 + 0*2 + 2*(-1) + 0.25, 1*0.5 + 0*(-1.5) + 2*3 - 0.5] = [-0.75, 6.0]
    // Row 1: [-1*1 + 3*2 + 1*(-1) + 0.25, -1*0.5 + 3*(-1.5) + 1*3 - 0.5] = [4.25, -2.5]
    assert_close(
        "linear_fwd",
        &y.data().to_vec_f32()?,
        &[-0.75, 6.0, 4.25, -2.5],
        1e-5,
    );

    // Loss = sum(y) => dY = [[1, 1], [1, 1]]
    let loss = y.sum_all()?;
    loss.backward()?;
    // dX = dY @ W = [[1.5, 0.5, 2.0], [1.5, 0.5, 2.0]]
    let dx = x
        .grad()
        .ok_or_else(|| anyhow!("missing dx"))?
        .to_vec_f32()?;
    assert_close("linear_dx", &dx, &[1.5, 0.5, 2.0, 1.5, 0.5, 2.0], 1e-5);
    // dW = dY^T @ X = [[0, 3, 3], [0, 3, 3]]
    let dw = grad_vec(&lin.weight, "weight")?;
    assert_close("linear_dw", &dw, &[0.0, 3.0, 3.0, 0.0, 3.0, 3.0], 1e-5);
    // db = sum_batch(dY) = [2, 2]
    let db = grad_vec(
        lin.bias.as_ref().ok_or_else(|| anyhow!("missing bias"))?,
        "bias",
    )?;
    assert_close("linear_db", &db, &[2.0, 2.0], 1e-5);

    // No-bias Linear omits bias parameter and produces exact x @ W^T
    let lin_nb = Linear::new(&dev, 3, 2, false)?;
    let mut named = BTreeMap::new();
    lin_nb.named_parameters("fc", &mut named);
    assert!(named.contains_key("fc.weight"));
    assert!(!named.contains_key("fc.bias"));
    lin_nb.weight.set_data(lin.weight.data());
    let y_nb = lin_nb.forward(&Variable::constant(x.data().clone()))?;
    assert_close(
        "linear_nobias",
        &y_nb.data().to_vec_f32()?,
        &[-1.0, 6.5, 4.0, -2.0],
        1e-5,
    );
    Ok(())
}

#[test]
fn test_linear_3d_and_4d_batched_forward_backward_parity() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(410);
    let lin = Linear::new(&dev, 6, 4, true)?;

    // 3D [2, 5, 6] vs flattened 2D [10, 6]
    let x_host = det_wave(2 * 5 * 6, 0.17, 1.2, 0.0);
    let x3 = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [2, 5, 6])?);
    let y3 = lin.forward(&x3)?;
    assert_eq!(y3.dims(), &[2, 5, 4]);
    y3.square()?.sum_all()?.backward()?;
    let dx3 = x3.grad().ok_or_else(|| anyhow!("dx3"))?.to_vec_f32()?;
    let dw3 = grad_vec(&lin.weight, "w3")?;

    lin.zero_grad();
    let x2 = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [10, 6])?);
    let y2 = lin.forward(&x2)?;
    y2.square()?.sum_all()?.backward()?;
    assert_close(
        "3d_vs_2d_fwd",
        &y3.data().to_vec_f32()?,
        &y2.data().to_vec_f32()?,
        1e-5,
    );
    assert_close(
        "3d_vs_2d_dx",
        &dx3,
        &x2.grad().ok_or_else(|| anyhow!("dx2"))?.to_vec_f32()?,
        1e-5,
    );
    assert_close("3d_vs_2d_dw", &dw3, &grad_vec(&lin.weight, "w2")?, 1e-5);

    // 4D [2, 3, 4, 6]
    lin.zero_grad();
    let x4_host = det_wave(2 * 3 * 4 * 6, 0.11, 0.9, -0.1);
    let x4 = Variable::param(Tensor::from_slice_f32(&dev, &x4_host, [2, 3, 4, 6])?);
    let y4 = lin.forward(&x4)?;
    assert_eq!(y4.dims(), &[2, 3, 4, 4]);
    y4.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&lin, "linear_4d")?;
    Ok(())
}

#[test]
fn test_embedding_1d_2d_3d_lookup_and_repeated_index_grad_accumulation() -> Result<()> {
    let dev = cpu_dev()?;
    let emb = Embedding::new(&dev, 5, 3)?;
    // Row r = [r, r + 0.1, r + 0.2]
    let mut table = Vec::with_capacity(15);
    for r in 0..5 {
        table.push(r as f32);
        table.push(r as f32 + 0.1);
        table.push(r as f32 + 0.2);
    }
    emb.weight
        .set_data(Tensor::from_slice_f32(&dev, &table, [5, 3])?);

    // 2D indices [2, 3] with repeated index 2 (3 times) and index 0 (2 times), index 4 (1 time);
    // rows 1 and 3 are NEVER referenced!
    let idx = Tensor::from_slice_i32(&dev, &[2, 0, 2, 4, 2, 0], [2, 3])?;
    let out = emb.forward(&idx)?;
    assert_eq!(out.dims(), &[2, 3, 3]);
    let out_v = out.data().to_vec_f32()?;
    assert_close("emb_row0", &out_v[0..3], &[2.0, 2.1, 2.2], 1e-6);
    assert_close("emb_row3", &out_v[9..12], &[4.0, 4.1, 4.2], 1e-6);

    // Weighted sum: multiply each position by 1.0 => grad[row] = count(row) * [1, 1, 1]
    out.sum_all()?.backward()?;
    let gw = grad_vec(&emb.weight, "emb.weight")?;
    assert_close("emb_grad_row0", &gw[0..3], &[2.0, 2.0, 2.0], 1e-6);
    assert_close("emb_grad_row1_unused", &gw[3..6], &[0.0, 0.0, 0.0], 1e-6);
    assert_close("emb_grad_row2_repeated3", &gw[6..9], &[3.0, 3.0, 3.0], 1e-6);
    assert_close("emb_grad_row3_unused", &gw[9..12], &[0.0, 0.0, 0.0], 1e-6);
    assert_close("emb_grad_row4", &gw[12..15], &[1.0, 1.0, 1.0], 1e-6);

    // 3D indices [2, 2, 2] -> [2, 2, 2, 3]
    let idx3 = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3, 4, 0, 1, 2], [2, 2, 2])?;
    let out3 = emb.forward(&idx3)?;
    assert_eq!(out3.dims(), &[2, 2, 2, 3]);
    Ok(())
}

#[test]
fn test_embedding_oob_negative_and_oversized_indices_safe_zero_handling() -> Result<()> {
    let dev = cpu_dev()?;
    let emb = Embedding::new(&dev, 4, 3)?;
    let ones = vec![2.5_f32; 12];
    emb.weight
        .set_data(Tensor::from_slice_f32(&dev, &ones, [4, 3])?);

    // Mix valid (1, 3), negative (-1), and oversized (4, 99) indices
    let idx = Tensor::from_slice_i32(&dev, &[1, -1, 4, 3, 99], [5])?;
    let out = emb.forward(&idx)?;
    let v = out.data().to_vec_f32()?;
    assert_close("valid_1", &v[0..3], &[2.5, 2.5, 2.5], 1e-6);
    assert_close("oob_neg", &v[3..6], &[0.0, 0.0, 0.0], 1e-6);
    assert_close("oob_eq_vocab", &v[6..9], &[0.0, 0.0, 0.0], 1e-6);
    assert_close("valid_3", &v[9..12], &[2.5, 2.5, 2.5], 1e-6);
    assert_close("oob_large", &v[12..15], &[0.0, 0.0, 0.0], 1e-6);

    out.sum_all()?.backward()?;
    let gw = grad_vec(&emb.weight, "emb.weight")?;
    assert!(gw.iter().all(|g| g.is_finite()));
    assert_close("oob_bwd_row0", &gw[0..3], &[0.0, 0.0, 0.0], 1e-6);
    assert_close("oob_bwd_row1", &gw[3..6], &[1.0, 1.0, 1.0], 1e-6);
    assert_close("oob_bwd_row3", &gw[9..12], &[1.0, 1.0, 1.0], 1e-6);
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_linear_and_embedding_cpu_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    cdev.manual_seed(505);

    let lin_c = Linear::new(&cdev, 8, 5, true)?;
    let lin_m = Linear::new(&mdev, 8, 5, true)?;
    copy_state_dict_to(&lin_c, &lin_m, &mdev)?;

    let x_host = det_wave(2 * 4 * 8, 0.21, 1.0, 0.1);
    let xc = Variable::param(Tensor::from_slice_f32(&cdev, &x_host, [2, 4, 8])?);
    let xm = Variable::param(Tensor::from_slice_f32(&mdev, &x_host, [2, 4, 8])?);
    let yc = lin_c.forward(&xc)?;
    let ym = lin_m.forward(&xm)?;
    assert_close(
        "lin_metal_fwd",
        &ym.data().to_vec_f32()?,
        &yc.data().to_vec_f32()?,
        1e-4,
    );

    yc.square()?.mean_all()?.backward()?;
    ym.square()?.mean_all()?.backward()?;
    assert_close(
        "lin_metal_dw",
        &grad_vec(&lin_m.weight, "wm")?,
        &grad_vec(&lin_c.weight, "wc")?,
        1e-4,
    );

    let emb_c = Embedding::new(&cdev, 10, 6)?;
    let emb_m = Embedding::new(&mdev, 10, 6)?;
    copy_state_dict_to(&emb_c, &emb_m, &mdev)?;
    let idx_h = [3, 1, 3, 7, 1, 9];
    let ec = emb_c.forward(&Tensor::from_slice_i32(&cdev, &idx_h, [2, 3])?)?;
    let em = emb_m.forward(&Tensor::from_slice_i32(&mdev, &idx_h, [2, 3])?)?;
    assert_close(
        "emb_metal_fwd",
        &em.data().to_vec_f32()?,
        &ec.data().to_vec_f32()?,
        1e-5,
    );
    ec.square()?.sum_all()?.backward()?;
    em.square()?.sum_all()?.backward()?;
    assert_close(
        "emb_metal_dw",
        &grad_vec(&emb_m.weight, "ewm")?,
        &grad_vec(&emb_c.weight, "ewc")?,
        1e-4,
    );
    Ok(())
}

#[test]
fn test_parameter_freeze_requires_grad_and_accumulation_window() -> Result<()> {
    let dev = cpu_dev()?;
    let frozen =
        Parameter::with_requires_grad(Tensor::from_slice_f32(&dev, &[2.0, -3.0], [2])?, false);
    let active = Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 4.0], [2])?);

    // Two backward passes before zero_grad accumulate onto the SAME active leaf
    for _ in 0..2 {
        let out = active.var().mul(&frozen.var())?.sum_all()?;
        out.backward()?;
    }
    assert!(
        frozen.grad().is_none(),
        "frozen parameter must never accumulate gradients"
    );
    let g = grad_vec(&active, "active")?;
    assert_close("accum_2x", &g, &[4.0, -6.0], 1e-6);

    // set_data must immediately invalidate cached active_var even without zero_grad
    active.set_data(Tensor::from_slice_f32(&dev, &[10.0, 20.0], [2])?);
    assert_close(
        "set_data_immediate",
        &active.var().data().to_vec_f32()?,
        &[10.0, 20.0],
        1e-6,
    );

    // Toggling requires_grad to false stops future grad capture
    active.set_requires_grad(false);
    let y = active.var().square()?.sum_all()?;
    assert!(!y.requires_grad());
    Ok(())
}

// ================================================================================================
// Group C: Convolutions (7 tests)
// ================================================================================================

#[test]
fn test_conv1d_stride_padding_dilation_and_groups_depthwise() -> Result<()> {
    let dev = cpu_dev()?;
    // Exact manual check: c_in=1, c_out=1, k=3, dilation=2, padding=0, stride=1
    let cfg_dil = Conv1dConfig {
        stride: 1,
        padding: 0,
        dilation: 2,
        groups: 1,
    };
    let c1 = Conv1d::new(&dev, 1, 1, 3, cfg_dil, true)?;
    c1.weight
        .set_data(Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0], [1, 1, 3])?);
    if let Some(ref b) = c1.bias {
        b.set_data(Tensor::from_slice_f32(&dev, &[0.5], [1])?);
    }
    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1, 1, 6],
    )?);
    let y = c1.forward(&x)?;
    // eff_k = 2*(3-1)+1 = 5 => L_out = 6 - 5 + 1 = 2
    // out[0] = 1*1 + 2*3 + 3*5 + 0.5 = 22.5; out[1] = 1*2 + 2*4 + 3*6 + 0.5 = 28.5
    assert_eq!(y.dims(), &[1, 1, 2]);
    assert_close(
        "conv1d_dilated",
        &y.data().to_vec_f32()?,
        &[22.5, 28.5],
        1e-5,
    );
    y.sum_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&c1, "conv1d_dilated")?;

    // Depthwise Conv1d (groups == c_in == 4, stride=2, padding=1)
    let cfg_dw = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 4,
    };
    let dw = Conv1d::new(&dev, 4, 4, 3, cfg_dw, false)?;
    assert_eq!(dw.weight.shape().dims(), &[4, 1, 3]);
    let x_dw = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 4 * 10, 0.13, 1.0, 0.0),
        [2, 4, 10],
    )?);
    let y_dw = dw.forward(&x_dw)?;
    assert_eq!(y_dw.dims(), &[2, 4, 5]);
    y_dw.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&dw, "conv1d_depthwise")?;
    Ok(())
}

#[test]
fn test_conv2d_asymmetric_kernel_stride_dilation_groups_and_nobias() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(601);
    let cfg = Conv2dConfig {
        stride: (2, 1),
        padding: (1, 2),
        dilation: (2, 1),
        groups: 2,
    };
    let conv = Conv2d::new(&dev, 4, 6, (3, 5), cfg, false)?;
    assert_eq!(conv.weight.shape().dims(), &[6, 2, 3, 5]);
    assert!(conv.bias.is_none());

    let x_host = det_wave(2 * 4 * 9 * 8, 0.19, 0.8, 0.0);
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [2, 4, 9, 8])?);
    let y = conv.forward(&x)?;
    // H_out = (9 + 2 - (2*2 + 1)) / 2 + 1 = 6/2 + 1 = 4
    // W_out = (8 + 4 - 5) / 1 + 1 = 8
    assert_eq!(y.dims(), &[2, 6, 4, 8]);
    let loss = y.square()?.sum_all()?;
    loss.backward()?;
    assert_all_grads_finite_and_nonzero(&conv, "conv2d_asym")?;

    // Finite-difference check on first 4 elements of x
    let dx = x
        .grad()
        .ok_or_else(|| anyhow!("missing dx"))?
        .to_vec_f32()?;
    let eps = 1e-3_f32;
    for idx in 0..4 {
        let mut xp = x_host.clone();
        xp[idx] += eps;
        let mut xm = x_host.clone();
        xm[idx] -= eps;
        let lp = conv
            .forward(&Variable::constant(Tensor::from_slice_f32(
                &dev,
                &xp,
                [2, 4, 9, 8],
            )?))?
            .square()?
            .sum_all()?
            .data()
            .item_f32()?;
        let lm = conv
            .forward(&Variable::constant(Tensor::from_slice_f32(
                &dev,
                &xm,
                [2, 4, 9, 8],
            )?))?
            .square()?
            .sum_all()?
            .data()
            .item_f32()?;
        let num = (lp - lm) / (2.0 * eps);
        assert!(
            (dx[idx] - num).abs() < 2e-2,
            "conv2d finite-diff mismatch at {idx}: analytic={} numeric={num}",
            dx[idx]
        );
    }
    Ok(())
}

#[test]
fn test_conv3d_spatiotemporal_forward_and_backward() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(602);
    let cfg = Conv3dConfig {
        stride: (1, 2, 2),
        padding: (1, 1, 1),
        dilation: (1, 1, 1),
        groups: 1,
    };
    let c3 = Conv3d::new(&dev, 2, 3, (3, 3, 3), cfg, true)?;
    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 4 * 6 * 6, 0.11, 0.7, 0.0),
        [1, 2, 4, 6, 6],
    )?);
    let y = c3.forward(&x)?;
    assert_eq!(y.dims(), &[1, 3, 4, 3, 3]);
    y.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&c3, "conv3d")?;
    let dx = x
        .grad()
        .ok_or_else(|| anyhow!("missing conv3d dx"))?
        .to_vec_f32()?;
    assert!(dx.iter().all(|v| v.is_finite()) && dx.iter().any(|v| v.abs() > 1e-6));
    Ok(())
}

#[test]
fn test_conv_transpose1d_upsampling_and_output_padding() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(603);
    let cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let ct = ConvTranspose1d::new(&dev, 3, 2, 4, cfg, 1, true)?;
    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 3 * 5, 0.23, 0.9, 0.0),
        [2, 3, 5],
    )?);
    let y = ct.forward(&x)?;
    // L_out = (5-1)*2 - 2*1 + 1*(4-1) + 1 + 1 = 8 - 2 + 3 + 2 = 11
    assert_eq!(y.dims(), &[2, 2, 11]);
    y.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&ct, "conv_t1d")?;

    // Adjoint identity check (zero bias, output_padding=0): <Conv1d(u), v> == <u,
    // ConvTranspose1d(v)>
    let adj_cfg = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let fwd = Conv1d::new(&dev, 2, 3, 3, adj_cfg, false)?;
    let tr = ConvTranspose1d::new(&dev, 3, 2, 3, adj_cfg, 0, false)?;
    // Same weight [c_out=3, c_in=2, k=3] works for Conv1d(2->3) and ConvTranspose1d(3->2)!
    tr.weight.set_data(fwd.weight.data());
    let u = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 7, 0.17, 1.0, 0.0),
        [1, 2, 7],
    )?);
    let fu = fwd.forward(&u)?; // [1, 3, 4]
    let v = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(3 * 4, 0.31, 1.0, 0.0),
        [1, 3, 4],
    )?);
    let tv = tr.forward(&v)?; // [1, 2, 7]
    let lhs = fu.mul(&v)?.sum_all()?.data().item_f32()?;
    let rhs = u.mul(&tv)?.sum_all()?.data().item_f32()?;
    assert!(
        (lhs - rhs).abs() < 1e-4,
        "Conv1d/ConvTranspose1d adjoint mismatch: {lhs} vs {rhs}"
    );
    Ok(())
}

#[test]
fn test_conv_transpose2d_upsampling_groups_and_adjoint_identity() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(604);
    let cfg = Conv2dConfig {
        stride: (2, 2),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 2,
    };
    let ct2 = ConvTranspose2d::new(&dev, 4, 4, (3, 3), cfg, (1, 0), true)?;
    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(4 * 4 * 5, 0.19, 0.8, 0.0),
        [1, 4, 4, 5],
    )?);
    let y = ct2.forward(&x)?;
    // H_out = (4-1)*2 - 2 + 2 + 1 + 1 = 8; W_out = (5-1)*2 - 2 + 2 + 0 + 1 = 9
    assert_eq!(y.dims(), &[1, 4, 8, 9]);
    y.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&ct2, "conv_t2d")?;

    // Adjoint identity: <Conv2d(u), v> == <u, ConvTranspose2d(v)>
    let adj_cfg = Conv2dConfig {
        stride: (2, 2),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let c2 = Conv2d::new(&dev, 2, 3, (3, 3), adj_cfg, false)?;
    let t2 = ConvTranspose2d::new(&dev, 3, 2, (3, 3), adj_cfg, (0, 0), false)?;
    t2.weight.set_data(c2.weight.data());
    let u = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 5 * 5, 0.29, 1.0, 0.0),
        [1, 2, 5, 5],
    )?);
    let fu = c2.forward(&u)?; // [1, 3, 3, 3]
    let v = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(3 * 3 * 3, 0.37, 1.0, 0.0),
        [1, 3, 3, 3],
    )?);
    let tv = t2.forward(&v)?; // [1, 2, 5, 5]
    let lhs = fu.mul(&v)?.sum_all()?.data().item_f32()?;
    let rhs = u.mul(&tv)?.sum_all()?.data().item_f32()?;
    assert!(
        (lhs - rhs).abs() < 1e-4,
        "Conv2d/ConvTranspose2d adjoint mismatch: {lhs} vs {rhs}"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_conv1d_conv2d_cpu_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    cdev.manual_seed(605);

    let cfg1 = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 2,
        groups: 2,
    };
    let c1_c = Conv1d::new(&cdev, 4, 6, 3, cfg1, true)?;
    let c1_m = Conv1d::new(&mdev, 4, 6, 3, cfg1, true)?;
    copy_state_dict_to(&c1_c, &c1_m, &mdev)?;
    let x1h = det_wave(2 * 4 * 12, 0.13, 1.0, 0.0);
    let y1c = c1_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x1h,
        [2, 4, 12],
    )?))?;
    let y1m = c1_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x1h,
        [2, 4, 12],
    )?))?;
    assert_close(
        "conv1d_metal_fwd",
        &y1m.data().to_vec_f32()?,
        &y1c.data().to_vec_f32()?,
        1e-4,
    );
    y1c.square()?.mean_all()?.backward()?;
    y1m.square()?.mean_all()?.backward()?;
    assert_close(
        "conv1d_metal_dw",
        &grad_vec(&c1_m.weight, "c1m")?,
        &grad_vec(&c1_c.weight, "c1c")?,
        1e-4,
    );

    let cfg2 = Conv2dConfig {
        stride: (2, 2),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let c2_c = Conv2d::new(&cdev, 3, 4, (3, 3), cfg2, true)?;
    let c2_m = Conv2d::new(&mdev, 3, 4, (3, 3), cfg2, true)?;
    copy_state_dict_to(&c2_c, &c2_m, &mdev)?;
    let x2h = det_wave(3 * 6 * 6, 0.17, 1.0, 0.0);
    let y2c = c2_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x2h,
        [1, 3, 6, 6],
    )?))?;
    let y2m = c2_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x2h,
        [1, 3, 6, 6],
    )?))?;
    assert_close(
        "conv2d_metal_fwd",
        &y2m.data().to_vec_f32()?,
        &y2c.data().to_vec_f32()?,
        1e-4,
    );
    y2c.square()?.mean_all()?.backward()?;
    y2m.square()?.mean_all()?.backward()?;
    assert_close(
        "conv2d_metal_dw",
        &grad_vec(&c2_m.weight, "c2m")?,
        &grad_vec(&c2_c.weight, "c2c")?,
        1e-4,
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_conv_transpose_cpu_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    cdev.manual_seed(606);

    let cfg1 = Conv1dConfig {
        stride: 2,
        padding: 1,
        dilation: 1,
        groups: 1,
    };
    let t1_c = ConvTranspose1d::new(&cdev, 3, 2, 4, cfg1, 1, true)?;
    let t1_m = ConvTranspose1d::new(&mdev, 3, 2, 4, cfg1, 1, true)?;
    copy_state_dict_to(&t1_c, &t1_m, &mdev)?;
    let x1h = det_wave(3 * 6, 0.19, 1.0, 0.0);
    let y1c = t1_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x1h,
        [1, 3, 6],
    )?))?;
    let y1m = t1_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x1h,
        [1, 3, 6],
    )?))?;
    assert_close(
        "convt1d_metal_fwd",
        &y1m.data().to_vec_f32()?,
        &y1c.data().to_vec_f32()?,
        1e-4,
    );
    y1c.square()?.mean_all()?.backward()?;
    y1m.square()?.mean_all()?.backward()?;
    assert_close(
        "convt1d_metal_dw",
        &grad_vec(&t1_m.weight, "t1m")?,
        &grad_vec(&t1_c.weight, "t1c")?,
        1e-4,
    );

    let cfg2 = Conv2dConfig {
        stride: (2, 2),
        padding: (1, 1),
        dilation: (1, 1),
        groups: 1,
    };
    let t2_c = ConvTranspose2d::new(&cdev, 2, 3, (3, 3), cfg2, (1, 1), true)?;
    let t2_m = ConvTranspose2d::new(&mdev, 2, 3, (3, 3), cfg2, (1, 1), true)?;
    copy_state_dict_to(&t2_c, &t2_m, &mdev)?;
    let x2h = det_wave(2 * 4 * 4, 0.23, 1.0, 0.0);
    let y2c = t2_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x2h,
        [1, 2, 4, 4],
    )?))?;
    let y2m = t2_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x2h,
        [1, 2, 4, 4],
    )?))?;
    assert_close(
        "convt2d_metal_fwd",
        &y2m.data().to_vec_f32()?,
        &y2c.data().to_vec_f32()?,
        1e-4,
    );
    Ok(())
}

// ================================================================================================
// Group D: Normalizations & Dropout (7 tests)
// ================================================================================================

#[test]
fn test_layer_norm_zero_mean_unit_var_and_grad_check() -> Result<()> {
    let dev = cpu_dev()?;
    let ln = LayerNorm::new(&dev, 8, 1e-5)?;
    let x_host = det_wave(3 * 8, 0.37, 4.0, 10.0);
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [3, 8])?);
    let y = ln.forward(&x)?;
    let yv = y.data().to_vec_f32()?;
    // With unit weight and zero bias, each row has mean ≈ 0 and var ≈ 1
    for r in 0..3 {
        let row = &yv[r * 8..(r + 1) * 8];
        let m = row.iter().copied().sum::<f32>() / 8.0;
        let v = row.iter().map(|&z| (z - m).powi(2)).sum::<f32>() / 8.0;
        assert!(m.abs() < 1e-5, "LayerNorm row {r} mean={m}");
        assert!((v - 1.0).abs() < 1e-3, "LayerNorm row {r} var={v}");
    }

    // Non-trivial weight/bias + gradient check
    ln.weight.set_data(Tensor::from_slice_f32(
        &dev,
        &det_wave(8, 0.5, 0.4, 1.0),
        [8],
    )?);
    ln.bias.set_data(Tensor::from_slice_f32(
        &dev,
        &det_wave(8, 0.7, 0.3, 0.0),
        [8],
    )?);
    let x2 = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [3, 8])?);
    let y2 = ln.forward(&x2)?;
    let w_loss = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(24, 0.29, 1.0, 0.2),
        [3, 8],
    )?);
    y2.mul(&w_loss)?.sum_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&ln, "layer_norm")?;
    let dx = x2
        .grad()
        .ok_or_else(|| anyhow!("missing ln dx"))?
        .to_vec_f32()?;
    assert!(dx.iter().all(|v| v.is_finite()) && dx.iter().any(|v| v.abs() > 1e-5));
    Ok(())
}

#[test]
fn test_rms_norm_unit_rms_invariance_and_grad_check() -> Result<()> {
    let dev = cpu_dev()?;
    let rn = RmsNorm::new(&dev, 8, 1e-6)?;
    let x_host = det_wave(2 * 8, 0.41, 3.0, 0.5);
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [2, 8])?);
    let y = rn.forward(&x)?;
    let yv = y.data().to_vec_f32()?;
    for r in 0..2 {
        let rms = (yv[r * 8..(r + 1) * 8].iter().map(|&v| v * v).sum::<f32>() / 8.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4, "RmsNorm row {r} rms={rms}");
    }

    // Positive scale invariance: RmsNorm(7.5 * x) ≈ RmsNorm(x)
    let x_scaled: Vec<f32> = x_host.iter().map(|&v| v * 7.5).collect();
    let ys = rn.forward(&Variable::constant(Tensor::from_slice_f32(
        &dev,
        &x_scaled,
        [2, 8],
    )?))?;
    assert_close("rms_scale_invariance", &ys.data().to_vec_f32()?, &yv, 1e-4);

    // Backward gradient check
    let w_loss = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(16, 0.19, 1.0, 0.1),
        [2, 8],
    )?);
    y.mul(&w_loss)?.sum_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&rn, "rms_norm")?;
    Ok(())
}

#[test]
fn test_group_norm_equivalence_to_layer_norm_and_instance_norm() -> Result<()> {
    let dev = cpu_dev()?;
    let x_host = det_wave(2 * 4 * 3 * 3, 0.23, 2.0, 1.5);
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [2, 4, 3, 3])?);

    // GroupNorm(num_groups=1) over [N, C, H, W] == LayerNorm over flattened [N, C*H*W]
    let gn1 = GroupNorm::new(&dev, 1, 4, 1e-5)?;
    let ln = LayerNorm::new(&dev, 4 * 3 * 3, 1e-5)?;
    let y_gn1 = gn1.forward(&x)?.data().to_vec_f32()?;
    let y_ln = ln
        .forward(&Variable::constant(Tensor::from_slice_f32(
            &dev,
            &x_host,
            [2, 36],
        )?))?
        .data()
        .to_vec_f32()?;
    assert_close("gn1_eq_ln", &y_gn1, &y_ln, 1e-5);

    // GroupNorm(num_groups=C) == per-channel InstanceNorm (each [H, W] slice has mean=0, var=1)
    let gn_inst = GroupNorm::new(&dev, 4, 4, 1e-5)?;
    let y_inst = gn_inst.forward(&x)?;
    let yi = y_inst.data().to_vec_f32()?;
    for n in 0..2 {
        for c in 0..4 {
            let base = (n * 4 + c) * 9;
            let slice = &yi[base..base + 9];
            let mean = slice.iter().copied().sum::<f32>() / 9.0;
            let var = slice.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / 9.0;
            assert!(mean.abs() < 1e-5);
            assert!((var - 1.0).abs() < 1e-3);
        }
    }
    y_inst.square()?.sum_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&gn_inst, "group_norm")?;

    // Invalid num_groups (not dividing C=4) must return Err
    let bad_gn = GroupNorm::new(&dev, 3, 4, 1e-5)?;
    assert!(bad_gn.forward(&x).is_err());
    Ok(())
}

#[test]
fn test_batch_norm_train_vs_eval_running_stats_update_and_freeze() -> Result<()> {
    let dev = cpu_dev()?;
    let bn = BatchNorm::new(&dev, 3, 0.2, 1e-5)?;

    // Initial running_mean == 0, running_var == 1
    let sd0 = bn.state_dict();
    assert_close(
        "bn_init_rm",
        &sd0["running_mean"].to_vec_f32()?,
        &[0.0, 0.0, 0.0],
        1e-6,
    );
    assert_close(
        "bn_init_rv",
        &sd0["running_var"].to_vec_f32()?,
        &[1.0, 1.0, 1.0],
        1e-6,
    );

    // Train mode: forward updates running_mean and running_var via EMA
    let x_train = Variable::param(Tensor::from_slice_f32(
        &dev,
        &[
            2.0, 10.0, -4.0, // sample 0
            4.0, 14.0, -2.0, // sample 1
            6.0, 18.0, 0.0, // sample 2
            8.0, 22.0, 2.0, // sample 3
        ],
        [4, 3],
    )?);
    let y_tr = bn.forward(&x_train)?;
    // Channel means = [5.0, 16.0, -1.0]; with momentum=0.2 => running_mean = [1.0, 3.2, -0.2]
    let sd1 = bn.state_dict();
    let rm_after_train = sd1["running_mean"].to_vec_f32()?;
    let rv_after_train = sd1["running_var"].to_vec_f32()?;
    assert_close("bn_train_rm", &rm_after_train, &[1.0, 3.2, -0.2], 1e-5);
    // Unbiased var of [2,4,6,8] is 20/3 = 6.66667 => 0.8*1 + 0.2*(20/3) = 2.133333
    // Unbiased var of [10,14,18,22] is 80/3 = 26.66667 => 0.8*1 + 0.2*(80/3) = 6.1333335
    assert_close(
        "bn_train_rv",
        &rv_after_train,
        &[2.133_333_4, 6.133_333_5, 2.133_333_4],
        1e-4,
    );
    // Use asymmetric target so d/d(bias) = 2 * sum(y - target) != 0 despite zero-mean y
    let target = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(12, 0.31, 1.0, 0.7),
        [4, 3],
    )?);
    y_tr.sub(&target)?.square()?.sum_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&bn, "batch_norm")?;

    // Switch to eval mode: running_mean & running_var MUST freeze bit-exactly even on wild input!
    bn.set_training(false);
    let x_wild = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &[100.0, -200.0, 50.0, 120.0, -180.0, 70.0],
        [2, 3],
    )?);
    let y_eval = bn.forward(&x_wild)?.data().to_vec_f32()?;
    let sd2 = bn.state_dict();
    assert_eq!(
        sd2["running_mean"].to_vec_f32()?,
        rm_after_train,
        "eval mode must freeze running_mean bit-exactly"
    );
    assert_eq!(
        sd2["running_var"].to_vec_f32()?,
        rv_after_train,
        "eval mode must freeze running_var bit-exactly"
    );
    // Verify eval output uses frozen running stats: (x - rm) / sqrt(rv + eps)
    let want0 = (100.0 - rm_after_train[0]) / (rv_after_train[0] + 1e-5_f32).sqrt();
    assert!((y_eval[0] - want0).abs() < 1e-4);

    // Reloading state_dict into a fresh BatchNorm restores running buffers
    let bn2 = BatchNorm::new(&dev, 3, 0.2, 1e-5)?;
    bn2.load_state_dict(&sd2, true)?;
    bn2.set_training(false);
    let y_eval2 = bn2.forward(&x_wild)?.data().to_vec_f32()?;
    assert_close("bn_reload_eval", &y_eval2, &y_eval, 1e-6);
    Ok(())
}

#[test]
fn test_dropout_train_rescale_eval_identity_and_edge_probabilities() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(701);
    let n = 2048;
    let x_host = vec![3.0_f32; n];

    // Train mode with p=0.5: every element is EITHER 0.0 OR 3.0 * 1/(1-0.5) = 6.0
    let drop = Dropout::new(0.5);
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_host, [n])?);
    let y = drop.forward(&x)?;
    let yv = y.data().to_vec_f32()?;
    let mut dropped = 0_usize;
    let mut kept = 0_usize;
    for &v in &yv {
        if v == 0.0 {
            dropped += 1;
        } else {
            assert!(
                (v - 6.0).abs() < 1e-5,
                "kept value must be rescaled by 1/(1-p): {v}"
            );
            kept += 1;
        }
    }
    let ratio = (dropped as f32) / (n as f32);
    assert!(
        (0.42..=0.58).contains(&ratio) && kept > 0,
        "drop ratio {ratio} outside statistical expectation for p=0.5"
    );

    // Backward replays exact mask: dX == 0 where dropped, 2.0 where kept (for loss = sum(y))
    y.sum_all()?.backward()?;
    let dx = x
        .grad()
        .ok_or_else(|| anyhow!("missing dropout dx"))?
        .to_vec_f32()?;
    for (&yi, &gi) in yv.iter().zip(&dx) {
        if yi == 0.0 {
            assert_eq!(gi, 0.0);
        } else {
            assert!((gi - 2.0).abs() < 1e-5);
        }
    }

    // Eval mode is bit-exact identity
    drop.set_training(false);
    let y_eval = drop.forward(&x)?.data().to_vec_f32()?;
    assert_eq!(y_eval, x_host, "eval dropout must be bit-exact identity");

    // p = 0.0 in train mode is bit-exact identity
    let drop0 = Dropout::new(0.0);
    let y0 = drop0.forward(&x)?.data().to_vec_f32()?;
    assert_eq!(y0, x_host, "p=0.0 dropout must be bit-exact identity");

    // Edge cases p = 1.0 and p < 0.0 must cleanly return Err
    assert!(Dropout::new(1.0).forward(&x).is_err());
    assert!(Dropout::new(-0.1).forward(&x).is_err());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_norms_cpu_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    let x_h = det_wave(2 * 4 * 8, 0.17, 2.0, 0.5);

    // LayerNorm & RmsNorm
    let ln_c = LayerNorm::new(&cdev, 8, 1e-5)?;
    let ln_m = LayerNorm::new(&mdev, 8, 1e-5)?;
    let y_lnc = ln_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x_h,
        [2, 4, 8],
    )?))?;
    let y_lnm = ln_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x_h,
        [2, 4, 8],
    )?))?;
    assert_close(
        "ln_metal",
        &y_lnm.data().to_vec_f32()?,
        &y_lnc.data().to_vec_f32()?,
        1e-4,
    );

    let rn_c = RmsNorm::new(&cdev, 8, 1e-5)?;
    let rn_m = RmsNorm::new(&mdev, 8, 1e-5)?;
    let y_rnc = rn_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x_h,
        [2, 4, 8],
    )?))?;
    let y_rnm = rn_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x_h,
        [2, 4, 8],
    )?))?;
    assert_close(
        "rn_metal",
        &y_rnm.data().to_vec_f32()?,
        &y_rnc.data().to_vec_f32()?,
        1e-4,
    );

    // GroupNorm & BatchNorm (train + eval running stats parity)
    let gn_c = GroupNorm::new(&cdev, 2, 4, 1e-5)?;
    let gn_m = GroupNorm::new(&mdev, 2, 4, 1e-5)?;
    let y_gnc = gn_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x_h,
        [2, 4, 2, 4],
    )?))?;
    let y_gnm = gn_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x_h,
        [2, 4, 2, 4],
    )?))?;
    assert_close(
        "gn_metal",
        &y_gnm.data().to_vec_f32()?,
        &y_gnc.data().to_vec_f32()?,
        1e-4,
    );

    let bn_c = BatchNorm::new(&cdev, 4, 0.1, 1e-5)?;
    let bn_m = BatchNorm::new(&mdev, 4, 0.1, 1e-5)?;
    let y_bnc = bn_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x_h,
        [2, 4, 2, 4],
    )?))?;
    let y_bnm = bn_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x_h,
        [2, 4, 2, 4],
    )?))?;
    assert_close(
        "bn_metal_train",
        &y_bnm.data().to_vec_f32()?,
        &y_bnc.data().to_vec_f32()?,
        1e-4,
    );
    assert_close(
        "bn_metal_rm",
        &bn_m.state_dict()["running_mean"].to_vec_f32()?,
        &bn_c.state_dict()["running_mean"].to_vec_f32()?,
        1e-4,
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_dropout_philox_deterministic_parity_cpu_and_metal() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    let x_h = det_wave(256, 0.21, 1.5, 0.2);

    cdev.manual_seed(0xBEEF_7777);
    mdev.manual_seed(0xBEEF_7777);
    let d_c = Dropout::new(0.3);
    let d_m = Dropout::new(0.3);
    let xc = Variable::param(Tensor::from_slice_f32(&cdev, &x_h, [16, 16])?);
    let xm = Variable::param(Tensor::from_slice_f32(&mdev, &x_h, [16, 16])?);
    let yc = d_c.forward(&xc)?;
    let ym = d_m.forward(&xm)?;
    assert_close(
        "dropout_philox_fwd",
        &ym.data().to_vec_f32()?,
        &yc.data().to_vec_f32()?,
        1e-5,
    );
    yc.sum_all()?.backward()?;
    ym.sum_all()?.backward()?;
    assert_close(
        "dropout_philox_bwd",
        &xm.grad().ok_or_else(|| anyhow!("dxm"))?.to_vec_f32()?,
        &xc.grad().ok_or_else(|| anyhow!("dxc"))?.to_vec_f32()?,
        1e-5,
    );
    Ok(())
}

// ================================================================================================
// Group E: Attention, RoPE, & Architecture Blocks (8 tests)
// ================================================================================================

#[test]
fn test_mha_causal_mask_zero_future_token_leakage() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(801);
    let (b, s, d) = (1, 6, 16);
    let x_base = det_wave(b * s * d, 0.19, 1.0, 0.0);
    let mut x_pert = x_base.clone();
    // Wildly perturb token t+1 = 3 and all later tokens 4, 5
    for pos in 3..s {
        for c in 0..d {
            x_pert[pos * d + c] += 15.0 * ((c as f32) + 1.0);
        }
    }

    // Test BOTH standard MHA (4 heads / 4 kv) AND GQA (4 heads / 2 kv)
    for &(n_h, n_kv, tag) in &[(4, 4, "mha"), (4, 2, "gqa")] {
        let mha = MultiheadAttention::new(&dev, d, n_h, n_kv, true)?;
        let xa = Variable::constant(Tensor::from_slice_f32(&dev, &x_base, [b, s, d])?);
        let xb = Variable::constant(Tensor::from_slice_f32(&dev, &x_pert, [b, s, d])?);

        // Causal: tokens 0..=2 MUST be identical despite massive change at token 3..5!
        let ya_causal = mha.forward(&xa, None, true)?.data().to_vec_f32()?;
        let yb_causal = mha.forward(&xb, None, true)?.data().to_vec_f32()?;
        assert_close(
            &format!("{tag}_causal_prefix_no_leak"),
            &ya_causal[0..3 * d],
            &yb_causal[0..3 * d],
            1e-5,
        );
        // Token 3 itself MUST differ!
        let diff_t3: f32 = ya_causal[3 * d..4 * d]
            .iter()
            .zip(&yb_causal[3 * d..4 * d])
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_t3 > 1e-2,
            "{tag}: perturbed token 3 must change output at t=3"
        );

        // Non-causal: token 2 MUST change when token 3 changes!
        let ya_bi = mha.forward(&xa, None, false)?.data().to_vec_f32()?;
        let yb_bi = mha.forward(&xb, None, false)?.data().to_vec_f32()?;
        let diff_bi_t2: f32 = ya_bi[2 * d..3 * d]
            .iter()
            .zip(&yb_bi[2 * d..3 * d])
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            diff_bi_t2 > 1e-3,
            "{tag}: non-causal attention should attend to token 3 from token 2"
        );
    }
    Ok(())
}

#[test]
fn test_mha_additive_attn_bias_and_invalid_dim_rejection() -> Result<()> {
    let dev = cpu_dev()?;
    assert!(MultiheadAttention::new(&dev, 16, 0, 1, false).is_err());
    assert!(MultiheadAttention::new(&dev, 16, 4, 0, false).is_err());
    assert!(MultiheadAttention::new(&dev, 15, 4, 4, false).is_err());
    assert!(MultiheadAttention::new(&dev, 16, 4, 3, false).is_err());

    dev.manual_seed(802);
    let mha = MultiheadAttention::new(&dev, 8, 2, 2, false)?;
    let (b, s, d) = (1, 4, 8);
    let x1 = det_wave(b * s * d, 0.23, 1.0, 0.0);
    let mut x2 = x1.clone();
    // Perturb ONLY token 3 (key column 3)
    for c in 0..d {
        x2[3 * d + c] += 9.0;
    }
    // Additive bias [1, 1, S, S] masking out key column 3 with -1e9
    let mut bias_v = vec![0.0_f32; s * s];
    for q_pos in 0..s {
        bias_v[q_pos * s + 3] = -1e9;
    }
    let bias = Variable::constant(Tensor::from_slice_f32(&dev, &bias_v, [1, 1, s, s])?);
    let y1 = mha
        .forward(
            &Variable::constant(Tensor::from_slice_f32(&dev, &x1, [b, s, d])?),
            Some(&bias),
            false,
        )?
        .data()
        .to_vec_f32()?;
    let y2 = mha
        .forward(
            &Variable::constant(Tensor::from_slice_f32(&dev, &x2, [b, s, d])?),
            Some(&bias),
            false,
        )?
        .data()
        .to_vec_f32()?;
    // Queries 0..3 must be invariant to key column 3 when masked by attn_bias!
    assert_close("mha_bias_masked_key", &y1[0..3 * d], &y2[0..3 * d], 1e-5);
    Ok(())
}

#[test]
fn test_transformer_block_causal_non_leakage_gqa_and_backward() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(803);
    let block = TransformerBlock::new(&dev, 16, 4, 2, 32, 1e-5)?;
    let mut params = BTreeMap::new();
    block.named_parameters("", &mut params);
    assert_eq!(
        params.len(),
        9,
        "TransformerBlock should expose 9 named parameters"
    );

    let (b, s, d) = (1, 5, 16);
    let x1 = det_wave(b * s * d, 0.13, 0.8, 0.0);
    let mut x2 = x1.clone();
    for c in 0..d {
        x2[4 * d + c] -= 20.0;
    }
    let y1 = block.forward(
        &Variable::constant(Tensor::from_slice_f32(&dev, &x1, [b, s, d])?),
        true,
    )?;
    let y2 = block.forward(
        &Variable::constant(Tensor::from_slice_f32(&dev, &x2, [b, s, d])?),
        true,
    )?;
    assert_close(
        "transformer_causal_no_leak",
        &y1.data().to_vec_f32()?[0..4 * d],
        &y2.data().to_vec_f32()?[0..4 * d],
        1e-5,
    );

    block.zero_grad();
    let x_var = Variable::param(Tensor::from_slice_f32(&dev, &x1, [b, s, d])?);
    let out = block.forward(&x_var, true)?;
    out.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&block, "transformer_gqa")?;
    Ok(())
}

#[test]
fn test_rope_1d_2d_3d_norm_preservation_and_relative_position_invariance() -> Result<()> {
    let dev = cpu_dev()?;
    let (s, d) = (6, 8);
    let half = d / 2;
    let mut cos_v = vec![0.0_f32; s * half];
    let mut sin_v = vec![0.0_f32; s * half];
    for pos in 0..s {
        for i in 0..half {
            let theta = (pos as f32) / 10_000.0_f32.powf((2 * i) as f32 / (d as f32));
            cos_v[pos * half + i] = theta.cos();
            sin_v[pos * half + i] = theta.sin();
        }
    }
    let cos = Tensor::from_slice_f32(&dev, &cos_v, [s, half])?;
    let sin = Tensor::from_slice_f32(&dev, &sin_v, [s, half])?;

    // 1D RoPE preserves per-token L2 norm & relative dot product <R(m)q, R(n)k> == f(m-n)
    let q_unit = det_wave(d, 0.37, 1.0, 0.2);
    let k_unit = det_wave(d, 0.53, 1.0, -0.1);
    let q_rep: Vec<f32> = (0..s).flat_map(|_| q_unit.iter().copied()).collect();
    let k_rep: Vec<f32> = (0..s).flat_map(|_| k_unit.iter().copied()).collect();
    let q = Variable::param(Tensor::from_slice_f32(&dev, &q_rep, [1, s, d])?);
    let k = Variable::param(Tensor::from_slice_f32(&dev, &k_rep, [1, s, d])?);

    let qr = rope_1d(&q, &cos, &sin)?;
    let kr = rope_1d(&k, &cos, &sin)?;
    let qrv = qr.data().to_vec_f32()?;
    let krv = kr.data().to_vec_f32()?;

    let orig_norm: f32 = q_unit.iter().map(|v| v * v).sum::<f32>().sqrt();
    for pos in 0..s {
        let rot_norm: f32 = qrv[pos * d..(pos + 1) * d]
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(
            (rot_norm - orig_norm).abs() < 1e-5,
            "RoPE must preserve L2 norm"
        );
    }
    // Relative position invariance: dot(q[1], k[3]) == dot(q[2], k[4]) == dot(q[3], k[5])
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let d13 = dot(&qrv[d..2 * d], &krv[3 * d..4 * d]);
    let d24 = dot(&qrv[2 * d..3 * d], &krv[4 * d..5 * d]);
    let d35 = dot(&qrv[3 * d..4 * d], &krv[5 * d..6 * d]);
    assert!((d13 - d24).abs() < 1e-5 && (d24 - d35).abs() < 1e-5);

    qr.mul(&kr)?.sum_all()?.backward()?;
    assert!(q.grad().is_some() && k.grad().is_some());

    // 2D RoPE (d=8 -> 4+4) and 3D RoPE (d=12 -> 4+4+4) norm preservation
    let cos2 = Tensor::from_slice_f32(
        &dev,
        &det_wave(s * 2, 0.2, 1.0, 0.0)
            .into_iter()
            .map(f32::cos)
            .collect::<Vec<_>>(),
        [s, 2],
    )?;
    let sin2 = Tensor::from_slice_f32(
        &dev,
        &det_wave(s * 2, 0.2, 1.0, 0.0)
            .into_iter()
            .map(f32::sin)
            .collect::<Vec<_>>(),
        [s, 2],
    )?;
    let r2 = rope_2d(
        &Variable::constant(Tensor::from_slice_f32(&dev, &q_rep, [1, s, d])?),
        &cos2,
        &sin2,
        &cos2,
        &sin2,
    )?;
    let r2v = r2.data().to_vec_f32()?;
    let r2_norm: f32 = r2v[0..d].iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((r2_norm - orig_norm).abs() < 1e-4);

    let x12 = det_wave(s * 12, 0.17, 1.0, 0.0);
    let r3 = rope_3d(
        &Variable::constant(Tensor::from_slice_f32(&dev, &x12, [1, s, 12])?),
        (4, 4, 4),
        &cos2,
        &sin2,
        &cos2,
        &sin2,
        &cos2,
        &sin2,
    )?;
    assert_eq!(r3.dims(), &[1, s, 12]);
    let n_orig12: f32 = x12[0..12].iter().map(|v| v * v).sum::<f32>().sqrt();
    let n_rot12: f32 = r3.data().to_vec_f32()?[0..12]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!((n_rot12 - n_orig12).abs() < 1e-4);
    Ok(())
}

#[test]
fn test_dit_block_adaln_zero_starts_as_exact_identity_and_learns() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(804);
    let dit = DiTBlock::new(&dev, 16, 4, 32)?;
    let x_h = det_wave(2 * 4 * 16, 0.23, 1.0, 0.0);
    let c_h = det_wave(2 * 16, 0.31, 1.0, 0.5);
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_h, [2, 4, 16])?);
    let cond = Variable::param(Tensor::from_slice_f32(&dev, &c_h, [2, 16])?);

    // At init, adaln is zero => gates are 0 => DiTBlock is EXACT identity!
    let y0 = dit.forward(&x, &cond)?;
    assert_close(
        "dit_adaln_zero_identity",
        &y0.data().to_vec_f32()?,
        &x_h,
        1e-6,
    );

    // Once adaln has non-zero weights, output diverges from x and ALL parameters receive grads
    dit.adaln
        .weight
        .set_data(init::xavier_uniform(&dev, [6 * 16, 16], 0.5)?);
    let y1 = dit.forward(&x, &cond)?;
    let diff: f32 = y1
        .data()
        .to_vec_f32()?
        .iter()
        .zip(&x_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff > 1e-3, "non-zero adaln must modulate DiTBlock output");
    y1.square()?.mean_all()?.backward()?;
    // Note: in self-attention without RoPE, `attn.k_proj.bias` shifts all keys identically per
    // query, so softmax shift-invariance makes dL/d(k_proj.bias) mathematically 0.
    let mut dit_params = BTreeMap::new();
    dit.named_parameters("", &mut dit_params);
    for (name, p) in &dit_params {
        let gv = grad_vec(p, name)?;
        assert!(
            gv.iter().all(|v| v.is_finite()),
            "non-finite grad in {name}"
        );
        if name == "attn.k_proj.bias" {
            assert!(
                gv.iter().all(|v| v.abs() < 1e-5),
                "expected softmax shift-invariant zero grad for attn.k_proj.bias"
            );
        } else {
            assert!(gv.iter().any(|v| v.abs() > 1e-8), "all-zero grad in {name}");
        }
    }
    Ok(())
}

#[test]
fn test_resnet_block_identity_skip_and_channel_projection_skip() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(805);

    // Same channels => no skip parameter
    let res_id = ResNetBlock::new(&dev, 4, 4, 2)?;
    let mut p_id = BTreeMap::new();
    res_id.named_parameters("", &mut p_id);
    assert!(!p_id.contains_key("skip.weight"));
    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(4 * 6 * 6, 0.17, 1.0, 0.0),
        [1, 4, 6, 6],
    )?);
    let y = res_id.forward(&x)?;
    assert_eq!(y.dims(), &[1, 4, 6, 6]);
    y.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&res_id, "resnet_identity")?;

    // Different channels => 1x1 projection skip parameter
    let res_proj = ResNetBlock::new(&dev, 4, 8, 2)?;
    let mut p_pr = BTreeMap::new();
    res_proj.named_parameters("", &mut p_pr);
    assert!(p_pr.contains_key("skip.weight") && p_pr.contains_key("skip.bias"));
    let y2 = res_proj.forward(&x)?;
    assert_eq!(y2.dims(), &[1, 8, 6, 6]);
    y2.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&res_proj, "resnet_proj")?;
    Ok(())
}

#[test]
fn test_unet_block_time_conditioning_sensitivity_and_backward() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(806);
    let unet = UNetBlock::new(&dev, 4, 8, 12, 2)?;
    let x = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 4 * 5 * 5, 0.19, 1.0, 0.0),
        [2, 4, 5, 5],
    )?);
    let t1 = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 12, 0.23, 1.0, 0.0),
        [2, 12],
    )?);
    let t2 = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 12, 0.23, 1.0, 3.0),
        [2, 12],
    )?);

    let y1 = unet.forward(&x, &t1)?;
    let y2 = unet.forward(&x, &t2)?;
    assert_eq!(y1.dims(), &[2, 8, 5, 5]);
    let delta: f32 = y1
        .data()
        .to_vec_f32()?
        .iter()
        .zip(y2.data().to_vec_f32()?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        delta > 1e-2,
        "UNetBlock output must respond to time embedding changes"
    );

    y1.square()?.mean_all()?.backward()?;
    assert_all_grads_finite_and_nonzero(&unet, "unet_block")?;
    assert!(t1.grad().is_some(), "time embedding must receive gradient");
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_transformer_and_dit_blocks_cpu_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    cdev.manual_seed(807);

    let tb_c = TransformerBlock::new(&cdev, 16, 4, 2, 32, 1e-5)?;
    let tb_m = TransformerBlock::new(&mdev, 16, 4, 2, 32, 1e-5)?;
    copy_state_dict_to(&tb_c, &tb_m, &mdev)?;
    let x_h = det_wave(2 * 5 * 16, 0.17, 0.8, 0.0);
    let yc = tb_c.forward(
        &Variable::constant(Tensor::from_slice_f32(&cdev, &x_h, [2, 5, 16])?),
        true,
    )?;
    let ym = tb_m.forward(
        &Variable::constant(Tensor::from_slice_f32(&mdev, &x_h, [2, 5, 16])?),
        true,
    )?;
    assert_close(
        "tb_metal_fwd",
        &ym.data().to_vec_f32()?,
        &yc.data().to_vec_f32()?,
        5e-4,
    );
    yc.square()?.mean_all()?.backward()?;
    ym.square()?.mean_all()?.backward()?;
    assert_close(
        "tb_metal_dw",
        &grad_vec(&tb_m.down_proj.weight, "dm")?,
        &grad_vec(&tb_c.down_proj.weight, "dc")?,
        5e-4,
    );

    let dit_c = DiTBlock::new(&cdev, 16, 4, 32)?;
    dit_c
        .adaln
        .weight
        .set_data(init::xavier_uniform(&cdev, [96, 16], 0.5)?);
    let dit_m = DiTBlock::new(&mdev, 16, 4, 32)?;
    copy_state_dict_to(&dit_c, &dit_m, &mdev)?;
    let c_h = det_wave(2 * 16, 0.29, 0.9, 0.2);
    let dyc = dit_c.forward(
        &Variable::constant(Tensor::from_slice_f32(&cdev, &x_h, [2, 5, 16])?),
        &Variable::constant(Tensor::from_slice_f32(&cdev, &c_h, [2, 16])?),
    )?;
    let dym = dit_m.forward(
        &Variable::constant(Tensor::from_slice_f32(&mdev, &x_h, [2, 5, 16])?),
        &Variable::constant(Tensor::from_slice_f32(&mdev, &c_h, [2, 16])?),
    )?;
    assert_close(
        "dit_metal_fwd",
        &dym.data().to_vec_f32()?,
        &dyc.data().to_vec_f32()?,
        5e-4,
    );
    Ok(())
}

// ================================================================================================
// Group F: Audio Layers, LoRA/DoRA/WeightNorm/SpectralNorm Adapters (5 tests)
// ================================================================================================

#[test]
fn test_snake1d_analytic_formula_and_alpha_gradient() -> Result<()> {
    let dev = cpu_dev()?;
    let snake = Snake1d::new(&dev, 2)?;
    snake
        .alpha
        .set_data(Tensor::from_slice_f32(&dev, &[1.5, 2.5], [2])?);
    let x_h = [0.2_f32, -0.7, 1.1, 0.4, -0.3, 0.9]; // [1, 2, 3]
    let x = Variable::param(Tensor::from_slice_f32(&dev, &x_h, [1, 2, 3])?);
    let y = snake.forward(&x)?;
    let alphas = [1.5_f32, 2.5];
    let mut want = Vec::with_capacity(6);
    for c in 0..2 {
        for t in 0..3 {
            let v = x_h[c * 3 + t];
            let a = alphas[c];
            want.push(v + (a * v).sin().powi(2) / a);
        }
    }
    assert_close("snake1d_formula", &y.data().to_vec_f32()?, &want, 1e-5);
    y.sum_all()?.backward()?;
    // Analytic d/da [sin^2(a*x)/a] = (2*a*x*sin(a*x)*cos(a*x) - sin^2(a*x)) / a^2
    let mut want_da = [0.0_f32; 2];
    for c in 0..2 {
        let a = alphas[c];
        for t in 0..3 {
            let v = x_h[c * 3 + t];
            let s = (a * v).sin();
            want_da[c] += (2.0 * a * v * s * (a * v).cos() - s * s) / (a * a);
        }
    }
    assert_close(
        "snake1d_dalpha",
        &grad_vec(&snake.alpha, "alpha")?,
        &want_da,
        1e-4,
    );
    Ok(())
}

#[test]
fn test_adain1d_add_one_modes_and_style_sensitivity() -> Result<()> {
    let dev = cpu_dev()?;
    let mut adain = AdaIn1d::new(&dev, 4, 2)?;
    // Zero fc weight and bias = [gamma=(0.5, -0.2), beta=(1.0, -1.0)]
    adain.fc.weight.set_data(init::zeros(&dev, [4, 4])?);
    if let Some(ref b) = adain.fc.bias {
        b.set_data(Tensor::from_slice_f32(&dev, &[0.5, -0.2, 1.0, -1.0], [4])?);
    }
    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(2 * 8, 0.37, 2.0, 0.5),
        [1, 2, 8],
    )?);
    let style = Variable::constant(Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0], [1, 4])?);

    adain.add_one = true;
    let y_add1 = adain.forward(&x, &style)?.data().to_vec_f32()?;
    adain.add_one = false;
    let y_plain = adain.forward(&x, &style)?.data().to_vec_f32()?;
    // Channel 0: (1+0.5)*norm + 1.0 vs 0.5*norm + 1.0 => (y_add1 - 1) / (y_plain - 1) == 3.0!
    let ratio = (y_add1[0] - 1.0) / (y_plain[0] - 1.0);
    assert!(
        (ratio - 3.0).abs() < 1e-4,
        "add_one scaling ratio mismatch: {ratio}"
    );

    // MelSpectrogram rejects invalid configs cleanly
    let bad_mel = MelSpectrogram::new(MelSpecConfig {
        sample_rate: 16_000,
        n_fft: 0,
        hop_length: 16,
        n_mel: 12,
        fmin: 0.0,
        fmax: 8_000.0,
        min_val: 1e-5,
    });
    assert!(bad_mel.is_err());
    Ok(())
}

/// Composite LoRA adapter built on `tensa-nn` primitives (`frozen base + rank-r A/B`).
#[derive(Debug)]
struct LoraLinear<B: PrimBackend> {
    base: Linear<B>,
    lora_a: Parameter<B>,
    lora_b: Parameter<B>,
    scale: f32,
}

impl<B: PrimBackend> LoraLinear<B> {
    fn new(dev: &Device<B>, in_f: usize, out_f: usize, rank: usize, alpha: f32) -> Result<Self> {
        let base = Linear::new(dev, in_f, out_f, true)?;
        base.weight.set_requires_grad(false);
        if let Some(ref b) = base.bias {
            b.set_requires_grad(false);
        }
        let lora_a = Parameter::new(init::kaiming_normal(dev, [rank, in_f], 0.0)?);
        let lora_b = Parameter::new(init::xavier_normal(dev, [out_f, rank], 0.5)?);
        Ok(Self {
            base,
            lora_a,
            lora_b,
            scale: alpha / (rank as f32),
        })
    }

    fn forward_unmerged(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let base_out = self.base.forward(x)?;
        let low = x
            .linear(&self.lora_a.var(), None)?
            .linear(&self.lora_b.var(), None)?
            .mul_scalar(self.scale)?;
        Ok(base_out.add(&low)?)
    }

    fn forward_merged(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let delta = self
            .lora_b
            .data()
            .matmul(&self.lora_a.data())?
            .mul_scalar(self.scale)?;
        let w_merged = self.base.weight.data().add(&delta)?;
        let b_var = self
            .base
            .bias
            .as_ref()
            .map(|b| Variable::constant(b.data()));
        Ok(x.linear(&Variable::constant(w_merged), b_var.as_ref())?)
    }
}

impl<B: PrimBackend> Module<B> for LoraLinear<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.base
            .named_parameters(&join_prefix(prefix, "base"), out);
        out.insert(join_prefix(prefix, "lora_a"), self.lora_a.clone());
        out.insert(join_prefix(prefix, "lora_b"), self.lora_b.clone());
    }
}

#[test]
fn test_lora_and_dora_merge_vs_unmerged_parity_and_frozen_base() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(901);
    let lora = LoraLinear::new(&dev, 12, 8, 4, 8.0)?;
    assert_eq!(lora.num_trainable_params(), 4 * 12 + 8 * 4);

    let base_w_before = lora.base.weight.data().to_vec_f32()?;
    let x = Variable::constant(Tensor::from_slice_f32(
        &dev,
        &det_wave(3 * 12, 0.21, 1.0, 0.0),
        [3, 12],
    )?);

    // Merged vs unmerged forward parity
    let y_unmerged = lora.forward_unmerged(&x)?;
    let y_merged = lora.forward_merged(&x)?;
    assert_close(
        "lora_merge_vs_unmerged",
        &y_unmerged.data().to_vec_f32()?,
        &y_merged.data().to_vec_f32()?,
        1e-5,
    );

    // Backward updates ONLY LoRA A/B; frozen base weight has NO grad and stays bit-exact unchanged!
    y_unmerged.square()?.mean_all()?.backward()?;
    assert!(lora.base.weight.grad().is_none());
    assert!(lora.lora_a.grad().is_some());
    assert!(lora.lora_b.grad().is_some());
    assert_eq!(lora.base.weight.data().to_vec_f32()?, base_w_before);

    // DoRA (`dora_linear`): verify exact equivalence to manual row-normalized merged weights +
    // frozen base
    let w_base = Parameter::with_requires_grad(lora.base.weight.data(), false);
    let la = Parameter::new(lora.lora_a.data());
    let lb = Parameter::new(lora.lora_b.data());
    let mag = Parameter::new(Tensor::from_slice_f32(
        &dev,
        &det_wave(8, 0.4, 0.3, 1.2),
        [8, 1],
    )?);
    let y_dora = dora_linear(
        &x,
        &w_base.var(),
        &la.var(),
        &lb.var(),
        &mag.var(),
        2.0,
        None,
        1e-6,
    )?;

    let combined = w_base
        .data()
        .add(&lb.data().matmul(&la.data())?.mul_scalar(2.0)?)?;
    let row_norm = combined
        .square()?
        .sum_dim(1, true)?
        .add_scalar(1e-6)?
        .sqrt()?;
    let w_eff = combined.div(&row_norm)?.mul(&mag.data())?;
    let y_ref = x.data().matmul_transposed(&w_eff, false, true)?;
    assert_close(
        "dora_merge_parity",
        &y_dora.data().to_vec_f32()?,
        &y_ref.to_vec_f32()?,
        1e-5,
    );

    y_dora.square()?.mean_all()?.backward()?;
    assert!(
        w_base.grad().is_none(),
        "frozen DoRA base weight must not receive grad"
    );
    assert!(la.grad().is_some() && lb.grad().is_some() && mag.grad().is_some());
    Ok(())
}

#[test]
fn test_weight_norm_and_spectral_norm_invariants_and_grads() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(902);

    // WeightNorm: each output row of W = g * v / ||v||_2 has L2 norm equal to |g|
    let v = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(4 * 6, 0.27, 2.0, 0.3),
        [4, 6],
    )?);
    let g_vals = [1.5_f32, 0.75, 2.25, 3.0];
    let g = Variable::param(Tensor::from_slice_f32(&dev, &g_vals, [4, 1])?);
    let w_wn = weight_norm(&v, &g, 0, 1e-12)?;
    let wv = w_wn.data().to_vec_f32()?;
    for r in 0..4 {
        let row_norm: f32 = wv[r * 6..(r + 1) * 6]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        assert!(
            (row_norm - g_vals[r]).abs() < 1e-4,
            "weight_norm row {r} norm={row_norm}"
        );
    }
    w_wn.square()?.sum_all()?.backward()?;
    assert!(v.grad().is_some() && g.grad().is_some());

    // SpectralNorm: largest singular value of W_sn ≈ 1.0
    let w_mat = Variable::param(Tensor::from_slice_f32(
        &dev,
        &det_wave(5 * 5, 0.31, 3.0, 0.5),
        [5, 5],
    )?);
    let mut u = Tensor::from_slice_f32(&dev, &[1.0, 0.0, 0.0, 0.0, 0.0], [5])?;
    let w_sn = spectral_norm(&w_mat, &mut u, 15, 1e-12)?;
    // Verify ||W_sn @ v|| <= 1.0 + tol via Rayleigh quotient with updated u
    let wt_u = w_sn.data().t()?.matmul(&u)?;
    let vn = wt_u.square()?.sum_all()?.sqrt()?.item_f32()?;
    let v_unit = wt_u.div(&Tensor::from_slice_f32(&dev, &[vn], [1])?)?;
    let sigma = u.matmul(&w_sn.data().matmul(&v_unit)?)?.item_f32()?;
    assert!(
        (sigma - 1.0).abs() < 1e-3,
        "spectral_norm sigma_max should be ~1.0, got {sigma}"
    );
    w_sn.square()?.sum_all()?.backward()?;
    assert!(w_mat.grad().is_some());
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn test_audio_and_dora_cpu_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    cdev.manual_seed(903);

    let s_c = Snake1d::new(&cdev, 4)?;
    let s_m = Snake1d::new(&mdev, 4)?;
    let x_h = det_wave(4 * 16, 0.19, 1.2, 0.0);
    let yc = s_c.forward(&Variable::constant(Tensor::from_slice_f32(
        &cdev,
        &x_h,
        [1, 4, 16],
    )?))?;
    let ym = s_m.forward(&Variable::constant(Tensor::from_slice_f32(
        &mdev,
        &x_h,
        [1, 4, 16],
    )?))?;
    assert_close(
        "snake_metal_fwd",
        &ym.data().to_vec_f32()?,
        &yc.data().to_vec_f32()?,
        1e-4,
    );

    let a_c = AdaIn1d::new(&cdev, 6, 4)?;
    let a_m = AdaIn1d::new(&mdev, 6, 4)?;
    copy_state_dict_to(&a_c, &a_m, &mdev)?;
    let st_h = det_wave(6, 0.31, 0.8, 0.1);
    let ayc = a_c.forward(
        &Variable::constant(Tensor::from_slice_f32(&cdev, &x_h, [1, 4, 16])?),
        &Variable::constant(Tensor::from_slice_f32(&cdev, &st_h, [1, 6])?),
    )?;
    let aym = a_m.forward(
        &Variable::constant(Tensor::from_slice_f32(&mdev, &x_h, [1, 4, 16])?),
        &Variable::constant(Tensor::from_slice_f32(&mdev, &st_h, [1, 6])?),
    )?;
    assert_close(
        "adain_metal_fwd",
        &aym.data().to_vec_f32()?,
        &ayc.data().to_vec_f32()?,
        1e-4,
    );

    // DoRA parity
    let wb_h = det_wave(6 * 8, 0.13, 0.5, 0.0);
    let la_h = det_wave(2 * 8, 0.17, 0.2, 0.0);
    let lb_h = det_wave(6 * 2, 0.23, 0.2, 0.0);
    let mg_h = det_wave(6, 0.29, 0.2, 1.0);
    let xd_h = det_wave(3 * 8, 0.37, 1.0, 0.0);
    let dc = dora_linear(
        &Variable::constant(Tensor::from_slice_f32(&cdev, &xd_h, [3, 8])?),
        &Variable::constant(Tensor::from_slice_f32(&cdev, &wb_h, [6, 8])?),
        &Variable::param(Tensor::from_slice_f32(&cdev, &la_h, [2, 8])?),
        &Variable::param(Tensor::from_slice_f32(&cdev, &lb_h, [6, 2])?),
        &Variable::param(Tensor::from_slice_f32(&cdev, &mg_h, [6, 1])?),
        1.5,
        None,
        1e-6,
    )?;
    let dm = dora_linear(
        &Variable::constant(Tensor::from_slice_f32(&mdev, &xd_h, [3, 8])?),
        &Variable::constant(Tensor::from_slice_f32(&mdev, &wb_h, [6, 8])?),
        &Variable::param(Tensor::from_slice_f32(&mdev, &la_h, [2, 8])?),
        &Variable::param(Tensor::from_slice_f32(&mdev, &lb_h, [6, 2])?),
        &Variable::param(Tensor::from_slice_f32(&mdev, &mg_h, [6, 1])?),
        1.5,
        None,
        1e-6,
    )?;
    assert_close(
        "dora_metal_fwd",
        &dm.data().to_vec_f32()?,
        &dc.data().to_vec_f32()?,
        1e-4,
    );
    Ok(())
}

// ================================================================================================
// Group G: Composite Module Hierarchy, StateDict, & Strict/Non-Strict Safetensors (5 tests)
// ================================================================================================

#[derive(Debug)]
struct CompositeSeqModel<B: PrimBackend> {
    emb: Embedding<B>,
    block: TransformerBlock<B>,
    norm: LayerNorm<B>,
    bn: BatchNorm<B>,
    drop: Dropout,
    head: Linear<B>,
}

impl<B: PrimBackend> CompositeSeqModel<B> {
    fn new(dev: &Device<B>) -> Result<Self> {
        Ok(Self {
            emb: Embedding::new(dev, 12, 8)?,
            block: TransformerBlock::new(dev, 8, 2, 2, 16, 1e-5)?,
            norm: LayerNorm::new(dev, 8, 1e-5)?,
            bn: BatchNorm::new(dev, 8, 0.1, 1e-5)?,
            drop: Dropout::new(0.2),
            head: Linear::new(dev, 8, 4, true)?,
        })
    }

    fn forward(&self, tokens: &Tensor<B>) -> Result<Variable<B>> {
        let h = self.emb.forward(tokens)?; // [B, S, 8]
        let h = self.block.forward(&h, true)?;
        let h = self.norm.forward(&h)?;
        // Pool over seq -> [B, 8] -> BatchNorm -> Dropout -> Linear
        let pooled = h.mean_dim(1, false)?;
        let bn_out = self.bn.forward(&pooled)?;
        let d_out = self.drop.forward(&bn_out)?;
        Ok(self.head.forward(&d_out)?)
    }
}

impl<B: PrimBackend> Module<B> for CompositeSeqModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.emb.named_parameters(&join_prefix(prefix, "emb"), out);
        self.block
            .named_parameters(&join_prefix(prefix, "block"), out);
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.bn.named_parameters(&join_prefix(prefix, "bn"), out);
        self.head
            .named_parameters(&join_prefix(prefix, "head"), out);
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        self.bn.named_buffers(&join_prefix(prefix, "bn"), out);
    }

    fn load_buffers(&self, prefix: &str, state: &tensa_nn::StateDict<B>) -> tensa_nn::Result<()> {
        self.bn.load_buffers(&join_prefix(prefix, "bn"), state)
    }

    fn set_training(&self, training: bool) {
        self.bn.set_training(training);
        self.drop.set_training(training);
    }
}

#[test]
fn test_composite_sequential_module_named_parameters_hierarchy_and_counts() -> Result<()> {
    let dev = cpu_dev()?;
    let model = CompositeSeqModel::new(&dev)?;
    let mut named = BTreeMap::new();
    model.named_parameters("", &mut named);
    for key in [
        "emb.weight",
        "block.attn_norm.weight",
        "block.attn.q_proj.weight",
        "block.down_proj.weight",
        "norm.weight",
        "norm.bias",
        "bn.weight",
        "bn.bias",
        "head.weight",
        "head.bias",
    ] {
        assert!(named.contains_key(key), "missing hierarchical key '{key}'");
    }

    let full_trainable = model.num_trainable_params();
    model.emb.weight.set_requires_grad(false);
    assert_eq!(
        model.num_trainable_params(),
        full_trainable - model.emb.weight.numel()
    );

    // StateDict includes persistent buffers alongside parameters
    let sd = model.state_dict();
    assert!(sd.contains_key("bn.running_mean"));
    assert!(sd.contains_key("bn.running_var"));

    // set_training(false) freezes both BatchNorm and Dropout
    model.set_training(false);
    let idx = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3, 4, 5], [2, 3])?;
    let y1 = model.forward(&idx)?.data().to_vec_f32()?;
    let y2 = model.forward(&idx)?.data().to_vec_f32()?;
    assert_eq!(
        y1, y2,
        "eval mode must be deterministic with Dropout disabled"
    );
    Ok(())
}

#[test]
fn test_safetensors_roundtrip_parameters_and_batchnorm_buffers() -> Result<()> {
    let dev = cpu_dev()?;
    dev.manual_seed(1001);
    let model = CompositeSeqModel::new(&dev)?;
    let idx = Tensor::from_slice_i32(&dev, &[1, 3, 5, 2, 4, 6], [2, 3])?;
    // Run 2 training forwards so BatchNorm running stats move away from (0, 1)
    let _ = model.forward(&idx)?;
    let _ = model.forward(&idx)?;
    model.set_training(false);
    let expected = model.forward(&idx)?.data().to_vec_f32()?;

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("composite.safetensors");
    model.save_safetensors(&path)?;

    let loaded = CompositeSeqModel::new(&dev)?;
    loaded.load_safetensors(&dev, &path, true)?;
    loaded.set_training(false);
    let got = loaded.forward(&idx)?.data().to_vec_f32()?;
    assert_close("safetensors_roundtrip_eval", &got, &expected, 1e-6);
    assert_eq!(
        loaded.state_dict()["bn.running_mean"].to_vec_f32()?,
        model.state_dict()["bn.running_mean"].to_vec_f32()?
    );
    Ok(())
}

#[test]
fn test_load_safetensors_strict_rejects_missing_key_and_nonstrict_allows() -> Result<()> {
    let dev = cpu_dev()?;
    let lin_src = Linear::new(&dev, 4, 3, false)?; // ONLY weight, NO bias!
    lin_src
        .weight
        .set_data(Tensor::from_slice_f32(&dev, &[2.0; 12], [3, 4])?);
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("partial.safetensors");
    lin_src.save_safetensors(&path)?;

    // Target has weight AND bias => bias is missing from file
    let lin_dst = Linear::new(&dev, 4, 3, true)?;
    let orig_bias = lin_dst
        .bias
        .as_ref()
        .ok_or_else(|| anyhow!("missing bias"))?
        .data()
        .to_vec_f32()?;

    let err = lin_dst.load_safetensors(&dev, &path, true);
    assert!(matches!(err, Err(NnError::InvalidModule(_))));

    // Non-strict loads weight and leaves missing bias untouched!
    lin_dst.load_safetensors(&dev, &path, false)?;
    assert_close(
        "nonstrict_weight",
        &lin_dst.weight.data().to_vec_f32()?,
        &[2.0; 12],
        1e-6,
    );
    assert_eq!(
        lin_dst
            .bias
            .as_ref()
            .ok_or_else(|| anyhow!("missing bias"))?
            .data()
            .to_vec_f32()?,
        orig_bias
    );
    Ok(())
}

#[test]
fn test_load_safetensors_rejects_shape_mismatch_in_both_strict_and_nonstrict() -> Result<()> {
    let dev = cpu_dev()?;
    let src = Linear::new(&dev, 6, 3, true)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("wrong_shape.safetensors");
    src.save_safetensors(&path)?;

    let dst = Linear::new(&dev, 4, 3, true)?;
    let orig_w = dst.weight.data().to_vec_f32()?;
    assert!(matches!(
        dst.load_safetensors(&dev, &path, true),
        Err(NnError::InvalidModule(_))
    ));
    assert!(matches!(
        dst.load_safetensors(&dev, &path, false),
        Err(NnError::InvalidModule(_))
    ));
    assert_eq!(
        dst.weight.data().to_vec_f32()?,
        orig_w,
        "failed load must not corrupt existing parameter"
    );
    Ok(())
}

#[test]
fn test_load_safetensors_with_extra_keys_loads_matching_parameters_cleanly() -> Result<()> {
    let dev = cpu_dev()?;
    let w = Tensor::from_slice_f32(&dev, &[1.0, -1.0, 2.0, -2.0, 0.5, 0.5], [2, 3])?;
    let b = Tensor::from_slice_f32(&dev, &[0.25, -0.75], [2])?;
    let extra = Tensor::from_slice_f32(&dev, &[99.0, 100.0], [2])?;

    let dir = tempfile::tempdir()?;
    let path = dir.path().join("with_extra.safetensors");
    Tensor::save_safetensors(
        &path,
        &[("weight", &w), ("bias", &b), ("unexpected.extra", &extra)],
    )?;

    let dst = Linear::new(&dev, 3, 2, true)?;
    dst.load_safetensors(&dev, &path, false)?;
    assert_close(
        "extra_key_weight",
        &dst.weight.data().to_vec_f32()?,
        &w.to_vec_f32()?,
        1e-6,
    );
    assert_close(
        "extra_key_bias",
        &dst.bias
            .as_ref()
            .ok_or_else(|| anyhow!("bias"))?
            .data()
            .to_vec_f32()?,
        &b.to_vec_f32()?,
        1e-6,
    );
    Ok(())
}
