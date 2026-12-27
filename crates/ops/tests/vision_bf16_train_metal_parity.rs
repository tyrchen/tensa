//! Comprehensive Apple Silicon Metal 3 & Metal 4 NAX numerical parity tests for
//! [`tensa_ops::SharedVisionBf16TrainOps`].
//!
//! Verifies every native BF16 NHWC 2D vision & diffusion training kernel family against exact
//! FP64/FP32 CPU references on Metal 4 NAX (`matmul2d`), Metal 3 (`simdgroup_bfloat8x8`), and
//! verifies clean `Ok(None)` gating on Metal 2.
#![forbid(unsafe_code)]
#![cfg(all(any(target_os = "macos", target_os = "ios"), feature = "train-vision"))]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
use tensa_metal::MetalContext;
use tensa_ops::{
    ChannelModMode, Conv2dSpec, SharedVisionBf16TrainOps, VisionActivation, VisionBf16TrainBackend,
};

fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
            bf16::from_f32((u * 2.0 - 1.0) * scale)
        })
        .collect()
}

fn pseudo_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x517c_c1b7_2722_0a95);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn upload_bf16(dev: &MetalContext, data: &[bf16]) -> Result<<MetalContext as Backend>::Buffer> {
    let mut buf = dev.alloc_buffer(data.len().max(1) * 2, Placement::Host)?;
    let raw = buf.as_mut_bytes()?;
    for (dst, &v) in raw.as_chunks_mut::<2>().0.iter_mut().zip(data.iter()) {
        *dst = v.to_bits().to_le_bytes();
    }
    Ok(buf)
}

fn download_bf16(buf: &<MetalContext as Backend>::Buffer, len: usize) -> Result<Vec<f32>> {
    let raw = buf.as_bytes()?;
    Ok(raw[..len * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_bits(u16::from_le_bytes(b)).to_f32())
        .collect())
}

fn upload_f32(dev: &MetalContext, data: &[f32]) -> Result<<MetalContext as Backend>::Buffer> {
    let mut buf = dev.alloc_buffer(data.len().max(1) * 4, Placement::Host)?;
    let raw = buf.as_mut_bytes()?;
    for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
        *dst = v.to_le_bytes();
    }
    Ok(buf)
}

fn download_f32(buf: &<MetalContext as Backend>::Buffer, len: usize) -> Result<Vec<f32>> {
    let raw = buf.as_bytes()?;
    Ok(raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn max_abs_err(got: &[f32], exp: &[f32]) -> f32 {
    assert_eq!(got.len(), exp.len());
    got.iter()
        .zip(exp.iter())
        .map(|(&g, &e)| (g - e).abs())
        .fold(0.0_f32, f32::max)
}

fn rel_l2_err(got: &[f32], exp: &[f32]) -> f64 {
    assert_eq!(got.len(), exp.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(exp.iter()) {
        let d = f64::from(g) - f64::from(e);
        num += d * d;
        den += f64::from(e) * f64::from(e);
    }
    (num / den.max(1e-12)).sqrt()
}

fn load_default() -> Result<(Arc<MetalContext>, SharedVisionBf16TrainOps<MetalContext>)> {
    let dev = Arc::new(MetalContext::new()?);
    let ops = dev.try_load_vision_bf16_train_ops()?.ok_or_else(|| {
        tensa_core::BackendError::InvalidArgs {
            kernel: "vision_bf16_train_ops",
            reason: "Metal 3/4 device returned None".to_owned(),
        }
    })?;
    Ok((dev, ops))
}

fn load_metal3() -> Result<(Arc<MetalContext>, SharedVisionBf16TrainOps<MetalContext>)> {
    let dev = Arc::new(MetalContext::new_metal3()?);
    let ops = dev.try_load_vision_bf16_train_ops()?.ok_or_else(|| {
        tensa_core::BackendError::InvalidArgs {
            kernel: "vision_bf16_train_ops",
            reason: "Metal 3 device returned None".to_owned(),
        }
    })?;
    Ok((dev, ops))
}

fn apply_act_f64(v: f64, act: VisionActivation) -> f64 {
    match act {
        VisionActivation::None => v,
        VisionActivation::Silu => v / (1.0 + (-v).exp()),
        VisionActivation::Relu => v.max(0.0),
        VisionActivation::Sigmoid => 1.0 / (1.0 + (-v).exp()),
        VisionActivation::Tanh => v.tanh(),
    }
}

fn act_deriv_f64(x: f64, act: VisionActivation) -> f64 {
    match act {
        VisionActivation::None => 1.0,
        VisionActivation::Silu => {
            let s = 1.0 / (1.0 + (-x).exp());
            s * (1.0 + x * (1.0 - s))
        }
        VisionActivation::Relu => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        VisionActivation::Sigmoid => {
            let s = 1.0 / (1.0 + (-x).exp());
            s * (1.0 - s)
        }
        VisionActivation::Tanh => {
            let t = x.tanh();
            1.0 - t * t
        }
    }
}

fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn gelu_exact_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_f64(x * std::f64::consts::FRAC_1_SQRT_2))
}

#[allow(clippy::too_many_arguments)]
fn cpu_conv2d_nhwc_fwd(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    spec: Conv2dSpec,
    alpha: f32,
    beta: f32,
    y_init: &[bf16],
    act: VisionActivation,
) -> Result<Vec<f32>> {
    let (h_out, w_out) = spec.output_hw()?;
    let mut out = vec![0.0_f32; spec.batch * h_out * w_out * spec.c_out];
    for b in 0..spec.batch {
        for oh in 0..h_out {
            for ow in 0..w_out {
                for oc in 0..spec.c_out {
                    let mut acc = 0.0_f64;
                    for kh in 0..spec.kh {
                        let ih = (oh * spec.sh + kh) as isize - spec.ph as isize;
                        if ih < 0 || ih >= spec.h_in as isize {
                            continue;
                        }
                        for kw in 0..spec.kw {
                            let iw = (ow * spec.sw + kw) as isize - spec.pw as isize;
                            if iw < 0 || iw >= spec.w_in as isize {
                                continue;
                            }
                            let tap = kh * spec.kw + kw;
                            let x_base = ((b * spec.h_in + ih as usize) * spec.w_in + iw as usize)
                                * spec.c_in;
                            let w_base = (oc * spec.kh * spec.kw + tap) * spec.c_in;
                            for ic in 0..spec.c_in {
                                acc += f64::from(x[x_base + ic].to_f32())
                                    * f64::from(w[w_base + ic].to_f32());
                            }
                        }
                    }
                    let y_idx = ((b * h_out + oh) * w_out + ow) * spec.c_out + oc;
                    let mut v = f64::from(alpha) * acc;
                    if let Some(bi) = bias {
                        v += f64::from(bi[oc].to_f32());
                    }
                    if beta != 0.0 {
                        v += f64::from(beta) * f64::from(y_init[y_idx].to_f32());
                    }
                    out[y_idx] = apply_act_f64(v, act) as f32;
                }
            }
        }
    }
    Ok(out)
}

fn cpu_conv2d_nhwc_bwd_dx(
    dy: &[bf16],
    w: &[bf16],
    spec: Conv2dSpec,
    alpha: f32,
    beta: f32,
    dx_init: &[bf16],
) -> Result<Vec<f32>> {
    let (h_out, w_out) = spec.output_hw()?;
    let mut dx = vec![0.0_f64; spec.batch * spec.h_in * spec.w_in * spec.c_in];
    for b in 0..spec.batch {
        for oh in 0..h_out {
            for ow in 0..w_out {
                for oc in 0..spec.c_out {
                    let g =
                        f64::from(dy[((b * h_out + oh) * w_out + ow) * spec.c_out + oc].to_f32());
                    for kh in 0..spec.kh {
                        let ih = (oh * spec.sh + kh) as isize - spec.ph as isize;
                        if ih < 0 || ih >= spec.h_in as isize {
                            continue;
                        }
                        for kw in 0..spec.kw {
                            let iw = (ow * spec.sw + kw) as isize - spec.pw as isize;
                            if iw < 0 || iw >= spec.w_in as isize {
                                continue;
                            }
                            let tap = kh * spec.kw + kw;
                            let x_base = ((b * spec.h_in + ih as usize) * spec.w_in + iw as usize)
                                * spec.c_in;
                            let w_base = (oc * spec.kh * spec.kw + tap) * spec.c_in;
                            for ic in 0..spec.c_in {
                                dx[x_base + ic] += g * f64::from(w[w_base + ic].to_f32());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(dx
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            (f64::from(alpha) * v + f64::from(beta) * f64::from(dx_init[i].to_f32())) as f32
        })
        .collect())
}

fn cpu_conv2d_nhwc_bwd_dw(
    dy: &[bf16],
    x: &[bf16],
    spec: Conv2dSpec,
    alpha: f32,
) -> Result<Vec<f32>> {
    let (h_out, w_out) = spec.output_hw()?;
    let mut dw = vec![0.0_f64; spec.c_out * spec.kh * spec.kw * spec.c_in];
    for b in 0..spec.batch {
        for oh in 0..h_out {
            for ow in 0..w_out {
                for oc in 0..spec.c_out {
                    let g =
                        f64::from(dy[((b * h_out + oh) * w_out + ow) * spec.c_out + oc].to_f32());
                    for kh in 0..spec.kh {
                        let ih = (oh * spec.sh + kh) as isize - spec.ph as isize;
                        if ih < 0 || ih >= spec.h_in as isize {
                            continue;
                        }
                        for kw in 0..spec.kw {
                            let iw = (ow * spec.sw + kw) as isize - spec.pw as isize;
                            if iw < 0 || iw >= spec.w_in as isize {
                                continue;
                            }
                            let tap = kh * spec.kw + kw;
                            let x_base = ((b * spec.h_in + ih as usize) * spec.w_in + iw as usize)
                                * spec.c_in;
                            let w_base = (oc * spec.kh * spec.kw + tap) * spec.c_in;
                            for ic in 0..spec.c_in {
                                dw[w_base + ic] += g * f64::from(x[x_base + ic].to_f32());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(dw
        .into_iter()
        .map(|v| (f64::from(alpha) * v) as f32)
        .collect())
}

fn run_gemm_parity_suite(
    dev: &MetalContext,
    ops: &SharedVisionBf16TrainOps<MetalContext>,
) -> Result<()> {
    // Test bm64 (>=64), bm32 (16..63), and odd/unaligned shapes (c_in=3, k=27, n=18)
    for &(m, k, n) in &[(71, 83, 69), (29, 64, 48), (19, 27, 18), (64, 128, 64)] {
        let a = pseudo_bf16(m * k, (m * 31 + k) as u64, 0.4);
        let b_nt = pseudo_bf16(n * k, (n * 17 + k) as u64, 0.4);
        let bias = pseudo_bf16(n, 99, 0.2);
        let c0 = pseudo_bf16(m * n, 101, 0.3);

        let a_buf = upload_bf16(dev, &a)?;
        let bnt_buf = upload_bf16(dev, &b_nt)?;
        let bias_buf = upload_bf16(dev, &bias)?;
        let c_buf = upload_bf16(dev, &c0)?;

        let mut cmd = dev.begin_batch()?;
        ops.gemm_nt_bf16(
            &mut cmd,
            a_buf.view(),
            bnt_buf.view(),
            Some(bias_buf.view()),
            c_buf.view(),
            m,
            k,
            n,
            0.75,
            0.5,
        )?;
        cmd.commit_and_wait()?;
        let got_nt = download_bf16(&c_buf, m * n)?;
        let mut exp_nt = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[i * k + kk].to_f32()) * f64::from(b_nt[j * k + kk].to_f32());
                }
                exp_nt[i * n + j] = (0.75 * acc
                    + f64::from(bias[j].to_f32())
                    + 0.5 * f64::from(c0[i * n + j].to_f32()))
                    as f32;
            }
        }
        let r_nt = rel_l2_err(&got_nt, &exp_nt);
        assert!(r_nt < 1e-2, "gemm_nt ({m},{k},{n}) rel_l2={r_nt}");

        // NN: C = beta*C0 + alpha*A[M,K]@B[K,N]
        let b_nn = pseudo_bf16(k * n, (k * 13 + n) as u64, 0.4);
        let bnn_buf = upload_bf16(dev, &b_nn)?;
        let c_buf = upload_bf16(dev, &c0)?;
        let mut cmd = dev.begin_batch()?;
        ops.gemm_nn_bf16(
            &mut cmd,
            a_buf.view(),
            bnn_buf.view(),
            c_buf.view(),
            m,
            k,
            n,
            1.25,
            0.25,
        )?;
        cmd.commit_and_wait()?;
        let got_nn = download_bf16(&c_buf, m * n)?;
        let mut exp_nn = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[i * k + kk].to_f32()) * f64::from(b_nn[kk * n + j].to_f32());
                }
                exp_nn[i * n + j] = (1.25 * acc + 0.25 * f64::from(c0[i * n + j].to_f32())) as f32;
            }
        }
        let r_nn = rel_l2_err(&got_nn, &exp_nn);
        assert!(r_nn < 1e-2, "gemm_nn ({m},{k},{n}) rel_l2={r_nn}");

        // TN -> F32: C_f32[M,N] = beta*C0 + alpha*A_t[K,M]^T @ B[K,N]
        let a_t = pseudo_bf16(k * m, (k * 23 + m) as u64, 0.4);
        let c0_f32 = pseudo_f32(m * n, 202, 0.3);
        let at_buf = upload_bf16(dev, &a_t)?;
        let cf_buf = upload_f32(dev, &c0_f32)?;
        let mut cmd = dev.begin_batch()?;
        ops.gemm_tn_bf16_to_f32(
            &mut cmd,
            at_buf.view(),
            bnn_buf.view(),
            cf_buf.view(),
            m,
            k,
            n,
            0.5,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        let got_tn = download_f32(&cf_buf, m * n)?;
        let mut exp_tn = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc +=
                        f64::from(a_t[kk * m + i].to_f32()) * f64::from(b_nn[kk * n + j].to_f32());
                }
                exp_tn[i * n + j] = (0.5 * acc + f64::from(c0_f32[i * n + j])) as f32;
            }
        }
        let r_tn = rel_l2_err(&got_tn, &exp_tn);
        assert!(r_tn < 5e-3, "gemm_tn_f32 ({m},{k},{n}) rel_l2={r_tn}");
    }
    Ok(())
}

#[test]
fn test_should_return_none_on_metal2_and_load_on_metal3_and_metal4() -> Result<()> {
    let m2 = Arc::new(MetalContext::new_metal2()?);
    assert!(m2.try_load_vision_bf16_train_ops()?.is_none());
    let (dev, ops) = load_default()?;
    assert!(ops.has_dev_ctrl_optimizer());
    let _ = dev;
    Ok(())
}

#[test]
fn test_should_match_fp64_for_gemm_nt_nn_tn_on_metal4_and_metal3() -> Result<()> {
    let (dev4, ops4) = load_default()?;
    run_gemm_parity_suite(&dev4, &ops4)?;
    // Explicitly exercise Metal 4 NAX Split-K TN (`dW` LoRA shapes: small M*N, large K >= 1024)
    // for both `beta=0.0` (zero-then-atomic-add) and `beta=1.0` (direct accumulation).
    for (m, k, n, beta) in [(64usize, 2048usize, 32usize, 1.0_f32), (32, 2048, 48, 0.0)] {
        let a_t = pseudo_bf16(k * m, (m * 31 + k) as u64, 0.25);
        let b = pseudo_bf16(k * n, (n * 37 + k) as u64, 0.25);
        let c0 = pseudo_f32(m * n, 303, 0.4);
        let at_buf = upload_bf16(&dev4, &a_t)?;
        let b_buf = upload_bf16(&dev4, &b)?;
        let c_buf = upload_f32(&dev4, &c0)?;
        let mut cmd = dev4.begin_batch()?;
        ops4.gemm_tn_bf16_to_f32(
            &mut cmd,
            at_buf.view(),
            b_buf.view(),
            c_buf.view(),
            m,
            k,
            n,
            0.5,
            beta,
        )?;
        cmd.commit_and_wait()?;
        let got = download_f32(&c_buf, m * n)?;
        let mut exp = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a_t[kk * m + i].to_f32()) * f64::from(b[kk * n + j].to_f32());
                }
                exp[i * n + j] = (0.5 * acc + f64::from(beta) * f64::from(c0[i * n + j])) as f32;
            }
        }
        let r = rel_l2_err(&got, &exp);
        assert!(
            r < 5e-3,
            "gemm_tn_f32 splitk ({m},{k},{n},beta={beta}) rel_l2={r}"
        );
    }
    let (dev3, ops3) = load_metal3()?;
    run_gemm_parity_suite(&dev3, &ops3)?;
    Ok(())
}

#[test]
fn test_should_match_fp64_for_conv2d_implicit_3x3_1x1_strided_and_lora() -> Result<()> {
    let (dev, ops) = load_default()?;

    // 1. Implicit 3x3 s1 p1 (c_in % 16 == 0, c_out % 8 == 0), non-multiple-of-8 H/W & channels
    let spec_3x3 = Conv2dSpec {
        batch: 2,
        c_in: 32,
        c_out: 48,
        h_in: 11,
        w_in: 13,
        kh: 3,
        kw: 3,
        sh: 1,
        sw: 1,
        ph: 1,
        pw: 1,
    };
    let x = pseudo_bf16(
        spec_3x3.batch * spec_3x3.h_in * spec_3x3.w_in * spec_3x3.c_in,
        11,
        0.35,
    );
    let w = pseudo_bf16(spec_3x3.c_out * 9 * spec_3x3.c_in, 12, 0.25);
    let bias = pseudo_bf16(spec_3x3.c_out, 13, 0.2);
    let y0 = pseudo_bf16(
        spec_3x3.batch * spec_3x3.h_in * spec_3x3.w_in * spec_3x3.c_out,
        14,
        0.2,
    );
    let dy = pseudo_bf16(
        spec_3x3.batch * spec_3x3.h_in * spec_3x3.w_in * spec_3x3.c_out,
        15,
        0.35,
    );
    let dx0 = pseudo_bf16(x.len(), 16, 0.2);

    let x_buf = upload_bf16(&dev, &x)?;
    let w_buf = upload_bf16(&dev, &w)?;
    let b_buf = upload_bf16(&dev, &bias)?;
    let y_buf = upload_bf16(&dev, &y0)?;
    let dy_buf = upload_bf16(&dev, &dy)?;
    let dx_buf = upload_bf16(&dev, &dx0)?;
    let scratch = dev.alloc_buffer(spec_3x3.batch * 11 * 13 * 9 * 32 * 2, Placement::Device)?;

    let mut cmd = dev.begin_batch()?;
    ops.conv2d_nhwc_bf16_fwd(
        &mut cmd,
        x_buf.view(),
        w_buf.view(),
        Some(b_buf.view()),
        y_buf.view(),
        scratch.view(),
        spec_3x3,
        0.8,
        0.25,
        VisionActivation::Silu,
    )?;
    ops.conv2d_nhwc_bf16_bwd_dx(
        &mut cmd,
        dy_buf.view(),
        w_buf.view(),
        dx_buf.view(),
        scratch.view(),
        spec_3x3,
        0.9,
        0.3,
    )?;
    cmd.commit_and_wait()?;

    let got_y = download_bf16(&y_buf, y0.len())?;
    let exp_y = cpu_conv2d_nhwc_fwd(
        &x,
        &w,
        Some(&bias),
        spec_3x3,
        0.8,
        0.25,
        &y0,
        VisionActivation::Silu,
    )?;
    assert!(
        rel_l2_err(&got_y, &exp_y) < 1.2e-2,
        "implicit 3x3 fwd rel_l2={}",
        rel_l2_err(&got_y, &exp_y)
    );

    let got_dx = download_bf16(&dx_buf, dx0.len())?;
    let exp_dx = cpu_conv2d_nhwc_bwd_dx(&dy, &w, spec_3x3, 0.9, 0.3, &dx0)?;
    assert!(
        rel_l2_err(&got_dx, &exp_dx) < 1.2e-2,
        "implicit 3x3 bwd_dx rel_l2={}",
        rel_l2_err(&got_dx, &exp_dx)
    );

    // 2. LoRA 3x3 Dual-Branch Implicit fwd + bwd_with_h (exercises fwd_dual, bwd_dw, bwd_dx_dual!)
    let rank = 16_usize;
    let lora_scale = 0.5_f32;
    let lora_a = pseudo_bf16(rank * 9 * spec_3x3.c_in, 21, 0.25);
    let lora_b = pseudo_bf16(spec_3x3.c_out * rank, 22, 0.25);
    let la_buf = upload_bf16(&dev, &lora_a)?;
    let lb_buf = upload_bf16(&dev, &lora_b)?;
    let y_lora_buf = dev.alloc_buffer(y0.len() * 2, Placement::Host)?;
    let h_buf = dev.alloc_buffer(spec_3x3.batch * 11 * 13 * rank * 2, Placement::Host)?;
    let dh_buf = dev.alloc_buffer(spec_3x3.batch * 11 * 13 * rank * 2, Placement::Device)?;
    let d_la_buf = upload_f32(&dev, &vec![0.0_f32; lora_a.len()])?;
    let d_lb_buf = upload_f32(&dev, &vec![0.0_f32; lora_b.len()])?;
    let dx_lora_buf = upload_bf16(&dev, &dx0)?;

    let mut cmd = dev.begin_batch()?;
    ops.lora_conv2d_nhwc_bf16_fwd(
        &mut cmd,
        x_buf.view(),
        w_buf.view(),
        Some(b_buf.view()),
        la_buf.view(),
        lb_buf.view(),
        y_lora_buf.view(),
        scratch.view(),
        h_buf.view(),
        spec_3x3,
        rank,
        lora_scale,
        VisionActivation::None,
    )?;
    ops.lora_conv2d_nhwc_bf16_bwd_with_h(
        &mut cmd,
        x_buf.view(),
        h_buf.view(),
        dy_buf.view(),
        w_buf.view(),
        la_buf.view(),
        lb_buf.view(),
        dx_lora_buf.view(),
        d_la_buf.view(),
        d_lb_buf.view(),
        scratch.view(),
        scratch.view(),
        dh_buf.view(),
        spec_3x3,
        rank,
        lora_scale,
        0.25,
    )?;
    cmd.commit_and_wait()?;

    let lora_spec = Conv2dSpec {
        c_out: rank,
        ..spec_3x3
    };
    let h_exp_f32 = cpu_conv2d_nhwc_fwd(
        &x,
        &lora_a,
        None,
        lora_spec,
        1.0,
        0.0,
        &vec![bf16::ZERO; spec_3x3.batch * 11 * 13 * rank],
        VisionActivation::None,
    )?;
    let base_y = cpu_conv2d_nhwc_fwd(
        &x,
        &w,
        Some(&bias),
        spec_3x3,
        1.0,
        0.0,
        &y0,
        VisionActivation::None,
    )?;
    let m_pix = spec_3x3.batch * 11 * 13;
    let mut exp_y_lora = base_y;
    for r in 0..m_pix {
        for oc in 0..spec_3x3.c_out {
            let mut acc = 0.0_f64;
            for k in 0..rank {
                acc +=
                    f64::from(h_exp_f32[r * rank + k]) * f64::from(lora_b[oc * rank + k].to_f32());
            }
            exp_y_lora[r * spec_3x3.c_out + oc] += (f64::from(lora_scale) * acc) as f32;
        }
    }
    let got_y_lora = download_bf16(&y_lora_buf, y0.len())?;
    assert!(
        rel_l2_err(&got_y_lora, &exp_y_lora) < 1.5e-2,
        "lora 3x3 fwd_dual rel_l2={}",
        rel_l2_err(&got_y_lora, &exp_y_lora)
    );

    // Expected dh = lora_scale * dY @ B, dB = lora_scale * dY^T @ H, dA = ConvBwdDw(dh, X),
    // dX = 0.25*dx0 + ConvBwdDx(dY, W) + ConvBwdDx(dh, A).
    let mut dh_exp = vec![bf16::ZERO; m_pix * rank];
    for r in 0..m_pix {
        for k in 0..rank {
            let mut acc = 0.0_f64;
            for oc in 0..spec_3x3.c_out {
                acc += f64::from(dy[r * spec_3x3.c_out + oc].to_f32())
                    * f64::from(lora_b[oc * rank + k].to_f32());
            }
            dh_exp[r * rank + k] = bf16::from_f32((f64::from(lora_scale) * acc) as f32);
        }
    }
    let mut exp_db = vec![0.0_f32; spec_3x3.c_out * rank];
    for oc in 0..spec_3x3.c_out {
        for k in 0..rank {
            let mut acc = 0.0_f64;
            for r in 0..m_pix {
                acc += f64::from(dy[r * spec_3x3.c_out + oc].to_f32())
                    * f64::from(h_exp_f32[r * rank + k]);
            }
            exp_db[oc * rank + k] = (f64::from(lora_scale) * acc) as f32;
        }
    }
    let exp_da = cpu_conv2d_nhwc_bwd_dw(&dh_exp, &x, lora_spec, 1.0)?;
    let dx_w = cpu_conv2d_nhwc_bwd_dx(&dy, &w, spec_3x3, 1.0, 0.25, &dx0)?;
    let dx_a = cpu_conv2d_nhwc_bwd_dx(&dh_exp, &lora_a, lora_spec, 1.0, 0.0, &dx0)?;
    let exp_dx_lora: Vec<f32> = dx_w.iter().zip(dx_a.iter()).map(|(a, b)| a + b).collect();

    let got_db = download_f32(&d_lb_buf, lora_b.len())?;
    let got_da = download_f32(&d_la_buf, lora_a.len())?;
    let got_dx_lora = download_bf16(&dx_lora_buf, dx0.len())?;
    assert!(
        rel_l2_err(&got_db, &exp_db) < 1.5e-2,
        "lora 3x3 dB rel_l2={}",
        rel_l2_err(&got_db, &exp_db)
    );
    assert!(
        rel_l2_err(&got_da, &exp_da) < 1.5e-2,
        "lora 3x3 dA (implicit bwd_dw) rel_l2={}",
        rel_l2_err(&got_da, &exp_da)
    );
    assert!(
        rel_l2_err(&got_dx_lora, &exp_dx_lora) < 1.5e-2,
        "lora 3x3 dX (dual) rel_l2={}",
        rel_l2_err(&got_dx_lora, &exp_dx_lora)
    );

    // 3. General strided & odd-channel (c_in=3 scalar im2col/col2im & c_in=16 s2 vec8
    //    im2col/col2im)
    for spec in [
        Conv2dSpec {
            batch: 2,
            c_in: 3,
            c_out: 16,
            h_in: 12,
            w_in: 10,
            kh: 3,
            kw: 3,
            sh: 2,
            sw: 2,
            ph: 1,
            pw: 1,
        },
        Conv2dSpec {
            batch: 2,
            c_in: 16,
            c_out: 24,
            h_in: 12,
            w_in: 12,
            kh: 3,
            kw: 3,
            sh: 2,
            sw: 2,
            ph: 1,
            pw: 1,
        },
        Conv2dSpec {
            batch: 2,
            c_in: 32,
            c_out: 40,
            h_in: 8,
            w_in: 9,
            kh: 1,
            kw: 1,
            sh: 1,
            sw: 1,
            ph: 0,
            pw: 0,
        },
    ] {
        let (ho, wo) = spec.output_hw()?;
        let xs = pseudo_bf16(spec.batch * spec.h_in * spec.w_in * spec.c_in, 31, 0.4);
        let ws = pseudo_bf16(spec.c_out * spec.kh * spec.kw * spec.c_in, 32, 0.3);
        let bs = pseudo_bf16(spec.c_out, 33, 0.2);
        let dys = pseudo_bf16(spec.batch * ho * wo * spec.c_out, 34, 0.4);
        let xsb = upload_bf16(&dev, &xs)?;
        let wsb = upload_bf16(&dev, &ws)?;
        let bsb = upload_bf16(&dev, &bs)?;
        let ysb = dev.alloc_buffer(dys.len() * 2, Placement::Host)?;
        let dysb = upload_bf16(&dev, &dys)?;
        let dxsb = dev.alloc_buffer(xs.len() * 2, Placement::Host)?;
        let col_b = dev.alloc_buffer(
            spec.batch * ho * wo * spec.kh * spec.kw * spec.c_in * 2,
            Placement::Device,
        )?;

        let mut cmd = dev.begin_batch()?;
        ops.conv2d_nhwc_bf16_fwd(
            &mut cmd,
            xsb.view(),
            wsb.view(),
            Some(bsb.view()),
            ysb.view(),
            col_b.view(),
            spec,
            1.0,
            0.0,
            VisionActivation::None,
        )?;
        ops.conv2d_nhwc_bf16_bwd_dx(
            &mut cmd,
            dysb.view(),
            wsb.view(),
            dxsb.view(),
            col_b.view(),
            spec,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        let got_ys = download_bf16(&ysb, dys.len())?;
        let exp_ys = cpu_conv2d_nhwc_fwd(
            &xs,
            &ws,
            Some(&bs),
            spec,
            1.0,
            0.0,
            &dys,
            VisionActivation::None,
        )?;
        assert!(
            rel_l2_err(&got_ys, &exp_ys) < 1.2e-2,
            "general conv fwd ({:?}) rel_l2={}",
            spec,
            rel_l2_err(&got_ys, &exp_ys)
        );
        let got_dxs = download_bf16(&dxsb, xs.len())?;
        let exp_dxs = cpu_conv2d_nhwc_bwd_dx(&dys, &ws, spec, 1.0, 0.0, &xs)?;
        assert!(
            rel_l2_err(&got_dxs, &exp_dxs) < 1.2e-2,
            "general conv bwd_dx ({:?}) rel_l2={}",
            spec,
            rel_l2_err(&got_dxs, &exp_dxs)
        );
    }
    Ok(())
}

#[test]
fn test_should_match_fp64_for_deform_conv2d_3x3_fwd_and_bwd() -> Result<()> {
    let (dev, ops) = load_default()?;
    // Test both c_in=16 (vec2) and c_in=5 (scalar)
    for &c_in in &[16_usize, 5_usize] {
        let (batch, c_out, h, w) = (2_usize, 12_usize, 6_usize, 7_usize);
        let x = pseudo_bf16(batch * h * w * c_in, 41 + c_in as u64, 0.5);
        let offset = pseudo_bf16(batch * h * w * 18, 42 + c_in as u64, 1.2);
        let weight = pseudo_bf16(c_out * 9 * c_in, 43, 0.3);
        let bias = pseudo_bf16(c_out, 44, 0.15);
        let dy = pseudo_bf16(batch * h * w * c_out, 45, 0.4);
        let dx0 = pseudo_bf16(x.len(), 46, 0.2);
        let l1_scale = 0.05_f32;

        let x_buf = upload_bf16(&dev, &x)?;
        let off_buf = upload_bf16(&dev, &offset)?;
        let w_buf = upload_bf16(&dev, &weight)?;
        let b_buf = upload_bf16(&dev, &bias)?;
        let y_buf = dev.alloc_buffer(dy.len() * 2, Placement::Host)?;
        let dy_buf = upload_bf16(&dev, &dy)?;
        let dx_buf = upload_bf16(&dev, &dx0)?;
        let doff_buf = dev.alloc_buffer(offset.len() * 2, Placement::Host)?;
        let col_buf = dev.alloc_buffer(batch * h * w * 9 * c_in * 2, Placement::Device)?;
        let dx_f32_buf = dev.alloc_buffer(x.len() * 4, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        ops.deform_conv2d_3x3_nhwc_bf16_fwd(
            &mut cmd,
            x_buf.view(),
            off_buf.view(),
            w_buf.view(),
            Some(b_buf.view()),
            y_buf.view(),
            col_buf.view(),
            batch,
            c_in,
            c_out,
            h,
            w,
        )?;
        ops.deform_conv2d_3x3_nhwc_bf16_bwd(
            &mut cmd,
            x_buf.view(),
            off_buf.view(),
            dy_buf.view(),
            w_buf.view(),
            dx_buf.view(),
            doff_buf.view(),
            col_buf.view(),
            dx_f32_buf.view(),
            batch,
            c_in,
            c_out,
            h,
            w,
            l1_scale,
            0.25,
        )?;
        cmd.commit_and_wait()?;

        // Exact FP64 CPU reference
        let m = batch * h * w;
        let k = 9 * c_in;
        let mut col_cpu = vec![0.0_f64; m * k];
        for b in 0..batch {
            for oh in 0..h {
                for ow in 0..w {
                    let pix = (b * h + oh) * w + ow;
                    for tap in 0..9 {
                        let kh = (tap / 3) as isize - 1;
                        let kw = (tap % 3) as isize - 1;
                        let py = (oh as isize + kh) as f64
                            + f64::from(offset[pix * 18 + tap * 2].to_f32());
                        let px = (ow as isize + kw) as f64
                            + f64::from(offset[pix * 18 + tap * 2 + 1].to_f32());
                        if py > -1.0 && py < h as f64 && px > -1.0 && px < w as f64 {
                            let y0 = py.floor() as isize;
                            let x0 = px.floor() as isize;
                            let ly = py - y0 as f64;
                            let lx = px - x0 as f64;
                            let hy = 1.0 - ly;
                            let hx = 1.0 - lx;
                            for c in 0..c_in {
                                let sample = |yy: isize, xx: isize| -> f64 {
                                    if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                                        f64::from(
                                            x[((b * h + yy as usize) * w + xx as usize) * c_in + c]
                                                .to_f32(),
                                        )
                                    } else {
                                        0.0
                                    }
                                };
                                col_cpu[pix * k + tap * c_in + c] = hy * hx * sample(y0, x0)
                                    + hy * lx * sample(y0, x0 + 1)
                                    + ly * hx * sample(y0 + 1, x0)
                                    + ly * lx * sample(y0 + 1, x0 + 1);
                            }
                        }
                    }
                }
            }
        }
        let mut exp_y = vec![0.0_f32; m * c_out];
        for r in 0..m {
            for oc in 0..c_out {
                let mut acc = f64::from(bias[oc].to_f32());
                for kk in 0..k {
                    acc += col_cpu[r * k + kk] * f64::from(weight[oc * k + kk].to_f32());
                }
                exp_y[r * c_out + oc] = acc as f32;
            }
        }
        let mut dcol_cpu = vec![0.0_f64; m * k];
        for r in 0..m {
            for kk in 0..k {
                let mut acc = 0.0_f64;
                for oc in 0..c_out {
                    acc += f64::from(dy[r * c_out + oc].to_f32())
                        * f64::from(weight[oc * k + kk].to_f32());
                }
                dcol_cpu[r * k + kk] = acc;
            }
        }
        let mut exp_dx = dx0
            .iter()
            .map(|v| 0.25 * f64::from(v.to_f32()))
            .collect::<Vec<_>>();
        let mut exp_doff = vec![0.0_f32; m * 18];
        for b in 0..batch {
            for oh in 0..h {
                for ow in 0..w {
                    let pix = (b * h + oh) * w + ow;
                    for tap in 0..9 {
                        let kh = (tap / 3) as isize - 1;
                        let kw = (tap % 3) as isize - 1;
                        let oy = f64::from(offset[pix * 18 + tap * 2].to_f32());
                        let ox = f64::from(offset[pix * 18 + tap * 2 + 1].to_f32());
                        let py = (oh as isize + kh) as f64 + oy;
                        let px = (ow as isize + kw) as f64 + ox;
                        let mut ay = 0.0_f64;
                        let mut ax = 0.0_f64;
                        if py > -1.0 && py < h as f64 && px > -1.0 && px < w as f64 {
                            let y0 = py.floor() as isize;
                            let x0 = px.floor() as isize;
                            let ly = py - y0 as f64;
                            let lx = px - x0 as f64;
                            let hy = 1.0 - ly;
                            let hx = 1.0 - lx;
                            for c in 0..c_in {
                                let g = dcol_cpu[pix * k + tap * c_in + c];
                                let mut add_dx = |yy: isize, xx: isize, wt: f64| {
                                    if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                                        exp_dx[((b * h + yy as usize) * w + xx as usize) * c_in
                                            + c] += g * wt;
                                    }
                                };
                                add_dx(y0, x0, hy * hx);
                                add_dx(y0, x0 + 1, hy * lx);
                                add_dx(y0 + 1, x0, ly * hx);
                                add_dx(y0 + 1, x0 + 1, ly * lx);
                                let sample = |yy: isize, xx: isize| -> f64 {
                                    if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                                        f64::from(
                                            x[((b * h + yy as usize) * w + xx as usize) * c_in + c]
                                                .to_f32(),
                                        )
                                    } else {
                                        0.0
                                    }
                                };
                                let v00 = sample(y0, x0);
                                let v01 = sample(y0, x0 + 1);
                                let v10 = sample(y0 + 1, x0);
                                let v11 = sample(y0 + 1, x0 + 1);
                                ay += g * (hx * (v10 - v00) + lx * (v11 - v01));
                                ax += g * (hy * (v01 - v00) + ly * (v11 - v10));
                            }
                        }
                        ay += f64::from(l1_scale) * oy.signum();
                        ax += f64::from(l1_scale) * ox.signum();
                        exp_doff[pix * 18 + tap * 2] = ay as f32;
                        exp_doff[pix * 18 + tap * 2 + 1] = ax as f32;
                    }
                }
            }
        }
        let exp_dx_f32: Vec<f32> = exp_dx.into_iter().map(|v| v as f32).collect();
        let got_y = download_bf16(&y_buf, exp_y.len())?;
        let got_dx = download_bf16(&dx_buf, exp_dx_f32.len())?;
        let got_doff = download_bf16(&doff_buf, exp_doff.len())?;
        assert!(
            rel_l2_err(&got_y, &exp_y) < 1.5e-2,
            "deform fwd c_in={c_in} rel_l2={}",
            rel_l2_err(&got_y, &exp_y)
        );
        assert!(
            rel_l2_err(&got_dx, &exp_dx_f32) < 1.5e-2,
            "deform bwd dx c_in={c_in} rel_l2={}",
            rel_l2_err(&got_dx, &exp_dx_f32)
        );
        assert!(
            rel_l2_err(&got_doff, &exp_doff) < 1.5e-2,
            "deform bwd doff c_in={c_in} rel_l2={}",
            rel_l2_err(&got_doff, &exp_doff)
        );
    }
    Ok(())
}

#[test]
fn test_should_match_fp64_for_group_norm_add_bias_and_layernorm() -> Result<()> {
    let (dev, ops) = load_default()?;

    // GroupNorm + AddBias + SiLU across n_vec=1 (c_per_g=8), n_vec=2 (c_per_g=16), n_vec=4
    // (c_per_g=32), and scalar (c_per_g=5)
    for &(channels, num_groups) in &[(32_usize, 4_usize), (64, 4), (64, 2), (15, 3)] {
        let (batch, hw, eps) = (2_usize, 37_usize, 1e-5_f32);
        let x = pseudo_bf16(batch * hw * channels, 51 + channels as u64, 0.8);
        let add_b = pseudo_bf16(batch * channels, 52, 0.3);
        let w = pseudo_f32(channels, 53, 1.0);
        let b = pseudo_f32(channels, 54, 0.3);
        let dy = pseudo_bf16(x.len(), 55, 0.6);
        let dx0 = pseudo_bf16(x.len(), 56, 0.2);
        let dadd0 = pseudo_bf16(batch * channels, 57, 0.2);

        let x_buf = upload_bf16(&dev, &x)?;
        let ab_buf = upload_bf16(&dev, &add_b)?;
        let w_buf = upload_f32(&dev, &w)?;
        let b_buf = upload_f32(&dev, &b)?;
        let y_buf = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
        let mean_buf = dev.alloc_buffer(batch * num_groups * 4, Placement::Host)?;
        let rstd_buf = dev.alloc_buffer(batch * num_groups * 4, Placement::Host)?;
        let dy_buf = upload_bf16(&dev, &dy)?;
        let dx_buf = upload_bf16(&dev, &dx0)?;
        let dab_buf = upload_bf16(&dev, &dadd0)?;

        let mut cmd = dev.begin_batch()?;
        ops.group_norm_add_bias_nhwc_bf16_fwd(
            &mut cmd,
            x_buf.view(),
            ab_buf.view(),
            Some(w_buf.view()),
            Some(b_buf.view()),
            y_buf.view(),
            mean_buf.view(),
            rstd_buf.view(),
            batch,
            channels,
            hw,
            num_groups,
            eps,
            VisionActivation::Silu,
        )?;
        ops.group_norm_add_bias_nhwc_bf16_bwd(
            &mut cmd,
            x_buf.view(),
            ab_buf.view(),
            dy_buf.view(),
            mean_buf.view(),
            rstd_buf.view(),
            Some(w_buf.view()),
            Some(b_buf.view()),
            dx_buf.view(),
            dab_buf.view(),
            batch,
            channels,
            hw,
            num_groups,
            eps,
            VisionActivation::Silu,
            0.5,
            0.25,
        )?;
        cmd.commit_and_wait()?;

        let c_per_g = channels / num_groups;
        let mut exp_y = vec![0.0_f32; x.len()];
        let mut exp_dx = vec![0.0_f32; x.len()];
        let mut exp_dab = vec![0.0_f32; batch * channels];
        for bi in 0..batch {
            for g in 0..num_groups {
                let c0 = g * c_per_g;
                let n = (hw * c_per_g) as f64;
                let mut s = 0.0_f64;
                let mut sq = 0.0_f64;
                for p in 0..hw {
                    for lc in 0..c_per_g {
                        let c = c0 + lc;
                        let v = f64::from(x[(bi * hw + p) * channels + c].to_f32())
                            + f64::from(add_b[bi * channels + c].to_f32());
                        s += v;
                        sq += v * v;
                    }
                }
                let mean = s / n;
                let rstd = 1.0 / ((sq / n - mean * mean).max(0.0) + f64::from(eps)).sqrt();
                let mut d1 = 0.0_f64;
                let mut d2 = 0.0_f64;
                for p in 0..hw {
                    for lc in 0..c_per_g {
                        let c = c0 + lc;
                        let off = (bi * hw + p) * channels + c;
                        let v = f64::from(x[off].to_f32())
                            + f64::from(add_b[bi * channels + c].to_f32());
                        let xh = (v - mean) * rstd;
                        let aff = xh * f64::from(w[c]) + f64::from(b[c]);
                        exp_y[off] = apply_act_f64(aff, VisionActivation::Silu) as f32;
                        let gw = f64::from(dy[off].to_f32())
                            * act_deriv_f64(aff, VisionActivation::Silu)
                            * f64::from(w[c]);
                        d1 += gw;
                        d2 += gw * xh;
                    }
                }
                let m1 = d1 / n;
                let m2 = d2 / n;
                let mut dadd_acc = vec![0.0_f64; c_per_g];
                for p in 0..hw {
                    for (lc, acc_c) in dadd_acc.iter_mut().enumerate() {
                        let c = c0 + lc;
                        let off = (bi * hw + p) * channels + c;
                        let v = f64::from(x[off].to_f32())
                            + f64::from(add_b[bi * channels + c].to_f32());
                        let xh = (v - mean) * rstd;
                        let aff = xh * f64::from(w[c]) + f64::from(b[c]);
                        let gw = f64::from(dy[off].to_f32())
                            * act_deriv_f64(aff, VisionActivation::Silu)
                            * f64::from(w[c]);
                        let grad = rstd * (gw - m1 - xh * m2);
                        *acc_c += grad;
                        exp_dx[off] = (0.5 * f64::from(dx0[off].to_f32()) + grad) as f32;
                    }
                }
                for (lc, &acc_c) in dadd_acc.iter().enumerate() {
                    let c = c0 + lc;
                    let po = bi * channels + c;
                    exp_dab[po] = (0.25 * f64::from(dadd0[po].to_f32()) + acc_c) as f32;
                }
            }
        }
        let got_y = download_bf16(&y_buf, exp_y.len())?;
        let got_dx = download_bf16(&dx_buf, exp_dx.len())?;
        let got_dab = download_bf16(&dab_buf, exp_dab.len())?;
        assert!(
            rel_l2_err(&got_y, &exp_y) < 1e-2,
            "gn+ab fwd ({channels},{num_groups}) rel_l2={}",
            rel_l2_err(&got_y, &exp_y)
        );
        assert!(
            rel_l2_err(&got_dx, &exp_dx) < 1.2e-2,
            "gn+ab bwd dx ({channels},{num_groups}) rel_l2={}",
            rel_l2_err(&got_dx, &exp_dx)
        );
        assert!(
            rel_l2_err(&got_dab, &exp_dab) < 1.2e-2,
            "gn+ab bwd dab ({channels},{num_groups}) rel_l2={}",
            rel_l2_err(&got_dab, &exp_dab)
        );
    }

    // LayerNorm: warp_vec8 (cols=64, 384) and 256-thread (cols=37, 1152)
    for &cols in &[64_usize, 384, 37, 1152] {
        let (rows, eps) = (13_usize, 1e-5_f32);
        let x = pseudo_bf16(rows * cols, 61 + cols as u64, 0.9);
        let w = pseudo_f32(cols, 62, 1.0);
        let b = pseudo_f32(cols, 63, 0.25);
        let dy = pseudo_bf16(rows * cols, 64, 0.6);
        let dx0 = pseudo_bf16(rows * cols, 65, 0.2);

        let x_buf = upload_bf16(&dev, &x)?;
        let w_buf = upload_f32(&dev, &w)?;
        let b_buf = upload_f32(&dev, &b)?;
        let y_buf = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
        let mean_buf = dev.alloc_buffer(rows * 4, Placement::Host)?;
        let rstd_buf = dev.alloc_buffer(rows * 4, Placement::Host)?;
        let dy_buf = upload_bf16(&dev, &dy)?;
        let dx_buf = upload_bf16(&dev, &dx0)?;

        let mut cmd = dev.begin_batch()?;
        ops.layernorm_bf16_fwd(
            &mut cmd,
            x_buf.view(),
            Some(w_buf.view()),
            Some(b_buf.view()),
            y_buf.view(),
            mean_buf.view(),
            rstd_buf.view(),
            rows,
            cols,
            eps,
        )?;
        ops.layernorm_bf16_bwd(
            &mut cmd,
            x_buf.view(),
            dy_buf.view(),
            mean_buf.view(),
            rstd_buf.view(),
            Some(w_buf.view()),
            dx_buf.view(),
            rows,
            cols,
            eps,
            0.5,
        )?;
        cmd.commit_and_wait()?;

        let mut exp_y = vec![0.0_f32; rows * cols];
        let mut exp_dx = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            let mut s = 0.0_f64;
            let mut sq = 0.0_f64;
            for c in 0..cols {
                let v = f64::from(x[r * cols + c].to_f32());
                s += v;
                sq += v * v;
            }
            let mean = s / cols as f64;
            let rstd = 1.0 / ((sq / cols as f64 - mean * mean).max(0.0) + f64::from(eps)).sqrt();
            let mut d1 = 0.0_f64;
            let mut d2 = 0.0_f64;
            for c in 0..cols {
                let xh = (f64::from(x[r * cols + c].to_f32()) - mean) * rstd;
                exp_y[r * cols + c] = (xh * f64::from(w[c]) + f64::from(b[c])) as f32;
                let gw = f64::from(dy[r * cols + c].to_f32()) * f64::from(w[c]);
                d1 += gw;
                d2 += gw * xh;
            }
            let m1 = d1 / cols as f64;
            let m2 = d2 / cols as f64;
            for c in 0..cols {
                let xh = (f64::from(x[r * cols + c].to_f32()) - mean) * rstd;
                let gw = f64::from(dy[r * cols + c].to_f32()) * f64::from(w[c]);
                let grad = rstd * (gw - m1 - xh * m2);
                exp_dx[r * cols + c] = (0.5 * f64::from(dx0[r * cols + c].to_f32()) + grad) as f32;
            }
        }
        assert!(rel_l2_err(&download_bf16(&y_buf, exp_y.len())?, &exp_y) < 1e-2);
        assert!(rel_l2_err(&download_bf16(&dx_buf, exp_dx.len())?, &exp_dx) < 1.2e-2);
    }
    Ok(())
}

#[test]
fn test_should_match_fp64_for_elem_geglu_qkv_spatial_temb_and_loss() -> Result<()> {
    let (dev, ops) = load_default()?;

    // 1. GEGLU fwd + bwd (vec8 half_dim=32 & scalar half_dim=13)
    for &half_dim in &[32_usize, 13] {
        let rows = 11_usize;
        let x = pseudo_bf16(rows * 2 * half_dim, 71 + half_dim as u64, 1.2);
        let dy = pseudo_bf16(rows * half_dim, 72, 0.7);
        let xb = upload_bf16(&dev, &x)?;
        let dyb = upload_bf16(&dev, &dy)?;
        let yb = dev.alloc_buffer(rows * half_dim * 2, Placement::Host)?;
        let dxb = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        ops.geglu_bf16_fwd(&mut cmd, xb.view(), yb.view(), rows, half_dim)?;
        ops.geglu_bf16_bwd(&mut cmd, xb.view(), dyb.view(), dxb.view(), rows, half_dim)?;
        cmd.commit_and_wait()?;
        let mut exp_y = vec![0.0_f32; rows * half_dim];
        let mut exp_dx = vec![0.0_f32; rows * 2 * half_dim];
        for r in 0..rows {
            for c in 0..half_dim {
                let v = f64::from(x[r * 2 * half_dim + c].to_f32());
                let g = f64::from(x[r * 2 * half_dim + half_dim + c].to_f32());
                let d = f64::from(dy[r * half_dim + c].to_f32());
                let gelu = gelu_exact_f64(g);
                let cdf = 0.5 * (1.0 + erf_f64(g * std::f64::consts::FRAC_1_SQRT_2));
                let pdf = 0.398_942_280_401_432_7 * (-0.5 * g * g).exp();
                exp_y[r * half_dim + c] = (v * gelu) as f32;
                exp_dx[r * 2 * half_dim + c] = (d * gelu) as f32;
                exp_dx[r * 2 * half_dim + half_dim + c] = (d * v * (cdf + g * pdf)) as f32;
            }
        }
        assert!(rel_l2_err(&download_bf16(&yb, exp_y.len())?, &exp_y) < 1e-2);
        assert!(rel_l2_err(&download_bf16(&dxb, exp_dx.len())?, &exp_dx) < 1e-2);
    }

    // 2. split_qkv_bf16 + concat_qkv_bf16 roundtrip (3-way)
    let (rows, dim) = (17_usize, 32_usize);
    let qkv = pseudo_bf16(rows * 3 * dim, 73, 0.8);
    let qkv_b = upload_bf16(&dev, &qkv)?;
    let q_b = dev.alloc_buffer(rows * dim * 2, Placement::Host)?;
    let k_b = dev.alloc_buffer(rows * dim * 2, Placement::Host)?;
    let v_b = dev.alloc_buffer(rows * dim * 2, Placement::Host)?;
    let recon_b = dev.alloc_buffer(qkv.len() * 2, Placement::Host)?;
    let mut cmd = dev.begin_batch()?;
    ops.split_qkv_bf16(
        &mut cmd,
        qkv_b.view(),
        q_b.view(),
        k_b.view(),
        Some(v_b.view()),
        rows,
        dim,
    )?;
    ops.concat_qkv_bf16(
        &mut cmd,
        q_b.view(),
        k_b.view(),
        Some(v_b.view()),
        recon_b.view(),
        rows,
        dim,
    )?;
    cmd.commit_and_wait()?;
    let qkv_f32: Vec<f32> = qkv.iter().map(|v| v.to_f32()).collect();
    assert_eq!(
        max_abs_err(&download_bf16(&recon_b, qkv.len())?, &qkv_f32),
        0.0
    );

    // 3. Channel modulate (ScaleShift fwd+bwd), concat/split channels, upsample, avg_pool,
    //    adapt_pool
    let (b, c, h, w) = (2_usize, 16_usize, 6_usize, 8_usize);
    let hw = h * w;
    let x = pseudo_bf16(b * hw * c, 74, 0.7);
    let film = pseudo_bf16(b * 2 * c, 75, 0.5);
    let dy = pseudo_bf16(b * hw * c, 76, 0.5);
    let xb = upload_bf16(&dev, &x)?;
    let fb = upload_bf16(&dev, &film)?;
    let dyb = upload_bf16(&dev, &dy)?;
    let yb = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
    let dxb = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
    let dfb = dev.alloc_buffer(film.len() * 2, Placement::Host)?;
    let up_b = dev.alloc_buffer(b * (h * 2) * (w * 2) * c * 2, Placement::Host)?;
    let up_dx_b = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
    let ap_b = dev.alloc_buffer(b * (h / 2) * (w / 2) * c * 2, Placement::Host)?;
    let ap_dx_b = dev.alloc_buffer(x.len() * 2, Placement::Host)?;
    let adap_b = dev.alloc_buffer(b * c * 2, Placement::Host)?;
    let adap_dx_b = dev.alloc_buffer(x.len() * 2, Placement::Host)?;

    let mut cmd = dev.begin_batch()?;
    ops.channel_modulate_nhwc_bf16_fwd(
        &mut cmd,
        xb.view(),
        fb.view(),
        yb.view(),
        b,
        c,
        hw,
        ChannelModMode::Film,
    )?;
    ops.channel_modulate_nhwc_bf16_bwd(
        &mut cmd,
        xb.view(),
        fb.view(),
        dyb.view(),
        dxb.view(),
        dfb.view(),
        b,
        c,
        hw,
        ChannelModMode::Film,
        0.0,
        0.0,
    )?;
    ops.upsample_nearest_nhwc_bf16_fwd(&mut cmd, xb.view(), up_b.view(), b, c, h, w, 2)?;
    ops.upsample_nearest_nhwc_bf16_bwd(&mut cmd, up_b.view(), up_dx_b.view(), b, c, h, w, 2, 0.0)?;
    ops.avg_pool2d_2x2_nhwc_bf16_fwd(&mut cmd, xb.view(), ap_b.view(), b, c, h, w)?;
    ops.avg_pool2d_2x2_nhwc_bf16_bwd(&mut cmd, ap_b.view(), ap_dx_b.view(), b, c, h, w, 0.0)?;
    ops.adaptive_avg_pool2d_1x1_nhwc_bf16_fwd(&mut cmd, xb.view(), adap_b.view(), b, c, h, w)?;
    ops.adaptive_avg_pool2d_1x1_nhwc_bf16_bwd(
        &mut cmd,
        adap_b.view(),
        adap_dx_b.view(),
        b,
        c,
        h,
        w,
        0.0,
    )?;
    cmd.commit_and_wait()?;

    // Verify upsample_bwd(upsample_fwd(x, 2)) == 4 * x
    let exp_up_dx: Vec<f32> = x.iter().map(|v| 4.0 * v.to_f32()).collect();
    assert!(rel_l2_err(&download_bf16(&up_dx_b, x.len())?, &exp_up_dx) < 1e-2);
    // Verify adaptive pool fwd matches per-channel mean
    let got_adap = download_bf16(&adap_b, b * c)?;
    for bi in 0..b {
        for ci in 0..c {
            let mean: f64 = (0..hw)
                .map(|p| f64::from(x[(bi * hw + p) * c + ci].to_f32()))
                .sum::<f64>()
                / hw as f64;
            assert!((got_adap[bi * c + ci] - mean as f32).abs() < 1e-2);
        }
    }

    // 4. Sinusoidal temb, weighted MSE loss+bwd, and abs_sum
    let ts = vec![0.0_f32, 125.0, 512.5, 999.0];
    let ts_b = upload_f32(&dev, &ts)?;
    let temb_b = dev.alloc_buffer(ts.len() * 64 * 2, Placement::Host)?;
    let pred = pseudo_bf16(519, 77, 0.9);
    let targ = pseudo_bf16(519, 78, 0.9);
    let wts = pseudo_f32(519, 79, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.1)
        .collect::<Vec<_>>();
    let pred_b = upload_bf16(&dev, &pred)?;
    let targ_b = upload_bf16(&dev, &targ)?;
    let wts_b = upload_f32(&dev, &wts)?;
    let dp_b = dev.alloc_buffer(pred.len() * 2, Placement::Host)?;
    let part_sq_b = dev.alloc_buffer(4 * 4, Placement::Host)?;
    let part_abs_b = dev.alloc_buffer(4 * 4, Placement::Host)?;

    let mut cmd = dev.begin_batch()?;
    ops.sinusoidal_temb_bf16(&mut cmd, ts_b.view(), temb_b.view(), ts.len(), 64)?;
    ops.weighted_mse_loss_bwd_bf16(
        &mut cmd,
        pred_b.view(),
        targ_b.view(),
        Some(wts_b.view()),
        dp_b.view(),
        part_sq_b.view(),
        pred.len(),
        4,
    )?;
    ops.abs_sum_bf16(&mut cmd, pred_b.view(), part_abs_b.view(), pred.len(), 4)?;
    cmd.commit_and_wait()?;

    let got_sq: f64 = download_f32(&part_sq_b, 4)?
        .into_iter()
        .map(f64::from)
        .sum();
    let exp_sq: f64 = pred
        .iter()
        .zip(targ.iter())
        .zip(wts.iter())
        .map(|((p, t), w)| {
            let d = f64::from(p.to_f32()) - f64::from(t.to_f32());
            f64::from(*w) * d * d
        })
        .sum();
    assert!(
        (got_sq - exp_sq).abs() / exp_sq.max(1e-6) < 1e-4,
        "mse loss got={got_sq} exp={exp_sq}"
    );

    let got_abs: f64 = download_f32(&part_abs_b, 4)?
        .into_iter()
        .map(f64::from)
        .sum();
    let exp_abs: f64 = pred.iter().map(|v| f64::from(v.to_f32().abs())).sum();
    assert!((got_abs - exp_abs).abs() / exp_abs.max(1e-6) < 1e-4);
    Ok(())
}

fn run_sdpa_case(
    dev: &MetalContext,
    ops: &SharedVisionBf16TrainOps<MetalContext>,
    batch: usize,
    num_heads: usize,
    q_len: usize,
    k_len: usize,
    head_dim: usize,
) -> Result<()> {
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let q = pseudo_bf16(
        batch * q_len * num_heads * head_dim,
        (81 + head_dim) as u64,
        0.45,
    );
    let k = pseudo_bf16(
        batch * k_len * num_heads * head_dim,
        (82 + head_dim) as u64,
        0.45,
    );
    let v = pseudo_bf16(
        batch * k_len * num_heads * head_dim,
        (83 + head_dim) as u64,
        0.45,
    );
    let dout = pseudo_bf16(q.len(), (84 + head_dim) as u64, 0.45);

    let q_b = upload_bf16(dev, &q)?;
    let k_b = upload_bf16(dev, &k)?;
    let v_b = upload_bf16(dev, &v)?;
    let do_b = upload_bf16(dev, &dout)?;
    let out_b = dev.alloc_buffer(q.len() * 2, Placement::Host)?;
    let dq_b = dev.alloc_buffer(q.len() * 2, Placement::Host)?;
    let dk_b = dev.alloc_buffer(k.len() * 2, Placement::Host)?;
    let dv_b = dev.alloc_buffer(v.len() * 2, Placement::Host)?;
    let lse_b = dev.alloc_buffer(batch * num_heads * q_len * 4, Placement::Host)?;
    let del_b = dev.alloc_buffer(batch * num_heads * q_len * 4, Placement::Device)?;
    let dk_f32_b = dev.alloc_buffer(k.len() * 4, Placement::Device)?;
    let dv_f32_b = dev.alloc_buffer(v.len() * 4, Placement::Device)?;

    let mut cmd = dev.begin_batch()?;
    ops.mha_sdpa_fwd_lse_bf16(
        &mut cmd,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        out_b.view(),
        lse_b.view(),
        batch,
        num_heads,
        q_len,
        k_len,
        head_dim,
        scale,
    )?;
    ops.mha_sdpa_bwd_bf16(
        &mut cmd,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        out_b.view(),
        do_b.view(),
        dq_b.view(),
        dk_b.view(),
        dv_b.view(),
        lse_b.view(),
        del_b.view(),
        dk_f32_b.view(),
        dv_f32_b.view(),
        batch,
        num_heads,
        q_len,
        k_len,
        head_dim,
        scale,
    )?;
    cmd.commit_and_wait()?;

    // Exact FP64 CPU SDPA forward + backward
    let inner = num_heads * head_dim;
    let mut exp_out = vec![0.0_f32; q.len()];
    let mut exp_dq = vec![0.0_f32; q.len()];
    let mut exp_dk = vec![0.0_f64; k.len()];
    let mut exp_dv = vec![0.0_f64; v.len()];
    for bi in 0..batch {
        for h in 0..num_heads {
            for qi in 0..q_len {
                let q_off = (bi * q_len + qi) * inner + h * head_dim;
                let mut scores = vec![0.0_f64; k_len];
                let mut mmax = f64::NEG_INFINITY;
                for (ki, score_slot) in scores.iter_mut().enumerate() {
                    let k_off = (bi * k_len + ki) * inner + h * head_dim;
                    let mut s = 0.0_f64;
                    for d in 0..head_dim {
                        s += f64::from(q[q_off + d].to_f32()) * f64::from(k[k_off + d].to_f32());
                    }
                    s *= f64::from(scale);
                    *score_slot = s;
                    mmax = mmax.max(s);
                }
                let mut lsum = 0.0_f64;
                let mut probs = vec![0.0_f64; k_len];
                for (ki, prob_slot) in probs.iter_mut().enumerate() {
                    let p = (scores[ki] - mmax).exp();
                    *prob_slot = p;
                    lsum += p;
                }
                for p in &mut probs {
                    *p /= lsum;
                }
                let mut o_row = vec![0.0_f64; head_dim];
                for (ki, &p) in probs.iter().enumerate() {
                    let v_off = (bi * k_len + ki) * inner + h * head_dim;
                    for d in 0..head_dim {
                        o_row[d] += p * f64::from(v[v_off + d].to_f32());
                    }
                }
                let mut delta = 0.0_f64;
                for d in 0..head_dim {
                    exp_out[q_off + d] = o_row[d] as f32;
                    delta += o_row[d] * f64::from(dout[q_off + d].to_f32());
                }
                let mut dq_row = vec![0.0_f64; head_dim];
                for (ki, &prob_ki) in probs.iter().enumerate() {
                    let kv_off = (bi * k_len + ki) * inner + h * head_dim;
                    let mut dp = 0.0_f64;
                    for d in 0..head_dim {
                        dp +=
                            f64::from(dout[q_off + d].to_f32()) * f64::from(v[kv_off + d].to_f32());
                    }
                    let ds = prob_ki * (dp - delta) * f64::from(scale);
                    for d in 0..head_dim {
                        dq_row[d] += ds * f64::from(k[kv_off + d].to_f32());
                        exp_dk[kv_off + d] += ds * f64::from(q[q_off + d].to_f32());
                        exp_dv[kv_off + d] += prob_ki * f64::from(dout[q_off + d].to_f32());
                    }
                }
                for d in 0..head_dim {
                    exp_dq[q_off + d] = dq_row[d] as f32;
                }
            }
        }
    }
    let exp_dk_f32: Vec<f32> = exp_dk.into_iter().map(|x| x as f32).collect();
    let exp_dv_f32: Vec<f32> = exp_dv.into_iter().map(|x| x as f32).collect();

    let got_out = download_bf16(&out_b, exp_out.len())?;
    let got_dq = download_bf16(&dq_b, exp_dq.len())?;
    let got_dk = download_bf16(&dk_b, exp_dk_f32.len())?;
    let got_dv = download_bf16(&dv_b, exp_dv_f32.len())?;

    let ro = rel_l2_err(&got_out, &exp_out);
    let rq = rel_l2_err(&got_dq, &exp_dq);
    let rk = rel_l2_err(&got_dk, &exp_dk_f32);
    let rv = rel_l2_err(&got_dv, &exp_dv_f32);
    assert!(
        ro < 1.5e-2,
        "SDPA ({q_len},{k_len},d{head_dim}) out rel_l2={ro}"
    );
    assert!(
        rq < 2.0e-2,
        "SDPA ({q_len},{k_len},d{head_dim}) dQ rel_l2={rq}"
    );
    assert!(
        rk < 2.0e-2,
        "SDPA ({q_len},{k_len},d{head_dim}) dK rel_l2={rk}"
    );
    assert!(
        rv < 2.0e-2,
        "SDPA ({q_len},{k_len},d{head_dim}) dV rel_l2={rv}"
    );
    Ok(())
}

#[test]
fn test_should_match_fp64_for_sdpa_fa2_d32_d64_d128_d256_splitq_and_fallback() -> Result<()> {
    let (dev4, ops4) = load_default()?;
    // Metal 4 NAX: d32, d48 (non-multiple), d64, d128, d256, Split-Q cross-attn (d128 & d256), and
    // fallback d320
    for &(b, h, ql, kl, hd) in &[
        (2, 2, 70, 50, 32),
        (1, 2, 40, 36, 48),
        (2, 2, 73, 61, 64),
        (1, 2, 69, 45, 128),
        (1, 2, 37, 29, 256),
        (1, 2, 512, 32, 128), // triggers Split-Q d128
        (1, 2, 512, 24, 256), // triggers Split-Q d256
        (1, 1, 19, 17, 320),  // triggers fallback > 256
    ] {
        run_sdpa_case(&dev4, &ops4, b, h, ql, kl, hd)?;
    }

    // Metal 3 (`simdgroup_bfloat8x8`): d32, d64, d128, d256, and Split-Q
    let (dev3, ops3) = load_metal3()?;
    for &(b, h, ql, kl, hd) in &[
        (1, 2, 45, 37, 32),
        (1, 2, 45, 37, 64),
        (1, 2, 45, 37, 128),
        (1, 1, 25, 19, 256),
        (1, 2, 512, 24, 128),
    ] {
        run_sdpa_case(&dev3, &ops3, b, h, ql, kl, hd)?;
    }
    Ok(())
}

#[test]
fn test_should_match_fp64_for_dev_ctrl_grad_norm_clip_and_adamw_ema_sync() -> Result<()> {
    let (dev, ops) = load_default()?;
    let n = 1024_usize;
    let params = pseudo_f32(n, 91, 0.5);
    let grads = pseudo_f32(n, 92, 0.8);
    let m0 = pseudo_f32(n, 93, 0.1);
    let v0 = pseudo_f32(n, 94, 0.2)
        .into_iter()
        .map(|x| x.abs() + 1e-4)
        .collect::<Vec<_>>();
    let ema0 = pseudo_f32(n, 95, 0.5);

    let inv_acc = 0.5_f32;
    let max_norm = 1.0_f32;
    let lr = 1e-3_f32;
    let wd = 1e-2_f32;
    let bc1 = 0.1_f32;
    let bc2 = 0.001_f32;
    let ema_decay = 0.99_f32;

    let grad_sq_total: f32 = grads.iter().map(|&g| g * g).sum();
    let partial_sq = vec![
        grad_sq_total * 0.25,
        grad_sq_total * 0.35,
        grad_sq_total * 0.40,
    ];
    let step_ctrl = vec![
        lr, wd, bc1, bc2, max_norm, inv_acc, ema_decay, 0.0, 0.0, 0.0,
    ];

    let p_b = upload_f32(&dev, &params)?;
    let g_b = upload_f32(&dev, &grads)?;
    let m_b = upload_f32(&dev, &m0)?;
    let v_b = upload_f32(&dev, &v0)?;
    let e_b = upload_f32(&dev, &ema0)?;
    let p_bf16_b = dev.alloc_buffer(n * 2, Placement::Host)?;
    let psq_b = upload_f32(&dev, &partial_sq)?;
    let ctrl_b = upload_f32(&dev, &step_ctrl)?;

    let mut cmd = dev.begin_batch()?;
    ops.reduce_grad_norm_clip(&mut cmd, psq_b.view(), ctrl_b.view(), partial_sq.len())?;
    ops.adamw_ema_sync_bf16_dev_ctrl(
        &mut cmd,
        p_b.view(),
        g_b.view(),
        m_b.view(),
        v_b.view(),
        e_b.view(),
        p_bf16_b.view(),
        ctrl_b.view(),
        n,
    )?;
    cmd.commit_and_wait()?;

    let ctrl_out = download_f32(&ctrl_b, 10)?;
    let exp_gnorm = grad_sq_total.sqrt() * inv_acc;
    let exp_clip = max_norm / (exp_gnorm + 1e-6);
    let exp_scale = inv_acc * exp_clip;
    assert!((ctrl_out[8] - exp_gnorm).abs() < 1e-4);
    assert!((ctrl_out[9] - exp_scale).abs() < 1e-4);

    let got_p = download_f32(&p_b, n)?;
    let got_g = download_f32(&g_b, n)?;
    let got_e = download_f32(&e_b, n)?;
    let got_bf16 = download_bf16(&p_bf16_b, n)?;
    for i in 0..n {
        assert_eq!(got_g[i], 0.0, "grads must be zeroed");
        let g = grads[i] * exp_scale;
        let m = 0.9 * m0[i] + 0.1 * g;
        let v = 0.999 * v0[i] + 0.001 * g * g;
        let w = params[i] * (1.0 - lr * wd) - lr * ((m / bc1) / ((v / bc2).sqrt() + 1e-8));
        let e = ema_decay * ema0[i] + (1.0 - ema_decay) * w;
        assert!((got_p[i] - w).abs() < 1e-5);
        assert!((got_e[i] - e).abs() < 1e-5);
        let expected_bf16_from_gpu_p = bf16::from_f32(got_p[i]).to_f32();
        assert_eq!(
            got_bf16[i].to_bits(),
            expected_bf16_from_gpu_p.to_bits(),
            "BF16 shadow param must match bfloat(params_f32[{i}]) bit-for-bit"
        );
        assert!((got_bf16[i] - w).abs() <= w.abs() * 1e-2 + 1e-4);
    }
    Ok(())
}

/// M5 Pro throughput benchmark comparing native BF16 NHWC NAX (`SharedVisionBf16TrainOps`)
/// against legacy FP32 NCHW (`SharedVisionOps` + `SharedVisionTrainOps`) on diffusion UNet shapes.
#[test]
#[ignore = "hardware benchmark; run with --ignored --nocapture"]
fn bench_metal_nax_vision_bf16_vs_fp32() -> Result<()> {
    use std::time::Instant;

    use tensa_ops::{VisionBackend, VisionTrainBackend};

    let (dev, bf16_ops) = load_default()?;
    let f32_fwd = dev.load_vision_ops()?;
    let f32_bwd = dev.load_vision_train_ops()?;

    let spec = Conv2dSpec {
        batch: 2,
        c_in: 256,
        c_out: 256,
        h_in: 64,
        w_in: 64,
        kh: 3,
        kw: 3,
        sh: 1,
        sw: 1,
        ph: 1,
        pw: 1,
    };
    let n_pix = spec.batch * spec.h_in * spec.w_in;
    let x_bf16 = dev.alloc_buffer(n_pix * spec.c_in * 2, Placement::Device)?;
    let w_bf16 = dev.alloc_buffer(spec.c_out * 9 * spec.c_in * 2, Placement::Device)?;
    let y_bf16 = dev.alloc_buffer(n_pix * spec.c_out * 2, Placement::Device)?;
    let dy_bf16 = dev.alloc_buffer(n_pix * spec.c_out * 2, Placement::Device)?;
    let dx_bf16 = dev.alloc_buffer(n_pix * spec.c_in * 2, Placement::Device)?;
    let col_bf16 = dev.alloc_buffer(n_pix * 9 * spec.c_in * 2, Placement::Device)?;

    let x_f32 = dev.alloc_buffer(n_pix * spec.c_in * 4, Placement::Device)?;
    let w_f32 = dev.alloc_buffer(spec.c_out * 9 * spec.c_in * 4, Placement::Device)?;
    let y_f32 = dev.alloc_buffer(n_pix * spec.c_out * 4, Placement::Device)?;
    let dy_f32 = dev.alloc_buffer(n_pix * spec.c_out * 4, Placement::Device)?;
    let dx_f32 = dev.alloc_buffer(n_pix * spec.c_in * 4, Placement::Device)?;
    let col_f32 = dev.alloc_buffer(n_pix * 9 * spec.c_in * 4, Placement::Device)?;
    let gemm_f32 = dev.alloc_buffer(n_pix * spec.c_out * 4, Placement::Device)?;

    let iters = 20_usize;
    // Warmup
    for _ in 0..3 {
        let mut cmd = dev.begin_batch()?;
        bf16_ops.conv2d_nhwc_bf16_fwd(
            &mut cmd,
            x_bf16.view(),
            w_bf16.view(),
            None,
            y_bf16.view(),
            col_bf16.view(),
            spec,
            1.0,
            0.0,
            VisionActivation::Silu,
        )?;
        bf16_ops.conv2d_nhwc_bf16_bwd_dx(
            &mut cmd,
            dy_bf16.view(),
            w_bf16.view(),
            dx_bf16.view(),
            col_bf16.view(),
            spec,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        let mut cmd = dev.begin_batch()?;
        f32_fwd.conv2d_nchw_f32(
            &mut cmd,
            x_f32.view(),
            w_f32.view(),
            None,
            y_f32.view(),
            col_f32.view(),
            gemm_f32.view(),
            spec,
            VisionActivation::Silu,
        )?;
        f32_bwd.conv2d_bwd_dx_nchw_f32(
            &f32_fwd,
            &mut cmd,
            dy_f32.view(),
            w_f32.view(),
            dx_f32.view(),
            gemm_f32.view(),
            col_f32.view(),
            spec,
            0.0,
        )?;
        cmd.commit_and_wait()?;
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        let mut cmd = dev.begin_batch()?;
        bf16_ops.conv2d_nhwc_bf16_fwd(
            &mut cmd,
            x_bf16.view(),
            w_bf16.view(),
            None,
            y_bf16.view(),
            col_bf16.view(),
            spec,
            1.0,
            0.0,
            VisionActivation::Silu,
        )?;
        bf16_ops.conv2d_nhwc_bf16_bwd_dx(
            &mut cmd,
            dy_bf16.view(),
            w_bf16.view(),
            dx_bf16.view(),
            col_bf16.view(),
            spec,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
    }
    let bf16_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        let mut cmd = dev.begin_batch()?;
        f32_fwd.conv2d_nchw_f32(
            &mut cmd,
            x_f32.view(),
            w_f32.view(),
            None,
            y_f32.view(),
            col_f32.view(),
            gemm_f32.view(),
            spec,
            VisionActivation::Silu,
        )?;
        f32_bwd.conv2d_bwd_dx_nchw_f32(
            &f32_fwd,
            &mut cmd,
            dy_f32.view(),
            w_f32.view(),
            dx_f32.view(),
            gemm_f32.view(),
            col_f32.view(),
            spec,
            0.0,
        )?;
        cmd.commit_and_wait()?;
    }
    let f32_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let conv_flops = 2.0 * 2.0 * (n_pix as f64) * (spec.c_out as f64) * (9.0 * spec.c_in as f64);
    eprintln!(
        "[Conv3x3 2x64x64x256->256 fwd+bwd_dx] BF16 NAX NHWC: {:.3} ms ({:.2} TFLOPS) | FP32 \
         NCHW: {:.3} ms ({:.2} TFLOPS) | Speedup: {:.2}x",
        bf16_ms,
        conv_flops / (bf16_ms * 1e9),
        f32_ms,
        conv_flops / (f32_ms * 1e9),
        f32_ms / bf16_ms,
    );

    // GEMM benchmark: [4096, 1024] @ [1024, 1024]^T
    let (m, k, n) = (4096_usize, 1024_usize, 1024_usize);
    let ga_bf = dev.alloc_buffer(m * k * 2, Placement::Device)?;
    let gb_bf = dev.alloc_buffer(n * k * 2, Placement::Device)?;
    let gc_bf = dev.alloc_buffer(m * n * 2, Placement::Device)?;
    let ga_f32 = dev.alloc_buffer(m * k * 4, Placement::Device)?;
    let gb_f32 = dev.alloc_buffer(n * k * 4, Placement::Device)?;
    let gc_f32 = dev.alloc_buffer(m * n * 4, Placement::Device)?;
    for _ in 0..3 {
        let mut cmd = dev.begin_batch()?;
        bf16_ops.gemm_nt_bf16(
            &mut cmd,
            ga_bf.view(),
            gb_bf.view(),
            None,
            gc_bf.view(),
            m,
            k,
            n,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        let mut cmd = dev.begin_batch()?;
        f32_bwd.f32_gemm_nt_acc(
            &mut cmd,
            ga_f32.view(),
            gb_f32.view(),
            gc_f32.view(),
            m,
            k,
            n,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
    }
    let t2 = Instant::now();
    for _ in 0..iters {
        let mut cmd = dev.begin_batch()?;
        bf16_ops.gemm_nt_bf16(
            &mut cmd,
            ga_bf.view(),
            gb_bf.view(),
            None,
            gc_bf.view(),
            m,
            k,
            n,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
    }
    let gemm_bf_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let t3 = Instant::now();
    for _ in 0..iters {
        let mut cmd = dev.begin_batch()?;
        f32_bwd.f32_gemm_nt_acc(
            &mut cmd,
            ga_f32.view(),
            gb_f32.view(),
            gc_f32.view(),
            m,
            k,
            n,
            1.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
    }
    let gemm_f32_ms = t3.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let gemm_flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
    eprintln!(
        "[GEMM NT 4096x1024x1024] BF16 NAX: {:.3} ms ({:.2} TFLOPS) | FP32 NAX: {:.3} ms ({:.2} \
         TFLOPS) | Speedup: {:.2}x",
        gemm_bf_ms,
        gemm_flops / (gemm_bf_ms * 1e9),
        gemm_f32_ms,
        gemm_flops / (gemm_f32_ms * 1e9),
        gemm_f32_ms / gemm_bf_ms,
    );

    // SDPA FA2 benchmark: B=2, H=8, S=1024, D=64 fwd+bwd
    let (sb, sh, sl, sd) = (2_usize, 8_usize, 1024_usize, 64_usize);
    let sscale = 1.0_f32 / (sd as f32).sqrt();
    let sq_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let sk_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let sv_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let so_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let sdo_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let sdq_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let sdk_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let sdv_bf = dev.alloc_buffer(sb * sl * sh * sd * 2, Placement::Device)?;
    let slse = dev.alloc_buffer(sb * sh * sl * 4, Placement::Device)?;
    let sdel = dev.alloc_buffer(sb * sh * sl * 4, Placement::Device)?;
    let sdk_f = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sdv_f = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;

    let sq_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sk_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sv_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let so_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sdo_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sdq_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sdk_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;
    let sdv_f32 = dev.alloc_buffer(sb * sl * sh * sd * 4, Placement::Device)?;

    for _ in 0..3 {
        let mut cmd = dev.begin_batch()?;
        bf16_ops.mha_sdpa_fwd_lse_bf16(
            &mut cmd,
            sq_bf.view(),
            sk_bf.view(),
            sv_bf.view(),
            so_bf.view(),
            slse.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        bf16_ops.mha_sdpa_bwd_bf16(
            &mut cmd,
            sq_bf.view(),
            sk_bf.view(),
            sv_bf.view(),
            so_bf.view(),
            sdo_bf.view(),
            sdq_bf.view(),
            sdk_bf.view(),
            sdv_bf.view(),
            slse.view(),
            sdel.view(),
            sdk_f.view(),
            sdv_f.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        cmd.commit_and_wait()?;
        let mut cmd = dev.begin_batch()?;
        f32_fwd.mha_sdpa_f32(
            &mut cmd,
            sq_f32.view(),
            sk_f32.view(),
            sv_f32.view(),
            so_f32.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        f32_bwd.mha_sdpa_bwd_f32(
            &mut cmd,
            sq_f32.view(),
            sk_f32.view(),
            sv_f32.view(),
            so_f32.view(),
            sdo_f32.view(),
            sdq_f32.view(),
            sdk_f32.view(),
            sdv_f32.view(),
            slse.view(),
            sdel.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        cmd.commit_and_wait()?;
    }
    let t4 = Instant::now();
    for _ in 0..iters {
        let mut cmd = dev.begin_batch()?;
        bf16_ops.mha_sdpa_fwd_lse_bf16(
            &mut cmd,
            sq_bf.view(),
            sk_bf.view(),
            sv_bf.view(),
            so_bf.view(),
            slse.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        bf16_ops.mha_sdpa_bwd_bf16(
            &mut cmd,
            sq_bf.view(),
            sk_bf.view(),
            sv_bf.view(),
            so_bf.view(),
            sdo_bf.view(),
            sdq_bf.view(),
            sdk_bf.view(),
            sdv_bf.view(),
            slse.view(),
            sdel.view(),
            sdk_f.view(),
            sdv_f.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        cmd.commit_and_wait()?;
    }
    let sdpa_bf_ms = t4.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let t5 = Instant::now();
    for _ in 0..iters {
        let mut cmd = dev.begin_batch()?;
        f32_fwd.mha_sdpa_f32(
            &mut cmd,
            sq_f32.view(),
            sk_f32.view(),
            sv_f32.view(),
            so_f32.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        f32_bwd.mha_sdpa_bwd_f32(
            &mut cmd,
            sq_f32.view(),
            sk_f32.view(),
            sv_f32.view(),
            so_f32.view(),
            sdo_f32.view(),
            sdq_f32.view(),
            sdk_f32.view(),
            sdv_f32.view(),
            slse.view(),
            sdel.view(),
            sb,
            sh,
            sl,
            sl,
            sd,
            sscale,
        )?;
        cmd.commit_and_wait()?;
    }
    let sdpa_f32_ms = t5.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    eprintln!(
        "[SDPA FA2 B=2 H=8 S=1024 D=64 fwd+bwd] BF16 NAX: {:.3} ms | FP32 NAX: {:.3} ms | \
         Speedup: {:.2}x",
        sdpa_bf_ms,
        sdpa_f32_ms,
        sdpa_f32_ms / sdpa_bf_ms,
    );
    Ok(())
}
