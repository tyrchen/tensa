//! Numerical parity and micro-benchmark tests for P1 + P2 2D vision accelerators:
//! - Metal 4 NAX zero-im2col Implicit-GEMM Conv2d (`3x3`, `1x1`, stride-2, narrow `c_out <= 32`,
//!   fused bias + residual + SiLU) vs FP32 reference (`conv2d_nchw_f32`)
//! - Native `NHWC BF16` resident `conv2d_nhwc_bf16`, `group_norm_nhwc_bf16`, and
//!   `channel_modulate_residual_nhwc_bf16`
//! - Fused NCHW `channel_modulate_residual_f32` (AddBias / MulScale / FiLM + residual + SiLU)
//! - W8A16 per-channel INT8 quantized Conv2d (`conv2d_nchw_w8a16`) on both Metal 4 NAX and Metal 3
//!   fallback paths.

#![cfg(any(target_os = "macos", target_os = "ios"))]
#![forbid(unsafe_code)]

use std::{sync::Arc, time::Instant};

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
use tensa_metal::MetalContext;
use tensa_ops::{
    ChannelModMode, Conv2dSpec, VisionActivation, VisionBackend,
    quantize_conv2d_weights_per_channel_i8,
};

fn lcg_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(u * scale);
    }
    out
}

fn upload_f32(dev: &MetalContext, data: &[f32]) -> Result<tensa_metal::MetalBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    dev.device_buffer_from_slice(&bytes)
}

fn upload_bf16(dev: &MetalContext, data: &[f32]) -> Result<tensa_metal::MetalBuffer> {
    let mut bytes = Vec::with_capacity(data.len() * 2);
    for &v in data {
        bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    dev.device_buffer_from_slice(&bytes)
}

fn upload_i8(dev: &MetalContext, data: &[i8]) -> Result<tensa_metal::MetalBuffer> {
    let bytes: Vec<u8> = data.iter().map(|&v| v as u8).collect();
    dev.device_buffer_from_slice(&bytes)
}

fn read_f32(buf: &tensa_metal::MetalBuffer, len: usize) -> Result<Vec<f32>> {
    let raw = buf.as_bytes()?;
    Ok(raw[..len * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_bf16_as_f32(buf: &tensa_metal::MetalBuffer, len: usize) -> Result<Vec<f32>> {
    let raw = buf.as_bytes()?;
    Ok(raw[..len * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect())
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        1.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f32, |acc, (&x, &y)| acc.max((x - y).abs()))
}

fn assert_conv_case(
    dev: &Arc<MetalContext>,
    ops: &tensa_ops::SharedVisionOps<MetalContext>,
    spec: Conv2dSpec,
    with_residual: bool,
    act: VisionActivation,
) -> Result<()> {
    let (ho, wo) = spec.output_hw()?;
    let x_len = spec.batch * spec.c_in * spec.h_in * spec.w_in;
    let w_len = spec.c_out * spec.c_in * spec.kh * spec.kw;
    let y_len = spec.batch * spec.c_out * ho * wo;
    let (col_len, gemm_len) = spec.scratch_f32_lens()?;

    let x_cpu = lcg_vec(x_len, 101, 0.5);
    let w_cpu = lcg_vec(w_len, 202, 0.25);
    let b_cpu = lcg_vec(spec.c_out, 303, 0.1);
    let r_cpu = lcg_vec(y_len, 404, 0.3);

    let x_buf = upload_f32(dev, &x_cpu)?;
    let w_f32 = upload_f32(dev, &w_cpu)?;
    let b_f32 = upload_f32(dev, &b_cpu)?;
    let w_bf16 = upload_bf16(dev, &w_cpu)?;
    let b_bf16 = upload_bf16(dev, &b_cpu)?;
    let r_buf = upload_f32(dev, &r_cpu)?;

    let (w_i8_cpu, w_scale_cpu) = quantize_conv2d_weights_per_channel_i8(&w_cpu, spec.c_out);
    let w_i8_buf = upload_i8(dev, &w_i8_cpu)?;
    let w_scale_buf = upload_f32(dev, &w_scale_cpu)?;

    let col_f32 = dev.alloc_buffer(col_len * 4, Placement::Device)?;
    let gemm_f32 = dev.alloc_buffer(gemm_len * 4, Placement::Device)?;
    let col_bf16 = dev.alloc_buffer(col_len * 2, Placement::Device)?;
    let gemm_bf16 = dev.alloc_buffer(gemm_len * 2, Placement::Device)?;
    let w_bf16_tmp = dev.alloc_buffer(w_len * 2, Placement::Device)?;

    let y_ref = dev.alloc_buffer(y_len * 4, Placement::Host)?;
    let y_bf16 = dev.alloc_buffer(y_len * 4, Placement::Host)?;
    let y_w8 = dev.alloc_buffer(y_len * 4, Placement::Host)?;

    let mut cmd = dev.begin_batch()?;
    let pre_act = if with_residual {
        VisionActivation::None
    } else {
        act
    };
    ops.conv2d_nchw_f32(
        &mut cmd,
        x_buf.view(),
        w_f32.view(),
        Some(b_f32.view()),
        y_ref.view(),
        col_f32.view(),
        gemm_f32.view(),
        spec,
        pre_act,
    )?;
    if with_residual {
        ops.add_scaled_f32(
            &mut cmd,
            y_ref.view(),
            r_buf.view(),
            y_ref.view(),
            y_len,
            1.0,
            1.0,
        )?;
        if act != VisionActivation::None {
            ops.activation_f32(&mut cmd, y_ref.view(), y_ref.view(), y_len, act)?;
        }
    }

    ops.conv2d_nchw_bf16_w_residual(
        &mut cmd,
        x_buf.view(),
        w_bf16.view(),
        Some(b_bf16.view()),
        with_residual.then(|| r_buf.view()),
        y_bf16.view(),
        col_bf16.view(),
        gemm_bf16.view(),
        spec,
        act,
    )?;

    ops.conv2d_nchw_w8a16(
        &mut cmd,
        x_buf.view(),
        w_i8_buf.view(),
        w_scale_buf.view(),
        Some(b_bf16.view()),
        with_residual.then(|| r_buf.view()),
        y_w8.view(),
        w_bf16_tmp.view(),
        col_bf16.view(),
        gemm_bf16.view(),
        spec,
        act,
    )?;
    cmd.commit_and_wait()?;

    let ref_v = read_f32(&y_ref, y_len)?;
    let bf16_v = read_f32(&y_bf16, y_len)?;
    let w8_v = read_f32(&y_w8, y_len)?;

    let cos_bf16 = cosine_sim(&ref_v, &bf16_v);
    let diff_bf16 = max_abs_diff(&ref_v, &bf16_v);
    let cos_w8 = cosine_sim(&ref_v, &w8_v);
    let diff_w8 = max_abs_diff(&ref_v, &w8_v);
    let max_mag = ref_v.iter().fold(1.0_f32, |acc, &v| acc.max(v.abs()));

    assert!(
        cos_bf16 >= 0.9998 && diff_bf16 <= max_mag * 0.015 + 0.02,
        "BF16 implicit conv parity failed for {spec:?} res={with_residual} act={act:?}: \
         cos={cos_bf16:.6}, max_diff={diff_bf16:.5}, max_mag={max_mag:.3}"
    );
    assert!(
        cos_w8 >= 0.9990 && diff_w8 <= max_mag * 0.03 + 0.03,
        "W8A16 implicit conv parity failed for {spec:?} res={with_residual} act={act:?}: \
         cos={cos_w8:.6}, max_diff={diff_w8:.5}, max_mag={max_mag:.3}"
    );
    Ok(())
}

#[test]
fn implicit_conv_nax_and_metal3_parity() -> Result<()> {
    let dev = Arc::new(MetalContext::new()?);
    let ops = dev.load_vision_ops()?;
    eprintln!(
        "[vision_implicit_nax_parity] has_conv2d_implicit_nax={}",
        ops.has_conv2d_implicit_nax()
    );

    let cases = [
        (
            Conv2dSpec {
                batch: 2,
                c_in: 64,
                c_out: 128,
                h_in: 16,
                w_in: 16,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            },
            false,
            VisionActivation::None,
        ),
        (
            Conv2dSpec {
                batch: 2,
                c_in: 128,
                c_out: 128,
                h_in: 12,
                w_in: 12,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            },
            true,
            VisionActivation::Silu,
        ),
        (
            Conv2dSpec {
                batch: 2,
                c_in: 96,
                c_out: 64,
                h_in: 16,
                w_in: 16,
                kh: 1,
                kw: 1,
                sh: 1,
                sw: 1,
                ph: 0,
                pw: 0,
            },
            true,
            VisionActivation::None,
        ),
        (
            Conv2dSpec {
                batch: 2,
                c_in: 3,
                c_out: 64,
                h_in: 24,
                w_in: 24,
                kh: 3,
                kw: 3,
                sh: 2,
                sw: 2,
                ph: 1,
                pw: 1,
            },
            false,
            VisionActivation::Silu,
        ),
        (
            Conv2dSpec {
                batch: 2,
                c_in: 48,
                c_out: 24,
                h_in: 16,
                w_in: 16,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            },
            true,
            VisionActivation::Tanh,
        ),
    ];

    for (spec, with_res, act) in cases {
        assert_conv_case(&dev, &ops, spec, with_res, act)?;
    }

    let dev3 = Arc::new(MetalContext::new_metal3()?);
    let ops3 = dev3.load_vision_ops()?;
    assert!(!ops3.has_conv2d_implicit_nax());
    for (spec, with_res, act) in [cases[0], cases[2], cases[4]] {
        assert_conv_case(&dev3, &ops3, spec, with_res, act)?;
    }
    Ok(())
}

#[test]
fn nhwc_bf16_and_fused_channel_mod_parity() -> Result<()> {
    let dev = Arc::new(MetalContext::new()?);
    let ops = dev.load_vision_ops()?;

    let (b, c, h, w) = (2_usize, 64_usize, 12_usize, 12_usize);
    let hw = h * w;
    let n = b * c * hw;

    let x_cpu = lcg_vec(n, 701, 0.8);
    let r_cpu = lcg_vec(n, 702, 0.4);
    let film_cpu = lcg_vec(b * 2 * c, 703, 0.25);
    let gn_w_cpu = lcg_vec(c, 704, 0.5);
    let gn_b_cpu = lcg_vec(c, 705, 0.1);

    let x_f32 = upload_f32(&dev, &x_cpu)?;
    let r_f32 = upload_f32(&dev, &r_cpu)?;
    let film_f32 = upload_f32(&dev, &film_cpu)?;
    let gn_w = upload_f32(&dev, &gn_w_cpu)?;
    let gn_b = upload_f32(&dev, &gn_b_cpu)?;

    let tmp1 = dev.alloc_buffer(n * 4, Placement::Device)?;
    let y_ref = dev.alloc_buffer(n * 4, Placement::Host)?;
    let y_fused = dev.alloc_buffer(n * 4, Placement::Host)?;

    let gn_ref = dev.alloc_buffer(n * 4, Placement::Host)?;
    let x_nhwc = dev.alloc_buffer(n * 2, Placement::Device)?;
    let r_nhwc = dev.alloc_buffer(n * 2, Placement::Device)?;
    let gn_nhwc = dev.alloc_buffer(n * 2, Placement::Device)?;
    let gn_back = dev.alloc_buffer(n * 4, Placement::Host)?;
    let mod_nhwc = dev.alloc_buffer(n * 2, Placement::Device)?;
    let mod_back = dev.alloc_buffer(n * 4, Placement::Host)?;

    let mut cmd = dev.begin_batch()?;
    ops.channel_modulate_f32(
        &mut cmd,
        x_f32.view(),
        film_f32.view(),
        tmp1.view(),
        b,
        c,
        hw,
        ChannelModMode::Film,
        VisionActivation::None,
    )?;
    ops.add_scaled_f32(
        &mut cmd,
        tmp1.view(),
        r_f32.view(),
        y_ref.view(),
        n,
        1.0,
        1.0,
    )?;
    ops.activation_f32(
        &mut cmd,
        y_ref.view(),
        y_ref.view(),
        n,
        VisionActivation::Silu,
    )?;

    ops.channel_modulate_residual_f32(
        &mut cmd,
        x_f32.view(),
        film_f32.view(),
        Some(r_f32.view()),
        y_fused.view(),
        b,
        c,
        hw,
        ChannelModMode::Film,
        VisionActivation::Silu,
    )?;

    ops.group_norm_f32(
        &mut cmd,
        x_f32.view(),
        Some(gn_w.view()),
        Some(gn_b.view()),
        gn_ref.view(),
        b,
        c,
        hw,
        16,
        1e-5,
        VisionActivation::Silu,
    )?;
    ops.nchw_f32_to_nhwc_bf16(&mut cmd, x_f32.view(), x_nhwc.view(), b, c, hw)?;
    ops.nchw_f32_to_nhwc_bf16(&mut cmd, r_f32.view(), r_nhwc.view(), b, c, hw)?;
    ops.group_norm_nhwc_bf16(
        &mut cmd,
        x_nhwc.view(),
        Some(gn_w.view()),
        Some(gn_b.view()),
        gn_nhwc.view(),
        b,
        c,
        hw,
        16,
        1e-5,
        VisionActivation::Silu,
    )?;
    ops.nhwc_bf16_to_nchw_f32(
        &mut cmd,
        gn_nhwc.view(),
        gn_back.view(),
        b,
        c,
        hw,
        VisionActivation::None,
    )?;

    ops.channel_modulate_residual_nhwc_bf16(
        &mut cmd,
        x_nhwc.view(),
        film_f32.view(),
        Some(r_nhwc.view()),
        mod_nhwc.view(),
        b,
        c,
        hw,
        ChannelModMode::Film,
        VisionActivation::Silu,
    )?;
    ops.nhwc_bf16_to_nchw_f32(
        &mut cmd,
        mod_nhwc.view(),
        mod_back.view(),
        b,
        c,
        hw,
        VisionActivation::None,
    )?;
    cmd.commit_and_wait()?;

    let ref_v = read_f32(&y_ref, n)?;
    let fused_v = read_f32(&y_fused, n)?;
    assert!(
        max_abs_diff(&ref_v, &fused_v) < 1e-5,
        "fused channel_modulate_residual_f32 mismatch: {}",
        max_abs_diff(&ref_v, &fused_v)
    );

    let gn_ref_v = read_f32(&gn_ref, n)?;
    let gn_nhwc_v = read_f32(&gn_back, n)?;
    assert!(
        cosine_sim(&gn_ref_v, &gn_nhwc_v) >= 0.9998,
        "group_norm_nhwc_bf16 mismatch: cos={}",
        cosine_sim(&gn_ref_v, &gn_nhwc_v)
    );

    let mod_nhwc_v = read_f32(&mod_back, n)?;
    assert!(
        cosine_sim(&ref_v, &mod_nhwc_v) >= 0.9998,
        "channel_modulate_residual_nhwc_bf16 mismatch: cos={}",
        cosine_sim(&ref_v, &mod_nhwc_v)
    );

    if ops.has_conv2d_implicit_nax() {
        let spec = Conv2dSpec {
            batch: b,
            c_in: c,
            c_out: c,
            h_in: h,
            w_in: w,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let w_cpu = lcg_vec(c * c * 9, 801, 0.2);
        let b_cpu = lcg_vec(c, 802, 0.1);
        let w_bf16 = upload_bf16(&dev, &w_cpu)?;
        let b_bf16 = upload_bf16(&dev, &b_cpu)?;
        let y_nhwc = dev.alloc_buffer(n * 2, Placement::Host)?;
        let y_nchw_ref = dev.alloc_buffer(n * 4, Placement::Host)?;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let col_b = dev.alloc_buffer(col_len * 2, Placement::Device)?;
        let gemm_b = dev.alloc_buffer(gemm_len * 2, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        ops.conv2d_nchw_bf16_w_residual(
            &mut cmd,
            x_f32.view(),
            w_bf16.view(),
            Some(b_bf16.view()),
            Some(r_f32.view()),
            y_nchw_ref.view(),
            col_b.view(),
            gemm_b.view(),
            spec,
            VisionActivation::Silu,
        )?;
        ops.conv2d_nhwc_bf16(
            &mut cmd,
            x_nhwc.view(),
            w_bf16.view(),
            Some(b_bf16.view()),
            Some(r_nhwc.view()),
            y_nhwc.view(),
            spec,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;

        let ref_c = read_f32(&y_nchw_ref, n)?;
        let nhwc_raw = read_bf16_as_f32(&y_nhwc, n)?;
        let mut nhwc_as_nchw = vec![0.0_f32; n];
        for bi in 0..b {
            for pos in 0..hw {
                for ci in 0..c {
                    nhwc_as_nchw[(bi * c + ci) * hw + pos] = nhwc_raw[(bi * hw + pos) * c + ci];
                }
            }
        }
        let cos = cosine_sim(&ref_c, &nhwc_as_nchw);
        assert!(
            cos >= 0.9998,
            "conv2d_nhwc_bf16 parity failed: cos={cos:.6}"
        );

        let bspec = Conv2dSpec {
            batch: 8,
            c_in: 128,
            c_out: 128,
            h_in: 48,
            w_in: 48,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let bx = dev.alloc_buffer(8 * 128 * 48 * 48 * 4, Placement::Device)?;
        let bw = dev.alloc_buffer(128 * 128 * 9 * 2, Placement::Device)?;
        let bb = dev.alloc_buffer(128 * 2, Placement::Device)?;
        let by = dev.alloc_buffer(8 * 128 * 48 * 48 * 4, Placement::Device)?;
        let (bcol_len, bgemm_len) = bspec.scratch_f32_lens()?;
        let bcol = dev.alloc_buffer(bcol_len * 2, Placement::Device)?;
        let bgemm = dev.alloc_buffer(bgemm_len * 2, Placement::Device)?;
        let bw_i8 = dev.alloc_buffer(128 * 128 * 9, Placement::Device)?;
        let bw_sc = dev.alloc_buffer(128 * 4, Placement::Device)?;
        let bw_tmp = dev.alloc_buffer(128 * 128 * 9 * 2, Placement::Device)?;

        let t_old = Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..5 {
            ops.im2col_nchw_f32_to_bf16(&mut cmd, bx.view(), bcol.view(), bspec)?;
            ops.linear_bf16(
                &mut cmd,
                bcol.view(),
                bw.view(),
                Some(bb.view()),
                bgemm.view(),
                8 * 48 * 48,
                128 * 9,
                128,
            )?;
            ops.nhwc_bf16_to_nchw_f32(
                &mut cmd,
                bgemm.view(),
                by.view(),
                8,
                128,
                48 * 48,
                VisionActivation::Silu,
            )?;
        }
        cmd.commit_and_wait()?;
        let old_ms = t_old.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let t_new = Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..5 {
            ops.conv2d_nchw_bf16_w(
                &mut cmd,
                bx.view(),
                bw.view(),
                Some(bb.view()),
                by.view(),
                bcol.view(),
                bgemm.view(),
                bspec,
                VisionActivation::Silu,
            )?;
        }
        cmd.commit_and_wait()?;
        let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let t_w8 = Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..5 {
            ops.conv2d_nchw_w8a16(
                &mut cmd,
                bx.view(),
                bw_i8.view(),
                bw_sc.view(),
                Some(bb.view()),
                None,
                by.view(),
                bw_tmp.view(),
                bcol.view(),
                bgemm.view(),
                bspec,
                VisionActivation::Silu,
            )?;
        }
        cmd.commit_and_wait()?;
        let w8_ms = t_w8.elapsed().as_secs_f64() * 1000.0 / 5.0;

        eprintln!(
            "[BENCH 3x3 128->128 @ 48x48 B=8] old im2col+NAX+transpose={old_ms:.2}ms | new \
             zero-im2col NAX BF16={new_ms:.2}ms ({:.2}x) | W8A16 NAX={w8_ms:.2}ms ({:.2}x)",
            old_ms / new_ms,
            old_ms / w8_ms,
        );
    }
    Ok(())
}
