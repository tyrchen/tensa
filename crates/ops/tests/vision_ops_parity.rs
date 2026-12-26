//! Numerical parity tests for [`tensa_ops::SharedVisionOps`].
#![forbid(unsafe_code)]

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
mod gpu_vision_parity {
    use std::sync::Arc;

    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    #[cfg(feature = "cuda")]
    use tensa_cuda::CudaContext as TestBackend;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    use tensa_metal::MetalContext as TestBackend;
    use tensa_ops::{ChannelModMode, Conv2dSpec, SharedVisionOps, VisionActivation, VisionBackend};

    #[cfg(feature = "cuda")]
    const GEMM_TOL: f32 = 2e-2;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    const GEMM_TOL: f32 = 1e-4;

    #[cfg(feature = "cuda")]
    const SDPA_TOL: f32 = 5e-3;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    const SDPA_TOL: f32 = 1e-5;

    fn load_ops() -> Result<(Arc<TestBackend>, SharedVisionOps<TestBackend>)> {
        #[cfg(feature = "cuda")]
        let dev = Arc::new(TestBackend::with_ordinal(0)?);
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let dev = Arc::new(TestBackend::new()?);
        let ops = dev.load_vision_ops()?;
        Ok((dev, ops))
    }

    fn pseudo_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn upload_f32(dev: &TestBackend, data: &[f32]) -> Result<<TestBackend as Backend>::Buffer> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.device_buffer_from_slice(&bytes)
    }

    fn download_f32(buf: &<TestBackend as Backend>::Buffer, len: usize) -> Result<Vec<f32>> {
        let raw = buf.as_bytes()?;
        Ok(raw[..len * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn silu_f64(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn test_should_match_cpu_conv2d_3x3_and_1x1() -> Result<()> {
        let (dev, ops) = load_ops()?;
        for (kh, sh, ph, act) in [
            (3_usize, 1_usize, 1_usize, VisionActivation::Silu),
            (3_usize, 2_usize, 1_usize, VisionActivation::None),
            (1_usize, 1_usize, 0_usize, VisionActivation::Relu),
        ] {
            let spec = Conv2dSpec {
                batch: 2,
                c_in: 6,
                c_out: 8,
                h_in: 8,
                w_in: 8,
                kh,
                kw: kh,
                sh,
                sw: sh,
                ph,
                pw: ph,
            };
            let (h_out, w_out) = spec.output_hw()?;
            let x = pseudo_f32(
                spec.batch * spec.c_in * spec.h_in * spec.w_in,
                101 + kh as u64,
                0.7,
            );
            let w = pseudo_f32(spec.c_out * spec.c_in * kh * kh, 202 + sh as u64, 0.3);
            let b = pseudo_f32(spec.c_out, 303, 0.2);

            let (col_len, gemm_len) = spec.scratch_f32_lens()?;
            let x_buf = upload_f32(&dev, &x)?;
            let w_buf = upload_f32(&dev, &w)?;
            let b_buf = upload_f32(&dev, &b)?;
            let y_buf =
                dev.alloc_buffer(spec.batch * spec.c_out * h_out * w_out * 4, Placement::Host)?;
            let col_buf = dev.alloc_buffer(col_len * 4, Placement::Device)?;
            let gemm_buf = dev.alloc_buffer(gemm_len * 4, Placement::Device)?;

            let mut batch = dev.begin_batch()?;
            ops.conv2d_nchw_f32(
                &mut batch,
                x_buf.view(),
                w_buf.view(),
                Some(b_buf.view()),
                y_buf.view(),
                col_buf.view(),
                gemm_buf.view(),
                spec,
                act,
            )?;
            batch.commit_and_wait()?;
            let got = download_f32(&y_buf, spec.batch * spec.c_out * h_out * w_out)?;

            let mut expected = vec![0.0_f32; got.len()];
            for bi in 0..spec.batch {
                for (co, &bias_co) in b.iter().enumerate() {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            let mut acc = f64::from(bias_co);
                            for ci in 0..spec.c_in {
                                for ky in 0..kh {
                                    for kx in 0..kh {
                                        let ih = (oh * sh + ky) as isize - ph as isize;
                                        let iw = (ow * sh + kx) as isize - ph as isize;
                                        if ih >= 0
                                            && ih < spec.h_in as isize
                                            && iw >= 0
                                            && iw < spec.w_in as isize
                                        {
                                            let xi = ((bi * spec.c_in + ci) * spec.h_in
                                                + ih as usize)
                                                * spec.w_in
                                                + iw as usize;
                                            let wi = ((co * spec.c_in + ci) * kh + ky) * kh + kx;
                                            acc += f64::from(x[xi]) * f64::from(w[wi]);
                                        }
                                    }
                                }
                            }
                            let val = match act {
                                VisionActivation::Silu => silu_f64(acc),
                                VisionActivation::Relu => acc.max(0.0),
                                _ => acc,
                            };
                            let yi = ((bi * spec.c_out + co) * h_out + oh) * w_out + ow;
                            expected[yi] = val as f32;
                        }
                    }
                }
            }
            let err = max_abs_err(&got, &expected);
            assert!(
                err < GEMM_TOL,
                "conv2d (kh={kh}, sh={sh}) max_abs_err={err}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_deform_conv2d_3x3() -> Result<()> {
        let (dev, ops) = load_ops()?;
        let (bs, c_in, c_out, h, w) = (2, 4, 6, 6, 6);
        let x = pseudo_f32(bs * c_in * h * w, 11, 0.8);
        let offset = pseudo_f32(bs * 18 * h * w, 22, 1.5);
        let weight = pseudo_f32(c_out * c_in * 9, 33, 0.35);
        let bias = pseudo_f32(c_out, 44, 0.1);

        let x_buf = upload_f32(&dev, &x)?;
        let off_buf = upload_f32(&dev, &offset)?;
        let w_buf = upload_f32(&dev, &weight)?;
        let b_buf = upload_f32(&dev, &bias)?;
        let y_buf = dev.alloc_buffer(bs * c_out * h * w * 4, Placement::Host)?;
        let col_buf = dev.alloc_buffer(bs * h * w * c_in * 9 * 4, Placement::Device)?;
        let gemm_buf = dev.alloc_buffer(bs * h * w * c_out * 4, Placement::Device)?;

        let mut batch = dev.begin_batch()?;
        ops.deform_conv2d_3x3_nchw_f32(
            &mut batch,
            x_buf.view(),
            off_buf.view(),
            w_buf.view(),
            Some(b_buf.view()),
            y_buf.view(),
            col_buf.view(),
            gemm_buf.view(),
            bs,
            c_in,
            c_out,
            h,
            w,
        )?;
        batch.commit_and_wait()?;
        let got = download_f32(&y_buf, bs * c_out * h * w)?;

        let sample = |bi: usize, ci: usize, fy: f32, fx: f32| -> f64 {
            if fy <= -1.0 || fy >= h as f32 || fx <= -1.0 || fx >= w as f32 {
                return 0.0;
            }
            let y0 = fy.floor() as isize;
            let x0 = fx.floor() as isize;
            let ly = f64::from(fy - y0 as f32);
            let lx = f64::from(fx - x0 as f32);
            let get = |yy: isize, xx: isize| -> f64 {
                if yy >= 0 && yy < h as isize && xx >= 0 && xx < w as isize {
                    f64::from(x[((bi * c_in + ci) * h + yy as usize) * w + xx as usize])
                } else {
                    0.0
                }
            };
            (1.0 - ly) * ((1.0 - lx) * get(y0, x0) + lx * get(y0, x0 + 1))
                + ly * ((1.0 - lx) * get(y0 + 1, x0) + lx * get(y0 + 1, x0 + 1))
        };

        let mut expected = vec![0.0_f32; got.len()];
        let hw = h * w;
        for bi in 0..bs {
            for co in 0..c_out {
                for oh in 0..h {
                    for ow in 0..w {
                        let mut acc = f64::from(bias[co]);
                        let off_base = bi * 18 * hw + oh * w + ow;
                        for ci in 0..c_in {
                            for k_pos in 0..9 {
                                let ky = k_pos / 3;
                                let kx = k_pos % 3;
                                let dy = offset[off_base + (2 * k_pos) * hw];
                                let dx = offset[off_base + (2 * k_pos + 1) * hw];
                                let fy = (oh as isize + ky as isize - 1) as f32 + dy;
                                let fx = (ow as isize + kx as isize - 1) as f32 + dx;
                                let val = sample(bi, ci, fy, fx);
                                acc += val * f64::from(weight[(co * c_in + ci) * 9 + k_pos]);
                            }
                        }
                        expected[((bi * c_out + co) * h + oh) * w + ow] = acc as f32;
                    }
                }
            }
        }
        let err = max_abs_err(&got, &expected);
        assert!(err < GEMM_TOL, "deform_conv2d max_abs_err={err}");
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_group_norm_pixel_shuffle_film_and_sdpa() -> Result<()> {
        let (dev, ops) = load_ops()?;

        // 1. GroupNorm + SiLU
        let (b, c, hw, groups) = (2, 16, 12, 4);
        let x = pseudo_f32(b * c * hw, 55, 1.2);
        let w = pseudo_f32(c, 56, 0.8);
        let bias = pseudo_f32(c, 57, 0.3);
        let x_buf = upload_f32(&dev, &x)?;
        let w_buf = upload_f32(&dev, &w)?;
        let b_buf = upload_f32(&dev, &bias)?;
        let y_buf = dev.alloc_buffer(x.len() * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        ops.group_norm_f32(
            &mut batch,
            x_buf.view(),
            Some(w_buf.view()),
            Some(b_buf.view()),
            y_buf.view(),
            b,
            c,
            hw,
            groups,
            1e-5,
            VisionActivation::Silu,
        )?;
        batch.commit_and_wait()?;
        let got_gn = download_f32(&y_buf, x.len())?;

        let mut exp_gn = vec![0.0_f32; x.len()];
        let cpg = c / groups;
        for bi in 0..b {
            for g in 0..groups {
                let c0 = g * cpg;
                let base = (bi * c + c0) * hw;
                let n = (cpg * hw) as f64;
                let mean = x[base..base + cpg * hw]
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum::<f64>()
                    / n;
                let var = x[base..base + cpg * hw]
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / n;
                let inv_std = 1.0 / (var + 1e-5).sqrt();
                for i in 0..cpg * hw {
                    let ci = c0 + i / hw;
                    let v = (f64::from(x[base + i]) - mean) * inv_std * f64::from(w[ci])
                        + f64::from(bias[ci]);
                    exp_gn[base + i] = silu_f64(v) as f32;
                }
            }
        }
        assert!(max_abs_err(&got_gn, &exp_gn) < 1e-5, "group_norm mismatch");

        // 2. FiLM channel modulation
        let film = pseudo_f32(b * c * 2, 77, 0.5);
        let film_buf = upload_f32(&dev, &film)?;
        let y_film_buf = dev.alloc_buffer(x.len() * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        ops.channel_modulate_f32(
            &mut batch,
            x_buf.view(),
            film_buf.view(),
            y_film_buf.view(),
            b,
            c,
            hw,
            ChannelModMode::Film,
            VisionActivation::None,
        )?;
        batch.commit_and_wait()?;
        let got_film = download_f32(&y_film_buf, x.len())?;
        for bi in 0..b {
            for ci in 0..c {
                let sc = film[bi * 2 * c + ci];
                let sh = film[bi * 2 * c + c + ci];
                for p in 0..hw {
                    let idx = (bi * c + ci) * hw + p;
                    let exp = x[idx] * (1.0 + sc) + sh;
                    assert!((got_film[idx] - exp).abs() < 1e-5);
                }
            }
        }

        // 3. Cross-Attention MHA SDPA (Lq != Lk, head_dim = 64)
        let (ab, heads, lq, lk, d) = (2, 4, 15, 9, 64);
        let inner = heads * d;
        let q = pseudo_f32(ab * lq * inner, 91, 0.6);
        let k = pseudo_f32(ab * lk * inner, 92, 0.6);
        let v = pseudo_f32(ab * lk * inner, 93, 0.6);
        let scale = (d as f32).powf(-0.5);
        let q_buf = upload_f32(&dev, &q)?;
        let k_buf = upload_f32(&dev, &k)?;
        let v_buf = upload_f32(&dev, &v)?;
        let o_buf = dev.alloc_buffer(q.len() * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        ops.mha_sdpa_f32(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            o_buf.view(),
            ab,
            heads,
            lq,
            lk,
            d,
            scale,
        )?;
        batch.commit_and_wait()?;
        let got_o = download_f32(&o_buf, q.len())?;

        let mut exp_o = vec![0.0_f32; q.len()];
        for bi in 0..ab {
            for hi in 0..heads {
                for qi in 0..lq {
                    let q_off = (bi * lq + qi) * inner + hi * d;
                    let mut scores = vec![0.0_f64; lk];
                    let mut m = f64::NEG_INFINITY;
                    for (ki, score_slot) in scores.iter_mut().enumerate() {
                        let k_off = (bi * lk + ki) * inner + hi * d;
                        let mut dot = 0.0_f64;
                        for di in 0..d {
                            dot += f64::from(q[q_off + di]) * f64::from(k[k_off + di]);
                        }
                        let s = dot * f64::from(scale);
                        *score_slot = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for di in 0..d {
                        let mut acc = 0.0_f64;
                        for (ki, &exp_k) in exps.iter().enumerate() {
                            let v_off = (bi * lk + ki) * inner + hi * d;
                            acc += (exp_k / denom) * f64::from(v[v_off + di]);
                        }
                        exp_o[q_off + di] = acc as f32;
                    }
                }
            }
        }
        let err_sdpa = max_abs_err(&got_o, &exp_o);
        assert!(err_sdpa < SDPA_TOL, "mha_sdpa max_abs_err={err_sdpa}");

        // Large-tile FlashAttention-2 path (`head_dim=128`, non-multiple-of-16/32 tails)
        let (b2, h2, lq2, lk2, d2) = (2, 1, 73, 89, 128);
        let q2 = pseudo_f32(b2 * lq2 * h2 * d2, 711, 0.3);
        let k2 = pseudo_f32(b2 * lk2 * h2 * d2, 712, 0.3);
        let v2 = pseudo_f32(b2 * lk2 * h2 * d2, 713, 0.3);
        let q2_buf = upload_f32(&dev, &q2)?;
        let k2_buf = upload_f32(&dev, &k2)?;
        let v2_buf = upload_f32(&dev, &v2)?;
        let o2_buf = dev.alloc_buffer(q2.len() * 4, Placement::Host)?;
        let scale2 = 1.0_f32 / (d2 as f32).sqrt();
        let mut batch = dev.begin_batch()?;
        ops.mha_sdpa_f32(
            &mut batch,
            q2_buf.view(),
            k2_buf.view(),
            v2_buf.view(),
            o2_buf.view(),
            b2,
            h2,
            lq2,
            lk2,
            d2,
            scale2,
        )?;
        batch.commit_and_wait()?;
        let got_o2 = download_f32(&o2_buf, q2.len())?;
        let mut exp_o2 = vec![0.0_f32; q2.len()];
        for bi in 0..b2 {
            for qi in 0..lq2 {
                let q_off = (bi * lq2 + qi) * d2;
                let mut scores = Vec::with_capacity(lk2);
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..lk2 {
                    let k_off = (bi * lk2 + ki) * d2;
                    let mut dot = 0.0_f64;
                    for di in 0..d2 {
                        dot += f64::from(q2[q_off + di]) * f64::from(k2[k_off + di]);
                    }
                    let s = dot * f64::from(scale2);
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let denom: f64 = scores.iter().map(|&s| (s - max_s).exp()).sum();
                for di in 0..d2 {
                    let mut acc = 0.0_f64;
                    for (ki, &s) in scores.iter().enumerate() {
                        let v_off = (bi * lk2 + ki) * d2;
                        acc += ((s - max_s).exp() / denom) * f64::from(v2[v_off + di]);
                    }
                    exp_o2[q_off + di] = acc as f32;
                }
            }
        }
        let err_fa2 = max_abs_err(&got_o2, &exp_o2);
        assert!(err_fa2 < SDPA_TOL, "mha_sdpa_fa2 max_abs_err={err_fa2}");

        // Wider-head FlashAttention-2 path (`head_dim=256`, non-multiple-of-8/16 tails)
        let (b3, h3, lq3, lk3, d3) = (1, 1, 29, 37, 256);
        let q3 = pseudo_f32(b3 * lq3 * h3 * d3, 811, 0.25);
        let k3 = pseudo_f32(b3 * lk3 * h3 * d3, 812, 0.25);
        let v3 = pseudo_f32(b3 * lk3 * h3 * d3, 813, 0.25);
        let q3_buf = upload_f32(&dev, &q3)?;
        let k3_buf = upload_f32(&dev, &k3)?;
        let v3_buf = upload_f32(&dev, &v3)?;
        let o3_buf = dev.alloc_buffer(q3.len() * 4, Placement::Host)?;
        let scale3 = 1.0_f32 / (d3 as f32).sqrt();
        let mut batch = dev.begin_batch()?;
        ops.mha_sdpa_f32(
            &mut batch,
            q3_buf.view(),
            k3_buf.view(),
            v3_buf.view(),
            o3_buf.view(),
            b3,
            h3,
            lq3,
            lk3,
            d3,
            scale3,
        )?;
        batch.commit_and_wait()?;
        let got_o3 = download_f32(&o3_buf, q3.len())?;
        let mut exp_o3 = vec![0.0_f32; q3.len()];
        for qi in 0..lq3 {
            let q_off = qi * d3;
            let mut scores = Vec::with_capacity(lk3);
            let mut max_s = f64::NEG_INFINITY;
            for ki in 0..lk3 {
                let k_off = ki * d3;
                let mut dot = 0.0_f64;
                for di in 0..d3 {
                    dot += f64::from(q3[q_off + di]) * f64::from(k3[k_off + di]);
                }
                let s = dot * f64::from(scale3);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let denom: f64 = scores.iter().map(|&s| (s - max_s).exp()).sum();
            for di in 0..d3 {
                let mut acc = 0.0_f64;
                for (ki, &s) in scores.iter().enumerate() {
                    let v_off = ki * d3;
                    acc += ((s - max_s).exp() / denom) * f64::from(v3[v_off + di]);
                }
                exp_o3[q_off + di] = acc as f32;
            }
        }
        let err_fa2_d256 = max_abs_err(&got_o3, &exp_o3);
        assert!(
            err_fa2_d256 < SDPA_TOL,
            "mha_sdpa_fa2_d256 max_abs_err={err_fa2_d256}"
        );

        // 512-dim head exercising multi-chunk (`tgid.x in {0, 1}`) NAX / Tensor Core FA2
        let (b4, h4, lq4, lk4, d4) = (1, 1, 19, 37, 512);
        let q4 = pseudo_f32(b4 * lq4 * h4 * d4, 911, 0.2);
        let k4 = pseudo_f32(b4 * lk4 * h4 * d4, 912, 0.2);
        let v4 = pseudo_f32(b4 * lk4 * h4 * d4, 913, 0.2);
        let q4_buf = upload_f32(&dev, &q4)?;
        let k4_buf = upload_f32(&dev, &k4)?;
        let v4_buf = upload_f32(&dev, &v4)?;
        let o4_buf = dev.alloc_buffer(q4.len() * 4, Placement::Host)?;
        let scale4 = 1.0_f32 / (d4 as f32).sqrt();
        let mut batch = dev.begin_batch()?;
        ops.mha_sdpa_f32(
            &mut batch,
            q4_buf.view(),
            k4_buf.view(),
            v4_buf.view(),
            o4_buf.view(),
            b4,
            h4,
            lq4,
            lk4,
            d4,
            scale4,
        )?;
        batch.commit_and_wait()?;
        let got_o4 = download_f32(&o4_buf, q4.len())?;
        let mut exp_o4 = vec![0.0_f32; q4.len()];
        for qi in 0..lq4 {
            let q_off = qi * d4;
            let mut scores = Vec::with_capacity(lk4);
            let mut max_s = f64::NEG_INFINITY;
            for ki in 0..lk4 {
                let k_off = ki * d4;
                let mut dot = 0.0_f64;
                for di in 0..d4 {
                    dot += f64::from(q4[q_off + di]) * f64::from(k4[k_off + di]);
                }
                let s = dot * f64::from(scale4);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let denom: f64 = scores.iter().map(|&s| (s - max_s).exp()).sum();
            for di in 0..d4 {
                let mut acc = 0.0_f64;
                for (ki, &s) in scores.iter().enumerate() {
                    let v_off = ki * d4;
                    acc += ((s - max_s).exp() / denom) * f64::from(v4[v_off + di]);
                }
                exp_o4[q_off + di] = acc as f32;
            }
        }
        let err_fa2_d512 = max_abs_err(&got_o4, &exp_o4);
        assert!(
            err_fa2_d512 < SDPA_TOL,
            "mha_sdpa_fa2_d512 max_abs_err={err_fa2_d512}"
        );
        Ok(())
    }

    #[test]
    fn test_should_match_cpu_pixel_shuffle_geglu_and_upsample_bicubic() -> Result<()> {
        let (dev, ops) = load_ops()?;

        // PixelShuffle 2x
        let (b, c_out, h, w) = (2, 3, 4, 5);
        let x = pseudo_f32(b * c_out * 4 * h * w, 123, 1.0);
        let x_buf = upload_f32(&dev, &x)?;
        let y_buf = dev.alloc_buffer(x.len() * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        ops.pixel_shuffle_2x_f32(
            &mut batch,
            x_buf.view(),
            y_buf.view(),
            b,
            c_out,
            h,
            w,
            VisionActivation::None,
        )?;
        batch.commit_and_wait()?;
        let got_ps = download_f32(&y_buf, x.len())?;
        for bi in 0..b {
            for co in 0..c_out {
                for oh in 0..h * 2 {
                    for ow in 0..w * 2 {
                        let cin = co * 4 + (oh & 1) * 2 + (ow & 1);
                        let src = ((bi * (c_out * 4) + cin) * h + (oh >> 1)) * w + (ow >> 1);
                        let dst = ((bi * c_out + co) * (h * 2) + oh) * (w * 2) + ow;
                        assert_eq!(got_ps[dst], x[src]);
                    }
                }
            }
        }

        // Bicubic 6x6 -> 8x8 with clamp [0, 1]
        let bc = 2;
        let img = pseudo_f32(bc * 6 * 6, 456, 0.5)
            .into_iter()
            .map(|v| (v + 0.5).clamp(0.0, 1.0))
            .collect::<Vec<_>>();
        let img_buf = upload_f32(&dev, &img)?;
        let out_buf = dev.alloc_buffer(bc * 8 * 8 * 4, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        ops.upsample_bicubic_f32(
            &mut batch,
            img_buf.view(),
            out_buf.view(),
            bc,
            6,
            6,
            8,
            8,
            true,
        )?;
        batch.commit_and_wait()?;
        let got_bc = download_f32(&out_buf, bc * 8 * 8)?;
        assert!(
            got_bc
                .iter()
                .all(|&v| (0.0..=1.0).contains(&v) && v.is_finite())
        );
        Ok(())
    }

    #[test]
    #[ignore = "microbenchmark for UNet hotspot profiling"]
    #[allow(clippy::print_stderr)]
    fn bench_vision_unet_hotspots() -> Result<()> {
        let (dev, ops) = load_ops()?;
        eprintln!(
            "caps={:?} has_f32_gemm_nax={}",
            dev.caps(),
            ops.has_f32_gemm_nax()
        );

        // 1. Conv2d 3x3 at 48x48, B=4, C=128->128
        let spec = Conv2dSpec {
            batch: 4,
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
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let x = dev.alloc_buffer(4 * 128 * 48 * 48 * 4, Placement::Device)?;
        let w = dev.alloc_buffer(128 * 128 * 9 * 4, Placement::Device)?;
        let y = dev.alloc_buffer(4 * 128 * 48 * 48 * 4, Placement::Device)?;
        let col = dev.alloc_buffer(col_len * 4, Placement::Device)?;
        let gemm = dev.alloc_buffer(gemm_len * 4, Placement::Device)?;
        let t0 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..10 {
            ops.conv2d_nchw_f32(
                &mut cmd,
                x.view(),
                w.view(),
                None,
                y.view(),
                col.view(),
                gemm.view(),
                spec,
                VisionActivation::None,
            )?;
        }
        cmd.commit_and_wait()?;
        eprintln!(
            "conv2d 48x48 C=128 (B=4): {:.2} ms/call",
            t0.elapsed().as_secs_f64() * 100.0
        );

        // 2. Conv2d 3x3 at 24x24, B=4, C=256->256
        let spec2 = Conv2dSpec {
            batch: 4,
            c_in: 256,
            c_out: 256,
            h_in: 24,
            w_in: 24,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (col_len2, gemm_len2) = spec2.scratch_f32_lens()?;
        let col2 = dev.alloc_buffer(col_len2 * 4, Placement::Device)?;
        let gemm2 = dev.alloc_buffer(gemm_len2 * 4, Placement::Device)?;
        let x2 = dev.alloc_buffer(4 * 256 * 24 * 24 * 4, Placement::Device)?;
        let w2 = dev.alloc_buffer(256 * 256 * 9 * 4, Placement::Device)?;
        let y2 = dev.alloc_buffer(4 * 256 * 24 * 24 * 4, Placement::Device)?;
        let t1 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..10 {
            ops.conv2d_nchw_f32(
                &mut cmd,
                x2.view(),
                w2.view(),
                None,
                y2.view(),
                col2.view(),
                gemm2.view(),
                spec2,
                VisionActivation::None,
            )?;
        }
        cmd.commit_and_wait()?;
        eprintln!(
            "conv2d 24x24 C=256 (B=4): {:.2} ms/call",
            t1.elapsed().as_secs_f64() * 100.0
        );

        // 3. Self-attention at 48x48 (q_len=2304, k_len=2304, H=1, D=128, B=4)
        let q = dev.alloc_buffer(4 * 2304 * 128 * 4, Placement::Device)?;
        let k = dev.alloc_buffer(4 * 2304 * 128 * 4, Placement::Device)?;
        let v = dev.alloc_buffer(4 * 2304 * 128 * 4, Placement::Device)?;
        let o = dev.alloc_buffer(4 * 2304 * 128 * 4, Placement::Device)?;
        let t2 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..5 {
            ops.mha_sdpa_f32(
                &mut cmd,
                q.view(),
                k.view(),
                v.view(),
                o.view(),
                4,
                1,
                2304,
                2304,
                128,
                1.0 / 128.0_f32.sqrt(),
            )?;
        }
        cmd.commit_and_wait()?;
        eprintln!(
            "mha_sdpa 48x48 (2304x2304 D=128 B=4): {:.2} ms/call (x5 = {:.1} ms)",
            t2.elapsed().as_secs_f64() * 200.0,
            t2.elapsed().as_secs_f64() * 1000.0
        );

        // 4. Self-attention at 24x24 (576x576 D=256 B=4)
        let q2 = dev.alloc_buffer(4 * 576 * 256 * 4, Placement::Device)?;
        let k2 = dev.alloc_buffer(4 * 576 * 256 * 4, Placement::Device)?;
        let v2 = dev.alloc_buffer(4 * 576 * 256 * 4, Placement::Device)?;
        let o2 = dev.alloc_buffer(4 * 576 * 256 * 4, Placement::Device)?;
        let t3 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..5 {
            ops.mha_sdpa_f32(
                &mut cmd,
                q2.view(),
                k2.view(),
                v2.view(),
                o2.view(),
                4,
                1,
                576,
                576,
                256,
                1.0 / 256.0_f32.sqrt(),
            )?;
        }
        cmd.commit_and_wait()?;
        eprintln!(
            "mha_sdpa 24x24 (576x576 D=256 B=4): {:.2} ms/call (x5 = {:.1} ms)",
            t3.elapsed().as_secs_f64() * 200.0,
            t3.elapsed().as_secs_f64() * 1000.0
        );
        Ok(())
    }

    #[test]
    fn test_should_match_fp32_conv2d_and_linear_with_bf16_weights() -> Result<()> {
        let (dev, ops) = load_ops()?;

        let f32_to_bf16_bytes = |xs: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(xs.len() * 2);
            for &v in xs {
                let bits = half::bf16::from_f32(v).to_bits();
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };

        // 1. Conv2d 3x3 parity + speed check at realistic UNet dimensions (B=8, Cin=128, Cout=256,
        //    48x48)
        let spec = Conv2dSpec {
            batch: 8,
            c_in: 128,
            c_out: 256,
            h_in: 48,
            w_in: 48,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (h_out, w_out) = spec.output_hw()?;
        let (col_elems, gemm_elems) = spec.scratch_f32_lens()?;
        let x_len = spec.batch * spec.c_in * spec.h_in * spec.w_in;
        let w_len = spec.c_out * spec.c_in * spec.kh * spec.kw;
        let y_len = spec.batch * spec.c_out * h_out * w_out;

        let x_host = pseudo_f32(x_len, 101, 0.5);
        let w_host = pseudo_f32(w_len, 202, 0.08);
        let b_host = pseudo_f32(spec.c_out, 303, 0.1);

        let x_buf = upload_f32(&dev, &x_host)?;
        let w_f32_buf = upload_f32(&dev, &w_host)?;
        let b_f32_buf = upload_f32(&dev, &b_host)?;
        let w_bf16_buf = dev.device_buffer_from_slice(&f32_to_bf16_bytes(&w_host))?;
        let b_bf16_buf = dev.device_buffer_from_slice(&f32_to_bf16_bytes(&b_host))?;

        let col_f32 = dev.alloc_buffer(col_elems * 4, Placement::Device)?;
        let gemm_f32 = dev.alloc_buffer(gemm_elems * 4, Placement::Device)?;
        let y_f32_buf = dev.alloc_buffer(y_len * 4, Placement::Host)?;

        let col_bf16 = dev.alloc_buffer(col_elems * 2, Placement::Device)?;
        let gemm_bf16 = dev.alloc_buffer(gemm_elems * 2, Placement::Device)?;
        let y_bf16_buf = dev.alloc_buffer(y_len * 4, Placement::Host)?;

        // Warmup + FP32 reference
        let mut cmd = dev.begin_batch()?;
        ops.conv2d_nchw_f32(
            &mut cmd,
            x_buf.view(),
            w_f32_buf.view(),
            Some(b_f32_buf.view()),
            y_f32_buf.view(),
            col_f32.view(),
            gemm_f32.view(),
            spec,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;

        let mut cmd = dev.begin_batch()?;
        ops.conv2d_nchw_bf16_w(
            &mut cmd,
            x_buf.view(),
            w_bf16_buf.view(),
            Some(b_bf16_buf.view()),
            y_bf16_buf.view(),
            col_bf16.view(),
            gemm_bf16.view(),
            spec,
            VisionActivation::Silu,
        )?;
        cmd.commit_and_wait()?;

        let y_ref = download_f32(&y_f32_buf, y_len)?;
        let y_got = download_f32(&y_bf16_buf, y_len)?;
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&a, &b) in y_ref.iter().zip(y_got.iter()) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.9995, "BF16 conv2d cosine too low: {cos:.6}");

        // Timing comparison (10 iterations)
        let t_f32 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..10 {
            ops.conv2d_nchw_f32(
                &mut cmd,
                x_buf.view(),
                w_f32_buf.view(),
                Some(b_f32_buf.view()),
                y_f32_buf.view(),
                col_f32.view(),
                gemm_f32.view(),
                spec,
                VisionActivation::Silu,
            )?;
        }
        cmd.commit_and_wait()?;
        let ms_f32 = t_f32.elapsed().as_secs_f64() * 100.0;

        let t_bf16 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..10 {
            ops.conv2d_nchw_bf16_w(
                &mut cmd,
                x_buf.view(),
                w_bf16_buf.view(),
                Some(b_bf16_buf.view()),
                y_bf16_buf.view(),
                col_bf16.view(),
                gemm_bf16.view(),
                spec,
                VisionActivation::Silu,
            )?;
        }
        cmd.commit_and_wait()?;
        let ms_bf16 = t_bf16.elapsed().as_secs_f64() * 100.0;
        eprintln!(
            "conv2d_nchw 3x3 (B=8, 128->256, 48x48, has_bf16_nax={}): FP32={ms_f32:.2} ms vs \
             BF16={ms_bf16:.2} ms ({:.2}x speedup, cos={cos:.6})",
            ops.has_bf16_gemm_nax(),
            ms_f32 / ms_bf16.max(1e-6),
        );

        // 2. Linear FP32-in/out with BF16 weights parity
        let (m, k, n) = (128, 256, 256);
        let lx = pseudo_f32(m * k, 404, 0.5);
        let lw = pseudo_f32(n * k, 505, 0.1);
        let lb = pseudo_f32(n, 606, 0.1);
        let lx_buf = upload_f32(&dev, &lx)?;
        let lw_f32 = upload_f32(&dev, &lw)?;
        let lb_f32 = upload_f32(&dev, &lb)?;
        let lw_bf16 = dev.device_buffer_from_slice(&f32_to_bf16_bytes(&lw))?;
        let lb_bf16 = dev.device_buffer_from_slice(&f32_to_bf16_bytes(&lb))?;
        let ly_ref_buf = dev.alloc_buffer(m * n * 4, Placement::Host)?;
        let ly_bf16_out = dev.alloc_buffer(m * n * 4, Placement::Host)?;
        let lx_scr = dev.alloc_buffer(m * k * 2, Placement::Device)?;
        let ly_scr = dev.alloc_buffer(m * n * 2, Placement::Device)?;
        let mut cmd = dev.begin_batch()?;
        ops.linear_f32(
            &mut cmd,
            lx_buf.view(),
            lw_f32.view(),
            Some(lb_f32.view()),
            ly_ref_buf.view(),
            m,
            k,
            n,
        )?;
        ops.linear_f32_bf16_w(
            &mut cmd,
            lx_buf.view(),
            lw_bf16.view(),
            Some(lb_bf16.view()),
            ly_bf16_out.view(),
            lx_scr.view(),
            ly_scr.view(),
            m,
            k,
            n,
        )?;
        cmd.commit_and_wait()?;
        let ly_ref = download_f32(&ly_ref_buf, m * n)?;
        let ly_got = download_f32(&ly_bf16_out, m * n)?;
        let mut ldot = 0.0_f64;
        let mut lna = 0.0_f64;
        let mut lnb = 0.0_f64;
        for (&a, &b) in ly_ref.iter().zip(ly_got.iter()) {
            ldot += f64::from(a) * f64::from(b);
            lna += f64::from(a) * f64::from(a);
            lnb += f64::from(b) * f64::from(b);
        }
        let lcos = ldot / (lna.sqrt() * lnb.sqrt());
        assert!(lcos > 0.9995, "BF16 linear cosine too low: {lcos:.6}");

        // 3. DeformConv2d 3x3 FP32-in/out with BF16 weights parity
        let (db, dcin, dcout, dh, dw) = (2, 32, 64, 16, 16);
        let dx = pseudo_f32(db * dcin * dh * dw, 707, 0.5);
        let doff = pseudo_f32(db * 18 * dh * dw, 808, 0.8);
        let dw_h = pseudo_f32(dcout * dcin * 9, 909, 0.1);
        let db_h = pseudo_f32(dcout, 1010, 0.1);
        let dx_buf = upload_f32(&dev, &dx)?;
        let doff_buf = upload_f32(&dev, &doff)?;
        let dw_f32 = upload_f32(&dev, &dw_h)?;
        let db_f32 = upload_f32(&dev, &db_h)?;
        let dw_bf16 = dev.device_buffer_from_slice(&f32_to_bf16_bytes(&dw_h))?;
        let db_bf16 = dev.device_buffer_from_slice(&f32_to_bf16_bytes(&db_h))?;
        let dcol_f32 = dev.alloc_buffer(db * dh * dw * dcin * 9 * 4, Placement::Device)?;
        let dgemm_f32 = dev.alloc_buffer(db * dh * dw * dcout * 4, Placement::Device)?;
        let dcol_bf16 = dev.alloc_buffer(db * dh * dw * dcin * 9 * 2, Placement::Device)?;
        let dgemm_bf16 = dev.alloc_buffer(db * dh * dw * dcout * 2, Placement::Device)?;
        let dy_ref_buf = dev.alloc_buffer(db * dcout * dh * dw * 4, Placement::Host)?;
        let dy_got_buf = dev.alloc_buffer(db * dcout * dh * dw * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        ops.deform_conv2d_3x3_nchw_f32(
            &mut cmd,
            dx_buf.view(),
            doff_buf.view(),
            dw_f32.view(),
            Some(db_f32.view()),
            dy_ref_buf.view(),
            dcol_f32.view(),
            dgemm_f32.view(),
            db,
            dcin,
            dcout,
            dh,
            dw,
        )?;
        ops.deform_conv2d_3x3_nchw_bf16_w(
            &mut cmd,
            dx_buf.view(),
            doff_buf.view(),
            dw_bf16.view(),
            Some(db_bf16.view()),
            dy_got_buf.view(),
            dcol_bf16.view(),
            dgemm_bf16.view(),
            db,
            dcin,
            dcout,
            dh,
            dw,
            VisionActivation::None,
        )?;
        cmd.commit_and_wait()?;
        let dy_ref = download_f32(&dy_ref_buf, db * dcout * dh * dw)?;
        let dy_got = download_f32(&dy_got_buf, db * dcout * dh * dw)?;
        let (mut ddot, mut dna, mut dnb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&a, &b) in dy_ref.iter().zip(dy_got.iter()) {
            ddot += f64::from(a) * f64::from(b);
            dna += f64::from(a) * f64::from(a);
            dnb += f64::from(b) * f64::from(b);
        }
        let dcos = ddot / (dna.sqrt() * dnb.sqrt());
        assert!(
            dcos > 0.9995,
            "BF16 deform_conv2d cosine too low: {dcos:.6}"
        );
        Ok(())
    }
}
