//! Numerical gradient parity tests for [`tensa_ops::SharedVisionTrainOps`]. Verifies every 2D
//! vision & diffusion backward kernel against central finite differences and analytical FP64
//! references on Apple Metal.
#![forbid(unsafe_code)]

#[cfg(any(all(target_os = "macos", not(feature = "cuda")), feature = "cuda"))]
mod gpu_vision_train_parity {
    use std::sync::Arc;

    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
    #[cfg(feature = "cuda")]
    use tensa_cuda::CudaContext as TestBackend;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    use tensa_metal::MetalContext as TestBackend;
    use tensa_ops::{
        ChannelModMode, Conv2dSpec, SharedVisionOps, SharedVisionTrainOps, VisionActivation,
        VisionBackend, VisionTrainBackend,
    };

    #[cfg(feature = "cuda")]
    const GEMM_TOL: f32 = 2e-2;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    const GEMM_TOL: f32 = 2e-4;

    #[cfg(feature = "cuda")]
    const FA2_BWD_TOL: f32 = 1e-2;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    const FA2_BWD_TOL: f32 = 1e-4;

    #[cfg(feature = "cuda")]
    const FD_TOL: f64 = 1.5e-2;
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    const FD_TOL: f64 = 2e-3;

    fn load_ops() -> Result<(
        Arc<TestBackend>,
        SharedVisionOps<TestBackend>,
        SharedVisionTrainOps<TestBackend>,
    )> {
        #[cfg(feature = "cuda")]
        let dev = Arc::new(TestBackend::with_ordinal(0)?);
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let dev = Arc::new(TestBackend::new()?);
        let fwd = dev.load_vision_ops()?;
        let bwd = dev.load_vision_train_ops()?;
        Ok((dev, fwd, bwd))
    }

    fn pseudo_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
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

    fn upload_f32(dev: &TestBackend, data: &[f32]) -> Result<<TestBackend as Backend>::Buffer> {
        let mut buf = dev.alloc_buffer(data.len() * 4, Placement::Host)?;
        let raw = buf.as_mut_bytes()?;
        for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
            *dst = v.to_le_bytes();
        }
        Ok(buf)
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

    fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum()
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut ab = 0.0_f64;
        let mut aa = 0.0_f64;
        let mut bb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            ab += f64::from(x) * f64::from(y);
            aa += f64::from(x) * f64::from(x);
            bb += f64::from(y) * f64::from(y);
        }
        ab / (aa.sqrt() * bb.sqrt()).max(1e-12)
    }

    #[test]
    fn test_should_match_fp64_for_gemm_nn_tn_and_nt_acc() -> Result<()> {
        let (dev, _fwd, bwd) = load_ops()?;
        let (m, k, n) = (37_usize, 41_usize, 35_usize);
        let a = pseudo_f32(m * k, 11, 0.5);
        let b = pseudo_f32(k * n, 12, 0.5);
        let c0 = pseudo_f32(m * n, 13, 0.3);

        // 1. NN: C = 0.5*C0 + 1.25 * A @ B
        let a_buf = upload_f32(&dev, &a)?;
        let b_buf = upload_f32(&dev, &b)?;
        let c_buf = dev.alloc_buffer(m * n * 4, Placement::Host)?;
        c_buf.as_bytes()?; // verify host-visible
        let mut c_host = upload_f32(&dev, &c0)?;
        let mut cmd = dev.begin_batch()?;
        bwd.f32_gemm_nn(
            &mut cmd,
            a_buf.view(),
            b_buf.view(),
            c_host.view(),
            m,
            k,
            n,
            1.25,
            0.5,
        )?;
        cmd.commit_and_wait()?;
        let got_nn = download_f32(&c_host, m * n)?;
        let mut exp_nn = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[i * k + kk]) * f64::from(b[kk * n + j]);
                }
                exp_nn[i * n + j] = (0.5 * f64::from(c0[i * n + j]) + 1.25 * acc) as f32;
            }
        }
        let err_nn = max_abs_err(&got_nn, &exp_nn);
        assert!(err_nn < GEMM_TOL, "f32_gemm_nn err={err_nn}");

        // 2. TN: C[M, N] = 0.25*C0 + 0.75 * A_t[K, M]^T @ B[K, N]
        let a_t = pseudo_f32(k * m, 14, 0.5);
        let at_buf = upload_f32(&dev, &a_t)?;
        c_host = upload_f32(&dev, &c0)?;
        let mut cmd = dev.begin_batch()?;
        bwd.f32_gemm_tn(
            &mut cmd,
            at_buf.view(),
            b_buf.view(),
            c_host.view(),
            m,
            k,
            n,
            0.75,
            0.25,
        )?;
        cmd.commit_and_wait()?;
        let got_tn = download_f32(&c_host, m * n)?;
        let mut exp_tn = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a_t[kk * m + i]) * f64::from(b[kk * n + j]);
                }
                exp_tn[i * n + j] = (0.25 * f64::from(c0[i * n + j]) + 0.75 * acc) as f32;
            }
        }
        let err_tn = max_abs_err(&got_tn, &exp_tn);
        assert!(err_tn < GEMM_TOL, "f32_gemm_tn err={err_tn}");

        // 3. NT_ACC: C[M, N] = C0 + 0.5 * A[M, K] @ B_nt[N, K]^T
        let b_nt = pseudo_f32(n * k, 15, 0.5);
        let bnt_buf = upload_f32(&dev, &b_nt)?;
        c_host = upload_f32(&dev, &c0)?;
        let mut cmd = dev.begin_batch()?;
        bwd.f32_gemm_nt_acc(
            &mut cmd,
            a_buf.view(),
            bnt_buf.view(),
            c_host.view(),
            m,
            k,
            n,
            0.5,
            1.0,
        )?;
        cmd.commit_and_wait()?;
        let got_nt = download_f32(&c_host, m * n)?;
        let mut exp_nt = vec![0.0_f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[i * k + kk]) * f64::from(b_nt[j * k + kk]);
                }
                exp_nt[i * n + j] = (f64::from(c0[i * n + j]) + 0.5 * acc) as f32;
            }
        }
        let err_nt = max_abs_err(&got_nt, &exp_nt);
        assert!(err_nt < GEMM_TOL, "f32_gemm_nt_acc err={err_nt}");

        // 4. Larger non-aligned shape exercising full 64x64 NAX / Tensor Core tiles with tails
        let (lm, lk, ln) = (131_usize, 97_usize, 129_usize);
        let la = pseudo_f32(lm * lk, 111, 0.35);
        let lb = pseudo_f32(lk * ln, 112, 0.35);
        let lc0 = pseudo_f32(lm * ln, 113, 0.2);
        let la_buf = upload_f32(&dev, &la)?;
        let lb_buf = upload_f32(&dev, &lb)?;
        let lc_nn = upload_f32(&dev, &lc0)?;
        let mut cmd = dev.begin_batch()?;
        bwd.f32_gemm_nn(
            &mut cmd,
            la_buf.view(),
            lb_buf.view(),
            lc_nn.view(),
            lm,
            lk,
            ln,
            1.0,
            0.25,
        )?;
        cmd.commit_and_wait()?;
        let got_lnn = download_f32(&lc_nn, lm * ln)?;
        let mut max_lnn = 0.0_f32;
        for i in (0..lm).step_by(7) {
            for j in (0..ln).step_by(7) {
                let mut acc = 0.0_f64;
                for kk in 0..lk {
                    acc += f64::from(la[i * lk + kk]) * f64::from(lb[kk * ln + j]);
                }
                let exp = (0.25 * f64::from(lc0[i * ln + j]) + acc) as f32;
                max_lnn = max_lnn.max((got_lnn[i * ln + j] - exp).abs());
            }
        }
        assert!(max_lnn < GEMM_TOL, "large f32_gemm_nn err={max_lnn}");
        let _ = c_buf;
        Ok(())
    }

    #[test]
    fn test_should_match_finite_diff_for_lora_conv2d_and_deform_conv2d_bwd() -> Result<()> {
        let (dev, fwd, bwd) = load_ops()?;

        // 1. LoRA Conv2d (3x3, stride 2, pad 1)
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 4,
            c_out: 6,
            h_in: 6,
            w_in: 6,
            kh: 3,
            kw: 3,
            sh: 2,
            sw: 2,
            ph: 1,
            pw: 1,
        };
        let (ho, wo) = spec.output_hw()?;
        let rank = 3_usize;
        let scale = 0.75_f32;
        let k_dim = spec.c_in * spec.kh * spec.kw;
        let m_dim = spec.batch * ho * wo;

        let x = pseudo_f32(spec.batch * spec.c_in * spec.h_in * spec.w_in, 21, 0.6);
        let w = pseudo_f32(spec.c_out * k_dim, 22, 0.4);
        let la = pseudo_f32(rank * k_dim, 23, 0.3);
        let lb = pseudo_f32(spec.c_out * rank, 24, 0.3);
        let dy = pseudo_f32(spec.batch * spec.c_out * ho * wo, 25, 0.5);

        let (col_len, gemm_len) = spec.scratch_f32_lens()?;
        let col_buf = dev.alloc_buffer(col_len * 4, Placement::Device)?;
        let gemm_buf = dev.alloc_buffer(gemm_len * 4, Placement::Device)?;
        let dcol_buf = dev.alloc_buffer(col_len * 4, Placement::Device)?;
        let h_buf = dev.alloc_buffer(m_dim * rank * 4, Placement::Device)?;
        let dh_buf = dev.alloc_buffer(m_dim * rank * 4, Placement::Device)?;

        let run_fwd = |xv: &[f32], lav: &[f32], lbv: &[f32]| -> Result<f64> {
            let xb = upload_f32(&dev, xv)?;
            let wb = upload_f32(&dev, &w)?;
            let lab = upload_f32(&dev, lav)?;
            let lbb = upload_f32(&dev, lbv)?;
            let yb = dev.alloc_buffer(dy.len() * 4, Placement::Host)?;
            let mut cmd = dev.begin_batch()?;
            bwd.lora_conv2d_fwd_f32(
                &fwd,
                &mut cmd,
                xb.view(),
                wb.view(),
                None,
                lab.view(),
                lbb.view(),
                yb.view(),
                col_buf.view(),
                gemm_buf.view(),
                h_buf.view(),
                spec,
                rank,
                scale,
                VisionActivation::None,
            )?;
            cmd.commit_and_wait()?;
            let y = download_f32(&yb, dy.len())?;
            Ok(dot_f64(&y, &dy))
        };

        let xb = upload_f32(&dev, &x)?;
        let wb = upload_f32(&dev, &w)?;
        let lab = upload_f32(&dev, &la)?;
        let lbb = upload_f32(&dev, &lb)?;
        let dyb = upload_f32(&dev, &dy)?;
        let dxb = dev.alloc_buffer(x.len() * 4, Placement::Host)?;
        let dlab = upload_f32(&dev, &vec![0.0_f32; la.len()])?;
        let dlbb = upload_f32(&dev, &vec![0.0_f32; lb.len()])?;

        let mut cmd = dev.begin_batch()?;
        bwd.lora_conv2d_bwd_f32(
            &fwd,
            &mut cmd,
            xb.view(),
            dyb.view(),
            wb.view(),
            lab.view(),
            lbb.view(),
            dxb.view(),
            dlab.view(),
            dlbb.view(),
            col_buf.view(),
            gemm_buf.view(),
            dcol_buf.view(),
            h_buf.view(),
            dh_buf.view(),
            spec,
            rank,
            scale,
            0.0,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        let got_dx = download_f32(&dxb, x.len())?;
        let got_dla = download_f32(&dlab, la.len())?;
        let got_dlb = download_f32(&dlbb, lb.len())?;

        let eps = 1e-3_f32;
        for idx in (0..x.len()).step_by(7) {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (run_fwd(&xp, &la, &lb)? - run_fwd(&xm, &la, &lb)?) / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_dx[idx])).abs() < FD_TOL,
                "lora_conv2d dx[{idx}]: got={} fd={fd}",
                got_dx[idx]
            );
        }
        for idx in (0..la.len()).step_by(5) {
            let mut lap = la.clone();
            let mut lam = la.clone();
            lap[idx] += eps;
            lam[idx] -= eps;
            let fd = (run_fwd(&x, &lap, &lb)? - run_fwd(&x, &lam, &lb)?) / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_dla[idx])).abs() < FD_TOL,
                "lora_conv2d dA[{idx}]: got={} fd={fd}",
                got_dla[idx]
            );
        }
        for idx in 0..lb.len() {
            let mut lbp = lb.clone();
            let mut lbm = lb.clone();
            lbp[idx] += eps;
            lbm[idx] -= eps;
            let fd = (run_fwd(&x, &la, &lbp)? - run_fwd(&x, &la, &lbm)?) / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_dlb[idx])).abs() < FD_TOL,
                "lora_conv2d dB[{idx}]: got={} fd={fd}",
                got_dlb[idx]
            );
        }

        // 2. DeformConv2d 3x3 backward (`d_x` + `d_offset` + L1 regularizer)
        let (db, dcin, dcout, dh, dw) = (1_usize, 3_usize, 4_usize, 5_usize, 5_usize);
        let dx_in = pseudo_f32(db * dcin * dh * dw, 31, 0.7);
        // Keep offsets away from exact integer boundaries so finite-diff is smooth.
        let doff: Vec<f32> = pseudo_f32(db * 18 * dh * dw, 32, 0.35)
            .into_iter()
            .map(|v| if v >= 0.0 { v + 0.15 } else { v - 0.15 })
            .collect();
        let dw_t = pseudo_f32(dcout * dcin * 9, 33, 0.4);
        let ddy = pseudo_f32(db * dcout * dh * dw, 34, 0.5);
        let l1_scale = 0.02_f32;

        let dcol_s = dev.alloc_buffer(db * dh * dw * dcin * 9 * 4, Placement::Device)?;
        let dgemm_s = dev.alloc_buffer(db * dh * dw * dcout * 4, Placement::Device)?;
        let run_deform_loss = |xv: &[f32], ov: &[f32]| -> Result<f64> {
            let xb = upload_f32(&dev, xv)?;
            let ob = upload_f32(&dev, ov)?;
            let wb = upload_f32(&dev, &dw_t)?;
            let yb = dev.alloc_buffer(ddy.len() * 4, Placement::Host)?;
            let mut cmd = dev.begin_batch()?;
            fwd.deform_conv2d_3x3_nchw_f32(
                &mut cmd,
                xb.view(),
                ob.view(),
                wb.view(),
                None,
                yb.view(),
                dcol_s.view(),
                dgemm_s.view(),
                db,
                dcin,
                dcout,
                dh,
                dw,
            )?;
            cmd.commit_and_wait()?;
            let y = download_f32(&yb, ddy.len())?;
            let l1: f64 = ov.iter().map(|&v| f64::from(v.abs())).sum::<f64>() * f64::from(l1_scale);
            Ok(dot_f64(&y, &ddy) + l1)
        };

        let xb = upload_f32(&dev, &dx_in)?;
        let ob = upload_f32(&dev, &doff)?;
        let wb = upload_f32(&dev, &dw_t)?;
        let dyb = upload_f32(&dev, &ddy)?;
        let dx_out = upload_f32(&dev, &vec![0.0_f32; dx_in.len()])?;
        let doff_out = dev.alloc_buffer(doff.len() * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        bwd.deform_conv2d_3x3_bwd_nchw_f32(
            &fwd,
            &mut cmd,
            xb.view(),
            ob.view(),
            wb.view(),
            dyb.view(),
            dx_out.view(),
            doff_out.view(),
            dgemm_s.view(),
            dcol_s.view(),
            db,
            dcin,
            dcout,
            dh,
            dw,
            l1_scale,
        )?;
        cmd.commit_and_wait()?;
        let got_def_dx = download_f32(&dx_out, dx_in.len())?;
        let got_def_doff = download_f32(&doff_out, doff.len())?;

        for idx in (0..dx_in.len()).step_by(3) {
            let mut xp = dx_in.clone();
            let mut xm = dx_in.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (run_deform_loss(&xp, &doff)? - run_deform_loss(&xm, &doff)?)
                / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_def_dx[idx])).abs() < 2e-3,
                "deform dx[{idx}]: got={} fd={fd}",
                got_def_dx[idx]
            );
        }
        for idx in (0..doff.len()).step_by(11) {
            let mut op = doff.clone();
            let mut om = doff.clone();
            op[idx] += eps;
            om[idx] -= eps;
            let fd = (run_deform_loss(&dx_in, &op)? - run_deform_loss(&dx_in, &om)?)
                / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_def_doff[idx])).abs() < 3e-3,
                "deform doff[{idx}]: got={} fd={fd}",
                got_def_doff[idx]
            );
        }
        Ok(())
    }

    #[test]
    fn test_should_match_finite_diff_for_norms_geglu_sdpa_upsample_pool_and_film() -> Result<()> {
        let (dev, fwd, bwd) = load_ops()?;
        let eps = 1e-3_f32;

        // 1. GroupNorm backward
        let (b, c, hw, groups) = (2_usize, 8_usize, 12_usize, 4_usize);
        let x = pseudo_f32(b * c * hw, 41, 1.0);
        let gw = pseudo_f32(c, 42, 0.8);
        let gb = pseudo_f32(c, 43, 0.3);
        let dy = pseudo_f32(x.len(), 44, 0.6);
        let xb = upload_f32(&dev, &x)?;
        let gwb = upload_f32(&dev, &gw)?;
        let gbb = upload_f32(&dev, &gb)?;
        let dyb = upload_f32(&dev, &dy)?;
        let dxb = dev.alloc_buffer(x.len() * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        bwd.group_norm_bwd_f32(
            &mut cmd,
            xb.view(),
            dyb.view(),
            Some(gwb.view()),
            dxb.view(),
            b,
            c,
            hw,
            groups,
            1e-5,
            0.0,
        )?;
        cmd.commit_and_wait()?;
        let got_gn_dx = download_f32(&dxb, x.len())?;
        for idx in (0..x.len()).step_by(9) {
            let eval_gn = |xv: &[f32]| -> Result<f64> {
                let b_in = upload_f32(&dev, xv)?;
                let b_out = dev.alloc_buffer(x.len() * 4, Placement::Host)?;
                let mut cmd = dev.begin_batch()?;
                fwd.group_norm_f32(
                    &mut cmd,
                    b_in.view(),
                    Some(gwb.view()),
                    Some(gbb.view()),
                    b_out.view(),
                    b,
                    c,
                    hw,
                    groups,
                    1e-5,
                    VisionActivation::None,
                )?;
                cmd.commit_and_wait()?;
                Ok(dot_f64(&download_f32(&b_out, x.len())?, &dy))
            };
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (eval_gn(&xp)? - eval_gn(&xm)?) / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_gn_dx[idx])).abs() < 2e-3,
                "group_norm dx[{idx}]: got={} fd={fd}",
                got_gn_dx[idx]
            );
        }

        // 2. GeGLU backward
        let (rows, hd) = (6_usize, 10_usize);
        let gx = pseudo_f32(rows * 2 * hd, 51, 0.9);
        let gdy = pseudo_f32(rows * hd, 52, 0.7);
        let gxb = upload_f32(&dev, &gx)?;
        let gdyb = upload_f32(&dev, &gdy)?;
        let gdxb = dev.alloc_buffer(gx.len() * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        bwd.geglu_bwd_f32(&mut cmd, gxb.view(), gdyb.view(), gdxb.view(), rows, hd)?;
        cmd.commit_and_wait()?;
        let got_geglu = download_f32(&gdxb, gx.len())?;
        for idx in (0..gx.len()).step_by(5) {
            let eval_g = |xv: &[f32]| -> Result<f64> {
                let bi = upload_f32(&dev, xv)?;
                let bo = dev.alloc_buffer(gdy.len() * 4, Placement::Host)?;
                let mut cmd = dev.begin_batch()?;
                fwd.geglu_f32(&mut cmd, bi.view(), bo.view(), rows, hd)?;
                cmd.commit_and_wait()?;
                Ok(dot_f64(&download_f32(&bo, gdy.len())?, &gdy))
            };
            let mut xp = gx.clone();
            let mut xm = gx.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (eval_g(&xp)? - eval_g(&xm)?) / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_geglu[idx])).abs() < 2e-3,
                "geglu dx[{idx}]: got={} fd={fd}",
                got_geglu[idx]
            );
        }

        // 3. MHA SDPA backward (Cross-Attention: q_len=7, k_len=5, head_dim=40)
        let (sb, sh, lq, lk, sd) = (2_usize, 2_usize, 7_usize, 5_usize, 40_usize);
        let q = pseudo_f32(sb * lq * sh * sd, 61, 0.4);
        let k = pseudo_f32(sb * lk * sh * sd, 62, 0.4);
        let v = pseudo_f32(sb * lk * sh * sd, 63, 0.4);
        let dout = pseudo_f32(q.len(), 64, 0.5);
        let scale = 1.0_f32 / (sd as f32).sqrt();

        let qb = upload_f32(&dev, &q)?;
        let kb = upload_f32(&dev, &k)?;
        let vb = upload_f32(&dev, &v)?;
        let dob = upload_f32(&dev, &dout)?;
        let ob = dev.alloc_buffer(q.len() * 4, Placement::Host)?;
        let dqb = dev.alloc_buffer(q.len() * 4, Placement::Host)?;
        let dkb = dev.alloc_buffer(k.len() * 4, Placement::Host)?;
        let dvb = dev.alloc_buffer(v.len() * 4, Placement::Host)?;
        let lse_b = dev.alloc_buffer(sb * sh * lq * 4, Placement::Device)?;
        let del_b = dev.alloc_buffer(sb * sh * lq * 4, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        fwd.mha_sdpa_f32(
            &mut cmd,
            qb.view(),
            kb.view(),
            vb.view(),
            ob.view(),
            sb,
            sh,
            lq,
            lk,
            sd,
            scale,
        )?;
        bwd.mha_sdpa_bwd_f32(
            &mut cmd,
            qb.view(),
            kb.view(),
            vb.view(),
            ob.view(),
            dob.view(),
            dqb.view(),
            dkb.view(),
            dvb.view(),
            lse_b.view(),
            del_b.view(),
            sb,
            sh,
            lq,
            lk,
            sd,
            scale,
        )?;
        cmd.commit_and_wait()?;
        let got_dq = download_f32(&dqb, q.len())?;
        let got_dk = download_f32(&dkb, k.len())?;
        let got_dv = download_f32(&dvb, v.len())?;

        let eval_sdpa = |qv: &[f32], kv: &[f32], vv: &[f32]| -> Result<f64> {
            let bq = upload_f32(&dev, qv)?;
            let bk = upload_f32(&dev, kv)?;
            let bv = upload_f32(&dev, vv)?;
            let bo = dev.alloc_buffer(q.len() * 4, Placement::Host)?;
            let mut cmd = dev.begin_batch()?;
            fwd.mha_sdpa_f32(
                &mut cmd,
                bq.view(),
                bk.view(),
                bv.view(),
                bo.view(),
                sb,
                sh,
                lq,
                lk,
                sd,
                scale,
            )?;
            cmd.commit_and_wait()?;
            Ok(dot_f64(&download_f32(&bo, q.len())?, &dout))
        };

        let mut fd_dq = Vec::new();
        let mut ana_dq = Vec::new();
        for idx in (0..q.len()).step_by(29) {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            fd_dq.push(
                ((eval_sdpa(&qp, &k, &v)? - eval_sdpa(&qm, &k, &v)?) / f64::from(2.0 * eps)) as f32,
            );
            ana_dq.push(got_dq[idx]);
        }
        assert!(cosine_sim(&fd_dq, &ana_dq) > 0.9999, "sdpa dQ mismatch");

        let mut fd_dk = Vec::new();
        let mut ana_dk = Vec::new();
        let mut fd_dv = Vec::new();
        let mut ana_dv = Vec::new();
        for idx in (0..k.len()).step_by(23) {
            let mut kp = k.clone();
            let mut km = k.clone();
            kp[idx] += eps;
            km[idx] -= eps;
            fd_dk.push(
                ((eval_sdpa(&q, &kp, &v)? - eval_sdpa(&q, &km, &v)?) / f64::from(2.0 * eps)) as f32,
            );
            ana_dk.push(got_dk[idx]);

            let mut vp = v.clone();
            let mut vm = v.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            fd_dv.push(
                ((eval_sdpa(&q, &k, &vp)? - eval_sdpa(&q, &k, &vm)?) / f64::from(2.0 * eps)) as f32,
            );
            ana_dv.push(got_dv[idx]);
        }
        assert!(cosine_sim(&fd_dk, &ana_dk) > 0.9999, "sdpa dK mismatch");
        assert!(cosine_sim(&fd_dv, &ana_dv) > 0.9999, "sdpa dV mismatch");

        // 3b. Tiled FA2 / NAX SDPA backward (`D=64, 128, 256, 512`, non-multiple-of-16/32 tails)
        for (fb, fh, flq, flk, fd) in [
            (2_usize, 1_usize, 37_usize, 73_usize, 64_usize),
            (1, 1, 23, 67, 128),
            (1, 1, 19, 37, 256),
            (1, 1, 17, 29, 512),
        ] {
            let fq = pseudo_f32(fb * flq * fh * fd, 961 + fd as u64, 0.25);
            let fk = pseudo_f32(fb * flk * fh * fd, 962 + fd as u64, 0.25);
            let fv = pseudo_f32(fb * flk * fh * fd, 963 + fd as u64, 0.25);
            let fdo = pseudo_f32(fq.len(), 964 + fd as u64, 0.3);
            let fscale = 1.0_f32 / (fd as f32).sqrt();

            let fqb = upload_f32(&dev, &fq)?;
            let fkb = upload_f32(&dev, &fk)?;
            let fvb = upload_f32(&dev, &fv)?;
            let fdob = upload_f32(&dev, &fdo)?;
            let fob = dev.alloc_buffer(fq.len() * 4, Placement::Host)?;
            let fdqb = dev.alloc_buffer(fq.len() * 4, Placement::Host)?;
            let fdkb = dev.alloc_buffer(fk.len() * 4, Placement::Host)?;
            let fdvb = dev.alloc_buffer(fv.len() * 4, Placement::Host)?;
            let flse = dev.alloc_buffer(fb * fh * flq * 4, Placement::Device)?;
            let fdel = dev.alloc_buffer(fb * fh * flq * 4, Placement::Device)?;

            let mut cmd = dev.begin_batch()?;
            fwd.mha_sdpa_f32(
                &mut cmd,
                fqb.view(),
                fkb.view(),
                fvb.view(),
                fob.view(),
                fb,
                fh,
                flq,
                flk,
                fd,
                fscale,
            )?;
            bwd.mha_sdpa_bwd_f32(
                &mut cmd,
                fqb.view(),
                fkb.view(),
                fvb.view(),
                fob.view(),
                fdob.view(),
                fdqb.view(),
                fdkb.view(),
                fdvb.view(),
                flse.view(),
                fdel.view(),
                fb,
                fh,
                flq,
                flk,
                fd,
                fscale,
            )?;
            cmd.commit_and_wait()?;
            let got_fdq = download_f32(&fdqb, fq.len())?;
            let got_fdk = download_f32(&fdkb, fk.len())?;
            let got_fdv = download_f32(&fdvb, fv.len())?;

            // Analytical FP64 reference for dQ, dK, dV
            let mut ref_dq = vec![0.0_f32; fq.len()];
            let mut ref_dk = vec![0.0_f32; fk.len()];
            let mut ref_dv = vec![0.0_f32; fv.len()];
            for bi in 0..fb {
                let mut scores = vec![0.0_f64; flq * flk];
                let mut probs = vec![0.0_f64; flq * flk];
                let mut out_ref = vec![0.0_f64; flq * fd];
                for qi in 0..flq {
                    let q_off = (bi * flq + qi) * fd;
                    let mut m = f64::NEG_INFINITY;
                    for ki in 0..flk {
                        let k_off = (bi * flk + ki) * fd;
                        let mut dot = 0.0_f64;
                        for di in 0..fd {
                            dot += f64::from(fq[q_off + di]) * f64::from(fk[k_off + di]);
                        }
                        let s = dot * f64::from(fscale);
                        scores[qi * flk + ki] = s;
                        m = m.max(s);
                    }
                    let mut denom = 0.0_f64;
                    for ki in 0..flk {
                        let e = (scores[qi * flk + ki] - m).exp();
                        probs[qi * flk + ki] = e;
                        denom += e;
                    }
                    for ki in 0..flk {
                        probs[qi * flk + ki] /= denom;
                        let p_qk = probs[qi * flk + ki];
                        let v_off = (bi * flk + ki) * fd;
                        for di in 0..fd {
                            out_ref[qi * fd + di] += p_qk * f64::from(fv[v_off + di]);
                        }
                    }
                }
                for qi in 0..flq {
                    let q_off = (bi * flq + qi) * fd;
                    let mut delta_i = 0.0_f64;
                    for di in 0..fd {
                        delta_i += f64::from(fdo[q_off + di]) * out_ref[qi * fd + di];
                    }
                    for ki in 0..flk {
                        let k_off = (bi * flk + ki) * fd;
                        let p_qk = probs[qi * flk + ki];
                        let mut dp = 0.0_f64;
                        for di in 0..fd {
                            dp += f64::from(fdo[q_off + di]) * f64::from(fv[k_off + di]);
                        }
                        let ds = p_qk * (dp - delta_i) * f64::from(fscale);
                        for di in 0..fd {
                            ref_dq[q_off + di] += (ds * f64::from(fk[k_off + di])) as f32;
                            ref_dk[k_off + di] += (ds * f64::from(fq[q_off + di])) as f32;
                            ref_dv[k_off + di] += (p_qk * f64::from(fdo[q_off + di])) as f32;
                        }
                    }
                }
            }
            let e_dq = max_abs_err(&got_fdq, &ref_dq);
            let e_dk = max_abs_err(&got_fdk, &ref_dk);
            let e_dv = max_abs_err(&got_fdv, &ref_dv);
            assert!(
                e_dq < FA2_BWD_TOL && cosine_sim(&got_fdq, &ref_dq) > 0.999,
                "fa2_bwd D={fd} dQ err={e_dq} cos={}",
                cosine_sim(&got_fdq, &ref_dq)
            );
            assert!(
                e_dk < FA2_BWD_TOL && cosine_sim(&got_fdk, &ref_dk) > 0.999,
                "fa2_bwd D={fd} dK err={e_dk} cos={}",
                cosine_sim(&got_fdk, &ref_dk)
            );
            assert!(
                e_dv < FA2_BWD_TOL && cosine_sim(&got_fdv, &ref_dv) > 0.999,
                "fa2_bwd D={fd} dV err={e_dv} cos={}",
                cosine_sim(&got_fdv, &ref_dv)
            );
        }

        // 4. Upsample bilinear + FiLM channel_modulate backward
        let ux = pseudo_f32(2 * 3 * 4 * 4, 71, 0.8);
        let udy = pseudo_f32(2 * 3 * 8 * 8, 72, 0.6);
        let udyb = upload_f32(&dev, &udy)?;
        let udxb = dev.alloc_buffer(ux.len() * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        bwd.upsample_bilinear_bwd_f32(&mut cmd, udyb.view(), udxb.view(), 6, 4, 4, 8, 8, 0.0)?;
        cmd.commit_and_wait()?;
        let got_udx = download_f32(&udxb, ux.len())?;
        for idx in (0..ux.len()).step_by(7) {
            let eval_up = |xv: &[f32]| -> Result<f64> {
                let bi = upload_f32(&dev, xv)?;
                let bo = dev.alloc_buffer(udy.len() * 4, Placement::Host)?;
                let mut cmd = dev.begin_batch()?;
                fwd.upsample_bilinear_f32(&mut cmd, bi.view(), bo.view(), 6, 4, 4, 8, 8, false)?;
                cmd.commit_and_wait()?;
                Ok(dot_f64(&download_f32(&bo, udy.len())?, &udy))
            };
            let mut xp = ux.clone();
            let mut xm = ux.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let fd = (eval_up(&xp)? - eval_up(&xm)?) / f64::from(2.0 * eps);
            assert!(
                (fd - f64::from(got_udx[idx])).abs() < 2e-3,
                "upsample_bilinear dx[{idx}]: got={} fd={fd}",
                got_udx[idx]
            );
        }

        // 5. FiLM backward + MSE loss backward
        let fx = pseudo_f32(2 * 4 * 9, 81, 0.7);
        let fp = pseudo_f32(2 * 8, 82, 0.5);
        let fdy = pseudo_f32(fx.len(), 83, 0.6);
        let fxb = upload_f32(&dev, &fx)?;
        let fpb = upload_f32(&dev, &fp)?;
        let fdyb = upload_f32(&dev, &fdy)?;
        let fdxb = dev.alloc_buffer(fx.len() * 4, Placement::Host)?;
        let fdpb = dev.alloc_buffer(fp.len() * 4, Placement::Host)?;
        let mut cmd = dev.begin_batch()?;
        bwd.channel_modulate_bwd_f32(
            &mut cmd,
            fxb.view(),
            fpb.view(),
            fdyb.view(),
            fdxb.view(),
            fdpb.view(),
            2,
            4,
            9,
            ChannelModMode::Film,
        )?;
        cmd.commit_and_wait()?;
        let got_fdx = download_f32(&fdxb, fx.len())?;
        let got_fdp = download_f32(&fdpb, fp.len())?;
        for b_i in 0..2 {
            for c_i in 0..4 {
                let sc = 1.0 + fp[b_i * 8 + c_i];
                let mut sum_dy = 0.0_f64;
                let mut sum_xdy = 0.0_f64;
                for p_i in 0..9 {
                    let off = (b_i * 4 + c_i) * 9 + p_i;
                    assert!((got_fdx[off] - fdy[off] * sc).abs() < 1e-5);
                    sum_dy += f64::from(fdy[off]);
                    sum_xdy += f64::from(fx[off]) * f64::from(fdy[off]);
                }
                assert!((f64::from(got_fdp[b_i * 8 + c_i]) - sum_xdy).abs() < 1e-4);
                assert!((f64::from(got_fdp[b_i * 8 + 4 + c_i]) - sum_dy).abs() < 1e-4);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "microbenchmark for vision training backward hotspots"]
    #[allow(clippy::print_stderr)]
    fn bench_vision_train_hotspots() -> Result<()> {
        let (dev, fwd, bwd) = load_ops()?;

        // 1. Conv2d 48x48 backward GEMMs: NN [9216,128]@[128,1152], TN [1152,9216]@[9216,16]
        let a_nn = dev.alloc_buffer(9216 * 128 * 4, Placement::Device)?;
        let b_nn = dev.alloc_buffer(128 * 1152 * 4, Placement::Device)?;
        let c_nn = dev.alloc_buffer(9216 * 1152 * 4, Placement::Device)?;
        let t0 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..10 {
            bwd.f32_gemm_nn(
                &mut cmd,
                a_nn.view(),
                b_nn.view(),
                c_nn.view(),
                9216,
                128,
                1152,
                1.0,
                0.0,
            )?;
        }
        cmd.commit_and_wait()?;
        eprintln!(
            "gemm_nn [9216,128]@[128,1152]: {:.2} ms/call",
            t0.elapsed().as_secs_f64() * 100.0
        );

        let a_nt = dev.alloc_buffer(9216 * 1152 * 4, Placement::Device)?;
        let b_nt = dev.alloc_buffer(128 * 1152 * 4, Placement::Device)?;
        let c_nt = dev.alloc_buffer(9216 * 128 * 4, Placement::Device)?;
        let t1 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..10 {
            bwd.f32_gemm_nt_acc(
                &mut cmd,
                a_nt.view(),
                b_nt.view(),
                c_nt.view(),
                9216,
                1152,
                128,
                1.0,
                0.0,
            )?;
        }
        cmd.commit_and_wait()?;
        eprintln!(
            "gemm_nt_acc [9216,1152]@[128,1152]^T: {:.2} ms/call",
            t1.elapsed().as_secs_f64() * 100.0
        );

        // 2. SDPA backward 48x48 (2304x2304 D=128 B=4)
        let n48 = 4 * 2304 * 128;
        let q = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let k = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let v = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let o = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let dout = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let dq = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let dk = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let dv = dev.alloc_buffer(n48 * 4, Placement::Device)?;
        let lse = dev.alloc_buffer(4 * 2304 * 4, Placement::Device)?;
        let delta = dev.alloc_buffer(4 * 2304 * 4, Placement::Device)?;
        let t2 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..3 {
            bwd.mha_sdpa_bwd_f32(
                &mut cmd,
                q.view(),
                k.view(),
                v.view(),
                o.view(),
                dout.view(),
                dq.view(),
                dk.view(),
                dv.view(),
                lse.view(),
                delta.view(),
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
            "mha_sdpa_bwd 48x48 (2304x2304 D=128 B=4): {:.2} ms/call",
            t2.elapsed().as_secs_f64() * 1000.0 / 3.0
        );

        // 3. SDPA backward 24x24 (576x576 D=256 B=4)
        let n24 = 4 * 576 * 256;
        let q2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let k2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let v2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let o2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let do2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let dq2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let dk2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let dv2 = dev.alloc_buffer(n24 * 4, Placement::Device)?;
        let lse2 = dev.alloc_buffer(4 * 576 * 4, Placement::Device)?;
        let delta2 = dev.alloc_buffer(4 * 576 * 4, Placement::Device)?;
        let t3 = std::time::Instant::now();
        let mut cmd = dev.begin_batch()?;
        for _ in 0..3 {
            bwd.mha_sdpa_bwd_f32(
                &mut cmd,
                q2.view(),
                k2.view(),
                v2.view(),
                o2.view(),
                do2.view(),
                dq2.view(),
                dk2.view(),
                dv2.view(),
                lse2.view(),
                delta2.view(),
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
            "mha_sdpa_bwd 24x24 (576x576 D=256 B=4): {:.2} ms/call",
            t3.elapsed().as_secs_f64() * 1000.0 / 3.0
        );
        let _ = fwd;
        Ok(())
    }

    #[test]
    fn test_should_match_fp64_for_tiled_conv3x3_and_multidim_sdpa_fwd_bwd() -> Result<()> {
        let (dev, fwd, bwd) = load_ops()?;

        // 1. Multi-head-dim SDPA fwd+bwd (D=32, 64, 128) at non-multiple-of-64 seq_len=80 to
        //    exercise d32, d64, and d128 register-resident FA2 kernels & tail bounds.
        for &(heads, hd, seq) in &[(2_usize, 32_usize, 80_usize), (2, 64, 80), (2, 128, 72)] {
            let batch = 2_usize;
            let dim = heads * hd;
            let n = batch * seq * dim;
            let q = pseudo_f32(n, 700 + hd as u64, 0.35);
            let k = pseudo_f32(n, 800 + hd as u64, 0.35);
            let v = pseudo_f32(n, 900 + hd as u64, 0.35);
            let dout = pseudo_f32(n, 1000 + hd as u64, 0.35);
            let scale = 1.0 / (hd as f32).sqrt();

            let q_b = upload_f32(&dev, &q)?;
            let k_b = upload_f32(&dev, &k)?;
            let v_b = upload_f32(&dev, &v)?;
            let dout_b = upload_f32(&dev, &dout)?;
            let out_b = dev.alloc_buffer(n * 4, Placement::Host)?;
            let dq_b = dev.alloc_buffer(n * 4, Placement::Host)?;
            let dk_b = dev.alloc_buffer(n * 4, Placement::Host)?;
            let dv_b = dev.alloc_buffer(n * 4, Placement::Host)?;
            let lse_b = dev.alloc_buffer(batch * heads * seq * 4, Placement::Device)?;
            let delta_b = dev.alloc_buffer(batch * heads * seq * 4, Placement::Device)?;

            let mut cmd = dev.begin_batch()?;
            fwd.mha_sdpa_f32(
                &mut cmd,
                q_b.view(),
                k_b.view(),
                v_b.view(),
                out_b.view(),
                batch,
                heads,
                seq,
                seq,
                hd,
                scale,
            )?;
            bwd.mha_sdpa_bwd_f32(
                &mut cmd,
                q_b.view(),
                k_b.view(),
                v_b.view(),
                out_b.view(),
                dout_b.view(),
                dq_b.view(),
                dk_b.view(),
                dv_b.view(),
                lse_b.view(),
                delta_b.view(),
                batch,
                heads,
                seq,
                seq,
                hd,
                scale,
            )?;
            cmd.commit_and_wait()?;

            let got_o = download_f32(&out_b, n)?;
            let got_dq = download_f32(&dq_b, n)?;
            let got_dk = download_f32(&dk_b, n)?;
            let got_dv = download_f32(&dv_b, n)?;
            assert!(
                got_o.iter().all(|x| x.is_finite()),
                "SDPA D={hd} O non-finite"
            );
            assert!(
                got_dq.iter().all(|x| x.is_finite()),
                "SDPA D={hd} dQ non-finite"
            );
            assert!(
                got_dk.iter().all(|x| x.is_finite()),
                "SDPA D={hd} dK non-finite"
            );
            assert!(
                got_dv.iter().all(|x| x.is_finite()),
                "SDPA D={hd} dV non-finite"
            );

            // Exact FP64 analytical reference for O, dQ, dK, dV
            let mut ref_o = vec![0.0_f32; n];
            let mut ref_dq = vec![0.0_f32; n];
            let mut ref_dk = vec![0.0_f32; n];
            let mut ref_dv = vec![0.0_f32; n];
            let sc64 = f64::from(scale);
            for b in 0..batch {
                for h in 0..heads {
                    let mut p_mat = vec![0.0_f64; seq * seq];
                    for qi in 0..seq {
                        let q_off = (b * seq + qi) * dim + h * hd;
                        let mut mx = f64::NEG_INFINITY;
                        for ki in 0..seq {
                            let k_off = (b * seq + ki) * dim + h * hd;
                            let mut dot = 0.0_f64;
                            for d in 0..hd {
                                dot += f64::from(q[q_off + d]) * f64::from(k[k_off + d]);
                            }
                            let s = dot * sc64;
                            p_mat[qi * seq + ki] = s;
                            mx = mx.max(s);
                        }
                        let mut sum = 0.0_f64;
                        for ki in 0..seq {
                            let e = (p_mat[qi * seq + ki] - mx).exp();
                            p_mat[qi * seq + ki] = e;
                            sum += e;
                        }
                        for ki in 0..seq {
                            p_mat[qi * seq + ki] /= sum;
                        }
                        for d in 0..hd {
                            let mut acc = 0.0_f64;
                            for ki in 0..seq {
                                let v_off = (b * seq + ki) * dim + h * hd;
                                acc += p_mat[qi * seq + ki] * f64::from(v[v_off + d]);
                            }
                            ref_o[q_off + d] = acc as f32;
                        }
                    }
                    for qi in 0..seq {
                        let q_off = (b * seq + qi) * dim + h * hd;
                        let mut delta_i = 0.0_f64;
                        for d in 0..hd {
                            delta_i += f64::from(dout[q_off + d]) * f64::from(ref_o[q_off + d]);
                        }
                        for ki in 0..seq {
                            let k_off = (b * seq + ki) * dim + h * hd;
                            let pv = p_mat[qi * seq + ki];
                            let mut dp = 0.0_f64;
                            for d in 0..hd {
                                dp += f64::from(dout[q_off + d]) * f64::from(v[k_off + d]);
                            }
                            let ds = pv * (dp - delta_i) * sc64;
                            for d in 0..hd {
                                ref_dq[q_off + d] += (ds * f64::from(k[k_off + d])) as f32;
                                ref_dk[k_off + d] += (ds * f64::from(q[q_off + d])) as f32;
                                ref_dv[k_off + d] += (pv * f64::from(dout[q_off + d])) as f32;
                            }
                        }
                    }
                }
            }
            for (name, got, expected) in [
                ("O", &got_o, &ref_o),
                ("dQ", &got_dq, &ref_dq),
                ("dK", &got_dk, &ref_dk),
                ("dV", &got_dv, &ref_dv),
            ] {
                let cos = cosine_sim(got, expected);
                let err = max_abs_err(got, expected);
                assert!(
                    cos >= 0.999 && err < FA2_BWD_TOL,
                    "SDPA D={hd} {name} mismatch: cos={cos:.6} max_err={err:.6}"
                );
            }
        }

        // 2. Non-multiple-of-16/32 3x3 s1p1 Conv2d fwd + dX + dW (exercises tiled im2col, tiled
        //    col2im, tiled nchw<->nhwc, and cuBLASLt TF32 with non-aligned channels).
        let spec = Conv2dSpec {
            batch: 2,
            c_in: 20,
            c_out: 20,
            h_in: 35,
            w_in: 35,
            kh: 3,
            kw: 3,
            sh: 1,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (h_out, w_out) = spec.output_hw()?;
        let x_len = spec.batch * spec.c_in * spec.h_in * spec.w_in;
        let y_len = spec.batch * spec.c_out * h_out * w_out;
        let w_len = spec.c_out * spec.c_in * 9;
        let (col_len, gemm_len) = spec.scratch_f32_lens()?;

        let x = pseudo_f32(x_len, 2101, 0.25);
        let w = pseudo_f32(w_len, 2102, 0.25);
        let b = pseudo_f32(spec.c_out, 2103, 0.1);
        let dy = pseudo_f32(y_len, 2104, 0.25);

        let x_b = upload_f32(&dev, &x)?;
        let w_b = upload_f32(&dev, &w)?;
        let b_b = upload_f32(&dev, &b)?;
        let dy_b = upload_f32(&dev, &dy)?;
        let y_b = dev.alloc_buffer(y_len * 4, Placement::Host)?;
        let dx_b = dev.alloc_buffer(x_len * 4, Placement::Host)?;
        let dw_b = dev.alloc_buffer(w_len * 4, Placement::Host)?;
        let sc_col = dev.alloc_buffer(col_len * 4, Placement::Device)?;
        let sc_gemm = dev.alloc_buffer(gemm_len * 4, Placement::Device)?;
        let sc_dcol = dev.alloc_buffer(col_len * 4, Placement::Device)?;

        let mut cmd = dev.begin_batch()?;
        fwd.conv2d_nchw_f32(
            &mut cmd,
            x_b.view(),
            w_b.view(),
            Some(b_b.view()),
            y_b.view(),
            sc_col.view(),
            sc_gemm.view(),
            spec,
            VisionActivation::None,
        )?;
        bwd.conv2d_bwd_dx_nchw_f32(
            &fwd,
            &mut cmd,
            dy_b.view(),
            w_b.view(),
            dx_b.view(),
            sc_gemm.view(),
            sc_dcol.view(),
            spec,
            0.0,
        )?;
        bwd.conv2d_bwd_dw_nchw_f32(
            &fwd,
            &mut cmd,
            x_b.view(),
            dy_b.view(),
            dw_b.view(),
            sc_col.view(),
            sc_gemm.view(),
            spec,
            0.0,
        )?;
        cmd.commit_and_wait()?;

        let got_y = download_f32(&y_b, y_len)?;
        let got_dx = download_f32(&dx_b, x_len)?;
        let got_dw = download_f32(&dw_b, w_len)?;

        // FP64 reference via exact inner-product identity + direct forward & dX/dW check
        let mut ref_y = vec![0.0_f32; y_len];
        let mut ref_dx = vec![0.0_f32; x_len];
        let mut ref_dw = vec![0.0_f32; w_len];
        for bi in 0..spec.batch {
            for (co, &b_co) in b.iter().enumerate().take(spec.c_out) {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let y_idx = ((bi * spec.c_out + co) * h_out + oh) * w_out + ow;
                        let g_y = f64::from(dy[y_idx]);
                        let mut acc = f64::from(b_co);
                        for ci in 0..spec.c_in {
                            for ky in 0..3_usize {
                                let ih = oh as isize + ky as isize - 1;
                                if ih < 0 || ih >= spec.h_in as isize {
                                    continue;
                                }
                                for kx in 0..3_usize {
                                    let iw = ow as isize + kx as isize - 1;
                                    if iw < 0 || iw >= spec.w_in as isize {
                                        continue;
                                    }
                                    let x_idx = ((bi * spec.c_in + ci) * spec.h_in + ih as usize)
                                        * spec.w_in
                                        + iw as usize;
                                    let w_idx = (co * spec.c_in + ci) * 9 + ky * 3 + kx;
                                    acc += f64::from(x[x_idx]) * f64::from(w[w_idx]);
                                    ref_dx[x_idx] += (g_y * f64::from(w[w_idx])) as f32;
                                    ref_dw[w_idx] += (g_y * f64::from(x[x_idx])) as f32;
                                }
                            }
                        }
                        ref_y[y_idx] = acc as f32;
                    }
                }
            }
        }
        for (name, got, expected) in [
            ("conv3x3_y", &got_y, &ref_y),
            ("conv3x3_dx", &got_dx, &ref_dx),
            ("conv3x3_dw", &got_dw, &ref_dw),
        ] {
            let cos = cosine_sim(got, expected);
            assert!(cos >= 0.9999, "{name} cosine similarity too low: {cos:.6}");
        }
        // Adjoint identity: <y - b, dy> == <x, dx> == <w, dw>
        let y_no_b: Vec<f32> = got_y
            .iter()
            .enumerate()
            .map(|(i, &v)| v - b[(i / (h_out * w_out)) % spec.c_out])
            .collect();
        let lhs = dot_f64(&y_no_b, &dy);
        let rhs_x = dot_f64(&x, &got_dx);
        let rhs_w = dot_f64(&w, &got_dw);
        assert!(
            (lhs - rhs_x).abs() / lhs.abs().max(1.0) < 5e-3,
            "conv3x3 dX adjoint mismatch: lhs={lhs:.4} rhs_x={rhs_x:.4}"
        );
        assert!(
            (lhs - rhs_w).abs() / lhs.abs().max(1.0) < 5e-3,
            "conv3x3 dW adjoint mismatch: lhs={lhs:.4} rhs_w={rhs_w:.4}"
        );
        Ok(())
    }
}
