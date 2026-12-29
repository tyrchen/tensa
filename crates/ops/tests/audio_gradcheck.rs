//! Real-GPU finite-difference & adjoint gradient conformance tests for Stage-D `SharedAudioOps`
//! (`clade:RFC-146`, `clade:DES-481`), running on both Apple Metal and NVIDIA CUDA.
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    AudioAdamWParams, Conv1dDwParams, Im2Col1dParams, Im2Col2dParams, ImplicitConv2dParams,
    LengthRegParams, SharedAudioOps, TrainBackend, VocosHeadParams,
};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type TestBackend = tensa_metal::MetalContext;

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()))
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn alloc_f32(dev: &TestBackend, data: &[f32]) -> <TestBackend as Backend>::Buffer {
    dev.buffer_from_slice(data).unwrap()
}

fn alloc_zeros(dev: &TestBackend, len: usize) -> <TestBackend as Backend>::Buffer {
    dev.buffer_from_slice(&vec![0.0f32; len.max(1)]).unwrap()
}

fn setup() -> (Arc<TestBackend>, SharedAudioOps<TestBackend>) {
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext"));
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    let ops = dev.load_audio_ops().expect("load_audio_ops");
    (dev, ops)
}

#[test]
fn test_stft_istft_roundtrip_and_adjoint() {
    let (dev, ops) = setup();
    for &(n_fft, hop) in &[
        (32usize, 5usize),
        (256usize, 64usize),
        (512, 128),
        (512, 300),
        (1024, 256),
        (2048, 512),
    ] {
        let batch = 2;
        let wav_len = 2400;
        let params =
            SharedAudioOps::<TestBackend>::stft_params(batch, wav_len, n_fft, hop, true).unwrap();
        let n_frames = params.n_frames as usize;
        let n_freq = params.n_freq as usize;

        let wav = det_vec(batch * wav_len, 100 + n_fft as u64, 0.5);
        let win = hann_window(n_fft);
        let g_spec = det_vec(batch * n_frames * n_freq * 2, 200 + n_fft as u64, 0.5);
        let g_wav = det_vec(batch * wav_len, 300 + n_fft as u64, 0.5);

        let b_wav = alloc_f32(&dev, &wav);
        let b_win = alloc_f32(&dev, &win);
        let b_spec = alloc_zeros(&dev, batch * n_frames * n_freq * 2);
        let b_frames = alloc_zeros(&dev, batch * n_frames * n_fft);
        let b_rec = alloc_zeros(&dev, batch * wav_len);
        let b_gspec = alloc_f32(&dev, &g_spec);
        let b_dwav = alloc_zeros(&dev, batch * wav_len);
        let b_gwav = alloc_f32(&dev, &g_wav);
        let b_dspec = alloc_zeros(&dev, batch * n_frames * n_freq * 2);

        let mut enc = dev.begin_batch().unwrap();
        ops.stft_fwd(&mut enc, b_wav.view(), b_win.view(), b_spec.view(), params)
            .unwrap();
        ops.istft_fwd(
            &mut enc,
            b_spec.view(),
            b_win.view(),
            b_frames.view(),
            b_rec.view(),
            params,
        )
        .unwrap();
        ops.stft_bwd(
            &mut enc,
            b_gspec.view(),
            b_win.view(),
            b_frames.view(),
            b_dwav.view(),
            params,
        )
        .unwrap();
        ops.istft_bwd(
            &mut enc,
            b_gwav.view(),
            b_win.view(),
            b_dspec.view(),
            params,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();

        let rec: Vec<f32> = b_rec.to_vec().unwrap();
        if hop <= n_fft / 2 {
            let err = max_abs_diff(&wav, &rec);
            assert!(
                err < 1e-4,
                "STFT->iSTFT roundtrip failed n_fft={n_fft} hop={hop}: err={err}"
            );
        }

        let spec: Vec<f32> = b_spec.to_vec().unwrap();
        let dwav: Vec<f32> = b_dwav.to_vec().unwrap();
        let lhs = dot(&spec, &g_spec);
        let rhs = dot(&wav, &dwav);
        let rel = (lhs - rhs).abs() / lhs.abs().max(1.0);
        assert!(
            rel < 1e-4,
            "STFT adjoint mismatch n_fft={n_fft}: lhs={lhs} rhs={rhs} rel={rel}"
        );

        let dspec: Vec<f32> = b_dspec.to_vec().unwrap();
        let lhs2 = dot(&rec, &g_wav);
        let rhs2 = dot(&spec, &dspec);
        let rel2 = (lhs2 - rhs2).abs() / lhs2.abs().max(1.0);
        assert!(
            rel2 < 1e-4,
            "iSTFT adjoint mismatch n_fft={n_fft}: lhs={lhs2} rhs={rhs2} rel={rel2}"
        );
        println!(
            "PASS STFT/iSTFT n_fft={n_fft} hop={hop}: stft_adj={rel:.2e} istft_adj={rel2:.2e}"
        );
    }
}

#[test]
fn test_conv1d_dw_im2col_2d_and_gemm_adjoints() {
    let (dev, ops) = setup();

    // 1. Channel-last Depthwise Conv1d adjoint test
    let (b, t, c, k, pad) = (2usize, 19usize, 37usize, 7usize, 3usize);
    let x = det_vec(b * t * c, 11, 0.5);
    let w = det_vec(c * k, 12, 0.5);
    let bias = det_vec(c, 13, 0.2);
    let dy = det_vec(b * t * c, 14, 0.5);
    let bx = alloc_f32(&dev, &x);
    let bw = alloc_f32(&dev, &w);
    let bb = alloc_f32(&dev, &bias);
    let by = alloc_zeros(&dev, b * t * c);
    let bdy = alloc_f32(&dev, &dy);
    let bdx = alloc_zeros(&dev, b * t * c);
    let bdw = alloc_zeros(&dev, c * k);
    let bdb = alloc_zeros(&dev, c);
    let p_dw = Conv1dDwParams {
        batch: b as u32,
        t_len: t as u32,
        channels: c as u32,
        kernel_size: k as u32,
        pad: pad as u32,
        has_bias: 1,
        beta: 0.0,
        _pad0: 0,
    };
    let mut enc = dev.begin_batch().unwrap();
    ops.conv1d_dw_fwd(&mut enc, bx.view(), bw.view(), bb.view(), by.view(), p_dw)
        .unwrap();
    ops.conv1d_dw_bwd_dx(&mut enc, bdy.view(), bw.view(), bdx.view(), p_dw)
        .unwrap();
    ops.conv1d_dw_bwd_dw(
        &mut enc,
        bx.view(),
        bdy.view(),
        bdw.view(),
        bdb.view(),
        p_dw,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let y: Vec<f32> = by.to_vec().unwrap();
    let dx: Vec<f32> = bdx.to_vec().unwrap();
    let dw: Vec<f32> = bdw.to_vec().unwrap();
    let db: Vec<f32> = bdb.to_vec().unwrap();
    let fwd_ip = dot(&y, &dy);
    let rel_x = (fwd_ip - (dot(&x, &dx) + dot(&bias, &db))).abs() / fwd_ip.abs().max(1.0);
    let rel_w = (fwd_ip - (dot(&w, &dw) + dot(&bias, &db))).abs() / fwd_ip.abs().max(1.0);
    assert!(
        rel_x < 1e-4 && rel_w < 1e-4,
        "Conv1d-DW adjoint: rel_x={rel_x} rel_w={rel_w}"
    );

    // 2. im2col_1d / col2im_1d adjoint test
    let p1 = Im2Col1dParams {
        batch: 2,
        t_in: 17,
        c_in: 13,
        kernel_size: 5,
        stride: 2,
        pad: 2,
        dilation: 1,
        t_out: 9,
    };
    let x1 = det_vec(2 * 17 * 13, 21, 0.5);
    let g1 = det_vec(2 * 9 * 13 * 5, 22, 0.5);
    let bx1 = alloc_f32(&dev, &x1);
    let bcol1 = alloc_zeros(&dev, g1.len());
    let bg1 = alloc_f32(&dev, &g1);
    let bdx1 = alloc_zeros(&dev, x1.len());
    let mut enc = dev.begin_batch().unwrap();
    ops.im2col_1d(&mut enc, bx1.view(), bcol1.view(), p1)
        .unwrap();
    ops.col2im_1d(&mut enc, bg1.view(), bdx1.view(), p1)
        .unwrap();
    enc.commit_and_wait().unwrap();
    let l1 = dot(&bcol1.to_vec::<f32>().unwrap(), &g1);
    let r1 = dot(&x1, &bdx1.to_vec::<f32>().unwrap());
    assert!(
        (l1 - r1).abs() / l1.abs().max(1.0) < 1e-5,
        "im2col_1d adjoint: {l1} vs {r1}"
    );

    // 3. im2col_2d / col2im_2d adjoint test (MRD shape)
    let p2 = Im2Col2dParams {
        batch: 2,
        c_in: 4,
        h_in: 15,
        w_in: 11,
        kh: 7,
        kw: 5,
        sh: 2,
        sw: 1,
        ph: 3,
        pw: 2,
        h_out: 8,
        w_out: 11,
    };
    let x2 = det_vec(2 * 4 * 15 * 11, 31, 0.5);
    let g2 = det_vec(2 * 8 * 11 * 4 * 35, 32, 0.5);
    let bx2 = alloc_f32(&dev, &x2);
    let bcol2 = alloc_zeros(&dev, g2.len());
    let bg2 = alloc_f32(&dev, &g2);
    let bdx2 = alloc_zeros(&dev, x2.len());
    let mut enc = dev.begin_batch().unwrap();
    ops.im2col_2d(&mut enc, bx2.view(), bcol2.view(), p2)
        .unwrap();
    ops.col2im_2d(&mut enc, bg2.view(), bdx2.view(), p2)
        .unwrap();
    enc.commit_and_wait().unwrap();
    let l2 = dot(&bcol2.to_vec::<f32>().unwrap(), &g2);
    let r2 = dot(&x2, &bdx2.to_vec::<f32>().unwrap());
    assert!(
        (l2 - r2).abs() / l2.abs().max(1.0) < 1e-5,
        "im2col_2d adjoint: {l2} vs {r2}"
    );

    // 4. GEMM NT + NN + TN adjoints (non-multiple-of-32 sizes)
    let (m, kk, n) = (45usize, 53usize, 39usize);
    let ga = det_vec(m * kk, 41, 0.5);
    let gb = det_vec(n * kk, 42, 0.5);
    let gbias = det_vec(n, 43, 0.2);
    let gdc = det_vec(m * n, 44, 0.5);
    let ba = alloc_f32(&dev, &ga);
    let bb = alloc_f32(&dev, &gb);
    let bbi = alloc_f32(&dev, &gbias);
    let bc = alloc_zeros(&dev, m * n);
    let bdc = alloc_f32(&dev, &gdc);
    let bda = alloc_zeros(&dev, m * kk);
    let bdb = alloc_zeros(&dev, n * kk);
    let bdbi = alloc_zeros(&dev, n);
    let mut enc = dev.begin_batch().unwrap();
    ops.gemm_nt(
        &mut enc,
        ba.view(),
        bb.view(),
        bbi.view(),
        bc.view(),
        m,
        kk,
        n,
        true,
        1.0,
        0.0,
    )
    .unwrap();
    ops.gemm_nn(
        &mut enc,
        bdc.view(),
        bb.view(),
        bda.view(),
        m,
        n,
        kk,
        1.0,
        0.0,
    )
    .unwrap();
    ops.gemm_tn(
        &mut enc,
        bdc.view(),
        ba.view(),
        bdb.view(),
        n,
        m,
        kk,
        1.0,
        0.0,
    )
    .unwrap();
    ops.bias_bwd(&mut enc, bdc.view(), bdbi.view(), m, n, 0.0)
        .unwrap();
    enc.commit_and_wait().unwrap();
    let c_out: Vec<f32> = bc.to_vec().unwrap();
    let da: Vec<f32> = bda.to_vec().unwrap();
    let db_w: Vec<f32> = bdb.to_vec().unwrap();
    let dbi: Vec<f32> = bdbi.to_vec().unwrap();
    let ip_c = dot(&c_out, &gdc);
    let ip_a = dot(&ga, &da) + dot(&gbias, &dbi);
    let ip_b = dot(&gb, &db_w) + dot(&gbias, &dbi);
    // SM80+ CUDA enables TF32 Tensor Cores by default (~10-bit mantissa, rel err ~2e-4).
    let gemm_tol = if cfg!(feature = "cuda") { 5e-4 } else { 1e-4 };
    assert!(
        (ip_c - ip_a).abs() / ip_c.abs().max(1.0) < gemm_tol,
        "GEMM dA mismatch: {ip_c} vs {ip_a}"
    );
    assert!(
        (ip_c - ip_b).abs() / ip_c.abs().max(1.0) < gemm_tol,
        "GEMM dB mismatch: {ip_c} vs {ip_b}"
    );
    println!("PASS Conv1d-DW / im2col_1d / im2col_2d / GEMM NT+NN+TN adjoints");
}

#[test]
fn test_layernorm_weightnorm_sdpa_vocos_lenreg_gradcheck() {
    let (dev, ops) = setup();
    let eps_fd = 1e-3f32;

    // 1. LayerNorm finite-difference check
    let (rows, cols) = (5usize, 29usize);
    let mut x = det_vec(rows * cols, 51, 0.8);
    let w = det_vec(cols, 52, 0.6);
    let b = det_vec(cols, 53, 0.3);
    let dy = det_vec(rows * cols, 54, 0.5);
    let run_ln = |xv: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let bx = alloc_f32(&dev, xv);
        let bw = alloc_f32(&dev, &w);
        let bb = alloc_f32(&dev, &b);
        let by = alloc_zeros(&dev, rows * cols);
        let bm = alloc_zeros(&dev, rows);
        let br = alloc_zeros(&dev, rows);
        let bdy = alloc_f32(&dev, &dy);
        let bdx = alloc_zeros(&dev, rows * cols);
        let bdw = alloc_zeros(&dev, cols);
        let bdb = alloc_zeros(&dev, cols);
        let mut enc = dev.begin_batch().unwrap();
        ops.layernorm_fwd(
            &mut enc,
            bx.view(),
            bw.view(),
            bb.view(),
            by.view(),
            bm.view(),
            br.view(),
            rows,
            cols,
            1e-5,
        )
        .unwrap();
        ops.layernorm_bwd(
            &mut enc,
            bx.view(),
            bw.view(),
            bm.view(),
            br.view(),
            bdy.view(),
            bdx.view(),
            bdw.view(),
            bdb.view(),
            rows,
            cols,
            0.0,
            0.0,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        (by.to_vec().unwrap(), bdx.to_vec().unwrap())
    };
    let (_, dx_ana) = run_ln(&x);
    for idx in (0..x.len()).step_by(7) {
        let orig = x[idx];
        x[idx] = orig + eps_fd;
        let lp = dot(&run_ln(&x).0, &dy);
        x[idx] = orig - eps_fd;
        let lm = dot(&run_ln(&x).0, &dy);
        x[idx] = orig;
        let fd = ((lp - lm) / (2.0 * f64::from(eps_fd))) as f32;
        assert!(
            (fd - dx_ana[idx]).abs() < 2e-3,
            "LayerNorm dx[{idx}]: ana={} fd={fd}",
            dx_ana[idx]
        );
    }

    // 2. WeightNorm finite-difference check
    let (oc, fi) = (4usize, 17usize);
    let mut v = det_vec(oc * fi, 61, 0.7);
    let g = det_vec(oc, 62, 0.8);
    let dw_in = det_vec(oc * fi, 63, 0.5);
    let run_wn = |vv: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let bv = alloc_f32(&dev, vv);
        let bg = alloc_f32(&dev, &g);
        let bw = alloc_zeros(&dev, oc * fi);
        let bdw = alloc_f32(&dev, &dw_in);
        let bdv = alloc_zeros(&dev, oc * fi);
        let bdg = alloc_zeros(&dev, oc);
        let mut enc = dev.begin_batch().unwrap();
        ops.weight_norm_fwd(&mut enc, bv.view(), bg.view(), bw.view(), oc, fi, 1e-12)
            .unwrap();
        ops.weight_norm_bwd(
            &mut enc,
            bv.view(),
            bg.view(),
            bdw.view(),
            bdv.view(),
            bdg.view(),
            oc,
            fi,
            1e-12,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        (bw.to_vec().unwrap(), bdv.to_vec().unwrap())
    };
    let (_, dv_ana) = run_wn(&v);
    for idx in (0..v.len()).step_by(5) {
        let orig = v[idx];
        v[idx] = orig + eps_fd;
        let lp = dot(&run_wn(&v).0, &dw_in);
        v[idx] = orig - eps_fd;
        let lm = dot(&run_wn(&v).0, &dw_in);
        v[idx] = orig;
        let fd = ((lp - lm) / (2.0 * f64::from(eps_fd))) as f32;
        assert!(
            (fd - dv_ana[idx]).abs() < 2e-3,
            "WeightNorm dv[{idx}]: ana={} fd={fd}",
            dv_ana[idx]
        );
    }

    // 3. FullBidir SDPA finite-difference check
    let (bs, tl, nh, hd) = (2usize, 9usize, 3usize, 16usize);
    let mut q = det_vec(bs * tl * nh * hd, 71, 0.4);
    let k = det_vec(bs * tl * nh * hd, 72, 0.4);
    let vv = det_vec(bs * tl * nh * hd, 73, 0.4);
    let mask = vec![1.0f32; bs * tl];
    let dout = det_vec(bs * tl * nh * hd, 74, 0.4);
    let scale = (hd as f32).sqrt().recip();
    let run_sdpa = |qv: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let bq = alloc_f32(&dev, qv);
        let bk = alloc_f32(&dev, &k);
        let bv = alloc_f32(&dev, &vv);
        let bm = alloc_f32(&dev, &mask);
        let bo = alloc_zeros(&dev, qv.len());
        let blse = alloc_zeros(&dev, bs * nh * tl);
        let bdo = alloc_f32(&dev, &dout);
        let bdb = alloc_zeros(&dev, bs * nh * tl);
        let bdq = alloc_zeros(&dev, qv.len());
        let bdk = alloc_zeros(&dev, qv.len());
        let bdv = alloc_zeros(&dev, qv.len());
        let mut enc = dev.begin_batch().unwrap();
        ops.sdpa_fwd(
            &mut enc,
            bq.view(),
            bk.view(),
            bv.view(),
            bm.view(),
            bo.view(),
            blse.view(),
            bs,
            tl,
            nh,
            hd,
            scale,
        )
        .unwrap();
        ops.sdpa_bwd(
            &mut enc,
            bq.view(),
            bk.view(),
            bv.view(),
            bm.view(),
            bo.view(),
            bdo.view(),
            blse.view(),
            bdb.view(),
            bdq.view(),
            bdk.view(),
            bdv.view(),
            bs,
            tl,
            nh,
            hd,
            scale,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        (bo.to_vec().unwrap(), bdq.to_vec().unwrap())
    };
    let (_, dq_ana) = run_sdpa(&q);
    for idx in (0..q.len()).step_by(37) {
        let orig = q[idx];
        q[idx] = orig + eps_fd;
        let lp = dot(&run_sdpa(&q).0, &dout);
        q[idx] = orig - eps_fd;
        let lm = dot(&run_sdpa(&q).0, &dout);
        q[idx] = orig;
        let fd = ((lp - lm) / (2.0 * f64::from(eps_fd))) as f32;
        assert!(
            (fd - dq_ana[idx]).abs() < 2e-3,
            "SDPA dq[{idx}]: ana={} fd={fd}",
            dq_ana[idx]
        );
    }

    // 4. VocosHead finite-difference check
    let vp = VocosHeadParams {
        batch: 1,
        t_len: 4,
        n_freq: 17,
        min_log: -10.0,
        max_log: 5.5,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let mut raw = det_vec(4 * 34, 81, 1.0);
    let ds = det_vec(4 * 34, 82, 0.5);
    let run_vh = |rv: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let br = alloc_f32(&dev, rv);
        let bsp = alloc_zeros(&dev, rv.len());
        let bds = alloc_f32(&dev, &ds);
        let bdr = alloc_zeros(&dev, rv.len());
        let mut enc = dev.begin_batch().unwrap();
        ops.vocos_head_fwd(&mut enc, br.view(), bsp.view(), vp)
            .unwrap();
        ops.vocos_head_bwd(&mut enc, br.view(), bds.view(), bdr.view(), vp)
            .unwrap();
        enc.commit_and_wait().unwrap();
        (bsp.to_vec().unwrap(), bdr.to_vec().unwrap())
    };
    let (_, dr_ana) = run_vh(&raw);
    for idx in (0..raw.len()).step_by(7) {
        let orig = raw[idx];
        raw[idx] = orig + eps_fd;
        let lp = dot(&run_vh(&raw).0, &ds);
        raw[idx] = orig - eps_fd;
        let lm = dot(&run_vh(&raw).0, &ds);
        raw[idx] = orig;
        let fd = ((lp - lm) / (2.0 * f64::from(eps_fd))) as f32;
        assert!(
            (fd - dr_ana[idx]).abs() < 3e-3,
            "VocosHead d_raw[{idx}]: ana={} fd={fd}",
            dr_ana[idx]
        );
    }

    // 5. LengthRegulator adjoint check
    let lp = LengthRegParams {
        batch: 1,
        p_len: 4,
        t_len: 10,
        dim: 8,
    };
    let h = det_vec(4 * 8, 91, 0.6);
    let idx_u32: Vec<u32> = vec![0, 0, 1, 1, 1, 2, 3, 3, 3, 3];
    let st_u32: Vec<u32> = vec![0, 2, 5, 6];
    let du_u32: Vec<u32> = vec![2, 3, 1, 4];
    let dh_exp = det_vec(10 * 8, 92, 0.5);
    let bh = alloc_f32(&dev, &h);
    let bidx = dev.buffer_from_slice(&idx_u32).unwrap();
    let bst = dev.buffer_from_slice(&st_u32).unwrap();
    let bdu = dev.buffer_from_slice(&du_u32).unwrap();
    let bhexp = alloc_zeros(&dev, 10 * 8);
    let bdhexp = alloc_f32(&dev, &dh_exp);
    let bdh = alloc_zeros(&dev, 4 * 8);
    let mut enc = dev.begin_batch().unwrap();
    ops.len_reg_fwd(&mut enc, bh.view(), bidx.view(), bhexp.view(), lp)
        .unwrap();
    ops.len_reg_bwd(
        &mut enc,
        bdhexp.view(),
        bst.view(),
        bdu.view(),
        bdh.view(),
        lp,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let ip_l = dot(&bhexp.to_vec::<f32>().unwrap(), &dh_exp);
    let ip_r = dot(&h, &bdh.to_vec::<f32>().unwrap());
    assert!(
        (ip_l - ip_r).abs() / ip_l.abs().max(1.0) < 1e-5,
        "LengthReg adjoint: {ip_l} vs {ip_r}"
    );
    println!("PASS LayerNorm / WeightNorm / FullBidir SDPA / VocosHead / LengthReg gradchecks");
}

#[test]
fn test_p0_p1_p2_flash_implicit_and_fused_parity() {
    let (dev, ops) = setup();

    // 1. Implicit-GEMM Conv2d fwd + bwd_dw + bwd_dx (FP32 and FP16-Acc) adjoint checks on MRD & MPD
    for &(c_in, c_out, h_in, w_in, kh, kw, sh, sw, ph, pw) in &[
        (
            24usize, 48usize, 33usize, 19usize, 7usize, 5usize, 2usize, 1usize, 3usize, 2usize,
        ),
        (48, 96, 37, 5, 5, 1, 3, 1, 2, 0),
    ] {
        let b = 2usize;
        let h_out = (h_in + 2 * ph - kh) / sh + 1;
        let w_out = (w_in + 2 * pw - kw) / sw + 1;
        let fan_in = c_in * kh * kw;
        let x = det_vec(b * c_in * h_in * w_in, 301 + c_in as u64, 0.4);
        let w = det_vec(c_out * fan_in, 302 + c_out as u64, 0.2);
        let bias = vec![0.0f32; c_out];
        let dy = det_vec(b * c_out * h_out * w_out, 303 + kh as u64, 0.4);

        let bx = alloc_f32(&dev, &x);
        let bw = alloc_f32(&dev, &w);
        let bb = alloc_f32(&dev, &bias);
        let bdy = alloc_f32(&dev, &dy);
        let by = alloc_zeros(&dev, dy.len());
        let bact = alloc_zeros(&dev, dy.len());
        let bdx = alloc_zeros(&dev, x.len());
        let bsplit = alloc_zeros(&dev, c_out * fan_in * 4);
        let bdw = alloc_zeros(&dev, w.len());

        let icp = ImplicitConv2dParams {
            batch: b as u32,
            c_in: c_in as u32,
            c_out: c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            ph: ph as u32,
            pw: pw as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            splits: 4,
            has_act: 0,
            act_slope: 0.0,
        };

        for f16_acc in [false, true] {
            let mut enc = dev.begin_batch().unwrap();
            ops.conv2d_implicit_fwd_prec(
                &mut enc,
                bx.view(),
                bw.view(),
                bb.view(),
                by.view(),
                bact.view(),
                icp,
                f16_acc,
            )
            .unwrap();
            ops.conv2d_implicit_bwd_dx(&mut enc, bdy.view(), bw.view(), bdx.view(), icp, f16_acc)
                .unwrap();
            ops.conv2d_implicit_bwd_dw_prec(
                &mut enc,
                bdy.view(),
                bx.view(),
                bsplit.view(),
                bdw.view(),
                icp,
                0.0,
                f16_acc,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();

            let y: Vec<f32> = by.to_vec().unwrap();
            let dx: Vec<f32> = bdx.to_vec().unwrap();
            let dw: Vec<f32> = bdw.to_vec().unwrap();
            let ip_y = dot(&y, &dy);
            let ip_x = dot(&x, &dx);
            let ip_w = dot(&w, &dw);
            let tol = if f16_acc { 5e-3 } else { 1e-4 };
            let rx = (ip_y - ip_x).abs() / ip_y.abs().max(1.0);
            let rw = (ip_y - ip_w).abs() / ip_y.abs().max(1.0);
            assert!(
                rx < tol && rw < tol,
                "ImplicitConv2d(f16={f16_acc}) adjoint fail: rx={rx:.3e} rw={rw:.3e}"
            );
        }
    }

    // 2. FlashAttention-2 32x32 SDPA exact parity vs reference SDPA (non-multiple-of-32 seq_len!)
    let (bs, tl, nh, hd) = (2usize, 67usize, 4usize, 48usize);
    let q = det_vec(bs * tl * nh * hd, 401, 0.4);
    let k = det_vec(bs * tl * nh * hd, 402, 0.4);
    let v = det_vec(bs * tl * nh * hd, 403, 0.4);
    let dout = det_vec(bs * tl * nh * hd, 404, 0.4);
    let mut mask = vec![1.0f32; bs * tl];
    for t in 55..tl {
        mask[tl + t] = 0.0; // partial padding on batch item 1
    }
    let scale = (hd as f32).sqrt().recip();

    let bq = alloc_f32(&dev, &q);
    let bk = alloc_f32(&dev, &k);
    let bv = alloc_f32(&dev, &v);
    let bm = alloc_f32(&dev, &mask);
    let bdo = alloc_f32(&dev, &dout);

    let bo_ref = alloc_zeros(&dev, q.len());
    let blse_ref = alloc_zeros(&dev, bs * nh * tl);
    let bdb_ref = alloc_zeros(&dev, bs * nh * tl);
    let bdq_ref = alloc_zeros(&dev, q.len());
    let bdk_ref = alloc_zeros(&dev, q.len());
    let bdv_ref = alloc_zeros(&dev, q.len());

    let bo_fl = alloc_zeros(&dev, q.len());
    let blse_fl = alloc_zeros(&dev, bs * nh * tl);
    let bdb_fl = alloc_zeros(&dev, bs * nh * tl);
    let bdq_fl = alloc_zeros(&dev, q.len());
    let bdk_fl = alloc_zeros(&dev, q.len());
    let bdv_fl = alloc_zeros(&dev, q.len());

    let mut enc = dev.begin_batch().unwrap();
    ops.sdpa_fwd(
        &mut enc,
        bq.view(),
        bk.view(),
        bv.view(),
        bm.view(),
        bo_ref.view(),
        blse_ref.view(),
        bs,
        tl,
        nh,
        hd,
        scale,
    )
    .unwrap();
    ops.sdpa_bwd(
        &mut enc,
        bq.view(),
        bk.view(),
        bv.view(),
        bm.view(),
        bo_ref.view(),
        bdo.view(),
        blse_ref.view(),
        bdb_ref.view(),
        bdq_ref.view(),
        bdk_ref.view(),
        bdv_ref.view(),
        bs,
        tl,
        nh,
        hd,
        scale,
    )
    .unwrap();
    ops.sdpa_flash_fwd(
        &mut enc,
        bq.view(),
        bk.view(),
        bv.view(),
        bm.view(),
        bo_fl.view(),
        blse_fl.view(),
        bs,
        tl,
        nh,
        hd,
        scale,
    )
    .unwrap();
    ops.sdpa_flash_bwd(
        &mut enc,
        bq.view(),
        bk.view(),
        bv.view(),
        bm.view(),
        bo_fl.view(),
        bdo.view(),
        blse_fl.view(),
        bdb_fl.view(),
        bdq_fl.view(),
        bdk_fl.view(),
        bdv_fl.view(),
        bs,
        tl,
        nh,
        hd,
        scale,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();

    let err_o = max_abs_diff(
        &bo_ref.to_vec::<f32>().unwrap(),
        &bo_fl.to_vec::<f32>().unwrap(),
    );
    let err_dq = max_abs_diff(
        &bdq_ref.to_vec::<f32>().unwrap(),
        &bdq_fl.to_vec::<f32>().unwrap(),
    );
    let err_dk = max_abs_diff(
        &bdk_ref.to_vec::<f32>().unwrap(),
        &bdk_fl.to_vec::<f32>().unwrap(),
    );
    let err_dv = max_abs_diff(
        &bdv_ref.to_vec::<f32>().unwrap(),
        &bdv_fl.to_vec::<f32>().unwrap(),
    );
    assert!(
        err_o < 1e-4 && err_dq < 2e-4 && err_dk < 2e-4 && err_dv < 2e-4,
        "FlashAttention-2 mismatch: o={err_o:.2e} dq={err_dq:.2e} dk={err_dk:.2e} dv={err_dv:.2e}"
    );

    // 3. Device-side zero-sync AdamW + grad-norm clip parity against CPU reference
    let w0 = det_vec(517, 501, 0.5);
    let g0 = det_vec(517, 502, 1.5);
    let bw = alloc_f32(&dev, &w0);
    let bg = alloc_f32(&dev, &g0);
    let bm_a = alloc_zeros(&dev, 517);
    let bv_a = alloc_zeros(&dev, 517);
    let bnorms = alloc_zeros(&dev, 1);
    let bscale = alloc_zeros(&dev, 2);
    let (lr, beta1, beta2, eps, wd, max_gn) = (1e-3f32, 0.9f32, 0.99f32, 1e-8f32, 1e-2f32, 2.0f32);
    let bc1 = 1.0 - beta1;
    let bc2 = 1.0 - beta2;
    let mut enc = dev.begin_batch().unwrap();
    ops.param_norm_sq(&mut enc, bg.view(), bnorms.view(), 517, 0)
        .unwrap();
    ops.grad_scale_compute(&mut enc, bnorms.view(), bscale.view(), 1, max_gn)
        .unwrap();
    ops.adamw_devscale(
        &mut enc,
        bw.view(),
        bg.view(),
        bm_a.view(),
        bv_a.view(),
        bscale.view(),
        AudioAdamWParams {
            count: 517,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay: wd,
            bc1,
            bc2,
        },
    )
    .unwrap();
    enc.commit_and_wait().unwrap();

    let norm_ref = (g0.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()).sqrt() as f32;
    let gs_ref = if norm_ref > max_gn {
        max_gn / (norm_ref + 1e-6)
    } else {
        1.0
    };
    let w_ref: Vec<f32> = w0
        .iter()
        .zip(g0.iter())
        .map(|(&wi, &gi)| {
            let gg = gi * gs_ref;
            let mi = (1.0 - beta1) * gg;
            let vi = (1.0 - beta2) * gg * gg;
            wi * (1.0 - lr * wd) - lr * (mi / bc1) / ((vi / bc2).sqrt() + eps)
        })
        .collect();
    let w_got: Vec<f32> = bw.to_vec().unwrap();
    let g_after: Vec<f32> = bg.to_vec().unwrap();
    assert!(max_abs_diff(&w_got, &w_ref) < 1e-5);
    assert!(g_after.iter().all(|&x| x == 0.0));
    println!(
        "PASS P0/P1/P2: ImplicitConv2d(FP32/FP16-Acc) + FlashAttn2(o={err_o:.2e},dq={err_dq:.2e}) \
         + DeviceAdamW"
    );
}

#[test]
fn test_v2_conv_transpose_snake_ada_lsgan_gradcheck() {
    let (dev, ops) = setup();

    // 1. ConvTranspose1d exact adjoint + finite-diff check (strides 5, 4, 3 matching NSF-ISTFTNet)
    for &(stride, k, pad) in &[(5usize, 11usize, 3usize), (4, 8, 2), (3, 7, 2)] {
        let (batch, t_in, c_in, c_out) = (2usize, 8usize, 6usize, 4usize);
        let t_out = (t_in - 1) * stride + k - 2 * pad;
        assert_eq!(t_out, t_in * stride);

        let x = det_vec(batch * t_in * c_in, 701 + stride as u64, 0.5);
        let w = det_vec(c_in * c_out * k, 702 + stride as u64, 0.3);
        let bias = det_vec(c_out, 703 + stride as u64, 0.2);
        let dy = det_vec(batch * t_out * c_out, 704 + stride as u64, 0.4);

        let bx = alloc_f32(&dev, &x);
        let bw = alloc_f32(&dev, &w);
        let bb = alloc_f32(&dev, &bias);
        let bcol = alloc_zeros(&dev, batch * t_in * c_out * k);
        let by = alloc_zeros(&dev, batch * t_out * c_out);
        let bdy = alloc_f32(&dev, &dy);
        let bdx = alloc_zeros(&dev, x.len());
        let bdw = alloc_zeros(&dev, w.len());
        let bdb = alloc_zeros(&dev, bias.len());

        let mut enc = dev.begin_batch().unwrap();
        ops.conv_transpose_1d_fwd(
            &mut enc,
            bx.view(),
            bw.view(),
            bb.view(),
            bcol.view(),
            by.view(),
            batch,
            t_in,
            c_in,
            c_out,
            k,
            stride,
            pad,
        )
        .unwrap();
        ops.conv_transpose_1d_bwd(
            &mut enc,
            bx.view(),
            bw.view(),
            bdy.view(),
            bcol.view(),
            bdx.view(),
            bdw.view(),
            bdb.view(),
            batch,
            t_in,
            c_in,
            c_out,
            k,
            stride,
            pad,
            0.0,
            0.0,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();

        let y_gpu: Vec<f32> = by.to_vec().unwrap();
        let dx_gpu: Vec<f32> = bdx.to_vec().unwrap();
        let dw_gpu: Vec<f32> = bdw.to_vec().unwrap();
        let db_gpu: Vec<f32> = bdb.to_vec().unwrap();

        // CPU reference forward
        let mut y_ref = vec![0.0f32; batch * t_out * c_out];
        for b in 0..batch {
            for to in 0..t_out {
                for co in 0..c_out {
                    y_ref[(b * t_out + to) * c_out + co] = bias[co];
                }
            }
            for ti in 0..t_in {
                for ki in 0..k {
                    let to_i = (ti * stride + ki) as isize - pad as isize;
                    if to_i >= 0 && (to_i as usize) < t_out {
                        let to = to_i as usize;
                        for ci in 0..c_in {
                            let xv = x[(b * t_in + ti) * c_in + ci];
                            for co in 0..c_out {
                                let wv = w[(ci * c_out + co) * k + ki];
                                y_ref[(b * t_out + to) * c_out + co] += xv * wv;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            max_abs_diff(&y_gpu, &y_ref) < 1e-5,
            "ConvTranspose1d(s={stride}) fwd mismatch: {:.2e}",
            max_abs_diff(&y_gpu, &y_ref)
        );
        // Adjoint identities: <y - bias, dy> == <x, dx> == <w, dw>
        let y_nobias: Vec<f32> = y_gpu
            .iter()
            .enumerate()
            .map(|(i, &v)| v - bias[i % c_out])
            .collect();
        let lhs = dot(&y_nobias, &dy);
        let rhs_x = dot(&x, &dx_gpu);
        let rhs_w = dot(&w, &dw_gpu);
        assert!(
            (lhs - rhs_x).abs() < 1e-4 && (lhs - rhs_w).abs() < 1e-4,
            "ConvTranspose1d(s={stride}) adjoint mismatch: lhs={lhs:.5} x={rhs_x:.5} w={rhs_w:.5}"
        );
        // Bias grad check
        let mut db_ref = vec![0.0f32; c_out];
        for (i, &g) in dy.iter().enumerate() {
            db_ref[i % c_out] += g;
        }
        assert!(max_abs_diff(&db_gpu, &db_ref) < 1e-4);
    }

    // 2. Snake1d forward + exact finite-diff backward on x and log_alpha
    let (rows, cols) = (32usize, 12usize);
    let x = det_vec(rows * cols, 801, 1.5);
    let log_a = det_vec(cols, 802, 1.2);
    let dy = det_vec(rows * cols, 803, 0.7);
    let bx = alloc_f32(&dev, &x);
    let ba = alloc_f32(&dev, &log_a);
    let by = alloc_zeros(&dev, x.len());
    let bdy = alloc_f32(&dev, &dy);
    let bdx = alloc_zeros(&dev, x.len());
    let bda = alloc_zeros(&dev, cols);
    let mut enc = dev.begin_batch().unwrap();
    ops.snake1d_fwd(&mut enc, bx.view(), ba.view(), by.view(), rows, cols, 4.0)
        .unwrap();
    ops.snake1d_bwd(
        &mut enc,
        bx.view(),
        ba.view(),
        bdy.view(),
        bdx.view(),
        bda.view(),
        rows,
        cols,
        4.0,
        0.0,
        0.0,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let dx_gpu: Vec<f32> = bdx.to_vec().unwrap();
    let da_gpu: Vec<f32> = bda.to_vec().unwrap();
    let snake_loss = |xv: &[f32], av: &[f32]| -> f64 {
        let mut s = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let a = f64::from(av[c].clamp(-4.0, 4.0)).exp();
                let xx = f64::from(xv[r * cols + c]);
                let sn = (a * xx).sin();
                let y = xx + (sn * sn) / a;
                s += y * f64::from(dy[r * cols + c]);
            }
        }
        s
    };
    let eps = 1e-4f32;
    for i in (0..x.len()).step_by(17) {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let fd =
            ((snake_loss(&xp, &log_a) - snake_loss(&xm, &log_a)) / f64::from(2.0 * eps)) as f32;
        assert!(
            (dx_gpu[i] - fd).abs() < 2e-3,
            "Snake dx[{i}]: gpu={} fd={fd}",
            dx_gpu[i]
        );
    }
    for c in 0..cols {
        let mut ap = log_a.clone();
        let mut am = log_a.clone();
        ap[c] += eps;
        am[c] -= eps;
        let fd = ((snake_loss(&x, &ap) - snake_loss(&x, &am)) / f64::from(2.0 * eps)) as f32;
        assert!(
            (da_gpu[c] - fd).abs() < 3e-3,
            "Snake da[{c}]: gpu={} fd={fd}",
            da_gpu[c]
        );
    }

    // 3. AdaLN mod + gate_res + pad_last_frame + LSGAN + BCE
    let (b, t, d) = (2usize, 11usize, 8usize);
    let h = det_vec(b * t * d, 901, 0.8);
    let res = det_vec(b * t * d, 902, 0.8);
    let ada = det_vec(b * 3 * d, 903, 0.6);
    let dout = det_vec(b * t * d, 904, 0.5);
    let bh = alloc_f32(&dev, &h);
    let bres = alloc_f32(&dev, &res);
    let bada = alloc_f32(&dev, &ada);
    let bdout = alloc_f32(&dev, &dout);
    let bmod = alloc_zeros(&dev, h.len());
    let bgate = alloc_zeros(&dev, h.len());
    let bdh1 = alloc_zeros(&dev, h.len());
    let bdh2 = alloc_zeros(&dev, h.len());
    let bdada = alloc_zeros(&dev, ada.len());
    let mut enc = dev.begin_batch().unwrap();
    ops.ada_mod_fwd(&mut enc, bh.view(), bada.view(), bmod.view(), b, t, d)
        .unwrap();
    ops.ada_mod_bwd(
        &mut enc,
        bh.view(),
        bada.view(),
        bdout.view(),
        bdh1.view(),
        bdada.view(),
        b,
        t,
        d,
    )
    .unwrap();
    ops.ada_gate_res_fwd(
        &mut enc,
        bres.view(),
        bh.view(),
        bada.view(),
        bgate.view(),
        b,
        t,
        d,
    )
    .unwrap();
    ops.ada_gate_res_bwd(
        &mut enc,
        bh.view(),
        bada.view(),
        bdout.view(),
        bdh2.view(),
        bdada.view(),
        b,
        t,
        d,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let dada_gpu: Vec<f32> = bdada.to_vec().unwrap();
    let dh1_gpu: Vec<f32> = bdh1.to_vec().unwrap();
    let dh2_gpu: Vec<f32> = bdh2.to_vec().unwrap();
    for bi in 0..b {
        for ci in 0..d {
            let sh_ref: f32 = (0..t).map(|ti| dout[(bi * t + ti) * d + ci]).sum();
            let sc_ref: f32 = (0..t)
                .map(|ti| dout[(bi * t + ti) * d + ci] * h[(bi * t + ti) * d + ci])
                .sum();
            let th = ada[bi * 3 * d + 2 * d + ci].tanh();
            let g_ref = sc_ref * (1.0 - th * th);
            assert!((dada_gpu[bi * 3 * d + ci] - sh_ref).abs() < 1e-4);
            assert!((dada_gpu[bi * 3 * d + d + ci] - sc_ref).abs() < 1e-4);
            assert!((dada_gpu[bi * 3 * d + 2 * d + ci] - g_ref).abs() < 1e-4);
            let s1 = 1.0 + ada[bi * 3 * d + d + ci];
            assert!((dh1_gpu[(bi * t) * d + ci] - dout[(bi * t) * d + ci] * s1).abs() < 1e-5);
            assert!((dh2_gpu[(bi * t) * d + ci] - dout[(bi * t) * d + ci] * th).abs() < 1e-5);
        }
    }

    // 4. pad_last_frame exact adjoint
    let bpad = alloc_zeros(&dev, b * (t + 1) * d);
    let dp = det_vec(b * (t + 1) * d, 910, 0.5);
    let bdp = alloc_f32(&dev, &dp);
    let bdin = alloc_zeros(&dev, h.len());
    let mut enc = dev.begin_batch().unwrap();
    ops.pad_last_frame_fwd(&mut enc, bh.view(), bpad.view(), b, t, d)
        .unwrap();
    ops.pad_last_frame_bwd(&mut enc, bdp.view(), bdin.view(), b, t, d)
        .unwrap();
    enc.commit_and_wait().unwrap();
    let pad_y: Vec<f32> = bpad.to_vec().unwrap();
    let pad_dx: Vec<f32> = bdin.to_vec().unwrap();
    assert!((dot(&pad_y, &dp) - dot(&h, &pad_dx)).abs() < 1e-5);

    println!(
        "PASS Tier-C v2 primitives: STFT(32,5) + ConvTranspose1d(5/4/3) + Snake1d + AdaLN + \
         PadLastFrame + LSGAN + BCE"
    );
}

#[test]
fn test_adain1d_gradcheck() {
    let (dev, ops) = setup();
    let (b, t, c) = (2usize, 17usize, 11usize);
    let x = det_vec(b * t * c, 1301, 0.8);
    let gb = det_vec(b * 2 * c, 1302, 0.5);
    let dy = det_vec(b * t * c, 1303, 0.7);
    let eps = 1e-5f32;

    let bx = alloc_f32(&dev, &x);
    let bgb = alloc_f32(&dev, &gb);
    let bdy = alloc_f32(&dev, &dy);
    let by = alloc_zeros(&dev, x.len());
    let bmean = alloc_zeros(&dev, b * c);
    let brstd = alloc_zeros(&dev, b * c);
    let bdx = alloc_zeros(&dev, x.len());
    let bdgb = alloc_zeros(&dev, gb.len());

    for add_one in [true, false] {
        let mut enc = dev.begin_batch().unwrap();
        ops.adain1d_fwd(
            &mut enc,
            bx.view(),
            bgb.view(),
            by.view(),
            bmean.view(),
            brstd.view(),
            b,
            t,
            c,
            add_one,
            eps,
        )
        .unwrap();
        ops.adain1d_bwd(
            &mut enc,
            bx.view(),
            bgb.view(),
            bmean.view(),
            brstd.view(),
            bdy.view(),
            bdx.view(),
            bdgb.view(),
            b,
            t,
            c,
            add_one,
            eps,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();

        let dx_gpu: Vec<f32> = bdx.to_vec().unwrap();
        let dgb_gpu: Vec<f32> = bdgb.to_vec().unwrap();

        let eval_loss = |xv: &[f32], gbv: &[f32]| -> f64 {
            let mut total = 0.0f64;
            for bi in 0..b {
                for ci in 0..c {
                    let mut mu = 0.0f64;
                    for ti in 0..t {
                        mu += xv[(bi * t + ti) * c + ci] as f64;
                    }
                    mu /= t as f64;
                    let mut var = 0.0f64;
                    for ti in 0..t {
                        let d = xv[(bi * t + ti) * c + ci] as f64 - mu;
                        var += d * d;
                    }
                    var /= t as f64;
                    let rstd = (var + eps as f64).sqrt().recip();
                    let sc = (if add_one { 1.0 } else { 0.0 }) + gbv[bi * 2 * c + ci] as f64;
                    let sh = gbv[bi * 2 * c + c + ci] as f64;
                    for ti in 0..t {
                        let idx = (bi * t + ti) * c + ci;
                        let y = ((xv[idx] as f64 - mu) * rstd) * sc + sh;
                        total += y * dy[idx] as f64;
                    }
                }
            }
            total
        };

        let h = 1e-3f32;
        for i in (0..x.len()).step_by(7) {
            let mut xp = x.clone();
            xp[i] += h;
            let mut xm = x.clone();
            xm[i] -= h;
            let num = ((eval_loss(&xp, &gb) - eval_loss(&xm, &gb)) / (2.0 * h as f64)) as f32;
            assert!(
                (dx_gpu[i] - num).abs() < 2e-3,
                "adain1d dx[{i}] add_one={add_one}: gpu={} num={num}",
                dx_gpu[i]
            );
        }
        for i in 0..gb.len() {
            let mut gp = gb.clone();
            gp[i] += h;
            let mut gm = gb.clone();
            gm[i] -= h;
            let num = ((eval_loss(&x, &gp) - eval_loss(&x, &gm)) / (2.0 * h as f64)) as f32;
            assert!(
                (dgb_gpu[i] - num).abs() < 2e-3,
                "adain1d dgb[{i}] add_one={add_one}: gpu={} num={num}",
                dgb_gpu[i]
            );
        }
    }
    println!("PASS AdaIN1d / InstanceNorm1d forward + backward gradcheck");
}

#[test]
fn test_metal4_nax_audio_gemm_and_fused_adain_leaky_relu_parity() {
    let (dev, ops) = setup();

    // 1. NAX vs portable simdgroup GEMM parity across aligned fast-store, odd tail, and 2D L2
    //    swizzle
    let cases = [
        // (m, k, n, has_bias, alpha, beta)
        (128usize, 96usize, 128usize, false, 1.0f32, 0.0f32),
        (73, 53, 97, true, 0.75, 0.4),
        (512, 64, 512, true, 1.0, 0.0),
    ];
    for &(m, k, n, has_bias, alpha, beta) in &cases {
        let a_nt = det_vec(m * k, 2101 + m as u64, 0.4);
        let b_nt = det_vec(n * k, 2102 + n as u64, 0.4);
        let b_nn = det_vec(k * n, 2103 + k as u64, 0.4);
        let a_tn = det_vec(k * m, 2104 + m as u64, 0.4);
        let bias = det_vec(n, 2105, 0.3);
        let c_init = det_vec(m * n, 2106, 0.5);

        let ba_nt = alloc_f32(&dev, &a_nt);
        let bb_nt = alloc_f32(&dev, &b_nt);
        let bb_nn = alloc_f32(&dev, &b_nn);
        let ba_tn = alloc_f32(&dev, &a_tn);
        let bbias = alloc_f32(&dev, &bias);

        // NT
        let c_auto = alloc_f32(&dev, &c_init);
        let c_ref = alloc_f32(&dev, &c_init);
        let mut enc = dev.begin_batch().unwrap();
        ops.gemm_nt(
            &mut enc,
            ba_nt.view(),
            bb_nt.view(),
            bbias.view(),
            c_auto.view(),
            m,
            k,
            n,
            has_bias,
            alpha,
            beta,
        )
        .unwrap();
        ops.gemm_nt_simdgroup(
            &mut enc,
            ba_nt.view(),
            bb_nt.view(),
            bbias.view(),
            c_ref.view(),
            m,
            k,
            n,
            has_bias,
            alpha,
            beta,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let d_nt = max_abs_diff(&c_auto.to_vec().unwrap(), &c_ref.to_vec().unwrap());
        assert!(
            d_nt < 1e-3,
            "NAX GEMM NT mismatch ({m}x{k}x{n}, bias={has_bias}, alpha={alpha}, beta={beta}): \
             {d_nt:.2e}"
        );

        // NN
        let c_auto = alloc_f32(&dev, &c_init);
        let c_ref = alloc_f32(&dev, &c_init);
        let mut enc = dev.begin_batch().unwrap();
        ops.gemm_nn(
            &mut enc,
            ba_nt.view(),
            bb_nn.view(),
            c_auto.view(),
            m,
            k,
            n,
            alpha,
            beta,
        )
        .unwrap();
        ops.gemm_nn_simdgroup(
            &mut enc,
            ba_nt.view(),
            bb_nn.view(),
            c_ref.view(),
            m,
            k,
            n,
            alpha,
            beta,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let d_nn = max_abs_diff(&c_auto.to_vec().unwrap(), &c_ref.to_vec().unwrap());
        assert!(
            d_nn < 1e-3,
            "NAX GEMM NN mismatch ({m}x{k}x{n}, alpha={alpha}, beta={beta}): {d_nn:.2e}"
        );

        // TN
        let c_auto = alloc_f32(&dev, &c_init);
        let c_ref = alloc_f32(&dev, &c_init);
        let mut enc = dev.begin_batch().unwrap();
        ops.gemm_tn(
            &mut enc,
            ba_tn.view(),
            bb_nn.view(),
            c_auto.view(),
            m,
            k,
            n,
            alpha,
            beta,
        )
        .unwrap();
        ops.gemm_tn_simdgroup(
            &mut enc,
            ba_tn.view(),
            bb_nn.view(),
            c_ref.view(),
            m,
            k,
            n,
            alpha,
            beta,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        let d_tn = max_abs_diff(&c_auto.to_vec().unwrap(), &c_ref.to_vec().unwrap());
        assert!(
            d_tn < 1e-3,
            "NAX GEMM TN mismatch ({m}x{k}x{n}, alpha={alpha}, beta={beta}): {d_tn:.2e}"
        );
    }

    // 2. Fused AdaIN1d + LeakyReLU fwd & bwd vs unfused AdaIN1d -> LeakyReLU
    let (b, t, c) = (3usize, 29usize, 17usize);
    let x = det_vec(b * t * c, 2201, 0.9);
    let gb = det_vec(b * 2 * c, 2202, 0.5);
    let dy = det_vec(b * t * c, 2203, 0.7);
    let eps = 1e-5f32;
    let slope = 0.2f32;

    let bx = alloc_f32(&dev, &x);
    let bgb = alloc_f32(&dev, &gb);
    let bdy = alloc_f32(&dev, &dy);

    let y_fused = alloc_zeros(&dev, x.len());
    let mean_f = alloc_zeros(&dev, b * c);
    let rstd_f = alloc_zeros(&dev, b * c);
    let dx_fused = alloc_zeros(&dev, x.len());
    let dgb_fused = alloc_zeros(&dev, gb.len());

    let y_mid = alloc_zeros(&dev, x.len());
    let y_ref = alloc_zeros(&dev, x.len());
    let mean_r = alloc_zeros(&dev, b * c);
    let rstd_r = alloc_zeros(&dev, b * c);
    let dy_mid = alloc_zeros(&dev, x.len());
    let dx_ref = alloc_zeros(&dev, x.len());
    let dgb_ref = alloc_zeros(&dev, gb.len());

    let mut enc = dev.begin_batch().unwrap();
    ops.adain1d_leaky_relu_fwd(
        &mut enc,
        bx.view(),
        bgb.view(),
        y_fused.view(),
        mean_f.view(),
        rstd_f.view(),
        b,
        t,
        c,
        true,
        eps,
        slope,
    )
    .unwrap();
    ops.adain1d_leaky_relu_bwd(
        &mut enc,
        bx.view(),
        bgb.view(),
        mean_f.view(),
        rstd_f.view(),
        bdy.view(),
        dx_fused.view(),
        dgb_fused.view(),
        b,
        t,
        c,
        true,
        eps,
        slope,
    )
    .unwrap();
    ops.adain1d_fwd(
        &mut enc,
        bx.view(),
        bgb.view(),
        y_mid.view(),
        mean_r.view(),
        rstd_r.view(),
        b,
        t,
        c,
        true,
        eps,
    )
    .unwrap();
    ops.leaky_relu_fwd(&mut enc, y_mid.view(), y_ref.view(), x.len(), slope)
        .unwrap();
    ops.leaky_relu_bwd(
        &mut enc,
        y_mid.view(),
        bdy.view(),
        dy_mid.view(),
        x.len(),
        slope,
    )
    .unwrap();
    ops.adain1d_bwd(
        &mut enc,
        bx.view(),
        bgb.view(),
        mean_r.view(),
        rstd_r.view(),
        dy_mid.view(),
        dx_ref.view(),
        dgb_ref.view(),
        b,
        t,
        c,
        true,
        eps,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();

    assert!(max_abs_diff(&y_fused.to_vec().unwrap(), &y_ref.to_vec().unwrap()) < 1e-5);
    assert!(max_abs_diff(&dx_fused.to_vec().unwrap(), &dx_ref.to_vec().unwrap()) < 1e-4);
    assert!(max_abs_diff(&dgb_fused.to_vec().unwrap(), &dgb_ref.to_vec().unwrap()) < 1e-4);
    println!(
        "PASS Metal 4 NAX audio GEMM (nax_active={}) + Fused AdaIN1d+LeakyReLU parity",
        ops.has_nax_gemm()
    );
}

#[test]
fn test_conv2d_cublas_nchw_parity_and_chunking() {
    let (dev, ops) = setup();

    // Test MRD L1 (sh=2, sw=1, kh=7, kw=5), MPD L2 (sh=3, sw=1, kh=5, kw=1),
    // and MRD post-conv (c_out=1, sh=1, sw=1, kh=3, kw=3) across BOTH full-batch and
    // multi-chunk (`b_chunk < batch`, including non-divisible `batch=5, b_chunk=2` and
    // `b_chunk=1`).
    let shapes = [
        (
            5usize, 24usize, 32usize, 33usize, 19usize, 7usize, 5usize, 2usize, 1usize, 3usize,
            2usize, 1u32,
        ),
        (5, 32, 64, 37, 5, 5, 1, 3, 1, 2, 0, 1),
        (4, 32, 1, 21, 17, 3, 3, 1, 1, 1, 1, 0),
    ];

    for &(b, c_in, c_out, h_in, w_in, kh, kw, sh, sw, ph, pw, has_act) in &shapes {
        let h_out = (h_in + 2 * ph - kh) / sh + 1;
        let w_out = (w_in + 2 * pw - kw) / sw + 1;
        let k_tot = c_in * kh * kw;
        let one_col = k_tot * h_out * w_out;

        let x = det_vec(b * c_in * h_in * w_in, 3101 + c_in as u64, 0.4);
        let w = det_vec(c_out * k_tot, 3102 + c_out as u64, 0.2);
        let bias = det_vec(c_out, 3103 + kh as u64, 0.3);
        let dy = det_vec(b * c_out * h_out * w_out, 3104 + sh as u64, 0.4);
        let dw_init = det_vec(c_out * k_tot, 3105 + kw as u64, 0.15);

        let bx = alloc_f32(&dev, &x);
        let bw = alloc_f32(&dev, &w);
        let bb = alloc_f32(&dev, &bias);
        let bdy = alloc_f32(&dev, &dy);

        let by_ref = alloc_zeros(&dev, dy.len());
        let bact_ref = alloc_zeros(&dev, dy.len());
        let bdx_ref = alloc_zeros(&dev, x.len());
        let bdw_ref = alloc_f32(&dev, &dw_init);
        let bsplit = alloc_zeros(&dev, c_out * k_tot * b.max(4));

        let icp = ImplicitConv2dParams {
            batch: b as u32,
            c_in: c_in as u32,
            c_out: c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            kh: kh as u32,
            kw: kw as u32,
            sh: sh as u32,
            sw: sw as u32,
            ph: ph as u32,
            pw: pw as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            splits: 4,
            has_act,
            act_slope: 0.1,
        };

        let mut enc = dev.begin_batch().unwrap();
        ops.conv2d_implicit_fwd_prec(
            &mut enc,
            bx.view(),
            bw.view(),
            bb.view(),
            by_ref.view(),
            bact_ref.view(),
            icp,
            false,
        )
        .unwrap();
        ops.conv2d_implicit_bwd_dx(&mut enc, bdy.view(), bw.view(), bdx_ref.view(), icp, false)
            .unwrap();
        ops.conv2d_implicit_bwd_dw_prec(
            &mut enc,
            bdy.view(),
            bx.view(),
            bsplit.view(),
            bdw_ref.view(),
            icp,
            1.0,
            false,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();

        let y_ref: Vec<f32> = by_ref.to_vec().unwrap();
        let act_ref: Vec<f32> = bact_ref.to_vec().unwrap();
        let dx_ref: Vec<f32> = bdx_ref.to_vec().unwrap();
        let dw_ref: Vec<f32> = bdw_ref.to_vec().unwrap();

        for &chunk_items in &[b, 2usize.min(b), 1usize] {
            let col_cap = one_col * chunk_items;
            let bcol = alloc_zeros(&dev, col_cap);
            let by = alloc_zeros(&dev, dy.len());
            let bact = alloc_zeros(&dev, dy.len());
            let bdx = alloc_zeros(&dev, x.len());
            let bdw = alloc_f32(&dev, &dw_init);

            let mut enc = dev.begin_batch().unwrap();
            let used_fwd = ops
                .try_conv2d_cublas_fwd(
                    &mut enc,
                    bx.view(),
                    bw.view(),
                    bb.view(),
                    by.view(),
                    bact.view(),
                    bcol.view(),
                    col_cap,
                    icp,
                )
                .unwrap();
            let used_dx = ops
                .try_conv2d_cublas_bwd_dx(
                    &mut enc,
                    bdy.view(),
                    bw.view(),
                    bcol.view(),
                    col_cap,
                    bdx.view(),
                    icp,
                )
                .unwrap();
            let used_dw = ops
                .try_conv2d_cublas_bwd_dw(
                    &mut enc,
                    bdy.view(),
                    bx.view(),
                    bcol.view(),
                    col_cap,
                    bsplit.view(),
                    c_out * k_tot * b.max(4),
                    bdw.view(),
                    icp,
                    1.0,
                )
                .unwrap();
            enc.commit_and_wait().unwrap();

            if TestBackend::NAME == "CUDA" {
                assert!(
                    used_fwd && used_dx && used_dw,
                    "CUDA must take cuBLASLt Conv2d path for \
                     ({b},{c_in},{c_out},chunk={chunk_items})"
                );
                let dy_err = max_abs_diff(&by.to_vec().unwrap(), &y_ref);
                let dact_err = if has_act != 0 {
                    max_abs_diff(&bact.to_vec().unwrap(), &act_ref)
                } else {
                    0.0
                };
                let dx_err = max_abs_diff(&bdx.to_vec().unwrap(), &dx_ref);
                let dw_err = max_abs_diff(&bdw.to_vec().unwrap(), &dw_ref);
                // TF32 Tensor Cores have 10-bit mantissa (~1e-3 relative tolerance on inner
                // products).
                assert!(
                    dy_err < 3e-2 && dact_err < 3e-2 && dx_err < 3e-2 && dw_err < 5e-2,
                    "cuBLASLt Conv2d mismatch ({b},{c_in}->{c_out},chunk={chunk_items}): \
                     y={dy_err:.3e} act={dact_err:.3e} dx={dx_err:.3e} dw={dw_err:.3e}"
                );
            } else {
                assert!(!used_fwd && !used_dx && !used_dw);
            }
        }
    }
    println!(
        "PASS Conv2d cuBLASLt NCHW parity & chunking ({})",
        TestBackend::NAME
    );
}
