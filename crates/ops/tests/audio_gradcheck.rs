//! Real-GPU finite-difference & adjoint gradient conformance tests for Stage-D `SharedAudioOps`
//! (`clade:RFC-146`, `clade:DES-481`), running on both Apple Metal and NVIDIA CUDA.
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    Conv1dDwParams, Im2Col1dParams, Im2Col2dParams, LengthRegParams, SharedAudioOps, TrainBackend,
    VocosHeadParams,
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
    assert!(
        (ip_c - ip_a).abs() / ip_c.abs().max(1.0) < 1e-4,
        "GEMM dA mismatch: {ip_c} vs {ip_a}"
    );
    assert!(
        (ip_c - ip_b).abs() / ip_c.abs().max(1.0) < 1e-4,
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
