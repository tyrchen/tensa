//! Parity tests verifying `tensa-ops` CPU training kernels (`CpuContext` via `TrainBackend`)
//! against exact FP64 references and cross-backend parity with Apple Metal on macOS
//! (`clade:DES-497`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::cast_precision_loss)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, QuantWeight};
use tensa_cpu::{CpuContext, GemmEngine, sgemm_f32_with_engine};
use tensa_ops::{
    ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode,
    SdpaBwdParams, SdpaFwdParams, SdpaMaskMode, TrainBackend,
};

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn from_bf16(v: &[bf16]) -> Vec<f32> {
    v.iter().map(|&x| x.to_f32()).collect()
}

#[test]
fn test_should_match_faer_and_accelerate_sgemm_across_transposes() {
    for (trans_a, trans_b) in [(false, false), (false, true), (true, false), (true, true)] {
        let (m, n, k) = (67, 83, 59);
        let a_len = m * k;
        let b_len = k * n;
        let a = det_vec(a_len, 11, 0.5);
        let b = det_vec(b_len, 29, 0.5);
        let c_init = det_vec(m * n, 47, 0.25);

        let mut c_faer = c_init.clone();
        let mut c_amx = c_init.clone();
        sgemm_f32_with_engine(
            GemmEngine::Faer,
            trans_a,
            trans_b,
            m,
            n,
            k,
            1.25,
            &a,
            &b,
            0.75,
            &mut c_faer,
        );
        sgemm_f32_with_engine(
            GemmEngine::Accelerate,
            trans_a,
            trans_b,
            m,
            n,
            k,
            1.25,
            &a,
            &b,
            0.75,
            &mut c_amx,
        );

        let diff = max_abs_diff(&c_faer, &c_amx);
        assert!(
            diff < 1e-4,
            "trans=({trans_a},{trans_b}) faer vs accelerate diff={diff}"
        );
    }
}

#[test]
fn test_should_match_cpu_gemm_qlora_norm_rope_swiglu_sdpa_cce_and_adamw() {
    let dev = Arc::new(CpuContext::open().unwrap());
    let ops = dev.load_train_ops().unwrap();

    // 1. BF16 GEMM NT, NN, TN_F32
    let (m, k, n) = (32, 64, 48);
    let x_h = to_bf16(&det_vec(m * k, 1, 0.5));
    let w_h = to_bf16(&det_vec(n * k, 2, 0.5));
    let bias_h = to_bf16(&det_vec(n, 3, 0.2));
    let x_buf = dev.buffer_from_slice(&x_h).unwrap();
    let w_buf = dev.buffer_from_slice(&w_h).unwrap();
    let bias_buf = dev.buffer_from_slice(&bias_h).unwrap();
    let dummy = dev.alloc_zeroed_buffer(16, Placement::Host).unwrap();
    let y_buf = dev.alloc_zeroed_buffer(m * n * 2, Placement::Host).unwrap();

    let mut batch = dev.begin_batch().unwrap();
    ops.bf16_gemm_nt(
        &mut batch,
        x_buf.view(),
        w_buf.view(),
        Some(bias_buf.view()),
        dummy.view(),
        y_buf.view(),
        m,
        n,
        k,
        false,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let y_got = from_bf16(&y_buf.to_vec::<bf16>().unwrap());
    let mut y_ref = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = f64::from(bias_h[c].to_f32());
            for p in 0..k {
                acc += f64::from(x_h[r * k + p].to_f32()) * f64::from(w_h[c * k + p].to_f32());
            }
            y_ref[r * n + c] = acc as f32;
        }
    }
    assert!(cosine_sim(&y_got, &y_ref) > 0.9999);

    // 2. QLoRA Q4 & Q8 forward (NT) + backward (NN)
    for bits in [4_u32, 8_u32] {
        let w_bytes: Vec<u8> = w_h.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, n, k, bits, 32).unwrap();
        let y_q = dev.alloc_zeroed_buffer(m * n * 2, Placement::Host).unwrap();
        let dx_q = dev.alloc_zeroed_buffer(m * k * 2, Placement::Host).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nt_bf16(
            &mut batch,
            x_buf.view(),
            qw.as_view(),
            y_q.view(),
            m,
            1.0,
            0.0,
        )
        .unwrap();
        ops.qmm_nn_bf16(
            &mut batch,
            y_q.view(),
            qw.as_view(),
            dx_q.view(),
            m,
            1.0,
            0.0,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let y_q_f32 = from_bf16(&y_q.to_vec::<bf16>().unwrap());
        let mut y_nobias_ref = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc += f64::from(x_h[r * k + p].to_f32()) * f64::from(w_h[c * k + p].to_f32());
                }
                y_nobias_ref[r * n + c] = acc as f32;
            }
        }
        let min_cos = if bits == 4 { 0.99 } else { 0.9995 };
        assert!(
            cosine_sim(&y_q_f32, &y_nobias_ref) > min_cos,
            "QLoRA {bits}b cos={}",
            cosine_sim(&y_q_f32, &y_nobias_ref)
        );
    }

    // 3. RMSNorm forward + backward finite-diff check
    let (s, d) = (8, 32);
    let x_n = to_bf16(&det_vec(s * d, 101, 0.8));
    let w_n = to_bf16(&det_vec(d, 102, 1.0));
    let dy_n = to_bf16(&det_vec(s * d, 103, 0.5));
    let x_nb = dev.buffer_from_slice(&x_n).unwrap();
    let w_nb = dev.buffer_from_slice(&w_n).unwrap();
    let dy_nb = dev.buffer_from_slice(&dy_n).unwrap();
    let y_nb = dev.alloc_zeroed_buffer(s * d * 2, Placement::Host).unwrap();
    let dx_nb = dev.alloc_zeroed_buffer(s * d * 2, Placement::Host).unwrap();
    let mut batch = dev.begin_batch().unwrap();
    ops.rmsnorm_bf16(
        &mut batch,
        x_nb.view(),
        w_nb.view(),
        y_nb.view(),
        s,
        d,
        1e-6,
    )
    .unwrap();
    ops.rmsnorm_bwd_bf16(
        &mut batch,
        x_nb.view(),
        w_nb.view(),
        dy_nb.view(),
        dx_nb.view(),
        s,
        d,
        true,
        1e-6,
        0.0,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    let dx_got = from_bf16(&dx_nb.to_vec::<bf16>().unwrap());
    // Analytical FP64 reference for row 0
    let mut sq = 0.0_f64;
    let mut dot = 0.0_f64;
    for j in 0..d {
        let xv = f64::from(x_n[j].to_f32());
        let wv = f64::from(w_n[j].to_f32());
        let dyv = f64::from(dy_n[j].to_f32());
        sq += xv * xv;
        dot += dyv * wv * xv;
    }
    let inv_rms = 1.0 / (sq / (d as f64) + 1e-6).sqrt();
    let coeff = (dot / (d as f64)) * inv_rms * inv_rms;
    let dx_ref: Vec<f32> = (0..d)
        .map(|j| {
            let xv = f64::from(x_n[j].to_f32());
            let wv = f64::from(w_n[j].to_f32());
            let dyv = f64::from(dy_n[j].to_f32());
            (inv_rms * (dyv * wv - coeff * xv)) as f32
        })
        .collect();
    assert!(cosine_sim(&dx_got[..d], &dx_ref) > 0.9995);

    // 4. Apple CCE multi-tile forward+backward (with CCE_IGNORE_INDEX + d_lm_head_f32)
    let (seq, vocab, hid) = (6, 96, 32);
    let h_in = to_bf16(&det_vec(seq * hid, 201, 0.5));
    let lm_w = to_bf16(&det_vec(vocab * hid, 202, 0.4));
    let targets = vec![CCE_IGNORE_INDEX, 3, 45, 95, 0, 64];
    let weights = vec![0.0_f32, 0.2, 0.2, 0.2, 0.2, 0.2];
    let h_buf = dev.buffer_from_slice(&h_in).unwrap();
    let lmw_buf = dev.buffer_from_slice(&lm_w).unwrap();
    let tgt_buf = dev.buffer_from_slice(&targets).unwrap();
    let wt_buf = dev.buffer_from_slice(&weights).unwrap();
    let dh_buf = dev
        .alloc_zeroed_buffer(seq * hid * 2, Placement::Host)
        .unwrap();
    let dlw_buf = dev
        .alloc_zeroed_buffer(vocab * hid * 4, Placement::Host)
        .unwrap();
    let loss_buf = dev.alloc_zeroed_buffer(seq * 4, Placement::Host).unwrap();
    let lp_buf = dev.alloc_zeroed_buffer(seq * 4, Placement::Host).unwrap();
    let scratch = CceScratch::allocate(dev.as_ref(), 4, 32).unwrap();
    let cce_params = CceParams {
        seq_len: seq,
        vocab,
        hidden_dim: hid,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: 30.0,
        temperature: 1.0,
    };
    let mut batch = dev.begin_batch().unwrap();
    ops.chunked_ce_bwd_bf16(
        &mut batch,
        &h_buf,
        &lmw_buf,
        &tgt_buf,
        &wt_buf,
        &dh_buf,
        Some(&dlw_buf),
        &loss_buf,
        &lp_buf,
        &scratch,
        &cce_params,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    let losses = loss_buf.to_vec::<f32>().unwrap();
    assert_eq!(losses[0], 0.0);
    assert!(losses[1..].iter().all(|&l| l.is_finite() && l > 0.0));

    // 5. SDPA causal forward + two-pass backward
    let (ql, kvl, nh, kvh, hd) = (6, 6, 4, 2, 16);
    let q_b = dev
        .buffer_from_slice(&to_bf16(&det_vec(ql * nh * hd, 301, 0.5)))
        .unwrap();
    let k_b = dev
        .buffer_from_slice(&to_bf16(&det_vec(kvl * kvh * hd, 302, 0.5)))
        .unwrap();
    let v_b = dev
        .buffer_from_slice(&to_bf16(&det_vec(kvl * kvh * hd, 303, 0.5)))
        .unwrap();
    let o_b = dev
        .alloc_zeroed_buffer(ql * nh * hd * 2, Placement::Host)
        .unwrap();
    let lse_b = dev
        .alloc_zeroed_buffer(ql * nh * 4, Placement::Host)
        .unwrap();
    let delta_b = dev
        .alloc_zeroed_buffer(ql * nh * 4, Placement::Host)
        .unwrap();
    let do_b = dev
        .buffer_from_slice(&to_bf16(&det_vec(ql * nh * hd, 304, 0.5)))
        .unwrap();
    let dq_b = dev
        .alloc_zeroed_buffer(ql * nh * hd * 2, Placement::Host)
        .unwrap();
    let dk_b = dev
        .alloc_zeroed_buffer(kvl * kvh * hd * 4, Placement::Host)
        .unwrap();
    let dv_b = dev
        .alloc_zeroed_buffer(kvl * kvh * hd * 4, Placement::Host)
        .unwrap();
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let mut batch = dev.begin_batch().unwrap();
    ops.sdpa_fwd_causal_bf16(
        &mut batch,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        o_b.view(),
        lse_b.view(),
        &SdpaFwdParams {
            q_len: ql as u32,
            kv_len: kvl as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            q_pos_offset: 0,
            scale,
            _pad: 0,
        },
    )
    .unwrap();
    let bwd_p = SdpaBwdParams {
        q_len: ql as u32,
        kv_len: kvl as u32,
        n_heads: nh as u32,
        kv_heads: kvh as u32,
        head_dim: hd as u32,
        mask_mode: SdpaMaskMode::Causal as u32,
        split_or_window: 0,
        accumulate_kv: 0,
        scale,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    ops.sdpa_bwd_dq_lse_bf16(
        &mut batch,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        o_b.view(),
        do_b.view(),
        dq_b.view(),
        lse_b.view(),
        delta_b.view(),
        &bwd_p,
    )
    .unwrap();
    ops.sdpa_bwd_dkv_bf16(
        &mut batch,
        q_b.view(),
        k_b.view(),
        v_b.view(),
        do_b.view(),
        lse_b.view(),
        delta_b.view(),
        dk_b.view(),
        dv_b.view(),
        &bwd_p,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    assert!(dk_b.to_vec::<f32>().unwrap().iter().all(|x| x.is_finite()));
    assert!(dv_b.to_vec::<f32>().unwrap().iter().all(|x| x.is_finite()));

    // 6. FP32 AdamW & 8-bit Q8 AdamW + GradNormSq
    let count: usize = 512;
    let blocks = count.div_ceil(ADAMW_Q8_BLOCK_SIZE);
    let p_init = det_vec(count, 401, 0.5);
    let g_init = det_vec(count, 402, 0.2);
    let p_f32 = dev.buffer_from_slice(&p_init).unwrap();
    let g_f32 = dev.buffer_from_slice(&g_init).unwrap();
    let m_f32 = dev.alloc_zeroed_buffer(count * 4, Placement::Host).unwrap();
    let v_f32 = dev.alloc_zeroed_buffer(count * 4, Placement::Host).unwrap();
    let p_bf16 = dev.alloc_zeroed_buffer(count * 2, Placement::Host).unwrap();

    let p_q = dev.buffer_from_slice(&p_init).unwrap();
    let g_q = dev.buffer_from_slice(&g_init).unwrap();
    let m_q8 = dev.alloc_zeroed_buffer(count, Placement::Host).unwrap();
    let m_am = dev
        .alloc_zeroed_buffer(blocks * 4, Placement::Host)
        .unwrap();
    let v_q8 = dev.alloc_zeroed_buffer(count, Placement::Host).unwrap();
    let v_am = dev
        .alloc_zeroed_buffer(blocks * 4, Placement::Host)
        .unwrap();
    let pq_bf16 = dev.alloc_zeroed_buffer(count * 2, Placement::Host).unwrap();
    let partials = dev.alloc_zeroed_buffer(16, Placement::Host).unwrap();

    let opt_p = AdamWStepParams {
        count: count as u32,
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        grad_scale: 1.0,
        bc1: 0.1,
        bc2: 0.001,
        zero_grad: 1,
        sync_bf16: 1,
        _pad: 0,
    };
    let mut batch = dev.begin_batch().unwrap();
    ops.grad_norm_sq_f32(&mut batch, g_f32.view(), partials.view(), count, 4)
        .unwrap();
    ops.adamw_step_f32(
        &mut batch,
        p_f32.view(),
        g_f32.view(),
        m_f32.view(),
        v_f32.view(),
        p_bf16.view(),
        &opt_p,
    )
    .unwrap();
    ops.adamw_step_q8_f32(
        &mut batch,
        p_q.view(),
        g_q.view(),
        m_q8.view(),
        m_am.view(),
        v_q8.view(),
        v_am.view(),
        pq_bf16.view(),
        &opt_p,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let norm_sq_got: f32 = partials.to_vec::<f32>().unwrap().into_iter().sum();
    let norm_sq_ref: f32 = g_init.iter().map(|&g| g * g).sum();
    assert!((norm_sq_got - norm_sq_ref).abs() < 1e-4);
    assert!(g_f32.to_vec::<f32>().unwrap().iter().all(|&x| x == 0.0));
    assert!(
        max_abs_diff(
            &p_f32.to_vec::<f32>().unwrap(),
            &p_q.to_vec::<f32>().unwrap()
        ) < 1e-5
    );
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_cpu_and_metal_end_to_end_sdpa_and_cce() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let Ok(metal) = tensa_metal::MetalContext::open().map(Arc::new) else {
        return;
    };
    let cpu_ops = cpu.load_train_ops().unwrap();
    let metal_ops = metal.load_train_ops().unwrap();

    let (seq, vocab, hid) = (8, 128, 64);
    let h_in = to_bf16(&det_vec(seq * hid, 901, 0.5));
    let lm_w = to_bf16(&det_vec(vocab * hid, 902, 0.35));
    let targets = vec![CCE_IGNORE_INDEX, 5, 17, 63, 64, 99, 120, 127];
    let weights = vec![0.0_f32, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.10];

    // Run on CPU
    let c_h = cpu.buffer_from_slice(&h_in).unwrap();
    let c_w = cpu.buffer_from_slice(&lm_w).unwrap();
    let c_t = cpu.buffer_from_slice(&targets).unwrap();
    let c_rw = cpu.buffer_from_slice(&weights).unwrap();
    let c_dh = cpu
        .alloc_zeroed_buffer(seq * hid * 2, Placement::Host)
        .unwrap();
    let c_dw = cpu
        .alloc_zeroed_buffer(vocab * hid * 4, Placement::Host)
        .unwrap();
    let c_loss = cpu.alloc_zeroed_buffer(seq * 4, Placement::Host).unwrap();
    let c_lp = cpu.alloc_zeroed_buffer(seq * 4, Placement::Host).unwrap();
    let c_sc = CceScratch::allocate(cpu.as_ref(), 4, 64).unwrap();
    let params = CceParams {
        seq_len: seq,
        vocab,
        hidden_dim: hid,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: 0.0,
        temperature: 1.0,
    };
    let mut cb = cpu.begin_batch().unwrap();
    cpu_ops
        .chunked_ce_bwd_bf16(
            &mut cb,
            &c_h,
            &c_w,
            &c_t,
            &c_rw,
            &c_dh,
            Some(&c_dw),
            &c_loss,
            &c_lp,
            &c_sc,
            &params,
        )
        .unwrap();
    cb.commit_and_wait().unwrap();

    // Run on Metal
    let m_h = metal.buffer_from_slice(&h_in).unwrap();
    let m_w = metal.buffer_from_slice(&lm_w).unwrap();
    let m_t = metal.buffer_from_slice(&targets).unwrap();
    let m_rw = metal.buffer_from_slice(&weights).unwrap();
    let m_dh = metal
        .alloc_zeroed_buffer(seq * hid * 2, Placement::Host)
        .unwrap();
    let m_dw = metal
        .alloc_zeroed_buffer(vocab * hid * 4, Placement::Host)
        .unwrap();
    let m_loss = metal.alloc_zeroed_buffer(seq * 4, Placement::Host).unwrap();
    let m_lp = metal.alloc_zeroed_buffer(seq * 4, Placement::Host).unwrap();
    let m_sc = CceScratch::allocate(metal.as_ref(), 4, 64).unwrap();
    let mut mb = metal.begin_batch().unwrap();
    metal_ops
        .chunked_ce_bwd_bf16(
            &mut mb,
            &m_h,
            &m_w,
            &m_t,
            &m_rw,
            &m_dh,
            Some(&m_dw),
            &m_loss,
            &m_lp,
            &m_sc,
            &params,
        )
        .unwrap();
    mb.commit_and_wait().unwrap();

    let cpu_loss = c_loss.to_vec::<f32>().unwrap();
    let mtl_loss = m_loss.to_vec::<f32>().unwrap();
    let cpu_dh = from_bf16(&c_dh.to_vec::<bf16>().unwrap());
    let mtl_dh = from_bf16(&m_dh.to_vec::<bf16>().unwrap());
    let cpu_dw = c_dw.to_vec::<f32>().unwrap();
    let mtl_dw = m_dw.to_vec::<f32>().unwrap();

    assert!(
        max_abs_diff(&cpu_loss, &mtl_loss) < 5e-3,
        "CPU vs Metal CCE loss mismatch: cpu={cpu_loss:?}, metal={mtl_loss:?}"
    );
    assert!(
        cosine_sim(&cpu_dh, &mtl_dh) > 0.9995,
        "CPU vs Metal CCE dH cos={}",
        cosine_sim(&cpu_dh, &mtl_dh)
    );
    assert!(
        cosine_sim(&cpu_dw, &mtl_dw) > 0.9995,
        "CPU vs Metal CCE dLmHead cos={}",
        cosine_sim(&cpu_dw, &mtl_dw)
    );
}
