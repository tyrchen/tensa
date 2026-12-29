//! End-to-end parity & memory-ceiling verification for 2-Pass 1 MiB Chunked Top-K KL Distillation
//! and Teacher Top-K Extraction (`clade:DES-545` §2.3 #2, D3; `clade:PLAN-125` PR-4.1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, Result};
use tensa_cpu::CpuContext;
use tensa_ops::{CceScratch, ChunkedKlParams, DISTILL_IGNORE_ID, DistillScratch, TrainBackend};

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn det_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1_u32 << 31) as f32);
        out.push((u - 0.5) * 2.0 * scale);
    }
    out
}

fn softcap_f64(z: f64, cap: f64) -> f64 {
    if cap <= 0.0 {
        z
    } else {
        cap * (z / cap).tanh()
    }
}

fn softcap_deriv_f64(z: f64, cap: f64) -> f64 {
    if cap <= 0.0 {
        1.0
    } else {
        let t = (z / cap).tanh();
        (1.0 - t * t).max(0.0)
    }
}

fn upload_bf16<B: Backend>(dev: &B, data: &[f32]) -> Result<B::Buffer> {
    let vals: Vec<bf16> = data.iter().map(|&v| bf16::from_f32(v)).collect();
    dev.buffer_from_slice(&vals)
}

fn upload_f32<B: Backend>(dev: &B, data: &[f32]) -> Result<B::Buffer> {
    dev.buffer_from_slice(data)
}

fn upload_u32<B: Backend>(dev: &B, data: &[u32]) -> Result<B::Buffer> {
    dev.buffer_from_slice(data)
}

fn read_f32<B: Backend>(dev: &B, buf: &B::Buffer, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0_u8; n * 4];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_bf16_as_f32<B: Backend>(dev: &B, buf: &B::Buffer, n: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0_u8; n * 2];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect())
}

fn read_u32<B: Backend>(dev: &B, buf: &B::Buffer, n: usize) -> Result<Vec<u32>> {
    let mut raw = vec![0_u8; n * 4];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

fn run_distill_parity<B: TrainBackend>(dev: &Arc<B>) -> Result<()> {
    let train_ops = dev.load_train_ops()?;
    let distill_ops = dev.load_distill_ops()?;

    // Verify default 1 MiB scratch ceiling
    let default_cce = CceScratch::with_defaults(dev.as_ref())?;
    let default_dist = DistillScratch::with_defaults(dev.as_ref())?;
    assert!(
        default_cce.memory_bytes() + default_dist.memory_bytes() <= 2 * 1024 * 1024,
        "default distill scratch exceeded 2 MiB: {} bytes",
        default_cce.memory_bytes() + default_dist.memory_bytes()
    );

    // Use small chunk_s=4, chunk_v=37 to force multi-tile sweeps over S=9, V_student=131,
    // V_teacher=149
    let cce_scratch = CceScratch::allocate(dev.as_ref(), 4, 37)?;
    let dist_scratch = DistillScratch::allocate(dev.as_ref(), 4)?;

    let s = 9_usize;
    let d = 32_usize;
    let v_student = 131_usize;
    let v_teacher = 149_usize;
    let top_k = 16_usize;
    let temperature = 2.0_f32;
    let softcap = 15.0_f32;

    // Quantize inputs to BF16 first so FP64 reference sees identical BF16 operands
    let h_s_f32: Vec<f32> = det_vec(101, s * d, 0.7)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let w_s_f32: Vec<f32> = det_vec(102, v_student * d, 0.5)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let h_t_f32: Vec<f32> = det_vec(103, s * d, 0.7)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let w_t_f32: Vec<f32> = det_vec(104, v_teacher * d, 0.5)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();

    // Generic VocabIndexMap: map teacher IDs 0..120 -> student IDs (id + 5) % v_student, rest
    // unmapped
    let t2s_map: Vec<u32> = (0..v_teacher)
        .map(|i| {
            if i < 120 {
                ((i + 5) % v_student) as u32
            } else {
                DISTILL_IGNORE_ID
            }
        })
        .collect();

    // Generic SubspaceWeightTable: boost selected token IDs 2.5x
    let subspace_w: Vec<f32> = (0..v_student)
        .map(|v| if v % 7 == 0 { 2.5 } else { 1.0 })
        .collect();

    // Row weights: mask out token 3 and 7 (simulating prompt tokens)
    let row_weights: Vec<f32> = (0..s)
        .map(|r| if r == 3 || r == 7 { 0.0 } else { 1.0 / 7.0 })
        .collect();

    let h_s_buf = upload_bf16(dev.as_ref(), &h_s_f32)?;
    let w_s_buf = upload_bf16(dev.as_ref(), &w_s_f32)?;
    let h_t_buf = upload_bf16(dev.as_ref(), &h_t_f32)?;
    let w_t_buf = upload_bf16(dev.as_ref(), &w_t_f32)?;
    let map_buf = upload_u32(dev.as_ref(), &t2s_map)?;
    let sub_buf = upload_f32(dev.as_ref(), &subspace_w)?;
    let rw_buf = upload_f32(dev.as_ref(), &row_weights)?;

    let topk_probs_buf = dev.alloc_zeroed_buffer(s * top_k * 4, Placement::Device)?;
    let topk_ids_buf = dev.alloc_zeroed_buffer(s * top_k * 4, Placement::Device)?;
    let d_hidden_buf = dev.alloc_zeroed_buffer(s * d * 2, Placement::Device)?;
    let d_lm_head_buf = dev.alloc_zeroed_buffer(v_student * d * 4, Placement::Device)?;
    let loss_out_buf = dev.alloc_zeroed_buffer(s * 4, Placement::Device)?;

    let mut batch = dev.begin_batch()?;
    // 1. Extract teacher Top-K via 1 MiB chunked teacher sweep with VocabIndexMap remapping
    distill_ops.chunked_teacher_topk_bf16(
        &train_ops,
        &mut batch,
        &h_t_buf,
        &w_t_buf,
        &topk_probs_buf,
        &topk_ids_buf,
        Some((&map_buf, v_teacher)),
        &cce_scratch,
        &dist_scratch,
        s,
        v_teacher,
        d,
        top_k,
        temperature,
        softcap,
        true,
    )?;
    // 2. Run 2-Pass 1 MiB Chunked Top-K KL forward + backward
    let kl_params = ChunkedKlParams {
        seq_len: s,
        vocab: v_student,
        hidden_dim: d,
        top_k,
        temperature,
        softcap,
        scale_by_t2: true,
        accumulate_d_hidden: false,
    };
    distill_ops.chunked_topk_kl_bwd_bf16(
        &train_ops,
        &mut batch,
        &h_s_buf,
        &w_s_buf,
        &topk_ids_buf,
        &topk_probs_buf,
        &rw_buf,
        Some(&sub_buf),
        &d_hidden_buf,
        Some(&d_lm_head_buf),
        &loss_out_buf,
        &cce_scratch,
        &dist_scratch,
        &kl_params,
    )?;
    batch.commit_and_wait()?;

    let got_tids = read_u32(dev.as_ref(), &topk_ids_buf, s * top_k)?;
    let got_tprobs = read_f32(dev.as_ref(), &topk_probs_buf, s * top_k)?;
    let got_loss = read_f32(dev.as_ref(), &loss_out_buf, s)?;
    let got_dh = read_bf16_as_f32(dev.as_ref(), &d_hidden_buf, s * d)?;
    let got_dw = read_f32(dev.as_ref(), &d_lm_head_buf, v_student * d)?;

    // Exact FP64 dense reference on extracted teacher (tids, tprobs)
    let t = f64::from(temperature);
    let cap = f64::from(softcap);
    let mut ref_loss = vec![0.0_f32; s];
    let mut ref_dh = vec![0.0_f64; s * d];
    let mut ref_dw = vec![0.0_f64; v_student * d];

    // Also verify extracted teacher Top-K sum to ~1.0 (renormalize_topk = true)
    for r in 0..s {
        let p_sum: f32 = got_tprobs[r * top_k..(r + 1) * top_k].iter().sum();
        assert!(
            (p_sum - 1.0).abs() < 1e-4,
            "row {r} renormalized top-k prob sum = {p_sum}"
        );
    }

    for r in 0..s {
        let rw = f64::from(row_weights[r]);
        if rw == 0.0 {
            continue;
        }
        let mut z = vec![0.0_f64; v_student];
        let mut sc = vec![0.0_f64; v_student];
        let mut max_s = f64::NEG_INFINITY;
        for v in 0..v_student {
            let mut dot = 0.0_f64;
            for k_i in 0..d {
                dot += f64::from(h_s_f32[r * d + k_i]) * f64::from(w_s_f32[v * d + k_i]);
            }
            z[v] = dot;
            sc[v] = softcap_f64(dot, cap) / t;
            max_s = max_s.max(sc[v]);
        }
        let sum_exp: f64 = sc.iter().map(|&x| (x - max_s).exp()).sum();
        let lse = max_s + sum_exp.ln();

        let mut p_t_dense = vec![0.0_f64; v_student];
        let mut mass = 0.0_f64;
        let mut kl_r = 0.0_f64;
        for m in 0..top_k {
            let id = got_tids[r * top_k + m];
            let pt = f64::from(got_tprobs[r * top_k + m]);
            if id != DISTILL_IGNORE_ID && pt > 0.0 {
                let id_u = id as usize;
                let wpt = f64::from(subspace_w[id_u]) * pt;
                p_t_dense[id_u] += wpt;
                mass += wpt;
                kl_r += wpt * (pt.max(1e-30).ln() - (sc[id_u] - lse));
            }
        }
        ref_loss[r] = (rw * t * t * kl_r) as f32;

        for v in 0..v_student {
            let p_s = (sc[v] - lse).exp();
            let dz = rw * t * (mass * p_s - p_t_dense[v]) * softcap_deriv_f64(z[v], cap);
            for k_i in 0..d {
                ref_dh[r * d + k_i] += dz * f64::from(w_s_f32[v * d + k_i]);
                ref_dw[v * d + k_i] += dz * f64::from(h_s_f32[r * d + k_i]);
            }
        }
    }

    let ref_dh_f32: Vec<f32> = ref_dh.iter().map(|&x| x as f32).collect();
    let ref_dw_f32: Vec<f32> = ref_dw.iter().map(|&x| x as f32).collect();

    let loss_cos = cosine_sim(&got_loss, &ref_loss);
    let dh_cos = cosine_sim(&got_dh, &ref_dh_f32);
    let dw_cos = cosine_sim(&got_dw, &ref_dw_f32);
    assert!(loss_cos >= 0.9999, "loss cos={loss_cos:.6} < 0.9999");
    assert!(dh_cos >= 0.9999, "d_hidden cos={dh_cos:.6} < 0.9999");
    assert!(dw_cos >= 0.9999, "d_lm_head cos={dw_cos:.6} < 0.9999");

    // Masked rows must have exact zero loss and zero d_hidden
    for masked_r in [3_usize, 7] {
        assert_eq!(got_loss[masked_r], 0.0);
        for k_i in 0..d {
            assert_eq!(got_dh[masked_r * d + k_i], 0.0);
        }
    }

    // 2b. Verify fused Pass-1 (`default_cce` + `default_dist`) + write-only
    // `accumulate_d_lm_head=false` overwriting the already-populated `d_lm_head_buf` matches the
    // exact same FP64 reference!
    {
        let mut batch_ex = dev.begin_batch()?;
        distill_ops.chunked_topk_kl_bwd_bf16_ex(
            &train_ops,
            &mut batch_ex,
            &h_s_buf,
            &w_s_buf,
            &topk_ids_buf,
            &topk_probs_buf,
            &rw_buf,
            Some(&sub_buf),
            &d_hidden_buf,
            Some(&d_lm_head_buf),
            &loss_out_buf,
            &default_cce,
            &default_dist,
            &kl_params,
            false,
        )?;
        batch_ex.commit_and_wait()?;
        let got_loss2 = read_f32(dev.as_ref(), &loss_out_buf, s)?;
        let got_dh2 = read_bf16_as_f32(dev.as_ref(), &d_hidden_buf, s * d)?;
        let got_dw2 = read_f32(dev.as_ref(), &d_lm_head_buf, v_student * d)?;
        assert!(cosine_sim(&got_loss2, &ref_loss) >= 0.9999);
        assert!(cosine_sim(&got_dh2, &ref_dh_f32) >= 0.9999);
        assert!(cosine_sim(&got_dw2, &ref_dw_f32) >= 0.9999);
    }

    // 2c. Verify 4-stream parallel Pass-1 + 3-stream ping-pong Pass-2 (`S=256, D=64, V=4113`)
    // against small sequential scratchpad (`chunk_s=64, chunk_v=256`).
    {
        let sm = 256_usize;
        let dm = 64_usize;
        let vm = 4113_usize;
        let km = 16_usize;
        let hm: Vec<f32> = det_vec(301, sm * dm, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let wm: Vec<f32> = det_vec(302, vm * dm, 0.4)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let tids_m: Vec<u32> = (0..sm * km).map(|i| ((i * 257 + 7) % vm) as u32).collect();
        let tprobs_m = vec![1.0_f32 / (km as f32); sm * km];
        let rw_m: Vec<f32> = (0..sm)
            .map(|r| if r % 41 == 0 { 0.0 } else { 1.0 / (sm as f32) })
            .collect();
        let hm_b = upload_bf16(dev.as_ref(), &hm)?;
        let wm_b = upload_bf16(dev.as_ref(), &wm)?;
        let tid_b = upload_u32(dev.as_ref(), &tids_m)?;
        let tp_b = upload_f32(dev.as_ref(), &tprobs_m)?;
        let rw_b = upload_f32(dev.as_ref(), &rw_m)?;

        let ref_dh = dev.alloc_zeroed_buffer(sm * dm * 2, Placement::Device)?;
        let ref_dw = dev.alloc_zeroed_buffer(vm * dm * 4, Placement::Device)?;
        let ref_loss = dev.alloc_zeroed_buffer(sm * 4, Placement::Device)?;
        let got_dh = dev.alloc_zeroed_buffer(sm * dm * 2, Placement::Device)?;
        let got_dw = dev.alloc_zeroed_buffer(vm * dm * 4, Placement::Device)?;
        let got_loss = dev.alloc_zeroed_buffer(sm * 4, Placement::Device)?;

        let small_cce = CceScratch::allocate(dev.as_ref(), 64, 256)?;
        let small_dist = DistillScratch::allocate(dev.as_ref(), 64)?;
        let kl_m = ChunkedKlParams {
            seq_len: sm,
            vocab: vm,
            hidden_dim: dm,
            top_k: km,
            temperature: 2.0,
            softcap: 0.0,
            scale_by_t2: true,
            accumulate_d_hidden: false,
        };

        let mut b_ref = dev.begin_batch()?;
        distill_ops.chunked_topk_kl_bwd_bf16_ex(
            &train_ops,
            &mut b_ref,
            &hm_b,
            &wm_b,
            &tid_b,
            &tp_b,
            &rw_b,
            None,
            &ref_dh,
            Some(&ref_dw),
            &ref_loss,
            &small_cce,
            &small_dist,
            &kl_m,
            false,
        )?;
        b_ref.commit_and_wait()?;

        let mut b_got = dev.begin_batch()?;
        distill_ops.chunked_topk_kl_bwd_bf16_ex(
            &train_ops,
            &mut b_got,
            &hm_b,
            &wm_b,
            &tid_b,
            &tp_b,
            &rw_b,
            None,
            &got_dh,
            Some(&got_dw),
            &got_loss,
            &default_cce,
            &default_dist,
            &kl_m,
            false,
        )?;
        b_got.commit_and_wait()?;

        let rl = read_f32(dev.as_ref(), &ref_loss, sm)?;
        let gl = read_f32(dev.as_ref(), &got_loss, sm)?;
        let rdh = read_bf16_as_f32(dev.as_ref(), &ref_dh, sm * dm)?;
        let gdh = read_bf16_as_f32(dev.as_ref(), &got_dh, sm * dm)?;
        let rdw = read_f32(dev.as_ref(), &ref_dw, vm * dm)?;
        let gdw = read_f32(dev.as_ref(), &got_dw, vm * dm)?;
        assert!(
            cosine_sim(&gl, &rl) >= 0.9999,
            "distill multistream loss mismatch"
        );
        assert!(
            cosine_sim(&gdh, &rdh) >= 0.9995,
            "distill multistream dH mismatch"
        );
        assert!(
            cosine_sim(&gdw, &rdw) >= 0.9995,
            "distill multistream dW mismatch"
        );

        // Adaptive budget parity (`CceScratch::with_adaptive_budget` + `DistillScratch::for_cce`).
        let adapt_cce = CceScratch::with_adaptive_budget(dev.as_ref())?;
        let adapt_dist = DistillScratch::for_cce(dev.as_ref(), &adapt_cce)?;
        let mut b_ad = dev.begin_batch()?;
        distill_ops.chunked_topk_kl_bwd_bf16_ex(
            &train_ops,
            &mut b_ad,
            &hm_b,
            &wm_b,
            &tid_b,
            &tp_b,
            &rw_b,
            None,
            &got_dh,
            Some(&got_dw),
            &got_loss,
            &adapt_cce,
            &adapt_dist,
            &kl_m,
            false,
        )?;
        b_ad.commit_and_wait()?;
        let al = read_f32(dev.as_ref(), &got_loss, sm)?;
        let adh = read_bf16_as_f32(dev.as_ref(), &got_dh, sm * dm)?;
        let adw = read_f32(dev.as_ref(), &got_dw, vm * dm)?;
        assert!(
            cosine_sim(&al, &rl) >= 0.9999,
            "distill adaptive loss mismatch"
        );
        assert!(
            cosine_sim(&adh, &rdh) >= 0.9995,
            "distill adaptive dH mismatch"
        );
        assert!(
            cosine_sim(&adw, &rdw) >= 0.9995,
            "distill adaptive dW mismatch"
        );
    }

    // 3. Verify AudioTowerBwdOps::conv_reorder_{fwd,bwd}_bf16 exact linear adjoint & roundtrip
    let tower_ops = dev.load_audio_tower_bwd_ops()?;
    let (b_c, f_c, t_c, c_c) = (2_usize, 5, 7, 11);
    let total = b_c * f_c * t_c * c_c;
    let x_vec: Vec<f32> = det_vec(201, total, 1.0)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let dy_vec: Vec<f32> = det_vec(202, total, 1.0)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let x_b = upload_bf16(dev.as_ref(), &x_vec)?;
    let y_b = dev.alloc_zeroed_buffer(total * 2, Placement::Device)?;
    let dy_b = upload_bf16(dev.as_ref(), &dy_vec)?;
    let dx_b = dev.alloc_zeroed_buffer(total * 2, Placement::Device)?;
    let rt_b = dev.alloc_zeroed_buffer(total * 2, Placement::Device)?;
    let mut batch2 = dev.begin_batch()?;
    tower_ops.conv_reorder_fwd_bf16(&mut batch2, x_b.view(), y_b.view(), b_c, f_c, t_c, c_c)?;
    batch2.barrier()?;
    tower_ops.conv_reorder_bwd_bf16(&mut batch2, y_b.view(), rt_b.view(), b_c, f_c, t_c, c_c)?;
    tower_ops.conv_reorder_bwd_bf16(&mut batch2, dy_b.view(), dx_b.view(), b_c, f_c, t_c, c_c)?;
    batch2.commit_and_wait()?;
    let y_out = read_bf16_as_f32(dev.as_ref(), &y_b, total)?;
    let dx_out = read_bf16_as_f32(dev.as_ref(), &dx_b, total)?;
    let rt_out = read_bf16_as_f32(dev.as_ref(), &rt_b, total)?;
    assert_eq!(
        rt_out, x_vec,
        "conv_reorder fwd+bwd must be bit-exact identity"
    );
    let lhs: f64 = y_out
        .iter()
        .zip(&dy_vec)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let rhs: f64 = x_vec
        .iter()
        .zip(&dx_out)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    assert!(
        (lhs - rhs).abs() < 1e-6,
        "conv_reorder adjoint mismatch: lhs={lhs}, rhs={rhs}"
    );

    // 4. Verify AudioTowerBwdOps::windowed_sdpa_full_bidir_bwd_bf16 across multi-window cu_seqlens
    let cu_seqlens = [0_usize, 5, 11];
    let s_win = 11_usize;
    let n_heads = 2_usize;
    let kv_heads = 2_usize;
    let head_dim = 16_usize;
    let sc = 1.0_f32 / (head_dim as f32).sqrt();
    let q_v: Vec<f32> = det_vec(301, s_win * n_heads * head_dim, 0.5)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let k_v: Vec<f32> = det_vec(302, s_win * kv_heads * head_dim, 0.5)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let v_v: Vec<f32> = det_vec(303, s_win * kv_heads * head_dim, 0.5)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();
    let do_v: Vec<f32> = det_vec(304, s_win * n_heads * head_dim, 0.5)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_f32())
        .collect();

    // Compute exact per-window full-bidirectional forward O and backward (dQ, dK, dV) in FP64
    let mut o_ref = vec![0.0_f32; s_win * n_heads * head_dim];
    let mut dq_ref = vec![0.0_f32; s_win * n_heads * head_dim];
    let mut dk_ref = vec![0.0_f32; s_win * kv_heads * head_dim];
    let mut dv_ref = vec![0.0_f32; s_win * kv_heads * head_dim];
    for win in cu_seqlens.windows(2) {
        let (st, en) = (win[0], win[1]);
        let wlen = en - st;
        for h in 0..n_heads {
            let mut probs = vec![0.0_f64; wlen * wlen];
            for qi in 0..wlen {
                let mut scores = vec![0.0_f64; wlen];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..wlen {
                    let mut dot = 0.0_f64;
                    for dd in 0..head_dim {
                        dot += f64::from(q_v[((st + qi) * n_heads + h) * head_dim + dd])
                            * f64::from(k_v[((st + ki) * kv_heads + h) * head_dim + dd]);
                    }
                    scores[ki] = dot * f64::from(sc);
                    mx = mx.max(scores[ki]);
                }
                let denom: f64 = scores.iter().map(|&x| (x - mx).exp()).sum();
                for ki in 0..wlen {
                    probs[qi * wlen + ki] = (scores[ki] - mx).exp() / denom;
                }
                for dd in 0..head_dim {
                    let mut acc = 0.0_f64;
                    for ki in 0..wlen {
                        acc += probs[qi * wlen + ki]
                            * f64::from(v_v[((st + ki) * kv_heads + h) * head_dim + dd]);
                    }
                    o_ref[((st + qi) * n_heads + h) * head_dim + dd] =
                        bf16::from_f32(acc as f32).to_f32();
                }
            }
            // Backward
            for qi in 0..wlen {
                let mut dp = vec![0.0_f64; wlen];
                let mut delta = 0.0_f64;
                for dd in 0..head_dim {
                    delta += f64::from(do_v[((st + qi) * n_heads + h) * head_dim + dd])
                        * f64::from(o_ref[((st + qi) * n_heads + h) * head_dim + dd]);
                }
                for ki in 0..wlen {
                    let p_qk = probs[qi * wlen + ki];
                    let mut d_dot = 0.0_f64;
                    for dd in 0..head_dim {
                        let g_o = f64::from(do_v[((st + qi) * n_heads + h) * head_dim + dd]);
                        dv_ref[((st + ki) * kv_heads + h) * head_dim + dd] += (p_qk * g_o) as f32;
                        d_dot += g_o * f64::from(v_v[((st + ki) * kv_heads + h) * head_dim + dd]);
                    }
                    dp[ki] = p_qk * (d_dot - delta) * f64::from(sc);
                }
                for dd in 0..head_dim {
                    let mut q_acc = 0.0_f64;
                    let q_val = f64::from(q_v[((st + qi) * n_heads + h) * head_dim + dd]);
                    for ki in 0..wlen {
                        q_acc +=
                            dp[ki] * f64::from(k_v[((st + ki) * kv_heads + h) * head_dim + dd]);
                        dk_ref[((st + ki) * kv_heads + h) * head_dim + dd] +=
                            (dp[ki] * q_val) as f32;
                    }
                    dq_ref[((st + qi) * n_heads + h) * head_dim + dd] = q_acc as f32;
                }
            }
        }
    }

    let q_b = upload_bf16(dev.as_ref(), &q_v)?;
    let k_b = upload_bf16(dev.as_ref(), &k_v)?;
    let v_b = upload_bf16(dev.as_ref(), &v_v)?;
    let o_b = upload_bf16(dev.as_ref(), &o_ref)?;
    let do_b = upload_bf16(dev.as_ref(), &do_v)?;
    let dq_b = dev.alloc_zeroed_buffer(s_win * n_heads * head_dim * 2, Placement::Device)?;
    let dk_b = dev.alloc_zeroed_buffer(s_win * kv_heads * head_dim * 4, Placement::Device)?;
    let dv_b = dev.alloc_zeroed_buffer(s_win * kv_heads * head_dim * 4, Placement::Device)?;
    let lse_sc = dev.alloc_zeroed_buffer(s_win * n_heads * 4, Placement::Device)?;
    let delta_sc = dev.alloc_zeroed_buffer(s_win * n_heads * 4, Placement::Device)?;
    let mut batch3 = dev.begin_batch()?;
    tower_ops.windowed_sdpa_full_bidir_bwd_bf16(
        &train_ops,
        &mut batch3,
        &q_b,
        &k_b,
        &v_b,
        &o_b,
        &do_b,
        &dq_b,
        &dk_b,
        &dv_b,
        &lse_sc,
        &delta_sc,
        &cu_seqlens,
        n_heads,
        kv_heads,
        head_dim,
        sc,
    )?;
    batch3.commit_and_wait()?;
    let dq_got = read_bf16_as_f32(dev.as_ref(), &dq_b, s_win * n_heads * head_dim)?;
    let dk_got = read_f32(dev.as_ref(), &dk_b, s_win * kv_heads * head_dim)?;
    let dv_got = read_f32(dev.as_ref(), &dv_b, s_win * kv_heads * head_dim)?;
    assert!(
        cosine_sim(&dq_got, &dq_ref) >= 0.999,
        "windowed SDPA dQ cos={:.6}",
        cosine_sim(&dq_got, &dq_ref)
    );
    assert!(
        cosine_sim(&dk_got, &dk_ref) >= 0.999,
        "windowed SDPA dK cos={:.6}",
        cosine_sim(&dk_got, &dk_ref)
    );
    assert!(
        cosine_sim(&dv_got, &dv_ref) >= 0.999,
        "windowed SDPA dV cos={:.6}",
        cosine_sim(&dv_got, &dv_ref)
    );

    Ok(())
}

#[test]
fn test_should_match_chunked_topk_kl_and_teacher_extract_on_cpu() -> Result<()> {
    let cpu = Arc::new(CpuContext::new());
    run_distill_parity(&cpu)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_chunked_topk_kl_and_teacher_extract_on_metal() -> Result<()> {
    let metal = Arc::new(tensa_metal::MetalContext::new()?);
    run_distill_parity(&metal)
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_chunked_topk_kl_and_teacher_extract_on_cuda() -> Result<()> {
    let cuda = Arc::new(tensa_cuda::CudaContext::open()?);
    run_distill_parity(&cuda)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_conv2d_nhwc_bf16_bwd_dw_on_metal() -> Result<()> {
    use tensa_ops::{Conv2dSpec, SharedVisionBf16TrainOps};

    let metal = Arc::new(tensa_metal::MetalContext::new()?);
    let lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&metal))?;
    let vops = SharedVisionBf16TrainOps::from_library(metal.as_ref(), lib.library())?;

    for (label, spec) in [
        (
            "1x1_s1_p0",
            Conv2dSpec {
                batch: 2,
                c_in: 16,
                c_out: 16,
                h_in: 6,
                w_in: 6,
                kh: 1,
                kw: 1,
                sh: 1,
                sw: 1,
                ph: 0,
                pw: 0,
            },
        ),
        (
            "3x3_s2_p1_aut",
            Conv2dSpec {
                batch: 2,
                c_in: 8,
                c_out: 16,
                h_in: 9,
                w_in: 11,
                kh: 3,
                kw: 3,
                sh: 2,
                sw: 2,
                ph: 1,
                pw: 1,
            },
        ),
    ] {
        let (h_out, w_out) = spec.output_hw()?;
        let x_len = spec.batch * spec.h_in * spec.w_in * spec.c_in;
        let dy_len = spec.batch * h_out * w_out * spec.c_out;
        let k_dim = spec.kh * spec.kw * spec.c_in;
        let m_dim = spec.batch * h_out * w_out;

        let x_v: Vec<f32> = det_vec(401, x_len, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let dy_v: Vec<f32> = det_vec(402, dy_len, 0.5)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();

        // Exact FP64 reference dW[c_out, kh, kw, c_in]
        let mut dw_ref = vec![0.0_f64; spec.c_out * k_dim];
        for n in 0..spec.batch {
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let dy_base = ((n * h_out + oy) * w_out + ox) * spec.c_out;
                    for ky in 0..spec.kh {
                        let iy = (oy * spec.sh + ky) as isize - spec.ph as isize;
                        if iy < 0 || (iy as usize) >= spec.h_in {
                            continue;
                        }
                        for kx in 0..spec.kw {
                            let ix = (ox * spec.sw + kx) as isize - spec.pw as isize;
                            if ix < 0 || (ix as usize) >= spec.w_in {
                                continue;
                            }
                            let x_base = ((n * spec.h_in + iy as usize) * spec.w_in + ix as usize)
                                * spec.c_in;
                            let k_base = (ky * spec.kw + kx) * spec.c_in;
                            for oc in 0..spec.c_out {
                                let g = f64::from(dy_v[dy_base + oc]);
                                for ic in 0..spec.c_in {
                                    dw_ref[oc * k_dim + k_base + ic] +=
                                        g * f64::from(x_v[x_base + ic]);
                                }
                            }
                        }
                    }
                }
            }
        }
        let dw_ref_f32: Vec<f32> = dw_ref.iter().map(|&v| v as f32).collect();

        let x_b = upload_bf16(metal.as_ref(), &x_v)?;
        let dy_b = upload_bf16(metal.as_ref(), &dy_v)?;
        let dw_b = metal.alloc_zeroed_buffer(spec.c_out * k_dim * 4, Placement::Device)?;
        let col_b = metal.alloc_zeroed_buffer((m_dim * k_dim * 2).max(16), Placement::Device)?;
        let mut batch = metal.begin_batch()?;
        vops.conv2d_nhwc_bf16_bwd_dw(
            &mut batch,
            x_b.view(),
            dy_b.view(),
            dw_b.view(),
            col_b.view(),
            spec,
            1.0,
            0.0,
        )?;
        batch.commit_and_wait()?;
        let dw_got = read_f32(metal.as_ref(), &dw_b, spec.c_out * k_dim)?;
        let cos = cosine_sim(&dw_got, &dw_ref_f32);
        assert!(
            cos >= 0.999,
            "conv2d_nhwc_bf16_bwd_dw ({label}) cos={cos:.6} < 0.999"
        );
    }
    Ok(())
}
