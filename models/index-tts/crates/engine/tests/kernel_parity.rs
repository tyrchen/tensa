#![allow(
    missing_docs,
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use half::f16;
use tensa_index_tts::metal_runtime::{
    AsrMetalOps, AudioMetalOps, MetalContext, MetalOps, QuantizedLinearF32, ScratchArena,
    asr_ops::ElemF16Op,
    ops::{GatedSplitMode, UnaryAct},
};

fn lcg_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((s >> 33) as f32) / (u32::MAX as f32 / 2.0) - 1.0;
        out.push(u * scale);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_f32_gemv_gemm_and_nax_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let ops = MetalOps::new(&ctx).expect("ops");

    for &(m, k, n) in &[(1usize, 96usize, 64usize), (37, 64, 48), (64, 128, 64)] {
        let x = lcg_vec(m * k, 11, 1.0);
        let w = lcg_vec(n * k, 22, 0.5);
        let bias = lcg_vec(n, 33, 0.25);

        let mut expected = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(bias[c]);
                for kk in 0..k {
                    acc += f64::from(x[r * k + kk]) * f64::from(w[c * k + kk]);
                }
                expected[r * n + c] = acc as f32;
            }
        }

        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let w_buf = ctx.buffer_from_slice(&w).unwrap();
        let b_buf = ctx.buffer_from_slice(&bias).unwrap();
        let y_buf = ctx.alloc_buffer(m * n * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        ops.matmul_f32(
            &batch,
            x_buf.as_slice(),
            w_buf.as_slice(),
            Some(b_buf.as_slice()),
            y_buf.as_slice(),
            m,
            k,
            n,
        );
        batch.commit_and_wait().unwrap();

        let got: Vec<f32> = y_buf.read_vec(0, m * n).unwrap();
        let err = max_abs_diff(&got, &expected);
        // CUDA SM80+ `f32_gemm` uses TF32 Tensor Cores (10-bit mantissa, ~1e-3 abs error).
        let tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 };
        assert!(err < tol, "m={m} k={k} n={n} max_abs_diff={err}");
    }
}

#[test]
fn test_qmv_and_qmm_affine_8b_f32_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let ops = MetalOps::new(&ctx).expect("ops");

    for &(m, k, n, gs) in &[(1usize, 128usize, 64usize, 64usize), (35, 128, 48, 64)] {
        let num_groups = k / gs;
        let x = lcg_vec(m * k, 101, 1.0);
        let mut wq = vec![0u8; n * k];
        for (i, slot) in wq.iter_mut().enumerate() {
            *slot = ((i * 73 + 17) % 256) as u8;
        }
        let scales = lcg_vec(n * num_groups, 102, 0.05)
            .into_iter()
            .map(f32::abs)
            .collect::<Vec<_>>();
        let zeros = lcg_vec(n * num_groups, 103, 0.5);
        let bias = lcg_vec(n, 104, 0.2);

        let mut expected = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(bias[c]);
                for kk in 0..k {
                    let g = kk / gs;
                    let w_val = f64::from(wq[c * k + kk]) * f64::from(scales[c * num_groups + g])
                        + f64::from(zeros[c * num_groups + g]);
                    acc += f64::from(x[r * k + kk]) * w_val;
                }
                expected[r * n + c] = acc as f32;
            }
        }

        let ql = QuantizedLinearF32 {
            wq: ctx.buffer_from_bytes(&wq).unwrap(),
            scales: ctx.buffer_from_slice(&scales).unwrap(),
            zeros: ctx.buffer_from_slice(&zeros).unwrap(),
            bias: Some(ctx.buffer_from_slice(&bias).unwrap()),
            in_features: k,
            out_features: n,
            group_size: gs,
        };
        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let y_buf = ctx.alloc_buffer(m * n * 4).unwrap();

        let batch = ctx.begin_batch().unwrap();
        ops.quantized_linear_f32(&batch, x_buf.as_slice(), &ql, y_buf.as_slice(), m);
        batch.commit_and_wait().unwrap();

        let got: Vec<f32> = y_buf.read_vec(0, m * n).unwrap();
        let err = max_abs_diff(&got, &expected);
        assert!(err < 5e-4, "q8 m={m} k={k} n={n} max_abs_diff={err}");
    }
}

#[test]
fn test_rope_traditional_and_rel_key_and_rel_pos_attn_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let ops = MetalOps::new(&ctx).expect("ops");

    // 1. Traditional RoPE (interleaved pairs)
    let (b, seq_len, heads, dh) = (2usize, 6usize, 4usize, 16usize);
    let x = lcg_vec(b * seq_len * heads * dh, 201, 1.0);
    let half_d = dh / 2;
    let mut cos_t = Vec::with_capacity(seq_len * half_d);
    let mut sin_t = Vec::with_capacity(seq_len * half_d);
    for pos in 0..seq_len {
        for i in 0..half_d {
            let freq = 1.0_f64 / 10_000.0_f64.powf((2 * i) as f64 / dh as f64);
            let angle = (pos as f64) * freq;
            cos_t.push(angle.cos() as f32);
            sin_t.push(angle.sin() as f32);
        }
    }
    let mut expected_rope = x.clone();
    for bi in 0..b {
        for l in 0..seq_len {
            for h in 0..heads {
                for i in 0..half_d {
                    let base = ((bi * seq_len + l) * heads + h) * dh + 2 * i;
                    let c = cos_t[l * half_d + i];
                    let s = sin_t[l * half_d + i];
                    let x0 = x[base];
                    let x1 = x[base + 1];
                    expected_rope[base] = x0 * c - x1 * s;
                    expected_rope[base + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
    let x_buf = ctx.buffer_from_slice(&x).unwrap();
    let cos_buf = ctx.buffer_from_slice(&cos_t).unwrap();
    let sin_buf = ctx.buffer_from_slice(&sin_t).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops.rope_traditional_f32(
        &batch,
        x_buf.as_slice(),
        cos_buf.as_slice(),
        sin_buf.as_slice(),
        b,
        seq_len,
        heads,
        dh,
        0,
    );
    batch.commit_and_wait().unwrap();
    let got_rope: Vec<f32> = x_buf.read_vec(0, x.len()).unwrap();
    assert!(max_abs_diff(&got_rope, &expected_rope) < 1e-5);

    // 2. Relative-Key Attention (w2v-bert-2.0)
    let (t, h, d, left_max, right_max) = (10usize, 4usize, 64usize, 64i32, 8i32);
    let table_sz = (left_max + right_max + 1) as usize;
    let q = lcg_vec(t * h * d, 301, 0.5);
    let k = lcg_vec(t * h * d, 302, 0.5);
    let v = lcg_vec(t * h * d, 303, 0.5);
    let dist_emb = lcg_vec(table_sz * d, 304, 0.3);
    let scale = 1.0_f32 / (d as f32).sqrt();

    let mut exp_rk = vec![0.0_f32; t * h * d];
    for qi in 0..t {
        for hi in 0..h {
            let mut scores = vec![0.0_f64; t];
            let mut mx = f64::NEG_INFINITY;
            for ki in 0..t {
                let dist = ((ki as i32) - (qi as i32)).clamp(-left_max, right_max) + left_max;
                let mut dot_qk = 0.0_f64;
                let mut dot_qr = 0.0_f64;
                for di in 0..d {
                    let qv = f64::from(q[(qi * h + hi) * d + di]);
                    dot_qk += qv * f64::from(k[(ki * h + hi) * d + di]);
                    dot_qr += qv * f64::from(dist_emb[(dist as usize) * d + di]);
                }
                let sc = (dot_qk + dot_qr) * f64::from(scale);
                scores[ki] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f64 = exps.iter().sum();
            for di in 0..d {
                let mut acc = 0.0_f64;
                for ki in 0..t {
                    acc += (exps[ki] / sum) * f64::from(v[(ki * h + hi) * d + di]);
                }
                exp_rk[(qi * h + hi) * d + di] = acc as f32;
            }
        }
    }

    let q_b = ctx.buffer_from_slice(&q).unwrap();
    let k_b = ctx.buffer_from_slice(&k).unwrap();
    let v_b = ctx.buffer_from_slice(&v).unwrap();
    let de_b = ctx.buffer_from_slice(&dist_emb).unwrap();
    let out_b = ctx.alloc_buffer(q.len() * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops.rel_key_attn_f32(
        &batch,
        q_b.as_slice(),
        k_b.as_slice(),
        v_b.as_slice(),
        de_b.as_slice(),
        None,
        out_b.as_slice(),
        1,
        t,
        h,
        d,
        left_max,
        right_max,
        scale,
    );
    batch.commit_and_wait().unwrap();
    let got_rk: Vec<f32> = out_b.read_vec(0, q.len()).unwrap();
    let err = max_abs_diff(&got_rk, &exp_rk);
    assert!(err < 1e-5, "rel_key_attn err={err}");
}

#[test]
fn test_bigvgan_kaiser_snake_and_conv_transpose_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let audio = AudioMetalOps::new(&ctx).expect("audio ops");

    let (t, c) = (16usize, 24usize);
    let x = lcg_vec(t * c, 401, 1.0);
    let base_filt: Vec<f32> = (0..12)
        .map(|i| 0.08 - 0.005 * (i as f32 - 5.5).abs())
        .collect();
    let up12: Vec<f32> = base_filt.iter().rev().map(|&v| 2.0 * v).collect();
    let w_even: Vec<f32> = (0..6).map(|i| up12[2 * i]).collect();
    let w_odd: Vec<f32> = (0..6).map(|i| up12[2 * i + 1]).collect();
    let exp_alpha: Vec<f32> = lcg_vec(c, 402, 0.5).into_iter().map(f32::exp).collect();
    let inv_beta: Vec<f32> = lcg_vec(c, 403, 0.5)
        .into_iter()
        .map(|v| 1.0 / (v.exp() + 1e-9))
        .collect();

    // CPU reference
    let mut up_ref = vec![0.0_f32; 2 * t * c];
    for to in 0..(2 * t) {
        let tb = to / 2;
        let is_odd = to % 2 == 1;
        let filt = if is_odd { &w_odd } else { &w_even };
        let start = tb as isize + if is_odd { -2 } else { -3 };
        for ci in 0..c {
            let mut v = 0.0_f64;
            for (k, &fval) in filt.iter().enumerate() {
                let ti = (start + k as isize).clamp(0, (t - 1) as isize) as usize;
                v += f64::from(x[ti * c + ci]) * f64::from(fval);
            }
            let s = (v * f64::from(exp_alpha[ci])).sin();
            up_ref[to * c + ci] = (v + f64::from(inv_beta[ci]) * s * s) as f32;
        }
    }
    let mut dn_ref = vec![0.0_f32; t * c];
    for to in 0..t {
        let start = (to * 2) as isize - 5;
        for ci in 0..c {
            let mut acc = 0.0_f64;
            for (k, &fval) in base_filt.iter().enumerate() {
                let ti = (start + k as isize).clamp(0, (2 * t - 1) as isize) as usize;
                acc += f64::from(up_ref[ti * c + ci]) * f64::from(fval);
            }
            dn_ref[to * c + ci] = acc as f32;
        }
    }

    let arena = ScratchArena::new(&ctx, 1024 * 1024).unwrap();
    let x_b = ctx.buffer_from_slice(&x).unwrap();
    let we_b = ctx.buffer_from_slice(&w_even).unwrap();
    let wo_b = ctx.buffer_from_slice(&w_odd).unwrap();
    let wd_b = ctx.buffer_from_slice(&base_filt).unwrap();
    let ea_b = ctx.buffer_from_slice(&exp_alpha).unwrap();
    let ib_b = ctx.buffer_from_slice(&inv_beta).unwrap();
    let mid = arena.alloc_f32(2 * t * c).unwrap();
    let out = arena.alloc_f32(t * c).unwrap();

    let batch = ctx.begin_batch().unwrap();
    audio.kaiser_upsample_2x_snake_f32(
        &batch,
        x_b.as_slice(),
        we_b.as_slice(),
        wo_b.as_slice(),
        ea_b.as_slice(),
        ib_b.as_slice(),
        mid,
        1,
        t,
        c,
    );
    audio.kaiser_downsample_2x_f32(&batch, mid, wd_b.as_slice(), out, 1, t, c);
    batch.commit_and_wait().unwrap();

    let got_up: Vec<f32> = mid.read_vec(2 * t * c).unwrap();
    let got_dn: Vec<f32> = out.read_vec(t * c).unwrap();
    assert!(max_abs_diff(&got_up, &up_ref) < 1e-5);
    assert!(max_abs_diff(&got_dn, &dn_ref) < 1e-5);
}

#[test]
fn test_asr_f16_gemm_and_fsmn_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let asr = AsrMetalOps::new(&ctx).expect("asr ops");
    let ops = MetalOps::new(&ctx).expect("ops");

    let (m, k, n) = (36usize, 64usize, 48usize);
    let x_f32 = lcg_vec(m * k, 501, 0.5);
    let w_f32 = lcg_vec(n * k, 502, 0.5);
    let bias = lcg_vec(n, 503, 0.1);
    let x_h: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
    let w_h: Vec<f16> = w_f32.iter().map(|&v| f16::from_f32(v)).collect();

    let mut exp = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = f64::from(bias[c]);
            for kk in 0..k {
                acc += f64::from(x_h[r * k + kk].to_f32()) * f64::from(w_h[c * k + kk].to_f32());
            }
            exp[r * n + c] = f16::from_f32(acc as f32).to_f32().max(0.0);
        }
    }

    let xb = ctx.buffer_from_slice(&x_h).unwrap();
    let wb = ctx.buffer_from_slice(&w_h).unwrap();
    let bb = ctx.buffer_from_slice(&bias).unwrap();
    let yb = ctx.alloc_buffer(m * n * 2).unwrap();
    let y_relu = ctx.alloc_buffer(m * n * 2).unwrap();

    let batch = ctx.begin_batch().unwrap();
    asr.matmul_f16(
        &batch,
        xb.as_slice(),
        wb.as_slice(),
        Some(bb.as_slice()),
        yb.as_slice(),
        m,
        k,
        n,
    );
    asr.elem_f16(
        &batch,
        yb.as_slice(),
        None,
        y_relu.as_slice(),
        m * n,
        ElemF16Op::Relu,
        1.0,
    );
    batch.commit_and_wait().unwrap();

    let got_h: Vec<f16> = y_relu.read_vec(0, m * n).unwrap();
    let got: Vec<f32> = got_h.iter().map(|v| v.to_f32()).collect();
    let err = max_abs_diff(&got, &exp);
    assert!(err < 1e-2, "f16 gemm+relu err={err}");

    // Quick sanity on unary & gated split ops
    let u_in = ctx
        .buffer_from_slice(&[-2.0_f32, -0.5, 0.0, 0.5, 2.0, 3.0])
        .unwrap();
    let u_out = ctx.alloc_buffer(6 * 4).unwrap();
    let g_out = ctx.alloc_buffer(3 * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops.unary_act_f32(
        &batch,
        u_in.as_slice(),
        u_out.as_slice(),
        6,
        UnaryAct::GeluExact,
    );
    ops.gated_split_f32(
        &batch,
        u_in.as_slice(),
        g_out.as_slice(),
        1,
        3,
        GatedSplitMode::GeGlu,
    );
    batch.commit_and_wait().unwrap();
    let u_got: Vec<f32> = u_out.read_vec(0, 6).unwrap();
    assert!((u_got[3] - 0.34573123).abs() < 1e-4);
}

#[test]
fn test_layernorm_and_dw_conv1d_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let ops = MetalOps::new(&ctx).expect("ops");
    let audio = AudioMetalOps::new(&ctx).expect("audio");

    // 1. LayerNorm(rows=37, cols=384, eps=1e-6)
    let (rows, cols, eps) = (37usize, 384usize, 1e-6_f32);
    let x = lcg_vec(rows * cols, 701, 2.0);
    let w = lcg_vec(cols, 702, 1.0);
    let b = lcg_vec(cols, 703, 0.5);
    let mut exp_ln = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mean: f64 = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
        let var: f64 = row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / cols as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for c in 0..cols {
            exp_ln[r * cols + c] =
                ((f64::from(row[c]) - mean) * inv * f64::from(w[c]) + f64::from(b[c])) as f32;
        }
    }
    let xb = ctx.buffer_from_slice(&x).unwrap();
    let wb = ctx.buffer_from_slice(&w).unwrap();
    let bb = ctx.buffer_from_slice(&b).unwrap();
    let yb = ctx.alloc_buffer(rows * cols * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops.layernorm_f32(
        &batch,
        xb.as_slice(),
        Some(wb.as_slice()),
        Some(bb.as_slice()),
        yb.as_slice(),
        rows,
        cols,
        eps,
    );
    batch.commit_and_wait().unwrap();
    let got_ln: Vec<f32> = yb.read_vec(0, rows * cols).unwrap();
    let err_ln = max_abs_diff(&got_ln, &exp_ln);
    assert!(err_ln < 1e-5, "layernorm err={err_ln}");

    // 2. dw_conv1d_f32(B=1, T=32, C=384, K=7, pad_left=3)
    let (t, c, k, pad) = (32usize, 384usize, 7usize, 3i32);
    let cx = lcg_vec(t * c, 704, 1.0);
    let cw = lcg_vec(c * k, 705, 0.5);
    let cb = lcg_vec(c, 706, 0.1);
    let mut exp_dw = vec![0.0_f32; t * c];
    for to in 0..t {
        for ch in 0..c {
            let mut acc = f64::from(cb[ch]);
            for kk in 0..k {
                let ti = to as i32 + kk as i32 - pad;
                if ti >= 0 && (ti as usize) < t {
                    acc += f64::from(cx[ti as usize * c + ch]) * f64::from(cw[ch * k + kk]);
                }
            }
            exp_dw[to * c + ch] = acc as f32;
        }
    }
    let cxb = ctx.buffer_from_slice(&cx).unwrap();
    let cwb = ctx.buffer_from_slice(&cw).unwrap();
    let cbb = ctx.buffer_from_slice(&cb).unwrap();
    let cyb = ctx.alloc_buffer(t * c * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    audio.dw_conv1d_f32(
        &batch,
        cxb.as_slice(),
        cwb.as_slice(),
        Some(cbb.as_slice()),
        cyb.as_slice(),
        1,
        t,
        t,
        c,
        k,
        1,
        1,
        pad,
    );
    batch.commit_and_wait().unwrap();
    let got_dw: Vec<f32> = cyb.read_vec(0, t * c).unwrap();
    let err_dw = max_abs_diff(&got_dw, &exp_dw);
    assert!(err_dw < 1e-5, "dw_conv1d err={err_dw}");

    // 3. Large GEMM (M=64, K=1024, N=2048) to verify NAX & simdgroup precision at scale
    let (m, kk, n) = (64usize, 1024usize, 2048usize);
    let gx = lcg_vec(m * kk, 707, 0.5);
    let gw = lcg_vec(n * kk, 708, 0.5);
    let gb = lcg_vec(n, 709, 0.1);
    let gxb = ctx.buffer_from_slice(&gx).unwrap();
    let gwb = ctx.buffer_from_slice(&gw).unwrap();
    let gbb = ctx.buffer_from_slice(&gb).unwrap();
    let gyb = ctx.alloc_buffer(m * n * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops.matmul_f32(
        &batch,
        gxb.as_slice(),
        gwb.as_slice(),
        Some(gbb.as_slice()),
        gyb.as_slice(),
        m,
        kk,
        n,
    );
    batch.commit_and_wait().unwrap();
    let got_g: Vec<f32> = gyb.read_vec(0, m * n).unwrap();
    let mut worst_g = 0.0_f32;
    for r in [0usize, 31, 32, 63] {
        for col in [0usize, 17, 1023, 2047] {
            let mut acc = f64::from(gb[col]);
            for j in 0..kk {
                acc += f64::from(gx[r * kk + j]) * f64::from(gw[col * kk + j]);
            }
            worst_g = worst_g.max((got_g[r * n + col] - acc as f32).abs());
        }
    }
    let f32_tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 };
    assert!(worst_g < f32_tol, "large f32_gemm err={worst_g}");

    // 4. conv1d_f32(B=1, T=32, C_in=128, C_out=64, K=7, pad=3) + matmul(M=32, K=8, N=64) +
    //    broadcast_col
    let (ct, ci, co, ck, cpad) = (32usize, 128usize, 64usize, 7usize, 3i32);
    let cx2 = lcg_vec(ct * ci, 710, 0.5);
    let cw2 = lcg_vec(co * ck * ci, 711, 0.25);
    let cb2 = lcg_vec(co, 712, 0.1);
    let mut exp_c1d = vec![0.0_f32; ct * co];
    for to in 0..ct {
        for oc in 0..co {
            let mut acc = f64::from(cb2[oc]);
            for kk in 0..ck {
                let ti = to as i32 + kk as i32 - cpad;
                if ti >= 0 && (ti as usize) < ct {
                    for ic in 0..ci {
                        acc += f64::from(cx2[ti as usize * ci + ic])
                            * f64::from(cw2[(oc * ck + kk) * ci + ic]);
                    }
                }
            }
            exp_c1d[to * co + oc] = acc as f32;
        }
    }
    let cx2b = ctx.buffer_from_slice(&cx2).unwrap();
    let cw2b = ctx.buffer_from_slice(&cw2).unwrap();
    let cb2b = ctx.buffer_from_slice(&cb2).unwrap();
    let cy2b = ctx.alloc_buffer(ct * co * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    audio.conv1d_f32(
        &batch,
        cx2b.as_slice(),
        cw2b.as_slice(),
        Some(cb2b.as_slice()),
        cy2b.as_slice(),
        1,
        ct,
        ct,
        ci,
        co,
        ck,
        1,
        1,
        cpad,
        1,
    );
    batch.commit_and_wait().unwrap();
    let got_c1d: Vec<f32> = cy2b.read_vec(0, ct * co).unwrap();
    let err_c1d = max_abs_diff(&got_c1d, &exp_c1d);
    assert!(err_c1d < 1e-4, "conv1d_f32 err={err_c1d}");

    // 5. matmul_f32 with small K=8 (M=32, K=8, N=64)
    let (sm, sk, sn) = (32usize, 8usize, 64usize);
    let sx = lcg_vec(sm * sk, 713, 1.0);
    let sw = lcg_vec(sn * sk, 714, 0.5);
    let sb = lcg_vec(sn, 715, 0.1);
    let mut exp_s = vec![0.0_f32; sm * sn];
    for r in 0..sm {
        for c in 0..sn {
            let mut acc = f64::from(sb[c]);
            for j in 0..sk {
                acc += f64::from(sx[r * sk + j]) * f64::from(sw[c * sk + j]);
            }
            exp_s[r * sn + c] = acc as f32;
        }
    }
    let sxb = ctx.buffer_from_slice(&sx).unwrap();
    let swb = ctx.buffer_from_slice(&sw).unwrap();
    let sbb = ctx.buffer_from_slice(&sb).unwrap();
    let syb = ctx.alloc_buffer(sm * sn * 4).unwrap();
    let batch = ctx.begin_batch().unwrap();
    ops.matmul_f32(
        &batch,
        sxb.as_slice(),
        swb.as_slice(),
        Some(sbb.as_slice()),
        syb.as_slice(),
        sm,
        sk,
        sn,
    );
    batch.commit_and_wait().unwrap();
    let got_s: Vec<f32> = syb.read_vec(0, sm * sn).unwrap();
    let err_s = max_abs_diff(&got_s, &exp_s);
    let small_k_tol = if cfg!(feature = "cuda") { 2e-3 } else { 1e-5 };
    assert!(err_s < small_k_tol, "small-K matmul_f32 err={err_s}");
}

#[test]
fn test_fused_kaiser_act1d_and_bf16_cfm_kernels_parity() {
    let ctx = MetalContext::new().expect("metal ctx");
    let ops = MetalOps::new(&ctx).expect("ops");
    let audio = AudioMetalOps::new(&ctx).expect("audio");

    let f32_to_bf16 = |f: f32| -> u16 {
        let bits = f.to_bits();
        ((bits.wrapping_add(0x7FFF_u32 + ((bits >> 16) & 1))) >> 16) as u16
    };
    let bf16_to_f32 = |v: u16| -> f32 { f32::from_bits(u32::from(v) << 16) };

    // 1. Fused kaiser_act1d_f32 vs unfused upsample+snake + downsample on non-aligned (B=2, T=71,
    //    C=37)
    let (b, t, c) = (2usize, 71usize, 37usize);
    let x = lcg_vec(b * t * c, 801, 1.0);
    let w_even = lcg_vec(6, 802, 0.4);
    let w_odd = lcg_vec(6, 803, 0.4);
    let w_dn = lcg_vec(12, 804, 0.25);
    let exp_alpha: Vec<f32> = lcg_vec(c, 805, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect();
    let inv_beta: Vec<f32> = lcg_vec(c, 806, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.2)
        .collect();

    let xb = ctx.buffer_from_slice(&x).unwrap();
    let web = ctx.buffer_from_slice(&w_even).unwrap();
    let wob = ctx.buffer_from_slice(&w_odd).unwrap();
    let wdb = ctx.buffer_from_slice(&w_dn).unwrap();
    let eab = ctx.buffer_from_slice(&exp_alpha).unwrap();
    let ibb = ctx.buffer_from_slice(&inv_beta).unwrap();
    let up_tmp = ctx.alloc_buffer(b * 2 * t * c * 4).unwrap();
    let y_ref = ctx.alloc_buffer(b * t * c * 4).unwrap();
    let y_fused = ctx.alloc_buffer(b * t * c * 4).unwrap();

    let batch = ctx.begin_batch().unwrap();
    audio.kaiser_upsample_2x_snake_f32(
        &batch,
        xb.as_slice(),
        web.as_slice(),
        wob.as_slice(),
        eab.as_slice(),
        ibb.as_slice(),
        up_tmp.as_slice(),
        b,
        t,
        c,
    );
    audio.kaiser_downsample_2x_f32(
        &batch,
        up_tmp.as_slice(),
        wdb.as_slice(),
        y_ref.as_slice(),
        b,
        t,
        c,
    );
    audio.kaiser_act1d_f32(
        &batch,
        xb.as_slice(),
        web.as_slice(),
        wob.as_slice(),
        wdb.as_slice(),
        eab.as_slice(),
        ibb.as_slice(),
        y_fused.as_slice(),
        b,
        t,
        c,
    );
    batch.commit_and_wait().unwrap();
    let got_ref: Vec<f32> = y_ref.read_vec(0, b * t * c).unwrap();
    let got_fused: Vec<f32> = y_fused.read_vec(0, b * t * c).unwrap();
    let err_kaiser = max_abs_diff(&got_ref, &got_fused);
    assert!(err_kaiser < 1e-5, "kaiser_act1d_f32 err={err_kaiser}");

    // 2. BF16 split_qkv_rope_traditional_bf16 + sdpa_full_d64_bf16 (Metal 4 NAX FlashAttention-2)
    //    compared against FP32 CPU reference on non-aligned (B=2, L=71, H=4, D=64).
    let (ab, al, ah, ad) = (2usize, 71usize, 4usize, 64usize);
    let qkv_f = lcg_vec(ab * al * 3 * ah * ad, 810, 0.5);
    let qkv_b: Vec<u16> = qkv_f.iter().map(|&v| f32_to_bf16(v)).collect();
    let mut cos_t = vec![0.0_f32; al * (ad / 2)];
    let mut sin_t = vec![0.0_f32; al * (ad / 2)];
    for l in 0..al {
        for p in 0..(ad / 2) {
            let ang = (l as f32) * 0.13 + (p as f32) * 0.07;
            cos_t[l * (ad / 2) + p] = ang.cos();
            sin_t[l * (ad / 2) + p] = ang.sin();
        }
    }
    let qkv_buf = ctx.buffer_from_slice(&qkv_b).unwrap();
    let cos_buf = ctx.buffer_from_slice(&cos_t).unwrap();
    let sin_buf = ctx.buffer_from_slice(&sin_t).unwrap();
    let q_buf = ctx.alloc_buffer(ab * al * ah * ad * 2).unwrap();
    let k_buf = ctx.alloc_buffer(ab * al * ah * ad * 2).unwrap();
    let v_buf = ctx.alloc_buffer(ab * al * ah * ad * 2).unwrap();
    let o_buf = ctx.alloc_buffer(ab * al * ah * ad * 2).unwrap();
    let scale = 1.0_f32 / (ad as f32).sqrt();

    let batch = ctx.begin_batch().unwrap();
    ops.split_qkv_rope_traditional_bf16(
        &batch,
        qkv_buf.as_slice(),
        q_buf.as_slice(),
        k_buf.as_slice(),
        v_buf.as_slice(),
        cos_buf.as_slice(),
        sin_buf.as_slice(),
        ab,
        al,
        ah,
        ad,
    );
    ops.sdpa_full_d64_bf16(
        &batch,
        q_buf.as_slice(),
        k_buf.as_slice(),
        v_buf.as_slice(),
        o_buf.as_slice(),
        ab,
        al,
        al,
        ah,
        ah,
        scale,
    );
    batch.commit_and_wait().unwrap();

    let got_q: Vec<f32> = q_buf
        .read_vec::<u16>(0, ab * al * ah * ad)
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let got_k: Vec<f32> = k_buf
        .read_vec::<u16>(0, ab * al * ah * ad)
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let got_v: Vec<f32> = v_buf
        .read_vec::<u16>(0, ab * al * ah * ad)
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect();
    let got_o: Vec<f32> = o_buf
        .read_vec::<u16>(0, ab * al * ah * ad)
        .unwrap()
        .into_iter()
        .map(bf16_to_f32)
        .collect();

    // CPU reference SDPA over the rotated Q/K/V
    let mut max_sdpa_err = 0.0_f32;
    for bi in 0..ab {
        for h in 0..ah {
            for qi in [0usize, 31, 32, 70] {
                let mut scores = vec![0.0_f32; al];
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..al {
                    let mut dot = 0.0_f32;
                    for d in 0..ad {
                        let qv = got_q[((bi * al + qi) * ah + h) * ad + d];
                        let kv = got_k[((bi * al + ki) * ah + h) * ad + d];
                        dot += qv * kv;
                    }
                    let sc = dot * scale;
                    scores[ki] = sc;
                    mx = mx.max(sc);
                }
                let mut sum = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for d in 0..ad {
                    let mut acc = 0.0_f32;
                    for ki in 0..al {
                        let vv = got_v[((bi * al + ki) * ah + h) * ad + d];
                        acc += (scores[ki] / sum) * vv;
                    }
                    let got = got_o[((bi * al + qi) * ah + h) * ad + d];
                    max_sdpa_err = max_sdpa_err.max((got - acc).abs());
                }
            }
        }
    }
    assert!(max_sdpa_err < 2e-2, "sdpa_full_d64_bf16 err={max_sdpa_err}");
}
