#![forbid(unsafe_code)]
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

mod common;

use common::{
    cpu_ref::{
        cpu_conv1d_f64, cpu_dw_conv1d_f64, cpu_kaiser_downsample_2x_f64,
        cpu_kaiser_upsample_2x_snake_f64, cpu_layernorm_f64, cpu_matmul_deq_f64, cpu_matmul_f64,
        cpu_rel_key_attn_f64, cpu_rope_traditional_f32, f64_to_f32_vec,
    },
    lcg_f32, max_abs_diff,
    metal::{BufSl, dequant_q8_f64, gpu, read_bf16_f32, read_f16_f32, read_f32},
    to_bf16_bits, to_f16_vec,
};
use half::f16;
use tensa_index_tts::metal_runtime::{
    QuantizedLinearF32, ScratchArena,
    asr_ops::ElemF16Op,
    ops::{GatedSplitMode, UnaryAct},
};

#[test]
fn test_f32_gemv_gemm_and_nax_parity() {
    let g = gpu();
    let tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 };
    for &(m, k, n) in &[(1, 96, 64), (37, 64, 48), (64, 128, 64)] {
        let (x, w, bias) = (
            lcg_f32(m * k, 11, 1.0),
            lcg_f32(n * k, 22, 0.5),
            lcg_f32(n, 33, 0.25),
        );
        let expected = f64_to_f32_vec(&cpu_matmul_f64(&x, &w, Some(&bias), (m, k, n)));
        let got = g.run_matmul_f32(&x, &w, Some(&bias), (m, k, n)).unwrap();
        let err = max_abs_diff(&got, &expected);
        assert!(err < tol, "m={m} k={k} n={n} max_abs_diff={err}");
    }
}

#[test]
fn test_qmv_and_qmm_affine_8b_f32_parity() {
    let g = gpu();
    for &(m, k, n, gs) in &[(1, 128, 64, 64), (35, 128, 48, 64)] {
        let ng = k / gs;
        let x = lcg_f32(m * k, 101, 1.0);
        let wq: Vec<u8> = (0..(n * k)).map(|i| ((i * 73 + 17) % 256) as u8).collect();
        let scales: Vec<f32> = lcg_f32(n * ng, 102, 0.05)
            .into_iter()
            .map(f32::abs)
            .collect();
        let (zeros, bias) = (lcg_f32(n * ng, 103, 0.5), lcg_f32(n, 104, 0.2));
        let deq = dequant_q8_f64(&wq, &scales, &zeros, n, k, gs);
        let expected = f64_to_f32_vec(&cpu_matmul_deq_f64(&x, &deq, Some(&bias), (m, k, n)));
        let ql = QuantizedLinearF32 {
            wq: g.bytes_buf(&wq).unwrap(),
            scales: g.buf(&scales).unwrap(),
            zeros: g.buf(&zeros).unwrap(),
            bias: Some(g.buf(&bias).unwrap()),
            in_features: k,
            out_features: n,
            group_size: gs,
        };
        let (xb, yb) = (g.buf(&x).unwrap(), g.alloc_f32(m * n).unwrap());
        g.exec(|batch| g.ops.quantized_linear_f32(batch, xb.sl(), &ql, yb.sl(), m))
            .unwrap();
        let err = max_abs_diff(&read_f32(&yb, m * n).unwrap(), &expected);
        assert!(err < 5e-4, "q8 m={m} k={k} n={n} max_abs_diff={err}");
    }
}

#[test]
fn test_rope_traditional_and_rel_key_and_rel_pos_attn_parity() {
    let g = gpu();
    let (b, seq_len, heads, dh) = (2, 6, 4, 16);
    let x = lcg_f32(b * seq_len * heads * dh, 201, 1.0);
    let half_d = dh / 2;
    let (mut cos_t, mut sin_t) = (
        Vec::with_capacity(seq_len * half_d),
        Vec::with_capacity(seq_len * half_d),
    );
    for pos in 0..seq_len {
        for i in 0..half_d {
            let angle = pos as f64 / 10_000.0_f64.powf((2 * i) as f64 / dh as f64);
            cos_t.push(angle.cos() as f32);
            sin_t.push(angle.sin() as f32);
        }
    }
    let expected_rope = cpu_rope_traditional_f32(&x, &cos_t, &sin_t, (b, seq_len, heads, dh, 0));
    let (xb, cosb, sinb) = (
        g.buf(&x).unwrap(),
        g.buf(&cos_t).unwrap(),
        g.buf(&sin_t).unwrap(),
    );
    g.exec(|batch| {
        g.ops.rope_traditional_f32(
            batch,
            xb.sl(),
            cosb.sl(),
            sinb.sl(),
            b,
            seq_len,
            heads,
            dh,
            0,
        )
    })
    .unwrap();
    assert!(max_abs_diff(&read_f32(&xb, x.len()).unwrap(), &expected_rope) < 1e-5);

    let (t, h, d, left_max, right_max) = (10, 4, 64, 64i32, 8i32);
    let (q, k, v, de) = (
        lcg_f32(t * h * d, 301, 0.5),
        lcg_f32(t * h * d, 302, 0.5),
        lcg_f32(t * h * d, 303, 0.5),
        lcg_f32((left_max + right_max + 1) as usize * d, 304, 0.3),
    );
    let scale = 1.0_f32 / (d as f32).sqrt();
    let exp_rk = f64_to_f32_vec(&cpu_rel_key_attn_f64(
        &q,
        &k,
        &v,
        &de,
        (1, t, h, d, left_max, right_max, scale),
    ));
    let (qb, kb, vb, deb, outb) = (
        g.buf(&q).unwrap(),
        g.buf(&k).unwrap(),
        g.buf(&v).unwrap(),
        g.buf(&de).unwrap(),
        g.alloc_f32(q.len()).unwrap(),
    );
    g.exec(|batch| {
        g.rel_key(
            batch,
            (qb.sl(), kb.sl(), vb.sl(), deb.sl(), outb.sl()),
            (1, t, h, d, left_max, right_max, scale),
        )
    })
    .unwrap();
    let err = max_abs_diff(&read_f32(&outb, q.len()).unwrap(), &exp_rk);
    assert!(err < 1e-5, "rel_key_attn err={err}");
}

#[test]
fn test_bigvgan_kaiser_snake_and_conv_transpose_parity() {
    let g = gpu();
    let (t, c) = (16, 24);
    let x = lcg_f32(t * c, 401, 1.0);
    let base_filt: Vec<f32> = (0..12)
        .map(|i| 0.08 - 0.005 * (i as f32 - 5.5).abs())
        .collect();
    let up12: Vec<f32> = base_filt.iter().rev().map(|&v| 2.0 * v).collect();
    let (w_even, w_odd): (Vec<f32>, Vec<f32>) = (
        (0..6).map(|i| up12[2 * i]).collect(),
        (0..6).map(|i| up12[2 * i + 1]).collect(),
    );
    let exp_a: Vec<f32> = lcg_f32(c, 402, 0.5).into_iter().map(f32::exp).collect();
    let inv_b: Vec<f32> = lcg_f32(c, 403, 0.5)
        .into_iter()
        .map(|v| 1.0 / (v.exp() + 1e-9))
        .collect();

    let up_ref = f64_to_f32_vec(&cpu_kaiser_upsample_2x_snake_f64(
        &x,
        &w_even,
        &w_odd,
        &exp_a,
        &inv_b,
        (1, t, c),
    ));
    let dn_ref = f64_to_f32_vec(&cpu_kaiser_downsample_2x_f64(
        &up_ref,
        &base_filt,
        (1, t, c),
    ));

    let arena = ScratchArena::new(&g.ctx, 1024 * 1024).unwrap();
    let (xb, web, wob, wdb, eab, ibb) = (
        g.buf(&x).unwrap(),
        g.buf(&w_even).unwrap(),
        g.buf(&w_odd).unwrap(),
        g.buf(&base_filt).unwrap(),
        g.buf(&exp_a).unwrap(),
        g.buf(&inv_b).unwrap(),
    );
    let (mid, out) = (
        arena.alloc_f32(2 * t * c).unwrap(),
        arena.alloc_f32(t * c).unwrap(),
    );
    g.exec(|batch| {
        g.kaiser_up(
            batch,
            xb.sl(),
            (web.sl(), wob.sl(), eab.sl(), ibb.sl()),
            mid,
            (1, t, c),
        );
        g.audio
            .kaiser_downsample_2x_f32(batch, mid, wdb.sl(), out, 1, t, c);
    })
    .unwrap();
    assert!(max_abs_diff(&mid.read_vec::<f32>(2 * t * c).unwrap(), &up_ref) < 1e-5);
    assert!(max_abs_diff(&out.read_vec::<f32>(t * c).unwrap(), &dn_ref) < 1e-5);
}

#[test]
fn test_asr_f16_gemm_and_fsmn_parity() {
    let g = gpu();
    let (m, k, n) = (36, 64, 48);
    let (x_h, w_h, bias) = (
        to_f16_vec(&lcg_f32(m * k, 501, 0.5)),
        to_f16_vec(&lcg_f32(n * k, 502, 0.5)),
        lcg_f32(n, 503, 0.1),
    );
    let (x_q, w_q): (Vec<f32>, Vec<f32>) = (
        x_h.iter().map(|v| v.to_f32()).collect(),
        w_h.iter().map(|v| v.to_f32()).collect(),
    );
    let exp: Vec<f32> = cpu_matmul_f64(&x_q, &w_q, Some(&bias), (m, k, n))
        .into_iter()
        .map(|v| f16::from_f32(v as f32).to_f32().max(0.0))
        .collect();

    let (xb, wb, bb) = (
        g.buf(&x_h).unwrap(),
        g.buf(&w_h).unwrap(),
        g.buf(&bias).unwrap(),
    );
    let [yb, y_relu] = g.alloc_u16_n(m * n).unwrap();
    g.exec(|batch| {
        g.asr
            .matmul_f16(batch, xb.sl(), wb.sl(), Some(bb.sl()), yb.sl(), m, k, n);
        g.asr.elem_f16(
            batch,
            yb.sl(),
            None,
            y_relu.sl(),
            m * n,
            ElemF16Op::Relu,
            1.0,
        );
    })
    .unwrap();
    let err = max_abs_diff(&read_f16_f32(&y_relu, m * n).unwrap(), &exp);
    assert!(err < 1e-2, "f16 gemm+relu err={err}");

    let u_in = g.buf(&[-2.0_f32, -0.5, 0.0, 0.5, 2.0, 3.0]).unwrap();
    let (u_out, g_out) = (g.alloc_f32(6).unwrap(), g.alloc_f32(3).unwrap());
    g.exec(|batch| {
        g.ops
            .unary_act_f32(batch, u_in.sl(), u_out.sl(), 6, UnaryAct::GeluExact);
        g.ops
            .gated_split_f32(batch, u_in.sl(), g_out.sl(), 1, 3, GatedSplitMode::GeGlu);
    })
    .unwrap();
    assert!((read_f32(&u_out, 6).unwrap()[3] - 0.34573123).abs() < 1e-4);
}

#[test]
fn test_layernorm_and_dw_conv1d_parity() {
    let g = gpu();
    let (rows, cols, eps) = (37, 384, 1e-6_f32);
    let (x, w, b) = (
        lcg_f32(rows * cols, 701, 2.0),
        lcg_f32(cols, 702, 1.0),
        lcg_f32(cols, 703, 0.5),
    );
    let (xb, wb, bb, yb) = (
        g.buf(&x).unwrap(),
        g.buf(&w).unwrap(),
        g.buf(&b).unwrap(),
        g.alloc_f32(rows * cols).unwrap(),
    );
    g.exec(|batch| {
        g.ops.layernorm_f32(
            batch,
            xb.sl(),
            Some(wb.sl()),
            Some(bb.sl()),
            yb.sl(),
            rows,
            cols,
            eps,
        )
    })
    .unwrap();
    let err_ln = max_abs_diff(
        &read_f32(&yb, rows * cols).unwrap(),
        &f64_to_f32_vec(&cpu_layernorm_f64(
            &x,
            Some(&w),
            Some(&b),
            (rows, cols, eps),
        )),
    );
    assert!(err_ln < 1e-5, "layernorm err={err_ln}");

    let (t, c, k, pad) = (32, 384, 7, 3i32);
    let (cx, cw, cb) = (
        lcg_f32(t * c, 704, 1.0),
        lcg_f32(c * k, 705, 0.5),
        lcg_f32(c, 706, 0.1),
    );
    let (cxb, cwb, cbb, cyb) = (
        g.buf(&cx).unwrap(),
        g.buf(&cw).unwrap(),
        g.buf(&cb).unwrap(),
        g.alloc_f32(t * c).unwrap(),
    );
    let dw_dims = (1, t, t, c, k, 1, 1, pad);
    g.exec(|batch| {
        g.dw_conv1d(
            batch,
            (cxb.sl(), cwb.sl(), cyb.sl()),
            Some(cbb.sl()),
            dw_dims,
        )
    })
    .unwrap();
    let err_dw = max_abs_diff(
        &read_f32(&cyb, t * c).unwrap(),
        &f64_to_f32_vec(&cpu_dw_conv1d_f64(&cx, &cw, Some(&cb), dw_dims)),
    );
    assert!(err_dw < 1e-5, "dw_conv1d err={err_dw}");

    let (m, kk, n) = (64, 1024, 2048);
    let (gx, gw, gb) = (
        lcg_f32(m * kk, 707, 0.5),
        lcg_f32(n * kk, 708, 0.5),
        lcg_f32(n, 709, 0.1),
    );
    let got_g = g.run_matmul_f32(&gx, &gw, Some(&gb), (m, kk, n)).unwrap();
    let mut worst_g = 0.0_f32;
    for r in [0, 31, 32, 63] {
        for col in [0, 17, 1023, 2047] {
            let acc: f64 = f64::from(gb[col])
                + (0..kk)
                    .map(|j| f64::from(gx[r * kk + j]) * f64::from(gw[col * kk + j]))
                    .sum::<f64>();
            worst_g = worst_g.max((got_g[r * n + col] - acc as f32).abs());
        }
    }
    assert!(
        worst_g < if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 },
        "large f32_gemm err={worst_g}"
    );

    let (ct, ci, co, ck, cpad) = (32, 128, 64, 7, 3i32);
    let (cx2, cw2, cb2) = (
        lcg_f32(ct * ci, 710, 0.5),
        lcg_f32(co * ck * ci, 711, 0.25),
        lcg_f32(co, 712, 0.1),
    );
    let (cx2b, cw2b, cb2b, cy2b) = (
        g.buf(&cx2).unwrap(),
        g.buf(&cw2).unwrap(),
        g.buf(&cb2).unwrap(),
        g.alloc_f32(ct * co).unwrap(),
    );
    let c1d_dims = (1, ct, ct, ci, co, ck, 1, 1, cpad, 1);
    g.exec(|batch| {
        g.conv1d(
            batch,
            (cx2b.sl(), cw2b.sl(), cy2b.sl()),
            Some(cb2b.sl()),
            c1d_dims,
        )
    })
    .unwrap();
    let err_c1d = max_abs_diff(
        &read_f32(&cy2b, ct * co).unwrap(),
        &f64_to_f32_vec(&cpu_conv1d_f64(&cx2, &cw2, Some(&cb2), c1d_dims)),
    );
    assert!(err_c1d < 1e-4, "conv1d_f32 err={err_c1d}");

    let (sm, sk, sn) = (32, 8, 64);
    let (sx, sw, sb) = (
        lcg_f32(sm * sk, 713, 1.0),
        lcg_f32(sn * sk, 714, 0.5),
        lcg_f32(sn, 715, 0.1),
    );
    let got_s = g.run_matmul_f32(&sx, &sw, Some(&sb), (sm, sk, sn)).unwrap();
    let err_s = max_abs_diff(
        &got_s,
        &f64_to_f32_vec(&cpu_matmul_f64(&sx, &sw, Some(&sb), (sm, sk, sn))),
    );
    assert!(
        err_s < if cfg!(feature = "cuda") { 2e-3 } else { 1e-5 },
        "small-K matmul_f32 err={err_s}"
    );
}

#[test]
fn test_fused_kaiser_act1d_and_bf16_cfm_kernels_parity() {
    let g = gpu();
    let (b, t, c) = (2, 71, 37);
    let exp_a: Vec<f32> = lcg_f32(c, 805, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect();
    let inv_b: Vec<f32> = lcg_f32(c, 806, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.2)
        .collect();
    let (xb, web, wob, wdb, eab, ibb) = (
        g.buf(&lcg_f32(b * t * c, 801, 1.0)).unwrap(),
        g.buf(&lcg_f32(6, 802, 0.4)).unwrap(),
        g.buf(&lcg_f32(6, 803, 0.4)).unwrap(),
        g.buf(&lcg_f32(12, 804, 0.25)).unwrap(),
        g.buf(&exp_a).unwrap(),
        g.buf(&inv_b).unwrap(),
    );
    let up_tmp = g.alloc_f32(b * 2 * t * c).unwrap();
    let [y_ref, y_fused] = g.alloc_f32_n(b * t * c).unwrap();
    g.exec(|batch| {
        g.kaiser_up(
            batch,
            xb.sl(),
            (web.sl(), wob.sl(), eab.sl(), ibb.sl()),
            up_tmp.sl(),
            (b, t, c),
        );
        g.audio
            .kaiser_downsample_2x_f32(batch, up_tmp.sl(), wdb.sl(), y_ref.sl(), b, t, c);
        g.kaiser_act(
            batch,
            xb.sl(),
            (web.sl(), wob.sl(), wdb.sl(), eab.sl(), ibb.sl()),
            y_fused.sl(),
            (b, t, c),
        );
    })
    .unwrap();
    let err_kaiser = max_abs_diff(
        &read_f32(&y_ref, b * t * c).unwrap(),
        &read_f32(&y_fused, b * t * c).unwrap(),
    );
    assert!(err_kaiser < 1e-5, "kaiser_act1d_f32 err={err_kaiser}");

    let (ab, al, ah, ad) = (2, 71, 4, 64);
    let qkv_b = to_bf16_bits(&lcg_f32(ab * al * 3 * ah * ad, 810, 0.5));
    let mut cos_t = vec![0.0_f32; al * (ad / 2)];
    let mut sin_t = vec![0.0_f32; al * (ad / 2)];
    for l in 0..al {
        for p in 0..(ad / 2) {
            let ang = l as f32 * 0.13 + p as f32 * 0.07;
            cos_t[l * (ad / 2) + p] = ang.cos();
            sin_t[l * (ad / 2) + p] = ang.sin();
        }
    }
    let elems = ab * al * ah * ad;
    let (qkv_buf, cos_buf, sin_buf) = (
        g.buf(&qkv_b).unwrap(),
        g.buf(&cos_t).unwrap(),
        g.buf(&sin_t).unwrap(),
    );
    let [q_buf, k_buf, v_buf, o_buf] = g.alloc_u16_n(elems).unwrap();
    let scale = 1.0_f32 / (ad as f32).sqrt();
    g.exec(|batch| {
        g.ops.split_qkv_rope_traditional_bf16(
            batch,
            qkv_buf.sl(),
            q_buf.sl(),
            k_buf.sl(),
            v_buf.sl(),
            cos_buf.sl(),
            sin_buf.sl(),
            ab,
            al,
            ah,
            ad,
        );
        g.sdpa_bf16(
            batch,
            (q_buf.sl(), k_buf.sl(), v_buf.sl(), o_buf.sl()),
            (ab, al, al, ah, ah, scale),
        );
    })
    .unwrap();
    let (got_q, got_k, got_v, got_o) = (
        read_bf16_f32(&q_buf, elems).unwrap(),
        read_bf16_f32(&k_buf, elems).unwrap(),
        read_bf16_f32(&v_buf, elems).unwrap(),
        read_bf16_f32(&o_buf, elems).unwrap(),
    );

    let mut max_sdpa_err = 0.0_f32;
    for bi in 0..ab {
        for h in 0..ah {
            for qi in [0, 31, 32, 70] {
                let mut scores: Vec<f32> = (0..al)
                    .map(|ki| {
                        (0..ad)
                            .map(|d| {
                                got_q[((bi * al + qi) * ah + h) * ad + d]
                                    * got_k[((bi * al + ki) * ah + h) * ad + d]
                            })
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for d in 0..ad {
                    let acc: f32 = (0..al)
                        .map(|ki| (scores[ki] / sum) * got_v[((bi * al + ki) * ah + h) * ad + d])
                        .sum();
                    max_sdpa_err =
                        max_sdpa_err.max((got_o[((bi * al + qi) * ah + h) * ad + d] - acc).abs());
                }
            }
        }
    }
    assert!(max_sdpa_err < 2e-2, "sdpa_full_d64_bf16 err={max_sdpa_err}");
}
