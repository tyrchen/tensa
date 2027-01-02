//! Strictly orthogonal hardware-poison, canary OOB sentinel, non-zero offset slice, and
//! causal/masked/batched NaN isolation E2E suite for `index-tts-metal-runtime`
//! (`clade:VP-50` Domain D40).
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::sync::Arc;

use common::{
    TestResult, assert_bf16_close, assert_f32_bit_exact, assert_f32_close, assert_u16_bit_exact,
    bytes_to_f32, bytes_to_u16,
    cpu_ref::{
        cpu_conv_transpose1d_f64, cpu_conv1d_f64, cpu_dw_conv1d_f64, cpu_im2col_1d_f32,
        cpu_kaiser_downsample_2x_f64, cpu_kaiser_upsample_2x_snake_f64, cpu_matmul_bf16_f64,
        cpu_matmul_deq_f64, cpu_matmul_f64, cpu_sdpa_causal_kv_f64, cpu_sdpa_full_f64,
    },
    f32_to_bytes,
    metal::{
        BufSl, CANARY_BYTES, alloc_canary_out, alloc_guarded_f32, canary_bytes, gpu, pack_q8_f32,
        snake_params, verify_arena_moats,
    },
    pseudo_bf16_bits, pseudo_f16_bits, pseudo_f32, to_bf16_bits, to_f16_bits, u16_to_bytes,
};
use half::{bf16, f16};
use tempfile::tempdir;
use tensa_index_tts::metal_runtime::{
    AudioMetalOps, MetalContext, MetalOps, SafetensorsReader, ScratchArena,
    asr_ops::ElemF16Op,
    ops::{BinaryOp, GatedSplitMode, UnaryAct},
};

fn build_masked_kv_poison<T: Copy>(
    k_c: &[T],
    v_c: &[T],
    b: usize,
    l_k: usize,
    valid_k: usize,
    stride: usize,
    nan: T,
) -> (Vec<T>, Vec<T>, Vec<u8>) {
    let (mut k_p, mut v_p, mut mask) = (k_c.to_vec(), v_c.to_vec(), vec![0_u8; b * l_k]);
    for bi in 0..b {
        for ki in 0..l_k {
            if ki < valid_k {
                mask[bi * l_k + ki] = 1;
            } else {
                let off = (bi * l_k + ki) * stride;
                k_p[off..off + stride].fill(nan);
                v_p[off..off + stride].fill(nan);
            }
        }
    }
    (k_p, v_p, mask)
}

// ===========================================================================
// Group A: Canary OOB Sentinels — GPT/Norm/Quant/DiT/CFM/ASR (Tests 1-17)
// ===========================================================================

#[test]
fn test_canary_oob_matmul_f32_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k, use_bias) in &[
        (1, 1, 37, true),
        (1, 37, 64, false),
        (3, 19, 37, true),
        (7, 37, 64, false),
        (17, 65, 128, true),
        (33, 37, 64, true),
        (65, 65, 64, false),
    ] {
        let x = pseudo_f32(m * k, 100 + (m * 17 + n) as u64, 0.3);
        let w = pseudo_f32(n * k, 200 + (n * 13 + k) as u64, 0.3);
        let b = pseudo_f32(n, 300 + n as u64, 0.2);
        let xb = g.guarded_f32(&x)?;
        let wb = g.guarded_f32(&w)?;
        let bb = g.guarded_f32(&b)?;
        let yb = g.canary_f32(m * n)?;
        g.run(|batch| {
            let bias_opt = use_bias.then(|| bb.s()).transpose()?;
            g.ops
                .matmul_f32(batch, xb.s()?, wb.s()?, bias_opt, yb.s()?, m, k, n);
            Ok(())
        })?;
        let got = yb.verify_f32(&format!("matmul_f32_{m}x{n}x{k}"))?;
        let want = cpu_matmul_f64(&x, &w, use_bias.then_some(&b[..]), (m, k, n));
        assert_f32_close(&got, &want, 2e-3, &format!("matmul_f32 {m}x{n}x{k}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_qmatmul_f32_q8_group32_and_group64_prime_dims() -> TestResult {
    let g = gpu();
    for &(m, n, k, gs) in &[
        (1, 19, 64, 32),
        (7, 37, 64, 64),
        (17, 37, 128, 32),
        (33, 19, 128, 64),
    ] {
        let x = pseudo_f32(m * k, 400 + m as u64 + gs as u64, 0.3);
        let w = pseudo_f32(n * k, 500 + n as u64 + gs as u64, 0.3);
        let b = pseudo_f32(n, 600 + n as u64, 0.2);
        let (wq, sc, zr, deq) = pack_q8_f32(&w, n, k, gs);
        let xb = g.guarded_f32(&x)?;
        let wqb = g.buf(&wq)?;
        let scb = g.guarded_f32(&sc)?;
        let zrb = g.guarded_f32(&zr)?;
        let bb = g.guarded_f32(&b)?;
        let yb = g.canary_f32(m * n)?;
        g.run(|batch| {
            g.ops.qmatmul_f32(
                batch,
                xb.s()?,
                wqb.sl(),
                scb.s()?,
                zrb.s()?,
                Some(bb.s()?),
                yb.s()?,
                m,
                k,
                n,
                gs,
            );
            Ok(())
        })?;
        let got = yb.verify_f32(&format!("qmatmul_{m}x{n}x{k}_gs{gs}"))?;
        assert_f32_close(
            &got,
            &cpu_matmul_deq_f64(&x, &deq, Some(&b), (m, k, n)),
            2e-3,
            &format!("qmatmul {m}x{n}x{k} gs={gs}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_linear_bf16_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k) in &[
        (1, 19, 64),
        (3, 37, 128),
        (7, 65, 64),
        (17, 37, 128),
        (33, 65, 128),
        (65, 19, 64),
    ] {
        let x = pseudo_bf16_bits(m * k, 700 + (m * 11 + n) as u64, 0.25);
        let w = pseudo_bf16_bits(n * k, 800 + (n * 17 + k) as u64, 0.25);
        let b = pseudo_bf16_bits(n, 900 + n as u64, 0.15);
        let xb = g.guarded_bf16(&x)?;
        let wb = g.buf(&w)?;
        let bb = g.buf(&b)?;
        let yb = g.canary_u16(m * n)?;
        g.run(|batch| {
            g.ops
                .linear_bf16(batch, xb.s()?, &wb, Some(&bb), yb.s()?, m, k, n)?;
            Ok(())
        })?;
        let got = yb.verify_u16(&format!("linear_bf16_{m}x{n}x{k}"))?;
        assert_bf16_close(
            &got,
            &cpu_matmul_bf16_f64(&x, &w, Some(&b), (m, k, n)),
            6e-2,
            &format!("linear_bf16 {m}x{n}x{k}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_layernorm_rmsnorm_l2norm_f32_prime_dims() -> TestResult {
    let g = gpu();
    for &(rows, cols) in &[(7_usize, 67_usize), (5, 131)] {
        let xb = g.guarded_f32(&pseudo_f32(rows * cols, 1000 + cols as u64, 1.5))?;
        let wb = g.guarded_f32(&pseudo_f32(cols, 1050 + cols as u64, 1.0))?;
        let bb = g.guarded_f32(&pseudo_f32(cols, 1080 + cols as u64, 0.3))?;
        let [ln_a, ln_n, rms_w, rms_u, l2] = g.canary_f32_n(rows * cols)?;
        g.run(|batch| {
            g.ops.layernorm_f32(
                batch,
                xb.s()?,
                Some(wb.s()?),
                Some(bb.s()?),
                ln_a.s()?,
                rows,
                cols,
                1e-5,
            );
            g.ops
                .layernorm_f32(batch, xb.s()?, None, None, ln_n.s()?, rows, cols, 1e-5);
            g.ops
                .rmsnorm_f32(batch, xb.s()?, Some(wb.s()?), rms_w.s()?, rows, cols, 1e-6);
            g.ops
                .rmsnorm_f32(batch, xb.s()?, None, rms_u.s()?, rows, cols, 1e-6);
            g.ops.l2_norm_f32(batch, xb.s()?, l2.s()?, rows, cols, 1e-6);
            Ok(())
        })?;
        g.check_all_finite_f32(&[
            ("ln_aff", &ln_a),
            ("ln_noaff", &ln_n),
            ("rms_w", &rms_w),
            ("rms_u", &rms_u),
            ("l2", &l2),
        ])?;
    }
    Ok(())
}

#[test]
fn test_canary_oob_groupnorm1_and_eval_batchnorm_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, t, c) = (3, 13, 23);
    let n = b * t * c;
    let xb = g.guarded_f32(&pseudo_f32(n, 1101, 1.5))?;
    let wb = g.guarded_f32(&pseudo_f32(c, 1102, 1.0))?;
    let bb = g.guarded_f32(&pseudo_f32(c, 1103, 0.3))?;
    let [gn0, gn1, bn0, bn1] = g.canary_f32_n(n)?;
    g.run(|batch| {
        for (buf, mish) in [(&gn0, false), (&gn1, true)] {
            g.ops.groupnorm1_f32(
                batch,
                xb.s()?,
                wb.s()?,
                bb.s()?,
                buf.s()?,
                b,
                t,
                c,
                1e-5,
                mish,
            );
        }
        for (buf, relu) in [(&bn0, false), (&bn1, true)] {
            g.ops
                .eval_batchnorm_f32(batch, xb.s()?, wb.s()?, bb.s()?, buf.s()?, b * t, c, relu);
        }
        Ok(())
    })?;
    g.check_all_finite_f32(&[("gn0", &gn0), ("gn1", &gn1), ("bn0", &bn0), ("bn1", &bn1)])
}

#[test]
fn test_canary_oob_unary_gated_split_swiglu_clip_binary_affine_f32() -> TestResult {
    let g = gpu();
    let (count, rows, dim) = (137, 7, 37);
    let ab = g.guarded_f32(&pseudo_f32(count, 1201, 2.0))?;
    let bb = g.guarded_f32(&pseudo_f32(count, 1202, 1.5))?;
    let gsb = g.guarded_f32(&pseudo_f32(rows * 2 * dim, 1203, 1.5))?;
    let [o_un, o_sw, o_cl, o_bi, o_af] = g.canary_f32_n(count)?;
    let o_gs = g.canary_f32(rows * dim)?;
    g.run(|batch| {
        g.ops
            .unary_act_f32(batch, ab.s()?, o_un.s()?, count, UnaryAct::Silu);
        g.ops.swiglu_f32(batch, ab.s()?, bb.s()?, o_sw.s()?, count);
        g.ops.clip_f32(batch, ab.s()?, o_cl.s()?, count, -0.5, 0.5);
        g.ops.binary_f32(
            batch,
            ab.s()?,
            bb.s()?,
            o_bi.s()?,
            count,
            BinaryOp::Add,
            1.0,
        );
        g.ops
            .affine_scalar_f32(batch, ab.s()?, o_af.s()?, count, 1.5, -0.25);
        g.ops.gated_split_f32(
            batch,
            gsb.s()?,
            o_gs.s()?,
            rows,
            dim,
            GatedSplitMode::SwiGlu,
        );
        Ok(())
    })?;
    g.check_all_finite_f32(&[
        ("unary", &o_un),
        ("swiglu", &o_sw),
        ("clip", &o_cl),
        ("binary", &o_bi),
        ("affine", &o_af),
        ("gated_split", &o_gs),
    ])
}

#[test]
fn test_canary_oob_adaln_gated_residual_cfm_euler_step_f32() -> TestResult {
    let g = gpu();
    let (b, t, c) = (3, 11, 37);
    let n = b * t * c;
    let x = pseudo_f32(n, 1301, 1.0);
    let xb = g.guarded_f32(&x)?;
    let rb = g.guarded_f32(&pseudo_f32(n, 1302, 1.0))?;
    let vcb = g.guarded_f32(&pseudo_f32(n, 1303, 0.5))?;
    let vub = g.guarded_f32(&pseudo_f32(n, 1304, 0.5))?;
    let scb = g.guarded_f32(&pseudo_f32(b * c, 1305, 0.5))?;
    let shb = g.guarded_f32(&pseudo_f32(b * c, 1306, 0.3))?;
    let gtb = g.guarded_f32(&pseudo_f32(b * c, 1307, 0.8))?;
    let colb = g.guarded_f32(&pseudo_f32(c, 1308, 0.4))?;
    let rowb = g.guarded_f32(&pseudo_f32(b * t, 1309, 0.6))?;
    let [o_ada, o_gr, o_bc, o_br] = g.canary_f32_n(n)?;
    let o_cfm = g.canary_inout_f32(&x)?;
    g.run(|batch| {
        g.ops
            .adaln_modulate_f32(batch, xb.s()?, scb.s()?, shb.s()?, o_ada.s()?, b, t, c);
        g.ops
            .gated_residual_f32(batch, rb.s()?, xb.s()?, gtb.s()?, o_gr.s()?, b, t, c);
        g.ops
            .cfm_cfg_euler_step_f32(batch, o_cfm.s()?, vcb.s()?, vub.s()?, n, 0.04, 0.7);
        g.ops
            .broadcast_col_f32(batch, xb.s()?, colb.s()?, o_bc.s()?, b * t, c, false);
        g.ops
            .broadcast_row_mul_f32(batch, xb.s()?, rowb.s()?, o_br.s()?, b * t, c);
        Ok(())
    })?;
    g.check_all_finite_f32(&[
        ("adaln", &o_ada),
        ("gated_res", &o_gr),
        ("cfm_euler", &o_cfm),
        ("bcol", &o_bc),
        ("brow", &o_br),
    ])
}

#[test]
fn test_canary_oob_embedding_concat_slice_repeat_transpose_copy_argmax_f32() -> TestResult {
    let g = gpu();
    let (vocab, dim, rows, ca, cb) = (17, 37, 7, 13, 19);
    let ids = [0_i32, 16, -1, 17, 5, 100, 3];
    let tab_buf = g.guarded_f32(&pseudo_f32(vocab * dim, 1401, 1.0))?;
    let ids_buf = g.buf(&ids)?;
    let a = pseudo_f32(rows * ca, 1402, 1.0);
    let ab = g.guarded_f32(&a)?;
    let bb = g.guarded_f32(&pseudo_f32(rows * cb, 1403, 1.0))?;
    let o_emb = g.canary_f32(ids.len() * dim)?;
    let o_cat = g.canary_f32(rows * (ca + cb))?;
    let o_slc = g.canary_f32(rows * 11)?;
    let o_rep = g.canary_f32(2 * rows * ca)?;
    let [o_tr, o_cp] = g.canary_f32_n(rows * ca)?;
    let o_arg = g.canary_u32(rows)?;
    g.run(|batch| {
        g.ops.embedding_gather_f32(
            batch,
            tab_buf.s()?,
            ids_buf.sl(),
            o_emb.s()?,
            ids.len(),
            dim,
            vocab,
        );
        g.ops
            .concat_last_dim_f32(batch, ab.s()?, bb.s()?, o_cat.s()?, rows, ca, cb);
        g.ops
            .slice_last_dim_f32(batch, bb.s()?, o_slc.s()?, rows, cb, 5, 11);
        g.ops
            .repeat_2x_f32(batch, ab.s()?, o_rep.s()?, rows, ca, true);
        g.ops.transpose_2d_f32(batch, ab.s()?, o_tr.s()?, rows, ca);
        g.ops.copy_f32(batch, ab.s()?, o_cp.s()?, a.len());
        g.ops.argmax_f32(batch, bb.s()?, o_arg.s()?, rows, cb);
        Ok(())
    })?;
    o_emb.verify_finite_f32("emb")?;
    g.check_all(&[
        ("concat_f32", &o_cat),
        ("slice_f32", &o_slc),
        ("repeat_2x", &o_rep),
        ("transpose_2d", &o_tr),
        ("argmax_f32", &o_arg),
    ])?;
    assert_f32_bit_exact(&o_cp.verify_f32("copy_f32")?, &a, "copy_f32 bit-exact");
    Ok(())
}

#[test]
fn test_canary_oob_bf16_dit_rmsnorm_adaln_swiglu_add_scaled_concat_copy() -> TestResult {
    let g = gpu();
    let (rows, d) = (7, 71);
    let x = pseudo_bf16_bits(rows * d, 1501, 1.0);
    let xb = g.guarded_bf16(&x)?;
    let yb = g.guarded_bf16(&pseudo_bf16_bits(rows * d, 1502, 0.8))?;
    let gub = g.guarded_bf16(&pseudo_bf16_bits(rows * 2 * d, 1503, 1.5))?;
    let nwb = g.guarded_f32(&pseudo_f32(d, 1504, 1.0))?;
    let wbb = g.guarded_f32(&pseudo_f32(2 * d, 1505, 0.5))?;
    let xfb = g.guarded_f32(&pseudo_f32(rows * d, 1506, 1.2))?;
    let [o_ada, o_sw, o_as, o_cp, o_to_bf] = g.canary_u16_n(rows * d)?;
    let o_cat = g.canary_u16(rows * 2 * d)?;
    let o_to_f32 = g.canary_f32(rows * d)?;
    g.run(|batch| {
        g.ops.rmsnorm_adaln_bf16(
            batch,
            xb.s()?,
            nwb.s()?,
            wbb.s()?,
            o_ada.s()?,
            rows,
            d,
            1e-6,
        );
        g.ops
            .swiglu_split_bf16(batch, gub.s()?, o_sw.s()?, rows, d)?;
        g.ops
            .add_scaled_bf16(batch, xb.s()?, yb.s()?, o_as.s()?, 0.25, rows * d)?;
        g.ops
            .concat_last_dim_bf16(batch, xb.s()?, yb.s()?, o_cat.s()?, rows, d, d);
        g.ops.copy_bf16(batch, xb.s()?, o_cp.s()?, rows * d);
        g.ops.f32_to_bf16(batch, xfb.s()?, o_to_bf.s()?, rows * d)?;
        g.ops.bf16_to_f32(batch, xb.s()?, o_to_f32.s()?, rows * d)?;
        Ok(())
    })?;
    g.check_all(&[
        ("rmsnorm_adaln_bf16", &o_ada),
        ("swiglu_split_bf16", &o_sw),
        ("add_scaled_bf16", &o_as),
        ("concat_bf16", &o_cat),
        ("f32_to_bf16", &o_to_bf),
        ("bf16_to_f32", &o_to_f32),
    ])?;
    assert_u16_bit_exact(&o_cp.verify_u16("copy_bf16")?, &x, "copy_bf16 bit-exact");
    Ok(())
}

#[test]
fn test_canary_oob_bf16_wavenet_act_rs_add_and_im2col_1d() -> TestResult {
    let g = gpu();
    let (b, t_in, c, k, stride, dil, pad) = (2, 13, 29, 5, 1, 2, 4_i32);
    let rows = b * t_in;
    let acts = g.guarded_bf16(&pseudo_bf16_bits(rows * 2 * c, 1601, 1.2))?;
    let gi = g.guarded_f32(&pseudo_f32(2 * c, 1602, 0.5))?;
    let rs = g.guarded_bf16(&pseudo_bf16_bits(rows * 2 * c, 1603, 0.8))?;
    let h = g.canary_inout_u16(&pseudo_bf16_bits(rows * c, 1604, 0.6))?;
    let x = g.guarded_bf16(&pseudo_bf16_bits(b * t_in * c, 1605, 0.7))?;
    let [o_act, o_skip] = g.canary_u16_n(rows * c)?;
    let o_col = g.canary_u16(b * t_in * k * c)?;
    g.run(|batch| {
        g.ops
            .wavenet_act_bf16(batch, acts.s()?, gi.s()?, o_act.s()?, rows, c);
        g.ops
            .wavenet_rs_add_bf16(batch, rs.s()?, h.s()?, o_skip.s()?, rows, c, true);
        g.ops.im2col_1d_bf16(
            batch,
            x.s()?,
            o_col.s()?,
            b,
            t_in,
            t_in,
            c,
            k,
            stride,
            dil,
            pad,
        );
        Ok(())
    })?;
    g.check_all(&[
        ("wavenet_act", &o_act),
        ("wavenet_rs_h", &h),
        ("wavenet_rs_skip", &o_skip),
        ("im2col_1d_bf16", &o_col),
    ])
}

#[test]
fn test_canary_oob_bf16_split_qkv_rope_and_sdpa_full_d64_bf16() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2, 19, 3, 64);
    let qkv = g.guarded_bf16(&pseudo_bf16_bits(b * seq * 3 * nh * hd, 1701, 0.3))?;
    let cos = g.guarded_f32(&vec![1.0_f32; seq * (hd / 2)])?;
    let sin = g.guarded_f32(&vec![0.0_f32; seq * (hd / 2)])?;
    let [qo, ko, vo, ao] = g.canary_u16_n(b * seq * nh * hd)?;
    g.run(|batch| {
        g.ops.split_qkv_rope_traditional_bf16(
            batch,
            qkv.s()?,
            qo.s()?,
            ko.s()?,
            vo.s()?,
            cos.s()?,
            sin.s()?,
            b,
            seq,
            nh,
            hd,
        );
        g.sdpa_bf16(
            batch,
            (qo.s()?, ko.s()?, vo.s()?, ao.s()?),
            (b, seq, seq, nh, nh, 1.0 / (hd as f32).sqrt()),
        );
        Ok(())
    })?;
    g.check_all(&[
        ("split_qkv_q", &qo),
        ("split_qkv_k", &ko),
        ("split_qkv_v", &vo),
    ])?;
    ao.verify_finite_bf16("sdpa_d64_bf16")?;
    Ok(())
}

#[test]
fn test_canary_oob_rope_traditional_and_kv_cache_write_f32() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2, 7, 3, 32);
    let xb = g.canary_inout_f32(&pseudo_f32(b * seq * nh * hd, 1801, 0.8))?;
    let cos = g.guarded_f32(&vec![1.0_f32; 32 * (hd / 2)])?;
    let sin = g.guarded_f32(&vec![0.0_f32; 32 * (hd / 2)])?;

    let (kv_seq, kv_stride, pos_off, cap) = (5, 43, 7, 19);
    let kin = g.guarded_f32(&pseudo_f32(kv_seq * kv_stride, 1802, 0.5))?;
    let vin = g.guarded_f32(&pseudo_f32(kv_seq * kv_stride, 1803, 0.5))?;
    let kv_bytes = cap * kv_stride * 4;
    let kc = g.canary_inout(&canary_bytes(kv_bytes))?;
    let vc = g.canary_inout(&canary_bytes(kv_bytes))?;
    g.run(|batch| {
        g.ops
            .rope_traditional_f32(batch, xb.s()?, cos.s()?, sin.s()?, b, seq, nh, hd, 5);
        g.ops.kv_cache_write_f32(
            batch,
            kin.s()?,
            vin.s()?,
            kc.s()?,
            vc.s()?,
            kv_seq,
            kv_stride,
            pos_off,
        );
        Ok(())
    })?;
    xb.check("rope_trad_f32")?;
    let (kc_raw, vc_raw) = (
        kc.verify_bytes("kv_write_k")?,
        vc.verify_bytes("kv_write_v")?,
    );
    let row_b = kv_stride * 4;
    for pos in (0..pos_off).chain((pos_off + kv_seq)..cap) {
        let off = pos * row_b;
        for j in 0..row_b {
            assert_eq!(kc_raw[off + j], CANARY_BYTES[(off + j) & 3]);
            assert_eq!(vc_raw[off + j], CANARY_BYTES[(off + j) & 3]);
        }
    }
    Ok(())
}

#[test]
fn test_canary_oob_sdpa_causal_kv_and_gpt_head_attn_weights_f32() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, nh, nkv, hd) = (7, 23, 11, 6, 2, 64);
    let qb = g.guarded_f32(&pseudo_f32(l_q * nh * hd, 1901, 0.25))?;
    let kb = g.guarded_f32(&pseudo_f32(total_kv * nkv * hd, 1902, 0.25))?;
    let vb = g.guarded_f32(&pseudo_f32(total_kv * nkv * hd, 1903, 0.25))?;
    let kmb = g.guarded_f32(&pseudo_f32(total_kv * nh * hd, 1904, 0.25))?;
    let out = g.canary_f32(l_q * nh * hd)?;
    let attn_w = g.canary_f32(l_q * total_kv)?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        g.sdpa_causal(
            batch,
            (qb.s()?, kb.s()?, vb.s()?, out.s()?),
            (l_q, total_kv, q_off, nh, nkv, hd, scale),
        );
        g.ops.gpt_head_attn_weights_f32(
            batch,
            qb.s()?,
            kmb.s()?,
            attn_w.s()?,
            l_q,
            total_kv,
            q_off,
            nh,
            hd,
            3,
            scale,
        );
        Ok(())
    })?;
    g.check_all_finite_f32(&[("sdpa_causal_kv", &out), ("gpt_head_weights", &attn_w)])
}

#[test]
fn test_canary_oob_sdpa_full_f32_general_and_tiled_d64_prime_dims() -> TestResult {
    let g = gpu();
    for &(b, l_q, l_k, nh, nkv, hd) in &[(2, 5, 13, 4, 2, 48), (2, 19, 23, 4, 2, 64)] {
        let q = pseudo_f32(b * l_q * nh * hd, 2000 + hd as u64, 0.25);
        let k = pseudo_f32(b * l_k * nkv * hd, 2010 + hd as u64, 0.25);
        let v = pseudo_f32(b * l_k * nkv * hd, 2020 + hd as u64, 0.25);
        let (qb, kb, vb, out) = (
            g.guarded_f32(&q)?,
            g.guarded_f32(&k)?,
            g.guarded_f32(&v)?,
            g.canary_f32(q.len())?,
        );
        let scale = 1.0 / (hd as f32).sqrt();
        let dims = (b, l_q, l_k, nh, nkv, hd, scale);
        g.run(|batch| {
            g.sdpa_full(batch, (qb.s()?, kb.s()?, vb.s()?, out.s()?), None, dims);
            Ok(())
        })?;
        let got = out.verify_f32(&format!("sdpa_full_d{hd}"))?;
        let want = cpu_sdpa_full_f64(&q, &k, &v, None, None, dims);
        assert_f32_close(&got, &want, 1e-3, &format!("sdpa_full d={hd}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_rel_key_attn_and_rel_pos_attn_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2, 13, 3, 32);
    let n = b * seq * nh * hd;
    let qb = g.guarded_f32(&pseudo_f32(n, 2101, 0.25))?;
    let kb = g.guarded_f32(&pseudo_f32(n, 2102, 0.25))?;
    let vb = g.guarded_f32(&pseudo_f32(n, 2103, 0.25))?;
    let deb = g.guarded_f32(&pseudo_f32(17 * hd, 2104, 0.2))?;
    let pb = g.guarded_f32(&pseudo_f32((2 * seq - 1) * nh * hd, 2105, 0.2))?;
    let pub_ = g.guarded_f32(&pseudo_f32(nh * hd, 2106, 0.2))?;
    let pvb = g.guarded_f32(&pseudo_f32(nh * hd, 2107, 0.2))?;
    let [out_rk, out_rp] = g.canary_f32_n(n)?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        g.rel_key(
            batch,
            (qb.s()?, kb.s()?, vb.s()?, deb.s()?, out_rk.s()?),
            (b, seq, nh, hd, 8, 8, scale),
        );
        g.rel_pos(
            batch,
            (
                qb.s()?,
                kb.s()?,
                vb.s()?,
                pb.s()?,
                pub_.s()?,
                pvb.s()?,
                out_rp.s()?,
            ),
            None,
            (b, seq, nh, hd, scale),
        );
        Ok(())
    })?;
    g.check_all_finite_f32(&[("rel_key_attn", &out_rk), ("rel_pos_attn", &out_rp)])
}

#[test]
fn test_canary_oob_asr_f16_gemm_layernorm_elem_split_im2col_bmm_ctc() -> TestResult {
    let g = gpu();
    let (m, k, n, rows, dim) = (37, 64, 37, 7, 19);
    let xb = g.guarded_f16(&pseudo_f16_bits(m * k, 2201, 0.25))?;
    let wb = g.guarded_f16(&pseudo_f16_bits(n * k, 2202, 0.25))?;
    let bb = g.guarded_f32(&pseudo_f32(n, 2203, 0.1))?;
    let ln_w = g.guarded_f32(&vec![1.0_f32; k])?;
    let ln_b = g.guarded_f32(&vec![0.0_f32; k])?;
    let s3b = g.guarded_f16(&pseudo_f16_bits(rows * 3 * dim, 2204, 0.8))?;
    let im_in = g.guarded_f16(&pseudo_f16_bits(2 * rows * dim, 2205, 0.5))?;
    let ba = g.guarded_f16(&pseudo_f16_bits(2 * 5 * 7, 2206, 0.3))?;
    let bbm = g.guarded_f16(&pseudo_f16_bits(2 * 7 * 9, 2207, 0.3))?;
    let y_mm = g.canary_u16(m * n)?;
    let [y_ln, y_el] = g.canary_u16_n(m * k)?;
    let y_arg = g.canary_u32(m)?;
    let [sa, sb, sc] = g.canary_u16_n(rows * dim)?;
    let im_out = g.canary_u16(2 * rows * 3 * dim)?;
    let bmm_c = g.canary_u16(2 * 5 * 9)?;
    g.run(|batch| {
        g.asr
            .matmul_f16(batch, xb.s()?, wb.s()?, Some(bb.s()?), y_mm.s()?, m, k, n);
        g.asr
            .layernorm_f16(batch, xb.s()?, ln_w.s()?, ln_b.s()?, y_ln.s()?, m, k, 1e-5);
        g.asr
            .elem_f16(batch, xb.s()?, None, y_el.s()?, m * k, ElemF16Op::Relu, 1.0);
        g.asr.argmax_f16(batch, xb.s()?, y_arg.s()?, m, k);
        g.asr
            .split_3_f16(batch, s3b.s()?, sa.s()?, sb.s()?, sc.s()?, rows, dim);
        g.asr
            .im2col_k3_f16(batch, im_in.s()?, im_out.s()?, 2, rows, dim);
        g.asr
            .batched_bmm_nn_f16(batch, ba.s()?, bbm.s()?, bmm_c.s()?, 2, 5, 7, 9);
        Ok(())
    })?;
    g.check_all(&[
        ("asr_matmul_f16", &y_mm),
        ("asr_ln_f16", &y_ln),
        ("asr_elem_f16", &y_el),
        ("asr_argmax_f16", &y_arg),
        ("asr_split3_a", &sa),
        ("asr_split3_b", &sb),
        ("asr_split3_c", &sc),
        ("asr_im2col_f16", &im_out),
        ("asr_bmm_f16", &bmm_c),
    ])
}

#[test]
fn test_canary_oob_asr_f32_fsmn_split_im2col_bmm_argmax_ctc() -> TestResult {
    let g = gpu();
    let (b, t, ch, ks) = (2, 13, 19, 11);
    let xb = g.guarded_f32(&pseudo_f32(b * t * ch, 2301, 0.5))?;
    let wb = g.guarded_f32(&pseudo_f32(ch * ks, 2302, 0.2))?;
    let s2b = g.guarded_f32(&pseudo_f32(t * 2 * ch, 2303, 0.5))?;
    let ba = g.guarded_f32(&pseudo_f32(2 * 5 * 7, 2304, 0.3))?;
    let bb = g.guarded_f32(&pseudo_f32(2 * 7 * 11, 2305, 0.3))?;
    let o_fsmn = g.canary_f32(b * t * ch)?;
    let [o_a, o_b] = g.canary_f32_n(t * ch)?;
    let o_im = g.canary_f32(b * t * 3 * ch)?;
    let bc = g.canary_f32(2 * 5 * 11)?;
    let o_arg = g.canary_u32(b * t)?;
    g.run(|batch| {
        g.asr
            .dw_conv1d_fsmn_f32(batch, xb.s()?, wb.s()?, o_fsmn.s()?, b, t, ch, ks, 5, true);
        g.asr
            .split_2_f32(batch, s2b.s()?, o_a.s()?, o_b.s()?, t, ch);
        g.asr.im2col_k3_f32(batch, xb.s()?, o_im.s()?, b, t, ch);
        g.asr
            .batched_bmm_nn_f32(batch, ba.s()?, bb.s()?, bc.s()?, 2, 5, 7, 11);
        g.asr.argmax_f32(batch, xb.s()?, o_arg.s()?, b * t, ch);
        Ok(())
    })?;
    g.check_all(&[
        ("asr_fsmn_f32", &o_fsmn),
        ("asr_split2_a_f32", &o_a),
        ("asr_split2_b_f32", &o_b),
        ("asr_im2col_f32", &o_im),
        ("asr_bmm_f32", &bc),
        ("asr_argmax_f32", &o_arg),
    ])
}

// ===========================================================================
// Group B: BigVGAN / Audio Kernels Canary OOB + FP64 Parity (Tests 18-27)
// ===========================================================================

#[test]
fn test_canary_oob_bigvgan_dw_conv1d_f32_prime_and_dilated() -> TestResult {
    let g = gpu();
    let dims = (2, 19, 19, 23, 7, 1, 3, 9_i32);
    let (b, t_in, t_out, ch, ks, _, _, _) = dims;
    let (x, w, bias) = (
        pseudo_f32(b * t_in * ch, 2401, 0.6),
        pseudo_f32(ch * ks, 2402, 0.3),
        pseudo_f32(ch, 2403, 0.1),
    );
    let (xb, wb, bb, out) = (
        g.guarded_f32(&x)?,
        g.guarded_f32(&w)?,
        g.guarded_f32(&bias)?,
        g.canary_f32(b * t_out * ch)?,
    );
    g.run(|batch| {
        g.dw_conv1d(batch, (xb.s()?, wb.s()?, out.s()?), Some(bb.s()?), dims);
        Ok(())
    })?;
    assert_f32_close(
        &out.verify_f32("dw_conv1d_f32")?,
        &cpu_dw_conv1d_f64(&x, &w, Some(&bias), dims),
        1e-4,
        "dw_conv1d_f32 prime dilated",
    );
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_im2col_1d_f32_prime_strided_dilated() -> TestResult {
    let g = gpu();
    let dims = (2, 17, 9, 13, 5, 2, 2, 3_i32);
    let (b, t_in, t_out, c_in, ks, stride, dil, pad) = dims;
    let x = pseudo_f32(b * t_in * c_in, 2501, 1.0);
    let (xb, out) = (g.guarded_f32(&x)?, g.canary_f32(b * t_out * ks * c_in)?);
    g.run(|batch| {
        g.audio.im2col_1d_f32(
            batch,
            xb.s()?,
            out.s()?,
            b,
            t_in,
            t_out,
            c_in,
            ks,
            stride,
            dil,
            pad,
        );
        Ok(())
    })?;
    assert_f32_bit_exact(
        &out.verify_f32("im2col_1d_f32")?,
        &cpu_im2col_1d_f32(&x, dims),
        "im2col_1d_f32 bit-exact",
    );
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv1d_f32_general_and_grouped_prime_dims() -> TestResult {
    let g = gpu();
    for &(c_in, c_out, groups) in &[(11, 13, 1), (15, 21, 3)] {
        let dims = (2, 15, 15, c_in, c_out, 5, 1, 2, 4_i32, groups);
        let x = pseudo_f32(2 * 15 * c_in, 2600 + groups as u64, 0.5);
        let w = pseudo_f32(c_out * 5 * (c_in / groups), 2610 + groups as u64, 0.25);
        let bias = pseudo_f32(c_out, 2620 + groups as u64, 0.1);
        let got = g.canary_conv1d_f32(&x, &w, Some(&bias), dims, &format!("conv1d_g{groups}"))?;
        assert_f32_close(
            &got,
            &cpu_conv1d_f64(&x, &w, Some(&bias), dims),
            1e-3,
            &format!("conv1d g={groups}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv1d_f32_tiled_path_non_tile_aligned() -> TestResult {
    let g = gpu();
    let dims = (2, 37, 37, 19, 37, 3, 1, 3, 3_i32, 1);
    let (x, w, bias) = (
        pseudo_f32(2 * 37 * 19, 2701, 0.4),
        pseudo_f32(37 * 3 * 19, 2702, 0.2),
        pseudo_f32(37, 2703, 0.1),
    );
    let got = g.canary_conv1d_f32(&x, &w, Some(&bias), dims, "conv1d_tiled_prime")?;
    assert_f32_close(
        &got,
        &cpu_conv1d_f64(&x, &w, Some(&bias), dims),
        1e-3,
        "conv1d tiled prime",
    );
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv_transpose1d_general_and_tiled_left_skip() -> TestResult {
    let g = gpu();
    for &(c_in, c_out, t_in, stride, ks, left_skip) in
        &[(7, 11, 9, 4, 8, 2), (19, 23, 13, 5, 11, 3)]
    {
        let b = 2;
        let t_out = (t_in - 1) * stride + ks - 2 * left_skip;
        let dims = (b, t_in, t_out, left_skip, c_in, c_out, ks, stride);
        let x = pseudo_f32(b * t_in * c_in, 2800 + c_in as u64, 0.4);
        let w = pseudo_f32(c_out * ks * c_in, 2810 + c_out as u64, 0.2);
        let bias = pseudo_f32(c_out, 2820 + c_out as u64, 0.1);
        let (xb, wb, bb, out) = (
            g.guarded_f32(&x)?,
            g.guarded_f32(&w)?,
            g.guarded_f32(&bias)?,
            g.canary_f32(b * t_out * c_out)?,
        );
        g.run(|batch| {
            g.conv_tr1d(batch, (xb.s()?, wb.s()?, out.s()?), Some(bb.s()?), dims);
            Ok(())
        })?;
        let got = out.verify_f32(&format!("conv_tr1d_{c_in}->{c_out}"))?;
        assert_f32_close(
            &got,
            &cpu_conv_transpose1d_f64(&x, &w, Some(&bias), dims),
            2e-3,
            &format!("conv_transpose1d {c_in}->{c_out}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_kaiser_upsample_2x_snake_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, t_in, ch) = (2, 19, 37);
    let (x, w_even, w_odd) = (
        pseudo_f32(b * t_in * ch, 2901, 1.0),
        pseudo_f32(6, 2902, 0.5),
        pseudo_f32(6, 2903, 0.5),
    );
    let (exp_a, inv_b) = snake_params(ch, 2904);
    let (xb, web, wob, eab, ibb, out) = (
        g.guarded_f32(&x)?,
        g.guarded_f32(&w_even)?,
        g.guarded_f32(&w_odd)?,
        g.guarded_f32(&exp_a)?,
        g.guarded_f32(&inv_b)?,
        g.canary_f32(b * 2 * t_in * ch)?,
    );
    g.run(|batch| {
        g.kaiser_up(
            batch,
            xb.s()?,
            (web.s()?, wob.s()?, eab.s()?, ibb.s()?),
            out.s()?,
            (b, t_in, ch),
        );
        Ok(())
    })?;
    let want = cpu_kaiser_upsample_2x_snake_f64(&x, &w_even, &w_odd, &exp_a, &inv_b, (b, t_in, ch));
    assert_f32_close(
        &out.verify_f32("kaiser_up_snake")?,
        &want,
        2e-4,
        "kaiser_upsample_2x_snake",
    );
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_kaiser_downsample_2x_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, t_out, ch) = (2, 19, 37);
    let (x, w_dn) = (
        pseudo_f32(b * 2 * t_out * ch, 3001, 1.0),
        pseudo_f32(12, 3002, 0.3),
    );
    let (xb, wdb, out) = (
        g.guarded_f32(&x)?,
        g.guarded_f32(&w_dn)?,
        g.canary_f32(b * t_out * ch)?,
    );
    g.run(|batch| {
        g.audio
            .kaiser_downsample_2x_f32(batch, xb.s()?, wdb.s()?, out.s()?, b, t_out, ch);
        Ok(())
    })?;
    assert_f32_close(
        &out.verify_f32("kaiser_dn_2x")?,
        &cpu_kaiser_downsample_2x_f64(&x, &w_dn, (b, t_out, ch)),
        2e-4,
        "kaiser_downsample_2x",
    );
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_kaiser_act1d_fused_vs_unfused_canary_parity() -> TestResult {
    let g = gpu();
    let (b, t_len, ch) = (2, 37, 35);
    let (exp_a, inv_b) = snake_params(ch, 3105);
    let xb = g.guarded_f32(&pseudo_f32(b * t_len * ch, 3101, 1.0))?;
    let web = g.guarded_f32(&pseudo_f32(6, 3102, 0.4))?;
    let wob = g.guarded_f32(&pseudo_f32(6, 3103, 0.4))?;
    let wdb = g.guarded_f32(&pseudo_f32(12, 3104, 0.25))?;
    let eab = g.guarded_f32(&exp_a)?;
    let ibb = g.guarded_f32(&inv_b)?;
    let [out_fused, out_unfused] = g.canary_f32_n(b * t_len * ch)?;
    let mid = g.canary_f32(b * 2 * t_len * ch)?;
    g.run(|batch| {
        let k_w = (web.s()?, wob.s()?, wdb.s()?, eab.s()?, ibb.s()?);
        g.kaiser_act(batch, xb.s()?, k_w, out_fused.s()?, (b, t_len, ch));
        g.kaiser_up(
            batch,
            xb.s()?,
            (web.s()?, wob.s()?, eab.s()?, ibb.s()?),
            mid.s()?,
            (b, t_len, ch),
        );
        g.audio
            .kaiser_downsample_2x_f32(batch, mid.s()?, wdb.s()?, out_unfused.s()?, b, t_len, ch);
        Ok(())
    })?;
    mid.check("kaiser_act1d_mid")?;
    let got_f = out_fused.verify_f32("kaiser_act1d_fused")?;
    let want: Vec<f64> = out_unfused
        .verify_f32("kaiser_act1d_unfused")?
        .into_iter()
        .map(f64::from)
        .collect();
    assert_f32_close(&got_f, &want, 1e-4, "fused vs unfused kaiser_act1d");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv2d_and_fcm_flatten_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, hi, wi, ci, co, kh, kw, sh, sw, ph, pw) = (2, 11, 13, 7, 11, 3, 5, 2, 2, 1_i32, 2_i32);
    let (ho, wo) = (
        (hi + 2 * ph as usize - kh) / sh + 1,
        (wi + 2 * pw as usize - kw) / sw + 1,
    );
    let xb = g.guarded_f32(&pseudo_f32(b * hi * wi * ci, 3201, 0.5))?;
    let wb = g.guarded_f32(&pseudo_f32(co * kh * kw * ci, 3202, 0.2))?;
    let bb = g.guarded_f32(&pseudo_f32(co, 3203, 0.1))?;
    let [out, flat_out] = g.canary_f32_n(b * ho * wo * co)?;
    g.run(|batch| {
        g.conv2d(
            batch,
            (xb.s()?, wb.s()?, out.s()?),
            Some(bb.s()?),
            (b, hi, wi, ho, wo, ci, co, kh, kw, sh, sw, ph, pw),
        );
        g.audio
            .fcm_flatten_f32(batch, out.s()?, flat_out.s()?, b, ho, wo, co);
        Ok(())
    })?;
    g.check_all_finite_f32(&[("conv2d_f32", &out), ("fcm_flatten", &flat_out)])
}

#[test]
fn test_canary_oob_campplus_context_pool_stats_pool_ddof1_and_bwe_spec_head() -> TestResult {
    let g = gpu();
    let (b, t, ch, seg, frames, bins) = (3, 19, 23, 7, 13, 37);
    let xb = g.guarded_f32(&pseudo_f32(b * t * ch, 3301, 1.0))?;
    let spb = g.guarded_f32(&pseudo_f32(frames * 2 * bins, 3302, 2.0))?;
    let ctx_out = g.canary_f32(b * t * ch)?;
    let st_out = g.canary_f32(b * 2 * ch)?;
    let [o_re, o_im] = g.canary_f32_n(frames * bins)?;
    g.run(|batch| {
        g.audio
            .campplus_context_pool_f32(batch, xb.s()?, ctx_out.s()?, b, t, ch, seg);
        g.audio
            .stats_pool_ddof1_f32(batch, xb.s()?, st_out.s()?, b, t, ch);
        g.audio
            .bwe_spec_head_f32(batch, spb.s()?, o_re.s()?, o_im.s()?, frames, bins, 10.0);
        Ok(())
    })?;
    g.check_all(&[
        ("campplus_ctx_pool", &ctx_out),
        ("stats_pool_ddof1", &st_out),
    ])?;
    g.check_all_finite_f32(&[("bwe_re", &o_re), ("bwe_im", &o_im)])
}

// ===========================================================================
// Group C: NaN Poisoning Isolation (Tests 28-38)
// ===========================================================================

#[test]
fn test_nan_poison_sdpa_causal_kv_f32_future_kv_single_and_prefill() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, nh, nkv, hd) = (7, 32, 11, 4, 2, 64);
    let q = pseudo_f32(l_q * nh * hd, 3401, 0.25);
    let k_c = pseudo_f32(total_kv * nkv * hd, 3402, 0.25);
    let v_c = pseudo_f32(total_kv * nkv * hd, 3403, 0.25);
    let (mut k_p, mut v_p) = (k_c.clone(), v_c.clone());
    k_p[(q_off + 1) * nkv * hd..].fill(f32::NAN);
    v_p[(q_off + 1) * nkv * hd..].fill(f32::NAN);

    let qb = g.guarded_f32(&q)?;
    let (kc, vc, kp, vp) = (g.buf(&k_c)?, g.buf(&v_c)?, g.buf(&k_p)?, g.buf(&v_p)?);
    let [out_c, out_p] = g.canary_f32_n(q.len())?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        for (kb, vb, ob) in [(&kc, &vc, &out_c), (&kp, &vp, &out_p)] {
            g.sdpa_causal(
                batch,
                (qb.s()?, kb.sl(), vb.sl(), ob.s()?),
                (l_q, total_kv, q_off, nh, nkv, hd, scale),
            );
        }
        Ok(())
    })?;
    assert_f32_bit_exact(
        &out_p.verify_f32("causal_p")?[..nh * hd],
        &out_c.verify_f32("causal_c")?[..nh * hd],
        "sdpa_causal_kv row0 future NaN",
    );
    Ok(())
}

#[test]
fn test_nan_poison_gpt_head_attn_weights_f32_future_kv_and_other_heads() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, nh, hd, target_h) = (5, 24, 9, 4, 64, 2);
    let (q_c, k_c) = (
        pseudo_f32(l_q * nh * hd, 3501, 0.25),
        pseudo_f32(total_kv * nh * hd, 3502, 0.25),
    );
    let (mut q_p, mut k_p) = (q_c.clone(), k_c.clone());
    for qi in 0..l_q {
        for h in (0..nh).filter(|&h| h != target_h) {
            q_p[(qi * nh + h) * hd..(qi * nh + h + 1) * hd].fill(f32::NAN);
        }
    }
    for ki in 0..total_kv {
        for h in 0..nh {
            if h != target_h || ki > q_off {
                k_p[(ki * nh + h) * hd..(ki * nh + h + 1) * hd].fill(f32::NAN);
            }
        }
    }
    let (qc, kc, qp, kp) = (g.buf(&q_c)?, g.buf(&k_c)?, g.buf(&q_p)?, g.buf(&k_p)?);
    let [out_c, out_p] = g.canary_f32_n(l_q * total_kv)?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        for (qb, kb, ob) in [(&qc, &kc, &out_c), (&qp, &kp, &out_p)] {
            g.ops.gpt_head_attn_weights_f32(
                batch,
                qb.sl(),
                kb.sl(),
                ob.s()?,
                l_q,
                total_kv,
                q_off,
                nh,
                hd,
                target_h,
                scale,
            );
        }
        Ok(())
    })?;
    let (c_v, p_v) = (out_c.verify_f32("gpt_w_c")?, out_p.verify_f32("gpt_w_p")?);
    assert_f32_bit_exact(&p_v[..total_kv], &c_v[..total_kv], "gpt_head_attn row0");
    assert!(p_v[q_off + 1..total_kv].iter().all(|&w| w == 0.0));
    Ok(())
}

#[test]
fn test_nan_poison_asr_sdpa_full_f16_masked_keys_isolation() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, valid_k, nh, hd) = (2, 11, 19, 13, 3, 64);
    let q = pseudo_f16_bits(b * l_q * nh * hd, 3601, 0.25);
    let k_c = pseudo_f16_bits(b * l_k * nh * hd, 3602, 0.25);
    let v_c = pseudo_f16_bits(b * l_k * nh * hd, 3603, 0.25);
    let (k_p, v_p, mask) =
        build_masked_kv_poison(&k_c, &v_c, b, l_k, valid_k, nh * hd, f16::NAN.to_bits());
    let (qb, kc, vc, kp, vp, mb) = (
        g.guarded_f16(&q)?,
        g.buf(&k_c)?,
        g.buf(&v_c)?,
        g.buf(&k_p)?,
        g.buf(&v_p)?,
        g.buf(&mask)?,
    );
    let [out_c, out_p] = g.canary_u16_n(q.len())?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        for (kb, vb, ob) in [(&kc, &vc, &out_c), (&kp, &vp, &out_p)] {
            g.asr_sdpa(
                batch,
                (qb.s()?, kb.sl(), vb.sl(), ob.s()?),
                Some(mb.sl()),
                (b, l_q, l_k, nh, hd, scale),
                true,
            );
        }
        Ok(())
    })?;
    assert_u16_bit_exact(
        &out_p.verify_u16("asr_sdpa16_p")?,
        &out_c.verify_u16("asr_sdpa16_c")?,
        "asr sdpa_full_f16 masked key NaN isolation",
    );
    Ok(())
}

#[test]
fn test_nan_poison_asr_sdpa_full_f32_masked_keys_isolation() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, valid_k, nh, hd) = (2, 11, 19, 13, 3, 64);
    let q = pseudo_f32(b * l_q * nh * hd, 3701, 0.25);
    let k_c = pseudo_f32(b * l_k * nh * hd, 3702, 0.25);
    let v_c = pseudo_f32(b * l_k * nh * hd, 3703, 0.25);
    let (k_p, v_p, mask) = build_masked_kv_poison(&k_c, &v_c, b, l_k, valid_k, nh * hd, f32::NAN);
    let (qb, kc, vc, kp, vp, mb) = (
        g.guarded_f32(&q)?,
        g.buf(&k_c)?,
        g.buf(&v_c)?,
        g.buf(&k_p)?,
        g.buf(&v_p)?,
        g.buf(&mask)?,
    );
    let [out_c, out_p] = g.canary_f32_n(q.len())?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        for (kb, vb, ob) in [(&kc, &vc, &out_c), (&kp, &vp, &out_p)] {
            g.asr_sdpa(
                batch,
                (qb.s()?, kb.sl(), vb.sl(), ob.s()?),
                Some(mb.sl()),
                (b, l_q, l_k, nh, hd, scale),
                false,
            );
        }
        Ok(())
    })?;
    assert_f32_bit_exact(
        &out_p.verify_f32("asr_sdpa32_p")?,
        &out_c.verify_f32("asr_sdpa32_c")?,
        "asr sdpa_full_f32 masked key NaN isolation",
    );
    Ok(())
}

#[test]
fn test_nan_poison_mask_frames_f16_and_f32_padded_tail_zeroing() -> TestResult {
    let g = gpu();
    let (rows, cols) = (17, 37);
    let mask: Vec<u8> = (0..rows).map(|r| u8::from(r % 3 != 2)).collect();
    let mut x16 = pseudo_f16_bits(rows * cols, 3801, 1.0);
    let mut x32 = pseudo_f32(rows * cols, 3802, 1.0);
    for (r, &m) in mask.iter().enumerate() {
        if m == 0 {
            x16[r * cols..(r + 1) * cols].fill(f16::NAN.to_bits());
            x32[r * cols..(r + 1) * cols].fill(f32::NAN);
        }
    }
    let (x16b, x32b, mb) = (g.guarded_f16(&x16)?, g.guarded_f32(&x32)?, g.buf(&mask)?);
    let (o16, o32) = (g.canary_u16(x16.len())?, g.canary_f32(x32.len())?);
    g.run(|batch| {
        g.asr
            .mask_frames_f16(batch, x16b.s()?, mb.sl(), o16.s()?, rows, cols);
        g.asr
            .mask_frames_f32(batch, x32b.s()?, mb.sl(), o32.s()?, rows, cols);
        Ok(())
    })?;
    let (g16, g32) = (o16.verify_u16("mask_f16")?, o32.verify_f32("mask_f32")?);
    for (r, &m) in mask.iter().enumerate() {
        for c in 0..cols {
            let idx = r * cols + c;
            if m == 0 {
                assert_eq!(f16::from_bits(g16[idx]).to_f32(), 0.0);
                assert_eq!(g32[idx], 0.0);
            } else {
                assert_eq!(g16[idx], x16[idx]);
                assert_eq!(g32[idx].to_bits(), x32[idx].to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_sdpa_full_f32_and_bf16() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, nh, nkv, hd) = (2, 13, 17, 4, 2, 64);
    let q_c = pseudo_f32(b * l_q * nh * hd, 3901, 0.25);
    let k_c = pseudo_f32(b * l_k * nkv * hd, 3902, 0.25);
    let v_c = pseudo_f32(b * l_k * nkv * hd, 3903, 0.25);
    let (mut q_p, mut k_p, mut v_p) = (q_c.clone(), k_c.clone(), v_c.clone());
    q_p[l_q * nh * hd..].fill(f32::NAN);
    k_p[l_k * nkv * hd..].fill(f32::NAN);
    v_p[l_k * nkv * hd..].fill(f32::NAN);

    let (qb_c, kb_c, vb_c) = (to_bf16_bits(&q_c), to_bf16_bits(&k_c), to_bf16_bits(&v_c));
    let (mut qb_p, mut kb_p, mut vb_p) = (qb_c.clone(), kb_c.clone(), vb_c.clone());
    qb_p[..l_q * nh * hd].fill(bf16::NAN.to_bits());
    kb_p[..l_k * nkv * hd].fill(bf16::NAN.to_bits());
    vb_p[..l_k * nkv * hd].fill(bf16::NAN.to_bits());

    let (qc, kc, vc, qp, kp, vp) = (
        g.buf(&q_c)?,
        g.buf(&k_c)?,
        g.buf(&v_c)?,
        g.buf(&q_p)?,
        g.buf(&k_p)?,
        g.buf(&v_p)?,
    );
    let (qbc, kbc, vbc, qbp, kbp, vbp) = (
        g.buf(&qb_c)?,
        g.buf(&kb_c)?,
        g.buf(&vb_c)?,
        g.buf(&qb_p)?,
        g.buf(&kb_p)?,
        g.buf(&vb_p)?,
    );
    let [oc, op] = g.canary_f32_n(q_c.len())?;
    let [obc, obp] = g.canary_u16_n(qb_c.len())?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        for (q, k, v, o) in [(&qc, &kc, &vc, &oc), (&qp, &kp, &vp, &op)] {
            g.sdpa_full(
                batch,
                (q.sl(), k.sl(), v.sl(), o.s()?),
                None,
                (b, l_q, l_k, nh, nkv, hd, scale),
            );
        }
        for (q, k, v, o) in [(&qbc, &kbc, &vbc, &obc), (&qbp, &kbp, &vbp, &obp)] {
            g.sdpa_bf16(
                batch,
                (q.sl(), k.sl(), v.sl(), o.s()?),
                (b, l_q, l_k, nh, nkv, scale),
            );
        }
        Ok(())
    })?;
    assert_f32_bit_exact(
        &op.verify_f32("sdpa32_bs_p")?[..l_q * nh * hd],
        &oc.verify_f32("sdpa32_bs_c")?[..l_q * nh * hd],
        "sdpa_f32 slot0",
    );
    assert_u16_bit_exact(
        &obp.verify_u16("sdpa16_bs_p")?[l_q * nh * hd..],
        &obc.verify_u16("sdpa16_bs_c")?[l_q * nh * hd..],
        "sdpa_bf16 slot1",
    );
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_bigvgan_resblock_conv_and_snake() -> TestResult {
    let g = gpu();
    let (b, t, ch) = (2, 19, 23);
    let x_c = pseudo_f32(b * t * ch, 4001, 0.8);
    let mut x_p = x_c.clone();
    x_p[t * ch..].fill(f32::NAN);

    let we = g.buf(&pseudo_f32(6, 4002, 0.4))?;
    let wo = g.buf(&pseudo_f32(6, 4003, 0.4))?;
    let wd = g.buf(&pseudo_f32(12, 4004, 0.25))?;
    let ea = g.buf(&vec![1.0_f32; ch])?;
    let ib = g.buf(&vec![1.0_f32; ch])?;
    let cw = g.buf(&pseudo_f32(ch * 3 * ch, 4005, 0.15))?;
    let cb = g.buf(&vec![0.0_f32; ch])?;
    let (xc, xp) = (g.buf(&x_c)?, g.buf(&x_p)?);
    let [mid_c, mid_p, out_c, out_p] = g.canary_f32_n(x_c.len())?;
    g.run(|batch| {
        let kw = (we.sl(), wo.sl(), wd.sl(), ea.sl(), ib.sl());
        for (inp, mid, out) in [(&xc, &mid_c, &out_c), (&xp, &mid_p, &out_p)] {
            g.kaiser_act(batch, inp.sl(), kw, mid.s()?, (b, t, ch));
            g.conv1d(
                batch,
                (mid.s()?, cw.sl(), out.s()?),
                Some(cb.sl()),
                (b, t, t, ch, ch, 3, 1, 3, 3, 1),
            );
        }
        Ok(())
    })?;
    g.check_all(&[("bv_mid_c", &mid_c), ("bv_mid_p", &mid_p)])?;
    assert_f32_bit_exact(
        &out_p.verify_f32("bv_out_p")?[..t * ch],
        &out_c.verify_f32("bv_out_c")?[..t * ch],
        "bigvgan batch slot 0 NaN isolation",
    );
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_groupnorm1_adaln_and_stats_pool() -> TestResult {
    let g = gpu();
    let (b, t, ch) = (3, 13, 19);
    let x_c = pseudo_f32(b * t * ch, 4101, 1.0);
    let mut x_p = x_c.clone();
    x_p[t * ch..2 * t * ch].fill(f32::NAN);

    let (w, bias, xc, xp) = (
        g.buf(&vec![1.0_f32; ch])?,
        g.buf(&vec![0.1_f32; ch])?,
        g.buf(&x_c)?,
        g.buf(&x_p)?,
    );
    let [gn_c, gn_p] = g.canary_f32_n(x_c.len())?;
    let [st_c, st_p] = g.canary_f32_n(b * 2 * ch)?;
    g.run(|batch| {
        for (inp, gn, st) in [(&xc, &gn_c, &st_c), (&xp, &gn_p, &st_p)] {
            g.ops.groupnorm1_f32(
                batch,
                inp.sl(),
                w.sl(),
                bias.sl(),
                gn.s()?,
                b,
                t,
                ch,
                1e-5,
                true,
            );
            g.audio
                .stats_pool_ddof1_f32(batch, inp.sl(), st.s()?, b, t, ch);
        }
        Ok(())
    })?;
    let (gnc, gnp) = (gn_c.verify_f32("gn_bs_c")?, gn_p.verify_f32("gn_bs_p")?);
    assert_f32_bit_exact(&gnp[..t * ch], &gnc[..t * ch], "gn slot 0");
    assert_f32_bit_exact(&gnp[2 * t * ch..], &gnc[2 * t * ch..], "gn slot 2");
    let (stc, stp) = (st_c.verify_f32("st_bs_c")?, st_p.verify_f32("st_bs_p")?);
    assert_f32_bit_exact(&stp[..2 * ch], &stc[..2 * ch], "stats_pool slot 0");
    assert_f32_bit_exact(&stp[4 * ch..], &stc[4 * ch..], "stats_pool slot 2");
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_argmax_f32_and_f16_rows() -> TestResult {
    let g = gpu();
    let (rows, cols) = (4, 257);
    let mut x32 = vec![-2.0_f32; rows * cols];
    x32[173] = 10.0;
    x32[cols..2 * cols].fill(f32::NAN);
    x32[2 * cols + 89] = 12.0;
    x32[3 * cols..].fill(f32::NAN);

    let (x32b, x16b, o32, o16) = (
        g.guarded_f32(&x32)?,
        g.guarded_f16(&to_f16_bits(&x32))?,
        g.canary_u32(rows)?,
        g.canary_u32(rows)?,
    );
    g.run(|batch| {
        g.ops.argmax_f32(batch, x32b.s()?, o32.s()?, rows, cols);
        g.asr.argmax_f16(batch, x16b.s()?, o16.s()?, rows, cols);
        Ok(())
    })?;
    let (r32, r16) = (
        o32.verify_u32("argmax32_nan")?,
        o16.verify_u32("argmax16_nan")?,
    );
    assert_eq!((r32[0], r32[2]), (173, 89));
    assert_eq!((r16[0], r16[2]), (173, 89));
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_rel_key_and_rel_pos_attn() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2, 11, 3, 32);
    let n = b * seq * nh * hd;
    let (q_c, k_c, v_c) = (
        pseudo_f32(n, 4301, 0.25),
        pseudo_f32(n, 4302, 0.25),
        pseudo_f32(n, 4303, 0.25),
    );
    let (mut q_p, mut k_p, mut v_p) = (q_c.clone(), k_c.clone(), v_c.clone());
    q_p[seq * nh * hd..].fill(f32::NAN);
    k_p[seq * nh * hd..].fill(f32::NAN);
    v_p[seq * nh * hd..].fill(f32::NAN);

    let de = g.buf(&pseudo_f32(17 * hd, 4304, 0.2))?;
    let pp = g.buf(&pseudo_f32((2 * seq - 1) * nh * hd, 4305, 0.2))?;
    let pu = g.buf(&pseudo_f32(nh * hd, 4306, 0.2))?;
    let pv = g.buf(&pseudo_f32(nh * hd, 4307, 0.2))?;
    let (qc, kc, vc, qp, kp, vp) = (
        g.buf(&q_c)?,
        g.buf(&k_c)?,
        g.buf(&v_c)?,
        g.buf(&q_p)?,
        g.buf(&k_p)?,
        g.buf(&v_p)?,
    );
    let [rk_c, rk_p, rp_c, rp_p] = g.canary_f32_n(n)?;
    let scale = 1.0 / (hd as f32).sqrt();
    g.run(|batch| {
        for (q, k, v, rk, rp) in [(&qc, &kc, &vc, &rk_c, &rp_c), (&qp, &kp, &vp, &rk_p, &rp_p)] {
            g.rel_key(
                batch,
                (q.sl(), k.sl(), v.sl(), de.sl(), rk.s()?),
                (b, seq, nh, hd, 8, 8, scale),
            );
            g.rel_pos(
                batch,
                (q.sl(), k.sl(), v.sl(), pp.sl(), pu.sl(), pv.sl(), rp.s()?),
                None,
                (b, seq, nh, hd, scale),
            );
        }
        Ok(())
    })?;
    assert_f32_bit_exact(
        &rk_p.verify_f32("rk_bs_p")?[..seq * nh * hd],
        &rk_c.verify_f32("rk_bs_c")?[..seq * nh * hd],
        "rel_key slot 0",
    );
    assert_f32_bit_exact(
        &rp_p.verify_f32("rp_bs_p")?[..seq * nh * hd],
        &rp_c.verify_f32("rp_bs_c")?[..seq * nh * hd],
        "rel_pos slot 0",
    );
    Ok(())
}

#[test]
fn test_nan_poison_sensevoice_ctc_emissions_tag_frames_and_batch_isolation() -> TestResult {
    let g = gpu();
    let (b, total_t, tag_frames, vocab) = (2, 15, 4, 73);
    let text_t = total_t - tag_frames;
    let cols = [0_u32, 5, 19, 41, 72];
    let log32_c = pseudo_f32(b * total_t * vocab, 4401, 2.0);
    let mut log32_p = log32_c.clone();
    log32_p[..tag_frames * vocab].fill(f32::NAN);
    log32_p[total_t * vocab..].fill(f32::NAN);

    let (l32c, l32p, l16c, l16p, cb) = (
        g.buf(&log32_c)?,
        g.buf(&log32_p)?,
        g.buf(&to_f16_bits(&log32_c))?,
        g.buf(&to_f16_bits(&log32_p))?,
        g.buf(&cols)?,
    );
    let [o32c, o32p, o16c, o16p] = g.canary_f32_n(b * text_t * cols.len())?;
    g.run(|batch| {
        let d = (b, total_t, tag_frames, vocab, cols.len());
        for (inp, out) in [(&l32c, &o32c), (&l32p, &o32p)] {
            g.asr_ctc(batch, (inp.sl(), cb.sl(), out.s()?), d, false);
        }
        for (inp, out) in [(&l16c, &o16c), (&l16p, &o16p)] {
            g.asr_ctc(batch, (inp.sl(), cb.sl(), out.s()?), d, true);
        }
        Ok(())
    })?;
    let slot0 = text_t * cols.len();
    assert_f32_bit_exact(
        &o32p.verify_f32("ctc32_p")?[..slot0],
        &o32c.verify_f32("ctc32_c")?[..slot0],
        "ctc_f32 tag+batch1 NaN",
    );
    assert_f32_bit_exact(
        &o16p.verify_f32("ctc16_p")?[..slot0],
        &o16c.verify_f32("ctc16_c")?[..slot0],
        "ctc_f16 tag+batch1 NaN",
    );
    Ok(())
}

// ===========================================================================
// Group D: Arena Moats, 50-Cycle Reuse, Loader Poison, Multi-Tier, MT (Tests 39-45)
// ===========================================================================

#[test]
fn test_nonzero_offset_single_arena_chained_bigvgan_resblock_moats() -> TestResult {
    let g = gpu();
    let (b, t, ch) = (2, 19, 23);
    let sz = b * t * ch * 4;
    let init0 = f32_to_bytes(&pseudo_f32(b * t * ch, 4501, 0.7));
    let (abuf, offs, used) = g.alloc_moated_arena(512 * 1024, &[sz; 6], &init0)?;
    let we = g.buf(&pseudo_f32(6, 4502, 0.4))?;
    let wo = g.buf(&pseudo_f32(6, 4503, 0.4))?;
    let wd = g.buf(&pseudo_f32(12, 4504, 0.25))?;
    let ea = g.buf(&vec![1.0_f32; ch])?;
    let ib = g.buf(&vec![1.0_f32; ch])?;
    let cw = g.buf(&pseudo_f32(ch * 3 * ch, 4505, 0.15))?;
    let cb = g.buf(&vec![0.0_f32; ch])?;
    g.run(|batch| {
        let kw = (we.sl(), wo.sl(), wd.sl(), ea.sl(), ib.sl());
        for &(i0, i1, i2, dil, pad) in &[(0, 1, 2, 3, 3), (2, 3, 4, 1, 1)] {
            g.kaiser_act(
                batch,
                abuf.subslice(offs[i0], sz)?,
                kw,
                abuf.subslice(offs[i1], sz)?,
                (b, t, ch),
            );
            g.conv1d(
                batch,
                (
                    abuf.subslice(offs[i1], sz)?,
                    cw.sl(),
                    abuf.subslice(offs[i2], sz)?,
                ),
                Some(cb.sl()),
                (b, t, t, ch, ch, 3, 1, dil, pad, 1),
            );
        }
        g.ops.binary_f32(
            batch,
            abuf.subslice(offs[0], sz)?,
            abuf.subslice(offs[4], sz)?,
            abuf.subslice(offs[5], sz)?,
            b * t * ch,
            BinaryOp::Add,
            1.0,
        );
        Ok(())
    })?;
    let raw = abuf.read_vec::<u8>(0, used)?;
    let ranges: Vec<(usize, usize)> = offs.iter().map(|&o| (o, sz)).collect();
    verify_arena_moats(&raw, &ranges, "bigvgan arena");
    assert!(
        bytes_to_f32(&raw[offs[5]..offs[5] + sz])
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}

#[test]
fn test_nonzero_offset_single_arena_chained_dit_bf16_microblock_moats() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2, 13, 2, 64);
    let (d, rows) = (nh * hd, b * seq);
    let m = rows * d * 2;
    let sizes = [m, m, 3 * m, m, m, m, m, 2 * m, m, m];
    let init0 = u16_to_bytes(&pseudo_bf16_bits(rows * d, 4601, 0.5));
    let (abuf, offs, used) = g.alloc_moated_arena(1024 * 1024, &sizes, &init0)?;
    let nw = g.buf(&vec![1.0_f32; d])?;
    let wb = g.buf(&pseudo_f32(2 * d, 4602, 0.2))?;
    let w_qkv = g.buf(&pseudo_bf16_bits(3 * d * d, 4603, 0.15))?;
    let w_gu = g.buf(&pseudo_bf16_bits(2 * d * d, 4604, 0.15))?;
    let cos = g.buf(&vec![1.0_f32; seq * (hd / 2)])?;
    let sin = g.buf(&vec![0.0_f32; seq * (hd / 2)])?;
    let sl = |i: usize| abuf.subslice(offs[i], sizes[i]);
    g.run(|batch| {
        g.ops
            .rmsnorm_adaln_bf16(batch, sl(0)?, nw.sl(), wb.sl(), sl(1)?, rows, d, 1e-6);
        g.ops
            .linear_bf16(batch, sl(1)?, &w_qkv, None, sl(2)?, rows, d, 3 * d)?;
        g.ops.split_qkv_rope_traditional_bf16(
            batch,
            sl(2)?,
            sl(3)?,
            sl(4)?,
            sl(5)?,
            cos.sl(),
            sin.sl(),
            b,
            seq,
            nh,
            hd,
        );
        g.sdpa_bf16(
            batch,
            (sl(3)?, sl(4)?, sl(5)?, sl(6)?),
            (b, seq, seq, nh, nh, 1.0 / (hd as f32).sqrt()),
        );
        g.ops
            .linear_bf16(batch, sl(6)?, &w_gu, None, sl(7)?, rows, d, 2 * d)?;
        g.ops.swiglu_split_bf16(batch, sl(7)?, sl(8)?, rows, d)?;
        g.ops
            .add_scaled_bf16(batch, sl(0)?, sl(8)?, sl(9)?, 0.5, rows * d)?;
        Ok(())
    })?;
    let raw = abuf.read_vec::<u8>(0, used)?;
    let ranges: Vec<(usize, usize)> = offs.iter().copied().zip(sizes).collect();
    verify_arena_moats(&raw, &ranges, "dit bf16 arena");
    assert!(
        bytes_to_u16(&raw[offs[9]..offs[9] + sizes[9]])
            .iter()
            .all(|&u| bf16::from_bits(u).to_f32().is_finite())
    );
    Ok(())
}

#[test]
fn test_scratch_arena_50_cycle_reset_reuse_bit_exact_determinism() -> TestResult {
    let g = gpu();
    let arena = ScratchArena::new(&g.ctx, 256 * 1024)?;
    let (m, n, k) = (7, 37, 64);
    let xb = g.guarded_f32(&pseudo_f32(m * k, 4701, 0.3))?;
    let wb = g.guarded_f32(&pseudo_f32(n * k, 4702, 0.3))?;
    let (mut baseline, mut watermark): (Option<Vec<f32>>, Option<usize>) = (None, None);
    for cycle in 0..50 {
        arena.reset();
        let _pad = arena.alloc_f32(64)?;
        let y_sl = arena.alloc_f32(m * n)?;
        let y_off = y_sl.offset();
        let z_sl = arena.alloc_f32(m * n)?;
        let z_off = z_sl.offset();
        if let Some(wm) = watermark {
            assert_eq!(arena.used_bytes(), wm, "watermark drift at cycle {cycle}");
        } else {
            watermark = Some(arena.used_bytes());
        }
        g.run(|batch| {
            g.ops
                .matmul_f32(batch, xb.s()?, wb.s()?, None, y_sl, m, k, n);
            g.ops.rmsnorm_f32(
                batch,
                arena.slice(y_off, m * n * 4)?,
                None,
                z_sl,
                m,
                n,
                1e-6,
            );
            Ok(())
        })?;
        let got = arena.buffer().read_vec::<f32>(z_off, m * n)?;
        if let Some(ref base) = baseline {
            assert_f32_bit_exact(&got, base, &format!("50-cycle drift at {cycle}"));
        } else {
            baseline = Some(got);
        }
    }
    Ok(())
}

#[test]
fn test_safetensors_reader_poison_corrupt_header_missing_and_bad_offsets() -> TestResult {
    let dir = tempdir()?;
    assert!(SafetensorsReader::open_file(&dir.path().join("nope.safetensors")).is_err());

    let p_max = dir.path().join("max.safetensors");
    let mut raw = u64::MAX.to_le_bytes().to_vec();
    raw.extend_from_slice(b"{}");
    std::fs::write(&p_max, &raw)?;
    assert!(SafetensorsReader::open_file(&p_max).is_err());

    for (name, hdr, pad_len) in [
        (
            "inv.safetensors",
            &br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[16,4]}}"#[..],
            32,
        ),
        (
            "eof.safetensors",
            &br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,99999]}}"#[..],
            8,
        ),
    ] {
        let path = dir.path().join(name);
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(hdr);
        buf.resize(buf.len() + pad_len, 0);
        std::fs::write(&path, &buf)?;
        assert!(
            SafetensorsReader::open_file(&path)
                .and_then(|r| r.load_f32_vec("w").map(|_| ()))
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn test_multithread_shared_metal_context_and_ops_concurrent_isolation() -> TestResult {
    let g = gpu();
    let handles: Vec<_> = (0..4_u64)
        .map(|tid| {
            let ctx = Arc::clone(&g.ctx);
            std::thread::spawn(move || -> Result<(), String> {
                let s = |e: Box<dyn std::error::Error>| e.to_string();
                let ops = MetalOps::new(&ctx).map_err(|e| e.to_string())?;
                let audio = AudioMetalOps::new(&ctx).map_err(|e| e.to_string())?;
                let (m, n, k, c_in) = (5 + tid as usize, 29, 64, 13);
                let (x, w) = (
                    pseudo_f32(m * k, 4800 + tid * 100, 0.3),
                    pseudo_f32(n * k, 4850 + tid * 100, 0.3),
                );
                let xb = alloc_guarded_f32(&ctx, &x).map_err(s)?;
                let wb = alloc_guarded_f32(&ctx, &w).map_err(s)?;
                let yb = alloc_canary_out(&ctx, m * n * 4).map_err(s)?;
                let cx =
                    alloc_guarded_f32(&ctx, &pseudo_f32(15 * c_in, 4900 + tid, 0.4)).map_err(s)?;
                let cw = alloc_guarded_f32(&ctx, &pseudo_f32(c_in * 3 * c_in, 4910 + tid, 0.2))
                    .map_err(s)?;
                let cy = alloc_canary_out(&ctx, 15 * c_in * 4).map_err(s)?;
                let want = cpu_matmul_f64(&x, &w, None, (m, k, n));
                for _ in 0..8 {
                    let batch = ctx.begin_batch().map_err(|e| e.to_string())?;
                    ops.matmul_f32(
                        &batch,
                        xb.s().map_err(s)?,
                        wb.s().map_err(s)?,
                        None,
                        yb.s().map_err(s)?,
                        m,
                        k,
                        n,
                    );
                    audio.conv1d_f32(
                        &batch,
                        cx.s().map_err(s)?,
                        cw.s().map_err(s)?,
                        None,
                        cy.s().map_err(s)?,
                        1,
                        15,
                        15,
                        c_in,
                        c_in,
                        3,
                        1,
                        1,
                        1,
                        1,
                    );
                    batch.commit_and_wait().map_err(|e| e.to_string())?;
                    assert_f32_close(
                        &yb.verify_f32("itts_mt_mm").map_err(s)?,
                        &want,
                        2e-3,
                        "itts_mt_mm",
                    );
                    cy.check("itts_mt_conv").map_err(s)?;
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join()
            .map_err(|_| std::io::Error::other("worker thread panicked"))?
            .map_err(std::io::Error::other)?;
    }
    Ok(())
}

#[test]
fn test_metal_tier_metal2_vs_metal3_vs_default_canary_parity() -> TestResult {
    let (m2, m3, def) = (
        MetalContext::new_metal2()?,
        MetalContext::new_metal3()?,
        &gpu().ctx,
    );
    let (m, n, k) = (37, 37, 64);
    let (x, w) = (pseudo_f32(m * k, 5001, 0.25), pseudo_f32(n * k, 5002, 0.25));
    let run_tier =
        |ctx: &MetalContext, tag: &str| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let ops = MetalOps::new(ctx)?;
            let (xb, wb, yb) = (
                alloc_guarded_f32(ctx, &x)?,
                alloc_guarded_f32(ctx, &w)?,
                alloc_canary_out(ctx, m * n * 4)?,
            );
            let batch = ctx.begin_batch()?;
            ops.matmul_f32(&batch, xb.s()?, wb.s()?, None, yb.s()?, m, k, n);
            batch.commit_and_wait()?;
            yb.verify_f32(tag)
        };
    let (y2, y3, yd) = (
        run_tier(&m2, "tier_m2")?,
        run_tier(&m3, "tier_m3")?,
        run_tier(def, "tier_def")?,
    );
    let ref_d: Vec<f64> = yd.into_iter().map(f64::from).collect();
    assert_f32_close(&y2, &ref_d, 2e-3, "metal2 vs default");
    assert_f32_close(&y3, &ref_d, 2e-3, "metal3 vs default");
    Ok(())
}

#[test]
fn test_kv_cache_50_step_incremental_grow_with_future_nan_poison_oracle() -> TestResult {
    let g = gpu();
    let (cap, steps, nh, nkv, hd) = (64, 50, 4, 2, 64);
    let kv_stride = nkv * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let k_cache = g.canary_inout_f32(&vec![f32::NAN; cap * kv_stride])?;
    let v_cache = g.canary_inout_f32(&vec![f32::NAN; cap * kv_stride])?;
    let out = g.canary_f32(nh * hd)?;
    let (mut cpu_k, mut cpu_v) = (Vec::new(), Vec::new());

    for pos in 0..steps {
        let q = pseudo_f32(nh * hd, 6000 + pos as u64, 0.25);
        let k_step = pseudo_f32(kv_stride, 7000 + pos as u64, 0.25);
        let v_step = pseudo_f32(kv_stride, 8000 + pos as u64, 0.25);
        cpu_k.extend_from_slice(&k_step);
        cpu_v.extend_from_slice(&v_step);

        let (qb, ksb, vsb) = (
            g.guarded_f32(&q)?,
            g.guarded_f32(&k_step)?,
            g.guarded_f32(&v_step)?,
        );
        g.run(|batch| {
            g.ops.kv_cache_write_f32(
                batch,
                ksb.s()?,
                vsb.s()?,
                k_cache.s()?,
                v_cache.s()?,
                1,
                kv_stride,
                pos,
            );
            g.sdpa_causal(
                batch,
                (qb.s()?, k_cache.s()?, v_cache.s()?, out.s()?),
                (1, cap, pos, nh, nkv, hd, scale),
            );
            Ok(())
        })?;
        let got = out.verify_f32(&format!("kv_step_{pos}"))?;
        g.check_all(&[("kv_cache_k", &k_cache), ("kv_cache_v", &v_cache)])?;
        let want =
            cpu_sdpa_causal_kv_f64(&q, &cpu_k, &cpu_v, (1, pos + 1, pos, nh, nkv, hd, scale));
        assert_f32_close(&got, &want, 1e-3, &format!("50-step KV step {pos}"));
    }
    Ok(())
}
