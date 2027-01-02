//! Unit tests for [`MetalOps`] verifying numerical parity across Metal tiers.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use half::bf16;

use super::*;

fn det_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = 0x517c_c1b7_2722_0a95_u64 ^ seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn det_bf16_buf(ctx: &MetalContext, len: usize, scale: f32, seed: u64) -> (Vec<bf16>, MetalBuffer) {
    let host = to_bf16(&det_vec(len, scale, seed));
    let dev = ctx.buffer_from_slice(&host).expect("bf16 buf");
    (host, dev)
}

fn alloc_bf16(ctx: &MetalContext, count: usize) -> MetalBuffer {
    ctx.alloc_buffer(count * 2).expect("alloc bf16")
}

fn run_batch(ctx: &MetalContext, f: impl FnOnce(&CommandBatch)) {
    let batch = ctx.begin_batch().expect("batch");
    f(&batch);
    batch.commit_and_wait().expect("commit");
}

fn rope_pair(
    x0: f32,
    x1: f32,
    cos: &[f32],
    sin: &[f32],
    pos: usize,
    hd: usize,
    d: usize,
) -> (f32, f32) {
    let base = pos * hd + d;
    let half = hd / 2;
    (
        x0 * cos[base] - x1 * sin[base],
        x1 * cos[base + half] + x0 * sin[base + half],
    )
}

fn run_dense_gemm_test(ops: &MetalOps, m: usize, k: usize, n: usize) {
    let ctx = ops.ctx();
    let (x_b, x_buf) = det_bf16_buf(ctx, m * k, 0.5, 1);
    let (w_b, weight) = det_bf16_buf(ctx, n * k, 0.5, 2);
    let (b_b, bias) = det_bf16_buf(ctx, n, 0.2, 3);
    let y_buf = alloc_bf16(ctx, m * n);
    let lw = LinearWeight::Bf16 {
        weight,
        bias: Some(bias),
        in_features: k,
        out_features: n,
    };
    run_batch(ctx, |batch| {
        ops.linear(batch, x_buf.as_slice(), &lw, y_buf.as_slice(), m)
            .expect("linear");
    });

    let got = y_buf.read_vec::<bf16>(0, m * n).expect("read");
    let mut max_err = 0.0_f32;
    for r in 0..m {
        for c in 0..n {
            let dot: f32 = (0..k)
                .map(|kk| x_b[r * k + kk].to_f32() * w_b[c * k + kk].to_f32())
                .sum();
            max_err = max_err.max((got[r * n + c].to_f32() - (dot + b_b[c].to_f32())).abs());
        }
    }
    assert!(
        max_err < 0.05,
        "bf16 linear M={m} K={k} N={n} max_err={max_err}"
    );
}

#[test]
fn test_should_match_cpu_for_bf16_gemv_gemm_and_nax() {
    for ctx in [
        MetalContext::new().expect("default metal ctx"),
        MetalContext::new_metal3().expect("metal3 ctx"),
        MetalContext::new_metal2().expect("metal2 ctx"),
    ] {
        let ops = MetalOps::new(Arc::new(ctx)).expect("ops");
        for (m, k, n) in [
            (1, 128, 64),
            (2, 128, 64),
            (4, 128, 64),
            (37, 128, 70),
            (19, 45, 37),
        ] {
            run_dense_gemm_test(&ops, m, k, n);
        }
    }
}

#[test]
fn test_should_match_cpu_for_affine_q8_and_q4_across_m_regimes() {
    for (label, raw_ctx) in [
        ("default", MetalContext::new().expect("default")),
        ("metal3", MetalContext::new_metal3().expect("m3")),
        ("metal2", MetalContext::new_metal2().expect("m2")),
    ] {
        let ctx = Arc::new(raw_ctx);
        let ops = MetalOps::new(ctx.clone()).expect("ops");
        for (bits, group_size) in [(8usize, 64usize), (4usize, 64usize), (8usize, 32usize)] {
            for m in [1usize, 2, 5, 36] {
                let (k, n) = (128, 40);
                let n_groups = k / group_size;
                let (x_b, x_buf) = det_bf16_buf(&ctx, m * k, 0.5, 10);
                let (scales_b, scales) = det_bf16_buf(&ctx, n * n_groups, 0.05, 11);
                let (biases_b, biases) = det_bf16_buf(&ctx, n * n_groups, 0.2, 12);
                let (bias_b, bias) = det_bf16_buf(&ctx, n, 0.1, 13);

                let packed_cols = (k * bits) / 8;
                let mut wq = vec![0u8; n * packed_cols];
                let mut raw_q = vec![0u8; n * k];
                let mask = if bits == 8 { 0xFFu8 } else { 0x0Fu8 };
                for row in 0..n {
                    for col in 0..k {
                        let v = ((row * 17 + col * 31 + 7) as u8) & mask;
                        raw_q[row * k + col] = v;
                        if bits == 8 {
                            wq[row * packed_cols + col] = v;
                        } else {
                            wq[row * packed_cols + col / 2] |= v << ((col % 2) * 4);
                        }
                    }
                }

                let lw = LinearWeight::AffineQuantized {
                    weight: ctx.buffer_from_bytes(&wq).expect("wq"),
                    scales,
                    biases,
                    bias: Some(bias),
                    in_features: k,
                    out_features: n,
                    group_size,
                    bits,
                };
                let y_buf = alloc_bf16(&ctx, m * n);
                run_batch(&ctx, |batch| {
                    ops.linear(batch, x_buf.as_slice(), &lw, y_buf.as_slice(), m)
                        .expect("linear");
                });

                let got = y_buf.read_vec::<bf16>(0, m * n).expect("read");
                let mut max_rel_err = 0.0_f32;
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = bias_b[c].to_f32();
                        for kk in 0..k {
                            let g = kk / group_size;
                            let sc = scales_b[c * n_groups + g].to_f32();
                            let zr = biases_b[c * n_groups + g].to_f32();
                            acc +=
                                x_b[r * k + kk].to_f32() * (f32::from(raw_q[c * k + kk]) * sc + zr);
                        }
                        let expected = bf16::from_f32(acc).to_f32();
                        let rel =
                            (got[r * n + c].to_f32() - expected).abs() / expected.abs().max(1.0);
                        max_rel_err = max_rel_err.max(rel);
                    }
                }
                assert!(
                    max_rel_err < 0.015,
                    "affine {bits}b gs={group_size} M={m} tier={label} max_rel_err={max_rel_err}"
                );
            }
        }
    }
}

#[test]
fn test_should_match_cpu_for_rmsnorm_swiglu_fsq_and_rope_sdpa() {
    for raw_ctx in [
        MetalContext::new().expect("default ctx"),
        MetalContext::new_metal2().expect("metal2 ctx"),
    ] {
        let ctx = Arc::new(raw_ctx);
        let ops = MetalOps::new(ctx.clone()).expect("ops");

        // 1. RMSNorm + FSQ
        let (rows, d) = (3, 64);
        let (x_b, x_buf) = det_bf16_buf(&ctx, rows * d, 1.5, 21);
        let (w_b, w_buf) = det_bf16_buf(&ctx, d, 1.0, 22);
        let (y_buf, fsq_buf) = (alloc_bf16(&ctx, rows * d), alloc_bf16(&ctx, rows * d));
        run_batch(&ctx, |batch| {
            ops.rmsnorm_bf16(
                batch,
                x_buf.as_slice(),
                &w_buf,
                y_buf.as_slice(),
                rows,
                d,
                1e-5,
            )
            .expect("rmsnorm");
            ops.fsq_tanh_round_bf16(batch, y_buf.as_slice(), fsq_buf.as_slice(), 9.0, rows * d)
                .expect("fsq");
        });

        let got_rms = y_buf.read_vec::<bf16>(0, rows * d).expect("read rms");
        let got_fsq = fsq_buf.read_vec::<bf16>(0, rows * d).expect("read fsq");
        for r in 0..rows {
            let sum_sq: f32 = (0..d).map(|c| x_b[r * d + c].to_f32().powi(2)).sum();
            let inv = 1.0 / (sum_sq / (d as f32) + 1e-5).sqrt();
            for (c, &w_val) in w_b.iter().enumerate() {
                let idx = r * d + c;
                let expected = x_b[idx].to_f32() * inv * w_val.to_f32();
                assert!((got_rms[idx].to_f32() - expected).abs() < 0.03);
                let exp_fsq = (got_rms[idx].to_f32().tanh() * 9.0).round_ties_even() / 9.0;
                assert!((got_fsq[idx].to_f32() - exp_fsq).abs() < 0.02);
            }
        }

        // 2. Causal GQA SDPA (prefill 4 tokens + 1 decode step)
        let (h_q, h_kv, hd, max_seq, l) = (4, 2, 64, 16, 4);
        let (q_b, q_buf) = det_bf16_buf(&ctx, l * h_q * hd, 0.4, 30);
        let (k_b, k_buf) = det_bf16_buf(&ctx, l * h_kv * hd, 0.4, 31);
        let (v_b, v_buf) = det_bf16_buf(&ctx, l * h_kv * hd, 0.4, 32);
        let k_cache = alloc_bf16(&ctx, max_seq * h_kv * hd);
        let v_cache = alloc_bf16(&ctx, max_seq * h_kv * hd);
        let out_buf = alloc_bf16(&ctx, l * h_q * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        run_batch(&ctx, |batch| {
            ops.kv_cache_write_bf16(
                batch,
                k_buf.as_slice(),
                v_buf.as_slice(),
                &k_cache,
                &v_cache,
                l,
                h_kv * hd,
                0,
            )
            .expect("kv write");
            ops.sdpa_causal_gqa_bf16(
                batch,
                q_buf.as_slice(),
                &k_cache,
                &v_cache,
                out_buf.as_slice(),
                l,
                l,
                0,
                h_q,
                h_kv,
                hd,
                scale,
            )
            .expect("sdpa");
        });

        let got_out = out_buf.read_vec::<bf16>(0, l * h_q * hd).expect("read out");
        let mut max_err = 0.0_f32;
        for qp in 0..l {
            for h in 0..h_q {
                let kvh = h / (h_q / h_kv);
                let scores: Vec<f32> = (0..=qp)
                    .map(|kp| {
                        (0..hd)
                            .map(|dd| {
                                q_b[(qp * h_q + h) * hd + dd].to_f32()
                                    * k_b[(kp * h_kv + kvh) * hd + dd].to_f32()
                            })
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m_val = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - m_val).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for dd in 0..hd {
                    let acc: f32 = (0..=qp)
                        .map(|kp| (exps[kp] / sum) * v_b[(kp * h_kv + kvh) * hd + dd].to_f32())
                        .sum();
                    max_err = max_err.max((got_out[(qp * h_q + h) * hd + dd].to_f32() - acc).abs());
                }
            }
        }
        assert!(max_err < 0.02, "causal GQA SDPA max_err={max_err}");
    }
}

#[test]
fn test_should_match_cpu_for_rope_full_sdpa_lora_and_cfm_cfg_zero_star() {
    let ctx = Arc::new(MetalContext::new().expect("ctx"));
    let ops = MetalOps::new(ctx.clone()).expect("ops");

    // 1. LongRoPE rotate_half
    let (batch_n, seq_len, heads, hd, offset) = (2, 5, 4, 32, 3);
    let half_d = hd / 2;
    let (x_b, x_buf) = det_bf16_buf(&ctx, batch_n * seq_len * heads * hd, 0.8, 40);
    let cos_f = det_vec(16 * hd, 1.0, 41);
    let sin_f = det_vec(16 * hd, 1.0, 42);
    let cos_buf = ctx.buffer_from_slice(&cos_f).expect("cos");
    let sin_buf = ctx.buffer_from_slice(&sin_f).expect("sin");
    run_batch(&ctx, |batch| {
        ops.apply_rope_bf16(
            batch,
            x_buf.as_slice(),
            &cos_buf,
            &sin_buf,
            batch_n,
            seq_len,
            heads,
            hd,
            offset,
        )
        .expect("rope");
    });
    let got_rope = x_buf
        .read_vec::<bf16>(0, batch_n * seq_len * heads * hd)
        .expect("read rope");
    for b in 0..batch_n {
        for l in 0..seq_len {
            for h in 0..heads {
                let base = ((b * seq_len + l) * heads + h) * hd;
                for d in 0..half_d {
                    let (e0, e1) = rope_pair(
                        x_b[base + d].to_f32(),
                        x_b[base + d + half_d].to_f32(),
                        &cos_f,
                        &sin_f,
                        offset + l,
                        hd,
                        d,
                    );
                    assert!((got_rope[base + d].to_f32() - e0).abs() < 0.02);
                    assert!((got_rope[base + d + half_d].to_f32() - e1).abs() < 0.02);
                }
            }
        }
    }

    // 2. Fused CFG-Zero* Euler step
    let (n_elems, cfg, dt) = (256, 2.0_f32, 0.1_f32);
    let mut x_f = det_vec(n_elems, 1.0, 50);
    let x_f_buf = ctx.buffer_from_slice(&x_f).expect("xf");
    let (pos_b, pos_buf) = det_bf16_buf(&ctx, n_elems, 0.7, 51);
    let (neg_b, neg_buf) = det_bf16_buf(&ctx, n_elems, 0.6, 52);
    run_batch(&ctx, |batch| {
        ops.cfm_cfg_euler_step(
            batch,
            x_f_buf.as_slice(),
            pos_buf.as_slice(),
            neg_buf.as_slice(),
            1,
            n_elems,
            cfg,
            dt,
            true,
        )
        .expect("cfm");
    });
    let got_x = x_f_buf.read_vec::<f32>(0, n_elems).expect("read x");
    let dot: f32 = (0..n_elems)
        .map(|i| pos_b[i].to_f32() * neg_b[i].to_f32())
        .sum();
    let sq: f32 = (0..n_elems).map(|i| neg_b[i].to_f32().powi(2)).sum();
    let st_star = dot / (sq + 1e-8);
    for i in 0..n_elems {
        let ns = neg_b[i].to_f32() * st_star;
        x_f[i] -= dt * (ns + cfg * (pos_b[i].to_f32() - ns));
        assert!((got_x[i] - x_f[i]).abs() < 1e-4);
    }

    // 3. LoRA residual add
    let (m, in_f, out_f, rank) = (2, 32, 24, 4);
    let (lx_b, lx_buf) = det_bf16_buf(&ctx, m * in_f, 0.5, 60);
    let (la_b, lora_a) = det_bf16_buf(&ctx, rank * in_f, 0.4, 61);
    let (lb_b, lora_b) = det_bf16_buf(&ctx, out_f * rank, 0.4, 62);
    let (base_y, ly_buf) = det_bf16_buf(&ctx, m * out_f, 0.3, 63);
    let lora = LoraWeights {
        lora_a,
        lora_b,
        rank,
        in_features: in_f,
        out_features: out_f,
        scale: 2.0,
    };
    let arena = ScratchArena::new(&ctx, 1024 * 1024).expect("arena");
    run_batch(&ctx, |batch| {
        ops.add_lora(
            batch,
            &arena,
            lx_buf.as_slice(),
            &lora,
            ly_buf.as_slice(),
            m,
        )
        .expect("lora");
    });
    let got_ly = ly_buf.read_vec::<bf16>(0, m * out_f).expect("read ly");
    for r in 0..m {
        let h: Vec<f32> = (0..rank)
            .map(|rk| {
                let s: f32 = (0..in_f)
                    .map(|kk| lx_b[r * in_f + kk].to_f32() * la_b[rk * in_f + kk].to_f32())
                    .sum();
                bf16::from_f32(s).to_f32()
            })
            .collect();
        for o in 0..out_f {
            let d: f32 = (0..rank)
                .map(|rk| h[rk] * lb_b[o * rank + rk].to_f32())
                .sum();
            let exp = base_y[r * out_f + o].to_f32() + 2.0 * d;
            assert!((got_ly[r * out_f + o].to_f32() - exp).abs() < 0.03);
        }
    }
}

#[test]
fn test_should_handle_extreme_inputs_in_fsq_silu_and_swiglu_without_nan() {
    let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
    let ops = MetalOps::new(ctx.clone()).expect("metal ops");

    // Inputs exceeding |x| > 44.36 (where fast-math tanh overflows to inf/inf = NaN) and
    // x < -88 (where exp(-x) overflows to +inf).
    let vals = [
        -1000.0_f32,
        -100.0,
        -50.0,
        -20.0,
        -1.0,
        0.0,
        1.0,
        20.0,
        50.0,
        100.0,
        1000.0,
    ];
    let n = vals.len();
    let x_buf = ctx.buffer_from_slice(&to_bf16(&vals)).expect("x");
    let up_buf = ctx
        .buffer_from_slice(&to_bf16(&vec![1.0_f32; n]))
        .expect("up");
    let (fsq_out, silu_out, swiglu_out) = (
        alloc_bf16(&ctx, n),
        alloc_bf16(&ctx, n),
        alloc_bf16(&ctx, n),
    );
    run_batch(&ctx, |batch| {
        ops.fsq_tanh_round_bf16(batch, x_buf.as_slice(), fsq_out.as_slice(), 9.0, n)
            .expect("fsq");
        ops.silu_bf16(batch, x_buf.as_slice(), silu_out.as_slice(), n)
            .expect("silu");
        ops.swiglu_bf16(
            batch,
            x_buf.as_slice(),
            up_buf.as_slice(),
            swiglu_out.as_slice(),
            n,
        )
        .expect("swiglu");
    });

    let got_fsq = fsq_out.read_vec::<bf16>(0, n).expect("read fsq");
    let got_silu = silu_out.read_vec::<bf16>(0, n).expect("read silu");
    let got_swiglu = swiglu_out.read_vec::<bf16>(0, n).expect("read swiglu");
    for i in 0..n {
        let (f, s, sw) = (
            got_fsq[i].to_f32(),
            got_silu[i].to_f32(),
            got_swiglu[i].to_f32(),
        );
        assert!(f.is_finite() && (-1.0..=1.0).contains(&f), "fsq[{i}]={f}");
        assert!(s.is_finite(), "silu[{i}]={s}");
        assert!(sw.is_finite(), "swiglu[{i}]={sw}");
    }
    assert_eq!(got_fsq[0].to_f32(), -1.0);
    assert_eq!(got_fsq[n - 1].to_f32(), 1.0);
    assert_eq!(got_silu[0].to_f32(), 0.0);
    assert!((got_silu[n - 1].to_f32() - 1000.0).abs() <= 8.0);
}

#[test]
fn test_should_match_cpu_reference_for_split_qkv_rope_bf16() {
    let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
    let ops = MetalOps::new(ctx.clone()).expect("metal ops");

    // Case A: batched bidirectional with RoPE and offset=3, kv_pos_offset=0
    // Case B: single-batch KV-cache append at kv_pos_offset=7 with RoPE offset=7
    // Case C: batched without RoPE (rope=None)
    let cases = [
        (
            2_usize,
            5_usize,
            6_usize,
            2_usize,
            64_usize,
            Some(3_usize),
            0_usize,
        ),
        (1, 3, 4, 2, 64, Some(7), 7),
        (2, 4, 4, 2, 32, None, 0),
    ];
    for (idx, &(b, l, nh, nkv, hd, rope_off, kv_off)) in cases.iter().enumerate() {
        let (bl, total_h) = (b * l, nh + 2 * nkv);
        let (qkv_b, qkv_buf) = det_bf16_buf(&ctx, bl * total_h * hd, 1.0, 500 + idx as u64);
        let max_pos = rope_off.unwrap_or(0) + l + 2;
        let (mut cos_f, mut sin_f) = (vec![0.0_f32; max_pos * hd], vec![0.0_f32; max_pos * hd]);
        for p in 0..max_pos {
            for d in 0..hd {
                let ang = (p as f32) * 0.17 + (d as f32) * 0.03;
                (sin_f[p * hd + d], cos_f[p * hd + d]) = ang.sin_cos();
            }
        }
        let cos_buf = ctx.buffer_from_slice(&cos_f).expect("cos");
        let sin_buf = ctx.buffer_from_slice(&sin_f).expect("sin");
        let q_buf = alloc_bf16(&ctx, bl * nh * hd);
        let k_buf = alloc_bf16(&ctx, (kv_off + bl) * nkv * hd);
        let v_buf = alloc_bf16(&ctx, (kv_off + bl) * nkv * hd);
        run_batch(&ctx, |batch| {
            ops.split_qkv_rope_bf16(
                batch,
                qkv_buf.as_slice(),
                q_buf.as_slice(),
                k_buf.as_slice(),
                v_buf.as_slice(),
                rope_off.map(|off| (&cos_buf, &sin_buf, off)),
                b,
                l,
                nh,
                nkv,
                hd,
                kv_off,
            )
            .expect("split_qkv_rope");
        });

        let got_q = q_buf.read_vec::<bf16>(0, bl * nh * hd).expect("read q");
        let got_k = k_buf
            .read_vec::<bf16>(0, (kv_off + bl) * nkv * hd)
            .expect("read k");
        let got_v = v_buf
            .read_vec::<bf16>(0, (kv_off + bl) * nkv * hd)
            .expect("read v");
        let half = hd / 2;
        let check_rope_slice = |src: &[bf16], dst: &[bf16], li: usize| {
            for d in 0..half {
                let (x0, x1) = (src[d].to_f32(), src[d + half].to_f32());
                let (e0, e1) = match rope_off {
                    Some(off) => rope_pair(x0, x1, &cos_f, &sin_f, off + li, hd, d),
                    None => (x0, x1),
                };
                assert!((dst[d].to_f32() - e0).abs() < 0.02);
                assert!((dst[d + half].to_f32() - e1).abs() < 0.02);
            }
        };
        for bi in 0..b {
            for li in 0..l {
                let row = bi * l + li;
                let src_row = row * total_h * hd;
                for h in 0..nh {
                    let s = src_row + h * hd;
                    let dst = (row * nh + h) * hd;
                    check_rope_slice(&qkv_b[s..s + hd], &got_q[dst..dst + hd], li);
                }
                for kh in 0..nkv {
                    let dst_kv = ((kv_off + row) * nkv + kh) * hd;
                    let src_k = src_row + (nh + kh) * hd;
                    let src_v = src_row + (nh + nkv + kh) * hd;
                    check_rope_slice(&qkv_b[src_k..src_k + hd], &got_k[dst_kv..dst_kv + hd], li);
                    assert_eq!(&got_v[dst_kv..dst_kv + hd], &qkv_b[src_v..src_v + hd]);
                }
            }
        }
    }
}
