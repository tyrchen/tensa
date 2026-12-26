//! CPU-reference vs GPU parity tests for Qwen4 Vision Tower & Interleaved MRoPE / QSA Indexer
//! 3D kernels (`clade:DES-508` Phase 2).
#![cfg(target_os = "macos")]
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, IndexerMropeParams, IndexerParams, IndexerRopeOffsetParams,
    Placement, QsaMropeParams, QsaParams, QsaRopeOffsetParams, Qwen4Kernels, VisionAttnParams,
    VisionGemmEpilogue, VisionGemmParams, VisionNormParams, VisionPosInterpParams,
    VisionRope2dParams, VisionScatterParams,
};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let f = ((x >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
            bf16::from_f32(f * scale)
        })
        .collect()
}

fn max_abs_diff(a: &[bf16], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, &y)| (x.to_f32() - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_should_match_cpu_for_vision_gemm_epilogues_and_layernorm() {
    let Ok(ctx) = MetalContext::open() else {
        return;
    };
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");

    // Non-multiple-of-64 M/N/K to test edge masking thoroughly.
    let (m, n, k) = (73_usize, 130_usize, 96_usize);
    let x = det_vec(m * k, 1, 0.25);
    let w = det_vec(n * k, 2, 0.25);
    let bias = det_vec(n, 3, 0.1);
    let res = det_vec(m * n, 4, 0.2);

    let x_buf = ctx.buffer_from_slice(&x).expect("x");
    let w_buf = ctx.buffer_from_slice(&w).expect("w");
    let b_buf = ctx.buffer_from_slice(&bias).expect("bias");
    let r_buf = ctx.buffer_from_slice(&res).expect("res");
    let y_buf = ctx.alloc_buffer(m * n * 2, Placement::Host).expect("y");

    let base_ref: Vec<f32> = (0..m * n)
        .map(|idx| {
            let row = idx / n;
            let col = idx % n;
            let mut acc = 0.0_f32;
            for kk in 0..k {
                acc += x[row * k + kk].to_f32() * w[col * k + kk].to_f32();
            }
            acc + bias[col].to_f32()
        })
        .collect();

    for epilogue in [
        VisionGemmEpilogue::None,
        VisionGemmEpilogue::GeluTanh,
        VisionGemmEpilogue::GeluErf,
        VisionGemmEpilogue::ResidualAdd,
    ] {
        let mut batch = ctx.begin_batch().expect("batch");
        pipes
            .vision_bf16_gemm_bias(
                &mut batch,
                x_buf.view(),
                w_buf.view(),
                b_buf.view(),
                r_buf.view(),
                y_buf.view(),
                VisionGemmParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    epilogue: epilogue as u32,
                },
            )
            .expect("gemm");
        batch.commit_and_wait().expect("commit");

        let mut got = vec![bf16::ZERO; m * n];
        y_buf.read_into(&mut got).expect("read");
        let expected: Vec<f32> = base_ref
            .iter()
            .enumerate()
            .map(|(idx, &v)| match epilogue {
                VisionGemmEpilogue::None => v,
                VisionGemmEpilogue::GeluTanh => {
                    let k_c = 0.797_884_6_f32;
                    0.5 * v * (1.0 + (k_c * (v + 0.044_715 * v * v * v)).tanh())
                }
                VisionGemmEpilogue::GeluErf => {
                    // Use exact Abramowitz & Stegun reference for erf
                    let z = v * std::f32::consts::FRAC_1_SQRT_2;
                    let ax = z.abs();
                    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
                    let poly = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_7) * t
                        - 0.284_496_74)
                        * t
                        + 0.254_829_6)
                        * t;
                    let erf = (1.0 - poly * (-ax * ax).exp()).copysign(z);
                    0.5 * v * (1.0 + erf)
                }
                VisionGemmEpilogue::ResidualAdd => v + res[idx].to_f32(),
            })
            .collect();
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff < 2e-2,
            "GEMM epilogue {epilogue:?} max_abs_diff={diff}"
        );
    }

    // LayerNorm parity (D = 1152 matching Qwen4 ViT)
    let (ln_n, ln_d) = (8_usize, 1152_usize);
    let lx = det_vec(ln_n * ln_d, 11, 1.0);
    let lw = det_vec(ln_d, 12, 1.0);
    let lb = det_vec(ln_d, 13, 0.2);
    let lx_buf = ctx.buffer_from_slice(&lx).expect("lx");
    let lw_buf = ctx.buffer_from_slice(&lw).expect("lw");
    let lb_buf = ctx.buffer_from_slice(&lb).expect("lb");
    let ly_buf = ctx
        .alloc_buffer(ln_n * ln_d * 2, Placement::Host)
        .expect("ly");

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .vision_layernorm(
            &mut batch,
            lx_buf.view(),
            lw_buf.view(),
            lb_buf.view(),
            ly_buf.view(),
            VisionNormParams {
                n: ln_n as u32,
                d: ln_d as u32,
                eps: 1e-6,
                _pad0: 0,
            },
        )
        .expect("ln");
    batch.commit_and_wait().expect("commit");

    let mut got_ln = vec![bf16::ZERO; ln_n * ln_d];
    ly_buf.read_into(&mut got_ln).expect("read ln");
    let mut ref_ln = vec![0.0_f32; ln_n * ln_d];
    for r in 0..ln_n {
        let row = &lx[r * ln_d..(r + 1) * ln_d];
        let mean = row.iter().map(|v| v.to_f32()).sum::<f32>() / (ln_d as f32);
        let var = row
            .iter()
            .map(|v| {
                let df = v.to_f32() - mean;
                df * df
            })
            .sum::<f32>()
            / (ln_d as f32);
        let inv = 1.0 / (var + 1e-6).sqrt();
        for c in 0..ln_d {
            ref_ln[r * ln_d + c] = (row[c].to_f32() - mean) * inv * lw[c].to_f32() + lb[c].to_f32();
        }
    }
    let ln_diff = max_abs_diff(&got_ln, &ref_ln);
    assert!(ln_diff < 1.5e-2, "LayerNorm max_abs_diff={ln_diff}");
}

#[test]
fn test_should_match_cpu_for_vision_pos_rope2d_packed_bidir_attn_and_scatter() {
    let Ok(ctx) = MetalContext::open() else {
        return;
    };
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");

    // 1. 4-tap bilinear pos_embed add
    let (n, d, tbl_len) = (12_usize, 72_usize, 16_usize);
    let hidden0 = det_vec(n * d, 21, 0.5);
    let table = det_vec(tbl_len * d, 22, 0.5);
    let indices: Vec<u32> = (0..n * 4).map(|i| (i % tbl_len) as u32).collect();
    let weights: Vec<f32> = vec![0.25; n * 4];
    let h_buf = ctx.buffer_from_slice(&hidden0).expect("h");
    let t_buf = ctx.buffer_from_slice(&table).expect("t");
    let idx_buf = ctx.buffer_from_slice(&indices).expect("idx");
    let w_buf = ctx.buffer_from_slice(&weights).expect("w");

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .vision_pos_interp_add(
            &mut batch,
            h_buf.view(),
            t_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            VisionPosInterpParams {
                n: n as u32,
                d: d as u32,
                table_len: tbl_len as u32,
                _pad0: 0,
            },
        )
        .expect("pos_interp");
    batch.commit_and_wait().expect("commit");
    let mut got_h = vec![bf16::ZERO; n * d];
    h_buf.read_into(&mut got_h).expect("read h");
    let mut ref_h = vec![0.0_f32; n * d];
    for row in 0..n {
        for col in 0..d {
            let mut acc = 0.0_f32;
            for tap in 0..4 {
                acc += table[(indices[row * 4 + tap] as usize) * d + col].to_f32()
                    * weights[row * 4 + tap];
            }
            ref_h[row * d + col] = hidden0[row * d + col].to_f32() + acc;
        }
    }
    assert!(max_abs_diff(&got_h, &ref_h) < 1e-2);

    // 2. QKV + 2D Axial RoPE split + Packed 2-image Bidirectional FlashAttention-2
    // Two packed images: seg0 = [0..5), seg1 = [5..12)
    let (heads, hd) = (4_usize, 72_usize);
    let qkv = det_vec(n * 3 * heads * hd, 31, 0.3);
    let pos_hw: Vec<u32> = (0..n)
        .flat_map(|i| [(i / 4) as u32, (i % 4) as u32])
        .collect();
    let spatial_dim = hd / 2;
    let inv_freq: Vec<f32> = (0..spatial_dim / 2)
        .map(|i| 1.0 / 10_000.0_f32.powf((2 * i) as f32 / (spatial_dim as f32)))
        .collect();
    let cu_seqlens = vec![0_u32, 5, 12];

    let qkv_buf = ctx.buffer_from_slice(&qkv).expect("qkv");
    let pos_buf = ctx.buffer_from_slice(&pos_hw).expect("pos");
    let freq_buf = ctx.buffer_from_slice(&inv_freq).expect("freq");
    let cu_buf = ctx.buffer_from_slice(&cu_seqlens).expect("cu");
    let q_buf = ctx
        .alloc_buffer(n * heads * hd * 2, Placement::Host)
        .expect("q");
    let k_buf = ctx
        .alloc_buffer(n * heads * hd * 2, Placement::Host)
        .expect("k");
    let v_buf = ctx
        .alloc_buffer(n * heads * hd * 2, Placement::Host)
        .expect("v");
    let out_buf = ctx
        .alloc_buffer(n * heads * hd * 2, Placement::Host)
        .expect("out");
    let scale = 1.0 / (hd as f32).sqrt();

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .vision_qkv_rope2d_split(
            &mut batch,
            qkv_buf.view(),
            pos_buf.view(),
            freq_buf.view(),
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            VisionRope2dParams {
                n: n as u32,
                num_heads: heads as u32,
                head_dim: hd as u32,
                _pad0: 0,
            },
        )
        .expect("rope2d");
    batch.barrier().expect("barrier");
    pipes
        .vision_bidir_flash_attn(
            &mut batch,
            q_buf.view(),
            k_buf.view(),
            v_buf.view(),
            cu_buf.view(),
            out_buf.view(),
            VisionAttnParams {
                n: n as u32,
                num_imgs: 2,
                num_heads: heads as u32,
                head_dim: hd as u32,
                scale,
                _pad0: 0,
            },
        )
        .expect("attn");
    batch.commit_and_wait().expect("commit");

    let mut got_q = vec![bf16::ZERO; n * heads * hd];
    let mut got_k = vec![bf16::ZERO; n * heads * hd];
    let mut got_v = vec![bf16::ZERO; n * heads * hd];
    let mut got_out = vec![bf16::ZERO; n * heads * hd];
    q_buf.read_into(&mut got_q).expect("read q");
    k_buf.read_into(&mut got_k).expect("read k");
    v_buf.read_into(&mut got_v).expect("read v");
    out_buf.read_into(&mut got_out).expect("read out");

    // Verify packed segment isolation & exact bidirectional SDPA against CPU reference.
    // Q/K/V are stored in head-contiguous BHSD `[H, N, HD]`; `out` is BSHD `[N, H, HD]`.
    let mut ref_out = vec![0.0_f32; n * heads * hd];
    for &(s0, s1) in &[(0_usize, 5_usize), (5_usize, 12_usize)] {
        for qi in s0..s1 {
            for h in 0..heads {
                let q_off = (h * n + qi) * hd;
                let out_off = (qi * heads + h) * hd;
                let mut scores = Vec::with_capacity(s1 - s0);
                let mut max_s = f32::NEG_INFINITY;
                for kj in s0..s1 {
                    let k_off = (h * n + kj) * hd;
                    let dot: f32 = (0..hd)
                        .map(|dd| got_q[q_off + dd].to_f32() * got_k[k_off + dd].to_f32())
                        .sum();
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for dd in 0..hd {
                    let mut acc = 0.0_f32;
                    for (idx, kj) in (s0..s1).enumerate() {
                        let v_off = (h * n + kj) * hd;
                        acc += (exps[idx] / sum_e) * got_v[v_off + dd].to_f32();
                    }
                    ref_out[out_off + dd] = acc;
                }
            }
        }
    }
    let attn_diff = max_abs_diff(&got_out, &ref_out);
    assert!(attn_diff < 1e-2, "Bidir FlashAttn max_abs_diff={attn_diff}");

    // 3. Scatter visual embeddings into 4-stream HC h_stream
    let (s_len, hc, llm_d) = (6_usize, 4_usize, 64_usize);
    let vis_emb = det_vec(2 * llm_d, 41, 1.0);
    let vis_slots = vec![1_u32, 4];
    let h_init = vec![bf16::from_f32(9.0); s_len * hc * llm_d];
    let ve_buf = ctx.buffer_from_slice(&vis_emb).expect("ve");
    let vs_buf = ctx.buffer_from_slice(&vis_slots).expect("vs");
    let hs_buf = ctx.buffer_from_slice(&h_init).expect("hs");

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .vision_scatter_hc_tile(
            &mut batch,
            ve_buf.view(),
            vs_buf.view(),
            hs_buf.view(),
            VisionScatterParams {
                num_vis: 2,
                d: llm_d as u32,
                hc: hc as u32,
                s: s_len as u32,
            },
        )
        .expect("scatter");
    batch.commit_and_wait().expect("commit");
    let mut got_hs = vec![bf16::ZERO; s_len * hc * llm_d];
    hs_buf.read_into(&mut got_hs).expect("read hs");
    for slot in 0..s_len {
        for c in 0..hc {
            for dd in 0..llm_d {
                let v = got_hs[(slot * hc + c) * llm_d + dd];
                if slot == 1 {
                    assert_eq!(v, vis_emb[dd]);
                } else if slot == 4 {
                    assert_eq!(v, vis_emb[llm_d + dd]);
                } else {
                    assert_eq!(v, bf16::from_f32(9.0));
                }
            }
        }
    }
}

#[test]
fn test_should_match_1d_rope_when_mrope_axes_equal_and_verify_3d_mrope_indexer() {
    let Ok(ctx) = MetalContext::open() else {
        return;
    };
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");

    let (s, hq, hk, d, rotary_dim, max_ctx) =
        (8_usize, 16_usize, 2_usize, 256_usize, 64_usize, 32_usize);
    let in_stride = 10_880_usize;
    let k_off = 8_192_u32;
    let v_off = 8_704_u32;
    let idx_off = 9_216_u32;
    let offset = 4_u32;
    let log_theta_inv = -2.0_f32 * 10_000_000.0_f32.log2() / (rotary_dim as f32);

    let proj = det_vec(s * in_stride, 51, 0.3);
    let q_w = det_vec(d, 52, 1.0);
    let k_w = det_vec(d, 53, 1.0);
    let proj_buf = ctx.buffer_from_slice(&proj).expect("proj");
    let qw_buf = ctx.buffer_from_slice(&q_w).expect("qw");
    let kw_buf = ctx.buffer_from_slice(&k_w).expect("kw");

    let base_qsa = QsaParams {
        s: s as u32,
        hq: hq as u32,
        hk: hk as u32,
        d: d as u32,
        in_stride: in_stride as u32,
        k_off,
        v_off,
        rotary_dim: rotary_dim as u32,
        offset,
        max_ctx: max_ctx as u32,
        eps: 1e-6,
        log_theta_inv,
        scale: 1.0 / (d as f32).sqrt(),
    };

    // 1. Degenerate identity: when T=H=W = offset + s, MRoPE and RopeOffset must match 1D
    //    bit-for-bit!
    let pos_1d: Vec<i32> = (0..3)
        .flat_map(|_| (0..s).map(|i| (offset as i32) + (i as i32)))
        .collect();
    let pos_buf = ctx.buffer_from_slice(&pos_1d).expect("pos");

    let q_ref = ctx
        .alloc_zeroed_buffer(s * hq * d * 2, Placement::Host)
        .expect("qr");
    let k_ref = ctx
        .alloc_zeroed_buffer(hk * max_ctx * d * 2, Placement::Host)
        .expect("kr");
    let v_ref = ctx
        .alloc_zeroed_buffer(hk * max_ctx * d * 2, Placement::Host)
        .expect("vr");

    let q_mr = ctx
        .alloc_zeroed_buffer(s * hq * d * 2, Placement::Host)
        .expect("qm");
    let k_mr = ctx
        .alloc_zeroed_buffer(hk * max_ctx * d * 2, Placement::Host)
        .expect("km");
    let v_mr = ctx
        .alloc_zeroed_buffer(hk * max_ctx * d * 2, Placement::Host)
        .expect("vm");

    let q_ro = ctx
        .alloc_zeroed_buffer(s * hq * d * 2, Placement::Host)
        .expect("qo");
    let k_ro = ctx
        .alloc_zeroed_buffer(hk * max_ctx * d * 2, Placement::Host)
        .expect("ko");
    let v_ro = ctx
        .alloc_zeroed_buffer(hk * max_ctx * d * 2, Placement::Host)
        .expect("vo");

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .qsa_qk_rope_kv(
            &mut batch,
            proj_buf.view(),
            qw_buf.view(),
            kw_buf.view(),
            q_ref.view(),
            k_ref.view(),
            v_ref.view(),
            base_qsa,
        )
        .expect("1d");
    pipes
        .qsa_qk_mrope_kv(
            &mut batch,
            proj_buf.view(),
            qw_buf.view(),
            kw_buf.view(),
            pos_buf.view(),
            q_mr.view(),
            k_mr.view(),
            v_mr.view(),
            QsaMropeParams {
                base: base_qsa,
                mrope_t: 11,
                mrope_h: 11,
                mrope_w: 10,
            },
        )
        .expect("mrope");
    pipes
        .qsa_qk_rope_offset_kv(
            &mut batch,
            proj_buf.view(),
            qw_buf.view(),
            kw_buf.view(),
            q_ro.view(),
            k_ro.view(),
            v_ro.view(),
            QsaRopeOffsetParams {
                base: base_qsa,
                rope_pos_base: offset as i32,
                _pad0: 0,
                _pad1: 0,
            },
        )
        .expect("rope_offset");
    batch.commit_and_wait().expect("commit");

    let read_bf16 = |b: &tensa_metal::MetalBuffer, len: usize| -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; len];
        b.read_into(&mut out).expect("read");
        out
    };
    assert_eq!(read_bf16(&q_ref, s * hq * d), read_bf16(&q_mr, s * hq * d));
    assert_eq!(
        read_bf16(&k_ref, hk * max_ctx * d),
        read_bf16(&k_mr, hk * max_ctx * d)
    );
    assert_eq!(read_bf16(&q_ref, s * hq * d), read_bf16(&q_ro, s * hq * d));
    assert_eq!(
        read_bf16(&v_ref, hk * max_ctx * d),
        read_bf16(&v_ro, hk * max_ctx * d)
    );

    // 2. QSA Indexer 3D MRoPE block update + query prep (degenerate 1D identity check)
    let idx_w = det_vec(128, 61, 1.0);
    let idx_w_buf = ctx.buffer_from_slice(&idx_w).expect("idx_w");
    let pend_ref = ctx
        .alloc_zeroed_buffer(4 * 128 * 2, Placement::Host)
        .expect("pr");
    let bk_ref = ctx
        .alloc_zeroed_buffer(16 * 128 * 2, Placement::Host)
        .expect("br");
    let pend_mr = ctx
        .alloc_zeroed_buffer(4 * 128 * 2, Placement::Host)
        .expect("pm");
    let bk_mr = ctx
        .alloc_zeroed_buffer(16 * 128 * 2, Placement::Host)
        .expect("bm");
    // 2 new blocks starting at kv_pos 4 and 8
    let block_pos0 = vec![4_i32, 4, 4, 8, 8, 8];
    let bp0_buf = ctx.buffer_from_slice(&block_pos0).expect("bp0");
    let idx_p = IndexerParams {
        s: s as u32,
        in_stride: in_stride as u32,
        idx_off,
        n_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        r: 4,
        prev_offset: offset,
        n_blocks: (offset + s as u32) / 4,
        block_topk: 512,
        eps: 1e-6,
        log_theta_inv,
        scale: 1.0 / 128.0_f32.sqrt(),
    };
    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .qsa_indexer_update(
            &mut batch,
            proj_buf.view(),
            idx_w_buf.view(),
            pend_ref.view(),
            bk_ref.view(),
            idx_p,
        )
        .expect("idx 1d");
    pipes
        .qsa_indexer_update_blocks_mrope(
            &mut batch,
            proj_buf.view(),
            idx_w_buf.view(),
            bp0_buf.view(),
            pend_mr.view(),
            bk_mr.view(),
            IndexerMropeParams {
                base: idx_p,
                mrope_t: 11,
                mrope_h: 11,
                mrope_w: 10,
            },
        )
        .expect("idx mrope");
    batch.commit_and_wait().expect("commit");
    assert_eq!(read_bf16(&bk_ref, 16 * 128), read_bf16(&bk_mr, 16 * 128));
}

#[test]
fn test_should_match_3d_mrope_indexer_for_straddling_block_and_post_image_rope_offset() {
    let Ok(ctx) = MetalContext::open() else {
        return;
    };
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");

    // Simulate post-image decode starting at `prev_offset = 6` (`r = 4`, so 2 tokens are buffered
    // in `pending_k` from block 1 `[4..8)` whose token 0 had genuine 3D `(T=3, H=11, W=7)` MRoPE
    // coordinates!), continuing `s = 6` post-image tokens `[6..12)` with `rope_delta = -5`:
    //   - Block 1 (`tokens 4..8`) straddles prefill->decode -> must use `(3, 11, 7)`!
    //   - Block 2 (`tokens 8..12`) is pure post-image -> must use 1D `8 + (-5) = 3`!
    //   - Queries `0..6` -> must use 1D `(6 + i) + (-5) = 1..=6`!
    let (s, n_heads, head_dim, rotary_dim, r, prev_offset, rope_delta) =
        (6_usize, 4_u32, 128_u32, 64_u32, 4_u32, 6_u32, -5_i32);
    let in_stride = 10_880_usize;
    let idx_off = 9_216_u32;
    let log_theta_inv = -2.0_f32 * 10_000_000.0_f32.log2() / (rotary_dim as f32);

    let proj = det_vec(s * in_stride, 71, 0.3);
    let k_norm_w = det_vec(head_dim as usize, 72, 1.0);
    let q_norm_w = det_vec(head_dim as usize, 73, 1.0);
    let pend_init = det_vec((r as usize) * (head_dim as usize), 74, 0.4);

    let proj_buf = ctx.buffer_from_slice(&proj).expect("proj");
    let kw_buf = ctx.buffer_from_slice(&k_norm_w).expect("kw");
    let qw_buf = ctx.buffer_from_slice(&q_norm_w).expect("qw");
    let pend_ref = ctx.buffer_from_slice(&pend_init).expect("pend_ref");
    let pend_off = ctx.buffer_from_slice(&pend_init).expect("pend_off");
    let bk_ref = ctx
        .alloc_zeroed_buffer(16 * 128 * 2, Placement::Host)
        .expect("bk_ref");
    let bk_off = ctx
        .alloc_zeroed_buffer(16 * 128 * 2, Placement::Host)
        .expect("bk_off");
    let q_ref = ctx
        .alloc_zeroed_buffer(s * (n_heads as usize) * 128 * 2, Placement::Host)
        .expect("q_ref");
    let q_off = ctx
        .alloc_zeroed_buffer(s * (n_heads as usize) * 128 * 2, Placement::Host)
        .expect("q_off");

    let straddle_3d = [3_i32, 11, 7];
    // Reference `block_pos0` for the 2 newly completed blocks (block 1 = 3D anchor, block 2 = 3).
    let block_pos0 = vec![straddle_3d[0], straddle_3d[1], straddle_3d[2], 3, 3, 3];
    let bp0_buf = ctx.buffer_from_slice(&block_pos0).expect("bp0");
    // Reference `pos_ids_3d` `[3, s]` for queries at logical positions `1..=6`.
    let mut pos_3d = Vec::with_capacity(3 * s);
    for _ in 0..3 {
        for i in 0..s {
            pos_3d.push((prev_offset as i32) + (i as i32) + rope_delta);
        }
    }
    let pos3d_buf = ctx.buffer_from_slice(&pos_3d).expect("pos3d");

    let idx_p = IndexerParams {
        s: s as u32,
        in_stride: in_stride as u32,
        idx_off,
        n_heads,
        head_dim,
        rotary_dim,
        r,
        prev_offset,
        n_blocks: (prev_offset + s as u32) / r,
        block_topk: 512,
        eps: 1e-6,
        log_theta_inv,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let idx_mp = IndexerMropeParams {
        base: idx_p,
        mrope_t: 11,
        mrope_h: 11,
        mrope_w: 10,
    };
    let idx_op = IndexerRopeOffsetParams {
        base: idx_p,
        rope_delta,
        straddle_block: prev_offset / r, // block 1
        straddle_pos_t: straddle_3d[0],
        straddle_pos_h: straddle_3d[1],
        straddle_pos_w: straddle_3d[2],
        mrope_h: 11,
        mrope_w: 10,
    };

    let mut batch = ctx.begin_batch().expect("batch");
    pipes
        .qsa_indexer_update_blocks_mrope(
            &mut batch,
            proj_buf.view(),
            kw_buf.view(),
            bp0_buf.view(),
            pend_ref.view(),
            bk_ref.view(),
            idx_mp,
        )
        .expect("ref update");
    pipes
        .qsa_indexer_update_blocks_rope_offset(
            &mut batch,
            proj_buf.view(),
            kw_buf.view(),
            pend_off.view(),
            bk_off.view(),
            idx_op,
        )
        .expect("off update");
    pipes
        .qsa_indexer_prep_q_mrope(
            &mut batch,
            proj_buf.view(),
            qw_buf.view(),
            pos3d_buf.view(),
            q_ref.view(),
            idx_mp,
        )
        .expect("ref prep_q");
    pipes
        .qsa_indexer_prep_q_rope_offset(
            &mut batch,
            proj_buf.view(),
            qw_buf.view(),
            q_off.view(),
            idx_op,
        )
        .expect("off prep_q");
    batch.commit_and_wait().expect("commit");

    let read_bf16 = |buf: &tensa_metal::MetalBuffer, n: usize| -> Vec<u16> {
        let mut v = vec![bf16::ZERO; n];
        buf.read_into(&mut v).expect("read");
        v.into_iter().map(bf16::to_bits).collect()
    };
    assert_eq!(
        read_bf16(&bk_ref, 16 * 128),
        read_bf16(&bk_off, 16 * 128),
        "straddling 3D block and post-image offset block keys must match bit-for-bit"
    );
    assert_eq!(
        read_bf16(&q_ref, s * (n_heads as usize) * 128),
        read_bf16(&q_off, s * (n_heads as usize) * 128),
        "post-image offset indexer queries must match 3D MRoPE queries bit-for-bit"
    );
}
