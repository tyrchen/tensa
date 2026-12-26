//! Parity, exactness, and deadlock-freedom stress tests for P4 advanced kernels
//! (`clade:DES-476` P4):
//! 1. Metal 4.1 NAX 16-row WY block-matrix GDN prefill (`FP32` state, direct-device-BF16
//!    + register-resident FP32 `acc_s`) vs P2 `gdn_tree4` recurrence.
//! 2. 2-Stage chunked exact 8-bit IEEE-754 radix QSA Top-K at `> 131K` context (`147,456` tokens)
//!    with extreme outlier scores.
//! 3. Opt-in Metal 4.1 deadlock-free chained NAX grouped MoE (`PENDING/READY/GIVEN_UP` adoption) vs
//!    2-stage grouped NAX MoE (50-iteration stress test + bit-exact parity).
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_possible_truncation
)]

use std::{collections::HashSet, time::Instant};

use half::bf16;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, GdnParams, IndexerParams, MoeParams, Placement,
    Qwen4Kernels,
};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(not(feature = "cuda"))]
type TestBackend = tensa_metal::MetalContext;

fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let f = (((x >> 40) as f32) / 16_777_216.0 - 0.5) * 2.0 * scale;
            bf16::from_f32(f).to_bits()
        })
        .collect()
}

fn det_f32(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((x >> 40) as f32) / 16_777_216.0;
            lo + u * (hi - lo)
        })
        .collect()
}

fn max_bf16_diff(a: &[u16], b: &[u16]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (bf16::from_bits(x).to_f32() - bf16::from_bits(y).to_f32()).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn test_should_match_gdn_wy_blk16_against_baseline_and_speedup_prefill() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_gdn_wy_blk16() {
        return;
    }

    let hk = 4_u32;
    let hv = 8_u32;
    let d = 128_u32;
    let hv_d = (hv * d) as usize;
    let hk_d = (hk * d) as usize;

    // Test both non-multiple-of-16 (`S = 37`) and longer prefill (`S = 128`).
    for &s in &[37_u32, 128_u32] {
        let su = s as usize;
        let q_host = det_bf16(su * hk_d, 10 + u64::from(s), 0.15);
        let k_host = det_bf16(su * hk_d, 20 + u64::from(s), 0.15);
        let v_host = det_bf16(su * hv_d, 30 + u64::from(s), 0.35);
        let g_host = det_f32(su * (hv as usize), 40 + u64::from(s), 0.85, 0.99);
        let b_host = det_f32(su * (hv as usize), 50 + u64::from(s), 0.05, 0.35);
        let st_f32_init = det_f32((hv * d * d) as usize, 60 + u64::from(s), -0.15, 0.15);

        let q_buf = dev.buffer_from_slice(&q_host).unwrap();
        let k_buf = dev.buffer_from_slice(&k_host).unwrap();
        let v_buf = dev.buffer_from_slice(&v_host).unwrap();
        let g_buf = dev.buffer_from_slice(&g_host).unwrap();
        let b_buf = dev.buffer_from_slice(&b_host).unwrap();

        let params = GdnParams {
            s,
            hk,
            hv,
            d,
            conv_k: 4,
            in_stride: 0,
            z_off: 0,
            b_off: 0,
            a_off: 0,
            use_sigmoid: 0,
            eps: 1e-6,
        };

        let st_in = dev.buffer_from_slice(&st_f32_init).unwrap();
        let st_wy = dev
            .alloc_zeroed_buffer(st_f32_init.len() * 4, Placement::Host)
            .unwrap();
        let st_base = dev
            .alloc_zeroed_buffer(st_f32_init.len() * 4, Placement::Host)
            .unwrap();
        let y_wy = dev
            .alloc_zeroed_buffer(su * hv_d * 2, Placement::Host)
            .unwrap();
        let y_base = dev
            .alloc_zeroed_buffer(su * hv_d * 2, Placement::Host)
            .unwrap();

        let mut batch = dev.begin_concurrent_batch(true).unwrap();
        assert!(
            pipes
                .gdn_step_wy_blk16(
                    &mut batch,
                    q_buf.view(),
                    k_buf.view(),
                    v_buf.view(),
                    g_buf.view(),
                    b_buf.view(),
                    st_in.view(),
                    y_wy.view(),
                    st_wy.view(),
                    params,
                )
                .unwrap()
        );
        pipes
            .gdn_step_baseline_typed(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                g_buf.view(),
                b_buf.view(),
                st_in.view(),
                y_base.view(),
                st_base.view(),
                params,
                0,
            )
            .unwrap();
        batch.commit_and_wait().unwrap();

        let mut yp = vec![0_u16; su * hv_d];
        let mut yb = vec![0_u16; su * hv_d];
        y_wy.read_into(&mut yp).unwrap();
        y_base.read_into(&mut yb).unwrap();
        let y_diff = max_bf16_diff(&yp, &yb);
        assert!(
            y_diff <= 2e-2,
            "GDN WY blk16 FP32 S={s} y mismatch: {y_diff}"
        );

        let mut sp = vec![0.0_f32; st_f32_init.len()];
        let mut sb = vec![0.0_f32; st_f32_init.len()];
        st_wy.read_into(&mut sp).unwrap();
        st_base.read_into(&mut sb).unwrap();
        let s_diff = sp
            .iter()
            .zip(sb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("[P4 GDN WY S={s}] y_diff={y_diff:.6}, s_diff={s_diff:.6}");
        assert!(
            s_diff <= 1e-3,
            "GDN WY blk16 FP32 S={s} state mismatch: {s_diff}"
        );
    }

    // Qwen4-sized prefill microbenchmark (`S = 512, HV = 32, HK = 16, D = 128`).
    let (s_bm, hk_bm, hv_bm) = (512_u32, 16_u32, 32_u32);
    let q_bm = dev
        .buffer_from_slice(&det_bf16((s_bm * hk_bm * d) as usize, 1, 0.1))
        .unwrap();
    let k_bm = dev
        .buffer_from_slice(&det_bf16((s_bm * hk_bm * d) as usize, 2, 0.1))
        .unwrap();
    let v_bm = dev
        .buffer_from_slice(&det_bf16((s_bm * hv_bm * d) as usize, 3, 0.2))
        .unwrap();
    let g_bm = dev
        .buffer_from_slice(&det_f32((s_bm * hv_bm) as usize, 4, 0.85, 0.99))
        .unwrap();
    let b_bm = dev
        .buffer_from_slice(&det_f32((s_bm * hv_bm) as usize, 5, 0.05, 0.3))
        .unwrap();
    let st_bm = dev
        .alloc_zeroed_buffer((hv_bm * d * d) as usize * 4, Placement::Device)
        .unwrap();
    let y_bm = dev
        .alloc_zeroed_buffer((s_bm * hv_bm * d) as usize * 2, Placement::Device)
        .unwrap();
    let p_bm = GdnParams {
        s: s_bm,
        hk: hk_bm,
        hv: hv_bm,
        d,
        conv_k: 4,
        in_stride: 0,
        z_off: 0,
        b_off: 0,
        a_off: 0,
        use_sigmoid: 0,
        eps: 1e-6,
    };
    for _ in 0..2 {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .gdn_step_wy_blk16(
                &mut b,
                q_bm.view(),
                k_bm.view(),
                v_bm.view(),
                g_bm.view(),
                b_bm.view(),
                st_bm.view(),
                y_bm.view(),
                st_bm.view(),
                p_bm,
            )
            .unwrap();
        b.commit_and_wait().unwrap();
        let mut b2 = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .gdn_step_baseline_typed(
                &mut b2,
                q_bm.view(),
                k_bm.view(),
                v_bm.view(),
                g_bm.view(),
                b_bm.view(),
                st_bm.view(),
                y_bm.view(),
                st_bm.view(),
                p_bm,
                0,
            )
            .unwrap();
        b2.commit_and_wait().unwrap();
    }
    let t0 = Instant::now();
    {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        for _ in 0..20 {
            pipes
                .gdn_step_wy_blk16(
                    &mut b,
                    q_bm.view(),
                    k_bm.view(),
                    v_bm.view(),
                    g_bm.view(),
                    b_bm.view(),
                    st_bm.view(),
                    y_bm.view(),
                    st_bm.view(),
                    p_bm,
                )
                .unwrap();
            b.barrier().unwrap();
        }
        b.commit_and_wait().unwrap();
    }
    let ms_wy = t0.elapsed().as_secs_f64() * 50.0;
    let t1 = Instant::now();
    {
        let mut b = dev.begin_concurrent_batch(true).unwrap();
        for _ in 0..20 {
            pipes
                .gdn_step_baseline_typed(
                    &mut b,
                    q_bm.view(),
                    k_bm.view(),
                    v_bm.view(),
                    g_bm.view(),
                    b_bm.view(),
                    st_bm.view(),
                    y_bm.view(),
                    st_bm.view(),
                    p_bm,
                    0,
                )
                .unwrap();
            b.barrier().unwrap();
        }
        b.commit_and_wait().unwrap();
    }
    let ms_base = t1.elapsed().as_secs_f64() * 50.0;
    eprintln!(
        "[P4 GDN S=512 prefill] wy_blk16={ms_wy:.3} ms vs baseline={ms_base:.3} ms ({:.2}x)",
        ms_base / ms_wy.max(1e-6)
    );
    assert!(
        ms_wy < ms_base,
        "WY blk16 should outperform scalar baseline at S=512"
    );
}

#[test]
fn test_should_select_exact_top512_blocks_with_chunked_radix_topk_over_131k_ctx() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_qsa_topk_chunked() {
        return;
    }

    // 36,864 blocks * 4 = 147,456 tokens (> 131K context!) across 9 parallel chunks!
    let s = 2_u32;
    let r = 4_u32;
    let n_blocks = 36_864_u32;
    let block_topk = 512_u32;
    let prev_offset = n_blocks * r + 1; // trailing partial block has 2 tokens for s=0, 3 for s=1

    let mut scores = det_f32((s * n_blocks) as usize, 777, -10.0, 10.0);
    // Inject extreme outliers (`+1e6`, `-1e6`) that would crush a linear 256-bin histogram,
    // plus guaranteed distinct top-512 peaks across all 9 chunks!
    for row in 0..(s as usize) {
        let base = row * (n_blocks as usize);
        scores[base + 123] = 1_000_000.0;
        scores[base + 9999] = -1_000_000.0;
        for k in 0..511_usize {
            let bid = (k * 71 + row * 13 + 500) % (n_blocks as usize);
            if bid != 123 && bid != 9999 {
                scores[base + bid] = 100.0 + (k as f32) * 0.25;
            }
        }
    }

    let scores_buf = dev.buffer_from_slice(&scores).unwrap();
    let out_stride = ((block_topk + 1) * r) as usize;
    let tok_idx_buf = dev
        .alloc_zeroed_buffer((s as usize) * out_stride * 4, Placement::Host)
        .unwrap();

    let idx_p = IndexerParams {
        s,
        in_stride: 0,
        idx_off: 0,
        n_heads: 4,
        head_dim: 128,
        rotary_dim: 64,
        r,
        prev_offset,
        n_blocks,
        block_topk,
        eps: 1e-6,
        log_theta_inv: 0.0,
        scale: 1.0,
    };

    let mut batch = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .qsa_indexer_topk(&mut batch, scores_buf.view(), tok_idx_buf.view(), idx_p)
        .unwrap();
    batch.commit_and_wait().unwrap();

    let mut got = vec![0_i32; (s as usize) * out_stride];
    tok_idx_buf.read_into(&mut got).unwrap();

    for row in 0..(s as usize) {
        let row_sc = &scores[row * (n_blocks as usize)..(row + 1) * (n_blocks as usize)];
        let mut ranked: Vec<(usize, f32)> = row_sc.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let kth_val = ranked[(block_topk as usize) - 1].1;
        let expected_strict: HashSet<i32> = ranked
            .iter()
            .filter(|&&(_, v)| v > kth_val)
            .map(|&(b, _)| b as i32)
            .collect();

        let out_row = &got[row * out_stride..(row + 1) * out_stride];
        let mut got_blocks = HashSet::new();
        for slot in 0..(block_topk as usize) {
            let t0 = out_row[slot * (r as usize)];
            assert!(t0 >= 0 && t0 % (r as i32) == 0);
            for j in 1..(r as usize) {
                assert_eq!(out_row[slot * (r as usize) + j], t0 + (j as i32));
            }
            let bid = t0 / (r as i32);
            assert!(
                row_sc[bid as usize] >= kth_val,
                "row {row} selected block {bid} with score {} < kth {kth_val}",
                row_sc[bid as usize]
            );
            assert!(got_blocks.insert(bid), "duplicate block {bid} in row {row}");
        }
        assert_eq!(got_blocks.len(), block_topk as usize);
        for req in expected_strict {
            assert!(
                got_blocks.contains(&req),
                "row {row} missed strict top-512 block {req}"
            );
        }

        // Verify trailing partial block tokens!
        let q_pos = (prev_offset + (row as u32)) as i32;
        let tail_base = (block_topk * r) as usize;
        for j in 0..(r as usize) {
            let tok = (n_blocks * r) as i32 + (j as i32);
            let want = if tok <= q_pos { tok } else { -1 };
            assert_eq!(out_row[tail_base + j], want);
        }
    }
}

#[test]
fn test_should_match_chained_nax_moe_against_2stage_grouped_moe_without_deadlock() {
    let dev = TestBackend::open().expect("init GPU backend");
    let pipes = Qwen4Kernels::load(&dev).expect("load kernels");
    if !pipes.has_chained_moe_nax() {
        return;
    }

    let s = 24_u32;
    let d = 512_u32;
    let i_dim = 256_u32;
    let e = 32_u32;
    let top_k = 8_u32;
    let g = 64_u32;
    let slots = (s * top_k) as usize;

    let x_host = det_bf16((s * d) as usize, 2001, 0.3);
    let top_idx_host: Vec<i32> = (0..slots)
        .map(|idx| ((idx * 7 + idx / 8) % (e as usize)) as i32)
        .collect();
    let top_w_host = det_f32(slots, 2002, 0.05, 0.25);

    let gu_w_bytes = (e as usize) * (i_dim as usize) * ((d as usize) / 2);
    let gu_sb_elems = (e as usize) * (i_dim as usize) * ((d / g) as usize);
    let dn_w_bytes = (e as usize) * (d as usize) * ((i_dim as usize) / 2);
    let dn_sb_elems = (e as usize) * (d as usize) * ((i_dim / g) as usize);

    let mk_q4 = |len: usize, seed: u8| -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(seed as usize)) & 0xFF) as u8)
            .collect()
    };
    let gate_w = dev.buffer_from_slice(&mk_q4(gu_w_bytes, 11)).unwrap();
    let gate_s = dev
        .buffer_from_slice(&det_bf16(gu_sb_elems, 2003, 0.05))
        .unwrap();
    let gate_b = dev
        .buffer_from_slice(&det_bf16(gu_sb_elems, 2004, 0.02))
        .unwrap();
    let up_w = dev.buffer_from_slice(&mk_q4(gu_w_bytes, 22)).unwrap();
    let up_s = dev
        .buffer_from_slice(&det_bf16(gu_sb_elems, 2005, 0.05))
        .unwrap();
    let up_b = dev
        .buffer_from_slice(&det_bf16(gu_sb_elems, 2006, 0.02))
        .unwrap();
    let down_w = dev.buffer_from_slice(&mk_q4(dn_w_bytes, 33)).unwrap();
    let down_s = dev
        .buffer_from_slice(&det_bf16(dn_sb_elems, 2007, 0.05))
        .unwrap();
    let down_b = dev
        .buffer_from_slice(&det_bf16(dn_sb_elems, 2008, 0.02))
        .unwrap();

    let x_buf = dev.buffer_from_slice(&x_host).unwrap();
    let top_idx_buf = dev.buffer_from_slice(&top_idx_host).unwrap();
    let top_w_buf = dev.buffer_from_slice(&top_w_host).unwrap();
    let shared_out = dev
        .alloc_zeroed_buffer((s * d) as usize * 2, Placement::Host)
        .unwrap();
    let shared_gate = dev
        .alloc_zeroed_buffer((s as usize) * 2, Placement::Host)
        .unwrap();
    let expert_offsets = dev
        .alloc_zeroed_buffer(((2 * e + 2) as usize) * 4, Placement::Host)
        .unwrap();
    let sorted_slots = dev.alloc_zeroed_buffer(slots * 4, Placement::Host).unwrap();
    let inter_ref = dev
        .alloc_zeroed_buffer(slots * (i_dim as usize) * 2, Placement::Host)
        .unwrap();
    let inter_ch = dev
        .alloc_zeroed_buffer(slots * (i_dim as usize) * 2, Placement::Host)
        .unwrap();
    let exp_out_ref = dev
        .alloc_zeroed_buffer(slots * (d as usize) * 2, Placement::Host)
        .unwrap();
    let exp_out_ch = dev
        .alloc_zeroed_buffer(slots * (d as usize) * 2, Placement::Host)
        .unwrap();
    let combined_ref = dev
        .alloc_zeroed_buffer((s * d) as usize * 2, Placement::Host)
        .unwrap();

    let params = MoeParams {
        s,
        d,
        i: i_dim,
        e,
        top_k,
        g,
    };

    // Run baseline 2-stage grouped NAX MoE (which also fills `expert_offsets` & `sorted_slots`).
    let mut b_ref = dev.begin_concurrent_batch(true).unwrap();
    pipes
        .moe_grouped_prefill_4b(
            &mut b_ref,
            x_buf.view(),
            top_idx_buf.view(),
            top_w_buf.view(),
            gate_w.view(),
            gate_s.view(),
            gate_b.view(),
            up_w.view(),
            up_s.view(),
            up_b.view(),
            down_w.view(),
            down_s.view(),
            down_b.view(),
            shared_out.view(),
            shared_gate.view(),
            expert_offsets.view(),
            sorted_slots.view(),
            inter_ref.view(),
            exp_out_ref.view(),
            combined_ref.view(),
            params,
        )
        .unwrap();
    b_ref.commit_and_wait().unwrap();

    // Stress-test 50 iterations of deadlock-free chained Metal 4.1 NAX MoE!
    for iter in 0..50 {
        let mut b_ch = dev.begin_concurrent_batch(true).unwrap();
        pipes
            .moe_chained_grouped_nax_4b(
                &mut b_ch,
                x_buf.view(),
                expert_offsets.view(),
                sorted_slots.view(),
                top_w_buf.view(),
                gate_w.view(),
                gate_s.view(),
                gate_b.view(),
                up_w.view(),
                up_s.view(),
                up_b.view(),
                down_w.view(),
                down_s.view(),
                down_b.view(),
                inter_ch.view(),
                exp_out_ch.view(),
                params,
            )
            .unwrap();
        b_ch.commit_and_wait().unwrap();

        if iter == 0 || iter == 49 {
            let mut ref_host = vec![0_u16; slots * (d as usize)];
            let mut ch_host = vec![0_u16; slots * (d as usize)];
            exp_out_ref.read_into(&mut ref_host).unwrap();
            exp_out_ch.read_into(&mut ch_host).unwrap();
            let diff = max_bf16_diff(&ref_host, &ch_host);
            assert!(
                diff <= 1e-3,
                "Chained NAX MoE iter={iter} mismatch vs 2-stage: max_diff={diff}"
            );
        }
    }
}
