//! Numerical parity test for narrow-M (`M in {1, 2, 3, 4}`) zero-SMEM Marlin MoE,
//! `m_cnt in [5, 8]` half-sA TC skipping, and expert-staggered FP32 `atomicAdd`
//! (`clade:RFC-131` M2).

#![cfg(feature = "cuda")]

use half::bf16;
use tensa_core::Backend;
use tensa_qwen4_backend::{CommandList, DeviceBuffer, MoeParams, Placement, Qwen4Kernels};

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    (bits - 0.5) * 2.0
}

fn make_bf16(len: usize, seed: &mut u64, scale: f32) -> Vec<bf16> {
    (0..len)
        .map(|_| bf16::from_f32(lcg_f32(seed) * scale))
        .collect()
}

/// Packs synthetic 4-bit affine weights `[E, N, K]` (group size `G=64`) and returns
/// `(packed_u32, scales_bf16, biases_bf16, dequant_f32)`.
fn make_4b_experts(
    e: usize,
    n: usize,
    k: usize,
    g: usize,
    seed: &mut u64,
) -> (Vec<u32>, Vec<bf16>, Vec<bf16>, Vec<f32>) {
    let groups = k / g;
    let packed_per_row = k / 8;
    let mut w_packed = vec![0_u32; e * n * packed_per_row];
    let mut scales = vec![bf16::ZERO; e * n * groups];
    let mut biases = vec![bf16::ZERO; e * n * groups];
    let mut dequant = vec![0.0_f32; e * n * k];

    for ex in 0..e {
        for r in 0..n {
            for gr in 0..groups {
                let sc = bf16::from_f32(0.02 + 0.03 * lcg_f32(seed).abs());
                let bi = bf16::from_f32(lcg_f32(seed) * 0.15);
                let sb_idx = (ex * n + r) * groups + gr;
                scales[sb_idx] = sc;
                biases[sb_idx] = bi;
                let sc_f = sc.to_f32();
                let bi_f = bi.to_f32();
                for j in 0..g {
                    let col = gr * g + j;
                    let q = (((lcg_f32(seed) + 1.0) * 7.5).round() as i32).clamp(0, 15) as u32;
                    let word_idx = (ex * n + r) * packed_per_row + (col / 8);
                    w_packed[word_idx] |= q << ((col % 8) * 4);
                    dequant[(ex * n + r) * k + col] = (q as f32) * sc_f + bi_f;
                }
            }
        }
    }
    (w_packed, scales, biases, dequant)
}

#[test]
fn test_should_match_cpu_reference_across_narrow_m1_to_m4_and_tc_buckets()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_marlin() {
        return Ok(());
    }

    let e = 16_u32;
    let d = 256_u32;
    let i_dim = 128_u32;
    let top_k = 4_u32;
    let s = 16_u32;
    let g = 64_u32;
    let total_slots = (s * top_k) as usize;
    let mut seed = 0x1310_2026_cafe_babe_u64;

    // Craft routing assignments hitting exact expert counts:
    //   e0=1 (small M=1), e1=2 (small M=2), e2=3 (small M=3), e3=4 (small M=4),
    //   e4=5 (TC M=5), e5=8 (TC M=8), e6=16 (TC M=16), e7=17 (16 TC + 1 small), e8=8 (TC M=8).
    // Sum = 1 + 2 + 3 + 4 + 5 + 8 + 16 + 17 + 8 = 64 = S * top_k.
    let target_counts: [(i32, usize); 9] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 8),
        (6, 16),
        (7, 17),
        (8, 8),
    ];
    let mut flat_experts = Vec::with_capacity(total_slots);
    for (ex, cnt) in target_counts {
        flat_experts.extend(std::iter::repeat_n(ex, cnt));
    }
    assert_eq!(flat_experts.len(), total_slots);
    // Stride-permute across token slots so concurrent experts collide on the same tokens.
    let mut top_idx_host = vec![0_i32; total_slots];
    for (i, ex) in flat_experts.into_iter().enumerate() {
        let slot = (i * 13 + 3) % total_slots;
        top_idx_host[slot] = ex;
    }

    let top_w_host: Vec<f32> = (0..total_slots)
        .map(|_| 0.1 + 0.3 * lcg_f32(&mut seed).abs())
        .collect();
    let x_host = make_bf16((s * d) as usize, &mut seed, 0.4);
    let shared_out_host = make_bf16((s * d) as usize, &mut seed, 0.3);
    let shared_gate_host = make_bf16(s as usize, &mut seed, 0.5);

    let (gate_w, gate_s, gate_b, gate_f32) = make_4b_experts(
        e as usize,
        i_dim as usize,
        d as usize,
        g as usize,
        &mut seed,
    );
    let (up_w, up_s, up_b, up_f32) = make_4b_experts(
        e as usize,
        i_dim as usize,
        d as usize,
        g as usize,
        &mut seed,
    );
    let (down_w, down_s, down_b, down_f32) = make_4b_experts(
        e as usize,
        d as usize,
        i_dim as usize,
        g as usize,
        &mut seed,
    );

    let x_buf = ctx.buffer_from_slice(&x_host)?;
    let top_idx_buf = ctx.buffer_from_slice(&top_idx_host)?;
    let top_w_buf = ctx.buffer_from_slice(&top_w_host)?;
    let shared_out_buf = ctx.buffer_from_slice(&shared_out_host)?;
    let shared_gate_buf = ctx.buffer_from_slice(&shared_gate_host)?;

    let gate_w_buf = ctx.buffer_from_slice(&gate_w)?;
    let gate_s_buf = ctx.buffer_from_slice(&gate_s)?;
    let gate_b_buf = ctx.buffer_from_slice(&gate_b)?;
    let up_w_buf = ctx.buffer_from_slice(&up_w)?;
    let up_s_buf = ctx.buffer_from_slice(&up_s)?;
    let up_b_buf = ctx.buffer_from_slice(&up_b)?;
    let down_w_buf = ctx.buffer_from_slice(&down_w)?;
    let down_s_buf = ctx.buffer_from_slice(&down_s)?;
    let down_b_buf = ctx.buffer_from_slice(&down_b)?;

    let mut repack_batch = ctx.begin_concurrent_batch(false)?;
    let gu_marlin = pipes.marlin_repack_gate_up(
        &ctx,
        &mut repack_batch,
        gate_w_buf.view(),
        gate_s_buf.view(),
        gate_b_buf.view(),
        up_w_buf.view(),
        up_s_buf.view(),
        up_b_buf.view(),
        e,
        i_dim,
        d,
        4,
        g,
    )?;
    let down_marlin = pipes.marlin_repack_3d(
        &ctx,
        &mut repack_batch,
        down_w_buf.view(),
        down_s_buf.view(),
        down_b_buf.view(),
        e,
        d,
        i_dim,
        4,
        g,
    )?;
    repack_batch.commit_and_wait()?;

    let expert_offsets = ctx.alloc_zeroed_buffer(((e + 1) * 4) as usize, Placement::Device)?;
    let sorted_slots = ctx.alloc_zeroed_buffer(total_slots * 4, Placement::Device)?;
    let inter_buf =
        ctx.alloc_zeroed_buffer(total_slots * (i_dim as usize) * 2, Placement::Device)?;
    let accum_f32 = ctx.alloc_zeroed_buffer((s * d) as usize * 4, Placement::Host)?;

    let params = MoeParams {
        s,
        d,
        i: i_dim,
        e,
        top_k,
        g,
    };

    // Execute 3 times to also cover CUDA Graph capture + replay.
    for _ in 0..3 {
        let mut batch = ctx.begin_concurrent_batch(false)?;
        pipes.moe_build_marlin_tasks(
            &mut batch,
            top_idx_buf.view(),
            expert_offsets.view(),
            sorted_slots.view(),
            params,
        )?;
        batch.barrier()?;
        pipes.moe_marlin_exec_f32_4b(
            &mut batch,
            x_buf.view(),
            sorted_slots.view(),
            top_w_buf.view(),
            gu_marlin.as_view(),
            down_marlin.as_view(),
            shared_out_buf.view(),
            shared_gate_buf.view(),
            inter_buf.view(),
            accum_f32.view(),
            params,
        )?;
        batch.commit_and_wait()?;
    }

    let mut gpu_out = vec![0.0_f32; (s * d) as usize];
    accum_f32.read_into(&mut gpu_out)?;

    // Exact CPU FP32 reference.
    let mut cpu_out = vec![0.0_f32; (s * d) as usize];
    for tok in 0..(s as usize) {
        let sg = shared_gate_host[tok].to_f32();
        let sig = 1.0_f32 / (1.0_f32 + (-sg).exp());
        for col in 0..(d as usize) {
            cpu_out[tok * (d as usize) + col] =
                sig * shared_out_host[tok * (d as usize) + col].to_f32();
        }
        for k_i in 0..(top_k as usize) {
            let slot = tok * (top_k as usize) + k_i;
            let ex = top_idx_host[slot] as usize;
            let wt = top_w_host[slot];
            let mut inter = vec![0.0_f32; i_dim as usize];
            for r in 0..(i_dim as usize) {
                let mut g_acc = 0.0_f32;
                let mut u_acc = 0.0_f32;
                let w_off = (ex * (i_dim as usize) + r) * (d as usize);
                for c in 0..(d as usize) {
                    let xv = x_host[tok * (d as usize) + c].to_f32();
                    g_acc += xv * gate_f32[w_off + c];
                    u_acc += xv * up_f32[w_off + c];
                }
                let silu = g_acc / (1.0_f32 + (-g_acc).exp());
                inter[r] = bf16::from_f32(silu * u_acc).to_f32();
            }
            for col in 0..(d as usize) {
                let mut acc = 0.0_f32;
                let w_off = (ex * (d as usize) + col) * (i_dim as usize);
                for r in 0..(i_dim as usize) {
                    acc += inter[r] * down_f32[w_off + r];
                }
                cpu_out[tok * (d as usize) + col] += wt * acc;
            }
        }
    }

    let mut max_diff = 0.0_f32;
    let mut max_abs_ref = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (g_v, c_v) in gpu_out.iter().zip(cpu_out.iter()) {
        assert!(g_v.is_finite(), "non-finite GPU output");
        max_diff = max_diff.max((g_v - c_v).abs());
        max_abs_ref = max_abs_ref.max(c_v.abs());
        dot += f64::from(*g_v) * f64::from(*c_v);
        na += f64::from(*g_v) * f64::from(*g_v);
        nb += f64::from(*c_v) * f64::from(*c_v);
    }
    let cosine = dot / (na.sqrt() * nb.sqrt());
    let rel_diff = max_diff / max_abs_ref.max(1e-6);
    assert!(
        cosine > 0.99999 && rel_diff < 5e-3,
        "M2 narrow-M Marlin MoE parity failed: cosine={cosine:.6} max_diff={max_diff:.5} \
         rel_diff={rel_diff:.6}"
    );
    Ok(())
}

#[test]
fn test_should_match_cpu_reference_on_p0_unified_tc_combine_and_router()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_marlin() {
        return Ok(());
    }

    // Exercise P0 unified single-kernel TC MoE (`BN_OUT=64`, `BN=128`, L2-hot zero-atomicAdd
    // `expert_out` + `combine_shared` unrolled `top_k=8`) AND 3-stage `BN=16` TC router at
    // real Qwen4 `E=256, top_k=8` shape!
    let e = 256_u32;
    let d = 512_u32;
    let i_dim = 192_u32;
    let top_k = 8_u32;
    let s = 32_u32;
    let g = 64_u32;
    let total_slots = (s * top_k) as usize;
    let mut seed = 0x1320_0001_dead_beef_u64;

    let x_host = make_bf16((s * d) as usize, &mut seed, 0.35);
    let gate_w_router_host = make_bf16((e * d) as usize, &mut seed, 0.15);
    let shared_out_host = make_bf16((s * d) as usize, &mut seed, 0.3);
    let shared_gate_host = make_bf16(s as usize, &mut seed, 0.4);

    let x_buf = ctx.buffer_from_slice(&x_host)?;
    let gate_w_router_buf = ctx.buffer_from_slice(&gate_w_router_host)?;
    let shared_out_buf = ctx.buffer_from_slice(&shared_out_host)?;
    let shared_gate_buf = ctx.buffer_from_slice(&shared_gate_host)?;
    let router_logits_buf = ctx.alloc_zeroed_buffer((s * e) as usize * 4, Placement::Host)?;
    let top_idx_buf = ctx.alloc_zeroed_buffer(total_slots * 4, Placement::Host)?;
    let top_w_buf = ctx.alloc_zeroed_buffer(total_slots * 4, Placement::Host)?;

    // 1. Verify P0 3-stage `BN=16` TC router (`moe_router_topk`).
    {
        let mut batch = ctx.begin_concurrent_batch(false)?;
        pipes.moe_router_topk(
            &mut batch,
            x_buf.view(),
            gate_w_router_buf.view(),
            router_logits_buf.view(),
            top_idx_buf.view(),
            top_w_buf.view(),
            MoeParams {
                s,
                d,
                i: i_dim,
                e,
                top_k,
                g,
            },
        )?;
        batch.commit_and_wait()?;
    }
    let mut gpu_logits = vec![0.0_f32; (s * e) as usize];
    router_logits_buf.read_into(&mut gpu_logits)?;
    let mut max_router_diff = 0.0_f32;
    for tok in 0..(s as usize) {
        for ex in 0..(e as usize) {
            let mut acc = 0.0_f32;
            for c in 0..(d as usize) {
                acc += x_host[tok * (d as usize) + c].to_f32()
                    * gate_w_router_host[ex * (d as usize) + c].to_f32();
            }
            let diff = (gpu_logits[tok * (e as usize) + ex] - acc).abs();
            max_router_diff = max_router_diff.max(diff);
        }
    }
    assert!(
        max_router_diff < 5e-2,
        "P0 BN=16 TC router logits mismatch: max_diff={max_router_diff:.5}"
    );

    // 2. Verify P0 unified TC MoE (`BN_OUT=64` + `BN=128` L2-hot `expert_out` + `combine_shared`).
    let mut top_idx_host = vec![0_i32; total_slots];
    let mut top_w_host = vec![0.0_f32; total_slots];
    top_idx_buf.read_into(&mut top_idx_host)?;
    top_w_buf.read_into(&mut top_w_host)?;

    let e_small = 32_u32;
    for id in &mut top_idx_host {
        *id = (*id).rem_euclid(e_small as i32);
    }
    let top_idx_small = ctx.buffer_from_slice(&top_idx_host)?;

    let (gate_w, gate_s, gate_b, gate_f32) = make_4b_experts(
        e_small as usize,
        i_dim as usize,
        d as usize,
        g as usize,
        &mut seed,
    );
    let (up_w, up_s, up_b, up_f32) = make_4b_experts(
        e_small as usize,
        i_dim as usize,
        d as usize,
        g as usize,
        &mut seed,
    );
    let (down_w, down_s, down_b, down_f32) = make_4b_experts(
        e_small as usize,
        d as usize,
        i_dim as usize,
        g as usize,
        &mut seed,
    );
    let gate_w_buf = ctx.buffer_from_slice(&gate_w)?;
    let gate_s_buf = ctx.buffer_from_slice(&gate_s)?;
    let gate_b_buf = ctx.buffer_from_slice(&gate_b)?;
    let up_w_buf = ctx.buffer_from_slice(&up_w)?;
    let up_s_buf = ctx.buffer_from_slice(&up_s)?;
    let up_b_buf = ctx.buffer_from_slice(&up_b)?;
    let down_w_buf = ctx.buffer_from_slice(&down_w)?;
    let down_s_buf = ctx.buffer_from_slice(&down_s)?;
    let down_b_buf = ctx.buffer_from_slice(&down_b)?;

    let mut repack_batch = ctx.begin_concurrent_batch(false)?;
    let gu_marlin = pipes.marlin_repack_gate_up(
        &ctx,
        &mut repack_batch,
        gate_w_buf.view(),
        gate_s_buf.view(),
        gate_b_buf.view(),
        up_w_buf.view(),
        up_s_buf.view(),
        up_b_buf.view(),
        e_small,
        i_dim,
        d,
        4,
        g,
    )?;
    let down_marlin = pipes.marlin_repack_3d(
        &ctx,
        &mut repack_batch,
        down_w_buf.view(),
        down_s_buf.view(),
        down_b_buf.view(),
        e_small,
        d,
        i_dim,
        4,
        g,
    )?;
    repack_batch.commit_and_wait()?;

    let expert_offsets =
        ctx.alloc_zeroed_buffer(((e_small + 1) * 4) as usize, Placement::Device)?;
    let sorted_slots = ctx.alloc_zeroed_buffer(total_slots * 4, Placement::Device)?;
    let inter_buf =
        ctx.alloc_zeroed_buffer(total_slots * (i_dim as usize) * 2, Placement::Device)?;
    let expert_out = ctx.alloc_zeroed_buffer(total_slots * (d as usize) * 2, Placement::Device)?;
    let block_out = ctx.alloc_zeroed_buffer((s * d) as usize * 2, Placement::Host)?;

    let moe_p = MoeParams {
        s,
        d,
        i: i_dim,
        e: e_small,
        top_k,
        g,
    };
    let mut batch = ctx.begin_concurrent_batch(false)?;
    pipes.moe_build_marlin_tasks(
        &mut batch,
        top_idx_small.view(),
        expert_offsets.view(),
        sorted_slots.view(),
        moe_p,
    )?;
    batch.barrier()?;
    pipes.moe_marlin_gate_up_f32_4b(
        &mut batch,
        x_buf.view(),
        sorted_slots.view(),
        gu_marlin.as_view(),
        inter_buf.view(),
        moe_p,
    )?;
    batch.barrier()?;
    pipes.moe_marlin_down_and_combine_4b(
        &mut batch,
        inter_buf.view(),
        sorted_slots.view(),
        top_w_buf.view(),
        down_marlin.as_view(),
        expert_out.view(),
        shared_out_buf.view(),
        shared_gate_buf.view(),
        block_out.view(),
        moe_p,
    )?;
    batch.commit_and_wait()?;

    let mut gpu_bf16 = vec![bf16::ZERO; (s * d) as usize];
    block_out.read_into(&mut gpu_bf16)?;

    let mut cpu_out = vec![0.0_f32; (s * d) as usize];
    for tok in 0..(s as usize) {
        let sg = shared_gate_host[tok].to_f32();
        let sig = 1.0_f32 / (1.0_f32 + (-sg).exp());
        for col in 0..(d as usize) {
            cpu_out[tok * (d as usize) + col] =
                sig * shared_out_host[tok * (d as usize) + col].to_f32();
        }
        for k_i in 0..(top_k as usize) {
            let slot = tok * (top_k as usize) + k_i;
            let ex = top_idx_host[slot] as usize;
            let wt = top_w_host[slot];
            let mut inter = vec![0.0_f32; i_dim as usize];
            for r in 0..(i_dim as usize) {
                let mut g_acc = 0.0_f32;
                let mut u_acc = 0.0_f32;
                let w_off = (ex * (i_dim as usize) + r) * (d as usize);
                for c in 0..(d as usize) {
                    let xv = x_host[tok * (d as usize) + c].to_f32();
                    g_acc += xv * gate_f32[w_off + c];
                    u_acc += xv * up_f32[w_off + c];
                }
                let silu = g_acc / (1.0_f32 + (-g_acc).exp());
                inter[r] = bf16::from_f32(silu * u_acc).to_f32();
            }
            for col in 0..(d as usize) {
                let mut acc = 0.0_f32;
                let w_off = (ex * (d as usize) + col) * (i_dim as usize);
                for r in 0..(i_dim as usize) {
                    acc += inter[r] * down_f32[w_off + r];
                }
                cpu_out[tok * (d as usize) + col] += bf16::from_f32(wt * acc).to_f32();
            }
        }
    }

    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (g_v, c_v) in gpu_bf16.iter().zip(cpu_out.iter()) {
        let gf = g_v.to_f32();
        assert!(gf.is_finite(), "non-finite GPU output");
        dot += f64::from(gf) * f64::from(*c_v);
        na += f64::from(gf) * f64::from(gf);
        nb += f64::from(*c_v) * f64::from(*c_v);
    }
    let cosine = dot / (na.sqrt() * nb.sqrt());
    assert!(
        cosine > 0.9999,
        "P0 unified TC L2-hot combine parity failed: cosine={cosine:.6}"
    );
    Ok(())
}

#[test]
fn test_should_match_cpu_reference_on_p2_bn16_k4_and_bn128_marlin()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = tensa_cuda::CudaContext::open()?;
    let pipes = Qwen4Kernels::load(&ctx)?;
    if !pipes.has_marlin() {
        return Ok(());
    }

    let mut seed = 0x1320_0002_1234_5678_u64;
    // Case A: Narrow-N Zero-Split-K (`N=260, K=512, M=64` -> dispatches `qmm_marlin_bn16_k4_4b`).
    // Case B: Wide-N `BN=128, BM=32` (`N=8320, K=256, M=64` -> dispatches
    // `qmm_marlin_bn128_32_4b`).
    for (label, m, n, k) in [
        ("bn16_k4_hc_down", 64_u32, 260_u32, 512_u32),
        ("bn128_32_wide_n", 64_u32, 8320_u32, 256_u32),
    ] {
        let g = 64_u32;
        let x_host = make_bf16((m * k) as usize, &mut seed, 0.3);
        let (w_q, w_s, w_b, w_f32) =
            make_4b_experts(1, n as usize, k as usize, g as usize, &mut seed);
        let x_buf = ctx.buffer_from_slice(&x_host)?;
        let wq_buf = ctx.buffer_from_slice(&w_q)?;
        let ws_buf = ctx.buffer_from_slice(&w_s)?;
        let wb_buf = ctx.buffer_from_slice(&w_b)?;
        let y_buf = ctx.alloc_zeroed_buffer((m * n) as usize * 2, Placement::Host)?;

        let mut rb = ctx.begin_concurrent_batch(false)?;
        let w_marlin = pipes.marlin_repack_3d(
            &ctx,
            &mut rb,
            wq_buf.view(),
            ws_buf.view(),
            wb_buf.view(),
            1,
            n,
            k,
            4,
            g,
        )?;
        rb.commit_and_wait()?;

        let mut batch = ctx.begin_concurrent_batch(false)?;
        pipes.qmm_marlin(
            &mut batch,
            x_buf.view(),
            w_marlin.as_view(),
            y_buf.view(),
            m,
        )?;
        batch.commit_and_wait()?;

        let mut gpu_bf16 = vec![bf16::ZERO; (m * n) as usize];
        y_buf.read_into(&mut gpu_bf16)?;

        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for row in 0..(m as usize) {
            for col in 0..(n as usize) {
                let mut acc = 0.0_f32;
                let w_off = col * (k as usize);
                let x_off = row * (k as usize);
                for kk in 0..(k as usize) {
                    acc += x_host[x_off + kk].to_f32() * w_f32[w_off + kk];
                }
                let gf = gpu_bf16[row * (n as usize) + col].to_f32();
                assert!(gf.is_finite(), "{label}: non-finite GPU output");
                dot += f64::from(gf) * f64::from(acc);
                na += f64::from(gf) * f64::from(gf);
                nb += f64::from(acc) * f64::from(acc);
            }
        }
        let cosine = dot / (na.sqrt() * nb.sqrt());
        assert!(
            cosine > 0.9999,
            "P2 {label} parity failed: cosine={cosine:.6}"
        );
    }
    Ok(())
}
