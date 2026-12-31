//! Orthogonal E2E parity tests for Inference P1 (`tensa-ops`):
//! 1. Marlin Q4/Q8 parity across `M in {1, 2, 7, 8, 15, 16, 32, 48, 64, 96, 128}` and
//!    non-power-of-two `K/N` shapes (including wide `N = 4096` exercising `32x64_tc` and
//!    `64x128_tc` dispatch on CUDA) with non-zero sentinel output buffers.
//! 2. `DevicePosTable` + `DecodeStepGraph` step-by-step exact parity vs eager decode across 16
//!    steps, plus key-change invalidation, explicit `invalidate()`, and clean `Drop`.
//! 3. Nemotron-H ReLU^2 MoE grouped BF16, MLX-4bit (including `T = 6`, the Metal NAX tile-bound
//!    regression shape), and 3D Marlin Q4 (`repack_affine_marlin_3d` +
//!    `mlx_moe_marlin_forward_f32`) parity across `T in {1, 2, 6, 16, 32}` with non-zero sentinel
//!    output buffers.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod common;

use std::sync::Arc;

use common::{
    Rng, SharedOpsLibrary, TestBackend, alloc_sentinel_bf16, alloc_sentinel_f32,
    bf16_slice_to_bytes, cosine, f32_bytes, f32_to_bf16_bytes, max_abs_diff, read_bf16, read_f32,
    try_new_ctx, u32_bytes,
};
use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, Placement, dequantize_mlx_affine_f32,
    quantize_bf16_mlx_affine,
};
use tensa_ops::{
    DecodeStepGraph, DevicePosTable, NopeAttnParams, NopeKvAppendParams, Relu2MoeParams,
    SharedNopeAttnOps, SharedQuantOps, SharedRelu2MoeOps, decode_graph_key,
    quant_ops::{
        MarlinAffineWeight, marlin_affine_matmul_cpu, quantize_bf16_to_affine_parts,
        repack_affine_marlin_2d, repack_affine_marlin_3d,
    },
};

#[allow(clippy::too_many_arguments)]
fn cpu_relu2_moe_f32(
    x_bf16: &[bf16],
    w1_experts: &[Vec<f32>],
    w2_experts: &[Vec<f32>],
    topk_idx: &[u32],
    topk_w: &[f32],
    t: usize,
    k: usize,
    d: usize,
    inter: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * d];
    for tok in 0..t {
        let x_row = &x_bf16[tok * d..(tok * d + d)];
        for slot in 0..k {
            let e = topk_idx[tok * k + slot] as usize;
            let weight = topk_w[tok * k + slot];
            let w1 = &w1_experts[e];
            let w2 = &w2_experts[e];
            let mut h = vec![0.0_f32; inter];
            for r in 0..inter {
                let mut acc = 0.0_f32;
                let w_row = &w1[r * d..(r * d + d)];
                for c in 0..d {
                    acc += x_row[c].to_f32() * w_row[c];
                }
                let r_pos = acc.max(0.0);
                // Match BF16 intermediate quantization between Up+ReLU^2 and Down.
                h[r] = bf16::from_f32(r_pos * r_pos).to_f32();
            }
            for r in 0..d {
                let mut acc = 0.0_f32;
                let w_row = &w2[r * inter..(r * inter + inter)];
                for c in 0..inter {
                    acc += h[c] * w_row[c];
                }
                out[tok * d + r] += weight * acc;
            }
        }
    }
    out
}

#[test]
fn marlin_q4_q8_full_m_sweep_and_non_pow2_with_sentinel_outputs() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");
    let mut rng = Rng::new(0x91A1_0001);

    // Non-power-of-two K/N + aligned shapes covering every Marlin tile/tail regime.
    let shapes = [
        (192usize, 128usize, 64u32),
        (320, 256, 64),
        (130, 128, 64),
        (255, 192, 64),
        (512, 256, 128),
    ];
    let m_sweep = [1usize, 2, 7, 8, 15, 16, 32, 48, 64, 96, 128];

    for (n, k, gs) in shapes {
        let w_f32 = rng.vec(n * k, 0.25);
        let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        for bits in [4u32, 8u32] {
            let (wq, scales, biases) =
                quantize_bf16_to_affine_parts(&w_bf16, n, k, bits, gs).expect("quantize parts");
            let repacked =
                repack_affine_marlin_2d(&wq, &scales, &biases, n, k, bits, gs).expect("repack");
            let marlin_w =
                MarlinAffineWeight::from_bf16_slice(dev.as_ref(), &w_bf16, n, k, bits, gs)
                    .expect("upload marlin weight");

            for &m in &m_sweep {
                let x_f32 = rng.vec(m * k, 0.35);
                let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
                let x_buf = dev
                    .device_buffer_from_slice(&f32_to_bf16_bytes(&x_f32))
                    .expect("x_buf");
                // Non-zero sentinel guarantees unwritten output rows/cols are immediately caught.
                let y_buf = alloc_sentinel_bf16(dev.as_ref(), m * n, 123.5);

                let mut enc = dev.begin_batch().expect("batch");
                quant
                    .linear_marlin_affine(
                        &mut enc,
                        x_buf.view(),
                        marlin_w.as_view(),
                        y_buf.view(),
                        m as u32,
                    )
                    .expect("linear_marlin_affine");
                enc.commit_and_wait().expect("wait");

                let got = read_bf16::<TestBackend>(&y_buf);
                let expected = marlin_affine_matmul_cpu(&x_bf16, &repacked, m, n, k, bits)
                    .expect("cpu marlin ref");

                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "non-finite Marlin output for bits={bits} gs={gs} shape=({n},{k}) M={m}"
                );
                let diff = max_abs_diff(&got, &expected);
                let cos = cosine(&got, &expected);
                let tol = if bits == 4 { 0.12 } else { 0.06 };
                assert!(
                    diff < tol && cos > 0.9995,
                    "Marlin parity failure bits={bits} gs={gs} shape=({n},{k}) M={m}: \
                     max_abs_diff={diff} cos={cos}"
                );
            }
        }
    }

    // Exercise the wide-CTA `32x64_tc` and `64x128_tc` dispatch thresholds on CUDA (`N = 4096`).
    let (n_wide, k_wide, gs_wide) = (4096usize, 512usize, 64u32);
    let w_f32 = rng.vec(n_wide * k_wide, 0.15);
    let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    for bits in [4u32, 8u32] {
        let (wq, scales, biases) =
            quantize_bf16_to_affine_parts(&w_bf16, n_wide, k_wide, bits, gs_wide)
                .expect("quantize wide");
        let repacked =
            repack_affine_marlin_2d(&wq, &scales, &biases, n_wide, k_wide, bits, gs_wide)
                .expect("repack wide");
        let marlin_w = MarlinAffineWeight::from_bf16_slice(
            dev.as_ref(),
            &w_bf16,
            n_wide,
            k_wide,
            bits,
            gs_wide,
        )
        .expect("upload wide marlin");
        for m in [1usize, 16, 32, 64, 128] {
            let x_f32 = rng.vec(m * k_wide, 0.2);
            let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let x_buf = dev
                .device_buffer_from_slice(&f32_to_bf16_bytes(&x_f32))
                .expect("x_wide");
            let y_buf = alloc_sentinel_bf16(dev.as_ref(), m * n_wide, -99.5);
            let mut enc = dev.begin_batch().expect("wide batch");
            quant
                .linear_marlin_affine(
                    &mut enc,
                    x_buf.view(),
                    marlin_w.as_view(),
                    y_buf.view(),
                    m as u32,
                )
                .expect("wide marlin");
            enc.commit_and_wait().expect("wait wide");
            let got = read_bf16::<TestBackend>(&y_buf);
            let expected = marlin_affine_matmul_cpu(&x_bf16, &repacked, m, n_wide, k_wide, bits)
                .expect("cpu wide");
            let diff = max_abs_diff(&got, &expected);
            let cos = cosine(&got, &expected);
            assert!(
                diff < 0.15 && cos > 0.9995,
                "Wide Marlin failure bits={bits} M={m}: max_abs_diff={diff} cos={cos}"
            );
        }
    }
}

#[test]
fn decode_step_graph_and_device_pos_table_16step_exact_parity_and_lifecycle() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let nope = SharedNopeAttnOps::<TestBackend>::from_library(lib.library()).expect("nope ops");

    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let capacity = 32usize;
    let num_splits = 4usize;
    let steps = 16usize;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut rng = Rng::new(0x91A1_0002);
    let mut pos_table = DevicePosTable::new(dev.as_ref(), 1).expect("pos_table");
    let mut step_graph = DecodeStepGraph::new(Arc::clone(&dev));

    // Fixed-address buffers for graphed path vs independent buffers for eager scalar path.
    let mut q_buf = dev
        .alloc_buffer(n_heads * head_dim * 2, Placement::Host)
        .expect("q_buf");
    let mut k_in = dev
        .alloc_buffer(n_kv_heads * head_dim * 2, Placement::Host)
        .expect("k_in");
    let mut v_in = dev
        .alloc_buffer(n_kv_heads * head_dim * 2, Placement::Host)
        .expect("v_in");

    let k_cache_graph = dev
        .alloc_zeroed_buffer(n_kv_heads * capacity * head_dim * 2, Placement::Device)
        .expect("kc_g");
    let v_cache_graph = dev
        .alloc_zeroed_buffer(n_kv_heads * capacity * head_dim * 2, Placement::Device)
        .expect("vc_g");
    let out_graph = alloc_sentinel_bf16(dev.as_ref(), n_heads * head_dim, 77.0);
    let split_o = dev
        .alloc_zeroed_buffer(n_heads * num_splits * head_dim * 4, Placement::Device)
        .expect("split_o");
    let split_lse = dev
        .alloc_zeroed_buffer(n_heads * num_splits * 2 * 4, Placement::Device)
        .expect("split_lse");

    let k_cache_eager = dev
        .alloc_zeroed_buffer(n_kv_heads * capacity * head_dim * 2, Placement::Device)
        .expect("kc_e");
    let v_cache_eager = dev
        .alloc_zeroed_buffer(n_kv_heads * capacity * head_dim * 2, Placement::Device)
        .expect("vc_e");
    let out_eager = alloc_sentinel_bf16(dev.as_ref(), n_heads * head_dim, -77.0);

    let graph_key = decode_graph_key(&[
        n_heads as u64,
        n_kv_heads as u64,
        head_dim as u64,
        capacity as u64,
    ]);

    for pos in 0..steps {
        let q_bytes = f32_to_bf16_bytes(&rng.vec(n_heads * head_dim, 0.35));
        let k_bytes = f32_to_bf16_bytes(&rng.vec(n_kv_heads * head_dim, 0.35));
        let v_bytes = f32_to_bf16_bytes(&rng.vec(n_kv_heads * head_dim, 0.35));
        dev.write_device_slice(&mut q_buf, &q_bytes)
            .expect("write q");
        dev.write_device_slice(&mut k_in, &k_bytes)
            .expect("write k");
        dev.write_device_slice(&mut v_in, &v_bytes)
            .expect("write v");

        pos_table
            .set_solo_decode(dev.as_ref(), pos as u32)
            .expect("update pos_table");

        // Switch key mid-run at step 10 to verify seamless re-capture / invalidation lifecycle.
        let key = if pos < 10 { graph_key } else { graph_key ^ 1 };

        step_graph
            .run_or_capture_sync(key, || {
                let mut enc = dev.begin_batch()?;
                nope.kv_append_devpos_bf16(
                    &mut enc,
                    k_in.view(),
                    v_in.view(),
                    k_cache_graph.view(),
                    v_cache_graph.view(),
                    pos_table.pos_view(1)?,
                    n_kv_heads,
                    head_dim,
                    capacity,
                )?;
                enc.barrier()?;
                nope.gqa_decode_splitkv_devlen_bf16(
                    &mut enc,
                    q_buf.view(),
                    k_cache_graph.view(),
                    v_cache_graph.view(),
                    split_o.view(),
                    split_lse.view(),
                    pos_table.kv_len_view(1)?,
                    out_graph.view(),
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    num_splits,
                    scale,
                )?;
                enc.commit_and_wait()
            })
            .expect("graphed step");

        // Eager scalar reference step.
        let mut enc = dev.begin_batch().expect("eager batch");
        nope.kv_append_bf16(
            &mut enc,
            k_in.view(),
            v_in.view(),
            k_cache_eager.view(),
            v_cache_eager.view(),
            NopeKvAppendParams {
                num_tokens: 1,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                start_pos: pos as u32,
                capacity: capacity as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("eager kv_append");
        enc.barrier().expect("barrier");
        nope.gqa_attn_bf16(
            &mut enc,
            q_buf.view(),
            k_cache_eager.view(),
            v_cache_eager.view(),
            out_eager.view(),
            NopeAttnParams {
                q_len: 1,
                kv_len: (pos + 1) as u32,
                start_pos: pos as u32,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
                num_splits: 1,
                group_size: 32,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("eager decode");
        enc.commit_and_wait().expect("eager wait");

        let g_out = read_bf16::<TestBackend>(&out_graph);
        let e_out = read_bf16::<TestBackend>(&out_eager);
        let diff = max_abs_diff(&g_out, &e_out);
        assert!(
            diff < 2e-2,
            "step {pos}: graphed devpos/devlen diverged from eager scalar (max_abs_diff={diff})"
        );
    }

    let stats = step_graph.stats();
    if dev.supports_whole_step_graph() {
        // Key 1 (steps 0..10): 1 warmup + 1 capture (with immediate replay) + 8 replays = 9.
        // Key 2 (steps 10..16): 1 warmup + 1 capture (with immediate replay) + 4 replays = 5.
        assert_eq!(
            stats.captures, 2,
            "expected 2 zero-update captures: {stats:?}"
        );
        assert_eq!(stats.replays, 14, "expected 14 graph replays: {stats:?}");
        assert_eq!(
            stats.eager_runs, 2,
            "expected 2 warmup eager runs: {stats:?}"
        );
        assert_eq!(stats.capture_fallbacks, 0, "unexpected fallback: {stats:?}");
        assert!(step_graph.is_captured_for(graph_key ^ 1));
    } else {
        assert_eq!(stats.captures, 0);
        assert_eq!(stats.replays, 0);
        assert_eq!(stats.eager_runs, steps as u64);
    }

    // Explicit invalidate + Drop must cleanly release graph handles without errors.
    step_graph.invalidate();
    assert!(!step_graph.is_captured_for(graph_key ^ 1));
    drop(step_graph);
}

#[test]
fn nemotron_relu2_moe_bf16_mlx4_and_marlin_q4_3d_parity_across_t() {
    let Some(dev) = try_new_ctx() else {
        return;
    };
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
    let moe = SharedRelu2MoeOps::<TestBackend>::from_library(lib.library()).expect("moe ops");
    let mut rng = Rng::new(0x91A1_0003);

    let d = 128usize;
    let inter = 128usize;
    let num_experts = 8usize;
    let top_k = 2usize;
    let gs = 64u32;

    let mut w1_bf16_all = Vec::with_capacity(num_experts * inter * d * 2);
    let mut w2_bf16_all = Vec::with_capacity(num_experts * d * inter * 2);
    let mut w1_bf16_ref = Vec::with_capacity(num_experts);
    let mut w2_bf16_ref = Vec::with_capacity(num_experts);

    let mut w1_q_all = Vec::new();
    let mut s1_all: Vec<bf16> = Vec::new();
    let mut z1_all: Vec<bf16> = Vec::new();
    let mut w2_q_all = Vec::new();
    let mut s2_all: Vec<bf16> = Vec::new();
    let mut z2_all: Vec<bf16> = Vec::new();
    let mut w1_mlx_ref = Vec::with_capacity(num_experts);
    let mut w2_mlx_ref = Vec::with_capacity(num_experts);

    for _ in 0..num_experts {
        let w1_f = rng.vec(inter * d, 0.2);
        let w2_f = rng.vec(d * inter, 0.2);
        let w1_b = f32_to_bf16_bytes(&w1_f);
        let w2_b = f32_to_bf16_bytes(&w2_f);
        w1_bf16_all.extend_from_slice(&w1_b);
        w2_bf16_all.extend_from_slice(&w2_b);
        w1_bf16_ref.push(w1_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect());
        w2_bf16_ref.push(w2_f.iter().map(|&v| bf16::from_f32(v).to_f32()).collect());

        let (q1, s1, z1) = quantize_bf16_mlx_affine(&w1_b, inter, d, 4, gs).expect("quant w1 mlx4");
        let (q2, s2, z2) = quantize_bf16_mlx_affine(&w2_b, d, inter, 4, gs).expect("quant w2 mlx4");
        w1_mlx_ref
            .push(dequantize_mlx_affine_f32(&q1, &s1, &z1, inter, d, 4, gs).expect("deq w1 mlx4"));
        w2_mlx_ref
            .push(dequantize_mlx_affine_f32(&q2, &s2, &z2, d, inter, 4, gs).expect("deq w2 mlx4"));
        w1_q_all.extend_from_slice(&q1);
        s1_all.extend_from_slice(&s1);
        z1_all.extend_from_slice(&z1);
        w2_q_all.extend_from_slice(&q2);
        s2_all.extend_from_slice(&s2);
        z2_all.extend_from_slice(&z2);
    }

    let s1_bytes = bf16_slice_to_bytes(&s1_all);
    let z1_bytes = bf16_slice_to_bytes(&z1_all);
    let s2_bytes = bf16_slice_to_bytes(&s2_all);
    let z2_bytes = bf16_slice_to_bytes(&z2_all);

    // Verify 3D Marlin Q4 repacking on ALL platforms (CPU/Metal/CUDA).
    let w1_marlin_3d = repack_affine_marlin_3d(
        &w1_q_all,
        &s1_bytes,
        &z1_bytes,
        num_experts,
        inter,
        d,
        4,
        gs,
    )
    .expect("repack w1 3d");
    let w2_marlin_3d = repack_affine_marlin_3d(
        &w2_q_all,
        &s2_bytes,
        &z2_bytes,
        num_experts,
        d,
        inter,
        4,
        gs,
    )
    .expect("repack w2 3d");
    assert_eq!(w1_marlin_3d.n_pad, inter);
    assert_eq!(w1_marlin_3d.k_pad, d);
    assert_eq!(w2_marlin_3d.n_pad, d);
    assert_eq!(w2_marlin_3d.k_pad, inter);

    let w1_bf16_buf = dev.device_buffer_from_slice(&w1_bf16_all).expect("w1_bf16");
    let w2_bf16_buf = dev.device_buffer_from_slice(&w2_bf16_all).expect("w2_bf16");
    let w1_q_buf = dev.device_buffer_from_slice(&w1_q_all).expect("w1_q");
    let s1_buf = dev.device_buffer_from_slice(&s1_all).expect("s1");
    let z1_buf = dev.device_buffer_from_slice(&z1_all).expect("z1");
    let w2_q_buf = dev.device_buffer_from_slice(&w2_q_all).expect("w2_q");
    let s2_buf = dev.device_buffer_from_slice(&s2_all).expect("s2");
    let z2_buf = dev.device_buffer_from_slice(&z2_all).expect("z2");
    let w1m_buf = dev
        .device_buffer_from_slice(&w1_marlin_3d.w_marlin)
        .expect("w1m");
    let sb1m_buf = dev
        .device_buffer_from_slice(&w1_marlin_3d.sb_marlin)
        .expect("sb1m");
    let w2m_buf = dev
        .device_buffer_from_slice(&w2_marlin_3d.w_marlin)
        .expect("w2m");
    let sb2m_buf = dev
        .device_buffer_from_slice(&w2_marlin_3d.sb_marlin)
        .expect("sb2m");

    // Specifically includes `T = 6` (pairs = 12), which caught the Metal NAX tile-bound bug!
    for &t in &[1usize, 2, 6, 16, 32] {
        let pairs = t * top_k;
        let x_f = rng.vec(t * d, 0.35);
        let x_bf16: Vec<bf16> = x_f.iter().map(|&v| bf16::from_f32(v)).collect();
        let mut topk_idx = Vec::with_capacity(pairs);
        let mut topk_w = Vec::with_capacity(pairs);
        for tok in 0..t {
            // Skewed routing so some experts receive multiple tokens (exercising NAX + SIMT +
            // Marlin CSR tiles) while others receive 1 or 0 tokens.
            let e0 = ((tok / 2) % num_experts) as u32;
            let e1 = ((tok / 2 + 1) % num_experts) as u32;
            topk_idx.push(e0);
            topk_idx.push(e1);
            topk_w.push(0.65);
            topk_w.push(0.35);
        }

        let x_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&x_f))
            .expect("x");
        let idx_buf = dev
            .device_buffer_from_slice(&u32_bytes(&topk_idx))
            .expect("idx");
        let w_buf = dev
            .device_buffer_from_slice(&f32_bytes(&topk_w))
            .expect("w");
        let inter_buf = dev
            .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
            .expect("inter");
        // Grouped tile scratch: `(tiles_buf, tile_count_buf, partial_out_f32)`.
        let tiles_buf = dev
            .alloc_zeroed_buffer(
                pairs.max(1) * tensa_ops::NVFP_MOE_TILE_BYTES,
                Placement::Device,
            )
            .expect("tiles_buf");
        let tile_count_buf = dev
            .alloc_zeroed_buffer(16, Placement::Device)
            .expect("tile_count_buf");
        let partial_out_buf = dev
            .alloc_zeroed_buffer(pairs.max(1) * d * 4, Placement::Device)
            .expect("partial_out_buf");

        let p = Relu2MoeParams {
            num_tokens: t as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            num_experts: num_experts as u32,
            top_k: top_k as u32,
            group_size: gs,
            pad0: 0,
            outer_denom: 0.0,
        };

        // 1. BF16 grouped forward (atomic Down on CUDA, grouped on Metal)
        let out_bf16 = alloc_sentinel_f32(dev.as_ref(), t * d, 42.25);
        let mut enc = dev.begin_batch().expect("bf16 moe batch");
        moe.bf16_moe_forward_grouped_f32(
            &mut enc,
            x_buf.view(),
            w1_bf16_buf.view(),
            w2_bf16_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            inter_buf.view(),
            out_bf16.view(),
            Some((
                tiles_buf.view(),
                tile_count_buf.view(),
                partial_out_buf.view(),
            )),
            p,
        )
        .expect("bf16 moe");
        enc.commit_and_wait().expect("wait bf16 moe");
        let got_bf16 = read_f32::<TestBackend>(&out_bf16);
        let ref_bf16 = cpu_relu2_moe_f32(
            &x_bf16,
            &w1_bf16_ref,
            &w2_bf16_ref,
            &topk_idx,
            &topk_w,
            t,
            top_k,
            d,
            inter,
        );
        let diff_bf16 = max_abs_diff(&got_bf16, &ref_bf16);
        let cos_bf16 = cosine(&got_bf16, &ref_bf16);
        assert!(
            diff_bf16 < 3e-2 && cos_bf16 > 0.999,
            "BF16 grouped MoE parity failure T={t}: max_abs_diff={diff_bf16} cos={cos_bf16}"
        );

        // 2. MLX-4bit grouped forward (atomic Down + zero-I2F on CUDA; fixed tile bound on Metal)
        let out_mlx4 = alloc_sentinel_f32(dev.as_ref(), t * d, -42.25);
        let mut enc = dev.begin_batch().expect("mlx4 moe batch");
        moe.mlx_moe_relu2_forward_f32(
            &mut enc,
            4,
            x_buf.view(),
            w1_q_buf.view(),
            s1_buf.view(),
            z1_buf.view(),
            w2_q_buf.view(),
            s2_buf.view(),
            z2_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            inter_buf.view(),
            out_mlx4.view(),
            Some((
                tiles_buf.view(),
                tile_count_buf.view(),
                partial_out_buf.view(),
            )),
            p,
        )
        .expect("mlx4 moe");
        enc.commit_and_wait().expect("wait mlx4 moe");
        let got_mlx4 = read_f32::<TestBackend>(&out_mlx4);
        let ref_mlx4 = cpu_relu2_moe_f32(
            &x_bf16,
            &w1_mlx_ref,
            &w2_mlx_ref,
            &topk_idx,
            &topk_w,
            t,
            top_k,
            d,
            inter,
        );
        let diff_mlx4 = max_abs_diff(&got_mlx4, &ref_mlx4);
        let cos_mlx4 = cosine(&got_mlx4, &ref_mlx4);
        assert!(
            diff_mlx4 < 5e-2 && cos_mlx4 > 0.998,
            "MLX4 grouped MoE parity failure T={t}: max_abs_diff={diff_mlx4} cos={cos_mlx4}"
        );

        // 3. Marlin Q4 stacked-expert forward on CUDA SM80+
        #[cfg(feature = "cuda")]
        if moe.supports_mlx_marlin_moe() {
            let out_marlin = alloc_sentinel_f32(dev.as_ref(), t * d, 88.5);
            let mut enc = dev.begin_batch().expect("marlin moe batch");
            moe.mlx_moe_marlin_forward_f32(
                &mut enc,
                x_buf.view(),
                w1m_buf.view(),
                sb1m_buf.view(),
                w2m_buf.view(),
                sb2m_buf.view(),
                idx_buf.view(),
                w_buf.view(),
                inter_buf.view(),
                out_marlin.view(),
                Some((
                    tiles_buf.view(),
                    tile_count_buf.view(),
                    partial_out_buf.view(),
                )),
                p,
            )
            .expect("marlin moe");
            enc.commit_and_wait().expect("wait marlin moe");
            let got_marlin = read_f32::<TestBackend>(&out_marlin);
            let diff_m = max_abs_diff(&got_marlin, &ref_mlx4);
            let cos_m = cosine(&got_marlin, &ref_mlx4);
            assert!(
                diff_m < 5e-2 && cos_m > 0.998,
                "Marlin Q4 MoE parity failure T={t}: max_abs_diff={diff_m} cos={cos_m}"
            );
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (&w1m_buf, &sb1m_buf, &w2m_buf, &sb2m_buf);
    }
}
