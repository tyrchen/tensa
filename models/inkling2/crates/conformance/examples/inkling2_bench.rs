//! Full-dimension Apple Silicon Metal 4 / CUDA benchmark suite for `tensa-inkling2`
//! (`clade:PLAN-121` Phase 5.2, `clade:DES-525` §5.2).
//!
//! Run in release mode:
//! `cargo run --release -p inkling2-conformance --example inkling2_bench`
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::print_stdout,
    clippy::print_stderr
)]

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!(
        "inkling2_bench currently targets macOS Apple Silicon Metal 4; Linux CUDA hosts should \
         run the workspace CUDA benchmark suite"
    );
}

#[cfg(target_os = "macos")]
fn main() {
    use std::{sync::Arc, time::Instant};

    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_inkling2::{
        InkRelBiasFaParams, Inkling2Backend, Inkling2TextConfig, KV_PAGE_SIZE, KvPrecision,
        LoopedSchedule, MAX_FA_SPLITS, RequantConfig, choose_decode_splits,
        estimate_cache_memory_bytes, estimate_requantized_weight_bytes,
    };
    use tensa_metal::MetalContext;
    use tensa_ops::{BlockHadamardParams, NvfpMoeParams, Q2EoraMoeParams};

    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
    let (nvfp_ops, _kv_rot_ops, lowbit_ops, _kernels, fa_kernels) =
        dev.load_inkling2_ops().expect("load_inkling2_ops");

    // Full Inkling-2-Mini production geometry (clade:RES-289 §5)
    let tc: Inkling2TextConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "unpadded_vocab_size": 200058,
        "model_max_length": 1048576,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "intermediate_size": 1152,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": false
        }
    }))
    .expect("full Inkling-2-Mini text_config");
    let sched = LoopedSchedule::from_config(&tc).expect("schedule");

    println!("=== Tensa Inkling-2-Mini Full-Dimension Metal 4 Benchmark ===");
    println!("Device caps: {:?}", dev.caps());

    // 1. Memory Budget Breakdown (32K / 131K)
    println!("\n--- 1. Memory Budgets (Inkling-2-Mini 24p/48l, D=2304, E=128, top_k=8) ---");
    for ctx in [32_768usize, 131_072] {
        let kv_bf16 = estimate_cache_memory_bytes(&tc, &sched, ctx, KvPrecision::Bf16) as f64 / GIB;
        let kv_q4 = estimate_cache_memory_bytes(&tc, &sched, ctx, KvPrecision::RotQ4) as f64 / GIB;
        println!(
            "Context {:>6}: BF16 KV+SConv = {:.2} GiB | RotQ4 KV+SConv = {:.2} GiB ({:.2}x \
             smaller)",
            ctx,
            kv_bf16,
            kv_q4,
            kv_bf16 / kv_q4
        );
    }
    for (name, rcfg) in [
        ("q2_compact (gs=128, r=0)", RequantConfig::q2_compact()),
        ("q2_eora32  (gs=64, r=32)", RequantConfig::q2_eora32()),
        ("tern_eora32(gs=64, r=32)", RequantConfig::ternary_eora32()),
    ] {
        let est = estimate_requantized_weight_bytes(&tc, &rcfg);
        println!(
            "Weights {name}: experts = {:.2} GiB, dense = {:.2} GiB, total = {:.2} GiB",
            est.expert_bytes as f64 / GIB,
            est.non_expert_bytes as f64 / GIB,
            est.total_bytes as f64 / GIB,
        );
    }

    // 2. Sparse MoE Benchmarks (1 layer at full E=128, top_k=8, D=2304, I=1152)
    println!("\n--- 2. Sparse MoE Kernels (1 layer, E=128, top_k=8, D=2304, I=1152) ---");
    let d = tc.hidden_size;
    let inter = tc.intermediate_size;
    let e = tc.n_routed_experts;
    let tk = tc.num_experts_per_tok;

    // NVFP4 layer buffers (~1.16 GiB for 1 full 128-expert layer)
    let nv_w13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * (d / 2), Placement::Device)
        .expect("nv_w13");
    let nv_ws13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * (d / 16), Placement::Device)
        .expect("nv_ws13");
    let nv_w2 = dev
        .alloc_zeroed_buffer(e * d * (inter / 2), Placement::Device)
        .expect("nv_w2");
    let nv_ws2 = dev
        .alloc_zeroed_buffer(e * d * (inter / 16), Placement::Device)
        .expect("nv_ws2");
    let nv_amax = dev
        .device_buffer_from_slice(&vec![1.0_f32; e])
        .expect("amax");

    // MXFP8 layer buffers
    let mx_w13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * d, Placement::Device)
        .expect("mx_w13");
    let mx_ws13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * (d / 32), Placement::Device)
        .expect("mx_ws13");
    let mx_w2 = dev
        .alloc_zeroed_buffer(e * d * inter, Placement::Device)
        .expect("mx_w2");
    let mx_ws2 = dev
        .alloc_zeroed_buffer(e * d * (inter / 32), Placement::Device)
        .expect("mx_ws2");

    // Q2 Compact (gs=128, r=0) & Q2+EoRA32 (gs=64, r=32) buffers
    let q2_w13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * (d / 4), Placement::Device)
        .expect("q2_w13");
    let q2_s13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * (d / 64) * 2, Placement::Device)
        .expect("q2_s13");
    let q2_z13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * (d / 64) * 2, Placement::Device)
        .expect("q2_z13");
    let q2_w2 = dev
        .alloc_zeroed_buffer(e * d * (inter / 4), Placement::Device)
        .expect("q2_w2");
    let q2_s2 = dev
        .alloc_zeroed_buffer(e * d * (inter / 64) * 2, Placement::Device)
        .expect("q2_s2");
    let q2_z2 = dev
        .alloc_zeroed_buffer(e * d * (inter / 64) * 2, Placement::Device)
        .expect("q2_z2");
    let eora_r = 32usize;
    let eora_a13 = dev
        .alloc_zeroed_buffer(e * eora_r * d * 2, Placement::Device)
        .expect("ea13");
    let eora_b13 = dev
        .alloc_zeroed_buffer(e * 2 * inter * eora_r * 2, Placement::Device)
        .expect("eb13");
    let eora_a2 = dev
        .alloc_zeroed_buffer(e * eora_r * inter * 2, Placement::Device)
        .expect("ea2");
    let eora_b2 = dev
        .alloc_zeroed_buffer(e * d * eora_r * 2, Placement::Device)
        .expect("eb2");

    for t in [1usize, 8, 64] {
        let x_bf16 = dev
            .alloc_zeroed_buffer(t * d * 2, Placement::Device)
            .expect("x");
        let x_rot = dev
            .alloc_zeroed_buffer(t * d * 2, Placement::Device)
            .expect("xr");
        let inter_bf16 = dev
            .alloc_zeroed_buffer(t * tk * inter * 2, Placement::Device)
            .expect("inter");
        let out_f32 = dev
            .alloc_zeroed_buffer(t * d * 4, Placement::Device)
            .expect("out");
        let eora_tmp = dev
            .alloc_zeroed_buffer(t * tk * eora_r * 4, Placement::Device)
            .expect("etmp");
        let idx_vec: Vec<u32> = (0..t * tk).map(|i| ((i * 13) % e) as u32).collect();
        let w_vec = vec![1.0_f32 / (tk as f32); t * tk];
        let topk_idx = dev.device_buffer_from_slice(&idx_vec).expect("idx");
        let topk_w = dev.device_buffer_from_slice(&w_vec).expect("w");

        let iters = if t == 1 { 40 } else { 15 };
        let nv_p = NvfpMoeParams {
            num_tokens: t as u32,
            top_k: tk as u32,
            hidden_dim: d as u32,
            inter_dim: inter as u32,
            gate_softcap: 4.0,
            up_softcap: 25.0,
            outer_denom: 1.0,
            num_experts: e as u32,
        };

        // NVFP4 active bytes per token-layer (8 experts * 3*D*I * 0.5625 B)
        let nv_active_mb = (tk * 3 * d * inter) as f64 * 0.5625 / 1e6;
        let mx_active_mb = (tk * 3 * d * inter) as f64 * 1.03125 / 1e6;
        let q2c_active_mb = (tk * 3 * d * inter) as f64 * 0.28125 / 1e6;

        // Warmup + measure NVFP4
        let run_nvfp4 = || {
            let mut b = dev.begin_batch().expect("b");
            nvfp_ops
                .nvfp4_moe_gate_up_situ_bf16(
                    &mut b,
                    x_bf16.view(),
                    nv_w13.view(),
                    nv_ws13.view(),
                    nv_amax.view(),
                    topk_idx.view(),
                    inter_bf16.view(),
                    nv_p,
                )
                .expect("nv13");
            nvfp_ops
                .nvfp4_moe_down_combine_f32(
                    &mut b,
                    inter_bf16.view(),
                    nv_w2.view(),
                    nv_ws2.view(),
                    nv_amax.view(),
                    topk_idx.view(),
                    topk_w.view(),
                    out_f32.view(),
                    nv_p,
                )
                .expect("nv2");
            b.commit_and_wait().expect("w");
        };
        for _ in 0..5 {
            run_nvfp4();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_nvfp4();
        }
        let nv_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // Warmup + measure MXFP8
        let run_mxfp8 = || {
            let mut b = dev.begin_batch().expect("b");
            nvfp_ops
                .mxfp8_moe_gate_up_situ_bf16(
                    &mut b,
                    x_bf16.view(),
                    mx_w13.view(),
                    mx_ws13.view(),
                    topk_idx.view(),
                    inter_bf16.view(),
                    nv_p,
                )
                .expect("mx13");
            nvfp_ops
                .mxfp8_moe_down_combine_f32(
                    &mut b,
                    inter_bf16.view(),
                    mx_w2.view(),
                    mx_ws2.view(),
                    topk_idx.view(),
                    topk_w.view(),
                    out_f32.view(),
                    nv_p,
                )
                .expect("mx2");
            b.commit_and_wait().expect("w");
        };
        for _ in 0..5 {
            run_mxfp8();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_mxfp8();
        }
        let mx_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // Warmup + measure Q2 Compact (Had=64, gs=128, r=0)
        let run_q2_compact = || {
            let mut b = dev.begin_batch().expect("b");
            lowbit_ops
                .block_hadamard_ortho_rot_bf16(
                    &mut b,
                    x_bf16.view(),
                    x_rot.view(),
                    BlockHadamardParams {
                        num_rows: t as u32,
                        dim: d as u32,
                        block_size: 64,
                        sign_seed: 0x494E_4B32,
                        inverse: 0,
                        pad0: 0,
                        pad1: 0,
                        pad2: 0,
                    },
                )
                .expect("had1");
            lowbit_ops
                .moe_q2_eora_gate_up_bf16(
                    &mut b,
                    x_rot.view(),
                    topk_idx.view(),
                    q2_w13.view(),
                    q2_s13.view(),
                    q2_z13.view(),
                    None,
                    None,
                    None,
                    inter_bf16.view(),
                    Q2EoraMoeParams {
                        num_tokens: t as u32,
                        top_k: tk as u32,
                        num_experts: e as u32,
                        out_dim: inter as u32,
                        in_dim: d as u32,
                        group_size: 128,
                        eora_rank: 0,
                        mode: 0,
                        gate_softcap: 4.0,
                        up_softcap: 25.0,
                        pad0: 0,
                        pad1: 0,
                    },
                )
                .expect("q2_13");
            lowbit_ops
                .block_hadamard_ortho_rot_bf16(
                    &mut b,
                    inter_bf16.view(),
                    inter_bf16.view(),
                    BlockHadamardParams {
                        num_rows: (t * tk) as u32,
                        dim: inter as u32,
                        block_size: 64,
                        sign_seed: 0x494E_4B32,
                        inverse: 0,
                        pad0: 0,
                        pad1: 0,
                        pad2: 0,
                    },
                )
                .expect("had2");
            lowbit_ops
                .moe_q2_eora_down_f32(
                    &mut b,
                    inter_bf16.view(),
                    topk_idx.view(),
                    topk_w.view(),
                    q2_w2.view(),
                    q2_s2.view(),
                    q2_z2.view(),
                    None,
                    None,
                    None,
                    out_f32.view(),
                    Q2EoraMoeParams {
                        num_tokens: t as u32,
                        top_k: tk as u32,
                        num_experts: e as u32,
                        out_dim: d as u32,
                        in_dim: inter as u32,
                        group_size: 128,
                        eora_rank: 0,
                        mode: 1,
                        gate_softcap: 4.0,
                        up_softcap: 25.0,
                        pad0: 0,
                        pad1: 0,
                    },
                )
                .expect("q2_2");
            b.commit_and_wait().expect("w");
        };
        for _ in 0..5 {
            run_q2_compact();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_q2_compact();
        }
        let q2c_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // Warmup + measure Q2 + EoRA r=32 (Had=64, gs=64, r=32)
        let run_q2_eora = || {
            let mut b = dev.begin_batch().expect("b");
            lowbit_ops
                .block_hadamard_ortho_rot_bf16(
                    &mut b,
                    x_bf16.view(),
                    x_rot.view(),
                    BlockHadamardParams {
                        num_rows: t as u32,
                        dim: d as u32,
                        block_size: 64,
                        sign_seed: 0x494E_4B32,
                        inverse: 0,
                        pad0: 0,
                        pad1: 0,
                        pad2: 0,
                    },
                )
                .expect("had1");
            lowbit_ops
                .moe_q2_eora_gate_up_bf16(
                    &mut b,
                    x_rot.view(),
                    topk_idx.view(),
                    q2_w13.view(),
                    q2_s13.view(),
                    q2_z13.view(),
                    Some(eora_a13.view()),
                    Some(eora_b13.view()),
                    Some(eora_tmp.view()),
                    inter_bf16.view(),
                    Q2EoraMoeParams {
                        num_tokens: t as u32,
                        top_k: tk as u32,
                        num_experts: e as u32,
                        out_dim: inter as u32,
                        in_dim: d as u32,
                        group_size: 64,
                        eora_rank: eora_r as u32,
                        mode: 0,
                        gate_softcap: 4.0,
                        up_softcap: 25.0,
                        pad0: 0,
                        pad1: 0,
                    },
                )
                .expect("q2e_13");
            lowbit_ops
                .block_hadamard_ortho_rot_bf16(
                    &mut b,
                    inter_bf16.view(),
                    inter_bf16.view(),
                    BlockHadamardParams {
                        num_rows: (t * tk) as u32,
                        dim: inter as u32,
                        block_size: 64,
                        sign_seed: 0x494E_4B32,
                        inverse: 0,
                        pad0: 0,
                        pad1: 0,
                        pad2: 0,
                    },
                )
                .expect("had2");
            lowbit_ops
                .moe_q2_eora_down_f32(
                    &mut b,
                    inter_bf16.view(),
                    topk_idx.view(),
                    topk_w.view(),
                    q2_w2.view(),
                    q2_s2.view(),
                    q2_z2.view(),
                    Some(eora_a2.view()),
                    Some(eora_b2.view()),
                    Some(eora_tmp.view()),
                    out_f32.view(),
                    Q2EoraMoeParams {
                        num_tokens: t as u32,
                        top_k: tk as u32,
                        num_experts: e as u32,
                        out_dim: d as u32,
                        in_dim: inter as u32,
                        group_size: 64,
                        eora_rank: eora_r as u32,
                        mode: 1,
                        gate_softcap: 4.0,
                        up_softcap: 25.0,
                        pad0: 0,
                        pad1: 0,
                    },
                )
                .expect("q2e_2");
            b.commit_and_wait().expect("w");
        };
        for _ in 0..5 {
            run_q2_eora();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_q2_eora();
        }
        let q2e_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        if t == 1 {
            println!(
                "T={t:>2}: NVFP4={nv_us:>7.1} us ({:>5.1} GB/s) | MXFP8={mx_us:>7.1} us ({:>5.1} \
                 GB/s) | Q2-Compact={q2c_us:>7.1} us ({:>5.1} GB/s) | Q2-EoRA32={q2e_us:>7.1} us",
                nv_active_mb * 1e3 / nv_us,
                mx_active_mb * 1e3 / mx_us,
                q2c_active_mb * 1e3 / q2c_us,
            );
        } else {
            let tf = t as f64;
            println!(
                "T={t:>2}: NVFP4={nv_us:>7.1} us ({:>6.1} us/tok) | MXFP8={mx_us:>7.1} us \
                 ({:>6.1} us/tok) | Q2-Compact={q2c_us:>7.1} us ({:>6.1} us/tok) | \
                 Q2-EoRA32={q2e_us:>7.1} us ({:>6.1} us/tok)",
                nv_us / tf,
                mx_us / tf,
                q2c_us / tf,
                q2e_us / tf,
            );
        }
    }

    // Drop large MoE buffers before allocating 131K KV pool
    drop((
        nv_w13, nv_ws13, nv_w2, nv_ws2, mx_w13, mx_ws13, mx_w2, mx_ws2, q2_w13, q2_s13, q2_z13,
        q2_w2, q2_s2, q2_z2, eora_a13, eora_b13, eora_a2, eora_b2,
    ));

    // 3. Fused RelBias + 0-Sink FlashAttention Benchmarks (H=24, H_kv=8, D_h=128, d_rel=16,
    //    ext=1024)
    println!(
        "\n--- 3. Fused RelBias + 0-Sink FlashAttention (H=24, H_kv=8, D_h=128, ext=1024) ---"
    );
    let nh = tc.num_attention_heads;
    let nkv = tc.num_key_value_heads;
    let hd = tc.head_dim;
    let dr = tc.d_rel;
    let ext = tc.rel_extent;
    let max_kv = 131_072usize;
    let max_pages = max_kv / KV_PAGE_SIZE;
    let page_table_vec: Vec<u32> = (0..max_pages as u32).collect();
    let page_table = dev.device_buffer_from_slice(&page_table_vec).expect("pt");
    let rel_bank = dev
        .alloc_zeroed_buffer(ext * dr * 2, Placement::Device)
        .expect("rel");
    let q_dec = dev
        .alloc_zeroed_buffer(nh * hd * 2, Placement::Device)
        .expect("qd");
    let r_dec = dev
        .alloc_zeroed_buffer(nh * dr * 2, Placement::Device)
        .expect("rd");
    let sink_dec = dev
        .alloc_zeroed_buffer(nh * 4, Placement::Device)
        .expect("sd");
    let out_dec = dev
        .alloc_zeroed_buffer(nh * hd * 2, Placement::Device)
        .expect("od");
    let part_o = dev
        .alloc_zeroed_buffer(nh * MAX_FA_SPLITS * hd * 4, Placement::Device)
        .expect("po");
    let part_m = dev
        .alloc_zeroed_buffer(nh * MAX_FA_SPLITS * 4, Placement::Device)
        .expect("pm");
    let part_l = dev
        .alloc_zeroed_buffer(nh * MAX_FA_SPLITS * 4, Placement::Device)
        .expect("pl");

    // 1 Full-layer BF16 KV pool at 131K = 512 MiB
    let k_bf16_pool = dev
        .alloc_zeroed_buffer(max_kv * nkv * hd * 2, Placement::Device)
        .expect("k_bf16");
    let v_bf16_pool = dev
        .alloc_zeroed_buffer(max_kv * nkv * hd * 2, Placement::Device)
        .expect("v_bf16");
    // 1 Full-layer RotQ4 KV pool at 131K = ~160 MiB (group_size = 32, packed meta [scale, zero]
    // f16)
    let gs_q4 = 32usize;
    let k_q4_pool = dev
        .alloc_zeroed_buffer(max_kv * nkv * (hd / 2), Placement::Device)
        .expect("k_q4");
    let v_q4_pool = dev
        .alloc_zeroed_buffer(max_kv * nkv * (hd / 2), Placement::Device)
        .expect("v_q4");
    let k_q4_meta = dev
        .alloc_zeroed_buffer(max_kv * nkv * (hd / gs_q4) * 4, Placement::Device)
        .expect("km");
    let v_q4_meta = dev
        .alloc_zeroed_buffer(max_kv * nkv * (hd / gs_q4) * 4, Placement::Device)
        .expect("vm");

    let scale = 1.0_f32 / (hd as f32).sqrt();
    for kv_len in [1024usize, 8192, 32_768, 65_536, 131_072] {
        let is_swa = kv_len == 1024;
        let splits = choose_decode_splits(kv_len);
        let fa_p = InkRelBiasFaParams {
            q_len: 1,
            kv_len: kv_len as u32,
            q_offset: (kv_len - 1) as u32,
            n_heads: nh as u32,
            n_kv_heads: nkv as u32,
            head_dim: hd as u32,
            d_rel: dr as u32,
            rel_extent: ext as u32,
            swa_window: if is_swa { 1024 } else { 0 },
            kv_capacity: if is_swa { 1056 } else { max_kv as u32 },
            page_size: if is_swa { 0 } else { KV_PAGE_SIZE as u32 },
            num_pages: if is_swa { 0 } else { max_pages as u32 },
            num_splits: splits as u32,
            group_size: gs_q4 as u32,
            scale,
            pad: 0,
        };
        let iters = if kv_len >= 65_536 { 15 } else { 40 };

        let run_bf16 = || {
            let mut b = dev.begin_batch().expect("b");
            fa_kernels
                .relbias_fa_decode_bf16(
                    &mut b,
                    q_dec.view(),
                    k_bf16_pool.view(),
                    v_bf16_pool.view(),
                    (!is_swa).then(|| page_table.view()),
                    r_dec.view(),
                    rel_bank.view(),
                    sink_dec.view(),
                    part_o.view(),
                    part_m.view(),
                    part_l.view(),
                    out_dec.view(),
                    fa_p,
                )
                .expect("fa bf16");
            b.commit_and_wait().expect("w");
        };
        for _ in 0..5 {
            run_bf16();
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            run_bf16();
        }
        let bf16_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        if is_swa {
            println!(
                "SWA   kv=  1024 Decode (BF16 Ring):  {:>7.1} us / layer (40 SWA layers = {:>5.2} \
                 ms)",
                bf16_us,
                bf16_us * 40.0 / 1e3
            );
        } else {
            let run_q4 = || {
                let mut b = dev.begin_batch().expect("b");
                fa_kernels
                    .relbias_fa_q4_decode(
                        &mut b,
                        q_dec.view(),
                        k_q4_pool.view(),
                        k_q4_meta.view(),
                        v_q4_pool.view(),
                        v_q4_meta.view(),
                        Some(page_table.view()),
                        r_dec.view(),
                        rel_bank.view(),
                        sink_dec.view(),
                        part_o.view(),
                        part_m.view(),
                        part_l.view(),
                        out_dec.view(),
                        fa_p,
                    )
                    .expect("fa q4");
                b.commit_and_wait().expect("w");
            };
            for _ in 0..5 {
                run_q4();
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                run_q4();
            }
            let q4_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let bf16_bw = (kv_len * 2 * nkv * hd * 2) as f64 / 1e9 / (bf16_us / 1e6);
            let q4_bw =
                (kv_len * 2 * nkv * (hd / 2 + (hd / gs_q4) * 4)) as f64 / 1e9 / (q4_us / 1e6);
            println!(
                "Full  kv={kv_len:>6} Decode: BF16={bf16_us:>7.1} us ({bf16_bw:>5.1} GB/s, \
                 8L={:>5.2} ms) | RotQ4={q4_us:>7.1} us ({q4_bw:>5.1} GB/s, 8L={:>5.2} ms, {:.2}x \
                 faster)",
                bf16_us * 8.0 / 1e3,
                q4_us * 8.0 / 1e3,
                bf16_us / q4_us,
            );
        }
    }

    // 4. Prefill RelBias FA (q_len=512, kv_len=1024 & 32768)
    let q_len = 512usize;
    let q_pre = dev
        .alloc_zeroed_buffer(q_len * nh * hd * 2, Placement::Device)
        .expect("qp");
    let k_in_pre = dev
        .alloc_zeroed_buffer(q_len * nkv * hd * 2, Placement::Device)
        .expect("kip");
    let v_in_pre = dev
        .alloc_zeroed_buffer(q_len * nkv * hd * 2, Placement::Device)
        .expect("vip");
    let r_pre = dev
        .alloc_zeroed_buffer(q_len * nh * dr * 2, Placement::Device)
        .expect("rp");
    let s_pre = dev
        .alloc_zeroed_buffer(q_len * nh * 4, Placement::Device)
        .expect("sp");
    let o_pre = dev
        .alloc_zeroed_buffer(q_len * nh * hd * 2, Placement::Device)
        .expect("op");
    for kv_len in [1024usize, 32_768] {
        let is_swa = kv_len == 1024;
        let fa_p = InkRelBiasFaParams {
            q_len: q_len as u32,
            kv_len: kv_len as u32,
            q_offset: (kv_len - q_len) as u32,
            n_heads: nh as u32,
            n_kv_heads: nkv as u32,
            head_dim: hd as u32,
            d_rel: dr as u32,
            rel_extent: ext as u32,
            swa_window: if is_swa { 1024 } else { 0 },
            kv_capacity: if is_swa { 1056 } else { max_kv as u32 },
            page_size: if is_swa { 0 } else { KV_PAGE_SIZE as u32 },
            num_pages: if is_swa { 0 } else { max_pages as u32 },
            num_splits: 1,
            group_size: gs_q4 as u32,
            scale,
            pad: 0,
        };
        let run_pre = || {
            let mut b = dev.begin_batch().expect("b");
            fa_kernels
                .relbias_fa_prefill_bf16(
                    &mut b,
                    q_pre.view(),
                    k_bf16_pool.view(),
                    v_bf16_pool.view(),
                    k_in_pre.view(),
                    v_in_pre.view(),
                    (!is_swa).then(|| page_table.view()),
                    r_pre.view(),
                    rel_bank.view(),
                    s_pre.view(),
                    o_pre.view(),
                    fa_p,
                )
                .expect("pre");
            b.commit_and_wait().expect("w");
        };
        for _ in 0..3 {
            run_pre();
        }
        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            run_pre();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
        println!(
            "Prefill q=512 kv={kv_len:>5} ({}): {:>6.2} ms / layer",
            if is_swa { "SWA " } else { "Full" },
            ms
        );
    }
}
