//! Micro-benchmark and per-operator profiler for Wan 2.2 FP8 DiT, SDPA, LoRA merge, and 3D VAE
//! kernels (`clade:DES-460`).
//!
//! Runs on both Apple Silicon Metal and NVIDIA CUDA (`--features cuda`) using synthetic weights
//! of exact `Wan2.2-I2V-A14B` dimensions (`dim=5120, ffn_dim=13824, heads=40, head_dim=128`).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::unwrap_used
)]

use std::{sync::Arc, time::Instant};

use tensa_core::{Backend, quantize_f32_to_f8e4m3_per_tensor};
use tensa_wan::{
    core::{
        ActiveBackend, WanDitConfig, WanGpu, WanIm2Col3dParams, WanLinear, build_wan_rope_3d_tables,
    },
    dit::{WanDitBlock, WanDitScratch},
};

fn bench_op<F: FnMut()>(name: &str, warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("  {name:<48} {ms:9.3} ms");
    ms
}

fn alloc_fp8_linear(gpu: &WanGpu, n: usize, k: usize) -> WanLinear {
    // Allocate directly on GPU without CPU quantization of 70M floats so setup stays fast.
    let w = gpu.alloc_buffer(n * k).expect("alloc fp8 weight");
    let s = gpu.buffer_from_slice(&[0.01_f32]).expect("alloc scale");
    let b = gpu.alloc_buffer(n * 2).expect("alloc bias");
    WanLinear::Fp8 {
        weight: w,
        scales: s,
        per_channel: false,
        bias: Some(b),
        out_features: n,
        in_features: k,
    }
}

fn main() {
    let backend = Arc::new(ActiveBackend::open().expect("open GPU backend"));
    let gpu = WanGpu::from_shared(backend).expect("WanGpu::from_shared");
    println!(
        "=== Wan 2.2 FP8 Micro-Benchmark | device={} | native_fp8_tc={} ===",
        gpu.device_name(),
        gpu.has_native_fp8_tensor_cores()
    );

    let cfg = WanDitConfig::i2v_a14b();
    let d = cfg.dim; // 5120
    let ffn_d = cfg.ffn_dim; // 13824
    let heads = cfg.num_heads; // 40
    let head_dim = cfg.head_dim; // 128
    let text_len = 512usize;
    let scale = (head_dim as f32).sqrt().recip();

    // Representative Wan 2.2 A14B sequence lengths:
    // - 3600 = 5 * 24 * 30 (480x384 or 21f 768x480)
    // - 8064 = 21 * 16 * 24 (81f 768x512 = 4s @ 20-24fps)
    let seq_lens: Vec<usize> = std::env::var("WAN_BENCH_SEQS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![1560, 4096, 8064]);

    let w_dd = alloc_fp8_linear(&gpu, d, d);
    #[cfg(feature = "cuda")]
    let w_df = alloc_fp8_linear(&gpu, ffn_d, d);
    #[cfg(feature = "cuda")]
    let w_fd = alloc_fp8_linear(&gpu, d, ffn_d);

    let block = WanDitBlock {
        modulation: vec![0.0_f32; 6 * d],
        self_q: alloc_fp8_linear(&gpu, d, d),
        self_k: alloc_fp8_linear(&gpu, d, d),
        self_v: alloc_fp8_linear(&gpu, d, d),
        self_o: alloc_fp8_linear(&gpu, d, d),
        self_norm_q: gpu.alloc_buffer(d * 2).unwrap(),
        self_norm_k: gpu.alloc_buffer(d * 2).unwrap(),
        norm3_weight: gpu.alloc_buffer(d * 2).unwrap(),
        norm3_bias: gpu.alloc_buffer(d * 2).unwrap(),
        cross_q: alloc_fp8_linear(&gpu, d, d),
        cross_k: alloc_fp8_linear(&gpu, d, d),
        cross_v: alloc_fp8_linear(&gpu, d, d),
        cross_o: alloc_fp8_linear(&gpu, d, d),
        cross_norm_q: gpu.alloc_buffer(d * 2).unwrap(),
        cross_norm_k: gpu.alloc_buffer(d * 2).unwrap(),
        ffn_0: alloc_fp8_linear(&gpu, ffn_d, d),
        ffn_2: alloc_fp8_linear(&gpu, d, ffn_d),
    };

    for &seq_len in &seq_lens {
        println!(
            "\n--- A14B DiT Profile: seq_len={seq_len}, dim={d}, ffn_dim={ffn_d}, \
             heads={heads}x{head_dim} ---"
        );
        let scratch = WanDitScratch::alloc(&gpu, &cfg, seq_len, text_len).expect("scratch");
        let x_buf = gpu.alloc_buffer(seq_len * d * 2).unwrap();
        let ctx_buf = gpu.alloc_buffer(text_len * d * 2).unwrap();
        let mod_buf = gpu.alloc_buffer(6 * d * 4).unwrap();
        let (cos_tbl, sin_tbl) =
            build_wan_rope_3d_tables(1, 1, seq_len, head_dim, cfg.rope_theta).unwrap();
        let cos_buf = gpu.buffer_from_slice(&cos_tbl).unwrap();
        let sin_buf = gpu.buffer_from_slice(&sin_tbl).unwrap();
        let e0 = vec![0.0_f32; 6 * d];

        // 1. Dynamic FP8 quant (CUDA only)
        #[cfg(feature = "cuda")]
        {
            bench_op(&format!("quant_fp8_dyn [{seq_len}x{d}]"), 2, 10, || {
                let b = gpu.begin_batch().unwrap();
                gpu.ops()
                    .bf16_quant_to_fp8_dynamic(
                        &b,
                        scratch.norm.as_slice(),
                        scratch.x_scale.as_slice(),
                        scratch.x_fp8.as_slice(),
                        seq_len * d,
                    )
                    .unwrap();
                b.commit_and_wait().unwrap();
            });
            bench_op(&format!("quant_fp8_dyn [{seq_len}x{ffn_d}]"), 2, 10, || {
                let b = gpu.begin_batch().unwrap();
                gpu.ops()
                    .bf16_quant_to_fp8_dynamic(
                        &b,
                        scratch.ffn.as_slice(),
                        scratch.x_scale.as_slice(),
                        scratch.x_fp8.as_slice(),
                        seq_len * ffn_d,
                    )
                    .unwrap();
                b.commit_and_wait().unwrap();
            });
            bench_op(
                &format!("fp8_gemm_fast [{seq_len}x{d}->{d}]"),
                2,
                10,
                || {
                    w_dd.forward_fast_fp8_stream(
                        &gpu,
                        &scratch.norm,
                        &scratch.q,
                        &scratch.x_fp8,
                        &scratch.x_scale,
                        seq_len,
                    )
                    .unwrap();
                    let b = gpu.begin_batch().unwrap();
                    b.commit_and_wait().unwrap();
                },
            );
            bench_op(
                &format!("fp8_gemm_fast [{seq_len}x{d}->{ffn_d}]"),
                2,
                10,
                || {
                    w_df.forward_fast_fp8_stream(
                        &gpu,
                        &scratch.norm,
                        &scratch.ffn,
                        &scratch.x_fp8,
                        &scratch.x_scale,
                        seq_len,
                    )
                    .unwrap();
                    let b = gpu.begin_batch().unwrap();
                    b.commit_and_wait().unwrap();
                },
            );
            bench_op(
                &format!("fp8_gemm_fast [{seq_len}x{ffn_d}->{d}]"),
                2,
                10,
                || {
                    w_fd.forward_fast_fp8_stream(
                        &gpu,
                        &scratch.ffn,
                        &scratch.proj,
                        &scratch.x_fp8,
                        &scratch.x_scale,
                        seq_len,
                    )
                    .unwrap();
                    let b = gpu.begin_batch().unwrap();
                    b.commit_and_wait().unwrap();
                },
            );
        }

        // 2. Fallback NVRTC/Metal FP8 GEMM
        bench_op(
            &format!("fp8_gemm_fallback [{seq_len}x{d}->{d}]"),
            1,
            5,
            || {
                let b = gpu.begin_batch().unwrap();
                w_dd.forward(
                    &gpu,
                    &b,
                    scratch.norm.as_slice(),
                    scratch.q.as_slice(),
                    seq_len,
                )
                .unwrap();
                b.commit_and_wait().unwrap();
            },
        );

        // 3. Self-Attention SDPA
        bench_op(
            &format!("wan_sdpa self [{seq_len}x{seq_len}, 40x128]"),
            1,
            5,
            || {
                let b = gpu.begin_batch().unwrap();
                gpu.sdpa_bf16(
                    &b,
                    scratch.q.as_slice(),
                    scratch.k.as_slice(),
                    scratch.v.as_slice(),
                    None,
                    None,
                    scratch.attn.as_slice(),
                    seq_len,
                    seq_len,
                    heads,
                    head_dim,
                    scale,
                )
                .unwrap();
                b.commit_and_wait().unwrap();
            },
        );

        // 4. Cross-Attention SDPA
        bench_op(
            &format!("wan_sdpa cross [{seq_len}x{text_len}, 40x128]"),
            2,
            10,
            || {
                let b = gpu.begin_batch().unwrap();
                gpu.sdpa_bf16(
                    &b,
                    scratch.q.as_slice(),
                    scratch.ctx_k.as_slice(),
                    scratch.ctx_v.as_slice(),
                    None,
                    None,
                    scratch.attn.as_slice(),
                    seq_len,
                    text_len,
                    heads,
                    head_dim,
                    scale,
                )
                .unwrap();
                b.commit_and_wait().unwrap();
            },
        );

        // 5. Elementwise & norms
        bench_op(&format!("adaln_modulate [{seq_len}x{d}]"), 2, 10, || {
            let b = gpu.begin_batch().unwrap();
            gpu.adaln_modulate_bf16(
                &b,
                x_buf.as_slice(),
                mod_buf.subslice(0, d * 4).unwrap(),
                mod_buf.subslice(d * 4, d * 4).unwrap(),
                scratch.norm.as_slice(),
                seq_len,
                d,
                cfg.eps,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        });
        bench_op(&format!("rmsnorm [{seq_len}x{d}]"), 2, 10, || {
            let b = gpu.begin_batch().unwrap();
            gpu.rmsnorm_bf16(
                &b,
                scratch.q.as_slice(),
                &block.self_norm_q,
                scratch.q.as_slice(),
                seq_len,
                d,
                cfg.eps,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        });
        bench_op(&format!("rope_3d [{seq_len}x40x128]"), 2, 10, || {
            let b = gpu.begin_batch().unwrap();
            gpu.rope_3d_bf16(
                &b,
                scratch.q.as_slice(),
                &cos_buf,
                &sin_buf,
                seq_len,
                heads,
                head_dim,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        });
        bench_op(&format!("gelu_tanh [{seq_len}x{ffn_d}]"), 2, 10, || {
            let b = gpu.begin_batch().unwrap();
            gpu.gelu_tanh_bf16(
                &b,
                scratch.ffn.as_slice(),
                scratch.ffn.as_slice(),
                seq_len * ffn_d,
            )
            .unwrap();
            b.commit_and_wait().unwrap();
        });

        // 6. Full single DiT block
        let blk_ms = bench_op(
            &format!("FULL WanDitBlock (1L) seq={seq_len}"),
            1,
            5,
            || {
                block
                    .forward_in_place(
                        &gpu, &cfg, &x_buf, &ctx_buf, &cos_buf, &sin_buf, &e0, None, 0, seq_len,
                        text_len, &scratch,
                    )
                    .unwrap();
            },
        );
        println!(
            "  => Projected 40L DiT step: {:.2} s | 4-step: {:.2} s | 8-step: {:.2} s",
            blk_ms * 40.0 / 1000.0,
            blk_ms * 40.0 * 4.0 / 1000.0,
            blk_ms * 40.0 * 8.0 / 1000.0,
        );
    }

    // 7. 3D VAE key ops (768x512 latent chunk)
    println!("\n--- 3D VAE Profile ---");
    {
        let (t_in, h_in, w_in, c_in, c_out) = (2usize, 128usize, 192usize, 192usize, 192usize);
        let x = gpu.alloc_buffer(t_in * h_in * w_in * c_in * 2).unwrap();
        let k_total = 27 * c_in;
        let strip_rows = 16 * w_in;
        let cols = gpu.alloc_buffer(strip_rows * k_total * 2).unwrap();
        let w = gpu.alloc_buffer(c_out * k_total * 2).unwrap();
        let bias = gpu.alloc_buffer(c_out * 2).unwrap();
        let out = gpu.alloc_buffer(strip_rows * c_out * 2).unwrap();
        let params = WanIm2Col3dParams {
            c_in: c_in as u32,
            t_in: t_in as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_in as u32,
            w_out: w_in as u32,
            t_out_start: 0,
            h_out_start: 0,
            strip_rows: strip_rows as u32,
            kt: 3,
            kh: 3,
            kw: 3,
            st: 1,
            sh: 1,
            sw: 1,
            pad_t_left: 2,
            pad_h_top: 1,
            pad_w_left: 1,
            cache_t: 0,
        };
        bench_op("vae_im2col_3d [16x192 rows, 192ch 3x3x3]", 2, 10, || {
            let b = gpu.begin_batch().unwrap();
            gpu.im2col_3d_bf16(&b, x.as_slice(), None, cols.as_slice(), params)
                .unwrap();
            b.commit_and_wait().unwrap();
        });
        bench_op("vae_gemm_bf16 [3072x5184->192]", 2, 10, || {
            let b = gpu.begin_batch().unwrap();
            gpu.ops()
                .linear_bf16(
                    &b,
                    cols.as_slice(),
                    &w,
                    Some(&bias),
                    out.as_slice(),
                    strip_rows,
                    k_total,
                    c_out,
                    true,
                )
                .unwrap();
            b.commit_and_wait().unwrap();
        });
        let hw = 64 * 96;
        let c_mid = 384usize;
        let qkv = gpu.alloc_buffer(hw * 3 * c_mid * 2).unwrap();
        let attn_out = gpu.alloc_buffer(hw * c_mid * 2).unwrap();
        bench_op("vae_attn_bf16 [hw=6144, c=384]", 1, 5, || {
            let b = gpu.begin_batch().unwrap();
            gpu.vae_attn_bf16(&b, qkv.as_slice(), attn_out.as_slice(), hw, c_mid)
                .unwrap();
            b.commit_and_wait().unwrap();
        });
    }

    // 8. CPU LoRA merge micro-benchmark (1 matrix 5120x5120, rank=64)
    println!("\n--- LoRA FP8 Merge Profile (single 5120x5120, rank=64) ---");
    {
        let (out_d, in_d, rank) = (5120usize, 5120usize, 64usize);
        let (base_fp8, base_scale) =
            quantize_f32_to_f8e4m3_per_tensor(&vec![0.1_f32; out_d * in_d]);
        let mut dir_t = tempfile::tempdir().unwrap();
        let lora_path = dir_t.path().join("mini_lora.safetensors");
        let down = vec![0.01_f32; rank * in_d];
        let up = vec![0.01_f32; out_d * rank];
        let down_bytes: Vec<u8> = down.iter().flat_map(|v| v.to_le_bytes()).collect();
        let up_bytes: Vec<u8> = up.iter().flat_map(|v| v.to_le_bytes()).collect();
        let alpha_bytes = (rank as f32).to_le_bytes().to_vec();
        let views = vec![
            (
                "blocks.0.self_attn.q.lora_down.weight",
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    vec![rank, in_d],
                    &down_bytes,
                )
                .unwrap(),
            ),
            (
                "blocks.0.self_attn.q.lora_up.weight",
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    vec![out_d, rank],
                    &up_bytes,
                )
                .unwrap(),
            ),
            (
                "blocks.0.self_attn.q.alpha",
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![], &alpha_bytes)
                    .unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, None, &lora_path).unwrap();
        let lora = tensa_wan::core::WanLoraSet::load(&lora_path, 1.0).unwrap();
        let ms = bench_op("lora.merge_into_fp8 CPU [5120x5120, r=64]", 0, 1, || {
            let _ = lora
                .merge_into_fp8("blocks.0.self_attn.q", &base_fp8, base_scale, out_d, in_d)
                .unwrap();
        });
        println!(
            "  => CPU Projected 14B expert (40L x ~540 eq): {:.1} s per expert",
            ms * 540.0 / 1000.0
        );
        #[cfg(feature = "cuda")]
        {
            let mut lora_scratch = tensa_wan::core::LoraMergeScratch::default();
            let gpu_ms = bench_op(
                "lora.merge_into_fp8 GPU+async [5120x5120, r=64]",
                1,
                5,
                || {
                    let _ = gpu
                        .merge_lora_into_fp8_gpu_with_scratch(
                            &base_fp8,
                            base_scale,
                            &lora,
                            "blocks.0.self_attn.q",
                            out_d,
                            in_d,
                            &mut lora_scratch,
                            false,
                        )
                        .unwrap();
                    lora_scratch.finish(&gpu).unwrap();
                },
            );
            println!(
                "  => GPU+async Projected 14B expert (40L x ~540 eq): {:.2} s per expert",
                gpu_ms * 540.0 / 1000.0
            );
        }
        let _ = &mut dir_t;
    }
}
