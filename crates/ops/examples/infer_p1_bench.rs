//! Controlled GPU performance benchmark for Inference P1 optimizations:
//! 1. Unified Marlin Q4/Q8 (`linear_marlin_affine`) vs unrepacked affine
//!    (`linear_affine_quantized`) across `M in {1, 8, 16, 32, 64, 128}` on real Nemotron-H & Gemma
//!    4 projection shapes.
//! 2. Nemotron-H 30B-A3B ReLU^2 MoE (`d=2688, inter=1856, E=32, K=6`): BF16 grouped (atomic Down)
//!    vs MLX-4bit raw (zero-I2F + atomic Down) vs MLX-4bit Marlin Q4 (`mlx_moe_marlin_forward_f32`
//!    on CUDA SM80+) across `T in {1, 8, 16, 64}`.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[cfg(not(any(target_os = "macos", target_os = "ios", feature = "cuda")))]
fn main() {
    println!("infer_p1_bench requires macOS Metal or `--features cuda`");
}

#[cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
fn main() {
    gpu_bench::run();
}

#[cfg(any(target_os = "macos", target_os = "ios", feature = "cuda"))]
mod gpu_bench {
    use std::{sync::Arc, time::Instant};

    use half::bf16;
    use tensa_core::{
        Backend, CommandList, DeviceBuffer, Placement, QuantWeight, quantize_bf16_mlx_affine,
    };
    #[cfg(feature = "cuda")]
    use tensa_cuda::CudaContext as BenchBackend;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    use tensa_metal::MetalContext as BenchBackend;
    #[cfg(feature = "cuda")]
    use tensa_ops::cuda::SharedOpsLibrary;
    #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
    use tensa_ops::metal::SharedOpsLibrary;
    use tensa_ops::{
        Relu2MoeParams, SharedQuantOps, SharedRelu2MoeOps,
        quant_ops::{MarlinAffineWeight, repack_affine_marlin_3d},
    };

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        }
    }

    fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
        }
        out
    }

    #[cfg(feature = "cuda")]
    fn bf16_slice_to_bytes(xs: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn u32_bytes(xs: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn time_op<B: Backend>(
        dev: &B,
        warmup: usize,
        iters: usize,
        mut f: impl FnMut(&mut B::Batch),
    ) -> f64 {
        {
            let mut enc = dev.begin_batch().expect("w");
            for _ in 0..warmup {
                f(&mut enc);
            }
            enc.commit_and_wait().expect("wait");
        }
        let start = Instant::now();
        {
            let mut enc = dev.begin_batch().expect("b");
            for _ in 0..iters {
                f(&mut enc);
            }
            enc.commit_and_wait().expect("wait");
        }
        start.elapsed().as_secs_f64() * 1e6 / (iters as f64)
    }

    fn new_ctx() -> (Arc<BenchBackend>, &'static str) {
        #[cfg(feature = "cuda")]
        {
            (
                Arc::new(BenchBackend::with_ordinal(0).expect("cuda device 0")),
                "cuda",
            )
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(feature = "cuda")))]
        {
            (
                Arc::new(BenchBackend::new().expect("metal device")),
                "metal",
            )
        }
    }

    pub fn run() {
        let (dev, backend_name) = new_ctx();
        let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load ops lib");
        let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");
        let moe = SharedRelu2MoeOps::<BenchBackend>::from_library(lib.library()).expect("moe ops");
        let mut rng = Rng::new(0x1AFE_F101);

        // =========================================================================
        // 1. Marlin Q4/Q8 vs Legacy Affine across M in {1, 8, 16, 32, 64, 128}
        // =========================================================================
        let shapes = [
            ("nemotron_2688x2688", 2688usize, 2688usize),
            ("gemma4_4096x4096", 4096, 4096),
            ("gemma4_14336x4096", 14336, 4096),
        ];
        let m_values = [1usize, 8, 16, 32, 64, 128];

        for (tag, n, k) in shapes {
            let w_f32 = rng.vec(n * k, 0.2);
            let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let w_bf16_bytes = f32_to_bf16_bytes(&w_f32);

            for bits in [4u32, 8u32] {
                let gs = 64u32;
                let (w_q, w_s, w_z) =
                    quantize_bf16_mlx_affine(&w_bf16_bytes, n, k, bits, gs).expect("mlx quant");
                let affine_w = QuantWeight {
                    w_q: dev.device_buffer_from_slice(&w_q).expect("wq"),
                    scales: dev.device_buffer_from_slice(&w_s).expect("ws"),
                    biases: dev.device_buffer_from_slice(&w_z).expect("wz"),
                    out_dim: n as u32,
                    in_dim: k as u32,
                    bits,
                    group_size: gs,
                };
                let marlin_w =
                    MarlinAffineWeight::from_bf16_slice(dev.as_ref(), &w_bf16, n, k, bits, gs)
                        .expect("marlin repack");

                for &m in &m_values {
                    let x_buf = dev
                        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(m * k, 0.25)))
                        .expect("x");
                    let y_buf = dev
                        .alloc_zeroed_buffer(m * n * 2, Placement::Device)
                        .expect("y");
                    let warmup = 6usize;
                    let iters = 30usize;

                    {
                        let mut enc = dev.begin_batch().expect("w");
                        for _ in 0..warmup {
                            quant
                                .linear_affine_quantized(
                                    &mut enc,
                                    x_buf.view(),
                                    affine_w.as_view(),
                                    y_buf.view(),
                                    m as u32,
                                )
                                .expect("legacy");
                        }
                        enc.commit_and_wait().expect("wait");
                    }
                    let t0 = Instant::now();
                    {
                        let mut enc = dev.begin_batch().expect("b");
                        for _ in 0..iters {
                            quant
                                .linear_affine_quantized(
                                    &mut enc,
                                    x_buf.view(),
                                    affine_w.as_view(),
                                    y_buf.view(),
                                    m as u32,
                                )
                                .expect("legacy");
                        }
                        enc.commit_and_wait().expect("wait");
                    }
                    let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                    {
                        let mut enc = dev.begin_batch().expect("w");
                        for _ in 0..warmup {
                            quant
                                .linear_marlin_affine(
                                    &mut enc,
                                    x_buf.view(),
                                    marlin_w.as_view(),
                                    y_buf.view(),
                                    m as u32,
                                )
                                .expect("marlin");
                        }
                        enc.commit_and_wait().expect("wait");
                    }
                    let t1 = Instant::now();
                    {
                        let mut enc = dev.begin_batch().expect("b");
                        for _ in 0..iters {
                            quant
                                .linear_marlin_affine(
                                    &mut enc,
                                    x_buf.view(),
                                    marlin_w.as_view(),
                                    y_buf.view(),
                                    m as u32,
                                )
                                .expect("marlin");
                        }
                        enc.commit_and_wait().expect("wait");
                    }
                    let marlin_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                    let weight_bytes =
                        ((n * k * bits as usize) / 8 + (n * (k / gs as usize)) * 4) as f64;
                    let marlin_gbps = (weight_bytes / 1e9) / (marlin_us / 1e6);
                    println!(
                        "BENCH_MARLIN backend={backend_name} shape={tag} bits={bits} M={m} \
                         legacy_us={legacy_us:.2} marlin_us={marlin_us:.2} speedup={:.2}x \
                         marlin_gbps={marlin_gbps:.1}",
                        legacy_us / marlin_us.max(1e-9),
                    );
                }
            }
        }

        // =========================================================================
        // 2. Nemotron-H 30B-A3B ReLU^2 MoE: BF16 vs MLX4 Raw vs MLX4 Marlin
        // =========================================================================
        let d = 2688usize;
        let inter = 1856usize;
        let num_experts = 32usize;
        let top_k = 6usize;
        let gs = 64u32;

        let base_w1_b = f32_to_bf16_bytes(&rng.vec(inter * d, 0.15));
        let base_w2_b = f32_to_bf16_bytes(&rng.vec(d * inter, 0.15));
        let (base_q1, base_s1, base_z1) =
            quantize_bf16_mlx_affine(&base_w1_b, inter, d, 4, gs).expect("q1");
        let (base_q2, base_s2, base_z2) =
            quantize_bf16_mlx_affine(&base_w2_b, d, inter, 4, gs).expect("q2");

        let repeat_u8 = |slab: &[u8], count: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(slab.len() * count);
            for _ in 0..count {
                v.extend_from_slice(slab);
            }
            v
        };
        let repeat_bf16 = |slab: &[bf16], count: usize| -> Vec<bf16> {
            let mut v = Vec::with_capacity(slab.len() * count);
            for _ in 0..count {
                v.extend_from_slice(slab);
            }
            v
        };

        let w1_bf16 = dev
            .device_buffer_from_slice(&repeat_u8(&base_w1_b, num_experts))
            .expect("w1_bf16");
        let w2_bf16 = dev
            .device_buffer_from_slice(&repeat_u8(&base_w2_b, num_experts))
            .expect("w2_bf16");
        let w1_q_all = repeat_u8(&base_q1, num_experts);
        let s1_all = repeat_bf16(&base_s1, num_experts);
        let z1_all = repeat_bf16(&base_z1, num_experts);
        let w2_q_all = repeat_u8(&base_q2, num_experts);
        let s2_all = repeat_bf16(&base_s2, num_experts);
        let z2_all = repeat_bf16(&base_z2, num_experts);

        let w1_q = dev.device_buffer_from_slice(&w1_q_all).expect("w1_q");
        let s1 = dev.device_buffer_from_slice(&s1_all).expect("s1");
        let z1 = dev.device_buffer_from_slice(&z1_all).expect("z1");
        let w2_q = dev.device_buffer_from_slice(&w2_q_all).expect("w2_q");
        let s2 = dev.device_buffer_from_slice(&s2_all).expect("s2");
        let z2 = dev.device_buffer_from_slice(&z2_all).expect("z2");

        #[cfg(feature = "cuda")]
        let marlin_bufs = if moe.supports_mlx_marlin_moe() {
            let s1_b = bf16_slice_to_bytes(&s1_all);
            let z1_b = bf16_slice_to_bytes(&z1_all);
            let s2_b = bf16_slice_to_bytes(&s2_all);
            let z2_b = bf16_slice_to_bytes(&z2_all);
            let m1 = repack_affine_marlin_3d(&w1_q_all, &s1_b, &z1_b, num_experts, inter, d, 4, gs)
                .expect("repack m1");
            let m2 = repack_affine_marlin_3d(&w2_q_all, &s2_b, &z2_b, num_experts, d, inter, 4, gs)
                .expect("repack m2");
            Some((
                dev.device_buffer_from_slice(&m1.w_marlin).expect("m1w"),
                dev.device_buffer_from_slice(&m1.sb_marlin).expect("m1sb"),
                dev.device_buffer_from_slice(&m2.w_marlin).expect("m2w"),
                dev.device_buffer_from_slice(&m2.sb_marlin).expect("m2sb"),
            ))
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let _ = repack_affine_marlin_3d;

        for t in [1usize, 8, 16, 64] {
            let pairs = t * top_k;
            let x_buf = dev
                .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(t * d, 0.2)))
                .expect("x");
            let mut topk_idx = Vec::with_capacity(pairs);
            let mut topk_w = Vec::with_capacity(pairs);
            for tok in 0..t {
                for slot in 0..top_k {
                    topk_idx.push(((tok * 3 + slot * 5) % num_experts) as u32);
                    topk_w.push(1.0 / (top_k as f32));
                }
            }
            let idx_buf = dev
                .device_buffer_from_slice(&u32_bytes(&topk_idx))
                .expect("idx");
            let w_buf = dev
                .device_buffer_from_slice(&f32_bytes(&topk_w))
                .expect("w");
            let inter_buf = dev
                .alloc_zeroed_buffer(pairs * inter * 2, Placement::Device)
                .expect("inter");
            let out_buf = dev
                .alloc_zeroed_buffer(t * d * 4, Placement::Device)
                .expect("out");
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

            let warmup = 4usize;
            let iters = 20usize;

            let bf16_us = time_op(dev.as_ref(), warmup, iters, |enc| {
                moe.bf16_moe_forward_grouped_f32(
                    enc,
                    x_buf.view(),
                    w1_bf16.view(),
                    w2_bf16.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    inter_buf.view(),
                    out_buf.view(),
                    Some((
                        tiles_buf.view(),
                        tile_count_buf.view(),
                        partial_out_buf.view(),
                    )),
                    p,
                )
                .expect("bf16 moe");
            });

            let mlx4_us = time_op(dev.as_ref(), warmup, iters, |enc| {
                moe.mlx_moe_relu2_forward_f32(
                    enc,
                    4,
                    x_buf.view(),
                    w1_q.view(),
                    s1.view(),
                    z1.view(),
                    w2_q.view(),
                    s2.view(),
                    z2.view(),
                    idx_buf.view(),
                    w_buf.view(),
                    inter_buf.view(),
                    out_buf.view(),
                    Some((
                        tiles_buf.view(),
                        tile_count_buf.view(),
                        partial_out_buf.view(),
                    )),
                    p,
                )
                .expect("mlx4 moe");
            });

            println!(
                "BENCH_NEMOTRON_MOE backend={backend_name} T={t} d={d} inter={inter} K={top_k} \
                 mode=bf16 us={bf16_us:.2} speedup_vs_bf16=1.00x"
            );
            println!(
                "BENCH_NEMOTRON_MOE backend={backend_name} T={t} d={d} inter={inter} K={top_k} \
                 mode=mlx4_raw us={mlx4_us:.2} speedup_vs_bf16={:.2}x",
                bf16_us / mlx4_us.max(1e-9),
            );

            #[cfg(feature = "cuda")]
            if let Some((ref w1m, ref sb1m, ref w2m, ref sb2m)) = marlin_bufs {
                let marlin_us = time_op(dev.as_ref(), warmup, iters, |enc| {
                    moe.mlx_moe_marlin_forward_f32(
                        enc,
                        x_buf.view(),
                        w1m.view(),
                        sb1m.view(),
                        w2m.view(),
                        sb2m.view(),
                        idx_buf.view(),
                        w_buf.view(),
                        inter_buf.view(),
                        out_buf.view(),
                        Some((
                            tiles_buf.view(),
                            tile_count_buf.view(),
                            partial_out_buf.view(),
                        )),
                        p,
                    )
                    .expect("marlin moe");
                });
                println!(
                    "BENCH_NEMOTRON_MOE backend={backend_name} T={t} d={d} inter={inter} \
                     K={top_k} mode=mlx4_marlin us={marlin_us:.2} speedup_vs_bf16={:.2}x \
                     speedup_vs_mlx4={:.2}x",
                    bf16_us / marlin_us.max(1e-9),
                    mlx4_us / marlin_us.max(1e-9),
                );
            }
        }
    }
}
