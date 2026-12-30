//! Controlled GPU performance benchmark for Inference P0 optimizations:
//! 1. Nemotron-H Mamba-2 SSM decode (`Fp32` vs `Fp16` vs `Int8PerRow`) at real 30B-A3B shape
//!    (`n_heads=64, d_head=64, n_state=128, n_groups=8`) across `B in {1, 8, 16, 32}`.
//! 2. Unified `tensa-ops` Marlin Q4/Q8 repacked linear (`linear_marlin_affine`) vs unrepacked
//!    affine (`linear_affine_quantized` / `qmv_4b` / `qmm_4b`) across Gemma4/Nemotron shapes and `M
//!    in {1, 16, 64}`.
//! 3. Nemotron-H `B=1` in-place conv1d (`conv1d_silu_step_inplace_bf16`) vs double-buffered conv1d.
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
    println!("infer_p0_bench requires macOS Metal or `--features cuda`");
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
        Mamba2ConvParams, Mamba2SsmParams, SharedMamba2Ops, SharedQuantOps,
        quant_ops::MarlinAffineWeight,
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

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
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
        let m2 = SharedMamba2Ops::from_library(dev.as_ref(), lib.library()).expect("mamba2 ops");
        let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("quant ops");
        let mut rng = Rng::new(0x1AFE_0001);

        // =========================================================================
        // 1. Mamba-2 SSM Decode: Fp32 vs Fp16 vs Int8PerRow at Nemotron-H 30B shape
        // =========================================================================
        let n_heads = 64usize;
        let d_head = 64usize;
        let n_state = 128usize;
        let n_groups = 8usize;
        let d_inner = n_heads * d_head;
        let conv_dim = d_inner + 2 * n_groups * n_state;
        let in_stride = d_inner + conv_dim + n_heads;
        let ssm_rows = n_heads * d_head;
        let ssm_elems = ssm_rows * n_state;

        let a_log: Vec<f32> = (0..n_heads).map(|h| -1.2 - 0.01 * (h as f32)).collect();
        let dt_bias: Vec<f32> = (0..n_heads).map(|h| -0.5 + 0.01 * (h as f32)).collect();
        let d_skip = rng.vec(n_heads, 0.5);
        let a_log_buf = dev
            .device_buffer_from_slice(&f32_bytes(&a_log))
            .expect("a_log");
        let dt_bias_buf = dev
            .device_buffer_from_slice(&f32_bytes(&dt_bias))
            .expect("dt_bias");
        let d_skip_buf = dev
            .device_buffer_from_slice(&f32_bytes(&d_skip))
            .expect("d_skip");

        let ssm_p = Mamba2SsmParams {
            num_tokens: 1,
            in_stride: in_stride as u32,
            dt_off: (d_inner + conv_dim) as u32,
            conv_dim: conv_dim as u32,
            num_heads: n_heads as u32,
            d_head: d_head as u32,
            n_state: n_state as u32,
            n_groups: n_groups as u32,
            chunk_size: 4,
            num_chunks: 1,
            dt_min: 0.0,
            dt_max: f32::INFINITY,
        };

        for batch in [1usize, 8, 16, 32] {
            let xbc_buf = dev
                .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(batch * conv_dim, 0.25)))
                .expect("xbc");
            let proj_buf = dev
                .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(batch * in_stride, 0.25)))
                .expect("proj");
            let y_buf = dev
                .alloc_zeroed_buffer(batch * d_inner * 4, Placement::Device)
                .expect("y");

            let f32_states: Vec<_> = (0..batch)
                .map(|_| {
                    dev.alloc_zeroed_buffer(ssm_elems * 4, Placement::Device)
                        .expect("s32")
                })
                .collect();
            let f16_states: Vec<_> = (0..batch)
                .map(|_| {
                    dev.alloc_zeroed_buffer(ssm_elems * 2, Placement::Device)
                        .expect("s16")
                })
                .collect();
            let i8_data: Vec<_> = (0..batch)
                .map(|_| {
                    dev.alloc_zeroed_buffer(ssm_elems, Placement::Device)
                        .expect("si8d")
                })
                .collect();
            let i8_scales: Vec<_> = (0..batch)
                .map(|_| {
                    dev.alloc_zeroed_buffer(ssm_rows * 4, Placement::Device)
                        .expect("si8s")
                })
                .collect();

            let f32_views: Vec<_> = f32_states.iter().map(|b| b.view()).collect();
            let f16_views: Vec<_> = f16_states.iter().map(|b| b.view()).collect();
            let i8_d_views: Vec<_> = i8_data.iter().map(|b| b.view()).collect();
            let i8_s_views: Vec<_> = i8_scales.iter().map(|b| b.view()).collect();

            let warmup = 8usize;
            let iters = 40usize;
            let mut f32_us = 0.0_f64;

            for prec in ["fp32", "fp16", "int8_per_row"] {
                let run_one = |enc: &mut <BenchBackend as Backend>::Batch| match prec {
                    "fp32" => {
                        if batch == 1 {
                            m2.ssm_step_f32(
                                enc,
                                xbc_buf.view(),
                                proj_buf.view(),
                                a_log_buf.view(),
                                dt_bias_buf.view(),
                                d_skip_buf.view(),
                                f32_views[0],
                                y_buf.view(),
                                ssm_p,
                            )
                            .expect("ssm f32");
                        } else if !m2
                            .try_ssm_step_batched_f32(
                                enc,
                                xbc_buf.view(),
                                proj_buf.view(),
                                a_log_buf.view(),
                                dt_bias_buf.view(),
                                d_skip_buf.view(),
                                &f32_views,
                                y_buf.view(),
                                ssm_p,
                            )
                            .expect("ssm batched f32")
                        {
                            for (i, sv) in f32_views.iter().copied().enumerate() {
                                m2.ssm_step_f32(
                                    enc,
                                    xbc_buf.slice(i * conv_dim * 2, conv_dim * 2).expect("sl"),
                                    proj_buf
                                        .slice(i * in_stride * 2, in_stride * 2)
                                        .expect("sl"),
                                    a_log_buf.view(),
                                    dt_bias_buf.view(),
                                    d_skip_buf.view(),
                                    sv,
                                    y_buf.slice(i * d_inner * 4, d_inner * 4).expect("sl"),
                                    ssm_p,
                                )
                                .expect("ssm f32");
                            }
                        }
                    }
                    "fp16" => {
                        if batch == 1 {
                            m2.ssm_step_f16(
                                enc,
                                xbc_buf.view(),
                                proj_buf.view(),
                                a_log_buf.view(),
                                dt_bias_buf.view(),
                                d_skip_buf.view(),
                                f16_views[0],
                                y_buf.view(),
                                ssm_p,
                            )
                            .expect("ssm f16");
                        } else if !m2
                            .try_ssm_step_batched_f16(
                                enc,
                                xbc_buf.view(),
                                proj_buf.view(),
                                a_log_buf.view(),
                                dt_bias_buf.view(),
                                d_skip_buf.view(),
                                &f16_views,
                                y_buf.view(),
                                ssm_p,
                            )
                            .expect("ssm batched f16")
                        {
                            for (i, sv) in f16_views.iter().copied().enumerate() {
                                m2.ssm_step_f16(
                                    enc,
                                    xbc_buf.slice(i * conv_dim * 2, conv_dim * 2).expect("sl"),
                                    proj_buf
                                        .slice(i * in_stride * 2, in_stride * 2)
                                        .expect("sl"),
                                    a_log_buf.view(),
                                    dt_bias_buf.view(),
                                    d_skip_buf.view(),
                                    sv,
                                    y_buf.slice(i * d_inner * 4, d_inner * 4).expect("sl"),
                                    ssm_p,
                                )
                                .expect("ssm f16");
                            }
                        }
                    }
                    _ => {
                        if batch == 1 {
                            m2.ssm_step_i8(
                                enc,
                                xbc_buf.view(),
                                proj_buf.view(),
                                a_log_buf.view(),
                                dt_bias_buf.view(),
                                d_skip_buf.view(),
                                i8_d_views[0],
                                i8_s_views[0],
                                y_buf.view(),
                                ssm_p,
                            )
                            .expect("ssm i8");
                        } else if !m2
                            .try_ssm_step_batched_i8(
                                enc,
                                xbc_buf.view(),
                                proj_buf.view(),
                                a_log_buf.view(),
                                dt_bias_buf.view(),
                                d_skip_buf.view(),
                                &i8_d_views,
                                &i8_s_views,
                                y_buf.view(),
                                ssm_p,
                            )
                            .expect("ssm batched i8")
                        {
                            for (i, (dv, sv)) in i8_d_views
                                .iter()
                                .copied()
                                .zip(i8_s_views.iter().copied())
                                .enumerate()
                            {
                                m2.ssm_step_i8(
                                    enc,
                                    xbc_buf.slice(i * conv_dim * 2, conv_dim * 2).expect("sl"),
                                    proj_buf
                                        .slice(i * in_stride * 2, in_stride * 2)
                                        .expect("sl"),
                                    a_log_buf.view(),
                                    dt_bias_buf.view(),
                                    d_skip_buf.view(),
                                    dv,
                                    sv,
                                    y_buf.slice(i * d_inner * 4, d_inner * 4).expect("sl"),
                                    ssm_p,
                                )
                                .expect("ssm i8");
                            }
                        }
                    }
                };

                {
                    let mut enc = dev.begin_batch().expect("warmup");
                    for _ in 0..warmup {
                        run_one(&mut enc);
                    }
                    enc.commit_and_wait().expect("wait warmup");
                }
                let t0 = Instant::now();
                {
                    let mut enc = dev.begin_batch().expect("bench");
                    for _ in 0..iters {
                        run_one(&mut enc);
                    }
                    enc.commit_and_wait().expect("wait bench");
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                if prec == "fp32" {
                    f32_us = us;
                }
                let state_bytes_rw = match prec {
                    "fp32" => (batch * ssm_elems * 4 * 2) as f64,
                    "fp16" => (batch * ssm_elems * 2 * 2) as f64,
                    _ => (batch * (ssm_elems + ssm_rows * 4) * 2) as f64,
                };
                let gbps = (state_bytes_rw / 1e9) / (us / 1e6);
                println!(
                    "BENCH_MAMBA2_SSM backend={backend_name} batch={batch} prec={prec} us={us:.2} \
                     eff_gbps={gbps:.1} speedup_vs_fp32={:.2}x",
                    f32_us / us.max(1e-9),
                );
            }
        }

        // =========================================================================
        // 2. Unified Marlin Q4/Q8 Repacked Linear vs Legacy Affine (qmv/qmm)
        // =========================================================================
        let shapes = [
            ("nemotron_2688x2688", 2688usize, 2688usize),
            ("gemma4_4096x4096", 4096, 4096),
            ("gemma4_14336x4096", 14336, 4096),
        ];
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

                let weight_bytes =
                    ((n * k * (bits as usize)) / 8 + (n * (k / (gs as usize)) * 4)) as f64;

                for m in [1usize, 16, 64] {
                    let x_buf = dev
                        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(m * k, 0.25)))
                        .expect("x");
                    let y_buf = dev
                        .alloc_zeroed_buffer(m * n * 2, Placement::Device)
                        .expect("y");
                    let warmup = 6usize;
                    let iters = 30usize;

                    // Legacy affine path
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
                                .expect("affine");
                        }
                        enc.commit_and_wait().expect("w");
                    }
                    let t_leg = Instant::now();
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
                                .expect("affine");
                        }
                        enc.commit_and_wait().expect("b");
                    }
                    let leg_us = t_leg.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                    // Unified Marlin repacked path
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
                        enc.commit_and_wait().expect("w");
                    }
                    let t_mar = Instant::now();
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
                        enc.commit_and_wait().expect("b");
                    }
                    let mar_us = t_mar.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                    let total_bytes = weight_bytes + ((m * k + m * n) * 2) as f64;
                    let mar_gbps = (total_bytes / 1e9) / (mar_us / 1e6);
                    let leg_gbps = (total_bytes / 1e9) / (leg_us / 1e6);
                    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
                    let mar_tflops = (flops / 1e12) / (mar_us / 1e6);
                    let leg_tflops = (flops / 1e12) / (leg_us / 1e6);

                    println!(
                        "BENCH_MARLIN backend={backend_name} shape={tag} bits={bits} m={m} \
                         marlin_us={mar_us:.2} legacy_us={leg_us:.2} speedup={:.2}x \
                         marlin_gbps={mar_gbps:.1} legacy_gbps={leg_gbps:.1} \
                         marlin_tflops={mar_tflops:.2} legacy_tflops={leg_tflops:.2}",
                        leg_us / mar_us.max(1e-9),
                    );
                }
            }
        }

        // =========================================================================
        // 3. Mamba-2 B=1 In-Place Conv1d latency
        // =========================================================================
        let conv_k = 4usize;
        let conv_w_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(conv_dim * conv_k, 0.25)))
            .expect("cw");
        let conv_b_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(conv_dim, 0.05)))
            .expect("cb");
        let conv_state = dev
            .alloc_zeroed_buffer((conv_k - 1) * conv_dim * 2, Placement::Device)
            .expect("cs");
        let proj_b1 = dev
            .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(in_stride, 0.25)))
            .expect("pb1");
        let xbc_b1 = dev
            .alloc_zeroed_buffer(conv_dim * 2, Placement::Device)
            .expect("xbc1");
        let conv_p = Mamba2ConvParams {
            num_tokens: 1,
            in_stride: in_stride as u32,
            conv_off: d_inner as u32,
            conv_dim: conv_dim as u32,
            conv_k: conv_k as u32,
            has_bias: 1,
            pad0: 0,
            pad1: 0,
        };
        {
            let mut enc = dev.begin_batch().expect("w");
            for _ in 0..10 {
                m2.conv1d_silu_step_inplace_bf16(
                    &mut enc,
                    proj_b1.view(),
                    conv_state.view(),
                    conv_w_buf.view(),
                    Some(conv_b_buf.view()),
                    xbc_b1.view(),
                    conv_p,
                )
                .expect("conv");
            }
            enc.commit_and_wait().expect("w");
        }
        let iters = 100usize;
        let t_c = Instant::now();
        {
            let mut enc = dev.begin_batch().expect("b");
            for _ in 0..iters {
                m2.conv1d_silu_step_inplace_bf16(
                    &mut enc,
                    proj_b1.view(),
                    conv_state.view(),
                    conv_w_buf.view(),
                    Some(conv_b_buf.view()),
                    xbc_b1.view(),
                    conv_p,
                )
                .expect("conv");
            }
            enc.commit_and_wait().expect("b");
        }
        let conv_us = t_c.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        println!(
            "BENCH_MAMBA2_CONV_INPLACE backend={backend_name} conv_dim={conv_dim} us={conv_us:.2}"
        );
    }
}
