//! Controlled GPU benchmark for Inference P2:
//! 1. Marlin Q4/Q8 (`linear_marlin_affine` with 8-warp `gemv_b1`, 3-stage `m16_tc`, `32x64_tc`,
//!    `64x64_tc` wide-N closure, and `64x128_tc`) vs Legacy Affine (`linear_affine_quantized`)
//!    across `M in {1, 4, 8, 16, 32, 64, 128, 256}` on real Nemotron-H & Gemma 4 shapes.
//! 2. Speculative verify forward efficiency: compares `4 x M=1` autoregressive projections vs `1 x
//!    M=4` (`K=3` draft verify step) in Marlin Q4/Q8.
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
    println!("infer_p2_bench requires macOS Metal or `--features cuda`");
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
    use tensa_ops::{SharedQuantOps, quant_ops::MarlinAffineWeight};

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
        let mut rng = Rng::new(0x2AFE_F202);

        let shapes = [
            ("nemotron_2688x2688", 2688usize, 2688usize),
            ("gemma4_4096x4096", 4096, 4096),
            ("gemma4_14336x4096", 14336, 4096),
        ];
        let m_values = [1usize, 4, 8, 16, 32, 64, 128, 256];
        let gs = 64u32;

        for (tag, n, k) in shapes {
            let w_f32 = rng.vec(n * k, 0.2);
            let w_bf16: Vec<bf16> = w_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let w_bf16_bytes = f32_to_bf16_bytes(&w_f32);

            for bits in [4u32, 8u32] {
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

                let mut m1_us = 0.0_f64;
                let mut m4_us = 0.0_f64;
                for &m in &m_values {
                    let x_buf = dev
                        .device_buffer_from_slice(&f32_to_bf16_bytes(&rng.vec(m * k, 0.25)))
                        .expect("x");
                    let y_buf = dev
                        .alloc_zeroed_buffer(m * n * 2, Placement::Device)
                        .expect("y");
                    let legacy_us = time_op(dev.as_ref(), 6, 30, |enc| {
                        quant
                            .linear_affine_quantized(
                                enc,
                                x_buf.view(),
                                affine_w.as_view(),
                                y_buf.view(),
                                m as u32,
                            )
                            .expect("legacy");
                    });
                    let marlin_us = time_op(dev.as_ref(), 6, 30, |enc| {
                        quant
                            .linear_marlin_affine(
                                enc,
                                x_buf.view(),
                                marlin_w.as_view(),
                                y_buf.view(),
                                m as u32,
                            )
                            .expect("marlin");
                    });
                    if m == 1 {
                        m1_us = marlin_us;
                    } else if m == 4 {
                        m4_us = marlin_us;
                    }
                    let weight_bytes =
                        ((n * k * bits as usize) / 8 + (n * (k / gs as usize)) * 4) as f64;
                    let marlin_gbps = (weight_bytes / 1e9) / (marlin_us / 1e6);
                    println!(
                        "BENCH_MARLIN_P2 backend={backend_name} shape={tag} bits={bits} M={m} \
                         legacy_us={legacy_us:.2} marlin_us={marlin_us:.2} speedup={:.2}x \
                         marlin_gbps={marlin_gbps:.1}",
                        legacy_us / marlin_us.max(1e-9),
                    );
                }
                if m1_us > 0.0 && m4_us > 0.0 {
                    println!(
                        "BENCH_SPEC_VERIFY_P2 backend={backend_name} shape={tag} bits={bits} \
                         ar4_us={:.2} verify_m4_us={m4_us:.2} verify_speedup={:.2}x",
                        4.0 * m1_us,
                        (4.0 * m1_us) / m4_us.max(1e-9),
                    );
                }
            }
        }
    }
}
