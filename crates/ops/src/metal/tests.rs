//! Unit tests for Metal shared BF16, FP8, affine Q8/Q4, and FP32 compute ops.
#![forbid(unsafe_code)]

#[cfg(feature = "infer-bf16")]
use half::bf16;

#[cfg(any(feature = "infer-bf16", feature = "infer-f32"))]
use super::*;

#[cfg(all(feature = "infer-bf16", feature = "infer-f32"))]
#[test]
fn test_should_compile_and_run_shared_bf16_and_f32_ops() {
    let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "bf16_gemm_nax", None)
        .expect("open Metal runtime");
    let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops");
    let f32_ops = SharedF32Ops::for_runtime(&rt).expect("init SharedF32Ops");
    assert!(f32_ops.f32_gemv().max_threads_per_tg() > 0);

    // Verify BF16 GEMV + all Metal 4 NAX GEMM regimes (BM=8 splitk, BM=16, BM=32
    // splitk/bn32/bn64)
    for &(m, k, n) in &[
        (1usize, 64usize, 16usize),
        (5, 64, 16),
        (5, 256, 70),
        (14, 512, 70),
        (22, 512, 70),
        (22, 128, 130),
        (37, 50, 70),
    ] {
        let x_f32: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let b_f32: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
        let x_bf: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let w_bf: Vec<u16> = w_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let b_bf: Vec<u16> = b_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let x_buf = rt.buffer_from_slice(&x_bf).expect("x buf");
        let w_buf = rt.buffer_from_slice(&w_bf).expect("w buf");
        let b_buf = rt.buffer_from_slice(&b_bf).expect("b buf");
        let y_buf = rt.alloc_buffer(m * n * 2).expect("y buf");

        let batch = rt.begin_batch().expect("batch");
        bf16_ops
            .linear_bf16(
                &batch,
                x_buf.as_slice(),
                &w_buf,
                Some(&b_buf),
                y_buf.as_slice(),
                m,
                k,
                n,
                true,
            )
            .expect("linear_bf16");
        batch.commit_and_wait().expect("commit");

        let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
        for r in 0..m {
            for c in 0..n {
                let mut ref_val = bf16::from_bits(b_bf[c]).to_f32();
                for j in 0..k {
                    ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                        * bf16::from_bits(w_bf[c * k + j]).to_f32();
                }
                let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                let tol = 0.05 + ref_val.abs() * 0.02;
                assert!(
                    (got - ref_val).abs() <= tol,
                    "shape=({m},{k},{n}) mismatch at ({r},{c}): got={got} ref={ref_val}"
                );
            }
        }
    }

    // Verify fused add_rmsnorm_bf16 & swiglu_split_bf16
    let rows = 4usize;
    let dim = 64usize;
    let a_bf: Vec<u16> = (0..rows * dim)
        .map(|i| bf16::from_f32(((i % 9) as f32 - 4.0) * 0.1).to_bits())
        .collect();
    let b_bf: Vec<u16> = (0..rows * dim)
        .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.1).to_bits())
        .collect();
    let nw_bf: Vec<u16> = (0..dim)
        .map(|i| bf16::from_f32(0.8 + (i % 5) as f32 * 0.1).to_bits())
        .collect();
    let a_buf = rt.buffer_from_slice(&a_bf).expect("a");
    let b_buf = rt.buffer_from_slice(&b_bf).expect("b");
    let nw_buf = rt.buffer_from_slice(&nw_bf).expect("nw");
    let res_buf = rt.alloc_buffer(rows * dim * 2).expect("res");
    let norm_buf = rt.alloc_buffer(rows * dim * 2).expect("norm");

    let inter = 32usize;
    let gu_bf: Vec<u16> = (0..rows * 2 * inter)
        .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.2).to_bits())
        .collect();
    let gu_buf = rt.buffer_from_slice(&gu_bf).expect("gu");
    let sw_buf = rt.alloc_buffer(rows * inter * 2).expect("sw");

    let batch = rt.begin_batch().expect("batch");
    bf16_ops
        .add_rmsnorm_bf16(
            &batch,
            a_buf.as_slice(),
            b_buf.as_slice(),
            &nw_buf,
            res_buf.as_slice(),
            norm_buf.as_slice(),
            0.5,
            rows,
            dim,
            1e-5,
        )
        .expect("add_rmsnorm_bf16");
    bf16_ops
        .swiglu_split_bf16(&batch, gu_buf.as_slice(), sw_buf.as_slice(), rows, inter)
        .expect("swiglu_split_bf16");
    batch.commit_and_wait().expect("commit");

    let res_out: Vec<u16> = res_buf.read_vec(0, rows * dim).expect("res_out");
    let norm_out: Vec<u16> = norm_buf.read_vec(0, rows * dim).expect("norm_out");
    for r in 0..rows {
        let mut sum_sq = 0.0f32;
        let mut row_vals = Vec::with_capacity(dim);
        for c in 0..dim {
            let v = bf16::from_bits(a_bf[r * dim + c]).to_f32()
                + 0.5 * bf16::from_bits(b_bf[r * dim + c]).to_f32();
            row_vals.push(v);
            sum_sq += v * v;
            let got_r = bf16::from_bits(res_out[r * dim + c]).to_f32();
            assert!((got_r - v).abs() < 2e-2);
        }
        let inv = (sum_sq / (dim as f32) + 1e-5).sqrt().recip();
        for c in 0..dim {
            let exp = bf16::from_bits(nw_bf[c]).to_f32() * (row_vals[c] * inv);
            let got_n = bf16::from_bits(norm_out[r * dim + c]).to_f32();
            assert!((got_n - exp).abs() < 3e-2);
        }
    }
    let sw_out: Vec<u16> = sw_buf.read_vec(0, rows * inter).expect("sw_out");
    for r in 0..rows {
        for c in 0..inter {
            let g = bf16::from_bits(gu_bf[r * 2 * inter + c]).to_f32();
            let u = bf16::from_bits(gu_bf[r * 2 * inter + inter + c]).to_f32();
            let exp = (g / (1.0 + (-g).exp())) * u;
            let got = bf16::from_bits(sw_out[r * inter + c]).to_f32();
            assert!((got - exp).abs() < 3e-2);
        }
    }
}

#[cfg(feature = "infer-bf16")]
#[test]
fn test_should_match_cpu_for_qmv_and_qmm_affine_8b_and_4b() {
    let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "bf16_gemm_nax", None)
        .expect("open Metal runtime");
    let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops");

    // Verify bf16_gemv_smallm (m = 2, 3, 4) with bias
    for &m in &[2usize, 3, 4] {
        let (k, n) = (256usize, 70usize);
        let x_bf: Vec<u16> = (0..m * k)
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_bits())
            .collect();
        let w_bf: Vec<u16> = (0..n * k)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.04).to_bits())
            .collect();
        let b_bf: Vec<u16> = (0..n)
            .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.03).to_bits())
            .collect();
        let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
        let w_buf = rt.buffer_from_slice(&w_bf).expect("w");
        let b_buf = rt.buffer_from_slice(&b_bf).expect("b");
        let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

        let batch = rt.begin_batch().expect("batch");
        bf16_ops
            .linear_bf16(
                &batch,
                x_buf.as_slice(),
                &w_buf,
                Some(&b_buf),
                y_buf.as_slice(),
                m,
                k,
                n,
                true,
            )
            .expect("linear_bf16 smallm");
        batch.commit_and_wait().expect("commit");

        let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
        for r in 0..m {
            for c in 0..n {
                let mut ref_val = bf16::from_bits(b_bf[c]).to_f32();
                for j in 0..k {
                    ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                        * bf16::from_bits(w_bf[c * k + j]).to_f32();
                }
                let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                let tol = 0.05 + ref_val.abs() * 0.02;
                assert!(
                    (got - ref_val).abs() <= tol,
                    "bf16_gemv_smallm m={m} ({r},{c}): got={got} ref={ref_val}"
                );
            }
        }
    }

    for &bits in &[8u8, 4u8] {
        for &gs in &[32usize, 64, 128] {
            for &(m, k, n) in &[
                (1usize, 256usize, 70usize),
                (2, 256, 70),
                (4, 256, 70),
                (22, 256, 70),
            ] {
                let num_groups = k / gs;
                let x_bf: Vec<u16> = (0..m * k)
                    .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_bits())
                    .collect();
                let scales_bf: Vec<u16> = (0..n * num_groups)
                    .map(|i| bf16::from_f32(0.01 + (i % 5) as f32 * 0.005).to_bits())
                    .collect();
                let zeros_bf: Vec<u16> = (0..n * num_groups)
                    .map(|i| bf16::from_f32(-0.2 + (i % 7) as f32 * 0.04).to_bits())
                    .collect();
                let wq_bytes: Vec<u8> = if bits == 8 {
                    (0..n * k).map(|i| ((i * 19 + 7) % 256) as u8).collect()
                } else {
                    (0..n * (k / 2))
                        .map(|i| ((i * 29 + 11) % 256) as u8)
                        .collect()
                };

                let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
                let w_buf = rt.buffer_from_slice(&wq_bytes).expect("w");
                let s_buf = rt.buffer_from_slice(&scales_bf).expect("s");
                let z_buf = rt.buffer_from_slice(&zeros_bf).expect("z");
                let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

                let batch = rt.begin_batch().expect("batch");
                bf16_ops
                    .linear_affine_quantized(
                        &batch,
                        x_buf.as_slice(),
                        &w_buf,
                        &s_buf,
                        &z_buf,
                        None,
                        y_buf.as_slice(),
                        m,
                        k,
                        n,
                        gs,
                        bits,
                    )
                    .expect("linear_affine_quantized");
                batch.commit_and_wait().expect("commit");

                let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
                for r in 0..m {
                    for c in 0..n {
                        let mut ref_val = 0.0f32;
                        for j in 0..k {
                            let g = j / gs;
                            let sc = bf16::from_bits(scales_bf[c * num_groups + g]).to_f32();
                            let zr = bf16::from_bits(zeros_bf[c * num_groups + g]).to_f32();
                            let q = if bits == 8 {
                                f32::from(wq_bytes[c * k + j])
                            } else {
                                let b = wq_bytes[c * (k / 2) + (j / 2)];
                                f32::from(if j % 2 == 0 { b & 0xF } else { b >> 4 })
                            };
                            let x_v = bf16::from_bits(x_bf[r * k + j]).to_f32();
                            ref_val += x_v * (q * sc + zr);
                        }
                        let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                        let tol = 0.08 + ref_val.abs() * 0.03;
                        assert!(
                            (got - ref_val).abs() <= tol,
                            "bits={bits} gs={gs} m={m} ({r},{c}): got={got} ref={ref_val}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(feature = "infer-f32")]
#[test]
fn test_should_match_cpu_for_f32_gemm_nax_and_qmv_affine_8b_f32() {
    let rt =
        ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "f32_gemm", None).expect("open Metal runtime");
    let f32_ops = SharedF32Ops::for_runtime(&rt).expect("init SharedF32Ops");

    // 1. Non-aligned f32_gemm_nax with bias
    if let Some(nax) = f32_ops.f32_gemm_nax() {
        let (m, k, n) = (71usize, 75usize, 73usize);
        let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 30.0) * 0.02).collect();
        let x_buf = rt.buffer_from_slice(&x).expect("x");
        let w_buf = rt.buffer_from_slice(&w).expect("w");
        let b_buf = rt.buffer_from_slice(&bias).expect("b");
        let y_buf = rt.alloc_buffer(m * n * 4).expect("y");

        let batch = rt.begin_batch().expect("batch");
        batch.set_pipeline(nax);
        batch.set_buffer(0, &x_buf, 0);
        batch.set_buffer(1, &w_buf, 0);
        batch.set_buffer(2, &b_buf, 0);
        batch.set_buffer(3, &y_buf, 0);
        batch.set_bytes(4, &(m as u32));
        batch.set_bytes(5, &(k as u32));
        batch.set_bytes(6, &(n as u32));
        batch.set_bytes(7, &1u32);
        batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        batch.commit_and_wait().expect("commit");

        let y_out: Vec<f32> = y_buf.read_vec(0, m * n).expect("read y");
        for r in 0..m {
            for c in 0..n {
                let mut ref_val = bias[c];
                for j in 0..k {
                    ref_val += x[r * k + j] * w[c * k + j];
                }
                let got = y_out[r * n + c];
                assert!(
                    (got - ref_val).abs() < 2e-3,
                    "f32_gemm_nax mismatch at ({r},{c}): got={got} ref={ref_val}"
                );
            }
        }
    }

    // 2. Parallel-across-groups qmv_affine_8b_f32 for group_size in {32, 64, 128}
    for &gs in &[32usize, 64, 128] {
        let (k, n) = (256usize, 70usize);
        let num_groups = k / gs;
        let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let wq: Vec<u8> = (0..n * k).map(|i| ((i * 19 + 7) % 256) as u8).collect();
        let scales: Vec<f32> = (0..n * num_groups)
            .map(|i| 0.01 + (i % 5) as f32 * 0.005)
            .collect();
        let zeros: Vec<f32> = (0..n * num_groups)
            .map(|i| -0.2 + (i % 7) as f32 * 0.04)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();

        let x_buf = rt.buffer_from_slice(&x).expect("x");
        let w_buf = rt.buffer_from_slice(&wq).expect("wq");
        let s_buf = rt.buffer_from_slice(&scales).expect("s");
        let z_buf = rt.buffer_from_slice(&zeros).expect("z");
        let b_buf = rt.buffer_from_slice(&bias).expect("b");
        let y_buf = rt.alloc_buffer(n * 4).expect("y");

        let batch = rt.begin_batch().expect("batch");
        batch.set_pipeline(f32_ops.qmv_affine_8b_f32());
        batch.set_buffer(0, &x_buf, 0);
        batch.set_buffer(1, &w_buf, 0);
        batch.set_buffer(2, &s_buf, 0);
        batch.set_buffer(3, &z_buf, 0);
        batch.set_buffer(4, &b_buf, 0);
        batch.set_buffer(5, &y_buf, 0);
        batch.set_bytes(6, &(k as u32));
        batch.set_bytes(7, &(n as u32));
        batch.set_bytes(8, &(gs as u32));
        batch.set_bytes(9, &1u32);
        batch.dispatch_threadgroups((n.div_ceil(16), 1, 1), (128, 1, 1));
        batch.commit_and_wait().expect("commit");

        let y_out: Vec<f32> = y_buf.read_vec(0, n).expect("read y");
        for c in 0..n {
            let mut ref_val = bias[c];
            for j in 0..k {
                let g = j / gs;
                let w = f32::from(wq[c * k + j]) * scales[c * num_groups + g]
                    + zeros[c * num_groups + g];
                ref_val += x[j] * w;
            }
            assert!(
                (y_out[c] - ref_val).abs() < 1e-3,
                "qmv_affine_8b_f32 gs={gs} c={c}: got={} ref={ref_val}",
                y_out[c]
            );
        }
    }
}

#[cfg(feature = "infer-bf16")]
#[test]
fn test_should_match_cpu_for_metal3_tiled_bf16_gemm_variants() {
    let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "bf16_gemm", None)
        .expect("open Metal runtime");
    let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops");

    // Covers all 3 Metal 2.4 / Metal 3 tiled kernels (`bf16_gemm` 32x32, `bf16_gemm_bm32_bn64`
    // 32x64, `bf16_gemm_bm64` 64x64) with both clean multiples and ragged edge dimensions.
    for &(m, k, n, with_bias) in &[
        (13usize, 65usize, 35usize, true),
        (37, 128, 97, false),
        (74, 128, 130, true),
        (128, 96, 128, false),
        (189, 64, 192, true),
    ] {
        let x_bf: Vec<u16> = (0..m * k)
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.04).to_bits())
            .collect();
        let w_bf: Vec<u16> = (0..n * k)
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.03).to_bits())
            .collect();
        let b_bf: Vec<u16> = (0..n)
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.05).to_bits())
            .collect();

        let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
        let w_buf = rt.buffer_from_slice(&w_bf).expect("w");
        let b_buf = rt.buffer_from_slice(&b_bf).expect("b");
        let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

        let batch = rt.begin_batch().expect("batch");
        bf16_ops
            .linear_bf16(
                &batch,
                x_buf.as_slice(),
                &w_buf,
                with_bias.then_some(&b_buf),
                y_buf.as_slice(),
                m,
                k,
                n,
                false,
            )
            .expect("linear_bf16 metal3");
        batch.commit_and_wait().expect("commit");

        let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
        for r in 0..m {
            for c in 0..n {
                let mut ref_val = if with_bias {
                    bf16::from_bits(b_bf[c]).to_f32()
                } else {
                    0.0
                };
                for j in 0..k {
                    ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                        * bf16::from_bits(w_bf[c * k + j]).to_f32();
                }
                let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                let tol = 0.03 + ref_val.abs() * 0.02;
                assert!(
                    (got - ref_val).abs() <= tol,
                    "metal3 bf16_gemm ({m}x{k}x{n}, bias={with_bias}) ({r},{c}): got={got} \
                     ref={ref_val}"
                );
            }
        }
    }
}

#[cfg(feature = "infer-bf16")]
#[test]
fn test_should_match_cpu_reference_for_fp8_dequant_gemv_and_gemm() {
    use half::bf16;
    use tensa_core::{f8e4m3_to_f32, f32_to_f8e4m3};

    let ctx = Arc::new(MetalContext::new().expect("metal context"));
    let rt = ModelMetalRuntime::from_shared(Arc::clone(&ctx), &TENSA_OPS_METALLIB, "bf16_gemv")
        .expect("runtime");
    let ops = SharedBf16Ops::for_runtime(&rt).expect("ops");

    // 1. Bit-exact GPU fp8_to_f32 across all 256 F8E4M3 byte encodings!
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    let src_buf = rt.buffer_from_slice(&all_bytes).expect("all bytes");
    let unit_scale = rt.buffer_from_slice(&[1.0_f32]).expect("scale");
    let dst_f32 = rt.alloc_buffer(256 * 4).expect("dst f32");
    let batch = rt.begin_batch().expect("batch");
    ops.fp8_to_f32(
        &batch,
        src_buf.as_slice(),
        &unit_scale,
        dst_f32.as_slice(),
        256,
        256,
        false,
    )
    .expect("fp8_to_f32");
    batch.commit_and_wait().expect("commit");
    let gpu_f32: Vec<f32> = dst_f32.read_vec(0, 256).expect("read");
    for (i, &g) in gpu_f32.iter().enumerate() {
        let cpu = f8e4m3_to_f32(i as u8);
        if cpu.is_nan() {
            assert!(g.is_nan(), "expected NaN for 0x{i:02X}, got {g}");
        } else {
            assert_eq!(
                g.to_bits(),
                cpu.to_bits(),
                "bit mismatch for 0x{i:02X}: gpu={g} cpu={cpu}"
            );
        }
    }

    // 2. FP8 GEMV (M=1), unaligned GEMM (M=37, per-channel), and BM64 GEMM (M=64, per-tensor).
    let shapes = [
        (1usize, 128usize, 64usize, false, true),
        (37, 131, 71, true, true),
        (64, 128, 64, false, true),
    ];
    for (m, k, n, per_ch, with_bias) in shapes {
        let x_bf: Vec<u16> = (0..m * k)
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.06).to_bits())
            .collect();
        let w_fp8: Vec<u8> = (0..n * k)
            .map(|i| f32_to_f8e4m3(((i % 23) as f32 - 11.0) * 0.45))
            .collect();
        let scales_f32: Vec<f32> = if per_ch {
            (0..n).map(|i| 0.02 + (i % 7) as f32 * 0.005).collect()
        } else {
            vec![0.03125]
        };
        let bias_bf: Vec<u16> = (0..n)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.04).to_bits())
            .collect();

        let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
        let w_buf = rt.buffer_from_slice(&w_fp8).expect("w");
        let s_buf = rt.buffer_from_slice(&scales_f32).expect("s");
        let b_buf = rt.buffer_from_slice(&bias_bf).expect("b");
        let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

        let batch = rt.begin_batch().expect("batch");
        ops.linear_fp8_bf16(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            &s_buf,
            with_bias.then_some(&b_buf),
            y_buf.as_slice(),
            m,
            k,
            n,
            per_ch,
        )
        .expect("linear_fp8_bf16");
        batch.commit_and_wait().expect("commit");

        let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f32;
                for j in 0..k {
                    acc +=
                        bf16::from_bits(x_bf[r * k + j]).to_f32() * f8e4m3_to_f32(w_fp8[c * k + j]);
                }
                let sc = if per_ch { scales_f32[c] } else { scales_f32[0] };
                let mut ref_val = acc * sc;
                if with_bias {
                    ref_val += bf16::from_bits(bias_bf[c]).to_f32();
                }
                let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                let tol = 0.02 + ref_val.abs() * 0.015;
                assert!(
                    (got - ref_val).abs() <= tol,
                    "fp8_gemm ({m}x{k}x{n}, per_ch={per_ch}) ({r},{c}): got={got} ref={ref_val}"
                );
            }
        }
    }
}
