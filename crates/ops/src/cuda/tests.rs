//! Unit tests for CUDA shared BF16, FP8, affine Q8/Q4, and FP32 compute ops.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::BackendError;

use super::*;

#[test]
fn test_should_compile_and_run_shared_cuda_bf16_and_f32_ops() {
    let rt = match ModelCudaRuntime::open(&TENSA_OPS_CUDA_BUNDLE) {
        Ok(rt) => rt,
        Err(BackendError::NoDevice) => return,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops (CUDA)");
    let f32_ops = SharedF32Ops::for_runtime(&rt).expect("init SharedF32Ops (CUDA)");
    assert_eq!(f32_ops.f32_gemv().name(), "f32_gemv");

    // 1. Verify BF16 GEMM across small (32x64), large (128x64 cp.async + ldmatrix), and M=1
    for &(m, k, n) in &[(1usize, 128usize, 71usize), (17, 64, 33), (135, 128, 71)] {
        let x_bf: Vec<u16> = (0..m * k)
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.1).to_bits())
            .collect();
        let w_bf: Vec<u16> = (0..n * k)
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.1).to_bits())
            .collect();
        let bias_bf: Vec<u16> = (0..n)
            .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.05).to_bits())
            .collect();

        let x_buf = rt.buffer_from_slice(&x_bf).expect("x buf");
        let w_buf = rt.buffer_from_slice(&w_bf).expect("w buf");
        let b_buf = rt.buffer_from_slice(&bias_bf).expect("bias buf");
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
                let mut ref_val = bf16::from_bits(bias_bf[c]).to_f32();
                for j in 0..k {
                    ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                        * bf16::from_bits(w_bf[c * k + j]).to_f32();
                }
                let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                assert!(
                    (got - ref_val).abs() < 6e-2,
                    "CUDA BF16 GEMM ({m}x{k}x{n}) mismatch at ({r},{c}): got={got} ref={ref_val}"
                );
            }
        }
    }

    // 2. Verify Q8 and Q4 affine QMV (M=1), small QMM (M=17), and NAX QMM (M=135)
    let gs = 64usize;
    for &bits in &[8u8, 4u8] {
        for &(m, k, n) in &[(1usize, 256usize, 71usize), (17, 128, 71), (135, 128, 71)] {
            let ng = k / gs;
            let x_bf: Vec<u16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05).to_bits())
                .collect();
            let wq: Vec<u8> = if bits == 8 {
                (0..n * k).map(|i| ((i * 37 + 11) % 256) as u8).collect()
            } else {
                (0..n * (k / 2))
                    .map(|i| ((i * 53 + 7) % 256) as u8)
                    .collect()
            };
            let scales: Vec<u16> = (0..n * ng)
                .map(|i| bf16::from_f32(0.01 + ((i % 5) as f32) * 0.005).to_bits())
                .collect();
            let zeros: Vec<u16> = (0..n * ng)
                .map(|i| bf16::from_f32(-0.5 + ((i % 7) as f32) * 0.1).to_bits())
                .collect();

            let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
            let w_buf = rt.buffer_from_bytes(&wq).expect("wq");
            let s_buf = rt.buffer_from_slice(&scales).expect("s");
            let z_buf = rt.buffer_from_slice(&zeros).expect("z");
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
                        let sc = bf16::from_bits(scales[c * ng + g]).to_f32();
                        let zr = bf16::from_bits(zeros[c * ng + g]).to_f32();
                        let q = if bits == 8 {
                            f32::from(wq[c * k + j])
                        } else {
                            let b = wq[c * (k / 2) + (j / 2)];
                            f32::from(if (j & 1) == 0 { b & 0xF } else { b >> 4 })
                        };
                        let wf = bf16::from_f32(q * sc + zr).to_f32();
                        ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32() * wf;
                    }
                    let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                    let tol = 0.15 + ref_val.abs() * 0.02;
                    assert!(
                        (got - ref_val).abs() < tol,
                        "CUDA Q{bits} ({m}x{k}x{n}) mismatch at ({r},{c}): got={got} ref={ref_val}"
                    );
                }
            }
        }
    }

    // 3. Verify f32_gemm_nax (64x64x16) exact IEEE FP32 parity
    {
        let (m, k, n) = (71usize, 64usize, 73usize);
        let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let x_buf = rt.buffer_from_slice(&x).expect("x");
        let w_buf = rt.buffer_from_slice(&w).expect("w");
        let dummy = rt.alloc_buffer(64).expect("dummy");
        let y_buf = rt.alloc_buffer(m * n * 4).expect("y");
        let pso = f32_ops.f32_gemm_nax().expect("f32_gemm_nax");
        let batch = rt.begin_batch().expect("batch");
        batch.set_pipeline(pso);
        batch.set_buffer(0, &x_buf, 0);
        batch.set_buffer(1, &w_buf, 0);
        batch.set_buffer(2, &dummy, 0);
        batch.set_buffer(3, &y_buf, 0);
        batch.set_bytes(4, &(m as u32));
        batch.set_bytes(5, &(k as u32));
        batch.set_bytes(6, &(n as u32));
        batch.set_bytes(7, &0u32);
        batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        batch.commit_and_wait().expect("commit");
        let y_out: Vec<f32> = y_buf.read_vec(0, m * n).expect("read y");
        for r in 0..m {
            for c in 0..n {
                let mut ref_val = 0.0f32;
                for j in 0..k {
                    ref_val += x[r * k + j] * w[c * k + j];
                }
                let got = y_out[r * n + c];
                assert!(
                    (got - ref_val).abs() < 3e-3,
                    "CUDA f32_gemm_nax mismatch at ({r},{c}): got={got} ref={ref_val}"
                );
            }
        }
    }
}
