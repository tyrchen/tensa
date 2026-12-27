//! Metal GPU parity tests for Block-Hadamard orthogonal rotation and 2-bit/ternary + EoRA
//! dense & sparse MoE kernels (`clade:PLAN-121` Phase 4.2).
#![forbid(unsafe_code)]

#[cfg(target_os = "macos")]
mod metal_lowbit_tests {
    use std::sync::Arc;

    use half::{bf16, f16};
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
    use tensa_metal::MetalContext;
    use tensa_ops::{
        BlockHadamardParams, LowBitMode, Q2EoraMatParams, Q2EoraMoeParams, SharedLowBitOps,
        block_hadamard_ortho_rot_f32_inplace, metal::SharedOpsLibrary, quantize_matrix_q2_eora_cpu,
    };

    fn f32_to_bf16_bits(xs: &[f32]) -> Vec<u16> {
        xs.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()
    }

    fn bf16_bits_to_f32(xs: &[u16]) -> Vec<f32> {
        xs.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
    }

    fn softcap(x: f32, beta: f32) -> f32 {
        if beta > 0.0 {
            beta * (x / beta).tanh()
        } else {
            x
        }
    }

    fn situ(x: f32, beta: f32) -> f32 {
        let sig = if x >= -80.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            0.0
        };
        softcap(x, beta) * sig
    }

    #[allow(clippy::too_many_arguments)]
    fn dequant_q2_eora_ref(
        w_q2: &[u8],
        w_scales: &[u16],
        w_zeros: &[u16],
        eora_a: &[u16],
        eora_b: &[u16],
        n: usize,
        k: usize,
        gs: usize,
        rank: usize,
    ) -> Vec<f32> {
        let ng = k / gs;
        let kb = k / 4;
        let mut out = vec![0.0_f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let g = c / gs;
                let sc = f16::from_bits(w_scales[r * ng + g]).to_f32();
                let zp = f16::from_bits(w_zeros[r * ng + g]).to_f32();
                let byte = w_q2[r * kb + c / 4];
                let q = (byte >> ((c % 4) * 2)) & 3;
                let mut v = f32::from(q) * sc + zp;
                for ri in 0..rank {
                    let a = bf16::from_bits(eora_a[ri * k + c]).to_f32();
                    let b = bf16::from_bits(eora_b[r * rank + ri]).to_f32();
                    v += a * b;
                }
                out[r * k + c] = v;
            }
        }
        out
    }

    #[test]
    fn test_should_match_cpu_block_hadamard_and_dense_q2_eora_with_outliers() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
        let ops = SharedLowBitOps::from_library(dev.as_ref(), lib.library())
            .expect("SharedLowBitOps::from_library");

        let m = 3usize;
        let n = 48usize;
        let k = 128usize;
        let gs = 32usize;
        let bs = 64usize;
        let seed = 0x1234_5678_u32;

        // Input with heavy outliers (12x spikes)
        let mut x_f32 = vec![0.0_f32; m * k];
        for (i, v) in x_f32.iter_mut().enumerate() {
            let base = ((i as f32) * 0.27).sin() * 0.6;
            *v = if i % 29 == 3 { base * 12.0 } else { base };
        }
        // Weight matrix with low-rank structured component + noise
        let mut w_f32 = vec![0.0_f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let low_rank = ((r as f32) * 0.19).sin() * ((c as f32) * 0.11).cos() * 1.5
                    + ((r as f32) * 0.37).cos() * ((c as f32) * 0.23).sin() * 1.2;
                let fine = (((r * 131 + c * 17) % 97) as f32 - 48.0) * 0.008;
                w_f32[r * k + c] = low_rank + fine;
            }
        }

        // 1. Verify GPU Block-Hadamard forward + inverse parity against CPU
        let x_bf16_buf = dev
            .device_buffer_from_slice(&f32_to_bf16_bits(&x_f32))
            .expect("x buf");
        let x_rot_buf = dev
            .alloc_zeroed_buffer(m * k * 2, Placement::Host)
            .expect("x_rot");
        let x_inv_buf = dev
            .alloc_zeroed_buffer(m * k * 2, Placement::Host)
            .expect("x_inv");
        let mut batch = dev.begin_batch().expect("batch");
        ops.block_hadamard_ortho_rot_bf16(
            &mut batch,
            x_bf16_buf.view(),
            x_rot_buf.view(),
            BlockHadamardParams {
                num_rows: m as u32,
                dim: k as u32,
                block_size: bs as u32,
                sign_seed: seed,
                inverse: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("rot fwd");
        ops.block_hadamard_ortho_rot_bf16(
            &mut batch,
            x_rot_buf.view(),
            x_inv_buf.view(),
            BlockHadamardParams {
                num_rows: m as u32,
                dim: k as u32,
                block_size: bs as u32,
                sign_seed: seed,
                inverse: 1,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        )
        .expect("rot inv");
        batch.commit_and_wait().expect("wait");

        let gpu_rot = bf16_bits_to_f32(&x_rot_buf.to_vec::<u16>().expect("read rot"));
        let gpu_inv = bf16_bits_to_f32(&x_inv_buf.to_vec::<u16>().expect("read inv"));
        let mut cpu_rot = bf16_bits_to_f32(&f32_to_bf16_bits(&x_f32));
        for row in 0..m {
            block_hadamard_ortho_rot_f32_inplace(
                &mut cpu_rot[row * k..(row + 1) * k],
                bs,
                seed,
                false,
            );
        }
        let rot_mad = gpu_rot
            .iter()
            .zip(&cpu_rot)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(rot_mad < 2e-2, "GPU vs CPU block_hadamard MAD {rot_mad}");
        let orig_bf16 = bf16_bits_to_f32(&f32_to_bf16_bits(&x_f32));
        let inv_mad = gpu_inv
            .iter()
            .zip(&orig_bf16)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(inv_mad < 6e-2, "Block-Hadamard roundtrip MAD {inv_mad}");

        // 2. Compare Q2 (rank=0) vs Q2+EoRA (rank=16) and Ternary+EoRA (rank=16) against exact FP32
        let mut exact_y = vec![0.0_f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0_f32;
                for ki in 0..k {
                    acc += orig_bf16[mi * k + ki] * w_f32[ni * k + ki];
                }
                exact_y[mi * n + ni] = acc;
            }
        }

        let mut rmse_rank0 = 0.0_f32;
        for (mode, rank) in [
            (LowBitMode::Q2Asymmetric, 0usize),
            (LowBitMode::Q2Asymmetric, 16usize),
            (LowBitMode::Ternary, 16usize),
        ] {
            let q = quantize_matrix_q2_eora_cpu(&w_f32, n, k, mode, gs, bs, seed, rank)
                .expect("quantize");
            let wq_buf = dev.device_buffer_from_slice(&q.w_q2).expect("wq");
            let ws_buf = dev.device_buffer_from_slice(&q.w_scales_f16).expect("ws");
            let wz_buf = dev.device_buffer_from_slice(&q.w_zeros_f16).expect("wz");
            let ea_buf =
                (rank > 0).then(|| dev.device_buffer_from_slice(&q.eora_a_bf16).expect("ea"));
            let eb_buf =
                (rank > 0).then(|| dev.device_buffer_from_slice(&q.eora_b_bf16).expect("eb"));
            let tmp_buf = (rank > 0).then(|| {
                dev.alloc_zeroed_buffer(m * rank * 4, Placement::Device)
                    .expect("tmp")
            });
            let out_f32 = dev
                .alloc_zeroed_buffer(m * n * 4, Placement::Host)
                .expect("out");

            let mut b = dev.begin_batch().expect("b");
            ops.q2_eora_mat_bf16(
                &mut b,
                x_rot_buf.view(),
                wq_buf.view(),
                ws_buf.view(),
                wz_buf.view(),
                ea_buf.as_ref().map(DeviceBuffer::view),
                eb_buf.as_ref().map(DeviceBuffer::view),
                tmp_buf.as_ref().map(DeviceBuffer::view),
                out_f32.view(),
                Q2EoraMatParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    group_size: gs as u32,
                    eora_rank: rank as u32,
                    out_is_f32: 1,
                    pad0: 0,
                    pad1: 0,
                },
            )
            .expect("q2 mat");
            b.commit_and_wait().expect("wait");
            let gpu_y: Vec<f32> = out_f32.to_vec().expect("read y");

            // Exact parity against CPU dequantized matmul
            let w_deq = dequant_q2_eora_ref(
                &q.w_q2,
                &q.w_scales_f16,
                &q.w_zeros_f16,
                &q.eora_a_bf16,
                &q.eora_b_bf16,
                n,
                k,
                gs,
                rank,
            );
            let mut max_kernel_diff = 0.0_f32;
            for mi in 0..m {
                for ni in 0..n {
                    let mut ref_acc = 0.0_f32;
                    for ki in 0..k {
                        ref_acc += gpu_rot[mi * k + ki] * w_deq[ni * k + ki];
                    }
                    max_kernel_diff = max_kernel_diff.max((gpu_y[mi * n + ni] - ref_acc).abs());
                }
            }
            assert!(
                max_kernel_diff < 5e-3,
                "GPU vs CPU Q2+EoRA kernel mismatch ({mode:?}, r={rank}): {max_kernel_diff}"
            );

            // Quality check vs exact FP32 matmul
            let mse: f32 = gpu_y
                .iter()
                .zip(&exact_y)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / (m * n) as f32;
            let rmse = mse.sqrt();
            if mode == LowBitMode::Q2Asymmetric && rank == 0 {
                rmse_rank0 = rmse;
            } else if mode == LowBitMode::Q2Asymmetric && rank == 16 {
                assert!(
                    rmse < rmse_rank0 * 0.72,
                    "EoRA rank-16 should cut Q2 RMSE by >28%: rank0={rmse_rank0}, rank16={rmse}"
                );
            }
        }
    }

    #[test]
    fn test_should_match_cpu_fused_moe_q2_eora_gate_up_and_down() {
        let dev = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("SharedOpsLibrary::load");
        let ops = SharedLowBitOps::from_library(dev.as_ref(), lib.library())
            .expect("SharedLowBitOps::from_library");

        let t = 2usize;
        let tk = 2usize;
        let ne = 4usize;
        let d = 64usize;
        let inter = 32usize;
        let gs = 32usize;
        let rank = 8usize;

        let x_f32: Vec<f32> = (0..t * d)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let x_bf16 = f32_to_bf16_bits(&x_f32);
        let x_round = bf16_bits_to_f32(&x_bf16);
        let topk_idx: Vec<u32> = vec![1, 3, 2, 0];
        let topk_w: Vec<f32> = vec![0.65, 0.35, 0.4, 0.6];

        let mut w13_q2 = Vec::new();
        let mut w13_s = Vec::new();
        let mut w13_z = Vec::new();
        let mut a13 = Vec::new();
        let mut b13 = Vec::new();
        let mut w13_deq_all = Vec::new();

        let mut w2_q2 = Vec::new();
        let mut w2_s = Vec::new();
        let mut w2_z = Vec::new();
        let mut a2 = Vec::new();
        let mut b2 = Vec::new();
        let mut w2_deq_all = Vec::new();

        for e in 0..ne {
            let raw13: Vec<f32> = (0..(2 * inter) * d)
                .map(|i| (((e * 1009 + i * 13) % 71) as f32 - 35.0) * 0.02)
                .collect();
            let q13 = quantize_matrix_q2_eora_cpu(
                &raw13,
                2 * inter,
                d,
                LowBitMode::Q2Asymmetric,
                gs,
                0,
                0,
                rank,
            )
            .expect("q13");
            w13_deq_all.push(dequant_q2_eora_ref(
                &q13.w_q2,
                &q13.w_scales_f16,
                &q13.w_zeros_f16,
                &q13.eora_a_bf16,
                &q13.eora_b_bf16,
                2 * inter,
                d,
                gs,
                rank,
            ));
            w13_q2.extend_from_slice(&q13.w_q2);
            w13_s.extend_from_slice(&q13.w_scales_f16);
            w13_z.extend_from_slice(&q13.w_zeros_f16);
            a13.extend_from_slice(&q13.eora_a_bf16);
            b13.extend_from_slice(&q13.eora_b_bf16);

            let raw2: Vec<f32> = (0..d * inter)
                .map(|i| (((e * 733 + i * 19) % 67) as f32 - 33.0) * 0.02)
                .collect();
            let q2 =
                quantize_matrix_q2_eora_cpu(&raw2, d, inter, LowBitMode::Ternary, gs, 0, 0, rank)
                    .expect("q2");
            w2_deq_all.push(dequant_q2_eora_ref(
                &q2.w_q2,
                &q2.w_scales_f16,
                &q2.w_zeros_f16,
                &q2.eora_a_bf16,
                &q2.eora_b_bf16,
                d,
                inter,
                gs,
                rank,
            ));
            w2_q2.extend_from_slice(&q2.w_q2);
            w2_s.extend_from_slice(&q2.w_scales_f16);
            w2_z.extend_from_slice(&q2.w_zeros_f16);
            a2.extend_from_slice(&q2.eora_a_bf16);
            b2.extend_from_slice(&q2.eora_b_bf16);
        }

        let x_buf = dev.device_buffer_from_slice(&x_bf16).expect("x");
        let idx_buf = dev.device_buffer_from_slice(&topk_idx).expect("idx");
        let w_buf = dev.device_buffer_from_slice(&topk_w).expect("w");
        let w13_q2_buf = dev.device_buffer_from_slice(&w13_q2).expect("w13_q2");
        let w13_s_buf = dev.device_buffer_from_slice(&w13_s).expect("w13_s");
        let w13_z_buf = dev.device_buffer_from_slice(&w13_z).expect("w13_z");
        let a13_buf = dev.device_buffer_from_slice(&a13).expect("a13");
        let b13_buf = dev.device_buffer_from_slice(&b13).expect("b13");
        let w2_q2_buf = dev.device_buffer_from_slice(&w2_q2).expect("w2_q2");
        let w2_s_buf = dev.device_buffer_from_slice(&w2_s).expect("w2_s");
        let w2_z_buf = dev.device_buffer_from_slice(&w2_z).expect("w2_z");
        let a2_buf = dev.device_buffer_from_slice(&a2).expect("a2");
        let b2_buf = dev.device_buffer_from_slice(&b2).expect("b2");

        let eora_tmp = dev
            .alloc_zeroed_buffer(t * tk * rank * 4, Placement::Device)
            .expect("tmp");
        let inter_buf = dev
            .alloc_zeroed_buffer(t * tk * inter * 2, Placement::Host)
            .expect("inter");
        let out_buf = dev
            .alloc_zeroed_buffer(t * d * 4, Placement::Host)
            .expect("out");

        let mut batch = dev.begin_batch().expect("batch");
        ops.moe_q2_eora_gate_up_bf16(
            &mut batch,
            x_buf.view(),
            idx_buf.view(),
            w13_q2_buf.view(),
            w13_s_buf.view(),
            w13_z_buf.view(),
            Some(a13_buf.view()),
            Some(b13_buf.view()),
            Some(eora_tmp.view()),
            inter_buf.view(),
            Q2EoraMoeParams {
                num_tokens: t as u32,
                top_k: tk as u32,
                num_experts: ne as u32,
                out_dim: inter as u32,
                in_dim: d as u32,
                group_size: gs as u32,
                eora_rank: rank as u32,
                mode: 0,
                gate_softcap: 4.0,
                up_softcap: 25.0,
                pad0: 0,
                pad1: 0,
            },
        )
        .expect("gate_up");
        ops.moe_q2_eora_down_f32(
            &mut batch,
            inter_buf.view(),
            idx_buf.view(),
            w_buf.view(),
            w2_q2_buf.view(),
            w2_s_buf.view(),
            w2_z_buf.view(),
            Some(a2_buf.view()),
            Some(b2_buf.view()),
            Some(eora_tmp.view()),
            out_buf.view(),
            Q2EoraMoeParams {
                num_tokens: t as u32,
                top_k: tk as u32,
                num_experts: ne as u32,
                out_dim: d as u32,
                in_dim: inter as u32,
                group_size: gs as u32,
                eora_rank: rank as u32,
                mode: 1,
                gate_softcap: 4.0,
                up_softcap: 25.0,
                pad0: 0,
                pad1: 0,
            },
        )
        .expect("down");
        batch.commit_and_wait().expect("wait");

        let gpu_out: Vec<f32> = out_buf.to_vec().expect("read out");
        let mut max_diff = 0.0_f32;
        for ti in 0..t {
            let mut ref_out = vec![0.0_f32; d];
            for sl in 0..tk {
                let e = topk_idx[ti * tk + sl] as usize;
                let w = topk_w[ti * tk + sl];
                let mut h_inter = vec![0.0_f32; inter];
                for j in 0..inter {
                    let mut g = 0.0_f32;
                    let mut u = 0.0_f32;
                    for c in 0..d {
                        let xv = x_round[ti * d + c];
                        g += xv * w13_deq_all[e][(2 * j) * d + c];
                        u += xv * w13_deq_all[e][(2 * j + 1) * d + c];
                    }
                    h_inter[j] = bf16::from_f32(situ(g, 4.0) * softcap(u, 25.0)).to_f32();
                }
                for h in 0..d {
                    let mut acc = 0.0_f32;
                    for j in 0..inter {
                        acc += h_inter[j] * w2_deq_all[e][h * inter + j];
                    }
                    ref_out[h] += w * acc;
                }
            }
            for h in 0..d {
                max_diff = max_diff.max((gpu_out[ti * d + h] - ref_out[h]).abs());
            }
        }
        assert!(
            max_diff < 5e-3,
            "Fused MoE Q2+EoRA Metal vs CPU reference mismatch: {max_diff}"
        );
    }
}
