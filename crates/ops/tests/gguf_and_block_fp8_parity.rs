//! Cross-backend (CPU & Apple Metal GPU) numerical parity and end-to-end integration tests for
//! Track 1 (`clade:RFC-176`, `clade:DES-602`, `clade:PLAN-148`):
//! - Native GGUF `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_XS` QMV (`M=1`), QMM (`M=3, 7`), and
//!   quantized embedding lookup
//! - `GgufRepo` -> `GgufWeight::from_gguf_repo` -> GPU linear end-to-end roundtrip
//! - 2D `BlockFp8 (128×128)` GEMV/GEMM with non-multiple-of-128 tail blocks
//! - `AWQ` & `GPTQ` repacking into `SharedLinearWeight` + `SharedQuantOps` GPU matmul parity
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use half::{bf16, f16};
use tensa_core::{
    Backend, BlockFp8Weight, CommandList, DeviceBuffer, GgmlType, GgufRepo, Placement,
    dequantize_block_fp8_e4m3_to_f32, dequantize_gguf_bytes_to_f32, quantize_f32_to_block_fp8_e4m3,
};
use tensa_cpu::CpuContext;
use tensa_ops::{
    AwqPackedRef, CpuOpsLibrary, GgufMoeWeight, GgufWeight, GptqPackedRef, GptqZeroOffset,
    SharedGgufMoeOps, SharedGgufOps, repack_awq_to_affine4, repack_gptq_to_affine4,
};

struct DeterministicRng(u64);

impl DeterministicRng {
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

    fn next_byte(&mut self) -> u8 {
        (self.next_u64() >> 24) as u8
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

/// Generates valid, finite packed GGUF block bytes for any of the 5 fused GPU types.
fn make_valid_gguf_weights(ggml_type: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = DeterministicRng::new(seed);
    let bs = ggml_type.block_size().expect("block_size");
    let bb = ggml_type.block_bytes().expect("block_bytes");
    let blocks_per_row = cols / bs;
    let total_blocks = rows * blocks_per_row;
    let mut raw = vec![0_u8; total_blocks * bb];

    for b in 0..total_blocks {
        let dst = &mut raw[b * bb..(b + 1) * bb];
        for byte in dst.iter_mut() {
            *byte = rng.next_byte();
        }
        // Overwrite f16 scale fields with well-conditioned finite small values so BF16 outputs
        // stay cleanly in normal range without overflow or NaN.
        match ggml_type {
            GgmlType::Q8_0 => {
                let d = f16::from_f32(rng.next_f32(0.002, 0.01));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Q4_0 => {
                let d = f16::from_f32(rng.next_f32(0.01, 0.05));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Q3K => {
                let d = f16::from_f32(rng.next_f32(0.0005, 0.002));
                dst[108..110].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Q4K => {
                let d = f16::from_f32(rng.next_f32(0.001, 0.004));
                let dmin = f16::from_f32(rng.next_f32(0.001, 0.004));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
                dst[2..4].copy_from_slice(&dmin.to_le_bytes());
            }
            GgmlType::Q5K => {
                let d = f16::from_f32(rng.next_f32(0.0005, 0.002));
                let dmin = f16::from_f32(rng.next_f32(0.0005, 0.002));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
                dst[2..4].copy_from_slice(&dmin.to_le_bytes());
            }
            GgmlType::Q6K => {
                let d = f16::from_f32(rng.next_f32(0.0005, 0.002));
                dst[208..210].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Iq4Nl => {
                let d = f16::from_f32(rng.next_f32(0.001, 0.004));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Iq4Xs => {
                let d = f16::from_f32(rng.next_f32(0.0002, 0.0008));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
            }
            _ => unreachable!("unsupported test type"),
        }
    }
    raw
}

fn reference_matmul_f32(a_bf16: &[bf16], w_f32: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for rm in 0..m {
        for rn in 0..n {
            let mut acc = 0.0_f32;
            for c in 0..k {
                acc = w_f32[rn * k + c].mul_add(a_bf16[rm * k + c].to_f32(), acc);
            }
            out[rm * n + rn] = acc;
        }
    }
    out
}

fn read_bf16_buf<B: Backend>(buf: &B::Buffer, count: usize) -> Vec<bf16> {
    let bytes = buf.as_bytes().expect("host-visible output buffer");
    bytes[..count * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect()
}

fn assert_bf16_close(label: &str, got: &[bf16], expected: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&g, &e)) in got.iter().zip(expected).enumerate() {
        let gv = g.to_f32();
        let err = (gv - e).abs();
        let tol = abs_tol + rel_tol * e.abs();
        assert!(
            err <= tol,
            "{label} mismatch at {idx}: got={gv}, expected={e}, err={err} > tol={tol}"
        );
    }
}

fn verify_gguf_backend<B: Backend>(dev: &B, ops: &SharedGgufOps<B>, backend_label: &str) {
    let types = [
        (GgmlType::Q8_0, 13, 128),
        (GgmlType::Q4_0, 15, 128),
        (GgmlType::Q3K, 9, 512),
        (GgmlType::Q4K, 11, 512),
        (GgmlType::Q5K, 11, 512),
        (GgmlType::Q6K, 9, 512),
        (GgmlType::Iq4Nl, 13, 128),
        (GgmlType::Iq4Xs, 10, 512),
    ];

    for (ty_idx, &(ty, n, k)) in types.iter().enumerate() {
        let raw = make_valid_gguf_weights(ty, n, k, 0x1000 + ty_idx as u64);
        let w_f32 = dequantize_gguf_bytes_to_f32(ty, &raw, n * k).expect("cpu dequant");
        let w_dev = GgufWeight::from_raw_bytes(dev, &raw, ty, n, k).expect("upload gguf weight");

        // Test both M=1 (QMV) and non-multiple-of-4 M=5 (QMM)
        for &m in &[1_usize, 5_usize] {
            let mut rng = DeterministicRng::new(0x5000 + (ty_idx * 17 + m) as u64);
            let a_bf16: Vec<bf16> = (0..m * k)
                .map(|_| bf16::from_f32(rng.next_f32(-1.0, 1.0)))
                .collect();
            let expected = reference_matmul_f32(&a_bf16, &w_f32, m, n, k);

            let a_buf = dev.device_buffer_from_slice(&a_bf16).expect("upload a");
            let out_buf = dev
                .alloc_zeroed_buffer(m * n * 2, Placement::Host)
                .expect("alloc out");
            let mut batch = dev.begin_batch().expect("begin_batch");
            ops.linear_gguf_bf16(&mut batch, a_buf.view(), w_dev.as_view(), out_buf.view(), m)
                .expect("linear_gguf_bf16");
            batch.commit_and_wait().expect("commit");

            let got = read_bf16_buf::<B>(&out_buf, m * n);
            assert_bf16_close(
                &format!("{backend_label}/{}/M={m}", ty.name()),
                &got,
                &expected,
                2e-2,
                1.5e-2,
            );
        }

        // Test quantized embedding lookup including an out-of-vocab sentinel token
        let token_ids: [u32; 4] = [0, (n - 1) as u32, (n / 2) as u32, (n + 5) as u32];
        let tok_buf = dev
            .device_buffer_from_slice(&token_ids)
            .expect("upload toks");
        let emb_out = dev
            .alloc_zeroed_buffer(token_ids.len() * k * 2, Placement::Host)
            .expect("alloc emb_out");
        let mut batch = dev.begin_batch().expect("begin_batch");
        ops.embed_lookup_gguf_bf16(
            &mut batch,
            tok_buf.view(),
            w_dev.as_view(),
            emb_out.view(),
            token_ids.len(),
        )
        .expect("embed_lookup_gguf_bf16");
        batch.commit_and_wait().expect("commit emb");

        let emb_got = read_bf16_buf::<B>(&emb_out, token_ids.len() * k);
        for (ti, &tok) in token_ids.iter().enumerate() {
            let row_got = &emb_got[ti * k..(ti + 1) * k];
            if (tok as usize) < n {
                let row_exp = &w_f32[(tok as usize) * k..(tok as usize + 1) * k];
                assert_bf16_close(
                    &format!("{backend_label}/embed/{}/tok={tok}", ty.name()),
                    row_got,
                    row_exp,
                    1e-2,
                    1e-2,
                );
            } else {
                assert!(
                    row_got.iter().all(|v| v.to_f32() == 0.0),
                    "{backend_label}/embed/{}: out-of-range token must zero",
                    ty.name()
                );
            }
        }
    }
}

fn verify_gguf_moe_backend<B: Backend>(
    dev: &B,
    moe_ops: &SharedGgufMoeOps<B>,
    backend_label: &str,
) {
    // Test heterogeneous Qwen4 UD-Q4_K_M layout (IQ4_XS gate/up + Q5_K down) AND
    // Q3_K/Q4_K/IQ4_NL/Q8_0
    let configs = [
        (GgmlType::Iq4Xs, GgmlType::Q5K, 6, 256, 256, 3, 2),
        (GgmlType::Q4K, GgmlType::Q6K, 4, 256, 256, 2, 2),
        (GgmlType::Q3K, GgmlType::Q3K, 4, 256, 256, 2, 2),
        (GgmlType::Q8_0, GgmlType::Iq4Nl, 4, 64, 64, 2, 2),
        (GgmlType::Q4_0, GgmlType::Q8_0, 4, 64, 64, 2, 2),
    ];

    for (ci, &(gu_ty, down_ty, num_experts, inter_dim, hidden_dim, num_tokens, top_k)) in
        configs.iter().enumerate()
    {
        let mut rng = DeterministicRng::new(0x9000 + ci as u64);
        let wg_raw = make_valid_gguf_weights(
            gu_ty,
            num_experts * inter_dim,
            hidden_dim,
            0xA000 + ci as u64,
        );
        let wu_raw = make_valid_gguf_weights(
            gu_ty,
            num_experts * inter_dim,
            hidden_dim,
            0xB000 + ci as u64,
        );
        let wd_raw = make_valid_gguf_weights(
            down_ty,
            num_experts * hidden_dim,
            inter_dim,
            0xC000 + ci as u64,
        );

        let wg_f32 =
            dequantize_gguf_bytes_to_f32(gu_ty, &wg_raw, num_experts * inter_dim * hidden_dim)
                .expect("dequant wg");
        let wu_f32 =
            dequantize_gguf_bytes_to_f32(gu_ty, &wu_raw, num_experts * inter_dim * hidden_dim)
                .expect("dequant wu");
        let wd_f32 =
            dequantize_gguf_bytes_to_f32(down_ty, &wd_raw, num_experts * hidden_dim * inter_dim)
                .expect("dequant wd");

        let wg_dev =
            GgufMoeWeight::from_raw_bytes(dev, &wg_raw, gu_ty, num_experts, inter_dim, hidden_dim)
                .expect("upload wg");
        let wu_dev =
            GgufMoeWeight::from_raw_bytes(dev, &wu_raw, gu_ty, num_experts, inter_dim, hidden_dim)
                .expect("upload wu");
        let wd_dev = GgufMoeWeight::from_raw_bytes(
            dev,
            &wd_raw,
            down_ty,
            num_experts,
            hidden_dim,
            inter_dim,
        )
        .expect("upload wd");

        let x_bf16: Vec<bf16> = (0..num_tokens * hidden_dim)
            .map(|_| bf16::from_f32(rng.next_f32(-0.5, 0.5)))
            .collect();
        let slots = num_tokens * top_k;
        let expert_ids: Vec<u32> = (0..slots)
            .map(|s| ((s * 3 + ci) % num_experts) as u32)
            .collect();
        let expert_weights: Vec<f32> = (0..slots).map(|s| 0.3 + 0.2 * (s % top_k) as f32).collect();

        // CPU FP32 reference for Gate+Up SwiGLU -> BF16 inter -> Down Weighted Sum
        let mut inter_ref_bf16 = vec![bf16::from_f32(0.0); slots * inter_dim];
        for slot in 0..slots {
            let tok = slot / top_k;
            let e = expert_ids[slot] as usize;
            for r in 0..inter_dim {
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                let g_base = (e * inter_dim + r) * hidden_dim;
                for c in 0..hidden_dim {
                    let xv = x_bf16[tok * hidden_dim + c].to_f32();
                    g = wg_f32[g_base + c].mul_add(xv, g);
                    u = wu_f32[g_base + c].mul_add(xv, u);
                }
                let silu = g / (1.0 + (-g).exp());
                inter_ref_bf16[slot * inter_dim + r] = bf16::from_f32(silu * u);
            }
        }
        let mut out_ref = vec![0.0_f32; num_tokens * hidden_dim];
        for tok in 0..num_tokens {
            for r in 0..hidden_dim {
                let mut total = 0.0_f32;
                for k in 0..top_k {
                    let slot = tok * top_k + k;
                    let e = expert_ids[slot] as usize;
                    let wt = expert_weights[slot];
                    let d_base = (e * hidden_dim + r) * inter_dim;
                    let mut dot = 0.0_f32;
                    for c in 0..inter_dim {
                        dot = wd_f32[d_base + c]
                            .mul_add(inter_ref_bf16[slot * inter_dim + c].to_f32(), dot);
                    }
                    total = wt.mul_add(dot, total);
                }
                out_ref[tok * hidden_dim + r] = total;
            }
        }

        let x_buf = dev.device_buffer_from_slice(&x_bf16).expect("upload x");
        let ids_buf = dev
            .device_buffer_from_slice(&expert_ids)
            .expect("upload ids");
        let wts_buf = dev
            .device_buffer_from_slice(&expert_weights)
            .expect("upload wts");
        let inter_buf = dev
            .alloc_zeroed_buffer(slots * inter_dim * 2, Placement::Host)
            .expect("alloc inter");
        let out_buf = dev
            .alloc_zeroed_buffer(num_tokens * hidden_dim * 2, Placement::Host)
            .expect("alloc out");

        let mut batch = dev.begin_batch().expect("begin_batch moe");
        moe_ops
            .moe_gate_up_swiglu_bf16(
                &mut batch,
                x_buf.view(),
                ids_buf.view(),
                wg_dev.as_view(),
                wu_dev.as_view(),
                inter_buf.view(),
                num_tokens,
                top_k,
            )
            .expect("moe_gate_up_swiglu_bf16");
        batch.barrier().expect("barrier");
        moe_ops
            .moe_down_weighted_sum_bf16(
                &mut batch,
                inter_buf.view(),
                ids_buf.view(),
                wts_buf.view(),
                wd_dev.as_view(),
                out_buf.view(),
                num_tokens,
                top_k,
            )
            .expect("moe_down_weighted_sum_bf16");
        batch.commit_and_wait().expect("commit moe");

        let got = read_bf16_buf::<B>(&out_buf, num_tokens * hidden_dim);
        assert_bf16_close(
            &format!("{backend_label}/MoE/{}+{}", gu_ty.name(), down_ty.name()),
            &got,
            &out_ref,
            3e-2,
            2e-2,
        );
    }
}

fn verify_block_fp8_backend<B: Backend>(dev: &B, ops: &SharedGgufOps<B>, backend_label: &str) {
    // Non-multiple-of-128 dimensions on both axes -> 2x3 scale_inv grid
    let (n, k) = (192, 320);
    let mut rng = DeterministicRng::new(0xBEEF);
    let w_src: Vec<f32> = (0..n * k)
        .map(|i| {
            let gain = if i / k >= 128 && i % k >= 256 {
                3.0
            } else {
                0.25
            };
            gain * rng.next_f32(-1.0, 1.0)
        })
        .collect();
    let (w_fp8, scale_inv) =
        quantize_f32_to_block_fp8_e4m3(&w_src, n, k, 128, 128).expect("quantize block_fp8");
    let w_ref = dequantize_block_fp8_e4m3_to_f32(&w_fp8, &scale_inv, n, k, 128, 128)
        .expect("dequantize block_fp8");
    let w_dev = BlockFp8Weight::from_slices(dev, &w_fp8, &scale_inv, n, k, 128, 128)
        .expect("upload block_fp8");

    for &m in &[1_usize, 5_usize] {
        let a_bf16: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(rng.next_f32(-1.0, 1.0)))
            .collect();
        let expected = reference_matmul_f32(&a_bf16, &w_ref, m, n, k);
        let a_buf = dev.device_buffer_from_slice(&a_bf16).expect("upload a");
        let out_buf = dev
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("alloc out");
        let mut batch = dev.begin_batch().expect("begin_batch");
        ops.linear_block_fp8_bf16(&mut batch, a_buf.view(), w_dev.as_view(), out_buf.view(), m)
            .expect("linear_block_fp8_bf16");
        batch.commit_and_wait().expect("commit");

        let got = read_bf16_buf::<B>(&out_buf, m * n);
        assert_bf16_close(
            &format!("{backend_label}/BlockFp8/M={m}"),
            &got,
            &expected,
            2e-2,
            1.5e-2,
        );
    }
}

fn build_single_tensor_gguf(tname: &str, n: usize, k: usize, ty: GgmlType, raw: &[u8]) -> Vec<u8> {
    let mut gguf_file = Vec::new();
    gguf_file.extend_from_slice(b"GGUF");
    gguf_file.extend_from_slice(&3_u32.to_le_bytes());
    gguf_file.extend_from_slice(&1_u64.to_le_bytes());
    gguf_file.extend_from_slice(&0_u64.to_le_bytes());
    gguf_file.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    gguf_file.extend_from_slice(tname.as_bytes());
    gguf_file.extend_from_slice(&2_u32.to_le_bytes());
    gguf_file.extend_from_slice(&(k as u64).to_le_bytes());
    gguf_file.extend_from_slice(&(n as u64).to_le_bytes());
    gguf_file.extend_from_slice(&ty.as_u32().to_le_bytes());
    gguf_file.extend_from_slice(&0_u64.to_le_bytes());
    while gguf_file.len() % 32 != 0 {
        gguf_file.push(0);
    }
    gguf_file.extend_from_slice(raw);
    gguf_file
}

#[test]
fn test_should_match_cpu_gguf_and_block_fp8_kernels_against_fp32_reference() {
    use std::io::Write;

    let dev = CpuContext::open().expect("open CpuContext");
    let lib = CpuOpsLibrary::load();
    let ops = SharedGgufOps::<CpuContext>::from_library(lib.library()).expect("load SharedGgufOps");
    let moe_ops =
        SharedGgufMoeOps::<CpuContext>::from_library(lib.library()).expect("load SharedGgufMoeOps");
    verify_gguf_backend(&dev, &ops, "CPU");
    verify_gguf_moe_backend(&dev, &moe_ops, "CPU");
    verify_block_fp8_backend(&dev, &ops, "CPU");

    // Cross-platform GgufRepo -> GgufWeight::from_gguf_repo -> CPU Q4_K roundtrip
    let (n, k) = (8, 256);
    let tname = "blk.0.ffn_down.weight";
    let raw_q4k = make_valid_gguf_weights(GgmlType::Q4K, n, k, 0xCAFE);
    let gguf_file = build_single_tensor_gguf(tname, n, k, GgmlType::Q4K, &raw_q4k);
    let path = std::env::temp_dir().join(format!(
        "tensa_gguf_q4k_cpu_e2e_{}.gguf",
        std::process::id()
    ));
    std::fs::File::create(&path)
        .expect("create")
        .write_all(&gguf_file)
        .expect("write");
    let repo = GgufRepo::open_file(&path).expect("open GgufRepo");
    let w_cpu = GgufWeight::from_gguf_repo(&dev, &repo, tname).expect("from_gguf_repo");
    let (_, w_ref) = repo.load_f32_vec(tname).expect("load_f32_vec");
    drop(repo);
    let _ = std::fs::remove_file(&path);

    let mut rng = DeterministicRng::new(0x7777);
    let a_bf16: Vec<bf16> = (0..k)
        .map(|_| bf16::from_f32(rng.next_f32(-1.0, 1.0)))
        .collect();
    let expected = reference_matmul_f32(&a_bf16, &w_ref, 1, n, k);
    let a_buf = dev.device_buffer_from_slice(&a_bf16).expect("upload a");
    let out_buf = dev
        .alloc_zeroed_buffer(n * 2, Placement::Host)
        .expect("alloc out");
    let mut batch = dev.begin_batch().expect("begin_batch");
    ops.linear_gguf_bf16(&mut batch, a_buf.view(), w_cpu.as_view(), out_buf.view(), 1)
        .expect("linear_gguf_bf16");
    batch.commit_and_wait().expect("commit");
    let got = read_bf16_buf::<CpuContext>(&out_buf, n);
    assert_bf16_close("CPU/GgufRepo/Q4_K", &got, &expected, 2e-2, 1.5e-2);

    // Cross-platform AWQ & GPTQ repack smoke into SharedLinearWeight<CpuContext>
    let (out_dim, in_dim, group_size) = (16, 64, 32);
    let num_groups = in_dim / group_size;
    let n_words = out_dim / 8;
    let k_words = in_dim / 8;
    let scales = vec![0.0625_f32; num_groups * out_dim];
    let qzeros = vec![0x7777_7777_u32; num_groups * n_words];
    let awq_w = vec![0x1234_5678_u32; in_dim * n_words];
    let gptq_w = vec![0x8765_4321_u32; k_words * out_dim];
    let r_awq = repack_awq_to_affine4(&AwqPackedRef {
        qweight: &awq_w,
        qzeros: &qzeros,
        scales: &scales,
        out_dim,
        in_dim,
        group_size,
    })
    .expect("repack awq");
    assert_eq!(
        r_awq
            .into_shared_linear_weight(&dev, false)
            .expect("awq upload")
            .dims(),
        (out_dim, in_dim)
    );
    let r_gptq = repack_gptq_to_affine4(&GptqPackedRef {
        qweight: &gptq_w,
        qzeros: &qzeros,
        scales: &scales,
        g_idx: None,
        out_dim,
        in_dim,
        group_size,
        zero_offset: GptqZeroOffset::PlusOne,
    })
    .expect("repack gptq");
    assert_eq!(
        r_gptq
            .into_shared_linear_weight(&dev, false)
            .expect("gptq upload")
            .dims(),
        (out_dim, in_dim)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_metal_gpu_gguf_block_fp8_and_awq_gptq_against_reference() {
    use std::{io::Write, sync::Arc};

    use tensa_metal::MetalContext;
    use tensa_ops::{SharedQuantOps, metal::SharedOpsLibrary};

    let dev = Arc::new(MetalContext::open().expect("open MetalContext"));
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load Metal SharedOpsLibrary");
    let gguf_ops = SharedGgufOps::<MetalContext>::from_library(lib.library())
        .expect("load Metal SharedGgufOps");
    let moe_ops = SharedGgufMoeOps::<MetalContext>::from_library(lib.library())
        .expect("load Metal SharedGgufMoeOps");

    // 1. All 8 GGUF types (Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) QMV/QMM/Embed + 3D
    //    MoE on real Metal GPU
    verify_gguf_backend(dev.as_ref(), &gguf_ops, "Metal");
    verify_gguf_moe_backend(dev.as_ref(), &moe_ops, "Metal");

    // 2. 2D Block-FP8 (128x128) non-multiple tail blocks on real Metal GPU
    verify_block_fp8_backend(dev.as_ref(), &gguf_ops, "Metal");

    // 3. End-to-end GgufRepo on disk -> GgufWeight::from_gguf_repo -> Metal GPU Q4_K matmul
    let (n, k) = (8, 256);
    let raw_q4k = make_valid_gguf_weights(GgmlType::Q4K, n, k, 0xCAFE);
    let mut gguf_file = Vec::new();
    gguf_file.extend_from_slice(b"GGUF");
    gguf_file.extend_from_slice(&3_u32.to_le_bytes());
    gguf_file.extend_from_slice(&1_u64.to_le_bytes()); // 1 tensor
    gguf_file.extend_from_slice(&0_u64.to_le_bytes()); // 0 metadata
    let tname = "blk.0.ffn_down.weight";
    gguf_file.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    gguf_file.extend_from_slice(tname.as_bytes());
    gguf_file.extend_from_slice(&2_u32.to_le_bytes());
    gguf_file.extend_from_slice(&(k as u64).to_le_bytes()); // ne0 = K
    gguf_file.extend_from_slice(&(n as u64).to_le_bytes()); // ne1 = N
    gguf_file.extend_from_slice(&GgmlType::Q4K.as_u32().to_le_bytes());
    gguf_file.extend_from_slice(&0_u64.to_le_bytes());
    while gguf_file.len() % 32 != 0 {
        gguf_file.push(0);
    }
    gguf_file.extend_from_slice(&raw_q4k);

    let path = std::env::temp_dir().join(format!("tensa_gguf_q4k_e2e_{}.gguf", std::process::id()));
    std::fs::File::create(&path)
        .expect("create")
        .write_all(&gguf_file)
        .expect("write");

    let repo = GgufRepo::open_file(&path).expect("open GgufRepo");
    let w_gpu = GgufWeight::from_gguf_repo(dev.as_ref(), &repo, tname).expect("from_gguf_repo");
    let (_, w_ref) = repo.load_f32_vec(tname).expect("load_f32_vec");
    drop(repo);
    let _ = std::fs::remove_file(&path);

    let mut rng = DeterministicRng::new(0x7777);
    let a_bf16: Vec<bf16> = (0..k)
        .map(|_| bf16::from_f32(rng.next_f32(-1.0, 1.0)))
        .collect();
    let expected = reference_matmul_f32(&a_bf16, &w_ref, 1, n, k);
    let a_buf = dev.device_buffer_from_slice(&a_bf16).expect("upload a");
    let out_buf = dev
        .alloc_zeroed_buffer(n * 2, Placement::Host)
        .expect("alloc out");
    let mut batch = dev.begin_batch().expect("begin_batch");
    gguf_ops
        .linear_gguf_bf16(&mut batch, a_buf.view(), w_gpu.as_view(), out_buf.view(), 1)
        .expect("linear_gguf_bf16");
    batch.commit_and_wait().expect("commit");
    let got = read_bf16_buf::<MetalContext>(&out_buf, n);
    assert_bf16_close("Metal/GgufRepo/Q4_K", &got, &expected, 2e-2, 1.5e-2);

    // 4. End-to-end AWQ + GPTQ -> SharedLinearWeight -> SharedQuantOps Metal GPU matmul
    let quant_ops = SharedQuantOps::<MetalContext>::from_library(dev.as_ref(), lib.library())
        .expect("load SharedQuantOps");
    let (out_dim, in_dim, group_size) = (32, 128, 64);
    let num_groups = in_dim / group_size;
    let n_words = out_dim / 8;
    let k_words = in_dim / 8;
    let awq_order = [0_usize, 2, 4, 6, 1, 3, 5, 7];

    let mut qweight_awq = vec![0_u32; in_dim * n_words];
    let mut qzeros_awq = vec![0_u32; num_groups * n_words];
    let mut scales_awq = vec![0.0_f32; num_groups * out_dim];
    let mut w_awq_ref = vec![0.0_f32; out_dim * in_dim];

    for g in 0..num_groups {
        for col in 0..out_dim {
            scales_awq[g * out_dim + col] = 0.03125 * ((g + col % 4 + 1) as f32);
        }
        for nw in 0..n_words {
            let mut zw = 0_u32;
            for (slot, &co) in awq_order.iter().enumerate() {
                let z = ((g + nw + co) % 9 + 3) as u32;
                zw |= z << (slot * 4);
            }
            qzeros_awq[g * n_words + nw] = zw;
        }
    }
    for row_k in 0..in_dim {
        let g = row_k / group_size;
        for nw in 0..n_words {
            let mut ww = 0_u32;
            for (slot, &co) in awq_order.iter().enumerate() {
                let col = nw * 8 + co;
                let q = ((row_k * 3 + col * 5) % 16) as u32;
                ww |= q << (slot * 4);
                let z = ((g + nw + co) % 9 + 3) as f32;
                w_awq_ref[col * in_dim + row_k] = (q as f32 - z) * scales_awq[g * out_dim + col];
            }
            qweight_awq[row_k * n_words + nw] = ww;
        }
    }

    let repacked_awq = repack_awq_to_affine4(&AwqPackedRef {
        qweight: &qweight_awq,
        qzeros: &qzeros_awq,
        scales: &scales_awq,
        out_dim,
        in_dim,
        group_size,
    })
    .expect("repack awq");
    let lin_awq = repacked_awq
        .into_shared_linear_weight(dev.as_ref(), true)
        .expect("upload awq linear");

    let a_awq: Vec<bf16> = (0..in_dim)
        .map(|_| bf16::from_f32(rng.next_f32(-1.0, 1.0)))
        .collect();
    let exp_awq = reference_matmul_f32(&a_awq, &w_awq_ref, 1, out_dim, in_dim);
    let a_awq_buf = dev.device_buffer_from_slice(&a_awq).expect("upload a_awq");
    let out_awq_buf = dev
        .alloc_zeroed_buffer(out_dim * 2, Placement::Host)
        .expect("alloc out_awq");
    let mut batch = dev.begin_batch().expect("begin_batch awq");
    lin_awq
        .linear_bf16_with(
            &mut batch,
            &quant_ops,
            a_awq_buf.view(),
            out_awq_buf.view(),
            1,
            |_, _, _, _, _, _, _| unreachable!("AWQ repacks to quantized weight"),
        )
        .expect("awq linear_bf16");
    batch.commit_and_wait().expect("commit awq");
    let got_awq = read_bf16_buf::<MetalContext>(&out_awq_buf, out_dim);
    assert_bf16_close("Metal/AWQ->Affine4", &got_awq, &exp_awq, 5e-2, 2e-2);

    // GPTQ v1 (+1 zero offset) end-to-end check
    let mut qweight_gptq = vec![0_u32; k_words * out_dim];
    let mut qzeros_gptq = vec![0_u32; num_groups * n_words];
    let mut w_gptq_ref = vec![0.0_f32; out_dim * in_dim];
    for g in 0..num_groups {
        for nw in 0..n_words {
            let mut zw = 0_u32;
            for slot in 0..8 {
                let raw_z = ((g + nw + slot) % 8 + 2) as u32;
                zw |= raw_z << (slot * 4);
            }
            qzeros_gptq[g * n_words + nw] = zw;
        }
    }
    for kw in 0..k_words {
        for col in 0..out_dim {
            let mut ww = 0_u32;
            for slot in 0..8 {
                let row_k = kw * 8 + slot;
                let g = row_k / group_size;
                let q = ((row_k * 7 + col) % 16) as u32;
                ww |= q << (slot * 4);
                let z = (((g + (col / 8) + (col % 8)) % 8 + 2) + 1) as f32;
                w_gptq_ref[col * in_dim + row_k] = (q as f32 - z) * scales_awq[g * out_dim + col];
            }
            qweight_gptq[kw * out_dim + col] = ww;
        }
    }
    let repacked_gptq = repack_gptq_to_affine4(&GptqPackedRef {
        qweight: &qweight_gptq,
        qzeros: &qzeros_gptq,
        scales: &scales_awq,
        g_idx: None,
        out_dim,
        in_dim,
        group_size,
        zero_offset: GptqZeroOffset::PlusOne,
    })
    .expect("repack gptq");
    let lin_gptq = repacked_gptq
        .into_shared_linear_weight(dev.as_ref(), true)
        .expect("upload gptq linear");
    let exp_gptq = reference_matmul_f32(&a_awq, &w_gptq_ref, 1, out_dim, in_dim);
    let mut batch = dev.begin_batch().expect("begin_batch gptq");
    lin_gptq
        .linear_bf16_with(
            &mut batch,
            &quant_ops,
            a_awq_buf.view(),
            out_awq_buf.view(),
            1,
            |_, _, _, _, _, _, _| unreachable!("GPTQ repacks to quantized weight"),
        )
        .expect("gptq linear_bf16");
    batch.commit_and_wait().expect("commit gptq");
    let got_gptq = read_bf16_buf::<MetalContext>(&out_awq_buf, out_dim);
    assert_bf16_close("Metal/GPTQ->Affine4", &got_gptq, &exp_gptq, 5e-2, 2e-2);
}
