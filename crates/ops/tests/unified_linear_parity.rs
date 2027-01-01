//! Cross-backend (CPU, Apple Metal, NVIDIA CUDA) numerical parity tests for the unified all-format
//! [`tensa_ops::SharedLinearWeight`] (`Bf16`, `Quant` MLX affine Q4/Q8, `Marlin` Q4/Q8,
//! `BlockFp8`, `NvFp4`, `Gguf` Q8_0/Q4_K/Q6_K/IQ4_NL/IQ4_XS) and zero-overhead
//! [`tensa_ops::RuntimeLoraOverlay`] (`W@x + scale * B@(A@x)`).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::unwrap_used
)]

#[cfg(any(feature = "cuda", target_os = "macos"))]
mod common;

use half::{bf16, f16};
use tensa_core::{
    Backend, BlockFp8Weight, CommandList, DeviceBuffer, GgmlType, Placement,
    dequantize_block_fp8_e4m3_to_f32, dequantize_gguf_bytes_to_f32, f8e4m3_to_f32,
    quantize_bf16_mlx_affine, quantize_f32_to_block_fp8_e4m3,
};
use tensa_ops::{
    GgufWeight, LoadTimeQuantBits, MarlinAffineWeight, NvfpWeight, RuntimeLoraOverlay,
    SharedLinearWeight, UnifiedLinearOps,
};

struct DetRng(u64);

impl DetRng {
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

    fn f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn read_bf16_vec<B: Backend>(buf: &B::Buffer, count: usize) -> Vec<f32> {
    let raw = buf.to_vec().expect("read bf16 output");
    raw[..count * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

fn ref_matmul_f32(a_bf16: &[bf16], w_f32: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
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

#[allow(clippy::too_many_arguments)]
fn ref_add_lora_f32(
    base: &[f32],
    x_bf16: &[bf16],
    a_f32: &[f32],
    b_f32: &[f32],
    m: usize,
    n: usize,
    k: usize,
    r: usize,
    scale: f32,
) -> Vec<f32> {
    let mut low = vec![0.0_f32; m * r];
    for rm in 0..m {
        for rr in 0..r {
            let mut acc = 0.0_f32;
            for c in 0..k {
                acc = a_f32[rr * k + c].mul_add(x_bf16[rm * k + c].to_f32(), acc);
            }
            low[rm * r + rr] = acc * scale;
        }
    }
    let mut out = base.to_vec();
    for rm in 0..m {
        for rn in 0..n {
            let mut acc = 0.0_f32;
            for rr in 0..r {
                acc = b_f32[rn * r + rr].mul_add(low[rm * r + rr], acc);
            }
            out[rm * n + rn] += acc;
        }
    }
    out
}

fn dequant_mlx_affine_f32(
    w_q: &[u8],
    scales: &[bf16],
    biases: &[bf16],
    out_dim: usize,
    in_dim: usize,
    bits: u32,
    group_size: u32,
) -> Vec<f32> {
    let gs = group_size as usize;
    let groups = in_dim / gs;
    let mask = (1u32 << bits) - 1;
    let vals_per_u32 = 32 / bits as usize;
    let words_per_row = in_dim / vals_per_u32;
    let words: Vec<u32> = w_q
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let mut out = vec![0.0_f32; out_dim * in_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let word = words[r * words_per_row + c / vals_per_u32];
            let shift = (c % vals_per_u32) * (bits as usize);
            let q = ((word >> shift) & mask) as f32;
            let g = c / gs;
            let s = scales[r * groups + g].to_f32();
            let b = biases[r * groups + g].to_f32();
            out[r * in_dim + c] = q.mul_add(s, b);
        }
    }
    out
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn make_valid_nvfp4(n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>, f32, Vec<f32>) {
    let mut rng = DetRng::new(seed);
    let pk_cols = k / 2;
    let sc_cols = k / 16;
    let mut packed = vec![0u8; n * pk_cols];
    for b in &mut packed {
        *b = rng.next_byte();
    }
    // Use well-conditioned positive E4M3 scales (exponent 3..=6 -> 0.0625..=0.5).
    let mut scales = vec![0u8; n * sc_cols];
    for s in &mut scales {
        let e4 = 3u8 + (rng.next_byte() % 4);
        let m3 = rng.next_byte() & 0x07;
        *s = (e4 << 3) | m3;
    }
    let outer_scale = 0.05_f32;
    let mut w_f32 = vec![0.0_f32; n * k];
    for r in 0..n {
        for c in 0..k {
            let byte = packed[r * pk_cols + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let sc = f8e4m3_to_f32(scales[r * sc_cols + c / 16]);
            w_f32[r * k + c] = E2M1_LUT[nib as usize] * sc * outer_scale;
        }
    }
    (packed, scales, outer_scale, w_f32)
}

fn make_valid_gguf(ggml_type: GgmlType, n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let mut rng = DetRng::new(seed);
    let bs = ggml_type.block_size().expect("block_size");
    let bb = ggml_type.block_bytes().expect("block_bytes");
    let blocks = n * (k / bs);
    let mut raw = vec![0u8; blocks * bb];
    for b in 0..blocks {
        let dst = &mut raw[b * bb..(b + 1) * bb];
        for byte in dst.iter_mut() {
            *byte = rng.next_byte();
        }
        match ggml_type {
            GgmlType::Q8_0 => {
                let d = f16::from_f32(rng.f32_range(0.002, 0.008));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Q4K => {
                let d = f16::from_f32(rng.f32_range(0.001, 0.003));
                let dmin = f16::from_f32(rng.f32_range(0.001, 0.003));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
                dst[2..4].copy_from_slice(&dmin.to_le_bytes());
            }
            GgmlType::Q6K => {
                let d = f16::from_f32(rng.f32_range(0.0005, 0.0015));
                dst[208..210].copy_from_slice(&d.to_le_bytes());
            }
            GgmlType::Iq4Nl => {
                let d = f16::from_f32(rng.f32_range(0.001, 0.004));
                dst[0..2].copy_from_slice(&d.to_le_bytes());
            }
            _ => unreachable!("unexpected ggml_type"),
        }
    }
    let w_f32 = dequantize_gguf_bytes_to_f32(ggml_type, &raw, n * k).expect("dequant gguf");
    (raw, w_f32)
}

fn assert_close(label: &str, got: &[f32], expected: &[f32], abs_tol: f32, rel_tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&g, &e)) in got.iter().zip(expected).enumerate() {
        let err = (g - e).abs();
        let tol = abs_tol + rel_tol * e.abs();
        assert!(
            err <= tol,
            "{label} mismatch at {idx}: got={g}, expected={e}, err={err} > tol={tol}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_and_verify_case<B: Backend>(
    dev: &B,
    ops: &UnifiedLinearOps<'_, B>,
    weight: &SharedLinearWeight<B>,
    w_f32: &[f32],
    m_list: &[usize],
    label: &str,
    abs_tol: f32,
    rel_tol: f32,
    check_lora: bool,
) {
    let (n, k) = weight.dims();
    assert_eq!(w_f32.len(), n * k);

    let rank = 8_usize;
    let lora_scale = 0.5_f32;
    let mut lrng = DetRng::new(0xA11C_E001);
    let lora_a_bf16: Vec<bf16> = (0..rank * k)
        .map(|_| bf16::from_f32(lrng.f32_range(-0.12, 0.12)))
        .collect();
    let lora_b_bf16: Vec<bf16> = (0..n * rank)
        .map(|_| bf16::from_f32(lrng.f32_range(-0.12, 0.12)))
        .collect();
    let lora_a_f32: Vec<f32> = lora_a_bf16.iter().map(|v| v.to_f32()).collect();
    let lora_b_f32: Vec<f32> = lora_b_bf16.iter().map(|v| v.to_f32()).collect();
    let overlay =
        RuntimeLoraOverlay::from_f32_slices(dev, &lora_a_f32, &lora_b_f32, n, k, rank, lora_scale)
            .expect("upload RuntimeLoraOverlay");

    for &m in m_list {
        let mut xrng = DetRng::new(0xBEEF_0000 + (m as u64) * 31);
        let x_bf16: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(xrng.f32_range(-0.5, 0.5)))
            .collect();
        let x_buf = dev.device_buffer_from_slice(&x_bf16).expect("upload x");
        let out_buf = dev
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("alloc out");

        // 1. Base forward (no LoRA)
        let mut batch = dev.begin_batch().expect("begin_batch");
        weight
            .encode_forward_bf16(&mut batch, ops, x_buf.view(), out_buf.view(), m)
            .expect("encode_forward_bf16");
        batch.commit_and_wait().expect("commit base");

        let got_base = read_bf16_vec::<B>(&out_buf, m * n);
        let exp_base = ref_matmul_f32(&x_bf16, w_f32, m, n, k);
        assert_close(
            &format!("{label}/base/M={m}"),
            &got_base,
            &exp_base,
            abs_tol,
            rel_tol,
        );

        // 2. Non-LoRA fast path via encode_forward_bf16_with_lora(..., None, None) must match
        //    bit-for-bit.
        let out_none = dev
            .alloc_zeroed_buffer(m * n * 2, Placement::Host)
            .expect("alloc out_none");
        let mut batch = dev.begin_batch().expect("begin_batch");
        weight
            .encode_forward_bf16_with_lora(
                &mut batch,
                ops,
                x_buf.view(),
                out_none.view(),
                m,
                None,
                None,
            )
            .expect("encode_forward_bf16_with_lora(None)");
        batch.commit_and_wait().expect("commit none");
        assert_eq!(
            read_bf16_vec::<B>(&out_none, m * n),
            got_base,
            "{label}/lora=None must match base bit-for-bit"
        );

        if check_lora {
            let scratch_bytes = overlay.required_scratch_bytes(ops, m);
            let scratch_buf = dev
                .alloc_zeroed_buffer(scratch_bytes.max(64), Placement::Device)
                .expect("alloc lora scratch");
            let out_lora = dev
                .alloc_zeroed_buffer(m * n * 2, Placement::Host)
                .expect("alloc out_lora");

            let mut batch = dev.begin_batch().expect("begin_batch");
            weight
                .encode_forward_bf16_with_lora(
                    &mut batch,
                    ops,
                    x_buf.view(),
                    out_lora.view(),
                    m,
                    Some(&overlay),
                    Some(scratch_buf.view()),
                )
                .expect("encode_forward_bf16_with_lora(Some)");
            batch.commit_and_wait().expect("commit lora");

            let got_lora = read_bf16_vec::<B>(&out_lora, m * n);
            let exp_lora = ref_add_lora_f32(
                &exp_base,
                &x_bf16,
                &lora_a_f32,
                &lora_b_f32,
                m,
                n,
                k,
                rank,
                lora_scale,
            );
            assert_close(
                &format!("{label}/lora/M={m}"),
                &got_lora,
                &exp_lora,
                abs_tol.max(1e-2),
                rel_tol.max(1.5e-2),
            );
        }
    }
}

#[cfg(feature = "cpu")]
#[test]
fn unified_linear_parity_cpu_bf16_mlx_block_fp8_gguf_and_lora() {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;
    use tensa_ops::{CpuOpsLibrary, SharedGgufOps, TrainBackend};

    let dev = Arc::new(CpuContext::new());
    let train = dev.load_train_ops().expect("load cpu train ops");
    let lib = CpuOpsLibrary::load();
    let gguf_ops = SharedGgufOps::from_library(lib.library()).expect("load cpu gguf ops");
    let ops = UnifiedLinearOps::from_train(&train).with_gguf(&gguf_ops);

    let (n, k) = (32_usize, 128_usize);
    let mut rng = DetRng::new(0x0C0F_FEE1);
    let w_raw: Vec<f32> = (0..n * k).map(|_| rng.f32_range(-0.25, 0.25)).collect();
    let w_bf16_bytes = to_bf16_bytes(&w_raw);
    let w_bf16_f32: Vec<f32> = w_raw.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();

    // 1. Bf16 + RuntimeLoraOverlay
    let bf16_w = SharedLinearWeight::from_bf16_bytes(
        dev.as_ref(),
        &w_bf16_bytes,
        n,
        k,
        LoadTimeQuantBits::None,
        false,
    )
    .expect("bf16 weight");
    run_and_verify_case(
        dev.as_ref(),
        &ops,
        &bf16_w,
        &w_bf16_f32,
        &[1, 5],
        "cpu/Bf16",
        1e-2,
        1e-2,
        true,
    );

    // 2. MLX affine Q4 & Q8
    for (bits, tag) in [(4u32, "Q4"), (8u32, "Q8")] {
        let (wq, scales, biases) =
            quantize_bf16_mlx_affine(&w_bf16_bytes, n, k, bits, 64).expect("mlx quant");
        let w_deq = dequant_mlx_affine_f32(&wq, &scales, &biases, n, k, bits, 64);
        let q_w = SharedLinearWeight::from_bf16_bytes(
            dev.as_ref(),
            &w_bf16_bytes,
            n,
            k,
            if bits == 4 {
                LoadTimeQuantBits::Q4
            } else {
                LoadTimeQuantBits::Q8
            },
            false,
        )
        .expect("mlx weight");
        run_and_verify_case(
            dev.as_ref(),
            &ops,
            &q_w,
            &w_deq,
            &[1, 5],
            &format!("cpu/Mlx{tag}"),
            1e-2,
            1.5e-2,
            true,
        );
    }

    // 3. BlockFp8 (128x128 with non-multiple tail blocks)
    let (fn_n, fn_k) = (150_usize, 192_usize);
    let fp8_src: Vec<f32> = (0..fn_n * fn_k).map(|_| rng.f32_range(-0.2, 0.2)).collect();
    let (w_fp8, scale_inv) =
        quantize_f32_to_block_fp8_e4m3(&fp8_src, fn_n, fn_k, 128, 128).expect("quant fp8");
    let fp8_deq = dequantize_block_fp8_e4m3_to_f32(&w_fp8, &scale_inv, fn_n, fn_k, 128, 128)
        .expect("dequant fp8");
    let fp8_w = SharedLinearWeight::from_block_fp8(
        BlockFp8Weight::from_slices(dev.as_ref(), &w_fp8, &scale_inv, fn_n, fn_k, 128, 128)
            .expect("upload fp8"),
    );
    run_and_verify_case(
        dev.as_ref(),
        &ops,
        &fp8_w,
        &fp8_deq,
        &[1, 4],
        "cpu/BlockFp8",
        1e-2,
        1.5e-2,
        true,
    );

    // 4. Gguf (Q8_0, Q4_K, Q6_K, IQ4_NL)
    for (idx, &(ty, gn, gk)) in [
        (GgmlType::Q8_0, 16, 128),
        (GgmlType::Q4K, 16, 256),
        (GgmlType::Q6K, 16, 256),
        (GgmlType::Iq4Nl, 16, 128),
    ]
    .iter()
    .enumerate()
    {
        let (raw, w_deq) = make_valid_gguf(ty, gn, gk, 0x777 + idx as u64);
        let g_w = SharedLinearWeight::from_gguf(
            GgufWeight::from_raw_bytes(dev.as_ref(), &raw, ty, gn, gk).expect("upload gguf"),
        );
        run_and_verify_case(
            dev.as_ref(),
            &ops,
            &g_w,
            &w_deq,
            &[1, 5],
            &format!("cpu/Gguf-{}", ty.name()),
            1e-2,
            1.5e-2,
            true,
        );
    }
}

#[cfg(any(feature = "cuda", target_os = "macos"))]
fn verify_gpu_all_formats(backend_label: &str) {
    use tensa_ops::{
        ActivationDType, SharedDenseBf16Ops, SharedGgufOps, SharedInferOps, SharedNvfpOps,
        SharedQuantOps,
    };

    let Some(dev) = common::try_new_ctx() else {
        return;
    };
    let lib = common::SharedOpsLibrary::load(std::sync::Arc::clone(&dev)).expect("load ops lib");
    let dense =
        SharedDenseBf16Ops::from_library(dev.as_ref(), lib.library()).expect("SharedDenseBf16Ops");
    let quant = SharedQuantOps::from_library(dev.as_ref(), lib.library()).expect("SharedQuantOps");
    let nvfp = SharedNvfpOps::from_library(dev.as_ref(), lib.library()).expect("SharedNvfpOps");
    let gguf = SharedGgufOps::from_library(lib.library()).expect("SharedGgufOps");
    let infer =
        SharedInferOps::from_library(lib.library(), ActivationDType::Bf16).expect("SharedInferOps");

    let ops_fused_lora = UnifiedLinearOps::new(&dense, &quant)
        .with_nvfp(&nvfp)
        .with_gguf(&gguf)
        .with_infer(&infer);
    let ops_dense_lora = UnifiedLinearOps::new(&dense, &quant)
        .with_nvfp(&nvfp)
        .with_gguf(&gguf);

    let (n, k) = (64_usize, 128_usize);
    let mut rng = DetRng::new(0x5EED_CAFE);
    let w_raw: Vec<f32> = (0..n * k).map(|_| rng.f32_range(-0.2, 0.2)).collect();
    let w_bf16_bytes = to_bf16_bytes(&w_raw);
    let w_bf16_f32: Vec<f32> = w_raw.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();

    // 1. Bf16 (both fused SharedInferOps LoRA and dense fallback LoRA)
    let bf16_w = SharedLinearWeight::from_bf16_bytes(
        dev.as_ref(),
        &w_bf16_bytes,
        n,
        k,
        LoadTimeQuantBits::None,
        false,
    )
    .expect("bf16");
    run_and_verify_case(
        dev.as_ref(),
        &ops_fused_lora,
        &bf16_w,
        &w_bf16_f32,
        &[1, 5, 17],
        &format!("{backend_label}/Bf16-fused-lora"),
        1e-2,
        1e-2,
        true,
    );
    run_and_verify_case(
        dev.as_ref(),
        &ops_dense_lora,
        &bf16_w,
        &w_bf16_f32,
        &[1, 5],
        &format!("{backend_label}/Bf16-dense-lora"),
        1e-2,
        1e-2,
        true,
    );

    // 2. MLX affine Q4 & Q8 (non-Marlin)
    for (bits, tag) in [(4u32, "Q4"), (8u32, "Q8")] {
        let (wq, scales, biases) =
            quantize_bf16_mlx_affine(&w_bf16_bytes, n, k, bits, 64).expect("mlx quant");
        let w_deq = dequant_mlx_affine_f32(&wq, &scales, &biases, n, k, bits, 64);
        let q_w = SharedLinearWeight::from_bf16_bytes(
            dev.as_ref(),
            &w_bf16_bytes,
            n,
            k,
            if bits == 4 {
                LoadTimeQuantBits::Q4
            } else {
                LoadTimeQuantBits::Q8
            },
            false,
        )
        .expect("mlx weight");
        run_and_verify_case(
            dev.as_ref(),
            &ops_fused_lora,
            &q_w,
            &w_deq,
            &[1, 5, 17],
            &format!("{backend_label}/Mlx{tag}"),
            1.5e-2,
            1.5e-2,
            true,
        );
    }

    // 3. Marlin Q4 & Q8 (explicit MarlinAffineWeight works on both Metal and CUDA!)
    for (bits, tag) in [(4u32, "Q4"), (8u32, "Q8")] {
        let (wq, scales, biases) =
            quantize_bf16_mlx_affine(&w_bf16_bytes, n, k, bits, 64).expect("marlin src");
        let w_deq = dequant_mlx_affine_f32(&wq, &scales, &biases, n, k, bits, 64);
        let mw = MarlinAffineWeight::from_bf16_bytes(dev.as_ref(), &w_bf16_bytes, n, k, bits, 64)
            .expect("marlin weight");
        let m_w = SharedLinearWeight::Marlin(mw);
        run_and_verify_case(
            dev.as_ref(),
            &ops_fused_lora,
            &m_w,
            &w_deq,
            &[1, 5, 17],
            &format!("{backend_label}/Marlin{tag}"),
            1.5e-2,
            1.5e-2,
            true,
        );
    }

    // 4. BlockFp8 (128x128 with non-multiple tail blocks)
    let (fn_n, fn_k) = (150_usize, 192_usize);
    let fp8_src: Vec<f32> = (0..fn_n * fn_k).map(|_| rng.f32_range(-0.2, 0.2)).collect();
    let (w_fp8, scale_inv) =
        quantize_f32_to_block_fp8_e4m3(&fp8_src, fn_n, fn_k, 128, 128).expect("quant fp8");
    let fp8_deq = dequantize_block_fp8_e4m3_to_f32(&w_fp8, &scale_inv, fn_n, fn_k, 128, 128)
        .expect("dequant fp8");
    let fp8_w = SharedLinearWeight::from_block_fp8(
        BlockFp8Weight::from_slices(dev.as_ref(), &w_fp8, &scale_inv, fn_n, fn_k, 128, 128)
            .expect("upload fp8"),
    );
    run_and_verify_case(
        dev.as_ref(),
        &ops_fused_lora,
        &fp8_w,
        &fp8_deq,
        &[1, 5],
        &format!("{backend_label}/BlockFp8"),
        1.5e-2,
        1.5e-2,
        true,
    );

    // 5. NvFp4 (row-major on Metal + Marlin-repacked on CUDA SM80+)
    let (nv_pk, nv_sc, nv_outer, nv_deq) = make_valid_nvfp4(64, 128, 0x000F_00D1);
    let nv_w = SharedLinearWeight::from_nvfp4(
        NvfpWeight::from_raw_bytes(dev.as_ref(), &nv_pk, &nv_sc, nv_outer, 64, 128, true)
            .expect("upload nvfp4"),
    );
    run_and_verify_case(
        dev.as_ref(),
        &ops_fused_lora,
        &nv_w,
        &nv_deq,
        &[1, 5, 16],
        &format!("{backend_label}/NvFp4"),
        2e-2,
        2e-2,
        true,
    );

    // 6. Gguf (Q8_0, Q4_K, Q6_K, IQ4_NL)
    for (idx, &(ty, gn, gk)) in [
        (GgmlType::Q8_0, 16, 128),
        (GgmlType::Q4K, 16, 256),
        (GgmlType::Q6K, 16, 256),
        (GgmlType::Iq4Nl, 16, 128),
    ]
    .iter()
    .enumerate()
    {
        let (raw, w_deq) = make_valid_gguf(ty, gn, gk, 0x999 + idx as u64);
        let g_w = SharedLinearWeight::from_gguf(
            GgufWeight::from_raw_bytes(dev.as_ref(), &raw, ty, gn, gk).expect("upload gguf"),
        );
        run_and_verify_case(
            dev.as_ref(),
            &ops_fused_lora,
            &g_w,
            &w_deq,
            &[1, 5],
            &format!("{backend_label}/Gguf-{}", ty.name()),
            1.5e-2,
            1.5e-2,
            true,
        );
    }
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn unified_linear_parity_metal_all_formats_and_lora() {
    verify_gpu_all_formats("metal");
}

#[cfg(feature = "cuda")]
#[test]
fn unified_linear_parity_cuda_all_formats_and_lora() {
    verify_gpu_all_formats("cuda");
}
