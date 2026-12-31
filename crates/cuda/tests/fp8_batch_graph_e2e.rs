//! Multi-op `CommandBatch` + CUDA Graph capture/replay E2E tests for `try_encode_fp8_gemm_ex`.
//!
//! Verifies that `CommandBatch::try_encode_fp8_gemm_ex` pushes `OpOrder::CublasLt(blas_idx)`
//! into `self.storage.op_order` so that FP8 Tensor Core GEMMs execute in exact dependency order
//! when interleaved between custom kernel launches inside:
//! 1. Multi-op `CommandBatch` with `GraphCache` hybrid graph capture & replay (both sequential and
//!    `BatchOptions::concurrent` with `barrier()`), and
//! 2. Whole-step `CudaContext::begin_step_capture` / `end_step_capture` / `replay_step_graph`.
//!
//! Silently skips with zero stderr output when no NVIDIA CUDA device is present (e.g. macOS or
//! GPU-less Linux CI). On `sm_80` (pre-Ada GPUs without hardware FP8 Tensor Cores), verifies
//! graceful `Ok(false)` fallback without error.
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, BatchOptions, CommandList, CudaSourceBundle, DType, DeviceBuffer, Fp8GemmDescriptor,
    GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary, Placement,
};
use tensa_cuda::CudaContext;

const FP8_BATCH_TEST_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "fp8_batch_graph_e2e.cu",
    prelude_name: "fp8_batch_prelude.cuh",
    prelude: r#"
#pragma once
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

__device__ __forceinline__ u8 f32_to_fp8_e4m3fn(float x) {
    u32 sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = fabsf(x);
    if (!(ax == ax)) return static_cast<u8>(sign | 0x7Fu);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.953125e-3f) return static_cast<u8>(sign);
    u32 bits = __float_as_uint(ax);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    u32 mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        // Subnormal in E4M3FN: value = m * 2^-9, m in 0..=7.
        float scaled = ax * 512.0f;
        u32 m = static_cast<u32>(rintf(scaled));
        if (m >= 8u) return static_cast<u8>(sign | 0x08u);
        return static_cast<u8>(sign | (m & 0x07u));
    }
    u32 m3 = (mant + (1u << 19)) >> 20;
    if (m3 >= 8u) {
        m3 = 0u;
        exp += 1;
    }
    if (exp >= 15) {
        if (exp > 15 || m3 > 6u) {
            return static_cast<u8>(sign | 0x7Eu); // max finite 448.0
        }
    }
    return static_cast<u8>(sign | (static_cast<u32>(exp) << 3) | (m3 & 0x07u));
}

__device__ __forceinline__ float bf16_bits_to_f32(u16 h) {
    u32 u = static_cast<u32>(h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ u16 f32_to_bf16_bits(float v) {
    u32 u = __float_as_uint(v);
    u32 lsb = (u >> 16) & 1u;
    return static_cast<u16>((u + 0x7FFFu + lsb) >> 16);
}
"#,
    sources: &[(
        "fp8_batch_ops.cu",
        r#"
#include "fp8_batch_prelude.cuh"

extern "C" __global__ void quantize_f32_to_fp8_e4m3(
    const uint3 tensa_threads_per_grid,
    const uint3 tensa_block_offset,
    const float* src,
    u8* dst,
    u32 count,
    float quant_scale
) {
    (void)tensa_threads_per_grid;
    (void)tensa_block_offset;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = f32_to_fp8_e4m3fn(src[i] * quant_scale);
    }
}

extern "C" __global__ void f32_to_bf16_buf(
    const uint3 tensa_threads_per_grid,
    const uint3 tensa_block_offset,
    const float* src,
    u16* dst,
    u32 count
) {
    (void)tensa_threads_per_grid;
    (void)tensa_block_offset;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = f32_to_bf16_bits(src[i]);
    }
}

extern "C" __global__ void bf16_affine_to_f32(
    const uint3 tensa_threads_per_grid,
    const uint3 tensa_block_offset,
    const u16* src,
    float* dst,
    u32 count,
    float scale,
    float shift
) {
    (void)tensa_threads_per_grid;
    (void)tensa_block_offset;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = bf16_bits_to_f32(src[i]) * scale + shift;
    }
}

extern "C" __global__ void f32_scale_inplace(
    const uint3 tensa_threads_per_grid,
    const uint3 tensa_block_offset,
    float* buf,
    u32 count,
    float factor
) {
    (void)tensa_threads_per_grid;
    (void)tensa_block_offset;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        buf[i] = buf[i] * factor;
    }
}

extern "C" __global__ void f32_add_bias_inplace(
    const uint3 tensa_threads_per_grid,
    const uint3 tensa_block_offset,
    float* buf,
    u32 count,
    float delta
) {
    (void)tensa_threads_per_grid;
    (void)tensa_block_offset;
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        buf[i] = buf[i] + delta;
    }
}
"#,
    )],
};

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite(), "non-finite actual value {x}");
        assert!(y.is_finite(), "non-finite reference value {y}");
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn fill_matrix(seed: u32, len: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((state >> 8) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

#[derive(Clone, Copy)]
struct PostAffine {
    scale: f32,
    shift: f32,
    trailing_factor: f32,
    trailing_bias: f32,
}

fn cpu_ref_nt_gemm_post(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    post: PostAffine,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f32;
            for kk in 0..k {
                acc += a[row * k + kk] * b[col * k + kk];
            }
            out[row * n + col] =
                (acc * post.scale + post.shift) * post.trailing_factor + post.trailing_bias;
        }
    }
    out
}

fn f32_to_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f32_buf(ctx: &CudaContext, buf: &tensa_cuda::CudaBuffer, len: usize) -> Vec<f32> {
    let mut bytes = vec![0_u8; len * 4];
    let res = ctx.read_device_bytes_at(buf, 0, &mut bytes);
    assert!(res.is_ok(), "read_device_bytes failed: {res:?}");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn fp8_gemm_descriptor_and_batch_contract_unit() {
    let desc = Fp8GemmDescriptor::from_gemm(GemmDescriptor {
        layout: GemmLayout::Nt,
        in_dtype: DType::F8E4M3,
        out_dtype: DType::BF16,
        m: 64,
        n: 64,
        k: 64,
        alpha: 1.0,
        beta: 0.0,
    });
    assert_eq!(desc.a_dtype(), DType::F8E4M3);
    assert_eq!(desc.effective_b_dtype(), DType::F8E4M3);
    assert!(desc.fast_accum);
    assert_eq!(desc.base.m, 64);

    if let Ok(ctx) = CudaContext::with_ordinal(0) {
        let (maj, min) = ctx.compute_capability();
        assert_eq!(
            ctx.supports_fp8_tensor_cores(),
            maj > 8 || (maj == 8 && min >= 9)
        );
    }
}

#[test]
fn fp8_multi_op_command_batch_and_hybrid_graph_replay_e2e() {
    let Ok(ctx) = CudaContext::with_ordinal(0) else {
        return;
    };
    let lib = match ctx.load_source_bundle(&FP8_BATCH_TEST_BUNDLE) {
        Ok(l) => l,
        Err(err) => panic!("failed to compile FP8 batch test bundle: {err}"),
    };
    let k_quant = match lib.kernel("quantize_f32_to_fp8_e4m3") {
        Ok(k) => k,
        Err(err) => panic!("missing quantize_f32_to_fp8_e4m3: {err}"),
    };
    let k_bf16 = match lib.kernel("f32_to_bf16_buf") {
        Ok(k) => k,
        Err(err) => panic!("missing f32_to_bf16_buf: {err}"),
    };
    let k_post = match lib.kernel("bf16_affine_to_f32") {
        Ok(k) => k,
        Err(err) => panic!("missing bf16_affine_to_f32: {err}"),
    };
    let k_scale = match lib.kernel("f32_scale_inplace") {
        Ok(k) => k,
        Err(err) => panic!("missing f32_scale_inplace: {err}"),
    };
    let k_bias = match lib.kernel("f32_add_bias_inplace") {
        Ok(k) => k,
        Err(err) => panic!("missing f32_add_bias_inplace: {err}"),
    };

    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 64;
    const A_COUNT: u32 = (M * K) as u32;
    const B_COUNT: u32 = (N * K) as u32;
    const C_COUNT: u32 = (M * N) as u32;

    let mut a_f32 = match ctx.alloc_buffer(M * K * 4, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_f32: {err}"),
    };
    let mut b_f32 = match ctx.alloc_buffer(N * K * 4, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_f32: {err}"),
    };
    let a_fp8 = match ctx.alloc_buffer(M * K, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_fp8: {err}"),
    };
    let b_fp8 = match ctx.alloc_buffer(N * K, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_fp8: {err}"),
    };
    let a_bf16 = match ctx.alloc_buffer(M * K * 2, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_bf16: {err}"),
    };
    let b_bf16 = match ctx.alloc_buffer(N * K * 2, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_bf16: {err}"),
    };
    let c_bf16 = match ctx.alloc_buffer(M * N * 2, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc c_bf16: {err}"),
    };
    let y_f32 = match ctx.alloc_buffer(M * N * 4, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc y_f32: {err}"),
    };
    let quant_scale: f32 = 4.0;
    let dequant_scale: f32 = 1.0 / quant_scale;
    let a_scale = match ctx.buffer_from_slice(&[dequant_scale]) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_scale: {err}"),
    };
    let b_scale = match ctx.buffer_from_slice(&[dequant_scale]) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_scale: {err}"),
    };

    let b_host = fill_matrix(101, N * K, 1.5);
    assert!(
        ctx.write_device_bytes_at(&mut b_f32, 0, &f32_to_le_bytes(&b_host))
            .is_ok()
    );

    let fp8_desc = Fp8GemmDescriptor::from_gemm(GemmDescriptor {
        layout: GemmLayout::Nt,
        in_dtype: DType::F8E4M3,
        out_dtype: DType::BF16,
        m: M,
        n: N,
        k: K,
        alpha: 1.0,
        beta: 0.0,
    });
    let bf16_desc = GemmDescriptor {
        layout: GemmLayout::Nt,
        in_dtype: DType::BF16,
        out_dtype: DType::BF16,
        m: M,
        n: N,
        k: K,
        alpha: 1.0,
        beta: 0.0,
    };

    let post_scale: f32 = 0.75;
    let post_shift: f32 = 0.25;
    let trailing_factor: f32 = 1.25;
    let trailing_bias: f32 = -0.10;
    let grid_a = ((M * K).div_ceil(256), 1, 1);
    let grid_b = ((N * K).div_ceil(256), 1, 1);
    let grid_c = ((M * N).div_ceil(256), 1, 1);
    let block = (256, 1, 1);

    // Run both sequential and concurrent multi-op batches across 4 iterations:
    //   iter 0: eager execution
    //   iter 1: GraphCache hybrid graph capture (>= 8 total ops including OpOrder::CublasLt)
    //   iter 2-3: GraphCache hybrid graph replay with fresh A_f32 inputs!
    for concurrent in [false, true] {
        for iter in 0..4_u32 {
            let a_host = fill_matrix(200 + iter * 17 + u32::from(concurrent) * 999, M * K, 1.5);
            assert!(
                ctx.write_device_bytes_at(&mut a_f32, 0, &f32_to_le_bytes(&a_host))
                    .is_ok()
            );

            let mut batch = match ctx.begin(BatchOptions {
                concurrent,
                caller_keeps_alive: false,
            }) {
                Ok(b) => b,
                Err(err) => panic!("begin batch: {err}"),
            };

            // Leading kernels: quantize A and B (plus BF16 prep for sm_80 fallback) to guarantee
            // >= 8 total ops in the batch so GraphCache captures a hybrid CUDA Graph.
            assert!(batch.set_kernel(&k_quant).is_ok());
            assert!(batch.set_buffer(0, a_f32.view()).is_ok());
            assert!(batch.set_buffer(1, a_fp8.view()).is_ok());
            assert!(batch.set_bytes(2, &A_COUNT).is_ok());
            assert!(batch.set_bytes(3, &quant_scale).is_ok());
            assert!(batch.dispatch_threadgroups(grid_a, block).is_ok());

            assert!(batch.set_kernel(&k_quant).is_ok());
            assert!(batch.set_buffer(0, b_f32.view()).is_ok());
            assert!(batch.set_buffer(1, b_fp8.view()).is_ok());
            assert!(batch.set_bytes(2, &B_COUNT).is_ok());
            assert!(batch.set_bytes(3, &quant_scale).is_ok());
            assert!(batch.dispatch_threadgroups(grid_b, block).is_ok());

            assert!(batch.set_kernel(&k_bf16).is_ok());
            assert!(batch.set_buffer(0, a_f32.view()).is_ok());
            assert!(batch.set_buffer(1, a_bf16.view()).is_ok());
            assert!(batch.set_bytes(2, &A_COUNT).is_ok());
            assert!(batch.dispatch_threadgroups(grid_a, block).is_ok());

            assert!(batch.set_kernel(&k_bf16).is_ok());
            assert!(batch.set_buffer(0, b_f32.view()).is_ok());
            assert!(batch.set_buffer(1, b_bf16.view()).is_ok());
            assert!(batch.set_bytes(2, &B_COUNT).is_ok());
            assert!(batch.dispatch_threadgroups(grid_b, block).is_ok());

            assert!(batch.barrier().is_ok());

            let encoded_fp8 = match batch.try_encode_fp8_gemm_ex(
                a_fp8.view(),
                b_fp8.view(),
                a_scale.view(),
                b_scale.view(),
                None,
                c_bf16.view(),
                None,
                fp8_desc,
            ) {
                Ok(v) => v,
                Err(err) => panic!("try_encode_fp8_gemm_ex failed: {err}"),
            };

            if ctx.supports_fp8_tensor_cores() {
                assert!(
                    encoded_fp8,
                    "expected native FP8 Tensor Core GEMM on compute capability {:?}",
                    ctx.compute_capability()
                );
            } else {
                assert!(
                    !encoded_fp8,
                    "expected graceful Ok(false) fallback on pre-SM89 GPU {:?}",
                    ctx.compute_capability()
                );
                let encoded_bf16 = match batch.try_encode_gemm(
                    a_bf16.view(),
                    b_bf16.view(),
                    None,
                    c_bf16.view(),
                    bf16_desc,
                ) {
                    Ok(v) => v,
                    Err(err) => panic!("fallback BF16 try_encode_gemm failed: {err}"),
                };
                assert!(encoded_bf16, "BF16 fallback GEMM must encode on SM80+");
            }

            assert!(batch.barrier().is_ok());

            // Trailing chain of dependent kernels consuming `c_bf16` -> `y_f32`.
            assert!(batch.set_kernel(&k_post).is_ok());
            assert!(batch.set_buffer(0, c_bf16.view()).is_ok());
            assert!(batch.set_buffer(1, y_f32.view()).is_ok());
            assert!(batch.set_bytes(2, &C_COUNT).is_ok());
            assert!(batch.set_bytes(3, &post_scale).is_ok());
            assert!(batch.set_bytes(4, &post_shift).is_ok());
            assert!(batch.dispatch_threadgroups(grid_c, block).is_ok());
            assert!(batch.barrier().is_ok());

            assert!(batch.set_kernel(&k_scale).is_ok());
            assert!(batch.set_buffer(0, y_f32.view()).is_ok());
            assert!(batch.set_bytes(1, &C_COUNT).is_ok());
            assert!(batch.set_bytes(2, &trailing_factor).is_ok());
            assert!(batch.dispatch_threadgroups(grid_c, block).is_ok());
            assert!(batch.barrier().is_ok());

            assert!(batch.set_kernel(&k_bias).is_ok());
            assert!(batch.set_buffer(0, y_f32.view()).is_ok());
            assert!(batch.set_bytes(1, &C_COUNT).is_ok());
            assert!(batch.set_bytes(2, &trailing_bias).is_ok());
            assert!(batch.dispatch_threadgroups(grid_c, block).is_ok());
            assert!(batch.barrier().is_ok());

            // Extra zero-shift no-op step so total ops = 9 >= MIN_GRAPH_LAUNCHES (8).
            let zero: f32 = 0.0;
            assert!(batch.set_kernel(&k_bias).is_ok());
            assert!(batch.set_buffer(0, y_f32.view()).is_ok());
            assert!(batch.set_bytes(1, &C_COUNT).is_ok());
            assert!(batch.set_bytes(2, &zero).is_ok());
            assert!(batch.dispatch_threadgroups(grid_c, block).is_ok());

            if let Err(err) = batch.commit_and_wait() {
                panic!(
                    "batch.commit_and_wait failed (concurrent={concurrent}, iter={iter}, \
                     cc={:?}): {err}",
                    ctx.compute_capability()
                );
            }

            let got = read_f32_buf(&ctx, &y_f32, M * N);
            let want = cpu_ref_nt_gemm_post(
                &a_host,
                &b_host,
                M,
                N,
                K,
                PostAffine {
                    scale: post_scale,
                    shift: post_shift,
                    trailing_factor,
                    trailing_bias,
                },
            );
            let cos = cosine_similarity(&got, &want);
            assert!(
                cos > 0.998,
                "multi-op FP8 batch mismatch (concurrent={concurrent}, iter={iter}, cc={:?}): \
                 cos_sim={cos:.6}",
                ctx.compute_capability()
            );
        }
    }
}

#[test]
fn fp8_multi_op_step_graph_capture_and_replay_e2e() {
    let Ok(ctx) = CudaContext::with_ordinal(0) else {
        return;
    };
    let lib = match ctx.load_source_bundle(&FP8_BATCH_TEST_BUNDLE) {
        Ok(l) => l,
        Err(err) => panic!("failed to compile FP8 batch test bundle: {err}"),
    };
    let k_quant = match lib.kernel("quantize_f32_to_fp8_e4m3") {
        Ok(k) => k,
        Err(err) => panic!("missing quantize_f32_to_fp8_e4m3: {err}"),
    };
    let k_bf16 = match lib.kernel("f32_to_bf16_buf") {
        Ok(k) => k,
        Err(err) => panic!("missing f32_to_bf16_buf: {err}"),
    };
    let k_post = match lib.kernel("bf16_affine_to_f32") {
        Ok(k) => k,
        Err(err) => panic!("missing bf16_affine_to_f32: {err}"),
    };

    const M: usize = 64;
    const N: usize = 64;
    const K: usize = 64;
    const A_COUNT: u32 = (M * K) as u32;
    const B_COUNT: u32 = (N * K) as u32;
    const C_COUNT: u32 = (M * N) as u32;

    let mut a_f32 = match ctx.alloc_buffer(M * K * 4, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_f32: {err}"),
    };
    let mut b_f32 = match ctx.alloc_buffer(N * K * 4, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_f32: {err}"),
    };
    let a_fp8 = match ctx.alloc_buffer(M * K, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_fp8: {err}"),
    };
    let b_fp8 = match ctx.alloc_buffer(N * K, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_fp8: {err}"),
    };
    let a_bf16 = match ctx.alloc_buffer(M * K * 2, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_bf16: {err}"),
    };
    let b_bf16 = match ctx.alloc_buffer(N * K * 2, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_bf16: {err}"),
    };
    let c_bf16 = match ctx.alloc_buffer(M * N * 2, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc c_bf16: {err}"),
    };
    let y_f32 = match ctx.alloc_buffer(M * N * 4, Placement::Device) {
        Ok(b) => b,
        Err(err) => panic!("alloc y_f32: {err}"),
    };

    let quant_scale: f32 = 4.0;
    let dequant_scale: f32 = 1.0 / quant_scale;
    let a_scale = match ctx.buffer_from_slice(&[dequant_scale]) {
        Ok(b) => b,
        Err(err) => panic!("alloc a_scale: {err}"),
    };
    let b_scale = match ctx.buffer_from_slice(&[dequant_scale]) {
        Ok(b) => b,
        Err(err) => panic!("alloc b_scale: {err}"),
    };

    let b_host = fill_matrix(777, N * K, 1.5);
    let a_init = fill_matrix(888, M * K, 1.5);
    assert!(
        ctx.write_device_bytes_at(&mut b_f32, 0, &f32_to_le_bytes(&b_host))
            .is_ok()
    );
    assert!(
        ctx.write_device_bytes_at(&mut a_f32, 0, &f32_to_le_bytes(&a_init))
            .is_ok()
    );

    let fp8_desc = Fp8GemmDescriptor::from_gemm(GemmDescriptor {
        layout: GemmLayout::Nt,
        in_dtype: DType::F8E4M3,
        out_dtype: DType::BF16,
        m: M,
        n: N,
        k: K,
        alpha: 1.0,
        beta: 0.0,
    });
    let bf16_desc = GemmDescriptor {
        layout: GemmLayout::Nt,
        in_dtype: DType::BF16,
        out_dtype: DType::BF16,
        m: M,
        n: N,
        k: K,
        alpha: 1.0,
        beta: 0.0,
    };

    let post_scale: f32 = 1.5;
    let post_shift: f32 = -0.3;
    let grid_a = ((M * K).div_ceil(256), 1, 1);
    let grid_b = ((N * K).div_ceil(256), 1, 1);
    let grid_c = ((M * N).div_ceil(256), 1, 1);
    let block = (256, 1, 1);

    let encode_step = |a_src: &tensa_cuda::CudaBuffer, b_src: &tensa_cuda::CudaBuffer| {
        let mut batch = match ctx.begin(BatchOptions::default()) {
            Ok(b) => b,
            Err(err) => panic!("begin batch: {err}"),
        };
        assert!(batch.set_kernel(&k_quant).is_ok());
        assert!(batch.set_buffer(0, a_src.view()).is_ok());
        assert!(batch.set_buffer(1, a_fp8.view()).is_ok());
        assert!(batch.set_bytes(2, &A_COUNT).is_ok());
        assert!(batch.set_bytes(3, &quant_scale).is_ok());
        assert!(batch.dispatch_threadgroups(grid_a, block).is_ok());

        assert!(batch.set_kernel(&k_quant).is_ok());
        assert!(batch.set_buffer(0, b_src.view()).is_ok());
        assert!(batch.set_buffer(1, b_fp8.view()).is_ok());
        assert!(batch.set_bytes(2, &B_COUNT).is_ok());
        assert!(batch.set_bytes(3, &quant_scale).is_ok());
        assert!(batch.dispatch_threadgroups(grid_b, block).is_ok());

        assert!(batch.set_kernel(&k_bf16).is_ok());
        assert!(batch.set_buffer(0, a_src.view()).is_ok());
        assert!(batch.set_buffer(1, a_bf16.view()).is_ok());
        assert!(batch.set_bytes(2, &A_COUNT).is_ok());
        assert!(batch.dispatch_threadgroups(grid_a, block).is_ok());

        assert!(batch.set_kernel(&k_bf16).is_ok());
        assert!(batch.set_buffer(0, b_src.view()).is_ok());
        assert!(batch.set_buffer(1, b_bf16.view()).is_ok());
        assert!(batch.set_bytes(2, &B_COUNT).is_ok());
        assert!(batch.dispatch_threadgroups(grid_b, block).is_ok());

        let encoded_fp8 = match batch.try_encode_fp8_gemm_ex(
            a_fp8.view(),
            b_fp8.view(),
            a_scale.view(),
            b_scale.view(),
            None,
            c_bf16.view(),
            None,
            fp8_desc,
        ) {
            Ok(v) => v,
            Err(err) => panic!("try_encode_fp8_gemm_ex failed: {err}"),
        };
        if ctx.supports_fp8_tensor_cores() {
            assert!(encoded_fp8);
        } else {
            assert!(!encoded_fp8);
            let encoded_bf16 = match batch.try_encode_gemm(
                a_bf16.view(),
                b_bf16.view(),
                None,
                c_bf16.view(),
                bf16_desc,
            ) {
                Ok(v) => v,
                Err(err) => panic!("fallback BF16 try_encode_gemm failed: {err}"),
            };
            assert!(encoded_bf16);
        }

        assert!(batch.set_kernel(&k_post).is_ok());
        assert!(batch.set_buffer(0, c_bf16.view()).is_ok());
        assert!(batch.set_buffer(1, y_f32.view()).is_ok());
        assert!(batch.set_bytes(2, &C_COUNT).is_ok());
        assert!(batch.set_bytes(3, &post_scale).is_ok());
        assert!(batch.set_bytes(4, &post_shift).is_ok());
        assert!(batch.dispatch_threadgroups(grid_c, block).is_ok());
        batch
    };

    // Warm up cuBLASLt handle & kernel plans outside stream capture (mirrors production warmup).
    if let Err(err) = encode_step(&a_f32, &b_f32).commit_and_wait() {
        panic!("warmup encode_step failed: {err}");
    }

    // Capture whole-step CUDA Graph containing leading kernel -> FP8 GEMM -> trailing kernel.
    let guard = match ctx.begin_step_capture() {
        Ok(g) => g,
        Err(err) => panic!("begin_step_capture failed: {err}"),
    };
    let _ = encode_step(&a_f32, &b_f32).commit_async();
    let handle = match ctx.end_step_capture(guard) {
        Ok(h) => h,
        Err(err) => panic!("end_step_capture failed: {err}"),
    };

    // Replay captured step graph 3 times with distinct A matrices and verify exact ordering.
    for replay in 0..3_u32 {
        let a_host = fill_matrix(1200 + replay * 31, M * K, 1.5);
        assert!(
            ctx.write_device_bytes_at(&mut a_f32, 0, &f32_to_le_bytes(&a_host))
                .is_ok()
        );
        assert!(ctx.replay_step_graph(handle).is_ok());
        assert!(
            ctx.begin(BatchOptions::default())
                .and_then(CommandList::commit_and_wait)
                .is_ok()
        );

        let got = read_f32_buf(&ctx, &y_f32, M * N);
        let want = cpu_ref_nt_gemm_post(
            &a_host,
            &b_host,
            M,
            N,
            K,
            PostAffine {
                scale: post_scale,
                shift: post_shift,
                trailing_factor: 1.0,
                trailing_bias: 0.0,
            },
        );
        let cos = cosine_similarity(&got, &want);
        assert!(
            cos > 0.998,
            "whole-step FP8 CUDA Graph replay mismatch (replay={replay}, cc={:?}): \
             cos_sim={cos:.6}",
            ctx.compute_capability()
        );
    }

    ctx.destroy_step_graph(handle);
}
